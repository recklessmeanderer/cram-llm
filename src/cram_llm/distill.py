"""Knowledge Distillation & Local Teacher Trace Harvesting (Phase 4).

Supports:
1. Logit-level KL-divergence distillation (Hinton et al.) when a teacher model
   is available in PyTorch on cloud GPUs.
2. Zero-cost sequence-level trace harvesting from a local OpenAI-compatible
   llama-server (e.g. Bonsai 9B / Qwen3-8B on http://127.0.0.1:8082).
"""

from __future__ import annotations

import json
import urllib.request
from pathlib import Path

import torch
import torch.nn.functional as F


def distillation_loss(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    targets: torch.Tensor,
    temperature: float = 2.0,
    alpha: float = 0.5,
    ignore_index: int = -100,
) -> torch.Tensor:
    """Combined KL-divergence logit distillation + hard-target cross-entropy loss.

    Computes:
        alpha * (T^2 * KL(softmax(z_T / T) || softmax(z_S / T))) + (1 - alpha) * CE(z_S, y)
    masking out all positions where `targets == ignore_index`.
    """
    vocab_size = student_logits.size(-1)
    s_flat = student_logits.reshape(-1, vocab_size)
    t_flat = teacher_logits.detach().reshape(-1, vocab_size)
    y_flat = targets.reshape(-1)

    valid_mask = y_flat != ignore_index
    if not bool(valid_mask.any().item()):
        return student_logits.sum() * 0.0

    s_valid = s_flat[valid_mask]
    t_valid = t_flat[valid_mask]
    y_valid = y_flat[valid_mask]

    ce_loss = F.cross_entropy(s_valid, y_valid)

    s_log_probs = F.log_softmax(s_valid / temperature, dim=-1)
    t_probs = F.softmax(t_valid / temperature, dim=-1)
    kl_loss = F.kl_div(s_log_probs, t_probs, reduction="batchmean") * (temperature**2)

    return alpha * kl_loss + (1.0 - alpha) * ce_loss


def format_chat_trace(prompt: str, response: str) -> str:
    """Format a prompt/response pair for instruction & reasoning SFT."""
    return f"<|user|>\n{prompt.strip()}\n<|assistant|>\n{response.strip()}\n<|end|>\n"


def harvest_teacher_traces(
    prompts: list[str],
    output_jsonl: str | Path,
    endpoint: str = "http://127.0.0.1:8082/v1/chat/completions",
    model: str = "local",
    system_prompt: str = "You are a concise, clear reasoning assistant.",
    max_tokens: int = 256,
    temperature: float = 0.7,
    timeout: float = 90.0,
) -> int:
    """Harvest instruction/reasoning traces from a local llama-server into JSONL.

    Resumable: prompts already present in `output_jsonl` are skipped automatically.
    Returns the number of newly harvested traces.
    """
    out_path = Path(output_jsonl)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    seen_prompts: set[str] = set()
    if out_path.exists():
        for line in out_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                try:
                    seen_prompts.add(json.loads(line)["prompt"])
                except (json.JSONDecodeError, KeyError):
                    pass

    added = 0
    with out_path.open("a", encoding="utf-8") as fh:
        for prompt in prompts:
            if prompt in seen_prompts:
                continue
            payload = {
                "model": model,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": prompt},
                ],
                "max_tokens": max_tokens,
                "temperature": temperature,
            }
            req = urllib.request.Request(
                endpoint,
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            content = data["choices"][0]["message"]["content"]
            record = {"prompt": prompt, "response": content}
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
            fh.flush()
            seen_prompts.add(prompt)
            added += 1

    return added


def load_traces_as_text(jsonl_path: str | Path) -> str:
    """Load harvested JSONL traces and concatenate them in chat-trace format."""
    lines = Path(jsonl_path).read_text(encoding="utf-8").splitlines()
    blocks: list[str] = []
    for line in lines:
        if line.strip():
            rec = json.loads(line)
            blocks.append(format_chat_trace(rec["prompt"], rec["response"]))
    return "".join(blocks)
