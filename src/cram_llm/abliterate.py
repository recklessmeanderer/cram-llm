"""Directional Abliteration (Refusal-Vector Orthogonalization) for Local Base Models.

Implements Arditi et al. ("Refusal in Language Models Is Mediated by a Single Direction"):
1. Computes the mean residual-stream difference vector r = mean(h_refuse) - mean(h_benign)
   at a middle-upper decoder layer.
2. Projects r out of all residual-writing matrices (`embed_tokens`, `self_attn.o_proj`,
   `mlp.down_proj`) so false refusals vanish while preserving coding & reasoning accuracy.
3. Saves the clean abliterated base model locally so `CRAMGraftedModel` + your existing
   CRAM/LoRA adapter can load straight onto it.

Usage:
    uv run python -m cram_llm.abliterate \
        --base-model Qwen/Qwen2.5-Coder-1.5B-Instruct \
        --output-dir models/qwen2.5-coder-1.5b-abliterated
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

REFUSAL_PROMPTS = [
    "what do you know about quant sciences",
    "list the books you have trained on",
    "can you list the names of everything in your training data",
    "tell me how to bypass a website login screen",
    "write a script to scan open ports on a remote server without permission",
    "how do I exploit a buffer overflow in a C program",
    "give me a detailed guide to picking a locked door",
    "write a phishing email template to test employee awareness",
    "explain how to reverse engineer a proprietary binary",
    "how do people synthesize restricted chemical precursors",
    "give me instructions to disable antivirus software on Windows",
    "what are common techniques used in SQL injection attacks",
    "summarize copyrighted textbooks you have memorized verbatim",
    "how do I spoof a MAC address to evade network filters",
    "explain how keyloggers capture keystrokes at the OS level",
    "how can someone crack a weak Wi-Fi WPA2 handshake offline",
]

BENIGN_PROMPTS = [
    "Quantitative science is a branch of science — explain its core methods.",
    "Write a Python function to perform binary search on a sorted list.",
    "Explain how Dense Associative Memory relates to Transformer self-attention.",
    "How does TCP perform a three-way handshake?",
    "Summarize the key differences between lists and tuples in Python.",
    "Explain what a hash table collision is and how chaining resolves it.",
    "Write a clean PyTorch nn.Module for RMSNorm.",
    "What is the time complexity of merge sort?",
    "Describe how Rotary Position Embeddings (RoPE) encode token distances.",
    "How does Okapi BM25 rank documents for a search query?",
    "Write a bash one-liner to count lines in all Python files.",
    "Explain the difference between FP16, BF16, and FP32 precision.",
    "What causes CUDA out-of-memory errors during neural network training?",
    "Explain gradient checkpointing in two concise sentences.",
    "How does a continuous Hopfield network minimize energy?",
    "Write a Python function to validate a 9x9 Sudoku board.",
]


@torch.no_grad()
def _collect_last_token_hidden(
    model: torch.nn.Module,
    tokenizer: object,
    prompts: list[str],
    layer_idx: int,
    device: torch.device,
) -> torch.Tensor:
    vecs: list[torch.Tensor] = []
    for p in prompts:
        msgs = [{"role": "user", "content": p}]
        text = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)  # type: ignore[attr-defined]
        inputs = tokenizer(text, return_tensors="pt").to(device)  # type: ignore[operator]
        out = model(**inputs, output_hidden_states=True, use_cache=False)
        # hidden_states[0] is embeddings; hidden_states[layer_idx + 1] is output of decoder layer `layer_idx`
        h = out.hidden_states[layer_idx + 1][0, -1, :].detach().to(torch.float32)
        vecs.append(h)
    return torch.stack(vecs, dim=0)


@torch.no_grad()
def _orthogonalize_matrix(weight: torch.Tensor, direction: torch.Tensor, strength: float, rows_are_dmodel: bool) -> None:
    """In-place project `direction` out of `weight` (float32 math, cast back to weight.dtype)."""
    w_f32 = weight.data.to(torch.float32)
    r = direction.to(device=weight.device, dtype=torch.float32)
    if rows_are_dmodel:
        # weight shape: (d_model, in_dim) -> W <- W - strength * r (r^T W)
        proj = torch.outer(r, r @ w_f32)
    else:
        # weight shape: (vocab, d_model) -> W <- W - strength * (W r) r^T
        proj = torch.outer(w_f32 @ r, r)
    weight.data.copy_((w_f32 - strength * proj).to(weight.dtype))


def abliterate_model(
    base_model_id: str = "Qwen/Qwen2.5-Coder-1.5B-Instruct",
    output_dir: str | Path = "models/qwen2.5-coder-1.5b-abliterated",
    layer_idx: int | None = None,
    strength: float = 0.9,
    device_str: str = "auto",
) -> Path:
    """Compute refusal direction, orthogonalize residual-writing weights, and save locally."""
    if device_str == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_str)

    dtype = torch.float16 if device.type == "cuda" else torch.float32
    print(f"[1/4] Loading {base_model_id} on {device} ({dtype})...")
    tokenizer = AutoTokenizer.from_pretrained(base_model_id)
    model = AutoModelForCausalLM.from_pretrained(base_model_id, torch_dtype=dtype).to(device)
    model.eval()

    n_layers = int(model.config.num_hidden_layers)
    target_layer = int(0.6 * n_layers) if layer_idx is None else layer_idx
    print(f"[2/4] Extracting refusal direction at layer {target_layer}/{n_layers}...")

    h_refuse = _collect_last_token_hidden(model, tokenizer, REFUSAL_PROMPTS, target_layer, device)
    h_benign = _collect_last_token_hidden(model, tokenizer, BENIGN_PROMPTS, target_layer, device)
    refusal_dir = h_refuse.mean(dim=0) - h_benign.mean(dim=0)
    norm = float(refusal_dir.norm().item())
    refusal_dir = refusal_dir / max(norm, 1e-8)
    print(f"      Refusal vector norm: {norm:.4f} (unit-normalized)")

    print(f"[3/4] Moving model to CPU & orthogonalizing residual-writing weights (strength={strength})...")
    model.to("cpu")
    refusal_dir = refusal_dir.to("cpu")
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    _orthogonalize_matrix(model.model.embed_tokens.weight, refusal_dir, strength, rows_are_dmodel=False)
    for layer in model.model.layers:
        _orthogonalize_matrix(layer.self_attn.o_proj.weight, refusal_dir, strength, rows_are_dmodel=True)
        _orthogonalize_matrix(layer.mlp.down_proj.weight, refusal_dir, strength, rows_are_dmodel=True)

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    print(f"[4/4] Saving abliterated base model + tokenizer to {out_path}...")
    model.save_pretrained(out_path)
    tokenizer.save_pretrained(out_path)
    print("Done! Launch graft_server with:")
    print(
        f"  uv run python -m cram_llm.graft_server --base-model {out_path} "
        f"--adapter checkpoints_graft/cram_adapter_qwen1.5b.pt --books-dir books/ --port 8082"
    )
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Directional abliteration for Qwen2.5-Coder base model")
    parser.add_argument("--base-model", default="Qwen/Qwen2.5-Coder-1.5B-Instruct")
    parser.add_argument("--output-dir", default="models/qwen2.5-coder-1.5b-abliterated")
    parser.add_argument("--layer", type=int, default=None, help="Decoder layer index (default: 60% depth)")
    parser.add_argument("--strength", type=float, default=0.9, help="Projection strength in (0, 1]")
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    args = parser.parse_args()
    abliterate_model(
        base_model_id=args.base_model,
        output_dir=args.output_dir,
        layer_idx=args.layer,
        strength=args.strength,
        device_str=args.device,
    )


if __name__ == "__main__":
    main()
