"""Safe Real-Time Online Adapter Learning for CRAM-Grafted Models.

Performs fast, thread-safe, replay-stabilized micro-updates strictly on the
CRAM + LoRA adapter weights (`batch_size=1`, gradient checkpointing enabled,
gentle LR + grad clipping) and atomically persists the updated adapter checkpoint.
"""

from __future__ import annotations

import json
import os
import random
import threading
import time
from pathlib import Path
from typing import Any

import torch

from cram_llm.graft import CRAMGraftedModel


class OnlineCRAMLearner:
    """Thread-safe online micro-trainer with replay buffer to prevent catastrophic forgetting."""

    def __init__(
        self,
        model: CRAMGraftedModel,
        tokenizer: Any,
        adapter_path: str | Path,
        replay_path: str | Path = "data/online_replay.jsonl",
        lr: float = 1e-4,
        max_len: int = 384,
        grad_clip: float = 0.5,
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.adapter_path = Path(adapter_path)
        self.replay_path = Path(replay_path)
        self.replay_path.parent.mkdir(parents=True, exist_ok=True)
        self.max_len = max_len
        self.grad_clip = grad_clip
        self.lock = threading.Lock()
        self.total_updates = 0

        self.optimizer = torch.optim.AdamW(
            self.model.trainable_parameters(), lr=lr, weight_decay=0.01
        )
        self.replay_buffer: list[tuple[str, str]] = self._load_replay()

    def _load_replay(self) -> list[tuple[str, str]]:
        if not self.replay_path.exists():
            return []
        items: list[tuple[str, str]] = []
        for line in self.replay_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                try:
                    rec = json.loads(line)
                    items.append((str(rec["prompt"]), str(rec["response"])))
                except (json.JSONDecodeError, KeyError):
                    pass
        return items

    def _append_replay(self, prompt: str, response: str) -> None:
        self.replay_buffer.append((prompt, response))
        with self.replay_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps({"prompt": prompt, "response": response}, ensure_ascii=False) + "\n")

    def _encode_masked_pair(
        self, prompt: str, response: str, max_len: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        msgs = [{"role": "user", "content": prompt}]
        if hasattr(self.tokenizer, "apply_chat_template"):
            prompt_str = self.tokenizer.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=True
            )
        else:
            prompt_str = f"<|user|>\n{prompt}\n<|assistant|>\n"
        eos = getattr(self.tokenizer, "eos_token", None) or "<|end|>"
        full_str = prompt_str + response + eos

        p_ids = self.tokenizer.encode(prompt_str, add_special_tokens=False)
        f_ids = self.tokenizer.encode(full_str, add_special_tokens=False)[:max_len]
        if len(f_ids) < 2:
            raise ValueError("Sample too short for online update.")
        mask_len = min(len(p_ids), len(f_ids) - 1)
        labels = [-100] * mask_len + f_ids[mask_len:]
        return (
            torch.tensor([f_ids], dtype=torch.long),
            torch.tensor([labels], dtype=torch.long),
        )

    def _atomic_save(self) -> None:
        tmp_path = self.adapter_path.with_suffix(".tmp.pt")
        self.model.save_adapter(tmp_path, extra={"online_updates": self.total_updates})
        os.replace(tmp_path, self.adapter_path)

    def learn_interaction(
        self,
        prompt: str,
        response: str,
        steps: int = 2,
        replay_samples: int = 1,
    ) -> dict[str, Any]:
        """Run a replay-stabilized online micro-update and atomically save the adapter."""
        t0 = time.perf_counter()
        with self.lock:
            self._append_replay(prompt, response)

            # Build mini-batch sequence: new turn + optional replay sample(s)
            pairs: list[tuple[str, str]] = [(prompt, response)]
            if len(self.replay_buffer) > 1 and replay_samples > 0:
                older = self.replay_buffer[:-1]
                k = min(replay_samples, len(older))
                pairs.extend(random.sample(older, k))

            device = next(self.model.base_model.parameters()).device
            if hasattr(self.model.base_model, "gradient_checkpointing_enable"):
                try:
                    self.model.base_model.gradient_checkpointing_enable()
                except Exception:
                    pass
            self.model.train()

            losses: list[float] = []
            cur_max_len = self.max_len
            try:
                for _ in range(max(1, steps)):
                    self.optimizer.zero_grad(set_to_none=True)
                    step_loss = 0.0
                    for p_txt, r_txt in pairs:
                        input_ids, labels = self._encode_masked_pair(p_txt, r_txt, cur_max_len)
                        out = self.model(
                            input_ids=input_ids.to(device), labels=labels.to(device)
                        )
                        loss = out.loss if hasattr(out, "loss") else out
                        (loss / len(pairs)).backward()
                        step_loss += float(loss.item()) / len(pairs)

                    torch.nn.utils.clip_grad_norm_(
                        self.model.trainable_parameters(), self.grad_clip
                    )
                    self.optimizer.step()
                    losses.append(step_loss)
                    self.total_updates += 1

                self._atomic_save()
            except torch.cuda.OutOfMemoryError:
                self.optimizer.zero_grad(set_to_none=True)
                torch.cuda.empty_cache()
                return {
                    "ok": False,
                    "error": "CUDA OOM during online update (cache cleared; inference unaffected).",
                }
            finally:
                if hasattr(self.model.base_model, "gradient_checkpointing_disable"):
                    try:
                        self.model.base_model.gradient_checkpointing_disable()
                    except Exception:
                        pass
                self.model.eval()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

            dt = time.perf_counter() - t0
            gates = [round(float(m.gate.item()), 4) for m in self.model.cram_adapters.values()]
            return {
                "ok": True,
                "steps": len(losses),
                "loss_start": round(losses[0], 4),
                "loss_end": round(losses[-1], 4),
                "total_updates": self.total_updates,
                "replay_size": len(self.replay_buffer),
                "cram_gates": gates,
                "elapsed_s": round(dt, 2),
                "saved_to": str(self.adapter_path),
            }
