"""Phase 4 Scalable Trainer & Memory-Mapped Token Dataset.

Designed to run seamlessly across:
- Local Quadro P3000 (6 GB VRAM, Pascal sm_61 -> automatic float32 + grad accumulation)
- Kaggle T4x2 (Turing sm_75 -> automatic float16 + GradScaler)
- Colab / Cloud A100 / L4 / H100 (Ampere+ sm_80+ -> automatic bfloat16)
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, IterableDataset

from cram_llm.data import load_checkpoint, save_checkpoint
from cram_llm.energy_transformer import EnergyTransformerLM
from cram_llm.hybrid_lm import HybridCRAMEnergyLM


class MemmapTokenDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    """Zero-RAM-overhead token dataset backed by a uint16/uint32 numpy memmap shard."""

    def __init__(
        self,
        bin_path: str | Path,
        seq_len: int = 256,
        stride: int | None = None,
        dtype: Any = np.uint16,
    ) -> None:
        super().__init__()
        self.bin_path = Path(bin_path)
        self.dtype = np.dtype(dtype)
        self.data = np.memmap(self.bin_path, dtype=self.dtype, mode="r")
        self.seq_len = seq_len
        self.stride = seq_len if stride is None else stride

        max_start = len(self.data) - seq_len - 1
        if max_start < 0:
            raise ValueError(
                f"Shard {self.bin_path} too short ({len(self.data)} tokens) for seq_len={seq_len}"
            )
        self.num_chunks = (max_start // self.stride) + 1

    def __len__(self) -> int:
        return self.num_chunks

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        start = index * self.stride
        chunk = np.asarray(self.data[start : start + self.seq_len + 1], dtype=np.int64)
        t = torch.from_numpy(chunk)
        return t[:-1], t[1:]

    @staticmethod
    def write_shard(token_ids: list[int] | np.ndarray, out_path: str | Path, dtype: Any = np.uint16) -> Path:
        """Serialize token IDs to a flat binary memmap shard on disk."""
        path = Path(out_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        arr = np.asarray(token_ids, dtype=dtype)
        arr.tofile(path)
        return path


class AssistantSFTDataset(MemmapTokenDataset):
    """MemmapTokenDataset that masks non-assistant tokens with `ignore_index=-100`.

    Only computes cross-entropy loss on tokens strictly inside `<|assistant|> ... <|end|>`
    spans, preventing user-prompt style from bleeding into assistant replies.
    """

    def __init__(
        self,
        bin_path: str | Path,
        assistant_token_id: int,
        end_token_id: int,
        user_token_id: int | None = None,
        seq_len: int = 256,
        stride: int | None = None,
        dtype: Any = np.uint16,
    ) -> None:
        super().__init__(bin_path=bin_path, seq_len=seq_len, stride=stride, dtype=dtype)
        self.assistant_token_id = assistant_token_id
        self.end_token_id = end_token_id
        self.user_token_id = user_token_id

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        x, y_raw = super().__getitem__(index)
        y = torch.full_like(y_raw, -100)
        in_assistant = False

        x_list = x.tolist()
        for i, tok in enumerate(x_list):
            if tok == self.assistant_token_id:
                in_assistant = True
                y[i] = y_raw[i]
            elif in_assistant:
                y[i] = y_raw[i]
                if tok == self.end_token_id or (
                    self.user_token_id is not None and tok == self.user_token_id
                ):
                    in_assistant = False

        # Fallback if a chunk contains zero assistant spans (prevents NaN CE loss)
        if not bool((y != -100).any().item()):
            return x, y_raw
        return x, y


def select_amp_dtype(device: torch.device) -> tuple[torch.dtype | None, bool]:
    """Select hardware-safe AMP dtype and whether GradScaler is needed.

    - CUDA sm_80+ (Ampere/Ada/Hopper): bfloat16, no GradScaler
    - CUDA sm_70..79 (Volta/Turing, e.g., Kaggle T4): float16 + GradScaler
    - CUDA sm_6x (Pascal, e.g., Quadro P3000) or CPU: float32 (no AMP)
    """
    if device.type != "cuda":
        return None, False
    major, _ = torch.cuda.get_device_capability(device)
    if major >= 8:
        return torch.bfloat16, False
    if major >= 7:
        return torch.float16, True
    return None, False


@dataclass
class TrainConfig:
    """Hyperparameters for Phase 4 scalable pretraining / fine-tuning."""

    max_steps: int = 1000
    batch_size: int = 16
    grad_accum_steps: int = 4
    lr: float = 1e-3
    min_lr: float = 1e-4
    warmup_steps: int = 50
    weight_decay: float = 0.01
    grad_clip: float = 1.0
    eval_every: int = 100
    save_every: int = 250
    checkpoint_dir: str = "checkpoints"
    run_name: str = "hybrid_cram"


class Trainer:
    """Resumable PyTorch trainer with grad accumulation and hardware-aware AMP."""

    def __init__(
        self,
        model: EnergyTransformerLM | HybridCRAMEnergyLM,
        train_ds: Dataset[tuple[torch.Tensor, torch.Tensor]],
        val_ds: Dataset[tuple[torch.Tensor, torch.Tensor]] | None = None,
        config: TrainConfig | None = None,
        device: str | torch.device | None = None,
    ) -> None:
        self.cfg = config or TrainConfig()
        self.device = (
            torch.device(device)
            if device is not None
            else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.model = model.to(self.device)
        is_iterable = isinstance(train_ds, IterableDataset)
        self.train_loader = DataLoader(
            train_ds, batch_size=self.cfg.batch_size, shuffle=not is_iterable
        )
        self.val_loader = (
            DataLoader(val_ds, batch_size=self.cfg.batch_size, shuffle=False)
            if val_ds is not None
            else None
        )
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(), lr=self.cfg.lr, weight_decay=self.cfg.weight_decay
        )
        self.amp_dtype, use_scaler = select_amp_dtype(self.device)
        self.scaler = torch.amp.GradScaler("cuda", enabled=use_scaler) if use_scaler else None
        self.step = 0
        self.history: dict[str, list[tuple[int, float]]] = {"train_loss": [], "val_loss": []}

    def _lr_for_step(self, step: int) -> float:
        if step < self.cfg.warmup_steps:
            return self.cfg.lr * (step + 1) / max(self.cfg.warmup_steps, 1)
        progress = (step - self.cfg.warmup_steps) / max(
            self.cfg.max_steps - self.cfg.warmup_steps, 1
        )
        progress = min(max(progress, 0.0), 1.0)
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return self.cfg.min_lr + cosine * (self.cfg.lr - self.cfg.min_lr)

    @torch.no_grad()
    def evaluate(self, max_batches: int = 20) -> float:
        if self.val_loader is None:
            return float("nan")
        self.model.eval()
        total, count = 0.0, 0
        for xb, yb in self.val_loader:
            xb, yb = xb.to(self.device), yb.to(self.device)
            with torch.amp.autocast(
                device_type=self.device.type,
                dtype=self.amp_dtype,
                enabled=self.amp_dtype is not None,
            ):
                _, loss = self.model(xb, yb)
            assert loss is not None
            total += loss.item()
            count += 1
            if count >= max_batches:
                break
        self.model.train()
        return total / max(count, 1)

    def resume_if_exists(self, ckpt_path: str | Path) -> bool:
        """Resume model, optimizer, and step counter from a previous checkpoint."""
        path = Path(ckpt_path)
        if not path.exists():
            return False
        restored, meta = load_checkpoint(path, device=self.device)
        self.model.load_state_dict(restored.state_dict())
        if "optimizer_state" in meta:
            self.optimizer.load_state_dict(meta["optimizer_state"])
        self.step = int(meta.get("step", 0))
        return True

    def train(self, verbose: bool = True) -> dict[str, list[tuple[int, float]]]:
        """Run training up to `config.max_steps` with grad accumulation & checkpoints."""
        self.model.train()
        data_iter = iter(self.train_loader)
        ckpt_dir = Path(self.cfg.checkpoint_dir)
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        t0 = time.perf_counter()

        while self.step < self.cfg.max_steps:
            lr = self._lr_for_step(self.step)
            for pg in self.optimizer.param_groups:
                pg["lr"] = lr

            self.optimizer.zero_grad(set_to_none=True)
            accum_loss = 0.0

            for _ in range(self.cfg.grad_accum_steps):
                try:
                    xb, yb = next(data_iter)
                except StopIteration:
                    data_iter = iter(self.train_loader)
                    xb, yb = next(data_iter)

                xb, yb = xb.to(self.device), yb.to(self.device)
                with torch.amp.autocast(
                    device_type=self.device.type,
                    dtype=self.amp_dtype,
                    enabled=self.amp_dtype is not None,
                ):
                    _, loss = self.model(xb, yb)
                    assert loss is not None
                    scaled_loss = loss / self.cfg.grad_accum_steps

                if self.scaler is not None:
                    self.scaler.scale(scaled_loss).backward()
                else:
                    scaled_loss.backward()
                accum_loss += loss.item() / self.cfg.grad_accum_steps

            if self.scaler is not None:
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.grad_clip)
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.grad_clip)
                self.optimizer.step()

            self.step += 1
            self.history["train_loss"].append((self.step, accum_loss))

            if self.val_loader is not None and (
                self.step % self.cfg.eval_every == 0 or self.step == self.cfg.max_steps
            ):
                val_loss = self.evaluate()
                self.history["val_loss"].append((self.step, val_loss))
                if verbose:
                    elapsed = time.perf_counter() - t0
                    print(
                        f"Step {self.step:4d}/{self.cfg.max_steps} | "
                        f"train={accum_loss:.4f} | val={val_loss:.4f} | "
                        f"lr={lr:.2e} | {elapsed:.1f}s"
                    )
            elif verbose and (self.step == 1 or self.step % self.cfg.eval_every == 0):
                elapsed = time.perf_counter() - t0
                print(
                    f"Step {self.step:4d}/{self.cfg.max_steps} | "
                    f"train={accum_loss:.4f} | lr={lr:.2e} | {elapsed:.1f}s"
                )

            if self.cfg.save_every > 0 and (
                self.step % self.cfg.save_every == 0 or self.step == self.cfg.max_steps
            ):
                save_checkpoint(
                    ckpt_dir / f"{self.cfg.run_name}_latest.pt",
                    self.model,
                    self.optimizer,
                    step=self.step,
                )

        return self.history
