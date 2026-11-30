"""Dataset & checkpoint utilities for Phase 2 Energy Transformer LLM training."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from torch.utils.data import Dataset

from cram_llm.energy_transformer import EnergyLMConfig, EnergyTransformerLM
from cram_llm.hybrid_lm import HybridCRAMConfig, HybridCRAMEnergyLM


class TextTokenDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    """Chunked next-token prediction dataset over a 1D sequence of token IDs."""

    def __init__(self, token_ids: list[int] | torch.Tensor, seq_len: int = 128, stride: int | None = None) -> None:
        super().__init__()
        if isinstance(token_ids, list):
            self.tokens = torch.tensor(token_ids, dtype=torch.long)
        else:
            self.tokens = token_ids.to(dtype=torch.long)
        self.seq_len = seq_len
        self.stride = seq_len if stride is None else stride

        max_start = len(self.tokens) - seq_len - 1
        if max_start < 0:
            raise ValueError(
                f"Corpus too short ({len(self.tokens)} tokens) for seq_len={seq_len}"
            )
        self.starts = list(range(0, max_start + 1, self.stride))

    def __len__(self) -> int:
        return len(self.starts)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        start = self.starts[index]
        chunk = self.tokens[start : start + self.seq_len + 1]
        return chunk[:-1], chunk[1:]


def save_checkpoint(
    path: str | Path,
    model: EnergyTransformerLM | HybridCRAMEnergyLM,
    optimizer: torch.optim.Optimizer | None = None,
    step: int = 0,
    extra: dict[str, Any] | None = None,
) -> None:
    """Save portable model + config + optimizer checkpoint (local or Colab/Kaggle)."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    arch = "hybrid_cram" if isinstance(model, HybridCRAMEnergyLM) else "energy_lm"
    payload: dict[str, Any] = {
        "arch": arch,
        "config": model.config.to_dict(),
        "model_state": model.state_dict(),
        "step": step,
    }
    if optimizer is not None:
        payload["optimizer_state"] = optimizer.state_dict()
    if extra is not None:
        payload["extra"] = extra
    torch.save(payload, out_path)


def load_checkpoint(
    path: str | Path,
    device: str | torch.device = "cpu",
) -> tuple[EnergyTransformerLM | HybridCRAMEnergyLM, dict[str, Any]]:
    """Restore an EnergyTransformerLM or HybridCRAMEnergyLM from a saved checkpoint."""
    ckpt = torch.load(Path(path), map_location=device, weights_only=False)
    arch = ckpt.get("arch", "energy_lm")
    if arch == "hybrid_cram":
        config = HybridCRAMConfig.from_dict(ckpt["config"])
        model: EnergyTransformerLM | HybridCRAMEnergyLM = HybridCRAMEnergyLM(config).to(device)
    else:
        config_et = EnergyLMConfig.from_dict(ckpt["config"])
        model = EnergyTransformerLM(config_et).to(device)
    model.load_state_dict(ckpt["model_state"])
    return model, ckpt
