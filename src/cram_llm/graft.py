"""CRAM-Grafted Pretrained Backbone (e.g., Qwen2.5-Coder-1.5B-Instruct + Latent CRAM).

Grafts `LatentCRAMReasoningLayer` modules onto selected decoder layers of any
HuggingFace CausalLM via forward hooks:
- Zero-initialized residual gate (`init_gate=0.0`) guarantees step-0 outputs
  are bit-identical to the pretrained base model.
- Base model weights stay frozen by default, so training on Colab A100 takes
  ~15-25 minutes and saved adapter checkpoints are only ~15-25 MB!
- Preserves native HuggingFace KV caching (`use_cache=True`), RoPE, SDPA,
  and `.generate()` with zero monkey-patching of attention layers.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from cram_llm.hybrid_lm import LatentCRAMReasoningLayer


@dataclass
class CRAMGraftConfig:
    """Configuration for grafting Latent CRAM layers onto a pretrained CausalLM."""

    base_model_id: str = "Qwen/Qwen2.5-Coder-1.5B-Instruct"
    d_model: int = 1536
    graft_layers: tuple[int, ...] = (8, 16, 23)
    num_slots: int = 32
    num_states: int = 8
    cram_steps: int = 4
    cram_lr: float = 0.4
    init_gate: float = 0.0
    lora_r: int = 0
    lora_alpha: int = 32
    lora_target_modules: tuple[str, ...] = ("q_proj", "k_proj", "v_proj", "o_proj")

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["graft_layers"] = list(self.graft_layers)
        d["lora_target_modules"] = list(self.lora_target_modules)
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CRAMGraftConfig:
        data = dict(data)
        if "graft_layers" in data:
            data["graft_layers"] = tuple(data["graft_layers"])
        if "lora_target_modules" in data:
            data["lora_target_modules"] = tuple(data["lora_target_modules"])
        return cls(**data)


def _resolve_decoder_layers(base_model: nn.Module) -> nn.ModuleList:
    """Locate the transformer layer list across Qwen2 / Llama / PEFT-wrapped models."""
    for attr_path in (
        ("base_model", "model", "model", "layers"),  # PEFT-wrapped Qwen2 / Llama
        ("base_model", "model", "transformer", "h"),  # PEFT-wrapped GPT
        ("model", "layers"),
        ("transformer", "h"),
        ("layers",),
    ):
        obj: Any = base_model
        ok = True
        for name in attr_path:
            if hasattr(obj, name):
                obj = getattr(obj, name)
            else:
                ok = False
                break
        if ok and isinstance(obj, nn.ModuleList):
            return obj
    raise AttributeError(
        f"Could not find decoder nn.ModuleList on {type(base_model).__name__}. "
        "Expected `.model.layers`, `.transformer.h`, or `.layers`."
    )


class CRAMGraftedModel(nn.Module):
    """Wraps a pretrained CausalLM with grafted `LatentCRAMReasoningLayer` adapters."""

    def __init__(
        self,
        base_model: nn.Module,
        config: CRAMGraftConfig,
        freeze_base: bool = True,
    ) -> None:
        super().__init__()
        self.base_model = base_model
        self.config = config
        self.runtime_cram_steps: int | None = None
        self.runtime_energy_tol: float | None = 1e-4
        self._hooks: list[Any] = []

        if freeze_base:
            for name, p in self.base_model.named_parameters():
                if "lora_" not in name:
                    p.requires_grad = False

        layers = _resolve_decoder_layers(self.base_model)
        n_layers = len(layers)
        valid_indices = [idx for idx in config.graft_layers if 0 <= idx < n_layers]
        if not valid_indices:
            raise ValueError(
                f"No valid graft_layers {config.graft_layers} for model with {n_layers} layers"
            )

        # Keep CRAM adapters in float32 for crisp energy-descent numerical stability
        self.cram_adapters = nn.ModuleDict(
            {
                str(idx): LatentCRAMReasoningLayer(
                    d_model=config.d_model,
                    num_slots=config.num_slots,
                    num_states=config.num_states,
                    cram_steps=config.cram_steps,
                    cram_lr=config.cram_lr,
                    init_gate=config.init_gate,
                )
                for idx in valid_indices
            }
        )

        # Match device of the base model
        base_device = next(self.base_model.parameters()).device
        self.cram_adapters.to(device=base_device, dtype=torch.float32)

        # Attach forward hooks to each selected decoder layer
        for idx in valid_indices:
            adapter = self.cram_adapters[str(idx)]

            def _make_hook(cram_mod: LatentCRAMReasoningLayer):
                def _hook(_module: nn.Module, _inp: Any, output: Any) -> Any:
                    if isinstance(output, tuple):
                        h = output[0]
                        orig_dtype = h.dtype
                        h_out = cram_mod(
                            h.to(dtype=torch.float32),
                            cram_steps=self.runtime_cram_steps,
                            energy_tol=None if self.training else self.runtime_energy_tol,
                        ).to(dtype=orig_dtype)
                        return (h_out,) + output[1:]
                    orig_dtype = output.dtype
                    return cram_mod(
                        output.to(dtype=torch.float32),
                        cram_steps=self.runtime_cram_steps,
                        energy_tol=None if self.training else self.runtime_energy_tol,
                    ).to(dtype=orig_dtype)

                return _hook

            self._hooks.append(layers[idx].register_forward_hook(_make_hook(adapter)))

    def set_cram_steps(self, steps: int | None) -> None:
        """Dynamically override test-time CRAM reasoning steps (None = config default)."""
        self.runtime_cram_steps = steps

    def trainable_parameters(self) -> list[nn.Parameter]:
        return [p for p in self.parameters() if p.requires_grad]

    def num_trainable_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def forward(self, *args: Any, **kwargs: Any) -> Any:
        return self.base_model(*args, **kwargs)

    @torch.no_grad()
    def generate(self, *args: Any, **kwargs: Any) -> Any:
        self.eval()
        return self.base_model.generate(*args, **kwargs)  # type: ignore[operator]

    def save_adapter(self, path: str | Path, extra: dict[str, Any] | None = None) -> Path:
        """Save ONLY the compact CRAM (+ optional LoRA) adapter weights (~15-35 MB)."""
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        lora_state = {
            k: v.detach().cpu()
            for k, v in self.base_model.state_dict().items()
            if "lora_" in k
        }
        payload: dict[str, Any] = {
            "graft_config": self.config.to_dict(),
            "cram_adapters": self.cram_adapters.state_dict(),
        }
        if lora_state:
            payload["lora_state"] = lora_state
        if extra is not None:
            payload["extra"] = extra
        torch.save(payload, out_path)
        return out_path

    def load_adapter(self, path: str | Path) -> dict[str, Any]:
        """Load trained CRAM (+ optional LoRA) adapter weights into this grafted model."""
        device = next(self.cram_adapters.parameters()).device
        payload = torch.load(Path(path), map_location=device, weights_only=False)
        self.cram_adapters.load_state_dict(payload["cram_adapters"])
        if "lora_state" in payload:
            self.base_model.load_state_dict(payload["lora_state"], strict=False)
        return payload

    @classmethod
    def from_pretrained(
        cls,
        base_model_id: str = "Qwen/Qwen2.5-Coder-1.5B-Instruct",
        adapter_path: str | Path | None = None,
        graft_layers: tuple[int, ...] | None = None,
        num_slots: int = 32,
        num_states: int = 8,
        cram_steps: int = 4,
        lora_r: int = 0,
        lora_alpha: int = 32,
        torch_dtype: torch.dtype | str = "auto",
        device_map: str | dict[str, Any] | None = "auto",
        freeze_base: bool = True,
    ) -> tuple[CRAMGraftedModel, Any]:
        """Load a HuggingFace base model + tokenizer and graft CRAM (+ optional LoRA) onto it."""
        from transformers import AutoModelForCausalLM, AutoTokenizer

        adapter_payload: dict[str, Any] | None = None
        if adapter_path is not None and Path(adapter_path).exists():
            adapter_payload = torch.load(Path(adapter_path), map_location="cpu", weights_only=False)
            cfg_dict = adapter_payload["graft_config"]
            # Respect an explicit local base_model path (e.g., abliterated local copy)
            if not Path(base_model_id).exists():
                base_model_id = cfg_dict.get("base_model_id", base_model_id)

        tokenizer = AutoTokenizer.from_pretrained(base_model_id)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        base_model = AutoModelForCausalLM.from_pretrained(
            base_model_id,
            torch_dtype=torch_dtype,
            device_map=device_map,
        )

        if adapter_payload is not None:
            config = CRAMGraftConfig.from_dict(adapter_payload["graft_config"])
        else:
            d_model = int(base_model.config.hidden_size)
            n_layers = int(base_model.config.num_hidden_layers)
            if graft_layers is None:
                graft_layers = (n_layers // 3, (2 * n_layers) // 3, n_layers - 2)
            config = CRAMGraftConfig(
                base_model_id=base_model_id,
                d_model=d_model,
                graft_layers=graft_layers,
                num_slots=num_slots,
                num_states=num_states,
                cram_steps=cram_steps,
                init_gate=0.0,
                lora_r=lora_r,
                lora_alpha=lora_alpha,
            )

        if config.lora_r > 0:
            from peft import LoraConfig, get_peft_model

            peft_cfg = LoraConfig(
                r=config.lora_r,
                lora_alpha=config.lora_alpha,
                target_modules=list(config.lora_target_modules),
                lora_dropout=0.05,
                bias="none",
                task_type="CAUSAL_LM",
            )
            base_model = get_peft_model(base_model, peft_cfg)

        grafted = cls(base_model=base_model, config=config, freeze_base=freeze_base)
        if adapter_payload is not None:
            grafted.cram_adapters.load_state_dict(adapter_payload["cram_adapters"])
            if "lora_state" in adapter_payload:
                grafted.base_model.load_state_dict(adapter_payload["lora_state"], strict=False)
        return grafted, tokenizer
