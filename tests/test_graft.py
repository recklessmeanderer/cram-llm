"""Unit tests for Phase 6: CRAMGraftedModel (zero-init equivalence, frozen base, adapter save/load)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from cram_llm.graft import CRAMGraftConfig, CRAMGraftedModel


class _DummyDecoderLayer(nn.Module):
    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.proj = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, None]:
        return x + 0.1 * self.proj(x), None


class _DummyCausalLM(nn.Module):
    """Minimal HuggingFace-style CausalLM exposing `.model.layers` for fast offline tests."""

    def __init__(self, vocab_size: int = 32, d_model: int = 48, n_layers: int = 4) -> None:
        super().__init__()
        self.emb = nn.Embedding(vocab_size, d_model)
        self.model = nn.Module()
        self.model.layers = nn.ModuleList([_DummyDecoderLayer(d_model) for _ in range(n_layers)])
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

    def forward(self, input_ids: torch.Tensor, labels: torch.Tensor | None = None) -> Any:
        x = self.emb(input_ids)
        for layer in self.model.layers:
            x, _ = layer(x)
        logits = self.lm_head(x)
        if labels is None:
            return logits
        loss = nn.functional.cross_entropy(
            logits[:, :-1, :].reshape(-1, logits.size(-1)),
            labels[:, 1:].reshape(-1),
            ignore_index=-100,
        )
        return type("_Out", (), {"logits": logits, "loss": loss})()


def test_cram_graft_zero_init_equivalence_training_and_adapter_io(tmp_path: Path) -> None:
    torch.manual_seed(0)
    base = _DummyCausalLM(vocab_size=32, d_model=48, n_layers=4)
    x = torch.randint(0, 32, (2, 10))

    with torch.no_grad():
        base_logits = base(x).clone()

    cfg = CRAMGraftConfig(
        base_model_id="dummy-coder",
        d_model=48,
        graft_layers=(1, 3),
        num_slots=8,
        num_states=4,
        cram_steps=3,
        init_gate=0.0,
    )
    grafted = CRAMGraftedModel(base_model=base, config=cfg, freeze_base=True)

    # 1. Zero-init gate guarantees bit-identical output to the base model at step 0
    with torch.no_grad():
        graft_logits_0 = grafted(x)
    assert torch.allclose(base_logits, graft_logits_0, atol=1e-6)

    # 2. Only CRAM adapter params are trainable (base model stays completely frozen)
    assert all(not p.requires_grad for p in grafted.base_model.parameters())
    assert all(p.requires_grad for p in grafted.cram_adapters.parameters())
    assert grafted.num_trainable_parameters() > 0

    # 3. Training updates CRAM gates & weights cleanly without touching base weights
    opt = torch.optim.AdamW(grafted.trainable_parameters(), lr=1e-2)
    targets = torch.randint(0, 32, (2, 10))
    for _ in range(5):
        opt.zero_grad()
        logits = grafted(x)
        loss = nn.functional.cross_entropy(logits.reshape(-1, 32), targets.reshape(-1))
        loss.backward()
        opt.step()

    with torch.no_grad():
        graft_logits_trained = grafted(x)
    assert not torch.allclose(base_logits, graft_logits_trained)

    # 4. Compact adapter save/load round-trip + dynamic test-time CRAM steps
    adapter_file = tmp_path / "cram_adapter.pt"
    grafted.save_adapter(adapter_file, extra={"step": 5})
    assert adapter_file.exists()

    grafted2 = CRAMGraftedModel(base_model=base, config=cfg, freeze_base=True)
    meta = grafted2.load_adapter(adapter_file)
    assert meta["extra"]["step"] == 5
    grafted.set_cram_steps(6)
    grafted2.set_cram_steps(6)
    with torch.no_grad():
        assert torch.allclose(grafted(x), grafted2(x), atol=1e-6)


def test_online_cram_learner_updates_and_saves_replay(tmp_path: Path) -> None:
    from cram_llm.online_learner import OnlineCRAMLearner

    class _DummyTok:
        eos_token = "<|end|>"

        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            return [ord(c) % 32 for c in text]

    torch.manual_seed(1)
    base = _DummyCausalLM(vocab_size=32, d_model=48, n_layers=4)
    cfg = CRAMGraftConfig(base_model_id="dummy", d_model=48, graft_layers=(1, 3), num_slots=8, num_states=4)
    grafted = CRAMGraftedModel(base, cfg, freeze_base=True)

    adapter_file = tmp_path / "online_adapter.pt"
    replay_file = tmp_path / "replay.jsonl"
    learner = OnlineCRAMLearner(grafted, _DummyTok(), adapter_path=adapter_file, replay_path=replay_file, lr=1e-2)

    res1 = learner.learn_interaction("What is CRAM?", "Compact Reasoning Associative Memory", steps=2)
    assert res1["ok"] is True
    assert res1["total_updates"] == 2
    assert adapter_file.exists()
    assert replay_file.exists()

    # Second interaction exercises replay interleaving
    res2 = learner.learn_interaction("Reverse a list", "lst[::-1]", steps=2)
    assert res2["ok"] is True
    assert res2["replay_size"] == 2
    assert res2["total_updates"] == 4
