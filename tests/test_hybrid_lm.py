"""Unit tests for Phase 3: LatentCRAMReasoningLayer, HybridCRAMEnergyLM, and reasoning benchmarks."""

from __future__ import annotations

from pathlib import Path

import torch

from cram_llm import (
    ByteBPETokenizer,
    HybridCRAMConfig,
    HybridCRAMEnergyLM,
    LatentCRAMReasoningLayer,
    TextTokenDataset,
    build_reasoning_corpus,
    load_checkpoint,
    save_checkpoint,
)


def test_latent_cram_strictly_causal_and_descends_energy() -> None:
    torch.manual_seed(0)
    layer = LatentCRAMReasoningLayer(d_model=64, num_slots=8, num_states=4, cram_steps=6)
    layer.eval()

    x = torch.randn(1, 24, 64)
    x_perturbed = x.clone()
    x_perturbed[:, 12:, :] += 10.0

    with torch.no_grad():
        y1, trace = layer(x, cram_steps=6, return_energy_trace=True)
        y2 = layer(x_perturbed, cram_steps=6)

    # Strictly causal: tokens 0..11 must be bit-identical
    assert torch.allclose(y1[:, :12, :], y2[:, :12, :], atol=1e-6)
    # Energy trace records initial + every step
    assert len(trace) == 7
    assert trace[-1] <= trace[0]


def test_hybrid_cram_lm_causal_extrapolation_train_and_checkpoint(tmp_path: Path) -> None:
    torch.manual_seed(42)
    text, pairs = build_reasoning_corpus(num_samples=80, task="mixed", seed=7)
    assert len(pairs) == 80
    assert "=>" in pairs[0][0]

    tok = ByteBPETokenizer().train(text, vocab_size=300)
    ids = tok.encode(text)
    ds = TextTokenDataset(ids, seq_len=48, stride=24)
    xb, yb = ds[0]
    xb = xb.unsqueeze(0)
    yb = yb.unsqueeze(0)

    cfg = HybridCRAMConfig(
        vocab_size=tok.vocab_size,
        d_model=64,
        n_layers=3,
        n_heads=4,
        n_memories=128,
        max_seq_len=48,
        cram_layers=(1,),
        num_slots=8,
        num_states=4,
        cram_steps=3,
    )
    model = HybridCRAMEnergyLM(cfg)
    model.eval()

    # Verify full-model causality
    xb_fut = xb.clone()
    xb_fut[:, 24:] = (xb_fut[:, 24:] + 1) % tok.vocab_size
    with torch.no_grad():
        l1, _ = model(xb)
        l2, _ = model(xb_fut)
    assert torch.allclose(l1[:, :24, :], l2[:, :24, :], atol=1e-5)

    # Verify RoPE + Latent CRAM works at 2x training sequence length (96 > 48)
    x_long = torch.randint(0, tok.vocab_size, (1, 96))
    with torch.no_grad():
        l_long, _ = model(x_long, cram_steps=6)
    assert l_long.shape == (1, 96, tok.vocab_size)

    # Verify training decreases loss
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    _, loss0 = model(xb, yb)
    assert loss0 is not None
    for _ in range(10):
        opt.zero_grad()
        _, loss = model(xb, yb)
        assert loss is not None
        loss.backward()
        opt.step()
    assert loss.item() < loss0.item()

    # Verify diagnostics & generation with test-time step scaling
    diag = model.energy_diagnostics(xb, cram_steps=5)
    assert 1 in diag["cram_traces"]
    assert len(diag["cram_traces"][1]) == 6

    prompt = torch.tensor([tok.encode(pairs[0][0])], dtype=torch.long)
    gen = model.generate(prompt, max_new_tokens=8, temperature=0.0, cram_steps=6)
    assert gen.shape == (1, prompt.size(1) + 8)

    # Verify checkpoint round-trip preserves HybridCRAMEnergyLM architecture
    ckpt_path = tmp_path / "hybrid.pt"
    save_checkpoint(ckpt_path, model, opt, step=10)
    restored, meta = load_checkpoint(ckpt_path)
    assert isinstance(restored, HybridCRAMEnergyLM)
    assert meta["step"] == 10
    assert restored.config == cfg
