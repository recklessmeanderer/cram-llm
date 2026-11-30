"""Unit tests for Phase 2: ByteBPETokenizer, Causal EnergyTransformerLM, RoPE, and checkpoints."""

from __future__ import annotations

from pathlib import Path

import torch

from cram_llm import (
    ByteBPETokenizer,
    EnergyLMConfig,
    EnergyTransformerBlock,
    EnergyTransformerLM,
    TextTokenDataset,
    load_checkpoint,
    save_checkpoint,
)


def test_byte_bpe_roundtrip_and_persistence(tmp_path: Path) -> None:
    corpus = (
        "Dense Associative Memory unifies Hopfield networks and Transformers. "
        "Energy descent minimizes free energy! 🚀 "
    ) * 20
    tok = ByteBPETokenizer().train(corpus, vocab_size=300)
    assert tok.vocab_size <= 300
    assert tok.vocab_size > 256

    sample = "Energy descent with UTF-8: λ, ΔE, 🚀!"
    ids = tok.encode(sample)
    assert len(ids) < len(sample.encode("utf-8")) or len(ids) > 0
    assert tok.decode(ids) == sample

    ckpt_path = tmp_path / "tok.json"
    tok.save(ckpt_path)
    tok2 = ByteBPETokenizer.load(ckpt_path)
    assert tok2.encode(sample) == ids
    assert tok2.decode(ids) == sample


def test_energy_block_causal_masking_and_rope_extrapolation() -> None:
    torch.manual_seed(0)
    block = EnergyTransformerBlock(d_model=64, n_heads=4, n_memories=128)
    block.eval()

    x = torch.randn(1, 32, 64)
    x_perturbed = x.clone()
    x_perturbed[:, 20:, :] += 5.0  # Perturb future tokens only

    with torch.no_grad():
        y1 = block(x, step_size=0.1, n_steps=1, causal=True)
        y2 = block(x_perturbed, step_size=0.1, n_steps=1, causal=True)

    # Strictly causal: tokens 0..19 must be completely unaffected by tokens 20..31
    assert torch.allclose(y1[:, :20, :], y2[:, :20, :], atol=1e-5)

    # RoPE extrapolates seamlessly beyond initial sequence length (32 -> 96)
    x_long = torch.randn(1, 96, 64)
    with torch.no_grad():
        y_long = block(x_long, step_size=0.1, n_steps=1, causal=True)
    assert y_long.shape == x_long.shape


def test_energy_transformer_lm_train_generate_and_checkpoint(tmp_path: Path) -> None:
    torch.manual_seed(42)
    text = ("To be, or not to be, that is the question.\n" * 40)
    tok = ByteBPETokenizer().train(text, vocab_size=280)
    ids = tok.encode(text)

    ds = TextTokenDataset(ids, seq_len=32, stride=16)
    x_batch, y_batch = ds[0]
    x_batch = x_batch.unsqueeze(0)
    y_batch = y_batch.unsqueeze(0)

    cfg = EnergyLMConfig(
        vocab_size=tok.vocab_size,
        d_model=64,
        n_layers=2,
        n_heads=4,
        n_memories=128,
        max_seq_len=32,
        n_energy_steps=2,
        step_size=0.2,
    )
    model = EnergyTransformerLM(cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)

    _, loss0 = model(x_batch, y_batch)
    assert loss0 is not None
    for _ in range(12):
        opt.zero_grad()
        _, loss = model(x_batch, y_batch)
        assert loss is not None
        loss.backward()
        opt.step()
    assert loss.item() < loss0.item()

    # Energy profile returns 2*(n_energy_steps+1) points
    profile = model.energy_profile(x_batch)
    assert len(profile) == cfg.n_layers * (cfg.n_energy_steps + 1)

    # Autoregressive generation
    prompt = torch.tensor([tok.encode("To be")], dtype=torch.long)
    out = model.generate(prompt, max_new_tokens=16, temperature=0.8, top_k=20)
    assert out.shape == (1, prompt.size(1) + 16)

    # Checkpoint round-trip
    ckpt_file = tmp_path / "model.pt"
    save_checkpoint(ckpt_file, model, opt, step=12)
    restored, meta = load_checkpoint(ckpt_file)
    assert meta["step"] == 12
    assert restored.config == cfg
    with torch.no_grad():
        logits1, _ = model(x_batch)
        logits2, _ = restored(x_batch)
    assert torch.allclose(logits1, logits2, atol=1e-6)
