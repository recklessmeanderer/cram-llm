"""Unit tests for Phase 4: KV-cached decoding, MemmapTokenDataset, DistillationLoss, and Trainer."""

from __future__ import annotations

from pathlib import Path

import torch

from cram_llm import (
    AssistantSFTDataset,
    BookLibrary,
    ByteBPETokenizer,
    EnergyLMConfig,
    EnergyTransformerLM,
    FastBPETokenizer,
    HybridCRAMConfig,
    HybridCRAMEnergyLM,
    MemmapTokenDataset,
    TrainConfig,
    Trainer,
    distillation_loss,
    load_tokenizer,
)
from cram_llm.corpus import format_smoltalk_conversation
from cram_llm.energy_transformer import apply_repetition_penalty


def test_kv_cache_matches_uncached_energy_lm() -> None:
    torch.manual_seed(0)
    cfg = EnergyLMConfig(
        vocab_size=64, d_model=48, n_layers=2, n_heads=4, n_memories=96, max_seq_len=32, n_energy_steps=2
    )
    model = EnergyTransformerLM(cfg)
    model.eval()

    prompt = torch.randint(0, 64, (2, 10))
    out_uncached = model.generate(prompt, max_new_tokens=8, temperature=0.0, use_cache=False)
    out_cached = model.generate(prompt, max_new_tokens=8, temperature=0.0, use_cache=True)
    assert torch.equal(out_uncached, out_cached)


def test_kv_cache_matches_uncached_hybrid_cram_lm() -> None:
    torch.manual_seed(1)
    cfg = HybridCRAMConfig(
        vocab_size=64,
        d_model=48,
        n_layers=3,
        n_heads=4,
        n_memories=96,
        max_seq_len=32,
        cram_layers=(1,),
        num_slots=8,
        num_states=4,
        cram_steps=3,
    )
    model = HybridCRAMEnergyLM(cfg)
    model.eval()

    prompt = torch.randint(0, 64, (2, 10))
    out_uncached = model.generate(
        prompt, max_new_tokens=8, temperature=0.0, cram_steps=4, energy_tol=None, use_cache=False
    )
    out_cached = model.generate(
        prompt, max_new_tokens=8, temperature=0.0, cram_steps=4, energy_tol=None, use_cache=True
    )
    assert torch.equal(out_uncached, out_cached)


def test_distillation_loss_masking_and_gradients() -> None:
    torch.manual_seed(2)
    student = torch.randn(2, 6, 32, requires_grad=True)
    teacher = torch.randn(2, 6, 32)
    targets = torch.tensor([[1, 2, -100, -100, 5, 6], [0, -100, 3, 4, 5, -100]])

    loss = distillation_loss(student, teacher, targets, temperature=2.0, alpha=0.5)
    assert torch.isfinite(loss)
    loss.backward()
    assert student.grad is not None
    # Masked positions must receive zero gradient
    assert torch.allclose(student.grad[0, 2], torch.zeros(32))
    assert torch.allclose(student.grad[1, 1], torch.zeros(32))


def test_memmap_dataset_and_resumable_trainer(tmp_path: Path) -> None:
    torch.manual_seed(3)
    shard_path = MemmapTokenDataset.write_shard(
        list(range(64)) * 8, tmp_path / "train.bin"
    )
    ds = MemmapTokenDataset(shard_path, seq_len=16, stride=8)
    assert len(ds) > 10
    x, y = ds[0]
    assert x.shape == (16,) and y.shape == (16,)
    assert torch.equal(x[1:], y[:-1])

    cfg = HybridCRAMConfig(
        vocab_size=64, d_model=32, n_layers=2, n_heads=4, n_memories=64, max_seq_len=16, cram_layers=(0,), num_slots=4, num_states=4, cram_steps=2
    )
    model = HybridCRAMEnergyLM(cfg)
    tcfg = TrainConfig(
        max_steps=4,
        batch_size=4,
        grad_accum_steps=2,
        eval_every=2,
        save_every=4,
        checkpoint_dir=str(tmp_path / "ckpts"),
        run_name="smoke",
    )
    trainer = Trainer(model, ds, val_ds=ds, config=tcfg, device="cpu")
    hist = trainer.train(verbose=False)
    assert trainer.step == 4
    assert len(hist["train_loss"]) == 4

    # Resume to step 6 from saved checkpoint
    ckpt = tmp_path / "ckpts" / "smoke_latest.pt"
    assert ckpt.exists()
    tcfg.max_steps = 6
    trainer2 = Trainer(HybridCRAMEnergyLM(cfg), ds, val_ds=ds, config=tcfg, device="cpu")
    assert trainer2.resume_if_exists(ckpt)
    assert trainer2.step == 4
    trainer2.train(verbose=False)
    assert trainer2.step == 6


def test_fast_bpe_and_auto_load_tokenizer(tmp_path: Path) -> None:
    corpus = [
        format_smoltalk_conversation(
            [
                {"role": "user", "content": "Hello! How does CRAM work?"},
                {"role": "assistant", "content": "CRAM descends mean-field free energy!"},
            ]
        )
    ] * 25

    fast_tok = FastBPETokenizer().train(corpus, vocab_size=320)
    assert fast_tok.vocab_size <= 320
    sample = "<|user|>\nHello! How does CRAM work?\n<|assistant|>\n"
    ids = fast_tok.encode(sample)
    assert fast_tok.decode(ids) == sample

    fast_path = tmp_path / "fast_tok.json"
    fast_tok.save(fast_path)
    loaded_fast = load_tokenizer(fast_path)
    assert isinstance(loaded_fast, FastBPETokenizer)
    assert loaded_fast.encode(sample) == ids

    py_tok = ByteBPETokenizer().train(corpus[0] * 5, vocab_size=270)
    py_path = tmp_path / "py_tok.json"
    py_tok.save(py_path)
    loaded_py = load_tokenizer(py_path)
    assert isinstance(loaded_py, ByteBPETokenizer)
    assert loaded_py.decode(loaded_py.encode(sample)) == sample


def test_repetition_penalty_and_assistant_sft_masking(tmp_path: Path) -> None:
    logits = torch.tensor([[2.0, -2.0, 1.5, 0.0]])
    seen = torch.tensor([[0, 1]])
    penalized = apply_repetition_penalty(logits, seen, penalty=2.0)
    assert torch.allclose(penalized, torch.tensor([[1.0, -4.0, 1.5, 0.0]]))

    # AssistantSFTDataset: tokens: 1=<|user|>, 2=<|assistant|>, 3=<|end|>
    seq = [1, 10, 11, 2, 20, 21, 3, 1, 12, 13, 2, 22, 3, 1, 14]
    shard = MemmapTokenDataset.write_shard(seq, tmp_path / "sft.bin")
    ds = AssistantSFTDataset(
        shard, assistant_token_id=2, end_token_id=3, user_token_id=1, seq_len=12, stride=1
    )
    x, y = ds[0]
    # Positions before token 2 (idx 0,1,2 -> tokens 1,10,11) must be masked (-100)
    assert (y[:3] == -100).all()
    # Positions inside assistant span (idx 3,4,5,6 -> predicting 20,21,3,1) are unmasked up to end
    assert y[3].item() == 20
    assert y[4].item() == 21
    assert y[5].item() == 3
    # User tokens after <|end|> (idx 7,8,9 -> tokens 1,12,13) must be masked again
    assert (y[7:10] == -100).all()


def test_v2_asymmetric_hybrid_cram_causality_and_kv_cache() -> None:
    torch.manual_seed(9)
    cfg = HybridCRAMConfig(
        vocab_size=64,
        d_model=48,
        n_layers=3,
        n_heads=4,
        n_memories=96,
        max_seq_len=32,
        cram_layers=(1,),
        num_slots=8,
        num_states=4,
        cram_steps=3,
        asymmetric_attn=True,
    )
    model = HybridCRAMEnergyLM(cfg)
    model.eval()

    prompt = torch.randint(0, 64, (2, 10))
    # Causality check
    prompt_fut = prompt.clone()
    prompt_fut[:, 6:] = (prompt_fut[:, 6:] + 1) % 64
    with torch.no_grad():
        l1, _ = model(prompt)
        l2, _ = model(prompt_fut)
    assert torch.allclose(l1[:, :6, :], l2[:, :6, :], atol=1e-5)

    # Bit-exact KV cache check for asymmetric (k, v) cache + Latent CRAM
    out_unc = model.generate(
        prompt, max_new_tokens=8, temperature=0.0, repetition_penalty=1.2, energy_tol=None, use_cache=False
    )
    out_cac = model.generate(
        prompt, max_new_tokens=8, temperature=0.0, repetition_penalty=1.2, energy_tol=None, use_cache=True
    )
    assert torch.equal(out_unc, out_cac)


def test_book_library_bm25_and_iterable_trainer(tmp_path: Path) -> None:
    books_dir = tmp_path / "books"
    books_dir.mkdir()
    (books_dir / "physics.md").write_text(
        "Hopfield networks store associative memories as local minima of an energy landscape.",
        encoding="utf-8",
    )
    (books_dir / "cooking.txt").write_text(
        "Sourdough bread fermentation relies on wild yeast and lactic acid bacteria.",
        encoding="utf-8",
    )

    lib = BookLibrary()
    assert lib.add_directory(books_dir) == 2
    hits = lib.search("How do Hopfield networks store memories?", top_k=1)
    assert len(hits) == 1
    assert hits[0].source == "physics.md"
    ctx = lib.format_context("Hopfield energy landscape", top_k=1)
    assert "<|context|>" in ctx and "[physics.md | full]" in ctx

    # Verify Trainer handles IterableDataset seamlessly (shuffle=False)
    class DummyStream(torch.utils.data.IterableDataset):
        def __iter__(self):
            while True:
                t = torch.randint(0, 32, (17,))
                yield t[:-1], t[1:]

    cfg = HybridCRAMConfig(
        vocab_size=32, d_model=32, n_layers=1, n_heads=2, n_memories=64, max_seq_len=16,
        cram_layers=(0,), num_slots=4, num_states=4, cram_steps=2, asymmetric_attn=True,
    )
    tcfg = TrainConfig(max_steps=2, batch_size=2, grad_accum_steps=1, save_every=0, eval_every=10)
    trainer = Trainer(HybridCRAMEnergyLM(cfg), DummyStream(), config=tcfg, device="cpu")
    trainer.train(verbose=False)
    assert trainer.step == 2


def test_delegation_sft_and_openai_server_completion() -> None:
    from cram_llm.delegation_sft import format_delegation_pair
    from cram_llm.server import generate_chat_completion

    trace = format_delegation_pair("Reverse a string", "def rev(s: str) -> str:\n    return s[::-1]")
    assert "<|user|>" in trace and "<|assistant|>" in trace and "def rev" in trace

    tok = FastBPETokenizer().train([trace] * 10, vocab_size=300)
    cfg = HybridCRAMConfig(
        vocab_size=tok.vocab_size, d_model=32, n_layers=1, n_heads=2, n_memories=64,
        max_seq_len=64, cram_layers=(0,), num_slots=4, num_states=4, cram_steps=2, asymmetric_attn=True,
    )
    model = HybridCRAMEnergyLM(cfg).eval()
    text, p_toks, c_toks = generate_chat_completion(
        model,
        tok,
        messages=[
            {"role": "system", "content": "Return Python code only."},
            {"role": "user", "content": "Reverse a string"},
        ],
        device=torch.device("cpu"),
        max_tokens=12,
        temperature=0.0,
    )
    assert isinstance(text, str)
    assert p_toks > 0 and c_toks > 0
