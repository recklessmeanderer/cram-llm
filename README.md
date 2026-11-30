# cram-llm

From-scratch **CRAM (Compact Reasoning Associative Memory)** & **Energy Transformer (Dense Associative Memory)** LLM in PyTorch — designed to start locally on a 6 GB Quadro P3000 (`sm_61`) and scale cleanly via Jupyter / cloud GPU notebooks.

## Architecture Vision (Design C: Energy-Based Unification)
1. **Phase 1 — CRAM on Sudoku ([`cram.py`](src/cram_llm/cram.py), [`01_cram_sudoku.ipynb`](notebooks/01_cram_sudoku.ipynb)):** Continuous Hopfield–Tank mean-field energy model trained via L1-sparse Pseudolikelihood (no BPTT) + Focused Gibbs Search (95.3% unseen Sudoku solve rate in ~3.5s training on P3000).
2. **Phase 2 — Causal Energy Transformer Backbone ([`energy_transformer.py`](src/cram_llm/energy_transformer.py), [`tokenizer.py`](src/cram_llm/tokenizer.py), [`02_energy_transformer_lm.ipynb`](notebooks/02_energy_transformer_lm.ipynb)):** From-scratch Byte-BPE tokenizer + analytical Dense Associative Memory attention (causal SDPA + RoPE) + Hopfield FFN energy descent.
3. **Phase 3 — Unified Hybrid CRAM + Energy Transformer LLM ([`hybrid_lm.py`](src/cram_llm/hybrid_lm.py), [`reasoning_bench.py`](src/cram_llm/reasoning_bench.py), [`03_hybrid_cram_energy_lm.ipynb`](notebooks/03_hybrid_cram_energy_lm.ipynb)):** Strictly causal per-token Latent CRAM reasoning layers decoupled from sequence length $L$, supporting test-time CRAM step scaling and early stopping.
4. **Phase 4 — Scale, Distillation & Fast Local Chat ([`trainer.py`](src/cram_llm/trainer.py), [`distill.py`](src/cram_llm/distill.py), [`chat.py`](src/cram_llm/chat.py), [`04_scale_and_distill.ipynb`](notebooks/04_scale_and_distill.ipynb)):** `O(L)` KV-cached decoding, zero-RAM `MemmapTokenDataset`, hardware-aware AMP (`float32` on Pascal P3000, `float16` on T4, `bfloat16` on A100+), zero-cost local `llama-server` teacher trace harvesting, and an interactive chat CLI (`uv run python -m cram_llm.chat`).

## Quick Start

```bash
cd /home/brandon/cram-llm
uv sync
uv run pytest
uv run jupyter lab notebooks/01_cram_sudoku.ipynb
```

## Hardware Notes (Quadro P3000, 6 GB VRAM)
- `pyproject.toml` pins `torch>=2.5.1,<2.7.0` on `pytorch-cu124` to preserve NVIDIA Pascal (`sm_61`) CUDA kernel support.
- If `llama-server` is currently occupying GPU VRAM, Phase 1 CRAM still trains in seconds on CPU (or stop `llama-server` briefly to run on CUDA).
- Core code lives in `src/cram_llm/`; notebooks in `notebooks/` are thin interactive runners so the same code runs locally or on Kaggle/Colab without rewriting cells.
