"""Unit tests for CRAM, Sudoku utilities, and EnergyTransformerBlock."""

from __future__ import annotations

import numpy as np
import torch

from cram_llm import (
    CRAM,
    EnergyTransformerBlock,
    SudokuDataset,
    count_violations,
    generate_solved_board,
    is_valid_sudoku,
    mask_board,
)


def test_sudoku_generator_and_masking() -> None:
    rng = np.random.default_rng(123)
    for _ in range(10):
        board = generate_solved_board(rng)
        assert board.shape == (9, 9)
        assert is_valid_sudoku(board)
        assert count_violations(board) == 0

    masked = mask_board(board, num_clues=32, rng=rng)
    assert masked.shape == (9, 9)
    assert int((masked >= 0).sum()) == 32
    assert int((masked == -1).sum()) == 49


def test_cram_kernel_symmetry_and_zero_diagonal() -> None:
    model = CRAM(num_cells=9, num_states=4)
    K = model.effective_kernel()
    assert K.shape == (9, 4, 9, 4)

    # Symmetric: K[i, a, j, b] == K[j, b, i, a]
    assert torch.allclose(K, K.permute(2, 3, 0, 1), atol=1e-6)

    # Zero self-interactions: K[i, :, i, :] == 0
    for i in range(9):
        assert torch.allclose(K[i, :, i, :], torch.zeros(4, 4))


def test_cram_pseudolikelihood_and_solve_smoke() -> None:
    torch.manual_seed(0)
    ds = SudokuDataset(num_samples=64, min_clues=40, max_clues=45, seed=7)
    model = CRAM(num_cells=81, num_states=9)
    opt = torch.optim.AdamW(model.parameters(), lr=5e-2)

    initial_loss = float(model.pseudolikelihood_loss(ds.solutions).item())
    for _ in range(5):
        opt.zero_grad()
        loss = model.pseudolikelihood_loss(ds.solutions)
        loss.backward()
        opt.step()
    final_loss = float(loss.item())
    assert final_loss < initial_loss

    out = model.solve(ds.clues[:2], steps=20, num_restarts=4, gibbs_steps=30, return_trajectory=True)
    assert out["predictions"].shape == (2, 81)
    assert out["probs"].shape == (2, 81, 9)
    assert len(out["energies"]) == out["steps_taken"]
    assert out["gibbs_steps_taken"] >= 0

    # Clamped clues must remain unchanged
    known = ds.clues[:2] >= 0
    assert torch.equal(out["predictions"][known], ds.clues[:2][known])


def test_energy_transformer_block_reduces_energy() -> None:
    torch.manual_seed(42)
    block = EnergyTransformerBlock(d_model=64, n_heads=4, n_memories=128)
    x = torch.randn(2, 16, 64)

    with torch.no_grad():
        e_before = block.energy(block.norm(x), causal=True).mean().item()
    x_after = block(x, step_size=0.05, n_steps=3, causal=True)
    with torch.no_grad():
        e_after = block.energy(block.norm(x_after), causal=True).mean().item()

    assert x_after.shape == x.shape
    assert e_after < e_before
