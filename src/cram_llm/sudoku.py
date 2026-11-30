"""Fast Sudoku generator, validator, and PyTorch Dataset for Phase 1 CRAM experiments."""

from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import Dataset

# Canonical valid 9x9 Sudoku pattern (0-indexed digits 0..8)
_BASE_BOARD = np.array(
    [[(3 * (r % 3) + (r // 3) + c) % 9 for c in range(9)] for r in range(9)],
    dtype=np.int64,
)


def generate_solved_board(rng: np.random.Generator) -> np.ndarray:
    """Generate a random valid 9x9 Sudoku solution with digits 0..8.

    Uses truth-preserving symmetry transforms (digit relabeling, band/stack
    permutations, within-band row/col shuffles, and random transposition),
    allowing thousands of diverse valid boards to be generated in milliseconds.
    """
    board = _BASE_BOARD.copy()

    # Permute rows within each 3-row band, then permute the 3 bands
    band_order = rng.permutation(3)
    row_perm = np.concatenate([b * 3 + rng.permutation(3) for b in band_order])
    board = board[row_perm, :]

    # Permute cols within each 3-col stack, then permute the 3 stacks
    stack_order = rng.permutation(3)
    col_perm = np.concatenate([s * 3 + rng.permutation(3) for s in stack_order])
    board = board[:, col_perm]

    # Random transpose
    if rng.random() < 0.5:
        board = board.T.copy()

    # Random digit relabeling
    digit_perm = rng.permutation(9)
    board = digit_perm[board]
    return board.astype(np.int64)


def mask_board(solution: np.ndarray, num_clues: int, rng: np.random.Generator) -> np.ndarray:
    """Return a masked 9x9 puzzle keeping `num_clues` random cells and setting others to -1."""
    if not (0 <= num_clues <= 81):
        raise ValueError(f"num_clues must be in [0, 81], got {num_clues}")
    flat = np.full(81, -1, dtype=np.int64)
    keep_idx = rng.choice(81, size=num_clues, replace=False)
    flat[keep_idx] = solution.reshape(81)[keep_idx]
    return flat.reshape(9, 9)


def count_violations(board: np.ndarray) -> int:
    """Count total duplicate-digit constraint violations across all rows, cols, and 3x3 boxes."""
    grid = np.asarray(board, dtype=np.int64).reshape(9, 9)
    violations = 0
    for i in range(9):
        violations += 9 - len(set(grid[i, :].tolist()))
        violations += 9 - len(set(grid[:, i].tolist()))
    for br in range(0, 9, 3):
        for bc in range(0, 9, 3):
            box = grid[br : br + 3, bc : bc + 3].reshape(-1).tolist()
            violations += 9 - len(set(box))
    return violations


def is_valid_sudoku(board: np.ndarray) -> bool:
    """Return True iff `board` (9x9 or 81,) is a valid complete Sudoku with digits 0..8."""
    grid = np.asarray(board, dtype=np.int64).reshape(9, 9)
    if grid.min() < 0 or grid.max() > 8:
        return False
    return count_violations(grid) == 0


def format_board(board: np.ndarray) -> str:
    """Pretty-print a 9x9 (or 81,) Sudoku board using digits 1..9 and '.' for blanks (-1)."""
    grid = np.asarray(board, dtype=np.int64).reshape(9, 9)
    lines: list[str] = []
    for r in range(9):
        if r > 0 and r % 3 == 0:
            lines.append("------+-------+------")
        row_cells = [str(grid[r, c] + 1) if grid[r, c] >= 0 else "." for c in range(9)]
        lines.append(
            f"{' '.join(row_cells[0:3])} | {' '.join(row_cells[3:6])} | {' '.join(row_cells[6:9])}"
        )
    return "\n".join(lines)


class SudokuDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    """In-memory Sudoku dataset returning (clues_flat, solution_flat) of shape (81,)."""

    def __init__(
        self,
        num_samples: int = 2000,
        min_clues: int = 30,
        max_clues: int = 42,
        seed: int = 42,
    ) -> None:
        super().__init__()
        rng = np.random.default_rng(seed)
        solutions = np.stack([generate_solved_board(rng).reshape(81) for _ in range(num_samples)])
        clues = np.empty_like(solutions)
        for idx in range(num_samples):
            n_clues = int(rng.integers(min_clues, max_clues + 1))
            clues[idx] = mask_board(solutions[idx].reshape(9, 9), n_clues, rng).reshape(81)

        self.clues = torch.from_numpy(clues)
        self.solutions = torch.from_numpy(solutions)

    def __len__(self) -> int:
        return len(self.solutions)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.clues[index], self.solutions[index]
