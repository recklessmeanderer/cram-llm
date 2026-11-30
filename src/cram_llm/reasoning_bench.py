"""Algorithmic & constraint-satisfaction text benchmarks for Phase 3 Hybrid LM evaluation."""

from __future__ import annotations

import numpy as np

# Canonical valid 4x4 Sudoku pattern (digits 1..4)
_BASE_4X4 = np.array(
    [
        [1, 2, 3, 4],
        [3, 4, 1, 2],
        [2, 1, 4, 3],
        [4, 3, 2, 1],
    ],
    dtype=np.int64,
)

_VAR_NAMES = "abcdefghijkl"


def generate_var_chain_sample(
    rng: np.random.Generator, num_steps: int = 4, mod: int = 10
) -> tuple[str, str]:
    """Generate a multi-step modular variable-dependency chain.

    Example:
        prompt = "a=3 b=7 c=(a+b) d=(c-a) e=(d+b) => "
        answer = "4\\n"
    """
    if num_steps < 1 or num_steps + 2 > len(_VAR_NAMES):
        raise ValueError(f"num_steps must be in [1, {len(_VAR_NAMES) - 2}], got {num_steps}")

    vals: dict[str, int] = {
        "a": int(rng.integers(0, mod)),
        "b": int(rng.integers(0, mod)),
    }
    parts = [f"a={vals['a']}", f"b={vals['b']}"]
    defined = ["a", "b"]

    for step in range(num_steps):
        var = _VAR_NAMES[2 + step]
        lhs = defined[-1]
        rhs = defined[int(rng.integers(0, len(defined) - 1))]
        op = "+" if rng.random() < 0.5 else "-"
        vals[var] = (vals[lhs] + vals[rhs]) % mod if op == "+" else (vals[lhs] - vals[rhs]) % mod
        parts.append(f"{var}=({lhs}{op}{rhs})")
        defined.append(var)

    prompt = " ".join(parts) + " => "
    answer = f"{vals[defined[-1]]}\n"
    return prompt, answer


def generate_mini_sudoku_text_sample(
    rng: np.random.Generator, num_clues: int = 9
) -> tuple[str, str]:
    """Generate a 4x4 Sudoku puzzle/solution pair formatted as compact text."""
    if not (0 <= num_clues <= 16):
        raise ValueError(f"num_clues must be in [0, 16], got {num_clues}")

    grid = _BASE_4X4.copy()
    # Permute rows within each 2-row band & permute bands
    band_order = rng.permutation(2)
    row_perm = np.concatenate([b * 2 + rng.permutation(2) for b in band_order])
    grid = grid[row_perm, :]
    # Permute cols within each 2-col stack & permute stacks
    stack_order = rng.permutation(2)
    col_perm = np.concatenate([s * 2 + rng.permutation(2) for s in stack_order])
    grid = grid[:, col_perm]
    if rng.random() < 0.5:
        grid = grid.T.copy()
    # Permute digits 1..4
    digit_perm = rng.permutation(4) + 1
    grid = digit_perm[grid - 1]

    flat_sol = grid.reshape(16)
    keep = set(rng.choice(16, size=num_clues, replace=False).tolist())
    masked_chars = [str(flat_sol[i]) if i in keep else "." for i in range(16)]
    sol_chars = [str(flat_sol[i]) for i in range(16)]

    puzzle_str = "|".join("".join(masked_chars[r * 4 : (r + 1) * 4]) for r in range(4))
    sol_str = "|".join("".join(sol_chars[r * 4 : (r + 1) * 4]) for r in range(4))

    return f"S4: {puzzle_str} => ", f"{sol_str}\n"


def build_reasoning_corpus(
    num_samples: int = 2000,
    task: str = "var_chain",
    seed: int = 42,
) -> tuple[str, list[tuple[str, str]]]:
    """Build a synthetic reasoning corpus and (prompt, answer) evaluation pairs."""
    if task not in ("var_chain", "mini_sudoku", "mixed"):
        raise ValueError(f"Unknown task '{task}'; expected 'var_chain', 'mini_sudoku', or 'mixed'")

    rng = np.random.default_rng(seed)
    pairs: list[tuple[str, str]] = []
    for i in range(num_samples):
        if task == "var_chain" or (task == "mixed" and i % 2 == 0):
            pairs.append(generate_var_chain_sample(rng))
        else:
            pairs.append(generate_mini_sudoku_text_sample(rng))

    full_text = "".join(p + a for p, a in pairs)
    return full_text, pairs
