"""Llama-Bridge Coding Delegation SFT Formatter (Bonsai Replacement Training).

Formats coding instruction pairs into the exact task structures Llama-Bridge
delegates (`implement_code`, `refactor_code`, `fix_code`, `generate_tests`,
`red_team_code`, `distill_logs`) with concise, code-first outputs and zero
verbose filler so your from-scratch Hybrid CRAM LLM can serve as a fast drop-in
replacement for Bonsai on Port 8082/8083.
"""

from __future__ import annotations

import random

from cram_llm.distill import format_chat_trace

_IMPLEMENT_TEMPLATES = [
    "Task: Implement the following in Python. Return clean, typed code only.\n{spec}",
    "[implement_code] Language: python\nSpecification:\n{spec}\nConstraints: Clean type hints, concise implementation.",
    "Write a self-contained Python implementation for:\n{spec}",
]

_REVIEW_TEMPLATES = [
    "[generate_docs] Add clear docstrings and clean formatting to this Python solution for:\n{spec}",
    "[refactor_code] Provide a clean, readable Python implementation for:\n{spec}",
]


def format_delegation_pair(
    instruction: str,
    code_output: str,
    input_context: str = "",
    rng: random.Random | None = None,
) -> str:
    """Wrap a coding instruction/code pair in a Llama-Bridge delegation chat trace."""
    r = rng or random.Random(42)
    spec = f"{instruction.strip()}\n\nContext/Input:\n{input_context.strip()}" if input_context.strip() else instruction.strip()
    tmpl = r.choice(_IMPLEMENT_TEMPLATES if r.random() < 0.8 else _REVIEW_TEMPLATES)
    prompt = tmpl.format(spec=spec)
    return format_chat_trace(prompt, code_output.strip())


def stream_delegation_coding_sft(max_samples: int = 18_000, seed: int = 42) -> list[str]:
    """Stream Python coding instructions formatted specifically for Llama-Bridge delegation."""
    from datasets import load_dataset

    rng = random.Random(seed)
    ds = load_dataset("iamtarun/python_code_instructions_18k_alpaca", split="train", streaming=True)
    traces: list[str] = []
    for row in ds:
        inst = str(row.get("instruction", "")).strip()
        inp = str(row.get("input", "")).strip()
        ans = str(row.get("output", "")).strip()
        if not inst or not ans:
            continue
        traces.append(format_delegation_pair(inst, ans, input_context=inp, rng=rng))
        if len(traces) >= max_samples:
            break
    return traces
