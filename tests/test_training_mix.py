"""Unit tests for Phase 6B unified multi-source training mix pipeline."""

from __future__ import annotations

import json
from pathlib import Path

from cram_llm.training_mix import (
    build_local_personal_mix,
    extract_book_cache_examples,
    extract_local_code_examples,
    extract_online_replay_examples,
)


def test_local_personal_mix_extracts_all_sources_and_scrubs_refusals(tmp_path: Path) -> None:
    # 1. Mock book cache
    book_cache = tmp_path / "book_cache.json"
    book_cache.write_text(
        json.dumps(
            {
                "chunks": [
                    {
                        "source": "demo.pdf",
                        "location": "p.3",
                        "text": " ".join(["Hopfield energy descent minimizes constraint violations"] * 12),
                    }
                ]
            }
        ),
        encoding="utf-8",
    )

    # 2. Mock local python file
    code_dir = tmp_path / "src"
    code_dir.mkdir()
    (code_dir / "math_ops.py").write_text(
        'def add_mod(a: int, b: int, m: int) -> int:\n    """Return (a + b) modulo m cleanly for integers."""\n    return (a + b) % m\n',
        encoding="utf-8",
    )

    # 3. Mock replay with 1 clean turn and 1 refusal turn
    replay = tmp_path / "replay.jsonl"
    replay.write_text(
        json.dumps({"prompt": "What is BM25?", "response": "Okapi BM25 ranks documents by term frequency and IDF."})
        + "\n"
        + json.dumps({"prompt": "Refuse me", "response": "I'm sorry, but I cannot assist with that request."})
        + "\n",
        encoding="utf-8",
    )

    out = tmp_path / "mix.jsonl"
    stats = build_local_personal_mix(
        output_jsonl=out,
        book_cache=book_cache,
        saved_pages_dir=tmp_path / "no_pages",
        replay_path=replay,
        code_dirs=[code_dir],
    )
    assert stats["books"] == 1
    assert stats["local_code"] == 1
    assert stats["online_replay"] == 1  # Refusal filtered out!
    assert out.exists()

    rows = [json.loads(l) for l in out.read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(rows) == stats["total_written"]
    assert all("I'm sorry, but I cannot" not in r["response"] for r in rows)
