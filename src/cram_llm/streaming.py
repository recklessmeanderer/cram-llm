"""Phase 5 (v3): Infinite Unique-Token Streaming Pretraining + Coding/Research SFT.

Eliminates multi-epoch repetition on small static shards by streaming fresh,
unique tokens directly from:
  - HuggingFaceFW/fineweb-edu (sample-10BT) — science, research, educational prose
  - codeparrot/codeparrot-clean-valid       — clean Python source code
  - Optional local books/ directory         — your own .txt/.md/.py/.pdf books

Also builds a 30K+ Coding + Research + Grounded-Context SFT shard combining:
  - iamtarun/python_code_instructions_18k_alpaca (18K Python coding Q&A)
  - HuggingFaceTB/smoltalk (everyday-conversations + curated multi-turn chats)
  - Optional local teacher traces (data/teacher_traces.jsonl)
"""

from __future__ import annotations

import random
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import IterableDataset

from cram_llm.books import BookLibrary
from cram_llm.corpus import format_smoltalk_conversation, stream_smoltalk_chats
from cram_llm.delegation_sft import stream_delegation_coding_sft
from cram_llm.distill import format_chat_trace, load_traces_as_text
from cram_llm.tokenizer import FastBPETokenizer
from cram_llm.trainer import MemmapTokenDataset


class StreamingResearchCodeDataset(IterableDataset[tuple[torch.Tensor, torch.Tensor]]):
    """Infinite-style IterableDataset streaming unique FineWeb-Edu + Python code tokens.

    Packs streamed documents with `<|end|>` boundaries into exact `(seq_len,)` `(x, y)`
    tensors so every training step sees fresh, unique tokens with zero disk bloat.
    """

    def __init__(
        self,
        tokenizer: FastBPETokenizer,
        seq_len: int = 1024,
        code_prob: float = 0.35,
        skip_docs: int = 0,
        books_dir: str | Path | None = None,
        seed: int = 42,
    ) -> None:
        super().__init__()
        self.tokenizer = tokenizer
        self.seq_len = seq_len
        self.code_prob = code_prob
        self.skip_docs = skip_docs
        self.books_dir = Path(books_dir) if books_dir is not None else None
        self.seed = seed

    def _local_book_docs(self) -> list[str]:
        if self.books_dir is None or not self.books_dir.exists():
            return []
        lib = BookLibrary(chunk_words=300, overlap_words=0)
        lib.add_directory(self.books_dir)
        return [f"[{ch.source} | {ch.location}]\n{ch.text}\n<|end|>\n" for ch in lib.chunks]

    def __iter__(self) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
        from datasets import load_dataset

        rng = random.Random(self.seed)
        edu_ds = load_dataset(
            "HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True
        )
        code_ds = load_dataset(
            "codeparrot/codeparrot-clean-valid", split="train", streaming=True
        )
        if self.skip_docs > 0:
            edu_ds = edu_ds.skip(self.skip_docs)
            code_ds = code_ds.skip(self.skip_docs // 2)

        edu_iter = iter(edu_ds)
        code_iter = iter(code_ds)
        local_docs = self._local_book_docs()

        buf: list[int] = []
        needed = self.seq_len + 1

        while True:
            # Fill token buffer until we have at least seq_len + 1 tokens
            while len(buf) < needed:
                doc_text = ""
                r = rng.random()
                if local_docs and r < 0.08:
                    doc_text = rng.choice(local_docs)
                elif r < self.code_prob:
                    try:
                        row = next(code_iter)
                    except StopIteration:
                        code_iter = iter(code_ds)
                        row = next(code_iter)
                    content = str(row.get("content", "")).strip()
                    path_hint = str(row.get("path", "script.py"))
                    if len(content) >= 80:
                        doc_text = f"# File: {path_hint}\n{content}\n<|end|>\n"
                else:
                    try:
                        row = next(edu_iter)
                    except StopIteration:
                        edu_iter = iter(edu_ds)
                        row = next(edu_iter)
                    content = str(row.get("text", "")).strip()
                    if len(content) >= 100:
                        doc_text = f"{content}\n<|end|>\n"

                if doc_text:
                    buf.extend(self.tokenizer.encode(doc_text))

            chunk = torch.tensor(buf[:needed], dtype=torch.long)
            del buf[: self.seq_len]  # Keep 1-token overlap for continuity
            yield chunk[:-1], chunk[1:]


def stream_python_code_instructions(max_samples: int = 18_000) -> list[str]:
    """Stream Python coding instruction/response pairs formatted for Chat SFT."""
    from datasets import load_dataset

    ds = load_dataset("iamtarun/python_code_instructions_18k_alpaca", split="train", streaming=True)
    out: list[str] = []
    for row in ds:
        inst = str(row.get("instruction", "")).strip()
        inp = str(row.get("input", "")).strip()
        ans = str(row.get("output", "")).strip()
        if not inst or not ans:
            continue
        user_msg = f"{inst}\n\nInput:\n{inp}" if inp else inst
        out.append(format_chat_trace(user_msg, ans))
        if len(out) >= max_samples:
            break
    return out


def train_v3_tokenizer(
    tokenizer_path: str | Path,
    vocab_size: int = 16384,
    edu_docs: int = 12_000,
    code_docs: int = 6_000,
) -> FastBPETokenizer:
    """Train a 16K-vocab FastBPETokenizer balanced across research prose and Python code."""
    from datasets import load_dataset

    t0 = time.perf_counter()
    samples: list[str] = []

    edu_ds = load_dataset(
        "HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True
    )
    for row in edu_ds:
        txt = str(row.get("text", "")).strip()
        if len(txt) >= 100:
            samples.append(txt)
        if len(samples) >= edu_docs:
            break

    code_ds = load_dataset("codeparrot/codeparrot-clean-valid", split="train", streaming=True)
    code_count = 0
    for row in code_ds:
        txt = str(row.get("content", "")).strip()
        if len(txt) >= 80:
            samples.append(txt)
            code_count += 1
        if code_count >= code_docs:
            break

    tok = FastBPETokenizer().train(samples, vocab_size=vocab_size)
    tok.save(tokenizer_path)
    print(
        f"Trained v3 research+code tokenizer ({tok.vocab_size} tokens) on "
        f"{len(samples):,} docs in {time.perf_counter() - t0:.1f}s -> {tokenizer_path}"
    )
    return tok


def build_coding_research_sft_shards(
    tokenizer: FastBPETokenizer,
    out_dir: str | Path = "data/v3_sft_shards",
    num_code_sft: int = 18_000,
    num_chat_sft: int = 12_000,
    teacher_traces_path: str | Path = "data/teacher_traces.jsonl",
) -> dict[str, Any]:
    """Build masked-ready SFT memmap shards mixing Python coding + SmolTalk + local traces."""
    shard_dir = Path(out_dir)
    shard_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    print(f"[SFT 1/3] Streaming {num_code_sft:,} Llama-Bridge Python coding delegation pairs...")
    code_chats = stream_delegation_coding_sft(num_code_sft)

    print(f"[SFT 2/3] Streaming {num_chat_sft:,} SmolTalk conversations...")
    general_chats = stream_smoltalk_chats(num_chat_sft)

    all_blocks = code_chats + general_chats
    traces_file = Path(teacher_traces_path)
    if traces_file.exists():
        teacher_text = load_traces_as_text(traces_file)
        if teacher_text.strip():
            all_blocks.extend([teacher_text] * 3)

    rng = random.Random(42)
    rng.shuffle(all_blocks)

    print(f"[SFT 3/3] Encoding {len(all_blocks):,} SFT conversations to uint16 shards...")
    all_ids: list[int] = []
    for blk in all_blocks:
        all_ids.extend(tokenizer.encode(blk))

    split = max(1, int(0.95 * len(all_ids)))
    tr_arr = np.asarray(all_ids[:split], dtype=np.uint16)
    va_arr = np.asarray(all_ids[split:], dtype=np.uint16)
    MemmapTokenDataset.write_shard(tr_arr, shard_dir / "sft_train.bin", dtype=np.uint16)
    MemmapTokenDataset.write_shard(va_arr, shard_dir / "sft_val.bin", dtype=np.uint16)

    print(
        f"SFT shards ready in {time.perf_counter() - t0:.1f}s: "
        f"{len(tr_arr):,} train / {len(va_arr):,} val tokens"
    )
    return {
        "sft_train_tokens": len(tr_arr),
        "sft_val_tokens": len(va_arr),
        "shard_dir": str(shard_dir),
    }
