"""Streaming English Pretraining + Conversational SFT Corpus Builder.

Downloads clean slices of:
1. Pretraining English: `roneneldan/TinyStories` (streaming — no multi-GB full download)
2. Conversational SFT:  `HuggingFaceTB/smoltalk` (`everyday-conversations` subset)
3. Local Teacher Traces: Optional `data/teacher_traces.jsonl` harvested from local llama-server

Trains a Rust-backed `FastBPETokenizer` and writes zero-RAM `uint16` memmap shards:
    data/chat_shards/{pretrain_train.bin, pretrain_val.bin, sft_train.bin, sft_val.bin}

Usage:
    uv run python -m cram_llm.corpus --preset local_p3000
    uv run python -m cram_llm.corpus --preset cloud_scale
"""

from __future__ import annotations

import argparse
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from cram_llm.distill import format_chat_trace, load_traces_as_text
from cram_llm.tokenizer import FastBPETokenizer
from cram_llm.trainer import MemmapTokenDataset


@dataclass
class CorpusPreset:
    vocab_size: int
    num_stories: int
    num_chats: int
    tokenizer_docs: int
    source: str = "tinystories"  # "tinystories" or "fineweb_edu"


CORPUS_PRESETS: dict[str, CorpusPreset] = {
    "local_p3000": CorpusPreset(
        vocab_size=4096,
        num_stories=15_000,   # ~3M-4M English tokens (TinyStories)
        num_chats=2_200,      # Full everyday-conversations subset
        tokenizer_docs=5_000,
        source="tinystories",
    ),
    "local_fineweb": CorpusPreset(
        vocab_size=8192,
        num_stories=4_000,    # ~4M educational English tokens (FineWeb-Edu)
        num_chats=2_200,
        tokenizer_docs=3_000,
        source="fineweb_edu",
    ),
    "cloud_scale": CorpusPreset(
        vocab_size=8192,
        num_stories=150_000,  # ~35M-45M English tokens (TinyStories)
        num_chats=15_000,
        tokenizer_docs=25_000,
        source="tinystories",
    ),
    "cloud_fineweb": CorpusPreset(
        vocab_size=16384,
        num_stories=60_000,   # ~55M-65M educational English tokens (FineWeb-Edu sample-10BT)
        num_chats=2_260,      # Crisp everyday-conversations subset (no verbose essay bloat!)
        tokenizer_docs=15_000,
        source="fineweb_edu",
    ),
}


def format_smoltalk_conversation(messages: list[dict[str, Any]]) -> str:
    """Convert a list of {role, content} messages into <|user|>/<|assistant|>/<|end|> text."""
    parts: list[str] = []
    for msg in messages:
        role = str(msg.get("role", "")).lower()
        content = str(msg.get("content", "")).strip()
        if not content:
            continue
        if role == "user":
            parts.append(f"<|user|>\n{content}\n")
        elif role == "assistant":
            parts.append(f"<|assistant|>\n{content}\n<|end|>\n")
    return "".join(parts)


def stream_tinystories(max_docs: int) -> list[str]:
    """Stream `max_docs` stories from roneneldan/TinyStories."""
    from datasets import load_dataset

    ds = load_dataset("roneneldan/TinyStories", split="train", streaming=True)
    docs: list[str] = []
    for row in ds:
        text = str(row.get("text", "")).strip()
        if text:
            docs.append(text + "\n<|end|>\n")
        if len(docs) >= max_docs:
            break
    return docs


def stream_fineweb_edu(max_docs: int) -> list[str]:
    """Stream `max_docs` high-quality educational English documents from FineWeb-Edu."""
    from datasets import load_dataset

    ds = load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True)
    docs: list[str] = []
    for row in ds:
        text = str(row.get("text", "")).strip()
        if len(text) >= 100:
            docs.append(text + "\n<|end|>\n")
        if len(docs) >= max_docs:
            break
    return docs


def stream_smoltalk_chats(max_convos: int) -> list[str]:
    """Stream clean multi-turn conversations from HuggingFaceTB/smoltalk."""
    from datasets import load_dataset

    # everyday-conversations is super clean (~2,260 multi-turn chats); fall back to 'all' if more requested
    subset = "everyday-conversations" if max_convos <= 2_500 else "all"
    ds = load_dataset("HuggingFaceTB/smoltalk", subset, split="train", streaming=True)
    convos: list[str] = []
    for row in ds:
        msgs = row.get("messages")
        if isinstance(msgs, list) and msgs:
            formatted = format_smoltalk_conversation(msgs)
            if "<|user|>" in formatted and "<|assistant|>" in formatted:
                convos.append(formatted)
        if len(convos) >= max_convos:
            break
    return convos


def _encode_docs_to_shards(
    docs: list[str],
    tokenizer: FastBPETokenizer,
    out_dir: Path,
    prefix: str,
    val_ratio: float = 0.05,
) -> tuple[int, int]:
    """Encode documents and write uint16 train/val memmap shards."""
    all_ids: list[int] = []
    for doc in docs:
        all_ids.extend(tokenizer.encode(doc))

    n_total = len(all_ids)
    split = max(1, int((1.0 - val_ratio) * n_total))
    train_arr = np.asarray(all_ids[:split], dtype=np.uint16)
    val_arr = np.asarray(all_ids[split:], dtype=np.uint16)

    MemmapTokenDataset.write_shard(train_arr, out_dir / f"{prefix}_train.bin", dtype=np.uint16)
    MemmapTokenDataset.write_shard(val_arr, out_dir / f"{prefix}_val.bin", dtype=np.uint16)
    return len(train_arr), len(val_arr)


def build_chat_shards(
    preset_name: str = "local_p3000",
    out_dir: str | Path = "data/chat_shards",
    tokenizer_path: str | Path = "checkpoints/tokenizer_chat.json",
    teacher_traces_path: str | Path = "data/teacher_traces.jsonl",
) -> dict[str, Any]:
    """Stream English + Chat corpora, train FastBPETokenizer, and write memmap shards."""
    if preset_name not in CORPUS_PRESETS:
        raise ValueError(f"Unknown preset '{preset_name}'; choose from {list(CORPUS_PRESETS)}")
    preset = CORPUS_PRESETS[preset_name]
    shard_dir = Path(out_dir)
    shard_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    if preset.source == "fineweb_edu":
        print(f"[1/4] Streaming {preset.num_stories:,} FineWeb-Edu educational documents...")
        stories = stream_fineweb_edu(preset.num_stories)
    else:
        print(f"[1/4] Streaming {preset.num_stories:,} TinyStories documents...")
        stories = stream_tinystories(preset.num_stories)
    print(f"      Loaded {len(stories):,} documents in {time.perf_counter() - t0:.1f}s")

    t1 = time.perf_counter()
    print(f"[2/4] Streaming {preset.num_chats:,} SmolTalk conversations...")
    chats = stream_smoltalk_chats(preset.num_chats)
    traces_file = Path(teacher_traces_path)
    if traces_file.exists():
        teacher_text = load_traces_as_text(traces_file)
        if teacher_text.strip():
            # Upweight local teacher traces 3x so they strongly shape assistant style
            chats.extend([teacher_text] * 3)
            print(f"      Merged local teacher traces from {traces_file}")
    print(f"      Loaded {len(chats):,} chat blocks in {time.perf_counter() - t1:.1f}s")

    t2 = time.perf_counter()
    print(f"[3/4] Training FastBPETokenizer (vocab_size={preset.vocab_size})...")
    tok_corpus = stories[: preset.tokenizer_docs] + chats[: min(len(chats), 2000)]
    tokenizer = FastBPETokenizer().train(tok_corpus, vocab_size=preset.vocab_size)
    tokenizer.save(tokenizer_path)
    print(f"      Saved tokenizer ({tokenizer.vocab_size} tokens) to {tokenizer_path} in {time.perf_counter() - t2:.1f}s")

    t3 = time.perf_counter()
    print("[4/4] Encoding and writing uint16 memmap shards...")
    pre_tr, pre_va = _encode_docs_to_shards(stories, tokenizer, shard_dir, prefix="pretrain")
    sft_tr, sft_va = _encode_docs_to_shards(chats, tokenizer, shard_dir, prefix="sft")
    print(
        f"      Pretrain shards: {pre_tr:,} train / {pre_va:,} val tokens\n"
        f"      Chat SFT shards: {sft_tr:,} train / {sft_va:,} val tokens\n"
        f"      Done in {time.perf_counter() - t3:.1f}s!"
    )

    return {
        "preset": preset_name,
        "vocab_size": tokenizer.vocab_size,
        "pretrain_train_tokens": pre_tr,
        "pretrain_val_tokens": pre_va,
        "sft_train_tokens": sft_tr,
        "sft_val_tokens": sft_va,
        "shard_dir": str(shard_dir),
        "tokenizer_path": str(tokenizer_path),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Build English + Chat memmap shards for cram-llm")
    parser.add_argument("--preset", default="local_p3000", choices=list(CORPUS_PRESETS))
    parser.add_argument("--out-dir", default="data/chat_shards")
    parser.add_argument("--tokenizer-path", default="checkpoints/tokenizer_chat.json")
    parser.add_argument("--teacher-traces", default="data/teacher_traces.jsonl")
    args = parser.parse_args()
    build_chat_shards(
        preset_name=args.preset,
        out_dir=args.out_dir,
        tokenizer_path=args.tokenizer_path,
        teacher_traces_path=args.teacher_traces,
    )


if __name__ == "__main__":
    main()
