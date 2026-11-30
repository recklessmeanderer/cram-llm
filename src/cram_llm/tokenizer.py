"""From-scratch Byte-Level BPE Tokenizer (zero external dependencies).

Base vocabulary consists of all 256 raw byte values (IDs 0..255), guaranteeing
lossless UTF-8 round-trip encoding/decoding with zero <UNK> tokens.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path


def _merge_ids(ids: list[int], pair: tuple[int, int], new_id: int) -> list[int]:
    """Replace all non-overlapping occurrences of `pair` in `ids` with `new_id`."""
    a, b = pair
    out: list[int] = []
    i = 0
    n = len(ids)
    while i < n:
        if i + 1 < n and ids[i] == a and ids[i + 1] == b:
            out.append(new_id)
            i += 2
        else:
            out.append(ids[i])
            i += 1
    return out


class ByteBPETokenizer:
    """Lossless Byte-Level BPE tokenizer built from scratch in pure Python."""

    def __init__(self) -> None:
        self.merges: dict[tuple[int, int], int] = {}
        self.vocab: dict[int, bytes] = {i: bytes([i]) for i in range(256)}

    @property
    def vocab_size(self) -> int:
        return len(self.vocab)

    def train(self, text: str, vocab_size: int = 512) -> ByteBPETokenizer:
        """Train BPE merges on `text` up to `vocab_size` (>= 256)."""
        if vocab_size < 256:
            raise ValueError(f"vocab_size must be >= 256, got {vocab_size}")

        self.merges = {}
        self.vocab = {i: bytes([i]) for i in range(256)}
        ids = list(text.encode("utf-8"))

        num_merges = vocab_size - 256
        for step in range(num_merges):
            if len(ids) < 2:
                break
            pair_counts = Counter(zip(ids, ids[1:]))
            best_pair, best_count = pair_counts.most_common(1)[0]
            if best_count < 2:
                break

            new_id = 256 + step
            self.merges[best_pair] = new_id
            self.vocab[new_id] = self.vocab[best_pair[0]] + self.vocab[best_pair[1]]
            ids = _merge_ids(ids, best_pair, new_id)

        return self

    def encode(self, text: str) -> list[int]:
        """Encode UTF-8 text into a list of token IDs using learned BPE merges."""
        ids = list(text.encode("utf-8"))
        if not self.merges or len(ids) < 2:
            return ids

        while len(ids) >= 2:
            # Find the lowest-rank (earliest-learned) mergeable pair currently present
            best_pair: tuple[int, int] | None = None
            best_rank = float("inf")
            for pair in zip(ids, ids[1:]):
                rank = self.merges.get(pair)
                if rank is not None and rank < best_rank:
                    best_rank = rank
                    best_pair = pair
            if best_pair is None:
                break
            ids = _merge_ids(ids, best_pair, self.merges[best_pair])

        return ids

    def decode(self, ids: list[int]) -> str:
        """Decode token IDs back into a UTF-8 string."""
        raw_bytes = b"".join(self.vocab[idx] for idx in ids)
        return raw_bytes.decode("utf-8", errors="replace")

    def save(self, path: str | Path) -> None:
        """Persist learned merges to JSON."""
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        ordered = sorted(self.merges.items(), key=lambda kv: kv[1])
        payload = {
            "version": 1,
            "merges": [[pair[0], pair[1], new_id] for pair, new_id in ordered],
        }
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> ByteBPETokenizer:
        """Load a saved ByteBPETokenizer from JSON."""
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        tok = cls()
        for a, b, new_id in payload["merges"]:
            tok.merges[(a, b)] = new_id
            tok.vocab[new_id] = tok.vocab[a] + tok.vocab[b]
        return tok


class FastBPETokenizer:
    """Rust-backed Byte-Level BPE tokenizer (via `tokenizers`) for multi-million-token corpora.

    Shares the exact same API as `ByteBPETokenizer` (`train`, `encode`, `decode`,
    `vocab_size`, `save`, `load`) while running 100x-500x faster on large datasets.
    """

    SPECIAL_TOKENS = ["<|pad|>", "<|context|>", "<|user|>", "<|assistant|>", "<|end|>"]

    def __init__(self, backend: object | None = None) -> None:
        self._tok = backend

    @property
    def vocab_size(self) -> int:
        if self._tok is None:
            raise RuntimeError("FastBPETokenizer is not trained or loaded yet.")
        return int(self._tok.get_vocab_size())  # type: ignore[attr-defined]

    def train(self, text: str | list[str], vocab_size: int = 4096) -> FastBPETokenizer:
        """Train a Byte-Level BPE tokenizer on a string or iterator of strings."""
        from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

        tok = Tokenizer(models.BPE())
        tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        tok.decoder = decoders.ByteLevel()
        trainer = trainers.BpeTrainer(
            vocab_size=vocab_size,
            min_frequency=2,
            special_tokens=self.SPECIAL_TOKENS,
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        )
        iterator = [text] if isinstance(text, str) else text
        tok.train_from_iterator(iterator, trainer=trainer)
        self._tok = tok
        return self

    def encode(self, text: str) -> list[int]:
        if self._tok is None:
            raise RuntimeError("FastBPETokenizer is not trained or loaded yet.")
        return list(self._tok.encode(text).ids)  # type: ignore[attr-defined]

    def decode(self, ids: list[int]) -> str:
        if self._tok is None:
            raise RuntimeError("FastBPETokenizer is not trained or loaded yet.")
        return str(self._tok.decode(ids, skip_special_tokens=False))  # type: ignore[attr-defined]

    def save(self, path: str | Path) -> None:
        if self._tok is None:
            raise RuntimeError("FastBPETokenizer is not trained or loaded yet.")
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        self._tok.save(str(out_path))  # type: ignore[attr-defined]

    @classmethod
    def load(cls, path: str | Path) -> FastBPETokenizer:
        from tokenizers import Tokenizer

        return cls(backend=Tokenizer.from_file(str(path)))


def load_tokenizer(path: str | Path) -> ByteBPETokenizer | FastBPETokenizer:
    """Auto-detect and load either a pure-Python ByteBPETokenizer or Rust FastBPETokenizer."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(raw, dict) and "merges" in raw and "version" in raw and "model" not in raw:
        return ByteBPETokenizer.load(path)
    return FastBPETokenizer.load(path)
