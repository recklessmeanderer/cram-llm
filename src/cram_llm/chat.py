"""Interactive Multi-Turn Local Chat CLI with Book-Reference RAG & CRAM Controls.

Usage:
    uv run python -m cram_llm.chat \
        --checkpoint checkpoints_v2/chat_v2_a100_sft_latest.pt \
        --tokenizer checkpoints_v2/tokenizer_v2.json \
        --books-dir books/
"""

from __future__ import annotations

import argparse
import sys

import torch
import torch.nn.functional as F

from cram_llm.books import BookLibrary
from cram_llm.data import load_checkpoint
from cram_llm.energy_transformer import apply_repetition_penalty
from cram_llm.hybrid_lm import HybridCRAMEnergyLM
from cram_llm.tokenizer import ByteBPETokenizer, FastBPETokenizer, load_tokenizer


@torch.no_grad()
def stream_reply(
    model: torch.nn.Module,
    tokenizer: ByteBPETokenizer | FastBPETokenizer,
    prompt_text: str,
    device: torch.device,
    max_new_tokens: int = 180,
    temperature: float = 0.7,
    top_k: int = 40,
    repetition_penalty: float = 1.2,
    cram_steps: int | None = None,
) -> str:
    """Stream tokens one by one using O(L) KV-cached decoding."""
    max_ctx = getattr(getattr(model, "config", None), "max_seq_len", 512)
    prompt_ids = tokenizer.encode(prompt_text)
    if len(prompt_ids) > max_ctx:
        prompt_ids = prompt_ids[-max_ctx:]

    ids = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    past_kvs = None
    generated_ids: list[int] = []
    stop_markers = ("<|end|>", "<|user|>")

    for step in range(max_new_tokens):
        step_in = ids if step == 0 else ids[:, -1:]
        if isinstance(model, HybridCRAMEnergyLM):
            logits, past_kvs = model.forward_cached(
                step_in, past_kvs=past_kvs, cram_steps=cram_steps, energy_tol=1e-4
            )
        else:
            logits, past_kvs = model.forward_cached(step_in, past_kvs=past_kvs)  # type: ignore[operator]

        next_logits = apply_repetition_penalty(logits[:, -1, :], ids, penalty=repetition_penalty)
        if temperature <= 0.0:
            next_id = next_logits.argmax(dim=-1, keepdim=True)
        else:
            next_logits = next_logits / temperature
            if top_k < next_logits.size(-1):
                v, _ = torch.topk(next_logits, top_k)
                next_logits = next_logits.masked_fill(next_logits < v[:, [-1]], float("-inf"))
            next_id = torch.multinomial(F.softmax(next_logits, dim=-1), num_samples=1)

        tok_int = int(next_id.item())
        generated_ids.append(tok_int)
        ids = torch.cat([ids, next_id], dim=1)

        decoded = tokenizer.decode(generated_ids)
        for marker in stop_markers:
            if marker in decoded:
                print()
                return decoded.split(marker, 1)[0].strip()

        piece = tokenizer.decode([tok_int])
        sys.stdout.write(piece)
        sys.stdout.flush()

    print()
    return tokenizer.decode(generated_ids).strip()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Multi-turn chat with a trained CRAM / Energy Transformer LLM (+ optional book RAG)"
    )
    parser.add_argument("--checkpoint", required=True, help="Path to .pt model checkpoint")
    parser.add_argument("--tokenizer", required=True, help="Path to tokenizer .json")
    parser.add_argument("--books-dir", default=None, help="Optional folder of .txt/.md/.py/.pdf books")
    parser.add_argument("--top-k-books", type=int, default=2, help="Book passages to inject per turn")
    parser.add_argument("--max-tokens", type=int, default=180)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-k", type=int, default=40)
    parser.add_argument("--repetition-penalty", type=float, default=1.2)
    parser.add_argument("--cram-steps", type=int, default=None, help="Override test-time CRAM steps")
    parser.add_argument("--max-history", type=int, default=4, help="Previous turns kept in context")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = load_tokenizer(args.tokenizer)
    model, meta = load_checkpoint(args.checkpoint, device=device)
    model.eval()

    library = BookLibrary()
    if args.books_dir:
        n_chunks = library.add_directory(args.books_dir)
        print(f"Indexed {n_chunks} book/code chunks from {args.books_dir}")

    cram_steps = args.cram_steps
    temperature = args.temperature
    history: list[tuple[str, str]] = []
    arch = meta.get("arch", "energy_lm")
    print(f"Loaded {arch} ({model.num_parameters()/1e6:.2f}M params) on {device}.")
    print("Commands: /book <path>, /clear, /steps N, /temp X, /quit\n")

    while True:
        try:
            user_msg = input("You> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not user_msg:
            continue
        if user_msg in ("/quit", "/exit"):
            break
        if user_msg == "/clear":
            history.clear()
            print("[Conversation history cleared]")
            continue
        if user_msg.startswith("/steps "):
            cram_steps = int(user_msg.split()[1])
            print(f"[CRAM test-time steps set to {cram_steps}]")
            continue
        if user_msg.startswith("/temp "):
            temperature = float(user_msg.split()[1])
            print(f"[Temperature set to {temperature}]")
            continue
        if user_msg.startswith("/book "):
            book_path = user_msg.split(" ", 1)[1].strip()
            try:
                added = library.add_file(book_path)
                print(f"[Indexed {added} chunks from {book_path} (total: {len(library)})]")
            except Exception as exc:
                print(f"[Error loading book: {exc}]")
            continue

        # Build multi-turn prompt + optional grounded book context
        parts: list[str] = []
        if len(library) > 0:
            ctx = library.format_context(user_msg, top_k=args.top_k_books)
            if ctx:
                parts.append(ctx)
        for prev_u, prev_a in history[-args.max_history :]:
            parts.append(f"<|user|>\n{prev_u}\n<|assistant|>\n{prev_a}\n<|end|>\n")
        parts.append(f"<|user|>\n{user_msg}\n<|assistant|>\n")
        prompt = "".join(parts)

        sys.stdout.write("Model> ")
        sys.stdout.flush()
        reply = stream_reply(
            model,
            tokenizer,
            prompt,
            device=device,
            max_new_tokens=args.max_tokens,
            temperature=temperature,
            top_k=args.top_k,
            repetition_penalty=args.repetition_penalty,
            cram_steps=cram_steps,
        )
        history.append((user_msg, reply))


if __name__ == "__main__":
    main()
