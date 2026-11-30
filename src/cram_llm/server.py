"""Drop-in OpenAI-Compatible Local HTTP Server for HybridCRAMEnergyLM.

Exposes `/v1/chat/completions`, `/v1/models`, and `/health` so tools like
Llama-Bridge (which normally talk to `llama-server` on port 8082) can delegate
coding, testing, and research tasks directly to your from-scratch model.

Usage:
    uv run python -m cram_llm.server \
        --checkpoint checkpoints_v3/v3_a100_sft_latest.pt \
        --tokenizer checkpoints_v3/tokenizer_v3.json \
        --port 8083 \
        --books-dir books/
"""

from __future__ import annotations

import argparse
import json
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import torch
import torch.nn.functional as F

from cram_llm.books import BookLibrary
from cram_llm.data import load_checkpoint
from cram_llm.energy_transformer import apply_repetition_penalty
from cram_llm.hybrid_lm import HybridCRAMEnergyLM
from cram_llm.tokenizer import ByteBPETokenizer, FastBPETokenizer, load_tokenizer


@torch.no_grad()
def generate_chat_completion(
    model: torch.nn.Module,
    tokenizer: ByteBPETokenizer | FastBPETokenizer,
    messages: list[dict[str, Any]],
    device: torch.device,
    max_tokens: int = 256,
    temperature: float = 0.4,
    top_k: int = 40,
    repetition_penalty: float = 1.15,
    cram_steps: int | None = None,
    library: BookLibrary | None = None,
    top_k_books: int = 2,
) -> tuple[str, int, int]:
    """Run KV-cached generation for OpenAI-style `messages` returning (text, prompt_toks, comp_toks)."""
    parts: list[str] = []
    last_user = ""
    for msg in messages:
        if str(msg.get("role", "")).lower() == "user":
            last_user = str(msg.get("content", "")).strip()

    if library is not None and len(library) > 0 and last_user:
        ctx = library.format_context(last_user, top_k=top_k_books)
        if ctx:
            parts.append(ctx)

    for msg in messages:
        role = str(msg.get("role", "")).lower()
        content = str(msg.get("content", "")).strip()
        if not content:
            continue
        if role == "system":
            parts.append(f"<|context|>\n{content}\n")
        elif role == "user":
            parts.append(f"<|user|>\n{content}\n")
        elif role == "assistant":
            parts.append(f"<|assistant|>\n{content}\n<|end|>\n")

    parts.append("<|assistant|>\n")
    prompt_text = "".join(parts)

    max_ctx = getattr(getattr(model, "config", None), "max_seq_len", 1024)
    prompt_ids = tokenizer.encode(prompt_text)
    if len(prompt_ids) > max_ctx:
        prompt_ids = prompt_ids[-max_ctx:]

    ids = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    past_kvs = None
    generated_ids: list[int] = []
    stop_markers = ("<|end|>", "<|user|>")

    for step in range(max_tokens):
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
                clean = decoded.split(marker, 1)[0].strip()
                return clean, len(prompt_ids), len(generated_ids)

    return tokenizer.decode(generated_ids).strip(), len(prompt_ids), len(generated_ids)


def make_handler(
    model: torch.nn.Module,
    tokenizer: ByteBPETokenizer | FastBPETokenizer,
    device: torch.device,
    model_name: str,
    cram_steps: int | None = None,
    library: BookLibrary | None = None,
) -> type[BaseHTTPRequestHandler]:
    """Create an OpenAI-compatible HTTP request handler bound to `model`."""

    class CRAMOpenAIHandler(BaseHTTPRequestHandler):
        def _send_json(self, status: int, payload: dict[str, Any]) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            if self.path in ("/health", "/v1/health"):
                self._send_json(200, {"status": "ok", "model": model_name})
            elif self.path == "/v1/models":
                self._send_json(
                    200,
                    {
                        "object": "list",
                        "data": [{"id": model_name, "object": "model", "owned_by": "cram-llm"}],
                    },
                )
            else:
                self._send_json(404, {"error": f"Unknown endpoint: {self.path}"})

        def do_POST(self) -> None:
            if self.path != "/v1/chat/completions":
                self._send_json(404, {"error": f"Unknown endpoint: {self.path}"})
                return

            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length)
            try:
                req = json.loads(raw.decode("utf-8"))
            except json.JSONDecodeError as exc:
                self._send_json(400, {"error": f"Invalid JSON: {exc}"})
                return

            messages = req.get("messages", [])
            max_tokens = int(req.get("max_tokens", 256))
            temperature = float(req.get("temperature", 0.4))
            rep_pen = float(req.get("repetition_penalty", 1.15))

            text, p_toks, c_toks = generate_chat_completion(
                model=model,
                tokenizer=tokenizer,
                messages=messages,
                device=device,
                max_tokens=max_tokens,
                temperature=temperature,
                repetition_penalty=rep_pen,
                cram_steps=cram_steps,
                library=library,
            )
            self._send_json(
                200,
                {
                    "id": f"chatcmpl-{uuid.uuid4().hex[:12]}",
                    "object": "chat.completion",
                    "created": int(time.time()),
                    "model": model_name,
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": text},
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {
                        "prompt_tokens": p_toks,
                        "completion_tokens": c_toks,
                        "total_tokens": p_toks + c_toks,
                    },
                },
            )

    return CRAMOpenAIHandler


def main() -> None:
    parser = argparse.ArgumentParser(description="OpenAI-compatible local server for cram-llm")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--tokenizer", required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8083)
    parser.add_argument("--books-dir", default=None)
    parser.add_argument("--cram-steps", type=int, default=None)
    parser.add_argument("--model-name", default="cram-hybrid-v3")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = load_tokenizer(args.tokenizer)
    model, _ = load_checkpoint(args.checkpoint, device=device)
    model.eval()

    library = BookLibrary()
    if args.books_dir:
        n_chunks = library.add_directory(args.books_dir)
        print(f"Indexed {n_chunks} book chunks from {args.books_dir}")

    handler = make_handler(
        model=model,
        tokenizer=tokenizer,
        device=device,
        model_name=args.model_name,
        cram_steps=args.cram_steps,
        library=library,
    )
    server = ThreadingHTTPServer((args.host, args.port), handler)
    print(
        f"CRAM OpenAI server ({model.num_parameters()/1e6:.2f}M params) listening on "
        f"http://{args.host}:{args.port}/v1/chat/completions"
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down CRAM server.")
        server.server_close()


if __name__ == "__main__":
    main()
