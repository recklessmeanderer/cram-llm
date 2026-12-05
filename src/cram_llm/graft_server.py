"""Drop-In Local Server & Chat CLI for CRAM-Grafted Pretrained Models (Bonsai Replacement).

Serves `/v1/chat/completions` (with full OpenAI `tools`/`tool_calls` support),
`/v1/models`, and `/health` using your CRAM-grafted Qwen2.5-Coder-1.5B (or 0.5B),
zero-VRAM BookLibrary RAG, and automatic MCP tool bridging from your existing
Bonsai `webui-config.json` (Llama-Bridge Second Brain, Context7, RXN Chemistry).

Usage:
    # Interactive terminal chat with mounted books/ + live MCP tools:
    uv run python -m cram_llm.graft_server \
        --base-model Qwen/Qwen2.5-Coder-1.5B-Instruct \
        --adapter checkpoints_graft/cram_adapter_qwen1.5b.pt \
        --books-dir books/ \
        --chat

    # Drop-in OpenAI server for Llama-Bridge on port 8082 (replaces Bonsai):
    uv run python -m cram_llm.graft_server \
        --base-model Qwen/Qwen2.5-Coder-1.5B-Instruct \
        --adapter checkpoints_graft/cram_adapter_qwen1.5b.pt \
        --books-dir books/ \
        --port 8082
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import re
import threading
import time
import uuid

# Reduce CUDA memory fragmentation on 6 GB GPUs before PyTorch initializes allocator
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import torch

from cram_llm.books import BookLibrary
from cram_llm.graft import CRAMGraftedModel
from cram_llm.mcp_bridge import (
    DEFAULT_WEBUI_MCP_CONFIG,
    MCPToolBridge,
    load_webui_mcp_config,
    parse_qwen_tool_calls,
)
from cram_llm.online_learner import OnlineCRAMLearner
from cram_llm.web_ui import WEB_UI_HTML


DEFAULT_SYSTEM_PROMPT = (
    "Be direct, technical, and concise. Return clean code or factual answers "
    "without preambles, lecturing, or unnecessary disclaimers."
)


def _log(tag: str, msg: str) -> None:
    ts = datetime.datetime.now().strftime("%H:%M:%S")
    print(f"[{ts}] [{tag}] {msg}", flush=True)


def _vram_mb() -> str:
    if not torch.cuda.is_available():
        return "CPU"
    alloc = torch.cuda.memory_allocated() / (1024 * 1024)
    resv = torch.cuda.memory_reserved() / (1024 * 1024)
    return f"{alloc:.0f}MiB alloc / {resv:.0f}MiB reserved"


class _TokenStatsStreamer:
    """Lightweight HuggingFace generate() streamer reporting prefill TTFT and live decode tok/s."""

    def __init__(self, prompt_len: int, verbose: bool = True, log_every: int = 32) -> None:
        self.prompt_len = prompt_len
        self.verbose = verbose
        self.log_every = log_every
        self.t_start = time.perf_counter()
        self.t_first_tok: float | None = None
        self.n_calls = 0
        self.n_gen = 0
        self.ttft = 0.0
        self.decode_s = 0.0

    def put(self, value: torch.Tensor) -> None:
        now = time.perf_counter()
        self.n_calls += 1
        # HF generate() calls put() once with the prompt ids before decoding starts
        if self.n_calls == 1:
            return
        self.n_gen += 1
        if self.t_first_tok is None:
            self.t_first_tok = now
            self.ttft = max(now - self.t_start, 1e-6)
            if self.verbose:
                prefill_tps = self.prompt_len / self.ttft
                _log(
                    "PREFILL",
                    f"{self.prompt_len} tok in {self.ttft:.2f}s ({prefill_tps:.1f} tok/s) | TTFT={self.ttft:.2f}s",
                )
        elif self.verbose and self.log_every > 0 and (self.n_gen % self.log_every == 0):
            elapsed_dec = max(now - self.t_first_tok, 1e-6)
            dec_tps = (self.n_gen - 1) / elapsed_dec
            _log("DECODE", f"{self.n_gen} tok generated | {dec_tps:.1f} tok/s | VRAM={_vram_mb()}")

    def end(self) -> None:
        now = time.perf_counter()
        if self.t_first_tok is not None:
            self.decode_s = max(now - self.t_first_tok, 1e-6)


_DOMAIN_TOOL_HINTS: list[tuple[tuple[str, ...], tuple[str, ...]]] = [
    (
        ("retro", "retrosynth", "synthesis", "synthesize", "smiles", "molecule", "chemical", "chemistry", "reaction", "product", "reactant", "compound", "caffeine", "aspirin", "drug"),
        ("retro_tree_prediction", "retro_prediction", "product_prediction"),
    ),
    (
        ("memory", "remember", "recall", "second brain", "knowledge graph", "ingest", "note"),
        ("recall_memory", "record_memory", "query_second_brain", "ingest_second_brain_document", "explore_knowledge_graph"),
    ),
    (
        ("docs", "documentation", "library", "package", "api"),
        ("resolve-library-id", "query-docs", "get-library-docs"),
    ),
]


def _select_relevant_tools(
    query: str,
    tools: list[dict[str, Any]],
    max_tools: int = 4,
) -> list[dict[str, Any]]:
    """Select only the top-K relevant MCP tools for a query so 1.5B prompts never truncate."""
    if len(tools) <= max_tools:
        return tools
    q_low = query.lower()
    q_words = set(re.findall(r"[a-z0-9_]+", q_low))

    # Boosted tool names from domain hints
    boosted: set[str] = set()
    for triggers, tool_names in _DOMAIN_TOOL_HINTS:
        if any(t in q_low for t in triggers):
            boosted.update(tool_names)

    scored: list[tuple[float, int, dict[str, Any]]] = []
    for idx, t in enumerate(tools):
        fn = t.get("function", {})
        name = str(fn.get("name", ""))
        desc = str(fn.get("description", ""))
        haystack = set(re.findall(r"[a-z0-9_]+", f"{name} {desc}".lower()))
        score = float(len(q_words & haystack))
        if name in boosted:
            score += 20.0
        if name.lower() in q_low:
            score += 30.0
        scored.append((score, -idx, t))

    scored.sort(reverse=True)
    return [t for _, _, t in scored[:max_tools]]


def _digest_tool_result_for_model(tool_name: str, result_str: str) -> str:
    """Pre-format verbose chemistry MCP JSON into a compact route digest for the 1.5B model."""
    try:
        data = json.loads(result_str)
    except (json.JSONDecodeError, TypeError):
        return result_str[:3000] + ("\n...[truncated]" if len(result_str) > 3000 else "")

    if tool_name == "retro_tree_prediction" and isinstance(data, dict) and isinstance(data.get("result"), list):
        routes = data["result"]
        if not routes:
            return "No retrosynthesis routes found."
        lines = [f"Found {len(routes)} retrosynthesis routes. Top {min(3, len(routes))} routes:"]
        for r_idx, route in enumerate(routes[:3], 1):
            arcs = route.get("arcs") or []
            score = route.get("score", 0.0)
            lines.append(f"Route {r_idx} (steps={len(arcs)}, score={score:.4g}):")
            if not arcs:
                lines.append("  - No expansion steps found (open_nodes unchanged).")
                continue
            for s_idx, arc in enumerate(arcs, 1):
                prod = arc.get("product", "")
                reacs = arc.get("reactants") or []
                reac_str = " + ".join(str(x) for x in reacs[:5]) + (" + ..." if len(reacs) > 5 else "")
                conf = arc.get("confidence")
                fl = arc.get("forward_likelihood")
                metrics = []
                if isinstance(conf, (int, float)):
                    metrics.append(f"conf={conf:.3f}")
                if isinstance(fl, (int, float)):
                    metrics.append(f"fwd={fl:.3f}")
                m_str = f" ({', '.join(metrics)})" if metrics else ""
                lines.append(f"  - Step {s_idx}: {reac_str} -> {prod}{m_str}")
        return "\n".join(lines)

    if tool_name in ("retro_prediction", "product_prediction") and isinstance(data, dict):
        preds = data.get("predictions") or data.get("result") or []
        if isinstance(preds, list) and preds:
            lines = [f"Top {min(5, len(preds))} {tool_name} results:"]
            for i, p in enumerate(preds[:5], 1):
                if isinstance(p, dict):
                    smi = p.get("smiles") or p.get("product") or p.get("reactants") or str(p)
                    conf = p.get("confidence")
                    c_str = f" (conf={conf:.3f})" if isinstance(conf, (int, float)) else ""
                    lines.append(f"{i}. {smi}{c_str}")
                else:
                    lines.append(f"{i}. {p}")
            return "\n".join(lines)

    return result_str[:3000] + ("\n...[truncated]" if len(result_str) > 3000 else "")


@torch.no_grad()
def run_grafted_completion(
    model: CRAMGraftedModel,
    tokenizer: Any,
    messages: list[dict[str, Any]],
    max_tokens: int = 512,
    temperature: float = 0.3,
    cram_steps: int | None = None,
    library: BookLibrary | None = None,
    top_k_books: int = 3,
    tools: list[dict[str, Any]] | None = None,
    mcp_bridge: MCPToolBridge | None = None,
    max_tool_rounds: int = 3,
    verbose_tools: bool = False,
) -> tuple[str, list[dict[str, Any]], int, int]:
    """Generate a chat completion with optional BM25 book RAG, OpenAI tools, and MCP tool loop.

    Returns:
        (assistant_text, tool_calls, prompt_tokens, completion_tokens)
    """
    model.eval()
    model.set_cram_steps(cram_steps)

    msgs = [dict(m) for m in messages]
    if not any(str(m.get("role", "")).lower() == "system" for m in msgs):
        msgs.insert(0, {"role": "system", "content": DEFAULT_SYSTEM_PROMPT})
    user_msgs = [str(m.get("content", "")) for m in msgs if str(m.get("role", "")).lower() == "user"]
    last_user = user_msgs[-1] if user_msgs else ""
    # For short follow-ups ("summarize this book", "tell me more"), include previous user turn for RAG
    rag_query = (
        f"{user_msgs[-2]} {last_user}"
        if len(user_msgs) >= 2 and len(last_user.split()) <= 8
        else last_user
    )

    if verbose_tools:
        preview = last_user.replace("\n", " ")[:120]
        _log("REQ", f"prompt={preview!r} | cram_steps={cram_steps} | temp={temperature} | max_tok={max_tokens}")

    if library is not None and len(library) > 0 and last_user:
        q_low = last_user.lower()
        is_catalog_query = any(
            kw in q_low
            for kw in ("what books", "list the books", "list books", "which books", "what files", "indexed", "in your library")
        )
        if is_catalog_query:
            sources = library.list_sources()
            preview_list = "\n".join(f"- {name} ({cnt} chunks)" for name, cnt in sources[:60])
            more = f"\n...and {len(sources) - 60} more files." if len(sources) > 60 else ""
            sys_note = (
                f"You have a local indexed BookLibrary containing {len(sources)} files ({len(library)} chunks). "
                f"Here are the indexed files (answer the user directly from this list):\n{preview_list}{more}"
            )
            if verbose_tools:
                _log("BOOKS", f"Injected library catalog ({len(sources)} files)")
            if msgs and str(msgs[0].get("role", "")).lower() == "system":
                msgs[0]["content"] = f"{msgs[0]['content']}\n\n{sys_note}"
            else:
                msgs.insert(0, {"role": "system", "content": sys_note})
        else:
            hits = library.search(rag_query, top_k=top_k_books)
            # When MCP tools are active, keep RAG compact so tool schemas & system prompt never truncate
            if hits and not (mcp_bridge is not None and any(k in q_low for k in ("retro", "retrosynth", "predict", "tool", "smiles", "reaction"))):
                if verbose_tools:
                    sources_str = ", ".join(f"{h.source} ({h.location})" for h in hits)
                    _log("BOOKS", f"Retrieved {len(hits)} chunks: {sources_str}")
                ref_block = "\n".join(f"[{h.source} | {h.location}] {h.text[:450]}" for h in hits)
                sys_note = (
                    "Reference excerpts from the user's local library (cite [source | location] when relevant):\n"
                    + ref_block
                )
                if msgs and str(msgs[0].get("role", "")).lower() == "system":
                    msgs[0]["content"] = f"{msgs[0]['content']}\n\n{sys_note}"
                else:
                    msgs.insert(0, {"role": "system", "content": sys_note})
            elif verbose_tools:
                _log("BOOKS", "Skipped/no matching book chunks for query")

    active_tools = tools
    if active_tools is None and mcp_bridge is not None and mcp_bridge.openai_tools:
        active_tools = _select_relevant_tools(rag_query or last_user, mcp_bridge.openai_tools, max_tools=4)
        if verbose_tools:
            sel_names = [t["function"]["name"] for t in active_tools]
            _log("TOOLS", f"Routed {len(active_tools)}/{len(mcp_bridge.openai_tools)} MCP tools: {sel_names}")

    device = next(model.base_model.parameters()).device
    total_prompt_toks = 0
    total_comp_toks = 0
    executed_tool_outputs: list[tuple[str, str]] = []

    def _attach_tool_outputs(reply_text: str) -> str:
        if not executed_tool_outputs:
            return reply_text
        sections = [reply_text.rstrip()]
        for t_name, full_res in executed_tool_outputs:
            pretty = full_res
            try:
                pretty = json.dumps(json.loads(full_res), indent=2, ensure_ascii=False)
            except (json.JSONDecodeError, TypeError):
                pass
            if len(pretty) > 200000:
                pretty = pretty[:200000] + "\n... [truncated]"
            sections.append(f"\n---\n**MCP Tool Output (`{t_name}`):**\n```json\n{pretty}\n```")
        return "\n".join(sections)

    def _format_compact_tools_block(tools_list: list[dict[str, Any]]) -> str:
        lines = [
            "You have access to these tools. To call a tool, respond ONLY with a valid JSON object inside <tool_call> tags:",
            '<tool_call>\n{"name": "<tool_name>", "arguments": {<args>}}\n</tool_call>',
            "Copy any SMILES strings or arguments verbatim from the user prompt.",
            "Available tools:",
        ]
        for t in tools_list:
            fn = t.get("function", {})
            name = fn.get("name", "")
            desc = str(fn.get("description", "")).strip()[:120]
            props = (fn.get("parameters") or {}).get("properties") or {}
            req = (fn.get("parameters") or {}).get("required") or []
            arg_names = [f"{k}{'*' if k in req else ''}" for k in list(props.keys())[:6]]
            lines.append(f"- {name}({', '.join(arg_names)}): {desc}")
        return "\n".join(lines)

    for _round in range(max_tool_rounds + 1):
        round_msgs = [dict(m) for m in msgs]
        allow_tool_calls = bool(active_tools) and _round == 0
        if allow_tool_calls:
            tool_block = _format_compact_tools_block(active_tools)
            if round_msgs and str(round_msgs[0].get("role", "")).lower() == "system":
                round_msgs[0]["content"] = f"{round_msgs[0]['content']}\n\n{tool_block}"
            else:
                round_msgs.insert(0, {"role": "system", "content": tool_block})
        elif active_tools and _round > 0:
            summary_note = (
                "The tool has already executed and returned the result above. "
                "Present the complete tool result clearly to the user in markdown. Do NOT call any more tools."
            )
            if round_msgs and str(round_msgs[0].get("role", "")).lower() == "system":
                round_msgs[0]["content"] = f"{round_msgs[0]['content']}\n\n{summary_note}"
            else:
                round_msgs.insert(0, {"role": "system", "content": summary_note})

        prompt_str = tokenizer.apply_chat_template(
            round_msgs, tokenize=False, add_generation_prompt=True
        )

        inputs = tokenizer(prompt_str, return_tensors="pt")
        # Cap prompt tokens so 6 GB VRAM never OOMs (2048 is safe with logits_to_keep=1)
        max_prompt_toks = 2048
        if inputs["input_ids"].shape[1] > max_prompt_toks:
            inputs = {k: v[:, -max_prompt_toks:] for k, v in inputs.items()}
        inputs = {k: v.to(device) for k, v in inputs.items()}
        prompt_len = int(inputs["input_ids"].shape[1])
        total_prompt_toks += prompt_len

        gen_kwargs: dict[str, Any] = {
            "max_new_tokens": max_tokens,
            "use_cache": True,
            "logits_to_keep": 1,  # Only materialize last-token logits (saves ~1.2 GB VRAM!)
            "repetition_penalty": 1.12,
            "pad_token_id": tokenizer.pad_token_id or tokenizer.eos_token_id,
        }
        effective_temp = min(temperature, 0.15) if (active_tools and _round == 0) else temperature
        if effective_temp <= 0.0:
            gen_kwargs["do_sample"] = False
        else:
            gen_kwargs["do_sample"] = True
            gen_kwargs["temperature"] = effective_temp
            gen_kwargs["top_p"] = 0.9

        streamer = _TokenStatsStreamer(prompt_len=prompt_len, verbose=verbose_tools, log_every=32)
        gen_kwargs["streamer"] = streamer

        t_gen = time.perf_counter()
        try:
            out_ids = model.generate(**inputs, **gen_kwargs)
        except TypeError:
            # Fallback if a model/transformers version doesn't accept logits_to_keep
            gen_kwargs.pop("logits_to_keep", None)
            out_ids = model.generate(**inputs, **gen_kwargs)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            # Retry with shorter context & fewer tokens so server stays alive
            short_in = {k: v[:, -640:] for k, v in inputs.items()}
            gen_kwargs["max_new_tokens"] = min(max_tokens, 256)
            out_ids = model.generate(**short_in, **gen_kwargs)
            prompt_len = int(short_in["input_ids"].shape[1])
        gen_dt = time.perf_counter() - t_gen
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        new_ids = out_ids[0, prompt_len:]
        n_new = int(new_ids.numel())
        total_comp_toks += n_new
        raw_text = tokenizer.decode(new_ids, skip_special_tokens=True).strip()

        if verbose_tools:
            gates = [round(float(m.gate.item()), 4) for m in model.cram_adapters.values()]
            dec_tps = max(n_new - 1, 1) / max(streamer.decode_s, 1e-6) if streamer.decode_s > 0 else n_new / max(gen_dt, 1e-6)
            prefill_tps = prompt_len / max(streamer.ttft, 1e-6) if streamer.ttft > 0 else 0.0
            _log(
                "STATS",
                f"round={_round + 1} | prefill={prompt_len} tok ({prefill_tps:.1f} tok/s) | "
                f"decode={n_new} tok ({dec_tps:.1f} tok/s) | total={gen_dt:.2f}s | "
                f"CRAM gates={gates} | VRAM={_vram_mb()}",
            )

        if allow_tool_calls:
            clean_text, parsed_calls = parse_qwen_tool_calls(raw_text)
        else:
            clean_text, parsed_calls = raw_text, []

        # If caller supplied external OpenAI tools (no internal MCP loop), return tool_calls directly
        if parsed_calls and (mcp_bridge is None or tools is not None):
            if verbose_tools:
                _log("TOOLS", f"Returning {len(parsed_calls)} OpenAI tool_calls to client")
            return clean_text, parsed_calls, total_prompt_toks, total_comp_toks

        # If internal MCP bridge is active, execute tool calls and loop for the final grounded answer
        if parsed_calls and mcp_bridge is not None and _round < max_tool_rounds:
            msgs.append({"role": "assistant", "content": raw_text})
            for call in parsed_calls:
                t_name = call["function"]["name"]
                t_args = call["function"]["arguments"]
                if verbose_tools:
                    _log("MCP->", f"{t_name}({t_args})")
                t_mcp = time.perf_counter()
                result_str = mcp_bridge.call_tool(t_name, t_args)
                mcp_dt = time.perf_counter() - t_mcp
                if verbose_tools:
                    res_prev = result_str.replace("\n", " ")[:140]
                    _log("MCP<-", f"{t_name} returned {len(result_str)} chars in {mcp_dt:.2f}s: {res_prev!r}")
                executed_tool_outputs.append((t_name, result_str))
                # Pre-digest verbose chemistry JSON so the 1.5B model summarizes cleanly without echoing raw SMILES arrays
                model_res = _digest_tool_result_for_model(t_name, result_str)
                msgs.append({"role": "tool", "name": t_name, "content": model_res})
            continue

        final_reply = _attach_tool_outputs(clean_text or raw_text)
        if verbose_tools:
            resp_prev = final_reply.replace("\n", " ")[:140]
            _log("RESP", f"done ({total_comp_toks} tok): {resp_prev!r}")
        return final_reply, [], total_prompt_toks, total_comp_toks

    return _attach_tool_outputs(clean_text or raw_text), [], total_prompt_toks, total_comp_toks


def main() -> None:
    parser = argparse.ArgumentParser(description="Local Server / Chat for CRAM-Grafted Qwen2.5-Coder")
    parser.add_argument("--base-model", default="Qwen/Qwen2.5-Coder-1.5B-Instruct")
    parser.add_argument("--adapter", default=None, help="Path to trained cram_adapter_*.pt")
    parser.add_argument("--books-dir", default=None, help="Optional folder of .pdf/.md/.txt/.py books")
    parser.add_argument("--book-cache", default="data/book_index_cache.json", help="Persistent BM25 book cache path")
    parser.add_argument("--max-book-mb", type=float, default=25.0, help="Skip PDFs/files larger than this MB limit")
    parser.add_argument("--watch-books-interval", type=int, default=120, help="Seconds between scanning books-dir for new files (0 disables)")
    parser.add_argument(
        "--mcp-config",
        default=str(DEFAULT_WEBUI_MCP_CONFIG),
        help="Path to Bonsai webui-config.json (set to '' to disable MCP)",
    )
    parser.add_argument("--no-mcp", action="store_true", help="Disable automatic MCP bridge")
    parser.add_argument("--quiet", action="store_true", help="Disable detailed inference/RAG/MCP logs")
    parser.add_argument(
        "--no-auto-learn",
        action="store_true",
        help="Disable automatic real-time CRAM+LoRA micro-updates (enabled by default)",
    )
    parser.add_argument("--replay-path", default="data/online_replay.jsonl", help="Replay buffer for online learning")
    parser.add_argument("--cram-steps", type=int, default=4)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8083)
    parser.add_argument("--chat", action="store_true", help="Launch interactive terminal chat instead of HTTP server")
    args = parser.parse_args()

    dtype = torch.float16 if torch.cuda.is_available() else torch.float32
    print(f"Loading {args.base_model} ({dtype}) + CRAM adapter ({args.adapter or 'zero-init'})...")
    model, tokenizer = CRAMGraftedModel.from_pretrained(
        base_model_id=args.base_model,
        adapter_path=args.adapter,
        torch_dtype=dtype,
        device_map="auto" if torch.cuda.is_available() else None,
    )
    model.set_cram_steps(args.cram_steps)

    mcp_bridge: MCPToolBridge | None = None
    if not args.no_mcp and args.mcp_config and Path(args.mcp_config).exists():
        servers = load_webui_mcp_config(args.mcp_config)
        if servers:
            mcp_bridge = MCPToolBridge(servers)
            mcp_bridge.discover_all(verbose=True)

    library = BookLibrary()
    if args.books_dir:
        cached = library.load_cache(args.book_cache)
        if cached:
            _log("BOOKS", f"Loaded {cached} cached book chunks from {args.book_cache}")

        books_root = Path(args.books_dir).resolve()
        valid_categories = {
            "AI_&_Engineering",
            "BioAcoustics_&_Wellness",
            "Esoteric_&_Philosophy",
            "Science_&_RF_Research",
            "Trading_&_Finance_Research",
        }

        def _auto_ingest_new_book(book_path: Path, n_chunks: int) -> None:
            _log("BOOKS", f"New book detected: {book_path.name} (+{n_chunks} chunks)")
            if mcp_bridge is None:
                return
            try:
                rel_parts = book_path.resolve().relative_to(books_root).parts
                category = rel_parts[0] if (rel_parts and rel_parts[0] in valid_categories) else "AI_&_Engineering"
            except Exception:
                category = "AI_&_Engineering"
            res = mcp_bridge.call_tool(
                "ingest_second_brain_document",
                {
                    "title": book_path.name,
                    "content": str(book_path.resolve()),
                    "source_type": "local",
                    "source_uri": f"file://{book_path.resolve()}",
                    "category": category,
                },
            )
            _log("BOOKS->SB", f"Auto-ingested '{book_path.name}' ({category}): {res[:140]!r}")

        def _bg_index_and_watch() -> None:
            _log("BOOKS", f"Background indexing {args.books_dir} (max {args.max_book_mb:.0f}MB/file)...")
            # Initial pass: index existing files into local BM25 cache without re-ingesting old files
            library.add_directory(
                args.books_dir,
                max_file_mb=args.max_book_mb,
                cache_path=args.book_cache,
                progress_cb=lambda msg: _log("BOOKS", msg),
            )
            # Continuous watcher: any NEW file dropped into 01_Second_Brain is indexed + auto-ingested!
            if args.watch_books_interval > 0:
                _log("BOOKS", f"Watching {args.books_dir} every {args.watch_books_interval}s for new arrivals...")
                while True:
                    time.sleep(args.watch_books_interval)
                    library.add_directory(
                        args.books_dir,
                        max_file_mb=args.max_book_mb,
                        cache_path=args.book_cache,
                        progress_cb=lambda msg: _log("BOOKS", msg),
                        on_new_file=_auto_ingest_new_book,
                    )

        threading.Thread(target=_bg_index_and_watch, daemon=True).start()

    auto_learn_default = not args.no_auto_learn
    adapter_save_path = args.adapter or "checkpoints_graft/cram_adapter_online.pt"
    learner = OnlineCRAMLearner(
        model=model,
        tokenizer=tokenizer,
        adapter_path=adapter_save_path,
        replay_path=args.replay_path,
    )
    _log(
        "LEARN",
        f"Online learner ready (adapter={adapter_save_path}, replay={len(learner.replay_buffer)} turns, auto_learn={auto_learn_default})",
    )

    if args.chat:
        history: list[dict[str, str]] = []
        cram_steps = args.cram_steps
        print("Interactive CRAM-Grafted Chat. Commands: /book <path>, /tools, /clear, /steps N, /quit\n")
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
                print("[History cleared]")
                continue
            if user_msg == "/tools":
                names = [t["function"]["name"] for t in (mcp_bridge.openai_tools if mcp_bridge else [])]
                print(f"[MCP Tools ({len(names)}): {', '.join(names) or 'none'}]")
                continue
            if user_msg.startswith("/steps "):
                cram_steps = int(user_msg.split()[1])
                print(f"[CRAM test-time steps set to {cram_steps}]")
                continue
            if user_msg.startswith("/book "):
                path = user_msg.split(" ", 1)[1].strip()
                print(f"[Indexed {library.add_file(path)} chunks from {path}]")
                continue

            history.append({"role": "user", "content": user_msg})
            reply, _, _, _ = run_grafted_completion(
                model,
                tokenizer,
                history[-8:],
                cram_steps=cram_steps,
                library=library,
                mcp_bridge=mcp_bridge,
                verbose_tools=True,
            )
            history.append({"role": "assistant", "content": reply})
            print(f"Model> {reply}\n")
        return

    model_name = f"cram-grafted-{args.base_model.split('/')[-1]}"

    class GraftedOpenAIHandler(BaseHTTPRequestHandler):
        def _send_cors_headers(self) -> None:
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization")

        def do_OPTIONS(self) -> None:
            self.send_response(204)
            self._send_cors_headers()
            self.end_headers()

        def _send_json(self, status: int, payload: dict[str, Any]) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self._send_cors_headers()
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            if self.path in ("/", "/index.html"):
                body = WEB_UI_HTML.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif self.path == "/api/info":
                mcp_names = [t["function"]["name"] for t in (mcp_bridge.openai_tools if mcp_bridge else [])]
                self._send_json(
                    200,
                    {
                        "model": model_name,
                        "book_chunks": len(library),
                        "mcp_tools": mcp_names,
                        "cram_steps": args.cram_steps,
                        "online_updates": learner.total_updates,
                        "replay_size": len(learner.replay_buffer),
                        "auto_learn": auto_learn_default,
                    },
                )
            elif self.path in ("/health", "/v1/health"):
                self._send_json(200, {"status": "ok", "model": model_name})
            elif self.path == "/v1/models":
                self._send_json(
                    200,
                    {"object": "list", "data": [{"id": model_name, "object": "model", "owned_by": "cram-llm"}]},
                )
            else:
                self._send_json(404, {"error": f"Unknown endpoint: {self.path}"})

        def do_POST(self) -> None:
            if self.path == "/api/ingest_page":
                raw = self.rfile.read(int(self.headers.get("Content-Length", "0")))
                req = json.loads(raw.decode("utf-8"))
                title = str(req.get("title", "web_page")).strip() or "web_page"
                url = str(req.get("url", "")).strip()
                page_text = str(req.get("text", "")).strip()
                category = str(req.get("category", "AI_&_Engineering")).strip()
                if not page_text:
                    self._send_json(400, {"ok": False, "error": "empty page text"})
                    return
                safe_name = "".join(c if c.isalnum() or c in "._- " else "_" for c in title)[:80].strip() + ".md"
                saved_dir = Path("data/saved_pages")
                saved_dir.mkdir(parents=True, exist_ok=True)
                out_file = saved_dir / safe_name
                out_file.write_text(f"# {title}\nSource: {url}\n\n{page_text}\n", encoding="utf-8")
                chunks_added = library.add_file(out_file)
                if mcp_bridge is not None:
                    mcp_bridge.call_tool(
                        "ingest_second_brain_document",
                        {
                            "title": title,
                            "content": str(out_file.resolve()),
                            "source_type": "local",
                            "source_uri": url or f"file://{out_file.resolve()}",
                            "category": category,
                        },
                    )
                if not args.quiet:
                    _log("PAGE->SB", f"Saved '{title}' (+{chunks_added} chunks) to BookLibrary & Second Brain")
                self._send_json(200, {"ok": True, "chunks": chunks_added, "file": str(out_file)})
                return

            if self.path == "/api/learn":
                raw = self.rfile.read(int(self.headers.get("Content-Length", "0")))
                req = json.loads(raw.decode("utf-8"))
                p_txt = str(req.get("prompt", "")).strip()
                r_txt = str(req.get("response", "")).strip()
                steps = int(req.get("steps", 2))
                if not p_txt or not r_txt:
                    self._send_json(400, {"ok": False, "error": "prompt and response required"})
                    return
                res = learner.learn_interaction(p_txt, r_txt, steps=steps)
                if not args.quiet:
                    _log("LEARN", f"online update -> {res}")
                self._send_json(200 if res.get("ok") else 500, res)
                return

            if self.path != "/v1/chat/completions":
                self._send_json(404, {"error": f"Unknown endpoint: {self.path}"})
                return
            raw = self.rfile.read(int(self.headers.get("Content-Length", "0")))
            req = json.loads(raw.decode("utf-8"))
            req_tools = req.get("tools")
            req_use_mcp = bool(req.get("use_mcp", False))
            req_cram_steps = req.get("cram_steps", args.cram_steps)
            req_auto_learn = bool(req.get("auto_learn", auto_learn_default))
            with learner.lock:
                text, tool_calls, p_toks, c_toks = run_grafted_completion(
                    model=model,
                    tokenizer=tokenizer,
                    messages=req.get("messages", []),
                    max_tokens=int(req.get("max_tokens", 512)),
                    temperature=float(req.get("temperature", 0.3)),
                    cram_steps=int(req_cram_steps) if req_cram_steps is not None else None,
                    library=library,
                    tools=req_tools,
                    mcp_bridge=mcp_bridge if (req_use_mcp and not req_tools) else None,
                    verbose_tools=not args.quiet,
                )
            msg_obj: dict[str, Any] = {"role": "assistant", "content": text}
            finish = "stop"
            if tool_calls:
                msg_obj["tool_calls"] = tool_calls
                finish = "tool_calls"
            self._send_json(
                200,
                {
                    "id": f"chatcmpl-{uuid.uuid4().hex[:12]}",
                    "object": "chat.completion",
                    "created": int(time.time()),
                    "model": model_name,
                    "choices": [{"index": 0, "message": msg_obj, "finish_reason": finish}],
                    "usage": {
                        "prompt_tokens": p_toks,
                        "completion_tokens": c_toks,
                        "total_tokens": p_toks + c_toks,
                    },
                },
            )
            # Optional real-time auto-learn right after response is sent
            # Skip short/trivial replies, raw JSON, or boilerplate refusals so we never reinforce them!
            _low = text.lower()
            _is_refusal = any(
                p in _low
                for p in (
                    "i'm sorry, but i cannot",
                    "sorry, but i'm not able",
                    "i'm unable to provide",
                    "i cannot assist with that",
                    "i'm sorry, i cannot",
                    "as an ai language model",
                )
            )
            if (
                req_auto_learn
                and text
                and not tool_calls
                and not _is_refusal
                and len(text) >= 12
                and not text.lstrip().startswith("{")
            ):
                last_u = ""
                for m in req.get("messages", []):
                    if str(m.get("role", "")).lower() == "user":
                        last_u = str(m.get("content", "")).strip()
                if last_u:
                    res = learner.learn_interaction(last_u, text, steps=1)
                    if not args.quiet:
                        _log("LEARN", f"auto-learn -> {res}")

    server = ThreadingHTTPServer((args.host, args.port), GraftedOpenAIHandler)
    print(f"CRAM-Grafted Web Chat:  http://{args.host}:{args.port}/")
    print(f"CRAM-Grafted OpenAI API: http://{args.host}:{args.port}/v1/chat/completions")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        server.server_close()


if __name__ == "__main__":
    main()
