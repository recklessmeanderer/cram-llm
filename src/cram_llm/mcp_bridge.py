"""MCP Client Bridge & Qwen2.5 Tool-Call Parser for CRAM-Grafted Models.

Reads your existing Bonsai WebUI MCP config (`/home/brandon/Bonsai-demo/scripts/webui-config.json`)
so your CRAM-grafted Qwen2.5-Coder can directly call:
- Llama-Bridge & Shared Memory (`http://127.0.0.1:8085/sse?profile=local`)
- Context7 (`https://mcp.context7.com/mcp`)
- RXN Chemistry (`http://127.0.0.1:8001/mcp`)
"""

from __future__ import annotations

import ast
import asyncio
import json
import re
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

DEFAULT_WEBUI_MCP_CONFIG = Path("/home/brandon/Bonsai-demo/scripts/webui-config.json")

_TOOL_CALL_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)


@dataclass
class MCPServerEntry:
    id: str
    name: str
    url: str
    enabled: bool = True
    timeout: float = 60.0


def load_webui_mcp_config(path: str | Path = DEFAULT_WEBUI_MCP_CONFIG) -> list[MCPServerEntry]:
    """Parse enabled MCP servers from a llama-server `webui-config.json` file."""
    cfg_path = Path(path)
    if not cfg_path.exists():
        return []
    raw = json.loads(cfg_path.read_text(encoding="utf-8"))
    servers_raw = raw.get("mcpServers", [])
    if isinstance(servers_raw, str):
        servers_raw = json.loads(servers_raw)

    entries: list[MCPServerEntry] = []
    for item in servers_raw:
        if not item.get("enabled", True):
            continue
        url = str(item.get("url", "")).strip()
        if not url:
            continue
        entries.append(
            MCPServerEntry(
                id=str(item.get("id", url)),
                name=str(item.get("name", item.get("id", url))),
                url=url,
                enabled=True,
                timeout=float(item.get("requestTimeoutSeconds", 60.0)),
            )
        )
    return entries


def _extract_call_obj(obj: Any) -> dict[str, Any] | None:
    """Normalize a tool-call dict supporting name/function_name/tool and arguments/parameters."""
    if not isinstance(obj, dict):
        return None
    name = obj.get("name") or obj.get("function_name") or obj.get("tool")
    if not isinstance(name, str) or not name.strip():
        return None
    args = obj.get("arguments")
    if args is None:
        args = obj.get("parameters", {})
    args_str = args if isinstance(args, str) else json.dumps(args, ensure_ascii=False)
    return {
        "id": f"call_{uuid.uuid4().hex[:12]}",
        "type": "function",
        "function": {"name": name.strip(), "arguments": args_str},
    }


def _parse_dict_blob(blob: str) -> Any:
    # Strip stray bare token right after '{' (e.g. '{lng "name": ...}')
    blob = re.sub(r"^\{\s*[A-Za-z_]+\s+(?=[\"'])", "{", blob.strip())
    try:
        return json.loads(blob)
    except json.JSONDecodeError:
        pass
    try:
        return ast.literal_eval(blob)
    except (ValueError, SyntaxError):
        pass
    # Handle JS-like unquoted keys and mixed JSON null/true/false with single quotes
    fixed = re.sub(r"([{,]\s*)([A-Za-z_][A-Za-z0-9_]*)(\s*:)", r'\1"\2"\3', blob)
    fixed = re.sub(r"\bnull\b", "None", fixed)
    fixed = re.sub(r"\btrue\b", "True", fixed)
    fixed = re.sub(r"\bfalse\b", "False", fixed)
    try:
        return ast.literal_eval(fixed)
    except (ValueError, SyntaxError):
        return None


def _compact_schema(schema: dict[str, Any]) -> dict[str, Any]:
    """Trim overly verbose MCP parameter descriptions so small models stay crisp."""
    if not isinstance(schema, dict):
        return {"type": "object", "properties": {}}
    out = dict(schema)
    props = out.get("properties")
    if isinstance(props, dict):
        compact_props: dict[str, Any] = {}
        for k, v in props.items():
            if isinstance(v, dict):
                cv = {pk: pv for pk, pv in v.items() if pk in ("type", "description", "default", "enum")}
                if "description" in cv and isinstance(cv["description"], str):
                    cv["description"] = cv["description"].strip()[:90]
                compact_props[k] = cv
            else:
                compact_props[k] = v
        out["properties"] = compact_props
    return out


def parse_qwen_tool_calls(text: str) -> tuple[str, list[dict[str, Any]]]:
    """Extract Qwen2.5 `<tool_call>{...}</tool_call>`, bare JSON, or Python-dict tool calls into OpenAI format.

    Returns:
        (clean_text_without_tool_blocks, list_of_openai_tool_call_dicts)
    """
    tool_calls: list[dict[str, Any]] = []
    for match in _TOOL_CALL_RE.finditer(text):
        call = _extract_call_obj(_parse_dict_blob(match.group(1)))
        if call is not None:
            tool_calls.append(call)

    clean = _TOOL_CALL_RE.sub("", text).strip()

    # Fallback: strip optional ```json fences or scan inline {...} dict objects (JSON or single-quoted Python dict)
    if not tool_calls:
        candidate = clean
        if candidate.startswith("```"):
            candidate = re.sub(r"^```(?:json)?\s*", "", candidate)
            candidate = re.sub(r"\s*```$", "", candidate).strip()
        call = _extract_call_obj(_parse_dict_blob(candidate))
        if call is not None:
            tool_calls.append(call)
            clean = ""
        else:
            # Scan balanced top-level {...} blocks for tool-call dicts
            depth = 0
            start = -1
            for i, ch in enumerate(candidate):
                if ch == "{":
                    if depth == 0:
                        start = i
                    depth += 1
                elif ch == "}" and depth > 0:
                    depth -= 1
                    if depth == 0 and start >= 0:
                        call = _extract_call_obj(_parse_dict_blob(candidate[start : i + 1]))
                        if call is not None:
                            tool_calls.append(call)
                            break

    return clean, tool_calls


class MCPToolBridge:
    """Synchronous-friendly bridge to remote SSE / Streamable-HTTP MCP servers."""

    # Prevent local model from recursively calling cloud-to-local delegation tools
    PRUNED_RECURSIVE_TOOLS = {
        "implement_code",
        "generate_tests",
        "refactor_code",
        "fix_code",
        "generate_docs",
        "distill_logs",
        "red_team_code",
        "audit_privacy",
        "generate_mock_data",
        "inspect_image",
        "check_local_model_health",
        "run_token_economizer",
        "manage_tool_pruning",
        "consolidate_memories",
        "prune_memories",
        "export_memories",
        "delete_second_brain_node",
        "delete_second_brain_edge",
    }

    def __init__(self, servers: list[MCPServerEntry], prune_recursive: bool = True) -> None:
        self.servers = servers
        self.prune_recursive = prune_recursive
        self.openai_tools: list[dict[str, Any]] = []
        self._tool_to_server: dict[str, MCPServerEntry] = {}

    @staticmethod
    def _is_sse_url(url: str) -> bool:
        return "/sse" in url.lower()

    async def _discover_server(self, srv: MCPServerEntry) -> list[dict[str, Any]]:
        from mcp import ClientSession
        from mcp.client.sse import sse_client
        try:
            from mcp.client.streamable_http import streamable_http_client as _http_client
        except ImportError:
            from mcp.client.streamable_http import streamablehttp_client as _http_client

        discovered: list[dict[str, Any]] = []
        if self._is_sse_url(srv.url):
            async with sse_client(srv.url, timeout=10.0) as (read, write):
                async with ClientSession(read, write) as session:
                    await session.initialize()
                    resp = await session.list_tools()
                    for t in resp.tools:
                        discovered.append(
                            {
                                "type": "function",
                                "function": {
                                    "name": t.name,
                                    "description": (t.description or "").strip()[:140],
                                    "parameters": _compact_schema(
                                        getattr(t, "input_schema", None)
                                        or getattr(t, "inputSchema", None)
                                        or {"type": "object", "properties": {}}
                                    ),
                                },
                            }
                        )
        else:
            async with _http_client(srv.url) as (read, write, *_):
                async with ClientSession(read, write) as session:
                    await session.initialize()
                    resp = await session.list_tools()
                    for t in resp.tools:
                        discovered.append(
                            {
                                "type": "function",
                                "function": {
                                    "name": t.name,
                                    "description": (t.description or "").strip()[:140],
                                    "parameters": _compact_schema(
                                        getattr(t, "input_schema", None)
                                        or getattr(t, "inputSchema", None)
                                        or {"type": "object", "properties": {}}
                                    ),
                                },
                            }
                        )
        return discovered

    async def _call_server_tool(
        self, srv: MCPServerEntry, tool_name: str, arguments: dict[str, Any]
    ) -> str:
        from mcp import ClientSession
        from mcp.client.sse import sse_client
        try:
            from mcp.client.streamable_http import streamable_http_client as _http_client
        except ImportError:
            from mcp.client.streamable_http import streamablehttp_client as _http_client

        def _extract_text(result: Any) -> str:
            parts: list[str] = []
            for item in getattr(result, "content", []) or []:
                txt = getattr(item, "text", None)
                if txt is not None:
                    parts.append(str(txt))
                else:
                    parts.append(str(item))
            return "\n".join(parts) if parts else str(result)

        if self._is_sse_url(srv.url):
            async with sse_client(srv.url, timeout=srv.timeout) as (read, write):
                async with ClientSession(read, write) as session:
                    await session.initialize()
                    res = await session.call_tool(tool_name, arguments=arguments)
                    return _extract_text(res)
        else:
            import httpx

            timeout_cfg = httpx.Timeout(srv.timeout, read=srv.timeout)
            async with httpx.AsyncClient(timeout=timeout_cfg) as http_client:
                async with _http_client(srv.url, http_client=http_client) as (read, write, *_):
                    async with ClientSession(read, write) as session:
                        await session.initialize()
                        res = await session.call_tool(tool_name, arguments=arguments)
                        return _extract_text(res)

    def discover_all(self, verbose: bool = True) -> list[dict[str, Any]]:
        """Connect to each enabled MCP server, register tools, and skip offline servers cleanly."""
        self.openai_tools = []
        self._tool_to_server = {}

        for srv in self.servers:
            try:
                tools = asyncio.run(asyncio.wait_for(self._discover_server(srv), timeout=12.0))
                kept = 0
                for t in tools:
                    t_name = t["function"]["name"]
                    if self.prune_recursive and t_name in self.PRUNED_RECURSIVE_TOOLS:
                        continue
                    self._tool_to_server[t_name] = srv
                    self.openai_tools.append(t)
                    kept += 1
                if verbose:
                    print(f"[MCP] Connected {srv.name}: {kept} tools (of {len(tools)})")
            except Exception as exc:
                if verbose:
                    print(f"[MCP] Skipped {srv.name} ({srv.url}): {type(exc).__name__}")
        return self.openai_tools

    def call_tool(self, tool_name: str, arguments: dict[str, Any] | str) -> str:
        """Execute a tool call on the MCP server that owns `tool_name`."""
        srv = self._tool_to_server.get(tool_name)
        if srv is None:
            return json.dumps({"error": f"Unknown MCP tool: {tool_name}"})
        if isinstance(arguments, str):
            try:
                args_dict = json.loads(arguments) if arguments.strip() else {}
            except json.JSONDecodeError:
                args_dict = {}
        else:
            args_dict = dict(arguments)
        # Drop explicit None/null optional args so MCP schemas use their defaults
        args_dict = {k: v for k, v in args_dict.items() if v is not None}
        # Trim accidental unbalanced trailing ')' when model copies "(SMILES)" from prose
        for smi_key in ("product", "reactants"):
            if isinstance(args_dict.get(smi_key), str):
                s = args_dict[smi_key].strip()
                while s.endswith(")") and s.count(")") > s.count("("):
                    s = s[:-1]
                args_dict[smi_key] = s
        try:
            return asyncio.run(
                asyncio.wait_for(
                    self._call_server_tool(srv, tool_name, args_dict), timeout=srv.timeout
                )
            )
        except Exception as exc:
            return json.dumps({"error": f"MCP call failed ({tool_name}): {type(exc).__name__}: {exc}"})
