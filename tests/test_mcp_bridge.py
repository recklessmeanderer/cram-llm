"""Unit tests for MCPToolBridge config parsing and Qwen2.5 tool-call extraction."""

from __future__ import annotations

import json
from pathlib import Path

from cram_llm.mcp_bridge import load_webui_mcp_config, parse_qwen_tool_calls


def test_load_webui_mcp_config_parses_stringified_json(tmp_path: Path) -> None:
    cfg = tmp_path / "webui-config.json"
    cfg.write_text(
        json.dumps(
            {
                "mcpServers": json.dumps(
                    [
                        {"id": "llama-bridge", "enabled": True, "name": "LB", "url": "http://127.0.0.1:8085/sse?profile=local"},
                        {"id": "disabled-one", "enabled": False, "name": "Off", "url": "http://127.0.0.1:9999/mcp"},
                    ]
                )
            }
        ),
        encoding="utf-8",
    )
    entries = load_webui_mcp_config(cfg)
    assert len(entries) == 1
    assert entries[0].id == "llama-bridge"
    assert entries[0].url == "http://127.0.0.1:8085/sse?profile=local"


def test_parse_qwen_tool_calls() -> None:
    raw = (
        "Let me check your Second Brain.\n"
        '<tool_call>\n{"name": "recall_memory", "arguments": {"query": "CRAM"}}\n</tool_call>\n'
    )
    clean, calls = parse_qwen_tool_calls(raw)
    assert clean == "Let me check your Second Brain."
    assert len(calls) == 1
    assert calls[0]["function"]["name"] == "recall_memory"
    assert json.loads(calls[0]["function"]["arguments"]) == {"query": "CRAM"}

    plain, no_calls = parse_qwen_tool_calls("Just a plain answer with no tools.")
    assert plain == "Just a plain answer with no tools."
    assert no_calls == []

    bare_fn = '{"function_name": "retro_tree_prediction", "arguments": {"product": "O=C(O)C(=O)N"}}'
    clean2, calls2 = parse_qwen_tool_calls(bare_fn)
    assert clean2 == ""
    assert len(calls2) == 1
    assert calls2[0]["function"]["name"] == "retro_tree_prediction"
