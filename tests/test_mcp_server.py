"""Tests for the pure-stdlib stdio JSON-RPC 2.0 MCP server and schema token budget."""

from __future__ import annotations

import io
import json
from pathlib import Path
from unittest.mock import patch

from gguf_fit.mcp_server import TOOLS, handle_rpc_request, serve_stdio

from .test_gguf_parser import build_synthetic_gguf


def test_mcp_tool_count_and_strict_schema_token_budget() -> None:
    assert len(TOOLS) == 3
    names = [t["name"] for t in TOOLS]
    assert names == ["inspect_model_fit", "detect_local_hardware", "audit_local_llm_runtime"]

    serialized = json.dumps(TOOLS, separators=(",", ":"))
    est_tokens = len(serialized) / 4.0
    conservative_tokens = len(serialized) / 3.2
    assert est_tokens < 450, f"Tool schema too bloated: ~{est_tokens:.0f} tokens"
    assert conservative_tokens < 600, f"Conservative token estimate >= 600: {conservative_tokens:.0f}"

    # Zero marketing or affiliate copy in schemas
    low = serialized.lower()
    for banned in ("nodebudget", "http://", "https://", "/go/", "affiliate", "buy", "sponsor"):
        assert banned not in low


def test_mcp_stdio_jsonl_roundtrip(tmp_path: Path) -> None:
    gguf_file = tmp_path / "Mini-7B-Q4_K_M.gguf"
    gguf_file.write_bytes(
        build_synthetic_gguf(
            [
                ("general.architecture", 8, "qwen2"),
                ("qwen2.block_count", 4, 28),
                ("qwen2.embedding_length", 4, 3584),
                ("qwen2.attention.head_count", 4, 28),
                ("qwen2.attention.head_count_kv", 4, 4),
                ("qwen2.context_length", 4, 131072),
            ],
            padding=4096,
        )
    )

    requests = [
        {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-03-26"}},
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
        {"jsonrpc": "2.0", "id": 2, "method": "ping"},
        {"jsonrpc": "2.0", "id": 3, "method": "tools/list"},
        {"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {"name": "detect_local_hardware", "arguments": {}}},
        {
            "jsonrpc": "2.0",
            "id": 5,
            "method": "tools/call",
            "params": {
                "name": "inspect_model_fit",
                "arguments": {"target": str(gguf_file), "gpu": "rtx-4090", "ctx": 32768, "kv": "q8_0"},
            },
        },
        {
            "jsonrpc": "2.0",
            "id": 6,
            "method": "tools/call",
            "params": {"name": "audit_local_llm_runtime", "arguments": {}},
        },
    ]

    in_buf = io.BytesIO(("\n".join(json.dumps(r) for r in requests) + "\n").encode("utf-8"))
    out_buf = io.BytesIO()
    with patch("gguf_fit.doctor._local_json", return_value=None):
        rc = serve_stdio(in_buf, out_buf)
    assert rc == 0

    responses = [json.loads(line) for line in out_buf.getvalue().decode("utf-8").splitlines() if line.strip()]
    assert len(responses) == 6  # Notification produces no response
    assert responses[0]["result"]["serverInfo"] == {"name": "gguf-fit", "version": "1.0.0"}
    assert responses[1]["result"] == {}
    assert len(responses[2]["result"]["tools"]) == 3

    hw_payload = json.loads(responses[3]["result"]["content"][0]["text"])
    assert "hardware" in hw_payload
    assert "nodebudget" not in responses[3]["result"]["content"][0]["text"].lower()

    fit_payload = json.loads(responses[4]["result"]["content"][0]["text"])
    assert fit_payload["fit"]["status"] == "FITS"
    assert "llama_server" in fit_payload["launch_flags"]
    assert "nodebudget" not in responses[4]["result"]["content"][0]["text"].lower()

    doc_payload = json.loads(responses[5]["result"]["content"][0]["text"])
    assert doc_payload["summary"]["running_runtimes"] == 0


def test_mcp_content_length_framing_and_errors() -> None:
    body = json.dumps({"jsonrpc": "2.0", "id": 10, "method": "tools/list"}).encode("utf-8")
    framed = f"Content-Length: {len(body)}\r\n\r\n".encode("ascii") + body
    out_buf = io.BytesIO()
    assert serve_stdio(io.BytesIO(framed), out_buf) == 0
    raw_out = out_buf.getvalue().decode("utf-8")
    assert raw_out.startswith("Content-Length: ")
    payload = json.loads(raw_out.split("\r\n\r\n", 1)[1])
    assert len(payload["result"]["tools"]) == 3

    err = handle_rpc_request({"jsonrpc": "2.0", "id": 11, "method": "nonexistent/method"})
    assert err is not None and err["error"]["code"] == -32601

    bad_tool = handle_rpc_request(
        {"jsonrpc": "2.0", "id": 12, "method": "tools/call", "params": {"name": "missing_tool", "arguments": {}}}
    )
    assert bad_tool is not None and bad_tool["error"]["code"] == -32602
