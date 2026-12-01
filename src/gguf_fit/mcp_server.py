"""Pure-stdlib stdio JSON-RPC 2.0 MCP server for `gguf-fit`.

Exposes exactly 3 razor-lean tools (< 600 total schema tokens) with zero
marketing copy in tool schemas or responses.
"""

from __future__ import annotations

import json
import sys
from typing import Any, BinaryIO

from .doctor import run_doctor
from .flags import compile_launch_flags
from .gguf_parser import GGUFError, inspect_target
from .hardware import PRESETS, detect_hardware, resolve_hardware
from .math_engine import compute_fit

SERVER_NAME = "gguf-fit"
SERVER_VERSION = "1.0.0"
DEFAULT_PROTOCOL = "2025-03-26"
SUPPORTED_PROTOCOLS = ("2025-11-25", "2025-06-18", "2025-03-26", "2024-11-05")

TOOLS: list[dict[str, Any]] = [
    {
        "name": "inspect_model_fit",
        "description": "Inspect HF repo or local GGUF header and compute VRAM fit, KV cache, GPU layers, tok/s, and launch flags.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "target": {"type": "string", "description": "HF owner/repo, GGUF URL, or local .gguf path"},
                "ctx": {"type": "integer", "default": 32768, "description": "Context length"},
                "kv": {"type": "string", "enum": ["fp16", "q8_0", "q4_0"], "default": "q8_0"},
                "quant": {"type": "string", "description": "Quant override e.g. Q4_K_M"},
                "gpu": {"type": "string", "description": "Preset ID e.g. rtx-4090, m4-pro-48g, strix-halo-128g"},
                "vram_gib": {"type": "number", "description": "Custom VRAM/RAM GiB"},
                "bw_gbs": {"type": "number", "description": "Custom memory bandwidth GB/s"},
                "all_quants": {"type": "boolean", "default": False},
            },
            "required": ["target"],
        },
    },
    {
        "name": "detect_local_hardware",
        "description": "Detect local GPU or unified RAM, usable VRAM budget, and memory bandwidth.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "list_presets": {"type": "boolean", "default": False},
            },
        },
    },
    {
        "name": "audit_local_llm_runtime",
        "description": "Audit localhost Ollama, llama-server, and vLLM for num_ctx truncation, CPU spill, and FP16 KV bloat.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "ollama_port": {"type": "integer", "default": 11434},
                "llama_port": {"type": "integer", "default": 8080},
                "vllm_port": {"type": "integer", "default": 8000},
            },
        },
    },
]


def _handle_tool_call(name: str, args: dict[str, Any]) -> dict[str, Any]:
    if name == "detect_local_hardware":
        hw = detect_hardware()
        payload: dict[str, Any] = {"hardware": hw.to_dict()}
        if args.get("list_presets"):
            payload["presets"] = [p.to_dict() for p in PRESETS.values()]
        return payload

    if name == "audit_local_llm_runtime":
        report = run_doctor(
            ollama_port=int(args.get("ollama_port") or 11434),
            llama_port=int(args.get("llama_port") or 8080),
            vllm_port=int(args.get("vllm_port") or 8000),
        )
        return report.to_dict()

    if name == "inspect_model_fit":
        target = str(args.get("target") or "").strip()
        if not target:
            raise ValueError("Missing required parameter: target")
        ctx = int(args.get("ctx") or 32768)
        kv = str(args.get("kv") or "q8_0")
        quant = args.get("quant")
        hw = resolve_hardware(
            gpu=args.get("gpu"),
            vram_gib=args.get("vram_gib"),
            bw_gbs=args.get("bw_gbs"),
        )
        insp = inspect_target(target, quant=quant)
        fit = compute_fit(insp.model, hw, ctx=ctx, kv=kv)
        flags = compile_launch_flags(insp.model, fit, hw)
        out: dict[str, Any] = {
            "model": insp.model.to_dict(),
            "hardware": hw.to_dict(),
            "fit": fit.to_dict(),
            "launch_flags": flags,
            "bytes_transferred": insp.bytes_transferred,
        }
        if args.get("all_quants") and insp.variants:
            out["all_quants"] = [
                {
                    "quant": v.quant,
                    "filename": v.filename,
                    "shards": v.shard_count,
                    **compute_fit(
                        insp.model, hw, ctx=ctx, kv=kv, quant=v.quant, total_bytes=v.total_bytes
                    ).to_dict(),
                }
                for v in insp.variants
            ]
        return out

    raise KeyError(f"Unknown tool: {name}")


def handle_rpc_request(msg: dict[str, Any]) -> dict[str, Any] | None:
    """Process one JSON-RPC 2.0 request and return a response dict (or None for notifications)."""
    req_id = msg.get("id")
    method = msg.get("method")
    params = msg.get("params") or {}

    if not isinstance(method, str):
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "error": {"code": -32600, "message": "Invalid Request"},
        }

    if method.startswith("notifications/"):
        return None

    if method == "initialize":
        client_ver = str(params.get("protocolVersion") or DEFAULT_PROTOCOL)
        proto = client_ver if client_ver in SUPPORTED_PROTOCOLS else DEFAULT_PROTOCOL
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "protocolVersion": proto,
                "capabilities": {"tools": {}},
                "serverInfo": {"name": SERVER_NAME, "version": SERVER_VERSION},
            },
        }

    if method == "ping":
        return {"jsonrpc": "2.0", "id": req_id, "result": {}}

    if method == "tools/list":
        return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": TOOLS}}

    if method == "tools/call":
        tname = params.get("name")
        targs = params.get("arguments") or {}
        if not isinstance(tname, str) or not isinstance(targs, dict):
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32602, "message": "Invalid tools/call parameters"},
            }
        try:
            data = _handle_tool_call(tname, targs)
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "content": [{"type": "text", "text": json.dumps(data, separators=(",", ":"))}],
                    "isError": False,
                },
            }
        except KeyError as exc:
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32602, "message": str(exc)},
            }
        except (ValueError, GGUFError, OSError) as exc:
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "content": [{"type": "text", "text": json.dumps({"error": str(exc)})}],
                    "isError": True,
                },
            }

    return {
        "jsonrpc": "2.0",
        "id": req_id,
        "error": {"code": -32601, "message": f"Method not found: {method}"},
    }


def _read_message(stream: BinaryIO) -> tuple[dict[str, Any] | None, str]:
    """Read either newline-delimited JSON or Content-Length framed JSON-RPC."""
    while True:
        line = stream.readline()
        if not line:
            return None, "jsonl"
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.startswith(b"{"):
            return json.loads(stripped.decode("utf-8")), "jsonl"
        if stripped.lower().startswith(b"content-length:"):
            length = int(stripped.split(b":", 1)[1].strip())
            while True:
                hdr = stream.readline()
                if not hdr or hdr in (b"\r\n", b"\n"):
                    break
            body = stream.read(length)
            if not body:
                return None, "lsp"
            return json.loads(body.decode("utf-8")), "lsp"
        raise ValueError("Unexpected input frame on stdio")


def _write_message(stream: BinaryIO, payload: dict[str, Any], framing: str) -> None:
    encoded = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    if framing == "lsp":
        header = f"Content-Length: {len(encoded)}\r\n\r\n".encode("ascii")
        stream.write(header + encoded)
    else:
        stream.write(encoded + b"\n")
    stream.flush()


def serve_stdio(
    in_stream: BinaryIO | None = None,
    out_stream: BinaryIO | None = None,
) -> int:
    """Run the MCP JSON-RPC 2.0 server loop over stdio."""
    inp = in_stream or sys.stdin.buffer
    out = out_stream or sys.stdout.buffer
    while True:
        try:
            msg, framing = _read_message(inp)
        except (ValueError, json.JSONDecodeError) as exc:
            _write_message(
                out,
                {
                    "jsonrpc": "2.0",
                    "id": None,
                    "error": {"code": -32700, "message": f"Parse error: {exc}"},
                },
                "jsonl",
            )
            continue
        if msg is None:
            return 0
        resp = handle_rpc_request(msg)
        if resp is not None:
            _write_message(out, resp, framing)


def main() -> int:
    return serve_stdio()
