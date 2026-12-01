"""Tests for localhost-only `gguf-fit doctor` runtime auditor."""

from __future__ import annotations

import os
from unittest.mock import patch

import pytest

from gguf_fit.doctor import (
    _assert_localhost,
    _resolve_ollama_base,
    audit_llama_server,
    audit_ollama,
    audit_vllm,
    run_doctor,
)
from gguf_fit.formatters import format_doctor_markdown, format_doctor_terminal


def test_localhost_guard_blocks_external_hosts() -> None:
    _assert_localhost("http://127.0.0.1:11434/api/ps")
    _assert_localhost("http://localhost:8080/props")
    with pytest.raises(ValueError, match="localhost"):
        _assert_localhost("http://example.com:11434/api/ps")
    with pytest.raises(ValueError, match="localhost"):
        _assert_localhost("http://192.168.1.50:11434/api/ps")

    with patch.dict(os.environ, {"OLLAMA_HOST": "http://evil.example:11434"}):
        assert _resolve_ollama_base(11434) == "http://127.0.0.1:11434"
    with patch.dict(os.environ, {"OLLAMA_HOST": "http://127.0.0.1:11435"}):
        assert _resolve_ollama_base(11434) == "http://127.0.0.1:11435"


def test_audit_ollama_detects_truncation_cpu_spill_and_fp16_kv() -> None:
    def fake_local_json(url: str, *, payload=None, timeout=1.5):
        if url.endswith("/api/ps"):
            return {
                "models": [
                    {
                        "name": "qwen2.5-coder:32b",
                        "size": 20_000_000_000,
                        "size_vram": 14_000_000_000,
                        "context_length": 4096,
                    }
                ]
            }
        if url.endswith("/api/tags"):
            return {"models": [{"name": "qwen2.5-coder:32b"}]}
        if url.endswith("/api/show"):
            return {"model_info": {"qwen2.context_length": 131072}, "parameters": ""}
        return None

    with patch("gguf_fit.doctor._local_json", side_effect=fake_local_json), patch.dict(
        os.environ, {"OLLAMA_KV_CACHE_TYPE": "", "OLLAMA_FLASH_ATTENTION": ""}, clear=False
    ):
        status, findings = audit_ollama()

    assert status.running is True
    assert len(status.loaded_models) == 1
    codes = {f.code for f in findings}
    assert "OLLAMA_CPU_SPILL" in codes
    assert "OLLAMA_CTX_TRUNCATION" in codes
    assert "OLLAMA_FP16_KV" in codes

    trunc = next(f for f in findings if f.code == "OLLAMA_CTX_TRUNCATION")
    assert "FROM qwen2.5-coder:32b" in trunc.modelfile
    assert "PARAMETER num_ctx 32768" in trunc.modelfile


def test_audit_llama_server_and_vllm() -> None:
    def fake_llama(url: str, *, payload=None, timeout=1.5):
        if url.endswith("/props"):
            return {
                "model_path": "/models/Qwen2.5-Coder-7B-Q4_K_M.gguf",
                "total_slots": 4,
                "default_generation_settings": {"n_ctx": 8192},
            }
        if url.endswith("/slots"):
            return [{"id": 0, "n_ctx": 2048}]
        return None

    with patch("gguf_fit.doctor._local_json", side_effect=fake_llama):
        rt, findings = audit_llama_server()
    assert rt.running is True
    assert findings and findings[0].code == "LLAMA_SERVER_LOW_CTX"
    assert "-ctk q8_0 -ctv q8_0" in findings[0].fix_commands[0]

    def fake_vllm(url: str, *, payload=None, timeout=1.5):
        if url.endswith("/v1/models"):
            return {"data": [{"id": "Qwen/Qwen2.5-Coder-32B-Instruct", "max_model_len": 131072}]}
        return None

    with patch("gguf_fit.doctor._local_json", side_effect=fake_vllm):
        vrt, vfindings = audit_vllm()
    assert vrt.running is True
    assert vfindings and vfindings[0].code == "VLLM_LARGE_KV_RESERVATION"


def test_run_doctor_graceful_when_no_servers_running() -> None:
    with patch("gguf_fit.doctor._local_json", return_value=None):
        report = run_doctor()
    assert all(not r.running for r in report.runtimes)
    assert report.findings == []
    term = format_doctor_terminal(report, no_color=True)
    md = format_doctor_markdown(report)
    assert "No active runtime issues detected." in term
    assert "### `gguf-fit doctor`" in md
