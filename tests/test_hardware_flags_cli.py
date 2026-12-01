"""Tests for hardware detection, launch flags, CLI formatting, and attribution hygiene."""

from __future__ import annotations

import json
import re
from pathlib import Path
from unittest.mock import patch

from gguf_fit.cli import main, parse_ctx
from gguf_fit.flags import compile_launch_flags
from gguf_fit.hardware import PRESETS, _probe_amd_rocm, _probe_apple_silicon, _probe_nvidia, resolve_hardware
from gguf_fit.math_engine import ModelSpec, compute_fit

from .test_gguf_parser import build_synthetic_gguf


def test_presets_match_canonical_spec() -> None:
    expected = {
        "rtx-4090": (24.0, 1008.0, "cuda", False),
        "rtx-5090": (32.0, 1792.0, "cuda", False),
        "dual-3090": (48.0, 936.0, "cuda", False),
        "rtx-4060-ti-16g": (16.0, 288.0, "cuda", False),
        "rtx-3060-12g": (12.0, 360.0, "cuda", False),
        "m4-16g": (16.0, 120.0, "metal", True),
        "m4-24g": (24.0, 120.0, "metal", True),
        "m4-pro-48g": (48.0, 273.0, "metal", True),
        "m4-max-64g": (64.0, 410.0, "metal", True),
        "m4-max-128g": (128.0, 546.0, "metal", True),
        "strix-halo-128g": (128.0, 256.0, "rocm", True),
    }
    assert set(PRESETS.keys()) == set(expected.keys())
    for k, (vram, bw, be, uni) in expected.items():
        p = PRESETS[k]
        assert (p.vram_gib, p.bw_gbs, p.backend, p.unified) == (vram, bw, be, uni)


def test_mocked_hardware_probes() -> None:
    def fake_sysctl(cmd: list[str], timeout: float = 2.0) -> str:
        if cmd[-2:] == ["-n", "machdep.cpu.brand_string"]:
            return "Apple M4 Max"
        if cmd[-2:] == ["-n", "hw.memsize"]:
            return str(128 * 1024**3)
        if cmd[-2:] == ["-n", "iogpu.wired_limit_mb"]:
            return "112640"
        return ""

    with patch("platform.system", return_value="Darwin"), patch("platform.machine", return_value="arm64"), patch(
        "gguf_fit.hardware._run_cmd", side_effect=fake_sysctl
    ):
        mac = _probe_apple_silicon()
    assert mac is not None
    assert mac.backend == "metal"
    assert mac.bw_gbs == 546.0
    assert mac.wired_limit_gib == 110.0
    assert mac.usable_gib == 110.0

    with patch("gguf_fit.hardware._run_cmd", return_value="NVIDIA GeForce RTX 3090, 24576\nNVIDIA GeForce RTX 3090, 24576"), patch(
        "gguf_fit.hardware._host_ram_gib", return_value=64.0
    ):
        nv = _probe_nvidia()
    assert nv is not None
    assert nv.gpu_count == 2
    assert nv.vram_gib == 48.0
    assert nv.bw_gbs == 936.0

    with patch("gguf_fit.hardware._run_cmd", return_value="Name: gfx1151\nMarketing Name: AMD Radeon 8060S"), patch(
        "gguf_fit.hardware._host_ram_gib", return_value=128.0
    ):
        amd = _probe_amd_rocm()
    assert amd is not None
    assert amd.backend == "rocm"
    assert amd.unified is True
    assert amd.bw_gbs == 256.0
    assert amd.usable_gib == 96.0


def test_launch_flags_compiler() -> None:
    model = ModelSpec(
        name="Qwen2.5-Coder-7B",
        repo_id="unsloth/Qwen2.5-Coder-7B-Instruct-GGUF",
        num_layers=28,
        hidden_size=3584,
        num_heads=28,
        num_kv_heads=4,
        quant="Q4_K_M",
        total_bytes=4_683_073_952,
        source="hf_gguf_range",
    )
    hw = resolve_hardware(gpu="dual-3090")
    fit = compute_fit(model, hw, ctx=32768, kv="q8_0")
    flags = compile_launch_flags(model, fit, hw)
    assert "llama-server -hf unsloth/Qwen2.5-Coder-7B-Instruct-GGUF:Q4_K_M -ngl 99 -c 32768 -fa on -ctk q8_0 -ctv q8_0" == flags["llama_server"]
    assert "PARAMETER num_ctx 32768" in flags["ollama_modelfile"]
    assert "--tensor-parallel-size 2" in flags["vllm"]
    assert "--kv-cache-dtype fp8" in flags["vllm"]
    assert "mlx_lm.server" in flags["mlx_lm"]


def test_cli_local_gguf_json_and_markdown(tmp_path: Path, capsys) -> None:
    assert parse_ctx("32k") == 32768
    assert parse_ctx("128K") == 131072
    assert parse_ctx("8192") == 8192

    gguf = tmp_path / "TestModel-7B-Q4_K_M.gguf"
    gguf.write_bytes(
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

    assert main(["--version"]) == 0
    assert "gguf-fit 1.0.0" in capsys.readouterr().out

    assert main([str(gguf), "--gpu", "rtx-4090", "--ctx", "32k", "--kv", "q8_0", "--json"]) == 0
    parsed = json.loads(capsys.readouterr().out)
    assert parsed["fit"]["status"] == "FITS"
    assert parsed["fit"]["ctx"] == 32768

    assert main([str(gguf), "--gpu", "rtx-4090", "--ctx", "32k", "--markdown"]) == 0
    md = capsys.readouterr().out
    assert "### `gguf-fit`:" in md
    assert "llama-server" in md


def test_zero_affiliate_links_or_telemetry_in_package() -> None:
    src_root = Path(__file__).resolve().parent.parent / "src" / "gguf_fit"
    forbidden = re.compile(r"(/go/|rel=[\"']sponsored|tag=stackpilot|google-analytics|mixpanel|posthog)", re.IGNORECASE)
    for py_file in src_root.rglob("*.py"):
        text = py_file.read_text(encoding="utf-8")
        assert not forbidden.search(text), f"Forbidden commercial/telemetry pattern in {py_file}"
