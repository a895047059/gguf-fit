"""Tests for hardware detection, launch flags, CLI formatting, and attribution hygiene."""

from __future__ import annotations

import json
import re
import urllib.parse
from pathlib import Path
from unittest.mock import patch

from gguf_fit import __version__
from gguf_fit.cli import main, parse_ctx
from gguf_fit.flags import compile_launch_flags
from gguf_fit.formatters import _a_layer_deep_link
from gguf_fit.gguf_parser import InspectionResult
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
    assert f"gguf-fit {__version__}" in capsys.readouterr().out

    assert main([str(gguf), "--gpu", "rtx-4090", "--ctx", "32k", "--kv", "q8_0", "--json"]) == 0
    parsed = json.loads(capsys.readouterr().out)
    assert parsed["fit"]["status"] == "FITS"
    assert parsed["fit"]["ctx"] == 32768

    assert main([str(gguf), "--gpu", "rtx-4090", "--ctx", "32k", "--markdown"]) == 0
    md = capsys.readouterr().out
    assert "### `gguf-fit`:" in md
    assert "llama-server" in md


def test_cli_a_layer_deep_link_prefill_and_utm() -> None:
    valid_models = {"qwen_7b", "qwen_14b", "qwen_32b", "qwen_30b_moe", "llama_70b", "moe_122b", "moe_235b"}
    valid_quants = {"q4_k_m", "q6_k", "q8_0", "fp16"}
    valid_kvs = {"f16", "q8_0", "q4_0"}

    cases = [
        (
            ModelSpec(name="Qwen2.5-7B-Instruct", repo_id="bartowski/Qwen2.5-7B-Instruct-GGUF", params_b=7.0, quant="Q4_K_M"),
            32768,
            "q8_0",
            {"model": "qwen_7b", "q": "q4_k_m", "ctx": "32", "kv": "q8_0"},
        ),
        (
            ModelSpec(
                name="Qwen3-30B-A3B",
                repo_id="unsloth/Qwen3-30B-A3B-GGUF",
                params_b=30.0,
                expert_count=128,
                expert_used_count=8,
                quant="Q8_0",
            ),
            131072,
            "fp16",
            {"model": "qwen_30b_moe", "q": "q8_0", "ctx": "128", "kv": "f16"},
        ),
        (
            ModelSpec(name="Llama-3.3-70B-Instruct", repo_id="bartowski/Llama-3.3-70B-Instruct-GGUF", params_b=70.0, quant="BF16"),
            8192,
            "q4_0",
            {"model": "llama_70b", "q": "fp16", "ctx": "8", "kv": "q4_0"},
        ),
        (
            ModelSpec(
                name="Qwen3-235B-A22B",
                repo_id="unsloth/Qwen3-235B-A22B-GGUF",
                params_b=235.0,
                expert_count=128,
                expert_used_count=8,
                quant="Q5_K_M",
            ),
            262144,
            "fp16",
            {"model": "moe_235b", "q": "q4_k_m", "ctx": "128", "kv": "f16"},
        ),
        (
            ModelSpec(name="Qwen2.5-Coder-32B", repo_id="Qwen/Qwen2.5-Coder-32B-Instruct-GGUF", params_b=32.0, quant="Q6_K"),
            65536,
            "q8_0",
            {"model": "qwen_32b", "q": "q6_k", "ctx": "64", "kv": "q8_0"},
        ),
    ]

    hw = resolve_hardware(gpu="rtx-3060-12g")
    for spec, ctx, kv, expected in cases:
        fit = compute_fit(spec, hw, ctx=ctx, kv=kv)
        url = _a_layer_deep_link(InspectionResult(model=spec), fit)
        parsed = urllib.parse.urlparse(url)
        qs = urllib.parse.parse_qs(parsed.query)
        assert parsed.netloc == "nodebudget.dev"
        assert parsed.path == "/tools/local-llm-vram-mini-pc-checker/"
        assert "from" not in qs
        assert qs["utm_source"] == ["gguf-fit"]
        assert qs["utm_medium"] == ["cli"]
        for k, v in expected.items():
            assert qs[k] == [v], f"Mismatch for {spec.repo_id} {k}: got {qs.get(k)}, expected [{v}]"
        assert qs["model"][0] in valid_models
        assert qs["q"][0] in valid_quants
        assert qs["kv"][0] in valid_kvs
        assert qs["ctx"][0].isdigit()
        assert 4 <= int(qs["ctx"][0]) <= 128


def test_cli_oom_emits_prefill_deep_link(tmp_path: Path, capsys) -> None:
    gguf = tmp_path / "Llama-3.3-70B-Q4_K_M.gguf"
    gguf.write_bytes(
        build_synthetic_gguf(
            [
                ("general.architecture", 8, "llama"),
                ("general.size_label", 8, "70B"),
                ("llama.block_count", 4, 80),
                ("llama.embedding_length", 4, 8192),
                ("llama.attention.head_count", 4, 64),
                ("llama.attention.head_count_kv", 4, 8),
                ("llama.context_length", 4, 131072),
            ],
            padding=4096,
        )
    )
    assert main([str(gguf), "--gpu", "rtx-3060-12g", "--ctx", "32k", "--kv", "fp16", "--no-color"]) == 0
    out = capsys.readouterr().out
    assert "utm_source=gguf-fit" in out
    assert "utm_medium=cli" in out
    assert "ctx=32" in out
    assert "kv=f16" in out
    assert "q=q4_k_m" in out
    assert "from=gguf-fit" not in out


def test_zero_affiliate_links_or_telemetry_in_package() -> None:
    src_root = Path(__file__).resolve().parent.parent / "src" / "gguf_fit"
    forbidden = re.compile(r"(/go/|rel=[\"']sponsored|tag=stackpilot|google-analytics|mixpanel|posthog)", re.IGNORECASE)
    for py_file in src_root.rglob("*.py"):
        text = py_file.read_text(encoding="utf-8")
        assert not forbidden.search(text), f"Forbidden commercial/telemetry pattern in {py_file}"
