"""Golden-equation unit tests for the canonical VRAM, KV-cache, and tok/s math engine."""

from __future__ import annotations

import math

import pytest

from gguf_fit.hardware import PRESETS
from gguf_fit.math_engine import (
    BPP,
    EFF,
    GIB,
    KV_BYTES,
    ModelSpec,
    compute_fit,
    compute_kv_gib,
    compute_usable_gib,
)


def test_gqa_dense_7b_fits_rtx4090_exact_equations() -> None:
    total_bytes = 4_683_073_952  # ~4.3615 GiB
    model = ModelSpec(
        name="Qwen2.5-Coder-7B",
        arch="qwen2",
        num_layers=28,
        hidden_size=3584,
        num_heads=28,
        num_kv_heads=4,
        context_length=131072,
        quant="Q4_K_M",
        total_bytes=total_bytes,
    )
    hw = PRESETS["rtx-4090"]
    fit = compute_fit(model, hw, ctx=32768, kv="q8_0")

    exp_weights = total_bytes / GIB
    # head_dim = 3584 / 28 = 128; kv_bytes = 28 * 32768 * 4 * (128 + 128) * 1.0625
    exp_kv = (28 * 32768 * 4 * 256 * 1.0625) / GIB
    exp_overhead = max(0.5, 0.4 + 0.03 * exp_weights + 0.06 * exp_kv)
    exp_total = exp_weights + exp_kv + exp_overhead
    exp_usable = 24.0 * 0.94
    exp_tok_s = (1008.0 * 0.75) / (exp_weights + exp_kv * 0.5)

    assert fit.status == "FITS"
    assert fit.ngl == 28
    assert abs(fit.weights_gib - exp_weights) < 1e-3
    assert abs(fit.kv_gib - exp_kv) < 1e-3
    assert abs(fit.overhead_gib - exp_overhead) < 1e-3
    assert abs(fit.total_gib - exp_total) < 1e-3
    assert abs(fit.usable_gib - exp_usable) < 1e-3
    assert abs(fit.tok_s - exp_tok_s) < 0.05


def test_mha_vs_gqa_and_kv_quant_ratios() -> None:
    kv_fp16 = compute_kv_gib(num_layers=32, hidden_size=4096, num_heads=32, num_kv_heads=32, ctx=32768, kv="fp16")
    kv_q8 = compute_kv_gib(num_layers=32, hidden_size=4096, num_heads=32, num_kv_heads=32, ctx=32768, kv="q8_0")
    kv_q4 = compute_kv_gib(num_layers=32, hidden_size=4096, num_heads=32, num_kv_heads=32, ctx=32768, kv="q4_0")
    assert abs(kv_fp16 - 16.0) < 1e-6  # 32 * 32768 * 32 * 256 * 2 / 1024^3 = 16.0 GiB exactly
    assert abs(kv_q8 / kv_fp16 - (KV_BYTES["q8_0"] / KV_BYTES["fp16"])) < 1e-6
    assert abs(kv_q4 / kv_fp16 - (KV_BYTES["q4_0"] / KV_BYTES["fp16"])) < 1e-6


def test_deepseek_mla_kv_cache() -> None:
    kv = compute_kv_gib(
        num_layers=61,
        hidden_size=7168,
        num_heads=128,
        num_kv_heads=128,
        ctx=65536,
        kv="fp16",
        kv_lora_rank=512,
        qk_rope_head_dim=64,
    )
    expected = (61 * 65536 * (512 + 64) * 2.0) / GIB
    assert abs(kv - expected) < 1e-6
    assert kv < 4.5  # Massive compression vs MHA!


def test_sliding_window_gemma2_gemma3_and_mistral() -> None:
    # Gemma 2: 42 layers, 1:1 alternating -> 21 full + 21 SWA
    g2 = compute_kv_gib(
        num_layers=42, hidden_size=3584, num_heads=16, num_kv_heads=8,
        key_length=256, value_length=256, ctx=32768, kv="fp16",
        sliding_window=4096, arch="gemma2",
    )
    exp_g2 = ((21 * 32768 + 21 * 4096) * 8 * 512 * 2.0) / GIB
    assert abs(g2 - exp_g2) < 1e-6

    # Gemma 3: 48 layers, 1 in 6 full -> 8 full + 40 SWA
    g3 = compute_kv_gib(
        num_layers=48, hidden_size=4608, num_heads=32, num_kv_heads=16,
        key_length=128, value_length=128, ctx=65536, kv="q8_0",
        sliding_window=1024, arch="gemma3",
    )
    exp_g3 = ((8 * 65536 + 40 * 1024) * 16 * 256 * 1.0625) / GIB
    assert abs(g3 - exp_g3) < 1e-6

    # Pure SWA (e.g. Mistral): 0 full + 32 SWA
    mis = compute_kv_gib(
        num_layers=32, hidden_size=4096, num_heads=32, num_kv_heads=8,
        ctx=32768, kv="fp16", sliding_window=4096, arch="mistral",
    )
    exp_mis = ((32 * 4096) * 8 * 256 * 2.0) / GIB
    assert abs(mis - exp_mis) < 1e-6


def test_moe_active_weights_and_tok_s() -> None:
    model = ModelSpec(
        name="Qwen3-30B-A3B",
        arch="qwen3moe",
        num_layers=48,
        hidden_size=2048,
        num_heads=32,
        num_kv_heads=4,
        key_length=128,
        value_length=128,
        expert_count=128,
        expert_used_count=8,
        quant="Q4_K_M",
        params_b=30.5,
    )
    hw = PRESETS["m4-pro-48g"]
    fit = compute_fit(model, hw, ctx=32768, kv="q8_0")
    exp_weights = (30.5 * 1e9 * BPP["Q4_K_M"] / 8.0) / GIB
    exp_active = exp_weights * (0.08 + 0.92 * (8 / 128))
    assert fit.is_moe is True
    assert fit.status == "FITS"
    assert abs(fit.active_gib - exp_active) < 1e-3
    assert fit.tok_s > 45.0  # Active ~2.4 GiB + KV -> very fast on M4 Pro!


def test_tight_partial_and_oom_boundaries_and_offload_tok_s() -> None:
    model = ModelSpec(
        name="Dense-32B",
        arch="qwen2",
        num_layers=64,
        hidden_size=5120,
        num_heads=40,
        num_kv_heads=8,
        quant="Q4_K_M",
        params_b=32.5,
    )
    # RTX 4090 (22.56 GiB usable):
    # At 16k ctx (2.125 GiB KV): 18.35 + 2.125 + 1.08 = 21.55 GiB -> TIGHT (between 90% and 100%)
    tight_fit = compute_fit(model, PRESETS["rtx-4090"], ctx=16384, kv="q8_0")
    assert tight_fit.status == "TIGHT"
    assert tight_fit.ngl == 64

    # At 32k ctx (4.25 GiB KV): 18.35 + 4.25 + 1.21 = 23.81 GiB -> PARTIAL spill on 24G RTX 4090!
    spill_4090 = compute_fit(model, PRESETS["rtx-4090"], ctx=32768, kv="q8_0")
    assert spill_4090.status == "PARTIAL"
    assert 50 <= spill_4090.ngl < 64

    # RTX 4060 Ti 16G (15.04 GiB usable) -> PARTIAL offload with exact ngl & CPU spill penalty
    partial_fit = compute_fit(model, PRESETS["rtx-4060-ti-16g"], ctx=32768, kv="q8_0")
    assert partial_fit.status == "PARTIAL"
    assert 1 <= partial_fit.ngl < 64
    assert partial_fit.spill_slowdown > 1.5
    offload = partial_fit.ngl / 64
    t_gpu = (partial_fit.active_gib * offload + partial_fit.kv_gib * 0.5) / (288.0 * EFF["cuda"])
    t_cpu = (partial_fit.active_gib * (1.0 - offload)) / (50.0 * EFF["cpu"])
    assert abs(partial_fit.tok_s - (1.0 / (t_gpu + t_cpu))) < 0.05

    # Huge 405B on 12G RTX 3060 at 128k fp16 KV -> OOM (ngl == 0)
    huge = ModelSpec(
        name="Llama-405B",
        num_layers=126,
        hidden_size=16384,
        num_heads=128,
        num_kv_heads=8,
        params_b=405.0,
        quant="Q4_K_M",
    )
    oom_fit = compute_fit(huge, PRESETS["rtx-3060-12g"], ctx=131072, kv="fp16")
    assert oom_fit.status == "OOM"
    assert oom_fit.ngl == 0


def test_usable_memory_policies_and_camelcase_dict_parity_interface() -> None:
    assert compute_usable_gib(24.0, "cuda", False) == pytest.approx(22.56)
    assert compute_usable_gib(48.0, "metal", True) == pytest.approx(36.0)
    assert compute_usable_gib(64.0, "metal", True) == pytest.approx(51.2)
    assert compute_usable_gib(128.0, "metal", True, wired_limit_gib=110.0) == pytest.approx(110.0)
    assert compute_usable_gib(128.0, "rocm", True) == pytest.approx(96.0)

    # Plain camelCase dicts matching JS computeFit inputs
    res = compute_fit(
        {
            "modelName": "CamelCase-7B",
            "architecture": "qwen2",
            "numLayers": 28,
            "hiddenSize": 3584,
            "numHeads": 28,
            "numKvHeads": 4,
            "totalBytes": 4_683_073_952,
            "quantization": "Q4_K_M",
        },
        {
            "label": "RTX 4090",
            "vramGiB": 24,
            "bwGBs": 1008,
            "backend": "cuda",
            "unified": False,
        },
        ctx=32768,
        kv="q8_0",
    )
    assert res.status == "FITS"
    assert res.ngl == 28
    assert res.weights_gib == pytest.approx(4_683_073_952 / GIB, abs=1e-3)
