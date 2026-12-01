"""Canonical VRAM, KV-cache, GPU offload, and decode tok/s math engine.

Shares exact constants and equations with the companion browser extension so
Python <-> JS golden-vector parity matches to <= 0.01 GiB and <= 0.1 tok/s.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Any, Mapping

GIB: int = 1024 ** 3

BPP: dict[str, float] = {
    "FP16": 16.0, "BF16": 16.0, "Q8_0": 8.5, "Q6_K": 6.56,
    "Q5_K_M": 5.69, "Q4_K_M": 4.85, "Q4_0": 4.5, "IQ4_XS": 4.25,
    "Q3_K_M": 3.91, "IQ3_XS": 3.3, "Q2_K": 3.1, "IQ2_XXS": 2.06,
}

EXTRA_BPP: dict[str, float] = {
    "F32": 32.0, "FP32": 32.0, "F16": 16.0, "Q8_K": 8.5, "Q6_K_L": 6.72,
    "Q5_K_L": 5.90, "Q5_K_S": 5.54, "Q5_0": 5.5, "Q4_K_XL": 5.05, "Q4_K_L": 5.00,
    "Q4_K_S": 4.58, "IQ4_NL": 4.50, "Q3_K_XL": 4.35, "Q3_K_L": 4.27, "Q3_K_S": 3.50,
    "IQ3_M": 3.66, "IQ3_S": 3.44, "IQ3_XXS": 3.06, "Q2_K_XL": 3.45, "Q2_K_L": 3.35,
    "IQ2_M": 2.70, "IQ2_S": 2.50, "IQ2_XS": 2.31, "IQ1_M": 1.75, "IQ1_S": 1.56,
}

KV_BYTES: dict[str, float] = {"fp16": 2.0, "q8_0": 1.0625, "q4_0": 0.5625}
EFF: dict[str, float] = {"cuda": 0.75, "metal": 0.78, "rocm": 0.68, "cpu": 0.55}


@dataclass(slots=True)
class ModelSpec:
    """Architectural specification extracted from a GGUF header or HF config."""

    name: str
    arch: str = "llama"
    num_layers: int = 32
    hidden_size: int = 4096
    num_heads: int = 32
    num_kv_heads: int = 8
    key_length: int = 0
    value_length: int = 0
    context_length: int = 32768
    sliding_window: int = 0
    swa_full_ratio: float | int | None = None
    kv_lora_rank: int = 0
    qk_rope_head_dim: int = 0
    expert_count: int = 0
    expert_used_count: int = 0
    quant: str = "Q4_K_M"
    total_bytes: int = 0
    params_b: float = 0.0
    source: str = "gguf"
    bytes_transferred: int = 0
    file_path: str = ""
    shard_count: int = 1
    repo_id: str = ""

    @property
    def attention_kind(self) -> str:
        if self.kv_lora_rank > 0:
            return "MLA"
        if self.sliding_window > 0:
            return "SWA"
        return "GQA" if self.num_kv_heads < self.num_heads else "MHA"

    @property
    def is_moe(self) -> bool:
        return self.expert_count > 0 and self.expert_used_count > 0

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["attention_kind"] = self.attention_kind
        data["is_moe"] = self.is_moe
        return data


@dataclass(slots=True)
class FitResult:
    """Computed memory footprint, offload plan, and decode throughput."""

    model_name: str
    quant: str
    ctx: int
    kv: str
    status: str
    weights_gib: float
    kv_gib: float
    overhead_gib: float
    total_gib: float
    usable_gib: float
    headroom_gib: float
    ngl: int
    num_layers: int
    offload_ratio: float
    active_gib: float
    tok_s: float
    full_gpu_tok_s: float
    spill_slowdown: float
    max_fit_ctx: int
    attention_kind: str
    is_moe: bool
    hardware_name: str
    backend: str
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def normalize_kv(kv: str) -> str:
    key = (kv or "q8_0").strip().lower()
    aliases = {"f16": "fp16", "bf16": "fp16", "fp16": "fp16", "q8": "q8_0", "q8_0": "q8_0", "fp8": "q8_0", "q4": "q4_0", "q4_0": "q4_0"}
    if key not in aliases:
        raise ValueError(f"Unsupported KV cache type: {kv!r} (expected fp16, q8_0, or q4_0)")
    return aliases[key]


def lookup_bpp(quant: str) -> float:
    tag = (quant or "Q4_K_M").strip().upper()
    if tag.startswith("UD-"):
        tag = tag[3:]
    if tag in BPP:
        return BPP[tag]
    if tag in EXTRA_BPP:
        return EXTRA_BPP[tag]
    for prefix, val in BPP.items():
        if prefix in tag:
            return val
    return BPP["Q4_K_M"]


def _pick(obj: Any, snake: str, camel: str, default: Any = 0) -> Any:
    if isinstance(obj, Mapping):
        if obj.get(snake) is not None:
            return obj[snake]
        if obj.get(camel) is not None:
            return obj[camel]
        return default
    val = getattr(obj, snake, None)
    if val is not None:
        return val
    val = getattr(obj, camel, None)
    return default if val is None else val


def _swa_layer_split(num_layers: int, arch: str, swa_full_ratio: float | int | None) -> tuple[int, int]:
    if swa_full_ratio is not None:
        ratio = float(swa_full_ratio)
        if ratio >= 2.0:
            full_layers = num_layers // int(round(ratio))
        elif 0.0 < ratio < 1.0:
            full_layers = int(math.floor(num_layers * ratio + 1e-9))
        else:
            full_layers = 0
    else:
        low = (arch or "").lower()
        full_layers = (num_layers // 2) if "gemma2" in low else ((num_layers // 6) if "gemma3" in low else 0)
    full_layers = max(0, min(num_layers, full_layers))
    return full_layers, num_layers - full_layers


def compute_kv_gib(
    *,
    num_layers: int,
    hidden_size: int,
    num_heads: int,
    num_kv_heads: int,
    ctx: int,
    kv: str = "q8_0",
    key_length: int = 0,
    value_length: int = 0,
    sliding_window: int = 0,
    swa_full_ratio: float | int | None = None,
    arch: str = "",
    kv_lora_rank: int = 0,
    qk_rope_head_dim: int = 0,
) -> float:
    """Compute exact KV cache footprint in binary GiB."""
    kv_b = KV_BYTES[normalize_kv(kv)]
    layers, tokens = max(1, int(num_layers)), max(1, int(ctx))

    if kv_lora_rank and kv_lora_rank > 0:
        return (layers * tokens * (kv_lora_rank + qk_rope_head_dim) * kv_b) / GIB

    k_dim = float(key_length) if key_length and key_length > 0 else (hidden_size / max(1, num_heads))
    v_dim = float(value_length) if value_length and value_length > 0 else k_dim
    kv_heads = max(1, int(num_kv_heads or num_heads or 1))

    if sliding_window and 0 < sliding_window < tokens:
        full_l, swa_l = _swa_layer_split(layers, arch, swa_full_ratio)
        eff_layer_tokens = full_l * tokens + swa_l * min(tokens, sliding_window)
    else:
        eff_layer_tokens = layers * tokens

    return (eff_layer_tokens * kv_heads * (k_dim + v_dim) * kv_b) / GIB


def compute_usable_gib(
    vram_gib: float,
    backend: str,
    unified: bool = False,
    wired_limit_gib: float | None = None,
) -> float:
    """Compute usable GPU / unified-memory budget in GiB."""
    if wired_limit_gib is not None and wired_limit_gib > 0:
        return float(wired_limit_gib)
    be = (backend or "cuda").lower()
    if unified and be == "metal":
        return vram_gib * (0.80 if vram_gib >= 64 else 0.75)
    if (unified and be == "rocm") or be == "cpu":
        return vram_gib * 0.75
    return vram_gib * 0.94


def compute_max_fit_ctx(
    model: ModelSpec | Mapping[str, Any],
    usable_gib: float,
    weights_gib: float,
    kv: str = "q8_0",
    max_probe_ctx: int = 262144,
) -> int:
    """Binary-search maximum context length fitting within usable_gib."""
    if weights_gib + max(0.5, 0.4 + 0.03 * weights_gib) > usable_gib:
        return 0
    num_layers = max(1, int(_pick(model, "num_layers", "numLayers", 32)))
    hidden_size = int(_pick(model, "hidden_size", "hiddenSize", 4096))
    num_heads = max(1, int(_pick(model, "num_heads", "numHeads", 32)))
    num_kv_heads = int(_pick(model, "num_kv_heads", "numKvHeads", num_heads))
    key_length = int(_pick(model, "key_length", "keyLength", 0))
    value_length = int(_pick(model, "value_length", "valueLength", 0))
    sliding_window = int(_pick(model, "sliding_window", "slidingWindow", 0))
    swa_full_ratio = _pick(model, "swa_full_ratio", "swaFullRatio", None)
    kv_lora_rank = int(_pick(model, "kv_lora_rank", "kvLoraRank", 0))
    qk_rope_head_dim = int(_pick(model, "qk_rope_head_dim", "qkRopeHeadDim", 0))
    arch = str(_pick(model, "arch", "architecture", ""))
    native_ctx = int(_pick(model, "context_length", "contextLength", 0))
    lo, hi = 0, (min(max_probe_ctx, native_ctx) if native_ctx > 0 else max_probe_ctx)

    for _ in range(20):
        mid = (lo + hi + 1) // 2
        if mid <= 0:
            break
        kv_g = compute_kv_gib(
            num_layers=num_layers, hidden_size=hidden_size, num_heads=num_heads, num_kv_heads=num_kv_heads,
            ctx=mid, kv=kv, key_length=key_length, value_length=value_length, sliding_window=sliding_window,
            swa_full_ratio=swa_full_ratio, arch=arch, kv_lora_rank=kv_lora_rank, qk_rope_head_dim=qk_rope_head_dim,
        )
        if weights_gib + kv_g + max(0.5, 0.4 + 0.03 * weights_gib + 0.06 * kv_g) <= usable_gib:
            lo = mid
        else:
            hi = mid - 1
    return (lo // 512) * 512 if lo >= 1024 else lo


def compute_fit(
    model: ModelSpec | Mapping[str, Any],
    hardware: Any,
    ctx: int = 32768,
    kv: str = "q8_0",
    *,
    quant: str | None = None,
    total_bytes: int | None = None,
    cpu_bw_gbs: float = 50.0,
) -> FitResult:
    """Compute exact memory fit, partial GPU offload layers, and decode tok/s."""
    kv_norm = normalize_kv(kv)
    num_layers = max(1, int(_pick(model, "num_layers", "numLayers", 32)))
    hidden_size = int(_pick(model, "hidden_size", "hiddenSize", 4096))
    num_heads = max(1, int(_pick(model, "num_heads", "numHeads", 32)))
    num_kv_heads = int(_pick(model, "num_kv_heads", "numKvHeads", num_heads))
    key_length = int(_pick(model, "key_length", "keyLength", 0))
    value_length = int(_pick(model, "value_length", "valueLength", 0))
    sliding_window = int(_pick(model, "sliding_window", "slidingWindow", 0))
    swa_full_ratio = _pick(model, "swa_full_ratio", "swaFullRatio", None)
    kv_lora_rank = int(_pick(model, "kv_lora_rank", "kvLoraRank", 0))
    qk_rope_head_dim = int(_pick(model, "qk_rope_head_dim", "qkRopeHeadDim", 0))
    expert_count = int(_pick(model, "expert_count", "expertCount", 0))
    expert_used_count = int(_pick(model, "expert_used_count", "expertUsedCount", 0))
    arch = str(_pick(model, "arch", "architecture", "llama"))
    model_name = str(_pick(model, "name", "modelName", "unknown-model"))
    native_ctx = int(_pick(model, "context_length", "contextLength", 0))

    q_label = quant or str(_pick(model, "quant", "quantization", "Q4_K_M"))
    raw_bytes = total_bytes if total_bytes is not None else int(_pick(model, "total_bytes", "totalBytes", 0))
    params_b = float(_pick(model, "params_b", "paramsB", 0.0))
    weights_gib = (raw_bytes / GIB) if raw_bytes > 0 else ((params_b * 1e9 * lookup_bpp(q_label) / 8.0) / GIB)

    kv_gib = compute_kv_gib(
        num_layers=num_layers, hidden_size=hidden_size, num_heads=num_heads, num_kv_heads=num_kv_heads,
        ctx=ctx, kv=kv_norm, key_length=key_length, value_length=value_length, sliding_window=sliding_window,
        swa_full_ratio=swa_full_ratio, arch=arch, kv_lora_rank=kv_lora_rank, qk_rope_head_dim=qk_rope_head_dim,
    )
    overhead_gib = max(0.5, 0.4 + 0.03 * weights_gib + 0.06 * kv_gib)
    total_gib = weights_gib + kv_gib + overhead_gib

    vram_gib = float(_pick(hardware, "vram_gib", "vramGiB", 24.0))
    bw_gbs = float(_pick(hardware, "bw_gbs", "bwGBs", 500.0))
    backend = str(_pick(hardware, "backend", "backend", "cuda")).lower()
    unified = bool(_pick(hardware, "unified", "unified", False))
    wired_limit = _pick(hardware, "wired_limit_gib", "wiredLimitGiB", None)
    system_ram_gib = _pick(hardware, "system_ram_gib", "systemRamGiB", None)
    hw_name = str(_pick(hardware, "name", "label", f"{vram_gib:.0f}G {backend}"))

    usable_gib = compute_usable_gib(vram_gib, backend, unified, wired_limit)
    headroom_gib = usable_gib - total_gib
    is_moe = expert_count > 0 and expert_used_count > 0
    active_gib = weights_gib * (0.08 + 0.92 * (expert_used_count / expert_count)) if is_moe else weights_gib

    eff = EFF.get(backend, 0.75)
    full_gpu_tok_s = (bw_gbs * eff) / max(0.1, active_gib + kv_gib * 0.5)
    warnings: list[str] = []

    if total_gib <= usable_gib * 0.90:
        status, ngl, offload_ratio, tok_s = "FITS", num_layers, 1.0, full_gpu_tok_s
    elif total_gib <= usable_gib:
        status, ngl, offload_ratio, tok_s = "TIGHT", num_layers, 1.0, full_gpu_tok_s
        warnings.append(f"Tight VRAM margin ({headroom_gib:.2f} GiB headroom); consider --kv q8_0/q4_0 or lower --ctx.")
    else:
        layer_gib = weights_gib / max(1, num_layers)
        ngl = max(0, min(num_layers, math.floor((usable_gib - kv_gib - overhead_gib) / layer_gib))) if layer_gib > 0 else 0
        offload_ratio = ngl / max(1, num_layers)
        t_gpu = (active_gib * offload_ratio + kv_gib * 0.5) / max(0.1, bw_gbs * eff)
        t_cpu = (active_gib * (1.0 - offload_ratio)) / max(0.1, cpu_bw_gbs * EFF["cpu"])
        tok_s = 1.0 / max(1e-6, t_gpu + t_cpu)
        ram_ok = system_ram_gib is None or float(system_ram_gib) * 0.85 >= max(0.0, total_gib - usable_gib)
        if ngl >= 1 and ram_ok:
            status = "PARTIAL"
            warnings.append(
                f"Partial GPU offload ({ngl}/{num_layers} layers on GPU): ~{full_gpu_tok_s / max(0.01, tok_s):.1f}x slower due to CPU spill."
            )
        else:
            status = "OOM"
            warnings.append(f"Exceeds usable VRAM by {abs(headroom_gib):.2f} GiB; pick a smaller quant or lower --ctx.")

    if native_ctx > 0 and ctx > native_ctx:
        warnings.append(f"Requested --ctx {ctx:,} exceeds model native context ({native_ctx:,}).")

    attn = "MLA" if kv_lora_rank > 0 else ("SWA" if sliding_window > 0 else ("GQA" if num_kv_heads < num_heads else "MHA"))
    slowdown = (full_gpu_tok_s / max(0.01, tok_s)) if total_gib > usable_gib else 1.0

    return FitResult(
        model_name=model_name, quant=q_label, ctx=ctx, kv=kv_norm, status=status,
        weights_gib=round(weights_gib, 4), kv_gib=round(kv_gib, 4), overhead_gib=round(overhead_gib, 4),
        total_gib=round(total_gib, 4), usable_gib=round(usable_gib, 4), headroom_gib=round(headroom_gib, 4),
        ngl=ngl, num_layers=num_layers, offload_ratio=round(offload_ratio, 4), active_gib=round(active_gib, 4),
        tok_s=round(tok_s, 2), full_gpu_tok_s=round(full_gpu_tok_s, 2), spill_slowdown=round(slowdown, 2),
        max_fit_ctx=compute_max_fit_ctx(model, usable_gib, weights_gib, kv_norm),
        attention_kind=attn, is_moe=is_moe, hardware_name=hw_name, backend=backend, warnings=warnings,
    )
