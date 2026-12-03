"""ANSI terminal, JSON, and paste-ready Markdown formatters for `gguf-fit`."""

from __future__ import annotations

import json
import os
import re
import sys
import urllib.parse
from typing import Any

from .doctor import DoctorReport
from .gguf_parser import InspectionResult, infer_params_b_from_name
from .hardware import HardwareSpec
from .math_engine import GIB, FitResult, lookup_bpp

NODEBUDGET_CHECKER_URL = "https://nodebudget.dev/tools/local-llm-vram-mini-pc-checker/"
NODEBUDGET_STRIX_URL = "https://nodebudget.dev/specs/strix-halo-128gb-vs-mac-mini-m4-pro/"


def _use_color(no_color: bool = False) -> bool:
    if no_color or os.environ.get("NO_COLOR") is not None:
        return False
    return sys.stdout.isatty()


def _c(text: str, code: str, color: bool) -> str:
    return f"\033[{code}m{text}\033[0m" if color else text


def _status_color(status: str) -> str:
    return {
        "FITS": "1;32",
        "TIGHT": "1;33",
        "PARTIAL": "1;33",
        "OOM": "1;31",
    }.get(status, "1")


def _fmt_bytes(n: int) -> str:
    if n >= 1024 * 1024:
        return f"{n / (1024 * 1024):.2f} MiB"
    if n >= 1024:
        return f"{n / 1024:.1f} KiB"
    return f"{n} B"


def _fmt_ctx(ctx: int) -> str:
    return f"{ctx // 1024}k" if ctx >= 1024 and ctx % 1024 == 0 else f"{ctx:,}"


_MOE_HINT_RE = re.compile(r"(?:^|[-_/\s])(moe|mixtral|a\d+(?:\.\d+)?b)(?:$|[-_/\s.])", re.IGNORECASE)


def _map_model_preset(insp: InspectionResult, fit: FitResult) -> str:
    """Map an inspected GGUF model to the closest NodeBudget VRAM checker preset slug."""
    m = insp.model
    label = f"{m.repo_id} {m.name}".strip()
    params_b = m.params_b or infer_params_b_from_name(m.repo_id) or infer_params_b_from_name(m.name)
    if params_b <= 0.0 and fit.weights_gib > 0.0:
        bpp = max(1.0, lookup_bpp(fit.quant))
        params_b = (fit.weights_gib * GIB * 8.0) / (bpp * 1e9)
    is_moe = m.is_moe or bool(_MOE_HINT_RE.search(label))
    if is_moe:
        if params_b >= 170.0:
            return "moe_235b"
        if params_b >= 60.0:
            return "moe_122b"
        return "qwen_30b_moe"
    if params_b >= 50.0:
        return "llama_70b"
    if params_b >= 22.0:
        return "qwen_32b"
    if params_b >= 11.0:
        return "qwen_14b"
    return "qwen_7b"


def _map_quant_preset(quant: str) -> str:
    """Map GGUF quant string to lowercase NodeBudget VRAM checker option value."""
    raw = (quant or "q4_k_m").strip().lower()
    if raw.startswith("ud-"):
        raw = raw[3:]
    if raw in ("q4_k_m", "q6_k", "q8_0", "fp16"):
        return raw
    if raw in ("bf16", "f16", "f32", "fp32"):
        return "fp16"
    bpp = lookup_bpp(quant)
    if bpp >= 12.0:
        return "fp16"
    if bpp >= 7.5:
        return "q8_0"
    if bpp >= 5.8:
        return "q6_k"
    return "q4_k_m"


def _map_kv_preset(kv: str) -> str:
    """Map gguf-fit KV dtype to NodeBudget VRAM checker radio value (`f16`, `q8_0`, `q4_0`)."""
    raw = (kv or "q8_0").strip().lower()
    return {
        "fp16": "f16",
        "f16": "f16",
        "bf16": "f16",
        "q8": "q8_0",
        "q8_0": "q8_0",
        "fp8": "q8_0",
        "q4": "q4_0",
        "q4_0": "q4_0",
    }.get(raw, "q8_0")


def _map_ctx_k(ctx: int) -> int:
    """Convert context token length to numeric K value clamped to checker range [4, 128]."""
    k_val = int(round(max(1, int(ctx)) / 1024.0))
    return max(4, min(128, k_val))


def _a_layer_deep_link(insp: InspectionResult, fit: FitResult) -> str:
    params = urllib.parse.urlencode({
        "model": _map_model_preset(insp, fit),
        "q": _map_quant_preset(fit.quant),
        "ctx": str(_map_ctx_k(fit.ctx)),
        "kv": _map_kv_preset(fit.kv),
        "utm_source": "gguf-fit",
        "utm_medium": "cli",
    })
    return f"{NODEBUDGET_CHECKER_URL}?{params}"


def format_inspect_json(
    insp: InspectionResult,
    hw: HardwareSpec,
    fit: FitResult,
    flags: dict[str, Any],
    all_fits: list[tuple[str, int, FitResult]] | None = None,
) -> str:
    payload: dict[str, Any] = {
        "model": insp.model.to_dict(),
        "hardware": hw.to_dict(),
        "fit": fit.to_dict(),
        "launch_flags": flags,
        "bytes_transferred": insp.bytes_transferred,
    }
    if all_fits:
        payload["all_quants"] = [
            {"quant": q, "shards": shards, **f.to_dict()} for q, shards, f in all_fits
        ]
    return json.dumps(payload, indent=2)


def format_inspect_terminal(
    insp: InspectionResult,
    hw: HardwareSpec,
    fit: FitResult,
    flags: dict[str, Any],
    all_fits: list[tuple[str, int, FitResult]] | None = None,
    *,
    no_color: bool = False,
) -> str:
    col = _use_color(no_color)
    m = insp.model
    badge = _c(f" {fit.status} ", _status_color(fit.status), col)
    arch_desc = f"{m.arch} · {fit.attention_kind}"
    if m.is_moe:
        arch_desc += f" · MoE ({m.expert_used_count}/{m.expert_count} experts)"
    if m.sliding_window > 0:
        arch_desc += f" · SWA {m.sliding_window}"

    lines = [
        f"{_c(m.repo_id or m.name, '1;36', col)}  [{fit.quant}]  {badge}",
        f"  Arch:     {arch_desc} | {m.num_layers} layers | {m.num_heads}Q/{m.num_kv_heads}KV heads | native ctx {m.context_length:,}",
        f"  Header:   {_fmt_bytes(insp.bytes_transferred)} transferred ({m.source}"
        + (f", {m.shard_count} shards)" if m.shard_count > 1 else ")"),
        f"  Hardware: {hw.name} -> {fit.usable_gib:.2f} GiB usable ({hw.bw_gbs:.0f} GB/s {hw.backend})",
        "",
        "  Memory Breakdown (@ ctx " + _fmt_ctx(fit.ctx) + f", KV={fit.kv}):",
        f"    Weights:  {fit.weights_gib:6.2f} GiB" + (f" (active {fit.active_gib:.2f} GiB)" if m.is_moe else ""),
        f"    KV Cache: {fit.kv_gib:6.2f} GiB",
        f"    Overhead: {fit.overhead_gib:6.2f} GiB",
        f"    Total:    {_c(f'{fit.total_gib:6.2f} GiB', '1', col)} / {fit.usable_gib:.2f} GiB usable"
        f" ({fit.headroom_gib:+.2f} GiB headroom)",
        "",
        f"  Offload:  -ngl {fit.ngl}/{fit.num_layers} layers ({fit.offload_ratio * 100:.0f}% GPU)",
        f"  Decode:   ~{fit.tok_s:.1f} tok/s (est. batch=1 @ 50% ctx)"
        + (f"  [full GPU: ~{fit.full_gpu_tok_s:.1f} tok/s, {fit.spill_slowdown:.1f}x spill penalty]" if fit.spill_slowdown > 1.05 else ""),
        f"  Max Ctx:  ~{fit.max_fit_ctx:,} tokens fit in {fit.usable_gib:.2f} GiB @ KV={fit.kv}",
    ]

    for w in fit.warnings:
        lines.append(f"  {_c('WARN:', '1;33', col)} {w}")

    if all_fits:
        lines.extend([
            "",
            f"  Quantization Matrix ({hw.name}, ctx {_fmt_ctx(fit.ctx)}, KV={fit.kv}):",
            "    Quant        Shards   Weights    KV     Total   Status    Offload    Est. tok/s",
            "    " + "-" * 78,
        ])
        for q, shards, f in all_fits:
            st = _c(f"{f.status:<7}", _status_color(f.status), col)
            lines.append(
                f"    {q:<12} {shards:>4}   {f.weights_gib:6.2f}G  {f.kv_gib:5.2f}G  "
                f"{f.total_gib:6.2f}G  {st}  {f.ngl:>2}/{f.num_layers:<2}     {f.tok_s:6.1f}"
            )

    lines.extend([
        "",
        f"  {_c('Copy-Paste Launch Commands:', '1', col)}",
        f"    llama-server: {flags['llama_server']}",
        f"    vLLM:         {flags['vllm']}",
        f"    Ollama env:   {flags['ollama_env']}",
    ])
    if hw.backend == "metal":
        lines.append(f"    mlx_lm:       {flags['mlx_lm']}")

    if fit.status in ("OOM", "TIGHT", "PARTIAL"):
        lines.extend([
            "",
            f"  Compare hardware & TCO: {_a_layer_deep_link(insp, fit)}",
        ])
        if fit.total_gib > 48.0:
            lines.append(f"  >48 GB unified RAM guide: {NODEBUDGET_STRIX_URL}")

    return "\n".join(lines)


def format_inspect_markdown(
    insp: InspectionResult,
    hw: HardwareSpec,
    fit: FitResult,
    flags: dict[str, Any],
    all_fits: list[tuple[str, int, FitResult]] | None = None,
) -> str:
    m = insp.model
    arch_bits = [m.arch, fit.attention_kind]
    if m.is_moe:
        arch_bits.append(f"MoE {m.expert_used_count}/{m.expert_count}")
    if m.sliding_window > 0:
        arch_bits.append(f"SWA {m.sliding_window}")

    lines = [
        f"### `gguf-fit`: {m.repo_id or m.name} (`{fit.quant}`) on {hw.name}",
        "",
        f"**Verdict:** `{fit.status}` · **Total:** `{fit.total_gib:.2f} / {fit.usable_gib:.2f} GiB` · "
        f"**Offload:** `-ngl {fit.ngl}/{fit.num_layers}` · **Est. Decode:** `~{fit.tok_s:.1f} tok/s`",
        "",
        "| Metric | Value |",
        "| :--- | :--- |",
        f"| Architecture | {' · '.join(arch_bits)} ({m.num_layers}L, {m.num_heads}Q/{m.num_kv_heads}KV) |",
        f"| Context / KV | `{fit.ctx:,}` tokens (`{_fmt_ctx(fit.ctx)}`), KV `{fit.kv}` (max fit ~`{fit.max_fit_ctx:,}`) |",
        f"| Memory Breakdown | Weights `{fit.weights_gib:.2f} GiB` + KV `{fit.kv_gib:.2f} GiB` + Overhead `{fit.overhead_gib:.2f} GiB` |",
        f"| Header Transfer | `{_fmt_bytes(insp.bytes_transferred)}` via `{m.source}` |",
    ]

    if fit.warnings:
        lines.append("")
        for w in fit.warnings:
            lines.append(f"> Warning: {w}")

    if all_fits:
        lines.extend([
            "",
            "| Quant | Shards | Weights | KV | Total | Status | Offload | Est. tok/s |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ])
        for q, shards, f in all_fits:
            lines.append(
                f"| `{q}` | {shards} | {f.weights_gib:.2f} GiB | {f.kv_gib:.2f} GiB | "
                f"{f.total_gib:.2f} GiB | **{f.status}** | `{f.ngl}/{f.num_layers}` | {f.tok_s:.1f} |"
            )

    lines.extend([
        "",
        "```bash",
        flags["llama_server"],
        "```",
    ])

    if fit.status in ("OOM", "TIGHT", "PARTIAL"):
        lines.append("")
        lines.append(f"Interactive VRAM & hardware breakdown: [{fit.quant} @ {_fmt_ctx(fit.ctx)}]({_a_layer_deep_link(insp, fit)})")
        if fit.total_gib > 48.0:
            lines.append(f"128 GB unified RAM benchmark: [Strix Halo vs Mac Mini M4 Pro]({NODEBUDGET_STRIX_URL})")

    return "\n".join(lines)


def format_doctor_terminal(report: DoctorReport, *, no_color: bool = False) -> str:
    col = _use_color(no_color)
    hw = report.hardware
    lines = [
        _c("gguf-fit doctor — Local LLM Runtime Audit (localhost only)", "1;36", col),
        f"  Hardware: {hw.name} ({hw.usable_gib:.2f} GiB usable, {hw.bw_gbs:.0f} GB/s {hw.backend})",
        "",
        "  Local Runtimes:",
    ]
    for rt in report.runtimes:
        st = _c("RUNNING", "1;32", col) if rt.running else _c("not running", "2", col)
        extra = ""
        if rt.running:
            extra = f" — {len(rt.loaded_models)} loaded"
            if rt.installed_count:
                extra += f", {rt.installed_count} installed"
        lines.append(f"    - {rt.name:<13} ({rt.endpoint}): {st}{extra}")
        for m in rt.loaded_models:
            if rt.name == "ollama":
                lines.append(
                    f"        {m['name']}: {m['vram_gib']:.2f}/{m['size_gib']:.2f} GiB GPU ({m['gpu_pct']:.0f}%), "
                    f"ctx={m['active_ctx']:,} (native {m['native_ctx']:,})"
                )
            elif rt.name == "llama-server":
                lines.append(
                    f"        {m['name']}: n_ctx={m['n_ctx']:,}, slots={m['total_slots']} "
                    f"({m['per_slot_ctx']:,}/slot)"
                )
            elif rt.name == "vllm":
                lines.append(f"        {m['name']}: max_model_len={m['max_model_len']:,}")

    lines.append("")
    if not report.findings:
        lines.append(_c("  No active runtime issues detected.", "1;32", col))
    else:
        lines.append(f"  Findings ({len(report.findings)}):")
        for f in report.findings:
            sev_col = "1;31" if f.severity == "HIGH" else ("1;33" if f.severity == "MEDIUM" else "1;34")
            lines.append(f"    [{_c(f.severity, sev_col, col)}] {f.code} ({f.runtime} · {f.model})")
            lines.append(f"      {f.message}")
            if f.modelfile:
                lines.append("      Modelfile:")
                for ml in f.modelfile.splitlines():
                    lines.append(f"        {ml}")
            for cmd in f.fix_commands:
                lines.append(f"      Fix: {cmd}")

    return "\n".join(lines)


def format_doctor_markdown(report: DoctorReport) -> str:
    hw = report.hardware
    lines = [
        "### `gguf-fit doctor` Local Runtime Audit",
        "",
        f"**Hardware:** {hw.name} (`{hw.usable_gib:.2f} GiB` usable, `{hw.bw_gbs:.0f} GB/s` `{hw.backend}`)",
        "",
        "| Runtime | Endpoint | Status | Loaded |",
        "| :--- | :--- | :---: | :--- |",
    ]
    for rt in report.runtimes:
        loaded = ", ".join(m["name"] for m in rt.loaded_models) or "-"
        lines.append(f"| `{rt.name}` | `{rt.endpoint}` | {'RUNNING' if rt.running else 'stopped'} | {loaded} |")

    if report.findings:
        lines.extend(["", "#### Findings", ""])
        for f in report.findings:
            lines.append(f"- **[{f.severity}] `{f.code}` ({f.runtime} · `{f.model}`):** {f.message}")
            for cmd in f.fix_commands:
                lines.append(f"  - Fix: `{cmd}`")
    else:
        lines.append("\nNo runtime misconfigurations detected.")

    return "\n".join(lines)
