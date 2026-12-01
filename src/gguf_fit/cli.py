"""Command-line interface for `gguf-fit`."""

from __future__ import annotations

import argparse
import json
import sys
from typing import Sequence

from . import __version__
from .doctor import run_doctor
from .flags import compile_launch_flags
from .formatters import (
    format_doctor_markdown,
    format_doctor_terminal,
    format_inspect_json,
    format_inspect_markdown,
    format_inspect_terminal,
)
from .gguf_parser import GGUFError, inspect_target
from .hardware import PRESETS, detect_hardware, resolve_hardware
from .math_engine import compute_fit
from .mcp_server import serve_stdio


def parse_ctx(raw: str) -> int:
    text = raw.strip().lower().replace("_", "").replace(",", "")
    if text.endswith("k"):
        val = float(text[:-1]) * 1024
        return max(1, int(round(val)))
    val_int = int(text)
    if val_int <= 0:
        raise argparse.ArgumentTypeError("--ctx must be a positive integer (e.g. 32768 or 32k)")
    return val_int


def _print_root_help() -> None:
    print(
        f"""gguf-fit {__version__} — Zero-download GGUF VRAM fit, KV-cache & local LLM runtime toolkit

Usage:
  gguf-fit <hf_repo_or_local_gguf> [options]
  gguf-fit doctor [--json | --markdown]
  gguf-fit hardware [--json] [--list-presets]
  gguf-fit --mcp
  gguf-fit --version

Examples:
  gguf-fit unsloth/Qwen2.5-Coder-7B-Instruct-GGUF --ctx 32k --kv q8_0
  gguf-fit unsloth/Qwen3-30B-A3B-GGUF --gpu m4-pro-48g --all-quants
  gguf-fit ./model-Q4_K_M.gguf --vram 24 --bw 1008 --markdown
  gguf-fit doctor
  gguf-fit --mcp

Run `gguf-fit <command> --help` for full option lists."""
    )


def _run_doctor_cmd(argv: Sequence[str]) -> int:
    parser = argparse.ArgumentParser(prog="gguf-fit doctor", description="Audit localhost Ollama, llama-server, and vLLM.")
    parser.add_argument("--ollama-port", type=int, default=11434)
    parser.add_argument("--llama-port", type=int, default=8080)
    parser.add_argument("--vllm-port", type=int, default=8000)
    parser.add_argument("--timeout", type=float, default=1.5)
    parser.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON output")
    parser.add_argument("--markdown", action="store_true", help="Emit Markdown output")
    parser.add_argument("--no-color", action="store_true", help="Disable ANSI colors")
    args = parser.parse_args(argv)

    report = run_doctor(
        ollama_port=args.ollama_port,
        llama_port=args.llama_port,
        vllm_port=args.vllm_port,
        timeout=args.timeout,
    )
    if args.as_json:
        print(json.dumps(report.to_dict(), indent=2))
    elif args.markdown:
        print(format_doctor_markdown(report))
    else:
        print(format_doctor_terminal(report, no_color=args.no_color))
    return 0


def _run_hardware_cmd(argv: Sequence[str]) -> int:
    parser = argparse.ArgumentParser(prog="gguf-fit hardware", description="Probe local GPU/unified RAM or list presets.")
    parser.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON output")
    parser.add_argument("--list-presets", action="store_true", help="Show built-in hardware presets")
    args = parser.parse_args(argv)

    hw = detect_hardware()
    if args.as_json:
        out = {"hardware": hw.to_dict()}
        if args.list_presets:
            out["presets"] = [p.to_dict() for p in PRESETS.values()]
        print(json.dumps(out, indent=2))
        return 0

    print(f"Detected Hardware: {hw.name}")
    print(f"  Backend:   {hw.backend}{' (unified)' if hw.unified else ' (discrete)'}")
    print(f"  Total Mem: {hw.vram_gib:.2f} GiB")
    print(f"  Usable:    {hw.usable_gib:.2f} GiB")
    print(f"  Bandwidth: {hw.bw_gbs:.0f} GB/s")
    if args.list_presets:
        print("\nBuilt-in --gpu Presets:")
        for pid, p in PRESETS.items():
            print(f"  {pid:<18} {p.vram_gib:>5.0f} GiB  {p.bw_gbs:>6.0f} GB/s  {p.backend:<6} {p.name}")
    return 0


def _run_inspect_cmd(argv: Sequence[str]) -> int:
    parser = argparse.ArgumentParser(
        prog="gguf-fit",
        description="Inspect a Hugging Face repo or local GGUF file without downloading weights.",
    )
    parser.add_argument("target", help="HF owner/repo[:QUANT], direct .gguf URL, or local .gguf file")
    parser.add_argument("--ctx", type=parse_ctx, default=32768, help="Context length (e.g. 32768, 32k, 128k)")
    parser.add_argument("--kv", default="q8_0", choices=["fp16", "q8_0", "q4_0"], help="KV cache quantization")
    parser.add_argument("--quant", default=None, help="Select specific quantization (e.g. Q4_K_M, Q8_0)")
    parser.add_argument("--gpu", default=None, help=f"Hardware preset ({', '.join(sorted(PRESETS))})")
    parser.add_argument("--vram", type=float, default=None, dest="vram_gib", help="Override VRAM/RAM in GiB")
    parser.add_argument("--bw", type=float, default=None, dest="bw_gbs", help="Override memory bandwidth in GB/s")
    parser.add_argument("--backend", default=None, choices=["cuda", "metal", "rocm", "cpu"], help="Override compute backend")
    parser.add_argument("--all-quants", action="store_true", help="Evaluate all GGUF quantizations in repo")
    parser.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON output")
    parser.add_argument("--markdown", action="store_true", help="Emit paste-ready Markdown output")
    parser.add_argument("--no-color", action="store_true", help="Disable ANSI terminal colors")
    parser.add_argument("--timeout", type=float, default=15.0, help="HTTP timeout in seconds")
    args = parser.parse_args(argv)

    hw = resolve_hardware(
        gpu=args.gpu,
        vram_gib=args.vram_gib,
        bw_gbs=args.bw_gbs,
        backend=args.backend,
    )
    insp = inspect_target(args.target, quant=args.quant, timeout=args.timeout)
    fit = compute_fit(insp.model, hw, ctx=args.ctx, kv=args.kv)
    flags = compile_launch_flags(insp.model, fit, hw)

    all_fits = None
    if args.all_quants and insp.variants:
        all_fits = [
            (
                v.quant,
                v.shard_count,
                compute_fit(insp.model, hw, ctx=args.ctx, kv=args.kv, quant=v.quant, total_bytes=v.total_bytes),
            )
            for v in insp.variants
        ]

    if args.as_json:
        print(format_inspect_json(insp, hw, fit, flags, all_fits))
    elif args.markdown:
        print(format_inspect_markdown(insp, hw, fit, flags, all_fits))
    else:
        print(format_inspect_terminal(insp, hw, fit, flags, all_fits, no_color=args.no_color))
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if not args or args in (["-h"], ["--help"]):
        _print_root_help()
        return 0
    if "--version" in args or "-V" in args:
        print(f"gguf-fit {__version__}")
        return 0
    if "--mcp" in args:
        return serve_stdio()

    first = args[0]
    try:
        if first == "doctor":
            return _run_doctor_cmd(args[1:])
        if first == "hardware":
            return _run_hardware_cmd(args[1:])
        return _run_inspect_cmd(args)
    except (GGUFError, ValueError) as exc:
        print(f"gguf-fit error: {exc}", file=sys.stderr)
        return 2
