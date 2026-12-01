"""Deterministic copy-paste launch command compiler for local LLM servers.

Generates ready-to-run commands for `llama-server`, `ollama`, `vllm serve`,
and `mlx_lm.server` aligned with the computed VRAM fit, offload layer count,
context length, and KV cache quantization.
"""

from __future__ import annotations

import re
import shlex
from typing import Any

from .hardware import HardwareSpec
from .math_engine import FitResult, ModelSpec


def _ollama_tag_guess(model: ModelSpec) -> str:
    raw = (model.repo_id or model.name).split("/")[-1]
    cleaned = re.sub(r"[-_]?GGUF$", "", raw, flags=re.IGNORECASE)
    cleaned = re.sub(r"[-_]?Instruct$", "", cleaned, flags=re.IGNORECASE)
    cleaned = cleaned.lower().replace("_", "-")
    m = re.match(r"^([a-z0-9.]+(?:-[a-z]+)?)-(\d+(?:\.\d+)?b)(?:[-a-z0-9]*)?$", cleaned)
    if m:
        return f"{m.group(1)}:{m.group(2)}"
    return cleaned or "model:latest"


def compile_launch_flags(
    model: ModelSpec,
    fit: FitResult,
    hardware: HardwareSpec,
) -> dict[str, Any]:
    """Build deterministic launch commands for llama-server, ollama, vllm, mlx_lm."""
    ngl_arg = "99" if fit.status in ("FITS", "TIGHT") else str(fit.ngl)
    kv = fit.kv

    # 1. llama-server
    llama_parts = ["llama-server"]
    if model.source == "local_gguf" and model.file_path:
        llama_parts.extend(["-m", shlex.quote(model.file_path)])
    elif model.repo_id:
        llama_parts.extend(["-hf", f"{model.repo_id}:{fit.quant}"])
    else:
        llama_parts.extend(["-m", shlex.quote(model.file_path or f"{model.name}-{fit.quant}.gguf")])
    llama_parts.extend(["-ngl", ngl_arg, "-c", str(fit.ctx), "-fa", "on"])
    if kv in ("q8_0", "q4_0"):
        llama_parts.extend(["-ctk", kv, "-ctv", kv])
    llama_cmd = " ".join(llama_parts)

    # 2. Ollama (env + Modelfile preventing silent num_ctx truncation)
    ollama_tag = _ollama_tag_guess(model)
    ollama_env_parts = ["OLLAMA_FLASH_ATTENTION=1"]
    if kv in ("q8_0", "q4_0"):
        ollama_env_parts.append(f"OLLAMA_KV_CACHE_TYPE={kv}")
    else:
        ollama_env_parts.append("OLLAMA_KV_CACHE_TYPE=f16")
    ollama_env = " ".join(ollama_env_parts)
    modelfile_lines = [f"FROM {ollama_tag}", f"PARAMETER num_ctx {fit.ctx}"]
    if fit.status in ("PARTIAL", "OOM") and fit.ngl > 0:
        modelfile_lines.append(f"PARAMETER num_gpu {fit.ngl}")
    ollama_modelfile = "\n".join(modelfile_lines)
    custom_name = f"{ollama_tag.replace(':', '-')}-{fit.ctx // 1024}k"
    ollama_cmd = (
        f"{ollama_env} ollama create {custom_name} -f - <<'EOF'\n"
        f"{ollama_modelfile}\nEOF\n"
        f"ollama run {custom_name}"
    )

    # 3. vLLM (prefers base repo without -GGUF suffix)
    vllm_model = re.sub(r"[-_]?GGUF$", "", model.repo_id or model.name, flags=re.IGNORECASE)
    gpu_util = "0.92" if fit.status == "TIGHT" else "0.90"
    vllm_parts = [
        "vllm",
        "serve",
        shlex.quote(vllm_model),
        "--max-model-len",
        str(fit.ctx),
        "--gpu-memory-utilization",
        gpu_util,
    ]
    if kv in ("q8_0", "q4_0"):
        vllm_parts.extend(["--kv-cache-dtype", "fp8"])
    if hardware.gpu_count > 1:
        vllm_parts.extend(["--tensor-parallel-size", str(hardware.gpu_count)])
    vllm_cmd = " ".join(vllm_parts)

    # 4. mlx_lm.server (Apple Silicon / Metal)
    mlx_repo = re.sub(r"[-_]?GGUF$", "", model.repo_id or model.name, flags=re.IGNORECASE)
    mlx_cmd = f"mlx_lm.server --model {shlex.quote(mlx_repo)} --max-tokens {min(fit.ctx, 8192)}"

    return {
        "llama_server": llama_cmd,
        "ollama_env": ollama_env,
        "ollama_modelfile": ollama_modelfile,
        "ollama_cmd": ollama_cmd,
        "vllm": vllm_cmd,
        "mlx_lm": mlx_cmd,
    }
