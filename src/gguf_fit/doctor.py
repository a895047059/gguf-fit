"""Localhost-only runtime auditor (`gguf-fit doctor`) for Ollama, llama-server, and vLLM.

Strictly connects ONLY to loopback (`127.0.0.1` / `localhost` / `::1`) with a
1.5s timeout and performs zero external network calls or telemetry.
"""

from __future__ import annotations

import json
import os
import platform
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import asdict, dataclass, field
from typing import Any

from .hardware import HardwareSpec, detect_hardware
from .math_engine import GIB

LOCAL_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})
DEFAULT_TIMEOUT = 1.5


@dataclass(slots=True)
class Finding:
    """Single actionable runtime misconfiguration finding."""

    severity: str  # HIGH | MEDIUM | INFO
    code: str
    runtime: str
    model: str
    message: str
    fix_commands: list[str] = field(default_factory=list)
    modelfile: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class RuntimeStatus:
    """Probe outcome for one local inference runtime."""

    name: str
    endpoint: str
    running: bool
    loaded_models: list[dict[str, Any]] = field(default_factory=list)
    installed_count: int = 0
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class DoctorReport:
    """Aggregated audit across local LLM servers."""

    hardware: HardwareSpec
    runtimes: list[RuntimeStatus]
    findings: list[Finding]

    def to_dict(self) -> dict[str, Any]:
        return {
            "hardware": self.hardware.to_dict(),
            "runtimes": [r.to_dict() for r in self.runtimes],
            "findings": [f.to_dict() for f in self.findings],
            "summary": {
                "running_runtimes": sum(1 for r in self.runtimes if r.running),
                "high_findings": sum(1 for f in self.findings if f.severity == "HIGH"),
                "medium_findings": sum(1 for f in self.findings if f.severity == "MEDIUM"),
            },
        }


def _assert_localhost(url: str) -> None:
    parsed = urllib.parse.urlparse(url)
    host = (parsed.hostname or "").lower()
    if parsed.scheme not in ("http", "https") or host not in LOCAL_HOSTS:
        raise ValueError(f"doctor strictly permits localhost endpoints only, got: {url!r}")


def _local_json(
    url: str,
    *,
    payload: dict[str, Any] | None = None,
    timeout: float = DEFAULT_TIMEOUT,
) -> Any | None:
    _assert_localhost(url)
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"User-Agent": "gguf-fit-doctor/1.0.0"}
    if data is not None:
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError, ValueError):
        return None


def _resolve_ollama_base(port: int) -> str:
    env_host = os.environ.get("OLLAMA_HOST", "").strip()
    if env_host:
        candidate = env_host if "://" in env_host else f"http://{env_host}"
        parsed = urllib.parse.urlparse(candidate)
        if (parsed.hostname or "").lower() in LOCAL_HOSTS:
            p = parsed.port or port
            return f"http://{parsed.hostname}:{p}"
    return f"http://127.0.0.1:{port}"


def _env_fix_cmd(var: str, value: str) -> str:
    if platform.system() == "Darwin":
        return f"launchctl setenv {var} {value}"
    return f"export {var}={value}"


def _extract_native_ctx(show_data: dict[str, Any] | None) -> int:
    if not isinstance(show_data, dict):
        return 0
    info = show_data.get("model_info")
    if isinstance(info, dict):
        for k, v in info.items():
            if k.endswith(".context_length") and isinstance(v, (int, float)) and v > 0:
                return int(v)
    return 0


def audit_ollama(port: int = 11434, timeout: float = DEFAULT_TIMEOUT) -> tuple[RuntimeStatus, list[Finding]]:
    """Audit localhost Ollama via /api/ps, /api/tags, and /api/show."""
    base = _resolve_ollama_base(port)
    ps = _local_json(f"{base}/api/ps", timeout=timeout)
    tags = _local_json(f"{base}/api/tags", timeout=timeout)
    if ps is None and tags is None:
        return RuntimeStatus("ollama", base, False), []

    loaded_raw = (ps or {}).get("models") or []
    installed_raw = (tags or {}).get("models") or []
    status = RuntimeStatus(
        name="ollama",
        endpoint=base,
        running=True,
        installed_count=len(installed_raw),
    )
    findings: list[Finding] = []
    kv_env = os.environ.get("OLLAMA_KV_CACHE_TYPE", "").strip().lower()
    fa_env = os.environ.get("OLLAMA_FLASH_ATTENTION", "").strip().lower()

    for m in loaded_raw:
        name = str(m.get("name") or m.get("model") or "unknown")
        size = int(m.get("size") or 0)
        size_vram = int(m.get("size_vram") or 0)
        active_ctx = int(m.get("context_length") or 0)
        show = _local_json(f"{base}/api/show", payload={"name": name}, timeout=timeout)
        native_ctx = _extract_native_ctx(show)
        params_txt = str((show or {}).get("parameters") or "")

        if active_ctx == 0:
            # Parse explicit num_ctx from Modelfile parameters if /api/ps omitted it
            for line in params_txt.splitlines():
                parts = line.split()
                if len(parts) >= 2 and parts[0] == "num_ctx" and parts[1].isdigit():
                    active_ctx = int(parts[1])
                    break
            if active_ctx == 0:
                active_ctx = 4096

        vram_pct = round((size_vram / size) * 100.0, 1) if size > 0 else 100.0
        status.loaded_models.append({
            "name": name,
            "size_gib": round(size / GIB, 2),
            "vram_gib": round(size_vram / GIB, 2),
            "gpu_pct": vram_pct,
            "active_ctx": active_ctx,
            "native_ctx": native_ctx,
        })

        # 1. Silent partial CPU spill
        if size > 0 and size_vram < size:
            cpu_pct = round(100.0 - vram_pct, 1)
            cpu_gib = (size - size_vram) / GIB
            findings.append(
                Finding(
                    severity="HIGH",
                    code="OLLAMA_CPU_SPILL",
                    runtime="ollama",
                    model=name,
                    message=(
                        f"Silent partial CPU spill: {cpu_pct:.1f}% ({cpu_gib:.2f} GiB) of "
                        f"{name} is running on host RAM instead of VRAM (severe decode slowdown)."
                    ),
                    fix_commands=[
                        _env_fix_cmd("OLLAMA_FLASH_ATTENTION", "1"),
                        _env_fix_cmd("OLLAMA_KV_CACHE_TYPE", "q8_0"),
                        f"gguf-fit {name} --kv q8_0 --ctx {active_ctx}",
                    ],
                )
            )

        # 2. Silent num_ctx truncation
        target_ctx = min(32768, native_ctx) if native_ctx >= 16384 else 0
        if (target_ctx > 0 and active_ctx < target_ctx) or (native_ctx == 0 and active_ctx <= 4096):
            rec_ctx = target_ctx if target_ctx > 0 else 32768
            clean_alias = f"{name.replace(':', '-')}-{rec_ctx // 1024}k"
            modelfile = f"FROM {name}\nPARAMETER num_ctx {rec_ctx}"
            findings.append(
                Finding(
                    severity="HIGH",
                    code="OLLAMA_CTX_TRUNCATION",
                    runtime="ollama",
                    model=name,
                    message=(
                        f"Silent num_ctx truncation: {name} is active at {active_ctx:,} tokens "
                        f"(native supports {native_ctx:,}) — long coding/agent prompts are silently dropped."
                        if native_ctx > 0
                        else f"Default low context ({active_ctx:,} tokens) active on {name}; coding agents need >= 32,768."
                    ),
                    modelfile=modelfile,
                    fix_commands=[
                        f"printf 'FROM {name}\\nPARAMETER num_ctx {rec_ctx}\\n' | ollama create {clean_alias} -f -",
                        f"ollama run {clean_alias}",
                    ],
                )
            )

    # 3. Unquantized FP16 KV cache warning when Ollama is running without q8_0/q4_0 KV env
    if kv_env not in ("q8_0", "q4_0") or fa_env not in ("1", "true"):
        model_label = status.loaded_models[0]["name"] if status.loaded_models else "(global)"
        findings.append(
            Finding(
                severity="MEDIUM",
                code="OLLAMA_FP16_KV",
                runtime="ollama",
                model=model_label,
                message=(
                    "Ollama KV cache quantization is not enabled in environment "
                    "(default f16 KV uses ~1.9x more VRAM at 32k-128k context than q8_0)."
                ),
                fix_commands=[
                    _env_fix_cmd("OLLAMA_FLASH_ATTENTION", "1"),
                    _env_fix_cmd("OLLAMA_KV_CACHE_TYPE", "q8_0"),
                ],
            )
        )

    return status, findings


def audit_llama_server(port: int = 8080, timeout: float = DEFAULT_TIMEOUT) -> tuple[RuntimeStatus, list[Finding]]:
    """Audit localhost llama-server via /props and /slots."""
    base = f"http://127.0.0.1:{port}"
    props = _local_json(f"{base}/props", timeout=timeout)
    if not isinstance(props, dict):
        return RuntimeStatus("llama-server", base, False), []

    slots = _local_json(f"{base}/slots", timeout=timeout)
    gen = props.get("default_generation_settings") or {}
    n_ctx = int(gen.get("n_ctx") or 0)
    total_slots = int(props.get("total_slots") or (len(slots) if isinstance(slots, list) and slots else 1))
    model_path = str(props.get("model_path") or "llama-server-model")
    model_name = os.path.basename(model_path)

    per_slot_ctx = n_ctx
    if isinstance(slots, list) and slots and isinstance(slots[0], dict) and slots[0].get("n_ctx"):
        per_slot_ctx = int(slots[0]["n_ctx"])
    elif total_slots > 1 and n_ctx > 0:
        per_slot_ctx = n_ctx // total_slots

    status = RuntimeStatus(
        name="llama-server",
        endpoint=base,
        running=True,
        loaded_models=[{
            "name": model_name,
            "n_ctx": n_ctx,
            "total_slots": total_slots,
            "per_slot_ctx": per_slot_ctx,
        }],
        details={"total_slots": total_slots, "n_ctx": n_ctx},
    )
    findings: list[Finding] = []
    if 0 < per_slot_ctx <= 4096:
        rec_total = 32768 * max(1, total_slots)
        findings.append(
            Finding(
                severity="HIGH",
                code="LLAMA_SERVER_LOW_CTX",
                runtime="llama-server",
                model=model_name,
                message=(
                    f"Low per-slot context ({per_slot_ctx:,} tokens across {total_slots} slot(s)); "
                    f"increase -c to {rec_total} with quantized KV cache."
                ),
                fix_commands=[
                    f"llama-server -m {model_path} -ngl 99 -c {rec_total} -np {total_slots} -fa on -ctk q8_0 -ctv q8_0"
                ],
            )
        )
    elif total_slots > 1 and n_ctx > 0 and per_slot_ctx < 16384:
        findings.append(
            Finding(
                severity="MEDIUM",
                code="LLAMA_SERVER_SLOT_SPLIT",
                runtime="llama-server",
                model=model_name,
                message=(
                    f"Parallel slots (-np {total_slots}) split total -c {n_ctx:,} down to "
                    f"{per_slot_ctx:,} tokens per request."
                ),
                fix_commands=[
                    f"llama-server -m {model_path} -ngl 99 -c {32768 * total_slots} -np {total_slots} -fa on -ctk q8_0 -ctv q8_0"
                ],
            )
        )

    return status, findings


def audit_vllm(port: int = 8000, timeout: float = DEFAULT_TIMEOUT) -> tuple[RuntimeStatus, list[Finding]]:
    """Audit localhost vLLM OpenAI-compatible server via /v1/models."""
    base = f"http://127.0.0.1:{port}"
    data = _local_json(f"{base}/v1/models", timeout=timeout)
    if not isinstance(data, dict) or not isinstance(data.get("data"), list):
        return RuntimeStatus("vllm", base, False), []

    models = data["data"]
    status = RuntimeStatus(
        name="vllm",
        endpoint=base,
        running=True,
        loaded_models=[
            {"name": str(m.get("id") or "unknown"), "max_model_len": int(m.get("max_model_len") or 0)}
            for m in models
            if isinstance(m, dict)
        ],
    )
    findings: list[Finding] = []
    for m in status.loaded_models:
        max_len = m["max_model_len"]
        name = m["name"]
        if 0 < max_len < 8192:
            findings.append(
                Finding(
                    severity="MEDIUM",
                    code="VLLM_LOW_MAX_LEN",
                    runtime="vllm",
                    model=name,
                    message=f"vLLM serving {name} with narrow --max-model-len {max_len:,}.",
                    fix_commands=[
                        f"vllm serve {name} --max-model-len 32768 --kv-cache-dtype fp8 --gpu-memory-utilization 0.90"
                    ],
                )
            )
        elif max_len >= 65536:
            findings.append(
                Finding(
                    severity="INFO",
                    code="VLLM_LARGE_KV_RESERVATION",
                    runtime="vllm",
                    model=name,
                    message=(
                        f"vLLM serving {name} with --max-model-len {max_len:,}; ensure "
                        "--kv-cache-dtype fp8 is enabled to avoid KV pre-allocation OOM."
                    ),
                    fix_commands=[
                        f"vllm serve {name} --max-model-len {max_len} --kv-cache-dtype fp8 --gpu-memory-utilization 0.90"
                    ],
                )
            )

    return status, findings


def run_doctor(
    *,
    ollama_port: int = 11434,
    llama_port: int = 8080,
    vllm_port: int = 8000,
    timeout: float = DEFAULT_TIMEOUT,
) -> DoctorReport:
    """Run all localhost runtime audits and return a structured `DoctorReport`."""
    hw = detect_hardware()
    runtimes: list[RuntimeStatus] = []
    findings: list[Finding] = []

    for fn, port in (
        (audit_ollama, ollama_port),
        (audit_llama_server, llama_port),
        (audit_vllm, vllm_port),
    ):
        rt, rt_findings = fn(port=port, timeout=timeout)
        runtimes.append(rt)
        findings.extend(rt_findings)

    return DoctorReport(hardware=hw, runtimes=runtimes, findings=findings)
