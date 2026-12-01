"""Local hardware probing and named GPU / unified-memory presets.

Probes Apple Silicon (`sysctl`), NVIDIA (`nvidia-smi`), and AMD ROCm
(`amd-smi` / `rocminfo`, including Strix Halo `gfx1151`), falling back cleanly
to host CPU/RAM. Named presets match the NodeBudget browser extension 1:1.
"""

from __future__ import annotations

import os
import platform
import re
import subprocess
from dataclasses import asdict, dataclass
from typing import Any

from .math_engine import GIB, compute_usable_gib


@dataclass(slots=True)
class HardwareSpec:
    """Target accelerator or unified-memory hardware profile."""

    id: str
    name: str
    vram_gib: float
    bw_gbs: float
    backend: str  # cuda | metal | rocm | cpu
    unified: bool = False
    wired_limit_gib: float | None = None
    system_ram_gib: float | None = None
    gpu_count: int = 1
    probed: bool = False

    @property
    def usable_gib(self) -> float:
        return round(
            compute_usable_gib(self.vram_gib, self.backend, self.unified, self.wired_limit_gib),
            4,
        )

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["usable_gib"] = self.usable_gib
        return data


PRESETS: dict[str, HardwareSpec] = {
    "rtx-4090": HardwareSpec("rtx-4090", "NVIDIA RTX 4090 (24 GB)", 24.0, 1008.0, "cuda", False),
    "rtx-5090": HardwareSpec("rtx-5090", "NVIDIA RTX 5090 (32 GB)", 32.0, 1792.0, "cuda", False),
    "dual-3090": HardwareSpec("dual-3090", "Dual NVIDIA RTX 3090 (48 GB)", 48.0, 936.0, "cuda", False, gpu_count=2),
    "rtx-4060-ti-16g": HardwareSpec("rtx-4060-ti-16g", "NVIDIA RTX 4060 Ti (16 GB)", 16.0, 288.0, "cuda", False),
    "rtx-3060-12g": HardwareSpec("rtx-3060-12g", "NVIDIA RTX 3060 (12 GB)", 12.0, 360.0, "cuda", False),
    "m4-16g": HardwareSpec("m4-16g", "Apple M4 (16 GB Unified)", 16.0, 120.0, "metal", True),
    "m4-24g": HardwareSpec("m4-24g", "Apple M4 (24 GB Unified)", 24.0, 120.0, "metal", True),
    "m4-pro-48g": HardwareSpec("m4-pro-48g", "Apple M4 Pro (48 GB Unified)", 48.0, 273.0, "metal", True),
    "m4-max-64g": HardwareSpec("m4-max-64g", "Apple M4 Max (64 GB Unified)", 64.0, 410.0, "metal", True),
    "m4-max-128g": HardwareSpec("m4-max-128g", "Apple M4 Max (128 GB Unified)", 128.0, 546.0, "metal", True),
    "strix-halo-128g": HardwareSpec("strix-halo-128g", "AMD Strix Halo (128 GB Unified)", 128.0, 256.0, "rocm", True),
}

# Ordered longest/most-specific match first
NVIDIA_BW_TABLE: tuple[tuple[str, float], ...] = (
    ("rtx 5090", 1792.0),
    ("rtx 5080", 960.0),
    ("rtx 5070 ti", 896.0),
    ("rtx 5070", 672.0),
    ("rtx 4090 d", 1008.0),
    ("rtx 4090", 1008.0),
    ("rtx 4080 super", 736.0),
    ("rtx 4080", 717.0),
    ("rtx 4070 ti super", 672.0),
    ("rtx 4070 ti", 504.0),
    ("rtx 4070 super", 504.0),
    ("rtx 4070", 504.0),
    ("rtx 4060 ti", 288.0),
    ("rtx 4060", 272.0),
    ("rtx 3090 ti", 1008.0),
    ("rtx 3090", 936.0),
    ("rtx 3080 ti", 912.0),
    ("rtx 3080", 760.0),
    ("rtx 3070 ti", 608.0),
    ("rtx 3070", 448.0),
    ("rtx 3060 ti", 448.0),
    ("rtx 3060", 360.0),
    ("rtx 6000 ada", 960.0),
    ("rtx a6000", 768.0),
    ("l40s", 864.0),
    ("l40", 864.0),
    ("l4", 300.0),
    ("h200", 4800.0),
    ("h100 sxm", 3350.0),
    ("h100", 2000.0),
    ("a100-sxm4-80", 2039.0),
    ("a100 80", 1935.0),
    ("a100", 1555.0),
    ("a10g", 600.0),
    ("t4", 320.0),
)

AMD_BW_TABLE: tuple[tuple[str, float], ...] = (
    ("mi300x", 5300.0),
    ("rx 7900 xtx", 960.0),
    ("rx 7900 xt", 800.0),
    ("rx 9070 xt", 640.0),
    ("rx 7800 xt", 624.0),
    ("w7900", 864.0),
    ("gfx1151", 256.0),
    ("strix halo", 256.0),
)


def _run_cmd(cmd: list[str], timeout: float = 2.0) -> str:
    try:
        res = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
        return res.stdout.strip() if res.returncode == 0 else ""
    except (OSError, subprocess.SubprocessError):
        return ""


def _apple_silicon_bandwidth(brand: str, ram_gib: float) -> float:
    b = brand.lower()
    if "m4" in b:
        if "ultra" in b:
            return 819.0
        if "max" in b:
            return 546.0 if ram_gib >= 96 else 410.0
        if "pro" in b:
            return 273.0
        return 120.0
    if "m3" in b:
        if "ultra" in b:
            return 800.0
        if "max" in b:
            return 400.0 if ram_gib >= 48 else 300.0
        if "pro" in b:
            return 150.0
        return 100.0
    if "m2" in b:
        if "ultra" in b:
            return 800.0
        if "max" in b:
            return 400.0
        if "pro" in b:
            return 200.0
        return 100.0
    if "m1" in b:
        if "ultra" in b:
            return 800.0
        if "max" in b:
            return 400.0
        if "pro" in b:
            return 200.0
        return 68.0
    return 120.0


def _lookup_nvidia_bw(name: str) -> float:
    low = name.lower()
    for needle, bw in NVIDIA_BW_TABLE:
        if needle in low:
            return bw
    return 500.0


def _sysctl(key: str) -> str:
    exe = "/usr/sbin/sysctl" if os.path.isfile("/usr/sbin/sysctl") else "sysctl"
    return _run_cmd([exe, "-n", key])


def _host_ram_gib() -> float:
    if platform.system() == "Darwin":
        raw = _sysctl("hw.memsize")
        if raw.isdigit():
            return round(int(raw) / GIB, 2)
    if os.path.isfile("/proc/meminfo"):
        try:
            with open("/proc/meminfo", encoding="utf-8") as fh:
                for line in fh:
                    if line.startswith("MemTotal:"):
                        kb = int(line.split()[1])
                        return round((kb * 1024) / GIB, 2)
        except OSError:
            pass
    try:
        pages = os.sysconf("SC_PHYS_PAGES")
        psize = os.sysconf("SC_PAGE_SIZE")
        if pages > 0 and psize > 0:
            return round((pages * psize) / GIB, 2)
    except (AttributeError, ValueError, OSError):
        pass
    return 16.0


def _probe_apple_silicon() -> HardwareSpec | None:
    if platform.system() != "Darwin" or platform.machine().lower() not in ("arm64", "aarch64"):
        return None
    brand = _sysctl("machdep.cpu.brand_string") or "Apple Silicon"
    ram_gib = _host_ram_gib()
    wired_raw = _sysctl("iogpu.wired_limit_mb")
    wired_limit_gib: float | None = None
    if wired_raw.isdigit() and int(wired_raw) > 0:
        wired_limit_gib = round(int(wired_raw) / 1024.0, 2)
    bw = _apple_silicon_bandwidth(brand, ram_gib)
    return HardwareSpec(
        id="local-apple-silicon",
        name=f"{brand} ({ram_gib:.0f} GB Unified)",
        vram_gib=ram_gib,
        bw_gbs=bw,
        backend="metal",
        unified=True,
        wired_limit_gib=wired_limit_gib,
        system_ram_gib=ram_gib,
        gpu_count=1,
        probed=True,
    )


def _probe_nvidia() -> HardwareSpec | None:
    out = _run_cmd([
        "nvidia-smi",
        "--query-gpu=name,memory.total",
        "--format=csv,noheader,nounits",
    ])
    if not out:
        return None
    names: list[str] = []
    total_mib = 0.0
    bws: list[float] = []
    for line in out.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 2:
            names.append(parts[0])
            try:
                total_mib += float(parts[1])
            except ValueError:
                continue
            bws.append(_lookup_nvidia_bw(parts[0]))
    if not names or total_mib <= 0:
        return None
    vram_gib = round(total_mib / 1024.0, 2)
    count = len(names)
    label = f"{count}x {names[0]}" if count > 1 and len(set(names)) == 1 else ", ".join(names)
    bw = max(bws) if bws else 500.0
    return HardwareSpec(
        id="local-nvidia",
        name=f"{label} ({vram_gib:.0f} GB)",
        vram_gib=vram_gib,
        bw_gbs=bw,
        backend="cuda",
        unified=False,
        system_ram_gib=_host_ram_gib(),
        gpu_count=count,
        probed=True,
    )


def _probe_amd_rocm() -> HardwareSpec | None:
    amd_out = _run_cmd(["amd-smi", "static", "--asic", "--vram"])
    rocm_out = _run_cmd(["rocminfo"]) if not amd_out else ""
    combined = f"{amd_out}\n{rocm_out}".strip()
    if not combined:
        return None
    low = combined.lower()
    if "gfx1151" in low or "strix halo" in low or "radeon 8060s" in low:
        ram_gib = _host_ram_gib()
        return HardwareSpec(
            id="local-strix-halo",
            name=f"AMD Strix Halo gfx1151 ({ram_gib:.0f} GB Unified)",
            vram_gib=ram_gib,
            bw_gbs=256.0,
            backend="rocm",
            unified=True,
            system_ram_gib=ram_gib,
            gpu_count=1,
            probed=True,
        )
    vram_match = re.search(r"(\d+)\s*MB", combined, re.IGNORECASE)
    vram_gib = round(int(vram_match.group(1)) / 1024.0, 2) if vram_match else 24.0
    bw = 640.0
    gpu_name = "AMD ROCm GPU"
    for needle, val in AMD_BW_TABLE:
        if needle in low:
            bw = val
            gpu_name = f"AMD {needle.upper()}"
            break
    return HardwareSpec(
        id="local-rocm",
        name=f"{gpu_name} ({vram_gib:.0f} GB)",
        vram_gib=vram_gib,
        bw_gbs=bw,
        backend="rocm",
        unified=False,
        system_ram_gib=_host_ram_gib(),
        gpu_count=1,
        probed=True,
    )


def detect_hardware() -> HardwareSpec:
    """Auto-detect local GPU or unified memory hardware (Apple Silicon, NVIDIA, ROCm, CPU)."""
    for probe in (_probe_apple_silicon, _probe_nvidia, _probe_amd_rocm):
        hw = probe()
        if hw is not None:
            return hw
    ram_gib = _host_ram_gib()
    return HardwareSpec(
        id="local-cpu",
        name=f"CPU Only ({ram_gib:.0f} GB System RAM)",
        vram_gib=ram_gib,
        bw_gbs=50.0,
        backend="cpu",
        unified=True,
        system_ram_gib=ram_gib,
        gpu_count=0,
        probed=True,
    )


def resolve_hardware(
    *,
    gpu: str | None = None,
    vram_gib: float | None = None,
    bw_gbs: float | None = None,
    backend: str | None = None,
) -> HardwareSpec:
    """Resolve hardware from a named preset or live probe, applying CLI overrides."""
    if gpu:
        key = gpu.strip().lower()
        if key not in PRESETS:
            valid = ", ".join(sorted(PRESETS))
            raise ValueError(f"Unknown --gpu preset {gpu!r}. Valid presets: {valid}")
        base = PRESETS[key]
        hw = HardwareSpec(
            id=base.id,
            name=base.name,
            vram_gib=base.vram_gib,
            bw_gbs=base.bw_gbs,
            backend=base.backend,
            unified=base.unified,
            wired_limit_gib=base.wired_limit_gib,
            system_ram_gib=base.system_ram_gib,
            gpu_count=base.gpu_count,
            probed=False,
        )
    elif vram_gib is not None:
        be = (backend or "cuda").lower()
        unified = be in ("metal", "cpu")
        bw = bw_gbs if bw_gbs is not None else (273.0 if be == "metal" else (50.0 if be == "cpu" else 500.0))
        hw = HardwareSpec(
            id="custom",
            name=f"Custom {vram_gib:g} GB ({be.upper()})",
            vram_gib=float(vram_gib),
            bw_gbs=float(bw),
            backend=be,
            unified=unified,
            probed=False,
        )
    else:
        hw = detect_hardware()

    if vram_gib is not None:
        hw.vram_gib = float(vram_gib)
        hw.wired_limit_gib = None
    if bw_gbs is not None:
        hw.bw_gbs = float(bw_gbs)
    if backend is not None:
        hw.backend = backend.strip().lower()
        if hw.backend == "cuda":
            hw.unified = False
    return hw
