"""gguf-fit: Zero-download GGUF VRAM fit, KV-cache, and local LLM runtime toolkit."""

from .hardware import PRESETS, HardwareSpec, detect_hardware, resolve_hardware
from .math_engine import BPP, EFF, GIB, KV_BYTES, FitResult, ModelSpec, compute_fit

__version__ = "1.0.0"

__all__ = [
    "__version__",
    "BPP",
    "EFF",
    "GIB",
    "KV_BYTES",
    "PRESETS",
    "FitResult",
    "HardwareSpec",
    "ModelSpec",
    "compute_fit",
    "detect_hardware",
    "resolve_hardware",
]
