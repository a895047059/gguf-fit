"""Zero-download GGUF v2/v3 binary header parser and local `.gguf` inspector.

Fast-skips massive `tokenizer.*` arrays by byte length without decoding 150k+
vocab strings. Remote Hugging Face Range inspection lives in `hf_client.py` and
is re-exported here for convenience.
"""

from __future__ import annotations

import re
import struct
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .math_engine import ModelSpec

GGUF_MAGIC = b"GGUF"
RANGE_WINDOWS = (262_144, 1_048_576, 2_097_152, 4_194_304)

# GGUF value type IDs -> (struct format, byte size); 8=STRING, 9=ARRAY handled separately
SCALAR_FMT: dict[int, tuple[str, int]] = {
    0: ("B", 1), 1: ("b", 1), 2: ("H", 2), 3: ("h", 2),
    4: ("I", 4), 5: ("i", 4), 6: ("f", 4), 7: ("?", 1),
    10: ("Q", 8), 11: ("q", 8), 12: ("d", 8),
}

FILE_TYPE_MAP: dict[int, str] = {
    0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 7: "Q8_0", 8: "Q5_0", 9: "Q5_1",
    10: "Q2_K", 11: "Q3_K_S", 12: "Q3_K_M", 13: "Q3_K_L", 14: "Q4_K_S",
    15: "Q4_K_M", 16: "Q5_K_S", 17: "Q5_K_M", 18: "Q6_K", 19: "IQ2_XXS",
    20: "IQ2_XS", 21: "Q2_K_S", 22: "IQ3_XS", 23: "IQ3_XXS", 24: "IQ1_S",
    25: "IQ4_NL", 26: "IQ3_S", 27: "IQ3_M", 28: "IQ2_S", 29: "IQ2_M",
    30: "IQ4_XS", 31: "IQ1_M", 32: "BF16",
}

SHARD_RE = re.compile(r"^(.+?)-(\d{5})-of-(\d{5})\.gguf$", re.IGNORECASE)
QUANT_RE = re.compile(
    r"(?:^|[-_.])((?:UD-)?(?:IQ[1-4]_(?:XXS|XS|S|M|NL)|Q[2-8]_(?:K_(?:XL|L|M|S)|K|0|1)|BF16|FP16|F16|F32))(?:$|[-_.])",
    re.IGNORECASE,
)
PARAMS_RE = re.compile(r"(?:^|[-_/])(\d+(?:\.\d+)?)\s*[bB](?:$|[-_/.])")


class GGUFError(Exception):
    """Base error for GGUF parsing or remote inspection."""


class GGUFTruncatedError(GGUFError):
    """Raised when the buffered prefix ends mid-header."""

    def __init__(
        self,
        needed: int,
        partial_meta: dict[str, Any] | None = None,
        truncated_key: str = "",
    ) -> None:
        super().__init__(f"GGUF header truncated (need >= {needed} bytes)")
        self.needed = needed
        self.partial_meta = partial_meta or {}
        self.truncated_key = truncated_key


@dataclass(slots=True)
class QuantVariant:
    """Logical quantization entry (single file or aggregated multi-shard group)."""

    quant: str
    filename: str
    first_shard_path: str
    total_bytes: int
    shard_count: int = 1
    shards: list[str] = field(default_factory=list)


@dataclass(slots=True)
class InspectionResult:
    """Full inspection outcome for a local GGUF file or Hugging Face repository."""

    model: ModelSpec
    variants: list[QuantVariant] = field(default_factory=list)
    selected_variant: QuantVariant | None = None
    bytes_transferred: int = 0
    metadata_keys_read: int = 0


def _skip_value(buf: memoryview, offset: int, vtype: int, endian: str, depth: int = 0) -> int:
    """Advance offset past a GGUF value without decoding strings or building lists."""
    if depth > 8:
        raise GGUFError("Excessive GGUF array nesting")
    n = len(buf)
    if vtype in SCALAR_FMT:
        end = offset + SCALAR_FMT[vtype][1]
        if end > n:
            raise GGUFTruncatedError(end)
        return end
    if vtype == 8:
        if offset + 8 > n:
            raise GGUFTruncatedError(offset + 8)
        slen = struct.unpack_from(f"{endian}Q", buf, offset)[0]
        end = offset + 8 + slen
        if end > n:
            raise GGUFTruncatedError(end)
        return end
    if vtype == 9:
        if offset + 12 > n:
            raise GGUFTruncatedError(offset + 12)
        elem_type, count = struct.unpack_from(f"{endian}IQ", buf, offset)
        offset += 12
        if elem_type in SCALAR_FMT:
            end = offset + count * SCALAR_FMT[elem_type][1]
            if end > n:
                raise GGUFTruncatedError(end)
            return end
        if elem_type == 8:
            for _ in range(count):
                if offset + 8 > n:
                    raise GGUFTruncatedError(offset + 8)
                slen = struct.unpack_from(f"{endian}Q", buf, offset)[0]
                offset += 8 + slen
                if offset > n:
                    raise GGUFTruncatedError(offset)
            return offset
        for _ in range(count):
            offset = _skip_value(buf, offset, elem_type, endian, depth + 1)
        return offset
    raise GGUFError(f"Unknown GGUF value type: {vtype}")


def _read_value(buf: memoryview, offset: int, vtype: int, endian: str, depth: int = 0) -> tuple[Any, int]:
    """Decode a GGUF metadata value from buf at offset."""
    if depth > 8:
        raise GGUFError("Excessive GGUF array nesting")
    n = len(buf)
    if vtype in SCALAR_FMT:
        fmt, size = SCALAR_FMT[vtype]
        if offset + size > n:
            raise GGUFTruncatedError(offset + size)
        return struct.unpack_from(f"{endian}{fmt}", buf, offset)[0], offset + size
    if vtype == 8:
        if offset + 8 > n:
            raise GGUFTruncatedError(offset + 8)
        slen = struct.unpack_from(f"{endian}Q", buf, offset)[0]
        end = offset + 8 + slen
        if end > n:
            raise GGUFTruncatedError(end)
        return bytes(buf[offset + 8 : end]).decode("utf-8", errors="replace"), end
    if vtype == 9:
        if offset + 12 > n:
            raise GGUFTruncatedError(offset + 12)
        elem_type, count = struct.unpack_from(f"{endian}IQ", buf, offset)
        if count > 512:
            return None, _skip_value(buf, offset, 9, endian, depth)
        offset += 12
        out = []
        for _ in range(count):
            val, offset = _read_value(buf, offset, elem_type, endian, depth + 1)
            out.append(val)
        return out, offset
    raise GGUFError(f"Unknown GGUF value type: {vtype}")


def parse_gguf_header_bytes(data: bytes | bytearray | memoryview) -> dict[str, Any]:
    """Parse GGUF v2/v3 metadata header from bytes, fast-skipping tokenizer arrays."""
    buf = memoryview(data)
    if len(buf) < 24:
        raise GGUFTruncatedError(24)
    if bytes(buf[:4]) != GGUF_MAGIC:
        raise GGUFError(f"Invalid GGUF magic: {bytes(buf[:4])!r}")

    version = struct.unpack_from("<I", buf, 4)[0]
    endian = "<"
    if version in (0x02000000, 0x03000000):
        endian = ">"
        version = struct.unpack_from(">I", buf, 4)[0]
    if version not in (2, 3):
        raise GGUFError(f"Unsupported GGUF version: {version} (expected 2 or 3)")

    tensor_count, kv_count = struct.unpack_from(f"{endian}QQ", buf, 8)
    offset = 24
    meta: dict[str, Any] = {
        "_gguf_version": version,
        "_tensor_count": tensor_count,
        "_kv_count": kv_count,
    }

    for _ in range(kv_count):
        if offset + 8 > len(buf):
            raise GGUFTruncatedError(offset + 8, meta)
        klen = struct.unpack_from(f"{endian}Q", buf, offset)[0]
        key_end = offset + 8 + klen
        if key_end + 4 > len(buf):
            raise GGUFTruncatedError(key_end + 4, meta)
        key = bytes(buf[offset + 8 : key_end]).decode("utf-8", errors="replace")
        vtype = struct.unpack_from(f"{endian}I", buf, key_end)[0]
        val_offset = key_end + 4

        try:
            if key.startswith("tokenizer."):
                offset = _skip_value(buf, val_offset, vtype, endian)
            else:
                val, offset = _read_value(buf, val_offset, vtype, endian)
                if val is not None:
                    meta[key] = val
        except GGUFTruncatedError as exc:
            exc.partial_meta = meta
            exc.truncated_key = key
            raise

    return meta


def has_core_arch_keys(meta: dict[str, Any]) -> bool:
    arch = meta.get("general.architecture")
    if not isinstance(arch, str) or not arch:
        return False
    return all(
        k in meta
        for k in (f"{arch}.block_count", f"{arch}.embedding_length", f"{arch}.attention.head_count")
    )


def _as_int_or_avg(val: Any, default: int = 0) -> int:
    if isinstance(val, (int, float)):
        return int(val)
    if isinstance(val, (list, tuple)) and val:
        nums = [float(x) for x in val if isinstance(x, (int, float)) and x > 0]
        if nums:
            return max(1, int(round(sum(nums) / len(nums))))
    return default


def infer_quant_from_name(name: str, fallback_file_type: int | None = None) -> str:
    m = QUANT_RE.search(name or "")
    if m:
        raw = m.group(1).upper()
        return "FP16" if raw == "F16" else raw
    if fallback_file_type is not None and fallback_file_type in FILE_TYPE_MAP:
        q = FILE_TYPE_MAP[fallback_file_type]
        return "FP16" if q == "F16" else q
    return "Q4_K_M"


def infer_params_b_from_name(name: str) -> float:
    m = PARAMS_RE.search(name or "")
    if m:
        try:
            return float(m.group(1))
        except ValueError:
            return 0.0
    return 0.0


def metadata_to_model_spec(
    meta: dict[str, Any],
    *,
    name: str,
    total_bytes: int = 0,
    quant_hint: str = "",
    source: str = "gguf",
    bytes_transferred: int = 0,
    file_path: str = "",
    shard_count: int = 1,
    repo_id: str = "",
) -> ModelSpec:
    """Convert raw parsed GGUF KV metadata into a canonical `ModelSpec`."""
    arch = str(meta.get("general.architecture") or "llama")
    num_heads = _as_int_or_avg(meta.get(f"{arch}.attention.head_count"), 32)
    kv_lora_rank = _as_int_or_avg(meta.get(f"{arch}.attention.kv_lora_rank"), 0)
    qk_rope_dim = (
        _as_int_or_avg(meta.get(f"{arch}.attention.qk_rope_head_dim") or meta.get(f"{arch}.rope.dimension_count"), 0)
        if kv_lora_rank > 0
        else 0
    )
    ft = meta.get("general.file_type")
    quant = quant_hint or infer_quant_from_name(file_path or name, int(ft) if isinstance(ft, int) else None)
    params_b = infer_params_b_from_name(str(meta.get("general.size_label") or "")) or infer_params_b_from_name(name)
    arch_low = arch.lower()
    swa_ratio = 2 if "gemma2" in arch_low else (6 if "gemma3" in arch_low else None)

    return ModelSpec(
        name=str(meta.get("general.name") or name),
        arch=arch,
        num_layers=_as_int_or_avg(meta.get(f"{arch}.block_count"), 32),
        hidden_size=_as_int_or_avg(meta.get(f"{arch}.embedding_length"), 4096),
        num_heads=num_heads,
        num_kv_heads=_as_int_or_avg(meta.get(f"{arch}.attention.head_count_kv"), num_heads),
        key_length=_as_int_or_avg(meta.get(f"{arch}.attention.key_length"), 0),
        value_length=_as_int_or_avg(meta.get(f"{arch}.attention.value_length"), 0),
        context_length=_as_int_or_avg(meta.get(f"{arch}.context_length"), 32768),
        sliding_window=_as_int_or_avg(meta.get(f"{arch}.attention.sliding_window"), 0),
        swa_full_ratio=swa_ratio,
        kv_lora_rank=kv_lora_rank,
        qk_rope_head_dim=qk_rope_dim,
        expert_count=_as_int_or_avg(meta.get(f"{arch}.expert_count"), 0),
        expert_used_count=_as_int_or_avg(meta.get(f"{arch}.expert_used_count"), 0),
        quant=quant,
        total_bytes=total_bytes,
        params_b=params_b,
        source=source,
        bytes_transferred=bytes_transferred,
        file_path=file_path,
        shard_count=shard_count,
        repo_id=repo_id,
    )


def parse_local_gguf(path: str | Path) -> InspectionResult:
    """Parse a local `.gguf` file (aggregating sibling shards if multi-shard)."""
    p = Path(path).expanduser().resolve()
    if not p.is_file():
        raise GGUFError(f"Local file not found: {p}")

    shards = [p]
    m = SHARD_RE.match(p.name)
    if m:
        stem, total_shards = m.group(1), int(m.group(3))
        found = sorted(p.parent.glob(f"{stem}-*-of-{total_shards:05d}.gguf"))
        if found:
            shards = found

    first_shard = shards[0]
    total_bytes = sum(s.stat().st_size for s in shards)
    buf = bytearray()
    meta: dict[str, Any] = {}
    with first_shard.open("rb") as fh:
        for target_end in RANGE_WINDOWS:
            need = target_end - len(buf)
            if need <= 0:
                continue
            chunk = fh.read(need)
            buf.extend(chunk)
            try:
                meta = parse_gguf_header_bytes(buf)
                break
            except GGUFTruncatedError as exc:
                meta = exc.partial_meta
                if not chunk or (
                    has_core_arch_keys(meta)
                    and (exc.truncated_key.startswith("tokenizer.") or len(buf) >= RANGE_WINDOWS[1])
                ):
                    break

    if not has_core_arch_keys(meta):
        raise GGUFError(f"Could not extract GGUF architecture metadata from {first_shard}")

    model = metadata_to_model_spec(
        meta,
        name=p.stem,
        total_bytes=total_bytes,
        source="local_gguf",
        bytes_transferred=len(buf),
        file_path=str(first_shard),
        shard_count=len(shards),
    )
    variant = QuantVariant(
        quant=model.quant,
        filename=p.name,
        first_shard_path=str(first_shard),
        total_bytes=total_bytes,
        shard_count=len(shards),
        shards=[str(s) for s in shards],
    )
    return InspectionResult(model, [variant], variant, len(buf), len(meta))


from .hf_client import (  # noqa: E402, F401
    fetch_remote_gguf_header,
    group_gguf_files,
    inspect_target,
    select_quant_variant,
)
