"""Hugging Face HTTP Range GGUF fetcher, multi-shard aggregator, and config.json fallback."""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

from .gguf_parser import (
    RANGE_WINDOWS,
    SHARD_RE,
    GGUFError,
    GGUFTruncatedError,
    InspectionResult,
    QuantVariant,
    has_core_arch_keys,
    infer_params_b_from_name,
    infer_quant_from_name,
    metadata_to_model_spec,
    parse_gguf_header_bytes,
    parse_local_gguf,
)
from .math_engine import ModelSpec

PREFERRED_QUANTS = ("Q4_K_M", "UD-Q4_K_XL", "IQ4_XS", "Q4_0", "Q5_K_M", "Q6_K", "Q8_0", "Q3_K_M")


def _http_headers(extra: dict[str, str] | None = None) -> dict[str, str]:
    headers = {"User-Agent": "gguf-fit/1.0.0"}
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if token:
        headers["Authorization"] = f"Bearer {token.strip()}"
    if extra:
        headers.update(extra)
    return headers


def _http_get_bytes(
    url: str, *, byte_range: tuple[int, int] | None = None, timeout: float = 15.0
) -> tuple[bytes, int]:
    extra = {"Range": f"bytes={byte_range[0]}-{byte_range[1]}"} if byte_range else None
    req = urllib.request.Request(url, headers=_http_headers(extra))
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = resp.read()
            total_size = 0
            cr = resp.headers.get("Content-Range", "")
            if "/" in cr:
                try:
                    total_size = int(cr.rsplit("/", 1)[1])
                except ValueError:
                    total_size = 0
            elif resp.headers.get("Content-Length"):
                try:
                    total_size = int(resp.headers["Content-Length"])
                except ValueError:
                    total_size = 0
            return body, total_size
    except urllib.error.HTTPError as exc:
        raise GGUFError(f"HTTP {exc.code} fetching {url}") from exc
    except urllib.error.URLError as exc:
        raise GGUFError(f"Network error fetching {url}: {exc.reason}") from exc


def _http_get_json(url: str, timeout: float = 15.0) -> tuple[Any, int]:
    raw, _ = _http_get_bytes(url, timeout=timeout)
    return json.loads(raw.decode("utf-8")), len(raw)


def fetch_remote_gguf_header(url: str, timeout: float = 15.0) -> tuple[dict[str, Any], int, int]:
    """Fetch and parse a remote GGUF header via incremental HTTP Range requests."""
    buf = bytearray()
    transferred = 0
    remote_total = 0
    last_partial: dict[str, Any] = {}

    for target_end in RANGE_WINDOWS:
        start = len(buf)
        if start >= target_end:
            continue
        chunk, total_size = _http_get_bytes(url, byte_range=(start, target_end - 1), timeout=timeout)
        if total_size > 0:
            remote_total = total_size
        transferred += len(chunk)
        buf.extend(chunk)
        try:
            meta = parse_gguf_header_bytes(buf)
            return meta, transferred, remote_total
        except GGUFTruncatedError as exc:
            last_partial = exc.partial_meta
            if has_core_arch_keys(last_partial) and (
                exc.truncated_key.startswith("tokenizer.") or len(buf) >= RANGE_WINDOWS[1]
            ):
                return last_partial, transferred, remote_total
            if (remote_total > 0 and len(buf) >= remote_total) or not chunk:
                break

    if has_core_arch_keys(last_partial):
        return last_partial, transferred, remote_total
    raise GGUFError(f"GGUF header exceeded {RANGE_WINDOWS[-1] // (1024 * 1024)} MiB range budget for {url}")


def group_gguf_files(tree_entries: list[dict[str, Any]]) -> list[QuantVariant]:
    """Group HF tree `.gguf` files (aggregating multi-shard sets, skipping mmproj)."""
    shards_by_stem: dict[str, list[tuple[int, int, str, int]]] = {}
    grouped: list[QuantVariant] = []

    for entry in tree_entries:
        if entry.get("type") not in (None, "file"):
            continue
        path = str(entry.get("path") or "")
        if not path.lower().endswith(".gguf"):
            continue
        fname = path.rsplit("/", 1)[-1]
        if "mmproj" in fname.lower():
            continue
        size = int((entry.get("lfs") or {}).get("size") or entry.get("size") or 0)
        m = SHARD_RE.match(fname)
        if m:
            stem = f"{path.rsplit('/', 1)[0]}/{m.group(1)}" if "/" in path else m.group(1)
            shards_by_stem.setdefault(stem, []).append((int(m.group(2)), int(m.group(3)), path, size))
        else:
            grouped.append(
                QuantVariant(infer_quant_from_name(fname), fname, path, size, 1, [path])
            )

    for stem, items in shards_by_stem.items():
        items.sort(key=lambda x: x[0])
        base = stem.rsplit("/", 1)[-1]
        grouped.append(
            QuantVariant(
                quant=infer_quant_from_name(base),
                filename=f"{base}.gguf",
                first_shard_path=items[0][2],
                total_bytes=sum(x[3] for x in items),
                shard_count=len(items),
                shards=[x[2] for x in items],
            )
        )

    grouped.sort(key=lambda v: (v.total_bytes, v.quant))
    return grouped


def select_quant_variant(variants: list[QuantVariant], requested: str | None = None) -> QuantVariant:
    if not variants:
        raise GGUFError("No GGUF variants available")
    if requested:
        req = requested.strip().upper()
        for v in variants:
            if v.quant.upper() == req or req in v.filename.upper():
                return v
    for pref in PREFERRED_QUANTS:
        for v in variants:
            if v.quant.upper() == pref:
                return v
    return variants[len(variants) // 2]


def _fallback_hf_config(
    repo_id: str, tree_entries: list[dict[str, Any]], quant: str | None, timeout: float
) -> InspectionResult:
    """Fallback to HF `config.json` + safetensors sizes when no GGUF files exist."""
    cfg, transferred = _http_get_json(f"https://huggingface.co/{repo_id}/resolve/main/config.json", timeout=timeout)
    tcfg = cfg.get("text_config") if isinstance(cfg.get("text_config"), dict) else cfg
    arch = str(tcfg.get("model_type") or (cfg.get("architectures") or ["llama"])[0]).lower()
    num_heads = int(tcfg.get("num_attention_heads") or tcfg.get("n_head") or 32)
    head_dim = int(tcfg.get("head_dim") or 0)

    sf_bytes = sum(
        int((e.get("lfs") or {}).get("size") or e.get("size") or 0)
        for e in tree_entries
        if str(e.get("path") or "").endswith(".safetensors")
    )
    if sf_bytes == 0 and any(e.get("path") == "model.safetensors.index.json" for e in tree_entries):
        idx, idx_b = _http_get_json(
            f"https://huggingface.co/{repo_id}/resolve/main/model.safetensors.index.json", timeout=timeout
        )
        transferred += idx_b
        sf_bytes = int((idx.get("metadata") or {}).get("total_size") or 0)

    params_b = (sf_bytes / 2.0 / 1e9) if sf_bytes > 0 else infer_params_b_from_name(repo_id)
    chosen_q = (quant or "Q4_K_M").upper()
    use_bytes = sf_bytes if chosen_q in ("BF16", "FP16", "F16") and sf_bytes > 0 else 0
    swa_ratio = 2 if "gemma2" in arch else (6 if "gemma3" in arch else None)

    model = ModelSpec(
        name=repo_id.split("/")[-1],
        arch=arch,
        num_layers=int(tcfg.get("num_hidden_layers") or tcfg.get("n_layer") or 32),
        hidden_size=int(tcfg.get("hidden_size") or tcfg.get("n_embd") or 4096),
        num_heads=num_heads,
        num_kv_heads=int(tcfg.get("num_key_value_heads") or num_heads),
        key_length=head_dim,
        value_length=head_dim,
        context_length=int(tcfg.get("max_position_embeddings") or 32768),
        sliding_window=int(tcfg.get("sliding_window") or 0),
        swa_full_ratio=swa_ratio,
        kv_lora_rank=int(tcfg.get("kv_lora_rank") or 0),
        qk_rope_head_dim=int(tcfg.get("qk_rope_head_dim") or 0),
        expert_count=int(tcfg.get("num_local_experts") or tcfg.get("n_routed_experts") or 0),
        expert_used_count=int(tcfg.get("num_experts_per_tok") or 0),
        quant=chosen_q,
        total_bytes=use_bytes,
        params_b=round(params_b, 2),
        source="hf_config_json",
        bytes_transferred=transferred,
        repo_id=repo_id,
    )
    return InspectionResult(model=model, variants=[], bytes_transferred=transferred)


def inspect_target(target: str, *, quant: str | None = None, timeout: float = 15.0) -> InspectionResult:
    """Inspect a local `.gguf` path, direct HF `.gguf` URL, or HF `owner/repo[:QUANT]`."""
    raw = target.strip()
    if Path(raw).expanduser().is_file():
        return parse_local_gguf(raw)

    if raw.startswith(("http://", "https://")):
        parsed = urllib.parse.urlparse(raw)
        if parsed.path.lower().endswith(".gguf"):
            resolve_url = raw.replace("/blob/", "/resolve/", 1)
            meta, transferred, remote_total = fetch_remote_gguf_header(resolve_url, timeout=timeout)
            fname = urllib.parse.unquote(parsed.path.rsplit("/", 1)[-1])
            parts = [p for p in parsed.path.split("/") if p]
            repo_id = f"{parts[0]}/{parts[1]}" if len(parts) >= 2 else ""
            model = metadata_to_model_spec(
                meta, name=fname, total_bytes=remote_total, quant_hint=quant or "",
                source="hf_gguf_range", bytes_transferred=transferred, file_path=fname, repo_id=repo_id,
            )
            variant = QuantVariant(model.quant, fname, fname, remote_total, 1, [fname])
            return InspectionResult(model, [variant], variant, transferred, len(meta))
        parts = [p for p in parsed.path.split("/") if p]
        if len(parts) >= 2 and "huggingface.co" in parsed.netloc:
            raw = f"{parts[0]}/{parts[1]}"
        else:
            raise GGUFError(f"Unsupported URL (expected Hugging Face repo or .gguf URL): {target}")

    repo_id = raw
    if ":" in raw:
        repo_id, inline_q = raw.split(":", 1)
        quant = quant or inline_q.strip()
    if "/" not in repo_id:
        raise GGUFError(f"Target not found locally and not a valid HF `owner/repo`: {target}")

    try:
        tree_entries, transferred = _http_get_json(
            f"https://huggingface.co/api/models/{repo_id}/tree/main?recursive=true", timeout=timeout
        )
    except GGUFError:
        tree_entries, transferred = _http_get_json(
            f"https://huggingface.co/api/models/{repo_id}/tree/main", timeout=timeout
        )

    variants = group_gguf_files(tree_entries if isinstance(tree_entries, list) else [])
    if not variants:
        res = _fallback_hf_config(repo_id, tree_entries, quant, timeout)
        res.bytes_transferred += transferred
        res.model.bytes_transferred = res.bytes_transferred
        return res

    chosen = select_quant_variant(variants, quant)
    quoted_path = urllib.parse.quote(chosen.first_shard_path, safe="/")
    meta, range_bytes, _ = fetch_remote_gguf_header(
        f"https://huggingface.co/{repo_id}/resolve/main/{quoted_path}", timeout=timeout
    )
    transferred += range_bytes
    model = metadata_to_model_spec(
        meta, name=repo_id.split("/")[-1], total_bytes=chosen.total_bytes, quant_hint=chosen.quant,
        source="hf_gguf_range", bytes_transferred=transferred, file_path=chosen.first_shard_path,
        shard_count=chosen.shard_count, repo_id=repo_id,
    )
    return InspectionResult(model, variants, chosen, transferred, len(meta))
