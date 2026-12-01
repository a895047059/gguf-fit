"""Tests for GGUF v2/v3 binary header parsing, fast-skip, Range fetching, and sharding."""

from __future__ import annotations

import json
import struct
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest

from gguf_fit.gguf_parser import (
    GGUFError,
    GGUFTruncatedError,
    fetch_remote_gguf_header,
    group_gguf_files,
    inspect_target,
    metadata_to_model_spec,
    parse_gguf_header_bytes,
    parse_local_gguf,
)


def _pack_str(text: str) -> bytes:
    raw = text.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def build_synthetic_gguf(
    kv_items: list[tuple[str, int, Any]],
    *,
    version: int = 3,
    tensor_count: int = 4,
    padding: int = 0,
) -> bytes:
    """Build a valid GGUF v2 or v3 binary header for unit tests."""
    out = bytearray()
    out += b"GGUF"
    out += struct.pack("<IQQ", version, tensor_count, len(kv_items))
    for key, vtype, val in kv_items:
        out += _pack_str(key)
        out += struct.pack("<I", vtype)
        if vtype == 4:  # UINT32
            out += struct.pack("<I", int(val))
        elif vtype == 5:  # INT32
            out += struct.pack("<i", int(val))
        elif vtype == 6:  # FLOAT32
            out += struct.pack("<f", float(val))
        elif vtype == 7:  # BOOL
            out += struct.pack("<?", bool(val))
        elif vtype == 8:  # STRING
            out += _pack_str(str(val))
        elif vtype == 9:  # ARRAY: (elem_type, list)
            elem_type, items = val
            out += struct.pack("<IQ", elem_type, len(items))
            if elem_type == 8:
                for item in items:
                    out += _pack_str(str(item))
            elif elem_type == 6:
                out += struct.pack(f"<{len(items)}f", *items)
            elif elem_type == 4:
                out += struct.pack(f"<{len(items)}I", *items)
            else:
                raise ValueError(f"Unsupported test array elem_type {elem_type}")
        elif vtype == 10:  # UINT64
            out += struct.pack("<Q", int(val))
        else:
            raise ValueError(f"Unsupported test vtype {vtype}")
    if padding > 0:
        out += b"\x00" * padding
    return bytes(out)


@pytest.mark.parametrize("version", [2, 3])
def test_parse_gguf_v2_and_v3_with_massive_tokenizer_fast_skip(version: int) -> None:
    tokens = [f"tok_{i}" for i in range(60_000)]
    scores = [0.5] * 60_000
    blob = build_synthetic_gguf(
        [
            ("general.architecture", 8, "qwen2"),
            ("general.name", 8, "Qwen2.5-Coder-7B"),
            ("general.file_type", 4, 15),  # Q4_K_M
            ("qwen2.block_count", 4, 28),
            ("qwen2.embedding_length", 4, 3584),
            ("qwen2.attention.head_count", 4, 28),
            ("qwen2.attention.head_count_kv", 4, 4),
            ("qwen2.context_length", 4, 131072),
            ("tokenizer.ggml.tokens", 9, (8, tokens)),
            ("tokenizer.ggml.scores", 9, (6, scores)),
            ("tokenizer.chat_template", 8, "{{ bos_token }}" * 200),
            ("qwen2.rope.freq_base", 6, 1000000.0),
        ],
        version=version,
    )
    meta = parse_gguf_header_bytes(blob)
    assert meta["_gguf_version"] == version
    assert meta["general.architecture"] == "qwen2"
    assert meta["qwen2.block_count"] == 28
    assert meta["qwen2.attention.head_count_kv"] == 4
    assert "tokenizer.ggml.tokens" not in meta
    assert "tokenizer.ggml.scores" not in meta
    assert abs(meta["qwen2.rope.freq_base"] - 1000000.0) < 1e-3

    spec = metadata_to_model_spec(meta, name="test", total_bytes=4_683_000_000)
    assert spec.arch == "qwen2"
    assert spec.num_layers == 28
    assert spec.num_heads == 28
    assert spec.num_kv_heads == 4
    assert spec.context_length == 131072
    assert spec.quant == "Q4_K_M"
    assert spec.attention_kind == "GQA"


def test_parse_mla_swa_and_moe_metadata() -> None:
    mla_blob = build_synthetic_gguf([
        ("general.architecture", 8, "deepseek2"),
        ("deepseek2.block_count", 4, 61),
        ("deepseek2.embedding_length", 4, 7168),
        ("deepseek2.attention.head_count", 4, 128),
        ("deepseek2.attention.head_count_kv", 4, 128),
        ("deepseek2.attention.kv_lora_rank", 4, 512),
        ("deepseek2.attention.qk_rope_head_dim", 4, 64),
        ("deepseek2.expert_count", 4, 256),
        ("deepseek2.expert_used_count", 4, 8),
        ("deepseek2.context_length", 4, 163840),
    ])
    meta = parse_gguf_header_bytes(mla_blob)
    spec = metadata_to_model_spec(meta, name="DeepSeek-V3-Q4_K_M")
    assert spec.attention_kind == "MLA"
    assert spec.kv_lora_rank == 512
    assert spec.qk_rope_head_dim == 64
    assert spec.is_moe is True
    assert spec.expert_count == 256
    assert spec.expert_used_count == 8

    swa_blob = build_synthetic_gguf([
        ("general.architecture", 8, "gemma3"),
        ("gemma3.block_count", 4, 48),
        ("gemma3.embedding_length", 4, 4608),
        ("gemma3.attention.head_count", 4, 32),
        ("gemma3.attention.head_count_kv", 4, 16),
        ("gemma3.attention.key_length", 4, 128),
        ("gemma3.attention.value_length", 4, 128),
        ("gemma3.attention.sliding_window", 4, 1024),
        ("gemma3.context_length", 4, 131072),
    ])
    swa_spec = metadata_to_model_spec(parse_gguf_header_bytes(swa_blob), name="Gemma-3-27B")
    assert swa_spec.attention_kind == "SWA"
    assert swa_spec.sliding_window == 1024
    assert swa_spec.swa_full_ratio == 6
    assert swa_spec.key_length == 128


def test_array_head_count_kv_and_invalid_headers() -> None:
    blob = build_synthetic_gguf([
        ("general.architecture", 8, "nemotron"),
        ("nemotron.block_count", 4, 4),
        ("nemotron.embedding_length", 4, 2048),
        ("nemotron.attention.head_count", 4, 16),
        ("nemotron.attention.head_count_kv", 9, (4, [4, 4, 8, 8])),
    ])
    spec = metadata_to_model_spec(parse_gguf_header_bytes(blob), name="nemotron")
    assert spec.num_kv_heads == 6

    with pytest.raises(GGUFError, match="Invalid GGUF magic"):
        parse_gguf_header_bytes(b"NOPE" + b"\x00" * 32)

    with pytest.raises(GGUFError, match="Unsupported GGUF version"):
        parse_gguf_header_bytes(b"GGUF" + struct.pack("<IQQ", 99, 0, 0))

    with pytest.raises(GGUFTruncatedError):
        parse_gguf_header_bytes(b"GGUF" + struct.pack("<I", 3))


def test_adaptive_http_range_expansion_and_delta_reads() -> None:
    # Put a 400 KiB tokenizer before the architecture keys to force Range expansion from 256 KiB -> 1 MiB
    tokens = ["x" * 20] * 15_000  # ~420 KiB
    blob = build_synthetic_gguf([
        ("tokenizer.ggml.tokens", 9, (8, tokens)),
        ("general.architecture", 8, "llama"),
        ("llama.block_count", 4, 32),
        ("llama.embedding_length", 4, 4096),
        ("llama.attention.head_count", 4, 32),
        ("llama.attention.head_count_kv", 4, 8),
        ("llama.context_length", 4, 131072),
    ], padding=50_000)

    ranges_requested: list[tuple[int, int]] = []

    def fake_get_bytes(url: str, *, byte_range: tuple[int, int] | None = None, timeout: float = 15.0):
        assert byte_range is not None
        ranges_requested.append(byte_range)
        s, e = byte_range
        return blob[s : e + 1], len(blob)

    with patch("gguf_fit.hf_client._http_get_bytes", side_effect=fake_get_bytes):
        meta, transferred, total_size = fetch_remote_gguf_header("https://huggingface.co/test/m/resolve/main/m.gguf")

    assert meta["llama.block_count"] == 32
    assert total_size == len(blob)
    assert len(ranges_requested) == 2
    assert ranges_requested[0] == (0, 262_143)
    assert ranges_requested[1] == (262_144, 1_048_575)
    assert transferred == len(blob)  # Delta fetch never re-downloads chunk 0!


def test_group_multi_shard_and_skip_mmproj() -> None:
    tree = [
        {"type": "file", "path": "mmproj-BF16.gguf", "size": 900_000_000},
        {"type": "file", "path": "Model-Q4_K_M.gguf", "size": 4_500_000_000},
        {"type": "file", "path": "BF16/Model-BF16-00001-of-00002.gguf", "lfs": {"size": 10_000_000_000}},
        {"type": "file", "path": "BF16/Model-BF16-00002-of-00002.gguf", "lfs": {"size": 9_500_000_000}},
    ]
    variants = group_gguf_files(tree)
    assert len(variants) == 2
    assert all("mmproj" not in v.filename.lower() for v in variants)
    q4 = next(v for v in variants if v.quant == "Q4_K_M")
    bf16 = next(v for v in variants if v.quant == "BF16")
    assert q4.shard_count == 1
    assert bf16.shard_count == 2
    assert bf16.total_bytes == 19_500_000_000
    assert bf16.first_shard_path == "BF16/Model-BF16-00001-of-00002.gguf"


def test_local_multishard_file_inspection(tmp_path: Path) -> None:
    header = build_synthetic_gguf([
        ("general.architecture", 8, "llama"),
        ("llama.block_count", 4, 40),
        ("llama.embedding_length", 4, 5120),
        ("llama.attention.head_count", 4, 40),
        ("llama.attention.head_count_kv", 4, 8),
        ("llama.context_length", 4, 65536),
    ], padding=1024)
    s1 = tmp_path / "Coder-14B-Q4_K_M-00001-of-00002.gguf"
    s2 = tmp_path / "Coder-14B-Q4_K_M-00002-of-00002.gguf"
    s1.write_bytes(header)
    s2.write_bytes(b"\x00" * 4096)

    insp = parse_local_gguf(s2)  # Passing shard 2 still reads header from shard 1!
    assert insp.model.shard_count == 2
    assert insp.model.total_bytes == len(header) + 4096
    assert insp.model.num_layers == 40
    assert insp.model.quant == "Q4_K_M"


def test_hf_config_json_fallback() -> None:
    tree = [
        {"type": "file", "path": "config.json", "size": 900},
        {"type": "file", "path": "model.safetensors.index.json", "size": 1200},
    ]
    cfg = {
        "model_type": "qwen2",
        "num_hidden_layers": 64,
        "hidden_size": 5120,
        "num_attention_heads": 40,
        "num_key_value_heads": 8,
        "max_position_embeddings": 131072,
    }
    idx = {"metadata": {"total_size": 65_500_000_000}}

    def fake_get_json(url: str, timeout: float = 15.0):
        if "tree/main" in url:
            return tree, 300
        if url.endswith("config.json"):
            return cfg, len(json.dumps(cfg))
        if url.endswith("model.safetensors.index.json"):
            return idx, len(json.dumps(idx))
        raise AssertionError(f"Unexpected URL {url}")

    with patch("gguf_fit.hf_client._http_get_json", side_effect=fake_get_json):
        insp = inspect_target("Qwen/Qwen2.5-Coder-32B-Instruct", quant="Q4_K_M")

    assert insp.model.source == "hf_config_json"
    assert insp.model.num_layers == 64
    assert insp.model.num_kv_heads == 8
    assert abs(insp.model.params_b - 32.75) < 0.05
