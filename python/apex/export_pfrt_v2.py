#!/usr/bin/env python3
"""Bit-Exact `.pfrt` v2 Binary Exporter, Loader & Strict Parity Auditor (v2.5).

Maintainer: l4rp7

Implements Section 1 and Section 2 of `CONTRACT_APEX_V2.md` bit-for-bit, plus
optional v2.5 frontier tensor export (`DTR-1%`, `xHC-Flash`/`Block AttnRes`,
`L-PRM`, `InfiLoop` anchor) using ONLY the 6 canonical `.pfrt` v2 dtypes so the
binary header and payload remain 100% compatible with Rust `pfrt_v2_io.rs`:
  - Fixed 16-byte preamble: `magic = b"PFRT\\x02\\x00\\x00\\x00"` + `header_json_len (u64 LE)`
  - UTF-8 JSON header (`format_version = 2`, `arch = "pfrt_apex_v2"`, `config`, `tensors`)
  - Zero-padded to `payload_start = align_up_64(16 + header_json_len)`
  - 64-byte aligned tensor payloads for all 6 canonical dtypes:
      * `BITCOS`  (1.485-bit Bitmap + Compacted Sign Stream, arXiv:2609.16338)
      * `I2_S`    (BitNet 128-weight interleaved 2-bit ternary; also packs DTR-1% `dtr_q2`)
      * `BIT1`    (1-bit packed SC-CBB sign atoms, `1 = -1.0`, `0 = +1.0`)
      * `Q4_G256` (Symmetric INT4 group-256 biased `+8`)
      * `Q6_G256` (Symmetric INT6 group-256 packed 6-bit biased `+32`, 6.125 bpw)
      * `F32`     (Raw IEEE-754 little-endian float32)

Pure NumPy + stdlib (zero JAX/PyTorch requirement on VM), while seamlessly
accepting JAX/NumPy weight dicts via `np.asarray` and optionally delegating to
`apex.quant_ops` / `apex.config` / `apex.apex_v25_frontier` when present.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import math
import os
import struct
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

# Ensure sibling imports work whether invoked as package module or standalone script
_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

# Optional integration with sibling modules if present
try:
    from . import config as _apex_config_mod  # type: ignore
except Exception:
    _apex_config_mod = None

try:
    from . import quant_ops as _apex_quant_ops_mod  # type: ignore
except Exception:
    _apex_quant_ops_mod = None

try:
    from . import apex_v25_frontier as _apex_v25_mod  # type: ignore
except Exception:
    try:
        import apex_v25_frontier as _apex_v25_mod  # type: ignore
    except Exception:
        _apex_v25_mod = None


# ============================================================================
# Constants & Model Configs (Exact CONTRACT_APEX_V2.md Section 1 + v2.5)
# ============================================================================

PFRT_V2_MAGIC = b"PFRT\x02\x00\x00\x00"
PREAMBLE_SIZE = 16
ALIGN_BYTES = 64
VALID_DTYPES = ("BITCOS", "I2_S", "BIT1", "Q4_G256", "Q6_G256", "F32")

_V25_LINEAR_PROJS: Tuple[str, ...] = (
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.v_proj",
    "self_attn.o_proj",
    "mlp.gate_proj",
    "mlp.up_proj",
    "mlp.down_proj",
)


def align_up_64(n: int) -> int:
    """Round byte offset up to the nearest 64-byte alignment boundary."""
    return (n + (ALIGN_BYTES - 1)) & ~(ALIGN_BYTES - 1)


@dataclasses.dataclass
class ApexConfig:
    """PFR-T-Apex-3B / TinyApexSmoke configuration matching CONTRACT_APEX_V2.md + v2.5."""

    arch: str = "pfrt_apex_v2"
    base_model_id: str = "Nanbeige/Nanbeige4.3-3B"
    hidden_size: int = 3072
    intermediate_size: int = 10752
    num_hidden_layers: int = 22
    num_attention_heads: int = 48
    num_key_value_heads: int = 8
    head_dim: int = 128
    vocab_size: int = 166144
    hot_vocab_size: int = 16384
    max_position_embeddings: int = 524288
    rope_theta: float = 120000000.0
    num_loops_base: int = 2
    max_loops: int = 16
    arloop_window: int = 4
    sccbb_n_atoms: int = 20
    atlas_dim: int = 512
    boundary_guard_int4: bool = False
    ft_lmh_entropy_threshold: float = 0.65
    residual_kv_bits: int = 2
    # v2.5 frontier fields (ignored safely by older parsers)
    enable_dtr_1pct: bool = True
    dtr_salient_fraction: float = 0.01
    enable_xhc_flash: bool = True
    xhc_n_streams: int = 16
    xhc_k_active: int = 4
    enable_infiloop_anchor: bool = True
    infiloop_anchor_beta: float = 0.08
    enable_l_prm: bool = True
    l_prm_hidden: int = 160

    @property
    def q_dim(self) -> int:
        return self.num_attention_heads * self.head_dim

    @property
    def kv_dim(self) -> int:
        return self.num_key_value_heads * self.head_dim

    @property
    def cold_vocab_size(self) -> int:
        return self.vocab_size - self.hot_vocab_size

    def dtr_salient_cols_for_dim(self, in_features: int, align_cols: int = 32) -> int:
        raw = max(align_cols, int(round((in_features * self.dtr_salient_fraction) / align_cols)) * align_cols)
        return min(in_features, raw)

    def to_dict(self) -> Dict[str, Any]:
        return dataclasses.asdict(self)

    @classmethod
    def from_any(cls, cfg: Any) -> "ApexConfig":
        if isinstance(cfg, cls):
            return cfg
        if dataclasses.is_dataclass(cfg):
            raw = dataclasses.asdict(cfg)
        elif isinstance(cfg, Mapping):
            raw = dict(cfg)
        else:
            raw = {f.name: getattr(cfg, f.name) for f in dataclasses.fields(cls) if hasattr(cfg, f.name)}
        valid_fields = {f.name for f in dataclasses.fields(cls)}
        filtered = {k: v for k, v in raw.items() if k in valid_fields}
        return cls(**filtered)


def Apex3BConfig(**overrides: Any) -> ApexConfig:
    """Exact Nanbeige4.3-3B geometry (~4.188B neural params)."""
    base = ApexConfig()
    if overrides:
        return dataclasses.replace(base, **overrides)
    return base


def TinyApexSmokeConfig(**overrides: Any) -> ApexConfig:
    """Deterministic fast VM & cross-language parity smoke configuration."""
    base = ApexConfig(
        arch="pfrt_apex_v2",
        base_model_id="tiny_apex_smoke",
        hidden_size=256,
        intermediate_size=512,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=64,
        vocab_size=512,
        hot_vocab_size=128,
        max_position_embeddings=2048,
        rope_theta=10000.0,
        num_loops_base=2,
        max_loops=8,
        arloop_window=4,
        sccbb_n_atoms=20,
        atlas_dim=128,
        boundary_guard_int4=False,
        ft_lmh_entropy_threshold=0.65,
        residual_kv_bits=2,
    )
    if overrides:
        return dataclasses.replace(base, **overrides)
    return base


# ============================================================================
# Section 2.1 Bit-Exact Quantization & Packing Codecs (All 6 Dtypes)
# ============================================================================


def pack_f32(arr: np.ndarray) -> Tuple[bytes, float, int, Dict[str, Any]]:
    """Pack raw little-endian IEEE-754 float32."""
    a = np.ascontiguousarray(arr, dtype="<f4")
    return a.tobytes(), 1.0, 0, {}


def unpack_f32(raw: bytes, shape: Sequence[int]) -> np.ndarray:
    """Unpack raw little-endian float32 bytes."""
    arr = np.frombuffer(raw, dtype="<f4")
    return arr.reshape(tuple(shape)).astype(np.float32, copy=True)


def pack_i2_s(
    weight: np.ndarray,
    fixed_scale: Optional[float] = None,
) -> Tuple[bytes, float, int, Dict[str, Any]]:
    """Pack 2D float32 weight into BitNet 128-weight interleaved `I2_S`.

    Contract Section 2.1 #1:
      - `cols % 128 == 0`
      - Trit mapping: `-1 -> 0`, `0 -> 1`, `+1 -> 2`
      - Byte `j` (`0..32`) packs `[w[j], w[j+32], w[j+64], w[j+96]]` into bits `[7:6, 5:4, 3:2, 1:0]`.
      - Dequantization: `w_fp32 = (code - 1) * tensor.scale`.

    When `fixed_scale` is provided (e.g. `1.0` for pure `{-1, 0, +1}` DTR-1%
    residual trits), quantizes with that exact scale so trits round-trip bit-exact.
    """
    w = np.ascontiguousarray(weight, dtype=np.float32)
    if w.ndim != 2:
        raise ValueError(f"I2_S requires 2D weight, got shape {w.shape}")
    rows, cols = w.shape
    if cols % 128 != 0:
        raise ValueError(f"I2_S requires cols % 128 == 0, got cols={cols}")

    if fixed_scale is not None:
        scale = float(fixed_scale)
    else:
        scale = float(np.mean(np.abs(w)))
    if scale < 1e-8:
        scale = 1e-8
    q = np.clip(np.round(w / scale), -1.0, 1.0).astype(np.int8)
    nnz = int(np.count_nonzero(q))
    codes = (q + 1).astype(np.uint8)  # {-1,0,+1} -> {0,1,2}

    blocks = codes.reshape(rows, cols // 128, 4, 32)
    packed = (
        (blocks[:, :, 0, :] << 6)
        | (blocks[:, :, 1, :] << 4)
        | (blocks[:, :, 2, :] << 2)
        | blocks[:, :, 3, :]
    ).astype(np.uint8)
    raw = np.ascontiguousarray(packed).tobytes()
    meta = {
        "nnz": nnz,
        "sparsity": float(1.0 - nnz / max(1, w.size)),
        "bpw": float(len(raw) * 8.0 / max(1, w.size)),
    }
    return raw, scale, 128, meta


def unpack_i2_s(raw: bytes, shape: Sequence[int], scale: float) -> np.ndarray:
    """Unpack BitNet `I2_S` payload back to float32."""
    rows, cols = int(shape[0]), int(shape[1])
    if cols % 128 != 0:
        raise ValueError(f"I2_S requires cols % 128 == 0, got cols={cols}")
    expected_bytes = rows * (cols // 4)
    if len(raw) != expected_bytes:
        raise ValueError(f"I2_S nbytes mismatch: got {len(raw)}, expected {expected_bytes}")

    packed = np.frombuffer(raw, dtype=np.uint8).reshape(rows, cols // 128, 32)
    c0 = (packed >> 6) & 0x03
    c1 = (packed >> 4) & 0x03
    c2 = (packed >> 2) & 0x03
    c3 = packed & 0x03
    codes = np.stack([c0, c1, c2, c3], axis=2).reshape(rows, cols)
    return (codes.astype(np.float32) - 1.0) * np.float32(scale)


def pack_bitcos(weight: np.ndarray) -> Tuple[bytes, float, int, Dict[str, Any]]:
    """Pack 2D float32 weight into `BITCOS` (1.485-bit Bitmap + Compacted Sign Stream).

    Contract Section 2.1 #2:
      - `cols % 128 == 0`
      - Payload layout:
          1. `row_offsets: [u64; rows + 1]` (byte offsets into packed row stream)
          2. `row_scales:  [f32; rows]` (per-row absmean scale)
          3. `row_stream`: for each row `r`, for each 128-weight block `b`:
               - `presence_bitmap`: 16 bytes (`[u64; 2]` LE, bit `i` = `1` iff `q[i] != 0`)
               - `sign_bytes`: `ceil(popcount(presence_bitmap) / 8)` bytes, LSB-first,
                 `1` = `+1`, `0` = `-1` in ascending index order.
    """
    w = np.ascontiguousarray(weight, dtype=np.float32)
    if w.ndim != 2:
        raise ValueError(f"BITCOS requires 2D weight, got shape {w.shape}")
    rows, cols = w.shape
    if cols % 128 != 0:
        raise ValueError(f"BITCOS requires cols % 128 == 0, got cols={cols}")

    n_blocks = cols // 128
    row_scales = np.mean(np.abs(w), axis=1).astype("<f4")
    row_scales = np.maximum(row_scales, np.float32(1e-8))
    q = np.clip(np.round(w / row_scales[:, np.newaxis]), -1.0, 1.0).astype(np.int8)

    q_blocks = q.reshape(rows, n_blocks, 128)
    presence = (q_blocks != 0).astype(np.uint8)
    bitmaps = np.packbits(presence, axis=2, bitorder="little")  # (rows, n_blocks, 16)

    row_offsets = np.zeros(rows + 1, dtype="<u8")
    stream_chunks: List[bytes] = []
    stream_pos = 0
    total_nnz = 0

    for r in range(rows):
        row_parts: List[bytes] = []
        row_q = q_blocks[r]
        row_pres = presence[r]
        row_bm = bitmaps[r]
        for b in range(n_blocks):
            row_parts.append(row_bm[b].tobytes())
            nz_vals = row_q[b][row_pres[b] == 1]
            nnz_blk = int(nz_vals.size)
            if nnz_blk > 0:
                total_nnz += nnz_blk
                sign_bits = (nz_vals > 0).astype(np.uint8)
                row_parts.append(np.packbits(sign_bits, bitorder="little").tobytes())
        row_bytes = b"".join(row_parts)
        stream_chunks.append(row_bytes)
        stream_pos += len(row_bytes)
        row_offsets[r + 1] = stream_pos

    row_stream = b"".join(stream_chunks)
    payload = row_offsets.tobytes() + row_scales.tobytes() + row_stream

    numel = max(1, rows * cols)
    sparsity = 1.0 - (float(total_nnz) / float(numel))
    mean_scale = float(np.mean(row_scales))
    meta = {
        "nnz": int(total_nnz),
        "sparsity": float(sparsity),
        "stream_bytes": int(len(row_stream)),
        "stream_bpw": float(len(row_stream) * 8.0 / float(numel)),
        "total_bpw": float(len(payload) * 8.0 / float(numel)),
        "theoretical_bpw": float(1.0 + (1.0 - sparsity)),
    }
    return payload, mean_scale, 128, meta


def unpack_bitcos(raw: bytes, shape: Sequence[int]) -> Tuple[np.ndarray, np.ndarray, int]:
    """Unpack `BITCOS` payload back to `(w_fp32, row_scales, total_nnz)` with strict bounds checks."""
    rows, cols = int(shape[0]), int(shape[1])
    if cols % 128 != 0:
        raise ValueError(f"BITCOS requires cols % 128 == 0, got cols={cols}")
    n_blocks = cols // 128

    off_bytes = (rows + 1) * 8
    scale_bytes = rows * 4
    header_bytes = off_bytes + scale_bytes
    if len(raw) < header_bytes:
        raise ValueError(f"BITCOS payload truncated: {len(raw)} < {header_bytes}")

    row_offsets = np.frombuffer(raw, dtype="<u8", count=rows + 1, offset=0)
    row_scales = np.frombuffer(raw, dtype="<f4", count=rows, offset=off_bytes).copy()
    stream = memoryview(raw)[header_bytes:]

    if int(row_offsets[0]) != 0 or int(row_offsets[rows]) != len(stream):
        raise ValueError(
            f"BITCOS row_offsets invalid: start={row_offsets[0]}, end={row_offsets[rows]}, stream={len(stream)}"
        )

    out = np.zeros((rows, cols), dtype=np.float32)
    total_nnz = 0
    for r in range(rows):
        r_start = int(row_offsets[r])
        r_end = int(row_offsets[r + 1])
        if r_end < r_start or r_end > len(stream):
            raise ValueError(f"BITCOS row {r} offset out of range [{r_start}, {r_end})")
        cursor = r_start
        scale_r = float(row_scales[r])
        row_out = np.zeros(cols, dtype=np.float32)
        for b in range(n_blocks):
            if cursor + 16 > r_end:
                raise ValueError(f"BITCOS row {r} block {b} truncated presence bitmap")
            bm_bytes = np.frombuffer(stream[cursor : cursor + 16], dtype=np.uint8)
            cursor += 16
            pres_bits = np.unpackbits(bm_bytes, bitorder="little")  # length 128
            nz_idx = np.flatnonzero(pres_bits)
            nnz_blk = int(nz_idx.size)
            if nnz_blk > 0:
                total_nnz += nnz_blk
                n_sign_bytes = (nnz_blk + 7) // 8
                if cursor + n_sign_bytes > r_end:
                    raise ValueError(f"BITCOS row {r} block {b} truncated sign stream")
                s_bytes = np.frombuffer(stream[cursor : cursor + n_sign_bytes], dtype=np.uint8)
                cursor += n_sign_bytes
                s_bits = np.unpackbits(s_bytes, bitorder="little")[:nnz_blk]
                vals = np.where(s_bits == 1, scale_r, -scale_r).astype(np.float32)
                row_out[b * 128 + nz_idx] = vals
        if cursor != r_end:
            raise ValueError(f"BITCOS row {r} trailing unconsumed bytes: cursor={cursor} != r_end={r_end}")
        out[r] = row_out
    return out, row_scales, total_nnz


def pack_bit1(atoms: np.ndarray) -> Tuple[bytes, float, int, Dict[str, Any]]:
    """Pack 1-bit `SC-CBB` sign atoms (`BIT1`).

    Contract Section 2.1 #3:
      - Shape `[n_atoms, dim]`, `dim % 64 == 0`.
      - Packed LSB-first into `u64` words: `1` = negative flip `-1.0`, `0` = `+1.0`.
    """
    a = np.ascontiguousarray(atoms, dtype=np.float32)
    if a.ndim != 2:
        raise ValueError(f"BIT1 requires 2D tensor, got shape {a.shape}")
    n_atoms, dim = a.shape
    if dim % 64 != 0:
        raise ValueError(f"BIT1 requires dim % 64 == 0, got dim={dim}")
    neg_bits = (a < 0.0).astype(np.uint8)
    packed_bytes = np.packbits(neg_bits, axis=1, bitorder="little")
    raw = np.ascontiguousarray(packed_bytes).tobytes()
    return raw, 1.0, 64, {"neg_frac": float(np.mean(neg_bits)), "bpw": 1.0}


def unpack_bit1(raw: bytes, shape: Sequence[int]) -> np.ndarray:
    """Unpack `BIT1` payload to `{-1.0, +1.0}` float32 array."""
    n_atoms, dim = int(shape[0]), int(shape[1])
    if dim % 64 != 0:
        raise ValueError(f"BIT1 requires dim % 64 == 0, got dim={dim}")
    expected = n_atoms * (dim // 8)
    if len(raw) != expected:
        raise ValueError(f"BIT1 nbytes mismatch: got {len(raw)}, expected {expected}")
    packed = np.frombuffer(raw, dtype=np.uint8).reshape(n_atoms, dim // 8)
    bits = np.unpackbits(packed, axis=1, bitorder="little")
    return np.where(bits == 1, -1.0, 1.0).astype(np.float32)


def pack_q4_g256(weight: np.ndarray, group_size: Optional[int] = None) -> Tuple[bytes, float, int, Dict[str, Any]]:
    """Pack 2D float32 weight into symmetric INT4 group-256 (`Q4_G256`).

    Contract Section 2.1 #4:
      - `group_size = min(256, cols)` when `cols % 256 != 0` (requires `cols % 128 == 0`).
      - Per group of `G` weights: `scale: f32` (`max(|w|) / 7.0`) followed by `G / 2` bytes
        packing `(q0, q1)` in `[-7, +7]` biased by `+8` into `[1, 15]`:
        `byte = ((q0 + 8) & 0xF) | (((q1 + 8) & 0xF) << 4)`.
    """
    w = np.ascontiguousarray(weight, dtype=np.float32)
    if w.ndim != 2:
        raise ValueError(f"Q4_G256 requires 2D weight, got shape {w.shape}")
    rows, cols = w.shape
    if group_size is None:
        g = 256 if (cols % 256 == 0) else min(256, cols)
    else:
        g = int(group_size)
    if g <= 0 or (g % 2) != 0 or (cols % g) != 0:
        raise ValueError(f"Q4_G256 invalid group_size={g} for cols={cols}")

    n_groups = (rows * cols) // g
    wg = w.reshape(n_groups, g)
    max_abs = np.max(np.abs(wg), axis=1)
    scales = np.where(max_abs > 1e-8, max_abs / 7.0, 1e-8).astype("<f4")
    q = np.clip(np.round(wg / scales[:, np.newaxis]), -7.0, 7.0).astype(np.int8)
    u = (q + 8).astype(np.uint8)  # [1, 15]

    pairs = u.reshape(n_groups, g // 2, 2)
    packed_q = ((pairs[:, :, 0] & 0x0F) | ((pairs[:, :, 1] & 0x0F) << 4)).astype(np.uint8)

    rec_dtype = np.dtype([("scale", "<f4"), ("q", np.uint8, (g // 2,))])
    rec = np.empty(n_groups, dtype=rec_dtype)
    rec["scale"] = scales
    rec["q"] = packed_q
    raw = rec.tobytes()
    bpw = float(len(raw) * 8.0 / max(1, w.size))
    return raw, float(np.mean(scales)), g, {"n_groups": n_groups, "bpw": bpw}


def unpack_q4_g256(raw: bytes, shape: Sequence[int], group_size: int) -> np.ndarray:
    """Unpack `Q4_G256` payload back to float32."""
    rows, cols = int(shape[0]), int(shape[1])
    g = int(group_size)
    n_groups = (rows * cols) // g
    rec_dtype = np.dtype([("scale", "<f4"), ("q", np.uint8, (g // 2,))])
    expected = n_groups * rec_dtype.itemsize
    if len(raw) != expected:
        raise ValueError(f"Q4_G256 nbytes mismatch: got {len(raw)}, expected {expected}")

    rec = np.frombuffer(raw, dtype=rec_dtype, count=n_groups)
    scales = rec["scale"][:, np.newaxis].astype(np.float32)
    pq = rec["q"]
    q0 = (pq & 0x0F).astype(np.int16) - 8
    q1 = ((pq >> 4) & 0x0F).astype(np.int16) - 8
    unpacked = np.stack([q0, q1], axis=-1).reshape(n_groups, g).astype(np.float32) * scales
    return unpacked.reshape(rows, cols)


def pack_q6_g256(weight: np.ndarray, group_size: Optional[int] = None) -> Tuple[bytes, float, int, Dict[str, Any]]:
    """Pack 2D float32 weight into symmetric INT6 group-256 (`Q6_G256`, strictly 6.125 bpw at G=256).

    Contract Section 2.1 #5:
      - Per group of `G` weights (`G % 4 == 0`): `scale: f32` (`max(|w|) / 31.0`) followed by
        `(G / 4) * 3` bytes packing 4 weights biased by `+32` into `[1, 63]` LSB-first:
        `packed24 = u0 | (u1 << 6) | (u2 << 12) | (u3 << 18)`.
    """
    w = np.ascontiguousarray(weight, dtype=np.float32)
    if w.ndim != 2:
        raise ValueError(f"Q6_G256 requires 2D weight, got shape {w.shape}")
    rows, cols = w.shape
    if group_size is None:
        g = 256 if (cols % 256 == 0) else min(256, cols)
    else:
        g = int(group_size)
    if g <= 0 or (g % 4) != 0 or (cols % g) != 0:
        raise ValueError(f"Q6_G256 invalid group_size={g} for cols={cols}")

    n_groups = (rows * cols) // g
    wg = w.reshape(n_groups, g)
    max_abs = np.max(np.abs(wg), axis=1)
    scales = np.where(max_abs > 1e-8, max_abs / 31.0, 1e-8).astype("<f4")
    q = np.clip(np.round(wg / scales[:, np.newaxis]), -31.0, 31.0).astype(np.int8)
    u = (q + 32).astype(np.uint32)  # [1, 63], fits in 6 bits

    quads = u.reshape(n_groups, g // 4, 4)
    p24 = (
        (quads[:, :, 0] & 0x3F)
        | ((quads[:, :, 1] & 0x3F) << 6)
        | ((quads[:, :, 2] & 0x3F) << 12)
        | ((quads[:, :, 3] & 0x3F) << 18)
    )
    b0 = (p24 & 0xFF).astype(np.uint8)
    b1 = ((p24 >> 8) & 0xFF).astype(np.uint8)
    b2 = ((p24 >> 16) & 0xFF).astype(np.uint8)
    packed_q = np.stack([b0, b1, b2], axis=-1).reshape(n_groups, (g // 4) * 3)

    rec_dtype = np.dtype([("scale", "<f4"), ("q", np.uint8, ((g // 4) * 3,))])
    rec = np.empty(n_groups, dtype=rec_dtype)
    rec["scale"] = scales
    rec["q"] = packed_q
    raw = rec.tobytes()
    bpw = float(len(raw) * 8.0 / max(1, w.size))
    return raw, float(np.mean(scales)), g, {"n_groups": n_groups, "bpw": bpw}


def unpack_q6_g256(raw: bytes, shape: Sequence[int], group_size: int) -> np.ndarray:
    """Unpack `Q6_G256` payload back to float32."""
    rows, cols = int(shape[0]), int(shape[1])
    g = int(group_size)
    n_groups = (rows * cols) // g
    q_bytes = (g // 4) * 3
    rec_dtype = np.dtype([("scale", "<f4"), ("q", np.uint8, (q_bytes,))])
    expected = n_groups * rec_dtype.itemsize
    if len(raw) != expected:
        raise ValueError(f"Q6_G256 nbytes mismatch: got {len(raw)}, expected {expected}")

    rec = np.frombuffer(raw, dtype=rec_dtype, count=n_groups)
    scales = rec["scale"][:, np.newaxis].astype(np.float32)
    triples = rec["q"].reshape(n_groups, g // 4, 3).astype(np.uint32)
    p24 = triples[:, :, 0] | (triples[:, :, 1] << 8) | (triples[:, :, 2] << 16)
    q0 = (p24 & 0x3F).astype(np.int32) - 32
    q1 = ((p24 >> 6) & 0x3F).astype(np.int32) - 32
    q2 = ((p24 >> 12) & 0x3F).astype(np.int32) - 32
    q3 = ((p24 >> 18) & 0x3F).astype(np.int32) - 32
    unpacked = np.stack([q0, q1, q2, q3], axis=-1).reshape(n_groups, g).astype(np.float32) * scales
    return unpacked.reshape(rows, cols)


# ============================================================================
# Canonical Tensor Schema (CONTRACT_APEX_V2.md Section 2.2) + Optional v2.5
# ============================================================================


def _is_v25_tensor_name(name: str) -> bool:
    return (
        name.startswith("xhc.")
        or name.startswith("lprm.")
        or name == "infiloop.beta"
        or name.endswith(".dtr_cols")
        or name.endswith(".dtr_q2")
        or name.endswith(".dtr_s2")
    )


def canonical_tensor_specs(
    cfg: ApexConfig,
    linear_dtype: str = "BITCOS",
) -> List[Tuple[str, str, Tuple[int, ...]]]:
    """Return ordered list of `(name, dtype, shape)` for all canonical `.pfrt` v2 tensors."""
    if linear_dtype not in ("BITCOS", "I2_S"):
        raise ValueError(f"linear_dtype must be 'BITCOS' or 'I2_S', got {linear_dtype!r}")

    h = cfg.hidden_size
    inter = cfg.intermediate_size
    q_dim = cfg.q_dim
    kv_dim = cfg.kv_dim
    n_layers = cfg.num_hidden_layers

    specs: List[Tuple[str, str, Tuple[int, ...]]] = [
        ("embed_tokens.weight", "Q4_G256", (cfg.vocab_size, h)),
        ("lm_head.hot_ids", "F32", (cfg.hot_vocab_size,)),
        ("lm_head.hot_weight", "Q6_G256", (cfg.hot_vocab_size, h)),
        ("lm_head.cold_weight", "Q4_G256", (cfg.cold_vocab_size, h)),
        ("norm.weight", "F32", (h,)),
        ("sccbb.atoms", "BIT1", (cfg.sccbb_n_atoms, h)),
        ("tah2.gate.weight", "F32", (1, h + 4)),
        ("tah2.gate.bias", "F32", (1,)),
        ("arloop.depth_q", "F32", (cfg.arloop_window + 1, h)),
        ("clock_ode.lambda", "F32", (n_layers,)),
        ("atlas.query_proj.weight", "F32", (256, h)),
        ("atlas.gate_proj.weight", "F32", (cfg.atlas_dim, h)),
        ("atlas.out_proj.weight", "F32", (h, cfg.atlas_dim)),
        ("atlas.norm.weight", "F32", (cfg.atlas_dim,)),
    ]

    for i in range(n_layers):
        is_boundary = cfg.boundary_guard_int4 and (i == 0 or i == n_layers - 1)
        l_dtype = "Q4_G256" if is_boundary else linear_dtype
        specs.extend(
            [
                (f"layers.{i}.input_layernorm.weight", "F32", (h,)),
                (f"layers.{i}.post_attention_layernorm.weight", "F32", (h,)),
                (f"layers.{i}.self_attn.q_proj.weight", l_dtype, (q_dim, h)),
                (f"layers.{i}.self_attn.k_proj.weight", l_dtype, (kv_dim, h)),
                (f"layers.{i}.self_attn.v_proj.weight", l_dtype, (kv_dim, h)),
                (f"layers.{i}.self_attn.o_proj.weight", l_dtype, (h, q_dim)),
                (f"layers.{i}.mlp.gate_proj.weight", l_dtype, (inter, h)),
                (f"layers.{i}.mlp.up_proj.weight", l_dtype, (inter, h)),
                (f"layers.{i}.mlp.down_proj.weight", l_dtype, (h, inter)),
                (f"layers.{i}.lp_dst.attn_gain", "F32", (cfg.max_loops, h)),
                (f"layers.{i}.lp_dst.mlp_gain", "F32", (cfg.max_loops, h)),
            ]
        )
    return specs


def v25_tensor_specs(
    cfg: ApexConfig,
) -> List[Tuple[str, str, Tuple[int, ...]]]:
    """Return ordered list of `(name, dtype, logical_shape)` for optional v2.5 frontier tensors.

    Every tensor uses ONLY existing `.pfrt` v2 dtypes (`F32`, `I2_S`) so the binary
    container stays 100% compatible with Rust `pfrt_v2_io.rs`.
    """
    h = cfg.hidden_size
    inter = cfg.intermediate_size
    q_dim = cfg.q_dim
    kv_dim = cfg.kv_dim
    n_layers = cfg.num_hidden_layers
    n_s = cfg.xhc_n_streams
    l_h = cfg.l_prm_hidden

    specs: List[Tuple[str, str, Tuple[int, ...]]] = []
    if cfg.enable_xhc_flash:
        specs.extend(
            [
                ("xhc.mix_logits", "F32", (n_s, n_s)),
                ("xhc.read_w", "F32", (n_s,)),
                ("xhc.router_w", "F32", (n_s, h)),
                ("xhc.attnres_q", "F32", (h,)),
            ]
        )
    if cfg.enable_l_prm:
        specs.extend(
            [
                ("lprm.w1", "F32", (l_h, h + 4)),
                ("lprm.b1", "F32", (l_h,)),
                ("lprm.w2", "F32", (1, l_h)),
                ("lprm.b2", "F32", (1,)),
            ]
        )
    if cfg.enable_infiloop_anchor:
        specs.append(("infiloop.beta", "F32", (1,)))

    if cfg.enable_dtr_1pct:
        proj_dims = (
            ("self_attn.q_proj", q_dim, h),
            ("self_attn.k_proj", kv_dim, h),
            ("self_attn.v_proj", kv_dim, h),
            ("self_attn.o_proj", h, q_dim),
            ("mlp.gate_proj", inter, h),
            ("mlp.up_proj", inter, h),
            ("mlp.down_proj", h, inter),
        )
        for i in range(n_layers):
            for pname, out_f, in_f in proj_dims:
                n_sal = cfg.dtr_salient_cols_for_dim(in_f, align_cols=32)
                prefix = f"layers.{i}.{pname}"
                specs.extend(
                    [
                        (f"{prefix}.dtr_cols", "F32", (n_sal,)),
                        (f"{prefix}.dtr_q2", "I2_S", (out_f, n_sal)),
                        (f"{prefix}.dtr_s2", "F32", (out_f,)),
                    ]
                )
    return specs


def _pack_tensor_by_dtype(
    arr: np.ndarray,
    dtype: str,
    pure_trits: bool = False,
) -> Tuple[bytes, float, int, Dict[str, Any], Tuple[int, ...]]:
    """Pack tensor by canonical dtype, returning `(raw_bytes, scale, group_size, meta, stored_shape)`."""
    stored_shape = tuple(int(d) for d in arr.shape)
    if dtype == "BITCOS":
        raw, scale, gs, meta = pack_bitcos(arr)
        return raw, scale, gs, meta, stored_shape
    if dtype == "I2_S":
        a2d = np.ascontiguousarray(arr, dtype=np.float32)
        if a2d.ndim != 2:
            raise ValueError(f"I2_S requires 2D tensor, got {a2d.shape}")
        rows, cols = a2d.shape
        logical_shape = (rows, cols)
        if cols % 128 != 0:
            padded_cols = ((cols + 127) // 128) * 128
            padded = np.zeros((rows, padded_cols), dtype=np.float32)
            padded[:, :cols] = a2d
            a2d = padded
            stored_shape = (rows, padded_cols)
        raw, scale, gs, meta = pack_i2_s(a2d, fixed_scale=1.0 if pure_trits else None)
        if pure_trits:
            meta["pure_trits"] = True
        if stored_shape != logical_shape:
            meta["logical_shape"] = [int(logical_shape[0]), int(logical_shape[1])]
        return raw, scale, gs, meta, stored_shape
    if dtype == "BIT1":
        raw, scale, gs, meta = pack_bit1(arr)
        return raw, scale, gs, meta, stored_shape
    if dtype == "Q4_G256":
        raw, scale, gs, meta = pack_q4_g256(arr)
        return raw, scale, gs, meta, stored_shape
    if dtype == "Q6_G256":
        raw, scale, gs, meta = pack_q6_g256(arr)
        return raw, scale, gs, meta, stored_shape
    if dtype == "F32":
        raw, scale, gs, meta = pack_f32(arr)
        return raw, scale, gs, meta, stored_shape
    raise ValueError(f"Unsupported dtype {dtype!r}")


def _unpack_tensor_by_dtype(raw: bytes, desc: Mapping[str, Any]) -> np.ndarray:
    dtype = str(desc["dtype"])
    shape = tuple(int(x) for x in desc["shape"])
    if dtype == "BITCOS":
        arr, _scales, _nnz = unpack_bitcos(raw, shape)
        return arr
    if dtype == "I2_S":
        arr = unpack_i2_s(raw, shape, float(desc["scale"]))
        logical = desc.get("meta", {}).get("logical_shape")
        if logical is not None:
            l_rows, l_cols = int(logical[0]), int(logical[1])
            if arr.shape[0] == l_rows and arr.shape[1] >= l_cols:
                arr = np.ascontiguousarray(arr[:l_rows, :l_cols])
            else:
                arr = arr.reshape((l_rows, l_cols))
        return arr
    if dtype == "BIT1":
        return unpack_bit1(raw, shape)
    if dtype == "Q4_G256":
        return unpack_q4_g256(raw, shape, int(desc["group_size"]))
    if dtype == "Q6_G256":
        return unpack_q6_g256(raw, shape, int(desc["group_size"]))
    if dtype == "F32":
        return unpack_f32(raw, shape)
    raise ValueError(f"Unsupported dtype {dtype!r}")


# ============================================================================
# `.pfrt` v2 Exporter & Loader
# ============================================================================


def _prepare_weight_dict(
    cfg: ApexConfig,
    weights: Mapping[str, Any],
    hot_vocab_ids: Optional[Sequence[int]] = None,
) -> Dict[str, np.ndarray]:
    """Normalize a NumPy/JAX weight dict and auto-split `lm_head.weight` into hot/cold banks if needed."""
    out: Dict[str, np.ndarray] = {k: np.asarray(v, dtype=np.float32) for k, v in weights.items()}

    if "lm_head.hot_weight" not in out and "lm_head.weight" in out:
        lm_w = out["lm_head.weight"]
        if lm_w.shape != (cfg.vocab_size, cfg.hidden_size):
            raise ValueError(
                f"lm_head.weight shape {lm_w.shape} != expected {(cfg.vocab_size, cfg.hidden_size)}"
            )
        if hot_vocab_ids is None:
            hot_ids = np.arange(cfg.hot_vocab_size, dtype=np.int64)
        else:
            hot_ids = np.asarray(hot_vocab_ids, dtype=np.int64)
            if hot_ids.shape != (cfg.hot_vocab_size,):
                raise ValueError(
                    f"hot_vocab_ids shape {hot_ids.shape} != expected {(cfg.hot_vocab_size,)}"
                )
        hot_mask = np.zeros(cfg.vocab_size, dtype=bool)
        hot_mask[hot_ids] = True
        cold_ids = np.flatnonzero(~hot_mask)
        out["lm_head.hot_ids"] = hot_ids.astype(np.float32)
        out["lm_head.hot_weight"] = np.ascontiguousarray(lm_w[hot_ids])
        out["lm_head.cold_weight"] = np.ascontiguousarray(lm_w[cold_ids])
    return out


def export_pfrt_v2(
    out_path: Union[str, Path],
    config: Any,
    weights: Mapping[str, Any],
    linear_dtype: str = "BITCOS",
    hot_vocab_ids: Optional[Sequence[int]] = None,
    extra_meta: Optional[Dict[str, Any]] = None,
    include_v25: bool = True,
) -> Dict[str, Any]:
    """Export a complete bit-exact `.pfrt` v2 binary file atomically (with optional v2.5 tensors).

    Returns an export summary dict (file_bytes, payload_start, tensor_count, v25_tensor_count,
    total_params, overall_bpw, sha256).
    """
    cfg = ApexConfig.from_any(config)
    wdict = _prepare_weight_dict(cfg, weights, hot_vocab_ids=hot_vocab_ids)
    specs = canonical_tensor_specs(cfg, linear_dtype=linear_dtype)

    descriptors: List[Dict[str, Any]] = []
    payload_blobs: List[bytes] = []
    cur_offset = 0
    total_params = 0
    v25_exported = 0

    def _append_tensor(name: str, dtype: str, arr: np.ndarray, pure_trits: bool = False) -> None:
        nonlocal cur_offset, total_params
        raw_blob, scale, group_size, t_meta, stored_shape = _pack_tensor_by_dtype(
            arr, dtype, pure_trits=pure_trits
        )
        assert cur_offset % ALIGN_BYTES == 0
        descriptors.append(
            {
                "name": name,
                "dtype": dtype,
                "shape": list(stored_shape),
                "offset": cur_offset,
                "nbytes": len(raw_blob),
                "scale": float(scale),
                "group_size": int(group_size),
                "meta": t_meta,
            }
        )
        payload_blobs.append(raw_blob)
        cur_offset = align_up_64(cur_offset + len(raw_blob))
        total_params += int(arr.size)

    # 1. Required canonical Section 2.2 tensors
    for name, dtype, expected_shape in specs:
        if name not in wdict:
            raise KeyError(f"Missing required canonical tensor: {name!r}")
        arr = np.asarray(wdict[name], dtype=np.float32)
        if tuple(arr.shape) != tuple(expected_shape):
            raise ValueError(f"Tensor {name!r} shape {arr.shape} != expected {expected_shape}")
        _append_tensor(name, dtype, arr, pure_trits=False)

    # 2. Optional v2.5 frontier tensors (exported whenever include_v25=True and present in weights)
    if include_v25:
        for name, dtype, expected_shape in v25_tensor_specs(cfg):
            if name not in wdict:
                continue
            arr = np.asarray(wdict[name], dtype=np.float32)
            # For dynamic dtr_cols/dtr_q2, accept any 32-aligned salient column count that divides cleanly
            if name.endswith(".dtr_cols"):
                if arr.ndim != 1 or arr.size == 0 or (arr.size % 32 != 0):
                    raise ValueError(f"v2.5 tensor {name!r} invalid shape {arr.shape}")
            elif name.endswith(".dtr_q2"):
                if arr.ndim != 2 or arr.shape[0] != expected_shape[0] or (arr.size % 128 != 0):
                    raise ValueError(
                        f"v2.5 tensor {name!r} shape {arr.shape} incompatible with expected rows {expected_shape[0]}"
                    )
            else:
                if tuple(arr.shape) != tuple(expected_shape):
                    raise ValueError(f"v2.5 tensor {name!r} shape {arr.shape} != expected {expected_shape}")
            _append_tensor(name, dtype, arr, pure_trits=name.endswith(".dtr_q2"))
            v25_exported += 1

    header_obj: Dict[str, Any] = {
        "format_version": 2,
        "arch": cfg.arch,
        "maintainer": "l4rp7",
        "config": cfg.to_dict(),
        "tensors": descriptors,
    }
    if extra_meta:
        header_obj["meta"] = extra_meta

    header_bytes = json.dumps(header_obj, separators=(",", ":"), sort_keys=False).encode("utf-8")
    header_json_len = len(header_bytes)
    payload_start = align_up_64(PREAMBLE_SIZE + header_json_len)
    header_pad = payload_start - (PREAMBLE_SIZE + header_json_len)

    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = out_p.with_suffix(out_p.suffix + ".tmp")
    hasher = hashlib.sha256()

    def _w(fh, data: bytes) -> None:
        fh.write(data)
        hasher.update(data)

    with open(tmp_p, "wb") as fh:
        preamble = struct.pack("<8sQ", PFRT_V2_MAGIC, header_json_len)
        assert len(preamble) == PREAMBLE_SIZE
        _w(fh, preamble)
        _w(fh, header_bytes)
        if header_pad > 0:
            _w(fh, b"\x00" * header_pad)

        written_rel = 0
        for desc, blob in zip(descriptors, payload_blobs):
            assert written_rel == desc["offset"], f"Offset drift at {desc['name']}"
            _w(fh, blob)
            written_rel += len(blob)
            next_aligned = align_up_64(written_rel)
            if next_aligned > written_rel:
                _w(fh, b"\x00" * (next_aligned - written_rel))
                written_rel = next_aligned

        fh.flush()
        os.fsync(fh.fileno())

    file_size = tmp_p.stat().st_size
    os.replace(tmp_p, out_p)

    return {
        "path": str(out_p),
        "file_bytes": file_size,
        "payload_start": payload_start,
        "tensor_count": len(descriptors),
        "v25_tensor_count": v25_exported,
        "total_params": total_params,
        "overall_bpw": float(file_size * 8.0 / max(1, total_params)),
        "sha256": hasher.hexdigest(),
    }


def load_pfrt_v2(
    path: Union[str, Path],
    tensor_names: Optional[Sequence[str]] = None,
) -> Tuple[Dict[str, Any], Dict[str, np.ndarray]]:
    """Load header + dequantized float32 tensor dict from a `.pfrt` v2 file (including v2.5 tensors)."""
    p = Path(path)
    with open(p, "rb") as fh:
        preamble = fh.read(PREAMBLE_SIZE)
        if len(preamble) != PREAMBLE_SIZE:
            raise ValueError(f"File too small for preamble: {len(preamble)} bytes")
        magic, header_json_len = struct.unpack("<8sQ", preamble)
        if magic != PFRT_V2_MAGIC:
            raise ValueError(f"Invalid magic {magic!r}, expected {PFRT_V2_MAGIC!r}")
        header = json.loads(fh.read(header_json_len).decode("utf-8"))
        payload_start = align_up_64(PREAMBLE_SIZE + header_json_len)

        wanted = set(tensor_names) if tensor_names is not None else None
        tensors: Dict[str, np.ndarray] = {}
        for desc in header["tensors"]:
            name = str(desc["name"])
            if wanted is not None and name not in wanted:
                continue
            fh.seek(payload_start + int(desc["offset"]))
            raw = fh.read(int(desc["nbytes"]))
            tensors[name] = _unpack_tensor_by_dtype(raw, desc)
    return header, tensors


# ============================================================================
# Deterministic Smoke Model Builder (`export_smoke_pfrt_v2`)
# ============================================================================


def build_smoke_weights(
    config: Optional[ApexConfig] = None,
    seed: int = 42,
    target_ternary_sparsity: float = 0.515,
    include_v25: bool = True,
) -> Dict[str, np.ndarray]:
    """Generate a complete deterministic weight dictionary for `TinyApexSmokeConfig` (or custom config).

    Linear weights follow a realistic QAT-like sparse Laplace distribution (~51.5% ternary zeros)
    so `BITCOS` achieves its contract ~1.485 bpw right out of the box. When `include_v25=True`,
    also generates authentic DTR-1%, xHC-Flash, L-PRM, and InfiLoop anchor tensors.
    """
    cfg = config if config is not None else TinyApexSmokeConfig()
    rng = np.random.default_rng(int(seed))

    def _sparse_linear(shape: Tuple[int, int]) -> np.ndarray:
        w = rng.laplace(loc=0.0, scale=0.05, size=shape).astype(np.float32)
        if target_ternary_sparsity > 0.39:
            extra_drop = max(0.0, (target_ternary_sparsity - 0.393) / (1.0 - 0.393))
            mask = (rng.random(shape) >= extra_drop).astype(np.float32)
            w *= mask
        return w

    h = cfg.hidden_size
    inter = cfg.intermediate_size
    q_dim = cfg.q_dim
    kv_dim = cfg.kv_dim
    n_layers = cfg.num_hidden_layers

    weights: Dict[str, np.ndarray] = {
        "embed_tokens.weight": rng.standard_normal((cfg.vocab_size, h)).astype(np.float32) * 0.04,
        "lm_head.hot_ids": np.arange(cfg.hot_vocab_size, dtype=np.float32),
        "lm_head.hot_weight": rng.standard_normal((cfg.hot_vocab_size, h)).astype(np.float32) * 0.04,
        "lm_head.cold_weight": rng.standard_normal((cfg.cold_vocab_size, h)).astype(np.float32) * 0.04,
        "norm.weight": np.ones((h,), dtype=np.float32),
        "sccbb.atoms": np.where(rng.integers(0, 2, size=(cfg.sccbb_n_atoms, h)) == 1, 1.0, -1.0).astype(
            np.float32
        ),
        "tah2.gate.weight": rng.standard_normal((1, h + 4)).astype(np.float32) * 0.02,
        "tah2.gate.bias": np.array([-0.5], dtype=np.float32),
        "arloop.depth_q": rng.standard_normal((cfg.arloop_window + 1, h)).astype(np.float32) * 0.05,
        "clock_ode.lambda": np.full((n_layers,), 0.25, dtype=np.float32),
        "atlas.query_proj.weight": rng.standard_normal((256, h)).astype(np.float32) * (1.0 / math.sqrt(h)),
        "atlas.gate_proj.weight": rng.standard_normal((cfg.atlas_dim, h)).astype(np.float32) * 0.05,
        "atlas.out_proj.weight": rng.standard_normal((h, cfg.atlas_dim)).astype(np.float32) * 0.05,
        "atlas.norm.weight": np.ones((cfg.atlas_dim,), dtype=np.float32),
    }

    for i in range(n_layers):
        weights[f"layers.{i}.input_layernorm.weight"] = np.ones((h,), dtype=np.float32)
        weights[f"layers.{i}.post_attention_layernorm.weight"] = np.ones((h,), dtype=np.float32)
        weights[f"layers.{i}.self_attn.q_proj.weight"] = _sparse_linear((q_dim, h))
        weights[f"layers.{i}.self_attn.k_proj.weight"] = _sparse_linear((kv_dim, h))
        weights[f"layers.{i}.self_attn.v_proj.weight"] = _sparse_linear((kv_dim, h))
        weights[f"layers.{i}.self_attn.o_proj.weight"] = _sparse_linear((h, q_dim))
        weights[f"layers.{i}.mlp.gate_proj.weight"] = _sparse_linear((inter, h))
        weights[f"layers.{i}.mlp.up_proj.weight"] = _sparse_linear((inter, h))
        weights[f"layers.{i}.mlp.down_proj.weight"] = _sparse_linear((h, inter))
        weights[f"layers.{i}.lp_dst.attn_gain"] = np.ones((cfg.max_loops, h), dtype=np.float32)
        weights[f"layers.{i}.lp_dst.mlp_gain"] = np.ones((cfg.max_loops, h), dtype=np.float32)

    if include_v25:
        if cfg.enable_xhc_flash:
            if _apex_v25_mod is not None:
                xhc = _apex_v25_mod.XhcFlashBlockAttnRes(
                    hidden_size=h,
                    n_streams=cfg.xhc_n_streams,
                    k_active=cfg.xhc_k_active,
                    seed=int(seed) + 11,
                )
                weights["xhc.mix_logits"] = xhc.mix_logits.astype(np.float32)
                weights["xhc.read_w"] = xhc.read_w.astype(np.float32)
                weights["xhc.router_w"] = xhc.router_w.astype(np.float32)
                weights["xhc.attnres_q"] = xhc.attnres_q.astype(np.float32)
            else:
                weights["xhc.mix_logits"] = (np.eye(cfg.xhc_n_streams, dtype=np.float32) * 6.0)
                weights["xhc.read_w"] = np.zeros((cfg.xhc_n_streams,), dtype=np.float32)
                weights["xhc.router_w"] = rng.standard_normal((cfg.xhc_n_streams, h)).astype(np.float32) * 0.02
                weights["xhc.attnres_q"] = np.zeros((h,), dtype=np.float32)

        if cfg.enable_l_prm:
            if _apex_v25_mod is not None:
                lprm = _apex_v25_mod.LatentPrmHead(
                    hidden_size=h,
                    bottle_dim=cfg.l_prm_hidden,
                    seed=int(seed) + 29,
                )
                weights["lprm.w1"] = lprm.w1.astype(np.float32)
                weights["lprm.b1"] = lprm.b1.astype(np.float32)
                weights["lprm.w2"] = lprm.w2.astype(np.float32)
                weights["lprm.b2"] = lprm.b2.astype(np.float32)
            else:
                weights["lprm.w1"] = rng.standard_normal((cfg.l_prm_hidden, h + 4)).astype(np.float32) * 0.02
                weights["lprm.b1"] = np.zeros((cfg.l_prm_hidden,), dtype=np.float32)
                weights["lprm.w2"] = rng.standard_normal((1, cfg.l_prm_hidden)).astype(np.float32) * 0.02
                weights["lprm.b2"] = np.zeros((1,), dtype=np.float32)

        if cfg.enable_infiloop_anchor:
            weights["infiloop.beta"] = np.asarray([cfg.infiloop_anchor_beta], dtype=np.float32)

        if cfg.enable_dtr_1pct:
            for i in range(n_layers):
                for pname in _V25_LINEAR_PROJS:
                    w_key = f"layers.{i}.{pname}.weight"
                    w = weights[w_key]
                    prefix = f"layers.{i}.{pname}"
                    if _apex_v25_mod is not None:
                        dtr = _apex_v25_mod.quantize_dtr_1pct(
                            w, salient_fraction=cfg.dtr_salient_fraction, align_cols=32
                        )
                        weights[f"{prefix}.dtr_cols"] = dtr.salient_cols.astype(np.float32)
                        weights[f"{prefix}.dtr_q2"] = dtr.q2_salient.astype(np.float32)
                        weights[f"{prefix}.dtr_s2"] = dtr.s2_salient.astype(np.float32)
                    else:
                        out_f, in_f = w.shape
                        n_sal = cfg.dtr_salient_cols_for_dim(in_f, align_cols=32)
                        sal_cols = np.arange(n_sal, dtype=np.float32)
                        q2 = rng.integers(-1, 2, size=(out_f, n_sal)).astype(np.float32)
                        s2 = np.full((out_f,), 0.01, dtype=np.float32)
                        weights[f"{prefix}.dtr_cols"] = sal_cols
                        weights[f"{prefix}.dtr_q2"] = q2
                        weights[f"{prefix}.dtr_s2"] = s2

    return weights


def export_smoke_pfrt_v2(
    out_path: Union[str, Path],
    seed: int = 42,
    boundary_guard_int4: bool = False,
    linear_dtype: str = "BITCOS",
    include_v25: bool = True,
) -> Dict[str, Any]:
    """Standalone helper producing a complete valid `.pfrt` v2 file with canonical + optional v2.5 tensors."""
    cfg = TinyApexSmokeConfig(boundary_guard_int4=boundary_guard_int4)
    weights = build_smoke_weights(cfg, seed=seed, include_v25=include_v25)
    return export_pfrt_v2(
        out_path=out_path,
        config=cfg,
        weights=weights,
        linear_dtype=linear_dtype,
        extra_meta={"smoke_seed": int(seed), "include_v25": bool(include_v25)},
        include_v25=include_v25,
    )


# ============================================================================
# Strict Parity & Binary Integrity Auditor (`audit_pfrt_v2`)
# ============================================================================


def audit_pfrt_v2(
    path: Union[str, Path],
    reference_weights: Optional[Mapping[str, np.ndarray]] = None,
) -> Dict[str, Any]:
    """Strictly audit a `.pfrt` v2 binary file for format, alignment, parity, v2.5 round-trip, and BPW.

    Verifies:
      1. Exact preamble magic `b"PFRT\\x02\\x00\\x00\\x00"` & JSON header schema (`format_version == 2`).
      2. Zero-padded 64-byte alignment of `payload_start` and every tensor `offset`.
      3. Non-overlapping tensor payload bounds within exact file size.
      4. 100% presence and shape parity for all canonical Section 2.2 tensors.
      5. Exact bit-level decompression round-trip parity for `BITCOS`, `I2_S` (including v2.5 `dtr_q2`),
         `BIT1`, and `F32` (including v2.5 `xhc.*`, `lprm.*`, `infiloop.beta`, `dtr_cols`, `dtr_s2`),
         plus zero NaN/Inf values.
      6. Measured bits-per-weight (overall, per-dtype, and `BITCOS` stream vs total bpw).
    """
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f".pfrt v2 file not found: {p}")
    file_size = p.stat().st_size
    errors: List[str] = []

    with open(p, "rb") as fh:
        preamble = fh.read(PREAMBLE_SIZE)
        if len(preamble) != PREAMBLE_SIZE:
            raise ValueError("File smaller than 16-byte preamble")
        magic, header_json_len = struct.unpack("<8sQ", preamble)
        if magic != PFRT_V2_MAGIC:
            raise ValueError(f"Magic mismatch: {magic!r} != {PFRT_V2_MAGIC!r}")

        header_raw = fh.read(header_json_len)
        if len(header_raw) != header_json_len:
            raise ValueError("Truncated JSON header")
        header = json.loads(header_raw.decode("utf-8"))

        if header.get("format_version") != 2:
            errors.append(f"format_version={header.get('format_version')} != 2")
        if header.get("arch") != "pfrt_apex_v2":
            errors.append(f"arch={header.get('arch')!r} != 'pfrt_apex_v2'")

        payload_start = align_up_64(PREAMBLE_SIZE + header_json_len)
        pad_len = payload_start - (PREAMBLE_SIZE + header_json_len)
        if pad_len > 0:
            pad_bytes = fh.read(pad_len)
            if any(b != 0 for b in pad_bytes):
                errors.append("Non-zero padding bytes between JSON header and payload_start")

        cfg = ApexConfig.from_any(header["config"])
        descriptors = header.get("tensors", [])
        seen_names: Dict[str, Dict[str, Any]] = {}
        intervals: List[Tuple[int, int, str]] = []

        dtype_stats: Dict[str, Dict[str, float]] = {}
        bitcos_exact_bit_parity = True
        v25_exact_bit_parity = True
        v25_tensor_count = 0
        bitcos_stream_bytes = 0
        bitcos_total_bytes = 0
        bitcos_params = 0
        bitcos_nnz = 0
        total_params = 0
        max_ref_err = 0.0

        for desc in descriptors:
            name = str(desc["name"])
            dtype = str(desc["dtype"])
            shape = tuple(int(x) for x in desc["shape"])
            offset = int(desc["offset"])
            nbytes = int(desc["nbytes"])
            is_v25 = _is_v25_tensor_name(name)
            if is_v25:
                v25_tensor_count += 1

            if dtype not in VALID_DTYPES:
                errors.append(f"Unknown dtype {dtype!r} on tensor {name!r}")
                continue
            if offset % ALIGN_BYTES != 0:
                errors.append(f"Tensor {name!r} offset {offset} is not 64-byte aligned")
            abs_start = payload_start + offset
            abs_end = abs_start + nbytes
            if abs_end > file_size:
                errors.append(f"Tensor {name!r} exceeds EOF ({abs_end} > {file_size})")
                continue

            seen_names[name] = desc
            intervals.append((offset, offset + nbytes, name))

            fh.seek(abs_start)
            raw = fh.read(nbytes)
            numel = int(math.prod(shape))
            total_params += numel

            st = dtype_stats.setdefault(dtype, {"tensors": 0, "params": 0, "bytes": 0})
            st["tensors"] += 1
            st["params"] += numel
            st["bytes"] += nbytes

            # Decompress & verify parity
            if dtype == "BITCOS":
                arr, row_scales, unpacked_nnz = unpack_bitcos(raw, shape)
                meta_nnz = desc.get("meta", {}).get("nnz")
                if meta_nnz is not None and int(meta_nnz) != unpacked_nnz:
                    errors.append(f"BITCOS {name!r} nnz mismatch: unpacked={unpacked_nnz}, meta={meta_nnz}")
                    bitcos_exact_bit_parity = False
                rows, cols = shape
                n_blocks = cols // 128
                q_rec = np.rint(arr / row_scales[:, np.newaxis]).astype(np.int8)
                if not np.all((q_rec == -1) | (q_rec == 0) | (q_rec == 1)):
                    errors.append(f"BITCOS {name!r} decompressed non-ternary values")
                    bitcos_exact_bit_parity = False
                q_blk = q_rec.reshape(rows, n_blocks, 128)
                pres = (q_blk != 0).astype(np.uint8)
                bm = np.packbits(pres, axis=2, bitorder="little")
                re_offs = np.zeros(rows + 1, dtype="<u8")
                re_chunks: List[bytes] = []
                pos = 0
                for r in range(rows):
                    rp: List[bytes] = []
                    for b in range(n_blocks):
                        rp.append(bm[r, b].tobytes())
                        nz = q_blk[r, b][pres[r, b] == 1]
                        if nz.size > 0:
                            rp.append(np.packbits((nz > 0).astype(np.uint8), bitorder="little").tobytes())
                    rb = b"".join(rp)
                    re_chunks.append(rb)
                    pos += len(rb)
                    re_offs[r + 1] = pos
                re_stream = b"".join(re_chunks)
                re_raw = re_offs.tobytes() + row_scales.astype("<f4").tobytes() + re_stream
                if re_raw != raw:
                    errors.append(f"BITCOS {name!r} failed bit-exact re-pack round-trip!")
                    bitcos_exact_bit_parity = False
                bitcos_stream_bytes += len(re_stream)
                bitcos_total_bytes += nbytes
                bitcos_params += numel
                bitcos_nnz += unpacked_nnz
            else:
                arr = _unpack_tensor_by_dtype(raw, desc)
                if dtype == "BIT1":
                    re_raw, _, _, _ = pack_bit1(arr)
                    if re_raw != raw:
                        errors.append(f"BIT1 {name!r} failed bit-exact round-trip")
                elif dtype == "F32":
                    re_raw, _, _, _ = pack_f32(arr)
                    if re_raw != raw:
                        errors.append(f"F32 {name!r} failed bit-exact round-trip")
                        if is_v25:
                            v25_exact_bit_parity = False
                elif dtype == "I2_S":
                    arr_storage = unpack_i2_s(raw, shape, float(desc["scale"]))
                    re_raw, _, _, _ = pack_i2_s(arr_storage, fixed_scale=float(desc["scale"]))
                    if re_raw != raw:
                        errors.append(f"I2_S {name!r} failed bit-exact round-trip")
                        if is_v25:
                            v25_exact_bit_parity = False

            if not np.all(np.isfinite(arr)):
                errors.append(f"Tensor {name!r} contains NaN or Inf after decompression")
                if is_v25:
                    v25_exact_bit_parity = False

            if reference_weights is not None and name in reference_weights:
                ref = np.asarray(reference_weights[name], dtype=np.float32)
                is_pure_trits_i2s = dtype == "I2_S" and bool(desc.get("meta", {}).get("pure_trits"))
                if dtype in ("F32", "BIT1") or is_pure_trits_i2s:
                    err = float(np.max(np.abs(arr - ref)))
                    max_ref_err = max(max_ref_err, err)
                    if err > 1e-6:
                        errors.append(f"{dtype} tensor {name!r} drifted from reference by {err}")
                        if is_v25:
                            v25_exact_bit_parity = False

        # Verify no overlapping tensor byte ranges
        intervals.sort(key=lambda x: x[0])
        for idx in range(1, len(intervals)):
            prev_s, prev_e, prev_n = intervals[idx - 1]
            cur_s, _cur_e, cur_n = intervals[idx]
            if cur_s < prev_e:
                errors.append(f"Tensor overlap: {prev_n!r} ends at {prev_e} > {cur_n!r} starts at {cur_s}")

        # Verify all canonical Section 2.2 tensors exist with exact shapes
        sample_lin = seen_names.get("layers.1.self_attn.q_proj.weight") or seen_names.get(
            "layers.0.self_attn.q_proj.weight"
        )
        inferred_lin_dtype = (
            str(sample_lin["dtype"])
            if (sample_lin and sample_lin["dtype"] in ("BITCOS", "I2_S"))
            else "BITCOS"
        )
        expected_specs = canonical_tensor_specs(cfg, linear_dtype=inferred_lin_dtype)
        for exp_name, exp_dtype, exp_shape in expected_specs:
            if exp_name not in seen_names:
                errors.append(f"Missing canonical tensor: {exp_name!r}")
                continue
            d = seen_names[exp_name]
            if tuple(d["shape"]) != tuple(exp_shape):
                errors.append(f"Canonical shape mismatch on {exp_name!r}: {d['shape']} != {list(exp_shape)}")
            if str(d["dtype"]) != exp_dtype:
                errors.append(f"Canonical dtype mismatch on {exp_name!r}: {d['dtype']} != {exp_dtype}")

    for dt, st in dtype_stats.items():
        st["measured_bpw"] = round(float(st["bytes"] * 8.0 / max(1, st["params"])), 4)

    bitcos_stream_bpw = float(bitcos_stream_bytes * 8.0 / max(1, bitcos_params)) if bitcos_params else 0.0
    bitcos_total_bpw = float(bitcos_total_bytes * 8.0 / max(1, bitcos_params)) if bitcos_params else 0.0
    bitcos_sparsity = float(1.0 - bitcos_nnz / max(1, bitcos_params)) if bitcos_params else 0.0

    return {
        "status": "PASS" if not errors else "FAIL",
        "errors": errors,
        "file_bytes": file_size,
        "payload_start": payload_start,
        "payload_start_aligned_64": (payload_start % ALIGN_BYTES == 0),
        "tensor_count": len(descriptors),
        "v25_tensor_count": v25_tensor_count,
        "v25_exact_bit_parity": v25_exact_bit_parity,
        "total_params": total_params,
        "overall_bpw": round(float(file_size * 8.0 / max(1, total_params)), 4),
        "bitcos_exact_bit_parity": bitcos_exact_bit_parity,
        "bitcos_sparsity": round(bitcos_sparsity, 4),
        "bitcos_stream_bpw": round(bitcos_stream_bpw, 4),
        "bitcos_total_bpw": round(bitcos_total_bpw, 4),
        "max_exact_ref_err": max_ref_err,
        "dtype_breakdown": dtype_stats,
    }


# ============================================================================
# Self-Test & CLI
# ============================================================================


def run_self_test() -> Dict[str, Any]:
    """Verify all 6 codecs, TinyApexSmokeConfig v2.0 & v2.5 export + strict parity audit."""
    t0 = time.perf_counter()
    rng = np.random.default_rng(7)

    # 1. Standalone round-trip checks for all 6 dtypes
    w_lin = rng.laplace(0.0, 0.05, size=(16, 256)).astype(np.float32)
    raw_i2, s_i2, _, _ = pack_i2_s(w_lin)
    w_i2 = unpack_i2_s(raw_i2, w_lin.shape, s_i2)
    raw_i2_2, _, _, _ = pack_i2_s(w_i2)
    assert raw_i2 == raw_i2_2, "I2_S round-trip mismatch"

    raw_q4, _, g4, m4 = pack_q4_g256(w_lin)
    w_q4 = unpack_q4_g256(raw_q4, w_lin.shape, g4)
    assert abs(m4["bpw"] - 4.125) < 1e-6, f"Q4_G256 bpw={m4['bpw']} != 4.125"
    assert float(np.max(np.abs(w_lin - w_q4))) < float(np.max(np.abs(w_lin))) * 0.25

    raw_q6, _, g6, m6 = pack_q6_g256(w_lin)
    w_q6 = unpack_q6_g256(raw_q6, w_lin.shape, g6)
    assert abs(m6["bpw"] - 6.125) < 1e-6, f"Q6_G256 bpw={m6['bpw']} != 6.125"
    assert float(np.max(np.abs(w_lin - w_q6))) < float(np.max(np.abs(w_lin))) * 0.06

    atoms = np.where(rng.integers(0, 2, size=(20, 256)) == 1, 1.0, -1.0).astype(np.float32)
    raw_b1, _, _, _ = pack_bit1(atoms)
    atoms_rec = unpack_bit1(raw_b1, atoms.shape)
    assert np.array_equal(atoms, atoms_rec), "BIT1 sign atom parity mismatch"

    # 2. Full TinyApexSmokeConfig export + strict audit (v2.5 enabled, v2.0 legacy, & boundary_guard_int4)
    with tempfile.TemporaryDirectory(prefix="pfrt_v2_test_") as td:
        smoke_path = Path(td) / "tiny_apex_smoke_v25.pfrt"
        cfg = TinyApexSmokeConfig()
        ref_weights = build_smoke_weights(cfg, seed=42, include_v25=True)
        exp_summary = export_pfrt_v2(
            smoke_path, cfg, ref_weights, linear_dtype="BITCOS", include_v25=True
        )
        audit = audit_pfrt_v2(smoke_path, reference_weights=ref_weights)
        assert audit["status"] == "PASS", f"v2.5 Audit failed: {audit['errors']}"
        assert audit["bitcos_exact_bit_parity"] is True
        assert audit["v25_exact_bit_parity"] is True
        assert audit["v25_tensor_count"] == 4 * 7 * 3 + 4 + 4 + 1  # 93 v2.5 tensors on 4-layer smoke
        assert audit["payload_start_aligned_64"] is True
        assert audit["max_exact_ref_err"] == 0.0, f"Non-zero exact ref err: {audit['max_exact_ref_err']}"
        assert 1.35 <= audit["bitcos_stream_bpw"] <= 1.65, f"Unexpected BITCOS bpw: {audit['bitcos_stream_bpw']}"

        # Verify bit-exact reload of ALL v2.5 tensors (including logical-reshaped dtr_q2!)
        hdr, loaded = load_pfrt_v2(smoke_path)
        assert len(loaded) == audit["tensor_count"]
        assert np.array_equal(loaded["sccbb.atoms"], ref_weights["sccbb.atoms"])
        for v25_k in (
            "xhc.mix_logits",
            "xhc.read_w",
            "xhc.router_w",
            "xhc.attnres_q",
            "lprm.w1",
            "lprm.b1",
            "lprm.w2",
            "lprm.b2",
            "infiloop.beta",
            "layers.0.self_attn.q_proj.dtr_cols",
            "layers.0.self_attn.q_proj.dtr_q2",
            "layers.0.self_attn.q_proj.dtr_s2",
        ):
            assert v25_k in loaded, f"Missing reloaded v2.5 tensor {v25_k}"
            assert loaded[v25_k].shape == ref_weights[v25_k].shape, f"Shape drift on {v25_k}"
            assert np.array_equal(loaded[v25_k], ref_weights[v25_k]), f"Bit mismatch on {v25_k}"

        # Also test legacy include_v25=False export
        legacy_path = Path(td) / "tiny_apex_legacy_v20.pfrt"
        export_smoke_pfrt_v2(legacy_path, seed=42, boundary_guard_int4=False, include_v25=False)
        audit_leg = audit_pfrt_v2(legacy_path)
        assert audit_leg["status"] == "PASS", f"Legacy audit failed: {audit_leg['errors']}"
        assert audit_leg["v25_tensor_count"] == 0

        # Also test standalone helper `export_smoke_pfrt_v2` with boundary_guard_int4=True
        bg_path = Path(td) / "tiny_apex_bg.pfrt"
        export_smoke_pfrt_v2(bg_path, seed=42, boundary_guard_int4=True, include_v25=True)
        audit_bg = audit_pfrt_v2(bg_path)
        assert audit_bg["status"] == "PASS", f"Boundary-guard audit failed: {audit_bg['errors']}"

    return {
        "status": "PASS",
        "smoke_export_bytes": exp_summary["file_bytes"],
        "smoke_tensor_count": audit["tensor_count"],
        "v25_tensor_count": audit["v25_tensor_count"],
        "v25_exact_bit_parity": audit["v25_exact_bit_parity"],
        "max_exact_ref_err": audit["max_exact_ref_err"],
        "smoke_total_params": audit["total_params"],
        "overall_bpw": audit["overall_bpw"],
        "bitcos_sparsity": audit["bitcos_sparsity"],
        "bitcos_stream_bpw": audit["bitcos_stream_bpw"],
        "bitcos_total_bpw": audit["bitcos_total_bpw"],
        "q6_g256_bpw": m6["bpw"],
        "q4_g256_bpw": m4["bpw"],
        "legacy_v20_audit": audit_leg["status"],
        "boundary_guard_audit": audit_bg["status"],
        "elapsed_sec": round(time.perf_counter() - t0, 4),
    }


def _build_cli() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Export & strictly audit `.pfrt` v2 binaries")
    p.add_argument("--smoke-out", type=Path, default=None, help="Export TinyApexSmokeConfig .pfrt v2 to path")
    p.add_argument("--audit", type=Path, default=None, help="Run strict parity audit on an existing .pfrt v2 file")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--boundary-guard-int4", action="store_true")
    p.add_argument("--linear-dtype", choices=["BITCOS", "I2_S"], default="BITCOS")
    p.add_argument("--no-v25", action="store_true", help="Export legacy v2.0 canonical tensors only")
    p.add_argument("--mode", choices=["express", "full"], default="express")
    p.add_argument("--self-test", action="store_true")
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _build_cli().parse_args(argv)
    if args.self_test:
        print(json.dumps(run_self_test(), indent=2))
        return 0
    if args.smoke_out is not None:
        summary = export_smoke_pfrt_v2(
            args.smoke_out,
            seed=args.seed,
            boundary_guard_int4=args.boundary_guard_int4,
            linear_dtype=args.linear_dtype,
            include_v25=not args.no_v25,
        )
        audit = audit_pfrt_v2(args.smoke_out)
        print(json.dumps({"export": summary, "audit": audit}, indent=2))
        return 0 if audit["status"] == "PASS" else 1
    if args.audit is not None:
        audit = audit_pfrt_v2(args.audit)
        print(json.dumps(audit, indent=2))
        return 0 if audit["status"] == "PASS" else 1
    raise SystemExit("Pass --self-test, --smoke-out PATH, or --audit PATH")


if __name__ == "__main__":
    raise SystemExit(main())
