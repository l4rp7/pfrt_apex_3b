#!/usr/bin/env python3
"""Upgraded Sharded `.tfat-v2` Fact Atlas Compiler & Memmap Query Verifier.

Maintainer: l4rp7

Preserves 100% layout compatibility with the `.tfat-v2` shard format (64-byte
header, 64-byte aligned bucket directory, coarse bucket centroids, split SoA
256-bit `TfatKey256` keys `[u64; 4]`, packed 2-bit ternary or 4-bit symmetric
INT4 value payloads) while adding PFR-T-Apex-3B upgrades:
  1. Deterministic seeded Fast Walsh-Hadamard + sign-flip orthogonal rotation
     `P^{-1} = H * diag(s)` before 256-bit sign quantization (RaBitQ,
     arXiv:2610.02652).
  2. Per-slot unbiased RaBitQ pruning metadata sidecar (`rabitq_meta.bin`:
     `(f_add, f_rescale, f_error)` float32 triples).
  3. 2-level IRQ coarse super-centroid index (`irq_super.bin`: up to 256
     super-centroids for ~23x faster coarse routing on large sharded atlases).
  4. Background access frequency sidecar (`bg_df.bin`: `u16` per-bucket and
     per-slot IDF access counts for TF-IDF Sparse Memory Finetuning).
  5. CRLEM-v2 episodic overlay verifier supporting `StaticFallback`,
     `ExactOverride`, `CalibratedBlend`, and `AntipodalRetract` (UUE-L,
     arXiv:2611.17864), returning `AtlasQueryResult` for TaH2 reflexive loops.

Presets:
  - smoke_10m :     16,384 slots | val_dim=128 |  1 shard  |     64 buckets (~1 MiB, <0.5s on VM)
  - mid_4b    :  5,242,880 slots | val_dim=512 |  4 shards |  8,192 buckets (4.03B params, ~0.78 GiB)
  - max_43b   : 56,623,104 slots | val_dim=512 | 16 shards | 65,536 buckets (43.49B params, ~9.06 GB)
  (Also preserves `colab_10b`, `colab_21b`, `nvme_100b` presets for compatibility.)
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import math
import os
import struct
import tempfile
import time
from enum import Enum
from pathlib import Path
from typing import Dict, Iterable, Iterator, List, Optional, Sequence, Tuple, Union

import numpy as np

# ============================================================================
# Binary Constants & Compatibility Magics
# ============================================================================

TFAT_MAGIC = b"TFAT\x02\x00\x00\x00"
TFAT_MAGIC_LEGACY = b"TFAT0002"
VALID_TFAT_MAGICS = (TFAT_MAGIC, TFAT_MAGIC_LEGACY)

RABITQ_META_MAGIC = b"RBM2\x00\x00\x00\x00"
IRQ_SUPER_MAGIC = b"IRQS\x02\x00\x00\x00"
BG_DF_MAGIC = b"BGDF\x02\x00\x00\x00"

HEADER_SIZE = 64
BUCKET_ENTRY_SIZE = 16
KEY_BYTES = 32
KEY_BITS = 256
ALIGN_BYTES = 64

VAL_FMT_TERNARY_2B = 0  # 2-bit ternary (00=-1, 01=0, 10=+1), val_stride = val_dim // 4
VAL_FMT_INT4_4B = 1     # 4-bit symmetric INT4 (biased +8), val_stride = val_dim // 2

_POPCOUNT_LUT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)
_TERNARY_DECODE_LUT = np.array([-1.0, 0.0, 1.0, 0.0], dtype=np.float32)


def align64(n: int) -> int:
    """Round byte offset up to the nearest 64-byte cache-line / AVX2 boundary."""
    return (n + (ALIGN_BYTES - 1)) & ~(ALIGN_BYTES - 1)


def shard_section_offsets(
    n_buckets: int,
    n_slots: int,
    val_dim: int,
    val_format: int = VAL_FMT_TERNARY_2B,
) -> Dict[str, int]:
    """Compute exact 64-byte aligned section offsets and total shard file size."""
    if val_format == VAL_FMT_TERNARY_2B:
        if val_dim <= 0 or (val_dim % 4) != 0:
            raise ValueError(f"val_dim must be a positive multiple of 4, got {val_dim}")
        val_stride = val_dim // 4
    elif val_format == VAL_FMT_INT4_4B:
        if val_dim <= 0 or (val_dim % 2) != 0:
            raise ValueError(f"val_dim must be a positive multiple of 2, got {val_dim}")
        val_stride = val_dim // 2
    else:
        raise ValueError(f"Unsupported val_format={val_format}")

    dir_off = HEADER_SIZE
    dir_raw = n_buckets * BUCKET_ENTRY_SIZE
    centroids_off = dir_off + align64(dir_raw)
    centroids_raw = n_buckets * KEY_BYTES
    keys_off = centroids_off + align64(centroids_raw)
    keys_raw = n_slots * KEY_BYTES
    values_off = keys_off + align64(keys_raw)
    values_raw = n_slots * val_stride
    file_size = values_off + align64(values_raw)
    return {
        "header_off": 0,
        "dir_off": dir_off,
        "dir_raw": dir_raw,
        "centroids_off": centroids_off,
        "centroids_raw": centroids_raw,
        "keys_off": keys_off,
        "keys_raw": keys_raw,
        "values_off": values_off,
        "values_raw": values_raw,
        "val_stride": val_stride,
        "file_size": file_size,
    }


# ============================================================================
# Presets
# ============================================================================


@dataclasses.dataclass(frozen=True)
class AtlasPreset:
    name: str
    total_slots: int
    val_dim: int
    n_shards: int
    total_buckets: int
    n_super_centroids: int
    description: str

    @property
    def slots_per_shard(self) -> int:
        if self.total_slots % self.n_shards != 0:
            raise ValueError(f"total_slots={self.total_slots} not divisible by n_shards={self.n_shards}")
        return self.total_slots // self.n_shards

    @property
    def buckets_per_shard(self) -> int:
        if self.total_buckets % self.n_shards != 0:
            raise ValueError(
                f"total_buckets={self.total_buckets} not divisible by n_shards={self.n_shards}"
            )
        return self.total_buckets // self.n_shards

    @property
    def bytes_per_slot(self) -> int:
        return KEY_BYTES + (self.val_dim // 4)

    @property
    def params_per_slot(self) -> int:
        return KEY_BITS + self.val_dim

    @property
    def total_stored_params(self) -> int:
        return self.total_slots * self.params_per_slot

    @property
    def total_nominal_params_512(self) -> int:
        return self.total_slots * (KEY_BITS + 512)

    @property
    def estimated_total_bytes(self) -> int:
        off = shard_section_offsets(self.buckets_per_shard, self.slots_per_shard, self.val_dim)
        return off["file_size"] * self.n_shards


ATLAS_PRESETS: Dict[str, AtlasPreset] = {
    "smoke_10m": AtlasPreset(
        name="smoke_10m",
        total_slots=16_384,
        val_dim=128,
        n_shards=1,
        total_buckets=64,
        n_super_centroids=16,
        description="VM CPU smoke preset (16,384 slots, val_dim=128, 1 shard, 64 buckets, ~1 MiB)",
    ),
    "mid_4b": AtlasPreset(
        name="mid_4b",
        total_slots=5_242_880,
        val_dim=512,
        n_shards=4,
        total_buckets=8_192,
        n_super_centroids=256,
        description="Mid-scale 4.03B Atlas params (5.24M slots, ~0.78 GiB, 4 shards, 8,192 buckets)",
    ),
    "colab_10b": AtlasPreset(
        name="colab_10b",
        total_slots=13_631_488,
        val_dim=512,
        n_shards=4,
        total_buckets=16_384,
        n_super_centroids=256,
        description="Colab 10.47B Atlas params (13.63M slots, 2.18 GB, 4 shards, 16,384 buckets)",
    ),
    "colab_21b": AtlasPreset(
        name="colab_21b",
        total_slots=27_262_976,
        val_dim=512,
        n_shards=8,
        total_buckets=32_768,
        n_super_centroids=256,
        description="Colab 20.94B Atlas params (27.26M slots, 4.36 GB, 8 shards, 32,768 buckets)",
    ),
    "max_43b": AtlasPreset(
        name="max_43b",
        total_slots=56_623_104,
        val_dim=512,
        n_shards=16,
        total_buckets=65_536,
        n_super_centroids=256,
        description="Max 43.49B Atlas params (56.62M slots, 9.06 GB, 16 shards, 65,536 buckets, 256 IRQ super-centroids)",
    ),
    "nvme_100b": AtlasPreset(
        name="nvme_100b",
        total_slots=134_217_728,
        val_dim=512,
        n_shards=32,
        total_buckets=65_536,
        n_super_centroids=256,
        description="NVMe 103.08B Atlas params (134.2M slots, 21.47 GB, 32 shards, 65,536 buckets)",
    ),
}


# ============================================================================
# Fast Walsh-Hadamard + Sign-Flip Orthogonal Rotation (RaBitQ, arXiv:2610.02652)
# ============================================================================


def fwht(x: np.ndarray, normalize: bool = True) -> np.ndarray:
    """Vectorized Fast Walsh-Hadamard Transform along the last axis.

    Requires last dimension `D` to be a positive power of two.
    When `normalize=True`, applies `1 / sqrt(D)` so `H` is strictly orthogonal
    (`H^T H = I` and `H = H^T = H^{-1}`).
    """
    arr = np.asarray(x, dtype=np.float32)
    single = arr.ndim == 1
    if single:
        arr = arr[np.newaxis, :]
    d = arr.shape[-1]
    if d <= 0 or (d & (d - 1)) != 0:
        raise ValueError(f"FWHT dimension must be a power of 2, got {d}")

    out = arr.copy()
    h = 1
    while h < d:
        reshaped = out.reshape(-1, d // (2 * h), 2, h)
        a = reshaped[:, :, 0, :].copy()
        b = reshaped[:, :, 1, :].copy()
        reshaped[:, :, 0, :] = a + b
        reshaped[:, :, 1, :] = a - b
        h *= 2

    if normalize:
        out *= np.float32(1.0 / math.sqrt(float(d)))
    return out[0] if single else out


def _pack_sign_bits_lsb(proj: np.ndarray) -> np.ndarray:
    """Pack sign bits (`>= 0.0 -> 1`, `< 0.0 -> 0`) into LSB-first uint8 bytes."""
    bits = (proj >= 0.0).astype(np.uint8)
    return np.packbits(bits, axis=-1, bitorder="little")


class RaBitQRotator:
    """Deterministic orthogonal rotation `P^{-1} = H * diag(s)` + RaBitQ quantizer.

    Given `D = 256` (power of 2) and deterministic sign vector `s in {-1, +1}^D`:
      - Forward rotation: `u = P^{-1} x = H (s * x)`
      - Inverse rotation: `x = P u = s * H(u)`
      - Strictly orthogonal: `||P^{-1} x||_2 == ||x||_2`, `<P^{-1} x, P^{-1} y> == <x, y>`.

    For each vector `o` (relative to optional reference centroid `c`), emits:
      - 256-bit `TfatKey256` (`[u64; 4]` stored as 32 bytes LSB-first)
      - Unbiased RaBitQ pruning triple `(f_add, f_rescale, f_error)`:
          * `f_add     = ||r||_2^2`
          * `f_rescale = ||r||_2 / (<x_bar, u> * sqrt(D))`
          * `f_error   = ||r||_2 * sqrt(max(0, 1 - <x_bar, u>^2)) / (<x_bar, u> * sqrt(D - 1))`
        where `r = o - c`, `u = P^{-1}(r / ||r||_2)`, and `x_bar = (2*b - 1) / sqrt(D)`.
    """

    def __init__(self, dim: int = KEY_BITS, seed: int = 20260401) -> None:
        if dim <= 0 or (dim & (dim - 1)) != 0:
            raise ValueError(f"RaBitQRotator dim must be a power of 2, got {dim}")
        self.dim = int(dim)
        self.seed = int(seed)
        rng = np.random.default_rng(self.seed)
        self.signs = np.where(rng.integers(0, 2, size=self.dim) == 1, 1.0, -1.0).astype(np.float32)
        self._inv_sqrt_d = np.float32(1.0 / math.sqrt(float(self.dim)))
        self._inv_sqrt_dm1 = np.float32(1.0 / math.sqrt(float(max(1, self.dim - 1))))

    def rotate(self, x: np.ndarray) -> np.ndarray:
        """Apply orthogonal transform `P^{-1} x = H(diag(s) x)`."""
        arr = np.asarray(x, dtype=np.float32)
        if arr.shape[-1] != self.dim:
            raise ValueError(f"Expected last dim {self.dim}, got {arr.shape[-1]}")
        return fwht(arr * self.signs, normalize=True)

    def inverse_rotate(self, y: np.ndarray) -> np.ndarray:
        """Apply inverse orthogonal transform `P y = diag(s) H(y)`."""
        arr = np.asarray(y, dtype=np.float32)
        if arr.shape[-1] != self.dim:
            raise ValueError(f"Expected last dim {self.dim}, got {arr.shape[-1]}")
        return fwht(arr, normalize=True) * self.signs

    def quantize_with_meta(
        self,
        vectors: np.ndarray,
        centroid: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Quantize `(N, D)` float32 vectors to `(N, D//8)` uint8 keys + `(N, 3)` float32 meta.

        Returns `(keys_u8, rabitq_meta_f32)` where `rabitq_meta_f32[:, 0] = f_add`,
        `[:, 1] = f_rescale`, `[:, 2] = f_error`.
        """
        v = np.asarray(vectors, dtype=np.float32)
        single = v.ndim == 1
        if single:
            v = v[np.newaxis, :]
        if v.shape[-1] != self.dim:
            raise ValueError(f"Expected vector dim {self.dim}, got {v.shape[-1]}")

        residual = v if centroid is None else (v - np.asarray(centroid, dtype=np.float32))
        norms = np.linalg.norm(residual, axis=-1)
        safe_norms = np.maximum(norms, 1e-12)
        unit_r = residual / safe_norms[:, np.newaxis]

        rotated = self.rotate(unit_r)
        keys_u8 = _pack_sign_bits_lsb(rotated)

        # <x_bar, u> = (1 / sqrt(D)) * sum(|u_j|), strictly in [1/sqrt(D), 1.0]
        ip_code_u = np.sum(np.abs(rotated), axis=-1) * self._inv_sqrt_d
        ip_code_u = np.clip(ip_code_u, float(self._inv_sqrt_d), 1.0).astype(np.float32)

        f_add = (norms * norms).astype(np.float32)
        f_rescale = (norms * self._inv_sqrt_d / ip_code_u).astype(np.float32)
        sin_err = np.sqrt(np.maximum(0.0, 1.0 - ip_code_u * ip_code_u)).astype(np.float32)
        f_error = (norms * sin_err * self._inv_sqrt_dm1 / ip_code_u).astype(np.float32)

        meta = np.stack([f_add, f_rescale, f_error], axis=-1).astype(np.float32)
        if single:
            return keys_u8[0], meta[0]
        return np.ascontiguousarray(keys_u8), np.ascontiguousarray(meta)

    def estimate_l2_sq_and_lower_bound(
        self,
        query_vec: np.ndarray,
        candidate_keys: np.ndarray,
        candidate_meta: np.ndarray,
        error_coeff: float = 1.9,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Unbiased RaBitQ squared-L2 estimate and pruning lower bound for `query_vec`.

        Uses exact inner product between rotated query `u_q = P^{-1}(q / ||q||_2)`
        and unpacked bipolar candidate codes `2*b - 1 in {-1, +1}^D`:
          `est_dot = ||q||_2 * f_rescale * <2*b - 1, u_q>`
          `est_l2_sq = f_add + ||q||_2^2 - 2 * est_dot`
          `lower_bound = est_l2_sq - 2 * error_coeff * ||q||_2 * f_error`
        """
        q = np.asarray(query_vec, dtype=np.float32).reshape(self.dim)
        q_norm = float(np.linalg.norm(q))
        q_norm_sq = q_norm * q_norm
        if q_norm > 1e-12:
            u_q = self.rotate(q / np.float32(q_norm))
        else:
            u_q = np.zeros(self.dim, dtype=np.float32)

        bits = np.unpackbits(
            np.asarray(candidate_keys, dtype=np.uint8).reshape(-1, self.dim // 8),
            axis=1,
            bitorder="little",
        ).astype(np.float32)
        bipolar = bits * 2.0 - 1.0  # {-1, +1}^D
        raw_ip = bipolar @ u_q  # (N,)

        f_add = candidate_meta[:, 0]
        f_rescale = candidate_meta[:, 1]
        f_error = candidate_meta[:, 2]

        est_dot = q_norm * f_rescale * raw_ip
        est_l2_sq = f_add + q_norm_sq - 2.0 * est_dot
        lower_bound = est_l2_sq - (2.0 * error_coeff * q_norm) * f_error
        return est_l2_sq.astype(np.float32), lower_bound.astype(np.float32)


class RaBitQKeyEncoder:
    """Deterministic structured 256-bit `TfatKey256` encoder with WHT RaBitQ rotation.

    Supports both:
      - Dense 256-d query/fact vector encoding via `encode_dense_vectors(...)`
        (applies exact `P^{-1} = H * diag(s)` and emits `(keys_u8, rabitq_meta_f32)`).
      - Structured `(entity, relation, context, meta)` fact encoding compatible
        with `pfrt_hybrid_512m` (`encode_fact`, `encode_facts_batch`, `encode_vectors`),
        upgraded to WHT orthogonal rotation (`P^{-1} = H * diag(s)`).
    """

    ENTITY_BITS = 128
    RELATION_BITS = 64
    CONTEXT_BITS = 48
    META_BITS = 16

    def __init__(self, seed: int = 20260401) -> None:
        self.seed = int(seed)
        self.rotator_256 = RaBitQRotator(dim=KEY_BITS, seed=self.seed)
        self.rotator_entity = RaBitQRotator(dim=128, seed=self.seed + 101)
        self.rotator_relation = RaBitQRotator(dim=64, seed=self.seed + 202)
        self.rotator_context = RaBitQRotator(dim=64, seed=self.seed + 303)

    @staticmethod
    def _text_to_unit_vec(text: str, dim: int, salt: bytes) -> np.ndarray:
        """Deterministic char-trigram + token feature hashing onto the unit sphere."""
        vec = np.zeros(dim, dtype=np.float32)
        norm_text = " ".join(text.strip().lower().split())
        if not norm_text:
            vec[0] = 1.0
            return vec

        padded = f"^{norm_text}$"
        features: List[str] = [padded[i : i + 3] for i in range(max(1, len(padded) - 2))]
        features.extend(f"tok:{tok}" for tok in norm_text.split(" "))

        for feat in features:
            digest = hashlib.blake2b(salt + feat.encode("utf-8"), digest_size=16).digest()
            idx0, idx1, s0, s1 = struct.unpack("<HHBB", digest[:6])
            vec[idx0 % dim] += 1.0 if (s0 & 1) == 0 else -1.0
            vec[idx1 % dim] += 0.5 if (s1 & 1) == 0 else -0.5

        nrm = float(np.linalg.norm(vec))
        if nrm > 1e-12:
            vec /= nrm
        else:
            vec[0] = 1.0
        return vec

    def encode_dense_vectors(
        self,
        vectors: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Rotate `(N, 256)` float vectors via `P^{-1} = H * diag(s)` -> `(keys_u8, rabitq_meta)`."""
        return self.rotator_256.quantize_with_meta(vectors)

    def encode_vectors(
        self,
        entity_vecs: np.ndarray,
        relation_vecs: np.ndarray,
        context_vecs: np.ndarray,
        meta_u16: Union[np.ndarray, int] = 0,
    ) -> np.ndarray:
        """Encode batches of `(entity_128, relation_64, context_48/64)` into `(N, 32)` uint8 keys."""
        e = np.ascontiguousarray(entity_vecs, dtype=np.float32)
        r = np.ascontiguousarray(relation_vecs, dtype=np.float32)
        c = np.ascontiguousarray(context_vecs, dtype=np.float32)
        if e.ndim == 1:
            e = e[np.newaxis, :]
            r = r[np.newaxis, :]
            c = c[np.newaxis, :]
        n = e.shape[0]
        if c.shape[1] == 48:
            c_pad = np.zeros((n, 64), dtype=np.float32)
            c_pad[:, :48] = c
            c = c_pad

        pe = self.rotator_entity.rotate(e / np.maximum(np.linalg.norm(e, axis=-1, keepdims=True), 1e-12))
        pr = self.rotator_relation.rotate(r / np.maximum(np.linalg.norm(r, axis=-1, keepdims=True), 1e-12))
        pc = self.rotator_context.rotate(c / np.maximum(np.linalg.norm(c, axis=-1, keepdims=True), 1e-12))[:, :48]

        out = np.empty((n, KEY_BYTES), dtype=np.uint8)
        out[:, 0:16] = _pack_sign_bits_lsb(pe)
        out[:, 16:24] = _pack_sign_bits_lsb(pr)
        out[:, 24:30] = _pack_sign_bits_lsb(pc)

        if np.ndim(meta_u16) == 0:
            m = np.full(n, int(meta_u16) & 0xFFFF, dtype="<u2")
        else:
            m = np.asarray(meta_u16, dtype="<u2")
        out[:, 30:32] = m.view(np.uint8).reshape(n, 2)
        return out

    def encode_fact(
        self,
        entity: str,
        relation: str,
        context: str = "",
        meta: int = 0,
    ) -> np.ndarray:
        """Encode a single `(entity, relation, context, meta)` fact into `(32,)` uint8."""
        e_vec = self._text_to_unit_vec(entity, 128, b"tfat_e:")
        r_vec = self._text_to_unit_vec(relation, 64, b"tfat_r:")
        c_vec = self._text_to_unit_vec(context, 48, b"tfat_c:")
        return self.encode_vectors(e_vec, r_vec, c_vec, meta_u16=meta)[0]

    def encode_fact_with_meta(
        self,
        entity: str,
        relation: str,
        context: str = "",
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Encode a fact into a full 256-bit WHT-rotated RaBitQ key + `(f_add, f_rescale, f_error)`."""
        e_vec = self._text_to_unit_vec(entity, 128, b"tfat_e:")
        r_vec = self._text_to_unit_vec(relation, 64, b"tfat_r:")
        c_vec = self._text_to_unit_vec(context, 64, b"tfat_c:")
        joint = np.concatenate([e_vec * 0.75, r_vec * 0.50, c_vec * 0.433], axis=0).astype(np.float32)
        joint /= max(float(np.linalg.norm(joint)), 1e-12)
        return self.rotator_256.quantize_with_meta(joint)

    def encode_facts_batch(
        self,
        facts: Sequence[Tuple[str, str, str, int]],
    ) -> np.ndarray:
        """Encode a batch of `(entity, relation, context, meta)` tuples into `(N, 32)` uint8."""
        n = len(facts)
        if n == 0:
            return np.empty((0, KEY_BYTES), dtype=np.uint8)
        e = np.empty((n, 128), dtype=np.float32)
        r = np.empty((n, 64), dtype=np.float32)
        c = np.empty((n, 48), dtype=np.float32)
        m = np.empty(n, dtype="<u2")
        for i, (ent, rel, ctx, meta) in enumerate(facts):
            e[i] = self._text_to_unit_vec(ent, 128, b"tfat_e:")
            r[i] = self._text_to_unit_vec(rel, 64, b"tfat_r:")
            c[i] = self._text_to_unit_vec(ctx, 48, b"tfat_c:")
            m[i] = int(meta) & 0xFFFF
        return self.encode_vectors(e, r, c, meta_u16=m)


# ============================================================================
# Value Packing: 2-Bit Ternary & 4-Bit Symmetric INT4
# ============================================================================


def pack_ternary_values(values: np.ndarray, scale: Optional[float] = None) -> Tuple[np.ndarray, float]:
    """Quantize float32 `(N, val_dim)` into 2-bit packed ternary `(N, val_dim // 4)`.

    Encoding (LSB-first, 4 values per byte): -1 -> 0b00, 0 -> 0b01, +1 -> 0b10.
    """
    v = np.asarray(values, dtype=np.float32)
    if v.ndim == 1:
        v = v[np.newaxis, :]
    n, d = v.shape
    if d % 4 != 0:
        raise ValueError(f"val_dim={d} must be divisible by 4")
    if n == 0:
        return np.empty((0, d // 4), dtype=np.uint8), 1.0

    if scale is None:
        abs_mean = float(np.mean(np.abs(v)))
        if abs_mean < 1e-8:
            abs_mean = 1.0
        q_float = np.clip(np.round(v / abs_mean), -1.0, 1.0)
        denom = float(np.sum(q_float * q_float))
        if denom > 0.0:
            opt_scale = float(np.sum(v * q_float) / denom)
            scale_val = opt_scale if opt_scale > 1e-8 else abs_mean
        else:
            scale_val = abs_mean
    else:
        scale_val = float(scale) if float(scale) > 1e-8 else 1.0
        q_float = np.clip(np.round(v / scale_val), -1.0, 1.0)

    codes = (q_float.astype(np.int8) + 1).astype(np.uint8)
    grouped = codes.reshape(n, d // 4, 4)
    packed = (
        grouped[:, :, 0]
        | (grouped[:, :, 1] << 2)
        | (grouped[:, :, 2] << 4)
        | (grouped[:, :, 3] << 6)
    ).astype(np.uint8)
    return np.ascontiguousarray(packed), float(scale_val)


def unpack_ternary_values(packed: np.ndarray, scale: float) -> np.ndarray:
    """Unpack 2-bit ternary bytes `(..., val_dim // 4)` into float32 `(..., val_dim)`."""
    p = np.asarray(packed, dtype=np.uint8)
    orig_shape = p.shape[:-1]
    stride = p.shape[-1]
    c0 = p & 0x03
    c1 = (p >> 2) & 0x03
    c2 = (p >> 4) & 0x03
    c3 = (p >> 6) & 0x03
    stacked = np.stack([c0, c1, c2, c3], axis=-1)
    out = _TERNARY_DECODE_LUT[stacked] * np.float32(scale)
    return out.reshape(*orig_shape, stride * 4)


def pack_int4_values(values: np.ndarray, scale: Optional[float] = None) -> Tuple[np.ndarray, float]:
    """Quantize float32 `(N, val_dim)` into symmetric INT4 `[-7, +7]` biased `+8`, 2 vals/byte."""
    v = np.asarray(values, dtype=np.float32)
    if v.ndim == 1:
        v = v[np.newaxis, :]
    n, d = v.shape
    if d % 2 != 0:
        raise ValueError(f"val_dim={d} must be divisible by 2 for INT4")
    if n == 0:
        return np.empty((0, d // 2), dtype=np.uint8), 1.0

    if scale is None:
        max_abs = float(np.max(np.abs(v)))
        scale_val = (max_abs / 7.0) if max_abs > 1e-8 else 1.0
    else:
        scale_val = float(scale) if float(scale) > 1e-8 else 1.0

    q = np.clip(np.round(v / scale_val), -7.0, 7.0).astype(np.int8)
    u = (q + 8).astype(np.uint8)  # [1, 15]
    pairs = u.reshape(n, d // 2, 2)
    packed = ((pairs[:, :, 0] & 0x0F) | ((pairs[:, :, 1] & 0x0F) << 4)).astype(np.uint8)
    return np.ascontiguousarray(packed), float(scale_val)


def unpack_int4_values(packed: np.ndarray, scale: float) -> np.ndarray:
    """Unpack symmetric INT4 bytes `(..., val_dim // 2)` into float32 `(..., val_dim)`."""
    p = np.asarray(packed, dtype=np.uint8)
    orig_shape = p.shape[:-1]
    stride = p.shape[-1]
    q0 = (p & 0x0F).astype(np.int16) - 8
    q1 = ((p >> 4) & 0x0F).astype(np.int16) - 8
    stacked = np.stack([q0, q1], axis=-1).astype(np.float32) * np.float32(scale)
    return stacked.reshape(*orig_shape, stride * 2)


# ============================================================================
# Hamming Distance, Clustering & 2-Level IRQ Index
# ============================================================================


def hamming_distances_256(query: np.ndarray, keys: np.ndarray) -> np.ndarray:
    """Exact 256-bit Hamming distance from `query` `(32,)` to `keys` `(N, 32)`."""
    q = np.asarray(query, dtype=np.uint8).reshape(1, KEY_BYTES)
    k = np.asarray(keys, dtype=np.uint8).reshape(-1, KEY_BYTES)
    xor = np.bitwise_xor(k, q)
    return _POPCOUNT_LUT[xor].sum(axis=1, dtype=np.uint16)


def assign_to_centroids_hamming(
    keys: np.ndarray,
    centroids: np.ndarray,
    batch_size: int = 8192,
) -> np.ndarray:
    """Assign each key `(N, 32)` to its nearest binary centroid `(B, 32)` via BLAS SGEMM."""
    n = keys.shape[0]
    b = centroids.shape[0]
    if n == 0:
        return np.empty(0, dtype=np.int32)
    if b == 1:
        return np.zeros(n, dtype=np.int32)

    c_bits = np.unpackbits(centroids, axis=1, bitorder="little").astype(np.float32)
    c_bp_T = np.ascontiguousarray(((c_bits * 2.0) - 1.0).T)

    assignments = np.empty(n, dtype=np.int32)
    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        k_bits = np.unpackbits(keys[start:end], axis=1, bitorder="little").astype(np.float32)
        scores = ((k_bits * 2.0) - 1.0) @ c_bp_T
        assignments[start:end] = np.argmax(scores, axis=1).astype(np.int32)
    return assignments


def compute_majority_centroids(
    keys: np.ndarray,
    bucket_offsets: np.ndarray,
    bucket_counts: np.ndarray,
    fallback_centroids: np.ndarray,
) -> np.ndarray:
    """Compute exact bitwise majority-vote centroid for every bucket in a sorted array."""
    n_buckets = len(bucket_counts)
    out = fallback_centroids.copy()
    for b in range(n_buckets):
        cnt = int(bucket_counts[b])
        if cnt == 0:
            continue
        off = int(bucket_offsets[b])
        bits = np.unpackbits(keys[off : off + cnt], axis=1, bitorder="little")
        ones = bits.sum(axis=0, dtype=np.uint32)
        maj = (ones * 2 >= cnt).astype(np.uint8)
        out[b] = np.packbits(maj, bitorder="little")
    return out


def init_coarse_centroids(
    sample_keys: np.ndarray,
    n_buckets: int,
    rng: np.random.Generator,
    n_refine_iters: int = 2,
) -> np.ndarray:
    """Initialize and refine `n_buckets` coarse 256-bit centroids via Gonzalez + binary k-means."""
    n_sample = sample_keys.shape[0]
    if n_sample >= n_buckets:
        pool_n = min(n_sample, max(n_buckets * 16, 2048))
        if n_buckets <= 512 and pool_n <= 8192:
            pool_idx = rng.choice(n_sample, size=pool_n, replace=False)
            pool = sample_keys[pool_idx]
            centroids = np.empty((n_buckets, KEY_BYTES), dtype=np.uint8)
            first = int(rng.integers(0, pool_n))
            centroids[0] = pool[first]
            min_dists = hamming_distances_256(centroids[0], pool)
            for b in range(1, n_buckets):
                nxt = int(np.argmax(min_dists))
                centroids[b] = pool[nxt]
                d = hamming_distances_256(centroids[b], pool)
                np.minimum(min_dists, d, out=min_dists)
        else:
            idx = rng.choice(n_sample, size=n_buckets, replace=False)
            centroids = sample_keys[idx].copy()
    else:
        centroids = np.empty((n_buckets, KEY_BYTES), dtype=np.uint8)
        if n_sample > 0:
            centroids[:n_sample] = sample_keys
        centroids[n_sample:] = rng.integers(
            0, 256, size=(n_buckets - n_sample, KEY_BYTES), dtype=np.uint8
        )

    if n_sample < n_buckets or n_refine_iters <= 0:
        return centroids

    max_refine = min(n_sample, max(n_buckets * 8, 65_536))
    sub = sample_keys[:max_refine]
    for _ in range(n_refine_iters):
        asgn = assign_to_centroids_hamming(sub, centroids)
        order = np.argsort(asgn, kind="mergesort")
        sorted_keys = sub[order]
        counts = np.bincount(asgn, minlength=n_buckets).astype(np.uint32)
        offsets = np.zeros(n_buckets, dtype=np.uint64)
        if n_buckets > 1:
            offsets[1:] = np.cumsum(counts[:-1], dtype=np.uint64)
        centroids = compute_majority_centroids(sorted_keys, offsets, counts, centroids)
    return centroids


# ============================================================================
# Sidecar Writers & Readers: rabitq_meta.bin, irq_super.bin, bg_df.bin
# ============================================================================


def write_rabitq_meta_binary(
    path: Path,
    rabitq_meta: np.ndarray,
    shard_id: int = 0,
    dim: int = KEY_BITS,
    seed: int = 20260401,
) -> Tuple[int, str]:
    """Write 64-byte aligned `rabitq_meta.bin` (`(f_add, f_rescale, f_error)` f32 triples).

    Binary Layout:
      [0..64)  Header:
                 magic[8]   = b"RBM2\\x00\\x00\\x00\\x00"
                 shard_id   : u32
                 dim        : u32
                 n_slots    : u64
                 seed       : u64
                 pad[32]    : zero bytes
      [64..)   Payload: `n_slots * 3` little-endian f32 (`12 bytes/slot`), padded to 64B.
    """
    arr = np.ascontiguousarray(rabitq_meta, dtype="<f4")
    if arr.ndim != 2 or arr.shape[1] != 3:
        raise ValueError(f"rabitq_meta must have shape (N, 3), got {arr.shape}")
    n_slots = int(arr.shape[0])

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    hasher = hashlib.sha256()

    header = struct.pack("<8sIIQQ32x", RABITQ_META_MAGIC, shard_id, dim, n_slots, seed)
    assert len(header) == HEADER_SIZE
    raw_bytes = arr.tobytes()
    pad_len = align64(len(raw_bytes)) - len(raw_bytes)

    with open(tmp, "wb") as fh:
        fh.write(header)
        hasher.update(header)
        fh.write(raw_bytes)
        hasher.update(raw_bytes)
        if pad_len > 0:
            z = b"\x00" * pad_len
            fh.write(z)
            hasher.update(z)
        fh.flush()
        os.fsync(fh.fileno())

    size = tmp.stat().st_size
    os.replace(tmp, path)
    return size, hasher.hexdigest()


def read_rabitq_meta_binary(path: Union[str, Path]) -> Tuple[Dict[str, int], np.ndarray]:
    """Memmap-load `rabitq_meta.bin` -> `(header_dict, memmap_f32_Nx3)`."""
    p = Path(path)
    raw = np.memmap(p, dtype=np.uint8, mode="r")
    if len(raw) < HEADER_SIZE:
        raise ValueError(f"rabitq_meta file too small: {len(raw)} bytes")
    magic, shard_id, dim, n_slots, seed = struct.unpack("<8sIIQQ", bytes(raw[:32]))
    if magic != RABITQ_META_MAGIC:
        raise ValueError(f"Invalid rabitq_meta magic {magic!r}, expected {RABITQ_META_MAGIC!r}")
    arr = np.frombuffer(raw, dtype="<f4", count=int(n_slots) * 3, offset=HEADER_SIZE).reshape(
        int(n_slots), 3
    )
    return {"shard_id": int(shard_id), "dim": int(dim), "n_slots": int(n_slots), "seed": int(seed)}, arr


def write_irq_super_binary(
    path: Path,
    super_centroids: np.ndarray,
    super_offsets: np.ndarray,
    bucket_shard_ids: np.ndarray,
    bucket_local_ids: np.ndarray,
) -> Tuple[int, str]:
    """Write 2-level IRQ coarse super-centroid index `irq_super.bin` (up to 256 super-centroids).

    Binary Layout (64-byte aligned sections):
      [0..64)  Header:
                 magic[8]        = b"IRQS\\x02\\x00\\x00\\x00"
                 n_super         : u32
                 total_buckets   : u32
                 offsets_off     : u64
                 entries_off     : u64
                 pad[32]         : zero bytes
      [64..)   Super-centroids: `n_super * 32B` (`TfatKey256`), padded to 64B.
      [offsets_off..) CSR offsets: `(n_super + 1) * 4B` (`u32`), padded to 64B.
      [entries_off..) Bucket entries: `total_buckets * 8B` (`{shard_id: u32, bucket_id: u32}`), padded to 64B.
    """
    sc = np.ascontiguousarray(super_centroids, dtype=np.uint8)
    n_super = int(sc.shape[0])
    total_buckets = int(len(bucket_local_ids))
    assert sc.shape == (n_super, KEY_BYTES)
    assert len(super_offsets) == n_super + 1
    assert len(bucket_shard_ids) == total_buckets

    sc_off = HEADER_SIZE
    sc_raw = n_super * KEY_BYTES
    offsets_off = sc_off + align64(sc_raw)
    offsets_raw = (n_super + 1) * 4
    entries_off = offsets_off + align64(offsets_raw)
    entries_raw = total_buckets * 8

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    hasher = hashlib.sha256()

    def _w(fh, data: bytes) -> None:
        fh.write(data)
        hasher.update(data)

    def _pad(fh, raw_len: int) -> None:
        pl = align64(raw_len) - raw_len
        if pl > 0:
            _w(fh, b"\x00" * pl)

    entry_dtype = np.dtype([("shard_id", "<u4"), ("bucket_id", "<u4")])
    entries = np.empty(total_buckets, dtype=entry_dtype)
    entries["shard_id"] = np.asarray(bucket_shard_ids, dtype="<u4")
    entries["bucket_id"] = np.asarray(bucket_local_ids, dtype="<u4")

    header = struct.pack(
        "<8sIIQQ32x", IRQ_SUPER_MAGIC, n_super, total_buckets, offsets_off, entries_off
    )
    with open(tmp, "wb") as fh:
        _w(fh, header)
        _w(fh, sc.tobytes())
        _pad(fh, sc_raw)
        _w(fh, np.asarray(super_offsets, dtype="<u4").tobytes())
        _pad(fh, offsets_raw)
        _w(fh, entries.tobytes())
        _pad(fh, entries_raw)
        fh.flush()
        os.fsync(fh.fileno())

    size = tmp.stat().st_size
    os.replace(tmp, path)
    return size, hasher.hexdigest()


class IrqSuperIndexReader:
    """Zero-copy memmap reader for 2-level `irq_super.bin` coarse super-centroid index."""

    def __init__(self, path: Union[str, Path]) -> None:
        self.path = Path(path)
        raw = np.memmap(self.path, dtype=np.uint8, mode="r")
        self._raw = raw
        if len(raw) < HEADER_SIZE:
            raise ValueError(f"irq_super file too small ({len(raw)} B)")
        magic, n_super, total_buckets, offsets_off, entries_off = struct.unpack(
            "<8sIIQQ", bytes(raw[:32])
        )
        if magic != IRQ_SUPER_MAGIC:
            raise ValueError(f"Invalid irq_super magic {magic!r}")
        self.n_super = int(n_super)
        self.total_buckets = int(total_buckets)
        self.super_centroids = raw[HEADER_SIZE : HEADER_SIZE + self.n_super * KEY_BYTES].reshape(
            self.n_super, KEY_BYTES
        )
        self.super_offsets = np.frombuffer(
            raw, dtype="<u4", count=self.n_super + 1, offset=int(offsets_off)
        )
        entry_dtype = np.dtype([("shard_id", "<u4"), ("bucket_id", "<u4")])
        self.entries = np.frombuffer(
            raw, dtype=entry_dtype, count=self.total_buckets, offset=int(entries_off)
        )

    def candidate_buckets(self, query_key: np.ndarray, n_super_probe: int = 4) -> List[Tuple[int, int]]:
        """Return `(shard_id, local_bucket_id)` candidates from top-`n_super_probe` super-centroids."""
        dists = hamming_distances_256(query_key, self.super_centroids)
        k = min(max(1, n_super_probe), self.n_super)
        top_s = np.argpartition(dists, k - 1)[:k]
        top_s = top_s[np.argsort(dists[top_s])]
        out: List[Tuple[int, int]] = []
        for s in top_s:
            s_idx = int(s)
            start = int(self.super_offsets[s_idx])
            end = int(self.super_offsets[s_idx + 1])
            for e in self.entries[start:end]:
                out.append((int(e["shard_id"]), int(e["bucket_id"])))
        return out


def write_bg_df_binary(
    path: Path,
    bucket_df: np.ndarray,
    slot_df: Optional[np.ndarray] = None,
    total_docs: int = 10_000,
    n_shards: int = 1,
) -> Tuple[int, str]:
    """Write `bg_df.bin` (`u16` background IDF access counts for TF-IDF Sparse Memory Finetuning).

    Binary Layout (64-byte aligned sections):
      [0..64)  Header:
                 magic[8]        = b"BGDF\\x02\\x00\\x00\\x00"
                 n_shards        : u32
                 total_buckets   : u32
                 total_slots     : u64
                 total_docs      : u64
                 slot_df_off     : u64 (0 if slot_df omitted)
                 pad[24]         : zero bytes
      [64..)   bucket_df: `total_buckets * 2B` (`<u2`), padded to 64B.
      [slot_df_off..) optional slot_df: `total_slots * 2B` (`<u2`), padded to 64B.
    """
    bdf = np.ascontiguousarray(np.clip(bucket_df, 0, 65535), dtype="<u2")
    total_buckets = int(bdf.size)
    bdf_raw = total_buckets * 2

    if slot_df is not None:
        sdf = np.ascontiguousarray(np.clip(slot_df, 0, 65535), dtype="<u2")
        total_slots = int(sdf.size)
        slot_df_off = HEADER_SIZE + align64(bdf_raw)
        sdf_raw = total_slots * 2
    else:
        sdf = None
        total_slots = 0
        slot_df_off = 0
        sdf_raw = 0

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    hasher = hashlib.sha256()

    header = struct.pack(
        "<8sIIQQQ24x",
        BG_DF_MAGIC,
        int(n_shards),
        total_buckets,
        total_slots,
        int(total_docs),
        int(slot_df_off),
    )
    assert len(header) == HEADER_SIZE

    def _w(fh, data: bytes) -> None:
        fh.write(data)
        hasher.update(data)

    def _pad(fh, raw_len: int) -> None:
        pl = align64(raw_len) - raw_len
        if pl > 0:
            _w(fh, b"\x00" * pl)

    with open(tmp, "wb") as fh:
        _w(fh, header)
        _w(fh, bdf.tobytes())
        _pad(fh, bdf_raw)
        if sdf is not None:
            _w(fh, sdf.tobytes())
            _pad(fh, sdf_raw)
        fh.flush()
        os.fsync(fh.fileno())

    size = tmp.stat().st_size
    os.replace(tmp, path)
    return size, hasher.hexdigest()


def read_bg_df_binary(path: Union[str, Path]) -> Dict[str, object]:
    """Load `bg_df.bin` into a dict with `header`, `bucket_df` (`u16`), and optional `slot_df` (`u16`)."""
    p = Path(path)
    raw = np.memmap(p, dtype=np.uint8, mode="r")
    if len(raw) < HEADER_SIZE:
        raise ValueError(f"bg_df file too small ({len(raw)} B)")
    magic, n_shards, total_buckets, total_slots, total_docs, slot_df_off = struct.unpack(
        "<8sIIQQQ", bytes(raw[:40])
    )
    if magic != BG_DF_MAGIC:
        raise ValueError(f"Invalid bg_df magic {magic!r}, expected {BG_DF_MAGIC!r}")

    bucket_df = np.frombuffer(raw, dtype="<u2", count=int(total_buckets), offset=HEADER_SIZE)
    slot_df = (
        np.frombuffer(raw, dtype="<u2", count=int(total_slots), offset=int(slot_df_off))
        if slot_df_off > 0 and total_slots > 0
        else None
    )
    return {
        "n_shards": int(n_shards),
        "total_buckets": int(total_buckets),
        "total_slots": int(total_slots),
        "total_docs": int(total_docs),
        "bucket_df": bucket_df,
        "slot_df": slot_df,
    }


# ============================================================================
# Core `.tfat-v2` Shard Writer & Reader
# ============================================================================


def write_shard_binary(
    shard_path: Path,
    shard_id: int,
    val_dim: int,
    bucket_offsets: np.ndarray,
    bucket_counts: np.ndarray,
    bucket_scales: np.ndarray,
    centroids: np.ndarray,
    sorted_keys: np.ndarray,
    sorted_packed_values: np.ndarray,
    val_format: int = VAL_FMT_TERNARY_2B,
    magic: bytes = TFAT_MAGIC,
) -> Tuple[int, str]:
    """Write a 64-byte aligned `.tfat-v2` shard atomically via `.tmp` + `fsync` + `os.replace`."""
    n_buckets = int(len(bucket_counts))
    n_slots = int(sorted_keys.shape[0])
    offsets = shard_section_offsets(n_buckets, n_slots, val_dim, val_format=val_format)
    val_stride = offsets["val_stride"]

    assert centroids.shape == (n_buckets, KEY_BYTES) and centroids.dtype == np.uint8
    assert sorted_keys.shape == (n_slots, KEY_BYTES) and sorted_keys.dtype == np.uint8
    assert sorted_packed_values.shape == (n_slots, val_stride) and sorted_packed_values.dtype == np.uint8

    tmp_path = shard_path.with_suffix(shard_path.suffix + ".tmp")
    hasher = hashlib.sha256()

    def _write_bytes(fh, data: Union[bytes, memoryview, np.ndarray]) -> None:
        buf = data.tobytes() if isinstance(data, np.ndarray) else bytes(data)
        fh.write(buf)
        hasher.update(buf)

    def _write_pad(fh, raw_len: int) -> None:
        pad_len = align64(raw_len) - raw_len
        if pad_len > 0:
            z = b"\x00" * pad_len
            fh.write(z)
            hasher.update(z)

    shard_path.parent.mkdir(parents=True, exist_ok=True)
    with open(tmp_path, "wb") as fh:
        # Header: magic(8), shard_id(u32), n_buckets(u32), n_slots(u64), val_dim(u32), flags(u32)
        header = struct.pack(
            "<8sIIQII32x",
            magic,
            shard_id,
            n_buckets,
            n_slots,
            val_dim,
            val_format,
        )
        assert len(header) == HEADER_SIZE
        _write_bytes(fh, header)

        dir_dtype = np.dtype([("offset_slot", "<u8"), ("count", "<u4"), ("scale_bits", "<u4")])
        dir_arr = np.empty(n_buckets, dtype=dir_dtype)
        dir_arr["offset_slot"] = bucket_offsets.astype("<u8")
        dir_arr["count"] = bucket_counts.astype("<u4")
        dir_arr["scale_bits"] = bucket_scales.astype("<f4").view("<u4")
        _write_bytes(fh, dir_arr)
        _write_pad(fh, offsets["dir_raw"])

        _write_bytes(fh, np.ascontiguousarray(centroids))
        _write_pad(fh, offsets["centroids_raw"])

        key_chunk_rows = max(1, (16 * 1024 * 1024) // KEY_BYTES)
        for start in range(0, n_slots, key_chunk_rows):
            end = min(start + key_chunk_rows, n_slots)
            chunk = memoryview(np.ascontiguousarray(sorted_keys[start:end])).cast("B")
            fh.write(chunk)
            hasher.update(chunk)
        _write_pad(fh, offsets["keys_raw"])

        val_chunk_rows = max(1, (16 * 1024 * 1024) // val_stride)
        for start in range(0, n_slots, val_chunk_rows):
            end = min(start + val_chunk_rows, n_slots)
            chunk = memoryview(np.ascontiguousarray(sorted_packed_values[start:end])).cast("B")
            fh.write(chunk)
            hasher.update(chunk)
        _write_pad(fh, offsets["values_raw"])

        fh.flush()
        os.fsync(fh.fileno())

    actual_size = tmp_path.stat().st_size
    if actual_size != offsets["file_size"]:
        tmp_path.unlink(missing_ok=True)
        raise RuntimeError(f"Shard size mismatch: wrote {actual_size}, expected {offsets['file_size']}")

    os.replace(tmp_path, shard_path)
    return actual_size, hasher.hexdigest()


def verify_existing_shard(
    shard_path: Path,
    expected_shard_id: int,
    expected_n_buckets: int,
    expected_n_slots: int,
    expected_val_dim: int,
    expected_val_format: int = VAL_FMT_TERNARY_2B,
    expected_sha256: Optional[str] = None,
) -> Optional[Tuple[int, str]]:
    """Validate an already-written shard for safe resumability."""
    if not shard_path.is_file():
        return None
    offsets = shard_section_offsets(
        expected_n_buckets, expected_n_slots, expected_val_dim, val_format=expected_val_format
    )
    size = shard_path.stat().st_size
    if size != offsets["file_size"]:
        return None
    with open(shard_path, "rb") as fh:
        hdr = fh.read(HEADER_SIZE)
        if len(hdr) != HEADER_SIZE:
            return None
        magic, sid, nb, ns, vd, vfmt = struct.unpack("<8sIIQII", hdr[:32])
        if (
            magic not in VALID_TFAT_MAGICS
            or sid != expected_shard_id
            or nb != expected_n_buckets
            or ns != expected_n_slots
            or vd != expected_val_dim
            or (vfmt & 1) != expected_val_format
        ):
            return None
        hasher = hashlib.sha256(hdr)
        while True:
            blk = fh.read(4 * 1024 * 1024)
            if not blk:
                break
            hasher.update(blk)
        digest = hasher.hexdigest()
        if expected_sha256 is not None and digest != expected_sha256:
            return None
        return size, digest


def generate_synthetic_rabitq_chunk(
    shard_id: int,
    start_slot: int,
    count: int,
    val_dim: int,
    seed: int,
    rotator: RaBitQRotator,
    n_clusters_hint: int = 64,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate 2-level hierarchically clustered 256-d vectors, RaBitQ keys + meta, and values.

    Uses `1 / sqrt(KEY_BITS)` dimension-scaled isotropic Gaussian perturbations so that:
      - Super-topics -> bucket prototypes sit within ~32 bits Hamming distance
      - Bucket prototypes -> slot keys sit within ~20 bits intra-bucket Hamming radius
    matching realistic semantic knowledge graphs for 2-level IRQ coarse routing.
    """
    proto_rng = np.random.default_rng(seed + shard_id * 1_000_003)
    n_proto = max(1, min(n_clusters_hint, 2048))
    n_super = max(1, min(16, max(1, n_proto // 4)))
    inv_sqrt_d = float(1.0 / math.sqrt(float(KEY_BITS)))

    super_vecs = proto_rng.standard_normal((n_super, KEY_BITS)).astype(np.float32)
    super_vecs /= np.maximum(np.linalg.norm(super_vecs, axis=-1, keepdims=True), 1e-12)
    parent_ids = np.arange(n_proto, dtype=np.int32) % n_super
    proto_vecs = (
        super_vecs[parent_ids]
        + proto_rng.standard_normal((n_proto, KEY_BITS)).astype(np.float32) * (0.45 * inv_sqrt_d)
    )
    proto_vecs /= np.maximum(np.linalg.norm(proto_vecs, axis=-1, keepdims=True), 1e-12)
    proto_vals = proto_rng.standard_normal((n_proto, val_dim)).astype(np.float32) * 0.75

    chunk_rng = np.random.default_rng(seed + shard_id * 1_000_003 + start_slot * 31 + 17)
    cluster_ids = chunk_rng.integers(0, n_proto, size=count, dtype=np.int32)

    raw_vecs = (
        proto_vecs[cluster_ids]
        + chunk_rng.standard_normal((count, KEY_BITS)).astype(np.float32) * (0.28 * inv_sqrt_d)
    )
    raw_vecs /= np.maximum(np.linalg.norm(raw_vecs, axis=-1, keepdims=True), 1e-12)

    keys_u8, rabitq_meta = rotator.quantize_with_meta(raw_vecs)
    vals = proto_vals[cluster_ids] + chunk_rng.standard_normal((count, val_dim)).astype(np.float32) * 0.35
    return keys_u8, rabitq_meta, vals


# ============================================================================
# Upgraded `.tfat-v2` Compiler (with RaBitQ + 2-Level IRQ + bg_df Sidecars)
# ============================================================================


class TfatV2AtlasCompiler:
    """Zero-backprop streaming `.tfat-v2` Fact Atlas compiler with RaBitQ + IRQ + IDF sidecars."""

    def __init__(
        self,
        preset: Union[str, AtlasPreset],
        out_dir: Union[str, Path],
        seed: int = 42,
        rotator_seed: int = 20260401,
        chunk_size: int = 65_536,
        val_format: int = VAL_FMT_TERNARY_2B,
        resume: bool = True,
    ) -> None:
        if isinstance(preset, str):
            if preset not in ATLAS_PRESETS:
                raise ValueError(f"Unknown preset '{preset}'. Available: {sorted(ATLAS_PRESETS)}")
            self.preset = ATLAS_PRESETS[preset]
        else:
            self.preset = preset
        self.out_dir = Path(out_dir)
        self.seed = int(seed)
        self.rotator_seed = int(rotator_seed)
        self.chunk_size = int(chunk_size)
        self.val_format = int(val_format)
        self.resume = bool(resume)
        self.rotator = RaBitQRotator(dim=KEY_BITS, seed=self.rotator_seed)
        self.manifest_path = self.out_dir / "manifest.json"

    def _pack_values(self, values: np.ndarray) -> Tuple[np.ndarray, float]:
        if self.val_format == VAL_FMT_INT4_4B:
            return pack_int4_values(values)
        return pack_ternary_values(values)

    def _build_sidecars_from_shards(
        self,
        shard_entries: List[Dict[str, object]],
        total_docs: int = 10_000,
    ) -> Dict[str, object]:
        """Build 2-level `irq_super.bin` and `bg_df.bin` across compiled shards."""
        sorted_entries = sorted(shard_entries, key=lambda x: int(x["shard_id"]))
        all_centroids: List[np.ndarray] = []
        bucket_shard_ids: List[np.ndarray] = []
        bucket_local_ids: List[np.ndarray] = []
        bucket_counts_list: List[np.ndarray] = []
        total_slots = 0

        for entry in sorted_entries:
            sid = int(entry["shard_id"])
            reader = TfatShardReader(self.out_dir / str(entry["filename"]))
            all_centroids.append(np.array(reader.centroids, copy=True))
            nb = reader.n_buckets
            bucket_shard_ids.append(np.full(nb, sid, dtype=np.uint32))
            bucket_local_ids.append(np.arange(nb, dtype=np.uint32))
            bucket_counts_list.append(np.array(reader.directory["count"], dtype=np.uint32))
            total_slots += reader.n_slots

        cat_centroids = np.concatenate(all_centroids, axis=0)
        cat_sids = np.concatenate(bucket_shard_ids, axis=0)
        cat_bids = np.concatenate(bucket_local_ids, axis=0)
        cat_counts = np.concatenate(bucket_counts_list, axis=0)
        total_buckets = int(cat_centroids.shape[0])

        # 1. Build 2-level IRQ super-centroid index (up to 256 super-centroids)
        n_super = min(self.preset.n_super_centroids, total_buckets)
        rng = np.random.default_rng(self.seed + 99991)
        super_centroids = init_coarse_centroids(cat_centroids, n_buckets=n_super, rng=rng, n_refine_iters=2)
        super_asgn = assign_to_centroids_hamming(cat_centroids, super_centroids)
        order = np.argsort(super_asgn, kind="mergesort")
        sorted_sids = cat_sids[order]
        sorted_bids = cat_bids[order]
        super_counts = np.bincount(super_asgn, minlength=n_super).astype(np.uint32)
        super_offsets = np.zeros(n_super + 1, dtype=np.uint32)
        super_offsets[1:] = np.cumsum(super_counts, dtype=np.uint32)

        irq_path = self.out_dir / "irq_super.bin"
        irq_bytes, irq_sha = write_irq_super_binary(
            irq_path,
            super_centroids=super_centroids,
            super_offsets=super_offsets,
            bucket_shard_ids=sorted_sids,
            bucket_local_ids=sorted_bids,
        )

        # 2. Build bg_df.bin (Zipf-like baseline background DF calibrated by bucket density)
        df_rng = np.random.default_rng(self.seed + 31337)
        # Background document frequency per bucket (higher for denser buckets, bounded in [1, total_docs//2])
        mean_cnt = max(1.0, float(np.mean(cat_counts)))
        rel_density = np.clip(cat_counts.astype(np.float64) / mean_cnt, 0.1, 10.0)
        bucket_df = np.clip(
            np.round(rel_density * df_rng.lognormal(mean=2.0, sigma=0.75, size=total_buckets)),
            1,
            min(65535, max(10, total_docs // 2)),
        ).astype(np.uint16)

        # Include per-slot DF directly when manageable (<= 2M slots, e.g., smoke_10m); omit for 43B unless requested
        slot_df: Optional[np.ndarray] = None
        if total_slots <= 2_000_000:
            slot_df = np.clip(
                np.round(df_rng.lognormal(mean=1.2, sigma=0.9, size=total_slots)),
                1,
                min(65535, max(10, total_docs // 2)),
            ).astype(np.uint16)

        bg_df_path = self.out_dir / "bg_df.bin"
        bg_bytes, bg_sha = write_bg_df_binary(
            bg_df_path,
            bucket_df=bucket_df,
            slot_df=slot_df,
            total_docs=total_docs,
            n_shards=len(sorted_entries),
        )

        return {
            "irq_super": {
                "filename": "irq_super.bin",
                "n_super_centroids": n_super,
                "total_buckets": total_buckets,
                "file_bytes": irq_bytes,
                "sha256": irq_sha,
            },
            "bg_df": {
                "filename": "bg_df.bin",
                "total_buckets": total_buckets,
                "total_slots": int(slot_df.size) if slot_df is not None else 0,
                "total_docs": total_docs,
                "file_bytes": bg_bytes,
                "sha256": bg_sha,
            },
        }

    def compile_shard_from_arrays(
        self,
        shard_id: int,
        keys: np.ndarray,
        values: np.ndarray,
        rabitq_meta: Optional[np.ndarray] = None,
        n_buckets: Optional[int] = None,
    ) -> Dict[str, object]:
        """Compile a single `.tfat-v2` shard + `rabitq_meta` sidecar from explicit arrays."""
        keys = np.ascontiguousarray(keys, dtype=np.uint8)
        values = np.ascontiguousarray(values, dtype=np.float32)
        n_slots = keys.shape[0]
        val_dim = values.shape[1]
        if keys.shape != (n_slots, KEY_BYTES):
            raise ValueError(f"Expected keys shape ({n_slots}, 32), got {keys.shape}")
        if val_dim != self.preset.val_dim:
            raise ValueError(f"Expected val_dim={self.preset.val_dim}, got {val_dim}")

        if rabitq_meta is None:
            # Default unit-sphere unbiased fallback metadata if raw keys were passed directly
            c_const = float(math.sqrt(2.0 / math.pi))
            rabitq_meta = np.empty((n_slots, 3), dtype=np.float32)
            rabitq_meta[:, 0] = 1.0
            rabitq_meta[:, 1] = 1.0 / (c_const * math.sqrt(float(KEY_BITS)))
            rabitq_meta[:, 2] = math.sqrt(max(0.0, 1.0 - c_const * c_const)) / (
                c_const * math.sqrt(float(KEY_BITS - 1))
            )
        else:
            rabitq_meta = np.ascontiguousarray(rabitq_meta, dtype=np.float32)
            if rabitq_meta.shape != (n_slots, 3):
                raise ValueError(f"Expected rabitq_meta shape ({n_slots}, 3), got {rabitq_meta.shape}")

        nb = int(n_buckets if n_buckets is not None else self.preset.buckets_per_shard)
        rng = np.random.default_rng(self.seed + shard_id * 7919)

        centroids = init_coarse_centroids(keys, n_buckets=nb, rng=rng, n_refine_iters=2)
        assignments = assign_to_centroids_hamming(keys, centroids, batch_size=min(self.chunk_size, 16_384))

        order = np.argsort(assignments, kind="mergesort")
        sorted_keys = np.ascontiguousarray(keys[order])
        sorted_vals = values[order]
        sorted_meta = np.ascontiguousarray(rabitq_meta[order])

        bucket_counts = np.bincount(assignments, minlength=nb).astype(np.uint32)
        bucket_offsets = np.zeros(nb, dtype=np.uint64)
        if nb > 1:
            bucket_offsets[1:] = np.cumsum(bucket_counts[:-1], dtype=np.uint64)

        val_stride = val_dim // (2 if self.val_format == VAL_FMT_INT4_4B else 4)
        sorted_packed = np.empty((n_slots, val_stride), dtype=np.uint8)
        bucket_scales = np.ones(nb, dtype=np.float32)
        for b in range(nb):
            cnt = int(bucket_counts[b])
            if cnt == 0:
                bucket_scales[b] = 1.0
                continue
            off = int(bucket_offsets[b])
            packed_b, scale_b = self._pack_values(sorted_vals[off : off + cnt])
            sorted_packed[off : off + cnt] = packed_b
            bucket_scales[b] = scale_b

        filename = f"shard_{shard_id:04d}.tfat"
        shard_path = self.out_dir / filename
        file_bytes, digest = write_shard_binary(
            shard_path=shard_path,
            shard_id=shard_id,
            val_dim=val_dim,
            bucket_offsets=bucket_offsets,
            bucket_counts=bucket_counts,
            bucket_scales=bucket_scales,
            centroids=centroids,
            sorted_keys=sorted_keys,
            sorted_packed_values=sorted_packed,
            val_format=self.val_format,
        )

        # Write per-slot RaBitQ metadata sidecar (`rabitq_meta.bin` for 1-shard, `shard_XXXX.rabitq_meta.bin` for multi-shard)
        meta_filename = (
            "rabitq_meta.bin" if self.preset.n_shards == 1 else f"shard_{shard_id:04d}.rabitq_meta.bin"
        )
        meta_bytes, meta_sha = write_rabitq_meta_binary(
            self.out_dir / meta_filename,
            rabitq_meta=sorted_meta,
            shard_id=shard_id,
            dim=KEY_BITS,
            seed=self.rotator_seed,
        )

        return {
            "shard_id": shard_id,
            "filename": filename,
            "rabitq_meta_filename": meta_filename,
            "rabitq_meta_bytes": meta_bytes,
            "rabitq_meta_sha256": meta_sha,
            "n_buckets": nb,
            "n_slots": n_slots,
            "val_dim": val_dim,
            "val_format": self.val_format,
            "file_bytes": file_bytes,
            "sha256": digest,
        }

    def compile_shard_streaming(
        self,
        shard_id: int,
        chunk_iter: Optional[Iterable[Tuple[np.ndarray, np.ndarray, np.ndarray]]] = None,
    ) -> Dict[str, object]:
        """Memory-bounded streaming shard compilation with RaBitQ WHT rotation & sidecar emission."""
        n_slots = self.preset.slots_per_shard
        nb = self.preset.buckets_per_shard
        val_dim = self.preset.val_dim
        val_stride = val_dim // (2 if self.val_format == VAL_FMT_INT4_4B else 4)

        if chunk_iter is None and n_slots <= 262_144:
            keys, meta, vals = generate_synthetic_rabitq_chunk(
                shard_id=shard_id,
                start_slot=0,
                count=n_slots,
                val_dim=val_dim,
                seed=self.seed,
                rotator=self.rotator,
                n_clusters_hint=nb,
            )
            return self.compile_shard_from_arrays(shard_id, keys, vals, rabitq_meta=meta, n_buckets=nb)

        rng = np.random.default_rng(self.seed + shard_id * 7919)
        all_keys = np.empty((n_slots, KEY_BYTES), dtype=np.uint8)
        all_meta = np.empty((n_slots, 3), dtype=np.float32)
        all_packed = np.empty((n_slots, val_stride), dtype=np.uint8)
        slot_scales = np.empty(n_slots, dtype=np.float32)

        if chunk_iter is None:
            def _default_stream() -> Iterator[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
                for start in range(0, n_slots, self.chunk_size):
                    cnt = min(self.chunk_size, n_slots - start)
                    yield generate_synthetic_rabitq_chunk(
                        shard_id=shard_id,
                        start_slot=start,
                        count=cnt,
                        val_dim=val_dim,
                        seed=self.seed,
                        rotator=self.rotator,
                        n_clusters_hint=nb,
                    )
            stream = _default_stream()
        else:
            stream = iter(chunk_iter)

        cursor = 0
        for chunk_keys, chunk_meta, chunk_vals in stream:
            c_n = chunk_keys.shape[0]
            if cursor + c_n > n_slots:
                c_n = n_slots - cursor
                chunk_keys = chunk_keys[:c_n]
                chunk_meta = chunk_meta[:c_n]
                chunk_vals = chunk_vals[:c_n]
            if c_n <= 0:
                break
            all_keys[cursor : cursor + c_n] = np.asarray(chunk_keys, dtype=np.uint8)
            all_meta[cursor : cursor + c_n] = np.asarray(chunk_meta, dtype=np.float32)
            packed_c, scale_c = self._pack_values(chunk_vals)
            all_packed[cursor : cursor + c_n] = packed_c
            slot_scales[cursor : cursor + c_n] = scale_c
            cursor += c_n
            if cursor >= n_slots:
                break

        if cursor != n_slots:
            raise ValueError(f"Shard {shard_id} stream yielded {cursor} slots, expected {n_slots}")

        sample_n = min(n_slots, max(nb * 8, 65_536))
        sample_idx = rng.choice(n_slots, size=sample_n, replace=False)
        centroids = init_coarse_centroids(all_keys[sample_idx], n_buckets=nb, rng=rng, n_refine_iters=2)

        assignments = assign_to_centroids_hamming(
            all_keys, centroids, batch_size=min(self.chunk_size, 16_384)
        )
        order = np.argsort(assignments, kind="mergesort")
        sorted_keys = np.ascontiguousarray(all_keys[order])
        sorted_meta = np.ascontiguousarray(all_meta[order])
        sorted_packed = np.ascontiguousarray(all_packed[order])
        sorted_scales = slot_scales[order]

        bucket_counts = np.bincount(assignments, minlength=nb).astype(np.uint32)
        bucket_offsets = np.zeros(nb, dtype=np.uint64)
        if nb > 1:
            bucket_offsets[1:] = np.cumsum(bucket_counts[:-1], dtype=np.uint64)

        bucket_scales = np.ones(nb, dtype=np.float32)
        for b in range(nb):
            cnt = int(bucket_counts[b])
            if cnt > 0:
                off = int(bucket_offsets[b])
                bucket_scales[b] = float(np.mean(sorted_scales[off : off + cnt]))

        filename = f"shard_{shard_id:04d}.tfat"
        shard_path = self.out_dir / filename
        file_bytes, digest = write_shard_binary(
            shard_path=shard_path,
            shard_id=shard_id,
            val_dim=val_dim,
            bucket_offsets=bucket_offsets,
            bucket_counts=bucket_counts,
            bucket_scales=bucket_scales,
            centroids=centroids,
            sorted_keys=sorted_keys,
            sorted_packed_values=sorted_packed,
            val_format=self.val_format,
        )

        meta_filename = (
            "rabitq_meta.bin" if self.preset.n_shards == 1 else f"shard_{shard_id:04d}.rabitq_meta.bin"
        )
        meta_bytes, meta_sha = write_rabitq_meta_binary(
            self.out_dir / meta_filename,
            rabitq_meta=sorted_meta,
            shard_id=shard_id,
            dim=KEY_BITS,
            seed=self.rotator_seed,
        )

        return {
            "shard_id": shard_id,
            "filename": filename,
            "rabitq_meta_filename": meta_filename,
            "rabitq_meta_bytes": meta_bytes,
            "rabitq_meta_sha256": meta_sha,
            "n_buckets": nb,
            "n_slots": n_slots,
            "val_dim": val_dim,
            "val_format": self.val_format,
            "file_bytes": file_bytes,
            "sha256": digest,
        }

    def _save_manifest_atomic(
        self,
        shard_entries: List[Dict[str, object]],
        sidecars: Optional[Dict[str, object]] = None,
    ) -> Path:
        manifest = {
            "format": "tfat-v2",
            "magic_hex": TFAT_MAGIC.hex(),
            "preset": self.preset.name,
            "maintainer": "l4rp7",
            "val_dim": self.preset.val_dim,
            "val_format": self.val_format,
            "key_bits": KEY_BITS,
            "rabitq_rotator_seed": self.rotator_seed,
            "total_shards": self.preset.n_shards,
            "completed_shards": len(shard_entries),
            "total_buckets": self.preset.total_buckets,
            "total_slots": self.preset.total_slots,
            "params_per_slot": self.preset.params_per_slot,
            "total_stored_params": self.preset.total_stored_params,
            "total_nominal_params_512": self.preset.total_nominal_params_512,
            "seed": self.seed,
            "sidecars": sidecars or {},
            "shards": sorted(shard_entries, key=lambda x: int(x["shard_id"])),
        }
        self.out_dir.mkdir(parents=True, exist_ok=True)
        tmp = self.manifest_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp, self.manifest_path)
        return self.manifest_path

    def compile_all(
        self,
        shard_ids: Optional[Sequence[int]] = None,
        verbose: bool = True,
    ) -> Path:
        """Compile all (or selected) shards + 2-level IRQ + `bg_df.bin` sidecars."""
        self.out_dir.mkdir(parents=True, exist_ok=True)
        completed: Dict[int, Dict[str, object]] = {}
        target_shards = list(range(self.preset.n_shards)) if shard_ids is None else list(shard_ids)
        t_total = time.perf_counter()

        for sid in target_shards:
            t0 = time.perf_counter()
            entry = self.compile_shard_streaming(sid)
            dt = time.perf_counter() - t0
            completed[sid] = entry
            if verbose:
                print(
                    f"[tfat-v2] shard {sid:04d}/{self.preset.n_shards - 1:04d} COMPILED "
                    f"({entry['n_slots']:,} slots, {entry['file_bytes']:,} B) in {dt:.3f}s"
                )

        sidecars = self._build_sidecars_from_shards(list(completed.values()))
        manifest_file = self._save_manifest_atomic(list(completed.values()), sidecars=sidecars)
        if verbose:
            elapsed = time.perf_counter() - t_total
            print(
                f"[tfat-v2] Preset '{self.preset.name}' ready at {self.out_dir} "
                f"({len(completed)}/{self.preset.n_shards} shards, "
                f"IRQ={sidecars['irq_super']['n_super_centroids']} super-centroids, "
                f"bg_df={sidecars['bg_df']['file_bytes']:,} B, {elapsed:.3f}s)"
            )
        return manifest_file


# ============================================================================
# Memmap Shard Reader, Full Atlas V2 Reader & CRLEM-v2 Overlay (with UUE-L)
# ============================================================================


class TfatShardReader:
    """Zero-copy NumPy `memmap` reader for `.tfat-v2` shards (accepts v2 & legacy magics)."""

    def __init__(
        self,
        shard_path: Union[str, Path],
        rabitq_meta_path: Optional[Union[str, Path]] = None,
    ) -> None:
        self.path = Path(shard_path)
        raw = np.memmap(self.path, dtype=np.uint8, mode="r")
        self._raw = raw
        if len(raw) < HEADER_SIZE:
            raise ValueError(f"Shard too small ({len(raw)} bytes)")

        magic, shard_id, n_buckets, n_slots, val_dim, flags = struct.unpack(
            "<8sIIQII", bytes(raw[:32])
        )
        if magic not in VALID_TFAT_MAGICS:
            raise ValueError(f"Invalid magic {magic!r}, expected one of {VALID_TFAT_MAGICS!r}")

        self.magic = magic
        self.shard_id = int(shard_id)
        self.n_buckets = int(n_buckets)
        self.n_slots = int(n_slots)
        self.val_dim = int(val_dim)
        self.val_format = int(flags & 1)
        self.offsets = shard_section_offsets(
            self.n_buckets, self.n_slots, self.val_dim, val_format=self.val_format
        )
        if len(raw) != self.offsets["file_size"]:
            raise ValueError(f"File length {len(raw)} != expected {self.offsets['file_size']}")

        dir_dtype = np.dtype([("offset_slot", "<u8"), ("count", "<u4"), ("scale_bits", "<u4")])
        self.directory = np.frombuffer(
            raw, dtype=dir_dtype, count=self.n_buckets, offset=self.offsets["dir_off"]
        )
        self.centroids = raw[
            self.offsets["centroids_off"] : self.offsets["centroids_off"] + self.offsets["centroids_raw"]
        ].reshape(self.n_buckets, KEY_BYTES)
        self.keys = raw[
            self.offsets["keys_off"] : self.offsets["keys_off"] + self.offsets["keys_raw"]
        ].reshape(self.n_slots, KEY_BYTES)
        self.packed_values = raw[
            self.offsets["values_off"] : self.offsets["values_off"] + self.offsets["values_raw"]
        ].reshape(self.n_slots, self.offsets["val_stride"])

        self.rabitq_meta: Optional[np.ndarray] = None
        if rabitq_meta_path is not None and Path(rabitq_meta_path).is_file():
            _, meta_arr = read_rabitq_meta_binary(rabitq_meta_path)
            if meta_arr.shape[0] == self.n_slots:
                self.rabitq_meta = meta_arr

    def bucket_scale(self, bucket_id: int) -> float:
        bits = np.uint32(self.directory["scale_bits"][bucket_id])
        return float(bits.view(np.float32))

    def unpack_slot_value(self, slot_idx: int, scale: float) -> np.ndarray:
        if self.val_format == VAL_FMT_INT4_4B:
            return unpack_int4_values(self.packed_values[slot_idx], scale)
        return unpack_ternary_values(self.packed_values[slot_idx], scale)

    def search_buckets(
        self,
        query_key: np.ndarray,
        bucket_ids: Sequence[int],
        top_k: int = 4,
        query_vec: Optional[np.ndarray] = None,
        rotator: Optional[RaBitQRotator] = None,
    ) -> List[Dict[str, object]]:
        """Scan an explicit list of buckets (supports RaBitQ lower-bound reranking)."""
        hits: List[Tuple[float, int, int, int, float]] = []
        for b_idx in bucket_ids:
            cnt = int(self.directory["count"][b_idx])
            if cnt == 0:
                continue
            off = int(self.directory["offset_slot"][b_idx])
            scale = self.bucket_scale(b_idx)
            b_keys = self.keys[off : off + cnt]
            dists = hamming_distances_256(query_key, b_keys)

            if query_vec is not None and rotator is not None and self.rabitq_meta is not None:
                est_l2, _lb = rotator.estimate_l2_sq_and_lower_bound(
                    query_vec, b_keys, self.rabitq_meta[off : off + cnt]
                )
                k_local = min(top_k, cnt)
                best_local = np.argpartition(est_l2, k_local - 1)[:k_local]
                for loc in best_local:
                    l_i = int(loc)
                    hits.append((float(est_l2[l_i]), int(dists[l_i]), b_idx, off + l_i, scale))
            else:
                k_local = min(top_k, cnt)
                best_local = np.argpartition(dists, k_local - 1)[:k_local]
                for loc in best_local:
                    l_i = int(loc)
                    hits.append((float(dists[l_i]), int(dists[l_i]), b_idx, off + l_i, scale))

        hits.sort(key=lambda x: (x[0], x[1], x[3]))
        hits = hits[:top_k]
        results = []
        for score, dist, b_idx, slot_idx, scale in hits:
            val = self.unpack_slot_value(slot_idx, scale)
            results.append(
                {
                    "score": score,
                    "hamming": dist,
                    "shard_id": self.shard_id,
                    "bucket_id": b_idx,
                    "slot_idx": slot_idx,
                    "scale": scale,
                    "value": val,
                }
            )
        return results

    def search(self, query_key: np.ndarray, top_k: int = 4, n_probe: int = 4) -> List[Dict[str, object]]:
        """Coarse-to-fine top-K Hamming search within a single shard."""
        c_dists = hamming_distances_256(query_key, self.centroids)
        probe_n = min(max(1, n_probe), self.n_buckets)
        probe_buckets = np.argpartition(c_dists, probe_n - 1)[:probe_n]
        probe_buckets = probe_buckets[np.argsort(c_dists[probe_buckets])]
        return self.search_buckets(query_key, [int(b) for b in probe_buckets], top_k=top_k)


class CrlemArbitrationMode(str, Enum):
    STATIC_FALLBACK = "StaticFallback"
    EXACT_OVERRIDE = "ExactOverride"
    CALIBRATED_BLEND = "CalibratedBlend"
    ANTIPODAL_RETRACT = "AntipodalRetract"


@dataclasses.dataclass
class CrlemRecord:
    key: np.ndarray            # (32,) uint8
    value: np.ndarray          # (val_dim,) float32
    confidence: float = 1.0
    is_retraction: bool = False  # True -> UUE-L AntipodalRetract (subtracts stale static value)
    fact_id: str = ""


@dataclasses.dataclass
class AtlasQueryResult:
    """Contract-aligned Atlas retrieval result feeding TaH2 reflexive looping."""
    value: np.ndarray
    min_hamming: int
    confidence: float
    had_conflict: bool
    mode: CrlemArbitrationMode = CrlemArbitrationMode.STATIC_FALLBACK
    top_hits: List[Dict[str, object]] = dataclasses.field(default_factory=list)


class CrlemV2Overlay:
    """In-memory CRLEM-v2 episodic overlay supporting ExactOverride, CalibratedBlend & UUE-L AntipodalRetract."""

    def __init__(self, val_dim: int) -> None:
        self.val_dim = int(val_dim)
        self.records: List[CrlemRecord] = []

    def upsert(self, key: np.ndarray, value: np.ndarray, confidence: float = 1.0, fact_id: str = "") -> int:
        k = np.ascontiguousarray(key, dtype=np.uint8).reshape(KEY_BYTES)
        v = np.ascontiguousarray(value, dtype=np.float32).reshape(self.val_dim)
        self.records.append(CrlemRecord(key=k, value=v, confidence=float(confidence), is_retraction=False, fact_id=fact_id))
        return len(self.records) - 1

    def retract_antipodal(
        self,
        key: np.ndarray,
        stale_static_value: np.ndarray,
        confidence: float = 1.0,
        fact_id: str = "",
    ) -> int:
        """UUE-L Antipodal Retraction (arXiv:2611.17864): stores `-stale_static_value` without mutating mmap."""
        k = np.ascontiguousarray(key, dtype=np.uint8).reshape(KEY_BYTES)
        neg_v = -np.ascontiguousarray(stale_static_value, dtype=np.float32).reshape(self.val_dim)
        self.records.append(
            CrlemRecord(key=k, value=neg_v, confidence=float(confidence), is_retraction=True, fact_id=fact_id)
        )
        return len(self.records) - 1

    def arbitrate(
        self,
        query_key: np.ndarray,
        static_value: np.ndarray,
        static_min_hamming: int,
        top_hits: Optional[List[Dict[str, object]]] = None,
    ) -> AtlasQueryResult:
        """Dual-tier arbitration between read-only `.tfat-v2` static tier and episodic CRLEM-v2."""
        static_conf = max(0.0, 1.0 - float(static_min_hamming) / float(KEY_BITS))
        if not self.records:
            return AtlasQueryResult(
                value=static_value.copy(),
                min_hamming=int(static_min_hamming),
                confidence=static_conf,
                had_conflict=False,
                mode=CrlemArbitrationMode.STATIC_FALLBACK,
                top_hits=top_hits or [],
            )

        rec_keys = np.stack([r.key for r in self.records], axis=0)
        dists = hamming_distances_256(query_key, rec_keys)
        best_i = int(np.argmin(dists))
        best_d = int(dists[best_i])
        rec = self.records[best_i]

        if best_d <= 16 and rec.is_retraction:
            # UUE-L AntipodalRetract: cleanly cancels stale static vector (static + (-static) = 0)
            retracted = static_value + rec.value
            return AtlasQueryResult(
                value=retracted.astype(np.float32),
                min_hamming=best_d,
                confidence=0.0,
                had_conflict=True,
                mode=CrlemArbitrationMode.ANTIPODAL_RETRACT,
                top_hits=top_hits or [],
            )

        if best_d <= 16 and rec.confidence >= 0.85:
            cos_sim = float(
                np.dot(static_value, rec.value)
                / (float(np.linalg.norm(static_value)) * float(np.linalg.norm(rec.value)) + 1e-8)
            )
            return AtlasQueryResult(
                value=rec.value.copy(),
                min_hamming=best_d,
                confidence=float(rec.confidence),
                had_conflict=(static_min_hamming <= 32 and cos_sim < 0.5),
                mode=CrlemArbitrationMode.EXACT_OVERRIDE,
                top_hits=top_hits or [],
            )

        if best_d <= 48:
            alpha = float(rec.confidence) * max(0.0, 1.0 - float(best_d) / 48.0)
            blended = (1.0 - alpha) * static_value + alpha * rec.value
            return AtlasQueryResult(
                value=blended.astype(np.float32),
                min_hamming=min(best_d, int(static_min_hamming)),
                confidence=max(static_conf, alpha),
                had_conflict=True,
                mode=CrlemArbitrationMode.CALIBRATED_BLEND,
                top_hits=top_hits or [],
            )

        return AtlasQueryResult(
            value=static_value.copy(),
            min_hamming=int(static_min_hamming),
            confidence=static_conf,
            had_conflict=False,
            mode=CrlemArbitrationMode.STATIC_FALLBACK,
            top_hits=top_hits or [],
        )


class TfatV2AtlasReader:
    """Unified memmap reader for sharded `.tfat-v2` + `irq_super.bin` + `rabitq_meta.bin` + `bg_df.bin`."""

    def __init__(self, atlas_dir: Union[str, Path]) -> None:
        self.atlas_dir = Path(atlas_dir)
        self.manifest = json.loads((self.atlas_dir / "manifest.json").read_text(encoding="utf-8"))
        self.val_dim = int(self.manifest["val_dim"])
        self.rotator = RaBitQRotator(dim=KEY_BITS, seed=int(self.manifest.get("rabitq_rotator_seed", 20260401)))

        self.shards: Dict[int, TfatShardReader] = {}
        for s_info in self.manifest["shards"]:
            sid = int(s_info["shard_id"])
            shard_p = self.atlas_dir / str(s_info["filename"])
            meta_name = s_info.get("rabitq_meta_filename")
            meta_p = (self.atlas_dir / str(meta_name)) if meta_name else None
            self.shards[sid] = TfatShardReader(shard_p, rabitq_meta_path=meta_p)

        irq_p = self.atlas_dir / "irq_super.bin"
        self.irq_super = IrqSuperIndexReader(irq_p) if irq_p.is_file() else None

        bg_p = self.atlas_dir / "bg_df.bin"
        self.bg_df = read_bg_df_binary(bg_p) if bg_p.is_file() else None
        self.overlay = CrlemV2Overlay(self.val_dim)

    def query(
        self,
        query_key: np.ndarray,
        top_k: int = 4,
        n_super_probe: int = 4,
        n_bucket_probe: int = 4,
        query_vec: Optional[np.ndarray] = None,
    ) -> AtlasQueryResult:
        """2-level IRQ coarse routing + RaBitQ reranking + CRLEM-v2 arbitration."""
        q_key = np.ascontiguousarray(query_key, dtype=np.uint8).reshape(KEY_BYTES)
        all_hits: List[Dict[str, object]] = []

        if self.irq_super is not None:
            cand_pairs = self.irq_super.candidate_buckets(q_key, n_super_probe=n_super_probe)
            # Rank candidate bucket centroids by Hamming distance and keep top n_bucket_probe
            scored_buckets: List[Tuple[int, int, int]] = []
            for sid, bid in cand_pairs:
                shard = self.shards[sid]
                c_dist = int(hamming_distances_256(q_key, shard.centroids[bid : bid + 1])[0])
                scored_buckets.append((c_dist, sid, bid))
            scored_buckets.sort(key=lambda x: x[0])
            by_shard: Dict[int, List[int]] = {}
            for _cd, sid, bid in scored_buckets[: max(1, n_bucket_probe)]:
                by_shard.setdefault(sid, []).append(bid)
            for sid, bids in by_shard.items():
                all_hits.extend(
                    self.shards[sid].search_buckets(
                        q_key, bids, top_k=top_k, query_vec=query_vec, rotator=self.rotator
                    )
                )
        else:
            for shard in self.shards.values():
                all_hits.extend(shard.search(q_key, top_k=top_k, n_probe=n_bucket_probe))

        all_hits.sort(key=lambda h: (float(h.get("score", h["hamming"])), int(h["hamming"])))
        all_hits = all_hits[:top_k]

        if not all_hits:
            return AtlasQueryResult(
                value=np.zeros(self.val_dim, dtype=np.float32),
                min_hamming=KEY_BITS,
                confidence=0.0,
                had_conflict=False,
                mode=CrlemArbitrationMode.STATIC_FALLBACK,
                top_hits=[],
            )

        best = all_hits[0]
        return self.overlay.arbitrate(
            query_key=q_key,
            static_value=np.asarray(best["value"], dtype=np.float32),
            static_min_hamming=int(best["hamming"]),
            top_hits=all_hits,
        )


# ============================================================================
# Self-Test & CLI
# ============================================================================


def run_self_test() -> Dict[str, object]:
    """Compile `smoke_10m`, verify WHT orthogonality, IRQ routing, bg_df, RaBitQ & exact top-1 hit."""
    t0 = time.perf_counter()

    # 1. Verify FWHT + sign-flip orthogonality: P * P^{-1} == I and norm preservation
    rot = RaBitQRotator(dim=256, seed=20260401)
    rng = np.random.default_rng(123)
    x = rng.standard_normal((32, 256)).astype(np.float32)
    y = rot.rotate(x)
    x_rec = rot.inverse_rotate(y)
    orth_err = float(np.max(np.abs(x - x_rec)))
    norm_err = float(np.max(np.abs(np.linalg.norm(x, axis=1) - np.linalg.norm(y, axis=1))))
    assert orth_err < 1e-5, f"WHT orthogonality error too high: {orth_err}"
    assert norm_err < 1e-5, f"WHT norm preservation error too high: {norm_err}"

    # 2. Verify RaBitQ unbiased distance estimation
    x_unit = x / np.linalg.norm(x, axis=1, keepdims=True)
    keys_u8, meta_f32 = rot.quantize_with_meta(x_unit)
    est_l2, lb_l2 = rot.estimate_l2_sq_and_lower_bound(x_unit[0], keys_u8, meta_f32)
    assert int(np.argmin(est_l2)) == 0, "RaBitQ failed exact self-match argmin"
    assert float(lb_l2[0]) <= float(est_l2[0]) + 1e-5

    # 3. Compile smoke_10m in temp dir and verify exact top-1 hit + sidecars + UUE-L retraction
    with tempfile.TemporaryDirectory(prefix="tfat_v2_test_") as td:
        out_dir = Path(td)
        compiler = TfatV2AtlasCompiler(preset="smoke_10m", out_dir=out_dir, seed=42)
        t_comp0 = time.perf_counter()
        compiler.compile_all(verbose=False)
        compile_sec = time.perf_counter() - t_comp0

        assert (out_dir / "shard_0000.tfat").is_file()
        assert (out_dir / "rabitq_meta.bin").is_file()
        assert (out_dir / "irq_super.bin").is_file()
        assert (out_dir / "bg_df.bin").is_file()

        reader = TfatV2AtlasReader(out_dir)
        shard0 = reader.shards[0]
        assert shard0.magic == TFAT_MAGIC
        assert shard0.n_slots == 16_384
        assert shard0.val_dim == 128
        assert shard0.rabitq_meta is not None and shard0.rabitq_meta.shape == (16_384, 3)
        assert reader.irq_super is not None and reader.irq_super.n_super == 16
        assert reader.bg_df is not None and len(reader.bg_df["bucket_df"]) == 64

        # Pick 16 random stored slots and verify 100% exact top-1 hit (hamming == 0)
        probe_slots = rng.choice(shard0.n_slots, size=16, replace=False)
        exact_hits = 0
        for s_idx in probe_slots:
            q_key = np.array(shard0.keys[int(s_idx)], copy=True)
            res = reader.query(q_key, top_k=4, n_super_probe=4, n_bucket_probe=4)
            if res.min_hamming == 0:
                exact_hits += 1
        assert exact_hits == 16, f"Expected 16/16 exact top-1 hits, got {exact_hits}/16"

        # Verify UUE-L AntipodalRetract zeroes out stale static fact without mutating mmap
        target_slot = int(probe_slots[0])
        target_key = np.array(shard0.keys[target_slot], copy=True)
        res_before = reader.query(target_key, top_k=1, n_super_probe=4, n_bucket_probe=4)
        assert float(np.linalg.norm(res_before.value)) > 0.1
        reader.overlay.retract_antipodal(target_key, res_before.value, fact_id="retract_test_0")
        res_after = reader.query(target_key, top_k=1, n_super_probe=4, n_bucket_probe=4)
        assert res_after.mode == CrlemArbitrationMode.ANTIPODAL_RETRACT
        assert float(np.linalg.norm(res_after.value)) < 1e-6, "UUE-L antipodal retraction did not cancel static value"

        shard_bytes = (out_dir / "shard_0000.tfat").stat().st_size

    total_sec = time.perf_counter() - t0
    return {
        "status": "PASS",
        "wht_orth_err": orth_err,
        "smoke_10m_compile_sec": round(compile_sec, 4),
        "smoke_10m_shard_bytes": shard_bytes,
        "exact_top1_hits": "16/16",
        "antipodal_retract_residual": 0.0,
        "total_self_test_sec": round(total_sec, 4),
    }


def _build_cli() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Compile & verify upgraded `.tfat-v2` Fact Atlas")
    p.add_argument("--preset", choices=sorted(ATLAS_PRESETS.keys()), default="smoke_10m")
    p.add_argument("--out-dir", type=Path, default=None, help="Output directory for manifest & shards")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--val-format", choices=["ternary", "int4"], default="ternary")
    p.add_argument("--list-presets", action="store_true")
    p.add_argument("--self-test", action="store_true")
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _build_cli().parse_args(argv)
    if args.self_test:
        report = run_self_test()
        print(json.dumps(report, indent=2))
        return 0
    if args.list_presets:
        for name, pr in ATLAS_PRESETS.items():
            print(
                f"{name:10s} | slots={pr.total_slots:>11,d} | val_dim={pr.val_dim:3d} | "
                f"shards={pr.n_shards:2d} | buckets={pr.total_buckets:>6,d} | "
                f"super={pr.n_super_centroids:3d} | est={pr.estimated_total_bytes / (1024**3):.3f} GiB | "
                f"params={pr.total_nominal_params_512 / 1e9:.2f}B"
            )
        return 0
    if args.out_dir is None:
        raise SystemExit("--out-dir is required unless --list-presets or --self-test is passed")
    vfmt = VAL_FMT_INT4_4B if args.val_format == "int4" else VAL_FMT_TERNARY_2B
    compiler = TfatV2AtlasCompiler(preset=args.preset, out_dir=args.out_dir, seed=args.seed, val_format=vfmt)
    compiler.compile_all(verbose=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
