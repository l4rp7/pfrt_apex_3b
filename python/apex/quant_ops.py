"""Frontier quantization, rotation, binary packing, TerMA, FT-LMH, and ResidualQuant ops
for PFR-T-Apex-3B (v2.0).

Pure NumPy reference implementations run natively on the VM with bit-exact .pfrt v2 layout
compatibility with Rust, while optional JAX implementations accelerate TPU v5e-1 training.

Maintainer: l4rp7
"""

from __future__ import annotations

import math
import struct
from typing import Any, Dict, Optional, Tuple

import numpy as np

try:
    import jax
    import jax.numpy as jnp

    HAS_JAX = True
except ImportError:  # pragma: no cover - VM without JAX
    jax = None  # type: ignore[assignment]
    jnp = None  # type: ignore[assignment]
    HAS_JAX = False


# Exact 2-bit Lloyd-Max optimal quantization centroids and decision thresholds for N(0, 1)
_LLOYD_MAX_2BIT_LEVELS = np.array([-1.5104176, -0.4527800, 0.4527800, 1.5104176], dtype=np.float32)
_LLOYD_MAX_2BIT_THRESHOLDS = np.array([-0.9815988, 0.0, 0.9815988], dtype=np.float32)


def _largest_pow2_divisor(n: int) -> int:
    if n <= 0:
        raise ValueError(f"Dimension must be positive, got {n}")
    return n & -n


# =============================================================================
# 1. Strict FP32 Absmean Ternarizer (arXiv:2610.07853 — NEVER BF16 before round!)
# =============================================================================


def ternarize_absmean_fp32_np(
    w: np.ndarray,
    eps: float = 1e-8,
    per_row: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    """Strict FP32 absmean ternarizer (arXiv:2610.07853).

    Always casts to float32 prior to scale computation and rounding so BF16
    truncation never collapses small weights or biases the rounding boundary.

    Returns:
        (q_int8, scales_fp32):
            - q_int8: int8 array with entries strictly in {-1, 0, +1}, same shape as w.
            - scales_fp32: float32 array of shape (rows,) if per_row else scalar float32 array.
    """
    w_f32 = np.asarray(w, dtype=np.float32)
    if per_row:
        if w_f32.ndim != 2:
            raise ValueError(f"per_row=True requires 2D matrix, got shape {w_f32.shape}")
        scales = np.mean(np.abs(w_f32), axis=-1).astype(np.float32)
        scales = np.maximum(scales, np.float32(eps))
        q = np.clip(np.rint(w_f32 / scales[:, None]), -1.0, 1.0).astype(np.int8)
        return q, scales
    else:
        scale = np.float32(max(float(np.mean(np.abs(w_f32))), eps))
        q = np.clip(np.rint(w_f32 / scale), -1.0, 1.0).astype(np.int8)
        return q, np.asarray(scale, dtype=np.float32)


def ternarize_absmean_fp32_ste_jax(
    w: Any,
    eps: float = 1e-8,
    per_row: bool = True,
) -> Any:
    """JAX straight-through FP32 absmean ternarizer (strictly FP32 before round)."""
    if not HAS_JAX:
        raise ImportError("JAX is not installed in this environment.")
    w_f32 = w.astype(jnp.float32)
    if per_row:
        scales = jnp.maximum(jnp.mean(jnp.abs(w_f32), axis=-1, keepdims=True), jnp.float32(eps))
    else:
        scales = jnp.maximum(jnp.mean(jnp.abs(w_f32)), jnp.float32(eps))
    q_f32 = jnp.clip(jnp.round(w_f32 / scales), -1.0, 1.0)
    w_dequant = q_f32 * scales
    ste = w_f32 + jax.lax.stop_gradient(w_dequant - w_f32)
    return ste.astype(w.dtype)


# =============================================================================
# 2. Fast Walsh-Hadamard Transform (FWHT) & TWLA KOTMS + E2M-ATQ (arXiv:2606.13054)
# =============================================================================


def fwht_last_axis(
    x: np.ndarray,
    block_size: Optional[int] = None,
    normalize: bool = True,
) -> np.ndarray:
    """Block-orthogonal Fast Walsh-Hadamard Transform along the last axis.

    If `block_size` is None, uses the largest power-of-2 divisor of `x.shape[-1]`
    (so power-of-2 dims like 128/256/512/1024 get a full transform, while
    3072 = 3x1024 and 10752 = 21x512 get exact block-1024 / block-512 orthogonal
    Kronecker-Hadamard transforms). Self-inverse when `normalize=True`.
    """
    arr = np.asarray(x, dtype=np.float32)
    orig_shape = arr.shape
    d = orig_shape[-1]
    b = _largest_pow2_divisor(d) if block_size is None else int(block_size)
    if b <= 0 or (b & (b - 1)) != 0:
        raise ValueError(f"block_size ({b}) must be a power of 2")
    if d % b != 0:
        raise ValueError(f"Last dimension ({d}) must be divisible by block_size ({b})")

    y = arr.reshape(-1, d // b, b).copy()
    h = 1
    while h < b:
        y = y.reshape(-1, d // b, b // (2 * h), 2, h)
        u = y[..., 0, :]
        v = y[..., 1, :]
        y_next = np.empty_like(y)
        y_next[..., 0, :] = u + v
        y_next[..., 1, :] = u - v
        y = y_next.reshape(-1, d // b, b)
        h <<= 1

    if normalize:
        y *= np.float32(1.0 / math.sqrt(b))
    return y.reshape(orig_shape)


def fwht_last_axis_jax(
    x: Any,
    block_size: Optional[int] = None,
    normalize: bool = True,
) -> Any:
    """JAX implementation of block-orthogonal FWHT along the last axis."""
    if not HAS_JAX:
        raise ImportError("JAX is not installed in this environment.")
    orig_shape = x.shape
    d = int(orig_shape[-1])
    b = _largest_pow2_divisor(d) if block_size is None else int(block_size)
    if b <= 0 or (b & (b - 1)) != 0 or d % b != 0:
        raise ValueError(f"Invalid block_size={b} for dim={d}")

    y = x.astype(jnp.float32).reshape((-1, d // b, b))
    h = 1
    while h < b:
        y = y.reshape((-1, d // b, b // (2 * h), 2, h))
        u = y[..., 0, :]
        v = y[..., 1, :]
        y = jnp.stack([u + v, u - v], axis=-2).reshape((-1, d // b, b))
        h <<= 1
    if normalize:
        y = y * jnp.float32(1.0 / math.sqrt(b))
    return y.reshape(orig_shape).astype(x.dtype)


def _outer_householder_matrix(n_blocks: int) -> np.ndarray:
    """Symmetric orthogonal Householder matrix H_out = I - 2 * u u^T / ||u||^2 (H_out^2 = I)."""
    if n_blocks <= 1:
        return np.ones((1, 1), dtype=np.float32)
    u = np.ones((n_blocks,), dtype=np.float32)
    u /= np.linalg.norm(u)
    return (np.eye(n_blocks, dtype=np.float32) - 2.0 * np.outer(u, u)).astype(np.float32)


def kotms_rotate_weights_np(
    w: np.ndarray,
    hessian_diag: Optional[np.ndarray] = None,
    seed: int = 42,
    block_size: Optional[int] = None,
    n_candidates: int = 4,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """TWLA KOTMS Kronecker-Hadamard fast orthogonal tri-modal rotation (arXiv:2606.13054).

    Applies orthogonal transform Q = diag(s) @ (H_outer (x) H_B / sqrt(B)) on the
    column (input) dimension of W:
        W_rot = W @ Q
    When `hessian_diag` is provided, evaluates `n_candidates` deterministic Rademacher
    sign vectors and selects the one minimizing Hessian-weighted rotated outlier kurtosis.
    Because H_outer and H_B are symmetric orthogonal, Q is strictly orthogonal (Q^T Q = I)
    and exact inverse activation rotation is `kotms_rotate_activations_np(x, meta)`.
    """
    w_f32 = np.asarray(w, dtype=np.float32)
    if w_f32.ndim != 2:
        raise ValueError(f"Expected 2D weight matrix, got shape {w_f32.shape}")
    rows, cols = w_f32.shape
    b = _largest_pow2_divisor(cols) if block_size is None else int(block_size)
    n_blocks = cols // b
    h_outer = _outer_householder_matrix(n_blocks)

    h_diag = None
    if hessian_diag is not None:
        h_diag = np.maximum(np.asarray(hessian_diag, dtype=np.float32).reshape(cols), 1e-8)
        h_sqrt = np.sqrt(h_diag)
    else:
        h_sqrt = None

    rng = np.random.default_rng(seed)
    best_score = float("inf")
    best_w_rot = None
    best_signs = None

    for _ in range(max(1, n_candidates)):
        signs = rng.choice(np.array([-1, 1], dtype=np.int8), size=(cols,))
        # W_rot = (W * signs) @ (H_outer (x) H_B)
        ws = w_f32 * signs.astype(np.float32)[None, :]
        ws = fwht_last_axis(ws, block_size=b, normalize=True)
        if n_blocks > 1:
            ws_blk = ws.reshape(rows, n_blocks, b)
            ws = np.einsum("ij,rjb->rib", h_outer, ws_blk, optimize=True).reshape(rows, cols)

        # Tri-modal / kurtosis objective (lower peak-to-RMS ratio -> cleaner ternary quantization)
        probe = ws * h_sqrt[None, :] if h_sqrt is not None else ws
        rms = np.sqrt(np.mean(probe * probe, axis=-1) + 1e-12)
        max_abs = np.max(np.abs(probe), axis=-1)
        score = float(np.mean(max_abs / rms))
        if score < best_score:
            best_score = score
            best_w_rot = ws
            best_signs = signs

    assert best_w_rot is not None and best_signs is not None
    # Transform diagonal Hessian approximately into rotated basis (average over orthogonal mixing)
    if h_diag is not None:
        h_blk = h_diag.reshape(n_blocks, b)
        # Under orthonormal Hadamard within each block, diagonal becomes block-mean
        h_rot_blk = np.mean(h_blk, axis=-1, keepdims=True)
        h_rot = np.broadcast_to(h_rot_blk, (n_blocks, b)).reshape(cols).astype(np.float32)
    else:
        h_rot = np.ones((cols,), dtype=np.float32)

    meta = {
        "signs": best_signs,
        "block_size": b,
        "n_blocks": n_blocks,
        "peak_to_rms_ratio": best_score,
        "rotated_hessian_diag": h_rot,
    }
    return best_w_rot.astype(np.float32), meta


def kotms_rotate_activations_np(x: np.ndarray, meta: Dict[str, Any]) -> np.ndarray:
    """Apply exact matching orthogonal rotation x_rot = x @ Q so x_rot @ W_rot.T == x @ W.T."""
    x_f32 = np.asarray(x, dtype=np.float32)
    orig_shape = x_f32.shape
    cols = orig_shape[-1]
    signs = meta["signs"].astype(np.float32)
    b = int(meta["block_size"])
    n_blocks = int(meta["n_blocks"])

    y = x_f32.reshape(-1, cols) * signs[None, :]
    y = fwht_last_axis(y, block_size=b, normalize=True)
    if n_blocks > 1:
        h_outer = _outer_householder_matrix(n_blocks)
        y_blk = y.reshape(-1, n_blocks, b)
        y = np.einsum("ij,rjb->rib", h_outer, y_blk, optimize=True).reshape(-1, cols)
    return y.reshape(orig_shape).astype(np.float32)


def kotms_unrotate_weights_np(w_rot: np.ndarray, meta: Dict[str, Any]) -> np.ndarray:
    """Exact inverse of `kotms_rotate_weights_np`: recovers W from W_rot = W @ Q."""
    wr = np.asarray(w_rot, dtype=np.float32)
    rows, cols = wr.shape
    signs = meta["signs"].astype(np.float32)
    b = int(meta["block_size"])
    n_blocks = int(meta["n_blocks"])
    y = wr
    if n_blocks > 1:
        h_outer = _outer_householder_matrix(n_blocks)
        y = np.einsum("ij,rjb->rib", h_outer, y.reshape(rows, n_blocks, b), optimize=True).reshape(
            rows, cols
        )
    y = fwht_last_axis(y, block_size=b, normalize=True)
    return (y * signs[None, :]).astype(np.float32)


def e2m_atq_init_np(
    w: np.ndarray,
    hessian_diag: Optional[np.ndarray] = None,
    n_iters: int = 8,
    eps: float = 1e-8,
) -> Dict[str, Any]:
    """E2M-ATQ Asymmetric Ternary Initializer (arXiv:2606.13054).

    Alternates Hessian-weighted coordinate descent over per-row asymmetric ternary
    scales (alpha_pos, alpha_neg), zero-center shift mu, and ternary assignments
    q in {-1, 0, +1}, while also emitting the optimal Hessian-weighted symmetric
    scale `scale_sym` directly compatible with BITCOS packing.
    """
    w_f32 = np.asarray(w, dtype=np.float32)
    if w_f32.ndim != 2:
        raise ValueError(f"Expected 2D matrix, got shape {w_f32.shape}")
    rows, cols = w_f32.shape
    if hessian_diag is None:
        h = np.ones((cols,), dtype=np.float32)
    else:
        h = np.maximum(np.asarray(hessian_diag, dtype=np.float32).reshape(cols), np.float32(eps))
    h_row = h[None, :]
    h_sum = np.float32(np.sum(h))

    # Initialize from weighted mean + absmean scale
    mu = np.sum(w_f32 * h_row, axis=-1) / h_sum
    centered = w_f32 - mu[:, None]
    absmean = np.maximum(np.sum(np.abs(centered) * h_row, axis=-1) / h_sum, np.float32(eps))
    alpha_pos = absmean.copy()
    alpha_neg = absmean.copy()

    q = np.zeros((rows, cols), dtype=np.int8)
    for _ in range(max(1, n_iters)):
        centered = w_f32 - mu[:, None]
        tau_pos = 0.5 * alpha_pos[:, None]
        tau_neg = -0.5 * alpha_neg[:, None]

        q = np.zeros((rows, cols), dtype=np.int8)
        pos_mask = centered > tau_pos
        neg_mask = centered < tau_neg
        q[pos_mask] = 1
        q[neg_mask] = -1

        # Closed-form Hessian-weighted scale updates
        pos_h = np.sum(h_row * pos_mask, axis=-1)
        neg_h = np.sum(h_row * neg_mask, axis=-1)
        pos_num = np.sum(h_row * centered * pos_mask, axis=-1)
        neg_num = np.sum(h_row * (-centered) * neg_mask, axis=-1)

        alpha_pos = np.where(pos_h > eps, np.maximum(pos_num / np.maximum(pos_h, eps), eps), alpha_pos)
        alpha_neg = np.where(neg_h > eps, np.maximum(neg_num / np.maximum(neg_h, eps), eps), alpha_neg)

        # Re-center residual bias mu (error-to-mean step)
        recon_zero_centered = np.where(q > 0, alpha_pos[:, None], np.where(q < 0, -alpha_neg[:, None], 0.0))
        mu = np.sum(h_row * (w_f32 - recon_zero_centered), axis=-1) / h_sum

    # Optimal symmetric scale for BITCOS deployment
    nz_mask = q != 0
    nz_h = np.sum(h_row * nz_mask, axis=-1)
    sym_num = np.sum(h_row * w_f32 * q.astype(np.float32), axis=-1)
    scale_sym = np.where(
        nz_h > eps,
        np.maximum(sym_num / np.maximum(nz_h, eps), np.float32(eps)),
        np.maximum(np.mean(np.abs(w_f32), axis=-1), np.float32(eps)),
    ).astype(np.float32)

    w_dequant_asym = (
        mu[:, None] + np.where(q > 0, alpha_pos[:, None], np.where(q < 0, -alpha_neg[:, None], 0.0))
    ).astype(np.float32)
    w_dequant_sym = (q.astype(np.float32) * scale_sym[:, None]).astype(np.float32)

    err_asym = w_f32 - w_dequant_asym
    err_sym = w_f32 - w_dequant_sym
    weighted_mse_asym = float(np.sum((err_asym ** 2) * h_row) / (rows * h_sum))
    weighted_mse_sym = float(np.sum((err_sym ** 2) * h_row) / (rows * h_sum))
    sig_power = float(np.sum((w_f32 ** 2) * h_row) / (rows * h_sum)) + eps
    snr_db_sym = 10.0 * math.log10(sig_power / (weighted_mse_sym + eps))
    snr_db_asym = 10.0 * math.log10(sig_power / (weighted_mse_asym + eps))

    return {
        "q": q,
        "scale_sym": scale_sym,
        "scale_pos": alpha_pos.astype(np.float32),
        "scale_neg": alpha_neg.astype(np.float32),
        "zero_shift": mu.astype(np.float32),
        "w_dequant_asym": w_dequant_asym,
        "w_dequant_sym": w_dequant_sym,
        "sparsity": float(np.mean(q == 0)),
        "weighted_mse_sym": weighted_mse_sym,
        "weighted_mse_asym": weighted_mse_asym,
        "snr_db_sym": snr_db_sym,
        "snr_db_asym": snr_db_asym,
    }


# =============================================================================
# 3. Exact BITCOS (arXiv:2609.16338), I2_S, and BIT1 Binary Pack/Unpack
# =============================================================================


def pack_bitcos_np(
    w_or_q: np.ndarray,
    row_scales: Optional[np.ndarray] = None,
) -> Tuple[bytes, Dict[str, Any]]:
    """Pack a 2D matrix into exact CONTRACT_APEX_V2 BITCOS binary layout.

    Layout:
      1. row_offsets: [u64; rows + 1] little-endian (offsets into row stream)
      2. row_scales:  [f32; rows] little-endian
      3. packed_rows: for each row, for each 128-weight block:
           - presence_bitmap: 16 bytes ([u64; 2] little-endian, bit i = 1 iff q[i] != 0)
           - sign_bytes: ceil(popcount / 8) bytes, 1 bit per non-zero weight in
             ascending index order (1 = +1, 0 = -1, LSB-first within each byte).
    """
    arr = np.asarray(w_or_q)
    if arr.ndim != 2:
        raise ValueError(f"BITCOS requires 2D matrix, got shape {arr.shape}")
    rows, cols = arr.shape
    if cols % 128 != 0:
        raise ValueError(f"BITCOS requires cols % 128 == 0, got cols={cols}")

    if arr.dtype == np.int8 and row_scales is not None:
        q = arr
        scales = np.asarray(row_scales, dtype=np.float32).reshape(rows)
    else:
        q, scales = ternarize_absmean_fp32_np(arr, per_row=True)

    n_blocks = cols // 128
    q_blk = q.reshape(rows, n_blocks, 128)
    nz_mask = q_blk != 0
    # [rows, n_blocks, 16]: bitorder='little' matches [u64; 2] little-endian bit-for-bit
    bitmaps = np.packbits(nz_mask.astype(np.uint8), axis=-1, bitorder="little")

    row_offsets = np.zeros((rows + 1,), dtype="<u8")
    row_chunks = []
    total_nnz = 0
    cursor = 0

    for r in range(rows):
        blk_parts = []
        r_bitmaps = bitmaps[r]
        r_q = q_blk[r]
        r_nz = nz_mask[r]
        for b in range(n_blocks):
            blk_parts.append(r_bitmaps[b].tobytes())
            nz_vals = r_q[b][r_nz[b]]
            nnz = int(nz_vals.size)
            total_nnz += nnz
            if nnz > 0:
                sign_bits = (nz_vals > 0).astype(np.uint8)
                blk_parts.append(np.packbits(sign_bits, bitorder="little").tobytes())
        row_bytes = b"".join(blk_parts)
        row_chunks.append(row_bytes)
        cursor += len(row_bytes)
        row_offsets[r + 1] = cursor

    row_stream = b"".join(row_chunks)
    payload = row_offsets.tobytes() + scales.astype("<f4").tobytes() + row_stream

    n_weights = rows * cols
    sparsity = 1.0 - (total_nnz / n_weights)
    meta = {
        "rows": rows,
        "cols": cols,
        "nnz": total_nnz,
        "sparsity": sparsity,
        "row_stream_bpw": (len(row_stream) * 8.0) / n_weights,
        "total_bpw": (len(payload) * 8.0) / n_weights,
        "nbytes": len(payload),
    }
    return payload, meta


def unpack_bitcos_np(
    payload: bytes,
    shape: Tuple[int, int],
    return_trits: bool = False,
) -> Any:
    """Bit-exact BITCOS unpacker matching CONTRACT_APEX_V2 Section 2.1(2)."""
    rows, cols = shape
    if cols % 128 != 0:
        raise ValueError(f"BITCOS requires cols % 128 == 0, got cols={cols}")
    n_blocks = cols // 128

    offsets_end = (rows + 1) * 8
    scales_end = offsets_end + rows * 4
    row_offsets = np.frombuffer(payload, dtype="<u8", count=rows + 1, offset=0)
    row_scales = np.frombuffer(payload, dtype="<f4", count=rows, offset=offsets_end).copy()
    stream = memoryview(payload)[scales_end:]

    q = np.zeros((rows, n_blocks, 128), dtype=np.int8)
    for r in range(rows):
        pos = int(row_offsets[r])
        end = int(row_offsets[r + 1])
        for b in range(n_blocks):
            bm_bytes = np.frombuffer(stream[pos : pos + 16], dtype=np.uint8)
            pos += 16
            bits = np.unpackbits(bm_bytes, bitorder="little")
            nz_idx = np.flatnonzero(bits)
            nnz = int(nz_idx.size)
            if nnz > 0:
                n_sign_bytes = (nnz + 7) // 8
                s_bytes = np.frombuffer(stream[pos : pos + n_sign_bytes], dtype=np.uint8)
                pos += n_sign_bytes
                s_bits = np.unpackbits(s_bytes, bitorder="little")[:nnz]
                q[r, b, nz_idx] = np.where(s_bits == 1, 1, -1).astype(np.int8)
        if pos != end:
            raise ValueError(f"BITCOS row {r} offset mismatch: decoded {pos}, expected {end}")

    q_mat = q.reshape(rows, cols)
    if return_trits:
        return q_mat, row_scales
    return (q_mat.astype(np.float32) * row_scales[:, None]).astype(np.float32)


def pack_i2s_np(
    w_or_q: np.ndarray,
    scale: Optional[float] = None,
) -> Tuple[bytes, float]:
    """Pack a 2D matrix into exact BitNet I2_S 128-weight interleaved 2-bit format.

    Trit mapping: -1 -> 0, 0 -> 1, +1 -> 2.
    Byte j (0..32) packs [w[j], w[j+32], w[j+64], w[j+96]] into bits [7:6, 5:4, 3:2, 1:0].
    """
    arr = np.asarray(w_or_q)
    if arr.ndim != 2:
        raise ValueError(f"I2_S requires 2D matrix, got shape {arr.shape}")
    rows, cols = arr.shape
    if cols % 128 != 0:
        raise ValueError(f"I2_S requires cols % 128 == 0, got cols={cols}")

    if arr.dtype == np.int8 and scale is not None:
        q = arr
        s_val = float(scale)
    else:
        q, s_arr = ternarize_absmean_fp32_np(arr, per_row=False)
        s_val = float(s_arr)

    codes = (q.astype(np.int16) + 1).astype(np.uint8).reshape(rows, cols // 128, 4, 32)
    packed = (
        (codes[:, :, 0, :] << 6)
        | (codes[:, :, 1, :] << 4)
        | (codes[:, :, 2, :] << 2)
        | codes[:, :, 3, :]
    ).astype(np.uint8)
    return packed.tobytes(), s_val


def unpack_i2s_np(
    payload: bytes,
    shape: Tuple[int, int],
    scale: float = 1.0,
    return_trits: bool = False,
) -> np.ndarray:
    """Bit-exact I2_S unpacker matching CONTRACT_APEX_V2 Section 2.1(1)."""
    rows, cols = shape
    if cols % 128 != 0:
        raise ValueError(f"I2_S requires cols % 128 == 0, got cols={cols}")
    packed = np.frombuffer(payload, dtype=np.uint8).reshape(rows, cols // 128, 32)
    c0 = (packed >> 6) & 0x03
    c1 = (packed >> 4) & 0x03
    c2 = (packed >> 2) & 0x03
    c3 = packed & 0x03
    codes = np.stack([c0, c1, c2, c3], axis=2).reshape(rows, cols)
    q = (codes.astype(np.int8) - 1).astype(np.int8)
    if return_trits:
        return q
    return (q.astype(np.float32) * np.float32(scale)).astype(np.float32)


def pack_bit1_np(signs: np.ndarray) -> bytes:
    """Pack SC-CBB sign atoms [n_atoms, dim] (dim % 64 == 0) into LSB-first u64 BIT1 layout.

    Contract: bit=1 means negative flip (-1.0), bit=0 means +1.0.
    """
    arr = np.asarray(signs)
    if arr.ndim != 2 or arr.shape[1] % 64 != 0:
        raise ValueError(f"BIT1 requires [n_atoms, dim] with dim % 64 == 0, got {arr.shape}")
    neg_bits = (arr < 0).astype(np.uint8)
    packed = np.packbits(neg_bits, axis=-1, bitorder="little")
    return packed.tobytes()


def unpack_bit1_np(payload: bytes, shape: Tuple[int, int]) -> np.ndarray:
    """Unpack BIT1 payload into float32 sign atoms in {-1.0, +1.0}."""
    n_atoms, dim = shape
    if dim % 64 != 0:
        raise ValueError(f"BIT1 requires dim % 64 == 0, got {dim}")
    packed = np.frombuffer(payload, dtype=np.uint8).reshape(n_atoms, dim // 8)
    bits = np.unpackbits(packed, axis=-1, bitorder="little")
    return np.where(bits == 1, -1.0, 1.0).astype(np.float32)


# =============================================================================
# 4. Exact Q4_G256 & Q6_G256 (Packed 6-bit: 3 bytes per 4 weights) + FT-LMH
# =============================================================================


def pack_q4_g256_np(
    w: np.ndarray,
    group_size: Optional[int] = None,
    eps: float = 1e-8,
) -> Tuple[bytes, int]:
    """Symmetric INT4 group-G packing matching CONTRACT_APEX_V2 Section 2.1(4).

    Per group of G weights:
      - scale: f32 (4 bytes, max(|w|) / 7.0)
      - G/2 bytes packing pairs (q0, q1) in [-7, +7] biased by +8 into [1, 15]:
        byte = ((q0 + 8) & 0xF) | (((q1 + 8) & 0xF) << 4)
    """
    w_f32 = np.asarray(w, dtype=np.float32)
    if w_f32.ndim != 2:
        raise ValueError(f"Q4_G256 requires 2D matrix, got shape {w_f32.shape}")
    rows, cols = w_f32.shape
    g = min(256, cols) if group_size is None else int(group_size)
    if cols % g != 0 or g % 2 != 0:
        raise ValueError(f"cols ({cols}) must be divisible by even group_size ({g})")

    n_groups = cols // g
    wg = w_f32.reshape(rows, n_groups, g)
    scales = np.maximum(np.max(np.abs(wg), axis=-1) / np.float32(7.0), np.float32(eps)).astype("<f4")
    q = np.clip(np.rint(wg / scales[..., None]), -7.0, 7.0).astype(np.int16)
    u = (q + 8).astype(np.uint8)
    nibbles = (u[..., 0::2] & 0x0F) | ((u[..., 1::2] & 0x0F) << 4)

    out = np.empty((rows, n_groups, 4 + g // 2), dtype=np.uint8)
    out[..., :4] = np.ascontiguousarray(scales).view(np.uint8).reshape(rows, n_groups, 4)
    out[..., 4:] = nibbles
    return out.tobytes(), g


def unpack_q4_g256_np(
    payload: bytes,
    shape: Tuple[int, int],
    group_size: Optional[int] = None,
) -> np.ndarray:
    """Bit-exact Q4_G256 unpacker returning float32 [rows, cols]."""
    rows, cols = shape
    g = min(256, cols) if group_size is None else int(group_size)
    if cols % g != 0 or g % 2 != 0:
        raise ValueError(f"cols ({cols}) must be divisible by even group_size ({g})")
    n_groups = cols // g
    stride = 4 + g // 2

    buf = np.frombuffer(payload, dtype=np.uint8).reshape(rows, n_groups, stride)
    scales = np.ascontiguousarray(buf[..., :4]).view("<f4").reshape(rows, n_groups, 1)
    nibbles = buf[..., 4:]

    u0 = (nibbles & 0x0F).astype(np.int16) - 8
    u1 = ((nibbles >> 4) & 0x0F).astype(np.int16) - 8
    q = np.empty((rows, n_groups, g), dtype=np.int16)
    q[..., 0::2] = u0
    q[..., 1::2] = u1
    return (q.astype(np.float32) * scales).reshape(rows, cols).astype(np.float32)


def pack_q6_g256_np(
    w: np.ndarray,
    group_size: Optional[int] = None,
    eps: float = 1e-8,
) -> Tuple[bytes, int]:
    """Symmetric INT6 group-G packing matching CONTRACT_APEX_V2 Section 2.1(5).

    Per group of G weights (G divisible by 4):
      - scale: f32 (4 bytes, max(|w|) / 31.0)
      - 3*(G/4) bytes packing 4 weights into 24 bits LSB-first (biased by +32 into [1, 63]),
        achieving strictly 6.125 bpw at G=256.
    """
    w_f32 = np.asarray(w, dtype=np.float32)
    if w_f32.ndim != 2:
        raise ValueError(f"Q6_G256 requires 2D matrix, got shape {w_f32.shape}")
    rows, cols = w_f32.shape
    g = min(256, cols) if group_size is None else int(group_size)
    if cols % g != 0 or g % 4 != 0:
        raise ValueError(f"cols ({cols}) must be divisible by group_size ({g}) with g % 4 == 0")

    n_groups = cols // g
    wg = w_f32.reshape(rows, n_groups, g)
    scales = np.maximum(np.max(np.abs(wg), axis=-1) / np.float32(31.0), np.float32(eps)).astype("<f4")
    q = np.clip(np.rint(wg / scales[..., None]), -31.0, 31.0).astype(np.int16)
    u = (q + 32).astype(np.uint32).reshape(rows, n_groups, g // 4, 4)

    word24 = (
        (u[..., 0] & 0x3F)
        | ((u[..., 1] & 0x3F) << 6)
        | ((u[..., 2] & 0x3F) << 12)
        | ((u[..., 3] & 0x3F) << 18)
    )
    packed6 = np.empty((rows, n_groups, g // 4, 3), dtype=np.uint8)
    packed6[..., 0] = (word24 & 0xFF).astype(np.uint8)
    packed6[..., 1] = ((word24 >> 8) & 0xFF).astype(np.uint8)
    packed6[..., 2] = ((word24 >> 16) & 0xFF).astype(np.uint8)
    packed6_flat = packed6.reshape(rows, n_groups, (g * 3) // 4)

    out = np.empty((rows, n_groups, 4 + (g * 3) // 4), dtype=np.uint8)
    out[..., :4] = np.ascontiguousarray(scales).view(np.uint8).reshape(rows, n_groups, 4)
    out[..., 4:] = packed6_flat
    return out.tobytes(), g


def unpack_q6_g256_np(
    payload: bytes,
    shape: Tuple[int, int],
    group_size: Optional[int] = None,
    return_i8_and_scales: bool = False,
) -> Any:
    """Bit-exact Q6_G256 unpacker (unpacks to i8 in [-31, +31] + f32 scales or float32 matrix)."""
    rows, cols = shape
    g = min(256, cols) if group_size is None else int(group_size)
    if cols % g != 0 or g % 4 != 0:
        raise ValueError(f"cols ({cols}) must be divisible by group_size ({g}) with g % 4 == 0")
    n_groups = cols // g
    n_packed = (g * 3) // 4
    stride = 4 + n_packed

    buf = np.frombuffer(payload, dtype=np.uint8).reshape(rows, n_groups, stride)
    scales = np.ascontiguousarray(buf[..., :4]).view("<f4").reshape(rows, n_groups, 1)
    p = buf[..., 4:].reshape(rows, n_groups, g // 4, 3).astype(np.uint32)

    word24 = p[..., 0] | (p[..., 1] << 8) | (p[..., 2] << 16)
    u = np.empty((rows, n_groups, g // 4, 4), dtype=np.int16)
    u[..., 0] = (word24 & 0x3F).astype(np.int16) - 32
    u[..., 1] = ((word24 >> 6) & 0x3F).astype(np.int16) - 32
    u[..., 2] = ((word24 >> 12) & 0x3F).astype(np.int16) - 32
    u[..., 3] = ((word24 >> 18) & 0x3F).astype(np.int16) - 32
    q_i8 = u.reshape(rows, n_groups, g).astype(np.int8)

    if return_i8_and_scales:
        return q_i8.reshape(rows, cols), scales.reshape(rows, n_groups)
    return (q_i8.astype(np.float32) * scales).reshape(rows, cols).astype(np.float32)


def build_ft_lmh_split(
    lm_head_weight: np.ndarray,
    hot_vocab_size: int = 16384,
    token_frequencies: Optional[np.ndarray] = None,
    pack_banks: bool = True,
    q6_group_size: Optional[int] = None,
    q4_group_size: Optional[int] = None,
) -> Dict[str, Any]:
    """Partition `lm_head` [vocab_size, hidden_size] into FT-LMH Hot (Q6) and Cold (Q4) banks.

    Returns exact hot_ids (float32 exact integer token IDs per CONTRACT_APEX_V2 Section 2.2),
    cold_ids, hot_weight, cold_weight, optional packed byte payloads, and coverage diagnostics.
    """
    w = np.asarray(lm_head_weight, dtype=np.float32)
    if w.ndim != 2:
        raise ValueError(f"Expected 2D lm_head weight, got shape {w.shape}")
    vocab_size, hidden_size = w.shape
    if not (0 < hot_vocab_size < vocab_size):
        raise ValueError(f"hot_vocab_size ({hot_vocab_size}) must be in (0, {vocab_size})")

    if token_frequencies is None:
        # Standard BPE vocabularies assign lower IDs to more frequent merges (Zipf proxy)
        ranks = np.arange(vocab_size, dtype=np.float64) + 1.0
        freqs = 1.0 / np.power(ranks, 1.07)
    else:
        freqs = np.asarray(token_frequencies, dtype=np.float64).reshape(vocab_size)

    # Sort descending by frequency, deterministic ascending tie-break by token ID
    order = np.lexsort((np.arange(vocab_size), -freqs))
    hot_ids_int = np.sort(order[:hot_vocab_size]).astype(np.int32)
    cold_ids_int = np.sort(order[hot_vocab_size:]).astype(np.int32)

    total_freq = float(np.sum(freqs)) + 1e-12
    hot_coverage = float(np.sum(freqs[hot_ids_int]) / total_freq)

    hot_weight = np.ascontiguousarray(w[hot_ids_int], dtype=np.float32)
    cold_weight = np.ascontiguousarray(w[cold_ids_int], dtype=np.float32)

    result: Dict[str, Any] = {
        "hot_ids_int": hot_ids_int,
        "cold_ids_int": cold_ids_int,
        "hot_ids_f32": hot_ids_int.astype(np.float32),  # Canonical .pfrt v2 dtype
        "hot_weight": hot_weight,
        "cold_weight": cold_weight,
        "hot_vocab_size": hot_vocab_size,
        "cold_vocab_size": vocab_size - hot_vocab_size,
        "hot_frequency_coverage": hot_coverage,
    }

    if pack_banks:
        hot_bytes, hot_g = pack_q6_g256_np(hot_weight, group_size=q6_group_size)
        cold_bytes, cold_g = pack_q4_g256_np(cold_weight, group_size=q4_group_size)
        result["hot_q6_bytes"] = hot_bytes
        result["hot_q6_group_size"] = hot_g
        result["cold_q4_bytes"] = cold_bytes
        result["cold_q4_group_size"] = cold_g
        result["hot_bpw"] = (len(hot_bytes) * 8.0) / hot_weight.size
        result["cold_bpw"] = (len(cold_bytes) * 8.0) / cold_weight.size

    return result


# =============================================================================
# 5. Exact TerMA (arXiv:2608.24469) Dequant-Free Ternary Multiplicative Adapter
# =============================================================================


def terma_make_delta_np(
    u: np.ndarray,
    v: np.ndarray,
    alpha: float = 1.0,
) -> np.ndarray:
    """Build a ternary multiplicative delta matrix Delta in {-1, 0, +1} around identity +1.

    Delta = clip(round(1.0 + alpha * (u @ v.T)), -1, +1) in int8.
    When u @ v.T == 0, Delta == +1 (exact identity merge: W_tern * (+1) == W_tern).
    """
    u_f32 = np.asarray(u, dtype=np.float32)
    v_f32 = np.asarray(v, dtype=np.float32)
    raw = 1.0 + np.float32(alpha) * (u_f32 @ v_f32.T)
    return np.clip(np.rint(raw), -1.0, 1.0).astype(np.int8)


def terma_merge_np(w_tern: np.ndarray, delta: np.ndarray) -> np.ndarray:
    """Dequant-free TerMA merge: W_merged = W_tern (x) Delta with strict ternary closure.

    Both inputs must be exact ternary integers in {-1, 0, +1}. Because {-1, 0, +1}
    is closed under multiplication, W_merged is bit-exact pure ternary without any
    dequantization, re-quantization, or extra scale tensor!
    """
    wt = np.asarray(w_tern)
    dt = np.asarray(delta)
    if wt.shape != dt.shape:
        raise ValueError(f"Shape mismatch in TerMA merge: {wt.shape} vs {dt.shape}")
    if not np.all((wt == -1) | (wt == 0) | (wt == 1)):
        raise ValueError("w_tern must contain strictly ternary values in {-1, 0, +1}")
    if not np.all((dt == -1) | (dt == 0) | (dt == 1)):
        raise ValueError("delta must contain strictly ternary values in {-1, 0, +1}")
    merged = (wt.astype(np.int8) * dt.astype(np.int8)).astype(np.int8)
    return merged


def terma_verify_closure_np(
    w_tern: np.ndarray,
    delta: np.ndarray,
    w_merged: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Verify bit-exact ternary closure and report sparsity/sign-flip statistics."""
    merged = terma_merge_np(w_tern, delta) if w_merged is None else np.asarray(w_merged, dtype=np.int8)
    unique_vals = set(int(v) for v in np.unique(merged))
    is_pure_ternary = unique_vals.issubset({-1, 0, 1})
    is_exact = bool(np.array_equal(merged, (w_tern.astype(np.int8) * delta.astype(np.int8))))
    return {
        "is_pure_ternary": is_pure_ternary,
        "bit_exact_match": is_exact,
        "unique_values": sorted(unique_vals),
        "sparsity_before": float(np.mean(w_tern == 0)),
        "sparsity_after": float(np.mean(merged == 0)),
        "sign_flip_fraction": float(np.mean((w_tern != 0) & (delta == -1))),
        "zero_pruned_fraction": float(np.mean((w_tern != 0) & (delta == 0))),
    }


def terma_apply_jax(w_tern: Any, u: Any, v: Any, alpha: float = 1.0) -> Any:
    """JAX straight-through TerMA multiplicative adapter for Stage 2-3 fine-tuning."""
    if not HAS_JAX:
        raise ImportError("JAX is not installed in this environment.")
    raw = jnp.float32(1.0) + jnp.float32(alpha) * (u.astype(jnp.float32) @ v.astype(jnp.float32).T)
    delta_q = jnp.clip(jnp.round(raw), -1.0, 1.0)
    delta_ste = raw + jax.lax.stop_gradient(delta_q - raw)
    return (w_tern.astype(jnp.float32) * delta_ste).astype(w_tern.dtype)


# =============================================================================
# 6. Exact ResidualQuant (arXiv:2610.10381) Rotated 2-Bit Loop KV Codec
# =============================================================================


def make_residual_quant_signs(head_dim: int, seed: int = 2026) -> np.ndarray:
    """Deterministic Rademacher sign vector in {-1.0, +1.0} for Hadamard KV rotation."""
    rng = np.random.default_rng(seed)
    return rng.choice(np.array([-1.0, 1.0], dtype=np.float32), size=(head_dim,))


def residual_quant_encode_np(
    kv_target: np.ndarray,
    kv_anchor: np.ndarray,
    signs: Optional[np.ndarray] = None,
    bits: int = 2,
    eps: float = 1e-8,
) -> Dict[str, Any]:
    """Rotated 2-bit ResidualQuant loop KV encoder (arXiv:2610.10381).

    Encodes delta = kv_target - kv_anchor by:
      1. Applying deterministic orthogonal Hadamard rotation R(delta) = FWHT(delta * signs)
         along the `head_dim` last axis (converting channel outliers into near-Gaussian coords).
      2. Quantizing each rotated vector with 2-bit Lloyd-Max Gaussian optimal centroids
         scaled by per-vector FP16 RMS scale.
      3. Packing 4 2-bit codes per byte (LSB-first).
    Achieves >85% KV compression vs FP16 (>92% vs FP32) at head_dim >= 64.
    """
    if bits != 2:
        raise ValueError(f"ResidualQuant currently supports bits=2, got bits={bits}")
    target = np.asarray(kv_target, dtype=np.float32)
    anchor = np.asarray(kv_anchor, dtype=np.float32)
    if target.shape != anchor.shape:
        raise ValueError(f"Shape mismatch: target {target.shape} vs anchor {anchor.shape}")

    orig_shape = target.shape
    head_dim = orig_shape[-1]
    if head_dim % 4 != 0:
        raise ValueError(f"head_dim ({head_dim}) must be divisible by 4 for 2-bit packing")

    s_vec = make_residual_quant_signs(head_dim) if signs is None else np.asarray(signs, dtype=np.float32)
    resid = target - anchor
    rotated = fwht_last_axis(resid * s_vec, normalize=True)

    rms = np.sqrt(np.mean(rotated * rotated, axis=-1, keepdims=True) + np.float32(eps))
    scales_f16 = np.maximum(rms, np.float32(1e-5)).astype(np.float16)
    scales_f32 = scales_f16.astype(np.float32)
    normed = rotated / scales_f32

    # Map normalized rotated coordinates to 2-bit codes {0, 1, 2, 3} via Lloyd-Max thresholds
    codes = np.digitize(normed, _LLOYD_MAX_2BIT_THRESHOLDS).astype(np.uint8)
    c_grp = codes.reshape(*orig_shape[:-1], head_dim // 4, 4)
    packed = (
        (c_grp[..., 0] & 0x03)
        | ((c_grp[..., 1] & 0x03) << 2)
        | ((c_grp[..., 2] & 0x03) << 4)
        | ((c_grp[..., 3] & 0x03) << 6)
    ).astype(np.uint8)

    raw_fp16_bytes = target.size * 2
    raw_fp32_bytes = target.size * 4
    compressed_bytes = packed.nbytes + scales_f16.nbytes

    return {
        "packed_codes": packed,
        "scales_f16": scales_f16,
        "signs": s_vec,
        "shape": orig_shape,
        "bits": bits,
        "compressed_bytes": compressed_bytes,
        "raw_fp16_bytes": raw_fp16_bytes,
        "raw_fp32_bytes": raw_fp32_bytes,
        "compression_savings_vs_fp16": 1.0 - (compressed_bytes / raw_fp16_bytes),
        "compression_savings_vs_fp32": 1.0 - (compressed_bytes / raw_fp32_bytes),
    }


def residual_quant_decode_np(
    encoded: Dict[str, Any],
    kv_anchor: np.ndarray,
) -> np.ndarray:
    """Decode rotated 2-bit ResidualQuant loop KV back to float32."""
    packed = encoded["packed_codes"]
    scales_f32 = encoded["scales_f16"].astype(np.float32)
    s_vec = encoded["signs"].astype(np.float32)
    orig_shape = tuple(encoded["shape"])
    head_dim = orig_shape[-1]

    c = np.empty((*orig_shape[:-1], head_dim // 4, 4), dtype=np.uint8)
    c[..., 0] = packed & 0x03
    c[..., 1] = (packed >> 2) & 0x03
    c[..., 2] = (packed >> 4) & 0x03
    c[..., 3] = (packed >> 6) & 0x03
    codes = c.reshape(orig_shape)

    rotated_hat = _LLOYD_MAX_2BIT_LEVELS[codes] * scales_f32
    resid_hat = fwht_last_axis(rotated_hat, normalize=True) * s_vec
    return (np.asarray(kv_anchor, dtype=np.float32) + resid_hat).astype(np.float32)


def residual_quant_ste_jax(
    kv_target: Any,
    kv_anchor: Any,
    signs: Any,
    eps: float = 1e-8,
) -> Any:
    """JAX straight-through rotated 2-bit ResidualQuant simulation for TPU training."""
    if not HAS_JAX:
        raise ImportError("JAX is not installed in this environment.")
    resid = (kv_target - kv_anchor).astype(jnp.float32)
    s_vec = signs.astype(jnp.float32)
    rotated = fwht_last_axis_jax(resid * s_vec, normalize=True)
    rms = jnp.sqrt(jnp.mean(rotated * rotated, axis=-1, keepdims=True) + jnp.float32(eps))
    normed = rotated / rms
    levels = jnp.asarray(_LLOYD_MAX_2BIT_LEVELS, dtype=jnp.float32)
    # Nearest Lloyd-Max centroid
    idx = jnp.argmin(jnp.abs(normed[..., None] - levels), axis=-1)
    q_rot = levels[idx] * rms
    q_rot_ste = rotated + jax.lax.stop_gradient(q_rot - rotated)
    resid_hat = fwht_last_axis_jax(q_rot_ste, normalize=True) * s_vec
    return (kv_anchor.astype(jnp.float32) + resid_hat).astype(kv_target.dtype)


# =============================================================================
# 7. Pure-NumPy BF16 Helpers (for Top-64 Sparse Teacher Logit Caching on VM)
# =============================================================================


def float32_to_bf16_u16(x: np.ndarray) -> np.ndarray:
    """Round-to-nearest-even FP32 -> BF16 stored as raw uint16 (zero torch/jax dependency)."""
    arr = np.ascontiguousarray(x, dtype=np.float32)
    u32 = arr.view(np.uint32)
    # Round-to-nearest-even bias on lower 16 bits (skip NaNs)
    is_nan = (u32 & np.uint32(0x7FFFFFFF)) > np.uint32(0x7F800000)
    lsb = (u32 >> np.uint32(16)) & np.uint32(1)
    rounded = u32 + np.uint32(0x7FFF) + lsb
    bf16 = (rounded >> np.uint32(16)).astype(np.uint16)
    bf16_nan = ((u32 >> np.uint32(16)) | np.uint32(0x0040)).astype(np.uint16)
    return np.where(is_nan, bf16_nan, bf16)


def bf16_u16_to_float32(u16: np.ndarray) -> np.ndarray:
    """Convert raw uint16 BF16 bits back to float32."""
    u32 = np.asarray(u16, dtype=np.uint16).astype(np.uint32) << np.uint32(16)
    return u32.view(np.float32)


def pack_f32_le(arr: np.ndarray) -> bytes:
    """Serialize array as little-endian IEEE-754 float32 bytes."""
    return np.ascontiguousarray(arr, dtype="<f4").tobytes()


def verify_pfrt_header_magic(blob: bytes) -> Tuple[bool, int]:
    """Quick helper verifying PFRT v2 16-byte preamble."""
    if len(blob) < 16 or blob[:8] != b"PFRT\x02\x00\x00\x00":
        return False, 0
    (json_len,) = struct.unpack("<Q", blob[8:16])
    return True, int(json_len)


__all__ = [
    "HAS_JAX",
    "ternarize_absmean_fp32_np",
    "ternarize_absmean_fp32_ste_jax",
    "fwht_last_axis",
    "fwht_last_axis_jax",
    "kotms_rotate_weights_np",
    "kotms_rotate_activations_np",
    "kotms_unrotate_weights_np",
    "e2m_atq_init_np",
    "pack_bitcos_np",
    "unpack_bitcos_np",
    "pack_i2s_np",
    "unpack_i2s_np",
    "pack_bit1_np",
    "unpack_bit1_np",
    "pack_q4_g256_np",
    "unpack_q4_g256_np",
    "pack_q6_g256_np",
    "unpack_q6_g256_np",
    "build_ft_lmh_split",
    "terma_make_delta_np",
    "terma_merge_np",
    "terma_verify_closure_np",
    "terma_apply_jax",
    "make_residual_quant_signs",
    "residual_quant_encode_np",
    "residual_quant_decode_np",
    "residual_quant_ste_jax",
    "float32_to_bf16_u16",
    "bf16_u16_to_float32",
    "pack_f32_le",
    "verify_pfrt_header_magic",
]
