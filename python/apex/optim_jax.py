"""Frontier TPU-native Optimizers for PFR-T-Apex-3B (JAX + Pure-NumPy Kernels).

Implements four frontier optimization components designed to fit 3B-class
ternary grafting and self-distillation cleanly inside 16 GB TPU v5e-1 HBM:

1. ``Muon8LNorMuon`` (arXiv:2509.23106 + arXiv:2609.39114 + arXiv:2608.11612
   + arXiv:2610.26742):
   - Blockwise INT8 linear momentum quantization (block size B=256, ~74.8%
     momentum HBM reduction vs FP32).
   - BF16-safe ``Dion3 Gram Newton-Schulz`` orthogonalization in the compact
     n x n Gram space (saves 55-68% FLOPs on rectangular 10752 x 3072 SwiGLU
     matrices vs standard m x n Newton-Schulz) with zero-overhead Schatten-8
     strict spectral upper bound (``lambda_max(G) <= sqrt(||G^2||_F)``).
   - ``Polar Switch`` multi-phase minimax Remez coefficients (quintic lifting
     followed by exact cubic polar polishing for <1e-2 orthogonality error even
     on 100x ill-conditioned BF16-rounded matrices).
   - MLP-only ``NorMuon`` row-wise RMS scaling to balance SwiGLU neuron updates
     while preserving attention projection geometry.

2. ``WinQ`` (arXiv:2605.17471) with strict FP32 absmean parity (arXiv:2610.07853):
   - Periodic latent <-> quantized ternary interpolation reset to prevent
     latent-weight drift across deadzone boundaries.
   - Strict FP32 absmean scale calculation (never BF16 absmean) for both
     per-tensor (I2_S) and per-row (BITCOS) ternary quantization.

3. ``WSDLingerLoseSchedule`` (arXiv:2609.32902):
   - Warmup-Stable-Decay with a sharp 10% cooldown phase (avoiding prolonged
     decay stalls) plus a dedicated 0.25x learning-rate multiplier for ``lm_head``.

4. ``MuonRT`` (arXiv:2610.41104):
   - Momentum-free EMA teacher-student displacement optimizer (Delta = W_S - W_T)
     for Stage 2 self-distillation inside 16 GB HBM with zero momentum state.

Every kernel runs natively in pure NumPy (VM verification) and transparently
dispatches to JAX / ``jax.jit`` when ``jax`` is installed on Colab TPU v5e-1.

Maintainer: l4rp7
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

# Graceful optional JAX / Optax imports so VM tests run with zero GPU/TPU deps.
try:
    import jax  # type: ignore
    import jax.numpy as jnp  # type: ignore

    JAX_AVAILABLE = True
except (ImportError, OSError):
    jax = None  # type: ignore
    jnp = None  # type: ignore
    JAX_AVAILABLE = False

try:
    import optax  # type: ignore

    OPTAX_AVAILABLE = True
except (ImportError, OSError):
    optax = None  # type: ignore
    OPTAX_AVAILABLE = False


ArrayLike = Any


def is_jax_array(x: Any) -> bool:
    """Return True iff ``x`` is a JAX array or tracer."""
    if not JAX_AVAILABLE:
        return False
    return isinstance(x, jax.Array) or hasattr(x, "aval")


def _to_numpy_f32(x: ArrayLike) -> np.ndarray:
    if is_jax_array(x):
        return np.asarray(jax.device_get(x), dtype=np.float32)
    return np.asarray(x, dtype=np.float32)


# ---------------------------------------------------------------------------
# 1. Strict FP32 Absmean Ternary Quantizer & WinQ Reset
#    (arXiv:2610.07853 + arXiv:2605.17471)
# ---------------------------------------------------------------------------


def fp32_absmean_ternary_quant_np(
    w: np.ndarray,
    per_row: bool = False,
    eps: float = 1e-8,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Strict FP32 absmean ternary quantization (arXiv:2610.07853).

    Always promotes input weights to IEEE-754 ``float32`` before computing
    absmean scales so BF16 rounding never perturbs deadzone thresholds.

    Returns:
        ``(trits_i8, scale_f32, w_dequant_f32)`` where ``trits_i8`` has values
        strictly in ``{-1, 0, +1}``.
    """
    w_f32 = np.asarray(w, dtype=np.float32)
    if per_row and w_f32.ndim >= 2:
        gamma = np.mean(np.abs(w_f32), axis=-1, keepdims=True).astype(np.float32)
        safe_gamma = np.maximum(gamma, np.float32(eps))
        trits_f32 = np.clip(np.rint(w_f32 / safe_gamma), -1.0, 1.0).astype(np.float32)
        w_q = (trits_f32 * gamma).astype(np.float32)
        return trits_f32.astype(np.int8), gamma.squeeze(-1).astype(np.float32), w_q

    gamma_scalar = np.float32(np.mean(np.abs(w_f32), dtype=np.float64))
    safe_gamma = max(float(gamma_scalar), eps)
    trits_f32 = np.clip(np.rint(w_f32 / np.float32(safe_gamma)), -1.0, 1.0).astype(np.float32)
    w_q = (trits_f32 * gamma_scalar).astype(np.float32)
    return trits_f32.astype(np.int8), np.asarray(gamma_scalar, dtype=np.float32), w_q


def fp32_absmean_ternary_quant_jax(
    w: ArrayLike,
    per_row: bool = False,
    eps: float = 1e-8,
) -> Tuple[ArrayLike, ArrayLike, ArrayLike]:
    """JAX-native strict FP32 absmean ternary quantizer with STE support."""
    if not JAX_AVAILABLE:
        return fp32_absmean_ternary_quant_np(w, per_row=per_row, eps=eps)
    w_f32 = jnp.asarray(w, dtype=jnp.float32)
    if per_row and w_f32.ndim >= 2:
        gamma = jnp.mean(jnp.abs(w_f32), axis=-1, keepdims=True).astype(jnp.float32)
        safe_gamma = jnp.maximum(gamma, jnp.float32(eps))
        trits = jnp.clip(jnp.round(w_f32 / safe_gamma), -1.0, 1.0)
        w_q = (trits * gamma).astype(jnp.float32)
        return trits.astype(jnp.int8), jnp.squeeze(gamma, axis=-1), w_q

    gamma = jnp.mean(jnp.abs(w_f32)).astype(jnp.float32)
    safe_gamma = jnp.maximum(gamma, jnp.float32(eps))
    trits = jnp.clip(jnp.round(w_f32 / safe_gamma), -1.0, 1.0)
    w_q = (trits * gamma).astype(jnp.float32)
    return trits.astype(jnp.int8), gamma, w_q


def fp32_absmean_ste(w: ArrayLike, per_row: bool = False, eps: float = 1e-8) -> ArrayLike:
    """Straight-Through Estimator (STE) ternary projection using strict FP32 absmean."""
    if is_jax_array(w):
        w_f32 = jnp.asarray(w, dtype=jnp.float32)
        _, _, w_q = fp32_absmean_ternary_quant_jax(w_f32, per_row=per_row, eps=eps)
        return w_f32 + jax.lax.stop_gradient(w_q - w_f32)
    _, _, w_q = fp32_absmean_ternary_quant_np(w, per_row=per_row, eps=eps)
    return w_q


@dataclass
class WinQConfig:
    """Configuration for WinQ periodic latent <-> quantized interpolation reset."""

    reset_interval: int = 250
    alpha_start: float = 0.20
    alpha_end: float = 0.50
    per_row: bool = False
    eps: float = 1e-8
    warmup_skip_steps: int = 100


class WinQController:
    """WinQ periodic latent <-> quantized reset controller (arXiv:2605.17471).

    Every ``reset_interval`` steps (after ``warmup_skip_steps``), pulls latent
    FP32 master weights toward their exact FP32-absmean ternary projection:
        ``W_latent <- (1 - alpha) * W_latent + alpha * W_q``
    """

    def __init__(self, config: Optional[WinQConfig] = None, total_steps: int = 10_000) -> None:
        self.config = config or WinQConfig()
        self.total_steps = max(1, int(total_steps))
        self.num_resets: int = 0
        self.last_reset_step: int = -1

    def should_reset(self, step: int) -> bool:
        cfg = self.config
        if cfg.reset_interval <= 0 or step <= cfg.warmup_skip_steps:
            return False
        return (step % cfg.reset_interval) == 0

    def current_alpha(self, step: int) -> float:
        cfg = self.config
        frac = min(1.0, max(0.0, float(step) / float(self.total_steps)))
        return float(cfg.alpha_start + frac * (cfg.alpha_end - cfg.alpha_start))

    def apply_reset_array(
        self,
        w_latent: ArrayLike,
        alpha: float,
    ) -> Tuple[ArrayLike, Dict[str, float]]:
        """Interpolate a single FP32 master tensor toward its FP32-absmean ternary grid."""
        cfg = self.config
        if is_jax_array(w_latent):
            w_f32 = jnp.asarray(w_latent, dtype=jnp.float32)
            trits, _, w_q = fp32_absmean_ternary_quant_jax(
                w_f32, per_row=cfg.per_row, eps=cfg.eps
            )
            a = jnp.float32(alpha)
            w_new = (jnp.float32(1.0) - a) * w_f32 + a * w_q
            rel_gap = float(
                jnp.linalg.norm(w_f32 - w_q) / (jnp.linalg.norm(w_f32) + jnp.float32(cfg.eps))
            )
            sparsity = float(jnp.mean(trits == 0))
            return w_new, {"rel_quant_gap": rel_gap, "zero_sparsity": sparsity}

        w_f32 = np.asarray(w_latent, dtype=np.float32)
        trits, _, w_q = fp32_absmean_ternary_quant_np(w_f32, per_row=cfg.per_row, eps=cfg.eps)
        w_new = ((1.0 - alpha) * w_f32 + alpha * w_q).astype(np.float32)
        rel_gap = float(
            np.linalg.norm(w_f32 - w_q) / (np.linalg.norm(w_f32) + cfg.eps)
        )
        sparsity = float(np.mean(trits == 0))
        return w_new, {"rel_quant_gap": rel_gap, "zero_sparsity": sparsity}

    def maybe_reset_weights(
        self,
        weights: Dict[str, ArrayLike],
        step: int,
        ternary_keys: Optional[Sequence[str]] = None,
        force: bool = False,
    ) -> Tuple[Dict[str, ArrayLike], Dict[str, float]]:
        """Apply WinQ reset across ternary 2D master weights when triggered."""
        if not force and not self.should_reset(step):
            return weights, {"winq_triggered": 0.0}

        alpha = self.current_alpha(step)
        target_set = set(ternary_keys) if ternary_keys is not None else None
        updated: Dict[str, ArrayLike] = {}
        gaps: List[float] = []
        sparsities: List[float] = []

        for name, arr in weights.items():
            is_target = (
                (name in target_set)
                if target_set is not None
                else (
                    getattr(arr, "ndim", 0) == 2
                    and classify_param_role(name, tuple(arr.shape)) in ("mlp_2d", "attn_2d")
                )
            )
            if is_target:
                w_new, stats = self.apply_reset_array(arr, alpha)
                updated[name] = w_new
                gaps.append(stats["rel_quant_gap"])
                sparsities.append(stats["zero_sparsity"])
            else:
                updated[name] = arr

        self.num_resets += 1
        self.last_reset_step = int(step)
        return updated, {
            "winq_triggered": 1.0,
            "winq_alpha": alpha,
            "winq_mean_rel_gap": float(np.mean(gaps)) if gaps else 0.0,
            "winq_mean_sparsity": float(np.mean(sparsities)) if sparsities else 0.0,
            "winq_num_tensors": float(len(gaps)),
        }

    def state_dict(self) -> Dict[str, Any]:
        return {
            "num_resets": self.num_resets,
            "last_reset_step": self.last_reset_step,
            "total_steps": self.total_steps,
        }

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        self.num_resets = int(state.get("num_resets", 0))
        self.last_reset_step = int(state.get("last_reset_step", -1))
        self.total_steps = max(1, int(state.get("total_steps", self.total_steps)))


# ---------------------------------------------------------------------------
# 2. Blockwise INT8 Linear Momentum Quantization (B=256, arXiv:2509.23106)
# ---------------------------------------------------------------------------


@dataclass
class QuantizedMomentum8Bit:
    """Blockwise INT8 quantized momentum buffer with FP16/FP32 per-block scales."""

    q_int8: ArrayLike  # shape: [num_blocks, block_size], dtype=int8
    scales: ArrayLike  # shape: [num_blocks, 1], dtype=float16 (or float32)
    orig_shape: Tuple[int, ...]
    orig_numel: int
    block_size: int = 256

    def nbytes(self) -> int:
        q_bytes = int(np.prod(self.q_int8.shape)) * 1
        s_itemsize = 2 if str(self.scales.dtype) in ("float16", "bfloat16") else 4
        s_bytes = int(np.prod(self.scales.shape)) * s_itemsize
        return q_bytes + s_bytes

    def fp32_equivalent_nbytes(self) -> int:
        return int(self.orig_numel) * 4

    def memory_savings_ratio(self) -> float:
        fp32_b = self.fp32_equivalent_nbytes()
        if fp32_b <= 0:
            return 0.0
        return 1.0 - (float(self.nbytes()) / float(fp32_b))


def quantize_momentum_int8_blockwise(
    m: ArrayLike,
    block_size: int = 256,
    scale_dtype: str = "float16",
    eps: float = 1e-8,
) -> QuantizedMomentum8Bit:
    """Quantize a momentum tensor into symmetric INT8 blocks of size B=256."""
    orig_shape = tuple(int(d) for d in m.shape)
    orig_numel = int(np.prod(orig_shape))
    pad = (-orig_numel) % block_size

    if is_jax_array(m):
        flat = jnp.reshape(jnp.asarray(m, dtype=jnp.float32), (-1,))
        if pad > 0:
            flat = jnp.pad(flat, (0, pad))
        blocks = jnp.reshape(flat, (-1, block_size))
        absmax = jnp.max(jnp.abs(blocks), axis=-1, keepdims=True)
        scales_f32 = jnp.maximum(absmax / jnp.float32(127.0), jnp.float32(eps))
        q = jnp.clip(jnp.round(blocks / scales_f32), -127.0, 127.0).astype(jnp.int8)
        s_dt = jnp.float16 if scale_dtype == "float16" else jnp.float32
        scales = scales_f32.astype(s_dt)
        return QuantizedMomentum8Bit(
            q_int8=q,
            scales=scales,
            orig_shape=orig_shape,
            orig_numel=orig_numel,
            block_size=block_size,
        )

    flat = np.asarray(m, dtype=np.float32).reshape(-1)
    if pad > 0:
        flat = np.pad(flat, (0, pad), mode="constant")
    blocks = flat.reshape(-1, block_size)
    absmax = np.max(np.abs(blocks), axis=-1, keepdims=True)
    scales_f32 = np.maximum(absmax / np.float32(127.0), np.float32(eps))
    q = np.clip(np.rint(blocks / scales_f32), -127.0, 127.0).astype(np.int8)
    s_dt = np.float16 if scale_dtype == "float16" else np.float32
    scales = scales_f32.astype(s_dt)
    return QuantizedMomentum8Bit(
        q_int8=q,
        scales=scales,
        orig_shape=orig_shape,
        orig_numel=orig_numel,
        block_size=block_size,
    )


def dequantize_momentum_int8_blockwise(qm: QuantizedMomentum8Bit) -> ArrayLike:
    """Reconstruct FP32 momentum tensor from blockwise INT8 state."""
    if is_jax_array(qm.q_int8):
        blocks = qm.q_int8.astype(jnp.float32) * qm.scales.astype(jnp.float32)
        flat = jnp.reshape(blocks, (-1,))[: qm.orig_numel]
        return jnp.reshape(flat, qm.orig_shape)

    blocks = qm.q_int8.astype(np.float32) * qm.scales.astype(np.float32)
    flat = blocks.reshape(-1)[: qm.orig_numel]
    return flat.reshape(qm.orig_shape).astype(np.float32)


# ---------------------------------------------------------------------------
# 3. BF16-Safe Dion3 Gram Newton-Schulz + Polar Switch Coefficients
#    (arXiv:2609.39114 + arXiv:2608.11612)
# ---------------------------------------------------------------------------

# Exact Remez-optimal Polar Switch 5-step schedule on [1e-2, 1.0]:
#   Phase 1 (steps 0..3): minimax odd quintic lifting maps [0.01, 1.0] -> [0.9875, 1.0125]
#   Phase 2 (step 4):     cubic polar switch M = 1.5*I - 0.5*G (zero G^2 matmul!)
#                         polishes [0.9875, 1.0125] -> [0.99976, 1.00000].
POLAR_SWITCH_COEFFS_5: Tuple[Tuple[float, float, float, str], ...] = (
    (8.013236, -23.386565, 17.273418, "quintic"),
    (3.636586, -2.776637, 0.558332, "quintic"),
    (2.661300, -2.016895, 0.470994, "quintic"),
    (1.975733, -1.378036, 0.403433, "quintic"),
    (1.500000, -0.500000, 0.000000, "cubic"),
)

# Fast 4-step Polar Switch variant (saves ~64.4% FLOPs on 10752 x 3072 SwiGLU)
POLAR_SWITCH_COEFFS_4: Tuple[Tuple[float, float, float, str], ...] = (
    (8.013236, -23.386565, 17.273418, "quintic"),
    (3.636586, -2.776637, 0.558332, "quintic"),
    (2.661300, -2.016895, 0.470994, "quintic"),
    (1.975733, -1.378036, 0.403433, "quintic"),
)


def estimate_gram_ns_flops(
    m: int,
    n: int,
    steps: int = 5,
    use_polar_switch_fast: bool = False,
    syrk_gram: bool = True,
) -> Dict[str, float]:
    """Compare exact FLOPs of Classic Muon NS vs Dion3 Gram NS on an m x n matrix."""
    rows = max(int(m), int(n))
    cols = min(int(m), int(n))

    classic_steps = max(5, int(steps))
    classic_flops = float(classic_steps) * (4.0 * rows * cols * cols + 2.0 * cols * cols * cols)

    coeffs = (
        POLAR_SWITCH_COEFFS_4[:steps]
        if (use_polar_switch_fast and steps <= 4)
        else POLAR_SWITCH_COEFFS_5[:steps]
    )
    gram_init = (1.0 if syrk_gram else 2.0) * rows * cols * cols
    final_proj = 2.0 * rows * cols * cols
    sym_mm = 1.0 if syrk_gram else 2.0
    inner_flops = 0.0
    n_steps = len(coeffs)
    for idx, (_, _, _, kind) in enumerate(coeffs):
        is_first = idx == 0
        is_last = idx == (n_steps - 1)
        if kind == "quintic":
            inner_flops += sym_mm * cols * cols * cols
            if not is_first:
                inner_flops += 2.0 * cols * cols * cols
            if not is_last:
                inner_flops += (sym_mm + 2.0) * cols * cols * cols
        else:
            if not is_first:
                inner_flops += 2.0 * cols * cols * cols
            if not is_last:
                inner_flops += (sym_mm + 2.0) * cols * cols * cols

    gram_flops = gram_init + inner_flops + final_proj
    savings_pct = 100.0 * (1.0 - gram_flops / max(classic_flops, 1.0))
    return {
        "rows": float(rows),
        "cols": float(cols),
        "classic_ns_flops": classic_flops,
        "dion3_gram_ns_flops": gram_flops,
        "flops_savings_pct": savings_pct,
        "speedup_factor": classic_flops / max(gram_flops, 1.0),
    }


def _simulate_bf16_round_np(x: np.ndarray) -> np.ndarray:
    """Round FP32 array to exact IEEE BF16 precision (RNE on lower 16 mantissa bits)."""
    u32 = np.asarray(x, dtype=np.float32).view(np.uint32)
    rounding_bias = np.uint32(0x7FFF) + ((u32 >> np.uint32(16)) & np.uint32(1))
    bf16_u32 = (u32 + rounding_bias) & np.uint32(0xFFFF0000)
    return bf16_u32.view(np.float32)


def dion3_gram_newton_schulz_np(
    x: np.ndarray,
    steps: int = 5,
    bf16_safe: bool = True,
    simulate_bf16_input: bool = False,
    eps: float = 1e-7,
    damping: float = 1e-6,
    use_polar_switch_fast: bool = False,
) -> np.ndarray:
    """Pure-NumPy BF16-safe Dion3 Gram Newton-Schulz with Polar Switch coefficients.

    Uses the zero-extra-matmul Schatten-8 strict spectral upper bound:
        ``lambda_max(G) <= sqrt(||G^2||_F)``
    which guarantees all singular values lie strictly in ``(0, 1]`` for every
    possible matrix (preventing Remez polynomial overshoot) while reusing ``G^2``
    directly on iteration 0.
    """
    arr = np.asarray(x, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError(f"dion3_gram_newton_schulz expects 2D matrix, got shape {arr.shape}")

    transposed = False
    if arr.shape[0] < arr.shape[1]:
        arr = arr.T
        transposed = True

    if simulate_bf16_input:
        arr = _simulate_bf16_round_np(arr)

    _, n = arr.shape
    frob = float(np.linalg.norm(arr))
    if frob < eps:
        out = np.zeros_like(arr, dtype=np.float32)
        return out.T if transposed else out

    # Step A: Frobenius pre-normalization + FP32-accumulated Gram matrix G0
    x0 = (arr / np.float32(frob + eps)).astype(np.float32)
    g0 = (x0.T @ x0).astype(np.float32)
    g0_sq = (g0 @ g0).astype(np.float32)

    # Step B: Strict Schatten-8 spectral upper bound (100% deterministic, never underestimates!)
    # Since G0 has eigenvalues sigma_i^2, ||G0^2||_F = sqrt(sum sigma_i^8) >= sigma_max^4.
    lambda_upper = math.sqrt(max(float(np.linalg.norm(g0_sq)), eps * eps)) * 1.005
    inv_sigma = 1.0 / math.sqrt(max(lambda_upper, eps))
    inv_sigma2 = inv_sigma * inv_sigma

    x0 = (x0 * np.float32(inv_sigma)).astype(np.float32)
    g = (g0 * np.float32(inv_sigma2)).astype(np.float32)
    g2_cached = (g0_sq * np.float32(inv_sigma2 * inv_sigma2)).astype(np.float32)

    eye_n = np.eye(n, dtype=np.float32)
    if bf16_safe and damping > 0.0:
        g = g + np.float32(damping) * eye_n
        # Incorporate damping cleanly into cached g2 on step 0: (G + dI)^2 = G^2 + 2dG + d^2 I
        g2_cached = (
            g2_cached
            + np.float32(2.0 * damping) * (g - np.float32(damping) * eye_n)
            + np.float32(damping * damping) * eye_n
        )

    coeffs = (
        POLAR_SWITCH_COEFFS_4[:steps]
        if (use_polar_switch_fast and steps <= 4)
        else POLAR_SWITCH_COEFFS_5[:steps]
    )
    if steps > len(coeffs):
        coeffs = coeffs + ((1.5, -0.5, 0.0, "cubic"),) * (steps - len(coeffs))

    q_acc: Optional[np.ndarray] = None
    n_iters = len(coeffs)
    for idx, (a, b, c, kind) in enumerate(coeffs):
        is_last = idx == (n_iters - 1)
        if kind == "quintic":
            g2 = g2_cached if idx == 0 else (g @ g)
            m_mat = np.float32(a) * eye_n + np.float32(b) * g + np.float32(c) * g2
            q_acc = m_mat if q_acc is None else (q_acc @ m_mat)
            if not is_last:
                m2 = m_mat @ m_mat
                g = m2 @ g
        else:
            m_mat = np.float32(a) * eye_n + np.float32(b) * g
            q_acc = m_mat if q_acc is None else (q_acc @ m_mat)
            if not is_last:
                g2 = g @ g
                g3 = g2 @ g
                g = (
                    np.float32(a * a) * g
                    + np.float32(2.0 * a * b) * g2
                    + np.float32(b * b) * g3
                )

    assert q_acc is not None
    out = (x0 @ q_acc).astype(np.float32)
    return out.T if transposed else out


def dion3_gram_newton_schulz_jax(
    x: ArrayLike,
    steps: int = 5,
    bf16_safe: bool = True,
    eps: float = 1e-7,
    damping: float = 1e-6,
    use_polar_switch_fast: bool = False,
) -> ArrayLike:
    """JAX-native TPU v5e-1 BF16-safe Dion3 Gram Newton-Schulz with Polar Switch."""
    if not JAX_AVAILABLE:
        return dion3_gram_newton_schulz_np(
            x,
            steps=steps,
            bf16_safe=bf16_safe,
            eps=eps,
            damping=damping,
            use_polar_switch_fast=use_polar_switch_fast,
        )

    arr = jnp.asarray(x, dtype=jnp.float32)
    transposed = arr.shape[0] < arr.shape[1]
    if transposed:
        arr = jnp.swapaxes(arr, -1, -2)

    _, n = arr.shape
    frob = jnp.linalg.norm(arr)
    x0 = arr / (frob + jnp.float32(eps))

    # TPU MXU: BF16 operand inputs with explicit FP32 accumulation for BF16-safe Gram!
    x0_bf16 = x0.astype(jnp.bfloat16) if bf16_safe else x0
    g0 = jnp.matmul(
        jnp.swapaxes(x0_bf16, -1, -2),
        x0_bf16,
        preferred_element_type=jnp.float32,
    )
    g0_sq = jnp.matmul(g0, g0, preferred_element_type=jnp.float32)

    # Strict Schatten-8 spectral upper bound (reuses g0_sq on step 0!)
    lambda_upper = jnp.sqrt(jnp.maximum(jnp.linalg.norm(g0_sq), jnp.float32(eps * eps))) * jnp.float32(1.005)
    inv_sigma = jax.lax.rsqrt(jnp.maximum(lambda_upper, jnp.float32(eps)))
    inv_sigma2 = inv_sigma * inv_sigma

    x0 = x0 * inv_sigma
    g = g0 * inv_sigma2
    g2_cached = g0_sq * (inv_sigma2 * inv_sigma2)

    eye_n = jnp.eye(n, dtype=jnp.float32)
    if bf16_safe and damping > 0.0:
        d = jnp.float32(damping)
        g2_cached = g2_cached + jnp.float32(2.0) * d * g + (d * d) * eye_n
        g = g + d * eye_n

    coeffs = (
        POLAR_SWITCH_COEFFS_4[:steps]
        if (use_polar_switch_fast and steps <= 4)
        else POLAR_SWITCH_COEFFS_5[:steps]
    )
    if steps > len(coeffs):
        coeffs = coeffs + ((1.5, -0.5, 0.0, "cubic"),) * (steps - len(coeffs))

    q_acc = None
    n_iters = len(coeffs)
    for idx, (a, b, c, kind) in enumerate(coeffs):
        is_last = idx == (n_iters - 1)
        if kind == "quintic":
            g2 = g2_cached if idx == 0 else jnp.matmul(g, g, preferred_element_type=jnp.float32)
            m_mat = jnp.float32(a) * eye_n + jnp.float32(b) * g + jnp.float32(c) * g2
            q_acc = (
                m_mat
                if q_acc is None
                else jnp.matmul(q_acc, m_mat, preferred_element_type=jnp.float32)
            )
            if not is_last:
                m2 = jnp.matmul(m_mat, m_mat, preferred_element_type=jnp.float32)
                g = jnp.matmul(m2, g, preferred_element_type=jnp.float32)
        else:
            m_mat = jnp.float32(a) * eye_n + jnp.float32(b) * g
            q_acc = (
                m_mat
                if q_acc is None
                else jnp.matmul(q_acc, m_mat, preferred_element_type=jnp.float32)
            )
            if not is_last:
                g2 = jnp.matmul(g, g, preferred_element_type=jnp.float32)
                g3 = jnp.matmul(g2, g, preferred_element_type=jnp.float32)
                g = (
                    jnp.float32(a * a) * g
                    + jnp.float32(2.0 * a * b) * g2
                    + jnp.float32(b * b) * g3
                )

    out = jnp.matmul(
        x0.astype(jnp.bfloat16) if bf16_safe else x0,
        q_acc.astype(jnp.bfloat16) if bf16_safe else q_acc,
        preferred_element_type=jnp.float32,
    )
    out = jnp.where(frob < jnp.float32(eps), jnp.zeros_like(out), out)
    return jnp.swapaxes(out, -1, -2) if transposed else out


def dion3_gram_newton_schulz(
    x: ArrayLike,
    steps: int = 5,
    bf16_safe: bool = True,
    eps: float = 1e-7,
    damping: float = 1e-6,
    use_polar_switch_fast: bool = False,
) -> ArrayLike:
    """Backend-agnostic dispatch for BF16-safe Dion3 Gram Newton-Schulz."""
    if is_jax_array(x):
        return dion3_gram_newton_schulz_jax(
            x,
            steps=steps,
            bf16_safe=bf16_safe,
            eps=eps,
            damping=damping,
            use_polar_switch_fast=use_polar_switch_fast,
        )
    return dion3_gram_newton_schulz_np(
        x,
        steps=steps,
        bf16_safe=bf16_safe,
        eps=eps,
        damping=damping,
        use_polar_switch_fast=use_polar_switch_fast,
    )


# ---------------------------------------------------------------------------
# 4. MLP-only NorMuon Row-Wise RMS Scaling (arXiv:2610.26742)
# ---------------------------------------------------------------------------


def normuon_row_rms_scale(
    ortho_update: ArrayLike,
    row_v_ema: ArrayLike,
    step: int,
    beta2: float = 0.95,
    eps: float = 1e-8,
) -> Tuple[ArrayLike, ArrayLike]:
    """Apply MLP-only NorMuon row-wise RMS normalization to an orthogonalized update."""
    bias_corr = 1.0 - (beta2 ** max(1, int(step)))

    if is_jax_array(ortho_update):
        o_f32 = jnp.asarray(ortho_update, dtype=jnp.float32)
        v_prev = jnp.asarray(row_v_ema, dtype=jnp.float32)
        row_ms = jnp.mean(o_f32 * o_f32, axis=-1, keepdims=True)
        v_new = jnp.float32(beta2) * v_prev + jnp.float32(1.0 - beta2) * row_ms
        v_hat = v_new / jnp.float32(bias_corr)
        row_rms = jnp.sqrt(v_hat) + jnp.float32(eps)
        global_rms = jnp.sqrt(jnp.mean(o_f32 * o_f32)) + jnp.float32(eps)
        scaled = (o_f32 / row_rms) * global_rms
        return scaled, v_new

    o_f32 = np.asarray(ortho_update, dtype=np.float32)
    v_prev = np.asarray(row_v_ema, dtype=np.float32)
    row_ms = np.mean(o_f32 * o_f32, axis=-1, keepdims=True, dtype=np.float64).astype(np.float32)
    v_new = (beta2 * v_prev + (1.0 - beta2) * row_ms).astype(np.float32)
    v_hat = v_new / np.float32(bias_corr)
    row_rms = np.sqrt(v_hat) + np.float32(eps)
    global_rms = np.float32(math.sqrt(float(np.mean(o_f32.astype(np.float64) ** 2))) + eps)
    scaled = ((o_f32 / row_rms) * global_rms).astype(np.float32)
    return scaled, v_new


# ---------------------------------------------------------------------------
# 5. Parameter Role Routing (MLP vs Attention vs lm_head vs Embed/Adapters)
# ---------------------------------------------------------------------------


def classify_param_role(name: str, shape: Tuple[int, ...]) -> str:
    """Classify a parameter tensor for Muon8LNorMuon / WSD routing."""
    lower = name.lower()
    if "lm_head" in lower:
        return "lm_head"
    if "embed_tokens" in lower or "wte" in lower:
        return "embed"
    if len(shape) < 2 or min(shape) < 16:
        return "adapter_1d"
    if any(tok in lower for tok in ("mlp", "gate_proj", "up_proj", "down_proj", "ffn")):
        if "atlas" in lower:
            return "adapter_1d"
        return "mlp_2d"
    if any(tok in lower for tok in ("self_attn", "q_proj", "k_proj", "v_proj", "o_proj")):
        return "attn_2d"
    if "terma" in lower:
        return "mlp_2d"
    return "adapter_1d"


# ---------------------------------------------------------------------------
# 6. WSDLingerLoseSchedule (arXiv:2609.32902)
# ---------------------------------------------------------------------------


@dataclass
class WSDConfig:
    """Warmup-Stable-Decay with sharp 10% cooldown & 0.25x lm_head LR multiplier."""

    peak_lr: float = 3e-4
    min_lr_ratio: float = 0.05
    total_steps: int = 10_000
    warmup_frac: float = 0.03
    cooldown_frac: float = 0.10
    lm_head_lr_mult: float = 0.25
    muon_lr_mult: float = 5.0
    cooldown_shape: str = "1-sqrt"


class WSDLingerLoseSchedule:
    """WSD-Linger-Lose learning rate schedule (arXiv:2609.32902).

    Maintains a flat plateau during ternary flip exploration, executes a sharp
    10% cooldown, and applies an explicit ``0.25x`` LR multiplier to ``lm_head``.
    """

    def __init__(self, config: Optional[WSDConfig] = None) -> None:
        self.config = config or WSDConfig()
        self.warmup_steps = max(1, int(round(self.config.total_steps * self.config.warmup_frac)))
        self.cooldown_steps = max(1, int(round(self.config.total_steps * self.config.cooldown_frac)))
        self.stable_end_step = max(self.warmup_steps, self.config.total_steps - self.cooldown_steps)

    def lr_multiplier(self, step: int) -> Tuple[float, str]:
        s = max(0, int(step))
        cfg = self.config
        if s < self.warmup_steps:
            return float(s + 1) / float(self.warmup_steps), "warmup"
        if s < self.stable_end_step:
            return 1.0, "stable"

        progress = min(
            1.0,
            max(0.0, float(s - self.stable_end_step) / float(max(1, self.cooldown_steps))),
        )
        if cfg.cooldown_shape == "cosine":
            decay = 0.5 * (1.0 + math.cos(math.pi * progress))
        else:
            decay = 1.0 - math.sqrt(progress)
        mult = cfg.min_lr_ratio + (1.0 - cfg.min_lr_ratio) * decay
        return float(mult), "cooldown"

    def get_lrs(self, step: int) -> Dict[str, Any]:
        mult, phase = self.lr_multiplier(step)
        base_lr = self.config.peak_lr * mult
        return {
            "base_lr": float(base_lr),
            "muon_lr": float(base_lr * self.config.muon_lr_mult),
            "adam_lr": float(base_lr),
            "lm_head_lr": float(base_lr * self.config.lm_head_lr_mult),
            "multiplier": float(mult),
            "phase": phase,
        }

    def state_dict(self) -> Dict[str, Any]:
        return {
            "peak_lr": self.config.peak_lr,
            "min_lr_ratio": self.config.min_lr_ratio,
            "total_steps": self.config.total_steps,
            "warmup_frac": self.config.warmup_frac,
            "cooldown_frac": self.config.cooldown_frac,
            "lm_head_lr_mult": self.config.lm_head_lr_mult,
            "muon_lr_mult": self.config.muon_lr_mult,
            "cooldown_shape": self.config.cooldown_shape,
        }

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        self.config = WSDConfig(
            peak_lr=float(state.get("peak_lr", self.config.peak_lr)),
            min_lr_ratio=float(state.get("min_lr_ratio", self.config.min_lr_ratio)),
            total_steps=int(state.get("total_steps", self.config.total_steps)),
            warmup_frac=float(state.get("warmup_frac", self.config.warmup_frac)),
            cooldown_frac=float(state.get("cooldown_frac", self.config.cooldown_frac)),
            lm_head_lr_mult=float(state.get("lm_head_lr_mult", self.config.lm_head_lr_mult)),
            muon_lr_mult=float(state.get("muon_lr_mult", self.config.muon_lr_mult)),
            cooldown_shape=str(state.get("cooldown_shape", self.config.cooldown_shape)),
        )
        self.warmup_steps = max(1, int(round(self.config.total_steps * self.config.warmup_frac)))
        self.cooldown_steps = max(1, int(round(self.config.total_steps * self.config.cooldown_frac)))
        self.stable_end_step = max(self.warmup_steps, self.config.total_steps - self.cooldown_steps)


# ---------------------------------------------------------------------------
# 7. Muon8LNorMuon Optimizer (Full Stateful JAX + NumPy Implementation)
# ---------------------------------------------------------------------------


@dataclass
class Muon8LNorMuonConfig:
    """Configuration for Muon8LNorMuon."""

    momentum: float = 0.95
    nesterov: bool = True
    ns_steps: int = 5
    use_polar_switch_fast: bool = False
    bf16_safe: bool = True
    block_size: int = 256
    scale_dtype: str = "float16"
    normuon_mlp_only: bool = True
    normuon_beta2: float = 0.95
    weight_decay: float = 0.01
    adam_beta1: float = 0.9
    adam_beta2: float = 0.95
    adam_eps: float = 1e-8
    grad_clip_norm: float = 1.0


class Muon8LNorMuon:
    """Frontier TPU optimizer combining INT8 blockwise momentum (B=256),
    BF16-safe Dion3 Gram Newton-Schulz, Polar Switch, and MLP-only NorMuon.
    """

    def __init__(self, config: Optional[Muon8LNorMuonConfig] = None) -> None:
        self.config = config or Muon8LNorMuonConfig()

    def init_state(self, params: Dict[str, ArrayLike]) -> Dict[str, Any]:
        """Initialize compact optimizer state (INT8 momentum for 2D matrices)."""
        cfg = self.config
        param_states: Dict[str, Dict[str, Any]] = {}
        for name, p in params.items():
            shape = tuple(int(d) for d in p.shape)
            role = classify_param_role(name, shape)
            if role in ("mlp_2d", "attn_2d"):
                zeros = (
                    jnp.zeros(shape, dtype=jnp.float32)
                    if is_jax_array(p)
                    else np.zeros(shape, dtype=np.float32)
                )
                qm = quantize_momentum_int8_blockwise(
                    zeros, block_size=cfg.block_size, scale_dtype=cfg.scale_dtype
                )
                entry: Dict[str, Any] = {
                    "role": role,
                    "m_q": qm.q_int8,
                    "m_scale": qm.scales,
                    "orig_shape": list(qm.orig_shape),
                    "orig_numel": qm.orig_numel,
                }
                if role == "mlp_2d" and cfg.normuon_mlp_only:
                    entry["row_v"] = (
                        jnp.zeros((shape[0], 1), dtype=jnp.float32)
                        if is_jax_array(p)
                        else np.zeros((shape[0], 1), dtype=np.float32)
                    )
                param_states[name] = entry
            else:
                zeros = (
                    jnp.zeros(shape, dtype=jnp.float32)
                    if is_jax_array(p)
                    else np.zeros(shape, dtype=np.float32)
                )
                param_states[name] = {
                    "role": role,
                    "exp_avg": zeros,
                    "exp_avg_sq": zeros.copy() if not is_jax_array(zeros) else jnp.zeros_like(zeros),
                }

        return {"step": 0, "params": param_states}

    def memory_report(self, opt_state: Dict[str, Any]) -> Dict[str, float]:
        """Compute exact optimizer state bytes vs FP32 baseline."""
        int8_bytes = 0
        fp32_equiv_muon_bytes = 0
        adam_bytes = 0
        normuon_bytes = 0
        for st in opt_state.get("params", {}).values():
            role = st.get("role", "adapter_1d")
            if role in ("mlp_2d", "attn_2d"):
                q = st["m_q"]
                s = st["m_scale"]
                q_b = int(np.prod(q.shape)) * 1
                s_item = 2 if str(s.dtype) in ("float16", "bfloat16") else 4
                s_b = int(np.prod(s.shape)) * s_item
                int8_bytes += q_b + s_b
                fp32_equiv_muon_bytes += int(st["orig_numel"]) * 4
                if "row_v" in st:
                    normuon_bytes += int(np.prod(st["row_v"].shape)) * 4
            else:
                m1 = st["exp_avg"]
                m2 = st["exp_avg_sq"]
                adam_bytes += (int(np.prod(m1.shape)) + int(np.prod(m2.shape))) * 4

        total_bytes = int8_bytes + normuon_bytes + adam_bytes
        muon_savings_pct = (
            100.0 * (1.0 - float(int8_bytes + normuon_bytes) / float(fp32_equiv_muon_bytes))
            if fp32_equiv_muon_bytes > 0
            else 0.0
        )
        return {
            "muon_int8_bytes": float(int8_bytes),
            "normuon_row_bytes": float(normuon_bytes),
            "muon_fp32_baseline_bytes": float(fp32_equiv_muon_bytes),
            "muon_memory_savings_pct": float(muon_savings_pct),
            "adam_state_bytes": float(adam_bytes),
            "total_opt_state_bytes": float(total_bytes),
        }

    def step(
        self,
        params: Dict[str, ArrayLike],
        grads: Dict[str, ArrayLike],
        opt_state: Dict[str, Any],
        lrs: Dict[str, float],
    ) -> Tuple[Dict[str, ArrayLike], Dict[str, Any], Dict[str, float]]:
        """Execute one Muon8LNorMuon step across all active parameters."""
        cfg = self.config
        next_step = int(opt_state["step"]) + 1
        use_jax = any(is_jax_array(v) for v in params.values())

        sq_norm_sum = 0.0
        for name, g in grads.items():
            if name not in params:
                continue
            if use_jax:
                sq_norm_sum = sq_norm_sum + jnp.sum(jnp.asarray(g, dtype=jnp.float32) ** 2)
            else:
                sq_norm_sum += float(np.sum(np.asarray(g, dtype=np.float64) ** 2))

        if use_jax:
            grad_norm = jnp.sqrt(sq_norm_sum + jnp.float32(1e-12))
            clip_coef = jnp.minimum(
                jnp.float32(1.0),
                jnp.float32(cfg.grad_clip_norm) / (grad_norm + jnp.float32(1e-6)),
            )
        else:
            grad_norm = math.sqrt(sq_norm_sum + 1e-12)
            clip_coef = min(1.0, cfg.grad_clip_norm / (grad_norm + 1e-6))

        new_params: Dict[str, ArrayLike] = {}
        new_pstates: Dict[str, Dict[str, Any]] = {}
        old_pstates = opt_state["params"]

        muon_lr = float(lrs.get("muon_lr", lrs.get("base_lr", 1e-3)))
        adam_lr = float(lrs.get("adam_lr", lrs.get("base_lr", 3e-4)))
        lm_head_lr = float(lrs.get("lm_head_lr", adam_lr * 0.25))

        for name, p in params.items():
            if name not in grads:
                new_params[name] = p
                new_pstates[name] = old_pstates[name]
                continue

            g_raw = grads[name]
            st = old_pstates[name]
            role = st["role"]

            if role in ("mlp_2d", "attn_2d"):
                qm_prev = QuantizedMomentum8Bit(
                    q_int8=st["m_q"],
                    scales=st["m_scale"],
                    orig_shape=tuple(st["orig_shape"]),
                    orig_numel=int(st["orig_numel"]),
                    block_size=cfg.block_size,
                )
                m_prev = dequantize_momentum_int8_blockwise(qm_prev)
                if use_jax:
                    g = jnp.asarray(g_raw, dtype=jnp.float32) * clip_coef
                    p_f32 = jnp.asarray(p, dtype=jnp.float32)
                    m_new = jnp.float32(cfg.momentum) * m_prev + jnp.float32(1.0 - cfg.momentum) * g
                    u = (
                        jnp.float32(cfg.momentum) * m_new + jnp.float32(1.0 - cfg.momentum) * g
                        if cfg.nesterov
                        else m_new
                    )
                else:
                    g = (np.asarray(g_raw, dtype=np.float32) * np.float32(clip_coef)).astype(np.float32)
                    p_f32 = np.asarray(p, dtype=np.float32)
                    m_new = (cfg.momentum * m_prev + (1.0 - cfg.momentum) * g).astype(np.float32)
                    u = (
                        (cfg.momentum * m_new + (1.0 - cfg.momentum) * g).astype(np.float32)
                        if cfg.nesterov
                        else m_new
                    )

                ortho = dion3_gram_newton_schulz(
                    u,
                    steps=cfg.ns_steps,
                    bf16_safe=cfg.bf16_safe,
                    use_polar_switch_fast=cfg.use_polar_switch_fast,
                )

                m_rows, n_cols = p_f32.shape
                aspect_scale = math.sqrt(max(1.0, float(m_rows) / float(max(1, n_cols))))

                new_st: Dict[str, Any] = {
                    "role": role,
                    "orig_shape": list(qm_prev.orig_shape),
                    "orig_numel": qm_prev.orig_numel,
                }
                if role == "mlp_2d" and cfg.normuon_mlp_only and "row_v" in st:
                    ortho, row_v_new = normuon_row_rms_scale(
                        ortho, st["row_v"], step=next_step, beta2=cfg.normuon_beta2
                    )
                    new_st["row_v"] = row_v_new

                qm_next = quantize_momentum_int8_blockwise(
                    m_new, block_size=cfg.block_size, scale_dtype=cfg.scale_dtype
                )
                new_st["m_q"] = qm_next.q_int8
                new_st["m_scale"] = qm_next.scales

                if use_jax:
                    p_next = p_f32 * jnp.float32(1.0 - muon_lr * cfg.weight_decay) - jnp.float32(
                        muon_lr * aspect_scale
                    ) * ortho
                else:
                    p_next = (
                        p_f32 * np.float32(1.0 - muon_lr * cfg.weight_decay)
                        - np.float32(muon_lr * aspect_scale) * ortho
                    ).astype(np.float32)

                new_params[name] = p_next
                new_pstates[name] = new_st
            else:
                lr = lm_head_lr if role == "lm_head" else adam_lr
                wd = 0.0 if role == "adapter_1d" else cfg.weight_decay
                bc1 = 1.0 - (cfg.adam_beta1 ** next_step)
                bc2 = 1.0 - (cfg.adam_beta2 ** next_step)

                if use_jax:
                    g = jnp.asarray(g_raw, dtype=jnp.float32) * clip_coef
                    p_f32 = jnp.asarray(p, dtype=jnp.float32)
                    m1 = jnp.float32(cfg.adam_beta1) * st["exp_avg"] + jnp.float32(1.0 - cfg.adam_beta1) * g
                    m2 = jnp.float32(cfg.adam_beta2) * st["exp_avg_sq"] + jnp.float32(1.0 - cfg.adam_beta2) * (g * g)
                    m1_hat = m1 / jnp.float32(bc1)
                    m2_hat = m2 / jnp.float32(bc2)
                    p_next = p_f32 * jnp.float32(1.0 - lr * wd) - jnp.float32(lr) * (
                        m1_hat / (jnp.sqrt(m2_hat) + jnp.float32(cfg.adam_eps))
                    )
                else:
                    g = (np.asarray(g_raw, dtype=np.float32) * np.float32(clip_coef)).astype(np.float32)
                    p_f32 = np.asarray(p, dtype=np.float32)
                    m1 = (cfg.adam_beta1 * st["exp_avg"] + (1.0 - cfg.adam_beta1) * g).astype(np.float32)
                    m2 = (cfg.adam_beta2 * st["exp_avg_sq"] + (1.0 - cfg.adam_beta2) * (g * g)).astype(np.float32)
                    m1_hat = m1 / np.float32(bc1)
                    m2_hat = m2 / np.float32(bc2)
                    p_next = (
                        p_f32 * np.float32(1.0 - lr * wd)
                        - np.float32(lr) * (m1_hat / (np.sqrt(m2_hat) + np.float32(cfg.adam_eps)))
                    ).astype(np.float32)

                new_params[name] = p_next
                new_pstates[name] = {
                    "role": role,
                    "exp_avg": m1,
                    "exp_avg_sq": m2,
                }

        new_opt_state = {"step": next_step, "params": new_pstates}
        metrics = {
            "grad_norm": float(grad_norm) if not use_jax else float(jax.device_get(grad_norm)),
            "muon_lr": muon_lr,
            "adam_lr": adam_lr,
            "lm_head_lr": lm_head_lr,
        }
        return new_params, new_opt_state, metrics


# ---------------------------------------------------------------------------
# 8. MuonRT: Momentum-Free EMA Teacher-Student Displacement Optimizer
#    (arXiv:2610.41104)
# ---------------------------------------------------------------------------


@dataclass
class MuonRTConfig:
    """Configuration for MuonRT momentum-free Stage-2 distillation optimizer."""

    ema_decay: float = 0.99
    disp_beta: float = 0.65
    ns_steps: int = 4
    use_polar_switch_fast: bool = True
    bf16_safe: bool = True
    weight_decay: float = 0.005
    grad_clip_norm: float = 1.0
    eps: float = 1e-8


class MuonRT:
    """Momentum-free EMA Teacher-Student Displacement Optimizer (arXiv:2610.41104).

    Uses the EMA teacher displacement ``Delta = W_S - W_T`` as an implicit
    momentum proxy during Stage 2 self-distillation, eliminating optimizer
    momentum buffers completely inside 16 GB HBM.
    """

    def __init__(self, config: Optional[MuonRTConfig] = None) -> None:
        self.config = config or MuonRTConfig()

    def init_state(self, student_params: Dict[str, ArrayLike]) -> Dict[str, Any]:
        """Initialize EMA teacher copy ``W_T`` (zero separate momentum tensors)."""
        teacher_params: Dict[str, ArrayLike] = {}
        for k, v in student_params.items():
            if is_jax_array(v):
                teacher_params[k] = jnp.array(v, dtype=jnp.float32)
            else:
                teacher_params[k] = np.array(v, dtype=np.float32, copy=True)
        return {
            "step": 0,
            "teacher_params": teacher_params,
            "momentum_buffers_bytes": 0,
        }

    def step(
        self,
        student_params: Dict[str, ArrayLike],
        grads: Dict[str, ArrayLike],
        rt_state: Dict[str, Any],
        lr: float,
    ) -> Tuple[Dict[str, ArrayLike], Dict[str, Any], Dict[str, float]]:
        """Update student weights via displacement-augmented Gram NS and advance EMA teacher."""
        cfg = self.config
        next_step = int(rt_state["step"]) + 1
        teacher_params = rt_state["teacher_params"]
        use_jax = any(is_jax_array(v) for v in student_params.values())

        sq_norm = 0.0
        for name, g in grads.items():
            if name not in student_params:
                continue
            if use_jax:
                sq_norm = sq_norm + jnp.sum(jnp.asarray(g, dtype=jnp.float32) ** 2)
            else:
                sq_norm += float(np.sum(np.asarray(g, dtype=np.float64) ** 2))

        if use_jax:
            grad_norm = jnp.sqrt(sq_norm + jnp.float32(1e-12))
            clip_coef = jnp.minimum(
                jnp.float32(1.0),
                jnp.float32(cfg.grad_clip_norm) / (grad_norm + jnp.float32(1e-6)),
            )
        else:
            grad_norm = math.sqrt(sq_norm + 1e-12)
            clip_coef = min(1.0, cfg.grad_clip_norm / (grad_norm + 1e-6))

        new_student: Dict[str, ArrayLike] = {}
        new_teacher: Dict[str, ArrayLike] = {}
        disp_norms: List[float] = []

        tau = min(cfg.ema_decay, 1.0 - 1.0 / float(next_step + 1))

        for name, w_s in student_params.items():
            w_t = teacher_params[name]
            if name not in grads:
                new_student[name] = w_s
                new_teacher[name] = w_t
                continue

            if use_jax:
                ws = jnp.asarray(w_s, dtype=jnp.float32)
                wt = jnp.asarray(w_t, dtype=jnp.float32)
                g = jnp.asarray(grads[name], dtype=jnp.float32) * clip_coef
                delta = ws - wt
                g_norm = jnp.linalg.norm(g) + jnp.float32(cfg.eps)
                d_norm = jnp.linalg.norm(delta)
                disp_proxy = jnp.where(
                    d_norm > jnp.float32(cfg.eps),
                    delta * (g_norm / (d_norm + jnp.float32(cfg.eps))),
                    jnp.zeros_like(delta),
                )
                eff_grad = g - jnp.float32(cfg.disp_beta) * disp_proxy

                if ws.ndim == 2 and min(ws.shape) >= 8:
                    upd = dion3_gram_newton_schulz_jax(
                        eff_grad,
                        steps=cfg.ns_steps,
                        bf16_safe=cfg.bf16_safe,
                        use_polar_switch_fast=cfg.use_polar_switch_fast,
                    )
                    scale = math.sqrt(max(1.0, float(ws.shape[0]) / float(max(1, ws.shape[1]))))
                    ws_next = ws * jnp.float32(1.0 - lr * cfg.weight_decay) - jnp.float32(
                        lr * scale
                    ) * upd
                else:
                    rms = jnp.sqrt(jnp.mean(eff_grad * eff_grad)) + jnp.float32(cfg.eps)
                    ws_next = ws - jnp.float32(lr) * (eff_grad / rms)

                wt_next = jnp.float32(tau) * wt + jnp.float32(1.0 - tau) * ws_next
                disp_norms.append(float(jax.device_get(d_norm)))
            else:
                ws = np.asarray(w_s, dtype=np.float32)
                wt = np.asarray(w_t, dtype=np.float32)
                g = (np.asarray(grads[name], dtype=np.float32) * np.float32(clip_coef)).astype(np.float32)
                delta = (ws - wt).astype(np.float32)
                g_norm = float(np.linalg.norm(g)) + cfg.eps
                d_norm = float(np.linalg.norm(delta))
                if d_norm > cfg.eps:
                    disp_proxy = delta * np.float32(g_norm / (d_norm + cfg.eps))
                else:
                    disp_proxy = np.zeros_like(delta, dtype=np.float32)
                eff_grad = (g - np.float32(cfg.disp_beta) * disp_proxy).astype(np.float32)

                if ws.ndim == 2 and min(ws.shape) >= 8:
                    upd = dion3_gram_newton_schulz_np(
                        eff_grad,
                        steps=cfg.ns_steps,
                        bf16_safe=cfg.bf16_safe,
                        use_polar_switch_fast=cfg.use_polar_switch_fast,
                    )
                    scale = math.sqrt(max(1.0, float(ws.shape[0]) / float(max(1, ws.shape[1]))))
                    ws_next = (
                        ws * np.float32(1.0 - lr * cfg.weight_decay) - np.float32(lr * scale) * upd
                    ).astype(np.float32)
                else:
                    rms = math.sqrt(float(np.mean(eff_grad.astype(np.float64) ** 2))) + cfg.eps
                    ws_next = (ws - np.float32(lr / rms) * eff_grad).astype(np.float32)

                wt_next = (np.float32(tau) * wt + np.float32(1.0 - tau) * ws_next).astype(np.float32)
                disp_norms.append(d_norm)

            new_student[name] = ws_next
            new_teacher[name] = wt_next

        new_rt_state = {
            "step": next_step,
            "teacher_params": new_teacher,
            "momentum_buffers_bytes": 0,
        }
        metrics = {
            "grad_norm": float(grad_norm) if not use_jax else float(jax.device_get(grad_norm)),
            "mean_displacement_norm": float(np.mean(disp_norms)) if disp_norms else 0.0,
            "ema_decay": float(tau),
            "momentum_buffers_bytes": 0.0,
        }
        return new_student, new_rt_state, metrics


# ---------------------------------------------------------------------------
# Self-Contained Verification Suite (Pure NumPy VM Test)
# ---------------------------------------------------------------------------


def run_self_tests() -> Dict[str, Any]:
    """Run deterministic mathematical unit tests for all optimizers on CPU VM."""
    rng = np.random.default_rng(2026)

    # 1. Dion3 Gram Newton-Schulz orthogonality + BF16 safety + FLOP savings
    raw = rng.standard_normal((448, 128)).astype(np.float32)
    u_ref, _, vt_ref = np.linalg.svd(raw, full_matrices=False)
    s_ill = np.geomspace(1.0, 0.01, num=128).astype(np.float32)
    mat_ill = (u_ref * s_ill) @ vt_ref

    ortho = dion3_gram_newton_schulz_np(mat_ill, steps=5, bf16_safe=True, simulate_bf16_input=True)
    gram_err = float(
        np.linalg.norm(ortho.T @ ortho - np.eye(128, dtype=np.float32)) / math.sqrt(128.0)
    )
    assert gram_err < 1e-2, f"Gram NS orthogonality error too high: {gram_err:.6f}"

    # Also test wide matrix (transposed path)
    ortho_wide = dion3_gram_newton_schulz_np(mat_ill.T, steps=5, bf16_safe=True)
    gram_err_wide = float(
        np.linalg.norm(ortho_wide @ ortho_wide.T - np.eye(128, dtype=np.float32)) / math.sqrt(128.0)
    )
    assert gram_err_wide < 1e-2, f"Wide Gram NS orthogonality error too high: {gram_err_wide:.6f}"

    flop_stats_4 = estimate_gram_ns_flops(10752, 3072, steps=4, use_polar_switch_fast=True, syrk_gram=True)
    flop_stats_5 = estimate_gram_ns_flops(10752, 3072, steps=5, use_polar_switch_fast=False, syrk_gram=True)
    assert flop_stats_5["flops_savings_pct"] >= 55.0, (
        f"Expected >=55% FLOP savings on 10752x3072 (5-step), got {flop_stats_5['flops_savings_pct']:.2f}%"
    )
    assert flop_stats_4["flops_savings_pct"] >= 60.0, (
        f"Expected >=60% FLOP savings on 10752x3072 (4-step), got {flop_stats_4['flops_savings_pct']:.2f}%"
    )

    # 2. INT8 blockwise momentum quantization (B=256) savings & fidelity
    m_big = rng.standard_normal((512, 256)).astype(np.float32) * 0.05
    qm = quantize_momentum_int8_blockwise(m_big, block_size=256, scale_dtype="float16")
    m_rec = dequantize_momentum_int8_blockwise(qm)
    rel_qerr = float(np.linalg.norm(m_big - m_rec) / np.linalg.norm(m_big))
    savings_ratio = qm.memory_savings_ratio()
    assert savings_ratio > 0.74, f"Expected >74% INT8 savings, got {savings_ratio:.4f}"
    assert rel_qerr < 0.02, f"Expected <2% INT8 dequant error, got {rel_qerr:.4f}"

    # 3. Muon8LNorMuon full step + WSDLingerLoseSchedule + WinQ reset
    params = {
        "layers.0.mlp.gate_proj.weight": rng.standard_normal((256, 128)).astype(np.float32) * 0.04,
        "layers.0.self_attn.q_proj.weight": rng.standard_normal((128, 128)).astype(np.float32) * 0.04,
        "lm_head.hot_weight": rng.standard_normal((64, 128)).astype(np.float32) * 0.04,
        "layers.0.lp_dst.mlp_gain": np.ones((8, 128), dtype=np.float32),
    }
    opt = Muon8LNorMuon(Muon8LNorMuonConfig(ns_steps=5, block_size=256))
    sched = WSDLingerLoseSchedule(WSDConfig(peak_lr=3e-4, total_steps=100, cooldown_frac=0.10))
    winq = WinQController(WinQConfig(reset_interval=5, warmup_skip_steps=2), total_steps=100)
    state = opt.init_state(params)
    mem_rep = opt.memory_report(state)
    assert mem_rep["muon_memory_savings_pct"] > 72.0

    lrs_stable = sched.get_lrs(50)
    lrs_cool = sched.get_lrs(95)
    assert abs(lrs_stable["lm_head_lr"] / lrs_stable["adam_lr"] - 0.25) < 1e-9
    assert lrs_stable["phase"] == "stable" and lrs_cool["phase"] == "cooldown"
    assert lrs_cool["base_lr"] < lrs_stable["base_lr"]

    targets = {k: rng.standard_normal(v.shape).astype(np.float32) * 0.02 for k, v in params.items()}
    init_loss = sum(float(np.mean((params[k] - targets[k]) ** 2)) for k in params)
    for s in range(1, 6):
        grads = {k: (2.0 / params[k].size) * (params[k] - targets[k]) for k in params}
        params, state, _ = opt.step(params, grads, state, sched.get_lrs(s))
        params, _ = winq.maybe_reset_weights(params, step=s)
    assert winq.num_resets == 1
    final_loss = sum(float(np.mean((params[k] - targets[k]) ** 2)) for k in params)
    assert final_loss < init_loss, f"Expected Muon8LNorMuon loss drop: {init_loss} -> {final_loss}"

    # 4. MuonRT momentum-free displacement descent test
    rt_opt = MuonRT(MuonRTConfig(ema_decay=0.9, disp_beta=0.5, ns_steps=4))
    rt_params = {
        "terma.0.a": rng.standard_normal((128, 16)).astype(np.float32) * 0.1,
        "clock_ode.lambda": np.ones((4,), dtype=np.float32) * 0.2,
    }
    rt_targets = {k: np.zeros_like(v) for k, v in rt_params.items()}
    rt_state = rt_opt.init_state(rt_params)
    assert rt_state["momentum_buffers_bytes"] == 0
    rt_loss0 = sum(float(np.mean((rt_params[k] - rt_targets[k]) ** 2)) for k in rt_params)
    for _ in range(10):
        rt_grads = {k: (2.0 / rt_params[k].size) * (rt_params[k] - rt_targets[k]) for k in rt_params}
        rt_params, rt_state, _ = rt_opt.step(rt_params, rt_grads, rt_state, lr=0.01)
    rt_loss1 = sum(float(np.mean((rt_params[k] - rt_targets[k]) ** 2)) for k in rt_params)
    assert rt_loss1 < rt_loss0, f"Expected MuonRT loss drop: {rt_loss0} -> {rt_loss1}"

    return {
        "gram_ns_ortho_err_tall_bf16": gram_err,
        "gram_ns_ortho_err_wide": gram_err_wide,
        "swiglu_10752x3072_4step_savings_pct": flop_stats_4["flops_savings_pct"],
        "swiglu_10752x3072_5step_savings_pct": flop_stats_5["flops_savings_pct"],
        "int8_momentum_savings_pct": savings_ratio * 100.0,
        "int8_dequant_rel_err": rel_qerr,
        "muon_opt_savings_pct": mem_rep["muon_memory_savings_pct"],
        "muon_loss_drop": (init_loss, final_loss),
        "muon_rt_loss_drop": (rt_loss0, rt_loss1),
        "muon_rt_momentum_bytes": rt_state["momentum_buffers_bytes"],
    }


if __name__ == "__main__":
    results = run_self_tests()
    print("[optim_jax.py] ALL SELF-TESTS PASSED:")
    for k, v in results.items():
        print(f"  {k}: {v}")
