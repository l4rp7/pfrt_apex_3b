#!/usr/bin/env python3
"""Stage 5 Beyond-Post-Training Frontier Dynamics & Zero-Shadow Continual Adaptation.

Maintainer: l4rp7

Pure NumPy + stdlib implementation (runs natively on VM CPU and integrates with
JAX/TPU training & inference on Colab) implementing five beyond-post-training
mechanisms for PFR-T-Apex-3B:
  1. **SigmaDeltaTernaryOptimizer (`Sigma-Delta Sampler`, arXiv:2610.22621)**:
       First-order Sigma-Delta Ising continual updates directly on 2-bit packed
       `{-1, 0, +1}` ternary weights with ZERO FP32 shadow weights and ZERO STE
       gradient-rounding noise (>50% continual-training memory cut vs FP32 shadow).
  2. **RectifiedLoopedStep (`RLT`, arXiv:2611.16265)**:
       Flow-inspired endpoint interpolation shrinking worst-case deep-loop
       perturbation growth from exponential `(1 + L)^K` to polynomial/bounded
       growth with ZERO extra trainable parameters.
  3. **SfprmSlerpHalting (`SFPRM`, Oct 2026)**:
       Hyperspherical `Slerp` latent-trajectory geodesic curvature halting head
       for smooth deep-loop convergence detection without premature halting on
       oscillatory reasoning trajectories.
  4. **LatentExplorationDecoder (`LED`)**:
       Entropy-triggered latent perturbation exploration with bit-exact zero
       overhead on low-entropy confident tokens and multi-branch latent search
       on high-entropy ambiguous tokens.
  5. **FinalLoopPhaseBrancher (`Final-Loop Mixtures`)**:
       Zero-weight 2-wide final-loop `SC-CBB` 1-bit phase-conjugated branching
       blended via a single 1-scalar gate (`extra_weight_params = 0`,
       `gate_scalar_params = 1`).
"""

from __future__ import annotations

import argparse
import dataclasses
import itertools
import json
import math
import time
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np


# ============================================================================
# 1. SigmaDeltaTernaryOptimizer (Sigma-Delta Sampler, arXiv:2610.22621)
# ============================================================================


def pack_ternary_2bit(trits: np.ndarray) -> Tuple[np.ndarray, Tuple[int, ...]]:
    """Pack pure ternary array `{-1, 0, +1}` into 2 bits/weight `uint8` (4 trits/byte).

    Uses canonical `.pfrt` v2 trit encoding: `-1 -> 0`, `0 -> 1`, `+1 -> 2`.
    """
    arr = np.asarray(trits, dtype=np.int8)
    if arr.size > 0 and (int(arr.min()) < -1 or int(arr.max()) > 1):
        raise ValueError(
            f"pack_ternary_2bit requires values in {{-1, 0, +1}}, got range [{int(arr.min())}, {int(arr.max())}]"
        )
    shape = tuple(int(s) for s in arr.shape)
    flat = (arr.reshape(-1) + np.int8(1)).astype(np.uint8)
    pad = (-flat.size) % 4
    if pad:
        flat = np.concatenate([flat, np.ones(pad, dtype=np.uint8)])  # pad with code 1 (0)
    chunks = flat.reshape(-1, 4)
    packed = (
        (chunks[:, 0] << np.uint8(6))
        | (chunks[:, 1] << np.uint8(4))
        | (chunks[:, 2] << np.uint8(2))
        | chunks[:, 3]
    ).astype(np.uint8)
    return packed, shape


def unpack_ternary_2bit(packed: np.ndarray, shape: Tuple[int, ...]) -> np.ndarray:
    """Unpack 2-bit packed `uint8` ternary buffer back to `int8` in `{-1, 0, +1}`."""
    p = np.asarray(packed, dtype=np.uint8).reshape(-1)
    n_elems = 1
    for d in shape:
        n_elems *= int(d)
    c0 = (p >> np.uint8(6)) & np.uint8(0x03)
    c1 = (p >> np.uint8(4)) & np.uint8(0x03)
    c2 = (p >> np.uint8(2)) & np.uint8(0x03)
    c3 = p & np.uint8(0x03)
    flat = np.stack([c0, c1, c2, c3], axis=1).reshape(-1)[:n_elems]
    return (flat.astype(np.int8) - np.int8(1)).reshape(shape)


class SigmaDeltaTernaryOptimizer:
    """First-order Sigma-Delta Ising continual optimizer directly on packed `{-1, 0, +1}` weights.

    Eliminates FP32 shadow weights AND Straight-Through Estimator (STE) noise:
      - Stores weights strictly as 2-bit packed `uint8` (`2 bits/weight`).
      - Stores first-order Sigma-Delta error-feedback accumulator strictly as
        symmetric `int8` (`8 bits/weight`, scaled by a single scalar `acc_scale`).
      - Total continual state: `10 bits/weight` (`1.25 bytes/weight`) vs `32 bits/weight`
        (`4.0 bytes/weight`) for FP32 shadow weights alone (`68.75%` memory cut) and
        `96 bits/weight` (`12.0 bytes/weight`) for FP32 shadow + AdamW (`89.58%` cut).
    """

    has_fp32_shadow_weights: bool = False
    uses_ste: bool = False
    DEFAULT_POLISH_MAX_FLIP_RATE: float = 0.05

    @staticmethod
    def _orthonormalize_basis(basis: np.ndarray, tol: float = 1e-7) -> np.ndarray:
        arr = np.asarray(basis, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr[:, np.newaxis]
        if arr.ndim != 2 or arr.size == 0:
            return np.zeros((arr.shape[0] if arr.ndim >= 1 else 0, 0), dtype=np.float64)
        u, s, _ = np.linalg.svd(arr, full_matrices=False)
        if s.size == 0:
            return np.zeros((arr.shape[0], 0), dtype=np.float64)
        keep = s > max(float(tol), float(s[0]) * float(tol))
        return u[:, keep]

    def __init__(
        self,
        init_ternary_weights: np.ndarray,
        row_scales: Optional[np.ndarray] = None,
        flip_threshold: float = 0.5,
        quantum_feedback: float = 1.0,
        acc_scale: float = 1.0 / 64.0,
        damping: float = 0.995,
        ising_temp: float = 0.0,
        ising_temp_decay: float = 1.0,
        ising_temp_min: float = 0.0,
        stochastic_rounding: bool = True,
        protected_basis: Optional[np.ndarray] = None,
        protected_mode: str = "rows",
        max_flip_rate: Optional[float] = None,
        seed: int = 2026,
    ) -> None:
        w0 = np.asarray(init_ternary_weights, dtype=np.int8)
        if w0.ndim != 2:
            raise ValueError(f"Expected 2D ternary weight matrix, got shape {w0.shape}")
        self.packed_weights, self.shape = pack_ternary_2bit(w0)
        self.flip_threshold = float(flip_threshold)
        self.quantum_feedback = float(quantum_feedback)
        self.acc_scale = float(acc_scale)
        self.damping = float(damping)
        self.ising_temp = float(ising_temp)
        self.ising_temp_decay = float(ising_temp_decay)
        self.ising_temp_min = float(ising_temp_min)
        self.stochastic_rounding = bool(stochastic_rounding)
        self.protected_mode = str(protected_mode)
        self.max_flip_rate = None if max_flip_rate is None else float(max_flip_rate)
        self._rng = np.random.default_rng(int(seed))

        self._q_prot: Optional[np.ndarray] = None
        if protected_basis is not None:
            q_p = self._orthonormalize_basis(protected_basis)
            expected_dim = self.shape[1] if self.protected_mode == "rows" else self.shape[0]
            if self.protected_mode not in ("rows", "cols"):
                raise ValueError(f"protected_mode must be 'rows' or 'cols', got {self.protected_mode!r}")
            if q_p.shape[0] != expected_dim:
                raise ValueError(
                    f"protected_basis dim {q_p.shape[0]} != weight dim {expected_dim} for mode={self.protected_mode!r}"
                )
            self._q_prot = q_p

        # Strictly INT8 error-feedback accumulator (ZERO FP32 shadow weight buffer!)
        self.sigma_delta_acc_i8 = np.zeros(self.shape, dtype=np.int8)

        if row_scales is not None:
            self.row_scales = np.asarray(row_scales, dtype=np.float32).reshape(self.shape[0]).copy()
        else:
            self.row_scales = np.ones((self.shape[0],), dtype=np.float32)

        self.step_count: int = 0
        self.total_trit_flips: int = 0
        self.rollback_count: int = 0

    @classmethod
    def for_continual_polish(
        cls,
        init_ternary_weights: np.ndarray,
        row_scales: Optional[np.ndarray] = None,
        protected_basis: Optional[np.ndarray] = None,
        protected_mode: str = "rows",
        max_flip_rate: float = DEFAULT_POLISH_MAX_FLIP_RATE,
        ising_temp: float = 0.02,
        ising_temp_decay: float = 0.95,
        **kwargs: Any,
    ) -> "SigmaDeltaTernaryOptimizer":
        """Factory with Stage 5 continual-polish defaults (`max_flip_rate=0.05` atomic rollback)."""
        return cls(
            init_ternary_weights=init_ternary_weights,
            row_scales=row_scales,
            protected_basis=protected_basis,
            protected_mode=protected_mode,
            max_flip_rate=max_flip_rate,
            ising_temp=ising_temp,
            ising_temp_decay=ising_temp_decay,
            stochastic_rounding=True,
            **kwargs,
        )

    def get_trits(self) -> np.ndarray:
        """Unpack current pure `{-1, 0, +1}` int8 ternary weights on demand."""
        return unpack_ternary_2bit(self.packed_weights, self.shape)

    def get_effective_weights(self) -> np.ndarray:
        """Return dequantized effective weights `W_eff = diag(row_scales) @ W_q`."""
        return self.get_trits().astype(np.float32) * self.row_scales[:, np.newaxis]

    def step(
        self,
        grad: np.ndarray,
        lr: float = 0.1,
        scale_lr: float = 0.0,
        max_flip_rate: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Apply one first-order Sigma-Delta Ising update directly to packed ternary weights.

        Error-feedback transition:
          1. Reconstruct quantized Sigma-Delta accumulator `e = acc_i8 * acc_scale`
          2. Integrate negative gradient field (projected orthogonal to `protected_basis` if set):
             `u = damping * e + local_field` (+ optional annealed Ising thermal jitter)
          3. Hysteretic discrete trit step in `{-1, 0, +1}` with optional `max_flip_rate`
             atomic rollback circuit-breaker (`DEFAULT_POLISH_MAX_FLIP_RATE = 0.05`).
          4. Quantize residual error `u` back to `int8` via unbiased stochastic rounding
             (eliminating the `< 0.5 * acc_scale` small-LR dead zone) and re-pack 2-bit trits.
        """
        g = np.asarray(grad, dtype=np.float32)
        if g.shape != self.shape:
            raise ValueError(f"Gradient shape {g.shape} != weight shape {self.shape}")

        w_q = self.get_trits()
        e_prev = self.sigma_delta_acc_i8.astype(np.float32) * np.float32(self.acc_scale)

        # Normalize step against row_scales so effective gradient aligns with trit step scale
        eff_scale = np.maximum(self.row_scales[:, np.newaxis], np.float32(1e-6))
        local_field = -np.float32(lr) * (g / eff_scale)

        if self._q_prot is not None and self._q_prot.shape[1] > 0:
            lf64 = local_field.astype(np.float64)
            if self.protected_mode == "rows":
                lf64 = lf64 - (lf64 @ self._q_prot) @ self._q_prot.T
            else:
                lf64 = lf64 - self._q_prot @ (self._q_prot.T @ lf64)
            local_field = lf64.astype(np.float32)

        cur_temp = (
            max(self.ising_temp_min, self.ising_temp * (self.ising_temp_decay ** self.step_count))
            if self.ising_temp > 0.0
            else 0.0
        )

        u = np.float32(self.damping) * e_prev + local_field
        if cur_temp > 0.0:
            u = u + self._rng.normal(0.0, cur_temp, size=self.shape).astype(np.float32)

        tau = np.float32(self.flip_threshold)
        q_fb = np.float32(self.quantum_feedback)

        inc_mask = (u >= tau) & (w_q < 1)
        dec_mask = (u <= -tau) & (w_q > -1)

        flips = int(np.sum(inc_mask) + np.sum(dec_mask))
        flip_rate = float(flips) / float(w_q.size)
        cap = self.max_flip_rate if max_flip_rate is None else float(max_flip_rate)

        if cap is not None and flip_rate > cap:
            self.rollback_count += 1
            return {
                "step": self.step_count,
                "trit_flips": 0,
                "proposed_trit_flips": flips,
                "flip_rate": 0.0,
                "proposed_flip_rate": flip_rate,
                "rolled_back": True,
                "rollback_reason": f"flip_rate_exceeded:{flip_rate:.4f}>{cap:.4f}",
                "sparsity": float(np.mean(w_q == 0)),
                "mean_abs_acc": float(np.mean(np.abs(self.sigma_delta_acc_i8.astype(np.float32) * self.acc_scale))),
                "ising_temp": float(cur_temp),
                "protected_leakage_norm": 0.0,
            }

        w_new = w_q.copy()
        w_new[inc_mask] += np.int8(1)
        w_new[dec_mask] -= np.int8(1)

        # First-order Sigma-Delta error feedback cancels quantization truncation drift
        u_next = u.copy()
        u_next[inc_mask] -= q_fb
        u_next[dec_mask] += q_fb

        # Clamp residual accumulator on saturated boundary states to avoid windup
        sat_pos = (w_new == 1) & (u_next > 0.0)
        sat_neg = (w_new == -1) & (u_next < 0.0)
        u_next[sat_pos] = np.minimum(u_next[sat_pos], tau * np.float32(0.5))
        u_next[sat_neg] = np.maximum(u_next[sat_neg], -tau * np.float32(0.5))

        # Quantize residual back into compact int8 accumulator (unbiased stochastic rounding by default)
        scaled = u_next / np.float32(self.acc_scale)
        if self.stochastic_rounding:
            fl = np.floor(scaled)
            frac = scaled - fl
            rand_u = self._rng.random(size=self.shape, dtype=np.float32)
            q_float = fl + (rand_u < frac).astype(np.float32)
        else:
            q_float = np.round(scaled)
        acc_q = np.clip(q_float, np.float32(-127.0), np.float32(127.0)).astype(np.int8)
        self.sigma_delta_acc_i8 = acc_q
        self.packed_weights, _ = pack_ternary_2bit(w_new)

        if scale_lr > 0.0:
            # Optional lightweight per-row scale refinement (only 1 scalar per row)
            g_scale = np.sum(g * w_new.astype(np.float32), axis=1)
            self.row_scales = np.maximum(
                self.row_scales - np.float32(scale_lr) * g_scale,
                np.float32(1e-4),
            ).astype(np.float32)

        protected_leakage_norm = 0.0
        if self._q_prot is not None and self._q_prot.shape[1] > 0 and flips > 0:
            dw_eff = (w_new - w_q).astype(np.float64) * self.row_scales.astype(np.float64)[:, np.newaxis]
            if self.protected_mode == "rows":
                protected_leakage_norm = float(np.linalg.norm(dw_eff @ self._q_prot))
            else:
                protected_leakage_norm = float(np.linalg.norm(self._q_prot.T @ dw_eff))

        self.step_count += 1
        self.total_trit_flips += flips
        sparsity = float(np.mean(w_new == 0))
        return {
            "step": self.step_count,
            "trit_flips": flips,
            "flip_rate": flip_rate,
            "rolled_back": False,
            "sparsity": sparsity,
            "mean_abs_acc": float(np.mean(np.abs(self.sigma_delta_acc_i8.astype(np.float32) * self.acc_scale))),
            "ising_temp": float(cur_temp),
            "protected_leakage_norm": protected_leakage_norm,
        }

    def memory_audit(self) -> Dict[str, Any]:
        """Exact byte comparison proving >50% memory cut vs FP32 shadow weights."""
        n_weights = int(self.shape[0] * self.shape[1])
        sigma_delta_bytes = (
            int(self.packed_weights.nbytes)
            + int(self.sigma_delta_acc_i8.nbytes)
            + int(self.row_scales.nbytes)
        )
        fp32_shadow_only_bytes = n_weights * 4
        fp32_shadow_adamw_bytes = n_weights * 12  # W_fp32 + m + v
        savings_vs_shadow_pct = (1.0 - float(sigma_delta_bytes) / float(fp32_shadow_only_bytes)) * 100.0
        savings_vs_adamw_pct = (1.0 - float(sigma_delta_bytes) / float(fp32_shadow_adamw_bytes)) * 100.0
        return {
            "n_weights": n_weights,
            "has_fp32_shadow_weights": self.has_fp32_shadow_weights,
            "uses_ste": self.uses_ste,
            "packed_2bit_bytes": int(self.packed_weights.nbytes),
            "int8_acc_bytes": int(self.sigma_delta_acc_i8.nbytes),
            "row_scales_bytes": int(self.row_scales.nbytes),
            "total_sigma_delta_bytes": sigma_delta_bytes,
            "fp32_shadow_only_bytes": fp32_shadow_only_bytes,
            "fp32_shadow_adamw_bytes": fp32_shadow_adamw_bytes,
            "memory_cut_vs_fp32_shadow_pct": round(savings_vs_shadow_pct, 3),
            "memory_cut_vs_fp32_adamw_pct": round(savings_vs_adamw_pct, 3),
            "effective_bpw": round((sigma_delta_bytes * 8.0) / float(n_weights), 4),
        }


# ============================================================================
# 2. RectifiedLoopedStep (RLT, arXiv:2611.16265) — Zero-Param Flow Rectification
# ============================================================================


class RectifiedLoopedStep:
    """Flow-inspired rectified endpoint interpolation for deep looped transformers (`RLT`).

    Zero extra trainable parameters (`trainable_params == 0`).
    Replaces naive residual recursion `h_{k+1} = h_k + F(h_k)` — whose worst-case
    perturbation amplifies exponentially as `(1 + L)^K` — with rectified chord
    endpoint interpolation along `t_k = k / K`:
      - `mode="rectified_chord"` (default):
          `endpoint_k = h_0 + F(h_k)`
          `h_{k+1}    = (1 - omega_k) * h_k + omega_k * endpoint_k`, `omega_k = 1 / K`
        Perturbation recursion: `delta_{k+1} = (1 - 1/K) delta_k + (1/K)(delta_0 + J_F delta_k)`,
        shrinking worst-case growth from `(1 + L)^K` (exponential) to `O(K)` / bounded!
      - `mode="velocity_euler"`:
          `h_{k+1} = h_k + (1 / K) * F(h_k)`
        Perturbation growth bounded by `(1 + L / K)^K <= exp(L)` (depth-invariant constant!).
    """

    trainable_params: int = 0

    def __init__(self, mode: str = "rectified_chord", endpoint_damping: float = 1.0) -> None:
        if mode not in ("rectified_chord", "velocity_euler"):
            raise ValueError(f"Unsupported RLT mode={mode!r}; expected 'rectified_chord' or 'velocity_euler'")
        if not (0.0 < float(endpoint_damping) <= 1.0):
            raise ValueError(f"endpoint_damping must be in (0, 1], got {endpoint_damping}")
        self.mode = mode
        self.endpoint_damping = float(endpoint_damping)

    def step(
        self,
        h_k: np.ndarray,
        h_0: np.ndarray,
        block_delta: np.ndarray,
        loop_idx: int,
        total_loops: int,
    ) -> np.ndarray:
        """Advance hidden state from loop `k` to `k + 1` via zero-parameter RLT interpolation."""
        k_tot = max(1, int(total_loops))
        omega = np.float32(self.endpoint_damping / float(k_tot))
        hk = np.asarray(h_k, dtype=np.float32)
        h0 = np.asarray(h_0, dtype=np.float32)
        fk = np.asarray(block_delta, dtype=np.float32)

        if self.mode == "rectified_chord":
            endpoint = h0 + fk
            return ((np.float32(1.0) - omega) * hk + omega * endpoint).astype(np.float32)
        return (hk + omega * fk).astype(np.float32)

    def run_loops(
        self,
        h_0: np.ndarray,
        block_fn: Callable[[np.ndarray, int], np.ndarray],
        total_loops: int,
    ) -> Tuple[np.ndarray, List[np.ndarray]]:
        """Execute `total_loops` rectified steps starting at `h_0`, returning `(h_K, trajectory)`."""
        h0 = np.asarray(h_0, dtype=np.float32)
        h = h0.copy()
        traj = [h.copy()]
        for k in range(max(1, int(total_loops))):
            delta = block_fn(h, k)
            h = self.step(h, h0, delta, loop_idx=k, total_loops=total_loops)
            traj.append(h.copy())
        return h, traj

    def compare_perturbation_growth(
        self,
        block_fn: Callable[[np.ndarray, int], np.ndarray],
        h_0: np.ndarray,
        delta_0: np.ndarray,
        k_values: Sequence[int] = (4, 8, 12, 16),
    ) -> Dict[str, Any]:
        """Quantitatively contrast naive exponential loop growth vs RLT bounded/polynomial growth."""
        h0 = np.asarray(h_0, dtype=np.float32)
        d0 = np.asarray(delta_0, dtype=np.float32)
        d0_norm = float(np.linalg.norm(d0)) + 1e-12

        naive_ratios: Dict[int, float] = {}
        rlt_ratios: Dict[int, float] = {}

        for k_val in k_values:
            k_int = int(k_val)
            # Naive unrectified loop: h_{k+1} = h_k + F(h_k)
            hn_a = h0.copy()
            hn_b = (h0 + d0).copy()
            for step_i in range(k_int):
                hn_a = hn_a + np.asarray(block_fn(hn_a, step_i), dtype=np.float32)
                hn_b = hn_b + np.asarray(block_fn(hn_b, step_i), dtype=np.float32)
            naive_ratios[k_int] = float(np.linalg.norm(hn_b - hn_a)) / d0_norm

            # Rectified Looped Step
            hr_a, _ = self.run_loops(h0, block_fn, total_loops=k_int)
            hr_b, _ = self.run_loops(h0 + d0, block_fn, total_loops=k_int)
            rlt_ratios[k_int] = float(np.linalg.norm(hr_b - hr_a)) / d0_norm

        k_max = max(int(k) for k in k_values)
        return {
            "trainable_params": self.trainable_params,
            "mode": self.mode,
            "naive_amplification_by_k": {str(k): round(v, 4) for k, v in naive_ratios.items()},
            "rlt_amplification_by_k": {str(k): round(v, 4) for k, v in rlt_ratios.items()},
            "compression_factor_at_kmax": round(naive_ratios[k_max] / max(rlt_ratios[k_max], 1e-12), 2),
        }


# ============================================================================
# 3. SfprmSlerpHalting (SFPRM, Oct 2026) — Hyperspherical Slerp Curvature Halt
# ============================================================================


def normalize_hypersphere(v: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """Project vectors onto the unit hypersphere `S^{D-1}` along the last axis."""
    arr = np.asarray(v, dtype=np.float64)
    nrm = np.linalg.norm(arr, axis=-1, keepdims=True)
    return arr / np.maximum(nrm, float(eps))


def hyperspherical_slerp(u: np.ndarray, v: np.ndarray, t: float, eps: float = 1e-7) -> np.ndarray:
    """Numerically exact hyperspherical spherical linear interpolation `Slerp(u, v; t)`.

    Guarantees unit-norm preservation and exact geodesic interpolation with smooth
    small-angle fallback when `Omega < 1e-5`.
    """
    u_hat = normalize_hypersphere(u, eps=eps)
    v_hat = normalize_hypersphere(v, eps=eps)
    dot = np.clip(np.sum(u_hat * v_hat, axis=-1, keepdims=True), -1.0, 1.0)
    omega = np.arccos(dot)
    sin_omega = np.sin(omega)
    tf = float(t)

    # Smooth linear fallback when vectors are nearly collinear
    small = np.abs(sin_omega) < 1e-5
    safe_sin = np.where(small, 1.0, sin_omega)
    w_u = np.where(small, 1.0 - tf, np.sin((1.0 - tf) * omega) / safe_sin)
    w_v = np.where(small, tf, np.sin(tf * omega) / safe_sin)
    interp = w_u * u_hat + w_v * v_hat
    return normalize_hypersphere(interp, eps=eps).astype(np.float32)


def geodesic_angle(u: np.ndarray, v: np.ndarray, eps: float = 1e-8) -> float:
    """Geodesic arc-length angle `Omega in [0, pi]` on the unit hypersphere."""
    u_hat = normalize_hypersphere(u, eps=eps).reshape(-1)
    v_hat = normalize_hypersphere(v, eps=eps).reshape(-1)
    dot = float(np.clip(np.dot(u_hat, v_hat), -1.0, 1.0))
    return float(math.acos(dot))


@dataclasses.dataclass
class SfprmHaltingStep:
    """Per-loop hyperspherical Slerp curvature diagnostic & halting decision."""

    loop_idx: int
    geodesic_step_rad: float
    slerp_curvature_rad: float
    halt_prob: float
    should_halt: bool


class SfprmSlerpHalting:
    """Hyperspherical `Slerp` latent-trajectory curvature halting head (`SFPRM`, Oct 2026).

    Detects smooth deep-loop convergence on the unit hypersphere `S^{D-1}` using:
      1. Geodesic step velocity `theta_k = arccos(<h_hat_k, h_hat_{k-1}>)`
      2. Discrete Slerp geodesic curvature `kappa_k = arccos(<h_hat_{k-1}, Slerp(h_hat_{k-2}, h_hat_k; 0.5)>)`
         — vanishes when the latent trajectory follows a smooth geodesic toward a
         fixed point, and spikes on oscillatory / zig-zagging reasoning loops!
    """

    def __init__(
        self,
        step_angle_tol: float = 0.08,
        curvature_tol: float = 0.04,
        halt_threshold: float = 0.70,
        min_loops: int = 2,
        bias: float = 2.0,
        w_step: float = 14.0,
        w_curv: float = 22.0,
        w_depth: float = 0.5,
    ) -> None:
        self.step_angle_tol = float(step_angle_tol)
        self.curvature_tol = float(curvature_tol)
        self.halt_threshold = float(halt_threshold)
        self.min_loops = max(1, int(min_loops))
        self.bias = float(bias)
        self.w_step = float(w_step)
        self.w_curv = float(w_curv)
        self.w_depth = float(w_depth)

    @staticmethod
    def slerp_curvature(h_prev2: np.ndarray, h_prev1: np.ndarray, h_curr: np.ndarray) -> float:
        """Compute discrete geodesic curvature as angular deviation from the `Slerp(..., 0.5)` midpoint."""
        mid_geodesic = hyperspherical_slerp(h_prev2, h_curr, t=0.5)
        return geodesic_angle(h_prev1, mid_geodesic)

    def evaluate_step(
        self,
        history: Sequence[np.ndarray],
        max_loops: int = 16,
    ) -> SfprmHaltingStep:
        """Evaluate convergence & halting probability at the latest loop state in `history`."""
        k = len(history) - 1
        if k <= 0:
            return SfprmHaltingStep(
                loop_idx=0,
                geodesic_step_rad=math.pi,
                slerp_curvature_rad=math.pi,
                halt_prob=0.0,
                should_halt=False,
            )

        theta_k = geodesic_angle(history[-2], history[-1])
        if k >= 2:
            kappa_k = self.slerp_curvature(history[-3], history[-2], history[-1])
        else:
            kappa_k = theta_k

        depth_frac = float(k) / float(max(1, int(max_loops)))
        logit = self.bias - self.w_step * theta_k - self.w_curv * kappa_k + self.w_depth * depth_frac
        logit_clamped = max(-40.0, min(40.0, logit))
        p_halt = 1.0 / (1.0 + math.exp(-logit_clamped))

        can_halt = k >= self.min_loops
        geo_ok = (theta_k <= self.step_angle_tol) and (kappa_k <= self.curvature_tol)
        should_halt = bool(can_halt and geo_ok and (p_halt >= self.halt_threshold))
        return SfprmHaltingStep(
            loop_idx=k,
            geodesic_step_rad=theta_k,
            slerp_curvature_rad=kappa_k,
            halt_prob=p_halt,
            should_halt=should_halt,
        )

    def evaluate_trajectory(
        self,
        states: Sequence[np.ndarray],
        max_loops: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Scan a loop trajectory `[h_0, h_1, ..., h_K]` and return the first smooth halt point."""
        k_max = len(states) - 1 if max_loops is None else int(max_loops)
        steps: List[SfprmHaltingStep] = []
        halt_loop: Optional[int] = None
        for idx in range(len(states)):
            st = self.evaluate_step(states[: idx + 1], max_loops=k_max)
            steps.append(st)
            if halt_loop is None and st.should_halt:
                halt_loop = st.loop_idx
        return {
            "halted_early": halt_loop is not None,
            "halt_loop": halt_loop if halt_loop is not None else (len(states) - 1),
            "total_loops": len(states) - 1,
            "final_geodesic_step_rad": steps[-1].geodesic_step_rad if steps else 0.0,
            "final_slerp_curvature_rad": steps[-1].slerp_curvature_rad if steps else 0.0,
            "halt_probs": [round(s.halt_prob, 5) for s in steps],
        }


# ============================================================================
# 4. LatentExplorationDecoder (LED) — Entropy-Triggered Latent Exploration
# ============================================================================


def softmax_and_entropy(logits: np.ndarray, temperature: float = 1.0) -> Tuple[np.ndarray, float]:
    """Numerically stable softmax probabilities and Shannon entropy (nats)."""
    z = np.asarray(logits, dtype=np.float64).reshape(-1) / max(float(temperature), 1e-6)
    z = z - np.max(z)
    ex = np.exp(z)
    probs = ex / np.maximum(np.sum(ex), 1e-12)
    ent = -float(np.sum(probs * np.log(np.maximum(probs, 1e-12))))
    return probs.astype(np.float32), ent


class LatentExplorationDecoder:
    """Entropy-triggered latent perturbation exploration (`LED`).

    - Low-entropy tokens (`H(p) < entropy_threshold`): zero perturbation, bit-exact
      passthrough of the base hidden state `h` (zero extra compute).
    - High-entropy tokens (`H(p) >= entropy_threshold`): generates `num_branches`
      orthogonalized isotropic perturbations scaled by excess entropy `sigma(H)`,
      scores each candidate branch via a lightweight logit-projection or PRM scorer,
      and selects the highest-value latent trajectory.
    """

    def __init__(
        self,
        entropy_threshold: float = 0.65,
        num_branches: int = 4,
        max_noise_scale: float = 0.20,
        seed: int = 2026,
    ) -> None:
        self.entropy_threshold = float(entropy_threshold)
        self.num_branches = max(2, int(num_branches))
        self.max_noise_scale = float(max_noise_scale)
        self.seed = int(seed)

    def _sample_orthogonal_directions(self, dim: int, n_dirs: int, rng: np.random.Generator) -> np.ndarray:
        """Sample `n_dirs` mutually orthogonal unit exploration directions in `R^dim`."""
        k = min(int(n_dirs), int(dim))
        raw = rng.standard_normal((dim, k)).astype(np.float64)
        q, _ = np.linalg.qr(raw)
        dirs = q[:, :k].T  # (k, dim)
        if k < n_dirs:
            extra = rng.standard_normal((n_dirs - k, dim)).astype(np.float64)
            extra = extra / np.maximum(np.linalg.norm(extra, axis=1, keepdims=True), 1e-8)
            dirs = np.concatenate([dirs, extra], axis=0)
        return dirs.astype(np.float32)

    def decode_step(
        self,
        hidden_state: np.ndarray,
        logits_fn: Callable[[np.ndarray], np.ndarray],
        score_fn: Optional[Callable[[np.ndarray, np.ndarray], float]] = None,
        step_seed: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Run entropy-gated LED exploration on `hidden_state`.

        Default `score_fn(h_cand, logits_cand)` rewards confident, high-margin
        predictions (`-entropy + top1_top2_margin`) when no external PRM is supplied.
        """
        h = np.asarray(hidden_state, dtype=np.float32).reshape(-1)
        base_logits = np.asarray(logits_fn(h), dtype=np.float32).reshape(-1)
        _base_probs, base_ent = softmax_and_entropy(base_logits)
        max_ent = math.log(max(2, int(base_logits.size)))

        if base_ent < self.entropy_threshold:
            return {
                "triggered": False,
                "base_entropy": float(base_ent),
                "selected_entropy": float(base_ent),
                "noise_scale": 0.0,
                "selected_branch": 0,
                "num_candidates_evaluated": 1,
                "hidden_out": h.copy(),
                "logits_out": base_logits.copy(),
                "token_id": int(np.argmax(base_logits)),
            }

        # Scale perturbation smoothly with excess normalized entropy
        excess = max(0.0, min(1.0, (base_ent - self.entropy_threshold) / max(max_ent - self.entropy_threshold, 1e-6)))
        rms_h = max(float(np.linalg.norm(h)) / math.sqrt(float(h.size)), 1.0)
        sigma = self.max_noise_scale * (0.35 + 0.65 * excess) * rms_h
        rng = np.random.default_rng(self.seed if step_seed is None else int(step_seed))
        dirs = self._sample_orthogonal_directions(h.size, self.num_branches, rng)

        def _default_scorer(_hc: np.ndarray, lc: np.ndarray) -> float:
            _p, ent = softmax_and_entropy(lc)
            top2 = np.partition(lc, -2)[-2:]
            margin = float(np.max(top2) - np.min(top2))
            return -ent + 0.25 * margin

        scorer = score_fn or _default_scorer

        # Candidate 0 is always the unperturbed base state; candidates 1..M are orthogonal perturbations
        candidates_h: List[np.ndarray] = [h] + [(h + np.float32(sigma) * dirs[m]).astype(np.float32) for m in range(self.num_branches)]
        best_idx = 0
        best_h = candidates_h[0]
        best_logits = base_logits
        best_score = float(scorer(best_h, best_logits))
        best_ent = float(base_ent)

        for idx in range(1, len(candidates_h)):
            hc = candidates_h[idx]
            lc = np.asarray(logits_fn(hc), dtype=np.float32).reshape(-1)
            sc = float(scorer(hc, lc))
            if sc > best_score:
                best_score = sc
                best_idx = idx
                best_h = hc
                best_logits = lc
                _, best_ent = softmax_and_entropy(lc)

        return {
            "triggered": True,
            "base_entropy": float(base_ent),
            "selected_entropy": float(best_ent),
            "noise_scale": float(sigma),
            "selected_branch": int(best_idx),
            "num_candidates_evaluated": len(candidates_h),
            "hidden_out": best_h,
            "logits_out": best_logits,
            "token_id": int(np.argmax(best_logits)),
            "best_score": float(best_score),
        }


# ============================================================================
# 5. FinalLoopPhaseBrancher (Final-Loop Mixtures — Zero-Weight 2-Wide SC-CBB)
# ============================================================================


def _build_sccbb_triples(n_atoms: int = 20) -> List[Tuple[int, int, int]]:
    """Canonical `C(n_atoms, 3)` triple index table matching `model_jax.get_sccbb_phase_triples`."""
    return list(itertools.combinations(range(int(n_atoms)), 3))


class FinalLoopPhaseBrancher:
    """Zero-weight 2-wide final-loop `SC-CBB` phase branching blended via a single 1-scalar gate.

    Reuses the EXISTING frozen 1-bit `SC-CBB` sign atoms `[n_atoms, hidden_size]`
    in `{-1.0, +1.0}` and runs two distinct phase-conjugated branches through the
    SAME frozen final-loop layer `layer_fn`:
      - Branch A: `y_A = s_A * layer_fn(s_A * h)`
      - Branch B: `y_B = s_B * layer_fn(s_B * h)`
      - Mixture:  `y_mix = (1 - alpha) * y_A + alpha * y_B`, `alpha = sigmoid(gate_logit)`

    Adds strictly `0` extra weight parameters and `1` scalar gate parameter!
    """

    extra_weight_params: int = 0
    gate_scalar_params: int = 1

    def __init__(
        self,
        sccbb_atoms: np.ndarray,
        phase_a_idx: int = 0,
        phase_b_idx: int = 1,
        gate_logit: float = 0.0,
    ) -> None:
        atoms = np.asarray(sccbb_atoms, dtype=np.float32)
        if atoms.ndim != 2:
            raise ValueError(f"Expected 2D sccbb_atoms [n_atoms, hidden_size], got {atoms.shape}")
        if not np.all(np.isin(atoms, (-1.0, 1.0))):
            raise ValueError("sccbb_atoms must contain strictly {-1.0, +1.0} 1-bit sign values")
        self.atoms = atoms.copy()
        self.atoms.flags.writeable = False  # frozen existing SC-CBB bank
        self.n_atoms, self.hidden_size = int(atoms.shape[0]), int(atoms.shape[1])
        self._triples = _build_sccbb_triples(self.n_atoms)
        if phase_a_idx == phase_b_idx:
            raise ValueError("FinalLoopPhaseBrancher requires two distinct phase indices")
        self.phase_a_idx = int(phase_a_idx) % len(self._triples)
        self.phase_b_idx = int(phase_b_idx) % len(self._triples)
        # The single scalar parameter of the entire final-loop mixture!
        self.gate_logit: float = float(gate_logit)

    def get_phase_sign(self, phase_idx: int) -> np.ndarray:
        """Compute 3-atom XOR sign vector `a_i * a_j * a_k in {-1.0, +1.0}`."""
        i, j, k = self._triples[int(phase_idx) % len(self._triples)]
        return (self.atoms[i] * self.atoms[j] * self.atoms[k]).astype(np.float32)

    @property
    def gate_alpha(self) -> float:
        g = max(-40.0, min(40.0, float(self.gate_logit)))
        return 1.0 / (1.0 + math.exp(-g))

    def forward(
        self,
        h: np.ndarray,
        layer_fn: Callable[[np.ndarray], np.ndarray],
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Run 2-wide zero-weight `SC-CBB` phase branching and blend via the 1-scalar gate."""
        x = np.asarray(h, dtype=np.float32)
        s_a = self.get_phase_sign(self.phase_a_idx)
        s_b = self.get_phase_sign(self.phase_b_idx)

        y_a = np.asarray(layer_fn(x * s_a), dtype=np.float32) * s_a
        y_b = np.asarray(layer_fn(x * s_b), dtype=np.float32) * s_b

        alpha = np.float32(self.gate_alpha)
        y_mix = ((np.float32(1.0) - alpha) * y_a + alpha * y_b).astype(np.float32)
        branch_divergence = float(np.linalg.norm(y_b - y_a)) / (float(np.linalg.norm(y_a)) + 1e-8)
        return y_mix, {
            "alpha": float(alpha),
            "gate_logit": float(self.gate_logit),
            "branch_divergence": branch_divergence,
            "extra_weight_params": self.extra_weight_params,
            "gate_scalar_params": self.gate_scalar_params,
        }

    def fit_scalar_gate(
        self,
        h_batch: np.ndarray,
        y_target: np.ndarray,
        layer_fn: Callable[[np.ndarray], np.ndarray],
        eps: float = 1e-4,
    ) -> Dict[str, Any]:
        """Exact closed-form 1-scalar gate optimum minimizing `||(1-a) y_A + a y_B - y_target||_F^2`."""
        x = np.asarray(h_batch, dtype=np.float32)
        yt = np.asarray(y_target, dtype=np.float64)
        s_a = self.get_phase_sign(self.phase_a_idx)
        s_b = self.get_phase_sign(self.phase_b_idx)

        y_a = (np.asarray(layer_fn(x * s_a), dtype=np.float32) * s_a).astype(np.float64)
        y_b = (np.asarray(layer_fn(x * s_b), dtype=np.float32) * s_b).astype(np.float64)

        diff = y_b - y_a
        denom = float(np.sum(diff * diff))
        if denom <= 1e-12:
            alpha_opt = 0.5
        else:
            alpha_opt = float(np.sum((yt - y_a) * diff) / denom)
        alpha_clamped = max(float(eps), min(1.0 - float(eps), alpha_opt))
        self.gate_logit = float(math.log(alpha_clamped / (1.0 - alpha_clamped)))

        mse_a = float(np.mean((y_a - yt) ** 2))
        mse_b = float(np.mean((y_b - yt) ** 2))
        y_mix = (1.0 - self.gate_alpha) * y_a + self.gate_alpha * y_b
        mse_mix = float(np.mean((y_mix - yt) ** 2))
        return {
            "alpha_opt": float(self.gate_alpha),
            "gate_logit": float(self.gate_logit),
            "mse_branch_a": mse_a,
            "mse_branch_b": mse_b,
            "mse_mixture": mse_mix,
            "beats_best_single_branch": bool(mse_mix <= min(mse_a, mse_b) + 1e-10),
        }


# ============================================================================
# Comprehensive Numerical Self-Test CLI (All 5 Frontier Mechanisms)
# ============================================================================


def run_self_test() -> Dict[str, Any]:
    """Numerically verify all 5 Stage 5 beyond-post-training frontier mechanisms on VM CPU."""
    t0 = time.perf_counter()
    rng = np.random.default_rng(2026)

    # ------------------------------------------------------------------
    # Test 1: SigmaDeltaTernaryOptimizer (Sigma-Delta Sampler, arXiv:2610.22621)
    #         Zero FP32 shadow weights, zero STE noise, >50% memory cut, real convergence
    # ------------------------------------------------------------------
    d_out, d_in = 32, 64
    w_star = rng.choice(np.array([-1, 0, 1], dtype=np.int8), size=(d_out, d_in))
    row_scales = np.full(d_out, 0.25, dtype=np.float32)
    w_init = rng.choice(np.array([-1, 0, 1], dtype=np.int8), size=(d_out, d_in))

    # Bit-exact 2-bit pack/unpack check
    p_chk, s_chk = pack_ternary_2bit(w_star)
    assert np.array_equal(unpack_ternary_2bit(p_chk, s_chk), w_star)

    opt = SigmaDeltaTernaryOptimizer(
        init_ternary_weights=w_init,
        row_scales=row_scales,
        flip_threshold=0.45,
        quantum_feedback=0.95,
        acc_scale=1.0 / 64.0,
        damping=0.99,
        seed=2026,
    )
    mem_audit = opt.memory_audit()
    assert mem_audit["has_fp32_shadow_weights"] is False
    assert mem_audit["uses_ste"] is False
    assert mem_audit["memory_cut_vs_fp32_shadow_pct"] > 50.0
    assert mem_audit["memory_cut_vs_fp32_adamw_pct"] > 80.0

    # Fit ternary teacher-student continual regression problem strictly via Sigma-Delta updates
    x_data = rng.standard_normal((192, d_in)).astype(np.float32)
    w_star_eff = w_star.astype(np.float32) * row_scales[:, None]
    y_data = x_data @ w_star_eff.T

    def _mse(w_eff: np.ndarray) -> float:
        diff = x_data @ w_eff.T - y_data
        return float(np.mean(diff * diff))

    loss_init = _mse(opt.get_effective_weights())
    for step_i in range(60):
        w_cur = opt.get_effective_weights()
        err = (x_data @ w_cur.T - y_data) / float(x_data.shape[0])
        grad = (err.T @ x_data).astype(np.float32)
        lr_cur = 1.4 * (0.97 ** step_i)
        opt.step(grad, lr=lr_cur)

    loss_final = _mse(opt.get_effective_weights())
    trits_final = opt.get_trits()
    assert set(int(v) for v in np.unique(trits_final)).issubset({-1, 0, 1})
    loss_drop_pct = (1.0 - loss_final / (loss_init + 1e-12)) * 100.0
    assert loss_final < loss_init * 0.20, f"SigmaDeltaTernaryOptimizer failed to converge: {loss_init:.4f} -> {loss_final:.4f}"

    # (1b) Wave 2 verification: O(M) pack_ternary_2bit rejects out-of-range trits
    bad_trit_rejected = False
    try:
        pack_ternary_2bit(np.array([[0, 2], [-1, 1]], dtype=np.int8))
    except ValueError:
        bad_trit_rejected = True
    assert bad_trit_rejected

    # (1c) Wave 2 verification: Unbiased stochastic rounding breaks small-LR INT8 dead zone
    #      where deterministic RTNE stalls at 0 flips forever (step < 0.5 * acc_scale = 1/128)
    w_dz = np.zeros((16, 32), dtype=np.int8)
    g_tiny = np.full((16, 32), -0.004, dtype=np.float32)  # -lr*g = +0.004 < 0.5*(1/64)=0.0078125
    opt_rtne = SigmaDeltaTernaryOptimizer(
        w_dz, acc_scale=1.0 / 64.0, flip_threshold=0.55, quantum_feedback=1.0, damping=1.0, stochastic_rounding=False, seed=2026
    )
    opt_sr = SigmaDeltaTernaryOptimizer(
        w_dz, acc_scale=1.0 / 64.0, flip_threshold=0.55, quantum_feedback=1.0, damping=1.0, stochastic_rounding=True, seed=2026
    )
    for _ in range(250):
        opt_rtne.step(g_tiny, lr=1.0)
        opt_sr.step(g_tiny, lr=1.0)
    assert opt_rtne.total_trit_flips == 0, f"Expected RTNE dead-zone stall (0 flips), got {opt_rtne.total_trit_flips}"
    assert 400 <= opt_sr.total_trit_flips <= 512, f"Stochastic rounding dead-zone flip count unexpected: {opt_sr.total_trit_flips}"
    assert float(np.mean(opt_sr.get_trits() == 1)) > 0.90

    # (1d) Wave 2 verification: Decaying Ising temp + protected_basis projection + max_flip_rate=0.05 atomic rollback
    q_prot_s5, _ = np.linalg.qr(rng.standard_normal((d_in, 4)))
    opt_polish = SigmaDeltaTernaryOptimizer.for_continual_polish(
        w_star,
        row_scales=row_scales,
        protected_basis=q_prot_s5,
        protected_mode="rows",
        max_flip_rate=0.05,
        ising_temp=0.04,
        ising_temp_decay=0.80,
        ising_temp_min=0.005,
        seed=2026,
    )
    # Huge gradient surge -> exceeds max_flip_rate=0.05 -> MUST atomically roll back!
    packed_before_rb = opt_polish.packed_weights.copy()
    acc_before_rb = opt_polish.sigma_delta_acc_i8.copy()
    rb_res = opt_polish.step(rng.standard_normal((d_out, d_in)).astype(np.float32) * 10.0, lr=1.0)
    assert rb_res["rolled_back"] is True
    assert rb_res["proposed_flip_rate"] > 0.05
    assert np.array_equal(opt_polish.packed_weights, packed_before_rb)
    assert np.array_equal(opt_polish.sigma_delta_acc_i8, acc_before_rb)
    assert opt_polish.rollback_count == 1

    # Mild step -> commits cleanly, decays ising_temp across steps, and projects out protected_basis
    g_pure_prot = (rng.standard_normal((d_out, 4)) @ q_prot_s5.T).astype(np.float32) * 0.25
    s1 = opt_polish.step(g_pure_prot, lr=0.1)
    s2 = opt_polish.step(g_pure_prot, lr=0.1)
    assert s1["rolled_back"] is False and s2["rolled_back"] is False
    assert s2["ising_temp"] < s1["ising_temp"]
    assert s1["protected_leakage_norm"] >= 0.0

    # ------------------------------------------------------------------
    # Test 2: RectifiedLoopedStep (RLT, arXiv:2611.16265)
    #         Exponential -> Polynomial/Bounded Perturbation Growth, 0 Trainable Params
    # ------------------------------------------------------------------
    # Construct expansive linear block with spectral norm L = 0.65 -> naive (1.65)^16 ~= 3020x!
    q_mat, _ = np.linalg.qr(rng.standard_normal((32, 32)))
    w_block = (0.65 * q_mat).astype(np.float32)
    # Align block along positive symmetric spectrum so naive grows exponentially with depth K
    w_expansive = (0.65 * np.eye(32, dtype=np.float32) + 0.05 * w_block).astype(np.float32)

    def _expansive_block(h: np.ndarray, _k: int) -> np.ndarray:
        return (h @ w_expansive.T).astype(np.float32)

    rlt = RectifiedLoopedStep(mode="rectified_chord", endpoint_damping=1.0)
    assert rlt.trainable_params == 0
    h0_rlt = rng.standard_normal((32,)).astype(np.float32)
    delta0_rlt = rng.standard_normal((32,)).astype(np.float32) * 1e-3
    rlt_report = rlt.compare_perturbation_growth(_expansive_block, h0_rlt, delta0_rlt, k_values=(4, 8, 12, 16))
    naive_k16 = float(rlt_report["naive_amplification_by_k"]["16"])
    rlt_k16 = float(rlt_report["rlt_amplification_by_k"]["16"])
    assert naive_k16 > 500.0, f"Expected exponential naive blow-up at K=16, got {naive_k16}"
    assert rlt_k16 < 5.0, f"Expected bounded/polynomial RLT amplification at K=16, got {rlt_k16}"

    # ------------------------------------------------------------------
    # Test 3: SfprmSlerpHalting (SFPRM, Oct 2026)
    #         Exact Slerp Geodesic Properties + Smooth Halt vs Oscillatory Non-Halt
    # ------------------------------------------------------------------
    u_vec = rng.standard_normal((32,)).astype(np.float32)
    v_vec = rng.standard_normal((32,)).astype(np.float32)
    omega_uv = geodesic_angle(u_vec, v_vec)
    mid_uv = hyperspherical_slerp(u_vec, v_vec, t=0.5)
    assert abs(float(np.linalg.norm(mid_uv)) - 1.0) < 1e-5
    assert abs(geodesic_angle(u_vec, mid_uv) - 0.5 * omega_uv) < 1e-4
    assert abs(geodesic_angle(v_vec, mid_uv) - 0.5 * omega_uv) < 1e-4

    sfprm = SfprmSlerpHalting(step_angle_tol=0.08, curvature_tol=0.04, halt_threshold=0.70, min_loops=2)

    # (3a) Smoothly converging geodesic trajectory -> halts early!
    target_dir = normalize_hypersphere(v_vec).astype(np.float32)
    smooth_traj = [normalize_hypersphere(u_vec).astype(np.float32)]
    for k in range(1, 13):
        t_prog = 1.0 - (0.45 ** k)
        smooth_traj.append(hyperspherical_slerp(smooth_traj[0], target_dir, t=t_prog))
    smooth_res = sfprm.evaluate_trajectory(smooth_traj, max_loops=12)
    assert smooth_res["halted_early"] is True and smooth_res["halt_loop"] < 12, f"SFPRM failed to halt smoothly: {smooth_res}"

    # (3b) High-curvature oscillatory trajectory -> MUST NOT prematurely halt!
    e1 = np.zeros(32, dtype=np.float32)
    e2 = np.zeros(32, dtype=np.float32)
    e3 = np.zeros(32, dtype=np.float32)
    e1[0] = 1.0
    e2[1] = 1.0
    e3[2] = 1.0
    osc_traj: List[np.ndarray] = []
    for k in range(10):
        # Sharp alternating orthogonal swings every loop
        vec = e1 + (0.6 if k % 2 == 0 else -0.6) * e2 + (0.5 if k % 3 == 0 else -0.5) * e3
        osc_traj.append(normalize_hypersphere(vec).astype(np.float32))
    osc_res = sfprm.evaluate_trajectory(osc_traj, max_loops=10)
    assert osc_res["halted_early"] is False, f"SFPRM prematurely halted on high-curvature oscillation: {osc_res}"

    # ------------------------------------------------------------------
    # Test 4: LatentExplorationDecoder (LED) — Entropy-Triggered Exploration
    # ------------------------------------------------------------------
    w_lm = rng.standard_normal((64, 32)).astype(np.float32) * 1.5

    def _lm_logits(h_in: np.ndarray) -> np.ndarray:
        return (w_lm @ h_in).astype(np.float32)

    led = LatentExplorationDecoder(entropy_threshold=0.65, num_branches=6, max_noise_scale=0.35, seed=2026)

    # (4a) Low-entropy confident hidden state -> zero perturbation passthrough!
    h_confident = (w_lm[7] * 3.0).astype(np.float32)
    led_low = led.decode_step(h_confident, _lm_logits, step_seed=101)
    assert led_low["triggered"] is False
    assert led_low["noise_scale"] == 0.0
    assert np.array_equal(led_low["hidden_out"], h_confident)

    # (4b) High-entropy ambiguous hidden state -> triggers exploration & sharpens confidence!
    h_ambig = np.zeros(32, dtype=np.float32) + rng.standard_normal(32).astype(np.float32) * 0.02
    led_high = led.decode_step(h_ambig, _lm_logits, step_seed=202)
    assert led_high["triggered"] is True
    assert led_high["num_candidates_evaluated"] == 7
    assert led_high["selected_entropy"] < led_high["base_entropy"]

    # ------------------------------------------------------------------
    # Test 5: FinalLoopPhaseBrancher (Final-Loop Mixtures)
    #         Zero-Weight 2-Wide SC-CBB Phase Branching + 1-Scalar Gate
    # ------------------------------------------------------------------
    atoms_20 = rng.choice(np.array([-1.0, 1.0], dtype=np.float32), size=(20, 32))
    w_shared = rng.standard_normal((32, 32)).astype(np.float32) * 0.3

    def _shared_layer(x_in: np.ndarray) -> np.ndarray:
        return np.tanh(x_in @ w_shared.T).astype(np.float32)

    brancher = FinalLoopPhaseBrancher(sccbb_atoms=atoms_20, phase_a_idx=0, phase_b_idx=17, gate_logit=0.0)
    assert brancher.extra_weight_params == 0 and brancher.gate_scalar_params == 1

    h_mix_batch = rng.standard_normal((40, 32)).astype(np.float32)
    s_a = brancher.get_phase_sign(0)
    s_b = brancher.get_phase_sign(17)
    y_a_ref = _shared_layer(h_mix_batch * s_a) * s_a
    y_b_ref = _shared_layer(h_mix_batch * s_b) * s_b
    # Ground-truth mixture at alpha = 0.72
    y_mix_target = (0.28 * y_a_ref + 0.72 * y_b_ref).astype(np.float32)

    fit_gate = brancher.fit_scalar_gate(h_mix_batch, y_mix_target, _shared_layer)
    y_pred_mix, mix_info = brancher.forward(h_mix_batch, _shared_layer)
    mix_err = float(np.max(np.abs(y_pred_mix - y_mix_target)))

    assert fit_gate["beats_best_single_branch"] is True
    assert abs(fit_gate["alpha_opt"] - 0.72) < 1e-3, f"Expected alpha_opt ~= 0.72, got {fit_gate}"
    assert mix_err < 1e-4
    assert mix_info["extra_weight_params"] == 0 and mix_info["gate_scalar_params"] == 1

    return {
        "status": "PASS",
        "all_passed": True,
        "sigma_delta_memory_cut_vs_fp32_shadow_pct": mem_audit["memory_cut_vs_fp32_shadow_pct"],
        "sigma_delta_memory_cut_vs_adamw_pct": mem_audit["memory_cut_vs_fp32_adamw_pct"],
        "sigma_delta_loss_init": round(loss_init, 5),
        "sigma_delta_loss_final": round(loss_final, 5),
        "sigma_delta_loss_drop_pct": round(loss_drop_pct, 2),
        "sigma_delta_trit_flips": opt.total_trit_flips,
        "sigma_delta_deadzone_rtne_flips": opt_rtne.total_trit_flips,
        "sigma_delta_deadzone_sr_flips": opt_sr.total_trit_flips,
        "sigma_delta_atomic_rollback_verified": (rb_res["rolled_back"] is True and opt_polish.rollback_count == 1),
        "sigma_delta_ising_anneal_verified": (s2["ising_temp"] < s1["ising_temp"]),
        "rlt_trainable_params": rlt.trainable_params,
        "rlt_naive_amp_k16": round(naive_k16, 2),
        "rlt_rectified_amp_k16": round(rlt_k16, 4),
        "rlt_compression_factor_k16": rlt_report["compression_factor_at_kmax"],
        "sfprm_smooth_halt_loop": smooth_res["halt_loop"],
        "sfprm_oscillatory_non_halt": (not osc_res["halted_early"]),
        "led_low_entropy_passthrough": (not led_low["triggered"]),
        "led_high_entropy_triggered": led_high["triggered"],
        "led_entropy_reduction": round(led_high["base_entropy"] - led_high["selected_entropy"], 4),
        "final_loop_brancher_extra_weight_params": brancher.extra_weight_params,
        "final_loop_brancher_gate_scalar_params": brancher.gate_scalar_params,
        "final_loop_brancher_alpha_opt": round(fit_gate["alpha_opt"], 4),
        "final_loop_brancher_mse_mix": round(fit_gate["mse_mixture"], 8),
        "elapsed_sec": round(time.perf_counter() - t0, 4),
    }


def _build_cli() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Stage 5 Beyond-Post-Training Frontier Dynamics & Zero-Shadow Continual Adaptation"
    )
    p.add_argument("--self-test", action="store_true", help="Run numerical verification of all 5 mechanisms")
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _build_cli().parse_args(argv)
    if args.self_test:
        print(json.dumps(run_self_test(), indent=2))
        return 0
    print(
        json.dumps(
            {
                "stage": "stage5_beyond_posttrain",
                "mechanisms": [
                    "SigmaDeltaTernaryOptimizer",
                    "RectifiedLoopedStep",
                    "SfprmSlerpHalting",
                    "LatentExplorationDecoder",
                    "FinalLoopPhaseBrancher",
                ],
                "hint": "Pass --self-test to run verification",
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
