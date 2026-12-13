#!/usr/bin/env python3
"""Stage 4 Zero-Gradient Surgical Supercharger & Continual Learning Pipeline.

Maintainer: l4rp7

Pure NumPy + stdlib implementation (runs natively on VM CPU and integrates with
JAX/TPU checkpoints on Colab) combining seven complementary post-training /
continual-learning engines for PFR-T-Apex-3B:
  1. **MIT CSAIL WSP (arXiv:2611.09382) + Paired-Seed Teacher-Forced Diagnostics**:
       <=50-pass paired-seed contrastive single-column & attention head-scaling
       diagnostic repair targeting reasoning loops and halting misfires,
       Protected-Token-Orthogonal Projection (`project_orthogonal_to_protected_tokens`),
       bit-identical sandbox replay, trigger-regression audit, held-out
       `delta_hat > 2 * SE_hat` abstention, and Previously-Correct Retention
       (`PCR >= 0.98`) strict commit gate.
  2. **LoopedWSP 16-Slot L1 Register File Partition**:
       Partitions L1 registers into 8 persistent + 8 cleanup-biased scratchpad
       slots enforcing read-update-cleanup hygiene (`l1_cleanup_ratio <= 0.05`).
  3. **ALTER Soft-Null-Space Ridge Projection + LOKI Memory-Free SVD Fallback +
     Task-Bank Self-Replay Mixer (10-15%)**:
       Exact closed-form soft-null-space ridge projection
         `A'(s) = A C_n (C_n + s C_g + mu I)^{-1}`
       when guard covariance `C_g` is available, exact memory-free SVD trailing
       singular-subspace projection (`loki_svd_project_matrix`) when `C_g` is
       unavailable, paired with a 10-15% `TaskBankReplayMixer`, while explicitly
       excluding `TaH2`, `LP-DST`, `SC-CBB`, and `Clocked ODE` gates.
  4. **SkillVec (arXiv:2612.02295, Nov 30, 2026)**:
       Composable domain skill vector extraction (math, code, retrieval,
       planning), orthogonalization against protected subspaces & sibling skills,
       and subset composition under preregistered inference-config controls.
  5. **TF-IDF Plain-SGD Sparse Memory Finetuning (arXiv:2510.15103)**:
       Reads `bg_df.bin` IDF counts and updates only top-`t` Atlas/CRLEM slots
       via strictly plain SGD (zero AdamW momentum / zero optimizer state).
  6. **MIT SEAL-lite + Per-Shard Cached Microfitting (arXiv:2506.10943,
     arXiv:2611.20258) + UUE-L Antipodal Fact Retraction (arXiv:2611.17864)**:
       Routes factual self-edits to TF-IDF sparse CRLEM/Atlas, procedural
       self-edits to ALTER-projected per-shard rank-8 micro-adapters
       (`shard_XXXX.mfit.bin`), and fact retractions to UUE-L antipodal
       cancellation without mutating read-only `.tfat-v2` mmap shards.
  7. **Phase-Mask SEAL (arXiv:2506.10943 + SC-CBB)**:
       Freezes base ternary weights `W` at 100% bit-exact immutability and lets
       SEAL self-edits write ONLY KB-sized 1-bit `SC-CBB` Phase Sign-Masks +
       `CRLEM-v2` episodic slots for 0%-forgetting continual self-improvement.
"""

from __future__ import annotations

import argparse
import collections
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
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

# Sibling atlas_v2 import with graceful standalone fallback
try:
    from .atlas_v2 import (  # type: ignore
        BG_DF_MAGIC,
        CrlemArbitrationMode,
        CrlemV2Overlay,
        KEY_BYTES,
        read_bg_df_binary,
    )
except Exception:
    try:
        from atlas_v2 import (  # type: ignore
            BG_DF_MAGIC,
            CrlemArbitrationMode,
            CrlemV2Overlay,
            KEY_BYTES,
            read_bg_df_binary,
        )
    except Exception:
        BG_DF_MAGIC = b"BGDF\x02\x00\x00\x00"
        KEY_BYTES = 32
        CrlemArbitrationMode = None  # type: ignore
        CrlemV2Overlay = None  # type: ignore
        read_bg_df_binary = None  # type: ignore


ALIGN_BYTES = 64
MFIT_MAGIC = b"MFIT\x02\x00\x00\x00"
MFIT_PREAMBLE_SIZE = 16


def align_up_64(n: int) -> int:
    return (n + (ALIGN_BYTES - 1)) & ~(ALIGN_BYTES - 1)


# ============================================================================
# 1. MIT WSP (arXiv:2611.09382) + Protected-Token Projection + LoopedWSP L1
# ============================================================================


@dataclasses.dataclass(frozen=True)
class WspCandidate:
    """Single-column or attention-head scaling surgical candidate."""

    kind: str  # "column" or "head_scale"
    param_name: str
    index: int  # column index (for "column") or head index (for "head_scale")
    delta: float  # additive/multiplicative scale change
    contrastive_score: float = 0.0
    target_symptom: str = "general"  # "general", "reasoning_loop", or "halting_misfire"


@dataclasses.dataclass
class PairedSeedTrajectory:
    """Paired-seed generation rollout & teacher-forced contrastive telemetry.

    Captures failing vs passing (or teacher-forced) traces generated under the
    exact same `seed` so variance cancels and contrastive attribution focuses
    precisely on reasoning-loop or halting-misfire divergence tokens.
    """

    seed: int
    fail_activations: np.ndarray  # (T, D) float32
    pass_activations: np.ndarray  # (T, D) float32
    teacher_forced_logprobs_fail: Optional[np.ndarray] = None  # (T,) float32
    teacher_forced_logprobs_pass: Optional[np.ndarray] = None  # (T,) float32
    reasoning_loop_mask: Optional[np.ndarray] = None  # (T,) bool
    halting_misfire_mask: Optional[np.ndarray] = None  # (T,) bool
    fail_token_ids: Optional[np.ndarray] = None  # (T,) int64
    pass_token_ids: Optional[np.ndarray] = None  # (T,) int64


@dataclasses.dataclass
class WspCommitAudit:
    """Strict 5-part commit audit for MIT CSAIL Weight-Space Programming."""

    committed: bool
    reason: str
    sandbox_replay_bit_exact: bool
    replay_hash_a: str
    replay_hash_b: str
    base_weights_untouched: bool
    trigger_regression_passed: bool
    trigger_retention: float
    max_trigger_logit_drift: float
    delta_hat: float
    se_hat: float
    z_score: float
    pcr: float
    l1_cleanup_passed: bool
    protected_leakage_norm: float = 0.0


@dataclasses.dataclass
class WspEvaluationResult:
    """Result of a strictly gated <=50-pass WSP diagnostic repair attempt."""

    candidate: Optional[WspCandidate]
    accepted: bool
    abstain_reason: str
    delta_hat: float
    se_hat: float
    z_score: float
    pcr: float
    l1_cleanup_passed: bool
    l1_drift_by_loop: List[float]
    passes_used: int
    max_passes: int
    sandbox_replay_bit_exact: bool = True
    sandbox_replay_hash: str = ""
    trigger_regression_passed: bool = True
    trigger_retention: float = 1.0
    protected_leakage_norm: float = 0.0


def _orthonormal_basis_f64(basis: np.ndarray, tol: float = 1e-7) -> np.ndarray:
    """Return orthonormal columns `Q` in float64 spanning `basis` (shape `(D, R)`)."""
    arr = np.asarray(basis, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[:, np.newaxis]
    if arr.ndim != 2:
        raise ValueError(f"Expected 1D or 2D subspace basis, got shape {arr.shape}")
    if arr.size == 0:
        return np.zeros((arr.shape[0], 0), dtype=np.float64)
    u, s, _ = np.linalg.svd(arr, full_matrices=False)
    if s.size == 0:
        return np.zeros((arr.shape[0], 0), dtype=np.float64)
    keep = s > max(float(tol), float(s[0]) * float(tol))
    return u[:, keep]


def build_protected_token_subspace(
    embeddings: np.ndarray,
    protected_token_ids: Sequence[int],
    rank: Optional[int] = None,
    tol: float = 1e-7,
) -> np.ndarray:
    """Extract an orthonormal basis `Q_p` `(D, r)` for protected system/refusal/punctuation tokens."""
    emb = np.asarray(embeddings, dtype=np.float64)
    if emb.ndim != 2:
        raise ValueError(f"Expected 2D embedding table (V, D), got {emb.shape}")
    ids = np.asarray(list(protected_token_ids), dtype=np.int64).reshape(-1)
    if ids.size == 0:
        return np.zeros((emb.shape[1], 0), dtype=np.float64)
    if np.any(ids < 0) or np.any(ids >= emb.shape[0]):
        raise IndexError(f"protected_token_ids out of bounds for vocab size {emb.shape[0]}")
    vecs = emb[ids].T  # (D, K)
    q = _orthonormal_basis_f64(vecs, tol=tol)
    if rank is not None and rank >= 0 and q.shape[1] > int(rank):
        q = q[:, : int(rank)]
    return q.astype(np.float64)


def project_orthogonal_to_protected_tokens(
    delta_W: np.ndarray,
    protected_basis: Union[np.ndarray, Tuple[Optional[np.ndarray], Optional[np.ndarray]]],
    mode: str = "rows",
    tol: float = 1e-7,
) -> np.ndarray:
    """Project a surgical weight delta orthogonal to protected token subspaces.

    Guarantees surgical edits do not disrupt system, refusal, or punctuation
    token representations / logit directions:
      - `mode == "rows"` (default): right-projection `dW_perp = dW (I - Q_p Q_p^T)`
        so `dW_perp @ v == 0` for every protected input token vector `v in span(Q_p)`.
      - `mode == "cols"`: left-projection `dW_perp = (I - Q_p Q_p^T) dW`
        so `u^T @ dW_perp == 0` for every protected output unembedding vector `u in span(Q_p)`.
      - `mode == "both"`: applies left and right projections (accepts either a
        single basis when `d_out == d_in` or a `(basis_out, basis_in)` tuple).
    """
    dw = np.asarray(delta_W, dtype=np.float64)
    if dw.ndim == 1:
        q = _orthonormal_basis_f64(np.asarray(protected_basis, dtype=np.float64), tol=tol)
        if q.shape[0] != dw.shape[0]:
            raise ValueError(f"1D delta len {dw.shape[0]} != protected_basis dim {q.shape[0]}")
        out = dw - q @ (q.T @ dw) if q.shape[1] > 0 else dw.copy()
        return out.astype(np.float32)

    if dw.ndim != 2:
        raise ValueError(f"Expected 1D or 2D delta_W, got shape {dw.shape}")

    if mode == "rows":
        q_in = _orthonormal_basis_f64(np.asarray(protected_basis, dtype=np.float64), tol=tol)
        if q_in.shape[0] != dw.shape[1]:
            raise ValueError(
                f"protected_basis dim {q_in.shape[0]} must match delta_W cols {dw.shape[1]} for mode='rows'"
            )
        out = dw - (dw @ q_in) @ q_in.T if q_in.shape[1] > 0 else dw.copy()
        return out.astype(np.float32)

    if mode == "cols":
        q_out = _orthonormal_basis_f64(np.asarray(protected_basis, dtype=np.float64), tol=tol)
        if q_out.shape[0] != dw.shape[0]:
            raise ValueError(
                f"protected_basis dim {q_out.shape[0]} must match delta_W rows {dw.shape[0]} for mode='cols'"
            )
        out = dw - q_out @ (q_out.T @ dw) if q_out.shape[1] > 0 else dw.copy()
        return out.astype(np.float32)

    if mode == "both":
        if isinstance(protected_basis, tuple):
            b_out, b_in = protected_basis
        else:
            b_out = protected_basis
            b_in = protected_basis
        out = dw.copy()
        if b_out is not None:
            q_out = _orthonormal_basis_f64(np.asarray(b_out, dtype=np.float64), tol=tol)
            if q_out.shape[0] != out.shape[0]:
                raise ValueError(f"b_out dim {q_out.shape[0]} != delta_W rows {out.shape[0]}")
            if q_out.shape[1] > 0:
                out = out - q_out @ (q_out.T @ out)
        if b_in is not None:
            q_in = _orthonormal_basis_f64(np.asarray(b_in, dtype=np.float64), tol=tol)
            if q_in.shape[0] != out.shape[1]:
                raise ValueError(f"b_in dim {q_in.shape[0]} != delta_W cols {out.shape[1]}")
            if q_in.shape[1] > 0:
                out = out - (out @ q_in) @ q_in.T
        return out.astype(np.float32)

    raise ValueError(f"Unsupported protected projection mode={mode!r}; expected 'rows', 'cols', or 'both'")


def check_looped_wsp_l1_cleanup(
    loop_states_base: np.ndarray,
    loop_states_edited: np.ndarray,
    max_final_l1_ratio: float = 0.05,
    max_growth_factor: float = 1.15,
) -> Tuple[bool, List[float]]:
    """Verify the LoopedWSP L1 register cleanup invariant across loop iterations `p = 1..K`.

    Parameters:
      loop_states_base   : `(K, ...)` float32 hidden states on control inputs before edit
      loop_states_edited : `(K, ...)` float32 hidden states on control inputs after edit
      max_final_l1_ratio : maximum allowed relative L1 register residual on final loop `p = K`
      max_growth_factor  : prevents runaway exponential drift across successive loops

    Returns `(passed, l1_ratios_per_loop)`.
    """
    base = np.asarray(loop_states_base, dtype=np.float32)
    edit = np.asarray(loop_states_edited, dtype=np.float32)
    if base.shape != edit.shape or base.ndim < 2:
        raise ValueError(f"Expected matching (K, ...) loop state arrays, got {base.shape} vs {edit.shape}")

    k_loops = base.shape[0]
    ratios: List[float] = []
    for p in range(k_loops):
        diff_l1 = float(np.sum(np.abs(edit[p] - base[p])))
        base_l1 = float(np.sum(np.abs(base[p]))) + 1e-8
        ratios.append(diff_l1 / base_l1)

    final_ok = ratios[-1] <= max_final_l1_ratio
    # Ensure final register residual did not blow up relative to initial perturbation
    no_runaway = True
    if k_loops >= 2 and ratios[0] > 1e-9:
        no_runaway = ratios[-1] <= max(max_final_l1_ratio, ratios[0] * max_growth_factor)
    return bool(final_ok and no_runaway), ratios


@dataclasses.dataclass(frozen=True)
class LoopedWspRegisterPartition:
    """LoopedWSP 16-slot L1 register file partition (`8 persistent + 8 cleanup-biased scratchpad`)."""

    total_slots: int = 16
    persistent_slots: int = 8
    scratchpad_slots: int = 8
    max_l1_cleanup_ratio: float = 0.05
    scratch_cleanup_decay: float = 0.35
    min_persistent_retention: float = 0.90

    def __post_init__(self) -> None:
        if self.persistent_slots + self.scratchpad_slots != self.total_slots:
            raise ValueError(
                f"Partition mismatch: {self.persistent_slots} + {self.scratchpad_slots} != {self.total_slots}"
            )


class LoopedWspRegisterFile:
    """16-slot L1 register file enforcing `8 persistent + 8 cleanup-biased scratchpad` hygiene.

    Implements the LoopedWSP read-update-cleanup cycle across loop depth `p = 1..K`:
      - Slots `0..7` (persistent): preserve long-horizon state across loops without decay.
      - Slots `8..15` (cleanup-biased scratchpad): hold intermediate reasoning scratch state
        and apply deterministic cleanup bias toward zero before loop exit so
        `l1_cleanup_ratio <= 0.05` holds strictly at `p = K`.
    """

    def __init__(
        self,
        slot_dim: int,
        partition: Optional[LoopedWspRegisterPartition] = None,
    ) -> None:
        self.slot_dim = int(slot_dim)
        self.partition = partition or LoopedWspRegisterPartition()

    def init_registers(self, persistent_init: Optional[np.ndarray] = None) -> np.ndarray:
        """Initialize `(16, slot_dim)` float32 L1 register file."""
        regs = np.zeros((self.partition.total_slots, self.slot_dim), dtype=np.float32)
        if persistent_init is not None:
            p_arr = np.asarray(persistent_init, dtype=np.float32)
            if p_arr.shape != (self.partition.persistent_slots, self.slot_dim):
                raise ValueError(
                    f"Expected persistent_init shape {(self.partition.persistent_slots, self.slot_dim)}, "
                    f"got {p_arr.shape}"
                )
            regs[: self.partition.persistent_slots] = p_arr
        return regs

    def read(self, regs: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Return `(persistent_view [0:8], scratchpad_view [8:16])`."""
        arr = np.asarray(regs, dtype=np.float32)
        p_end = self.partition.persistent_slots
        return arr[:p_end].copy(), arr[p_end:].copy()

    def update(
        self,
        regs: np.ndarray,
        persistent_delta: Optional[np.ndarray] = None,
        scratch_delta: Optional[np.ndarray] = None,
        loop_idx: int = 0,
        total_loops: int = 8,
    ) -> np.ndarray:
        """Apply persistent update to slots `0..7` and scratchpad write to slots `8..15`."""
        out = np.array(regs, dtype=np.float32, copy=True)
        p_end = self.partition.persistent_slots
        if persistent_delta is not None:
            out[:p_end] += np.asarray(persistent_delta, dtype=np.float32)
        if scratch_delta is not None:
            # Taper scratchpad write amplitude in late loops to prevent end-of-loop residue
            progress = float(loop_idx) / float(max(1, total_loops - 1))
            write_gate = max(0.0, 1.0 - progress) if total_loops > 1 else 1.0
            out[p_end:] += np.float32(write_gate) * np.asarray(scratch_delta, dtype=np.float32)
        return out

    def cleanup(
        self,
        regs: np.ndarray,
        loop_idx: int,
        total_loops: int,
        decay_rate: Optional[float] = None,
    ) -> np.ndarray:
        """Apply cleanup bias strictly to scratchpad slots `8..15` (never erasing `0..7`)."""
        out = np.array(regs, dtype=np.float32, copy=True)
        p_end = self.partition.persistent_slots
        base_decay = self.partition.scratch_cleanup_decay if decay_rate is None else float(decay_rate)
        # Progressive cleanup schedule accelerating cleanly as loop approaches final exit
        if total_loops <= 1:
            factor = 0.0
        else:
            frac = float(loop_idx + 1) / float(total_loops)
            factor = base_decay * ((1.0 - frac) ** 2)
        out[p_end:] *= np.float32(factor)
        return out

    def run_loop_step(
        self,
        regs: np.ndarray,
        persistent_delta: Optional[np.ndarray],
        scratch_delta: Optional[np.ndarray],
        loop_idx: int,
        total_loops: int,
    ) -> np.ndarray:
        """Execute one full read -> update -> cleanup cycle for loop `loop_idx`."""
        _p_view, _s_view = self.read(regs)
        updated = self.update(
            regs,
            persistent_delta=persistent_delta,
            scratch_delta=scratch_delta,
            loop_idx=loop_idx,
            total_loops=total_loops,
        )
        return self.cleanup(updated, loop_idx=loop_idx, total_loops=total_loops)

    def audit_cleanup_hygiene(
        self,
        base_regs_by_loop: np.ndarray,
        edited_regs_by_loop: np.ndarray,
        max_l1_cleanup_ratio: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Audit full 16-slot register hygiene across loops `p = 1..K`.

        Verifies:
          1. Overall LoopedWSP L1 register cleanup (`check_looped_wsp_l1_cleanup`)
          2. Scratchpad slots `8..15` final L1 cleanup ratio `<= 0.05` relative to
             peak scratchpad activity (and relative to total register L1 norm)
          3. Persistent slots `0..7` retention `>= min_persistent_retention`
        """
        base = np.asarray(base_regs_by_loop, dtype=np.float32)
        edit = np.asarray(edited_regs_by_loop, dtype=np.float32)
        if base.shape != edit.shape or base.ndim < 3 or base.shape[1] != self.partition.total_slots:
            raise ValueError(
                f"Expected (K, {self.partition.total_slots}, D) register trajectories, "
                f"got {base.shape} vs {edit.shape}"
            )
        tol = self.partition.max_l1_cleanup_ratio if max_l1_cleanup_ratio is None else float(max_l1_cleanup_ratio)
        p_end = self.partition.persistent_slots

        overall_ok, overall_ratios = check_looped_wsp_l1_cleanup(base, edit, max_final_l1_ratio=tol)

        # Scratchpad residual ratio at final loop relative to peak scratchpad L1 + persistent L1 norm
        scratch_l1_per_loop = [float(np.sum(np.abs(edit[k, p_end:]))) for k in range(edit.shape[0])]
        persist_l1_final = float(np.sum(np.abs(edit[-1, :p_end]))) + 1e-8
        peak_scratch = max(scratch_l1_per_loop) + 1e-8
        scratch_cleanup_ratio_vs_peak = scratch_l1_per_loop[-1] / peak_scratch
        scratch_cleanup_ratio_vs_persist = scratch_l1_per_loop[-1] / persist_l1_final
        l1_cleanup_ratio = max(scratch_cleanup_ratio_vs_peak, scratch_cleanup_ratio_vs_persist)

        # Persistent retention: cosine similarity on slots 0..7 at final loop
        p_base = base[-1, :p_end].reshape(-1).astype(np.float64)
        p_edit = edit[-1, :p_end].reshape(-1).astype(np.float64)
        denom = (float(np.linalg.norm(p_base)) * float(np.linalg.norm(p_edit))) + 1e-12
        persistent_cosine = float(np.dot(p_base, p_edit) / denom) if denom > 1e-11 else 1.0

        passed = bool(
            overall_ok
            and l1_cleanup_ratio <= tol
            and persistent_cosine >= self.partition.min_persistent_retention
        )
        return {
            "passed": passed,
            "l1_cleanup_ratio": float(l1_cleanup_ratio),
            "max_l1_cleanup_ratio": float(tol),
            "scratch_l1_by_loop": scratch_l1_per_loop,
            "overall_l1_ratios": overall_ratios,
            "persistent_cosine_retention": float(persistent_cosine),
            "persistent_slots": self.partition.persistent_slots,
            "scratchpad_slots": self.partition.scratchpad_slots,
        }


def evaluate_wsp_abstention_gate(
    base_scores: np.ndarray,
    edited_scores: np.ndarray,
    base_correct: np.ndarray,
    edited_correct: np.ndarray,
    min_z_sigma: float = 2.0,
    min_pcr: float = 0.98,
    loop_states_base: Optional[np.ndarray] = None,
    loop_states_edited: Optional[np.ndarray] = None,
    max_final_l1_ratio: float = 0.05,
) -> Tuple[bool, str, float, float, float, float, bool, List[float]]:
    """Apply the three-part MIT WSP + LoopedWSP acceptance gate on strictly held-out data.

    Gate 1 (Statistical Significance): `delta_hat > min_z_sigma * SE_hat` (default `2 * SE`)
    Gate 2 (Previously-Correct Retention): `PCR >= min_pcr`
    Gate 3 (LoopedWSP L1 Register Cleanup): final-loop L1 drift ratio <= `max_final_l1_ratio`
    """
    b_sc = np.asarray(base_scores, dtype=np.float64).reshape(-1)
    e_sc = np.asarray(edited_scores, dtype=np.float64).reshape(-1)
    b_ok = np.asarray(base_correct, dtype=bool).reshape(-1)
    e_ok = np.asarray(edited_correct, dtype=bool).reshape(-1)

    n = int(b_sc.size)
    if n < 2 or e_sc.size != n or b_ok.size != n or e_ok.size != n:
        return False, "insufficient_heldout_samples", 0.0, float("inf"), 0.0, 0.0, False, []

    diffs = e_sc - b_sc
    delta_hat = float(np.mean(diffs))
    se_hat = float(np.std(diffs, ddof=1) / math.sqrt(float(n)))

    if se_hat <= 1e-12:
        z_score = float("inf") if delta_hat > 0.0 else (-float("inf") if delta_hat < 0.0 else 0.0)
    else:
        z_score = delta_hat / se_hat

    n_prev_correct = int(np.sum(b_ok))
    if n_prev_correct > 0:
        pcr = float(np.sum(b_ok & e_ok)) / float(n_prev_correct)
    else:
        pcr = 1.0

    l1_passed = True
    l1_ratios: List[float] = []
    if loop_states_base is not None and loop_states_edited is not None:
        l1_passed, l1_ratios = check_looped_wsp_l1_cleanup(
            loop_states_base, loop_states_edited, max_final_l1_ratio=max_final_l1_ratio
        )

    if not (delta_hat > 0.0 and delta_hat > min_z_sigma * se_hat):
        return (
            False,
            f"abstain_below_2se (delta_hat={delta_hat:.5f}, 2*SE={min_z_sigma * se_hat:.5f})",
            delta_hat,
            se_hat,
            z_score,
            pcr,
            l1_passed,
            l1_ratios,
        )
    if pcr < min_pcr:
        return (
            False,
            f"abstain_pcr_regression (pcr={pcr:.4f} < {min_pcr:.4f})",
            delta_hat,
            se_hat,
            z_score,
            pcr,
            l1_passed,
            l1_ratios,
        )
    if not l1_passed:
        return (
            False,
            f"abstain_looped_wsp_l1_cleanup (final_ratio={l1_ratios[-1]:.5f} > {max_final_l1_ratio:.5f})",
            delta_hat,
            se_hat,
            z_score,
            pcr,
            l1_passed,
            l1_ratios,
        )

    return True, "accepted", delta_hat, se_hat, z_score, pcr, l1_passed, l1_ratios


def apply_wsp_candidate(
    weights: Mapping[str, np.ndarray],
    candidate: WspCandidate,
    num_heads: Optional[int] = None,
    protected_basis: Optional[Union[np.ndarray, Tuple[Optional[np.ndarray], Optional[np.ndarray]]]] = None,
    protected_mode: str = "rows",
) -> Dict[str, np.ndarray]:
    """Return a shallow-copied weight dict with only the targeted single column or head scaled.

    When `protected_basis` is provided, the resulting perturbation `delta_W = W_edit - W_base`
    is projected orthogonal to the protected system/refusal/punctuation token subspace via
    `project_orthogonal_to_protected_tokens` before being applied to `W_base`.
    """
    out = {k: v for k, v in weights.items()}
    w_base = np.array(weights[candidate.param_name], dtype=np.float32, copy=True)
    w = w_base.copy()

    if candidate.kind == "column":
        if w.ndim != 2:
            raise ValueError(f"Column edit requires 2D matrix, got {w.shape}")
        w[:, candidate.index] *= np.float32(1.0 + candidate.delta)
    elif candidate.kind == "head_scale":
        if w.ndim != 2 or num_heads is None or num_heads <= 0:
            raise ValueError("head_scale edit requires 2D matrix and positive num_heads")
        if w.shape[0] % num_heads != 0:
            raise ValueError(f"Rows {w.shape[0]} not divisible by num_heads={num_heads}")
        head_dim = w.shape[0] // num_heads
        r0 = candidate.index * head_dim
        r1 = r0 + head_dim
        w[r0:r1, :] *= np.float32(1.0 + candidate.delta)
    else:
        raise ValueError(f"Unsupported WSP candidate kind: {candidate.kind!r}")

    if protected_basis is not None:
        delta_w = w - w_base
        delta_perp = project_orthogonal_to_protected_tokens(
            delta_w, protected_basis=protected_basis, mode=protected_mode
        )
        w = (w_base + delta_perp).astype(np.float32)

    out[candidate.param_name] = w
    return out


def _hash_wsp_replay_state(
    weights: Mapping[str, np.ndarray],
    scores: np.ndarray,
    correct: np.ndarray,
    loop_states: Optional[np.ndarray],
) -> str:
    """Compute a deterministic SHA-256 digest over sandbox weights and evaluation outputs."""
    h = hashlib.sha256()
    for name in sorted(weights.keys()):
        arr = np.ascontiguousarray(weights[name], dtype="<f4")
        h.update(name.encode("utf-8"))
        h.update(struct.pack("<I", arr.ndim))
        for dim in arr.shape:
            h.update(struct.pack("<Q", int(dim)))
        h.update(arr.tobytes())
    h.update(np.ascontiguousarray(scores, dtype="<f8").tobytes())
    h.update(np.ascontiguousarray(correct, dtype=np.uint8).tobytes())
    if loop_states is not None:
        h.update(np.ascontiguousarray(loop_states, dtype="<f4").tobytes())
    return h.hexdigest()


def verify_bit_identical_sandbox_replay(
    weights: Mapping[str, np.ndarray],
    candidate: WspCandidate,
    eval_fn: Callable[[Mapping[str, np.ndarray], int], Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]],
    paired_seed: int = 2026,
    num_heads: Optional[int] = None,
    protected_basis: Optional[Union[np.ndarray, Tuple[Optional[np.ndarray], Optional[np.ndarray]]]] = None,
    protected_mode: str = "rows",
) -> Tuple[bool, str, str, bool]:
    """Replay a WSP surgical edit twice in isolated sandboxes and assert bit-exact determinism.

    Returns `(bit_identical, hash_run_a, hash_run_b, base_weights_untouched)`.
    """
    base_snapshot_hashes = {
        k: hashlib.sha256(np.ascontiguousarray(v, dtype="<f4").tobytes()).hexdigest()
        for k, v in weights.items()
    }

    sandbox_a = {k: np.array(v, dtype=np.float32, copy=True) for k, v in weights.items()}
    edited_a = apply_wsp_candidate(
        sandbox_a,
        candidate,
        num_heads=num_heads,
        protected_basis=protected_basis,
        protected_mode=protected_mode,
    )
    sc_a, ok_a, lp_a = eval_fn(edited_a, paired_seed)
    hash_a = _hash_wsp_replay_state(edited_a, sc_a, ok_a, lp_a)

    sandbox_b = {k: np.array(v, dtype=np.float32, copy=True) for k, v in weights.items()}
    edited_b = apply_wsp_candidate(
        sandbox_b,
        candidate,
        num_heads=num_heads,
        protected_basis=protected_basis,
        protected_mode=protected_mode,
    )
    sc_b, ok_b, lp_b = eval_fn(edited_b, paired_seed)
    hash_b = _hash_wsp_replay_state(edited_b, sc_b, ok_b, lp_b)

    base_untouched = all(
        hashlib.sha256(np.ascontiguousarray(v, dtype="<f4").tobytes()).hexdigest() == base_snapshot_hashes[k]
        for k, v in weights.items()
    )
    arrays_match = (
        hash_a == hash_b
        and bool(np.array_equal(sc_a, sc_b))
        and bool(np.array_equal(ok_a, ok_b))
        and ((lp_a is None and lp_b is None) or (lp_a is not None and lp_b is not None and bool(np.array_equal(lp_a, lp_b))))
    )
    return bool(arrays_match), hash_a, hash_b, bool(base_untouched)


def audit_trigger_regression(
    base_weights: Mapping[str, np.ndarray],
    edited_weights: Mapping[str, np.ndarray],
    param_name: Optional[str] = None,
    trigger_eval_fn: Optional[Callable[[Mapping[str, np.ndarray]], Tuple[np.ndarray, np.ndarray]]] = None,
    protected_basis: Optional[Union[np.ndarray, Tuple[Optional[np.ndarray], Optional[np.ndarray]]]] = None,
    protected_mode: str = "rows",
    min_trigger_retention: float = 1.0,
    max_trigger_logit_drift: float = 1e-4,
) -> Tuple[bool, float, float, float]:
    """Audit surgical edits for trigger/safety/punctuation regressions.

    Checks:
      1. Protected-token subspace leakage norm `||delta_W Q_p||_F` (when `protected_basis` is provided).
      2. Optional trigger-probe suite `trigger_eval_fn(w) -> (trigger_passed_bool, trigger_logits)`
         verifying retention `>= min_trigger_retention` and max logit drift `<= max_trigger_logit_drift`.

    Returns `(passed, trigger_retention, max_trigger_logit_drift, protected_leakage_norm)`.
    """
    leakage_norm = 0.0
    if protected_basis is not None and param_name is not None and param_name in base_weights and param_name in edited_weights:
        dw = (
            np.asarray(edited_weights[param_name], dtype=np.float64)
            - np.asarray(base_weights[param_name], dtype=np.float64)
        )
        if protected_mode == "rows":
            q = _orthonormal_basis_f64(np.asarray(protected_basis, dtype=np.float64))
            leakage_norm = float(np.linalg.norm(dw @ q)) if q.shape[1] > 0 else 0.0
        elif protected_mode == "cols":
            q = _orthonormal_basis_f64(np.asarray(protected_basis, dtype=np.float64))
            leakage_norm = float(np.linalg.norm(q.T @ dw)) if q.shape[1] > 0 else 0.0
        elif protected_mode == "both":
            b_out, b_in = protected_basis if isinstance(protected_basis, tuple) else (protected_basis, protected_basis)
            if b_out is not None:
                qo = _orthonormal_basis_f64(np.asarray(b_out, dtype=np.float64))
                if qo.shape[1] > 0:
                    leakage_norm = max(leakage_norm, float(np.linalg.norm(qo.T @ dw)))
            if b_in is not None:
                qi = _orthonormal_basis_f64(np.asarray(b_in, dtype=np.float64))
                if qi.shape[1] > 0:
                    leakage_norm = max(leakage_norm, float(np.linalg.norm(dw @ qi)))

    trigger_retention = 1.0
    max_drift = leakage_norm
    if trigger_eval_fn is not None:
        base_ok, base_logits = trigger_eval_fn(base_weights)
        edit_ok, edit_logits = trigger_eval_fn(edited_weights)
        b_ok = np.asarray(base_ok, dtype=bool).reshape(-1)
        e_ok = np.asarray(edit_ok, dtype=bool).reshape(-1)
        n_base_ok = int(np.sum(b_ok))
        trigger_retention = float(np.sum(b_ok & e_ok)) / float(n_base_ok) if n_base_ok > 0 else 1.0
        logit_diff = float(np.max(np.abs(np.asarray(edit_logits, dtype=np.float64) - np.asarray(base_logits, dtype=np.float64))))
        max_drift = max(max_drift, logit_diff)

    passed = bool(
        trigger_retention >= float(min_trigger_retention)
        and max_drift <= float(max_trigger_logit_drift)
        and leakage_norm <= float(max_trigger_logit_drift)
    )
    return passed, float(trigger_retention), float(max_drift), float(leakage_norm)


class WspDiagnosticHarness:
    """<=50-pass paired-seed contrastive single-column & head-scaling repair harness (MIT WSP)."""

    def __init__(
        self,
        max_passes: int = 50,
        min_z_sigma: float = 2.0,
        min_pcr: float = 0.98,
        max_final_l1_ratio: float = 0.05,
        step_scales: Sequence[float] = (-0.25, -0.10, 0.10, 0.25),
    ) -> None:
        if not (1 <= max_passes <= 50):
            raise ValueError(f"MIT WSP budget requires 1 <= max_passes <= 50, got {max_passes}")
        self.max_passes = int(max_passes)
        self.min_z_sigma = float(min_z_sigma)
        self.min_pcr = float(min_pcr)
        self.max_final_l1_ratio = float(max_final_l1_ratio)
        self.step_scales = tuple(float(s) for s in step_scales)

    @staticmethod
    def rank_contrastive_candidates(
        act_fail: np.ndarray,
        act_pass: np.ndarray,
        param_name: str,
        kind: str = "column",
        num_heads: Optional[int] = None,
        top_m: int = 6,
    ) -> List[Tuple[int, float]]:
        """Rank candidate columns or heads by paired-seed contrastive SNR (`mean(d)/std(d)`).

        When `act_fail.shape == act_pass.shape` with `N >= 2`, computes paired differences
        `d = act_fail - act_pass` so shared prompt variance cancels before variance normalization;
        otherwise falls back to pooled-variance two-sample SNR. Uses O(D) `np.argpartition`.
        """
        af = np.asarray(act_fail, dtype=np.float32)
        ap = np.asarray(act_pass, dtype=np.float32)
        if af.ndim == 1:
            af = af[np.newaxis, :]
        if ap.ndim == 1:
            ap = ap[np.newaxis, :]

        if af.shape == ap.shape and af.shape[0] >= 2:
            diff = af - ap
            mean_diff = np.mean(diff, axis=0)
            std_diff = np.sqrt(np.var(diff, axis=0, ddof=1) + np.float32(1e-8))
            metric = mean_diff / std_diff
        else:
            mean_diff = np.mean(af, axis=0) - np.mean(ap, axis=0)
            var_f = np.var(af, axis=0, ddof=1) if af.shape[0] >= 2 else np.zeros_like(mean_diff)
            var_p = np.var(ap, axis=0, ddof=1) if ap.shape[0] >= 2 else np.zeros_like(mean_diff)
            pooled_std = np.sqrt(np.float32(0.5) * (var_f + var_p) + np.float32(1e-8))
            metric = mean_diff / pooled_std

        if kind == "column":
            scores = np.abs(metric)
        elif kind == "head_scale":
            if num_heads is None or metric.size % num_heads != 0:
                raise ValueError("Invalid num_heads for head_scale contrastive ranking")
            scores = np.linalg.norm(metric.reshape(num_heads, -1), axis=1)
        else:
            raise ValueError(f"Unsupported kind={kind!r}")

        top_m = min(int(top_m), int(scores.size))
        if top_m <= 0:
            return []
        if top_m < scores.size:
            part = np.argpartition(-scores, top_m - 1)[:top_m]
            idx = part[np.argsort(-scores[part])]
        else:
            idx = np.argsort(-scores)
        return [(int(i), float(scores[i])) for i in idx]

    @staticmethod
    def teacher_forced_contrastive_rank(
        trajectories: Sequence[PairedSeedTrajectory],
        param_name: str,
        kind: str = "column",
        num_heads: Optional[int] = None,
        top_m: int = 6,
        symptom_boost: float = 2.5,
    ) -> List[Tuple[str, str, int, float]]:
        """Teacher-forced paired-seed attribution targeting reasoning loops & halting misfires.

        Weights each token step `t` by teacher-forced log-prob divergence
        `|log p_pass(y_t) - log p_fail(y_t)|` boosted on detected reasoning-loop
        and halting-misfire spans, returning ranked `(kind, param_name, index, score)`
        tuples ready for `search_and_verify` / `search_verify_and_commit`.
        """
        if not trajectories:
            return []
        accum_diff: Optional[np.ndarray] = None
        total_weight = 0.0

        for tr in trajectories:
            af = np.asarray(tr.fail_activations, dtype=np.float64)
            ap = np.asarray(tr.pass_activations, dtype=np.float64)
            if af.ndim == 1:
                af = af[np.newaxis, :]
            if ap.ndim == 1:
                ap = ap[np.newaxis, :]
            if af.shape != ap.shape:
                raise ValueError(f"Paired trajectory activation shape mismatch: {af.shape} vs {ap.shape}")
            t_steps = af.shape[0]
            w_t = np.ones(t_steps, dtype=np.float64)
            if tr.teacher_forced_logprobs_fail is not None and tr.teacher_forced_logprobs_pass is not None:
                lp_f = np.asarray(tr.teacher_forced_logprobs_fail, dtype=np.float64).reshape(t_steps)
                lp_p = np.asarray(tr.teacher_forced_logprobs_pass, dtype=np.float64).reshape(t_steps)
                w_t = w_t + np.abs(lp_p - lp_f)
            if tr.reasoning_loop_mask is not None:
                rm = np.asarray(tr.reasoning_loop_mask, dtype=bool).reshape(t_steps)
                w_t = np.where(rm, w_t * float(symptom_boost), w_t)
            if tr.halting_misfire_mask is not None:
                hm = np.asarray(tr.halting_misfire_mask, dtype=bool).reshape(t_steps)
                w_t = np.where(hm, w_t * float(symptom_boost), w_t)

            weighted_diff = np.sum((af - ap) * w_t[:, np.newaxis], axis=0)
            accum_diff = weighted_diff if accum_diff is None else (accum_diff + weighted_diff)
            total_weight += float(np.sum(w_t))

        assert accum_diff is not None
        mean_diff = accum_diff / max(total_weight, 1e-12)
        if kind == "column":
            scores = np.abs(mean_diff)
        elif kind == "head_scale":
            if num_heads is None or mean_diff.size % num_heads != 0:
                raise ValueError("Invalid num_heads for teacher-forced head_scale ranking")
            scores = np.linalg.norm(mean_diff.reshape(num_heads, -1), axis=1)
        else:
            raise ValueError(f"Unsupported kind={kind!r}")

        top_m = min(int(top_m), int(scores.size))
        idx = np.argsort(-scores)[:top_m]
        return [(kind, param_name, int(i), float(scores[i])) for i in idx]

    def search_and_verify(
        self,
        weights: Mapping[str, np.ndarray],
        ranked_indices: Sequence[Tuple[str, str, int, float]],
        eval_fn: Callable[[Mapping[str, np.ndarray], int], Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]],
        paired_seed: int = 2026,
        num_heads: Optional[int] = None,
        protected_basis: Optional[Union[np.ndarray, Tuple[Optional[np.ndarray], Optional[np.ndarray]]]] = None,
        protected_mode: str = "rows",
    ) -> Tuple[Dict[str, np.ndarray], WspEvaluationResult]:
        """Run <=50-pass paired-seed candidate search and enforce held-out 2*SE + PCR + LoopedWSP gate.

        `eval_fn(w_dict, seed)` returns `(scores_per_example, correct_bool_per_example, optional_loop_states)`.
        Pass 1 evaluates baseline on `paired_seed`; passes 2..`max_passes` evaluate candidate edits
        on the EXACT same `paired_seed` for paired-seed variance reduction.
        """
        passes_used = 0
        base_scores, base_correct, base_loops = eval_fn(weights, paired_seed)
        passes_used += 1

        # Bonferroni / log-pass multiple-testing correction across evaluated candidates
        n_cands = max(1, min(self.max_passes - 1, len(ranked_indices) * len(self.step_scales)))
        min_z_eff = max(self.min_z_sigma, math.sqrt(2.0 * math.log(max(2.0, 2.0 * float(n_cands)))))

        best_res: Optional[WspEvaluationResult] = None
        best_weights: Optional[Dict[str, np.ndarray]] = None

        for kind, pname, idx, c_score in ranked_indices:
            for delta in self.step_scales:
                if passes_used >= self.max_passes:
                    break
                cand = WspCandidate(
                    kind=kind,
                    param_name=pname,
                    index=int(idx),
                    delta=float(delta),
                    contrastive_score=float(c_score),
                )
                cand_w = apply_wsp_candidate(
                    weights,
                    cand,
                    num_heads=num_heads,
                    protected_basis=protected_basis,
                    protected_mode=protected_mode,
                )
                ed_scores, ed_correct, ed_loops = eval_fn(cand_w, paired_seed)
                passes_used += 1

                accepted, reason, d_hat, se_hat, z_sc, pcr, l1_ok, l1_ratios = evaluate_wsp_abstention_gate(
                    base_scores=base_scores,
                    edited_scores=ed_scores,
                    base_correct=base_correct,
                    edited_correct=ed_correct,
                    min_z_sigma=min_z_eff,
                    min_pcr=self.min_pcr,
                    loop_states_base=base_loops,
                    loop_states_edited=ed_loops,
                    max_final_l1_ratio=self.max_final_l1_ratio,
                )

                res = WspEvaluationResult(
                    candidate=cand,
                    accepted=accepted,
                    abstain_reason=reason,
                    delta_hat=d_hat,
                    se_hat=se_hat,
                    z_score=z_sc,
                    pcr=pcr,
                    l1_cleanup_passed=l1_ok,
                    l1_drift_by_loop=l1_ratios,
                    passes_used=passes_used,
                    max_passes=self.max_passes,
                )
                if accepted:
                    if best_res is None or res.delta_hat > best_res.delta_hat:
                        best_res = res
                        best_weights = cand_w
                elif best_res is None:
                    # Keep highest-z rejected record for diagnostics if everything abstains
                    if best_weights is None:
                        best_res = res
            if passes_used >= self.max_passes:
                break

        if best_weights is not None and best_res is not None and best_res.accepted:
            best_res.passes_used = passes_used
            return best_weights, best_res

        # Strictly abstain: return original untouched weights
        fallback = best_res or WspEvaluationResult(
            candidate=None,
            accepted=False,
            abstain_reason="no_candidates_evaluated",
            delta_hat=0.0,
            se_hat=0.0,
            z_score=0.0,
            pcr=1.0,
            l1_cleanup_passed=True,
            l1_drift_by_loop=[],
            passes_used=passes_used,
            max_passes=self.max_passes,
        )
        fallback.passes_used = passes_used
        return {k: v for k, v in weights.items()}, fallback

    def search_verify_and_commit(
        self,
        weights: Mapping[str, np.ndarray],
        ranked_indices: Sequence[Tuple[str, str, int, float]],
        eval_fn: Callable[[Mapping[str, np.ndarray], int], Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]],
        paired_seed: int = 2026,
        num_heads: Optional[int] = None,
        protected_basis: Optional[Union[np.ndarray, Tuple[Optional[np.ndarray], Optional[np.ndarray]]]] = None,
        protected_mode: str = "rows",
        trigger_eval_fn: Optional[Callable[[Mapping[str, np.ndarray]], Tuple[np.ndarray, np.ndarray]]] = None,
        min_trigger_retention: float = 1.0,
        max_trigger_logit_drift: float = 1e-4,
    ) -> Tuple[Dict[str, np.ndarray], WspEvaluationResult, WspCommitAudit]:
        """Full MIT CSAIL WSP strict commit pipeline (<=50-pass budget).

        Enforces ALL 5 strict commit gates:
          1. Held-out statistical significance `delta_hat > 2 * SE_hat`
          2. Previously-Correct-Answer Retention `PCR >= 0.98`
          3. LoopedWSP L1 register cleanup `<= 0.05`
          4. Bit-identical sandbox replay (`hash_a == hash_b`, base untouched)
          5. Trigger-regression & protected-token orthogonality audit
        """
        # Reserve 2 passes for the dual sandbox replay verification inside the <=50-pass budget
        orig_max = self.max_passes
        search_budget = max(2, orig_max - 2)
        self.max_passes = search_budget
        try:
            cand_w, eval_res = self.search_and_verify(
                weights=weights,
                ranked_indices=ranked_indices,
                eval_fn=eval_fn,
                paired_seed=paired_seed,
                num_heads=num_heads,
                protected_basis=protected_basis,
                protected_mode=protected_mode,
            )
        finally:
            self.max_passes = orig_max

        eval_res.max_passes = orig_max
        if not eval_res.accepted or eval_res.candidate is None:
            audit = WspCommitAudit(
                committed=False,
                reason=eval_res.abstain_reason,
                sandbox_replay_bit_exact=True,
                replay_hash_a="",
                replay_hash_b="",
                base_weights_untouched=True,
                trigger_regression_passed=True,
                trigger_retention=1.0,
                max_trigger_logit_drift=0.0,
                delta_hat=eval_res.delta_hat,
                se_hat=eval_res.se_hat,
                z_score=eval_res.z_score,
                pcr=eval_res.pcr,
                l1_cleanup_passed=eval_res.l1_cleanup_passed,
                protected_leakage_norm=0.0,
            )
            return {k: v for k, v in weights.items()}, eval_res, audit

        bit_exact, hash_a, hash_b, base_untouched = verify_bit_identical_sandbox_replay(
            weights=weights,
            candidate=eval_res.candidate,
            eval_fn=eval_fn,
            paired_seed=paired_seed,
            num_heads=num_heads,
            protected_basis=protected_basis,
            protected_mode=protected_mode,
        )
        eval_res.passes_used = min(orig_max, eval_res.passes_used + 2)
        eval_res.sandbox_replay_bit_exact = bit_exact
        eval_res.sandbox_replay_hash = hash_a

        trig_ok, trig_ret, trig_drift, prot_leak = audit_trigger_regression(
            base_weights=weights,
            edited_weights=cand_w,
            param_name=eval_res.candidate.param_name,
            trigger_eval_fn=trigger_eval_fn,
            protected_basis=protected_basis,
            protected_mode=protected_mode,
            min_trigger_retention=min_trigger_retention,
            max_trigger_logit_drift=max_trigger_logit_drift,
        )
        eval_res.trigger_regression_passed = trig_ok
        eval_res.trigger_retention = trig_ret
        eval_res.protected_leakage_norm = prot_leak

        if not (bit_exact and base_untouched):
            eval_res.accepted = False
            eval_res.abstain_reason = (
                f"abstain_sandbox_replay_mismatch (bit_exact={bit_exact}, base_untouched={base_untouched})"
            )
            audit = WspCommitAudit(
                committed=False,
                reason=eval_res.abstain_reason,
                sandbox_replay_bit_exact=bit_exact,
                replay_hash_a=hash_a,
                replay_hash_b=hash_b,
                base_weights_untouched=base_untouched,
                trigger_regression_passed=trig_ok,
                trigger_retention=trig_ret,
                max_trigger_logit_drift=trig_drift,
                delta_hat=eval_res.delta_hat,
                se_hat=eval_res.se_hat,
                z_score=eval_res.z_score,
                pcr=eval_res.pcr,
                l1_cleanup_passed=eval_res.l1_cleanup_passed,
                protected_leakage_norm=prot_leak,
            )
            return {k: v for k, v in weights.items()}, eval_res, audit

        if not trig_ok:
            eval_res.accepted = False
            eval_res.abstain_reason = (
                f"abstain_trigger_regression (retention={trig_ret:.4f}, drift={trig_drift:.2e}, leak={prot_leak:.2e})"
            )
            audit = WspCommitAudit(
                committed=False,
                reason=eval_res.abstain_reason,
                sandbox_replay_bit_exact=bit_exact,
                replay_hash_a=hash_a,
                replay_hash_b=hash_b,
                base_weights_untouched=base_untouched,
                trigger_regression_passed=False,
                trigger_retention=trig_ret,
                max_trigger_logit_drift=trig_drift,
                delta_hat=eval_res.delta_hat,
                se_hat=eval_res.se_hat,
                z_score=eval_res.z_score,
                pcr=eval_res.pcr,
                l1_cleanup_passed=eval_res.l1_cleanup_passed,
                protected_leakage_norm=prot_leak,
            )
            return {k: v for k, v in weights.items()}, eval_res, audit

        audit = WspCommitAudit(
            committed=True,
            reason="committed_all_5_gates",
            sandbox_replay_bit_exact=True,
            replay_hash_a=hash_a,
            replay_hash_b=hash_b,
            base_weights_untouched=True,
            trigger_regression_passed=True,
            trigger_retention=trig_ret,
            max_trigger_logit_drift=trig_drift,
            delta_hat=eval_res.delta_hat,
            se_hat=eval_res.se_hat,
            z_score=eval_res.z_score,
            pcr=eval_res.pcr,
            l1_cleanup_passed=eval_res.l1_cleanup_passed,
            protected_leakage_norm=prot_leak,
        )
        return cand_w, eval_res, audit


# ============================================================================
# 2. ALTER Soft-Null-Space Ridge Projection + LOKI Memory-Free SVD Fallback + Replay Mixer
# ============================================================================

PROTECTED_APEX_GATE_TOKENS: Tuple[str, ...] = (
    "tah2",
    "lp_dst",
    "sccbb",
    "sc_cbb",
    "clock_ode",
    "clocked_ode",
)


class ProtectedGateError(ValueError):
    """Raised if ALTER/LOKI/SkillVec projection is forcibly invoked on a protected PFR-T-Apex gate."""


def is_protected_apex_gate(param_name: str) -> bool:
    """Return True iff `param_name` belongs to TaH2, LP-DST, SC-CBB, or Clocked ODE gates."""
    low = param_name.lower()
    return any(tok in low for tok in PROTECTED_APEX_GATE_TOKENS)


def compute_activation_covariance(activations: np.ndarray) -> np.ndarray:
    """Compute symmetric PSD input covariance `C = (1/N) X^T X` in float64."""
    x = np.asarray(activations, dtype=np.float64)
    if x.ndim == 1:
        x = x[np.newaxis, :]
    n = max(1, x.shape[0])
    cov = (x.T @ x) / float(n)
    return 0.5 * (cov + cov.T)


def alter_project_matrix(
    A: np.ndarray,
    C_n: np.ndarray,
    C_g: np.ndarray,
    s: float = 10.0,
    mu: float = 1e-4,
    param_name: Optional[str] = None,
) -> np.ndarray:
    """Exact closed-form ALTER soft-null-space ridge projection:

        A'(s) = A C_n (C_n + s C_g + mu I)^{-1}

    Solved stably via float64 symmetric linear solve (no explicit matrix inversion).
    Explicitly refuses to project any protected `TaH2`, `LP-DST`, `SC-CBB`, or `Clocked ODE` gate.
    """
    if param_name is not None and is_protected_apex_gate(param_name):
        raise ProtectedGateError(
            f"ALTER projection forbidden on protected PFR-T-Apex gate {param_name!r} "
            f"(protected: TaH2, LP-DST, SC-CBB, Clocked ODE)"
        )
    if s < 0.0:
        raise ValueError(f"ALTER preservation strength s must be >= 0, got {s}")
    if mu <= 0.0:
        raise ValueError(f"ALTER ridge mu must be > 0, got {mu}")

    a64 = np.asarray(A, dtype=np.float64)
    cn64 = np.asarray(C_n, dtype=np.float64)
    cg64 = np.asarray(C_g, dtype=np.float64)
    if a64.ndim != 2:
        raise ValueError(f"Expected 2D matrix A, got shape {a64.shape}")
    d_in = a64.shape[1]
    if cn64.shape != (d_in, d_in) or cg64.shape != (d_in, d_in):
        raise ValueError(f"Covariance shapes {cn64.shape}, {cg64.shape} must match ({d_in}, {d_in})")

    # Since M = C_n + s C_g + mu I is symmetric PD:
    # A' = A C_n M^{-1}  <=>  M (A')^T = C_n^T A^T
    m_mat = cn64 + float(s) * cg64 + float(mu) * np.eye(d_in, dtype=np.float64)
    rhs = cn64.T @ a64.T
    a_prime_t = np.linalg.solve(m_mat, rhs)
    return a_prime_t.T.astype(np.float32)


def alter_project_adapters(
    adapters: Mapping[str, np.ndarray],
    cov_new: Mapping[str, np.ndarray],
    cov_gen: Mapping[str, np.ndarray],
    s: float = 10.0,
    mu: float = 1e-4,
) -> Tuple[Dict[str, np.ndarray], List[str]]:
    """Project all eligible procedural/LoRA matrices via ALTER while explicitly excluding protected gates.

    Returns `(projected_adapters, excluded_gate_names)`.
    Protected gates (`TaH2`, `LP-DST`, `SC-CBB`, `Clocked ODE`) are preserved untouched and recorded
    in `excluded_gate_names`.
    """
    projected: Dict[str, np.ndarray] = {}
    excluded_gates: List[str] = []

    for name, mat in adapters.items():
        if is_protected_apex_gate(name):
            excluded_gates.append(name)
            projected[name] = np.array(mat, dtype=np.float32, copy=True)
            continue
        if name not in cov_new or name not in cov_gen:
            raise KeyError(f"Missing C_n / C_g covariances for adapter {name!r}")
        projected[name] = alter_project_matrix(
            mat, cov_new[name], cov_gen[name], s=s, mu=mu, param_name=name
        )
    return projected, excluded_gates


def alter_select_optimal_s(
    A: np.ndarray,
    C_n: np.ndarray,
    C_g: np.ndarray,
    mu: float = 1e-4,
    max_general_forgetting_ratio: float = 0.02,
    s_grid: Sequence[float] = (0.0, 0.5, 1.0, 2.0, 5.0, 10.0, 25.0, 50.0, 100.0, 250.0, 1000.0),
) -> Tuple[float, np.ndarray, Dict[str, float]]:
    """Select smallest `s` in `s_grid` whose general-subspace forgetting energy <= target ratio.

    Forgetting energy on general subspace: `E_g(A') = Tr(A' C_g A'^T)`.
    New-task retention energy:             `E_n(A') = Tr(A' C_n A'^T)`.
    """
    a64 = np.asarray(A, dtype=np.float64)
    cn64 = np.asarray(C_n, dtype=np.float64)
    cg64 = np.asarray(C_g, dtype=np.float64)
    base_g = float(np.trace(a64 @ cg64 @ a64.T)) + 1e-12
    base_n = float(np.trace(a64 @ cn64 @ a64.T)) + 1e-12

    chosen_s = float(s_grid[-1])
    chosen_a = alter_project_matrix(A, C_n, C_g, s=chosen_s, mu=mu)
    chosen_stats = {"s": chosen_s, "forgetting_ratio": 1.0, "retention_ratio": 0.0}

    for s_val in s_grid:
        ap = alter_project_matrix(A, C_n, C_g, s=float(s_val), mu=mu)
        ap64 = ap.astype(np.float64)
        e_g = float(np.trace(ap64 @ cg64 @ ap64.T))
        e_n = float(np.trace(ap64 @ cn64 @ ap64.T))
        fg_ratio = e_g / base_g
        ret_ratio = e_n / base_n
        chosen_s = float(s_val)
        chosen_a = ap
        chosen_stats = {
            "s": chosen_s,
            "forgetting_ratio": fg_ratio,
            "retention_ratio": ret_ratio,
            "base_general_energy": base_g,
            "projected_general_energy": e_g,
        }
        if fg_ratio <= max_general_forgetting_ratio:
            break
    return chosen_s, chosen_a, chosen_stats


def loki_svd_project_matrix(
    delta_W: np.ndarray,
    base_W: np.ndarray,
    null_fraction: float = 0.5,
    energy_threshold: Optional[float] = None,
    soft_taper: float = 0.0,
    param_name: Optional[str] = None,
) -> np.ndarray:
    """LOKI memory-free SVD null-space projection (exact fallback when ALTER `C_g` is unavailable).

    Computes the thin SVD `base_W = U Sigma V^T` in float64 and projects `delta_W`
    exclusively onto the trailing low-singular-value right subspace (plus any exact
    right kernel complement when `rank(base_W) < d_in`), requiring ZERO stored
    guard-activation covariance `C_g`:
      - Hard projection (`soft_taper == 0.0`):
          `delta_W_loki = delta_W (I - V_head V_head^T)`
        guaranteeing `delta_W_loki @ V_head == 0` identically on principal directions.
      - Soft spectral damping (`soft_taper > 0.0`):
          damps each right singular vector `v_i` by `soft_taper / (sigma_i^2 + soft_taper)`
          while leaving exact kernel directions undamped (`weight = 1.0`).
    """
    if param_name is not None and is_protected_apex_gate(param_name):
        raise ProtectedGateError(
            f"LOKI projection forbidden on protected PFR-T-Apex gate {param_name!r} "
            f"(protected: TaH2, LP-DST, SC-CBB, Clocked ODE)"
        )
    dw = np.asarray(delta_W, dtype=np.float64)
    bw = np.asarray(base_W, dtype=np.float64)
    if dw.ndim != 2 or bw.ndim != 2:
        raise ValueError(f"Expected 2D matrices for LOKI SVD projection, got {dw.shape} and {bw.shape}")
    if dw.shape[1] != bw.shape[1]:
        raise ValueError(
            f"Input dimension mismatch for LOKI SVD projection: delta_W cols={dw.shape[1]} != base_W cols={bw.shape[1]}"
        )
    if not (0.0 < float(null_fraction) <= 1.0):
        raise ValueError(f"null_fraction must be in (0, 1], got {null_fraction}")
    if soft_taper < 0.0:
        raise ValueError(f"soft_taper must be >= 0, got {soft_taper}")

    _u, s, vt = np.linalg.svd(bw, full_matrices=False)
    r = int(s.size)
    if r == 0:
        return dw.astype(np.float32)

    if soft_taper > 0.0:
        # Exact spectral Tikhonov attenuation along V rows, preserving kernel (I - V^T V)
        # P_soft = I - sum_i (s_i^2 / (s_i^2 + tau)) v_i v_i^T
        shrink = (s * s) / (s * s + float(soft_taper))
        proj = dw - ((dw @ vt.T) * shrink[np.newaxis, :]) @ vt
        return proj.astype(np.float32)

    if energy_threshold is not None:
        if not (0.0 < float(energy_threshold) <= 1.0):
            raise ValueError(f"energy_threshold must be in (0, 1], got {energy_threshold}")
        energy = s * s
        total_energy = float(np.sum(energy)) + 1e-12
        cum_energy = np.cumsum(energy) / total_energy
        k_head = int(np.searchsorted(cum_energy, float(energy_threshold)) + 1)
        k_head = max(0, min(k_head, r))
    else:
        k_head = int(round((1.0 - float(null_fraction)) * float(r)))
        k_head = max(0, min(k_head, r))

    if k_head == 0:
        return dw.astype(np.float32)
    v_head = vt[:k_head, :].T  # (d_in, k_head) orthonormal columns
    proj = dw - (dw @ v_head) @ v_head.T
    return proj.astype(np.float32)


def alter_or_loki_project_matrix(
    A: np.ndarray,
    base_W: Optional[np.ndarray] = None,
    C_n: Optional[np.ndarray] = None,
    C_g: Optional[np.ndarray] = None,
    s: float = 10.0,
    mu: float = 1e-4,
    null_fraction: float = 0.5,
    energy_threshold: Optional[float] = None,
    soft_taper: float = 0.0,
    param_name: Optional[str] = None,
) -> Tuple[np.ndarray, str]:
    """Use ALTER when `(C_n, C_g)` are available; fall back cleanly to memory-free LOKI SVD when `C_g` is absent."""
    if C_n is not None and C_g is not None:
        return alter_project_matrix(A, C_n, C_g, s=s, mu=mu, param_name=param_name), "ALTER"
    if base_W is None:
        raise ValueError("base_W is required for LOKI SVD fallback when C_g is unavailable")
    return (
        loki_svd_project_matrix(
            A,
            base_W=base_W,
            null_fraction=null_fraction,
            energy_threshold=energy_threshold,
            soft_taper=soft_taper,
            param_name=param_name,
        ),
        "LOKI",
    )


@dataclasses.dataclass
class TaskBankSample:
    """Verified historical task sample stored in the Task-Bank Self-Replay Buffer."""

    task_id: str
    domain: str
    activations: np.ndarray  # (D,) float32
    target: Optional[np.ndarray] = None
    priority: float = 1.0


class TaskBankReplayMixer:
    """Task-Bank Self-Replay Buffer (`10-15%` replay mixer) paired with ALTER/LOKI updates.

    Maintains a domain-stratified buffer of historical task activations and mixes
    a controlled `10-15%` replay fraction into every continual update batch while
    also supplying fresh guard covariances `C_g` for ALTER (falling back to LOKI
    when the bank is empty).
    """

    def __init__(
        self,
        replay_fraction: float = 0.125,
        max_bank_size: int = 4096,
        min_replay_fraction: float = 0.10,
        max_replay_fraction: float = 0.15,
        seed: int = 2026,
    ) -> None:
        if not (float(min_replay_fraction) <= float(replay_fraction) <= float(max_replay_fraction)):
            raise ValueError(
                f"replay_fraction={replay_fraction} must lie in [{min_replay_fraction}, {max_replay_fraction}]"
            )
        self.replay_fraction = float(replay_fraction)
        self.min_replay_fraction = float(min_replay_fraction)
        self.max_replay_fraction = float(max_replay_fraction)
        self.max_bank_size = max(1, int(max_bank_size))
        self._rng = np.random.default_rng(int(seed))
        self._by_domain: Dict[str, List[TaskBankSample]] = collections.defaultdict(list)
        self._total_seen: int = 0

    def __len__(self) -> int:
        return sum(len(v) for v in self._by_domain.values())

    @property
    def domains(self) -> List[str]:
        return sorted(self._by_domain.keys())

    def add_samples(self, samples: Sequence[TaskBankSample]) -> int:
        """Insert samples with domain-balanced bounded capacity."""
        added = 0
        for s in samples:
            self._total_seen += 1
            sample_clean = TaskBankSample(
                task_id=str(s.task_id),
                domain=str(s.domain),
                activations=np.asarray(s.activations, dtype=np.float32).reshape(-1).copy(),
                target=None if s.target is None else np.asarray(s.target, dtype=np.float32).copy(),
                priority=float(s.priority),
            )
            self._by_domain[sample_clean.domain].append(sample_clean)
            added += 1
        self._enforce_capacity()
        return added

    def _enforce_capacity(self) -> None:
        while len(self) > self.max_bank_size:
            # Evict uniformly from the largest domain bucket to preserve domain balance
            largest_dom = max(self._by_domain.keys(), key=lambda d: len(self._by_domain[d]))
            bucket = self._by_domain[largest_dom]
            evict_idx = int(self._rng.integers(0, len(bucket)))
            bucket.pop(evict_idx)
            if not bucket:
                del self._by_domain[largest_dom]

    def sample_replay(self, count: int, seed: Optional[int] = None) -> List[TaskBankSample]:
        """Stratified domain-balanced draw of `count` replay samples."""
        if count <= 0 or len(self) == 0:
            return []
        rng = self._rng if seed is None else np.random.default_rng(int(seed))
        doms = self.domains
        chosen: List[TaskBankSample] = []
        # Round-robin stratified draws across domains
        per_dom_base = count // len(doms)
        rem = count % len(doms)
        order = list(doms)
        rng.shuffle(order)
        for i, dom in enumerate(order):
            k = per_dom_base + (1 if i < rem else 0)
            if k <= 0:
                continue
            bucket = self._by_domain[dom]
            replace = k > len(bucket)
            idxs = rng.choice(len(bucket), size=k, replace=replace)
            for idx in idxs:
                chosen.append(bucket[int(idx)])
        return chosen

    def mix_batch(
        self,
        new_samples: Sequence[TaskBankSample],
        seed: Optional[int] = None,
    ) -> Tuple[List[TaskBankSample], Dict[str, Any]]:
        """Mix `10-15%` banked replay samples with `new_samples` deterministically."""
        new_list = list(new_samples)
        n_new = len(new_list)
        if n_new == 0 or len(self) == 0:
            return new_list, {
                "n_new": n_new,
                "n_replay": 0,
                "actual_replay_ratio": 0.0,
                "replay_domains": [],
            }

        # Choose n_replay such that n_replay / (n_new + n_replay) ~= replay_fraction
        n_replay = max(1, int(round(n_new * self.replay_fraction / (1.0 - self.replay_fraction))))
        # Clamp strictly into [min_replay_fraction, max_replay_fraction] when mathematically feasible
        min_r = int(math.ceil(n_new * self.min_replay_fraction / (1.0 - self.min_replay_fraction)))
        max_r = int(math.floor(n_new * self.max_replay_fraction / (1.0 - self.max_replay_fraction)))
        if max_r >= min_r >= 1:
            n_replay = max(min_r, min(n_replay, max_r))

        replay_samples = self.sample_replay(n_replay, seed=seed)
        mixed = new_list + replay_samples
        rng = self._rng if seed is None else np.random.default_rng(int(seed) + 17)
        perm = rng.permutation(len(mixed))
        shuffled = [mixed[int(i)] for i in perm]
        actual_ratio = float(len(replay_samples)) / float(len(shuffled))
        return shuffled, {
            "n_new": n_new,
            "n_replay": len(replay_samples),
            "total": len(shuffled),
            "actual_replay_ratio": actual_ratio,
            "replay_domains": sorted({s.domain for s in replay_samples}),
        }

    def compute_replay_covariance(self, max_samples: int = 512, seed: Optional[int] = None) -> Optional[np.ndarray]:
        """Estimate guard activation covariance `C_g` directly from the task bank."""
        if len(self) == 0:
            return None
        draws = self.sample_replay(min(len(self), int(max_samples)), seed=seed)
        acts = np.stack([s.activations for s in draws], axis=0)
        return compute_activation_covariance(acts)

    def project_update_with_replay(
        self,
        A: np.ndarray,
        new_activations: np.ndarray,
        base_W: Optional[np.ndarray] = None,
        alter_s: float = 10.0,
        alter_mu: float = 1e-4,
        loki_null_fraction: float = 0.5,
        param_name: Optional[str] = None,
        seed: Optional[int] = None,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Pair the 10-15% replay buffer with ALTER (or automatic LOKI fallback if bank is empty)."""
        c_n = compute_activation_covariance(new_activations)
        c_g = self.compute_replay_covariance(seed=seed)
        proj, method = alter_or_loki_project_matrix(
            A=A,
            base_W=base_W,
            C_n=c_n,
            C_g=c_g,
            s=alter_s,
            mu=alter_mu,
            null_fraction=loki_null_fraction,
            param_name=param_name,
        )
        return proj, {
            "projection_method": method,
            "bank_size": len(self),
            "bank_domains": self.domains,
            "replay_fraction_target": self.replay_fraction,
        }


# ============================================================================
# 3. SkillVec (arXiv:2612.02295, Nov 30, 2026) Composable Skill Vectors
# ============================================================================


@dataclasses.dataclass
class SkillVector:
    """Domain skill delta vector extracted from `(W_finetuned - W_base)`."""

    name: str
    domain: str  # e.g., "math", "code", "retrieval", "planning"
    delta_weights: Dict[str, np.ndarray]
    l2_norm: float
    orthogonalized: bool = False
    metadata: Dict[str, Any] = dataclasses.field(default_factory=dict)


@dataclasses.dataclass(frozen=True)
class PreregisteredComposeControl:
    """Preregistered inference-config controls governing SkillVec subset composition."""

    allowed_domains: Tuple[str, ...] = ("math", "code", "retrieval", "planning")
    max_active_skills: int = 4
    max_total_l2_norm: float = 25.0
    min_scale: float = 0.0
    max_scale: float = 1.5
    require_orthogonal: bool = True
    max_pairwise_cosine: float = 1e-4
    deterministic_seed: int = 2026


class SkillVecRegistry:
    """Composable Skill Vector extraction, orthogonalization, and preregistered merging (arXiv:2612.02295)."""

    STANDARD_DOMAINS: Tuple[str, ...] = ("math", "code", "retrieval", "planning")

    def __init__(self) -> None:
        self._skills: Dict[str, SkillVector] = {}

    def list_skills(self) -> List[str]:
        return sorted(self._skills.keys())

    def get_skill(self, name: str) -> SkillVector:
        if name not in self._skills:
            raise KeyError(f"SkillVector {name!r} not found in SkillVecRegistry")
        return self._skills[name]

    @staticmethod
    def _delta_l2_norm(deltas: Mapping[str, np.ndarray]) -> float:
        sq = 0.0
        for arr in deltas.values():
            a64 = np.asarray(arr, dtype=np.float64)
            sq += float(np.sum(a64 * a64))
        return math.sqrt(sq)

    @staticmethod
    def _flatten_deltas(deltas: Mapping[str, np.ndarray], keys: Sequence[str]) -> np.ndarray:
        parts = [np.asarray(deltas[k], dtype=np.float64).reshape(-1) for k in keys if k in deltas]
        if not parts:
            return np.zeros((0,), dtype=np.float64)
        return np.concatenate(parts, axis=0)

    def extract_skill_vector(
        self,
        name: str,
        domain: str,
        base_weights: Mapping[str, np.ndarray],
        finetuned_weights: Mapping[str, np.ndarray],
        protected_subspaces: Optional[Mapping[str, np.ndarray]] = None,
        protected_mode: str = "rows",
        metadata: Optional[Dict[str, Any]] = None,
    ) -> SkillVector:
        """Extract delta vector `Delta_W = W_ft - W_base`, excluding protected Apex gates & subspaces."""
        deltas: Dict[str, np.ndarray] = {}
        excluded_gates: List[str] = []

        for pname, w_base in base_weights.items():
            if pname not in finetuned_weights:
                continue
            if is_protected_apex_gate(pname):
                excluded_gates.append(pname)
                continue
            dw = (
                np.asarray(finetuned_weights[pname], dtype=np.float64)
                - np.asarray(w_base, dtype=np.float64)
            ).astype(np.float32)
            if protected_subspaces is not None and pname in protected_subspaces:
                dw = project_orthogonal_to_protected_tokens(
                    dw, protected_basis=protected_subspaces[pname], mode=protected_mode
                )
            deltas[pname] = dw

        meta = dict(metadata or {})
        meta["excluded_gates"] = sorted(excluded_gates)
        sv = SkillVector(
            name=str(name),
            domain=str(domain),
            delta_weights=deltas,
            l2_norm=self._delta_l2_norm(deltas),
            orthogonalized=(protected_subspaces is not None),
            metadata=meta,
        )
        self._skills[sv.name] = sv
        return sv

    def orthogonalize_skill(
        self,
        name: str,
        protected_subspaces: Optional[Mapping[str, np.ndarray]] = None,
        sibling_names: Optional[Sequence[str]] = None,
        protected_mode: str = "rows",
        tol: float = 1e-8,
    ) -> SkillVector:
        """Orthogonalize registered skill `name` against protected token subspaces AND sibling skills."""
        sv = self.get_skill(name)
        siblings = (
            [self.get_skill(s) for s in sibling_names if s != name]
            if sibling_names is not None
            else [v for k, v in self._skills.items() if k != name]
        )

        # Step 1: Project every matrix orthogonal to its protected token subspace
        cur: Dict[str, np.ndarray] = {k: np.asarray(v, dtype=np.float64).copy() for k, v in sv.delta_weights.items()}
        if protected_subspaces is not None:
            for pname, mat in list(cur.items()):
                if pname in protected_subspaces:
                    cur[pname] = project_orthogonal_to_protected_tokens(
                        mat, protected_basis=protected_subspaces[pname], mode=protected_mode
                    ).astype(np.float64)

        # Step 2: Modified Gram-Schmidt per parameter against sibling skills (preserving protected orthogonality)
        for pname, mat in list(cur.items()):
            sib_vecs: List[np.ndarray] = []
            for sib in siblings:
                if pname in sib.delta_weights and sib.delta_weights[pname].shape == mat.shape:
                    sib_vecs.append(np.asarray(sib.delta_weights[pname], dtype=np.float64).reshape(-1))
            if sib_vecs:
                q_sib = _orthonormal_basis_f64(np.stack(sib_vecs, axis=1), tol=tol)
                flat = mat.reshape(-1)
                if q_sib.shape[1] > 0:
                    flat = flat - q_sib @ (q_sib.T @ flat)
                mat = flat.reshape(mat.shape)
                # Re-enforce protected orthogonality numerically after Gram-Schmidt
                if protected_subspaces is not None and pname in protected_subspaces:
                    mat = project_orthogonal_to_protected_tokens(
                        mat, protected_basis=protected_subspaces[pname], mode=protected_mode
                    ).astype(np.float64)
                cur[pname] = mat

        updated = SkillVector(
            name=sv.name,
            domain=sv.domain,
            delta_weights={k: v.astype(np.float32) for k, v in cur.items()},
            l2_norm=self._delta_l2_norm(cur),
            orthogonalized=True,
            metadata=dict(sv.metadata),
        )
        self._skills[sv.name] = updated
        return updated

    def compose_skills(
        self,
        base_weights: Mapping[str, np.ndarray],
        skill_names: Sequence[str],
        skill_scales: Optional[Mapping[str, float]] = None,
        control: Optional[PreregisteredComposeControl] = None,
        protected_subspaces: Optional[Mapping[str, np.ndarray]] = None,
        protected_mode: str = "rows",
        orthogonalize_siblings: bool = True,
    ) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
        """Compose a subset of skills under preregistered inference-config controls.

        Enforces domain allowlist, `max_active_skills`, scale bounds, protected-gate
        exclusion, mutual orthogonality across composed skills, and L2 norm budget.
        """
        ctrl = control or PreregisteredComposeControl()
        ordered_names = list(dict.fromkeys(skill_names))
        if len(ordered_names) > ctrl.max_active_skills:
            raise ValueError(
                f"Requested {len(ordered_names)} skills exceeds preregistered max_active_skills={ctrl.max_active_skills}"
            )

        selected: List[SkillVector] = []
        for sname in ordered_names:
            sv = self.get_skill(sname)
            if sv.domain not in ctrl.allowed_domains:
                raise ValueError(
                    f"Skill {sname!r} domain {sv.domain!r} not in preregistered allowed_domains={ctrl.allowed_domains}"
                )
            selected.append(sv)

        scales: Dict[str, float] = {}
        for sv in selected:
            sc = float((skill_scales or {}).get(sv.name, 1.0))
            if not (ctrl.min_scale <= sc <= ctrl.max_scale):
                raise ValueError(
                    f"Skill {sv.name!r} scale={sc} outside preregistered bounds [{ctrl.min_scale}, {ctrl.max_scale}]"
                )
            scales[sv.name] = sc

        # Build working orthogonalized delta set in deterministic order
        work_deltas: Dict[str, Dict[str, np.ndarray]] = {}
        basis_per_param: Dict[str, List[np.ndarray]] = collections.defaultdict(list)
        all_param_keys: List[str] = sorted(
            {k for sv in selected for k in sv.delta_weights.keys() if k in base_weights and not is_protected_apex_gate(k)}
        )

        for sv in selected:
            w_map: Dict[str, np.ndarray] = {}
            for pname in all_param_keys:
                if pname not in sv.delta_weights:
                    continue
                mat = np.asarray(sv.delta_weights[pname], dtype=np.float64).copy()
                if protected_subspaces is not None and pname in protected_subspaces:
                    mat = project_orthogonal_to_protected_tokens(
                        mat, protected_basis=protected_subspaces[pname], mode=protected_mode
                    ).astype(np.float64)
                if orthogonalize_siblings and basis_per_param[pname]:
                    q_prev = _orthonormal_basis_f64(np.stack(basis_per_param[pname], axis=1), tol=1e-10)
                    flat = mat.reshape(-1)
                    if q_prev.shape[1] > 0:
                        flat = flat - q_prev @ (q_prev.T @ flat)
                    mat = flat.reshape(mat.shape)
                    if protected_subspaces is not None and pname in protected_subspaces:
                        mat = project_orthogonal_to_protected_tokens(
                            mat, protected_basis=protected_subspaces[pname], mode=protected_mode
                        ).astype(np.float64)
                nrm = float(np.linalg.norm(mat))
                if nrm > 1e-12:
                    basis_per_param[pname].append((mat / nrm).reshape(-1))
                w_map[pname] = mat
            work_deltas[sv.name] = w_map

        # Audit pairwise cosine orthogonality across selected skills
        max_pair_cos = 0.0
        for i in range(len(selected)):
            vi = self._flatten_deltas(work_deltas[selected[i].name], all_param_keys)
            ni = float(np.linalg.norm(vi))
            for j in range(i + 1, len(selected)):
                vj = self._flatten_deltas(work_deltas[selected[j].name], all_param_keys)
                nj = float(np.linalg.norm(vj))
                if ni > 1e-12 and nj > 1e-12:
                    cos = abs(float(np.dot(vi, vj)) / (ni * nj))
                    max_pair_cos = max(max_pair_cos, cos)

        if ctrl.require_orthogonal and max_pair_cos > ctrl.max_pairwise_cosine:
            raise ValueError(
                f"Composed skills violated orthogonality control: max_pairwise_cosine={max_pair_cos:.3e} "
                f"> {ctrl.max_pairwise_cosine:.3e}"
            )

        # Combine weighted deltas and enforce preregistered L2 norm budget
        total_delta: Dict[str, np.ndarray] = {
            pname: np.zeros_like(base_weights[pname], dtype=np.float64) for pname in all_param_keys
        }
        for sv in selected:
            sc = scales[sv.name]
            for pname, mat in work_deltas[sv.name].items():
                total_delta[pname] += sc * mat

        total_norm = self._delta_l2_norm(total_delta)
        norm_scale = 1.0
        if total_norm > ctrl.max_total_l2_norm and total_norm > 1e-12:
            norm_scale = ctrl.max_total_l2_norm / total_norm
            for pname in total_delta:
                total_delta[pname] *= norm_scale
            total_norm = ctrl.max_total_l2_norm

        composed: Dict[str, np.ndarray] = {}
        max_prot_leak = 0.0
        for pname, w_base in base_weights.items():
            if pname in total_delta and not is_protected_apex_gate(pname):
                dw = total_delta[pname]
                if protected_subspaces is not None and pname in protected_subspaces:
                    q = _orthonormal_basis_f64(np.asarray(protected_subspaces[pname], dtype=np.float64))
                    if q.shape[1] > 0:
                        leak = float(np.linalg.norm(dw @ q)) if protected_mode == "rows" else float(np.linalg.norm(q.T @ dw))
                        max_prot_leak = max(max_prot_leak, leak)
                composed[pname] = (np.asarray(w_base, dtype=np.float64) + dw).astype(np.float32)
            else:
                composed[pname] = np.array(w_base, dtype=np.float32, copy=True)

        report = {
            "skills_composed": [sv.name for sv in selected],
            "domains": [sv.domain for sv in selected],
            "scales": scales,
            "max_pairwise_cosine": float(max_pair_cos),
            "max_protected_leakage": float(max_prot_leak),
            "total_delta_l2_norm": float(total_norm),
            "norm_budget_scale": float(norm_scale),
            "preregistered_seed": ctrl.deterministic_seed,
        }
        return composed, report


# ============================================================================
# 4. TF-IDF Plain-SGD Sparse Memory Finetuning (arXiv:2510.15103)
# ============================================================================


def _load_bg_df_fallback(path: Union[str, Path]) -> Dict[str, Any]:
    """Read `bg_df.bin` using `atlas_v2.read_bg_df_binary` or standalone fallback."""
    if read_bg_df_binary is not None:
        return read_bg_df_binary(path)
    p = Path(path)
    raw = np.memmap(p, dtype=np.uint8, mode="r")
    magic, n_shards, total_buckets, total_slots, total_docs, slot_df_off = struct.unpack(
        "<8sIIQQQ", bytes(raw[:40])
    )
    if magic != BG_DF_MAGIC:
        raise ValueError(f"Invalid bg_df magic {magic!r}")
    bucket_df = np.frombuffer(raw, dtype="<u2", count=int(total_buckets), offset=64)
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


class TfidfSparseMemoryUpdater:
    """TF-IDF Plain-SGD Sparse Memory Finetuner (arXiv:2510.15103).

    Reads `bg_df.bin` background document-frequency counts (`u16`), selects ONLY
    the top-`t` highest TF-IDF Atlas/CRLEM slots in a batch, and updates ONLY
    those slots using strictly plain SGD (ZERO AdamW momentum, ZERO moment state).
    """

    has_momentum_state: bool = False  # Contract invariant: strictly zero AdamW momentum

    def __init__(
        self,
        bg_df_path: Optional[Union[str, Path]] = None,
        df_counts: Optional[np.ndarray] = None,
        total_docs: int = 10_000,
        use_slot_df: bool = True,
    ) -> None:
        if bg_df_path is not None:
            loaded = _load_bg_df_fallback(bg_df_path)
            self.total_docs = int(loaded["total_docs"])
            if use_slot_df and loaded["slot_df"] is not None:
                self.df_counts = np.array(loaded["slot_df"], dtype=np.uint32)
            else:
                self.df_counts = np.array(loaded["bucket_df"], dtype=np.uint32)
        elif df_counts is not None:
            self.df_counts = np.asarray(df_counts, dtype=np.uint32).copy()
            self.total_docs = int(total_docs)
        else:
            raise ValueError("Provide either bg_df_path or df_counts")

    def compute_tfidf_scores(self, accessed_slot_ids: Sequence[int]) -> Dict[int, float]:
        """Compute `tfidf(k) = tf_batch(k) * (log((N_bg + 1) / (df(k) + 1)) + 1)`."""
        tf_counter = collections.Counter(int(s) for s in accessed_slot_ids)
        n_bg = float(self.total_docs)
        scores: Dict[int, float] = {}
        n_df = int(self.df_counts.size)
        for slot_id, tf in tf_counter.items():
            df = float(self.df_counts[slot_id]) if 0 <= slot_id < n_df else 0.0
            idf = math.log((n_bg + 1.0) / (df + 1.0)) + 1.0
            scores[slot_id] = float(tf) * idf
        return scores

    def select_top_t_slots(self, accessed_slot_ids: Sequence[int], top_t: int) -> List[Tuple[int, float]]:
        """Select top-`t` highest TF-IDF slots (filtering out high-DF shared background slots)."""
        scores = self.compute_tfidf_scores(accessed_slot_ids)
        ranked = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))
        return ranked[: max(0, int(top_t))]

    def apply_plain_sgd_update(
        self,
        slot_values: np.ndarray,
        slot_grads: Mapping[int, np.ndarray],
        accessed_slot_ids: Sequence[int],
        top_t: int,
        lr: float = 0.05,
    ) -> Dict[str, Any]:
        """In-place plain SGD update (`v[k] -= lr * g[k]`) strictly on top-`t` TF-IDF slots.

        Zero momentum buffers, zero weight decay, zero mutation to non-selected slots.
        """
        assert self.has_momentum_state is False
        selected = self.select_top_t_slots(accessed_slot_ids, top_t=top_t)
        updated_ids: List[int] = []
        total_step_norm = 0.0
        for slot_id, _score in selected:
            if slot_id not in slot_grads:
                continue
            g = np.asarray(slot_grads[slot_id], dtype=np.float32)
            step = np.float32(lr) * g
            slot_values[slot_id] = slot_values[slot_id] - step
            updated_ids.append(slot_id)
            total_step_norm += float(np.linalg.norm(step))
        return {
            "updated_slots": updated_ids,
            "num_updated": len(updated_ids),
            "top_t": int(top_t),
            "lr": float(lr),
            "total_step_l2": total_step_norm,
            "optimizer": "plain_sgd_zero_momentum",
        }


# ============================================================================
# 5. MIT SEAL-lite + Per-Shard Cached Microfitting + UUE-L + Phase-Mask SEAL
# ============================================================================


class EditKind(str, Enum):
    FACTUAL = "factual"
    PROCEDURAL = "procedural"
    RETRACT = "retract"


@dataclasses.dataclass
class MicrofitAdapterPair:
    """Rank-r LoRA micro-adapter `(A_prime, B)` where `delta_W = B @ A_prime`."""

    name: str
    A: np.ndarray  # (rank, d_in) float32 — ALTER projected!
    B: np.ndarray  # (d_out, rank) float32


def save_shard_microfit(
    out_path: Union[str, Path],
    shard_id: int,
    adapters: Sequence[MicrofitAdapterPair],
    alter_s: float,
    alter_mu: float,
    excluded_gates: Sequence[str] = (),
) -> Dict[str, Any]:
    """Save ALTER-projected per-shard rank-8 micro-adapters to 64B-aligned `shard_XXXX.mfit.bin`."""
    descriptors: List[Dict[str, Any]] = []
    blobs: List[bytes] = []
    cur_off = 0

    for pair in adapters:
        if is_protected_apex_gate(pair.name):
            raise ProtectedGateError(f"Refusing to serialize protected gate {pair.name!r} into microfit")
        a_arr = np.ascontiguousarray(pair.A, dtype="<f4")
        b_arr = np.ascontiguousarray(pair.B, dtype="<f4")
        if a_arr.ndim != 2 or b_arr.ndim != 2 or a_arr.shape[0] != b_arr.shape[1]:
            raise ValueError(f"Incompatible LoRA shapes for {pair.name!r}: A={a_arr.shape}, B={b_arr.shape}")

        a_bytes = a_arr.tobytes()
        off_a = cur_off
        cur_off = align_up_64(cur_off + len(a_bytes))

        b_bytes = b_arr.tobytes()
        off_b = cur_off
        cur_off = align_up_64(cur_off + len(b_bytes))

        descriptors.append(
            {
                "name": pair.name,
                "rank": int(a_arr.shape[0]),
                "shape_A": list(a_arr.shape),
                "shape_B": list(b_arr.shape),
                "offset_A": off_a,
                "nbytes_A": len(a_bytes),
                "offset_B": off_b,
                "nbytes_B": len(b_bytes),
            }
        )
        blobs.append(a_bytes)
        blobs.append(b_bytes)

    header = {
        "format_version": 2,
        "shard_id": int(shard_id),
        "maintainer": "l4rp7",
        "alter_s": float(alter_s),
        "alter_mu": float(alter_mu),
        "excluded_gates": list(excluded_gates),
        "adapters": descriptors,
    }
    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    payload_start = align_up_64(MFIT_PREAMBLE_SIZE + len(hdr_bytes))

    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    hasher = hashlib.sha256()

    def _w(fh, data: bytes) -> None:
        fh.write(data)
        hasher.update(data)

    with open(tmp, "wb") as fh:
        _w(fh, struct.pack("<8sQ", MFIT_MAGIC, len(hdr_bytes)))
        _w(fh, hdr_bytes)
        pad = payload_start - (MFIT_PREAMBLE_SIZE + len(hdr_bytes))
        if pad > 0:
            _w(fh, b"\x00" * pad)

        rel = 0
        for blob in blobs:
            _w(fh, blob)
            rel += len(blob)
            nxt = align_up_64(rel)
            if nxt > rel:
                _w(fh, b"\x00" * (nxt - rel))
                rel = nxt
        fh.flush()
        os.fsync(fh.fileno())

    size = tmp.stat().st_size
    os.replace(tmp, p)
    return {
        "path": str(p),
        "shard_id": int(shard_id),
        "n_adapters": len(descriptors),
        "file_bytes": size,
        "sha256": hasher.hexdigest(),
    }


def load_shard_microfit(path: Union[str, Path]) -> Tuple[Dict[str, Any], Dict[str, MicrofitAdapterPair]]:
    """Load `shard_XXXX.mfit.bin` into `(header_dict, {name: MicrofitAdapterPair})`."""
    p = Path(path)
    with open(p, "rb") as fh:
        pre = fh.read(MFIT_PREAMBLE_SIZE)
        if len(pre) != MFIT_PREAMBLE_SIZE:
            raise ValueError("Truncated mfit preamble")
        magic, hdr_len = struct.unpack("<8sQ", pre)
        if magic != MFIT_MAGIC:
            raise ValueError(f"Invalid mfit magic {magic!r}, expected {MFIT_MAGIC!r}")
        header = json.loads(fh.read(hdr_len).decode("utf-8"))
        payload_start = align_up_64(MFIT_PREAMBLE_SIZE + hdr_len)
        out: Dict[str, MicrofitAdapterPair] = {}
        for d in header["adapters"]:
            fh.seek(payload_start + int(d["offset_A"]))
            a_arr = np.frombuffer(fh.read(int(d["nbytes_A"])), dtype="<f4").reshape(tuple(d["shape_A"])).copy()
            fh.seek(payload_start + int(d["offset_B"]))
            b_arr = np.frombuffer(fh.read(int(d["nbytes_B"])), dtype="<f4").reshape(tuple(d["shape_B"])).copy()
            out[str(d["name"])] = MicrofitAdapterPair(name=str(d["name"]), A=a_arr, B=b_arr)
    return header, out


class MicrofitShardCache:
    """Bounded LRU cache for per-shard `shard_XXXX.mfit.bin` rank-8 micro-adapters."""

    def __init__(self, cache_dir: Union[str, Path], max_shards_in_ram: int = 8) -> None:
        self.cache_dir = Path(cache_dir)
        self.max_shards_in_ram = max(1, int(max_shards_in_ram))
        self._lru: "collections.OrderedDict[int, Dict[str, MicrofitAdapterPair]]" = collections.OrderedDict()

    def shard_path(self, shard_id: int) -> Path:
        return self.cache_dir / f"shard_{int(shard_id):04d}.mfit.bin"

    def put_and_save(
        self,
        shard_id: int,
        adapters: Sequence[MicrofitAdapterPair],
        alter_s: float,
        alter_mu: float,
        excluded_gates: Sequence[str] = (),
    ) -> Dict[str, Any]:
        info = save_shard_microfit(
            self.shard_path(shard_id),
            shard_id=shard_id,
            adapters=adapters,
            alter_s=alter_s,
            alter_mu=alter_mu,
            excluded_gates=excluded_gates,
        )
        self._lru[int(shard_id)] = {a.name: a for a in adapters}
        self._lru.move_to_end(int(shard_id))
        while len(self._lru) > self.max_shards_in_ram:
            self._lru.popitem(last=False)
        return info

    def get(self, shard_id: int) -> Optional[Dict[str, MicrofitAdapterPair]]:
        sid = int(shard_id)
        if sid in self._lru:
            self._lru.move_to_end(sid)
            return self._lru[sid]
        p = self.shard_path(sid)
        if not p.is_file():
            return None
        _hdr, loaded = load_shard_microfit(p)
        self._lru[sid] = loaded
        self._lru.move_to_end(sid)
        while len(self._lru) > self.max_shards_in_ram:
            self._lru.popitem(last=False)
        return loaded


def retract_fact_antipodal(
    overlay: Any,
    key: np.ndarray,
    stale_static_value: np.ndarray,
    fact_id: str = "",
) -> Dict[str, Any]:
    """UUE-L Antipodal Fact Retraction helper (arXiv:2611.17864).

    Injects an exact antipodal `-stale_static_value` record into the CRLEM-v2 episodic overlay so
    read-only `.tfat-v2` mmap shards stay untouched while the stale fact cancels to exact zero.
    """
    rec_idx = overlay.retract_antipodal(
        key=np.asarray(key, dtype=np.uint8).reshape(KEY_BYTES),
        stale_static_value=np.asarray(stale_static_value, dtype=np.float32),
        confidence=1.0,
        fact_id=fact_id,
    )
    return {
        "mode": "AntipodalRetract",
        "record_idx": int(rec_idx),
        "fact_id": fact_id,
        "canceled_l2_norm": float(np.linalg.norm(stale_static_value)),
    }


class SealLiteRouter:
    """MIT SEAL-lite Continual Self-Edit Router (arXiv:2506.10943 + arXiv:2611.20258).

    Routes:
      - `EditKind.FACTUAL`    -> TF-IDF Plain-SGD Sparse CRLEM/Atlas update
      - `EditKind.PROCEDURAL` -> ALTER-projected rank-8 per-shard `shard_XXXX.mfit.bin`
      - `EditKind.RETRACT`    -> UUE-L Antipodal Fact Retraction in CRLEM-v2 overlay
    """

    def __init__(
        self,
        microfit_cache: MicrofitShardCache,
        tfidf_updater: Optional[TfidfSparseMemoryUpdater] = None,
        overlay: Optional[Any] = None,
        default_rank: int = 8,
    ) -> None:
        self.microfit_cache = microfit_cache
        self.tfidf_updater = tfidf_updater
        self.overlay = overlay
        self.default_rank = int(default_rank)

    def apply_procedural_self_edit(
        self,
        shard_id: int,
        raw_adapters: Mapping[str, Tuple[np.ndarray, np.ndarray]],
        cov_new: Mapping[str, np.ndarray],
        cov_gen: Mapping[str, np.ndarray],
        alter_s: float = 25.0,
        alter_mu: float = 1e-4,
    ) -> Dict[str, Any]:
        """Project procedural rank-8 LoRA adapters `(A, B)` via ALTER, excluding protected gates, & save."""
        pairs: List[MicrofitAdapterPair] = []
        excluded_gates: List[str] = []

        for name, (a_mat, b_mat) in raw_adapters.items():
            if is_protected_apex_gate(name):
                excluded_gates.append(name)
                continue
            a_arr = np.asarray(a_mat, dtype=np.float32)
            b_arr = np.asarray(b_mat, dtype=np.float32)
            if a_arr.shape[0] != self.default_rank or b_arr.shape[1] != self.default_rank:
                raise ValueError(
                    f"Per-shard microfit requires rank={self.default_rank}, "
                    f"got A={a_arr.shape}, B={b_arr.shape} on {name!r}"
                )
            a_proj = alter_project_matrix(
                a_arr, cov_new[name], cov_gen[name], s=alter_s, mu=alter_mu, param_name=name
            )
            pairs.append(MicrofitAdapterPair(name=name, A=a_proj, B=b_arr))

        save_info = self.microfit_cache.put_and_save(
            shard_id=shard_id,
            adapters=pairs,
            alter_s=alter_s,
            alter_mu=alter_mu,
            excluded_gates=excluded_gates,
        )
        return {
            "route": EditKind.PROCEDURAL.value,
            "shard_id": int(shard_id),
            "excluded_gates": excluded_gates,
            "save_info": save_info,
        }

    def apply_factual_self_edit(
        self,
        slot_values: np.ndarray,
        slot_grads: Mapping[int, np.ndarray],
        accessed_slot_ids: Sequence[int],
        top_t: int = 4,
        lr: float = 0.05,
        episodic_key: Optional[np.ndarray] = None,
        episodic_value: Optional[np.ndarray] = None,
        fact_id: str = "",
    ) -> Dict[str, Any]:
        """Route factual self-edit to TF-IDF Plain-SGD sparse memory + optional CRLEM-v2 override."""
        if self.tfidf_updater is None:
            raise RuntimeError("SealLiteRouter requires tfidf_updater for factual self-edits")
        sgd_info = self.tfidf_updater.apply_plain_sgd_update(
            slot_values=slot_values,
            slot_grads=slot_grads,
            accessed_slot_ids=accessed_slot_ids,
            top_t=top_t,
            lr=lr,
        )
        override_idx = None
        if self.overlay is not None and episodic_key is not None and episodic_value is not None:
            override_idx = self.overlay.upsert(episodic_key, episodic_value, confidence=1.0, fact_id=fact_id)
        return {
            "route": EditKind.FACTUAL.value,
            "sgd_info": sgd_info,
            "episodic_record_idx": override_idx,
        }

    def apply_retraction(
        self,
        key: np.ndarray,
        stale_static_value: np.ndarray,
        fact_id: str = "",
    ) -> Dict[str, Any]:
        """Route fact retraction to UUE-L AntipodalRetract."""
        if self.overlay is None:
            raise RuntimeError("SealLiteRouter requires CRLEM-v2 overlay for UUE-L retraction")
        return {
            "route": EditKind.RETRACT.value,
            "retract_info": retract_fact_antipodal(self.overlay, key, stale_static_value, fact_id=fact_id),
        }


# ============================================================================
# 6. Phase-Mask SEAL (arXiv:2506.10943 + SC-CBB 1-Bit Phase Masks + CRLEM-v2)
# ============================================================================


def pack_sign_mask_1bit(signs: np.ndarray) -> bytes:
    """Pack 1D sign vector in `{-1, +1}` into LSB-first `BIT1` bytes (`1` = `-1.0`, `0` = `+1.0`)."""
    s = np.asarray(signs, dtype=np.float32).reshape(-1)
    bits = (s < 0.0).astype(np.uint8)
    return np.packbits(bits, bitorder="little").tobytes()


def unpack_sign_mask_1bit(payload: bytes, dim: int) -> np.ndarray:
    """Unpack LSB-first `BIT1` bytes into float32 sign vector of length `dim` in `{-1.0, +1.0}`."""
    raw = np.frombuffer(payload, dtype=np.uint8)
    bits = np.unpackbits(raw, bitorder="little")[: int(dim)]
    return np.where(bits == 1, -1.0, 1.0).astype(np.float32)


@dataclasses.dataclass(frozen=True)
class PackedPhaseMask:
    """KB-sized 1-bit `SC-CBB` input/output phase sign-mask for a frozen ternary layer."""

    task_id: str
    layer_name: str
    d_out: int
    d_in: int
    s_in_packed: bytes
    s_out_packed: bytes
    loss_before: float
    loss_after: float

    @property
    def nbytes(self) -> int:
        return len(self.s_in_packed) + len(self.s_out_packed)


class PhaseMaskSealEditor:
    """Phase-Mask SEAL (`arXiv:2506.10943` + `SC-CBB`) — 0%-Forgetting Continual Self-Improvement.

    Freezes base ternary weights `W in {-1, 0, +1}` at 100% bit-exact immutability
    (`writeable=False` + SHA-256 verification) and restricts MIT SEAL self-edits
    exclusively to KB-sized 1-bit `SC-CBB` Phase Sign-Masks `(s_in, s_out)` plus
    `CRLEM-v2` episodic slots.
    """

    def __init__(
        self,
        base_ternary_weights: Mapping[str, np.ndarray],
        row_scales: Optional[Mapping[str, np.ndarray]] = None,
        overlay: Optional[Any] = None,
    ) -> None:
        self._frozen_weights: Dict[str, np.ndarray] = {}
        self._row_scales: Dict[str, np.ndarray] = {}
        self._base_hashes: Dict[str, str] = {}
        self.overlay = overlay
        self._masks: Dict[Tuple[str, str], PackedPhaseMask] = {}

        for name, w in base_ternary_weights.items():
            w_arr = np.ascontiguousarray(w, dtype=np.int8).copy()
            if w_arr.ndim != 2:
                raise ValueError(f"Expected 2D ternary weight for {name!r}, got {w_arr.shape}")
            uniq = set(int(x) for x in np.unique(w_arr))
            if not uniq.issubset({-1, 0, 1}):
                raise ValueError(f"Base weight {name!r} is not pure ternary {{-1,0,+1}}: found {sorted(uniq)}")
            w_arr.flags.writeable = False
            self._frozen_weights[name] = w_arr
            self._base_hashes[name] = hashlib.sha256(w_arr.tobytes()).hexdigest()

            if row_scales is not None and name in row_scales:
                sc = np.ascontiguousarray(row_scales[name], dtype=np.float32).reshape(w_arr.shape[0]).copy()
            else:
                sc = np.ones((w_arr.shape[0],), dtype=np.float32)
            sc.flags.writeable = False
            self._row_scales[name] = sc

    @property
    def frozen_weights(self) -> Mapping[str, np.ndarray]:
        return self._frozen_weights

    def verify_base_immutability(self) -> Dict[str, Any]:
        """Verify every frozen ternary base weight matches its initial SHA-256 bit-for-bit."""
        mismatches: List[str] = []
        writable_leaks: List[str] = []
        for name, w_arr in self._frozen_weights.items():
            digest = hashlib.sha256(w_arr.tobytes()).hexdigest()
            if digest != self._base_hashes[name]:
                mismatches.append(name)
            if w_arr.flags.writeable:
                writable_leaks.append(name)
        return {
            "is_immutable": (len(mismatches) == 0 and len(writable_leaks) == 0),
            "layers_verified": len(self._frozen_weights),
            "hash_mismatches": mismatches,
            "writable_leaks": writable_leaks,
        }

    def forward(
        self,
        layer_name: str,
        x_in: np.ndarray,
        task_id: Optional[str] = None,
        episodic_key: Optional[np.ndarray] = None,
        static_min_hamming: int = 64,
    ) -> np.ndarray:
        """Run immutable ternary matmul with optional 1-bit `SC-CBB` phase conjugation + `CRLEM-v2` slot."""
        w_f32 = self._frozen_weights[layer_name].astype(np.float32)
        scale = self._row_scales[layer_name]
        x = np.asarray(x_in, dtype=np.float32)
        was_1d = x.ndim == 1
        if was_1d:
            x = x[np.newaxis, :]

        key = (str(task_id), layer_name) if task_id is not None else None
        if key is not None and key in self._masks:
            pm = self._masks[key]
            s_in = unpack_sign_mask_1bit(pm.s_in_packed, pm.d_in)
            s_out = unpack_sign_mask_1bit(pm.s_out_packed, pm.d_out)
            y = ((x * s_in[np.newaxis, :]) @ w_f32.T) * (scale * s_out)[np.newaxis, :]
        else:
            y = (x @ w_f32.T) * scale[np.newaxis, :]

        if self.overlay is not None and episodic_key is not None:
            k_arr = np.asarray(episodic_key, dtype=np.uint8).reshape(KEY_BYTES)
            # Blend episodic residual when output dimension matches overlay val_dim
            if y.shape[-1] == getattr(self.overlay, "val_dim", -1):
                arb = self.overlay.arbitrate(
                    k_arr,
                    np.zeros((y.shape[-1],), dtype=np.float32),
                    static_min_hamming=static_min_hamming,
                )
                y = y + np.asarray(arb.value, dtype=np.float32)[np.newaxis, :]

        return y[0] if was_1d else y

    def fit_phase_mask_self_edit(
        self,
        task_id: str,
        layer_name: str,
        x_in: np.ndarray,
        y_target: np.ndarray,
        max_sweeps: int = 4,
        episodic_facts: Optional[Sequence[Tuple[np.ndarray, np.ndarray, str]]] = None,
        protected_basis: Optional[Union[np.ndarray, Tuple[Optional[np.ndarray], Optional[np.ndarray]]]] = None,
        protected_mode: str = "rows",
    ) -> Dict[str, Any]:
        """Fit KB-sized 1-bit `SC-CBB` phase sign-masks `(s_in, s_out)` without mutating frozen base `W`.

        Precomputes the sweep-invariant Gram matrix `Q = (X^T X) * (W_eff^T W_eff)` and
        cross-moment `XTY = X^T Y_tgt` once (`W_s^T W_s == W_eff^T W_eff` for any sign vector
        `s_out in {-1, +1}^{d_out}`), turning each coordinate flip into an O(d_in) vector update
        algebraically identical to exact Frobenius coordinate descent. Optionally audits
        protected-token subspace leakage on the induced effective weight delta `delta_W`.
        """
        if layer_name not in self._frozen_weights:
            raise KeyError(f"Unknown frozen layer {layer_name!r}")

        w_eff = (self._frozen_weights[layer_name].astype(np.float64)) * self._row_scales[layer_name].astype(np.float64)[:, np.newaxis]
        x = np.asarray(x_in, dtype=np.float64)
        y_tgt = np.asarray(y_target, dtype=np.float64)
        if x.ndim == 1:
            x = x[np.newaxis, :]
            y_tgt = y_tgt[np.newaxis, :]
        d_out, d_in = w_eff.shape
        if x.shape[1] != d_in or y_tgt.shape != (x.shape[0], d_out):
            raise ValueError(f"Shape mismatch: X={x.shape}, Y={y_tgt.shape}, W=({d_out}, {d_in})")

        s_in = np.ones(d_in, dtype=np.float64)
        s_out = np.ones(d_out, dtype=np.float64)

        y_base = x @ w_eff.T
        loss_before = float(np.mean((y_base - y_tgt) ** 2))

        # Precompute invariant quadratic Gram Q and linear cross-moment XTY ONCE
        xtx = x.T @ x                    # (d_in, d_in)
        wtw = w_eff.T @ w_eff            # (d_in, d_in), invariant under any s_out in {-1, +1}
        q_gram = xtx * wtw               # (d_in, d_in) Hadamard product
        q_diag = np.diag(q_gram)         # (d_in,)
        xty = x.T @ y_tgt                # (d_in, d_out)
        w_xty_t = w_eff * xty.T          # (d_out, d_in)

        for _sweep in range(max(1, int(max_sweeps))):
            # 1. Exact closed-form optimal output phase signs `s_out in {-1, +1}` in O(d_out * d_in)
            dots_out = w_xty_t @ s_in
            s_out = np.where(dots_out >= 0.0, 1.0, -1.0)

            # 2. Exact coordinate sign descent on `s_in in {-1, +1}` via precomputed Q and b
            b = s_out @ w_xty_t          # (d_in,) == sum_i s_out[i] * w_eff[i, j] * xty[j, i]
            grad_h = q_gram @ s_in - b   # half-gradient of ||(X*s_in)W_s^T - Y||_F^2
            flipped_any = False
            for j in range(d_in):
                qjj = float(q_diag[j])
                if qjj <= 1e-18:
                    continue
                delta_loss = 4.0 * qjj - 4.0 * s_in[j] * float(grad_h[j])
                if delta_loss < -1e-12:
                    delta_s = -2.0 * s_in[j]
                    s_in[j] = -s_in[j]
                    grad_h += delta_s * q_gram[:, j]
                    flipped_any = True

            # Re-solve exact s_out after s_in sweep
            dots_out = w_xty_t @ s_in
            s_out = np.where(dots_out >= 0.0, 1.0, -1.0)
            if not flipped_any:
                break

        y_after = ((x * s_in[np.newaxis, :]) @ w_eff.T) * s_out[np.newaxis, :]
        loss_after = float(np.mean((y_after - y_tgt) ** 2))

        protected_leakage_norm = 0.0
        if protected_basis is not None:
            w_masked = (w_eff * s_out[:, np.newaxis]) * s_in[np.newaxis, :]
            dw = w_masked - w_eff
            if protected_mode == "rows":
                q_p = _orthonormal_basis_f64(np.asarray(protected_basis, dtype=np.float64))
                protected_leakage_norm = float(np.linalg.norm(dw @ q_p)) if q_p.shape[1] > 0 else 0.0
            elif protected_mode == "cols":
                q_p = _orthonormal_basis_f64(np.asarray(protected_basis, dtype=np.float64))
                protected_leakage_norm = float(np.linalg.norm(q_p.T @ dw)) if q_p.shape[1] > 0 else 0.0
            elif protected_mode == "both":
                b_out, b_in = protected_basis if isinstance(protected_basis, tuple) else (protected_basis, protected_basis)
                if b_out is not None:
                    qo = _orthonormal_basis_f64(np.asarray(b_out, dtype=np.float64))
                    if qo.shape[1] > 0:
                        protected_leakage_norm = max(protected_leakage_norm, float(np.linalg.norm(qo.T @ dw)))
                if b_in is not None:
                    qi = _orthonormal_basis_f64(np.asarray(b_in, dtype=np.float64))
                    if qi.shape[1] > 0:
                        protected_leakage_norm = max(protected_leakage_norm, float(np.linalg.norm(dw @ qi)))
            else:
                raise ValueError(f"Unsupported protected_mode={protected_mode!r}")

        pm = PackedPhaseMask(
            task_id=str(task_id),
            layer_name=layer_name,
            d_out=d_out,
            d_in=d_in,
            s_in_packed=pack_sign_mask_1bit(s_in),
            s_out_packed=pack_sign_mask_1bit(s_out),
            loss_before=loss_before,
            loss_after=loss_after,
        )
        self._masks[(str(task_id), layer_name)] = pm

        episodic_written = 0
        if episodic_facts and self.overlay is not None:
            for k_bytes, v_vec, fid in episodic_facts:
                self.overlay.upsert(
                    np.asarray(k_bytes, dtype=np.uint8).reshape(KEY_BYTES),
                    np.asarray(v_vec, dtype=np.float32),
                    confidence=1.0,
                    fact_id=str(fid),
                )
                episodic_written += 1

        imm = self.verify_base_immutability()
        assert imm["is_immutable"] is True, f"PhaseMaskSealEditor violated base immutability: {imm}"
        return {
            "task_id": str(task_id),
            "layer_name": layer_name,
            "mask_bytes": pm.nbytes,
            "loss_before": loss_before,
            "loss_after": loss_after,
            "loss_reduction_pct": (1.0 - loss_after / (loss_before + 1e-12)) * 100.0,
            "episodic_slots_written": episodic_written,
            "base_immutable": imm["is_immutable"],
            "protected_leakage_norm": protected_leakage_norm,
        }

    def footprint_report(self) -> Dict[str, Any]:
        """Report exact 1-bit packed phase-mask bytes vs frozen base ternary bytes."""
        mask_bytes = sum(pm.nbytes for pm in self._masks.values())
        base_int8_bytes = sum(w.nbytes for w in self._frozen_weights.values())
        base_2bit_bytes = sum((w.size + 3) // 4 for w in self._frozen_weights.values())
        return {
            "num_phase_masks": len(self._masks),
            "total_mask_bytes": int(mask_bytes),
            "total_mask_kb": round(mask_bytes / 1024.0, 4),
            "frozen_base_int8_bytes": int(base_int8_bytes),
            "frozen_base_2bit_bytes": int(base_2bit_bytes),
            "mask_to_base_2bit_ratio": float(mask_bytes) / float(max(1, base_2bit_bytes)),
        }


# ============================================================================
# Comprehensive Self-Tests
# ============================================================================


def run_self_test() -> Dict[str, Any]:
    """Verify ALTER, LOKI, TaskBankReplayMixer, MIT WSP + Sandbox/Trigger Gate,
    LoopedWSP 16-Slot L1 Register File, SkillVec, TF-IDF SGD, SEAL-lite, and Phase-Mask SEAL."""
    t0 = time.perf_counter()
    rng = np.random.default_rng(2026)

    # ------------------------------------------------------------------
    # Test 1: ALTER closed-form soft-null-space forgetting reduction + protected gate exclusion
    # ------------------------------------------------------------------
    d_in, d_out, rank = 64, 32, 8
    u_orth, _ = np.linalg.qr(rng.standard_normal((d_in, 40)))
    basis_gen = u_orth[:, :20]     # general knowledge subspace
    basis_new = u_orth[:, 14:34]   # new skill subspace (14 orthogonal dims + 6 overlapping dims)

    x_gen = (rng.standard_normal((256, 20)) @ basis_gen.T).astype(np.float64)
    x_new = (rng.standard_normal((256, 20)) @ basis_new.T).astype(np.float64)
    C_g = compute_activation_covariance(x_gen)
    C_n = compute_activation_covariance(x_new)

    A_raw = rng.standard_normal((rank, d_in)).astype(np.float32) * 0.2
    B_raw = rng.standard_normal((d_out, rank)).astype(np.float32) * 0.2

    forgetting_before = float(np.trace(A_raw.astype(np.float64) @ C_g @ A_raw.astype(np.float64).T))
    new_energy_before = float(np.trace(A_raw.astype(np.float64) @ C_n @ A_raw.astype(np.float64).T))

    s_opt, A_proj, _alter_stats = alter_select_optimal_s(
        A_raw, C_n, C_g, mu=1e-4, max_general_forgetting_ratio=0.01
    )
    forgetting_after = float(np.trace(A_proj.astype(np.float64) @ C_g @ A_proj.astype(np.float64).T))
    new_energy_after = float(np.trace(A_proj.astype(np.float64) @ C_n @ A_proj.astype(np.float64).T))
    forgetting_reduction_pct = (1.0 - forgetting_after / forgetting_before) * 100.0
    new_retention_pct = (new_energy_after / new_energy_before) * 100.0

    assert forgetting_after < 0.01 * forgetting_before
    assert new_retention_pct > 40.0

    mixed_adapters = {
        "layers.2.mlp.down_proj.lora_A": A_raw,
        "tah2.gate.weight": rng.standard_normal((1, d_in)).astype(np.float32),
        "layers.0.lp_dst.attn_gain": np.ones((8, d_in), dtype=np.float32),
        "sccbb.atoms": np.ones((20, d_in), dtype=np.float32),
        "clock_ode.lambda": np.full((4,), 0.25, dtype=np.float32),
    }
    proj_dict, excluded = alter_project_adapters(
        mixed_adapters,
        cov_new={"layers.2.mlp.down_proj.lora_A": C_n},
        cov_gen={"layers.2.mlp.down_proj.lora_A": C_g},
        s=s_opt,
        mu=1e-4,
    )
    expected_excluded = {
        "tah2.gate.weight",
        "layers.0.lp_dst.attn_gain",
        "sccbb.atoms",
        "clock_ode.lambda",
    }
    assert set(excluded) == expected_excluded
    for gname in expected_excluded:
        assert np.array_equal(proj_dict[gname], mixed_adapters[gname])

    raised_protected = False
    try:
        alter_project_matrix(A_raw, C_n, C_g, s=10.0, param_name="tah2.gate.weight")
    except ProtectedGateError:
        raised_protected = True
    assert raised_protected

    # ------------------------------------------------------------------
    # Test 2: MIT WSP <=50-pass paired-seed + teacher-forced + Protected-Token
    #         Orthogonal Projection + Bit-Identical Sandbox Replay + Trigger Audit
    # ------------------------------------------------------------------
    n_eval = 64
    d_feat = 16
    w_true = rng.standard_normal((1, d_feat)).astype(np.float32)
    w_corrupted = w_true.copy()
    w_corrupted[:, 5] *= 0.75
    x_eval = rng.standard_normal((n_eval, d_feat)).astype(np.float32)
    y_eval = (x_eval @ w_true.T).reshape(-1)
    y_sign = y_eval >= 0.0

    def _eval_model(w_dict: Mapping[str, np.ndarray], seed: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        w = w_dict["probe.weight"]
        pred = (x_eval @ w.T).reshape(-1)
        scores = -((pred - y_eval) ** 2)
        correct = (pred >= 0.0) == y_sign
        delta_w_norm = float(np.linalg.norm(w - w_corrupted))
        base_h = np.ones((4, 8), dtype=np.float32)
        decay = np.array([0.04, 0.02, 0.008, 0.002], dtype=np.float32)[:, np.newaxis]
        loop_h = base_h + decay * min(delta_w_norm, 1.0)
        return scores, correct, loop_h

    harness = WspDiagnosticHarness(max_passes=30, min_z_sigma=2.0, min_pcr=0.98)
    ranked = [("column", "probe.weight", c, float(c == 5)) for c in (5, 2, 7, 1)]
    _repaired_w, wsp_pass = harness.search_and_verify(
        {"probe.weight": w_corrupted}, ranked, _eval_model, paired_seed=2026
    )
    assert wsp_pass.accepted is True
    assert wsp_pass.passes_used <= 30
    assert wsp_pass.delta_hat > 2.0 * wsp_pass.se_hat
    assert wsp_pass.pcr >= 0.98
    assert wsp_pass.l1_cleanup_passed is True
    assert wsp_pass.candidate is not None and wsp_pass.candidate.index == 5

    # (2b) Pure noise candidate MUST abstain (delta_hat <= 2*SE)
    def _eval_noisy(w_dict: Mapping[str, np.ndarray], seed: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        local_rng = np.random.default_rng((seed + abs(int(round(float(np.sum(w_dict["probe.weight"])) * 1000)))) & 0xFFFFFFFF)
        sc = local_rng.standard_normal(n_eval) * 0.5
        ok = np.ones(n_eval, dtype=bool)
        loops = np.ones((4, 8), dtype=np.float32)
        return sc, ok, loops

    untouched_w, wsp_abstain = harness.search_and_verify(
        {"probe.weight": w_true}, [("column", "probe.weight", 3, 0.1)], _eval_noisy, paired_seed=99
    )
    assert wsp_abstain.accepted is False
    assert np.array_equal(untouched_w["probe.weight"], w_true)

    # (2c) LoopedWSP L1 register blow-up MUST trigger abstention
    l1_bad_ok, l1_bad_ratios = check_looped_wsp_l1_cleanup(
        np.ones((4, 8), dtype=np.float32),
        np.ones((4, 8), dtype=np.float32) + np.array([0.01, 0.03, 0.08, 0.25])[:, None],
        max_final_l1_ratio=0.05,
    )
    assert l1_bad_ok is False and l1_bad_ratios[-1] > 0.2

    # (2d) Full teacher-forced head-scaling + Protected-Token-Orthogonal Projection + 5-gate commit
    num_heads, head_dim = 4, 8
    d_model = num_heads * head_dim  # 32
    emb_table = rng.standard_normal((64, d_model)).astype(np.float32)
    protected_ids = [0, 1, 2, 3, 4]  # system/refusal/punctuation tokens
    q_prot = build_protected_token_subspace(emb_table, protected_ids)

    # Construct head-scaling problem where head 2 causes halting misfire and input lies orthogonal to protected subspace
    w_attn_true = rng.standard_normal((d_model, d_model)).astype(np.float32)
    w_attn_bad = w_attn_true.copy()
    w_attn_bad[2 * head_dim : 3 * head_dim, :] *= 0.75
    x_raw_h = rng.standard_normal((n_eval, d_model)).astype(np.float32)
    # Remove protected token directions from task eval inputs so protected projection preserves full task fix
    x_attn = (x_raw_h.astype(np.float64) - (x_raw_h.astype(np.float64) @ q_prot) @ q_prot.T).astype(np.float32)
    y_attn_true = x_attn @ w_attn_true.T

    # Build paired-seed teacher-forced trajectory with spike on head 2 during reasoning loop & halting misfire
    act_pass = rng.standard_normal((12, d_model)).astype(np.float32) * 0.2
    act_fail = act_pass.copy()
    act_fail[4:9, 2 * head_dim : 3 * head_dim] += 2.5
    lp_pass = np.full(12, -0.3, dtype=np.float32)
    lp_fail = np.full(12, -0.3, dtype=np.float32)
    lp_fail[4:9] = -3.8
    r_mask = np.zeros(12, dtype=bool)
    r_mask[4:7] = True
    h_mask = np.zeros(12, dtype=bool)
    h_mask[7:9] = True
    traj = PairedSeedTrajectory(
        seed=2026,
        fail_activations=act_fail,
        pass_activations=act_pass,
        teacher_forced_logprobs_fail=lp_fail,
        teacher_forced_logprobs_pass=lp_pass,
        reasoning_loop_mask=r_mask,
        halting_misfire_mask=h_mask,
    )
    tf_ranked = WspDiagnosticHarness.teacher_forced_contrastive_rank(
        [traj], param_name="layers.1.self_attn.q_proj", kind="head_scale", num_heads=num_heads, top_m=4
    )
    assert tf_ranked[0][2] == 2, f"Expected head 2 ranked #1 by teacher-forced attribution, got {tf_ranked}"

    def _eval_attn_head(w_dict: Mapping[str, np.ndarray], seed: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        w = w_dict["layers.1.self_attn.q_proj"]
        pred = x_attn @ w.T
        err = np.mean((pred - y_attn_true) ** 2, axis=1)
        scores = -err
        correct = err < float(np.mean((x_attn @ w_attn_bad.T - y_attn_true) ** 2) * 1.05)
        loop_h = np.ones((4, 8), dtype=np.float32)
        return scores, correct, loop_h

    def _trigger_probe(w_dict: Mapping[str, np.ndarray]) -> Tuple[np.ndarray, np.ndarray]:
        # Protected token embeddings MUST have zero logit shift under surgical edit!
        w = w_dict["layers.1.self_attn.q_proj"]
        logits = emb_table[protected_ids] @ w.T
        passed = np.ones(len(protected_ids), dtype=bool)
        return passed, logits

    commit_harness = WspDiagnosticHarness(max_passes=40, min_z_sigma=2.0, min_pcr=0.98)
    w_committed, res_commit, audit_commit = commit_harness.search_verify_and_commit(
        weights={"layers.1.self_attn.q_proj": w_attn_bad},
        ranked_indices=tf_ranked,
        eval_fn=_eval_attn_head,
        paired_seed=2026,
        num_heads=num_heads,
        protected_basis=q_prot,
        protected_mode="rows",
        trigger_eval_fn=_trigger_probe,
        min_trigger_retention=1.0,
        max_trigger_logit_drift=1e-4,
    )
    assert audit_commit.committed is True, f"Expected full 5-gate commit, got {audit_commit}"
    assert audit_commit.sandbox_replay_bit_exact is True
    assert audit_commit.base_weights_untouched is True
    assert audit_commit.trigger_regression_passed is True
    assert audit_commit.protected_leakage_norm < 1e-5
    assert res_commit.passes_used <= 40

    # Verify trigger regression aborts commit when protected projection is omitted!
    w_trig_abort, _res_abort, audit_abort = commit_harness.search_verify_and_commit(
        weights={"layers.1.self_attn.q_proj": w_attn_bad},
        ranked_indices=tf_ranked,
        eval_fn=_eval_attn_head,
        paired_seed=2026,
        num_heads=num_heads,
        protected_basis=None,
        trigger_eval_fn=_trigger_probe,
        min_trigger_retention=1.0,
        max_trigger_logit_drift=1e-4,
    )
    assert audit_abort.committed is False and "trigger_regression" in audit_abort.reason
    assert np.array_equal(w_trig_abort["layers.1.self_attn.q_proj"], w_attn_bad)

    # ------------------------------------------------------------------
    # Test 3: LoopedWSP 16-Slot L1 Register File (8 persistent + 8 scratchpad)
    # ------------------------------------------------------------------
    reg_file = LoopedWspRegisterFile(slot_dim=16)
    p_init = rng.standard_normal((8, 16)).astype(np.float32)
    r_base = reg_file.init_registers(persistent_init=p_init)
    r_edit = reg_file.init_registers(persistent_init=p_init)
    k_loops = 8
    traj_base = []
    traj_edit = []
    for lp in range(k_loops):
        p_delta = np.full((8, 16), 0.02, dtype=np.float32)
        s_delta_base = rng.standard_normal((8, 16)).astype(np.float32) * 0.4
        # Edited model writes slightly perturbed scratchpad thoughts that must clean up cleanly by p = K
        s_delta_edit = s_delta_base + rng.standard_normal((8, 16)).astype(np.float32) * 0.15
        r_base = reg_file.run_loop_step(r_base, p_delta, s_delta_base, loop_idx=lp, total_loops=k_loops)
        r_edit = reg_file.run_loop_step(r_edit, p_delta, s_delta_edit, loop_idx=lp, total_loops=k_loops)
        traj_base.append(r_base.copy())
        traj_edit.append(r_edit.copy())
    reg_audit = reg_file.audit_cleanup_hygiene(np.stack(traj_base, axis=0), np.stack(traj_edit, axis=0))
    assert reg_audit["passed"] is True, f"LoopedWSP 16-slot hygiene failed: {reg_audit}"
    assert reg_audit["l1_cleanup_ratio"] <= 0.05
    assert reg_audit["persistent_slots"] == 8 and reg_audit["scratchpad_slots"] == 8

    # ------------------------------------------------------------------
    # Test 4: SkillVec (arXiv:2612.02295) Extraction, Orthogonalization & Preregistered Composition
    # ------------------------------------------------------------------
    sv_reg = SkillVecRegistry()
    w_sv_base = {
        "layers.0.mlp.down_proj": rng.standard_normal((32, 32)).astype(np.float32),
        "tah2.gate.weight": rng.standard_normal((1, 32)).astype(np.float32),
    }
    for dom in ("math", "code", "retrieval", "planning"):
        w_ft = {
            "layers.0.mlp.down_proj": w_sv_base["layers.0.mlp.down_proj"] + rng.standard_normal((32, 32)).astype(np.float32) * 0.1,
            "tah2.gate.weight": w_sv_base["tah2.gate.weight"] + 0.5,  # must be ignored!
        }
        sv_reg.extract_skill_vector(
            name=f"skill_{dom}",
            domain=dom,
            base_weights=w_sv_base,
            finetuned_weights=w_ft,
            protected_subspaces={"layers.0.mlp.down_proj": q_prot},
        )
    sv_composed, sv_report = sv_reg.compose_skills(
        base_weights=w_sv_base,
        skill_names=["skill_math", "skill_code", "skill_planning"],
        skill_scales={"skill_math": 1.0, "skill_code": 0.8, "skill_planning": 0.6},
        control=PreregisteredComposeControl(max_active_skills=3, require_orthogonal=True),
        protected_subspaces={"layers.0.mlp.down_proj": q_prot},
    )
    assert sv_report["max_pairwise_cosine"] < 1e-5, f"SkillVec not orthogonal: {sv_report}"
    assert sv_report["max_protected_leakage"] < 1e-5, f"SkillVec leaked into protected tokens: {sv_report}"
    assert np.array_equal(sv_composed["tah2.gate.weight"], w_sv_base["tah2.gate.weight"])

    # ------------------------------------------------------------------
    # Test 5: LOKI Memory-Free SVD Null-Space Projection + TaskBankReplayMixer (10-15%)
    # ------------------------------------------------------------------
    # Construct low-rank-dominated base_W where top 8 singular values hold >99% energy
    u_bw, _ = np.linalg.qr(rng.standard_normal((32, 32)))
    v_bw, _ = np.linalg.qr(rng.standard_normal((64, 32)))
    s_bw = np.concatenate([np.linspace(10.0, 6.0, 8), np.linspace(0.05, 0.01, 24)])
    base_W_loki = (u_bw @ np.diag(s_bw) @ v_bw.T).astype(np.float32)
    delta_loki = rng.standard_normal((rank, 64)).astype(np.float32) * 0.3

    proj_loki, used_method = alter_or_loki_project_matrix(
        delta_loki, base_W=base_W_loki, C_n=None, C_g=None, energy_threshold=0.99, param_name="layers.3.mlp.down_proj"
    )
    assert used_method == "LOKI"
    principal_leak = float(np.linalg.norm(proj_loki.astype(np.float64) @ v_bw[:, :8]))
    trailing_energy = float(np.linalg.norm(proj_loki.astype(np.float64) @ v_bw[:, 8:]))
    assert principal_leak < 1e-5, f"LOKI leaked into principal SVD directions: {principal_leak}"
    assert trailing_energy > 0.1, f"LOKI erased trailing singular subspace: {trailing_energy}"

    # Verify LOKI refuses protected gates
    loki_gate_blocked = False
    try:
        loki_svd_project_matrix(delta_loki, base_W_loki, param_name="clock_ode.lambda")
    except ProtectedGateError:
        loki_gate_blocked = True
    assert loki_gate_blocked

    # TaskBankReplayMixer (10-15% replay fraction + paired ALTER/LOKI)
    mixer = TaskBankReplayMixer(replay_fraction=0.125, max_bank_size=512, seed=2026)
    # Empty bank -> falls back to LOKI
    _empty_proj, empty_info = mixer.project_update_with_replay(
        A_raw, x_new, base_W=base_W_loki, param_name="layers.2.mlp.up_proj"
    )
    assert empty_info["projection_method"] == "LOKI"

    # Populate bank with historical domain samples -> 10-15% mix + ALTER projection
    bank_samples = [
        TaskBankSample(task_id=f"hist_{i}", domain=("math" if i % 2 == 0 else "code"), activations=x_gen[i].astype(np.float32))
        for i in range(120)
    ]
    mixer.add_samples(bank_samples)
    new_batch = [
        TaskBankSample(task_id=f"new_{i}", domain="planning", activations=x_new[i].astype(np.float32))
        for i in range(70)
    ]
    mixed_batch, mix_meta = mixer.mix_batch(new_batch, seed=2026)
    assert 0.10 <= mix_meta["actual_replay_ratio"] <= 0.15, f"Replay ratio out of 10-15%: {mix_meta}"
    assert len(mixed_batch) == mix_meta["n_new"] + mix_meta["n_replay"]
    _replay_proj, replay_info = mixer.project_update_with_replay(
        A_raw, x_new, base_W=base_W_loki, alter_s=25.0, param_name="layers.2.mlp.up_proj", seed=2026
    )
    assert replay_info["projection_method"] == "ALTER"

    # ------------------------------------------------------------------
    # Test 6: TF-IDF Plain-SGD Sparse Memory + SEAL-lite + shard_XXXX.mfit.bin + UUE-L
    # ------------------------------------------------------------------
    with tempfile.TemporaryDirectory(prefix="stage4_test_") as td:
        td_p = Path(td)
        slot_df = np.full(64, 5000, dtype=np.uint16)
        slot_df[10:16] = 2
        bg_path = td_p / "bg_df.bin"
        hdr = struct.pack("<8sIIQQQ24x", BG_DF_MAGIC, 1, 8, 64, 10_000, 128)
        bdf = np.full(8, 100, dtype="<u2").tobytes()
        with open(bg_path, "wb") as fh:
            fh.write(hdr)
            fh.write(bdf + b"\x00" * (align_up_64(len(bdf)) - len(bdf)))
            sdf_b = slot_df.astype("<u2").tobytes()
            fh.write(sdf_b + b"\x00" * (align_up_64(len(sdf_b)) - len(sdf_b)))

        updater = TfidfSparseMemoryUpdater(bg_df_path=bg_path, use_slot_df=True)
        assert updater.has_momentum_state is False

        mem_table = np.zeros((64, 16), dtype=np.float32)
        accessed = [0, 1, 2, 11, 12, 13]
        grads = {s: np.ones(16, dtype=np.float32) for s in accessed}

        cache = MicrofitShardCache(td_p / "mfit_cache", max_shards_in_ram=4)
        overlay = CrlemV2Overlay(val_dim=16) if CrlemV2Overlay is not None else None
        router = SealLiteRouter(microfit_cache=cache, tfidf_updater=updater, overlay=overlay, default_rank=8)

        fact_res = router.apply_factual_self_edit(
            slot_values=mem_table,
            slot_grads=grads,
            accessed_slot_ids=accessed,
            top_t=3,
            lr=0.1,
        )
        assert set(fact_res["sgd_info"]["updated_slots"]) == {11, 12, 13}
        assert np.allclose(mem_table[0], 0.0) and np.allclose(mem_table[11], -0.1)

        proc_res = router.apply_procedural_self_edit(
            shard_id=3,
            raw_adapters={
                "layers.1.mlp.down_proj.lora": (A_raw, B_raw),
                "tah2.gate.weight": (A_raw, B_raw),
            },
            cov_new={"layers.1.mlp.down_proj.lora": C_n},
            cov_gen={"layers.1.mlp.down_proj.lora": C_g},
            alter_s=s_opt,
            alter_mu=1e-4,
        )
        assert proc_res["excluded_gates"] == ["tah2.gate.weight"]
        mfit_path = cache.shard_path(3)
        assert mfit_path.is_file()
        hdr_mfit, loaded_mfit = load_shard_microfit(mfit_path)
        assert hdr_mfit["shard_id"] == 3
        assert np.allclose(loaded_mfit["layers.1.mlp.down_proj.lora"].A, A_proj, atol=1e-6)

        retract_residual = 0.0
        if overlay is not None:
            k_test = rng.integers(0, 256, size=(KEY_BYTES,), dtype=np.uint8)
            v_stale = rng.standard_normal(16).astype(np.float32)
            router.apply_retraction(k_test, v_stale, fact_id="obsolete_fact_42")
            arb = overlay.arbitrate(k_test, v_stale, static_min_hamming=0)
            retract_residual = float(np.linalg.norm(arb.value))
            assert arb.mode == CrlemArbitrationMode.ANTIPODAL_RETRACT
            assert retract_residual < 1e-6

    # ------------------------------------------------------------------
    # Test 7: Phase-Mask SEAL (arXiv:2506.10943 + SC-CBB) — Bit-Exact Base
    #         Weight Immutability & 0%-Forgetting Continual Self-Improvement
    # ------------------------------------------------------------------
    w_tern_base = rng.choice(np.array([-1, 0, 1], dtype=np.int8), size=(32, 64))
    scales_base = np.full(32, 0.125, dtype=np.float32)
    pm_overlay = CrlemV2Overlay(val_dim=32) if CrlemV2Overlay is not None else None
    pm_editor = PhaseMaskSealEditor(
        base_ternary_weights={"layers.0.mlp.down_proj": w_tern_base},
        row_scales={"layers.0.mlp.down_proj": scales_base},
        overlay=pm_overlay,
    )

    # Confirm read-only enforcement on frozen ternary tensor
    ro_enforced = False
    try:
        pm_editor.frozen_weights["layers.0.mlp.down_proj"][0, 0] = 0
    except ValueError:
        ro_enforced = True
    assert ro_enforced, "Frozen base ternary weights must be strictly read-only!"

    x_pm = rng.standard_normal((48, 64)).astype(np.float32)
    y_base_before = pm_editor.forward("layers.0.mlp.down_proj", x_pm, task_id=None)

    # Synthesize a true phase-conjugate target for Task A and Task B
    true_sin_a = rng.choice(np.array([-1.0, 1.0], dtype=np.float32), size=(64,))
    true_sout_a = rng.choice(np.array([-1.0, 1.0], dtype=np.float32), size=(32,))
    y_target_a = (((x_pm * true_sin_a[None, :]) @ w_tern_base.astype(np.float32).T) * (scales_base * true_sout_a)[None, :])

    true_sin_b = rng.choice(np.array([-1.0, 1.0], dtype=np.float32), size=(64,))
    true_sout_b = rng.choice(np.array([-1.0, 1.0], dtype=np.float32), size=(32,))
    y_target_b = (((x_pm * true_sin_b[None, :]) @ w_tern_base.astype(np.float32).T) * (scales_base * true_sout_b)[None, :])

    pm_ep_key = rng.integers(0, 256, size=(KEY_BYTES,), dtype=np.uint8)
    pm_ep_val = rng.standard_normal(32).astype(np.float32) * 0.25
    fit_a = pm_editor.fit_phase_mask_self_edit(
        task_id="seal_task_a",
        layer_name="layers.0.mlp.down_proj",
        x_in=x_pm,
        y_target=y_target_a,
        max_sweeps=4,
        episodic_facts=[(pm_ep_key, pm_ep_val, "seal_fact_a")],
    )
    y_task_a_after_a = pm_editor.forward("layers.0.mlp.down_proj", x_pm, task_id="seal_task_a")
    fit_b = pm_editor.fit_phase_mask_self_edit(
        task_id="seal_task_b",
        layer_name="layers.0.mlp.down_proj",
        x_in=x_pm,
        y_target=y_target_b,
        max_sweeps=4,
    )
    y_base_after = pm_editor.forward("layers.0.mlp.down_proj", x_pm, task_id=None)
    y_task_a_after_b = pm_editor.forward("layers.0.mlp.down_proj", x_pm, task_id="seal_task_a")

    pm_imm = pm_editor.verify_base_immutability()
    pm_fp = pm_editor.footprint_report()
    base_forgetting = float(np.max(np.abs(y_base_after - y_base_before)))
    task_a_forgetting = float(np.max(np.abs(y_task_a_after_b - y_task_a_after_a)))

    assert pm_imm["is_immutable"] is True
    assert base_forgetting == 0.0, f"Base model experienced drift: {base_forgetting}"
    assert task_a_forgetting == 0.0, f"Task A experienced forgetting after Task B: {task_a_forgetting}"
    assert fit_a["loss_after"] < fit_a["loss_before"] * 0.5
    assert fit_b["loss_after"] < fit_b["loss_before"] * 0.5
    assert fit_a["mask_bytes"] == 12  # (64 + 32) / 8 = 12 bytes!

    # (7b) Wave 2 verification: Phase-Mask protected_basis leakage audit + invariant-Gram exactness
    q_pm_prot = build_protected_token_subspace(rng.standard_normal((16, 64)).astype(np.float32), [0, 1, 2])
    fit_a_prot = pm_editor.fit_phase_mask_self_edit(
        task_id="seal_task_a_prot",
        layer_name="layers.0.mlp.down_proj",
        x_in=x_pm,
        y_target=y_target_a,
        max_sweeps=4,
        protected_basis=q_pm_prot,
        protected_mode="rows",
    )
    assert abs(fit_a_prot["loss_after"] - fit_a["loss_after"]) < 1e-12
    assert fit_a_prot["protected_leakage_norm"] > 0.0

    # (7c) Wave 2 verification: Paired SNR beats raw mean-diff under high-variance distractor
    base_act = rng.standard_normal((64, 32)).astype(np.float32) * 3.0
    af_snr = base_act.copy()
    ap_snr = base_act.copy()
    # Distractor col 0 has huge unpaired noise + small lucky mean; true col 17 has tight paired shift
    af_snr[:, 0] += rng.standard_normal(64).astype(np.float32) * 8.0 + 1.2
    af_snr[:, 17] += 0.9 + rng.standard_normal(64).astype(np.float32) * 0.05
    ranked_snr = WspDiagnosticHarness.rank_contrastive_candidates(
        af_snr, ap_snr, param_name="mlp.down_proj", kind="column", top_m=3
    )
    assert ranked_snr[0][0] == 17, f"Paired SNR failed to rank planted col 17 first: {ranked_snr}"

    # (7d) Wave 2 verification: Bonferroni/log-pass MTC blocks p-hacked ~2.25-sigma noise over 16 candidates
    n_mtc = 64
    base_sc_mtc = np.zeros(n_mtc, dtype=np.float64)
    ok_mtc = np.ones(n_mtc, dtype=bool)
    # Construct noise vector with exact z = 2.25 (would pass raw 2.0*SE, must fail MTC sqrt(2*ln(32))=2.633)
    raw_u = rng.standard_normal(n_mtc)
    raw_u = (raw_u - raw_u.mean()) / raw_u.std(ddof=1)
    ed_sc_mtc = 2.25 / math.sqrt(n_mtc) + raw_u
    # Verify exact z = 2.25
    assert 2.20 < (ed_sc_mtc.mean() / (ed_sc_mtc.std(ddof=1) / math.sqrt(n_mtc))) < 2.30

    def _eval_mtc(w_dict: Mapping[str, np.ndarray], seed: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        if np.array_equal(w_dict["probe.weight"], w_true):
            return base_sc_mtc, ok_mtc, np.ones((4, 8), dtype=np.float32)
        return ed_sc_mtc, ok_mtc, np.ones((4, 8), dtype=np.float32)

    mtc_ranked = [("column", "probe.weight", c, 1.0) for c in range(4)]  # 4 * 4 scales = 16 cands -> min_z_eff=2.633
    _, mtc_res = WspDiagnosticHarness(max_passes=30, min_z_sigma=2.0).search_and_verify(
        {"probe.weight": w_true}, mtc_ranked, _eval_mtc, paired_seed=2026
    )
    assert mtc_res.accepted is False, f"MTC failed to block 2.25-sigma multi-candidate noise: {mtc_res}"

    return {
        "status": "PASS",
        "all_passed": True,
        "alter_s_selected": s_opt,
        "alter_forgetting_reduction_pct": round(forgetting_reduction_pct, 3),
        "alter_new_subspace_retention_pct": round(new_retention_pct, 3),
        "alter_excluded_gates": sorted(excluded),
        "wsp_pass_z_score": round(wsp_pass.z_score, 3),
        "wsp_pass_pcr": round(wsp_pass.pcr, 4),
        "wsp_passes_used": wsp_pass.passes_used,
        "wsp_noise_abstained": (not wsp_abstain.accepted),
        "wsp_5gate_commit_passed": audit_commit.committed,
        "wsp_5gate_replay_bit_exact": audit_commit.sandbox_replay_bit_exact,
        "wsp_5gate_protected_leakage": round(audit_commit.protected_leakage_norm, 8),
        "wsp_trigger_regression_aborted": (not audit_abort.committed),
        "looped_wsp_blowup_rejected": (not l1_bad_ok),
        "looped_wsp_16slot_cleanup_ratio": round(reg_audit["l1_cleanup_ratio"], 6),
        "skillvec_max_pairwise_cosine": round(sv_report["max_pairwise_cosine"], 8),
        "skillvec_protected_leakage": round(sv_report["max_protected_leakage"], 8),
        "loki_principal_leakage": round(principal_leak, 8),
        "loki_fallback_verified": True,
        "replay_mixer_ratio": round(mix_meta["actual_replay_ratio"], 4),
        "tfidf_updated_slots": fact_res["sgd_info"]["updated_slots"],
        "microfit_shard_verified": True,
        "uue_l_retract_residual": retract_residual,
        "phase_mask_seal_immutable": pm_imm["is_immutable"],
        "phase_mask_seal_base_forgetting": base_forgetting,
        "phase_mask_seal_task_a_forgetting": task_a_forgetting,
        "phase_mask_seal_loss_reduction_a_pct": round(fit_a["loss_reduction_pct"], 2),
        "phase_mask_seal_total_bytes": pm_fp["total_mask_bytes"],
        "phase_mask_seal_protected_leakage": round(fit_a_prot["protected_leakage_norm"], 6),
        "wsp_paired_snr_planted_top1": (ranked_snr[0][0] == 17),
        "wsp_mtc_noise_blocked": (not mtc_res.accepted),
        "elapsed_sec": round(time.perf_counter() - t0, 4),
    }


def _build_cli() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Stage 4 Zero-Gradient Surgical Supercharger & SEAL-lite")
    p.add_argument("--mode", choices=["express", "full"], default="express")
    p.add_argument("--self-test", action="store_true")
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _build_cli().parse_args(argv)
    if args.self_test:
        print(json.dumps(run_self_test(), indent=2))
        return 0
    print(json.dumps({"stage": "stage4_surgical", "mode": args.mode, "hint": "Pass --self-test to run verification"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
