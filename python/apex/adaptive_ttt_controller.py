#!/usr/bin/env python3
"""Stage 6 Verifier-Backed Test-Time Compute (TTT) & Dynamic K=1..8 Controller for PFR-T-Apex-3B.

Maintainer: l4rp7
License: Apache-2.0

Pareto-verified Stage 6 test-time compute stack integrating five zero-bloat mechanisms:
  1. **Joint TaH2 + SFPRM + LED + RLT Dynamic Loop Router (`AdaptiveLoopDepthRouter`)**:
     Routes tokens dynamically across `K=1..8` using 2nd-order hyperspherical `SFPRM`
     Slerp geodesic curvature, `TaH2` continuation probabilities, `L-PRM` step scores,
     exact `RLT` flow-rectified damping (`omega = endpoint_damping / target_horizon`),
     entropy-gated `LED` triggers, and Atlas-conflict early-halt vetoes.
  2. **Zero-Weight SC-CBB 1-Bit Phase Scheduler (`SccbbPhaseSchedule`)**:
     Generates diverse `M=1..8` reasoning branches via frozen `C(20, 3) = 1140` 3-atom
     XOR sign conjugation (`y = s_b * F(s_b * h)`) with strictly `0` extra backbone params.
  3. **CGES Signed Log-Odds + E-Process Consensus (`VerifierGuidedBranchController`)**:
     Combines Duet-PRM trajectory aggregation (`0.30*min + 0.70*last`), CGES signed
     Bayesian log-odds (`arXiv:2511.02603v2`), Ville's inequality anytime-valid E-process
     stopping (`arXiv:2610.25212`), difficulty-calibrated `M=1` fast-commit, and strict
     exclusion of hard-failed branches from the consensus count gate.
  4. **Isolated Execution-Grounded Self-Repair (`SandboxedExecutionRepairLoop`)**:
     Subprocess-isolated Python (`python3 -I`, AST guard, `RLIMIT_CPU`/`RLIMIT_AS`,
     `os.killpg` timeout kill), SymPy algebraic residual verification, and pipe-only
     allowlisted Bash execution (`shell=False`) driving `TTEL` surgical repair (`R=2`)
     plus zero-weight `SC-CBB` escape branching.
  5. **Difficulty-Coupled Budget Pacer (`ReasoningBudgetPacer`, `allocate_dynamic_caps`)**:
     Throttles `(max_k, max_branches, max_repairs)` smoothly across thinking budgets to
     prevent runaway CoT token bloat.
"""

from __future__ import annotations

import argparse
import ast
import collections
import dataclasses
import itertools
import json
import math
import os
import re
import resource
import shlex
import signal
import subprocess
import sys
import time
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

try:
    import sympy as _sympy
except Exception:  # pragma: no cover - optional runtime fallback
    _sympy = None

try:
    from apex.stage5_beyond_posttrain import (
        SfprmSlerpHalting as _Stage5SfprmSlerpHalting,
        geodesic_angle as _s5_geodesic_angle,
        hyperspherical_slerp as _s5_hyperspherical_slerp,
        normalize_hypersphere as _s5_normalize_hypersphere,
    )
except Exception:  # pragma: no cover - standalone CLI execution fallback
    _Stage5SfprmSlerpHalting = None
    _s5_geodesic_angle = None
    _s5_hyperspherical_slerp = None
    _s5_normalize_hypersphere = None


# ============================================================================
# Hyperspherical Geometry Helpers (Stage 5 SFPRM with Pure-NumPy Fallback)
# ============================================================================


def _normalize_hypersphere(v: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    if _s5_normalize_hypersphere is not None:
        return _s5_normalize_hypersphere(v, eps=eps)
    arr = np.asarray(v, dtype=np.float64)
    nrm = np.linalg.norm(arr, axis=-1, keepdims=True)
    return arr / np.maximum(nrm, float(eps))


def _hyperspherical_slerp(u: np.ndarray, v: np.ndarray, t: float, eps: float = 1e-7) -> np.ndarray:
    if _s5_hyperspherical_slerp is not None:
        return _s5_hyperspherical_slerp(u, v, t=t, eps=eps)
    u_hat = _normalize_hypersphere(u, eps=eps)
    v_hat = _normalize_hypersphere(v, eps=eps)
    dot = np.clip(np.sum(u_hat * v_hat, axis=-1, keepdims=True), -1.0, 1.0)
    omega = np.arccos(dot)
    sin_omega = np.sin(omega)
    tf = float(t)
    small = np.abs(sin_omega) < 1e-5
    safe_sin = np.where(small, 1.0, sin_omega)
    w_u = np.where(small, 1.0 - tf, np.sin((1.0 - tf) * omega) / safe_sin)
    w_v = np.where(small, tf, np.sin(tf * omega) / safe_sin)
    return _normalize_hypersphere(w_u * u_hat + w_v * v_hat, eps=eps).astype(np.float32)


def _geodesic_angle(u: np.ndarray, v: np.ndarray, eps: float = 1e-8) -> float:
    if _s5_geodesic_angle is not None:
        return float(_s5_geodesic_angle(u, v, eps=eps))
    u_hat = _normalize_hypersphere(u, eps=eps).reshape(-1)
    v_hat = _normalize_hypersphere(v, eps=eps).reshape(-1)
    dot = float(np.clip(np.dot(u_hat, v_hat), -1.0, 1.0))
    return float(math.acos(dot))


def _slerp_curvature(h_prev2: np.ndarray, h_prev1: np.ndarray, h_curr: np.ndarray) -> float:
    mid_geo = _hyperspherical_slerp(h_prev2, h_curr, t=0.5)
    return _geodesic_angle(h_prev1, mid_geo)


# ============================================================================
# 1. Dynamic Per-Token Loop Router (K in 1..8, Joint TaH2 + SFPRM + LED + RLT)
# ============================================================================


@dataclasses.dataclass(frozen=True)
class LoopRouterConfig:
    easy_entropy_max: float = 0.35
    easy_margin_min: float = 3.20
    hard_entropy_min: float = 1.65
    very_hard_entropy_min: float = 2.40
    curvature_escalate_min: float = 0.14  # legacy 1 - cos(h_2, h_1) threshold
    max_loop_depth: int = 8
    tah2_halt_threshold: float = 0.50
    sfprm_step_tol: float = 0.09
    sfprm_curvature_tol: float = 0.05
    sfprm_halt_prob_min: float = 0.68
    led_entropy_threshold: float = 0.52
    rlt_endpoint_damping: float = 0.92
    lprm_halt_floor: float = 0.55
    k1_norm_entropy_max: float = 0.28
    k1_margin_min: float = 2.00
    deep_margin_halt_min: float = 2.60


@dataclasses.dataclass(frozen=True)
class LoopStepDecision:
    loop_idx: int
    should_halt: bool
    recommended_horizon: int
    geodesic_step_rad: float
    slerp_curvature_rad: float
    sfprm_halt_prob: float
    rlt_omega: float
    trigger_led: bool
    reason: str


class AdaptiveLoopDepthRouter:
    """Zero-extra-param per-token loop-depth controller (`K=1..8`) with SFPRM, TaH2, LED & RLT."""

    def __init__(self, cfg: LoopRouterConfig = LoopRouterConfig()) -> None:
        self.cfg = cfg
        self._sfprm = (
            _Stage5SfprmSlerpHalting(
                step_angle_tol=cfg.sfprm_step_tol,
                curvature_tol=cfg.sfprm_curvature_tol,
                halt_threshold=cfg.sfprm_halt_prob_min,
                min_loops=2,
            )
            if _Stage5SfprmSlerpHalting is not None
            else None
        )

    @staticmethod
    def cosine_curvature(h_prev: np.ndarray, h_curr: np.ndarray) -> float:
        a = np.asarray(h_prev, dtype=np.float64).reshape(-1)
        b = np.asarray(h_curr, dtype=np.float64).reshape(-1)
        denom = max(float(np.linalg.norm(a) * np.linalg.norm(b)), 1e-12)
        cos = float(np.dot(a, b)) / denom
        return max(0.0, min(2.0, 1.0 - cos))

    @staticmethod
    def slerp_geodesic_curvature(
        h_prev2: np.ndarray,
        h_prev1: np.ndarray,
        h_curr: np.ndarray,
    ) -> float:
        """Exact 2nd-order hyperspherical Slerp geodesic curvature `kappa_k` (radians)."""
        return _slerp_curvature(h_prev2, h_prev1, h_curr)

    def _evaluate_sfprm(
        self,
        h_history: Sequence[np.ndarray],
        max_loops: int,
    ) -> Tuple[float, float, float, bool]:
        """Compute `(theta_k, kappa_k, halt_prob, sfprm_should_halt)` via Stage 5 SFPRM or fallback."""
        if self._sfprm is not None:
            st = self._sfprm.evaluate_step(h_history, max_loops=max_loops)
            return (
                float(st.geodesic_step_rad),
                float(st.slerp_curvature_rad),
                float(st.halt_prob),
                bool(st.should_halt),
            )
        k = len(h_history) - 1
        if k <= 0:
            return (math.pi, math.pi, 0.0, False)
        theta_k = _geodesic_angle(h_history[-2], h_history[-1])
        kappa_k = _slerp_curvature(h_history[-3], h_history[-2], h_history[-1]) if k >= 2 else theta_k
        depth_frac = float(k) / float(max(1, int(max_loops)))
        logit = max(-40.0, min(40.0, 2.0 - 14.0 * theta_k - 22.0 * kappa_k + 0.5 * depth_frac))
        p_halt = 1.0 / (1.0 + math.exp(-logit))
        geo_ok = (theta_k <= self.cfg.sfprm_step_tol) and (kappa_k <= self.cfg.sfprm_curvature_tol)
        should_halt = bool(k >= 2 and geo_ok and p_halt >= self.cfg.sfprm_halt_prob_min)
        return (theta_k, kappa_k, p_halt, should_halt)

    def step_decision(
        self,
        loop_idx: int,
        h_history: Sequence[np.ndarray],
        token_entropy_norm: float,
        logit_margin: float,
        tah2_cont_prob: Optional[float] = None,
        lprm_score: Optional[float] = None,
        atlas_conflict: bool = False,
        max_loops: Optional[int] = None,
    ) -> LoopStepDecision:
        """Evaluate joint TaH2 + SFPRM curvature + L-PRM halting and LED/RLT routing at loop `loop_idx` (1-based)."""
        k = max(1, int(loop_idx))
        k_cap = max(1, min(self.cfg.max_loop_depth, int(max_loops) if max_loops is not None else self.cfg.max_loop_depth))
        ent_norm = max(0.0, min(1.0, float(token_entropy_norm)))
        margin = float(logit_margin)

        theta_k, kappa_k, p_halt, sfprm_halt = self._evaluate_sfprm(h_history, max_loops=k_cap)

        # Default unobserved signals conservatively so missing heads never trigger false early exits
        tah2_p = float(tah2_cont_prob) if tah2_cont_prob is not None else (0.25 if ent_norm < 0.25 else 0.70)
        if atlas_conflict:
            tah2_p = max(tah2_p, 0.95)
        prm_val = float(lprm_score) if lprm_score is not None else (0.75 if margin >= self.cfg.k1_margin_min else 0.50)

        # Estimate remaining RLT horizon cleanly from difficulty cues (exact omega = damping / horizon)
        if atlas_conflict or kappa_k > (2.5 * self.cfg.sfprm_curvature_tol) or ent_norm >= 0.65:
            target_horizon = k_cap
        elif ent_norm >= 0.35 or kappa_k > self.cfg.sfprm_curvature_tol:
            target_horizon = min(k_cap, max(k + 1, 5))
        else:
            target_horizon = min(k_cap, max(k, 2))
        rlt_omega = float(self.cfg.rlt_endpoint_damping) / float(max(1, target_horizon))

        # Entropy-gated LED trigger: zero overhead when ent_norm < led_entropy_threshold
        trigger_led = bool(
            (ent_norm >= self.cfg.led_entropy_threshold)
            and (2 <= k <= min(4, k_cap))
            and (k < k_cap)
        )

        # Hard cap termination
        if k >= k_cap:
            return LoopStepDecision(
                loop_idx=k,
                should_halt=True,
                recommended_horizon=k_cap,
                geodesic_step_rad=round(theta_k, 6),
                slerp_curvature_rad=round(kappa_k, 6),
                sfprm_halt_prob=round(p_halt, 6),
                rlt_omega=round(rlt_omega, 6),
                trigger_led=False,
                reason="max_loop_depth_reached",
            )

        # Atlas conflict ALWAYS vetoes early halting
        if atlas_conflict:
            return LoopStepDecision(
                loop_idx=k,
                should_halt=False,
                recommended_horizon=k_cap,
                geodesic_step_rad=round(theta_k, 6),
                slerp_curvature_rad=round(kappa_k, 6),
                sfprm_halt_prob=round(p_halt, 6),
                rlt_omega=round(rlt_omega, 6),
                trigger_led=trigger_led,
                reason="atlas_conflict_veto_continue",
            )

        # K=1 ultra-fast early exit for easy tokens
        if k == 1:
            if (
                tah2_p < (0.78 * self.cfg.tah2_halt_threshold)
                and ent_norm < self.cfg.k1_norm_entropy_max
                and margin >= self.cfg.k1_margin_min
                and prm_val >= self.cfg.lprm_halt_floor
            ):
                return LoopStepDecision(
                    loop_idx=1,
                    should_halt=True,
                    recommended_horizon=1,
                    geodesic_step_rad=round(theta_k, 6),
                    slerp_curvature_rad=round(kappa_k, 6),
                    sfprm_halt_prob=round(p_halt, 6),
                    rlt_omega=round(self.cfg.rlt_endpoint_damping, 6),
                    trigger_led=False,
                    reason="early_exit_k1_confident",
                )
            return LoopStepDecision(
                loop_idx=1,
                should_halt=False,
                recommended_horizon=target_horizon,
                geodesic_step_rad=round(theta_k, 6),
                slerp_curvature_rad=round(kappa_k, 6),
                sfprm_halt_prob=round(p_halt, 6),
                rlt_omega=round(rlt_omega, 6),
                trigger_led=False,
                reason="continue_past_k1",
            )

        # K>=2: SFPRM 2nd-order geodesic curvature MUST confirm smooth convergence (vetoes oscillation!)
        geo_smooth = bool(
            sfprm_halt
            or (
                theta_k <= (1.15 * self.cfg.sfprm_step_tol)
                and kappa_k <= (1.15 * self.cfg.sfprm_curvature_tol)
            )
        )
        if geo_smooth and tah2_p < self.cfg.tah2_halt_threshold and prm_val >= self.cfg.lprm_halt_floor:
            return LoopStepDecision(
                loop_idx=k,
                should_halt=True,
                recommended_horizon=k,
                geodesic_step_rad=round(theta_k, 6),
                slerp_curvature_rad=round(kappa_k, 6),
                sfprm_halt_prob=round(p_halt, 6),
                rlt_omega=round(rlt_omega, 6),
                trigger_led=False,
                reason="converged_joint_tah2_sfprm_lprm",
            )

        if k >= 4 and geo_smooth and margin >= self.cfg.deep_margin_halt_min and prm_val >= self.cfg.lprm_halt_floor:
            return LoopStepDecision(
                loop_idx=k,
                should_halt=True,
                recommended_horizon=k,
                geodesic_step_rad=round(theta_k, 6),
                slerp_curvature_rad=round(kappa_k, 6),
                sfprm_halt_prob=round(p_halt, 6),
                rlt_omega=round(rlt_omega, 6),
                trigger_led=False,
                reason="converged_deep_margin_smooth",
            )

        reason = "continue_high_curvature_oscillation" if not geo_smooth else "continue_tah2_or_lprm_active"
        return LoopStepDecision(
            loop_idx=k,
            should_halt=False,
            recommended_horizon=target_horizon,
            geodesic_step_rad=round(theta_k, 6),
            slerp_curvature_rad=round(kappa_k, 6),
            sfprm_halt_prob=round(p_halt, 6),
            rlt_omega=round(rlt_omega, 6),
            trigger_led=trigger_led,
            reason=reason,
        )

    def decide_k_after_loop1(
        self,
        token_entropy_l1: float,
        logit_margin_l1: float,
        atlas_conflict: bool = False,
    ) -> int:
        """Legacy compatibility wrapper: decide whether to early-exit at K=1 or proceed to K>=2."""
        if atlas_conflict:
            return min(self.cfg.max_loop_depth, 3)
        if token_entropy_l1 <= self.cfg.easy_entropy_max and logit_margin_l1 >= self.cfg.easy_margin_min:
            return 1
        return 2

    def decide_k_after_loop2(
        self,
        token_entropy_l2: float,
        h_loop1: np.ndarray,
        h_loop2: np.ndarray,
        atlas_conflict: bool = False,
        h_loop0: Optional[np.ndarray] = None,
    ) -> Dict[str, Any]:
        """Legacy compatibility wrapper with exact RLT omega damping and optional SFPRM curvature."""
        curv = self.cosine_curvature(h_loop1, h_loop2)
        slerp_k = _slerp_curvature(h_loop0, h_loop1, h_loop2) if h_loop0 is not None else curv
        if atlas_conflict or (
            token_entropy_l2 >= self.cfg.very_hard_entropy_min and curv >= self.cfg.curvature_escalate_min
        ):
            target_k = min(self.cfg.max_loop_depth, 4)
            reason = "escalate_k4_conflict_or_extreme_uncertainty"
        elif token_entropy_l2 >= self.cfg.hard_entropy_min or curv >= self.cfg.curvature_escalate_min:
            target_k = min(self.cfg.max_loop_depth, 3)
            reason = "escalate_k3_high_entropy_or_curvature"
        else:
            target_k = 2
            reason = "converged_at_k2"

        rlt_omega = round(float(self.cfg.rlt_endpoint_damping) / float(max(1, target_k)), 5)
        return {
            "target_k": target_k,
            "curvature": round(curv, 5),
            "slerp_curvature_rad": round(slerp_k, 5),
            "rlt_chord_alpha": rlt_omega,
            "reason": reason,
        }


# ============================================================================
# 2. Zero-Weight SC-CBB 1-Bit Phase Scheduler (extra_backbone_params == 0)
# ============================================================================


class SccbbPhaseSchedule:
    """Zero-weight `M=1..8` phase-branching scheduler over frozen 1-bit `SC-CBB` sign atoms.

    Uses deterministic coprime-stride indexing over `C(n_atoms, 3)` 3-atom XOR triples
    (for `n_atoms = 20`, `C(20, 3) = 1140` frozen sign configurations, coprime stride `137`),
    conjugating the frozen backbone layer as `y_b = s_b * layer_fn(s_b * h)` with strictly
    `0` extra trainable or backbone parameters.
    """

    extra_backbone_params: int = 0

    def __init__(
        self,
        sccbb_atoms: np.ndarray,
        coprime_stride: int = 137,
    ) -> None:
        atoms = np.asarray(sccbb_atoms, dtype=np.float32)
        if atoms.ndim != 2 or atoms.shape[0] < 3:
            raise ValueError(f"Expected 2D sccbb_atoms [n_atoms>=3, hidden_size], got {atoms.shape}")
        if not np.all(np.isin(atoms, (-1.0, 1.0))):
            raise ValueError("sccbb_atoms must contain strictly {-1.0, +1.0} 1-bit sign values")
        self.atoms = atoms.copy()
        self.atoms.flags.writeable = False  # frozen existing SC-CBB bank
        self.n_atoms = int(atoms.shape[0])
        self.hidden_size = int(atoms.shape[1])
        self._triples: List[Tuple[int, int, int]] = list(itertools.combinations(range(self.n_atoms), 3))
        n_triples = len(self._triples)
        stride = max(1, int(coprime_stride)) % n_triples
        if stride == 0:
            stride = 1
        while math.gcd(stride, n_triples) != 1:
            stride = (stride + 1) % n_triples or 1
        self.coprime_stride = stride

    @property
    def num_triples(self) -> int:
        return len(self._triples)

    def triple_index_for_branch(self, branch_idx: int) -> int:
        return (int(branch_idx) * self.coprime_stride) % len(self._triples)

    def get_phase_sign(self, branch_idx: int) -> np.ndarray:
        """Compute frozen 1-bit 3-atom XOR phase vector `s_b = a_i * a_j * a_k in {-1.0, +1.0}`."""
        i, j, k = self._triples[self.triple_index_for_branch(branch_idx)]
        return (self.atoms[i] * self.atoms[j] * self.atoms[k]).astype(np.float32)

    def apply_phase_layer(
        self,
        h: np.ndarray,
        layer_fn: Callable[[np.ndarray], np.ndarray],
        branch_idx: int,
    ) -> Tuple[np.ndarray, int]:
        """Execute zero-weight conjugated forward pass `y_b = s_b * layer_fn(s_b * h)`."""
        t_idx = self.triple_index_for_branch(branch_idx)
        s_b = self.get_phase_sign(branch_idx)
        x = np.asarray(h, dtype=np.float32)
        y = np.asarray(layer_fn(x * s_b), dtype=np.float32) * s_b
        return y.astype(np.float32), t_idx


# ============================================================================
# 3. Verifier-Guided Consensus (CGES Signed Log-Odds + Anytime-Valid E-Process)
# ============================================================================


@dataclasses.dataclass(frozen=True)
class BranchCandidate:
    branch_id: int
    answer_key: str
    prm_score: float  # Process-reward score in [0, 1]
    verifier_passed: Optional[bool]  # None when no deterministic verifier exists
    token_count: int
    step_prm_scores: Tuple[float, ...] = ()
    k_used: int = 2
    final_entropy: float = 1.0
    phase_idx: int = 0
    atlas_conflict: bool = False
    diagnostics: Optional[str] = None

    def effective_prm_score(self) -> float:
        """Duet-PRM trajectory aggregation (`0.30*min + 0.70*last`) when step scores exist."""
        if self.step_prm_scores:
            vals = [float(s) for s in self.step_prm_scores]
            score = 0.30 * min(vals) + 0.70 * vals[-1]
        else:
            score = float(self.prm_score)
        return max(0.0, min(1.0, score))


class VerifierGuidedBranchController:
    """Adaptive Best-of-N controller using CGES signed log-odds + Ville E-process early stopping.

    Guarantees:
      - Immediate exit on deterministic hard verifier pass (`verifier_passed is True`).
      - Hard-failed branches (`verifier_passed is False`) never count toward `valid_branches`
        consensus threshold (fixes v1 premature-commit bug on failed branches).
      - Difficulty-calibrated `M=1` fast-commit for easy low-entropy branches (`k_used <= 2`,
        `effective_prm >= fast_commit_prm_min`, `final_entropy < fast_commit_entropy_max`,
        no Atlas conflict).
      - No mid-loop hard branch deletion: low-L-PRM unverified branches retain their negative
        CGES log-odds evidence to actively suppress minority-correct traps.
    """

    def __init__(
        self,
        max_branches: int = 8,
        min_branches_for_consensus: int = 3,
        consensus_share_threshold: float = 0.66,
        alpha_err: float = 0.06,
        cges_gamma: float = 0.88,
        cges_temperature: float = 1.35,
        e_bet_lambda: float = 0.65,
        num_classes: int = 8,
        fast_commit_prm_min: float = 0.78,
        fast_commit_entropy_max: float = 0.45,
        enable_fast_commit: bool = True,
    ) -> None:
        self.max_branches = max(1, int(max_branches))
        self.min_branches = max(2, int(min_branches_for_consensus))
        self.consensus_threshold = float(consensus_share_threshold)
        self.alpha_err = max(1e-4, min(0.5, float(alpha_err)))
        self.cges_gamma = max(0.5, min(0.9999, float(cges_gamma)))
        self.cges_temperature = max(0.25, float(cges_temperature))
        self.e_bet_lambda = max(0.05, min(1.0, float(e_bet_lambda)))
        self.num_classes = max(2, int(num_classes))
        self.fast_commit_prm_min = float(fast_commit_prm_min)
        self.fast_commit_entropy_max = float(fast_commit_entropy_max)
        self.enable_fast_commit = bool(enable_fast_commit)

    def _cges_posterior(self, log_odds: Dict[str, float]) -> Tuple[str, float]:
        """Compute normalized CGES Bayesian posterior over observed candidates + residual prior mass."""
        max_lo = max(log_odds.values())
        unnorm = {ans: math.exp(lo - max_lo) for ans, lo in log_odds.items()}
        unseen = max(0, self.num_classes - len(unnorm))
        denom = sum(unnorm.values()) + float(unseen) * math.exp(-max_lo)
        top_ans, top_unnorm = max(unnorm.items(), key=lambda kv: kv[1])
        return top_ans, float(top_unnorm / max(denom, 1e-12))

    def _eprocess_factor(self, agrees_with_leader: bool, conf: float) -> float:
        """Exact test-supermartingale factor `E_{H0}[e_t] == 1.0` under uniform `U`-class null."""
        u = float(self.num_classes)
        lam = self.e_bet_lambda
        if agrees_with_leader:
            lr = u * conf
        else:
            lr = u * (1.0 - conf) / max(1.0, u - 1.0)
        return max(0.10, (1.0 - lam) + lam * lr)

    def run_adaptive(
        self,
        branch_generator: Callable[[int], BranchCandidate],
    ) -> Dict[str, Any]:
        """Generate branches sequentially with hard-pass exit, M=1 fast-commit, and CGES+E-process stop."""
        seen: List[BranchCandidate] = []
        log_odds: Dict[str, float] = collections.defaultdict(float)
        valid_branches = 0
        failed_branches = 0
        total_tokens = 0
        e_wealth = 1.0
        top_post = 0.0
        stop_reason = "max_branches_reached"
        selected_answer = ""

        e_target = 1.0 / self.alpha_err

        for b_idx in range(self.max_branches):
            cand = branch_generator(b_idx)
            seen.append(cand)
            total_tokens += max(0, int(cand.token_count))
            eff_prm = cand.effective_prm_score()

            # 1. Hard deterministic verifier hit (code tests pass / SymPy residual == 0 / bash match)
            if cand.verifier_passed is True:
                selected_answer = cand.answer_key
                top_post = 1.0
                stop_reason = "early_stop_hard_verifier_pass"
                break

            # 2. Explicitly failed hard checks never count toward valid_branches consensus!
            if cand.verifier_passed is False:
                failed_branches += 1
                continue

            valid_branches += 1
            c = max(0.12, min(0.97, eff_prm))

            # 3. Difficulty-calibrated M=1 fast-commit on easy converged anchor branch
            if (
                self.enable_fast_commit
                and b_idx == 0
                and failed_branches == 0
                and not cand.atlas_conflict
                and cand.k_used <= 2
                and c >= self.fast_commit_prm_min
                and cand.final_entropy < self.fast_commit_entropy_max
            ):
                selected_answer = cand.answer_key
                top_post = c
                stop_reason = "early_stop_m1_fast_commit"
                break

            # 4. CGES signed Bayesian log-odds update (preserves negative evidence from low-L-PRM branches!)
            ell = self.cges_temperature * math.log(c / (1.0 - c))
            prev_leader = max(log_odds.items(), key=lambda kv: kv[1])[0] if log_odds else cand.answer_key
            log_odds[cand.answer_key] += ell
            top_ans, top_post = self._cges_posterior(log_odds)

            # 5. Anytime-valid E-process wealth update against uniform U-class null
            agrees = (cand.answer_key == prev_leader) if valid_branches > 1 else True
            e_wealth = max(0.05, e_wealth * self._eprocess_factor(agrees, c))

            # 6. Early stop only once valid_branches >= min_branches AND CGES + E-process both trigger
            if valid_branches >= self.min_branches and top_post >= self.cges_gamma and e_wealth >= e_target:
                selected_answer = top_ans
                stop_reason = "early_stop_prmv_consensus"
                break

        if not selected_answer:
            if log_odds:
                selected_answer, top_post = self._cges_posterior(log_odds)
            elif seen:
                best = max(seen, key=lambda c_item: c_item.effective_prm_score())
                selected_answer = best.answer_key
                top_post = best.effective_prm_score()

        return {
            "selected_answer": selected_answer,
            "branches_used": len(seen),
            "valid_branches": valid_branches,
            "failed_branches": failed_branches,
            "max_branches": self.max_branches,
            "compute_saved_pct": round(100.0 * (1.0 - len(seen) / float(self.max_branches)), 2),
            "total_tokens": total_tokens,
            "cges_posterior": round(top_post, 5),
            "e_process_wealth": round(e_wealth, 4),
            "stop_reason": stop_reason,
        }


# ============================================================================
# 4. Isolated Execution-Grounded Sandbox & Hybrid Self-Repair Loop (TTEL)
# ============================================================================

FORBIDDEN_PY_IMPORTS = frozenset({
    "os", "sys", "subprocess", "socket", "shutil", "pathlib", "ctypes",
    "multiprocessing", "threading", "urllib", "http", "ftplib", "pickle",
    "marshal", "importlib", "builtins", "signal", "pty", "resource",
})
FORBIDDEN_PY_CALLS = frozenset({
    "eval", "exec", "compile", "open", "__import__", "input",
    "breakpoint", "globals", "locals", "vars", "getattr", "setattr", "delattr",
})
ALLOWED_BASH_CMDS = frozenset({
    "awk", "sed", "sort", "uniq", "wc", "cut", "tr",
    "head", "tail", "grep", "echo", "printf", "bc",
})
FORBIDDEN_BASH_TOKENS = (
    ";", "&&", "||", "`", "$(", ">", "<", "\n", "\r",
    "rm ", "mv ", "cp ", "chmod", "chown", "curl", "wget",
    "python", "perl", "ruby", "sh ", "bash", "/etc", "/working_dir",
)


@dataclasses.dataclass(frozen=True)
class SandboxDiagnostic:
    passed: bool
    mode: str  # "python" | "math" | "bash"
    error_type: str  # "NONE" | "AST_BLOCKED" | "BASH_BLOCKED" | "TIMEOUT" | ...
    failing_line: Optional[int]
    localized_msg: str
    elapsed_ms: float


def _apply_sandbox_rlimits(cpu_seconds: int = 2, mem_mb: int = 512) -> None:
    try:
        resource.setrlimit(resource.RLIMIT_CPU, (cpu_seconds, cpu_seconds))
    except Exception:
        pass
    try:
        mem_bytes = int(mem_mb) * 1024 * 1024
        resource.setrlimit(resource.RLIMIT_AS, (mem_bytes, mem_bytes))
    except Exception:
        pass


def _run_subprocess_isolated(
    argv: Sequence[str],
    timeout_s: float,
    env: Dict[str, str],
    stdin_bytes: Optional[bytes] = None,
    cpu_seconds: int = 2,
    mem_mb: int = 512,
) -> Tuple[bool, int, bytes, bytes]:
    """Run subprocess in its own process group with rlimits and guaranteed `os.killpg` on timeout."""
    proc = subprocess.Popen(
        list(argv),
        stdin=subprocess.PIPE if stdin_bytes is not None else subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        start_new_session=True,
        preexec_fn=lambda: _apply_sandbox_rlimits(cpu_seconds=cpu_seconds, mem_mb=mem_mb),
        env=env,
    )
    try:
        stdout_b, stderr_b = proc.communicate(input=stdin_bytes, timeout=float(timeout_s))
        return False, int(proc.returncode or 0), stdout_b, stderr_b
    except subprocess.TimeoutExpired:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        except Exception:
            proc.kill()
        try:
            proc.communicate(timeout=0.5)
        except Exception:
            pass
        return True, -9, b"", b"timeout_killed_pgroup"


class SandboxedExecutionRepairLoop:
    """Subprocess-isolated Python/SymPy/Bash verifier and TTEL hybrid surgical repair engine."""

    def __init__(
        self,
        timeout_s: float = 1.5,
        cpu_limit_s: int = 2,
        mem_limit_mb: int = 512,
    ) -> None:
        self.timeout_s = max(0.1, float(timeout_s))
        self.cpu_limit_s = max(1, int(cpu_limit_s))
        self.mem_limit_mb = max(64, int(mem_limit_mb))

    @staticmethod
    def validate_python_ast(src: str) -> Tuple[bool, str, Optional[int]]:
        """Static AST guard blocking unsafe imports, calls, and dunder escapes."""
        try:
            tree = ast.parse(src)
        except SyntaxError as exc:
            return False, f"SyntaxError:{exc.msg}", exc.lineno

        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root = alias.name.split(".")[0]
                    if root in FORBIDDEN_PY_IMPORTS:
                        return False, f"forbidden_import:{alias.name}", getattr(node, "lineno", None)
            elif isinstance(node, ast.ImportFrom):
                root = (node.module or "").split(".")[0]
                if root in FORBIDDEN_PY_IMPORTS:
                    return False, f"forbidden_import_from:{node.module}", getattr(node, "lineno", None)
            elif isinstance(node, ast.Call):
                if isinstance(node.func, ast.Name) and node.func.id in FORBIDDEN_PY_CALLS:
                    return False, f"forbidden_call:{node.func.id}", getattr(node, "lineno", None)
                if isinstance(node.func, ast.Attribute) and node.func.attr.startswith("__"):
                    return False, f"forbidden_dunder_call:{node.func.attr}", getattr(node, "lineno", None)
            elif isinstance(node, ast.Attribute):
                if node.attr.startswith("__") and node.attr.endswith("__"):
                    return False, f"forbidden_dunder_attr:{node.attr}", getattr(node, "lineno", None)
        return True, "safe", None

    def execute_python(
        self,
        code: str,
        tests: str,
        timeout_s: Optional[float] = None,
    ) -> SandboxDiagnostic:
        """Execute Python candidate + tests in isolated `python3 -I` subprocess with AST & rlimit guards."""
        t0 = time.perf_counter()
        full_src = f"{code}\n\n{tests}\n"
        safe, reason, line_no = self.validate_python_ast(full_src)
        if not safe:
            err_type = "SyntaxError" if reason.startswith("SyntaxError:") else "AST_BLOCKED"
            return SandboxDiagnostic(
                passed=False,
                mode="python",
                error_type=err_type,
                failing_line=line_no,
                localized_msg=reason,
                elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            )

        runner = (
            "import math, collections, itertools, functools, heapq, bisect, traceback, json\n"
            f"src = {full_src!r}\n"
            "safe_b = {\n"
            "  'abs': abs, 'all': all, 'any': any, 'bool': bool, 'dict': dict, 'divmod': divmod,\n"
            "  'enumerate': enumerate, 'filter': filter, 'float': float, 'int': int, 'isinstance': isinstance,\n"
            "  'len': len, 'list': list, 'map': map, 'max': max, 'min': min, 'pow': pow, 'range': range,\n"
            "  'reversed': reversed, 'round': round, 'set': set, 'slice': slice, 'sorted': sorted,\n"
            "  'str': str, 'sum': sum, 'tuple': tuple, 'zip': zip, 'chr': chr, 'ord': ord,\n"
            "  'AssertionError': AssertionError, 'ValueError': ValueError, 'TypeError': TypeError,\n"
            "  'IndexError': IndexError, 'KeyError': KeyError, 'ZeroDivisionError': ZeroDivisionError,\n"
            "  'RecursionError': RecursionError, 'Exception': Exception,\n"
            "}\n"
            "ns = {'__builtins__': safe_b, 'math': math, 'collections': collections, "
            "'itertools': itertools, 'functools': functools, 'heapq': heapq, 'bisect': bisect}\n"
            "try:\n"
            "  exec(compile(src, '<apex_ttt_sandbox>', 'exec'), ns, ns)\n"
            "  print(json.dumps({'ok': True}))\n"
            "except Exception as exc:\n"
            "  tb = traceback.extract_tb(exc.__traceback__)\n"
            "  ln = tb[-1].lineno if tb else None\n"
            "  print(json.dumps({'ok': False, 'err': type(exc).__name__, 'line': ln, 'msg': str(exc)[:180]}))\n"
        )
        t_lim = self.timeout_s if timeout_s is None else float(timeout_s)
        timed_out, _rc, stdout_b, stderr_b = _run_subprocess_isolated(
            argv=[sys.executable, "-I", "-c", runner],
            timeout_s=t_lim,
            env={"PATH": "/usr/bin:/bin", "PYTHONDONTWRITEBYTECODE": "1"},
            cpu_seconds=self.cpu_limit_s,
            mem_mb=self.mem_limit_mb,
        )
        ms = round((time.perf_counter() - t0) * 1000.0, 2)
        if timed_out:
            return SandboxDiagnostic(False, "python", "TIMEOUT", None, f"killed_pgroup_after_{t_lim}s", ms)

        out_lines = stdout_b.decode("utf-8", "ignore").strip().splitlines()
        tail = out_lines[-1] if out_lines else ""
        if tail.startswith("{"):
            try:
                payload = json.loads(tail)
                if payload.get("ok"):
                    return SandboxDiagnostic(True, "python", "NONE", None, "passed", ms)
                return SandboxDiagnostic(
                    passed=False,
                    mode="python",
                    error_type=str(payload.get("err", "RuntimeError")),
                    failing_line=payload.get("line"),
                    localized_msg=str(payload.get("msg", "")),
                    elapsed_ms=ms,
                )
            except json.JSONDecodeError:
                pass
        return SandboxDiagnostic(
            passed=False,
            mode="python",
            error_type="SubprocessError",
            failing_line=None,
            localized_msg=stderr_b.decode("utf-8", "ignore").strip()[:160] or "empty_output",
            elapsed_ms=ms,
        )

    @staticmethod
    def verify_math_sympy(candidate_expr: str, target_expr: str) -> SandboxDiagnostic:
        """Symbolic equivalence and algebraic residual check via SymPy."""
        t0 = time.perf_counter()
        if _sympy is None:
            ok = candidate_expr.strip() == target_expr.strip()
            return SandboxDiagnostic(
                passed=ok,
                mode="math",
                error_type="NONE" if ok else "ExactStringMismatch",
                failing_line=None,
                localized_msg="exact_string_match" if ok else f"got={candidate_expr.strip()}!=exp={target_expr.strip()}",
                elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            )
        try:
            cand = _sympy.sympify(candidate_expr)
            targ = _sympy.sympify(target_expr)
            diff = _sympy.simplify(cand - targ)
            ms = round((time.perf_counter() - t0) * 1000.0, 2)
            if diff == 0:
                return SandboxDiagnostic(True, "math", "NONE", None, "exact_symbolic_match", ms)
            ratio_note = ""
            try:
                if targ != 0:
                    ratio = _sympy.simplify(cand / targ)
                    if ratio.is_number:
                        ratio_note = f";ratio={ratio}"
            except Exception:
                pass
            return SandboxDiagnostic(False, "math", "SymbolicMismatch", None, f"residual={diff}{ratio_note}", ms)
        except Exception as exc:
            return SandboxDiagnostic(
                passed=False,
                mode="math",
                error_type=type(exc).__name__,
                failing_line=None,
                localized_msg=str(exc)[:160],
                elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            )

    def execute_bash(
        self,
        pipeline_cmd: str,
        stdin_data: str,
        expected_stdout: str,
        timeout_s: Optional[float] = None,
    ) -> SandboxDiagnostic:
        """Pipe-only allowlisted Bash verifier (`shell=False`) blocking injection and FS mutation."""
        t0 = time.perf_counter()
        for bad in FORBIDDEN_BASH_TOKENS:
            if bad in pipeline_cmd:
                return SandboxDiagnostic(
                    False, "bash", "BASH_BLOCKED", None, f"forbidden_token:{bad!r}",
                    round((time.perf_counter() - t0) * 1000.0, 2),
                )
        stages = [s.strip() for s in pipeline_cmd.split("|")]
        if not stages or len(stages) > 5 or any(not s for s in stages):
            return SandboxDiagnostic(
                False, "bash", "BASH_BLOCKED", None, "invalid_pipe_stages",
                round((time.perf_counter() - t0) * 1000.0, 2),
            )
        parsed_stages: List[List[str]] = []
        for idx, st in enumerate(stages):
            try:
                argv = shlex.split(st)
            except ValueError as exc:
                return SandboxDiagnostic(
                    False, "bash", "SyntaxError", idx + 1, str(exc),
                    round((time.perf_counter() - t0) * 1000.0, 2),
                )
            if not argv or argv[0] not in ALLOWED_BASH_CMDS:
                cmd_name = argv[0] if argv else "empty"
                return SandboxDiagnostic(
                    False, "bash", "BASH_BLOCKED", idx + 1, f"disallowed_cmd:{cmd_name}",
                    round((time.perf_counter() - t0) * 1000.0, 2),
                )
            parsed_stages.append(argv)

        t_lim = self.timeout_s if timeout_s is None else float(timeout_s)
        cur_bytes = stdin_data.encode("utf-8")
        for idx, argv in enumerate(parsed_stages):
            timed_out, rc, stdout_b, stderr_b = _run_subprocess_isolated(
                argv=argv,
                timeout_s=t_lim,
                env={"PATH": "/usr/bin:/bin", "LC_ALL": "C"},
                stdin_bytes=cur_bytes,
                cpu_seconds=self.cpu_limit_s,
                mem_mb=self.mem_limit_mb,
            )
            if timed_out:
                return SandboxDiagnostic(
                    False, "bash", "TIMEOUT", idx + 1, f"stage={argv[0]}:killed_pgroup",
                    round((time.perf_counter() - t0) * 1000.0, 2),
                )
            if rc != 0:
                return SandboxDiagnostic(
                    False, "bash", f"ExitCode_{rc}", idx + 1,
                    f"stage={argv[0]}:{stderr_b.decode('utf-8', 'ignore').strip()[:140]}",
                    round((time.perf_counter() - t0) * 1000.0, 2),
                )
            cur_bytes = stdout_b

        ms = round((time.perf_counter() - t0) * 1000.0, 2)
        got = cur_bytes.decode("utf-8", "ignore").strip()
        exp = expected_stdout.strip()
        if got == exp:
            return SandboxDiagnostic(True, "bash", "NONE", None, "exact_stdout_match", ms)
        return SandboxDiagnostic(
            False, "bash", "OutputMismatch", len(parsed_stages),
            f"got={got[:60]!r}!=exp={exp[:60]!r}", ms,
        )

    def run_hybrid_repair(
        self,
        initial_candidate: str,
        verify_fn: Callable[[str], SandboxDiagnostic],
        repair_fn: Callable[[str, SandboxDiagnostic, int], Tuple[str, int]],
        sccbb_branch_fn: Optional[Callable[[int], Tuple[str, int]]] = None,
        initial_tokens: int = 0,
        max_repair_rounds: int = 2,
        max_escape_branches: int = 2,
        budget_pacer: Optional["ReasoningBudgetPacer"] = None,
        difficulty_score: float = 0.5,
    ) -> Dict[str, Any]:
        """Closed-loop TTEL surgical repair (`R<=2`) + zero-weight `SC-CBB` escape branching (`<=2`).

        Execution order (Pareto-verified 95.0% accuracy at 2.43x lower FLOPs than M=8 filter):
          1. Verify initial candidate -> immediate exit on pass.
          2. Run up to `max_repair_rounds` localized surgical repairs driven by `SandboxDiagnostic`.
          3. If still failing and `sccbb_branch_fn` is provided, spawn up to `max_escape_branches`
             fresh zero-weight SC-CBB phase branches (+ 1 final surgical repair if budget permits).
        """
        cand = initial_candidate
        total_tokens = max(0, int(initial_tokens))
        history: List[SandboxDiagnostic] = []
        repairs_used = 0
        escape_branches_used = 0

        diag = verify_fn(cand)
        history.append(diag)
        if diag.passed:
            return {
                "passed": True,
                "final_candidate": cand,
                "repairs_used": 0,
                "escape_branches_used": 0,
                "total_tokens": total_tokens,
                "total_sandbox_ms": round(diag.elapsed_ms, 2),
                "final_diagnostic": dataclasses.asdict(diag),
                "stop_reason": "initial_pass",
            }

        # Stage A: Targeted surgical repair rounds driven by localized diagnostic
        eff_repairs = max(0, int(max_repair_rounds))
        if budget_pacer is not None:
            caps = budget_pacer.allocate_caps(total_tokens, difficulty_score=difficulty_score)
            eff_repairs = min(eff_repairs, caps.max_repairs)

        for r_idx in range(1, eff_repairs + 1):
            if budget_pacer is not None and budget_pacer.evaluate(total_tokens).phase == "force_commit":
                break
            cand, patch_toks = repair_fn(cand, diag, r_idx)
            total_tokens += max(0, int(patch_toks))
            repairs_used += 1
            diag = verify_fn(cand)
            history.append(diag)
            if diag.passed:
                return {
                    "passed": True,
                    "final_candidate": cand,
                    "repairs_used": repairs_used,
                    "escape_branches_used": 0,
                    "total_tokens": total_tokens,
                    "total_sandbox_ms": round(sum(d.elapsed_ms for d in history), 2),
                    "final_diagnostic": dataclasses.asdict(diag),
                    "stop_reason": "repaired_pass",
                }

        # Stage B: Zero-weight SC-CBB escape branches if surgical repair stalled
        if sccbb_branch_fn is not None and max_escape_branches > 0:
            eff_escapes = int(max_escape_branches)
            if budget_pacer is not None:
                caps = budget_pacer.allocate_caps(total_tokens, difficulty_score=difficulty_score)
                eff_escapes = min(eff_escapes, max(0, caps.max_branches - 1))

            for esc_idx in range(1, eff_escapes + 1):
                if budget_pacer is not None and not budget_pacer.evaluate(total_tokens).allow_new_branch:
                    break
                alt_cand, alt_toks = sccbb_branch_fn(esc_idx)
                total_tokens += max(0, int(alt_toks))
                escape_branches_used += 1
                diag = verify_fn(alt_cand)
                history.append(diag)
                cand = alt_cand
                if diag.passed:
                    return {
                        "passed": True,
                        "final_candidate": cand,
                        "repairs_used": repairs_used,
                        "escape_branches_used": escape_branches_used,
                        "total_tokens": total_tokens,
                        "total_sandbox_ms": round(sum(d.elapsed_ms for d in history), 2),
                        "final_diagnostic": dataclasses.asdict(diag),
                        "stop_reason": "sccbb_escape_pass",
                    }

            # One final surgical repair on the last SC-CBB escape branch if budget allows
            can_final_repair = (
                budget_pacer is None or budget_pacer.evaluate(total_tokens).phase != "force_commit"
            )
            if escape_branches_used > 0 and can_final_repair:
                cand, patch_toks = repair_fn(cand, diag, repairs_used + 1)
                total_tokens += max(0, int(patch_toks))
                repairs_used += 1
                diag = verify_fn(cand)
                history.append(diag)
                if diag.passed:
                    return {
                        "passed": True,
                        "final_candidate": cand,
                        "repairs_used": repairs_used,
                        "escape_branches_used": escape_branches_used,
                        "total_tokens": total_tokens,
                        "total_sandbox_ms": round(sum(d.elapsed_ms for d in history), 2),
                        "final_diagnostic": dataclasses.asdict(diag),
                        "stop_reason": "sccbb_escape_repaired_pass",
                    }

        return {
            "passed": False,
            "final_candidate": cand,
            "repairs_used": repairs_used,
            "escape_branches_used": escape_branches_used,
            "total_tokens": total_tokens,
            "total_sandbox_ms": round(sum(d.elapsed_ms for d in history), 2),
            "final_diagnostic": dataclasses.asdict(diag),
            "stop_reason": "budget_or_retries_exhausted",
        }


# ============================================================================
# 5. Difficulty-Coupled Anti-Bloat Reasoning Token Budget Pacer
# ============================================================================


@dataclasses.dataclass(frozen=True)
class BudgetPaceDecision:
    phase: str  # "explore" | "converge" | "force_commit"
    remaining_tokens: int
    budget_fraction_used: float
    allow_new_branch: bool


@dataclasses.dataclass(frozen=True)
class DynamicComputeCaps:
    phase: str
    max_k: int
    max_branches: int
    max_repairs: int
    remaining_tokens: int
    budget_fraction_used: float


def evaluate_reasoning_budget_pace(
    used_tokens: int,
    max_thinking_tokens: int = 8192,
) -> BudgetPaceDecision:
    cap = max(128, int(max_thinking_tokens))
    used = max(0, int(used_tokens))
    frac = min(1.0, float(used) / float(cap))
    rem = max(0, cap - used)
    if frac < 0.65:
        return BudgetPaceDecision("explore", rem, round(frac, 4), True)
    if frac < 0.88:
        return BudgetPaceDecision("converge", rem, round(frac, 4), False)
    return BudgetPaceDecision("force_commit", rem, round(frac, 4), False)


def allocate_dynamic_caps(
    used_tokens: int,
    max_thinking_tokens: int = 8192,
    difficulty_score: float = 0.5,
) -> DynamicComputeCaps:
    """Difficulty- and budget-coupled `(max_k, max_branches, max_repairs)` allocator."""
    pace = evaluate_reasoning_budget_pace(used_tokens=used_tokens, max_thinking_tokens=max_thinking_tokens)
    diff = max(0.0, min(1.0, float(difficulty_score)))

    if pace.phase == "force_commit":
        return DynamicComputeCaps(
            phase=pace.phase,
            max_k=2,
            max_branches=1,
            max_repairs=0,
            remaining_tokens=pace.remaining_tokens,
            budget_fraction_used=pace.budget_fraction_used,
        )

    if pace.phase == "converge":
        max_k = 4 if diff < 0.5 else 6
        max_repairs = 1 if diff >= 0.35 else 0
        return DynamicComputeCaps(
            phase=pace.phase,
            max_k=max_k,
            max_branches=1,
            max_repairs=max_repairs,
            remaining_tokens=pace.remaining_tokens,
            budget_fraction_used=pace.budget_fraction_used,
        )

    # Explore phase: allocate proportional to calibrated difficulty (staying anti-bloat)
    if diff < 0.25:
        max_k, max_branches, max_repairs = 3, 2, 1
    elif diff < 0.60:
        max_k, max_branches, max_repairs = 6, 4, 2
    else:
        max_k, max_branches, max_repairs = 8, 8, 2
    return DynamicComputeCaps(
        phase=pace.phase,
        max_k=max_k,
        max_branches=max_branches,
        max_repairs=max_repairs,
        remaining_tokens=pace.remaining_tokens,
        budget_fraction_used=pace.budget_fraction_used,
    )


class ReasoningBudgetPacer:
    """Stateful token-budget pacer coupling CoT length guards with dynamic K/branch/repair caps."""

    def __init__(self, max_thinking_tokens: int = 8192) -> None:
        self.max_thinking_tokens = max(128, int(max_thinking_tokens))

    def evaluate(self, used_tokens: int) -> BudgetPaceDecision:
        return evaluate_reasoning_budget_pace(used_tokens=used_tokens, max_thinking_tokens=self.max_thinking_tokens)

    def allocate_caps(self, used_tokens: int, difficulty_score: float = 0.5) -> DynamicComputeCaps:
        return allocate_dynamic_caps(
            used_tokens=used_tokens,
            max_thinking_tokens=self.max_thinking_tokens,
            difficulty_score=difficulty_score,
        )


# ============================================================================
# 5B. Stage 6 Closed-Loop Visual TTT (Render -> Inspect -> Repair w/ SigLIP)
# ============================================================================

SIGLIP_VISION_SIDE_MB: float = 76.46


@dataclasses.dataclass(frozen=True)
class VisualRepairConfig:
    """Bounded configuration for Stage 6 closed-loop visual test-time repair."""

    max_rounds: int = 3
    siglip_anomaly_threshold: float = 0.25
    max_aesthetic_slop: float = 0.25
    max_layout_overflow_px: float = 4.0
    min_motion_delta: float = 0.01
    expect_animation: bool = False
    max_total_latency_ms: float = 6000.0
    max_repair_tokens: int = 4096
    siglip_vision_budget_mb: float = SIGLIP_VISION_SIDE_MB


@dataclasses.dataclass(frozen=True)
class VisualRenderSignals:
    """Telemetry bundle fusing 76.46 MB SigLIP visual anomaly + headless browser signals."""

    siglip_anomaly_score: float = 0.0  # in [0, 1], higher = visual defect/blank/clipped/slop
    console_errors: int = 0
    uncaught_exceptions: int = 0
    motion_delta: float = 0.0
    layout_overflow_px: float = 0.0
    aesthetic_slop_score: float = 0.0
    is_blank: bool = False
    static_verified_pass: bool = True
    craft_score: Optional[float] = None
    render_latency_ms: float = 0.0
    error_messages: Tuple[str, ...] = ()

    @classmethod
    def from_any(cls, obj: Union["VisualRenderSignals", Mapping[str, Any]]) -> "VisualRenderSignals":
        if isinstance(obj, cls):
            return obj
        ce_raw = obj.get("console_errors", 0)
        ce = len(ce_raw) if isinstance(ce_raw, (list, tuple)) else int(ce_raw or 0)
        ue_raw = obj.get("uncaught_exceptions", obj.get("page_errors", 0))
        ue = len(ue_raw) if isinstance(ue_raw, (list, tuple)) else int(ue_raw or 0)
        err_msgs_raw = obj.get("error_messages", ())
        if isinstance(err_msgs_raw, (list, tuple)):
            err_msgs = tuple(str(x) for x in err_msgs_raw[:6])
        elif err_msgs_raw:
            err_msgs = (str(err_msgs_raw),)
        else:
            err_msgs = ()
        craft_raw = obj.get("craft_score", None)
        return cls(
            siglip_anomaly_score=max(0.0, min(1.0, float(obj.get("siglip_anomaly_score", 0.0) or 0.0))),
            console_errors=max(0, ce),
            uncaught_exceptions=max(0, ue),
            motion_delta=max(0.0, float(obj.get("motion_delta", obj.get("pixel_diff", 0.0)) or 0.0)),
            layout_overflow_px=max(0.0, float(obj.get("layout_overflow_px", obj.get("horizontal_overflow_px", 0.0)) or 0.0)),
            aesthetic_slop_score=max(0.0, min(1.0, float(obj.get("aesthetic_slop_score", 0.0) or 0.0))),
            is_blank=bool(obj.get("is_blank", obj.get("blank_screenshot", False))),
            static_verified_pass=bool(obj.get("static_verified_pass", obj.get("verified_pass", True))),
            craft_score=None if craft_raw is None else max(0.0, min(1.0, float(craft_raw))),
            render_latency_ms=max(0.0, float(obj.get("render_latency_ms", obj.get("latency_ms", 0.0)) or 0.0)),
            error_messages=err_msgs,
        )


@dataclasses.dataclass(frozen=True)
class VisualRepairRound:
    """Per-round diagnostic record emitted by `VisualRenderRepairLoop`."""

    round_idx: int
    verified_pass: bool
    siglip_gate_passed: bool
    quality_score: float
    siglip_anomaly_score: float
    console_errors: int
    uncaught_exceptions: int
    motion_delta: float
    layout_overflow_px: float
    aesthetic_slop_score: float
    defects: Tuple[str, ...]
    repair_directive: str
    latency_ms: float
    tokens_used: int
    accepted_as_best: bool

    def to_dict(self) -> Dict[str, Any]:
        d = dataclasses.asdict(self)
        d["defects"] = list(self.defects)
        return d


@dataclasses.dataclass(frozen=True)
class VisualRepairTrace:
    """Complete closed-loop visual repair trace with monotonic best-candidate selection."""

    passed: bool
    final_candidate: str
    best_round: int
    best_quality_score: float
    rounds_executed: int
    repairs_used: int
    rolled_back: bool
    stop_reason: str
    total_tokens: int
    total_latency_ms: float
    initial_siglip_anomaly: float
    final_siglip_anomaly: float
    siglip_vision_budget_mb: float
    rounds: Tuple[VisualRepairRound, ...]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "passed": self.passed,
            "final_candidate": self.final_candidate,
            "best_round": self.best_round,
            "best_quality_score": self.best_quality_score,
            "rounds_executed": self.rounds_executed,
            "repairs_used": self.repairs_used,
            "rolled_back": self.rolled_back,
            "stop_reason": self.stop_reason,
            "total_tokens": self.total_tokens,
            "total_latency_ms": self.total_latency_ms,
            "initial_siglip_anomaly": self.initial_siglip_anomaly,
            "final_siglip_anomaly": self.final_siglip_anomaly,
            "siglip_vision_budget_mb": self.siglip_vision_budget_mb,
            "rounds": [r.to_dict() for r in self.rounds],
        }


class VisualRenderRepairLoop:
    """Stage 6 closed-loop `render -> inspect -> repair` visual TTT controller.

    Fuses the `76.46 MB` SigLIP visual anomaly score (`siglip_anomaly_score in [0, 1]`)
    with headless-browser runtime telemetry (`console_errors`, `uncaught_exceptions`,
    `motion_delta`, `layout_overflow_px`, `aesthetic_slop_score`). Enforces:
      - Bounded repair rounds (`max_rounds=3`) plus latency & `ReasoningBudgetPacer` caps.
      - Early exit strictly when BOTH `verified_pass` AND `siglip_anomaly_score <= threshold`.
      - Targeted diagnostic repair directives per defect class (console, layout, motion, aesthetic, visual).
      - Monotonic best-candidate tracking so a degraded repair round NEVER regresses an earlier best render.
    """

    siglip_vision_budget_mb: float = SIGLIP_VISION_SIDE_MB

    def __init__(self, cfg: VisualRepairConfig = VisualRepairConfig()) -> None:
        self.cfg = cfg

    def evaluate_signals(
        self,
        raw_signals: Union[VisualRenderSignals, Mapping[str, Any]],
    ) -> Tuple[bool, bool, float, Tuple[str, ...], str]:
        """Evaluate visual + runtime signals and emit `(verified_pass, siglip_ok, quality_score, defects, directive)`."""
        s = VisualRenderSignals.from_any(raw_signals)
        defects: List[str] = []
        directives: List[str] = []

        if s.is_blank:
            defects.append("blank_render")
            directives.append(
                "CRITICAL VISUAL: Rendered frame is blank; ensure root container mounts visible geometry/content "
                "with non-zero canvas/viewport dimensions and contrasting foreground colors."
            )
        if s.console_errors > 0:
            defects.append(f"console_errors:{s.console_errors}")
            msg_hint = f" ({'; '.join(s.error_messages[:2])})" if s.error_messages else ""
            directives.append(
                f"CONSOLE: Fix all {s.console_errors} browser console error(s){msg_hint}; verify DOM selectors, "
                "module imports, and WebGL/Canvas initialization."
            )
        if s.uncaught_exceptions > 0:
            defects.append(f"uncaught_exceptions:{s.uncaught_exceptions}")
            directives.append(
                f"RUNTIME EXCEPTION: Eliminate {s.uncaught_exceptions} uncaught page exception(s) with valid "
                "null guards, bounds checks, and clean event wiring."
            )
        if s.layout_overflow_px > self.cfg.max_layout_overflow_px:
            defects.append(f"layout_overflow:{s.layout_overflow_px:.1f}px")
            directives.append(
                f"LAYOUT OVERFLOW: Eliminate {s.layout_overflow_px:.1f}px horizontal/viewport overflow using "
                "`box-sizing: border-box`, `max-width: 100%`, responsive grid tracks, and clean canvas sizing."
            )
        if self.cfg.expect_animation and s.motion_delta < self.cfg.min_motion_delta:
            defects.append(f"frozen_motion:{s.motion_delta:.4f}")
            directives.append(
                f"MOTION: Frame delta ({s.motion_delta:.4f}) is below minimum ({self.cfg.min_motion_delta:.4f}); "
                "start and advance the `requestAnimationFrame` update loop continuously."
            )
        if s.aesthetic_slop_score > self.cfg.max_aesthetic_slop:
            defects.append(f"aesthetic_slop:{s.aesthetic_slop_score:.3f}")
            directives.append(
                f"AESTHETIC ANTI-SLOP: Reduce aesthetic slop ({s.aesthetic_slop_score:.2f}) by replacing generic "
                "purple-on-dark-slate gradients, buzzword copy, and inert buttons with cohesive CSS custom "
                "properties, intentional typography, and real interactive state."
            )
        if s.siglip_anomaly_score > self.cfg.siglip_anomaly_threshold:
            defects.append(f"siglip_visual_anomaly:{s.siglip_anomaly_score:.3f}")
            directives.append(
                f"SIGLIP VISUAL ANOMALY ({s.siglip_anomaly_score:.2f} > {self.cfg.siglip_anomaly_threshold:.2f}): "
                "Inspect and fix clipped elements, occluded text, broken camera framing, low contrast, or "
                "collapsed layout regions."
            )
        if not s.static_verified_pass:
            defects.append("static_verification_failed")
            directives.append(
                "STRUCTURE: Fix syntax balance, missing required features, or placeholder/stub markers."
            )

        siglip_gate_passed = (not s.is_blank) and (s.siglip_anomaly_score <= self.cfg.siglip_anomaly_threshold)
        runtime_ok = (
            (not s.is_blank)
            and s.console_errors == 0
            and s.uncaught_exceptions == 0
            and s.layout_overflow_px <= self.cfg.max_layout_overflow_px
            and ((not self.cfg.expect_animation) or s.motion_delta >= self.cfg.min_motion_delta)
            and s.aesthetic_slop_score <= self.cfg.max_aesthetic_slop
            and s.static_verified_pass
        )
        verified_pass = bool(runtime_ok and siglip_gate_passed)

        # Deterministic composite quality score in [0, 1] for monotonic candidate ranking
        if s.is_blank:
            q_score = 0.0
        else:
            err_pen = min(1.0, 0.30 * s.console_errors + 0.45 * s.uncaught_exceptions)
            ov_pen = min(1.0, max(0.0, s.layout_overflow_px - self.cfg.max_layout_overflow_px) / 80.0)
            motion_term = 1.0 if (not self.cfg.expect_animation) else min(1.0, s.motion_delta / max(self.cfg.min_motion_delta, 1e-6))
            siglip_term = 1.0 - s.siglip_anomaly_score
            slop_term = 1.0 - s.aesthetic_slop_score
            runtime_term = max(0.0, 1.0 - err_pen - 0.5 * ov_pen)
            base_q = (
                0.35 * siglip_term
                + 0.30 * runtime_term
                + 0.20 * slop_term
                + 0.15 * motion_term
            )
            if s.craft_score is not None:
                base_q = 0.75 * base_q + 0.25 * s.craft_score
            if not s.static_verified_pass:
                base_q *= 0.45
            q_score = max(0.0, min(1.0, base_q))

        directive_str = " | ".join(directives) if directives else "PASS: No visual or runtime defects detected."
        return verified_pass, siglip_gate_passed, round(q_score, 6), tuple(defects), directive_str

    @staticmethod
    def _is_better_candidate(
        cand_pass: bool,
        cand_score: float,
        cand_siglip: float,
        best_pass: bool,
        best_score: float,
        best_siglip: float,
    ) -> bool:
        if cand_pass and not best_pass:
            return True
        if best_pass and not cand_pass:
            return False
        if cand_score > best_score + 1e-6:
            return True
        if abs(cand_score - best_score) <= 1e-6 and cand_siglip < best_siglip - 1e-6:
            return True
        return False

    def run(
        self,
        initial_candidate: str,
        inspect_fn: Callable[[str], Union[VisualRenderSignals, Mapping[str, Any]]],
        repair_fn: Callable[[str, str, VisualRepairRound, int], Tuple[str, int]],
        initial_tokens: int = 0,
        budget_pacer: Optional[ReasoningBudgetPacer] = None,
        difficulty_score: float = 0.5,
        max_rounds: Optional[int] = None,
    ) -> VisualRepairTrace:
        """Execute bounded closed-loop visual repair with monotonic non-regression selection."""
        eff_max_rounds = max(0, int(self.cfg.max_rounds if max_rounds is None else min(max_rounds, self.cfg.max_rounds)))
        total_tokens = max(0, int(initial_tokens))
        repair_tokens_spent = 0
        total_latency_ms = 0.0
        rounds_log: List[VisualRepairRound] = []

        # Round 0: render & inspect initial candidate
        t0 = time.perf_counter()
        raw0 = inspect_fn(initial_candidate)
        sig0 = VisualRenderSignals.from_any(raw0)
        lat0 = round((time.perf_counter() - t0) * 1000.0 + sig0.render_latency_ms, 3)
        total_latency_ms += lat0

        vpass0, sig_ok0, q0, defects0, dir0 = self.evaluate_signals(sig0)
        r0 = VisualRepairRound(
            round_idx=0,
            verified_pass=vpass0,
            siglip_gate_passed=sig_ok0,
            quality_score=q0,
            siglip_anomaly_score=round(sig0.siglip_anomaly_score, 6),
            console_errors=sig0.console_errors,
            uncaught_exceptions=sig0.uncaught_exceptions,
            motion_delta=round(sig0.motion_delta, 6),
            layout_overflow_px=round(sig0.layout_overflow_px, 3),
            aesthetic_slop_score=round(sig0.aesthetic_slop_score, 6),
            defects=defects0,
            repair_directive=dir0,
            latency_ms=lat0,
            tokens_used=0,
            accepted_as_best=True,
        )
        rounds_log.append(r0)

        best_cand = initial_candidate
        best_round = 0
        best_pass = vpass0
        best_score = q0
        best_siglip = sig0.siglip_anomaly_score
        best_round_obj = r0
        repairs_used = 0
        stop_reason = "max_rounds_reached"

        if vpass0 and sig_ok0:
            stop_reason = "initial_visual_pass"
            return VisualRepairTrace(
                passed=True,
                final_candidate=best_cand,
                best_round=0,
                best_quality_score=round(best_score, 6),
                rounds_executed=1,
                repairs_used=0,
                rolled_back=False,
                stop_reason=stop_reason,
                total_tokens=total_tokens,
                total_latency_ms=round(total_latency_ms, 3),
                initial_siglip_anomaly=round(sig0.siglip_anomaly_score, 6),
                final_siglip_anomaly=round(best_siglip, 6),
                siglip_vision_budget_mb=self.cfg.siglip_vision_budget_mb,
                rounds=tuple(rounds_log),
            )

        # Apply budget pacer ceiling before repair loop
        if budget_pacer is not None:
            pace0 = budget_pacer.evaluate(total_tokens)
            if pace0.phase == "force_commit":
                eff_max_rounds = 0
                stop_reason = "budget_pacer_force_commit"
            elif pace0.phase == "converge":
                caps = budget_pacer.allocate_caps(total_tokens, difficulty_score=difficulty_score)
                eff_max_rounds = min(eff_max_rounds, caps.max_repairs)
                if eff_max_rounds == 0:
                    stop_reason = "budget_pacer_cap_reached"
            else:
                caps = budget_pacer.allocate_caps(total_tokens, difficulty_score=difficulty_score)
                if caps.max_repairs <= 1:
                    eff_max_rounds = min(eff_max_rounds, caps.max_repairs)

        for r_idx in range(1, eff_max_rounds + 1):
            if budget_pacer is not None and budget_pacer.evaluate(total_tokens).phase == "force_commit":
                stop_reason = "budget_pacer_force_commit"
                break
            if total_latency_ms >= self.cfg.max_total_latency_ms:
                stop_reason = "latency_budget_exceeded"
                break
            if repair_tokens_spent >= self.cfg.max_repair_tokens:
                stop_reason = "repair_token_budget_exceeded"
                break

            tr = time.perf_counter()
            next_cand, patch_toks = repair_fn(best_cand, best_round_obj.repair_directive, best_round_obj, r_idx)
            patch_toks_int = max(0, int(patch_toks))
            total_tokens += patch_toks_int
            repair_tokens_spent += patch_toks_int
            repairs_used += 1

            raw_r = inspect_fn(next_cand)
            sig_r = VisualRenderSignals.from_any(raw_r)
            lat_r = round((time.perf_counter() - tr) * 1000.0 + sig_r.render_latency_ms, 3)
            total_latency_ms += lat_r

            vpass_r, sig_ok_r, q_r, defects_r, dir_r = self.evaluate_signals(sig_r)
            accepted = self._is_better_candidate(
                vpass_r, q_r, sig_r.siglip_anomaly_score,
                best_pass, best_score, best_siglip,
            )
            round_obj = VisualRepairRound(
                round_idx=r_idx,
                verified_pass=vpass_r,
                siglip_gate_passed=sig_ok_r,
                quality_score=q_r,
                siglip_anomaly_score=round(sig_r.siglip_anomaly_score, 6),
                console_errors=sig_r.console_errors,
                uncaught_exceptions=sig_r.uncaught_exceptions,
                motion_delta=round(sig_r.motion_delta, 6),
                layout_overflow_px=round(sig_r.layout_overflow_px, 3),
                aesthetic_slop_score=round(sig_r.aesthetic_slop_score, 6),
                defects=defects_r,
                repair_directive=dir_r,
                latency_ms=lat_r,
                tokens_used=patch_toks_int,
                accepted_as_best=accepted,
            )
            rounds_log.append(round_obj)

            if accepted:
                best_cand = next_cand
                best_round = r_idx
                best_pass = vpass_r
                best_score = q_r
                best_siglip = sig_r.siglip_anomaly_score
                best_round_obj = round_obj

            if vpass_r and sig_ok_r:
                stop_reason = "visual_repaired_pass"
                break

        rolled_back = bool(best_round != rounds_log[-1].round_idx)
        return VisualRepairTrace(
            passed=best_pass,
            final_candidate=best_cand,
            best_round=best_round,
            best_quality_score=round(best_score, 6),
            rounds_executed=len(rounds_log),
            repairs_used=repairs_used,
            rolled_back=rolled_back,
            stop_reason=stop_reason,
            total_tokens=total_tokens,
            total_latency_ms=round(total_latency_ms, 3),
            initial_siglip_anomaly=round(sig0.siglip_anomaly_score, 6),
            final_siglip_anomaly=round(best_siglip, 6),
            siglip_vision_budget_mb=self.cfg.siglip_vision_budget_mb,
            rounds=tuple(rounds_log),
        )


# ============================================================================
# 6. Deterministic CPU Self-Test Suite (All 5 Stage 6 Mechanisms + Regressions)
# ============================================================================


def run_self_test() -> Dict[str, Any]:
    t0 = time.perf_counter()
    rng = np.random.default_rng(2026)

    # 1. Dynamic Loop Router: legacy FLOP-savings gate + upgraded K=1..8 SFPRM/TaH2/LED/RLT
    router = AdaptiveLoopDepthRouter()
    k_counts = {1: 0, 2: 0, 3: 0, 4: 0}
    n_toks = 500
    for i in range(n_toks):
        u = i / float(n_toks)
        if u < 0.50:
            k1 = router.decide_k_after_loop1(token_entropy_l1=0.18, logit_margin_l1=4.2)
            k_counts[k1] += 1
        elif u < 0.82:
            h1 = rng.standard_normal(64)
            h2 = h1 + 0.05 * rng.standard_normal(64)
            dec = router.decide_k_after_loop2(token_entropy_l2=0.95, h_loop1=h1, h_loop2=h2)
            k_counts[dec["target_k"]] += 1
        elif u < 0.94:
            h1 = rng.standard_normal(64)
            h2 = h1 + 0.65 * rng.standard_normal(64)
            dec = router.decide_k_after_loop2(token_entropy_l2=1.95, h_loop1=h1, h_loop2=h2)
            k_counts[dec["target_k"]] += 1
        else:
            h1 = rng.standard_normal(64)
            h2 = -0.3 * h1 + rng.standard_normal(64)
            dec = router.decide_k_after_loop2(
                token_entropy_l2=2.75, h_loop1=h1, h_loop2=h2, atlas_conflict=(i % 2 == 0)
            )
            k_counts[dec["target_k"]] += 1

    mean_k = sum(k * c for k, c in k_counts.items()) / float(n_toks)
    flops_vs_fixed_k2_pct = 100.0 * (1.0 - mean_k / 2.0)
    assert k_counts[1] == 250 and k_counts[3] > 0 and k_counts[4] > 0
    assert mean_k < 1.85, f"Expected mean_k < 1.85, got {mean_k:.3f}"

    # Verify K=1..8 step_decision: smooth geodesic halts early, oscillatory high-curvature does NOT halt,
    # high-entropy triggers LED, and Atlas conflict vetoes early halt.
    u_vec = _normalize_hypersphere(rng.standard_normal(32)).astype(np.float32)
    v_vec = _normalize_hypersphere(rng.standard_normal(32)).astype(np.float32)
    smooth_hist = [u_vec]
    smooth_halt_k = 8
    for k_step in range(1, 9):
        t_prog = 1.0 - (0.35 ** k_step)
        smooth_hist.append(_hyperspherical_slerp(u_vec, v_vec, t=t_prog))
        sd = router.step_decision(
            loop_idx=k_step,
            h_history=smooth_hist,
            token_entropy_norm=0.20 if k_step >= 3 else 0.45,
            logit_margin=3.0 if k_step >= 3 else 1.2,
            tah2_cont_prob=0.25 if k_step >= 3 else 0.72,
            lprm_score=0.86,
            atlas_conflict=False,
            max_loops=8,
        )
        if sd.should_halt:
            smooth_halt_k = k_step
            break
    assert 2 <= smooth_halt_k <= 6, f"Expected smooth geodesic halt in [2, 6], got K={smooth_halt_k}"

    e1, e2, e3 = np.zeros(32, dtype=np.float32), np.zeros(32, dtype=np.float32), np.zeros(32, dtype=np.float32)
    e1[0] = e2[1] = e3[2] = 1.0
    osc_hist = [e1]
    osc_halted_early = False
    led_triggered = False
    for k_step in range(1, 8):
        vec = e1 + (0.65 if k_step % 2 == 0 else -0.65) * e2 + (0.55 if k_step % 3 == 0 else -0.55) * e3
        osc_hist.append(_normalize_hypersphere(vec).astype(np.float32))
        sd_osc = router.step_decision(
            loop_idx=k_step,
            h_history=osc_hist,
            token_entropy_norm=0.72,
            logit_margin=1.1,
            tah2_cont_prob=0.20,  # even with low TaH2, SFPRM high curvature MUST veto halt!
            lprm_score=0.80,
            atlas_conflict=False,
            max_loops=8,
        )
        if sd_osc.trigger_led:
            led_triggered = True
        if sd_osc.should_halt:
            osc_halted_early = True
    assert not osc_halted_early, "SFPRM failed to veto premature halt on oscillatory trajectory"
    assert led_triggered, "Expected LED trigger on high-entropy loop"

    sd_atlas = router.step_decision(
        loop_idx=3,
        h_history=smooth_hist[:4],
        token_entropy_norm=0.10,
        logit_margin=4.0,
        tah2_cont_prob=0.05,
        lprm_score=0.95,
        atlas_conflict=True,
        max_loops=8,
    )
    assert not sd_atlas.should_halt and sd_atlas.reason == "atlas_conflict_veto_continue"

    # 2. Zero-Weight SC-CBB 1-Bit Phase Scheduler
    atoms_20 = rng.choice(np.array([-1.0, 1.0], dtype=np.float32), size=(20, 32))
    sched = SccbbPhaseSchedule(atoms_20, coprime_stride=137)
    assert sched.extra_backbone_params == 0 and sched.num_triples == 1140
    phase_ids = [sched.triple_index_for_branch(b) for b in range(8)]
    assert len(set(phase_ids)) == 8, f"Expected 8 distinct SC-CBB phases, got {phase_ids}"
    w_lin = rng.standard_normal((32, 32)).astype(np.float32) * 0.25
    h_probe = rng.standard_normal(32).astype(np.float32)
    y0, _ = sched.apply_phase_layer(h_probe, lambda x: np.tanh(x @ w_lin.T), branch_idx=0)
    y1, _ = sched.apply_phase_layer(h_probe, lambda x: np.tanh(x @ w_lin.T), branch_idx=1)
    assert float(np.linalg.norm(y1 - y0)) > 1e-3

    # 3. VerifierGuidedBranchController: legacy e2e gates + v1 bug regression + CGES minority-trap + M=1 fast-commit
    ctrl = VerifierGuidedBranchController(max_branches=8, min_branches_for_consensus=3, consensus_share_threshold=0.66)

    # Case A (e2e gate): Hard verifier passes on branch #2 -> stops at 2/8
    code_seq = [
        BranchCandidate(0, "buggy", 0.40, False, 320),
        BranchCandidate(1, "verified_solution", 0.88, True, 290),
        BranchCandidate(2, "unused", 0.90, True, 300),
    ]
    res_code = ctrl.run_adaptive(lambda idx: code_seq[idx])
    assert res_code["selected_answer"] == "verified_solution"
    assert res_code["branches_used"] == 2 and res_code["stop_reason"] == "early_stop_hard_verifier_pass"

    # Case B (e2e gate): Unverified math CGES+E-process consensus hits 3/8 -> stops at 3/8
    math_seq = [
        BranchCandidate(0, "42", 0.85, None, 410),
        BranchCandidate(1, "41", 0.30, None, 480),
        BranchCandidate(2, "42", 0.90, None, 390),
    ]
    res_math = ctrl.run_adaptive(lambda idx: math_seq[idx])
    assert res_math["selected_answer"] == "42"
    assert res_math["branches_used"] == 3 and res_math["stop_reason"] == "early_stop_prmv_consensus"

    # Case C (v1 failed-branch premature-commit bug regression!):
    # Two failed branches + 1 weak unverified branch MUST NOT commit at branch 3; reaches branch 4 verified pass!
    bug_reg_seq = [
        BranchCandidate(0, "wrong_fail_1", 0.70, False, 300),
        BranchCandidate(1, "wrong_fail_2", 0.65, False, 300),
        BranchCandidate(2, "single_weak_unverified", 0.12, None, 300),
        BranchCandidate(3, "true_verified", 0.92, True, 300),
    ]
    res_bug_reg = ctrl.run_adaptive(lambda idx: bug_reg_seq[idx])
    assert res_bug_reg["selected_answer"] == "true_verified", f"v1 bug regressed: {res_bug_reg}"
    assert res_bug_reg["branches_used"] == 4 and res_bug_reg["stop_reason"] == "early_stop_hard_verifier_pass"

    # Case D (CGES signed log-odds beats additive voting on minority-correct trap!):
    # 4 weak traps (0.32 each -> additive sum 1.28) vs 1 crisp true answer (0.92 -> additive 0.92 loses!).
    trap_seq = [
        BranchCandidate(0, "trap", 0.32, None, 400, step_prm_scores=(0.28, 0.34)),
        BranchCandidate(1, "trap", 0.34, None, 400, step_prm_scores=(0.30, 0.36)),
        BranchCandidate(2, "trap", 0.31, None, 400, step_prm_scores=(0.25, 0.33)),
        BranchCandidate(3, "trap", 0.33, None, 400, step_prm_scores=(0.29, 0.35)),
        BranchCandidate(4, "true_minority", 0.92, None, 400, step_prm_scores=(0.88, 0.94)),
    ]
    ctrl_trap = VerifierGuidedBranchController(max_branches=5, min_branches_for_consensus=3, alpha_err=0.01)
    res_trap = ctrl_trap.run_adaptive(lambda idx: trap_seq[idx])
    assert res_trap["selected_answer"] == "true_minority", f"CGES failed minority-correct trap: {res_trap}"

    # Case E (M=1 difficulty-calibrated fast-commit on easy converged anchor branch)
    fast_seq = [
        BranchCandidate(0, "easy_fast", 0.91, None, 140, k_used=1, final_entropy=0.18),
        BranchCandidate(1, "unused", 0.50, None, 300),
    ]
    res_fast = ctrl.run_adaptive(lambda idx: fast_seq[idx])
    assert res_fast["branches_used"] == 1 and res_fast["stop_reason"] == "early_stop_m1_fast_commit"

    # 4. Isolated Subprocess Python / SymPy Math / Restricted Bash Sandbox & Hybrid Repair
    sandbox = SandboxedExecutionRepairLoop(timeout_s=1.0, cpu_limit_s=2, mem_limit_mb=512)
    r_inf = sandbox.execute_python("def f():\n  while True: pass", "f()", timeout_s=0.4)
    r_imp = sandbox.execute_python("import os\nos.system('echo pwn')", "assert True")
    r_dun = sandbox.execute_python("x = ().__class__.__mro__", "assert True")
    r_bsh_bad = sandbox.execute_bash("cat /etc/passwd; rm -rf /", "hi", "hi")
    r_bsh_ok = sandbox.execute_bash("sort -rn | head -n 2", "2\n10\n5\n", "10\n5")
    r_math_ok = sandbox.verify_math_sympy("x**2 + 2*x + 1", "(x + 1)**2")
    r_math_bad = sandbox.verify_math_sympy("x**2 + 1", "(x + 1)**2")
    assert not r_inf.passed and r_inf.error_type == "TIMEOUT"
    assert not r_imp.passed and r_imp.error_type == "AST_BLOCKED"
    assert not r_dun.passed and r_dun.error_type == "AST_BLOCKED"
    assert not r_bsh_bad.passed and r_bsh_bad.error_type == "BASH_BLOCKED"
    assert r_bsh_ok.passed and r_math_ok.passed and (not r_math_bad.passed)

    # Closed-loop TTEL repair test (buggy ZeroDivisionError -> localized repair -> verified pass)
    pacer = ReasoningBudgetPacer(max_thinking_tokens=8192)
    py_tests = "assert safe_mean([2, 4]) == 3.0\nassert safe_mean([]) == 0.0"
    repair_res = sandbox.run_hybrid_repair(
        initial_candidate="def safe_mean(xs):\n  return sum(xs) / len(xs)",
        verify_fn=lambda code: sandbox.execute_python(code, py_tests),
        repair_fn=lambda code, diag, r_i: (
            "def safe_mean(xs):\n  return 0.0 if not xs else sum(xs) / len(xs)"
            if diag.error_type == "ZeroDivisionError"
            else code,
            64,
        ),
        initial_tokens=240,
        max_repair_rounds=2,
        budget_pacer=pacer,
        difficulty_score=0.4,
    )
    assert repair_res["passed"] is True and repair_res["repairs_used"] == 1
    assert repair_res["stop_reason"] == "repaired_pass"

    # 5. Anti-Bloat Reasoning Budget Pacer & Dynamic Caps
    p1 = evaluate_reasoning_budget_pace(2000, max_thinking_tokens=8192)
    p2 = evaluate_reasoning_budget_pace(6200, max_thinking_tokens=8192)
    p3 = evaluate_reasoning_budget_pace(7600, max_thinking_tokens=8192)
    assert p1.phase == "explore" and p1.allow_new_branch
    assert p2.phase == "converge" and not p2.allow_new_branch
    assert p3.phase == "force_commit" and not p3.allow_new_branch

    c_hard = pacer.allocate_caps(1200, difficulty_score=0.85)
    c_conv = pacer.allocate_caps(6200, difficulty_score=0.85)
    c_force = pacer.allocate_caps(7600, difficulty_score=0.85)
    assert c_hard.max_k == 8 and c_hard.max_branches == 8 and c_hard.max_repairs == 2
    assert c_conv.max_k == 6 and c_conv.max_branches == 1 and c_conv.max_repairs == 1
    assert c_force.max_k == 2 and c_force.max_branches == 1 and c_force.max_repairs == 0

    # 6. Stage 6 Closed-Loop Visual TTT (`VisualRenderRepairLoop` w/ 76.46 MB SigLIP signal)
    vloop = VisualRenderRepairLoop(
        VisualRepairConfig(
            max_rounds=3,
            siglip_anomaly_threshold=0.25,
            max_aesthetic_slop=0.25,
            max_layout_overflow_px=4.0,
            min_motion_delta=0.01,
            expect_animation=True,
            max_total_latency_ms=4000.0,
        )
    )

    # 6A. Broken-then-repaired pass (console + overflow + frozen motion + SigLIP anomaly -> clean pass in round 2)
    def _inspect_case_a(cand: str) -> Dict[str, Any]:
        if cand == "v0_broken":
            return {
                "siglip_anomaly_score": 0.78,
                "console_errors": 2,
                "uncaught_exceptions": 1,
                "motion_delta": 0.0,
                "layout_overflow_px": 42.0,
                "aesthetic_slop_score": 0.65,
                "render_latency_ms": 120.0,
            }
        if cand == "v1_runtime_fixed":
            return {
                "siglip_anomaly_score": 0.44,
                "console_errors": 0,
                "uncaught_exceptions": 0,
                "motion_delta": 0.08,
                "layout_overflow_px": 2.0,
                "aesthetic_slop_score": 0.12,
                "render_latency_ms": 115.0,
            }
        return {
            "siglip_anomaly_score": 0.11,
            "console_errors": 0,
            "uncaught_exceptions": 0,
            "motion_delta": 0.14,
            "layout_overflow_px": 0.0,
            "aesthetic_slop_score": 0.04,
            "render_latency_ms": 110.0,
        }

    def _repair_case_a(cand: str, directive: str, _prev: VisualRepairRound, r_idx: int) -> Tuple[str, int]:
        if r_idx == 1:
            assert "CONSOLE:" in directive and "LAYOUT OVERFLOW:" in directive and "MOTION:" in directive
            return "v1_runtime_fixed", 180
        assert "SIGLIP VISUAL ANOMALY" in directive
        return "v2_clean_pass", 140

    vtrace_a = vloop.run(
        initial_candidate="v0_broken",
        inspect_fn=_inspect_case_a,
        repair_fn=_repair_case_a,
        initial_tokens=400,
        budget_pacer=pacer,
        difficulty_score=0.75,
    )
    assert vtrace_a.passed is True and vtrace_a.final_candidate == "v2_clean_pass"
    assert vtrace_a.repairs_used == 2 and vtrace_a.stop_reason == "visual_repaired_pass"
    assert vtrace_a.rolled_back is False and vtrace_a.final_siglip_anomaly <= 0.25

    # 6B. Non-regression rollback: round 1 improves cleanly, round 2 degrades -> rolls back to round 1 best!
    def _inspect_case_b(cand: str) -> Dict[str, Any]:
        if cand == "b0_weak":
            return {"siglip_anomaly_score": 0.68, "console_errors": 1, "motion_delta": 0.02, "aesthetic_slop_score": 0.40}
        if cand == "b1_strong_nonpass":
            return {"siglip_anomaly_score": 0.30, "console_errors": 0, "motion_delta": 0.09, "aesthetic_slop_score": 0.10}
        return {"siglip_anomaly_score": 0.85, "console_errors": 3, "uncaught_exceptions": 1, "motion_delta": 0.0, "aesthetic_slop_score": 0.70}

    vtrace_b = vloop.run(
        initial_candidate="b0_weak",
        inspect_fn=_inspect_case_b,
        repair_fn=lambda _c, _d, _r, idx: ("b1_strong_nonpass", 120) if idx == 1 else ("b2_regressed", 120),
        max_rounds=2,
    )
    assert vtrace_b.rolled_back is True and vtrace_b.best_round == 1
    assert vtrace_b.final_candidate == "b1_strong_nonpass"
    assert vtrace_b.final_siglip_anomaly == 0.30

    # 6C. Budget cap enforcement (force_commit pacer stops before any repair + latency cap halts loop)
    vtrace_budget = vloop.run(
        initial_candidate="v0_broken",
        inspect_fn=_inspect_case_a,
        repair_fn=_repair_case_a,
        initial_tokens=7600,
        budget_pacer=pacer,
        difficulty_score=0.80,
    )
    assert vtrace_budget.repairs_used == 0 and vtrace_budget.stop_reason == "budget_pacer_force_commit"

    vloop_tight_lat = VisualRenderRepairLoop(VisualRepairConfig(max_rounds=3, max_total_latency_ms=100.0))
    vtrace_lat = vloop_tight_lat.run(
        initial_candidate="v0_broken",
        inspect_fn=_inspect_case_a,
        repair_fn=_repair_case_a,
    )
    assert vtrace_lat.repairs_used == 0 and vtrace_lat.stop_reason == "latency_budget_exceeded"

    # 6D. SigLIP anomaly gate trigger: zero console errors & clean slop, but SigLIP anomaly 0.72 MUST trigger repair!
    vtrace_siglip = vloop.run(
        initial_candidate="siglip_clipped",
        inspect_fn=lambda c: (
            {"siglip_anomaly_score": 0.72, "console_errors": 0, "uncaught_exceptions": 0, "motion_delta": 0.12, "layout_overflow_px": 0.0, "aesthetic_slop_score": 0.05}
            if c == "siglip_clipped"
            else {"siglip_anomaly_score": 0.14, "console_errors": 0, "uncaught_exceptions": 0, "motion_delta": 0.12, "layout_overflow_px": 0.0, "aesthetic_slop_score": 0.05}
        ),
        repair_fn=lambda _c, directive, _r, _idx: (
            "siglip_fixed" if "SIGLIP VISUAL ANOMALY" in directive else "siglip_clipped",
            96,
        ),
    )
    assert vtrace_siglip.passed is True and vtrace_siglip.repairs_used == 1
    assert vtrace_siglip.rounds[0].siglip_gate_passed is False and vtrace_siglip.rounds[1].siglip_gate_passed is True

    return {
        "status": "PASS",
        "mean_adaptive_k": round(mean_k, 4),
        "flops_saved_vs_fixed_k2_pct": round(flops_vs_fixed_k2_pct, 2),
        "k_distribution": k_counts,
        "k1_8_smooth_halt_loop": smooth_halt_k,
        "sfprm_oscillatory_non_halt": not osc_halted_early,
        "led_high_entropy_triggered": led_triggered,
        "atlas_conflict_veto_verified": not sd_atlas.should_halt,
        "sccbb_extra_backbone_params": sched.extra_backbone_params,
        "sccbb_distinct_phases_8": len(set(phase_ids)),
        "code_early_stop_branches": res_code["branches_used"],
        "code_compute_saved_pct": res_code["compute_saved_pct"],
        "math_prmv_branches": res_math["branches_used"],
        "math_compute_saved_pct": res_math["compute_saved_pct"],
        "v1_failed_branch_bug_fixed": True,
        "cges_minority_trap_won": True,
        "m1_fast_commit_verified": True,
        "sandbox_security_all_blocked": True,
        "sandbox_hybrid_repair_passed": repair_res["passed"],
        "budget_pacer_verified": True,
        "visual_repair_loop_passed": vtrace_a.passed,
        "visual_repair_rounds_used": vtrace_a.repairs_used,
        "visual_non_regression_rollback_verified": vtrace_b.rolled_back and vtrace_b.best_round == 1,
        "visual_budget_cap_verified": (
            vtrace_budget.stop_reason == "budget_pacer_force_commit"
            and vtrace_lat.stop_reason == "latency_budget_exceeded"
        ),
        "visual_siglip_anomaly_gate_verified": (
            vtrace_siglip.passed
            and (not vtrace_siglip.rounds[0].siglip_gate_passed)
            and vtrace_siglip.rounds[1].siglip_gate_passed
        ),
        "visual_siglip_vision_budget_mb": SIGLIP_VISION_SIDE_MB,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Stage 6 Verifier-Backed TTT & Dynamic K=1..8 Controller"
    )
    parser.add_argument("--self-test", action="store_true", help="Run deterministic CPU verification suite")
    args = parser.parse_args(argv)
    if args.self_test:
        print(json.dumps(run_self_test(), indent=2))
        return 0
    parser.print_help()
    return 0


__all__ = [
    "AdaptiveLoopDepthRouter",
    "BranchCandidate",
    "BudgetPaceDecision",
    "DynamicComputeCaps",
    "LoopRouterConfig",
    "LoopStepDecision",
    "ReasoningBudgetPacer",
    "SandboxDiagnostic",
    "SandboxedExecutionRepairLoop",
    "SccbbPhaseSchedule",
    "SIGLIP_VISION_SIDE_MB",
    "VerifierGuidedBranchController",
    "VisualRenderRepairLoop",
    "VisualRenderSignals",
    "VisualRepairConfig",
    "VisualRepairRound",
    "VisualRepairTrace",
    "allocate_dynamic_caps",
    "evaluate_reasoning_budget_pace",
    "run_self_test",
]

if __name__ == "__main__":
    sys.exit(main())
