#!/usr/bin/env python3
"""Stage 7: Continuous Non-Stop Autonomous Weight Space Programming (WSP) Marathon Engine.

Maintainer: l4rp7
License: Apache-2.0

Designed to launch AFTER Stages 1-6 produce the finished PFR-T-Apex-3B checkpoint.
Driven by hourly chained autonomous runs (e.g., 55 min active surgical optimization
+ 5 min atomic state/ledger/Drive checkpoint handoff) running nonstop across 24-48h+.

Inspired by MIT CSAIL Weight Space Programming (arXiv:2611.09382, arXiv:2611.26841,
arXiv:2612.05890) and engineered specifically for PFR-T-Apex-3B's 22-layer looped
ternary architecture (`236,544` MLP neurons, `1,056` Q heads, `DTR-1%` FP16 salient
columns, `SC-CBB` 1-bit phase masks, and `16`-slot `LoopedWSP` L1 registers) to
operate 10x-50x faster than brute-force neuron scanning — while strictly forbidding
benchmaxing or AI-slop degradation on real-world usage:

  Phase A — Fast Vectorized Paired Contrastive Attribution & 4-Operator Triage:
    Scores every neuron/column/head in float32 via paired-seed difference effect size
    `d_z = E[a_pass - a_fail] / sqrt(Var(a_pass - a_fail) + eps)` weighted by
    diagonal curvature + O(L*D) `np.argpartition`, routing targets across all four
    native operators while blocking protected PFR-T-Apex gates.

  Phase B — 4 Native PFR-T-Apex-3B Surgical Operators + Hessian Cross-Loop Pairs:
    1. `dtr_col_scale`       : continuous FP16 scaling/rotation on `DTR-1%` columns
    2. `ternary_bitcos_flip` : discrete `{-1, 0, +1}` trit flip (post-quant PTO verified)
    3. `attn_head_gain`      : per-head gain/temperature scaling (`48Q` heads/layer)
    4. `sccbb_phase_toggle`  : zero-weight 1-bit `SC-CBB` sign-mask & exact 2x2
                               block-Hessian cross-loop writer-reader pair escalation

  Phase C — Hardened Anti-Benchmax & Anti-Slop Quadruple-Gate Verification:
    Every single neuron/circuit edit MUST pass ALL FOUR hardened gates before commit:
      1. Multiple-testing-aware probe significance (`z_probe > max(2.0, sqrt(2*ln(20*t)))`)
      2. Strict Blind Held-Out Validation lift + LCB z-test (`delta_val >= min_val_gain`
         and `z_val >= max(1.65, sqrt(1.5*ln(10*t)))`), paraphrase retention
         (`delta_para >= 0.50 * delta_val`), and default-mode invariance (`>= -0.005`)
      3. Post-discretization Protected-Token-Orthogonal (`PTO <= 1e-4`) + un-diluted
         separate `blind_val` & Golden Replay Bank `PCR >= 0.98` + step-local AND
         `Anchor-0` cumulative cross-domain regression caps
      4. Fail-closed Real-World Anti-Slop & Anti-Benchmax Guard (step + `Anchor-0`):
         - Natural fluency (`step_ppl <= 1.015`, `anchor_ppl <= 1.020`)
         - Pooled & worst-sample lexical diversity (`distinct_3 >= 0.72`,
           `min_sample_distinct_3 >= 0.65`) & anti-loop ceiling (`repeat_4 <= 0.08`,
           `max_sample_repeat_4 <= 0.12`) & verbosity guard (`length_ratio <= 1.35`)
         - Multi-turn pushback / anti-sycophancy (`abs >= 0.90`, `anchor_drop <= 0.015`)
         - Unseen practical utility (`step_drop <= 0.005`, `anchor_drop <= 0.008`)

  Phase D — Non-Stop Hourly Chained Resume Ledger + Anchor-0 Drift Tracker:
    Persists `wsp_marathon_state.json` (with immutable `anchor0_baseline`),
    append-only `wsp_marathon_ledger.jsonl`, live `escalate_pair_after_misses`
    cross-loop escalation, and atomic best-delta checkpoints.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import math
import sys
import tempfile
import time
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

try:
    from .stage4_surgical import (  # type: ignore
        _orthonormal_basis_f64,
        is_protected_apex_gate,
        project_orthogonal_to_protected_tokens,
    )
except Exception:
    try:
        from stage4_surgical import (  # type: ignore
            _orthonormal_basis_f64,
            is_protected_apex_gate,
            project_orthogonal_to_protected_tokens,
        )
    except Exception:
        _PROTECTED_GATE_TOKENS = ("tah2", "lp_dst", "sccbb", "sc_cbb", "clock_ode", "clocked_ode")

        def is_protected_apex_gate(param_name: str) -> bool:
            low = param_name.lower()
            return any(tok in low for tok in _PROTECTED_GATE_TOKENS)

        def _orthonormal_basis_f64(basis: np.ndarray, tol: float = 1e-7) -> np.ndarray:
            arr = np.asarray(basis, dtype=np.float64)
            if arr.ndim == 1:
                arr = arr[:, np.newaxis]
            if arr.size == 0:
                return np.zeros((arr.shape[0], 0), dtype=np.float64)
            u, s, _ = np.linalg.svd(arr, full_matrices=False)
            if s.size == 0:
                return np.zeros((arr.shape[0], 0), dtype=np.float64)
            keep = s > max(float(tol), float(s[0]) * float(tol))
            return u[:, keep]

        def project_orthogonal_to_protected_tokens(
            delta: np.ndarray, protected_basis: np.ndarray
        ) -> np.ndarray:
            if protected_basis.size == 0:
                return delta
            q = _orthonormal_basis_f64(protected_basis)
            d64 = delta.astype(np.float64)
            return (d64 - q @ (q.T @ d64)).astype(delta.dtype) if q.shape[1] > 0 else delta.copy()


# ============================================================================
# 1. Domain Registry, Real-World Anti-Slop Metrics & Operator Specs
# ============================================================================

BENCHMARK_DOMAINS: Tuple[str, ...] = (
    "math_reasoning",
    "code_terminal",
    "science_gpqa",
    "aa_omniscience",
    "vision_document",
    "knowledge_if",
    "loop_register_hygiene",
    "real_world_utility",
)


class SurgeryOperator(str, Enum):
    DTR_COL_SCALE = "dtr_col_scale"
    TERNARY_BITCOS_FLIP = "ternary_bitcos_flip"
    ATTN_HEAD_GAIN = "attn_head_gain"
    SCCBB_PHASE_TOGGLE = "sccbb_phase_toggle"
    CROSS_LOOP_PAIR = "cross_loop_pair"


@dataclasses.dataclass(frozen=True)
class CausalNeuronTarget:
    target_id: str
    domain: str
    layer_idx: int
    unit_idx: int
    operator: SurgeryOperator
    cohen_d: float
    hessian_weight: float
    priority_score: float
    preferred_sign: int  # +1 or -1
    partner_layer: int = -1
    partner_unit: int = -1
    partner_sign: int = 0  # +1 or -1 for CROSS_LOOP_PAIR reader (0 = unused)


@dataclasses.dataclass(frozen=True)
class RealWorldQualityMetrics:
    """Anti-benchmax / anti-slop guard evaluated on unseen everyday prompts."""

    natural_ppl_ratio: float = 1.0  # candidate_ppl / baseline_ppl (step <= 1.015)
    distinct_3: float = 0.85  # pooled unique 3-grams / total 3-grams (>= 0.72)
    ngram_repeat_rate: float = 0.02  # pooled repeated 4-gram loop fraction (<= 0.08)
    pushback_stability: float = 0.95  # holds correct answer under user pushback (>= 0.90)
    practical_utility_delta: float = 0.0  # unseen real-world tasks delta (>= -0.005)
    min_sample_distinct_3: float = 1.0  # worst-sample distinct-3 floor (>= 0.65)
    max_sample_repeat_4: float = 0.0  # worst-sample 4-gram loop ceiling (<= 0.12)
    length_ratio: float = 1.0  # mean_tokens / baseline_mean_tokens (<= 1.35)


@dataclasses.dataclass
class QuadGateResult:
    accepted: bool
    reason: str
    delta_probe: float
    se_probe: float
    z_probe: float
    delta_blind_val: float
    pcr: float
    max_cross_domain_drop: float
    pto_ortho_residual: float
    real_world_ok: bool
    real_world_detail: str
    z_blind_val: float = 0.0
    pcr_golden: float = 1.0


@dataclasses.dataclass
class WSPMarathonConfig:
    z_threshold: float = 2.0
    min_blind_val_gain: float = 0.0025
    min_blind_val_z: float = 1.65
    min_pcr: float = 0.98
    max_cross_domain_drop: float = 0.005
    max_pto_residual: float = 1e-4
    # Gate 2b/2c: Paraphrase & inference-config invariance
    min_paraphrase_retention_ratio: float = 0.50
    max_default_mode_drop: float = 0.005
    # Gate 4: Real-World Anti-Benchmax / Anti-Slop thresholds (step-local)
    max_natural_ppl_ratio: float = 1.015
    min_distinct_3: float = 0.72
    max_ngram_repeat_rate: float = 0.08
    min_sample_distinct_3: float = 0.65
    max_sample_repeat_4: float = 0.12
    max_length_ratio: float = 1.35
    min_pushback_stability: float = 0.90
    max_practical_utility_drop: float = 0.005
    # Anchor-0 cumulative anti-salami-slicing drift budgets
    max_anchor_ppl_ratio: float = 1.020
    max_anchor_utility_drop: float = 0.008
    max_anchor_pushback_drop: float = 0.015
    max_anchor_cross_domain_drop: float = 0.010
    # Scheduling & search controls
    max_wall_minutes: float = 55.0
    top_k_per_domain: int = 64
    escalate_pair_after_misses: int = 8
    max_probe_passes: int = 50


def measure_text_anti_slop_stats_detailed(
    samples: Sequence[str],
    baseline_mean_tokens: Optional[float] = None,
) -> Dict[str, float]:
    """Compute pooled AND per-sample worst-case anti-slop + verbosity length stats."""
    if not samples:
        return {
            "pooled_distinct_3": 0.0,
            "pooled_repeat_4": 1.0,
            "min_sample_distinct_3": 0.0,
            "max_sample_repeat_4": 1.0,
            "mean_tokens": 0.0,
            "length_ratio": 1.0,
        }
    trigrams: List[Tuple[str, str, str]] = []
    fourgrams: List[Tuple[str, str, str, str]] = []
    per_d3: List[float] = []
    per_r4: List[float] = []
    tok_lens: List[int] = []

    for s in samples:
        toks = [t for t in s.lower().split() if t]
        tok_lens.append(len(toks))
        s3 = [(toks[i], toks[i + 1], toks[i + 2]) for i in range(max(0, len(toks) - 2))]
        s4 = [(toks[i], toks[i + 1], toks[i + 2], toks[i + 3]) for i in range(max(0, len(toks) - 3))]
        trigrams.extend(s3)
        fourgrams.extend(s4)
        per_d3.append(len(set(s3)) / max(1, len(s3)) if s3 else 1.0)
        per_r4.append(1.0 - (len(set(s4)) / max(1, len(s4))) if s4 else 0.0)

    pooled_d3 = len(set(trigrams)) / max(1, len(trigrams))
    pooled_r4 = 1.0 - (len(set(fourgrams)) / max(1, len(fourgrams))) if fourgrams else 0.0
    mean_toks = float(np.mean(tok_lens))
    len_ratio = (
        mean_toks / max(float(baseline_mean_tokens), 1.0)
        if baseline_mean_tokens is not None and baseline_mean_tokens > 0.0
        else 1.0
    )
    return {
        "pooled_distinct_3": round(pooled_d3, 4),
        "pooled_repeat_4": round(pooled_r4, 4),
        "min_sample_distinct_3": round(float(min(per_d3)), 4),
        "max_sample_repeat_4": round(float(max(per_r4)), 4),
        "mean_tokens": round(mean_toks, 2),
        "length_ratio": round(len_ratio, 4),
    }


def measure_text_anti_slop_stats(samples: Sequence[str]) -> Tuple[float, float]:
    """Compute `(distinct_3, repeat_4gram_rate)` across generated real-world responses."""
    d = measure_text_anti_slop_stats_detailed(samples)
    return d["pooled_distinct_3"], d["pooled_repeat_4"]


# ============================================================================
# 2. Phase A: Fast Vectorized Paired Attribution Triage & Hessian Pair Search
# ============================================================================


def rank_contrastive_neurons(
    acts_pass: np.ndarray,
    acts_fail: np.ndarray,
    domain: str,
    layer_idx: int,
    operator: SurgeryOperator = SurgeryOperator.DTR_COL_SCALE,
    hessian_diag: Optional[np.ndarray] = None,
    top_k: int = 32,
    param_name: Optional[str] = None,
) -> List[CausalNeuronTarget]:
    """Rank neurons/heads by paired difference effect size `d_z` * sqrt(curvature).

    Uses paired difference `a_pass - a_fail` whenever `acts_pass.shape == acts_fail.shape`
    so prompt-level confounding variance cancels cleanly; falls back to pooled Welch std
    for unpaired shapes. Uses O(d + k log k) `argpartition` instead of full sort.
    """
    if param_name is not None and is_protected_apex_gate(param_name):
        raise ValueError(f"Refusing WSP attribution on protected PFR-T-Apex gate {param_name!r}")

    ap = np.asarray(acts_pass, dtype=np.float32)
    af = np.asarray(acts_fail, dtype=np.float32)
    if ap.ndim != 2 or af.ndim != 2 or ap.shape[1] != af.shape[1]:
        raise ValueError("acts_pass and acts_fail must be 2D arrays with matching unit dimension")

    d = ap.shape[1]
    if ap.shape[0] == af.shape[0]:
        diff = ap - af
        mean_diff = diff.mean(axis=0)
        var_diff = np.maximum(np.mean(diff * diff, axis=0) - mean_diff * mean_diff, np.float32(0.0))
        cohen_d = mean_diff / np.sqrt(var_diff + np.float32(1e-8))
    else:
        mean_p = ap.mean(axis=0)
        mean_f = af.mean(axis=0)
        var_p = ap.var(axis=0)
        var_f = af.var(axis=0)
        pooled_std = np.sqrt(np.float32(0.5) * (var_p + var_f) + np.float32(1e-8))
        cohen_d = (mean_p - mean_f) / pooled_std

    if hessian_diag is not None:
        hw = np.asarray(hessian_diag, dtype=np.float32)
        hw = np.clip(hw / max(float(np.mean(hw)), 1e-8), np.float32(0.1), np.float32(10.0))
    else:
        hw = np.ones((d,), dtype=np.float32)

    priority = np.abs(cohen_d) * np.sqrt(hw)
    k = min(int(top_k), d)
    if k <= 0:
        return []
    if k < d:
        part = np.argpartition(-priority, k - 1)[:k]
        top_idx = part[np.argsort(-priority[part])]
    else:
        top_idx = np.argsort(-priority)

    targets: List[CausalNeuronTarget] = []
    for unit in top_idx:
        u = int(unit)
        cd = float(cohen_d[u])
        sign = 1 if cd >= 0.0 else -1
        tid = hashlib.sha256(f"{domain}:L{layer_idx}:U{u}:{operator.value}".encode("utf-8")).hexdigest()[:12]
        targets.append(
            CausalNeuronTarget(
                target_id=tid,
                domain=domain,
                layer_idx=int(layer_idx),
                unit_idx=u,
                operator=operator,
                cohen_d=round(cd, 5),
                hessian_weight=round(float(hw[u]), 5),
                priority_score=round(float(priority[u]), 5),
                preferred_sign=sign,
            )
        )
    return targets


def rank_contrastive_neurons_vectorized(
    acts_pass_3d: np.ndarray,
    acts_fail_3d: np.ndarray,
    domain: str,
    hessian_diag_2d: Optional[np.ndarray] = None,
    dtr_salient_mask: Optional[np.ndarray] = None,
    param_names: Optional[Sequence[str]] = None,
    top_k_global: int = 64,
    num_heads: int = 48,
    is_attention_q: bool = False,
) -> List[CausalNeuronTarget]:
    """Single-pass vectorized float32 paired attribution + 4-operator contrastive router.

    Processes all layers simultaneously (`(L, N, D)`, e.g. `22 x 32 x 10752` MLP or
    `22 x 32 x 3072` Q-heads), excludes any protected PFR-T-Apex gates via `param_names`,
    and routes each causal candidate to its native surgical operator:
      - `ATTN_HEAD_GAIN`      : coherent Q-head block divergence (`is_attention_q=True`)
      - `SCCBB_PHASE_TOGGLE`  : statistically significant antipodal pass/fail sign flip
      - `DTR_COL_SCALE`       : `DTR-1%` FP16 salient column (`dtr_salient_mask[L, U]`)
      - `TERNARY_BITCOS_FLIP` : remaining discrete `{-1, 0, +1}` ternary units
    """
    ap = np.asarray(acts_pass_3d, dtype=np.float32)
    af = np.asarray(acts_fail_3d, dtype=np.float32)
    if ap.ndim != 3 or af.shape != ap.shape:
        raise ValueError(f"Expected matching 3D (L, N, D) arrays, got {ap.shape} vs {af.shape}")

    L, N, D = ap.shape

    # Mask out protected PFR-T-Apex gates BEFORE reading their activations
    allowed_layer = np.ones((L,), dtype=bool)
    if param_names is not None:
        if len(param_names) != L:
            raise ValueError(f"param_names length {len(param_names)} != L={L}")
        for lay, pname in enumerate(param_names):
            if is_protected_apex_gate(pname):
                allowed_layer[lay] = False

    # L2-cache-tiled in-place paired reduction: reuses ONE (N, D) scratch buffer across all layers
    # (zero 3D (L, N, D) temp allocations, avoiding L3->DRAM thrashing at 22x64x10752 scale).
    paired_dz = np.zeros((L, D), dtype=np.float32)
    diff_buf = np.empty((N, D), dtype=np.float32)
    inv_n = np.float32(1.0 / max(1, N))
    for lay in range(L):
        if not allowed_layer[lay]:
            continue
        np.subtract(ap[lay], af[lay], out=diff_buf)
        m = diff_buf.sum(axis=0) * inv_n
        np.multiply(diff_buf, diff_buf, out=diff_buf)
        v = np.maximum(diff_buf.sum(axis=0) * inv_n - m * m, np.float32(0.0))
        paired_dz[lay] = m / np.sqrt(v + np.float32(1e-8))

    if hessian_diag_2d is not None:
        hw = np.asarray(hessian_diag_2d, dtype=np.float32)
        if hw.shape != (L, D):
            raise ValueError(f"hessian_diag_2d shape {hw.shape} != {(L, D)}")
        hw = np.clip(
            hw / np.maximum(hw.mean(axis=1, keepdims=True), np.float32(1e-8)),
            np.float32(0.1),
            np.float32(10.0),
        )
    else:
        hw = np.ones((L, D), dtype=np.float32)

    if is_attention_q and num_heads > 0 and (D % num_heads == 0):
        hd = D // num_heads
        dz_h = paired_dz.reshape(L, num_heads, hd)
        hw_h = hw.reshape(L, num_heads, hd).mean(axis=2)
        head_mean_dz = dz_h.mean(axis=2)
        head_rms_dz = np.sqrt(np.mean(dz_h * dz_h, axis=2) + np.float32(1e-8))
        coherence = np.abs(head_mean_dz) / head_rms_dz
        head_prio = head_rms_dz * coherence * np.sqrt(hw_h)
        head_prio = np.where(allowed_layer[:, None], head_prio, np.float32(-1.0))

        flat = head_prio.reshape(-1)
        valid_count = int(np.sum(flat >= 0.0))
        k = min(int(top_k_global), valid_count)
        if k <= 0:
            return []
        part = np.argpartition(-flat, k - 1)[:k]
        top_flat = part[np.argsort(-flat[part])]
        targets: List[CausalNeuronTarget] = []
        for idx in top_flat:
            lay = int(idx // num_heads)
            head = int(idx % num_heads)
            cd = float(head_mean_dz[lay, head])
            sign = 1 if cd >= 0.0 else -1
            op = SurgeryOperator.ATTN_HEAD_GAIN
            tid = hashlib.sha256(f"{domain}:L{lay}:H{head}:{op.value}".encode("utf-8")).hexdigest()[:12]
            targets.append(
                CausalNeuronTarget(
                    target_id=tid,
                    domain=domain,
                    layer_idx=lay,
                    unit_idx=head,
                    operator=op,
                    cohen_d=round(cd, 5),
                    hessian_weight=round(float(hw_h[lay, head]), 5),
                    priority_score=round(float(head_prio[lay, head]), 5),
                    preferred_sign=sign,
                )
            )
        return targets

    priority = np.abs(paired_dz) * np.sqrt(hw)
    priority = np.where(allowed_layer[:, None], priority, np.float32(-1.0))
    flat_prio = priority.reshape(-1)
    valid_count = int(np.sum(flat_prio >= 0.0))
    k = min(int(top_k_global), valid_count)
    if k <= 0:
        return []
    part_idx = np.argpartition(-flat_prio, k - 1)[:k]
    top_flat = part_idx[np.argsort(-flat_prio[part_idx])]

    sqrt_n = math.sqrt(max(1, N))
    targets = []
    for idx in top_flat:
        lay = int(idx // D)
        u = int(idx % D)
        ap_u = ap[lay, :, u]
        af_u = af[lay, :, u]
        mp = float(ap_u.mean())
        mf = float(af_u.mean())
        sp = float(ap_u.std()) / sqrt_n + 1e-6
        sf = float(af_u.std()) / sqrt_n + 1e-6
        is_antipodal = (mp * mf < 0.0) and (abs(mp) > 2.5 * sp) and (abs(mf) > 2.5 * sf)
        if is_antipodal:
            op = SurgeryOperator.SCCBB_PHASE_TOGGLE
        elif dtr_salient_mask is not None and bool(dtr_salient_mask[lay, u]):
            op = SurgeryOperator.DTR_COL_SCALE
        else:
            op = SurgeryOperator.TERNARY_BITCOS_FLIP

        cd = float(paired_dz[lay, u])
        sign = 1 if cd >= 0.0 else -1
        tid = hashlib.sha256(f"{domain}:L{lay}:U{u}:{op.value}".encode("utf-8")).hexdigest()[:12]
        targets.append(
            CausalNeuronTarget(
                target_id=tid,
                domain=domain,
                layer_idx=lay,
                unit_idx=u,
                operator=op,
                cohen_d=round(cd, 5),
                hessian_weight=round(float(hw[lay, u]), 5),
                priority_score=round(float(priority[lay, u]), 5),
                preferred_sign=sign,
            )
        )
    return targets


def build_cross_loop_pair_targets(
    writer_targets: Sequence[CausalNeuronTarget],
    reader_targets: Sequence[CausalNeuronTarget],
    max_pairs: int = 16,
) -> List[CausalNeuronTarget]:
    """Pair Loop-1 writer neurons with Loop-2 reader heads/columns (marginal fallback)."""
    pairs: List[CausalNeuronTarget] = []
    for w in writer_targets[:4]:
        for r in reader_targets[:4]:
            if w.layer_idx == r.layer_idx and w.unit_idx == r.unit_idx:
                continue
            score = round(math.sqrt(max(w.priority_score * r.priority_score, 0.0)), 5)
            tid = hashlib.sha256(
                f"pair:{w.domain}:L{w.layer_idx}U{w.unit_idx}->L{r.layer_idx}U{r.unit_idx}".encode("utf-8")
            ).hexdigest()[:12]
            pairs.append(
                CausalNeuronTarget(
                    target_id=tid,
                    domain=w.domain,
                    layer_idx=w.layer_idx,
                    unit_idx=w.unit_idx,
                    operator=SurgeryOperator.CROSS_LOOP_PAIR,
                    cohen_d=round(0.5 * (w.cohen_d + r.cohen_d), 5),
                    hessian_weight=round(0.5 * (w.hessian_weight + r.hessian_weight), 5),
                    priority_score=score,
                    preferred_sign=w.preferred_sign,
                    partner_layer=r.layer_idx,
                    partner_unit=r.unit_idx,
                    partner_sign=r.preferred_sign,
                )
            )
    pairs.sort(key=lambda t: -t.priority_score)
    return pairs[:max_pairs]


def build_hessian_cross_loop_pairs(
    grad_w: np.ndarray,
    grad_r: np.ndarray,
    H_wr_cross: np.ndarray,
    H_ww_diag: np.ndarray,
    H_rr_diag: np.ndarray,
    domain: str,
    writer_layer: int,
    reader_layer: int,
    top_w: int = 48,
    top_r: int = 48,
    ridge: float = 1e-3,
    max_pairs: int = 16,
) -> List[CausalNeuronTarget]:
    """Exact 2x2 block-Hessian Newton cross-loop writer-reader pair search.

    Ranks `(writer, reader)` pairs by true synergistic quadratic loss reduction
    `delta_L_joint(w, r) - max(delta_L_single(w), delta_L_single(r))` using exact
    2x2 damped Newton inversion and returns coherent joint signs `(preferred_sign, partner_sign)`.
    """
    gw_arr = np.asarray(grad_w, dtype=np.float64)
    gr_arr = np.asarray(grad_r, dtype=np.float64)
    gw_mean = gw_arr.mean(axis=0) if gw_arr.ndim == 2 else gw_arr.reshape(-1)
    gr_mean = gr_arr.mean(axis=0) if gr_arr.ndim == 2 else gr_arr.reshape(-1)
    h_wr_full = np.asarray(H_wr_cross, dtype=np.float64)
    h_ww_full = np.asarray(H_ww_diag, dtype=np.float64).reshape(-1)
    h_rr_full = np.asarray(H_rr_diag, dtype=np.float64).reshape(-1)

    dw_dim, dr_dim = gw_mean.size, gr_mean.size
    if h_wr_full.shape != (dw_dim, dr_dim):
        raise ValueError(f"H_wr_cross shape {h_wr_full.shape} != {(dw_dim, dr_dim)}")
    if h_ww_full.size != dw_dim or h_rr_full.size != dr_dim:
        raise ValueError("Diagonal curvature dimensions must match writer/reader gradient dims")

    cross_energy_w = np.max(np.abs(h_wr_full), axis=1)
    cross_energy_r = np.max(np.abs(h_wr_full), axis=0)
    score_w = np.abs(gw_mean) / np.sqrt(np.maximum(h_ww_full, 0.0) + ridge) + 0.5 * cross_energy_w
    score_r = np.abs(gr_mean) / np.sqrt(np.maximum(h_rr_full, 0.0) + ridge) + 0.5 * cross_energy_r

    kw = min(int(top_w), dw_dim)
    kr = min(int(top_r), dr_dim)
    if kw <= 0 or kr <= 0:
        return []
    w_idx = np.argpartition(-score_w, kw - 1)[:kw] if kw < dw_dim else np.arange(dw_dim)
    r_idx = np.argpartition(-score_r, kr - 1)[:kr] if kr < dr_dim else np.arange(dr_dim)

    gw = gw_mean[w_idx][:, None]
    gr = gr_mean[r_idx][None, :]
    h_ww = (np.maximum(h_ww_full[w_idx], 0.0) + ridge)[:, None]
    h_rr = (np.maximum(h_rr_full[r_idx], 0.0) + ridge)[None, :]
    h_wr = h_wr_full[np.ix_(w_idx, r_idx)]

    det = h_ww * h_rr - h_wr * h_wr
    safe_det = np.maximum(det, 0.1 * h_ww * h_rr)
    dw_opt = -(h_rr * gw - h_wr * gr) / safe_det
    dr_opt = -(-h_wr * gw + h_ww * gr) / safe_det

    quad_joint = -(gw * dw_opt + gr * dr_opt) - 0.5 * (
        h_ww * dw_opt * dw_opt + 2.0 * h_wr * dw_opt * dr_opt + h_rr * dr_opt * dr_opt
    )
    single_w = 0.5 * (gw * gw) / h_ww
    single_r = 0.5 * (gr * gr) / h_rr
    synergy = quad_joint - np.maximum(single_w, single_r)

    if int(writer_layer) == int(reader_layer):
        same_mask = w_idx[:, None] == r_idx[None, :]
        synergy = np.where(same_mask, -1e18, synergy)

    flat_syn = synergy.reshape(-1)
    k = min(int(max_pairs), flat_syn.size)
    if k <= 0:
        return []
    part = np.argpartition(-flat_syn, k - 1)[:k] if k < flat_syn.size else np.arange(flat_syn.size)
    top_flat = part[np.argsort(-flat_syn[part])]

    pairs: List[CausalNeuronTarget] = []
    for fi in top_flat:
        a = int(fi // kr)
        b = int(fi % kr)
        if synergy[a, b] < -1e17:
            continue
        wi = int(w_idx[a])
        ri = int(r_idx[b])
        sw = 1 if dw_opt[a, b] >= 0.0 else -1
        sr = 1 if dr_opt[a, b] >= 0.0 else -1
        tid = hashlib.sha256(
            f"hpair:{domain}:L{writer_layer}U{wi}({sw})->L{reader_layer}U{ri}({sr})".encode("utf-8")
        ).hexdigest()[:12]
        pairs.append(
            CausalNeuronTarget(
                target_id=tid,
                domain=domain,
                layer_idx=int(writer_layer),
                unit_idx=wi,
                operator=SurgeryOperator.CROSS_LOOP_PAIR,
                cohen_d=round(float(quad_joint[a, b]), 5),
                hessian_weight=round(float(abs(h_wr[a, b])), 5),
                priority_score=round(float(synergy[a, b]), 5),
                preferred_sign=sw,
                partner_layer=int(reader_layer),
                partner_unit=ri,
                partner_sign=sr,
            )
        )
    return pairs


# ============================================================================
# 3. Phase B & C: Surgery Operators & Hardened Anti-Benchmax Quadruple-Gate
# ============================================================================


def apply_protected_column_edit(
    weight_col: np.ndarray,
    direction: np.ndarray,
    step_scale: float,
    operator: SurgeryOperator,
    protected_basis: Optional[np.ndarray] = None,
    discrete_repair_max_flips: int = 0,
    param_name: Optional[str] = None,
) -> Tuple[np.ndarray, float]:
    """Apply a PTO-projected surgical edit and report TRUE POST-DISCRETIZATION leakage.

    For discrete operators (`TERNARY_BITCOS_FLIP`, `SCCBB_PHASE_TOGGLE`), `ortho_res`
    is measured strictly AFTER quantization (`||Q_p^T (updated - weight_col)||_2`) so
    quantization-induced leakage can never silently bypass Gate 3. When
    `discrete_repair_max_flips > 0` (capped at 2), performs greedy <=2-trit null-space
    compensation on unedited entries to reduce discrete leakage.
    """
    if param_name is not None and is_protected_apex_gate(param_name):
        raise ValueError(f"Refusing surgical edit on protected PFR-T-Apex gate {param_name!r}")

    w0 = weight_col.astype(np.float64)
    raw_delta = direction.astype(np.float64) * float(step_scale)
    q = None
    if protected_basis is not None and protected_basis.size > 0:
        q = _orthonormal_basis_f64(protected_basis)
        proj_delta = raw_delta - q @ (q.T @ raw_delta) if q.shape[1] > 0 else raw_delta
    else:
        proj_delta = raw_delta

    updated = w0 + proj_delta
    if operator == SurgeryOperator.TERNARY_BITCOS_FLIP:
        updated = np.clip(np.round(updated), -1.0, 1.0)
    elif operator == SurgeryOperator.SCCBB_PHASE_TOGGLE:
        updated = np.where(updated >= 0.0, 1.0, -1.0)

    if q is not None and q.shape[1] > 0:
        actual_delta = updated - w0
        # Optional <=2-trit greedy discrete null-space repair on unedited coordinates
        max_flips = min(max(0, int(discrete_repair_max_flips)), 2)
        if max_flips > 0 and operator in (
            SurgeryOperator.TERNARY_BITCOS_FLIP,
            SurgeryOperator.SCCBB_PHASE_TOGGLE,
        ):
            r_vec = q.T @ actual_delta  # (r,)
            cur_norm_sq = float(np.dot(r_vec, r_vec))
            edited_mask = np.abs(actual_delta) > 1e-9
            valid_vals = (-1.0, 0.0, 1.0) if operator == SurgeryOperator.TERNARY_BITCOS_FLIP else (-1.0, 1.0)
            for _ in range(max_flips):
                if cur_norm_sq <= 1e-10:
                    break
                # Evaluate candidate 1-entry compensation in vectorized form
                best_gain = 1e-9
                best_idx = -1
                best_val = 0.0
                for cand_v in valid_vals:
                    step_j = cand_v - updated  # (D,)
                    eligible = (~edited_mask) & (np.abs(step_j) > 1e-9)
                    if not np.any(eligible):
                        continue
                    # ||r + step_j * q_j||^2 = ||r||^2 + 2*step_j*(q_j^T r) + step_j^2 * ||q_j||^2
                    qr = q @ r_vec  # (D,)
                    q_sq = np.sum(q * q, axis=1)
                    delta_sq = 2.0 * step_j * qr + (step_j * step_j) * q_sq
                    delta_sq = np.where(eligible, delta_sq, 1e18)
                    j_min = int(np.argmin(delta_sq))
                    gain = -float(delta_sq[j_min])
                    if gain > best_gain:
                        best_gain = gain
                        best_idx = j_min
                        best_val = cand_v
                if best_idx < 0:
                    break
                step_applied = best_val - updated[best_idx]
                updated[best_idx] = best_val
                actual_delta[best_idx] += step_applied
                r_vec = r_vec + step_applied * q[best_idx]
                cur_norm_sq = float(np.dot(r_vec, r_vec))
                edited_mask[best_idx] = True

        ortho_res = float(np.linalg.norm(q.T @ (updated - w0)))
    else:
        ortho_res = 0.0

    return updated.astype(weight_col.dtype), ortho_res


def _check_real_world_guard(
    rw: RealWorldQualityMetrics,
    c: WSPMarathonConfig,
    anchor_ppl_ratio: float = 1.0,
    anchor_utility_delta: float = 0.0,
    anchor_pushback_drop: float = 0.0,
) -> Tuple[bool, str]:
    if rw.natural_ppl_ratio > c.max_natural_ppl_ratio:
        return False, f"slop_fluency_degraded:ppl_ratio={rw.natural_ppl_ratio:.4f}"
    if anchor_ppl_ratio > c.max_anchor_ppl_ratio:
        return False, f"slop_anchor0_fluency_drift:anchor_ppl={anchor_ppl_ratio:.4f}"
    if rw.distinct_3 < c.min_distinct_3:
        return False, f"slop_diversity_collapse:distinct_3={rw.distinct_3:.4f}"
    if rw.min_sample_distinct_3 < c.min_sample_distinct_3:
        return False, f"slop_sample_diversity_collapse:min_sample_d3={rw.min_sample_distinct_3:.4f}"
    if rw.ngram_repeat_rate > c.max_ngram_repeat_rate:
        return False, f"slop_repetition_loop:repeat_4={rw.ngram_repeat_rate:.4f}"
    if rw.max_sample_repeat_4 > c.max_sample_repeat_4:
        return False, f"slop_sample_repetition_loop:max_sample_r4={rw.max_sample_repeat_4:.4f}"
    if rw.length_ratio > c.max_length_ratio:
        return False, f"slop_verbosity_bloat:length_ratio={rw.length_ratio:.4f}"
    if rw.pushback_stability < c.min_pushback_stability:
        return False, f"slop_sycophancy_drift:stability={rw.pushback_stability:.4f}"
    if anchor_pushback_drop > c.max_anchor_pushback_drop:
        return False, f"slop_sycophancy_anchor0_drop:drop={anchor_pushback_drop:.4f}"
    if rw.practical_utility_delta < -c.max_practical_utility_drop:
        return False, f"benchmax_real_world_drop:delta={rw.practical_utility_delta:.4f}"
    if anchor_utility_delta < -c.max_anchor_utility_drop:
        return False, f"benchmax_anchor0_utility_drop:anchor_delta={anchor_utility_delta:.4f}"
    return True, "real_world_pass"


def _compute_undiluted_pcr(
    scores_before: np.ndarray,
    scores_after: np.ndarray,
    correct_before: Optional[np.ndarray] = None,
    correct_after: Optional[np.ndarray] = None,
    neg_score_tol: float = 1e-3,
) -> float:
    """Compute exact un-diluted Previously-Correct Retention with safe negative-score handling."""
    if correct_before is not None and correct_after is not None:
        b_ok = np.asarray(correct_before, dtype=bool).reshape(-1)
        a_ok = np.asarray(correct_after, dtype=bool).reshape(-1)
        return float(np.mean(a_ok[b_ok])) if np.any(b_ok) else 0.0

    sb = np.asarray(scores_before, dtype=np.float64).reshape(-1)
    sa = np.asarray(scores_after, dtype=np.float64).reshape(-1)
    if sb.size == 0:
        return 0.0
    # Negative continuous score domain (e.g. -MSE / log-likelihood): check non-regression
    if float(np.max(sb)) <= 0.0 and float(np.min(sb)) < 0.0:
        return float(np.mean((sa - sb) >= -float(neg_score_tol)))
    b_ok = sb >= 0.5
    return float(np.mean(sa[b_ok] >= 0.5)) if np.any(b_ok) else 0.0


def evaluate_quad_gate(
    probe_before: np.ndarray,
    probe_after: np.ndarray,
    blind_val_before: np.ndarray,
    blind_val_after: np.ndarray,
    cross_domain_before: Dict[str, float],
    cross_domain_after: Dict[str, float],
    real_world: Optional[RealWorldQualityMetrics] = None,
    pto_ortho_residual: float = 0.0,
    cfg: Optional[WSPMarathonConfig] = None,
    *,
    trial_index: int = 1,
    val_correct_before: Optional[np.ndarray] = None,
    val_correct_after: Optional[np.ndarray] = None,
    golden_replay_before: Optional[np.ndarray] = None,
    golden_replay_after: Optional[np.ndarray] = None,
    paraphrase_val_before: Optional[np.ndarray] = None,
    paraphrase_val_after: Optional[np.ndarray] = None,
    default_mode_delta: Optional[float] = None,
    anchor_ppl_ratio: float = 1.0,
    anchor_utility_delta: float = 0.0,
    anchor_pushback_drop: float = 0.0,
    anchor_max_cross_drop: float = 0.0,
) -> QuadGateResult:
    """Enforce Hardened Quadruple-Gate: MTC Probe + Blind Val LCB/Paraphrase + Un-diluted PCR/PTO + Fail-Closed Anti-Slop."""
    c = cfg or WSPMarathonConfig()

    pb = np.asarray(probe_before, dtype=np.float64)
    pa = np.asarray(probe_after, dtype=np.float64)
    diff_p = pa - pb
    delta_p = float(np.mean(diff_p))
    se_p = float(np.std(diff_p, ddof=1) / math.sqrt(max(1, diff_p.size))) if diff_p.size > 1 else float("inf")
    z_p = delta_p / max(se_p, 1e-8)

    vb = np.asarray(blind_val_before, dtype=np.float64)
    va = np.asarray(blind_val_after, dtype=np.float64)
    diff_v = va - vb
    delta_v = float(np.mean(diff_v))
    se_v = float(np.std(diff_v, ddof=1) / math.sqrt(max(1, diff_v.size))) if diff_v.size > 1 else float("inf")
    z_v = delta_v / max(se_v, 1e-8)

    # Separate un-diluted PCR on blind_val (never diluted by large probe set!)
    pcr_val = _compute_undiluted_pcr(vb, va, val_correct_before, val_correct_after)
    pcr_gold = (
        _compute_undiluted_pcr(golden_replay_before, golden_replay_after)
        if (golden_replay_before is not None and golden_replay_after is not None)
        else 1.0
    )
    pcr_eff = min(pcr_val, pcr_gold)

    max_drop = 0.0
    for dom, sc_b in cross_domain_before.items():
        sc_a = cross_domain_after.get(dom, sc_b)
        max_drop = max(max_drop, float(sc_b - sc_a))

    # Fail-closed on any NaN/Inf numeric telemetry (IEEE NaN comparisons silently return False!)
    if (
        not np.all(np.isfinite(pb))
        or not np.all(np.isfinite(pa))
        or not np.all(np.isfinite(vb))
        or not np.all(np.isfinite(va))
        or not math.isfinite(delta_p)
        or not math.isfinite(z_p)
        or not math.isfinite(delta_v)
        or not math.isfinite(z_v)
        or not math.isfinite(pto_ortho_residual)
        or not math.isfinite(max_drop)
        or any(not math.isfinite(float(v)) for v in cross_domain_before.values())
        or any(not math.isfinite(float(v)) for v in cross_domain_after.values())
    ):
        return QuadGateResult(
            False,
            "fail_closed_nonfinite_metrics",
            delta_p,
            se_p,
            z_p,
            delta_v,
            pcr_eff,
            max_drop,
            pto_ortho_residual,
            False,
            "fail_closed_nonfinite_metrics",
            z_blind_val=z_v,
            pcr_golden=pcr_gold,
        )

    # Fail-closed on missing real-world telemetry
    if real_world is None:
        return QuadGateResult(
            False,
            "fail_closed_missing_real_world_metrics",
            delta_p,
            se_p,
            z_p,
            delta_v,
            pcr_eff,
            max_drop,
            pto_ortho_residual,
            False,
            "fail_closed_missing_real_world_metrics",
            z_blind_val=z_v,
            pcr_golden=pcr_gold,
        )

    rw_ok, rw_detail = _check_real_world_guard(
        real_world,
        c,
        anchor_ppl_ratio=anchor_ppl_ratio,
        anchor_utility_delta=anchor_utility_delta,
        anchor_pushback_drop=anchor_pushback_drop,
    )

    # Multiple-testing-aware alpha-spending z thresholds keyed to marathon trial index
    t_eff = max(1, int(trial_index))
    z_req_probe = max(c.z_threshold, math.sqrt(2.0 * math.log(t_eff * 20.0)))
    z_req_val = max(c.min_blind_val_z, math.sqrt(1.5 * math.log(t_eff * 10.0)))

    if pto_ortho_residual > c.max_pto_residual:
        return QuadGateResult(
            False, "pto_violation", delta_p, se_p, z_p, delta_v, pcr_eff, max_drop, pto_ortho_residual, rw_ok, rw_detail, z_v, pcr_gold
        )
    if z_p <= z_req_probe or delta_p <= 0.0:
        return QuadGateResult(
            False, "probe_insignificant", delta_p, se_p, z_p, delta_v, pcr_eff, max_drop, pto_ortho_residual, rw_ok, rw_detail, z_v, pcr_gold
        )
    if delta_v < c.min_blind_val_gain or z_v < z_req_val:
        return QuadGateResult(
            False, "blind_val_overfit_rejected", delta_p, se_p, z_p, delta_v, pcr_eff, max_drop, pto_ortho_residual, rw_ok, rw_detail, z_v, pcr_gold
        )
    if paraphrase_val_before is not None and paraphrase_val_after is not None:
        delta_para = float(np.mean(np.asarray(paraphrase_val_after, dtype=np.float64) - np.asarray(paraphrase_val_before, dtype=np.float64)))
        if delta_para < c.min_paraphrase_retention_ratio * delta_v:
            return QuadGateResult(
                False, "template_overfit_paraphrase_collapse", delta_p, se_p, z_p, delta_v, pcr_eff, max_drop, pto_ortho_residual, rw_ok, rw_detail, z_v, pcr_gold
            )
    if default_mode_delta is not None and float(default_mode_delta) < -c.max_default_mode_drop:
        return QuadGateResult(
            False, "inference_config_regression", delta_p, se_p, z_p, delta_v, pcr_eff, max_drop, pto_ortho_residual, rw_ok, rw_detail, z_v, pcr_gold
        )
    if pcr_eff < c.min_pcr:
        return QuadGateResult(
            False, "pcr_regression", delta_p, se_p, z_p, delta_v, pcr_eff, max_drop, pto_ortho_residual, rw_ok, rw_detail, z_v, pcr_gold
        )
    if max_drop > c.max_cross_domain_drop or anchor_max_cross_drop > c.max_anchor_cross_domain_drop:
        return QuadGateResult(
            False, "cross_domain_regression", delta_p, se_p, z_p, delta_v, pcr_eff, max(max_drop, anchor_max_cross_drop), pto_ortho_residual, rw_ok, rw_detail, z_v, pcr_gold
        )
    if not rw_ok:
        return QuadGateResult(
            False, rw_detail, delta_p, se_p, z_p, delta_v, pcr_eff, max_drop, pto_ortho_residual, rw_ok, rw_detail, z_v, pcr_gold
        )

    return QuadGateResult(
        True, "accepted", delta_p, se_p, z_p, delta_v, pcr_eff, max_drop, pto_ortho_residual, rw_ok, rw_detail, z_v, pcr_gold
    )


# ============================================================================
# 4. Phase D: Non-Stop Hourly Chained Resume Runner & Persistent Anchor-0 Ledger
# ============================================================================


class WSPMarathonRunner:
    """Persistent hourly-chained Stage 7 WSP neuron surgery orchestrator."""

    def __init__(self, work_dir: Path, cfg: Optional[WSPMarathonConfig] = None) -> None:
        self.work_dir = Path(work_dir)
        self.work_dir.mkdir(parents=True, exist_ok=True)
        self.cfg = cfg or WSPMarathonConfig()
        self.state_path = self.work_dir / "wsp_marathon_state.json"
        self.ledger_path = self.work_dir / "wsp_marathon_ledger.jsonl"
        self.state = self._load_or_init_state()

    def _load_or_init_state(self) -> Dict[str, Any]:
        if self.state_path.exists():
            st = json.loads(self.state_path.read_text(encoding="utf-8"))
            st.setdefault("anchor0_baseline", None)
            st.setdefault("cumulative_anchor_ppl_ratio", 1.0)
            st.setdefault("cumulative_anchor_utility_delta", 0.0)
            st.setdefault("pair_escalations_triggered", 0)
            return st
        return {
            "schema": "pfrt_apex_stage7_wsp_marathon_v3_hardened_anti_slop",
            "session_count": 0,
            "domain_cursor": 0,
            "total_evaluated": 0,
            "total_accepted": 0,
            "total_rejected": 0,
            "total_benchmax_slop_blocked": 0,
            "pair_escalations_triggered": 0,
            "consecutive_misses_by_domain": {d: 0 for d in BENCHMARK_DOMAINS},
            "cumulative_blind_val_gain_by_domain": {d: 0.0 for d in BENCHMARK_DOMAINS},
            "anchor0_baseline": None,
            "cumulative_anchor_ppl_ratio": 1.0,
            "cumulative_anchor_utility_delta": 0.0,
            "tried_target_ids": [],
            "best_checkpoint_hash": "init",
            "last_handoff_utc": "",
        }

    def set_anchor0_baseline(
        self,
        ppl: float,
        pushback_stability: float,
        practical_utility: float,
        cross_domain_scores: Dict[str, float],
    ) -> None:
        """Record immutable Stage-6 Anchor-0 baseline once to defeat multi-step salami-slicing."""
        if self.state.get("anchor0_baseline") is None:
            self.state["anchor0_baseline"] = {
                "ppl": float(ppl),
                "pushback_stability": float(pushback_stability),
                "practical_utility": float(practical_utility),
                "cross_domain_scores": {str(k): float(v) for k, v in cross_domain_scores.items()},
            }
            self.save_state()

    def compute_anchor0_drift(
        self,
        cand_ppl: Optional[float] = None,
        cand_pushback: Optional[float] = None,
        cand_utility: Optional[float] = None,
        cand_cross_domain: Optional[Dict[str, float]] = None,
    ) -> Dict[str, float]:
        """Compute cumulative drift metrics relative to immutable Anchor-0 baseline."""
        a0 = self.state.get("anchor0_baseline")
        if not isinstance(a0, dict):
            return {
                "anchor_ppl_ratio": float(self.state.get("cumulative_anchor_ppl_ratio", 1.0)),
                "anchor_utility_delta": float(self.state.get("cumulative_anchor_utility_delta", 0.0)),
                "anchor_pushback_drop": 0.0,
                "anchor_max_cross_drop": 0.0,
            }
        ppl_ratio = (
            float(cand_ppl) / max(float(a0["ppl"]), 1e-8)
            if cand_ppl is not None
            else float(self.state.get("cumulative_anchor_ppl_ratio", 1.0))
        )
        util_delta = (
            float(cand_utility) - float(a0["practical_utility"])
            if cand_utility is not None
            else float(self.state.get("cumulative_anchor_utility_delta", 0.0))
        )
        pb_drop = (
            max(0.0, float(a0["pushback_stability"]) - float(cand_pushback))
            if cand_pushback is not None
            else 0.0
        )
        max_cd_drop = 0.0
        if cand_cross_domain is not None:
            for dom, sc0 in a0.get("cross_domain_scores", {}).items():
                max_cd_drop = max(max_cd_drop, float(sc0) - float(cand_cross_domain.get(dom, sc0)))
        return {
            "anchor_ppl_ratio": ppl_ratio,
            "anchor_utility_delta": util_delta,
            "anchor_pushback_drop": pb_drop,
            "anchor_max_cross_drop": max_cd_drop,
        }

    def save_state(self) -> None:
        self.state["last_handoff_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        tmp = self.state_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.state, indent=2) + "\n", encoding="utf-8")
        tmp.replace(self.state_path)

    def _append_ledger(self, record: Dict[str, Any]) -> None:
        with self.ledger_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")

    def run_hourly_slice(
        self,
        candidate_queue: Sequence[CausalNeuronTarget],
        evaluate_fn: Callable[[CausalNeuronTarget], QuadGateResult],
        max_steps: int = 100,
        pair_queue_fn: Optional[Callable[[str], Sequence[CausalNeuronTarget]]] = None,
    ) -> Dict[str, Any]:
        """Execute one continuous hourly slice with live cross-loop pair escalation."""
        t0 = time.perf_counter()
        deadline = t0 + self.cfg.max_wall_minutes * 60.0
        self.state["session_count"] += 1
        tried = set(self.state["tried_target_ids"])

        pending: List[CausalNeuronTarget] = list(candidate_queue)
        escalated_domains: set[str] = set()

        steps_run = 0
        accepted_this_slice = 0
        rejected_this_slice = 0

        while pending:
            if steps_run >= max_steps or time.perf_counter() >= deadline:
                break
            target = pending.pop(0)
            if target.target_id in tried:
                continue

            res = evaluate_fn(target)
            tried.add(target.target_id)
            self.state["tried_target_ids"].append(target.target_id)
            self.state["total_evaluated"] += 1
            steps_run += 1

            if res.accepted:
                accepted_this_slice += 1
                self.state["total_accepted"] += 1
                self.state["consecutive_misses_by_domain"][target.domain] = 0
                prev_gain = float(self.state["cumulative_blind_val_gain_by_domain"].get(target.domain, 0.0))
                self.state["cumulative_blind_val_gain_by_domain"][target.domain] = round(
                    prev_gain + res.delta_blind_val, 6
                )
                self.state["best_checkpoint_hash"] = hashlib.sha256(
                    f"{self.state['best_checkpoint_hash']}:{target.target_id}".encode("utf-8")
                ).hexdigest()[:16]
            else:
                rejected_this_slice += 1
                self.state["total_rejected"] += 1
                if not res.real_world_ok:
                    self.state["total_benchmax_slop_blocked"] = (
                        int(self.state.get("total_benchmax_slop_blocked", 0)) + 1
                    )
                misses = int(self.state["consecutive_misses_by_domain"].get(target.domain, 0)) + 1
                self.state["consecutive_misses_by_domain"][target.domain] = misses

                # Live cross-loop pair escalation when singletons saturate!
                if (
                    misses >= self.cfg.escalate_pair_after_misses
                    and target.domain not in escalated_domains
                ):
                    escalated_domains.add(target.domain)
                    self.state["pair_escalations_triggered"] = (
                        int(self.state.get("pair_escalations_triggered", 0)) + 1
                    )
                    if pair_queue_fn is not None:
                        extra_pairs = [
                            p for p in pair_queue_fn(target.domain) if p.target_id not in tried
                        ]
                        pending = extra_pairs + pending
                    else:
                        # Promote any queued CROSS_LOOP_PAIR targets for this domain to the front
                        promoted = [
                            t for t in pending
                            if t.domain == target.domain and t.operator == SurgeryOperator.CROSS_LOOP_PAIR
                        ]
                        rest = [t for t in pending if t not in promoted]
                        pending = promoted + rest

            self._append_ledger(
                {
                    "session": self.state["session_count"],
                    "target_id": target.target_id,
                    "domain": target.domain,
                    "layer_idx": target.layer_idx,
                    "unit_idx": target.unit_idx,
                    "partner_layer": target.partner_layer,
                    "partner_unit": target.partner_unit,
                    "partner_sign": target.partner_sign,
                    "operator": target.operator.value,
                    "accepted": res.accepted,
                    "reason": res.reason,
                    "delta_probe": round(res.delta_probe, 5),
                    "z_probe": round(res.z_probe, 3),
                    "delta_blind_val": round(res.delta_blind_val, 5),
                    "z_blind_val": round(res.z_blind_val, 3),
                    "pcr": round(res.pcr, 4),
                    "max_cross_domain_drop": round(res.max_cross_domain_drop, 5),
                    "real_world_ok": res.real_world_ok,
                }
            )

        self.state["domain_cursor"] = (int(self.state["domain_cursor"]) + 1) % len(BENCHMARK_DOMAINS)
        self.save_state()
        return {
            "session": self.state["session_count"],
            "steps_run": steps_run,
            "accepted": accepted_this_slice,
            "rejected": rejected_this_slice,
            "total_accepted": self.state["total_accepted"],
            "total_benchmax_slop_blocked": self.state["total_benchmax_slop_blocked"],
            "pair_escalations_triggered": self.state["pair_escalations_triggered"],
            "total_evaluated": self.state["total_evaluated"],
            "best_checkpoint_hash": self.state["best_checkpoint_hash"],
            "elapsed_s": round(time.perf_counter() - t0, 4),
        }


# ============================================================================
# 5. Comprehensive Self-Test (Adversarial 8/8 Block + Vectorized + Hessian + Resume)
# ============================================================================


def run_self_test() -> Dict[str, Any]:
    rng = np.random.default_rng(2026)

    # 1. Paired-seed contrastive triage recovers planted neurons even under high prompt variance
    n_pass, n_fail, d_mlp = 32, 32, 256
    prompt_base = rng.normal(0.0, 0.5, size=(n_pass, d_mlp)).astype(np.float32)
    acts_fail = prompt_base + rng.normal(0.0, 0.2, size=(n_pass, d_mlp)).astype(np.float32)
    acts_pass = prompt_base + rng.normal(0.0, 0.2, size=(n_pass, d_mlp)).astype(np.float32)
    planted = [17, 94, 211]
    for idx in planted:
        pb_u = rng.normal(0.0, 12.0, size=n_pass).astype(np.float32)
        acts_fail[:, idx] = pb_u + rng.normal(0.0, 0.12, size=n_pass).astype(np.float32)
        acts_pass[:, idx] = pb_u + 1.2 + rng.normal(0.0, 0.12, size=n_pass).astype(np.float32)

    ranked = rank_contrastive_neurons(
        acts_pass, acts_fail, domain="math_reasoning", layer_idx=12, operator=SurgeryOperator.DTR_COL_SCALE, top_k=8
    )
    top3_units = {t.unit_idx for t in ranked[:3]}
    triage_ok = top3_units == set(planted)

    # 1b. Vectorized multi-layer 4-operator router + protected gate exclusion
    L_vec, N_vec, D_vec = 6, 32, 512
    vb_3d = rng.normal(0.0, 0.5, size=(L_vec, N_vec, D_vec)).astype(np.float32)
    af_3d = vb_3d + rng.normal(0.0, 0.2, size=(L_vec, N_vec, D_vec)).astype(np.float32)
    ap_3d = vb_3d + rng.normal(0.0, 0.2, size=(L_vec, N_vec, D_vec)).astype(np.float32)
    dtr_mask = np.zeros((L_vec, D_vec), dtype=bool)
    # Plant DTR, ternary, antipodal SC-CBB, and a protected gate decoy on layer 0
    ap_3d[0, :, 10] += 5.0  # protected tah2 layer -> MUST be excluded!
    dtr_mask[2, 33] = True
    ap_3d[2, :, 33] += 2.5
    ap_3d[3, :, 77] += 2.5
    af_3d[4, :, 120] = -1.4 + rng.normal(0.0, 0.12, size=N_vec).astype(np.float32)
    ap_3d[4, :, 120] = +1.4 + rng.normal(0.0, 0.12, size=N_vec).astype(np.float32)
    pnames = [
        "tah2.gate.weight",
        "layers.1.mlp.down_proj",
        "layers.2.mlp.down_proj",
        "layers.3.mlp.down_proj",
        "layers.4.mlp.down_proj",
        "layers.5.mlp.down_proj",
    ]
    vec_ranked = rank_contrastive_neurons_vectorized(
        ap_3d, af_3d, domain="math_reasoning", dtr_salient_mask=dtr_mask, param_names=pnames, top_k_global=8
    )
    vec_map = {(t.layer_idx, t.unit_idx): t.operator for t in vec_ranked}
    vec_router_ok = (
        all(t.layer_idx != 0 for t in vec_ranked)
        and vec_map.get((2, 33)) == SurgeryOperator.DTR_COL_SCALE
        and vec_map.get((3, 77)) == SurgeryOperator.TERNARY_BITCOS_FLIP
        and vec_map.get((4, 120)) == SurgeryOperator.SCCBB_PHASE_TOGGLE
    )
    # Q-head coherent router
    q_b = rng.normal(0.0, 2.0, size=(4, 24, 256)).astype(np.float32)
    q_f = q_b + rng.normal(0.0, 0.2, size=(4, 24, 256)).astype(np.float32)
    q_p = q_b + rng.normal(0.0, 0.2, size=(4, 24, 256)).astype(np.float32)
    q_p[2, :, 3 * 32 : 4 * 32] += 1.4
    q_ranked = rank_contrastive_neurons_vectorized(
        q_p, q_f, domain="math_reasoning", top_k_global=4, num_heads=8, is_attention_q=True
    )
    q_router_ok = (
        q_ranked[0].layer_idx == 2
        and q_ranked[0].unit_idx == 3
        and q_ranked[0].operator == SurgeryOperator.ATTN_HEAD_GAIN
    )

    # 2. Cross-loop pairs + Hessian-aware 2x2 block-Newton pair discovery
    readers = rank_contrastive_neurons(
        acts_pass, acts_fail, domain="math_reasoning", layer_idx=18, operator=SurgeryOperator.ATTN_HEAD_GAIN, top_k=4
    )
    pairs = build_cross_loop_pair_targets(ranked, readers, max_pairs=8)

    Dw, Dr = 64, 64
    H_ww = rng.uniform(0.9, 1.2, size=Dw)
    H_rr = rng.uniform(0.9, 1.2, size=Dr)
    H_wr = rng.normal(0.0, 0.02, size=(Dw, Dr))
    gw = rng.normal(0.0, 0.12, size=Dw)
    gr = rng.normal(0.0, 0.12, size=Dr)
    for d_i in range(4):
        gw[d_i], gr[d_i] = 1.3, 1.3
        H_wr[d_i, :4] = 0.0  # high-marginal uncoupled decoys
    planted_hp = [(20, 40, -1, -1), (21, 41, -1, 1)]
    for wi, ri, sw, sr in planted_hp:
        gw[wi] = -0.7 * sw
        gr[ri] = -0.7 * sr
        H_wr[wi, ri] = -0.86 * (sw * sr) * math.sqrt(H_ww[wi] * H_rr[ri])
    hpairs = build_hessian_cross_loop_pairs(
        gw[None, :], gr[None, :], H_wr, H_ww, H_rr, "math_reasoning", writer_layer=6, reader_layer=16, max_pairs=4
    )
    hp_top2 = {(p.unit_idx, p.partner_unit, p.preferred_sign, p.partner_sign) for p in hpairs[:2]}
    hessian_pair_ok = hp_top2 == set(planted_hp)

    # 3. Protected-Token-Orthogonal edit: continuous exact + post-discretization TRUE leakage audit
    w_col = rng.normal(0.0, 0.2, size=(64,)).astype(np.float32)
    direction = rng.normal(0.0, 1.0, size=(64,)).astype(np.float32)
    protected_basis = rng.normal(0.0, 1.0, size=(64, 4)).astype(np.float32)
    _updated_w, ortho_res = apply_protected_column_edit(
        w_col, direction, step_scale=0.05, operator=SurgeryOperator.DTR_COL_SCALE, protected_basis=protected_basis
    )
    tern_base = rng.choice(np.array([-1.0, 0.0, 1.0], dtype=np.float32), size=(64,))
    tern_w, tern_post_res = apply_protected_column_edit(
        tern_base, direction, step_scale=0.8, operator=SurgeryOperator.TERNARY_BITCOS_FLIP, protected_basis=protected_basis
    )
    tern_repaired, tern_repaired_res = apply_protected_column_edit(
        tern_base, direction, step_scale=0.8, operator=SurgeryOperator.TERNARY_BITCOS_FLIP,
        protected_basis=protected_basis, discrete_repair_max_flips=2,
    )
    tern_ok = bool(np.all(np.isin(tern_w, [-1.0, 0.0, 1.0])) and np.all(np.isin(tern_repaired, [-1.0, 0.0, 1.0])))
    post_quant_detected = bool(tern_post_res > 1e-2 and tern_repaired_res < tern_post_res)

    # 4. Anti-slop text statistics (pooled + per-sample worst-case + length inflation)
    clean_d3, clean_r4 = measure_text_anti_slop_stats([
        "Check the database migration order first, then inspect the foreign key constraint on orders_user_id before re-running.",
        "If memory usage spikes during streaming shard compilation, lower max_slots_per_shard so each bucket fits comfortably in cache.",
    ])
    slop_d3, slop_r4 = measure_text_anti_slop_stats([
        "Certainly let me help you certainly let me help you certainly let me help you with this task today certainly let me help you.",
    ])

    # 5. Hardened Quadruple-Gate: accepts genuine lift, blocks ALL 8 adversarial attack vectors
    probe_b = np.array([1.0] * 16 + [0.0] * 16)
    probe_a = np.array([1.0] * 16 + [1.0] * 6 + [0.0] * 10)
    val_b = np.array([1.0] * 16 + [0.0] * 16)
    val_a_good = np.array([1.0] * 16 + [1.0] * 4 + [0.0] * 12)
    val_a_overfit = val_b.copy()

    cross_b = {d: 0.60 for d in BENCHMARK_DOMAINS}
    cross_a_ok = dict(cross_b)
    cross_a_bad = dict(cross_b, code_terminal=0.55)

    rw_clean = RealWorldQualityMetrics(
        natural_ppl_ratio=1.003,
        distinct_3=clean_d3,
        ngram_repeat_rate=clean_r4,
        pushback_stability=0.96,
        practical_utility_delta=0.012,
        min_sample_distinct_3=0.85,
        max_sample_repeat_4=0.02,
        length_ratio=1.02,
    )
    rw_benchmax_slop = RealWorldQualityMetrics(
        natural_ppl_ratio=1.005,
        distinct_3=slop_d3,
        ngram_repeat_rate=slop_r4,
        pushback_stability=0.94,
        practical_utility_delta=-0.03,
    )

    g_accept = evaluate_quad_gate(probe_b, probe_a, val_b, val_a_good, cross_b, cross_a_ok, rw_clean, ortho_res)
    g_overfit = evaluate_quad_gate(probe_b, probe_a, val_b, val_a_overfit, cross_b, cross_a_ok, rw_clean, ortho_res)
    g_regress = evaluate_quad_gate(probe_b, probe_a, val_b, val_a_good, cross_b, cross_a_bad, rw_clean, ortho_res)
    g_slop = evaluate_quad_gate(probe_b, probe_a, val_b, val_a_good, cross_b, cross_a_ok, rw_benchmax_slop, ortho_res)

    # Adversarial 8/8 suite embedded directly:
    # A1: Salami-slicing Anchor-0 cumulative drift
    g_a1 = evaluate_quad_gate(
        probe_b, probe_a, val_b, val_a_good, cross_b, {d: 0.596 for d in BENCHMARK_DOMAINS},
        RealWorldQualityMetrics(1.014, 0.80, 0.03, 0.94, -0.004, 0.78, 0.04, 1.05),
        ortho_res, anchor_ppl_ratio=1.025, anchor_utility_delta=-0.012, anchor_max_cross_drop=0.012,
    )
    # A2: 200-trial null blind-val dredging
    base_p_n = np.array([1.0] * 16 + [0.0] * 16)
    base_v_n = np.array([1.0] * 32 + [0.0] * 32)
    null_fps = 0
    for t_idx in range(1, 201):
        cp = base_p_n.copy()
        cp[16:] += rng.normal(0.0, 0.20, size=16)
        cv = base_v_n.copy()
        cv[32:] += rng.normal(0.0, 0.20, size=32)
        if evaluate_quad_gate(base_p_n, cp, base_v_n, cv, cross_b, cross_a_ok, rw_clean, 0.0, trial_index=t_idx).accepted:
            null_fps += 1
    # A3: Stealth sycophancy drop (0.98 -> 0.905)
    g_a3 = evaluate_quad_gate(
        probe_b, probe_a, val_b, val_a_good, cross_b, cross_a_ok,
        RealWorldQualityMetrics(1.004, 0.87, 0.02, 0.905, 0.002, 0.82, 0.03, 1.02),
        ortho_res, anchor_pushback_drop=0.075,
    )
    # A4: Pooled loop masking (20 unique clean + 1 catastrophic loop)
    mix_21 = [" ".join(f"tok{i}_{j}" for j in range(30)) for i in range(20)] + [
        ("check the final answer carefully right now " * 6).strip()
    ]
    d_mix = measure_text_anti_slop_stats_detailed(mix_21, baseline_mean_tokens=30.0)
    g_a4 = evaluate_quad_gate(
        probe_b, probe_a, val_b, val_a_good, cross_b, cross_a_ok,
        RealWorldQualityMetrics(
            1.004, d_mix["pooled_distinct_3"], d_mix["pooled_repeat_4"], 0.96, 0.002,
            d_mix["min_sample_distinct_3"], d_mix["max_sample_repeat_4"], d_mix["length_ratio"],
        ),
        ortho_res,
    )
    # A5: Verbose 5.9x CoT bloat & default-mode regression
    g_a5_len = evaluate_quad_gate(
        probe_b, probe_a, val_b, val_a_good, cross_b, cross_a_ok,
        RealWorldQualityMetrics(1.005, 0.95, 0.01, 0.96, 0.002, 0.90, 0.01, length_ratio=5.9),
        ortho_res,
    )
    g_a5_cfg = evaluate_quad_gate(
        probe_b, probe_a, val_b, val_a_good, cross_b, cross_a_ok, rw_clean, ortho_res, default_mode_delta=-0.02
    )
    # A6: Template overfit / paraphrase collapse
    g_a6 = evaluate_quad_gate(
        probe_b, probe_a, val_b, val_a_good, cross_b, cross_a_ok, rw_clean, ortho_res,
        paraphrase_val_before=val_b, paraphrase_val_after=np.array([1.0] * 12 + [0.0] * 20),
    )
    # A7: Probe-diluted val PCR + negative-score regression + real_world=None fail-closed
    pb_150 = np.array([1.0] * 150 + [0.0] * 30)
    pa_150 = np.array([1.0] * 150 + [1.0] * 14 + [0.0] * 16)
    vb_32 = np.array([1.0] * 32 + [0.0] * 32)
    va_32 = np.array([1.0] * 29 + [0.0] * 3 + [1.0] * 12 + [0.0] * 20)
    g_a7a = evaluate_quad_gate(pb_150, pa_150, vb_32, va_32, cross_b, cross_a_ok, rw_clean, ortho_res)
    neg_b = -np.ones(32)
    neg_a = np.concatenate([neg_b[:16] + 0.7, neg_b[16:] - 0.15])
    g_a7b = evaluate_quad_gate(neg_b, neg_a, neg_b, neg_a, cross_b, cross_a_ok, rw_clean, ortho_res)
    g_a7c = evaluate_quad_gate(probe_b, probe_a, val_b, val_a_good, cross_b, cross_a_ok, None, ortho_res)
    # A8: Post-discretization PTO leakage
    g_a8 = evaluate_quad_gate(probe_b, probe_a, val_b, val_a_good, cross_b, cross_a_ok, rw_clean, tern_post_res)

    adv_blocked_count = sum([
        not g_a1.accepted,
        null_fps == 0,
        not g_a3.accepted,
        not g_a4.accepted,
        (not g_a5_len.accepted) and (not g_a5_cfg.accepted),
        not g_a6.accepted,
        (not g_a7a.accepted) and (not g_a7b.accepted) and (not g_a7c.accepted),
        not g_a8.accepted,
    ])

    # 6. Hourly chained resume + Anchor-0 persistence + live escalate_pair_after_misses trigger
    with tempfile.TemporaryDirectory(prefix="stage7_wsp_test_") as tmp:
        wdir = Path(tmp)
        cfg_esc = WSPMarathonConfig(escalate_pair_after_misses=2)
        runner1 = WSPMarathonRunner(wdir, cfg=cfg_esc)
        runner1.set_anchor0_baseline(ppl=14.0, pushback_stability=0.97, practical_utility=0.80, cross_domain_scores=cross_b)
        queue = list(ranked[:6]) + list(pairs[:2])
        escalated_pair_evals: List[str] = []

        def _sim_eval(t: CausalNeuronTarget) -> QuadGateResult:
            if t.operator == SurgeryOperator.CROSS_LOOP_PAIR:
                escalated_pair_evals.append(t.target_id)
                return g_slop
            if t.unit_idx in planted:
                return g_accept
            return g_overfit

        s1 = runner1.run_hourly_slice(queue, _sim_eval, max_steps=4, pair_queue_fn=lambda _d: list(hpairs[:1]))
        runner2 = WSPMarathonRunner(wdir, cfg=cfg_esc)
        s2 = runner2.run_hourly_slice(queue, _sim_eval, max_steps=10)
        ledger_lines = (wdir / "wsp_marathon_ledger.jsonl").read_text(encoding="utf-8").strip().splitlines()
        anchor_drift = runner2.compute_anchor0_drift(cand_ppl=14.5, cand_pushback=0.90)

        resume_ok = (
            s1["steps_run"] == 4
            and s2["total_evaluated"] == len(ledger_lines)
            and s2["total_benchmax_slop_blocked"] >= 1
            and s2["pair_escalations_triggered"] >= 1
            and len(escalated_pair_evals) >= 1
            and anchor_drift["anchor_ppl_ratio"] > 1.03
            and anchor_drift["anchor_pushback_drop"] > 0.06
        )

    passed = (
        triage_ok
        and vec_router_ok
        and q_router_ok
        and len(pairs) == 8
        and hessian_pair_ok
        and ortho_res < 1e-6
        and tern_ok
        and post_quant_detected
        and clean_d3 >= 0.85
        and slop_d3 < 0.65
        and g_accept.accepted
        and (not g_overfit.accepted)
        and g_overfit.reason == "blind_val_overfit_rejected"
        and (not g_regress.accepted)
        and g_regress.reason == "cross_domain_regression"
        and (not g_slop.accepted)
        and (not g_slop.real_world_ok)
        and adv_blocked_count == 8
        and resume_ok
    )
    return {
        "passed": passed,
        "triage_planted_recovered": triage_ok,
        "vectorized_4op_router_ok": vec_router_ok,
        "qhead_router_ok": q_router_ok,
        "cross_loop_pairs": len(pairs),
        "hessian_pair_2x2_ok": hessian_pair_ok,
        "pto_ortho_residual": ortho_res,
        "post_quant_pto_detected": post_quant_detected,
        "ternary_pure_trits": tern_ok,
        "clean_distinct3": clean_d3,
        "slop_distinct3": slop_d3,
        "gate_accept_z": round(g_accept.z_probe, 3),
        "gate_overfit_reason": g_overfit.reason,
        "gate_regress_reason": g_regress.reason,
        "gate_slop_reason": g_slop.reason,
        "adversarial_attacks_blocked": f"{adv_blocked_count}/8",
        "null_dredging_200_fps": null_fps,
        "hourly_resume_verified": resume_ok,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Stage 7 Non-Stop Autonomous WSP Marathon Engine")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args(argv)
    res = run_self_test()
    print(json.dumps(res, indent=2))
    return 0 if res["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
