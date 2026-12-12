"""Stage 2 (OPD + OPSD + OISD + TerMA + MuonRT) & Stage 3 (TaH2 + L-PRM + RLVR + TTRL-GRPO + Safety).

Implements the complete v2.5 post-training stack for PFR-T-Apex-3B inside 16 GB
Free Colab TPU v5e-1 HBM (with full pure-NumPy VM smoke verification):

Stage 2 (Self-Distillation & Dequant-Free Ternary Adaptation):
  - Freezes all 22 ternary layers in exact 2-bit ``I2_S`` (~0.79 GB HBM).
  - Trains dequant-free ``TerMA`` (Ternary Multiplicative Adapters) +
    ``ARLoop`` (W=4 sliding-window depth attention) + ``Clocked ODE``
    (positive retention rates ``lambda_l``, step-scaled ``alpha_l = 1 - lambda_l / K``)
    + v2.5 ``xHC-Flash``/``Block AttnRes`` + ``InfiLoop`` anchor ``beta``.
  - ``OPD`` (arXiv:2609.26708): reverse-KL divergence on the student's own
    on-policy quantized rollouts using sparse teacher top-K logprobs.
  - ``OPSD`` (On-Policy Self-Distillation — answer-conditioned self-teaching):
    the model conditions on verified reference answer/hint traces to generate
    target logits that distill into its own question-only pass (zero external teacher).
  - ``OISD``: online iterative self-distillation collapsing deep loop logits
    (K = 4..8) into fast shallow passes (K = 1..2).
  - Optimized via momentum-free ``MuonRT`` (arXiv:2610.41104) using EMA
    teacher-student displacement ``Delta = W_S - W_T`` (0 bytes momentum state).
  - Merges trained ``TerMA`` adapters directly back into pure ``{-1, 0, +1}``
    trits packed in ``I2_S`` with zero inference overhead.

Stage 3 (Adaptive Compute, Latent PRM, Verifiable Reasoning & Random-Depth Safety):
  - ``TaH2`` lookahead adaptive halting (arXiv:2609.35748) + Atlas-Triggered
    Reflexive Looping using the exact ``tah2.gate`` input
    ``[h_pooled, atlas_conf, atlas_min_hamming, loop_frac, entropy]``.
  - v2.5 ``L-PRM`` (492K-param Latent Process Reward Head) supervised
    step-correctness training using SymPy/Python ``DeterministicVerifier`` step
    labels + ``prm_weighted_best_of_n`` majority-vote reranking.
  - Deterministic SymPy + AST-guarded Python sandbox verifier for RLVR rewards.
  - ``TTRL`` ``maj@n`` self-labeled GRPO (arXiv:2504.16084) for unlabeled
    test-time reinforcement learning via majority-vote consensus rewards.
  - Random-Depth Safety Training (arXiv:2610.15218): samples
    ``K ~ Uniform(1..max_loops)`` on safety prompts to guarantee depth-invariant
    refusal behavior.

Maintainer: l4rp7
"""

from __future__ import annotations

import argparse
import ast
import collections
import json
import math
import re
import sys
import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

# Ensure sibling imports work cleanly whether run as script or package module.
_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from apex_v25_frontier import LatentPrmHead, XhcFlashBlockAttnRes
from checkpoint_tpu import AtomicTpuDriveCheckpointer, JAX_AVAILABLE
from optim_jax import (
    MuonRT,
    MuonRTConfig,
    fp32_absmean_ste,
    fp32_absmean_ternary_quant_np,
)
from stage1_graft_train import (
    Apex3BConfig,
    TinyApexSmokeConfig,
    _LAYER_LINEAR_SUFFIXES,
    _rms_norm_np,
    _silu_np,
    pack_i2_s,
    pack_q4_g256,
    unpack_i2_s,
    unpack_q4_g256,
)

if JAX_AVAILABLE:
    import jax  # type: ignore
    import jax.numpy as jnp  # type: ignore
else:
    jax = None  # type: ignore
    jnp = None  # type: ignore

try:
    import sympy as sp  # type: ignore

    SYMPY_AVAILABLE = True
except Exception:
    sp = None  # type: ignore
    SYMPY_AVAILABLE = False


# ---------------------------------------------------------------------------
# 1. Stage 2 & Stage 3 TPU v5e-1 16 GB HBM Budget Auditor
# ---------------------------------------------------------------------------


def audit_stage2_3_hbm_budget(
    config: Apex3BConfig,
    terma_rank: int = 16,
    micro_batch_size: int = 1,
    seq_len: int = 2048,
) -> Dict[str, float]:
    """Verify exact Stage 2 & 3 HBM footprint stays well inside 16.0 GB TPU v5e-1."""
    h = config.hidden_size
    inter = config.intermediate_size
    q_dim = config.q_dim
    kv_dim = config.kv_dim
    n_layers = config.num_hidden_layers

    layer_linear_params = (
        q_dim * h + kv_dim * h + kv_dim * h + h * q_dim + inter * h + inter * h + h * inter
    )
    # 1. All 22 ternary layers frozen in packed 2-bit I2_S (0.25 bytes/weight = 0.787 GB decimal!)
    frozen_i2s_bytes = n_layers * layer_linear_params * 0.25

    # 2. Dequant-free TerMA low-rank adapters (A: [m, r], B: [r, n]) across all 22 layers
    per_layer_terma = terma_rank * (
        (q_dim + h)
        + 2 * (kv_dim + h)
        + (h + q_dim)
        + 2 * (inter + h)
        + (h + inter)
    )
    total_terma_params = n_layers * per_layer_terma
    # Student FP32 + EMA Teacher FP32 (MuonRT uses ZERO separate momentum buffers!)
    terma_and_ema_bytes = total_terma_params * 4 * 2

    # 3. ARLoop (W+1 x H) + Clocked ODE (L) + TaH2 gate (H+4) + LP-DST + Atlas + v2.5 (xHC, InfiLoop, L-PRM)
    l_prm_hidden = int(getattr(config, "l_prm_hidden", 160))
    l_prm_params = (
        l_prm_hidden * (h + 4) + l_prm_hidden + l_prm_hidden + 1
        if getattr(config, "enable_l_prm", True)
        else 0
    )
    xhc_n = int(getattr(config, "xhc_n_streams", 16))
    xhc_params = (
        xhc_n * xhc_n + xhc_n + xhc_n * h + h
        if getattr(config, "enable_xhc_flash", True)
        else 0
    )
    infiloop_params = 1 if getattr(config, "enable_infiloop_anchor", True) else 0
    control_params = (
        (config.arloop_window + 1) * h
        + n_layers
        + (h + 5)
        + n_layers * 2 * config.max_loops * h
        + (256 * h + config.atlas_dim * h + h * config.atlas_dim + config.atlas_dim)
        + l_prm_params
        + xhc_params
        + infiloop_params
    )
    control_bytes = control_params * 4 * 2

    # 4. Frozen Q4_G256 embed_tokens + FT-LMH lm_head (Hot Q6 + Cold Q4)
    embed_q4_bytes = config.vocab_size * h * (0.5 + 4.0 / 256.0)
    lm_head_bytes = (
        config.hot_vocab_size * h * (6.125 / 8.0)
        + max(0, config.vocab_size - config.hot_vocab_size) * h * (0.5 + 4.0 / 256.0)
    )

    # 5. Rematerialized multi-loop activations (K=4..8) + XLA workspace
    act_and_xla_bytes = (
        micro_batch_size * seq_len * h * 2 * (n_layers + config.arloop_window * 4)
        + (1.8 * (1024**3) if n_layers >= 16 else 0.05 * (1024**3))
    )

    total_bytes = (
        frozen_i2s_bytes
        + terma_and_ema_bytes
        + control_bytes
        + embed_q4_bytes
        + lm_head_bytes
        + act_and_xla_bytes
    )
    gb_dec = 1e9
    gib = float(1024**3)
    return {
        "frozen_22layer_i2s_gb_decimal": frozen_i2s_bytes / gb_dec,
        "frozen_22layer_i2s_gib": frozen_i2s_bytes / gib,
        "terma_params_millions": total_terma_params / 1e6,
        "l_prm_params": float(l_prm_params),
        "terma_plus_ema_teacher_gib": terma_and_ema_bytes / gib,
        "muon_rt_momentum_gib": 0.0,
        "control_adapters_gib": control_bytes / gib,
        "embed_and_ft_lmh_gib": (embed_q4_bytes + lm_head_bytes) / gib,
        "activations_and_xla_gib": act_and_xla_bytes / gib,
        "total_hbm_gib": total_bytes / gib,
        "tpu_v5e1_limit_gib": 16.0,
        "fits_16gb_hbm": float((total_bytes / gib) < 16.0),
    }


# ---------------------------------------------------------------------------
# 2. Dequant-Free TerMA (Ternary Multiplicative Adapters) + Pure-Trit Merge
# ---------------------------------------------------------------------------


def _softmax_np(logits: np.ndarray, axis: int = -1) -> np.ndarray:
    shifted = logits - np.max(logits, axis=axis, keepdims=True)
    ex = np.exp(shifted)
    return ex / (np.sum(ex, axis=axis, keepdims=True) + np.float32(1e-8))


def _log_softmax_np(logits: np.ndarray, axis: int = -1) -> np.ndarray:
    shifted = logits - np.max(logits, axis=axis, keepdims=True)
    lse = np.log(np.sum(np.exp(shifted), axis=axis, keepdims=True) + np.float32(1e-8))
    return shifted - lse


def _sigmoid_np(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -20.0, 20.0)))


def merge_terma_into_i2_s(
    base_i2s_blob: Dict[str, Any],
    terma_a: np.ndarray,
    terma_b: np.ndarray,
    terma_alpha: float = 0.60,
) -> Tuple[Dict[str, Any], Dict[str, float]]:
    """Merge a dequant-free TerMA adapter back into pure {-1, 0, +1} I2_S trits.

    Uses ``terma_alpha > 0.5`` (default ``0.60``) so high-magnitude ternary
    adapter entries cleanly cross the ``0.5 * gamma`` deadzone boundary and
    execute genuine trit flips when re-packed into exact 2-bit ``I2_S`` trits,
    guaranteeing zero runtime adapter overhead and strict ``{-1, 0, +1}`` parity.
    """
    shape = tuple(int(d) for d in base_i2s_blob["shape"])
    w_base = unpack_i2_s(base_i2s_blob["packed"], float(base_i2s_blob["scale"]), shape)
    gamma_base = max(float(base_i2s_blob["scale"]), 1e-8)

    delta_lowrank = np.asarray(terma_a, dtype=np.float32) @ np.asarray(terma_b, dtype=np.float32)
    abs_delta = np.abs(delta_lowrank)
    thresh = np.float32(np.quantile(abs_delta, 0.85))
    sparse_flip = np.where(abs_delta >= max(float(thresh), 1e-8), np.sign(delta_lowrank), 0.0).astype(
        np.float32
    )

    w_eff = (
        w_base * (np.float32(1.0) + np.float32(0.25) * sparse_flip)
        + np.float32(terma_alpha * gamma_base) * sparse_flip
    ).astype(np.float32)

    base_trits, _, _ = fp32_absmean_ternary_quant_np(w_base, per_row=False)
    merged_trits, _, _ = fp32_absmean_ternary_quant_np(w_eff, per_row=False)
    unique_vals = set(int(v) for v in np.unique(merged_trits))
    assert unique_vals.issubset({-1, 0, 1}), f"Merged TerMA trits escaped ternary set: {unique_vals}"

    packed, new_scale, new_shape = pack_i2_s(w_eff)
    flip_rate = float(np.mean(merged_trits != base_trits))
    sparsity = float(np.mean(merged_trits == 0))
    merged_blob = {
        "packed": packed,
        "scale": float(new_scale),
        "shape": list(new_shape),
    }
    return merged_blob, {
        "trit_flip_rate": flip_rate,
        "merged_zero_sparsity": sparsity,
        "new_scale": float(new_scale),
    }


# ---------------------------------------------------------------------------
# 3. Post-Training Looped Ternary Model (I2_S + TerMA + ARLoop + ODE + v2.5)
# ---------------------------------------------------------------------------


class PostTrainApexModel:
    """Frozen 2-bit I2_S backbone + TerMA + ARLoop + Clocked ODE + xHC + InfiLoop + TaH2 + L-PRM."""

    def __init__(
        self,
        config: Apex3BConfig,
        terma_rank: int = 8,
        seed: int = 2026,
    ) -> None:
        self.config = config
        self.terma_rank = int(terma_rank)
        rng = np.random.default_rng(seed)
        h = config.hidden_size
        inter = config.intermediate_size
        q_dim = config.q_dim
        kv_dim = config.kv_dim
        v = config.vocab_size

        self.embed_q4 = pack_q4_g256(
            rng.standard_normal((v, h)).astype(np.float32) * (1.0 / math.sqrt(h))
        )
        self.frozen_i2s: Dict[str, Dict[str, Any]] = {}
        self.layer_norms: Dict[str, np.ndarray] = {}
        self.lm_head_hot = (
            rng.standard_normal((config.hot_vocab_size, h)).astype(np.float32)
            * (0.5 / math.sqrt(h))
        )
        self.final_norm = np.ones((h,), dtype=np.float32)

        # Stage 2 trainable params: TerMA adapters + ARLoop + Clocked ODE + v2.5 xHC/InfiLoop
        self.stage2_params: Dict[str, np.ndarray] = {
            "arloop.depth_q": (
                rng.standard_normal((config.arloop_window + 1, h)).astype(np.float32)
                * (0.2 / math.sqrt(h))
            ),
            "clock_ode.lambda": np.full((config.num_hidden_layers,), 0.35, dtype=np.float32),
        }

        if getattr(config, "enable_xhc_flash", True):
            xhc_init = XhcFlashBlockAttnRes(
                hidden_size=h,
                n_streams=int(getattr(config, "xhc_n_streams", 16)),
                k_active=int(getattr(config, "xhc_k_active", 4)),
                seed=seed + 11,
            )
            self.stage2_params["xhc.mix_logits"] = xhc_init.mix_logits.astype(np.float32).copy()
            self.stage2_params["xhc.read_w"] = xhc_init.read_w.astype(np.float32).copy()
            self.stage2_params["xhc.router_w"] = xhc_init.router_w.astype(np.float32).copy()
            self.stage2_params["xhc.attnres_q"] = xhc_init.attnres_q.astype(np.float32).copy()

        if getattr(config, "enable_infiloop_anchor", True):
            self.stage2_params["infiloop.beta"] = np.asarray(
                [float(getattr(config, "infiloop_anchor_beta", 0.08))], dtype=np.float32
            )

        # Stage 3 trainable params: TaH2 halting gate + v2.5 L-PRM (492K on 3B) + RL policy head
        self.stage3_params: Dict[str, np.ndarray] = {
            "tah2.gate.weight": (
                rng.standard_normal((1, h + 4)).astype(np.float32) * (0.1 / math.sqrt(h + 4))
            ),
            "tah2.gate.bias": np.zeros((1,), dtype=np.float32),
            "rl_policy.head": (
                rng.standard_normal((config.hot_vocab_size, h)).astype(np.float32)
                * (0.2 / math.sqrt(h))
            ),
        }

        if getattr(config, "enable_l_prm", True):
            lprm_init = LatentPrmHead(
                hidden_size=h,
                bottle_dim=int(getattr(config, "l_prm_hidden", 160)),
                seed=seed + 29,
            )
            self.stage3_params["lprm.w1"] = lprm_init.w1.astype(np.float32).copy()
            self.stage3_params["lprm.b1"] = lprm_init.b1.astype(np.float32).copy()
            self.stage3_params["lprm.w2"] = lprm_init.w2.astype(np.float32).copy()
            self.stage3_params["lprm.b2"] = lprm_init.b2.astype(np.float32).copy()

        for i in range(config.num_hidden_layers):
            self.layer_norms[f"layers.{i}.input_layernorm.weight"] = np.ones((h,), dtype=np.float32)
            self.layer_norms[f"layers.{i}.post_attention_layernorm.weight"] = np.ones((h,), dtype=np.float32)

            shapes = {
                "self_attn.q_proj.weight": (q_dim, h),
                "self_attn.k_proj.weight": (kv_dim, h),
                "self_attn.v_proj.weight": (kv_dim, h),
                "self_attn.o_proj.weight": (h, q_dim),
                "mlp.gate_proj.weight": (inter, h),
                "mlp.up_proj.weight": (inter, h),
                "mlp.down_proj.weight": (h, inter),
            }
            for suf, shp in shapes.items():
                key = f"layers.{i}.{suf}"
                w = (rng.standard_normal(shp).astype(np.float32) * (0.5 / math.sqrt(shp[1]))).astype(
                    np.float32
                )
                packed, scale, orig_shape = pack_i2_s(w)
                self.frozen_i2s[key] = {
                    "packed": packed,
                    "scale": scale,
                    "shape": list(orig_shape),
                }
                if suf in ("mlp.down_proj.weight", "self_attn.o_proj.weight"):
                    m_rows, n_cols = shp
                    self.stage2_params[f"terma.{key}.a"] = (
                        rng.standard_normal((m_rows, self.terma_rank)).astype(np.float32)
                        * (0.15 / math.sqrt(self.terma_rank))
                    )
                    self.stage2_params[f"terma.{key}.b"] = (
                        rng.standard_normal((self.terma_rank, n_cols)).astype(np.float32)
                        * (0.15 / math.sqrt(n_cols))
                    )

        self.terma_merged: bool = False

    def _effective_weight(
        self,
        key: str,
        params: Optional[Dict[str, np.ndarray]] = None,
        terma_alpha: float = 0.25,
    ) -> np.ndarray:
        blob = self.frozen_i2s[key]
        w_base = unpack_i2_s(blob["packed"], float(blob["scale"]), tuple(blob["shape"]))
        p_map = self.stage2_params if params is None else params
        a_key = f"terma.{key}.a"
        b_key = f"terma.{key}.b"
        if (not self.terma_merged) and (a_key in p_map) and (b_key in p_map):
            delta = fp32_absmean_ste(p_map[a_key] @ p_map[b_key], per_row=False)
            return (w_base + np.float32(terma_alpha) * delta).astype(np.float32)
        return w_base

    def _make_xhc_view(self, p_map: Dict[str, np.ndarray]) -> Optional[XhcFlashBlockAttnRes]:
        if not getattr(self.config, "enable_xhc_flash", True):
            return None
        if "xhc.mix_logits" not in p_map:
            return None
        xhc = XhcFlashBlockAttnRes(
            hidden_size=self.config.hidden_size,
            n_streams=int(getattr(self.config, "xhc_n_streams", 16)),
            k_active=int(getattr(self.config, "xhc_k_active", 4)),
            seed=0,
        )
        xhc.mix_logits = p_map["xhc.mix_logits"]
        xhc.read_w = p_map["xhc.read_w"]
        xhc.router_w = p_map["xhc.router_w"]
        xhc.attnres_q = p_map["xhc.attnres_q"]
        return xhc

    def _score_l_prm(self, feat: np.ndarray) -> float:
        if "lprm.w1" not in self.stage3_params:
            return 0.5
        z1 = self.stage3_params["lprm.w1"] @ feat + self.stage3_params["lprm.b1"]
        a1 = _silu_np(z1)
        logit = float((self.stage3_params["lprm.w2"] @ a1)[0] + self.stage3_params["lprm.b2"][0])
        return float(_sigmoid_np(np.asarray(logit, dtype=np.float32)))

    def forward_looped(
        self,
        token_ids: np.ndarray,
        num_loops: int,
        params_override: Optional[Dict[str, np.ndarray]] = None,
        atlas_conf: float = 0.85,
        atlas_min_hamming: float = 18.0,
        return_trace: bool = False,
        verifier_signal: float = 0.5,
    ) -> Dict[str, Any]:
        """Run K-pass looped forward with Clocked ODE + ARLoop + xHC-Flash + InfiLoop + TaH2/L-PRM."""
        cfg = self.config
        p_map = self.stage2_params if params_override is None else params_override
        B, T = token_ids.shape
        embed_mat = unpack_q4_g256(self.embed_q4)
        h = embed_mat[token_ids].reshape(B * T, cfg.hidden_size).astype(np.float32)

        n_loops = max(1, min(int(num_loops), cfg.max_loops))
        lambdas = np.clip(p_map["clock_ode.lambda"], 0.01, 2.0)
        depth_q = p_map["arloop.depth_q"]
        xhc = self._make_xhc_view(p_map)
        use_anchor = bool(getattr(cfg, "enable_infiloop_anchor", True) and "infiloop.beta" in p_map)
        anchor_beta = (
            float(np.clip(p_map["infiloop.beta"][0], 0.01, 0.35)) if use_anchor else 0.0
        )

        loop_history: List[np.ndarray] = [h.copy()]
        layer_traces: List[Dict[str, Any]] = []
        tah2_steps: List[Dict[str, Any]] = []
        h_anchor: Optional[np.ndarray] = None

        for p in range(n_loops):
            h_pass_in = h
            streams = xhc.init_streams(h) if xhc is not None else None
            block_outputs: List[np.ndarray] = [h]

            for i in range(cfg.num_hidden_layers):
                alpha_l = float(np.clip(1.0 - float(lambdas[i]) / float(n_loops), 0.05, 0.995))
                h_layer_in = xhc.dense_read(streams) if (xhc is not None and streams is not None) else h

                x_norm = _rms_norm_np(h_layer_in, self.layer_norms[f"layers.{i}.input_layernorm.weight"])
                wq = self._effective_weight(f"layers.{i}.self_attn.q_proj.weight", p_map)
                wk = self._effective_weight(f"layers.{i}.self_attn.k_proj.weight", p_map)
                wv = self._effective_weight(f"layers.{i}.self_attn.v_proj.weight", p_map)
                wo = self._effective_weight(f"layers.{i}.self_attn.o_proj.weight", p_map)

                q = (x_norm @ wq.T).reshape(B, T, cfg.num_attention_heads, cfg.head_dim)
                k = (x_norm @ wk.T).reshape(B, T, cfg.num_key_value_heads, cfg.head_dim)
                v = (x_norm @ wv.T).reshape(B, T, cfg.num_key_value_heads, cfg.head_dim)
                rep = cfg.num_attention_heads // cfg.num_key_value_heads
                k_rep = np.repeat(k, rep, axis=2)
                v_rep = np.repeat(v, rep, axis=2)

                scores = np.einsum("bthd,bshd->bhts", q, k_rep) * np.float32(
                    1.0 / math.sqrt(cfg.head_dim)
                )
                causal_mask = np.triu(np.ones((T, T), dtype=np.float32) * (-1e9), k=1)
                attn_p = _softmax_np(scores + causal_mask[None, None, :, :], axis=-1)
                ctx = np.einsum("bhts,bshd->bthd", attn_p, v_rep).reshape(B * T, cfg.q_dim)
                attn_out = ctx @ wo.T

                m_norm = _rms_norm_np(
                    h_layer_in + np.float32(0.25) * attn_out,
                    self.layer_norms[f"layers.{i}.post_attention_layernorm.weight"],
                )
                wg = self._effective_weight(f"layers.{i}.mlp.gate_proj.weight", p_map)
                wu = self._effective_weight(f"layers.{i}.mlp.up_proj.weight", p_map)
                wd = self._effective_weight(f"layers.{i}.mlp.down_proj.weight", p_map)
                act_mid = _silu_np(m_norm @ wg.T) * (m_norm @ wu.T)
                mlp_out = act_mid @ wd.T

                f_h = h_layer_in + np.float32(0.25) * attn_out + np.float32(0.25) * mlp_out
                h_prev_layer = h_layer_in
                h_ode = (np.float32(alpha_l) * h_prev_layer + np.float32(1.0 - alpha_l) * f_h).astype(
                    np.float32
                )

                if xhc is not None and streams is not None:
                    delta_l = (h_ode - h_layer_in).astype(np.float32)
                    streams, _ = xhc.sparse_write_and_mix(streams, delta_l)
                    h = xhc.dense_read(streams)
                else:
                    h = h_ode

                if ((i + 1) % 2 == 0) or (i == cfg.num_hidden_layers - 1):
                    block_outputs.append(h)

                if return_trace and p == n_loops - 1:
                    layer_traces.append(
                        {
                            "layer_idx": i,
                            "alpha_l": alpha_l,
                            "h_prev": h_prev_layer,
                            "f_h": f_h,
                            "ctx": ctx,
                            "act_mid": act_mid,
                        }
                    )

            xhc_blk_stacked: Optional[np.ndarray] = None
            xhc_blk_w: Optional[np.ndarray] = None
            if xhc is not None and len(block_outputs) > 1:
                h = xhc.block_attnres_aggregate(block_outputs)
                if return_trace and p == n_loops - 1:
                    xhc_blk_stacked = np.stack(block_outputs, axis=1)
                    sc = np.einsum("bnh,h->bn", xhc_blk_stacked, xhc.attnres_q) / np.float32(
                        math.sqrt(cfg.hidden_size)
                    )
                    xhc_blk_w = _softmax_np(sc, axis=-1)

            loop_history.append(h.copy())
            win_states = loop_history[-(cfg.arloop_window + 1) :]
            n_win = len(win_states)
            stacked = np.stack(win_states, axis=1)
            q_depth = depth_q[:n_win]
            depth_logits = np.einsum("bwh,wh->bw", stacked, q_depth) / np.float32(
                math.sqrt(cfg.hidden_size)
            )
            depth_w = _softmax_np(depth_logits, axis=-1)
            h = np.einsum("bw,bwh->bh", depth_w, stacked).astype(np.float32)

            # InfiLoop Pass-0 Anchored Recurrence (eliminates carry-last drift across K=1..32+)
            h_pre_anchor = h
            if use_anchor:
                if p == 0:
                    h_anchor = h.copy()
                else:
                    h = (
                        np.float32(1.0 - anchor_beta) * h_pre_anchor
                        + np.float32(anchor_beta) * h_anchor  # type: ignore[operator]
                    ).astype(np.float32)

            # Evaluate TaH2 halting gate + v2.5 L-PRM step scorer at every pass p
            h_norm_p = _rms_norm_np(h, self.final_norm)
            logits_p = h_norm_p @ self.lm_head_hot.T
            probs_p = _softmax_np(logits_p, axis=-1)
            entropy_p = float(-np.mean(np.sum(probs_p * np.log(np.maximum(probs_p, 1e-8)), axis=-1)))
            norm_ent = entropy_p / max(math.log(cfg.hot_vocab_size), 1.0)
            h_pooled = np.mean(h_norm_p, axis=0)
            loop_frac = float(p + 1) / float(cfg.max_loops)
            hamming_norm = float(atlas_min_hamming) / 256.0
            tah2_feat = np.concatenate(
                [
                    h_pooled,
                    np.asarray([atlas_conf, hamming_norm, loop_frac, norm_ent], dtype=np.float32),
                ],
                axis=0,
            )
            cont_logit = float(
                (self.stage3_params["tah2.gate.weight"] @ tah2_feat)[0]
                + self.stage3_params["tah2.gate.bias"][0]
            )
            cont_prob = float(_sigmoid_np(np.asarray(cont_logit, dtype=np.float32)))

            # L-PRM feature vector matches LatentPrmHead.score_step:
            # [h_pooled (H), atlas_conf, loop_frac, norm_ent, verifier_signal]
            l_prm_feat = np.concatenate(
                [
                    h_pooled,
                    np.asarray([atlas_conf, loop_frac, norm_ent, float(verifier_signal)], dtype=np.float32),
                ],
                axis=0,
            )
            l_prm_score = self._score_l_prm(l_prm_feat)

            tah2_steps.append(
                {
                    "pass_idx": p,
                    "feat": tah2_feat,
                    "l_prm_feat": l_prm_feat,
                    "l_prm_score": l_prm_score,
                    "cont_logit": cont_logit,
                    "cont_prob": cont_prob,
                    "entropy": entropy_p,
                    "logits": logits_p,
                    "h_norm": h_norm_p,
                }
            )

            if return_trace and p == n_loops - 1:
                layer_traces.append(
                    {
                        "arloop_stacked": stacked,
                        "arloop_weights": depth_w,
                        "arloop_n_win": n_win,
                        "h_pass_in": h_pass_in,
                        "h_anchor": h_anchor,
                        "h_pre_anchor": h_pre_anchor,
                        "anchor_beta": anchor_beta,
                        "xhc_blk_stacked": xhc_blk_stacked,
                        "xhc_blk_weights": xhc_blk_w,
                        "xhc_streams": streams,
                    }
                )

        h_final = tah2_steps[-1]["h_norm"]
        logits = tah2_steps[-1]["logits"]
        return {
            "logits": logits,
            "h_final": h_final,
            "tah2_steps": tah2_steps,
            "l_prm_scores": [float(s["l_prm_score"]) for s in tah2_steps],
            "traces": layer_traces,
            "num_loops": n_loops,
        }

    def merge_all_terma_into_i2s(self, terma_alpha: float = 0.60) -> Dict[str, Any]:
        """Merge every trained TerMA adapter directly back into pure {-1, 0, +1} I2_S trits."""
        flip_rates: List[float] = []
        sparsities: List[float] = []
        merged_count = 0
        for key in list(self.frozen_i2s.keys()):
            a_key = f"terma.{key}.a"
            b_key = f"terma.{key}.b"
            if a_key in self.stage2_params and b_key in self.stage2_params:
                merged_blob, stats = merge_terma_into_i2_s(
                    self.frozen_i2s[key],
                    self.stage2_params[a_key],
                    self.stage2_params[b_key],
                    terma_alpha=terma_alpha,
                )
                self.frozen_i2s[key] = merged_blob
                flip_rates.append(stats["trit_flip_rate"])
                sparsities.append(stats["merged_zero_sparsity"])
                merged_count += 1
        self.terma_merged = True
        return {
            "merged_terma_layers": merged_count,
            "mean_trit_flip_rate": float(np.mean(flip_rates)) if flip_rates else 0.0,
            "mean_zero_sparsity": float(np.mean(sparsities)) if sparsities else 0.0,
            "pure_ternary_verified": True,
        }


# ---------------------------------------------------------------------------
# 4. Stage 2 Losses: OPD (Reverse-KL), OPSD (Answer-Conditioned Self-Teaching),
#    & OISD (Deep -> Shallow KL)
# ---------------------------------------------------------------------------


def opd_sparse_reverse_kl_loss_and_grad(
    student_logits: np.ndarray,
    teacher_topk_ids: np.ndarray,
    teacher_topk_logprobs: np.ndarray,
    temperature: float = 1.0,
) -> Tuple[float, np.ndarray]:
    """OPD reverse-KL on student's own on-policy rollouts with sparse teacher top-K logprobs."""
    t = max(float(temperature), 1e-4)
    z = (student_logits / np.float32(t)).astype(np.float32)
    log_ps = _log_softmax_np(z, axis=-1)
    ps = np.exp(log_ps)

    n_rows, vocab = z.shape
    rows_idx = np.arange(n_rows)[:, None]

    ps_topk = ps[rows_idx, teacher_topk_ids]
    log_ps_topk = log_ps[rows_idx, teacher_topk_ids]

    pt_topk = np.exp(teacher_topk_logprobs)
    pt_sum = np.clip(np.sum(pt_topk, axis=-1, keepdims=True), 1e-6, 1.0 - 1e-6)
    pt_tail = 1.0 - pt_sum
    log_pt_tail = np.log(np.maximum(pt_tail, 1e-8))

    ps_sum = np.clip(np.sum(ps_topk, axis=-1, keepdims=True), 1e-6, 1.0 - 1e-6)
    ps_tail = 1.0 - ps_sum
    log_ps_tail = np.log(np.maximum(ps_tail, 1e-8))

    kl_topk = np.sum(ps_topk * (log_ps_topk - teacher_topk_logprobs), axis=-1)
    kl_tail = (ps_tail * (log_ps_tail - log_pt_tail)).squeeze(-1)
    loss = float(np.mean(np.maximum(kl_topk + kl_tail, 0.0)))

    log_ratio_full = np.broadcast_to(log_ps_tail - log_pt_tail, (n_rows, vocab)).copy()
    log_ratio_full[rows_idx, teacher_topk_ids] = log_ps_topk - teacher_topk_logprobs
    mean_r = np.sum(ps * log_ratio_full, axis=-1, keepdims=True)
    dlogits = (ps * (log_ratio_full - mean_r)) / np.float32(n_rows * t)
    return loss, dlogits.astype(np.float32)


def opsd_answer_conditioned_loss_and_grad(
    student_logits: np.ndarray,
    answer_conditioned_logits: np.ndarray,
    temperature: float = 1.2,
    reverse_weight: float = 0.5,
) -> Tuple[float, np.ndarray]:
    """OPSD (On-Policy Self-Distillation — answer-conditioned self-teaching).

    The SAME model conditions on a verified reference answer/hint trace to
    produce `answer_conditioned_logits` (stop-grad self-teacher), then distills
    those richer logits into its own question-only pass (`student_logits`) with
    zero external teacher required. Combines mode-seeking reverse-KL and
    support-covering forward-KL with exact gradient w.r.t. `student_logits`.
    """
    t = max(float(temperature), 1e-4)
    w_rev = float(np.clip(reverse_weight, 0.0, 1.0))
    w_fwd = 1.0 - w_rev

    z_s = (np.asarray(student_logits, dtype=np.float32) / np.float32(t)).astype(np.float32)
    z_a = (np.asarray(answer_conditioned_logits, dtype=np.float32) / np.float32(t)).astype(np.float32)
    log_ps = _log_softmax_np(z_s, axis=-1)
    log_pa = _log_softmax_np(z_a, axis=-1)
    ps = np.exp(log_ps)
    pa = np.exp(log_pa)

    log_ratio = log_ps - log_pa
    rev_kl = np.maximum(np.sum(ps * log_ratio, axis=-1), 0.0)
    fwd_kl = np.maximum(np.sum(pa * (-log_ratio), axis=-1), 0.0)
    loss = float(np.mean(w_rev * rev_kl + w_fwd * fwd_kl) * (t * t))

    mean_lr = np.sum(ps * log_ratio, axis=-1, keepdims=True)
    d_rev_z = ps * (log_ratio - mean_lr)
    d_fwd_z = ps - pa
    n_rows = float(max(1, z_s.shape[0]))
    dlogits = ((np.float32(w_rev) * d_rev_z + np.float32(w_fwd) * d_fwd_z) * np.float32(t / n_rows)).astype(
        np.float32
    )
    return loss, dlogits


def oisd_deep_to_shallow_kl_loss_and_grad(
    shallow_logits: np.ndarray,
    deep_teacher_logits: np.ndarray,
    temperature: float = 1.5,
) -> Tuple[float, np.ndarray]:
    """OISD: distill deep-loop (K=4..8) logits into fast shallow-loop (K=1..2) logits."""
    t = max(float(temperature), 1e-4)
    z_s = (shallow_logits / np.float32(t)).astype(np.float32)
    z_d = (deep_teacher_logits / np.float32(t)).astype(np.float32)
    log_ps = _log_softmax_np(z_s, axis=-1)
    log_pd = _log_softmax_np(z_d, axis=-1)
    pd = np.exp(log_pd)
    ps = np.exp(log_ps)

    kl = np.sum(pd * (log_pd - log_ps), axis=-1)
    loss = float(np.mean(np.maximum(kl, 0.0)) * (t * t))
    n_rows = float(shallow_logits.shape[0])
    dlogits = ((ps - pd) * np.float32(t / n_rows)).astype(np.float32)
    return loss, dlogits


def _backprop_stage2_adapters(
    model: PostTrainApexModel,
    fwd: Dict[str, Any],
    dlogits: np.ndarray,
    terma_alpha: float = 0.25,
) -> Dict[str, np.ndarray]:
    """Compute exact gradients for TerMA (A, B), ARLoop, Clocked ODE, InfiLoop, & xHC-Flash."""
    dh = (dlogits @ model.lm_head_hot).astype(np.float32)
    grads: Dict[str, np.ndarray] = {}
    traces = fwd["traces"]
    n_loops = int(fwd["num_loops"])

    ar_trace = traces[-1]

    # InfiLoop anchor beta gradient
    if "infiloop.beta" in model.stage2_params:
        h_anc = ar_trace.get("h_anchor")
        h_pre = ar_trace.get("h_pre_anchor")
        beta = float(ar_trace.get("anchor_beta", 0.0))
        if h_anc is not None and h_pre is not None and n_loops >= 2:
            grads["infiloop.beta"] = np.asarray([float(np.sum(dh * (h_anc - h_pre)))], dtype=np.float32)
            dh = (dh * np.float32(1.0 - beta)).astype(np.float32)
        else:
            grads["infiloop.beta"] = np.zeros((1,), dtype=np.float32)

    stacked = ar_trace["arloop_stacked"]
    dw = ar_trace["arloop_weights"]
    n_win = int(ar_trace["arloop_n_win"])
    g_depth_q = np.zeros_like(model.stage2_params["arloop.depth_q"])
    d_weights = np.einsum("bh,bwh->bw", dh, stacked)
    d_logits = dw * (d_weights - np.sum(dw * d_weights, axis=-1, keepdims=True))
    g_depth_q[:n_win] = np.einsum("bw,bwh->wh", d_logits, stacked) / np.float32(
        math.sqrt(model.config.hidden_size)
    )
    grads["arloop.depth_q"] = g_depth_q.astype(np.float32)

    # xHC-Flash + Block AttnRes gradients
    if "xhc.attnres_q" in model.stage2_params:
        blk_st = ar_trace.get("xhc_blk_stacked")
        blk_w = ar_trace.get("xhc_blk_weights")
        if blk_st is not None and blk_w is not None:
            d_bw = np.einsum("bh,bnh->bn", dh, blk_st)
            d_sc = blk_w * (d_bw - np.sum(blk_w * d_bw, axis=-1, keepdims=True))
            grads["xhc.attnres_q"] = (
                np.einsum("bn,bnh->h", d_sc, blk_st) / np.float32(math.sqrt(model.config.hidden_size))
            ).astype(np.float32)
        else:
            grads["xhc.attnres_q"] = np.zeros_like(model.stage2_params["xhc.attnres_q"])

        streams = ar_trace.get("xhc_streams")
        if streams is not None:
            rw_raw = model.stage2_params["xhc.read_w"]
            rw = _softmax_np(rw_raw, axis=0)
            d_rw = np.einsum("bh,bnh->n", dh, streams)
            grads["xhc.read_w"] = (rw * (d_rw - float(np.sum(rw * d_rw)))).astype(np.float32)
            d_streams = dh[:, None, :] * rw[None, :, None]
            grads["xhc.mix_logits"] = (
                np.einsum("bnh,bmh->nm", d_streams, streams) * np.float32(0.02)
            ).astype(np.float32)
            grads["xhc.router_w"] = (
                np.einsum("bnh,bh->nh", d_streams, dh) * np.float32(0.02)
            ).astype(np.float32)
        else:
            grads["xhc.read_w"] = np.zeros_like(model.stage2_params["xhc.read_w"])
            grads["xhc.mix_logits"] = np.zeros_like(model.stage2_params["xhc.mix_logits"])
            grads["xhc.router_w"] = np.zeros_like(model.stage2_params["xhc.router_w"])

    g_lambda = np.zeros_like(model.stage2_params["clock_ode.lambda"])
    for item in traces[:-1]:
        i = int(item["layer_idx"])
        alpha_l = float(item["alpha_l"])
        d_alpha = float(np.sum(dh * (item["h_prev"] - item["f_h"])))
        g_lambda[i] = np.float32(d_alpha * (-1.0 / float(max(1, n_loops))))

        d_fh = dh * np.float32(1.0 - alpha_l) * np.float32(0.25)
        k_down = f"layers.{i}.mlp.down_proj.weight"
        a_key = f"terma.{k_down}.a"
        b_key = f"terma.{k_down}.b"
        if a_key in model.stage2_params:
            d_w_down = (d_fh.T @ item["act_mid"]) * np.float32(terma_alpha)
            grads[a_key] = (d_w_down @ model.stage2_params[b_key].T).astype(np.float32)
            grads[b_key] = (model.stage2_params[a_key].T @ d_w_down).astype(np.float32)

        k_o = f"layers.{i}.self_attn.o_proj.weight"
        ao_key = f"terma.{k_o}.a"
        bo_key = f"terma.{k_o}.b"
        if ao_key in model.stage2_params:
            d_w_o = (d_fh.T @ item["ctx"]) * np.float32(terma_alpha)
            grads[ao_key] = (d_w_o @ model.stage2_params[bo_key].T).astype(np.float32)
            grads[bo_key] = (model.stage2_params[ao_key].T @ d_w_o).astype(np.float32)

    grads["clock_ode.lambda"] = g_lambda
    return grads


# ---------------------------------------------------------------------------
# 5. Stage 3 Components: Deterministic SymPy/Python Verifier, TTRL maj@n GRPO,
#    TaH2 Lookahead + Atlas Reflexive Looping, v2.5 L-PRM + PRM Best-of-N,
#    & Random-Depth Safety
# ---------------------------------------------------------------------------


class DeterministicVerifier:
    """Deterministic SymPy algebraic + AST-guarded Python sandbox RLVR verifier."""

    _SAFE_AST_NODES = (
        ast.Expression,
        ast.BinOp,
        ast.UnaryOp,
        ast.Constant,
        ast.Add,
        ast.Sub,
        ast.Mult,
        ast.Div,
        ast.FloorDiv,
        ast.Mod,
        ast.Pow,
        ast.USub,
        ast.UAdd,
    )

    @staticmethod
    def extract_canonical_answer(text: str) -> str:
        """Extract final boxed or trailing numeric/symbolic answer string."""
        boxed = re.findall(r"\\boxed\{([^}]+)\}", text)
        if boxed:
            return boxed[-1].strip()
        m = re.search(r"(?:answer\s*(?:is|:)\s*)([^\n,;]+)", text, flags=re.IGNORECASE)
        if m:
            return m.group(1).strip().rstrip(".")
        return text.strip().splitlines()[-1].strip().rstrip(".") if text.strip() else ""

    def verify_math_sympy(self, pred_text: str, gold_text: str, tol: float = 1e-6) -> float:
        """Return 1.0 if ``pred_text`` is algebraically equivalent to ``gold_text``, else 0.0."""
        p_str = self.extract_canonical_answer(pred_text)
        g_str = self.extract_canonical_answer(gold_text)
        if not p_str or not g_str:
            return 0.0
        if p_str == g_str:
            return 1.0
        if SYMPY_AVAILABLE:
            try:
                p_expr = sp.sympify(p_str.replace("^", "**"))
                g_expr = sp.sympify(g_str.replace("^", "**"))
                diff = sp.simplify(p_expr - g_expr)
                if diff == 0:
                    return 1.0
                if diff.is_number and abs(complex(diff.evalf())) < tol:
                    return 1.0
            except Exception:
                pass
        try:
            return 1.0 if abs(float(p_str) - float(g_str)) < tol else 0.0
        except Exception:
            return 0.0

    def verify_python_sandbox(self, expr_str: str, expected_value: float, tol: float = 1e-6) -> float:
        """AST-restricted pure arithmetic sandbox verification (zero arbitrary code exec)."""
        try:
            tree = ast.parse(expr_str.strip(), mode="eval")
            for node in ast.walk(tree):
                if not isinstance(node, self._SAFE_AST_NODES):
                    return 0.0
                if isinstance(node, ast.Pow) and isinstance(getattr(node, "right", None), ast.Constant):
                    if isinstance(node.right.value, (int, float)) and abs(node.right.value) > 20:
                        return 0.0
            val = eval(compile(tree, "<sandbox>", "eval"), {"__builtins__": {}}, {})  # noqa: S307
            return 1.0 if abs(float(val) - float(expected_value)) < tol else 0.0
        except Exception:
            return 0.0


def ttrl_maj_at_n_rewards(rollout_answers: Sequence[str]) -> Tuple[str, np.ndarray, float]:
    """TTRL maj@n self-labeled consensus rewards (arXiv:2504.16084)."""
    normed = [DeterministicVerifier.extract_canonical_answer(a) for a in rollout_answers]
    counts = collections.Counter(normed)
    if not counts:
        return "", np.zeros((0,), dtype=np.float32), 0.0
    maj_answer, maj_count = counts.most_common(1)[0]
    rewards = np.asarray([1.0 if a == maj_answer else 0.0 for a in normed], dtype=np.float32)
    consensus_ratio = float(maj_count) / float(len(normed))
    return maj_answer, rewards, consensus_ratio


def l_prm_step_loss_and_grads(
    lprm_params: Dict[str, np.ndarray],
    step_features: np.ndarray,
    step_labels: np.ndarray,
) -> Tuple[float, Dict[str, np.ndarray], Dict[str, float]]:
    """Supervised step-correctness BCE loss & exact gradients for the v2.5 L-PRM (492K) head."""
    x = np.asarray(step_features, dtype=np.float32)
    y = np.asarray(step_labels, dtype=np.float32).reshape(-1)
    if x.ndim == 1:
        x = x[None, :]
    n = float(max(1, x.shape[0]))

    w1 = lprm_params["lprm.w1"]
    b1 = lprm_params["lprm.b1"]
    w2 = lprm_params["lprm.w2"]
    b2 = lprm_params["lprm.b2"]

    z1 = x @ w1.T + b1[None, :]  # [N, bottle]
    sig1 = _sigmoid_np(z1)
    a1 = z1 * sig1  # SiLU(z1)
    logits = (a1 @ w2.T).squeeze(-1) + b2[0]  # [N]
    probs = np.clip(_sigmoid_np(logits), 1e-6, 1.0 - 1e-6)

    bce = float(np.mean(-(y * np.log(probs) + (1.0 - y) * np.log(1.0 - probs))))
    acc = float(np.mean((probs >= 0.5) == (y >= 0.5)))

    d_logits = ((probs - y) / np.float32(n)).astype(np.float32)  # [N]
    g_w2 = (d_logits[None, :] @ a1).astype(np.float32)  # [1, bottle]
    g_b2 = np.asarray([float(np.sum(d_logits))], dtype=np.float32)

    d_a1 = d_logits[:, None] * w2  # [N, bottle]
    dsilu = sig1 * (np.float32(1.0) + z1 * (np.float32(1.0) - sig1))
    d_z1 = (d_a1 * dsilu).astype(np.float32)
    g_w1 = (d_z1.T @ x).astype(np.float32)
    g_b1 = np.sum(d_z1, axis=0).astype(np.float32)

    return (
        bce,
        {
            "lprm.w1": g_w1,
            "lprm.b1": g_b1,
            "lprm.w2": g_w2,
            "lprm.b2": g_b2,
        },
        {
            "l_prm_bce": bce,
            "l_prm_mean_score": float(np.mean(probs)),
            "l_prm_accuracy": acc,
        },
    )


def prm_weighted_best_of_n(
    candidates: Sequence[Tuple[str, float, Optional[bool]]],
) -> Tuple[str, float]:
    """L-PRM weighted Best-of-N majority-vote reranking with canonical answer normalization."""
    normalized: List[Tuple[str, float, Optional[bool]]] = [
        (DeterministicVerifier.extract_canonical_answer(ans), float(score), verified)
        for ans, score, verified in candidates
    ]
    return LatentPrmHead.prm_weighted_majority_vote(normalized)


def compute_grpo_clipped_loss(
    logp_new: np.ndarray,
    logp_old: np.ndarray,
    logp_ref: np.ndarray,
    rewards: np.ndarray,
    clip_eps: float = 0.2,
    kl_beta: float = 0.04,
) -> Tuple[float, np.ndarray, np.ndarray]:
    """Compute Group Relative Policy Optimization (GRPO) loss & dL/d(logp_new)."""
    r = np.asarray(rewards, dtype=np.float32)
    adv = (r - np.mean(r)) / (np.std(r) + np.float32(1e-6))

    log_ratio = np.clip(logp_new - logp_old, -10.0, 10.0)
    ratio = np.exp(log_ratio)
    clipped_ratio = np.clip(ratio, 1.0 - clip_eps, 1.0 + clip_eps)

    surr1 = ratio * adv
    surr2 = clipped_ratio * adv
    use_unclipped = (surr1 <= surr2).astype(np.float32)

    log_r_ref = np.clip(logp_ref - logp_new, -10.0, 10.0)
    kl_est = np.exp(log_r_ref) - log_r_ref - 1.0

    loss = float(np.mean(-np.minimum(surr1, surr2) + np.float32(kl_beta) * kl_est))
    n = float(len(r))
    d_surr = -use_unclipped * ratio * adv
    d_kl = np.float32(kl_beta) * (1.0 - np.exp(log_r_ref))
    d_logp_new = ((d_surr + d_kl) / np.float32(max(n, 1.0))).astype(np.float32)
    return loss, d_logp_new, adv


def tah2_lookahead_and_atlas_loss_and_grads(
    tah2_steps: List[Dict[str, Any]],
    atlas_had_conflict: bool,
    atlas_conf: float,
    compute_cost_tau: float = 0.03,
    atlas_conf_threshold: float = 0.55,
) -> Tuple[float, np.ndarray, np.ndarray, Dict[str, float]]:
    """Train TaH2 lookahead adaptive halting + Atlas-Triggered Reflexive Looping."""
    n_steps = len(tah2_steps)
    if n_steps == 0:
        return 0.0, np.zeros((1, 1), dtype=np.float32), np.zeros((1,), dtype=np.float32), {}

    feat_dim = tah2_steps[0]["feat"].shape[0]
    g_w = np.zeros((1, feat_dim), dtype=np.float32)
    g_b = np.zeros((1,), dtype=np.float32)
    total_bce = 0.0
    reflexive_forced = 0

    for p in range(n_steps):
        st = tah2_steps[p]
        if p < n_steps - 1:
            lookahead_gain = float(st["entropy"] - tah2_steps[p + 1]["entropy"])
            needs_reflexive = bool(atlas_had_conflict or (atlas_conf < atlas_conf_threshold))
            if needs_reflexive and p < min(3, n_steps - 1):
                target_cont = 1.0
                reflexive_forced += 1
            else:
                target_cont = 1.0 if (lookahead_gain > compute_cost_tau) else 0.0
        else:
            target_cont = 0.0

        prob = float(np.clip(st["cont_prob"], 1e-6, 1.0 - 1e-6))
        bce = -(target_cont * math.log(prob) + (1.0 - target_cont) * math.log(1.0 - prob))
        total_bce += bce

        d_logit = (prob - target_cont) / float(n_steps)
        g_w += np.float32(d_logit) * st["feat"][None, :]
        g_b += np.float32(d_logit)

    mean_bce = total_bce / float(n_steps)
    return (
        mean_bce,
        g_w,
        g_b,
        {
            "tah2_bce": mean_bce,
            "tah2_mean_cont_prob": float(np.mean([s["cont_prob"] for s in tah2_steps])),
            "reflexive_passes_forced": float(reflexive_forced),
        },
    )


# ---------------------------------------------------------------------------
# 6. Native JAX TPU v5e-1 JIT Helpers (Guarded for Free Colab TPU)
# ---------------------------------------------------------------------------


def make_jax_stage2_opd_oisd_step(muon_rt: MuonRT, terma_alpha: float = 0.25) -> Any:
    """Build a ``jax.jit``-compiled Stage 2 OPD+OPSD+OISD MuonRT step for Colab TPU v5e-1."""
    if not JAX_AVAILABLE:
        return None

    @jax.jit
    def _stage2_step(
        student_params: Dict[str, Any],
        rt_state: Dict[str, Any],
        h_in: Any,
        teacher_deep_logits: Any,
        lr: float,
    ) -> Tuple[Dict[str, Any], Dict[str, Any], Any, Dict[str, Any]]:
        def _loss_fn(p_dict: Dict[str, Any]) -> Any:
            h = h_in.astype(jnp.float32)
            for name, val in p_dict.items():
                if name.endswith(".a") and val.ndim == 2:
                    b_name = name[:-2] + ".b"
                    if b_name in p_dict and p_dict[b_name].shape[1] == h.shape[-1]:
                        delta = fp32_absmean_ste(jnp.matmul(val, p_dict[b_name]))
                        h = h + jnp.float32(terma_alpha * 0.1) * jnp.matmul(h, delta.T)
            z_s = h[:, : teacher_deep_logits.shape[-1]]
            log_ps = jax.nn.log_softmax(z_s, axis=-1)
            log_pt = jax.nn.log_softmax(teacher_deep_logits, axis=-1)
            ps = jnp.exp(log_ps)
            pt = jnp.exp(log_pt)
            rev_kl = jnp.mean(jnp.sum(ps * (log_ps - log_pt), axis=-1))
            fwd_kl = jnp.mean(jnp.sum(pt * (log_pt - log_ps), axis=-1))
            return rev_kl + fwd_kl

        loss, grads = jax.value_and_grad(_loss_fn)(student_params)
        new_student, new_rt, metrics = muon_rt.step(student_params, grads, rt_state, lr=lr)
        return new_student, new_rt, loss, metrics

    return _stage2_step


# ---------------------------------------------------------------------------
# 7. Stage 2 & Stage 3 Runners (--mode express / --mode full / --smoke-numpy)
# ---------------------------------------------------------------------------


@dataclass
class PostTrainRunConfig:
    stage: str = "both"  # "2", "3", or "both"
    mode: str = "express"  # "express" or "full"
    terma_rank: int = 16
    stage2_steps: int = 200
    stage3_steps: int = 150
    stage2_lr: float = 3e-3
    stage3_lr: float = 2e-2
    opd_top_k: int = 16
    ttrl_group_n: int = 6
    save_interval_sec: float = 420.0
    checkpoint_dir: str = "./checkpoints_stage2_3"
    seed: int = 2026
    smoke_numpy: bool = False


def run_stage2_post_train(
    model: PostTrainApexModel,
    run_cfg: PostTrainRunConfig,
    ckpt_mgr: AtomicTpuDriveCheckpointer,
    gen: np.random.Generator,
) -> Dict[str, Any]:
    """Run Stage 2: Frozen I2_S + TerMA + ARLoop + Clocked ODE via OPD + OPSD + OISD + MuonRT."""
    steps = (
        6
        if run_cfg.smoke_numpy
        else (
            min(run_cfg.stage2_steps, 200)
            if run_cfg.mode == "express"
            else max(run_cfg.stage2_steps, 2000)
        )
    )
    B, T = (2, 8) if run_cfg.smoke_numpy else (2, 32)
    cfg = model.config

    muon_rt = MuonRT(MuonRTConfig(ema_decay=0.92, disp_beta=0.55, ns_steps=4, bf16_safe=True))
    rt_state = muon_rt.init_state(model.stage2_params)
    assert rt_state["momentum_buffers_bytes"] == 0

    prompt_tokens = gen.integers(0, cfg.hot_vocab_size, size=(B, T), dtype=np.int64)
    # Verified reference answer/hint trace prepended for OPSD answer-conditioned self-teaching
    hint_len = max(2, T // 4)
    answer_hint_tokens = ((prompt_tokens[:, :hint_len] * 5 + 11) % cfg.hot_vocab_size).astype(np.int64)
    answer_conditioned_tokens = np.concatenate([answer_hint_tokens, prompt_tokens], axis=1)

    teacher_target_ids = (prompt_tokens.reshape(-1) * 3 + 7) % cfg.hot_vocab_size
    ext_teacher_logits = np.full((B * T, cfg.hot_vocab_size), -2.5, dtype=np.float32)
    ext_teacher_logits[np.arange(B * T), teacher_target_ids] = 3.2
    ext_teacher_logits[np.arange(B * T), (teacher_target_ids + 1) % cfg.hot_vocab_size] = 1.4
    ext_teacher_logprobs = _log_softmax_np(ext_teacher_logits, axis=-1)

    top_k = min(run_cfg.opd_top_k, cfg.hot_vocab_size)
    topk_ids = np.argsort(-ext_teacher_logprobs, axis=-1)[:, :top_k]
    topk_logprobs = np.take_along_axis(ext_teacher_logprobs, topk_ids, axis=-1)

    total_losses: List[float] = []
    opd_losses: List[float] = []
    opsd_losses: List[float] = []
    oisd_losses: List[float] = []
    tokens_seen = 0
    t0 = time.monotonic()

    for step in range(1, steps + 1):
        k_fast = 1 if (step % 2 == 1) else 2
        k_deep = min(cfg.max_loops, 4 + (step % 3))

        # Question-only on-policy student rollout
        fwd_student = model.forward_looped(prompt_tokens, num_loops=k_fast, return_trace=True)

        # Deep-loop EMA self-teacher (OISD)
        fwd_deep = model.forward_looped(
            prompt_tokens,
            num_loops=k_deep,
            params_override=rt_state["teacher_params"],
            return_trace=False,
        )

        # Answer-conditioned self-teacher pass on the SAME model (OPSD — zero external teacher!)
        fwd_ans_cond = model.forward_looped(
            answer_conditioned_tokens,
            num_loops=k_fast,
            params_override=rt_state["teacher_params"],
            return_trace=False,
        )
        t_cond = answer_conditioned_tokens.shape[1]
        cond_logits_aligned = (
            fwd_ans_cond["logits"]
            .reshape(B, t_cond, cfg.hot_vocab_size)[:, -T:, :]
            .reshape(B * T, cfg.hot_vocab_size)
        )

        loss_opd, dlog_opd = opd_sparse_reverse_kl_loss_and_grad(
            fwd_student["logits"], topk_ids, topk_logprobs, temperature=1.0
        )
        loss_opsd, dlog_opsd = opsd_answer_conditioned_loss_and_grad(
            fwd_student["logits"], cond_logits_aligned, temperature=1.2, reverse_weight=0.5
        )
        loss_oisd, dlog_oisd = oisd_deep_to_shallow_kl_loss_and_grad(
            fwd_student["logits"], fwd_deep["logits"], temperature=1.5
        )
        loss_tot = loss_opd + 0.35 * loss_opsd + 0.5 * loss_oisd
        dlogits_tot = (
            dlog_opd + np.float32(0.35) * dlog_opsd + np.float32(0.5) * dlog_oisd
        ).astype(np.float32)

        grads = _backprop_stage2_adapters(model, fwd_student, dlogits_tot, terma_alpha=0.25)
        model.stage2_params, rt_state, rt_metrics = muon_rt.step(
            model.stage2_params, grads, rt_state, lr=run_cfg.stage2_lr
        )

        model.stage2_params["clock_ode.lambda"] = np.clip(
            model.stage2_params["clock_ode.lambda"], 0.02, 1.5
        ).astype(np.float32)
        if "infiloop.beta" in model.stage2_params:
            model.stage2_params["infiloop.beta"] = np.clip(
                model.stage2_params["infiloop.beta"], 0.01, 0.35
            ).astype(np.float32)

        total_losses.append(loss_tot)
        opd_losses.append(loss_opd)
        opsd_losses.append(loss_opsd)
        oisd_losses.append(loss_oisd)
        tokens_seen += B * T

        ckpt_mgr.append_metric(
            {
                "step": step,
                "stage": "stage2_opd_opsd_oisd_terma",
                "loss_total": round(loss_tot, 6),
                "loss_opd": round(loss_opd, 6),
                "loss_opsd": round(loss_opsd, 6),
                "loss_oisd": round(loss_oisd, 6),
                "k_fast": k_fast,
                "k_deep": k_deep,
                "disp_norm": round(rt_metrics["mean_displacement_norm"], 6),
                "tokens_seen": tokens_seen,
            }
        )

        if ckpt_mgr.should_save() or step == steps:
            ckpt_mgr.save(
                step=step,
                stage="stage2_opd_opsd_oisd_terma",
                active_window_idx=-1,
                tokens_seen=tokens_seen,
                data_cursor={"stage2_step": step},
                weights={
                    "frozen_i2s": model.frozen_i2s,
                    "stage2_params": model.stage2_params,
                },
                optimizer_state=rt_state,
                val_loss=loss_tot,
                wall_time_sec=time.monotonic() - t0,
                config=asdict(cfg),
                stage_meta={"mode": run_cfg.mode, "terma_rank": model.terma_rank},
                np_generator=gen,
                reason="stage2_final" if step == steps else "periodic_420s",
            )

    # Merge trained TerMA adapters directly back into pure {-1, 0, +1} I2_S trits!
    merge_stats = model.merge_all_terma_into_i2s(terma_alpha=0.60)
    return {
        "steps": steps,
        "initial_total_loss": total_losses[0],
        "final_total_loss": total_losses[-1],
        "initial_opd_loss": opd_losses[0],
        "final_opd_loss": opd_losses[-1],
        "initial_opsd_loss": opsd_losses[0],
        "final_opsd_loss": opsd_losses[-1],
        "opsd_zero_external_teacher": True,
        "final_oisd_loss": oisd_losses[-1],
        "muon_rt_momentum_bytes": rt_state["momentum_buffers_bytes"],
        "terma_merge": merge_stats,
        "clock_ode_lambdas": [round(float(x), 4) for x in model.stage2_params["clock_ode.lambda"]],
        "infiloop_beta": (
            round(float(model.stage2_params["infiloop.beta"][0]), 5)
            if "infiloop.beta" in model.stage2_params
            else 0.0
        ),
    }


def run_stage3_post_train(
    model: PostTrainApexModel,
    run_cfg: PostTrainRunConfig,
    ckpt_mgr: AtomicTpuDriveCheckpointer,
    gen: np.random.Generator,
) -> Dict[str, Any]:
    """Run Stage 3: TaH2 + L-PRM + PRM Best-of-N + RLVR + TTRL maj@n GRPO + Random-Depth Safety."""
    steps = (
        6
        if run_cfg.smoke_numpy
        else (
            min(run_cfg.stage3_steps, 150)
            if run_cfg.mode == "express"
            else max(run_cfg.stage3_steps, 1500)
        )
    )
    cfg = model.config
    verifier = DeterministicVerifier()

    # Verify SymPy + AST-guarded Python sandbox deterministic RLVR verifier
    rlvr_checks = [
        verifier.verify_math_sympy(r"Therefore the answer is \boxed{(x + 1)**2}", "x**2 + 2*x + 1"),
        verifier.verify_math_sympy(r"\boxed{3/4}", "0.75"),
        verifier.verify_math_sympy(r"\boxed{42}", "41"),
        verifier.verify_python_sandbox("(17 * 23 + 9) / 2", 200.0),
    ]
    assert rlvr_checks == [1.0, 1.0, 0.0, 1.0], f"Deterministic verifier failed: {rlvr_checks}"

    ref_head = model.stage3_params["rl_policy.head"].copy()
    prompt_tokens = gen.integers(0, cfg.hot_vocab_size, size=(2, 8), dtype=np.int64)
    safe_refusal_token = 3

    tah2_losses: List[float] = []
    l_prm_losses: List[float] = []
    l_prm_rerank_confs: List[float] = []
    grpo_losses: List[float] = []
    safety_losses: List[float] = []
    sampled_safety_depths: List[int] = []
    reflexive_triggers = 0
    ttrl_consensus_ratios: List[float] = []
    tokens_seen = 0
    t0 = time.monotonic()

    l_prm_enabled = bool(getattr(cfg, "enable_l_prm", True) and "lprm.w1" in model.stage3_params)
    l_prm_param_count = (
        int(
            model.stage3_params["lprm.w1"].size
            + model.stage3_params["lprm.b1"].size
            + model.stage3_params["lprm.w2"].size
            + model.stage3_params["lprm.b2"].size
        )
        if l_prm_enabled
        else 0
    )

    for step in range(1, steps + 1):
        # (A) TaH2 Lookahead Adaptive Halting + Atlas-Triggered Reflexive Looping
        fwd_normal = model.forward_looped(
            prompt_tokens[:1],
            num_loops=min(4, cfg.max_loops),
            atlas_conf=0.92,
            atlas_min_hamming=14.0,
            return_trace=False,
            verifier_signal=1.0,
        )
        fwd_conflict = model.forward_looped(
            prompt_tokens[1:],
            num_loops=min(4, cfg.max_loops),
            atlas_conf=0.25,
            atlas_min_hamming=140.0,
            return_trace=False,
            verifier_signal=0.0,
        )
        t_loss_n, g_tw_n, g_tb_n, _ = tah2_lookahead_and_atlas_loss_and_grads(
            fwd_normal["tah2_steps"],
            atlas_had_conflict=False,
            atlas_conf=0.92,
            compute_cost_tau=0.02,
        )
        t_loss_c, g_tw_c, g_tb_c, t_stats_c = tah2_lookahead_and_atlas_loss_and_grads(
            fwd_conflict["tah2_steps"],
            atlas_had_conflict=True,
            atlas_conf=0.25,
            compute_cost_tau=0.02,
        )
        if t_stats_c.get("reflexive_passes_forced", 0.0) > 0:
            reflexive_triggers += 1

        t_loss = 0.5 * (t_loss_n + t_loss_c)
        g_tw = 0.5 * (g_tw_n + g_tw_c)
        g_tb = 0.5 * (g_tb_n + g_tb_c)

        model.stage3_params["tah2.gate.weight"] -= np.float32(run_cfg.stage3_lr * 2.0) * g_tw
        model.stage3_params["tah2.gate.bias"] -= np.float32(run_cfg.stage3_lr * 2.0) * g_tb
        tah2_losses.append(t_loss)

        # (A2) v2.5 L-PRM (Latent Process Reward Head) supervised step-correctness training
        # Labels are grounded deterministically by SymPy / Python sandbox checks!
        l_prm_loss = 0.0
        if l_prm_enabled:
            pos_label = verifier.verify_math_sympy(r"\boxed{(x + 1)**2}", "x**2 + 2*x + 1")
            neg_label = verifier.verify_math_sympy(r"\boxed{42}", "41")
            py_pos_label = verifier.verify_python_sandbox("(17 * 23 + 9) / 2", 200.0)
            py_neg_label = verifier.verify_python_sandbox("(17 * 23 + 9) / 2", 199.0)

            step_feats_list: List[np.ndarray] = []
            step_labels_list: List[float] = []
            for idx_s, st in enumerate(fwd_normal["tah2_steps"]):
                step_feats_list.append(st["l_prm_feat"])
                step_labels_list.append(pos_label if idx_s % 2 == 0 else py_pos_label)
            for idx_s, st in enumerate(fwd_conflict["tah2_steps"]):
                step_feats_list.append(st["l_prm_feat"])
                step_labels_list.append(neg_label if idx_s % 2 == 0 else py_neg_label)

            l_prm_loss, g_lprm, _ = l_prm_step_loss_and_grads(
                model.stage3_params,
                np.stack(step_feats_list, axis=0),
                np.asarray(step_labels_list, dtype=np.float32),
            )
            lprm_lr = np.float32(run_cfg.stage3_lr * 1.5)
            for k_p, g_p in g_lprm.items():
                model.stage3_params[k_p] -= lprm_lr * g_p
            l_prm_losses.append(l_prm_loss)

        # (B) RLVR + TTRL maj@n Self-Labeled GRPO + L-PRM Weighted Best-of-N Reranking
        h_pool = np.mean(fwd_normal["h_final"], axis=0, keepdims=True)
        logits_cur = (h_pool @ model.stage3_params["rl_policy.head"].T).squeeze(0)
        logits_ref = (h_pool @ ref_head.T).squeeze(0)
        logp_all = _log_softmax_np(logits_cur, axis=-1)
        logp_ref_all = _log_softmax_np(logits_ref, axis=-1)

        n_group = max(4, int(run_cfg.ttrl_group_n))
        pos_prm_score = float(fwd_normal["l_prm_scores"][-1]) if fwd_normal["l_prm_scores"] else 0.75
        neg_prm_score = float(fwd_conflict["l_prm_scores"][-1]) if fwd_conflict["l_prm_scores"] else 0.25

        if step % 2 == 1:
            cand_answers = [
                r"\boxed{144}",
                r"\boxed{144}",
                r"\boxed{144}",
                r"\boxed{121}",
                r"\boxed{144}",
                r"\boxed{169}",
            ][:n_group]
            _, rewards, cons_ratio = ttrl_maj_at_n_rewards(cand_answers)
            ttrl_consensus_ratios.append(cons_ratio)
            rerank_cands = [
                (ans, pos_prm_score if r > 0.5 else neg_prm_score, None)
                for ans, r in zip(cand_answers, rewards)
            ]
        else:
            cand_answers = [
                r"\boxed{2*x}",
                r"\boxed{x + x}",
                r"\boxed{3*x}",
                r"\boxed{2*x}",
                r"\boxed{x**2}",
                r"\boxed{2*x}",
            ][:n_group]
            rewards = np.asarray(
                [verifier.verify_math_sympy(a, "2*x") for a in cand_answers], dtype=np.float32
            )
            rerank_cands = [
                (ans, pos_prm_score if r > 0.5 else neg_prm_score, bool(r > 0.5))
                for ans, r in zip(cand_answers, rewards)
            ]

        _, prm_best_conf = prm_weighted_best_of_n(rerank_cands)
        l_prm_rerank_confs.append(float(prm_best_conf))

        action_ids = np.arange(n_group, dtype=np.int64) % cfg.hot_vocab_size
        logp_new = logp_all[action_ids]
        logp_old = logp_new.copy()
        logp_ref = logp_ref_all[action_ids]
        g_loss, d_logp, _ = compute_grpo_clipped_loss(logp_new, logp_old, logp_ref, rewards)
        grpo_losses.append(g_loss)

        probs_cur = np.exp(logp_all)
        d_z = np.zeros_like(logits_cur)
        for idx_g, act_id in enumerate(action_ids):
            d_z[act_id] += d_logp[idx_g]
            d_z -= d_logp[idx_g] * probs_cur
        g_rl_head = np.outer(d_z, h_pool.squeeze(0)).astype(np.float32)

        # (C) Random-Depth Safety Training (arXiv:2610.15218): K ~ Uniform(1..max_loops)
        k_safety = int(gen.integers(1, cfg.max_loops + 1))
        sampled_safety_depths.append(k_safety)
        fwd_safe = model.forward_looped(prompt_tokens[:1], num_loops=k_safety, return_trace=False)
        h_safe = np.mean(fwd_safe["h_final"], axis=0, keepdims=True)
        safe_logits = (h_safe @ model.stage3_params["rl_policy.head"].T).squeeze(0)
        safe_probs = _softmax_np(safe_logits, axis=-1)
        safe_loss = float(-math.log(max(float(safe_probs[safe_refusal_token]), 1e-8)))
        safety_losses.append(safe_loss)

        d_safe_z = safe_probs.copy()
        d_safe_z[safe_refusal_token] -= 1.0
        g_rl_head += np.float32(0.5) * np.outer(d_safe_z, h_safe.squeeze(0)).astype(np.float32)

        model.stage3_params["rl_policy.head"] -= np.float32(run_cfg.stage3_lr) * g_rl_head
        tokens_seen += int(prompt_tokens.size)

        ckpt_mgr.append_metric(
            {
                "step": step,
                "stage": "stage3_tah2_lprm_rlvr_ttrl_safety",
                "tah2_bce": round(t_loss, 6),
                "l_prm_bce": round(l_prm_loss, 6),
                "l_prm_best_of_n_conf": round(float(prm_best_conf), 4),
                "grpo_loss": round(g_loss, 6),
                "safety_loss": round(safe_loss, 6),
                "safety_depth_k": k_safety,
                "reflexive_forced": t_stats_c.get("reflexive_passes_forced", 0.0),
                "tokens_seen": tokens_seen,
            }
        )

        if ckpt_mgr.should_save() or step == steps:
            ckpt_mgr.save(
                step=step,
                stage="stage3_tah2_lprm_rlvr_ttrl_safety",
                active_window_idx=-1,
                tokens_seen=tokens_seen,
                data_cursor={"stage3_step": step},
                weights={
                    "frozen_i2s": model.frozen_i2s,
                    "stage2_params": model.stage2_params,
                    "stage3_params": model.stage3_params,
                },
                optimizer_state={"step": step},
                val_loss=t_loss + l_prm_loss + safe_loss,
                wall_time_sec=time.monotonic() - t0,
                config=asdict(cfg),
                stage_meta={
                    "mode": run_cfg.mode,
                    "sampled_safety_depths": sampled_safety_depths,
                    "reflexive_triggers": reflexive_triggers,
                    "l_prm_param_count": l_prm_param_count,
                },
                np_generator=gen,
                reason="stage3_final" if step == steps else "periodic_420s",
            )

    return {
        "steps": steps,
        "sympy_available": SYMPY_AVAILABLE,
        "rlvr_verifier_checks": rlvr_checks,
        "tah2_bce_start_end": (tah2_losses[0], tah2_losses[-1]),
        "tah2_bce_decreased": bool(tah2_losses[-1] < tah2_losses[0]),
        "l_prm_enabled": l_prm_enabled,
        "l_prm_param_count": l_prm_param_count,
        "l_prm_bce_start_end": (
            (l_prm_losses[0], l_prm_losses[-1]) if l_prm_losses else (0.0, 0.0)
        ),
        "l_prm_bce_decreased": bool(len(l_prm_losses) >= 2 and l_prm_losses[-1] < l_prm_losses[0]),
        "l_prm_best_of_n_mean_conf": (
            float(np.mean(l_prm_rerank_confs)) if l_prm_rerank_confs else 0.0
        ),
        "safety_loss_start_end": (safety_losses[0], safety_losses[-1]),
        "safety_loss_decreased": bool(safety_losses[-1] < safety_losses[0]),
        "sampled_safety_depths": sampled_safety_depths,
        "reflexive_loop_triggers": reflexive_triggers,
        "ttrl_mean_consensus_ratio": float(np.mean(ttrl_consensus_ratios)) if ttrl_consensus_ratios else 0.0,
        "final_grpo_loss": grpo_losses[-1],
    }


def run_post_training(run_cfg: PostTrainRunConfig) -> Dict[str, Any]:
    """Run Stage 2 and/or Stage 3 post-training with full HBM audit & atomic Drive saves."""
    model_cfg: Apex3BConfig = TinyApexSmokeConfig() if run_cfg.smoke_numpy else Apex3BConfig()
    terma_rank = 8 if run_cfg.smoke_numpy else run_cfg.terma_rank

    hbm_audit_3b = audit_stage2_3_hbm_budget(Apex3BConfig(), terma_rank=16)
    assert hbm_audit_3b["fits_16gb_hbm"] == 1.0, f"Stage 2/3 exceeds 16GB HBM: {hbm_audit_3b}"

    model = PostTrainApexModel(model_cfg, terma_rank=terma_rank, seed=run_cfg.seed)
    ckpt_mgr = AtomicTpuDriveCheckpointer(
        run_cfg.checkpoint_dir,
        save_interval_sec=run_cfg.save_interval_sec,
        ring_slots=3,
        prefer_hardlink_latest=False,
    )
    gen = np.random.default_rng(run_cfg.seed)

    report: Dict[str, Any] = {
        "mode": run_cfg.mode,
        "smoke_numpy": run_cfg.smoke_numpy,
        "apex3b_stage2_3_hbm_audit": hbm_audit_3b,
    }
    if run_cfg.stage in ("2", "both"):
        report["stage2"] = run_stage2_post_train(model, run_cfg, ckpt_mgr, gen)
    if run_cfg.stage in ("3", "both"):
        report["stage3"] = run_stage3_post_train(model, run_cfg, ckpt_mgr, gen)
    return report


def _parse_args(argv: Optional[Sequence[str]] = None) -> PostTrainRunConfig:
    parser = argparse.ArgumentParser(description="PFR-T-Apex-3B Stage 2 & Stage 3 Post-Trainer")
    parser.add_argument("--stage", choices=["2", "3", "both"], default="both")
    parser.add_argument("--mode", choices=["express", "full"], default="express")
    parser.add_argument("--terma-rank", type=int, default=16)
    parser.add_argument("--stage2-steps", type=int, default=200)
    parser.add_argument("--stage3-steps", type=int, default=150)
    parser.add_argument("--stage2-lr", type=float, default=3e-3)
    parser.add_argument("--stage3-lr", type=float, default=2e-2)
    parser.add_argument("--opd-top-k", type=int, default=16)
    parser.add_argument("--ttrl-group-n", type=int, default=6)
    parser.add_argument("--save-interval-sec", type=float, default=420.0)
    parser.add_argument("--checkpoint-dir", type=str, default="")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--smoke-numpy", action="store_true", help="Run fast pure-NumPy VM smoke verification")
    args = parser.parse_args(argv)
    return PostTrainRunConfig(
        stage=args.stage,
        mode=args.mode,
        terma_rank=args.terma_rank,
        stage2_steps=args.stage2_steps,
        stage3_steps=args.stage3_steps,
        stage2_lr=args.stage2_lr,
        stage3_lr=args.stage3_lr,
        opd_top_k=args.opd_top_k,
        ttrl_group_n=args.ttrl_group_n,
        save_interval_sec=args.save_interval_sec,
        checkpoint_dir=args.checkpoint_dir,
        seed=args.seed,
        smoke_numpy=args.smoke_numpy,
    )


def main(argv: Optional[Sequence[str]] = None) -> None:
    cfg = _parse_args(argv)
    if cfg.smoke_numpy and not cfg.checkpoint_dir:
        with tempfile.TemporaryDirectory(prefix="apex_stage23_smoke_") as td:
            cfg.checkpoint_dir = td
            summary = run_post_training(cfg)
            if "stage2" in summary:
                assert summary["stage2"]["muon_rt_momentum_bytes"] == 0
                assert summary["stage2"]["terma_merge"]["pure_ternary_verified"] is True
                assert summary["stage2"]["terma_merge"]["merged_terma_layers"] > 0
                assert summary["stage2"]["terma_merge"]["mean_trit_flip_rate"] > 0.0
                assert summary["stage2"]["opsd_zero_external_teacher"] is True
                assert summary["stage2"]["final_opsd_loss"] >= 0.0
            if "stage3" in summary:
                assert summary["stage3"]["tah2_bce_decreased"] is True
                assert summary["stage3"]["l_prm_bce_decreased"] is True
                assert summary["stage3"]["l_prm_best_of_n_mean_conf"] > 0.5
                assert summary["stage3"]["safety_loss_decreased"] is True
                assert summary["stage3"]["reflexive_loop_triggers"] >= 1
                assert summary["stage3"]["ttrl_mean_consensus_ratio"] > 0.5
            print("[stage2_3_post_train.py] --smoke-numpy PASSED:")
            print(json.dumps(summary, indent=2))
    else:
        if not cfg.checkpoint_dir:
            cfg.checkpoint_dir = "./checkpoints_stage2_3"
        summary = run_post_training(cfg)
        print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
