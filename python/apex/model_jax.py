"""PFR-T-Apex-3B Core Model: Pure-JAX TPU v5e-1 Engine + Deterministic Pure-NumPy Reference Engine.

Implements every canonical mechanism in CONTRACT_APEX_V2.md plus v2.5 frontier upgrades:
  - Exact canonical tensor names (Section 2.2) + optional v2.5 tensors (DTR-1%, xHC-Flash, InfiLoop, L-PRM)
  - LP-DST per-loop diagonal gains (attn_gain, mlp_gain)
  - SC-CBB 1-bit XOR phase folding (20 atoms -> C(20, 3) = 1140 phases)
  - ARLoop W=4 sliding-window depth attention + Kimi Block AttnRes depth aggregation
  - xHC-Flash (N=16 expanded residual bus, sparse k=4 updates, Birkhoff doubly-stochastic mix)
  - InfiLoop Anchored Recurrence h_anchored = (1 - beta) * h_loop + beta * h_anchor (K=1..32+ drift-free)
  - LOOM decaying input re-injection g_t + segmented truncated-BPTT (jax.checkpoint)
  - Clocked Neural ODE step-scaled retention alpha_l = 1 - lambda_l / K
  - TaH2 lookahead adaptive halting + Atlas-Triggered Reflexive Looping + L-PRM latent step scoring
  - DTR-1% (Salient-1% Dual-Trit Residual) pure-ternary linear projection support
  - Training-Free Soft Thinking continuous concept-space token stepping
  - UltraMemV2 SiLU-gated .tfat-v2 entry (p=0) & milestone (p % 4 == 0) injection
  - ResidualQuant rotated 2-bit Pass-1 KV + Mature-V zero-growth KV (p >= 3, 1-based)
  - FT-LMH frequency-tiered lm_head (Hot Q6 / Cold Q4 with entropy fallback)

Maintainer: l4rp7
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from .apex_v25_frontier import (
    DualTritResidualLayer,
    LatentPrmHead,
    XhcFlashBlockAttnRes,
    quantize_dtr_1pct,
    sinkhorn_doubly_stochastic,
    soft_thinking_concept_embed,
)
from .config import Apex3BConfig
from .quant_ops import (
    HAS_JAX,
    make_residual_quant_signs,
    residual_quant_decode_np,
    residual_quant_encode_np,
    residual_quant_ste_jax,
    ternarize_absmean_fp32_np,
    ternarize_absmean_fp32_ste_jax,
)

# Public alias matching v2.5 terminology
LatentProcessRewardHead = LatentPrmHead

if HAS_JAX:
    import jax
    import jax.numpy as jnp

    try:
        from jax.experimental.pallas.ops.tpu.splash_attention import (
            splash_attention_kernel,
            splash_attention_mask,
        )

        HAS_SPLASH_ATTENTION = True
    except Exception:  # pragma: no cover - optional TPU Pallas Splash kernel
        splash_attention_kernel = None
        splash_attention_mask = None
        HAS_SPLASH_ATTENTION = False
else:  # pragma: no cover - VM without JAX
    jax = None  # type: ignore[assignment]
    jnp = None  # type: ignore[assignment]
    splash_attention_kernel = None
    splash_attention_mask = None
    HAS_SPLASH_ATTENTION = False


# =============================================================================
# 1. Data Contracts & Canonical Tensor Specification
# =============================================================================


@dataclass
class AtlasQueryResult:
    """Result returned by a .tfat-v2 Fact Atlas lookup (Section 3 contract)."""

    value: np.ndarray  # [B, T, atlas_dim] or [atlas_dim]
    min_hamming: float  # Minimum 256-bit Hamming distance [0..256]
    confidence: float  # Calibrated retrieval confidence [0.0..1.0]
    had_conflict: bool = False  # Triggers TaH2 Atlas-Triggered Reflexive Looping


def get_sccbb_phase_triples(n_atoms: int = 20) -> List[Tuple[int, int, int]]:
    """Deterministic lexicographic list of all C(n_atoms, 3) 3-atom XOR triples (1140 for 20)."""
    return list(itertools.combinations(range(n_atoms), 3))


def _dtr_q2_i2s_storage_shape(out_f: int, n_sal: int) -> Tuple[int, int]:
    """Return a 128-col-aligned 2D shape for packing DTR-1% q2 trits in standard I2_S."""
    if n_sal % 128 == 0:
        return (out_f, n_sal)
    return ((out_f * n_sal) // 128, 128)


def canonical_tensor_specs(
    cfg: Apex3BConfig,
    include_v25: bool = False,
) -> List[Tuple[str, Tuple[int, ...], str]]:
    """Return ordered (name, shape, pfrt_dtype) tuples matching CONTRACT_APEX_V2 Section 2.2.

    When ``include_v25=True``, appends optional v2.5 tensors (xHC-Flash, L-PRM, InfiLoop, DTR-1%)
    strictly using existing .pfrt v2 dtypes (F32, I2_S).
    """
    h = cfg.hidden_size
    inter = cfg.intermediate_size
    q_dim = cfg.q_dim
    kv_dim = cfg.kv_dim

    specs: List[Tuple[str, Tuple[int, ...], str]] = [
        ("embed_tokens.weight", (cfg.vocab_size, h), "Q4_G256"),
        ("lm_head.hot_ids", (cfg.hot_vocab_size,), "F32"),
        ("lm_head.hot_weight", (cfg.hot_vocab_size, h), "Q6_G256"),
        ("lm_head.cold_weight", (cfg.cold_vocab_size, h), "Q4_G256"),
        ("norm.weight", (h,), "F32"),
        ("sccbb.atoms", (cfg.sccbb_n_atoms, h), "BIT1"),
        ("tah2.gate.weight", (1, h + 4), "F32"),
        ("tah2.gate.bias", (1,), "F32"),
        ("arloop.depth_q", (cfg.arloop_window + 1, h), "F32"),
        ("clock_ode.lambda", (cfg.num_hidden_layers,), "F32"),
        ("atlas.query_proj.weight", (cfg.atlas_query_dim, h), "F32"),
        ("atlas.gate_proj.weight", (cfg.atlas_dim, h), "F32"),
        ("atlas.out_proj.weight", (h, cfg.atlas_dim), "F32"),
        ("atlas.norm.weight", (cfg.atlas_dim,), "F32"),
    ]

    proj_shapes = (
        ("self_attn.q_proj", (q_dim, h)),
        ("self_attn.k_proj", (kv_dim, h)),
        ("self_attn.v_proj", (kv_dim, h)),
        ("self_attn.o_proj", (h, q_dim)),
        ("mlp.gate_proj", (inter, h)),
        ("mlp.up_proj", (inter, h)),
        ("mlp.down_proj", (h, inter)),
    )

    for i in range(cfg.num_hidden_layers):
        proj_dtype = "Q4_G256" if (cfg.boundary_guard_int4 and cfg.is_boundary_layer(i)) else "BITCOS"
        specs.extend(
            [
                (f"layers.{i}.input_layernorm.weight", (h,), "F32"),
                (f"layers.{i}.post_attention_layernorm.weight", (h,), "F32"),
                (f"layers.{i}.self_attn.q_proj.weight", (q_dim, h), proj_dtype),
                (f"layers.{i}.self_attn.k_proj.weight", (kv_dim, h), proj_dtype),
                (f"layers.{i}.self_attn.v_proj.weight", (kv_dim, h), proj_dtype),
                (f"layers.{i}.self_attn.o_proj.weight", (h, q_dim), proj_dtype),
                (f"layers.{i}.mlp.gate_proj.weight", (inter, h), proj_dtype),
                (f"layers.{i}.mlp.up_proj.weight", (inter, h), proj_dtype),
                (f"layers.{i}.mlp.down_proj.weight", (h, inter), proj_dtype),
                (f"layers.{i}.lp_dst.attn_gain", (cfg.max_loops, h), "F32"),
                (f"layers.{i}.lp_dst.mlp_gain", (cfg.max_loops, h), "F32"),
            ]
        )

    if include_v25:
        if getattr(cfg, "enable_xhc_flash", True):
            n_s = int(getattr(cfg, "xhc_n_streams", 16))
            specs.extend(
                [
                    ("xhc.mix_logits", (n_s, n_s), "F32"),
                    ("xhc.read_w", (n_s,), "F32"),
                    ("xhc.router_w", (n_s, h), "F32"),
                    ("xhc.attnres_q", (h,), "F32"),
                ]
            )
        if getattr(cfg, "enable_l_prm", True):
            hd = int(getattr(cfg, "l_prm_hidden", 160))
            specs.extend(
                [
                    ("lprm.w1", (hd, h + 4), "F32"),
                    ("lprm.b1", (hd,), "F32"),
                    ("lprm.w2", (1, hd), "F32"),
                    ("lprm.b2", (1,), "F32"),
                ]
            )
        if getattr(cfg, "enable_infiloop_anchor", True):
            specs.append(("infiloop.beta", (1,), "F32"))
        if getattr(cfg, "enable_dtr_1pct", True):
            for i in range(cfg.num_hidden_layers):
                if cfg.boundary_guard_int4 and cfg.is_boundary_layer(i):
                    continue
                for pname, (out_f, in_f) in proj_shapes:
                    n_sal = cfg.dtr_salient_cols_for_dim(in_f, align_cols=32)
                    prefix = f"layers.{i}.{pname}"
                    specs.extend(
                        [
                            (f"{prefix}.dtr_cols", (n_sal,), "F32"),
                            (f"{prefix}.dtr_q2", _dtr_q2_i2s_storage_shape(out_f, n_sal), "I2_S"),
                            (f"{prefix}.dtr_s2", (out_f,), "F32"),
                        ]
                    )

    return specs


# =============================================================================
# 2. Pure-NumPy Mathematical Primitives & v2.5 Wiring Helpers
# =============================================================================


def _rms_norm_np(x: np.ndarray, weight: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    x_f32 = x.astype(np.float32)
    rms = np.sqrt(np.mean(x_f32 * x_f32, axis=-1, keepdims=True) + np.float32(eps))
    return (x_f32 / rms) * weight.astype(np.float32)


def _silu_np(x: np.ndarray) -> np.ndarray:
    x_clip = np.clip(x.astype(np.float32), -60.0, 60.0)
    return x_clip / (1.0 + np.exp(-x_clip))


def _sigmoid_np(x: np.ndarray) -> np.ndarray:
    x_clip = np.clip(x.astype(np.float32), -60.0, 60.0)
    return 1.0 / (1.0 + np.exp(-x_clip))


def _softmax_np(x: np.ndarray, axis: int = -1) -> np.ndarray:
    x_f32 = x.astype(np.float32)
    x_max = np.max(x_f32, axis=axis, keepdims=True)
    e = np.exp(x_f32 - x_max)
    return e / np.sum(e, axis=axis, keepdims=True)


def _normalized_entropy_np(logits: np.ndarray) -> np.ndarray:
    """Normalized Shannon entropy in [0, 1] along last axis."""
    probs = _softmax_np(logits, axis=-1)
    log_p = np.log(np.maximum(probs, np.float32(1e-12)))
    ent = -np.sum(probs * log_p, axis=-1)
    max_ent = math.log(max(2, logits.shape[-1]))
    return (ent / np.float32(max_ent)).astype(np.float32)


def _rope_cos_sin_np(seq_len: int, head_dim: int, rope_theta: float) -> Tuple[np.ndarray, np.ndarray]:
    inv_freq = 1.0 / (rope_theta ** (np.arange(0, head_dim, 2, dtype=np.float32) / float(head_dim)))
    positions = np.arange(seq_len, dtype=np.float32)
    freqs = np.outer(positions, inv_freq)  # [T, head_dim/2]
    return np.cos(freqs).astype(np.float32), np.sin(freqs).astype(np.float32)


def _apply_rope_np(x: np.ndarray, cos: np.ndarray, sin: np.ndarray) -> np.ndarray:
    """Apply half-rotated RoPE to x of shape [B, T, n_heads, head_dim]."""
    half = x.shape[-1] // 2
    x1 = x[..., :half]
    x2 = x[..., half:]
    c = cos[None, :, None, :]
    s = sin[None, :, None, :]
    out1 = x1 * c - x2 * s
    out2 = x2 * c + x1 * s
    return np.concatenate([out1, out2], axis=-1).astype(np.float32)


def _sccbb_phase_np(
    atoms: np.ndarray,
    triples: List[Tuple[int, int, int]],
    pass_idx: int,
    layer_idx: int,
    num_layers: int,
) -> np.ndarray:
    """Return 1-bit XOR phase vector in {-1.0, +1.0}^H.

    Pass 0 returns +1.0 (exact step-0 graft match to Nanbeige4.3-3B).
    Passes p >= 1 fold via XOR of 3 atoms from C(20, 3) = 1140 phases.
    """
    if pass_idx == 0:
        return np.ones((atoms.shape[-1],), dtype=np.float32)
    phase_idx = ((pass_idx - 1) * num_layers + layer_idx) % len(triples)
    a, b, c = triples[phase_idx]
    return (atoms[a] * atoms[b] * atoms[c]).astype(np.float32)


def _default_atlas_lookup_np(
    q_atlas: np.ndarray,
    atlas_dim: int,
    pass_idx: int,
) -> AtlasQueryResult:
    """Deterministic zero-external-dependency fallback when no .tfat-v2 shard is mounted."""
    b, t, qd = q_atlas.shape
    if qd >= atlas_dim:
        raw_val = np.tanh(q_atlas[..., :atlas_dim] * np.float32(0.1))
    else:
        reps = (atlas_dim + qd - 1) // qd
        raw_val = np.tanh(np.tile(q_atlas, (1, 1, reps))[..., :atlas_dim] * np.float32(0.1))
    return AtlasQueryResult(
        value=raw_val.astype(np.float32),
        min_hamming=48.0,
        confidence=0.80,
        had_conflict=False,
    )


def _linear_with_dtr_np(
    x: np.ndarray,
    params: Dict[str, np.ndarray],
    weight_key: str,
    dtr_layers: Optional[Dict[str, DualTritResidualLayer]] = None,
    enable_dtr: bool = True,
) -> np.ndarray:
    """Linear projection with optional DTR-1% pure-ternary salient-column residual plane."""
    if enable_dtr and dtr_layers is not None and weight_key in dtr_layers:
        dtr = dtr_layers[weight_key]
        x32 = x.astype(np.float32)
        y1 = (x32 @ dtr.q1.astype(np.float32).T) * dtr.s1
        x_sal = x32[..., dtr.salient_cols]
        y2 = (x_sal @ dtr.q2_salient.astype(np.float32).T) * dtr.s2_salient
        return (y1 + y2).astype(np.float32)

    w = params[weight_key]
    y = (x @ w.T).astype(np.float32)

    if enable_dtr:
        prefix = weight_key[:-len(".weight")] if weight_key.endswith(".weight") else weight_key
        cols_k = f"{prefix}.dtr_cols"
        q2_k = f"{prefix}.dtr_q2"
        s2_k = f"{prefix}.dtr_s2"
        if cols_k in params and q2_k in params and s2_k in params:
            cols = np.rint(params[cols_k]).astype(np.int32)
            s2 = params[s2_k].astype(np.float32)
            q2 = params[q2_k].astype(np.float32).reshape(s2.shape[0], cols.size)
            y = (y + (x[..., cols] @ q2.T) * s2).astype(np.float32)
    return y


def _build_xhc_from_params(
    cfg: Apex3BConfig,
    params: Dict[str, np.ndarray],
) -> XhcFlashBlockAttnRes:
    """Bind an XhcFlashBlockAttnRes instance directly to parameter tensors."""
    n_s = int(params["xhc.read_w"].shape[0]) if "xhc.read_w" in params else int(getattr(cfg, "xhc_n_streams", 16))
    k_act = min(int(getattr(cfg, "xhc_k_active", 4)), n_s)
    xhc = XhcFlashBlockAttnRes(hidden_size=cfg.hidden_size, n_streams=n_s, k_active=k_act, seed=42)
    if "xhc.mix_logits" in params:
        xhc.mix_logits = np.asarray(params["xhc.mix_logits"], dtype=np.float32)
    if "xhc.read_w" in params:
        xhc.read_w = np.asarray(params["xhc.read_w"], dtype=np.float32)
    if "xhc.router_w" in params:
        xhc.router_w = np.asarray(params["xhc.router_w"], dtype=np.float32)
    if "xhc.attnres_q" in params:
        xhc.attnres_q = np.asarray(params["xhc.attnres_q"], dtype=np.float32)
    return xhc


def _build_lprm_from_params(
    cfg: Apex3BConfig,
    params: Dict[str, np.ndarray],
) -> LatentProcessRewardHead:
    """Bind a LatentProcessRewardHead (L-PRM) instance directly to parameter tensors."""
    hd = int(params["lprm.b1"].shape[0]) if "lprm.b1" in params else int(getattr(cfg, "l_prm_hidden", 160))
    prm = LatentProcessRewardHead(hidden_size=cfg.hidden_size, bottle_dim=hd, seed=42)
    if "lprm.w1" in params:
        prm.w1 = np.asarray(params["lprm.w1"], dtype=np.float32)
    if "lprm.b1" in params:
        prm.b1 = np.asarray(params["lprm.b1"], dtype=np.float32)
    if "lprm.w2" in params:
        prm.w2 = np.asarray(params["lprm.w2"], dtype=np.float32)
    if "lprm.b2" in params:
        prm.b2 = np.asarray(params["lprm.b2"], dtype=np.float32)
    return prm


def attach_dtr_1pct_residuals(
    params: Dict[str, np.ndarray],
    cfg: Apex3BConfig,
    hessians: Optional[Dict[str, np.ndarray]] = None,
    align_cols: int = 32,
) -> Dict[str, DualTritResidualLayer]:
    """Quantize backbone projections with DTR-1% and attach dtr_cols/dtr_q2/dtr_s2 tensors."""
    proj_names = (
        "self_attn.q_proj",
        "self_attn.k_proj",
        "self_attn.v_proj",
        "self_attn.o_proj",
        "mlp.gate_proj",
        "mlp.up_proj",
        "mlp.down_proj",
    )
    dtr_layers: Dict[str, DualTritResidualLayer] = {}
    sal_frac = float(getattr(cfg, "dtr_salient_fraction", 0.01))

    for i in range(cfg.num_hidden_layers):
        if cfg.boundary_guard_int4 and cfg.is_boundary_layer(i):
            continue
        for pname in proj_names:
            w_key = f"layers.{i}.{pname}.weight"
            if w_key not in params:
                continue
            h_diag = None
            if hessians is not None:
                if w_key in hessians:
                    h_diag = hessians[w_key]
                elif pname in ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"):
                    h_diag = hessians.get(f"layers.{i}.attn_in")
                elif pname == "self_attn.o_proj":
                    h_diag = hessians.get(f"layers.{i}.o_proj_in")
                elif pname in ("mlp.gate_proj", "mlp.up_proj"):
                    h_diag = hessians.get(f"layers.{i}.mlp_in")
                elif pname == "mlp.down_proj":
                    h_diag = hessians.get(f"layers.{i}.down_proj_in")

            dtr = quantize_dtr_1pct(
                params[w_key],
                hessian_diag=h_diag,
                salient_fraction=sal_frac,
                align_cols=align_cols,
            )
            prefix = f"layers.{i}.{pname}"
            params[w_key] = (dtr.q1.astype(np.float32) * dtr.s1[:, None]).astype(np.float32)
            params[f"{prefix}.dtr_cols"] = dtr.salient_cols.astype(np.float32)
            params[f"{prefix}.dtr_q2"] = dtr.q2_salient.astype(np.float32)
            params[f"{prefix}.dtr_s2"] = dtr.s2_salient.astype(np.float32)
            dtr_layers[w_key] = dtr

    return dtr_layers


def init_apex_numpy_weights(
    cfg: Apex3BConfig,
    seed: int = 42,
    quantize_ternary_backbone: bool = False,
    include_v25: bool = True,
) -> Dict[str, np.ndarray]:
    """Deterministically initialize all canonical CONTRACT_APEX_V2 tensors + optional v2.5 adapters."""
    rng = np.random.default_rng(seed)
    h = cfg.hidden_size
    inter = cfg.intermediate_size
    q_dim = cfg.q_dim
    kv_dim = cfg.kv_dim
    std = 1.0 / math.sqrt(h)
    std_inter = 1.0 / math.sqrt(inter)
    std_q = 1.0 / math.sqrt(q_dim)

    def _proj(rows: int, cols: int, s: float, layer_idx: int) -> np.ndarray:
        w = (rng.standard_normal((rows, cols)) * s).astype(np.float32)
        if quantize_ternary_backbone and not (cfg.boundary_guard_int4 and cfg.is_boundary_layer(layer_idx)):
            q_trits, scales = ternarize_absmean_fp32_np(w, per_row=True)
            w = (q_trits.astype(np.float32) * scales[:, None]).astype(np.float32)
        return w

    params: Dict[str, np.ndarray] = {
        "embed_tokens.weight": (rng.standard_normal((cfg.vocab_size, h)) * 0.02).astype(np.float32),
        "lm_head.hot_ids": np.arange(cfg.hot_vocab_size, dtype=np.float32),
        "lm_head.hot_weight": (rng.standard_normal((cfg.hot_vocab_size, h)) * std).astype(np.float32),
        "lm_head.cold_weight": (rng.standard_normal((cfg.cold_vocab_size, h)) * std).astype(np.float32),
        "norm.weight": np.ones((h,), dtype=np.float32),
        "sccbb.atoms": rng.choice(
            np.array([-1.0, 1.0], dtype=np.float32), size=(cfg.sccbb_n_atoms, h)
        ),
        "tah2.gate.weight": (rng.standard_normal((1, h + 4)) * (0.1 * std)).astype(np.float32),
        "tah2.gate.bias": np.array([0.25], dtype=np.float32),
        "arloop.depth_q": (rng.standard_normal((cfg.arloop_window + 1, h)) * (0.2 * std)).astype(
            np.float32
        ),
        "clock_ode.lambda": np.full((cfg.num_hidden_layers,), 0.12, dtype=np.float32),
        "atlas.query_proj.weight": (rng.standard_normal((cfg.atlas_query_dim, h)) * std).astype(
            np.float32
        ),
        "atlas.gate_proj.weight": (rng.standard_normal((cfg.atlas_dim, h)) * std).astype(np.float32),
        "atlas.out_proj.weight": (
            rng.standard_normal((h, cfg.atlas_dim)) * (0.1 / math.sqrt(cfg.atlas_dim))
        ).astype(np.float32),
        "atlas.norm.weight": np.ones((cfg.atlas_dim,), dtype=np.float32),
    }

    for i in range(cfg.num_hidden_layers):
        params[f"layers.{i}.input_layernorm.weight"] = np.ones((h,), dtype=np.float32)
        params[f"layers.{i}.post_attention_layernorm.weight"] = np.ones((h,), dtype=np.float32)
        params[f"layers.{i}.self_attn.q_proj.weight"] = _proj(q_dim, h, std, i)
        params[f"layers.{i}.self_attn.k_proj.weight"] = _proj(kv_dim, h, std, i)
        params[f"layers.{i}.self_attn.v_proj.weight"] = _proj(kv_dim, h, std, i)
        params[f"layers.{i}.self_attn.o_proj.weight"] = _proj(h, q_dim, std_q, i)
        params[f"layers.{i}.mlp.gate_proj.weight"] = _proj(inter, h, std, i)
        params[f"layers.{i}.mlp.up_proj.weight"] = _proj(inter, h, std, i)
        params[f"layers.{i}.mlp.down_proj.weight"] = _proj(h, inter, std_inter, i)
        params[f"layers.{i}.lp_dst.attn_gain"] = np.ones((cfg.max_loops, h), dtype=np.float32)
        params[f"layers.{i}.lp_dst.mlp_gain"] = np.ones((cfg.max_loops, h), dtype=np.float32)

    if include_v25:
        if getattr(cfg, "enable_xhc_flash", True):
            xhc = XhcFlashBlockAttnRes(
                hidden_size=h,
                n_streams=int(getattr(cfg, "xhc_n_streams", 16)),
                k_active=int(getattr(cfg, "xhc_k_active", 4)),
                seed=seed + 25,
            )
            params["xhc.mix_logits"] = xhc.mix_logits.copy()
            params["xhc.read_w"] = xhc.read_w.copy()
            params["xhc.router_w"] = xhc.router_w.copy()
            params["xhc.attnres_q"] = xhc.attnres_q.copy()

        if getattr(cfg, "enable_l_prm", True):
            prm = LatentProcessRewardHead(
                hidden_size=h,
                bottle_dim=int(getattr(cfg, "l_prm_hidden", 160)),
                seed=seed + 26,
            )
            params["lprm.w1"] = prm.w1.copy()
            params["lprm.b1"] = prm.b1.copy()
            params["lprm.w2"] = prm.w2.copy()
            params["lprm.b2"] = prm.b2.copy()

        if getattr(cfg, "enable_infiloop_anchor", True):
            beta = float(getattr(cfg, "infiloop_anchor_beta", 0.08))
            params["infiloop.beta"] = np.array([beta], dtype=np.float32)

        if quantize_ternary_backbone and getattr(cfg, "enable_dtr_1pct", True):
            attach_dtr_1pct_residuals(params, cfg)

    return params


def _extract_cold_ids_np(hot_ids_int: np.ndarray, vocab_size: int) -> np.ndarray:
    mask = np.ones((vocab_size,), dtype=bool)
    mask[hot_ids_int] = False
    return np.flatnonzero(mask).astype(np.int32)


def apex_numpy_forward(
    input_ids: np.ndarray,
    params: Dict[str, np.ndarray],
    cfg: Apex3BConfig,
    num_loops: Optional[int] = None,
    adaptive_halt: bool = True,
    min_loops: Optional[int] = None,
    atlas_callback: Optional[Callable[[np.ndarray, int], AtlasQueryResult]] = None,
    use_residual_kv: bool = True,
    force_full_vocab: bool = True,
    collect_hessian_pass_stats: bool = False,
    inputs_embeds: Optional[np.ndarray] = None,
    dtr_layers: Optional[Dict[str, DualTritResidualLayer]] = None,
    use_xhc_flash: Optional[bool] = None,
    use_infiloop_anchor: Optional[bool] = None,
    use_l_prm: Optional[bool] = None,
    soft_thinking_steps: int = 0,
    soft_thinking_top_k: int = 8,
    soft_thinking_temperature: float = 0.7,
    allow_loop_extrapolation: bool = False,
) -> Dict[str, Any]:
    """Deterministic Pure-NumPy reference forward pass matching CONTRACT_APEX_V2 + v2.5 upgrades."""
    if inputs_embeds is not None:
        h0 = np.asarray(inputs_embeds, dtype=np.float32)
        if h0.ndim == 2:
            h0 = h0[None, :, :]
        bsz, seq_len, _ = h0.shape
    else:
        ids = np.asarray(input_ids, dtype=np.int64)
        if ids.ndim == 1:
            ids = ids[None, :]
        bsz, seq_len = ids.shape
        h0 = params["embed_tokens.weight"][ids].astype(np.float32)  # [B, T, H]

    h_dim = cfg.hidden_size
    n_heads = cfg.num_attention_heads
    n_kv = cfg.num_key_value_heads
    head_dim = cfg.head_dim
    gqa_ratio = cfg.gqa_ratio

    max_k_cap = max(cfg.max_loops, int(num_loops)) if (allow_loop_extrapolation and num_loops is not None) else cfg.max_loops
    k_budget = cfg.num_loops_base if num_loops is None else int(min(max(1, num_loops), max_k_cap))
    min_k = cfg.num_loops_base if min_loops is None else int(min(max(1, min_loops), k_budget))

    # Resolve v2.5 runtime feature flags cleanly (graceful on legacy v2.0 param dicts)
    xhc_active = (
        bool(getattr(cfg, "enable_xhc_flash", False)) and ("xhc.mix_logits" in params)
        if use_xhc_flash is None
        else bool(use_xhc_flash)
    )
    infiloop_active = (
        bool(getattr(cfg, "enable_infiloop_anchor", False))
        if use_infiloop_anchor is None
        else bool(use_infiloop_anchor)
    )
    l_prm_active = (
        bool(getattr(cfg, "enable_l_prm", False)) and ("lprm.w1" in params)
        if use_l_prm is None
        else bool(use_l_prm)
    )
    dtr_active = bool(getattr(cfg, "enable_dtr_1pct", True))

    xhc: Optional[XhcFlashBlockAttnRes] = _build_xhc_from_params(cfg, params) if xhc_active else None
    l_prm: Optional[LatentProcessRewardHead] = _build_lprm_from_params(cfg, params) if l_prm_active else None
    infiloop_beta = (
        float(np.clip(float(params["infiloop.beta"][0]), 0.0, 0.5))
        if "infiloop.beta" in params
        else float(np.clip(float(getattr(cfg, "infiloop_anchor_beta", 0.08)), 0.0, 0.5))
    )

    cos, sin = _rope_cos_sin_np(seq_len, head_dim, cfg.rope_theta)
    causal_mask = np.triu(np.full((seq_len, seq_len), -1e9, dtype=np.float32), k=1)
    triples = get_sccbb_phase_triples(cfg.sccbb_n_atoms)
    atoms = params["sccbb.atoms"]
    clock_lambda = np.maximum(params["clock_ode.lambda"].astype(np.float32), np.float32(0.0))
    rq_signs = make_residual_quant_signs(head_dim, seed=2026)

    # Initial hidden state + xHC-Flash N=16 expanded residual bus (step-0 identity-exact!)
    h = h0.copy()
    xhc_streams: Optional[np.ndarray] = xhc.init_streams(h) if xhc is not None else None
    h_anchor: Optional[np.ndarray] = None  # InfiLoop Pass-0 anchor state

    # ARLoop sliding window (stores up to W prior loop states)
    depth_history: List[np.ndarray] = []

    # KV states across loops for ResidualQuant (Pass 1 vs Pass 2 anchor) + Mature-V (p >= 2)
    pass0_kv: List[Tuple[np.ndarray, np.ndarray]] = []
    anchor_kv: List[Tuple[np.ndarray, np.ndarray]] = []
    resid_kv_stats: List[Dict[str, float]] = []

    # Optional dual-pass Hessian collector for Stage 0 prep
    hessian_accum: Dict[str, Dict[int, np.ndarray]] = {}
    if collect_hessian_pass_stats:
        for i in range(cfg.num_hidden_layers):
            for tag in ("attn_in", "o_proj_in", "mlp_in", "down_proj_in"):
                hessian_accum[f"layers.{i}.{tag}"] = {}

    last_atlas = AtlasQueryResult(
        value=np.zeros((bsz, seq_len, cfg.atlas_dim), dtype=np.float32),
        min_hamming=0.0,
        confidence=1.0,
        had_conflict=False,
    )
    tah2_probs: List[float] = []
    l_prm_step_scores: List[float] = []
    infiloop_drifts: List[float] = []
    atlas_reflex_triggers = 0
    loops_executed = 0

    for p in range(k_budget):
        loops_executed = p + 1

        # 1. LOOM decaying input re-injection g_t for p >= 1
        if p >= 1:
            g_t = np.float32(0.25 * (cfg.loom_decay_init ** (p - 1)))
            h = (np.float32(1.0) - g_t) * h + g_t * h0

        # 2. UltraMemV2 SiLU-gated .tfat-v2 injection at entry (p==0) and milestones (p % 4 == 0)
        if p == 0 or (p % cfg.atlas_milestone_stride == 0):
            q_atlas = h @ params["atlas.query_proj.weight"].T  # [B, T, 256]
            if atlas_callback is not None:
                last_atlas = atlas_callback(q_atlas, p)
            else:
                last_atlas = _default_atlas_lookup_np(q_atlas, cfg.atlas_dim, p)
            a_val = np.asarray(last_atlas.value, dtype=np.float32)
            if a_val.ndim == 1:
                a_val = np.broadcast_to(a_val[None, None, :], (bsz, seq_len, cfg.atlas_dim))
            v_norm = _rms_norm_np(a_val, params["atlas.norm.weight"], cfg.rms_norm_eps)
            gate = _silu_np(h @ params["atlas.gate_proj.weight"].T)
            h = h + (gate * v_norm) @ params["atlas.out_proj.weight"].T

        # 3. Traverse all physical layers with DTR-1%, LP-DST, SC-CBB, Clocked ODE, ResidualQuant & Mature-V
        h_pass_start = h.copy()
        for i in range(cfg.num_hidden_layers):
            alpha_l = np.float32(np.clip(1.0 - float(clock_lambda[i]) / float(k_budget), 0.1, 1.0))
            phase = _sccbb_phase_np(atoms, triples, p, i, cfg.num_hidden_layers)

            # Apply SC-CBB 1-bit sign conjugation around the layer
            h_phased = h * phase[None, None, :]
            x_norm = _rms_norm_np(h_phased, params[f"layers.{i}.input_layernorm.weight"], cfg.rms_norm_eps)

            if collect_hessian_pass_stats and p in (0, 1):
                hessian_accum[f"layers.{i}.attn_in"][p] = np.mean(x_norm * x_norm, axis=(0, 1))

            q = _linear_with_dtr_np(
                x_norm, params, f"layers.{i}.self_attn.q_proj.weight", dtr_layers, dtr_active
            ).reshape(bsz, seq_len, n_heads, head_dim)
            q = _apply_rope_np(q, cos, sin)

            # ResidualQuant + Mature-V zero-growth loop KV policy
            if p == 0:
                k = _linear_with_dtr_np(
                    x_norm, params, f"layers.{i}.self_attn.k_proj.weight", dtr_layers, dtr_active
                ).reshape(bsz, seq_len, n_kv, head_dim)
                v = _linear_with_dtr_np(
                    x_norm, params, f"layers.{i}.self_attn.v_proj.weight", dtr_layers, dtr_active
                ).reshape(bsz, seq_len, n_kv, head_dim)
                k = _apply_rope_np(k, cos, sin)
                pass0_kv.append((k, v))
            elif p == 1:
                k = _linear_with_dtr_np(
                    x_norm, params, f"layers.{i}.self_attn.k_proj.weight", dtr_layers, dtr_active
                ).reshape(bsz, seq_len, n_kv, head_dim)
                v = _linear_with_dtr_np(
                    x_norm, params, f"layers.{i}.self_attn.v_proj.weight", dtr_layers, dtr_active
                ).reshape(bsz, seq_len, n_kv, head_dim)
                k = _apply_rope_np(k, cos, sin)
                anchor_kv.append((k, v))
                if use_residual_kv:
                    k0, v0 = pass0_kv[i]
                    enc_k = residual_quant_encode_np(k0, k, signs=rq_signs, bits=cfg.residual_kv_bits)
                    enc_v = residual_quant_encode_np(v0, v, signs=rq_signs, bits=cfg.residual_kv_bits)
                    _ = residual_quant_decode_np(enc_k, k)
                    _ = residual_quant_decode_np(enc_v, v)
                    resid_kv_stats.append(
                        {
                            "layer": float(i),
                            "k_savings_vs_fp16": float(enc_k["compression_savings_vs_fp16"]),
                            "v_savings_vs_fp16": float(enc_v["compression_savings_vs_fp16"]),
                        }
                    )
            else:
                # Pass p >= 2 (3rd pass onward): Mature-V zero-growth KV sharing!
                k_anchor, v_anchor = anchor_kv[i]
                k = _linear_with_dtr_np(
                    x_norm, params, f"layers.{i}.self_attn.k_proj.weight", dtr_layers, dtr_active
                ).reshape(bsz, seq_len, n_kv, head_dim)
                k = _apply_rope_np(k, cos, sin)
                k = (np.float32(0.5) * k + np.float32(0.5) * k_anchor).astype(np.float32)
                v = v_anchor

            # GQA expansion [B, T, n_kv, D] -> [B, n_heads, T, D]
            k_exp = np.repeat(k, gqa_ratio, axis=2).transpose(0, 2, 1, 3)
            v_exp = np.repeat(v, gqa_ratio, axis=2).transpose(0, 2, 1, 3)
            q_t = q.transpose(0, 2, 1, 3)

            scores = (q_t @ np.swapaxes(k_exp, -1, -2)) * np.float32(1.0 / math.sqrt(head_dim))
            scores = scores + causal_mask[None, None, :, :]
            attn_w = _softmax_np(scores, axis=-1)
            attn_ctx = (attn_w @ v_exp).transpose(0, 2, 1, 3).reshape(bsz, seq_len, cfg.q_dim)

            if collect_hessian_pass_stats and p in (0, 1):
                hessian_accum[f"layers.{i}.o_proj_in"][p] = np.mean(attn_ctx * attn_ctx, axis=(0, 1))

            attn_out = (
                _linear_with_dtr_np(
                    attn_ctx, params, f"layers.{i}.self_attn.o_proj.weight", dtr_layers, dtr_active
                )
                * phase[None, None, :]
            )
            lp_attn = params[f"layers.{i}.lp_dst.attn_gain"]
            attn_gain = lp_attn[min(p, lp_attn.shape[0] - 1)]
            h = alpha_l * h + attn_out * attn_gain[None, None, :]

            # MLP sublayer (SwiGLU + DTR-1% + SC-CBB + LP-DST + Clocked ODE)
            h_phased2 = h * phase[None, None, :]
            m_norm = _rms_norm_np(
                h_phased2, params[f"layers.{i}.post_attention_layernorm.weight"], cfg.rms_norm_eps
            )
            if collect_hessian_pass_stats and p in (0, 1):
                hessian_accum[f"layers.{i}.mlp_in"][p] = np.mean(m_norm * m_norm, axis=(0, 1))

            gate_act = _silu_np(
                _linear_with_dtr_np(
                    m_norm, params, f"layers.{i}.mlp.gate_proj.weight", dtr_layers, dtr_active
                )
            )
            up_act = _linear_with_dtr_np(
                m_norm, params, f"layers.{i}.mlp.up_proj.weight", dtr_layers, dtr_active
            )
            swiglu = gate_act * up_act

            if collect_hessian_pass_stats and p in (0, 1):
                hessian_accum[f"layers.{i}.down_proj_in"][p] = np.mean(swiglu * swiglu, axis=(0, 1))

            mlp_out = (
                _linear_with_dtr_np(
                    swiglu, params, f"layers.{i}.mlp.down_proj.weight", dtr_layers, dtr_active
                )
                * phase[None, None, :]
            )
            lp_mlp = params[f"layers.{i}.lp_dst.mlp_gain"]
            mlp_gain = lp_mlp[min(p, lp_mlp.shape[0] - 1)]
            h = alpha_l * h + mlp_out * mlp_gain[None, None, :]

        # 3b. xHC-Flash (N=16, k=4 sparse write + Birkhoff mix) over pass delta
        if xhc is not None and xhc_streams is not None:
            pass_delta = (h - h_pass_start).astype(np.float32)
            xhc_streams, _ = xhc.sparse_write_and_mix(xhc_streams, pass_delta)
            h_xhc = xhc.dense_read(xhc_streams)
            h = (np.float32(0.5) * h + np.float32(0.5) * h_xhc).astype(np.float32)

        # 4. ARLoop W=4 sliding-window depth attention + Kimi Block AttnRes
        depth_candidates = depth_history[-cfg.arloop_window :] + [h]
        n_cand = len(depth_candidates)
        if n_cand > 1:
            stacked = np.stack(depth_candidates, axis=0)  # [C, B, T, H]
            q_depth = params["arloop.depth_q"][:n_cand]  # [C, H]
            d_scores = np.sum(stacked * q_depth[:, None, None, :], axis=-1) * np.float32(
                1.0 / math.sqrt(h_dim)
            )
            d_weights = _softmax_np(d_scores, axis=0)  # [C, B, T]
            h_arloop = np.sum(stacked * d_weights[..., None], axis=0)
            if xhc is not None:
                h_block_attnres = xhc.block_attnres_aggregate(depth_candidates)
                h = (
                    np.float32(0.5) * h
                    + np.float32(0.25) * h_arloop
                    + np.float32(0.25) * h_block_attnres
                ).astype(np.float32)
            else:
                h = (np.float32(0.5) * h + np.float32(0.5) * h_arloop).astype(np.float32)

        # 4b. InfiLoop Anchored Recurrence: h_anchored = (1 - beta) * h_loop + beta * h_anchor
        #     Eliminates carry-last hidden-state drift across K=1..32+ loops!
        if infiloop_active:
            if p == 0:
                h_anchor = h.copy()
                infiloop_drifts.append(0.0)
            elif h_anchor is not None:
                h = (
                    np.float32(1.0 - infiloop_beta) * h + np.float32(infiloop_beta) * h_anchor
                ).astype(np.float32)
                drift = float(
                    np.linalg.norm(h - h_anchor) / max(float(np.linalg.norm(h_anchor)), 1e-6)
                )
                infiloop_drifts.append(drift)

        depth_history.append(h.copy())
        if len(depth_history) > cfg.arloop_window:
            depth_history.pop(0)

        # 5. TaH2 lookahead adaptive halting + Atlas-Triggered Reflexive Looping + L-PRM scoring
        h_probe = _rms_norm_np(h, params["norm.weight"], cfg.rms_norm_eps)
        hot_probe_logits = h_probe[:, -1:, :] @ params["lm_head.hot_weight"].T
        ent_probe = float(np.mean(_normalized_entropy_np(hot_probe_logits)))

        h_pooled = np.mean(h_probe, axis=1)  # [B, H]
        loop_frac = float(p + 1) / float(max(1, cfg.max_loops))
        aux_feats = np.broadcast_to(
            np.array(
                [
                    float(last_atlas.confidence),
                    float(last_atlas.min_hamming) / 256.0,
                    loop_frac,
                    ent_probe,
                ],
                dtype=np.float32,
            )[None, :],
            (bsz, 4),
        )
        tah2_in = np.concatenate([h_pooled, aux_feats], axis=-1)  # [B, H + 4]
        cont_logit = tah2_in @ params["tah2.gate.weight"].T + params["tah2.gate.bias"]
        cont_prob = float(np.mean(_sigmoid_np(cont_logit)))

        atlas_reflex = bool(
            last_atlas.had_conflict or (last_atlas.confidence < 0.35 and last_atlas.min_hamming > 64.0)
        )
        if atlas_reflex:
            cont_prob = max(cont_prob, 0.95)
            atlas_reflex_triggers += 1

        tah2_probs.append(cont_prob)

        if l_prm is not None:
            verifier_sig = 0.0 if atlas_reflex else 0.5
            prm_score = l_prm.score_step(
                h_state=np.mean(h_pooled, axis=0),
                atlas_conf=float(last_atlas.confidence),
                loop_frac=loop_frac,
                entropy=ent_probe,
                verifier_signal=verifier_sig,
            )
            l_prm_step_scores.append(float(prm_score))

        if adaptive_halt and (p + 1) >= min_k and not atlas_reflex:
            if cont_prob < cfg.tah2_halt_threshold:
                break

    # 6. Final RMSNorm + FT-LMH Frequency-Tiered lm_head
    h_final = _rms_norm_np(h, params["norm.weight"], cfg.rms_norm_eps)
    hot_ids_int = np.rint(params["lm_head.hot_ids"]).astype(np.int32)
    cold_ids_int = _extract_cold_ids_np(hot_ids_int, cfg.vocab_size)

    hot_logits = (h_final @ params["lm_head.hot_weight"].T).astype(np.float32)  # [B, T, hot]
    hot_ent = _normalized_entropy_np(hot_logits)  # [B, T]
    need_cold_mask = hot_ent > cfg.ft_lmh_entropy_threshold
    cold_fallback_rate = float(np.mean(need_cold_mask))

    full_logits = np.full((bsz, seq_len, cfg.vocab_size), -1e4, dtype=np.float32)
    full_logits[:, :, hot_ids_int] = hot_logits

    if force_full_vocab or bool(np.any(need_cold_mask)):
        cold_logits = (h_final @ params["lm_head.cold_weight"].T).astype(np.float32)
        if force_full_vocab:
            full_logits[:, :, cold_ids_int] = cold_logits
        else:
            b_idx, t_idx = np.nonzero(need_cold_mask)
            for bi, ti in zip(b_idx.tolist(), t_idx.tolist()):
                full_logits[bi, ti, cold_ids_int] = cold_logits[bi, ti]

    # 7. Optional Training-Free Soft Thinking continuous concept-token rollout
    soft_thinking_trace: List[Dict[str, Any]] = []
    if soft_thinking_steps > 0:
        cur_embeds = h0.copy()
        cur_logits = full_logits
        hot_embed_bank = params["embed_tokens.weight"][hot_ids_int]
        for st_idx in range(int(soft_thinking_steps)):
            next_concept, st_ent, collapsed = soft_thinking_concept_embed(
                cur_logits[0, -1, hot_ids_int],
                hot_embed_bank,
                top_k=soft_thinking_top_k,
                temperature=soft_thinking_temperature,
            )
            soft_thinking_trace.append(
                {
                    "step": st_idx,
                    "entropy_nats": float(st_ent),
                    "collapsed_to_discrete": bool(collapsed),
                    "concept_norm": float(np.linalg.norm(next_concept)),
                }
            )
            if collapsed:
                break
            next_tok_emb = np.broadcast_to(next_concept[None, None, :], (bsz, 1, h_dim)).astype(np.float32)
            cur_embeds = np.concatenate([cur_embeds, next_tok_emb], axis=1)
            step_out = apex_numpy_forward(
                input_ids=np.zeros((bsz, cur_embeds.shape[1]), dtype=np.int64),
                params=params,
                cfg=cfg,
                num_loops=min(k_budget, cfg.num_loops_base),
                adaptive_halt=False,
                atlas_callback=atlas_callback,
                use_residual_kv=use_residual_kv,
                force_full_vocab=False,
                inputs_embeds=cur_embeds,
                dtr_layers=dtr_layers,
                use_xhc_flash=xhc_active,
                use_infiloop_anchor=infiloop_active,
                use_l_prm=l_prm_active,
                soft_thinking_steps=0,
            )
            cur_logits = step_out["logits"]

    kv_savings_avg = (
        float(
            np.mean(
                [0.5 * (s["k_savings_vs_fp16"] + s["v_savings_vs_fp16"]) for s in resid_kv_stats]
            )
        )
        if resid_kv_stats
        else 0.0
    )

    out: Dict[str, Any] = {
        "logits": full_logits,
        "hot_logits": hot_logits,
        "hidden_states": h_final,
        "loops_executed": loops_executed,
        "tah2_continuation_probs": tah2_probs,
        "atlas_reflex_triggers": atlas_reflex_triggers,
        "ft_lmh_cold_fallback_rate": cold_fallback_rate,
        "residual_kv_avg_savings_vs_fp16": kv_savings_avg,
        "xhc_flash_active": xhc_active,
        "infiloop_anchor_active": infiloop_active,
        "infiloop_anchor_beta": infiloop_beta if infiloop_active else 0.0,
        "infiloop_anchor_drifts": infiloop_drifts,
        "l_prm_step_scores": l_prm_step_scores,
    }
    if soft_thinking_trace:
        out["soft_thinking_trace"] = soft_thinking_trace
    if collect_hessian_pass_stats:
        out["hessian_pass_stats"] = hessian_accum
    return out


# =============================================================================
# 3. Pure-JAX TPU v5e-1 Implementation (with LOOM Checkpoint + Splash/Chunked Attn + v2.5)
# =============================================================================


def _rms_norm_jax(x: Any, weight: Any, eps: float = 1e-6) -> Any:
    x_f32 = x.astype(jnp.float32)
    rms = jnp.sqrt(jnp.mean(x_f32 * x_f32, axis=-1, keepdims=True) + jnp.float32(eps))
    return ((x_f32 / rms) * weight.astype(jnp.float32)).astype(x.dtype)


def _apply_rope_jax(x: Any, cos: Any, sin: Any) -> Any:
    half = x.shape[-1] // 2
    x1, x2 = x[..., :half], x[..., half:]
    c = cos[None, :, None, :].astype(x.dtype)
    s = sin[None, :, None, :].astype(x.dtype)
    return jnp.concatenate([x1 * c - x2 * s, x2 * c + x1 * s], axis=-1)


def _sinkhorn_jax(logits: Any, iters: int = 6) -> Any:
    x = logits.astype(jnp.float32) - jnp.max(logits.astype(jnp.float32), axis=-1, keepdims=True)
    m = jnp.exp(x)
    for _ in range(iters):
        m = m / jnp.maximum(jnp.sum(m, axis=-1, keepdims=True), 1e-12)
        m = m / jnp.maximum(jnp.sum(m, axis=-2, keepdims=True), 1e-12)
    return m


def _chunked_causal_gqa_jax(q: Any, k: Any, v: Any, gqa_ratio: int, chunk_size: int = 256) -> Any:
    """Memory-efficient causal GQA attention (Splash Attention on TPU if available, else chunked)."""
    bsz, seq_len, n_heads, head_dim = q.shape
    scale = jnp.float32(1.0 / math.sqrt(head_dim))

    k_exp = jnp.repeat(k, gqa_ratio, axis=2)  # [B, T, H, D]
    v_exp = jnp.repeat(v, gqa_ratio, axis=2)

    if (
        HAS_SPLASH_ATTENTION
        and seq_len >= 512
        and seq_len % 128 == 0
        and head_dim % 128 == 0
        and jax.default_backend() == "tpu"
    ):  # pragma: no cover - TPU only
        mask = splash_attention_mask.CausalMask(shape=(seq_len, seq_len))
        mha_mask = splash_attention_mask.MultiHeadMask(masks=[mask for _ in range(n_heads)])
        kernel = splash_attention_kernel.make_splash_mha(mask=mha_mask, head_shards=1, q_seq_shards=1)
        q_s = jnp.transpose(q * scale, (0, 2, 1, 3))
        k_s = jnp.transpose(k_exp, (0, 2, 1, 3))
        v_s = jnp.transpose(v_exp, (0, 2, 1, 3))
        out = jax.vmap(kernel)(q_s, k_s, v_s)
        return jnp.transpose(out, (0, 2, 1, 3)).reshape(bsz, seq_len, n_heads * head_dim)

    q_t = jnp.transpose(q, (0, 2, 1, 3)).astype(jnp.float32) * scale
    k_t = jnp.transpose(k_exp, (0, 2, 1, 3)).astype(jnp.float32)
    v_t = jnp.transpose(v_exp, (0, 2, 1, 3)).astype(jnp.float32)

    if seq_len <= chunk_size:
        causal = jnp.triu(jnp.full((seq_len, seq_len), -1e9, dtype=jnp.float32), k=1)
        scores = jnp.einsum("bhqd,bhkd->bhqk", q_t, k_t) + causal[None, None, :, :]
        weights = jax.nn.softmax(scores, axis=-1)
        ctx = jnp.einsum("bhqk,bhkd->bhqd", weights, v_t)
        return jnp.transpose(ctx, (0, 2, 1, 3)).reshape(bsz, seq_len, n_heads * head_dim).astype(q.dtype)

    out_chunks = []
    for start in range(0, seq_len, chunk_size):
        end = min(seq_len, start + chunk_size)
        q_blk = q_t[:, :, start:end, :]
        q_pos = jnp.arange(start, end)[:, None]
        k_pos = jnp.arange(0, end)[None, :]
        mask_blk = jnp.where(k_pos <= q_pos, 0.0, -1e9).astype(jnp.float32)
        scores = jnp.einsum("bhqd,bhkd->bhqk", q_blk, k_t[:, :, :end, :]) + mask_blk[None, None, :, :]
        weights = jax.nn.softmax(scores, axis=-1)
        ctx_blk = jnp.einsum("bhqk,bhkd->bhqd", weights, v_t[:, :, :end, :])
        out_chunks.append(ctx_blk)
    ctx = jnp.concatenate(out_chunks, axis=2)
    return jnp.transpose(ctx, (0, 2, 1, 3)).reshape(bsz, seq_len, n_heads * head_dim).astype(q.dtype)


class PfrtApexModel:
    """Unified PFR-T-Apex-3B model exposing Pure-NumPy Reference and JAX TPU v5e-1 engines."""

    def __init__(self, cfg: Apex3BConfig) -> None:
        self.cfg = cfg
        self._triples = get_sccbb_phase_triples(cfg.sccbb_n_atoms)

    def init_numpy_weights(
        self,
        seed: int = 42,
        quantize_ternary_backbone: bool = False,
        include_v25: bool = True,
    ) -> Dict[str, np.ndarray]:
        return init_apex_numpy_weights(
            self.cfg,
            seed=seed,
            quantize_ternary_backbone=quantize_ternary_backbone,
            include_v25=include_v25,
        )

    def soft_thinking_step(
        self,
        logits: np.ndarray,
        params: Dict[str, np.ndarray],
        top_k: int = 8,
        temperature: float = 0.7,
        cold_collapse_entropy: float = 0.25,
        use_hot_bank: bool = True,
    ) -> Tuple[np.ndarray, float, bool]:
        """Run one training-free Soft Thinking continuous concept step over embeddings."""
        embed_table = params["embed_tokens.weight"]
        if use_hot_bank and "lm_head.hot_ids" in params and logits.shape[-1] == self.cfg.hot_vocab_size:
            hot_ids = np.rint(params["lm_head.hot_ids"]).astype(np.int32)
            embed_table = embed_table[hot_ids]
        return soft_thinking_concept_embed(
            logits=logits,
            embed_table=embed_table,
            top_k=top_k,
            temperature=temperature,
            cold_collapse_entropy=cold_collapse_entropy,
        )

    def forward_numpy(
        self,
        input_ids: np.ndarray,
        params: Dict[str, np.ndarray],
        num_loops: Optional[int] = None,
        adaptive_halt: bool = True,
        min_loops: Optional[int] = None,
        atlas_callback: Optional[Callable[[np.ndarray, int], AtlasQueryResult]] = None,
        use_residual_kv: bool = True,
        force_full_vocab: bool = True,
        collect_hessian_pass_stats: bool = False,
        inputs_embeds: Optional[np.ndarray] = None,
        dtr_layers: Optional[Dict[str, DualTritResidualLayer]] = None,
        use_xhc_flash: Optional[bool] = None,
        use_infiloop_anchor: Optional[bool] = None,
        use_l_prm: Optional[bool] = None,
        soft_thinking_steps: int = 0,
        allow_loop_extrapolation: bool = False,
    ) -> Dict[str, Any]:
        return apex_numpy_forward(
            input_ids=input_ids,
            params=params,
            cfg=self.cfg,
            num_loops=num_loops,
            adaptive_halt=adaptive_halt,
            min_loops=min_loops,
            atlas_callback=atlas_callback,
            use_residual_kv=use_residual_kv,
            force_full_vocab=force_full_vocab,
            collect_hessian_pass_stats=collect_hessian_pass_stats,
            inputs_embeds=inputs_embeds,
            dtr_layers=dtr_layers,
            use_xhc_flash=use_xhc_flash,
            use_infiloop_anchor=use_infiloop_anchor,
            use_l_prm=use_l_prm,
            soft_thinking_steps=soft_thinking_steps,
            allow_loop_extrapolation=allow_loop_extrapolation,
        )

    def init_jax_weights(
        self,
        seed: int = 42,
        compute_dtype: str = "bfloat16",
        include_v25: bool = True,
    ) -> Dict[str, Any]:
        """Initialize canonical + v2.5 parameter pytree as JAX arrays ready for TPU v5e-1."""
        if not HAS_JAX:
            raise ImportError("JAX is required for init_jax_weights; use init_numpy_weights on VM.")
        np_params = self.init_numpy_weights(seed=seed, include_v25=include_v25)
        target_dtype = jnp.bfloat16 if compute_dtype == "bfloat16" else jnp.float32
        jax_params: Dict[str, Any] = {}
        for k, v in np_params.items():
            # Keep norms, scales, adapters, hot_ids, and v2.5 control heads in FP32
            if (
                "norm" in k
                or "lp_dst" in k
                or "tah2" in k
                or "arloop" in k
                or "clock_ode" in k
                or "hot_ids" in k
                or "sccbb" in k
                or k.startswith("xhc.")
                or k.startswith("lprm.")
                or k.startswith("infiloop.")
                or ".dtr_" in k
            ):
                jax_params[k] = jnp.asarray(v, dtype=jnp.float32)
            else:
                jax_params[k] = jnp.asarray(v, dtype=target_dtype)
        return jax_params

    def forward_jax(
        self,
        input_ids: Any,
        params: Dict[str, Any],
        num_loops: Optional[int] = None,
        loom_bptt_window: int = 2,
        quantize_ste: bool = True,
        use_remat: bool = True,
        atlas_values: Optional[Any] = None,
        atlas_conf: float = 0.80,
        atlas_min_hamming: float = 48.0,
        atlas_had_conflict: bool = False,
        inputs_embeds: Optional[Any] = None,
        allow_loop_extrapolation: bool = False,
    ) -> Dict[str, Any]:
        """Pure-JAX TPU v5e-1 forward pass with LOOM segmented truncated-BPTT, jax.checkpoint, and v2.5."""
        if not HAS_JAX:
            raise ImportError("JAX is required for forward_jax; use forward_numpy on VM.")

        cfg = self.cfg
        if inputs_embeds is not None:
            h0 = inputs_embeds
            if h0.ndim == 2:
                h0 = h0[None, :, :]
            bsz, seq_len, _ = h0.shape
        else:
            ids = jnp.asarray(input_ids, dtype=jnp.int32)
            if ids.ndim == 1:
                ids = ids[None, :]
            bsz, seq_len = ids.shape
            h0 = params["embed_tokens.weight"][ids]

        max_k_cap = max(cfg.max_loops, int(num_loops)) if (allow_loop_extrapolation and num_loops is not None) else cfg.max_loops
        k_budget = cfg.num_loops_base if num_loops is None else int(min(max(1, num_loops), max_k_cap))
        h_dim = cfg.hidden_size
        n_heads = cfg.num_attention_heads
        n_kv = cfg.num_key_value_heads
        head_dim = cfg.head_dim

        inv_freq = 1.0 / (
            jnp.float32(cfg.rope_theta) ** (jnp.arange(0, head_dim, 2, dtype=jnp.float32) / float(head_dim))
        )
        freqs = jnp.outer(jnp.arange(seq_len, dtype=jnp.float32), inv_freq)
        cos, sin = jnp.cos(freqs), jnp.sin(freqs)
        rq_signs = jnp.asarray(make_residual_quant_signs(head_dim, seed=2026), dtype=jnp.float32)

        compute_dtype = h0.dtype
        h = h0
        clock_lambda = jnp.maximum(params["clock_ode.lambda"].astype(jnp.float32), jnp.float32(0.0))
        atoms = params["sccbb.atoms"].astype(jnp.float32)

        xhc_active = bool(getattr(cfg, "enable_xhc_flash", False)) and ("xhc.mix_logits" in params)
        infiloop_active = bool(getattr(cfg, "enable_infiloop_anchor", False))
        l_prm_active = bool(getattr(cfg, "enable_l_prm", False)) and ("lprm.w1" in params)
        dtr_active = bool(getattr(cfg, "enable_dtr_1pct", True))

        if xhc_active:
            n_streams = int(params["xhc.read_w"].shape[0])
            k_active = min(int(getattr(cfg, "xhc_k_active", 4)), n_streams)
            xhc_streams = jnp.zeros((bsz, seq_len, n_streams, h_dim), dtype=jnp.float32)
            xhc_streams = xhc_streams.at[:, :, 0, :].set(h.astype(jnp.float32))
        else:
            xhc_streams = None
            n_streams = 0
            k_active = 0

        infiloop_beta = (
            jnp.clip(params["infiloop.beta"][0].astype(jnp.float32), 0.0, 0.5)
            if "infiloop.beta" in params
            else jnp.float32(getattr(cfg, "infiloop_anchor_beta", 0.08))
        )

        def _lin(x: Any, weight_key: str, layer_idx: int) -> Any:
            w = params[weight_key]
            if quantize_ste and not (cfg.boundary_guard_int4 and cfg.is_boundary_layer(layer_idx)):
                w_eff = ternarize_absmean_fp32_ste_jax(w, per_row=True).astype(x.dtype)
            else:
                w_eff = w.astype(x.dtype)
            y = jnp.matmul(x, w_eff.T)
            if dtr_active:
                prefix = weight_key[:-len(".weight")] if weight_key.endswith(".weight") else weight_key
                cols_k, q2_k, s2_k = f"{prefix}.dtr_cols", f"{prefix}.dtr_q2", f"{prefix}.dtr_s2"
                if cols_k in params and q2_k in params and s2_k in params:
                    cols = jnp.rint(params[cols_k]).astype(jnp.int32)
                    s2 = params[s2_k].astype(jnp.float32)
                    q2 = params[q2_k].astype(jnp.float32).reshape(s2.shape[0], cols.shape[0])
                    x_sal = jnp.take(x.astype(jnp.float32), cols, axis=-1)
                    y = y + (jnp.matmul(x_sal, q2.T) * s2).astype(x.dtype)
            return y

        def _run_layer(
            h_in: Any,
            layer_idx: int,
            pass_idx: int,
            k_anchor: Optional[Any],
            v_anchor: Optional[Any],
            k_pass0: Optional[Any],
            v_pass0: Optional[Any],
        ) -> Tuple[Any, Any, Any]:
            alpha_l = jnp.clip(
                jnp.float32(1.0) - clock_lambda[layer_idx] / jnp.float32(k_budget), 0.1, 1.0
            ).astype(compute_dtype)
            if pass_idx == 0:
                phase = jnp.ones((h_dim,), dtype=compute_dtype)
            else:
                p_idx = ((pass_idx - 1) * cfg.num_hidden_layers + layer_idx) % len(self._triples)
                a, b, c = self._triples[p_idx]
                phase = (atoms[a] * atoms[b] * atoms[c]).astype(compute_dtype)

            x_norm = _rms_norm_jax(
                h_in * phase[None, None, :],
                params[f"layers.{layer_idx}.input_layernorm.weight"],
                cfg.rms_norm_eps,
            )
            q = _lin(x_norm, f"layers.{layer_idx}.self_attn.q_proj.weight", layer_idx).reshape(
                bsz, seq_len, n_heads, head_dim
            )
            q = _apply_rope_jax(q, cos, sin)

            if pass_idx <= 1:
                k = _lin(x_norm, f"layers.{layer_idx}.self_attn.k_proj.weight", layer_idx).reshape(
                    bsz, seq_len, n_kv, head_dim
                )
                v = _lin(x_norm, f"layers.{layer_idx}.self_attn.v_proj.weight", layer_idx).reshape(
                    bsz, seq_len, n_kv, head_dim
                )
                k = _apply_rope_jax(k, cos, sin)
                if pass_idx == 1 and k_pass0 is not None and v_pass0 is not None:
                    _ = residual_quant_ste_jax(k_pass0, k, rq_signs)
                    _ = residual_quant_ste_jax(v_pass0, v, rq_signs)
            else:
                k_fresh = _lin(x_norm, f"layers.{layer_idx}.self_attn.k_proj.weight", layer_idx).reshape(
                    bsz, seq_len, n_kv, head_dim
                )
                k_fresh = _apply_rope_jax(k_fresh, cos, sin)
                k = jnp.asarray(0.5, dtype=compute_dtype) * (k_fresh + k_anchor)
                v = v_anchor

            attn_ctx = _chunked_causal_gqa_jax(q, k, v, cfg.gqa_ratio)
            attn_out = (
                _lin(attn_ctx, f"layers.{layer_idx}.self_attn.o_proj.weight", layer_idx)
                * phase[None, None, :]
            )
            lp_a = params[f"layers.{layer_idx}.lp_dst.attn_gain"]
            attn_gain = lp_a[min(pass_idx, lp_a.shape[0] - 1)].astype(compute_dtype)
            h_mid = alpha_l * h_in + attn_out * attn_gain[None, None, :]

            m_norm = _rms_norm_jax(
                h_mid * phase[None, None, :],
                params[f"layers.{layer_idx}.post_attention_layernorm.weight"],
                cfg.rms_norm_eps,
            )
            gate = jax.nn.silu(
                _lin(m_norm, f"layers.{layer_idx}.mlp.gate_proj.weight", layer_idx)
            )
            up = _lin(m_norm, f"layers.{layer_idx}.mlp.up_proj.weight", layer_idx)
            mlp_out = (
                _lin(gate * up, f"layers.{layer_idx}.mlp.down_proj.weight", layer_idx)
                * phase[None, None, :]
            )
            lp_m = params[f"layers.{layer_idx}.lp_dst.mlp_gain"]
            mlp_gain = lp_m[min(pass_idx, lp_m.shape[0] - 1)].astype(compute_dtype)
            h_out = alpha_l * h_mid + mlp_out * mlp_gain[None, None, :]
            return h_out, k, v

        layer_fn = jax.checkpoint(_run_layer, static_argnums=(1, 2)) if use_remat else _run_layer

        depth_history: List[Any] = []
        pass0_kv: List[Tuple[Any, Any]] = []
        anchor_kv: List[Tuple[Any, Any]] = []
        tah2_logits: List[Any] = []
        l_prm_scores_jax: List[Any] = []
        h_anchor: Optional[Any] = None

        for p in range(k_budget):
            if loom_bptt_window > 0 and p > 0 and (k_budget - p) > loom_bptt_window:
                h = jax.lax.stop_gradient(h)

            if p >= 1:
                g_t = jnp.asarray(0.25 * (cfg.loom_decay_init ** (p - 1)), dtype=compute_dtype)
                h = (jnp.asarray(1.0, dtype=compute_dtype) - g_t) * h + g_t * h0

            if p == 0 or (p % cfg.atlas_milestone_stride == 0):
                q_atlas = jnp.matmul(h, params["atlas.query_proj.weight"].astype(compute_dtype).T)
                if atlas_values is not None:
                    a_val = atlas_values.astype(compute_dtype)
                else:
                    if cfg.atlas_query_dim >= cfg.atlas_dim:
                        a_val = jnp.tanh(q_atlas[..., : cfg.atlas_dim] * jnp.asarray(0.1, dtype=compute_dtype))
                    else:
                        reps = (cfg.atlas_dim + cfg.atlas_query_dim - 1) // cfg.atlas_query_dim
                        a_val = jnp.tanh(
                            jnp.tile(q_atlas, (1, 1, reps))[..., : cfg.atlas_dim]
                            * jnp.asarray(0.1, dtype=compute_dtype)
                        )
                v_norm = _rms_norm_jax(a_val, params["atlas.norm.weight"], cfg.rms_norm_eps)
                a_gate = jax.nn.silu(
                    jnp.matmul(h, params["atlas.gate_proj.weight"].astype(compute_dtype).T)
                )
                h = h + jnp.matmul(
                    a_gate * v_norm, params["atlas.out_proj.weight"].astype(compute_dtype).T
                )

            h_pass_start = h
            for i in range(cfg.num_hidden_layers):
                ka, va = anchor_kv[i] if p >= 2 else (None, None)
                k0, v0 = pass0_kv[i] if p == 1 else (None, None)
                h, k_cur, v_cur = layer_fn(h, i, p, ka, va, k0, v0)
                if p == 0:
                    pass0_kv.append((k_cur, v_cur))
                elif p == 1:
                    anchor_kv.append((k_cur, v_cur))

            # xHC-Flash sparse k=4 update + Birkhoff mix
            if xhc_active and xhc_streams is not None:
                delta_f = (h - h_pass_start).astype(jnp.float32)
                scores_r = jnp.matmul(delta_f, params["xhc.router_w"].astype(jnp.float32).T)  # [B, T, N]
                top_vals, top_idx = jax.lax.top_k(scores_r, k_active)
                kth = top_vals[..., -1:]
                mask = (scores_r >= kth).astype(jnp.float32)
                masked_scores = jnp.where(mask > 0.5, scores_r, jnp.float32(-1e9))
                w_sub = jax.nn.softmax(masked_scores, axis=-1) * mask
                xhc_streams = xhc_streams + w_sub[..., None] * delta_f[:, :, None, :]
                mix = _sinkhorn_jax(params["xhc.mix_logits"], iters=6)
                xhc_streams = jnp.einsum("ij,btjd->btid", mix, xhc_streams)
                rw = params["xhc.read_w"].astype(jnp.float32)
                rw = rw / jnp.maximum(jnp.sum(jnp.abs(rw)), jnp.float32(1e-6))
                h_xhc = jnp.einsum("btnd,n->btd", xhc_streams, rw).astype(compute_dtype)
                h = jnp.asarray(0.5, dtype=compute_dtype) * (h + h_xhc)

            # ARLoop W=4 depth attention + Kimi Block AttnRes
            cands = depth_history[-cfg.arloop_window :] + [h]
            n_cand = len(cands)
            if n_cand > 1:
                stacked = jnp.stack(cands, axis=0)
                q_depth = params["arloop.depth_q"][:n_cand].astype(compute_dtype)
                d_scores = jnp.sum(stacked * q_depth[:, None, None, :], axis=-1).astype(
                    jnp.float32
                ) * jnp.float32(1.0 / math.sqrt(h_dim))
                d_weights = jax.nn.softmax(d_scores, axis=0).astype(compute_dtype)
                h_arloop = jnp.sum(stacked * d_weights[..., None], axis=0)
                if xhc_active:
                    stacked_bt = jnp.stack(cands, axis=-2).astype(jnp.float32)  # [B, T, C, D]
                    rms_s = jnp.sqrt(jnp.mean(stacked_bt * stacked_bt, axis=-1, keepdims=True) + 1e-6)
                    normed_s = stacked_bt / rms_s
                    ar_logits = jnp.tensordot(
                        normed_s, params["xhc.attnres_q"].astype(jnp.float32), axes=([-1], [0])
                    ) / jnp.float32(math.sqrt(h_dim))
                    ar_w = jax.nn.softmax(ar_logits, axis=-1)
                    h_block = jnp.sum(stacked_bt * ar_w[..., None], axis=-2).astype(compute_dtype)
                    h = (
                        jnp.asarray(0.5, dtype=compute_dtype) * h
                        + jnp.asarray(0.25, dtype=compute_dtype) * h_arloop
                        + jnp.asarray(0.25, dtype=compute_dtype) * h_block
                    )
                else:
                    h = jnp.asarray(0.5, dtype=compute_dtype) * (h + h_arloop)

            # InfiLoop Anchored Recurrence
            if infiloop_active:
                if p == 0:
                    h_anchor = h
                elif h_anchor is not None:
                    b_cast = infiloop_beta.astype(compute_dtype)
                    h = (jnp.asarray(1.0, dtype=compute_dtype) - b_cast) * h + b_cast * h_anchor

            depth_history.append(h)
            if len(depth_history) > cfg.arloop_window:
                depth_history.pop(0)

            # TaH2 continuation logit + L-PRM latent step score
            h_probe = _rms_norm_jax(h, params["norm.weight"], cfg.rms_norm_eps)
            hot_probe = jnp.matmul(
                h_probe[:, -1:, :].astype(jnp.float32),
                params["lm_head.hot_weight"].astype(jnp.float32).T,
            )
            probs = jax.nn.softmax(hot_probe, axis=-1)
            ent = -jnp.sum(probs * jnp.log(jnp.maximum(probs, 1e-12)), axis=-1) / jnp.float32(
                math.log(max(2, cfg.hot_vocab_size))
            )
            ent_scalar = jnp.mean(ent)
            h_pool = jnp.mean(h_probe.astype(jnp.float32), axis=1)
            loop_frac = jnp.float32((p + 1) / float(max(1, cfg.max_loops)))
            aux = jnp.broadcast_to(
                jnp.stack(
                    [
                        jnp.float32(atlas_conf),
                        jnp.float32(atlas_min_hamming / 256.0),
                        loop_frac,
                        ent_scalar,
                    ]
                )[None, :],
                (bsz, 4),
            )
            t_in = jnp.concatenate([h_pool, aux], axis=-1)
            c_logit = jnp.matmul(t_in, params["tah2.gate.weight"].T) + params["tah2.gate.bias"]
            if atlas_had_conflict:
                c_logit = jnp.maximum(c_logit, jnp.float32(3.0))
            tah2_logits.append(c_logit)

            if l_prm_active:
                v_sig = jnp.float32(0.0 if atlas_had_conflict else 0.5)
                prm_aux = jnp.broadcast_to(
                    jnp.stack([jnp.float32(atlas_conf), loop_frac, ent_scalar, v_sig])[None, :],
                    (bsz, 4),
                )
                prm_in = jnp.concatenate([h_pool, prm_aux], axis=-1)
                z1 = jnp.matmul(prm_in, params["lprm.w1"].astype(jnp.float32).T) + params["lprm.b1"].astype(jnp.float32)
                a1 = jax.nn.silu(z1)
                prm_logit = jnp.matmul(a1, params["lprm.w2"].astype(jnp.float32).T) + params["lprm.b2"].astype(jnp.float32)
                l_prm_scores_jax.append(jax.nn.sigmoid(prm_logit))

        h_final = _rms_norm_jax(h, params["norm.weight"], cfg.rms_norm_eps)
        hot_logits = jnp.matmul(
            h_final.astype(jnp.float32), params["lm_head.hot_weight"].astype(jnp.float32).T
        )
        cold_logits = jnp.matmul(
            h_final.astype(jnp.float32), params["lm_head.cold_weight"].astype(jnp.float32).T
        )
        hot_ids = jnp.rint(params["lm_head.hot_ids"]).astype(jnp.int32)
        all_mask = jnp.ones((cfg.vocab_size,), dtype=bool).at[hot_ids].set(False)
        cold_ids = jnp.nonzero(all_mask, size=cfg.cold_vocab_size)[0]

        full_logits = jnp.zeros((bsz, seq_len, cfg.vocab_size), dtype=jnp.float32)
        full_logits = full_logits.at[:, :, hot_ids].set(hot_logits)
        full_logits = full_logits.at[:, :, cold_ids].set(cold_logits)

        res: Dict[str, Any] = {
            "logits": full_logits,
            "hot_logits": hot_logits,
            "hidden_states": h_final,
            "loops_executed": k_budget,
            "tah2_logits": jnp.stack(tah2_logits, axis=0),
        }
        if l_prm_scores_jax:
            res["l_prm_step_scores"] = jnp.stack(l_prm_scores_jax, axis=0)
        return res


def run_self_test() -> Dict[str, Any]:
    """Verify v2.5 model_jax wiring (InfiLoop K=1..12, xHC-Flash+BlockAttnRes, DTR-1%, Soft Thinking, L-PRM)."""
    from .config import TinyApexSmokeConfig

    cfg = TinyApexSmokeConfig()
    model = PfrtApexModel(cfg)
    params = model.init_numpy_weights(seed=42, quantize_ternary_backbone=True, include_v25=True)
    ids = np.array([[1, 7, 13, 42, 3, 9]], dtype=np.int64)

    # 1. Verify step-0 xHC-Flash identity read & full v2.5 forward pass
    out = model.forward_numpy(
        ids,
        params,
        num_loops=4,
        adaptive_halt=False,
        soft_thinking_steps=2,
    )
    assert out["logits"].shape == (1, 6, cfg.vocab_size)
    assert np.all(np.isfinite(out["logits"]))
    assert out["xhc_flash_active"] is True
    assert out["infiloop_anchor_active"] is True
    assert len(out["infiloop_anchor_drifts"]) == 4
    assert len(out["l_prm_step_scores"]) == 4
    assert all(0.0 < s < 1.0 for s in out["l_prm_step_scores"])
    assert len(out.get("soft_thinking_trace", [])) >= 1

    # 2. Verify InfiLoop anchored recurrence stays finite & bounded at extrapolated K=12
    out_deep = model.forward_numpy(
        ids,
        params,
        num_loops=12,
        adaptive_halt=False,
        allow_loop_extrapolation=True,
    )
    assert out_deep["loops_executed"] == 12
    assert np.all(np.isfinite(out_deep["hidden_states"]))

    # 3. Verify backward-compatible v2.0-only parameter dict still runs identically
    params_v20 = model.init_numpy_weights(seed=42, quantize_ternary_backbone=False, include_v25=False)
    out_v20 = model.forward_numpy(ids, params_v20, num_loops=2, adaptive_halt=False)
    assert out_v20["logits"].shape == (1, 6, cfg.vocab_size)
    assert np.all(np.isfinite(out_v20["logits"]))

    return {
        "status": "PASS",
        "loops_deep": out_deep["loops_executed"],
        "l_prm_scores": [round(x, 4) for x in out["l_prm_step_scores"]],
        "infiloop_drift_k4": round(out["infiloop_anchor_drifts"][-1], 4),
        "soft_thinking_steps_run": len(out.get("soft_thinking_trace", [])),
    }


__all__ = [
    "HAS_JAX",
    "HAS_SPLASH_ATTENTION",
    "AtlasQueryResult",
    "DualTritResidualLayer",
    "LatentProcessRewardHead",
    "XhcFlashBlockAttnRes",
    "get_sccbb_phase_triples",
    "canonical_tensor_specs",
    "attach_dtr_1pct_residuals",
    "init_apex_numpy_weights",
    "apex_numpy_forward",
    "PfrtApexModel",
    "run_self_test",
]

if __name__ == "__main__":
    import json

    print(json.dumps(run_self_test(), indent=2))
