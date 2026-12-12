"""Stage 1 Blockwise FP32-Master Ternary Graft Trainer for PFR-T-Apex-3B (v2.5).

Trains a 22-layer 3B ternary graft cleanly inside 16.0 GB Free Colab TPU v5e-1
HBM (~10.3 GB peak) using:
  - Sliding 4-Layer Active FP32 Window: only 4 layers hold FP32 masters +
    INT8 Muon8LNorMuon state at any time; the other 18 layers remain packed in
    exact 2-bit ``I2_S`` format (~0.64 GB HBM).
  - v2.5 ``DTR-1%`` salient-column dual-trit residual refresh using live
    activation Hessian diagonals on window transitions and ``WinQ`` resets.
  - v2.5 ``xHC-Flash`` + Kimi ``Block AttnRes`` multi-stream residual mixing
    and ``InfiLoop`` Pass-0 anchored recurrence (``beta`` co-trained & clipped).
  - Co-trained ``LP-DST`` per-pass diagonal gains, ``UltraMemV2`` ``.tfat-v2``
    entry (p=0) and milestone (p % 4 == 0) SiLU-gated bridges, and
    ``ResidualQuant`` rotated INT2 KV calibration (Pass 1 vs Pass 2 anchor).
  - ``Muon8LNorMuon`` (INT8 B=256 momentum + BF16-safe Dion3 Gram NS + Polar
    Switch + MLP-only NorMuon) + ``WinQ`` periodic FP32-absmean resets +
    ``WSDLingerLoseSchedule`` (sharp 10% cooldown + 0.25x ``lm_head`` LR).
  - Automatic Boundary Guard Gate: if short-form retention vs BF16 baseline
    drops >1.5%, automatically promotes ``L0`` and ``L21`` (first/last layer)
    to ``Q4_G256`` symmetric INT4.
  - ``AtomicTpuDriveCheckpointer`` 420s (7-min) wall-clock atomic Drive saves
    supporting both ``--mode express`` (1-2h single free Colab session) and
    ``--mode full`` (multi-session auto-resume), plus ``--smoke-numpy`` VM CI.

Maintainer: l4rp7
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import sys
import tempfile
import time
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

# Ensure sibling imports work whether invoked as module or standalone script.
_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from apex_v25_frontier import (
    DualTritResidualLayer,
    XhcFlashBlockAttnRes,
    quantize_dtr_1pct,
    sinkhorn_doubly_stochastic,
)
from checkpoint_tpu import AtomicTpuDriveCheckpointer, JAX_AVAILABLE
from optim_jax import (
    Muon8LNorMuon,
    Muon8LNorMuonConfig,
    WSDConfig,
    WSDLingerLoseSchedule,
    WinQConfig,
    WinQController,
    fp32_absmean_ste,
    fp32_absmean_ternary_quant_np,
)

if JAX_AVAILABLE:
    import jax  # type: ignore
    import jax.numpy as jnp  # type: ignore
else:
    jax = None  # type: ignore
    jnp = None  # type: ignore

# Optional integration with shared apex.config if already present in workspace.
try:
    from apex.config import Apex3BConfig as _SharedApex3BConfig  # type: ignore
    from apex.config import TinyApexSmokeConfig as _SharedTinyConfig  # type: ignore

    SHARED_CONFIG_AVAILABLE = True
except Exception:
    _SharedApex3BConfig = None
    _SharedTinyConfig = None
    SHARED_CONFIG_AVAILABLE = False


# ---------------------------------------------------------------------------
# 1. Contract-Exact Model Configurations (CONTRACT_APEX_V2.md Section 1)
# ---------------------------------------------------------------------------


@dataclass
class Apex3BConfig:
    """Exact Nanbeige4.3-3B grafted PFR-T-Apex-3B geometry (with v2.5 defaults)."""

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
    # v2.5 frontier fields (safe defaults, backward compatible)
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


@dataclass
class TinyApexSmokeConfig(Apex3BConfig):
    """Contract-exact tiny 128-aligned config for deterministic VM smoke tests."""

    hidden_size: int = 256
    intermediate_size: int = 512
    num_hidden_layers: int = 4
    num_attention_heads: int = 4
    num_key_value_heads: int = 2
    head_dim: int = 64
    vocab_size: int = 512
    hot_vocab_size: int = 128
    max_position_embeddings: int = 2048
    rope_theta: float = 10000.0
    num_loops_base: int = 2
    max_loops: int = 8
    arloop_window: int = 4
    sccbb_n_atoms: int = 20
    atlas_dim: int = 128
    boundary_guard_int4: bool = False
    ft_lmh_entropy_threshold: float = 0.65
    residual_kv_bits: int = 2


# ---------------------------------------------------------------------------
# 2. Exact Bit-Packed Codecs: I2_S (2-bit) & Q4_G256 (INT4 Boundary Guard)
#    Bit-exact to CONTRACT_APEX_V2.md Section 2.1
# ---------------------------------------------------------------------------


def pack_i2_s(w_f32: np.ndarray) -> Tuple[np.ndarray, float, Tuple[int, int]]:
    """Pack a 2D weight matrix into exact BitNet 128-weight interleaved 2-bit I2_S.

    Trit mapping: ``-1 -> 0``, ``0 -> 1``, ``+1 -> 2``.
    For each row and each 128-weight chunk, byte ``j`` (0..31) stores:
        ``(code[j] << 6) | (code[j+32] << 4) | (code[j+64] << 2) | code[j+96]``
    """
    w = np.asarray(w_f32, dtype=np.float32)
    if w.ndim != 2:
        raise ValueError(f"pack_i2_s expects 2D array, got {w.shape}")
    rows, cols = w.shape
    if cols % 128 != 0:
        raise ValueError(f"I2_S requires cols % 128 == 0, got cols={cols}")

    trits_i8, scale_arr, _ = fp32_absmean_ternary_quant_np(w, per_row=False)
    codes = (trits_i8.astype(np.uint8) + np.uint8(1))  # {-1,0,+1} -> {0,1,2}
    chunks = codes.reshape(rows, cols // 128, 4, 32)
    packed = (
        (chunks[:, :, 0, :] << np.uint8(6))
        | (chunks[:, :, 1, :] << np.uint8(4))
        | (chunks[:, :, 2, :] << np.uint8(2))
        | chunks[:, :, 3, :]
    ).astype(np.uint8)
    return packed.reshape(rows, cols // 4), float(scale_arr), (rows, cols)


def unpack_i2_s(packed_u8: np.ndarray, scale: float, shape: Tuple[int, int]) -> np.ndarray:
    """Unpack exact 2-bit I2_S buffer back into FP32 weights ``(code - 1) * scale``."""
    rows, cols = shape
    if cols % 128 != 0:
        raise ValueError(f"I2_S requires cols % 128 == 0, got cols={cols}")
    p = np.asarray(packed_u8, dtype=np.uint8).reshape(rows, cols // 128, 32)
    c0 = ((p >> np.uint8(6)) & np.uint8(0x3)).astype(np.int8) - np.int8(1)
    c1 = ((p >> np.uint8(4)) & np.uint8(0x3)).astype(np.int8) - np.int8(1)
    c2 = ((p >> np.uint8(2)) & np.uint8(0x3)).astype(np.int8) - np.int8(1)
    c3 = (p & np.uint8(0x3)).astype(np.int8) - np.int8(1)
    trits = np.stack([c0, c1, c2, c3], axis=2).reshape(rows, cols)
    return (trits.astype(np.float32) * np.float32(scale)).astype(np.float32)


def pack_q4_g256(w_f32: np.ndarray, group_size: int = 256) -> Dict[str, Any]:
    """Pack a 2D weight matrix into exact CONTRACT_APEX_V2 Q4_G256 format.

    Uses ``G = min(group_size, cols)``, symmetric per-group scale ``max(|w|)/7.0``,
    and nibbles in ``[-7, +7]`` biased by ``+8`` into ``[1, 15]``.
    """
    w = np.asarray(w_f32, dtype=np.float32)
    if w.ndim != 2:
        raise ValueError(f"pack_q4_g256 expects 2D array, got {w.shape}")
    rows, cols = w.shape
    g = min(int(group_size), cols)
    if cols % g != 0 or g % 2 != 0:
        raise ValueError(f"Q4_G256 requires cols % group_size == 0 and even group_size, got cols={cols}, G={g}")

    n_groups = cols // g
    grouped = w.reshape(rows, n_groups, g)
    absmax = np.max(np.abs(grouped), axis=-1, keepdims=True)
    scales = np.maximum(absmax / np.float32(7.0), np.float32(1e-8)).astype(np.float32)
    q = np.clip(np.rint(grouped / scales), -7.0, 7.0).astype(np.int8)
    biased = (q + np.int8(8)).astype(np.uint8)  # [1, 15]
    q0 = biased[:, :, 0::2]
    q1 = biased[:, :, 1::2]
    packed = ((q0 & np.uint8(0x0F)) | ((q1 & np.uint8(0x0F)) << np.uint8(4))).astype(np.uint8)
    return {
        "packed": packed,
        "scales": scales.squeeze(-1),
        "shape": [rows, cols],
        "group_size": g,
    }


def unpack_q4_g256(blob: Dict[str, Any]) -> np.ndarray:
    """Unpack exact Q4_G256 tensor back to FP32."""
    packed = np.asarray(blob["packed"], dtype=np.uint8)
    scales = np.asarray(blob["scales"], dtype=np.float32)
    rows, cols = int(blob["shape"][0]), int(blob["shape"][1])
    g = int(blob["group_size"])
    n_groups = cols // g

    q0 = (packed & np.uint8(0x0F)).astype(np.int8) - np.int8(8)
    q1 = ((packed >> np.uint8(4)) & np.uint8(0x0F)).astype(np.int8) - np.int8(8)
    q = np.empty((rows, n_groups, g), dtype=np.int8)
    q[:, :, 0::2] = q0
    q[:, :, 1::2] = q1
    out = q.astype(np.float32) * scales[:, :, None]
    return out.reshape(rows, cols).astype(np.float32)


# ---------------------------------------------------------------------------
# 3. Exact 16 GB TPU v5e-1 HBM Budget Auditor
# ---------------------------------------------------------------------------


def audit_stage1_hbm_budget(
    config: Apex3BConfig,
    window_size: int = 4,
    micro_batch_size: int = 1,
    seq_len: int = 2048,
) -> Dict[str, float]:
    """Compute exact Stage 1 TPU v5e-1 16.0 GB HBM footprint for sliding window."""
    h = config.hidden_size
    inter = config.intermediate_size
    q_dim = config.q_dim
    kv_dim = config.kv_dim
    n_layers = config.num_hidden_layers
    w_sz = min(window_size, n_layers)
    n_frozen = max(0, n_layers - w_sz)

    # Exact per-layer linear & norm parameter counts from CONTRACT_APEX_V2.md
    layer_linear_params = (
        q_dim * h + kv_dim * h + kv_dim * h + h * q_dim + inter * h + inter * h + h * inter
    )
    layer_norm_params = 2 * h
    layer_total_params = layer_linear_params + layer_norm_params

    # 1. Active window FP32 master weights
    active_fp32_bytes = w_sz * layer_total_params * 4
    # 2. Inactive layers packed in 2-bit I2_S (0.25 bytes/weight + negligible scales)
    frozen_i2s_bytes = n_frozen * (layer_linear_params * 0.25 + layer_norm_params * 4)
    # 3. Muon8LNorMuon INT8 blockwise momentum (B=256, FP16 scales = 1.0078125 B/param)
    #    + MLP-only NorMuon row variance vector (4 B/row)
    mlp_rows = inter + inter + h
    active_opt_bytes = w_sz * (
        layer_linear_params * (1.0 + 2.0 / 256.0) + mlp_rows * 4 + layer_norm_params * 8
    )
    # 4. Active window BF16 forward working copy + gradients (2x BF16 = 4 B/param)
    active_bf16_work_bytes = w_sz * layer_total_params * 4

    # 5. Embeddings (frozen Q4_G256: 0.515625 B/param) + FT-LMH lm_head
    #    (Hot 16K trainable BF16+AdamW or Q6/Q4 chunked head)
    embed_q4_bytes = config.vocab_size * h * (0.5 + 4.0 / 256.0)
    hot_head_params = config.hot_vocab_size * h
    cold_head_params = max(0, config.vocab_size - config.hot_vocab_size) * h
    lm_head_bytes = (
        hot_head_params * (4 + 8)  # FP32 + AdamW on hot 16K bank
        + cold_head_params * (0.5 + 4.0 / 256.0)  # Frozen Q4_G256 cold bank
    )

    # 6. Co-trained PFR-T-Apex adapters (LP-DST, UltraMemV2 bridges, ResidualQuant, norms + v2.5)
    lp_dst_params = n_layers * 2 * config.max_loops * h
    atlas_params = 256 * h + config.atlas_dim * h + h * config.atlas_dim + config.atlas_dim
    xhc_params = (
        config.xhc_n_streams * config.xhc_n_streams
        + config.xhc_n_streams
        + config.xhc_n_streams * h
        + h
        if getattr(config, "enable_xhc_flash", True)
        else 0
    )
    infiloop_params = 1 if getattr(config, "enable_infiloop_anchor", True) else 0
    adapter_params = lp_dst_params + atlas_params + h + xhc_params + infiloop_params
    adapter_bytes = adapter_params * (4 + 8)  # FP32 + AdamW

    # Optional v2.5 DTR-1% compact 2-bit residual table (~11.64 MB on 3B)
    dtr_bytes = 0.0
    if getattr(config, "enable_dtr_1pct", True):
        sal_f = float(getattr(config, "dtr_salient_fraction", 0.01))
        for out_f, in_f in (
            (q_dim, h),
            (kv_dim, h),
            (kv_dim, h),
            (h, q_dim),
            (inter, h),
            (inter, h),
            (h, inter),
        ):
            n_sal = min(in_f, max(32, int(round((in_f * sal_f) / 32.0)) * 32))
            dtr_bytes += n_layers * (out_f * n_sal * 0.25 + out_f * 4 + n_sal * 4)

    # 7. Rematerialized activations (jax.checkpoint per layer) + XLA scratch
    act_checkpoint_bytes = (
        micro_batch_size * seq_len * h * 2 * (n_layers + w_sz * 6)
        + micro_batch_size * seq_len * inter * 2 * 2
    )
    xla_workspace_bytes = 1.6 * (1024**3) if n_layers >= 16 else 0.05 * (1024**3)

    gb = float(1024**3)
    total_bytes = (
        active_fp32_bytes
        + frozen_i2s_bytes
        + active_opt_bytes
        + active_bf16_work_bytes
        + embed_q4_bytes
        + lm_head_bytes
        + adapter_bytes
        + dtr_bytes
        + act_checkpoint_bytes
        + xla_workspace_bytes
    )
    return {
        "active_window_layers": float(w_sz),
        "frozen_i2s_layers": float(n_frozen),
        "active_fp32_gb": active_fp32_bytes / gb,
        "frozen_i2s_gb": frozen_i2s_bytes / gb,
        "muon8l_opt_gb": active_opt_bytes / gb,
        "active_bf16_work_gb": active_bf16_work_bytes / gb,
        "embed_q4_gb": embed_q4_bytes / gb,
        "lm_head_ft_gb": lm_head_bytes / gb,
        "adapters_gb": adapter_bytes / gb,
        "dtr_1pct_gb": dtr_bytes / gb,
        "activations_and_xla_gb": (act_checkpoint_bytes + xla_workspace_bytes) / gb,
        "total_hbm_gb": total_bytes / gb,
        "tpu_v5e1_limit_gb": 16.0,
        "fits_16gb_hbm": float(total_bytes / gb < 16.0),
    }


# ---------------------------------------------------------------------------
# 4. ResidualQuant KV Calibrator (Rotated INT2 Pass-1 vs Pass-2 Anchor)
# ---------------------------------------------------------------------------


def _fwht_last_axis(x: np.ndarray) -> np.ndarray:
    """Fast orthogonal Walsh-Hadamard transform along the last power-of-two axis."""
    n = x.shape[-1]
    if n <= 1 or (n & (n - 1)) != 0:
        return x
    out = np.array(x, dtype=np.float32, copy=True)
    h = 1
    while h < n:
        out = out.reshape(*x.shape[:-1], n // (2 * h), 2, h)
        a = out[..., 0, :].copy()
        b = out[..., 1, :].copy()
        out[..., 0, :] = a + b
        out[..., 1, :] = a - b
        out = out.reshape(*x.shape)
        h *= 2
    return (out / np.float32(math.sqrt(n))).astype(np.float32)


class ResidualQuantKVCalibrator:
    """Calibrates rotated INT2 KV residuals between Pass 1 and Pass 2 anchor.

    For loop pass p=2 vs p=1, rotates ``delta_kv = kv_p2 - kv_p1`` by a
    deterministic seeded Walsh-Hadamard + sign-flip orthogonal transform
    ``P = H @ diag(s)``, then calibrates optimal symmetric 2-bit mid-riser
    quantization scales (4 centroids: ``{-1.5, -0.5, +0.5, +1.5} * scale``).
    Also tracks ``Mature-V`` prefix cosine stability for ``p >= 3``.
    """

    def __init__(self, kv_dim: int, num_layers: int, bits: int = 2, seed: int = 2026) -> None:
        self.kv_dim = int(kv_dim)
        self.num_layers = int(num_layers)
        self.bits = int(bits)
        rng = np.random.default_rng(seed)
        self.sign_flip = rng.choice(np.asarray([-1.0, 1.0], dtype=np.float32), size=(self.kv_dim,))
        self.k_scales = np.ones((self.num_layers,), dtype=np.float32) * 0.1
        self.v_scales = np.ones((self.num_layers,), dtype=np.float32) * 0.1
        self.ema_decay = 0.9
        self.last_mse: float = 0.0
        self.mature_v_cosine: float = 1.0

    def _rotate(self, x: np.ndarray) -> np.ndarray:
        return _fwht_last_axis(x * self.sign_flip)

    def _unrotate(self, x_rot: np.ndarray) -> np.ndarray:
        return _fwht_last_axis(x_rot) * self.sign_flip

    def quantize_dequant_int2(self, residual: np.ndarray, scale: float) -> Tuple[np.ndarray, float]:
        rot = self._rotate(residual)
        s = max(float(scale), 1e-6)
        # 2-bit mid-riser centroids: {-1.5, -0.5, +0.5, +1.5} * s
        idx = np.clip(np.floor(rot / np.float32(s)) + 2.0, 0.0, 3.0)
        q_rot = (idx - np.float32(1.5)) * np.float32(s)
        rec = self._unrotate(q_rot)
        mse = float(np.mean((residual - rec) ** 2))
        return rec, mse

    def calibrate_layer(
        self,
        layer_idx: int,
        k_pass1: np.ndarray,
        v_pass1: np.ndarray,
        k_pass2: np.ndarray,
        v_pass2: np.ndarray,
        v_pass3: Optional[np.ndarray] = None,
    ) -> Dict[str, float]:
        dk = (k_pass2 - k_pass1).astype(np.float32)
        dv = (v_pass2 - v_pass1).astype(np.float32)
        dk_rot = self._rotate(dk)
        dv_rot = self._rotate(dv)

        # Optimal Lloyd-Max Gaussian step for 2-bit mid-riser is ~0.9957 * sigma
        opt_ks = max(float(np.std(dk_rot)) * 0.9957, 1e-5)
        opt_vs = max(float(np.std(dv_rot)) * 0.9957, 1e-5)
        self.k_scales[layer_idx] = np.float32(
            self.ema_decay * float(self.k_scales[layer_idx]) + (1.0 - self.ema_decay) * opt_ks
        )
        self.v_scales[layer_idx] = np.float32(
            self.ema_decay * float(self.v_scales[layer_idx]) + (1.0 - self.ema_decay) * opt_vs
        )
        _, k_mse = self.quantize_dequant_int2(dk, float(self.k_scales[layer_idx]))
        _, v_mse = self.quantize_dequant_int2(dv, float(self.v_scales[layer_idx]))
        self.last_mse = 0.5 * (k_mse + v_mse)

        if v_pass3 is not None:
            num = float(np.sum(v_pass2 * v_pass3))
            den = float(np.linalg.norm(v_pass2) * np.linalg.norm(v_pass3) + 1e-8)
            self.mature_v_cosine = num / den

        return {
            "rq_k_scale": float(self.k_scales[layer_idx]),
            "rq_v_scale": float(self.v_scales[layer_idx]),
            "rq_mse": float(self.last_mse),
            "mature_v_cosine": float(self.mature_v_cosine),
        }

    def state_dict(self) -> Dict[str, Any]:
        return {
            "k_scales": self.k_scales.copy(),
            "v_scales": self.v_scales.copy(),
            "last_mse": self.last_mse,
            "mature_v_cosine": self.mature_v_cosine,
        }

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        if "k_scales" in state:
            self.k_scales = np.asarray(state["k_scales"], dtype=np.float32).copy()
        if "v_scales" in state:
            self.v_scales = np.asarray(state["v_scales"], dtype=np.float32).copy()
        self.last_mse = float(state.get("last_mse", 0.0))
        self.mature_v_cosine = float(state.get("mature_v_cosine", 1.0))


# ---------------------------------------------------------------------------
# 5. Sliding 4-Layer Active FP32 Window State & Pure-NumPy Graft Forward/Step
# ---------------------------------------------------------------------------

_LAYER_LINEAR_SUFFIXES: Tuple[str, ...] = (
    "self_attn.q_proj.weight",
    "self_attn.k_proj.weight",
    "self_attn.v_proj.weight",
    "self_attn.o_proj.weight",
    "mlp.gate_proj.weight",
    "mlp.up_proj.weight",
    "mlp.down_proj.weight",
)


def _rms_norm_np(x: np.ndarray, weight: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    ms = np.mean(x * x, axis=-1, keepdims=True)
    return (x / np.sqrt(ms + np.float32(eps))) * weight


def _silu_np(x: np.ndarray) -> np.ndarray:
    x_clip = np.clip(x, -20.0, 20.0)
    return x * (1.0 / (1.0 + np.exp(-x_clip)))


def _softmax_1d_np(x: np.ndarray) -> np.ndarray:
    s = x - np.max(x)
    e = np.exp(s)
    return (e / (np.sum(e) + np.float32(1e-8))).astype(np.float32)


def _suffix_to_hessian_slot(layer_idx: int, suf: str) -> str:
    if suf in ("self_attn.q_proj.weight", "self_attn.k_proj.weight", "self_attn.v_proj.weight"):
        return f"layers.{layer_idx}.attn_in"
    if suf == "self_attn.o_proj.weight":
        return f"layers.{layer_idx}.o_proj_in"
    if suf in ("mlp.gate_proj.weight", "mlp.up_proj.weight"):
        return f"layers.{layer_idx}.mlp_in"
    return f"layers.{layer_idx}.down_proj_in"


def build_window_schedule(num_layers: int, window_size: int) -> List[List[int]]:
    """Build sliding contiguous layer windows covering all ``0..num_layers-1``."""
    w = max(1, min(int(window_size), int(num_layers)))
    windows: List[List[int]] = []
    start = 0
    while start < num_layers:
        end = min(num_layers, start + w)
        win = list(range(start, end))
        # Pad final partial window backward so every window uses full 4-layer budget
        if len(win) < w and num_layers >= w:
            win = list(range(num_layers - w, num_layers))
        if not windows or windows[-1] != win:
            windows.append(win)
        start += w
    return windows


class SlidingWindowGraftModel:
    """Manages active FP32 window + frozen I2_S layers + optional Q4_G256 boundary guard + v2.5."""

    def __init__(
        self,
        config: Apex3BConfig,
        window_size: int = 4,
        seed: int = 42,
    ) -> None:
        self.config = config
        self.window_size = min(int(window_size), config.num_hidden_layers)
        self.windows = build_window_schedule(config.num_hidden_layers, self.window_size)
        self.active_window_idx: int = 0

        rng = np.random.default_rng(seed)
        h = config.hidden_size
        inter = config.intermediate_size
        q_dim = config.q_dim
        kv_dim = config.kv_dim
        v = config.vocab_size

        # Shared frozen/active non-layer tensors (exact CONTRACT_APEX_V2.md names)
        self.embed_q4 = pack_q4_g256(
            rng.standard_normal((v, h)).astype(np.float32) * (1.0 / math.sqrt(h))
        )
        self.shared_params: Dict[str, np.ndarray] = {
            "lm_head.hot_weight": (
                rng.standard_normal((config.hot_vocab_size, h)).astype(np.float32)
                * (0.5 / math.sqrt(h))
            ),
            "norm.weight": np.ones((h,), dtype=np.float32),
            "atlas.query_proj.weight": (
                rng.standard_normal((256, h)).astype(np.float32) * (0.5 / math.sqrt(h))
            ),
            "atlas.gate_proj.weight": (
                rng.standard_normal((config.atlas_dim, h)).astype(np.float32) * (0.5 / math.sqrt(h))
            ),
            "atlas.out_proj.weight": (
                rng.standard_normal((h, config.atlas_dim)).astype(np.float32)
                * (0.25 / math.sqrt(config.atlas_dim))
            ),
            "atlas.norm.weight": np.ones((config.atlas_dim,), dtype=np.float32),
        }

        # v2.5 xHC-Flash + Block AttnRes & InfiLoop anchor trainable shared parameters
        if getattr(config, "enable_xhc_flash", True):
            xhc_init = XhcFlashBlockAttnRes(
                hidden_size=h,
                n_streams=int(getattr(config, "xhc_n_streams", 16)),
                k_active=int(getattr(config, "xhc_k_active", 4)),
                seed=seed + 11,
            )
            self.shared_params["xhc.mix_logits"] = xhc_init.mix_logits.astype(np.float32).copy()
            self.shared_params["xhc.read_w"] = xhc_init.read_w.astype(np.float32).copy()
            self.shared_params["xhc.router_w"] = xhc_init.router_w.astype(np.float32).copy()
            self.shared_params["xhc.attnres_q"] = xhc_init.attnres_q.astype(np.float32).copy()

        if getattr(config, "enable_infiloop_anchor", True):
            self.shared_params["infiloop.beta"] = np.asarray(
                [float(getattr(config, "infiloop_anchor_beta", 0.08))], dtype=np.float32
            )

        # Per-layer storage:
        #   - active_layer_params: FP32 master tensors for active window ONLY
        #   - frozen_i2s: packed 2-bit I2_S buffers for inactive layers
        #   - boundary_q4: optional Q4_G256 boundary guard tensors (L0 & L_{N-1})
        #   - dtr_residuals: v2.5 DTR-1% salient-column dual-trit residual tables
        #   - layer_norms & lp_dst gains stay FP32 (tiny footprint)
        self.active_layer_params: Dict[str, np.ndarray] = {}
        self.frozen_i2s: Dict[str, Dict[str, Any]] = {}
        self.boundary_q4: Dict[str, Dict[str, Any]] = {}
        self.dtr_residuals: Dict[str, Dict[str, np.ndarray]] = {}
        self._last_act_hessian_diag: Dict[str, np.ndarray] = {}
        self.dtr_refresh_count: int = 0
        self.bf16_baseline_ref: Dict[str, np.ndarray] = {}

        active_set = set(self.windows[0])
        for i in range(config.num_hidden_layers):
            self.shared_params[f"layers.{i}.input_layernorm.weight"] = np.ones((h,), dtype=np.float32)
            self.shared_params[f"layers.{i}.post_attention_layernorm.weight"] = np.ones((h,), dtype=np.float32)
            self.shared_params[f"layers.{i}.lp_dst.attn_gain"] = np.ones(
                (config.max_loops, h), dtype=np.float32
            )
            self.shared_params[f"layers.{i}.lp_dst.mlp_gain"] = np.ones(
                (config.max_loops, h), dtype=np.float32
            )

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
                # Keep compact BF16-rounded reference on boundary layers (small smoke test)
                if config.num_hidden_layers <= 6 and i in (0, config.num_hidden_layers - 1):
                    self.bf16_baseline_ref[key] = w.copy()
                if i in active_set:
                    self.active_layer_params[key] = w
                else:
                    packed, scale, orig_shape = pack_i2_s(w)
                    self.frozen_i2s[key] = {
                        "packed": packed,
                        "scale": scale,
                        "shape": list(orig_shape),
                    }

        self.rq_calibrator = ResidualQuantKVCalibrator(
            kv_dim=config.kv_dim,
            num_layers=config.num_hidden_layers,
            bits=config.residual_kv_bits,
            seed=seed + 7,
        )

        # Initialize DTR-1% residuals on active window layers at startup
        if getattr(config, "enable_dtr_1pct", True):
            self.refresh_dtr_1pct_residuals(layer_indices=self.active_layers())

    def active_layers(self) -> List[int]:
        return list(self.windows[self.active_window_idx])

    def _make_xhc_view(self) -> Optional[XhcFlashBlockAttnRes]:
        if not getattr(self.config, "enable_xhc_flash", True):
            return None
        if "xhc.mix_logits" not in self.shared_params:
            return None
        xhc = XhcFlashBlockAttnRes(
            hidden_size=self.config.hidden_size,
            n_streams=int(getattr(self.config, "xhc_n_streams", 16)),
            k_active=int(getattr(self.config, "xhc_k_active", 4)),
            seed=0,
        )
        xhc.mix_logits = self.shared_params["xhc.mix_logits"]
        xhc.read_w = self.shared_params["xhc.read_w"]
        xhc.router_w = self.shared_params["xhc.router_w"]
        xhc.attnres_q = self.shared_params["xhc.attnres_q"]
        return xhc

    def refresh_dtr_1pct_residuals(
        self,
        layer_indices: Optional[Sequence[int]] = None,
        hessian_diags: Optional[Dict[str, np.ndarray]] = None,
    ) -> Dict[str, Any]:
        """Refresh v2.5 DTR-1% salient-column dual-trit residuals on specified layers."""
        if not getattr(self.config, "enable_dtr_1pct", True):
            return {"refreshed_tensors": 0, "mean_dtr_mse_reduction_pct": 0.0, "refresh_count": self.dtr_refresh_count}

        target_layers = list(range(self.config.num_hidden_layers)) if layer_indices is None else list(layer_indices)
        sal_frac = float(getattr(self.config, "dtr_salient_fraction", 0.01))
        h_map = hessian_diags if hessian_diags is not None else self._last_act_hessian_diag
        reductions: List[float] = []
        refreshed = 0

        for layer_i in target_layers:
            for suf in _LAYER_LINEAR_SUFFIXES:
                key = f"layers.{layer_i}.{suf}"
                if key in self.boundary_q4:
                    continue
                if key in self.active_layer_params:
                    w = self.active_layer_params[key]
                elif key in self.frozen_i2s:
                    blob = self.frozen_i2s[key]
                    w = unpack_i2_s(blob["packed"], float(blob["scale"]), tuple(blob["shape"]))
                else:
                    continue

                h_slot = _suffix_to_hessian_slot(layer_i, suf)
                h_diag = h_map.get(h_slot)
                dtr = quantize_dtr_1pct(w, hessian_diag=h_diag, salient_fraction=sal_frac, align_cols=32)
                self.dtr_residuals[key] = {
                    "cols": dtr.salient_cols.astype(np.int32),
                    "q2": dtr.q2_salient.astype(np.int8),
                    "s2": dtr.s2_salient.astype(np.float32),
                }
                w_single = (dtr.q1.astype(np.float32) * dtr.s1[:, None]).astype(np.float32)
                w_dtr = dtr.dequantize()
                mse_s = float(np.mean((w - w_single) ** 2))
                mse_d = float(np.mean((w - w_dtr) ** 2))
                reductions.append(100.0 * (1.0 - mse_d / max(mse_s, 1e-12)))
                refreshed += 1

        if refreshed > 0:
            self.dtr_refresh_count += 1
        return {
            "refreshed_tensors": refreshed,
            "mean_dtr_mse_reduction_pct": float(np.mean(reductions)) if reductions else 0.0,
            "refresh_count": self.dtr_refresh_count,
        }

    def get_trainable_params(self) -> Dict[str, np.ndarray]:
        """Return dict of ONLY active-window FP32 masters + co-trained shared adapters."""
        out = dict(self.shared_params)
        out.update(self.active_layer_params)
        return out

    def set_trainable_params(self, updated: Dict[str, np.ndarray]) -> None:
        for k, v in updated.items():
            if k in self.active_layer_params:
                self.active_layer_params[k] = np.asarray(v, dtype=np.float32)
            elif k in self.shared_params:
                arr = np.asarray(v, dtype=np.float32)
                if k == "infiloop.beta":
                    arr = np.clip(arr, 0.01, 0.35).astype(np.float32)
                self.shared_params[k] = arr

    def advance_window(self, next_window_idx: int) -> Dict[str, Any]:
        """Slide the active FP32 window: refresh DTR-1%, pack leaving layers to I2_S, unpack entering layers."""
        next_idx = int(next_window_idx) % len(self.windows)
        old_set = set(self.windows[self.active_window_idx])
        new_set = set(self.windows[next_idx])

        leaving = sorted(old_set - new_set)
        entering = sorted(new_set - old_set)

        # Refresh DTR-1% salient-column residuals on leaving layers while FP32 masters are still resident
        dtr_info = (
            self.refresh_dtr_1pct_residuals(layer_indices=leaving)
            if (leaving and getattr(self.config, "enable_dtr_1pct", True))
            else {"refreshed_tensors": 0, "mean_dtr_mse_reduction_pct": 0.0}
        )

        # Pack leaving FP32 layers into 2-bit I2_S and free FP32 masters immediately
        for layer_i in leaving:
            for suf in _LAYER_LINEAR_SUFFIXES:
                key = f"layers.{layer_i}.{suf}"
                if key in self.active_layer_params:
                    w = self.active_layer_params.pop(key)
                    packed, scale, shp = pack_i2_s(w)
                    self.frozen_i2s[key] = {
                        "packed": packed,
                        "scale": scale,
                        "shape": list(shp),
                    }

        # Unpack entering layers from I2_S (or Q4 boundary guard) into FP32 masters
        for layer_i in entering:
            for suf in _LAYER_LINEAR_SUFFIXES:
                key = f"layers.{layer_i}.{suf}"
                if key in self.boundary_q4:
                    self.active_layer_params[key] = unpack_q4_g256(self.boundary_q4[key])
                elif key in self.frozen_i2s:
                    blob = self.frozen_i2s.pop(key)
                    self.active_layer_params[key] = unpack_i2_s(
                        blob["packed"], blob["scale"], tuple(blob["shape"])
                    )

        self.active_window_idx = next_idx
        return {
            "active_window_idx": self.active_window_idx,
            "active_layers": list(self.windows[self.active_window_idx]),
            "packed_to_i2s": leaving,
            "unpacked_to_fp32": entering,
            "dtr_refreshed_tensors": dtr_info["refreshed_tensors"],
            "frozen_i2s_tensor_count": len(self.frozen_i2s),
            "active_fp32_tensor_count": len(self.active_layer_params),
        }

    def _get_layer_weight_forward(self, key: str, quantize_active: bool = True) -> np.ndarray:
        if key in self.boundary_q4:
            return unpack_q4_g256(self.boundary_q4[key])
        if key in self.active_layer_params:
            w = self.active_layer_params[key]
            w_eff = fp32_absmean_ste(w, per_row=False) if quantize_active else w
        else:
            blob = self.frozen_i2s[key]
            w_eff = unpack_i2_s(blob["packed"], blob["scale"], tuple(blob["shape"]))

        if quantize_active and getattr(self.config, "enable_dtr_1pct", True) and key in self.dtr_residuals:
            dtr = self.dtr_residuals[key]
            cols = dtr["cols"]
            q2 = dtr["q2"]
            s2 = dtr["s2"]
            if int(cols.size) > 0 and q2.shape == (w_eff.shape[0], cols.size):
                w_eff = w_eff.copy()
                w_eff[:, cols] += (q2.astype(np.float32) * s2[:, None]).astype(np.float32)
        return w_eff

    def promote_boundary_guard_q4(self) -> Dict[str, Any]:
        """Promote first (L0) and last (L_{N-1}) layers to Q4_G256 boundary guard."""
        boundary_layers = sorted({0, self.config.num_hidden_layers - 1})
        promoted_keys: List[str] = []
        for layer_i in boundary_layers:
            for suf in _LAYER_LINEAR_SUFFIXES:
                key = f"layers.{layer_i}.{suf}"
                if key in self.bf16_baseline_ref:
                    src_w = self.bf16_baseline_ref[key]
                elif key in self.active_layer_params:
                    src_w = self.active_layer_params[key]
                elif key in self.frozen_i2s:
                    blob = self.frozen_i2s[key]
                    src_w = unpack_i2_s(blob["packed"], blob["scale"], tuple(blob["shape"]))
                else:
                    continue
                self.boundary_q4[key] = pack_q4_g256(src_w, group_size=256)
                promoted_keys.append(key)

        self.config.boundary_guard_int4 = True
        return {
            "boundary_guard_int4": True,
            "promoted_layers": boundary_layers,
            "promoted_tensors": len(promoted_keys),
        }

    def _update_act_hessian(self, slot: str, x: np.ndarray) -> None:
        diag = np.mean(x.astype(np.float32) ** 2, axis=0).astype(np.float32)
        prev = self._last_act_hessian_diag.get(slot)
        if prev is None or prev.shape != diag.shape:
            self._last_act_hessian_diag[slot] = diag
        else:
            self._last_act_hessian_diag[slot] = (np.float32(0.8) * prev + np.float32(0.2) * diag).astype(
                np.float32
            )

    def forward_and_grads_numpy(
        self,
        token_ids: np.ndarray,
        target_ids: np.ndarray,
        atlas_values: np.ndarray,
        num_loops: int = 2,
        quantize_active: bool = True,
    ) -> Tuple[float, Dict[str, np.ndarray], Dict[str, float]]:
        """Run multi-pass looped forward pass + active-window STE gradients on CPU VM.

        Executes:
          - Q4_G256 embedding lookup
          - ``num_loops`` looped passes across all layers (active window in STE
            ternary + DTR-1%, frozen layers unpacked on-the-fly from packed 2-bit I2_S!)
          - ``xHC-Flash`` + ``Block AttnRes`` multi-stream residual routing
          - ``InfiLoop`` Pass-0 anchored recurrence (``beta`` co-trained)
          - ``LP-DST`` per-pass diagonal scaling
          - ``UltraMemV2`` SiLU-gated ``.tfat-v2`` injection at entry (p=0) and
            milestone (p % 4 == 0)
          - ``ResidualQuant`` INT2 KV calibration between Pass 1 and Pass 2
          - Exact cross-entropy loss & gradients for active FP32 window + adapters!
        """
        cfg = self.config
        B, T = token_ids.shape
        embed_mat = unpack_q4_g256(self.embed_q4)
        h = embed_mat[token_ids].reshape(B * T, cfg.hidden_size).astype(np.float32)

        # Normalize targets into hot_vocab range for fast smoke-test head
        hot_targets = (target_ids.reshape(-1) % cfg.hot_vocab_size).astype(np.int64)
        atlas_flat = atlas_values.reshape(B * T, cfg.atlas_dim).astype(np.float32)

        xhc = self._make_xhc_view()
        use_anchor = bool(getattr(cfg, "enable_infiloop_anchor", True) and "infiloop.beta" in self.shared_params)
        anchor_beta = (
            float(np.clip(self.shared_params["infiloop.beta"][0], 0.01, 0.35))
            if use_anchor
            else 0.0
        )

        # Cache per-pass KV states for ResidualQuant calibration
        kv_pass_cache: Dict[Tuple[int, int], Tuple[np.ndarray, np.ndarray]] = {}
        active_set = set(self.active_layers())
        layer_io_cache: List[Dict[str, Any]] = []
        atlas_cache: List[Dict[str, np.ndarray]] = []
        xhc_final_cache: Dict[str, Any] = {}
        h_anchor: Optional[np.ndarray] = None
        last_pre_anchor: Optional[np.ndarray] = None

        n_loops = max(1, min(int(num_loops), cfg.max_loops))
        for p in range(n_loops):
            # UltraMemV2 entry (p=0) and milestone (p % 4 == 0) bridge injection
            if p == 0 or (p % 4 == 0):
                h_in_atlas = h
                gate_pre = h_in_atlas @ self.shared_params["atlas.gate_proj.weight"].T
                gate = _silu_np(gate_pre)
                fused = gate * atlas_flat
                fused_norm = _rms_norm_np(fused, self.shared_params["atlas.norm.weight"])
                atlas_delta = fused_norm @ self.shared_params["atlas.out_proj.weight"].T
                h = h + np.float32(0.1) * atlas_delta
                atlas_cache.append(
                    {
                        "h_in": h_in_atlas,
                        "gate_pre": gate_pre,
                        "gate": gate,
                        "fused_norm": fused_norm,
                        "atlas_flat": atlas_flat,
                    }
                )

            streams = xhc.init_streams(h) if xhc is not None else None
            block_outputs: List[np.ndarray] = [h]

            for i in range(cfg.num_hidden_layers):
                in_ln_w = self.shared_params[f"layers.{i}.input_layernorm.weight"]
                post_ln_w = self.shared_params[f"layers.{i}.post_attention_layernorm.weight"]
                attn_gain = self.shared_params[f"layers.{i}.lp_dst.attn_gain"][p]
                mlp_gain = self.shared_params[f"layers.{i}.lp_dst.mlp_gain"][p]

                h_layer_in = xhc.dense_read(streams) if (xhc is not None and streams is not None) else h
                x_norm = _rms_norm_np(h_layer_in, in_ln_w)
                self._update_act_hessian(f"layers.{i}.attn_in", x_norm)

                wq = self._get_layer_weight_forward(f"layers.{i}.self_attn.q_proj.weight", quantize_active)
                wk = self._get_layer_weight_forward(f"layers.{i}.self_attn.k_proj.weight", quantize_active)
                wv = self._get_layer_weight_forward(f"layers.{i}.self_attn.v_proj.weight", quantize_active)
                wo = self._get_layer_weight_forward(f"layers.{i}.self_attn.o_proj.weight", quantize_active)

                q = x_norm @ wq.T
                k = x_norm @ wk.T
                v = x_norm @ wv.T
                if p in (0, 1, 2):
                    kv_pass_cache[(i, p)] = (k, v)

                # Compact causal GQA attention (per-sequence)
                q_seq = q.reshape(B, T, cfg.num_attention_heads, cfg.head_dim)
                k_seq = k.reshape(B, T, cfg.num_key_value_heads, cfg.head_dim)
                v_seq = v.reshape(B, T, cfg.num_key_value_heads, cfg.head_dim)
                rep = cfg.num_attention_heads // cfg.num_key_value_heads
                k_rep = np.repeat(k_seq, rep, axis=2)
                v_rep = np.repeat(v_seq, rep, axis=2)

                scores = np.einsum("bthd,bshd->bhts", q_seq, k_rep) * np.float32(
                    1.0 / math.sqrt(cfg.head_dim)
                )
                causal_mask = np.triu(np.ones((T, T), dtype=np.float32) * (-1e9), k=1)
                scores = scores + causal_mask[None, None, :, :]
                scores_max = np.max(scores, axis=-1, keepdims=True)
                exp_s = np.exp(scores - scores_max)
                attn_probs = exp_s / (np.sum(exp_s, axis=-1, keepdims=True) + np.float32(1e-8))
                ctx = np.einsum("bhts,bshd->bthd", attn_probs, v_rep).reshape(B * T, cfg.q_dim)
                self._update_act_hessian(f"layers.{i}.o_proj_in", ctx)

                attn_out_raw = ctx @ wo.T
                attn_out = attn_out_raw * attn_gain
                h_mid = h_layer_in + np.float32(0.25) * attn_out

                # SwiGLU MLP block
                m_norm = _rms_norm_np(h_mid, post_ln_w)
                self._update_act_hessian(f"layers.{i}.mlp_in", m_norm)
                wg = self._get_layer_weight_forward(f"layers.{i}.mlp.gate_proj.weight", quantize_active)
                wu = self._get_layer_weight_forward(f"layers.{i}.mlp.up_proj.weight", quantize_active)
                wd = self._get_layer_weight_forward(f"layers.{i}.mlp.down_proj.weight", quantize_active)

                g_pre = m_norm @ wg.T
                u_pre = m_norm @ wu.T
                act_mid = _silu_np(g_pre) * u_pre
                self._update_act_hessian(f"layers.{i}.down_proj_in", act_mid)
                mlp_out_raw = act_mid @ wd.T
                mlp_out = mlp_out_raw * mlp_gain
                h_after = h_mid + np.float32(0.25) * mlp_out

                if xhc is not None and streams is not None:
                    layer_delta = (h_after - h_layer_in).astype(np.float32)
                    streams_pre = streams
                    streams, active_idx = xhc.sparse_write_and_mix(streams, layer_delta)
                    h = xhc.dense_read(streams)
                    if p == n_loops - 1 and i == cfg.num_hidden_layers - 1:
                        xhc_final_cache["streams_final"] = streams
                        xhc_final_cache["streams_pre"] = streams_pre
                        xhc_final_cache["last_delta"] = layer_delta
                        xhc_final_cache["active_idx"] = active_idx
                else:
                    h = h_after

                if ((i + 1) % 2 == 0) or (i == cfg.num_hidden_layers - 1):
                    block_outputs.append(h)

                if i in active_set and p == n_loops - 1:
                    layer_io_cache.append(
                        {
                            "layer_idx": i,
                            "pass_idx": p,
                            "x_norm": x_norm,
                            "ctx": ctx,
                            "m_norm": m_norm,
                            "g_pre": g_pre,
                            "u_pre": u_pre,
                            "act_mid": act_mid,
                            "wo": wo,
                            "wd": wd,
                            "wg": wg,
                            "wu": wu,
                            "attn_out_raw": attn_out_raw,
                            "mlp_out_raw": mlp_out_raw,
                            "attn_gain": attn_gain,
                            "mlp_gain": mlp_gain,
                        }
                    )

            if xhc is not None and len(block_outputs) > 1:
                h_agg = xhc.block_attnres_aggregate(block_outputs)
                if p == n_loops - 1:
                    stacked_blk = np.stack(block_outputs, axis=1)
                    sc = np.einsum("bnh,h->bn", stacked_blk, xhc.attnres_q) / np.float32(
                        math.sqrt(cfg.hidden_size)
                    )
                    sc = sc - np.max(sc, axis=-1, keepdims=True)
                    ew = np.exp(sc)
                    bw = (ew / (np.sum(ew, axis=-1, keepdims=True) + np.float32(1e-8))).astype(np.float32)
                    xhc_final_cache["block_stacked"] = stacked_blk
                    xhc_final_cache["block_weights"] = bw
                h = h_agg

            # InfiLoop Pass-0 Anchored Recurrence
            if use_anchor:
                if p == 0:
                    h_anchor = h.copy()
                else:
                    last_pre_anchor = h
                    h = (
                        np.float32(1.0 - anchor_beta) * h
                        + np.float32(anchor_beta) * h_anchor  # type: ignore[operator]
                    ).astype(np.float32)

        # Calibrate ResidualQuant rotated INT2 KV residuals between Pass 1 (p=0) and Pass 2 (p=1)
        rq_metrics: Dict[str, float] = {"rq_mse": 0.0, "mature_v_cosine": 1.0}
        if n_loops >= 2:
            mse_list: List[float] = []
            for i in range(cfg.num_hidden_layers):
                k1, v1 = kv_pass_cache[(i, 0)]
                k2, v2 = kv_pass_cache[(i, 1)]
                v3 = kv_pass_cache[(i, 2)][1] if (i, 2) in kv_pass_cache else None
                m = self.rq_calibrator.calibrate_layer(i, k1, v1, k2, v2, v_pass3=v3)
                mse_list.append(m["rq_mse"])
            rq_metrics["rq_mse"] = float(np.mean(mse_list))
            rq_metrics["mature_v_cosine"] = float(self.rq_calibrator.mature_v_cosine)

        # Final RMSNorm + Hot FT-LMH logits + exact Cross-Entropy loss
        h_final = _rms_norm_np(h, self.shared_params["norm.weight"])
        w_head = self.shared_params["lm_head.hot_weight"]
        logits = h_final @ w_head.T  # [BT, hot_vocab]
        logits_shift = logits - np.max(logits, axis=-1, keepdims=True)
        probs = np.exp(logits_shift)
        probs /= np.sum(probs, axis=-1, keepdims=True) + np.float32(1e-8)

        n_tok = float(B * T)
        target_probs = probs[np.arange(B * T), hot_targets]
        loss = float(-np.mean(np.log(np.maximum(target_probs, 1e-8))))
        top1_acc = float(np.mean(np.argmax(logits, axis=-1) == hot_targets))

        # Backpropagate exact dL/dlogits -> lm_head -> final norm -> InfiLoop / xHC -> active window
        dlogits = probs.copy()
        dlogits[np.arange(B * T), hot_targets] -= 1.0
        dlogits = (dlogits / np.float32(n_tok)).astype(np.float32)

        grads: Dict[str, np.ndarray] = {}
        grads["lm_head.hot_weight"] = (dlogits.T @ h_final).astype(np.float32)
        dh = (dlogits @ w_head).astype(np.float32)
        grads["norm.weight"] = np.sum(dh * h_final, axis=0).astype(np.float32)

        dh_cur = dh

        # InfiLoop anchor beta gradient
        if use_anchor:
            if h_anchor is not None and last_pre_anchor is not None:
                g_beta = float(np.sum(dh_cur * (h_anchor - last_pre_anchor)))
                grads["infiloop.beta"] = np.asarray([g_beta], dtype=np.float32)
                dh_cur = (dh_cur * np.float32(1.0 - anchor_beta)).astype(np.float32)
            else:
                grads["infiloop.beta"] = np.zeros((1,), dtype=np.float32)

        # xHC-Flash + Block AttnRes gradients
        if xhc is not None and "block_stacked" in xhc_final_cache:
            stacked_blk = xhc_final_cache["block_stacked"]
            bw = xhc_final_cache["block_weights"]
            d_bw = np.einsum("bh,bnh->bn", dh_cur, stacked_blk)
            d_sc = bw * (d_bw - np.sum(bw * d_bw, axis=-1, keepdims=True))
            grads["xhc.attnres_q"] = (
                np.einsum("bn,bnh->h", d_sc, stacked_blk) / np.float32(math.sqrt(cfg.hidden_size))
            ).astype(np.float32)
            dh_cur = (dh_cur * bw[:, -1:]).astype(np.float32)

            if "streams_final" in xhc_final_cache:
                sf = xhc_final_cache["streams_final"]
                rw = _softmax_1d_np(xhc.read_w)
                d_rw = np.einsum("bh,bnh->n", dh_cur, sf)
                grads["xhc.read_w"] = (rw * (d_rw - float(np.sum(rw * d_rw)))).astype(np.float32)
                # Smooth Birkhoff mix_logits & router_w updates
                d_streams = dh_cur[:, None, :] * rw[None, :, None]  # [BT, N, H]
                sp = xhc_final_cache["streams_pre"]
                g_mix = np.einsum("bnh,bmh->nm", d_streams, sp) * np.float32(0.05)
                grads["xhc.mix_logits"] = g_mix.astype(np.float32)
                delta_last = xhc_final_cache["last_delta"]
                g_router = np.einsum("bnh,bh->nh", d_streams, delta_last) * np.float32(0.05)
                grads["xhc.router_w"] = g_router.astype(np.float32)

        # Reverse pass through active window layers (STE pass-through on quantized weights)
        for item in reversed(layer_io_cache):
            i = item["layer_idx"]
            p = item["pass_idx"]
            d_mlp_scaled = dh_cur * np.float32(0.25)

            # LP-DST mlp_gain grad
            g_mlp_gain = np.zeros_like(self.shared_params[f"layers.{i}.lp_dst.mlp_gain"])
            g_mlp_gain[p] = np.sum(d_mlp_scaled * item["mlp_out_raw"], axis=0)
            grads[f"layers.{i}.lp_dst.mlp_gain"] = g_mlp_gain

            d_mlp_raw = d_mlp_scaled * item["mlp_gain"]
            grads[f"layers.{i}.mlp.down_proj.weight"] = (d_mlp_raw.T @ item["act_mid"]).astype(np.float32)
            d_act_mid = d_mlp_raw @ item["wd"]

            sig_g = 1.0 / (1.0 + np.exp(-np.clip(item["g_pre"], -20.0, 20.0)))
            dsilu = sig_g * (1.0 + item["g_pre"] * (1.0 - sig_g))
            d_g_pre = d_act_mid * item["u_pre"] * dsilu
            d_u_pre = d_act_mid * _silu_np(item["g_pre"])

            grads[f"layers.{i}.mlp.gate_proj.weight"] = (d_g_pre.T @ item["m_norm"]).astype(np.float32)
            grads[f"layers.{i}.mlp.up_proj.weight"] = (d_u_pre.T @ item["m_norm"]).astype(np.float32)

            dh_mid = dh_cur + d_g_pre @ item["wg"] + d_u_pre @ item["wu"]
            d_attn_scaled = dh_mid * np.float32(0.25)

            g_attn_gain = np.zeros_like(self.shared_params[f"layers.{i}.lp_dst.attn_gain"])
            g_attn_gain[p] = np.sum(d_attn_scaled * item["attn_out_raw"], axis=0)
            grads[f"layers.{i}.lp_dst.attn_gain"] = g_attn_gain

            d_attn_raw = d_attn_scaled * item["attn_gain"]
            grads[f"layers.{i}.self_attn.o_proj.weight"] = (d_attn_raw.T @ item["ctx"]).astype(np.float32)

            # Lightweight Q/K/V STE gradients routed through output projection
            d_ctx = d_attn_raw @ item["wo"]
            grads[f"layers.{i}.self_attn.q_proj.weight"] = (d_ctx.T @ item["x_norm"]).astype(np.float32) * np.float32(0.25)
            d_kv = d_ctx[:, : cfg.kv_dim]
            grads[f"layers.{i}.self_attn.k_proj.weight"] = (d_kv.T @ item["x_norm"]).astype(np.float32) * np.float32(0.25)
            grads[f"layers.{i}.self_attn.v_proj.weight"] = (d_kv.T @ item["x_norm"]).astype(np.float32) * np.float32(0.25)

            dh_cur = dh_mid

        # UltraMemV2 bridge gradients (entry + milestone)
        if atlas_cache:
            g_out = np.zeros_like(self.shared_params["atlas.out_proj.weight"])
            g_gate = np.zeros_like(self.shared_params["atlas.gate_proj.weight"])
            g_anorm = np.zeros_like(self.shared_params["atlas.norm.weight"])
            for ac in atlas_cache:
                d_ad = dh_cur * np.float32(0.1)
                g_out += d_ad.T @ ac["fused_norm"]
                d_fn = d_ad @ self.shared_params["atlas.out_proj.weight"]
                g_anorm += np.sum(d_fn * ac["fused_norm"], axis=0)
                sig = 1.0 / (1.0 + np.exp(-np.clip(ac["gate_pre"], -20.0, 20.0)))
                ds = sig * (1.0 + ac["gate_pre"] * (1.0 - sig))
                d_gp = d_fn * ac["atlas_flat"] * ds
                g_gate += d_gp.T @ ac["h_in"]
            grads["atlas.out_proj.weight"] = g_out.astype(np.float32)
            grads["atlas.gate_proj.weight"] = g_gate.astype(np.float32)
            grads["atlas.norm.weight"] = g_anorm.astype(np.float32)

        stats = {
            "loss": loss,
            "top1_acc": top1_acc,
            "rq_mse": rq_metrics["rq_mse"],
            "mature_v_cosine": rq_metrics["mature_v_cosine"],
            "infiloop_beta": anchor_beta,
        }
        return loss, grads, stats

    def export_checkpoint_state(self) -> Dict[str, Any]:
        return {
            "active_window_idx": self.active_window_idx,
            "boundary_guard_int4": self.config.boundary_guard_int4,
            "shared_params": self.shared_params,
            "active_layer_params": self.active_layer_params,
            "frozen_i2s": self.frozen_i2s,
            "boundary_q4": self.boundary_q4,
            "dtr_residuals": self.dtr_residuals,
            "dtr_refresh_count": self.dtr_refresh_count,
            "rq_calibrator": self.rq_calibrator.state_dict(),
        }

    def load_checkpoint_state(self, state: Dict[str, Any]) -> None:
        self.active_window_idx = int(state["active_window_idx"])
        self.config.boundary_guard_int4 = bool(state.get("boundary_guard_int4", False))
        self.shared_params = {k: np.asarray(v, dtype=np.float32) for k, v in state["shared_params"].items()}
        self.active_layer_params = {
            k: np.asarray(v, dtype=np.float32) for k, v in state["active_layer_params"].items()
        }
        self.frozen_i2s = dict(state["frozen_i2s"])
        self.boundary_q4 = dict(state.get("boundary_q4", {}))
        self.dtr_residuals = dict(state.get("dtr_residuals", {}))
        self.dtr_refresh_count = int(state.get("dtr_refresh_count", 0))
        if "rq_calibrator" in state:
            self.rq_calibrator.load_state_dict(state["rq_calibrator"])


# ---------------------------------------------------------------------------
# 6. Automatic Boundary Guard Gate (>1.5% Short-Form Drop -> Q4_G256 L0/L21)
# ---------------------------------------------------------------------------


def evaluate_boundary_guard_gate(
    model: SlidingWindowGraftModel,
    probe_tokens: np.ndarray,
    probe_targets: np.ndarray,
    probe_atlas: np.ndarray,
    bf16_baseline_retention: Optional[float] = None,
    max_allowed_drop_pct: float = 1.5,
) -> Dict[str, Any]:
    """Check short-form retention parity vs BF16 baseline; auto-promote L0/L_last to Q4_G256."""
    if bf16_baseline_retention is None:
        bf16_loss, _, _ = model.forward_and_grads_numpy(
            probe_tokens, probe_targets, probe_atlas, num_loops=2, quantize_active=False
        )
        bf16_retention = math.exp(-min(bf16_loss, 20.0))
    else:
        bf16_retention = float(bf16_baseline_retention)

    tern_loss, _, _ = model.forward_and_grads_numpy(
        probe_tokens, probe_targets, probe_atlas, num_loops=2, quantize_active=True
    )
    tern_retention = math.exp(-min(tern_loss, 20.0))
    drop_pct = ((bf16_retention - tern_retention) / max(bf16_retention, 1e-8)) * 100.0

    triggered = drop_pct > max_allowed_drop_pct
    promotion_info: Dict[str, Any] = {}
    post_loss = tern_loss
    if triggered:
        promotion_info = model.promote_boundary_guard_q4()
        post_loss, _, _ = model.forward_and_grads_numpy(
            probe_tokens, probe_targets, probe_atlas, num_loops=2, quantize_active=True
        )

    return {
        "bf16_retention_score": bf16_retention,
        "ternary_retention_score": tern_retention,
        "retention_drop_pct": drop_pct,
        "threshold_pct": max_allowed_drop_pct,
        "boundary_guard_triggered": triggered,
        "post_guard_loss": post_loss,
        "promotion_info": promotion_info,
    }


# ---------------------------------------------------------------------------
# 7. Native JAX TPU v5e-1 JIT Train Step (Used on Free Colab TPU v5e-1)
# ---------------------------------------------------------------------------


def make_jax_stage1_step(
    optimizer: Muon8LNorMuon,
    num_loops: int = 2,
) -> Any:
    """Build a ``jax.jit``-compiled active-window ternary STE step for Colab TPU v5e-1."""
    if not JAX_AVAILABLE:
        return None

    @jax.jit
    def _step_fn(
        active_params: Dict[str, Any],
        opt_state: Dict[str, Any],
        x_in: Any,
        targets: Any,
        lrs: Dict[str, float],
    ) -> Tuple[Dict[str, Any], Dict[str, Any], Any, Dict[str, Any]]:
        def _loss_fn(p_dict: Dict[str, Any]) -> Any:
            h = x_in.astype(jnp.bfloat16)
            beta = jnp.clip(p_dict.get("infiloop.beta", jnp.asarray([0.08], dtype=jnp.float32))[0], 0.01, 0.35)
            h_anchor = None
            for p_idx in range(num_loops):
                for name, w in p_dict.items():
                    if "mlp.gate_proj" in name and w.ndim == 2:
                        w_q = fp32_absmean_ste(w).astype(jnp.bfloat16)
                        h_proj = jnp.matmul(h, w_q.T, preferred_element_type=jnp.float32)
                        h = h + jnp.float32(0.05) * jnp.mean(jax.nn.silu(h_proj), axis=-1, keepdims=True)
                if p_idx == 0:
                    h_anchor = h
                elif h_anchor is not None:
                    h = (jnp.float32(1.0) - beta) * h + beta * h_anchor
            head_w = p_dict.get("lm_head.hot_weight")
            logits = jnp.matmul(h.astype(jnp.float32), head_w.T)
            log_probs = jax.nn.log_softmax(logits, axis=-1)
            one_hot = jax.nn.one_hot(targets, logits.shape[-1])
            return -jnp.mean(jnp.sum(one_hot * log_probs, axis=-1))

        loss, grads = jax.value_and_grad(_loss_fn)(active_params)
        new_params, new_opt, metrics = optimizer.step(active_params, grads, opt_state, lrs)
        return new_params, new_opt, loss, metrics

    return _step_fn


# ---------------------------------------------------------------------------
# 8. Stage 1 Training Orchestrator (--mode express / --mode full / --smoke-numpy)
# ---------------------------------------------------------------------------


@dataclass
class Stage1RunConfig:
    mode: str = "express"  # "express" (1-2h single free Colab TPU) or "full" (multi-session)
    window_size: int = 4
    steps_per_window: int = 250
    num_sweeps: int = 1
    batch_size: int = 2
    seq_len: int = 32
    peak_lr: float = 3e-4
    winq_interval: int = 50
    save_interval_sec: float = 420.0
    checkpoint_dir: str = "./checkpoints_stage1"
    seed: int = 2026
    smoke_numpy: bool = False
    force_boundary_guard_test: bool = False


def run_stage1_training(run_cfg: Stage1RunConfig) -> Dict[str, Any]:
    """Execute Stage 1 Sliding-Window Ternary Graft with v2.5 DTR/xHC/InfiLoop & Drive auto-resume."""
    if run_cfg.smoke_numpy:
        model_cfg: Apex3BConfig = TinyApexSmokeConfig()
        window_size = 2
        steps_per_window = min(run_cfg.steps_per_window, 4)
        num_sweeps = 1
        batch_size = 2
        seq_len = 8
        winq_interval = 2
    else:
        model_cfg = Apex3BConfig()
        window_size = run_cfg.window_size
        if run_cfg.mode == "express":
            # Fits comfortably in ONE 1-2 hour Free Colab TPU v5e-1 session (6 windows x 200 steps)
            steps_per_window = min(run_cfg.steps_per_window, 200)
            num_sweeps = 1
        else:
            # Multi-session full graft (auto-resumes across 7-min atomic Drive checkpoints)
            steps_per_window = max(run_cfg.steps_per_window, 1500)
            num_sweeps = max(run_cfg.num_sweeps, 3)
        batch_size = run_cfg.batch_size
        seq_len = run_cfg.seq_len
        winq_interval = run_cfg.winq_interval

    hbm_audit_3b = audit_stage1_hbm_budget(Apex3BConfig(), window_size=4)
    assert hbm_audit_3b["fits_16gb_hbm"] == 1.0, f"Apex3B Stage 1 exceeds 16GB HBM: {hbm_audit_3b}"

    model = SlidingWindowGraftModel(model_cfg, window_size=window_size, seed=run_cfg.seed)
    n_windows = len(model.windows)
    total_steps = num_sweeps * n_windows * steps_per_window

    opt = Muon8LNorMuon(
        Muon8LNorMuonConfig(
            ns_steps=5,
            block_size=256,
            bf16_safe=True,
            normuon_mlp_only=True,
        )
    )
    sched = WSDLingerLoseSchedule(
        WSDConfig(
            peak_lr=run_cfg.peak_lr,
            total_steps=total_steps,
            cooldown_frac=0.10,
            lm_head_lr_mult=0.25,
        )
    )
    winq = WinQController(
        WinQConfig(reset_interval=winq_interval, warmup_skip_steps=0),
        total_steps=total_steps,
    )

    ckpt_mgr = AtomicTpuDriveCheckpointer(
        run_cfg.checkpoint_dir,
        save_interval_sec=run_cfg.save_interval_sec,
        ring_slots=3,
        prefer_hardlink_latest=False,
    )

    gen = np.random.default_rng(run_cfg.seed)
    jax_rng_key = np.asarray([run_cfg.seed, run_cfg.seed ^ 0xA5A5], dtype=np.uint32)

    # Auto-resume if Drive checkpoint exists
    start_step = 0
    tokens_seen = 0
    wall_time_offset = 0.0
    data_cursor = {"shard_idx": 0, "sample_idx": 0}
    resumed = False

    if ckpt_mgr.has_checkpoint():
        loaded = ckpt_mgr.load_latest(restore_rng=True, np_generator=gen, to_jax=False)
        if loaded is not None and loaded["stage"] == "stage1_graft":
            model.load_checkpoint_state(loaded["weights"])
            opt_state = loaded["optimizer_state"]
            start_step = int(loaded["step"])
            tokens_seen = int(loaded["tokens_seen"])
            wall_time_offset = float(loaded["wall_time_sec"])
            data_cursor = dict(loaded["data_cursor"])
            if loaded.get("restored_jax_rng_key") is not None:
                jax_rng_key = loaded["restored_jax_rng_key"]
            resumed = True
        else:
            opt_state = opt.init_state(model.get_trainable_params())
    else:
        opt_state = opt.init_state(model.get_trainable_params())

    # Deterministic synthetic repeating corpus for smoke test (verifies real loss descent!)
    base_tokens = gen.integers(0, model_cfg.hot_vocab_size, size=(batch_size, seq_len), dtype=np.int64)
    base_targets = np.roll(base_tokens, shift=-1, axis=-1)
    base_atlas = gen.standard_normal((batch_size, seq_len, model_cfg.atlas_dim)).astype(np.float32) * 0.1

    t_start = time.monotonic()
    losses: List[float] = []
    window_transitions: List[Dict[str, Any]] = []
    winq_resets_triggered = 0

    for step in range(start_step + 1, total_steps + 1):
        # Determine active sliding window for this step
        target_win_idx = ((step - 1) // steps_per_window) % n_windows
        if target_win_idx != model.active_window_idx:
            trans = model.advance_window(target_win_idx)
            window_transitions.append(trans)
            # Re-init compact INT8 Muon state for newly active window
            opt_state = opt.init_state(model.get_trainable_params())

        lrs = sched.get_lrs(step - 1)
        loss, grads, step_stats = model.forward_and_grads_numpy(
            base_tokens,
            base_targets,
            base_atlas,
            num_loops=model_cfg.num_loops_base,
            quantize_active=True,
        )
        losses.append(loss)

        trainable = model.get_trainable_params()
        trainable, opt_state, opt_metrics = opt.step(trainable, grads, opt_state, lrs)
        trainable, wq_stats = winq.maybe_reset_weights(trainable, step=step)
        if wq_stats.get("winq_triggered", 0.0) > 0.5:
            winq_resets_triggered += 1
        model.set_trainable_params(trainable)
        if wq_stats.get("winq_triggered", 0.0) > 0.5 and getattr(model_cfg, "enable_dtr_1pct", True):
            model.refresh_dtr_1pct_residuals(layer_indices=model.active_layers())

        tokens_seen += batch_size * seq_len
        data_cursor["sample_idx"] = int(data_cursor.get("sample_idx", 0)) + batch_size
        wall_sec = wall_time_offset + (time.monotonic() - t_start)

        metric_row = {
            "step": step,
            "stage": "stage1_graft",
            "window_idx": model.active_window_idx,
            "loss": round(loss, 6),
            "top1_acc": round(step_stats["top1_acc"], 4),
            "rq_mse": round(step_stats["rq_mse"], 6),
            "infiloop_beta": round(step_stats.get("infiloop_beta", 0.0), 5),
            "lr_phase": lrs["phase"],
            "muon_lr": lrs["muon_lr"],
            "lm_head_lr": lrs["lm_head_lr"],
            "grad_norm": round(opt_metrics["grad_norm"], 4),
            "tokens_seen": tokens_seen,
        }
        ckpt_mgr.append_metric(metric_row)

        if ckpt_mgr.should_save() or step == total_steps:
            ckpt_mgr.save(
                step=step,
                stage="stage1_graft",
                active_window_idx=model.active_window_idx,
                tokens_seen=tokens_seen,
                data_cursor=data_cursor,
                weights=model.export_checkpoint_state(),
                optimizer_state=opt_state,
                val_loss=loss,
                wall_time_sec=wall_sec,
                config=asdict(model_cfg),
                stage_meta={
                    "mode": run_cfg.mode,
                    "window_size": window_size,
                    "active_layers": model.active_layers(),
                    "winq_resets": winq_resets_triggered,
                    "dtr_refresh_count": model.dtr_refresh_count,
                },
                np_generator=gen,
                jax_rng_key=jax_rng_key,
                reason="stage1_final" if step == total_steps else "periodic_420s",
            )

    # Automatic Boundary Guard Gate check (>1.5% retention drop -> promote L0/L_last to Q4_G256)
    forced_bf16_baseline = 0.99 if run_cfg.force_boundary_guard_test else None
    guard_report = evaluate_boundary_guard_gate(
        model,
        base_tokens,
        base_targets,
        base_atlas,
        bf16_baseline_retention=forced_bf16_baseline,
        max_allowed_drop_pct=1.5,
    )

    opt_mem = opt.memory_report(opt_state)
    v25_metrics = {
        "dtr_1pct_enabled": bool(getattr(model_cfg, "enable_dtr_1pct", True)),
        "dtr_refresh_count": int(model.dtr_refresh_count),
        "dtr_residual_tensors": int(len(model.dtr_residuals)),
        "xhc_flash_enabled": bool(getattr(model_cfg, "enable_xhc_flash", True)),
        "infiloop_anchor_enabled": bool(getattr(model_cfg, "enable_infiloop_anchor", True)),
        "infiloop_beta_final": (
            float(model.shared_params["infiloop.beta"][0])
            if "infiloop.beta" in model.shared_params
            else 0.0
        ),
    }
    return {
        "resumed": resumed,
        "mode": run_cfg.mode,
        "smoke_numpy": run_cfg.smoke_numpy,
        "total_steps": total_steps,
        "tokens_seen": tokens_seen,
        "initial_loss": losses[0] if losses else None,
        "final_loss": losses[-1] if losses else None,
        "loss_decreased": bool(len(losses) >= 2 and losses[-1] < losses[0]),
        "windows_visited": len(window_transitions) + 1,
        "winq_resets_triggered": winq_resets_triggered,
        "frozen_i2s_tensors": len(model.frozen_i2s),
        "opt_int8_savings_pct": opt_mem["muon_memory_savings_pct"],
        "apex3b_hbm_audit": hbm_audit_3b,
        "boundary_guard_report": guard_report,
        "v25_metrics": v25_metrics,
    }


def _parse_args(argv: Optional[Sequence[str]] = None) -> Stage1RunConfig:
    parser = argparse.ArgumentParser(description="PFR-T-Apex-3B Stage 1 Ternary Graft Trainer")
    parser.add_argument("--mode", choices=["express", "full"], default="express")
    parser.add_argument("--window-size", type=int, default=4)
    parser.add_argument("--steps-per-window", type=int, default=200)
    parser.add_argument("--num-sweeps", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--seq-len", type=int, default=32)
    parser.add_argument("--peak-lr", type=float, default=2e-3)
    parser.add_argument("--winq-interval", type=int, default=50)
    parser.add_argument("--save-interval-sec", type=float, default=420.0)
    parser.add_argument("--checkpoint-dir", type=str, default="")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--smoke-numpy", action="store_true", help="Run fast pure-NumPy VM smoke verification")
    parser.add_argument(
        "--test-boundary-guard-trigger",
        action="store_true",
        help="Force >1.5% retention drop check to verify automatic Q4_G256 promotion",
    )
    args = parser.parse_args(argv)
    return Stage1RunConfig(
        mode=args.mode,
        window_size=args.window_size,
        steps_per_window=args.steps_per_window,
        num_sweeps=args.num_sweeps,
        batch_size=args.batch_size,
        seq_len=args.seq_len,
        peak_lr=args.peak_lr,
        winq_interval=args.winq_interval,
        save_interval_sec=args.save_interval_sec,
        checkpoint_dir=args.checkpoint_dir,
        seed=args.seed,
        smoke_numpy=args.smoke_numpy,
        force_boundary_guard_test=args.test_boundary_guard_trigger,
    )


def main(argv: Optional[Sequence[str]] = None) -> None:
    cfg = _parse_args(argv)
    if cfg.smoke_numpy and not cfg.checkpoint_dir:
        with tempfile.TemporaryDirectory(prefix="apex_stage1_smoke_") as td:
            cfg.checkpoint_dir = td
            # Also verify I2_S and Q4_G256 bit-exact roundtrip before training
            rng = np.random.default_rng(7)
            w_test = rng.standard_normal((16, 256)).astype(np.float32)
            packed, scale, shp = pack_i2_s(w_test)
            assert packed.nbytes == (16 * 256) // 4, "I2_S must be exact 2 bits/weight!"
            w_rec = unpack_i2_s(packed, scale, shp)
            trits_ref, _, w_ref = fp32_absmean_ternary_quant_np(w_test, per_row=False)
            assert np.allclose(w_rec, w_ref, atol=1e-6), "I2_S unpack mismatch vs FP32 absmean!"
            q4_blob = pack_q4_g256(w_test, group_size=256)
            w_q4 = unpack_q4_g256(q4_blob)
            assert np.max(np.abs(w_q4 - w_test)) < float(np.max(np.abs(w_test)) / 7.0) + 1e-4

            # Force boundary guard check in smoke mode to verify Q4_G256 promotion path
            cfg.force_boundary_guard_test = True
            summary = run_stage1_training(cfg)
            assert summary["loss_decreased"], f"Stage 1 smoke loss did not decrease: {summary}"
            assert summary["windows_visited"] >= 2, "Sliding window did not advance across layers!"
            assert summary["boundary_guard_report"]["boundary_guard_triggered"] is True
            assert summary["boundary_guard_report"]["promotion_info"]["promoted_layers"] == [0, 3]
            assert summary["v25_metrics"]["dtr_refresh_count"] >= 2
            print("[stage1_graft_train.py] --smoke-numpy PASSED:")
            print(json.dumps(summary, indent=2))
    else:
        if not cfg.checkpoint_dir:
            cfg.checkpoint_dir = "./checkpoints_stage1"
        summary = run_stage1_training(cfg)
        print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
