"""Configuration, parameter accounting, binary footprint, and TPU v5e-1 HBM audits
for PFR-T-Apex-3B (v2.0 + v2.5 frontier upgrades).

Maintainer: l4rp7
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any, Dict, Optional


@dataclass
class Apex3BConfig:
    """Exact geometry and runtime contract for PFR-T-Apex-3B (grafted from Nanbeige4.3-3B)."""

    arch: str = "pfrt_apex_v2"
    base_model_id: str = "Nanbeige/Nanbeige4.3-3B"

    # Core transformer geometry (all linear dims exact multiples of 128)
    hidden_size: int = 3072
    intermediate_size: int = 10752
    num_hidden_layers: int = 22
    num_attention_heads: int = 48
    num_key_value_heads: int = 8
    head_dim: int = 128

    # Untied vocabulary + FT-LMH frequency-tiered head
    vocab_size: int = 166144
    hot_vocab_size: int = 16384
    tie_word_embeddings: bool = False
    ft_lmh_entropy_threshold: float = 0.65

    # Context & positional encoding
    max_position_embeddings: int = 524288
    rope_theta: float = 120_000_000.0
    rms_norm_eps: float = 1e-6

    # Looped reasoning, depth attention, phase folding, Atlas & KV compression
    num_loops_base: int = 2
    max_loops: int = 16
    arloop_window: int = 4
    sccbb_n_atoms: int = 20
    atlas_dim: int = 512
    atlas_query_dim: int = 256
    atlas_milestone_stride: int = 4
    boundary_guard_int4: bool = False
    residual_kv_bits: int = 2

    # Loop dynamics & halting defaults
    loom_decay_init: float = 0.75
    tah2_halt_threshold: float = 0.50

    # Quantization block/group sizes
    bitcos_block_size: int = 128
    q4_group_size: int = 256
    q6_group_size: int = 256

    # v2.5 frontier upgrades (safe defaults; backward-compatible with v2.0 contracts)
    enable_dtr_1pct: bool = True
    dtr_salient_fraction: float = 0.01
    enable_xhc_flash: bool = True
    xhc_n_streams: int = 16
    xhc_k_active: int = 4
    enable_infiloop_anchor: bool = True
    infiloop_anchor_beta: float = 0.08
    enable_l_prm: bool = True
    l_prm_hidden: int = 160

    def __post_init__(self) -> None:
        if self.hidden_size % 128 != 0:
            raise ValueError(f"hidden_size ({self.hidden_size}) must be a multiple of 128")
        if self.intermediate_size % 128 != 0:
            raise ValueError(f"intermediate_size ({self.intermediate_size}) must be a multiple of 128")
        if self.q_dim % 128 != 0:
            raise ValueError(f"q_dim ({self.q_dim}) must be a multiple of 128")
        if self.kv_dim % 128 != 0:
            raise ValueError(f"kv_dim ({self.kv_dim}) must be a multiple of 128")
        if self.num_attention_heads % self.num_key_value_heads != 0:
            raise ValueError(
                f"num_attention_heads ({self.num_attention_heads}) must be divisible by "
                f"num_key_value_heads ({self.num_key_value_heads})"
            )
        if not (0 < self.hot_vocab_size < self.vocab_size):
            raise ValueError(
                f"hot_vocab_size ({self.hot_vocab_size}) must satisfy 0 < hot < vocab_size ({self.vocab_size})"
            )
        if not (1 <= self.num_loops_base <= self.max_loops):
            raise ValueError(
                f"num_loops_base ({self.num_loops_base}) must be in [1, max_loops={self.max_loops}]"
            )
        if self.sccbb_n_atoms < 3:
            raise ValueError("sccbb_n_atoms must be >= 3 for 3-atom combinatorial phases")
        if self.atlas_milestone_stride < 1:
            raise ValueError("atlas_milestone_stride must be >= 1")
        if not (0.0 < self.dtr_salient_fraction <= 0.5):
            raise ValueError(
                f"dtr_salient_fraction ({self.dtr_salient_fraction}) must be in (0.0, 0.5]"
            )
        if self.xhc_n_streams < 1 or not (1 <= self.xhc_k_active <= self.xhc_n_streams):
            raise ValueError(
                f"xhc_k_active ({self.xhc_k_active}) must be in [1, xhc_n_streams={self.xhc_n_streams}]"
            )
        if not (0.0 <= self.infiloop_anchor_beta <= 1.0):
            raise ValueError(
                f"infiloop_anchor_beta ({self.infiloop_anchor_beta}) must be in [0.0, 1.0]"
            )
        if self.l_prm_hidden < 1:
            raise ValueError(f"l_prm_hidden ({self.l_prm_hidden}) must be >= 1")

    @property
    def q_dim(self) -> int:
        return self.num_attention_heads * self.head_dim

    @property
    def kv_dim(self) -> int:
        return self.num_key_value_heads * self.head_dim

    @property
    def cold_vocab_size(self) -> int:
        return self.vocab_size - self.hot_vocab_size

    @property
    def gqa_ratio(self) -> int:
        return self.num_attention_heads // self.num_key_value_heads

    @property
    def sccbb_num_phases(self) -> int:
        return math.comb(self.sccbb_n_atoms, 3)

    def dtr_salient_cols_for_dim(self, in_features: int, align_cols: int = 32) -> int:
        n_sal = max(
            align_cols,
            int(math.ceil((in_features * self.dtr_salient_fraction) / float(align_cols))) * align_cols,
        )
        return min(n_sal, in_features)

    def group_size_for_cols(self, cols: int, target_group_size: int = 256) -> int:
        g = min(target_group_size, cols)
        if cols % g != 0:
            g = 128 if cols % 128 == 0 else cols
        return g

    def is_boundary_layer(self, layer_idx: int) -> bool:
        return layer_idx == 0 or layer_idx == (self.num_hidden_layers - 1)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Apex3BConfig":
        valid_fields = {f for f in cls.__dataclass_fields__}
        filtered = {k: v for k, v in data.items() if k in valid_fields}
        return cls(**filtered)


@dataclass
class TinyApexSmokeConfig(Apex3BConfig):
    """Deterministic fast VM & cross-language parity smoke configuration."""

    base_model_id: str = "synthetic/tiny-apex-smoke"
    hidden_size: int = 256
    intermediate_size: int = 512
    num_hidden_layers: int = 4
    num_attention_heads: int = 4
    num_key_value_heads: int = 2
    head_dim: int = 64
    vocab_size: int = 512
    hot_vocab_size: int = 128
    max_position_embeddings: int = 2048
    rope_theta: float = 10_000.0
    num_loops_base: int = 2
    max_loops: int = 8
    arloop_window: int = 4
    sccbb_n_atoms: int = 20
    atlas_dim: int = 128
    atlas_query_dim: int = 256
    boundary_guard_int4: bool = False
    ft_lmh_entropy_threshold: float = 0.65
    residual_kv_bits: int = 2


@dataclass(frozen=True)
class TrainingPreset:
    """Training hyperparameters for Free Colab TPU v5e-1 express vs full multi-session runs."""

    mode: str
    description: str
    seq_len: int
    micro_batch_size: int
    grad_accum_steps: int
    stage0_calib_batches: int
    stage0_top_k_logits: int
    stage1_steps: int
    stage2_steps: int
    stage3_steps: int
    max_train_loops: int
    loom_bptt_window: int
    learning_rate_stage1: float
    learning_rate_stage2: float
    learning_rate_stage3: float
    checkpoint_every_minutes: float
    estimated_tpu_v5e_hours: float
    single_colab_session_friendly: bool


def get_training_preset(mode: str = "express", is_smoke: bool = False) -> TrainingPreset:
    """Return 'express' (1-2h single Colab TPU v5e-1 session) or 'full' multi-session preset."""
    norm_mode = mode.strip().lower()
    if is_smoke:
        return TrainingPreset(
            mode=f"{norm_mode}_smoke",
            description="Local VM / fast CI smoke verification preset (TinyApexSmokeConfig)",
            seq_len=32,
            micro_batch_size=2,
            grad_accum_steps=1,
            stage0_calib_batches=2,
            stage0_top_k_logits=64,
            stage1_steps=4,
            stage2_steps=4,
            stage3_steps=4,
            max_train_loops=4,
            loom_bptt_window=2,
            learning_rate_stage1=2e-4,
            learning_rate_stage2=1e-4,
            learning_rate_stage3=5e-5,
            checkpoint_every_minutes=7.0,
            estimated_tpu_v5e_hours=0.01,
            single_colab_session_friendly=True,
        )

    if norm_mode == "express":
        return TrainingPreset(
            mode="express",
            description=(
                "Express single-session Free Colab TPU v5e-1 preset: completes "
                "Stage 0 + Stage 1 + Stage 2 + .pfrt v2 export in 1-2 hours."
            ),
            seq_len=1024,
            micro_batch_size=1,
            grad_accum_steps=8,
            stage0_calib_batches=32,
            stage0_top_k_logits=64,
            stage1_steps=450,
            stage2_steps=300,
            stage3_steps=150,
            max_train_loops=4,
            loom_bptt_window=2,
            learning_rate_stage1=1.5e-4,
            learning_rate_stage2=8.0e-5,
            learning_rate_stage3=4.0e-5,
            checkpoint_every_minutes=7.0,
            estimated_tpu_v5e_hours=1.5,
            single_colab_session_friendly=True,
        )

    if norm_mode == "full":
        return TrainingPreset(
            mode="full",
            description=(
                "Full multi-session auto-resuming TPU v5e-1 preset with 7-minute "
                "atomic Drive checkpoints across Stage 0-3 (K up to 16)."
            ),
            seq_len=2048,
            micro_batch_size=1,
            grad_accum_steps=16,
            stage0_calib_batches=256,
            stage0_top_k_logits=64,
            stage1_steps=4000,
            stage2_steps=3000,
            stage3_steps=2000,
            max_train_loops=16,
            loom_bptt_window=4,
            learning_rate_stage1=1.2e-4,
            learning_rate_stage2=6.0e-5,
            learning_rate_stage3=3.0e-5,
            checkpoint_every_minutes=7.0,
            estimated_tpu_v5e_hours=18.0,
            single_colab_session_friendly=False,
        )

    raise ValueError(f"Unsupported training mode {mode!r}; expected 'express' or 'full'")


def _compute_v25_param_and_byte_breakdown(
    cfg: Apex3BConfig,
    boundary_guard_int4: bool = False,
) -> Dict[str, Any]:
    """Exact parameter & byte accounting for v2.5 upgrades (DTR-1%, xHC-Flash, InfiLoop, L-PRM)."""
    h = cfg.hidden_size
    inter = cfg.intermediate_size
    q_dim = cfg.q_dim
    kv_dim = cfg.kv_dim
    layer_shapes = [
        (q_dim, h),
        (kv_dim, h),
        (kv_dim, h),
        (h, q_dim),
        (inter, h),
        (inter, h),
        (h, inter),
    ]

    dtr_q2_trits = 0
    dtr_s2_scales = 0
    dtr_col_indices = 0
    dtr_bytes_raw = 0
    dtr_bytes_aligned = 0
    if cfg.enable_dtr_1pct:
        for layer_idx in range(cfg.num_hidden_layers):
            if boundary_guard_int4 and cfg.is_boundary_layer(layer_idx):
                continue
            for out_f, in_f in layer_shapes:
                n_sal = cfg.dtr_salient_cols_for_dim(in_f, align_cols=32)
                dtr_q2_trits += out_f * n_sal
                dtr_s2_scales += out_f
                dtr_col_indices += n_sal
                # 2 bits per salient trit + 4 B per-row s2 + 2 B compact col idx (exact +11.64 MB on 3B)
                q2_b = (out_f * n_sal * 2) // 8
                s2_b = out_f * 4
                cols_b_compact = n_sal * 2
                cols_b_f32 = n_sal * 4
                dtr_bytes_raw += q2_b + s2_b + cols_b_compact
                dtr_bytes_aligned += _align64(q2_b) + _align64(s2_b) + _align64(cols_b_f32)

    xhc_params = 0
    xhc_bytes = 0
    if cfg.enable_xhc_flash:
        n_s = cfg.xhc_n_streams
        xhc_params = (n_s * n_s) + n_s + (n_s * h) + h
        xhc_bytes = (
            _align64(n_s * n_s * 4)
            + _align64(n_s * 4)
            + _align64(n_s * h * 4)
            + _align64(h * 4)
        )

    l_prm_params = 0
    l_prm_bytes = 0
    if cfg.enable_l_prm:
        hd = cfg.l_prm_hidden
        # w1: (hd, h + 4), b1: (hd,), w2: (1, hd), b2: (1,) -> 492,481 params (~492K) on 3B
        l_prm_params = hd * (h + 4) + hd + hd + 1
        l_prm_bytes = (
            _align64(hd * (h + 4) * 4)
            + _align64(hd * 4)
            + _align64(hd * 4)
            + _align64(4)
        )

    infiloop_params = 1 if cfg.enable_infiloop_anchor else 0
    infiloop_bytes = _align64(4) if cfg.enable_infiloop_anchor else 0

    dtr_params_total = dtr_q2_trits + dtr_s2_scales
    total_v25_params = dtr_params_total + xhc_params + l_prm_params + infiloop_params
    total_v25_bytes = dtr_bytes_aligned + xhc_bytes + l_prm_bytes + infiloop_bytes
    core_weights = cfg.num_hidden_layers * sum(r * c for r, c in layer_shapes)

    return {
        "enable_dtr_1pct": cfg.enable_dtr_1pct,
        "enable_xhc_flash": cfg.enable_xhc_flash,
        "enable_infiloop_anchor": cfg.enable_infiloop_anchor,
        "enable_l_prm": cfg.enable_l_prm,
        "dtr_1pct_q2_trits": dtr_q2_trits,
        "dtr_1pct_s2_scales": dtr_s2_scales,
        "dtr_1pct_col_indices": dtr_col_indices,
        "dtr_1pct_params": dtr_params_total,
        "dtr_1pct_bytes_compact": dtr_bytes_raw,
        "dtr_1pct_mb_compact": dtr_bytes_raw / 1e6,
        "dtr_1pct_bytes_pfrt_aligned": dtr_bytes_aligned,
        "dtr_1pct_mb_pfrt_aligned": dtr_bytes_aligned / 1e6,
        "dtr_1pct_extra_bpw": (dtr_bytes_raw * 8.0) / max(1, core_weights),
        "xhc_flash_params": xhc_params,
        "xhc_flash_bytes": xhc_bytes,
        "l_prm_params": l_prm_params,
        "l_prm_bytes": l_prm_bytes,
        "infiloop_anchor_params": infiloop_params,
        "infiloop_anchor_bytes": infiloop_bytes,
        "total_v25_params": total_v25_params,
        "total_v25_bytes": total_v25_bytes,
        "total_v25_mb": total_v25_bytes / 1e6,
    }


def count_parameters(cfg: Apex3BConfig, include_v25: bool = False) -> Dict[str, Any]:
    """Exact analytical parameter counter matching CONTRACT_APEX_V2.md + optional v2.5 breakdown."""
    h = cfg.hidden_size
    inter = cfg.intermediate_size
    q_dim = cfg.q_dim
    kv_dim = cfg.kv_dim
    n_layers = cfg.num_hidden_layers

    # Per physical transformer layer
    attn_per_layer = (q_dim * h) + (kv_dim * h) + (kv_dim * h) + (h * q_dim)
    mlp_per_layer = (inter * h) + (inter * h) + (h * inter)
    norms_per_layer = 2 * h
    linear_per_layer = attn_per_layer + mlp_per_layer
    total_per_layer = linear_per_layer + norms_per_layer

    transformer_linear_total = n_layers * linear_per_layer
    transformer_norms_total = n_layers * norms_per_layer
    transformer_layers_total = n_layers * total_per_layer

    # Untied embeddings & FT-LMH lm_head
    embed_tokens = cfg.vocab_size * h
    lm_head_hot = cfg.hot_vocab_size * h
    lm_head_cold = cfg.cold_vocab_size * h
    lm_head_total = lm_head_hot + lm_head_cold
    final_norm = h

    # Canonical .pfrt v2 PFR-T-Apex adapter tensors (Section 2.2)
    lp_dst_attn = n_layers * cfg.max_loops * h
    lp_dst_mlp = n_layers * cfg.max_loops * h
    sccbb_atoms = cfg.sccbb_n_atoms * h  # 1-bit packed on disk
    tah2_gate = (h + 4) + 1
    arloop_depth_q = (cfg.arloop_window + 1) * h
    clock_ode_lambda = n_layers
    atlas_query_proj = cfg.atlas_query_dim * h
    atlas_gate_proj = cfg.atlas_dim * h
    atlas_out_proj = h * cfg.atlas_dim
    atlas_norm = cfg.atlas_dim

    canonical_adapters = (
        lp_dst_attn
        + lp_dst_mlp
        + sccbb_atoms
        + tah2_gate
        + arloop_depth_q
        + clock_ode_lambda
        + atlas_query_proj
        + atlas_gate_proj
        + atlas_out_proj
        + atlas_norm
    )

    # Full milestone-unshared adapter envelope (~18.0M on 3B -> ~4.188B total neural params)
    n_milestones = max(1, (cfg.max_loops + cfg.atlas_milestone_stride - 1) // cfg.atlas_milestone_stride)
    milestone_bridge_envelope = (n_milestones - 1) * (
        atlas_query_proj + atlas_gate_proj + atlas_out_proj + atlas_norm
    )
    extended_adapters = canonical_adapters + milestone_bridge_envelope

    v25 = _compute_v25_param_and_byte_breakdown(cfg, boundary_guard_int4=cfg.boundary_guard_int4)
    v25_extra = int(v25["total_v25_params"]) if include_v25 else 0

    canonical_total = (
        transformer_layers_total + embed_tokens + lm_head_total + final_norm + canonical_adapters + v25_extra
    )
    extended_total = (
        transformer_layers_total + embed_tokens + lm_head_total + final_norm + extended_adapters + v25_extra
    )

    base_canonical = (
        transformer_layers_total + embed_tokens + lm_head_total + final_norm + canonical_adapters
    )
    base_extended = (
        transformer_layers_total + embed_tokens + lm_head_total + final_norm + extended_adapters
    )

    return {
        "attn_per_layer": attn_per_layer,
        "mlp_per_layer": mlp_per_layer,
        "norms_per_layer": norms_per_layer,
        "total_per_layer": total_per_layer,
        "transformer_linear_total": transformer_linear_total,
        "transformer_norms_total": transformer_norms_total,
        "transformer_layers_total": transformer_layers_total,
        "embed_tokens": embed_tokens,
        "lm_head_hot": lm_head_hot,
        "lm_head_cold": lm_head_cold,
        "lm_head_total": lm_head_total,
        "final_norm": final_norm,
        "canonical_adapters": canonical_adapters + v25_extra,
        "extended_adapters_with_milestones": extended_adapters + v25_extra,
        "total_canonical_params": canonical_total,
        "total_extended_params": extended_total,
        "total_canonical_billions": canonical_total / 1e9,
        "total_extended_billions": extended_total / 1e9,
        "include_v25": include_v25,
        "adapter_breakdown": {
            "lp_dst_attn_gain": lp_dst_attn,
            "lp_dst_mlp_gain": lp_dst_mlp,
            "sccbb_atoms_1bit": sccbb_atoms,
            "tah2_gate": tah2_gate,
            "arloop_depth_q": arloop_depth_q,
            "clock_ode_lambda": clock_ode_lambda,
            "atlas_bridge": atlas_query_proj + atlas_gate_proj + atlas_out_proj + atlas_norm,
        },
        "v25_breakdown": {
            "dtr_1pct_params": v25["dtr_1pct_params"],
            "xhc_flash_params": v25["xhc_flash_params"],
            "l_prm_params": v25["l_prm_params"],
            "infiloop_anchor_params": v25["infiloop_anchor_params"],
            "total_v25_params": v25["total_v25_params"],
            "total_canonical_with_v25_params": base_canonical + v25["total_v25_params"],
            "total_extended_with_v25_params": base_extended + v25["total_v25_params"],
            "total_extended_with_v25_billions": (base_extended + v25["total_v25_params"]) / 1e9,
        },
    }


compute_exact_param_counts = count_parameters


def _align64(n: int) -> int:
    return (n + 63) & ~63


def _bitcos_matrix_bytes(rows: int, cols: int, sparsity: float) -> int:
    """Exact expected byte size of a BITCOS-encoded [rows, cols] matrix."""
    n_blocks = cols // 128
    nnz_per_block = max(0.0, 128.0 * (1.0 - sparsity))
    avg_sign_bytes = (nnz_per_block / 8.0) + (0.4375 if nnz_per_block > 0 else 0.0)
    row_stream_bytes = int(math.ceil(rows * n_blocks * (16.0 + avg_sign_bytes)))
    header_bytes = (rows + 1) * 8 + rows * 4  # row_offsets[u64; rows+1] + row_scales[f32; rows]
    return header_bytes + row_stream_bytes


def _q4_matrix_bytes(rows: int, cols: int, group_size: int) -> int:
    g = min(group_size, cols)
    n_groups = cols // g
    return rows * n_groups * (4 + g // 2)


def _q6_matrix_bytes(rows: int, cols: int, group_size: int) -> int:
    g = min(group_size, cols)
    n_groups = cols // g
    return rows * n_groups * (4 + (g * 3) // 4)


def estimate_pfrt_v2_footprint(
    cfg: Apex3BConfig,
    sparsity: float = 0.515,
    boundary_guard_int4: Optional[bool] = None,
    include_v25: bool = False,
) -> Dict[str, Any]:
    """Exact .pfrt v2 binary disk footprint calculator (pure BITCOS vs boundary guard + v2.5 breakdown)."""
    use_guard = cfg.boundary_guard_int4 if boundary_guard_int4 is None else boundary_guard_int4
    h = cfg.hidden_size
    inter = cfg.intermediate_size
    q_dim = cfg.q_dim
    kv_dim = cfg.kv_dim

    layer_shapes = [
        (q_dim, h),
        (kv_dim, h),
        (kv_dim, h),
        (h, q_dim),
        (inter, h),
        (inter, h),
        (h, inter),
    ]

    transformer_bytes = 0
    bitcos_layers = 0
    q4_guard_layers = 0
    for layer_idx in range(cfg.num_hidden_layers):
        is_q4 = use_guard and cfg.is_boundary_layer(layer_idx)
        if is_q4:
            q4_guard_layers += 1
        else:
            bitcos_layers += 1
        for r, c in layer_shapes:
            if is_q4:
                raw = _q4_matrix_bytes(r, c, cfg.group_size_for_cols(c, cfg.q4_group_size))
            else:
                raw = _bitcos_matrix_bytes(r, c, sparsity)
            transformer_bytes += _align64(raw)

    embed_bytes = _align64(
        _q4_matrix_bytes(cfg.vocab_size, h, cfg.group_size_for_cols(h, cfg.q4_group_size))
    )
    lm_hot_bytes = _align64(
        _q6_matrix_bytes(cfg.hot_vocab_size, h, cfg.group_size_for_cols(h, cfg.q6_group_size))
    )
    lm_cold_bytes = _align64(
        _q4_matrix_bytes(cfg.cold_vocab_size, h, cfg.group_size_for_cols(h, cfg.q4_group_size))
    )
    lm_hot_ids_bytes = _align64(cfg.hot_vocab_size * 4)

    # F32 norms + adapters + BIT1 sccbb atoms
    pc = count_parameters(cfg, include_v25=False)
    f32_adapter_elems = (
        pc["transformer_norms_total"]
        + pc["final_norm"]
        + (pc["canonical_adapters"] - pc["adapter_breakdown"]["sccbb_atoms_1bit"])
    )
    f32_bytes = _align64(f32_adapter_elems * 4) + 64 * (2 * cfg.num_hidden_layers + 12)
    bit1_bytes = _align64((cfg.sccbb_n_atoms * h) // 8)

    header_bytes = _align64(16 + (16384 if cfg.num_hidden_layers >= 16 else 4096))

    v25 = _compute_v25_param_and_byte_breakdown(cfg, boundary_guard_int4=use_guard)
    v25_bytes_extra = int(v25["total_v25_bytes"]) if include_v25 else 0

    base_total_bytes = (
        header_bytes
        + transformer_bytes
        + embed_bytes
        + lm_hot_bytes
        + lm_cold_bytes
        + lm_hot_ids_bytes
        + f32_bytes
        + bit1_bytes
    )
    total_bytes = base_total_bytes + v25_bytes_extra
    total_bytes_with_v25 = base_total_bytes + int(v25["total_v25_bytes"])

    transformer_weights = pc["transformer_linear_total"]
    effective_backbone_bpw = (transformer_bytes * 8.0) / max(1, transformer_weights)
    effective_backbone_bpw_with_dtr = (
        (transformer_bytes + int(v25["dtr_1pct_bytes_pfrt_aligned"])) * 8.0
    ) / max(1, transformer_weights)

    return {
        "boundary_guard_int4": use_guard,
        "assumed_sparsity": sparsity,
        "include_v25": include_v25,
        "bitcos_layers": bitcos_layers,
        "q4_guard_layers": q4_guard_layers,
        "header_bytes": header_bytes,
        "transformer_bytes": transformer_bytes,
        "embed_tokens_bytes": embed_bytes,
        "lm_head_hot_q6_bytes": lm_hot_bytes,
        "lm_head_cold_q4_bytes": lm_cold_bytes,
        "lm_head_hot_ids_bytes": lm_hot_ids_bytes,
        "f32_norms_and_adapters_bytes": f32_bytes,
        "sccbb_bit1_bytes": bit1_bytes,
        "v25_extra_bytes": v25_bytes_extra,
        "total_bytes": total_bytes,
        "total_gb_decimal": total_bytes / 1e9,
        "total_gib_binary": total_bytes / (1024 ** 3),
        "effective_backbone_bpw": effective_backbone_bpw,
        "v25_breakdown": {
            "dtr_1pct_bytes_compact": v25["dtr_1pct_bytes_compact"],
            "dtr_1pct_mb_compact": v25["dtr_1pct_mb_compact"],
            "dtr_1pct_bytes_pfrt_aligned": v25["dtr_1pct_bytes_pfrt_aligned"],
            "dtr_1pct_mb_pfrt_aligned": v25["dtr_1pct_mb_pfrt_aligned"],
            "dtr_1pct_extra_bpw": v25["dtr_1pct_extra_bpw"],
            "xhc_flash_bytes": v25["xhc_flash_bytes"],
            "l_prm_bytes": v25["l_prm_bytes"],
            "l_prm_params": v25["l_prm_params"],
            "infiloop_anchor_bytes": v25["infiloop_anchor_bytes"],
            "total_v25_bytes": v25["total_v25_bytes"],
            "total_v25_mb": v25["total_v25_mb"],
            "total_bytes_with_v25": total_bytes_with_v25,
            "total_gb_decimal_with_v25": total_bytes_with_v25 / 1e9,
            "total_gib_binary_with_v25": total_bytes_with_v25 / (1024 ** 3),
            "effective_backbone_bpw_with_dtr": effective_backbone_bpw_with_dtr,
        },
    }


estimate_pfrt_v2_disk_bytes = estimate_pfrt_v2_footprint


def audit_tpu_v5e_hbm(
    cfg: Apex3BConfig,
    stage: str = "stage1",
    seq_len: int = 2048,
    micro_batch_size: int = 1,
    active_loops: Optional[int] = None,
    hbm_limit_gib: float = 16.0,
) -> Dict[str, Any]:
    """Exact 16.0 GiB TPU v5e-1 HBM budget auditor (Stage 1 ~10.3 GiB, Stage 2-3 ~10.9 GiB).

    Models the Free Colab TPU v5e-1 memory layout in binary GiB (1024^3 bytes):
    - Backbone linear weights in BF16 (2 B/param) with FP32 absmean STE on the fly.
    - Frozen quantized embed_tokens (Q4) & cold lm_head (Q4) + hot lm_head (Q6 in Stage 1,
      unfrozen BF16 + FP32 optimizer states in Stage 2-3).
    - Memory-efficient INT8 1st-moment + factored Adafactor 2nd-moment (~1.0 B/param) for
      backbone QAT + FP32 AdamW for PFR-T-Apex adapters (plus TerMA rank-16 & v2.5 heads in Stage 2-3).
    - Rematerialized (jax.checkpoint) activations + LOOM segmented truncated-BPTT window
      + ResidualQuant 2-bit loop KV + Mature-V zero-growth KV.
    """
    norm_stage = stage.strip().lower().replace("-", "_").replace(" ", "_")
    if norm_stage not in ("stage1", "stage2", "stage3", "stage2_3"):
        raise ValueError(f"Unsupported stage {stage!r}; expected 'stage1', 'stage2', 'stage3', or 'stage2_3'")

    is_stage23 = norm_stage in ("stage2", "stage3", "stage2_3")
    k_loops = active_loops if active_loops is not None else (cfg.max_loops if is_stage23 else cfg.num_loops_base)
    pc = count_parameters(cfg, include_v25=False)
    v25_bd = pc["v25_breakdown"]
    gib = float(1024 ** 3)

    # 1. Backbone linear weights in BF16 (2 bytes/param)
    backbone_bf16_bytes = pc["transformer_linear_total"] * 2

    # 2. Vocab tables in HBM: Q4 embed_tokens + FT-LMH (Q6 hot / Q4 cold)
    embed_q4_bytes = _q4_matrix_bytes(
        cfg.vocab_size, cfg.hidden_size, cfg.group_size_for_cols(cfg.hidden_size, cfg.q4_group_size)
    )
    lm_cold_q4_bytes = _q4_matrix_bytes(
        cfg.cold_vocab_size, cfg.hidden_size, cfg.group_size_for_cols(cfg.hidden_size, cfg.q4_group_size)
    )
    if is_stage23:
        # Unfreeze hot-16K lm_head in BF16 + FP32 master/Adafactor moments
        lm_hot_bytes = pc["lm_head_hot"] * 2
        lm_hot_opt_bytes = pc["lm_head_hot"] * 6  # FP32 shadow + BF16 grad + factored moments
    else:
        lm_hot_bytes = _q6_matrix_bytes(
            cfg.hot_vocab_size, cfg.hidden_size, cfg.group_size_for_cols(cfg.hidden_size, cfg.q6_group_size)
        )
        lm_hot_opt_bytes = 0

    # 3. Norms & PFR-T-Apex adapters (FP32 master + AdamW m/v = 12 bytes/param)
    #    In Stage 2-3, also budget rank-16 TerMA adapters across all 7 projections per layer
    per_layer_factor_elems = (
        (cfg.q_dim + cfg.hidden_size)
        + 2 * (cfg.kv_dim + cfg.hidden_size)
        + (cfg.hidden_size + cfg.q_dim)
        + 2 * (cfg.intermediate_size + cfg.hidden_size)
        + (cfg.hidden_size + cfg.intermediate_size)
    )
    terma_rank16_elems = (cfg.num_hidden_layers * per_layer_factor_elems * 16) if is_stage23 else 0
    v25_trainable_elems = (
        int(v25_bd["xhc_flash_params"])
        + int(v25_bd["infiloop_anchor_params"])
        + (int(v25_bd["l_prm_params"]) if is_stage23 else 0)
    )
    adapter_and_norm_elems = (
        pc["transformer_norms_total"]
        + pc["final_norm"]
        + pc["canonical_adapters"]
        + terma_rank16_elems
        + v25_trainable_elems
    )
    adapters_fp32_and_opt_bytes = adapter_and_norm_elems * 12

    # 4. Backbone optimizer state: 8-bit 1st moment (1 B/param) + factored Adafactor row/col (FP32)
    backbone_opt_bytes = pc["transformer_linear_total"] * 1 + (
        cfg.num_hidden_layers * per_layer_factor_elems * 4
    )

    # 5. Rematerialized activations (jax.checkpoint per layer) + Splash/chunked attn scratch
    ckpt_streams_bytes = micro_batch_size * seq_len * cfg.hidden_size * cfg.num_hidden_layers * 2
    active_layer_ws_bytes = micro_batch_size * seq_len * (
        cfg.q_dim + 2 * cfg.kv_dim + 3 * cfg.intermediate_size + 4 * cfg.hidden_size
    ) * 2
    splash_block = 256
    attn_scratch_bytes = micro_batch_size * cfg.num_attention_heads * seq_len * splash_block * 2

    # 6. Loop state: LOOM depth window (W=4) + ResidualQuant 2-bit Pass1 KV + Mature-V anchor
    if is_stage23:
        loom_window_bytes = micro_batch_size * seq_len * cfg.hidden_size * (cfg.arloop_window + 1) * 2
        kv_anchor_bytes = 2 * cfg.num_hidden_layers * micro_batch_size * seq_len * cfg.kv_dim * 2
        kv_resid_bytes = int(2 * cfg.num_hidden_layers * micro_batch_size * seq_len * cfg.kv_dim * 0.27)
        loom_bptt_extra = micro_batch_size * seq_len * cfg.hidden_size * min(cfg.arloop_window, k_loops) * 2
        loop_state_bytes = loom_window_bytes + kv_anchor_bytes + kv_resid_bytes + loom_bptt_extra
    else:
        kv_anchor_bytes = 2 * cfg.num_hidden_layers * micro_batch_size * seq_len * cfg.kv_dim * 2
        loop_state_bytes = kv_anchor_bytes

    activations_and_kv_bytes = (
        ckpt_streams_bytes + active_layer_ws_bytes + attn_scratch_bytes + loop_state_bytes
    )

    # 7. XLA compiler/runtime workspace headroom
    xla_overhead_bytes = int(0.28 * gib) if cfg.hidden_size >= 2048 else int(0.02 * gib)

    total_bytes = (
        backbone_bf16_bytes
        + embed_q4_bytes
        + lm_cold_q4_bytes
        + lm_hot_bytes
        + lm_hot_opt_bytes
        + adapters_fp32_and_opt_bytes
        + backbone_opt_bytes
        + activations_and_kv_bytes
        + xla_overhead_bytes
    )
    total_gib = total_bytes / gib
    headroom_gib = hbm_limit_gib - total_gib

    return {
        "stage": norm_stage,
        "seq_len": seq_len,
        "micro_batch_size": micro_batch_size,
        "active_loops": k_loops,
        "hbm_limit_gib": hbm_limit_gib,
        "breakdown_gib": {
            "backbone_bf16_weights": backbone_bf16_bytes / gib,
            "vocab_q4_q6_tables": (embed_q4_bytes + lm_cold_q4_bytes + lm_hot_bytes) / gib,
            "lm_hot_optimizer": lm_hot_opt_bytes / gib,
            "adapters_fp32_and_adamw": adapters_fp32_and_opt_bytes / gib,
            "backbone_int8_adafactor_opt": backbone_opt_bytes / gib,
            "activations_and_loop_kv": activations_and_kv_bytes / gib,
            "xla_runtime_overhead": xla_overhead_bytes / gib,
        },
        "total_gib": total_gib,
        "total_gb": total_bytes / 1e9,
        "headroom_gib": headroom_gib,
        "utilization_pct": (total_gib / hbm_limit_gib) * 100.0,
        "fits_tpu_v5e_16gb": total_gib < hbm_limit_gib,
    }


__all__ = [
    "Apex3BConfig",
    "TinyApexSmokeConfig",
    "TrainingPreset",
    "get_training_preset",
    "count_parameters",
    "compute_exact_param_counts",
    "estimate_pfrt_v2_footprint",
    "estimate_pfrt_v2_disk_bytes",
    "audit_tpu_v5e_hbm",
]
