"""PFR-T-Apex-3B Core Python Package (v2.0).

Provides configuration, parameter & TPU v5e-1 HBM audits, frontier quantization ops
(FP32 absmean, KOTMS, E2M-ATQ, BITCOS, I2_S, BIT1, Q4/Q6_G256, FT-LMH, TerMA, ResidualQuant),
unified Pure-JAX + Pure-NumPy PFR-T-Apex model engine, and Stage 0 offline graft prep.

Maintainer: l4rp7
"""

from .config import (
    Apex3BConfig,
    TinyApexSmokeConfig,
    TrainingPreset,
    audit_tpu_v5e_hbm,
    count_parameters,
    estimate_pfrt_v2_footprint,
    get_training_preset,
)
from .model_jax import (
    HAS_JAX,
    HAS_SPLASH_ATTENTION,
    AtlasQueryResult,
    PfrtApexModel,
    apex_numpy_forward,
    canonical_tensor_specs,
    get_sccbb_phase_triples,
    init_apex_numpy_weights,
)
from .quant_ops import (
    bf16_u16_to_float32,
    build_ft_lmh_split,
    e2m_atq_init_np,
    float32_to_bf16_u16,
    fwht_last_axis,
    fwht_last_axis_jax,
    kotms_rotate_activations_np,
    kotms_rotate_weights_np,
    kotms_unrotate_weights_np,
    make_residual_quant_signs,
    pack_bit1_np,
    pack_bitcos_np,
    pack_f32_le,
    pack_i2s_np,
    pack_q4_g256_np,
    pack_q6_g256_np,
    residual_quant_decode_np,
    residual_quant_encode_np,
    residual_quant_ste_jax,
    terma_apply_jax,
    terma_make_delta_np,
    terma_merge_np,
    terma_verify_closure_np,
    ternarize_absmean_fp32_np,
    ternarize_absmean_fp32_ste_jax,
    unpack_bit1_np,
    unpack_bitcos_np,
    unpack_i2s_np,
    unpack_q4_g256_np,
    unpack_q6_g256_np,
    verify_pfrt_header_magic,
)
from .stage0_graft_prep import (
    HAS_HF_HUB,
    HAS_SAFETENSORS,
    collect_dual_pass_hessians,
    extract_top_k_sparse_bf16_logits,
    load_hf_nanbeige_weights,
    run_stage0_graft_prep,
)

__version__ = "2.0.0"
__author__ = "l4rp7"

__all__ = [
    "__version__",
    "__author__",
    # config
    "Apex3BConfig",
    "TinyApexSmokeConfig",
    "TrainingPreset",
    "get_training_preset",
    "count_parameters",
    "estimate_pfrt_v2_footprint",
    "audit_tpu_v5e_hbm",
    # quant_ops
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
    # model_jax
    "HAS_SPLASH_ATTENTION",
    "AtlasQueryResult",
    "get_sccbb_phase_triples",
    "canonical_tensor_specs",
    "init_apex_numpy_weights",
    "apex_numpy_forward",
    "PfrtApexModel",
    # stage0_graft_prep
    "HAS_SAFETENSORS",
    "HAS_HF_HUB",
    "load_hf_nanbeige_weights",
    "collect_dual_pass_hessians",
    "extract_top_k_sparse_bf16_logits",
    "run_stage0_graft_prep",
]
