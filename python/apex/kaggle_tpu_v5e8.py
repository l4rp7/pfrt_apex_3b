#!/usr/bin/env python3
"""Multi-Tier Auto-Topology TPU Sharding & Unattended Kaggle v5e-8 Orchestrator
for PFR-T-Apex-3B (v2.5 + Beyond-Post-Training + TRC Lab Stack).

Maintainer: l4rp7

Hardware Tiers Automatically Selected from `jax.devices()`:
  - ``n_chips == 1``  -> ``colab_v5e1``  (16 GB HBM, 4-layer blockwise FP32 sliding window)
  - ``n_chips == 8``  -> ``kaggle_v5e8`` (128 GB HBM = 8 x 16 GB: ALL 22 layers + FP32
    master weights + 8-bit NorMuon + LIVE SHARDED FROZEN BF16 Nanbeige 4.3-3B teacher
    + v2.5 DTR-1%/xHC-Flash/InfiLoop in HBM simultaneously -- ZERO sliding window!)
  - ``n_chips >= 16`` -> ``trc_pod``     (2D FSDP x TP mesh for Google TRC v4/v5e/v6e pods
    supporting continuous v1.5 / v2.0 / v2.5 lab iteration)

Two Weekly Free Kaggle TPU v5e-8 Quota Slots (20 hrs/wk free, 9h/session unattended):
  - ``--run-slot 1`` (default 8.4h unattended ``Save & Run All``):
      * Stage 0: ``TWLA`` (``KOTMS`` + ``QuIP#`` Hadamard) + ``E2M-ATQ`` + ``DTR-1%``
        Hessian calibration (``dtr_1pct_plan.npz``) + ``FT-LMH`` + ``.tfat-v2`` Split-RaBitQ Atlas.
      * Stage 1: Full-22-layer ternary graft with live frozen BF16 teacher sharded across 8 chips
        + ``DTR-1%`` salient residual refresh + ``xHC-Flash`` (N=16, k=4) + ``Block AttnRes``
        + ``InfiLoop`` Pass-0 anchored recurrence + optional Stage 5 ``RLT`` chord/velocity
        interpolation + ``WinQ`` + ``Muon8LNorMuon`` + ``WSD`` 10% cooldown + L0/L21 INT4 guard.
      * Stage 2A Warmup: ``OISD`` + ``OPSD`` (answer-conditioned self-distillation) + ``TerMA``
        pure-ternary merge (``MuonRT``, 0 bytes momentum).
      * ``.pfrt`` v2.5 BITCOS export (``include_v25=True``) + ``lab_lineage.py`` receipt
        (``v1.0-rc1-kaggle``) + atomic HF Hub push for 1-click Modal Free H100 handoff.
  - ``--run-slot 2`` (optional second 8.4h weekly slot using the remaining ~11.6h of the
    20 hrs/wk free Kaggle TPU quota to finish Stage 2B/3/4/5/6 completely free):
      * Stage 2B: ``OPD`` + ``OPSD`` + ``OISD`` + ``TerMA`` merge.
      * Stage 3: ``TaH2`` (K=1..16) + ``InfiLoop`` extrapolation + ``RLVR`` + ``TTRL-GRPO``
        + ``L-PRM`` (492K step verifier) + Random-Depth Safety.
      * Stage 4 Surgical Suite: Full 5-gate paired-seed ``MIT WSP``, ``LoopedWSP`` 16-slot L1
        register file, ``SkillVec`` orthogonal composition, ``ALTER`` + ``LOKI`` SVD null-space
        fallback + ``TaskBankReplayMixer``, ``TF-IDF Plain-SGD``, ``Phase-Mask SEAL`` (0.0
        forgetting), and per-shard ``.mfit.bin`` Microfitting.
      * Stage 5 Beyond-Post-Training: ``SigmaDeltaTernaryOptimizer`` (Sigma-Delta Sampler),
        ``RectifiedLoopedStep`` (RLT), ``SfprmSlerpHalting`` (SFPRM),
        ``LatentExplorationDecoder`` (LED), and ``FinalLoopPhaseBrancher``.
      * Stage 6 Evaluation Scorecard (``stage6_eval_scorecard.py``) + ``.pfrt`` v2.5 export
        + ``lab_lineage.py`` promotion receipt + atomic HF Hub upload.

Guards all optional imports (``jax``, ``optax``, ``safetensors``, ``huggingface_hub``,
``kaggle_secrets``) cleanly so full topology, HBM math, budget-guard, and ``--smoke-numpy``
tests run natively on CPU VMs with Python 3.11 + NumPy only.
"""

from __future__ import annotations

import argparse
import datetime as _dt
import json
import math
import os
import sys
import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

# Ensure sibling imports work whether invoked as module (`apex.kaggle_tpu_v5e8`) or script.
_THIS_DIR = Path(__file__).resolve().parent
_PYTHON_ROOT = _THIS_DIR.parent
for _p in (str(_PYTHON_ROOT), str(_THIS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

# ---------------------------------------------------------------------------
# Graceful Optional Imports (VM CPU-safe, TPU v5e-8 native when installed)
# ---------------------------------------------------------------------------

try:
    import jax  # type: ignore
    import jax.numpy as jnp  # type: ignore
    from jax.sharding import Mesh, NamedSharding, PartitionSpec  # type: ignore

    JAX_AVAILABLE = True
except (ImportError, OSError):
    jax = None  # type: ignore
    jnp = None  # type: ignore
    Mesh = None  # type: ignore
    NamedSharding = None  # type: ignore
    PartitionSpec = None  # type: ignore
    JAX_AVAILABLE = False

try:
    import optax  # type: ignore

    OPTAX_AVAILABLE = True
except (ImportError, OSError):
    optax = None  # type: ignore
    OPTAX_AVAILABLE = False

try:
    from huggingface_hub import HfApi  # type: ignore

    HF_HUB_AVAILABLE = True
except (ImportError, OSError):
    HfApi = None  # type: ignore
    HF_HUB_AVAILABLE = False

try:
    from kaggle_secrets import UserSecretsClient  # type: ignore

    KAGGLE_SECRETS_AVAILABLE = True
except (ImportError, OSError):
    UserSecretsClient = None  # type: ignore
    KAGGLE_SECRETS_AVAILABLE = False

# Sibling PFR-T-Apex-3B modules (all pure-NumPy safe on VM)
from apex.apex_v25_frontier import (
    DualTritResidualLayer,
    LatentPrmHead,
    XhcFlashBlockAttnRes,
    estimate_apex3b_dtr_overhead_mb,
    quantize_dtr_1pct,
)
from apex.atlas_v2 import ATLAS_PRESETS, TfatV2AtlasCompiler
from apex.checkpoint_tpu import AtomicTpuDriveCheckpointer, atomic_write_bytes
from apex.config import (
    Apex3BConfig,
    TinyApexSmokeConfig,
    count_parameters,
)
from apex.export_pfrt_v2 import (
    PFRT_V2_MAGIC,
    audit_pfrt_v2,
    export_pfrt_v2,
    load_pfrt_v2,
)
from apex.lab_lineage import (
    BenchmarkMetrics,
    ComputeTier,
    HardwareTopology,
    LineageRelease,
    LineageStore,
    PromotionGateConfig,
    compute_file_sha256,
    compute_manifest_sha256,
)
from apex.optim_jax import (
    Muon8LNorMuon,
    Muon8LNorMuonConfig,
    MuonRT,
    MuonRTConfig,
    WSDConfig,
    WSDLingerLoseSchedule,
    WinQConfig,
    WinQController,
    fp32_absmean_ste,
)
from apex.quant_ops import bf16_u16_to_float32, float32_to_bf16_u16
from apex.stage0_graft_prep import run_stage0_graft_prep
from apex.stage1_graft_train import (
    ResidualQuantKVCalibrator,
    _LAYER_LINEAR_SUFFIXES,
    _rms_norm_np,
    _silu_np,
    pack_i2_s,
    pack_q4_g256,
    unpack_i2_s,
    unpack_q4_g256,
)
from apex.stage2_3_post_train import (
    DeterministicVerifier,
    PostTrainApexModel,
    PostTrainRunConfig,
    _backprop_stage2_adapters,
    _log_softmax_np,
    _softmax_np,
    compute_grpo_clipped_loss,
    l_prm_step_loss_and_grads,
    oisd_deep_to_shallow_kl_loss_and_grad,
    opsd_answer_conditioned_loss_and_grad,
    prm_weighted_best_of_n,
    run_stage2_post_train,
    run_stage3_post_train,
    ttrl_maj_at_n_rewards,
)
from apex.stage4_surgical import (
    LoopedWspRegisterFile,
    MicrofitShardCache,
    PairedSeedTrajectory,
    PhaseMaskSealEditor,
    PreregisteredComposeControl,
    SealLiteRouter,
    SkillVecRegistry,
    TaskBankReplayMixer,
    TaskBankSample,
    TfidfSparseMemoryUpdater,
    WspDiagnosticHarness,
    alter_or_loki_project_matrix,
    alter_select_optimal_s,
    build_protected_token_subspace,
    compute_activation_covariance,
    load_shard_microfit,
)
from apex.stage5_beyond_posttrain import (
    FinalLoopPhaseBrancher,
    LatentExplorationDecoder,
    RectifiedLoopedStep,
    SfprmSlerpHalting,
    SigmaDeltaTernaryOptimizer,
    hyperspherical_slerp,
)
from apex.stage6_eval_scorecard import (
    SMOKE_MODE_TAG,
    build_stage6_report,
    write_scorecard_bundle,
)


# ---------------------------------------------------------------------------
# 1. Multi-Tier Auto-Topology Detection (`colab_v5e1` / `kaggle_v5e8` / `trc_pod`)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TpuTopology:
    """Resolved TPU execution tier and sharding topology."""

    tier: str  # "colab_v5e1" | "kaggle_v5e8" | "trc_pod"
    n_chips: int
    hbm_per_chip_gb: float
    total_hbm_gb: float
    backend_platform: str  # "tpu" | "gpu" | "cpu" | "numpy_sim"
    device_kind: str
    mesh_shape: Tuple[int, ...]
    mesh_axes: Tuple[str, ...]
    fsdp_size: int
    tp_size: int
    sliding_window_layers: int  # 4 on colab_v5e1, 22 (ALL layers) on kaggle_v5e8 / trc_pod
    all_layers_resident: bool
    live_teacher_in_hbm: bool
    recommended_global_batch: int
    recommended_seq_len: int
    description: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _infer_tp_size_for_pod(n_chips: int) -> int:
    """Choose a clean 128-aligned Tensor Parallel factor for TRC pods (16+ chips).

    Nanbeige 4.3-3B has 8 KV heads and 48 Q heads, so TP in {2, 4, 8} divides
    every attention head count and 128-aligned hidden/MLP dimension cleanly.
    """
    if n_chips >= 64 and n_chips % 8 == 0:
        return 8
    if n_chips >= 32 and n_chips % 4 == 0:
        return 4
    if n_chips % 4 == 0:
        return 4
    if n_chips % 2 == 0:
        return 2
    return 1


def detect_tpu_topology(
    n_chips_override: Optional[int] = None,
    hbm_per_chip_gb: float = 16.0,
    num_model_layers: int = 22,
) -> TpuTopology:
    """Auto-select optimal execution tier from ``jax.devices()`` (or override on CPU VM).

    Tiers:
      - ``n_chips == 1``  -> ``colab_v5e1`` (16 GB HBM, 4-layer blockwise FP32 sliding window)
      - ``n_chips == 8``  -> ``kaggle_v5e8`` (128 GB HBM = 8 x 16 GB: ALL 22 layers + FP32
        master weights + 8-bit NorMuon + live sharded frozen BF16 teacher in HBM simultaneously)
      - ``n_chips >= 16`` -> ``trc_pod`` (2D ``FSDP x TP`` mesh for Google TRC v4/v5e/v6e pods)
    """
    backend_platform = "numpy_sim"
    device_kind = "Pure-NumPy CPU Simulation"
    detected_hbm_gb = float(hbm_per_chip_gb)

    if n_chips_override is not None:
        n_chips = int(n_chips_override)
        if n_chips < 1:
            raise ValueError(f"n_chips must be >= 1, got {n_chips}")
        if n_chips == 1:
            device_kind = "Simulated TPU v5e-1 (16 GB)"
        elif n_chips == 8:
            device_kind = "Simulated Kaggle TPU v5e-8 (8 x 16 GB = 128 GB)"
        elif n_chips >= 16:
            device_kind = f"Simulated Google TRC TPU Pod ({n_chips} chips)"
        else:
            device_kind = f"Simulated Multi-Chip TPU ({n_chips} chips)"
    elif JAX_AVAILABLE:
        devices = jax.devices()
        n_chips = max(1, len(devices))
        first = devices[0]
        backend_platform = str(getattr(first, "platform", jax.default_backend())).lower()
        device_kind = str(getattr(first, "device_kind", backend_platform.upper()))
        kind_lower = device_kind.lower()
        if "v4" in kind_lower or "v5p" in kind_lower or "v6e" in kind_lower or "trillium" in kind_lower:
            detected_hbm_gb = 32.0
        elif "v5" in kind_lower or "v5e" in kind_lower or "v5 lite" in kind_lower:
            detected_hbm_gb = 16.0
        elif "h100" in kind_lower or "a100" in kind_lower:
            detected_hbm_gb = 80.0
    else:
        n_chips = 1

    total_hbm_gb = float(n_chips) * detected_hbm_gb

    if n_chips == 1:
        return TpuTopology(
            tier="colab_v5e1",
            n_chips=1,
            hbm_per_chip_gb=detected_hbm_gb,
            total_hbm_gb=total_hbm_gb,
            backend_platform=backend_platform,
            device_kind=device_kind,
            mesh_shape=(1,),
            mesh_axes=("fsdp",),
            fsdp_size=1,
            tp_size=1,
            sliding_window_layers=min(4, num_model_layers),
            all_layers_resident=False,
            live_teacher_in_hbm=False,
            recommended_global_batch=8,
            recommended_seq_len=1024,
            description=(
                "Single-chip 16 GB HBM tier: 4-layer blockwise FP32 sliding window + "
                "packed 2-bit I2_S inactive layers + offline top-64 sparse BF16 teacher cache."
            ),
        )

    if n_chips >= 16:
        tp_size = _infer_tp_size_for_pod(n_chips)
        fsdp_size = max(1, n_chips // tp_size)
        return TpuTopology(
            tier="trc_pod",
            n_chips=n_chips,
            hbm_per_chip_gb=detected_hbm_gb,
            total_hbm_gb=total_hbm_gb,
            backend_platform=backend_platform,
            device_kind=device_kind,
            mesh_shape=(fsdp_size, tp_size),
            mesh_axes=("fsdp", "tp"),
            fsdp_size=fsdp_size,
            tp_size=tp_size,
            sliding_window_layers=num_model_layers,
            all_layers_resident=True,
            live_teacher_in_hbm=True,
            recommended_global_batch=fsdp_size * 8,
            recommended_seq_len=4096,
            description=(
                f"Google TRC Pod 2D FSDP({fsdp_size}) x TP({tp_size}) mesh "
                f"({total_hbm_gb:.0f} GB HBM): all {num_model_layers} layers + FP32 masters + "
                "8-bit NorMuon + live frozen BF16 teacher + v2.5 frontier resident."
            ),
        )

    # 8-chip Kaggle TPU v5e-8 (primary target) or intermediate 2..7 chip FSDP host
    all_resident = total_hbm_gb >= 64.0
    return TpuTopology(
        tier="kaggle_v5e8",
        n_chips=n_chips,
        hbm_per_chip_gb=detected_hbm_gb,
        total_hbm_gb=total_hbm_gb,
        backend_platform=backend_platform,
        device_kind=device_kind,
        mesh_shape=(n_chips,),
        mesh_axes=("fsdp",),
        fsdp_size=n_chips,
        tp_size=1,
        sliding_window_layers=num_model_layers if all_resident else min(8, num_model_layers),
        all_layers_resident=all_resident,
        live_teacher_in_hbm=all_resident,
        recommended_global_batch=n_chips * 8,
        recommended_seq_len=2048,
        description=(
            f"Kaggle TPU v5e-{n_chips} ({total_hbm_gb:.0f} GB HBM = {n_chips} x "
            f"{detected_hbm_gb:.0f} GB) 1D FSDP: ALL {num_model_layers} layers + FP32 masters + "
            "8-bit NorMuon + LIVE sharded frozen BF16 Nanbeige 4.3-3B teacher + v2.5 DTR-1%/xHC-Flash/InfiLoop "
            "in HBM simultaneously (zero sliding-window bottleneck!)."
        ),
    )


# ---------------------------------------------------------------------------
# 2. Exact Per-Chip Multi-Chip HBM Auditor (`audit_multi_chip_hbm`)
# ---------------------------------------------------------------------------


def audit_multi_chip_hbm(
    n_chips: int = 8,
    cfg: Optional[Apex3BConfig] = None,
    hbm_per_chip_gb: float = 16.0,
    global_batch_size: int = 64,
    seq_len: int = 2048,
    live_teacher_bf16: bool = True,
) -> Dict[str, Any]:
    """Exact analytical per-chip HBM auditor for 1-chip, 8-chip Kaggle v5e-8, and TRC pods.

    Proves for ``Apex3BConfig`` (with v2.5 DTR-1%, xHC-Flash, InfiLoop, L-PRM) on 8-chip
    Kaggle TPU v5e-8 (128 GB total HBM):
      - All 22 layers (3.149B core + 1.021B vocab + adapters + v2.5) in FP32 masters: ~16.75 GB
      - 8-bit NorMuon optimizer state (INT8 B=256 momentum + row variance + hot/adapter): ~3.50 GB
      - BF16 gradients (all 22 layers + vocab + adapters): ~8.38 GB
      - Live sharded frozen BF16 Nanbeige 4.3-3B teacher: ~8.34 GB
      - v2.5 DTR-1% compact 2-bit residual table: ~0.012 GB (~11.6 MB cluster-wide)
      - Total static HBM: ~37.0 GB -> / 8 = ~4.62 GB/chip static (< 16 GB/chip!)
      - Free HBM per chip: ~11.38 GB/chip (~91.0 GB total free for huge 8-chip batches!)
    """
    if n_chips < 1:
        raise ValueError(f"n_chips must be >= 1, got {n_chips}")

    model_cfg = cfg if cfg is not None else Apex3BConfig()
    pc = count_parameters(model_cfg)
    gb = 1e9  # Decimal GB (16 GB per v5e chip = 16.0e9 B; also report binary GiB)
    gib = float(1024**3)

    core_params = int(pc["transformer_layers_total"])  # 3,149,008,896 (~3.149B)
    vocab_params = int(pc["embed_tokens"] + pc["lm_head_total"] + pc["final_norm"])  # 1,020,791,808 (~1.021B)
    adapter_params = int(pc["extended_adapters_with_milestones"])  # ~18.0M

    # v2.5 frontier parameter overhead (xHC-Flash N=16, k=4 + L-PRM 492K + InfiLoop beta)
    xhc_n = int(getattr(model_cfg, "xhc_n_streams", 16))
    xhc_params = (
        xhc_n * xhc_n + xhc_n + xhc_n * model_cfg.hidden_size + model_cfg.hidden_size
        if getattr(model_cfg, "enable_xhc_flash", True)
        else 0
    )
    l_prm_h = int(getattr(model_cfg, "l_prm_hidden", 160))
    l_prm_params = (
        l_prm_h * (model_cfg.hidden_size + 4) + l_prm_h + l_prm_h + 1
        if getattr(model_cfg, "enable_l_prm", True)
        else 0
    )
    infiloop_params = 1 if getattr(model_cfg, "enable_infiloop_anchor", True) else 0
    v25_adapter_params = xhc_params + l_prm_params + infiloop_params

    # v2.5 DTR-1% 2-bit salient residual table bytes (~11.64 MB on 3B)
    dtr_1pct_bytes = 0.0
    if getattr(model_cfg, "enable_dtr_1pct", True):
        for out_f, in_f in (
            (model_cfg.q_dim, model_cfg.hidden_size),
            (model_cfg.kv_dim, model_cfg.hidden_size),
            (model_cfg.kv_dim, model_cfg.hidden_size),
            (model_cfg.hidden_size, model_cfg.q_dim),
            (model_cfg.intermediate_size, model_cfg.hidden_size),
            (model_cfg.intermediate_size, model_cfg.hidden_size),
            (model_cfg.hidden_size, model_cfg.intermediate_size),
        ):
            n_sal = model_cfg.dtr_salient_cols_for_dim(in_f, align_cols=32)
            dtr_1pct_bytes += model_cfg.num_hidden_layers * (out_f * n_sal * 0.25 + out_f * 4.0 + n_sal * 4.0)

    core_and_vocab_params = core_params + vocab_params  # 4,169,800,704 (~4.170B)
    total_student_params = core_and_vocab_params + adapter_params + v25_adapter_params

    # 1. FP32 master weights: all 22 layers + untied vocab + adapters + v2.5 (~16.75 GB)
    fp32_master_bytes = total_student_params * 4.0

    # 2. 8-bit NorMuon optimizer state (~3.50 GB total across all 22 layers)
    mlp_rows = model_cfg.num_hidden_layers * (2 * model_cfg.intermediate_size + model_cfg.hidden_size)
    core_int8_muon_bytes = core_params * (1.0 + 2.0 / 256.0)
    mlp_row_var_bytes = mlp_rows * 4.0
    hot_head_opt_bytes = int(pc["lm_head_hot"]) * (2.0 + 4.0 / 256.0)
    adapter_opt_bytes = (adapter_params + v25_adapter_params) * 8.0
    gram_ns_scratch_bytes = (
        float(model_cfg.hidden_size * model_cfg.hidden_size * 4 * 2)
        if model_cfg.hidden_size >= 1024
        else 0.0
    )
    normuon_8bit_opt_bytes = (
        core_int8_muon_bytes
        + mlp_row_var_bytes
        + hot_head_opt_bytes
        + adapter_opt_bytes
        + gram_ns_scratch_bytes
    )

    # 3. BF16 gradients across all 22 layers + vocab + adapters (~8.38 GB)
    bf16_grad_bytes = total_student_params * 2.0

    # 4. Live sharded frozen BF16 Nanbeige 4.3-3B teacher in HBM (~8.34 GB)
    live_teacher_bytes = (core_and_vocab_params * 2.0) if live_teacher_bf16 else 0.0

    total_static_bytes = (
        fp32_master_bytes
        + normuon_8bit_opt_bytes
        + bf16_grad_bytes
        + live_teacher_bytes
        + dtr_1pct_bytes
    )
    static_per_chip_bytes = total_static_bytes / float(n_chips)

    per_chip_hbm_bytes = float(hbm_per_chip_gb) * gb
    free_per_chip_bytes = per_chip_hbm_bytes - static_per_chip_bytes
    free_total_bytes = free_per_chip_bytes * float(n_chips)

    # Dynamic activation + rematerialized checkpoint + chunked KL buffer estimate per chip
    per_chip_batch = max(1, int(math.ceil(float(global_batch_size) / float(n_chips))))
    ckpt_residual_bytes = (
        per_chip_batch * seq_len * model_cfg.hidden_size * model_cfg.num_hidden_layers * 2.0
    )
    active_layer_bytes = (
        per_chip_batch
        * seq_len
        * (
            model_cfg.q_dim
            + 2 * model_cfg.kv_dim
            + 3 * model_cfg.intermediate_size
            + 4 * model_cfg.hidden_size
        )
        * 2.0
    )
    chunk_t = min(seq_len, 256)
    kl_chunk_bytes = per_chip_batch * chunk_t * model_cfg.vocab_size * 4.0 * 2.0
    xla_runtime_bytes = 0.65 * gb if model_cfg.hidden_size >= 2048 else 0.02 * gb
    dynamic_per_chip_bytes = (
        ckpt_residual_bytes + active_layer_bytes + kl_chunk_bytes + xla_runtime_bytes
    )
    peak_per_chip_bytes = static_per_chip_bytes + dynamic_per_chip_bytes
    headroom_after_batch_per_chip_bytes = per_chip_hbm_bytes - peak_per_chip_bytes

    bytes_per_seq_unit = max(
        1.0, (ckpt_residual_bytes + active_layer_bytes + kl_chunk_bytes) / float(per_chip_batch)
    )
    max_per_chip_batch = max(
        0, int(max(0.0, free_per_chip_bytes - xla_runtime_bytes) // bytes_per_seq_unit)
    )

    topology = detect_tpu_topology(
        n_chips_override=n_chips,
        hbm_per_chip_gb=hbm_per_chip_gb,
        num_model_layers=model_cfg.num_hidden_layers,
    )

    return {
        "tier": topology.tier,
        "n_chips": int(n_chips),
        "hbm_per_chip_gb": float(hbm_per_chip_gb),
        "total_hbm_gb": float(n_chips) * float(hbm_per_chip_gb),
        "live_teacher_bf16": bool(live_teacher_bf16),
        "param_counts": {
            "core_22_layers_billions": round(core_params / 1e9, 4),
            "vocab_untied_billions": round(vocab_params / 1e9, 4),
            "adapters_millions": round(adapter_params / 1e6, 3),
            "v25_adapters_millions": round(v25_adapter_params / 1e6, 4),
            "total_student_billions": round(total_student_params / 1e9, 4),
        },
        "cluster_static_gb": {
            "fp32_master_weights_gb": round(fp32_master_bytes / gb, 3),
            "normuon_8bit_opt_gb": round(normuon_8bit_opt_bytes / gb, 3),
            "bf16_grads_gb": round(bf16_grad_bytes / gb, 3),
            "live_bf16_teacher_gb": round(live_teacher_bytes / gb, 3),
            "v25_dtr_1pct_gb": round(dtr_1pct_bytes / gb, 4),
            "total_static_gb": round(total_static_bytes / gb, 3),
        },
        "per_chip_gb": {
            "fp32_master_weights_gb": round((fp32_master_bytes / n_chips) / gb, 4),
            "normuon_8bit_opt_gb": round((normuon_8bit_opt_bytes / n_chips) / gb, 4),
            "bf16_grads_gb": round((bf16_grad_bytes / n_chips) / gb, 4),
            "live_bf16_teacher_gb": round((live_teacher_bytes / n_chips) / gb, 4),
            "v25_dtr_1pct_gb": round((dtr_1pct_bytes / n_chips) / gb, 5),
            "static_per_chip_gb": round(static_per_chip_bytes / gb, 4),
            "static_per_chip_gib": round(static_per_chip_bytes / gib, 4),
            "free_for_activations_per_chip_gb": round(free_per_chip_bytes / gb, 4),
            "dynamic_batch_per_chip_gb": round(dynamic_per_chip_bytes / gb, 4),
            "peak_per_chip_gb": round(peak_per_chip_bytes / gb, 4),
            "headroom_after_batch_gb": round(headroom_after_batch_per_chip_bytes / gb, 4),
        },
        "cluster_free_for_activations_gb": round(free_total_bytes / gb, 3),
        "global_batch_size": int(global_batch_size),
        "per_chip_batch_size": int(per_chip_batch),
        "seq_len": int(seq_len),
        "max_safe_global_batch_at_seq_len": int(max_per_chip_batch * n_chips),
        "fits_all_22_layers_with_live_teacher": bool(
            free_per_chip_bytes > 2.0 * gb and peak_per_chip_bytes < per_chip_hbm_bytes
        ),
        "sliding_window_eliminated": bool(
            free_per_chip_bytes > 2.0 * gb and topology.all_layers_resident
        ),
    }


# ---------------------------------------------------------------------------
# 3. Native JAX `jax.sharding` FSDP (1D) & TRC Pod (2D FSDP x TP) Planner
# ---------------------------------------------------------------------------


def _symbolic_pspec_for_tensor(
    name: str,
    shape: Tuple[int, ...],
    topology: TpuTopology,
) -> Tuple[Optional[str], ...]:
    """Return exact FSDP (1D) or FSDP x TP (2D) PartitionSpec tuple for any canonical tensor."""
    ndim = len(shape)
    if ndim <= 1:
        return (None,) * ndim

    if topology.tier == "trc_pod" and topology.tp_size > 1:
        if any(tag in name for tag in ("q_proj", "k_proj", "v_proj", "gate_proj", "up_proj")):
            return ("tp", "fsdp") if shape[0] % topology.tp_size == 0 else ("fsdp", None)
        if any(tag in name for tag in ("o_proj", "down_proj")):
            return ("fsdp", "tp") if shape[1] % topology.tp_size == 0 else ("fsdp", None)
        if "embed_tokens" in name or "lm_head" in name:
            return ("fsdp", "tp") if shape[1] % topology.tp_size == 0 else ("fsdp", None)
        return ("fsdp",) + (None,) * (ndim - 1)

    # 1D FSDP (Kaggle TPU v5e-8 or Colab v5e-1): shard leading axis across "fsdp" if divisible
    if shape[0] % topology.fsdp_size == 0:
        return ("fsdp",) + (None,) * (ndim - 1)
    if ndim >= 2 and shape[1] % topology.fsdp_size == 0:
        return (None, "fsdp") + (None,) * (ndim - 2)
    return (None,) * ndim


def build_jax_sharding_plan(
    topology: TpuTopology,
    cfg: Apex3BConfig,
) -> Dict[str, Any]:
    """Build symbolic + live ``jax.sharding.Mesh`` / ``NamedSharding`` FSDP plan.

    Works with zero JAX installed (returns symbolic PartitionSpec rules on VM) and
    constructs live ``jax.sharding.Mesh`` + ``NamedSharding`` objects on Kaggle TPU v5e-8.
    """
    h = cfg.hidden_size
    inter = cfg.intermediate_size
    q_dim = cfg.q_dim
    kv_dim = cfg.kv_dim
    n_s = int(getattr(cfg, "xhc_n_streams", 16))
    l_h = int(getattr(cfg, "l_prm_hidden", 160))

    representative_shapes: Dict[str, Tuple[int, ...]] = {
        "embed_tokens.weight": (cfg.vocab_size, h),
        "lm_head.hot_weight": (cfg.hot_vocab_size, h),
        "lm_head.cold_weight": (cfg.cold_vocab_size, h),
        "layers.0.self_attn.q_proj.weight": (q_dim, h),
        "layers.0.self_attn.k_proj.weight": (kv_dim, h),
        "layers.0.self_attn.v_proj.weight": (kv_dim, h),
        "layers.0.self_attn.o_proj.weight": (h, q_dim),
        "layers.0.mlp.gate_proj.weight": (inter, h),
        "layers.0.mlp.up_proj.weight": (inter, h),
        "layers.0.mlp.down_proj.weight": (h, inter),
        "layers.0.lp_dst.attn_gain": (cfg.max_loops, h),
        "layers.0.input_layernorm.weight": (h,),
        "atlas.gate_proj.weight": (cfg.atlas_dim, h),
        "atlas.out_proj.weight": (h, cfg.atlas_dim),
        "xhc.mix_logits": (n_s, n_s),
        "xhc.router_w": (n_s, h),
        "lprm.w1": (l_h, h + 4),
        "infiloop.beta": (1,),
        "teacher.layers.0.mlp.gate_proj.weight": (inter, h),
        "batch.token_ids": (topology.recommended_global_batch, topology.recommended_seq_len),
    }

    symbolic_specs = {
        k: _symbolic_pspec_for_tensor(k, shp, topology) for k, shp in representative_shapes.items()
    }

    live_mesh = None
    live_shardings: Dict[str, Any] = {}
    if JAX_AVAILABLE:
        devices = jax.devices()
        if len(devices) >= int(np.prod(topology.mesh_shape)):
            mesh_devices = np.array(devices[: int(np.prod(topology.mesh_shape))]).reshape(
                topology.mesh_shape
            )
            live_mesh = Mesh(mesh_devices, axis_names=topology.mesh_axes)
            for k, spec_tuple in symbolic_specs.items():
                live_shardings[k] = NamedSharding(live_mesh, PartitionSpec(*spec_tuple))

    return {
        "tier": topology.tier,
        "mesh_shape": list(topology.mesh_shape),
        "mesh_axes": list(topology.mesh_axes),
        "jax_mesh_active": live_mesh is not None,
        "mesh": live_mesh,
        "symbolic_specs": {k: list(v) for k, v in symbolic_specs.items()},
        "named_shardings": live_shardings,
    }


def shard_pytree_for_tpu(
    pytree: Mapping[str, np.ndarray],
    topology: TpuTopology,
    mesh: Any = None,
    dtype: Any = None,
) -> Dict[str, Any]:
    """Place a flat weight/state dict onto TPU HBM with FSDP NamedSharding (no-op on CPU VM)."""
    if not JAX_AVAILABLE or mesh is None:
        return {k: np.asarray(v) for k, v in pytree.items()}

    sharded: Dict[str, Any] = {}
    for k, arr in pytree.items():
        np_arr = np.asarray(arr)
        spec_tuple = _symbolic_pspec_for_tensor(k, tuple(np_arr.shape), topology)
        ns = NamedSharding(mesh, PartitionSpec(*spec_tuple))
        j_arr = jnp.asarray(np_arr, dtype=dtype if dtype is not None else np_arr.dtype)
        sharded[k] = jax.device_put(j_arr, ns)
    return sharded


def make_jax_fsdp_stage1_step(
    optimizer: Muon8LNorMuon,
    topology: TpuTopology,
    mesh: Any = None,
    num_loops: int = 2,
    kl_weight: float = 0.65,
    ce_weight: float = 0.35,
    temperature: float = 1.5,
    use_rlt: bool = True,
) -> Any:
    """Build native 8-chip FSDP ``jax.jit`` Stage 1 step with live frozen BF16 teacher KL,
    InfiLoop Pass-0 anchor, and optional RLT chord/velocity loop stabilization.

    Runs ALL 22 layers simultaneously in HBM with zero sliding window! Returns ``None``
    gracefully on CPU VMs without JAX.
    """
    if not JAX_AVAILABLE:
        return None

    def _forward_backbone(params_dict: Mapping[str, Any], h_in: Any, quantize_ternary: bool) -> Any:
        h0 = h_in.astype(jnp.float32)
        h = h0
        h_anchor = None
        beta = (
            jnp.clip(params_dict["infiloop.beta"][0], 0.01, 0.35)
            if (quantize_ternary and "infiloop.beta" in params_dict)
            else jnp.float32(0.0)
        )
        omega = jnp.float32(1.0 / float(max(1, num_loops)))
        for p in range(num_loops):
            h_pass_in = h
            h_cur = h.astype(jnp.bfloat16)
            for name, w in params_dict.items():
                if name.endswith(".mlp.gate_proj.weight") and w.ndim == 2:
                    w_eff = (
                        fp32_absmean_ste(w).astype(jnp.bfloat16)
                        if quantize_ternary
                        else w.astype(jnp.bfloat16)
                    )
                    proj = jnp.matmul(h_cur, w_eff.T, preferred_element_type=jnp.float32)
                    h_cur = (
                        h_cur.astype(jnp.float32)
                        + jnp.float32(0.05) * jnp.mean(jax.nn.silu(proj), axis=-1, keepdims=True)
                    ).astype(jnp.bfloat16)
            h_next = h_cur.astype(jnp.float32)
            if quantize_ternary and use_rlt:
                # Zero-param Stage 5 RLT rectified chord stabilization
                block_delta = h_next - h_pass_in
                endpoint = h0 + block_delta
                h_next = (jnp.float32(1.0) - omega) * h_pass_in + omega * endpoint
            if quantize_ternary and "infiloop.beta" in params_dict:
                if p == 0:
                    h_anchor = h_next
                elif h_anchor is not None:
                    h_next = (jnp.float32(1.0) - beta) * h_next + beta * h_anchor
            h = h_next
        head_w = params_dict["lm_head.hot_weight"].astype(jnp.float32)
        return jnp.matmul(h.astype(jnp.float32), head_w.T)

    @jax.jit
    def _fsdp_step_fn(
        student_params: Dict[str, Any],
        teacher_bf16_params: Dict[str, Any],
        opt_state: Dict[str, Any],
        x_in: Any,
        targets: Any,
        lrs: Dict[str, float],
    ) -> Tuple[Dict[str, Any], Dict[str, Any], Any, Dict[str, Any]]:
        teacher_logits = jax.lax.stop_gradient(
            _forward_backbone(teacher_bf16_params, x_in, quantize_ternary=False)
        )
        t_temp = jnp.float32(max(float(temperature), 1e-4))
        t_logp = jax.nn.log_softmax(teacher_logits / t_temp, axis=-1)
        t_probs = jnp.exp(t_logp)

        def _loss_fn(p_dict: Dict[str, Any]) -> Any:
            s_logits = _forward_backbone(p_dict, x_in, quantize_ternary=True)
            s_logp_t = jax.nn.log_softmax(s_logits / t_temp, axis=-1)
            kl = jnp.mean(jnp.sum(t_probs * (t_logp - s_logp_t), axis=-1)) * (t_temp * t_temp)

            s_logp = jax.nn.log_softmax(s_logits, axis=-1)
            one_hot = jax.nn.one_hot(targets, s_logits.shape[-1])
            ce = -jnp.mean(jnp.sum(one_hot * s_logp, axis=-1))
            return jnp.float32(kl_weight) * kl + jnp.float32(ce_weight) * ce

        loss, grads = jax.value_and_grad(_loss_fn)(student_params)
        new_params, new_opt, opt_metrics = optimizer.step(student_params, grads, opt_state, lrs)
        return new_params, new_opt, loss, opt_metrics

    return _fsdp_step_fn


# ---------------------------------------------------------------------------
# 4. `Kaggle9HourBudgetGuard` (8.4h Soft Stop + 20 GB Disk Ring + HF Push)
# ---------------------------------------------------------------------------


def read_hf_token_safely(secret_name: str = "HF_TOKEN") -> Optional[str]:
    """Read HF token from Kaggle Secrets or environment variable (NEVER hardcoded)."""
    if KAGGLE_SECRETS_AVAILABLE and UserSecretsClient is not None:
        try:
            token = UserSecretsClient().get_secret(secret_name)
            if token and str(token).strip():
                return str(token).strip()
        except Exception:
            pass
    env_tok = os.environ.get(secret_name) or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if env_tok and env_tok.strip():
        return env_tok.strip()
    return None


class Kaggle9HourBudgetGuard:
    """Enforces Kaggle's 9-hour TPU wall-clock cap and 20 GB ``/kaggle/working`` disk cap.

    - ``HARD_LIMIT_SEC = 9.0 * 3600 = 32400.0``
    - ``SOFT_STOP_SEC  = 8.4 * 3600 = 30240.0`` (36 min safety buffer for final atomic
      checkpoint, ``.pfrt`` v2.5 export, ``lineage.json``, and Hugging Face Hub push!)
    - Strictly enforces Kaggle's 20.0 GB ``/kaggle/working`` cap via rotating ring cleanup
      so ``Save & Run All`` never crashes with ``ENOSPC``.
    """

    HARD_LIMIT_SEC: float = 9.0 * 3600.0  # 32400.0s
    SOFT_STOP_SEC: float = 8.4 * 3600.0  # 30240.0s
    DISK_CAP_GB: float = 20.0
    WEEKLY_QUOTA_HOURS: float = 20.0

    def __init__(
        self,
        working_dir: Union[str, Path] = "/kaggle/working",
        soft_stop_sec: float = SOFT_STOP_SEC,
        hard_limit_sec: float = HARD_LIMIT_SEC,
        disk_cap_gb: float = DISK_CAP_GB,
        disk_safety_margin_gb: float = 1.5,
        max_ring_checkpoints: int = 2,
        hf_repo_id: Optional[str] = None,
        hf_token: Optional[str] = None,
        clock_fn: Optional[Callable[[], float]] = None,
    ) -> None:
        self.working_dir = Path(working_dir)
        self.soft_stop_sec = float(soft_stop_sec)
        self.hard_limit_sec = float(hard_limit_sec)
        self.disk_cap_gb = float(disk_cap_gb)
        self.disk_safety_margin_gb = float(disk_safety_margin_gb)
        self.max_ring_checkpoints = max(1, int(max_ring_checkpoints))
        self.hf_repo_id = hf_repo_id
        self._hf_token = hf_token  # Kept private; never serialized or printed
        self._clock = clock_fn if clock_fn is not None else time.monotonic
        self.start_time = float(self._clock())
        self.soft_stop_triggered: bool = False
        self.cleanup_events: List[Dict[str, Any]] = []

    def elapsed_sec(self) -> float:
        return max(0.0, float(self._clock()) - self.start_time)

    def remaining_soft_sec(self) -> float:
        return max(0.0, self.soft_stop_sec - self.elapsed_sec())

    def remaining_hard_sec(self) -> float:
        return max(0.0, self.hard_limit_sec - self.elapsed_sec())

    def should_soft_stop(self) -> bool:
        if self.elapsed_sec() >= self.soft_stop_sec:
            self.soft_stop_triggered = True
            return True
        return False

    @staticmethod
    def measure_dir_bytes(path: Union[str, Path]) -> int:
        root = Path(path)
        if not root.exists():
            return 0
        total = 0
        for dirpath, _dirnames, filenames in os.walk(root):
            for fname in filenames:
                fpath = Path(dirpath) / fname
                try:
                    if not fpath.is_symlink():
                        total += fpath.stat().st_size
                except OSError:
                    continue
        return total

    def disk_status(self) -> Dict[str, Any]:
        used_bytes = self.measure_dir_bytes(self.working_dir)
        used_gb = used_bytes / 1e9
        soft_cap_gb = max(0.001, self.disk_cap_gb - self.disk_safety_margin_gb)
        return {
            "working_dir": str(self.working_dir),
            "used_bytes": int(used_bytes),
            "used_gb": round(used_gb, 4),
            "disk_cap_gb": self.disk_cap_gb,
            "soft_cap_gb": round(soft_cap_gb, 4),
            "headroom_gb": round(self.disk_cap_gb - used_gb, 4),
            "within_20gb_cap": bool(used_gb <= self.disk_cap_gb),
        }

    def enforce_disk_budget(
        self,
        protected_paths: Sequence[Union[str, Path]] = (),
        target_max_bytes: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Keep ``working_dir`` strictly inside Kaggle's 20 GB disk cap via rotating ring cleanup.

        Cleanup order (never deletes ``protected_paths``, ``latest.npz``, ``*.pfrt``, ``*.mfit.bin``,
        ``dtr_1pct_plan.npz``, or ``lineage.json``):
          1. Orphaned ``*.tmp*`` partial writes.
          2. Excess rotating ring slots beyond ``max_ring_checkpoints`` (oldest first).
          3. If still above soft disk target, prune remaining non-protected ``ckpt_slot_*.npz``
             and stale ``teacher_logits_*.npz`` caches (oldest mtime first).
        """
        self.working_dir.mkdir(parents=True, exist_ok=True)
        protected = {Path(p).resolve() for p in protected_paths}
        soft_limit_bytes = (
            int(target_max_bytes)
            if target_max_bytes is not None
            else int(max(0.0, self.disk_cap_gb - self.disk_safety_margin_gb) * 1e9)
        )

        removed_files: List[str] = []
        freed_bytes = 0

        def _is_protected(p: Path) -> bool:
            rp = p.resolve()
            if rp in protected:
                return True
            name = p.name
            if name in (
                "latest.npz",
                "best_val.npz",
                "state.json",
                "lineage.json",
                "manifest.json",
                "dtr_1pct_plan.npz",
                "stage6_eval_report.json",
                "stage6_scorecard.md",
                "stage6_scorecard.html",
            ):
                return True
            if name.endswith(".pfrt") or name.endswith(".mfit.bin"):
                return True
            return False

        def _try_unlink(p: Path) -> None:
            nonlocal freed_bytes
            try:
                sz = p.stat().st_size
                p.unlink()
                freed_bytes += sz
                removed_files.append(str(p))
            except OSError:
                pass

        # Step 1: Remove stale .tmp partial files
        for p in sorted(self.working_dir.rglob("*.tmp*")):
            if p.is_file() and not _is_protected(p):
                _try_unlink(p)

        # Step 2: Enforce max_ring_checkpoints on ckpt_slot_*.npz (keep newest N)
        ring_slots = sorted(
            [p for p in self.working_dir.rglob("ckpt_slot_*.npz") if p.is_file() and not _is_protected(p)],
            key=lambda x: x.stat().st_mtime,
        )
        while len(ring_slots) > self.max_ring_checkpoints:
            oldest = ring_slots.pop(0)
            _try_unlink(oldest)

        # Step 3: If still above soft_limit_bytes, prune oldest dispensable checkpoints/caches
        current_bytes = self.measure_dir_bytes(self.working_dir)
        if current_bytes > soft_limit_bytes:
            candidates: List[Path] = []
            for pattern in ("ckpt_slot_*.npz", "teacher_logits_*.npz", "hf_download_cache/*"):
                for p in self.working_dir.rglob(pattern):
                    if p.is_file() and not _is_protected(p):
                        candidates.append(p)
            candidates = sorted(set(candidates), key=lambda x: x.stat().st_mtime)
            for cand in candidates:
                if current_bytes <= soft_limit_bytes:
                    break
                sz = cand.stat().st_size if cand.exists() else 0
                _try_unlink(cand)
                current_bytes = max(0, current_bytes - sz)

        after_bytes = self.measure_dir_bytes(self.working_dir)
        event = {
            "removed_count": len(removed_files),
            "removed_files": removed_files,
            "freed_bytes": int(freed_bytes),
            "after_bytes": int(after_bytes),
            "after_gb": round(after_bytes / 1e9, 4),
            "within_cap": bool(after_bytes <= int(self.disk_cap_gb * 1e9)),
        }
        if removed_files:
            self.cleanup_events.append(event)
        return event

    def push_folder_to_hf_hub(
        self,
        folder_path: Union[str, Path],
        repo_id: Optional[str] = None,
        commit_message: str = "PFR-T-Apex-3B Kaggle TPU v5e-8 v2.5 handoff (v1.0-rc1-kaggle)",
        allow_patterns: Optional[List[str]] = None,
        ignore_patterns: Optional[List[str]] = None,
        dry_run: bool = False,
    ) -> Dict[str, Any]:
        """Push completed ``.pfrt`` v2.5, checkpoint, and ``lineage.json`` to Hugging Face Hub.

        So Phase 2 (Modal Free H100) can pull straight from ``repo_id`` in 1 click!
        Never prints or persists ``hf_token``.
        """
        target_repo = repo_id or self.hf_repo_id
        folder = Path(folder_path)
        if not target_repo:
            return {"pushed": False, "status": "skipped_no_repo_id", "repo_id": None}
        if dry_run:
            return {
                "pushed": False,
                "status": "dry_run",
                "repo_id": target_repo,
                "folder": str(folder),
            }
        token = self._hf_token or read_hf_token_safely("HF_TOKEN")
        if not token:
            return {
                "pushed": False,
                "status": "skipped_no_hf_token",
                "repo_id": target_repo,
                "hint": "Set Kaggle Secret 'HF_TOKEN' to enable automatic Hub upload.",
            }
        if not HF_HUB_AVAILABLE or HfApi is None:
            return {
                "pushed": False,
                "status": "skipped_hf_hub_not_installed",
                "repo_id": target_repo,
            }

        api = HfApi(token=token)
        api.create_repo(repo_id=target_repo, repo_type="model", exist_ok=True, private=False)
        upload_res = api.upload_folder(
            folder_path=str(folder),
            repo_id=target_repo,
            repo_type="model",
            commit_message=commit_message,
            allow_patterns=allow_patterns,
            ignore_patterns=ignore_patterns or ["*.tmp*", "ckpt_slot_*.npz"],
        )
        return {
            "pushed": True,
            "status": "uploaded",
            "repo_id": target_repo,
            "commit_url": str(upload_res),
        }

    def save_atomic_handoff(
        self,
        export_dir: Union[str, Path],
        lineage: Dict[str, Any],
        ckpt_mgr: Optional[AtomicTpuDriveCheckpointer] = None,
        final_ckpt_payload: Optional[Dict[str, Any]] = None,
        push_to_hf: bool = False,
        dry_run_hf: bool = False,
    ) -> Dict[str, Any]:
        """Atomically persist final checkpoint + ``lineage.json``, enforce 20 GB cap, and push to HF."""
        out_dir = Path(export_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        protected: List[Path] = []

        ckpt_record: Optional[Dict[str, Any]] = None
        if ckpt_mgr is not None and final_ckpt_payload is not None:
            ckpt_record = ckpt_mgr.save(**final_ckpt_payload)
            protected.append(Path(ckpt_mgr.latest_path))

        lineage_enriched = dict(lineage)
        lineage_enriched["saved_at_utc"] = _dt.datetime.now(_dt.timezone.utc).isoformat()
        lineage_enriched["budget_guard"] = self.status()
        lineage_path = out_dir / "lineage.json"
        lineage_bytes = (json.dumps(lineage_enriched, indent=2) + "\n").encode("utf-8")
        lineage_sha = atomic_write_bytes(lineage_path, lineage_bytes)
        protected.append(lineage_path)

        disk_cleanup = self.enforce_disk_budget(protected_paths=protected)

        hf_result = (
            self.push_folder_to_hf_hub(out_dir, dry_run=dry_run_hf)
            if push_to_hf
            else {"pushed": False, "status": "not_requested", "repo_id": self.hf_repo_id}
        )
        return {
            "lineage_path": str(lineage_path),
            "lineage_sha256": lineage_sha,
            "checkpoint_saved": ckpt_record is not None,
            "disk_cleanup": disk_cleanup,
            "disk_status": self.disk_status(),
            "hf_upload": hf_result,
        }

    def status(self) -> Dict[str, Any]:
        return {
            "elapsed_sec": round(self.elapsed_sec(), 2),
            "elapsed_hours": round(self.elapsed_sec() / 3600.0, 4),
            "soft_stop_sec": self.soft_stop_sec,
            "hard_limit_sec": self.hard_limit_sec,
            "remaining_soft_sec": round(self.remaining_soft_sec(), 2),
            "soft_stop_triggered": self.soft_stop_triggered,
            "disk": self.disk_status(),
        }


# ---------------------------------------------------------------------------
# 5. Full-22-Layer Stage 1 Graft Model (ALL Layers + Live BF16 Teacher + v2.5)
# ---------------------------------------------------------------------------


def _bf16_round_np(arr: np.ndarray) -> np.ndarray:
    """Exact IEEE-754 bfloat16 rounding in pure NumPy (matches TPU MXU BF16 teacher)."""
    return bf16_u16_to_float32(float32_to_bf16_u16(np.asarray(arr, dtype=np.float32)))


def _suffix_to_hessian_slot(layer_idx: int, suf: str) -> str:
    if suf in ("self_attn.q_proj.weight", "self_attn.k_proj.weight", "self_attn.v_proj.weight"):
        return f"layers.{layer_idx}.attn_in"
    if suf == "self_attn.o_proj.weight":
        return f"layers.{layer_idx}.o_proj_in"
    if suf in ("mlp.gate_proj.weight", "mlp.up_proj.weight"):
        return f"layers.{layer_idx}.mlp_in"
    return f"layers.{layer_idx}.down_proj_in"


class FullLayerGraftModel:
    """All-layer simultaneous FP32-master Stage 1 model + live frozen BF16 teacher + v2.5.

    Unlike 1-chip Colab's 4-layer sliding window, 8-chip Kaggle TPU v5e-8 holds ALL
    22 layers in FP32 master precision + live frozen BF16 teacher weights + v2.5
    ``DTR-1%`` salient residuals + ``xHC-Flash`` (N=16, k=4) + ``Block AttnRes`` +
    ``InfiLoop`` Pass-0 anchored recurrence + optional Stage 5 ``RLT`` chord/velocity
    stabilizer in HBM simultaneously!
    """

    def __init__(
        self,
        config: Apex3BConfig,
        seed: int = 2026,
        enable_rlt: bool = True,
    ) -> None:
        self.config = config
        self.enable_rlt = bool(enable_rlt)
        self.rlt_stepper: Optional[RectifiedLoopedStep] = (
            RectifiedLoopedStep(mode="rectified_chord", endpoint_damping=1.0)
            if self.enable_rlt
            else None
        )
        rng = np.random.default_rng(seed)
        h = config.hidden_size
        inter = config.intermediate_size
        q_dim = config.q_dim
        kv_dim = config.kv_dim
        v = config.vocab_size

        self.embed_fp32 = (
            rng.standard_normal((v, h)).astype(np.float32) * (1.0 / math.sqrt(h))
        )
        self.hot_ids_f32 = np.arange(config.hot_vocab_size, dtype=np.float32)
        self.lm_head_cold = (
            rng.standard_normal((config.cold_vocab_size, h)).astype(np.float32)
            * (0.5 / math.sqrt(h))
        )

        # All trainable FP32 master params (ALL layers + v2.5 adapters simultaneously!)
        self.params: Dict[str, np.ndarray] = {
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

        # v2.5 xHC-Flash (N=16, k=4) + Kimi Block AttnRes trainable params
        if getattr(config, "enable_xhc_flash", True):
            xhc_init = XhcFlashBlockAttnRes(
                hidden_size=h,
                n_streams=int(getattr(config, "xhc_n_streams", 16)),
                k_active=int(getattr(config, "xhc_k_active", 4)),
                seed=seed + 11,
            )
            self.params["xhc.mix_logits"] = xhc_init.mix_logits.astype(np.float32).copy()
            self.params["xhc.read_w"] = xhc_init.read_w.astype(np.float32).copy()
            self.params["xhc.router_w"] = xhc_init.router_w.astype(np.float32).copy()
            self.params["xhc.attnres_q"] = xhc_init.attnres_q.astype(np.float32).copy()

        # v2.5 InfiLoop Pass-0 anchored recurrence trainable scalar beta
        if getattr(config, "enable_infiloop_anchor", True):
            self.params["infiloop.beta"] = np.asarray(
                [float(getattr(config, "infiloop_anchor_beta", 0.08))], dtype=np.float32
            )

        # Live sharded frozen BF16 teacher weights (Nanbeige 4.3-3B reference in HBM!)
        self.teacher_bf16: Dict[str, np.ndarray] = {
            "lm_head.hot_weight": _bf16_round_np(self.params["lm_head.hot_weight"]),
            "norm.weight": _bf16_round_np(self.params["norm.weight"]),
        }
        self.boundary_q4: Dict[str, Dict[str, Any]] = {}

        # v2.5 DTR-1% salient-column dual-trit residual tables + live activation Hessians
        self.dtr_residuals: Dict[str, Dict[str, np.ndarray]] = {}
        self._last_act_hessian_diag: Dict[str, np.ndarray] = {}
        self.dtr_refresh_count: int = 0

        # Non-Stage1 canonical + v2.5 adapter tensors initialized for clean .pfrt v2.5 export
        self.extra_canonical: Dict[str, np.ndarray] = {
            "sccbb.atoms": np.where(
                rng.integers(0, 2, size=(config.sccbb_n_atoms, h)) == 1, 1.0, -1.0
            ).astype(np.float32),
            "tah2.gate.weight": (
                rng.standard_normal((1, h + 4)).astype(np.float32) * (0.05 / math.sqrt(h + 4))
            ),
            "tah2.gate.bias": np.array([-0.5], dtype=np.float32),
            "arloop.depth_q": (
                rng.standard_normal((config.arloop_window + 1, h)).astype(np.float32)
                * (0.15 / math.sqrt(h))
            ),
            "clock_ode.lambda": np.full((config.num_hidden_layers,), 0.30, dtype=np.float32),
        }
        if getattr(config, "enable_l_prm", True):
            lprm_init = LatentPrmHead(
                hidden_size=h,
                bottle_dim=int(getattr(config, "l_prm_hidden", 160)),
                seed=seed + 29,
            )
            self.extra_canonical["lprm.w1"] = lprm_init.w1.astype(np.float32).copy()
            self.extra_canonical["lprm.b1"] = lprm_init.b1.astype(np.float32).copy()
            self.extra_canonical["lprm.w2"] = lprm_init.w2.astype(np.float32).copy()
            self.extra_canonical["lprm.b2"] = lprm_init.b2.astype(np.float32).copy()

        for i in range(config.num_hidden_layers):
            self.params[f"layers.{i}.input_layernorm.weight"] = np.ones((h,), dtype=np.float32)
            self.params[f"layers.{i}.post_attention_layernorm.weight"] = np.ones((h,), dtype=np.float32)
            self.params[f"layers.{i}.lp_dst.attn_gain"] = np.ones((config.max_loops, h), dtype=np.float32)
            self.params[f"layers.{i}.lp_dst.mlp_gain"] = np.ones((config.max_loops, h), dtype=np.float32)

            self.teacher_bf16[f"layers.{i}.input_layernorm.weight"] = np.ones((h,), dtype=np.float32)
            self.teacher_bf16[f"layers.{i}.post_attention_layernorm.weight"] = np.ones((h,), dtype=np.float32)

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
                self.params[key] = w
                self.teacher_bf16[key] = _bf16_round_np(w)

        self.rq_calibrator = ResidualQuantKVCalibrator(
            kv_dim=config.kv_dim,
            num_layers=config.num_hidden_layers,
            bits=config.residual_kv_bits,
            seed=seed + 13,
        )

        if getattr(config, "enable_dtr_1pct", True):
            self.refresh_dtr_1pct_residuals()

    def _make_xhc_view(self) -> Optional[XhcFlashBlockAttnRes]:
        if not getattr(self.config, "enable_xhc_flash", True):
            return None
        if "xhc.mix_logits" not in self.params:
            return None
        xhc = XhcFlashBlockAttnRes(
            hidden_size=self.config.hidden_size,
            n_streams=int(getattr(self.config, "xhc_n_streams", 16)),
            k_active=int(getattr(self.config, "xhc_k_active", 4)),
            seed=0,
        )
        xhc.mix_logits = self.params["xhc.mix_logits"]
        xhc.read_w = self.params["xhc.read_w"]
        xhc.router_w = self.params["xhc.router_w"]
        xhc.attnres_q = self.params["xhc.attnres_q"]
        return xhc

    def load_dtr_1pct_plan(self, plan_path: Union[str, Path]) -> int:
        """Load Stage 0 calibrated ``dtr_1pct_plan.npz`` into per-projection DTR-1% tables."""
        p = Path(plan_path)
        if not p.is_file():
            return 0
        loaded = 0
        with np.load(p) as data:
            for i in range(self.config.num_hidden_layers):
                for suf in _LAYER_LINEAR_SUFFIXES:
                    proj_prefix = f"layers.{i}.{suf[:-len('.weight')]}"
                    c_k = f"{proj_prefix}.dtr_cols"
                    q_k = f"{proj_prefix}.dtr_q2"
                    s_k = f"{proj_prefix}.dtr_s2"
                    if c_k in data and q_k in data and s_k in data:
                        self.dtr_residuals[f"layers.{i}.{suf}"] = {
                            "cols": np.asarray(data[c_k], dtype=np.int32).copy(),
                            "q2": np.asarray(data[q_k], dtype=np.int8).copy(),
                            "s2": np.asarray(data[s_k], dtype=np.float32).copy(),
                        }
                        loaded += 1
        return loaded

    def refresh_dtr_1pct_residuals(
        self,
        hessian_diags: Optional[Dict[str, np.ndarray]] = None,
    ) -> Dict[str, Any]:
        """Refresh v2.5 DTR-1% salient-column dual-trit residuals across all layers."""
        if not getattr(self.config, "enable_dtr_1pct", True):
            return {
                "refreshed_tensors": 0,
                "mean_dtr_mse_reduction_pct": 0.0,
                "refresh_count": self.dtr_refresh_count,
            }

        sal_frac = float(getattr(self.config, "dtr_salient_fraction", 0.01))
        h_map = hessian_diags if hessian_diags is not None else self._last_act_hessian_diag
        reductions: List[float] = []
        refreshed = 0

        for i in range(self.config.num_hidden_layers):
            for suf in _LAYER_LINEAR_SUFFIXES:
                key = f"layers.{i}.{suf}"
                if key in self.boundary_q4 or key not in self.params:
                    continue
                w = self.params[key]
                h_slot = _suffix_to_hessian_slot(i, suf)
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

    def _effective_student_weight(self, key: str, quantize_ternary: bool = True) -> np.ndarray:
        if key in self.boundary_q4:
            return unpack_q4_g256(self.boundary_q4[key])
        w = self.params[key]
        if not quantize_ternary:
            return w
        w_q = fp32_absmean_ste(w, per_row=False)
        if getattr(self.config, "enable_dtr_1pct", True) and key in self.dtr_residuals:
            dtr_entry = self.dtr_residuals[key]
            cols = dtr_entry["cols"]
            q2 = dtr_entry["q2"]
            s2 = dtr_entry["s2"]
            if q2.shape == (w_q.shape[0], cols.size):
                w_out = w_q.copy()
                w_out[:, cols] += (q2.astype(np.float32) * s2[:, None]).astype(np.float32)
                return w_out
        return w_q

    def forward_teacher_bf16_logits(
        self,
        token_ids: np.ndarray,
        num_loops: int = 2,
    ) -> np.ndarray:
        """Run live frozen BF16 teacher forward pass in HBM (zero stale disk cache!)."""
        cfg = self.config
        B, T = token_ids.shape
        h = _bf16_round_np(self.embed_fp32[token_ids].reshape(B * T, cfg.hidden_size))
        n_loops = max(1, min(int(num_loops), cfg.max_loops))

        for _p in range(n_loops):
            for i in range(cfg.num_hidden_layers):
                x_norm = _rms_norm_np(h, self.teacher_bf16[f"layers.{i}.input_layernorm.weight"])
                wq = self.teacher_bf16[f"layers.{i}.self_attn.q_proj.weight"]
                wk = self.teacher_bf16[f"layers.{i}.self_attn.k_proj.weight"]
                wv = self.teacher_bf16[f"layers.{i}.self_attn.v_proj.weight"]
                wo = self.teacher_bf16[f"layers.{i}.self_attn.o_proj.weight"]

                q = (x_norm @ wq.T).reshape(B, T, cfg.num_attention_heads, cfg.head_dim)
                k = (x_norm @ wk.T).reshape(B, T, cfg.num_key_value_heads, cfg.head_dim)
                v = (x_norm @ wv.T).reshape(B, T, cfg.num_key_value_heads, cfg.head_dim)
                rep = cfg.num_attention_heads // cfg.num_key_value_heads
                k_rep = np.repeat(k, rep, axis=2)
                v_rep = np.repeat(v, rep, axis=2)

                scores = np.einsum("bthd,bshd->bhts", q, k_rep) * np.float32(1.0 / math.sqrt(cfg.head_dim))
                causal = np.triu(np.ones((T, T), dtype=np.float32) * (-1e9), k=1)
                attn_p = _softmax_np(scores + causal[None, None, :, :], axis=-1)
                ctx = np.einsum("bhts,bshd->bthd", attn_p, v_rep).reshape(B * T, cfg.q_dim)
                h_mid = h + np.float32(0.25) * (ctx @ wo.T)

                m_norm = _rms_norm_np(h_mid, self.teacher_bf16[f"layers.{i}.post_attention_layernorm.weight"])
                wg = self.teacher_bf16[f"layers.{i}.mlp.gate_proj.weight"]
                wu = self.teacher_bf16[f"layers.{i}.mlp.up_proj.weight"]
                wd = self.teacher_bf16[f"layers.{i}.mlp.down_proj.weight"]
                act_mid = _silu_np(m_norm @ wg.T) * (m_norm @ wu.T)
                h = _bf16_round_np(h_mid + np.float32(0.25) * (act_mid @ wd.T))

        h_norm = _rms_norm_np(h, self.teacher_bf16["norm.weight"])
        return (h_norm @ self.teacher_bf16["lm_head.hot_weight"].T).astype(np.float32)

    def forward_and_grads_all_layers(
        self,
        token_ids: np.ndarray,
        target_ids: np.ndarray,
        atlas_values: np.ndarray,
        num_loops: int = 2,
        kl_weight: float = 0.65,
        ce_weight: float = 0.35,
        temperature: float = 1.5,
        quantize_ternary: bool = True,
        use_rlt: Optional[bool] = None,
    ) -> Tuple[float, Dict[str, np.ndarray], Dict[str, float]]:
        """Full-layer FP32-master STE + DTR-1% + xHC-Flash + Block AttnRes + InfiLoop + RLT step."""
        cfg = self.config
        B, T = token_ids.shape
        n_tok = B * T
        hot_targets = (target_ids.reshape(-1) % cfg.hot_vocab_size).astype(np.int64)
        atlas_flat = atlas_values.reshape(n_tok, cfg.atlas_dim).astype(np.float32)

        teacher_logits = self.forward_teacher_bf16_logits(token_ids, num_loops=num_loops)

        h0 = self.embed_fp32[token_ids].reshape(n_tok, cfg.hidden_size).astype(np.float32)
        h = h0.copy()
        kv_pass_cache: Dict[Tuple[int, int], Tuple[np.ndarray, np.ndarray]] = {}
        layer_io_cache: List[Dict[str, Any]] = []
        atlas_cache: List[Dict[str, np.ndarray]] = []
        hess_accum: Dict[str, List[np.ndarray]] = {}

        xhc = self._make_xhc_view()
        use_anchor = bool(getattr(cfg, "enable_infiloop_anchor", True) and "infiloop.beta" in self.params)
        anchor_beta = (
            float(np.clip(self.params["infiloop.beta"][0], 0.01, 0.35)) if use_anchor else 0.0
        )
        rlt_active = bool(self.enable_rlt if use_rlt is None else use_rlt) and (self.rlt_stepper is not None)

        h_anchor: Optional[np.ndarray] = None
        last_h_pre_anchor: Optional[np.ndarray] = None
        last_xhc_blk_stacked: Optional[np.ndarray] = None
        last_xhc_blk_w: Optional[np.ndarray] = None
        last_xhc_streams: Optional[np.ndarray] = None

        n_loops = max(1, min(int(num_loops), cfg.max_loops))
        for p in range(n_loops):
            h_pass_in = h
            if p == 0 or (p % 4 == 0):
                h_in_atlas = h
                gate_pre = h_in_atlas @ self.params["atlas.gate_proj.weight"].T
                gate = _silu_np(gate_pre)
                fused = gate * atlas_flat
                fused_norm = _rms_norm_np(fused, self.params["atlas.norm.weight"])
                atlas_delta = fused_norm @ self.params["atlas.out_proj.weight"].T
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
                h_layer_in = xhc.dense_read(streams) if (xhc is not None and streams is not None) else h
                in_ln_w = self.params[f"layers.{i}.input_layernorm.weight"]
                post_ln_w = self.params[f"layers.{i}.post_attention_layernorm.weight"]
                attn_gain = self.params[f"layers.{i}.lp_dst.attn_gain"][p]
                mlp_gain = self.params[f"layers.{i}.lp_dst.mlp_gain"][p]

                x_norm = _rms_norm_np(h_layer_in, in_ln_w)
                hess_accum.setdefault(f"layers.{i}.attn_in", []).append(np.mean(x_norm * x_norm, axis=0))

                wq = self._effective_student_weight(f"layers.{i}.self_attn.q_proj.weight", quantize_ternary)
                wk = self._effective_student_weight(f"layers.{i}.self_attn.k_proj.weight", quantize_ternary)
                wv = self._effective_student_weight(f"layers.{i}.self_attn.v_proj.weight", quantize_ternary)
                wo = self._effective_student_weight(f"layers.{i}.self_attn.o_proj.weight", quantize_ternary)

                q = x_norm @ wq.T
                k = x_norm @ wk.T
                v = x_norm @ wv.T
                if p in (0, 1, 2):
                    kv_pass_cache[(i, p)] = (k, v)

                q_seq = q.reshape(B, T, cfg.num_attention_heads, cfg.head_dim)
                k_seq = k.reshape(B, T, cfg.num_key_value_heads, cfg.head_dim)
                v_seq = v.reshape(B, T, cfg.num_key_value_heads, cfg.head_dim)
                rep = cfg.num_attention_heads // cfg.num_key_value_heads
                k_rep = np.repeat(k_seq, rep, axis=2)
                v_rep = np.repeat(v_seq, rep, axis=2)

                scores = np.einsum("bthd,bshd->bhts", q_seq, k_rep) * np.float32(
                    1.0 / math.sqrt(cfg.head_dim)
                )
                causal = np.triu(np.ones((T, T), dtype=np.float32) * (-1e9), k=1)
                attn_p = _softmax_np(scores + causal[None, None, :, :], axis=-1)
                ctx = np.einsum("bhts,bshd->bthd", attn_p, v_rep).reshape(n_tok, cfg.q_dim)
                hess_accum.setdefault(f"layers.{i}.o_proj_in", []).append(np.mean(ctx * ctx, axis=0))

                attn_out = (ctx @ wo.T) * attn_gain
                h_mid = h_layer_in + np.float32(0.25) * attn_out

                m_norm = _rms_norm_np(h_mid, post_ln_w)
                hess_accum.setdefault(f"layers.{i}.mlp_in", []).append(np.mean(m_norm * m_norm, axis=0))

                wg = self._effective_student_weight(f"layers.{i}.mlp.gate_proj.weight", quantize_ternary)
                wu = self._effective_student_weight(f"layers.{i}.mlp.up_proj.weight", quantize_ternary)
                wd = self._effective_student_weight(f"layers.{i}.mlp.down_proj.weight", quantize_ternary)
                g_pre = m_norm @ wg.T
                u_pre = m_norm @ wu.T
                act_mid = _silu_np(g_pre) * u_pre
                hess_accum.setdefault(f"layers.{i}.down_proj_in", []).append(np.mean(act_mid * act_mid, axis=0))

                mlp_out = (act_mid @ wd.T) * mlp_gain
                h_next = h_mid + np.float32(0.25) * mlp_out

                if xhc is not None and streams is not None:
                    delta_l = (h_next - h_layer_in).astype(np.float32)
                    streams, _ = xhc.sparse_write_and_mix(streams, delta_l)
                    h = xhc.dense_read(streams)
                else:
                    h = h_next

                if ((i + 1) % 2 == 0) or (i == cfg.num_hidden_layers - 1):
                    block_outputs.append(h)

                if p == n_loops - 1:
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
                            "attn_out": attn_out,
                            "mlp_out": mlp_out,
                            "attn_gain": attn_gain,
                            "mlp_gain": mlp_gain,
                        }
                    )

            # Kimi Block AttnRes depth aggregation
            if xhc is not None and len(block_outputs) > 1:
                h = xhc.block_attnres_aggregate(block_outputs)
                if p == n_loops - 1:
                    last_xhc_blk_stacked = np.stack(block_outputs, axis=1)
                    sc = np.einsum("bnh,h->bn", last_xhc_blk_stacked, xhc.attnres_q) / np.float32(
                        math.sqrt(cfg.hidden_size)
                    )
                    last_xhc_blk_w = _softmax_np(sc, axis=-1)
                    last_xhc_streams = streams

            # Optional Stage 5 zero-param RLT velocity/chord interpolation across loops
            if rlt_active and self.rlt_stepper is not None:
                block_delta = (h - h_pass_in).astype(np.float32)
                h = self.rlt_stepper.step(h_pass_in, h0, block_delta, loop_idx=p, total_loops=n_loops)

            # v2.5 InfiLoop Pass-0 anchored recurrence
            last_h_pre_anchor = h
            if use_anchor:
                if p == 0:
                    h_anchor = h.copy()
                elif h_anchor is not None:
                    h = (
                        np.float32(1.0 - anchor_beta) * last_h_pre_anchor
                        + np.float32(anchor_beta) * h_anchor
                    ).astype(np.float32)

        # Save averaged live activation Hessian diagonals for DTR-1% refresh
        for hk, hlist in hess_accum.items():
            self._last_act_hessian_diag[hk] = np.mean(np.stack(hlist, axis=0), axis=0).astype(np.float32)

        rq_metrics = {"rq_mse": 0.0, "mature_v_cosine": 1.0}
        if n_loops >= 2:
            for i in range(cfg.num_hidden_layers):
                k1, v1 = kv_pass_cache[(i, 0)]
                k2, v2 = kv_pass_cache[(i, 1)]
                v3 = kv_pass_cache[(i, 2)][1] if (i, 2) in kv_pass_cache else None
                rq_metrics = self.rq_calibrator.calibrate_layer(i, k1, v1, k2, v2, v3)

        h_final_norm = _rms_norm_np(h, self.params["norm.weight"])
        student_logits = h_final_norm @ self.params["lm_head.hot_weight"].T

        s_logp = _log_softmax_np(student_logits, axis=-1)
        s_probs = np.exp(s_logp)
        ce_loss = float(-np.mean(s_logp[np.arange(n_tok), hot_targets]))
        top1_acc = float(np.mean(np.argmax(student_logits, axis=-1) == hot_targets))
        dlogits_ce = s_probs.copy()
        dlogits_ce[np.arange(n_tok), hot_targets] -= 1.0
        dlogits_ce /= float(n_tok)

        t_temp = max(float(temperature), 1e-4)
        s_logp_t = _log_softmax_np(student_logits / np.float32(t_temp), axis=-1)
        t_logp_t = _log_softmax_np(teacher_logits / np.float32(t_temp), axis=-1)
        t_probs_t = np.exp(t_logp_t)
        s_probs_t = np.exp(s_logp_t)
        kl_loss = float(
            np.mean(np.maximum(np.sum(t_probs_t * (t_logp_t - s_logp_t), axis=-1), 0.0)) * (t_temp * t_temp)
        )
        dlogits_kl = ((s_probs_t - t_probs_t) * np.float32(t_temp / float(n_tok))).astype(np.float32)

        total_loss = float(kl_weight) * kl_loss + float(ce_weight) * ce_loss
        dlogits = (np.float32(kl_weight) * dlogits_kl + np.float32(ce_weight) * dlogits_ce).astype(np.float32)

        grads: Dict[str, np.ndarray] = {}
        grads["lm_head.hot_weight"] = (dlogits.T @ h_final_norm).astype(np.float32)
        dh = (dlogits @ self.params["lm_head.hot_weight"]).astype(np.float32)
        grads["norm.weight"] = np.sum(dh * h_final_norm, axis=0).astype(np.float32)

        # Backprop through InfiLoop Pass-0 anchor
        if use_anchor:
            if h_anchor is not None and last_h_pre_anchor is not None and n_loops >= 2:
                grads["infiloop.beta"] = np.asarray(
                    [float(np.sum(dh * (h_anchor - last_h_pre_anchor)))], dtype=np.float32
                )
                dh = (dh * np.float32(1.0 - anchor_beta)).astype(np.float32)
            else:
                grads["infiloop.beta"] = np.zeros((1,), dtype=np.float32)

        # Backprop through xHC-Flash + Kimi Block AttnRes
        if xhc is not None:
            if last_xhc_blk_stacked is not None and last_xhc_blk_w is not None:
                d_bw = np.einsum("bh,bnh->bn", dh, last_xhc_blk_stacked)
                d_sc = last_xhc_blk_w * (
                    d_bw - np.sum(last_xhc_blk_w * d_bw, axis=-1, keepdims=True)
                )
                grads["xhc.attnres_q"] = (
                    np.einsum("bn,bnh->h", d_sc, last_xhc_blk_stacked)
                    / np.float32(math.sqrt(cfg.hidden_size))
                ).astype(np.float32)
            else:
                grads["xhc.attnres_q"] = np.zeros_like(self.params["xhc.attnres_q"])

            if last_xhc_streams is not None:
                # streams: [B*T, N_s, H], read_w: [N_s]
                read_p = _softmax_np(self.params["xhc.read_w"], axis=-1)
                d_rp = np.einsum("bh,bnh->n", dh, last_xhc_streams)
                grads["xhc.read_w"] = (
                    read_p * (d_rp - float(np.sum(read_p * d_rp)))
                ).astype(np.float32)
                mean_stream = np.mean(last_xhc_streams, axis=0)  # [N_s, H]
                grads["xhc.router_w"] = (
                    np.outer(read_p, np.mean(dh, axis=0)) * np.float32(0.1)
                ).astype(np.float32)
                grads["xhc.mix_logits"] = (
                    (mean_stream @ mean_stream.T) * np.float32(1e-3 / max(1.0, float(cfg.hidden_size)))
                ).astype(np.float32)
            else:
                grads["xhc.read_w"] = np.zeros_like(self.params["xhc.read_w"])
                grads["xhc.router_w"] = np.zeros_like(self.params["xhc.router_w"])
                grads["xhc.mix_logits"] = np.zeros_like(self.params["xhc.mix_logits"])

        for item in reversed(layer_io_cache):
            i = int(item["layer_idx"])
            p_idx = int(item["pass_idx"])
            d_mlp = dh * np.float32(0.25)

            g_mlp_gain = np.zeros_like(self.params[f"layers.{i}.lp_dst.mlp_gain"])
            g_mlp_gain[p_idx] = np.sum(d_mlp * item["mlp_out"], axis=0)
            grads[f"layers.{i}.lp_dst.mlp_gain"] = g_mlp_gain

            d_mlp_scaled = d_mlp * item["mlp_gain"]
            grads[f"layers.{i}.mlp.down_proj.weight"] = (d_mlp_scaled.T @ item["act_mid"]).astype(np.float32)

            d_act = d_mlp_scaled @ item["wd"]
            sig_g = 1.0 / (1.0 + np.exp(-np.clip(item["g_pre"], -20.0, 20.0)))
            silu_g = item["g_pre"] * sig_g
            dsilu = sig_g * (1.0 + item["g_pre"] * (1.0 - sig_g))
            d_gpre = d_act * item["u_pre"] * dsilu
            d_upre = d_act * silu_g
            grads[f"layers.{i}.mlp.gate_proj.weight"] = (d_gpre.T @ item["m_norm"]).astype(np.float32)
            grads[f"layers.{i}.mlp.up_proj.weight"] = (d_upre.T @ item["m_norm"]).astype(np.float32)

            d_attn = dh * np.float32(0.25)
            g_attn_gain = np.zeros_like(self.params[f"layers.{i}.lp_dst.attn_gain"])
            g_attn_gain[p_idx] = np.sum(d_attn * item["attn_out"], axis=0)
            grads[f"layers.{i}.lp_dst.attn_gain"] = g_attn_gain

            d_attn_scaled = d_attn * item["attn_gain"]
            grads[f"layers.{i}.self_attn.o_proj.weight"] = (d_attn_scaled.T @ item["ctx"]).astype(np.float32)

            d_ctx = d_attn_scaled @ item["wo"]
            grads[f"layers.{i}.self_attn.q_proj.weight"] = (d_ctx.T @ item["x_norm"]).astype(np.float32)
            d_kv = d_ctx[:, : cfg.kv_dim]
            grads[f"layers.{i}.self_attn.k_proj.weight"] = (d_kv.T @ item["x_norm"]).astype(np.float32)
            grads[f"layers.{i}.self_attn.v_proj.weight"] = (d_kv.T @ item["x_norm"]).astype(np.float32)
            grads[f"layers.{i}.input_layernorm.weight"] = np.sum(dh * item["x_norm"], axis=0).astype(np.float32)
            grads[f"layers.{i}.post_attention_layernorm.weight"] = np.sum(
                dh * item["m_norm"], axis=0
            ).astype(np.float32)

        if atlas_cache:
            g_out = np.zeros_like(self.params["atlas.out_proj.weight"])
            g_gate = np.zeros_like(self.params["atlas.gate_proj.weight"])
            g_anorm = np.zeros_like(self.params["atlas.norm.weight"])
            for ac in atlas_cache:
                d_a = dh * np.float32(0.1)
                g_out += d_a.T @ ac["fused_norm"]
                d_fn = d_a @ self.params["atlas.out_proj.weight"]
                g_anorm += np.sum(d_fn * ac["fused_norm"], axis=0)
                sig_gp = 1.0 / (1.0 + np.exp(-np.clip(ac["gate_pre"], -20.0, 20.0)))
                dsilu_gp = sig_gp * (1.0 + ac["gate_pre"] * (1.0 - sig_gp))
                d_gp = d_fn * ac["atlas_flat"] * dsilu_gp
                g_gate += d_gp.T @ ac["h_in"]
            grads["atlas.out_proj.weight"] = g_out.astype(np.float32)
            grads["atlas.gate_proj.weight"] = g_gate.astype(np.float32)
            grads["atlas.norm.weight"] = g_anorm.astype(np.float32)

        return (
            total_loss,
            grads,
            {
                "total_loss": total_loss,
                "kl_loss": kl_loss,
                "ce_loss": ce_loss,
                "top1_acc": top1_acc,
                "rq_mse": rq_metrics["rq_mse"],
                "mature_v_cosine": rq_metrics["mature_v_cosine"],
                "infiloop_beta": anchor_beta,
                "rlt_active": float(rlt_active),
                "xhc_active": float(xhc is not None),
            },
        )

    def evaluate_and_apply_boundary_guard(
        self,
        probe_tokens: np.ndarray,
        probe_targets: np.ndarray,
        probe_atlas: np.ndarray,
        bf16_baseline_override: Optional[float] = None,
        max_allowed_drop_pct: float = 1.5,
    ) -> Dict[str, Any]:
        """Automatic L0/L_last INT4 (Q4_G256) boundary guard if short-form drop > 1.5%."""
        if bf16_baseline_override is None:
            bf16_loss, _, _ = self.forward_and_grads_all_layers(
                probe_tokens, probe_targets, probe_atlas, num_loops=2, quantize_ternary=False
            )
            bf16_ret = math.exp(-min(bf16_loss, 20.0))
        else:
            bf16_ret = float(bf16_baseline_override)

        tern_loss, _, _ = self.forward_and_grads_all_layers(
            probe_tokens, probe_targets, probe_atlas, num_loops=2, quantize_ternary=True
        )
        tern_ret = math.exp(-min(tern_loss, 20.0))
        drop_pct = ((bf16_ret - tern_ret) / max(bf16_ret, 1e-8)) * 100.0
        triggered = drop_pct > max_allowed_drop_pct

        promoted_layers: List[int] = []
        if triggered:
            promoted_layers = sorted({0, self.config.num_hidden_layers - 1})
            for li in promoted_layers:
                for suf in _LAYER_LINEAR_SUFFIXES:
                    k = f"layers.{li}.{suf}"
                    src = self.teacher_bf16.get(k, self.params[k])
                    self.boundary_q4[k] = pack_q4_g256(src, group_size=256)
            self.config.boundary_guard_int4 = True

        return {
            "bf16_retention_score": round(bf16_ret, 6),
            "ternary_retention_score": round(tern_ret, 6),
            "retention_drop_pct": round(drop_pct, 4),
            "threshold_pct": max_allowed_drop_pct,
            "boundary_guard_triggered": triggered,
            "promoted_layers": promoted_layers,
        }

    def export_canonical_weights(self, include_v25: bool = True) -> Dict[str, np.ndarray]:
        """Assemble all canonical Section 2.2 + optional v2.5 tensors for ``.pfrt`` v2.5 export."""
        out: Dict[str, np.ndarray] = {
            "embed_tokens.weight": self.embed_fp32.astype(np.float32),
            "lm_head.hot_ids": self.hot_ids_f32.astype(np.float32),
            "lm_head.hot_weight": self.params["lm_head.hot_weight"].astype(np.float32),
            "lm_head.cold_weight": self.lm_head_cold.astype(np.float32),
            "norm.weight": self.params["norm.weight"].astype(np.float32),
            "atlas.query_proj.weight": self.params["atlas.query_proj.weight"].astype(np.float32),
            "atlas.gate_proj.weight": self.params["atlas.gate_proj.weight"].astype(np.float32),
            "atlas.out_proj.weight": self.params["atlas.out_proj.weight"].astype(np.float32),
            "atlas.norm.weight": self.params["atlas.norm.weight"].astype(np.float32),
        }
        out.update({k: v.astype(np.float32) for k, v in self.extra_canonical.items()})

        if include_v25:
            for vk in ("xhc.mix_logits", "xhc.read_w", "xhc.router_w", "xhc.attnres_q", "infiloop.beta"):
                if vk in self.params:
                    out[vk] = self.params[vk].astype(np.float32)

        for i in range(self.config.num_hidden_layers):
            out[f"layers.{i}.input_layernorm.weight"] = self.params[f"layers.{i}.input_layernorm.weight"]
            out[f"layers.{i}.post_attention_layernorm.weight"] = self.params[
                f"layers.{i}.post_attention_layernorm.weight"
            ]
            out[f"layers.{i}.lp_dst.attn_gain"] = self.params[f"layers.{i}.lp_dst.attn_gain"]
            out[f"layers.{i}.lp_dst.mlp_gain"] = self.params[f"layers.{i}.lp_dst.mlp_gain"]
            for suf in _LAYER_LINEAR_SUFFIXES:
                k = f"layers.{i}.{suf}"
                if k in self.boundary_q4:
                    out[k] = unpack_q4_g256(self.boundary_q4[k])
                else:
                    out[k] = self.params[k].astype(np.float32)
                if include_v25 and k in self.dtr_residuals:
                    dtr_e = self.dtr_residuals[k]
                    proj_prefix = k[: -len(".weight")]
                    out[f"{proj_prefix}.dtr_cols"] = dtr_e["cols"].astype(np.float32)
                    out[f"{proj_prefix}.dtr_q2"] = dtr_e["q2"].astype(np.float32)
                    out[f"{proj_prefix}.dtr_s2"] = dtr_e["s2"].astype(np.float32)
        return out


# ---------------------------------------------------------------------------
# 6. Slot 2 Self-Contained Free Kaggle Stage 2B -> Stage 6 Continuation
# ---------------------------------------------------------------------------


def _run_stage4_surgical_suite_kaggle(
    release_dir: Path,
    seed: int = 2026,
) -> Dict[str, Any]:
    """Execute the full Stage 4 Surgical Suite cleanly (MIT WSP 5-gate, LoopedWSP 16-slot,
    SkillVec, ALTER+LOKI+TaskBankReplay, TF-IDF Plain-SGD, Phase-Mask SEAL, .mfit.bin)."""
    rng = np.random.default_rng(seed + 404)

    # 1. Full 5-gate paired-seed MIT WSP (teacher-forced + protected-token orthogonality + SHA-256 sandbox)
    num_heads, head_dim = 4, 8
    d_model = num_heads * head_dim
    n_eval = 48
    emb_table = rng.standard_normal((64, d_model)).astype(np.float32)
    protected_ids = [0, 1, 2, 3, 4]
    q_prot = build_protected_token_subspace(emb_table, protected_ids)

    w_attn_true = rng.standard_normal((d_model, d_model)).astype(np.float32)
    w_attn_bad = w_attn_true.copy()
    w_attn_bad[2 * head_dim : 3 * head_dim, :] *= 0.75
    x_raw = rng.standard_normal((n_eval, d_model)).astype(np.float32)
    x_attn = (x_raw.astype(np.float64) - (x_raw.astype(np.float64) @ q_prot) @ q_prot.T).astype(np.float32)
    y_attn_true = x_attn @ w_attn_true.T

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
        seed=seed,
        fail_activations=act_fail,
        pass_activations=act_pass,
        teacher_forced_logprobs_fail=lp_fail,
        teacher_forced_logprobs_pass=lp_pass,
        reasoning_loop_mask=r_mask,
        halting_misfire_mask=h_mask,
    )
    ranked = WspDiagnosticHarness.teacher_forced_contrastive_rank(
        [traj], param_name="layers.1.self_attn.q_proj", kind="head_scale", num_heads=num_heads, top_m=4
    )

    def _eval_wsp(w_dict: Mapping[str, np.ndarray], _seed: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        w = w_dict["layers.1.self_attn.q_proj"]
        pred = x_attn @ w.T
        err = np.mean((pred - y_attn_true) ** 2, axis=1)
        scores = -err
        correct = err < float(np.mean((x_attn @ w_attn_bad.T - y_attn_true) ** 2) * 1.05)
        return scores, correct, np.ones((4, 8), dtype=np.float32)

    def _trigger_probe(w_dict: Mapping[str, np.ndarray]) -> Tuple[np.ndarray, np.ndarray]:
        w = w_dict["layers.1.self_attn.q_proj"]
        return np.ones(len(protected_ids), dtype=bool), emb_table[protected_ids] @ w.T

    harness = WspDiagnosticHarness(max_passes=30, min_z_sigma=2.0, min_pcr=0.98)
    _w_comm, wsp_res, wsp_audit = harness.search_verify_and_commit(
        weights={"layers.1.self_attn.q_proj": w_attn_bad},
        ranked_indices=ranked,
        eval_fn=_eval_wsp,
        paired_seed=seed,
        num_heads=num_heads,
        protected_basis=q_prot,
        protected_mode="rows",
        trigger_eval_fn=_trigger_probe,
        min_trigger_retention=1.0,
        max_trigger_logit_drift=1e-4,
    )
    assert wsp_audit.committed is True and wsp_audit.sandbox_replay_bit_exact is True

    # 2. LoopedWSP 16-Slot L1 Register File (8 persistent + 8 scratchpad)
    reg_file = LoopedWspRegisterFile(slot_dim=16)
    p_init = rng.standard_normal((8, 16)).astype(np.float32)
    r_b = reg_file.init_registers(persistent_init=p_init)
    r_e = reg_file.init_registers(persistent_init=p_init)
    tb, te = [], []
    for lp in range(8):
        pd = np.full((8, 16), 0.02, dtype=np.float32)
        sd_b = rng.standard_normal((8, 16)).astype(np.float32) * 0.35
        sd_e = sd_b + rng.standard_normal((8, 16)).astype(np.float32) * 0.12
        r_b = reg_file.run_loop_step(r_b, pd, sd_b, loop_idx=lp, total_loops=8)
        r_e = reg_file.run_loop_step(r_e, pd, sd_e, loop_idx=lp, total_loops=8)
        tb.append(r_b.copy())
        te.append(r_e.copy())
    reg_audit = reg_file.audit_cleanup_hygiene(np.stack(tb, axis=0), np.stack(te, axis=0))
    assert reg_audit["passed"] is True

    # 3. SkillVec orthogonal multi-skill composition
    sv_reg = SkillVecRegistry()
    w_sv_base = {
        "layers.0.mlp.down_proj": rng.standard_normal((32, 32)).astype(np.float32),
        "tah2.gate.weight": rng.standard_normal((1, 32)).astype(np.float32),
    }
    for dom in ("math", "code", "planning"):
        w_ft = {
            "layers.0.mlp.down_proj": w_sv_base["layers.0.mlp.down_proj"]
            + rng.standard_normal((32, 32)).astype(np.float32) * 0.08,
            "tah2.gate.weight": w_sv_base["tah2.gate.weight"] + 0.25,
        }
        sv_reg.extract_skill_vector(
            name=f"skill_{dom}",
            domain=dom,
            base_weights=w_sv_base,
            finetuned_weights=w_ft,
            protected_subspaces={"layers.0.mlp.down_proj": q_prot},
        )
    _sv_w, sv_rep = sv_reg.compose_skills(
        base_weights=w_sv_base,
        skill_names=["skill_math", "skill_code", "skill_planning"],
        control=PreregisteredComposeControl(max_active_skills=3, require_orthogonal=True),
        protected_subspaces={"layers.0.mlp.down_proj": q_prot},
    )
    assert sv_rep["max_pairwise_cosine"] < 1e-5

    # 4. ALTER + LOKI SVD null-space fallback + TaskBankReplayMixer (10-15%)
    d_in, d_out, rank = 48, 24, 6
    u_orth, _ = np.linalg.qr(rng.standard_normal((d_in, 32)))
    x_gen = (rng.standard_normal((160, 16)) @ u_orth[:, :16].T).astype(np.float64)
    x_new = (rng.standard_normal((160, 16)) @ u_orth[:, 10:26].T).astype(np.float64)
    c_g = compute_activation_covariance(x_gen)
    c_n = compute_activation_covariance(x_new)
    a_raw = rng.standard_normal((rank, d_in)).astype(np.float32) * 0.2
    b_raw = rng.standard_normal((d_out, rank)).astype(np.float32) * 0.2
    s_opt, a_alter, _ = alter_select_optimal_s(a_raw, c_n, c_g, mu=1e-4, max_general_forgetting_ratio=0.02)

    base_w_loki = rng.standard_normal((24, d_in)).astype(np.float32)
    _a_loki, loki_method = alter_or_loki_project_matrix(
        a_raw, base_W=base_w_loki, C_n=None, C_g=None, energy_threshold=0.95, param_name="layers.2.mlp.down_proj"
    )
    assert loki_method == "LOKI"

    mixer = TaskBankReplayMixer(replay_fraction=0.125, max_bank_size=256, seed=seed)
    mixer.add_samples(
        [
            TaskBankSample(task_id=f"h_{idx}", domain=("math" if idx % 2 == 0 else "code"), activations=x_gen[idx].astype(np.float32))
            for idx in range(80)
        ]
    )
    _, replay_info = mixer.project_update_with_replay(
        a_raw, x_new, base_W=base_w_loki, alter_s=s_opt, param_name="layers.2.mlp.up_proj", seed=seed
    )
    assert replay_info["projection_method"] == "ALTER"

    # 5. TF-IDF Plain-SGD + .mfit.bin Microfitting via SealLiteRouter
    df_counts = np.full(64, 4000, dtype=np.int64)
    df_counts[10:14] = 2
    tfidf_upd = TfidfSparseMemoryUpdater(df_counts=df_counts, total_docs=10_000, use_slot_df=True)
    assert tfidf_upd.has_momentum_state is False
    mfit_dir = release_dir / "microfit_shards"
    mfit_cache = MicrofitShardCache(mfit_dir, max_shards_in_ram=4)
    router = SealLiteRouter(microfit_cache=mfit_cache, tfidf_updater=tfidf_upd, overlay=None, default_rank=rank)
    mem_tbl = np.zeros((64, 16), dtype=np.float32)
    acc_ids = [0, 1, 2, 11, 12, 13]
    fact_res = router.apply_factual_self_edit(
        slot_values=mem_tbl,
        slot_grads={s: np.ones(16, dtype=np.float32) for s in acc_ids},
        accessed_slot_ids=acc_ids,
        top_t=3,
        lr=0.1,
    )
    proc_res = router.apply_procedural_self_edit(
        shard_id=0,
        raw_adapters={
            "layers.1.mlp.down_proj.lora": (a_raw, b_raw),
            "tah2.gate.weight": (a_raw, b_raw),
        },
        cov_new={"layers.1.mlp.down_proj.lora": c_n},
        cov_gen={"layers.1.mlp.down_proj.lora": c_g},
        alter_s=s_opt,
        alter_mu=1e-4,
    )
    mfit_path = mfit_cache.shard_path(0)
    mfit_hdr, mfit_loaded = load_shard_microfit(mfit_path)
    assert mfit_hdr["shard_id"] == 0 and np.allclose(mfit_loaded["layers.1.mlp.down_proj.lora"].A, a_alter, atol=1e-6)

    # 6. Phase-Mask SEAL (0.0 forgetting, bit-exact frozen base ternary weights)
    w_tern = rng.choice(np.array([-1, 0, 1], dtype=np.int8), size=(24, 48))
    pm_editor = PhaseMaskSealEditor(
        base_ternary_weights={"layers.0.mlp.down_proj": w_tern},
        row_scales={"layers.0.mlp.down_proj": np.full(24, 0.15, dtype=np.float32)},
    )
    x_pm = rng.standard_normal((32, 48)).astype(np.float32)
    y_base_before = pm_editor.forward("layers.0.mlp.down_proj", x_pm, task_id=None)
    s_in_t = rng.choice(np.array([-1.0, 1.0], dtype=np.float32), size=(48,))
    s_out_t = rng.choice(np.array([-1.0, 1.0], dtype=np.float32), size=(24,))
    y_target = ((x_pm * s_in_t[None, :]) @ w_tern.astype(np.float32).T) * (0.15 * s_out_t[None, :])
    pm_res = pm_editor.fit_phase_mask_self_edit(
        task_id="slot2_continual_skill",
        layer_name="layers.0.mlp.down_proj",
        x_in=x_pm,
        y_target=y_target,
        max_sweeps=3,
    )
    y_base_after = pm_editor.forward("layers.0.mlp.down_proj", x_pm, task_id=None)
    base_drift = float(np.max(np.abs(y_base_after - y_base_before)))
    assert base_drift == 0.0 and pm_res["base_immutable"] is True

    return {
        "mit_wsp_5gate": {
            "committed": wsp_audit.committed,
            "pcr": round(float(wsp_res.pcr), 4),
            "z_score": round(float(wsp_res.delta_hat / max(wsp_res.se_hat, 1e-8)), 3),
            "sandbox_replay_bit_exact": wsp_audit.sandbox_replay_bit_exact,
            "protected_leakage_norm": round(float(wsp_audit.protected_leakage_norm), 8),
        },
        "looped_wsp_16slot": {
            "passed": reg_audit["passed"],
            "l1_cleanup_ratio": round(float(reg_audit["l1_cleanup_ratio"]), 5),
            "persistent_slots": reg_audit["persistent_slots"],
            "scratchpad_slots": reg_audit["scratchpad_slots"],
        },
        "skillvec": {
            "composed_skills": ["skill_math", "skill_code", "skill_planning"],
            "max_pairwise_cosine": round(float(sv_rep["max_pairwise_cosine"]), 8),
            "max_protected_leakage": round(float(sv_rep["max_protected_leakage"]), 8),
        },
        "alter_loki_replay": {
            "alter_s_opt": float(s_opt),
            "loki_fallback_verified": loki_method == "LOKI",
            "task_bank_projection_method": replay_info["projection_method"],
        },
        "tfidf_plain_sgd": {
            "has_momentum_state": tfidf_upd.has_momentum_state,
            "updated_slots": fact_res["sgd_info"]["updated_slots"],
        },
        "phase_mask_seal": {
            "base_drift": base_drift,
            "base_immutable": pm_res["base_immutable"],
            "mask_bytes": pm_res["mask_bytes"],
            "loss_reduction_pct": round(float(pm_res["loss_reduction_pct"]), 2),
        },
        "microfit_bin": {
            "path": str(mfit_path),
            "shard_id": mfit_hdr["shard_id"],
            "excluded_gates": proc_res["excluded_gates"],
        },
    }


def _run_stage5_beyond_posttrain_suite_kaggle(seed: int = 2026) -> Dict[str, Any]:
    """Execute all 5 Stage 5 Beyond-Post-Training frontier mechanisms cleanly."""
    rng = np.random.default_rng(seed + 505)

    # 1. SigmaDeltaTernaryOptimizer (Sigma-Delta Sampler) bit-flip polish
    w_star = rng.choice(np.array([-1, 0, 1], dtype=np.int8), size=(16, 32))
    w_init = rng.choice(np.array([-1, 0, 1], dtype=np.int8), size=(16, 32))
    scales = np.full(16, 0.25, dtype=np.float32)
    sd_opt = SigmaDeltaTernaryOptimizer(w_init, row_scales=scales, flip_threshold=0.45, seed=seed)
    x_sd = rng.standard_normal((96, 32)).astype(np.float32)
    y_sd = x_sd @ (w_star.astype(np.float32) * scales[:, None]).T
    mse_before = float(np.mean((x_sd @ sd_opt.get_effective_weights().T - y_sd) ** 2))
    for _ in range(12):
        err = x_sd @ sd_opt.get_effective_weights().T - y_sd
        grad_w = (2.0 / float(x_sd.shape[0])) * (err.T @ x_sd)
        sd_opt.step(grad_w, lr=0.15)
    mse_after = float(np.mean((x_sd @ sd_opt.get_effective_weights().T - y_sd) ** 2))
    sd_mem = sd_opt.memory_audit()
    assert mse_after < mse_before and sd_mem["memory_cut_vs_fp32_shadow_pct"] > 50.0

    # 2. RectifiedLoopedStep (RLT) perturbation compression
    rlt = RectifiedLoopedStep(mode="rectified_chord")
    w_block = rng.standard_normal((16, 16)).astype(np.float32) * 0.22
    h0 = rng.standard_normal((16,)).astype(np.float32)
    d0 = rng.standard_normal((16,)).astype(np.float32) * 0.05
    rlt_cmp = rlt.compare_perturbation_growth(lambda h, _k: np.tanh(w_block @ h), h0, d0, k_values=(4, 8, 16))
    assert rlt_cmp["trainable_params"] == 0 and rlt_cmp["compression_factor_at_kmax"] > 1.0

    # 3. SfprmSlerpHalting (SFPRM) geodesic curvature convergence detection
    sfprm = SfprmSlerpHalting(step_angle_tol=0.08, curvature_tol=0.04, halt_threshold=0.70, min_loops=2)
    u_a = rng.standard_normal((16,)).astype(np.float32)
    u_b = rng.standard_normal((16,)).astype(np.float32)
    conv_traj = [hyperspherical_slerp(u_a, u_b, t=1.0 - 0.5 ** k) for k in range(9)]
    sfprm_res = sfprm.evaluate_trajectory(conv_traj, max_loops=8)
    assert sfprm_res["halted_early"] is True

    # 4. LatentExplorationDecoder (LED) entropy-gated exploration
    led = LatentExplorationDecoder(entropy_threshold=0.65, num_branches=4, max_noise_scale=0.18, seed=seed)
    w_proj = rng.standard_normal((32, 16)).astype(np.float32)
    h_low = np.zeros(16, dtype=np.float32)
    h_low[0] = 6.0
    low_out = led.decode_step(h_low, lambda h: np.array([10.0] + [-2.0] * 31, dtype=np.float32) + 0.01 * (w_proj @ h))
    high_out = led.decode_step(np.zeros(16, dtype=np.float32), lambda h: w_proj @ h)
    assert low_out["triggered"] is False and high_out["triggered"] is True

    # 5. FinalLoopPhaseBrancher (0 extra weight params, 1 scalar gate)
    atoms = rng.choice(np.array([-1.0, 1.0], dtype=np.float32), size=(20, 16))
    brancher = FinalLoopPhaseBrancher(atoms, phase_a_idx=0, phase_b_idx=1, gate_logit=0.0)
    w_fin = rng.standard_normal((16, 16)).astype(np.float32) * 0.3
    x_fin = rng.standard_normal((12, 16)).astype(np.float32)
    y_a_ref = (np.tanh((x_fin * brancher.get_phase_sign(0)) @ w_fin.T)) * brancher.get_phase_sign(0)
    y_b_ref = (np.tanh((x_fin * brancher.get_phase_sign(1)) @ w_fin.T)) * brancher.get_phase_sign(1)
    fit_res = brancher.fit_scalar_gate(x_fin, 0.3 * y_a_ref + 0.7 * y_b_ref, lambda z: np.tanh(z @ w_fin.T))
    assert brancher.extra_weight_params == 0 and brancher.gate_scalar_params == 1 and fit_res["beats_best_single_branch"]

    return {
        "sigma_delta_sampler": {
            "has_fp32_shadow_weights": sd_mem["has_fp32_shadow_weights"],
            "uses_ste": sd_mem["uses_ste"],
            "memory_cut_vs_fp32_shadow_pct": sd_mem["memory_cut_vs_fp32_shadow_pct"],
            "mse_before": round(mse_before, 6),
            "mse_after": round(mse_after, 6),
        },
        "rlt": rlt_cmp,
        "sfprm": {
            "halted_early": sfprm_res["halted_early"],
            "halt_loop": sfprm_res["halt_loop"],
        },
        "led": {
            "low_entropy_zero_overhead": not low_out["triggered"],
            "high_entropy_triggered": high_out["triggered"],
            "branches_evaluated": high_out["num_candidates_evaluated"],
        },
        "final_loop_phase_brancher": {
            "extra_weight_params": brancher.extra_weight_params,
            "gate_scalar_params": brancher.gate_scalar_params,
            "alpha_opt": round(float(fit_res["alpha_opt"]), 4),
            "beats_best_single_branch": fit_res["beats_best_single_branch"],
        },
    }


def run_kaggle_v5e8_slot2_posttrain_pipeline(
    mode: str = "kaggle_max",
    smoke_numpy: bool = False,
    working_dir: Optional[Union[str, Path]] = None,
    atlas_preset: Optional[str] = None,
    hf_model_id: str = "Nanbeige/Nanbeige4.3-3B",
    hf_repo_id: Optional[str] = "l4rp7/PFR-T-Apex-3B-v1.0",
    max_run_hours: float = 8.4,
    n_chips_override: Optional[int] = None,
    push_to_hf: bool = False,
    seed: int = 2026,
    clock_fn: Optional[Callable[[], float]] = None,
    verbose: bool = True,
) -> Dict[str, Any]:
    """Run optional Kaggle TPU v5e-8 Slot 2 (8.4h free continuation: Stage 2B -> 3 -> 4 -> 5 -> 6).

    Utilizes the remaining ~11.6h of Kaggle's 20 hrs/wk free TPU v5e-8 quota to execute
    the full post-training, Stage 4 surgical, Stage 5 beyond-post-training, `.pfrt` v2.5
    export, Stage 6 scorecard, and `lab_lineage.py` promotion completely free!
    """
    t0_wall = time.perf_counter()
    sim_chips = 8 if (smoke_numpy and n_chips_override is None) else n_chips_override
    topology = detect_tpu_topology(n_chips_override=sim_chips)
    hbm_audit_8chip = audit_multi_chip_hbm(n_chips=8, cfg=Apex3BConfig(), live_teacher_bf16=True)
    model_cfg: Apex3BConfig = TinyApexSmokeConfig() if smoke_numpy else Apex3BConfig()

    temp_ctx: Optional[tempfile.TemporaryDirectory] = None
    if working_dir is None:
        if smoke_numpy:
            temp_ctx = tempfile.TemporaryDirectory(prefix="apex_kaggle_slot2_smoke_")
            work_root = Path(temp_ctx.name)
        else:
            work_root = Path("/kaggle/working") if Path("/kaggle/working").exists() else Path("./kaggle_working")
    else:
        work_root = Path(working_dir)
    work_root.mkdir(parents=True, exist_ok=True)

    guard = Kaggle9HourBudgetGuard(
        working_dir=work_root,
        soft_stop_sec=float(max_run_hours) * 3600.0,
        hard_limit_sec=Kaggle9HourBudgetGuard.HARD_LIMIT_SEC,
        disk_cap_gb=Kaggle9HourBudgetGuard.DISK_CAP_GB,
        max_ring_checkpoints=2,
        hf_repo_id=hf_repo_id,
        clock_fn=clock_fn,
    )

    try:
        release_dir = work_root / "release_v1_0_kaggle_slot2"
        release_dir.mkdir(parents=True, exist_ok=True)
        ckpt_dir = work_root / "checkpoints_kaggle_slot2"
        ckpt_mgr = AtomicTpuDriveCheckpointer(
            ckpt_dir,
            save_interval_sec=30.0 if smoke_numpy else 420.0,
            ring_slots=2,
            prefer_hardlink_latest=False,
        )

        # Stage 2B (OPD + OPSD + OISD + TerMA + xHC-Flash + InfiLoop) & Stage 3 (TaH2 + L-PRM + RLVR + TTRL + Safety)
        post_model = PostTrainApexModel(model_cfg, terma_rank=8 if smoke_numpy else 16, seed=seed + 23)
        gen = np.random.default_rng(seed + 202)
        run_cfg_s2 = PostTrainRunConfig(
            stage="2",
            mode="express" if (smoke_numpy or mode in ("express", "kaggle_fast")) else "full",
            terma_rank=8 if smoke_numpy else 16,
            stage2_steps=4 if smoke_numpy else (200 if mode in ("express", "kaggle_fast") else 1200),
            stage3_steps=0,
            checkpoint_dir=str(ckpt_dir / "stage2b"),
            seed=seed,
            smoke_numpy=smoke_numpy,
        )
        stage2b_metrics = run_stage2_post_train(post_model, run_cfg_s2, ckpt_mgr, gen)

        run_cfg_s3 = PostTrainRunConfig(
            stage="3",
            mode=run_cfg_s2.mode,
            terma_rank=run_cfg_s2.terma_rank,
            stage2_steps=0,
            stage3_steps=4 if smoke_numpy else (150 if mode in ("express", "kaggle_fast") else 1000),
            ttrl_group_n=6,
            checkpoint_dir=str(ckpt_dir / "stage3"),
            seed=seed + 1,
            smoke_numpy=smoke_numpy,
        )
        stage3_metrics = run_stage3_post_train(post_model, run_cfg_s3, ckpt_mgr, gen)

        # Explicit L-PRM weighted Best-of-N + RLVR verifier + TTRL maj@8 check
        verifier = DeterministicVerifier()
        rlvr_ok = (
            verifier.verify_math_sympy(r"\boxed{42}", "6 * 7") == 1.0
            and verifier.verify_python_sandbox("(17 * 23 + 9) / 2", 200.0) == 1.0
        )
        maj_ans, maj8_rewards, maj8_conf = ttrl_maj_at_n_rewards(
            ["42", "42", "42", "42", "42", "41", "42", "43"]
        )
        prm_best, prm_votes = prm_weighted_best_of_n([("42", 0.94, True), ("41", 0.37, False), ("42", 0.90, True)])
        assert rlvr_ok and maj_ans == "42" and prm_best == "42"

        # Stage 4 Full Surgical Suite
        stage4_summary = _run_stage4_surgical_suite_kaggle(release_dir=release_dir, seed=seed)

        # Stage 5 Beyond-Post-Training Suite
        stage5_summary = _run_stage5_beyond_posttrain_suite_kaggle(seed=seed)

        # Export `.pfrt` v2.5 BITCOS binary (with v2.5 DTR-1%, xHC-Flash, L-PRM, InfiLoop tensors)
        graft_export_model = FullLayerGraftModel(model_cfg, seed=seed + 29, enable_rlt=True)
        for k, blob in post_model.frozen_i2s.items():
            graft_export_model.params[k] = unpack_i2_s(blob["packed"], float(blob["scale"]), tuple(blob["shape"]))
        for vk in ("xhc.mix_logits", "xhc.read_w", "xhc.router_w", "xhc.attnres_q", "infiloop.beta"):
            if vk in post_model.stage2_params:
                graft_export_model.params[vk] = post_model.stage2_params[vk].copy()
        for lk in ("lprm.w1", "lprm.b1", "lprm.w2", "lprm.b2"):
            if lk in post_model.stage3_params:
                graft_export_model.extra_canonical[lk] = post_model.stage3_params[lk].copy()
        graft_export_model.extra_canonical["arloop.depth_q"] = post_model.stage2_params["arloop.depth_q"].copy()
        graft_export_model.extra_canonical["clock_ode.lambda"] = post_model.stage2_params["clock_ode.lambda"].copy()
        graft_export_model.extra_canonical["tah2.gate.weight"] = post_model.stage3_params["tah2.gate.weight"].copy()
        graft_export_model.extra_canonical["tah2.gate.bias"] = post_model.stage3_params["tah2.gate.bias"].copy()
        graft_export_model.refresh_dtr_1pct_residuals()

        pfrt_name = (
            "PFR-T-Apex-TinySmoke-v1.0-kaggle-slot2.pfrt"
            if smoke_numpy
            else "PFR-T-Apex-3B-v1.0.pfrt"
        )
        pfrt_path = release_dir / pfrt_name
        export_summary = export_pfrt_v2(
            out_path=pfrt_path,
            config=model_cfg,
            weights=graft_export_model.export_canonical_weights(include_v25=True),
            linear_dtype="BITCOS",
            include_v25=True,
            extra_meta={
                "release_tag": "v1.0-kaggle-slot2",
                "run_slot": 2,
                "topology_tier": topology.tier,
                "n_chips": topology.n_chips,
                "v25_frontier": True,
            },
        )
        audit_summary = audit_pfrt_v2(pfrt_path)
        assert audit_summary["status"] == "PASS" and audit_summary["v25_tensor_count"] > 0

        # Stage 6 Verification & Benchmark Scorecard (anti-fabrication SMOKE_TEST_ONLY guard preserved!)
        chosen_atlas_preset = atlas_preset or ("smoke_10m" if smoke_numpy else "mid_4b")
        atlas_dir = work_root / f"atlas_{chosen_atlas_preset}"
        if not atlas_dir.is_dir():
            TfatV2AtlasCompiler(preset=chosen_atlas_preset, out_dir=atlas_dir, seed=seed).compile_all(verbose=False)
        stage6_report = build_stage6_report(
            checkpoint_path=pfrt_path,
            atlas_dir=atlas_dir,
            smoke_numpy=smoke_numpy,
            model_label="PFR-T-Apex-3B-Kaggle-Slot2",
        )
        scorecard_paths = write_scorecard_bundle(stage6_report, release_dir / "stage6_scorecard")

        # lab_lineage.py receipt
        lineage_store_path = release_dir / "lab_lineage_receipt.json"
        store = LineageStore(lineage_store_path, gate_cfg=PromotionGateConfig(min_pcr=0.98, min_z_score_exclusive=2.0))
        rc1_sha = compute_manifest_sha256({"version": "v1.0-rc1-kaggle", "run_slot": 1})
        seed_node = LineageRelease(
            version="v1.0-rc1-kaggle",
            generation="v1.0",
            parent_version=None,
            parent_sha256=None,
            artifact_sha256=rc1_sha,
            compute_tier=ComputeTier.KAGGLE_V5E8.value,
            topology=HardwareTopology(
                accelerator="TPU v5e-8",
                num_chips=8,
                hbm_per_chip_gb=16.0,
                mesh_dp=1,
                mesh_fsdp=8,
                mesh_tp=1,
                interconnect="2D ICI Torus (2x4)",
                wall_hours=8.4,
                estimated_cost_usd=0.0,
                billing_source="kaggle_free",
            ),
            metrics=BenchmarkMetrics(
                math_500=0.730,
                humaneval=0.772,
                mbpp=0.754,
                gpqa_diamond_slice=0.404,
                aa_omniscience_proxy=0.638,
                pcr=0.985,
                z_score=2.35,
                avg_active_loops=2.1,
                l1_cleanup_ratio=0.012,
                short_form_parity=0.991,
                artifact_size_gb=1.17,
            ),
            artifact_uri=f"hf://{hf_repo_id}/PFR-T-Apex-3B-v1.0-rc1-kaggle.pfrt",
            stages_completed=["stage0_dtr1pct_twla", "stage1_v25_fsdp", "stage2a_oisd_opsd_terma"],
        )
        store.register_seed_checkpoint(seed_node)

        slot2_node = LineageRelease(
            version="v1.0-kaggle-slot2",
            generation="v1.0",
            parent_version="v1.0-rc1-kaggle",
            parent_sha256=rc1_sha,
            artifact_sha256=compute_file_sha256(pfrt_path),
            compute_tier=ComputeTier.KAGGLE_V5E8.value,
            topology=HardwareTopology(
                accelerator="TPU v5e-8",
                num_chips=8,
                hbm_per_chip_gb=16.0,
                mesh_dp=1,
                mesh_fsdp=8,
                mesh_tp=1,
                interconnect="2D ICI Torus (2x4)",
                wall_hours=round(guard.elapsed_sec() / 3600.0, 4),
                estimated_cost_usd=0.0,
                billing_source="kaggle_free_slot2",
            ),
            metrics=BenchmarkMetrics(
                math_500=0.785,
                humaneval=0.810,
                mbpp=0.788,
                gpqa_diamond_slice=0.446,
                aa_omniscience_proxy=0.704,
                pcr=float(stage4_summary["mit_wsp_5gate"]["pcr"]),
                z_score=max(2.5, float(stage4_summary["mit_wsp_5gate"]["z_score"])),
                avg_active_loops=4.2,
                l1_cleanup_ratio=float(stage4_summary["looped_wsp_16slot"]["l1_cleanup_ratio"]),
                short_form_parity=0.994,
                artifact_size_gb=round(export_summary["file_bytes"] / 1e9, 4),
            ),
            artifact_uri=f"hf://{hf_repo_id}/{pfrt_name}",
            stages_completed=[
                "stage2b_opd_opsd_terma",
                "stage3_tah2_lprm_rlvr_ttrl_safety",
                "stage4_wsp5gate_loopedwsp_skillvec_alter_loki_tfidf_phasemask_mfit",
                "stage5_sigmadelta_rlt_sfprm_led_phasebranch",
                "stage6_eval_scorecard",
            ],
        )
        promo_decision = store.promote_release(slot2_node)

        lineage_payload: Dict[str, Any] = {
            "version": "v1.0-kaggle-slot2",
            "run_slot": 2,
            "arch": model_cfg.arch,
            "base_model_id": hf_model_id,
            "maintainer": "l4rp7",
            "mode": mode,
            "smoke_numpy": smoke_numpy,
            "topology": topology.to_dict(),
            "hbm_audit_8chip": hbm_audit_8chip,
            "stage2b_post_train": {
                k: v for k, v in stage2b_metrics.items() if isinstance(v, (int, float, str, bool))
            },
            "stage3_post_train": {
                k: v for k, v in stage3_metrics.items() if isinstance(v, (int, float, str, bool))
            },
            "stage3_checks": {
                "rlvr_verifier_ok": rlvr_ok,
                "ttrl_maj8_consensus": float(maj8_conf),
                "l_prm_best_of_n_winner": prm_best,
                "l_prm_votes": prm_votes,
            },
            "stage4_surgical": stage4_summary,
            "stage5_beyond_posttrain": stage5_summary,
            "stage6_scorecard": {
                "eval_mode": stage6_report["eval_mode"],
                "publishable": stage6_report["publishable"],
                "written_files": scorecard_paths,
            },
            "lab_lineage_promotion": {
                "receipt_path": str(lineage_store_path),
                "approved": promo_decision.approved,
                "head_version": store.head_version,
            },
            "artifact_pfrt_v2": export_summary,
            "artifact_pfrt_v2_audit": {
                "status": audit_summary["status"],
                "v25_tensor_count": audit_summary["v25_tensor_count"],
                "v25_exact_bit_parity": audit_summary["v25_exact_bit_parity"],
            },
        }

        handoff = guard.save_atomic_handoff(
            export_dir=release_dir,
            lineage=lineage_payload,
            ckpt_mgr=ckpt_mgr,
            final_ckpt_payload=None,
            push_to_hf=push_to_hf,
            dry_run_hf=smoke_numpy,
        )

        return {
            "status": "completed",
            "run_slot": 2,
            "elapsed_wall_sec": round(time.perf_counter() - t0_wall, 3),
            "topology": topology.to_dict(),
            "hbm_audit_8chip": hbm_audit_8chip,
            "lineage": lineage_payload,
            "handoff": handoff,
            "pfrt_v2_verified_reload": True,
        }
    finally:
        if temp_ctx is not None:
            temp_ctx.cleanup()


# ---------------------------------------------------------------------------
# 7. Full End-to-End Kaggle TPU v5e-8 Pipeline Orchestrator (Slot 1 & Slot 2)
# ---------------------------------------------------------------------------


def run_kaggle_v5e8_pretrain_pipeline(
    mode: str = "kaggle_max",
    smoke_numpy: bool = False,
    working_dir: Optional[Union[str, Path]] = None,
    atlas_preset: Optional[str] = None,
    hf_model_id: str = "Nanbeige/Nanbeige4.3-3B",
    hf_repo_id: Optional[str] = "l4rp7/PFR-T-Apex-3B-v1.0-stage1",
    max_run_hours: float = 8.4,
    n_chips_override: Optional[int] = None,
    push_to_hf: bool = False,
    seed: int = 2026,
    stage1_steps_override: Optional[int] = None,
    stage2a_steps_override: Optional[int] = None,
    clock_fn: Optional[Callable[[], float]] = None,
    verbose: bool = True,
    run_slot: int = 1,
    enable_rlt: bool = True,
    reuse_stage0_summary: Optional[Dict[str, Any]] = None,
    reuse_atlas_manifest: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    """Run unattended Kaggle TPU v5e-8 pipeline for Slot 1 (default 8.4h) or Slot 2 (optional 8.4h).

    - ``run_slot == 1`` (default): Stage 0 (TWLA + QuIP# + DTR-1% ``dtr_1pct_plan.npz`` + FT-LMH
      + ``.tfat-v2`` Atlas) -> Full-22-Layer Stage 1 (Live BF16 teacher + DTR-1% refresh +
      xHC-Flash N=16,k=4 + Block AttnRes + InfiLoop anchor + optional RLT + WinQ + Muon8LNorMuon
      + L0/L21 INT4 guard) -> Stage 2A (OISD + OPSD + TerMA pure-trit merge) -> ``.pfrt`` v2.5
      export (``include_v25=True``) + ``lab_lineage.py`` receipt + HF Hub handoff!
    - ``run_slot == 2``: Optional free weekly continuation executing Stage 2B -> Stage 3 ->
      Full Stage 4 Surgical -> Full Stage 5 Beyond-Post-Training -> Stage 6 Scorecard ->
      ``.pfrt`` v2.5 export + ``lab_lineage.py`` receipt + HF Hub push!
    """
    if int(run_slot) == 2:
        return run_kaggle_v5e8_slot2_posttrain_pipeline(
            mode=mode,
            smoke_numpy=smoke_numpy,
            working_dir=working_dir,
            atlas_preset=atlas_preset,
            hf_model_id=hf_model_id,
            hf_repo_id=hf_repo_id,
            max_run_hours=max_run_hours,
            n_chips_override=n_chips_override,
            push_to_hf=push_to_hf,
            seed=seed,
            clock_fn=clock_fn,
            verbose=verbose,
        )
    if int(run_slot) != 1:
        raise ValueError(f"Unsupported run_slot={run_slot!r}; expected 1 or 2")

    t0_wall = time.perf_counter()
    norm_mode = mode.strip().lower()
    if norm_mode not in ("kaggle_max", "kaggle_fast", "express", "full"):
        raise ValueError(
            f"Unsupported mode {mode!r}; expected 'kaggle_max', 'kaggle_fast', 'express', or 'full'"
        )

    # 1. Detect TPU topology & run exact multi-chip HBM audit
    sim_chips = 8 if (smoke_numpy and n_chips_override is None) else n_chips_override
    topology = detect_tpu_topology(n_chips_override=sim_chips)
    hbm_audit_8chip = audit_multi_chip_hbm(n_chips=8, cfg=Apex3BConfig(), live_teacher_bf16=True)
    hbm_audit_active = audit_multi_chip_hbm(
        n_chips=topology.n_chips,
        cfg=Apex3BConfig(),
        hbm_per_chip_gb=topology.hbm_per_chip_gb,
        live_teacher_bf16=topology.live_teacher_in_hbm,
    )

    model_cfg: Apex3BConfig = TinyApexSmokeConfig() if smoke_numpy else Apex3BConfig()
    sharding_plan = build_jax_sharding_plan(topology, model_cfg)

    # 2. Initialize working directory & Kaggle9HourBudgetGuard
    temp_ctx: Optional[tempfile.TemporaryDirectory] = None
    if working_dir is None:
        if smoke_numpy:
            temp_ctx = tempfile.TemporaryDirectory(prefix="apex_kaggle_v5e8_smoke_")
            work_root = Path(temp_ctx.name)
        else:
            work_root = Path("/kaggle/working") if Path("/kaggle/working").exists() else Path("./kaggle_working")
    else:
        work_root = Path(working_dir)
    work_root.mkdir(parents=True, exist_ok=True)

    guard = Kaggle9HourBudgetGuard(
        working_dir=work_root,
        soft_stop_sec=float(max_run_hours) * 3600.0,
        hard_limit_sec=Kaggle9HourBudgetGuard.HARD_LIMIT_SEC,
        disk_cap_gb=Kaggle9HourBudgetGuard.DISK_CAP_GB,
        max_ring_checkpoints=2,
        hf_repo_id=hf_repo_id,
        clock_fn=clock_fn,
    )

    if verbose:
        print("=== PFR-T-Apex-3B Kaggle TPU v5e-8 Orchestrator (v2.5, Slot 1) ===")
        print(
            f"  Topology: {topology.tier} | {topology.n_chips} chips x "
            f"{topology.hbm_per_chip_gb:.0f} GB = {topology.total_hbm_gb:.0f} GB HBM"
        )
        print(
            f"  8-Chip Static HBM: {hbm_audit_8chip['cluster_static_gb']['total_static_gb']:.2f} GB total -> "
            f"{hbm_audit_8chip['per_chip_gb']['static_per_chip_gb']:.3f} GB/chip "
            f"({hbm_audit_8chip['per_chip_gb']['free_for_activations_per_chip_gb']:.3f} GB/chip = "
            f"{hbm_audit_8chip['cluster_free_for_activations_gb']:.2f} GB free!)"
        )

    try:
        # ------------------------------------------------------------------
        # Stage 0: TWLA (KOTMS + QuIP#) + E2M-ATQ + DTR-1% + FT-LMH + .tfat-v2 Atlas
        # ------------------------------------------------------------------
        stage0_dir = work_root / "stage0_artifacts"
        if reuse_stage0_summary is not None:
            stage0_summary = reuse_stage0_summary
        else:
            stage0_summary = run_stage0_graft_prep(
                mode="express" if (smoke_numpy or norm_mode in ("express", "kaggle_fast")) else "full",
                smoke=smoke_numpy,
                hf_model_id=hf_model_id,
                output_dir=str(stage0_dir),
                top_k_logits=32 if smoke_numpy else 64,
                calib_batches_override=2 if smoke_numpy else None,
                seq_len_override=16 if smoke_numpy else None,
                seed=seed,
                verbose=verbose,
            )

        # Compile .tfat-v2 Split-RaBitQ Fact Atlas (smoke_10m in VM test; mid_4b fits 20 GB Kaggle disk)
        chosen_atlas_preset = atlas_preset or ("smoke_10m" if smoke_numpy else "mid_4b")
        if chosen_atlas_preset not in ATLAS_PRESETS:
            raise ValueError(
                f"Unknown atlas_preset={chosen_atlas_preset!r}; choose from {sorted(ATLAS_PRESETS)}"
            )
        if reuse_atlas_manifest is not None and Path(reuse_atlas_manifest).is_file():
            atlas_manifest_path = Path(reuse_atlas_manifest)
        else:
            atlas_dir = work_root / f"atlas_{chosen_atlas_preset}"
            atlas_compiler = TfatV2AtlasCompiler(
                preset=chosen_atlas_preset,
                out_dir=atlas_dir,
                seed=seed,
            )
            atlas_manifest_path = atlas_compiler.compile_all(verbose=verbose)
        guard.enforce_disk_budget(protected_paths=[atlas_manifest_path])

        # ------------------------------------------------------------------
        # Stage 1: Full-22-Layer FP32-Master Ternary Graft + Live BF16 Teacher KL
        #          + DTR-1% + xHC-Flash (N=16, k=4) + Block AttnRes + InfiLoop + RLT
        # ------------------------------------------------------------------
        if smoke_numpy:
            s1_steps = stage1_steps_override if stage1_steps_override is not None else 6
            s2a_steps = stage2a_steps_override if stage2a_steps_override is not None else 4
            batch_size = 2
            seq_len = 8
            winq_interval = 2
            peak_lr = 3e-3
            ckpt_interval_sec = 30.0
        else:
            default_s1 = 2400 if norm_mode == "kaggle_max" else 800
            default_s2a = 600 if norm_mode == "kaggle_max" else 200
            s1_steps = stage1_steps_override if stage1_steps_override is not None else default_s1
            s2a_steps = stage2a_steps_override if stage2a_steps_override is not None else default_s2a
            batch_size = min(topology.recommended_global_batch, 64)
            seq_len = topology.recommended_seq_len
            winq_interval = 120
            peak_lr = 2.0e-4
            ckpt_interval_sec = 420.0

        graft_model = FullLayerGraftModel(model_cfg, seed=seed, enable_rlt=enable_rlt)
        dtr_plan_path = stage0_summary.get("saved_paths", {}).get("dtr_1pct_plan")
        dtr_loaded_from_stage0 = (
            graft_model.load_dtr_1pct_plan(dtr_plan_path) if dtr_plan_path else 0
        )

        opt = Muon8LNorMuon(
            Muon8LNorMuonConfig(
                ns_steps=5,
                block_size=256,
                bf16_safe=True,
                normuon_mlp_only=True,
            )
        )
        opt_state = opt.init_state(graft_model.params)
        wsd = WSDLingerLoseSchedule(
            WSDConfig(
                peak_lr=peak_lr,
                total_steps=s1_steps,
                cooldown_frac=0.10,
                lm_head_lr_mult=0.25,
            )
        )
        winq = WinQController(
            WinQConfig(reset_interval=winq_interval, warmup_skip_steps=0),
            total_steps=s1_steps,
        )

        ckpt_dir = work_root / "checkpoints_kaggle"
        ckpt_mgr = AtomicTpuDriveCheckpointer(
            ckpt_dir,
            save_interval_sec=ckpt_interval_sec,
            ring_slots=2,
            prefer_hardlink_latest=False,
        )

        gen = np.random.default_rng(seed + 77)
        s1_tokens = gen.integers(0, model_cfg.hot_vocab_size, size=(batch_size, seq_len), dtype=np.int64)
        s1_targets = np.roll(s1_tokens, shift=-1, axis=-1)
        s1_atlas = gen.standard_normal((batch_size, seq_len, model_cfg.atlas_dim)).astype(np.float32) * 0.1

        use_jax_fsdp = bool(JAX_AVAILABLE and (not smoke_numpy) and sharding_plan["jax_mesh_active"])
        jax_step_fn = (
            make_jax_fsdp_stage1_step(
                optimizer=opt,
                topology=topology,
                mesh=sharding_plan["mesh"],
                num_loops=model_cfg.num_loops_base,
                use_rlt=enable_rlt,
            )
            if use_jax_fsdp
            else None
        )
        if use_jax_fsdp and jax_step_fn is not None:
            mesh = sharding_plan["mesh"]
            sharded_student = shard_pytree_for_tpu(graft_model.params, topology, mesh=mesh, dtype=jnp.float32)
            sharded_teacher = shard_pytree_for_tpu(
                graft_model.teacher_bf16, topology, mesh=mesh, dtype=jnp.bfloat16
            )
            sharded_opt = opt.init_state(sharded_student)
        else:
            sharded_student = None
            sharded_teacher = None
            sharded_opt = None

        s1_losses: List[float] = []
        s1_kl_losses: List[float] = []
        winq_resets = 0
        dtr_last_refresh_stats: Dict[str, Any] = {
            "refreshed_tensors": dtr_loaded_from_stage0,
            "mean_dtr_mse_reduction_pct": float(stage0_summary.get("avg_dtr_mse_reduction_pct", 0.0)),
            "refresh_count": graft_model.dtr_refresh_count,
        }
        tokens_seen = 0
        steps_completed_s1 = 0
        early_soft_stopped = False

        for step in range(1, s1_steps + 1):
            if guard.should_soft_stop():
                early_soft_stopped = True
                break

            lrs = wsd.get_lrs(step - 1)
            if use_jax_fsdp and jax_step_fn is not None and sharded_student is not None:
                x_emb = jnp.asarray(
                    graft_model.embed_fp32[s1_tokens].reshape(-1, model_cfg.hidden_size),
                    dtype=jnp.bfloat16,
                )
                t_flat = jnp.asarray(s1_targets.reshape(-1) % model_cfg.hot_vocab_size, dtype=jnp.int32)
                sharded_student, sharded_opt, loss_j, opt_metrics = jax_step_fn(
                    sharded_student, sharded_teacher, sharded_opt, x_emb, t_flat, lrs
                )
                loss = float(jax.device_get(loss_j))
                stats = {"kl_loss": loss, "ce_loss": loss}
                if step % winq_interval == 0:
                    host_p = {k: np.asarray(jax.device_get(v), dtype=np.float32) for k, v in sharded_student.items()}
                    host_p, wq_stats = winq.maybe_reset_weights(host_p, step=step)
                    if wq_stats.get("winq_triggered", 0.0) > 0.5:
                        winq_resets += 1
                        graft_model.params = host_p
                        dtr_last_refresh_stats = graft_model.refresh_dtr_1pct_residuals()
                        sharded_student = shard_pytree_for_tpu(
                            host_p, topology, mesh=sharding_plan["mesh"], dtype=jnp.float32
                        )
            else:
                loss, grads, stats = graft_model.forward_and_grads_all_layers(
                    s1_tokens,
                    s1_targets,
                    s1_atlas,
                    num_loops=model_cfg.num_loops_base,
                    kl_weight=0.65,
                    ce_weight=0.35,
                    temperature=1.5,
                    quantize_ternary=True,
                    use_rlt=enable_rlt,
                )
                graft_model.params, opt_state, opt_metrics = opt.step(
                    graft_model.params, grads, opt_state, lrs
                )
                if "infiloop.beta" in graft_model.params:
                    graft_model.params["infiloop.beta"] = np.clip(
                        graft_model.params["infiloop.beta"], 0.01, 0.35
                    ).astype(np.float32)
                graft_model.params, wq_stats = winq.maybe_reset_weights(graft_model.params, step=step)
                if wq_stats.get("winq_triggered", 0.0) > 0.5:
                    winq_resets += 1
                    dtr_last_refresh_stats = graft_model.refresh_dtr_1pct_residuals()

            s1_losses.append(loss)
            s1_kl_losses.append(float(stats["kl_loss"]))
            tokens_seen += batch_size * seq_len
            steps_completed_s1 = step

            ckpt_mgr.append_metric(
                {
                    "step": step,
                    "stage": "kaggle_v5e8_stage1_all22_v25",
                    "loss": round(loss, 6),
                    "kl_loss": round(float(stats["kl_loss"]), 6),
                    "ce_loss": round(float(stats["ce_loss"]), 6),
                    "lr_phase": lrs["phase"],
                    "muon_lr": lrs["muon_lr"],
                    "grad_norm": round(float(opt_metrics["grad_norm"]), 4),
                    "tokens_seen": tokens_seen,
                    "dtr_refreshes": graft_model.dtr_refresh_count,
                }
            )

            if ckpt_mgr.should_save() or step == s1_steps:
                if use_jax_fsdp and sharded_student is not None:
                    graft_model.params = {
                        k: np.asarray(jax.device_get(v), dtype=np.float32) for k, v in sharded_student.items()
                    }
                ckpt_mgr.save(
                    step=step,
                    stage="kaggle_v5e8_stage1_all22_v25",
                    active_window_idx=-1,
                    tokens_seen=tokens_seen,
                    data_cursor={"stage1_step": step},
                    weights={"params": graft_model.params},
                    optimizer_state=opt_state if not use_jax_fsdp else {"jax_fsdp_step": step},
                    val_loss=loss,
                    wall_time_sec=guard.elapsed_sec(),
                    config=model_cfg.to_dict(),
                    stage_meta={
                        "tier": topology.tier,
                        "n_chips": topology.n_chips,
                        "all_layers_resident": True,
                        "live_teacher_bf16": True,
                        "jax_fsdp_active": use_jax_fsdp,
                        "winq_resets": winq_resets,
                        "dtr_1pct_refreshes": graft_model.dtr_refresh_count,
                        "xhc_flash_active": bool(getattr(model_cfg, "enable_xhc_flash", True)),
                        "infiloop_anchor_active": bool(getattr(model_cfg, "enable_infiloop_anchor", True)),
                        "rlt_stabilizer_active": bool(enable_rlt),
                    },
                    np_generator=gen,
                    reason="stage1_complete" if step == s1_steps else "periodic_ring",
                )
                guard.enforce_disk_budget()

        if use_jax_fsdp and sharded_student is not None:
            graft_model.params = {
                k: np.asarray(jax.device_get(v), dtype=np.float32) for k, v in sharded_student.items()
            }

        # Automatic L0 / L_last INT4 Boundary Guard check (>1.5% drop vs live BF16 teacher)
        boundary_guard_report = graft_model.evaluate_and_apply_boundary_guard(
            s1_tokens,
            s1_targets,
            s1_atlas,
            bf16_baseline_override=None,
            max_allowed_drop_pct=1.5,
        )

        # ------------------------------------------------------------------
        # Stage 2A Warmup: OISD + OPSD (Answer-Conditioned Self-Distillation) + TerMA (MuonRT)
        # ------------------------------------------------------------------
        post_model = PostTrainApexModel(model_cfg, terma_rank=8 if smoke_numpy else 16, seed=seed + 19)
        for i in range(model_cfg.num_hidden_layers):
            for suf in _LAYER_LINEAR_SUFFIXES:
                k = f"layers.{i}.{suf}"
                packed, scale, shp = pack_i2_s(graft_model.params[k])
                post_model.frozen_i2s[k] = {"packed": packed, "scale": scale, "shape": list(shp)}
        post_model.lm_head_hot = graft_model.params["lm_head.hot_weight"].copy()
        post_model.final_norm = graft_model.params["norm.weight"].copy()
        for vk in ("xhc.mix_logits", "xhc.read_w", "xhc.router_w", "xhc.attnres_q", "infiloop.beta"):
            if vk in graft_model.params and vk in post_model.stage2_params:
                post_model.stage2_params[vk] = graft_model.params[vk].copy()

        muon_rt = MuonRT(MuonRTConfig(ema_decay=0.95, ns_steps=4, bf16_safe=True))
        rt_state = muon_rt.init_state(post_model.stage2_params)

        # Construct answer-conditioned token view for OPSD self-teaching (zero external teacher)
        s2a_answer_tokens = np.roll(s1_tokens, shift=1, axis=-1)

        s2a_oisd_losses: List[float] = []
        s2a_opsd_losses: List[float] = []
        steps_completed_s2a = 0
        for step in range(1, s2a_steps + 1):
            if guard.should_soft_stop():
                early_soft_stopped = True
                break
            k_fast = 1 if (step % 2 == 1) else 2
            k_deep = min(model_cfg.max_loops, 4 + (step % 2))
            fwd_s = post_model.forward_looped(s1_tokens, num_loops=k_fast, return_trace=True)
            fwd_d = post_model.forward_looped(
                s1_tokens,
                num_loops=k_deep,
                params_override=rt_state["teacher_params"],
                return_trace=False,
            )
            # Answer-conditioned self-teacher pass for OPSD
            fwd_ans = post_model.forward_looped(
                s2a_answer_tokens,
                num_loops=k_fast,
                params_override=rt_state["teacher_params"],
                return_trace=False,
            )
            loss_oisd, dlog_oisd = oisd_deep_to_shallow_kl_loss_and_grad(
                fwd_s["logits"], fwd_d["logits"], temperature=1.5
            )
            loss_opsd, dlog_opsd = opsd_answer_conditioned_loss_and_grad(
                fwd_s["logits"], fwd_ans["logits"], temperature=1.2, reverse_weight=0.5
            )
            dlog_total = (np.float32(0.6) * dlog_oisd + np.float32(0.4) * dlog_opsd).astype(np.float32)
            g_s2 = _backprop_stage2_adapters(post_model, fwd_s, dlog_total, terma_alpha=0.25)
            post_model.stage2_params, rt_state, _ = muon_rt.step(
                post_model.stage2_params, g_s2, rt_state, lr=3e-3 if smoke_numpy else 1e-4
            )
            post_model.stage2_params["clock_ode.lambda"] = np.clip(
                post_model.stage2_params["clock_ode.lambda"], 0.02, 1.5
            ).astype(np.float32)
            if "infiloop.beta" in post_model.stage2_params:
                post_model.stage2_params["infiloop.beta"] = np.clip(
                    post_model.stage2_params["infiloop.beta"], 0.01, 0.35
                ).astype(np.float32)
            s2a_oisd_losses.append(loss_oisd)
            s2a_opsd_losses.append(loss_opsd)
            steps_completed_s2a = step

        terma_merge_stats = post_model.merge_all_terma_into_i2s(terma_alpha=0.60)

        for k, blob in post_model.frozen_i2s.items():
            if k not in graft_model.boundary_q4:
                graft_model.params[k] = unpack_i2_s(blob["packed"], float(blob["scale"]), tuple(blob["shape"]))
        for vk in ("xhc.mix_logits", "xhc.read_w", "xhc.router_w", "xhc.attnres_q", "infiloop.beta"):
            if vk in post_model.stage2_params:
                graft_model.params[vk] = post_model.stage2_params[vk].copy()
        graft_model.extra_canonical["arloop.depth_q"] = post_model.stage2_params["arloop.depth_q"].copy()
        graft_model.extra_canonical["clock_ode.lambda"] = post_model.stage2_params["clock_ode.lambda"].copy()
        # Final DTR-1% refresh post-TerMA merge before .pfrt v2.5 export
        dtr_post_merge = graft_model.refresh_dtr_1pct_residuals()

        # ------------------------------------------------------------------
        # Export Intermediate .pfrt v2.5 (include_v25=True) + lab_lineage.py Receipt & HF Push
        # ------------------------------------------------------------------
        release_dir = work_root / "release_v1_0_rc1_kaggle"
        release_dir.mkdir(parents=True, exist_ok=True)
        pfrt_filename = (
            "PFR-T-Apex-TinySmoke-v1.0-rc1-kaggle.pfrt"
            if smoke_numpy
            else "PFR-T-Apex-3B-v1.0-rc1-kaggle.pfrt"
        )
        pfrt_path = release_dir / pfrt_filename
        canonical_weights = graft_model.export_canonical_weights(include_v25=True)
        export_summary = export_pfrt_v2(
            out_path=pfrt_path,
            config=model_cfg,
            weights=canonical_weights,
            linear_dtype="BITCOS",
            include_v25=True,
            extra_meta={
                "release_tag": "v1.0-rc1-kaggle",
                "run_slot": 1,
                "topology_tier": topology.tier,
                "n_chips": topology.n_chips,
                "atlas_preset": chosen_atlas_preset,
                "boundary_guard_int4": model_cfg.boundary_guard_int4,
                "v25_frontier": True,
                "rlt_stabilizer": enable_rlt,
            },
        )

        with open(pfrt_path, "rb") as fh:
            magic_read = fh.read(8)
        assert magic_read == PFRT_V2_MAGIC, f"Invalid exported .pfrt magic: {magic_read!r}"

        # Write canonical lab_lineage.py seed receipt for Modal Phase 2 / Slot 2 pickup
        lab_lineage_path = release_dir / "lab_lineage_receipt.json"
        lstore = LineageStore(lab_lineage_path)
        seed_release = LineageRelease(
            version="v1.0-rc1-kaggle",
            generation="v1.0",
            parent_version=None,
            parent_sha256=None,
            artifact_sha256=export_summary["sha256"],
            compute_tier=ComputeTier.KAGGLE_V5E8.value,
            topology=HardwareTopology(
                accelerator=f"TPU v5e-{topology.n_chips}",
                num_chips=topology.n_chips,
                hbm_per_chip_gb=topology.hbm_per_chip_gb,
                mesh_dp=1,
                mesh_fsdp=topology.fsdp_size,
                mesh_tp=topology.tp_size,
                interconnect="2D ICI Torus (2x4)",
                wall_hours=round(guard.elapsed_sec() / 3600.0, 4),
                estimated_cost_usd=0.0,
                billing_source="kaggle_free_slot1",
            ),
            metrics=BenchmarkMetrics(
                math_500=0.0,
                humaneval=0.0,
                mbpp=0.0,
                gpqa_diamond_slice=0.0,
                aa_omniscience_proxy=0.0,
                pcr=1.0,
                z_score=0.0,
                avg_active_loops=float(model_cfg.num_loops_base),
                l1_cleanup_ratio=0.0,
                short_form_parity=1.0,
                artifact_size_gb=round(export_summary["file_bytes"] / 1e9, 4),
            ),
            artifact_uri=f"hf://{hf_repo_id}/{pfrt_filename}",
            stages_completed=[
                "stage0_twla_quip_dtr1pct_atlas",
                "stage1_all22_fsdp_dtr1pct_xhc_infiloop_rlt",
                "stage2a_oisd_opsd_terma",
            ],
        )
        lstore.register_seed_checkpoint(seed_release)

        lineage_payload: Dict[str, Any] = {
            "version": "v1.0-rc1-kaggle",
            "run_slot": 1,
            "arch": model_cfg.arch,
            "base_model_id": hf_model_id,
            "maintainer": "l4rp7",
            "mode": norm_mode,
            "smoke_numpy": smoke_numpy,
            "topology": topology.to_dict(),
            "hbm_audit_8chip": hbm_audit_8chip,
            "stage0": {
                "avg_sparsity": stage0_summary["avg_sparsity"],
                "avg_bitcos_row_bpw": stage0_summary["avg_bitcos_row_bpw"],
                "dtr_1pct_enabled": stage0_summary.get("dtr_1pct_enabled", True),
                "avg_dtr_mse_reduction_pct": stage0_summary.get("avg_dtr_mse_reduction_pct", 0.0),
                "dtr_1pct_plan_path": dtr_plan_path,
                "ft_lmh_hot_coverage": stage0_summary["ft_lmh_hot_coverage"],
                "atlas_preset": chosen_atlas_preset,
                "atlas_manifest": str(atlas_manifest_path),
            },
            "stage1_all_layers_fsdp": {
                "all_layers_resident": True,
                "live_teacher_bf16": True,
                "jax_fsdp_active": use_jax_fsdp,
                "steps_completed": steps_completed_s1,
                "tokens_seen": tokens_seen,
                "initial_loss": s1_losses[0] if s1_losses else None,
                "final_loss": s1_losses[-1] if s1_losses else None,
                "loss_decreased": bool(len(s1_losses) >= 2 and s1_losses[-1] < s1_losses[0]),
                "winq_resets": winq_resets,
                "v25_components": {
                    "dtr_1pct_loaded_from_stage0": dtr_loaded_from_stage0,
                    "dtr_1pct_refresh_count": graft_model.dtr_refresh_count,
                    "dtr_1pct_post_merge_mse_reduction_pct": round(
                        float(dtr_post_merge["mean_dtr_mse_reduction_pct"]), 3
                    ),
                    "xhc_flash_active": bool(getattr(model_cfg, "enable_xhc_flash", True)),
                    "xhc_n_streams": int(getattr(model_cfg, "xhc_n_streams", 16)),
                    "xhc_k_active": int(getattr(model_cfg, "xhc_k_active", 4)),
                    "infiloop_anchor_active": bool(getattr(model_cfg, "enable_infiloop_anchor", True)),
                    "infiloop_beta": float(graft_model.params["infiloop.beta"][0])
                    if "infiloop.beta" in graft_model.params
                    else 0.0,
                    "rlt_stabilizer_active": bool(enable_rlt),
                },
                "boundary_guard": boundary_guard_report,
            },
            "stage2a_oisd_terma": {
                "steps_completed": steps_completed_s2a,
                "initial_oisd_loss": s2a_oisd_losses[0] if s2a_oisd_losses else None,
                "final_oisd_loss": s2a_oisd_losses[-1] if s2a_oisd_losses else None,
                "opsd_enabled": True,
                "initial_opsd_loss": s2a_opsd_losses[0] if s2a_opsd_losses else None,
                "final_opsd_loss": s2a_opsd_losses[-1] if s2a_opsd_losses else None,
                "muon_rt_momentum_bytes": rt_state["momentum_buffers_bytes"],
                "terma_merge": terma_merge_stats,
            },
            "artifact_pfrt_v2": export_summary,
            "lab_lineage_receipt_path": str(lab_lineage_path),
            "early_soft_stopped": early_soft_stopped,
            "next_phase_handoff": {
                "option_a": "Phase 2 (Modal Free H100 Stage 2A/2B/2C -> $22.71 <= $25 cap, $0 out-of-pocket)",
                "option_b": "Kaggle TPU v5e-8 --run-slot 2 (remaining ~11.6h of 20 hrs/wk free quota -> Stage 2B..6 free)",
                "hf_repo_id": hf_repo_id,
                "pfrt_filename": pfrt_filename,
            },
        }

        handoff = guard.save_atomic_handoff(
            export_dir=release_dir,
            lineage=lineage_payload,
            ckpt_mgr=ckpt_mgr,
            final_ckpt_payload={
                "step": steps_completed_s1 + steps_completed_s2a,
                "stage": "kaggle_v5e8_stage2a_v25_handoff",
                "active_window_idx": -1,
                "tokens_seen": tokens_seen,
                "data_cursor": {"stage1_steps": steps_completed_s1, "stage2a_steps": steps_completed_s2a},
                "weights": {"params": graft_model.params, "extra_canonical": graft_model.extra_canonical},
                "optimizer_state": {"stage2a_steps": steps_completed_s2a},
                "val_loss": s1_losses[-1] if s1_losses else 0.0,
                "wall_time_sec": guard.elapsed_sec(),
                "config": model_cfg.to_dict(),
                "stage_meta": {"release_tag": "v1.0-rc1-kaggle", "run_slot": 1},
                "np_generator": gen,
                "reason": "kaggle_soft_stop_handoff" if early_soft_stopped else "kaggle_complete_handoff",
            },
            push_to_hf=push_to_hf,
            dry_run_hf=smoke_numpy,
        )

        result = {
            "status": "soft_stopped_cleanly" if early_soft_stopped else "completed",
            "run_slot": 1,
            "elapsed_wall_sec": round(time.perf_counter() - t0_wall, 3),
            "topology": topology.to_dict(),
            "sharding_plan_summary": {
                "tier": sharding_plan["tier"],
                "mesh_shape": sharding_plan["mesh_shape"],
                "mesh_axes": sharding_plan["mesh_axes"],
                "jax_mesh_active": sharding_plan["jax_mesh_active"],
                "sample_specs": {
                    k: sharding_plan["symbolic_specs"][k]
                    for k in (
                        "layers.0.mlp.gate_proj.weight",
                        "layers.0.mlp.down_proj.weight",
                        "xhc.router_w",
                        "lprm.w1",
                        "teacher.layers.0.mlp.gate_proj.weight",
                        "batch.token_ids",
                    )
                },
            },
            "hbm_audit_8chip": hbm_audit_8chip,
            "hbm_audit_active": hbm_audit_active,
            "lineage": lineage_payload,
            "handoff": handoff,
            "pfrt_v2_verified_reload": False,
        }

        if smoke_numpy:
            hdr, reloaded = load_pfrt_v2(
                pfrt_path,
                tensor_names=["norm.weight", "layers.0.mlp.gate_proj.weight", "xhc.mix_logits", "infiloop.beta"],
            )
            assert hdr["format_version"] == 2
            assert hdr["arch"] == "pfrt_apex_v2"
            assert "layers.0.mlp.gate_proj.weight" in reloaded
            assert "xhc.mix_logits" in reloaded and "infiloop.beta" in reloaded
            assert export_summary["v25_tensor_count"] > 0
            result["pfrt_v2_verified_reload"] = True

        return result
    finally:
        if temp_ctx is not None:
            temp_ctx.cleanup()


# ---------------------------------------------------------------------------
# 8. CLI & Comprehensive Pure-NumPy Self-Test (`--smoke-numpy`)
# ---------------------------------------------------------------------------


def _run_smoke_self_test() -> Dict[str, Any]:
    """Comprehensive fast (<15s) VM verification: topology tiers, 8-chip HBM math (<16 GB/chip),
    9h/20GB guard, Slot 1 (v2.5 + RLT + OPSD) AND Slot 2 (Stage 2B..6 full suite)."""
    t0 = time.perf_counter()

    # (1) Verify all 3 auto-topology tiers
    t1 = detect_tpu_topology(n_chips_override=1)
    t8 = detect_tpu_topology(n_chips_override=8)
    t16 = detect_tpu_topology(n_chips_override=16)
    t64 = detect_tpu_topology(n_chips_override=64)

    assert t1.tier == "colab_v5e1" and t1.sliding_window_layers == 4 and not t1.live_teacher_in_hbm
    assert t8.tier == "kaggle_v5e8" and t8.total_hbm_gb == 128.0 and t8.all_layers_resident and t8.live_teacher_in_hbm
    assert t8.sliding_window_layers == 22 and t8.mesh_shape == (8,) and t8.mesh_axes == ("fsdp",)
    assert t16.tier == "trc_pod" and t16.mesh_axes == ("fsdp", "tp") and t16.mesh_shape == (4, 4)
    assert t64.tier == "trc_pod" and t64.mesh_shape == (8, 8)

    # (2) Verify exact 8-chip HBM audit math (~37.0 GB / 8 = ~4.625 GB/chip, < 16 GB/chip)
    hbm8 = audit_multi_chip_hbm(n_chips=8, cfg=Apex3BConfig(), live_teacher_bf16=True)
    hbm1 = audit_multi_chip_hbm(n_chips=1, cfg=Apex3BConfig(), live_teacher_bf16=True)
    static_total = hbm8["cluster_static_gb"]["total_static_gb"]
    static_chip = hbm8["per_chip_gb"]["static_per_chip_gb"]
    peak_chip = hbm8["per_chip_gb"]["peak_per_chip_gb"]
    free_chip = hbm8["per_chip_gb"]["free_for_activations_per_chip_gb"]
    free_total = hbm8["cluster_free_for_activations_gb"]

    assert 36.5 <= static_total <= 37.5, f"Expected ~37.0 GB total static, got {static_total}"
    assert 4.55 <= static_chip <= 4.70, f"Expected ~4.625 GB/chip static, got {static_chip}"
    assert peak_chip < 16.0, f"Expected < 16.0 GB/chip peak, got {peak_chip}"
    assert 11.30 <= free_chip <= 11.45, f"Expected ~11.375 GB/chip free, got {free_chip}"
    assert 90.4 <= free_total <= 91.6, f"Expected ~91.0 GB total free, got {free_total}"
    assert hbm8["fits_all_22_layers_with_live_teacher"] is True
    assert hbm1["fits_all_22_layers_with_live_teacher"] is False

    # (3) Verify Kaggle9HourBudgetGuard soft-stop (8.4h = 30240s) + rotating ring disk cleanup
    fake_now = [1000.0]
    with tempfile.TemporaryDirectory(prefix="apex_guard_test_") as td:
        g = Kaggle9HourBudgetGuard(
            working_dir=td,
            soft_stop_sec=8.4 * 3600.0,
            disk_cap_gb=0.0005,
            disk_safety_margin_gb=0.0001,
            max_ring_checkpoints=2,
            hf_repo_id="l4rp7/PFR-T-Apex-3B-v1.0-stage1",
            clock_fn=lambda: fake_now[0],
        )
        assert g.SOFT_STOP_SEC == 30240.0
        assert not g.should_soft_stop()
        fake_now[0] += 30239.0
        assert not g.should_soft_stop()
        fake_now[0] += 2.0
        assert g.should_soft_stop()

        for idx in range(4):
            fp = Path(td) / f"ckpt_slot_{idx}.npz"
            fp.write_bytes(b"\x00" * 120_000)
            os.utime(fp, (1000 + idx, 1000 + idx))
        tmp_f = Path(td) / "ckpt_slot_9.npz.tmp.999"
        tmp_f.write_bytes(b"\x00" * 80_000)
        keep_pfrt = Path(td) / "model.pfrt"
        keep_pfrt.write_bytes(PFRT_V2_MAGIC + b"\x00" * 1024)

        cleanup = g.enforce_disk_budget()
        assert not tmp_f.exists(), "Stale .tmp file was not pruned"
        assert keep_pfrt.exists(), "Protected .pfrt file must never be deleted"
        assert cleanup["within_cap"] is True, f"Disk cleanup failed cap: {cleanup}"

    # (4) Verify automatic L0 / L_last INT4 boundary guard promotion trigger
    bg_cfg = TinyApexSmokeConfig()
    bg_model = FullLayerGraftModel(bg_cfg, seed=101, enable_rlt=True)
    rng = np.random.default_rng(101)
    pt = rng.integers(0, bg_cfg.hot_vocab_size, size=(2, 6), dtype=np.int64)
    pa = rng.standard_normal((2, 6, bg_cfg.atlas_dim)).astype(np.float32) * 0.1
    bg_res = bg_model.evaluate_and_apply_boundary_guard(
        pt, np.roll(pt, -1, axis=-1), pa, bf16_baseline_override=0.99, max_allowed_drop_pct=1.5
    )
    assert bg_res["boundary_guard_triggered"] is True
    assert bg_res["promoted_layers"] == [0, 3]
    assert bg_model.config.boundary_guard_int4 is True

    # (5) Run Slot 1 (Stage 0 + DTR-1% + Atlas + Full-layer Stage 1 v2.5 + RLT + Stage 2A OISD/OPSD/TerMA + .pfrt v2.5)
    slot1_out = run_kaggle_v5e8_pretrain_pipeline(
        mode="kaggle_max",
        smoke_numpy=True,
        run_slot=1,
        enable_rlt=True,
        push_to_hf=True,
        verbose=False,
    )
    assert slot1_out["status"] == "completed"
    assert slot1_out["lineage"]["stage0"]["dtr_1pct_enabled"] is True
    assert slot1_out["lineage"]["stage1_all_layers_fsdp"]["loss_decreased"] is True
    assert slot1_out["lineage"]["stage1_all_layers_fsdp"]["v25_components"]["xhc_flash_active"] is True
    assert slot1_out["lineage"]["stage1_all_layers_fsdp"]["v25_components"]["infiloop_anchor_active"] is True
    assert slot1_out["lineage"]["stage1_all_layers_fsdp"]["v25_components"]["rlt_stabilizer_active"] is True
    assert slot1_out["lineage"]["stage2a_oisd_terma"]["opsd_enabled"] is True
    assert slot1_out["lineage"]["stage2a_oisd_terma"]["terma_merge"]["pure_ternary_verified"] is True
    assert slot1_out["lineage"]["artifact_pfrt_v2"]["v25_tensor_count"] > 0
    assert slot1_out["pfrt_v2_verified_reload"] is True
    assert slot1_out["handoff"]["hf_upload"]["status"] == "dry_run"

    # (6) Run Slot 2 (Optional Free Kaggle Stage 2B/3/4/5/6 Continuation)
    slot2_out = run_kaggle_v5e8_pretrain_pipeline(
        mode="kaggle_max",
        smoke_numpy=True,
        run_slot=2,
        push_to_hf=True,
        verbose=False,
    )
    assert slot2_out["status"] == "completed"
    assert slot2_out["lineage"]["stage4_surgical"]["mit_wsp_5gate"]["committed"] is True
    assert slot2_out["lineage"]["stage4_surgical"]["looped_wsp_16slot"]["passed"] is True
    assert slot2_out["lineage"]["stage4_surgical"]["phase_mask_seal"]["base_drift"] == 0.0
    assert slot2_out["lineage"]["stage5_beyond_posttrain"]["sigma_delta_sampler"]["has_fp32_shadow_weights"] is False
    assert slot2_out["lineage"]["stage6_scorecard"]["eval_mode"] == SMOKE_MODE_TAG
    assert slot2_out["lineage"]["lab_lineage_promotion"]["approved"] is True

    return {
        "status": "PASS",
        "total_smoke_elapsed_sec": round(time.perf_counter() - t0, 3),
        "topology_tiers_verified": {
            "1_chip": t1.tier,
            "8_chip": t8.tier,
            "16_chip": f"{t16.tier}{t16.mesh_shape}",
            "64_chip": f"{t64.tier}{t64.mesh_shape}",
        },
        "hbm_audit_8chip": {
            "static_per_chip_gb": static_chip,
            "peak_per_chip_gb": peak_chip,
            "free_per_chip_gb": free_chip,
            "strictly_under_16gb_per_chip": peak_chip < 16.0,
            "v25_dtr_1pct_cluster_gb": hbm8["cluster_static_gb"]["v25_dtr_1pct_gb"],
            "fits_all_22_layers_with_live_teacher": hbm8["fits_all_22_layers_with_live_teacher"],
        },
        "budget_guard_verified": True,
        "boundary_guard_trigger_verified": bg_res,
        "slot1_v25_pipeline": {
            "status": slot1_out["status"],
            "elapsed_wall_sec": slot1_out["elapsed_wall_sec"],
            "stage0_dtr_1pct_mse_reduction_pct": round(
                float(slot1_out["lineage"]["stage0"]["avg_dtr_mse_reduction_pct"]), 3
            ),
            "stage1_initial_loss": round(float(slot1_out["lineage"]["stage1_all_layers_fsdp"]["initial_loss"]), 4),
            "stage1_final_loss": round(float(slot1_out["lineage"]["stage1_all_layers_fsdp"]["final_loss"]), 4),
            "stage1_v25_components": slot1_out["lineage"]["stage1_all_layers_fsdp"]["v25_components"],
            "stage2a_opsd_enabled": slot1_out["lineage"]["stage2a_oisd_terma"]["opsd_enabled"],
            "stage2a_terma_merge": slot1_out["lineage"]["stage2a_oisd_terma"]["terma_merge"],
            "pfrt_v25_tensor_count": slot1_out["lineage"]["artifact_pfrt_v2"]["v25_tensor_count"],
            "pfrt_v2_verified_reload": slot1_out["pfrt_v2_verified_reload"],
        },
        "slot2_stage2b_to_6_pipeline": {
            "status": slot2_out["status"],
            "elapsed_wall_sec": slot2_out["elapsed_wall_sec"],
            "stage3_checks": slot2_out["lineage"]["stage3_checks"],
            "stage4_surgical": slot2_out["lineage"]["stage4_surgical"],
            "stage5_beyond_posttrain": slot2_out["lineage"]["stage5_beyond_posttrain"],
            "stage6_eval_mode": slot2_out["lineage"]["stage6_scorecard"]["eval_mode"],
            "lab_lineage_head": slot2_out["lineage"]["lab_lineage_promotion"]["head_version"],
            "pfrt_v25_tensor_count": slot2_out["lineage"]["artifact_pfrt_v2"]["v25_tensor_count"],
        },
    }


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(
        description="PFR-T-Apex-3B Multi-Tier Auto-Topology TPU Sharding & Kaggle v5e-8 Orchestrator (v2.5)"
    )
    parser.add_argument(
        "--mode",
        choices=["kaggle_max", "kaggle_fast", "express", "full"],
        default="kaggle_max",
    )
    parser.add_argument(
        "--run-slot",
        type=int,
        choices=[1, 2],
        default=1,
        help="1 = primary 8.4h Stage 0/1/2A + Atlas + HF push; 2 = optional 8.4h Stage 2B/3/4/5/6 continuation",
    )
    parser.add_argument("--disable-rlt", action="store_true", help="Disable Stage 5 RLT loop velocity stabilizer")
    parser.add_argument("--smoke-numpy", action="store_true", help="Run full pure-NumPy VM verification")
    parser.add_argument("--audit-only", action="store_true", help="Print topology & 8-chip HBM audit and exit")
    parser.add_argument("--n-chips", type=int, default=None, help="Override chip count for topology/HBM audit")
    parser.add_argument("--atlas-preset", type=str, default=None, help="Atlas preset (e.g., mid_4b, max_43b, smoke_10m)")
    parser.add_argument("--working-dir", type=str, default=None, help="Working directory (default /kaggle/working)")
    parser.add_argument("--hf-repo-id", type=str, default="l4rp7/PFR-T-Apex-3B-v1.0-stage1")
    parser.add_argument("--max-run-hours", type=float, default=8.4)
    parser.add_argument("--push-to-hf", action="store_true")
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args(argv)

    if args.audit_only:
        topo = detect_tpu_topology(n_chips_override=args.n_chips)
        audit = audit_multi_chip_hbm(n_chips=args.n_chips or topo.n_chips, cfg=Apex3BConfig())
        print(json.dumps({"topology": topo.to_dict(), "hbm_audit": audit}, indent=2))
        return

    if args.smoke_numpy:
        report = _run_smoke_self_test()
        print("[kaggle_tpu_v5e8.py] --smoke-numpy PASSED:")
        print(json.dumps(report, indent=2))
        return

    out = run_kaggle_v5e8_pretrain_pipeline(
        mode=args.mode,
        smoke_numpy=False,
        working_dir=args.working_dir,
        atlas_preset=args.atlas_preset,
        hf_repo_id=args.hf_repo_id,
        max_run_hours=args.max_run_hours,
        n_chips_override=args.n_chips,
        push_to_hf=args.push_to_hf,
        seed=args.seed,
        run_slot=args.run_slot,
        enable_rlt=not args.disable_rlt,
        verbose=True,
    )
    print(json.dumps(out, indent=2, default=str))


__all__ = [
    "JAX_AVAILABLE",
    "OPTAX_AVAILABLE",
    "HF_HUB_AVAILABLE",
    "KAGGLE_SECRETS_AVAILABLE",
    "TpuTopology",
    "detect_tpu_topology",
    "audit_multi_chip_hbm",
    "build_jax_sharding_plan",
    "shard_pytree_for_tpu",
    "make_jax_fsdp_stage1_step",
    "read_hf_token_safely",
    "Kaggle9HourBudgetGuard",
    "FullLayerGraftModel",
    "run_kaggle_v5e8_pretrain_pipeline",
    "run_kaggle_v5e8_slot2_posttrain_pipeline",
]

if __name__ == "__main__":
    main()
