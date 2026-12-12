"""Stage 0 Offline Graft Prep Pipeline for PFR-T-Apex-3B (v2.5).

Responsibilities:
  1. Load Nanbeige/Nanbeige4.3-3B safetensors from HuggingFace (streaming shard-by-shard,
     zero PyTorch dependency) OR run fast deterministic synthetic TinyApexSmokeConfig mode on VM.
  2. Collect dual-pass (p=1, 2) diagonal activation Hessians H_dual = 0.5 * (H^(1) + H^(2))
     with per-batch streaming top-64 BF16 teacher logit extraction (zero multi-GB logit bloat).
  3. Run TWLA KOTMS Kronecker-Hadamard orthogonal rotation + E2M-ATQ asymmetric ternary
     offline initialization with exact BITCOS sparsity/bpw/SNR diagnostics.
  4. Calibrate v2.5 Dual-Trit Residual (DTR-1%) salient columns using dual-pass Hessian
     diagonals, reporting measured MSE reduction % and saving `dtr_1pct_plan.npz`.
  5. Build FT-LMH hot-16K (Q6_G256) / cold-150K (Q4_G256) frequency split and free raw lm_head.
  6. Save top-64 sparse BF16 teacher logits cache to disk/Drive (or in-memory dry-run).
  7. Print full analytical + empirical Stage 0 diagnostics.

Maintainer: l4rp7
"""

from __future__ import annotations

import argparse
import gc
import glob
import json
import os
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .apex_v25_frontier import quantize_dtr_1pct
from .config import (
    Apex3BConfig,
    TinyApexSmokeConfig,
    audit_tpu_v5e_hbm,
    count_parameters,
    estimate_pfrt_v2_footprint,
    get_training_preset,
)
from .model_jax import PfrtApexModel, init_apex_numpy_weights
from .quant_ops import (
    build_ft_lmh_split,
    e2m_atq_init_np,
    float32_to_bf16_u16,
    kotms_rotate_weights_np,
    pack_bitcos_np,
)

try:
    from safetensors import safe_open  # type: ignore[import-not-found]

    HAS_SAFETENSORS = True
except ImportError:  # pragma: no cover - VM without safetensors
    safe_open = None
    HAS_SAFETENSORS = False

try:
    from huggingface_hub import snapshot_download  # type: ignore[import-not-found]

    HAS_HF_HUB = True
except ImportError:  # pragma: no cover - VM without huggingface_hub
    snapshot_download = None
    HAS_HF_HUB = False


# Mapping from standard HF Nanbeige4.3-3B / Llama safetensors keys -> CONTRACT_APEX_V2 keys
def _map_hf_key_to_canonical(hf_key: str) -> Optional[str]:
    if hf_key == "model.embed_tokens.weight":
        return "embed_tokens.weight"
    if hf_key == "model.norm.weight":
        return "norm.weight"
    if hf_key == "lm_head.weight":
        return "lm_head.weight"
    if hf_key.startswith("model.layers."):
        return hf_key[len("model.") :]
    return None


def _projection_hessian_key(layer_idx: int, proj_name: str) -> str:
    if proj_name in ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"):
        return f"layers.{layer_idx}.attn_in"
    if proj_name == "self_attn.o_proj":
        return f"layers.{layer_idx}.o_proj_in"
    if proj_name in ("mlp.gate_proj", "mlp.up_proj"):
        return f"layers.{layer_idx}.mlp_in"
    if proj_name == "mlp.down_proj":
        return f"layers.{layer_idx}.down_proj_in"
    raise ValueError(f"Unknown projection name: {proj_name}")


def load_hf_nanbeige_weights(
    cfg: Apex3BConfig,
    hf_model_id: Optional[str] = None,
    local_dir: Optional[str] = None,
    seed: int = 42,
) -> Tuple[Dict[str, np.ndarray], np.ndarray]:
    """Load Nanbeige/Nanbeige4.3-3B safetensors into canonical PFR-T-Apex dict + raw lm_head.

    Streams safetensors shards via numpy framework (zero PyTorch required) and initializes
    graft-only adapters (LP-DST=1.0, SC-CBB, ARLoop, TaH2, Clocked ODE, UltraMemV2, v2.5) cleanly.
    """
    if not HAS_SAFETENSORS:
        raise ImportError(
            "safetensors is not installed. Run on Colab/Kaggle (pip install safetensors huggingface_hub) "
            "or pass smoke=True for local VM verification."
        )

    model_dir = local_dir
    if model_dir is None:
        if not HAS_HF_HUB:
            raise ImportError(
                "huggingface_hub is not installed; provide --hf-dir or install huggingface_hub."
            )
        repo_id = hf_model_id or cfg.base_model_id
        model_dir = snapshot_download(
            repo_id=repo_id,
            allow_patterns=["*.safetensors", "config.json", "tokenizer*.json"],
        )

    shard_paths = sorted(glob.glob(os.path.join(model_dir, "*.safetensors")))
    if not shard_paths:
        raise FileNotFoundError(f"No .safetensors shards found under {model_dir!r}")

    # Initialize adapter defaults first, then overwrite backbone weights from safetensors
    params = init_apex_numpy_weights(cfg, seed=seed, quantize_ternary_backbone=False)
    raw_lm_head: Optional[np.ndarray] = None
    loaded_count = 0

    for shard in shard_paths:
        with safe_open(shard, framework="np") as f:
            for hf_key in f.keys():
                canon_key = _map_hf_key_to_canonical(hf_key)
                if canon_key is None:
                    continue
                tensor = f.get_tensor(hf_key).astype(np.float32)
                if canon_key == "lm_head.weight":
                    raw_lm_head = tensor
                else:
                    params[canon_key] = tensor
                loaded_count += 1

    if raw_lm_head is None:
        raise RuntimeError("lm_head.weight was not found in loaded safetensors shards")

    print(f"[Stage0] Loaded {loaded_count} tensors from {len(shard_paths)} safetensors shards.")
    return params, raw_lm_head


def _extract_top_k_single_batch(
    logits: np.ndarray,
    top_k: int = 64,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract top-K sparse teacher logits for a single [B, T, V] batch without retaining logits."""
    v = logits.shape[-1]
    k_eff = min(top_k, v)
    max_l = np.max(logits, axis=-1, keepdims=True)
    lse = (max_l[..., 0] + np.log(np.sum(np.exp(logits - max_l), axis=-1))).astype(np.float32)

    part_idx = np.argpartition(logits, -k_eff, axis=-1)[..., -k_eff:]
    part_vals = np.take_along_axis(logits, part_idx, axis=-1)
    order = np.argsort(-part_vals, axis=-1)
    topk_idx = np.take_along_axis(part_idx, order, axis=-1).astype(np.int32)
    topk_vals = np.take_along_axis(part_vals, order, axis=-1).astype(np.float32)
    topk_bf16 = float32_to_bf16_u16(topk_vals)
    return topk_idx, topk_bf16, lse


def collect_dual_pass_hessians(
    model: PfrtApexModel,
    params: Dict[str, np.ndarray],
    calib_batches: List[np.ndarray],
) -> Tuple[Dict[str, np.ndarray], List[np.ndarray]]:
    """Run calibration batches through Pass 1 (p=0) and Pass 2 (p=1), returning dual-pass Hessians
    and full teacher logits for top-64 sparse BF16 caching (backward-compatible helper).
    """
    accum: Dict[str, List[np.ndarray]] = {}
    teacher_logits_list: List[np.ndarray] = []

    for batch_ids in calib_batches:
        out = model.forward_numpy(
            input_ids=batch_ids,
            params=params,
            num_loops=2,
            adaptive_halt=False,
            use_residual_kv=True,
            force_full_vocab=True,
            collect_hessian_pass_stats=True,
        )
        teacher_logits_list.append(out["logits"])
        pass_stats = out["hessian_pass_stats"]
        for k, per_pass in pass_stats.items():
            h1 = per_pass[0]
            h2 = per_pass[1]
            h_dual = (0.5 * (h1 + h2)).astype(np.float32)
            accum.setdefault(k, []).append(h_dual)

    dual_hessians = {
        k: np.mean(np.stack(vs, axis=0), axis=0).astype(np.float32) for k, vs in accum.items()
    }
    return dual_hessians, teacher_logits_list


def collect_dual_pass_hessians_streaming(
    model: PfrtApexModel,
    params: Dict[str, np.ndarray],
    calib_batches: List[np.ndarray],
    top_k: int = 64,
) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
    """Memory-bounded Stage 0 calibration: extracts top-K BF16 teacher logits INSIDE the loop
    and immediately frees each [B, T, V] tensor (cutting peak RAM from ~43.5 GB to <40 MB on 3B).
    """
    hess_sum: Dict[str, np.ndarray] = {}
    hess_cnt: Dict[str, int] = {}
    all_indices: List[np.ndarray] = []
    all_bf16: List[np.ndarray] = []
    all_lse: List[np.ndarray] = []

    for batch_ids in calib_batches:
        out = model.forward_numpy(
            input_ids=batch_ids,
            params=params,
            num_loops=2,
            adaptive_halt=False,
            use_residual_kv=True,
            force_full_vocab=True,
            collect_hessian_pass_stats=True,
        )
        topk_idx, topk_bf16, lse = _extract_top_k_single_batch(out["logits"], top_k=top_k)
        all_indices.append(topk_idx)
        all_bf16.append(topk_bf16)
        all_lse.append(lse)

        pass_stats = out["hessian_pass_stats"]
        for k, per_pass in pass_stats.items():
            h_dual = (0.5 * (per_pass[0] + per_pass[1])).astype(np.float64)
            if k not in hess_sum:
                hess_sum[k] = h_dual
                hess_cnt[k] = 1
            else:
                hess_sum[k] += h_dual
                hess_cnt[k] += 1

        del out
        gc.collect()

    dual_hessians = {
        k: (hess_sum[k] / float(max(1, hess_cnt[k]))).astype(np.float32) for k in hess_sum
    }
    idx_cat = np.concatenate(all_indices, axis=0)
    bf16_cat = np.concatenate(all_bf16, axis=0)
    lse_cat = np.concatenate(all_lse, axis=0)
    nbytes = idx_cat.nbytes + bf16_cat.nbytes + lse_cat.nbytes
    teacher_cache = {
        "topk_indices": idx_cat,
        "topk_logits_bf16": bf16_cat,
        "logsumexp_f32": lse_cat,
        "top_k": int(bf16_cat.shape[-1]),
        "num_tokens": int(idx_cat.shape[0] * idx_cat.shape[1]),
        "cache_nbytes": nbytes,
    }
    return dual_hessians, teacher_cache


def extract_top_k_sparse_bf16_logits(
    logits_list: List[np.ndarray],
    top_k: int = 64,
) -> Dict[str, Any]:
    """Extract top-K sparse teacher logits packed in IEEE BF16 (raw uint16) + FP32 logsumexp."""
    all_indices = []
    all_bf16 = []
    all_lse = []

    for logits in logits_list:
        topk_idx, topk_bf16, lse = _extract_top_k_single_batch(logits, top_k=top_k)
        all_indices.append(topk_idx)
        all_bf16.append(topk_bf16)
        all_lse.append(lse)

    idx_cat = np.concatenate(all_indices, axis=0)
    bf16_cat = np.concatenate(all_bf16, axis=0)
    lse_cat = np.concatenate(all_lse, axis=0)

    nbytes = idx_cat.nbytes + bf16_cat.nbytes + lse_cat.nbytes
    return {
        "topk_indices": idx_cat,
        "topk_logits_bf16": bf16_cat,
        "logsumexp_f32": lse_cat,
        "top_k": int(bf16_cat.shape[-1]),
        "num_tokens": int(idx_cat.shape[0] * idx_cat.shape[1]),
        "cache_nbytes": nbytes,
    }


def run_stage0_graft_prep(
    mode: str = "express",
    smoke: bool = True,
    hf_model_id: Optional[str] = None,
    hf_dir: Optional[str] = None,
    output_dir: Optional[str] = None,
    top_k_logits: int = 64,
    calib_batches_override: Optional[int] = None,
    seq_len_override: Optional[int] = None,
    seed: int = 42,
    verbose: bool = True,
) -> Dict[str, Any]:
    """Execute full Stage 0 offline graft prep (KOTMS + E2M-ATQ + DTR-1% + FT-LMH + Top-64 BF16 cache)."""
    t0 = time.perf_counter()
    cfg: Apex3BConfig = TinyApexSmokeConfig() if smoke else Apex3BConfig()
    preset = get_training_preset(mode=mode, is_smoke=smoke)

    n_batches = calib_batches_override if calib_batches_override is not None else preset.stage0_calib_batches
    seq_len = seq_len_override if seq_len_override is not None else preset.seq_len
    bsz = preset.micro_batch_size

    # 1. Load source model weights
    if smoke:
        params = init_apex_numpy_weights(cfg, seed=seed, quantize_ternary_backbone=False)
        # Reconstruct unified lm_head for clean FT-LMH partitioning test
        raw_lm_head = np.zeros((cfg.vocab_size, cfg.hidden_size), dtype=np.float32)
        hot_ids_init = np.rint(params["lm_head.hot_ids"]).astype(np.int32)
        cold_mask = np.ones((cfg.vocab_size,), dtype=bool)
        cold_mask[hot_ids_init] = False
        raw_lm_head[hot_ids_init] = params["lm_head.hot_weight"]
        raw_lm_head[np.flatnonzero(cold_mask)] = params["lm_head.cold_weight"]
    else:
        params, raw_lm_head = load_hf_nanbeige_weights(
            cfg=cfg, hf_model_id=hf_model_id, local_dir=hf_dir, seed=seed
        )

    # 2. Build calibration token batches (Zipf-distributed synthetic corpus in smoke/offline mode)
    rng = np.random.default_rng(seed + 101)
    zipf_probs = 1.0 / np.power(np.arange(1, cfg.vocab_size + 1, dtype=np.float64), 1.05)
    zipf_probs /= np.sum(zipf_probs)

    calib_batches: List[np.ndarray] = []
    token_counts = np.zeros((cfg.vocab_size,), dtype=np.float64)
    for _ in range(n_batches):
        batch = rng.choice(cfg.vocab_size, size=(bsz, seq_len), p=zipf_probs).astype(np.int32)
        calib_batches.append(batch)
        np.add.at(token_counts, batch.ravel(), 1.0)

    # Blend empirical calibration counts with gentle Zipf prior so all vocab tokens are ranked
    token_frequencies = token_counts + (0.05 * zipf_probs * float(np.sum(token_counts) + 1.0))

    # 3. Build FT-LMH hot-16K (or hot-128 in smoke) / cold split and free raw_lm_head immediately
    ft_lmh = build_ft_lmh_split(
        lm_head_weight=raw_lm_head,
        hot_vocab_size=cfg.hot_vocab_size,
        token_frequencies=token_frequencies,
        pack_banks=True,
        q6_group_size=cfg.group_size_for_cols(cfg.hidden_size, cfg.q6_group_size),
        q4_group_size=cfg.group_size_for_cols(cfg.hidden_size, cfg.q4_group_size),
    )
    del raw_lm_head
    gc.collect()
    params["lm_head.hot_ids"] = ft_lmh["hot_ids_f32"]
    params["lm_head.hot_weight"] = ft_lmh["hot_weight"]
    params["lm_head.cold_weight"] = ft_lmh["cold_weight"]

    # 4. Dual-pass (p=1, 2) Hessian collection + streaming Top-K BF16 teacher logit capture
    model = PfrtApexModel(cfg)
    dual_hessians, teacher_cache = collect_dual_pass_hessians_streaming(
        model, params, calib_batches, top_k=top_k_logits
    )

    # 5. KOTMS + E2M-ATQ offline ternary initialization + v2.5 DTR-1% calibration + BITCOS audit
    proj_names = (
        "self_attn.q_proj",
        "self_attn.k_proj",
        "self_attn.v_proj",
        "self_attn.o_proj",
        "mlp.gate_proj",
        "mlp.up_proj",
        "mlp.down_proj",
    )
    layer_reports: List[Dict[str, Any]] = []
    initialized_trits: Dict[str, np.ndarray] = {}
    initialized_scales: Dict[str, np.ndarray] = {}
    dtr_plan_arrays: Dict[str, np.ndarray] = {}

    for i in range(cfg.num_hidden_layers):
        for pname in proj_names:
            w_key = f"layers.{i}.{pname}.weight"
            h_key = _projection_hessian_key(i, pname)
            h_diag = dual_hessians[h_key]

            w_rot, rot_meta = kotms_rotate_weights_np(
                params[w_key], hessian_diag=h_diag, seed=seed + i * 17, n_candidates=2 if smoke else 4
            )
            h_rot_diag = np.asarray(rot_meta["rotated_hessian_diag"], dtype=np.float32)
            atq = e2m_atq_init_np(
                w_rot, hessian_diag=h_rot_diag, n_iters=6 if smoke else 10
            )
            bitcos_bytes, bitcos_meta = pack_bitcos_np(atq["q"], atq["scale_sym"])

            initialized_trits[w_key] = atq["q"]
            initialized_scales[w_key] = atq["scale_sym"]
            params[w_key] = atq["w_dequant_sym"]

            # v2.5 Dual-Trit Residual (DTR-1%) calibration using rotated dual-pass Hessian diagonals
            dtr_sal_count = 0
            dtr_extra_bpw = 0.0
            dtr_mse_single = 0.0
            dtr_mse_after = 0.0
            dtr_mse_reduction_pct = 0.0
            if cfg.enable_dtr_1pct:
                dtr = quantize_dtr_1pct(
                    w_rot,
                    hessian_diag=h_rot_diag,
                    salient_fraction=cfg.dtr_salient_fraction,
                    align_cols=32,
                )
                w_single = (dtr.q1.astype(np.float32) * dtr.s1[:, None]).astype(np.float32)
                w_dtr = dtr.dequantize()
                h_weights = np.maximum(h_rot_diag, np.float32(1e-8))[None, :]
                dtr_mse_single = float(np.mean(h_weights * (w_rot - w_single) ** 2))
                dtr_mse_after = float(np.mean(h_weights * (w_rot - w_dtr) ** 2))
                dtr_mse_reduction_pct = float(
                    100.0 * (1.0 - dtr_mse_after / max(dtr_mse_single, 1e-12))
                )
                dtr_sal_count = int(dtr.salient_cols.size)
                dtr_extra_bpw = float(dtr.extra_bpw())

                dtr_prefix = f"layers.{i}.{pname}"
                dtr_plan_arrays[f"{dtr_prefix}.dtr_cols"] = dtr.salient_cols.astype(np.int32)
                dtr_plan_arrays[f"{dtr_prefix}.dtr_q2"] = dtr.q2_salient.astype(np.int8)
                dtr_plan_arrays[f"{dtr_prefix}.dtr_s2"] = dtr.s2_salient.astype(np.float32)

            layer_reports.append(
                {
                    "name": w_key,
                    "shape": list(params[w_key].shape),
                    "sparsity": atq["sparsity"],
                    "bitcos_row_bpw": bitcos_meta["row_stream_bpw"],
                    "bitcos_total_bpw": bitcos_meta["total_bpw"],
                    "bitcos_nbytes": len(bitcos_bytes),
                    "snr_db_sym": atq["snr_db_sym"],
                    "snr_db_asym": atq["snr_db_asym"],
                    "peak_to_rms_rot": rot_meta["peak_to_rms_ratio"],
                    "dtr_salient_cols_count": dtr_sal_count,
                    "dtr_extra_bpw": dtr_extra_bpw,
                    "dtr_mse_single": dtr_mse_single,
                    "dtr_mse_after": dtr_mse_after,
                    "dtr_mse_reduction_pct": dtr_mse_reduction_pct,
                }
            )

    avg_sparsity = float(np.mean([r["sparsity"] for r in layer_reports]))
    avg_bpw = float(np.mean([r["bitcos_row_bpw"] for r in layer_reports]))
    avg_snr_sym = float(np.mean([r["snr_db_sym"] for r in layer_reports]))
    avg_snr_asym = float(np.mean([r["snr_db_asym"] for r in layer_reports]))
    avg_dtr_mse_reduction_pct = (
        float(np.mean([r["dtr_mse_reduction_pct"] for r in layer_reports]))
        if cfg.enable_dtr_1pct
        else 0.0
    )
    avg_dtr_extra_bpw = (
        float(np.mean([r["dtr_extra_bpw"] for r in layer_reports]))
        if cfg.enable_dtr_1pct
        else 0.0
    )

    # 6. Optional artifact persistence (disk / Google Drive)
    saved_paths: Dict[str, str] = {}
    if output_dir is not None:
        os.makedirs(output_dir, exist_ok=True)
        logits_path = os.path.join(output_dir, f"teacher_logits_top{teacher_cache['top_k']}_bf16.npz")
        np.savez_compressed(
            logits_path,
            topk_indices=teacher_cache["topk_indices"],
            topk_logits_bf16=teacher_cache["topk_logits_bf16"],
            logsumexp_f32=teacher_cache["logsumexp_f32"],
        )
        saved_paths["teacher_logits_cache"] = logits_path

        ft_path = os.path.join(output_dir, "ft_lmh_split.npz")
        np.savez(
            ft_path,
            hot_ids_int=ft_lmh["hot_ids_int"],
            cold_ids_int=ft_lmh["cold_ids_int"],
            hot_ids_f32=ft_lmh["hot_ids_f32"],
        )
        saved_paths["ft_lmh_split"] = ft_path

        if cfg.enable_dtr_1pct and dtr_plan_arrays:
            dtr_path = os.path.join(output_dir, "dtr_1pct_plan.npz")
            np.savez_compressed(dtr_path, **dtr_plan_arrays)
            saved_paths["dtr_1pct_plan"] = dtr_path

        diag_path = os.path.join(output_dir, "stage0_diagnostics.json")
        with open(diag_path, "w", encoding="utf-8") as fh:
            json.dump(
                {
                    "config": cfg.to_dict(),
                    "mode": preset.mode,
                    "avg_sparsity": avg_sparsity,
                    "avg_bitcos_row_bpw": avg_bpw,
                    "avg_snr_db_sym": avg_snr_sym,
                    "dtr_1pct_enabled": bool(cfg.enable_dtr_1pct),
                    "avg_dtr_mse_reduction_pct": avg_dtr_mse_reduction_pct,
                    "avg_dtr_extra_bpw": avg_dtr_extra_bpw,
                    "ft_lmh_hot_coverage": ft_lmh["hot_frequency_coverage"],
                    "teacher_cache_tokens": teacher_cache["num_tokens"],
                    "teacher_cache_nbytes": teacher_cache["cache_nbytes"],
                    "projections": layer_reports,
                },
                fh,
                indent=2,
            )
        saved_paths["diagnostics_json"] = diag_path

    elapsed_s = time.perf_counter() - t0

    summary = {
        "config": cfg.to_dict(),
        "preset_mode": preset.mode,
        "smoke": smoke,
        "elapsed_seconds": elapsed_s,
        "parameter_counts": count_parameters(cfg),
        "pfrt_v2_footprint_pure": estimate_pfrt_v2_footprint(cfg, sparsity=avg_sparsity, boundary_guard_int4=False),
        "pfrt_v2_footprint_guard": estimate_pfrt_v2_footprint(cfg, sparsity=avg_sparsity, boundary_guard_int4=True),
        "hbm_stage1": audit_tpu_v5e_hbm(cfg, stage="stage1", seq_len=preset.seq_len),
        "hbm_stage2_3": audit_tpu_v5e_hbm(cfg, stage="stage2_3", seq_len=preset.seq_len),
        "num_projections_initialized": len(layer_reports),
        "avg_sparsity": avg_sparsity,
        "avg_bitcos_row_bpw": avg_bpw,
        "avg_snr_db_sym": avg_snr_sym,
        "avg_snr_db_asym": avg_snr_asym,
        "dtr_1pct_enabled": bool(cfg.enable_dtr_1pct),
        "avg_dtr_mse_reduction_pct": avg_dtr_mse_reduction_pct,
        "avg_dtr_extra_bpw": avg_dtr_extra_bpw,
        "dtr_1pct_plan_tensors": len(dtr_plan_arrays),
        "ft_lmh_hot_coverage": ft_lmh["hot_frequency_coverage"],
        "ft_lmh_hot_bpw": ft_lmh["hot_bpw"],
        "ft_lmh_cold_bpw": ft_lmh["cold_bpw"],
        "teacher_cache_top_k": teacher_cache["top_k"],
        "teacher_cache_tokens": teacher_cache["num_tokens"],
        "teacher_cache_nbytes": teacher_cache["cache_nbytes"],
        "saved_paths": saved_paths,
        "layer_reports": layer_reports,
    }

    if verbose:
        print("=== PFR-T-Apex-3B Stage 0 Graft Prep Diagnostics (v2.5) ===")
        print(f"  Mode: {preset.mode} | Smoke: {smoke} | Elapsed: {elapsed_s:.2f}s")
        print(
            f"  Geometry: L={cfg.num_hidden_layers}, H={cfg.hidden_size}, I={cfg.intermediate_size}, "
            f"Q={cfg.q_dim}, KV={cfg.kv_dim}, V={cfg.vocab_size} (Hot={cfg.hot_vocab_size})"
        )
        print(
            f"  Canonical Params: {summary['parameter_counts']['total_canonical_params']:,} "
            f"({summary['parameter_counts']['total_canonical_billions']:.3f}B)"
        )
        print(
            f"  KOTMS + E2M-ATQ ({len(layer_reports)} projs): avg sparsity={avg_sparsity * 100:.2f}%, "
            f"BITCOS row bpw={avg_bpw:.3f}, SNR(sym/asym)={avg_snr_sym:.2f}/{avg_snr_asym:.2f} dB"
        )
        if cfg.enable_dtr_1pct:
            print(
                f"  DTR-1% Salient Residual: avg Hessian-MSE reduction={avg_dtr_mse_reduction_pct:.2f}%, "
                f"avg extra bpw=+{avg_dtr_extra_bpw:.4f}"
            )
        print(
            f"  FT-LMH Split: hot coverage={ft_lmh['hot_frequency_coverage'] * 100:.2f}%, "
            f"Hot Q6={ft_lmh['hot_bpw']:.3f} bpw, Cold Q4={ft_lmh['cold_bpw']:.3f} bpw"
        )
        print(
            f"  Top-{teacher_cache['top_k']} Sparse BF16 Teacher Cache: "
            f"{teacher_cache['num_tokens']} tokens -> {teacher_cache['cache_nbytes']:,} bytes"
        )
        if saved_paths:
            print(f"  Saved Artifacts: {saved_paths}")

    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="PFR-T-Apex-3B Stage 0 Offline Graft Prep")
    parser.add_argument("--mode", choices=["express", "full"], default="express")
    parser.add_argument("--smoke", action="store_true", help="Run TinyApexSmokeConfig synthetic VM mode")
    parser.add_argument("--hf-model", type=str, default=None, help="HF repo ID (default Nanbeige/Nanbeige4.3-3B)")
    parser.add_argument("--hf-dir", type=str, default=None, help="Local directory with .safetensors shards")
    parser.add_argument("--output-dir", type=str, default=None, help="Output directory (local or Drive)")
    parser.add_argument("--top-k", type=int, default=64, help="Top-K sparse BF16 teacher logits")
    parser.add_argument("--calib-batches", type=int, default=None)
    parser.add_argument("--seq-len", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    run_stage0_graft_prep(
        mode=args.mode,
        smoke=args.smoke,
        hf_model_id=args.hf_model,
        hf_dir=args.hf_dir,
        output_dir=args.output_dir,
        top_k_logits=args.top_k,
        calib_batches_override=args.calib_batches,
        seq_len_override=args.seq_len,
        seed=args.seed,
        verbose=True,
    )


__all__ = [
    "HAS_SAFETENSORS",
    "HAS_HF_HUB",
    "load_hf_nanbeige_weights",
    "collect_dual_pass_hessians",
    "collect_dual_pass_hessians_streaming",
    "extract_top_k_sparse_bf16_logits",
    "run_stage0_graft_prep",
]

if __name__ == "__main__":
    main()
