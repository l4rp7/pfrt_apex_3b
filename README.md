# PFR-T-Apex-3B (v2.5)

**Phase-Factored Recurrent Ternary Apex Transformer (`4.188B` base / `4.223B` v2.5 neural core grafted from Apache-2.0 `Nanbeige/Nanbeige4.3-3B`; `1.169 GB` base / `1.183 GB` v2.5 `.pfrt` `BITCOS` binary) paired with a Zero-Backprop `.tfat-v2` Fact Atlas (`4.03B`–`43.49B` on Free Drive, `103.08B` on NVMe), Zero-Capital Kaggle/Colab/Modal/TRC Training Stack, and Pure-Rust AVX2 Runtime (`pfrt_apex_engine`, `std` + `rayon` only).**

**Author / Maintainer:** Shlok Bendkule (`l4rp7`) | **ORCID:** `0009-0004-8376-4387` | **License:** Apache-2.0 (grafted from Apache-2.0 [`Nanbeige/Nanbeige4.3-3B`](https://huggingface.co/Nanbeige/Nanbeige4.3-3B))

## Architecture Overview

`PFR-T-Apex-3B` v2.5 transforms the 22-layer `Nanbeige4.3-3B` backbone (`hidden=3072`, `intermediate=10752`, `48Q/8KV` 6:1 GQA, `head_dim=128`, untied `166,144` vocab) into an adaptive-depth **1.485-bit `BITCOS` + `DTR-1%` ternary reasoning engine** with externalized `.tfat-v2` factual memory, `CRLEM-v2` episodic authority arbitration, `xHC-Flash` / `Block AttnRes` multi-stream routing, `InfiLoop` deep-recurrence anchoring, `L-PRM` latent step verification, and training-free `Soft Thinking` + `Chain-Aware` / `OnlineLcbDraftBandit` speculative decoding.

```mermaid
flowchart TB
    IN["Input Token IDs (vocab=166,144)"] --> EMB["Q4_G256 Embeddings (510.39M, d=3072)"]
    EMB --> SOFT["Soft Thinking Concept Embed + Cold-Collapse Snap"]
    SOFT --> LOOP_ENTRY["Entry & Milestone .tfat-v2 Injection (p = 0, 4, 8, 12) + InfiLoop Anchor (beta=0.08)"]

    subgraph ATLAS_BUS["Upgraded .tfat-v2 Fact Atlas & 4-Path CRLEM-v2 Bus"]
        QENC["RaBitQ Walsh-Hadamard 256-bit Key Encoder"]
        IRQ["2-Level irq_super.bin (256 Super-Centroids) + rabitq_meta.bin + bg_df.bin"]
        STATIC["StaticAtlasTier (.tfat-v2 mmap Shards: 4.03B to 103.08B Params)"]
        CRLEM["CRLEM-v2 Episodic Overlay (StaticFallback / ExactOverride / CalibratedBlend / AntipodalRetract)"]
        MFIT["Per-Shard Microfits (shard_XXXX.mfit.bin, ALTER/LOKI Rank-8 LRU Cache)"]
        QENC --> IRQ --> STATIC --> CRLEM
        STATIC --> MFIT
    end

    EMB --> QENC
    CRLEM -->|"UltraMemV2 SiLU Gate (d_atlas=512 -> 3072)"| LOOP_ENTRY
    CRLEM -->|"conf, min_hamming, had_conflict"| TAH2

    subgraph LOOP_CORE["22-Layer BITCOS 1.485-bit + DTR-1% Core (K in 1..16; v1.5 K in 1..32)"]
        XHC["xHC-Flash 16-Stream Sinkhorn Routing + Block AttnRes Depth Aggregation"]
        LPDST["LP-DST Per-Pass Diagonal Gains (attn_gain / mlp_gain, init=1.0)"]
        GQA["6:1 GQA (48Q / 8KV, d=128) + Zero-Growth ResidualQuant (INT2 Pass-1) + Mature-V (p >= 3)"]
        SCCBB["SC-CBB 20 1-Bit Sign Atoms (1,140 Virtual Phases via XOR)"]
        SWIGLU["BITCOS + DTR-1% Salient-Col SwiGLU FFN + Clocked ODE Retention (alpha_l = 1 - lambda_l/K)"]
        ARLOOP["ARLoop Depth Attention (W=4) + L-PRM Latent Step Verifier (0.49M)"]
        XHC --> LPDST --> GQA --> SCCBB --> SWIGLU --> ARLOOP
    end

    LOOP_ENTRY --> XHC
    TAH2["TaH2 Atlas-Triggered Reflexive Loop Controller"] -->|"Reflexive Re-Loop on conflict or low conf"| XHC
    ARLOOP --> TAH2
    ARLOOP --> HEAD["FT-LMH Frequency-Tiered Head (16,384 Hot INT6 + 149,760 Cold INT4 Entropy Gate)"]
    HEAD --> SPEC["LoopMax + DAS Mature-V 8-Lane LoopFold-B8 + Chain-Aware / OnlineLcbDraftBandit + L-PRM Beam"]
```

### Analytical Parameter & `.pfrt` v2.5 Binary Footprint (`python/apex/config.py`)

| Component | `Apex3BConfig` Params | `.pfrt` v2.5 Dtype | Pure `BITCOS` Footprint | `L0/L21` INT4 Guard Footprint |
|---|---:|---|---:|---:|
| 22 Transformer Linear Layers (`3072` / `10752`, 6:1 GQA) | `3,148,873,728` | `BITCOS` (`1.536 bpw` eff.) / `Q4_G256` guard | `604.74 MB` | `697.37 MB` |
| Layer & Final RMSNorms | `138,240` | `F32` | *(in norms + adapters)* | *(in norms + adapters)* |
| Untied `embed_tokens` (`166,144 x 3072`) | `510,394,368` | `Q4_G256` | `263.17 MB` | `263.17 MB` |
| `FT-LMH` Hot `lm_head` (`16,384 x 3072` + `hot_ids`) | `50,331,648` | `Q6_G256` + `F32` IDs | `38.60 MB` | `38.60 MB` |
| `FT-LMH` Cold `lm_head` (`149,760 x 3072`) | `460,062,720` | `Q4_G256` | `237.22 MB` | `237.22 MB` |
| Base Apex Adapters (`LP-DST`, `TaH2`, `ARLoop`, `Clocked ODE`, `UltraMemV2`, `SC-CBB`) | `6,175,259` canonical / `17,973,275` ext. | `F32` + `BIT1` (`7.68 KB`) | `25.02 MB` | `25.02 MB` |
| **v2.5 Frontier Add-ons (`DTR-1%` + `xHC-Flash` + `L-PRM` + `InfiLoop`)** | **`35,215,570`** (`34.67M` DTR + `0.49M` L-PRM + `52.5K` xHC) | `I2_S` (`dtr_q2`) + `F32` | **`+13.84 MB`** (`+0.030 bpw`) | **`+12.78 MB`** (`+0.027 bpw`) |
| **Total Neural Model (Base v2.0 / Full v2.5)** | **`4.188B` / `4.223B`** | Magic `PFRT\x02\x00\x00\x00`, 64B aligned | **`1.169 GB` / `1.183 GB`** | **`1.261 GB` / `1.274 GB`** |

### `.tfat-v2` External Fact Atlas Presets (`python/apex/atlas_v2.py`)

| Preset | Slots | Atlas Params | Shards | Buckets | `irq_super` Centroids | Disk Size | Target Environment |
|---|---:|---:|---:|---:|---:|---:|---|
| `smoke_10m` | `16,384` | `12.58M` | `1` | `64` | `16` | `~1.0 MiB` | Local VM & 6-Gate CI parity |
| `mid_4b` | `5,242,880` | `4.03B` | `4` | `8,192` | `256` | `~0.78 GiB` | Single-session Express Colab / Kaggle 20 GB cap |
| `colab_10b` | `13,631,488` | `10.47B` | `4` | `16,384` | `256` | `2.18 GB` | Free Colab + tight Google Drive |
| `colab_21b` | `27,262,976` | `20.94B` | `8` | `32,768` | `256` | `4.36 GB` | Balanced 15 GB Google Drive |
| `max_43b` | `56,623,104` | `43.49B` | `16` | `65,536` | `256` | `9.06 GB` | Max Free 15 GB Google Drive / Kaggle handoff |
| `nvme_100b` | `134,217,728` | `103.08B` | `32` | `65,536` | `256` | `21.47 GB` | Local NVMe `mmap` & Google TRC `v1.5` streaming |

## Complete Stage 0 -> Stage 6 + TRC Continuous Lab Map (`v1.0 -> v1.5 -> v2.0 -> v3.0`)

Every technique in `PFR-T-Apex-3B` v2.5 maps directly to verified Python modules and Pure-Rust runtime symbols:

| Stage / Wave | Technique | Python Module & Symbol | Rust Runtime Module & Symbol |
|---|---|---|---|
| **Stage 0** | Dual-Pass Hessian `TWLA KOTMS` + `QuIP#` + `E2M-ATQ` | `stage0_graft_prep.py` (`run_stage0_graft_prep`, `collect_dual_pass_hessians`), `quant_ops.py` (`kotms_rotate_weights_np`, `e2m_atq_init_np`) | `simd_v2.rs` (`fwht_inplace`, `PackedBitcos`, `PackedI2S`) |
| **Stage 0** | `DTR-1%` Salient-Column 2-Bit Residual Plan (`dtr_1pct_plan.npz`) | `apex_v25_frontier.py` (`quantize_dtr_1pct`), `stage0_graft_prep.py` (`run_stage0_graft_prep`) | `simd_v2.rs` (`DtrResidualPatch`), `model_apex.rs` (`ApexLayerDtr`) |
| **Stage 0** | `FT-LMH` Frequency-Tiered Vocab (`16K` Hot INT6 / `150K` Cold INT4) | `quant_ops.py` (`build_ft_lmh_split`), `stage0_graft_prep.py` | `simd_v2.rs` (`PackedQ6G256`, `PackedQ4G256`), `model_apex.rs` (`FtLmhHead`) |
| **Stage 0** | `.tfat-v2` Fact Atlas (`irq_super.bin`, `rabitq_meta.bin`, `bg_df.bin`) | `atlas_v2.py` (`TfatV2AtlasCompiler`, `TfatV2AtlasReader`, `RaBitQKeyEncoder`) | `tfat_atlas.rs` (`StaticAtlasTier`, `TfatShard`, `IrqSuperIndex`, `RabitqMetaIndex`, `scan_hamming256_batch`) |
| **Stage 1** | 4-Layer Sliding-Window / 8-Chip `FSDP` Ternary Graft + `L0/L21` Guard | `stage1_graft_train.py` (`run_stage1_training`, `evaluate_boundary_guard_gate`), `kaggle_tpu_v5e8.py` (`run_kaggle_v5e8_pretrain_pipeline`) | `model_apex.rs` (`ApexLinear`, `PfrtApexModel`) |
| **Stage 1** | `8-bit NorMuon` + `Dion3 Gram NS` + `WinQ` + `WSD` + `MuonRT` | `optim_jax.py` (`dion3_gram_newton_schulz_np`, `quantize_momentum_int8_blockwise`, `normuon_row_rms_scale`) | *(training-time optimizer; exports bit-exact trits)* |
| **Stage 1** | `xHC-Flash` (16-Stream Sinkhorn) + `Block AttnRes` + `InfiLoop` Anchor | `model_jax.py` (`_build_xhc_from_params`, `apex_numpy_forward`), `apex_v25_frontier.py` (`sinkhorn_doubly_stochastic`) | `model_apex.rs` (`XhcFlashBlockAttnRes`, `sinkhorn_doubly_stochastic`, `enable_v25_xhc_infiloop`) |
| **Stage 1** | 7-Min (`420s`) Atomic Drive 3-Slot SHA-256 Ring Checkpointer | `checkpoint_tpu.py` (`AtomicTpuDriveCheckpointer`) | *(training persistence)* |
| **Stage 2** | `OPD` Sparse Reverse-KL + `OPSD` Zero-Teacher Self-Distill + `OISD` | `stage2_3_post_train.py` (`opd_sparse_reverse_kl_loss_and_grad`, `opsd_answer_conditioned_loss_and_grad`, `oisd_deep_to_shallow_kl_loss_and_grad`) | *(post-training distillation -> `.pfrt` v2.5)* |
| **Stage 2** | Dequant-Free `TerMA` Pure-Ternary `{-1, 0, +1}` Merge | `quant_ops.py` (`terma_merge_np`, `terma_verify_closure_np`), `stage2_3_post_train.py` (`merge_terma_into_i2_s`) | `simd_v2.rs` (`PackedBitcos`, `PackedI2S`) |
| **Stage 3** | `TaH2` Adaptive Depth ($K=1..16$) + Atlas Reflexive Looping + `RLVR`/`TTRL-GRPO` | `stage2_3_post_train.py` (`tah2_lookahead_and_atlas_loss_and_grads`, `ttrl_maj_at_n_rewards`, `compute_grpo_clipped_loss`) | `model_apex.rs` (`forward_token_detailed`), `tfat_atlas.rs` (`AtlasQueryResult`, `query_for_tah2`) |
| **Stage 3** | `L-PRM` Latent Step Verifier (`0.49M`) + PRM Best-of-N Beam Reranker | `apex_v25_frontier.py` (`LatentPrmHead`), `stage2_3_post_train.py` (`l_prm_step_loss_and_grads`, `prm_weighted_best_of_n`) | `loopmax.rs` (`LatentProcessRewardHead`, `verify_best_of_n_prm`), `main.rs` (`infer --prm-beam`) |
| **Inference** | `Soft Thinking` + Cold-Collapse Snap & `LoopMax` `Chain-Aware` / `LCB Bandit` | `apex_v25_frontier.py` (`soft_thinking_concept_embed`, `chain_aware_accept_length`, `OnlineLcbDraftBandit`) | `model_apex.rs` (`soft_thinking_step`, `generate_soft_thinking`, `HotEmbedBank`), `loopmax.rs` (`chain_aware_accept_len`, `OnlineLcbDraftBandit`, `generate_loopmax`), `main.rs` (`--soft-thinking`, `--chain-aware`) |
| **Inference** | Zero-Growth `ResidualQuant` (2-bit Pass-1) + `Mature-V` Prefix + `LoopFold-B8` | `quant_ops.py` (`residual_quant_encode_np`, `residual_quant_decode_np`) | `simd_v2.rs` (`ResidualQuantKv`, `bitcos_loopfold_b8_matvec`, `loopfold_b8_matvec`), `model_apex.rs` (`ApexKvCache`, `forward_batch8_loopfold`) |
| **Stage 4** | 5-Gate Paired-Seed `MIT WSP` (`PCR >= 0.98`, SHA-256 Replay) + `LoopedWSP` 16-Slot | `stage4_surgical.py` (`evaluate_wsp_abstention_gate`, `verify_bit_identical_sandbox_replay`, `project_orthogonal_to_protected_tokens`, `check_looped_wsp_l1_cleanup`) | *(zero-gradient surgical commit into `.pfrt`)* |
| **Stage 4** | `SkillVec` + `ALTER` / `LOKI` Null-Space + `TaskBankReplayMixer` + `Phase-Mask SEAL` | `stage4_surgical.py` (`alter_project_matrix`, `loki_svd_project_matrix`, `pack_sign_mask_1bit`) | `simd_v2.rs` (`ScCbbBank`), `tfat_atlas.rs` (`is_protected_apex_gate`) |
| **Stage 4** | `TF-IDF Plain-SGD` + 4-Path `CRLEM-v2` `AntipodalRetract` + `.mfit.bin` Shards | `stage4_surgical.py` (`save_shard_microfit`, `load_shard_microfit`, `retract_fact_antipodal`), `atlas_v2.py` (`CrlemV2Overlay`) | `tfat_atlas.rs` (`CrlemAuthorityBus`, `CrlemArbitrationPath::AntipodalRetract`, `ShardMicrofit`, `MicrofitShardCache`) |
| **Stage 5** | `ΣΔ-Sampler` (Zero FP32 Shadow) + `RLT` + `SFPRM` Slerp + `LED` + `Final-Loop Branching` | `stage5_beyond_posttrain.py` (`SigmaDeltaTernaryOptimizer`, `RectifiedLoopedStep`, `SfprmSlerpHalting`, `LatentExplorationDecoder`, `FinalLoopPhaseBrancher`) | *(beyond-post-training continual & loop dynamics)* |
| **Export** | Bit-Exact `.pfrt` v2.5 Binary Packer & Parity Auditor (`include_v25=True`) | `export_pfrt_v2.py` (`export_pfrt_v2`, `load_pfrt_v2`, `audit_pfrt_v2`) | `pfrt_v2_io.rs` (`PfrtV2File`, `PfrtV2Writer`, `PfrtV2Dtype`), `main.rs` (`info`, `verify-smoke`) |
| **Stage 6** | Verifiable Eval Scorecard (`MATH-500`, `HumanEval`, `MBPP`, `GPQA-D`, `AA-Omniscience`, `TaH2`) | `stage6_eval_scorecard.py` (`build_stage6_report`, `write_scorecard_bundle`, `SMOKE_TEST_ONLY` guard) | `stage6_eval_scorecard.py` calls `pfrt_apex_engine` CLI for live CPU telemetry |
| **TRC `v1.0`** | Zero-Cost Launch (`Kaggle v5e-8` -> `Modal Free H100` `$22.71` / `$25` cap) | `kaggle_tpu_v5e8.py`, `modal/modal_h100_posttrain.py`, `lab_lineage.py` | `pfrt_apex_engine` v2.5 (`~1.183 GB` `.pfrt` + `max_43b` Atlas) |
| **TRC `v1.5`** | Wave 1 (`v5e-32` / `v6e-16`): 3D `FSDP+TP` `OPD+OPSD+RLVR+SpyRL` + `nvme_100b` + `InfiLoop` $K=1..32$ | `trc_pod_trainer.py` (`build_trc_pod_plan`, `compute_opd_opsd_rlvr_loss`), `lab_lineage.py` (`evaluate_promotion_gate`) | `tfat_atlas.rs` (`nvme_100b` 32-shard `mmap`), `model_apex.rs` (`K=1..32`) |
| **TRC `v2.0`** | Wave 2 (`v6e-32` / `v6e-64`): 3:1 `GDN-2` (`16_GDN2_6_GQA`, `deltanet-tpu` Pallas) + `CRLEM-v3` Omega + `TTT-Discover` | `trc_pod_trainer.py` (`gdn2_chunked_forward`, `gdn2_dispatch_forward`, `generate_microfit_shard_batch`, `run_wave_lineage_promotion_check`) | `tfat_atlas.rs` (`ShardMicrofit`, `MicrofitShardCache`, `CrlemAuthorityBus`) |
| **TRC `v3.0`** | Wave 3 (`v6e-64` / `v5p-64`): Autonomous Closed-Loop Lab (`PCR >= 0.99`, 250B Atlas, $K=1..64$) | `lab_lineage.py` (`get_blueprint("v3.0")`, `generate_trc_pod_sharding_spec`) | Planned `.pfrt` v3 + Pallas GDN-2 v2 + Rust SIMD v2 |

## Zero-Capital Execution Quickstart

### Tier 1 — Kaggle Free `TPU v5e-8` (Primary, 128 GB HBM) & Colab `TPU v5e-1` (16 GB Fallback)

1. **Primary Unattended Graft (Kaggle `TPU v5e-8`, 8 chips / 128 GB HBM, 9h background `Save & Run All`):**
   - Open [`notebooks/PFRT_Apex_3B_Kaggle_TPU_v5e8.ipynb`](notebooks/PFRT_Apex_3B_Kaggle_TPU_v5e8.ipynb) in Kaggle, select **`TPU VM v5e-8`**, enable **Internet**, attach Kaggle Secret `HF_TOKEN` (never hardcoded), and click **`Save Version -> Save & Run All`**.
   - Local pre-flight audit of the 8-chip topology & HBM budget:
     ```bash
     python3 python/apex/kaggle_tpu_v5e8.py --audit-only --n-chips 8
     python3 python/apex/kaggle_tpu_v5e8.py --mode kaggle_fast --smoke-numpy
     ```
2. **Fallback & Interactive Lab (Colab Free `TPU v5e-1`, 16 GB HBM + 7-Min Atomic Drive Auto-Save):**
   - Open [`notebooks/PFRT_Apex_3B_Colab_TPU_v5e1.ipynb`](notebooks/PFRT_Apex_3B_Colab_TPU_v5e1.ipynb) in Google Colab, select **`Runtime -> Change runtime type -> v5e-1 TPU`**, choose `MODE = "express"` (1–2h single session) or `"full"` (multi-session 420s Drive ping-pong auto-resume), and run Cells 1–7.

### Tier 2 — Modal Serverless Free `H100 80 GB` (`$22.71` / `$30` Monthly Free Credit, `$25` Hard Kill-Switch)

Modal provides `$30.00/month` in free compute credits. `modal/modal_h100_posttrain.py` runs Phase 2A (`OPD` + `OISD` + `TerMA`, `2.50h` / `$9.88`), Phase 2B (`TaH2` $K=1..16$ + `RLVR` + `TTRL-GRPO` + Safety, `2.50h` / `$9.88`), and Phase 2C (Stage 4 Surgical + `.pfrt` Export + Stage 6 Eval + HF Hub Publish, `0.75h` / `$2.96`) for **`$22.71` total** (`$0.00` out-of-pocket) with an enforced **`$25.00` hard cost kill-switch** (`BudgetKillSwitch` + atomic checkpoint flush):

```bash
# 1. Verify exact cost math, 80 GB H100 HBM audit, and $25 kill-switch locally (free)
python3 modal/modal_h100_posttrain.py --dry-run-budget

# 2. Configure Modal secret (zero hardcoded tokens) and run on Modal H100
modal secret create hf-token HF_TOKEN="$HF_TOKEN"
modal run modal/modal_h100_posttrain.py --phase all --mode full
```

### Tier 3 — HF ZeroGPU Blackwell Demo, Google TRC Pod Trainer & Pure-Rust AVX2 CLI

**1. Hugging Face ZeroGPU Blackwell Interactive Demo (`demo/app.py`):**
Includes interactive `TaH2` depth slider ($K=1..16$), `Soft Thinking` toggle, `LoopMax` + `L-PRM` beam toggle, and a live `CRLEM-v2` Episodic Memory tab (`ExactOverride` + `UUE-L` `AntipodalRetract`), with automatic `pfrt_apex_engine` Rust AVX2 CPU fallback:
```bash
python3 demo/app.py --self-test   # Headless VM verification (zero gradio/spaces needed)
python3 demo/app.py               # Launch interactive Gradio UI
```

**2. Google TRC Cloud TPU Pod Continuous Lab Trainer (`python/apex/trc_pod_trainer.py` & `lab_lineage.py`):**
```bash
# Self-test v1.5 (SpyRL + OPD/OPSD/RLVR + InfiLoop K=32) & v2.0 (3:1 GDN-2 0.0 parity + CRLEM-v3 + TTT-Discover)
python3 python/apex/trc_pod_trainer.py --self-test

# Inspect 3D JAX Mesh ("dp", "fsdp", "tp") sharding specs & per-chip HBM budgets for TRC Pods
python3 python/apex/trc_pod_trainer.py --generation v1.5 --pod v5e-32 --plan-only
python3 python/apex/trc_pod_trainer.py --generation v2.0 --pod v6e-32 --plan-only
python3 python/apex/lab_lineage.py --sharding-spec v2.0 --topology v6e-64
```

**3. Pure-Rust AVX2 Runtime (`rust/` — `std` + `rayon = "1.10"`, zero warnings, offline clean):**
```bash
cd rust
RUSTFLAGS="-C target-cpu=native" cargo test --release --offline
RUSTFLAGS="-C target-cpu=native" cargo build --release --offline
cd ..

# Inspect .pfrt v2.5 header, 64B alignment, BITCOS bpw, and FT-LMH split
./rust/target/release/pfrt_apex_engine info ./exports/pfrt_apex_3b_v25.pfrt

# End-to-end runtime verification (BITCOS/I2_S, Batch8 0.00e0, ResidualQuant+Mature-V, FT-LMH, CRLEM-v2)
./rust/target/release/pfrt_apex_engine verify-smoke --model ./exports/pfrt_apex_3b_v25.pfrt --atlas ./atlas/mid_4b --loops 8 --tokens 8

# Microbenchmark BMI2/AVX2 BITCOS vs I2_S and 8-lane LoopFold-B8 kernels
./rust/target/release/pfrt_apex_engine bench-bitcos --rows 3072 --cols 3072 --iters 50

# Benchmark LoopMax + Mature-V + Chain-Aware / OnlineLcbDraftBandit speculation
./rust/target/release/pfrt_apex_engine bench-loopmax ./exports/pfrt_apex_3b_v25.pfrt --k-draft 1 --k-verify 8 --tokens 32 --atlas ./atlas/mid_4b --chain-aware

# Benchmark .tfat-v2 AVX2 Hamming scan latency/QPS + 4-path CRLEM-v2 AntipodalRetract
./rust/target/release/pfrt_apex_engine atlas-bench ./atlas/mid_4b --queries 500 --top-k 4 --n-probe 8

# Run local inference with Soft Thinking or L-PRM Best-of-N Beam Reranker
./rust/target/release/pfrt_apex_engine infer ./exports/pfrt_apex_3b_v25.pfrt 1,7,42,13 --atlas ./atlas/mid_4b --max-tokens 16 --soft-thinking
./rust/target/release/pfrt_apex_engine infer ./exports/pfrt_apex_3b_v25.pfrt 1,7,42,13 --atlas ./atlas/mid_4b --max-tokens 16 --prm-beam
```

**4. Full 6-Gate End-to-End Automated QA Suite:**
```bash
python3 tests/e2e_verify_apex.py
```

## Measured VM Silicon Benchmarks (Grounded Hardware Verification)

All figures below were measured directly on this Linux `x86_64` AVX2 VM CPU using the compiled `--release --offline` `pfrt_apex_engine` binary (`rustc 1.63.0`, `RUSTFLAGS="-C target-cpu=native"`) and pure-NumPy (`python 3.11.2`, `numpy 2.1.3`) mathematical verifiers. No LLM reasoning accuracy numbers (`MATH-500`, `HumanEval`, `MBPP`, `GPQA-D`, `AA-Omniscience`) are fabricated here—real model scores are emitted exclusively by `python/apex/stage6_eval_scorecard.py` against trained checkpoints (`eval_mode = "REAL_CHECKPOINT"`, with `SMOKE_TEST_ONLY` enforced on dry runs).

| Benchmark / Invariant | Command / Test Scope | Verified Measurement |
|---|---|---|
| Rust Crate Unit Tests (`std` + `rayon`) | `cargo test --release --offline` | **`30 / 30` passed**, **`0` compiler warnings** (includes Python↔Rust scale-aware Omniscience parity) |
| Full 6-Gate Automated E2E QA Suite | `python3 tests/e2e_verify_apex.py` | **`43 / 43` checks PASSED** (`0` naming violations, `0` leaked secrets) |
| Live Kaggle `2x Tesla T4` S1 Graft (`11.22h`) | `shlok071/pfr-t-apex-3b-v2-5-t4x2-graft` v1 | Student PPL **`16.014`** vs Teacher **`13.813`** (`1.1593x`; `GSM8K = 7.003`), **`1.364 GB`** `.pfrt` v2.5 `VERIFIED PASS` |
| 4-Pillar Stress Tests (Attractor + Vision + 50K Atlas + RLVR) | `attractor_vision_core.py`, `fact_atlas_omniscience.py`, `modal_h100_rl_harness.py` | `K=32` norm `272.47 -> 9.49` (`imp2 cos=0.9902`), Vision `76.69 MB` (`0.0` text diff), 50K Atlas `8/8` (`omni -0.08 -> +0.28`), Goldilocks `12.12x` |
| `BITCOS` Stream Compression (`3072 x 3072`) | `pfrt_apex_engine bench-bitcos --rows 3072 --cols 3072 --iters 25` | **`1.5270 bpw`** stream, **`6.40 Gweights/s`** unpack |
| `i2s_row4_matvec` / `LoopFold-B8 I2_S` (`3072 x 3072`) | `pfrt_apex_engine bench-bitcos --rows 3072 --cols 3072 --iters 25` | **`124.67 GOPS`** (1-tok) / **`204.98 GOPS`** (`LoopFold-B8`, **`1.64x`**) |
| `bitcos_matvec` / `LoopFold-B8 BITCOS` (`3072 x 3072`) | `pfrt_apex_engine bench-bitcos --rows 3072 --cols 3072 --iters 25` | **`10.76 GOPS`** (1-tok) / **`49.47 GOPS`** (`LoopFold-B8`, **`4.60x`**) |
| `.tfat-v2` AVX2 Hamming & Full Atlas Search (`smoke_10m`) | `pfrt_apex_engine atlas-bench <atlas> --queries 500 --top-k 4 --n-probe 8` | **`6.27 us/q`** (`653.67 Mkeys/s`) Hamming; **`36.85 us/q`** (**`27,138.7 QPS`**) full search |
| 4-Path `CRLEM-v2` + `AntipodalRetract` | `pfrt_apex_engine atlas-bench` + `demo/app.py --self-test` | All 4 paths verified; `had_conflict = true`; `retract_residual_l2 = 0.0` |
| `Batch8 LoopFold` & `LoopMax + Mature-V` Parity (`K=8`) | `pfrt_apex_engine verify-smoke` on Python-exported v2.5 `.pfrt` | **`max_diff = 0.00e0`** (8 lanes); **`exact_greedy_parity = true`**; **`82.0%`** KV memory saved |
| `L-PRM` Latent Step Scorer Latency (`infer --prm-beam`) | `pfrt_apex_engine infer <v25.pfrt> --prm-beam` | **`8.32 us`** mean step scoring latency |
| Stage 4 Surgical Suite (`MIT WSP`, `SkillVec`, `LOKI`, `Phase-Mask SEAL`) | `python3 python/apex/stage4_surgical.py --self-test` | `WSP` 5-gate `PCR = 1.0`, `SkillVec` `max_cos = 0.0`, `Phase-Mask SEAL` forgetting **`0.0`** |
| Stage 5 Beyond-Post-Training (`ΣΔ-Sampler`, `RLT`, `SFPRM`, `LED`) | `python3 python/apex/stage5_beyond_posttrain.py --self-test` | **`67.19%`** RAM cut vs FP32 shadow (**`89.06%`** vs AdamW), **`2,207x`** `RLT` $K=16$ compression |
| TRC Wave 2 `GDN-2` Chunked WY Equivalence (`16_GDN2_6_GQA`) | `python3 python/apex/trc_pod_trainer.py --self-test` | **`output_max_diff = 0.0`**, **`state_max_diff = 0.0`** (`v5e-32`/`v6e-16`/`v6e-32`/`v6e-64` HBM verified) |

## Repository Layout

```text
pfrt_apex_3b/
├── CONTRACT_APEX_V2.md                          # Shared Python <-> Rust binary & architectural contract
├── README.md                                    # Architecture, Stage 0-6 + TRC map, quickstart & VM benchmarks
├── docs/
│   └── TRC_APPLICATION_AND_ROADMAP.md           # Zero-capital roadmap & Google TRC Pod proposal playbook
├── demo/
│   └── app.py                                   # HF ZeroGPU Blackwell Gradio demo + Rust CPU fallback
├── modal/
│   └── modal_h100_posttrain.py                  # Modal $22.71 H100 post-training + $25 hard kill-switch
├── notebooks/
│   ├── PFRT_Apex_3B_Kaggle_TPU_v5e8.ipynb       # Primary: Kaggle TPU v5e-8 (128 GB HBM, 9h Save & Run All)
│   └── PFRT_Apex_3B_Colab_TPU_v5e1.ipynb        # Fallback: Colab Free TPU v5e-1 (16 GB HBM, 7-min Drive ring)
├── python/apex/
│   ├── config.py                                # Apex3BConfig v2.5, TinyApexSmokeConfig, param/disk/HBM audits
│   ├── apex_v25_frontier.py                     # DTR-1%, xHC-Flash Sinkhorn, L-PRM, Soft Thinking, LCB Bandit
│   ├── quant_ops.py                             # FP32 absmean, KOTMS, E2M-ATQ, BITCOS, I2_S, Q4/Q6, TerMA, ResidualQuant
│   ├── model_jax.py                             # Unified Pure-JAX + Pure-NumPy v2.5 PFR-T-Apex model
│   ├── optim_jax.py                             # 8-bit NorMuon, Dion3 Gram NS, WinQ, WSD, MuonRT
│   ├── checkpoint_tpu.py                        # 420s atomic TPU->Drive 3-slot SHA-256 ring checkpointer
│   ├── atlas_v2.py                              # .tfat-v2 RaBitQ compiler, irq_super.bin, bg_df.bin, 4-path CRLEM-v2
│   ├── export_pfrt_v2.py                        # Bit-exact .pfrt v2.5 packer, loader & strict parity auditor
│   ├── kaggle_tpu_v5e8.py                       # 8-chip Kaggle TPU v5e-8 FSDP + 9h/20GB budget guard
│   ├── stage0_graft_prep.py                     # Stage 0: TWLA/QuIP#/E2M-ATQ + DTR-1% + FT-LMH + teacher logits
│   ├── stage1_graft_train.py                    # Stage 1: 4-layer sliding-window graft + DTR-1%/xHC/InfiLoop + L0/L21 guard
│   ├── stage2_3_post_train.py                   # Stage 2-3: OPD, OPSD, OISD, TerMA, TaH2, L-PRM, RLVR/TTRL-GRPO
│   ├── stage4_surgical.py                       # Stage 4: MIT WSP, LoopedWSP, SkillVec, ALTER/LOKI, Phase-Mask SEAL, .mfit.bin
│   ├── stage5_beyond_posttrain.py               # Stage 5: Sigma-Delta Sampler, RLT, SFPRM, LED, Final-Loop Branching
│   ├── stage6_eval_scorecard.py                 # Stage 6: MATH-500, HumanEval/MBPP, GPQA-D, AA-Omniscience, TaH2 scorecard
│   ├── lab_lineage.py                           # Cryptographic lineage.json, Promotion Gates & TRC Pod sharding specs
│   └── trc_pod_trainer.py                       # Google TRC Pod v1.5 (SpyRL/InfiLoop) & v2.0 (3:1 GDN-2/CRLEM-v3/TTT-Discover)
├── rust/
│   ├── Cargo.toml                               # Pure std + rayon = "1.10" (pfrt_apex_engine)
│   └── src/
│       ├── lib.rs                               # Crate root
│       ├── simd_v2.rs                           # AVX2+BMI2 BITCOS, I2_S, DTR-1%, LoopFold-B8, Q4/Q6, SC-CBB, ResidualQuantKv
│       ├── pfrt_v2_io.rs                        # Bit-exact .pfrt v2.5 reader/writer (64B aligned)
│       ├── tfat_atlas.rs                        # Zero-copy mmap .tfat-v2, irq_super, 4-path CRLEM-v2, ShardMicrofit (.mfit.bin)
│       ├── model_apex.rs                        # PfrtApexModel, xHC-Flash, Soft Thinking, Mature-V KV, TaH2, FT-LMH, Batch-8
│       ├── loopmax.rs                           # LoopMax + Mature-V, Chain-Aware/LCB Bandit, L-PRM beam & verify_best_of_n
│       └── main.rs                              # 6-subcommand CLI binary
└── tests/
    └── e2e_verify_apex.py                       # 6-Gate automated static, math, checkpoint, smoke, Rust & v2.5 E2E QA suite
```

## Author, License & Verified Citations

- **Author / Principal Investigator:** Shlok Bendkule (`l4rp7`, ORCID `0009-0004-8376-4387`)
- **License:** Apache-2.0 (base backbone [`Nanbeige/Nanbeige4.3-3B`](https://huggingface.co/Nanbeige/Nanbeige4.3-3B) is Apache-2.0)
- **Ternary Compression & Quantization:** `BITCOS` 1.485-bit bitmap + compacted sign stream (`arXiv:2609.16338`), Strict FP32 Absmean Ternarization (`arXiv:2610.07853`), `TWLA KOTMS` + `E2M-ATQ` (`arXiv:2606.13054`), `TerMA` dequant-free ternary adapters (`arXiv:2608.24469`), `ResidualQuant` rotated 2-bit loop KV cache (`arXiv:2610.10381`)
- **TPU-Native Optimization & Grafting:** Blockwise 8-bit Momentum (`arXiv:2509.23106`), `Dion3` Gram Newton-Schulz (`arXiv:2609.39114`, `arXiv:2608.11612`), MLP-only `NorMuon` (`arXiv:2610.26742`), `WinQ` resets (`arXiv:2605.17471`), `WSD-Linger-Lose` (`arXiv:2609.32902`), Momentum-free `MuonRT` (`arXiv:2610.41104`)
- **Adaptive Looping & Post-Training:** `OPD` on-policy reverse-KL (`arXiv:2609.26708`), `TaH2` lookahead adaptive halting (`arXiv:2609.35748`), `TTRL` `maj@n` GRPO (`arXiv:2504.16084`), Random-Depth Safety (`arXiv:2610.15218`)
- **Fact Atlas, Surgical Repair & Beyond-Post-Training:** `RaBitQ` (`arXiv:2610.02652`), `UUE-L` `AntipodalRetract` (`arXiv:2611.17864`), `MIT WSP` (`arXiv:2611.09382`), `ALTER` (`arXiv:2612.16706`), `SkillVec` (`arXiv:2612.02295`), `TF-IDF` Plain-SGD (`arXiv:2510.15103`), `MIT SEAL` & per-shard microfitting (`arXiv:2506.10943`, `arXiv:2611.20258`), `Sigma-Delta Sampler` (`arXiv:2610.22621`), `RLT` (`arXiv:2611.16265`)

## Free Kaggle `GPU T4 x2` (`32 GB` VRAM) Chained Multi-Account Grafting

For phone-verified Kaggle accounts (`30 hrs/week` free `GPU T4 x2`, `12h` unattended per session, no identity verification required), use [`notebooks/PFRT_Apex_3B_Kaggle_T4x2.ipynb`](notebooks/PFRT_Apex_3B_Kaggle_T4x2.ipynb) backed by [`python/apex/kaggle_t4x2_graft.py`](python/apex/kaggle_t4x2_graft.py):

- **Single-Process 2-GPU Pipeline (`cuda:0` + `cuda:1`):** Zero NCCL deadlocks; `9.38 GiB` peak on `cuda:0` + `9.86 GiB` peak on `cuda:1` (`>5 GiB` headroom per T4) and `~7.5 GB` / `30 GB` host RAM.
- **Live Frozen FP16 Teacher + Full 166,144-Way Chunked KL:** 256-token chunked vocab loss (`0.55 KL + 0.30 CE + 0.10 Hidden Cosine + 0.05 OISD`), `6` simultaneous active FP32-master layers rotating across all 22 layers, `Int8FactoredOptimizer` (`1.01 B/param`), cosine progressive ternary annealing (`lambda_q: 0 -> 1`), `DTR-1%` dual-trit residual, and `L0/L21` `Q4_G256` INT4 boundary guard.
- **Lossless 30h -> 60h -> 90h Multi-Account Chaining:** Keeps `HF_HOME=/tmp/hf_cache` (`0 B` in `/kaggle/working`), writes rolling 25-min atomic `master_resume_fp16.safetensors` (`~6.3 GB`) + `training_state.json` + audited `pfrt_apex_3b_v25.pfrt` (`~1.26 GB`) + `atlas_mid_4b/` (`~0.78 GB`) totaling `~8.5 GB` / `20 GB`, and auto-discovers prior checkpoints from `/kaggle/input/*` with exact dataset cursors.

