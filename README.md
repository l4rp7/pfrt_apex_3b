# PFR-T-Apex-3B (v2.5)

**Phase-Factored Recurrent Ternary Apex Transformer (`4.188B` base / `4.223B` v2.5 neural core grafted from Apache-2.0 `Nanbeige/Nanbeige4.3-3B`; `1.183 GB` analytical pure-`BITCOS` / `1.364 GB` audited `L0/L21` INT4-guarded `.pfrt` v2.5 binary) paired with a Zero-Backprop `.tfat-v2` External Fact Atlas (`5.5M` English Wikipedia facts compiled & packaged in `365.41 MB`), a Zero-Capital Single-Lineage Kaggle + Modal Training Stack (zero Google TRC or weekly-RSI dependency), and a Pure-Rust AVX2 Runtime (`pfrt_apex_engine`, `std` + `rayon` only).**

**Author / Maintainer:** Shlok Bendkule (`l4rp7`) | **ORCID:** `0009-0004-8376-4387` | **License:** Apache-2.0 (grafted from Apache-2.0 [`Nanbeige/Nanbeige4.3-3B`](https://huggingface.co/Nanbeige/Nanbeige4.3-3B))

## Live Pipeline Status & Verified Receipts (As of 2026-12-13)

Zero downstream LLM accuracy scores are fabricated or extrapolated here. Every milestone below reflects primary execution receipts only:

| Stage / Artifact | Compute & Identifier | Status | Verified Ground-Truth Receipt |
|---|---|---|---|
| **Stage 0 (Calibration Prep)** | Kaggle `2x T4` (`63.8s`) | **DONE** | Dual-pass Hessian `DTR-1%` (`48.39%` MSE cut) + `FT-LMH` (`16K` hot INT6 / `150K` cold INT4) |
| **Stage 1 Account 1 (S1+S2)** | Kaggle `2x T4` (`22.44h`) | **COMPLETE** | Step `1,381`, `11.31M` tokens; full-ternary Val PPL **`14.380`** (**`1.0411x`** BF16 teacher `13.813`), FineMath **`18.311`** (beats teacher `22.686`), GSM8K **`5.665`**; audited **`1.364 GB`** `.pfrt v2.5` (SHA-256 `1820ee96...`), `master_resume_fp16.safetensors` (SHA-256 `ad015041...`) |
| **Stage 1 Account 1 (S3 Cooldown)** | Kaggle `2x T4` | **CANCELLED** | **`0s` GPU burned** — **`~7.56h`** preserved for P100 |
| **Account 2 Prep P100 v3** | Kaggle `P100` (`1.083h`) | **COMPLETE** | **`16,006`** frozen SigLIP-Base pages (`6.611 GiB`) + **`24,464`** verified anti-slop traces (`12.84 MB`) |
| **Account 1 CPU 5.5M Fact Atlas** | Kaggle CPU (`0s` GPU/TPU) | **COMPILED & PACKAGED** | `shlok71/pfrt-apex-3b-enwiki-5m-atlas` — **`5,500,000`** unique facts, **`23`** shards, **`365.41 MB`** raw `.tfat-v2`, Hamming exact=`0`, STEM=`33`, OOD=`59`, calibrated gate=`48` |
| **Account 2 Checkpoint B (Stage 2)** | Kaggle `TPU v5e-8` (`v3` running hardened `v2` script) | **QUEUED (LIVE)** | `shlok71/pfr-t-apex-3b-acc2-tpu-v5e-8-ckpt-b` (`kernelId: 151795929`, Version `3`, `status: queued`, `hasFailureMessage: false`, `8.331 GiB/chip` peak, `6.159 GiB` headroom, FP32 master + XLA BF16+SR, Q-tiled attn, chunked CE) — **NOT YET EVALUATED** |
| **Checkpoints C, D, E, F & Stage 7** | Acc2 T4x2 / TPU v5e-8 / Modal H100 / Local Rust CPU | **PENDING** | **NOT YET EVALUATED** — downstream `MATH-500`, `AIME 24/25`, `GPQA-D`, `HumanEval+`, `MBPP+`, `LiveCodeBench`, `Terminal-Bench`, `DocVQA`/`ChartQA`/`MathVista`, `AA-Omniscience`, and blind pairwise win rates remain strictly `PENDING` |

## Architecture Overview

`PFR-T-Apex-3B` v2.5 transforms the 22-layer `Nanbeige4.3-3B` backbone (`hidden=3072`, `intermediate=10752`, `48Q/8KV` 6:1 GQA, `head_dim=128`, untied `166,144` vocab) into an adaptive-depth **1.485-bit `BITCOS` + `DTR-1%` ternary reasoning engine** paired with an externalized `.tfat-v2` Fact Atlas, `CRLEM-v2` episodic authority arbitration, Equilibrium Attractor recurrence (`K=2..32`), Joint `TaH2` adaptive halting, frozen `76.69 MB` Vision-Document grafting, `L-PRM` latent step verification, `KV4-RL` sink-protected INT4 rollout KV caching, `DenseSteer` (`12,296 B` `DSTR`), and `AntislopBacktracker` decoding.

```mermaid
flowchart TB
    IN["Input Token IDs (vocab=166,144)"] --> EMB["Q4_G256 Embeddings (510.39M, d=3072)"]
    VIS["Frozen INT4 SigLIP-Base + 2x2 SwiGLU Projector (76.69 MB, 144 tok/page)"] --> LOOP_ENTRY
    EMB --> SOFT["Soft Thinking Concept Embed + Cold-Collapse Snap"]
    SOFT --> LOOP_ENTRY["Entry & Milestone .tfat-v2 Injection + Equilibrium Attractor Anchor"]

    subgraph ATLAS_BUS["Scale-Calibrated .tfat-v2 Fact Atlas (5.5M Packaged, gate=48) & 4-Path CRLEM-v2 Bus"]
        QENC["RaBitQ Walsh-Hadamard 256-bit Key Encoder"]
        IRQ["2-Level irq_super.bin (256 Super-Centroids) + rabitq_meta.bin + bg_df.bin"]
        STATIC["StaticAtlasTier (.tfat-v2 mmap Shards: 23 Shards / 365.41 MB Raw)"]
        CRLEM["CRLEM-v2 Episodic Overlay (StaticFallback / ExactOverride / CalibratedBlend / AntipodalRetract)"]
        MFIT["Per-Shard Microfits (shard_XXXX.mfit.bin, ALTER/LOKI Rank-8 LRU Cache)"]
        QENC --> IRQ --> STATIC --> CRLEM
        STATIC --> MFIT
    end

    EMB --> QENC
    CRLEM -->|"UltraMemV2 SiLU Gate (d_atlas=512 -> 3072)"| LOOP_ENTRY
    CRLEM -->|"conf, min_hamming, had_conflict"| TAH2

    subgraph LOOP_CORE["22-Layer BITCOS 1.485-bit + DTR-1% + L0/L21 INT4 Guard Core (1.364 GB Audited)"]
        LPDST["LP-DST Per-Pass Diagonal Gains + DenseSteer 12 KB DSTR Residual Steering"]
        GQA["6:1 GQA (48Q / 8KV, d=128) + ResidualQuant INT2 KV + KV4-RL + Mature-V"]
        SCCBB["SC-CBB 20 1-Bit Sign Atoms (1,140 Virtual Phases via XOR)"]
        SWIGLU["BITCOS + DTR-1% Salient-Col SwiGLU FFN + Clocked ODE Retention"]
        ARLOOP["ARLoop Depth Attention (W=4) + L-PRM Latent Step Verifier (0.49M)"]
        LPDST --> GQA --> SCCBB --> SWIGLU --> ARLOOP
    end

    LOOP_ENTRY --> LPDST
    TAH2["Joint TaH2 Adaptive & Atlas-Reflexive Loop Controller"] -->|"Reflexive Re-Loop on conflict or low conf"| LPDST
    ARLOOP --> TAH2
    ARLOOP --> HEAD["FT-LMH Frequency-Tiered Head (16,384 Hot INT6 + 149,760 Cold INT4)"]
    HEAD --> SPEC["LoopMax + LoopFold-B8 + AntislopBacktracker + L-PRM Best-of-N Beam"]
```

### Analytical Parameter & `.pfrt` v2.5 Binary Footprint (`python/apex/config.py`)

| Component | `Apex3BConfig` Params | `.pfrt` v2.5 Dtype | Pure `BITCOS` (Analytical) | `L0/L21` INT4 Guard (Audited) |
|---|---:|---|---:|---:|
| 22 Transformer Linear Layers (`3072` / `10752`, 6:1 GQA) | `3,148,873,728` | `BITCOS` (`1.536 bpw` eff.) / `Q4_G256` guard | `604.74 MB` | `697.37 MB` |
| Layer & Final RMSNorms | `138,240` | `F32` | *(in norms + adapters)* | *(in norms + adapters)* |
| Untied `embed_tokens` (`166,144 x 3072`) | `510,394,368` | `Q4_G256` | `263.17 MB` | `263.17 MB` |
| `FT-LMH` Hot `lm_head` (`16,384 x 3072` + `hot_ids`) | `50,331,648` | `Q6_G256` + `F32` IDs | `38.60 MB` | `38.60 MB` |
| `FT-LMH` Cold `lm_head` (`149,760 x 3072`) | `460,062,720` | `Q4_G256` | `237.22 MB` | `237.22 MB` |
| Base Apex Adapters (`LP-DST`, `TaH2`, `ARLoop`, `Clocked ODE`, `UltraMemV2`, `SC-CBB`) | `6,175,259` canonical / `17,973,275` ext. | `F32` + `BIT1` (`7.68 KB`) | `25.02 MB` | `25.02 MB` |
| **v2.5 Add-ons (`DTR-1%` + `xHC-Flash` + `L-PRM` + `InfiLoop`)** | **`35,215,570`** (`34.67M` DTR + `0.49M` L-PRM + `52.5K` xHC) | `I2_S` (`dtr_q2`) + `F32` | **`+13.84 MB`** | **`+12.78 MB`** |
| **Total Neural Model (Analytical vs S1+S2 Audited `.pfrt` v2.5)** | **`4.188B` / `4.223B`** | Magic `PFRT\x02\x00\x00\x00`, 64B aligned | **`1.183 GB`** (v2.5) | **`1.364 GB` audited** (`1820ee96...`; release cap `<= 1.40 GB`) |

### `.tfat-v2` External Fact Atlas Presets & Live Packaged 5.5M Atlas

| Preset / Live Package | Slots / Facts | Shards | Raw `.tfat-v2` Disk | Calibrated Gate / Role |
|---|---:|---:|---:|---|
| `smoke_10m` | `16,384` | `1` | `~1.0 MiB` | Local VM & 6-Gate CI parity |
| **`enwiki_5m` (LIVE PACKAGED)** | **`5,500,000` unique facts** | **`23`** | **`365.41 MB`** | **`shlok71/pfrt-apex-3b-enwiki-5m-atlas` (exact=`0`, STEM=`33`, OOD=`59`, gate=`48`)** |
| `mid_4b` | `5,242,880` (`4.03B` params) | `4` | `~0.78 GiB` | Single-session Colab / Kaggle preset |
| `colab_10b` / `colab_21b` | `13.6M`–`27.3M` | `4`–`8` | `2.18–4.36 GB` | Free Colab + 15 GB Google Drive |
| `max_43b` / `nvme_100b` | `56.6M`–`134.2M` | `16`–`32` | `9.06–21.47 GB` | High-capacity local NVMe `mmap` streaming |

## Single-Lineage Zero-Capital Pipeline Map (Stage 0 -> Checkpoints B–F -> Stage 7)

| Stage / Checkpoint | Technique & Role | Python Module / Notebook | Rust Runtime Module & Symbol |
|---|---|---|---|
| **Stage 0** | Dual-Pass Hessian `TWLA KOTMS` + `E2M-ATQ` + `DTR-1%` + `FT-LMH` | `stage0_graft_prep.py`, `quant_ops.py`, `apex_v25_frontier.py` | `simd_v2.rs` (`fwht_inplace`, `PackedBitcos`, `DtrResidualPatch`), `model_apex.rs` (`FtLmhHead`) |
| **Stage 1 (S1+S2 DONE)** | Dual-T4 6-Layer Sliding-Window Ternary Graft + `L0/L21` Guard (`14.380` PPL) | `kaggle_t4x2_graft.py`, `notebooks/PFRT_Apex_3B_Kaggle_T4x2.ipynb`, `stage1_graft_train.py` | `model_apex.rs` (`ApexLinear`, `PfrtApexModel`) |
| **Prep & 5.5M Atlas (DONE)** | Frozen `SigLIP-Base` Bank (`16,006` pages) + Anti-Slop Traces (`24,464`) + `5.5M` Wikipedia Atlas | `notebooks/kaggle_acc2_prep_vision_antislop.py`, `notebooks/kaggle_cpu_atlas_5m_builder.py`, `atlas_bulk_builder.py`, `frontier_trace_curator.py` | `tfat_atlas.rs` (`StaticAtlasTier`, `TfatShard`, `IrqSuperIndex`, `scan_hamming256_batch`) |
| **Checkpoint B (QUEUED)** | Acc 2 `TPU v5e-8` Full-22L XLA SPMD FSDP, Equilibrium Attractor `K=4`, Joint `TaH2`, `BF16+SR` | `notebooks/kaggle_acc2_tpu_v5e8_stage2_ckpt_b.py`, `stage2_tpu_v5e8_trainer.py`, `attractor_vision_core.py`, `frontier_2026_upgrades.py` | `model_apex.rs` (`forward_token_detailed`) |
| **Checkpoint C (PENDING)** | Acc 2 `2x T4` Strictly Frozen-Backbone Vision-Doc Projector (`76.69 MB`) + `L-PRM` + Omniscience | `notebooks/kaggle_acc2_t4x2_ckpt_c_vision_lprm.py`, `fact_atlas_omniscience.py` | `loopmax.rs` (`LatentProcessRewardHead`, `verify_best_of_n_prm`) |
| **Checkpoint D (PENDING)** | Acc 2 `TPU v5e-8` 8-Chip DAPO Clip-Higher + Goldilocks RLVR + `ALP` + `KV4-RL` + `BF16+SR` | `notebooks/kaggle_acc2_tpu_v5e8_stage3_ckpt_d.py`, `stage2_3_post_train.py` | `frontier_2026.rs` (`Kv4RlBlock`), `simd_v2.rs` (`ResidualQuantKv`) |
| **Checkpoint E (PENDING)** | Modal `1x H100` (`3.40h` cap inside `$30/mo` Starter credit, `$25` kill-switch) Unified 45% Coding / 30% Terminal-Bench / 25% Headless-Browser Visual/3D RLVR | `notebooks/modal_h100_ckpt_e_agentic_rlvr.py`, `browser_visual_rlvr.py`, `modal_h100_rl_harness.py`, `modal/modal_h100_posttrain.py` | *(trained weights -> Checkpoint F polish & `.pfrt` v2.5 export)* |
| **Checkpoint F (PENDING)** | `FTPO` Anti-Slop Polish + `WSP` 2-Sigma Gate + `DenseSteer` `12,296 B` `DSTR` + 3-Tier Eval | `notebooks/kaggle_acc2_ckpt_f_polish_and_3tier_eval.py`, `stage6_eval_scorecard.py`, `export_pfrt_v2.py` | `frontier_2026.rs` (`DenseSteerVec`, `AntislopBacktracker`), `pfrt_v2_io.rs` |
| **Stage 7 (PENDING)** | Pre-Publish Non-Stop Quadruple-Gate WSP Surgical Marathon (`PCR >= 0.98`, `distinct_3 >= 0.72`, `pushback >= 0.90`) | `stage7_wsp_marathon.py`, `stage4_surgical.py`, `stage5_beyond_posttrain.py` | `tfat_atlas.rs` (`CrlemAuthorityBus`, `ShardMicrofit`, `AntipodalRetract`) |

*(Note: `python/apex/trc_pod_trainer.py` and `docs/TRC_APPLICATION_AND_ROADMAP.md` are retained strictly as optional archived research blueprints with zero dependency in the production single-lineage pipeline.)*

## 3-Tier Evaluation & Kaggle Benchmarks AI Quota Policy

Independent verification is enforced by `python/apex/stage6_eval_scorecard.py` (**Schema v3**) and `notebooks/kaggle_acc2_ckpt_f_polish_and_3tier_eval.py`:

- **Tier 1 (Deterministic Verifiers):** `MATH-500` (nested-brace LaTeX + SymPy), `AIME 2024` / `AIME 2025` / `AIME 24/25`, `GPQA-D` (article-safe MCQ extractor + Wilson 95% CI), `HumanEval` / `HumanEval+` / `MBPP` / `MBPP+` (AST-guarded, allowlisted stdlib `_safe_import`, timeout-isolated worker), `LiveCodeBench` (stdin/stdout + `release_date_cutoff`), `Terminal-Bench subset` (strictly container-verified receipts), `DocVQA` (ANLS), `ChartQA` (5% relaxed numeric), `MathVista`, and `AA-Omniscience` (`acc - hallu`).
- **Tier 2 (Blind Pairwise Kaggle Benchmarks AI Quota Judge):** Uses Kaggle Benchmarks AI Quota (`$10/day`, `$100–$200/mo`) **strictly for independent evaluation**—**NEVER** for distilling closed models into Apache-2.0 weights (`assert_no_judge_distillation_leak()` enforced). Runs dual-order `(A,B)` / `(B,A)` position-swapped blind matchups (`PFR-T-Apex-3B` vs `Nanbeige4.3-3B` and `Qwen4-35B-A3B`), computes pure-NumPy AlpacaEval-LC equal-length win rates (`lc_win_rate`), excludes contender families (`nanbeige`, `qwen`, `pfrt`) from the judge panel, hard-clamps `extra_api_params={"max_tokens": 2048..8000}`, and rejects length-truncated verdicts (`finish_reason == "length"`).
- **Tier 3 (Anti-Slop, Footprint & Contamination Audit):** Enforces `>= 25` anti-slop patterns (`slop_rate <= 2%`), `distinct_3 >= 0.72`, `ngram_repeat_rate <= 0.08`, `pushback_stability >= 0.90`, `.pfrt v2.5 <= 1.40 GB`, exact `12,296`-byte `DSTR`, and `13-gram` (`<= 1.0%`) + `8-gram` contamination audits against training corpora and the 5.5M Fact Atlas.
- **3-State Anti-Fabrication Guard:** `SMOKE_TEST_ONLY` (`publishable = False`), `PARTIAL_REAL_CHECKPOINT` (`publishable = False`, omitted suites stamped `PENDING_NOT_EVALUATED` with `score = None`), and `REAL_CHECKPOINT_COMPLETE` (`publishable = True` only when SHA-256 and all release gates pass).

## Zero-Capital Execution Quickstart

### 1. Pure-Rust AVX2 Runtime (`rust/` — `std` + `rayon = "1.10"`, zero warnings, offline clean)
```bash
cd rust
RUSTFLAGS="-C target-cpu=native" cargo test --release --offline
RUSTFLAGS="-C target-cpu=native" cargo build --release --offline
cd ..

./rust/target/release/pfrt_apex_engine info ./exports/pfrt_apex_3b_v25.pfrt
./rust/target/release/pfrt_apex_engine verify-smoke --model ./exports/pfrt_apex_3b_v25.pfrt --atlas ./atlas/mid_4b --loops 8 --tokens 8
./rust/target/release/pfrt_apex_engine bench-bitcos --rows 3072 --cols 3072 --iters 50
./rust/target/release/pfrt_apex_engine bench-loopmax ./exports/pfrt_apex_3b_v25.pfrt --k-draft 1 --k-verify 8 --tokens 32 --atlas ./atlas/mid_4b --chain-aware
./rust/target/release/pfrt_apex_engine atlas-bench ./atlas/mid_4b --queries 500 --top-k 4 --n-probe 8
```

### 2. 3-Tier Evaluation Scorecard & Checkpoint F Dry-Run / Live Verification
```bash
# Schema v3 Stage 6 Scorecard self-test (verifies GPQA fix, timeout sandbox, Tier 2 LC/swap, 13-gram audit)
python3 python/apex/stage6_eval_scorecard.py --self-test

# Checkpoint F FTPO + WSP + DenseSteer 12 KB DSTR + 3-Tier Evaluator dry-run
python3 notebooks/kaggle_acc2_ckpt_f_polish_and_3tier_eval.py --dry-run

# Full 6-Gate End-to-End Automated QA Suite
python3 tests/e2e_verify_apex.py
```

### 3. Modal Serverless Free `H100 80 GB` (`$22.71` / `$30` Monthly Starter Credit, `$25` Hard Kill-Switch)
```bash
python3 modal/modal_h100_posttrain.py --dry-run-budget
python3 notebooks/modal_h100_ckpt_e_agentic_rlvr.py --dry-run
```

### 4. Hugging Face ZeroGPU Interactive Demo (`demo/app.py`)
```bash
python3 demo/app.py --self-test
python3 demo/app.py
```

## Measured Hardware & Verification Telemetry

All hardware telemetry below was measured directly on Linux `x86_64` AVX2 (`rustc 1.63.0`, `RUSTFLAGS="-C target-cpu=native"`) and live Kaggle runs. Downstream LLM accuracy benchmarks remain strictly `PENDING / NOT YET EVALUATED` until Checkpoint F and Stage 7 complete.

| Benchmark / Invariant | Command / Verification Scope | Verified Measurement |
|---|---|---|
| Live Kaggle `2x T4` Stage 1 S1+S2 (`22.44h`) | Account 1 S1+S2 graft (`1,381` steps, `11.31M` tok) | Val PPL **`14.380`** vs **`13.813`** (`1.0411x`), FineMath **`18.311`** beats **`22.686`**, GSM8K **`5.665`**, `.pfrt` **`1.364 GB`** (`1820ee96...`), resume (`ad015041...`) |
| Acc 2 Prep `P100` v3 (`1.083h`) | `kaggle_acc2_prep_vision_antislop.py` | **`16,006`** SigLIP pages (`6.611 GiB`) + **`24,464`** verified anti-slop traces (`12.84 MB`) |
| Acc 1 CPU 5.5M Fact Atlas (`0s` GPU/TPU) | `shlok71/pfrt-apex-3b-enwiki-5m-atlas` | **`5,500,000`** unique facts, **`23`** shards, **`365.41 MB`** raw `.tfat-v2` (exact=`0`, STEM=`33`, OOD=`59`, gate=`48`) |
| 4-Pillar & 2026 Upgrade Stress Tests | `attractor_vision_core.py`, `fact_atlas_omniscience.py`, `frontier_2026_upgrades.py` | `K=32` norm `272.47 -> 9.49` (`imp2 cos=0.9902`), Vision `76.69 MB` (`0.0` text diff), 50K Atlas `8/8` (`omni -0.08 -> +0.28`), `FTPO` `95.23%` slop cut, `DenseSteer` `12,296 B` exact |
| `BITCOS` & `LoopFold-B8` Fused AVX2 (`3072²` / `10752×3072` / `3072×10752`) | `pfrt_apex_engine bench-bitcos` (2-core Xeon 6985P-C, `rustc 1.63.0`) | `BITCOS` **`68.05–70.61 GOPS`** (`5.16–5.89x`); `LoopFold-B8 BC` **`259.85–269.65 GOPS`** (peak **`279.53`**, `3.82–4.48x`); `LoopFold-B8 I2S` **`384.19–422.25 GOPS`** (peak **`449.33`**, `1.48–2.14x`) |
| `Kv4RlBlock` AVX2 + `f16` & `CoW` KV Prefix Forking | `cargo test --release` (`frontier_2026.rs` + `loopmax.rs`) | `L=4096`: quant **`6.20x`**, attn dot **`34.49x`** (`18.30 us`), **`3.846x` RAM cut**, score cos **`0.99755`**; `CoW` 8× fork (`L=2048`): **`2.91 ms`** vs `15.05 s` (**`~5,170x`**, `0 B` prompt dup) |
| `.tfat-v2` Hybrid v2.6 + `FLX2` Lexical Sidecar & AVX2 Hamming | `pfrt_apex_engine atlas-bench` & `fact_atlas_omniscience.py` | **`4.83 us/q`** (`848.25 Mkeys/s`) Hamming; **`28.64 us/q`** (**`34,910.5 QPS`**) full search; Hybrid v2.6 **`+13.75 pts`** net lift, **`0.00%`** hallucination (`0.760 ms` p50 @ 5.75M, `1.242 ms` @ 10M) |
| `Batch8 LoopFold`, `LoopMax`, & `.pfrt v2.5` `I2_S` Wire Parity | `pfrt_apex_engine verify-smoke` + Python `audit_pfrt_v2` | **`max_diff = 0.00e0`** (8 lanes); **`exact_greedy_parity = true`**; **`82.0%`** KV saved; `dtr_q2` `I2_S` **`16x`** smaller than `F32` (`max_exact_ref_err = 0.0`) |
| Anti-Slop 200 Suite, `FTPO`, `12 KB` Steer & 8-Gate Chaos Red-Team | `antislop_suite_200.py`, `chaos_redteam_suite.py`, `e2e_verify_apex.py` | `oracle_gold = 1.0`, all 5 gaming bots **`0.0`**, `FTPO` **`97.33%`** slop cut (`0.0` bg drift), `DSTR` **`12,296 B`** (rejects `dim=0`/`NaN`/`Inf`), **`8/8`** Chaos Gates (`0` advisories), **`63/63`** E2E + **`43/43`** Rust tests (`0` warnings) |
| `Q-006` Fused CUDA/Triton & Apple Silicon Metal/MLX Kernels (`.pfrt v2.5`) | `kernels/cuda_triton/pfrt_triton_kernels.py`, `kernels/metal_mlx/pfrt_mlx_runtime.py` | Bit-exact **`0.0`** unpack parity (`I2_S`/`BITCOS` on live `.pfrt v2.5` fixtures), `Kv4RlBlock` attn cos **`0.999914`** (CUDA) / **`0.999939`** (Metal) at `3.65x–3.76x` cut, `CoW` Best-of-16 **`0 B`** dup (`4.47e-8` / `1.34e-7` diff); GPU/Mac hardware timings remain modeled rooflines pending physical hardware |
| `Q-007` Vibe-Coder 5-Slice Curator, Browser Visual RLVR, Visual TTT & 50-Prompt Gauntlet | `vibecoder_trace_curator.py`, `browser_visual_rlvr.py`, `vibecoder_gauntlet_50.py`, `adaptive_ttt_controller.py`, `stage6_eval_scorecard.py` | 5-slice curator **`15/15`** golden (`1.0`) & **`9/9`** slop/broken rejected (`1.0`, Phase 4 of Acc 1 P100 `9.992 GiB`, `3.02h`); Browser RLVR **`7/7`** gates (`browser_reward_gap=0.8901` in Ckpt E); 50-Prompt Gauntlet (`50` decon hashes, `oracle=1.0`, 4 bots `0.0`, offline-only Kaggle aesthetic judge); `VisualRenderRepairLoop` non-regression rollback + `76.46 MB` SigLIP anomaly gate |
| Stage 4 Surgical, Stage 5 Dynamics & Stage 7 Quad-Gate WSP | `stage4_surgical.py`, `stage5_beyond_posttrain.py`, `stage7_wsp_marathon.py` | `WSP` `PCR = 1.0`, `SkillVec` `max_cos = 0.0`, `Phase-Mask SEAL` forgetting **`0.0`**, `ΣΔ-Sampler` `67.19%` RAM cut, Quad-Gate blocks **`8/8`** attacks (`0` FPs on 200-trial null) |

## Repository Layout

```text
pfrt_apex_3b/
├── CONTRACT_APEX_V2.md                              # Shared Python <-> Rust binary & architectural contract
├── README.md                                        # Live status ledger, architecture, 3-tier eval & quickstart
├── docs/
│   ├── PFRT_APEX_3B_TECHNICAL_PAPER.md              # Living technical paper with verified 2026-12-13 receipts
│   ├── MASTER_CONTEXT_AND_PLAN.txt                  # Persistent master plan & zero-capital invariants
│   └── TRC_APPLICATION_AND_ROADMAP.md               # Archived optional scale-out blueprint (non-dependency)
├── demo/
│   └── app.py                                       # HF ZeroGPU Gradio demo + Rust AVX2 CPU fallback
├── kernels/
│   ├── cuda_triton/                                 # Q-006: Fused CUDA C++17 & Triton .pfrt v2.5 + Kv4 + CoW kernels (RTX 3090/4090/H100)
│   └── metal_mlx/                                   # Q-006: Fused Metal MSL v3.1 & MLX zero-copy mmap .pfrt v2.5 kernels (M1-M5 Max)
├── modal/
│   └── modal_h100_posttrain.py                      # Modal H100 budget-guarded post-training ($25 hard kill-switch)
├── notebooks/
│   ├── PFRT_Apex_3B_Kaggle_T4x2.ipynb               # Stage 1 Account 1 Dual-T4 grafting notebook
│   ├── PFRT_Apex_3B_Kaggle_TPU_v5e8.ipynb           # Kaggle TPU v5e-8 interactive notebook
│   ├── PFRT_Apex_3B_Colab_TPU_v5e1.ipynb            # Colab TPU v5e-1 fallback notebook
│   ├── kaggle_acc2_prep_vision_antislop.py          # Acc 2 Prep P100 v3 (16,006 SigLIP pages + 24,464 traces)
│   ├── kaggle_cpu_atlas_5m_builder.py               # Acc 1 CPU 5.5M English Wikipedia .tfat-v2 Atlas builder
│   ├── kaggle_cpu_atlas_10m_expander.py             # Zero-GPU CPU 10M+ Hybrid v2.6 + FLX2 Atlas expander
│   ├── kaggle_acc1_p100_data_and_vision_upgrade.py  # Acc 1 P100 (~3.02h) Vision AnyRes + High-Signal Data + Phase 4 5-Slice Vibe-Coder upgrade
│   ├── kaggle_acc2_tpu_v5e8_stage2_ckpt_b.py        # Checkpoint B: Acc 2 TPU v5e-8 full-22L K=4 + Joint TaH2
│   ├── kaggle_acc2_t4x2_ckpt_c_vision_lprm.py       # Checkpoint C: Acc 2 T4x2 frozen-backbone Vision + L-PRM
│   ├── kaggle_acc2_tpu_v5e8_stage3_ckpt_d.py        # Checkpoint D: Acc 2 TPU v5e-8 8-chip DAPO/ALP/KV4-RL RLVR
│   ├── modal_h100_ckpt_e_agentic_rlvr.py            # Checkpoint E: Modal H100 unified Coding (45%) + Terminal (30%) + Headless-Browser Visual/3D (25%) RLVR
│   └── kaggle_acc2_ckpt_f_polish_and_3tier_eval.py  # Checkpoint F: FTPO/WSP/DenseSteer + 3-Tier Evaluator (v3)
├── python/apex/
│   ├── config.py                                    # Apex3BConfig v2.5, param/disk/HBM audits
│   ├── apex_v25_frontier.py                         # DTR-1%, xHC-Flash, L-PRM, Soft Thinking, LCB Bandit
│   ├── attractor_vision_core.py                     # Equilibrium Attractor, 2-step Neumann grad, 76.69 MB Vision graft
│   ├── frontier_2026_upgrades.py                    # BF16+SR, Joint TaH2, ALP+KV4-RL, FTPO, DenseSteer
│   ├── frontier_trace_curator.py                    # 5-pillar verifiable trajectory & anti-slop curator
│   ├── antislop_suite_200.py                        # 200-prompt ungameable Anti-Slop/Sycophancy suite + FTPO + 12 KB Steer
│   ├── vibecoder_trace_curator.py                   # Q-007(1): 5-slice Vibe-Coder/3D/Canvas/Web/SVG/Full-Stack curator (10K-15K traces)
│   ├── browser_visual_rlvr.py                       # Q-007(2): Headless Chromium/Playwright SwiftShader visual/motion/layout RLVR verifier
│   ├── vibecoder_gauntlet_50.py                     # Q-007(3): 50-Prompt Streamer & Vibe-Coder Gauntlet + offline-only Kaggle aesthetic judge
│   ├── chaos_redteam_suite.py                       # 8-Gate adversarial Chaos Red-Team verification suite
│   ├── quant_ops.py                                 # FP32 absmean, KOTMS, E2M-ATQ, BITCOS, I2_S, TerMA, ResidualQuant
│   ├── model_jax.py                                 # Unified JAX + NumPy v2.5 PFR-T-Apex model
│   ├── optim_jax.py                                 # 8-bit NorMuon, Dion3 Gram NS, WinQ, WSD, MuonRT
│   ├── checkpoint_tpu.py                            # Atomic SHA-256 ring checkpointer
│   ├── atlas_v2.py                                  # .tfat-v2 RaBitQ compiler/reader & 4-path CRLEM-v2
│   ├── atlas_bulk_builder.py                        # Streaming multi-million Wikipedia .tfat-v2 compiler
│   ├── fact_atlas_omniscience.py                    # Scale-aware Binomial Hamming & 2-signal AA-Omniscience gate
│   ├── export_pfrt_v2.py                            # Bit-exact .pfrt v2.5 packer, loader & parity auditor
│   ├── kaggle_t4x2_graft.py                         # Dual-T4 single-process grafting runner
│   ├── kaggle_tpu_v5e8.py                           # Kaggle TPU v5e-8 FSDP runner
│   ├── stage0_graft_prep.py                         # Stage 0 calibration & DTR-1%/FT-LMH prep
│   ├── stage1_graft_train.py                        # Stage 1 sliding-window ternary graft
│   ├── stage2_remodel_trainer.py                    # Stage 2 remodeling trainer
│   ├── stage2_tpu_v5e8_trainer.py                   # Stage 2 TPU v5e-8 XLA SPMD trainer
│   ├── stage2_3_post_train.py                       # OPD, OPSD, OISD, TerMA, TaH2, L-PRM, RLVR/TTRL-GRPO
│   ├── modal_h100_rl_harness.py                     # Goldilocks sandbox RLVR & anti-bloat reward harness
│   ├── adaptive_ttt_controller.py                   # Adaptive test-time loop router, PRMV consensus & Stage 6 VisualRenderRepairLoop
│   ├── stage4_surgical.py                           # MIT WSP, LoopedWSP, SkillVec, ALTER/LOKI, SEAL, .mfit.bin
│   ├── stage5_beyond_posttrain.py                   # Sigma-Delta Sampler, RLT, SFPRM, LED, Final-Loop Branching
│   ├── stage6_eval_scorecard.py                     # Stage 6 3-Tier Evaluator, Blind Pairwise Judge & Contamination Audit (v3)
│   ├── stage7_wsp_marathon.py                       # Stage 7 Quadruple-Gate Non-Stop WSP Marathon Engine
│   ├── weekly_rsi_runner.py                         # Optional post-release continual utility (non-core)
│   ├── lab_lineage.py                               # Cryptographic lineage.json & promotion gates
│   └── trc_pod_trainer.py                           # Archived optional large-pod blueprint (non-dependency)
├── rust/
│   ├── Cargo.toml                                   # Pure std + rayon = "1.10" (pfrt_apex_engine)
│   └── src/
│       ├── lib.rs                                   # Crate root
│       ├── simd_v2.rs                               # AVX2+BMI2 BITCOS, I2_S, DTR-1%, LoopFold-B8, Q4/Q6, ResidualQuantKv
│       ├── pfrt_v2_io.rs                            # Bit-exact .pfrt v2.5 reader/writer (64B aligned)
│       ├── tfat_atlas.rs                            # Zero-copy mmap .tfat-v2, irq_super, 4-path CRLEM-v2, ShardMicrofit
│       ├── model_apex.rs                            # PfrtApexModel, Soft Thinking, Mature-V KV, TaH2, FT-LMH, Batch-8
│       ├── loopmax.rs                               # LoopMax + Mature-V, Chain-Aware/LCB Bandit, L-PRM beam
│       ├── frontier_2026.rs                         # DenseSteerVec (DSTR 12 KB), AntislopBacktracker, Kv4RlBlock
│       ├── server.rs                                # Pure-std OpenAI HTTP/SSE --serve server (Q-009 loopback/Host/Origin security)
│       └── main.rs                                  # 7-subcommand CLI binary (incl. --serve & core-1 --threads default)
│   └── tests/binary_fuzz_tests.rs                   # 21 malformed .pfrt v2.5 & .tfat-v2 fuzz tests (0 panics / 0 OOB)
├── packaging/
│   ├── chat_template.jinja                          # Canonical ChatML + <think> + /no_think + OpenAI tools template
│   ├── generation_config.json                       # Locked sampling defaults (T=0.6, top_p=0.95, think_budget=0.70)
│   ├── Modelfile                                    # Canonical Ollama Modelfile with locked sampling parity
│   └── format_parity_harness.py                     # 3-way template parity & 3-format numeric parity harness
├── .github/workflows/release.yml                    # Portable cross-OS release CI (zero target-cpu=native) + SHA256SUMS
└── tests/
    └── e2e_verify_apex.py                           # 6-Gate (70-check) automated static, math, checkpoint, smoke, Rust, Q-006/Q-007/Q-008 QA suite
```

## Q-008 Core Runtime, Context & Day-1 Usability Gates (Verified)

All Q-008 runtime, portability, context, hygiene, and packaging gates are implemented and verified (**70/70** E2E checks, **76/76** Pure-Rust release tests with `0` warnings under `rustc 1.63.0`, and **11/11** Chaos Red-Team Gates with `0` advisories):

- **Pure-Rust OpenAI `--serve` Local Server (`rust/src/server.rs`, `main.rs`, `frontier_2026.rs`, `simd_v2.rs`):** Zero-dependency `std::net::TcpListener` HTTP/SSE server (`/v1/chat/completions`, `/v1/models`, `/health`, streaming SSE, strict `tool_calls` JSON, `<think>` separation, instant `/no_think`) with Q-009 security defaults baked in (`127.0.0.1` loopback-only bind, strict `Host`/`Origin` DNS-rebinding/CSRF rejection with `403`, zero wildcard CORS, `--unsafe-exec` disabled by default, automatic prior assistant `<think>` stripping, zero shared mutable request state). Includes `~70%` `ThinkingBudgetGuard`, `NgramLoopBreaker`, syntax-scoped `AntislopBacktracker` auto-bypass (zero corruption of code fences, JSON/`tool_calls`, `SEARCH/REPLACE` diffs, and verbatim quotes), `Kv4RlBlock` sink-preserving sliding eviction, runtime CPU dispatch (`is_x86_feature_detected!("avx2")` -> ARM64 NEON / portable scalar fallback, zero `SIGILL`), `default_worker_threads() = max(1, physical_cores - 1)`, and `<300 ms` cold-start (`38.58 ms` measured on smoke binary).
- **Optional Tiered `.tfat-v2` Fact Atlas, User-Context Precedence & Chaos-Input Stability (`rust/src/tfat_atlas.rs`, `python/apex/fact_atlas_omniscience.py`, `python/apex/chaos_input_stability.py`):** Three clean startup modes (`CoreOnly` `~1.36 GB` graceful no-Atlas boot, `Lite18MB`, `FullMultiMillion` `5.5M–10M`), closed-book-only AA-Omniscience abstention (`0%` false refusals on coding, creative writing, and conceptual prompts), hard User-Context-Over-Atlas Precedence (pasted user code/APIs/premises unconditionally override even exact `Hamming=0` static Atlas hits), and a 5-class Chaos-Input Stress Suite (50 KB minified JS, giant Base64 blob, Unicode/Zalgo/emoji flood, zero-width injection, 32K repetitive logs) proving `0` NaN/Inf logits and automatic `K <= 2` fast-path bypass while preserving `K = 8` on hard math/logic prompts.
- **8K–32K Long-Context Preservation, Agent/IFEval Hygiene & Bilingual Cold-Tail Gates (`python/apex/long_context_8k_32k.py`, `python/apex/agent_ifeval_hygiene.py`, `python/apex/antislop_suite_200.py`, Acc 1 P100 / Ckpt E / Ckpt F):** Multi-file codebase & NIAH preservation pass + pre-Checkpoint-F eval gate (blocks 2K-rotted checkpoints at `0.1333` while passing YaRN/`Kv4RlBlock` stability at 8K/16K/32K), compact 5-slice Agent/IFEval Hygiene + Safe-Shell (`13/13` destructive blocked, `10/10` dev commands passed) + Anti-Slopsquatting (`6/6` fabricated/typosquatted packages caught), noisy/typo/voice-dictation multi-turn suite, and 20-prompt multilingual zero-Chinese-token-leakage gate (`18/18` FT-LMH Cold INT4 tail leaks caught, `2/2` explicit CJK allowed).
- **Locked Packaging, Malformed Binary Fuzzing & Portable Release CI (`packaging/`, `rust/tests/binary_fuzz_tests.rs`, `.github/workflows/release.yml`):** Canonical `chat_template.jinja`, `generation_config.json`, and Ollama `Modelfile` with 100% locked sampling parity (`temperature=0.6`, `top_p=0.95`, `top_k=40`, `repetition_penalty=1.05`, `max_new_tokens=4096`, `num_ctx=32768`, `think_budget_ratio=0.70`), `21` Rust malformed `.pfrt v2.5` & `.tfat-v2` header fuzz tests (`420` deterministic bit-flip/truncation mutations, `0` panics / `0` OOB reads), and portable cross-OS release CI (`ubuntu-latest`, `macos-14`, `macos-13`, `windows-latest`, zero `-C target-cpu=native`, `SHA256SUMS.txt`).

### 3-Format Compatibility & Measured Parity Summary (`TinyApexSmokeConfig` Fixture)

| Format | Runtime | Executed Depth (`Smoke`) | Analytical 3B Footprint | Logit Cosine vs HF Ref | Mean KL vs HF Ref | Top-1 Greedy Agree |
| --- | --- | --- | --- | --- | --- | --- |
| **HF `trust_remote_code` (BF16 Ref)** | PyTorch / JAX | Adaptive `K=3` | `8.42 GB` | `1.000000` | `0.000000` | `100.0%` |
| **Native `.pfrt v2.5` (`BITCOS` + `DTR-1%`)** | `pfrt_apex_engine` (Rust) | Adaptive `K=3` | `1.18 GB` | `0.978654` | `0.021109` | `68.8%` |
| **GGUF `Q4_K_M` Fallback (Static Depth)** | Ollama / `llama.cpp` | Static `K=1` | `2.61 GB` | `0.505981` | `0.475111` | `6.2%` |

*Control (`GGUF Q4_K_M K=1` vs `HF BF16 K=1` single-pass): cosine `0.925478`, KL `0.072733`, top-1 `21.9%`. These parity measurements are taken directly on the deterministic `TinyApexSmokeConfig` fixture (`seed=42`, `B=2, T=16`) and are NOT downstream 3B LLM benchmark scores (downstream evaluations remain `PENDING / NOT YET EVALUATED` until post-training checkpoints complete).*

## Author, License & Verified Citations

- **Author / Principal Investigator:** Shlok Bendkule (`l4rp7`, ORCID `0009-0004-8376-4387`)
- **License:** Apache-2.0 (base backbone [`Nanbeige/Nanbeige4.3-3B`](https://huggingface.co/Nanbeige/Nanbeige4.3-3B) is Apache-2.0; Kaggle Benchmarks AI Quota is used strictly for independent evaluation and never distilled into weights)
- **Ternary Compression & Quantization:** `BITCOS` 1.485-bit bitmap + compacted sign stream (`arXiv:2609.16338`), Strict FP32 Absmean Ternarization (`arXiv:2610.07853`), `TWLA KOTMS` + `E2M-ATQ` (`arXiv:2606.13054`), `TerMA` dequant-free ternary adapters (`arXiv:2608.24469`), `ResidualQuant` rotated 2-bit loop KV cache (`arXiv:2610.10381`)
- **Optimization & 2025–2026 Frontier Post-Training:** `BF16+SR` Stochastic Rounding (`arXiv:2611.13545`), `TaH2` Joint Lookahead Depth Supervision (`arXiv:2609.35748`), `ALP` Adaptive Length Penalty RL (`arXiv:2506.05256`), `KV4-RL` Rollout Cache (`arXiv:2610.14448`), `FTPO` Final Token Preference Optimization & Antislop Sampler (`arXiv:2510.15061`), `DenseSteer` Contrastive Residual Steering (`arXiv:2605.29247`), `OPD` (`arXiv:2609.26708`), `TTRL` (`arXiv:2504.16084`)
- **Fact Atlas, Surgical Repair & Beyond-Post-Training:** `RaBitQ` (`arXiv:2610.02652`), `UUE-L` `AntipodalRetract` (`arXiv:2611.17864`), `MIT WSP` (`arXiv:2611.09382`), `ALTER` (`arXiv:2612.16706`), `SkillVec` (`arXiv:2612.02295`), `TF-IDF` Plain-SGD (`arXiv:2510.15103`), `MIT SEAL` & per-shard microfitting (`arXiv:2506.10943`, `arXiv:2611.20258`), `Sigma-Delta Sampler` (`arXiv:2610.22621`), `RLT` (`arXiv:2611.16265`)
