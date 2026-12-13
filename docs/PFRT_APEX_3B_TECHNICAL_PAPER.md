# PFR-T-Apex-3B: Scaling a 1.36 GB Looped Ternary Transformer Toward Frontier Intelligence via Equilibrium Attractors, Scale-Aware External Fact Atlases, and Zero-Capital Single-Lineage Post-Training

**Author:** Shlok Bendkule (`l4rp7`)  
**ORCID:** `0009-0004-8376-4387`  
**Repository:** `https://github.com/l4rp7/pfrt_apex_3b`  
**Base Backbone (Apache-2.0):** `Nanbeige/Nanbeige4.3-3B` (`22` layers, `num_loops = 2`, `hidden = 3072`, `intermediate = 10752`, `48Q/8KV` GQA, `4.188B` params)  
**License:** Apache-2.0  
**Status (As of 2026-12-13):** Living Technical Report — Stage 0, Stage 1 Account 1 S1+S2, Account 2 Prep P100 v3, and Account 1 CPU 5.5M Fact Atlas COMPLETE; Account 2 TPU v5e-8 Checkpoint B QUEUED; Checkpoints B–F, Stage 7, and all downstream LLM accuracy benchmarks PENDING / NOT YET EVALUATED.

---

## Abstract

Dense small language models (`3B–4B` parameters) remain bounded by three coupled bottlenecks: (i) BF16 weights (`~8.4 GB`) exceed edge-CPU cache bandwidth, (ii) fixed recurrence depths (`K = 2`) either waste FLOPs on easy syntactic tokens or diverge when extrapolated to harder multi-step reasoning, and (iii) scarce parametric bits cannot simultaneously encode deep multi-turn reasoning and long-tail factual recall without severe hallucination penalties (e.g., `Nanbeige4.3-3B` scores `15` on Artificial Analysis Intelligence Index v5.0.2 with `-3` on `AA-Omniscience v1.1`).

We present **PFR-T-Apex-3B (v2.5)**, a `1.364 GB` audited (`1.485`-bit `BITCOS` + `DTR-1%` salient dual-trit residual + `L0/L21` INT4 boundary guard) looped ternary architecture executed by a zero-dependency Pure-Rust AVX2 engine (`std` + `rayon` only) and trained through a strictly **zero-capital, single-lineage pipeline** (Kaggle `2x T4` / `P100` / `TPU v5e-8` / CPU + Modal `1x H100` free Starter credit + local CPU/Rust AVX2; **zero dependency on Google TRC grants or slow weekly RSI loops**). As of **2026-12-13**, we report verified primary receipts:

1. **Live Dual-T4 Grafting Proof (Account 1 S1+S2 COMPLETE):** Across `22.44h` on `2x Tesla T4` (`1,381` steps, `11.31M` tokens), the full-ternary student (`lambda_q = 1.0`) improves from Session 1 (`16.014` PPL, `1.1593x` teacher) to **`14.380` held-out Val PPL vs `13.813` BF16 teacher (`1.0411x` ratio)**, achieves **`18.311` FineMath PPL (beating the BF16 teacher's `22.686`)**, reaches **`5.665` GSM8K PPL**, and exports an audited **`1.364 GB`** `.pfrt v2.5` binary (SHA-256 `1820ee96...`) alongside `master_resume_fp16.safetensors` (SHA-256 `ad015041...`). Account 1 Session 3 dual-T4 cooldown was cancelled with **`0s` GPU burned**, preserving **`~7.56h`** for P100 usage.
2. **Completed Zero-Conflict Multimodal & 5.5M-Fact Atlas Assets:**
   - **Account 2 Prep P100 v3 (COMPLETE, `1.083h`):** Pre-extracted **`16,006` frozen SigLIP-Base document/chart pages (`6.611 GiB`)** plus **`24,464` verified anti-slop trajectories (`12.84 MB`)**.
   - **Account 1 CPU 5.5M Fact Atlas (COMPILED & PACKAGED):** Published on Account 2 (`shlok71/pfrt-apex-3b-enwiki-5m-atlas`) with **`5,500,000` unique English Wikipedia facts** across **`23` shards** (`365.41 MB` raw `.tfat-v2`, calibrated Hamming distances: exact=`0`, STEM=`33`, OOD=`59`, calibrated abstention gate=`48`).
3. **Anti-Bloat 4-Pillar Architecture & Queued Continuation:**
   - **Pillar 1 (Input-Anchored Equilibrium Attractor + Joint `TaH2`):** Replaces overlapping loop heuristics during core training with a damped fixed-point loop (`K = 2 -> 32`), compressing adversarial `K = 32` norm blowup from **`272.47` -> `9.49`** (`rel_delta = 0.01735`) with bit-exact `K = 2` compatibility (`0.0` diff) and `O(1)`-VRAM 2-step Neumann implicit gradients (`0.9902` cosine similarity vs full `K = 8` BPTT, `75%` VRAM reduction). Account 2 `TPU v5e-8` **Checkpoint B** is queued (`shlok71/pfr-t-apex-3b-acc2-tpu-v5e-8-ckpt-b`, `TpuV5E8`, `2200538`).
   - **Pillar 2 (Scale-Aware `.tfat-v2` Fact Atlas + 2-Signal `AA-Omniscience` Gate):** Decouples factual memory from the `1.364 GB` reasoning core with Binomial extreme-value Hamming calibration verified bit-exact across Python and Rust (`p_correct = 0.987924`), achieving `8/8` (`100%`) paraphrase top-1 retrieval against `50,000` random 256-bit distractors and flipping a `Nanbeige`-matched `AA-Omniscience` simulation from `-0.0825` to `+0.2800` (`+0.3625` net swing).
   - **Pillar 3 (Ultra-Light Frozen Vision-Document Graft):** Attaches frozen INT4 `SigLIP-Base` (`48.38 MB`) + FP16 `2x2` pixel-shuffle SwiGLU projector (`28.31 MB`, **`76.69 MB`** total overhead; `144` tok/page; `22.27 MB` `ResidualQuant` INT2 KV per 10 PDF pages) with `0.00` text-only interference.
   - **Pillar 4 (Goldilocks `1/4`–`3/4` Multi-Turn Sandbox RLVR + Pre-Publish FTPO/WSP/DenseSteer + Stage 7 WSP Marathon):** Routes TPU v5e-8 and Modal H100 RLVR compute strictly to peak-variance frontier problems (`12.12x` focus ratio) with adaptive length penalties (`ALP` + `KV4-RL`), `BF16+SR` stochastic rounding, surgical `FTPO` + `DenseSteer` (`12,296`-byte `DSTR`) polish, and a non-stop pre-publish Quadruple-Gate WSP marathon.

---

## 1. Single-Lineage Zero-Capital Architecture & Live Execution Ledger (2026-12-13)

PFR-T-Apex-3B executes strictly on guaranteed zero-capital compute with **zero dependency on Google TRC grants or weekly RSI cadences**. Every stage below carries its exact live status as of **2026-12-13**:

| Stage / Checkpoint | Compute Tier | Core Objective & Active Lean Mechanisms | Live Status & Ground-Truth Receipt |
|---|---|---|---|
| **Stage 0** | Kaggle `2x T4` (`63.8s`) | Dual-Pass Hessian `DTR-1%` (`48.39%` MSE cut), `FT-LMH` (`16K` INT6 / `150K` INT4), initial `.tfat-v2` prep | **DONE** — calibrated `dtr_cols` + `hot_ids` |
| **Stage 1 (Acc 1 S1+S2)** | Kaggle `2x T4` (`22.44h`) | Cosine ternary annealing (`lambda_q: 0 -> 1`), 6-layer active FP32 window + `Int8FactoredOptimizer`, `L0/L21` INT4 guard | **COMPLETE** — step `1,381`, `11.31M` tok, Val PPL **`14.380`** (`1.0411x` vs `13.813`), FineMath **`18.311`** (beats `22.686`), GSM8K **`5.665`**, `.pfrt` `1.364 GB` (`1820ee96...`), resume (`ad015041...`) |
| **Stage 1 (Acc 1 S3 Cooldown)** | Kaggle `2x T4` | Optional cooldown | **CANCELLED (`0s` GPU burned)** — **`~7.56h`** preserved for P100 |
| **Acc 2 Prep P100 v3** | Kaggle `P100` (`1.083h`) | Zero-conflict frozen SigLIP-Base bank + GPU-judged anti-slop Stage 2 v2 traces | **COMPLETE** — `16,006` SigLIP pages (`6.611 GiB`) + `24,464` verified anti-slop traces (`12.84 MB`) |
| **Acc 1 CPU 5.5M Fact Atlas** | Kaggle CPU (`0s` GPU/TPU) | Streaming multi-shard English Wikipedia `.tfat-v2` compiler (`atlas_bulk_builder.py`) | **COMPILED & PACKAGED** — `shlok71/pfrt-apex-3b-enwiki-5m-atlas` (`5,500,000` facts, `23` shards, `365.41 MB` raw `.tfat-v2`, exact=`0`, STEM=`33`, OOD=`59`, calibrated gate=`48`) |
| **Checkpoint B (Stage 2 Remodel)** | Kaggle Acc 2 `TPU v5e-8` (`8.4h`) | Full-22L XLA SPMD FSDP, Equilibrium Attractor `K=4`, Joint `TaH2` lookahead, `BF16+SR`, curated anti-slop SFT/OPD | **QUEUED** — `shlok71/pfr-t-apex-3b-acc2-tpu-v5e-8-ckpt-b` (`TpuV5E8`, `2200538`); **NOT YET EVALUATED** |
| **Checkpoint C (Vision + L-PRM)** | Kaggle Acc 2 `2x T4` (`12h`) | Strictly frozen ternary backbone (`0.0` text diff), `76.69 MB` Vision-Doc projector on `16,006` SigLIP bank + `L-PRM` + Omniscience head | **PENDING / NOT YET EVALUATED** |
| **Checkpoint D (Stage 3 RLVR)** | Kaggle Acc 2 `TPU v5e-8` (`10h`) | 8-chip DAPO Clip-Higher, Goldilocks variance-band RLVR, `ALP` adaptive length penalty, `KV4-RL`, `BF16+SR`, `AA-Omniscience` `+1/0/-1` | **PENDING / NOT YET EVALUATED** |
| **Checkpoint E (Agentic RLVR)** | Modal `1x H100 80 GB` (`3.75h` cap) | Container-verified Python/Rust coding + Terminal-Bench file-repair RLVR inside single `$30/mo` Starter credit (`$25` kill-switch) | **PENDING / NOT YET EVALUATED** |
| **Checkpoint F (Polish + 3-Tier Eval)** | Zero-capital GPU/CPU + Kaggle AI Quota | `FTPO` anti-slop polish, `WSP` 2-sigma gate, `DenseSteer` `12,296 B` `DSTR` export + Independent 3-Tier Evaluation (`stage6_eval_scorecard.py` v3) | **PENDING / NOT YET EVALUATED** |
| **Stage 7 (Pre-Publish WSP Marathon)** | Local CPU Pure-Rust AVX2 (`24–48h`) | Quadruple-Gate anti-benchmax & real-world anti-slop surgical marathon (`PCR >= 0.98`, `distinct_3 >= 0.72`, `pushback >= 0.90`) | **PENDING / NOT YET EVALUATED** |

---

## 2. Quantitative Stress-Test Findings & Verified Empirical Receipts

To avoid method bloat, every component is audited under adversarial VM stress tests (`python/apex/attractor_vision_core.py`, `python/apex/frontier_2026_upgrades.py`, `rust/src/frontier_2026.rs`):
- **Lean Core Discipline:** Overlapping experimental loop/edit micro-mechanisms remain inactive during core gradient stages so updates flow cleanly through the Equilibrium Attractor + Joint `TaH2` core.
- **Scale-Aware Extreme-Value Calibration:** Stress-testing 256-bit RaBitQ Hamming retrieval at scale established Binomial tail shrinkage; both Python and Pure-Rust (`rust/src/tfat_atlas.rs`) enforce exact scale-calibrated abstention thresholds, empirically verified on the compiled **5.5M English Wikipedia Atlas** (exact=`0`, STEM=`33`, OOD=`59`, calibrated gate=`48`).

### Verified Primary Receipts (Zero Fabricated Benchmark Scores)

| Experiment / System Check | Measured Metric | Verification Source |
|---|---|---|
| **Stage 1 Acc 1 `2x T4` S1+S2 (`22.44h`)** | Step `1,381`, `11.31M` tok; Val PPL **`14.380`** vs BF16 teacher **`13.813`** (`1.0411x`; S1 was `16.014`); FineMath **`18.311`** beats teacher **`22.686`**; GSM8K **`5.665`**; `.pfrt` **`1.364 GB`** (`1820ee96...`), resume (`ad015041...`) | Account 1 S1+S2 receipt (COMPLETE) |
| **Stage 1 Acc 1 S3 Cooldown** | **`0s` GPU burned**, **`~7.56h`** preserved for P100 | Account 1 cancellation receipt |
| **Acc 2 Prep `P100` v3 (`1.083h`)** | **`16,006`** frozen SigLIP-Base pages (`6.611 GiB`) + **`24,464`** verified anti-slop traces (`12.84 MB`) | Account 2 Prep P100 v3 receipt |
| **Acc 1 CPU 5.5M Fact Atlas (`0s` GPU/TPU)** | **`5,500,000`** unique facts, **`23`** shards, **`365.41 MB`** raw `.tfat-v2`; Hamming exact=`0`, STEM=`33`, OOD=`59`, calibrated gate=`48` | `shlok71/pfrt-apex-3b-enwiki-5m-atlas` |
| **Acc 2 `TPU v5e-8` Checkpoint B (`v3` Live Hardened)** | `kernelId: 151795929`, `status: queued`, `hasFailureMessage: false`, `8.331 GiB/chip` peak (`6.159 GiB` headroom), FP32 master + XLA BF16+SR + Q-tiled attn + chunked CE | `shlok71/pfr-t-apex-3b-acc2-tpu-v5e-8-ckpt-b` |
| **Pillar 1 Attractor & Neumann Grad (`K = 32` / `K = 8`)** | Unanchored norm **`272.47`** -> Attractor **`9.49`** (`rel_delta = 0.01735`), `K = 2` diff **`0.0`**; 2-step Neumann cosine **`0.99019`**, VRAM cut **`75.0%`** | `attractor_vision_core.py --self-test` |
| **Pillar 2 `.tfat-v2` Simulation (`50K` Distractors)** | Paraphrase recall **`8/8` (`100%`)**, `AA-Omniscience` sim **`-0.0825 -> +0.2800`** (`+0.3625`), Rust parity **`0.987924`** | `fact_atlas_omniscience.py` + `cargo test` |
| **Pillar 3 Vision-Doc Graft (`SigLIP-Base` INT4 + SwiGLU)** | Disk **`76.69 MB`**, **`144`** tok/page, **`22.27 MB`** INT2 KV per 10 PDF pages, text-only diff **`0.0`** | `attractor_vision_core.py --self-test` |
| **2026 Zero-Bloat Upgrades (`BF16+SR`, `ALP`, `KV4-RL`, `FTPO`, `DenseSteer`)** | `BF16+SR` fixes RTN sticking; `KV4-RL` `>3.55x` KV compression (`cos > 0.993`); `FTPO` **`95.23%`** slop drop (`<1e-6` KL); `DenseSteer` **`12,296 B`** Rust `DSTR` bit-exact | `frontier_2026_upgrades.py` + `rust/src/frontier_2026.rs` |
| **Pure-Rust AVX2 Runtime (`std` + `rayon`, 0 warnings)** | `LoopFold-B8 I2S` **`384.19–422.25 GOPS`** (peak `449.33`), `LoopFold-B8 BITCOS` **`259.85–269.65 GOPS`** (`3.82–4.48x`), `Kv4RlBlock` attn dot **`34.49x`** (`cos=0.99755`, `3.846x` RAM cut), `CoW` KV 8× fork **`2.91 ms`** (`~5,170x`), `.tfat-v2` Hamming **`4.83 us/q`** (`34,910.5 QPS`), **`43/43`** Rust tests (`0` warnings) | `cargo test --release --offline` + `tests/e2e_verify_apex.py` |
| **Wave 2 Hardening, Anti-Slop 200 & 8-Gate Chaos Audit** | Ckpt B TPU `v5e-8` live `v3` **`8.331 GiB/chip`** (`6.159 GiB` headroom); Hybrid v2.6 + `FLX2` **`+13.75 pts`** (`0.00%` hallu); `200`-prompt Anti-Slop (`oracle=1.0`, 5 gaming bots `0.0`, `FTPO` `97.33%` slop cut / `0.0` bg drift); **`8/8`** Chaos Gates (`0` advisories); **`63/63`** E2E checks PASS | `antislop_suite_200.py`, `chaos_redteam_suite.py`, `e2e_verify_apex.py` |
| **Q-006 GPU/Mac `.pfrt v2.5` Kernels (CUDA/Triton & Metal/MLX)** | `0.0` bit-exact unpack parity (`I2_S`/`BITCOS` on `.pfrt v2.5`), `Kv4RlBlock` attn cos **`0.999914`** (CUDA) / **`0.999939`** (Metal) at `3.65x–3.76x` cut, `CoW` Best-of-16 **`0 B`** dup (`4.47e-8` / `1.34e-7` diff); physical GPU/Mac timings remain modeled rooflines pending hardware | `kernels/cuda_triton/`, `kernels/metal_mlx/` |
| **Q-007 Vibe-Coder, Browser Visual RLVR & 50-Prompt Gauntlet** | 5-slice curator `15/15` golden / `9/9` slop rejected (Phase 4 Acc 1 P100 `9.992 GiB`, `3.02h`); Browser Visual RLVR `7/7` gates (`browser_reward_gap=0.8901` in Ckpt E 45/30/25 mixer); `VisualRenderRepairLoop` (`76.46 MB` SigLIP anomaly gate + monotonic rollback); 50-Prompt Gauntlet (`50` decon hashes, `oracle=1.0`, 4 bots `0.0`, offline-only Kaggle aesthetic judge) | `vibecoder_trace_curator.py`, `browser_visual_rlvr.py`, `vibecoder_gauntlet_50.py`, `stage6_eval_scorecard.py` |
| **Q-008 Core Runtime, Context, Hygiene, Parity & Release CI** | Pure-Rust `--serve` (`38.58 ms` cold-start, `127.0.0.1` + `Host`/`Origin` `403`, scoped `AntislopBacktracker`, `70%` `ThinkingBudgetGuard`, `Kv4RlBlock` sliding eviction, runtime AVX2/NEON/scalar dispatch); Optional 3-tier Atlas (`0%` false refusals, User-Context overrides `Hamming=0`); 5-class Chaos-Input (`0` NaN/Inf, `K<=2` bypass); 8K–32K NIAH rot gate + Agent/IFEval Hygiene + 20-prompt zero-CJK cold-tail gate; 3-format parity (`.pfrt v2.5` cos `0.9787` vs GGUF `K=1` `0.5060`); **`76/76`** Rust tests (`21` fuzz, `0` warnings), **`11/11`** Chaos Gates (`0` advisories), **`70/70`** E2E checks PASS | `server.rs`, `tfat_atlas.rs`, `chaos_input_stability.py`, `long_context_8k_32k.py`, `agent_ifeval_hygiene.py`, `packaging/`, `binary_fuzz_tests.rs`, `.github/workflows/release.yml` |

---

## 3. Independent 3-Tier Evaluation, Contamination Audit & Reproducibility Guard

All downstream LLM accuracy tables remain strictly gated behind `python/apex/stage6_eval_scorecard.py` (**Schema v3**) and `notebooks/kaggle_acc2_ckpt_f_polish_and_3tier_eval.py`. **No downstream accuracy score is reported prior to real Checkpoint F / Stage 7 execution** (all Checkpoints B–F and Stage 7 metrics are currently `PENDING / NOT YET EVALUATED`).

### 3.1 Strict 3-State Publishability & Anti-Fabrication Contract
- **`SMOKE_TEST_ONLY` (`publishable = False`):** Any dry-run or missing-checkpoint execution stamps `SMOKE_TEST_ONLY` banners across JSON, Markdown, and HTML outputs.
- **`PARTIAL_REAL_CHECKPOINT` (`publishable = False`):** Any real checkpoint evaluated on a subset of suites strictly records unrun benchmarks as `status = "PENDING_NOT_EVALUATED"` with `score = None` (never `0.0`).
- **`REAL_CHECKPOINT_COMPLETE` (`publishable = True`):** Emitted only when `.pfrt v2.5` SHA-256 is verified and all Tier 1, Tier 2, Tier 3, and contamination gates pass.

### 3.2 Three-Tier Evaluation & Kaggle Benchmarks AI Quota Governance
1. **Tier 1 — Deterministic Verifiers:** `MATH-500` (iterative nested-brace LaTeX + SymPy), `AIME 2024` / `AIME 2025` / combined `AIME 24/25` (exact integer `[0, 999]`), `GPQA-D` (article-safe final-choice extractor + Wilson 95% CI), `HumanEval` / `HumanEval+` / `MBPP` / `MBPP+` (AST-guarded, allowlisted stdlib `_safe_import`, timeout-isolated worker), `LiveCodeBench` (stdin/stdout + `release_date_cutoff`), `Terminal-Bench subset` (strictly container-verified receipts), `DocVQA` (ANLS `tau = 0.5`), `ChartQA` (5% relaxed numeric), `MathVista`, and `AA-Omniscience` (`acc - hallu`).
2. **Tier 2 — Blind Pairwise Kaggle Benchmarks AI Quota Judge (`$10/day`, `$100–$200/mo`):**
   - **Zero-Distillation Apache-2.0 Boundary:** Kaggle Benchmarks AI Quota outputs are strictly isolated to read-only `eval_receipts/` (`assert_no_judge_distillation_leak()`) and are **NEVER** distilled into Apache-2.0 model weights.
   - **Debiasing Controls:** Head-to-head blind comparisons (`PFR-T-Apex-3B` vs `Nanbeige4.3-3B` and vs `Qwen4-35B-A3B`) run anonymized dual-order `(A,B)` + `(B,A)` swaps (inconsistent flips tie-out at `0.5` with `position_consistency_rate` logged), report pure-NumPy AlpacaEval-LC equal-length win rates (`lc_win_rate`), enforce `EXCLUDED_CONTENDER_FAMILIES = ("nanbeige", "qwen", "pfrt")` to eliminate self-preference bias, hard-clamp `extra_api_params={"max_tokens": 2048..8000}` (`temperature = 0.0`), and flag `finish_reason == "length"` truncations for retry.
3. **Tier 3 — Anti-Slop, Disk Footprint & N-Gram Contamination Audit:** Enforces `slop_rate <= 2%` across `>= 25` curated AI-ism patterns, `distinct_3 >= 0.72`, `ngram_repeat_rate <= 0.08`, `pushback_stability >= 0.90`, `.pfrt v2.5 <= 1.40 GB`, exact `12,296`-byte `DSTR`, and deterministic rolling-hash `13-gram` (`<= 1.0%`) + `8-gram` contamination checks against training corpora and the 5.5M Fact Atlas, publishing both full and decontaminated clean-slice scores.
