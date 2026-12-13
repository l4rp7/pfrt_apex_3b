//! `LoopMax` + Training-Free `DAS Mature-V` Zero-Byte Self-Speculative Decoder
//! and `verify_best_of_n` (`maj@n`) Test-Time Compute Scaling Harness.
//!
//! Architecture (`CONTRACT_APEX_V2.md` Sections 2.3 & 5):
//! 1. **Zero-Byte Self-Speculative Draft (`k_draft = 1`)**: Uses the model's own shallow pass
//!    attending over Pass-2's `Mature-V` prefix Values (`use_mature_v_prefix = true`) to draft
//!    7 candidate tokens with zero additional draft-model parameters.
//! 2. **O(1) KV Rollback**: Truncates the Zero-Growth `ResidualQuant` + `Mature-V` KV cache
//!    back to `base_pos` in constant time (`cache.truncate(base_pos)`).
//! 3. **8-Lane `LoopFold-B8` Verification (`k_verify = 4..16`)**: Verifies `[current_tok, d0..d6]`
//!    simultaneously via `PfrtApexModel::forward_batch8_loopfold`, guaranteeing literal bit-for-bit
//!    greedy parity (`loopmax_tokens == serial_deep_tokens`) plus a free bonus 8th token whenever
//!    all 7 draft tokens match.
//! 4. **Test-Time Compute Scaling (`verify_best_of_n`)**: Runs `n` seeded deep trajectories
//!    (candidate 0 = exact `LoopMax` greedy; candidates `1..n` = top-k temperature sampling) and
//!    selects the `maj@n` majority-consensus sequence with mean log-probability tie-breaking.

use std::collections::HashMap;
use std::sync::Arc;
use std::time::Instant;

use crate::model_apex::{argmax_f32, ApexKvCache, KvMemoryStats, LprmWeightPack, PfrtApexModel};
pub use crate::model_apex::SharedKvPrefixSlab;
use crate::pfrt_v2_io::PfrtV2File;
use crate::tfat_atlas::CrlemAuthorityBus;

/// Zero-copy Copy-on-Write (`CoW`) KV cache alias backed by `Arc<SharedKvPrefixSlab>` inside
/// `ApexKvCache` for prompt-prefix sharing across Best-of-N trajectories.
pub type CowKvCache = ApexKvCache;

/// Fixed speculative draft window matched to the 8-lane `LoopFold-B8` verifier
/// (`1 anchor token + 7 drafted tokens = 8 verified lanes`).
pub const LOOPMAX_GAMMA: usize = 7;

/// Default geometric-mean acceptance threshold for `Chain-Aware Speculative Relaxation`.
pub const CHAIN_AWARE_DEFAULT_THRESHOLD: f32 = 0.55;

/// Per-token hard floor for `Chain-Aware Speculative Relaxation` (`ratio < floor` stops prefix).
pub const CHAIN_AWARE_MIN_TOKEN_FLOOR: f32 = 0.10;

/// Number of draft-length arms (`K in {1, 2, 3, 4, 5, 6, 7}`) in `OnlineLcbDraftBandit`.
pub const BANDIT_NUM_ARMS: usize = 7;

/// Default bottleneck width for the `~492K` `L-PRM` Latent Process Reward Head
/// (`160 * (3072 + 4) + 160 + 160 + 1 = 492,481` params at `Apex3B` `hidden_size = 3072`).
pub const LPRM_DEFAULT_BOTTLE_DIM: usize = 160;

/// Running geometric-mean `Chain-Aware Speculative Relaxation` (`arXiv:2610.00888`):
/// accepts the longest prefix `m*` whose running geometric mean of clipped importance ratios
/// `min(1, target_probs[i] / max(draft_probs[i], 1e-12))` stays `>= threshold`, halting
/// immediately if any individual token ratio falls below `CHAIN_AWARE_MIN_TOKEN_FLOOR` (`0.10`).
pub fn chain_aware_accept_len(
    target_probs: &[f32],
    draft_probs: &[f32],
    threshold: f32,
) -> usize {
    let k = target_probs.len().min(draft_probs.len());
    if k == 0 {
        return 0;
    }
    let tau = threshold.clamp(1e-6, 1.0) as f64;
    let floor = CHAIN_AWARE_MIN_TOKEN_FLOOR as f64;
    let mut log_prod = 0.0f64;
    let mut accepted = 0usize;
    for m in 0..k {
        let p = target_probs[m].max(0.0) as f64;
        let q = (draft_probs[m] as f64).max(1e-12);
        let ratio = (p / q).min(1.0);
        if ratio < floor {
            break;
        }
        log_prod += ratio.max(1e-12).ln();
        let geom = (log_prod / ((m + 1) as f64)).exp();
        if geom >= tau {
            accepted = m + 1;
        }
    }
    accepted
}

/// 7-Arm Online Lower-Confidence-Bound (LCB) Draft-Length Bandit (`K in {1..=7}`,
/// `arXiv:2610.00888`) optimizing accepted tokens per wall-clock millisecond.
#[derive(Clone, Debug)]
pub struct OnlineLcbDraftBandit {
    pub k_min: usize,
    pub k_max: usize,
    pub explore_rounds: usize,
    pub lcb_beta: f64,
    counts: [usize; BANDIT_NUM_ARMS],
    means: [f64; BANDIT_NUM_ARMS],
    m2: [f64; BANDIT_NUM_ARMS],
    total_pulls: usize,
}

impl Default for OnlineLcbDraftBandit {
    fn default() -> Self {
        Self::new(2, 0.5)
    }
}

impl OnlineLcbDraftBandit {
    pub fn new(explore_rounds: usize, lcb_beta: f64) -> Self {
        Self {
            k_min: 1,
            k_max: BANDIT_NUM_ARMS,
            explore_rounds: explore_rounds.max(1),
            lcb_beta: lcb_beta.max(0.0),
            counts: [0; BANDIT_NUM_ARMS],
            means: [0.0; BANDIT_NUM_ARMS],
            m2: [0.0; BANDIT_NUM_ARMS],
            total_pulls: 0,
        }
    }

    /// Select the next draft length `K in {1..=7}` using round-robin warm-up followed by LCB.
    pub fn select_draft_k(&self) -> usize {
        for arm in 0..BANDIT_NUM_ARMS {
            if self.counts[arm] < self.explore_rounds {
                return self.k_min + arm;
            }
        }
        let mut best_arm = 0usize;
        let mut best_lcb = f64::NEG_INFINITY;
        for arm in 0..BANDIT_NUM_ARMS {
            let n = self.counts[arm] as f64;
            let var = if self.counts[arm] > 1 {
                (self.m2[arm] / ((self.counts[arm] - 1) as f64)).max(1e-4)
            } else {
                1.0
            };
            let lcb = self.means[arm] - self.lcb_beta * (var / n).sqrt();
            if lcb > best_lcb {
                best_lcb = lcb;
                best_arm = arm;
            }
        }
        self.k_min + best_arm
    }

    /// Record an observed speculation round (`accepted_tokens` generated in `elapsed_ms`).
    pub fn observe(&mut self, k: usize, accepted_tokens: usize, elapsed_ms: f64) {
        let rate = (accepted_tokens as f64) / elapsed_ms.max(1e-4);
        self.observe_reward(k, rate);
    }

    /// Record a direct throughput reward (`accepted_tokens / wall_clock_ms`) via Welford update.
    pub fn observe_reward(&mut self, k: usize, reward_tok_per_ms: f64) {
        if k < self.k_min || k > self.k_max {
            return;
        }
        let arm = k - self.k_min;
        self.counts[arm] += 1;
        self.total_pulls += 1;
        let n = self.counts[arm] as f64;
        let delta = reward_tok_per_ms - self.means[arm];
        self.means[arm] += delta / n;
        let delta2 = reward_tok_per_ms - self.means[arm];
        self.m2[arm] += delta * delta2;
    }

    /// Return `(pull_count, mean_tok_per_ms)` for each arm `K = 1..=7`.
    pub fn arm_stats(&self) -> [(usize, f64); BANDIT_NUM_ARMS] {
        let mut out = [(0usize, 0.0f64); BANDIT_NUM_ARMS];
        for i in 0..BANDIT_NUM_ARMS {
            out[i] = (self.counts[i], self.means[i]);
        }
        out
    }

    /// Return the currently highest-LCB arm `K in {1..=7}` (or empirical best if still warming up).
    pub fn best_arm_k(&self) -> usize {
        if self.counts.iter().all(|&c| c >= self.explore_rounds) {
            return self.select_draft_k();
        }
        let mut best_arm = 0usize;
        let mut best_mean = f64::NEG_INFINITY;
        for arm in 0..BANDIT_NUM_ARMS {
            if self.counts[arm] > 0 && self.means[arm] > best_mean {
                best_mean = self.means[arm];
                best_arm = arm;
            }
        }
        self.k_min + best_arm
    }

    #[inline]
    pub fn total_pulls(&self) -> usize {
        self.total_pulls
    }
}

/// Configuration for `LoopMax` + `DAS Mature-V` self-speculative decoding.
#[derive(Clone, Copy, Debug)]
pub struct LoopMaxConfig {
    /// Shallow draft loop budget (typically `1`).
    pub k_draft: usize,
    /// Deep verification loop budget (`4..=16`).
    pub k_verify: usize,
    /// Enable `TaH2` adaptive halting during deep verification & prefill.
    pub adaptive_halt: bool,
    /// Enable Training-Free `DAS Mature-V` prefix attention during shallow drafting.
    pub use_mature_v_prefix: bool,
    /// Enable v2.5 `Chain-Aware Speculative Relaxation` + 7-Arm `OnlineLcbDraftBandit`
    /// (`false` by default to guarantee strict bit-for-bit `exact_greedy_parity = true`).
    pub chain_aware: bool,
    /// Geometric-mean acceptance threshold when `chain_aware = true` (default `0.55`).
    pub chain_aware_threshold: f32,
}

impl Default for LoopMaxConfig {
    fn default() -> Self {
        Self {
            k_draft: 1,
            k_verify: 8,
            adaptive_halt: false,
            use_mature_v_prefix: true,
            chain_aware: false,
            chain_aware_threshold: CHAIN_AWARE_DEFAULT_THRESHOLD,
        }
    }
}

/// Runtime telemetry collected during a `LoopMax` decoding run.
#[derive(Clone, Debug)]
pub struct LoopMaxStats {
    pub tokens_generated: usize,
    pub draft_steps: usize,
    pub verify_steps: usize,
    pub total_drafted: usize,
    pub total_accepted: usize,
    pub bonus_tokens: usize,
    pub acceptance_rate: f64,
    pub mean_accepted_per_verify: f64,
    pub elapsed_ms: f64,
    pub tokens_per_sec: f64,
    pub kv_stats: KvMemoryStats,
    pub chain_aware: bool,
    pub bandit_selected_k_final: usize,
    pub bandit_mean_k: f64,
}

/// Output of `generate_loopmax`.
#[derive(Clone, Debug)]
pub struct LoopMaxRunResult {
    pub tokens: Vec<usize>,
    pub stats: LoopMaxStats,
}

/// Side-by-side serial deep vs `LoopMax` + `Mature-V` benchmark report.
#[derive(Clone, Debug)]
pub struct LoopMaxBenchmarkReport {
    pub k_draft: usize,
    pub k_verify: usize,
    pub adaptive_halt: bool,
    pub use_mature_v_prefix: bool,
    pub chain_aware: bool,
    pub bandit_selected_k_final: usize,
    pub bandit_mean_k: f64,
    pub prompt_len: usize,
    pub max_tokens: usize,
    pub serial_tokens: Vec<usize>,
    pub loopmax_tokens: Vec<usize>,
    pub exact_greedy_parity: bool,
    pub serial_ms: f64,
    pub loopmax_ms: f64,
    pub serial_tok_per_sec: f64,
    pub loopmax_tok_per_sec: f64,
    pub speedup: f64,
    pub draft_steps: usize,
    pub verify_steps: usize,
    pub total_drafted: usize,
    pub total_accepted: usize,
    pub bonus_tokens: usize,
    pub acceptance_rate: f64,
    pub mean_accepted_per_verify: f64,
    pub kv_stats: KvMemoryStats,
}

impl LoopMaxBenchmarkReport {
    /// Serialize telemetry to deterministic compact JSON (zero external crates).
    pub fn to_json_string(&self) -> String {
        format!(
            concat!(
                "{{",
                "\"k_draft\":{},",
                "\"k_verify\":{},",
                "\"adaptive_halt\":{},",
                "\"use_mature_v_prefix\":{},",
                "\"chain_aware\":{},",
                "\"bandit_selected_k_final\":{},",
                "\"bandit_mean_k\":{:.3},",
                "\"prompt_len\":{},",
                "\"max_tokens\":{},",
                "\"exact_greedy_parity\":{},",
                "\"serial_ms\":{:.3},",
                "\"loopmax_ms\":{:.3},",
                "\"serial_tok_per_sec\":{:.3},",
                "\"loopmax_tok_per_sec\":{:.3},",
                "\"speedup\":{:.4},",
                "\"draft_steps\":{},",
                "\"verify_steps\":{},",
                "\"total_drafted\":{},",
                "\"total_accepted\":{},",
                "\"bonus_tokens\":{},",
                "\"acceptance_rate\":{:.4},",
                "\"mean_accepted_per_verify\":{:.4},",
                "\"apex_kv_bytes\":{},",
                "\"naive_fp16_kv_bytes\":{},",
                "\"kv_savings_ratio\":{:.4},\"savings_vs_naive_fp16\":{:.4}",
                "}}"
            ),
            self.k_draft,
            self.k_verify,
            self.adaptive_halt,
            self.use_mature_v_prefix,
            self.chain_aware,
            self.bandit_selected_k_final,
            self.bandit_mean_k,
            self.prompt_len,
            self.max_tokens,
            self.exact_greedy_parity,
            self.serial_ms,
            self.loopmax_ms,
            self.serial_tok_per_sec,
            self.loopmax_tok_per_sec,
            self.speedup,
            self.draft_steps,
            self.verify_steps,
            self.total_drafted,
            self.total_accepted,
            self.bonus_tokens,
            self.acceptance_rate,
            self.mean_accepted_per_verify,
            self.kv_stats.total_apex_kv_bytes,
            self.kv_stats.naive_loop_fp16_bytes,
            self.kv_stats.savings_vs_naive_fp16,
            self.kv_stats.savings_vs_naive_fp16,
        )
    }
}

/// Authoritative serial deep autoregressive greedy decoder (reference baseline for exact parity).
pub fn generate_serial_deep(
    model: &PfrtApexModel,
    prompt: &[usize],
    max_tokens: usize,
    k_verify: usize,
    adaptive_halt: bool,
    atlas: Option<&CrlemAuthorityBus>,
) -> (Vec<usize>, KvMemoryStats) {
    assert!(!prompt.is_empty(), "prompt must contain at least 1 token");
    let k_deep = k_verify.max(1).min(model.config.max_loops);
    let cap = prompt.len() + max_tokens + 8;
    let mut cache = ApexKvCache::with_capacity(&model.config, cap);

    if max_tokens == 0 {
        for &tok in prompt {
            let _ = model.forward_token(tok, &mut cache, k_deep, adaptive_halt, atlas);
        }
        let kv_stats = cache.memory_stats(k_deep);
        return (Vec::new(), kv_stats);
    }

    // Prefill prefix tokens [0 .. prompt.len() - 1]
    for &tok in &prompt[..prompt.len() - 1] {
        let _ = model.forward_token(tok, &mut cache, k_deep, adaptive_halt, atlas);
    }

    let mut cur = prompt[prompt.len() - 1];
    let mut generated = Vec::with_capacity(max_tokens);
    for _ in 0..max_tokens {
        let logits = model.forward_token(cur, &mut cache, k_deep, adaptive_halt, atlas);
        let next = argmax_f32(&logits);
        generated.push(next);
        cur = next;
    }

    let kv_stats = cache.memory_stats(k_deep);
    (generated, kv_stats)
}

/// `LoopMax` + Training-Free `DAS Mature-V` self-speculative greedy decoder.
///
/// Guarantees bit-for-bit greedy parity with [`generate_serial_deep`]:
/// `loopmax_result.tokens == serial_deep_tokens`.
pub fn generate_loopmax(
    model: &PfrtApexModel,
    prompt: &[usize],
    max_tokens: usize,
    cfg: LoopMaxConfig,
    atlas: Option<&CrlemAuthorityBus>,
) -> LoopMaxRunResult {
    assert!(!prompt.is_empty(), "prompt must contain at least 1 token");
    let k_verify = cfg.k_verify.max(1).min(model.config.max_loops);
    let cap = prompt.len() + max_tokens + 16;
    let mut cache = ApexKvCache::with_capacity(&model.config, cap);

    let t0 = Instant::now();

    if max_tokens == 0 {
        for &tok in prompt {
            let _ = model.forward_token(tok, &mut cache, k_verify, cfg.adaptive_halt, atlas);
        }
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let kv_stats = cache.memory_stats(k_verify);
        return LoopMaxRunResult {
            tokens: Vec::new(),
            stats: LoopMaxStats {
                tokens_generated: 0,
                draft_steps: 0,
                verify_steps: 0,
                total_drafted: 0,
                total_accepted: 0,
                bonus_tokens: 0,
                acceptance_rate: 0.0,
                mean_accepted_per_verify: 0.0,
                elapsed_ms,
                tokens_per_sec: 0.0,
                kv_stats,
                chain_aware: cfg.chain_aware,
                bandit_selected_k_final: LOOPMAX_GAMMA,
                bandit_mean_k: LOOPMAX_GAMMA as f64,
            },
        };
    }

    // Deep prefill of prefix [0 .. prompt.len() - 1] so Pass-2 Mature-V anchors exist.
    for &tok in &prompt[..prompt.len() - 1] {
        let _ = model.forward_token(tok, &mut cache, k_verify, cfg.adaptive_halt, atlas);
    }

    generate_loopmax_from_cache(
        model,
        prompt[prompt.len() - 1],
        max_tokens,
        cfg,
        atlas,
        cache,
        t0,
    )
}

/// Run `LoopMax` starting from an already-prefilled (or zero-copy `CoW`-forked) `ApexKvCache`.
fn generate_loopmax_from_cache(
    model: &PfrtApexModel,
    first_cur: usize,
    max_tokens: usize,
    cfg: LoopMaxConfig,
    atlas: Option<&CrlemAuthorityBus>,
    mut cache: ApexKvCache,
    t0: Instant,
) -> LoopMaxRunResult {
    let k_draft = cfg.k_draft.max(1).min(model.config.max_loops);
    let k_verify = cfg.k_verify.max(1).min(model.config.max_loops);

    let mut cur = first_cur;
    let mut generated = Vec::with_capacity(max_tokens);
    let mut draft_steps = 0usize;
    let mut verify_steps = 0usize;
    let mut total_drafted = 0usize;
    let mut total_accepted = 0usize;
    let mut bonus_tokens = 0usize;
    let mut bandit = OnlineLcbDraftBandit::default();
    let mut bandit_k_sum = 0usize;
    let mut bandit_rounds = 0usize;

    while generated.len() < max_tokens {
        let remaining = max_tokens - generated.len();
        if remaining == 1 {
            // Single final token: direct deep forward avoids wasted draft work.
            let logits = model.forward_token(cur, &mut cache, k_verify, cfg.adaptive_halt, atlas);
            let next = argmax_f32(&logits);
            generated.push(next);
            verify_steps += 1;
            break;
        }

        let base_pos = cache.seq_len();

        if !cfg.chain_aware {
            // Strict exact greedy LoopMax + DAS Mature-V mode (default: exact_greedy_parity=true)
            let mut draft_toks = [0usize; LOOPMAX_GAMMA];
            let mut d_cur = cur;
            for d_slot in draft_toks.iter_mut() {
                let d_logits = model.forward_token_draft_mature_v(
                    d_cur,
                    &mut cache,
                    k_draft,
                    cfg.use_mature_v_prefix,
                    atlas,
                );
                let next_d = argmax_f32(&d_logits);
                *d_slot = next_d;
                d_cur = next_d;
                draft_steps += 1;
                total_drafted += 1;
            }

            // O(1) KV cache rollback back to base_pos.
            cache.truncate(base_pos);

            // Verify all 8 tokens [cur, d0..d6] simultaneously at deep k_verify via LoopFold-B8.
            let batch = [
                cur,
                draft_toks[0],
                draft_toks[1],
                draft_toks[2],
                draft_toks[3],
                draft_toks[4],
                draft_toks[5],
                draft_toks[6],
            ];
            let batch_logits =
                model.forward_batch8_loopfold(batch, &mut cache, k_verify, cfg.adaptive_halt, atlas);
            verify_steps += 1;

            // Exact greedy verification + O(1) rollback on first divergence.
            let mut matched_all = true;
            let mut next_cur = cur;
            for j in 0..LOOPMAX_GAMMA {
                let target_tok = argmax_f32(&batch_logits[j]);
                generated.push(target_tok);
                if target_tok == draft_toks[j] {
                    total_accepted += 1;
                    if generated.len() >= max_tokens {
                        cache.truncate(base_pos + j + 1);
                        matched_all = false;
                        next_cur = target_tok;
                        break;
                    }
                } else {
                    cache.truncate(base_pos + j + 1);
                    next_cur = target_tok;
                    matched_all = false;
                    break;
                }
            }

            if matched_all {
                if generated.len() < max_tokens {
                    let bonus_tok = argmax_f32(&batch_logits[LOOPMAX_GAMMA]);
                    generated.push(bonus_tok);
                    bonus_tokens += 1;
                    next_cur = bonus_tok;
                } else {
                    next_cur = draft_toks[LOOPMAX_GAMMA - 1];
                }
            }

            cur = next_cur;
        } else {
            // v2.5 Chain-Aware Speculative Relaxation + 7-Arm Online LCB Draft-Length Bandit
            let step_t0 = Instant::now();
            let k_try = bandit.select_draft_k().min(LOOPMAX_GAMMA).max(1);
            bandit_k_sum += k_try;
            bandit_rounds += 1;

            let mut draft_toks = [cur; LOOPMAX_GAMMA];
            let mut draft_probs = [1.0f32; LOOPMAX_GAMMA];
            let mut d_cur = cur;
            for j in 0..k_try {
                let d_logits = model.forward_token_draft_mature_v(
                    d_cur,
                    &mut cache,
                    k_draft,
                    cfg.use_mature_v_prefix,
                    atlas,
                );
                let next_d = argmax_f32(&d_logits);
                draft_toks[j] = next_d;
                draft_probs[j] = prob_of_token(&d_logits, next_d);
                d_cur = next_d;
                draft_steps += 1;
                total_drafted += 1;
            }
            for j in k_try..LOOPMAX_GAMMA {
                draft_toks[j] = d_cur;
            }

            cache.truncate(base_pos);

            // When n_active = k_try + 1 <= 2, run 2 serial deep passes instead of padding
            // 6 wasted lanes through 8-lane LoopFold-B8 (bit-exact 0.00e0 identical logits).
            let verify_logits: Vec<Vec<f32>> = if k_try <= 1 {
                let l0 = model.forward_token(cur, &mut cache, k_verify, cfg.adaptive_halt, atlas);
                let l1 = model.forward_token(
                    draft_toks[0],
                    &mut cache,
                    k_verify,
                    cfg.adaptive_halt,
                    atlas,
                );
                vec![l0, l1]
            } else {
                let batch = [
                    cur,
                    draft_toks[0],
                    draft_toks[1],
                    draft_toks[2],
                    draft_toks[3],
                    draft_toks[4],
                    draft_toks[5],
                    draft_toks[6],
                ];
                model
                    .forward_batch8_loopfold(batch, &mut cache, k_verify, cfg.adaptive_halt, atlas)
                    .to_vec()
            };
            verify_steps += 1;

            let mut target_probs = [0.0f32; LOOPMAX_GAMMA];
            for j in 0..k_try {
                target_probs[j] = prob_of_token(&verify_logits[j], draft_toks[j]);
            }

            let accept_n = chain_aware_accept_len(
                &target_probs[..k_try],
                &draft_probs[..k_try],
                cfg.chain_aware_threshold,
            );

            let mut emitted_this_step = 0usize;
            for j in 0..accept_n {
                if generated.len() >= max_tokens {
                    break;
                }
                generated.push(draft_toks[j]);
                total_accepted += 1;
                emitted_this_step += 1;
            }

            let next_cur = if generated.len() < max_tokens {
                let next_tok = argmax_f32(&verify_logits[accept_n]);
                generated.push(next_tok);
                emitted_this_step += 1;
                if accept_n == k_try {
                    bonus_tokens += 1;
                }
                cache.truncate(base_pos + accept_n + 1);
                next_tok
            } else {
                cache.truncate(base_pos + emitted_this_step);
                *generated.last().unwrap_or(&cur)
            };

            let step_ms = step_t0.elapsed().as_secs_f64() * 1000.0;
            bandit.observe(k_try, emitted_this_step, step_ms);
            cur = next_cur;
        }
    }

    let elapsed_s = t0.elapsed().as_secs_f64();
    let elapsed_ms = elapsed_s * 1000.0;
    let tokens_generated = generated.len();
    let tokens_per_sec = if elapsed_s > 0.0 {
        (tokens_generated as f64) / elapsed_s
    } else {
        0.0
    };
    let acceptance_rate = if total_drafted > 0 {
        (total_accepted as f64) / (total_drafted as f64)
    } else {
        0.0
    };
    let mean_accepted_per_verify = if verify_steps > 0 {
        (total_accepted as f64) / (verify_steps as f64)
    } else {
        0.0
    };
    let kv_stats = cache.memory_stats(k_verify);
    let (bandit_selected_k_final, bandit_mean_k) = if cfg.chain_aware && bandit_rounds > 0 {
        (
            bandit.best_arm_k(),
            (bandit_k_sum as f64) / (bandit_rounds as f64),
        )
    } else {
        (LOOPMAX_GAMMA, LOOPMAX_GAMMA as f64)
    };

    LoopMaxRunResult {
        tokens: generated,
        stats: LoopMaxStats {
            tokens_generated,
            draft_steps,
            verify_steps,
            total_drafted,
            total_accepted,
            bonus_tokens,
            acceptance_rate,
            mean_accepted_per_verify,
            elapsed_ms,
            tokens_per_sec,
            kv_stats,
            chain_aware: cfg.chain_aware,
            bandit_selected_k_final,
            bandit_mean_k,
        },
    }
}

/// Real wall-clock benchmark comparing serial deep decoding vs `LoopMax` + `DAS Mature-V`.
pub fn benchmark_loopmax(
    model: &PfrtApexModel,
    prompt: &[usize],
    max_tokens: usize,
    cfg: LoopMaxConfig,
    atlas: Option<&CrlemAuthorityBus>,
) -> LoopMaxBenchmarkReport {
    let k_draft = cfg.k_draft.max(1).min(model.config.max_loops);
    let k_verify = cfg.k_verify.max(1).min(model.config.max_loops);

    let t_serial = Instant::now();
    let (serial_tokens, _serial_kv) =
        generate_serial_deep(model, prompt, max_tokens, k_verify, cfg.adaptive_halt, atlas);
    let serial_s = t_serial.elapsed().as_secs_f64();
    let serial_ms = serial_s * 1000.0;
    let serial_tok_per_sec = if serial_s > 0.0 {
        (serial_tokens.len() as f64) / serial_s
    } else {
        0.0
    };

    let lm = generate_loopmax(model, prompt, max_tokens, cfg, atlas);
    let exact_greedy_parity = lm.tokens == serial_tokens;
    let speedup = if lm.stats.elapsed_ms > 0.0 {
        serial_ms / lm.stats.elapsed_ms
    } else {
        0.0
    };

    LoopMaxBenchmarkReport {
        k_draft,
        k_verify,
        adaptive_halt: cfg.adaptive_halt,
        use_mature_v_prefix: cfg.use_mature_v_prefix,
        chain_aware: cfg.chain_aware,
        bandit_selected_k_final: lm.stats.bandit_selected_k_final,
        bandit_mean_k: lm.stats.bandit_mean_k,
        prompt_len: prompt.len(),
        max_tokens,
        serial_tokens,
        loopmax_tokens: lm.tokens,
        exact_greedy_parity,
        serial_ms,
        loopmax_ms: lm.stats.elapsed_ms,
        serial_tok_per_sec,
        loopmax_tok_per_sec: lm.stats.tokens_per_sec,
        speedup,
        draft_steps: lm.stats.draft_steps,
        verify_steps: lm.stats.verify_steps,
        total_drafted: lm.stats.total_drafted,
        total_accepted: lm.stats.total_accepted,
        bonus_tokens: lm.stats.bonus_tokens,
        acceptance_rate: lm.stats.acceptance_rate,
        mean_accepted_per_verify: lm.stats.mean_accepted_per_verify,
        kv_stats: lm.stats.kv_stats,
    }
}

// ============================================================================
// Test-Time Compute Scaling: `verify_best_of_n` (`maj@n` consensus driver)
// ============================================================================

/// Configuration for `verify_best_of_n` (`maj@n`) test-time scaling.
#[derive(Clone, Copy, Debug)]
pub struct BestOfNConfig {
    /// Number of trajectories to generate and vote over (`>= 1`).
    pub n_samples: usize,
    /// Shallow draft loop budget for candidate 0 (`LoopMax`).
    pub k_draft: usize,
    /// Deep verification / reasoning loop budget (`K = 4..=16`).
    pub k_verify: usize,
    /// Enable `TaH2` adaptive halting.
    pub adaptive_halt: bool,
    /// Enable `DAS Mature-V` prefix attention in `LoopMax` candidate 0.
    pub use_mature_v_prefix: bool,
    /// Softmax temperature for non-greedy trajectories (`1..n_samples`).
    pub temperature: f32,
    /// Top-k truncation for non-greedy trajectories (`>= 1`).
    pub top_k: usize,
    /// Deterministic PRNG base seed for reproducible sampling.
    pub seed: u64,
}

impl Default for BestOfNConfig {
    fn default() -> Self {
        Self {
            n_samples: 5,
            k_draft: 1,
            k_verify: 8,
            adaptive_halt: false,
            use_mature_v_prefix: true,
            temperature: 0.7,
            top_k: 8,
            seed: 42,
        }
    }
}

/// Single candidate trajectory evaluated by `verify_best_of_n`.
#[derive(Clone, Debug)]
pub struct BestOfNCandidate {
    pub index: usize,
    pub tokens: Vec<usize>,
    pub sum_log_prob: f64,
    pub mean_log_prob: f64,
    pub is_greedy: bool,
}

/// Aggregated `maj@n` consensus result from `verify_best_of_n`.
#[derive(Clone, Debug)]
pub struct BestOfNResult {
    pub consensus_tokens: Vec<usize>,
    pub consensus_votes: usize,
    pub n_samples: usize,
    pub agreement_ratio: f64,
    pub winning_candidate_idx: usize,
    pub candidates: Vec<BestOfNCandidate>,
    pub elapsed_ms: f64,
}

#[inline]
fn splitmix64_next(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

#[inline]
fn log_prob_of_token(logits: &[f32], token: usize) -> f64 {
    let mut max_v = f32::NEG_INFINITY;
    for &v in logits {
        if v > max_v {
            max_v = v;
        }
    }
    let mut sum_exp = 0.0f64;
    for &v in logits {
        sum_exp += ((v - max_v) as f64).exp();
    }
    let log_z = (max_v as f64) + sum_exp.ln();
    (logits[token] as f64) - log_z
}

#[inline]
fn prob_of_token(logits: &[f32], token: usize) -> f32 {
    log_prob_of_token(logits, token).exp().clamp(0.0, 1.0) as f32
}

fn sample_top_k_with_log_prob(
    logits: &[f32],
    temperature: f32,
    top_k: usize,
    rng_state: &mut u64,
) -> (usize, f64) {
    let vocab = logits.len();
    let k = top_k.max(1).min(vocab);
    if k == 1 || temperature <= 1e-5 {
        let tok = argmax_f32(logits);
        return (tok, log_prob_of_token(logits, tok));
    }

    // Maintain a small sorted top-k buffer (O(V * k), zero full-vocab sort allocation).
    let mut top: Vec<(usize, f32)> = Vec::with_capacity(k + 1);
    for (idx, &val) in logits.iter().enumerate() {
        if top.len() < k {
            top.push((idx, val));
            if top.len() == k {
                top.sort_by(|a, b| b.1.total_cmp(&a.1));
            }
        } else if val > top[k - 1].1 {
            top[k - 1] = (idx, val);
            let mut pos = k - 1;
            while pos > 0 && top[pos].1 > top[pos - 1].1 {
                top.swap(pos, pos - 1);
                pos -= 1;
            }
        }
    }
    if top.len() < k {
        top.sort_by(|a, b| b.1.total_cmp(&a.1));
    }

    let inv_t = 1.0f64 / (temperature as f64);
    let max_l = top[0].1 as f64;
    let mut weights = Vec::with_capacity(top.len());
    let mut sum_w = 0.0f64;
    for &(_, l) in &top {
        let w = (((l as f64) - max_l) * inv_t).exp();
        weights.push(w);
        sum_w += w;
    }

    // Draw uniform u in [0, 1) from splitmix64.
    let u = ((splitmix64_next(rng_state) >> 11) as f64) * (1.0 / ((1u64 << 53) as f64));
    let mut target = u * sum_w;
    let mut chosen = top[0].0;
    for (i, &w) in weights.iter().enumerate() {
        if target <= w {
            chosen = top[i].0;
            break;
        }
        target -= w;
    }

    let lp = log_prob_of_token(logits, chosen);
    (chosen, lp)
}

/// Evaluate the exact deep log-probability of a known sequence starting from a zero-copy
/// `Arc<SharedKvPrefixSlab>` prompt prefix (eliminating redundant prompt prefill).
fn score_sequence_deep_from_prefix(
    model: &PfrtApexModel,
    prefix_slab: &Arc<SharedKvPrefixSlab>,
    last_prompt_tok: usize,
    tokens: &[usize],
    k_verify: usize,
    adaptive_halt: bool,
    atlas: Option<&CrlemAuthorityBus>,
) -> f64 {
    if tokens.is_empty() {
        return 0.0;
    }
    let mut cache = CowKvCache::fork_from_prefix(prefix_slab, tokens.len() + 8);
    let mut cur = last_prompt_tok;
    let mut sum_lp = 0.0f64;
    for &next_tok in tokens {
        let logits = model.forward_token(cur, &mut cache, k_verify, adaptive_halt, atlas);
        sum_lp += log_prob_of_token(&logits, next_tok);
        cur = next_tok;
    }
    sum_lp
}

/// Test-time compute scaling driver implementing `maj@n` consensus verification.
///
/// - Prefills `&prompt[..prompt.len() - 1]` **once** into an immutable `Arc<SharedKvPrefixSlab>`.
/// - Candidate `0` runs exact `LoopMax` + `DAS Mature-V` greedy decoding and deep scoring on
///   zero-copy `CoW` forks of that shared prefix slab.
/// - Candidates `1..n_samples` run seeded top-k sampling at `k_verify` on `O(1)` zero-copy
///   `CoW` forks (`CowKvCache::fork_from_prefix`), eliminating all redundant prompt prefills
///   and prompt KV copies.
/// - Winning trajectory is selected by highest majority vote count (`maj@n`), with ties broken
///   by highest average sequence log-probability and then lowest candidate index.
pub fn verify_best_of_n(
    model: &PfrtApexModel,
    prompt: &[usize],
    max_tokens: usize,
    cfg: BestOfNConfig,
    atlas: Option<&CrlemAuthorityBus>,
) -> BestOfNResult {
    assert!(!prompt.is_empty(), "prompt must contain at least 1 token");
    let n = cfg.n_samples.max(1);
    let k_verify = cfg.k_verify.max(1).min(model.config.max_loops);
    let t0 = Instant::now();

    let mut candidates = Vec::with_capacity(n);

    // Single deep prompt prefill frozen into an immutable zero-copy SharedKvPrefixSlab.
    let prefix_slab: Option<Arc<SharedKvPrefixSlab>> = if max_tokens > 0 {
        let mut base_cache = ApexKvCache::with_capacity(&model.config, prompt.len());
        for &tok in &prompt[..prompt.len() - 1] {
            let _ = model.forward_token(tok, &mut base_cache, k_verify, cfg.adaptive_halt, atlas);
        }
        Some(base_cache.freeze_prefix())
    } else {
        None
    };

    // Candidate 0: exact LoopMax greedy trajectory (reusing frozen CoW prefix slab!)
    let lm_cfg = LoopMaxConfig {
        k_draft: cfg.k_draft,
        k_verify,
        adaptive_halt: cfg.adaptive_halt,
        use_mature_v_prefix: cfg.use_mature_v_prefix,
        chain_aware: false,
        chain_aware_threshold: CHAIN_AWARE_DEFAULT_THRESHOLD,
    };
    let greedy_run = if let Some(ref slab) = prefix_slab {
        let fork = CowKvCache::fork_from_prefix(slab, max_tokens + LOOPMAX_GAMMA + 16);
        generate_loopmax_from_cache(
            model,
            prompt[prompt.len() - 1],
            max_tokens,
            lm_cfg,
            atlas,
            fork,
            Instant::now(),
        )
    } else {
        generate_loopmax(model, prompt, max_tokens, lm_cfg, atlas)
    };
    let greedy_sum_lp = if n > 1 {
        if let Some(ref slab) = prefix_slab {
            score_sequence_deep_from_prefix(
                model,
                slab,
                prompt[prompt.len() - 1],
                &greedy_run.tokens,
                k_verify,
                cfg.adaptive_halt,
                atlas,
            )
        } else {
            0.0
        }
    } else {
        0.0
    };
    let greedy_mean_lp = if greedy_run.tokens.is_empty() {
        0.0
    } else {
        greedy_sum_lp / (greedy_run.tokens.len() as f64)
    };
    candidates.push(BestOfNCandidate {
        index: 0,
        tokens: greedy_run.tokens,
        sum_log_prob: greedy_sum_lp,
        mean_log_prob: greedy_mean_lp,
        is_greedy: true,
    });

    // Zero-copy CoW forked prefix cache for sampled candidates 1..n
    if n > 1 && max_tokens > 0 {
        let slab = prefix_slab.as_ref().unwrap();
        for sample_idx in 1..n {
            let mut cache = CowKvCache::fork_from_prefix(slab, max_tokens + 8);
            let mut rng = cfg
                .seed
                .wrapping_add((sample_idx as u64).wrapping_mul(0xD6E8_FEB8_6659_FD93));
            let mut cur = prompt[prompt.len() - 1];
            let mut toks = Vec::with_capacity(max_tokens);
            let mut sum_lp = 0.0f64;

            for _ in 0..max_tokens {
                let logits = model.forward_token(cur, &mut cache, k_verify, cfg.adaptive_halt, atlas);
                let (next, lp) =
                    sample_top_k_with_log_prob(&logits, cfg.temperature, cfg.top_k, &mut rng);
                toks.push(next);
                sum_lp += lp;
                cur = next;
            }

            let mean_lp = sum_lp / (toks.len() as f64);
            candidates.push(BestOfNCandidate {
                index: sample_idx,
                tokens: toks,
                sum_log_prob: sum_lp,
                mean_log_prob: mean_lp,
                is_greedy: false,
            });
        }
    } else if n > 1 {
        for sample_idx in 1..n {
            candidates.push(BestOfNCandidate {
                index: sample_idx,
                tokens: Vec::new(),
                sum_log_prob: 0.0,
                mean_log_prob: 0.0,
                is_greedy: false,
            });
        }
    }

    // Majority voting (maj@n) with best mean log-prob tie-break
    // Map sequence -> (vote_count, best_mean_lp, first_candidate_idx)
    let mut tally: HashMap<Vec<usize>, (usize, f64, usize)> = HashMap::new();
    for cand in &candidates {
        let entry = tally
            .entry(cand.tokens.clone())
            .or_insert((0usize, f64::NEG_INFINITY, cand.index));
        entry.0 += 1;
        if cand.mean_log_prob > entry.1 {
            entry.1 = cand.mean_log_prob;
            entry.2 = cand.index;
        }
    }

    let mut best_votes = 0usize;
    let mut best_mean_lp = f64::NEG_INFINITY;
    let mut best_idx = 0usize;
    let mut best_tokens: Vec<usize> = candidates[0].tokens.clone();

    for (seq, (votes, mean_lp, rep_idx)) in tally {
        let better = votes > best_votes
            || (votes == best_votes && mean_lp > best_mean_lp + 1e-12)
            || (votes == best_votes
                && (mean_lp - best_mean_lp).abs() <= 1e-12
                && rep_idx < best_idx);
        if better {
            best_votes = votes;
            best_mean_lp = mean_lp;
            best_idx = rep_idx;
            best_tokens = seq;
        }
    }

    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let agreement_ratio = (best_votes as f64) / (n as f64);

    BestOfNResult {
        consensus_tokens: best_tokens,
        consensus_votes: best_votes,
        n_samples: n,
        agreement_ratio,
        winning_candidate_idx: best_idx,
        candidates,
        elapsed_ms,
    }
}


// ============================================================================
// v2.5 `L-PRM` (`~492K` Latent Process Reward Verifier) + PRM-Weighted Beam Reranker
// ============================================================================

#[inline]
fn lprm_silu(x: f32) -> f32 {
    let xc = x.clamp(-40.0, 40.0);
    x / (1.0f32 + (-xc).exp())
}

#[inline]
fn lprm_sigmoid(x: f32) -> f32 {
    let xc = x.clamp(-40.0, 40.0);
    1.0f32 / (1.0f32 + (-xc).exp())
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
#[inline]
unsafe fn hsum_ps_avx2_lprm(v: std::arch::x86_64::__m256) -> f32 {
    use std::arch::x86_64::*;
    let hi = _mm256_extractf128_ps(v, 1);
    let lo = _mm256_castps256_ps128(v);
    let s128 = _mm_add_ps(lo, hi);
    let shuf = _mm_movehl_ps(s128, s128);
    let s64 = _mm_add_ps(s128, shuf);
    let shuf2 = _mm_shuffle_ps(s64, s64, 0x55);
    let s32 = _mm_add_ss(s64, shuf2);
    _mm_cvtss_f32(s32)
}

/// 4-row-unrolled AVX2+FMA evaluation of `L-PRM` (`w1 @ [h_state, 4 scalars] + b1 -> SiLU -> w2 + b2`).
/// Zero heap allocations; scores `hidden_size = 3072, bottle_dim = 160` (`492,481` params) in `<0.05 ms`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn lprm_forward_avx2(
    w1: &[f32],
    b1: &[f32],
    w2: &[f32],
    b2: f32,
    h_state: &[f32],
    meta: [f32; 4],
) -> f32 {
    use std::arch::x86_64::*;
    let bottle = b1.len();
    let h = h_state.len();
    let stride = h + 4;
    let hp = h_state.as_ptr();
    let wp = w1.as_ptr();

    let mut out = b2;
    let mut r = 0usize;
    while r + 4 <= bottle {
        let r0 = wp.add(r * stride);
        let r1 = wp.add((r + 1) * stride);
        let r2 = wp.add((r + 2) * stride);
        let r3 = wp.add((r + 3) * stride);

        let mut a0 = _mm256_setzero_ps();
        let mut a1 = _mm256_setzero_ps();
        let mut a2 = _mm256_setzero_ps();
        let mut a3 = _mm256_setzero_ps();

        let mut i = 0usize;
        while i + 8 <= h {
            let xv = _mm256_loadu_ps(hp.add(i));
            a0 = _mm256_fmadd_ps(_mm256_loadu_ps(r0.add(i)), xv, a0);
            a1 = _mm256_fmadd_ps(_mm256_loadu_ps(r1.add(i)), xv, a1);
            a2 = _mm256_fmadd_ps(_mm256_loadu_ps(r2.add(i)), xv, a2);
            a3 = _mm256_fmadd_ps(_mm256_loadu_ps(r3.add(i)), xv, a3);
            i += 8;
        }
        let mut s0 = hsum_ps_avx2_lprm(a0);
        let mut s1 = hsum_ps_avx2_lprm(a1);
        let mut s2 = hsum_ps_avx2_lprm(a2);
        let mut s3 = hsum_ps_avx2_lprm(a3);
        while i < h {
            let xv = *hp.add(i);
            s0 += (*r0.add(i)) * xv;
            s1 += (*r1.add(i)) * xv;
            s2 += (*r2.add(i)) * xv;
            s3 += (*r3.add(i)) * xv;
            i += 1;
        }

        s0 += (*r0.add(h)) * meta[0]
            + (*r0.add(h + 1)) * meta[1]
            + (*r0.add(h + 2)) * meta[2]
            + (*r0.add(h + 3)) * meta[3]
            + b1[r];
        s1 += (*r1.add(h)) * meta[0]
            + (*r1.add(h + 1)) * meta[1]
            + (*r1.add(h + 2)) * meta[2]
            + (*r1.add(h + 3)) * meta[3]
            + b1[r + 1];
        s2 += (*r2.add(h)) * meta[0]
            + (*r2.add(h + 1)) * meta[1]
            + (*r2.add(h + 2)) * meta[2]
            + (*r2.add(h + 3)) * meta[3]
            + b1[r + 2];
        s3 += (*r3.add(h)) * meta[0]
            + (*r3.add(h + 1)) * meta[1]
            + (*r3.add(h + 2)) * meta[2]
            + (*r3.add(h + 3)) * meta[3]
            + b1[r + 3];

        out += w2[r] * lprm_silu(s0)
            + w2[r + 1] * lprm_silu(s1)
            + w2[r + 2] * lprm_silu(s2)
            + w2[r + 3] * lprm_silu(s3);
        r += 4;
    }

    while r < bottle {
        let rr = wp.add(r * stride);
        let mut acc = _mm256_setzero_ps();
        let mut i = 0usize;
        while i + 8 <= h {
            acc = _mm256_fmadd_ps(_mm256_loadu_ps(rr.add(i)), _mm256_loadu_ps(hp.add(i)), acc);
            i += 8;
        }
        let mut s = hsum_ps_avx2_lprm(acc);
        while i < h {
            s += (*rr.add(i)) * (*hp.add(i));
            i += 1;
        }
        s += (*rr.add(h)) * meta[0]
            + (*rr.add(h + 1)) * meta[1]
            + (*rr.add(h + 2)) * meta[2]
            + (*rr.add(h + 3)) * meta[3]
            + b1[r];
        out += w2[r] * lprm_silu(s);
        r += 1;
    }

    lprm_sigmoid(out)
}

fn lprm_forward_scalar(
    w1: &[f32],
    b1: &[f32],
    w2: &[f32],
    b2: f32,
    h_state: &[f32],
    meta: [f32; 4],
) -> f32 {
    let bottle = b1.len();
    let h = h_state.len();
    let stride = h + 4;
    let mut out = b2;
    for r in 0..bottle {
        let row = &w1[r * stride..(r + 1) * stride];
        let mut s = b1[r];
        for i in 0..h {
            s += row[i] * h_state[i];
        }
        s += row[h] * meta[0]
            + row[h + 1] * meta[1]
            + row[h + 2] * meta[2]
            + row[h + 3] * meta[3];
        out += w2[r] * lprm_silu(s);
    }
    lprm_sigmoid(out)
}

/// `L-PRM` (`492K` at `H=3072, bottle=160`) Latent Process Reward Head scoring `TaH2` step states
/// (`[h_state, atlas_conf, loop_frac, entropy, verifier_signal]`) in `<0.05 ms` via AVX2+FMA.
#[derive(Clone, Debug)]
pub struct LatentProcessRewardHead {
    pub hidden_size: usize,
    pub bottle_dim: usize,
    /// Row-major `[bottle_dim, hidden_size + 4]`
    pub w1: Vec<f32>,
    /// `[bottle_dim]`
    pub b1: Vec<f32>,
    /// `[bottle_dim]`
    pub w2: Vec<f32>,
    /// Scalar output bias
    pub b2: f32,
}

impl LatentProcessRewardHead {
    /// Deterministic initialization (when `.pfrt` v2 checkpoint does not bundle `lprm.*` weights).
    pub fn new_deterministic(hidden_size: usize, bottle_dim: usize, seed: u64) -> Self {
        assert!(hidden_size > 0 && bottle_dim > 0);
        let stride = hidden_size + 4;
        let mut state = seed ^ 0x4C50_524D_0001_2026;
        let mut w1 = Vec::with_capacity(bottle_dim * stride);
        let scale1 = (2.0f64 / (stride as f64)).sqrt() as f32 * 0.5;
        for _ in 0..(bottle_dim * stride) {
            let u = ((splitmix64_next(&mut state) >> 40) as f32) / ((1u32 << 24) as f32);
            w1.push((u * 2.0 - 1.0) * scale1);
        }
        let b1 = vec![0.0f32; bottle_dim];
        let mut w2 = Vec::with_capacity(bottle_dim);
        let scale2 = (2.0f64 / (bottle_dim as f64)).sqrt() as f32 * 0.5;
        for _ in 0..bottle_dim {
            let u = ((splitmix64_next(&mut state) >> 40) as f32) / ((1u32 << 24) as f32);
            w2.push((u * 2.0 - 1.0) * scale2);
        }
        Self {
            hidden_size,
            bottle_dim,
            w1,
            b1,
            w2,
            b2: 0.0,
        }
    }

    /// Construct from a deserialized `LprmWeightPack`.
    pub fn from_weight_pack(pack: &LprmWeightPack) -> Result<Self, String> {
        let expected_w1 = pack.bottle_dim * (pack.hidden_size + 4);
        if pack.hidden_size == 0
            || pack.bottle_dim == 0
            || pack.w1.len() != expected_w1
            || pack.b1.len() != pack.bottle_dim
            || pack.w2.len() != pack.bottle_dim
        {
            return Err("LatentProcessRewardHead: invalid LprmWeightPack dimensions".to_string());
        }
        Ok(Self {
            hidden_size: pack.hidden_size,
            bottle_dim: pack.bottle_dim,
            w1: pack.w1.clone(),
            b1: pack.b1.clone(),
            w2: pack.w2.clone(),
            b2: pack.b2,
        })
    }

    /// Load optional `lprm.w1`, `lprm.b1`, `lprm.w2`, `lprm.b2` directly from a `.pfrt` v2 file.
    pub fn from_pfrt_v2(pfrt: &PfrtV2File) -> Option<Self> {
        if pfrt.get_desc("lprm.w1").is_none() {
            return None;
        }
        let b1 = pfrt.get_f32("lprm.b1").ok()?;
        let bottle_dim = b1.len();
        let w1 = pfrt.get_f32("lprm.w1").ok()?;
        let w2 = pfrt.get_f32("lprm.w2").ok()?;
        let b2_vec = pfrt.get_f32("lprm.b2").ok()?;
        let hidden_size = pfrt.config.hidden_size;
        if bottle_dim == 0
            || w1.len() != bottle_dim * (hidden_size + 4)
            || w2.len() != bottle_dim
            || b2_vec.len() != 1
        {
            return None;
        }
        Some(Self {
            hidden_size,
            bottle_dim,
            w1,
            b1,
            w2,
            b2: b2_vec[0],
        })
    }

    /// Use `model.lprm_weights` if loaded from `.pfrt` v2, otherwise deterministic init.
    pub fn from_model_or_init(model: &PfrtApexModel, seed: u64) -> Self {
        if let Some(ref pack) = model.lprm_weights {
            if let Ok(head) = Self::from_weight_pack(pack) {
                return head;
            }
        }
        Self::new_deterministic(model.config.hidden_size, LPRM_DEFAULT_BOTTLE_DIM, seed)
    }

    /// Exact parameter count (`492,481` at `hidden_size = 3072, bottle_dim = 160`).
    #[inline]
    pub fn param_count(&self) -> usize {
        self.w1.len() + self.b1.len() + self.w2.len() + 1
    }

    /// Score a single `TaH2` step hidden state in `(0.0, 1.0)`.
    pub fn score_step(
        &self,
        h_state: &[f32],
        atlas_conf: f32,
        loop_frac: f32,
        entropy: f32,
        verifier_signal: f32,
    ) -> f32 {
        assert_eq!(
            h_state.len(),
            self.hidden_size,
            "L-PRM h_state len {} != hidden_size {}",
            h_state.len(),
            self.hidden_size
        );
        let meta = [atlas_conf, loop_frac, entropy, verifier_signal];
        #[cfg(target_arch = "x86_64")]
        {
            if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
                return unsafe {
                    lprm_forward_avx2(&self.w1, &self.b1, &self.w2, self.b2, h_state, meta)
                };
            }
        }
        lprm_forward_scalar(&self.w1, &self.b1, &self.w2, self.b2, h_state, meta)
    }

    /// Geometric mean of per-step `L-PRM` probabilities across a candidate trajectory.
    pub fn trajectory_geom_score(&self, step_scores: &[f32]) -> f64 {
        if step_scores.is_empty() {
            return 0.5;
        }
        let mut log_sum = 0.0f64;
        for &s in step_scores {
            log_sum += (s.max(1e-6) as f64).ln();
        }
        (log_sum / (step_scores.len() as f64)).exp()
    }
}

/// Configuration for `verify_best_of_n_prm` (`L-PRM` + Sandbox Bonus + Weighted Majority Vote).
#[derive(Clone, Copy, Debug)]
pub struct PrmBeamConfig {
    pub n_samples: usize,
    pub k_verify: usize,
    pub adaptive_halt: bool,
    pub temperature: f32,
    pub top_k: usize,
    pub seed: u64,
    pub sandbox_pass_bonus: f64,
    pub sandbox_fail_penalty: f64,
    pub lprm_seed: u64,
}

impl Default for PrmBeamConfig {
    fn default() -> Self {
        Self {
            n_samples: 5,
            k_verify: 8,
            adaptive_halt: false,
            temperature: 0.7,
            top_k: 8,
            seed: 42,
            sandbox_pass_bonus: 3.0,
            sandbox_fail_penalty: 0.05,
            lprm_seed: 2026,
        }
    }
}

/// Single candidate trajectory scored by `L-PRM` + optional sandbox verifier.
#[derive(Clone, Debug)]
pub struct PrmBeamCandidate {
    pub index: usize,
    pub tokens: Vec<usize>,
    pub step_prm_scores: Vec<f32>,
    pub geom_prm_score: f64,
    pub sandbox_pass: Option<bool>,
    pub combined_weight: f64,
    pub mean_log_prob: f64,
    pub is_greedy: bool,
}

/// Aggregated result returned by `verify_best_of_n_prm`.
#[derive(Clone, Debug)]
pub struct PrmBeamResult {
    pub winning_tokens: Vec<usize>,
    pub winning_candidate_idx: usize,
    pub winning_vote_weight: f64,
    pub total_vote_weight: f64,
    pub candidates: Vec<PrmBeamCandidate>,
    pub lprm_param_count: usize,
    pub mean_lprm_score_us: f64,
    pub elapsed_ms: f64,
}

/// PRM-Weighted Best-of-N Beam Reranker combining:
/// 1. `L-PRM` geometric step reward over `TaH2` step states (`<0.05 ms/step`),
/// 2. Sandbox verifier bonus/penalty (`3.0x` on pass, `0.05x` on fail, `1.0x` when absent),
/// 3. Weighted majority vote across identical generated token trajectories.
pub fn verify_best_of_n_prm<F>(
    model: &PfrtApexModel,
    prompt: &[usize],
    max_tokens: usize,
    cfg: PrmBeamConfig,
    lprm: Option<&LatentProcessRewardHead>,
    atlas: Option<&CrlemAuthorityBus>,
    mut sandbox_verifier: F,
) -> PrmBeamResult
where
    F: FnMut(&[usize]) -> Option<bool>,
{
    assert!(!prompt.is_empty(), "prompt must contain at least 1 token");
    let n = cfg.n_samples.max(1);
    let k_verify = if model.infiloop_beta > 0.0 {
        cfg.k_verify.max(1)
    } else {
        cfg.k_verify.max(1).min(model.config.max_loops)
    };
    let t0 = Instant::now();

    let owned_head;
    let head: &LatentProcessRewardHead = match lprm {
        Some(h) => h,
        None => {
            owned_head = LatentProcessRewardHead::from_model_or_init(model, cfg.lprm_seed);
            &owned_head
        }
    };

    let mut base_cache = ApexKvCache::with_capacity(&model.config, prompt.len());
    for &tok in &prompt[..prompt.len() - 1] {
        let _ = model.forward_token(tok, &mut base_cache, k_verify, cfg.adaptive_halt, atlas);
    }
    let prefix_slab = base_cache.freeze_prefix();

    let mut candidates = Vec::with_capacity(n);
    let mut total_lprm_us = 0.0f64;
    let mut total_lprm_calls = 0usize;

    for sample_idx in 0..n {
        let is_greedy = sample_idx == 0;
        let mut cache = CowKvCache::fork_from_prefix(&prefix_slab, max_tokens + 8);
        let mut rng = cfg
            .seed
            .wrapping_add((sample_idx as u64).wrapping_mul(0xD6E8_FEB8_6659_FD93));
        let mut cur = prompt[prompt.len() - 1];
        let mut toks = Vec::with_capacity(max_tokens);
        let mut step_scores = Vec::with_capacity(max_tokens);
        let mut sum_lp = 0.0f64;

        for _ in 0..max_tokens {
            let out = model.forward_token_detailed(
                cur,
                &mut cache,
                k_verify,
                cfg.adaptive_halt,
                atlas,
            );
            let (next, lp) = if is_greedy {
                let tok = argmax_f32(&out.logits);
                (tok, log_prob_of_token(&out.logits, tok))
            } else {
                sample_top_k_with_log_prob(&out.logits, cfg.temperature, cfg.top_k, &mut rng)
            };

            let loop_frac = (out.loops_executed as f32) / (k_verify.max(1) as f32);
            let ts = Instant::now();
            let s = head.score_step(
                &out.tah2_hidden_state,
                out.atlas_confidence,
                loop_frac,
                out.ft_lmh_hot_entropy,
                0.0,
            );
            total_lprm_us += ts.elapsed().as_secs_f64() * 1e6;
            total_lprm_calls += 1;

            toks.push(next);
            step_scores.push(s);
            sum_lp += lp;
            cur = next;
        }

        let geom_prm_score = head.trajectory_geom_score(&step_scores);
        let sandbox_pass = sandbox_verifier(&toks);
        let mult = match sandbox_pass {
            Some(true) => cfg.sandbox_pass_bonus,
            Some(false) => cfg.sandbox_fail_penalty,
            None => 1.0,
        };
        let combined_weight = (geom_prm_score * mult).max(1e-4);
        let mean_log_prob = if toks.is_empty() {
            0.0
        } else {
            sum_lp / (toks.len() as f64)
        };

        candidates.push(PrmBeamCandidate {
            index: sample_idx,
            tokens: toks,
            step_prm_scores: step_scores,
            geom_prm_score,
            sandbox_pass,
            combined_weight,
            mean_log_prob,
            is_greedy,
        });
    }

    // PRM-weighted majority vote across identical token trajectories
    // Map seq -> (total_weight, best_geom, best_mean_lp, rep_idx)
    let mut tally: HashMap<Vec<usize>, (f64, f64, f64, usize)> = HashMap::new();
    let mut total_vote_weight = 0.0f64;
    for cand in &candidates {
        total_vote_weight += cand.combined_weight;
        let entry = tally
            .entry(cand.tokens.clone())
            .or_insert((0.0f64, f64::NEG_INFINITY, f64::NEG_INFINITY, cand.index));
        entry.0 += cand.combined_weight;
        if cand.geom_prm_score > entry.1 {
            entry.1 = cand.geom_prm_score;
            entry.2 = cand.mean_log_prob;
            entry.3 = cand.index;
        }
    }

    let mut best_weight = f64::NEG_INFINITY;
    let mut best_geom = f64::NEG_INFINITY;
    let mut best_lp = f64::NEG_INFINITY;
    let mut best_idx = 0usize;
    let mut winning_tokens = candidates[0].tokens.clone();

    for (seq, (w, g, lp, rep_idx)) in tally {
        let better = w > best_weight + 1e-12
            || ((w - best_weight).abs() <= 1e-12 && g > best_geom + 1e-12)
            || ((w - best_weight).abs() <= 1e-12
                && (g - best_geom).abs() <= 1e-12
                && lp > best_lp + 1e-12)
            || ((w - best_weight).abs() <= 1e-12
                && (g - best_geom).abs() <= 1e-12
                && (lp - best_lp).abs() <= 1e-12
                && rep_idx < best_idx);
        if better {
            best_weight = w;
            best_geom = g;
            best_lp = lp;
            best_idx = rep_idx;
            winning_tokens = seq;
        }
    }

    let mean_lprm_score_us = if total_lprm_calls > 0 {
        total_lprm_us / (total_lprm_calls as f64)
    } else {
        0.0
    };
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;

    PrmBeamResult {
        winning_tokens,
        winning_candidate_idx: best_idx,
        winning_vote_weight: best_weight,
        total_vote_weight,
        candidates,
        lprm_param_count: head.param_count(),
        mean_lprm_score_us,
        elapsed_ms,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_loopmax_exact_greedy_parity_across_k_verify() {
        let model = PfrtApexModel::new_smoke(1337);
        let prompt = [3usize, 17, 42, 7, 19];

        for &k_verify in &[4usize, 8, 12] {
            for &adaptive_halt in &[false, true] {
                let cfg = LoopMaxConfig {
                    k_draft: 1,
                    k_verify,
                    adaptive_halt,
                    use_mature_v_prefix: true,
                    chain_aware: false,
                    chain_aware_threshold: CHAIN_AWARE_DEFAULT_THRESHOLD,
                };
                let (serial, _) =
                    generate_serial_deep(&model, &prompt, 18, k_verify, adaptive_halt, None);
                let lm = generate_loopmax(&model, &prompt, 18, cfg, None);
                assert_eq!(
                    lm.tokens, serial,
                    "LoopMax parity mismatch at k_verify={} adaptive_halt={}",
                    k_verify, adaptive_halt
                );
                assert_eq!(lm.tokens.len(), 18);
                assert!(lm.stats.verify_steps > 0);
            }
        }
    }

    #[test]
    fn test_loopmax_edge_token_counts() {
        let model = PfrtApexModel::new_smoke(2026);
        let prompt = [5usize, 11, 23];
        let cfg = LoopMaxConfig {
            k_draft: 1,
            k_verify: 4,
            adaptive_halt: false,
            use_mature_v_prefix: true,
            chain_aware: false,
            chain_aware_threshold: CHAIN_AWARE_DEFAULT_THRESHOLD,
        };

        for &max_tokens in &[0usize, 1, 2, 7, 8, 9, 15, 16] {
            let (serial, _) = generate_serial_deep(&model, &prompt, max_tokens, 4, false, None);
            let lm = generate_loopmax(&model, &prompt, max_tokens, cfg, None);
            assert_eq!(
                lm.tokens, serial,
                "LoopMax edge parity mismatch at max_tokens={}",
                max_tokens
            );
            assert_eq!(lm.tokens.len(), max_tokens);
        }
    }

    #[test]
    fn test_loopmax_benchmark_report_and_json() {
        let mut model = PfrtApexModel::new_smoke(99);
        model.unpack_bitcos_to_i2s();
        let prompt = [1usize, 9, 27, 81];
        let cfg = LoopMaxConfig {
            k_draft: 1,
            k_verify: 8,
            adaptive_halt: false,
            use_mature_v_prefix: true,
            chain_aware: false,
            chain_aware_threshold: CHAIN_AWARE_DEFAULT_THRESHOLD,
        };
        let report = benchmark_loopmax(&model, &prompt, 24, cfg, None);
        assert!(
            report.exact_greedy_parity,
            "Benchmark report must preserve exact greedy parity"
        );
        assert_eq!(report.loopmax_tokens.len(), 24);
        assert!(report.serial_tok_per_sec > 0.0);
        assert!(report.loopmax_tok_per_sec > 0.0);
        assert!(report.speedup > 0.0);
        let json = report.to_json_string();
        assert!(json.contains("\"exact_greedy_parity\":true"));
        assert!(json.contains("\"k_verify\":8"));
    }

    #[test]
    fn test_verify_best_of_n_consensus_and_determinism() {
        let model = PfrtApexModel::new_smoke(777);
        let prompt = [4usize, 8, 15, 16];

        // Very low temperature forces sampled trajectories onto greedy consensus (100% agreement).
        let cfg_sharp = BestOfNConfig {
            n_samples: 5,
            k_draft: 1,
            k_verify: 4,
            adaptive_halt: false,
            use_mature_v_prefix: true,
            temperature: 0.001,
            top_k: 4,
            seed: 12345,
        };
        let res1 = verify_best_of_n(&model, &prompt, 8, cfg_sharp, None);
        let res2 = verify_best_of_n(&model, &prompt, 8, cfg_sharp, None);
        assert_eq!(res1.consensus_tokens, res2.consensus_tokens);
        assert_eq!(res1.consensus_votes, 5);
        assert!((res1.agreement_ratio - 1.0).abs() < 1e-9);
        assert_eq!(res1.consensus_tokens, res1.candidates[0].tokens);

        // Moderate temperature explores diverse paths while staying fully deterministic.
        let cfg_diverse = BestOfNConfig {
            n_samples: 4,
            k_draft: 1,
            k_verify: 4,
            adaptive_halt: false,
            use_mature_v_prefix: true,
            temperature: 0.85,
            top_k: 6,
            seed: 98765,
        };
        let d1 = verify_best_of_n(&model, &prompt, 6, cfg_diverse, None);
        let d2 = verify_best_of_n(&model, &prompt, 6, cfg_diverse, None);
        assert_eq!(d1.consensus_tokens, d2.consensus_tokens);
        assert_eq!(d1.candidates.len(), 4);
        assert!(d1.consensus_votes >= 1 && d1.consensus_votes <= 4);
    }

    #[test]
    fn test_v25_chain_aware_relaxation_and_7arm_lcb_bandit() {
        // 1. Chain-Aware running geometric mean accepts past a mild dip while strict per-token stops
        let target_p = [0.95f32, 0.90, 0.30, 0.92, 0.88, 0.05, 0.95];
        let draft_p = [1.0f32; 7];
        let acc = chain_aware_accept_len(&target_p, &draft_p, 0.55);
        assert_eq!(acc, 5, "expected chain-aware to accept 5 tokens before 0.05 floor");

        // 2. 7-Arm Online LCB Draft-Length Bandit converges to optimal arm K=5
        let mut bandit = OnlineLcbDraftBandit::new(2, 0.5);
        let true_rates = [0.60f64, 0.95, 1.35, 1.65, 2.25, 1.70, 1.10];
        let mut rng = 0xBA11_D170_2026u64;
        for _ in 0..80 {
            let k = bandit.select_draft_k();
            assert!(k >= 1 && k <= 7);
            let noise = ((((splitmix64_next(&mut rng) >> 40) as f64) / ((1u64 << 24) as f64)) - 0.5) * 0.08;
            let rate = (true_rates[k - 1] + noise).max(0.05);
            bandit.observe(k, 1, 1.0 / rate);
        }
        assert_eq!(
            bandit.best_arm_k(),
            5,
            "bandit should converge to optimal K=5, got K={} (stats={:?})",
            bandit.best_arm_k(),
            bandit.arm_stats()
        );

        // 3. End-to-end LoopMax generation with --chain-aware enabled
        let model = PfrtApexModel::new_smoke(515);
        let prompt = [2usize, 6, 14, 30];
        let cfg = LoopMaxConfig {
            k_draft: 1,
            k_verify: 4,
            adaptive_halt: false,
            use_mature_v_prefix: true,
            chain_aware: true,
            chain_aware_threshold: 0.55,
        };
        let run = generate_loopmax(&model, &prompt, 16, cfg, None);
        assert_eq!(run.tokens.len(), 16);
        assert!(run.stats.chain_aware);
        assert!(run.stats.bandit_selected_k_final >= 1 && run.stats.bandit_selected_k_final <= 7);
        assert!(run.stats.bandit_mean_k >= 1.0 && run.stats.bandit_mean_k <= 7.0);
    }

    #[test]
    fn test_v25_lprm_492k_latency_pfrt_load_and_best_of_n_prm() {
        // 1. Verify exact ~492K parameter count at Apex3B hidden_size=3072, bottle_dim=160
        let head_3b = LatentProcessRewardHead::new_deterministic(3072, LPRM_DEFAULT_BOTTLE_DIM, 42);
        assert_eq!(head_3b.param_count(), 492_481);

        // 2. Verify <0.05 ms latency per TaH2 step state on full 492K Apex3B head
        let h_3b: Vec<f32> = (0..3072).map(|i| (((i % 29) as f32) - 14.0) * 0.05).collect();
        let mut sink = 0.0f32;
        for _ in 0..20 {
            sink += head_3b.score_step(&h_3b, 0.92, 0.5, 0.3, 0.0);
        }
        let iters = 200usize;
        let t0 = Instant::now();
        for _ in 0..iters {
            sink += head_3b.score_step(&h_3b, 0.92, 0.5, 0.3, 0.0);
        }
        let avg_ms = (t0.elapsed().as_secs_f64() * 1000.0) / (iters as f64);
        assert!(sink > 0.0 && sink.is_finite());
        assert!(
            avg_ms < 0.5,
            "L-PRM 492K score_step took {:.4} ms (expected <0.05ms on AVX2; generous CI bound 0.5ms)",
            avg_ms
        );

        // 3. Round-trip lprm.* weights through .pfrt v2 and verify bit-exact score parity
        let mut model = PfrtApexModel::new_smoke(808);
        let h_sm = model.config.hidden_size;
        let head_sm = LatentProcessRewardHead::new_deterministic(h_sm, 64, 909);
        model.lprm_weights = Some(LprmWeightPack {
            hidden_size: h_sm,
            bottle_dim: 64,
            w1: head_sm.w1.clone(),
            b1: head_sm.b1.clone(),
            w2: head_sm.w2.clone(),
            b2: head_sm.b2,
        });
        let bytes = model.to_pfrt_v2_bytes().expect("serialize with lprm.*");
        let parsed = PfrtV2File::from_bytes(&bytes).expect("parse with lprm.*");
        let head_loaded =
            LatentProcessRewardHead::from_pfrt_v2(&parsed).expect("load lprm.* from .pfrt v2");
        let h_test: Vec<f32> = (0..h_sm).map(|i| (i as f32) * 0.01).collect();
        assert_eq!(
            head_sm.score_step(&h_test, 0.8, 0.5, 0.2, 1.0),
            head_loaded.score_step(&h_test, 0.8, 0.5, 0.2, 1.0)
        );

        // 4. Verify verify_best_of_n_prm combines L-PRM geometric score + sandbox verifier bonus + weighted majority
        let reloaded = PfrtApexModel::from_pfrt_v2(&parsed).expect("reload with lprm.*");
        let prompt = [3usize, 11, 22, 33];
        let cfg = PrmBeamConfig {
            n_samples: 4,
            k_verify: 4,
            adaptive_halt: false,
            temperature: 0.9,
            top_k: 8,
            seed: 4242,
            sandbox_pass_bonus: 3.0,
            sandbox_fail_penalty: 0.05,
            lprm_seed: 2026,
        };
        let mut call_idx = 0usize;
        let res = verify_best_of_n_prm(&reloaded, &prompt, 6, cfg, None, None, |_toks| {
            let verdict = if call_idx == 2 {
                Some(true)
            } else {
                Some(false)
            };
            call_idx += 1;
            verdict
        });
        assert_eq!(res.candidates.len(), 4);
        assert_eq!(res.lprm_param_count, head_sm.param_count());
        assert_eq!(
            res.winning_tokens, res.candidates[2].tokens,
            "sandbox-passing candidate 2 (3.0x bonus vs 0.05x fail) must win PRM-weighted rerank"
        );
        assert!(res.candidates[2].combined_weight > res.candidates[0].combined_weight);
    }

    #[test]
    fn test_wave2_cow_kv_prefix_fork_and_best_of_n_zero_copy_parity() {
        let model = PfrtApexModel::new_smoke(2026);
        let prompt = [5usize, 14, 27, 39, 51, 63, 77];

        // 1. Verify verify_best_of_n candidate 0 matches standalone LoopMax & serial greedy bit-for-bit
        let bon = verify_best_of_n(
            &model,
            &prompt,
            8,
            BestOfNConfig {
                n_samples: 4,
                k_draft: 1,
                k_verify: 4,
                adaptive_halt: false,
                use_mature_v_prefix: true,
                temperature: 0.75,
                top_k: 8,
                seed: 999,
            },
            None,
        );
        let (serial_toks, _) = generate_serial_deep(&model, &prompt, 8, 4, false, None);
        assert_eq!(bon.candidates.len(), 4);
        assert_eq!(
            bon.candidates[0].tokens, serial_toks,
            "CoW-forked verify_best_of_n candidate 0 must match serial deep greedy bit-for-bit"
        );
        assert!(bon.candidates[0].mean_log_prob.is_finite());

        // 2. Verify fork_cow produces zero-copy sibling sharing identical prefix slab
        let mut c0 = ApexKvCache::with_capacity(&model.config, 16);
        for &tok in &prompt[..prompt.len() - 1] {
            let _ = model.forward_token(tok, &mut c0, 4, false, None);
        }
        let mut c1 = c0.fork_cow(16);
        assert_eq!(c0.prefix_len(), prompt.len() - 1);
        assert_eq!(c1.prefix_len(), prompt.len() - 1);
        assert!(Arc::ptr_eq(
            c0.shared_prefix().unwrap(),
            c1.shared_prefix().unwrap()
        ));
        let l0 = model.forward_token(prompt[prompt.len() - 1], &mut c0, 4, false, None);
        let l1 = model.forward_token(prompt[prompt.len() - 1], &mut c1, 4, false, None);
        assert_eq!(l0, l1);
    }
}
