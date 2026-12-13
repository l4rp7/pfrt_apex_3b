//! 2025-2026 Zero-Bloat Frontier Inference Primitives (Pure Rust `std`, `rustc 1.63.0`).
//!
//! Maintainer: l4rp7
//!
//! Implements the inference-time upgrades validated in Gate 6Q + Wave 2 SIMD kernels:
//! 1. `DenseSteerVec` (arXiv:2605.29247): 12 KB (3072-D FP32) contrastive residual steering vector
//!    with strict binary `DSTR` wire validation (rejects `dim == 0` and `NaN`/`Inf`), raw FP32
//!    loader, and AVX2+FMA zero-allocation in-place residual injection + cosine alignment.
//! 2. `AntislopBacktracker` (arXiv:2510.15061): Deterministic zero-allocation token-stream phrase
//!    backtracking guard with O(1) last-byte fast-reject filter and reusable lowercase scratch buffer.
//! 3. `Kv4RlBlock` (arXiv:2610.14448): Attention-sink + recent-window INT8 protected, bulk nibble-
//!    packed INT4 KV cache with pure-Rust IEEE-754 binary16 scales (`scales_f16`), AVX2 quantize/
//!    dequantize, direct INT4/INT8 x INT8 AVX2 attention scoring (`>3.55x` real RAM cut, `>0.993`
//!    score cosine), and direct AVX2+FMA weighted value accumulation without FP32 expansion.

use std::collections::HashMap;
use std::io::{self, ErrorKind};

pub const DSTR_MAGIC: &[u8; 4] = b"DSTR";

// ============================================================================
// Pure-Rust IEEE-754 Binary16 (FP16) Conversion (`rustc 1.63.0` stable)
// ============================================================================

/// Encode an `f32` to IEEE-754 binary16 (`u16`) with round-to-nearest-ties-to-even.
/// Overflow clamps to max finite f16 (`±65504.0`, `0x7BFF`) for positive scale stability.
#[inline]
pub fn f32_to_f16_ties_even(x: f32) -> u16 {
    let bits = x.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x007F_FFFF;

    if exp == 0 {
        return sign;
    }
    if exp == 255 {
        return if mant != 0 {
            sign | 0x7E00 // quiet NaN
        } else {
            sign | 0x7C00 // Inf
        };
    }

    let h_exp = exp - 127 + 15;
    if h_exp >= 31 {
        // Clamp overflow to max finite f16 (65504.0) to avoid Inf KV scales
        return sign | 0x7BFF;
    }
    if h_exp <= 0 {
        if h_exp < -10 {
            return sign;
        }
        // Subnormal f16 with round-to-nearest-ties-to-even
        let full_mant = mant | 0x0080_0000;
        let shift = (14 - h_exp) as u32;
        let lsb = (full_mant >> shift) & 1;
        let rounding_bias = (1u32 << (shift - 1)) - 1 + lsb;
        let rounded = (full_mant + rounding_bias) >> shift;
        return sign | (rounded as u16);
    }

    // Normal f16 with round-to-nearest-ties-to-even
    let lsb = (mant >> 13) & 1;
    let rounding_bias = 0x0000_0FFF + lsb;
    let rounded = mant + rounding_bias;
    let h_mant = rounded >> 13;
    if h_mant == 0x0400 {
        let next_exp = h_exp + 1;
        if next_exp >= 31 {
            sign | 0x7BFF
        } else {
            sign | ((next_exp as u16) << 10)
        }
    } else {
        sign | ((h_exp as u16) << 10) | (h_mant as u16)
    }
}

/// Decode an IEEE-754 binary16 (`u16`) to `f32`.
#[inline]
pub fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h as u32) & 0x8000) << 16;
    let exp = ((h as u32) >> 10) & 0x1F;
    let mant = (h as u32) & 0x03FF;
    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        let f = (mant as f32) * (1.0 / ((1u32 << 24) as f32));
        return if sign != 0 { -f } else { f };
    }
    if exp == 31 {
        return f32::from_bits(sign | 0x7F80_0000 | (mant << 13));
    }
    f32::from_bits(sign | ((exp + 112) << 23) | (mant << 13))
}

// ============================================================================
// 1. DenseSteerVec (AVX2+FMA + Strict DSTR Validation)
// ============================================================================

/// 12 KB (at d=3072) normalized contrastive residual steering vector (`DenseSteer`).
#[derive(Clone, Debug)]
pub struct DenseSteerVec {
    pub dim: usize,
    pub vec: Vec<f32>,
}

impl DenseSteerVec {
    /// Construct and L2-normalize a contrastive steering vector.
    pub fn from_vec(mut raw: Vec<f32>) -> Self {
        let dim = raw.len();
        let mut sq = 0.0f64;
        for &v in &raw {
            sq += (v as f64) * (v as f64);
        }
        let norm = sq.sqrt().max(1e-12) as f32;
        for v in &mut raw {
            *v /= norm;
        }
        Self { dim, vec: raw }
    }

    /// Compute contrastive mean `(dense_samples - sparse_samples)` and normalize.
    pub fn from_contrastive_means(dense_mean: &[f32], sparse_mean: &[f32]) -> Self {
        assert_eq!(dense_mean.len(), sparse_mean.len(), "DenseSteer dim mismatch");
        let diff: Vec<f32> = dense_mean
            .iter()
            .zip(sparse_mean.iter())
            .map(|(&d, &s)| d - s)
            .collect();
        Self::from_vec(diff)
    }

    /// Zero-allocation in-place residual stream steering: `h[i] += alpha * vec[i]`.
    #[inline]
    pub fn apply_inplace(&self, hidden: &mut [f32], alpha: f32) {
        debug_assert_eq!(hidden.len(), self.dim);
        if alpha == 0.0 {
            return;
        }
        let n = hidden.len().min(self.dim);
        #[cfg(target_arch = "x86_64")]
        {
            if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
                unsafe {
                    densesteer_apply_avx2(&mut hidden[..n], &self.vec[..n], alpha);
                }
                return;
            }
        }
        for i in 0..n {
            hidden[i] += alpha * self.vec[i];
        }
    }

    /// Cosine alignment between a hidden state and the steering direction.
    pub fn cosine_alignment(&self, hidden: &[f32]) -> f32 {
        let n = hidden.len().min(self.dim);
        #[cfg(target_arch = "x86_64")]
        {
            if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
                return unsafe { densesteer_cosine_avx2(&hidden[..n], &self.vec[..n]) };
            }
        }
        let mut dot = 0.0f64;
        let mut h_sq = 0.0f64;
        for i in 0..n {
            let h = hidden[i] as f64;
            dot += h * (self.vec[i] as f64);
            h_sq += h * h;
        }
        (dot / h_sq.sqrt().max(1e-12)) as f32
    }

    /// Exact byte footprint of the vector payload (`12,288` bytes for `d = 3072`).
    pub fn payload_bytes(&self) -> usize {
        self.dim * 4
    }

    /// Serialize to compact little-endian binary (`DSTR` + u32 dim + f32 payload).
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(8 + self.dim * 4);
        out.extend_from_slice(DSTR_MAGIC);
        out.extend_from_slice(&(self.dim as u32).to_le_bytes());
        for &v in &self.vec {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out
    }

    /// Deserialize from `DSTR` binary blob with strict validation:
    /// rejects invalid magic, `dim == 0`, length mismatch, and any `NaN`/`Inf` element.
    pub fn from_bytes(buf: &[u8]) -> io::Result<Self> {
        if buf.len() < 8 || &buf[0..4] != DSTR_MAGIC {
            return Err(io::Error::new(ErrorKind::InvalidData, "invalid DSTR magic"));
        }
        let dim = u32::from_le_bytes([buf[4], buf[5], buf[6], buf[7]]) as usize;
        if dim == 0 {
            return Err(io::Error::new(
                ErrorKind::InvalidData,
                "DSTR dimension must be non-zero",
            ));
        }
        let expected_len = dim
            .checked_mul(4)
            .and_then(|n| n.checked_add(8))
            .ok_or_else(|| io::Error::new(ErrorKind::InvalidData, "DSTR dimension overflow"))?;
        if buf.len() != expected_len {
            return Err(io::Error::new(
                ErrorKind::InvalidData,
                "truncated or oversized DSTR payload",
            ));
        }
        let mut vec = Vec::with_capacity(dim);
        for i in 0..dim {
            let off = 8 + i * 4;
            let val = f32::from_le_bytes([buf[off], buf[off + 1], buf[off + 2], buf[off + 3]]);
            if !val.is_finite() {
                return Err(io::Error::new(
                    ErrorKind::InvalidData,
                    format!("DSTR payload contains non-finite value at index {}", i),
                ));
            }
            vec.push(val);
        }
        Ok(Self { dim, vec })
    }

    /// Deserialize from headerless raw little-endian `f32` bytes (e.g. Python `12,288 B`
    /// `dense_steer_v1.bin` arrays) with strict non-empty, 4-byte-aligned, finite validation.
    pub fn from_raw_f32_bytes(buf: &[u8]) -> io::Result<Self> {
        if buf.is_empty() || (buf.len() & 3) != 0 {
            return Err(io::Error::new(
                ErrorKind::InvalidData,
                "raw FP32 DenseSteer buffer must be non-empty and 4-byte aligned",
            ));
        }
        let dim = buf.len() / 4;
        let mut vec = Vec::with_capacity(dim);
        for i in 0..dim {
            let off = i * 4;
            let val = f32::from_le_bytes([buf[off], buf[off + 1], buf[off + 2], buf[off + 3]]);
            if !val.is_finite() {
                return Err(io::Error::new(
                    ErrorKind::InvalidData,
                    format!("raw DenseSteer buffer contains non-finite value at index {}", i),
                ));
            }
            vec.push(val);
        }
        Ok(Self { dim, vec })
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn densesteer_apply_avx2(hidden: &mut [f32], vec: &[f32], alpha: f32) {
    use std::arch::x86_64::*;
    let n = hidden.len();
    let hp = hidden.as_mut_ptr();
    let vp = vec.as_ptr();
    let va = _mm256_set1_ps(alpha);
    let mut i = 0usize;
    while i + 32 <= n {
        let h0 = _mm256_loadu_ps(hp.add(i));
        let h1 = _mm256_loadu_ps(hp.add(i + 8));
        let h2 = _mm256_loadu_ps(hp.add(i + 16));
        let h3 = _mm256_loadu_ps(hp.add(i + 24));
        let v0 = _mm256_loadu_ps(vp.add(i));
        let v1 = _mm256_loadu_ps(vp.add(i + 8));
        let v2 = _mm256_loadu_ps(vp.add(i + 16));
        let v3 = _mm256_loadu_ps(vp.add(i + 24));
        _mm256_storeu_ps(hp.add(i), _mm256_fmadd_ps(va, v0, h0));
        _mm256_storeu_ps(hp.add(i + 8), _mm256_fmadd_ps(va, v1, h1));
        _mm256_storeu_ps(hp.add(i + 16), _mm256_fmadd_ps(va, v2, h2));
        _mm256_storeu_ps(hp.add(i + 24), _mm256_fmadd_ps(va, v3, h3));
        i += 32;
    }
    while i + 8 <= n {
        let h0 = _mm256_loadu_ps(hp.add(i));
        let v0 = _mm256_loadu_ps(vp.add(i));
        _mm256_storeu_ps(hp.add(i), _mm256_fmadd_ps(va, v0, h0));
        i += 8;
    }
    while i < n {
        *hp.add(i) += alpha * (*vp.add(i));
        i += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn densesteer_cosine_avx2(hidden: &[f32], vec: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    let n = hidden.len();
    let hp = hidden.as_ptr();
    let vp = vec.as_ptr();
    let mut d0 = _mm256_setzero_ps();
    let mut d1 = _mm256_setzero_ps();
    let mut h0 = _mm256_setzero_ps();
    let mut h1 = _mm256_setzero_ps();
    let mut i = 0usize;
    while i + 16 <= n {
        let a0 = _mm256_loadu_ps(hp.add(i));
        let a1 = _mm256_loadu_ps(hp.add(i + 8));
        let b0 = _mm256_loadu_ps(vp.add(i));
        let b1 = _mm256_loadu_ps(vp.add(i + 8));
        d0 = _mm256_fmadd_ps(a0, b0, d0);
        d1 = _mm256_fmadd_ps(a1, b1, d1);
        h0 = _mm256_fmadd_ps(a0, a0, h0);
        h1 = _mm256_fmadd_ps(a1, a1, h1);
        i += 16;
    }
    let d_sum = _mm256_add_ps(d0, d1);
    let h_sum = _mm256_add_ps(h0, h1);
    let hsum = |v: __m256| -> f32 {
        let hi = _mm256_extractf128_ps(v, 1);
        let lo = _mm256_castps256_ps128(v);
        let s = _mm_add_ps(lo, hi);
        let s = _mm_add_ps(s, _mm_movehl_ps(s, s));
        let s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 0x55));
        _mm_cvtss_f32(s)
    };
    let mut dot = hsum(d_sum) as f64;
    let mut nh = hsum(h_sum) as f64;
    while i < n {
        let a = *hp.add(i) as f64;
        let b = *vp.add(i) as f64;
        dot += a * b;
        nh += a * a;
        i += 1;
    }
    (dot / nh.sqrt().max(1e-12)) as f32
}

// ============================================================================
// 2. Scoped Zero-Alloc AntislopBacktracker + ThinkingBudgetGuard + NgramLoopBreaker
// ============================================================================

/// Active syntax-aware region where `AntislopBacktracker` automatically bypasses
/// phrase rollback so code, JSON tool calls, `SEARCH/REPLACE` diffs, and verbatim
/// quotes are never corrupted.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BypassRegion {
    None,
    CodeFence,
    JsonToolCall,
    SearchReplaceDiff,
    VerbatimQuote,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DiffBypassState {
    Inactive,
    InsideDiff,
    AwaitReplaceWord,
}

/// Deterministic Antislop token-stream phrase backtracking sampler guard.
#[derive(Clone, Debug)]
pub struct AntislopRule {
    pub banned_phrase_lower: String,
    pub backtrack_tokens: usize,
    pub replacement_token: String,
}

#[derive(Clone, Debug)]
pub struct AntislopBacktracker {
    pub rules: Vec<AntislopRule>,
    pub backtracks_triggered: usize,
    pub bypassed_tokens: usize,
    last_bytes: [bool; 256],
    cached_rules_len: usize,
    tail_buf: String,
    // Scoped syntax auto-bypass state
    in_code_fence: bool,
    diff_state: DiffBypassState,
    in_tool_call_tag: bool,
    json_brace_depth: usize,
    in_json_string: bool,
    json_escape: bool,
    in_verbatim_quote: bool,
    quote_escape: bool,
    backtick_run: usize,
    lt_run: usize,
    gt_run: usize,
    tag_tail: String,
    prose_safe_start: usize,
}

impl AntislopBacktracker {
    /// Construct from an arbitrary rule pack with precomputed fast-reject byte LUT.
    pub fn from_rules(rules: Vec<AntislopRule>) -> Self {
        let mut guard = Self {
            rules,
            backtracks_triggered: 0,
            bypassed_tokens: 0,
            last_bytes: [false; 256],
            cached_rules_len: 0,
            tail_buf: String::with_capacity(128),
            in_code_fence: false,
            diff_state: DiffBypassState::Inactive,
            in_tool_call_tag: false,
            json_brace_depth: 0,
            in_json_string: false,
            json_escape: false,
            in_verbatim_quote: false,
            quote_escape: false,
            backtick_run: 0,
            lt_run: 0,
            gt_run: 0,
            tag_tail: String::with_capacity(32),
            prose_safe_start: 0,
        };
        guard.rebuild_lut();
        guard
    }

    /// Default zero-bloat anti-slop rule pack blocking common robotic AI-isms.
    pub fn default_apex_pack() -> Self {
        let pairs = [
            ("delve into", 2usize, "examine"),
            ("tapestry of", 2usize, "mix of"),
            ("in today's fast-paced", 3usize, "today"),
            ("it is important to note", 5usize, "note"),
            ("great question!", 2usize, ""),
            ("certainly!", 1usize, ""),
        ];
        let rules = pairs
            .iter()
            .map(|&(p, bt, rep)| AntislopRule {
                banned_phrase_lower: p.to_string(),
                backtrack_tokens: bt,
                replacement_token: rep.to_string(),
            })
            .collect();
        Self::from_rules(rules)
    }

    /// Current active syntax bypass region (if any).
    #[inline]
    pub fn active_bypass_region(&self) -> BypassRegion {
        if self.diff_state != DiffBypassState::Inactive {
            BypassRegion::SearchReplaceDiff
        } else if self.in_code_fence {
            BypassRegion::CodeFence
        } else if self.in_tool_call_tag || self.json_brace_depth > 0 {
            BypassRegion::JsonToolCall
        } else if self.in_verbatim_quote {
            BypassRegion::VerbatimQuote
        } else {
            BypassRegion::None
        }
    }

    /// Returns `true` when phrase backtracking is currently bypassed due to structured syntax.
    #[inline]
    pub fn is_bypassed(&self) -> bool {
        self.active_bypass_region() != BypassRegion::None
    }

    /// Reset all syntax-region bypass state (e.g. between independent turns or requests).
    pub fn reset_syntax_state(&mut self) {
        self.in_code_fence = false;
        self.diff_state = DiffBypassState::Inactive;
        self.in_tool_call_tag = false;
        self.json_brace_depth = 0;
        self.in_json_string = false;
        self.json_escape = false;
        self.in_verbatim_quote = false;
        self.quote_escape = false;
        self.backtick_run = 0;
        self.lt_run = 0;
        self.gt_run = 0;
        self.tag_tail.clear();
        self.prose_safe_start = 0;
    }

    #[inline]
    fn rebuild_lut(&mut self) {
        self.last_bytes = [false; 256];
        for rule in &self.rules {
            if let Some(&b) = rule.banned_phrase_lower.as_bytes().last() {
                self.last_bytes[b.to_ascii_lowercase() as usize] = true;
            }
        }
        self.cached_rules_len = self.rules.len();
    }

    /// Advance the scoped syntax-region state machine across `token`.
    /// Returns `true` if `token` belongs to (or enters/exits) any protected syntax region.
    fn advance_syntax_state(&mut self, token: &str) -> bool {
        let mut touched_bypass = false;

        // Handle split `">>>>>>>"` followed by `"REPLACE"` as a single closing diff marker.
        if self.diff_state == DiffBypassState::AwaitReplaceWord {
            let trimmed = token.trim();
            if trimmed.eq_ignore_ascii_case("REPLACE")
                || trimmed.starts_with("REPLACE")
            {
                self.diff_state = DiffBypassState::Inactive;
                self.lt_run = 0;
                self.gt_run = 0;
                return true;
            } else {
                // Closing line already ended before this token; resume normal scanning.
                self.diff_state = DiffBypassState::Inactive;
            }
        }

        if self.is_bypassed() {
            touched_bypass = true;
        }

        // Maintain a small lowercase tail for `<tool_call>` / `</tool_call>` detection.
        for ch in token.chars() {
            let lc = ch.to_ascii_lowercase();
            self.tag_tail.push(lc);
            if self.tag_tail.len() > 24 {
                let drain_to = self.tag_tail.len() - 24;
                self.tag_tail.drain(..drain_to);
            }
            if self.diff_state == DiffBypassState::Inactive && !self.in_code_fence {
                if self.tag_tail.ends_with("<tool_call>") {
                    self.in_tool_call_tag = true;
                    touched_bypass = true;
                } else if self.in_tool_call_tag && self.tag_tail.ends_with("</tool_call>") {
                    self.in_tool_call_tag = false;
                    touched_bypass = true;
                }
            }

            // 1. Track `<<<<<<<` / `>>>>>>>` SEARCH/REPLACE diff markers (highest priority).
            if ch == '<' {
                self.lt_run += 1;
                self.gt_run = 0;
                self.backtick_run = 0;
                if self.lt_run == 7 && !self.in_code_fence {
                    self.diff_state = DiffBypassState::InsideDiff;
                    touched_bypass = true;
                }
            } else if ch == '>' {
                self.gt_run += 1;
                self.lt_run = 0;
                self.backtick_run = 0;
                if self.gt_run == 7 && self.diff_state == DiffBypassState::InsideDiff {
                    self.diff_state = DiffBypassState::AwaitReplaceWord;
                    touched_bypass = true;
                }
            } else {
                self.lt_run = 0;
                self.gt_run = 0;
            }

            if self.diff_state == DiffBypassState::InsideDiff {
                touched_bypass = true;
                continue;
            }
            if self.diff_state == DiffBypassState::AwaitReplaceWord {
                touched_bypass = true;
                if ch == '\n' {
                    self.diff_state = DiffBypassState::Inactive;
                }
                continue;
            }

            // 2. Track triple-backtick code fences ```` ``` ````
            if ch == '`' {
                self.backtick_run += 1;
                if self.backtick_run == 3 {
                    self.in_code_fence = !self.in_code_fence;
                    self.backtick_run = 0;
                    touched_bypass = true;
                }
                if self.in_code_fence {
                    touched_bypass = true;
                }
                continue;
            } else {
                self.backtick_run = 0;
            }

            if self.in_code_fence {
                touched_bypass = true;
                continue;
            }

            // 3. Track `{...}` JSON / tool_calls objects (outside verbatim quotes unless already in JSON)
            if self.json_brace_depth > 0 {
                touched_bypass = true;
                if self.in_json_string {
                    if self.json_escape {
                        self.json_escape = false;
                    } else if ch == '\\' {
                        self.json_escape = true;
                    } else if ch == '"' {
                        self.in_json_string = false;
                    }
                } else {
                    match ch {
                        '"' => {
                            self.in_json_string = true;
                            self.json_escape = false;
                        }
                        '{' => {
                            self.json_brace_depth += 1;
                        }
                        '}' => {
                            self.json_brace_depth = self.json_brace_depth.saturating_sub(1);
                        }
                        _ => {}
                    }
                }
                continue;
            }

            if !self.in_verbatim_quote && ch == '{' {
                self.json_brace_depth = 1;
                self.in_json_string = false;
                self.json_escape = false;
                touched_bypass = true;
                continue;
            }

            if self.in_tool_call_tag {
                touched_bypass = true;
                continue;
            }

            // 4. Track `"..."` verbatim quotes in prose
            if self.in_verbatim_quote {
                touched_bypass = true;
                if self.quote_escape {
                    self.quote_escape = false;
                } else if ch == '\\' {
                    self.quote_escape = true;
                } else if ch == '"' {
                    self.in_verbatim_quote = false;
                }
            } else if ch == '"' {
                self.in_verbatim_quote = true;
                self.quote_escape = false;
                touched_bypass = true;
            }
        }

        // If `">>>>>>> REPLACE"` appeared together in one token, finish the diff block cleanly now.
        if self.diff_state == DiffBypassState::AwaitReplaceWord
            && token.to_ascii_uppercase().contains("REPLACE")
        {
            self.diff_state = DiffBypassState::Inactive;
        }

        touched_bypass || self.is_bypassed()
    }

    /// Push a newly sampled token piece; if the trailing prose window matches a banned slop phrase,
    /// roll back the offending tokens and emit the clean replacement (if non-empty).
    /// Automatically bypasses rollback inside code fences, JSON/tool_calls, SEARCH/REPLACE diffs,
    /// and verbatim `"..."` quotes. Returns `true` if a backtrack fired.
    #[inline]
    pub fn push_token(&mut self, stream: &mut Vec<String>, token: &str) -> bool {
        if self.rules.len() != self.cached_rules_len {
            self.rebuild_lut();
        }
        stream.push(token.to_string());

        if self.advance_syntax_state(token) {
            self.bypassed_tokens += 1;
            self.prose_safe_start = stream.len();
            return false;
        }

        if self.prose_safe_start > stream.len() {
            self.prose_safe_start = stream.len();
        }

        // Fast O(1) reject: if none of the bytes in the newly pushed token match any rule's
        // terminating byte, no newly completed phrase can end inside this token.
        let mut maybe_hit = false;
        for b in token.bytes() {
            if self.last_bytes[b.to_ascii_lowercase() as usize] {
                maybe_hit = true;
                break;
            }
        }
        if !maybe_hit {
            return false;
        }

        // Materialize trailing <=6 prose-only tokens into reusable scratch buffer (zero alloc).
        self.tail_buf.clear();
        let win_start = stream.len().saturating_sub(6).max(self.prose_safe_start);
        for (idx, piece) in stream[win_start..].iter().enumerate() {
            if idx > 0 {
                self.tail_buf.push(' ');
            }
            for ch in piece.chars() {
                self.tail_buf.push(ch.to_ascii_lowercase());
            }
        }
        let prose_avail = stream.len().saturating_sub(self.prose_safe_start);
        for rule in &self.rules {
            if self.tail_buf.contains(rule.banned_phrase_lower.as_str()) {
                let drop_n = rule.backtrack_tokens.min(prose_avail);
                if drop_n == 0 {
                    continue;
                }
                let new_len = stream.len() - drop_n;
                stream.truncate(new_len);
                if !rule.replacement_token.is_empty() {
                    stream.push(rule.replacement_token.clone());
                }
                self.backtracks_triggered += 1;
                return true;
            }
        }
        false
    }
}

// ============================================================================
// 2b. Thinking-Budget Cutoff, `/no_think` Guard & N-Gram Loop Breaker
// ============================================================================

/// Default thinking-budget ratio (`0.70` of `max_tokens`, configurable in `[0.65, 0.75]`).
pub const DEFAULT_THINK_BUDGET_RATIO: f32 = 0.70;
pub const MIN_THINK_BUDGET_RATIO: f32 = 0.65;
pub const MAX_THINK_BUDGET_RATIO: f32 = 0.75;

/// Action returned by `ThinkingBudgetGuard::observe_token`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ThinkingAction {
    /// Emit token normally.
    Continue,
    /// Thinking budget exhausted inside `<think>` — close immediately with `</think>` so the
    /// remaining ~30% token budget produces a complete final answer instead of a blank reply.
    ForceCloseThink,
    /// `/no_think` mode active — suppress `<think>` emission completely (`0` thinking tokens).
    SuppressThink,
}

/// Deterministic thinking-budget and `/no_think` sampler guard.
#[derive(Clone, Debug)]
pub struct ThinkingBudgetGuard {
    max_tokens: usize,
    think_ratio: f32,
    no_think: bool,
    in_think: bool,
    think_closed: bool,
    think_tokens_emitted: usize,
    total_tokens_emitted: usize,
    forced_close_triggered: bool,
}

impl ThinkingBudgetGuard {
    /// Create a guard with the default `0.70` thinking-budget ratio.
    pub fn new(max_tokens: usize, no_think: bool) -> Self {
        Self::with_ratio(max_tokens, DEFAULT_THINK_BUDGET_RATIO, no_think)
    }

    /// Create a guard with a custom ratio clamped safely to `[0.65, 0.75]`.
    pub fn with_ratio(max_tokens: usize, think_ratio: f32, no_think: bool) -> Self {
        let clamped = if think_ratio.is_finite() {
            think_ratio.clamp(MIN_THINK_BUDGET_RATIO, MAX_THINK_BUDGET_RATIO)
        } else {
            DEFAULT_THINK_BUDGET_RATIO
        };
        Self {
            max_tokens,
            think_ratio: clamped,
            no_think,
            in_think: false,
            think_closed: no_think,
            think_tokens_emitted: 0,
            total_tokens_emitted: 0,
            forced_close_triggered: false,
        }
    }

    /// Detect whether user text contains an explicit `/no_think` directive.
    pub fn has_no_think_directive(text: &str) -> bool {
        for tok in text.split_whitespace() {
            if tok.eq_ignore_ascii_case("/no_think") {
                return true;
            }
        }
        false
    }

    /// Strip `/no_think` directive tokens cleanly from user prompt text.
    pub fn strip_no_think_directive(text: &str) -> String {
        let mut out = String::with_capacity(text.len());
        for tok in text.split_whitespace() {
            if tok.eq_ignore_ascii_case("/no_think") {
                continue;
            }
            if !out.is_empty() {
                out.push(' ');
            }
            out.push_str(tok);
        }
        out
    }

    /// Maximum tokens permitted inside `<think>...</think>` (`0` when `/no_think` is enabled).
    #[inline]
    pub fn think_token_budget(&self) -> usize {
        if self.no_think || self.max_tokens <= 1 {
            return 0;
        }
        let budget = ((self.max_tokens as f32) * self.think_ratio).floor() as usize;
        budget.max(1).min(self.max_tokens.saturating_sub(1))
    }

    #[inline]
    pub fn think_ratio(&self) -> f32 {
        self.think_ratio
    }

    #[inline]
    pub fn is_no_think(&self) -> bool {
        self.no_think
    }

    #[inline]
    pub fn is_in_think(&self) -> bool {
        self.in_think
    }

    #[inline]
    pub fn think_tokens_emitted(&self) -> usize {
        self.think_tokens_emitted
    }

    #[inline]
    pub fn total_tokens_emitted(&self) -> usize {
        self.total_tokens_emitted
    }

    #[inline]
    pub fn forced_close_triggered(&self) -> bool {
        self.forced_close_triggered
    }

    /// Observe a generated token piece and decide whether to continue, suppress `<think>`,
    /// or force-close `</think>` upon hitting the thinking-budget cutoff.
    pub fn observe_token(&mut self, piece: &str) -> ThinkingAction {
        if self.no_think {
            if piece.contains("<think>") || piece.contains("</think>") {
                return ThinkingAction::SuppressThink;
            }
            self.total_tokens_emitted += 1;
            return ThinkingAction::Continue;
        }

        let opens = piece.contains("<think>");
        let closes = piece.contains("</think>");

        if opens && !self.think_closed {
            self.in_think = true;
            if closes {
                self.in_think = false;
                self.think_closed = true;
            }
            self.total_tokens_emitted += 1;
            return ThinkingAction::Continue;
        }

        if closes && self.in_think {
            self.in_think = false;
            self.think_closed = true;
            self.total_tokens_emitted += 1;
            return ThinkingAction::Continue;
        }

        self.total_tokens_emitted += 1;
        if self.in_think && !self.think_closed {
            self.think_tokens_emitted += 1;
            if self.think_tokens_emitted >= self.think_token_budget() {
                self.in_think = false;
                self.think_closed = true;
                self.forced_close_triggered = true;
                return ThinkingAction::ForceCloseThink;
            }
        }
        ThinkingAction::Continue
    }
}

/// Deterministic `n`-gram & short-cycle repetition loop breaker.
///
/// Halts degenerate decoding loops (e.g. `A A A`, `A B A B A B`, or repeated `n`-grams)
/// cleanly with zero infinite loops.
#[derive(Clone, Debug)]
pub struct NgramLoopBreaker {
    ngram_size: usize,
    max_repeats: usize,
    history: Vec<u64>,
    ngram_counts: HashMap<u64, usize>,
    loop_detected: bool,
    detected_period: Option<usize>,
}

impl NgramLoopBreaker {
    /// Construct a loop breaker catching `n`-grams repeated `>= max_repeats` times or
    /// consecutive periodic tail cycles of period `1..=ngram_size` repeated `>= max_repeats` times.
    pub fn new(ngram_size: usize, max_repeats: usize) -> Self {
        Self {
            ngram_size: ngram_size.max(1),
            max_repeats: max_repeats.max(2),
            history: Vec::with_capacity(256),
            ngram_counts: HashMap::new(),
            loop_detected: false,
            detected_period: None,
        }
    }

    /// Default production Apex configuration (`4`-gram, `3` repeats).
    pub fn default_apex() -> Self {
        Self::new(4, 3)
    }

    #[inline]
    pub fn loop_detected(&self) -> bool {
        self.loop_detected
    }

    #[inline]
    pub fn detected_period(&self) -> Option<usize> {
        self.detected_period
    }

    pub fn reset(&mut self) {
        self.history.clear();
        self.ngram_counts.clear();
        self.loop_detected = false;
        self.detected_period = None;
    }

    #[inline]
    fn fnv1a_piece(piece: &str) -> u64 {
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        for b in piece.trim().bytes() {
            h ^= b.to_ascii_lowercase() as u64;
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
        h
    }

    #[inline]
    fn hash_slice(xs: &[u64]) -> u64 {
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        for &x in xs {
            h ^= x;
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
        h
    }

    fn push_symbol(&mut self, sym: u64) -> bool {
        self.history.push(sym);
        let len = self.history.len();

        // 1. Check consecutive periodic tail cycles of period p in 1..=ngram_size
        let max_p = self.ngram_size.min(len / self.max_repeats);
        for p in 1..=max_p {
            let needed = p * self.max_repeats;
            if len < needed {
                continue;
            }
            let base = len - needed;
            let mut all_match = true;
            for rep in 1..self.max_repeats {
                let s0 = &self.history[base..base + p];
                let sr = &self.history[base + rep * p..base + (rep + 1) * p];
                if s0 != sr {
                    all_match = false;
                    break;
                }
            }
            if all_match {
                self.loop_detected = true;
                self.detected_period = Some(p);
                return true;
            }
        }

        // 2. Check exact trailing n-gram frequency across the stream
        if len >= self.ngram_size {
            let ng_hash = Self::hash_slice(&self.history[len - self.ngram_size..len]);
            let count = self.ngram_counts.entry(ng_hash).or_insert(0);
            *count += 1;
            if *count >= self.max_repeats {
                self.loop_detected = true;
                self.detected_period = Some(self.ngram_size);
                return true;
            }
        }

        false
    }

    /// Observe a discrete token ID. Returns `true` if a repetition loop is detected.
    #[inline]
    pub fn push_token_id(&mut self, token_id: usize) -> bool {
        self.push_symbol((token_id as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0xA5A5_5A5A)
    }

    /// Observe a text piece. Returns `true` if a repetition loop is detected.
    #[inline]
    pub fn push_piece(&mut self, piece: &str) -> bool {
        if piece.trim().is_empty() {
            return self.loop_detected;
        }
        let h = Self::fnv1a_piece(piece);
        self.push_symbol(h)
    }
}

// ============================================================================
// 3. Kv4RlBlock (IEEE-754 FP16 Scales + AVX2 Quantize/Dequant/Attn/ValueAccum)
// ============================================================================

/// Sink + recent-window INT8 protected, bulk nibble-packed INT4 KV cache (`KV4-RL`)
/// with compact 2-byte IEEE-754 binary16 scales (`scales_f16`) in RAM.
#[derive(Clone, Debug)]
pub struct Kv4RlBlock {
    pub seq_len: usize,
    pub dim: usize,
    pub sink_tokens: usize,
    pub recent_tokens: usize,
    /// Optional context ceiling (`0` = unbounded). When `seq_len > max_context_len`,
    /// `push_kv_sliding` / `evict_sliding_window` preserve `0..sink_tokens` and evict
    /// the oldest bulk INT4 entries while keeping `recent_tokens` intact in INT8.
    pub max_context_len: usize,
    /// Cumulative number of bulk/stale KV entries evicted via sliding window.
    pub total_evicted: usize,
    target_sink_tokens: usize,
    target_recent_tokens: usize,
    /// Per-token symmetric scale stored as true 2-byte IEEE-754 binary16 (`u16`).
    pub scales_f16: Vec<u16>,
    /// INT8 rows for `[0..sink_tokens]` and `[seq_len - recent_tokens .. seq_len]`.
    pub protected_i8: Vec<i8>,
    /// Nibble-packed signed 4-bit (`[-7, +7]` biased by `+8` into `0..=15`) rows for bulk middle tokens.
    pub bulk_u4_packed: Vec<u8>,
}

impl Kv4RlBlock {
    /// Decode per-token FP16 scale at position `t`.
    #[inline]
    pub fn scale_at(&self, t: usize) -> f32 {
        f16_to_f32(self.scales_f16[t])
    }

    /// Compress a `(seq_len, dim)` FP32 KV matrix using sink+recent INT8 + bulk INT4 packing
    /// and IEEE-754 binary16 scales (AVX2-accelerated when `dim % 16 == 0`).
    pub fn quantize(
        kv: &[f32],
        seq_len: usize,
        dim: usize,
        sink_tokens: usize,
        recent_tokens: usize,
    ) -> Self {
        assert_eq!(kv.len(), seq_len * dim, "Kv4RlBlock shape mismatch");
        assert_eq!(dim % 2, 0, "Kv4RlBlock dim must be even for nibble packing");
        let sink = sink_tokens.min(seq_len);
        let recent = recent_tokens.min(seq_len.saturating_sub(sink));
        let bulk_start = sink;
        let bulk_end = seq_len.saturating_sub(recent);
        let protected_rows = sink + recent;
        let bulk_rows = bulk_end.saturating_sub(bulk_start);

        #[cfg(target_arch = "x86_64")]
        {
            if dim % 16 == 0 && is_x86_feature_detected!("avx2") {
                let mut scales_f16 = vec![0u16; seq_len];
                let mut protected_i8 = vec![0i8; protected_rows * dim];
                let mut bulk_u4_packed = vec![0u8; bulk_rows * (dim / 2)];
                unsafe {
                    kv4_quantize_avx2(
                        kv,
                        seq_len,
                        dim,
                        bulk_start,
                        bulk_end,
                        &mut protected_i8,
                        &mut bulk_u4_packed,
                        &mut scales_f16,
                    );
                }
                return Self {
                    seq_len,
                    dim,
                    sink_tokens: sink,
                    recent_tokens: recent,
                    max_context_len: 0,
                    total_evicted: 0,
                    target_sink_tokens: sink_tokens,
                    target_recent_tokens: recent_tokens,
                    scales_f16,
                    protected_i8,
                    bulk_u4_packed,
                };
            }
        }

        let mut scales_f16 = Vec::with_capacity(seq_len);
        let mut protected_i8 = Vec::with_capacity(protected_rows * dim);
        let mut bulk_u4_packed = Vec::with_capacity(bulk_rows * (dim / 2));

        for t in 0..seq_len {
            let row = &kv[t * dim..(t + 1) * dim];
            let mut max_abs = 0.0f32;
            for &v in row {
                let a = v.abs();
                if a > max_abs {
                    max_abs = a;
                }
            }
            let is_protected = t < bulk_start || t >= bulk_end;
            if is_protected {
                let s = (max_abs / 127.0).max(1e-6);
                let s_h = f32_to_f16_ties_even(s);
                scales_f16.push(s_h);
                let inv = 1.0 / f16_to_f32(s_h).max(1e-7);
                for &v in row {
                    let q = (v * inv).round().clamp(-127.0, 127.0) as i8;
                    protected_i8.push(q);
                }
            } else {
                let s = (max_abs / 7.0).max(1e-6);
                let s_h = f32_to_f16_ties_even(s);
                scales_f16.push(s_h);
                let inv = 1.0 / f16_to_f32(s_h).max(1e-7);
                let mut j = 0;
                while j < dim {
                    let q0 = ((row[j] * inv).round().clamp(-7.0, 7.0) as i32 + 8) as u8;
                    let q1 = ((row[j + 1] * inv).round().clamp(-7.0, 7.0) as i32 + 8) as u8;
                    bulk_u4_packed.push((q0 & 0x0F) | ((q1 & 0x0F) << 4));
                    j += 2;
                }
            }
        }

        Self {
            seq_len,
            dim,
            sink_tokens: sink,
            recent_tokens: recent,
            max_context_len: 0,
            total_evicted: 0,
            target_sink_tokens: sink_tokens,
            target_recent_tokens: recent_tokens,
            scales_f16,
            protected_i8,
            bulk_u4_packed,
        }
    }

    /// Reconstruct approximate `(seq_len, dim)` FP32 KV matrix (AVX2-accelerated when `dim % 16 == 0`).
    pub fn dequantize(&self) -> Vec<f32> {
        let mut out = vec![0.0f32; self.seq_len * self.dim];
        let bulk_start = self.sink_tokens;
        let bulk_end = self.seq_len.saturating_sub(self.recent_tokens);

        #[cfg(target_arch = "x86_64")]
        {
            if self.dim % 16 == 0 && is_x86_feature_detected!("avx2") {
                unsafe {
                    kv4_dequantize_avx2(self, bulk_start, bulk_end, &mut out);
                }
                return out;
            }
        }

        let mut prot_row_idx = 0usize;
        let mut bulk_row_idx = 0usize;
        let half_dim = self.dim / 2;

        for t in 0..self.seq_len {
            let s = self.scale_at(t);
            let dst = &mut out[t * self.dim..(t + 1) * self.dim];
            if t < bulk_start || t >= bulk_end {
                let src = &self.protected_i8[prot_row_idx * self.dim..(prot_row_idx + 1) * self.dim];
                for j in 0..self.dim {
                    dst[j] = (src[j] as f32) * s;
                }
                prot_row_idx += 1;
            } else {
                let src = &self.bulk_u4_packed[bulk_row_idx * half_dim..(bulk_row_idx + 1) * half_dim];
                for p in 0..half_dim {
                    let byte = src[p];
                    let q0 = ((byte & 0x0F) as i32) - 8;
                    let q1 = (((byte >> 4) & 0x0F) as i32) - 8;
                    dst[2 * p] = (q0 as f32) * s;
                    dst[2 * p + 1] = (q1 as f32) * s;
                }
                bulk_row_idx += 1;
            }
        }
        out
    }

    /// Direct SIMD INT4/INT8 x INT8 attention score dot-product:
    /// `scores_out[t] = dot(q, K[t]) * inv_sqrt_d` for `t in 0..seq_len`,
    /// with ZERO FP32 dequantization of the KV cache.
    pub fn attention_scores_i8_avx2(&self, q: &[f32], inv_sqrt_d: f32, scores_out: &mut [f32]) {
        assert_eq!(q.len(), self.dim, "query dim mismatch");
        assert_eq!(scores_out.len(), self.seq_len, "scores_out len mismatch");
        if self.seq_len == 0 {
            return;
        }

        #[cfg(target_arch = "x86_64")]
        {
            if is_x86_feature_detected!("avx2") {
                if self.dim == 128 {
                    unsafe {
                        kv4_attention_scores_i8_d128_avx2(self, q, inv_sqrt_d, scores_out);
                    }
                    return;
                } else if self.dim % 32 == 0 {
                    unsafe {
                        kv4_attention_scores_i8_generic_avx2(self, q, inv_sqrt_d, scores_out);
                    }
                    return;
                }
            }
        }

        self.attention_scores_i8_scalar(q, inv_sqrt_d, scores_out);
    }

    fn attention_scores_i8_scalar(&self, q: &[f32], inv_sqrt_d: f32, scores_out: &mut [f32]) {
        let d = self.dim;
        let half_d = d / 2;
        let mut q_amax = 0.0f32;
        for &v in q {
            let a = v.abs();
            if a > q_amax {
                q_amax = a;
            }
        }
        let q_scale = (q_amax / 127.0).max(1e-12);
        let q_inv = 1.0 / q_scale;
        let mut q_i8 = vec![0i8; d];
        for i in 0..d {
            q_i8[i] = (q[i] * q_inv).round().clamp(-127.0, 127.0) as i8;
        }
        let q_factor = q_scale * inv_sqrt_d;
        let bulk_start = self.sink_tokens;
        let bulk_end = self.seq_len.saturating_sub(self.recent_tokens);

        let mut prot_idx = 0usize;
        let mut bulk_idx = 0usize;
        for t in 0..self.seq_len {
            let k_scale = self.scale_at(t);
            let dot_i32 = if t < bulk_start || t >= bulk_end {
                let row = &self.protected_i8[prot_idx * d..(prot_idx + 1) * d];
                prot_idx += 1;
                let mut acc = 0i32;
                for i in 0..d {
                    acc += (row[i] as i32) * (q_i8[i] as i32);
                }
                acc
            } else {
                let row = &self.bulk_u4_packed[bulk_idx * half_d..(bulk_idx + 1) * half_d];
                bulk_idx += 1;
                let mut acc = 0i32;
                for p in 0..half_d {
                    let b = row[p];
                    let k0 = ((b & 0x0F) as i32) - 8;
                    let k1 = (((b >> 4) & 0x0F) as i32) - 8;
                    acc += k0 * (q_i8[2 * p] as i32) + k1 * (q_i8[2 * p + 1] as i32);
                }
                acc
            };
            scores_out[t] = (dot_i32 as f32) * (k_scale * q_factor);
        }
    }

    /// Direct SIMD weighted value accumulation:
    /// `out[j] = sum_{t=0..seq_len} probs[t] * V[t, j]` directly from packed INT8/INT4 storage,
    /// avoiding full FP32 dequantization buffers.
    pub fn weighted_value_accum_avx2(&self, probs: &[f32], out: &mut [f32]) {
        assert_eq!(probs.len(), self.seq_len, "probs len mismatch");
        assert_eq!(out.len(), self.dim, "out dim mismatch");
        for v in out.iter_mut() {
            *v = 0.0;
        }
        if self.seq_len == 0 {
            return;
        }

        #[cfg(target_arch = "x86_64")]
        {
            if self.dim % 16 == 0
                && is_x86_feature_detected!("avx2")
                && is_x86_feature_detected!("fma")
            {
                unsafe {
                    kv4_weighted_value_accum_avx2_inner(self, probs, out);
                }
                return;
            }
        }

        let d = self.dim;
        let half_d = d / 2;
        let bulk_start = self.sink_tokens;
        let bulk_end = self.seq_len.saturating_sub(self.recent_tokens);
        let mut prot_idx = 0usize;
        let mut bulk_idx = 0usize;
        for t in 0..self.seq_len {
            let p = probs[t];
            if t < bulk_start || t >= bulk_end {
                if p != 0.0 {
                    let w = p * self.scale_at(t);
                    let row = &self.protected_i8[prot_idx * d..(prot_idx + 1) * d];
                    for j in 0..d {
                        out[j] += (row[j] as f32) * w;
                    }
                }
                prot_idx += 1;
            } else {
                if p != 0.0 {
                    let w = p * self.scale_at(t);
                    let row = &self.bulk_u4_packed[bulk_idx * half_d..(bulk_idx + 1) * half_d];
                    for k in 0..half_d {
                        let byte = row[k];
                        let q0 = ((byte & 0x0F) as i32) - 8;
                        let q1 = (((byte >> 4) & 0x0F) as i32) - 8;
                        out[2 * k] += (q0 as f32) * w;
                        out[2 * k + 1] += (q1 as f32) * w;
                    }
                }
                bulk_idx += 1;
            }
        }
    }

    /// Exact compressed payload bytes in RAM (INT8 protected + packed INT4 bulk + IEEE-754 FP16 scales).
    #[inline]
    pub fn compressed_bytes(&self) -> usize {
        self.protected_i8.len() + self.bulk_u4_packed.len() + self.scales_f16.len() * 2
    }

    /// Exact RAM footprint alias matching `compressed_bytes()`.
    #[inline]
    pub fn actual_ram_bytes(&self) -> usize {
        self.compressed_bytes()
    }

    /// Compression ratio relative to BF16/FP16 (`seq_len * dim * 2` bytes).
    #[inline]
    pub fn compression_vs_bf16(&self) -> f32 {
        let bf16_bytes = (self.seq_len * self.dim * 2) as f32;
        bf16_bytes / (self.compressed_bytes().max(1) as f32)
    }

    /// Construct an empty sliding-window `Kv4RlBlock` with bounded `max_context_len`.
    pub fn new_sliding(
        dim: usize,
        sink_tokens: usize,
        recent_tokens: usize,
        max_context_len: usize,
    ) -> Self {
        assert!(dim > 0 && dim % 2 == 0, "Kv4RlBlock dim must be positive and even");
        let cap_prot = sink_tokens.saturating_add(recent_tokens);
        let cap_bulk = max_context_len.saturating_sub(cap_prot);
        Self {
            seq_len: 0,
            dim,
            sink_tokens: 0,
            recent_tokens: 0,
            max_context_len,
            total_evicted: 0,
            target_sink_tokens: sink_tokens,
            target_recent_tokens: recent_tokens,
            scales_f16: Vec::with_capacity(max_context_len.min(4096)),
            protected_i8: Vec::with_capacity(cap_prot.saturating_mul(dim)),
            bulk_u4_packed: Vec::with_capacity(cap_bulk.min(4096).saturating_mul(dim / 2)),
        }
    }

    /// Configure a maximum context ceiling on an existing `Kv4RlBlock` and evict immediately if needed.
    pub fn with_max_context_len(mut self, max_context_len: usize) -> Self {
        self.max_context_len = max_context_len;
        if max_context_len > 0 && self.seq_len > max_context_len {
            self.evict_sliding_window(max_context_len);
        }
        self
    }

    /// Evict oldest bulk entries beyond `max_len` while preserving `0..sink_tokens` verbatim
    /// and keeping `recent_tokens` intact in INT8. Returns the number of evicted tokens.
    pub fn evict_sliding_window(&mut self, max_len: usize) -> usize {
        if max_len == 0 || self.seq_len <= max_len {
            return 0;
        }
        let d = self.dim;
        let half_d = d / 2;
        let protected_floor = self.sink_tokens;
        let target_len = max_len.max(protected_floor);
        let excess = self.seq_len.saturating_sub(target_len);
        if excess == 0 {
            return 0;
        }

        let bulk_rows = self
            .seq_len
            .saturating_sub(self.sink_tokens)
            .saturating_sub(self.recent_tokens);
        let drop_bulk = excess.min(bulk_rows);
        if drop_bulk > 0 {
            self.bulk_u4_packed.drain(0..drop_bulk * half_d);
            self.scales_f16
                .drain(self.sink_tokens..self.sink_tokens + drop_bulk);
            self.seq_len -= drop_bulk;
            self.total_evicted += drop_bulk;
        }

        // If max_len is tighter than sink + recent, trim oldest recent rows after draining bulk
        // while still strictly preserving `0..sink_tokens`.
        let rem_excess = self.seq_len.saturating_sub(target_len);
        let drop_recent = rem_excess.min(self.recent_tokens);
        if drop_recent > 0 {
            let start_i8 = self.sink_tokens * d;
            let end_i8 = (self.sink_tokens + drop_recent) * d;
            self.protected_i8.drain(start_i8..end_i8);
            self.scales_f16
                .drain(self.sink_tokens..self.sink_tokens + drop_recent);
            self.recent_tokens -= drop_recent;
            self.seq_len -= drop_recent;
            self.total_evicted += drop_recent;
        }

        drop_bulk + drop_recent
    }

    /// Incrementally append one FP32 KV token row (`len == dim`) using sink+recent INT8 + bulk INT4
    /// layout, automatically evicting the oldest bulk entries if `max_context_len` is exceeded.
    /// Returns the number of evicted tokens (`0` when below ceiling).
    pub fn push_kv_sliding(&mut self, row: &[f32]) -> usize {
        assert_eq!(row.len(), self.dim, "Kv4RlBlock::push_kv_sliding dim mismatch");
        let d = self.dim;
        let half_d = d / 2;

        let mut max_abs = 0.0f32;
        for &v in row {
            let a = v.abs();
            if a > max_abs {
                max_abs = a;
            }
        }

        if self.sink_tokens < self.target_sink_tokens {
            // Still populating protected attention sinks [0..target_sink_tokens]
            let s = (max_abs / 127.0).max(1e-6);
            let s_h = f32_to_f16_ties_even(s);
            let inv = 1.0 / f16_to_f32(s_h).max(1e-7);
            self.scales_f16.push(s_h);
            for &v in row {
                self.protected_i8
                    .push((v * inv).round().clamp(-127.0, 127.0) as i8);
            }
            self.sink_tokens += 1;
            self.seq_len += 1;
        } else if self.target_recent_tokens == 0 {
            // No recent INT8 window configured: pack directly into bulk INT4
            let s = (max_abs / 7.0).max(1e-6);
            let s_h = f32_to_f16_ties_even(s);
            let inv = 1.0 / f16_to_f32(s_h).max(1e-7);
            self.scales_f16.push(s_h);
            let mut j = 0usize;
            while j < d {
                let q0 = ((row[j] * inv).round().clamp(-7.0, 7.0) as i32 + 8) as u8;
                let q1 = ((row[j + 1] * inv).round().clamp(-7.0, 7.0) as i32 + 8) as u8;
                self.bulk_u4_packed.push((q0 & 0x0F) | ((q1 & 0x0F) << 4));
                j += 2;
            }
            self.seq_len += 1;
        } else if self.recent_tokens < self.target_recent_tokens {
            // Still filling recent INT8 window
            let s = (max_abs / 127.0).max(1e-6);
            let s_h = f32_to_f16_ties_even(s);
            let inv = 1.0 / f16_to_f32(s_h).max(1e-7);
            self.scales_f16.push(s_h);
            for &v in row {
                self.protected_i8
                    .push((v * inv).round().clamp(-127.0, 127.0) as i8);
            }
            self.recent_tokens += 1;
            self.seq_len += 1;
        } else {
            // Graduate oldest recent INT8 row into bulk INT4, shift recent window, write new INT8 row
            let grad_seq_pos = self.seq_len - self.recent_tokens;
            let grad_scale = self.scale_at(grad_seq_pos);
            let prot_recent_start = self.sink_tokens * d;
            let mut grad_max_abs = 0.0f32;
            for j in 0..d {
                let val = (self.protected_i8[prot_recent_start + j] as f32) * grad_scale;
                let a = val.abs();
                if a > grad_max_abs {
                    grad_max_abs = a;
                }
            }
            let s4 = (grad_max_abs / 7.0).max(1e-6);
            let s4_h = f32_to_f16_ties_even(s4);
            let inv4 = 1.0 / f16_to_f32(s4_h).max(1e-7);
            self.bulk_u4_packed.reserve(half_d);
            let mut j = 0usize;
            while j < d {
                let v0 = (self.protected_i8[prot_recent_start + j] as f32) * grad_scale;
                let v1 = (self.protected_i8[prot_recent_start + j + 1] as f32) * grad_scale;
                let q0 = ((v0 * inv4).round().clamp(-7.0, 7.0) as i32 + 8) as u8;
                let q1 = ((v1 * inv4).round().clamp(-7.0, 7.0) as i32 + 8) as u8;
                self.bulk_u4_packed.push((q0 & 0x0F) | ((q1 & 0x0F) << 4));
                j += 2;
            }
            self.scales_f16[grad_seq_pos] = s4_h;

            // Shift remaining recent rows left by 1 row in-place (zero allocation)
            let prot_total = self.protected_i8.len();
            if self.recent_tokens > 1 {
                self.protected_i8
                    .copy_within(prot_recent_start + d..prot_total, prot_recent_start);
            }

            // Write new token into the tail recent slot
            let s_new = (max_abs / 127.0).max(1e-6);
            let s_new_h = f32_to_f16_ties_even(s_new);
            let inv_new = 1.0 / f16_to_f32(s_new_h).max(1e-7);
            let tail_off = prot_total - d;
            for j in 0..d {
                self.protected_i8[tail_off + j] =
                    (row[j] * inv_new).round().clamp(-127.0, 127.0) as i8;
            }
            self.scales_f16.push(s_new_h);
            self.seq_len += 1;
        }

        if self.max_context_len > 0 && self.seq_len > self.max_context_len {
            self.evict_sliding_window(self.max_context_len)
        } else {
            0
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn kv4_quantize_avx2(
    kv: &[f32],
    seq_len: usize,
    head_dim: usize,
    bulk_start: usize,
    bulk_end: usize,
    prot_data: &mut [i8],
    bulk_data: &mut [u8],
    scales_f16: &mut [u16],
) {
    use std::arch::x86_64::*;
    let sign_mask = _mm256_set1_ps(-0.0);
    let v_min7 = _mm256_set1_ps(-7.0);
    let v_max7 = _mm256_set1_ps(7.0);
    let v_bias8 = _mm256_set1_ps(8.0);
    let v_min127 = _mm256_set1_ps(-127.0);
    let v_max127 = _mm256_set1_ps(127.0);
    let mask_lo = _mm_set1_epi16(0x00FF);

    let mut prot_idx = 0usize;
    let mut bulk_idx = 0usize;

    for t in 0..seq_len {
        let row = kv.as_ptr().add(t * head_dim);
        let mut vmax = _mm256_setzero_ps();
        let mut d = 0usize;
        while d < head_dim {
            let x0 = _mm256_andnot_ps(sign_mask, _mm256_loadu_ps(row.add(d)));
            let x1 = _mm256_andnot_ps(sign_mask, _mm256_loadu_ps(row.add(d + 8)));
            vmax = _mm256_max_ps(vmax, _mm256_max_ps(x0, x1));
            d += 16;
        }
        let hi = _mm256_extractf128_ps(vmax, 1);
        let lo = _mm256_castps256_ps128(vmax);
        let m = _mm_max_ps(lo, hi);
        let m = _mm_max_ps(m, _mm_movehl_ps(m, m));
        let m = _mm_max_ss(m, _mm_shuffle_ps(m, m, 0x55));
        let amax = _mm_cvtss_f32(m);

        if t < bulk_start || t >= bulk_end {
            let scale = (amax / 127.0).max(1e-6);
            let s_h = f32_to_f16_ties_even(scale);
            scales_f16[t] = s_h;
            let inv = _mm256_set1_ps(1.0 / f16_to_f32(s_h).max(1e-7));
            let dst = prot_data.as_mut_ptr().add(prot_idx * head_dim);
            prot_idx += 1;
            let mut d = 0usize;
            while d < head_dim {
                let f0 = _mm256_min_ps(
                    v_max127,
                    _mm256_max_ps(v_min127, _mm256_mul_ps(_mm256_loadu_ps(row.add(d)), inv)),
                );
                let f1 = _mm256_min_ps(
                    v_max127,
                    _mm256_max_ps(v_min127, _mm256_mul_ps(_mm256_loadu_ps(row.add(d + 8)), inv)),
                );
                let i0 = _mm256_cvtps_epi32(f0);
                let i1 = _mm256_cvtps_epi32(f1);
                let p16 = _mm256_permute4x64_epi64(_mm256_packs_epi32(i0, i1), 0xD8);
                let p8 = _mm_packs_epi16(
                    _mm256_castsi256_si128(p16),
                    _mm256_extracti128_si256(p16, 1),
                );
                _mm_storeu_si128(dst.add(d) as *mut __m128i, p8);
                d += 16;
            }
        } else {
            let scale = (amax / 7.0).max(1e-6);
            let s_h = f32_to_f16_ties_even(scale);
            scales_f16[t] = s_h;
            let inv = _mm256_set1_ps(1.0 / f16_to_f32(s_h).max(1e-7));
            let dst = bulk_data.as_mut_ptr().add(bulk_idx * (head_dim / 2));
            bulk_idx += 1;
            let mut d = 0usize;
            while d < head_dim {
                let f0 = _mm256_add_ps(
                    _mm256_min_ps(
                        v_max7,
                        _mm256_max_ps(v_min7, _mm256_mul_ps(_mm256_loadu_ps(row.add(d)), inv)),
                    ),
                    v_bias8,
                );
                let f1 = _mm256_add_ps(
                    _mm256_min_ps(
                        v_max7,
                        _mm256_max_ps(v_min7, _mm256_mul_ps(_mm256_loadu_ps(row.add(d + 8)), inv)),
                    ),
                    v_bias8,
                );
                let i0 = _mm256_cvtps_epi32(f0);
                let i1 = _mm256_cvtps_epi32(f1);
                let p16 = _mm256_permute4x64_epi64(_mm256_packs_epi32(i0, i1), 0xD8);
                let p8 = _mm_packus_epi16(
                    _mm256_castsi256_si128(p16),
                    _mm256_extracti128_si256(p16, 1),
                );
                let evens = _mm_and_si128(p8, mask_lo);
                let odds = _mm_srli_epi16(p8, 8);
                let packed16 = _mm_or_si128(evens, _mm_slli_epi16(odds, 4));
                let packed8 = _mm_packus_epi16(packed16, _mm_setzero_si128());
                let val64 = _mm_cvtsi128_si64(packed8) as u64;
                std::ptr::write_unaligned(dst.add(d / 2) as *mut u64, val64);
                d += 16;
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn kv4_dequantize_avx2(
    block: &Kv4RlBlock,
    bulk_start: usize,
    bulk_end: usize,
    out: &mut [f32],
) {
    use std::arch::x86_64::*;
    let d = block.dim;
    let half_d = d / 2;
    let mask_0f = _mm_set1_epi8(0x0F);
    let bias8 = _mm_set1_epi8(8);

    let mut prot_idx = 0usize;
    let mut bulk_idx = 0usize;

    for t in 0..block.seq_len {
        let vs = _mm256_set1_ps(f16_to_f32(block.scales_f16[t]));
        let dst = out.as_mut_ptr().add(t * d);
        if t < bulk_start || t >= bulk_end {
            let src = block.protected_i8.as_ptr().add(prot_idx * d);
            prot_idx += 1;
            let mut j = 0usize;
            while j < d {
                let raw16 = _mm_loadu_si128(src.add(j) as *const __m128i);
                let f0 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(raw16)), vs);
                let hi8 = _mm_srli_si128(raw16, 8);
                let f1 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi8)), vs);
                _mm256_storeu_ps(dst.add(j), f0);
                _mm256_storeu_ps(dst.add(j + 8), f1);
                j += 16;
            }
        } else {
            let src = block.bulk_u4_packed.as_ptr().add(bulk_idx * half_d);
            bulk_idx += 1;
            let mut j = 0usize;
            while j < d {
                let packed8 = _mm_loadl_epi64(src.add(j / 2) as *const __m128i);
                let lo = _mm_and_si128(packed8, mask_0f);
                let hi = _mm_and_si128(_mm_srli_epi16(packed8, 4), mask_0f);
                let nibs16 = _mm_sub_epi8(_mm_unpacklo_epi8(lo, hi), bias8);
                let f0 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(nibs16)), vs);
                let hi8 = _mm_srli_si128(nibs16, 8);
                let f1 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi8)), vs);
                _mm256_storeu_ps(dst.add(j), f0);
                _mm256_storeu_ps(dst.add(j + 8), f1);
                j += 16;
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn kv4_attention_scores_i8_d128_avx2(
    block: &Kv4RlBlock,
    q: &[f32],
    inv_sqrt_d: f32,
    scores_out: &mut [f32],
) {
    use std::arch::x86_64::*;
    let mut q_i8 = [0i8; 128];
    let mut q_even = [0i8; 64];
    let mut q_odd = [0i8; 64];

    let mut q_amax = 0.0f32;
    for i in 0..128 {
        let a = q[i].abs();
        if a > q_amax {
            q_amax = a;
        }
    }
    let q_scale = (q_amax / 127.0).max(1e-12);
    let q_inv = 1.0 / q_scale;
    let mut q_sum_i32 = 0i32;
    for i in 0..128 {
        let v = (q[i] * q_inv).round().clamp(-127.0, 127.0) as i8;
        q_i8[i] = v;
        q_sum_i32 += v as i32;
        if (i & 1) == 0 {
            q_even[i >> 1] = v;
        } else {
            q_odd[i >> 1] = v;
        }
    }

    let q_bias_8 = 8 * q_sum_i32;
    let q_factor = q_scale * inv_sqrt_d;
    let mask_0f = _mm256_set1_epi8(0x0F);
    let ones_i16 = _mm256_set1_epi16(1);

    let qe0 = _mm256_loadu_si256(q_even.as_ptr() as *const __m256i);
    let qe1 = _mm256_loadu_si256(q_even.as_ptr().add(32) as *const __m256i);
    let qo0 = _mm256_loadu_si256(q_odd.as_ptr() as *const __m256i);
    let qo1 = _mm256_loadu_si256(q_odd.as_ptr().add(32) as *const __m256i);

    let hsum_epi32 = |v: __m256i| -> i32 {
        let hi = _mm256_extracti128_si256(v, 1);
        let lo = _mm256_castsi256_si128(v);
        let s = _mm_add_epi32(lo, hi);
        let s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0x4E));
        let s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0xB1));
        _mm_cvtsi128_si32(s)
    };

    // Exact signed i8 x i8 -> i32 helper (overflow-free, zero i16 saturation).
    let dot_i8_128 = |kp: *const i8| -> i32 {
        let mut acc0 = _mm256_setzero_si256();
        let mut acc1 = _mm256_setzero_si256();
        let qp = q_i8.as_ptr();
        let mut j = 0usize;
        while j < 128 {
            let k0 = _mm256_cvtepi8_epi16(_mm_loadu_si128(kp.add(j) as *const __m128i));
            let q0 = _mm256_cvtepi8_epi16(_mm_loadu_si128(qp.add(j) as *const __m128i));
            let k1 = _mm256_cvtepi8_epi16(_mm_loadu_si128(kp.add(j + 16) as *const __m128i));
            let q1 = _mm256_cvtepi8_epi16(_mm_loadu_si128(qp.add(j + 16) as *const __m128i));
            acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(k0, q0));
            acc1 = _mm256_add_epi32(acc1, _mm256_madd_epi16(k1, q1));
            j += 32;
        }
        hsum_epi32(_mm256_add_epi32(acc0, acc1))
    };

    let bulk_start = block.sink_tokens;
    let bulk_end = block.seq_len.saturating_sub(block.recent_tokens);

    // 1. Sink protected tokens [0..bulk_start] (exact overflow-free i8 x i8 -> i32)
    for t in 0..bulk_start {
        let k_scale = f16_to_f32(block.scales_f16[t]);
        let kp = block.protected_i8.as_ptr().add(t * 128);
        scores_out[t] = (dot_i8_128(kp) as f32) * (k_scale * q_factor);
    }

    // 2. Bulk INT4 middle tokens [bulk_start..bulk_end] — branchless, 64B load/token, zero shuffles!
    // Max 4-pair sum = 4 * 2 * 15 * 127 = 15,240 < 32,767 (mathematically saturation-free).
    let mut bp = block.bulk_u4_packed.as_ptr();
    for t in bulk_start..bulk_end {
        let k_scale = f16_to_f32(block.scales_f16[t]);
        let b0 = _mm256_loadu_si256(bp as *const __m256i);
        let b1 = _mm256_loadu_si256(bp.add(32) as *const __m256i);
        bp = bp.add(64);
        let lo0 = _mm256_and_si256(b0, mask_0f);
        let hi0 = _mm256_and_si256(_mm256_srli_epi16(b0, 4), mask_0f);
        let lo1 = _mm256_and_si256(b1, mask_0f);
        let hi1 = _mm256_and_si256(_mm256_srli_epi16(b1, 4), mask_0f);
        let m0 = _mm256_maddubs_epi16(lo0, qe0);
        let m1 = _mm256_maddubs_epi16(hi0, qo0);
        let m2 = _mm256_maddubs_epi16(lo1, qe1);
        let m3 = _mm256_maddubs_epi16(hi1, qo1);
        let acc = _mm256_madd_epi16(
            _mm256_add_epi16(_mm256_add_epi16(m0, m1), _mm256_add_epi16(m2, m3)),
            ones_i16,
        );
        scores_out[t] = ((hsum_epi32(acc) - q_bias_8) as f32) * (k_scale * q_factor);
    }

    // 3. Recent protected tokens [bulk_end..seq_len] (exact overflow-free i8 x i8 -> i32)
    for (idx, t) in (bulk_end..block.seq_len).enumerate() {
        let k_scale = f16_to_f32(block.scales_f16[t]);
        let kp = block.protected_i8.as_ptr().add((bulk_start + idx) * 128);
        scores_out[t] = (dot_i8_128(kp) as f32) * (k_scale * q_factor);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn kv4_attention_scores_i8_generic_avx2(
    block: &Kv4RlBlock,
    q: &[f32],
    inv_sqrt_d: f32,
    scores_out: &mut [f32],
) {
    use std::arch::x86_64::*;
    let d = block.dim;
    let half_d = d / 2;

    let mut q_amax = 0.0f32;
    for &v in q {
        let a = v.abs();
        if a > q_amax {
            q_amax = a;
        }
    }
    let q_scale = (q_amax / 127.0).max(1e-12);
    let q_inv = 1.0 / q_scale;

    let mut q_i8_stack = [0i8; 512];
    let mut q_even_stack = [0i8; 256];
    let mut q_odd_stack = [0i8; 256];
    let mut q_i8_heap: Vec<i8>;
    let mut q_even_heap: Vec<i8>;
    let mut q_odd_heap: Vec<i8>;

    let (q_i8, q_even, q_odd): (&mut [i8], &mut [i8], &mut [i8]) = if d <= 512 {
        (&mut q_i8_stack[..d], &mut q_even_stack[..half_d], &mut q_odd_stack[..half_d])
    } else {
        q_i8_heap = vec![0i8; d];
        q_even_heap = vec![0i8; half_d];
        q_odd_heap = vec![0i8; half_d];
        (&mut q_i8_heap[..], &mut q_even_heap[..], &mut q_odd_heap[..])
    };

    let mut q_sum_i32 = 0i32;
    for i in 0..d {
        let v = (q[i] * q_inv).round().clamp(-127.0, 127.0) as i8;
        q_i8[i] = v;
        q_sum_i32 += v as i32;
        if (i & 1) == 0 {
            q_even[i >> 1] = v;
        } else {
            q_odd[i >> 1] = v;
        }
    }

    let q_bias_8 = 8 * q_sum_i32;
    let q_factor = q_scale * inv_sqrt_d;
    let mask_0f = _mm256_set1_epi8(0x0F);
    let ones_i16 = _mm256_set1_epi16(1);

    let hsum_epi32 = |v: __m256i| -> i32 {
        let hi = _mm256_extracti128_si256(v, 1);
        let lo = _mm256_castsi256_si128(v);
        let s = _mm_add_epi32(lo, hi);
        let s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0x4E));
        let s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0xB1));
        _mm_cvtsi128_si32(s)
    };

    let bulk_start = block.sink_tokens;
    let bulk_end = block.seq_len.saturating_sub(block.recent_tokens);

    let mut prot_idx = 0usize;
    let mut bulk_idx = 0usize;
    for t in 0..block.seq_len {
        let k_scale = f16_to_f32(block.scales_f16[t]);
        if t < bulk_start || t >= bulk_end {
            let kp = block.protected_i8.as_ptr().add(prot_idx * d);
            prot_idx += 1;
            let mut acc = _mm256_setzero_si256();
            let mut j = 0usize;
            while j < d {
                let kv = _mm256_cvtepi8_epi16(_mm_loadu_si128(kp.add(j) as *const __m128i));
                let qv = _mm256_cvtepi8_epi16(_mm_loadu_si128(q_i8.as_ptr().add(j) as *const __m128i));
                acc = _mm256_add_epi32(acc, _mm256_madd_epi16(kv, qv));
                j += 16;
            }
            scores_out[t] = (hsum_epi32(acc) as f32) * (k_scale * q_factor);
        } else {
            let bp = block.bulk_u4_packed.as_ptr().add(bulk_idx * half_d);
            bulk_idx += 1;
            let mut acc = _mm256_setzero_si256();
            let mut j = 0usize;
            while j + 32 <= half_d {
                let bv = _mm256_loadu_si256(bp.add(j) as *const __m256i);
                let lo = _mm256_and_si256(bv, mask_0f);
                let hi = _mm256_and_si256(_mm256_srli_epi16(bv, 4), mask_0f);
                let qe = _mm256_loadu_si256(q_even.as_ptr().add(j) as *const __m256i);
                let qo = _mm256_loadu_si256(q_odd.as_ptr().add(j) as *const __m256i);
                let m = _mm256_add_epi16(_mm256_maddubs_epi16(lo, qe), _mm256_maddubs_epi16(hi, qo));
                acc = _mm256_add_epi32(acc, _mm256_madd_epi16(m, ones_i16));
                j += 32;
            }
            let mut dot = hsum_epi32(acc);
            while j < half_d {
                let b = *bp.add(j);
                let k0 = (b & 0x0F) as i32;
                let k1 = ((b >> 4) & 0x0F) as i32;
                dot += k0 * (q_even[j] as i32) + k1 * (q_odd[j] as i32);
                j += 1;
            }
            scores_out[t] = ((dot - q_bias_8) as f32) * (k_scale * q_factor);
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn kv4_weighted_value_accum_avx2_inner(
    block: &Kv4RlBlock,
    probs: &[f32],
    out: &mut [f32],
) {
    use std::arch::x86_64::*;
    let d = block.dim;
    let half_d = d / 2;
    let bulk_start = block.sink_tokens;
    let bulk_end = block.seq_len.saturating_sub(block.recent_tokens);
    let mask_0f = _mm_set1_epi8(0x0F);
    let bias8 = _mm_set1_epi8(8);
    let out_ptr = out.as_mut_ptr();

    let mut prot_idx = 0usize;
    let mut bulk_idx = 0usize;

    for t in 0..block.seq_len {
        let p = probs[t];
        if t < bulk_start || t >= bulk_end {
            if p != 0.0 {
                let vw = _mm256_set1_ps(p * f16_to_f32(block.scales_f16[t]));
                let src = block.protected_i8.as_ptr().add(prot_idx * d);
                let mut j = 0usize;
                while j < d {
                    let raw16 = _mm_loadu_si128(src.add(j) as *const __m128i);
                    let f0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(raw16));
                    let hi8 = _mm_srli_si128(raw16, 8);
                    let f1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi8));
                    let o0 = _mm256_loadu_ps(out_ptr.add(j));
                    let o1 = _mm256_loadu_ps(out_ptr.add(j + 8));
                    _mm256_storeu_ps(out_ptr.add(j), _mm256_fmadd_ps(f0, vw, o0));
                    _mm256_storeu_ps(out_ptr.add(j + 8), _mm256_fmadd_ps(f1, vw, o1));
                    j += 16;
                }
            }
            prot_idx += 1;
        } else {
            if p != 0.0 {
                let vw = _mm256_set1_ps(p * f16_to_f32(block.scales_f16[t]));
                let src = block.bulk_u4_packed.as_ptr().add(bulk_idx * half_d);
                let mut j = 0usize;
                while j < d {
                    let packed8 = _mm_loadl_epi64(src.add(j / 2) as *const __m128i);
                    let lo = _mm_and_si128(packed8, mask_0f);
                    let hi = _mm_and_si128(_mm_srli_epi16(packed8, 4), mask_0f);
                    let nibs16 = _mm_sub_epi8(_mm_unpacklo_epi8(lo, hi), bias8);
                    let f0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(nibs16));
                    let hi8 = _mm_srli_si128(nibs16, 8);
                    let f1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi8));
                    let o0 = _mm256_loadu_ps(out_ptr.add(j));
                    let o1 = _mm256_loadu_ps(out_ptr.add(j + 8));
                    _mm256_storeu_ps(out_ptr.add(j), _mm256_fmadd_ps(f0, vw, o0));
                    _mm256_storeu_ps(out_ptr.add(j + 8), _mm256_fmadd_ps(f1, vw, o1));
                    j += 16;
                }
            }
            bulk_idx += 1;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lcg_normal(seed: &mut u64) -> f32 {
        // Box-Muller using deterministic LCG (zero external crate deps)
        let mut next_u = || -> f64 {
            *seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let bits = (*seed >> 11) as f64 / ((1u64 << 53) as f64);
            bits.clamp(1e-7, 1.0 - 1e-7)
        };
        let u1 = next_u();
        let u2 = next_u();
        ((-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()) as f32
    }

    fn cosine_sim(a: &[f32], b: &[f32]) -> f64 {
        let mut dot = 0.0f64;
        let mut a2 = 0.0f64;
        let mut b2 = 0.0f64;
        for (&x, &y) in a.iter().zip(b.iter()) {
            let xf = x as f64;
            let yf = y as f64;
            dot += xf * yf;
            a2 += xf * xf;
            b2 += yf * yf;
        }
        dot / (a2.sqrt() * b2.sqrt()).max(1e-12)
    }

    #[test]
    fn test_densesteer_12kb_wire_roundtrip_and_steering_gain() {
        let d = 3072usize;
        let mut seed = 2026u64;
        let raw_dir: Vec<f32> = (0..d).map(|_| lcg_normal(&mut seed)).collect();
        let steer = DenseSteerVec::from_vec(raw_dir);
        assert_eq!(steer.payload_bytes(), 12288);

        let blob = steer.to_bytes();
        assert_eq!(blob.len(), 12296);
        let loaded = DenseSteerVec::from_bytes(&blob).expect("DSTR decode");
        assert_eq!(loaded.dim, d);
        for i in 0..d {
            assert_eq!(steer.vec[i].to_bits(), loaded.vec[i].to_bits());
        }

        // Also test headerless raw FP32 loader (Python dense_steer_v1.bin 12,288 B format)
        let raw_loaded = DenseSteerVec::from_raw_f32_bytes(&blob[8..]).expect("raw f32 decode");
        assert_eq!(raw_loaded.dim, d);
        assert_eq!(raw_loaded.vec, loaded.vec);

        let mut h: Vec<f32> = (0..d).map(|_| lcg_normal(&mut seed) * 0.08).collect();
        let mut h_ref = h.clone();
        let cos_before = loaded.cosine_alignment(&h);
        loaded.apply_inplace(&mut h, 4.0);
        for i in 0..d {
            h_ref[i] += 4.0 * loaded.vec[i];
            assert!(
                (h[i] - h_ref[i]).abs() < 1e-5,
                "AVX2 apply_inplace mismatch at {}: {} vs {}",
                i,
                h[i],
                h_ref[i]
            );
        }
        let cos_after = loaded.cosine_alignment(&h);
        assert!(
            cos_after - cos_before > 0.55,
            "DenseSteer alignment gain too small: {} -> {}",
            cos_before,
            cos_after
        );
    }

    #[test]
    fn test_densesteer_contrastive_extraction() {
        let d = 256usize;
        let dense: Vec<f32> = (0..d).map(|i| if i == 7 { 2.0 } else { 0.1 }).collect();
        let sparse: Vec<f32> = vec![0.1; d];
        let v = DenseSteerVec::from_contrastive_means(&dense, &sparse);
        assert!(v.vec[7] > 0.999);
    }

    #[test]
    fn test_dstr_rejects_corrupt_magic_zero_dim_and_nan_inf() {
        // 1. Bad magic
        let bad = b"NOPE\x00\x00\x00\x00";
        assert!(DenseSteerVec::from_bytes(bad).is_err());

        // 2. Zero dimension (SA9 chaos audit: dstr_zero_dim.bin)
        let mut zero_dim = Vec::new();
        zero_dim.extend_from_slice(DSTR_MAGIC);
        zero_dim.extend_from_slice(&0u32.to_le_bytes());
        assert!(
            DenseSteerVec::from_bytes(&zero_dim).is_err(),
            "from_bytes must reject dim == 0"
        );

        // 3. NaN element (SA9 chaos audit: dstr_nan.bin)
        let mut nan_blob = Vec::new();
        nan_blob.extend_from_slice(DSTR_MAGIC);
        nan_blob.extend_from_slice(&4u32.to_le_bytes());
        for &v in &[0.1f32, f32::NAN, 0.2, 0.3] {
            nan_blob.extend_from_slice(&v.to_le_bytes());
        }
        assert!(
            DenseSteerVec::from_bytes(&nan_blob).is_err(),
            "from_bytes must reject NaN elements"
        );
        assert!(
            DenseSteerVec::from_raw_f32_bytes(&nan_blob[8..]).is_err(),
            "from_raw_f32_bytes must reject NaN elements"
        );

        // 4. +Inf and -Inf elements
        for &bad_val in &[f32::INFINITY, f32::NEG_INFINITY] {
            let mut inf_blob = Vec::new();
            inf_blob.extend_from_slice(DSTR_MAGIC);
            inf_blob.extend_from_slice(&2u32.to_le_bytes());
            inf_blob.extend_from_slice(&0.5f32.to_le_bytes());
            inf_blob.extend_from_slice(&bad_val.to_le_bytes());
            assert!(
                DenseSteerVec::from_bytes(&inf_blob).is_err(),
                "from_bytes must reject Inf elements"
            );
            assert!(
                DenseSteerVec::from_raw_f32_bytes(&inf_blob[8..]).is_err(),
                "from_raw_f32_bytes must reject Inf elements"
            );
        }

        // 5. Empty or unaligned raw buffer
        assert!(DenseSteerVec::from_raw_f32_bytes(&[]).is_err());
        assert!(DenseSteerVec::from_raw_f32_bytes(&[0u8; 6]).is_err());
    }

    #[test]
    fn test_antislop_backtracker_rolls_back_cliches() {
        let mut guard = AntislopBacktracker::default_apex_pack();
        let tokens = [
            "Certainly!",
            "The",
            "kernel",
            "will",
            "delve",
            "into",
            "latency.",
        ];
        let mut out: Vec<String> = Vec::new();
        for tok in &tokens {
            guard.push_token(&mut out, tok);
        }
        let joined = out.join(" ");
        assert_eq!(guard.backtracks_triggered, 2);
        assert!(!joined.to_ascii_lowercase().contains("certainly"));
        assert!(!joined.to_ascii_lowercase().contains("delve into"));
        assert_eq!(joined, "The kernel will examine latency.");
    }

    #[test]
    fn test_kv4_rl_compression_attention_scores_and_value_accum_fidelity() {
        let seq_len = 2048usize;
        let dim = 128usize;
        let mut seed = 777u64;
        let mut kv = Vec::with_capacity(seq_len * dim);
        for t in 0..seq_len {
            let amp = if t < 4 { 4.5 } else { 0.65 };
            for _ in 0..dim {
                kv.push(lcg_normal(&mut seed) * amp);
            }
        }
        let q_block = Kv4RlBlock::quantize(&kv, seq_len, dim, 4, 128);
        let ratio = q_block.compression_vs_bf16();
        assert!(ratio > 3.55, "expected >3.55x KV compression, got {}", ratio);
        assert_eq!(q_block.actual_ram_bytes(), q_block.compressed_bytes());
        assert_eq!(q_block.scales_f16.len(), seq_len);

        // Dequantize cosine > 0.993
        let rec = q_block.dequantize();
        let rec_cos = cosine_sim(&kv, &rec);
        assert!(
            rec_cos > 0.993,
            "expected KV4-RL dequant cosine > 0.993, got {}",
            rec_cos
        );

        // Direct INT4/INT8 x INT8 attention scores vs FP32 ground truth
        let query: Vec<f32> = (0..dim).map(|_| lcg_normal(&mut seed)).collect();
        let inv_sqrt_d = 1.0 / (dim as f32).sqrt();
        let mut ref_scores = vec![0.0f32; seq_len];
        for t in 0..seq_len {
            let mut dot = 0.0f32;
            for j in 0..dim {
                dot += query[j] * kv[t * dim + j];
            }
            ref_scores[t] = dot * inv_sqrt_d;
        }
        let mut simd_scores = vec![0.0f32; seq_len];
        q_block.attention_scores_i8_avx2(&query, inv_sqrt_d, &mut simd_scores);
        let score_cos = cosine_sim(&ref_scores, &simd_scores);
        assert!(
            score_cos > 0.993,
            "expected KV4-RL attention score cosine > 0.993, got {}",
            score_cos
        );

        // Direct weighted value accumulation vs FP32 ground truth
        let max_s = ref_scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut probs: Vec<f32> = ref_scores.iter().map(|&s| (s - max_s).exp()).collect();
        let sum_p: f32 = probs.iter().sum();
        for p in &mut probs {
            *p /= sum_p;
        }
        let mut ref_val = vec![0.0f32; dim];
        for t in 0..seq_len {
            let p = probs[t];
            for j in 0..dim {
                ref_val[j] += p * kv[t * dim + j];
            }
        }
        let mut simd_val = vec![0.0f32; dim];
        q_block.weighted_value_accum_avx2(&probs, &mut simd_val);
        let val_cos = cosine_sim(&ref_val, &simd_val);
        assert!(
            val_cos > 0.993,
            "expected KV4-RL weighted value cosine > 0.993, got {}",
            val_cos
        );

        // Also test dim = 64 (generic AVX2 path) with realistic sink + bulk distribution
        // and verify >0.9999 cosine parity against dequantized-FP32 dot products.
        let seq64 = 256usize;
        let d64 = 64usize;
        let mut kv64 = Vec::with_capacity(seq64 * d64);
        for t in 0..seq64 {
            let amp = if t < 4 { 4.5 } else { 0.65 };
            for _ in 0..d64 {
                kv64.push(lcg_normal(&mut seed) * amp);
            }
        }
        let q64 = Kv4RlBlock::quantize(&kv64, seq64, d64, 4, 16);
        let rec64 = q64.dequantize();
        let query64: Vec<f32> = (0..d64).map(|_| lcg_normal(&mut seed)).collect();
        let mut ref_s64 = vec![0.0f32; seq64];
        let mut deq_s64 = vec![0.0f32; seq64];
        for t in 0..seq64 {
            ref_s64[t] = (0..d64).map(|j| query64[j] * kv64[t * d64 + j]).sum::<f32>() * 0.125;
            deq_s64[t] = (0..d64).map(|j| query64[j] * rec64[t * d64 + j]).sum::<f32>() * 0.125;
        }
        let mut simd_s64 = vec![0.0f32; seq64];
        q64.attention_scores_i8_avx2(&query64, 0.125, &mut simd_s64);
        let cos64 = cosine_sim(&ref_s64, &simd_s64);
        let cos64_deq = cosine_sim(&deq_s64, &simd_s64);
        assert!(
            cos64 > 0.993,
            "expected KV4-RL d=64 score cosine > 0.993, got {}",
            cos64
        );
        assert!(
            cos64_deq > 0.9999,
            "expected generic AVX2 INT4/INT8 score kernel to match dequantized FP32 (>0.9999), got {}",
            cos64_deq
        );
    }

    #[test]
    fn test_f16_ties_to_even_roundtrip() {
        // Normal binary16 values (>= 2^-14 = 6.1035e-5): IEEE-754 relative error <= 2^-11 (4.88e-4)
        for &val in &[1e-4f32, 0.001, 0.05, 0.25, 1.0, 3.5, 12.75, 1024.0, 65504.0] {
            let h = f32_to_f16_ties_even(val);
            let back = f16_to_f32(h);
            let rel_err = (back - val).abs() / val;
            assert!(
                rel_err < 5e-4,
                "f16 roundtrip error too large for {}: {} (rel={})",
                val,
                back,
                rel_err
            );
        }
        // Subnormal binary16 value (1e-5 < 2^-14): exact IEEE-754 half-ULP bound <= 2^-25
        let sub_val = 1e-5f32;
        let sub_back = f16_to_f32(f32_to_f16_ties_even(sub_val));
        assert!(
            (sub_back - sub_val).abs() <= (0.5 / ((1u32 << 24) as f32)) + 1e-12,
            "f16 subnormal roundtrip exceeded 0.5 ULP: {} -> {}",
            sub_val,
            sub_back
        );
        // Verify ties-to-even: 1.0 + 2^-11 (exact midpoint between 1.0 and 1.0 + 2^-10) rounds to even (1.0)
        let mid_even = 1.0f32 + 1.0 / 2048.0;
        assert_eq!(f32_to_f16_ties_even(mid_even), 0x3C00);
        // 1.0 + 3*2^-11 (exact midpoint between 1.0+2^-10 [odd] and 1.0+2^-9 [even]) rounds up to even
        let mid_odd = 1.0f32 + 3.0 / 2048.0;
        assert_eq!(f32_to_f16_ties_even(mid_odd), 0x3C02);
    }

    #[test]
    fn test_antislop_scoped_bypass_preserves_diffs_json_code_and_quotes() {
        let mut guard = AntislopBacktracker::default_apex_pack();
        let mut stream: Vec<String> = Vec::new();

        // 1. Exact SEARCH/REPLACE diff containing banned phrases -> ZERO corruption
        let diff_tokens = [
            "<<<<<<<",
            "SEARCH",
            "Certainly!",
            "We",
            "delve",
            "into",
            "the",
            "tapestry",
            "of",
            "logs.",
            "=======",
            "Great",
            "question!",
            "We",
            "delve",
            "into",
            "structured",
            "telemetry.",
            ">>>>>>>",
            "REPLACE",
        ];
        for tok in &diff_tokens {
            let fired = guard.push_token(&mut stream, tok);
            assert!(!fired, "Antislop must NOT fire inside SEARCH/REPLACE diff on '{}'", tok);
        }
        assert_eq!(guard.active_bypass_region(), BypassRegion::None);
        assert_eq!(guard.backtracks_triggered, 0);
        assert_eq!(stream.len(), diff_tokens.len());
        for (got, exp) in stream.iter().zip(diff_tokens.iter()) {
            assert_eq!(got, exp, "SEARCH/REPLACE diff token corrupted");
        }

        // 2. JSON / tool_calls payload containing banned phrases -> ZERO corruption
        stream.clear();
        let json_tokens = [
            "{",
            "\"name\":",
            "\"emit_note\",",
            "\"arguments\":",
            "{\"text\":",
            "\"Certainly!",
            "delve",
            "into",
            "tapestry",
            "of",
            "metrics\"}",
            "}",
        ];
        for tok in &json_tokens {
            let fired = guard.push_token(&mut stream, tok);
            assert!(!fired, "Antislop must NOT fire inside JSON tool_call on '{}'", tok);
        }
        assert_eq!(guard.active_bypass_region(), BypassRegion::None);
        assert_eq!(guard.backtracks_triggered, 0);
        assert_eq!(stream, json_tokens.iter().map(|s| s.to_string()).collect::<Vec<_>>());

        // 3. Fenced code block containing banned phrases -> ZERO corruption
        stream.clear();
        let fence_tokens = [
            "```rust",
            "let",
            "msg",
            "=",
            "\"Certainly! delve into tapestry of code\";",
            "```",
        ];
        for tok in &fence_tokens {
            let fired = guard.push_token(&mut stream, tok);
            assert!(!fired, "Antislop must NOT fire inside fenced code block on '{}'", tok);
        }
        assert_eq!(guard.active_bypass_region(), BypassRegion::None);
        assert_eq!(guard.backtracks_triggered, 0);
        assert_eq!(stream, fence_tokens.iter().map(|s| s.to_string()).collect::<Vec<_>>());

        // 4. Verbatim quote containing banned phrases -> ZERO corruption, then prose catches slop!
        stream.clear();
        let mixed_tokens = [
            "He",
            "wrote",
            "\"Certainly!",
            "delve",
            "into",
            "it\"",
            "and",
            "then",
            "we",
            "delve",
            "into",
            "benchmarks.",
        ];
        for tok in &mixed_tokens {
            guard.push_token(&mut stream, tok);
        }
        let joined = stream.join(" ");
        assert!(
            joined.contains("\"Certainly! delve into it\""),
            "Verbatim quote was corrupted: {}",
            joined
        );
        assert!(
            joined.ends_with("and then we examine benchmarks."),
            "Normal prose after quote should still catch slop: {}",
            joined
        );
        assert_eq!(guard.backtracks_triggered, 1);
    }

    #[test]
    fn test_thinking_budget_cutoff_and_no_think_guard() {
        // 1. Default 70% cutoff on max_tokens=100 -> forces </think> at 70 think tokens
        let mut guard = ThinkingBudgetGuard::new(100, false);
        assert_eq!(guard.think_token_budget(), 70);
        assert_eq!(guard.observe_token("<think>"), ThinkingAction::Continue);
        assert!(guard.is_in_think());
        let mut forced_at = None;
        for step in 1..=80 {
            let act = guard.observe_token("step");
            if act == ThinkingAction::ForceCloseThink {
                forced_at = Some(step);
                break;
            }
        }
        assert_eq!(forced_at, Some(70));
        assert!(guard.forced_close_triggered());
        assert!(!guard.is_in_think());
        // Remaining 30% budget generates normal final content
        assert_eq!(guard.observe_token("Final"), ThinkingAction::Continue);
        assert_eq!(guard.observe_token("answer."), ThinkingAction::Continue);

        // 2. Custom ratio clamping to [0.65, 0.75]
        let g_lo = ThinkingBudgetGuard::with_ratio(100, 0.20, false);
        assert_eq!(g_lo.think_token_budget(), 65);
        let g_hi = ThinkingBudgetGuard::with_ratio(100, 0.99, false);
        assert_eq!(g_hi.think_token_budget(), 75);

        // 3. `/no_think` directive disables thinking immediately (0 thinking tokens emitted)
        assert!(ThinkingBudgetGuard::has_no_think_directive("/no_think Explain BITCOS"));
        assert_eq!(
            ThinkingBudgetGuard::strip_no_think_directive("/no_think Explain BITCOS"),
            "Explain BITCOS"
        );
        let mut no_think_guard = ThinkingBudgetGuard::new(100, true);
        assert_eq!(no_think_guard.think_token_budget(), 0);
        assert_eq!(no_think_guard.observe_token("<think>"), ThinkingAction::SuppressThink);
        assert_eq!(no_think_guard.observe_token("</think>"), ThinkingAction::SuppressThink);
        assert_eq!(no_think_guard.observe_token("Direct"), ThinkingAction::Continue);
        assert_eq!(no_think_guard.think_tokens_emitted(), 0);
    }

    #[test]
    fn test_ngram_loop_breaker_catches_short_and_long_cycles() {
        // 1. 1-token degenerate stall
        let mut b1 = NgramLoopBreaker::default_apex();
        assert!(!b1.push_token_id(42));
        assert!(!b1.push_token_id(42));
        assert!(b1.push_token_id(42));
        assert!(b1.loop_detected());
        assert_eq!(b1.detected_period(), Some(1));

        // 2. 2-token oscillation (A, B, A, B, A, B)
        let mut b2 = NgramLoopBreaker::default_apex();
        let seq2 = [10usize, 20, 10, 20, 10, 20];
        let mut triggered = false;
        for &tok in &seq2 {
            if b2.push_token_id(tok) {
                triggered = true;
                break;
            }
        }
        assert!(triggered);
        assert_eq!(b2.detected_period(), Some(2));

        // 3. 4-gram text loop
        let mut b4 = NgramLoopBreaker::new(4, 3);
        let phrase = ["the", "quick", "brown", "fox"];
        let mut hit = false;
        for _ in 0..4 {
            for &w in &phrase {
                if b4.push_piece(w) {
                    hit = true;
                    break;
                }
            }
            if hit {
                break;
            }
        }
        assert!(hit);
        assert!(b4.loop_detected());
    }

    #[test]
    fn test_kv4_rl_sliding_window_eviction_preserves_sinks_and_bounds_ram() {
        let dim = 128usize;
        let sink_tokens = 4usize;
        let recent_tokens = 16usize;
        let max_ctx = 64usize;
        let total_pushes = max_ctx * 2; // 2x context ceiling

        let mut kv = Kv4RlBlock::new_sliding(dim, sink_tokens, recent_tokens, max_ctx);
        let mut seed = 0x2026_1213u64;
        let mut sink_snapshot_i8: Vec<i8> = Vec::new();
        let mut sink_snapshot_scales: Vec<u16> = Vec::new();
        let mut max_ram_seen = 0usize;

        for t in 0..total_pushes {
            let amp = if t < sink_tokens { 4.2 } else { 0.75 };
            let row: Vec<f32> = (0..dim).map(|_| lcg_normal(&mut seed) * amp).collect();
            let _evicted = kv.push_kv_sliding(&row);

            assert!(
                kv.seq_len <= max_ctx,
                "seq_len {} exceeded max_context_len {} at step {}",
                kv.seq_len,
                max_ctx,
                t
            );
            assert_eq!(kv.scales_f16.len(), kv.seq_len);
            assert_eq!(kv.protected_i8.len(), (kv.sink_tokens + kv.recent_tokens) * dim);
            let expected_bulk = kv.seq_len - kv.sink_tokens - kv.recent_tokens;
            assert_eq!(kv.bulk_u4_packed.len(), expected_bulk * (dim / 2));

            if t == sink_tokens - 1 {
                sink_snapshot_i8 = kv.protected_i8[..sink_tokens * dim].to_vec();
                sink_snapshot_scales = kv.scales_f16[..sink_tokens].to_vec();
            }
            if t >= sink_tokens {
                assert_eq!(
                    &kv.protected_i8[..sink_tokens * dim],
                    sink_snapshot_i8.as_slice(),
                    "Sink INT8 tokens mutated at push {}",
                    t
                );
                assert_eq!(
                    &kv.scales_f16[..sink_tokens],
                    sink_snapshot_scales.as_slice(),
                    "Sink FP16 scales mutated at push {}",
                    t
                );
            }
            max_ram_seen = max_ram_seen.max(kv.actual_ram_bytes());
        }

        assert_eq!(kv.seq_len, max_ctx);
        assert_eq!(kv.sink_tokens, sink_tokens);
        assert_eq!(kv.recent_tokens, recent_tokens);
        assert_eq!(kv.total_evicted, total_pushes - max_ctx);
        let expected_max_ram =
            (sink_tokens + recent_tokens) * dim + (max_ctx - sink_tokens - recent_tokens) * (dim / 2) + max_ctx * 2;
        assert_eq!(max_ram_seen, expected_max_ram);

        // Verify attention scores and weighted value accumulation remain 100% finite after eviction
        let query: Vec<f32> = (0..dim).map(|_| lcg_normal(&mut seed)).collect();
        let inv_sqrt_d = 1.0 / (dim as f32).sqrt();
        let mut scores = vec![0.0f32; kv.seq_len];
        kv.attention_scores_i8_avx2(&query, inv_sqrt_d, &mut scores);
        assert!(scores.iter().all(|s| s.is_finite()), "non-finite attention score after eviction");

        let max_s = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut probs: Vec<f32> = scores.iter().map(|&s| (s - max_s).exp()).collect();
        let sum_p: f32 = probs.iter().sum();
        for p in &mut probs {
            *p /= sum_p;
        }
        let mut out_val = vec![0.0f32; dim];
        kv.weighted_value_accum_avx2(&probs, &mut out_val);
        assert!(out_val.iter().all(|v| v.is_finite()), "non-finite weighted value after eviction");
        let rec = kv.dequantize();
        assert_eq!(rec.len(), max_ctx * dim);
        assert!(rec.iter().all(|v| v.is_finite()));
    }
}
