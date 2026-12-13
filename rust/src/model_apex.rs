//! Pure-Rust `PFR-T-Apex-3B` Runtime (`std` + `rayon`, `rustc 1.63.0`).
//!
//! Maintainer: l4rp7
//!
//! Supports both `Apex3BConfig` (Nanbeige4.3-3B geometry, ~4.188B neural params) and
//! `TinyApexSmokeConfig` loaded from `.pfrt` v2 files, plus `PfrtApexModel::new_smoke(seed)`.
//!
//! Implements every mechanism in `CONTRACT_APEX_V2.md`:
//! - `embed_tokens` (`Q4_G256`)
//! - Entry (`p == 0`) & milestone (`p % 4 == 0`) `.tfat-v2` + `CRLEM-v2` injection (`UltraMemV2` SiLU gating)
//! - `BITCOS` 1.485-bit ternary dispatch (plus optional L3-fast `I2_S` unpack and `Q4_G256` `L0/L21` boundary guard)
//! - `LP-DST` per-loop diagonal gains + `SC-CBB` 1-bit XOR phase folding (`20` atoms -> `1,140` phases)
//! - `ARLoop` `W = 4` sliding-window depth attention
//! - `LOOM` decaying input re-injection (`g_t`)
//! - `Clocked Neural ODE` step-scaled retention (`alpha_l = 1 - lambda_l / K`)
//! - `TaH2` Adaptive Halting + Atlas-Triggered Reflexive Looping
//! - Zero-Growth `ResidualQuant` + `Mature-V` Loop KV Cache with `O(1)` `truncate` rollback
//! - `FT-LMH` Frequency-Tiered Speculative `lm_head` (Hot INT6 L3 bank + entropy-gated Cold INT4 fallback)
//! - Single-token (`forward_token`) AND 8-lane batched (`forward_batch8_loopfold`) achieving literal `0.00e0` max diff!

use std::path::Path;
use std::sync::Arc;

use rayon::prelude::*;

use crate::pfrt_v2_io::{ApexConfig, PfrtV2Dtype, PfrtV2Error, PfrtV2File, PfrtV2Writer};
use crate::simd_v2::{
    apply_lp_dst_gain_avx2, apply_sccbb_sign_out_avx2, bitcos_loopfold_b8_matvec_fused,
    bitcos_matvec, i2s_matvec_f32, loopfold_b8_matvec_fused, matvec8_f32, q4_g256_embed_row,
    q4_g256_matvec, q6_g256_matvec, rmsnorm_into, silu_mul_into, softmax_inplace,
    DtrResidualPatch, PackedBitcos, PackedI2S, PackedQ4G256, PackedQ6G256, ResidualQuantKv,
    ScCbbBank, ScCbbTriple,
};
use crate::tfat_atlas::{AtlasQueryResult, CrlemAuthorityBus};

const RMS_NORM_EPS: f32 = 1e-6;
const LOOM_DECAY_INIT: f32 = 0.75;
const TAH2_HALT_THRESHOLD: f32 = 0.50;
const ATLAS_MILESTONE_STRIDE: usize = 4;
const ATLAS_QUERY_DIM: usize = 256;
const RQ_SIGN_SEED_BASE: u64 = 0x2026_A9E7_51A9_0001;
pub const XHC_DEFAULT_STREAMS: usize = 16;
pub const XHC_DEFAULT_K_ACTIVE: usize = 4;
pub const XHC_SINKHORN_ITERS: usize = 8;

/// Deterministic SplitMix64 PRNG (zero external crates).
#[derive(Clone, Copy, Debug)]
struct SplitMix64(u64);

impl SplitMix64 {
    #[inline]
    fn new(seed: u64) -> Self {
        Self(seed ^ 0xA076_1D64_78BD_642F)
    }

    #[inline]
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform in `[-1.0, 1.0)`.
    #[inline]
    fn next_f32_sym(&mut self) -> f32 {
        let u = ((self.next_u64() >> 40) as f32) / ((1u32 << 24) as f32);
        u * 2.0 - 1.0
    }

    /// Sparse ternary trit in `{-1, 0, +1}` with ~51.5% zeros (matching BITCOS 1.485 bpw).
    #[inline]
    fn next_sparse_trit(&mut self) -> i8 {
        let r = self.next_u64() % 1000;
        if r < 515 {
            0
        } else if r < 758 {
            1
        } else {
            -1
        }
    }
}

/// Unified quantized linear projection supporting direct `BITCOS`, L3-fast `I2_S` (with optional
/// exact per-row scale factors), and `Q4_G256` (`L0`/`L21` boundary guard).
#[derive(Clone, Debug)]
pub enum ApexLinear {
    Bitcos(PackedBitcos),
    I2S {
        packed: PackedI2S,
        /// Optional per-row scale ratios (`row_scale[r] / packed.scale()`) when unpacked from `BITCOS`.
        row_ratios: Option<Vec<f32>>,
    },
    Q4(PackedQ4G256),
}

impl ApexLinear {
    #[inline]
    pub fn rows(&self) -> usize {
        match self {
            ApexLinear::Bitcos(w) => w.rows(),
            ApexLinear::I2S { packed, .. } => packed.rows(),
            ApexLinear::Q4(w) => w.rows(),
        }
    }

    #[inline]
    pub fn cols(&self) -> usize {
        match self {
            ApexLinear::Bitcos(w) => w.cols(),
            ApexLinear::I2S { packed, .. } => packed.cols(),
            ApexLinear::Q4(w) => w.cols(),
        }
    }

    #[inline]
    pub fn dtype_name(&self) -> &'static str {
        match self {
            ApexLinear::Bitcos(_) => "BITCOS",
            ApexLinear::I2S { .. } => "I2_S",
            ApexLinear::Q4(_) => "Q4_G256",
        }
    }

    /// Unpack a `BITCOS` linear into L3-fast `I2_S` while preserving exact per-row scales.
    pub fn to_l3_i2s(&self) -> Self {
        match self {
            ApexLinear::Bitcos(b) => {
                let i2s = b.to_i2s();
                let base_scale = i2s.scale();
                let ratios = if base_scale > 0.0 {
                    let mut v = Vec::with_capacity(b.rows());
                    let mut all_one = true;
                    for &rs in b.row_scales() {
                        let ratio = rs / base_scale;
                        if (ratio - 1.0).abs() > 1e-6 {
                            all_one = false;
                        }
                        v.push(ratio);
                    }
                    if all_one { None } else { Some(v) }
                } else {
                    None
                };
                ApexLinear::I2S {
                    packed: i2s,
                    row_ratios: ratios,
                }
            }
            other => other.clone(),
        }
    }

    /// Single-token matrix-vector product with optional `SC-CBB` input/output sign folding
    /// and optional `LP-DST` diagonal output gain.
    pub fn matvec(
        &self,
        x: &[f32],
        in_triple: Option<&ScCbbTriple<'_>>,
        out_triple: Option<&ScCbbTriple<'_>>,
        lp_dst_gain: Option<&[f32]>,
        out: &mut [f32],
    ) {
        match self {
            ApexLinear::Bitcos(w) => {
                bitcos_matvec(w, x, in_triple, out_triple, lp_dst_gain, out);
            }
            ApexLinear::I2S { packed, row_ratios } => {
                i2s_matvec_f32(packed, x, in_triple, out_triple, out);
                if let Some(ref ratios) = row_ratios {
                    apply_lp_dst_gain_avx2(out, ratios);
                }
                if let Some(gain) = lp_dst_gain {
                    apply_lp_dst_gain_avx2(out, gain);
                }
            }
            ApexLinear::Q4(w) => {
                if let Some(t_in) = in_triple {
                    let mut x_flipped = x.to_vec();
                    apply_sccbb_sign_out_avx2(&mut x_flipped, t_in);
                    q4_g256_matvec(w, &x_flipped, out);
                } else {
                    q4_g256_matvec(w, x, out);
                }
                if let Some(t_out) = out_triple {
                    apply_sccbb_sign_out_avx2(out, t_out);
                }
                if let Some(gain) = lp_dst_gain {
                    apply_lp_dst_gain_avx2(out, gain);
                }
            }
        }
    }

    /// 8-lane loop-folded matrix-vector product achieving literal `0.00e0` max diff vs 8x `matvec`.
    #[allow(clippy::too_many_arguments)]
    pub fn matvec_batch8(
        &self,
        xs: [&[f32]; 8],
        in_bank: Option<&ScCbbBank>,
        in_phases: [usize; 8],
        out_bank: Option<&ScCbbBank>,
        out_phases: [usize; 8],
        lp_dst_gains: Option<[&[f32]; 8]>,
        outs: [&mut [f32]; 8],
    ) {
        self.matvec_batch8_with_dtr(
            xs,
            in_bank,
            in_phases,
            out_bank,
            out_phases,
            lp_dst_gains,
            None,
            outs,
        );
    }

    /// Single-token matvec with optional `DTR-1%` Salient-1% Dual-Trit Residual accumulation.
    pub fn matvec_with_dtr(
        &self,
        x: &[f32],
        in_triple: Option<&ScCbbTriple<'_>>,
        out_triple: Option<&ScCbbTriple<'_>>,
        lp_dst_gain: Option<&[f32]>,
        dtr: Option<&DtrResidualPatch>,
        out: &mut [f32],
    ) {
        self.matvec(x, in_triple, out_triple, lp_dst_gain, out);
        if let Some(patch) = dtr {
            patch.add_dtr_residual_transformed_into(x, in_triple, out_triple, lp_dst_gain, out);
        }
    }

    /// 8-lane loop-folded matvec with optional `DTR-1%` residual preserving literal `0.00e0` parity
    /// via single-pass fused AVX2 `LoopFold-B8` + `DTR-1%` + `SC-CBB` + `LP-DST` kernels.
    #[allow(clippy::too_many_arguments)]
    pub fn matvec_batch8_with_dtr(
        &self,
        xs: [&[f32]; 8],
        in_bank: Option<&ScCbbBank>,
        in_phases: [usize; 8],
        out_bank: Option<&ScCbbBank>,
        out_phases: [usize; 8],
        lp_dst_gains: Option<[&[f32]; 8]>,
        dtr: Option<&DtrResidualPatch>,
        outs: [&mut [f32]; 8],
    ) {
        match self {
            ApexLinear::Bitcos(w) => {
                bitcos_loopfold_b8_matvec_fused(
                    w,
                    xs,
                    in_bank,
                    in_phases,
                    out_bank,
                    out_phases,
                    lp_dst_gains,
                    dtr,
                    outs,
                );
            }
            ApexLinear::I2S { packed, row_ratios } => {
                loopfold_b8_matvec_fused(
                    packed,
                    xs,
                    in_bank,
                    in_phases,
                    out_bank,
                    out_phases,
                    row_ratios.as_deref(),
                    lp_dst_gains,
                    dtr,
                    outs,
                );
            }
            ApexLinear::Q4(_) => {
                for l in 0..8 {
                    let t_in = in_bank.map(|b| b.triple_for_phase(in_phases[l]));
                    let t_out = out_bank.map(|b| b.triple_for_phase(out_phases[l]));
                    let g = lp_dst_gains.map(|gs| gs[l]);
                    self.matvec_with_dtr(xs[l], t_in.as_ref(), t_out.as_ref(), g, dtr, outs[l]);
                }
            }
        }
    }
}

/// Optional `DTR-1%` (Salient-1% Dual-Trit Residual) patches attached to a transformer layer.
#[derive(Clone, Debug, Default)]
pub struct ApexLayerDtr {
    pub q_proj: Option<DtrResidualPatch>,
    pub k_proj: Option<DtrResidualPatch>,
    pub v_proj: Option<DtrResidualPatch>,
    pub o_proj: Option<DtrResidualPatch>,
    pub gate_proj: Option<DtrResidualPatch>,
    pub up_proj: Option<DtrResidualPatch>,
    pub down_proj: Option<DtrResidualPatch>,
}

impl ApexLayerDtr {
    pub fn total_extra_params(&self) -> usize {
        let mut total = 0usize;
        for opt in &[
            &self.q_proj,
            &self.k_proj,
            &self.v_proj,
            &self.o_proj,
            &self.gate_proj,
            &self.up_proj,
            &self.down_proj,
        ] {
            if let Some(p) = opt {
                total += p.q2_trits.len() + p.s2_scales.len();
            }
        }
        total
    }
}

/// Single physical transformer layer with `LP-DST` per-loop diagonal gains and optional `DTR-1%`.
#[derive(Clone, Debug)]
pub struct ApexLayer {
    pub input_layernorm: Vec<f32>,
    pub post_attention_layernorm: Vec<f32>,
    pub q_proj: ApexLinear,
    pub k_proj: ApexLinear,
    pub v_proj: ApexLinear,
    pub o_proj: ApexLinear,
    pub gate_proj: ApexLinear,
    pub up_proj: ApexLinear,
    pub down_proj: ApexLinear,
    /// Row-major `[max_loops, hidden_size]`
    pub lp_dst_attn_gain: Vec<f32>,
    /// Row-major `[max_loops, hidden_size]`
    pub lp_dst_mlp_gain: Vec<f32>,
    /// Optional `DTR-1%` dual-trit residual patches per projection.
    pub dtr: ApexLayerDtr,
}

// ============================================================================
// v2.5 Frontier Modules: `xHC-Flash` + Kimi `Block AttnRes`, `L-PRM` pack, `Soft Thinking`
// ============================================================================

/// Project an `[n, n]` row-major logit matrix onto the Birkhoff polytope (doubly-stochastic
/// matrix: all rows and columns sum to `1.0`) via Sinkhorn-Knopp scaling in FP64.
pub fn sinkhorn_doubly_stochastic(logits: &[f32], n: usize, iters: usize) -> Vec<f32> {
    assert_eq!(logits.len(), n * n, "sinkhorn_doubly_stochastic: expected n*n logits");
    if n == 0 {
        return Vec::new();
    }
    let mut m = vec![0.0f64; n * n];
    for r in 0..n {
        let row = &logits[r * n..(r + 1) * n];
        let mut rmax = f32::NEG_INFINITY;
        for &v in row {
            if v > rmax {
                rmax = v;
            }
        }
        for c in 0..n {
            m[r * n + c] = ((row[c] - rmax) as f64).exp();
        }
    }
    let steps = iters.max(1);
    let mut col_sums = vec![0.0f64; n];
    for _ in 0..steps {
        for r in 0..n {
            let mut s = 0.0f64;
            for c in 0..n {
                s += m[r * n + c];
            }
            let inv = 1.0 / s.max(1e-12);
            for c in 0..n {
                m[r * n + c] *= inv;
            }
        }
        for cs in col_sums.iter_mut() {
            *cs = 0.0;
        }
        for r in 0..n {
            for c in 0..n {
                col_sums[c] += m[r * n + c];
            }
        }
        for r in 0..n {
            for c in 0..n {
                m[r * n + c] /= col_sums[c].max(1e-12);
            }
        }
    }
    m.into_iter().map(|v| v as f32).collect()
}

/// `xHC-Flash` (`N=16` residual streams, `k=4` sparse write, Sinkhorn Birkhoff doubly-stochastic
/// mixing) combined with Kimi `Block AttnRes` depth softmax aggregation and identity-safe step-0 init.
#[derive(Clone, Debug)]
pub struct XhcFlashBlockAttnRes {
    pub hidden_size: usize,
    pub n_streams: usize,
    pub k_active: usize,
    pub sinkhorn_iters: usize,
    /// `[n_streams, n_streams]` Sinkhorn pre-projection logits.
    pub mix_logits: Vec<f32>,
    /// `[n_streams]` dense read weights (`[1, 0, ..., 0]` at identity-safe step-0 init).
    pub read_w: Vec<f32>,
    /// `[n_streams, hidden_size]` sparse top-k stream router weights.
    pub router_w: Vec<f32>,
    /// `[hidden_size]` Kimi `Block AttnRes` depth softmax query vector.
    pub attnres_q: Vec<f32>,
    /// Precomputed `[n_streams, n_streams]` Birkhoff doubly-stochastic mixing matrix.
    mix_cache: Vec<f32>,
}

impl XhcFlashBlockAttnRes {
    /// Identity-safe step-0 initialization: `mix_logits = 6.0 * I`, `read_w = [1, 0, ...]`.
    pub fn new_identity_safe(
        hidden_size: usize,
        n_streams: usize,
        k_active: usize,
        seed: u64,
    ) -> Self {
        let n = n_streams.max(1);
        let k = k_active.max(1).min(n);
        let mut mix_logits = vec![0.0f32; n * n];
        for i in 0..n {
            mix_logits[i * n + i] = 6.0;
        }
        let mut read_w = vec![0.0f32; n];
        read_w[0] = 1.0;

        let mut rng = SplitMix64::new(seed ^ 0x5848_4325_0001);
        let router_w = gen_f32_vec(&mut rng, n * hidden_size, 0.02);
        let attnres_q = gen_f32_vec(&mut rng, hidden_size, 0.02);
        let mix_cache = sinkhorn_doubly_stochastic(&mix_logits, n, XHC_SINKHORN_ITERS);
        Self {
            hidden_size,
            n_streams: n,
            k_active: k,
            sinkhorn_iters: XHC_SINKHORN_ITERS,
            mix_logits,
            read_w,
            router_w,
            attnres_q,
            mix_cache,
        }
    }

    /// Construct and validate from deserialized tensor vectors.
    pub fn from_parts(
        hidden_size: usize,
        n_streams: usize,
        k_active: usize,
        mix_logits: Vec<f32>,
        read_w: Vec<f32>,
        router_w: Vec<f32>,
        attnres_q: Vec<f32>,
    ) -> Result<Self, String> {
        if hidden_size == 0 || n_streams == 0 {
            return Err("XhcFlashBlockAttnRes: hidden_size and n_streams must be > 0".to_string());
        }
        if mix_logits.len() != n_streams * n_streams {
            return Err(format!(
                "XhcFlashBlockAttnRes: mix_logits len {} != {}",
                mix_logits.len(),
                n_streams * n_streams
            ));
        }
        if read_w.len() != n_streams {
            return Err(format!(
                "XhcFlashBlockAttnRes: read_w len {} != {}",
                read_w.len(),
                n_streams
            ));
        }
        if router_w.len() != n_streams * hidden_size {
            return Err(format!(
                "XhcFlashBlockAttnRes: router_w len {} != {}",
                router_w.len(),
                n_streams * hidden_size
            ));
        }
        if attnres_q.len() != hidden_size {
            return Err(format!(
                "XhcFlashBlockAttnRes: attnres_q len {} != {}",
                attnres_q.len(),
                hidden_size
            ));
        }
        let k = k_active.max(1).min(n_streams);
        let mix_cache = sinkhorn_doubly_stochastic(&mix_logits, n_streams, XHC_SINKHORN_ITERS);
        Ok(Self {
            hidden_size,
            n_streams,
            k_active: k,
            sinkhorn_iters: XHC_SINKHORN_ITERS,
            mix_logits,
            read_w,
            router_w,
            attnres_q,
            mix_cache,
        })
    }

    pub fn refresh_mix_matrix(&mut self) {
        self.mix_cache =
            sinkhorn_doubly_stochastic(&self.mix_logits, self.n_streams, self.sinkhorn_iters);
    }

    #[inline]
    pub fn mix_matrix(&self) -> &[f32] {
        &self.mix_cache
    }

    pub fn param_count(&self) -> usize {
        self.mix_logits.len() + self.read_w.len() + self.router_w.len() + self.attnres_q.len()
    }

    /// Initialize `N` streams with `h0` in stream 0 and zeros elsewhere (identity-safe step-0).
    pub fn init_streams(&self, h0: &[f32]) -> Vec<f32> {
        debug_assert_eq!(h0.len(), self.hidden_size);
        let mut streams = vec![0.0f32; self.n_streams * self.hidden_size];
        streams[..self.hidden_size].copy_from_slice(h0);
        streams
    }

    /// Dense weighted read across all `N` streams into `out` (`[hidden_size]`).
    pub fn dense_read(&self, streams: &[f32], out: &mut [f32]) {
        let d = self.hidden_size;
        debug_assert_eq!(streams.len(), self.n_streams * d);
        debug_assert_eq!(out.len(), d);
        for v in out.iter_mut() {
            *v = 0.0;
        }
        for s in 0..self.n_streams {
            let w = self.read_w[s];
            if w == 0.0 {
                continue;
            }
            let src = &streams[s * d..(s + 1) * d];
            for i in 0..d {
                out[i] += w * src[i];
            }
        }
    }

    /// Route `layer_delta` sparsely into the top-`k_active` streams (`O(k * D)` write) and apply
    /// Birkhoff doubly-stochastic stream mixing via `mix_cache`.
    pub fn sparse_write_and_mix(
        &self,
        streams: &mut [f32],
        layer_delta: &[f32],
        scratch_streams: &mut [f32],
    ) {
        let d = self.hidden_size;
        let n = self.n_streams;
        let k = self.k_active;
        debug_assert_eq!(streams.len(), n * d);
        debug_assert_eq!(layer_delta.len(), d);
        debug_assert_eq!(scratch_streams.len(), n * d);

        let inv_sqrt = 1.0f32 / (d as f32).sqrt();
        let mut scored: Vec<(usize, f32)> = Vec::with_capacity(n);
        for s in 0..n {
            let r_row = &self.router_w[s * d..(s + 1) * d];
            let sc = dot_f32_1acc(r_row, layer_delta) * inv_sqrt;
            scored.push((s, sc));
        }
        scored.sort_by(|a, b| {
            b.1.partial_cmp(&a.1)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.0.cmp(&b.0))
        });

        let top_max = scored[0].1 as f64;
        let mut weights = [0.0f64; 32];
        let mut sum_w = 0.0f64;
        let mut top_w_vec: Vec<f32> = Vec::with_capacity(k);
        if k <= 32 {
            for j in 0..k {
                let w = ((scored[j].1 as f64) - top_max).exp();
                weights[j] = w;
                sum_w += w;
            }
            let inv = 1.0 / sum_w.max(1e-12);
            for j in 0..k {
                top_w_vec.push((weights[j] * inv) as f32);
            }
        } else {
            let mut dyn_w = Vec::with_capacity(k);
            for j in 0..k {
                let w = ((scored[j].1 as f64) - top_max).exp();
                dyn_w.push(w);
                sum_w += w;
            }
            let inv = 1.0 / sum_w.max(1e-12);
            for w in dyn_w {
                top_w_vec.push((w * inv) as f32);
            }
        }

        // Sparse O(k * D) write into top-k streams
        for j in 0..k {
            let s = scored[j].0;
            let ws = top_w_vec[j];
            let dst = &mut streams[s * d..(s + 1) * d];
            for i in 0..d {
                dst[i] += ws * layer_delta[i];
            }
        }

        // Birkhoff doubly-stochastic stream mixing
        for v in scratch_streams.iter_mut() {
            *v = 0.0;
        }
        for dst_s in 0..n {
            let dst = &mut scratch_streams[dst_s * d..(dst_s + 1) * d];
            for src_s in 0..n {
                let m = self.mix_cache[dst_s * n + src_s];
                if m == 0.0 {
                    continue;
                }
                let src = &streams[src_s * d..(src_s + 1) * d];
                for i in 0..d {
                    dst[i] += m * src[i];
                }
            }
        }
        streams.copy_from_slice(scratch_streams);
    }

    /// Kimi `Block AttnRes`: softmax depth attention over RMS-normalized block outputs.
    pub fn block_attnres_aggregate(&self, block_outputs: &[Vec<f32>], out: &mut [f32]) {
        let d = self.hidden_size;
        debug_assert_eq!(out.len(), d);
        if block_outputs.is_empty() {
            for v in out.iter_mut() {
                *v = 0.0;
            }
            return;
        }
        if block_outputs.len() == 1 {
            out.copy_from_slice(&block_outputs[0]);
            return;
        }

        let inv_sqrt = 1.0f32 / (d as f32).sqrt();
        let mut scores = Vec::with_capacity(block_outputs.len());
        let mut b_norm = vec![0.0f32; d];
        for blk in block_outputs {
            let mut sum_sq = 0.0f64;
            for &v in blk {
                sum_sq += (v as f64) * (v as f64);
            }
            let inv_rms = (1.0 / ((sum_sq / (d as f64)) + (RMS_NORM_EPS as f64)).sqrt()) as f32;
            for i in 0..d {
                b_norm[i] = blk[i] * inv_rms;
            }
            scores.push(dot_f32_1acc(&b_norm, &self.attnres_q) * inv_sqrt);
        }

        let mut max_s = f32::NEG_INFINITY;
        for &s in &scores {
            if s > max_s {
                max_s = s;
            }
        }
        let mut exp_s = Vec::with_capacity(scores.len());
        let mut sum_e = 0.0f64;
        for &s in &scores {
            let e = ((s - max_s) as f64).exp();
            exp_s.push(e);
            sum_e += e;
        }
        let inv_sum = 1.0 / sum_e.max(1e-12);

        for v in out.iter_mut() {
            *v = 0.0;
        }
        for (idx, blk) in block_outputs.iter().enumerate() {
            let w = (exp_s[idx] * inv_sum) as f32;
            for i in 0..d {
                out[i] += w * blk[i];
            }
        }
    }
}

/// Optional `L-PRM` (`~492K` Latent Process Reward Verifier) weights stored in `.pfrt` v2 (`lprm.*`).
#[derive(Clone, Debug)]
pub struct LprmWeightPack {
    pub hidden_size: usize,
    pub bottle_dim: usize,
    /// Row-major `[bottle_dim, hidden_size + 4]`
    pub w1: Vec<f32>,
    /// `[bottle_dim]`
    pub b1: Vec<f32>,
    /// `[bottle_dim]`
    pub w2: Vec<f32>,
    /// scalar bias
    pub b2: f32,
}

/// Dequantized FP32 embedding bank used by training-free `Soft Thinking` concept embeddings.
#[derive(Clone, Debug)]
pub struct HotEmbedBank {
    pub hidden_size: usize,
    pub vocab_size: usize,
    pub token_ids: Vec<usize>,
    /// Row-major `[token_ids.len(), hidden_size]`
    pub embeddings: Vec<f32>,
    id_to_row: Vec<Option<usize>>,
}

impl HotEmbedBank {
    /// Build a full-vocab dense embedding bank from a row-major `[vocab_size, hidden_size]` buffer.
    pub fn from_dense(embeddings: Vec<f32>, hidden_size: usize) -> Self {
        assert!(hidden_size > 0 && embeddings.len() % hidden_size == 0);
        let vocab_size = embeddings.len() / hidden_size;
        let token_ids: Vec<usize> = (0..vocab_size).collect();
        let id_to_row: Vec<Option<usize>> = (0..vocab_size).map(Some).collect();
        Self {
            hidden_size,
            vocab_size,
            token_ids,
            embeddings,
            id_to_row,
        }
    }

    /// Dequantize a model's `Q4_G256` embeddings into a fast FP32 bank (full vocab or hot bank).
    pub fn from_model(model: &PfrtApexModel, full_vocab: bool) -> Self {
        let h = model.config.hidden_size;
        let vocab = model.config.vocab_size;
        let token_ids: Vec<usize> = if full_vocab {
            (0..vocab).collect()
        } else {
            model.lm_head.hot_ids.clone()
        };
        let mut embeddings = vec![0.0f32; token_ids.len() * h];
        let mut id_to_row = vec![None; vocab];
        for (row_idx, &tid) in token_ids.iter().enumerate() {
            q4_g256_embed_row(
                &model.embed_tokens,
                tid,
                &mut embeddings[row_idx * h..(row_idx + 1) * h],
            );
            id_to_row[tid] = Some(row_idx);
        }
        Self {
            hidden_size: h,
            vocab_size: vocab,
            token_ids,
            embeddings,
            id_to_row,
        }
    }

    #[inline]
    pub fn row(&self, token_id: usize) -> Option<&[f32]> {
        let row_idx = self.id_to_row.get(token_id).copied().flatten()?;
        let off = row_idx * self.hidden_size;
        Some(&self.embeddings[off..off + self.hidden_size])
    }
}

/// Output of a single training-free `Soft Thinking` + Cold-Collapse Snap step.
#[derive(Clone, Debug)]
pub struct SoftThinkingStepResult {
    pub concept_embed: Vec<f32>,
    pub top_token_id: usize,
    pub entropy: f32,
    pub collapsed_to_discrete: bool,
    pub top_k_ids: Vec<usize>,
    pub top_k_probs: Vec<f32>,
}

/// Training-free `Soft Thinking` + Cold-Collapse Snap:
/// computes a continuous probability-weighted concept embedding over the top-`top_k` candidate
/// tokens during uncertain thinking steps, and snaps cleanly to the discrete argmax token
/// embedding whenever top-k Shannon entropy (in nats) drops below `cold_entropy_threshold`.
pub fn soft_thinking_step(
    logits: &[f32],
    hot_embed_bank: &HotEmbedBank,
    top_k: usize,
    temp: f32,
    cold_entropy_threshold: f32,
) -> SoftThinkingStepResult {
    assert!(!logits.is_empty(), "soft_thinking_step: logits must be non-empty");
    let d = hot_embed_bank.hidden_size;
    let k_target = top_k.max(1).min(hot_embed_bank.token_ids.len()).min(logits.len());

    // Maintain a small sorted top-k list over tokens present in the bank (tie-break lower ID)
    let mut top: Vec<(usize, f32)> = Vec::with_capacity(k_target + 1);
    for &tid in &hot_embed_bank.token_ids {
        if tid >= logits.len() {
            continue;
        }
        let val = logits[tid];
        if top.len() < k_target {
            top.push((tid, val));
            if top.len() == k_target {
                top.sort_by(|a, b| {
                    b.1.partial_cmp(&a.1)
                        .unwrap_or(std::cmp::Ordering::Equal)
                        .then_with(|| a.0.cmp(&b.0))
                });
            }
        } else {
            let worst = top[k_target - 1];
            if val > worst.1 || (val == worst.1 && tid < worst.0) {
                top[k_target - 1] = (tid, val);
                let mut pos = k_target - 1;
                while pos > 0
                    && (top[pos].1 > top[pos - 1].1
                        || (top[pos].1 == top[pos - 1].1 && top[pos].0 < top[pos - 1].0))
                {
                    top.swap(pos, pos - 1);
                    pos -= 1;
                }
            }
        }
    }
    if top.len() < k_target {
        top.sort_by(|a, b| {
            b.1.partial_cmp(&a.1)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.0.cmp(&b.0))
        });
    }

    let inv_t = 1.0f64 / (temp.max(1e-5) as f64);
    let max_l = top[0].1 as f64;
    let mut probs_f64 = Vec::with_capacity(top.len());
    let mut sum_e = 0.0f64;
    for &(_, l) in &top {
        let e = (((l as f64) - max_l) * inv_t).exp();
        probs_f64.push(e);
        sum_e += e;
    }
    let inv_sum = 1.0 / sum_e.max(1e-12);
    let mut entropy_f64 = 0.0f64;
    let mut top_k_ids = Vec::with_capacity(top.len());
    let mut top_k_probs = Vec::with_capacity(top.len());
    for (idx, &(tid, _)) in top.iter().enumerate() {
        let p = probs_f64[idx] * inv_sum;
        entropy_f64 -= p * p.max(1e-12).ln();
        top_k_ids.push(tid);
        top_k_probs.push(p as f32);
    }

    let top_token_id = top_k_ids[0];
    let entropy = entropy_f64.max(0.0) as f32;
    let collapsed_to_discrete = entropy < cold_entropy_threshold;

    let mut concept_embed = vec![0.0f32; d];
    if collapsed_to_discrete {
        if let Some(row) = hot_embed_bank.row(top_token_id) {
            concept_embed.copy_from_slice(row);
        }
    } else {
        for (j, &tid) in top_k_ids.iter().enumerate() {
            let p = top_k_probs[j];
            if let Some(row) = hot_embed_bank.row(tid) {
                for i in 0..d {
                    concept_embed[i] += p * row[i];
                }
            }
        }
    }

    SoftThinkingStepResult {
        concept_embed,
        top_token_id,
        entropy,
        collapsed_to_discrete,
        top_k_ids,
        top_k_probs,
    }
}

/// Configuration for autoregressive `Soft Thinking` generation.
#[derive(Clone, Copy, Debug)]
pub struct SoftThinkingConfig {
    pub k_loops: usize,
    pub adaptive_halt: bool,
    pub top_k: usize,
    pub temperature: f32,
    pub cold_entropy_threshold: f32,
}

impl Default for SoftThinkingConfig {
    fn default() -> Self {
        Self {
            k_loops: 8,
            adaptive_halt: false,
            top_k: 8,
            temperature: 0.7,
            cold_entropy_threshold: 0.25,
        }
    }
}

/// Telemetry and tokens returned by `PfrtApexModel::generate_soft_thinking`.
#[derive(Clone, Debug)]
pub struct SoftThinkingRunResult {
    pub tokens: Vec<usize>,
    pub continuous_steps: usize,
    pub snapped_steps: usize,
    pub mean_entropy: f32,
    pub elapsed_ms: f64,
}

/// `UltraMemV2` SiLU-gated `.tfat-v2` Fact Atlas bridge (`p == 0` entry + `p % 4 == 0` milestones).
#[derive(Clone, Debug)]
pub struct UltraMemV2Bridge {
    /// Row-major `[256, hidden_size]`
    pub query_proj: Vec<f32>,
    /// Row-major `[atlas_dim, hidden_size]`
    pub gate_proj: Vec<f32>,
    /// Row-major `[hidden_size, atlas_dim]`
    pub out_proj: Vec<f32>,
    /// `[atlas_dim]`
    pub norm: Vec<f32>,
}

impl UltraMemV2Bridge {
    /// Query `.tfat-v2` CRLEM-v2 bus for a single hidden state and fuse via `UltraMemV2` SiLU gating.
    pub fn inject_single(
        &self,
        h: &mut [f32],
        atlas_dim: usize,
        bus: &CrlemAuthorityBus,
    ) -> AtlasQueryResult {
        let d = h.len();
        let mut q_atlas = [0.0f32; ATLAS_QUERY_DIM];
        matvec1_f32(&self.query_proj, ATLAS_QUERY_DIM, d, h, &mut q_atlas);

        let res = bus.query_f32_for_tah2(&q_atlas);
        if res.value.is_empty() {
            return res;
        }

        let mut v_atlas = vec![0.0f32; atlas_dim];
        adapt_atlas_value(&res.value, &mut v_atlas);

        let mut v_norm = vec![0.0f32; atlas_dim];
        rmsnorm_into(&v_atlas, &self.norm, RMS_NORM_EPS, &mut v_norm);

        let mut gate_raw = vec![0.0f32; atlas_dim];
        matvec1_f32(&self.gate_proj, atlas_dim, d, h, &mut gate_raw);

        let mut gated = vec![0.0f32; atlas_dim];
        silu_mul_into(&gate_raw, &v_norm, &mut gated);

        let mut delta = vec![0.0f32; d];
        matvec1_f32(&self.out_proj, d, atlas_dim, &gated, &mut delta);

        for i in 0..d {
            h[i] += delta[i];
        }
        res
    }

    /// 8-lane weight-reusing `UltraMemV2` SiLU-gated injection via `matvec8_f32` (`0.00e0` parity).
    pub fn inject_batch8(
        &self,
        hs: &mut [Vec<f32>; 8],
        halted: [bool; 8],
        atlas_dim: usize,
        bus: &CrlemAuthorityBus,
    ) -> [AtlasQueryResult; 8] {
        let d = hs[0].len();
        let mut q_arr = make_arr8_vec(ATLAS_QUERY_DIM);
        {
            let h_refs: [&[f32]; 8] = [
                &hs[0], &hs[1], &hs[2], &hs[3], &hs[4], &hs[5], &hs[6], &hs[7],
            ];
            let [ref mut q0, ref mut q1, ref mut q2, ref mut q3, ref mut q4, ref mut q5, ref mut q6, ref mut q7] =
                q_arr;
            matvec8_f32(
                &self.query_proj,
                ATLAS_QUERY_DIM,
                d,
                h_refs,
                &mut [q0, q1, q2, q3, q4, q5, q6, q7],
            );
        }

        let mut gate_arr = make_arr8_vec(atlas_dim);
        {
            let h_refs: [&[f32]; 8] = [
                &hs[0], &hs[1], &hs[2], &hs[3], &hs[4], &hs[5], &hs[6], &hs[7],
            ];
            let [ref mut g0, ref mut g1, ref mut g2, ref mut g3, ref mut g4, ref mut g5, ref mut g6, ref mut g7] =
                gate_arr;
            matvec8_f32(
                &self.gate_proj,
                atlas_dim,
                d,
                h_refs,
                &mut [g0, g1, g2, g3, g4, g5, g6, g7],
            );
        }

        let mut results: Vec<AtlasQueryResult> = Vec::with_capacity(8);
        let mut gated_arr = make_arr8_vec(atlas_dim);
        let mut v_atlas = vec![0.0f32; atlas_dim];
        let mut v_norm = vec![0.0f32; atlas_dim];

        for lane in 0..8 {
            if halted[lane] {
                results.push(default_atlas_result());
                continue;
            }
            let res = bus.query_f32_for_tah2(&q_arr[lane]);
            if !res.value.is_empty() {
                adapt_atlas_value(&res.value, &mut v_atlas);
                rmsnorm_into(&v_atlas, &self.norm, RMS_NORM_EPS, &mut v_norm);
                silu_mul_into(&gate_arr[lane], &v_norm, &mut gated_arr[lane]);
            }
            results.push(res);
        }

        let mut delta_arr = make_arr8_vec(d);
        {
            let g_refs: [&[f32]; 8] = [
                &gated_arr[0],
                &gated_arr[1],
                &gated_arr[2],
                &gated_arr[3],
                &gated_arr[4],
                &gated_arr[5],
                &gated_arr[6],
                &gated_arr[7],
            ];
            let [ref mut d0, ref mut d1, ref mut d2, ref mut d3, ref mut d4, ref mut d5, ref mut d6, ref mut d7] =
                delta_arr;
            matvec8_f32(
                &self.out_proj,
                d,
                atlas_dim,
                g_refs,
                &mut [d0, d1, d2, d3, d4, d5, d6, d7],
            );
        }

        for lane in 0..8 {
            if !halted[lane] && !results[lane].value.is_empty() {
                for i in 0..d {
                    hs[lane][i] += delta_arr[lane][i];
                }
            }
        }

        let mut it = results.into_iter();
        [
            it.next().unwrap(),
            it.next().unwrap(),
            it.next().unwrap(),
            it.next().unwrap(),
            it.next().unwrap(),
            it.next().unwrap(),
            it.next().unwrap(),
            it.next().unwrap(),
        ]
    }
}

/// `FT-LMH` Frequency-Tiered Speculative `lm_head`:
/// - Hot bank (`hot_vocab_size`): L3-cache-resident `PackedQ6G256` (`i8` unpacked on load)
/// - Cold bank (`vocab_size - hot_vocab_size`): `PackedQ4G256` invoked only when normalized
///   Shannon entropy of the hot bank exceeds `entropy_threshold` (or when `force_cold` is set).
#[derive(Clone, Debug)]
pub struct FtLmhHead {
    pub vocab_size: usize,
    pub hot_ids: Vec<usize>,
    pub cold_ids: Vec<usize>,
    pub hot_weight: PackedQ6G256,
    pub cold_weight: PackedQ4G256,
    pub entropy_threshold: f32,
}

/// Output of `FT-LMH` projection including speculative entropy gating telemetry.
#[derive(Clone, Debug)]
pub struct FtLmhOutput {
    pub logits: Vec<f32>,
    pub hot_entropy: f32,
    pub used_cold_fallback: bool,
}

impl FtLmhHead {
    /// Compute normalized Shannon entropy `[0.0, 1.0]` on the hot bank alone (used by `TaH2` probe).
    pub fn hot_entropy_probe(&self, h_norm: &[f32]) -> f32 {
        let mut hot_logits = vec![0.0f32; self.hot_ids.len()];
        q6_g256_matvec(&self.hot_weight, h_norm, &mut hot_logits);
        normalized_entropy_f32(&hot_logits)
    }

    /// Project normalized hidden state to full vocab logits with entropy-gated Cold INT4 fallback.
    pub fn project(&self, h_norm: &[f32], force_cold: bool) -> FtLmhOutput {
        let mut hot_logits = vec![0.0f32; self.hot_ids.len()];
        q6_g256_matvec(&self.hot_weight, h_norm, &mut hot_logits);
        let hot_entropy = normalized_entropy_f32(&hot_logits);
        let use_cold = force_cold || hot_entropy > self.entropy_threshold;

        let mut logits = vec![-1e4f32; self.vocab_size];
        for (i, &tid) in self.hot_ids.iter().enumerate() {
            logits[tid] = hot_logits[i];
        }

        if use_cold && !self.cold_ids.is_empty() {
            let mut cold_logits = vec![0.0f32; self.cold_ids.len()];
            q4_g256_matvec(&self.cold_weight, h_norm, &mut cold_logits);
            for (i, &tid) in self.cold_ids.iter().enumerate() {
                logits[tid] = cold_logits[i];
            }
        }

        FtLmhOutput {
            logits,
            hot_entropy,
            used_cold_fallback: use_cold,
        }
    }

    /// 8-lane `FT-LMH` projection (parallel across lanes for large vocabularies; exact `0.00e0` parity).
    pub fn project_batch8(&self, h_norms: &[Vec<f32>; 8], force_cold: bool) -> [FtLmhOutput; 8] {
        let results: Vec<FtLmhOutput> = if self.hot_ids.len() >= 1024 {
            (0..8)
                .into_par_iter()
                .map(|lane| self.project(&h_norms[lane], force_cold))
                .collect()
        } else {
            (0..8)
                .map(|lane| self.project(&h_norms[lane], force_cold))
                .collect()
        };
        let mut it = results.into_iter();
        [
            it.next().unwrap(),
            it.next().unwrap(),
            it.next().unwrap(),
            it.next().unwrap(),
            it.next().unwrap(),
            it.next().unwrap(),
            it.next().unwrap(),
            it.next().unwrap(),
        ]
    }
}

/// Memory accounting statistics for `ApexKvCache`.
#[derive(Clone, Copy, Debug)]
pub struct KvMemoryStats {
    pub seq_len: usize,
    pub num_layers: usize,
    pub kv_dim: usize,
    pub k_loops: usize,
    /// Compressed Pass-0 `ResidualQuantKv` bytes across all layers and sequence positions.
    pub pass0_residual_quant_bytes: usize,
    /// Mature Pass-2 anchor KV bytes (in FP16-equivalent 2B/elem representation).
    pub mature_anchor_fp16_bytes: usize,
    /// Total Zero-Growth Apex KV footprint (strictly `O(1)` in `k_loops`!).
    pub total_apex_kv_bytes: usize,
    /// Naive per-loop FP16 KV footprint (`O(k_loops)`).
    pub naive_loop_fp16_bytes: usize,
    /// Memory savings ratio vs naive per-loop FP16 KV (`0.0..1.0`).
    pub savings_vs_naive_fp16: f64,
}

/// Immutable shared prompt KV prefix slab for zero-copy Copy-on-Write (`CoW`) forking
/// across Best-of-N (`verify_best_of_n` / `verify_best_of_n_prm`) trajectories.
#[derive(Clone, Debug)]
pub struct SharedKvPrefixSlab {
    pub num_layers: usize,
    pub kv_dim: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub prefix_len: usize,
    pass0_rq_k: Vec<Vec<ResidualQuantKv>>,
    pass0_rq_v: Vec<Vec<ResidualQuantKv>>,
    pass0_k_deq: Vec<Vec<f32>>,
    pass0_v_deq: Vec<Vec<f32>>,
    mature_k: Vec<Vec<f32>>,
    mature_v: Vec<Vec<f32>>,
}

impl SharedKvPrefixSlab {
    #[inline]
    pub fn prefix_len(&self) -> usize {
        self.prefix_len
    }

    /// Approximate RAM footprint of this shared prefix slab in bytes.
    pub fn approx_ram_bytes(&self) -> usize {
        let mut rq = 0usize;
        for l in 0..self.num_layers {
            for blk in &self.pass0_rq_k[l] {
                rq += blk.bytes_used();
            }
            for blk in &self.pass0_rq_v[l] {
                rq += blk.bytes_used();
            }
        }
        let dense_f32 = 4 * self.num_layers * self.prefix_len * self.kv_dim * 4;
        rq + dense_f32
    }
}

/// Zero-Growth `ResidualQuant` + `Mature-V` Loop KV Cache with `O(1)` rollback (`truncate`)
/// and zero-copy `Arc<SharedKvPrefixSlab>` Copy-on-Write (`CoW`) prefix sharing.
///
/// Memory is strictly `O(num_layers * seq_len * kv_dim)` — `O(1)` in loop depth `K`!
/// - Pass 0 (`p == 0`): stored as Hadamard-rotated 2-bit `ResidualQuantKv` (`compress_two_stage`),
///   with a contiguous reconstructed read-through cache for zero-FWHT-overhead inner-loop attention.
/// - Pass 1 (`p == 1`): stores the authoritative `Mature-K` and `Mature-V` anchors.
/// - Pass `p >= 2`: **Zero KV growth** — reuses `Mature-V` directly across all subsequent passes!
/// - `LoopMax` `DAS Mature-V`: shallow `k_draft = 1` draft tokens attend over the already-populated
///   Pass-2 `Mature-V` prefix and roll back in `O(1)` via `truncate(base_pos)`.
/// - `CoW` Prefix Forking: `freeze_prefix()` + `fork_from_prefix()` share `[0..prefix_len)` in
///   `O(1)` (`Arc::clone`) with zero prompt KV duplication; local buffers store only suffix tokens.
#[derive(Clone, Debug)]
pub struct ApexKvCache {
    pub num_layers: usize,
    pub kv_dim: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub seq_len: usize,
    /// Optional immutable shared prefix covering positions `[0..prefix_len)`.
    prefix: Option<Arc<SharedKvPrefixSlab>>,
    /// Number of positions owned by `prefix` (`0` when unforked).
    prefix_len: usize,
    /// Pass-0 compressed `ResidualQuantKv` per `[layer][(pos - prefix_len) * n_kv_heads + h]`
    pass0_rq_k: Vec<Vec<ResidualQuantKv>>,
    pass0_rq_v: Vec<Vec<ResidualQuantKv>>,
    /// Contiguous reconstructed Pass-0 K/V for suffix `[(seq_len - prefix_len) * kv_dim]`
    pass0_k_deq: Vec<Vec<f32>>,
    pass0_v_deq: Vec<Vec<f32>>,
    /// Authoritative Pass-2 `Mature-K` / `Mature-V` anchor for suffix `[(seq_len - prefix_len) * kv_dim]`
    mature_k: Vec<Vec<f32>>,
    mature_v: Vec<Vec<f32>>,
}

impl ApexKvCache {
    pub fn new(config: &ApexConfig) -> Self {
        let n = config.num_hidden_layers;
        Self {
            num_layers: n,
            kv_dim: config.kv_dim(),
            n_kv_heads: config.num_key_value_heads,
            head_dim: config.head_dim,
            seq_len: 0,
            prefix: None,
            prefix_len: 0,
            pass0_rq_k: vec![Vec::new(); n],
            pass0_rq_v: vec![Vec::new(); n],
            pass0_k_deq: vec![Vec::new(); n],
            pass0_v_deq: vec![Vec::new(); n],
            mature_k: vec![Vec::new(); n],
            mature_v: vec![Vec::new(); n],
        }
    }

    pub fn with_capacity(config: &ApexConfig, max_seq_len: usize) -> Self {
        let n = config.num_hidden_layers;
        let kv_dim = config.kv_dim();
        let n_kv = config.num_key_value_heads;
        let mut pass0_rq_k = Vec::with_capacity(n);
        let mut pass0_rq_v = Vec::with_capacity(n);
        let mut pass0_k_deq = Vec::with_capacity(n);
        let mut pass0_v_deq = Vec::with_capacity(n);
        let mut mature_k = Vec::with_capacity(n);
        let mut mature_v = Vec::with_capacity(n);
        for _ in 0..n {
            pass0_rq_k.push(Vec::with_capacity(max_seq_len * n_kv));
            pass0_rq_v.push(Vec::with_capacity(max_seq_len * n_kv));
            pass0_k_deq.push(Vec::with_capacity(max_seq_len * kv_dim));
            pass0_v_deq.push(Vec::with_capacity(max_seq_len * kv_dim));
            mature_k.push(Vec::with_capacity(max_seq_len * kv_dim));
            mature_v.push(Vec::with_capacity(max_seq_len * kv_dim));
        }
        Self {
            num_layers: n,
            kv_dim,
            n_kv_heads: n_kv,
            head_dim: config.head_dim,
            seq_len: 0,
            prefix: None,
            prefix_len: 0,
            pass0_rq_k,
            pass0_rq_v,
            pass0_k_deq,
            pass0_v_deq,
            mature_k,
            mature_v,
        }
    }

    #[inline]
    pub fn seq_len(&self) -> usize {
        self.seq_len
    }

    #[inline]
    pub fn prefix_len(&self) -> usize {
        self.prefix_len
    }

    #[inline]
    pub fn shared_prefix(&self) -> Option<&Arc<SharedKvPrefixSlab>> {
        self.prefix.as_ref()
    }

    /// Freeze this KV cache into an immutable `Arc<SharedKvPrefixSlab>` in `O(1)` (zero copy when
    /// unforked) for zero-copy `CoW` branching across Best-of-N trajectories.
    pub fn freeze_prefix(mut self) -> Arc<SharedKvPrefixSlab> {
        if self.prefix.is_some() && self.seq_len == self.prefix_len {
            return self.prefix.take().unwrap();
        }
        if self.prefix.is_some() {
            self.materialize_prefix_copy();
        }
        let kv_exact = self.seq_len * self.kv_dim;
        let rq_exact = self.seq_len * self.n_kv_heads;
        for l in 0..self.num_layers {
            self.pass0_rq_k[l].truncate(rq_exact);
            self.pass0_rq_v[l].truncate(rq_exact);
            self.pass0_k_deq[l].truncate(kv_exact);
            self.pass0_v_deq[l].truncate(kv_exact);
            self.mature_k[l].truncate(kv_exact);
            self.mature_v[l].truncate(kv_exact);
        }
        Arc::new(SharedKvPrefixSlab {
            num_layers: self.num_layers,
            kv_dim: self.kv_dim,
            n_kv_heads: self.n_kv_heads,
            head_dim: self.head_dim,
            prefix_len: self.seq_len,
            pass0_rq_k: self.pass0_rq_k,
            pass0_rq_v: self.pass0_rq_v,
            pass0_k_deq: self.pass0_k_deq,
            pass0_v_deq: self.pass0_v_deq,
            mature_k: self.mature_k,
            mature_v: self.mature_v,
        })
    }

    /// Create an `O(1)` zero-copy `CoW` KV cache sharing `slab` for `[0..slab.prefix_len)`
    /// and allocating only small local suffix buffers for `suffix_capacity` newly generated tokens.
    pub fn fork_from_prefix(slab: &Arc<SharedKvPrefixSlab>, suffix_capacity: usize) -> Self {
        let n = slab.num_layers;
        let kv_dim = slab.kv_dim;
        let n_kv = slab.n_kv_heads;
        let mut pass0_rq_k = Vec::with_capacity(n);
        let mut pass0_rq_v = Vec::with_capacity(n);
        let mut pass0_k_deq = Vec::with_capacity(n);
        let mut pass0_v_deq = Vec::with_capacity(n);
        let mut mature_k = Vec::with_capacity(n);
        let mut mature_v = Vec::with_capacity(n);
        for _ in 0..n {
            pass0_rq_k.push(Vec::with_capacity(suffix_capacity * n_kv));
            pass0_rq_v.push(Vec::with_capacity(suffix_capacity * n_kv));
            pass0_k_deq.push(Vec::with_capacity(suffix_capacity * kv_dim));
            pass0_v_deq.push(Vec::with_capacity(suffix_capacity * kv_dim));
            mature_k.push(Vec::with_capacity(suffix_capacity * kv_dim));
            mature_v.push(Vec::with_capacity(suffix_capacity * kv_dim));
        }
        Self {
            num_layers: n,
            kv_dim,
            n_kv_heads: n_kv,
            head_dim: slab.head_dim,
            seq_len: slab.prefix_len,
            prefix: Some(Arc::clone(slab)),
            prefix_len: slab.prefix_len,
            pass0_rq_k,
            pass0_rq_v,
            pass0_k_deq,
            pass0_v_deq,
            mature_k,
            mature_v,
        }
    }

    /// Promote `self`'s current contents into a shared `Arc<SharedKvPrefixSlab>` in-place and
    /// return a zero-copy `CoW` sibling fork sharing `[0..self.seq_len)`.
    pub fn fork_cow(&mut self, suffix_capacity: usize) -> Self {
        if let Some(ref slab) = self.prefix {
            if self.seq_len == self.prefix_len {
                return Self::fork_from_prefix(slab, suffix_capacity);
            }
        }
        if self.prefix.is_some() {
            self.materialize_prefix_copy();
        }
        let n = self.num_layers;
        let kv_exact = self.seq_len * self.kv_dim;
        let rq_exact = self.seq_len * self.n_kv_heads;
        for l in 0..n {
            self.pass0_rq_k[l].truncate(rq_exact);
            self.pass0_rq_v[l].truncate(rq_exact);
            self.pass0_k_deq[l].truncate(kv_exact);
            self.pass0_v_deq[l].truncate(kv_exact);
            self.mature_k[l].truncate(kv_exact);
            self.mature_v[l].truncate(kv_exact);
        }
        let mut empty_rq_k = Vec::with_capacity(n);
        let mut empty_rq_v = Vec::with_capacity(n);
        let mut empty_k_deq = Vec::with_capacity(n);
        let mut empty_v_deq = Vec::with_capacity(n);
        let mut empty_mk = Vec::with_capacity(n);
        let mut empty_mv = Vec::with_capacity(n);
        for _ in 0..n {
            empty_rq_k.push(Vec::with_capacity(suffix_capacity * self.n_kv_heads));
            empty_rq_v.push(Vec::with_capacity(suffix_capacity * self.n_kv_heads));
            empty_k_deq.push(Vec::with_capacity(suffix_capacity * self.kv_dim));
            empty_v_deq.push(Vec::with_capacity(suffix_capacity * self.kv_dim));
            empty_mk.push(Vec::with_capacity(suffix_capacity * self.kv_dim));
            empty_mv.push(Vec::with_capacity(suffix_capacity * self.kv_dim));
        }
        let slab = Arc::new(SharedKvPrefixSlab {
            num_layers: n,
            kv_dim: self.kv_dim,
            n_kv_heads: self.n_kv_heads,
            head_dim: self.head_dim,
            prefix_len: self.seq_len,
            pass0_rq_k: std::mem::replace(&mut self.pass0_rq_k, empty_rq_k),
            pass0_rq_v: std::mem::replace(&mut self.pass0_rq_v, empty_rq_v),
            pass0_k_deq: std::mem::replace(&mut self.pass0_k_deq, empty_k_deq),
            pass0_v_deq: std::mem::replace(&mut self.pass0_v_deq, empty_v_deq),
            mature_k: std::mem::replace(&mut self.mature_k, empty_mk),
            mature_v: std::mem::replace(&mut self.mature_v, empty_mv),
        });
        self.prefix_len = slab.prefix_len;
        self.prefix = Some(Arc::clone(&slab));
        Self::fork_from_prefix(&slab, suffix_capacity)
    }

    /// Copy-on-Write materialization triggered ONLY if a caller mutates or truncates inside the
    /// immutable shared prefix (`pos < prefix_len`).
    fn materialize_prefix_copy(&mut self) {
        let slab = match self.prefix.take() {
            Some(s) => s,
            None => return,
        };
        let p_len = self.prefix_len;
        let p_kv = p_len * self.kv_dim;
        let p_rq = p_len * self.n_kv_heads;
        for l in 0..self.num_layers {
            let mut rq_k = Vec::with_capacity(p_rq + self.pass0_rq_k[l].len());
            rq_k.extend_from_slice(&slab.pass0_rq_k[l][..p_rq]);
            rq_k.append(&mut self.pass0_rq_k[l]);
            self.pass0_rq_k[l] = rq_k;

            let mut rq_v = Vec::with_capacity(p_rq + self.pass0_rq_v[l].len());
            rq_v.extend_from_slice(&slab.pass0_rq_v[l][..p_rq]);
            rq_v.append(&mut self.pass0_rq_v[l]);
            self.pass0_rq_v[l] = rq_v;

            let mut k_deq = Vec::with_capacity(p_kv + self.pass0_k_deq[l].len());
            k_deq.extend_from_slice(&slab.pass0_k_deq[l][..p_kv]);
            k_deq.append(&mut self.pass0_k_deq[l]);
            self.pass0_k_deq[l] = k_deq;

            let mut v_deq = Vec::with_capacity(p_kv + self.pass0_v_deq[l].len());
            v_deq.extend_from_slice(&slab.pass0_v_deq[l][..p_kv]);
            v_deq.append(&mut self.pass0_v_deq[l]);
            self.pass0_v_deq[l] = v_deq;

            let mut mk = Vec::with_capacity(p_kv + self.mature_k[l].len());
            mk.extend_from_slice(&slab.mature_k[l][..p_kv]);
            mk.append(&mut self.mature_k[l]);
            self.mature_k[l] = mk;

            let mut mv = Vec::with_capacity(p_kv + self.mature_v[l].len());
            mv.extend_from_slice(&slab.mature_v[l][..p_kv]);
            mv.append(&mut self.mature_v[l]);
            self.mature_v[l] = mv;
        }
        self.prefix_len = 0;
    }

    pub fn clear(&mut self) {
        self.truncate(0);
    }

    /// `O(1)` KV rollback for `LoopMax` draft rewind and mismatch recovery.
    /// Truncations at or above `prefix_len` leave the shared `Arc<SharedKvPrefixSlab>` untouched.
    pub fn truncate(&mut self, new_len: usize) {
        if new_len >= self.seq_len {
            return;
        }
        if new_len == 0 {
            self.prefix = None;
            self.prefix_len = 0;
            self.seq_len = 0;
            for l in 0..self.num_layers {
                self.pass0_rq_k[l].clear();
                self.pass0_rq_v[l].clear();
                self.pass0_k_deq[l].clear();
                self.pass0_v_deq[l].clear();
                self.mature_k[l].clear();
                self.mature_v[l].clear();
            }
            return;
        }
        if new_len < self.prefix_len {
            self.materialize_prefix_copy();
        }
        self.seq_len = new_len;
        let local_len = new_len - self.prefix_len;
        let kv_trunc = local_len * self.kv_dim;
        let rq_trunc = local_len * self.n_kv_heads;
        for l in 0..self.num_layers {
            self.pass0_rq_k[l].truncate(rq_trunc);
            self.pass0_rq_v[l].truncate(rq_trunc);
            self.pass0_k_deq[l].truncate(kv_trunc);
            self.pass0_v_deq[l].truncate(kv_trunc);
            self.mature_k[l].truncate(kv_trunc);
            self.mature_v[l].truncate(kv_trunc);
        }
    }

    /// Compress and write Pass-0 K/V into `ResidualQuantKv` (Hadamard-rotated 2-bit INT2 residuals)
    /// and populate the reconstructed Pass-0 read-through buffer + fallback Mature slot.
    fn write_pass0_slot(&mut self, layer: usize, pos: usize, k: &[f32], v: &[f32]) {
        if pos < self.prefix_len {
            self.materialize_prefix_copy();
        }
        let local_pos = pos - self.prefix_len;
        let kv_end = (local_pos + 1) * self.kv_dim;
        if self.pass0_k_deq[layer].len() < kv_end {
            self.pass0_k_deq[layer].resize(kv_end, 0.0);
            self.pass0_v_deq[layer].resize(kv_end, 0.0);
            self.mature_k[layer].resize(kv_end, 0.0);
            self.mature_v[layer].resize(kv_end, 0.0);
        }

        let rq_base = local_pos * self.n_kv_heads;
        let rq_end = rq_base + self.n_kv_heads;
        let kv_base = local_pos * self.kv_dim;

        // Ensure RQ vec length accommodates `local_pos`
        if self.pass0_rq_k[layer].len() < rq_base {
            // Fill any gap (should not occur in contiguous causal progression)
            let zero_head = vec![0.0f32; self.head_dim];
            while self.pass0_rq_k[layer].len() < rq_base {
                self.pass0_rq_k[layer].push(ResidualQuantKv::compress_two_stage(
                    &zero_head,
                    RQ_SIGN_SEED_BASE,
                ));
                self.pass0_rq_v[layer].push(ResidualQuantKv::compress_two_stage(
                    &zero_head,
                    RQ_SIGN_SEED_BASE ^ 0x55AA,
                ));
            }
        }
        if self.pass0_rq_k[layer].len() > rq_base {
            self.pass0_rq_k[layer].truncate(rq_base);
            self.pass0_rq_v[layer].truncate(rq_base);
        }
        self.pass0_rq_k[layer].reserve(rq_end - rq_base);
        self.pass0_rq_v[layer].reserve(rq_end - rq_base);

        let mut head_buf = vec![0.0f32; self.head_dim];
        for h in 0..self.n_kv_heads {
            let h_off = h * self.head_dim;
            let k_seed = RQ_SIGN_SEED_BASE
                .wrapping_add((layer as u64) * 97)
                .wrapping_add((h as u64) * 13);
            let v_seed = k_seed ^ 0x5A5A_A5A5_1234_5678;

            let rq_k = ResidualQuantKv::compress_two_stage(&k[h_off..h_off + self.head_dim], k_seed);
            rq_k.reconstruct_slot(0, &mut head_buf);
            self.pass0_k_deq[layer][kv_base + h_off..kv_base + h_off + self.head_dim]
                .copy_from_slice(&head_buf);
            // Also seed mature slot in case `k_loops == 1`
            self.mature_k[layer][kv_base + h_off..kv_base + h_off + self.head_dim]
                .copy_from_slice(&k[h_off..h_off + self.head_dim]);
            self.pass0_rq_k[layer].push(rq_k);

            let rq_v = ResidualQuantKv::compress_two_stage(&v[h_off..h_off + self.head_dim], v_seed);
            rq_v.reconstruct_slot(0, &mut head_buf);
            self.pass0_v_deq[layer][kv_base + h_off..kv_base + h_off + self.head_dim]
                .copy_from_slice(&head_buf);
            self.mature_v[layer][kv_base + h_off..kv_base + h_off + self.head_dim]
                .copy_from_slice(&v[h_off..h_off + self.head_dim]);
            self.pass0_rq_v[layer].push(rq_v);
        }
    }

    /// Write authoritative Pass-2 `Mature-K` and `Mature-V` anchors (zero growth for `p >= 2`).
    #[inline]
    fn write_mature_slot(&mut self, layer: usize, pos: usize, k: &[f32], v: &[f32]) {
        if pos < self.prefix_len {
            self.materialize_prefix_copy();
        }
        let local_pos = pos - self.prefix_len;
        let kv_end = (local_pos + 1) * self.kv_dim;
        if self.mature_k[layer].len() < kv_end {
            self.mature_k[layer].resize(kv_end, 0.0);
            self.mature_v[layer].resize(kv_end, 0.0);
        }
        let off = local_pos * self.kv_dim;
        self.mature_k[layer][off..off + self.kv_dim].copy_from_slice(k);
        self.mature_v[layer][off..off + self.kv_dim].copy_from_slice(v);
    }

    #[inline]
    fn pass0_key_at(&self, layer: usize, pos: usize) -> &[f32] {
        if pos < self.prefix_len {
            let off = pos * self.kv_dim;
            let slab = self.prefix.as_ref().unwrap();
            &slab.pass0_k_deq[layer][off..off + self.kv_dim]
        } else {
            let off = (pos - self.prefix_len) * self.kv_dim;
            &self.pass0_k_deq[layer][off..off + self.kv_dim]
        }
    }

    #[inline]
    fn pass0_value_at(&self, layer: usize, pos: usize) -> &[f32] {
        if pos < self.prefix_len {
            let off = pos * self.kv_dim;
            let slab = self.prefix.as_ref().unwrap();
            &slab.pass0_v_deq[layer][off..off + self.kv_dim]
        } else {
            let off = (pos - self.prefix_len) * self.kv_dim;
            &self.pass0_v_deq[layer][off..off + self.kv_dim]
        }
    }

    #[inline]
    fn mature_key_at(&self, layer: usize, pos: usize) -> &[f32] {
        if pos < self.prefix_len {
            let off = pos * self.kv_dim;
            let slab = self.prefix.as_ref().unwrap();
            &slab.mature_k[layer][off..off + self.kv_dim]
        } else {
            let off = (pos - self.prefix_len) * self.kv_dim;
            &self.mature_k[layer][off..off + self.kv_dim]
        }
    }

    #[inline]
    fn mature_value_at(&self, layer: usize, pos: usize) -> &[f32] {
        if pos < self.prefix_len {
            let off = pos * self.kv_dim;
            let slab = self.prefix.as_ref().unwrap();
            &slab.mature_v[layer][off..off + self.kv_dim]
        } else {
            let off = (pos - self.prefix_len) * self.kv_dim;
            &self.mature_v[layer][off..off + self.kv_dim]
        }
    }

    /// Compute Zero-Growth KV memory accounting vs naive per-loop FP16 KV storage.
    pub fn memory_stats(&self, k_loops: usize) -> KvMemoryStats {
        let k_eff = k_loops.max(1);
        let mut rq_bytes = 0usize;
        if let Some(ref slab) = self.prefix {
            let p_rq = self.prefix_len * self.n_kv_heads;
            for l in 0..self.num_layers {
                for blk in &slab.pass0_rq_k[l][..p_rq.min(slab.pass0_rq_k[l].len())] {
                    rq_bytes += blk.bytes_used();
                }
                for blk in &slab.pass0_rq_v[l][..p_rq.min(slab.pass0_rq_v[l].len())] {
                    rq_bytes += blk.bytes_used();
                }
            }
        }
        for l in 0..self.num_layers {
            for blk in &self.pass0_rq_k[l] {
                rq_bytes += blk.bytes_used();
            }
            for blk in &self.pass0_rq_v[l] {
                rq_bytes += blk.bytes_used();
            }
        }
        let mature_fp16 = 2 * self.num_layers * self.seq_len * self.kv_dim * 2;
        let total_apex = mature_fp16 + rq_bytes;
        let naive_fp16 = mature_fp16 * k_eff;
        let savings = if naive_fp16 > 0 {
            1.0 - (total_apex as f64) / (naive_fp16 as f64)
        } else {
            0.0
        };
        KvMemoryStats {
            seq_len: self.seq_len,
            num_layers: self.num_layers,
            kv_dim: self.kv_dim,
            k_loops: k_eff,
            pass0_residual_quant_bytes: rq_bytes,
            mature_anchor_fp16_bytes: mature_fp16,
            total_apex_kv_bytes: total_apex,
            naive_loop_fp16_bytes: naive_fp16,
            savings_vs_naive_fp16: savings,
        }
    }
}

/// Diagnostic metadata returned by a single-token forward pass.
#[derive(Clone, Debug)]
pub struct ApexForwardOutput {
    pub logits: Vec<f32>,
    pub loops_executed: usize,
    pub tah2_last_cont_prob: f32,
    pub atlas_reflex_triggers: usize,
    pub ft_lmh_hot_entropy: f32,
    pub ft_lmh_used_cold: bool,
    /// Final normalized `TaH2` hidden state `[hidden_size]` (consumed by `L-PRM` step verifier).
    pub tah2_hidden_state: Vec<f32>,
    /// Last `.tfat-v2` / `CRLEM-v2` Atlas confidence scalar (`1.0` when Atlas is inactive).
    pub atlas_confidence: f32,
}

/// Complete Pure-Rust `PFR-T-Apex-3B` / `TinyApexSmokeConfig` Inference Engine.
#[derive(Clone, Debug)]
pub struct PfrtApexModel {
    pub config: ApexConfig,
    /// `embed_tokens.weight` (`Q4_G256`, `[vocab_size, hidden_size]`)
    pub embed_tokens: PackedQ4G256,
    /// `FT-LMH` Frequency-Tiered `lm_head` (Hot `Q6_G256` + Cold `Q4_G256`)
    pub lm_head: FtLmhHead,
    /// Final RMSNorm weight `[hidden_size]`
    pub norm: Vec<f32>,
    /// Shared `SC-CBB` 1-bit sign atom bank (`[sccbb_n_atoms, hidden_size]`)
    pub sccbb_atoms: ScCbbBank,
    /// `TaH2` continuation gate weight `[hidden_size + 4]`
    pub tah2_gate_weight: Vec<f32>,
    /// `TaH2` continuation gate bias scalar
    pub tah2_gate_bias: f32,
    /// `ARLoop` `W = 4` sliding-window depth attention query weights `[arloop_window + 1, hidden_size]`
    pub arloop_depth_q: Vec<f32>,
    /// `Clocked Neural ODE` positive retention rates `[num_hidden_layers]`
    pub clock_ode_lambda: Vec<f32>,
    /// `UltraMemV2` SiLU-gated `.tfat-v2` Fact Atlas bridge
    pub atlas_bridge: UltraMemV2Bridge,
    /// Physical transformer layers (`22` for Apex-3B, `4` for TinyApexSmoke)
    pub layers: Vec<ApexLayer>,
    /// Optional v2.5 `xHC-Flash` (`N=16, k=4`) + Kimi `Block AttnRes` stream router.
    pub xhc: Option<XhcFlashBlockAttnRes>,
    /// Optional v2.5 `InfiLoop` anchor blend factor (`0.0` = disabled; `> 0.0` enables drift-free `K=1..32+` loops).
    pub infiloop_beta: f32,
    /// Optional v2.5 `L-PRM` (`~492K`) Latent Process Reward Head weights loaded from `.pfrt` v2 (`lprm.*`).
    pub lprm_weights: Option<LprmWeightPack>,
    /// Precomputed RoPE inverse frequencies (`head_dim / 2`)
    rope_inv_freq: Vec<f32>,
}

impl PfrtApexModel {
    /// Load a `.pfrt` v2 checkpoint directly from disk.
    pub fn load<P: AsRef<Path>>(path: P) -> Result<Self, PfrtV2Error> {
        let file = PfrtV2File::load(path)?;
        Self::from_pfrt_v2(&file)
    }

    /// Construct a `PfrtApexModel` from an in-memory parsed `PfrtV2File`.
    pub fn from_pfrt_v2(pfrt: &PfrtV2File) -> Result<Self, PfrtV2Error> {
        let cfg = pfrt.config.clone();
        validate_apex_config(&cfg)?;

        let h = cfg.hidden_size;
        let inter = cfg.intermediate_size;
        let q_dim = cfg.q_dim();
        let kv_dim = cfg.kv_dim();
        let n_layers = cfg.num_hidden_layers;
        let cold_vocab = cfg.cold_vocab_size();

        // 1. Embeddings (`Q4_G256` or `F32` fallback)
        let embed_tokens = load_q4_or_f32(pfrt, "embed_tokens.weight", cfg.vocab_size, h)?;

        // 2. FT-LMH (`lm_head.hot_ids`, `lm_head.hot_weight` Q6_G256, `lm_head.cold_weight` Q4_G256)
        let hot_ids_f32 = load_f32_opt(pfrt, "lm_head.hot_ids", cfg.hot_vocab_size)
            .unwrap_or_else(|| (0..cfg.hot_vocab_size).map(|i| i as f32).collect());
        let mut hot_ids = Vec::with_capacity(cfg.hot_vocab_size);
        let mut is_hot = vec![false; cfg.vocab_size];
        for &v in &hot_ids_f32 {
            let tid = (v.round() as usize).min(cfg.vocab_size - 1);
            if !is_hot[tid] {
                is_hot[tid] = true;
                hot_ids.push(tid);
            }
        }
        if hot_ids.len() != cfg.hot_vocab_size {
            // Repair any duplicate indices deterministically
            for tid in 0..cfg.vocab_size {
                if hot_ids.len() >= cfg.hot_vocab_size {
                    break;
                }
                if !is_hot[tid] {
                    is_hot[tid] = true;
                    hot_ids.push(tid);
                }
            }
        }
        let mut cold_ids = Vec::with_capacity(cold_vocab);
        for tid in 0..cfg.vocab_size {
            if !is_hot[tid] {
                cold_ids.push(tid);
            }
        }

        let hot_weight = load_q6_or_f32(pfrt, "lm_head.hot_weight", cfg.hot_vocab_size, h)?;
        let cold_weight = load_q4_or_f32(pfrt, "lm_head.cold_weight", cold_ids.len(), h)?;
        let lm_head = FtLmhHead {
            vocab_size: cfg.vocab_size,
            hot_ids,
            cold_ids,
            hot_weight,
            cold_weight,
            entropy_threshold: cfg.ft_lmh_entropy_threshold,
        };

        // 3. Global norms & PFR-T-Apex adapters
        let norm = load_f32_opt(pfrt, "norm.weight", h).unwrap_or_else(|| vec![1.0f32; h]);
        let sccbb_atoms = load_sccbb_bank(pfrt, "sccbb.atoms", cfg.sccbb_n_atoms, h, 0x5CCBB_A9E7)?;
        let tah2_gate_weight =
            load_f32_opt(pfrt, "tah2.gate.weight", h + 4).unwrap_or_else(|| vec![0.0f32; h + 4]);
        let tah2_gate_bias = load_f32_opt(pfrt, "tah2.gate.bias", 1)
            .map(|v| v[0])
            .unwrap_or(0.25);
        let arloop_depth_q = load_f32_opt(pfrt, "arloop.depth_q", (cfg.arloop_window + 1) * h)
            .unwrap_or_else(|| vec![0.0f32; (cfg.arloop_window + 1) * h]);
        let clock_ode_lambda = load_f32_opt(pfrt, "clock_ode.lambda", n_layers)
            .unwrap_or_else(|| vec![0.12f32; n_layers]);

        // 4. UltraMemV2 Atlas Bridge
        let atlas_bridge = UltraMemV2Bridge {
            query_proj: load_f32_opt(pfrt, "atlas.query_proj.weight", ATLAS_QUERY_DIM * h)
                .unwrap_or_else(|| vec![0.0f32; ATLAS_QUERY_DIM * h]),
            gate_proj: load_f32_opt(pfrt, "atlas.gate_proj.weight", cfg.atlas_dim * h)
                .unwrap_or_else(|| vec![0.0f32; cfg.atlas_dim * h]),
            out_proj: load_f32_opt(pfrt, "atlas.out_proj.weight", h * cfg.atlas_dim)
                .unwrap_or_else(|| vec![0.0f32; h * cfg.atlas_dim]),
            norm: load_f32_opt(pfrt, "atlas.norm.weight", cfg.atlas_dim)
                .unwrap_or_else(|| vec![1.0f32; cfg.atlas_dim]),
        };

        // 5. Physical transformer layers (`BITCOS` | `I2_S` | `Q4_G256` boundary guard)
        let mut layers = Vec::with_capacity(n_layers);
        for i in 0..n_layers {
            let p = format!("layers.{}", i);
            let input_layernorm = load_f32_opt(pfrt, &format!("{}.input_layernorm.weight", p), h)
                .unwrap_or_else(|| vec![1.0f32; h]);
            let post_attention_layernorm =
                load_f32_opt(pfrt, &format!("{}.post_attention_layernorm.weight", p), h)
                    .unwrap_or_else(|| vec![1.0f32; h]);

            let q_proj = load_apex_linear(pfrt, &format!("{}.self_attn.q_proj.weight", p), q_dim, h)?;
            let k_proj = load_apex_linear(pfrt, &format!("{}.self_attn.k_proj.weight", p), kv_dim, h)?;
            let v_proj = load_apex_linear(pfrt, &format!("{}.self_attn.v_proj.weight", p), kv_dim, h)?;
            let o_proj = load_apex_linear(pfrt, &format!("{}.self_attn.o_proj.weight", p), h, q_dim)?;
            let gate_proj = load_apex_linear(pfrt, &format!("{}.mlp.gate_proj.weight", p), inter, h)?;
            let up_proj = load_apex_linear(pfrt, &format!("{}.mlp.up_proj.weight", p), inter, h)?;
            let down_proj = load_apex_linear(pfrt, &format!("{}.mlp.down_proj.weight", p), h, inter)?;

            let lp_dst_attn_gain =
                load_f32_opt(pfrt, &format!("{}.lp_dst.attn_gain", p), cfg.max_loops * h)
                    .unwrap_or_else(|| vec![1.0f32; cfg.max_loops * h]);
            let lp_dst_mlp_gain =
                load_f32_opt(pfrt, &format!("{}.lp_dst.mlp_gain", p), cfg.max_loops * h)
                    .unwrap_or_else(|| vec![1.0f32; cfg.max_loops * h]);

            let dtr = ApexLayerDtr {
                q_proj: load_dtr_patch_opt(pfrt, &format!("{}.self_attn.q_proj", p), q_dim, h)?,
                k_proj: load_dtr_patch_opt(pfrt, &format!("{}.self_attn.k_proj", p), kv_dim, h)?,
                v_proj: load_dtr_patch_opt(pfrt, &format!("{}.self_attn.v_proj", p), kv_dim, h)?,
                o_proj: load_dtr_patch_opt(pfrt, &format!("{}.self_attn.o_proj", p), h, q_dim)?,
                gate_proj: load_dtr_patch_opt(pfrt, &format!("{}.mlp.gate_proj", p), inter, h)?,
                up_proj: load_dtr_patch_opt(pfrt, &format!("{}.mlp.up_proj", p), inter, h)?,
                down_proj: load_dtr_patch_opt(pfrt, &format!("{}.mlp.down_proj", p), h, inter)?,
            };

            layers.push(ApexLayer {
                input_layernorm,
                post_attention_layernorm,
                q_proj,
                k_proj,
                v_proj,
                o_proj,
                gate_proj,
                up_proj,
                down_proj,
                lp_dst_attn_gain,
                lp_dst_mlp_gain,
                dtr,
            });
        }

        // 6. Optional v2.5 `xHC-Flash` + `Block AttnRes`, `InfiLoop`, and `L-PRM` tensors
        let xhc = load_xhc_opt(pfrt, h)?;
        let infiloop_beta = load_f32_opt(pfrt, "infiloop.beta", 1)
            .map(|v| v[0].clamp(0.0, 0.99))
            .unwrap_or(0.0);
        let lprm_weights = load_lprm_opt(pfrt, h)?;

        let rope_inv_freq = build_rope_inv_freq(cfg.head_dim, cfg.rope_theta);

        Ok(Self {
            config: cfg,
            embed_tokens,
            lm_head,
            norm,
            sccbb_atoms,
            tah2_gate_weight,
            tah2_gate_bias,
            arloop_depth_q,
            clock_ode_lambda,
            atlas_bridge,
            layers,
            xhc,
            infiloop_beta,
            lprm_weights,
            rope_inv_freq,
        })
    }

    /// Construct a deterministic `TinyApexSmokeConfig` model initialized from `seed`.
    pub fn new_smoke(seed: u64) -> Self {
        Self::new_random(ApexConfig::tiny_smoke(), seed)
    }

    /// Construct a deterministic randomly initialized model for any valid `ApexConfig`.
    pub fn new_random(config: ApexConfig, seed: u64) -> Self {
        validate_apex_config(&config).expect("invalid ApexConfig");
        let mut rng = SplitMix64::new(seed);
        let h = config.hidden_size;
        let inter = config.intermediate_size;
        let q_dim = config.q_dim();
        let kv_dim = config.kv_dim();
        let cold_vocab = config.cold_vocab_size();
        let g_h = effective_group_size(h, 256);

        let emb_f32 = gen_f32_vec(&mut rng, config.vocab_size * h, 0.08);
        let embed_tokens = PackedQ4G256::pack(&emb_f32, config.vocab_size, h, g_h);

        let hot_ids: Vec<usize> = (0..config.hot_vocab_size).collect();
        let cold_ids: Vec<usize> = (config.hot_vocab_size..config.vocab_size).collect();
        let hot_f32 = gen_f32_vec(&mut rng, config.hot_vocab_size * h, 0.12);
        let cold_f32 = gen_f32_vec(&mut rng, cold_vocab * h, 0.12);
        let lm_head = FtLmhHead {
            vocab_size: config.vocab_size,
            hot_ids,
            cold_ids,
            hot_weight: PackedQ6G256::pack(&hot_f32, config.hot_vocab_size, h, g_h),
            cold_weight: PackedQ4G256::pack(&cold_f32, cold_vocab, h, g_h),
            entropy_threshold: config.ft_lmh_entropy_threshold,
        };

        let norm = gen_norm_vec(&mut rng, h);
        let sccbb_atoms = ScCbbBank::deterministic_rademacher(config.sccbb_n_atoms, h, seed ^ 0x5CCBB);
        let tah2_gate_weight = gen_f32_vec(&mut rng, h + 4, 0.03);
        let tah2_gate_bias = 0.25f32;
        let arloop_depth_q = gen_f32_vec(&mut rng, (config.arloop_window + 1) * h, 0.05);
        let clock_ode_lambda = vec![0.12f32; config.num_hidden_layers];

        let atlas_bridge = UltraMemV2Bridge {
            query_proj: gen_f32_vec(&mut rng, ATLAS_QUERY_DIM * h, 0.05),
            gate_proj: gen_f32_vec(&mut rng, config.atlas_dim * h, 0.05),
            out_proj: gen_f32_vec(&mut rng, h * config.atlas_dim, 0.03),
            norm: gen_norm_vec(&mut rng, config.atlas_dim),
        };

        let mut layers = Vec::with_capacity(config.num_hidden_layers);
        for i in 0..config.num_hidden_layers {
            let is_boundary =
                config.boundary_guard_int4 && (i == 0 || i + 1 == config.num_hidden_layers);
            let mut mk_lin = |rows: usize, cols: usize, scale: f32| -> ApexLinear {
                if is_boundary {
                    let wf = gen_f32_vec(&mut rng, rows * cols, scale);
                    ApexLinear::Q4(PackedQ4G256::pack(&wf, rows, cols, effective_group_size(cols, 256)))
                } else {
                    ApexLinear::Bitcos(gen_bitcos(&mut rng, rows, cols, scale))
                }
            };

            let q_proj = mk_lin(q_dim, h, 0.05);
            let k_proj = mk_lin(kv_dim, h, 0.05);
            let v_proj = mk_lin(kv_dim, h, 0.05);
            let o_proj = mk_lin(h, q_dim, 0.05);
            let gate_proj = mk_lin(inter, h, 0.05);
            let up_proj = mk_lin(inter, h, 0.05);
            let down_proj = mk_lin(h, inter, 0.04);

            let lp_dst_attn_gain = vec![1.0f32; config.max_loops * h];
            let lp_dst_mlp_gain = vec![1.0f32; config.max_loops * h];

            layers.push(ApexLayer {
                input_layernorm: gen_norm_vec(&mut rng, h),
                post_attention_layernorm: gen_norm_vec(&mut rng, h),
                q_proj,
                k_proj,
                v_proj,
                o_proj,
                gate_proj,
                up_proj,
                down_proj,
                lp_dst_attn_gain,
                lp_dst_mlp_gain,
                dtr: ApexLayerDtr::default(),
            });
        }

        let rope_inv_freq = build_rope_inv_freq(config.head_dim, config.rope_theta);

        Self {
            config,
            embed_tokens,
            lm_head,
            norm,
            sccbb_atoms,
            tah2_gate_weight,
            tah2_gate_bias,
            arloop_depth_q,
            clock_ode_lambda,
            atlas_bridge,
            layers,
            xhc: None,
            infiloop_beta: 0.0,
            lprm_weights: None,
            rope_inv_freq,
        }
    }

    /// Activate v2.5 `xHC-Flash` (`N=16, k=4`) + Kimi `Block AttnRes` + `InfiLoop` anchored recurrence.
    pub fn enable_v25_xhc_infiloop(&mut self, infiloop_beta: f32, seed: u64) {
        self.xhc = Some(XhcFlashBlockAttnRes::new_identity_safe(
            self.config.hidden_size,
            XHC_DEFAULT_STREAMS,
            XHC_DEFAULT_K_ACTIVE,
            seed,
        ));
        self.infiloop_beta = infiloop_beta.clamp(0.0, 0.99);
    }

    /// Build a dequantized FP32 embedding bank for training-free `Soft Thinking`.
    pub fn build_hot_embed_bank(&self) -> HotEmbedBank {
        let full_vocab = self.config.vocab_size <= 8192;
        HotEmbedBank::from_model(self, full_vocab)
    }

    /// Convert all `BITCOS` layers in place to L3-fast `I2_S` (preserving exact per-row scales).
    pub fn unpack_bitcos_to_i2s(&mut self) {
        for layer in &mut self.layers {
            layer.q_proj = layer.q_proj.to_l3_i2s();
            layer.k_proj = layer.k_proj.to_l3_i2s();
            layer.v_proj = layer.v_proj.to_l3_i2s();
            layer.o_proj = layer.o_proj.to_l3_i2s();
            layer.gate_proj = layer.gate_proj.to_l3_i2s();
            layer.up_proj = layer.up_proj.to_l3_i2s();
            layer.down_proj = layer.down_proj.to_l3_i2s();
        }
    }

    /// Serialize this model into a `.pfrt` v2 binary buffer matching `CONTRACT_APEX_V2.md` Section 2.
    pub fn to_pfrt_v2_bytes(&self) -> Result<Vec<u8>, PfrtV2Error> {
        let cfg = &self.config;
        let h = cfg.hidden_size;
        let mut writer = PfrtV2Writer::new(cfg.clone());

        writer.add_q4_g256(
            "embed_tokens.weight",
            self.embed_tokens.rows(),
            self.embed_tokens.cols(),
            self.embed_tokens.group_size(),
            self.embed_tokens.raw_bytes(),
        )?;

        let hot_ids_f32: Vec<f32> = self.lm_head.hot_ids.iter().map(|&id| id as f32).collect();
        writer.add_f32("lm_head.hot_ids", vec![hot_ids_f32.len()], &hot_ids_f32)?;

        let hot_raw = self.lm_head.hot_weight.to_raw_bytes();
        writer.add_q6_g256(
            "lm_head.hot_weight",
            self.lm_head.hot_weight.rows(),
            self.lm_head.hot_weight.cols(),
            self.lm_head.hot_weight.group_size(),
            &hot_raw,
        )?;

        writer.add_q4_g256(
            "lm_head.cold_weight",
            self.lm_head.cold_weight.rows(),
            self.lm_head.cold_weight.cols(),
            self.lm_head.cold_weight.group_size(),
            self.lm_head.cold_weight.raw_bytes(),
        )?;

        writer.add_f32("norm.weight", vec![h], &self.norm)?;
        writer.add_bit1(
            "sccbb.atoms",
            self.sccbb_atoms.n_atoms(),
            self.sccbb_atoms.dim(),
            self.sccbb_atoms.raw_bytes(),
        )?;
        writer.add_f32("tah2.gate.weight", vec![1, h + 4], &self.tah2_gate_weight)?;
        writer.add_f32("tah2.gate.bias", vec![1], &[self.tah2_gate_bias])?;
        writer.add_f32(
            "arloop.depth_q",
            vec![cfg.arloop_window + 1, h],
            &self.arloop_depth_q,
        )?;
        writer.add_f32(
            "clock_ode.lambda",
            vec![cfg.num_hidden_layers],
            &self.clock_ode_lambda,
        )?;
        writer.add_f32(
            "atlas.query_proj.weight",
            vec![ATLAS_QUERY_DIM, h],
            &self.atlas_bridge.query_proj,
        )?;
        writer.add_f32(
            "atlas.gate_proj.weight",
            vec![cfg.atlas_dim, h],
            &self.atlas_bridge.gate_proj,
        )?;
        writer.add_f32(
            "atlas.out_proj.weight",
            vec![h, cfg.atlas_dim],
            &self.atlas_bridge.out_proj,
        )?;
        writer.add_f32("atlas.norm.weight", vec![cfg.atlas_dim], &self.atlas_bridge.norm)?;

        for (i, layer) in self.layers.iter().enumerate() {
            let p = format!("layers.{}", i);
            writer.add_f32(
                format!("{}.input_layernorm.weight", p),
                vec![h],
                &layer.input_layernorm,
            )?;
            writer.add_f32(
                format!("{}.post_attention_layernorm.weight", p),
                vec![h],
                &layer.post_attention_layernorm,
            )?;
            write_apex_linear(&mut writer, format!("{}.self_attn.q_proj.weight", p), &layer.q_proj)?;
            write_apex_linear(&mut writer, format!("{}.self_attn.k_proj.weight", p), &layer.k_proj)?;
            write_apex_linear(&mut writer, format!("{}.self_attn.v_proj.weight", p), &layer.v_proj)?;
            write_apex_linear(&mut writer, format!("{}.self_attn.o_proj.weight", p), &layer.o_proj)?;
            write_apex_linear(&mut writer, format!("{}.mlp.gate_proj.weight", p), &layer.gate_proj)?;
            write_apex_linear(&mut writer, format!("{}.mlp.up_proj.weight", p), &layer.up_proj)?;
            write_apex_linear(&mut writer, format!("{}.mlp.down_proj.weight", p), &layer.down_proj)?;
            writer.add_f32(
                format!("{}.lp_dst.attn_gain", p),
                vec![cfg.max_loops, h],
                &layer.lp_dst_attn_gain,
            )?;
            writer.add_f32(
                format!("{}.lp_dst.mlp_gain", p),
                vec![cfg.max_loops, h],
                &layer.lp_dst_mlp_gain,
            )?;
            write_dtr_patch_opt(&mut writer, &format!("{}.self_attn.q_proj", p), &layer.dtr.q_proj)?;
            write_dtr_patch_opt(&mut writer, &format!("{}.self_attn.k_proj", p), &layer.dtr.k_proj)?;
            write_dtr_patch_opt(&mut writer, &format!("{}.self_attn.v_proj", p), &layer.dtr.v_proj)?;
            write_dtr_patch_opt(&mut writer, &format!("{}.self_attn.o_proj", p), &layer.dtr.o_proj)?;
            write_dtr_patch_opt(&mut writer, &format!("{}.mlp.gate_proj", p), &layer.dtr.gate_proj)?;
            write_dtr_patch_opt(&mut writer, &format!("{}.mlp.up_proj", p), &layer.dtr.up_proj)?;
            write_dtr_patch_opt(&mut writer, &format!("{}.mlp.down_proj", p), &layer.dtr.down_proj)?;
        }

        if let Some(ref xhc) = self.xhc {
            writer.add_f32(
                "xhc.mix_logits",
                vec![xhc.n_streams, xhc.n_streams],
                &xhc.mix_logits,
            )?;
            writer.add_f32("xhc.read_w", vec![xhc.n_streams], &xhc.read_w)?;
            writer.add_f32(
                "xhc.router_w",
                vec![xhc.n_streams, xhc.hidden_size],
                &xhc.router_w,
            )?;
            writer.add_f32("xhc.attnres_q", vec![xhc.hidden_size], &xhc.attnres_q)?;
        }
        if self.infiloop_beta > 0.0 {
            writer.add_f32("infiloop.beta", vec![1], &[self.infiloop_beta])?;
        }
        if let Some(ref lprm) = self.lprm_weights {
            writer.add_f32(
                "lprm.w1",
                vec![lprm.bottle_dim, lprm.hidden_size + 4],
                &lprm.w1,
            )?;
            writer.add_f32("lprm.b1", vec![lprm.bottle_dim], &lprm.b1)?;
            writer.add_f32("lprm.w2", vec![1, lprm.bottle_dim], &lprm.w2)?;
            writer.add_f32("lprm.b2", vec![1], &[lprm.b2])?;
        }

        writer.to_bytes()
    }

    /// Total parameter count held by this loaded runtime instance.
    pub fn total_parameters(&self) -> usize {
        let mut total = self.embed_tokens.rows() * self.embed_tokens.cols();
        total += self.lm_head.hot_weight.rows() * self.lm_head.hot_weight.cols();
        total += self.lm_head.cold_weight.rows() * self.lm_head.cold_weight.cols();
        total += self.norm.len();
        total += self.sccbb_atoms.n_atoms() * self.sccbb_atoms.dim();
        total += self.tah2_gate_weight.len() + 1;
        total += self.arloop_depth_q.len();
        total += self.clock_ode_lambda.len();
        total += self.atlas_bridge.query_proj.len()
            + self.atlas_bridge.gate_proj.len()
            + self.atlas_bridge.out_proj.len()
            + self.atlas_bridge.norm.len();
        for l in &self.layers {
            total += l.input_layernorm.len() + l.post_attention_layernorm.len();
            total += l.q_proj.rows() * l.q_proj.cols();
            total += l.k_proj.rows() * l.k_proj.cols();
            total += l.v_proj.rows() * l.v_proj.cols();
            total += l.o_proj.rows() * l.o_proj.cols();
            total += l.gate_proj.rows() * l.gate_proj.cols();
            total += l.up_proj.rows() * l.up_proj.cols();
            total += l.down_proj.rows() * l.down_proj.cols();
            total += l.lp_dst_attn_gain.len() + l.lp_dst_mlp_gain.len();
            total += l.dtr.total_extra_params();
        }
        if let Some(ref xhc) = self.xhc {
            total += xhc.param_count();
        }
        if let Some(ref lprm) = self.lprm_weights {
            total += lprm.w1.len() + lprm.b1.len() + lprm.w2.len() + 1;
        }
        total
    }

    /// Average `BITCOS` bits-per-weight across all `BITCOS` layers in this model.
    pub fn average_bitcos_bpw(&self) -> f64 {
        let mut total_bits = 0.0f64;
        let mut total_weights = 0usize;
        for l in &self.layers {
            let linears = [
                &l.q_proj,
                &l.k_proj,
                &l.v_proj,
                &l.o_proj,
                &l.gate_proj,
                &l.up_proj,
                &l.down_proj,
            ];
            for lin in &linears {
                if let ApexLinear::Bitcos(b) = lin {
                    total_bits += (b.row_stream().len() * 8) as f64;
                    total_weights += b.rows() * b.cols();
                }
            }
        }
        if total_weights == 0 {
            0.0
        } else {
            total_bits / (total_weights as f64)
        }
    }

    #[inline]
    fn phase_index(&self, pass_idx: usize, layer_idx: usize) -> usize {
        let n_phases = self.sccbb_atoms.num_virtual_phases().max(1);
        ((pass_idx - 1) * self.config.num_hidden_layers + layer_idx) % n_phases
    }

    /// Evaluate `TaH2` continuation probability and Atlas-Triggered Reflexive Looping flag.
    fn eval_tah2(
        &self,
        h: &[f32],
        pass_idx: usize,
        last_atlas: &AtlasQueryResult,
        h_probe_buf: &mut [f32],
    ) -> (f32, bool) {
        let h_dim = self.config.hidden_size;
        rmsnorm_into(h, &self.norm, RMS_NORM_EPS, h_probe_buf);
        let ent_probe = self.lm_head.hot_entropy_probe(h_probe_buf);

        let mut logit = dot_f32_1acc(&self.tah2_gate_weight[..h_dim], h_probe_buf) + self.tah2_gate_bias;
        logit += self.tah2_gate_weight[h_dim] * last_atlas.confidence;
        logit += self.tah2_gate_weight[h_dim + 1] * ((last_atlas.min_hamming as f32) / 256.0);
        logit += self.tah2_gate_weight[h_dim + 2]
            * (((pass_idx + 1) as f32) / (self.config.max_loops.max(1) as f32));
        logit += self.tah2_gate_weight[h_dim + 3] * ent_probe;

        let mut cont_prob = sigmoid_f32(logit);
        let atlas_reflex =
            last_atlas.had_conflict || (last_atlas.confidence < 0.35 && last_atlas.min_hamming > 64);
        if atlas_reflex {
            if cont_prob < 0.95 {
                cont_prob = 0.95;
            }
        }
        (cont_prob, atlas_reflex)
    }

    /// Single-token autoregressive forward pass returning full diagnostic telemetry.
    pub fn forward_token_detailed(
        &self,
        token_id: usize,
        cache: &mut ApexKvCache,
        k_loops: usize,
        adaptive_halt: bool,
        atlas: Option<&CrlemAuthorityBus>,
    ) -> ApexForwardOutput {
        self.forward_token_internal(token_id, cache, k_loops, adaptive_halt, false, atlas)
    }

    /// Single-token autoregressive forward pass returning vocabulary logits.
    pub fn forward_token(
        &self,
        token_id: usize,
        cache: &mut ApexKvCache,
        k_loops: usize,
        adaptive_halt: bool,
        atlas: Option<&CrlemAuthorityBus>,
    ) -> Vec<f32> {
        self.forward_token_internal(token_id, cache, k_loops, adaptive_halt, false, atlas)
            .logits
    }

    /// Training-Free `DAS Mature-V` shallow draft pass used by `LoopMax` (`k_draft = 1`):
    /// attends over Pass-2's `Mature-V` prefix Values (`0..pos`) while writing the temporary
    /// draft slot at `pos` (rewound in `O(1)` by `cache.truncate(base_pos)` prior to verification).
    pub fn forward_token_draft_mature_v(
        &self,
        token_id: usize,
        cache: &mut ApexKvCache,
        k_draft: usize,
        use_mature_v_prefix: bool,
        atlas: Option<&CrlemAuthorityBus>,
    ) -> Vec<f32> {
        self.forward_token_internal(
            token_id,
            cache,
            k_draft,
            false,
            use_mature_v_prefix,
            atlas,
        )
        .logits
    }

    /// Forward pass accepting an arbitrary continuous input embedding `h0` (used by `Soft Thinking`).
    pub fn forward_embed_detailed(
        &self,
        h0: Vec<f32>,
        cache: &mut ApexKvCache,
        k_loops: usize,
        adaptive_halt: bool,
        atlas: Option<&CrlemAuthorityBus>,
    ) -> ApexForwardOutput {
        self.forward_embed_internal(h0, cache, k_loops, adaptive_halt, false, atlas)
    }

    /// Autoregressive training-free `Soft Thinking` + Cold-Collapse Snap generator.
    pub fn generate_soft_thinking(
        &self,
        prompt: &[usize],
        max_tokens: usize,
        cfg: SoftThinkingConfig,
        atlas: Option<&CrlemAuthorityBus>,
    ) -> SoftThinkingRunResult {
        assert!(!prompt.is_empty(), "prompt must contain at least 1 token");
        let t0 = std::time::Instant::now();
        let cap = prompt.len() + max_tokens + 8;
        let mut cache = ApexKvCache::with_capacity(&self.config, cap);
        let bank = self.build_hot_embed_bank();

        for &tok in &prompt[..prompt.len() - 1] {
            let _ = self.forward_token(tok, &mut cache, cfg.k_loops, cfg.adaptive_halt, atlas);
        }

        let last_tid = prompt[prompt.len() - 1] % self.config.vocab_size;
        let mut cur_embed = vec![0.0f32; self.config.hidden_size];
        q4_g256_embed_row(&self.embed_tokens, last_tid, &mut cur_embed);

        let mut tokens = Vec::with_capacity(max_tokens);
        let mut continuous_steps = 0usize;
        let mut snapped_steps = 0usize;
        let mut sum_entropy = 0.0f64;

        for _ in 0..max_tokens {
            let out = self.forward_embed_detailed(
                cur_embed,
                &mut cache,
                cfg.k_loops,
                cfg.adaptive_halt,
                atlas,
            );
            let step = soft_thinking_step(
                &out.logits,
                &bank,
                cfg.top_k,
                cfg.temperature,
                cfg.cold_entropy_threshold,
            );
            tokens.push(step.top_token_id);
            sum_entropy += step.entropy as f64;
            if step.collapsed_to_discrete {
                snapped_steps += 1;
            } else {
                continuous_steps += 1;
            }
            cur_embed = step.concept_embed;
        }

        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let mean_entropy = if tokens.is_empty() {
            0.0
        } else {
            (sum_entropy / (tokens.len() as f64)) as f32
        };

        SoftThinkingRunResult {
            tokens,
            continuous_steps,
            snapped_steps,
            mean_entropy,
            elapsed_ms,
        }
    }

    fn forward_token_internal(
        &self,
        token_id: usize,
        cache: &mut ApexKvCache,
        k_loops: usize,
        adaptive_halt: bool,
        draft_attend_mature_prefix: bool,
        atlas: Option<&CrlemAuthorityBus>,
    ) -> ApexForwardOutput {
        let tid = token_id % self.config.vocab_size;
        let mut h0 = vec![0.0f32; self.config.hidden_size];
        q4_g256_embed_row(&self.embed_tokens, tid, &mut h0);
        self.forward_embed_internal(
            h0,
            cache,
            k_loops,
            adaptive_halt,
            draft_attend_mature_prefix,
            atlas,
        )
    }

    fn forward_embed_internal(
        &self,
        h0: Vec<f32>,
        cache: &mut ApexKvCache,
        k_loops: usize,
        adaptive_halt: bool,
        draft_attend_mature_prefix: bool,
        atlas: Option<&CrlemAuthorityBus>,
    ) -> ApexForwardOutput {
        let cfg = &self.config;
        let h_dim = cfg.hidden_size;
        assert_eq!(h0.len(), h_dim, "input embedding length must equal hidden_size");
        let inter = cfg.intermediate_size;
        let n_heads = cfg.num_attention_heads;
        let n_kv = cfg.num_key_value_heads;
        let head_dim = cfg.head_dim;
        let q_dim = cfg.q_dim();
        let kv_dim = cfg.kv_dim();
        let n_layers = cfg.num_hidden_layers;
        let k_budget = if self.infiloop_beta > 0.0 {
            k_loops.max(1)
        } else {
            k_loops.max(1).min(cfg.max_loops)
        };
        let min_loops = cfg.num_loops_base.min(k_budget).max(1);
        let pos = cache.seq_len();

        let mut h = h0.clone();

        // Optional v2.5 `xHC-Flash` stream state + Kimi `Block AttnRes` block history
        let mut xhc_streams = self.xhc.as_ref().map(|xhc| xhc.init_streams(&h0));
        let mut xhc_scratch = self
            .xhc
            .as_ref()
            .map(|xhc| vec![0.0f32; xhc.n_streams * h_dim]);
        let mut xhc_h_entry = vec![0.0f32; h_dim];
        let mut xhc_delta = vec![0.0f32; h_dim];
        let mut block_outputs: Vec<Vec<f32>> = if self.xhc.is_some() {
            let mut v = Vec::with_capacity(k_budget + 1);
            v.push(h0.clone());
            v
        } else {
            Vec::new()
        };

        // Reusable zero-allocation scratch buffers
        let mut x_norm = vec![0.0f32; h_dim];
        let mut q = vec![0.0f32; q_dim];
        let mut k_vec = vec![0.0f32; kv_dim];
        let mut v_vec = vec![0.0f32; kv_dim];
        let mut k_cur_blend = vec![0.0f32; kv_dim];
        let mut attn_ctx = vec![0.0f32; q_dim];
        let mut attn_out = vec![0.0f32; h_dim];
        let mut m_norm = vec![0.0f32; h_dim];
        let mut mlp_gate = vec![0.0f32; inter];
        let mut mlp_up = vec![0.0f32; inter];
        let mut mlp_act = vec![0.0f32; inter];
        let mut mlp_out = vec![0.0f32; h_dim];
        let mut scores_buf = vec![0.0f32; pos + 1];
        let mut h_probe = vec![0.0f32; h_dim];
        let mut depth_scores = vec![0.0f32; cfg.arloop_window + 1];
        let mut h_mixed = vec![0.0f32; h_dim];
        let mut depth_history: Vec<Vec<f32>> = Vec::with_capacity(cfg.arloop_window + 1);

        let (rope_cos, rope_sin) = compute_rope_cos_sin(&self.rope_inv_freq, pos);

        let mut last_atlas = default_atlas_result();
        let mut loops_executed = 0usize;
        let mut last_cont_prob = 1.0f32;
        let mut atlas_reflex_triggers = 0usize;

        // 2. Looped PFR-T-Apex forward passes (`p = 0 .. k_budget`)
        for p in 0..k_budget {
            loops_executed = p + 1;

            // 2a. LOOM decaying input re-injection / `InfiLoop` anchored recurrence (`p >= 1`)
            if p >= 1 {
                if self.infiloop_beta > 0.0 {
                    let beta = self.infiloop_beta;
                    let one_minus = 1.0f32 - beta;
                    if let (Some(ref xhc), Some(ref mut streams)) = (&self.xhc, &mut xhc_streams) {
                        for s in 0..xhc.n_streams {
                            let off = s * h_dim;
                            if s == 0 {
                                for i in 0..h_dim {
                                    streams[off + i] = one_minus * streams[off + i] + beta * h0[i];
                                }
                            } else {
                                for i in 0..h_dim {
                                    streams[off + i] *= one_minus;
                                }
                            }
                        }
                        xhc.dense_read(streams, &mut h);
                    } else {
                        for i in 0..h_dim {
                            h[i] = one_minus * h[i] + beta * h0[i];
                        }
                    }
                } else {
                    let g_t = 0.25f32 * LOOM_DECAY_INIT.powi((p - 1) as i32);
                    let one_minus = 1.0f32 - g_t;
                    for i in 0..h_dim {
                        h[i] = one_minus * h[i] + g_t * h0[i];
                    }
                    if let (Some(ref xhc), Some(ref mut streams)) = (&self.xhc, &mut xhc_streams) {
                        for i in 0..h_dim {
                            streams[i] = one_minus * streams[i] + g_t * h0[i];
                        }
                        xhc.dense_read(streams, &mut h);
                    }
                }
            }

            // 2b. UltraMemV2 SiLU-gated `.tfat-v2` + `CRLEM-v2` injection at entry (p==0) & milestones (p % 4 == 0)
            if p == 0 || (p % ATLAS_MILESTONE_STRIDE == 0) {
                if let Some(bus) = atlas {
                    if self.xhc.is_some() {
                        xhc_h_entry.copy_from_slice(&h);
                    }
                    last_atlas = self.atlas_bridge.inject_single(&mut h, cfg.atlas_dim, bus);
                    if let (Some(ref xhc), Some(ref mut streams), Some(ref mut scratch)) =
                        (&self.xhc, &mut xhc_streams, &mut xhc_scratch)
                    {
                        for i in 0..h_dim {
                            xhc_delta[i] = h[i] - xhc_h_entry[i];
                        }
                        xhc.sparse_write_and_mix(streams, &xhc_delta, scratch);
                        xhc.dense_read(streams, &mut h);
                    }
                }
            }

            // 2c. Traverse all physical layers
            for l_idx in 0..n_layers {
                let layer = &self.layers[l_idx];
                let lambda_l = self.clock_ode_lambda[l_idx].max(0.0);
                let alpha_l = (1.0f32 - lambda_l / (k_budget as f32)).clamp(0.1, 1.0);
                let phase_triple = if p == 0 {
                    None
                } else {
                    Some(self.sccbb_atoms.triple_for_phase(self.phase_index(p, l_idx)))
                };
                let lp_slot = p.min(cfg.max_loops - 1);
                let attn_gain = &layer.lp_dst_attn_gain[lp_slot * h_dim..(lp_slot + 1) * h_dim];
                let mlp_gain = &layer.lp_dst_mlp_gain[lp_slot * h_dim..(lp_slot + 1) * h_dim];

                if let (Some(ref xhc), Some(ref streams)) = (&self.xhc, &xhc_streams) {
                    xhc.dense_read(streams, &mut h);
                    xhc_h_entry.copy_from_slice(&h);
                }

                // Attention Pre-Norm + Q projection (SC-CBB input sign fold + optional DTR-1%)
                rmsnorm_into(&h, &layer.input_layernorm, RMS_NORM_EPS, &mut x_norm);
                layer.q_proj.matvec_with_dtr(
                    &x_norm,
                    phase_triple.as_ref(),
                    None,
                    None,
                    layer.dtr.q_proj.as_ref(),
                    &mut q,
                );
                apply_rope_cached(&mut q, n_heads, head_dim, &rope_cos, &rope_sin);

                // Zero-Growth ResidualQuant + Mature-V KV policy
                if p == 0 {
                    layer.k_proj.matvec_with_dtr(
                        &x_norm,
                        phase_triple.as_ref(),
                        None,
                        None,
                        layer.dtr.k_proj.as_ref(),
                        &mut k_vec,
                    );
                    apply_rope_cached(&mut k_vec, n_kv, head_dim, &rope_cos, &rope_sin);
                    layer.v_proj.matvec_with_dtr(
                        &x_norm,
                        phase_triple.as_ref(),
                        None,
                        None,
                        layer.dtr.v_proj.as_ref(),
                        &mut v_vec,
                    );
                    cache.write_pass0_slot(l_idx, pos, &k_vec, &v_vec);

                    if draft_attend_mature_prefix {
                        // Training-Free DAS Mature-V: K=1 draft attends over Pass-2's Mature-V prefix!
                        gqa_attention_single(
                            &q,
                            cache,
                            l_idx,
                            pos,
                            n_heads,
                            n_kv,
                            head_dim,
                            KvReadMode::Mature,
                            None,
                            &mut scores_buf,
                            &mut attn_ctx,
                        );
                    } else {
                        gqa_attention_single(
                            &q,
                            cache,
                            l_idx,
                            pos,
                            n_heads,
                            n_kv,
                            head_dim,
                            KvReadMode::Pass0ResidualQuant,
                            None,
                            &mut scores_buf,
                            &mut attn_ctx,
                        );
                    }
                } else if p == 1 {
                    layer.k_proj.matvec_with_dtr(
                        &x_norm,
                        phase_triple.as_ref(),
                        None,
                        None,
                        layer.dtr.k_proj.as_ref(),
                        &mut k_vec,
                    );
                    apply_rope_cached(&mut k_vec, n_kv, head_dim, &rope_cos, &rope_sin);
                    layer.v_proj.matvec_with_dtr(
                        &x_norm,
                        phase_triple.as_ref(),
                        None,
                        None,
                        layer.dtr.v_proj.as_ref(),
                        &mut v_vec,
                    );
                    cache.write_mature_slot(l_idx, pos, &k_vec, &v_vec);

                    gqa_attention_single(
                        &q,
                        cache,
                        l_idx,
                        pos,
                        n_heads,
                        n_kv,
                        head_dim,
                        KvReadMode::Mature,
                        None,
                        &mut scores_buf,
                        &mut attn_ctx,
                    );
                } else {
                    // Pass p >= 2: Mature-V zero-growth KV sharing (reuses Pass-2 V directly!)
                    layer.k_proj.matvec_with_dtr(
                        &x_norm,
                        phase_triple.as_ref(),
                        None,
                        None,
                        layer.dtr.k_proj.as_ref(),
                        &mut k_vec,
                    );
                    apply_rope_cached(&mut k_vec, n_kv, head_dim, &rope_cos, &rope_sin);
                    let k_anchor = cache.mature_key_at(l_idx, pos);
                    for j in 0..kv_dim {
                        k_cur_blend[j] = 0.5f32 * k_vec[j] + 0.5f32 * k_anchor[j];
                    }
                    gqa_attention_single(
                        &q,
                        cache,
                        l_idx,
                        pos,
                        n_heads,
                        n_kv,
                        head_dim,
                        KvReadMode::Mature,
                        Some(&k_cur_blend),
                        &mut scores_buf,
                        &mut attn_ctx,
                    );
                }

                // Output projection with fused SC-CBB output sign fold + LP-DST attn_gain + DTR-1%
                layer.o_proj.matvec_with_dtr(
                    &attn_ctx,
                    None,
                    phase_triple.as_ref(),
                    Some(attn_gain),
                    layer.dtr.o_proj.as_ref(),
                    &mut attn_out,
                );
                // Clocked Neural ODE step-scaled retention update
                for i in 0..h_dim {
                    h[i] = alpha_l * h[i] + attn_out[i];
                }

                // MLP SwiGLU sublayer with SC-CBB + LP-DST mlp_gain + DTR-1% + Clocked ODE
                rmsnorm_into(&h, &layer.post_attention_layernorm, RMS_NORM_EPS, &mut m_norm);
                layer.gate_proj.matvec_with_dtr(
                    &m_norm,
                    phase_triple.as_ref(),
                    None,
                    None,
                    layer.dtr.gate_proj.as_ref(),
                    &mut mlp_gate,
                );
                layer.up_proj.matvec_with_dtr(
                    &m_norm,
                    phase_triple.as_ref(),
                    None,
                    None,
                    layer.dtr.up_proj.as_ref(),
                    &mut mlp_up,
                );
                silu_mul_into(&mlp_gate, &mlp_up, &mut mlp_act);
                layer.down_proj.matvec_with_dtr(
                    &mlp_act,
                    None,
                    phase_triple.as_ref(),
                    Some(mlp_gain),
                    layer.dtr.down_proj.as_ref(),
                    &mut mlp_out,
                );
                for i in 0..h_dim {
                    h[i] = alpha_l * h[i] + mlp_out[i];
                }

                // Optional `xHC-Flash` sparse top-4 stream update + Sinkhorn Birkhoff mixing
                if let (Some(ref xhc), Some(ref mut streams), Some(ref mut scratch)) =
                    (&self.xhc, &mut xhc_streams, &mut xhc_scratch)
                {
                    for i in 0..h_dim {
                        xhc_delta[i] = h[i] - xhc_h_entry[i];
                    }
                    xhc.sparse_write_and_mix(streams, &xhc_delta, scratch);
                    xhc.dense_read(streams, &mut h);
                }
            }

            // 2c-bis. Optional Kimi `Block AttnRes` depth softmax aggregation across pass blocks
            if let Some(ref xhc) = self.xhc {
                block_outputs.push(h.clone());
                xhc.block_attnres_aggregate(&block_outputs, &mut h_mixed);
                if let Some(ref mut streams) = xhc_streams {
                    for i in 0..h_dim {
                        let delta = 0.5f32 * (h_mixed[i] - h[i]);
                        h[i] += delta;
                        streams[i] += delta;
                    }
                } else {
                    for i in 0..h_dim {
                        h[i] = 0.5f32 * h[i] + 0.5f32 * h_mixed[i];
                    }
                }
            }

            // 2d. ARLoop W=4 sliding-window depth attention
            apply_arloop_step(
                &mut h,
                &mut depth_history,
                &self.arloop_depth_q,
                cfg.arloop_window,
                &mut depth_scores,
                &mut h_mixed,
            );

            // 2e. TaH2 Adaptive Halting + Atlas-Triggered Reflexive Looping
            if adaptive_halt {
                let (cont_prob, atlas_reflex) =
                    self.eval_tah2(&h, p, &last_atlas, &mut h_probe);
                last_cont_prob = cont_prob;
                if atlas_reflex {
                    atlas_reflex_triggers += 1;
                }
                if loops_executed >= min_loops && !atlas_reflex && cont_prob < TAH2_HALT_THRESHOLD {
                    break;
                }
            }
        }

        cache.seq_len = pos + 1;

        // 3. Final RMSNorm + FT-LMH Frequency-Tiered lm_head
        rmsnorm_into(&h, &self.norm, RMS_NORM_EPS, &mut h_probe);
        let lmh_out = self.lm_head.project(&h_probe, false);

        ApexForwardOutput {
            logits: lmh_out.logits,
            loops_executed,
            tah2_last_cont_prob: last_cont_prob,
            atlas_reflex_triggers,
            ft_lmh_hot_entropy: lmh_out.hot_entropy,
            ft_lmh_used_cold: lmh_out.used_cold_fallback,
            tah2_hidden_state: h_probe,
            atlas_confidence: last_atlas.confidence,
        }
    }

    /// 8-lane loop-folded batched forward pass (`forward_batch8_loopfold`), dispatching every
    /// ternary projection to `bitcos_loopfold_b8_matvec` / `loopfold_b8_matvec` and FP32 Atlas
    /// projections to `matvec8_f32`!
    ///
    /// Evaluates 8 consecutive causal sequence tokens `tokens[0..8]` at positions
    /// `base_pos .. base_pos + 8`, achieving **literal `0.00e0` max diff parity** with 8 serial
    /// calls to `forward_token`!
    pub fn forward_batch8_loopfold(
        &self,
        tokens: [usize; 8],
        cache: &mut ApexKvCache,
        k_loops: usize,
        adaptive_halt: bool,
        atlas: Option<&CrlemAuthorityBus>,
    ) -> [Vec<f32>; 8] {
        let outputs = self.forward_batch8_detailed(tokens, cache, k_loops, adaptive_halt, atlas);
        let mut it = outputs.into_iter().map(|o| o.logits);
        [
            it.next().unwrap(),
            it.next().unwrap(),
            it.next().unwrap(),
            it.next().unwrap(),
            it.next().unwrap(),
            it.next().unwrap(),
            it.next().unwrap(),
            it.next().unwrap(),
        ]
    }

    /// Detailed 8-lane batched forward pass returning per-lane `FT-LMH` and `TaH2` telemetry.
    pub fn forward_batch8_detailed(
        &self,
        tokens: [usize; 8],
        cache: &mut ApexKvCache,
        k_loops: usize,
        adaptive_halt: bool,
        atlas: Option<&CrlemAuthorityBus>,
    ) -> [ApexForwardOutput; 8] {
        let cfg = &self.config;
        let h_dim = cfg.hidden_size;
        let inter = cfg.intermediate_size;
        let n_heads = cfg.num_attention_heads;
        let n_kv = cfg.num_key_value_heads;
        let head_dim = cfg.head_dim;
        let q_dim = cfg.q_dim();
        let kv_dim = cfg.kv_dim();
        let n_layers = cfg.num_hidden_layers;
        let k_budget = if self.infiloop_beta > 0.0 {
            k_loops.max(1)
        } else {
            k_loops.max(1).min(cfg.max_loops)
        };
        let min_loops = cfg.num_loops_base.min(k_budget).max(1);
        let base_pos = cache.seq_len();

        let rope_tables: Vec<(Vec<f32>, Vec<f32>)> = (0..8)
            .map(|lane| compute_rope_cos_sin(&self.rope_inv_freq, base_pos + lane))
            .collect();

        // 1. Q4_G256 Embeddings for all 8 tokens
        let mut h0 = make_arr8_vec(h_dim);
        let mut h = make_arr8_vec(h_dim);
        for lane in 0..8 {
            let tid = tokens[lane] % cfg.vocab_size;
            q4_g256_embed_row(&self.embed_tokens, tid, &mut h0[lane]);
            h[lane].copy_from_slice(&h0[lane]);
        }

        // Optional v2.5 `xHC-Flash` per-lane stream state + Kimi `Block AttnRes` history
        let mut xhc_streams: Option<Vec<Vec<f32>>> = self
            .xhc
            .as_ref()
            .map(|xhc| (0..8).map(|lane| xhc.init_streams(&h0[lane])).collect());
        let mut xhc_scratch = self
            .xhc
            .as_ref()
            .map(|xhc| vec![0.0f32; xhc.n_streams * h_dim]);
        let mut xhc_h_entry = make_arr8_vec(h_dim);
        let mut xhc_delta = vec![0.0f32; h_dim];
        let mut block_outputs: Vec<Vec<Vec<f32>>> = if self.xhc.is_some() {
            (0..8)
                .map(|lane| {
                    let mut v = Vec::with_capacity(k_budget + 1);
                    v.push(h0[lane].clone());
                    v
                })
                .collect()
        } else {
            Vec::new()
        };

        // Reusable zero-allocation 8-lane scratch buffers
        let mut x_norm = make_arr8_vec(h_dim);
        let mut q_arr = make_arr8_vec(q_dim);
        let mut k_arr = make_arr8_vec(kv_dim);
        let mut v_arr = make_arr8_vec(kv_dim);
        let mut k_cur_blend = vec![0.0f32; kv_dim];
        let mut attn_ctx = make_arr8_vec(q_dim);
        let mut attn_out = make_arr8_vec(h_dim);
        let mut m_norm = make_arr8_vec(h_dim);
        let mut mlp_gate = make_arr8_vec(inter);
        let mut mlp_up = make_arr8_vec(inter);
        let mut mlp_act = make_arr8_vec(inter);
        let mut mlp_out = make_arr8_vec(h_dim);
        let mut h_probe = make_arr8_vec(h_dim);
        let mut scores_buf = vec![0.0f32; base_pos + 8];
        let mut depth_scores = vec![0.0f32; cfg.arloop_window + 1];
        let mut h_mixed = vec![0.0f32; h_dim];

        let mut depth_histories: Vec<Vec<Vec<f32>>> = (0..8)
            .map(|_| Vec::with_capacity(cfg.arloop_window + 1))
            .collect();
        let mut last_atlas: [AtlasQueryResult; 8] = [
            default_atlas_result(),
            default_atlas_result(),
            default_atlas_result(),
            default_atlas_result(),
            default_atlas_result(),
            default_atlas_result(),
            default_atlas_result(),
            default_atlas_result(),
        ];
        let mut halted = [false; 8];
        let mut loops_executed = [0usize; 8];
        let mut last_cont_prob = [1.0f32; 8];
        let mut atlas_reflex_triggers = [0usize; 8];

        // 2. Looped PFR-T-Apex forward passes (`p = 0 .. k_budget`)
        for p in 0..k_budget {
            for lane in 0..8 {
                if !halted[lane] {
                    loops_executed[lane] = p + 1;
                }
            }

            // 2a. LOOM decaying input re-injection / `InfiLoop` anchored recurrence (`p >= 1`)
            if p >= 1 {
                if self.infiloop_beta > 0.0 {
                    let beta = self.infiloop_beta;
                    let one_minus = 1.0f32 - beta;
                    for lane in 0..8 {
                        if halted[lane] {
                            continue;
                        }
                        if let (Some(ref xhc), Some(ref mut streams_all)) =
                            (&self.xhc, &mut xhc_streams)
                        {
                            let streams = &mut streams_all[lane];
                            for s in 0..xhc.n_streams {
                                let off = s * h_dim;
                                if s == 0 {
                                    for i in 0..h_dim {
                                        streams[off + i] =
                                            one_minus * streams[off + i] + beta * h0[lane][i];
                                    }
                                } else {
                                    for i in 0..h_dim {
                                        streams[off + i] *= one_minus;
                                    }
                                }
                            }
                            xhc.dense_read(streams, &mut h[lane]);
                        } else {
                            for i in 0..h_dim {
                                h[lane][i] = one_minus * h[lane][i] + beta * h0[lane][i];
                            }
                        }
                    }
                } else {
                    let g_t = 0.25f32 * LOOM_DECAY_INIT.powi((p - 1) as i32);
                    let one_minus = 1.0f32 - g_t;
                    for lane in 0..8 {
                        if halted[lane] {
                            continue;
                        }
                        for i in 0..h_dim {
                            h[lane][i] = one_minus * h[lane][i] + g_t * h0[lane][i];
                        }
                        if let (Some(ref xhc), Some(ref mut streams_all)) =
                            (&self.xhc, &mut xhc_streams)
                        {
                            let streams = &mut streams_all[lane];
                            for i in 0..h_dim {
                                streams[i] = one_minus * streams[i] + g_t * h0[lane][i];
                            }
                            xhc.dense_read(streams, &mut h[lane]);
                        }
                    }
                }
            }

            // 2b. UltraMemV2 SiLU-gated `.tfat-v2` + `CRLEM-v2` injection at entry & milestones
            if p == 0 || (p % ATLAS_MILESTONE_STRIDE == 0) {
                if let Some(bus) = atlas {
                    if self.xhc.is_some() {
                        for lane in 0..8 {
                            if !halted[lane] {
                                xhc_h_entry[lane].copy_from_slice(&h[lane]);
                            }
                        }
                    }
                    let res8 = self
                        .atlas_bridge
                        .inject_batch8(&mut h, halted, cfg.atlas_dim, bus);
                    for lane in 0..8 {
                        if !halted[lane] {
                            last_atlas[lane] = res8[lane].clone();
                            if let (
                                Some(ref xhc),
                                Some(ref mut streams_all),
                                Some(ref mut scratch),
                            ) = (&self.xhc, &mut xhc_streams, &mut xhc_scratch)
                            {
                                for i in 0..h_dim {
                                    xhc_delta[i] = h[lane][i] - xhc_h_entry[lane][i];
                                }
                                xhc.sparse_write_and_mix(
                                    &mut streams_all[lane],
                                    &xhc_delta,
                                    scratch,
                                );
                                xhc.dense_read(&streams_all[lane], &mut h[lane]);
                            }
                        }
                    }
                }
            }

            // 2c. Traverse all physical layers via 8-lane `bitcos_loopfold_b8_matvec` / `loopfold_b8_matvec`
            for l_idx in 0..n_layers {
                let layer = &self.layers[l_idx];
                let lambda_l = self.clock_ode_lambda[l_idx].max(0.0);
                let alpha_l = (1.0f32 - lambda_l / (k_budget as f32)).clamp(0.1, 1.0);
                let (phase_bank, phases8) = if p == 0 {
                    (None, [0usize; 8])
                } else {
                    (Some(&self.sccbb_atoms), [self.phase_index(p, l_idx); 8])
                };
                let lp_slot = p.min(cfg.max_loops - 1);
                let attn_gain = &layer.lp_dst_attn_gain[lp_slot * h_dim..(lp_slot + 1) * h_dim];
                let mlp_gain = &layer.lp_dst_mlp_gain[lp_slot * h_dim..(lp_slot + 1) * h_dim];
                let attn_gains8 = [attn_gain; 8];
                let mlp_gains8 = [mlp_gain; 8];

                for lane in 0..8 {
                    if halted[lane] {
                        continue;
                    }
                    if let (Some(ref xhc), Some(ref streams_all)) = (&self.xhc, &xhc_streams) {
                        xhc.dense_read(&streams_all[lane], &mut h[lane]);
                        xhc_h_entry[lane].copy_from_slice(&h[lane]);
                    }
                    rmsnorm_into(&h[lane], &layer.input_layernorm, RMS_NORM_EPS, &mut x_norm[lane]);
                }

                // Q, K, (and V for p <= 1) projections across all 8 lanes (+ optional DTR-1%)
                {
                    let x_refs: [&[f32]; 8] = [
                        &x_norm[0], &x_norm[1], &x_norm[2], &x_norm[3], &x_norm[4], &x_norm[5],
                        &x_norm[6], &x_norm[7],
                    ];
                    let [ref mut q0, ref mut q1, ref mut q2, ref mut q3, ref mut q4, ref mut q5, ref mut q6, ref mut q7] =
                        q_arr;
                    layer.q_proj.matvec_batch8_with_dtr(
                        x_refs,
                        phase_bank,
                        phases8,
                        None,
                        phases8,
                        None,
                        layer.dtr.q_proj.as_ref(),
                        [q0, q1, q2, q3, q4, q5, q6, q7],
                    );

                    let [ref mut k0, ref mut k1, ref mut k2, ref mut k3, ref mut k4, ref mut k5, ref mut k6, ref mut k7] =
                        k_arr;
                    layer.k_proj.matvec_batch8_with_dtr(
                        x_refs,
                        phase_bank,
                        phases8,
                        None,
                        phases8,
                        None,
                        layer.dtr.k_proj.as_ref(),
                        [k0, k1, k2, k3, k4, k5, k6, k7],
                    );

                    if p <= 1 {
                        let [ref mut v0, ref mut v1, ref mut v2, ref mut v3, ref mut v4, ref mut v5, ref mut v6, ref mut v7] =
                            v_arr;
                        layer.v_proj.matvec_batch8_with_dtr(
                            x_refs,
                            phase_bank,
                            phases8,
                            None,
                            phases8,
                            None,
                            layer.dtr.v_proj.as_ref(),
                            [v0, v1, v2, v3, v4, v5, v6, v7],
                        );
                    }
                }

                // Apply RoPE & write KV slots for active lanes
                for lane in 0..8 {
                    if halted[lane] {
                        continue;
                    }
                    let pos = base_pos + lane;
                    apply_rope_cached(
                        &mut q_arr[lane],
                        n_heads,
                        head_dim,
                        &rope_tables[lane].0,
                        &rope_tables[lane].1,
                    );
                    apply_rope_cached(
                        &mut k_arr[lane],
                        n_kv,
                        head_dim,
                        &rope_tables[lane].0,
                        &rope_tables[lane].1,
                    );
                    if p == 0 {
                        cache.write_pass0_slot(l_idx, pos, &k_arr[lane], &v_arr[lane]);
                    } else if p == 1 {
                        cache.write_mature_slot(l_idx, pos, &k_arr[lane], &v_arr[lane]);
                    }
                }

                // Causal GQA attention across all 8 lanes
                for lane in 0..8 {
                    if halted[lane] {
                        continue;
                    }
                    let pos = base_pos + lane;
                    if p == 0 {
                        gqa_attention_single(
                            &q_arr[lane],
                            cache,
                            l_idx,
                            pos,
                            n_heads,
                            n_kv,
                            head_dim,
                            KvReadMode::Pass0ResidualQuant,
                            None,
                            &mut scores_buf,
                            &mut attn_ctx[lane],
                        );
                    } else if p == 1 {
                        gqa_attention_single(
                            &q_arr[lane],
                            cache,
                            l_idx,
                            pos,
                            n_heads,
                            n_kv,
                            head_dim,
                            KvReadMode::Mature,
                            None,
                            &mut scores_buf,
                            &mut attn_ctx[lane],
                        );
                    } else {
                        let k_anchor = cache.mature_key_at(l_idx, pos);
                        for j in 0..kv_dim {
                            k_cur_blend[j] = 0.5f32 * k_arr[lane][j] + 0.5f32 * k_anchor[j];
                        }
                        gqa_attention_single(
                            &q_arr[lane],
                            cache,
                            l_idx,
                            pos,
                            n_heads,
                            n_kv,
                            head_dim,
                            KvReadMode::Mature,
                            Some(&k_cur_blend),
                            &mut scores_buf,
                            &mut attn_ctx[lane],
                        );
                    }
                }

                // O projection with fused SC-CBB output sign fold + LP-DST attn_gain + DTR-1%
                {
                    let [ref mut o0, ref mut o1, ref mut o2, ref mut o3, ref mut o4, ref mut o5, ref mut o6, ref mut o7] =
                        attn_out;
                    layer.o_proj.matvec_batch8_with_dtr(
                        [
                            &attn_ctx[0],
                            &attn_ctx[1],
                            &attn_ctx[2],
                            &attn_ctx[3],
                            &attn_ctx[4],
                            &attn_ctx[5],
                            &attn_ctx[6],
                            &attn_ctx[7],
                        ],
                        None,
                        phases8,
                        phase_bank,
                        phases8,
                        Some(attn_gains8),
                        layer.dtr.o_proj.as_ref(),
                        [o0, o1, o2, o3, o4, o5, o6, o7],
                    );
                }

                // Clocked ODE attention residual + MLP Pre-Norm
                for lane in 0..8 {
                    if halted[lane] {
                        continue;
                    }
                    let hl = &mut h[lane];
                    let ao = &attn_out[lane];
                    for i in 0..h_dim {
                        hl[i] = alpha_l * hl[i] + ao[i];
                    }
                    rmsnorm_into(hl, &layer.post_attention_layernorm, RMS_NORM_EPS, &mut m_norm[lane]);
                }

                // SwiGLU gate_proj + up_proj across all 8 lanes (parallelized via rayon::join for H >= 512)
                {
                    let m_refs: [&[f32]; 8] = [
                        &m_norm[0], &m_norm[1], &m_norm[2], &m_norm[3], &m_norm[4], &m_norm[5],
                        &m_norm[6], &m_norm[7],
                    ];
                    let [ref mut g0, ref mut g1, ref mut g2, ref mut g3, ref mut g4, ref mut g5, ref mut g6, ref mut g7] =
                        mlp_gate;
                    let [ref mut u0, ref mut u1, ref mut u2, ref mut u3, ref mut u4, ref mut u5, ref mut u6, ref mut u7] =
                        mlp_up;
                    if h_dim >= 512 {
                        rayon::join(
                            || {
                                layer.gate_proj.matvec_batch8_with_dtr(
                                    m_refs,
                                    phase_bank,
                                    phases8,
                                    None,
                                    phases8,
                                    None,
                                    layer.dtr.gate_proj.as_ref(),
                                    [g0, g1, g2, g3, g4, g5, g6, g7],
                                );
                            },
                            || {
                                layer.up_proj.matvec_batch8_with_dtr(
                                    m_refs,
                                    phase_bank,
                                    phases8,
                                    None,
                                    phases8,
                                    None,
                                    layer.dtr.up_proj.as_ref(),
                                    [u0, u1, u2, u3, u4, u5, u6, u7],
                                );
                            },
                        );
                    } else {
                        layer.gate_proj.matvec_batch8_with_dtr(
                            m_refs,
                            phase_bank,
                            phases8,
                            None,
                            phases8,
                            None,
                            layer.dtr.gate_proj.as_ref(),
                            [g0, g1, g2, g3, g4, g5, g6, g7],
                        );
                        layer.up_proj.matvec_batch8_with_dtr(
                            m_refs,
                            phase_bank,
                            phases8,
                            None,
                            phases8,
                            None,
                            layer.dtr.up_proj.as_ref(),
                            [u0, u1, u2, u3, u4, u5, u6, u7],
                        );
                    }
                }

                for lane in 0..8 {
                    if halted[lane] {
                        continue;
                    }
                    silu_mul_into(&mlp_gate[lane], &mlp_up[lane], &mut mlp_act[lane]);
                }

                // SwiGLU down_proj with fused SC-CBB output sign fold + LP-DST mlp_gain + DTR-1%
                {
                    let [ref mut d0, ref mut d1, ref mut d2, ref mut d3, ref mut d4, ref mut d5, ref mut d6, ref mut d7] =
                        mlp_out;
                    layer.down_proj.matvec_batch8_with_dtr(
                        [
                            &mlp_act[0],
                            &mlp_act[1],
                            &mlp_act[2],
                            &mlp_act[3],
                            &mlp_act[4],
                            &mlp_act[5],
                            &mlp_act[6],
                            &mlp_act[7],
                        ],
                        None,
                        phases8,
                        phase_bank,
                        phases8,
                        Some(mlp_gains8),
                        layer.dtr.down_proj.as_ref(),
                        [d0, d1, d2, d3, d4, d5, d6, d7],
                    );
                }

                // Clocked ODE MLP residual + optional `xHC-Flash` sparse stream update & Birkhoff mix
                for lane in 0..8 {
                    if halted[lane] {
                        continue;
                    }
                    let hl = &mut h[lane];
                    let mo = &mlp_out[lane];
                    for i in 0..h_dim {
                        hl[i] = alpha_l * hl[i] + mo[i];
                    }
                    if let (Some(ref xhc), Some(ref mut streams_all), Some(ref mut scratch)) =
                        (&self.xhc, &mut xhc_streams, &mut xhc_scratch)
                    {
                        for i in 0..h_dim {
                            xhc_delta[i] = hl[i] - xhc_h_entry[lane][i];
                        }
                        xhc.sparse_write_and_mix(&mut streams_all[lane], &xhc_delta, scratch);
                        xhc.dense_read(&streams_all[lane], hl);
                    }
                }
            }

            // 2c-bis. Optional Kimi `Block AttnRes` depth softmax aggregation per active lane
            if let Some(ref xhc) = self.xhc {
                for lane in 0..8 {
                    if halted[lane] {
                        continue;
                    }
                    block_outputs[lane].push(h[lane].clone());
                    xhc.block_attnres_aggregate(&block_outputs[lane], &mut h_mixed);
                    if let Some(ref mut streams_all) = xhc_streams {
                        let streams = &mut streams_all[lane];
                        for i in 0..h_dim {
                            let delta = 0.5f32 * (h_mixed[i] - h[lane][i]);
                            h[lane][i] += delta;
                            streams[i] += delta;
                        }
                    } else {
                        for i in 0..h_dim {
                            h[lane][i] = 0.5f32 * h[lane][i] + 0.5f32 * h_mixed[i];
                        }
                    }
                }
            }

            // 2d. ARLoop W=4 sliding-window depth attention per active lane
            for lane in 0..8 {
                if halted[lane] {
                    continue;
                }
                apply_arloop_step(
                    &mut h[lane],
                    &mut depth_histories[lane],
                    &self.arloop_depth_q,
                    cfg.arloop_window,
                    &mut depth_scores,
                    &mut h_mixed,
                );
            }

            // 2e. TaH2 per-lane Adaptive Halting + Atlas-Triggered Reflexive Looping
            if adaptive_halt {
                let mut all_halted = true;
                for lane in 0..8 {
                    if !halted[lane] {
                        let (cont_prob, atlas_reflex) =
                            self.eval_tah2(&h[lane], p, &last_atlas[lane], &mut h_probe[lane]);
                        last_cont_prob[lane] = cont_prob;
                        if atlas_reflex {
                            atlas_reflex_triggers[lane] += 1;
                        }
                        if loops_executed[lane] >= min_loops
                            && !atlas_reflex
                            && cont_prob < TAH2_HALT_THRESHOLD
                        {
                            halted[lane] = true;
                        } else {
                            all_halted = false;
                        }
                    }
                }
                if all_halted {
                    break;
                }
            }
        }

        cache.seq_len = base_pos + 8;

        // 3. Final RMSNorm + FT-LMH Frequency-Tiered lm_head across all 8 lanes
        for lane in 0..8 {
            rmsnorm_into(&h[lane], &self.norm, RMS_NORM_EPS, &mut h_probe[lane]);
        }
        let lmh_outs = self.lm_head.project_batch8(&h_probe, false);
        let mut out_vec = Vec::with_capacity(8);
        for (lane, lmh) in lmh_outs.into_iter().enumerate() {
            out_vec.push(ApexForwardOutput {
                logits: lmh.logits,
                loops_executed: loops_executed[lane],
                tah2_last_cont_prob: last_cont_prob[lane],
                atlas_reflex_triggers: atlas_reflex_triggers[lane],
                ft_lmh_hot_entropy: lmh.hot_entropy,
                ft_lmh_used_cold: lmh.used_cold_fallback,
                tah2_hidden_state: h_probe[lane].clone(),
                atlas_confidence: last_atlas[lane].confidence,
            });
        }
        let mut it = out_vec.into_iter();
        [
            it.next().unwrap(),
            it.next().unwrap(),
            it.next().unwrap(),
            it.next().unwrap(),
            it.next().unwrap(),
            it.next().unwrap(),
            it.next().unwrap(),
            it.next().unwrap(),
        ]
    }
}

/// Deterministic greedy argmax (tie-breaks toward lower token ID).
#[inline]
pub fn argmax_f32(xs: &[f32]) -> usize {
    let mut best_idx = 0usize;
    let mut best_val = f32::NEG_INFINITY;
    for (i, &v) in xs.iter().enumerate() {
        if v > best_val {
            best_val = v;
            best_idx = i;
        }
    }
    best_idx
}

/// Normalized Shannon entropy in `[0.0, 1.0]` computed directly over logits.
pub fn normalized_entropy_f32(logits: &[f32]) -> f32 {
    if logits.len() <= 1 {
        return 0.0;
    }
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
    if sum_exp <= 0.0 || !sum_exp.is_finite() {
        return 1.0;
    }
    let inv_sum = 1.0 / sum_exp;
    let mut ent = 0.0f64;
    for &v in logits {
        let p = ((v - max_v) as f64).exp() * inv_sum;
        if p > 1e-12 {
            ent -= p * p.ln();
        }
    }
    let max_ent = (logits.len() as f64).ln();
    (ent / max_ent).clamp(0.0, 1.0) as f32
}

// ============================================================================
// Internal Math, Attention, RoPE & Loader Helpers
// ============================================================================

#[derive(Clone, Copy, PartialEq, Eq)]
enum KvReadMode {
    Pass0ResidualQuant,
    Mature,
}

fn default_atlas_result() -> AtlasQueryResult {
    AtlasQueryResult {
        value: Vec::new(),
        min_hamming: 0,
        confidence: 1.0,
        had_conflict: false,
    }
}

fn adapt_atlas_value(src: &[f32], dst: &mut [f32]) {
    for v in dst.iter_mut() {
        *v = 0.0;
    }
    let d_atlas = dst.len();
    let copy_len = src.len().min(d_atlas);
    dst[..copy_len].copy_from_slice(&src[..copy_len]);
    if src.len() > d_atlas {
        for (i, &val) in src[d_atlas..].iter().enumerate() {
            dst[i % d_atlas] += val;
        }
    }
}

fn apply_arloop_step(
    h: &mut Vec<f32>,
    depth_history: &mut Vec<Vec<f32>>,
    depth_q: &[f32],
    window: usize,
    scores_buf: &mut [f32],
    h_mixed: &mut [f32],
) {
    let h_dim = h.len();
    let n_hist = depth_history.len();
    let n_cand = n_hist + 1;
    if n_cand > 1 {
        let inv_sqrt = 1.0f32 / (h_dim as f32).sqrt();
        for c in 0..n_hist {
            let q_row = &depth_q[c * h_dim..(c + 1) * h_dim];
            scores_buf[c] = dot_f32_1acc(&depth_history[c], q_row) * inv_sqrt;
        }
        let q_cur = &depth_q[n_hist * h_dim..(n_hist + 1) * h_dim];
        scores_buf[n_hist] = dot_f32_1acc(h, q_cur) * inv_sqrt;
        softmax_inplace(&mut scores_buf[..n_cand]);

        for v in h_mixed.iter_mut() {
            *v = 0.0;
        }
        for c in 0..n_hist {
            let w = scores_buf[c];
            let cand = &depth_history[c];
            for i in 0..h_dim {
                h_mixed[i] += w * cand[i];
            }
        }
        let w_cur = scores_buf[n_hist];
        for i in 0..h_dim {
            h_mixed[i] += w_cur * h[i];
        }
        for i in 0..h_dim {
            h[i] = 0.5f32 * h[i] + 0.5f32 * h_mixed[i];
        }
    }

    if window > 0 {
        depth_history.push(h.clone());
        if depth_history.len() > window {
            depth_history.remove(0);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn gqa_attention_single(
    q: &[f32],
    cache: &ApexKvCache,
    layer: usize,
    pos: usize,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    mode: KvReadMode,
    cur_k_override: Option<&[f32]>,
    scores_buf: &mut Vec<f32>,
    out: &mut [f32],
) {
    let group_size = n_heads / n_kv_heads;
    let inv_sqrt_d = 1.0f32 / (head_dim as f32).sqrt();
    let seq_len = pos + 1;
    scores_buf.resize(seq_len, 0.0);
    let scores = &mut scores_buf[..seq_len];

    for h in 0..n_heads {
        let kv_h = h / group_size;
        let q_head = &q[h * head_dim..(h + 1) * head_dim];
        let kv_off = kv_h * head_dim;

        for t in 0..seq_len {
            let k_full = if t == pos {
                match cur_k_override {
                    Some(ov) => ov,
                    None => match mode {
                        KvReadMode::Pass0ResidualQuant => cache.pass0_key_at(layer, t),
                        KvReadMode::Mature => cache.mature_key_at(layer, t),
                    },
                }
            } else {
                match mode {
                    KvReadMode::Pass0ResidualQuant => cache.pass0_key_at(layer, t),
                    KvReadMode::Mature => cache.mature_key_at(layer, t),
                }
            };
            let k_t = &k_full[kv_off..kv_off + head_dim];
            scores[t] = dot_f32_1acc(q_head, k_t) * inv_sqrt_d;
        }
        softmax_inplace(scores);

        let out_head = &mut out[h * head_dim..(h + 1) * head_dim];
        for v in out_head.iter_mut() {
            *v = 0.0;
        }
        for t in 0..seq_len {
            let w = scores[t];
            let v_full = match mode {
                KvReadMode::Pass0ResidualQuant => cache.pass0_value_at(layer, t),
                KvReadMode::Mature => cache.mature_value_at(layer, t),
            };
            let v_t = &v_full[kv_off..kv_off + head_dim];
            for j in 0..head_dim {
                out_head[j] += w * v_t[j];
            }
        }
    }
}

fn build_rope_inv_freq(head_dim: usize, rope_theta: f64) -> Vec<f32> {
    let half = head_dim / 2;
    let mut inv = Vec::with_capacity(half);
    for i in 0..half {
        let exp = -((2 * i) as f64) / (head_dim as f64);
        inv.push(rope_theta.powf(exp) as f32);
    }
    inv
}

fn compute_rope_cos_sin(inv_freq: &[f32], pos: usize) -> (Vec<f32>, Vec<f32>) {
    let pos_f = pos as f32;
    let mut cos_v = Vec::with_capacity(inv_freq.len());
    let mut sin_v = Vec::with_capacity(inv_freq.len());
    for &f in inv_freq {
        let (s, c) = (pos_f * f).sin_cos();
        cos_v.push(c);
        sin_v.push(s);
    }
    (cos_v, sin_v)
}

#[inline]
fn apply_rope_cached(
    vec: &mut [f32],
    n_heads: usize,
    head_dim: usize,
    cos_v: &[f32],
    sin_v: &[f32],
) {
    let half = head_dim / 2;
    for h in 0..n_heads {
        let base = h * head_dim;
        for i in 0..half {
            let x0 = vec[base + i];
            let x1 = vec[base + i + half];
            let c = cos_v[i];
            let s = sin_v[i];
            vec[base + i] = x0 * c - x1 * s;
            vec[base + i + half] = x0 * s + x1 * c;
        }
    }
}

#[inline]
fn sigmoid_f32(x: f32) -> f32 {
    let xc = x.clamp(-40.0, 40.0);
    1.0f32 / (1.0f32 + (-xc).exp())
}

/// 1-accumulator AVX2+FMA FP32 dot product matching `simd_v2::matvec8_f32` bit-for-bit (`0.00e0` diff).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
#[inline]
unsafe fn hsum_ps_avx2_1acc(v: std::arch::x86_64::__m256) -> f32 {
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

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn dot_f32_1acc_avx2(a: &[f32], b: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    let n = a.len();
    let ap = a.as_ptr();
    let bp = b.as_ptr();
    let mut acc = _mm256_setzero_ps();
    let mut i = 0usize;
    while i + 8 <= n {
        acc = _mm256_fmadd_ps(_mm256_loadu_ps(ap.add(i)), _mm256_loadu_ps(bp.add(i)), acc);
        i += 8;
    }
    let mut sum = hsum_ps_avx2_1acc(acc);
    while i < n {
        sum += (*ap.add(i)) * (*bp.add(i));
        i += 1;
    }
    sum
}

#[inline]
fn dot_f32_1acc(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            return unsafe { dot_f32_1acc_avx2(a, b) };
        }
    }
    let mut sum = 0.0f32;
    for i in 0..a.len() {
        sum += a[i] * b[i];
    }
    sum
}

/// Single-vector FP32 matvec using `dot_f32_1acc` (bit-for-bit identical to `simd_v2::matvec8_f32`).
fn matvec1_f32(weight: &[f32], rows: usize, cols: usize, x: &[f32], out: &mut [f32]) {
    debug_assert_eq!(weight.len(), rows * cols);
    debug_assert_eq!(x.len(), cols);
    debug_assert_eq!(out.len(), rows);
    for r in 0..rows {
        let row = &weight[r * cols..(r + 1) * cols];
        out[r] = dot_f32_1acc(row, x);
    }
}

fn make_arr8_vec(len: usize) -> [Vec<f32>; 8] {
    [
        vec![0.0f32; len],
        vec![0.0f32; len],
        vec![0.0f32; len],
        vec![0.0f32; len],
        vec![0.0f32; len],
        vec![0.0f32; len],
        vec![0.0f32; len],
        vec![0.0f32; len],
    ]
}

fn effective_group_size(cols: usize, target: usize) -> usize {
    if cols % target == 0 {
        target
    } else if cols % 128 == 0 {
        128
    } else {
        cols
    }
}

fn validate_apex_config(cfg: &ApexConfig) -> Result<(), PfrtV2Error> {
    if cfg.hidden_size == 0 || cfg.hidden_size % 128 != 0 {
        return Err(PfrtV2Error(format!(
            "hidden_size ({}) must be a positive multiple of 128",
            cfg.hidden_size
        )));
    }
    if cfg.intermediate_size == 0 || cfg.intermediate_size % 128 != 0 {
        return Err(PfrtV2Error(format!(
            "intermediate_size ({}) must be a positive multiple of 128",
            cfg.intermediate_size
        )));
    }
    if cfg.num_hidden_layers == 0 || cfg.num_attention_heads == 0 || cfg.num_key_value_heads == 0 {
        return Err(PfrtV2Error(
            "num_hidden_layers, num_attention_heads, num_key_value_heads must be >= 1".to_string(),
        ));
    }
    if cfg.num_attention_heads % cfg.num_key_value_heads != 0 {
        return Err(PfrtV2Error(
            "num_attention_heads must be divisible by num_key_value_heads".to_string(),
        ));
    }
    if cfg.head_dim < 4 || !cfg.head_dim.is_power_of_two() {
        return Err(PfrtV2Error(format!(
            "head_dim ({}) must be a power of two >= 4",
            cfg.head_dim
        )));
    }
    if cfg.q_dim() % 128 != 0 || cfg.kv_dim() % 128 != 0 {
        return Err(PfrtV2Error(
            "q_dim and kv_dim must be multiples of 128".to_string(),
        ));
    }
    if cfg.vocab_size == 0 || cfg.hot_vocab_size == 0 || cfg.hot_vocab_size >= cfg.vocab_size {
        return Err(PfrtV2Error(format!(
            "invalid vocab_size={} / hot_vocab_size={}",
            cfg.vocab_size, cfg.hot_vocab_size
        )));
    }
    if cfg.max_loops == 0 || cfg.num_loops_base == 0 || cfg.num_loops_base > cfg.max_loops {
        return Err(PfrtV2Error(
            "invalid num_loops_base / max_loops".to_string(),
        ));
    }
    Ok(())
}

fn load_f32_opt(pfrt: &PfrtV2File, name: &str, expected_len: usize) -> Option<Vec<f32>> {
    if let Some(desc) = pfrt.get_desc(name) {
        if desc.dtype == PfrtV2Dtype::F32 {
            if let Ok(v) = pfrt.get_f32(name) {
                if v.len() == expected_len {
                    return Some(v);
                }
            }
        }
    }
    None
}

fn load_q4_or_f32(
    pfrt: &PfrtV2File,
    name: &str,
    rows: usize,
    cols: usize,
) -> Result<PackedQ4G256, PfrtV2Error> {
    let desc = pfrt
        .get_desc(name)
        .ok_or_else(|| PfrtV2Error(format!("missing required tensor '{}'", name)))?;
    match desc.dtype {
        PfrtV2Dtype::Q4G256 => {
            let (raw, r, c, gs) = pfrt.get_q4_g256_parts(name)?;
            if r != rows || c != cols {
                return Err(PfrtV2Error(format!(
                    "tensor '{}' shape {}x{} != expected {}x{}",
                    name, r, c, rows, cols
                )));
            }
            PackedQ4G256::from_raw_bytes(raw, r, c, gs).map_err(PfrtV2Error)
        }
        PfrtV2Dtype::F32 => {
            let vals = pfrt.get_f32(name)?;
            if vals.len() != rows * cols {
                return Err(PfrtV2Error(format!(
                    "tensor '{}' F32 len {} != {}",
                    name,
                    vals.len(),
                    rows * cols
                )));
            }
            Ok(PackedQ4G256::pack(
                &vals,
                rows,
                cols,
                effective_group_size(cols, 256),
            ))
        }
        other => Err(PfrtV2Error(format!(
            "tensor '{}' has unexpected dtype {} (expected Q4_G256 or F32)",
            name,
            other.as_str()
        ))),
    }
}

fn load_q6_or_f32(
    pfrt: &PfrtV2File,
    name: &str,
    rows: usize,
    cols: usize,
) -> Result<PackedQ6G256, PfrtV2Error> {
    let desc = pfrt
        .get_desc(name)
        .ok_or_else(|| PfrtV2Error(format!("missing required tensor '{}'", name)))?;
    match desc.dtype {
        PfrtV2Dtype::Q6G256 => {
            let (raw, r, c, gs) = pfrt.get_q6_g256_parts(name)?;
            if r != rows || c != cols {
                return Err(PfrtV2Error(format!(
                    "tensor '{}' shape {}x{} != expected {}x{}",
                    name, r, c, rows, cols
                )));
            }
            PackedQ6G256::from_raw_bytes(&raw, r, c, gs).map_err(PfrtV2Error)
        }
        PfrtV2Dtype::F32 => {
            let vals = pfrt.get_f32(name)?;
            if vals.len() != rows * cols {
                return Err(PfrtV2Error(format!(
                    "tensor '{}' F32 len {} != {}",
                    name,
                    vals.len(),
                    rows * cols
                )));
            }
            Ok(PackedQ6G256::pack(
                &vals,
                rows,
                cols,
                effective_group_size(cols, 256),
            ))
        }
        other => Err(PfrtV2Error(format!(
            "tensor '{}' has unexpected dtype {} (expected Q6_G256 or F32)",
            name,
            other.as_str()
        ))),
    }
}

fn load_sccbb_bank(
    pfrt: &PfrtV2File,
    name: &str,
    expected_atoms: usize,
    expected_dim: usize,
    fallback_seed: u64,
) -> Result<ScCbbBank, PfrtV2Error> {
    if let Some(desc) = pfrt.get_desc(name) {
        match desc.dtype {
            PfrtV2Dtype::Bit1 => {
                let (raw, n_atoms, dim) = pfrt.get_bit1_parts(name)?;
                if dim != expected_dim {
                    return Err(PfrtV2Error(format!(
                        "BIT1 tensor '{}' dim {} != expected {}",
                        name, dim, expected_dim
                    )));
                }
                return Ok(ScCbbBank::from_raw_bytes(raw, n_atoms, dim));
            }
            PfrtV2Dtype::F32 => {
                let vals = pfrt.get_f32(name)?;
                if vals.len() == expected_atoms * expected_dim {
                    return Ok(ScCbbBank::from_signs(&vals, expected_atoms, expected_dim));
                }
            }
            _ => {}
        }
    }
    Ok(ScCbbBank::deterministic_rademacher(
        expected_atoms,
        expected_dim,
        fallback_seed,
    ))
}

fn load_apex_linear(
    pfrt: &PfrtV2File,
    name: &str,
    rows: usize,
    cols: usize,
) -> Result<ApexLinear, PfrtV2Error> {
    let desc = pfrt
        .get_desc(name)
        .ok_or_else(|| PfrtV2Error(format!("missing required layer tensor '{}'", name)))?;
    match desc.dtype {
        PfrtV2Dtype::Bitcos => {
            let (raw, r, c) = pfrt.get_bitcos_parts(name)?;
            if r != rows || c != cols {
                return Err(PfrtV2Error(format!(
                    "BITCOS tensor '{}' shape {}x{} != expected {}x{}",
                    name, r, c, rows, cols
                )));
            }
            let packed = PackedBitcos::from_raw_bytes(&raw, r, c).map_err(PfrtV2Error)?;
            Ok(ApexLinear::Bitcos(packed))
        }
        PfrtV2Dtype::I2S => {
            let (raw, r, c, scale) = pfrt.get_i2s_parts(name)?;
            if r != rows || c != cols {
                return Err(PfrtV2Error(format!(
                    "I2_S tensor '{}' shape {}x{} != expected {}x{}",
                    name, r, c, rows, cols
                )));
            }
            Ok(ApexLinear::I2S {
                packed: PackedI2S::from_raw_bytes(raw, r, c, scale),
                row_ratios: None,
            })
        }
        PfrtV2Dtype::Q4G256 => {
            let (raw, r, c, gs) = pfrt.get_q4_g256_parts(name)?;
            if r != rows || c != cols {
                return Err(PfrtV2Error(format!(
                    "Q4_G256 tensor '{}' shape {}x{} != expected {}x{}",
                    name, r, c, rows, cols
                )));
            }
            let packed = PackedQ4G256::from_raw_bytes(raw, r, c, gs).map_err(PfrtV2Error)?;
            Ok(ApexLinear::Q4(packed))
        }
        PfrtV2Dtype::F32 => {
            let vals = pfrt.get_f32(name)?;
            if vals.len() != rows * cols {
                return Err(PfrtV2Error(format!(
                    "F32 tensor '{}' len {} != {}",
                    name,
                    vals.len(),
                    rows * cols
                )));
            }
            Ok(ApexLinear::Bitcos(PackedBitcos::pack_from_f32(&vals, rows, cols)))
        }
        other => Err(PfrtV2Error(format!(
            "tensor '{}' has unsupported linear dtype {}",
            name,
            other.as_str()
        ))),
    }
}

fn write_apex_linear(
    writer: &mut PfrtV2Writer,
    name: String,
    lin: &ApexLinear,
) -> Result<(), PfrtV2Error> {
    match lin {
        ApexLinear::Bitcos(b) => {
            let raw = b.to_raw_bytes();
            let mean_scale = if b.row_scales().is_empty() {
                1.0
            } else {
                b.row_scales().iter().copied().sum::<f32>() / (b.row_scales().len() as f32)
            };
            writer.add_bitcos(name, b.rows(), b.cols(), mean_scale, Some(b.nnz()), &raw)
        }
        ApexLinear::I2S { packed, .. } => writer.add_i2s(
            name,
            packed.rows(),
            packed.cols(),
            packed.scale(),
            packed.raw_bytes(),
        ),
        ApexLinear::Q4(q) => writer.add_q4_g256(
            name,
            q.rows(),
            q.cols(),
            q.group_size(),
            q.raw_bytes(),
        ),
    }
}


fn load_dtr_patch_opt(
    pfrt: &PfrtV2File,
    prefix: &str,
    rows: usize,
    in_cols: usize,
) -> Result<Option<DtrResidualPatch>, PfrtV2Error> {
    let cols_name = format!("{}.dtr_cols", prefix);
    let q2_name = format!("{}.dtr_q2", prefix);
    let s2_name = format!("{}.dtr_s2", prefix);

    if pfrt.get_desc(&cols_name).is_none() {
        return Ok(None);
    }

    let cols_f32 = pfrt.get_f32(&cols_name)?;
    let mut salient_cols = Vec::with_capacity(cols_f32.len());
    for &c in &cols_f32 {
        let idx = c.round() as usize;
        if idx >= in_cols {
            return Err(PfrtV2Error(format!(
                "DTR tensor '{}' column index {} out of range for in_cols={}",
                cols_name, idx, in_cols
            )));
        }
        salient_cols.push(idx);
    }
    let n_sal = salient_cols.len();
    let s2_scales = pfrt.get_f32(&s2_name)?;
    if s2_scales.len() != rows {
        return Err(PfrtV2Error(format!(
            "DTR tensor '{}' len {} != rows ({})",
            s2_name,
            s2_scales.len(),
            rows
        )));
    }

    let q2_desc = pfrt
        .get_desc(&q2_name)
        .ok_or_else(|| PfrtV2Error(format!("missing DTR tensor '{}'", q2_name)))?;
    let q2_trits: Vec<i8> = match q2_desc.dtype {
        PfrtV2Dtype::F32 => {
            let vals = pfrt.get_f32(&q2_name)?;
            if vals.len() != rows * n_sal {
                return Err(PfrtV2Error(format!(
                    "DTR tensor '{}' F32 len {} != rows*n_sal ({})",
                    q2_name,
                    vals.len(),
                    rows * n_sal
                )));
            }
            vals.into_iter()
                .map(|v| {
                    let q = v.round() as i32;
                    if q > 0 {
                        1i8
                    } else if q < 0 {
                        -1i8
                    } else {
                        0i8
                    }
                })
                .collect()
        }
        PfrtV2Dtype::I2S => {
            let (raw, r, c, scale) = pfrt.get_i2s_parts(&q2_name)?;
            if r != rows || c < n_sal {
                return Err(PfrtV2Error(format!(
                    "DTR I2_S tensor '{}' shape {}x{} incompatible with {}x{}",
                    q2_name, r, c, rows, n_sal
                )));
            }
            let packed = PackedI2S::from_raw_bytes(raw, r, c, scale);
            let mut trits = Vec::with_capacity(rows * n_sal);
            let mut row_buf = vec![0i8; c];
            for row_idx in 0..rows {
                packed.unpack_row_i8(row_idx, &mut row_buf);
                trits.extend_from_slice(&row_buf[..n_sal]);
            }
            trits
        }
        PfrtV2Dtype::Bitcos => {
            let (raw, r, c) = pfrt.get_bitcos_parts(&q2_name)?;
            if r != rows || c < n_sal {
                return Err(PfrtV2Error(format!(
                    "DTR BITCOS tensor '{}' shape {}x{} incompatible with {}x{}",
                    q2_name, r, c, rows, n_sal
                )));
            }
            let packed = PackedBitcos::from_raw_bytes(&raw, r, c).map_err(PfrtV2Error)?;
            let mut trits = Vec::with_capacity(rows * n_sal);
            let mut row_buf = vec![0i8; c];
            for row_idx in 0..rows {
                packed.unpack_row_i8(row_idx, &mut row_buf);
                trits.extend_from_slice(&row_buf[..n_sal]);
            }
            trits
        }
        other => {
            return Err(PfrtV2Error(format!(
                "DTR tensor '{}' unsupported dtype {}",
                q2_name,
                other.as_str()
            )));
        }
    };

    let patch = DtrResidualPatch::from_parts(rows, in_cols, salient_cols, q2_trits, s2_scales)
        .map_err(PfrtV2Error)?;
    Ok(Some(patch))
}

fn write_dtr_patch_opt(
    writer: &mut PfrtV2Writer,
    prefix: &str,
    patch_opt: &Option<DtrResidualPatch>,
) -> Result<(), PfrtV2Error> {
    if let Some(patch) = patch_opt {
        let n_sal = patch.salient_cols.len();
        let cols_f32: Vec<f32> = patch.salient_cols.iter().map(|&c| c as f32).collect();
        let q2_i2s = patch.to_i2s_padded();
        writer.add_f32(format!("{}.dtr_cols", prefix), vec![n_sal], &cols_f32)?;
        writer.add_i2s_with_meta(
            format!("{}.dtr_q2", prefix),
            q2_i2s.rows(),
            q2_i2s.cols(),
            q2_i2s.scale(),
            q2_i2s.raw_bytes(),
            true,
            Some([patch.rows, n_sal]),
        )?;
        writer.add_f32(format!("{}.dtr_s2", prefix), vec![patch.rows], &patch.s2_scales)?;
    }
    Ok(())
}

fn load_xhc_opt(
    pfrt: &PfrtV2File,
    hidden_size: usize,
) -> Result<Option<XhcFlashBlockAttnRes>, PfrtV2Error> {
    if pfrt.get_desc("xhc.read_w").is_none() && pfrt.get_desc("xhc.mix_logits").is_none() {
        return Ok(None);
    }
    let read_w = pfrt.get_f32("xhc.read_w")?;
    let n_streams = read_w.len();
    let mix_logits = pfrt.get_f32("xhc.mix_logits")?;
    let router_w = pfrt.get_f32("xhc.router_w")?;
    let attnres_q = pfrt.get_f32("xhc.attnres_q")?;
    let k_active = pfrt.config.xhc_k_active.min(n_streams).max(1);
    let xhc = XhcFlashBlockAttnRes::from_parts(
        hidden_size,
        n_streams,
        k_active,
        mix_logits,
        read_w,
        router_w,
        attnres_q,
    )
    .map_err(PfrtV2Error)?;
    Ok(Some(xhc))
}

fn load_lprm_opt(
    pfrt: &PfrtV2File,
    hidden_size: usize,
) -> Result<Option<LprmWeightPack>, PfrtV2Error> {
    if pfrt.get_desc("lprm.w1").is_none() {
        return Ok(None);
    }
    let b1 = pfrt.get_f32("lprm.b1")?;
    let bottle_dim = b1.len();
    let w1 = pfrt.get_f32("lprm.w1")?;
    let w2 = pfrt.get_f32("lprm.w2")?;
    let b2_vec = pfrt.get_f32("lprm.b2")?;
    let expected_w1 = bottle_dim * (hidden_size + 4);
    if bottle_dim == 0 || w1.len() != expected_w1 || w2.len() != bottle_dim || b2_vec.len() != 1 {
        return Err(PfrtV2Error(format!(
            "invalid lprm.* shapes for hidden_size={} bottle_dim={} (w1={}, w2={}, b2={})",
            hidden_size,
            bottle_dim,
            w1.len(),
            w2.len(),
            b2_vec.len()
        )));
    }
    Ok(Some(LprmWeightPack {
        hidden_size,
        bottle_dim,
        w1,
        b1,
        w2,
        b2: b2_vec[0],
    }))
}

fn gen_f32_vec(rng: &mut SplitMix64, len: usize, scale: f32) -> Vec<f32> {
    let mut out = Vec::with_capacity(len);
    for _ in 0..len {
        out.push(rng.next_f32_sym() * scale);
    }
    out
}

fn gen_norm_vec(rng: &mut SplitMix64, len: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(len);
    for _ in 0..len {
        out.push(1.0 + rng.next_f32_sym() * 0.05);
    }
    out
}

fn gen_bitcos(rng: &mut SplitMix64, rows: usize, cols: usize, scale: f32) -> PackedBitcos {
    let mut trits = Vec::with_capacity(rows * cols);
    for _ in 0..(rows * cols) {
        trits.push(rng.next_sparse_trit());
    }
    let mut row_scales = Vec::with_capacity(rows);
    for _ in 0..rows {
        row_scales.push(scale * (0.85 + 0.30 * (rng.next_f32_sym() * 0.5 + 0.5)));
    }
    PackedBitcos::pack_from_trits(&trits, rows, cols, &row_scales)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_smoke_model_pfrt_v2_roundtrip_and_batch8_literal_zero_diff() {
        let model = PfrtApexModel::new_smoke(42);
        assert!(model.total_parameters() > 2_000_000);
        let bpw = model.average_bitcos_bpw();
        assert!(
            bpw > 1.30 && bpw < 1.75,
            "expected BITCOS stream bpw near ~1.485, got {:.3}",
            bpw
        );

        let bytes = model.to_pfrt_v2_bytes().expect("serialize smoke .pfrt v2");
        let parsed = PfrtV2File::from_bytes(&bytes).expect("parse smoke .pfrt v2");
        parsed
            .verify_64_byte_alignment(true)
            .expect("64-byte alignment");
        let reloaded = PfrtApexModel::from_pfrt_v2(&parsed).expect("reload model from .pfrt v2");

        // Verify bit-for-bit reload equivalence on prefix tokens
        let prefix = [3usize, 17, 91];
        let mut cache_serial = ApexKvCache::new(&model.config);
        let mut cache_batch = ApexKvCache::new(&reloaded.config);
        for &tok in &prefix {
            let l1 = model.forward_token(tok, &mut cache_serial, 6, false, None);
            let l2 = reloaded.forward_token(tok, &mut cache_batch, 6, false, None);
            assert_eq!(l1, l2, "reloaded .pfrt v2 logits must match bit-for-bit");
        }

        // Verify literal 0.00e0 max diff between serial forward_token and forward_batch8_loopfold
        let batch_tokens = [5usize, 12, 44, 77, 102, 188, 201, 250];
        let mut serial_logits = Vec::with_capacity(8);
        for &tok in &batch_tokens {
            serial_logits.push(model.forward_token(tok, &mut cache_serial, 8, false, None));
        }

        let batch_logits =
            reloaded.forward_batch8_loopfold(batch_tokens, &mut cache_batch, 8, false, None);

        assert_eq!(cache_serial.seq_len(), cache_batch.seq_len());
        let mut max_diff = 0.0f32;
        for lane in 0..8 {
            assert_eq!(
                argmax_f32(&serial_logits[lane]),
                argmax_f32(&batch_logits[lane]),
                "lane {} greedy argmax mismatch",
                lane
            );
            for (&a, &b) in serial_logits[lane].iter().zip(batch_logits[lane].iter()) {
                let d = (a - b).abs();
                if d > max_diff {
                    max_diff = d;
                }
            }
        }
        assert_eq!(
            max_diff, 0.0,
            "expected literal 0.00e0 max diff between serial and batch8, got {:.3e}",
            max_diff
        );
    }

    #[test]
    fn test_boundary_guard_int4_and_i2s_unpack_parity() {
        let mut cfg = ApexConfig::tiny_smoke();
        cfg.boundary_guard_int4 = true;
        let model = PfrtApexModel::new_random(cfg, 101);
        assert_eq!(model.layers[0].q_proj.dtype_name(), "Q4_G256");
        assert_eq!(model.layers[1].q_proj.dtype_name(), "BITCOS");
        assert_eq!(model.layers[3].q_proj.dtype_name(), "Q4_G256");

        let mut cache_s = ApexKvCache::new(&model.config);
        let mut cache_b = ApexKvCache::new(&model.config);
        let toks = [1usize, 9, 17, 25, 33, 41, 49, 57];
        let mut s_out = Vec::new();
        for &t in &toks {
            s_out.push(model.forward_token(t, &mut cache_s, 4, false, None));
        }
        let b_out = model.forward_batch8_loopfold(toks, &mut cache_b, 4, false, None);
        for lane in 0..8 {
            assert_eq!(s_out[lane], b_out[lane]);
        }

        // Verify BITCOS -> L3-fast I2_S unpack maintains batch8 parity
        let mut i2s_model = PfrtApexModel::new_smoke(55);
        i2s_model.unpack_bitcos_to_i2s();
        assert_eq!(i2s_model.layers[0].q_proj.dtype_name(), "I2_S");
        let mut cs = ApexKvCache::new(&i2s_model.config);
        let mut cb = ApexKvCache::new(&i2s_model.config);
        let mut so = Vec::new();
        for &t in &toks {
            so.push(i2s_model.forward_token(t, &mut cs, 4, false, None));
        }
        let bo = i2s_model.forward_batch8_loopfold(toks, &mut cb, 4, false, None);
        for lane in 0..8 {
            assert_eq!(so[lane], bo[lane]);
        }
    }

    #[test]
    fn test_zero_growth_residual_quant_kv_and_tah2_adaptive_halting() {
        let model = PfrtApexModel::new_smoke(77);
        let mut cache_k2 = ApexKvCache::new(&model.config);
        let mut cache_k8 = ApexKvCache::new(&model.config);
        for &t in &[4usize, 19, 38, 72] {
            let _ = model.forward_token(t, &mut cache_k2, 2, false, None);
            let _ = model.forward_token(t, &mut cache_k8, 8, false, None);
        }
        let stats_k2 = cache_k2.memory_stats(2);
        let stats_k8 = cache_k8.memory_stats(8);
        assert_eq!(
            stats_k2.total_apex_kv_bytes, stats_k8.total_apex_kv_bytes,
            "KV cache must be strictly Zero-Growth O(1) in loop depth K"
        );
        assert!(
            stats_k8.savings_vs_naive_fp16 > 0.75,
            "expected >75% KV savings at K=8, got {:.1}%",
            stats_k8.savings_vs_naive_fp16 * 100.0
        );

        // Verify O(1) rollback truncate
        cache_k8.truncate(2);
        assert_eq!(cache_k8.seq_len(), 2);

        // Verify TaH2 adaptive halting & batch8 parity with adaptive_halt = true
        let mut m_halt = PfrtApexModel::new_smoke(88);
        m_halt.tah2_gate_bias = -4.0; // encourages halting once min_loops reached
        let mut cs = ApexKvCache::new(&m_halt.config);
        let mut cb = ApexKvCache::new(&m_halt.config);
        let batch = [2usize, 6, 10, 14, 18, 22, 26, 30];
        let mut serial_outs = Vec::new();
        for &t in &batch {
            let out = m_halt.forward_token_detailed(t, &mut cs, 8, true, None);
            assert_eq!(out.loops_executed, m_halt.config.num_loops_base);
            assert!(out.logits.iter().all(|v| v.is_finite()));
            serial_outs.push(out.logits);
        }
        let batch_outs = m_halt.forward_batch8_loopfold(batch, &mut cb, 8, true, None);
        for lane in 0..8 {
            assert_eq!(serial_outs[lane], batch_outs[lane]);
        }
    }

    #[test]
    fn test_ft_lmh_entropy_gating_behavior() {
        let mut model = PfrtApexModel::new_smoke(99);
        let mut cache = ApexKvCache::new(&model.config);

        // With very high threshold (0.9999), cold fallback is skipped
        model.lm_head.entropy_threshold = 0.9999;
        let out_hot_only = model.forward_token_detailed(12, &mut cache, 2, false, None);
        assert!(!out_hot_only.ft_lmh_used_cold);

        // With low threshold (0.01), cold fallback triggers
        model.lm_head.entropy_threshold = 0.01;
        let out_with_cold = model.forward_token_detailed(13, &mut cache, 2, false, None);
        assert!(out_with_cold.ft_lmh_used_cold);
        assert!(out_with_cold.logits.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn test_v25_dtr_pfrt_roundtrip_and_batch8_parity() {
        let mut model = PfrtApexModel::new_smoke(2025);
        let h = model.config.hidden_size;
        let mut rng = SplitMix64::new(0xD7A1_0001);
        let w_f32 = gen_f32_vec(&mut rng, h * h, 0.25);
        let (base_bitcos, patch) =
            DtrResidualPatch::quantize_from_f32(&w_f32, h, h, None, 0.02, 8);
        model.layers[1].o_proj = ApexLinear::Bitcos(base_bitcos);
        model.layers[1].dtr.o_proj = Some(patch);

        // Round-trip through .pfrt v2
        let bytes = model.to_pfrt_v2_bytes().expect("serialize with DTR");
        let parsed = PfrtV2File::from_bytes(&bytes).expect("parse with DTR");
        let reloaded = PfrtApexModel::from_pfrt_v2(&parsed).expect("reload with DTR");
        assert!(reloaded.layers[1].dtr.o_proj.is_some());

        let toks = [2usize, 7, 13, 19, 29, 37, 43, 53];
        let mut c_ser = ApexKvCache::new(&model.config);
        let mut c_b8 = ApexKvCache::new(&reloaded.config);
        let mut ser_out = Vec::new();
        for &t in &toks {
            ser_out.push(model.forward_token(t, &mut c_ser, 4, false, None));
        }
        let b8_out = reloaded.forward_batch8_loopfold(toks, &mut c_b8, 4, false, None);
        for lane in 0..8 {
            assert_eq!(
                ser_out[lane], b8_out[lane],
                "DTR-1% batch8 parity mismatch on lane {}",
                lane
            );
        }
    }

    #[test]
    fn test_v25_xhc_flash_block_attnres_infiloop_and_batch8_parity() {
        // 1. Verify Sinkhorn Birkhoff doubly-stochastic rows/cols == 1.0 & step-0 identity read
        let xhc = XhcFlashBlockAttnRes::new_identity_safe(128, 16, 4, 42);
        let mix = xhc.mix_matrix();
        for r in 0..16 {
            let row_sum: f32 = (0..16).map(|c| mix[r * 16 + c]).sum();
            assert!((row_sum - 1.0).abs() < 1e-4, "row {} sum {}", r, row_sum);
        }
        for c in 0..16 {
            let col_sum: f32 = (0..16).map(|r| mix[r * 16 + c]).sum();
            assert!((col_sum - 1.0).abs() < 1e-4, "col {} sum {}", c, col_sum);
        }
        let h0: Vec<f32> = (0..128).map(|i| ((i as f32) - 64.0) * 0.03).collect();
        let streams0 = xhc.init_streams(&h0);
        let mut read0 = vec![0.0f32; 128];
        xhc.dense_read(&streams0, &mut read0);
        assert_eq!(read0, h0, "step-0 identity-safe read must equal h0 exactly");

        // 2. Activate xHC-Flash + Block AttnRes + InfiLoop on smoke model, round-trip .pfrt v2
        let mut model = PfrtApexModel::new_smoke(707);
        model.enable_v25_xhc_infiloop(0.15, 707);
        let bytes = model.to_pfrt_v2_bytes().expect("serialize v2.5 model");
        let parsed = PfrtV2File::from_bytes(&bytes).expect("parse v2.5 model");
        let reloaded = PfrtApexModel::from_pfrt_v2(&parsed).expect("reload v2.5 model");
        assert!(reloaded.xhc.is_some());
        assert!((reloaded.infiloop_beta - 0.15).abs() < 1e-6);

        // 3. Verify drift-free InfiLoop K=32 deep recurrence
        let mut c32 = ApexKvCache::new(&reloaded.config);
        let out32 = reloaded.forward_token_detailed(11, &mut c32, 32, false, None);
        assert_eq!(out32.loops_executed, 32);
        assert!(out32.logits.iter().all(|v| v.is_finite()));
        let norm32: f32 = out32
            .tah2_hidden_state
            .iter()
            .map(|&v| v * v)
            .sum::<f32>()
            .sqrt();
        assert!(norm32.is_finite() && norm32 < 1e4);

        // 4. Verify literal 0.00e0 8-lane batch parity with xHC + Block AttnRes + InfiLoop active
        let toks = [3usize, 11, 21, 31, 41, 51, 61, 71];
        let mut c_ser = ApexKvCache::new(&model.config);
        let mut c_b8 = ApexKvCache::new(&reloaded.config);
        let mut ser_out = Vec::new();
        for &t in &toks {
            ser_out.push(model.forward_token(t, &mut c_ser, 6, false, None));
        }
        let b8_out = reloaded.forward_batch8_loopfold(toks, &mut c_b8, 6, false, None);
        for lane in 0..8 {
            assert_eq!(
                ser_out[lane], b8_out[lane],
                "xHC+InfiLoop batch8 parity mismatch on lane {}",
                lane
            );
        }
    }

    #[test]
    fn test_v25_soft_thinking_continuous_and_cold_collapse_snap() {
        let hidden = 8usize;
        let vocab = 6usize;
        let mut embs = vec![0.0f32; vocab * hidden];
        for v in 0..vocab {
            embs[v * hidden + v] = 1.0;
            embs[v * hidden + 7] = (v as f32) * 0.1;
        }
        let bank = HotEmbedBank::from_dense(embs, hidden);

        // Uncertain logits -> high entropy -> continuous probability-weighted concept embedding
        let uncertain_logits = [1.0f32, 0.95, 0.90, 0.85, -2.0, -3.0];
        let soft = soft_thinking_step(&uncertain_logits, &bank, 4, 0.7, 0.25);
        assert!(!soft.collapsed_to_discrete);
        assert!(soft.entropy >= 0.25);
        assert_eq!(soft.top_token_id, 0);
        assert!(soft.concept_embed[0] > 0.2 && soft.concept_embed[1] > 0.15);
        assert!((soft.concept_embed[0] + soft.concept_embed[1] + soft.concept_embed[2] + soft.concept_embed[3] - 1.0).abs() < 1e-5);

        // Sharp confident logits -> low entropy -> Cold-Collapse Snap to exact argmax embedding
        let sharp_logits = [-5.0f32, 12.0, -4.0, -6.0, -7.0, -8.0];
        let snapped = soft_thinking_step(&sharp_logits, &bank, 4, 0.7, 0.25);
        assert!(snapped.collapsed_to_discrete);
        assert!(snapped.entropy < 0.25);
        assert_eq!(snapped.top_token_id, 1);
        assert_eq!(snapped.concept_embed, bank.row(1).unwrap());

        // End-to-end Soft Thinking generation on smoke model
        let model = PfrtApexModel::new_smoke(321);
        let run = model.generate_soft_thinking(
            &[4usize, 9, 15],
            6,
            SoftThinkingConfig {
                k_loops: 4,
                adaptive_halt: false,
                top_k: 8,
                temperature: 0.7,
                cold_entropy_threshold: 0.25,
            },
            None,
        );
        assert_eq!(run.tokens.len(), 6);
        assert_eq!(run.continuous_steps + run.snapped_steps, 6);
    }

    #[test]
    fn test_wave2_dtr_i2s_pfrt_v25_roundtrip_and_cow_kv_prefix_parity() {
        // 1. Verify Rust .pfrt v2.5 export emits dtr_q2 as compact I2_S (not bloated F32)
        //    with pure_trits=true + logical_shape, and reloads with literal 0.00e0 parity.
        let mut model = PfrtApexModel::new_smoke(777);
        let h = model.config.hidden_size;
        let q_dim = model.config.q_dim();
        let mut rng = SplitMix64::new(0xD712_2026);
        let w_f32: Vec<f32> = (0..q_dim * h).map(|_| rng.next_f32_sym()).collect();
        let (bc, patch) = DtrResidualPatch::quantize_from_f32(&w_f32, q_dim, h, None, 0.05, 8);
        let n_sal = patch.num_salient_cols();
        model.layers[0].q_proj = ApexLinear::Bitcos(bc);
        model.layers[0].dtr.q_proj = Some(patch);

        let bytes = model.to_pfrt_v2_bytes().expect("serialize v2.5 with DTR I2_S");
        let parsed = PfrtV2File::from_bytes(&bytes).expect("parse v2.5 with DTR I2_S");
        let desc = parsed
            .get_desc("layers.0.self_attn.q_proj.dtr_q2")
            .expect("dtr_q2 tensor present");
        assert_eq!(desc.dtype, PfrtV2Dtype::I2S, "dtr_q2 must be exported as I2_S, not F32");
        assert_eq!(desc.shape[0], q_dim);
        assert_eq!(desc.shape[1] % 128, 0);
        assert!(desc.shape[1] >= n_sal);

        let reloaded = PfrtApexModel::from_pfrt_v2(&parsed).expect("reload v2.5 with DTR I2_S");
        assert_eq!(
            reloaded.layers[0].dtr.q_proj.as_ref().unwrap().q2_trits,
            model.layers[0].dtr.q_proj.as_ref().unwrap().q2_trits
        );

        // 2. Verify zero-copy CoW KV prefix forking (freeze_prefix + fork_from_prefix + fork_cow +
        //    O(1) suffix truncate + prefix-crossing CoW truncate) has literal 0.00e0 logit parity.
        let prompt = [3usize, 11, 29, 41, 53, 67];
        let mut base = ApexKvCache::with_capacity(&reloaded.config, 32);
        for &tok in &prompt[..prompt.len() - 1] {
            let _ = reloaded.forward_token(tok, &mut base, 4, false, None);
        }
        let deep_clone_cache = base.clone();
        let slab = base.freeze_prefix();
        assert_eq!(slab.prefix_len(), prompt.len() - 1);

        let mut forked_a = ApexKvCache::fork_from_prefix(&slab, 16);
        let mut forked_b = ApexKvCache::fork_from_prefix(&slab, 16);
        let mut clone_a = deep_clone_cache.clone();
        let mut clone_b = deep_clone_cache;

        // Diverging trajectories A and B share `slab` with zero interference
        let traj_a = [prompt[prompt.len() - 1], 7, 13, 19];
        let traj_b = [prompt[prompt.len() - 1], 88, 99, 107];
        for i in 0..traj_a.len() {
            let la_cow = reloaded.forward_token(traj_a[i], &mut forked_a, 4, false, None);
            let la_ref = reloaded.forward_token(traj_a[i], &mut clone_a, 4, false, None);
            assert_eq!(la_cow, la_ref, "CoW branch A parity mismatch at step {}", i);

            let lb_cow = reloaded.forward_token(traj_b[i], &mut forked_b, 4, false, None);
            let lb_ref = reloaded.forward_token(traj_b[i], &mut clone_b, 4, false, None);
            assert_eq!(lb_cow, lb_ref, "CoW branch B parity mismatch at step {}", i);
        }
        assert_eq!(forked_a.memory_stats(4).total_apex_kv_bytes, clone_a.memory_stats(4).total_apex_kv_bytes);

        // O(1) rollback within suffix keeps shared prefix intact
        forked_a.truncate(slab.prefix_len() + 1);
        clone_a.truncate(slab.prefix_len() + 1);
        assert!(forked_a.shared_prefix().is_some());
        let after_trunc_cow = reloaded.forward_token(45, &mut forked_a, 4, false, None);
        let after_trunc_ref = reloaded.forward_token(45, &mut clone_a, 4, false, None);
        assert_eq!(after_trunc_cow, after_trunc_ref);

        // CoW materialization when truncating into prefix still matches deep clone bit-for-bit
        forked_b.truncate(2);
        clone_b.truncate(2);
        assert!(forked_b.shared_prefix().is_none());
        let after_cow_mat = reloaded.forward_token(12, &mut forked_b, 4, false, None);
        let after_ref_mat = reloaded.forward_token(12, &mut clone_b, 4, false, None);
        assert_eq!(after_cow_mat, after_ref_mat);
    }
}
