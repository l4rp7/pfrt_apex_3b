//! Pure-Rust AVX2 + BMI2 v2 SIMD Engine for PFR-T-Apex-3B.
//!
//! Maintainer: l4rp7
//!
//! Zero external crates (`std` only), strictly `rustc 1.63.0`-compatible (edition 2021).
//! Implements:
//! - Verified BitNet `I2_S` 128-weight interleaved 2-bit ternary storage & overflow-free
//!   4-row / B4 / B8 AVX2 kernels (`PackedI2S`, `i2s_row4_matvec`, `loopfold_b4_matvec`,
//!   `loopfold_b8_matvec`)
//! - 20-atom 1-bit `SC-CBB` 3-factor XOR virtual phase bank (`ScCbbBank`, `C(20, 3) = 1140` phases)
//!   with fused AVX2 absmax + branchless `vpsllvd + vpand + vxorps` sign-scatter activation quantizer
//! - `PackedBitcos` (`CONTRACT_APEX_V2.md` Section 2.1, `arXiv:2609.16338`): 1.485-bit bitmap +
//!   compacted LSB-first sign stream per 128-weight block, BMI2 `_pdep_u64` + AVX2 unpack
//!   (`bitcos_unpack_block128`), `to_i2s()`, direct `bitcos_matvec` / `bitcos_loopfold_b8_matvec`,
//!   and fused `LP-DST` per-pass diagonal output gain (`apply_lp_dst_gain_avx2`)
//! - `PackedQ4G256` & `PackedQ6G256` (`CONTRACT_APEX_V2.md` Section 2.1): symmetric INT4 / INT6
//!   group-256 pack/unpack, fast AVX2 `q4_g256_embed_row`, `q4_g256_matvec`, and L3-cache `i8`
//!   `q6_g256_matvec` for `FT-LMH` Hot-16K `lm_head`
//! - `ResidualQuantKv` (`arXiv:2610.10381`): fast Walsh-Hadamard rotation (`fwht_inplace`),
//!   FP32/INT4 anchor store, and rotated 2-bit INT2 residual pack/unpack with least-squares scaling
//! - AVX2+FMA `rmsnorm_into`, `silu_mul_into`, `softmax_inplace`, and `matvec8_f32`

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

/// Runtime-detected CPU SIMD dispatch tier.
///
/// Every AVX2/FMA/BMI2/POPCNT kernel in this module is guarded behind runtime feature
/// detection so portable binaries (compiled without `-C target-cpu=native`) never trigger
/// `SIGILL` on older x86_64 CPUs or non-x86 hosts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CpuSimdTier {
    /// x86_64 with AVX2 + FMA + BMI2 + POPCNT (full BITCOS `_pdep_u64` + LoopFold-B8 fast path).
    Avx2FmaBmi2,
    /// x86_64 with baseline AVX2 (uses AVX2 I2_S/SC-CBB kernels with portable BITCOS fallback).
    Avx2,
    /// aarch64 with NEON SIMD acceleration.
    NeonAarch64,
    /// Portable scalar fallback (zero ISA-specific instructions; safe on any CPU).
    ScalarPortable,
}

impl CpuSimdTier {
    /// Human-readable canonical identifier for diagnostics, CLI logs, and `/health`.
    #[inline]
    pub fn as_str(self) -> &'static str {
        match self {
            CpuSimdTier::Avx2FmaBmi2 => "avx2+fma+bmi2",
            CpuSimdTier::Avx2 => "avx2",
            CpuSimdTier::NeonAarch64 => "neon-aarch64",
            CpuSimdTier::ScalarPortable => "scalar-portable",
        }
    }

    /// Returns `true` when hardware SIMD instructions are active.
    #[inline]
    pub fn is_accelerated(self) -> bool {
        !matches!(self, CpuSimdTier::ScalarPortable)
    }
}

/// Detect the highest safe SIMD execution tier supported by the current CPU at runtime.
#[inline]
pub fn detect_cpu_simd_tier() -> CpuSimdTier {
    #[cfg(target_arch = "x86_64")]
    {
        let has_avx2 = is_x86_feature_detected!("avx2");
        if has_avx2
            && is_x86_feature_detected!("fma")
            && is_x86_feature_detected!("bmi2")
            && is_x86_feature_detected!("popcnt")
        {
            return CpuSimdTier::Avx2FmaBmi2;
        }
        if has_avx2 {
            return CpuSimdTier::Avx2;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("neon") {
            return CpuSimdTier::NeonAarch64;
        }
    }
    CpuSimdTier::ScalarPortable
}

/// Canonical name of the active runtime SIMD backend (`detect_cpu_simd_tier().as_str()`).
#[inline]
pub fn active_simd_backend_name() -> &'static str {
    detect_cpu_simd_tier().as_str()
}

/// Number of ternary weights per BitNet `I2_S` interleaved block (32 packed bytes).
pub const I2S_BLOCK_WEIGHTS: usize = 128;
/// Number of packed bytes per BitNet `I2_S` 128-weight block.
pub const I2S_BLOCK_BYTES: usize = 32;
/// Maximum number of 128-weight blocks accumulated into `i16` before widening to `i32`.
///
/// Formal overflow bound:
/// Each `_mm256_maddubs_epi16(u2, x_i8)` pair has `u2 in {0, 1, 2}` and `x_i8 in [-127, 127]`
/// (or `[-128, 127]`), so each pair sum lies in `[-512, +508]`.
/// One 128-weight block performs 4 additions per lane (`[-2048, +2032]`).
/// Across 16 blocks, every `i16` lane is bounded by `[-32768, +32512]`, never overflowing `i16`.
pub const I2S_SAFE_I16_BLOCKS: usize = 16;

/// Number of ternary weights per `BITCOS` block (16-byte presence bitmap + compacted sign bytes).
pub const BITCOS_BLOCK_WEIGHTS: usize = 128;
/// Number of presence bitmap bytes per `BITCOS` 128-weight block.
pub const BITCOS_BITMAP_BYTES: usize = 16;
/// Pre-reserved per-thread activation scratch buffer cap (`cols <= 12288`, 8 lanes = 96 KiB)
/// avoiding both heap allocation on `o_proj=6144` / `down_proj=10752` and per-call stack zero-init.
const SCRATCH_ACT_CAP: usize = 12288;

thread_local! {
    static ACT_I8_SCRATCH: std::cell::RefCell<Vec<i8>> =
        std::cell::RefCell::new(Vec::with_capacity(SCRATCH_ACT_CAP));
}

#[inline]
fn with_act_scratch<R>(needed: usize, f: impl FnOnce(&mut [i8]) -> R) -> R {
    ACT_I8_SCRATCH.with(|cell| {
        if let Ok(mut buf) = cell.try_borrow_mut() {
            if buf.len() < needed {
                buf.resize(needed, 0);
            }
            f(&mut buf[..needed])
        } else {
            let mut fallback = vec![0i8; needed];
            f(&mut fallback[..needed])
        }
    })
}
/// Row threshold above which 2-thread `rayon::join` row split activates.
const RAYON_ROW_SPLIT_THRESHOLD: usize = 512;

#[derive(Clone, Copy)]
struct SyncConstPtr<T>(*const T);
unsafe impl<T> Send for SyncConstPtr<T> {}
unsafe impl<T> Sync for SyncConstPtr<T> {}
impl<T> SyncConstPtr<T> {
    #[inline(always)]
    fn ptr(self) -> *const T {
        self.0
    }
}

#[derive(Clone, Copy)]
struct SyncMutPtr<T>(*mut T);
unsafe impl<T> Send for SyncMutPtr<T> {}
unsafe impl<T> Sync for SyncMutPtr<T> {}
impl<T> SyncMutPtr<T> {
    #[inline(always)]
    fn ptr(self) -> *mut T {
        self.0
    }
}

// ============================================================================
// 1. PackedI2S (BitNet 128-weight Interleaved 2-bit Ternary)
// ============================================================================

/// BitNet-compatible 128-weight interleaved 2-bit ternary matrix (`rows x cols`).
#[derive(Clone, Debug, PartialEq)]
pub struct PackedI2S {
    data: Vec<u8>,
    rows: usize,
    cols: usize,
    scale: f32,
}

impl PackedI2S {
    /// Quantize a row-major FP32 weight matrix (`rows * cols`) using absmean quantization
    /// (`gamma = mean(|W|)`) and pack into `I2_S` 128-weight layout.
    pub fn pack(weights: &[f32], rows: usize, cols: usize) -> Self {
        assert!(
            cols > 0 && cols % I2S_BLOCK_WEIGHTS == 0,
            "PackedI2S::pack: cols ({}) must be a positive multiple of 128",
            cols
        );
        assert_eq!(
            weights.len(),
            rows * cols,
            "PackedI2S::pack: weights length mismatch"
        );

        let sum_abs: f64 = weights.iter().map(|&v| (v as f64).abs()).sum();
        let scale: f32 = if weights.is_empty() || sum_abs == 0.0 {
            0.0
        } else {
            (sum_abs / (weights.len() as f64)) as f32
        };

        let inv_scale = if scale > 0.0 { 1.0f32 / scale } else { 0.0f32 };
        let row_bytes = cols / 4;
        let blocks_per_row = cols / I2S_BLOCK_WEIGHTS;
        let mut data = vec![0u8; rows * row_bytes];

        for r in 0..rows {
            let src_row = &weights[r * cols..(r + 1) * cols];
            let dst_row = &mut data[r * row_bytes..(r + 1) * row_bytes];
            for b in 0..blocks_per_row {
                let s_off = b * I2S_BLOCK_WEIGHTS;
                let d_off = b * I2S_BLOCK_BYTES;
                for j in 0..I2S_BLOCK_BYTES {
                    let q0 = quant_ternary_u2(src_row[s_off + j] * inv_scale);
                    let q1 = quant_ternary_u2(src_row[s_off + j + 32] * inv_scale);
                    let q2 = quant_ternary_u2(src_row[s_off + j + 64] * inv_scale);
                    let q3 = quant_ternary_u2(src_row[s_off + j + 96] * inv_scale);
                    dst_row[d_off + j] = (q0 << 6) | (q1 << 4) | (q2 << 2) | q3;
                }
            }
        }

        Self {
            data,
            rows,
            cols,
            scale,
        }
    }

    /// Pack pre-quantized ternary weights `q in {-1, 0, +1}` with an explicit `scale`.
    pub fn pack_ternary(weights: &[i8], rows: usize, cols: usize, scale: f32) -> Self {
        assert!(
            cols > 0 && cols % I2S_BLOCK_WEIGHTS == 0,
            "PackedI2S::pack_ternary: cols ({}) must be a positive multiple of 128",
            cols
        );
        assert_eq!(
            weights.len(),
            rows * cols,
            "PackedI2S::pack_ternary: weights length mismatch"
        );

        let row_bytes = cols / 4;
        let blocks_per_row = cols / I2S_BLOCK_WEIGHTS;
        let mut data = vec![0u8; rows * row_bytes];

        for r in 0..rows {
            let src_row = &weights[r * cols..(r + 1) * cols];
            let dst_row = &mut data[r * row_bytes..(r + 1) * row_bytes];
            for b in 0..blocks_per_row {
                let s_off = b * I2S_BLOCK_WEIGHTS;
                let d_off = b * I2S_BLOCK_BYTES;
                for j in 0..I2S_BLOCK_BYTES {
                    let q0 = encode_i8_u2(src_row[s_off + j]);
                    let q1 = encode_i8_u2(src_row[s_off + j + 32]);
                    let q2 = encode_i8_u2(src_row[s_off + j + 64]);
                    let q3 = encode_i8_u2(src_row[s_off + j + 96]);
                    dst_row[d_off + j] = (q0 << 6) | (q1 << 4) | (q2 << 2) | q3;
                }
            }
        }

        Self {
            data,
            rows,
            cols,
            scale,
        }
    }

    /// Construct a `PackedI2S` directly from raw `.pfrt` `I2_S` bytes.
    pub fn from_raw_bytes(data: Vec<u8>, rows: usize, cols: usize, scale: f32) -> Self {
        assert!(
            cols > 0 && cols % I2S_BLOCK_WEIGHTS == 0,
            "PackedI2S::from_raw_bytes: cols ({}) must be a positive multiple of 128",
            cols
        );
        let expected = rows * (cols / 4);
        assert_eq!(
            data.len(),
            expected,
            "PackedI2S::from_raw_bytes: expected {} bytes for {}x{}, got {}",
            expected,
            rows,
            cols,
            data.len()
        );
        Self {
            data,
            rows,
            cols,
            scale,
        }
    }

    #[inline]
    pub fn rows(&self) -> usize {
        self.rows
    }

    #[inline]
    pub fn cols(&self) -> usize {
        self.cols
    }

    #[inline]
    pub fn scale(&self) -> f32 {
        self.scale
    }

    #[inline]
    pub fn row_bytes(&self) -> usize {
        self.cols / 4
    }

    #[inline]
    pub fn raw_bytes(&self) -> &[u8] {
        &self.data
    }

    /// Unpack a single row into ternary values `{-1, 0, +1}`.
    pub fn unpack_row_i8(&self, row: usize, out: &mut [i8]) {
        assert!(row < self.rows, "PackedI2S::unpack_row_i8: row out of bounds");
        assert_eq!(out.len(), self.cols);
        let row_bytes = self.row_bytes();
        let src = &self.data[row * row_bytes..(row + 1) * row_bytes];
        let blocks = self.cols / I2S_BLOCK_WEIGHTS;
        for b in 0..blocks {
            let s_off = b * I2S_BLOCK_BYTES;
            let d_off = b * I2S_BLOCK_WEIGHTS;
            for j in 0..I2S_BLOCK_BYTES {
                let byte = src[s_off + j];
                out[d_off + j] = ((byte >> 6) & 0x03) as i8 - 1;
                out[d_off + j + 32] = ((byte >> 4) & 0x03) as i8 - 1;
                out[d_off + j + 64] = ((byte >> 2) & 0x03) as i8 - 1;
                out[d_off + j + 96] = (byte & 0x03) as i8 - 1;
            }
        }
    }

    /// Dequantize the full matrix to row-major FP32 (`scale * q`).
    pub fn to_f32_matrix(&self) -> Vec<f32> {
        let mut out = vec![0.0f32; self.rows * self.cols];
        let mut row_i8 = vec![0i8; self.cols];
        for r in 0..self.rows {
            self.unpack_row_i8(r, &mut row_i8);
            let dst = &mut out[r * self.cols..(r + 1) * self.cols];
            for c in 0..self.cols {
                dst[c] = (row_i8[c] as f32) * self.scale;
            }
        }
        out
    }
}

#[inline]
fn quant_ternary_u2(v: f32) -> u8 {
    let q = v.round();
    if q <= -1.0 {
        0u8
    } else if q >= 1.0 {
        2u8
    } else {
        1u8
    }
}

#[inline]
fn quant_ternary_i8(v: f32) -> i8 {
    let q = v.round();
    if q <= -1.0 {
        -1i8
    } else if q >= 1.0 {
        1i8
    } else {
        0i8
    }
}

#[inline]
fn encode_i8_u2(q: i8) -> u8 {
    debug_assert!((-1..=1).contains(&q));
    if q < 0 {
        0u8
    } else if q > 0 {
        2u8
    } else {
        1u8
    }
}

// ============================================================================
// 2. ScCbbBank (20 atoms, C(20, 3) = 1140 Virtual Phase Operators)
// ============================================================================

/// Zero-copy 3-factor XOR sign view (`a0 ^ a1 ^ a2`) selected from an `ScCbbBank`.
///
/// Bit convention (`CONTRACT_APEX_V2.md` Section 2.1 `"BIT1"`):
/// LSB-first: bit `idx & 7` of byte `idx >> 3`; `1 => -1.0`, `0 => +1.0`.
#[derive(Clone, Copy, Debug)]
pub struct ScCbbTriple<'a> {
    pub a0: &'a [u8],
    pub a1: &'a [u8],
    pub a2: &'a [u8],
    pub indices: (usize, usize, usize),
    pub dim: usize,
}

impl<'a> ScCbbTriple<'a> {
    #[inline]
    pub fn bit_at(&self, idx: usize) -> u8 {
        let byte_idx = idx >> 3;
        let bit_idx = idx & 7;
        ((self.a0[byte_idx] ^ self.a1[byte_idx] ^ self.a2[byte_idx]) >> bit_idx) & 1
    }

    #[inline]
    pub fn sign_at(&self, idx: usize) -> f32 {
        if self.bit_at(idx) == 1 {
            -1.0
        } else {
            1.0
        }
    }

    #[inline]
    fn xor_u32_at(&self, byte_off: usize) -> u32 {
        let b0 = u32::from_le_bytes([
            self.a0[byte_off],
            self.a0[byte_off + 1],
            self.a0[byte_off + 2],
            self.a0[byte_off + 3],
        ]);
        let b1 = u32::from_le_bytes([
            self.a1[byte_off],
            self.a1[byte_off + 1],
            self.a1[byte_off + 2],
            self.a1[byte_off + 3],
        ]);
        let b2 = u32::from_le_bytes([
            self.a2[byte_off],
            self.a2[byte_off + 1],
            self.a2[byte_off + 2],
            self.a2[byte_off + 3],
        ]);
        b0 ^ b1 ^ b2
    }
}

/// 20-atom (or general `n_atoms`) 1-bit packed `SC-CBB` sign basis bank.
///
/// Supports live 3-factor XOR triple selection `a0 ^ a1 ^ a2` yielding all
/// `C(20, 3) = 1,140` distinct virtual phase operators with zero weight duplication.
#[derive(Clone, Debug, PartialEq)]
pub struct ScCbbBank {
    data: Vec<u8>,
    n_atoms: usize,
    dim: usize,
    stride_bytes: usize,
    triples: Vec<(usize, usize, usize)>,
}

impl ScCbbBank {
    /// Construct from raw `.pfrt` v2 `"BIT1"` bytes (`n_atoms * (dim / 8)` bytes).
    pub fn from_raw_bytes(data: Vec<u8>, n_atoms: usize, dim: usize) -> Self {
        assert!(n_atoms >= 1, "ScCbbBank: n_atoms must be >= 1");
        assert!(
            dim > 0 && dim % 8 == 0,
            "ScCbbBank: dim ({}) must be a positive multiple of 8",
            dim
        );
        let stride_bytes = dim / 8;
        assert_eq!(
            data.len(),
            n_atoms * stride_bytes,
            "ScCbbBank: expected {} bytes for {} atoms x {} dim, got {}",
            n_atoms * stride_bytes,
            n_atoms,
            dim,
            data.len()
        );
        let triples = build_full_triple_table(n_atoms);
        Self {
            data,
            n_atoms,
            dim,
            stride_bytes,
            triples,
        }
    }

    /// Pack a sign matrix (`n_atoms * dim`, where `< 0.0 => bit 1`, `>= 0.0 => bit 0`)
    /// into LSB-first `"BIT1"` format.
    pub fn from_signs(signs: &[f32], n_atoms: usize, dim: usize) -> Self {
        assert!(n_atoms >= 1, "ScCbbBank::from_signs: n_atoms must be >= 1");
        assert!(
            dim > 0 && dim % 8 == 0,
            "ScCbbBank::from_signs: dim ({}) must be a positive multiple of 8",
            dim
        );
        assert_eq!(signs.len(), n_atoms * dim);
        let stride_bytes = dim / 8;
        let mut data = vec![0u8; n_atoms * stride_bytes];
        for a in 0..n_atoms {
            let src = &signs[a * dim..(a + 1) * dim];
            let dst = &mut data[a * stride_bytes..(a + 1) * stride_bytes];
            for idx in 0..dim {
                if src[idx] < 0.0 {
                    dst[idx >> 3] |= 1u8 << (idx & 7);
                }
            }
        }
        Self::from_raw_bytes(data, n_atoms, dim)
    }

    /// Generate a deterministic Rademacher (`±1`) 1-bit sign basis using SplitMix64.
    pub fn deterministic_rademacher(n_atoms: usize, dim: usize, seed: u64) -> Self {
        assert!(n_atoms >= 1 && dim > 0 && dim % 8 == 0);
        let stride_bytes = dim / 8;
        let mut data = vec![0u8; n_atoms * stride_bytes];
        let mut state = seed;
        let mut idx = 0usize;
        while idx < data.len() {
            state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = state;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^= z >> 31;
            let bytes = z.to_le_bytes();
            let take = (data.len() - idx).min(8);
            data[idx..idx + take].copy_from_slice(&bytes[..take]);
            idx += take;
        }
        Self::from_raw_bytes(data, n_atoms, dim)
    }

    #[inline]
    pub fn n_atoms(&self) -> usize {
        self.n_atoms
    }

    #[inline]
    pub fn dim(&self) -> usize {
        self.dim
    }

    /// Number of distinct 3-factor XOR virtual operators in this bank (`C(n_atoms, 3)` = 1140 for 20 atoms).
    #[inline]
    pub fn num_virtual_phases(&self) -> usize {
        self.triples.len()
    }

    #[inline]
    pub fn raw_bytes(&self) -> &[u8] {
        &self.data
    }

    #[inline]
    pub fn atom_bytes(&self, atom_idx: usize) -> &[u8] {
        let start = atom_idx * self.stride_bytes;
        &self.data[start..start + self.stride_bytes]
    }

    /// Select the live 3-factor XOR triple `(a0, a1, a2)` for `phase` (`0..1140` for 20 atoms).
    #[inline]
    pub fn triple_for_phase(&self, phase: usize) -> ScCbbTriple<'_> {
        let (i, j, k) = self.triples[phase % self.triples.len()];
        ScCbbTriple {
            a0: self.atom_bytes(i),
            a1: self.atom_bytes(j),
            a2: self.atom_bytes(k),
            indices: (i, j, k),
            dim: self.dim,
        }
    }
}

fn build_full_triple_table(n_atoms: usize) -> Vec<(usize, usize, usize)> {
    let mut all_triples = Vec::new();
    if n_atoms >= 3 {
        for i in 0..n_atoms {
            for j in (i + 1)..n_atoms {
                for k in (j + 1)..n_atoms {
                    all_triples.push((i, j, k));
                }
            }
        }
    } else {
        for p in 0..n_atoms {
            all_triples.push((p % n_atoms, (p + 1) % n_atoms, (p + 2) % n_atoms));
        }
    }
    all_triples
}

// ============================================================================
// 3. Fused AVX2 Activation Quantizer + SC-CBB Sign Scatter + LP-DST Gain
// ============================================================================

/// Statistics returned by per-token symmetric `int8` activation quantization.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct QuantizedActStats {
    /// Dequantization scale `absmax / 127.0` (`0.0` if input is identically zero).
    pub scale: f32,
    /// Sum of quantized `i8` elements, used to cancel the `+1` bias in `u2 = q + 1`.
    pub y_sum: i32,
}

#[inline]
fn round_ties_even_i32(x: f32) -> i32 {
    let r = x.round();
    let diff = (x - r).abs();
    let mut ri = r as i32;
    if diff == 0.5 && (ri & 1) != 0 {
        if r > 0.0 {
            ri -= 1;
        } else {
            ri += 1;
        }
    }
    ri
}

/// Fused AVX2 symmetric `int8` activation quantizer with optional branchless live
/// 3-factor `SC-CBB` 1-bit sign scatter (`vpsllvd` + `vpand` + `vxorps`), scale/round/clamp
/// to `[-127, 127]`, linear `i32 -> i8` pack, and `y_sum` accumulation.
pub fn quantize_act_i8_avx2(
    x: &[f32],
    triple: Option<&ScCbbTriple<'_>>,
    out_q: &mut [i8],
) -> QuantizedActStats {
    assert_eq!(
        x.len(),
        out_q.len(),
        "quantize_act_i8_avx2: length mismatch (x={}, out_q={})",
        x.len(),
        out_q.len()
    );
    if let Some(t) = triple {
        assert!(
            t.dim >= x.len(),
            "quantize_act_i8_avx2: SC-CBB triple dim ({}) < x.len() ({})",
            t.dim,
            x.len()
        );
    }
    if x.is_empty() {
        return QuantizedActStats {
            scale: 0.0,
            y_sum: 0,
        };
    }

    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") {
            return unsafe { quantize_act_i8_avx2_impl(x, triple, out_q) };
        }
    }

    quantize_act_i8_scalar(x, triple, out_q)
}

fn quantize_act_i8_scalar(
    x: &[f32],
    triple: Option<&ScCbbTriple<'_>>,
    out_q: &mut [i8],
) -> QuantizedActStats {
    let mut absmax = 0.0f32;
    for &v in x {
        let a = v.abs();
        if a > absmax {
            absmax = a;
        }
    }
    if absmax == 0.0 || !absmax.is_finite() {
        for q in out_q.iter_mut() {
            *q = 0;
        }
        return QuantizedActStats {
            scale: 0.0,
            y_sum: 0,
        };
    }

    let scale = absmax / 127.0f32;
    let inv_scale = 127.0f32 / absmax;
    let mut y_sum: i32 = 0;

    match triple {
        Some(t) => {
            for i in 0..x.len() {
                let signed = x[i] * t.sign_at(i);
                let q = round_ties_even_i32(signed * inv_scale).clamp(-127, 127) as i8;
                out_q[i] = q;
                y_sum += q as i32;
            }
        }
        None => {
            for i in 0..x.len() {
                let q = round_ties_even_i32(x[i] * inv_scale).clamp(-127, 127) as i8;
                out_q[i] = q;
                y_sum += q as i32;
            }
        }
    }

    QuantizedActStats { scale, y_sum }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn hmax_ps_avx2(v: __m256) -> f32 {
    let hi = _mm256_extractf128_ps(v, 1);
    let lo = _mm256_castps256_ps128(v);
    let m128 = _mm_max_ps(lo, hi);
    let shuf = _mm_movehl_ps(m128, m128);
    let m64 = _mm_max_ps(m128, shuf);
    let shuf2 = _mm_shuffle_ps(m64, m64, 0x55);
    let m32 = _mm_max_ss(m64, shuf2);
    _mm_cvtss_f32(m32)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn hsum_ps_avx2(v: __m256) -> f32 {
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
#[target_feature(enable = "avx2")]
unsafe fn hsum_epi32_avx2(v: __m256i) -> i32 {
    let hi = _mm256_extracti128_si256(v, 1);
    let lo = _mm256_castsi256_si128(v);
    let s128 = _mm_add_epi32(lo, hi);
    let shuf = _mm_unpackhi_epi64(s128, s128);
    let s64 = _mm_add_epi32(s128, shuf);
    let shuf2 = _mm_shuffle_epi32(s64, 0x01);
    let s32 = _mm_add_epi32(s64, shuf2);
    _mm_cvtsi128_si32(s32)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn hsum_ps_f64_avx2(v: __m256) -> f64 {
    let lo = _mm256_cvtps_pd(_mm256_castps256_ps128(v));
    let hi = _mm256_cvtps_pd(_mm256_extractf128_ps(v, 1));
    let sum = _mm256_add_pd(lo, hi);
    let mut tmp = [0.0f64; 4];
    _mm256_storeu_pd(tmp.as_mut_ptr(), sum);
    tmp[0] + tmp[1] + tmp[2] + tmp[3]
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn flip_signs_8_avx2(
    x: __m256,
    bcast_mask: __m256i,
    shifts: __m256i,
    sign_bit: __m256i,
) -> __m256 {
    let shifted = _mm256_sllv_epi32(bcast_mask, shifts);
    let s = _mm256_and_si256(shifted, sign_bit);
    _mm256_xor_ps(x, _mm256_castsi256_ps(s))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn quantize_act_i8_avx2_impl(
    x: &[f32],
    triple: Option<&ScCbbTriple<'_>>,
    out_q: &mut [i8],
) -> QuantizedActStats {
    let n = x.len();
    let x_ptr = x.as_ptr();
    let q_ptr = out_q.as_mut_ptr();

    let abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFF_FFFFu32 as i32));
    let mut vmax0 = _mm256_setzero_ps();
    let mut vmax1 = _mm256_setzero_ps();
    let mut vmax2 = _mm256_setzero_ps();
    let mut vmax3 = _mm256_setzero_ps();

    let mut i = 0usize;
    while i + 32 <= n {
        let a0 = _mm256_and_ps(_mm256_loadu_ps(x_ptr.add(i)), abs_mask);
        let a1 = _mm256_and_ps(_mm256_loadu_ps(x_ptr.add(i + 8)), abs_mask);
        let a2 = _mm256_and_ps(_mm256_loadu_ps(x_ptr.add(i + 16)), abs_mask);
        let a3 = _mm256_and_ps(_mm256_loadu_ps(x_ptr.add(i + 24)), abs_mask);
        vmax0 = _mm256_max_ps(vmax0, a0);
        vmax1 = _mm256_max_ps(vmax1, a1);
        vmax2 = _mm256_max_ps(vmax2, a2);
        vmax3 = _mm256_max_ps(vmax3, a3);
        i += 32;
    }
    while i + 8 <= n {
        let a0 = _mm256_and_ps(_mm256_loadu_ps(x_ptr.add(i)), abs_mask);
        vmax0 = _mm256_max_ps(vmax0, a0);
        i += 8;
    }
    let vmax01 = _mm256_max_ps(vmax0, vmax1);
    let vmax23 = _mm256_max_ps(vmax2, vmax3);
    let mut absmax = hmax_ps_avx2(_mm256_max_ps(vmax01, vmax23));
    while i < n {
        let a = (*x_ptr.add(i)).abs();
        if a > absmax {
            absmax = a;
        }
        i += 1;
    }

    if absmax == 0.0 || !absmax.is_finite() {
        for q in out_q.iter_mut() {
            *q = 0;
        }
        return QuantizedActStats {
            scale: 0.0,
            y_sum: 0,
        };
    }

    let scale = absmax / 127.0f32;
    let inv_scale = 127.0f32 / absmax;
    let v_inv_scale = _mm256_set1_ps(inv_scale);
    let v_min = _mm256_set1_epi32(-127);
    let v_max = _mm256_set1_epi32(127);
    let perm_linear = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
    let mut sum_vec = _mm256_setzero_si256();

    let mut j = 0usize;
    match triple {
        Some(t) => {
            let sign_bit = _mm256_set1_epi32(i32::MIN);
            let sh0 = _mm256_setr_epi32(31, 30, 29, 28, 27, 26, 25, 24);
            let sh1 = _mm256_setr_epi32(23, 22, 21, 20, 19, 18, 17, 16);
            let sh2 = _mm256_setr_epi32(15, 14, 13, 12, 11, 10, 9, 8);
            let sh3 = _mm256_setr_epi32(7, 6, 5, 4, 3, 2, 1, 0);

            while j + 32 <= n {
                let mask32 = t.xor_u32_at(j >> 3);
                let bcast = _mm256_set1_epi32(mask32 as i32);

                let f0 = flip_signs_8_avx2(_mm256_loadu_ps(x_ptr.add(j)), bcast, sh0, sign_bit);
                let f1 =
                    flip_signs_8_avx2(_mm256_loadu_ps(x_ptr.add(j + 8)), bcast, sh1, sign_bit);
                let f2 =
                    flip_signs_8_avx2(_mm256_loadu_ps(x_ptr.add(j + 16)), bcast, sh2, sign_bit);
                let f3 =
                    flip_signs_8_avx2(_mm256_loadu_ps(x_ptr.add(j + 24)), bcast, sh3, sign_bit);

                let i0 = _mm256_max_epi32(
                    v_min,
                    _mm256_min_epi32(v_max, _mm256_cvtps_epi32(_mm256_mul_ps(f0, v_inv_scale))),
                );
                let i1 = _mm256_max_epi32(
                    v_min,
                    _mm256_min_epi32(v_max, _mm256_cvtps_epi32(_mm256_mul_ps(f1, v_inv_scale))),
                );
                let i2 = _mm256_max_epi32(
                    v_min,
                    _mm256_min_epi32(v_max, _mm256_cvtps_epi32(_mm256_mul_ps(f2, v_inv_scale))),
                );
                let i3 = _mm256_max_epi32(
                    v_min,
                    _mm256_min_epi32(v_max, _mm256_cvtps_epi32(_mm256_mul_ps(f3, v_inv_scale))),
                );

                sum_vec = _mm256_add_epi32(
                    sum_vec,
                    _mm256_add_epi32(_mm256_add_epi32(i0, i1), _mm256_add_epi32(i2, i3)),
                );

                let p01 = _mm256_packs_epi32(i0, i1);
                let p23 = _mm256_packs_epi32(i2, i3);
                let p0123 = _mm256_packs_epi16(p01, p23);
                let packed = _mm256_permutevar8x32_epi32(p0123, perm_linear);
                _mm256_storeu_si256(q_ptr.add(j) as *mut __m256i, packed);
                j += 32;
            }
        }
        None => {
            while j + 32 <= n {
                let f0 = _mm256_loadu_ps(x_ptr.add(j));
                let f1 = _mm256_loadu_ps(x_ptr.add(j + 8));
                let f2 = _mm256_loadu_ps(x_ptr.add(j + 16));
                let f3 = _mm256_loadu_ps(x_ptr.add(j + 24));

                let i0 = _mm256_max_epi32(
                    v_min,
                    _mm256_min_epi32(v_max, _mm256_cvtps_epi32(_mm256_mul_ps(f0, v_inv_scale))),
                );
                let i1 = _mm256_max_epi32(
                    v_min,
                    _mm256_min_epi32(v_max, _mm256_cvtps_epi32(_mm256_mul_ps(f1, v_inv_scale))),
                );
                let i2 = _mm256_max_epi32(
                    v_min,
                    _mm256_min_epi32(v_max, _mm256_cvtps_epi32(_mm256_mul_ps(f2, v_inv_scale))),
                );
                let i3 = _mm256_max_epi32(
                    v_min,
                    _mm256_min_epi32(v_max, _mm256_cvtps_epi32(_mm256_mul_ps(f3, v_inv_scale))),
                );

                sum_vec = _mm256_add_epi32(
                    sum_vec,
                    _mm256_add_epi32(_mm256_add_epi32(i0, i1), _mm256_add_epi32(i2, i3)),
                );

                let p01 = _mm256_packs_epi32(i0, i1);
                let p23 = _mm256_packs_epi32(i2, i3);
                let p0123 = _mm256_packs_epi16(p01, p23);
                let packed = _mm256_permutevar8x32_epi32(p0123, perm_linear);
                _mm256_storeu_si256(q_ptr.add(j) as *mut __m256i, packed);
                j += 32;
            }
        }
    }

    let mut y_sum = hsum_epi32_avx2(sum_vec);
    while j < n {
        let raw = *x_ptr.add(j);
        let signed = match triple {
            Some(t) => raw * t.sign_at(j),
            None => raw,
        };
        let q = round_ties_even_i32(signed * inv_scale).clamp(-127, 127) as i8;
        *q_ptr.add(j) = q;
        y_sum += q as i32;
        j += 1;
    }

    QuantizedActStats { scale, y_sum }
}

/// Branchless in-place AVX2 output `SC-CBB` 3-factor XOR phase sign flip.
pub fn apply_sccbb_sign_out_avx2(out: &mut [f32], triple: &ScCbbTriple<'_>) {
    assert!(
        triple.dim >= out.len(),
        "apply_sccbb_sign_out_avx2: triple dim ({}) < out.len() ({})",
        triple.dim,
        out.len()
    );
    if out.is_empty() {
        return;
    }

    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") {
            unsafe {
                apply_sccbb_sign_out_avx2_impl(out, triple);
            }
            return;
        }
    }

    for i in 0..out.len() {
        if triple.bit_at(i) == 1 {
            out[i] = -out[i];
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn apply_sccbb_sign_out_avx2_impl(out: &mut [f32], triple: &ScCbbTriple<'_>) {
    let n = out.len();
    let ptr = out.as_mut_ptr();
    let sign_bit = _mm256_set1_epi32(i32::MIN);
    let sh0 = _mm256_setr_epi32(31, 30, 29, 28, 27, 26, 25, 24);
    let sh1 = _mm256_setr_epi32(23, 22, 21, 20, 19, 18, 17, 16);
    let sh2 = _mm256_setr_epi32(15, 14, 13, 12, 11, 10, 9, 8);
    let sh3 = _mm256_setr_epi32(7, 6, 5, 4, 3, 2, 1, 0);

    let mut i = 0usize;
    while i + 32 <= n {
        let mask32 = triple.xor_u32_at(i >> 3);
        let bcast = _mm256_set1_epi32(mask32 as i32);

        let v0 = flip_signs_8_avx2(_mm256_loadu_ps(ptr.add(i)), bcast, sh0, sign_bit);
        let v1 = flip_signs_8_avx2(_mm256_loadu_ps(ptr.add(i + 8)), bcast, sh1, sign_bit);
        let v2 = flip_signs_8_avx2(_mm256_loadu_ps(ptr.add(i + 16)), bcast, sh2, sign_bit);
        let v3 = flip_signs_8_avx2(_mm256_loadu_ps(ptr.add(i + 24)), bcast, sh3, sign_bit);

        _mm256_storeu_ps(ptr.add(i), v0);
        _mm256_storeu_ps(ptr.add(i + 8), v1);
        _mm256_storeu_ps(ptr.add(i + 16), v2);
        _mm256_storeu_ps(ptr.add(i + 24), v3);
        i += 32;
    }

    while i + 8 <= n {
        let byte_idx = i >> 3;
        let mask8 = (triple.a0[byte_idx] ^ triple.a1[byte_idx] ^ triple.a2[byte_idx]) as i32;
        let bcast = _mm256_set1_epi32(mask8);
        let v0 = flip_signs_8_avx2(_mm256_loadu_ps(ptr.add(i)), bcast, sh0, sign_bit);
        _mm256_storeu_ps(ptr.add(i), v0);
        i += 8;
    }

    while i < n {
        if triple.bit_at(i) == 1 {
            *ptr.add(i) = -*ptr.add(i);
        }
        i += 1;
    }
}

/// Fused AVX2 `LP-DST` per-pass diagonal output gain (`out[i] *= gain[i]`).
pub fn apply_lp_dst_gain_avx2(out: &mut [f32], gain: &[f32]) {
    assert_eq!(
        out.len(),
        gain.len(),
        "apply_lp_dst_gain_avx2: out len ({}) != gain len ({})",
        out.len(),
        gain.len()
    );
    if out.is_empty() {
        return;
    }

    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") {
            unsafe {
                apply_lp_dst_gain_avx2_impl(out, gain);
            }
            return;
        }
    }

    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("neon") {
            unsafe {
                apply_lp_dst_gain_neon(out, gain);
            }
            return;
        }
    }

    for (o, &g) in out.iter_mut().zip(gain.iter()) {
        *o *= g;
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn apply_lp_dst_gain_neon(out: &mut [f32], gain: &[f32]) {
    use std::arch::aarch64::*;
    let n = out.len();
    let op = out.as_mut_ptr();
    let gp = gain.as_ptr();
    let mut i = 0usize;
    while i + 4 <= n {
        let vo = vld1q_f32(op.add(i));
        let vg = vld1q_f32(gp.add(i));
        vst1q_f32(op.add(i), vmulq_f32(vo, vg));
        i += 4;
    }
    while i < n {
        *op.add(i) *= *gp.add(i);
        i += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn apply_lp_dst_gain_avx2_impl(out: &mut [f32], gain: &[f32]) {
    let n = out.len();
    let o_ptr = out.as_mut_ptr();
    let g_ptr = gain.as_ptr();

    let mut i = 0usize;
    while i + 32 <= n {
        let o0 = _mm256_loadu_ps(o_ptr.add(i));
        let o1 = _mm256_loadu_ps(o_ptr.add(i + 8));
        let o2 = _mm256_loadu_ps(o_ptr.add(i + 16));
        let o3 = _mm256_loadu_ps(o_ptr.add(i + 24));
        let g0 = _mm256_loadu_ps(g_ptr.add(i));
        let g1 = _mm256_loadu_ps(g_ptr.add(i + 8));
        let g2 = _mm256_loadu_ps(g_ptr.add(i + 16));
        let g3 = _mm256_loadu_ps(g_ptr.add(i + 24));
        _mm256_storeu_ps(o_ptr.add(i), _mm256_mul_ps(o0, g0));
        _mm256_storeu_ps(o_ptr.add(i + 8), _mm256_mul_ps(o1, g1));
        _mm256_storeu_ps(o_ptr.add(i + 16), _mm256_mul_ps(o2, g2));
        _mm256_storeu_ps(o_ptr.add(i + 24), _mm256_mul_ps(o3, g3));
        i += 32;
    }
    while i + 8 <= n {
        let o0 = _mm256_loadu_ps(o_ptr.add(i));
        let g0 = _mm256_loadu_ps(g_ptr.add(i));
        _mm256_storeu_ps(o_ptr.add(i), _mm256_mul_ps(o0, g0));
        i += 8;
    }
    while i < n {
        *o_ptr.add(i) *= *g_ptr.add(i);
        i += 1;
    }
}

// ============================================================================
// 4. Verified I2_S MatVec & Loop-Folded B4/B8 Kernels
// ============================================================================

/// 4-row register-blocked `I2_S` AVX2 matrix-vector product.
pub fn i2s_row4_matvec(w: &PackedI2S, x_q: &[i8], x_scale: f32, y_sum: i32, out: &mut [f32]) {
    assert_eq!(x_q.len(), w.cols());
    assert_eq!(out.len(), w.rows());

    let combined_scale = w.scale() * x_scale;
    if combined_scale == 0.0 {
        for v in out.iter_mut() {
            *v = 0.0;
        }
        return;
    }

    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") {
            unsafe {
                i2s_row4_matvec_avx2(w, x_q, combined_scale, y_sum, out);
            }
            return;
        }
    }

    i2s_matvec_scalar(w, x_q, combined_scale, y_sum, out);
}

/// Convenience FP32 wrapper combining fused `quantize_act_i8_avx2` + `i2s_row4_matvec`
/// + optional output `apply_sccbb_sign_out_avx2`.
pub fn i2s_matvec_f32(
    w: &PackedI2S,
    x: &[f32],
    in_triple: Option<&ScCbbTriple<'_>>,
    out_triple: Option<&ScCbbTriple<'_>>,
    out: &mut [f32],
) {
    let cols = w.cols();
    with_act_scratch(cols, |q_buf| {
        let stats = quantize_act_i8_avx2(x, in_triple, q_buf);
        i2s_row4_matvec(w, q_buf, stats.scale, stats.y_sum, out);
    });
    if let Some(t_out) = out_triple {
        apply_sccbb_sign_out_avx2(out, t_out);
    }
}

fn i2s_matvec_scalar(w: &PackedI2S, x_q: &[i8], combined_scale: f32, y_sum: i32, out: &mut [f32]) {
    let rows = w.rows();
    let cols = w.cols();
    let row_bytes = w.row_bytes();
    let blocks = cols / I2S_BLOCK_WEIGHTS;
    let w_data = w.raw_bytes();

    for r in 0..rows {
        let src = &w_data[r * row_bytes..(r + 1) * row_bytes];
        let mut acc: i32 = 0;
        for b in 0..blocks {
            let s_off = b * I2S_BLOCK_BYTES;
            let x_off = b * I2S_BLOCK_WEIGHTS;
            for j in 0..I2S_BLOCK_BYTES {
                let byte = src[s_off + j];
                let u0 = ((byte >> 6) & 0x03) as i32;
                let u1 = ((byte >> 4) & 0x03) as i32;
                let u2 = ((byte >> 2) & 0x03) as i32;
                let u3 = (byte & 0x03) as i32;
                acc += u0 * (x_q[x_off + j] as i32)
                    + u1 * (x_q[x_off + j + 32] as i32)
                    + u2 * (x_q[x_off + j + 64] as i32)
                    + u3 * (x_q[x_off + j + 96] as i32);
            }
        }
        out[r] = ((acc - y_sum) as f32) * combined_scale;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn i2s_accum_1row_block(
    w_ptr: *const u8,
    x0: __m256i,
    x1: __m256i,
    x2: __m256i,
    x3: __m256i,
    mask_03: __m256i,
    acc16: __m256i,
) -> __m256i {
    let raw = _mm256_loadu_si256(w_ptr as *const __m256i);
    let q0 = _mm256_and_si256(_mm256_srli_epi16(raw, 6), mask_03);
    let q1 = _mm256_and_si256(_mm256_srli_epi16(raw, 4), mask_03);
    let q2 = _mm256_and_si256(_mm256_srli_epi16(raw, 2), mask_03);
    let q3 = _mm256_and_si256(raw, mask_03);

    let p01 = _mm256_add_epi16(_mm256_maddubs_epi16(q0, x0), _mm256_maddubs_epi16(q1, x1));
    let p23 = _mm256_add_epi16(_mm256_maddubs_epi16(q2, x2), _mm256_maddubs_epi16(q3, x3));
    _mm256_add_epi16(acc16, _mm256_add_epi16(p01, p23))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn i2s_row4_chunk_avx2(
    w_base: *const u8,
    row_bytes: usize,
    n_blocks: usize,
    row_start: usize,
    row_end: usize,
    x_base: *const i8,
    combined_scale: f32,
    y_sum: i32,
    out_ptr: *mut f32,
) {
    let mask_03 = _mm256_set1_epi8(0x03);
    let ones_i16 = _mm256_set1_epi16(1);

    let mut r = row_start;
    while r + 4 <= row_end {
        let p0 = w_base.add(r * row_bytes);
        let p1 = w_base.add((r + 1) * row_bytes);
        let p2 = w_base.add((r + 2) * row_bytes);
        let p3 = w_base.add((r + 3) * row_bytes);

        let mut acc32_0 = _mm256_setzero_si256();
        let mut acc32_1 = _mm256_setzero_si256();
        let mut acc32_2 = _mm256_setzero_si256();
        let mut acc32_3 = _mm256_setzero_si256();

        let mut chunk_start = 0usize;
        while chunk_start < n_blocks {
            let chunk_end = (chunk_start + I2S_SAFE_I16_BLOCKS).min(n_blocks);
            let mut acc16_0 = _mm256_setzero_si256();
            let mut acc16_1 = _mm256_setzero_si256();
            let mut acc16_2 = _mm256_setzero_si256();
            let mut acc16_3 = _mm256_setzero_si256();

            let mut b = chunk_start;
            while b < chunk_end {
                if b + 4 < n_blocks {
                    let pf_off = (b + 4) * I2S_BLOCK_BYTES;
                    _mm_prefetch(p0.add(pf_off) as *const i8, _MM_HINT_T0);
                    _mm_prefetch(p1.add(pf_off) as *const i8, _MM_HINT_T0);
                    _mm_prefetch(p2.add(pf_off) as *const i8, _MM_HINT_T0);
                    _mm_prefetch(p3.add(pf_off) as *const i8, _MM_HINT_T0);
                }

                let x_off = b * I2S_BLOCK_WEIGHTS;
                let x0 = _mm256_loadu_si256(x_base.add(x_off) as *const __m256i);
                let x1 = _mm256_loadu_si256(x_base.add(x_off + 32) as *const __m256i);
                let x2 = _mm256_loadu_si256(x_base.add(x_off + 64) as *const __m256i);
                let x3 = _mm256_loadu_si256(x_base.add(x_off + 96) as *const __m256i);

                let w_off = b * I2S_BLOCK_BYTES;
                acc16_0 = i2s_accum_1row_block(p0.add(w_off), x0, x1, x2, x3, mask_03, acc16_0);
                acc16_1 = i2s_accum_1row_block(p1.add(w_off), x0, x1, x2, x3, mask_03, acc16_1);
                acc16_2 = i2s_accum_1row_block(p2.add(w_off), x0, x1, x2, x3, mask_03, acc16_2);
                acc16_3 = i2s_accum_1row_block(p3.add(w_off), x0, x1, x2, x3, mask_03, acc16_3);

                b += 1;
            }

            acc32_0 = _mm256_add_epi32(acc32_0, _mm256_madd_epi16(acc16_0, ones_i16));
            acc32_1 = _mm256_add_epi32(acc32_1, _mm256_madd_epi16(acc16_1, ones_i16));
            acc32_2 = _mm256_add_epi32(acc32_2, _mm256_madd_epi16(acc16_2, ones_i16));
            acc32_3 = _mm256_add_epi32(acc32_3, _mm256_madd_epi16(acc16_3, ones_i16));

            chunk_start = chunk_end;
        }

        *out_ptr.add(r) = ((hsum_epi32_avx2(acc32_0) - y_sum) as f32) * combined_scale;
        *out_ptr.add(r + 1) = ((hsum_epi32_avx2(acc32_1) - y_sum) as f32) * combined_scale;
        *out_ptr.add(r + 2) = ((hsum_epi32_avx2(acc32_2) - y_sum) as f32) * combined_scale;
        *out_ptr.add(r + 3) = ((hsum_epi32_avx2(acc32_3) - y_sum) as f32) * combined_scale;
        r += 4;
    }

    while r < row_end {
        let p0 = w_base.add(r * row_bytes);
        let mut acc32 = _mm256_setzero_si256();
        let mut chunk_start = 0usize;
        while chunk_start < n_blocks {
            let chunk_end = (chunk_start + I2S_SAFE_I16_BLOCKS).min(n_blocks);
            let mut acc16 = _mm256_setzero_si256();
            let mut b = chunk_start;
            while b < chunk_end {
                let x_off = b * I2S_BLOCK_WEIGHTS;
                let x0 = _mm256_loadu_si256(x_base.add(x_off) as *const __m256i);
                let x1 = _mm256_loadu_si256(x_base.add(x_off + 32) as *const __m256i);
                let x2 = _mm256_loadu_si256(x_base.add(x_off + 64) as *const __m256i);
                let x3 = _mm256_loadu_si256(x_base.add(x_off + 96) as *const __m256i);
                acc16 = i2s_accum_1row_block(
                    p0.add(b * I2S_BLOCK_BYTES),
                    x0,
                    x1,
                    x2,
                    x3,
                    mask_03,
                    acc16,
                );
                b += 1;
            }
            acc32 = _mm256_add_epi32(acc32, _mm256_madd_epi16(acc16, ones_i16));
            chunk_start = chunk_end;
        }
        *out_ptr.add(r) = ((hsum_epi32_avx2(acc32) - y_sum) as f32) * combined_scale;
        r += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn i2s_row4_matvec_avx2(
    w: &PackedI2S,
    x_q: &[i8],
    combined_scale: f32,
    y_sum: i32,
    out: &mut [f32],
) {
    let rows = w.rows();
    let cols = w.cols();
    let row_bytes = w.row_bytes();
    let n_blocks = cols / I2S_BLOCK_WEIGHTS;
    let w_base = SyncConstPtr(w.raw_bytes().as_ptr());
    let x_base = SyncConstPtr(x_q.as_ptr());
    let out_ptr = SyncMutPtr(out.as_mut_ptr());

    if rows >= RAYON_ROW_SPLIT_THRESHOLD {
        let mid = ((rows / 2) & !3).max(4);
        rayon::join(
            || i2s_row4_chunk_avx2(w_base.ptr(), row_bytes, n_blocks, 0, mid, x_base.ptr(), combined_scale, y_sum, out_ptr.ptr()),
            || i2s_row4_chunk_avx2(w_base.ptr(), row_bytes, n_blocks, mid, rows, x_base.ptr(), combined_scale, y_sum, out_ptr.ptr()),
        );
    } else {
        i2s_row4_chunk_avx2(w_base.ptr(), row_bytes, n_blocks, 0, rows, x_base.ptr(), combined_scale, y_sum, out_ptr.ptr());
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn accum_lane_4q(
    q0: __m256i,
    q1: __m256i,
    q2: __m256i,
    q3: __m256i,
    x_ptr: *const i8,
    acc16: __m256i,
) -> __m256i {
    let p0 = _mm256_maddubs_epi16(q0, _mm256_loadu_si256(x_ptr as *const __m256i));
    let p1 = _mm256_maddubs_epi16(q1, _mm256_loadu_si256(x_ptr.add(32) as *const __m256i));
    let p2 = _mm256_maddubs_epi16(q2, _mm256_loadu_si256(x_ptr.add(64) as *const __m256i));
    let p3 = _mm256_maddubs_epi16(q3, _mm256_loadu_si256(x_ptr.add(96) as *const __m256i));
    _mm256_add_epi16(
        acc16,
        _mm256_add_epi16(_mm256_add_epi16(p0, p1), _mm256_add_epi16(p2, p3)),
    )
}

/// 4-lane loop-folded `I2_S` matvec with live per-lane `SC-CBB` phase folding.
pub fn loopfold_b4_matvec(
    w: &PackedI2S,
    xs: [&[f32]; 4],
    in_bank: Option<&ScCbbBank>,
    in_phases: [usize; 4],
    out_bank: Option<&ScCbbBank>,
    out_phases: [usize; 4],
    mut outs: [&mut [f32]; 4],
) {
    let cols = w.cols();
    let rows = w.rows();
    for l in 0..4 {
        assert_eq!(xs[l].len(), cols);
        assert_eq!(outs[l].len(), rows);
    }

    let mut stats = [QuantizedActStats {
        scale: 0.0,
        y_sum: 0,
    }; 4];

    if cols <= 4096 {
        let mut q_stack = [[0i8; 4096]; 4];
        for l in 0..4 {
            let t_in = in_bank.map(|b| b.triple_for_phase(in_phases[l]));
            stats[l] = quantize_act_i8_avx2(xs[l], t_in.as_ref(), &mut q_stack[l][..cols]);
        }
        let q_refs: [&[i8]; 4] = [
            &q_stack[0][..cols],
            &q_stack[1][..cols],
            &q_stack[2][..cols],
            &q_stack[3][..cols],
        ];
        i2s_b4_matvec_prequant(w, q_refs, stats, &mut outs);
    } else {
        let mut q_vecs = [
            vec![0i8; cols],
            vec![0i8; cols],
            vec![0i8; cols],
            vec![0i8; cols],
        ];
        for l in 0..4 {
            let t_in = in_bank.map(|b| b.triple_for_phase(in_phases[l]));
            stats[l] = quantize_act_i8_avx2(xs[l], t_in.as_ref(), &mut q_vecs[l]);
        }
        let q_refs: [&[i8]; 4] = [&q_vecs[0], &q_vecs[1], &q_vecs[2], &q_vecs[3]];
        i2s_b4_matvec_prequant(w, q_refs, stats, &mut outs);
    }

    if let Some(ob) = out_bank {
        for l in 0..4 {
            let t_out = ob.triple_for_phase(out_phases[l]);
            apply_sccbb_sign_out_avx2(outs[l], &t_out);
        }
    }
}

/// Low-level 4-lane pre-quantized `I2_S` matvec kernel.
pub fn i2s_b4_matvec_prequant(
    w: &PackedI2S,
    x_qs: [&[i8]; 4],
    stats: [QuantizedActStats; 4],
    outs: &mut [&mut [f32]; 4],
) {
    let cols = w.cols();
    let rows = w.rows();
    for l in 0..4 {
        assert_eq!(x_qs[l].len(), cols);
        assert_eq!(outs[l].len(), rows);
    }

    let scales = [
        w.scale() * stats[0].scale,
        w.scale() * stats[1].scale,
        w.scale() * stats[2].scale,
        w.scale() * stats[3].scale,
    ];
    let y_sums = [
        stats[0].y_sum,
        stats[1].y_sum,
        stats[2].y_sum,
        stats[3].y_sum,
    ];

    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") {
            unsafe {
                i2s_b4_matvec_avx2(w, x_qs, scales, y_sums, outs);
            }
            return;
        }
    }

    for l in 0..4 {
        i2s_matvec_scalar(w, x_qs[l], scales[l], y_sums[l], outs[l]);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn i2s_b4_matvec_avx2(
    w: &PackedI2S,
    x_qs: [&[i8]; 4],
    scales: [f32; 4],
    y_sums: [i32; 4],
    outs: &mut [&mut [f32]; 4],
) {
    let rows = w.rows();
    let cols = w.cols();
    let row_bytes = w.row_bytes();
    let n_blocks = cols / I2S_BLOCK_WEIGHTS;
    let w_base = w.raw_bytes().as_ptr();

    let xp0 = x_qs[0].as_ptr();
    let xp1 = x_qs[1].as_ptr();
    let xp2 = x_qs[2].as_ptr();
    let xp3 = x_qs[3].as_ptr();

    let mask_03 = _mm256_set1_epi8(0x03);
    let ones_i16 = _mm256_set1_epi16(1);

    for r in 0..rows {
        let w_row = w_base.add(r * row_bytes);
        if r + 1 < rows {
            _mm_prefetch(w_base.add((r + 1) * row_bytes) as *const i8, _MM_HINT_T0);
        }

        let mut acc32_0 = _mm256_setzero_si256();
        let mut acc32_1 = _mm256_setzero_si256();
        let mut acc32_2 = _mm256_setzero_si256();
        let mut acc32_3 = _mm256_setzero_si256();

        let mut chunk_start = 0usize;
        while chunk_start < n_blocks {
            let chunk_end = (chunk_start + I2S_SAFE_I16_BLOCKS).min(n_blocks);
            let mut acc16_0 = _mm256_setzero_si256();
            let mut acc16_1 = _mm256_setzero_si256();
            let mut acc16_2 = _mm256_setzero_si256();
            let mut acc16_3 = _mm256_setzero_si256();

            let mut b = chunk_start;
            while b < chunk_end {
                if b + 4 < n_blocks {
                    _mm_prefetch(
                        w_row.add((b + 4) * I2S_BLOCK_BYTES) as *const i8,
                        _MM_HINT_T0,
                    );
                }
                let raw = _mm256_loadu_si256(w_row.add(b * I2S_BLOCK_BYTES) as *const __m256i);
                let q0 = _mm256_and_si256(_mm256_srli_epi16(raw, 6), mask_03);
                let q1 = _mm256_and_si256(_mm256_srli_epi16(raw, 4), mask_03);
                let q2 = _mm256_and_si256(_mm256_srli_epi16(raw, 2), mask_03);
                let q3 = _mm256_and_si256(raw, mask_03);

                let x_off = b * I2S_BLOCK_WEIGHTS;
                acc16_0 = accum_lane_4q(q0, q1, q2, q3, xp0.add(x_off), acc16_0);
                acc16_1 = accum_lane_4q(q0, q1, q2, q3, xp1.add(x_off), acc16_1);
                acc16_2 = accum_lane_4q(q0, q1, q2, q3, xp2.add(x_off), acc16_2);
                acc16_3 = accum_lane_4q(q0, q1, q2, q3, xp3.add(x_off), acc16_3);
                b += 1;
            }

            acc32_0 = _mm256_add_epi32(acc32_0, _mm256_madd_epi16(acc16_0, ones_i16));
            acc32_1 = _mm256_add_epi32(acc32_1, _mm256_madd_epi16(acc16_1, ones_i16));
            acc32_2 = _mm256_add_epi32(acc32_2, _mm256_madd_epi16(acc16_2, ones_i16));
            acc32_3 = _mm256_add_epi32(acc32_3, _mm256_madd_epi16(acc16_3, ones_i16));
            chunk_start = chunk_end;
        }

        outs[0][r] = ((hsum_epi32_avx2(acc32_0) - y_sums[0]) as f32) * scales[0];
        outs[1][r] = ((hsum_epi32_avx2(acc32_1) - y_sums[1]) as f32) * scales[1];
        outs[2][r] = ((hsum_epi32_avx2(acc32_2) - y_sums[2]) as f32) * scales[2];
        outs[3][r] = ((hsum_epi32_avx2(acc32_3) - y_sums[3]) as f32) * scales[3];
    }
}

/// Gather salient input activations for 8 lanes with optional `SC-CBB` input sign fold.
fn gather_dtr_x_sal_batch8(
    patch: &DtrResidualPatch,
    xs: [&[f32]; 8],
    in_bank: Option<&ScCbbBank>,
    in_phases: [usize; 8],
) -> [Vec<f32>; 8] {
    let n_sal = patch.salient_cols.len();
    let mut x_sal: [Vec<f32>; 8] = [
        vec![0.0f32; n_sal],
        vec![0.0f32; n_sal],
        vec![0.0f32; n_sal],
        vec![0.0f32; n_sal],
        vec![0.0f32; n_sal],
        vec![0.0f32; n_sal],
        vec![0.0f32; n_sal],
        vec![0.0f32; n_sal],
    ];
    for l in 0..8 {
        if let Some(bank) = in_bank {
            let t_in = bank.triple_for_phase(in_phases[l]);
            for (j, &c) in patch.salient_cols.iter().enumerate() {
                x_sal[l][j] = xs[l][c] * t_in.sign_at(c);
            }
        } else {
            for (j, &c) in patch.salient_cols.iter().enumerate() {
                x_sal[l][j] = xs[l][c];
            }
        }
    }
    x_sal
}

/// Fused 8-lane loop-folded `I2_S` matvec with spill-free 1-quarter AVX2 inner loop,
/// stack scratch up to `cols <= 12288`, 2-thread `rayon::join` row split (`rows >= 512`),
/// and single-pass fused `DTR-1%` + `SC-CBB` output sign + `row_ratios` + `LP-DST` epilogue
/// achieving literal `0.00e0` bit-exact parity with 8x sequential `matvec_with_dtr`.
#[allow(clippy::too_many_arguments)]
pub fn loopfold_b8_matvec_fused(
    w: &PackedI2S,
    xs: [&[f32]; 8],
    in_bank: Option<&ScCbbBank>,
    in_phases: [usize; 8],
    out_bank: Option<&ScCbbBank>,
    out_phases: [usize; 8],
    row_ratios: Option<&[f32]>,
    lp_dst_gains: Option<[&[f32]; 8]>,
    dtr: Option<&DtrResidualPatch>,
    mut outs: [&mut [f32]; 8],
) {
    let cols = w.cols();
    let rows = w.rows();
    for l in 0..8 {
        assert_eq!(xs[l].len(), cols);
        assert_eq!(outs[l].len(), rows);
    }
    if let Some(rr) = row_ratios {
        assert_eq!(rr.len(), rows);
    }
    if let Some(gs) = lp_dst_gains {
        for l in 0..8 {
            assert_eq!(gs[l].len(), rows);
        }
    }
    if let Some(p) = dtr {
        assert_eq!(p.rows, rows);
        assert_eq!(p.in_cols, cols);
    }

    let mut stats = [QuantizedActStats {
        scale: 0.0,
        y_sum: 0,
    }; 8];
    let dtr_x_sal = dtr.map(|p| gather_dtr_x_sal_batch8(p, xs, in_bank, in_phases));

    with_act_scratch(cols * 8, |q_all| {
        for l in 0..8 {
            let t_in = in_bank.map(|b| b.triple_for_phase(in_phases[l]));
            stats[l] =
                quantize_act_i8_avx2(xs[l], t_in.as_ref(), &mut q_all[l * cols..(l + 1) * cols]);
        }
        let q_refs: [&[i8]; 8] = [
            &q_all[0..cols],
            &q_all[cols..2 * cols],
            &q_all[2 * cols..3 * cols],
            &q_all[3 * cols..4 * cols],
            &q_all[4 * cols..5 * cols],
            &q_all[5 * cols..6 * cols],
            &q_all[6 * cols..7 * cols],
            &q_all[7 * cols..8 * cols],
        ];
        i2s_b8_fused_dispatch(
            w,
            q_refs,
            stats,
            out_bank,
            out_phases,
            row_ratios,
            lp_dst_gains,
            dtr,
            dtr_x_sal.as_ref(),
            &mut outs,
        );
    });
}

/// 8-lane loop-folded `I2_S` matvec with spill-free 1-quarter AVX2 inner loop,
/// stack scratch up to `cols <= 12288`, `rayon::join` 2-thread row split, and live `SC-CBB` folding.
pub fn loopfold_b8_matvec(
    w: &PackedI2S,
    xs: [&[f32]; 8],
    in_bank: Option<&ScCbbBank>,
    in_phases: [usize; 8],
    out_bank: Option<&ScCbbBank>,
    out_phases: [usize; 8],
    outs: [&mut [f32]; 8],
) {
    loopfold_b8_matvec_fused(
        w, xs, in_bank, in_phases, out_bank, out_phases, None, None, None, outs,
    );
}

/// Low-level 8-lane pre-quantized `I2_S` matvec kernel (spill-free 1-quarter AVX2 + 2-thread split).
pub fn i2s_b8_matvec_prequant(
    w: &PackedI2S,
    x_qs: [&[i8]; 8],
    stats: [QuantizedActStats; 8],
    outs: &mut [&mut [f32]; 8],
) {
    let cols = w.cols();
    let rows = w.rows();
    for l in 0..8 {
        assert_eq!(x_qs[l].len(), cols);
        assert_eq!(outs[l].len(), rows);
    }
    i2s_b8_fused_dispatch(w, x_qs, stats, None, [0; 8], None, None, None, None, outs);
}

#[allow(clippy::too_many_arguments)]
fn i2s_b8_fused_dispatch(
    w: &PackedI2S,
    x_qs: [&[i8]; 8],
    stats: [QuantizedActStats; 8],
    out_bank: Option<&ScCbbBank>,
    out_phases: [usize; 8],
    row_ratios: Option<&[f32]>,
    lp_dst_gains: Option<[&[f32]; 8]>,
    dtr: Option<&DtrResidualPatch>,
    dtr_x_sal: Option<&[Vec<f32>; 8]>,
    outs: &mut [&mut [f32]; 8],
) {
    let rows = w.rows();
    let cols = w.cols();
    let scales = [
        w.scale() * stats[0].scale,
        w.scale() * stats[1].scale,
        w.scale() * stats[2].scale,
        w.scale() * stats[3].scale,
        w.scale() * stats[4].scale,
        w.scale() * stats[5].scale,
        w.scale() * stats[6].scale,
        w.scale() * stats[7].scale,
    ];
    let y_sums = [
        stats[0].y_sum,
        stats[1].y_sum,
        stats[2].y_sum,
        stats[3].y_sum,
        stats[4].y_sum,
        stats[5].y_sum,
        stats[6].y_sum,
        stats[7].y_sum,
    ];

    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") {
            let w_base = SyncConstPtr(w.raw_bytes().as_ptr());
            let q_ptrs = [
                SyncConstPtr(x_qs[0].as_ptr()),
                SyncConstPtr(x_qs[1].as_ptr()),
                SyncConstPtr(x_qs[2].as_ptr()),
                SyncConstPtr(x_qs[3].as_ptr()),
                SyncConstPtr(x_qs[4].as_ptr()),
                SyncConstPtr(x_qs[5].as_ptr()),
                SyncConstPtr(x_qs[6].as_ptr()),
                SyncConstPtr(x_qs[7].as_ptr()),
            ];
            let out_ptrs = [
                SyncMutPtr(outs[0].as_mut_ptr()),
                SyncMutPtr(outs[1].as_mut_ptr()),
                SyncMutPtr(outs[2].as_mut_ptr()),
                SyncMutPtr(outs[3].as_mut_ptr()),
                SyncMutPtr(outs[4].as_mut_ptr()),
                SyncMutPtr(outs[5].as_mut_ptr()),
                SyncMutPtr(outs[6].as_mut_ptr()),
                SyncMutPtr(outs[7].as_mut_ptr()),
            ];
            let out_triples = out_bank.map(|ob| {
                let mut arr = [(
                    SyncConstPtr(std::ptr::null::<u8>()),
                    SyncConstPtr(std::ptr::null::<u8>()),
                    SyncConstPtr(std::ptr::null::<u8>()),
                ); 8];
                for l in 0..8 {
                    let t = ob.triple_for_phase(out_phases[l]);
                    arr[l] = (
                        SyncConstPtr(t.a0.as_ptr()),
                        SyncConstPtr(t.a1.as_ptr()),
                        SyncConstPtr(t.a2.as_ptr()),
                    );
                }
                arr
            });
            let rr_ptr = row_ratios.map(|r| SyncConstPtr(r.as_ptr()));
            let lp_ptrs = lp_dst_gains.map(|gs| {
                [
                    SyncConstPtr(gs[0].as_ptr()),
                    SyncConstPtr(gs[1].as_ptr()),
                    SyncConstPtr(gs[2].as_ptr()),
                    SyncConstPtr(gs[3].as_ptr()),
                    SyncConstPtr(gs[4].as_ptr()),
                    SyncConstPtr(gs[5].as_ptr()),
                    SyncConstPtr(gs[6].as_ptr()),
                    SyncConstPtr(gs[7].as_ptr()),
                ]
            });
            let dtr_pack = match (dtr, dtr_x_sal) {
                (Some(p), Some(xs_sal)) => Some((
                    SyncConstPtr(p.q2_trits.as_ptr()),
                    SyncConstPtr(p.s2_scales.as_ptr()),
                    p.salient_cols.len(),
                    [
                        SyncConstPtr(xs_sal[0].as_ptr()),
                        SyncConstPtr(xs_sal[1].as_ptr()),
                        SyncConstPtr(xs_sal[2].as_ptr()),
                        SyncConstPtr(xs_sal[3].as_ptr()),
                        SyncConstPtr(xs_sal[4].as_ptr()),
                        SyncConstPtr(xs_sal[5].as_ptr()),
                        SyncConstPtr(xs_sal[6].as_ptr()),
                        SyncConstPtr(xs_sal[7].as_ptr()),
                    ],
                )),
                _ => None,
            };

            if rows >= RAYON_ROW_SPLIT_THRESHOLD {
                let mid = rows / 2;
                rayon::join(
                    || unsafe {
                        i2s_b8_fused_row_chunk_avx2(
                            w_base, cols, 0, mid, q_ptrs, scales, y_sums, out_triples, rr_ptr,
                            lp_ptrs, dtr_pack, out_ptrs,
                        );
                    },
                    || unsafe {
                        i2s_b8_fused_row_chunk_avx2(
                            w_base, cols, mid, rows, q_ptrs, scales, y_sums, out_triples, rr_ptr,
                            lp_ptrs, dtr_pack, out_ptrs,
                        );
                    },
                );
            } else {
                unsafe {
                    i2s_b8_fused_row_chunk_avx2(
                        w_base, cols, 0, rows, q_ptrs, scales, y_sums, out_triples, rr_ptr,
                        lp_ptrs, dtr_pack, out_ptrs,
                    );
                }
            }
            return;
        }
    }

    // Scalar fallback with identical fused semantics
    for l in 0..8 {
        i2s_matvec_scalar(w, x_qs[l], scales[l], y_sums[l], outs[l]);
        let t_out = out_bank.map(|b| b.triple_for_phase(out_phases[l]));
        if let Some(ref t) = t_out {
            for r in 0..rows {
                outs[l][r] *= t.sign_at(r);
            }
        }
        if let Some(rr) = row_ratios {
            for r in 0..rows {
                outs[l][r] *= rr[r];
            }
        }
        if let Some(gs) = lp_dst_gains {
            for r in 0..rows {
                outs[l][r] *= gs[l][r];
            }
        }
        if let (Some(p), Some(xs_sal)) = (dtr, dtr_x_sal) {
            let n_sal = p.salient_cols.len();
            for r in 0..rows {
                let mut delta =
                    dtr_dot_addsub_scalar(&p.q2_trits[r * n_sal..(r + 1) * n_sal], &xs_sal[l])
                        * p.s2_scales[r];
                if let Some(ref t) = t_out {
                    delta *= t.sign_at(r);
                }
                if let Some(gs) = lp_dst_gains {
                    delta *= gs[l][r];
                }
                outs[l][r] += delta;
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn dtr_row_batch8_avx2(
    q2_row: *const i8,
    s2: f32,
    n_sal: usize,
    x_sal_ptrs: [SyncConstPtr<f32>; 8],
) -> [f32; 8] {
    let zero_i = _mm256_setzero_si256();
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut acc2 = _mm256_setzero_ps();
    let mut acc3 = _mm256_setzero_ps();
    let mut acc4 = _mm256_setzero_ps();
    let mut acc5 = _mm256_setzero_ps();
    let mut acc6 = _mm256_setzero_ps();
    let mut acc7 = _mm256_setzero_ps();

    let mut j = 0usize;
    while j + 8 <= n_sal {
        let q8 = _mm_loadl_epi64(q2_row.add(j) as *const __m128i);
        let q32 = _mm256_cvtepi8_epi32(q8);
        let pos = _mm256_castsi256_ps(_mm256_cmpgt_epi32(q32, zero_i));
        let neg = _mm256_castsi256_ps(_mm256_cmpgt_epi32(zero_i, q32));

        let x0 = _mm256_loadu_ps(x_sal_ptrs[0].ptr().add(j));
        acc0 = _mm256_sub_ps(_mm256_add_ps(acc0, _mm256_and_ps(x0, pos)), _mm256_and_ps(x0, neg));
        let x1 = _mm256_loadu_ps(x_sal_ptrs[1].ptr().add(j));
        acc1 = _mm256_sub_ps(_mm256_add_ps(acc1, _mm256_and_ps(x1, pos)), _mm256_and_ps(x1, neg));
        let x2 = _mm256_loadu_ps(x_sal_ptrs[2].ptr().add(j));
        acc2 = _mm256_sub_ps(_mm256_add_ps(acc2, _mm256_and_ps(x2, pos)), _mm256_and_ps(x2, neg));
        let x3 = _mm256_loadu_ps(x_sal_ptrs[3].ptr().add(j));
        acc3 = _mm256_sub_ps(_mm256_add_ps(acc3, _mm256_and_ps(x3, pos)), _mm256_and_ps(x3, neg));
        let x4 = _mm256_loadu_ps(x_sal_ptrs[4].ptr().add(j));
        acc4 = _mm256_sub_ps(_mm256_add_ps(acc4, _mm256_and_ps(x4, pos)), _mm256_and_ps(x4, neg));
        let x5 = _mm256_loadu_ps(x_sal_ptrs[5].ptr().add(j));
        acc5 = _mm256_sub_ps(_mm256_add_ps(acc5, _mm256_and_ps(x5, pos)), _mm256_and_ps(x5, neg));
        let x6 = _mm256_loadu_ps(x_sal_ptrs[6].ptr().add(j));
        acc6 = _mm256_sub_ps(_mm256_add_ps(acc6, _mm256_and_ps(x6, pos)), _mm256_and_ps(x6, neg));
        let x7 = _mm256_loadu_ps(x_sal_ptrs[7].ptr().add(j));
        acc7 = _mm256_sub_ps(_mm256_add_ps(acc7, _mm256_and_ps(x7, pos)), _mm256_and_ps(x7, neg));
        j += 8;
    }

    let mut sums = [
        hsum_ps_avx2(acc0),
        hsum_ps_avx2(acc1),
        hsum_ps_avx2(acc2),
        hsum_ps_avx2(acc3),
        hsum_ps_avx2(acc4),
        hsum_ps_avx2(acc5),
        hsum_ps_avx2(acc6),
        hsum_ps_avx2(acc7),
    ];
    while j < n_sal {
        let q = *q2_row.add(j);
        if q > 0 {
            for l in 0..8 {
                sums[l] += *x_sal_ptrs[l].ptr().add(j);
            }
        } else if q < 0 {
            for l in 0..8 {
                sums[l] -= *x_sal_ptrs[l].ptr().add(j);
            }
        }
        j += 1;
    }
    for l in 0..8 {
        sums[l] *= s2;
    }
    sums
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
unsafe fn i2s_b8_fused_row_chunk_avx2(
    w_base: SyncConstPtr<u8>,
    cols: usize,
    row_start: usize,
    row_end: usize,
    q_ptrs: [SyncConstPtr<i8>; 8],
    scales: [f32; 8],
    y_sums: [i32; 8],
    out_triples: Option<[(SyncConstPtr<u8>, SyncConstPtr<u8>, SyncConstPtr<u8>); 8]>,
    row_ratios: Option<SyncConstPtr<f32>>,
    lp_gains: Option<[SyncConstPtr<f32>; 8]>,
    dtr_pack: Option<(SyncConstPtr<i8>, SyncConstPtr<f32>, usize, [SyncConstPtr<f32>; 8])>,
    out_ptrs: [SyncMutPtr<f32>; 8],
) {
    let n_blocks = cols / I2S_BLOCK_WEIGHTS;
    let row_bytes = n_blocks * I2S_BLOCK_BYTES;
    let wb = w_base.ptr();
    let xp0 = q_ptrs[0].ptr();
    let xp1 = q_ptrs[1].ptr();
    let xp2 = q_ptrs[2].ptr();
    let xp3 = q_ptrs[3].ptr();
    let xp4 = q_ptrs[4].ptr();
    let xp5 = q_ptrs[5].ptr();
    let xp6 = q_ptrs[6].ptr();
    let xp7 = q_ptrs[7].ptr();

    let mask_03 = _mm256_set1_epi8(0x03);
    let ones_i16 = _mm256_set1_epi16(1);

    for r in row_start..row_end {
        let w_row = wb.add(r * row_bytes);
        if r + 1 < row_end {
            _mm_prefetch(wb.add((r + 1) * row_bytes) as *const i8, _MM_HINT_T0);
        }

        let mut acc32 = [_mm256_setzero_si256(); 8];
        let mut b = 0usize;
        while b < n_blocks {
            let chunk_end = (b + I2S_SAFE_I16_BLOCKS).min(n_blocks);
            let mut a0 = _mm256_setzero_si256();
            let mut a1 = _mm256_setzero_si256();
            let mut a2 = _mm256_setzero_si256();
            let mut a3 = _mm256_setzero_si256();
            let mut a4 = _mm256_setzero_si256();
            let mut a5 = _mm256_setzero_si256();
            let mut a6 = _mm256_setzero_si256();
            let mut a7 = _mm256_setzero_si256();

            while b < chunk_end {
                let raw = _mm256_loadu_si256(w_row.add(b * I2S_BLOCK_BYTES) as *const __m256i);
                let col_base = b * I2S_BLOCK_WEIGHTS;

                // Spill-free 1-quarter-at-a-time schedule (<= 13 YMM live registers, ZERO stack spills)
                let q0 = _mm256_and_si256(_mm256_srli_epi16(raw, 6), mask_03);
                a0 = _mm256_add_epi16(a0, _mm256_maddubs_epi16(q0, _mm256_loadu_si256(xp0.add(col_base) as *const __m256i)));
                a1 = _mm256_add_epi16(a1, _mm256_maddubs_epi16(q0, _mm256_loadu_si256(xp1.add(col_base) as *const __m256i)));
                a2 = _mm256_add_epi16(a2, _mm256_maddubs_epi16(q0, _mm256_loadu_si256(xp2.add(col_base) as *const __m256i)));
                a3 = _mm256_add_epi16(a3, _mm256_maddubs_epi16(q0, _mm256_loadu_si256(xp3.add(col_base) as *const __m256i)));
                a4 = _mm256_add_epi16(a4, _mm256_maddubs_epi16(q0, _mm256_loadu_si256(xp4.add(col_base) as *const __m256i)));
                a5 = _mm256_add_epi16(a5, _mm256_maddubs_epi16(q0, _mm256_loadu_si256(xp5.add(col_base) as *const __m256i)));
                a6 = _mm256_add_epi16(a6, _mm256_maddubs_epi16(q0, _mm256_loadu_si256(xp6.add(col_base) as *const __m256i)));
                a7 = _mm256_add_epi16(a7, _mm256_maddubs_epi16(q0, _mm256_loadu_si256(xp7.add(col_base) as *const __m256i)));

                let q1 = _mm256_and_si256(_mm256_srli_epi16(raw, 4), mask_03);
                a0 = _mm256_add_epi16(a0, _mm256_maddubs_epi16(q1, _mm256_loadu_si256(xp0.add(col_base + 32) as *const __m256i)));
                a1 = _mm256_add_epi16(a1, _mm256_maddubs_epi16(q1, _mm256_loadu_si256(xp1.add(col_base + 32) as *const __m256i)));
                a2 = _mm256_add_epi16(a2, _mm256_maddubs_epi16(q1, _mm256_loadu_si256(xp2.add(col_base + 32) as *const __m256i)));
                a3 = _mm256_add_epi16(a3, _mm256_maddubs_epi16(q1, _mm256_loadu_si256(xp3.add(col_base + 32) as *const __m256i)));
                a4 = _mm256_add_epi16(a4, _mm256_maddubs_epi16(q1, _mm256_loadu_si256(xp4.add(col_base + 32) as *const __m256i)));
                a5 = _mm256_add_epi16(a5, _mm256_maddubs_epi16(q1, _mm256_loadu_si256(xp5.add(col_base + 32) as *const __m256i)));
                a6 = _mm256_add_epi16(a6, _mm256_maddubs_epi16(q1, _mm256_loadu_si256(xp6.add(col_base + 32) as *const __m256i)));
                a7 = _mm256_add_epi16(a7, _mm256_maddubs_epi16(q1, _mm256_loadu_si256(xp7.add(col_base + 32) as *const __m256i)));

                let q2 = _mm256_and_si256(_mm256_srli_epi16(raw, 2), mask_03);
                a0 = _mm256_add_epi16(a0, _mm256_maddubs_epi16(q2, _mm256_loadu_si256(xp0.add(col_base + 64) as *const __m256i)));
                a1 = _mm256_add_epi16(a1, _mm256_maddubs_epi16(q2, _mm256_loadu_si256(xp1.add(col_base + 64) as *const __m256i)));
                a2 = _mm256_add_epi16(a2, _mm256_maddubs_epi16(q2, _mm256_loadu_si256(xp2.add(col_base + 64) as *const __m256i)));
                a3 = _mm256_add_epi16(a3, _mm256_maddubs_epi16(q2, _mm256_loadu_si256(xp3.add(col_base + 64) as *const __m256i)));
                a4 = _mm256_add_epi16(a4, _mm256_maddubs_epi16(q2, _mm256_loadu_si256(xp4.add(col_base + 64) as *const __m256i)));
                a5 = _mm256_add_epi16(a5, _mm256_maddubs_epi16(q2, _mm256_loadu_si256(xp5.add(col_base + 64) as *const __m256i)));
                a6 = _mm256_add_epi16(a6, _mm256_maddubs_epi16(q2, _mm256_loadu_si256(xp6.add(col_base + 64) as *const __m256i)));
                a7 = _mm256_add_epi16(a7, _mm256_maddubs_epi16(q2, _mm256_loadu_si256(xp7.add(col_base + 64) as *const __m256i)));

                let q3 = _mm256_and_si256(raw, mask_03);
                a0 = _mm256_add_epi16(a0, _mm256_maddubs_epi16(q3, _mm256_loadu_si256(xp0.add(col_base + 96) as *const __m256i)));
                a1 = _mm256_add_epi16(a1, _mm256_maddubs_epi16(q3, _mm256_loadu_si256(xp1.add(col_base + 96) as *const __m256i)));
                a2 = _mm256_add_epi16(a2, _mm256_maddubs_epi16(q3, _mm256_loadu_si256(xp2.add(col_base + 96) as *const __m256i)));
                a3 = _mm256_add_epi16(a3, _mm256_maddubs_epi16(q3, _mm256_loadu_si256(xp3.add(col_base + 96) as *const __m256i)));
                a4 = _mm256_add_epi16(a4, _mm256_maddubs_epi16(q3, _mm256_loadu_si256(xp4.add(col_base + 96) as *const __m256i)));
                a5 = _mm256_add_epi16(a5, _mm256_maddubs_epi16(q3, _mm256_loadu_si256(xp5.add(col_base + 96) as *const __m256i)));
                a6 = _mm256_add_epi16(a6, _mm256_maddubs_epi16(q3, _mm256_loadu_si256(xp6.add(col_base + 96) as *const __m256i)));
                a7 = _mm256_add_epi16(a7, _mm256_maddubs_epi16(q3, _mm256_loadu_si256(xp7.add(col_base + 96) as *const __m256i)));

                b += 1;
            }
            acc32[0] = _mm256_add_epi32(acc32[0], _mm256_madd_epi16(a0, ones_i16));
            acc32[1] = _mm256_add_epi32(acc32[1], _mm256_madd_epi16(a1, ones_i16));
            acc32[2] = _mm256_add_epi32(acc32[2], _mm256_madd_epi16(a2, ones_i16));
            acc32[3] = _mm256_add_epi32(acc32[3], _mm256_madd_epi16(a3, ones_i16));
            acc32[4] = _mm256_add_epi32(acc32[4], _mm256_madd_epi16(a4, ones_i16));
            acc32[5] = _mm256_add_epi32(acc32[5], _mm256_madd_epi16(a5, ones_i16));
            acc32[6] = _mm256_add_epi32(acc32[6], _mm256_madd_epi16(a6, ones_i16));
            acc32[7] = _mm256_add_epi32(acc32[7], _mm256_madd_epi16(a7, ones_i16));
        }

        let dtr_vals = if let Some((q2_base, s2_base, n_sal, xs_sal)) = dtr_pack {
            Some(dtr_row_batch8_avx2(
                q2_base.ptr().add(r * n_sal),
                *s2_base.ptr().add(r),
                n_sal,
                xs_sal,
            ))
        } else {
            None
        };

        let rr = row_ratios.map(|p| *p.ptr().add(r));
        let byte_idx = r >> 3;
        let bit_shift = r & 7;
        for l in 0..8 {
            let mut val = ((hsum_epi32_avx2(acc32[l]) - y_sums[l]) as f32) * scales[l];
            let sign_neg = if let Some(ot) = out_triples {
                let (a0, a1, a2) = ot[l];
                (((*a0.ptr().add(byte_idx) ^ *a1.ptr().add(byte_idx) ^ *a2.ptr().add(byte_idx))
                    >> bit_shift)
                    & 1)
                    != 0
            } else {
                false
            };
            if sign_neg {
                val = -val;
            }
            if let Some(ratio) = rr {
                val *= ratio;
            }
            let gain = lp_gains.map(|gp| *gp[l].ptr().add(r));
            if let Some(g) = gain {
                val *= g;
            }
            if let Some(dv) = dtr_vals {
                let mut delta = dv[l];
                if sign_neg {
                    delta = -delta;
                }
                if let Some(g) = gain {
                    delta *= g;
                }
                val += delta;
            }
            *out_ptrs[l].ptr().add(r) = val;
        }
    }
}

// ============================================================================
// 5. NEW PackedBitcos (1.485-bit Bitmap + Compacted Sign Stream + BMI2 pdep)
// ============================================================================

/// Exact `CONTRACT_APEX_V2.md` Section 2.1 `BITCOS` (`arXiv:2609.16338`) ternary matrix.
///
/// Binary wire layout:
/// - `row_offsets: [u64; rows + 1]` (byte offsets into `row_stream`, LE)
/// - `row_scales: [f32; rows]` (per-row absmean scale, LE)
/// - `row_stream`: sequential 128-weight blocks (`cols % 128 == 0`), each containing:
///   - `presence_bitmap`: 16 bytes (`[u64; 2]` LE, bit `i` = `1` iff `q[i] != 0`)
///   - `sign_bytes`: `ceil(popcount(presence_bitmap) / 8)` bytes, LSB-first (`1 => +1`, `0 => -1`)
#[derive(Clone, Debug, PartialEq)]
pub struct PackedBitcos {
    rows: usize,
    cols: usize,
    row_offsets: Vec<u64>,
    row_scales: Vec<f32>,
    /// Wire byte stream PLUS 16 trailing zero guard bytes in RAM for branchless 16B loads.
    row_stream: Vec<u8>,
    /// Exact logical wire byte length (`row_stream.len() == stream_len + 16`).
    stream_len: usize,
    nnz: usize,
}

impl PackedBitcos {
    /// Pack pre-quantized ternary weights `q in {-1, 0, +1}` with per-row scales into `BITCOS`.
    pub fn pack_from_trits(
        trits: &[i8],
        rows: usize,
        cols: usize,
        row_scales: &[f32],
    ) -> Self {
        assert!(
            cols > 0 && cols % BITCOS_BLOCK_WEIGHTS == 0,
            "PackedBitcos::pack_from_trits: cols ({}) must be a positive multiple of 128",
            cols
        );
        assert_eq!(trits.len(), rows * cols);
        assert_eq!(row_scales.len(), rows);

        let blocks_per_row = cols / BITCOS_BLOCK_WEIGHTS;
        let mut row_offsets = Vec::with_capacity(rows + 1);
        let mut row_stream = Vec::with_capacity(rows * blocks_per_row * 24);
        let mut total_nnz = 0usize;

        for r in 0..rows {
            row_offsets.push(row_stream.len() as u64);
            let row = &trits[r * cols..(r + 1) * cols];
            for b in 0..blocks_per_row {
                let blk = &row[b * BITCOS_BLOCK_WEIGHTS..(b + 1) * BITCOS_BLOCK_WEIGHTS];
                let mut mask_lo = 0u64;
                let mut mask_hi = 0u64;
                let mut sign_buf = [0u8; 16];
                let mut bit_pos = 0usize;

                for i in 0..64 {
                    let q = blk[i];
                    if q != 0 {
                        mask_lo |= 1u64 << i;
                        if q > 0 {
                            sign_buf[bit_pos >> 3] |= 1u8 << (bit_pos & 7);
                        }
                        bit_pos += 1;
                    }
                }
                for i in 0..64 {
                    let q = blk[64 + i];
                    if q != 0 {
                        mask_hi |= 1u64 << i;
                        if q > 0 {
                            sign_buf[bit_pos >> 3] |= 1u8 << (bit_pos & 7);
                        }
                        bit_pos += 1;
                    }
                }

                total_nnz += bit_pos;
                let sign_nbytes = (bit_pos + 7) >> 3;
                row_stream.extend_from_slice(&mask_lo.to_le_bytes());
                row_stream.extend_from_slice(&mask_hi.to_le_bytes());
                row_stream.extend_from_slice(&sign_buf[..sign_nbytes]);
            }
        }
        let stream_len = row_stream.len();
        row_offsets.push(stream_len as u64);
        row_stream.resize(stream_len + 16, 0u8);

        Self {
            rows,
            cols,
            row_offsets,
            row_scales: row_scales.to_vec(),
            row_stream,
            stream_len,
            nnz: total_nnz,
        }
    }

    /// Quantize a row-major FP32 matrix with per-row absmean scaling and pack into `BITCOS`.
    pub fn pack_from_f32(weights: &[f32], rows: usize, cols: usize) -> Self {
        assert!(
            cols > 0 && cols % BITCOS_BLOCK_WEIGHTS == 0,
            "PackedBitcos::pack_from_f32: cols ({}) must be a positive multiple of 128",
            cols
        );
        assert_eq!(weights.len(), rows * cols);

        let mut row_scales = vec![0.0f32; rows];
        let mut trits = vec![0i8; rows * cols];

        for r in 0..rows {
            let src = &weights[r * cols..(r + 1) * cols];
            let sum_abs: f64 = src.iter().map(|&v| (v as f64).abs()).sum();
            let scale = ((sum_abs / (cols as f64)) as f32).max(1e-8);
            row_scales[r] = scale;
            let inv = 1.0f32 / scale;
            let dst = &mut trits[r * cols..(r + 1) * cols];
            for c in 0..cols {
                dst[c] = round_ties_even_i32(src[c] * inv).clamp(-1, 1) as i8;
            }
        }

        Self::pack_from_trits(&trits, rows, cols, &row_scales)
    }

    /// Parse and validate a `PackedBitcos` from exact `.pfrt` v2 `BITCOS` wire bytes.
    pub fn from_raw_bytes(bytes: &[u8], rows: usize, cols: usize) -> Result<Self, String> {
        if cols == 0 || cols % BITCOS_BLOCK_WEIGHTS != 0 {
            return Err(format!(
                "PackedBitcos::from_raw_bytes: cols ({}) must be a positive multiple of 128",
                cols
            ));
        }
        let offsets_bytes = (rows + 1)
            .checked_mul(8)
            .ok_or_else(|| "BITCOS row_offsets size overflow".to_string())?;
        let scales_bytes = rows
            .checked_mul(4)
            .ok_or_else(|| "BITCOS row_scales size overflow".to_string())?;
        let header_bytes = offsets_bytes
            .checked_add(scales_bytes)
            .ok_or_else(|| "BITCOS header size overflow".to_string())?;
        if bytes.len() < header_bytes {
            return Err(format!(
                "BITCOS payload truncated: {} bytes < header {} bytes",
                bytes.len(),
                header_bytes
            ));
        }

        let mut row_offsets = Vec::with_capacity(rows + 1);
        for i in 0..=rows {
            let off = i * 8;
            row_offsets.push(u64::from_le_bytes([
                bytes[off],
                bytes[off + 1],
                bytes[off + 2],
                bytes[off + 3],
                bytes[off + 4],
                bytes[off + 5],
                bytes[off + 6],
                bytes[off + 7],
            ]));
        }

        let mut row_scales = Vec::with_capacity(rows);
        for r in 0..rows {
            let off = offsets_bytes + r * 4;
            let s = f32::from_le_bytes([
                bytes[off],
                bytes[off + 1],
                bytes[off + 2],
                bytes[off + 3],
            ]);
            if !s.is_finite() {
                return Err(format!("BITCOS row {} has non-finite scale", r));
            }
            row_scales.push(s);
        }

        let row_stream = bytes[header_bytes..].to_vec();
        if row_offsets[0] != 0 || (row_offsets[rows] as usize) != row_stream.len() {
            return Err(format!(
                "BITCOS row_offsets bounds invalid: start={}, end={}, stream_len={}",
                row_offsets[0],
                row_offsets[rows],
                row_stream.len()
            ));
        }

        let blocks_per_row = cols / BITCOS_BLOCK_WEIGHTS;
        let mut total_nnz = 0usize;
        for r in 0..rows {
            let start = row_offsets[r] as usize;
            let end = row_offsets[r + 1] as usize;
            if start > end || end > row_stream.len() {
                return Err(format!(
                    "BITCOS row {} range [{}..{}] out of bounds",
                    r, start, end
                ));
            }
            let mut cursor = start;
            for b in 0..blocks_per_row {
                if cursor + BITCOS_BITMAP_BYTES > end {
                    return Err(format!(
                        "BITCOS row {} block {} truncated bitmap",
                        r, b
                    ));
                }
                let m_lo = read_u64_le(&row_stream, cursor);
                let m_hi = read_u64_le(&row_stream, cursor + 8);
                let nnz = (m_lo.count_ones() + m_hi.count_ones()) as usize;
                let sign_nbytes = (nnz + 7) >> 3;
                cursor += BITCOS_BITMAP_BYTES + sign_nbytes;
                if cursor > end {
                    return Err(format!(
                        "BITCOS row {} block {} truncated sign stream",
                        r, b
                    ));
                }
                total_nnz += nnz;
            }
            if cursor != end {
                return Err(format!(
                    "BITCOS row {} trailing bytes: consumed {}, row end {}",
                    r, cursor, end
                ));
            }
        }

        let stream_len = row_stream.len();
        let mut padded_stream = row_stream;
        padded_stream.resize(stream_len + 16, 0u8);

        Ok(Self {
            rows,
            cols,
            row_offsets,
            row_scales,
            row_stream: padded_stream,
            stream_len,
            nnz: total_nnz,
        })
    }

    /// Serialize to exact `.pfrt` v2 `BITCOS` binary payload bytes (excludes RAM guard bytes).
    pub fn to_raw_bytes(&self) -> Vec<u8> {
        let total = (self.rows + 1) * 8 + self.rows * 4 + self.stream_len;
        let mut out = Vec::with_capacity(total);
        for &off in &self.row_offsets {
            out.extend_from_slice(&off.to_le_bytes());
        }
        for &sc in &self.row_scales {
            out.extend_from_slice(&sc.to_le_bytes());
        }
        out.extend_from_slice(&self.row_stream[..self.stream_len]);
        out
    }

    #[inline]
    pub fn rows(&self) -> usize {
        self.rows
    }

    #[inline]
    pub fn cols(&self) -> usize {
        self.cols
    }

    #[inline]
    pub fn row_offsets(&self) -> &[u64] {
        &self.row_offsets
    }

    #[inline]
    pub fn row_scales(&self) -> &[f32] {
        &self.row_scales
    }

    /// Exact logical wire byte stream (without the +16 RAM guard bytes).
    #[inline]
    pub fn row_stream(&self) -> &[u8] {
        &self.row_stream[..self.stream_len]
    }

    #[inline]
    fn row_stream_padded_ptr(&self) -> *const u8 {
        debug_assert!(self.row_stream.len() >= self.stream_len + 16);
        self.row_stream.as_ptr()
    }

    #[inline]
    pub fn nnz(&self) -> usize {
        self.nnz
    }

    /// Total wire byte size including `row_offsets`, `row_scales`, and `row_stream`.
    #[inline]
    pub fn nbytes(&self) -> usize {
        (self.rows + 1) * 8 + self.rows * 4 + self.stream_len
    }

    /// Effective bits per weight of the packed `BITCOS` stream (`~1.0 + (1 - sparsity)`).
    #[inline]
    pub fn bits_per_weight(&self) -> f64 {
        let total_w = self.rows * self.cols;
        if total_w == 0 {
            return 0.0;
        }
        (self.stream_len * 8) as f64 / (total_w as f64)
    }

    /// Total bits per weight including `row_offsets` and `row_scales` metadata.
    #[inline]
    pub fn total_bits_per_weight(&self) -> f64 {
        let total_w = self.rows * self.cols;
        if total_w == 0 {
            return 0.0;
        }
        (self.nbytes() * 8) as f64 / (total_w as f64)
    }

    /// Unpack a single row into ternary trits `{-1, 0, +1}`.
    pub fn unpack_row_i8(&self, row: usize, out: &mut [i8]) {
        assert!(row < self.rows);
        assert_eq!(out.len(), self.cols);
        let blocks_per_row = self.cols / BITCOS_BLOCK_WEIGHTS;
        let mut cursor = self.row_offsets[row] as usize;
        let end = self.row_offsets[row + 1] as usize;
        let row_bytes = &self.row_stream[..end];
        for b in 0..blocks_per_row {
            let mut blk_out = [0i8; BITCOS_BLOCK_WEIGHTS];
            let consumed = bitcos_unpack_block128(&row_bytes[cursor..], &mut blk_out);
            out[b * BITCOS_BLOCK_WEIGHTS..(b + 1) * BITCOS_BLOCK_WEIGHTS]
                .copy_from_slice(&blk_out);
            cursor += consumed;
        }
    }

    /// Dequantize the full matrix to row-major FP32 (`row_scales[r] * q`).
    pub fn to_f32_matrix(&self) -> Vec<f32> {
        let mut out = vec![0.0f32; self.rows * self.cols];
        let mut row_i8 = vec![0i8; self.cols];
        for r in 0..self.rows {
            self.unpack_row_i8(r, &mut row_i8);
            let scale = self.row_scales[r];
            let dst = &mut out[r * self.cols..(r + 1) * self.cols];
            for c in 0..self.cols {
                dst[c] = (row_i8[c] as f32) * scale;
            }
        }
        out
    }

    /// Convert this `PackedBitcos` into a `PackedI2S` (uses mean of `row_scales` as tensor scale).
    pub fn to_i2s(&self) -> PackedI2S {
        let mut trits = vec![0i8; self.rows * self.cols];
        for r in 0..self.rows {
            self.unpack_row_i8(r, &mut trits[r * self.cols..(r + 1) * self.cols]);
        }
        let mean_scale = if self.rows == 0 {
            0.0
        } else {
            let s: f64 = self.row_scales.iter().map(|&v| v as f64).sum();
            (s / (self.rows as f64)) as f32
        };
        PackedI2S::pack_ternary(&trits, self.rows, self.cols, mean_scale)
    }
}

#[inline]
fn read_u64_le(buf: &[u8], off: usize) -> u64 {
    u64::from_le_bytes([
        buf[off],
        buf[off + 1],
        buf[off + 2],
        buf[off + 3],
        buf[off + 4],
        buf[off + 5],
        buf[off + 6],
        buf[off + 7],
    ])
}

#[inline]
fn read_sign_words_le(sign_slice: &[u8]) -> (u64, u64) {
    let mut tmp = [0u8; 16];
    let n = sign_slice.len().min(16);
    tmp[..n].copy_from_slice(&sign_slice[..n]);
    let s0 = u64::from_le_bytes([
        tmp[0], tmp[1], tmp[2], tmp[3], tmp[4], tmp[5], tmp[6], tmp[7],
    ]);
    let s1 = u64::from_le_bytes([
        tmp[8], tmp[9], tmp[10], tmp[11], tmp[12], tmp[13], tmp[14], tmp[15],
    ]);
    (s0, s1)
}

#[inline]
fn extract_hi_signs(s0: u64, s1: u64, nnz_lo: u32) -> u64 {
    if nnz_lo == 0 {
        s0
    } else if nnz_lo >= 64 {
        s1
    } else {
        (s0 >> nnz_lo) | (s1 << (64 - nnz_lo))
    }
}

/// Expand a 32-bit bitmask into 32 `i8` lanes (`0xFF = -1` if bit set, `0x00 = 0` otherwise).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn bitmask32_to_i8_mask_avx2(mask: u32, shuf: __m256i, bit_mask: __m256i) -> __m256i {
    let v = _mm256_set1_epi32(mask as i32);
    let bytes = _mm256_shuffle_epi8(v, shuf);
    let masked = _mm256_and_si256(bytes, bit_mask);
    _mm256_cmpeq_epi8(masked, bit_mask)
}

/// Unpack one 128-weight `BITCOS` block into 4 AVX2 `u2 = q + 1 in {0, 1, 2}` vectors
/// using BMI2 `_pdep_u64` + AVX2 mask expansion. Returns `(u0, u1, u2, u3, bytes_consumed)`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "bmi2", enable = "popcnt")]
#[inline]
unsafe fn bitcos_unpack_block128_u2_bmi2_avx2(
    blk_ptr: *const u8,
    shuf: __m256i,
    bit_mask: __m256i,
    ones_i8: __m256i,
) -> (__m256i, __m256i, __m256i, __m256i, usize) {
    let mask_lo = std::ptr::read_unaligned(blk_ptr as *const u64).to_le();
    let mask_hi = std::ptr::read_unaligned(blk_ptr.add(8) as *const u64).to_le();
    let nnz_lo = mask_lo.count_ones();
    let nnz_hi = mask_hi.count_ones();
    let sign_nbytes = ((nnz_lo + nnz_hi + 7) >> 3) as usize;

    // Branchless 16-byte unaligned load (memory-safe via PackedBitcos +16 RAM guard bytes).
    let s0 = std::ptr::read_unaligned(blk_ptr.add(16) as *const u64).to_le();
    let s1 = std::ptr::read_unaligned(blk_ptr.add(24) as *const u64).to_le();

    // BMI2 parallel bit deposit scatters compacted sign bits directly to non-zero weight slots.
    let pos_lo = _pdep_u64(s0, mask_lo);
    let signs_hi = extract_hi_signs(s0, s1, nnz_lo);
    let pos_hi = _pdep_u64(signs_hi, mask_hi);

    // u2 = (1 + mask_ff) - pos_ff - pos_ff -> {0 (-1), 1 (0), 2 (+1)} with zero extra XORs!
    let m0 = bitmask32_to_i8_mask_avx2(mask_lo as u32, shuf, bit_mask);
    let p0 = bitmask32_to_i8_mask_avx2(pos_lo as u32, shuf, bit_mask);
    let u0 = _mm256_sub_epi8(_mm256_sub_epi8(_mm256_add_epi8(ones_i8, m0), p0), p0);

    let m1 = bitmask32_to_i8_mask_avx2((mask_lo >> 32) as u32, shuf, bit_mask);
    let p1 = bitmask32_to_i8_mask_avx2((pos_lo >> 32) as u32, shuf, bit_mask);
    let u1 = _mm256_sub_epi8(_mm256_sub_epi8(_mm256_add_epi8(ones_i8, m1), p1), p1);

    let m2 = bitmask32_to_i8_mask_avx2(mask_hi as u32, shuf, bit_mask);
    let p2 = bitmask32_to_i8_mask_avx2(pos_hi as u32, shuf, bit_mask);
    let u2 = _mm256_sub_epi8(_mm256_sub_epi8(_mm256_add_epi8(ones_i8, m2), p2), p2);

    let m3 = bitmask32_to_i8_mask_avx2((mask_hi >> 32) as u32, shuf, bit_mask);
    let p3 = bitmask32_to_i8_mask_avx2((pos_hi >> 32) as u32, shuf, bit_mask);
    let u3 = _mm256_sub_epi8(_mm256_sub_epi8(_mm256_add_epi8(ones_i8, m3), p3), p3);

    (u0, u1, u2, u3, BITCOS_BITMAP_BYTES + sign_nbytes)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "bmi2")]
unsafe fn bitcos_unpack_block128_bmi2_avx2(block_bytes: &[u8], out: &mut [i8; 128]) -> usize {
    let shuf = _mm256_setr_epi8(
        0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1,
        2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3,
    );
    let bit_mask = _mm256_setr_epi8(
        1, 2, 4, 8, 16, 32, 64, -128, 1, 2, 4, 8, 16, 32, 64, -128,
        1, 2, 4, 8, 16, 32, 64, -128, 1, 2, 4, 8, 16, 32, 64, -128,
    );
    let ptr = block_bytes.as_ptr();
    let mask_lo = std::ptr::read_unaligned(ptr as *const u64).to_le();
    let mask_hi = std::ptr::read_unaligned(ptr.add(8) as *const u64).to_le();
    let nnz_lo = mask_lo.count_ones();
    let nnz_hi = mask_hi.count_ones();
    let sign_nbytes = ((nnz_lo + nnz_hi + 7) >> 3) as usize;
    assert!(block_bytes.len() >= BITCOS_BITMAP_BYTES + sign_nbytes);

    let (s0, s1) = read_sign_words_le(&block_bytes[BITCOS_BITMAP_BYTES..BITCOS_BITMAP_BYTES + sign_nbytes]);
    let pos_lo = _pdep_u64(s0, mask_lo);
    let neg_lo = mask_lo ^ pos_lo;
    let signs_hi = extract_hi_signs(s0, s1, nnz_lo);
    let pos_hi = _pdep_u64(signs_hi, mask_hi);
    let neg_hi = mask_hi ^ pos_hi;

    let o_ptr = out.as_mut_ptr();
    let q0 = _mm256_sub_epi8(
        bitmask32_to_i8_mask_avx2(neg_lo as u32, shuf, bit_mask),
        bitmask32_to_i8_mask_avx2(pos_lo as u32, shuf, bit_mask),
    );
    let q1 = _mm256_sub_epi8(
        bitmask32_to_i8_mask_avx2((neg_lo >> 32) as u32, shuf, bit_mask),
        bitmask32_to_i8_mask_avx2((pos_lo >> 32) as u32, shuf, bit_mask),
    );
    let q2 = _mm256_sub_epi8(
        bitmask32_to_i8_mask_avx2(neg_hi as u32, shuf, bit_mask),
        bitmask32_to_i8_mask_avx2(pos_hi as u32, shuf, bit_mask),
    );
    let q3 = _mm256_sub_epi8(
        bitmask32_to_i8_mask_avx2((neg_hi >> 32) as u32, shuf, bit_mask),
        bitmask32_to_i8_mask_avx2((pos_hi >> 32) as u32, shuf, bit_mask),
    );
    _mm256_storeu_si256(o_ptr as *mut __m256i, q0);
    _mm256_storeu_si256(o_ptr.add(32) as *mut __m256i, q1);
    _mm256_storeu_si256(o_ptr.add(64) as *mut __m256i, q2);
    _mm256_storeu_si256(o_ptr.add(96) as *mut __m256i, q3);

    BITCOS_BITMAP_BYTES + sign_nbytes
}

/// Scalar reference unpack of a single 128-weight `BITCOS` block. Returns bytes consumed.
pub fn bitcos_unpack_block128_scalar(block_bytes: &[u8], out: &mut [i8; 128]) -> usize {
    assert!(block_bytes.len() >= BITCOS_BITMAP_BYTES);
    let mask_lo = read_u64_le(block_bytes, 0);
    let mask_hi = read_u64_le(block_bytes, 8);
    let nnz = (mask_lo.count_ones() + mask_hi.count_ones()) as usize;
    let sign_nbytes = (nnz + 7) >> 3;
    assert!(block_bytes.len() >= BITCOS_BITMAP_BYTES + sign_nbytes);
    let signs = &block_bytes[BITCOS_BITMAP_BYTES..BITCOS_BITMAP_BYTES + sign_nbytes];

    let mut bit_pos = 0usize;
    for i in 0..64 {
        if ((mask_lo >> i) & 1) == 0 {
            out[i] = 0;
        } else {
            let s = (signs[bit_pos >> 3] >> (bit_pos & 7)) & 1;
            out[i] = if s == 1 { 1 } else { -1 };
            bit_pos += 1;
        }
    }
    for i in 0..64 {
        if ((mask_hi >> i) & 1) == 0 {
            out[64 + i] = 0;
        } else {
            let s = (signs[bit_pos >> 3] >> (bit_pos & 7)) & 1;
            out[64 + i] = if s == 1 { 1 } else { -1 };
            bit_pos += 1;
        }
    }
    BITCOS_BITMAP_BYTES + sign_nbytes
}

/// Unpack a single 128-weight `BITCOS` block into `out: &mut [i8; 128]` using BMI2 `_pdep_u64` + AVX2
/// when available (with bit-exact scalar fallback). Returns the exact number of bytes consumed.
pub fn bitcos_unpack_block128(block_bytes: &[u8], out: &mut [i8; 128]) -> usize {
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("bmi2") {
            return unsafe { bitcos_unpack_block128_bmi2_avx2(block_bytes, out) };
        }
    }
    bitcos_unpack_block128_scalar(block_bytes, out)
}

/// Low-level pre-quantized `BITCOS` matvec (`out[r] = row_scales[r] * x_scale * dot(w[r], x_q)`).
pub fn bitcos_matvec_prequant(
    w: &PackedBitcos,
    x_q: &[i8],
    x_scale: f32,
    y_sum: i32,
    out: &mut [f32],
) {
    assert_eq!(x_q.len(), w.cols());
    assert_eq!(out.len(), w.rows());

    if x_scale == 0.0 {
        for v in out.iter_mut() {
            *v = 0.0;
        }
        return;
    }

    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2")
            && is_x86_feature_detected!("bmi2")
            && is_x86_feature_detected!("popcnt")
        {
            unsafe {
                bitcos_matvec_bmi2_avx2(w, x_q, x_scale, y_sum, out);
            }
            return;
        }
    }

    bitcos_matvec_scalar(w, x_q, x_scale, out);
}

fn bitcos_matvec_scalar(w: &PackedBitcos, x_q: &[i8], x_scale: f32, out: &mut [f32]) {
    let rows = w.rows();
    let blocks_per_row = w.cols() / BITCOS_BLOCK_WEIGHTS;
    let stream = w.row_stream();
    let offsets = w.row_offsets();
    let scales = w.row_scales();
    let mut blk_trits = [0i8; BITCOS_BLOCK_WEIGHTS];

    for r in 0..rows {
        let mut cursor = offsets[r] as usize;
        let end = offsets[r + 1] as usize;
        let mut acc: i32 = 0;
        for b in 0..blocks_per_row {
            let consumed = bitcos_unpack_block128_scalar(&stream[cursor..end], &mut blk_trits);
            cursor += consumed;
            let x_off = b * BITCOS_BLOCK_WEIGHTS;
            for i in 0..BITCOS_BLOCK_WEIGHTS {
                acc += (blk_trits[i] as i32) * (x_q[x_off + i] as i32);
            }
        }
        out[r] = (acc as f32) * (scales[r] * x_scale);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "bmi2", enable = "popcnt")]
unsafe fn bitcos_matvec_chunk_bmi2_avx2(
    stream_base: *const u8,
    offsets: *const u64,
    scales: *const f32,
    n_blocks: usize,
    row_start: usize,
    row_end: usize,
    x_base: *const i8,
    x_scale: f32,
    y_sum: i32,
    out_ptr: *mut f32,
) {
    let shuf = _mm256_setr_epi8(
        0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1,
        2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3,
    );
    let bit_mask = _mm256_setr_epi8(
        1, 2, 4, 8, 16, 32, 64, -128, 1, 2, 4, 8, 16, 32, 64, -128,
        1, 2, 4, 8, 16, 32, 64, -128, 1, 2, 4, 8, 16, 32, 64, -128,
    );
    let ones_i8 = _mm256_set1_epi8(1);
    let ones_i16 = _mm256_set1_epi16(1);

    for r in row_start..row_end {
        let mut blk_ptr = stream_base.add(*offsets.add(r) as usize);
        if r + 1 < row_end {
            _mm_prefetch(
                stream_base.add(*offsets.add(r + 1) as usize) as *const i8,
                _MM_HINT_T0,
            );
        }

        let mut acc32 = _mm256_setzero_si256();
        let mut b = 0usize;
        while b < n_blocks {
            let chunk_end = (b + I2S_SAFE_I16_BLOCKS).min(n_blocks);
            let mut acc16 = _mm256_setzero_si256();
            while b < chunk_end {
                let (u0, u1, u2, u3, consumed) =
                    bitcos_unpack_block128_u2_bmi2_avx2(blk_ptr, shuf, bit_mask, ones_i8);
                blk_ptr = blk_ptr.add(consumed);
                let x_off = b * BITCOS_BLOCK_WEIGHTS;
                acc16 = accum_lane_4q(u0, u1, u2, u3, x_base.add(x_off), acc16);
                b += 1;
            }
            acc32 = _mm256_add_epi32(acc32, _mm256_madd_epi16(acc16, ones_i16));
        }
        *out_ptr.add(r) = ((hsum_epi32_avx2(acc32) - y_sum) as f32) * (*scales.add(r) * x_scale);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "bmi2", enable = "popcnt")]
unsafe fn bitcos_matvec_bmi2_avx2(
    w: &PackedBitcos,
    x_q: &[i8],
    x_scale: f32,
    y_sum: i32,
    out: &mut [f32],
) {
    let rows = w.rows();
    let n_blocks = w.cols() / BITCOS_BLOCK_WEIGHTS;
    let stream_base = SyncConstPtr(w.row_stream_padded_ptr());
    let offsets = SyncConstPtr(w.row_offsets().as_ptr());
    let scales = SyncConstPtr(w.row_scales().as_ptr());
    let x_base = SyncConstPtr(x_q.as_ptr());
    let out_ptr = SyncMutPtr(out.as_mut_ptr());

    if rows >= RAYON_ROW_SPLIT_THRESHOLD {
        let mid = rows / 2;
        rayon::join(
            || {
                bitcos_matvec_chunk_bmi2_avx2(
                    stream_base.ptr(),
                    offsets.ptr(),
                    scales.ptr(),
                    n_blocks,
                    0,
                    mid,
                    x_base.ptr(),
                    x_scale,
                    y_sum,
                    out_ptr.ptr(),
                );
            },
            || {
                bitcos_matvec_chunk_bmi2_avx2(
                    stream_base.ptr(),
                    offsets.ptr(),
                    scales.ptr(),
                    n_blocks,
                    mid,
                    rows,
                    x_base.ptr(),
                    x_scale,
                    y_sum,
                    out_ptr.ptr(),
                );
            },
        );
    } else {
        bitcos_matvec_chunk_bmi2_avx2(
            stream_base.ptr(),
            offsets.ptr(),
            scales.ptr(),
            n_blocks,
            0,
            rows,
            x_base.ptr(),
            x_scale,
            y_sum,
            out_ptr.ptr(),
        );
    }
}

/// High-level `BITCOS` matvec with fused `quantize_act_i8_avx2`, stack scratch up to `cols <= 12288`,
/// optional `SC-CBB` input/output sign folding, and optional `LP-DST` per-pass diagonal output gain.
pub fn bitcos_matvec(
    w: &PackedBitcos,
    x: &[f32],
    in_triple: Option<&ScCbbTriple<'_>>,
    out_triple: Option<&ScCbbTriple<'_>>,
    lp_dst_gain: Option<&[f32]>,
    out: &mut [f32],
) {
    let cols = w.cols();
    with_act_scratch(cols, |q_buf| {
        let stats = quantize_act_i8_avx2(x, in_triple, q_buf);
        bitcos_matvec_prequant(w, q_buf, stats.scale, stats.y_sum, out);
    });
    if let Some(t_out) = out_triple {
        apply_sccbb_sign_out_avx2(out, t_out);
    }
    if let Some(gain) = lp_dst_gain {
        apply_lp_dst_gain_avx2(out, gain);
    }
}

/// Fused 8-lane loop-folded `BITCOS` matvec with guard-padded branchless BMI2 `_pdep_u64` +
/// 1-quarter register-direct AVX2 decode-once-reuse-8×, stack scratch up to `cols <= 12288`,
/// 2-thread `rayon::join` row split (`rows >= 512`), and single-pass fused `DTR-1%` + `SC-CBB` +
/// `LP-DST` epilogue preserving literal `0.00e0` parity with 8x sequential `matvec_with_dtr`.
#[allow(clippy::too_many_arguments)]
pub fn bitcos_loopfold_b8_matvec_fused(
    w: &PackedBitcos,
    xs: [&[f32]; 8],
    in_bank: Option<&ScCbbBank>,
    in_phases: [usize; 8],
    out_bank: Option<&ScCbbBank>,
    out_phases: [usize; 8],
    lp_dst_gains: Option<[&[f32]; 8]>,
    dtr: Option<&DtrResidualPatch>,
    mut outs: [&mut [f32]; 8],
) {
    let cols = w.cols();
    let rows = w.rows();
    for l in 0..8 {
        assert_eq!(xs[l].len(), cols);
        assert_eq!(outs[l].len(), rows);
    }
    if let Some(gs) = lp_dst_gains {
        for l in 0..8 {
            assert_eq!(gs[l].len(), rows);
        }
    }
    if let Some(p) = dtr {
        assert_eq!(p.rows, rows);
        assert_eq!(p.in_cols, cols);
    }

    let mut stats = [QuantizedActStats {
        scale: 0.0,
        y_sum: 0,
    }; 8];
    let dtr_x_sal = dtr.map(|p| gather_dtr_x_sal_batch8(p, xs, in_bank, in_phases));

    with_act_scratch(cols * 8, |q_all| {
        for l in 0..8 {
            let t_in = in_bank.map(|b| b.triple_for_phase(in_phases[l]));
            stats[l] =
                quantize_act_i8_avx2(xs[l], t_in.as_ref(), &mut q_all[l * cols..(l + 1) * cols]);
        }
        let q_refs: [&[i8]; 8] = [
            &q_all[0..cols],
            &q_all[cols..2 * cols],
            &q_all[2 * cols..3 * cols],
            &q_all[3 * cols..4 * cols],
            &q_all[4 * cols..5 * cols],
            &q_all[5 * cols..6 * cols],
            &q_all[6 * cols..7 * cols],
            &q_all[7 * cols..8 * cols],
        ];
        bitcos_b8_fused_dispatch(
            w,
            q_refs,
            stats,
            out_bank,
            out_phases,
            lp_dst_gains,
            dtr,
            dtr_x_sal.as_ref(),
            &mut outs,
        );
    });
}

/// 8-lane loop-folded `BITCOS` matvec with BMI2 `_pdep_u64` + AVX2 decode-once-reuse-8×,
/// live per-lane `SC-CBB` phase folding, and fused `LP-DST` per-pass diagonal output gain!
pub fn bitcos_loopfold_b8_matvec(
    w: &PackedBitcos,
    xs: [&[f32]; 8],
    in_bank: Option<&ScCbbBank>,
    in_phases: [usize; 8],
    out_bank: Option<&ScCbbBank>,
    out_phases: [usize; 8],
    lp_dst_gains: Option<[&[f32]; 8]>,
    outs: [&mut [f32]; 8],
) {
    bitcos_loopfold_b8_matvec_fused(
        w,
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

/// Low-level 8-lane pre-quantized `BITCOS` matvec kernel (guard-padded branchless AVX2+BMI2).
pub fn bitcos_b8_matvec_prequant(
    w: &PackedBitcos,
    x_qs: [&[i8]; 8],
    stats: [QuantizedActStats; 8],
    outs: &mut [&mut [f32]; 8],
) {
    let cols = w.cols();
    let rows = w.rows();
    for l in 0..8 {
        assert_eq!(x_qs[l].len(), cols);
        assert_eq!(outs[l].len(), rows);
    }
    bitcos_b8_fused_dispatch(w, x_qs, stats, None, [0; 8], None, None, None, outs);
}

#[allow(clippy::too_many_arguments)]
fn bitcos_b8_fused_dispatch(
    w: &PackedBitcos,
    x_qs: [&[i8]; 8],
    stats: [QuantizedActStats; 8],
    out_bank: Option<&ScCbbBank>,
    out_phases: [usize; 8],
    lp_dst_gains: Option<[&[f32]; 8]>,
    dtr: Option<&DtrResidualPatch>,
    dtr_x_sal: Option<&[Vec<f32>; 8]>,
    outs: &mut [&mut [f32]; 8],
) {
    let rows = w.rows();
    let cols = w.cols();

    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2")
            && is_x86_feature_detected!("bmi2")
            && is_x86_feature_detected!("popcnt")
        {
            let stream_base = SyncConstPtr(w.row_stream_padded_ptr());
            let offsets = SyncConstPtr(w.row_offsets().as_ptr());
            let row_scales = SyncConstPtr(w.row_scales().as_ptr());
            let q_ptrs = [
                SyncConstPtr(x_qs[0].as_ptr()),
                SyncConstPtr(x_qs[1].as_ptr()),
                SyncConstPtr(x_qs[2].as_ptr()),
                SyncConstPtr(x_qs[3].as_ptr()),
                SyncConstPtr(x_qs[4].as_ptr()),
                SyncConstPtr(x_qs[5].as_ptr()),
                SyncConstPtr(x_qs[6].as_ptr()),
                SyncConstPtr(x_qs[7].as_ptr()),
            ];
            let out_ptrs = [
                SyncMutPtr(outs[0].as_mut_ptr()),
                SyncMutPtr(outs[1].as_mut_ptr()),
                SyncMutPtr(outs[2].as_mut_ptr()),
                SyncMutPtr(outs[3].as_mut_ptr()),
                SyncMutPtr(outs[4].as_mut_ptr()),
                SyncMutPtr(outs[5].as_mut_ptr()),
                SyncMutPtr(outs[6].as_mut_ptr()),
                SyncMutPtr(outs[7].as_mut_ptr()),
            ];
            let act_scales = [
                stats[0].scale,
                stats[1].scale,
                stats[2].scale,
                stats[3].scale,
                stats[4].scale,
                stats[5].scale,
                stats[6].scale,
                stats[7].scale,
            ];
            let y_sums = [
                stats[0].y_sum,
                stats[1].y_sum,
                stats[2].y_sum,
                stats[3].y_sum,
                stats[4].y_sum,
                stats[5].y_sum,
                stats[6].y_sum,
                stats[7].y_sum,
            ];
            let out_triples = out_bank.map(|ob| {
                let mut arr = [(
                    SyncConstPtr(std::ptr::null::<u8>()),
                    SyncConstPtr(std::ptr::null::<u8>()),
                    SyncConstPtr(std::ptr::null::<u8>()),
                ); 8];
                for l in 0..8 {
                    let t = ob.triple_for_phase(out_phases[l]);
                    arr[l] = (
                        SyncConstPtr(t.a0.as_ptr()),
                        SyncConstPtr(t.a1.as_ptr()),
                        SyncConstPtr(t.a2.as_ptr()),
                    );
                }
                arr
            });
            let lp_ptrs = lp_dst_gains.map(|gs| {
                [
                    SyncConstPtr(gs[0].as_ptr()),
                    SyncConstPtr(gs[1].as_ptr()),
                    SyncConstPtr(gs[2].as_ptr()),
                    SyncConstPtr(gs[3].as_ptr()),
                    SyncConstPtr(gs[4].as_ptr()),
                    SyncConstPtr(gs[5].as_ptr()),
                    SyncConstPtr(gs[6].as_ptr()),
                    SyncConstPtr(gs[7].as_ptr()),
                ]
            });
            let dtr_pack = match (dtr, dtr_x_sal) {
                (Some(p), Some(xs_sal)) => Some((
                    SyncConstPtr(p.q2_trits.as_ptr()),
                    SyncConstPtr(p.s2_scales.as_ptr()),
                    p.salient_cols.len(),
                    [
                        SyncConstPtr(xs_sal[0].as_ptr()),
                        SyncConstPtr(xs_sal[1].as_ptr()),
                        SyncConstPtr(xs_sal[2].as_ptr()),
                        SyncConstPtr(xs_sal[3].as_ptr()),
                        SyncConstPtr(xs_sal[4].as_ptr()),
                        SyncConstPtr(xs_sal[5].as_ptr()),
                        SyncConstPtr(xs_sal[6].as_ptr()),
                        SyncConstPtr(xs_sal[7].as_ptr()),
                    ],
                )),
                _ => None,
            };

            if rows >= RAYON_ROW_SPLIT_THRESHOLD {
                let mid = rows / 2;
                rayon::join(
                    || unsafe {
                        bitcos_b8_fused_row_chunk_avx2(
                            stream_base,
                            offsets,
                            row_scales,
                            cols,
                            0,
                            mid,
                            q_ptrs,
                            act_scales,
                            y_sums,
                            out_triples,
                            lp_ptrs,
                            dtr_pack,
                            out_ptrs,
                        );
                    },
                    || unsafe {
                        bitcos_b8_fused_row_chunk_avx2(
                            stream_base,
                            offsets,
                            row_scales,
                            cols,
                            mid,
                            rows,
                            q_ptrs,
                            act_scales,
                            y_sums,
                            out_triples,
                            lp_ptrs,
                            dtr_pack,
                            out_ptrs,
                        );
                    },
                );
            } else {
                unsafe {
                    bitcos_b8_fused_row_chunk_avx2(
                        stream_base,
                        offsets,
                        row_scales,
                        cols,
                        0,
                        rows,
                        q_ptrs,
                        act_scales,
                        y_sums,
                        out_triples,
                        lp_ptrs,
                        dtr_pack,
                        out_ptrs,
                    );
                }
            }
            return;
        }
    }

    // Scalar fallback
    for l in 0..8 {
        bitcos_matvec_scalar(w, x_qs[l], stats[l].scale, outs[l]);
        let t_out = out_bank.map(|b| b.triple_for_phase(out_phases[l]));
        if let Some(ref t) = t_out {
            for r in 0..rows {
                outs[l][r] *= t.sign_at(r);
            }
        }
        if let Some(gs) = lp_dst_gains {
            for r in 0..rows {
                outs[l][r] *= gs[l][r];
            }
        }
        if let (Some(p), Some(xs_sal)) = (dtr, dtr_x_sal) {
            let n_sal = p.salient_cols.len();
            for r in 0..rows {
                let mut delta =
                    dtr_dot_addsub_scalar(&p.q2_trits[r * n_sal..(r + 1) * n_sal], &xs_sal[l])
                        * p.s2_scales[r];
                if let Some(ref t) = t_out {
                    delta *= t.sign_at(r);
                }
                if let Some(gs) = lp_dst_gains {
                    delta *= gs[l][r];
                }
                outs[l][r] += delta;
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "bmi2", enable = "popcnt")]
#[allow(clippy::too_many_arguments)]
unsafe fn bitcos_b8_fused_row_chunk_avx2(
    stream_base: SyncConstPtr<u8>,
    row_offsets: SyncConstPtr<u64>,
    row_scales: SyncConstPtr<f32>,
    cols: usize,
    row_start: usize,
    row_end: usize,
    q_ptrs: [SyncConstPtr<i8>; 8],
    act_scales: [f32; 8],
    y_sums: [i32; 8],
    out_triples: Option<[(SyncConstPtr<u8>, SyncConstPtr<u8>, SyncConstPtr<u8>); 8]>,
    lp_gains: Option<[SyncConstPtr<f32>; 8]>,
    dtr_pack: Option<(SyncConstPtr<i8>, SyncConstPtr<f32>, usize, [SyncConstPtr<f32>; 8])>,
    out_ptrs: [SyncMutPtr<f32>; 8],
) {
    let n_blocks = cols / BITCOS_BLOCK_WEIGHTS;
    let sb = stream_base.ptr();
    let ro = row_offsets.ptr();
    let rs = row_scales.ptr();
    let xp0 = q_ptrs[0].ptr();
    let xp1 = q_ptrs[1].ptr();
    let xp2 = q_ptrs[2].ptr();
    let xp3 = q_ptrs[3].ptr();
    let xp4 = q_ptrs[4].ptr();
    let xp5 = q_ptrs[5].ptr();
    let xp6 = q_ptrs[6].ptr();
    let xp7 = q_ptrs[7].ptr();

    let shuf = _mm256_setr_epi8(
        0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1,
        2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3,
    );
    let bit_mask = _mm256_set1_epi64x(0x8040_2010_0804_0201u64 as i64);
    let ones_i8 = _mm256_set1_epi8(1);
    let ones_i16 = _mm256_set1_epi16(1);

    for r in row_start..row_end {
        let mut blk_ptr = sb.add(*ro.add(r) as usize);
        if r + 1 < row_end {
            _mm_prefetch(sb.add(*ro.add(r + 1) as usize) as *const i8, _MM_HINT_T0);
        }
        let r_scale = *rs.add(r);
        let mut acc32 = [_mm256_setzero_si256(); 8];

        let mut b = 0usize;
        while b < n_blocks {
            let chunk_end = (b + I2S_SAFE_I16_BLOCKS).min(n_blocks);
            let mut a0 = _mm256_setzero_si256();
            let mut a1 = _mm256_setzero_si256();
            let mut a2 = _mm256_setzero_si256();
            let mut a3 = _mm256_setzero_si256();
            let mut a4 = _mm256_setzero_si256();
            let mut a5 = _mm256_setzero_si256();
            let mut a6 = _mm256_setzero_si256();
            let mut a7 = _mm256_setzero_si256();

            while b < chunk_end {
                let m0 = std::ptr::read_unaligned(blk_ptr as *const u64).to_le();
                let m1 = std::ptr::read_unaligned(blk_ptr.add(8) as *const u64).to_le();
                let c0 = m0.count_ones();
                let c1 = m1.count_ones();
                let sign_bytes = ((c0 + c1 + 7) >> 3) as usize;

                // Branchless 16-byte unaligned load (memory-safe via +16 RAM guard bytes).
                let s0 = std::ptr::read_unaligned(blk_ptr.add(16) as *const u64).to_le();
                let s1 = std::ptr::read_unaligned(blk_ptr.add(24) as *const u64).to_le();
                blk_ptr = blk_ptr.add(BITCOS_BITMAP_BYTES + sign_bytes);

                let pos0 = _pdep_u64(s0, m0);
                let s_hi = extract_hi_signs(s0, s1, c0);
                let pos1 = _pdep_u64(s_hi, m1);

                // Spill-free 1-quarter-at-a-time register-direct decode across all 8 lanes!
                let col_base = b * BITCOS_BLOCK_WEIGHTS;
                let quarters = [
                    (m0 as u32, pos0 as u32, 0usize),
                    ((m0 >> 32) as u32, (pos0 >> 32) as u32, 32usize),
                    (m1 as u32, pos1 as u32, 64usize),
                    ((m1 >> 32) as u32, (pos1 >> 32) as u32, 96usize),
                ];
                for &(mm, pp, off) in &quarters {
                    let mf = bitmask32_to_i8_mask_avx2(mm, shuf, bit_mask);
                    let pf = bitmask32_to_i8_mask_avx2(pp, shuf, bit_mask);
                    let u2 = _mm256_sub_epi8(_mm256_sub_epi8(_mm256_add_epi8(ones_i8, mf), pf), pf);
                    let cb = col_base + off;
                    a0 = _mm256_add_epi16(a0, _mm256_maddubs_epi16(u2, _mm256_loadu_si256(xp0.add(cb) as *const __m256i)));
                    a1 = _mm256_add_epi16(a1, _mm256_maddubs_epi16(u2, _mm256_loadu_si256(xp1.add(cb) as *const __m256i)));
                    a2 = _mm256_add_epi16(a2, _mm256_maddubs_epi16(u2, _mm256_loadu_si256(xp2.add(cb) as *const __m256i)));
                    a3 = _mm256_add_epi16(a3, _mm256_maddubs_epi16(u2, _mm256_loadu_si256(xp3.add(cb) as *const __m256i)));
                    a4 = _mm256_add_epi16(a4, _mm256_maddubs_epi16(u2, _mm256_loadu_si256(xp4.add(cb) as *const __m256i)));
                    a5 = _mm256_add_epi16(a5, _mm256_maddubs_epi16(u2, _mm256_loadu_si256(xp5.add(cb) as *const __m256i)));
                    a6 = _mm256_add_epi16(a6, _mm256_maddubs_epi16(u2, _mm256_loadu_si256(xp6.add(cb) as *const __m256i)));
                    a7 = _mm256_add_epi16(a7, _mm256_maddubs_epi16(u2, _mm256_loadu_si256(xp7.add(cb) as *const __m256i)));
                }
                b += 1;
            }
            acc32[0] = _mm256_add_epi32(acc32[0], _mm256_madd_epi16(a0, ones_i16));
            acc32[1] = _mm256_add_epi32(acc32[1], _mm256_madd_epi16(a1, ones_i16));
            acc32[2] = _mm256_add_epi32(acc32[2], _mm256_madd_epi16(a2, ones_i16));
            acc32[3] = _mm256_add_epi32(acc32[3], _mm256_madd_epi16(a3, ones_i16));
            acc32[4] = _mm256_add_epi32(acc32[4], _mm256_madd_epi16(a4, ones_i16));
            acc32[5] = _mm256_add_epi32(acc32[5], _mm256_madd_epi16(a5, ones_i16));
            acc32[6] = _mm256_add_epi32(acc32[6], _mm256_madd_epi16(a6, ones_i16));
            acc32[7] = _mm256_add_epi32(acc32[7], _mm256_madd_epi16(a7, ones_i16));
        }

        let dtr_vals = if let Some((q2_base, s2_base, n_sal, xs_sal)) = dtr_pack {
            Some(dtr_row_batch8_avx2(
                q2_base.ptr().add(r * n_sal),
                *s2_base.ptr().add(r),
                n_sal,
                xs_sal,
            ))
        } else {
            None
        };

        let byte_idx = r >> 3;
        let bit_shift = r & 7;
        for l in 0..8 {
            let mut val =
                ((hsum_epi32_avx2(acc32[l]) - y_sums[l]) as f32) * (r_scale * act_scales[l]);
            let sign_neg = if let Some(ot) = out_triples {
                let (a0, a1, a2) = ot[l];
                (((*a0.ptr().add(byte_idx) ^ *a1.ptr().add(byte_idx) ^ *a2.ptr().add(byte_idx))
                    >> bit_shift)
                    & 1)
                    != 0
            } else {
                false
            };
            if sign_neg {
                val = -val;
            }
            let gain = lp_gains.map(|gp| *gp[l].ptr().add(r));
            if let Some(g) = gain {
                val *= g;
            }
            if let Some(dv) = dtr_vals {
                let mut delta = dv[l];
                if sign_neg {
                    delta = -delta;
                }
                if let Some(g) = gain {
                    delta *= g;
                }
                val += delta;
            }
            *out_ptrs[l].ptr().add(r) = val;
        }
    }
}

// ============================================================================
// 6. NEW PackedQ4G256 & PackedQ6G256 (CONTRACT_APEX_V2.md Section 2.1 #4 & #5)
// ============================================================================

/// Symmetric INT4 group-256 (or general even `group_size`) packed weight matrix.
///
/// Exact `CONTRACT_APEX_V2.md` Section 2.1 layout:
/// Per group of `G` weights: `scale: f32` (4 bytes LE, `max(|w|) / 7.0`) followed by
/// `G / 2` bytes packing pairs `(q0, q1)` in `[-7, +7]` biased by `+8` into `[1, 15]`:
/// `byte = ((q0 + 8) & 0xF) | (((q1 + 8) & 0xF) << 4)`.
#[derive(Clone, Debug, PartialEq)]
pub struct PackedQ4G256 {
    data: Vec<u8>,
    rows: usize,
    cols: usize,
    group_size: usize,
}

impl PackedQ4G256 {
    /// Quantize row-major FP32 weights into `Q4_G256` format.
    pub fn pack(weights: &[f32], rows: usize, cols: usize, group_size: usize) -> Self {
        assert!(
            group_size > 0 && group_size % 2 == 0 && cols > 0 && cols % group_size == 0,
            "PackedQ4G256::pack: invalid cols={} / group_size={}",
            cols,
            group_size
        );
        assert_eq!(weights.len(), rows * cols);

        let groups_per_row = cols / group_size;
        let group_bytes = 4 + group_size / 2;
        let mut data = Vec::with_capacity(rows * groups_per_row * group_bytes);

        for r in 0..rows {
            let row = &weights[r * cols..(r + 1) * cols];
            for g in 0..groups_per_row {
                let grp = &row[g * group_size..(g + 1) * group_size];
                let mut absmax = 0.0f32;
                for &v in grp {
                    let a = v.abs();
                    if a > absmax {
                        absmax = a;
                    }
                }
                let scale = (absmax / 7.0f32).max(1e-8);
                let inv_scale = 1.0f32 / scale;
                data.extend_from_slice(&scale.to_le_bytes());

                let mut i = 0usize;
                while i < group_size {
                    let q0 = round_ties_even_i32(grp[i] * inv_scale).clamp(-7, 7);
                    let q1 = round_ties_even_i32(grp[i + 1] * inv_scale).clamp(-7, 7);
                    let b = (((q0 + 8) & 0x0F) as u8) | ((((q1 + 8) & 0x0F) as u8) << 4);
                    data.push(b);
                    i += 2;
                }
            }
        }

        Self {
            data,
            rows,
            cols,
            group_size,
        }
    }

    /// Construct from raw `.pfrt` v2 `Q4_G256` payload bytes.
    pub fn from_raw_bytes(
        data: Vec<u8>,
        rows: usize,
        cols: usize,
        group_size: usize,
    ) -> Result<Self, String> {
        if group_size == 0 || group_size % 2 != 0 || cols == 0 || cols % group_size != 0 {
            return Err(format!(
                "PackedQ4G256: invalid cols={} / group_size={}",
                cols, group_size
            ));
        }
        let expected = rows * (cols / group_size) * (4 + group_size / 2);
        if data.len() != expected {
            return Err(format!(
                "PackedQ4G256: expected {} bytes for {}x{} (G={}), got {}",
                expected,
                rows,
                cols,
                group_size,
                data.len()
            ));
        }
        Ok(Self {
            data,
            rows,
            cols,
            group_size,
        })
    }

    #[inline]
    pub fn rows(&self) -> usize {
        self.rows
    }

    #[inline]
    pub fn cols(&self) -> usize {
        self.cols
    }

    #[inline]
    pub fn group_size(&self) -> usize {
        self.group_size
    }

    #[inline]
    pub fn groups_per_row(&self) -> usize {
        self.cols / self.group_size
    }

    #[inline]
    pub fn group_bytes(&self) -> usize {
        4 + self.group_size / 2
    }

    #[inline]
    pub fn row_bytes(&self) -> usize {
        self.groups_per_row() * self.group_bytes()
    }

    #[inline]
    pub fn raw_bytes(&self) -> &[u8] {
        &self.data
    }

    /// Dequantize the full matrix to row-major FP32.
    pub fn to_f32_matrix(&self) -> Vec<f32> {
        let mut out = vec![0.0f32; self.rows * self.cols];
        for r in 0..self.rows {
            q4_g256_embed_row(self, r, &mut out[r * self.cols..(r + 1) * self.cols]);
        }
        out
    }
}

/// Fast AVX2 single-row dequantizer for `Q4_G256` (`embed_tokens` lookup).
pub fn q4_g256_embed_row(emb: &PackedQ4G256, token_id: usize, out: &mut [f32]) {
    assert!(
        token_id < emb.rows(),
        "q4_g256_embed_row: token_id {} >= rows {}",
        token_id,
        emb.rows()
    );
    assert_eq!(out.len(), emb.cols());

    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") {
            unsafe {
                q4_g256_embed_row_avx2(emb, token_id, out);
            }
            return;
        }
    }

    q4_g256_embed_row_scalar(emb, token_id, out);
}

fn q4_g256_embed_row_scalar(emb: &PackedQ4G256, token_id: usize, out: &mut [f32]) {
    let g_size = emb.group_size();
    let g_bytes = emb.group_bytes();
    let groups = emb.groups_per_row();
    let row_raw = &emb.raw_bytes()[token_id * emb.row_bytes()..(token_id + 1) * emb.row_bytes()];

    for g in 0..groups {
        let base = g * g_bytes;
        let scale = f32::from_le_bytes([
            row_raw[base],
            row_raw[base + 1],
            row_raw[base + 2],
            row_raw[base + 3],
        ]);
        let nibbles = &row_raw[base + 4..base + g_bytes];
        let dst = &mut out[g * g_size..(g + 1) * g_size];
        for (j, &b) in nibbles.iter().enumerate() {
            let q0 = (b & 0x0F) as i32 - 8;
            let q1 = ((b >> 4) & 0x0F) as i32 - 8;
            dst[j * 2] = (q0 as f32) * scale;
            dst[j * 2 + 1] = (q1 as f32) * scale;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn q4_g256_embed_row_avx2(emb: &PackedQ4G256, token_id: usize, out: &mut [f32]) {
    let g_size = emb.group_size();
    let g_bytes = emb.group_bytes();
    let groups = emb.groups_per_row();
    let row_ptr = emb.raw_bytes().as_ptr().add(token_id * emb.row_bytes());
    let o_ptr = out.as_mut_ptr();

    let mask_0f = _mm_set1_epi8(0x0F);
    let bias_8 = _mm_set1_epi8(8);

    for g in 0..groups {
        let gp = row_ptr.add(g * g_bytes);
        let scale = f32::from_le_bytes([*gp, *gp.add(1), *gp.add(2), *gp.add(3)]);
        let v_scale = _mm256_set1_ps(scale);
        let nib_ptr = gp.add(4);
        let dst = o_ptr.add(g * g_size);

        let mut i = 0usize;
        while i + 32 <= g_size {
            let raw = _mm_loadu_si128(nib_ptr.add(i >> 1) as *const __m128i);
            let lo = _mm_and_si128(raw, mask_0f);
            let hi = _mm_and_si128(_mm_srli_epi16(raw, 4), mask_0f);
            let b0_15 = _mm_sub_epi8(_mm_unpacklo_epi8(lo, hi), bias_8);
            let b16_31 = _mm_sub_epi8(_mm_unpackhi_epi8(lo, hi), bias_8);

            let f0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(b0_15));
            let f1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(b0_15, 8)));
            let f2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(b16_31));
            let f3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(b16_31, 8)));

            _mm256_storeu_ps(dst.add(i), _mm256_mul_ps(f0, v_scale));
            _mm256_storeu_ps(dst.add(i + 8), _mm256_mul_ps(f1, v_scale));
            _mm256_storeu_ps(dst.add(i + 16), _mm256_mul_ps(f2, v_scale));
            _mm256_storeu_ps(dst.add(i + 24), _mm256_mul_ps(f3, v_scale));
            i += 32;
        }
        while i < g_size {
            let b = *nib_ptr.add(i >> 1);
            let q0 = (b & 0x0F) as i32 - 8;
            let q1 = ((b >> 4) & 0x0F) as i32 - 8;
            *dst.add(i) = (q0 as f32) * scale;
            *dst.add(i + 1) = (q1 as f32) * scale;
            i += 2;
        }
    }
}

/// Fast AVX2+FMA matrix-vector product for `PackedQ4G256` (`out = W * x`).
pub fn q4_g256_matvec(w: &PackedQ4G256, x: &[f32], out: &mut [f32]) {
    assert_eq!(x.len(), w.cols());
    assert_eq!(out.len(), w.rows());

    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            unsafe {
                q4_g256_matvec_avx2(w, x, out);
            }
            return;
        }
    }

    q4_g256_matvec_scalar(w, x, out);
}

fn q4_g256_matvec_scalar(w: &PackedQ4G256, x: &[f32], out: &mut [f32]) {
    let rows = w.rows();
    let g_size = w.group_size();
    let g_bytes = w.group_bytes();
    let groups = w.groups_per_row();
    let row_bytes = w.row_bytes();
    let raw = w.raw_bytes();

    for r in 0..rows {
        let row_raw = &raw[r * row_bytes..(r + 1) * row_bytes];
        let mut acc = 0.0f32;
        for g in 0..groups {
            let base = g * g_bytes;
            let scale = f32::from_le_bytes([
                row_raw[base],
                row_raw[base + 1],
                row_raw[base + 2],
                row_raw[base + 3],
            ]);
            let nibs = &row_raw[base + 4..base + g_bytes];
            let x_grp = &x[g * g_size..(g + 1) * g_size];
            let mut g_acc = 0.0f32;
            for (j, &b) in nibs.iter().enumerate() {
                let q0 = ((b & 0x0F) as i32 - 8) as f32;
                let q1 = (((b >> 4) & 0x0F) as i32 - 8) as f32;
                g_acc += q0 * x_grp[j * 2] + q1 * x_grp[j * 2 + 1];
            }
            acc += g_acc * scale;
        }
        out[r] = acc;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn q4_g256_matvec_avx2(w: &PackedQ4G256, x: &[f32], out: &mut [f32]) {
    let rows = w.rows();
    let g_size = w.group_size();
    let g_bytes = w.group_bytes();
    let groups = w.groups_per_row();
    let row_bytes = w.row_bytes();
    let w_base = w.raw_bytes().as_ptr();
    let x_base = x.as_ptr();

    let mask_0f = _mm_set1_epi8(0x0F);
    let bias_8 = _mm_set1_epi8(8);

    for r in 0..rows {
        let rp = w_base.add(r * row_bytes);
        if r + 1 < rows {
            _mm_prefetch(w_base.add((r + 1) * row_bytes) as *const i8, _MM_HINT_T0);
        }

        let mut row_acc = _mm256_setzero_ps();
        let mut scalar_tail = 0.0f32;

        for g in 0..groups {
            let gp = rp.add(g * g_bytes);
            let scale = f32::from_le_bytes([*gp, *gp.add(1), *gp.add(2), *gp.add(3)]);
            let v_scale = _mm256_set1_ps(scale);
            let nib_ptr = gp.add(4);
            let xp = x_base.add(g * g_size);

            let mut a0 = _mm256_setzero_ps();
            let mut a1 = _mm256_setzero_ps();
            let mut a2 = _mm256_setzero_ps();
            let mut a3 = _mm256_setzero_ps();

            let mut i = 0usize;
            while i + 32 <= g_size {
                let raw = _mm_loadu_si128(nib_ptr.add(i >> 1) as *const __m128i);
                let lo = _mm_and_si128(raw, mask_0f);
                let hi = _mm_and_si128(_mm_srli_epi16(raw, 4), mask_0f);
                let b0_15 = _mm_sub_epi8(_mm_unpacklo_epi8(lo, hi), bias_8);
                let b16_31 = _mm_sub_epi8(_mm_unpackhi_epi8(lo, hi), bias_8);

                let f0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(b0_15));
                let f1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(b0_15, 8)));
                let f2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(b16_31));
                let f3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(b16_31, 8)));

                a0 = _mm256_fmadd_ps(f0, _mm256_loadu_ps(xp.add(i)), a0);
                a1 = _mm256_fmadd_ps(f1, _mm256_loadu_ps(xp.add(i + 8)), a1);
                a2 = _mm256_fmadd_ps(f2, _mm256_loadu_ps(xp.add(i + 16)), a2);
                a3 = _mm256_fmadd_ps(f3, _mm256_loadu_ps(xp.add(i + 24)), a3);
                i += 32;
            }

            let g_sum = _mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3));
            row_acc = _mm256_fmadd_ps(g_sum, v_scale, row_acc);

            if i < g_size {
                let mut t = 0.0f32;
                while i < g_size {
                    let b = *nib_ptr.add(i >> 1);
                    let q0 = ((b & 0x0F) as i32 - 8) as f32;
                    let q1 = (((b >> 4) & 0x0F) as i32 - 8) as f32;
                    t += q0 * (*xp.add(i)) + q1 * (*xp.add(i + 1));
                    i += 2;
                }
                scalar_tail += t * scale;
            }
        }
        out[r] = hsum_ps_avx2(row_acc) + scalar_tail;
    }
}

/// Symmetric INT6 group-256 (`FT-LMH` Hot-16K `lm_head`) weight matrix.
///
/// Exact `CONTRACT_APEX_V2.md` Section 2.1 #5 contract:
/// - On disk: packed 6-bit (`4 + (G / 4) * 3` bytes/group = `6.125 bpw` for `G=256`,
///   4 × 6-bit LSB-first biased by `+32` into `[1, 63]`).
/// - In memory: unpacked into an L3-cache-friendly `i8` buffer (`[-31, +31]`) + `scales: Vec<f32>`
///   for zero-unpack-overhead AVX2+FMA `q6_g256_matvec`!
#[derive(Clone, Debug, PartialEq)]
pub struct PackedQ6G256 {
    q_i8: Vec<i8>,
    scales: Vec<f32>,
    rows: usize,
    cols: usize,
    group_size: usize,
}

impl PackedQ6G256 {
    /// Quantize row-major FP32 weights into `Q6_G256` (immediately populates L3-cache `i8` cache).
    pub fn pack(weights: &[f32], rows: usize, cols: usize, group_size: usize) -> Self {
        assert!(
            group_size > 0 && group_size % 4 == 0 && cols > 0 && cols % group_size == 0,
            "PackedQ6G256::pack: invalid cols={} / group_size={}",
            cols,
            group_size
        );
        assert_eq!(weights.len(), rows * cols);

        let groups_per_row = cols / group_size;
        let mut q_i8 = vec![0i8; rows * cols];
        let mut scales = vec![0.0f32; rows * groups_per_row];

        for r in 0..rows {
            let row = &weights[r * cols..(r + 1) * cols];
            let q_row = &mut q_i8[r * cols..(r + 1) * cols];
            for g in 0..groups_per_row {
                let grp = &row[g * group_size..(g + 1) * group_size];
                let mut absmax = 0.0f32;
                for &v in grp {
                    let a = v.abs();
                    if a > absmax {
                        absmax = a;
                    }
                }
                let scale = (absmax / 31.0f32).max(1e-8);
                let inv_scale = 1.0f32 / scale;
                scales[r * groups_per_row + g] = scale;
                let dst = &mut q_row[g * group_size..(g + 1) * group_size];
                for i in 0..group_size {
                    dst[i] = round_ties_even_i32(grp[i] * inv_scale).clamp(-31, 31) as i8;
                }
            }
        }

        Self {
            q_i8,
            scales,
            rows,
            cols,
            group_size,
        }
    }

    /// Unpack from exact `.pfrt` v2 `Q6_G256` 6.125-bpw disk bytes into the L3-cache `i8` store.
    pub fn from_raw_bytes(
        data: &[u8],
        rows: usize,
        cols: usize,
        group_size: usize,
    ) -> Result<Self, String> {
        if group_size == 0 || group_size % 4 != 0 || cols == 0 || cols % group_size != 0 {
            return Err(format!(
                "PackedQ6G256: invalid cols={} / group_size={}",
                cols, group_size
            ));
        }
        let groups_per_row = cols / group_size;
        let group_bytes = 4 + (group_size / 4) * 3;
        let expected = rows * groups_per_row * group_bytes;
        if data.len() != expected {
            return Err(format!(
                "PackedQ6G256: expected {} bytes for {}x{} (G={}), got {}",
                expected,
                rows,
                cols,
                group_size,
                data.len()
            ));
        }

        let mut q_i8 = vec![0i8; rows * cols];
        let mut scales = vec![0.0f32; rows * groups_per_row];

        for r in 0..rows {
            for g in 0..groups_per_row {
                let base = (r * groups_per_row + g) * group_bytes;
                let scale = f32::from_le_bytes([
                    data[base],
                    data[base + 1],
                    data[base + 2],
                    data[base + 3],
                ]);
                scales[r * groups_per_row + g] = scale;

                let packed = &data[base + 4..base + group_bytes];
                let dst = &mut q_i8[r * cols + g * group_size..r * cols + (g + 1) * group_size];
                let n_quads = group_size / 4;
                for q in 0..n_quads {
                    let b0 = packed[q * 3] as u32;
                    let b1 = packed[q * 3 + 1] as u32;
                    let b2 = packed[q * 3 + 2] as u32;
                    let word = b0 | (b1 << 8) | (b2 << 16);
                    dst[q * 4] = ((word & 0x3F) as i32 - 32).clamp(-31, 31) as i8;
                    dst[q * 4 + 1] = (((word >> 6) & 0x3F) as i32 - 32).clamp(-31, 31) as i8;
                    dst[q * 4 + 2] = (((word >> 12) & 0x3F) as i32 - 32).clamp(-31, 31) as i8;
                    dst[q * 4 + 3] = (((word >> 18) & 0x3F) as i32 - 32).clamp(-31, 31) as i8;
                }
            }
        }

        Ok(Self {
            q_i8,
            scales,
            rows,
            cols,
            group_size,
        })
    }

    /// Re-pack into exact `.pfrt` v2 `Q6_G256` 6.125-bpw disk bytes.
    pub fn to_raw_bytes(&self) -> Vec<u8> {
        let groups_per_row = self.groups_per_row();
        let group_bytes = 4 + (self.group_size / 4) * 3;
        let mut out = Vec::with_capacity(self.rows * groups_per_row * group_bytes);

        for r in 0..self.rows {
            for g in 0..groups_per_row {
                let scale = self.scales[r * groups_per_row + g];
                out.extend_from_slice(&scale.to_le_bytes());
                let src = &self.q_i8[r * self.cols + g * self.group_size
                    ..r * self.cols + (g + 1) * self.group_size];
                let n_quads = self.group_size / 4;
                for q in 0..n_quads {
                    let u0 = ((src[q * 4] as i32 + 32) & 0x3F) as u32;
                    let u1 = ((src[q * 4 + 1] as i32 + 32) & 0x3F) as u32;
                    let u2 = ((src[q * 4 + 2] as i32 + 32) & 0x3F) as u32;
                    let u3 = ((src[q * 4 + 3] as i32 + 32) & 0x3F) as u32;
                    let word = u0 | (u1 << 6) | (u2 << 12) | (u3 << 18);
                    out.push((word & 0xFF) as u8);
                    out.push(((word >> 8) & 0xFF) as u8);
                    out.push(((word >> 16) & 0xFF) as u8);
                }
            }
        }
        out
    }

    #[inline]
    pub fn rows(&self) -> usize {
        self.rows
    }

    #[inline]
    pub fn cols(&self) -> usize {
        self.cols
    }

    #[inline]
    pub fn group_size(&self) -> usize {
        self.group_size
    }

    #[inline]
    pub fn groups_per_row(&self) -> usize {
        self.cols / self.group_size
    }

    /// Borrow the unpacked L3-cache-resident signed `i8` weights (`[-31, +31]`).
    #[inline]
    pub fn unpacked_i8_cache(&self) -> &[i8] {
        &self.q_i8
    }

    #[inline]
    pub fn scales(&self) -> &[f32] {
        &self.scales
    }

    /// Disk bits per weight (`6.125 bpw` for `G=256`).
    #[inline]
    pub fn disk_bits_per_weight(&self) -> f64 {
        let group_bytes = 4 + (self.group_size / 4) * 3;
        (group_bytes * 8) as f64 / (self.group_size as f64)
    }

    /// Dequantize the full matrix to row-major FP32.
    pub fn to_f32_matrix(&self) -> Vec<f32> {
        let mut out = vec![0.0f32; self.rows * self.cols];
        let gpr = self.groups_per_row();
        for r in 0..self.rows {
            for g in 0..gpr {
                let scale = self.scales[r * gpr + g];
                let off = r * self.cols + g * self.group_size;
                for i in 0..self.group_size {
                    out[off + i] = (self.q_i8[off + i] as f32) * scale;
                }
            }
        }
        out
    }
}

/// Fast AVX2+FMA matrix-vector product over `PackedQ6G256`'s L3-cache-resident `i8` cache
/// (zero bit-unpack overhead, zero activation quantization error for `FT-LMH` Hot-16K `lm_head`).
pub fn q6_g256_matvec(w: &PackedQ6G256, x: &[f32], out: &mut [f32]) {
    assert_eq!(x.len(), w.cols());
    assert_eq!(out.len(), w.rows());

    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            unsafe {
                q6_g256_matvec_avx2(w, x, out);
            }
            return;
        }
    }

    q6_g256_matvec_scalar(w, x, out);
}

fn q6_g256_matvec_scalar(w: &PackedQ6G256, x: &[f32], out: &mut [f32]) {
    let rows = w.rows();
    let cols = w.cols();
    let g_size = w.group_size();
    let gpr = w.groups_per_row();
    let q_i8 = w.unpacked_i8_cache();
    let scales = w.scales();

    for r in 0..rows {
        let mut acc = 0.0f32;
        for g in 0..gpr {
            let scale = scales[r * gpr + g];
            let q_off = r * cols + g * g_size;
            let x_off = g * g_size;
            let mut g_acc = 0.0f32;
            for i in 0..g_size {
                g_acc += (q_i8[q_off + i] as f32) * x[x_off + i];
            }
            acc += g_acc * scale;
        }
        out[r] = acc;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn q6_g256_matvec_avx2(w: &PackedQ6G256, x: &[f32], out: &mut [f32]) {
    let rows = w.rows();
    let cols = w.cols();
    let g_size = w.group_size();
    let gpr = w.groups_per_row();
    let q_base = w.unpacked_i8_cache().as_ptr();
    let scales = w.scales();
    let x_base = x.as_ptr();

    for r in 0..rows {
        let qr = q_base.add(r * cols);
        if r + 1 < rows {
            _mm_prefetch(q_base.add((r + 1) * cols), _MM_HINT_T0);
        }

        let mut row_acc = _mm256_setzero_ps();
        let mut scalar_tail = 0.0f32;

        for g in 0..gpr {
            let scale = scales[r * gpr + g];
            let v_scale = _mm256_set1_ps(scale);
            let qp = qr.add(g * g_size);
            let xp = x_base.add(g * g_size);

            let mut a0 = _mm256_setzero_ps();
            let mut a1 = _mm256_setzero_ps();
            let mut a2 = _mm256_setzero_ps();
            let mut a3 = _mm256_setzero_ps();

            let mut i = 0usize;
            while i + 32 <= g_size {
                let q0_15 = _mm_loadu_si128(qp.add(i) as *const __m128i);
                let q16_31 = _mm_loadu_si128(qp.add(i + 16) as *const __m128i);

                let f0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q0_15));
                let f1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q0_15, 8)));
                let f2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q16_31));
                let f3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q16_31, 8)));

                a0 = _mm256_fmadd_ps(f0, _mm256_loadu_ps(xp.add(i)), a0);
                a1 = _mm256_fmadd_ps(f1, _mm256_loadu_ps(xp.add(i + 8)), a1);
                a2 = _mm256_fmadd_ps(f2, _mm256_loadu_ps(xp.add(i + 16)), a2);
                a3 = _mm256_fmadd_ps(f3, _mm256_loadu_ps(xp.add(i + 24)), a3);
                i += 32;
            }
            while i + 8 <= g_size {
                let q0 = _mm_loadl_epi64(qp.add(i) as *const __m128i);
                let f0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q0));
                a0 = _mm256_fmadd_ps(f0, _mm256_loadu_ps(xp.add(i)), a0);
                i += 8;
            }

            let g_sum = _mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3));
            row_acc = _mm256_fmadd_ps(g_sum, v_scale, row_acc);

            if i < g_size {
                let mut t = 0.0f32;
                while i < g_size {
                    t += (*qp.add(i) as f32) * (*xp.add(i));
                    i += 1;
                }
                scalar_tail += t * scale;
            }
        }
        out[r] = hsum_ps_avx2(row_acc) + scalar_tail;
    }
}

// ============================================================================
// 7. NEW ResidualQuantKv (arXiv:2610.10381): FWHT + Anchor + Rotated 2-bit LS
// ============================================================================

/// In-place normalized orthogonal Fast Walsh-Hadamard Transform (`H * x / sqrt(n)`).
///
/// Self-inverse: calling `fwht_inplace` twice recovers the original vector to machine precision.
/// Requires `x.len()` to be a non-zero power of two.
pub fn fwht_inplace(x: &mut [f32]) {
    let n = x.len();
    assert!(
        n > 0 && n.is_power_of_two(),
        "fwht_inplace: length ({}) must be a power of two",
        n
    );
    if n == 1 {
        return;
    }

    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") {
            unsafe {
                fwht_inplace_avx2(x);
            }
            return;
        }
    }

    fwht_inplace_scalar(x);
}

fn fwht_inplace_scalar(x: &mut [f32]) {
    let n = x.len();
    let mut len = 1usize;
    while len < n {
        let step = len << 1;
        let mut i = 0usize;
        while i < n {
            for j in 0..len {
                let u = x[i + j];
                let v = x[i + j + len];
                x[i + j] = u + v;
                x[i + j + len] = u - v;
            }
            i += step;
        }
        len = step;
    }
    let norm = 1.0f32 / (n as f32).sqrt();
    for v in x.iter_mut() {
        *v *= norm;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn fwht_inplace_avx2(x: &mut [f32]) {
    let n = x.len();
    let ptr = x.as_mut_ptr();

    let mut len = 1usize;
    // Small strides (< 8) use scalar butterflies.
    while len < 8 && len < n {
        let step = len << 1;
        let mut i = 0usize;
        while i < n {
            for j in 0..len {
                let u = *ptr.add(i + j);
                let v = *ptr.add(i + j + len);
                *ptr.add(i + j) = u + v;
                *ptr.add(i + j + len) = u - v;
            }
            i += step;
        }
        len = step;
    }

    // Large strides (>= 8) use full-width 8-wide AVX2 butterflies.
    while len < n {
        let step = len << 1;
        let mut i = 0usize;
        while i < n {
            let mut j = 0usize;
            while j < len {
                let u = _mm256_loadu_ps(ptr.add(i + j));
                let v = _mm256_loadu_ps(ptr.add(i + j + len));
                _mm256_storeu_ps(ptr.add(i + j), _mm256_add_ps(u, v));
                _mm256_storeu_ps(ptr.add(i + j + len), _mm256_sub_ps(u, v));
                j += 8;
            }
            i += step;
        }
        len = step;
    }

    let norm = 1.0f32 / (n as f32).sqrt();
    let v_norm = _mm256_set1_ps(norm);
    let mut k = 0usize;
    while k + 8 <= n {
        let v = _mm256_mul_ps(_mm256_loadu_ps(ptr.add(k)), v_norm);
        _mm256_storeu_ps(ptr.add(k), v);
        k += 8;
    }
    while k < n {
        *ptr.add(k) *= norm;
        k += 1;
    }
}

/// Apply a deterministic SplitMix64 Rademacher sign flip (`±1`) in-place (self-inverse).
fn apply_rademacher_signs(x: &mut [f32], seed: u64) {
    let mut state = seed;
    let mut i = 0usize;
    while i < x.len() {
        state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        let lim = (x.len() - i).min(64);
        for b in 0..lim {
            if ((z >> b) & 1) != 0 {
                x[i + b] = -x[i + b];
            }
        }
        i += lim;
    }
}

/// Anchor representation inside `ResidualQuantKv`: exact FP32 or compact symmetric INT4.
#[derive(Clone, Debug, PartialEq)]
pub enum KvAnchor {
    Fp32(Vec<f32>),
    Int4 { scale: f32, packed: Vec<u8> },
}

impl KvAnchor {
    pub fn from_fp32(vec: &[f32]) -> Self {
        KvAnchor::Fp32(vec.to_vec())
    }

    /// Pack a vector into symmetric INT4 (`[-7, +7]` biased by `+8`, 2 values/byte)
    /// with least-squares optimal scale refinement (`scale = (x · q) / (q · q)`).
    pub fn from_int4(vec: &[f32]) -> Self {
        assert!(vec.len() % 2 == 0, "KvAnchor::from_int4: dim must be even");
        let mut absmax = 0.0f32;
        for &v in vec {
            let a = v.abs();
            if a > absmax {
                absmax = a;
            }
        }
        let mut scale = absmax / 7.0f32;
        if scale > 0.0 {
            // 3 iterations of alternating nearest-level & LS scale refinement
            for _ in 0..3 {
                let inv = 1.0f32 / scale;
                let mut dot_xq = 0.0f64;
                let mut dot_qq = 0.0f64;
                for &v in vec {
                    let q = (v * inv).round().clamp(-7.0, 7.0) as f64;
                    dot_xq += (v as f64) * q;
                    dot_qq += q * q;
                }
                if dot_qq > 0.0 {
                    scale = (dot_xq / dot_qq).max(1e-12) as f32;
                }
            }
        }
        let inv = if scale > 0.0 { 1.0f32 / scale } else { 0.0f32 };
        let mut packed = Vec::with_capacity(vec.len() / 2);
        let mut i = 0usize;
        while i < vec.len() {
            let q0 = (vec[i] * inv).round().clamp(-7.0, 7.0) as i32;
            let q1 = (vec[i + 1] * inv).round().clamp(-7.0, 7.0) as i32;
            packed.push((((q0 + 8) & 0x0F) as u8) | ((((q1 + 8) & 0x0F) as u8) << 4));
            i += 2;
        }
        KvAnchor::Int4 { scale, packed }
    }

    pub fn dequantize_into(&self, out: &mut [f32]) {
        match self {
            KvAnchor::Fp32(v) => {
                assert_eq!(out.len(), v.len());
                out.copy_from_slice(v);
            }
            KvAnchor::Int4 { scale, packed } => {
                assert_eq!(out.len(), packed.len() * 2);
                for (j, &b) in packed.iter().enumerate() {
                    let q0 = ((b & 0x0F) as i32 - 8) as f32;
                    let q1 = (((b >> 4) & 0x0F) as i32 - 8) as f32;
                    out[j * 2] = q0 * *scale;
                    out[j * 2 + 1] = q1 * *scale;
                }
            }
        }
    }

    pub fn nbytes(&self) -> usize {
        match self {
            KvAnchor::Fp32(v) => v.len() * 4,
            KvAnchor::Int4 { packed, .. } => 4 + packed.len(),
        }
    }
}

/// Rotated 2-bit symmetric INT2 residual (`{-3, -1, +1, +3} * alpha`), packed 4 codes/byte LSB-first.
#[derive(Clone, Debug, PartialEq)]
pub struct RotatedInt2Residual {
    pub alpha: f32,
    pub packed: Vec<u8>,
}

/// Pack a Hadamard-rotated residual vector into 2-bit symmetric levels `{-3, -1, +1, +3}`
/// with alternating Lloyd-Max / least-squares optimal scaling (`alpha = (r · q) / (q · q)`).
pub fn pack_int2_residual_ls(r_rot: &[f32]) -> RotatedInt2Residual {
    let n = r_rot.len();
    assert!(n > 0 && n % 4 == 0, "pack_int2_residual_ls: dim must be multiple of 4");

    let sum_sq: f64 = r_rot.iter().map(|&v| (v as f64) * (v as f64)).sum();
    if sum_sq == 0.0 {
        return RotatedInt2Residual {
            alpha: 0.0,
            packed: vec![0u8; n / 4],
        };
    }

    let sigma = (sum_sq / (n as f64)).sqrt();
    // Gaussian Lloyd-Max optimal 4-level symmetric step size.
    let mut alpha = (0.4978 * sigma) as f32;
    let mut codes = vec![0u8; n];

    // 3 iterations of alternating optimal level assignment & least-squares alpha refinement.
    for _ in 0..3 {
        let thresh = 2.0f32 * alpha;
        let mut dot_rq = 0.0f64;
        let mut dot_qq = 0.0f64;
        for i in 0..n {
            let v = r_rot[i];
            let (code, q) = if v >= thresh {
                (3u8, 3.0f64)
            } else if v >= 0.0 {
                (2u8, 1.0f64)
            } else if v >= -thresh {
                (1u8, -1.0f64)
            } else {
                (0u8, -3.0f64)
            };
            codes[i] = code;
            dot_rq += (v as f64) * q;
            dot_qq += q * q;
        }
        if dot_qq > 0.0 {
            alpha = (dot_rq / dot_qq).max(0.0) as f32;
        }
    }

    let mut packed = vec![0u8; n / 4];
    for i in 0..(n / 4) {
        let b = codes[i * 4]
            | (codes[i * 4 + 1] << 2)
            | (codes[i * 4 + 2] << 4)
            | (codes[i * 4 + 3] << 6);
        packed[i] = b;
    }
    RotatedInt2Residual { alpha, packed }
}

/// Unpack a rotated 2-bit INT2 residual into `out` (`out.len() == packed.len() * 4`).
pub fn unpack_int2_residual(res: &RotatedInt2Residual, out: &mut [f32]) {
    assert_eq!(out.len(), res.packed.len() * 4);
    let a = res.alpha;
    let lut: [f32; 4] = [-3.0 * a, -a, a, 3.0 * a];
    for (i, &b) in res.packed.iter().enumerate() {
        let base = i * 4;
        out[base] = lut[(b & 0x03) as usize];
        out[base + 1] = lut[((b >> 2) & 0x03) as usize];
        out[base + 2] = lut[((b >> 4) & 0x03) as usize];
        out[base + 3] = lut[((b >> 6) & 0x03) as usize];
    }
}

/// `ResidualQuantKv` (`arXiv:2610.10381`) cache block storing one FP32 or INT4 anchor vector
/// plus an arbitrary number of Hadamard-rotated 2-bit INT2 least-squares residual slots.
#[derive(Clone, Debug)]
pub struct ResidualQuantKv {
    dim: usize,
    sign_seed: u64,
    anchor: KvAnchor,
    residuals: Vec<RotatedInt2Residual>,
}

impl ResidualQuantKv {
    /// Create a new `ResidualQuantKv` block from an anchor vector (`dim` must be power of two >= 4).
    /// Rotates the anchor into the incoherent Walsh-Hadamard domain (`H * diag(s)`) before storage
    /// so outlier coordinates are spread evenly prior to INT4 anchor quantization.
    /// When `use_int4_anchor` is `true`, the anchor is stored as INT4 (for >75% savings even on 1 slot).
    pub fn new(anchor_vec: &[f32], use_int4_anchor: bool, sign_seed: u64) -> Self {
        let dim = anchor_vec.len();
        assert!(
            dim >= 4 && dim.is_power_of_two(),
            "ResidualQuantKv: dim ({}) must be a power of two >= 4",
            dim
        );
        let mut anchor_rot = anchor_vec.to_vec();
        apply_rademacher_signs(&mut anchor_rot, sign_seed);
        fwht_inplace(&mut anchor_rot);
        let anchor = if use_int4_anchor {
            KvAnchor::from_int4(&anchor_rot)
        } else {
            KvAnchor::from_fp32(&anchor_rot)
        };
        Self {
            dim,
            sign_seed,
            anchor,
            residuals: Vec::new(),
        }
    }

    /// Quantize a single vector as 2-stage coarse-to-fine `rotated INT4 anchor + rotated INT2 residual`.
    pub fn compress_two_stage(vec: &[f32], sign_seed: u64) -> Self {
        let mut store = Self::new(vec, true, sign_seed);
        store.push_residual(vec);
        store
    }

    /// Encode `target` in the Walsh-Hadamard rotated domain as a 2-bit INT2 least-squares residual
    /// against the dequantized rotated anchor and append it, returning its slot index.
    pub fn push_residual(&mut self, target: &[f32]) -> usize {
        assert_eq!(target.len(), self.dim);
        let mut target_rot = target.to_vec();
        apply_rademacher_signs(&mut target_rot, self.sign_seed);
        fwht_inplace(&mut target_rot);

        let mut anchor_rot = vec![0.0f32; self.dim];
        self.anchor.dequantize_into(&mut anchor_rot);

        for i in 0..self.dim {
            target_rot[i] -= anchor_rot[i];
        }

        let packed = pack_int2_residual_ls(&target_rot);
        let idx = self.residuals.len();
        self.residuals.push(packed);
        idx
    }

    /// Reconstruct the dequantized anchor back into the original coordinate space (`diag(s) * H`).
    pub fn reconstruct_anchor(&self, out: &mut [f32]) {
        assert_eq!(out.len(), self.dim);
        self.anchor.dequantize_into(out);
        fwht_inplace(out);
        apply_rademacher_signs(out, self.sign_seed);
    }

    /// Reconstruct residual slot `slot_idx` (`diag(s) * H(anchor_rot + unpack_int2(res))`) into `out`.
    pub fn reconstruct_slot(&self, slot_idx: usize, out: &mut [f32]) {
        assert_eq!(out.len(), self.dim);
        let res_entry = &self.residuals[slot_idx];
        let mut r_hat = vec![0.0f32; self.dim];
        unpack_int2_residual(res_entry, &mut r_hat);

        self.anchor.dequantize_into(out);
        for i in 0..self.dim {
            out[i] += r_hat[i];
        }
        fwht_inplace(out);
        apply_rademacher_signs(out, self.sign_seed);
    }

    #[inline]
    pub fn dim(&self) -> usize {
        self.dim
    }

    #[inline]
    pub fn num_residuals(&self) -> usize {
        self.residuals.len()
    }

    /// Total compressed payload bytes (anchor + all rotated 2-bit residual slots).
    pub fn bytes_used(&self) -> usize {
        let res_bytes: usize = self
            .residuals
            .iter()
            .map(|r| 4 + r.packed.len())
            .sum();
        self.anchor.nbytes() + res_bytes
    }

    /// Equivalent uncompressed FP32 bytes for `num_vectors` logical vectors represented by this block.
    /// For a shared anchor + `M` residuals representing `M + 1` vectors, pass `M + 1`;
    /// for 2-stage compression of 1 vector, pass `1`.
    pub fn memory_savings_ratio(&self, logical_vectors: usize) -> f64 {
        let fp32_bytes = logical_vectors * self.dim * 4;
        if fp32_bytes == 0 {
            return 0.0;
        }
        1.0 - (self.bytes_used() as f64) / (fp32_bytes as f64)
    }
}

// ============================================================================
// 8. Verified AVX2+FMA RMSNorm, SwiGLU, Softmax, and FP32 MatVec8
// ============================================================================

/// Fast AVX2 RMSNorm: `out[i] = x[i] * weight[i] / sqrt(mean(x^2) + eps)`.
pub fn rmsnorm_into(x: &[f32], weight: &[f32], eps: f32, out: &mut [f32]) {
    assert_eq!(x.len(), weight.len());
    assert_eq!(x.len(), out.len());
    if x.is_empty() {
        return;
    }

    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            unsafe {
                rmsnorm_into_avx2(x, weight, eps, out);
            }
            return;
        }
    }

    let mut sum_sq = 0.0f64;
    for &v in x {
        let vf = v as f64;
        sum_sq += vf * vf;
    }
    let inv_rms = (1.0f64 / (sum_sq / (x.len() as f64) + eps as f64).sqrt()) as f32;
    for i in 0..x.len() {
        out[i] = x[i] * inv_rms * weight[i];
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn rmsnorm_into_avx2(x: &[f32], weight: &[f32], eps: f32, out: &mut [f32]) {
    let n = x.len();
    let x_ptr = x.as_ptr();
    let w_ptr = weight.as_ptr();
    let o_ptr = out.as_mut_ptr();

    let mut s0 = _mm256_setzero_ps();
    let mut s1 = _mm256_setzero_ps();
    let mut s2 = _mm256_setzero_ps();
    let mut s3 = _mm256_setzero_ps();

    let mut i = 0usize;
    while i + 32 <= n {
        let v0 = _mm256_loadu_ps(x_ptr.add(i));
        let v1 = _mm256_loadu_ps(x_ptr.add(i + 8));
        let v2 = _mm256_loadu_ps(x_ptr.add(i + 16));
        let v3 = _mm256_loadu_ps(x_ptr.add(i + 24));
        s0 = _mm256_fmadd_ps(v0, v0, s0);
        s1 = _mm256_fmadd_ps(v1, v1, s1);
        s2 = _mm256_fmadd_ps(v2, v2, s2);
        s3 = _mm256_fmadd_ps(v3, v3, s3);
        i += 32;
    }
    while i + 8 <= n {
        let v0 = _mm256_loadu_ps(x_ptr.add(i));
        s0 = _mm256_fmadd_ps(v0, v0, s0);
        i += 8;
    }

    let mut sum_sq = hsum_ps_f64_avx2(_mm256_add_ps(_mm256_add_ps(s0, s1), _mm256_add_ps(s2, s3)));
    while i < n {
        let v = *x_ptr.add(i) as f64;
        sum_sq += v * v;
        i += 1;
    }

    let inv_rms = (1.0f64 / (sum_sq / (n as f64) + eps as f64).sqrt()) as f32;
    let v_inv = _mm256_set1_ps(inv_rms);

    let mut j = 0usize;
    while j + 32 <= n {
        let x0 = _mm256_loadu_ps(x_ptr.add(j));
        let x1 = _mm256_loadu_ps(x_ptr.add(j + 8));
        let x2 = _mm256_loadu_ps(x_ptr.add(j + 16));
        let x3 = _mm256_loadu_ps(x_ptr.add(j + 24));
        let w0 = _mm256_loadu_ps(w_ptr.add(j));
        let w1 = _mm256_loadu_ps(w_ptr.add(j + 8));
        let w2 = _mm256_loadu_ps(w_ptr.add(j + 16));
        let w3 = _mm256_loadu_ps(w_ptr.add(j + 24));
        _mm256_storeu_ps(o_ptr.add(j), _mm256_mul_ps(_mm256_mul_ps(x0, v_inv), w0));
        _mm256_storeu_ps(
            o_ptr.add(j + 8),
            _mm256_mul_ps(_mm256_mul_ps(x1, v_inv), w1),
        );
        _mm256_storeu_ps(
            o_ptr.add(j + 16),
            _mm256_mul_ps(_mm256_mul_ps(x2, v_inv), w2),
        );
        _mm256_storeu_ps(
            o_ptr.add(j + 24),
            _mm256_mul_ps(_mm256_mul_ps(x3, v_inv), w3),
        );
        j += 32;
    }
    while j + 8 <= n {
        let x0 = _mm256_loadu_ps(x_ptr.add(j));
        let w0 = _mm256_loadu_ps(w_ptr.add(j));
        _mm256_storeu_ps(o_ptr.add(j), _mm256_mul_ps(_mm256_mul_ps(x0, v_inv), w0));
        j += 8;
    }
    while j < n {
        *o_ptr.add(j) = (*x_ptr.add(j)) * inv_rms * (*w_ptr.add(j));
        j += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
#[inline]
unsafe fn exp_f32_avx2(x: __m256) -> __m256 {
    let x_clamped = _mm256_max_ps(
        _mm256_set1_ps(-87.336544f32),
        _mm256_min_ps(_mm256_set1_ps(88.0f32), x),
    );
    let log2e = _mm256_set1_ps(1.4426950408889634f32);
    let ln2_hi = _mm256_set1_ps(0.693359375f32);
    let ln2_lo = _mm256_set1_ps(-2.12194440e-4f32);

    let n_f = _mm256_round_ps(
        _mm256_mul_ps(x_clamped, log2e),
        _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC,
    );
    let r = _mm256_fnmadd_ps(n_f, ln2_lo, _mm256_fnmadd_ps(n_f, ln2_hi, x_clamped));

    let mut p = _mm256_set1_ps(1.3888889e-3f32);
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(8.333333e-3f32));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(4.1666668e-2f32));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.6666667e-1f32));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(0.5f32));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f32));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f32));

    let n_i = _mm256_cvtps_epi32(n_f);
    let exp_bits = _mm256_slli_epi32(_mm256_add_epi32(n_i, _mm256_set1_epi32(127)), 23);
    let pow2n = _mm256_castsi256_ps(exp_bits);
    _mm256_mul_ps(p, pow2n)
}

/// Fast AVX2 fused SwiGLU elementwise activation: `out[i] = silu(gate[i]) * up[i]`.
pub fn silu_mul_into(gate: &[f32], up: &[f32], out: &mut [f32]) {
    assert_eq!(gate.len(), up.len());
    assert_eq!(gate.len(), out.len());
    if gate.is_empty() {
        return;
    }

    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            unsafe {
                silu_mul_into_avx2(gate, up, out);
            }
            return;
        }
    }

    for i in 0..gate.len() {
        let g = gate[i];
        let sig = 1.0f32 / (1.0f32 + (-g).exp());
        out[i] = (g * sig) * up[i];
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn silu_mul_into_avx2(gate: &[f32], up: &[f32], out: &mut [f32]) {
    let n = gate.len();
    let g_ptr = gate.as_ptr();
    let u_ptr = up.as_ptr();
    let o_ptr = out.as_mut_ptr();
    let ones = _mm256_set1_ps(1.0f32);
    let neg_zero = _mm256_set1_ps(-0.0f32);

    let mut i = 0usize;
    while i + 8 <= n {
        let g = _mm256_loadu_ps(g_ptr.add(i));
        let u = _mm256_loadu_ps(u_ptr.add(i));
        let neg_g = _mm256_xor_ps(g, neg_zero);
        let denom = _mm256_add_ps(ones, exp_f32_avx2(neg_g));
        let res = _mm256_mul_ps(_mm256_div_ps(g, denom), u);
        _mm256_storeu_ps(o_ptr.add(i), res);
        i += 8;
    }

    while i < n {
        let g = *g_ptr.add(i);
        let u = *u_ptr.add(i);
        let denom = 1.0f32 + (-g).exp();
        *o_ptr.add(i) = (g / denom) * u;
        i += 1;
    }
}

/// Fast numerically stable AVX2 in-place softmax.
pub fn softmax_inplace(x: &mut [f32]) {
    if x.is_empty() {
        return;
    }

    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            unsafe {
                softmax_inplace_avx2(x);
            }
            return;
        }
    }

    let mut max_v = f32::NEG_INFINITY;
    for &v in x.iter() {
        if v > max_v {
            max_v = v;
        }
    }
    let mut sum = 0.0f64;
    for v in x.iter_mut() {
        let e = (*v - max_v).exp();
        *v = e;
        sum += e as f64;
    }
    let inv_sum = (1.0f64 / sum) as f32;
    for v in x.iter_mut() {
        *v *= inv_sum;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn softmax_inplace_avx2(x: &mut [f32]) {
    let n = x.len();
    let ptr = x.as_mut_ptr();

    let mut vmax = _mm256_set1_ps(f32::NEG_INFINITY);
    let mut i = 0usize;
    while i + 8 <= n {
        vmax = _mm256_max_ps(vmax, _mm256_loadu_ps(ptr.add(i)));
        i += 8;
    }
    let mut max_v = hmax_ps_avx2(vmax);
    while i < n {
        let v = *ptr.add(i);
        if v > max_v {
            max_v = v;
        }
        i += 1;
    }

    let v_max = _mm256_set1_ps(max_v);
    let mut vsum = _mm256_setzero_ps();
    let mut j = 0usize;
    while j + 8 <= n {
        let shifted = _mm256_sub_ps(_mm256_loadu_ps(ptr.add(j)), v_max);
        let e = exp_f32_avx2(shifted);
        _mm256_storeu_ps(ptr.add(j), e);
        vsum = _mm256_add_ps(vsum, e);
        j += 8;
    }
    let mut sum = hsum_ps_f64_avx2(vsum);
    while j < n {
        let e = (*ptr.add(j) - max_v).exp();
        *ptr.add(j) = e;
        sum += e as f64;
        j += 1;
    }

    let inv_sum = (1.0f64 / sum) as f32;
    let v_inv = _mm256_set1_ps(inv_sum);
    let mut k = 0usize;
    while k + 8 <= n {
        let v = _mm256_mul_ps(_mm256_loadu_ps(ptr.add(k)), v_inv);
        _mm256_storeu_ps(ptr.add(k), v);
        k += 8;
    }
    while k < n {
        *ptr.add(k) *= inv_sum;
        k += 1;
    }
}

/// Fast AVX2+FMA FP32 dot product.
#[inline]
pub fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            return unsafe { dot_f32_avx2(a, b) };
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("neon") {
            return unsafe { dot_f32_neon(a, b) };
        }
    }
    let mut s = 0.0f32;
    for (&x, &y) in a.iter().zip(b.iter()) {
        s += x * y;
    }
    s
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn dot_f32_neon(a: &[f32], b: &[f32]) -> f32 {
    use std::arch::aarch64::*;
    let n = a.len();
    let ap = a.as_ptr();
    let bp = b.as_ptr();
    let mut acc = vdupq_n_f32(0.0);
    let mut i = 0usize;
    while i + 4 <= n {
        let va = vld1q_f32(ap.add(i));
        let vb = vld1q_f32(bp.add(i));
        acc = vfmaq_f32(acc, va, vb);
        i += 4;
    }
    let mut sum = vaddvq_f32(acc);
    while i < n {
        sum += (*ap.add(i)) * (*bp.add(i));
        i += 1;
    }
    sum
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn dot_f32_avx2(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len();
    let ap = a.as_ptr();
    let bp = b.as_ptr();
    let mut s0 = _mm256_setzero_ps();
    let mut s1 = _mm256_setzero_ps();
    let mut i = 0usize;
    while i + 16 <= n {
        s0 = _mm256_fmadd_ps(_mm256_loadu_ps(ap.add(i)), _mm256_loadu_ps(bp.add(i)), s0);
        s1 = _mm256_fmadd_ps(
            _mm256_loadu_ps(ap.add(i + 8)),
            _mm256_loadu_ps(bp.add(i + 8)),
            s1,
        );
        i += 16;
    }
    while i + 8 <= n {
        s0 = _mm256_fmadd_ps(_mm256_loadu_ps(ap.add(i)), _mm256_loadu_ps(bp.add(i)), s0);
        i += 8;
    }
    let mut sum = hsum_ps_avx2(_mm256_add_ps(s0, s1));
    while i < n {
        sum += (*ap.add(i)) * (*bp.add(i));
        i += 1;
    }
    sum
}

/// Lifted 8-lane AVX2+FMA FP32 matrix-vector kernel (`[rows, cols] x 8` vectors).
/// Streams each matrix row once into all 8 output lane accumulators.
pub fn matvec8_f32(
    weight: &[f32],
    rows: usize,
    cols: usize,
    xs: [&[f32]; 8],
    outs: &mut [&mut [f32]; 8],
) {
    assert_eq!(weight.len(), rows * cols);
    for l in 0..8 {
        assert_eq!(xs[l].len(), cols);
        assert_eq!(outs[l].len(), rows);
    }
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            unsafe {
                matvec8_f32_avx2(weight, rows, cols, xs, outs);
            }
            return;
        }
    }
    for r in 0..rows {
        let row = &weight[r * cols..(r + 1) * cols];
        for l in 0..8 {
            outs[l][r] = dot_f32(row, xs[l]);
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn matvec8_f32_avx2(
    weight: &[f32],
    rows: usize,
    cols: usize,
    xs: [&[f32]; 8],
    outs: &mut [&mut [f32]; 8],
) {
    let w_base = weight.as_ptr();
    let x0 = xs[0].as_ptr();
    let x1 = xs[1].as_ptr();
    let x2 = xs[2].as_ptr();
    let x3 = xs[3].as_ptr();
    let x4 = xs[4].as_ptr();
    let x5 = xs[5].as_ptr();
    let x6 = xs[6].as_ptr();
    let x7 = xs[7].as_ptr();

    let o0 = outs[0].as_mut_ptr();
    let o1 = outs[1].as_mut_ptr();
    let o2 = outs[2].as_mut_ptr();
    let o3 = outs[3].as_mut_ptr();
    let o4 = outs[4].as_mut_ptr();
    let o5 = outs[5].as_mut_ptr();
    let o6 = outs[6].as_mut_ptr();
    let o7 = outs[7].as_mut_ptr();

    for r in 0..rows {
        let wp = w_base.add(r * cols);
        let mut a0 = _mm256_setzero_ps();
        let mut a1 = _mm256_setzero_ps();
        let mut a2 = _mm256_setzero_ps();
        let mut a3 = _mm256_setzero_ps();
        let mut a4 = _mm256_setzero_ps();
        let mut a5 = _mm256_setzero_ps();
        let mut a6 = _mm256_setzero_ps();
        let mut a7 = _mm256_setzero_ps();

        let mut i = 0usize;
        while i + 8 <= cols {
            let w = _mm256_loadu_ps(wp.add(i));
            a0 = _mm256_fmadd_ps(w, _mm256_loadu_ps(x0.add(i)), a0);
            a1 = _mm256_fmadd_ps(w, _mm256_loadu_ps(x1.add(i)), a1);
            a2 = _mm256_fmadd_ps(w, _mm256_loadu_ps(x2.add(i)), a2);
            a3 = _mm256_fmadd_ps(w, _mm256_loadu_ps(x3.add(i)), a3);
            a4 = _mm256_fmadd_ps(w, _mm256_loadu_ps(x4.add(i)), a4);
            a5 = _mm256_fmadd_ps(w, _mm256_loadu_ps(x5.add(i)), a5);
            a6 = _mm256_fmadd_ps(w, _mm256_loadu_ps(x6.add(i)), a6);
            a7 = _mm256_fmadd_ps(w, _mm256_loadu_ps(x7.add(i)), a7);
            i += 8;
        }

        let mut s0 = hsum_ps_avx2(a0);
        let mut s1 = hsum_ps_avx2(a1);
        let mut s2 = hsum_ps_avx2(a2);
        let mut s3 = hsum_ps_avx2(a3);
        let mut s4 = hsum_ps_avx2(a4);
        let mut s5 = hsum_ps_avx2(a5);
        let mut s6 = hsum_ps_avx2(a6);
        let mut s7 = hsum_ps_avx2(a7);

        while i < cols {
            let w = *wp.add(i);
            s0 += w * *x0.add(i);
            s1 += w * *x1.add(i);
            s2 += w * *x2.add(i);
            s3 += w * *x3.add(i);
            s4 += w * *x4.add(i);
            s5 += w * *x5.add(i);
            s6 += w * *x6.add(i);
            s7 += w * *x7.add(i);
            i += 1;
        }

        *o0.add(r) = s0;
        *o1.add(r) = s1;
        *o2.add(r) = s2;
        *o3.add(r) = s3;
        *o4.add(r) = s4;
        *o5.add(r) = s5;
        *o6.add(r) = s6;
        *o7.add(r) = s7;
    }
}


// ============================================================================
// 8b. DTR-1% (Salient-1% Dual-Trit Residual) Pure Add/Sub AVX2 Patch
// ============================================================================

/// Salient-1% Dual-Trit Residual (`DTR-1%`) patch attached to a ternary projection.
///
/// Stores a second pure-ternary plane `q2 in {-1, 0, +1}` strictly on the top ~1%
/// Hessian-salient columns with per-row L2-optimal residual scales `s2_scales`.
/// Executed with pure branchless AVX2 add/sub masks (zero inner-loop FP multiplies).
#[derive(Clone, Debug, PartialEq)]
pub struct DtrResidualPatch {
    pub rows: usize,
    pub in_cols: usize,
    pub salient_cols: Vec<usize>,
    /// Row-major `[rows, salient_cols.len()]`, strictly in `{-1, 0, +1}`.
    pub q2_trits: Vec<i8>,
    /// Per-row residual scale `[rows]`.
    pub s2_scales: Vec<f32>,
}

impl DtrResidualPatch {
    /// Construct and validate a `DtrResidualPatch` from explicit components.
    pub fn from_parts(
        rows: usize,
        in_cols: usize,
        salient_cols: Vec<usize>,
        q2_trits: Vec<i8>,
        s2_scales: Vec<f32>,
    ) -> Result<Self, String> {
        if rows == 0 || in_cols == 0 {
            return Err("DtrResidualPatch: rows and in_cols must be > 0".to_string());
        }
        if salient_cols.is_empty() {
            return Err("DtrResidualPatch: salient_cols must be non-empty".to_string());
        }
        for &c in &salient_cols {
            if c >= in_cols {
                return Err(format!(
                    "DtrResidualPatch: salient col {} out of range for in_cols={}",
                    c, in_cols
                ));
            }
        }
        let expected_q2 = rows * salient_cols.len();
        if q2_trits.len() != expected_q2 {
            return Err(format!(
                "DtrResidualPatch: q2_trits len {} != rows * n_sal ({})",
                q2_trits.len(),
                expected_q2
            ));
        }
        if s2_scales.len() != rows {
            return Err(format!(
                "DtrResidualPatch: s2_scales len {} != rows ({})",
                s2_scales.len(),
                rows
            ));
        }
        let mut clean_q2 = q2_trits;
        for q in clean_q2.iter_mut() {
            if *q < -1 {
                *q = -1;
            } else if *q > 1 {
                *q = 1;
            }
        }
        Ok(Self {
            rows,
            in_cols,
            salient_cols,
            q2_trits: clean_q2,
            s2_scales,
        })
    }

    /// Quantize an FP32 weight matrix `[rows, cols]` into a base `PackedBitcos` plane
    /// plus a `DTR-1%` dual-trit residual patch on the top Hessian-salient columns
    /// using 3-step closed-form L2-optimal alternating scale refinement.
    pub fn quantize_from_f32(
        w_fp32: &[f32],
        rows: usize,
        cols: usize,
        hessian_diag: Option<&[f32]>,
        salient_fraction: f32,
        align_cols: usize,
    ) -> (PackedBitcos, Self) {
        assert!(
            rows > 0 && cols > 0 && cols % BITCOS_BLOCK_WEIGHTS == 0,
            "DtrResidualPatch::quantize_from_f32: cols ({}) must be a positive multiple of 128",
            cols
        );
        assert_eq!(w_fp32.len(), rows * cols);
        if let Some(h) = hessian_diag {
            assert_eq!(h.len(), cols);
        }

        // Stage 1: strict FP32 per-row absmean ternarization
        let mut s1 = vec![0.0f32; rows];
        let mut q1 = vec![0i8; rows * cols];
        let mut residual = vec![0.0f32; rows * cols];
        let mut col_err = vec![0.0f64; cols];

        for r in 0..rows {
            let row_off = r * cols;
            let mut sum_abs = 0.0f64;
            for c in 0..cols {
                sum_abs += (w_fp32[row_off + c] as f64).abs();
            }
            let scale = ((sum_abs / (cols as f64)) as f32).max(1e-8);
            s1[r] = scale;
            let inv_scale = 1.0f32 / scale;
            for c in 0..cols {
                let w = w_fp32[row_off + c];
                let q = quant_ternary_i8(w * inv_scale);
                q1[row_off + c] = q;
                let res = w - (q as f32) * scale;
                residual[row_off + c] = res;
                let rf = res as f64;
                col_err[c] += rf * rf;
            }
        }

        let base_bitcos = PackedBitcos::pack_from_trits(&q1, rows, cols, &s1);

        // Select top salient columns weighted by diagonal activation Hessian (or residual energy)
        let inv_rows = 1.0f64 / (rows as f64);
        let mut importance: Vec<(usize, f64)> = Vec::with_capacity(cols);
        for c in 0..cols {
            let mut imp = col_err[c] * inv_rows;
            if let Some(h) = hessian_diag {
                imp *= (h[c].max(1e-8)) as f64;
            }
            importance.push((c, imp));
        }
        importance.sort_by(|a, b| {
            b.1.partial_cmp(&a.1)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.0.cmp(&b.0))
        });

        let align = align_cols.max(1);
        let raw_sal = ((cols as f64) * (salient_fraction.max(0.0) as f64) / (align as f64)).ceil()
            as usize
            * align;
        let n_sal = raw_sal.max(align).min(cols);
        let mut salient_cols: Vec<usize> = importance[..n_sal].iter().map(|&(c, _)| c).collect();
        salient_cols.sort_unstable();

        // Stage 2: 3-step closed-form L2-optimal alternating scale refinement on salient columns
        let mut q2_trits = vec![0i8; rows * n_sal];
        let mut s2_scales = vec![0.0f32; rows];
        let mut res_row = vec![0.0f32; n_sal];

        for r in 0..rows {
            let row_off = r * cols;
            let mut sum_sq = 0.0f64;
            for (j, &c) in salient_cols.iter().enumerate() {
                let rv = residual[row_off + c];
                res_row[j] = rv;
                sum_sq += (rv as f64) * (rv as f64);
            }
            let mut s2 = ((sum_sq / (n_sal as f64)).sqrt() as f32).max(1e-8);
            let q_dst = &mut q2_trits[r * n_sal..(r + 1) * n_sal];
            for _ in 0..3 {
                let inv_s2 = 1.0f32 / s2;
                let mut num = 0.0f64;
                let mut den = 0.0f64;
                for j in 0..n_sal {
                    let q = quant_ternary_i8(res_row[j] * inv_s2);
                    q_dst[j] = q;
                    let qf = q as f64;
                    num += (res_row[j] as f64) * qf;
                    den += qf * qf;
                }
                let s2_opt = (num / den.max(1.0)) as f32;
                if s2_opt > 1e-8 {
                    s2 = s2_opt;
                }
            }
            s2_scales[r] = s2;
        }

        let patch = Self {
            rows,
            in_cols: cols,
            salient_cols,
            q2_trits,
            s2_scales,
        };
        (base_bitcos, patch)
    }

    #[inline]
    pub fn num_salient_cols(&self) -> usize {
        self.salient_cols.len()
    }

    /// Pack pure `{-1, 0, +1}` DTR residual trits into 128-column-padded `I2_S` (`scale = 1.0`),
    /// matching Python `export_pfrt_v2.py` (`pure_trits: true`, `logical_shape: [rows, n_sal]`)
    /// bit-for-bit and avoiding the 16x F32 bloat on disk.
    pub fn to_i2s_padded(&self) -> PackedI2S {
        let n_sal = self.salient_cols.len();
        let padded_cols = ((n_sal + I2S_BLOCK_WEIGHTS - 1) / I2S_BLOCK_WEIGHTS) * I2S_BLOCK_WEIGHTS;
        let padded_cols = padded_cols.max(I2S_BLOCK_WEIGHTS);
        let mut padded_trits = vec![0i8; self.rows * padded_cols];
        for r in 0..self.rows {
            let src = &self.q2_trits[r * n_sal..(r + 1) * n_sal];
            let dst = &mut padded_trits[r * padded_cols..r * padded_cols + n_sal];
            dst.copy_from_slice(src);
        }
        PackedI2S::pack_ternary(&padded_trits, self.rows, padded_cols, 1.0)
    }

    /// Extra storage overhead in bits per weight over the base `[rows, in_cols]` matrix.
    pub fn extra_bpw(&self) -> f64 {
        let sal = self.salient_cols.len() as f64;
        let rows = self.rows as f64;
        let extra_bits = rows * sal * 2.0 + rows * 32.0 + sal * 16.0;
        extra_bits / ((self.rows * self.in_cols) as f64)
    }

    /// Add dequantized `DTR-1%` residual `q2 * s2` into a row-major FP32 matrix `[rows, in_cols]`.
    pub fn dequantize_add_to(&self, w_hat: &mut [f32]) {
        assert_eq!(w_hat.len(), self.rows * self.in_cols);
        let n_sal = self.salient_cols.len();
        for r in 0..self.rows {
            let s2 = self.s2_scales[r];
            let q_row = &self.q2_trits[r * n_sal..(r + 1) * n_sal];
            let dst = &mut w_hat[r * self.in_cols..(r + 1) * self.in_cols];
            for (j, &c) in self.salient_cols.iter().enumerate() {
                dst[c] += (q_row[j] as f32) * s2;
            }
        }
    }

    /// Pure add/sub ternary residual accumulation: `y += (q2 @ x[salient_cols]) * s2_scales`.
    pub fn add_dtr_residual_into(&self, x: &[f32], y: &mut [f32]) {
        self.add_dtr_residual_transformed_into(x, None, None, None, y);
    }

    /// Pure add/sub ternary residual accumulation with optional `SC-CBB` input/output sign flips
    /// and `LP-DST` diagonal output gain (matching `ApexLinear::matvec` linearly).
    pub fn add_dtr_residual_transformed_into(
        &self,
        x: &[f32],
        in_triple: Option<&ScCbbTriple<'_>>,
        out_triple: Option<&ScCbbTriple<'_>>,
        lp_dst_gain: Option<&[f32]>,
        y: &mut [f32],
    ) {
        assert_eq!(x.len(), self.in_cols);
        assert_eq!(y.len(), self.rows);
        let n_sal = self.salient_cols.len();
        let mut x_sal = vec![0.0f32; n_sal];
        if let Some(t_in) = in_triple {
            for (j, &c) in self.salient_cols.iter().enumerate() {
                x_sal[j] = x[c] * t_in.sign_at(c);
            }
        } else {
            for (j, &c) in self.salient_cols.iter().enumerate() {
                x_sal[j] = x[c];
            }
        }

        for r in 0..self.rows {
            let q_row = &self.q2_trits[r * n_sal..(r + 1) * n_sal];
            let acc = dtr_dot_addsub(q_row, &x_sal);
            let mut delta = acc * self.s2_scales[r];
            if let Some(t_out) = out_triple {
                delta *= t_out.sign_at(r);
            }
            if let Some(gain) = lp_dst_gain {
                delta *= gain[r];
            }
            y[r] += delta;
        }
    }

    /// 8-lane weight-reusing `DTR-1%` residual accumulation preserving literal `0.00e0` parity
    /// with 8 sequential calls to `add_dtr_residual_transformed_into`.
    #[allow(clippy::too_many_arguments)]
    pub fn add_dtr_residual_batch8_transformed_into(
        &self,
        xs: [&[f32]; 8],
        in_bank: Option<&ScCbbBank>,
        in_phases: [usize; 8],
        out_bank: Option<&ScCbbBank>,
        out_phases: [usize; 8],
        lp_dst_gains: Option<[&[f32]; 8]>,
        ys: [&mut [f32]; 8],
    ) {
        let n_sal = self.salient_cols.len();
        let mut x_sal_lanes: [Vec<f32>; 8] = [
            vec![0.0f32; n_sal],
            vec![0.0f32; n_sal],
            vec![0.0f32; n_sal],
            vec![0.0f32; n_sal],
            vec![0.0f32; n_sal],
            vec![0.0f32; n_sal],
            vec![0.0f32; n_sal],
            vec![0.0f32; n_sal],
        ];
        for lane in 0..8 {
            assert_eq!(xs[lane].len(), self.in_cols);
            assert_eq!(ys[lane].len(), self.rows);
            if let Some(bank) = in_bank {
                let t_in = bank.triple_for_phase(in_phases[lane]);
                for (j, &c) in self.salient_cols.iter().enumerate() {
                    x_sal_lanes[lane][j] = xs[lane][c] * t_in.sign_at(c);
                }
            } else {
                for (j, &c) in self.salient_cols.iter().enumerate() {
                    x_sal_lanes[lane][j] = xs[lane][c];
                }
            }
        }

        let out_triples: Option<[ScCbbTriple<'_>; 8]> = out_bank.map(|b| {
            [
                b.triple_for_phase(out_phases[0]),
                b.triple_for_phase(out_phases[1]),
                b.triple_for_phase(out_phases[2]),
                b.triple_for_phase(out_phases[3]),
                b.triple_for_phase(out_phases[4]),
                b.triple_for_phase(out_phases[5]),
                b.triple_for_phase(out_phases[6]),
                b.triple_for_phase(out_phases[7]),
            ]
        });

        for r in 0..self.rows {
            let q_row = &self.q2_trits[r * n_sal..(r + 1) * n_sal];
            let s2 = self.s2_scales[r];
            for lane in 0..8 {
                let acc = dtr_dot_addsub(q_row, &x_sal_lanes[lane]);
                let mut delta = acc * s2;
                if let Some(ref ts) = out_triples {
                    delta *= ts[lane].sign_at(r);
                }
                if let Some(ref gs) = lp_dst_gains {
                    delta *= gs[lane][r];
                }
                ys[lane][r] += delta;
            }
        }
    }
}

#[inline]
fn dtr_dot_addsub_scalar(q_row: &[i8], x_sal: &[f32]) -> f32 {
    let mut sum = 0.0f32;
    for j in 0..x_sal.len() {
        let q = q_row[j];
        let xv = x_sal[j];
        if q > 0 {
            sum += xv;
        } else if q < 0 {
            sum -= xv;
        }
    }
    sum
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn dtr_dot_addsub_avx2(q_row: &[i8], x_sal: &[f32]) -> f32 {
    let n = x_sal.len();
    let qp = q_row.as_ptr();
    let xp = x_sal.as_ptr();
    let zero_i = _mm256_setzero_si256();
    let mut acc = _mm256_setzero_ps();
    let mut j = 0usize;
    while j + 8 <= n {
        let q8 = _mm_loadl_epi64(qp.add(j) as *const __m128i);
        let q32 = _mm256_cvtepi8_epi32(q8);
        let xv = _mm256_loadu_ps(xp.add(j));
        let pos_mask = _mm256_castsi256_ps(_mm256_cmpgt_epi32(q32, zero_i));
        let neg_mask = _mm256_castsi256_ps(_mm256_cmpgt_epi32(zero_i, q32));
        acc = _mm256_add_ps(acc, _mm256_and_ps(xv, pos_mask));
        acc = _mm256_sub_ps(acc, _mm256_and_ps(xv, neg_mask));
        j += 8;
    }
    let mut sum = hsum_ps_avx2(acc);
    while j < n {
        let q = *qp.add(j);
        let xv = *xp.add(j);
        if q > 0 {
            sum += xv;
        } else if q < 0 {
            sum -= xv;
        }
        j += 1;
    }
    sum
}

#[inline]
fn dtr_dot_addsub(q_row: &[i8], x_sal: &[f32]) -> f32 {
    debug_assert_eq!(q_row.len(), x_sal.len());
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") {
            return unsafe { dtr_dot_addsub_avx2(q_row, x_sal) };
        }
    }
    dtr_dot_addsub_scalar(q_row, x_sal)
}

// ============================================================================
// 8b. Portable Scalar Fallback Reference Entrypoints (Zero-ISA Parity & Verification)
// ============================================================================

/// Portable scalar activation quantizer with optional `SC-CBB` sign scatter.
pub fn quantize_act_i8_scalar_portable(
    x: &[f32],
    triple: Option<&ScCbbTriple<'_>>,
    out_q: &mut [i8],
) -> QuantizedActStats {
    assert_eq!(x.len(), out_q.len());
    if x.is_empty() {
        return QuantizedActStats {
            scale: 0.0,
            y_sum: 0,
        };
    }
    quantize_act_i8_scalar(x, triple, out_q)
}

/// Portable scalar `SC-CBB` output sign flip.
pub fn apply_sccbb_sign_out_scalar_portable(out: &mut [f32], triple: &ScCbbTriple<'_>) {
    assert!(triple.dim >= out.len());
    for i in 0..out.len() {
        if triple.bit_at(i) == 1 {
            out[i] = -out[i];
        }
    }
}

/// Portable scalar `I2_S` matrix-vector product with optional `SC-CBB` input/output sign folding.
pub fn i2s_matvec_f32_scalar_portable(
    w: &PackedI2S,
    x: &[f32],
    in_triple: Option<&ScCbbTriple<'_>>,
    out_triple: Option<&ScCbbTriple<'_>>,
    out: &mut [f32],
) {
    assert_eq!(x.len(), w.cols());
    assert_eq!(out.len(), w.rows());
    let mut q_buf = vec![0i8; w.cols()];
    let stats = quantize_act_i8_scalar_portable(x, in_triple, &mut q_buf);
    let combined_scale = w.scale() * stats.scale;
    if combined_scale == 0.0 {
        for v in out.iter_mut() {
            *v = 0.0;
        }
    } else {
        i2s_matvec_scalar(w, &q_buf, combined_scale, stats.y_sum, out);
    }
    if let Some(t_out) = out_triple {
        apply_sccbb_sign_out_scalar_portable(out, t_out);
    }
}

/// Portable scalar `BITCOS` matrix-vector product with optional `SC-CBB` and `LP-DST`.
pub fn bitcos_matvec_scalar_portable(
    w: &PackedBitcos,
    x: &[f32],
    in_triple: Option<&ScCbbTriple<'_>>,
    out_triple: Option<&ScCbbTriple<'_>>,
    lp_dst_gain: Option<&[f32]>,
    out: &mut [f32],
) {
    assert_eq!(x.len(), w.cols());
    assert_eq!(out.len(), w.rows());
    let mut q_buf = vec![0i8; w.cols()];
    let stats = quantize_act_i8_scalar_portable(x, in_triple, &mut q_buf);
    if stats.scale == 0.0 {
        for v in out.iter_mut() {
            *v = 0.0;
        }
    } else {
        bitcos_matvec_scalar(w, &q_buf, stats.scale, out);
    }
    if let Some(t_out) = out_triple {
        apply_sccbb_sign_out_scalar_portable(out, t_out);
    }
    if let Some(gain) = lp_dst_gain {
        for (o, &g) in out.iter_mut().zip(gain.iter()) {
            *o *= g;
        }
    }
}

/// Portable scalar 8-lane `LoopFold-B8` (`I2_S` + optional `SC-CBB` + `row_ratios` + `LP-DST` + `DTR`).
#[allow(clippy::too_many_arguments)]
pub fn loopfold_b8_matvec_scalar_portable(
    w: &PackedI2S,
    xs: [&[f32]; 8],
    in_bank: Option<&ScCbbBank>,
    in_phases: [usize; 8],
    out_bank: Option<&ScCbbBank>,
    out_phases: [usize; 8],
    row_ratios: Option<&[f32]>,
    lp_dst_gains: Option<[&[f32]; 8]>,
    dtr: Option<&DtrResidualPatch>,
    outs: [&mut [f32]; 8],
) {
    let rows = w.rows();
    let cols = w.cols();
    let dtr_x_sal = dtr.map(|p| gather_dtr_x_sal_batch8(p, xs, in_bank, in_phases));
    let mut q_buf = vec![0i8; cols];
    for l in 0..8 {
        let t_in = in_bank.map(|b| b.triple_for_phase(in_phases[l]));
        let stats = quantize_act_i8_scalar_portable(xs[l], t_in.as_ref(), &mut q_buf);
        let combined = w.scale() * stats.scale;
        if combined == 0.0 {
            for v in outs[l].iter_mut() {
                *v = 0.0;
            }
        } else {
            i2s_matvec_scalar(w, &q_buf, combined, stats.y_sum, outs[l]);
        }
        let t_out = out_bank.map(|b| b.triple_for_phase(out_phases[l]));
        if let Some(ref t) = t_out {
            apply_sccbb_sign_out_scalar_portable(outs[l], t);
        }
        if let Some(rr) = row_ratios {
            for r in 0..rows {
                outs[l][r] *= rr[r];
            }
        }
        if let Some(gs) = lp_dst_gains {
            for r in 0..rows {
                outs[l][r] *= gs[l][r];
            }
        }
        if let (Some(p), Some(ref xs_sal)) = (dtr, &dtr_x_sal) {
            let n_sal = p.salient_cols.len();
            for r in 0..rows {
                let mut delta =
                    dtr_dot_addsub_scalar(&p.q2_trits[r * n_sal..(r + 1) * n_sal], &xs_sal[l])
                        * p.s2_scales[r];
                if let Some(ref t) = t_out {
                    delta *= t.sign_at(r);
                }
                if let Some(gs) = lp_dst_gains {
                    delta *= gs[l][r];
                }
                outs[l][r] += delta;
            }
        }
    }
}

/// Portable scalar 8-lane `BITCOS LoopFold-B8` (+ optional `SC-CBB` + `LP-DST` + `DTR`).
#[allow(clippy::too_many_arguments)]
pub fn bitcos_loopfold_b8_matvec_scalar_portable(
    w: &PackedBitcos,
    xs: [&[f32]; 8],
    in_bank: Option<&ScCbbBank>,
    in_phases: [usize; 8],
    out_bank: Option<&ScCbbBank>,
    out_phases: [usize; 8],
    lp_dst_gains: Option<[&[f32]; 8]>,
    dtr: Option<&DtrResidualPatch>,
    outs: [&mut [f32]; 8],
) {
    let rows = w.rows();
    let cols = w.cols();
    let dtr_x_sal = dtr.map(|p| gather_dtr_x_sal_batch8(p, xs, in_bank, in_phases));
    let mut q_buf = vec![0i8; cols];
    for l in 0..8 {
        let t_in = in_bank.map(|b| b.triple_for_phase(in_phases[l]));
        let stats = quantize_act_i8_scalar_portable(xs[l], t_in.as_ref(), &mut q_buf);
        if stats.scale == 0.0 {
            for v in outs[l].iter_mut() {
                *v = 0.0;
            }
        } else {
            bitcos_matvec_scalar(w, &q_buf, stats.scale, outs[l]);
        }
        let t_out = out_bank.map(|b| b.triple_for_phase(out_phases[l]));
        if let Some(ref t) = t_out {
            apply_sccbb_sign_out_scalar_portable(outs[l], t);
        }
        if let Some(gs) = lp_dst_gains {
            for r in 0..rows {
                outs[l][r] *= gs[l][r];
            }
        }
        if let (Some(p), Some(ref xs_sal)) = (dtr, &dtr_x_sal) {
            let n_sal = p.salient_cols.len();
            for r in 0..rows {
                let mut delta =
                    dtr_dot_addsub_scalar(&p.q2_trits[r * n_sal..(r + 1) * n_sal], &xs_sal[l])
                        * p.s2_scales[r];
                if let Some(ref t) = t_out {
                    delta *= t.sign_at(r);
                }
                if let Some(gs) = lp_dst_gains {
                    delta *= gs[l][r];
                }
                outs[l][r] += delta;
            }
        }
    }
}

// ============================================================================
// 9. Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    struct TestRng(u64);

    impl TestRng {
        fn new(seed: u64) -> Self {
            Self(seed)
        }

        fn next_u64(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        }

        fn next_f32(&mut self) -> f32 {
            let u = (self.next_u64() >> 40) as f32 / ((1u32 << 24) as f32);
            u * 2.0 - 1.0
        }

        fn next_ternary_sparse(&mut self, zero_pct: u64) -> i8 {
            let v = self.next_u64() % 100;
            if v < zero_pct {
                0
            } else if (self.next_u64() & 1) == 0 {
                -1
            } else {
                1
            }
        }
    }

    fn rel_l2_f64(actual: &[f32], reference: &[f64]) -> f64 {
        assert_eq!(actual.len(), reference.len());
        let mut diff_sq = 0.0f64;
        let mut ref_sq = 0.0f64;
        for (&a, &r) in actual.iter().zip(reference.iter()) {
            let d = (a as f64) - r;
            diff_sq += d * d;
            ref_sq += r * r;
        }
        diff_sq.sqrt() / ref_sq.sqrt().max(1e-12)
    }

    #[test]
    fn test_sccbb_1140_phases_and_quantize_parity() {
        let bank = ScCbbBank::deterministic_rademacher(20, 256, 0xCAFE_BABE);
        assert_eq!(bank.n_atoms(), 20);
        assert_eq!(bank.dim(), 256);
        assert_eq!(bank.num_virtual_phases(), 1140);

        let mut seen = std::collections::HashSet::new();
        for p in 0..1140 {
            let t = bank.triple_for_phase(p);
            assert!(t.indices.0 < t.indices.1 && t.indices.1 < t.indices.2);
            assert!(seen.insert(t.indices));
        }

        let mut rng = TestRng::new(0xDEAD_BEEF);
        for &len in &[17usize, 32, 63, 128, 256] {
            let x: Vec<f32> = (0..len).map(|_| rng.next_f32() * 3.5).collect();
            let triple = bank.triple_for_phase(len * 3);
            let mut q_avx = vec![0i8; len];
            let mut q_ref = vec![0i8; len];

            let s_avx = quantize_act_i8_avx2(&x, Some(&triple), &mut q_avx);
            let s_ref = quantize_act_i8_scalar(&x, Some(&triple), &mut q_ref);
            assert!((s_avx.scale - s_ref.scale).abs() < 1e-7);
            assert_eq!(s_avx.y_sum, s_ref.y_sum);
            assert_eq!(q_avx, q_ref);
        }
    }

    #[test]
    fn test_bitcos_bit_exact_unpack_pdep_and_bpw() {
        let mut rng = TestRng::new(0xB17C_0526);
        let rows = 13;
        let cols = 512;

        // Edge cases + ~52% sparsity blocks (all zeros, all +1, all -1, nnz_lo=0, nnz_lo=64, random)
        let mut trits = vec![0i8; rows * cols];
        // Row 0: all zeros
        // Row 1: all +1 (nnz_lo = 64, nnz_hi = 64)
        for c in 0..cols {
            trits[cols + c] = 1;
        }
        // Row 2: all -1
        for c in 0..cols {
            trits[2 * cols + c] = -1;
        }
        // Row 3: lo=all 0 (nnz_lo=0), hi=alternating ±1
        for b in 0..(cols / 128) {
            for i in 64..128 {
                trits[3 * cols + b * 128 + i] = if (i & 1) == 0 { 1 } else { -1 };
            }
        }
        // Rows 4..13: 52% zero sparsity
        for r in 4..rows {
            for c in 0..cols {
                trits[r * cols + c] = rng.next_ternary_sparse(52);
            }
        }

        let row_scales: Vec<f32> = (0..rows).map(|r| 0.1 + 0.05 * (r as f32)).collect();
        let bitcos = PackedBitcos::pack_from_trits(&trits, rows, cols, &row_scales);

        // Verify wire round-trip
        let wire = bitcos.to_raw_bytes();
        let rebuilt = PackedBitcos::from_raw_bytes(&wire, rows, cols).expect("valid BITCOS wire");
        assert_eq!(rebuilt, bitcos);

        // Verify bit-exact unpack (BMI2+AVX2 vs scalar vs ground-truth trits)
        let mut row_out = vec![0i8; cols];
        for r in 0..rows {
            rebuilt.unpack_row_i8(r, &mut row_out);
            assert_eq!(&row_out[..], &trits[r * cols..(r + 1) * cols], "row {}", r);
        }

        // Verify block-level AVX2/BMI2 vs scalar exact parity
        let stream = rebuilt.row_stream();
        for r in 0..rows {
            let mut cursor = rebuilt.row_offsets()[r] as usize;
            let end = rebuilt.row_offsets()[r + 1] as usize;
            for _ in 0..(cols / 128) {
                let mut out_fast = [0i8; 128];
                let mut out_ref = [0i8; 128];
                let c1 = bitcos_unpack_block128(&stream[cursor..end], &mut out_fast);
                let c2 = bitcos_unpack_block128_scalar(&stream[cursor..end], &mut out_ref);
                assert_eq!(c1, c2);
                assert_eq!(out_fast, out_ref);
                cursor += c1;
            }
            assert_eq!(cursor, end);
        }

        // Verify BITCOS -> I2_S conversion exact trit parity
        let i2s = rebuilt.to_i2s();
        let mut i2s_row = vec![0i8; cols];
        for r in 0..rows {
            i2s.unpack_row_i8(r, &mut i2s_row);
            assert_eq!(&i2s_row[..], &trits[r * cols..(r + 1) * cols]);
        }

        // Verify ~1.485 bpw on 51.5% sparse matrix
        let sp_rows = 64;
        let sp_cols = 512;
        let sp_trits: Vec<i8> = (0..sp_rows * sp_cols)
            .map(|_| rng.next_ternary_sparse(52))
            .collect();
        let sp_scales = vec![0.25f32; sp_rows];
        let sp_bitcos = PackedBitcos::pack_from_trits(&sp_trits, sp_rows, sp_cols, &sp_scales);
        let bpw = sp_bitcos.bits_per_weight();
        assert!(
            bpw > 1.40 && bpw < 1.60,
            "expected ~1.485 bpw at ~52% sparsity, got {:.4}",
            bpw
        );
    }

    #[test]
    fn test_bitcos_loopfold_b8_and_lp_dst_fp64_parity() {
        let mut rng = TestRng::new(0xA9E4_2026);
        let rows = 131;
        let cols = 2560; // 20 blocks (> 16-block i16 overflow boundary!)
        let trits: Vec<i8> = (0..rows * cols)
            .map(|_| rng.next_ternary_sparse(51))
            .collect();
        let row_scales: Vec<f32> = (0..rows).map(|_| 0.15 + rng.next_f32().abs() * 0.5).collect();
        let w = PackedBitcos::pack_from_trits(&trits, rows, cols, &row_scales);
        let w_f32 = w.to_f32_matrix();

        let in_bank = ScCbbBank::deterministic_rademacher(20, cols, 0x1111);
        let out_bank = ScCbbBank::deterministic_rademacher(20, rows.next_power_of_two(), 0x2222);

        let x8: Vec<Vec<f32>> = (0..8)
            .map(|_| (0..cols).map(|_| rng.next_f32() * 2.0).collect())
            .collect();
        let g8: Vec<Vec<f32>> = (0..8)
            .map(|_| (0..rows).map(|_| 0.5 + rng.next_f32().abs() * 1.5).collect())
            .collect();
        let in_p8 = [0, 17, 63, 255, 512, 777, 1024, 1139];
        let out_p8 = [3, 41, 111, 333, 600, 888, 1001, 1138];

        // Single-vector bitcos_matvec with SC-CBB + LP-DST gain
        let mut single_out = vec![0.0f32; rows];
        let ti0 = in_bank.triple_for_phase(in_p8[0]);
        let to0 = out_bank.triple_for_phase(out_p8[0]);
        bitcos_matvec(&w, &x8[0], Some(&ti0), Some(&to0), Some(&g8[0]), &mut single_out);

        // 8-lane loopfold_b8 + LP-DST
        let mut o8 = [
            vec![0.0f32; rows],
            vec![0.0f32; rows],
            vec![0.0f32; rows],
            vec![0.0f32; rows],
            vec![0.0f32; rows],
            vec![0.0f32; rows],
            vec![0.0f32; rows],
            vec![0.0f32; rows],
        ];
        {
            let [ref mut a0, ref mut a1, ref mut a2, ref mut a3, ref mut a4, ref mut a5, ref mut a6, ref mut a7] =
                o8;
            bitcos_loopfold_b8_matvec(
                &w,
                [
                    &x8[0], &x8[1], &x8[2], &x8[3], &x8[4], &x8[5], &x8[6], &x8[7],
                ],
                Some(&in_bank),
                in_p8,
                Some(&out_bank),
                out_p8,
                Some([
                    &g8[0], &g8[1], &g8[2], &g8[3], &g8[4], &g8[5], &g8[6], &g8[7],
                ]),
                [a0, a1, a2, a3, a4, a5, a6, a7],
            );
        }

        // Single vs B8 lane 0 exact match
        for r in 0..rows {
            assert!(
                (single_out[r] - o8[0][r]).abs() < 1e-4,
                "single vs b8 lane0 mismatch at row {}",
                r
            );
        }

        // FP64 reference check for all 8 lanes (RelL2 < 1e-2)
        for l in 0..8 {
            let ti = in_bank.triple_for_phase(in_p8[l]);
            let to = out_bank.triple_for_phase(out_p8[l]);
            let mut ref64 = vec![0.0f64; rows];
            for r in 0..rows {
                let mut acc = 0.0f64;
                for c in 0..cols {
                    acc += (w_f32[r * cols + c] as f64)
                        * (x8[l][c] as f64)
                        * (ti.sign_at(c) as f64);
                }
                acc *= (to.sign_at(r) as f64) * (g8[l][r] as f64);
                ref64[r] = acc;
            }
            let rel = rel_l2_f64(&o8[l], &ref64);
            assert!(
                rel < 1e-2,
                "bitcos_loopfold_b8 + LP-DST lane {} RelL2 {} >= 1e-2",
                l,
                rel
            );
        }
    }

    #[test]
    fn test_q4_g256_and_q6_g256_pack_unpack_and_matvec_accuracy() {
        let mut rng = TestRng::new(0x0406_2560);
        let rows = 37;
        let cols = 512;
        let group_size = 256;
        let w_fp32: Vec<f32> = (0..rows * cols).map(|_| rng.next_f32() * 1.5).collect();
        let x: Vec<f32> = (0..cols).map(|_| rng.next_f32() * 2.0).collect();

        // Exact FP64 ground truth on unquantized FP32 weights
        let mut ref_true = vec![0.0f64; rows];
        for r in 0..rows {
            let mut acc = 0.0f64;
            for c in 0..cols {
                acc += (w_fp32[r * cols + c] as f64) * (x[c] as f64);
            }
            ref_true[r] = acc;
        }

        // --- Q4_G256 ---
        let q4 = PackedQ4G256::pack(&w_fp32, rows, cols, group_size);
        let q4_rebuilt =
            PackedQ4G256::from_raw_bytes(q4.raw_bytes().to_vec(), rows, cols, group_size).unwrap();
        assert_eq!(q4_rebuilt, q4);

        // Embed row AVX2 vs scalar exact parity
        let mut emb_avx = vec![0.0f32; cols];
        let mut emb_scl = vec![0.0f32; cols];
        q4_g256_embed_row(&q4_rebuilt, 11, &mut emb_avx);
        q4_g256_embed_row_scalar(&q4_rebuilt, 11, &mut emb_scl);
        assert_eq!(emb_avx, emb_scl);

        let mut y_q4_avx = vec![0.0f32; rows];
        let mut y_q4_scl = vec![0.0f32; rows];
        q4_g256_matvec(&q4_rebuilt, &x, &mut y_q4_avx);
        q4_g256_matvec_scalar(&q4_rebuilt, &x, &mut y_q4_scl);
        for r in 0..rows {
            assert!((y_q4_avx[r] - y_q4_scl[r]).abs() < 1e-4);
        }
        let q4_rel = rel_l2_f64(&y_q4_avx, &ref_true);
        assert!(q4_rel < 0.08, "Q4_G256 RelL2 {} too high", q4_rel);

        // --- Q6_G256 ---
        let q6 = PackedQ6G256::pack(&w_fp32, rows, cols, group_size);
        assert!((q6.disk_bits_per_weight() - 6.125).abs() < 1e-9);
        let q6_disk = q6.to_raw_bytes();
        let q6_rebuilt = PackedQ6G256::from_raw_bytes(&q6_disk, rows, cols, group_size).unwrap();
        assert_eq!(q6_rebuilt, q6);

        let mut y_q6_avx = vec![0.0f32; rows];
        let mut y_q6_scl = vec![0.0f32; rows];
        q6_g256_matvec(&q6_rebuilt, &x, &mut y_q6_avx);
        q6_g256_matvec_scalar(&q6_rebuilt, &x, &mut y_q6_scl);
        for r in 0..rows {
            assert!((y_q6_avx[r] - y_q6_scl[r]).abs() < 1e-4);
        }
        let q6_rel = rel_l2_f64(&y_q6_avx, &ref_true);
        assert!(q6_rel < 0.02, "Q6_G256 RelL2 {} too high", q6_rel);
        assert!(q6_rel < q4_rel, "Q6_G256 must be strictly more accurate than Q4_G256");
    }

    #[test]
    fn test_residual_quant_kv_fwht_savings_and_accuracy() {
        let mut rng = TestRng::new(0x2610_1038);
        let dim = 128;

        // 1. Verify FWHT self-inverse & orthogonality (norm preservation)
        let orig: Vec<f32> = (0..dim).map(|_| rng.next_f32() * 4.0).collect();
        let mut rot = orig.clone();
        fwht_inplace(&mut rot);
        let norm_orig: f64 = orig.iter().map(|&v| (v as f64) * (v as f64)).sum();
        let norm_rot: f64 = rot.iter().map(|&v| (v as f64) * (v as f64)).sum();
        assert!((norm_orig - norm_rot).abs() / norm_orig < 1e-5);
        fwht_inplace(&mut rot);
        let ref64: Vec<f64> = orig.iter().map(|&v| v as f64).collect();
        assert!(rel_l2_f64(&rot, &ref64) < 1e-5);

        // 2. Two-stage single-vector compression (INT4 anchor + rotated INT2 LS residual)
        // Add an extreme outlier coordinate to prove Hadamard incoherence handles outliers!
        let mut kv_vec: Vec<f32> = (0..dim).map(|_| rng.next_f32() * 1.2).collect();
        kv_vec[17] = 12.5;
        let two_stage = ResidualQuantKv::compress_two_stage(&kv_vec, 0x9999);
        let savings_2s = two_stage.memory_savings_ratio(1);
        assert!(
            savings_2s > 0.75,
            "two-stage ResidualQuant memory savings {:.3} <= 0.75",
            savings_2s
        );
        let mut recon_2s = vec![0.0f32; dim];
        two_stage.reconstruct_slot(0, &mut recon_2s);
        let kv_ref64: Vec<f64> = kv_vec.iter().map(|&v| v as f64).collect();
        let err_2s = rel_l2_f64(&recon_2s, &kv_ref64);
        assert!(err_2s < 0.05, "two-stage ResidualQuant RelL2 {:.4} >= 0.05", err_2s);

        // 3a. Multi-pass KV cache (FP32 anchor + 8 rotated INT2 pass residuals)
        let base_kv: Vec<f32> = (0..dim).map(|_| rng.next_f32() * 2.0).collect();
        let mut kv_fp32 = ResidualQuantKv::new(&base_kv, false, 0x5555);
        let mut anchor_recon = vec![0.0f32; dim];
        kv_fp32.reconstruct_anchor(&mut anchor_recon);
        let base_ref64: Vec<f64> = base_kv.iter().map(|&v| v as f64).collect();
        assert!(rel_l2_f64(&anchor_recon, &base_ref64) < 1e-5);

        let mut pass_vecs = Vec::new();
        for p in 0..8 {
            let mut v = base_kv.clone();
            for c in 0..dim {
                v[c] += rng.next_f32() * (0.15 + 0.02 * (p as f32));
            }
            let slot = kv_fp32.push_residual(&v);
            assert_eq!(slot, p);
            pass_vecs.push(v);
        }
        let savings_fp32 = kv_fp32.memory_savings_ratio(9);
        assert!(
            savings_fp32 > 0.80,
            "multi-pass FP32-anchor ResidualQuant memory savings {:.3} <= 0.80",
            savings_fp32
        );
        for (p, target) in pass_vecs.iter().enumerate() {
            let mut recon = vec![0.0f32; dim];
            kv_fp32.reconstruct_slot(p, &mut recon);
            let t64: Vec<f64> = target.iter().map(|&v| v as f64).collect();
            let err = rel_l2_f64(&recon, &t64);
            assert!(
                err < 0.06,
                "FP32-anchor pass {} ResidualQuant RelL2 {:.4} >= 0.06",
                p,
                err
            );
        }

        // 3b. Multi-pass KV cache (INT4 anchor + 4 rotated INT2 pass residuals)
        let mut kv_int4 = ResidualQuantKv::new(&base_kv, true, 0x6666);
        for p in 0..4 {
            let slot = kv_int4.push_residual(&pass_vecs[p]);
            assert_eq!(slot, p);
        }
        let savings_int4 = kv_int4.memory_savings_ratio(5);
        assert!(
            savings_int4 > 0.85,
            "multi-pass INT4-anchor ResidualQuant memory savings {:.3} <= 0.85",
            savings_int4
        );
        for p in 0..4 {
            let mut recon = vec![0.0f32; dim];
            kv_int4.reconstruct_slot(p, &mut recon);
            let t64: Vec<f64> = pass_vecs[p].iter().map(|&v| v as f64).collect();
            let err = rel_l2_f64(&recon, &t64);
            assert!(
                err < 0.08,
                "INT4-anchor pass {} ResidualQuant RelL2 {:.4} >= 0.08",
                p,
                err
            );
        }
    }

    #[test]
    fn test_i2s_matvec8_rmsnorm_silu_softmax() {
        let mut rng = TestRng::new(0x7777_8888);
        let rows = 17;
        let cols = 128;
        let w_f32: Vec<f32> = (0..rows * cols).map(|_| rng.next_f32()).collect();
        let x8: Vec<Vec<f32>> = (0..8)
            .map(|_| (0..cols).map(|_| rng.next_f32()).collect())
            .collect();
        let mut o8 = [
            vec![0.0f32; rows],
            vec![0.0f32; rows],
            vec![0.0f32; rows],
            vec![0.0f32; rows],
            vec![0.0f32; rows],
            vec![0.0f32; rows],
            vec![0.0f32; rows],
            vec![0.0f32; rows],
        ];
        {
            let [ref mut a0, ref mut a1, ref mut a2, ref mut a3, ref mut a4, ref mut a5, ref mut a6, ref mut a7] =
                o8;
            matvec8_f32(
                &w_f32,
                rows,
                cols,
                [
                    &x8[0], &x8[1], &x8[2], &x8[3], &x8[4], &x8[5], &x8[6], &x8[7],
                ],
                &mut [a0, a1, a2, a3, a4, a5, a6, a7],
            );
        }
        for l in 0..8 {
            let mut ref64 = vec![0.0f64; rows];
            for r in 0..rows {
                let mut acc = 0.0f64;
                for c in 0..cols {
                    acc += (w_f32[r * cols + c] as f64) * (x8[l][c] as f64);
                }
                ref64[r] = acc;
            }
            assert!(rel_l2_f64(&o8[l], &ref64) < 1e-5);
        }

        // Verify I2S row4 & loopfold B4/B8 still work end-to-end
        let w_i2s = PackedI2S::pack(&w_f32, rows, cols);
        let mut y_i2s = vec![0.0f32; rows];
        i2s_matvec_f32(&w_i2s, &x8[0], None, None, &mut y_i2s);
        let w_dec = w_i2s.to_f32_matrix();
        let mut ref_i2s = vec![0.0f64; rows];
        for r in 0..rows {
            for c in 0..cols {
                ref_i2s[r] += (w_dec[r * cols + c] as f64) * (x8[0][c] as f64);
            }
        }
        assert!(rel_l2_f64(&y_i2s, &ref_i2s) < 1e-2);

        // RMSNorm, SwiGLU, Softmax
        let n = 259;
        let x: Vec<f32> = (0..n).map(|_| rng.next_f32() * 4.0).collect();
        let g: Vec<f32> = (0..n).map(|_| 0.5 + rng.next_f32().abs()).collect();
        let u: Vec<f32> = (0..n).map(|_| rng.next_f32() * 2.0).collect();
        let mut out_rms = vec![0.0f32; n];
        rmsnorm_into(&x, &g, 1e-6, &mut out_rms);
        let mut out_silu = vec![0.0f32; n];
        silu_mul_into(&x, &u, &mut out_silu);
        let mut out_sm = x.clone();
        softmax_inplace(&mut out_sm);
        let sm_sum: f64 = out_sm.iter().map(|&v| v as f64).sum();
        assert!((sm_sum - 1.0).abs() < 1e-5);
    }

    #[test]
    fn test_dtr_1pct_fp64_parity_and_heavy_tail_mse_reduction() {
        let mut rng = TestRng::new(0xD7A1_2026);
        let rows = 256;
        let cols = 1024;
        let mut w = vec![0.0f32; rows * cols];
        for v in w.iter_mut() {
            *v = rng.next_f32() * 0.04;
        }

        // Inject 1.5% realistic heavy-tailed salient channels (9x magnitude + 6x Hessian)
        let heavy_cols = [17usize, 89, 143, 211, 307, 419, 521, 613, 709, 823, 911, 997];
        let mut h_diag = vec![1.0f32; cols];
        for &c in &heavy_cols {
            h_diag[c] = 6.0;
            for r in 0..rows {
                w[r * cols + c] *= 9.0;
            }
        }

        let mut x = vec![0.0f32; cols];
        for c in 0..cols {
            x[c] = rng.next_f32() * h_diag[c].sqrt();
        }

        // FP64 ground truth on unquantized FP32 weights
        let mut y_true = vec![0.0f64; rows];
        for r in 0..rows {
            let mut acc = 0.0f64;
            for c in 0..cols {
                acc += (w[r * cols + c] as f64) * (x[c] as f64);
            }
            y_true[r] = acc;
        }

        // Quantize with DTR-1% (base BITCOS + top-1% salient dual-trit residual)
        let (base_bitcos, patch) =
            DtrResidualPatch::quantize_from_f32(&w, rows, cols, Some(&h_diag), 0.01, 32);
        assert_eq!(patch.num_salient_cols(), 32);
        assert!(patch.extra_bpw() < 0.12);

        // Exact FP64 parity check of add_dtr_residual_into alone
        let mut y_patch_avx = vec![0.0f32; rows];
        patch.add_dtr_residual_into(&x, &mut y_patch_avx);
        let mut y_patch_ref64 = vec![0.0f64; rows];
        for r in 0..rows {
            let mut acc = 0.0f64;
            for (j, &c) in patch.salient_cols.iter().enumerate() {
                acc += (patch.q2_trits[r * patch.num_salient_cols() + j] as f64) * (x[c] as f64);
            }
            y_patch_ref64[r] = acc * (patch.s2_scales[r] as f64);
        }
        let patch_rel = rel_l2_f64(&y_patch_avx, &y_patch_ref64);
        assert!(
            patch_rel < 1e-6,
            "DTR add_dtr_residual_into FP64 parity failed: RelL2 = {:.3e}",
            patch_rel
        );

        // Compare baseline 1.58-bit BITCOS MSE vs BITCOS + DTR-1% MSE
        let mut y_base = vec![0.0f32; rows];
        bitcos_matvec(&base_bitcos, &x, None, None, None, &mut y_base);
        let mut y_dtr = y_base.clone();
        patch.add_dtr_residual_into(&x, &mut y_dtr);

        let mut mse_base = 0.0f64;
        let mut mse_dtr = 0.0f64;
        for r in 0..rows {
            let eb = y_true[r] - (y_base[r] as f64);
            let ed = y_true[r] - (y_dtr[r] as f64);
            mse_base += eb * eb;
            mse_dtr += ed * ed;
        }
        mse_base /= rows as f64;
        mse_dtr /= rows as f64;
        let mse_reduction_pct = 100.0 * (1.0 - mse_dtr / mse_base.max(1e-12));
        assert!(
            mse_reduction_pct > 70.0,
            "Expected DTR-1% MSE reduction > 70%, got {:.2}% (base={:.4e}, dtr={:.4e})",
            mse_reduction_pct,
            mse_base,
            mse_dtr
        );

        // Verify literal 0.00e0 single vs batch8 parity with SC-CBB + LP-DST
        let in_bank = ScCbbBank::deterministic_rademacher(20, cols, 0x3333);
        let out_bank = ScCbbBank::deterministic_rademacher(20, rows, 0x4444);
        let xs8: Vec<Vec<f32>> = (0..8)
            .map(|_| (0..cols).map(|_| rng.next_f32()).collect())
            .collect();
        let gs8: Vec<Vec<f32>> = (0..8)
            .map(|_| (0..rows).map(|_| 0.7 + rng.next_f32().abs()).collect())
            .collect();
        let in_p = [1, 12, 23, 34, 45, 56, 67, 78];
        let out_p = [2, 13, 24, 35, 46, 57, 68, 79];

        let mut single_ys: Vec<Vec<f32>> = vec![vec![0.0f32; rows]; 8];
        for l in 0..8 {
            let ti = in_bank.triple_for_phase(in_p[l]);
            let to = out_bank.triple_for_phase(out_p[l]);
            patch.add_dtr_residual_transformed_into(
                &xs8[l],
                Some(&ti),
                Some(&to),
                Some(&gs8[l]),
                &mut single_ys[l],
            );
        }
        let mut batch_ys = [
            vec![0.0f32; rows],
            vec![0.0f32; rows],
            vec![0.0f32; rows],
            vec![0.0f32; rows],
            vec![0.0f32; rows],
            vec![0.0f32; rows],
            vec![0.0f32; rows],
            vec![0.0f32; rows],
        ];
        {
            let [ref mut b0, ref mut b1, ref mut b2, ref mut b3, ref mut b4, ref mut b5, ref mut b6, ref mut b7] =
                batch_ys;
            patch.add_dtr_residual_batch8_transformed_into(
                [
                    &xs8[0], &xs8[1], &xs8[2], &xs8[3], &xs8[4], &xs8[5], &xs8[6], &xs8[7],
                ],
                Some(&in_bank),
                in_p,
                Some(&out_bank),
                out_p,
                Some([
                    &gs8[0], &gs8[1], &gs8[2], &gs8[3], &gs8[4], &gs8[5], &gs8[6], &gs8[7],
                ]),
                [b0, b1, b2, b3, b4, b5, b6, b7],
            );
        }
        for l in 0..8 {
            assert_eq!(single_ys[l], batch_ys[l], "DTR batch8 lane {} parity mismatch", l);
        }
    }

    #[test]
    fn test_wave2_fused_loopfold_b8_i2s_and_bitcos_bit_exact_parity() {
        let rows = 640usize; // > 512 to exercise rayon::join 2-thread row split
        let cols = 512usize;
        let mut rng = TestRng::new(0x55AA_7788);
        let w_f32: Vec<f32> = (0..rows * cols).map(|_| rng.next_f32()).collect();
        let (bc, patch) = DtrResidualPatch::quantize_from_f32(&w_f32, rows, cols, None, 0.0625, 32);
        let i2s = bc.to_i2s();
        let base_scale = i2s.scale();
        let row_ratios: Vec<f32> = bc
            .row_scales()
            .iter()
            .map(|&rs| if base_scale > 0.0 { rs / base_scale } else { 1.0 })
            .collect();

        // Verify DtrResidualPatch::to_i2s_padded bit-exact roundtrip
        let q2_i2s = patch.to_i2s_padded();
        assert_eq!(q2_i2s.rows(), rows);
        assert_eq!(q2_i2s.cols() % 128, 0);
        assert_eq!(q2_i2s.scale(), 1.0);
        let n_sal = patch.num_salient_cols();
        let mut row_buf = vec![0i8; q2_i2s.cols()];
        for r in 0..rows {
            q2_i2s.unpack_row_i8(r, &mut row_buf);
            assert_eq!(&row_buf[..n_sal], &patch.q2_trits[r * n_sal..(r + 1) * n_sal]);
        }

        // Verify PackedBitcos wire roundtrip unaffected by +16 RAM guard bytes
        let raw_bc = bc.to_raw_bytes();
        assert_eq!(raw_bc.len(), bc.nbytes());
        let bc_rt = PackedBitcos::from_raw_bytes(&raw_bc, rows, cols).expect("BITCOS roundtrip");
        assert_eq!(bc_rt.to_raw_bytes(), raw_bc);

        let in_bank = ScCbbBank::deterministic_rademacher(20, cols, 0xA1A1);
        let out_bank = ScCbbBank::deterministic_rademacher(20, rows, 0xB2B2);
        let xs8: Vec<Vec<f32>> = (0..8)
            .map(|_| (0..cols).map(|_| rng.next_f32()).collect())
            .collect();
        let gs8: Vec<Vec<f32>> = (0..8)
            .map(|_| (0..rows).map(|_| 0.5 + rng.next_f32().abs()).collect())
            .collect();
        let in_p = [3, 17, 31, 45, 59, 73, 87, 101];
        let out_p = [5, 19, 33, 47, 61, 75, 89, 103];

        // Reference: 8 sequential bitcos_matvec + add_dtr_residual_transformed_into
        let mut ref_bc = vec![vec![0.0f32; rows]; 8];
        let mut ref_i2s = vec![vec![0.0f32; rows]; 8];
        for l in 0..8 {
            let ti = in_bank.triple_for_phase(in_p[l]);
            let to = out_bank.triple_for_phase(out_p[l]);
            bitcos_matvec(&bc, &xs8[l], Some(&ti), Some(&to), Some(&gs8[l]), &mut ref_bc[l]);
            patch.add_dtr_residual_transformed_into(
                &xs8[l],
                Some(&ti),
                Some(&to),
                Some(&gs8[l]),
                &mut ref_bc[l],
            );

            i2s_matvec_f32(&i2s, &xs8[l], Some(&ti), Some(&to), &mut ref_i2s[l]);
            apply_lp_dst_gain_avx2(&mut ref_i2s[l], &row_ratios);
            apply_lp_dst_gain_avx2(&mut ref_i2s[l], &gs8[l]);
            patch.add_dtr_residual_transformed_into(
                &xs8[l],
                Some(&ti),
                Some(&to),
                Some(&gs8[l]),
                &mut ref_i2s[l],
            );
        }

        // Fused BITCOS LoopFold-B8 + DTR + SC-CBB + LP-DST
        let mut fused_bc = [
            vec![0.0f32; rows],
            vec![0.0f32; rows],
            vec![0.0f32; rows],
            vec![0.0f32; rows],
            vec![0.0f32; rows],
            vec![0.0f32; rows],
            vec![0.0f32; rows],
            vec![0.0f32; rows],
        ];
        {
            let [ref mut o0, ref mut o1, ref mut o2, ref mut o3, ref mut o4, ref mut o5, ref mut o6, ref mut o7] =
                fused_bc;
            bitcos_loopfold_b8_matvec_fused(
                &bc,
                [
                    &xs8[0], &xs8[1], &xs8[2], &xs8[3], &xs8[4], &xs8[5], &xs8[6], &xs8[7],
                ],
                Some(&in_bank),
                in_p,
                Some(&out_bank),
                out_p,
                Some([
                    &gs8[0], &gs8[1], &gs8[2], &gs8[3], &gs8[4], &gs8[5], &gs8[6], &gs8[7],
                ]),
                Some(&patch),
                [o0, o1, o2, o3, o4, o5, o6, o7],
            );
        }

        // Fused I2_S LoopFold-B8 + row_ratios + DTR + SC-CBB + LP-DST
        let mut fused_i2s = [
            vec![0.0f32; rows],
            vec![0.0f32; rows],
            vec![0.0f32; rows],
            vec![0.0f32; rows],
            vec![0.0f32; rows],
            vec![0.0f32; rows],
            vec![0.0f32; rows],
            vec![0.0f32; rows],
        ];
        {
            let [ref mut o0, ref mut o1, ref mut o2, ref mut o3, ref mut o4, ref mut o5, ref mut o6, ref mut o7] =
                fused_i2s;
            loopfold_b8_matvec_fused(
                &i2s,
                [
                    &xs8[0], &xs8[1], &xs8[2], &xs8[3], &xs8[4], &xs8[5], &xs8[6], &xs8[7],
                ],
                Some(&in_bank),
                in_p,
                Some(&out_bank),
                out_p,
                Some(&row_ratios),
                Some([
                    &gs8[0], &gs8[1], &gs8[2], &gs8[3], &gs8[4], &gs8[5], &gs8[6], &gs8[7],
                ]),
                Some(&patch),
                [o0, o1, o2, o3, o4, o5, o6, o7],
            );
        }

        for l in 0..8 {
            assert_eq!(
                ref_bc[l], fused_bc[l],
                "Fused BITCOS LoopFold-B8 lane {} failed literal 0.00e0 parity",
                l
            );
            assert_eq!(
                ref_i2s[l], fused_i2s[l],
                "Fused I2_S LoopFold-B8 lane {} failed literal 0.00e0 parity",
                l
            );
        }
    }

    #[test]
    fn test_runtime_cpu_simd_tier_dispatch_and_backend_name() {
        let tier = detect_cpu_simd_tier();
        let name = active_simd_backend_name();
        assert_eq!(name, tier.as_str());
        assert!(!name.is_empty());

        #[cfg(target_arch = "x86_64")]
        {
            if is_x86_feature_detected!("avx2")
                && is_x86_feature_detected!("fma")
                && is_x86_feature_detected!("bmi2")
                && is_x86_feature_detected!("popcnt")
            {
                assert_eq!(tier, CpuSimdTier::Avx2FmaBmi2);
                assert_eq!(name, "avx2+fma+bmi2");
                assert!(tier.is_accelerated());
            } else if is_x86_feature_detected!("avx2") {
                assert_eq!(tier, CpuSimdTier::Avx2);
                assert_eq!(name, "avx2");
                assert!(tier.is_accelerated());
            } else {
                assert_eq!(tier, CpuSimdTier::ScalarPortable);
                assert_eq!(name, "scalar-portable");
                assert!(!tier.is_accelerated());
            }
        }
        #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
        {
            assert_eq!(tier, CpuSimdTier::ScalarPortable);
            assert_eq!(name, "scalar-portable");
            assert!(!tier.is_accelerated());
        }
    }

    #[test]
    fn test_avx2_vs_scalar_portable_exact_parity_bitcos_i2s_sccbb_loopfold_b8() {
        let rows = 640usize; // > RAYON_ROW_SPLIT_THRESHOLD to cover threaded AVX2 path too
        let cols = 512usize;
        let mut rng = TestRng::new(0xC0DE_2026);
        let w_f32: Vec<f32> = (0..rows * cols).map(|_| rng.next_f32()).collect();
        let (bc, patch) = DtrResidualPatch::quantize_from_f32(&w_f32, rows, cols, None, 0.0625, 32);
        let i2s = bc.to_i2s();
        let base_scale = i2s.scale();
        let row_ratios: Vec<f32> = bc
            .row_scales()
            .iter()
            .map(|&rs| if base_scale > 0.0 { rs / base_scale } else { 1.0 })
            .collect();

        let in_bank = ScCbbBank::deterministic_rademacher(20, cols, 0x1122);
        let out_bank = ScCbbBank::deterministic_rademacher(20, rows, 0x3344);
        let xs8: Vec<Vec<f32>> = (0..8)
            .map(|_| (0..cols).map(|_| rng.next_f32()).collect())
            .collect();
        let gs8: Vec<Vec<f32>> = (0..8)
            .map(|_| (0..rows).map(|_| 0.4 + rng.next_f32().abs()).collect())
            .collect();
        let in_p = [2, 19, 41, 73, 107, 211, 503, 997];
        let out_p = [7, 29, 53, 89, 131, 251, 601, 1021];

        // 1. SC-CBB quantization + output sign flip exact parity (AVX2 vs portable scalar)
        let t_in0 = in_bank.triple_for_phase(in_p[0]);
        let t_out0 = out_bank.triple_for_phase(out_p[0]);
        let mut q_fast = vec![0i8; cols];
        let mut q_scalar = vec![0i8; cols];
        let st_fast = quantize_act_i8_avx2(&xs8[0], Some(&t_in0), &mut q_fast);
        let st_scalar = quantize_act_i8_scalar_portable(&xs8[0], Some(&t_in0), &mut q_scalar);
        assert_eq!(st_fast, st_scalar, "SC-CBB quantize stats mismatch");
        assert_eq!(q_fast, q_scalar, "SC-CBB quantize i8 output mismatch");

        let mut s_fast = gs8[0].clone();
        let mut s_scalar = gs8[0].clone();
        apply_sccbb_sign_out_avx2(&mut s_fast, &t_out0);
        apply_sccbb_sign_out_scalar_portable(&mut s_scalar, &t_out0);
        assert_eq!(s_fast, s_scalar, "SC-CBB output sign flip parity mismatch");

        // 2. BITCOS single-token exact parity (AVX2+BMI2 vs portable scalar)
        let mut bc_fast = vec![0.0f32; rows];
        let mut bc_scalar = vec![0.0f32; rows];
        bitcos_matvec(&bc, &xs8[0], Some(&t_in0), Some(&t_out0), Some(&gs8[0]), &mut bc_fast);
        bitcos_matvec_scalar_portable(
            &bc,
            &xs8[0],
            Some(&t_in0),
            Some(&t_out0),
            Some(&gs8[0]),
            &mut bc_scalar,
        );
        assert_eq!(bc_fast, bc_scalar, "BITCOS AVX2 vs scalar exact parity mismatch");

        // 3. I2_S single-token exact parity (AVX2 vs portable scalar)
        let mut i2s_fast = vec![0.0f32; rows];
        let mut i2s_scalar = vec![0.0f32; rows];
        i2s_matvec_f32(&i2s, &xs8[0], Some(&t_in0), Some(&t_out0), &mut i2s_fast);
        i2s_matvec_f32_scalar_portable(&i2s, &xs8[0], Some(&t_in0), Some(&t_out0), &mut i2s_scalar);
        assert_eq!(i2s_fast, i2s_scalar, "I2_S AVX2 vs scalar exact parity mismatch");

        // 4. LoopFold-B8 (I2_S + BITCOS) exact parity (AVX2 vs portable scalar)
        let mut lf_i2s_fast = [
            vec![0.0f32; rows], vec![0.0f32; rows], vec![0.0f32; rows], vec![0.0f32; rows],
            vec![0.0f32; rows], vec![0.0f32; rows], vec![0.0f32; rows], vec![0.0f32; rows],
        ];
        let mut lf_i2s_scalar = lf_i2s_fast.clone();
        let mut lf_bc_fast = lf_i2s_fast.clone();
        let mut lf_bc_scalar = lf_i2s_fast.clone();

        {
            let [ref mut a0, ref mut a1, ref mut a2, ref mut a3, ref mut a4, ref mut a5, ref mut a6, ref mut a7] = lf_i2s_fast;
            loopfold_b8_matvec_fused(
                &i2s,
                [&xs8[0], &xs8[1], &xs8[2], &xs8[3], &xs8[4], &xs8[5], &xs8[6], &xs8[7]],
                Some(&in_bank), in_p, Some(&out_bank), out_p, Some(&row_ratios),
                Some([&gs8[0], &gs8[1], &gs8[2], &gs8[3], &gs8[4], &gs8[5], &gs8[6], &gs8[7]]),
                Some(&patch),
                [a0, a1, a2, a3, a4, a5, a6, a7],
            );
        }
        {
            let [ref mut b0, ref mut b1, ref mut b2, ref mut b3, ref mut b4, ref mut b5, ref mut b6, ref mut b7] = lf_i2s_scalar;
            loopfold_b8_matvec_scalar_portable(
                &i2s,
                [&xs8[0], &xs8[1], &xs8[2], &xs8[3], &xs8[4], &xs8[5], &xs8[6], &xs8[7]],
                Some(&in_bank), in_p, Some(&out_bank), out_p, Some(&row_ratios),
                Some([&gs8[0], &gs8[1], &gs8[2], &gs8[3], &gs8[4], &gs8[5], &gs8[6], &gs8[7]]),
                Some(&patch),
                [b0, b1, b2, b3, b4, b5, b6, b7],
            );
        }
        {
            let [ref mut c0, ref mut c1, ref mut c2, ref mut c3, ref mut c4, ref mut c5, ref mut c6, ref mut c7] = lf_bc_fast;
            bitcos_loopfold_b8_matvec_fused(
                &bc,
                [&xs8[0], &xs8[1], &xs8[2], &xs8[3], &xs8[4], &xs8[5], &xs8[6], &xs8[7]],
                Some(&in_bank), in_p, Some(&out_bank), out_p,
                Some([&gs8[0], &gs8[1], &gs8[2], &gs8[3], &gs8[4], &gs8[5], &gs8[6], &gs8[7]]),
                Some(&patch),
                [c0, c1, c2, c3, c4, c5, c6, c7],
            );
        }
        {
            let [ref mut d0, ref mut d1, ref mut d2, ref mut d3, ref mut d4, ref mut d5, ref mut d6, ref mut d7] = lf_bc_scalar;
            bitcos_loopfold_b8_matvec_scalar_portable(
                &bc,
                [&xs8[0], &xs8[1], &xs8[2], &xs8[3], &xs8[4], &xs8[5], &xs8[6], &xs8[7]],
                Some(&in_bank), in_p, Some(&out_bank), out_p,
                Some([&gs8[0], &gs8[1], &gs8[2], &gs8[3], &gs8[4], &gs8[5], &gs8[6], &gs8[7]]),
                Some(&patch),
                [d0, d1, d2, d3, d4, d5, d6, d7],
            );
        }

        for l in 0..8 {
            for r in 0..rows {
                let di = (lf_i2s_fast[l][r] - lf_i2s_scalar[l][r]).abs();
                assert!(
                    di <= 1e-5,
                    "LoopFold-B8 I2_S AVX2 vs scalar diff {:.3e} at lane {} row {}",
                    di,
                    l,
                    r
                );
                let db = (lf_bc_fast[l][r] - lf_bc_scalar[l][r]).abs();
                assert!(
                    db <= 1e-5,
                    "LoopFold-B8 BITCOS AVX2 vs scalar diff {:.3e} at lane {} row {}",
                    db,
                    l,
                    r
                );
            }
        }
    }
}

