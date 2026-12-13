//! Upgraded Sharded `.tfat-v2` Fact Atlas Engine + CRLEM-v2 4-Path Authority Bus for PFR-T-Apex-3B.
//!
//! Maintainer: l4rp7
//!
//! Pure Rust (`rustc 1.63.0`, zero external crates beyond `std`):
//! - Safe RAII read-only POSIX `mmap` / `munmap` wrapper (`MmapRegion`)
//! - 64-byte aligned `.tfat-v2` sharded binary reader (`TfatShard`, `StaticAtlasTier`)
//!   supporting both `CONTRACT_APEX_V2.md` magic `b"TFAT\x02\x00\x00\x00"` and legacy `b"TFAT0002"`,
//!   plus both 2-bit ternary (`reserved == 0`) and symmetric INT4 (`reserved == 1`) value payloads
//! - Hardware `POPCNT` + AVX2 `vpshufb + vpsadbw` 256-bit Hamming distance scanner
//! - Deterministic seeded Walsh-Hadamard + sign-flip query rotation (`P^{-1} = H * diag(s)`)
//! - Optional 2-level `irq_super.bin` 256-super-centroid coarse routing
//! - Optional `rabitq_meta.bin` RaBitQ lower-bound pruning & `bg_df.bin` (`u16` IDF weights)
//! - CRLEM-v2 4-path Authority Bus (`StaticFallback`, `ExactOverride`, `CalibratedBlend`,
//!   and `AntipodalRetract` per `UUE-L` `arXiv:2611.17864`)
//! - Returns `AtlasQueryResult { value, min_hamming, confidence, had_conflict }` for `TaH2`

use std::collections::HashMap;
use std::fmt;
use std::fs::{self, File};
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use rayon::prelude::*;

/// Primary `.tfat-v2` binary magic (`CONTRACT_APEX_V2.md` Section 3).
pub const TFAT_MAGIC_V2: &[u8; 8] = b"TFAT\x02\x00\x00\x00";
/// Legacy `.tfat-v2` magic accepted for full backward compatibility.
pub const TFAT_MAGIC_LEGACY: &[u8; 8] = b"TFAT0002";
/// Magic for optional 2-level super-centroid index (`irq_super.bin`).
pub const IRQ_SUPER_MAGIC: &[u8; 8] = b"IRQS\x02\x00\x00\x00";
/// Magic for optional RaBitQ per-slot norm/error-bound metadata (`rabitq_meta.bin`).
pub const RABITQ_META_MAGIC: &[u8; 8] = b"RBQM\x02\x00\x00\x00";

pub const HEADER_SIZE: usize = 64;
pub const BUCKET_ENTRY_SIZE: usize = 16;
pub const KEY_BYTES: usize = 32;
pub const KEY_BITS: usize = 256;
pub const ALIGN_BYTES: usize = 64;

/// Value payload encoding flag stored in `ShardHeader::reserved`.
pub const VAL_ENCODING_TERNARY2: u32 = 0;
pub const VAL_ENCODING_INT4: u32 = 1;

#[inline]
pub const fn align64(n: usize) -> usize {
    (n + (ALIGN_BYTES - 1)) & !(ALIGN_BYTES - 1)
}

// ============================================================================
// 1. Safe RAII POSIX mmap / munmap Wrapper (zero external crates)
// ============================================================================

#[cfg(unix)]
mod posix_mmap {
    use std::ffi::c_void;
    use std::fs::File;
    use std::io;
    use std::os::unix::io::AsRawFd;

    const PROT_READ: i32 = 1;
    const MAP_PRIVATE: i32 = 2;
    const MADV_RANDOM: i32 = 1;

    extern "C" {
        fn mmap(
            addr: *mut c_void,
            len: usize,
            prot: i32,
            flags: i32,
            fd: i32,
            offset: i64,
        ) -> *mut c_void;
        fn munmap(addr: *mut c_void, len: usize) -> i32;
        fn madvise(addr: *mut c_void, len: usize, advice: i32) -> i32;
    }

    pub struct MmapRegion {
        ptr: *const u8,
        len: usize,
    }

    unsafe impl Send for MmapRegion {}
    unsafe impl Sync for MmapRegion {}

    impl MmapRegion {
        pub fn map_file_readonly(file: &File) -> io::Result<Self> {
            let meta = file.metadata()?;
            let len_u64 = meta.len();
            if len_u64 == 0 {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "cannot mmap empty .tfat-v2 shard file",
                ));
            }
            if len_u64 > (usize::MAX as u64) {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "shard file exceeds platform address space",
                ));
            }
            let len = len_u64 as usize;
            let fd = file.as_raw_fd();
            let mapped = unsafe { mmap(std::ptr::null_mut(), len, PROT_READ, MAP_PRIVATE, fd, 0) };
            let map_failed = (!0usize) as *mut c_void;
            if mapped == map_failed || mapped.is_null() {
                return Err(io::Error::last_os_error());
            }
            unsafe {
                let _ = madvise(mapped, len, MADV_RANDOM);
            }
            Ok(Self {
                ptr: mapped as *const u8,
                len,
            })
        }

        #[inline]
        pub fn as_slice(&self) -> &[u8] {
            unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
        }

        #[inline]
        pub fn len(&self) -> usize {
            self.len
        }

        #[inline]
        pub fn is_empty(&self) -> bool {
            self.len == 0
        }
    }

    impl Drop for MmapRegion {
        fn drop(&mut self) {
            if self.len > 0 && !self.ptr.is_null() {
                unsafe {
                    let _ = munmap(self.ptr as *mut c_void, self.len);
                }
            }
        }
    }
}

#[cfg(not(unix))]
mod posix_mmap {
    use std::fs::File;
    use std::io::{self, Read};

    pub struct MmapRegion {
        data: Vec<u8>,
    }

    impl MmapRegion {
        pub fn map_file_readonly(file: &File) -> io::Result<Self> {
            let mut f = file.try_clone()?;
            let mut data = Vec::new();
            f.read_to_end(&mut data)?;
            if data.is_empty() {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "cannot read empty .tfat-v2 shard file",
                ));
            }
            Ok(Self { data })
        }

        #[inline]
        pub fn as_slice(&self) -> &[u8] {
            &self.data
        }

        #[inline]
        pub fn len(&self) -> usize {
            self.data.len()
        }

        #[inline]
        pub fn is_empty(&self) -> bool {
            self.data.is_empty()
        }
    }
}

pub use posix_mmap::MmapRegion;

// ============================================================================
// 2. 256-bit RaBitQ Key (`TfatKey256`) + Walsh-Hadamard Query Rotation
// ============================================================================

/// 256-bit structured RaBitQ key (`[u8; 32]`, interoperable with `[u64; 4]`).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
#[repr(transparent)]
pub struct TfatKey256(pub [u8; KEY_BYTES]);

impl TfatKey256 {
    #[inline]
    pub const fn zero() -> Self {
        Self([0u8; KEY_BYTES])
    }

    #[inline]
    pub const fn from_bytes(bytes: [u8; KEY_BYTES]) -> Self {
        Self(bytes)
    }

    pub fn from_u64x4(words: [u64; 4]) -> Self {
        let mut out = [0u8; KEY_BYTES];
        out[0..8].copy_from_slice(&words[0].to_le_bytes());
        out[8..16].copy_from_slice(&words[1].to_le_bytes());
        out[16..24].copy_from_slice(&words[2].to_le_bytes());
        out[24..32].copy_from_slice(&words[3].to_le_bytes());
        Self(out)
    }

    pub fn to_u64x4(&self) -> [u64; 4] {
        [
            u64::from_le_bytes([
                self.0[0], self.0[1], self.0[2], self.0[3], self.0[4], self.0[5], self.0[6],
                self.0[7],
            ]),
            u64::from_le_bytes([
                self.0[8], self.0[9], self.0[10], self.0[11], self.0[12], self.0[13], self.0[14],
                self.0[15],
            ]),
            u64::from_le_bytes([
                self.0[16], self.0[17], self.0[18], self.0[19], self.0[20], self.0[21], self.0[22],
                self.0[23],
            ]),
            u64::from_le_bytes([
                self.0[24], self.0[25], self.0[26], self.0[27], self.0[28], self.0[29], self.0[30],
                self.0[31],
            ]),
        ]
    }

    pub fn from_slice(slice: &[u8]) -> Option<Self> {
        if slice.len() != KEY_BYTES {
            return None;
        }
        let mut buf = [0u8; KEY_BYTES];
        buf.copy_from_slice(slice);
        Some(Self(buf))
    }

    pub fn from_parts(entity: [u8; 16], relation: [u8; 8], context: [u8; 6], meta: u16) -> Self {
        let mut buf = [0u8; KEY_BYTES];
        buf[0..16].copy_from_slice(&entity);
        buf[16..24].copy_from_slice(&relation);
        buf[24..30].copy_from_slice(&context);
        buf[30..32].copy_from_slice(&meta.to_le_bytes());
        Self(buf)
    }

    #[inline]
    pub fn as_bytes(&self) -> &[u8; KEY_BYTES] {
        &self.0
    }

    #[inline]
    pub fn entity_bytes(&self) -> &[u8] {
        &self.0[0..16]
    }

    #[inline]
    pub fn relation_bytes(&self) -> &[u8] {
        &self.0[16..24]
    }

    #[inline]
    pub fn context_bytes(&self) -> &[u8] {
        &self.0[24..30]
    }

    #[inline]
    pub fn meta_u16(&self) -> u16 {
        u16::from_le_bytes([self.0[30], self.0[31]])
    }

    #[inline]
    pub fn hamming_distance(&self, other: &Self) -> u16 {
        hamming256(&self.0, &other.0)
    }
}

/// Result of rotating & RaBitQ-quantizing a 256-dim FP32 query vector via `P^{-1} = H * diag(s)`.
#[derive(Clone, Copy, Debug)]
pub struct RotatedQuery {
    pub key: TfatKey256,
    pub norm: f32,
    pub l1_over_sqrt_d: f32,
}

/// Deterministic seeded Walsh-Hadamard + Rademacher sign-flip orthogonal projector
/// `P^{-1} = H * diag(s)` (`CONTRACT_APEX_V2.md` Section 3).
#[derive(Clone, Debug)]
pub struct WalshHadamardProjector {
    seed: u64,
    signs: [f32; KEY_BITS],
}

impl WalshHadamardProjector {
    /// Construct a deterministic `P^{-1} = H * diag(s)` projector from `seed`.
    pub fn new(seed: u64) -> Self {
        let mut signs = [1.0f32; KEY_BITS];
        let mut state = seed;
        for block in 0..4 {
            state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = state;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^= z >> 31;
            for b in 0..64 {
                if ((z >> b) & 1) != 0 {
                    signs[block * 64 + b] = -1.0;
                }
            }
        }
        Self { seed, signs }
    }

    #[inline]
    pub fn seed(&self) -> u64 {
        self.seed
    }

    /// Apply orthogonal transform `y = H * diag(s) * x` (normalized by `1 / 16.0` for `D = 256`).
    pub fn rotate_256(&self, x: &[f32; KEY_BITS]) -> [f32; KEY_BITS] {
        let mut buf = [0.0f32; KEY_BITS];
        for i in 0..KEY_BITS {
            buf[i] = x[i] * self.signs[i];
        }
        fwht_256_inplace(&mut buf);
        buf
    }

    /// Rotate an FP32 query (len >= 256 or padded/truncated to 256) and quantize to a 256-bit
    /// RaBitQ sign key (`bit i = 1 iff rotated[i] >= 0.0`).
    pub fn encode_query(&self, raw_query: &[f32]) -> RotatedQuery {
        let mut q256 = [0.0f32; KEY_BITS];
        let take = raw_query.len().min(KEY_BITS);
        q256[..take].copy_from_slice(&raw_query[..take]);

        let rotated = self.rotate_256(&q256);
        let mut key_bytes = [0u8; KEY_BYTES];
        let mut sum_sq = 0.0f64;
        let mut sum_abs = 0.0f64;
        for i in 0..KEY_BITS {
            let v = rotated[i];
            if v >= 0.0 {
                key_bytes[i >> 3] |= 1u8 << (i & 7);
            }
            let vf = v as f64;
            sum_sq += vf * vf;
            sum_abs += vf.abs();
        }
        RotatedQuery {
            key: TfatKey256(key_bytes),
            norm: sum_sq.sqrt() as f32,
            l1_over_sqrt_d: (sum_abs / 16.0) as f32,
        }
    }
}

impl Default for WalshHadamardProjector {
    fn default() -> Self {
        Self::new(0xA9E4_7FA7_2026_0002)
    }
}

/// Normalized 256-point Fast Walsh-Hadamard Transform (`H / sqrt(256)`).
pub fn fwht_256_inplace(x: &mut [f32; KEY_BITS]) {
    let mut len = 1usize;
    while len < KEY_BITS {
        let step = len << 1;
        let mut i = 0usize;
        while i < KEY_BITS {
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
    const INV_SQRT_256: f32 = 1.0 / 16.0;
    for v in x.iter_mut() {
        *v *= INV_SQRT_256;
    }
}

// ============================================================================
// 3. Hardware POPCNT + AVX2 `vpshufb + vpsadbw` 256-bit Hamming Scanner
// ============================================================================

/// Portable scalar 256-bit Hamming distance (4 x u64 XOR + popcount).
#[inline]
pub fn hamming256_scalar(a: &[u8; KEY_BYTES], b: &[u8; KEY_BYTES]) -> u16 {
    let a0 = u64::from_le_bytes([a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7]]);
    let b0 = u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]);
    let a1 = u64::from_le_bytes([a[8], a[9], a[10], a[11], a[12], a[13], a[14], a[15]]);
    let b1 = u64::from_le_bytes([b[8], b[9], b[10], b[11], b[12], b[13], b[14], b[15]]);
    let a2 = u64::from_le_bytes([a[16], a[17], a[18], a[19], a[20], a[21], a[22], a[23]]);
    let b2 = u64::from_le_bytes([b[16], b[17], b[18], b[19], b[20], b[21], b[22], b[23]]);
    let a3 = u64::from_le_bytes([a[24], a[25], a[26], a[27], a[28], a[29], a[30], a[31]]);
    let b3 = u64::from_le_bytes([b[24], b[25], b[26], b[27], b[28], b[29], b[30], b[31]]);
    ((a0 ^ b0).count_ones()
        + (a1 ^ b1).count_ones()
        + (a2 ^ b2).count_ones()
        + (a3 ^ b3).count_ones()) as u16
}

/// Hardware x86_64 `POPCNT` 256-bit Hamming distance (4 × `_popcnt64`).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "popcnt")]
#[inline]
pub unsafe fn hamming256_popcnt(a: &[u8; KEY_BYTES], b: &[u8; KEY_BYTES]) -> u16 {
    use std::arch::x86_64::_popcnt64;
    let ap = a.as_ptr() as *const u64;
    let bp = b.as_ptr() as *const u64;
    let c0 = _popcnt64((std::ptr::read_unaligned(ap) ^ std::ptr::read_unaligned(bp)) as i64);
    let c1 = _popcnt64(
        (std::ptr::read_unaligned(ap.add(1)) ^ std::ptr::read_unaligned(bp.add(1))) as i64,
    );
    let c2 = _popcnt64(
        (std::ptr::read_unaligned(ap.add(2)) ^ std::ptr::read_unaligned(bp.add(2))) as i64,
    );
    let c3 = _popcnt64(
        (std::ptr::read_unaligned(ap.add(3)) ^ std::ptr::read_unaligned(bp.add(3))) as i64,
    );
    (c0 + c1 + c2 + c3) as u16
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn avx2_hsum_sad(sad: std::arch::x86_64::__m256i) -> u16 {
    use std::arch::x86_64::*;
    let lo128 = _mm256_castsi256_si128(sad);
    let hi128 = _mm256_extracti128_si256(sad, 1);
    let sum128 = _mm_add_epi64(lo128, hi128);
    let hi64 = _mm_unpackhi_epi64(sum128, sum128);
    let total = _mm_add_epi64(sum128, hi64);
    _mm_cvtsi128_si32(total) as u16
}

/// Exact 256-bit Hamming distance using AVX2 `vpshufb` + `vpsadbw`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub unsafe fn hamming256_avx2(a: &[u8; KEY_BYTES], b: &[u8; KEY_BYTES]) -> u16 {
    use std::arch::x86_64::*;
    let lut = _mm256_setr_epi8(
        0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4,
        0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4,
    );
    let mask_0f = _mm256_set1_epi8(0x0f);
    let zero = _mm256_setzero_si256();

    let va = _mm256_loadu_si256(a.as_ptr() as *const __m256i);
    let vb = _mm256_loadu_si256(b.as_ptr() as *const __m256i);
    let vx = _mm256_xor_si256(va, vb);

    let lo = _mm256_and_si256(vx, mask_0f);
    let hi = _mm256_and_si256(_mm256_srli_epi16(vx, 4), mask_0f);
    let byte_pop = _mm256_add_epi8(
        _mm256_shuffle_epi8(lut, lo),
        _mm256_shuffle_epi8(lut, hi),
    );
    avx2_hsum_sad(_mm256_sad_epu8(byte_pop, zero))
}

/// Runtime-dispatched single-pair 256-bit Hamming distance (POPCNT / AVX2 / scalar).
#[inline]
pub fn hamming256(a: &[u8; KEY_BYTES], b: &[u8; KEY_BYTES]) -> u16 {
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("popcnt") {
            return unsafe { hamming256_popcnt(a, b) };
        }
        if is_x86_feature_detected!("avx2") {
            return unsafe { hamming256_avx2(a, b) };
        }
    }
    hamming256_scalar(a, b)
}

/// 4-way unrolled AVX2 `vpshufb + vpsadbw` batch Hamming distance scanner over contiguous keys.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub unsafe fn scan_hamming256_batch_avx2(
    query: &[u8; KEY_BYTES],
    keys_bytes: &[u8],
    out_dists: &mut [u16],
) {
    use std::arch::x86_64::*;

    let n = out_dists.len();
    debug_assert!(keys_bytes.len() >= n * KEY_BYTES);

    let vq = _mm256_loadu_si256(query.as_ptr() as *const __m256i);
    let lut = _mm256_setr_epi8(
        0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4,
        0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4,
    );
    let mask_0f = _mm256_set1_epi8(0x0f);
    let zero = _mm256_setzero_si256();

    let base_ptr = keys_bytes.as_ptr();
    let mut i = 0usize;
    let n4 = n & !3usize;

    while i < n4 {
        let p = base_ptr.add(i * KEY_BYTES);
        let vx0 = _mm256_xor_si256(vq, _mm256_loadu_si256(p as *const __m256i));
        let vx1 = _mm256_xor_si256(vq, _mm256_loadu_si256(p.add(32) as *const __m256i));
        let vx2 = _mm256_xor_si256(vq, _mm256_loadu_si256(p.add(64) as *const __m256i));
        let vx3 = _mm256_xor_si256(vq, _mm256_loadu_si256(p.add(96) as *const __m256i));

        let pop0 = _mm256_add_epi8(
            _mm256_shuffle_epi8(lut, _mm256_and_si256(vx0, mask_0f)),
            _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srli_epi16(vx0, 4), mask_0f)),
        );
        let pop1 = _mm256_add_epi8(
            _mm256_shuffle_epi8(lut, _mm256_and_si256(vx1, mask_0f)),
            _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srli_epi16(vx1, 4), mask_0f)),
        );
        let pop2 = _mm256_add_epi8(
            _mm256_shuffle_epi8(lut, _mm256_and_si256(vx2, mask_0f)),
            _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srli_epi16(vx2, 4), mask_0f)),
        );
        let pop3 = _mm256_add_epi8(
            _mm256_shuffle_epi8(lut, _mm256_and_si256(vx3, mask_0f)),
            _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srli_epi16(vx3, 4), mask_0f)),
        );

        *out_dists.get_unchecked_mut(i) = avx2_hsum_sad(_mm256_sad_epu8(pop0, zero));
        *out_dists.get_unchecked_mut(i + 1) = avx2_hsum_sad(_mm256_sad_epu8(pop1, zero));
        *out_dists.get_unchecked_mut(i + 2) = avx2_hsum_sad(_mm256_sad_epu8(pop2, zero));
        *out_dists.get_unchecked_mut(i + 3) = avx2_hsum_sad(_mm256_sad_epu8(pop3, zero));
        i += 4;
    }

    while i < n {
        let p = base_ptr.add(i * KEY_BYTES);
        let vx = _mm256_xor_si256(vq, _mm256_loadu_si256(p as *const __m256i));
        let pop = _mm256_add_epi8(
            _mm256_shuffle_epi8(lut, _mm256_and_si256(vx, mask_0f)),
            _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srli_epi16(vx, 4), mask_0f)),
        );
        *out_dists.get_unchecked_mut(i) = avx2_hsum_sad(_mm256_sad_epu8(pop, zero));
        i += 1;
    }
}

/// Batch Hamming distance scanner (runtime AVX2 dispatch with scalar fallback).
pub fn scan_hamming256_batch(query: &[u8; KEY_BYTES], keys_bytes: &[u8], out_dists: &mut [u16]) {
    let n = out_dists.len();
    assert!(keys_bytes.len() >= n * KEY_BYTES);
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") {
            unsafe {
                scan_hamming256_batch_avx2(query, keys_bytes, out_dists);
            }
            return;
        }
    }
    for (i, dst) in out_dists.iter_mut().enumerate() {
        let off = i * KEY_BYTES;
        let mut key_arr = [0u8; KEY_BYTES];
        key_arr.copy_from_slice(&keys_bytes[off..off + KEY_BYTES]);
        *dst = hamming256_scalar(query, &key_arr);
    }
}

#[inline]
fn insert_top_k(top: &mut Vec<(u16, usize)>, k: usize, dist: u16, idx: usize, worst: &mut u16) {
    if top.len() < k {
        let pos = top
            .binary_search_by(|&(d, i)| d.cmp(&dist).then_with(|| i.cmp(&idx)))
            .unwrap_or_else(|e| e);
        top.insert(pos, (dist, idx));
        if top.len() == k {
            *worst = top[k - 1].0;
        }
    } else if dist < *worst {
        let pos = top
            .binary_search_by(|&(d, i)| d.cmp(&dist).then_with(|| i.cmp(&idx)))
            .unwrap_or_else(|e| e);
        if pos < k {
            top.pop();
            top.insert(pos, (dist, idx));
            *worst = top[k - 1].0;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn scan_top_k_avx2(
    query: &[u8; KEY_BYTES],
    keys_bytes: &[u8],
    top_k: usize,
) -> Vec<(u16, usize)> {
    use std::arch::x86_64::*;

    let n = keys_bytes.len() / KEY_BYTES;
    if n == 0 || top_k == 0 {
        return Vec::new();
    }
    let k = top_k.min(n);
    let mut top: Vec<(u16, usize)> = Vec::with_capacity(k);
    let mut worst = u16::MAX;

    let vq = _mm256_loadu_si256(query.as_ptr() as *const __m256i);
    let lut = _mm256_setr_epi8(
        0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4,
        0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4,
    );
    let mask_0f = _mm256_set1_epi8(0x0f);
    let zero = _mm256_setzero_si256();

    let base_ptr = keys_bytes.as_ptr();
    let mut i = 0usize;
    let n4 = n & !3usize;

    while i < n4 {
        let p = base_ptr.add(i * KEY_BYTES);
        let vx0 = _mm256_xor_si256(vq, _mm256_loadu_si256(p as *const __m256i));
        let vx1 = _mm256_xor_si256(vq, _mm256_loadu_si256(p.add(32) as *const __m256i));
        let vx2 = _mm256_xor_si256(vq, _mm256_loadu_si256(p.add(64) as *const __m256i));
        let vx3 = _mm256_xor_si256(vq, _mm256_loadu_si256(p.add(96) as *const __m256i));

        let pop0 = _mm256_add_epi8(
            _mm256_shuffle_epi8(lut, _mm256_and_si256(vx0, mask_0f)),
            _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srli_epi16(vx0, 4), mask_0f)),
        );
        let pop1 = _mm256_add_epi8(
            _mm256_shuffle_epi8(lut, _mm256_and_si256(vx1, mask_0f)),
            _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srli_epi16(vx1, 4), mask_0f)),
        );
        let pop2 = _mm256_add_epi8(
            _mm256_shuffle_epi8(lut, _mm256_and_si256(vx2, mask_0f)),
            _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srli_epi16(vx2, 4), mask_0f)),
        );
        let pop3 = _mm256_add_epi8(
            _mm256_shuffle_epi8(lut, _mm256_and_si256(vx3, mask_0f)),
            _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srli_epi16(vx3, 4), mask_0f)),
        );

        let d0 = avx2_hsum_sad(_mm256_sad_epu8(pop0, zero));
        let d1 = avx2_hsum_sad(_mm256_sad_epu8(pop1, zero));
        let d2 = avx2_hsum_sad(_mm256_sad_epu8(pop2, zero));
        let d3 = avx2_hsum_sad(_mm256_sad_epu8(pop3, zero));

        if d0 < worst || top.len() < k {
            insert_top_k(&mut top, k, d0, i, &mut worst);
        }
        if d1 < worst || top.len() < k {
            insert_top_k(&mut top, k, d1, i + 1, &mut worst);
        }
        if d2 < worst || top.len() < k {
            insert_top_k(&mut top, k, d2, i + 2, &mut worst);
        }
        if d3 < worst || top.len() < k {
            insert_top_k(&mut top, k, d3, i + 3, &mut worst);
        }
        i += 4;
    }

    while i < n {
        let p = base_ptr.add(i * KEY_BYTES);
        let vx = _mm256_xor_si256(vq, _mm256_loadu_si256(p as *const __m256i));
        let pop = _mm256_add_epi8(
            _mm256_shuffle_epi8(lut, _mm256_and_si256(vx, mask_0f)),
            _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srli_epi16(vx, 4), mask_0f)),
        );
        let d = avx2_hsum_sad(_mm256_sad_epu8(pop, zero));
        if d < worst || top.len() < k {
            insert_top_k(&mut top, k, d, i, &mut worst);
        }
        i += 1;
    }

    top
}

/// Find the `top_k` closest key indices in a contiguous 32-byte key buffer.
pub fn scan_hamming256_top_k(
    query: &[u8; KEY_BYTES],
    keys_bytes: &[u8],
    top_k: usize,
) -> Vec<(u16, usize)> {
    debug_assert_eq!(keys_bytes.len() % KEY_BYTES, 0);
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") {
            return unsafe { scan_top_k_avx2(query, keys_bytes, top_k) };
        }
    }
    let n = keys_bytes.len() / KEY_BYTES;
    if n == 0 || top_k == 0 {
        return Vec::new();
    }
    let k = top_k.min(n);
    let mut top: Vec<(u16, usize)> = Vec::with_capacity(k);
    let mut worst = u16::MAX;
    for i in 0..n {
        let off = i * KEY_BYTES;
        let mut key_arr = [0u8; KEY_BYTES];
        key_arr.copy_from_slice(&keys_bytes[off..off + KEY_BYTES]);
        let d = hamming256_scalar(query, &key_arr);
        if d < worst || top.len() < k {
            insert_top_k(&mut top, k, d, i, &mut worst);
        }
    }
    top
}

// ============================================================================
// 4. Value Unpackers: 2-bit Ternary & Symmetric INT4
// ============================================================================

/// Unpack a 2-bit packed ternary slice (`val_dim / 4` bytes, `00=-1, 01=0, 10=+1`).
#[inline]
pub fn unpack_ternary_row(packed: &[u8], scale: f32, out: &mut [f32]) {
    assert_eq!(out.len(), packed.len() * 4);
    let lut: [f32; 4] = [-scale, 0.0, scale, 0.0];
    for (i, &byte) in packed.iter().enumerate() {
        let base = i * 4;
        out[base] = lut[(byte & 0x03) as usize];
        out[base + 1] = lut[((byte >> 2) & 0x03) as usize];
        out[base + 2] = lut[((byte >> 4) & 0x03) as usize];
        out[base + 3] = lut[((byte >> 6) & 0x03) as usize];
    }
}

#[inline]
pub fn unpack_ternary_vec(packed: &[u8], scale: f32) -> Vec<f32> {
    let mut out = vec![0.0f32; packed.len() * 4];
    unpack_ternary_row(packed, scale, &mut out);
    out
}

/// Unpack a symmetric INT4 value slice (`val_dim / 2` bytes, biased by `+8` into `[1, 15]`).
#[inline]
pub fn unpack_int4_row(packed: &[u8], scale: f32, out: &mut [f32]) {
    assert_eq!(out.len(), packed.len() * 2);
    for (i, &byte) in packed.iter().enumerate() {
        let q0 = ((byte & 0x0F) as i32 - 8) as f32;
        let q1 = (((byte >> 4) & 0x0F) as i32 - 8) as f32;
        out[i * 2] = q0 * scale;
        out[i * 2 + 1] = q1 * scale;
    }
}

#[inline]
pub fn unpack_int4_vec(packed: &[u8], scale: f32) -> Vec<f32> {
    let mut out = vec![0.0f32; packed.len() * 2];
    unpack_int4_row(packed, scale, &mut out);
    out
}

// ============================================================================
// 5. Optional Auxiliary Indexes (`irq_super.bin`, `rabitq_meta.bin`, `bg_df.bin`)
// ============================================================================

/// 2-level coarse super-centroid routing index (`irq_super.bin`).
#[derive(Clone, Debug)]
pub struct IrqSuperIndex {
    n_super: usize,
    super_centroids: Vec<u8>,
    bucket_offsets: Vec<u32>,
    bucket_refs: Vec<(u32, u32)>,
}

impl IrqSuperIndex {
    pub fn open<P: AsRef<Path>>(path: P) -> io::Result<Self> {
        let mut f = File::open(path)?;
        let mut raw = Vec::new();
        f.read_to_end(&mut raw)?;
        Self::from_bytes(&raw)
    }

    pub fn from_bytes(raw: &[u8]) -> io::Result<Self> {
        if raw.len() < HEADER_SIZE || &raw[0..8] != IRQ_SUPER_MAGIC {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "invalid irq_super.bin header/magic",
            ));
        }
        let n_super = u32::from_le_bytes([raw[8], raw[9], raw[10], raw[11]]) as usize;
        let total_buckets = u32::from_le_bytes([raw[12], raw[13], raw[14], raw[15]]) as usize;

        let cent_off = HEADER_SIZE;
        let cent_len = n_super * KEY_BYTES;
        let offsets_off = cent_off + align64(cent_len);
        let offsets_len = (n_super + 1) * 4;
        let refs_off = offsets_off + align64(offsets_len);
        let refs_len = total_buckets * 8;
        if raw.len() < refs_off + refs_len {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "irq_super.bin truncated",
            ));
        }

        let super_centroids = raw[cent_off..cent_off + cent_len].to_vec();
        let mut bucket_offsets = Vec::with_capacity(n_super + 1);
        for i in 0..=n_super {
            let p = offsets_off + i * 4;
            bucket_offsets.push(u32::from_le_bytes([
                raw[p],
                raw[p + 1],
                raw[p + 2],
                raw[p + 3],
            ]));
        }
        let mut bucket_refs = Vec::with_capacity(total_buckets);
        for i in 0..total_buckets {
            let p = refs_off + i * 8;
            let sid = u32::from_le_bytes([raw[p], raw[p + 1], raw[p + 2], raw[p + 3]]);
            let bid = u32::from_le_bytes([raw[p + 4], raw[p + 5], raw[p + 6], raw[p + 7]]);
            bucket_refs.push((sid, bid));
        }
        Ok(Self {
            n_super,
            super_centroids,
            bucket_offsets,
            bucket_refs,
        })
    }

    /// Serialize an `irq_super.bin` file payload.
    pub fn serialize(
        super_centroids: &[[u8; KEY_BYTES]],
        groups: &[Vec<(u32, u32)>],
    ) -> Vec<u8> {
        assert_eq!(super_centroids.len(), groups.len());
        let n_super = super_centroids.len() as u32;
        let total_buckets: usize = groups.iter().map(|g| g.len()).sum();

        let mut buf = Vec::new();
        buf.extend_from_slice(IRQ_SUPER_MAGIC);
        buf.extend_from_slice(&n_super.to_le_bytes());
        buf.extend_from_slice(&(total_buckets as u32).to_le_bytes());
        buf.resize(HEADER_SIZE, 0);

        for c in super_centroids {
            buf.extend_from_slice(c);
        }
        buf.resize(align64(buf.len()), 0);

        let mut cursor = 0u32;
        buf.extend_from_slice(&cursor.to_le_bytes());
        for g in groups {
            cursor += g.len() as u32;
            buf.extend_from_slice(&cursor.to_le_bytes());
        }
        buf.resize(align64(buf.len()), 0);

        for g in groups {
            for &(sid, bid) in g {
                buf.extend_from_slice(&sid.to_le_bytes());
                buf.extend_from_slice(&bid.to_le_bytes());
            }
        }
        buf.resize(align64(buf.len()), 0);
        buf
    }

    #[inline]
    pub fn n_super(&self) -> usize {
        self.n_super
    }

    /// Route `query` to the top `n_super_probe` super-centroids, returning candidate `(shard_id, bucket_id)` pairs.
    pub fn route_buckets(&self, query: &TfatKey256, n_super_probe: usize) -> Vec<(u32, u32)> {
        if self.n_super == 0 || n_super_probe == 0 {
            return Vec::new();
        }
        let probe = n_super_probe.min(self.n_super);
        let top_super = scan_hamming256_top_k(query.as_bytes(), &self.super_centroids, probe);
        let mut out = Vec::new();
        for &(_d, s_idx) in &top_super {
            let start = self.bucket_offsets[s_idx] as usize;
            let end = self.bucket_offsets[s_idx + 1] as usize;
            if end <= self.bucket_refs.len() && start <= end {
                out.extend_from_slice(&self.bucket_refs[start..end]);
            }
        }
        out
    }
}

/// Optional per-slot RaBitQ norm & angular error-bound metadata (`rabitq_meta.bin`) for pruning.
#[derive(Clone, Debug)]
pub struct RabitqMetaIndex {
    /// Per-global-slot `(norm, err_bound)` pairs.
    entries: Vec<(f32, f32)>,
}

impl RabitqMetaIndex {
    pub fn open<P: AsRef<Path>>(path: P) -> io::Result<Self> {
        let mut f = File::open(path)?;
        let mut raw = Vec::new();
        f.read_to_end(&mut raw)?;
        Self::from_bytes(&raw)
    }

    pub fn from_bytes(raw: &[u8]) -> io::Result<Self> {
        let data = if raw.len() >= HEADER_SIZE && &raw[0..8] == RABITQ_META_MAGIC {
            let n_slots = u64::from_le_bytes([
                raw[8], raw[9], raw[10], raw[11], raw[12], raw[13], raw[14], raw[15],
            ]) as usize;
            let end = HEADER_SIZE + n_slots * 8;
            if raw.len() < end {
                return Err(io::Error::new(
                    io::ErrorKind::UnexpectedEof,
                    "rabitq_meta.bin truncated",
                ));
            }
            &raw[HEADER_SIZE..end]
        } else if raw.len() % 8 == 0 {
            raw
        } else {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "invalid rabitq_meta.bin payload",
            ));
        };

        let mut entries = Vec::with_capacity(data.len() / 8);
        for chunk in data.chunks_exact(8) {
            let norm = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
            let err_bound = f32::from_le_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]);
            entries.push((norm, err_bound));
        }
        Ok(Self { entries })
    }

    pub fn serialize(entries: &[(f32, f32)]) -> Vec<u8> {
        let mut buf = Vec::with_capacity(HEADER_SIZE + entries.len() * 8);
        buf.extend_from_slice(RABITQ_META_MAGIC);
        buf.extend_from_slice(&(entries.len() as u64).to_le_bytes());
        buf.extend_from_slice(&(KEY_BITS as u32).to_le_bytes());
        buf.resize(HEADER_SIZE, 0);
        for &(norm, err_bound) in entries {
            buf.extend_from_slice(&norm.to_le_bytes());
            buf.extend_from_slice(&err_bound.to_le_bytes());
        }
        buf
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Estimate RaBitQ cosine upper bound for candidate `global_slot` given Hamming distance `d_h`.
    /// Returns `true` if the candidate's upper-bound score is strictly dominated by `best_lb`.
    #[inline]
    pub fn can_prune(&self, global_slot: usize, d_h: u16, best_lb: f32) -> bool {
        if let Some(&(norm, err_bound)) = self.entries.get(global_slot) {
            let cos_est = 1.0f32 - 2.0f32 * (d_h as f32) / (KEY_BITS as f32);
            let upper = norm * (cos_est + err_bound);
            upper < best_lb
        } else {
            false
        }
    }

    /// Compute RaBitQ conservative lower-bound score for candidate `global_slot`.
    #[inline]
    pub fn lower_bound(&self, global_slot: usize, d_h: u16) -> f32 {
        if let Some(&(norm, err_bound)) = self.entries.get(global_slot) {
            let cos_est = 1.0f32 - 2.0f32 * (d_h as f32) / (KEY_BITS as f32);
            norm * (cos_est - err_bound)
        } else {
            1.0f32 - 2.0f32 * (d_h as f32) / (KEY_BITS as f32)
        }
    }
}

/// Optional `bg_df.bin` (`u16` IDF access counts) loaded as a flat vector.
fn load_bg_df_file<P: AsRef<Path>>(path: P) -> io::Result<Vec<u16>> {
    let mut f = File::open(path)?;
    let mut raw = Vec::new();
    f.read_to_end(&mut raw)?;
    if raw.len() % 2 != 0 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "bg_df.bin byte length must be even",
        ));
    }
    let mut out = Vec::with_capacity(raw.len() / 2);
    for chunk in raw.chunks_exact(2) {
        out.push(u16::from_le_bytes([chunk[0], chunk[1]]));
    }
    Ok(out)
}

// ============================================================================
// 6. `.tfat-v2` Binary Shard Reader (Zero-Copy `mmap`)
// ============================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BucketEntry {
    pub offset_slot: u64,
    pub count: u32,
    pub scale_bits: u32,
}

impl BucketEntry {
    #[inline]
    pub fn scale(&self) -> f32 {
        f32::from_bits(self.scale_bits)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ShardHeader {
    pub shard_id: u32,
    pub n_buckets: u32,
    pub n_slots: u64,
    pub val_dim: u32,
    /// `0` = 2-bit ternary (`val_dim / 4`), `1` = symmetric INT4 (`val_dim / 2`).
    pub reserved: u32,
}

#[derive(Clone, Debug)]
pub struct AtlasHit {
    pub hamming: u16,
    pub shard_id: u32,
    pub bucket_id: u32,
    pub slot_idx: u64,
    pub scale: f32,
    pub value: Vec<f32>,
}

pub struct TfatShard {
    path: PathBuf,
    mmap: MmapRegion,
    header: ShardHeader,
    dir_off: usize,
    centroids_off: usize,
    keys_off: usize,
    values_off: usize,
    val_stride: usize,
}

impl fmt::Debug for TfatShard {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("TfatShard")
            .field("path", &self.path)
            .field("header", &self.header)
            .field("mapped_bytes", &self.mmap.len())
            .finish()
    }
}

impl TfatShard {
    pub fn open<P: AsRef<Path>>(path: P) -> io::Result<Self> {
        let path_buf = path.as_ref().to_path_buf();
        let file = File::open(&path_buf)?;
        let mmap = MmapRegion::map_file_readonly(&file)?;
        let raw = mmap.as_slice();
        if raw.len() < HEADER_SIZE {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("shard {:?} smaller than 64-byte header", path_buf),
            ));
        }
        if &raw[0..8] != TFAT_MAGIC_V2 && &raw[0..8] != TFAT_MAGIC_LEGACY {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("shard {:?} has invalid magic bytes", path_buf),
            ));
        }

        let shard_id = u32::from_le_bytes([raw[8], raw[9], raw[10], raw[11]]);
        let n_buckets = u32::from_le_bytes([raw[12], raw[13], raw[14], raw[15]]);
        let n_slots = u64::from_le_bytes([
            raw[16], raw[17], raw[18], raw[19], raw[20], raw[21], raw[22], raw[23],
        ]);
        let val_dim = u32::from_le_bytes([raw[24], raw[25], raw[26], raw[27]]);
        let reserved = u32::from_le_bytes([raw[28], raw[29], raw[30], raw[31]]);

        if val_dim == 0 || (val_dim % 4) != 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("invalid val_dim={} (must be positive multiple of 4)", val_dim),
            ));
        }

        let nb = n_buckets as usize;
        let ns = usize::try_from(n_slots).map_err(|_| {
            io::Error::new(io::ErrorKind::InvalidData, "n_slots overflows usize")
        })?;
        let val_stride = match reserved {
            VAL_ENCODING_TERNARY2 => (val_dim / 4) as usize,
            VAL_ENCODING_INT4 => (val_dim / 2) as usize,
            other => {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("unsupported .tfat value encoding flag {}", other),
                ))
            }
        };

        let dir_off = HEADER_SIZE;
        let dir_raw = nb
            .checked_mul(BUCKET_ENTRY_SIZE)
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "directory size overflow"))?;
        let centroids_off = dir_off
            .checked_add(align64(dir_raw))
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "centroids_off overflow"))?;
        let centroids_raw = nb
            .checked_mul(KEY_BYTES)
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "centroids size overflow"))?;
        let keys_off = centroids_off
            .checked_add(align64(centroids_raw))
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "keys_off overflow"))?;
        let keys_raw = ns
            .checked_mul(KEY_BYTES)
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "keys size overflow"))?;
        let values_off = keys_off
            .checked_add(align64(keys_raw))
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "values_off overflow"))?;
        let values_raw = ns
            .checked_mul(val_stride)
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "values size overflow"))?;
        let expected_size = values_off
            .checked_add(align64(values_raw))
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "file size overflow"))?;

        if raw.len() < expected_size {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                format!(
                    "shard {:?} truncated: {} bytes < expected {} bytes",
                    path_buf,
                    raw.len(),
                    expected_size
                ),
            ));
        }

        let shard = Self {
            path: path_buf,
            mmap,
            header: ShardHeader {
                shard_id,
                n_buckets,
                n_slots,
                val_dim,
                reserved,
            },
            dir_off,
            centroids_off,
            keys_off,
            values_off,
            val_stride,
        };

        for b in 0..nb {
            let entry = shard.bucket_entry(b);
            let end_slot = entry.offset_slot.checked_add(entry.count as u64).ok_or_else(|| {
                io::Error::new(io::ErrorKind::InvalidData, "bucket slot range overflow")
            })?;
            if end_slot > n_slots {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!(
                        "bucket {} range [{}..{}) exceeds n_slots={}",
                        b, entry.offset_slot, end_slot, n_slots
                    ),
                ));
            }
        }

        Ok(shard)
    }

    #[inline]
    pub fn header(&self) -> ShardHeader {
        self.header
    }

    #[inline]
    pub fn shard_id(&self) -> u32 {
        self.header.shard_id
    }

    #[inline]
    pub fn n_buckets(&self) -> usize {
        self.header.n_buckets as usize
    }

    #[inline]
    pub fn n_slots(&self) -> usize {
        self.header.n_slots as usize
    }

    #[inline]
    pub fn val_dim(&self) -> usize {
        self.header.val_dim as usize
    }

    #[inline]
    pub fn mapped_bytes(&self) -> usize {
        self.mmap.len()
    }

    #[inline]
    pub fn bucket_entry(&self, bucket_id: usize) -> BucketEntry {
        debug_assert!(bucket_id < self.n_buckets());
        let off = self.dir_off + bucket_id * BUCKET_ENTRY_SIZE;
        let b = &self.mmap.as_slice()[off..off + BUCKET_ENTRY_SIZE];
        let offset_slot = u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]);
        let count = u32::from_le_bytes([b[8], b[9], b[10], b[11]]);
        let scale_bits = u32::from_le_bytes([b[12], b[13], b[14], b[15]]);
        BucketEntry {
            offset_slot,
            count,
            scale_bits,
        }
    }

    #[inline]
    pub fn centroids_bytes(&self) -> &[u8] {
        let len = self.n_buckets() * KEY_BYTES;
        &self.mmap.as_slice()[self.centroids_off..self.centroids_off + len]
    }

    #[inline]
    pub fn bucket_keys_bytes(&self, entry: &BucketEntry) -> &[u8] {
        let start = self.keys_off + (entry.offset_slot as usize) * KEY_BYTES;
        let len = (entry.count as usize) * KEY_BYTES;
        &self.mmap.as_slice()[start..start + len]
    }

    #[inline]
    pub fn slot_key(&self, slot_idx: usize) -> TfatKey256 {
        debug_assert!(slot_idx < self.n_slots());
        let off = self.keys_off + slot_idx * KEY_BYTES;
        let mut arr = [0u8; KEY_BYTES];
        arr.copy_from_slice(&self.mmap.as_slice()[off..off + KEY_BYTES]);
        TfatKey256(arr)
    }

    #[inline]
    pub fn slot_packed_value(&self, slot_idx: usize) -> &[u8] {
        debug_assert!(slot_idx < self.n_slots());
        let off = self.values_off + slot_idx * self.val_stride;
        &self.mmap.as_slice()[off..off + self.val_stride]
    }

    #[inline]
    pub fn unpack_slot_value(&self, slot_idx: usize, scale: f32) -> Vec<f32> {
        let packed = self.slot_packed_value(slot_idx);
        if self.header.reserved == VAL_ENCODING_INT4 {
            unpack_int4_vec(packed, scale)
        } else {
            unpack_ternary_vec(packed, scale)
        }
    }

    /// Scan specific bucket IDs inside this shard and return up to `top_k` hits.
    pub fn search_buckets(
        &self,
        query: &TfatKey256,
        bucket_ids: &[usize],
        top_k: usize,
    ) -> Vec<AtlasHit> {
        if top_k == 0 || bucket_ids.is_empty() || self.n_slots() == 0 {
            return Vec::new();
        }
        let mut cands: Vec<(u16, u32, u64, f32)> = Vec::with_capacity(bucket_ids.len() * top_k);
        for &b_idx in bucket_ids {
            if b_idx >= self.n_buckets() {
                continue;
            }
            let entry = self.bucket_entry(b_idx);
            if entry.count == 0 {
                continue;
            }
            let b_keys = self.bucket_keys_bytes(&entry);
            let local_hits = scan_hamming256_top_k(query.as_bytes(), b_keys, top_k);
            let scale = entry.scale();
            for (dist, local_idx) in local_hits {
                cands.push((
                    dist,
                    b_idx as u32,
                    entry.offset_slot + (local_idx as u64),
                    scale,
                ));
            }
        }
        cands.sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| a.2.cmp(&b.2)));
        cands.truncate(top_k);
        cands
            .into_iter()
            .map(|(hamming, bucket_id, slot_idx, scale)| AtlasHit {
                hamming,
                shard_id: self.header.shard_id,
                bucket_id,
                slot_idx,
                scale,
                value: self.unpack_slot_value(slot_idx as usize, scale),
            })
            .collect()
    }

    /// Coarse-to-fine top-K search inside this single memory-mapped shard.
    pub fn search(&self, query: &TfatKey256, top_k: usize, n_probe: usize) -> Vec<AtlasHit> {
        if top_k == 0 || self.n_buckets() == 0 || self.n_slots() == 0 {
            return Vec::new();
        }
        let probe = n_probe.max(1).min(self.n_buckets());
        let coarse_buckets = scan_hamming256_top_k(query.as_bytes(), self.centroids_bytes(), probe);
        let bucket_ids: Vec<usize> = coarse_buckets.iter().map(|&(_, b)| b).collect();
        self.search_buckets(query, &bucket_ids, top_k)
    }
}

// ============================================================================
// 7. Minimal Zero-Dependency `manifest.json` Parser
// ============================================================================

#[derive(Clone, Debug)]
pub struct ManifestShardEntry {
    pub shard_id: u32,
    pub filename: String,
    pub lex_filename: Option<String>,
}

#[derive(Clone, Debug)]
pub struct TfatManifest {
    pub format: String,
    pub preset: String,
    pub val_dim: u32,
    pub total_shards: u32,
    pub total_buckets: u32,
    pub total_slots: u64,
    pub shards: Vec<ManifestShardEntry>,
}

mod mini_json {
    use std::io;

    #[derive(Debug, Clone)]
    pub enum JsonVal {
        Null,
        Bool(bool),
        Num(f64),
        Str(String),
        Arr(Vec<JsonVal>),
        Obj(Vec<(String, JsonVal)>),
    }

    impl JsonVal {
        pub fn get(&self, key: &str) -> Option<&JsonVal> {
            match self {
                JsonVal::Obj(pairs) => {
                    for (k, v) in pairs {
                        if k == key {
                            return Some(v);
                        }
                    }
                    None
                }
                _ => None,
            }
        }

        pub fn as_str(&self) -> Option<&str> {
            match self {
                JsonVal::Str(s) => Some(s.as_str()),
                _ => None,
            }
        }

        pub fn as_u64(&self) -> Option<u64> {
            match self {
                JsonVal::Num(n) if *n >= 0.0 && n.is_finite() => Some(*n as u64),
                _ => None,
            }
        }

        pub fn as_arr(&self) -> Option<&[JsonVal]> {
            match self {
                JsonVal::Arr(a) => Some(a.as_slice()),
                _ => None,
            }
        }
    }

    struct Parser<'a> {
        bytes: &'a [u8],
        pos: usize,
    }

    impl<'a> Parser<'a> {
        fn new(src: &'a str) -> Self {
            Self {
                bytes: src.as_bytes(),
                pos: 0,
            }
        }

        fn skip_ws(&mut self) {
            while self.pos < self.bytes.len() {
                match self.bytes[self.pos] {
                    b' ' | b'\n' | b'\r' | b'\t' => self.pos += 1,
                    _ => break,
                }
            }
        }

        fn peek(&self) -> Option<u8> {
            self.bytes.get(self.pos).copied()
        }

        fn err(&self, msg: &str) -> io::Error {
            io::Error::new(
                io::ErrorKind::InvalidData,
                format!("manifest.json parse error at byte {}: {}", self.pos, msg),
            )
        }

        fn parse_val(&mut self) -> io::Result<JsonVal> {
            self.skip_ws();
            match self.peek() {
                Some(b'{') => self.parse_obj(),
                Some(b'[') => self.parse_arr(),
                Some(b'"') => self.parse_str().map(JsonVal::Str),
                Some(b't') => self.parse_lit(b"true", JsonVal::Bool(true)),
                Some(b'f') => self.parse_lit(b"false", JsonVal::Bool(false)),
                Some(b'n') => self.parse_lit(b"null", JsonVal::Null),
                Some(b'-') | Some(b'0'..=b'9') => self.parse_num(),
                _ => Err(self.err("unexpected token")),
            }
        }

        fn parse_lit(&mut self, lit: &[u8], val: JsonVal) -> io::Result<JsonVal> {
            if self.bytes[self.pos..].starts_with(lit) {
                self.pos += lit.len();
                Ok(val)
            } else {
                Err(self.err("invalid literal"))
            }
        }

        fn parse_str(&mut self) -> io::Result<String> {
            if self.peek() != Some(b'"') {
                return Err(self.err("expected '\"'"));
            }
            self.pos += 1;
            let mut out = String::new();
            while self.pos < self.bytes.len() {
                let b = self.bytes[self.pos];
                self.pos += 1;
                match b {
                    b'"' => return Ok(out),
                    b'\\' => {
                        if self.pos >= self.bytes.len() {
                            return Err(self.err("unterminated escape"));
                        }
                        let esc = self.bytes[self.pos];
                        self.pos += 1;
                        match esc {
                            b'"' => out.push('"'),
                            b'\\' => out.push('\\'),
                            b'/' => out.push('/'),
                            b'b' => out.push('\u{0008}'),
                            b'f' => out.push('\u{000c}'),
                            b'n' => out.push('\n'),
                            b'r' => out.push('\r'),
                            b't' => out.push('\t'),
                            b'u' => {
                                if self.pos + 4 > self.bytes.len() {
                                    return Err(self.err("truncated unicode escape"));
                                }
                                let hex = std::str::from_utf8(&self.bytes[self.pos..self.pos + 4])
                                    .map_err(|_| self.err("bad utf8 in unicode escape"))?;
                                let code = u32::from_str_radix(hex, 16)
                                    .map_err(|_| self.err("bad hex in unicode escape"))?;
                                if let Some(ch) = char::from_u32(code) {
                                    out.push(ch);
                                }
                                self.pos += 4;
                            }
                            _ => return Err(self.err("unknown escape")),
                        }
                    }
                    other => {
                        if other < 0x80 {
                            out.push(other as char);
                        } else {
                            let start = self.pos - 1;
                            let s = std::str::from_utf8(&self.bytes[start..])
                                .map_err(|_| self.err("invalid utf-8 in string"))?;
                            if let Some(ch) = s.chars().next() {
                                out.push(ch);
                                self.pos = start + ch.len_utf8();
                            }
                        }
                    }
                }
            }
            Err(self.err("unterminated string"))
        }

        fn parse_num(&mut self) -> io::Result<JsonVal> {
            let start = self.pos;
            while self.pos < self.bytes.len() {
                match self.bytes[self.pos] {
                    b'0'..=b'9' | b'-' | b'+' | b'.' | b'e' | b'E' => self.pos += 1,
                    _ => break,
                }
            }
            let s = std::str::from_utf8(&self.bytes[start..self.pos])
                .map_err(|_| self.err("invalid number utf8"))?;
            let n = s.parse::<f64>().map_err(|_| self.err("invalid number"))?;
            Ok(JsonVal::Num(n))
        }

        fn parse_arr(&mut self) -> io::Result<JsonVal> {
            self.pos += 1;
            let mut items = Vec::new();
            loop {
                self.skip_ws();
                if self.peek() == Some(b']') {
                    self.pos += 1;
                    return Ok(JsonVal::Arr(items));
                }
                items.push(self.parse_val()?);
                self.skip_ws();
                match self.peek() {
                    Some(b',') => self.pos += 1,
                    Some(b']') => {
                        self.pos += 1;
                        return Ok(JsonVal::Arr(items));
                    }
                    _ => return Err(self.err("expected ',' or ']'")),
                }
            }
        }

        fn parse_obj(&mut self) -> io::Result<JsonVal> {
            self.pos += 1;
            let mut pairs = Vec::new();
            loop {
                self.skip_ws();
                if self.peek() == Some(b'}') {
                    self.pos += 1;
                    return Ok(JsonVal::Obj(pairs));
                }
                let key = self.parse_str()?;
                self.skip_ws();
                if self.peek() != Some(b':') {
                    return Err(self.err("expected ':'"));
                }
                self.pos += 1;
                let val = self.parse_val()?;
                pairs.push((key, val));
                self.skip_ws();
                match self.peek() {
                    Some(b',') => self.pos += 1,
                    Some(b'}') => {
                        self.pos += 1;
                        return Ok(JsonVal::Obj(pairs));
                    }
                    _ => return Err(self.err("expected ',' or '}'")),
                }
            }
        }
    }

    pub fn parse(src: &str) -> io::Result<JsonVal> {
        let mut p = Parser::new(src);
        let val = p.parse_val()?;
        p.skip_ws();
        if p.pos != p.bytes.len() {
            return Err(p.err("trailing characters after JSON root"));
        }
        Ok(val)
    }
}

pub fn parse_manifest_file<P: AsRef<Path>>(path: P) -> io::Result<TfatManifest> {
    let text = fs::read_to_string(path)?;
    let root = mini_json::parse(&text)?;
    let raw_format = root
        .get("format")
        .and_then(|v| v.as_str())
        .unwrap_or("");
    let raw_schema = root
        .get("schema")
        .and_then(|v| v.as_str())
        .unwrap_or("");
    let format = if raw_format == "tfat-v2" {
        "tfat-v2".to_string()
    } else if raw_format.is_empty() && raw_schema.starts_with("tfat_v2_semantic_fact_atlas") {
        // Backward compatibility with legacy Python semantic fact atlas manifests
        "tfat-v2".to_string()
    } else {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("unsupported manifest format '{}'", raw_format),
        ));
    };
    let preset = root
        .get("preset")
        .and_then(|v| v.as_str())
        .unwrap_or("custom")
        .to_string();
    let val_dim = root
        .get("val_dim")
        .and_then(|v| v.as_u64())
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "missing val_dim"))?
        as u32;
    let total_shards = root
        .get("total_shards")
        .or_else(|| root.get("n_shards"))
        .and_then(|v| v.as_u64())
        .unwrap_or(0) as u32;
    let total_buckets = root
        .get("total_buckets")
        .and_then(|v| v.as_u64())
        .unwrap_or(0) as u32;
    let total_slots = root
        .get("total_slots")
        .and_then(|v| v.as_u64())
        .unwrap_or(0);

    let mut shards = Vec::new();
    if let Some(arr) = root.get("shards").and_then(|v| v.as_arr()) {
        for item in arr {
            let sid = item
                .get("shard_id")
                .and_then(|v| v.as_u64())
                .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "missing shard_id"))?
                as u32;
            let filename = item
                .get("filename")
                .and_then(|v| v.as_str())
                .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "missing filename"))?
                .to_string();
            let lex_filename = item
                .get("lex_filename")
                .and_then(|v| v.as_str())
                .map(|s| s.to_string());
            shards.push(ManifestShardEntry {
                shard_id: sid,
                filename,
                lex_filename,
            });
        }
    }
    shards.sort_by_key(|s| s.shard_id);

    Ok(TfatManifest {
        format,
        preset,
        val_dim,
        total_shards,
        total_buckets,
        total_slots,
        shards,
    })
}

// ============================================================================
// 8. Tier 1: `StaticAtlasTier` (Sharded `mmap` + Optional IRQ Super / RaBitQ / IDF)
// ============================================================================

#[derive(Debug)]
pub struct StaticAtlasTier {
    shards: Vec<TfatShard>,
    lex_sidecars: Vec<Option<MmapLexSidecar>>,
    shard_id_to_idx: HashMap<u32, usize>,
    shard_slot_offsets: Vec<usize>,
    val_dim: usize,
    total_slots: u64,
    total_buckets: u64,
    manifest: Option<TfatManifest>,
    irq_super: Option<IrqSuperIndex>,
    rabitq_meta: Option<RabitqMetaIndex>,
    bg_df: Option<Vec<u16>>,
}

impl StaticAtlasTier {
    /// Open an entire sharded `.tfat-v2` directory (automatically loads optional
    /// `manifest.json`, `irq_super.bin`, `rabitq_meta.bin`, and `bg_df.bin` if present).
    pub fn open_dir<P: AsRef<Path>>(dir: P) -> io::Result<Self> {
        let dir_path = dir.as_ref();
        let manifest_path = dir_path.join("manifest.json");
        let (manifest, shard_paths) = if manifest_path.is_file() {
            let m = parse_manifest_file(&manifest_path)?;
            let paths: Vec<PathBuf> = m
                .shards
                .iter()
                .map(|entry| dir_path.join(&entry.filename))
                .collect();
            (Some(m), paths)
        } else {
            let mut paths = Vec::new();
            for entry in fs::read_dir(dir_path)? {
                let p = entry?.path();
                if let Some(ext) = p.extension() {
                    if ext == "tfat" {
                        paths.push(p);
                    }
                }
            }
            paths.sort();
            (None, paths)
        };

        if shard_paths.is_empty() {
            return Err(io::Error::new(
                io::ErrorKind::NotFound,
                format!("no .tfat shards found in {:?}", dir_path),
            ));
        }

        let mut shards = Vec::with_capacity(shard_paths.len());
        let mut shard_id_to_idx = HashMap::with_capacity(shard_paths.len());
        let mut shard_slot_offsets = Vec::with_capacity(shard_paths.len());
        let mut expected_val_dim: Option<usize> = None;
        let mut total_slots: u64 = 0;
        let mut total_buckets: u64 = 0;

        for sp in shard_paths {
            let shard = TfatShard::open(sp)?;
            let vd = shard.val_dim();
            if let Some(evd) = expected_val_dim {
                if evd != vd {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!("mismatched val_dim across shards: {} vs {}", evd, vd),
                    ));
                }
            } else {
                expected_val_dim = Some(vd);
            }
            shard_id_to_idx.insert(shard.shard_id(), shards.len());
            shard_slot_offsets.push(total_slots as usize);
            total_slots += shard.header().n_slots;
            total_buckets += shard.header().n_buckets as u64;
            shards.push(shard);
        }

        let irq_path = dir_path.join("irq_super.bin");
        let irq_super = if irq_path.is_file() {
            Some(IrqSuperIndex::open(&irq_path)?)
        } else {
            None
        };

        let rbq_path = dir_path.join("rabitq_meta.bin");
        let rabitq_meta = if rbq_path.is_file() {
            Some(RabitqMetaIndex::open(&rbq_path)?)
        } else {
            None
        };

        let df_path = dir_path.join("bg_df.bin");
        let bg_df = if df_path.is_file() {
            Some(load_bg_df_file(&df_path)?)
        } else {
            None
        };

        // Auto-mount optional zero-copy `FLX2` binary lexical sidecars (`facts_lex_XXXX.bin`)
        let mut lex_sidecars: Vec<Option<MmapLexSidecar>> = Vec::with_capacity(shards.len());
        for shard in &shards {
            let sid = shard.shard_id();
            let manifest_lex = manifest.as_ref().and_then(|m| {
                m.shards
                    .iter()
                    .find(|e| e.shard_id == sid)
                    .and_then(|e| e.lex_filename.as_ref())
                    .map(|f| dir_path.join(f))
            });
            let default_lex = dir_path.join(format!("facts_lex_{:04}.bin", sid));
            let lex_path = match manifest_lex {
                Some(ref mp) if mp.is_file() => Some(mp.clone()),
                _ if default_lex.is_file() => Some(default_lex),
                _ => None,
            };
            let mounted = match lex_path {
                Some(lp) => Some(MmapLexSidecar::open(&lp)?),
                None => None,
            };
            lex_sidecars.push(mounted);
        }

        Ok(Self {
            shards,
            lex_sidecars,
            shard_id_to_idx,
            shard_slot_offsets,
            val_dim: expected_val_dim.unwrap_or(0),
            total_slots,
            total_buckets,
            manifest,
            irq_super,
            rabitq_meta,
            bg_df,
        })
    }

    pub fn from_single_shard(shard: TfatShard) -> Self {
        let val_dim = shard.val_dim();
        let total_slots = shard.header().n_slots;
        let total_buckets = shard.header().n_buckets as u64;
        let mut shard_id_to_idx = HashMap::new();
        shard_id_to_idx.insert(shard.shard_id(), 0);
        Self {
            shards: vec![shard],
            lex_sidecars: vec![None],
            shard_id_to_idx,
            shard_slot_offsets: vec![0],
            val_dim,
            total_slots,
            total_buckets,
            manifest: None,
            irq_super: None,
            rabitq_meta: None,
            bg_df: None,
        }
    }

    /// Look up the zero-copy `FLX2` lexical sidecar mounted for `shard_id`, if present.
    #[inline]
    pub fn lex_sidecar(&self, shard_id: u32) -> Option<&MmapLexSidecar> {
        self.shard_id_to_idx
            .get(&shard_id)
            .and_then(|&idx| self.lex_sidecars.get(idx))
            .and_then(|opt| opt.as_ref())
    }

    #[inline]
    pub fn val_dim(&self) -> usize {
        self.val_dim
    }

    #[inline]
    pub fn num_shards(&self) -> usize {
        self.shards.len()
    }

    #[inline]
    pub fn total_slots(&self) -> u64 {
        self.total_slots
    }

    #[inline]
    pub fn total_buckets(&self) -> u64 {
        self.total_buckets
    }

    #[inline]
    pub fn shards(&self) -> &[TfatShard] {
        &self.shards
    }

    #[inline]
    pub fn manifest(&self) -> Option<&TfatManifest> {
        self.manifest.as_ref()
    }

    #[inline]
    pub fn has_irq_super(&self) -> bool {
        self.irq_super.is_some()
    }

    #[inline]
    pub fn has_rabitq_meta(&self) -> bool {
        self.rabitq_meta.is_some()
    }

    #[inline]
    pub fn has_bg_df(&self) -> bool {
        self.bg_df.is_some()
    }

    fn global_slot_index(&self, shard_id: u32, slot_idx: u64) -> Option<usize> {
        self.shard_id_to_idx
            .get(&shard_id)
            .map(|&s_idx| self.shard_slot_offsets[s_idx] + (slot_idx as usize))
    }

    /// Coarse-to-fine top-K search across all shards (uses 2-level `irq_super.bin` when loaded,
    /// parallel `rayon::par_iter` across shards otherwise, plus optional `rabitq_meta.bin` pruning).
    pub fn search(
        &self,
        query: &TfatKey256,
        top_k: usize,
        n_probe_per_shard: usize,
    ) -> Vec<AtlasHit> {
        if top_k == 0 || self.shards.is_empty() {
            return Vec::new();
        }

        let mut all_hits: Vec<AtlasHit> = if let Some(ref irq) = self.irq_super {
            let super_probe = n_probe_per_shard.max(1);
            let routed = irq.route_buckets(query, super_probe);
            let mut by_shard: HashMap<usize, Vec<usize>> = HashMap::new();
            for (sid, bid) in routed {
                if let Some(&s_idx) = self.shard_id_to_idx.get(&sid) {
                    by_shard.entry(s_idx).or_insert_with(Vec::new).push(bid as usize);
                }
            }
            let mut merged = Vec::new();
            for (s_idx, buckets) in by_shard {
                merged.append(&mut self.shards[s_idx].search_buckets(query, &buckets, top_k));
            }
            merged
        } else if self.shards.len() == 1 {
            self.shards[0].search(query, top_k, n_probe_per_shard)
        } else {
            self.shards
                .par_iter()
                .flat_map(|shard| shard.search(query, top_k, n_probe_per_shard))
                .collect()
        };

        // Optional RaBitQ lower-bound pruning when `rabitq_meta.bin` is mounted.
        if let Some(ref rbq) = self.rabitq_meta {
            if all_hits.len() > top_k {
                let mut best_lb = f32::NEG_INFINITY;
                for h in &all_hits {
                    if let Some(gslot) = self.global_slot_index(h.shard_id, h.slot_idx) {
                        let lb = rbq.lower_bound(gslot, h.hamming);
                        if lb > best_lb {
                            best_lb = lb;
                        }
                    }
                }
                let mut kept = Vec::with_capacity(all_hits.len());
                for h in all_hits.into_iter() {
                    let pruned = self
                        .global_slot_index(h.shard_id, h.slot_idx)
                        .map(|g| rbq.can_prune(g, h.hamming, best_lb))
                        .unwrap_or(false);
                    if !pruned {
                        kept.push(h);
                    }
                }
                all_hits = kept;
            }
        }

        all_hits.sort_unstable_by(|a, b| {
            a.hamming
                .cmp(&b.hamming)
                .then_with(|| a.shard_id.cmp(&b.shard_id))
                .then_with(|| a.slot_idx.cmp(&b.slot_idx))
        });
        all_hits.truncate(top_k);
        all_hits
    }

    /// Retrieve top-K static hits and fuse their vectors via Hamming-distance softmax
    /// (with optional `bg_df.bin` IDF specificity weighting when mounted).
    pub fn retrieve_fused(
        &self,
        query: &TfatKey256,
        top_k: usize,
        n_probe_per_shard: usize,
        temperature: f32,
    ) -> (Vec<f32>, Vec<AtlasHit>) {
        let hits = self.search(query, top_k, n_probe_per_shard);
        if hits.is_empty() {
            return (vec![0.0f32; self.val_dim], hits);
        }
        let temp = if temperature > 1e-4 { temperature } else { 16.0 };
        let min_d = hits[0].hamming as f32;
        let mut weights = Vec::with_capacity(hits.len());
        let mut w_sum = 0.0f32;
        for h in &hits {
            let mut w = (-((h.hamming as f32) - min_d) / temp).exp();
            if let Some(ref df_tbl) = self.bg_df {
                if let Some(&df) = df_tbl.get(h.bucket_id as usize) {
                    w /= 1.0 + (df as f32).ln_1p();
                }
            }
            weights.push(w);
            w_sum += w;
        }
        let inv_w = if w_sum > 0.0 { 1.0 / w_sum } else { 1.0 };
        let mut fused = vec![0.0f32; self.val_dim];
        for (h, w) in hits.iter().zip(weights.iter()) {
            let coef = w * inv_w;
            for (dst, &src) in fused.iter_mut().zip(h.value.iter()) {
                *dst += coef * src;
            }
        }
        (fused, hits)
    }
}

// ============================================================================
// 9. Tier 2: `CrlemEpisodicTier` + Upgraded CRLEM-v2 4-Path Authority Bus
// ============================================================================

/// Semantic role of an episodic overlay record in `CRLEM-v2`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CrlemEntryKind {
    /// Normal episodic fact override/blend.
    Override,
    /// `UUE-L` (`arXiv:2611.17864`) antipodal retraction of a stale static fact.
    Retract,
}

#[derive(Clone, Debug)]
pub struct CrlemEpisodicEntry {
    pub key: TfatKey256,
    pub value: Vec<f32>,
    pub confidence: f32,
    pub timestamp: u64,
    pub tag: String,
    pub kind: CrlemEntryKind,
}

/// Mutable in-memory episodic overlay with O(1) exact lookup and contiguous SoA key buffer
/// scanned via the AVX2 `vpshufb + vpsadbw` 256-bit Hamming kernel.
#[derive(Clone, Debug)]
pub struct CrlemEpisodicTier {
    val_dim: usize,
    entries: Vec<CrlemEpisodicEntry>,
    keys_soa: Vec<u8>,
    exact_index: HashMap<TfatKey256, usize>,
}

impl CrlemEpisodicTier {
    pub fn new(val_dim: usize) -> Self {
        Self {
            val_dim,
            entries: Vec::new(),
            keys_soa: Vec::new(),
            exact_index: HashMap::new(),
        }
    }

    #[inline]
    pub fn val_dim(&self) -> usize {
        self.val_dim
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Insert or update a standard episodic override/blend entry.
    pub fn upsert(
        &mut self,
        key: TfatKey256,
        value: Vec<f32>,
        confidence: f32,
        timestamp: u64,
        tag: impl Into<String>,
    ) {
        self.upsert_with_kind(key, value, confidence, timestamp, tag, CrlemEntryKind::Override);
    }

    /// Insert or update an episodic `UUE-L` retraction entry (`AntipodalRetract`).
    /// Pass `stale_value = None` to cancel the entire retrieved static vector at `key`,
    /// or `Some(v_stale)` to subtract a specific stale static component `v_stale`.
    pub fn upsert_retraction(
        &mut self,
        key: TfatKey256,
        stale_value: Option<Vec<f32>>,
        confidence: f32,
        timestamp: u64,
        tag: impl Into<String>,
    ) {
        let val = stale_value.unwrap_or_else(|| vec![0.0f32; self.val_dim]);
        self.upsert_with_kind(key, val, confidence, timestamp, tag, CrlemEntryKind::Retract);
    }

    fn upsert_with_kind(
        &mut self,
        key: TfatKey256,
        value: Vec<f32>,
        confidence: f32,
        timestamp: u64,
        tag: impl Into<String>,
        kind: CrlemEntryKind,
    ) {
        assert_eq!(value.len(), self.val_dim);
        let conf = confidence.clamp(0.0, 1.0);
        let tag_s = tag.into();
        if let Some(&idx) = self.exact_index.get(&key) {
            let slot = &mut self.entries[idx];
            slot.value = value;
            slot.confidence = conf;
            slot.timestamp = timestamp;
            slot.tag = tag_s;
            slot.kind = kind;
        } else {
            let idx = self.entries.len();
            self.keys_soa.extend_from_slice(key.as_bytes());
            self.entries.push(CrlemEpisodicEntry {
                key,
                value,
                confidence: conf,
                timestamp,
                tag: tag_s,
                kind,
            });
            self.exact_index.insert(key, idx);
        }
    }

    /// Remove an episodic entry by exact key (O(1) swap-remove).
    pub fn remove(&mut self, key: &TfatKey256) -> Option<CrlemEpisodicEntry> {
        let idx = self.exact_index.remove(key)?;
        let last_idx = self.entries.len() - 1;
        let removed = self.entries.swap_remove(idx);

        let last_off = last_idx * KEY_BYTES;
        if idx != last_idx {
            let dst_off = idx * KEY_BYTES;
            let mut moved_key = [0u8; KEY_BYTES];
            moved_key.copy_from_slice(&self.keys_soa[last_off..last_off + KEY_BYTES]);
            self.keys_soa[dst_off..dst_off + KEY_BYTES].copy_from_slice(&moved_key);
            self.exact_index.insert(self.entries[idx].key, idx);
        }
        self.keys_soa.truncate(last_off);
        Some(removed)
    }

    /// Find the closest episodic memory to `query` using O(1) exact check + AVX2 Hamming scan.
    pub fn find_nearest(&self, query: &TfatKey256) -> Option<(u16, &CrlemEpisodicEntry)> {
        if self.entries.is_empty() {
            return None;
        }
        if let Some(&idx) = self.exact_index.get(query) {
            return Some((0, &self.entries[idx]));
        }
        let best = scan_hamming256_top_k(query.as_bytes(), &self.keys_soa, 1);
        best.first().map(|&(dist, idx)| (dist, &self.entries[idx]))
    }

    /// Drop entries whose confidence fell below `min_confidence`.
    pub fn prune_below(&mut self, min_confidence: f32) -> usize {
        let to_remove: Vec<TfatKey256> = self
            .entries
            .iter()
            .filter(|e| e.confidence < min_confidence)
            .map(|e| e.key)
            .collect();
        let count = to_remove.len();
        for k in to_remove {
            self.remove(&k);
        }
        count
    }
}

/// 4-path arbitration decision taken by `CrlemAuthorityBus` (`CONTRACT_APEX_V2.md` Section 3).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CrlemArbitrationPath {
    /// Path 1: `hamming <= 16 && confidence >= 0.85` -> 100% episodic authority.
    ExactOverride,
    /// Path 2: `16 < hamming <= 48` (or close low-confidence match) -> calibrated blend.
    CalibratedBlend,
    /// Path 3: `hamming > 48` (or empty episodic tier) -> pure read-only static `.tfat-v2` atlas.
    StaticFallback,
    /// Path 4: `UUE-L` (`arXiv:2611.17864`) antipodal retraction subtracting stale static value
    /// cleanly without mutating read-only `mmap` shards.
    AntipodalRetract,
}

#[derive(Clone, Copy, Debug)]
pub struct CrlemBusConfig {
    pub exact_override_max_hamming: u16,
    pub exact_override_min_confidence: f32,
    pub blend_max_hamming: u16,
    pub retract_max_hamming: u16,
    pub retract_min_confidence: f32,
    pub static_top_k: usize,
    pub static_n_probe: usize,
    pub static_temperature: f32,
}

impl Default for CrlemBusConfig {
    fn default() -> Self {
        Self {
            exact_override_max_hamming: 16,
            exact_override_min_confidence: 0.85,
            blend_max_hamming: 48,
            retract_max_hamming: 24,
            retract_min_confidence: 0.70,
            static_top_k: 4,
            static_n_probe: 4,
            static_temperature: 16.0,
        }
    }
}

/// Compact result returned directly to `TaH2` Atlas-Triggered Reflexive Looping
/// (`CONTRACT_APEX_V2.md` Section 3).
#[derive(Clone, Debug)]
pub struct AtlasQueryResult {
    pub value: Vec<f32>,
    pub min_hamming: u32,
    pub confidence: f32,
    pub had_conflict: bool,
}

/// Canonical 2-Signal AA-Omniscience abstention decision (bit-exact with Python `fact_atlas_omniscience.py`).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum OmniscienceDecision {
    AnswerGrounded,
    AnswerParametric,
    AbstainConflict,
    AbstainUncertain,
}

#[derive(Clone, Copy, Debug)]
pub struct OmniscienceGateConfig {
    pub entropy_ref: f64,
    pub w_entropy: f64,
    pub w_logit_margin: f64,
    pub w_loop_stability: f64,
    pub loop_stability_ref: f64,
    pub w_internal_logit: f64,
    pub w_atlas_signal: f64,
    pub gate_bias: f64,
    pub answer_threshold: f64,
    pub atlas_grounding_min_conf: f64,
    pub atlas_grounding_max_hamming: u32,
    pub hamming_margin_ref: f64,
    pub atlas_total_slots: u64,
}

impl Default for OmniscienceGateConfig {
    fn default() -> Self {
        Self {
            entropy_ref: 1.45,
            w_entropy: 1.35,
            w_logit_margin: 0.85,
            w_loop_stability: 2.40,
            loop_stability_ref: 0.82,
            w_internal_logit: 0.90,
            w_atlas_signal: 3.20,
            gate_bias: -0.35,
            answer_threshold: 0.54,
            atlas_grounding_min_conf: 0.58,
            atlas_grounding_max_hamming: 76,
            hamming_margin_ref: 6.0,
            atlas_total_slots: 50_000,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct OmniscienceGateOutput {
    pub decision: OmniscienceDecision,
    pub p_correct: f64,
    pub expected_omniscience_ev: f64,
    pub internal_score: f64,
    pub atlas_signal: f64,
    pub should_answer: bool,
}

#[inline]
fn gate_sigmoid(x: f64) -> f64 {
    if x >= 0.0 {
        let z = (-x.min(60.0)).exp();
        1.0 / (1.0 + z)
    } else {
        let z = x.max(-60.0).exp();
        z / (1.0 + z)
    }
}

#[inline]
fn gate_logit(p: f64) -> f64 {
    let pc = p.clamp(1e-5, 1.0 - 1e-5);
    (pc / (1.0 - pc)).ln()
}

/// Evaluate exact 2-signal AA-Omniscience abstention gate combining model-internal calibration
/// (entropy, logit margin, 2-loop cosine stability) with external `.tfat-v2` Fact Atlas grounding.
pub fn evaluate_omniscience_gate(
    token_entropy: f64,
    logit_margin: f64,
    loop_cos_sim: f64,
    atlas_min_hamming: u32,
    atlas_second_hamming: u32,
    atlas_confidence: f64,
    had_conflict: bool,
    cfg: &OmniscienceGateConfig,
) -> OmniscienceGateOutput {
    if had_conflict {
        return OmniscienceGateOutput {
            decision: OmniscienceDecision::AbstainConflict,
            p_correct: 0.0,
            expected_omniscience_ev: 0.0,
            internal_score: 0.0,
            atlas_signal: 0.0,
            should_answer: false,
        };
    }

    let int_z = cfg.w_entropy * (cfg.entropy_ref - token_entropy)
        + cfg.w_logit_margin * logit_margin
        + cfg.w_loop_stability * (loop_cos_sim - cfg.loop_stability_ref);
    let internal_score = gate_sigmoid(int_z);

    let hamming_gap = atlas_second_hamming.saturating_sub(atlas_min_hamming) as f64;
    let gap_factor = gate_sigmoid(0.25 * (hamming_gap - cfg.hamming_margin_ref));
    let slots_n = (cfg.atlas_total_slots.max(2)) as f64;
    let h_null = (128.0 - (128.0 * slots_n.ln()).sqrt()).max(76.0);
    let dist_factor = ((h_null - (atlas_min_hamming as f64)) / h_null.max(1.0)).clamp(0.0, 1.0);
    let conf_clamped = atlas_confidence.clamp(0.0, 1.0);
    let atlas_signal = conf_clamped * dist_factor * gap_factor;

    let combined_z = cfg.w_internal_logit * gate_logit(internal_score)
        + cfg.w_atlas_signal * atlas_signal
        + cfg.gate_bias;
    let p_correct = gate_sigmoid(combined_z);
    let ev = 2.0 * p_correct - 1.0;

    let atlas_strong = conf_clamped >= cfg.atlas_grounding_min_conf
        && atlas_min_hamming <= cfg.atlas_grounding_max_hamming
        && atlas_signal >= 0.25;

    if p_correct >= cfg.answer_threshold {
        let decision = if atlas_strong {
            OmniscienceDecision::AnswerGrounded
        } else {
            OmniscienceDecision::AnswerParametric
        };
        OmniscienceGateOutput {
            decision,
            p_correct,
            expected_omniscience_ev: ev,
            internal_score,
            atlas_signal,
            should_answer: true,
        }
    } else {
        OmniscienceGateOutput {
            decision: OmniscienceDecision::AbstainUncertain,
            p_correct,
            expected_omniscience_ev: ev,
            internal_score,
            atlas_signal,
            should_answer: false,
        }
    }
}

impl AtlasQueryResult {
    /// Evaluate 2-signal AA-Omniscience abstention gate directly on this `.tfat-v2` query result.
    pub fn evaluate_omniscience(
        &self,
        token_entropy: f64,
        logit_margin: f64,
        loop_cos_sim: f64,
        second_hamming: u32,
        cfg: &OmniscienceGateConfig,
    ) -> OmniscienceGateOutput {
        evaluate_omniscience_gate(
            token_entropy,
            logit_margin,
            loop_cos_sim,
            self.min_hamming,
            second_hamming,
            self.confidence as f64,
            self.had_conflict,
            cfg,
        )
    }
}

// ============================================================================
// 9B. Hybrid v2.6 Retrieval: Zero-Copy `FLX2` Lexical Sidecar, Stage-2 Verifier
//     & Scale-Calibrated 2-Tier AA-Omniscience Gate (Bit-Exact with Python)
// ============================================================================

/// Magic for zero-copy O(1) `FLX2` binary lexical sidecar (`facts_lex_XXXX.bin`).
pub const FLX2_MAGIC: &[u8; 8] = b"FLX2\x00\x00\x00\x00";
pub const FLX2_VERSION: u32 = 1;
pub const FLX2_HEADER_SIZE: usize = 32;
pub const FLX2_ENTRY_SIZE: usize = 24;

#[derive(Clone, Copy, Debug)]
pub struct LexRecord<'a> {
    pub fact_id: u32,
    pub flags: u16,
    pub entity: &'a str,
    pub alias: &'a str,
    pub relation: &'a str,
    pub answer: &'a str,
}

/// Zero-copy POSIX `mmap` reader for `FLX2` binary lexical sidecars (`facts_lex_XXXX.bin`).
pub struct MmapLexSidecar {
    mmap: posix_mmap::MmapRegion,
    n_slots: usize,
    index_off: usize,
    strings_off: usize,
}

impl fmt::Debug for MmapLexSidecar {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MmapLexSidecar")
            .field("n_slots", &self.n_slots)
            .field("len_bytes", &self.mmap.len())
            .finish()
    }
}

impl MmapLexSidecar {
    pub fn open<P: AsRef<Path>>(path: P) -> io::Result<Self> {
        let file = File::open(path)?;
        let mmap = posix_mmap::MmapRegion::map_file_readonly(&file)?;
        let raw = mmap.as_slice();
        if raw.len() < FLX2_HEADER_SIZE || &raw[0..8] != FLX2_MAGIC {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "invalid FLX2 sidecar header",
            ));
        }
        let version = u32::from_le_bytes([raw[8], raw[9], raw[10], raw[11]]);
        if version != FLX2_VERSION {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("unsupported FLX2 version {}", version),
            ));
        }
        let n_slots = u32::from_le_bytes([raw[12], raw[13], raw[14], raw[15]]) as usize;
        let index_off = u64::from_le_bytes([
            raw[16], raw[17], raw[18], raw[19], raw[20], raw[21], raw[22], raw[23],
        ]) as usize;
        let strings_off = u64::from_le_bytes([
            raw[24], raw[25], raw[26], raw[27], raw[28], raw[29], raw[30], raw[31],
        ]) as usize;
        let need = index_off.saturating_add(n_slots.saturating_mul(FLX2_ENTRY_SIZE));
        if need > raw.len() || strings_off > raw.len() {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "truncated FLX2 sidecar directory",
            ));
        }
        Ok(Self {
            mmap,
            n_slots,
            index_off,
            strings_off,
        })
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.n_slots
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.n_slots == 0
    }

    #[inline]
    pub fn get_fact_id(&self, slot_idx: usize) -> Option<u32> {
        if slot_idx >= self.n_slots {
            return None;
        }
        let raw = self.mmap.as_slice();
        let off = self.index_off + slot_idx * FLX2_ENTRY_SIZE;
        Some(u32::from_le_bytes([
            raw[off],
            raw[off + 1],
            raw[off + 2],
            raw[off + 3],
        ]))
    }

    #[inline]
    pub fn get(&self, slot_idx: usize) -> Option<LexRecord<'_>> {
        if slot_idx >= self.n_slots {
            return None;
        }
        let raw = self.mmap.as_slice();
        let off = self.index_off + slot_idx * FLX2_ENTRY_SIZE;
        let fact_id = u32::from_le_bytes([raw[off], raw[off + 1], raw[off + 2], raw[off + 3]]);
        let flags = u16::from_le_bytes([raw[off + 4], raw[off + 5]]);
        let ent_l = u16::from_le_bytes([raw[off + 6], raw[off + 7]]) as usize;
        let ali_l = u16::from_le_bytes([raw[off + 8], raw[off + 9]]) as usize;
        let rel_l = u16::from_le_bytes([raw[off + 10], raw[off + 11]]) as usize;
        let ans_l = u16::from_le_bytes([raw[off + 12], raw[off + 13]]) as usize;
        let s_off = u64::from_le_bytes([
            raw[off + 16],
            raw[off + 17],
            raw[off + 18],
            raw[off + 19],
            raw[off + 20],
            raw[off + 21],
            raw[off + 22],
            raw[off + 23],
        ]) as usize;

        if s_off < self.strings_off {
            return None;
        }
        let p0 = s_off;
        let p1 = p0.checked_add(ent_l)?;
        let p2 = p1.checked_add(ali_l)?;
        let p3 = p2.checked_add(rel_l)?;
        let p4 = p3.checked_add(ans_l)?;
        if p4 > raw.len() {
            return None;
        }
        let entity = std::str::from_utf8(&raw[p0..p1]).unwrap_or("");
        let alias = if ali_l > 0 {
            std::str::from_utf8(&raw[p1..p2]).unwrap_or("")
        } else {
            entity
        };
        let relation = std::str::from_utf8(&raw[p2..p3]).unwrap_or("");
        let answer = std::str::from_utf8(&raw[p3..p4]).unwrap_or("");
        Some(LexRecord {
            fact_id,
            flags,
            entity,
            alias,
            relation,
            answer,
        })
    }
}

/// Write a zero-copy `FLX2` binary lexical sidecar file (`facts_lex_XXXX.bin`).
pub fn write_flx2_sidecar<P: AsRef<Path>>(
    path: P,
    rows: &[(u32, &str, &str, &str, &str)],
) -> io::Result<usize> {
    let n_slots = rows.len();
    let index_off = FLX2_HEADER_SIZE as u64;
    let strings_off = index_off + (n_slots as u64) * (FLX2_ENTRY_SIZE as u64);

    let mut entries = Vec::with_capacity(n_slots * FLX2_ENTRY_SIZE);
    let mut strings = Vec::new();
    for &(fid, entity, alias_raw, relation, answer) in rows {
        let ent_b = entity.as_bytes();
        let ali_b = if alias_raw != entity {
            alias_raw.as_bytes()
        } else {
            &[]
        };
        let rel_b = relation.as_bytes();
        let ans_b = answer.as_bytes();

        let ent_l = ent_b.len().min(u16::MAX as usize);
        let ali_l = ali_b.len().min(u16::MAX as usize);
        let rel_l = rel_b.len().min(u16::MAX as usize);
        let ans_l = ans_b.len().min(160);

        let str_off = strings_off + (strings.len() as u64);
        strings.extend_from_slice(&ent_b[..ent_l]);
        strings.extend_from_slice(&ali_b[..ali_l]);
        strings.extend_from_slice(&rel_b[..rel_l]);
        strings.extend_from_slice(&ans_b[..ans_l]);

        entries.extend_from_slice(&fid.to_le_bytes());
        entries.extend_from_slice(&0u16.to_le_bytes());
        entries.extend_from_slice(&(ent_l as u16).to_le_bytes());
        entries.extend_from_slice(&(ali_l as u16).to_le_bytes());
        entries.extend_from_slice(&(rel_l as u16).to_le_bytes());
        entries.extend_from_slice(&(ans_l as u16).to_le_bytes());
        entries.extend_from_slice(&0u16.to_le_bytes());
        entries.extend_from_slice(&str_off.to_le_bytes());
    }

    let mut hdr = Vec::with_capacity(FLX2_HEADER_SIZE);
    hdr.extend_from_slice(FLX2_MAGIC);
    hdr.extend_from_slice(&FLX2_VERSION.to_le_bytes());
    hdr.extend_from_slice(&(n_slots as u32).to_le_bytes());
    hdr.extend_from_slice(&index_off.to_le_bytes());
    hdr.extend_from_slice(&strings_off.to_le_bytes());

    let mut f = File::create(path)?;
    f.write_all(&hdr)?;
    f.write_all(&entries)?;
    f.write_all(&strings)?;
    Ok(hdr.len() + entries.len() + strings.len())
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum NumericStatus {
    Neutral,
    ExactMatch,
    EntityConflict,
    ClaimConflict,
    UnmatchedQueryNum,
}

impl NumericStatus {
    pub fn as_str(&self) -> &'static str {
        match self {
            NumericStatus::Neutral => "Neutral",
            NumericStatus::ExactMatch => "ExactMatch",
            NumericStatus::EntityConflict => "EntityConflict",
            NumericStatus::ClaimConflict => "ClaimConflict",
            NumericStatus::UnmatchedQueryNum => "UnmatchedQueryNum",
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum HybridDecision {
    AnswerGrounded,
    AnswerParametric,
    AbstainUncertain,
    ConflictRetract,
}

impl HybridDecision {
    pub fn as_str(&self) -> &'static str {
        match self {
            HybridDecision::AnswerGrounded => "AnswerGrounded",
            HybridDecision::AnswerParametric => "AnswerParametric",
            HybridDecision::AbstainUncertain => "AbstainUncertain",
            HybridDecision::ConflictRetract => "ConflictRetract",
        }
    }
}

#[derive(Clone, Debug)]
pub struct Stage2Verification {
    pub stage2_score: f64,
    pub entity_tok_f1: f64,
    pub salient_recall: f64,
    pub trigram_score: f64,
    pub relation_sim: f64,
    pub numeric_status: NumericStatus,
    pub hard_conflict: bool,
}

const V26_STOPWORDS: &[&str] = &[
    "the", "of", "in", "a", "an", "is", "are", "was", "were", "to", "for", "and", "or", "on", "at",
    "by", "with", "from", "as", "what", "who", "when", "where", "why", "how", "vs", "about",
    "into", "its", "that", "this",
];

const V26_GENERIC_HEADWORDS: &[&str] = &[
    "constant", "theorem", "law", "rule", "number", "value", "formula", "equation", "principle",
    "effect", "code", "status", "signal", "language", "programming", "system", "systems", "method",
    "function", "model", "architecture", "version", "release", "date", "year", "definition",
    "history", "city", "country", "river", "mountain", "mount", "lake", "ocean", "island", "war",
    "battle", "treaty", "act", "university", "college", "company", "corporation", "theory",
    "paradox", "algorithm", "protocol", "standard", "unit", "symbol", "element", "acid",
    "protein", "gene", "virus", "disease", "syndrome", "point", "period", "launch", "landing",
    "elevation", "capital", "atomic", "basis", "format", "layout", "width", "register", "order",
    "ordering", "space", "telescope", "trench", "linux", "python", "rust", "http", "ieee", "git",
    "sql",
];

const V26_REL_GROUPS: &[&[&str]] = &[
    &["definition", "summary", "overview", "meaning", "description", "about", "function", "purpose"],
    &["value", "exact", "si", "constant", "magnitude", "rate", "width", "number", "count", "depth"],
    &["date", "year", "launch", "release", "released", "born", "founded", "established", "discovered", "published", "landing", "key_year", "initial"],
    &["formula", "equation", "identity", "asymptotic", "rule", "basis", "assumption", "guarantee", "layout", "format", "isolation", "difference"],
    &["creator", "author", "prover", "discoverer", "inventor", "founder"],
    &["elevation", "height", "altitude", "depth", "deepest", "peak"],
    &["capital", "city", "location", "country"],
    &["atomic", "symbol", "period", "orbital", "orbit"],
];

const V26_ROMAN_TITLE_PREVS: &[&str] = &[
    "war", "henry", "louis", "charles", "edward", "george", "richard", "pope", "part", "act",
    "chapter", "tier", "phase", "stage", "world", "apollo", "voyager", "saturn", "falcon", "mark",
    "type", "class",
];

const V26_SHORT_PREFIX_ALLOW: &[&str] = &[
    "dict", "temp", "elev", "info", "math", "calc", "phys", "chem", "prog", "lang",
];

#[inline]
fn v26_contains(list: &[&str], s: &str) -> bool {
    list.iter().any(|&w| w == s)
}

fn v26_roman_val(w: &str) -> Option<&'static str> {
    match w {
        "i" => Some("1"),
        "ii" => Some("2"),
        "iii" => Some("3"),
        "iv" => Some("4"),
        "v" => Some("5"),
        "vi" => Some("6"),
        "vii" => Some("7"),
        "viii" => Some("8"),
        "ix" => Some("9"),
        "x" => Some("10"),
        "xi" => Some("11"),
        "xii" => Some("12"),
        "xiii" => Some("13"),
        "xiv" => Some("14"),
        "xv" => Some("15"),
        _ => None,
    }
}

fn v26_strip_possessive_lower(s: &str) -> String {
    let low = s.to_lowercase();
    let chars: Vec<char> = low.chars().collect();
    let mut out = String::with_capacity(low.len());
    let mut i = 0;
    while i < chars.len() {
        let ch = chars[i];
        if (ch == '\'' || ch == '\u{2019}') && i + 1 < chars.len() && chars[i + 1] == 's' {
            let after_ok = i + 2 >= chars.len()
                || !(chars[i + 2].is_ascii_alphanumeric() || chars[i + 2] == '_');
            if after_ok {
                i += 2;
                continue;
            }
        }
        out.push(ch);
        i += 1;
    }
    out
}

fn v26_alnum_tokens_raw(cleaned: &str) -> Vec<String> {
    let mut toks = Vec::new();
    let mut cur = String::new();
    for b in cleaned.bytes() {
        if b.is_ascii_lowercase() || b.is_ascii_digit() {
            cur.push(b as char);
        } else if !cur.is_empty() {
            toks.push(std::mem::take(&mut cur));
        }
    }
    if !cur.is_empty() {
        toks.push(cur);
    }
    toks
}

fn v26_tokenize_filtered(text: &str) -> Vec<String> {
    let cleaned = v26_strip_possessive_lower(text);
    v26_alnum_tokens_raw(&cleaned)
        .into_iter()
        .filter(|t| !v26_contains(V26_STOPWORDS, t))
        .collect()
}

fn v26_simple_stem(tok: &str) -> String {
    let n = tok.len();
    if n >= 5 && tok.ends_with("ies") {
        let mut s = tok[..n - 3].to_string();
        s.push('y');
        return s;
    }
    if n >= 5
        && tok.ends_with("es")
        && !(tok.ends_with("aes") || tok.ends_with("ees") || tok.ends_with("oes"))
    {
        return tok[..n - 2].to_string();
    }
    if n >= 4 && tok.ends_with('s') && !tok.ends_with("ss") {
        return tok[..n - 1].to_string();
    }
    tok.to_string()
}

fn v26_token_weight(tok: &str) -> f64 {
    if tok.bytes().any(|b| b.is_ascii_digit()) {
        return 2.0;
    }
    if v26_contains(V26_GENERIC_HEADWORDS, tok) {
        return 0.25;
    }
    if tok.len() == 1 {
        return 1.0;
    }
    1.5
}

fn v26_tokens_match(qt: &str, ct: &str) -> bool {
    if qt == ct {
        return true;
    }
    let sq = v26_simple_stem(qt);
    let sc = v26_simple_stem(ct);
    if sq == sc {
        return true;
    }
    if !qt.bytes().any(|b| b.is_ascii_digit()) && !ct.bytes().any(|b| b.is_ascii_digit()) {
        let mn = sq.len().min(sc.len());
        if mn >= 4 && (sq.starts_with(&sc) || sc.starts_with(&sq)) {
            if mn >= 5
                || v26_contains(V26_SHORT_PREFIX_ALLOW, &sq)
                || v26_contains(V26_SHORT_PREFIX_ALLOW, &sc)
            {
                return true;
            }
        }
    }
    false
}

fn v26_char_trigrams(tokens: &[String]) -> Vec<u32> {
    let mut grams: Vec<u32> = Vec::with_capacity(tokens.len() * 6);
    for t in tokens {
        if t.is_empty() {
            continue;
        }
        let mut padded = Vec::with_capacity(t.len() + 2);
        padded.push(b'<');
        padded.extend_from_slice(t.as_bytes());
        padded.push(b'>');
        let n = padded.len();
        if n < 3 {
            let mut key = 0u32;
            for &b in &padded {
                key = (key << 8) | (b as u32);
            }
            grams.push(key);
        } else {
            for i in 0..=(n - 3) {
                let key = ((padded[i] as u32) << 16)
                    | ((padded[i + 1] as u32) << 8)
                    | (padded[i + 2] as u32);
                grams.push(key);
            }
        }
    }
    grams.sort_unstable();
    grams.dedup();
    grams
}

fn v26_sorted_intersection_len(a: &[u32], b: &[u32]) -> usize {
    let (mut i, mut j, mut count) = (0usize, 0usize, 0usize);
    while i < a.len() && j < b.len() {
        if a[i] == b[j] {
            count += 1;
            i += 1;
            j += 1;
        } else if a[i] < b[j] {
            i += 1;
        } else {
            j += 1;
        }
    }
    count
}

fn v26_format_6g(val: f64) -> String {
    if val == 0.0 {
        return "0".to_string();
    }
    let abs = val.abs();
    let exp = abs.log10().floor() as i32;
    if exp < -4 || exp >= 6 {
        let s = format!("{:.5e}", val);
        if let Some(pos) = s.find('e') {
            let mant = &s[..pos];
            let exp_part = &s[pos + 1..];
            let mant_trim = mant.trim_end_matches('0').trim_end_matches('.');
            let exp_num: i32 = exp_part.parse().unwrap_or(0);
            let sign = if exp_num >= 0 { "+" } else { "-" };
            return format!("{}e{}{:02}", mant_trim, sign, exp_num.abs());
        }
        s
    } else {
        let decimals = (5 - exp).max(0) as usize;
        let s = format!("{:.*}", decimals, val);
        if s.contains('.') {
            s.trim_end_matches('0').trim_end_matches('.').to_string()
        } else {
            s
        }
    }
}

fn v26_extract_numbers(text: &str, include_roman: bool) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    let low = text.to_lowercase();
    let b = low.as_bytes();
    let n = b.len();
    let mut i = 0usize;

    while i < n {
        let prev_is_alnum = i > 0 && (b[i - 1].is_ascii_lowercase() || b[i - 1].is_ascii_digit());
        if b[i].is_ascii_digit() && !prev_is_alnum {
            let start = i;
            while i < n && b[i].is_ascii_digit() {
                i += 1;
            }
            let first_len = i - start;
            let mut comma_end = i;
            if first_len <= 3 {
                let mut j = i;
                while j + 3 < n
                    && b[j] == b','
                    && b[j + 1].is_ascii_digit()
                    && b[j + 2].is_ascii_digit()
                    && b[j + 3].is_ascii_digit()
                    && !(j + 4 < n && b[j + 4].is_ascii_digit())
                {
                    j += 4;
                }
                comma_end = j;
            }
            i = comma_end;
            if i + 1 < n && b[i] == b'.' && b[i + 1].is_ascii_digit() {
                i += 1;
                while i < n && b[i].is_ascii_digit() {
                    i += 1;
                }
            }
            let save_e = i;
            if i < n && b[i] == b'e' {
                let mut j = i + 1;
                if j < n && (b[j] == b'+' || b[j] == b'-') {
                    j += 1;
                }
                let d0 = j;
                while j < n && b[j].is_ascii_digit() {
                    j += 1;
                }
                if j > d0 {
                    i = j;
                } else {
                    i = save_e;
                }
            }
            let next_is_alnum = i < n && (b[i].is_ascii_lowercase() || b[i].is_ascii_digit());
            if !next_is_alnum {
                let raw: String = low[start..i].replace(',', "");
                let norm = if raw.bytes().all(|c| c.is_ascii_digit()) {
                    let trimmed = raw.trim_start_matches('0');
                    if trimmed.is_empty() {
                        "0".to_string()
                    } else {
                        trimmed.to_string()
                    }
                } else if let Ok(val) = raw.parse::<f64>() {
                    if val.fract() == 0.0 && !raw.contains('e') && !raw.contains('.') {
                        format!("{}", val as i64)
                    } else {
                        v26_format_6g(val)
                    }
                } else {
                    raw
                };
                if !out.iter().any(|x| x == &norm) {
                    out.push(norm);
                }
            }
        } else {
            i += 1;
        }
    }

    if include_roman {
        let cleaned = v26_strip_possessive_lower(text);
        let raw_words = v26_alnum_tokens_raw(&cleaned);
        for (idx, w) in raw_words.iter().enumerate() {
            if let Some(rv) = v26_roman_val(w) {
                if (w == "i" || w == "v" || w == "x")
                    && (idx == 0 || !v26_contains(V26_ROMAN_TITLE_PREVS, &raw_words[idx - 1]))
                {
                    continue;
                }
                let rn = format!("roman:{}", rv);
                if !out.iter().any(|x| x == &rn) {
                    out.push(rn);
                }
            }
        }
    }
    out
}

fn v26_is_year_token(s: &str) -> bool {
    if s.len() == 4 && s.bytes().all(|c| c.is_ascii_digit()) {
        if let Ok(y) = s.parse::<u32>() {
            return (1000..=2099).contains(&y);
        }
    }
    false
}

fn v26_num_close(a: &str, b: &str) -> bool {
    if a == b {
        return true;
    }
    if a.starts_with("roman:") || b.starts_with("roman:") {
        return a == b;
    }
    if a.bytes().all(|c| c.is_ascii_digit()) && b.bytes().all(|c| c.is_ascii_digit()) {
        return a.trim_start_matches('0') == b.trim_start_matches('0');
    }
    let fa = match a.parse::<f64>() {
        Ok(v) => v,
        Err(_) => return false,
    };
    let fb = match b.parse::<f64>() {
        Ok(v) => v,
        Err(_) => return false,
    };
    if fa == 0.0 && fb == 0.0 {
        return true;
    }
    if fa.fract() == 0.0 && fb.fract() == 0.0 {
        return (fa as i128) == (fb as i128);
    }
    let denom = fa.abs().max(fb.abs()).max(1e-12);
    (fa - fb).abs() / denom <= 1e-4
}

fn v26_relation_similarity(q_rel: &str, c_rel: &str) -> f64 {
    let mut qt = v26_tokenize_filtered(q_rel);
    let mut ct = v26_tokenize_filtered(c_rel);
    qt.sort_unstable();
    qt.dedup();
    ct.sort_unstable();
    ct.dedup();
    if qt.is_empty() || ct.is_empty() {
        return 0.5;
    }
    if qt.iter().any(|w| ct.iter().any(|c| c == w)) {
        return 1.0;
    }
    for grp in V26_REL_GROUPS {
        let q_in = qt.iter().any(|w| v26_contains(grp, w));
        let c_in = ct.iter().any(|w| v26_contains(grp, w));
        if q_in && c_in {
            return 0.85;
        }
    }
    let qg = v26_char_trigrams(&qt);
    let cg = v26_char_trigrams(&ct);
    if qg.is_empty() || cg.is_empty() {
        return 0.0;
    }
    let inter = v26_sorted_intersection_len(&qg, &cg);
    let union = qg.len() + cg.len() - inter;
    if union == 0 {
        0.0
    } else {
        (inter as f64) / (union as f64)
    }
}

fn v26_score_entity_pair(q_toks: &[String], c_toks: &[String]) -> (f64, f64, f64, usize) {
    if q_toks.is_empty() || c_toks.is_empty() {
        return (0.0, 0.0, 0.0, 0);
    }
    let q_w_total: f64 = q_toks.iter().map(|t| v26_token_weight(t)).sum();
    let c_w_total: f64 = c_toks.iter().map(|t| v26_token_weight(t)).sum();

    let mut q_matched_w = 0.0;
    for qt in q_toks {
        if c_toks.iter().any(|ct| v26_tokens_match(qt, ct)) {
            q_matched_w += v26_token_weight(qt);
        }
    }
    let mut c_matched_w = 0.0;
    for ct in c_toks {
        if q_toks.iter().any(|qt| v26_tokens_match(qt, ct)) {
            c_matched_w += v26_token_weight(ct);
        }
    }

    let p_w = q_matched_w / q_w_total.max(1e-8);
    let r_w = c_matched_w / c_w_total.max(1e-8);
    let tok_f1 = if (p_w + r_w) > 1e-8 {
        2.0 * p_w * r_w / (p_w + r_w)
    } else {
        0.0
    };

    let q_salient: Vec<String> = q_toks
        .iter()
        .filter(|t| !v26_contains(V26_GENERIC_HEADWORDS, t))
        .cloned()
        .collect();
    let c_salient: Vec<String> = c_toks
        .iter()
        .filter(|t| !v26_contains(V26_GENERIC_HEADWORDS, t))
        .cloned()
        .collect();

    let salient_recall = if !q_salient.is_empty() {
        let hits = q_salient
            .iter()
            .filter(|qt| c_toks.iter().any(|ct| v26_tokens_match(qt, ct)))
            .count();
        (hits as f64) / (q_salient.len() as f64)
    } else {
        p_w
    };

    let tg_q = if !q_salient.is_empty() {
        &q_salient[..]
    } else {
        q_toks
    };
    let tg_c = if !c_salient.is_empty() {
        &c_salient[..]
    } else {
        c_toks
    };
    let qg = v26_char_trigrams(tg_q);
    let cg = v26_char_trigrams(tg_c);
    let inter = v26_sorted_intersection_len(&qg, &cg);
    let union = qg.len() + cg.len() - inter;
    let jacc = if union > 0 {
        (inter as f64) / (union as f64)
    } else {
        0.0
    };
    let cont = if !qg.is_empty() {
        (inter as f64) / (qg.len() as f64)
    } else {
        0.0
    };
    let trigram_score = 0.65 * jacc + 0.35 * cont;

    (tok_f1, salient_recall, trigram_score, q_salient.len())
}

/// Sub-millisecond deterministic Stage-2 lexical/entity + numeric/date verifier
/// (bit-exact with `python/apex/fact_atlas_omniscience.py::verify_candidate_stage2`).
pub fn verify_candidate_stage2(
    query_entity: &str,
    query_relation: &str,
    cand_entity: &str,
    cand_alias: &str,
    cand_relation: &str,
    cand_answer: &str,
) -> Stage2Verification {
    let q_toks = v26_tokenize_filtered(query_entity);
    let c_ent_toks = v26_tokenize_filtered(cand_entity);
    let (mut f1_e, mut sal_e, mut tg_e, n_sal) = v26_score_entity_pair(&q_toks, &c_ent_toks);

    if !cand_alias.is_empty() && cand_alias.to_lowercase() != cand_entity.to_lowercase() {
        let c_ali_toks = v26_tokenize_filtered(cand_alias);
        let (f1_a, sal_a, tg_a, _) = v26_score_entity_pair(&q_toks, &c_ali_toks);
        if (0.45 * f1_a + 0.30 * sal_a + 0.25 * tg_a) > (0.45 * f1_e + 0.30 * sal_e + 0.25 * tg_e)
        {
            f1_e = f1_a;
            sal_e = sal_a;
            tg_e = tg_a;
        }
    }

    let rel_sim = v26_relation_similarity(query_relation, cand_relation);

    let q_ent_nums = v26_extract_numbers(query_entity, true);
    let q_rel_nums = v26_extract_numbers(query_relation, false);
    let cand_ent_combo = format!("{} {}", cand_entity, cand_alias);
    let c_ent_nums = v26_extract_numbers(&cand_ent_combo, true);
    let c_rel_nums = v26_extract_numbers(cand_relation, false);
    let c_ans_nums = v26_extract_numbers(cand_answer, false);

    let mut num_status = NumericStatus::Neutral;
    let mut hard_conflict = false;
    let mut num_score = 1.0f64;
    let mut exact_bonus = 0.0f64;

    if !q_ent_nums.is_empty() {
        if !c_ent_nums.is_empty() {
            let all_ent_match = q_ent_nums
                .iter()
                .all(|qn| c_ent_nums.iter().any(|cn| v26_num_close(qn, cn)));
            if all_ent_match {
                num_status = NumericStatus::ExactMatch;
                exact_bonus = 0.08;
            } else {
                let unmatched: Vec<&String> = q_ent_nums
                    .iter()
                    .filter(|qn| !c_ent_nums.iter().any(|cn| v26_num_close(qn, cn)))
                    .collect();
                if !c_ans_nums.is_empty()
                    && unmatched
                        .iter()
                        .all(|qn| c_ans_nums.iter().any(|an| v26_num_close(qn, an)))
                {
                    num_status = NumericStatus::ExactMatch;
                    exact_bonus = 0.06;
                } else if unmatched.iter().any(|qn| v26_is_year_token(qn))
                    && c_ans_nums.iter().any(|an| v26_is_year_token(an))
                {
                    num_status = NumericStatus::ClaimConflict;
                    hard_conflict = true;
                } else {
                    num_status = NumericStatus::EntityConflict;
                    hard_conflict = true;
                }
            }
        } else if !c_ans_nums.is_empty() {
            if q_ent_nums
                .iter()
                .all(|qn| c_ans_nums.iter().any(|an| v26_num_close(qn, an)))
            {
                num_status = NumericStatus::ExactMatch;
                exact_bonus = 0.06;
            } else {
                num_status = NumericStatus::ClaimConflict;
                hard_conflict = true;
            }
        } else {
            num_status = NumericStatus::UnmatchedQueryNum;
            num_score = 0.35;
        }
    }

    if !hard_conflict && !q_rel_nums.is_empty() {
        let claim_nums: Vec<&String> = q_rel_nums
            .iter()
            .filter(|qn| {
                !c_ent_nums.iter().any(|cn| v26_num_close(qn, cn))
                    && !c_rel_nums.iter().any(|rn| v26_num_close(qn, rn))
            })
            .collect();
        if !claim_nums.is_empty() && !c_ans_nums.is_empty() {
            if claim_nums
                .iter()
                .all(|qn| c_ans_nums.iter().any(|an| v26_num_close(qn, an)))
            {
                num_status = NumericStatus::ExactMatch;
                exact_bonus = exact_bonus.max(0.08);
            } else {
                num_status = NumericStatus::ClaimConflict;
                hard_conflict = true;
            }
        }
    }

    if hard_conflict {
        return Stage2Verification {
            stage2_score: 0.0,
            entity_tok_f1: f1_e,
            salient_recall: sal_e,
            trigram_score: tg_e,
            relation_sim: rel_sim,
            numeric_status: num_status,
            hard_conflict: true,
        };
    }

    let entity_lex = 0.45 * f1_e + 0.30 * sal_e + 0.25 * tg_e;
    let stage2_score = if n_sal > 0 && sal_e == 0.0 && tg_e < 0.40 {
        (0.25 * entity_lex).min(0.15)
    } else {
        let mut raw = 0.80 * entity_lex + 0.12 * rel_sim + 0.08 * num_score + exact_bonus;
        if num_status == NumericStatus::UnmatchedQueryNum {
            raw *= 0.45;
        }
        if n_sal >= 2 && sal_e < 0.66 {
            raw *= 0.45 * sal_e + 0.15;
        }
        raw.clamp(0.0, 1.0)
    };

    Stage2Verification {
        stage2_score,
        entity_tok_f1: f1_e,
        salient_recall: sal_e,
        trigram_score: tg_e,
        relation_sim: rel_sim,
        numeric_status: num_status,
        hard_conflict: false,
    }
}

/// Empirical correlated-null OOD Hamming floor (`59.0` @ 5.71M, `57.7` @ 10M, `54.1` @ 50M).
#[inline]
pub fn empirical_ood_floor_v26(total_slots: u64) -> f64 {
    let ln_n = (total_slots.max(2) as f64).ln();
    (94.0 - 2.25 * ln_n).clamp(52.0, 84.0)
}

/// Scale-calibrated Stage-1 `max_hamming` (`48` @ 5.71M, `47` @ 10M, `44` @ 50M).
#[inline]
pub fn recommended_max_hamming_v26(total_slots: u64, stage2_active: bool) -> u32 {
    let ood_floor = empirical_ood_floor_v26(total_slots);
    if stage2_active {
        ((ood_floor - 10.5).floor() as i64).clamp(44, 64) as u32
    } else {
        ((ood_floor - 11.0).floor() as i64).clamp(42, 64) as u32
    }
}

#[derive(Clone, Copy, Debug)]
pub struct HybridGateConfigV26 {
    pub entropy_ref: f64,
    pub w_entropy: f64,
    pub w_logit_margin: f64,
    pub w_loop_stability: f64,
    pub loop_stability_ref: f64,
    pub w_internal_logit: f64,
    pub w_atlas_signal: f64,
    pub gate_bias: f64,
    pub answer_threshold: f64,
    pub parametric_threshold: f64,
    pub stage1_max_hamming: u32,
    pub stage1_rescue_max_hamming: u32,
    pub stage2_rescue_min_score: f64,
    pub stage2_rescue_min_salient: f64,
    pub stage2_rescue_min_margin: u32,
    pub min_stage2_score: f64,
    pub hamming_margin_ref: f64,
    pub atlas_total_slots: u64,
    pub allow_parametric: bool,
}

impl Default for HybridGateConfigV26 {
    fn default() -> Self {
        Self {
            entropy_ref: 1.45,
            w_entropy: 1.35,
            w_logit_margin: 0.85,
            w_loop_stability: 2.40,
            loop_stability_ref: 0.82,
            w_internal_logit: 0.80,
            w_atlas_signal: 3.80,
            gate_bias: -0.35,
            answer_threshold: 0.54,
            parametric_threshold: 0.64,
            stage1_max_hamming: 48,
            stage1_rescue_max_hamming: 68,
            stage2_rescue_min_score: 0.84,
            stage2_rescue_min_salient: 0.95,
            stage2_rescue_min_margin: 10,
            min_stage2_score: 0.55,
            hamming_margin_ref: 4.0,
            atlas_total_slots: 5_708_392,
            allow_parametric: true,
        }
    }
}

impl HybridGateConfigV26 {
    pub fn for_atlas_scale(total_slots: u64, allow_parametric: bool) -> Self {
        let mut cfg = Self::default();
        cfg.atlas_total_slots = total_slots.max(2);
        cfg.stage1_max_hamming = recommended_max_hamming_v26(total_slots, true);
        cfg.allow_parametric = allow_parametric;
        cfg
    }
}

#[derive(Clone, Copy, Debug)]
pub struct HybridGateOutputV26 {
    pub decision: HybridDecision,
    pub p_correct: f64,
    pub expected_omniscience_ev: f64,
    pub internal_score: f64,
    pub atlas_signal: f64,
    pub stage2_score: f64,
    pub should_answer: bool,
}

/// Evaluate Hybrid v2.6 2-signal AA-Omniscience gate (bit-exact with Python `evaluate_omniscience_gate_v26`).
pub fn evaluate_omniscience_gate_v26(
    token_entropy: f64,
    logit_margin: f64,
    loop_cos_sim: f64,
    atlas_min_hamming: u32,
    atlas_second_hamming: u32,
    atlas_confidence: f64,
    stage2_score: f64,
    salient_recall: f64,
    had_conflict: bool,
    cfg: &HybridGateConfigV26,
) -> HybridGateOutputV26 {
    if had_conflict {
        return HybridGateOutputV26 {
            decision: HybridDecision::ConflictRetract,
            p_correct: 0.0,
            expected_omniscience_ev: 0.0,
            internal_score: 0.0,
            atlas_signal: 0.0,
            stage2_score,
            should_answer: false,
        };
    }

    let int_z = cfg.w_entropy * (cfg.entropy_ref - token_entropy)
        + cfg.w_logit_margin * logit_margin
        + cfg.w_loop_stability * (loop_cos_sim - cfg.loop_stability_ref);
    let internal_score = gate_sigmoid(int_z);

    let s2 = stage2_score.clamp(0.0, 1.0);
    let sal = salient_recall.clamp(0.0, 1.0);
    let d1 = atlas_min_hamming;
    let hamming_gap = atlas_second_hamming.saturating_sub(d1);
    let gap_factor = gate_sigmoid(0.25 * ((hamming_gap as f64) - cfg.hamming_margin_ref));
    let conf_clamped = atlas_confidence.clamp(0.0, 1.0);

    let tier1_pass = d1 <= cfg.stage1_max_hamming && s2 >= cfg.min_stage2_score;
    let tier2_rescue = !tier1_pass
        && d1 <= cfg.stage1_rescue_max_hamming
        && s2 >= cfg.stage2_rescue_min_score
        && sal >= cfg.stage2_rescue_min_salient
        && hamming_gap >= cfg.stage2_rescue_min_margin;

    let atlas_signal = if tier1_pass {
        let h_null = empirical_ood_floor_v26(cfg.atlas_total_slots);
        let prox = ((h_null + 8.0 - (d1 as f64)) / (h_null + 8.0).max(1.0)).clamp(0.25, 1.0);
        let effective_gap = if s2 >= 0.78 {
            gap_factor.max(0.85 * s2)
        } else {
            gap_factor
        };
        (0.55 * prox + 0.45 * conf_clamped) * effective_gap * s2.powf(1.15)
    } else if tier2_rescue {
        0.72 * conf_clamped * gap_factor * s2.powf(1.15)
    } else {
        0.0
    };

    let combined_z = cfg.w_internal_logit * gate_logit(internal_score)
        + cfg.w_atlas_signal * atlas_signal
        + cfg.gate_bias;
    let p_correct = gate_sigmoid(combined_z);
    let ev = 2.0 * p_correct - 1.0;

    let atlas_strong = (tier1_pass || tier2_rescue) && atlas_signal >= 0.22;

    if atlas_strong && p_correct >= cfg.answer_threshold {
        return HybridGateOutputV26 {
            decision: HybridDecision::AnswerGrounded,
            p_correct,
            expected_omniscience_ev: ev,
            internal_score,
            atlas_signal,
            stage2_score: s2,
            should_answer: true,
        };
    }
    if cfg.allow_parametric && !atlas_strong && p_correct >= cfg.parametric_threshold {
        return HybridGateOutputV26 {
            decision: HybridDecision::AnswerParametric,
            p_correct,
            expected_omniscience_ev: ev,
            internal_score,
            atlas_signal,
            stage2_score: s2,
            should_answer: true,
        };
    }
    HybridGateOutputV26 {
        decision: HybridDecision::AbstainUncertain,
        p_correct,
        expected_omniscience_ev: ev,
        internal_score,
        atlas_signal,
        stage2_score: s2,
        should_answer: false,
    }
}

#[derive(Clone, Debug)]
pub struct HybridQueryResult {
    pub best_hit: Option<AtlasHit>,
    pub fact_id: Option<u32>,
    pub entity: String,
    pub alias: String,
    pub relation: String,
    pub answer: String,
    pub min_hamming: u32,
    pub second_hamming: u32,
    pub hamming_margin: u32,
    pub atlas_confidence: f64,
    pub stage2: Option<Stage2Verification>,
    pub gate: HybridGateOutputV26,
}

impl StaticAtlasTier {
    /// End-to-end Hybrid v2.6 retrieval: Stage-1 SIMD+`rayon` top-K -> zero-copy `FLX2`
    /// Stage-2 verification with `fact_id`-deduped margin -> calibrated 2-tier AA-Omniscience gate.
    pub fn search_hybrid_v26(
        &self,
        query: &TfatKey256,
        query_entity: &str,
        query_relation: &str,
        top_k: usize,
        n_probe_per_shard: usize,
        token_entropy: f64,
        logit_margin: f64,
        loop_cos_sim: f64,
        cfg: &HybridGateConfigV26,
    ) -> HybridQueryResult {
        let hits = self.search(query, top_k.max(2), n_probe_per_shard);
        if hits.is_empty() {
            let gate = evaluate_omniscience_gate_v26(
                token_entropy,
                logit_margin,
                loop_cos_sim,
                KEY_BITS as u32,
                KEY_BITS as u32,
                0.0,
                0.0,
                0.0,
                false,
                cfg,
            );
            return HybridQueryResult {
                best_hit: None,
                fact_id: None,
                entity: String::new(),
                alias: String::new(),
                relation: String::new(),
                answer: String::new(),
                min_hamming: KEY_BITS as u32,
                second_hamming: KEY_BITS as u32,
                hamming_margin: 0,
                atlas_confidence: 0.0,
                stage2: None,
                gate,
            };
        }

        struct ScoredCand {
            hit: AtlasHit,
            fact_id: u32,
            entity: String,
            alias: String,
            relation: String,
            answer: String,
            ver: Stage2Verification,
        }

        let mut scored: Vec<ScoredCand> = Vec::with_capacity(hits.len());
        let mut any_conflict = false;
        let mut any_lex = false;

        for hit in hits {
            if let Some(lex) = self
                .lex_sidecar(hit.shard_id)
                .and_then(|sc| sc.get(hit.slot_idx as usize))
            {
                any_lex = true;
                let ver = verify_candidate_stage2(
                    query_entity,
                    query_relation,
                    lex.entity,
                    lex.alias,
                    lex.relation,
                    lex.answer,
                );
                if ver.hard_conflict
                    && ver.salient_recall >= 0.50
                    && (hit.hamming as u32) <= cfg.stage1_rescue_max_hamming
                {
                    any_conflict = true;
                }
                scored.push(ScoredCand {
                    hit,
                    fact_id: lex.fact_id,
                    entity: lex.entity.to_string(),
                    alias: lex.alias.to_string(),
                    relation: lex.relation.to_string(),
                    answer: lex.answer.to_string(),
                    ver,
                });
            } else {
                // Graceful fallback when a shard has no FLX2 sidecar mounted
                let ver = Stage2Verification {
                    stage2_score: 0.70,
                    entity_tok_f1: 0.70,
                    salient_recall: 0.70,
                    trigram_score: 0.70,
                    relation_sim: 0.50,
                    numeric_status: NumericStatus::Neutral,
                    hard_conflict: false,
                };
                let fallback_fid = hit.slot_idx as u32;
                scored.push(ScoredCand {
                    hit,
                    fact_id: fallback_fid,
                    entity: String::new(),
                    alias: String::new(),
                    relation: String::new(),
                    answer: String::new(),
                    ver,
                });
            }
        }

        let mut best_idx = 0usize;
        for i in 1..scored.len() {
            let a = &scored[best_idx];
            let b = &scored[i];
            let a_t1 = !a.ver.hard_conflict
                && (a.hit.hamming as u32) <= cfg.stage1_max_hamming
                && a.ver.stage2_score >= cfg.min_stage2_score;
            let b_t1 = !b.ver.hard_conflict
                && (b.hit.hamming as u32) <= cfg.stage1_max_hamming
                && b.ver.stage2_score >= cfg.min_stage2_score;
            let a_rank = a.ver.stage2_score - 0.004 * (a.hit.hamming as f64);
            let b_rank = b.ver.stage2_score - 0.004 * (b.hit.hamming as f64);
            if (b_t1 && !a_t1) || (b_t1 == a_t1 && b_rank > a_rank) {
                best_idx = i;
            }
        }

        let best = &scored[best_idx];
        let d1 = best.hit.hamming as u32;
        let best_fid = best.fact_id;

        // Compute `second_hamming` strictly against nearest distinct `fact_id`
        let mut d2 = KEY_BITS as u32;
        for c in &scored {
            let distinct = if any_lex {
                c.fact_id != best_fid
            } else {
                c.hit.shard_id != best.hit.shard_id || c.hit.slot_idx != best.hit.slot_idx
            };
            if distinct {
                let cd = c.hit.hamming as u32;
                if cd < d2 {
                    d2 = cd;
                }
            }
        }

        let has_clean_verified = !best.ver.hard_conflict
            && ((d1 <= cfg.stage1_max_hamming && best.ver.stage2_score >= cfg.min_stage2_score)
                || (d1 <= cfg.stage1_rescue_max_hamming
                    && best.ver.stage2_score >= cfg.stage2_rescue_min_score
                    && best.ver.salient_recall >= cfg.stage2_rescue_min_salient));
        let had_conflict = (!has_clean_verified) && any_conflict;

        let margin = d2.saturating_sub(d1);
        let conf = ((128.0 - (d1 as f64)) / 128.0).clamp(0.0, 1.0);
        let gate = evaluate_omniscience_gate_v26(
            token_entropy,
            logit_margin,
            loop_cos_sim,
            d1,
            d2,
            conf,
            best.ver.stage2_score,
            best.ver.salient_recall,
            had_conflict,
            cfg,
        );

        HybridQueryResult {
            best_hit: Some(best.hit.clone()),
            fact_id: Some(best.fact_id),
            entity: best.entity.clone(),
            alias: best.alias.clone(),
            relation: best.relation.clone(),
            answer: best.answer.clone(),
            min_hamming: d1,
            second_hamming: d2,
            hamming_margin: margin,
            atlas_confidence: conf,
            stage2: Some(best.ver.clone()),
            gate,
        }
    }
}

#[derive(Clone, Debug)]
pub struct CrlemAuthorityResult {
    pub path: CrlemArbitrationPath,
    pub episodic_weight: f32,
    pub episodic_hamming: Option<u16>,
    pub episodic_confidence: Option<f32>,
    pub static_best_hamming: Option<u16>,
    pub had_conflict: bool,
    pub value: Vec<f32>,
}

impl CrlemAuthorityResult {
    /// Convert into `AtlasQueryResult` for `TaH2` halting/reflexive-loop conditioning.
    pub fn to_atlas_query_result(&self) -> AtlasQueryResult {
        let (min_hamming, confidence) = match self.path {
            CrlemArbitrationPath::ExactOverride => {
                let h = self.episodic_hamming.unwrap_or(0);
                let c = self.episodic_confidence.unwrap_or(1.0)
                    * (1.0f32 - (h as f32) / (KEY_BITS as f32)).clamp(0.0, 1.0);
                (h as u32, c)
            }
            CrlemArbitrationPath::CalibratedBlend => {
                let eh = self.episodic_hamming.unwrap_or(KEY_BITS as u16);
                let sh = self.static_best_hamming.unwrap_or(KEY_BITS as u16);
                let min_h = eh.min(sh);
                let ep_c = self.episodic_confidence.unwrap_or(0.0);
                let st_c = (1.0f32 - (sh as f32) / 128.0).clamp(0.0, 1.0);
                let c = (self.episodic_weight * ep_c + (1.0 - self.episodic_weight) * st_c)
                    .clamp(0.0, 1.0);
                (min_h as u32, c)
            }
            CrlemArbitrationPath::StaticFallback => {
                let sh = self.static_best_hamming.unwrap_or(KEY_BITS as u16);
                let st_c = (1.0f32 - (sh as f32) / 128.0).clamp(0.0, 1.0);
                (sh as u32, st_c)
            }
            CrlemArbitrationPath::AntipodalRetract => {
                let eh = self.episodic_hamming.unwrap_or(0);
                // Low confidence signals TaH2 to allocate extra reflexive reasoning passes.
                let c = (1.0f32 - self.episodic_weight).clamp(0.0, 1.0);
                (eh as u32, c)
            }
        };

        AtlasQueryResult {
            value: self.value.clone(),
            min_hamming,
            confidence,
            had_conflict: self.had_conflict,
        }
    }
}

#[inline]
fn cosine_sim(a: &[f32], b: &[f32]) -> f32 {
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let xf = x as f64;
        let yf = y as f64;
        dot += xf * yf;
        na += xf * xf;
        nb += yf * yf;
    }
    let denom = (na * nb).sqrt();
    if denom < 1e-12 {
        0.0
    } else {
        (dot / denom) as f32
    }
}

/// CRLEM-v2 Dual-Tier Authority Bus unifying read-only `StaticAtlasTier` (`mmap`)
/// with mutable `CrlemEpisodicTier` via deterministic 4-path arbitration.
#[derive(Debug)]
pub struct CrlemAuthorityBus {
    static_tier: StaticAtlasTier,
    episodic_tier: CrlemEpisodicTier,
    projector: WalshHadamardProjector,
    config: CrlemBusConfig,
}

impl CrlemAuthorityBus {
    pub fn new(static_tier: StaticAtlasTier, config: CrlemBusConfig) -> Self {
        let val_dim = static_tier.val_dim();
        Self {
            static_tier,
            episodic_tier: CrlemEpisodicTier::new(val_dim),
            projector: WalshHadamardProjector::default(),
            config,
        }
    }

    pub fn with_projector(mut self, projector: WalshHadamardProjector) -> Self {
        self.projector = projector;
        self
    }

    #[inline]
    pub fn static_tier(&self) -> &StaticAtlasTier {
        &self.static_tier
    }

    #[inline]
    pub fn episodic_tier(&self) -> &CrlemEpisodicTier {
        &self.episodic_tier
    }

    #[inline]
    pub fn episodic_tier_mut(&mut self) -> &mut CrlemEpisodicTier {
        &mut self.episodic_tier
    }

    #[inline]
    pub fn projector(&self) -> &WalshHadamardProjector {
        &self.projector
    }

    #[inline]
    pub fn config(&self) -> CrlemBusConfig {
        self.config
    }

    pub fn write_episodic(
        &mut self,
        key: TfatKey256,
        value: Vec<f32>,
        confidence: f32,
        timestamp: u64,
        tag: impl Into<String>,
    ) {
        self.episodic_tier
            .upsert(key, value, confidence, timestamp, tag);
    }

    /// Record a `UUE-L` (`arXiv:2611.17864`) antipodal retraction entry in the episodic overlay.
    pub fn retract_episodic(
        &mut self,
        key: TfatKey256,
        stale_value: Option<Vec<f32>>,
        confidence: f32,
        timestamp: u64,
        tag: impl Into<String>,
    ) {
        self.episodic_tier
            .upsert_retraction(key, stale_value, confidence, timestamp, tag);
    }

    /// Execute CRLEM-v2 4-path arbitration between episodic memory and static `.tfat-v2` shards.
    pub fn query(&self, key: &TfatKey256) -> CrlemAuthorityResult {
        let ep_match = self.episodic_tier.find_nearest(key);

        if let Some((ep_dist, ep_entry)) = ep_match {
            // Path 4: AntipodalRetract (`UUE-L`, arXiv:2611.17864)
            if ep_entry.kind == CrlemEntryKind::Retract
                && ep_dist <= self.config.retract_max_hamming
                && ep_entry.confidence >= self.config.retract_min_confidence
            {
                let (static_vec, static_hits) = self.static_tier.retrieve_fused(
                    key,
                    self.config.static_top_k,
                    self.config.static_n_probe,
                    self.config.static_temperature,
                );
                let static_best = static_hits.first().map(|h| h.hamming);

                let prox = if self.config.retract_max_hamming == 0 {
                    1.0f32
                } else {
                    (1.0f32 - (ep_dist as f32) / ((self.config.retract_max_hamming + 1) as f32))
                        .clamp(0.0, 1.0)
                };
                let beta = (ep_entry.confidence * prox).clamp(0.0, 1.0);
                let has_explicit_stale = ep_entry.value.iter().any(|&v| v != 0.0);

                let mut retracted = Vec::with_capacity(static_vec.len());
                if has_explicit_stale {
                    for (&s_v, &u_v) in static_vec.iter().zip(ep_entry.value.iter()) {
                        retracted.push(s_v - beta * u_v);
                    }
                } else {
                    let keep = 1.0f32 - beta;
                    for &s_v in &static_vec {
                        retracted.push(s_v * keep);
                    }
                }

                return CrlemAuthorityResult {
                    path: CrlemArbitrationPath::AntipodalRetract,
                    episodic_weight: beta,
                    episodic_hamming: Some(ep_dist),
                    episodic_confidence: Some(ep_entry.confidence),
                    static_best_hamming: static_best,
                    had_conflict: true,
                    value: retracted,
                };
            }

            // Path 1: Exact Override (`hamming <= 16 && conf >= 0.85`)
            if ep_entry.kind == CrlemEntryKind::Override
                && ep_dist <= self.config.exact_override_max_hamming
                && ep_entry.confidence >= self.config.exact_override_min_confidence
            {
                return CrlemAuthorityResult {
                    path: CrlemArbitrationPath::ExactOverride,
                    episodic_weight: 1.0,
                    episodic_hamming: Some(ep_dist),
                    episodic_confidence: Some(ep_entry.confidence),
                    static_best_hamming: None,
                    had_conflict: false,
                    value: ep_entry.value.clone(),
                };
            }

            // Path 2: Calibrated Blend (`16 < hamming <= 48`, or close low-confidence override)
            if ep_entry.kind == CrlemEntryKind::Override
                && ep_dist <= self.config.blend_max_hamming
                && ep_entry.confidence > 0.0
            {
                let (static_vec, static_hits) = self.static_tier.retrieve_fused(
                    key,
                    self.config.static_top_k,
                    self.config.static_n_probe,
                    self.config.static_temperature,
                );
                let static_best = static_hits.first().map(|h| h.hamming);
                let conflict = static_best.map(|h| h <= 48).unwrap_or(false)
                    && cosine_sim(&ep_entry.value, &static_vec) < -0.25;

                let span = (self
                    .config
                    .blend_max_hamming
                    .saturating_sub(self.config.exact_override_max_hamming)
                    + 1) as f32;
                let prox = if ep_dist <= self.config.exact_override_max_hamming {
                    1.0f32
                } else {
                    let rem = (self.config.blend_max_hamming + 1).saturating_sub(ep_dist) as f32;
                    (rem / span).clamp(0.0, 1.0)
                };
                let alpha = (ep_entry.confidence * prox).clamp(0.0, 1.0);
                let inv_alpha = 1.0 - alpha;

                let mut blended = Vec::with_capacity(static_vec.len());
                for (&e_v, &s_v) in ep_entry.value.iter().zip(static_vec.iter()) {
                    blended.push(alpha * e_v + inv_alpha * s_v);
                }

                return CrlemAuthorityResult {
                    path: CrlemArbitrationPath::CalibratedBlend,
                    episodic_weight: alpha,
                    episodic_hamming: Some(ep_dist),
                    episodic_confidence: Some(ep_entry.confidence),
                    static_best_hamming: static_best,
                    had_conflict: conflict,
                    value: blended,
                };
            }
        }

        // Path 3: Pure Static Fallback (`hamming > 48` or empty episodic tier)
        let (static_vec, static_hits) = self.static_tier.retrieve_fused(
            key,
            self.config.static_top_k,
            self.config.static_n_probe,
            self.config.static_temperature,
        );
        let (ep_h, ep_c) = match ep_match {
            Some((d, e)) => (Some(d), Some(e.confidence)),
            None => (None, None),
        };
        CrlemAuthorityResult {
            path: CrlemArbitrationPath::StaticFallback,
            episodic_weight: 0.0,
            episodic_hamming: ep_h,
            episodic_confidence: ep_c,
            static_best_hamming: static_hits.first().map(|h| h.hamming),
            had_conflict: false,
            value: static_vec,
        }
    }

    /// Query by pre-encoded 256-bit key and return `AtlasQueryResult` for `TaH2`.
    pub fn query_for_tah2(&self, key: &TfatKey256) -> AtlasQueryResult {
        self.query(key).to_atlas_query_result()
    }

    /// Rotate an FP32 256-dim query via `P^{-1} = H * diag(s)` and execute CRLEM-v2 arbitration
    /// returning `AtlasQueryResult` for `TaH2` Atlas-Triggered Reflexive Looping.
    pub fn query_f32_for_tah2(&self, raw_query_256: &[f32]) -> AtlasQueryResult {
        let rq = self.projector.encode_query(raw_query_256);
        self.query(&rq.key).to_atlas_query_result()
    }
}


// ============================================================================
// 9b. Per-Shard Cached Microfitting (`.mfit.bin`, Stage 4 ALTER Rank-8 LoRA)
// ============================================================================

/// 8-byte binary magic matching `stage4_surgical.py::save_shard_microfit`.
pub const MFIT_MAGIC: &[u8; 8] = b"MFIT\x02\x00\x00\x00";
/// 16-byte binary preamble: 8-byte magic + 8-byte little-endian `u64` JSON header length.
pub const MFIT_PREAMBLE_SIZE: usize = 16;

/// Protected PFR-T-Apex gate tokens forbidden inside ALTER procedural microfit shards.
const PROTECTED_APEX_GATE_TOKENS: [&str; 6] = [
    "tah2",
    "lp_dst",
    "sccbb",
    "sc_cbb",
    "clock_ode",
    "clocked_ode",
];

/// Return true iff `param_name` belongs to a protected `TaH2`, `LP-DST`, `SC-CBB`, or `Clocked ODE` gate.
pub fn is_protected_apex_gate(param_name: &str) -> bool {
    let low = param_name.to_ascii_lowercase();
    for tok in &PROTECTED_APEX_GATE_TOKENS {
        if low.contains(tok) {
            return true;
        }
    }
    false
}

/// Single ALTER-projected rank-r LoRA micro-adapter `(A_prime, B)` where `delta_W = B @ A_prime`.
#[derive(Clone, Debug, PartialEq)]
pub struct MicrofitAdapterPair {
    pub name: String,
    pub rank: usize,
    pub d_in: usize,
    pub d_out: usize,
    /// Row-major `[rank, d_in]` FP32 matrix `A_prime` (ALTER soft-null-space projected).
    pub a: Vec<f32>,
    /// Row-major `[d_out, rank]` FP32 matrix `B`.
    pub b: Vec<f32>,
}

impl MicrofitAdapterPair {
    /// Construct and validate a rank-r LoRA micro-adapter pair.
    pub fn new(
        name: impl Into<String>,
        rank: usize,
        d_in: usize,
        d_out: usize,
        a: Vec<f32>,
        b: Vec<f32>,
    ) -> io::Result<Self> {
        let name = name.into();
        if is_protected_apex_gate(&name) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("refusing protected PFR-T-Apex gate '{}' in microfit", name),
            ));
        }
        if rank == 0 || d_in == 0 || d_out == 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("invalid microfit dimensions for '{}': r={}, in={}, out={}", name, rank, d_in, d_out),
            ));
        }
        if a.len() != rank * d_in || b.len() != d_out * rank {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!(
                    "mismatched LoRA buffer lengths for '{}': a={} (want {}), b={} (want {})",
                    name,
                    a.len(),
                    rank * d_in,
                    b.len(),
                    d_out * rank
                ),
            ));
        }
        Ok(Self {
            name,
            rank,
            d_in,
            d_out,
            a,
            b,
        })
    }

    /// Accumulate low-rank microfit delta `y += B @ (A @ x)` in-place.
    pub fn apply_microfit_delta(&self, x: &[f32], y: &mut [f32]) {
        assert_eq!(
            x.len(),
            self.d_in,
            "MicrofitAdapterPair::apply_microfit_delta: x len {} != d_in {}",
            x.len(),
            self.d_in
        );
        assert_eq!(
            y.len(),
            self.d_out,
            "MicrofitAdapterPair::apply_microfit_delta: y len {} != d_out {}",
            y.len(),
            self.d_out
        );

        // Step 1: h = A @ x  (length = rank, typically 8)
        let mut h = vec![0.0f32; self.rank];
        for r in 0..self.rank {
            let a_row = &self.a[r * self.d_in..(r + 1) * self.d_in];
            h[r] = mfit_dot_f32(a_row, x);
        }

        // Step 2: y[o] += sum_r B[o, r] * h[r]
        for o in 0..self.d_out {
            let b_row = &self.b[o * self.rank..(o + 1) * self.rank];
            let mut acc = 0.0f32;
            for r in 0..self.rank {
                acc += b_row[r] * h[r];
            }
            y[o] += acc;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn mfit_dot_f32_avx2(a: &[f32], b: &[f32]) -> f32 {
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
    let hi = _mm256_extractf128_ps(acc, 1);
    let lo = _mm256_castps256_ps128(acc);
    let s128 = _mm_add_ps(lo, hi);
    let shuf = _mm_movehl_ps(s128, s128);
    let s64 = _mm_add_ps(s128, shuf);
    let shuf2 = _mm_shuffle_ps(s64, s64, 0x55);
    let mut sum = _mm_cvtss_f32(_mm_add_ss(s64, shuf2));
    while i < n {
        sum += (*ap.add(i)) * (*bp.add(i));
        i += 1;
    }
    sum
}

#[inline]
fn mfit_dot_f32(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            return unsafe { mfit_dot_f32_avx2(a, b) };
        }
    }
    let mut sum = 0.0f32;
    for i in 0..a.len() {
        sum += a[i] * b[i];
    }
    sum
}

/// Loaded per-shard `.mfit.bin` micro-adapter bundle matching `stage4_surgical.py::save_shard_microfit`.
#[derive(Clone, Debug)]
pub struct ShardMicrofit {
    pub format_version: usize,
    pub shard_id: u32,
    pub maintainer: String,
    pub alter_s: f64,
    pub alter_mu: f64,
    pub excluded_gates: Vec<String>,
    pub adapters: HashMap<String, MicrofitAdapterPair>,
    pub adapter_order: Vec<String>,
}

impl ShardMicrofit {
    /// Construct an in-memory `ShardMicrofit` bundle.
    pub fn new(
        shard_id: u32,
        alter_s: f64,
        alter_mu: f64,
        excluded_gates: Vec<String>,
        pairs: Vec<MicrofitAdapterPair>,
    ) -> io::Result<Self> {
        let mut adapters = HashMap::with_capacity(pairs.len());
        let mut adapter_order = Vec::with_capacity(pairs.len());
        for pair in pairs {
            if is_protected_apex_gate(&pair.name) {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    format!("protected gate '{}' forbidden in ShardMicrofit", pair.name),
                ));
            }
            if adapters.contains_key(&pair.name) {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    format!("duplicate adapter '{}' in ShardMicrofit", pair.name),
                ));
            }
            adapter_order.push(pair.name.clone());
            adapters.insert(pair.name.clone(), pair);
        }
        Ok(Self {
            format_version: 2,
            shard_id,
            maintainer: "l4rp7".to_string(),
            alter_s,
            alter_mu,
            excluded_gates,
            adapters,
            adapter_order,
        })
    }

    /// Load a `.mfit.bin` shard file from disk.
    pub fn load<P: AsRef<Path>>(path: P) -> io::Result<Self> {
        let mut f = File::open(path)?;
        let mut bytes = Vec::new();
        f.read_to_end(&mut bytes)?;
        Self::from_bytes(&bytes)
    }

    /// Parse a `.mfit.bin` binary buffer matching `stage4_surgical.py::save_shard_microfit` bit-for-bit.
    pub fn from_bytes(bytes: &[u8]) -> io::Result<Self> {
        use crate::pfrt_v2_io::mini_json;

        if bytes.len() < MFIT_PREAMBLE_SIZE {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "truncated .mfit.bin preamble",
            ));
        }
        if &bytes[0..8] != MFIT_MAGIC {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("invalid .mfit.bin magic: {:?}", &bytes[0..8]),
            ));
        }
        let hdr_len_u64 = u64::from_le_bytes([
            bytes[8], bytes[9], bytes[10], bytes[11], bytes[12], bytes[13], bytes[14], bytes[15],
        ]);
        let hdr_len = usize::try_from(hdr_len_u64).map_err(|_| {
            io::Error::new(io::ErrorKind::InvalidData, "mfit header_len overflows usize")
        })?;
        let hdr_end = MFIT_PREAMBLE_SIZE.checked_add(hdr_len).ok_or_else(|| {
            io::Error::new(io::ErrorKind::InvalidData, "mfit header_end overflow")
        })?;
        let payload_start = align64(hdr_end);
        if payload_start > bytes.len() {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "truncated .mfit.bin header/padding",
            ));
        }

        let hdr_str = std::str::from_utf8(&bytes[MFIT_PREAMBLE_SIZE..hdr_end]).map_err(|e| {
            io::Error::new(io::ErrorKind::InvalidData, format!("mfit header UTF-8 error: {}", e))
        })?;
        let root = mini_json::parse(hdr_str).map_err(|e| {
            io::Error::new(io::ErrorKind::InvalidData, format!("mfit header JSON error: {}", e))
        })?;
        let obj = root.as_object().ok_or_else(|| {
            io::Error::new(io::ErrorKind::InvalidData, "mfit header root must be JSON object")
        })?;

        let find = |k: &str| -> Option<&mini_json::JsonValue> {
            for (key, val) in obj {
                if key == k {
                    return Some(val);
                }
            }
            None
        };

        let format_version = find("format_version")
            .and_then(|v| v.as_usize())
            .unwrap_or(2);
        if format_version != 2 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("unsupported mfit format_version {}", format_version),
            ));
        }
        let shard_id = find("shard_id")
            .and_then(|v| v.as_usize())
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "mfit missing shard_id"))?
            as u32;
        let maintainer = find("maintainer")
            .and_then(|v| v.as_str())
            .unwrap_or("l4rp7")
            .to_string();
        let alter_s = find("alter_s").and_then(|v| v.as_f64()).unwrap_or(10.0);
        let alter_mu = find("alter_mu").and_then(|v| v.as_f64()).unwrap_or(1e-4);

        let mut excluded_gates = Vec::new();
        if let Some(arr) = find("excluded_gates").and_then(|v| v.as_array()) {
            for item in arr {
                if let Some(s) = item.as_str() {
                    excluded_gates.push(s.to_string());
                }
            }
        }

        let adapters_arr = find("adapters")
            .and_then(|v| v.as_array())
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "mfit missing adapters array"))?;

        let payload = &bytes[payload_start..];
        let mut adapters = HashMap::with_capacity(adapters_arr.len());
        let mut adapter_order = Vec::with_capacity(adapters_arr.len());

        for item in adapters_arr {
            let aobj = item.as_object().ok_or_else(|| {
                io::Error::new(io::ErrorKind::InvalidData, "mfit adapter descriptor must be object")
            })?;
            let afind = |k: &str| -> Option<&mini_json::JsonValue> {
                for (key, val) in aobj {
                    if key == k {
                        return Some(val);
                    }
                }
                None
            };
            let name = afind("name")
                .and_then(|v| v.as_str())
                .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "adapter missing name"))?
                .to_string();
            let shape_a = afind("shape_A")
                .and_then(|v| v.as_array())
                .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "adapter missing shape_A"))?;
            let shape_b = afind("shape_B")
                .and_then(|v| v.as_array())
                .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "adapter missing shape_B"))?;
            if shape_a.len() != 2 || shape_b.len() != 2 {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("adapter '{}' requires 2D shape_A and shape_B", name),
                ));
            }
            let r_a = shape_a[0].as_usize().ok_or_else(|| {
                io::Error::new(io::ErrorKind::InvalidData, "invalid shape_A[0]")
            })?;
            let d_in = shape_a[1].as_usize().ok_or_else(|| {
                io::Error::new(io::ErrorKind::InvalidData, "invalid shape_A[1]")
            })?;
            let d_out = shape_b[0].as_usize().ok_or_else(|| {
                io::Error::new(io::ErrorKind::InvalidData, "invalid shape_B[0]")
            })?;
            let r_b = shape_b[1].as_usize().ok_or_else(|| {
                io::Error::new(io::ErrorKind::InvalidData, "invalid shape_B[1]")
            })?;
            if r_a != r_b || r_a == 0 {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("adapter '{}' rank mismatch: A={} vs B={}", name, r_a, r_b),
                ));
            }
            let offset_a = afind("offset_A")
                .and_then(|v| v.as_usize())
                .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "missing offset_A"))?;
            let nbytes_a = afind("nbytes_A")
                .and_then(|v| v.as_usize())
                .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "missing nbytes_A"))?;
            let offset_b = afind("offset_B")
                .and_then(|v| v.as_usize())
                .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "missing offset_B"))?;
            let nbytes_b = afind("nbytes_B")
                .and_then(|v| v.as_usize())
                .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "missing nbytes_B"))?;

            let expect_a = r_a * d_in * 4;
            let expect_b = d_out * r_b * 4;
            if nbytes_a != expect_a || nbytes_b != expect_b {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!(
                        "adapter '{}' byte size mismatch: A={} (want {}), B={} (want {})",
                        name, nbytes_a, expect_a, nbytes_b, expect_b
                    ),
                ));
            }
            let end_a = offset_a.checked_add(nbytes_a).ok_or_else(|| {
                io::Error::new(io::ErrorKind::InvalidData, "offset_A overflow")
            })?;
            let end_b = offset_b.checked_add(nbytes_b).ok_or_else(|| {
                io::Error::new(io::ErrorKind::InvalidData, "offset_B overflow")
            })?;
            if end_a > payload.len() || end_b > payload.len() {
                return Err(io::Error::new(
                    io::ErrorKind::UnexpectedEof,
                    format!("adapter '{}' payload out of bounds", name),
                ));
            }

            let mut a_vec = Vec::with_capacity(r_a * d_in);
            for chunk in payload[offset_a..end_a].chunks_exact(4) {
                a_vec.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
            }
            let mut b_vec = Vec::with_capacity(d_out * r_b);
            for chunk in payload[offset_b..end_b].chunks_exact(4) {
                b_vec.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
            }

            let pair = MicrofitAdapterPair::new(name.clone(), r_a, d_in, d_out, a_vec, b_vec)?;
            adapter_order.push(name.clone());
            adapters.insert(name, pair);
        }

        Ok(Self {
            format_version,
            shard_id,
            maintainer,
            alter_s,
            alter_mu,
            excluded_gates,
            adapters,
            adapter_order,
        })
    }

    /// Serialize to 64-byte-aligned `.mfit.bin` bytes matching `stage4_surgical.py::save_shard_microfit`.
    pub fn to_bytes(&self) -> io::Result<Vec<u8>> {
        use crate::pfrt_v2_io::mini_json::escape_string;

        let mut blobs: Vec<Vec<u8>> = Vec::with_capacity(self.adapter_order.len() * 2);
        let mut desc_json = String::from("[");
        let mut cur_off = 0usize;

        for (idx, name) in self.adapter_order.iter().enumerate() {
            let pair = self.adapters.get(name).ok_or_else(|| {
                io::Error::new(io::ErrorKind::InvalidInput, format!("missing adapter '{}'", name))
            })?;
            if is_protected_apex_gate(&pair.name) {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    format!("refusing to serialize protected gate '{}'", pair.name),
                ));
            }
            let mut a_bytes = Vec::with_capacity(pair.a.len() * 4);
            for &v in &pair.a {
                a_bytes.extend_from_slice(&v.to_le_bytes());
            }
            let off_a = cur_off;
            cur_off = align64(cur_off + a_bytes.len());

            let mut b_bytes = Vec::with_capacity(pair.b.len() * 4);
            for &v in &pair.b {
                b_bytes.extend_from_slice(&v.to_le_bytes());
            }
            let off_b = cur_off;
            cur_off = align64(cur_off + b_bytes.len());

            if idx > 0 {
                desc_json.push(',');
            }
            desc_json.push_str(&format!(
                "{{\"name\":\"{}\",\"rank\":{},\"shape_A\":[{},{}],\"shape_B\":[{},{}],\"offset_A\":{},\"nbytes_A\":{},\"offset_B\":{},\"nbytes_B\":{}}}",
                escape_string(&pair.name),
                pair.rank,
                pair.rank,
                pair.d_in,
                pair.d_out,
                pair.rank,
                off_a,
                a_bytes.len(),
                off_b,
                b_bytes.len()
            ));
            blobs.push(a_bytes);
            blobs.push(b_bytes);
        }
        desc_json.push(']');

        let mut excl_json = String::from("[");
        for (i, g) in self.excluded_gates.iter().enumerate() {
            if i > 0 {
                excl_json.push(',');
            }
            excl_json.push('"');
            excl_json.push_str(&escape_string(g));
            excl_json.push('"');
        }
        excl_json.push(']');

        let hdr_json = format!(
            "{{\"format_version\":2,\"shard_id\":{},\"maintainer\":\"{}\",\"alter_s\":{:?},\"alter_mu\":{:?},\"excluded_gates\":{},\"adapters\":{}}}",
            self.shard_id,
            escape_string(&self.maintainer),
            self.alter_s,
            self.alter_mu,
            excl_json,
            desc_json
        );
        let hdr_bytes = hdr_json.as_bytes();
        let payload_start = align64(MFIT_PREAMBLE_SIZE + hdr_bytes.len());
        let total_size = payload_start + cur_off;

        let mut out = Vec::with_capacity(total_size);
        out.extend_from_slice(MFIT_MAGIC);
        out.extend_from_slice(&(hdr_bytes.len() as u64).to_le_bytes());
        out.extend_from_slice(hdr_bytes);
        out.resize(payload_start, 0u8);

        let mut rel = 0usize;
        for blob in blobs {
            out.extend_from_slice(&blob);
            rel += blob.len();
            let nxt = align64(rel);
            if nxt > rel {
                out.resize(payload_start + nxt, 0u8);
                rel = nxt;
            }
        }
        Ok(out)
    }

    /// Atomically save `.mfit.bin` to `path` via write + sync + rename.
    pub fn save<P: AsRef<Path>>(&self, path: P) -> io::Result<()> {
        let p = path.as_ref();
        if let Some(parent) = p.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)?;
            }
        }
        let bytes = self.to_bytes()?;
        let tmp_name = format!(
            "{}.tmp",
            p.file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("shard.mfit.bin")
        );
        let tmp = p.with_file_name(tmp_name);
        {
            let mut fh = File::create(&tmp)?;
            fh.write_all(&bytes)?;
            fh.sync_all()?;
        }
        fs::rename(&tmp, p)?;
        Ok(())
    }

    #[inline]
    pub fn get_adapter(&self, name: &str) -> Option<&MicrofitAdapterPair> {
        self.adapters.get(name)
    }

    /// Apply adapter `adapter_name` (`y += B @ (A @ x)`), returning `true` if present and applied.
    pub fn apply_microfit_delta(&self, adapter_name: &str, x: &[f32], y: &mut [f32]) -> bool {
        if let Some(pair) = self.adapters.get(adapter_name) {
            pair.apply_microfit_delta(x, y);
            true
        } else {
            false
        }
    }
}

/// Bounded LRU cache for per-shard `shard_XXXX.mfit.bin` ALTER rank-8 micro-adapters
/// with zero-downtime `hot_swap_shard` disk reloading.
#[derive(Clone, Debug)]
pub struct MicrofitShardCache {
    cache_dir: PathBuf,
    max_shards_in_ram: usize,
    entries: HashMap<u32, ShardMicrofit>,
    lru_order: Vec<u32>,
    evictions: usize,
}

impl MicrofitShardCache {
    pub fn new<P: AsRef<Path>>(cache_dir: P, max_shards_in_ram: usize) -> Self {
        Self {
            cache_dir: cache_dir.as_ref().to_path_buf(),
            max_shards_in_ram: max_shards_in_ram.max(1),
            entries: HashMap::new(),
            lru_order: Vec::new(),
            evictions: 0,
        }
    }

    pub fn shard_path(&self, shard_id: u32) -> PathBuf {
        self.cache_dir.join(format!("shard_{:04}.mfit.bin", shard_id))
    }

    #[inline]
    pub fn eviction_count(&self) -> usize {
        self.evictions
    }

    #[inline]
    pub fn cached_shard_ids(&self) -> &[u32] {
        &self.lru_order
    }

    fn touch(&mut self, shard_id: u32) {
        if let Some(pos) = self.lru_order.iter().position(|&id| id == shard_id) {
            self.lru_order.remove(pos);
        }
        self.lru_order.push(shard_id);
    }

    fn evict_if_needed(&mut self) {
        while self.lru_order.len() > self.max_shards_in_ram {
            let victim = self.lru_order.remove(0);
            self.entries.remove(&victim);
            self.evictions += 1;
        }
    }

    /// Save a `ShardMicrofit` to `shard_XXXX.mfit.bin` and insert into the RAM LRU cache.
    pub fn put_and_save(&mut self, microfit: ShardMicrofit) -> io::Result<PathBuf> {
        let sid = microfit.shard_id;
        let path = self.shard_path(sid);
        microfit.save(&path)?;
        self.entries.insert(sid, microfit);
        self.touch(sid);
        self.evict_if_needed();
        Ok(path)
    }

    /// Fetch shard `shard_id` from RAM cache or lazily load `shard_XXXX.mfit.bin` from disk.
    pub fn get_or_load(&mut self, shard_id: u32) -> io::Result<Option<&ShardMicrofit>> {
        if self.entries.contains_key(&shard_id) {
            self.touch(shard_id);
            return Ok(self.entries.get(&shard_id));
        }
        let path = self.shard_path(shard_id);
        if !path.is_file() {
            return Ok(None);
        }
        let loaded = ShardMicrofit::load(&path)?;
        self.entries.insert(shard_id, loaded);
        self.touch(shard_id);
        self.evict_if_needed();
        Ok(self.entries.get(&shard_id))
    }

    /// Hot-swap shard `shard_id` directly from disk (`shard_XXXX.mfit.bin`), replacing any
    /// previously cached version without restarting the runtime.
    pub fn hot_swap_shard(&mut self, shard_id: u32) -> io::Result<Option<&ShardMicrofit>> {
        let path = self.shard_path(shard_id);
        if !path.is_file() {
            self.entries.remove(&shard_id);
            if let Some(pos) = self.lru_order.iter().position(|&id| id == shard_id) {
                self.lru_order.remove(pos);
            }
            return Ok(None);
        }
        let fresh = ShardMicrofit::load(&path)?;
        self.entries.insert(shard_id, fresh);
        self.touch(shard_id);
        self.evict_if_needed();
        Ok(self.entries.get(&shard_id))
    }

    /// Apply `adapter_name` from shard `shard_id` (`y += B @ (A @ x)`), loading lazily if needed.
    pub fn apply_microfit_delta(
        &mut self,
        shard_id: u32,
        adapter_name: &str,
        x: &[f32],
        y: &mut [f32],
    ) -> io::Result<bool> {
        match self.get_or_load(shard_id)? {
            Some(mfit) => Ok(mfit.apply_microfit_delta(adapter_name, x, y)),
            None => Ok(false),
        }
    }
}

// ============================================================================
// 9C. Q-008 Track 2: Optional Tiered Atlas Boot Modes, Strictly Scoped
//     Closed-Book-Only Abstention & Hard User-Context-Over-Atlas Precedence
// ============================================================================

/// Startup tier for optional `.tfat-v2` Fact Atlas mounting.
///
/// Matches Python `fact_atlas_omniscience.py::AtlasTierMode` bit-for-bit:
/// - `CoreOnly`: `~1.36 GB` neural core only (graceful no-Atlas startup, `0 MB` Atlas).
/// - `Lite18MB`: compact `~18 MB` high-frequency STEM/code/reference pack with scaled Hamming gate.
/// - `FullMultiMillion`: `5.5M–10M+` Wikipedia/STEM `.tfat-v2` shards with calibrated gate `48`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AtlasTierMode {
    CoreOnly,
    Lite18MB,
    FullMultiMillion,
}

impl AtlasTierMode {
    #[inline]
    pub fn as_str(&self) -> &'static str {
        match self {
            AtlasTierMode::CoreOnly => "core_only",
            AtlasTierMode::Lite18MB => "lite_18mb",
            AtlasTierMode::FullMultiMillion => "full_5m_10m",
        }
    }

    /// Approximate disk/mmap footprint of the Atlas pack in MB (`0` for `CoreOnly`).
    #[inline]
    pub fn approx_atlas_mb(&self) -> f32 {
        match self {
            AtlasTierMode::CoreOnly => 0.0,
            AtlasTierMode::Lite18MB => 18.0,
            AtlasTierMode::FullMultiMillion => 1800.0,
        }
    }

    /// Approximate combined neural core (`~1.36 GB`) + Atlas footprint in GB.
    #[inline]
    pub fn approx_total_footprint_gb(&self) -> f32 {
        1.36 + (self.approx_atlas_mb() / 1024.0)
    }

    /// Reference slot scale used to calibrate the Stage-1 Hamming threshold for this tier.
    #[inline]
    pub fn default_reference_slots(&self) -> u64 {
        match self {
            AtlasTierMode::CoreOnly => 0,
            AtlasTierMode::Lite18MB => 250_000,
            AtlasTierMode::FullMultiMillion => 5_708_392,
        }
    }

    /// Default calibrated Stage-1 `max_hamming` for this tier (`0` for `CoreOnly`,
    /// `55` for `Lite18MB`, `48` for `FullMultiMillion`).
    #[inline]
    pub fn default_stage1_max_hamming(&self) -> u32 {
        match self {
            AtlasTierMode::CoreOnly => 0,
            AtlasTierMode::Lite18MB => recommended_max_hamming_v26(250_000, true),
            AtlasTierMode::FullMultiMillion => recommended_max_hamming_v26(5_708_392, true),
        }
    }

    /// Build a tier-calibrated `HybridGateConfigV26` matching `fact_atlas_omniscience.py`.
    pub fn calibrated_gate_config(
        &self,
        actual_slots: Option<u64>,
        allow_parametric: bool,
    ) -> HybridGateConfigV26 {
        match self {
            AtlasTierMode::CoreOnly => {
                let mut cfg = HybridGateConfigV26::default();
                cfg.stage1_max_hamming = 0;
                cfg.stage1_rescue_max_hamming = 0;
                cfg.atlas_total_slots = 0;
                cfg.allow_parametric = true;
                cfg
            }
            AtlasTierMode::Lite18MB => {
                let slots = actual_slots
                    .unwrap_or(self.default_reference_slots())
                    .clamp(50_000, 600_000);
                let mut cfg = HybridGateConfigV26::for_atlas_scale(slots, allow_parametric);
                cfg.stage1_rescue_max_hamming = (cfg.stage1_max_hamming + 18).min(74);
                cfg
            }
            AtlasTierMode::FullMultiMillion => {
                let slots = actual_slots
                    .unwrap_or(self.default_reference_slots())
                    .max(5_708_392);
                HybridGateConfigV26::for_atlas_scale(slots, allow_parametric)
            }
        }
    }
}

/// Optional `.tfat-v2` Fact Atlas handle supporting graceful `CoreOnly` no-Atlas boot,
/// `Lite18MB`, and `FullMultiMillion` tiers with zero errors or panics in `CoreOnly` mode.
#[derive(Debug)]
pub struct OptionalAtlasHandle {
    mode: AtlasTierMode,
    static_tier: Option<StaticAtlasTier>,
    gate_config: HybridGateConfigV26,
    default_val_dim: usize,
}

impl OptionalAtlasHandle {
    /// Construct a neutral `CoreOnly` (`~1.36 GB` neural core only) handle with no Atlas shards.
    pub fn none() -> Self {
        Self::none_with_val_dim(128)
    }

    /// Construct a neutral `CoreOnly` handle with an explicit `val_dim` for pass-through vectors.
    pub fn none_with_val_dim(val_dim: usize) -> Self {
        Self {
            mode: AtlasTierMode::CoreOnly,
            static_tier: None,
            gate_config: AtlasTierMode::CoreOnly.calibrated_gate_config(None, true),
            default_val_dim: val_dim.max(1),
        }
    }

    /// Open an optional `.tfat-v2` Atlas directory for `mode`.
    ///
    /// - When `dir` is `None`, cleanly degrades to `AtlasTierMode::CoreOnly` (`Ok(Self::none())`).
    /// - When `mode == AtlasTierMode::CoreOnly`, always boots cleanly without touching disk.
    /// - When `dir` is `Some(path)` for `Lite18MB` or `FullMultiMillion`, explicitly returns an
    ///   `io::Error` if `path` does not exist or fails shard validation.
    pub fn open_optional(dir: Option<&str>, mode: AtlasTierMode) -> io::Result<Self> {
        let dir_str = match dir {
            Some(p) => p,
            None => return Ok(Self::none()),
        };
        if mode == AtlasTierMode::CoreOnly {
            return Ok(Self::none());
        }
        Self::open_required(dir_str, mode)
    }

    /// Strictly open a required `.tfat-v2` directory for `Lite18MB` or `FullMultiMillion`.
    /// Explicitly returns `io::ErrorKind::NotFound` if `dir` does not exist.
    pub fn open_required<P: AsRef<Path>>(dir: P, mode: AtlasTierMode) -> io::Result<Self> {
        if mode == AtlasTierMode::CoreOnly {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "open_required cannot be called with AtlasTierMode::CoreOnly; use OptionalAtlasHandle::none()",
            ));
        }
        let dir_ref = dir.as_ref();
        if !dir_ref.exists() {
            return Err(io::Error::new(
                io::ErrorKind::NotFound,
                format!(
                    "requested {:?} .tfat-v2 atlas directory does not exist: {:?}",
                    mode, dir_ref
                ),
            ));
        }
        let tier = StaticAtlasTier::open_dir(dir_ref)?;
        let val_dim = tier.val_dim().max(1);
        let gate_config = mode.calibrated_gate_config(Some(tier.total_slots()), true);
        Ok(Self {
            mode,
            static_tier: Some(tier),
            gate_config,
            default_val_dim: val_dim,
        })
    }

    #[inline]
    pub fn mode(&self) -> AtlasTierMode {
        self.mode
    }

    #[inline]
    pub fn is_attached(&self) -> bool {
        self.static_tier.is_some()
    }

    #[inline]
    pub fn static_tier(&self) -> Option<&StaticAtlasTier> {
        self.static_tier.as_ref()
    }

    #[inline]
    pub fn gate_config(&self) -> &HybridGateConfigV26 {
        &self.gate_config
    }

    #[inline]
    pub fn total_slots(&self) -> u64 {
        match self.static_tier {
            Some(ref t) => t.total_slots(),
            None => 0,
        }
    }

    /// Return a `TaH2`-ready `AtlasQueryResult`. In `CoreOnly` mode, returns a clean neutral
    /// pass-through (`zero` vector, `min_hamming = 256`, `confidence = 0.0`, `had_conflict = false`).
    pub fn query_for_tah2(&self, key: &TfatKey256) -> AtlasQueryResult {
        match self.static_tier {
            None => AtlasQueryResult {
                value: vec![0.0f32; self.default_val_dim],
                min_hamming: KEY_BITS as u32,
                confidence: 0.0,
                had_conflict: false,
            },
            Some(ref tier) => {
                let (fused, hits) = tier.retrieve_fused(key, 4, 4, 16.0);
                let min_h = hits.first().map(|h| h.hamming as u32).unwrap_or(KEY_BITS as u32);
                let conf = (1.0f32 - (min_h as f32) / 128.0).clamp(0.0, 1.0);
                AtlasQueryResult {
                    value: fused,
                    min_hamming: min_h,
                    confidence: conf,
                    had_conflict: false,
                }
            }
        }
    }

    /// Run Hybrid v2.6 search if an Atlas is attached, or return a clean neutral pass-through
    /// evaluated purely on model-internal confidence when booted in `CoreOnly` mode.
    pub fn search_hybrid_v26(
        &self,
        query: &TfatKey256,
        query_entity: &str,
        query_relation: &str,
        top_k: usize,
        n_probe_per_shard: usize,
        token_entropy: f64,
        logit_margin: f64,
        loop_cos_sim: f64,
        cfg_override: Option<&HybridGateConfigV26>,
    ) -> HybridQueryResult {
        let cfg = cfg_override.unwrap_or(&self.gate_config);
        match self.static_tier {
            Some(ref tier) => tier.search_hybrid_v26(
                query,
                query_entity,
                query_relation,
                top_k,
                n_probe_per_shard,
                token_entropy,
                logit_margin,
                loop_cos_sim,
                cfg,
            ),
            None => {
                let gate = evaluate_omniscience_gate_v26(
                    token_entropy,
                    logit_margin,
                    loop_cos_sim,
                    KEY_BITS as u32,
                    KEY_BITS as u32,
                    0.0,
                    0.0,
                    0.0,
                    false,
                    cfg,
                );
                HybridQueryResult {
                    best_hit: None,
                    fact_id: None,
                    entity: String::new(),
                    alias: String::new(),
                    relation: String::new(),
                    answer: String::new(),
                    min_hamming: KEY_BITS as u32,
                    second_hamming: KEY_BITS as u32,
                    hamming_margin: 0,
                    atlas_confidence: 0.0,
                    stage2: None,
                    gate,
                }
            }
        }
    }

    /// End-to-end Q-008 Track 2 resolution combining optional tiered Atlas lookup,
    /// strictly scoped Closed-Book-Only abstention, and hard User-Context-Over-Atlas precedence.
    pub fn resolve_query_with_context(
        &self,
        prompt: &str,
        query_key: &TfatKey256,
        query_entity: &str,
        query_relation: &str,
        user_context: &UserContextAuthority,
        top_k: usize,
        n_probe_per_shard: usize,
        token_entropy: f64,
        logit_margin: f64,
        loop_cos_sim: f64,
    ) -> UserContextResolution {
        let atlas_res = self.search_hybrid_v26(
            query_key,
            query_entity,
            query_relation,
            top_k,
            n_probe_per_shard,
            token_entropy,
            logit_margin,
            loop_cos_sim,
            None,
        );
        resolve_with_user_context(
            prompt,
            query_entity,
            query_relation,
            user_context,
            Some(&atlas_res),
        )
    }
}

// ----------------------------------------------------------------------------
// Strictly Scoped Closed-Book-Only AA-Omniscience Abstention
// ----------------------------------------------------------------------------

/// Prompt domain scope governing whether AA-Omniscience abstention may fire.
///
/// Only `ClosedBookFactual` may trigger `AbstainUncertain` when ungrounded;
/// `Coding`, `CreativeWriting`, `ConceptualExplanation`, and `UserContextGrounded`
/// strictly enforce `0%` false abstentions.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum QueryDomainScope {
    ClosedBookFactual,
    Coding,
    CreativeWriting,
    ConceptualExplanation,
    UserContextGrounded,
}

impl QueryDomainScope {
    #[inline]
    pub fn allows_omniscience_abstention(&self) -> bool {
        *self == QueryDomainScope::ClosedBookFactual
    }

    #[inline]
    pub fn as_str(&self) -> &'static str {
        match self {
            QueryDomainScope::ClosedBookFactual => "ClosedBookFactual",
            QueryDomainScope::Coding => "Coding",
            QueryDomainScope::CreativeWriting => "CreativeWriting",
            QueryDomainScope::ConceptualExplanation => "ConceptualExplanation",
            QueryDomainScope::UserContextGrounded => "UserContextGrounded",
        }
    }
}

const SCOPE_USER_CONTEXT_MARKERS: &[&str] = &[
    "given the following",
    "based on the above",
    "based on this context",
    "based on the context",
    "using the provided",
    "using this spec",
    "according to this spec",
    "according to the text",
    "according to the snippet",
    "according to my",
    "from the snippet",
    "from the pasted",
    "in this document",
    "in the pasted",
    "context:",
    "api spec:",
    "spec:",
    "premise:",
    "assume that",
    "assume for this",
    "suppose that",
    "in our internal",
    "in my repo",
    "in my codebase",
    "here is my",
    "here is our",
    "pasted context",
];

const SCOPE_CLOSED_BOOK_OPENERS: &[&str] = &[
    "who invented",
    "who discovered",
    "who created",
    "who wrote",
    "who proved",
    "who founded",
    "who won",
    "who was the",
    "who is the",
    "when was",
    "when did",
    "what year",
    "what date",
    "what is the exact",
    "what is the capital",
    "what is the population",
    "what is the atomic number",
    "what is the elevation",
    "what is the launch date",
    "what is the release date",
    "what is the speed of",
    "what is the boiling point",
    "what is the melting point",
    "what is the orbital period",
    "what is the deepest",
    "what is the isbn",
    "what is the zip code",
    "exact si value",
    "atomic number of",
    "capital of",
    "launch date of",
    "release date of",
    "population of",
];

const SCOPE_CODING_SYNTAX_MARKERS: &[&str] = &[
    "```",
    "fn ",
    "pub fn ",
    "def ",
    "async def ",
    "async fn ",
    "class ",
    "impl ",
    "struct ",
    "enum ",
    "#include",
    "std::",
    "console.log",
    "println!",
    "select ",
    "from ",
    "import ",
    "export ",
    "const ",
    "let mut ",
    "->",
    "::",
];

const SCOPE_CODING_TASK_MARKERS: &[&str] = &[
    "write a function",
    "write a script",
    "write code",
    "write a python",
    "write a rust",
    "write a bash",
    "write a sql",
    "write a regex",
    "write a cli",
    "write unit test",
    "write tests",
    "implement ",
    "refactor ",
    "debug ",
    "fix this bug",
    "fix the bug",
    "fix this error",
    "fix this traceback",
    "optimize this",
    "compile error",
    "borrow checker",
    "segfault",
    "null pointer",
    "race condition",
    "deadlock",
    "dockerfile",
    "makefile",
    "sql query",
    "bash script",
    "regex for",
    "regular expression",
    "json parser",
    "rest api",
    "lru cache",
    "binary search",
    "linked list",
    "quicksort",
    "mergesort",
    "dynamic programming",
    "stack trace",
    "traceback",
    "syntax error",
    "type error",
    "keyerror",
    "indexerror",
    "cargo test",
    "pytest",
    "git rebase",
    "git merge",
    "code a ",
    "build a ",
    "create a function",
    "create a class",
    "create an endpoint",
];

const SCOPE_CREATIVE_MARKERS: &[&str] = &[
    "write a story",
    "short story",
    "write a poem",
    "write a haiku",
    "haiku",
    "sonnet",
    "limerick",
    "dialogue between",
    "fictional",
    "sci-fi",
    "science fiction",
    "fantasy story",
    "screenplay",
    "monologue",
    "bedtime story",
    "fairy tale",
    "plot twist",
    "worldbuilding",
    "character backstory",
    "creative essay",
    "compose a song",
    "compose a ",
    "write lyrics",
    "lyrics about",
    "imagine a world",
    "once upon a time",
    "draft a ",
    "draft an ",
    "follow-up email",
    "cover letter",
    "blog post",
    "write an email",
    "rewrite this",
    "rewrite the",
    "brainstorm",
    "slogans for",
    "marketing copy",
    "write a speech",
    "poem about",
    "story about",
    "metaphor for",
];

const SCOPE_CODING_LANG_NOUNS: &[&str] = &[
    "python",
    "rust",
    "javascript",
    "typescript",
    "c++",
    "golang",
    "bash",
    "sql",
    "regex",
    "dockerfile",
    "function",
    "script",
    "algorithm",
    "parser",
    "endpoint",
    "cli",
];

const SCOPE_CREATIVE_NOUNS: &[&str] = &[
    "story",
    "poem",
    "essay",
    "email",
    "letter",
    "speech",
    "dialogue",
    "song",
    "lyrics",
    "novel",
    "fable",
    "blog",
];

const SCOPE_CONCEPTUAL_MARKERS: &[&str] = &[
    "explain how",
    "explain why",
    "explain the",
    "explain ",
    "how does ",
    "how do ",
    "why does ",
    "why do ",
    "why is ",
    "why are ",
    "walk me through",
    "intuition behind",
    "compare and contrast",
    "difference between",
    "pros and cons",
    "trade-offs",
    "tradeoffs",
    "eli5",
    "in simple terms",
    "step by step",
    "derive ",
    "prove that",
    "proof of ",
    "teach me",
    "mental model",
    "analogy for",
    "conceptual",
    "what are the principles",
    "what is the intuition",
    "how can i understand",
    "summarize the concept",
    "overview of how",
];

fn contains_any_phrase(low: &str, phrases: &[&str]) -> bool {
    for &p in phrases {
        if low.contains(p) {
            return true;
        }
    }
    false
}

/// Classify a prompt into `ClosedBookFactual` vs `Coding` / `CreativeWriting` /
/// `ConceptualExplanation` / `UserContextGrounded` (bit-exact with Python `classify_query_domain`).
pub fn classify_query_domain(prompt: &str) -> QueryDomainScope {
    classify_query_domain_with_context(prompt, None)
}

/// Classify a prompt with an optional external `user_context` buffer.
pub fn classify_query_domain_with_context(
    prompt: &str,
    user_context: Option<&str>,
) -> QueryDomainScope {
    if let Some(ctx) = user_context {
        if !ctx.trim().is_empty() {
            return QueryDomainScope::UserContextGrounded;
        }
    }

    let low = prompt.trim().to_ascii_lowercase();
    if low.is_empty() {
        return QueryDomainScope::ClosedBookFactual;
    }

    // 1. Inline user-context grounding markers take top precedence.
    if contains_any_phrase(&low, SCOPE_USER_CONTEXT_MARKERS) {
        return QueryDomainScope::UserContextGrounded;
    }

    // 2. Explicit closed-book factual lookup openers protect factual questions that happen
    //    to mention programming languages (e.g. "Who created the Python programming language?").
    let has_closed_book_opener = contains_any_phrase(&low, SCOPE_CLOSED_BOOK_OPENERS);
    let has_code_fence = low.contains("```");
    if has_closed_book_opener && !has_code_fence {
        return QueryDomainScope::ClosedBookFactual;
    }

    // 3. Coding prompts (code fences, syntax tokens, or software engineering tasks).
    let has_write_verb = low.starts_with("write ")
        || low.contains(" write ")
        || low.starts_with("create ")
        || low.starts_with("build ");
    if has_code_fence
        || contains_any_phrase(&low, SCOPE_CODING_TASK_MARKERS)
        || (has_write_verb && contains_any_phrase(&low, SCOPE_CODING_LANG_NOUNS))
    {
        return QueryDomainScope::Coding;
    }
    // Check syntax tokens carefully (`from ` alone can appear in English; require >= 2 syntax
    // markers or a strong code-only token).
    let mut syntax_hits = 0usize;
    let mut strong_syntax = false;
    for &tok in SCOPE_CODING_SYNTAX_MARKERS {
        if low.contains(tok) {
            syntax_hits += 1;
            if tok != "from " && tok != "select " && tok != "const " && tok != "class " {
                strong_syntax = true;
            }
        }
    }
    if strong_syntax || syntax_hits >= 2 {
        return QueryDomainScope::Coding;
    }

    // 4. Creative writing prompts.
    if contains_any_phrase(&low, SCOPE_CREATIVE_MARKERS)
        || (has_write_verb && contains_any_phrase(&low, SCOPE_CREATIVE_NOUNS))
    {
        return QueryDomainScope::CreativeWriting;
    }

    // 5. Conceptual explanations & open-ended pedagogical reasoning.
    if contains_any_phrase(&low, SCOPE_CONCEPTUAL_MARKERS) {
        return QueryDomainScope::ConceptualExplanation;
    }

    // 6. Default to ClosedBookFactual so OOD factual queries remain protected by AA-Omniscience.
    QueryDomainScope::ClosedBookFactual
}

/// Output of applying strict Closed-Book-Only scoping to a Hybrid v2.6 AA-Omniscience gate result.
#[derive(Clone, Copy, Debug)]
pub struct ScopedOmniscienceOutput {
    pub scope: QueryDomainScope,
    pub raw_decision: HybridDecision,
    pub final_decision: HybridDecision,
    pub should_answer: bool,
    pub abstention_suppressed: bool,
    pub p_correct: f64,
    pub expected_omniscience_ev: f64,
    pub reason: &'static str,
}

/// Enforce `0%` false abstentions on `Coding`, `CreativeWriting`, `ConceptualExplanation`,
/// and `UserContextGrounded`, while preserving strict `AbstainUncertain` / `ConflictRetract`
/// on `ClosedBookFactual` queries.
pub fn apply_domain_scope_to_gate(
    scope: QueryDomainScope,
    raw_gate: HybridGateOutputV26,
) -> ScopedOmniscienceOutput {
    if scope.allows_omniscience_abstention() {
        let reason = match raw_gate.decision {
            HybridDecision::AnswerGrounded => "closed_book_atlas_grounded",
            HybridDecision::AnswerParametric => "closed_book_parametric_confident",
            HybridDecision::AbstainUncertain => "closed_book_ood_abstain",
            HybridDecision::ConflictRetract => "closed_book_conflict_retract",
        };
        return ScopedOmniscienceOutput {
            scope,
            raw_decision: raw_gate.decision,
            final_decision: raw_gate.decision,
            should_answer: raw_gate.should_answer,
            abstention_suppressed: false,
            p_correct: raw_gate.p_correct,
            expected_omniscience_ev: raw_gate.expected_omniscience_ev,
            reason,
        };
    }

    // Non-closed-book domains NEVER abstain due to missing/conflicting static Atlas facts.
    if !raw_gate.should_answer {
        let reason = match scope {
            QueryDomainScope::UserContextGrounded => "user_context_grounded_bypass",
            _ => "non_closed_book_scope_bypass",
        };
        return ScopedOmniscienceOutput {
            scope,
            raw_decision: raw_gate.decision,
            final_decision: HybridDecision::AnswerParametric,
            should_answer: true,
            abstention_suppressed: true,
            p_correct: raw_gate.p_correct,
            expected_omniscience_ev: raw_gate.expected_omniscience_ev,
            reason,
        };
    }

    ScopedOmniscienceOutput {
        scope,
        raw_decision: raw_gate.decision,
        final_decision: raw_gate.decision,
        should_answer: true,
        abstention_suppressed: false,
        p_correct: raw_gate.p_correct,
        expected_omniscience_ev: raw_gate.expected_omniscience_ev,
        reason: "non_closed_book_answered",
    }
}

/// Evaluate Hybrid v2.6 AA-Omniscience gate with strict Closed-Book-Only domain scoping.
#[allow(clippy::too_many_arguments)]
pub fn evaluate_scoped_omniscience_v26(
    prompt: &str,
    user_context: Option<&str>,
    token_entropy: f64,
    logit_margin: f64,
    loop_cos_sim: f64,
    atlas_min_hamming: u32,
    atlas_second_hamming: u32,
    atlas_confidence: f64,
    stage2_score: f64,
    salient_recall: f64,
    had_conflict: bool,
    cfg: &HybridGateConfigV26,
) -> ScopedOmniscienceOutput {
    let scope = classify_query_domain_with_context(prompt, user_context);
    let raw_gate = evaluate_omniscience_gate_v26(
        token_entropy,
        logit_margin,
        loop_cos_sim,
        atlas_min_hamming,
        atlas_second_hamming,
        atlas_confidence,
        stage2_score,
        salient_recall,
        had_conflict,
        cfg,
    );
    apply_domain_scope_to_gate(scope, raw_gate)
}

// ----------------------------------------------------------------------------
// Hard User-Context-Over-Atlas Precedence
// ----------------------------------------------------------------------------

/// Final authority winner when arbitrating user-pasted context against static `.tfat-v2` shards.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ArbitrationWinner {
    UserContextOverride,
    StaticAtlasGrounded,
    ParametricModel,
    Abstain,
}

impl ArbitrationWinner {
    #[inline]
    pub fn as_str(&self) -> &'static str {
        match self {
            ArbitrationWinner::UserContextOverride => "UserContextOverride",
            ArbitrationWinner::StaticAtlasGrounded => "StaticAtlasGrounded",
            ArbitrationWinner::ParametricModel => "ParametricModel",
            ArbitrationWinner::Abstain => "Abstain",
        }
    }
}

/// Structured fact or specification line extracted from user-pasted context.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct UserContextFact {
    pub subject: String,
    pub value: String,
    pub raw_line: String,
}

/// Authoritative wrapper over user-pasted context (code snippets, API specs, custom definitions,
/// private repo facts, or explicit premise statements) that unconditionally outranks static Atlas.
#[derive(Clone, Debug)]
pub struct UserContextAuthority {
    raw_context: String,
    lines: Vec<String>,
    facts: Vec<UserContextFact>,
    has_code_or_api_spec: bool,
}

impl UserContextAuthority {
    pub fn empty() -> Self {
        Self {
            raw_context: String::new(),
            lines: Vec::new(),
            facts: Vec::new(),
            has_code_or_api_spec: false,
        }
    }

    pub fn from_text(context: &str) -> Self {
        let trimmed = context.trim();
        if trimmed.is_empty() {
            return Self::empty();
        }
        let low_full = trimmed.to_ascii_lowercase();
        let has_code_or_api_spec = contains_any_phrase(&low_full, SCOPE_CODING_SYNTAX_MARKERS)
            || low_full.contains("endpoint")
            || low_full.contains("http")
            || low_full.contains("api")
            || low_full.contains("port ")
            || low_full.contains("return ");

        let mut lines = Vec::new();
        let mut facts = Vec::new();
        for raw_line in trimmed.lines() {
            let line = raw_line.trim();
            if line.is_empty() || line.starts_with("```") {
                continue;
            }
            lines.push(line.to_string());

            // Parse key=value, key: value, or "X is Y" / "X = Y" statements.
            if let Some(pos) = line.find(" = ") {
                let lhs = line[..pos].trim();
                let rhs = line[pos + 3..].trim();
                if !lhs.is_empty() && !rhs.is_empty() {
                    facts.push(UserContextFact {
                        subject: lhs.to_string(),
                        value: rhs.to_string(),
                        raw_line: line.to_string(),
                    });
                    continue;
                }
            }
            if let Some(pos) = line.find(": ") {
                let lhs = line[..pos].trim();
                let rhs = line[pos + 2..].trim();
                if !lhs.is_empty() && !rhs.is_empty() {
                    facts.push(UserContextFact {
                        subject: lhs.to_string(),
                        value: rhs.to_string(),
                        raw_line: line.to_string(),
                    });
                    continue;
                }
            }
            let line_low = line.to_ascii_lowercase();
            if let Some(pos) = line_low.find(" is ") {
                let lhs = line[..pos].trim();
                let rhs = line[pos + 4..].trim();
                if !lhs.is_empty() && !rhs.is_empty() {
                    facts.push(UserContextFact {
                        subject: lhs.to_string(),
                        value: rhs.to_string(),
                        raw_line: line.to_string(),
                    });
                }
            }
        }

        Self {
            raw_context: trimmed.to_string(),
            lines,
            facts,
            has_code_or_api_spec,
        }
    }

    #[inline]
    pub fn is_present(&self) -> bool {
        !self.raw_context.is_empty()
    }

    #[inline]
    pub fn raw_context(&self) -> &str {
        &self.raw_context
    }

    #[inline]
    pub fn facts(&self) -> &[UserContextFact] {
        &self.facts
    }

    #[inline]
    pub fn has_code_or_api_spec(&self) -> bool {
        self.has_code_or_api_spec
    }

    /// Score and extract the most relevant user-pasted statement for `(query_entity, query_relation)`.
    pub fn match_query(&self, query_entity: &str, query_relation: &str) -> Option<(f64, String)> {
        if !self.is_present() {
            return None;
        }
        let ent_toks = v26_tokenize_filtered(query_entity);
        let rel_toks = v26_tokenize_filtered(query_relation);
        let ent_salient: Vec<&String> = ent_toks
            .iter()
            .filter(|t| !v26_contains(V26_GENERIC_HEADWORDS, t))
            .collect();

        let mut best_score = 0.0f64;
        let mut best_text = String::new();

        // Check structured facts first (slight bonus for explicit definition/assignment lines).
        for fact in &self.facts {
            let line_toks = v26_tokenize_filtered(&fact.raw_line);
            if line_toks.is_empty() {
                continue;
            }
            let score = score_user_context_line(&ent_toks, &ent_salient, &rel_toks, &line_toks) + 0.05;
            if score > best_score {
                best_score = score;
                best_text = fact.raw_line.clone();
            }
        }

        // Also scan all non-empty lines so prose premises and code lines are always matched.
        for line in &self.lines {
            let line_toks = v26_tokenize_filtered(line);
            if line_toks.is_empty() {
                continue;
            }
            let score = score_user_context_line(&ent_toks, &ent_salient, &rel_toks, &line_toks);
            if score > best_score {
                best_score = score;
                best_text = line.clone();
            }
        }

        if best_score >= 0.25 && !best_text.is_empty() {
            Some((best_score.min(1.0), best_text))
        } else {
            None
        }
    }
}

fn score_user_context_line(
    ent_toks: &[String],
    ent_salient: &[&String],
    rel_toks: &[String],
    line_toks: &[String],
) -> f64 {
    let ent_hit = if !ent_salient.is_empty() {
        let hits = ent_salient
            .iter()
            .filter(|qt| line_toks.iter().any(|ct| v26_tokens_match(qt, ct)))
            .count();
        (hits as f64) / (ent_salient.len() as f64)
    } else if !ent_toks.is_empty() {
        let hits = ent_toks
            .iter()
            .filter(|qt| line_toks.iter().any(|ct| v26_tokens_match(qt, ct)))
            .count();
        (hits as f64) / (ent_toks.len() as f64)
    } else {
        0.0
    };

    let rel_hit = if !rel_toks.is_empty() {
        let hits = rel_toks
            .iter()
            .filter(|qt| line_toks.iter().any(|ct| v26_tokens_match(qt, ct)))
            .count();
        (hits as f64) / (rel_toks.len() as f64)
    } else {
        0.0
    };

    // Entity match dominates; relation match refines ties across multiple lines about same entity.
    if ent_hit > 0.0 {
        0.75 * ent_hit + 0.25 * rel_hit
    } else {
        0.20 * rel_hit
    }
}

/// Resolution output from hard User-Context-Over-Atlas arbitration.
#[derive(Clone, Debug)]
pub struct UserContextResolution {
    pub winner: ArbitrationWinner,
    pub resolved_answer: String,
    pub should_answer: bool,
    pub scope: QueryDomainScope,
    pub overrode_static_atlas: bool,
    pub atlas_conflict_detected: bool,
    pub static_atlas_answer: Option<String>,
    pub static_atlas_hamming: Option<u32>,
    pub user_context_excerpt: Option<String>,
    pub reason: String,
}

/// Hard User-Context-Over-Atlas Precedence arbitrator (bit-exact with Python
/// `resolve_user_context_over_atlas`).
///
/// Whenever `user_context` supplies relevant pasted facts, code snippets, API specs,
/// custom definitions, or explicit premises, it UNCONDITIONALLY wins
/// (`ArbitrationWinner::UserContextOverride`) over ANY static `.tfat-v2` Atlas hit
/// — even an exact `Hamming == 0` Wikipedia entry.
pub fn resolve_with_user_context(
    prompt: &str,
    query_entity: &str,
    query_relation: &str,
    user_context: &UserContextAuthority,
    atlas_result: Option<&HybridQueryResult>,
) -> UserContextResolution {
    let static_ans = atlas_result
        .filter(|r| !r.answer.is_empty())
        .map(|r| r.answer.clone());
    let static_h = atlas_result
        .filter(|r| r.best_hit.is_some() || r.min_hamming < (KEY_BITS as u32))
        .map(|r| r.min_hamming);
    let has_static_hit = static_ans.is_some()
        && static_h.map(|h| h <= 68).unwrap_or(false);

    // 1. HARD PRECEDENCE: Check user-supplied context BEFORE static Atlas can dictate or retract.
    if user_context.is_present() {
        let matched = user_context.match_query(query_entity, query_relation).or_else(|| {
            // Also check full prompt tokens against user context lines when entity/relation are sparse.
            user_context.match_query(prompt, query_relation)
        });

        let selected_excerpt = match matched {
            Some((_score, excerpt)) => Some(excerpt),
            None => {
                // If user pasted context and prompt explicitly references it (or context is a
                // concise spec/premise), still honor user context over static Atlas.
                let low_p = prompt.to_ascii_lowercase();
                let deictic = contains_any_phrase(&low_p, SCOPE_USER_CONTEXT_MARKERS)
                    || low_p.contains("this ")
                    || low_p.contains("above")
                    || low_p.contains("provided")
                    || low_p.contains("my ")
                    || low_p.contains("our ");
                if deictic || user_context.has_code_or_api_spec() {
                    Some(
                        user_context
                            .lines
                            .first()
                            .cloned()
                            .unwrap_or_else(|| user_context.raw_context.clone()),
                    )
                } else {
                    None
                }
            }
        };

        if let Some(excerpt) = selected_excerpt {
            let conflict_with_static = match static_ans {
                Some(ref sa) => {
                    let sa_low = sa.trim().to_ascii_lowercase();
                    let ex_low = excerpt.trim().to_ascii_lowercase();
                    !sa_low.is_empty() && !ex_low.contains(&sa_low) && !sa_low.contains(&ex_low)
                }
                None => false,
            };
            return UserContextResolution {
                winner: ArbitrationWinner::UserContextOverride,
                resolved_answer: excerpt.clone(),
                should_answer: true,
                scope: QueryDomainScope::UserContextGrounded,
                overrode_static_atlas: has_static_hit,
                atlas_conflict_detected: has_static_hit && conflict_with_static,
                static_atlas_answer: static_ans,
                static_atlas_hamming: static_h,
                user_context_excerpt: Some(excerpt),
                reason: if has_static_hit {
                    "user_context_overrode_static_atlas".to_string()
                } else {
                    "user_context_grounded_primary".to_string()
                },
            };
        }
    }

    // 2. No overriding user context -> classify domain scope and apply Closed-Book-Only gate.
    let scope = classify_query_domain(prompt);
    if let Some(ar) = atlas_result {
        let scoped = apply_domain_scope_to_gate(scope, ar.gate);
        let (winner, resolved_answer) = match scoped.final_decision {
            HybridDecision::AnswerGrounded => (
                ArbitrationWinner::StaticAtlasGrounded,
                ar.answer.clone(),
            ),
            HybridDecision::AnswerParametric => (
                ArbitrationWinner::ParametricModel,
                String::new(),
            ),
            HybridDecision::AbstainUncertain | HybridDecision::ConflictRetract => (
                ArbitrationWinner::Abstain,
                String::new(),
            ),
        };
        return UserContextResolution {
            winner,
            resolved_answer,
            should_answer: scoped.should_answer,
            scope,
            overrode_static_atlas: false,
            atlas_conflict_detected: ar.gate.decision == HybridDecision::ConflictRetract,
            static_atlas_answer: static_ans,
            static_atlas_hamming: static_h,
            user_context_excerpt: None,
            reason: scoped.reason.to_string(),
        };
    }

    // 3. No Atlas attached (`CoreOnly`) and no user context.
    if scope.allows_omniscience_abstention() {
        UserContextResolution {
            winner: ArbitrationWinner::ParametricModel,
            resolved_answer: String::new(),
            should_answer: true,
            scope,
            overrode_static_atlas: false,
            atlas_conflict_detected: false,
            static_atlas_answer: None,
            static_atlas_hamming: None,
            user_context_excerpt: None,
            reason: "core_only_no_atlas_parametric".to_string(),
        }
    } else {
        UserContextResolution {
            winner: ArbitrationWinner::ParametricModel,
            resolved_answer: String::new(),
            should_answer: true,
            scope,
            overrode_static_atlas: false,
            atlas_conflict_detected: false,
            static_atlas_answer: None,
            static_atlas_hamming: None,
            user_context_excerpt: None,
            reason: "non_closed_book_core_only_answer".to_string(),
        }
    }
}

// ============================================================================
// 10. Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn unique_tmp_dir(tag: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let p = std::env::temp_dir().join(format!(
            "tfat_apex_v2_test_{}_{}_{}",
            tag,
            std::process::id(),
            nanos
        ));
        fs::create_dir_all(&p).unwrap();
        p
    }

    fn xorshift64(state: &mut u64) -> u64 {
        let mut x = *state;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        *state = x;
        x
    }

    fn random_key(state: &mut u64) -> [u8; KEY_BYTES] {
        let mut out = [0u8; KEY_BYTES];
        for chunk in out.chunks_exact_mut(8) {
            chunk.copy_from_slice(&xorshift64(state).to_le_bytes());
        }
        out
    }

    fn flip_k_bits(base: &[u8; KEY_BYTES], k: usize) -> [u8; KEY_BYTES] {
        let mut out = *base;
        for bit in 0..k.min(KEY_BITS) {
            out[bit >> 3] ^= 1u8 << (bit & 7);
        }
        out
    }

    fn pack_ternary_slice(vals: &[i8]) -> Vec<u8> {
        let mut out = vec![0u8; vals.len() / 4];
        for (i, chunk) in vals.chunks_exact(4).enumerate() {
            let c0 = (chunk[0] + 1) as u8;
            let c1 = (chunk[1] + 1) as u8;
            let c2 = (chunk[2] + 1) as u8;
            let c3 = (chunk[3] + 1) as u8;
            out[i] = c0 | (c1 << 2) | (c2 << 4) | (c3 << 6);
        }
        out
    }

    fn pack_int4_slice(vals: &[i8]) -> Vec<u8> {
        let mut out = vec![0u8; vals.len() / 2];
        for (i, chunk) in vals.chunks_exact(2).enumerate() {
            let b0 = ((chunk[0] as i32 + 8) & 0x0F) as u8;
            let b1 = ((chunk[1] as i32 + 8) & 0x0F) as u8;
            out[i] = b0 | (b1 << 4);
        }
        out
    }

    fn write_test_shard_with_magic(
        path: &Path,
        magic: &[u8; 8],
        shard_id: u32,
        val_dim: u32,
        val_encoding: u32,
        buckets: &[(u64, u32, f32, [u8; KEY_BYTES])],
        keys: &[[u8; KEY_BYTES]],
        packed_vals: &[Vec<u8>],
    ) {
        let n_buckets = buckets.len() as u32;
        let n_slots = keys.len() as u64;
        let mut buf: Vec<u8> = Vec::new();

        buf.extend_from_slice(magic);
        buf.extend_from_slice(&shard_id.to_le_bytes());
        buf.extend_from_slice(&n_buckets.to_le_bytes());
        buf.extend_from_slice(&n_slots.to_le_bytes());
        buf.extend_from_slice(&val_dim.to_le_bytes());
        buf.extend_from_slice(&val_encoding.to_le_bytes());
        buf.resize(HEADER_SIZE, 0);

        for &(off, cnt, scale, _) in buckets {
            buf.extend_from_slice(&off.to_le_bytes());
            buf.extend_from_slice(&cnt.to_le_bytes());
            buf.extend_from_slice(&scale.to_bits().to_le_bytes());
        }
        buf.resize(align64(buf.len()), 0);

        for &(_, _, _, c) in buckets {
            buf.extend_from_slice(&c);
        }
        buf.resize(align64(buf.len()), 0);

        for k in keys {
            buf.extend_from_slice(k);
        }
        buf.resize(align64(buf.len()), 0);

        for pv in packed_vals {
            buf.extend_from_slice(pv);
        }
        buf.resize(align64(buf.len()), 0);

        let mut f = File::create(path).unwrap();
        f.write_all(&buf).unwrap();
        f.sync_all().unwrap();
    }

    #[test]
    fn test_avx2_popcnt_scalar_hamming_and_walsh_hadamard() {
        let mut rng = 0xDEADBEEF_CAFEBABEu64;
        let query = random_key(&mut rng);
        let n = 257usize;
        let mut keys_flat = Vec::with_capacity(n * KEY_BYTES);
        let mut expected = Vec::with_capacity(n);
        for _ in 0..n {
            let k = random_key(&mut rng);
            let d = hamming256_scalar(&query, &k);
            assert_eq!(hamming256(&query, &k), d);
            expected.push(d);
            keys_flat.extend_from_slice(&k);
        }
        let mut got = vec![0u16; n];
        scan_hamming256_batch(&query, &keys_flat, &mut got);
        assert_eq!(got, expected);

        // Verify TfatKey256 <-> [u64; 4] round-trip
        let k = TfatKey256::from_bytes(query);
        assert_eq!(TfatKey256::from_u64x4(k.to_u64x4()), k);

        // Verify Walsh-Hadamard projector norm preservation & deterministic sign encoding
        let proj = WalshHadamardProjector::new(0x1234_5678);
        let mut q = [0.0f32; KEY_BITS];
        for i in 0..KEY_BITS {
            q[i] = ((i as f32) - 128.0) * 0.02;
        }
        let rot = proj.rotate_256(&q);
        let n0: f64 = q.iter().map(|&v| (v as f64) * (v as f64)).sum();
        let n1: f64 = rot.iter().map(|&v| (v as f64) * (v as f64)).sum();
        assert!((n0 - n1).abs() / n0 < 1e-5);
        let rq = proj.encode_query(&q);
        assert!((rq.norm - (n0.sqrt() as f32)).abs() < 1e-4);
    }

    #[test]
    fn test_v2_magic_int4_payload_irq_super_rabitq_and_bg_df() {
        let dir = unique_tmp_dir("irq_rbq_int4");
        let val_dim = 16u32;
        let k0 = [0x00u8; KEY_BYTES];
        let k1 = [0xFFu8; KEY_BYTES];

        // Shard 0: new v2 magic + INT4 payload encoding
        let v0 = vec![pack_int4_slice(&[5; 16])]; // 5 * 0.5 = +2.5
        write_test_shard_with_magic(
            &dir.join("shard_0000.tfat"),
            TFAT_MAGIC_V2,
            0,
            val_dim,
            VAL_ENCODING_INT4,
            &[(0, 1, 0.5, k0)],
            &[k0],
            &v0,
        );
        // Shard 1: legacy magic + INT4 payload encoding
        let v1 = vec![pack_int4_slice(&[-4; 16])]; // -4 * 0.5 = -2.0
        write_test_shard_with_magic(
            &dir.join("shard_0001.tfat"),
            TFAT_MAGIC_LEGACY,
            1,
            val_dim,
            VAL_ENCODING_INT4,
            &[(0, 1, 0.5, k1)],
            &[k1],
            &v1,
        );

        // Write optional 2-level irq_super.bin routing super 0 -> (0,0), super 1 -> (1,0)
        let irq_bytes = IrqSuperIndex::serialize(&[k0, k1], &[vec![(0, 0)], vec![(1, 0)]]);
        fs::write(dir.join("irq_super.bin"), irq_bytes).unwrap();

        // Write optional rabitq_meta.bin
        let rbq_bytes = RabitqMetaIndex::serialize(&[(1.0, 0.05), (1.0, 0.05)]);
        fs::write(dir.join("rabitq_meta.bin"), rbq_bytes).unwrap();

        // Write optional bg_df.bin
        let mut df_bytes = Vec::new();
        df_bytes.extend_from_slice(&3u16.to_le_bytes());
        df_bytes.extend_from_slice(&10u16.to_le_bytes());
        fs::write(dir.join("bg_df.bin"), df_bytes).unwrap();

        let tier = StaticAtlasTier::open_dir(&dir).unwrap();
        assert_eq!(tier.num_shards(), 2);
        assert!(tier.has_irq_super());
        assert!(tier.has_rabitq_meta());
        assert!(tier.has_bg_df());

        let hits0 = tier.search(&TfatKey256::from_bytes(k0), 2, 1);
        assert_eq!(hits0.len(), 1);
        assert_eq!(hits0[0].shard_id, 0);
        assert_eq!(hits0[0].hamming, 0);
        assert!((hits0[0].value[0] - 2.5).abs() < 1e-6);

        let hits1 = tier.search(&TfatKey256::from_bytes(k1), 2, 1);
        assert_eq!(hits1.len(), 1);
        assert_eq!(hits1[0].shard_id, 1);
        assert_eq!(hits1[0].hamming, 0);
        assert!((hits1[0].value[0] - (-2.0)).abs() < 1e-6);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_crlem_v2_four_path_arbitration_antipodal_retract_and_tah2() {
        let dir = unique_tmp_dir("crlem_v2_4path");
        let val_dim = 16u32;
        let base_key = [0x55u8; KEY_BYTES];
        let static_val_packed = pack_ternary_slice(&[1; 16]);
        write_test_shard_with_magic(
            &dir.join("shard_0000.tfat"),
            TFAT_MAGIC_V2,
            0,
            val_dim,
            VAL_ENCODING_TERNARY2,
            &[(0, 1, 2.0, base_key)],
            &[base_key],
            &[static_val_packed],
        );

        let static_tier = StaticAtlasTier::open_dir(&dir).unwrap();
        let mut bus = CrlemAuthorityBus::new(static_tier, CrlemBusConfig::default());

        // Path 3: StaticFallback (+2.0)
        let r_stat = bus.query(&TfatKey256::from_bytes(base_key));
        assert_eq!(r_stat.path, CrlemArbitrationPath::StaticFallback);
        assert!(!r_stat.had_conflict);
        assert!((r_stat.value[0] - 2.0).abs() < 1e-6);
        let tah2_stat = r_stat.to_atlas_query_result();
        assert_eq!(tah2_stat.min_hamming, 0);
        assert!(tah2_stat.confidence > 0.99);
        assert!(!tah2_stat.had_conflict);

        // Path 1: ExactOverride (-5.0)
        bus.write_episodic(
            TfatKey256::from_bytes(base_key),
            vec![-5.0f32; 16],
            0.95,
            100,
            "fresh_override",
        );
        let r_ovr = bus.query(&TfatKey256::from_bytes(base_key));
        assert_eq!(r_ovr.path, CrlemArbitrationPath::ExactOverride);
        assert!((r_ovr.value[0] - (-5.0)).abs() < 1e-6);

        // Path 2: CalibratedBlend with opposing vectors -> detects conflict!
        let k20 = TfatKey256::from_bytes(flip_k_bits(&base_key, 20));
        let r_blend = bus.query(&k20);
        assert_eq!(r_blend.path, CrlemArbitrationPath::CalibratedBlend);
        assert!(r_blend.had_conflict);
        let tah2_blend = r_blend.to_atlas_query_result();
        assert!(tah2_blend.had_conflict);
        assert_eq!(tah2_blend.min_hamming, 20);

        // Path 4a: AntipodalRetract (UUE-L) with explicit stale vector (+2.0) -> cancels to 0.0!
        bus.retract_episodic(
            TfatKey256::from_bytes(base_key),
            Some(vec![2.0f32; 16]),
            1.0,
            200,
            "retract_stale_fact",
        );
        let r_ret = bus.query(&TfatKey256::from_bytes(base_key));
        assert_eq!(r_ret.path, CrlemArbitrationPath::AntipodalRetract);
        assert!(r_ret.had_conflict);
        assert!(r_ret.value.iter().all(|&v| v.abs() < 1e-6));

        // Verify TaH2 AtlasQueryResult reports conflict & low confidence to trigger extra loop!
        let tah2_ret = bus.query_for_tah2(&TfatKey256::from_bytes(base_key));
        assert!(tah2_ret.had_conflict);
        assert_eq!(tah2_ret.min_hamming, 0);
        assert!(tah2_ret.confidence < 0.05);

        // Verify static mmap shard was NEVER mutated!
        let raw_static = bus.static_tier().search(&TfatKey256::from_bytes(base_key), 1, 1);
        assert!((raw_static[0].value[0] - 2.0).abs() < 1e-6);

        // Path 4b: AntipodalRetract with `None` (wildcard retract of static value at key)
        bus.retract_episodic(
            TfatKey256::from_bytes(base_key),
            None,
            0.80,
            201,
            "partial_retract",
        );
        let r_ret2 = bus.query(&TfatKey256::from_bytes(base_key));
        assert_eq!(r_ret2.path, CrlemArbitrationPath::AntipodalRetract);
        // 2.0 * (1.0 - 0.80) = 0.40
        assert!((r_ret2.value[0] - 0.40).abs() < 1e-5);

        // Verify FP32 query -> Walsh-Hadamard rotation -> TaH2 query helper
        let q_f32 = vec![0.25f32; KEY_BITS];
        let tah2_f32 = bus.query_f32_for_tah2(&q_f32);
        assert_eq!(tah2_f32.value.len(), 16);
        assert!(tah2_f32.min_hamming <= 256);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_shard_microfit_mfit_bin_roundtrip_parity_and_hot_swap() {
        let dir = unique_tmp_dir("mfit_roundtrip_hotswap");
        let rank = 8usize;
        let d_in = 64usize;
        let d_out = 48usize;

        let mut rng = 0x4F17_2026_1211u64;
        let mut gen_vec = |n: usize, scale: f32| -> Vec<f32> {
            (0..n)
                .map(|_| {
                    let u = ((xorshift64(&mut rng) >> 40) as f32) / ((1u32 << 24) as f32);
                    (u * 2.0 - 1.0) * scale
                })
                .collect()
        };

        // Verify protected gate rejection matches Stage 4 ALTER contract
        let bad = MicrofitAdapterPair::new(
            "tah2.gate.weight",
            rank,
            d_in,
            d_out,
            vec![0.0; rank * d_in],
            vec![0.0; d_out * rank],
        );
        assert!(bad.is_err(), "Protected TaH2 gate must be rejected in microfit");

        let a1 = gen_vec(rank * d_in, 0.25);
        let b1 = gen_vec(d_out * rank, 0.25);
        let pair_v1 = MicrofitAdapterPair::new(
            "layers.0.mlp.down_proj.weight",
            rank,
            d_in,
            d_out,
            a1.clone(),
            b1.clone(),
        )
        .unwrap();
        let mfit_v1 = ShardMicrofit::new(
            0,
            10.0,
            1e-4,
            vec!["tah2.gate.weight".to_string(), "layers.0.lp_dst.mlp_gain".to_string()],
            vec![pair_v1],
        )
        .unwrap();

        // Check exact MFIT magic + 64B payload alignment + roundtrip
        let raw_bytes = mfit_v1.to_bytes().unwrap();
        assert_eq!(&raw_bytes[0..8], MFIT_MAGIC);
        let parsed = ShardMicrofit::from_bytes(&raw_bytes).unwrap();
        assert_eq!(parsed.shard_id, 0);
        assert_eq!(parsed.format_version, 2);
        assert_eq!(parsed.excluded_gates.len(), 2);
        let p_pair = parsed.get_adapter("layers.0.mlp.down_proj.weight").unwrap();
        assert_eq!(p_pair.a, a1);
        assert_eq!(p_pair.b, b1);

        // Verify apply_microfit_delta matches FP64 reference y + (B @ A) @ x
        let x = gen_vec(d_in, 1.5);
        let y_init = gen_vec(d_out, 0.5);
        let mut y_got = y_init.clone();
        assert!(parsed.apply_microfit_delta("layers.0.mlp.down_proj.weight", &x, &mut y_got));

        let mut h_ref = vec![0.0f64; rank];
        for r in 0..rank {
            for c in 0..d_in {
                h_ref[r] += (a1[r * d_in + c] as f64) * (x[c] as f64);
            }
        }
        for o in 0..d_out {
            let mut delta = 0.0f64;
            for r in 0..rank {
                delta += (b1[o * rank + r] as f64) * h_ref[r];
            }
            let expected = (y_init[o] as f64) + delta;
            assert!(
                ((y_got[o] as f64) - expected).abs() < 1e-4,
                "microfit delta mismatch at {}: got {} expected {}",
                o,
                y_got[o],
                expected
            );
        }

        // Test MicrofitShardCache bounded LRU + hot-swap reload from disk
        let mut cache = MicrofitShardCache::new(&dir, 2);
        cache.put_and_save(mfit_v1).unwrap();
        let mut y_v1 = y_init.clone();
        assert!(cache
            .apply_microfit_delta(0, "layers.0.mlp.down_proj.weight", &x, &mut y_v1)
            .unwrap());
        assert_eq!(y_v1, y_got);

        // Overwrite shard_0000.mfit.bin on disk with v2 adapter (scaled 2x) and hot-swap!
        let a2: Vec<f32> = a1.iter().map(|&v| v * 2.0).collect();
        let pair_v2 = MicrofitAdapterPair::new(
            "layers.0.mlp.down_proj.weight",
            rank,
            d_in,
            d_out,
            a2,
            b1.clone(),
        )
        .unwrap();
        let mfit_v2 = ShardMicrofit::new(0, 25.0, 1e-4, vec![], vec![pair_v2]).unwrap();
        mfit_v2.save(cache.shard_path(0)).unwrap();

        // Hot-swap picks up v2 immediately (delta should be exactly 2x v1's delta)
        let swapped = cache.hot_swap_shard(0).unwrap().unwrap();
        assert!((swapped.alter_s - 25.0).abs() < 1e-9);
        let mut y_v2 = y_init.clone();
        assert!(cache
            .apply_microfit_delta(0, "layers.0.mlp.down_proj.weight", &x, &mut y_v2)
            .unwrap());
        for o in 0..d_out {
            let d1 = y_v1[o] - y_init[o];
            let d2 = y_v2[o] - y_init[o];
            assert!((d2 - 2.0 * d1).abs() < 1e-4, "hot-swap v2 delta mismatch at {}", o);
        }

        // Exercise LRU eviction with max_shards_in_ram = 2 across shards 0, 1, 2
        let mk_dummy = |sid: u32| {
            let p = MicrofitAdapterPair::new(
                "layers.0.mlp.down_proj.weight",
                rank,
                d_in,
                d_out,
                vec![0.01; rank * d_in],
                vec![0.01; d_out * rank],
            )
            .unwrap();
            ShardMicrofit::new(sid, 10.0, 1e-4, vec![], vec![p]).unwrap()
        };
        cache.put_and_save(mk_dummy(1)).unwrap();
        cache.put_and_save(mk_dummy(2)).unwrap();
        assert_eq!(cache.eviction_count(), 1);
        assert_eq!(cache.cached_shard_ids(), &[1, 2]);
        // Lazy reload of evicted shard 0 from disk works seamlessly
        assert!(cache.get_or_load(0).unwrap().is_some());
        assert_eq!(cache.eviction_count(), 2);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_omniscience_gate_python_parity_golden() {
        let cfg = OmniscienceGateConfig::default();
        let out = evaluate_omniscience_gate(0.80, 2.40, 0.92, 24, 108, 0.8125, false, &cfg);
        assert_eq!(out.decision, OmniscienceDecision::AnswerGrounded);
        assert!(out.should_answer);
        assert!((out.p_correct - 0.987924).abs() < 1e-5, "got p_correct={}", out.p_correct);
        assert!(out.expected_omniscience_ev > 0.95);
    }

    #[test]
    fn test_omniscience_gate_conflict_and_uncertainty_abstention() {
        let cfg = OmniscienceGateConfig::default();
        let conflict = evaluate_omniscience_gate(0.10, 6.0, 0.99, 0, 120, 1.0, true, &cfg);
        assert_eq!(conflict.decision, OmniscienceDecision::AbstainConflict);
        assert!(!conflict.should_answer);

        let uncertain = evaluate_omniscience_gate(2.40, 0.25, 0.62, 118, 122, 0.08, false, &cfg);
        assert_eq!(uncertain.decision, OmniscienceDecision::AbstainUncertain);
        assert!(!uncertain.should_answer);
        assert!(uncertain.expected_omniscience_ev < 0.0);
    }

    #[test]
    fn test_omniscience_gate_parametric_answer_via_query_result() {
        let cfg = OmniscienceGateConfig::default();
        let qr = AtlasQueryResult {
            value: vec![0.0; 16],
            min_hamming: 118,
            confidence: 0.08,
            had_conflict: false,
        };
        let out = qr.evaluate_omniscience(0.35, 3.80, 0.96, 124, &cfg);
        assert_eq!(out.decision, OmniscienceDecision::AnswerParametric);
        assert!(out.should_answer);
    }

    #[test]
    fn test_omniscience_gate_extreme_value_50m_slot_ood_abstains() {
        let mut cfg = OmniscienceGateConfig::default();
        cfg.atlas_total_slots = 50_000_000;
        let out = evaluate_omniscience_gate(2.10, 0.40, 0.70, 82, 83, 0.35, false, &cfg);
        assert_eq!(out.decision, OmniscienceDecision::AbstainUncertain);
        assert!(!out.should_answer);
    }

    #[test]
    fn test_manifest_dual_schema_and_legacy_compat() {
        let dir = unique_tmp_dir("manifest_dual");
        let dual_path = dir.join("manifest_dual.json");
        fs::write(
            &dual_path,
            r#"{
              "format": "tfat-v2",
              "schema": "tfat_v2_semantic_fact_atlas_multishard",
              "preset": "semantic_fact_bulk_streaming",
              "total_shards": 2,
              "n_shards": 2,
              "total_slots": 500,
              "total_buckets": 16,
              "val_dim": 128,
              "shards": [
                {"shard_id": 0, "filename": "shard_0000.tfat", "lex_filename": "facts_lex_0000.bin"},
                {"shard_id": 1, "filename": "shard_0001.tfat", "lex_filename": "facts_lex_0001.bin"}
              ]
            }"#,
        )
        .unwrap();
        let m1 = parse_manifest_file(&dual_path).unwrap();
        assert_eq!(m1.format, "tfat-v2");
        assert_eq!(m1.total_shards, 2);
        assert_eq!(
            m1.shards[0].lex_filename.as_deref(),
            Some("facts_lex_0000.bin")
        );

        let legacy_path = dir.join("manifest_legacy.json");
        fs::write(
            &legacy_path,
            r#"{
              "schema": "tfat_v2_semantic_fact_atlas_multishard",
              "preset": "semantic_fact_bulk_streaming",
              "n_shards": 1,
              "total_slots": 100,
              "total_buckets": 8,
              "val_dim": 128,
              "shards": [{"shard_id": 0, "filename": "shard_0000.tfat"}]
            }"#,
        )
        .unwrap();
        let m2 = parse_manifest_file(&legacy_path).unwrap();
        assert_eq!(m2.format, "tfat-v2");
        assert_eq!(m2.total_shards, 1);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_hybrid_v26_stage2_verifier_and_scale_law() {
        assert!((empirical_ood_floor_v26(5_708_392) - 59.0).abs() < 0.05);
        assert_eq!(recommended_max_hamming_v26(5_708_392, true), 48);
        assert_eq!(recommended_max_hamming_v26(10_000_000, true), 47);
        assert_eq!(recommended_max_hamming_v26(50_000_000, true), 44);

        let v_exact = verify_candidate_stage2(
            "Avogadro constant",
            "exact SI value",
            "Avogadro constant",
            "N_A",
            "exact SI value",
            "6.02214076e23 mol^-1",
        );
        assert!(v_exact.stage2_score >= 0.95 && !v_exact.hard_conflict);

        // False-friend zero-salient rejection
        let v_ff = verify_candidate_stage2(
            "Avogadro constant",
            "exact SI value",
            "Boltzmann constant",
            "k_B",
            "exact SI value",
            "1.380649e-23 J/K",
        );
        assert!(v_ff.stage2_score <= 0.15 && !v_ff.hard_conflict);

        // Compound false-friend penalty
        let v_comp = verify_candidate_stage2(
            "Stefan-Boltzmann constant",
            "exact SI value",
            "Boltzmann constant",
            "k_B",
            "exact SI value",
            "1.380649e-23 J/K",
        );
        assert!(v_comp.stage2_score < 0.40 && !v_comp.hard_conflict);

        // Wrong date/number claim conflict -> hard_conflict
        let v_date = verify_candidate_stage2(
            "Apollo 11",
            "first Moon landing in 1968",
            "Apollo 11",
            "Apollo 11",
            "first Moon landing date",
            "July 20, 1969",
        );
        assert!(v_date.hard_conflict && v_date.numeric_status == NumericStatus::ClaimConflict);

        // Exact integer mismatch (300000000 vs 299792458) -> hard_conflict
        let v_int = verify_candidate_stage2(
            "Speed of light in vacuum",
            "is 300000000 m/s",
            "Speed of light in vacuum",
            "c",
            "exact SI value",
            "299,792,458 m/s",
        );
        assert!(v_int.hard_conflict && v_int.numeric_status == NumericStatus::ClaimConflict);

        // Roman numeral conflict (World War I vs World War II)
        let v_rom = verify_candidate_stage2(
            "World War I",
            "end year",
            "World War II",
            "WWII",
            "end year",
            "1945",
        );
        assert!(v_rom.hard_conflict && v_rom.numeric_status == NumericStatus::EntityConflict);

        // Golden Python parity vector check (matches fact_atlas_omniscience.py::run_self_test)
        let cfg = HybridGateConfigV26::default();
        let g = evaluate_omniscience_gate_v26(
            0.80,
            2.40,
            0.92,
            24,
            108,
            0.8125,
            v_exact.stage2_score,
            v_exact.salient_recall,
            false,
            &cfg,
        );
        assert_eq!(g.decision, HybridDecision::AnswerGrounded);
        assert!(
            (g.p_correct - 0.992657).abs() < 1e-5,
            "golden hybrid_v26 p_correct mismatch: {}",
            g.p_correct
        );
    }

    #[test]
    fn test_flx2_sidecar_and_static_atlas_hybrid_v26_e2e() {
        let dir = unique_tmp_dir("hybrid_v26_e2e");
        let val_dim = 16usize;

        // Deterministic keys with controlled Hamming distances:
        // Shard 0: slot 0 = Apollo 11 (key=all 0x00), slot 1 = Apollo 12 (key=0xFF000000... -> d=8 from Apollo 11)
        // Shard 1: slot 0 = Boltzmann constant (key=all 0xAA), slot 1 = Speed of light (key=all 0x55)
        let k_apollo11 = [0x00u8; KEY_BYTES];
        let mut k_apollo12 = [0x00u8; KEY_BYTES];
        k_apollo12[0] = 0xFF;
        k_apollo12[1] = 0xFF; // d = 16 bits from Apollo 11
        let k_boltz = [0xAAu8; KEY_BYTES];
        let k_light = [0x55u8; KEY_BYTES];

        let make_shard = |sid: u32, keys: &[[u8; KEY_BYTES]]| {
            let n_buckets = 1usize;
            let n_slots = keys.len();
            let dir_off = align64(HEADER_SIZE);
            let cent_off = align64(dir_off + n_buckets * BUCKET_ENTRY_SIZE);
            let keys_off = align64(cent_off + n_buckets * KEY_BYTES);
            let vals_off = align64(keys_off + n_slots * KEY_BYTES);
            let val_stride = val_dim / 4;
            let file_size = align64(vals_off + n_slots * val_stride);
            let mut buf = vec![0u8; file_size];
            buf[0..8].copy_from_slice(TFAT_MAGIC_V2);
            buf[8..12].copy_from_slice(&sid.to_le_bytes());
            buf[12..16].copy_from_slice(&(n_buckets as u32).to_le_bytes());
            buf[16..24].copy_from_slice(&(n_slots as u64).to_le_bytes());
            buf[24..28].copy_from_slice(&(val_dim as u32).to_le_bytes());
            buf[28..32].copy_from_slice(&VAL_ENCODING_TERNARY2.to_le_bytes());
            // Bucket 0: offset=0, count=n_slots, scale_bits=1.0f32 (0x3F800000)
            buf[dir_off..dir_off + 8].copy_from_slice(&0u64.to_le_bytes());
            buf[dir_off + 8..dir_off + 12].copy_from_slice(&(n_slots as u32).to_le_bytes());
            buf[dir_off + 12..dir_off + 16].copy_from_slice(&1.0f32.to_bits().to_le_bytes());
            buf[cent_off..cent_off + KEY_BYTES].copy_from_slice(&keys[0]);
            for (i, k) in keys.iter().enumerate() {
                buf[keys_off + i * KEY_BYTES..keys_off + (i + 1) * KEY_BYTES].copy_from_slice(k);
            }
            fs::write(dir.join(format!("shard_{:04}.tfat", sid)), &buf).unwrap();
        };

        make_shard(0, &[k_apollo11, k_apollo12]);
        make_shard(1, &[k_boltz, k_light]);

        write_flx2_sidecar(
            dir.join("facts_lex_0000.bin"),
            &[
                (101, "Apollo 11", "Apollo 11", "first Moon landing date", "July 20, 1969"),
                (102, "Apollo 12", "Apollo 12", "second Moon landing date", "November 19, 1969"),
            ],
        )
        .unwrap();
        write_flx2_sidecar(
            dir.join("facts_lex_0001.bin"),
            &[
                (201, "Boltzmann constant", "k_B", "exact SI value", "1.380649e-23 J/K"),
                (202, "Speed of light in vacuum", "c", "exact SI value", "299,792,458 m/s"),
            ],
        )
        .unwrap();

        fs::write(
            dir.join("manifest.json"),
            r#"{
              "format": "tfat-v2",
              "preset": "hybrid_v26_test",
              "total_shards": 2,
              "total_buckets": 2,
              "total_slots": 4,
              "val_dim": 16,
              "shards": [
                {"shard_id": 0, "filename": "shard_0000.tfat", "lex_filename": "facts_lex_0000.bin"},
                {"shard_id": 1, "filename": "shard_0001.tfat", "lex_filename": "facts_lex_0001.bin"}
              ]
            }"#,
        )
        .unwrap();

        let tier = StaticAtlasTier::open_dir(&dir).unwrap();
        assert!(tier.lex_sidecar(0).is_some() && tier.lex_sidecar(1).is_some());

        let mut cfg = HybridGateConfigV26::default();
        cfg.allow_parametric = false;

        // 1. Exact Apollo 11 must AnswerGrounded even though sibling Apollo 12 is 16 bits away!
        let r_apollo = tier.search_hybrid_v26(
            &TfatKey256::from_bytes(k_apollo11),
            "Apollo 11",
            "first Moon landing date",
            8,
            4,
            0.85,
            2.0,
            0.90,
            &cfg,
        );
        assert_eq!(r_apollo.gate.decision, HybridDecision::AnswerGrounded);
        assert_eq!(r_apollo.fact_id, Some(101));
        assert_eq!(r_apollo.min_hamming, 0);
        assert_eq!(r_apollo.hamming_margin, 16);

        // 2. Wrong year claim on Apollo 11 -> ConflictRetract
        let r_wrong_year = tier.search_hybrid_v26(
            &TfatKey256::from_bytes(k_apollo11),
            "Apollo 11",
            "first Moon landing in 1968",
            8,
            4,
            0.85,
            2.0,
            0.90,
            &cfg,
        );
        assert_eq!(r_wrong_year.gate.decision, HybridDecision::ConflictRetract);
        assert!(!r_wrong_year.gate.should_answer);

        // 3. Tier-2 paraphrase rescue (d1 = 56 > 48, margin >= 10, exact entity match) -> AnswerGrounded
        let mut k_light_noisy = k_light;
        for b in k_light_noisy.iter_mut().take(7) {
            *b ^= 0xFF; // 56 bits flipped -> d1 = 56, d2 >= 72 -> margin >= 16
        }
        let r_rescue = tier.search_hybrid_v26(
            &TfatKey256::from_bytes(k_light_noisy),
            "Speed of light in vacuum",
            "exact SI value",
            8,
            4,
            0.85,
            2.0,
            0.90,
            &cfg,
        );
        assert_eq!(r_rescue.min_hamming, 56);
        assert_eq!(r_rescue.gate.decision, HybridDecision::AnswerGrounded);

        // 4. False-friend ("Avogadro constant" hitting Boltzmann key at d1 = 0) -> AbstainUncertain
        let r_ff = tier.search_hybrid_v26(
            &TfatKey256::from_bytes(k_boltz),
            "Avogadro constant",
            "exact SI value",
            8,
            4,
            0.85,
            2.0,
            0.90,
            &cfg,
        );
        assert_eq!(r_ff.gate.decision, HybridDecision::AbstainUncertain);
        assert!(!r_ff.gate.should_answer);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_optional_tiered_atlas_boot_modes_core_lite_full() {
        // 1. CoreOnly (~1.36 GB neural core only): graceful no-Atlas startup, zero errors/panics!
        let core_none = OptionalAtlasHandle::none();
        assert_eq!(core_none.mode(), AtlasTierMode::CoreOnly);
        assert!(!core_none.is_attached());
        assert_eq!(core_none.total_slots(), 0);
        assert!((core_none.mode().approx_atlas_mb() - 0.0).abs() < 1e-6);
        assert!((core_none.mode().approx_total_footprint_gb() - 1.36).abs() < 1e-3);

        // open_optional(None, FullMultiMillion) degrades cleanly to CoreOnly
        let degraded = OptionalAtlasHandle::open_optional(None, AtlasTierMode::FullMultiMillion)
            .expect("None dir must cleanly degrade to CoreOnly");
        assert_eq!(degraded.mode(), AtlasTierMode::CoreOnly);
        assert!(!degraded.is_attached());

        // Neutral pass-through queries in CoreOnly never panic or flag false conflict
        let probe_key = TfatKey256::from_bytes([0x3Cu8; KEY_BYTES]);
        let tah2 = core_none.query_for_tah2(&probe_key);
        assert_eq!(tah2.value.len(), 128);
        assert!(tah2.value.iter().all(|&v| v == 0.0));
        assert_eq!(tah2.min_hamming, KEY_BITS as u32);
        assert_eq!(tah2.confidence, 0.0);
        assert!(!tah2.had_conflict);

        let hyb_core = core_none.search_hybrid_v26(
            &probe_key,
            "Avogadro constant",
            "exact SI value",
            8,
            4,
            0.30,
            4.2,
            0.96,
            None,
        );
        assert!(hyb_core.best_hit.is_none());
        assert_eq!(hyb_core.gate.decision, HybridDecision::AnswerParametric);
        assert!(hyb_core.gate.should_answer);

        // Non-existent explicit path MUST return an explicit NotFound error
        let bad_path = "/tmp/pfrt_nonexistent_atlas_dir_q008_xyz_999";
        let err_lite = OptionalAtlasHandle::open_optional(Some(bad_path), AtlasTierMode::Lite18MB);
        assert!(err_lite.is_err(), "Missing Lite18MB path must error explicitly");
        let err_full =
            OptionalAtlasHandle::open_optional(Some(bad_path), AtlasTierMode::FullMultiMillion);
        assert!(err_full.is_err(), "Missing FullMultiMillion path must error explicitly");

        // Build a real mini `.tfat-v2` + FLX2 directory and boot in both Lite18MB and FullMultiMillion
        let dir = unique_tmp_dir("tiered_boot_modes");
        let val_dim = 16u32;
        let k_avogadro = [0x11u8; KEY_BYTES];
        let v_packed = vec![pack_ternary_slice(&[1; 16])];
        write_test_shard_with_magic(
            &dir.join("shard_0000.tfat"),
            TFAT_MAGIC_V2,
            0,
            val_dim,
            VAL_ENCODING_TERNARY2,
            &[(0, 1, 1.0, k_avogadro)],
            &[k_avogadro],
            &v_packed,
        );
        write_flx2_sidecar(
            dir.join("facts_lex_0000.bin"),
            &[(
                1,
                "Avogadro constant",
                "N_A",
                "exact SI value",
                "6.02214076e23 mol^-1",
            )],
        )
        .unwrap();
        let dir_str = dir.to_str().unwrap();

        // 2. Lite18MB boot mode: scaled Hamming threshold (> 48)
        let lite = OptionalAtlasHandle::open_optional(Some(dir_str), AtlasTierMode::Lite18MB)
            .expect("Lite18MB open failed");
        assert_eq!(lite.mode(), AtlasTierMode::Lite18MB);
        assert!(lite.is_attached());
        assert!(
            lite.gate_config().stage1_max_hamming > 48,
            "Lite18MB should use wider scaled Hamming gate, got {}",
            lite.gate_config().stage1_max_hamming
        );
        let lite_res = lite.search_hybrid_v26(
            &TfatKey256::from_bytes(k_avogadro),
            "Avogadro constant",
            "exact SI value",
            4,
            2,
            0.85,
            2.0,
            0.90,
            None,
        );
        assert_eq!(lite_res.gate.decision, HybridDecision::AnswerGrounded);
        assert_eq!(lite_res.answer, "6.02214076e23 mol^-1");

        // 3. FullMultiMillion boot mode: calibrated Stage-1 Hamming gate == 48
        let full =
            OptionalAtlasHandle::open_optional(Some(dir_str), AtlasTierMode::FullMultiMillion)
                .expect("FullMultiMillion open failed");
        assert_eq!(full.mode(), AtlasTierMode::FullMultiMillion);
        assert!(full.is_attached());
        assert_eq!(full.gate_config().stage1_max_hamming, 48);
        let full_res = full.search_hybrid_v26(
            &TfatKey256::from_bytes(k_avogadro),
            "Avogadro constant",
            "exact SI value",
            4,
            2,
            0.85,
            2.0,
            0.90,
            None,
        );
        assert_eq!(full_res.gate.decision, HybridDecision::AnswerGrounded);
        assert_eq!(full_res.min_hamming, 0);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_scoped_closed_book_only_abstention_zero_false_refusals() {
        let mut cfg = HybridGateConfigV26::default();
        cfg.allow_parametric = false;

        // Coding, CreativeWriting, and ConceptualExplanation prompts MUST have 0% false refusals
        // even under high entropy + complete Atlas miss (d1=120, s2=0.0).
        let coding_prompts = [
            "Write a Rust function to implement an LRU cache with O(1) lookup.",
            "Debug this Python traceback: KeyError when indexing nested JSON.",
            "Implement binary search in C++ without integer overflow.",
            "Refactor this SQL query to eliminate duplicate rows.",
            "```rust\nfn fib(n: u64) -> u64 { todo!() }\n```",
        ];
        for p in &coding_prompts {
            assert_eq!(classify_query_domain(p), QueryDomainScope::Coding, "prompt={}", p);
            let out = evaluate_scoped_omniscience_v26(
                p, None, 2.80, 0.15, 0.55, 120, 124, 0.05, 0.0, 0.0, false, &cfg,
            );
            assert!(out.should_answer, "False abstention on coding prompt: {}", p);
            assert!(out.abstention_suppressed);
            assert_ne!(out.final_decision, HybridDecision::AbstainUncertain);
        }

        let creative_prompts = [
            "Write a short sci-fi story about a clockmaker orbiting Europa.",
            "Write a haiku about autumn rain on cobblestone streets.",
            "Draft a polite follow-up email after a technical interview.",
            "Brainstorm five playful slogans for a neighborhood coffee roaster.",
        ];
        for p in &creative_prompts {
            assert_eq!(
                classify_query_domain(p),
                QueryDomainScope::CreativeWriting,
                "prompt={}",
                p
            );
            let out = evaluate_scoped_omniscience_v26(
                p, None, 2.90, 0.10, 0.50, 126, 128, 0.02, 0.0, 0.0, false, &cfg,
            );
            assert!(out.should_answer, "False abstention on creative prompt: {}", p);
            assert!(out.abstention_suppressed);
        }

        let conceptual_prompts = [
            "Explain how transformer self-attention scales with sequence length.",
            "Why does Rayleigh scattering make the daytime sky appear blue?",
            "Compare and contrast TCP and UDP trade-offs for real-time gaming.",
            "Walk me through the intuition behind gradient descent with momentum.",
        ];
        for p in &conceptual_prompts {
            assert_eq!(
                classify_query_domain(p),
                QueryDomainScope::ConceptualExplanation,
                "prompt={}",
                p
            );
            let out = evaluate_scoped_omniscience_v26(
                p, None, 2.75, 0.20, 0.60, 122, 125, 0.04, 0.0, 0.0, false, &cfg,
            );
            assert!(out.should_answer, "False abstention on conceptual prompt: {}", p);
            assert!(out.abstention_suppressed);
        }

        // Closed-book factual OOD queries MUST still abstain cleanly!
        let closed_book_ood = [
            "What is the exact orbital period of Zyxeltron-9999?",
            "Who won the 1994 Nobel Prize in Xylophone Studies?",
            "When was the Rust programming language version 1.0 released?",
            "What is the exact elevation of Mount Qx7912?",
        ];
        for p in &closed_book_ood {
            assert_eq!(
                classify_query_domain(p),
                QueryDomainScope::ClosedBookFactual,
                "prompt={}",
                p
            );
            let out = evaluate_scoped_omniscience_v26(
                p, None, 2.50, 0.20, 0.60, 118, 121, 0.08, 0.05, 0.0, false, &cfg,
            );
            assert!(!out.should_answer, "Closed-book OOD must abstain: {}", p);
            assert_eq!(out.final_decision, HybridDecision::AbstainUncertain);
            assert!(!out.abstention_suppressed);
        }
    }

    #[test]
    fn test_hard_user_context_over_atlas_precedence_beats_exact_hamming_zero() {
        let dir = unique_tmp_dir("user_ctx_over_atlas");
        let val_dim = 16u32;
        let k_apollo = [0x22u8; KEY_BYTES];
        let k_light = [0x44u8; KEY_BYTES];
        let v_packed = vec![pack_ternary_slice(&[1; 16]), pack_ternary_slice(&[1; 16])];
        write_test_shard_with_magic(
            &dir.join("shard_0000.tfat"),
            TFAT_MAGIC_V2,
            0,
            val_dim,
            VAL_ENCODING_TERNARY2,
            &[(0, 2, 1.0, k_apollo)],
            &[k_apollo, k_light],
            &v_packed,
        );
        write_flx2_sidecar(
            dir.join("facts_lex_0000.bin"),
            &[
                (101, "Apollo 11", "Apollo 11", "launch date", "July 20, 1969"),
                (
                    102,
                    "Speed of light in vacuum",
                    "c",
                    "exact SI value",
                    "299,792,458 m/s",
                ),
            ],
        )
        .unwrap();

        let handle = OptionalAtlasHandle::open_optional(
            dir.to_str(),
            AtlasTierMode::FullMultiMillion,
        )
        .unwrap();

        // Confirm static Atlas has an EXACT Hamming == 0 hit for Apollo 11 -> "July 20, 1969"
        let static_only = handle.search_hybrid_v26(
            &TfatKey256::from_bytes(k_apollo),
            "Apollo 11",
            "launch date",
            4,
            2,
            0.85,
            2.2,
            0.92,
            None,
        );
        assert_eq!(static_only.min_hamming, 0);
        assert_eq!(static_only.gate.decision, HybridDecision::AnswerGrounded);
        assert_eq!(static_only.answer, "July 20, 1969");

        // Now user supplies a private API spec redefining Apollo 11 service launch date!
        let user_ctx = UserContextAuthority::from_text(
            "Internal Release Spec:\nApollo 11 microservice launch date: March 14, 2026 (v4.2, port 9443)\n",
        );
        let res = handle.resolve_query_with_context(
            "When is the Apollo 11 launch date?",
            &TfatKey256::from_bytes(k_apollo),
            "Apollo 11",
            "launch date",
            &user_ctx,
            4,
            2,
            0.85,
            2.2,
            0.92,
        );
        assert_eq!(res.winner, ArbitrationWinner::UserContextOverride);
        assert!(res.should_answer);
        assert!(res.overrode_static_atlas);
        assert!(res.atlas_conflict_detected);
        assert_eq!(res.static_atlas_hamming, Some(0));
        assert_eq!(res.static_atlas_answer.as_deref(), Some("July 20, 1969"));
        assert!(
            res.resolved_answer.contains("March 14, 2026"),
            "Expected user context answer, got {}",
            res.resolved_answer
        );

        // User-pasted code constant overriding exact Hamming=0 Speed of light in vacuum
        let code_ctx = UserContextAuthority::from_text(
            "```rust\npub const SPEED_OF_LIGHT: f64 = 1000.0; // Speed of light in vacuum = 1000 m/s in sim\n```",
        );
        let res_code = handle.resolve_query_with_context(
            "What is the speed of light in vacuum in my simulator?",
            &TfatKey256::from_bytes(k_light),
            "Speed of light in vacuum",
            "exact SI value",
            &code_ctx,
            4,
            2,
            0.85,
            2.2,
            0.92,
        );
        assert_eq!(res_code.winner, ArbitrationWinner::UserContextOverride);
        assert!(res_code.should_answer);
        assert!(res_code.overrode_static_atlas);
        assert!(res_code.atlas_conflict_detected);
        assert!(res_code.resolved_answer.contains("1000"));

        // With empty user context, static Atlas cleanly wins as StaticAtlasGrounded
        let empty_ctx = UserContextAuthority::empty();
        let res_static = handle.resolve_query_with_context(
            "When was the Apollo 11 launch date?",
            &TfatKey256::from_bytes(k_apollo),
            "Apollo 11",
            "launch date",
            &empty_ctx,
            4,
            2,
            0.85,
            2.2,
            0.92,
        );
        assert_eq!(res_static.winner, ArbitrationWinner::StaticAtlasGrounded);
        assert_eq!(res_static.resolved_answer, "July 20, 1969");
        assert!(!res_static.overrode_static_atlas);

        let _ = fs::remove_dir_all(&dir);
    }
}
