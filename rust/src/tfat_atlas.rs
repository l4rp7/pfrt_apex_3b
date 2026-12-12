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
use std::thread;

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
    let format = root
        .get("format")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_string();
    if format != "tfat-v2" {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("unsupported manifest format '{}'", format),
        ));
    }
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
            shards.push(ManifestShardEntry {
                shard_id: sid,
                filename,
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

        Ok(Self {
            shards,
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
    /// parallel `std::thread::scope` across shards otherwise, plus optional `rabitq_meta.bin` pruning).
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
            thread::scope(|s| {
                let handles: Vec<_> = self
                    .shards
                    .iter()
                    .map(|shard| s.spawn(move || shard.search(query, top_k, n_probe_per_shard)))
                    .collect();
                let mut merged = Vec::with_capacity(self.shards.len() * top_k);
                for h in handles {
                    if let Ok(mut part) = h.join() {
                        merged.append(&mut part);
                    }
                }
                merged
            })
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
}

