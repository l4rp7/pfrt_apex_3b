//! Pure-Rust `PFR-T-Apex-3B` Inference Engine (`std` + `rayon`, `rustc 1.63.0`).
//!
//! Maintainer: l4rp7
//!
//! Modules:
//! - `simd_v2`: `BITCOS` (BMI2 `_pdep_u64` + AVX2), `I2_S`, `LoopFold-B8`, `Q4_G256`, `Q6_G256`,
//!   `SC-CBB` 1-bit XOR phase folding, `LP-DST`, `ResidualQuantKv`, and FP32 AVX2+FMA kernels.
//! - `pfrt_v2_io`: Bit-exact `.pfrt` v2 checkpoint reader/writer with 64-byte payload alignment.
//! - `tfat_atlas`: Zero-copy `mmap` `.tfat-v2` Fact Atlas, RaBitQ Walsh-Hadamard projector,
//!   2-level `IRQ` super-index, and 4-path `CRLEM-v2` Authority Bus (including `AntipodalRetract`).
//! - `model_apex`: Full `PfrtApexModel` runtime (`Apex3BConfig` & `TinyApexSmokeConfig`),
//!   Zero-Growth `ResidualQuant` + `Mature-V` KV cache, `TaH2` halting + Atlas Reflexive Looping,
//!   `FT-LMH` Hot-INT6/Cold-INT4 head, and bit-exact 8-lane `forward_batch8_loopfold`.
//! - `loopmax`: `LoopMax` + Training-Free `DAS Mature-V` self-speculative decoder and
//!   `verify_best_of_n` (`maj@n`) test-time compute scaling driver.

pub mod frontier_2026;
pub mod loopmax;
pub mod model_apex;
pub mod pfrt_v2_io;
pub mod simd_v2;
pub mod tfat_atlas;
