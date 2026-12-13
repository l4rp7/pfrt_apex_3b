//! Pure-Rust `PFR-T-Apex-3B` Inference Engine (`std` + `rayon`, `rustc 1.63.0`).
//!
//! Maintainer: l4rp7
//!
//! Modules:
//! - `simd_v2`: `BITCOS` (guard-padded BMI2 `_pdep_u64` + AVX2), spill-free `I2_S` `LoopFold-B8`
//!   with fused `DTR-1%` + `SC-CBB` + `LP-DST` epilogue, `Q4_G256`, `Q6_G256`, `ResidualQuantKv`,
//!   and FP32 AVX2+FMA kernels.
//! - `frontier_2026`: AVX2+FMA `DenseSteerVec` (`DSTR` strict validation), zero-alloc
//!   `AntislopBacktracker`, and AVX2 INT4/INT8 `Kv4RlBlock` with pure-Rust IEEE-754 `f16` scales.
//! - `pfrt_v2_io`: Bit-exact `.pfrt` v2.0/v2.5 checkpoint reader/writer with 64-byte alignment
//!   and `I2_S` `pure_trits`/`logical_shape` metadata support.
//! - `tfat_atlas`: Zero-copy `mmap` `.tfat-v2` Fact Atlas, RaBitQ Walsh-Hadamard projector,
//!   2-level `IRQ` super-index, and 4-path `CRLEM-v2` Authority Bus (including `AntipodalRetract`).
//! - `model_apex`: Full `PfrtApexModel` runtime (`Apex3BConfig` & `TinyApexSmokeConfig`),
//!   Zero-Growth `ResidualQuant` + `Mature-V` KV cache with zero-copy `CoW` `SharedKvPrefixSlab`,
//!   `TaH2` halting + Atlas Reflexive Looping, `FT-LMH`, and bit-exact 8-lane `forward_batch8_loopfold`.
//! - `loopmax`: `LoopMax` + Training-Free `DAS Mature-V` self-speculative decoder, zero-copy `CoW`
//!   `verify_best_of_n` (`maj@n`), and `L-PRM` beam reranking.

pub mod frontier_2026;
pub mod loopmax;
pub mod model_apex;
pub mod pfrt_v2_io;
pub mod server;
pub mod simd_v2;
pub mod tfat_atlas;
