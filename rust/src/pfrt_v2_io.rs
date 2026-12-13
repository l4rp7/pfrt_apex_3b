//! Zero-dependency `.pfrt` v2 binary checkpoint loader & saver (`std` only) for PFR-T-Apex-3B.
//!
//! Maintainer: l4rp7
//!
//! Matches `CONTRACT_APEX_V2.md` Section 2 bit-for-bit, strictly `rustc 1.63.0`-compatible:
//! - Fixed Preamble (16 bytes):
//!   - Bytes `0..8`: `magic = b"PFRT\x02\x00\x00\x00"`
//!   - Bytes `8..16`: `header_json_len` (`u64` little-endian)
//! - UTF-8 JSON Header (`header_json_len` bytes):
//!   `{ "format_version": 2, "arch": "pfrt_apex_v2", "config": { ... }, "tensors": [ ... ] }`
//! - Zero Padding: `0x00` bytes up to `payload_start = align_up_64(16 + header_json_len)`
//! - Tensor Payload Region: every tensor `offset` is relative to `payload_start` and 64-byte aligned
//! - All 6 dtypes: `BITCOS`, `I2_S`, `BIT1`, `Q4_G256`, `Q6_G256`, `F32`

use std::collections::HashMap;
use std::fmt;
use std::fs::File;
use std::io::{BufWriter, Read, Write};
use std::path::Path;

/// 8-byte binary magic identifying `.pfrt` v2 checkpoints (`CONTRACT_APEX_V2.md` Section 2).
pub const PFRT_V2_MAGIC: &[u8; 8] = b"PFRT\x02\x00\x00\x00";
/// Mandatory 64-byte alignment for payload start and every tensor offset.
pub const PFRT_ALIGN: usize = 64;
/// Fixed binary preamble length: 8-byte magic + 8-byte little-endian `u64` header length.
pub const PFRT_V2_PREFIX_LEN: usize = 16;
/// Hard safety cap on `.pfrt` v2 JSON header size (64 MiB) to prevent OOM DoS on malformed files.
pub const PFRT_MAX_HEADER_BYTES: usize = 64 * 1024 * 1024;
/// Maximum supported tensor rank in `.pfrt` v2 descriptors.
pub const PFRT_MAX_TENSOR_DIMS: usize = 8;
/// Hard safety cap on parsed JSON AST nodes to bound parser memory/CPU on adversarial inputs.
pub const PFRT_MAX_JSON_NODES: usize = 2_000_000;

/// Checked 64-byte alignment that returns `None` instead of overflowing/wrapping on huge values.
#[inline]
pub fn checked_align_up_64(n: usize) -> Option<usize> {
    n.checked_add(PFRT_ALIGN - 1)
        .map(|v| v & !(PFRT_ALIGN - 1))
}

/// Round `n` up to the next multiple of 64 bytes (`rustc 1.63` compatible, never panics).
#[inline]
pub fn align_up_64(n: usize) -> usize {
    n.saturating_add(PFRT_ALIGN - 1) & !(PFRT_ALIGN - 1)
}

/// Error type for `.pfrt` v2 I/O, binary validation, and JSON header parsing.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PfrtV2Error(pub String);

impl fmt::Display for PfrtV2Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "PfrtV2Error: {}", self.0)
    }
}

impl std::error::Error for PfrtV2Error {}

impl From<std::io::Error> for PfrtV2Error {
    fn from(err: std::io::Error) -> Self {
        PfrtV2Error(format!("IO error: {}", err))
    }
}

/// Supported `.pfrt` v2 tensor storage data types (`CONTRACT_APEX_V2.md` Section 2.1).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PfrtV2Dtype {
    /// 1.485-bit Bitmap + Compacted Sign Stream (`arXiv:2609.16338`, 128-wt blocks).
    Bitcos,
    /// BitNet 128-weight interleaved 2-bit ternary layout (`rows * (cols / 4)` bytes).
    I2S,
    /// 1-bit packed `SC-CBB` sign atoms (`n_atoms * (dim / 8)` bytes, LSB-first).
    Bit1,
    /// Symmetric INT4 group-256 (`scale: f32 + G/2` packed nibble bytes per group).
    Q4G256,
    /// Symmetric INT6 group-256 (`scale: f32 + (G/4)*3` packed 6-bit bytes per group).
    Q6G256,
    /// Raw little-endian IEEE-754 `f32` tensor (`numel * 4` bytes).
    F32,
}

impl PfrtV2Dtype {
    /// Canonical JSON wire name.
    pub fn as_str(&self) -> &'static str {
        match self {
            PfrtV2Dtype::Bitcos => "BITCOS",
            PfrtV2Dtype::I2S => "I2_S",
            PfrtV2Dtype::Bit1 => "BIT1",
            PfrtV2Dtype::Q4G256 => "Q4_G256",
            PfrtV2Dtype::Q6G256 => "Q6_G256",
            PfrtV2Dtype::F32 => "F32",
        }
    }

    /// Parse canonical JSON wire name.
    pub fn parse(s: &str) -> Result<Self, PfrtV2Error> {
        match s {
            "BITCOS" => Ok(PfrtV2Dtype::Bitcos),
            "I2_S" => Ok(PfrtV2Dtype::I2S),
            "BIT1" => Ok(PfrtV2Dtype::Bit1),
            "Q4_G256" => Ok(PfrtV2Dtype::Q4G256),
            "Q6_G256" => Ok(PfrtV2Dtype::Q6G256),
            "F32" => Ok(PfrtV2Dtype::F32),
            other => Err(PfrtV2Error(format!("unsupported .pfrt v2 dtype: '{}'", other))),
        }
    }

    /// Resolve effective group size for grouped dtypes (`Q4_G256`, `Q6_G256`) or `BITCOS`.
    pub fn effective_group_size(&self, shape: &[usize], raw_group_size: usize) -> usize {
        match self {
            PfrtV2Dtype::Q4G256 | PfrtV2Dtype::Q6G256 => {
                if raw_group_size > 0 {
                    raw_group_size
                } else if shape.len() == 2 {
                    256.min(shape[1])
                } else {
                    256
                }
            }
            PfrtV2Dtype::Bitcos => {
                if raw_group_size > 0 {
                    raw_group_size
                } else {
                    128
                }
            }
            _ => raw_group_size,
        }
    }

    /// Validate structural shape invariants and verify `nbytes` matches the dtype contract.
    pub fn validate_nbytes(
        &self,
        shape: &[usize],
        group_size: usize,
        nbytes: usize,
    ) -> Result<(), PfrtV2Error> {
        match self {
            PfrtV2Dtype::Bitcos => {
                if shape.len() != 2 {
                    return Err(PfrtV2Error(format!(
                        "BITCOS requires 2D [rows, cols] shape, got {:?}",
                        shape
                    )));
                }
                let rows = shape[0];
                let cols = shape[1];
                if rows == 0 {
                    return Err(PfrtV2Error("BITCOS rows must be positive".to_string()));
                }
                if cols == 0 || cols % 128 != 0 {
                    return Err(PfrtV2Error(format!(
                        "BITCOS cols ({}) must be a positive multiple of 128",
                        cols
                    )));
                }
                let header_bytes = rows
                    .checked_add(1)
                    .and_then(|v| v.checked_mul(8))
                    .and_then(|v| v.checked_add(rows.checked_mul(4)?))
                    .ok_or_else(|| PfrtV2Error("BITCOS header size overflow".to_string()))?;
                let blocks = rows
                    .checked_mul(cols / 128)
                    .ok_or_else(|| PfrtV2Error("BITCOS block count overflow".to_string()))?;
                let min_bytes = header_bytes
                    .checked_add(blocks.checked_mul(16).ok_or_else(|| {
                        PfrtV2Error("BITCOS min_bytes overflow".to_string())
                    })?)
                    .ok_or_else(|| PfrtV2Error("BITCOS min_bytes overflow".to_string()))?;
                let max_bytes = header_bytes
                    .checked_add(blocks.checked_mul(32).ok_or_else(|| {
                        PfrtV2Error("BITCOS max_bytes overflow".to_string())
                    })?)
                    .ok_or_else(|| PfrtV2Error("BITCOS max_bytes overflow".to_string()))?;
                if nbytes < min_bytes || nbytes > max_bytes {
                    return Err(PfrtV2Error(format!(
                        "BITCOS shape {:?} nbytes {} outside valid range [{}..={}]",
                        shape, nbytes, min_bytes, max_bytes
                    )));
                }
                Ok(())
            }
            PfrtV2Dtype::I2S => {
                if shape.len() != 2 {
                    return Err(PfrtV2Error(format!(
                        "I2_S requires 2D [rows, cols] shape, got {:?}",
                        shape
                    )));
                }
                let rows = shape[0];
                let cols = shape[1];
                if rows == 0 {
                    return Err(PfrtV2Error("I2_S rows must be positive".to_string()));
                }
                if cols == 0 || cols % 128 != 0 {
                    return Err(PfrtV2Error(format!(
                        "I2_S cols ({}) must be a positive multiple of 128",
                        cols
                    )));
                }
                let expected = rows
                    .checked_mul(cols / 4)
                    .ok_or_else(|| PfrtV2Error("I2_S nbytes overflow".to_string()))?;
                if nbytes != expected {
                    return Err(PfrtV2Error(format!(
                        "I2_S shape {:?} expects {} bytes, got {}",
                        shape, expected, nbytes
                    )));
                }
                Ok(())
            }
            PfrtV2Dtype::Bit1 => {
                if shape.is_empty() || shape.len() > PFRT_MAX_TENSOR_DIMS {
                    return Err(PfrtV2Error(format!(
                        "BIT1 requires 1..={}D shape, got {}D",
                        PFRT_MAX_TENSOR_DIMS,
                        shape.len()
                    )));
                }
                let last = shape[shape.len() - 1];
                if last == 0 || last % 8 != 0 {
                    return Err(PfrtV2Error(format!(
                        "BIT1 dim ({}) must be a positive multiple of 8",
                        last
                    )));
                }
                let mut leading: usize = 1;
                for &d in &shape[..shape.len() - 1] {
                    if d == 0 {
                        return Err(PfrtV2Error(format!(
                            "BIT1 shape {:?} contains zero dimension",
                            shape
                        )));
                    }
                    leading = leading
                        .checked_mul(d)
                        .ok_or_else(|| PfrtV2Error("BIT1 shape overflow".to_string()))?;
                }
                let expected = leading
                    .checked_mul(last / 8)
                    .ok_or_else(|| PfrtV2Error("BIT1 nbytes overflow".to_string()))?;
                if nbytes != expected {
                    return Err(PfrtV2Error(format!(
                        "BIT1 shape {:?} expects {} bytes, got {}",
                        shape, expected, nbytes
                    )));
                }
                Ok(())
            }
            PfrtV2Dtype::Q4G256 => {
                if shape.len() != 2 {
                    return Err(PfrtV2Error(format!(
                        "Q4_G256 requires 2D [rows, cols] shape, got {:?}",
                        shape
                    )));
                }
                let rows = shape[0];
                let cols = shape[1];
                if rows == 0 {
                    return Err(PfrtV2Error("Q4_G256 rows must be positive".to_string()));
                }
                let gs = self.effective_group_size(shape, group_size);
                if gs == 0 || gs % 2 != 0 || cols == 0 || cols % gs != 0 {
                    return Err(PfrtV2Error(format!(
                        "Q4_G256 invalid cols={} / group_size={}",
                        cols, gs
                    )));
                }
                let groups_per_row = cols / gs;
                let group_bytes = (gs / 2)
                    .checked_add(4)
                    .ok_or_else(|| PfrtV2Error("Q4_G256 group_bytes overflow".to_string()))?;
                let expected = rows
                    .checked_mul(groups_per_row)
                    .and_then(|v| v.checked_mul(group_bytes))
                    .ok_or_else(|| PfrtV2Error("Q4_G256 nbytes overflow".to_string()))?;
                if nbytes != expected {
                    return Err(PfrtV2Error(format!(
                        "Q4_G256 shape {:?} (G={}) expects {} bytes, got {}",
                        shape, gs, expected, nbytes
                    )));
                }
                Ok(())
            }
            PfrtV2Dtype::Q6G256 => {
                if shape.len() != 2 {
                    return Err(PfrtV2Error(format!(
                        "Q6_G256 requires 2D [rows, cols] shape, got {:?}",
                        shape
                    )));
                }
                let rows = shape[0];
                let cols = shape[1];
                if rows == 0 {
                    return Err(PfrtV2Error("Q6_G256 rows must be positive".to_string()));
                }
                let gs = self.effective_group_size(shape, group_size);
                if gs == 0 || gs % 4 != 0 || cols == 0 || cols % gs != 0 {
                    return Err(PfrtV2Error(format!(
                        "Q6_G256 invalid cols={} / group_size={}",
                        cols, gs
                    )));
                }
                let groups_per_row = cols / gs;
                let group_bytes = (gs / 4)
                    .checked_mul(3)
                    .and_then(|v| v.checked_add(4))
                    .ok_or_else(|| PfrtV2Error("Q6_G256 group_bytes overflow".to_string()))?;
                let expected = rows
                    .checked_mul(groups_per_row)
                    .and_then(|v| v.checked_mul(group_bytes))
                    .ok_or_else(|| PfrtV2Error("Q6_G256 nbytes overflow".to_string()))?;
                if nbytes != expected {
                    return Err(PfrtV2Error(format!(
                        "Q6_G256 shape {:?} (G={}) expects {} bytes, got {}",
                        shape, gs, expected, nbytes
                    )));
                }
                Ok(())
            }
            PfrtV2Dtype::F32 => {
                if shape.is_empty() || shape.len() > PFRT_MAX_TENSOR_DIMS {
                    return Err(PfrtV2Error(format!(
                        "F32 requires 1..={}D shape, got {}D",
                        PFRT_MAX_TENSOR_DIMS,
                        shape.len()
                    )));
                }
                let mut numel: usize = 1;
                for &d in shape {
                    if d == 0 {
                        return Err(PfrtV2Error(format!(
                            "F32 shape {:?} contains zero dimension",
                            shape
                        )));
                    }
                    numel = numel
                        .checked_mul(d)
                        .ok_or_else(|| PfrtV2Error("F32 numel overflow".to_string()))?;
                }
                let expected = numel
                    .checked_mul(4)
                    .ok_or_else(|| PfrtV2Error("F32 nbytes overflow".to_string()))?;
                if nbytes != expected {
                    return Err(PfrtV2Error(format!(
                        "F32 shape {:?} expects {} bytes, got {}",
                        shape, expected, nbytes
                    )));
                }
                Ok(())
            }
        }
    }
}

/// Architecture configuration embedded in `.pfrt` v2 header JSON (`CONTRACT_APEX_V2.md` Section 1).
#[derive(Clone, Debug, PartialEq)]
pub struct ApexConfig {
    pub arch: String,
    pub base_model_id: String,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub vocab_size: usize,
    pub hot_vocab_size: usize,
    pub max_position_embeddings: usize,
    pub rope_theta: f64,
    pub num_loops_base: usize,
    pub max_loops: usize,
    pub arloop_window: usize,
    pub sccbb_n_atoms: usize,
    pub atlas_dim: usize,
    pub boundary_guard_int4: bool,
    pub ft_lmh_entropy_threshold: f32,
    pub residual_kv_bits: usize,
    pub tie_word_embeddings: bool,
    // v2.5 frontier fields (optional/defaulted for 100% v2.0 backward compatibility)
    pub enable_dtr_1pct: bool,
    pub dtr_salient_fraction: f32,
    pub enable_xhc_flash: bool,
    pub xhc_n_streams: usize,
    pub xhc_k_active: usize,
    pub enable_infiloop_anchor: bool,
    pub infiloop_anchor_beta: f32,
    pub enable_l_prm: bool,
    pub l_prm_hidden: usize,
}

impl ApexConfig {
    /// Exact `Apex3BConfig` (`CONTRACT_APEX_V2.md` Section 1.1, grafting `Nanbeige/Nanbeige4.3-3B`).
    pub fn apex_3b() -> Self {
        Self {
            arch: "pfrt_apex_v2".to_string(),
            base_model_id: "Nanbeige/Nanbeige4.3-3B".to_string(),
            hidden_size: 3072,
            intermediate_size: 10752,
            num_hidden_layers: 22,
            num_attention_heads: 48,
            num_key_value_heads: 8,
            head_dim: 128,
            vocab_size: 166144,
            hot_vocab_size: 16384,
            max_position_embeddings: 524288,
            rope_theta: 120_000_000.0,
            num_loops_base: 2,
            max_loops: 16,
            arloop_window: 4,
            sccbb_n_atoms: 20,
            atlas_dim: 512,
            boundary_guard_int4: false,
            ft_lmh_entropy_threshold: 0.65,
            residual_kv_bits: 2,
            tie_word_embeddings: false,
            enable_dtr_1pct: true,
            dtr_salient_fraction: 0.01,
            enable_xhc_flash: true,
            xhc_n_streams: 16,
            xhc_k_active: 4,
            enable_infiloop_anchor: true,
            infiloop_anchor_beta: 0.08,
            enable_l_prm: true,
            l_prm_hidden: 160,
        }
    }

    /// Exact `TinyApexSmokeConfig` (`CONTRACT_APEX_V2.md` Section 1.2) for fast VM & cross-language parity.
    pub fn tiny_smoke() -> Self {
        Self {
            arch: "pfrt_apex_v2".to_string(),
            base_model_id: "tiny_apex_smoke".to_string(),
            hidden_size: 256,
            intermediate_size: 512,
            num_hidden_layers: 4,
            num_attention_heads: 4,
            num_key_value_heads: 2,
            head_dim: 64,
            vocab_size: 512,
            hot_vocab_size: 128,
            max_position_embeddings: 2048,
            rope_theta: 10_000.0,
            num_loops_base: 2,
            max_loops: 8,
            arloop_window: 4,
            sccbb_n_atoms: 20,
            atlas_dim: 128,
            boundary_guard_int4: false,
            ft_lmh_entropy_threshold: 0.65,
            residual_kv_bits: 2,
            tie_word_embeddings: false,
            enable_dtr_1pct: true,
            dtr_salient_fraction: 0.01,
            enable_xhc_flash: true,
            xhc_n_streams: 16,
            xhc_k_active: 4,
            enable_infiloop_anchor: true,
            infiloop_anchor_beta: 0.08,
            enable_l_prm: true,
            l_prm_hidden: 160,
        }
    }

    #[inline]
    pub fn q_dim(&self) -> usize {
        self.num_attention_heads * self.head_dim
    }

    #[inline]
    pub fn kv_dim(&self) -> usize {
        self.num_key_value_heads * self.head_dim
    }

    #[inline]
    pub fn cold_vocab_size(&self) -> usize {
        self.vocab_size.saturating_sub(self.hot_vocab_size)
    }

    pub fn to_json_string(&self) -> String {
        format!(
            concat!(
                "{{\"arch\":\"{}\",\"base_model_id\":\"{}\",\"hidden_size\":{},\"intermediate_size\":{},",
                "\"num_hidden_layers\":{},\"num_attention_heads\":{},\"num_key_value_heads\":{},\"head_dim\":{},",
                "\"vocab_size\":{},\"hot_vocab_size\":{},\"max_position_embeddings\":{},\"rope_theta\":{:?},",
                "\"num_loops_base\":{},\"max_loops\":{},\"arloop_window\":{},\"sccbb_n_atoms\":{},",
                "\"atlas_dim\":{},\"boundary_guard_int4\":{},\"ft_lmh_entropy_threshold\":{:?},",
                "\"residual_kv_bits\":{},\"tie_word_embeddings\":{},",
                "\"enable_dtr_1pct\":{},\"dtr_salient_fraction\":{:?},",
                "\"enable_xhc_flash\":{},\"xhc_n_streams\":{},\"xhc_k_active\":{},",
                "\"enable_infiloop_anchor\":{},\"infiloop_anchor_beta\":{:?},",
                "\"enable_l_prm\":{},\"l_prm_hidden\":{}}}"
            ),
            mini_json::escape_string(&self.arch),
            mini_json::escape_string(&self.base_model_id),
            self.hidden_size,
            self.intermediate_size,
            self.num_hidden_layers,
            self.num_attention_heads,
            self.num_key_value_heads,
            self.head_dim,
            self.vocab_size,
            self.hot_vocab_size,
            self.max_position_embeddings,
            self.rope_theta,
            self.num_loops_base,
            self.max_loops,
            self.arloop_window,
            self.sccbb_n_atoms,
            self.atlas_dim,
            if self.boundary_guard_int4 { "true" } else { "false" },
            self.ft_lmh_entropy_threshold,
            self.residual_kv_bits,
            if self.tie_word_embeddings { "true" } else { "false" },
            if self.enable_dtr_1pct { "true" } else { "false" },
            self.dtr_salient_fraction,
            if self.enable_xhc_flash { "true" } else { "false" },
            self.xhc_n_streams,
            self.xhc_k_active,
            if self.enable_infiloop_anchor { "true" } else { "false" },
            self.infiloop_anchor_beta,
            if self.enable_l_prm { "true" } else { "false" },
            self.l_prm_hidden
        )
    }

    fn from_json(val: &mini_json::JsonValue) -> Result<Self, PfrtV2Error> {
        let obj = val
            .as_object()
            .ok_or_else(|| PfrtV2Error("'config' must be a JSON object".to_string()))?;

        let vocab_size = req_usize(obj, "vocab_size")?;
        let hidden_size = req_usize(obj, "hidden_size")?;
        let intermediate_size = req_usize(obj, "intermediate_size")?;
        let num_hidden_layers = req_usize(obj, "num_hidden_layers")?;
        let num_attention_heads = req_usize(obj, "num_attention_heads")?;
        let num_key_value_heads = req_usize(obj, "num_key_value_heads")?;
        if hidden_size == 0
            || intermediate_size == 0
            || num_hidden_layers == 0
            || num_attention_heads == 0
            || num_key_value_heads == 0
            || vocab_size == 0
        {
            return Err(PfrtV2Error(
                "config core dimensions (hidden_size, intermediate_size, num_hidden_layers, num_attention_heads, num_key_value_heads, vocab_size) must be positive".to_string(),
            ));
        }
        let head_dim = opt_usize(obj, "head_dim")?.unwrap_or_else(|| hidden_size / num_attention_heads);
        if head_dim == 0 {
            return Err(PfrtV2Error("config head_dim must be positive".to_string()));
        }
        if num_attention_heads.checked_mul(head_dim).is_none() {
            return Err(PfrtV2Error(
                "config q_dim (num_attention_heads * head_dim) overflows usize".to_string(),
            ));
        }
        if num_key_value_heads.checked_mul(head_dim).is_none() {
            return Err(PfrtV2Error(
                "config kv_dim (num_key_value_heads * head_dim) overflows usize".to_string(),
            ));
        }
        let hot_vocab_size =
            opt_usize(obj, "hot_vocab_size")?.unwrap_or_else(|| 16384.min(vocab_size));
        if hot_vocab_size > vocab_size {
            return Err(PfrtV2Error(format!(
                "config hot_vocab_size ({}) exceeds vocab_size ({})",
                hot_vocab_size, vocab_size
            )));
        }
        let rope_theta = opt_f64(obj, "rope_theta")?.unwrap_or(120_000_000.0);
        if !rope_theta.is_finite() || rope_theta <= 0.0 {
            return Err(PfrtV2Error(format!(
                "config rope_theta must be finite and positive, got {}",
                rope_theta
            )));
        }
        let ft_lmh_entropy_threshold = opt_f32(obj, "ft_lmh_entropy_threshold")?.unwrap_or(0.65);
        let dtr_salient_fraction = opt_f32(obj, "dtr_salient_fraction")?.unwrap_or(0.01);
        let infiloop_anchor_beta = opt_f32(obj, "infiloop_anchor_beta")?.unwrap_or(0.08);
        if !ft_lmh_entropy_threshold.is_finite()
            || !dtr_salient_fraction.is_finite()
            || !infiloop_anchor_beta.is_finite()
        {
            return Err(PfrtV2Error(
                "config floating-point hyperparameters must be finite".to_string(),
            ));
        }

        Ok(Self {
            arch: opt_string(obj, "arch")?.unwrap_or_else(|| "pfrt_apex_v2".to_string()),
            base_model_id: opt_string(obj, "base_model_id")?
                .unwrap_or_else(|| "Nanbeige/Nanbeige4.3-3B".to_string()),
            hidden_size,
            intermediate_size,
            num_hidden_layers,
            num_attention_heads,
            num_key_value_heads,
            head_dim,
            vocab_size,
            hot_vocab_size,
            max_position_embeddings: opt_usize(obj, "max_position_embeddings")?.unwrap_or(524288),
            rope_theta,
            num_loops_base: opt_usize(obj, "num_loops_base")?.unwrap_or(2),
            max_loops: opt_usize(obj, "max_loops")?.unwrap_or(16),
            arloop_window: opt_usize(obj, "arloop_window")?.unwrap_or(4),
            sccbb_n_atoms: opt_usize(obj, "sccbb_n_atoms")?.unwrap_or(20),
            atlas_dim: opt_usize(obj, "atlas_dim")?.unwrap_or(512),
            boundary_guard_int4: opt_bool(obj, "boundary_guard_int4")?.unwrap_or(false),
            ft_lmh_entropy_threshold,
            residual_kv_bits: opt_usize(obj, "residual_kv_bits")?.unwrap_or(2),
            tie_word_embeddings: opt_bool(obj, "tie_word_embeddings")?.unwrap_or(false),
            enable_dtr_1pct: opt_bool(obj, "enable_dtr_1pct")?.unwrap_or(true),
            dtr_salient_fraction,
            enable_xhc_flash: opt_bool(obj, "enable_xhc_flash")?.unwrap_or(true),
            xhc_n_streams: opt_usize(obj, "xhc_n_streams")?.unwrap_or(16),
            xhc_k_active: opt_usize(obj, "xhc_k_active")?.unwrap_or(4),
            enable_infiloop_anchor: opt_bool(obj, "enable_infiloop_anchor")?.unwrap_or(true),
            infiloop_anchor_beta,
            enable_l_prm: opt_bool(obj, "enable_l_prm")?.unwrap_or(true),
            l_prm_hidden: opt_usize(obj, "l_prm_hidden")?.unwrap_or(160),
        })
    }
}

/// Descriptor for a single tensor inside the `.pfrt` v2 payload section.
#[derive(Clone, Debug, PartialEq)]
pub struct TensorDescV2 {
    pub name: String,
    pub dtype: PfrtV2Dtype,
    pub shape: Vec<usize>,
    /// Byte offset relative to the 64-byte-aligned start of the tensor payload section.
    pub offset: usize,
    pub nbytes: usize,
    /// Optional tensor-wide scale (meaningful for `I2_S`; `1.0` default).
    pub scale: f32,
    /// Quantization group size (`128` for `BITCOS`, `256` or `min(256, cols)` for `Q4_G256`/`Q6_G256`).
    pub group_size: usize,
    /// Optional free-form JSON metadata (e.g. `{"nnz": 31000}`).
    pub meta: Option<mini_json::JsonValue>,
}

impl TensorDescV2 {
    fn to_json_string(&self) -> Result<String, PfrtV2Error> {
        if !self.scale.is_finite() {
            return Err(PfrtV2Error(format!(
                "tensor '{}' has non-finite scale: {}",
                self.name, self.scale
            )));
        }
        let mut shape_str = String::from("[");
        for (idx, d) in self.shape.iter().enumerate() {
            if idx > 0 {
                shape_str.push(',');
            }
            shape_str.push_str(&d.to_string());
        }
        shape_str.push(']');

        let meta_str = match &self.meta {
            Some(m) => format!(",\"meta\":{}", m.to_json_string()),
            None => String::new(),
        };

        Ok(format!(
            "{{\"name\":\"{}\",\"dtype\":\"{}\",\"shape\":{},\"offset\":{},\"nbytes\":{},\"scale\":{:?},\"group_size\":{}{}}}",
            mini_json::escape_string(&self.name),
            self.dtype.as_str(),
            shape_str,
            self.offset,
            self.nbytes,
            self.scale,
            self.group_size,
            meta_str
        ))
    }

    fn from_json(val: &mini_json::JsonValue) -> Result<Self, PfrtV2Error> {
        let obj = val
            .as_object()
            .ok_or_else(|| PfrtV2Error("tensor descriptor must be a JSON object".to_string()))?;
        let name = req_string(obj, "name")?;
        if name.is_empty() {
            return Err(PfrtV2Error("tensor 'name' must be non-empty".to_string()));
        }
        let dtype_str = req_string(obj, "dtype")?;
        let dtype = PfrtV2Dtype::parse(&dtype_str)?;

        let shape_val = find_key(obj, "shape")
            .ok_or_else(|| PfrtV2Error(format!("tensor '{}' missing 'shape'", name)))?;
        let shape_arr = shape_val
            .as_array()
            .ok_or_else(|| PfrtV2Error(format!("tensor '{}' 'shape' must be an array", name)))?;
        if shape_arr.len() > PFRT_MAX_TENSOR_DIMS {
            return Err(PfrtV2Error(format!(
                "tensor '{}' shape rank {} exceeds max supported rank {}",
                name,
                shape_arr.len(),
                PFRT_MAX_TENSOR_DIMS
            )));
        }
        let mut shape = Vec::with_capacity(shape_arr.len());
        for elem in shape_arr {
            let d = elem.as_usize().ok_or_else(|| {
                PfrtV2Error(format!(
                    "tensor '{}' shape contains non-integer dimension",
                    name
                ))
            })?;
            shape.push(d);
        }

        let offset = req_usize(obj, "offset")?;
        let nbytes = req_usize(obj, "nbytes")?;
        let scale = match find_key(obj, "scale") {
            None | Some(mini_json::JsonValue::Null) => 1.0f32,
            Some(v) => v.as_f32().ok_or_else(|| {
                PfrtV2Error(format!("tensor '{}' 'scale' must be a finite number", name))
            })?,
        };
        if !scale.is_finite() {
            return Err(PfrtV2Error(format!(
                "tensor '{}' scale must be finite",
                name
            )));
        }

        let raw_gs = opt_usize(obj, "group_size")?.unwrap_or(0);
        let group_size = dtype.effective_group_size(&shape, raw_gs);
        let meta = find_key(obj, "meta").cloned();

        dtype.validate_nbytes(&shape, group_size, nbytes)?;

        Ok(Self {
            name,
            dtype,
            shape,
            offset,
            nbytes,
            scale,
            group_size,
            meta,
        })
    }
}

/// Parsed `.pfrt` v2 header metadata.
#[derive(Clone, Debug)]
pub struct PfrtV2Header {
    pub format_version: usize,
    pub arch: String,
    pub config: ApexConfig,
    pub tensors: Vec<TensorDescV2>,
    pub raw_json: String,
}

/// Loaded `.pfrt` v2 checkpoint in memory with verified 64-byte alignment and O(1) tensor lookup.
#[derive(Clone, Debug)]
pub struct PfrtV2File {
    pub format_version: usize,
    pub arch: String,
    pub config: ApexConfig,
    pub tensors: Vec<TensorDescV2>,
    /// File byte offset where the tensor payload section starts (verified multiple of 64).
    pub payload_start: usize,
    index: HashMap<String, usize>,
    payload: Vec<u8>,
}

impl PfrtV2File {
    /// Load and validate a `.pfrt` v2 checkpoint from disk.
    pub fn load<P: AsRef<Path>>(path: P) -> Result<Self, PfrtV2Error> {
        let mut file = File::open(path)?;
        let mut bytes = Vec::new();
        file.read_to_end(&mut bytes)?;
        Self::from_bytes(&bytes)
    }

    /// Parse only the header and compute the 64-byte-aligned `payload_start` without reading payloads.
    pub fn read_header_only<P: AsRef<Path>>(path: P) -> Result<(PfrtV2Header, usize), PfrtV2Error> {
        let mut file = File::open(path)?;
        let mut prefix = [0u8; PFRT_V2_PREFIX_LEN];
        file.read_exact(&mut prefix)?;
        if &prefix[0..8] != PFRT_V2_MAGIC {
            return Err(PfrtV2Error(format!(
                "invalid .pfrt v2 magic: expected {:?}, got {:?}",
                PFRT_V2_MAGIC,
                &prefix[0..8]
            )));
        }
        let header_len_u64 = u64::from_le_bytes([
            prefix[8], prefix[9], prefix[10], prefix[11], prefix[12], prefix[13], prefix[14],
            prefix[15],
        ]);
        let header_len = usize::try_from(header_len_u64)
            .map_err(|_| PfrtV2Error("header JSON length overflows usize".to_string()))?;
        if header_len == 0 {
            return Err(PfrtV2Error("header JSON length must be positive".to_string()));
        }
        if header_len > PFRT_MAX_HEADER_BYTES {
            return Err(PfrtV2Error(format!(
                "header JSON length {} exceeds safety cap {} bytes",
                header_len, PFRT_MAX_HEADER_BYTES
            )));
        }
        let header_end = PFRT_V2_PREFIX_LEN
            .checked_add(header_len)
            .ok_or_else(|| PfrtV2Error("header length overflow".to_string()))?;
        let payload_start = checked_align_up_64(header_end)
            .ok_or_else(|| PfrtV2Error("payload_start alignment overflow".to_string()))?;
        let file_len = file.metadata()?.len();
        if (payload_start as u64) > file_len {
            return Err(PfrtV2Error(format!(
                "truncated .pfrt v2 file: header+padding requires {} bytes, file has {}",
                payload_start, file_len
            )));
        }

        let mut header_buf = vec![0u8; header_len];
        file.read_exact(&mut header_buf)?;
        let raw_json = String::from_utf8(header_buf)
            .map_err(|e| PfrtV2Error(format!("header JSON is not valid UTF-8: {}", e)))?;

        let pad_len = payload_start - header_end;
        if pad_len > 0 {
            let mut pad_buf = vec![0u8; pad_len];
            file.read_exact(&mut pad_buf)?;
            verify_zero_padding(&pad_buf)?;
        }

        let header = parse_header_json(raw_json)?;
        Ok((header, payload_start))
    }

    /// Parse and validate a `.pfrt` v2 binary buffer in memory.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, PfrtV2Error> {
        if bytes.len() < PFRT_V2_PREFIX_LEN {
            return Err(PfrtV2Error(format!(
                "file too small ({} bytes) for .pfrt v2 16-byte preamble",
                bytes.len()
            )));
        }
        if &bytes[0..8] != PFRT_V2_MAGIC {
            return Err(PfrtV2Error(format!(
                "invalid .pfrt v2 magic: expected {:?}, got {:?}",
                PFRT_V2_MAGIC,
                &bytes[0..8]
            )));
        }

        let header_len_u64 = u64::from_le_bytes([
            bytes[8], bytes[9], bytes[10], bytes[11], bytes[12], bytes[13], bytes[14], bytes[15],
        ]);
        let header_len = usize::try_from(header_len_u64)
            .map_err(|_| PfrtV2Error("header JSON length overflows usize".to_string()))?;
        if header_len == 0 {
            return Err(PfrtV2Error("header JSON length must be positive".to_string()));
        }
        if header_len > PFRT_MAX_HEADER_BYTES {
            return Err(PfrtV2Error(format!(
                "header JSON length {} exceeds safety cap {} bytes",
                header_len, PFRT_MAX_HEADER_BYTES
            )));
        }
        let header_end = PFRT_V2_PREFIX_LEN
            .checked_add(header_len)
            .ok_or_else(|| PfrtV2Error("header length overflow".to_string()))?;
        let payload_start = checked_align_up_64(header_end)
            .ok_or_else(|| PfrtV2Error("payload_start alignment overflow".to_string()))?;

        if payload_start > bytes.len() {
            return Err(PfrtV2Error(format!(
                "truncated .pfrt v2 file: header+padding requires {} bytes, file has {}",
                payload_start,
                bytes.len()
            )));
        }

        verify_zero_padding(&bytes[header_end..payload_start])?;

        let raw_json = std::str::from_utf8(&bytes[PFRT_V2_PREFIX_LEN..header_end])
            .map_err(|e| PfrtV2Error(format!("header JSON is not valid UTF-8: {}", e)))?
            .to_string();
        let header = parse_header_json(raw_json)?;

        let payload = bytes[payload_start..].to_vec();
        let mut index = HashMap::with_capacity(header.tensors.len());
        for (i, desc) in header.tensors.iter().enumerate() {
            let end = desc
                .offset
                .checked_add(desc.nbytes)
                .ok_or_else(|| PfrtV2Error(format!("tensor '{}' offset overflow", desc.name)))?;
            if end > payload.len() {
                return Err(PfrtV2Error(format!(
                    "tensor '{}' range [{}..{}] exceeds payload length {}",
                    desc.name,
                    desc.offset,
                    end,
                    payload.len()
                )));
            }
            if desc.dtype == PfrtV2Dtype::Bitcos {
                validate_bitcos_payload(&desc.name, &desc.shape, &payload[desc.offset..end])?;
            }
            if index.insert(desc.name.clone(), i).is_some() {
                return Err(PfrtV2Error(format!(
                    "duplicate tensor name '{}' in .pfrt v2 header",
                    desc.name
                )));
            }
        }

        Ok(Self {
            format_version: header.format_version,
            arch: header.arch,
            config: header.config,
            tensors: header.tensors,
            payload_start,
            index,
            payload,
        })
    }

    /// Verify 64-byte alignment of `payload_start` and (when `require_per_tensor` is true)
    /// every tensor's absolute and relative offset.
    pub fn verify_64_byte_alignment(&self, require_per_tensor: bool) -> Result<(), PfrtV2Error> {
        if self.payload_start % PFRT_ALIGN != 0 {
            return Err(PfrtV2Error(format!(
                "payload_start {} is not 64-byte aligned",
                self.payload_start
            )));
        }
        if require_per_tensor {
            for t in &self.tensors {
                let abs_off = self.payload_start.checked_add(t.offset).ok_or_else(|| {
                    PfrtV2Error(format!("tensor '{}' absolute offset overflow", t.name))
                })?;
                if t.offset % PFRT_ALIGN != 0 || abs_off % PFRT_ALIGN != 0 {
                    return Err(PfrtV2Error(format!(
                        "tensor '{}' offset {} (abs {}) is not 64-byte aligned",
                        t.name, t.offset, abs_off
                    )));
                }
            }
        }
        Ok(())
    }

    /// Lookup descriptor by tensor name.
    pub fn get_desc(&self, name: &str) -> Option<&TensorDescV2> {
        self.index.get(name).map(|&i| &self.tensors[i])
    }

    /// Return all tensor names in header order.
    pub fn tensor_names(&self) -> Vec<&str> {
        self.tensors.iter().map(|t| t.name.as_str()).collect()
    }

    fn slice_for_desc(&self, desc: &TensorDescV2) -> Result<&[u8], PfrtV2Error> {
        let end = desc
            .offset
            .checked_add(desc.nbytes)
            .ok_or_else(|| PfrtV2Error(format!("tensor '{}' offset overflow", desc.name)))?;
        self.payload.get(desc.offset..end).ok_or_else(|| {
            PfrtV2Error(format!(
                "tensor '{}' range [{}..{}] out of payload bounds {}",
                desc.name,
                desc.offset,
                end,
                self.payload.len()
            ))
        })
    }

    /// Borrow raw payload bytes for `name`.
    pub fn get_raw_bytes(&self, name: &str) -> Result<&[u8], PfrtV2Error> {
        let desc = self
            .get_desc(name)
            .ok_or_else(|| PfrtV2Error(format!("tensor '{}' not found", name)))?;
        self.slice_for_desc(desc)
    }

    /// Decode an `"F32"` tensor into a `Vec<f32>` (little-endian).
    pub fn get_f32(&self, name: &str) -> Result<Vec<f32>, PfrtV2Error> {
        let desc = self.require_dtype(name, PfrtV2Dtype::F32)?;
        let raw = self.slice_for_desc(desc)?;
        let mut out = Vec::with_capacity(raw.len() / 4);
        for chunk in raw.chunks_exact(4) {
            out.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
        }
        Ok(out)
    }

    /// Extract raw parts `(packed_bytes, rows, cols)` of a `"BITCOS"` tensor for `PackedBitcos::from_raw_bytes`.
    pub fn get_bitcos_parts(&self, name: &str) -> Result<(Vec<u8>, usize, usize), PfrtV2Error> {
        let desc = self.require_dtype(name, PfrtV2Dtype::Bitcos)?;
        let raw = self.slice_for_desc(desc)?.to_vec();
        Ok((raw, desc.shape[0], desc.shape[1]))
    }

    /// Extract raw parts `(packed_bytes, rows, cols, scale)` of an `"I2_S"` tensor for `PackedI2S::from_raw_bytes`.
    pub fn get_i2s_parts(&self, name: &str) -> Result<(Vec<u8>, usize, usize, f32), PfrtV2Error> {
        let desc = self.require_dtype(name, PfrtV2Dtype::I2S)?;
        let raw = self.slice_for_desc(desc)?.to_vec();
        Ok((raw, desc.shape[0], desc.shape[1], desc.scale))
    }

    /// Extract raw parts `(packed_bytes, n_atoms, dim)` of a `"BIT1"` `SC-CBB` tensor.
    pub fn get_bit1_parts(&self, name: &str) -> Result<(Vec<u8>, usize, usize), PfrtV2Error> {
        let desc = self.require_dtype(name, PfrtV2Dtype::Bit1)?;
        let (n_atoms, dim) = if desc.shape.len() == 2 {
            (desc.shape[0], desc.shape[1])
        } else {
            (1, desc.shape[0])
        };
        let raw = self.slice_for_desc(desc)?.to_vec();
        Ok((raw, n_atoms, dim))
    }

    /// Extract raw parts `(packed_bytes, rows, cols, group_size)` of a `"Q4_G256"` tensor.
    pub fn get_q4_g256_parts(
        &self,
        name: &str,
    ) -> Result<(Vec<u8>, usize, usize, usize), PfrtV2Error> {
        let desc = self.require_dtype(name, PfrtV2Dtype::Q4G256)?;
        let raw = self.slice_for_desc(desc)?.to_vec();
        Ok((raw, desc.shape[0], desc.shape[1], desc.group_size))
    }

    /// Extract raw parts `(packed_bytes, rows, cols, group_size)` of a `"Q6_G256"` tensor.
    pub fn get_q6_g256_parts(
        &self,
        name: &str,
    ) -> Result<(Vec<u8>, usize, usize, usize), PfrtV2Error> {
        let desc = self.require_dtype(name, PfrtV2Dtype::Q6G256)?;
        let raw = self.slice_for_desc(desc)?.to_vec();
        Ok((raw, desc.shape[0], desc.shape[1], desc.group_size))
    }

    fn require_dtype(
        &self,
        name: &str,
        expected: PfrtV2Dtype,
    ) -> Result<&TensorDescV2, PfrtV2Error> {
        let desc = self
            .get_desc(name)
            .ok_or_else(|| PfrtV2Error(format!("tensor '{}' not found", name)))?;
        if desc.dtype != expected {
            return Err(PfrtV2Error(format!(
                "tensor '{}' has dtype {}, expected {}",
                name,
                desc.dtype.as_str(),
                expected.as_str()
            )));
        }
        Ok(desc)
    }
}

struct PendingTensorV2 {
    name: String,
    dtype: PfrtV2Dtype,
    shape: Vec<usize>,
    scale: f32,
    group_size: usize,
    meta: Option<mini_json::JsonValue>,
    data: Vec<u8>,
}

/// Builder & serializer for `.pfrt` v2 binary checkpoints with strict 64-byte alignment.
pub struct PfrtV2Writer {
    config: ApexConfig,
    entries: Vec<PendingTensorV2>,
    names: HashMap<String, ()>,
}

impl PfrtV2Writer {
    /// Create a new `.pfrt` v2 writer for the given `ApexConfig`.
    pub fn new(config: ApexConfig) -> Self {
        Self {
            config,
            entries: Vec::new(),
            names: HashMap::new(),
        }
    }

    /// Add an `"F32"` tensor (little-endian IEEE-754 bytes).
    pub fn add_f32(
        &mut self,
        name: impl Into<String>,
        shape: Vec<usize>,
        values: &[f32],
    ) -> Result<(), PfrtV2Error> {
        let mut bytes = Vec::with_capacity(values.len() * 4);
        for &v in values {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        self.add_raw(name, PfrtV2Dtype::F32, shape, 1.0, 0, None, bytes)
    }

    /// Add a pre-packed `"BITCOS"` tensor (`row_offsets + row_scales + row_stream`).
    pub fn add_bitcos(
        &mut self,
        name: impl Into<String>,
        rows: usize,
        cols: usize,
        scale: f32,
        nnz: Option<usize>,
        packed: &[u8],
    ) -> Result<(), PfrtV2Error> {
        let meta = nnz.map(|n| {
            mini_json::JsonValue::Object(vec![("nnz".to_string(), mini_json::JsonValue::Int(n as i64))])
        });
        self.add_raw(
            name,
            PfrtV2Dtype::Bitcos,
            vec![rows, cols],
            scale,
            128,
            meta,
            packed.to_vec(),
        )
    }

    /// Add a pre-packed `"I2_S"` 128-weight interleaved 2-bit ternary tensor.
    pub fn add_i2s(
        &mut self,
        name: impl Into<String>,
        rows: usize,
        cols: usize,
        scale: f32,
        packed: &[u8],
    ) -> Result<(), PfrtV2Error> {
        self.add_raw(
            name,
            PfrtV2Dtype::I2S,
            vec![rows, cols],
            scale,
            128,
            None,
            packed.to_vec(),
        )
    }

    /// Add a pre-packed `"I2_S"` tensor with optional v2.5 metadata (`pure_trits`, `logical_shape`),
    /// matching Python `export_pfrt_v2.py` DTR-1% `dtr_q2` wire encoding bit-for-bit.
    pub fn add_i2s_with_meta(
        &mut self,
        name: impl Into<String>,
        rows: usize,
        cols: usize,
        scale: f32,
        packed: &[u8],
        pure_trits: bool,
        logical_shape: Option<[usize; 2]>,
    ) -> Result<(), PfrtV2Error> {
        let mut meta_entries = Vec::new();
        if pure_trits {
            meta_entries.push(("pure_trits".to_string(), mini_json::JsonValue::Bool(true)));
        }
        if let Some([lr, lc]) = logical_shape {
            meta_entries.push((
                "logical_shape".to_string(),
                mini_json::JsonValue::Array(vec![
                    mini_json::JsonValue::Int(lr as i64),
                    mini_json::JsonValue::Int(lc as i64),
                ]),
            ));
        }
        let meta = if meta_entries.is_empty() {
            None
        } else {
            Some(mini_json::JsonValue::Object(meta_entries))
        };
        self.add_raw(
            name,
            PfrtV2Dtype::I2S,
            vec![rows, cols],
            scale,
            128,
            meta,
            packed.to_vec(),
        )
    }

    /// Add a pre-packed `"BIT1"` `SC-CBB` sign basis tensor (`n_atoms x dim`).
    pub fn add_bit1(
        &mut self,
        name: impl Into<String>,
        n_atoms: usize,
        dim: usize,
        packed: &[u8],
    ) -> Result<(), PfrtV2Error> {
        self.add_raw(
            name,
            PfrtV2Dtype::Bit1,
            vec![n_atoms, dim],
            1.0,
            0,
            None,
            packed.to_vec(),
        )
    }

    /// Add a pre-packed `"Q4_G256"` symmetric INT4 tensor.
    pub fn add_q4_g256(
        &mut self,
        name: impl Into<String>,
        rows: usize,
        cols: usize,
        group_size: usize,
        packed: &[u8],
    ) -> Result<(), PfrtV2Error> {
        self.add_raw(
            name,
            PfrtV2Dtype::Q4G256,
            vec![rows, cols],
            1.0,
            group_size,
            None,
            packed.to_vec(),
        )
    }

    /// Add a pre-packed `"Q6_G256"` symmetric INT6 tensor (6.125 bpw disk format).
    pub fn add_q6_g256(
        &mut self,
        name: impl Into<String>,
        rows: usize,
        cols: usize,
        group_size: usize,
        packed: &[u8],
    ) -> Result<(), PfrtV2Error> {
        self.add_raw(
            name,
            PfrtV2Dtype::Q6G256,
            vec![rows, cols],
            1.0,
            group_size,
            None,
            packed.to_vec(),
        )
    }

    /// Add any validated raw tensor payload.
    pub fn add_raw(
        &mut self,
        name: impl Into<String>,
        dtype: PfrtV2Dtype,
        shape: Vec<usize>,
        scale: f32,
        group_size: usize,
        meta: Option<mini_json::JsonValue>,
        data: Vec<u8>,
    ) -> Result<(), PfrtV2Error> {
        let name = name.into();
        if self.names.contains_key(&name) {
            return Err(PfrtV2Error(format!("duplicate tensor name '{}'", name)));
        }
        if !scale.is_finite() {
            return Err(PfrtV2Error(format!(
                "tensor '{}' scale must be finite, got {}",
                name, scale
            )));
        }
        let eff_gs = dtype.effective_group_size(&shape, group_size);
        dtype.validate_nbytes(&shape, eff_gs, data.len())?;

        self.names.insert(name.clone(), ());
        self.entries.push(PendingTensorV2 {
            name,
            dtype,
            shape,
            scale,
            group_size: eff_gs,
            meta,
            data,
        });
        Ok(())
    }

    /// Serialize the full `.pfrt` v2 binary into a `Vec<u8>`.
    pub fn to_bytes(&self) -> Result<Vec<u8>, PfrtV2Error> {
        let mut descs = Vec::with_capacity(self.entries.len());
        let mut cursor = 0usize;
        for entry in &self.entries {
            let offset = checked_align_up_64(cursor)
                .ok_or_else(|| PfrtV2Error("tensor offset alignment overflow".to_string()))?;
            let nbytes = entry.data.len();
            descs.push(TensorDescV2 {
                name: entry.name.clone(),
                dtype: entry.dtype,
                shape: entry.shape.clone(),
                offset,
                nbytes,
                scale: entry.scale,
                group_size: entry.group_size,
                meta: entry.meta.clone(),
            });
            cursor = offset
                .checked_add(nbytes)
                .ok_or_else(|| PfrtV2Error("payload size overflow".to_string()))?;
        }
        let payload_total = checked_align_up_64(cursor)
            .ok_or_else(|| PfrtV2Error("payload_total alignment overflow".to_string()))?;

        let mut header_json = String::new();
        header_json.push_str("{\"format_version\":2,\"arch\":\"");
        header_json.push_str(&mini_json::escape_string(&self.config.arch));
        header_json.push_str("\",\"config\":");
        header_json.push_str(&self.config.to_json_string());
        header_json.push_str(",\"tensors\":[");
        for (i, d) in descs.iter().enumerate() {
            if i > 0 {
                header_json.push(',');
            }
            header_json.push_str(&d.to_json_string()?);
        }
        header_json.push_str("]}");

        let header_bytes = header_json.as_bytes();
        let header_len_u64 = header_bytes.len() as u64;
        let header_end = PFRT_V2_PREFIX_LEN
            .checked_add(header_bytes.len())
            .ok_or_else(|| PfrtV2Error("header_end overflow".to_string()))?;
        let payload_start = checked_align_up_64(header_end)
            .ok_or_else(|| PfrtV2Error("payload_start alignment overflow".to_string()))?;
        let total_size = payload_start
            .checked_add(payload_total)
            .ok_or_else(|| PfrtV2Error("file size overflow".to_string()))?;

        let mut out = Vec::with_capacity(total_size);
        out.extend_from_slice(PFRT_V2_MAGIC);
        out.extend_from_slice(&header_len_u64.to_le_bytes());
        out.extend_from_slice(header_bytes);
        out.resize(payload_start, 0u8);
        debug_assert_eq!(out.len() % PFRT_ALIGN, 0);

        for (desc, entry) in descs.iter().zip(self.entries.iter()) {
            let target = payload_start + desc.offset;
            out.resize(target, 0u8);
            debug_assert_eq!(out.len() % PFRT_ALIGN, 0);
            out.extend_from_slice(&entry.data);
        }
        out.resize(total_size, 0u8);
        Ok(out)
    }

    /// Write the serialized `.pfrt` v2 checkpoint to `path`.
    pub fn save<P: AsRef<Path>>(&self, path: P) -> Result<(), PfrtV2Error> {
        let bytes = self.to_bytes()?;
        let file = File::create(path)?;
        let mut writer = BufWriter::new(file);
        writer.write_all(&bytes)?;
        writer.flush()?;
        Ok(())
    }
}

fn verify_zero_padding(pad: &[u8]) -> Result<(), PfrtV2Error> {
    for (i, &b) in pad.iter().enumerate() {
        if b != 0 {
            return Err(PfrtV2Error(format!(
                "non-zero padding byte 0x{:02x} at padding offset {}",
                b, i
            )));
        }
    }
    Ok(())
}

/// Validate internal `BITCOS` row-offset table monotonicity, row byte span bounds,
/// and finite per-row scales so malformed payloads never trigger OOB reads in SIMD kernels.
fn validate_bitcos_payload(
    name: &str,
    shape: &[usize],
    raw: &[u8],
) -> Result<(), PfrtV2Error> {
    if shape.len() != 2 {
        return Err(PfrtV2Error(format!(
            "BITCOS tensor '{}' must be 2D, got {:?}",
            name, shape
        )));
    }
    let rows = shape[0];
    let cols = shape[1];
    let blocks_per_row = cols / 128;
    let offsets_bytes = rows
        .checked_add(1)
        .and_then(|v| v.checked_mul(8))
        .ok_or_else(|| PfrtV2Error(format!("BITCOS '{}' row_offsets overflow", name)))?;
    let scales_bytes = rows
        .checked_mul(4)
        .ok_or_else(|| PfrtV2Error(format!("BITCOS '{}' row_scales overflow", name)))?;
    let stream_start = offsets_bytes
        .checked_add(scales_bytes)
        .ok_or_else(|| PfrtV2Error(format!("BITCOS '{}' stream_start overflow", name)))?;
    if stream_start > raw.len() {
        return Err(PfrtV2Error(format!(
            "BITCOS '{}' truncated before row stream ({} > {})",
            name,
            stream_start,
            raw.len()
        )));
    }
    let stream_len = (raw.len() - stream_start) as u64;
    let min_row_bytes = (blocks_per_row as u64)
        .checked_mul(16)
        .ok_or_else(|| PfrtV2Error(format!("BITCOS '{}' min_row_bytes overflow", name)))?;
    let max_row_bytes = (blocks_per_row as u64)
        .checked_mul(32)
        .ok_or_else(|| PfrtV2Error(format!("BITCOS '{}' max_row_bytes overflow", name)))?;

    let mut prev_off = u64::from_le_bytes([
        raw[0], raw[1], raw[2], raw[3], raw[4], raw[5], raw[6], raw[7],
    ]);
    if prev_off != 0 {
        return Err(PfrtV2Error(format!(
            "BITCOS '{}' row_offsets[0] must be 0, got {}",
            name, prev_off
        )));
    }
    for r in 0..rows {
        let p = (r + 1) * 8;
        let next_off = u64::from_le_bytes([
            raw[p],
            raw[p + 1],
            raw[p + 2],
            raw[p + 3],
            raw[p + 4],
            raw[p + 5],
            raw[p + 6],
            raw[p + 7],
        ]);
        if next_off < prev_off || next_off > stream_len {
            return Err(PfrtV2Error(format!(
                "BITCOS '{}' invalid row_offsets[{}]={} (prev={}, stream_len={})",
                name,
                r + 1,
                next_off,
                prev_off,
                stream_len
            )));
        }
        let span = next_off - prev_off;
        if span < min_row_bytes || span > max_row_bytes {
            return Err(PfrtV2Error(format!(
                "BITCOS '{}' row {} byte span {} outside [{}..={}]",
                name, r, span, min_row_bytes, max_row_bytes
            )));
        }
        prev_off = next_off;

        let sp = offsets_bytes + r * 4;
        let sc = f32::from_le_bytes([raw[sp], raw[sp + 1], raw[sp + 2], raw[sp + 3]]);
        if !sc.is_finite() {
            return Err(PfrtV2Error(format!(
                "BITCOS '{}' row {} scale is non-finite",
                name, r
            )));
        }
    }
    Ok(())
}

fn parse_header_json(raw_json: String) -> Result<PfrtV2Header, PfrtV2Error> {
    let root = mini_json::parse(&raw_json)
        .map_err(|e| PfrtV2Error(format!("header JSON parse error: {}", e)))?;
    let obj = root
        .as_object()
        .ok_or_else(|| PfrtV2Error("header JSON root must be an object".to_string()))?;

    let format_version = opt_usize(obj, "format_version")?.unwrap_or(2);
    if format_version != 2 {
        return Err(PfrtV2Error(format!(
            "unsupported .pfrt format_version: expected 2, got {}",
            format_version
        )));
    }

    let cfg_val = find_key(obj, "config")
        .ok_or_else(|| PfrtV2Error("header JSON missing 'config' object".to_string()))?;
    let config = ApexConfig::from_json(cfg_val)?;

    let arch = opt_string(obj, "arch")?.unwrap_or_else(|| config.arch.clone());

    let tensors_val = find_key(obj, "tensors")
        .ok_or_else(|| PfrtV2Error("header JSON missing 'tensors' array".to_string()))?;
    let tensors_arr = tensors_val
        .as_array()
        .ok_or_else(|| PfrtV2Error("'tensors' must be a JSON array".to_string()))?;

    let mut tensors = Vec::with_capacity(tensors_arr.len());
    for item in tensors_arr {
        tensors.push(TensorDescV2::from_json(item)?);
    }

    Ok(PfrtV2Header {
        format_version,
        arch,
        config,
        tensors,
        raw_json,
    })
}

fn find_key<'a>(
    obj: &'a [(String, mini_json::JsonValue)],
    key: &str,
) -> Option<&'a mini_json::JsonValue> {
    for (k, v) in obj {
        if k == key {
            return Some(v);
        }
    }
    None
}

fn req_usize(obj: &[(String, mini_json::JsonValue)], key: &str) -> Result<usize, PfrtV2Error> {
    let val = find_key(obj, key)
        .ok_or_else(|| PfrtV2Error(format!("missing required integer field '{}'", key)))?;
    val.as_usize()
        .ok_or_else(|| PfrtV2Error(format!("field '{}' must be a non-negative integer", key)))
}

fn opt_usize(
    obj: &[(String, mini_json::JsonValue)],
    key: &str,
) -> Result<Option<usize>, PfrtV2Error> {
    match find_key(obj, key) {
        None | Some(mini_json::JsonValue::Null) => Ok(None),
        Some(v) => v
            .as_usize()
            .map(Some)
            .ok_or_else(|| PfrtV2Error(format!("field '{}' must be a non-negative integer", key))),
    }
}

fn req_string(obj: &[(String, mini_json::JsonValue)], key: &str) -> Result<String, PfrtV2Error> {
    let val = find_key(obj, key)
        .ok_or_else(|| PfrtV2Error(format!("missing required string field '{}'", key)))?;
    match val.as_str() {
        Some(s) => Ok(s.to_string()),
        None => Err(PfrtV2Error(format!("field '{}' must be a string", key))),
    }
}

fn opt_string(
    obj: &[(String, mini_json::JsonValue)],
    key: &str,
) -> Result<Option<String>, PfrtV2Error> {
    match find_key(obj, key) {
        None | Some(mini_json::JsonValue::Null) => Ok(None),
        Some(v) => match v.as_str() {
            Some(s) => Ok(Some(s.to_string())),
            None => Err(PfrtV2Error(format!("field '{}' must be a string", key))),
        },
    }
}

fn opt_bool(obj: &[(String, mini_json::JsonValue)], key: &str) -> Result<Option<bool>, PfrtV2Error> {
    match find_key(obj, key) {
        None | Some(mini_json::JsonValue::Null) => Ok(None),
        Some(mini_json::JsonValue::Bool(b)) => Ok(Some(*b)),
        Some(_) => Err(PfrtV2Error(format!("field '{}' must be a boolean", key))),
    }
}

fn opt_f32(obj: &[(String, mini_json::JsonValue)], key: &str) -> Result<Option<f32>, PfrtV2Error> {
    match find_key(obj, key) {
        None | Some(mini_json::JsonValue::Null) => Ok(None),
        Some(v) => v
            .as_f32()
            .map(Some)
            .ok_or_else(|| PfrtV2Error(format!("field '{}' must be a finite number", key))),
    }
}

fn opt_f64(obj: &[(String, mini_json::JsonValue)], key: &str) -> Result<Option<f64>, PfrtV2Error> {
    match find_key(obj, key) {
        None | Some(mini_json::JsonValue::Null) => Ok(None),
        Some(v) => v
            .as_f64()
            .map(Some)
            .ok_or_else(|| PfrtV2Error(format!("field '{}' must be a finite number", key))),
    }
}

/// Minimal zero-dependency RFC 8259 JSON parser & serializer (`rustc 1.63` compatible).
pub mod mini_json {
    #[derive(Clone, Debug, PartialEq)]
    pub enum JsonValue {
        Null,
        Bool(bool),
        Int(i64),
        Float(f64),
        String(String),
        Array(Vec<JsonValue>),
        Object(Vec<(String, JsonValue)>),
    }

    impl JsonValue {
        pub fn as_object(&self) -> Option<&[(String, JsonValue)]> {
            match self {
                JsonValue::Object(entries) => Some(entries),
                _ => None,
            }
        }

        pub fn as_array(&self) -> Option<&[JsonValue]> {
            match self {
                JsonValue::Array(items) => Some(items),
                _ => None,
            }
        }

        pub fn as_str(&self) -> Option<&str> {
            match self {
                JsonValue::String(s) => Some(s.as_str()),
                _ => None,
            }
        }

        pub fn as_usize(&self) -> Option<usize> {
            match *self {
                JsonValue::Int(v) if v >= 0 => usize::try_from(v).ok(),
                JsonValue::Float(v)
                    if v >= 0.0
                        && v.is_finite()
                        && v.fract() == 0.0
                        && v < 9_007_199_254_740_992.0 =>
                {
                    usize::try_from(v as u64).ok()
                }
                _ => None,
            }
        }

        pub fn as_f32(&self) -> Option<f32> {
            match *self {
                JsonValue::Int(v) => {
                    let f = v as f32;
                    if f.is_finite() {
                        Some(f)
                    } else {
                        None
                    }
                }
                JsonValue::Float(v) if v.is_finite() => {
                    let f = v as f32;
                    if f.is_finite() {
                        Some(f)
                    } else {
                        None
                    }
                }
                _ => None,
            }
        }

        pub fn as_f64(&self) -> Option<f64> {
            match *self {
                JsonValue::Int(v) => Some(v as f64),
                JsonValue::Float(v) if v.is_finite() => Some(v),
                _ => None,
            }
        }

        pub fn to_json_string(&self) -> String {
            match self {
                JsonValue::Null => "null".to_string(),
                JsonValue::Bool(true) => "true".to_string(),
                JsonValue::Bool(false) => "false".to_string(),
                JsonValue::Int(v) => v.to_string(),
                JsonValue::Float(v) => format!("{:?}", v),
                JsonValue::String(s) => format!("\"{}\"", escape_string(s)),
                JsonValue::Array(arr) => {
                    let mut out = String::from("[");
                    for (i, item) in arr.iter().enumerate() {
                        if i > 0 {
                            out.push(',');
                        }
                        out.push_str(&item.to_json_string());
                    }
                    out.push(']');
                    out
                }
                JsonValue::Object(entries) => {
                    let mut out = String::from("{");
                    for (i, (k, v)) in entries.iter().enumerate() {
                        if i > 0 {
                            out.push(',');
                        }
                        out.push('"');
                        out.push_str(&escape_string(k));
                        out.push_str("\":");
                        out.push_str(&v.to_json_string());
                    }
                    out.push('}');
                    out
                }
            }
        }
    }

    pub fn escape_string(s: &str) -> String {
        let mut out = String::with_capacity(s.len());
        for ch in s.chars() {
            match ch {
                '"' => out.push_str("\\\""),
                '\\' => out.push_str("\\\\"),
                '\x08' => out.push_str("\\b"),
                '\x0c' => out.push_str("\\f"),
                '\n' => out.push_str("\\n"),
                '\r' => out.push_str("\\r"),
                '\t' => out.push_str("\\t"),
                c if (c as u32) < 0x20 => {
                    out.push_str(&format!("\\u{:04x}", c as u32));
                }
                c => out.push(c),
            }
        }
        out
    }

    pub fn parse(input: &str) -> Result<JsonValue, String> {
        let mut p = Parser {
            bytes: input.as_bytes(),
            pos: 0,
            nodes: 0,
        };
        p.skip_ws();
        let val = p.parse_value(0)?;
        p.skip_ws();
        if p.pos != p.bytes.len() {
            return Err(format!("trailing characters at byte {}", p.pos));
        }
        Ok(val)
    }

    struct Parser<'a> {
        bytes: &'a [u8],
        pos: usize,
        nodes: usize,
    }

    impl<'a> Parser<'a> {
        fn peek(&self) -> Option<u8> {
            self.bytes.get(self.pos).copied()
        }

        fn next_byte(&mut self) -> Option<u8> {
            let b = self.peek()?;
            self.pos += 1;
            Some(b)
        }

        fn skip_ws(&mut self) {
            while let Some(b) = self.peek() {
                if b == b' ' || b == b'\t' || b == b'\n' || b == b'\r' {
                    self.pos += 1;
                } else {
                    break;
                }
            }
        }

        fn parse_value(&mut self, depth: usize) -> Result<JsonValue, String> {
            if depth > 64 {
                return Err("JSON nesting depth exceeded".to_string());
            }
            self.nodes += 1;
            if self.nodes > super::PFRT_MAX_JSON_NODES {
                return Err("JSON node count limit exceeded".to_string());
            }
            self.skip_ws();
            let b = self
                .peek()
                .ok_or_else(|| "unexpected end of JSON input".to_string())?;
            match b {
                b'{' => self.parse_object(depth + 1),
                b'[' => self.parse_array(depth + 1),
                b'"' => self.parse_string().map(JsonValue::String),
                b't' => self.expect_literal(b"true", JsonValue::Bool(true)),
                b'f' => self.expect_literal(b"false", JsonValue::Bool(false)),
                b'n' => self.expect_literal(b"null", JsonValue::Null),
                b'-' | b'0'..=b'9' => self.parse_number(),
                other => Err(format!(
                    "unexpected byte '{}' (0x{:02x}) at byte {}",
                    other as char, other, self.pos
                )),
            }
        }

        fn expect_literal(&mut self, lit: &[u8], val: JsonValue) -> Result<JsonValue, String> {
            if self.bytes.len() - self.pos < lit.len()
                || &self.bytes[self.pos..self.pos + lit.len()] != lit
            {
                return Err(format!("invalid literal at byte {}", self.pos));
            }
            self.pos += lit.len();
            Ok(val)
        }

        fn parse_object(&mut self, depth: usize) -> Result<JsonValue, String> {
            self.pos += 1;
            self.skip_ws();
            let mut entries = Vec::new();
            if self.peek() == Some(b'}') {
                self.pos += 1;
                return Ok(JsonValue::Object(entries));
            }
            loop {
                self.skip_ws();
                if self.peek() != Some(b'"') {
                    return Err(format!("expected object key string at byte {}", self.pos));
                }
                let key = self.parse_string()?;
                self.skip_ws();
                if self.next_byte() != Some(b':') {
                    return Err(format!("expected ':' after key '{}' at byte {}", key, self.pos));
                }
                let val = self.parse_value(depth)?;
                entries.push((key, val));
                self.skip_ws();
                match self.next_byte() {
                    Some(b',') => continue,
                    Some(b'}') => break,
                    _ => return Err(format!("expected ',' or '}}' at byte {}", self.pos)),
                }
            }
            Ok(JsonValue::Object(entries))
        }

        fn parse_array(&mut self, depth: usize) -> Result<JsonValue, String> {
            self.pos += 1;
            self.skip_ws();
            let mut items = Vec::new();
            if self.peek() == Some(b']') {
                self.pos += 1;
                return Ok(JsonValue::Array(items));
            }
            loop {
                let val = self.parse_value(depth)?;
                items.push(val);
                self.skip_ws();
                match self.next_byte() {
                    Some(b',') => continue,
                    Some(b']') => break,
                    _ => return Err(format!("expected ',' or ']' at byte {}", self.pos)),
                }
            }
            Ok(JsonValue::Array(items))
        }

        fn parse_string(&mut self) -> Result<String, String> {
            if self.next_byte() != Some(b'"') {
                return Err(format!("expected '\"' at byte {}", self.pos));
            }
            let mut out = String::new();
            while let Some(b) = self.next_byte() {
                match b {
                    b'"' => return Ok(out),
                    b'\\' => {
                        let esc = self
                            .next_byte()
                            .ok_or_else(|| "unterminated escape sequence".to_string())?;
                        match esc {
                            b'"' => out.push('"'),
                            b'\\' => out.push('\\'),
                            b'/' => out.push('/'),
                            b'b' => out.push('\x08'),
                            b'f' => out.push('\x0c'),
                            b'n' => out.push('\n'),
                            b'r' => out.push('\r'),
                            b't' => out.push('\t'),
                            b'u' => {
                                let code = self.parse_hex4()?;
                                if (0xD800..=0xDBFF).contains(&code) {
                                    if self.next_byte() != Some(b'\\')
                                        || self.next_byte() != Some(b'u')
                                    {
                                        return Err("expected low surrogate after high surrogate"
                                            .to_string());
                                    }
                                    let low = self.parse_hex4()?;
                                    if !(0xDC00..=0xDFFF).contains(&low) {
                                        return Err("invalid low surrogate".to_string());
                                    }
                                    let cp = 0x10000
                                        + (((code as u32 - 0xD800) << 10)
                                            | (low as u32 - 0xDC00));
                                    let ch = std::char::from_u32(cp)
                                        .ok_or_else(|| "invalid unicode scalar".to_string())?;
                                    out.push(ch);
                                } else {
                                    let ch = std::char::from_u32(code as u32)
                                        .ok_or_else(|| "invalid unicode escape".to_string())?;
                                    out.push(ch);
                                }
                            }
                            other => {
                                return Err(format!("invalid escape '\\{}'", other as char));
                            }
                        }
                    }
                    b if b < 0x20 => {
                        return Err(format!(
                            "unescaped control character 0x{:02x} in string",
                            b
                        ));
                    }
                    b if b < 0x80 => {
                        out.push(b as char);
                    }
                    _ => {
                        let start = self.pos - 1;
                        let end = (start + 4).min(self.bytes.len());
                        let window = &self.bytes[start..end];
                        let valid_slice = match std::str::from_utf8(window) {
                            Ok(s) => s,
                            Err(e) => {
                                let valid_len = e.valid_up_to();
                                if valid_len == 0 {
                                    return Err(format!("invalid UTF-8 in string: {}", e));
                                }
                                std::str::from_utf8(&window[..valid_len])
                                    .map_err(|err| format!("invalid UTF-8 in string: {}", err))?
                            }
                        };
                        let ch = valid_slice
                            .chars()
                            .next()
                            .ok_or_else(|| "unexpected EOF in UTF-8 char".to_string())?;
                        out.push(ch);
                        self.pos = start + ch.len_utf8();
                    }
                }
            }
            Err("unterminated JSON string".to_string())
        }

        fn parse_hex4(&mut self) -> Result<u16, String> {
            if self.bytes.len() - self.pos < 4 {
                return Err("truncated \\uXXXX escape".to_string());
            }
            let hex = std::str::from_utf8(&self.bytes[self.pos..self.pos + 4])
                .map_err(|_| "non-ASCII \\uXXXX escape".to_string())?;
            self.pos += 4;
            u16::from_str_radix(hex, 16)
                .map_err(|_| format!("invalid hex escape '\\u{}'", hex))
        }

        fn parse_number(&mut self) -> Result<JsonValue, String> {
            let start = self.pos;
            if self.peek() == Some(b'-') {
                self.pos += 1;
            }
            match self.peek() {
                Some(b'0') => {
                    self.pos += 1;
                }
                Some(b'1'..=b'9') => {
                    while let Some(b'0'..=b'9') = self.peek() {
                        self.pos += 1;
                    }
                }
                _ => return Err(format!("invalid number at byte {}", start)),
            }

            let mut is_float = false;
            if self.peek() == Some(b'.') {
                is_float = true;
                self.pos += 1;
                let frac_start = self.pos;
                while let Some(b'0'..=b'9') = self.peek() {
                    self.pos += 1;
                }
                if self.pos == frac_start {
                    return Err(format!("expected digits after '.' at byte {}", start));
                }
            }
            if let Some(b'e' | b'E') = self.peek() {
                is_float = true;
                self.pos += 1;
                if let Some(b'+' | b'-') = self.peek() {
                    self.pos += 1;
                }
                let exp_start = self.pos;
                while let Some(b'0'..=b'9') = self.peek() {
                    self.pos += 1;
                }
                if self.pos == exp_start {
                    return Err(format!("expected digits in exponent at byte {}", start));
                }
            }

            let slice = std::str::from_utf8(&self.bytes[start..self.pos])
                .map_err(|_| "invalid UTF-8 in number".to_string())?;
            if !is_float {
                if let Ok(v) = slice.parse::<i64>() {
                    return Ok(JsonValue::Int(v));
                }
            }
            let f = slice
                .parse::<f64>()
                .map_err(|_| format!("invalid float '{}' at byte {}", slice, start))?;
            if !f.is_finite() {
                return Err(format!("non-finite float '{}' at byte {}", slice, start));
            }
            Ok(JsonValue::Float(f))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_test_path(tag: &str) -> std::path::PathBuf {
        let mut p = std::env::temp_dir();
        p.push(format!(
            "pfrt_v2_io_test_{}_{}.pfrt",
            std::process::id(),
            tag
        ));
        p
    }

    #[test]
    fn test_pfrt_v2_all_6_dtypes_alignment_and_roundtrip() {
        let cfg = ApexConfig::tiny_smoke();
        let mut writer = PfrtV2Writer::new(cfg.clone());

        // 1. BITCOS: [4, 256] (4 rows * 2 blocks/row; mock all-zero blocks = 16B/block -> 40 + 16 + 128 = 184B)
        let mut bitcos_raw = Vec::new();
        for r in 0..=4u64 {
            bitcos_raw.extend_from_slice(&(r * 32).to_le_bytes());
        }
        for _ in 0..4 {
            bitcos_raw.extend_from_slice(&0.125f32.to_le_bytes());
        }
        bitcos_raw.resize(bitcos_raw.len() + 128, 0u8);
        writer
            .add_bitcos(
                "layers.0.self_attn.q_proj.weight",
                4,
                256,
                0.125,
                Some(0),
                &bitcos_raw,
            )
            .expect("add_bitcos");

        // 2. I2_S: [4, 128] -> 4 * 32 = 128 bytes
        let i2s_raw: Vec<u8> = (0..128).map(|i| ((i * 29 + 5) & 0xFF) as u8).collect();
        writer
            .add_i2s("layers.0.self_attn.k_proj.weight", 4, 128, 0.25, &i2s_raw)
            .expect("add_i2s");

        // 3. BIT1: [20, 256] -> 20 * 32 = 640 bytes
        let bit1_raw: Vec<u8> = (0..640).map(|i| ((i * 53 + 7) & 0xFF) as u8).collect();
        writer
            .add_bit1("sccbb.atoms", 20, 256, &bit1_raw)
            .expect("add_bit1");

        // 4. Q4_G256: [8, 256], G=256 -> 8 * (4 + 128) = 1056 bytes
        let q4_raw: Vec<u8> = (0..1056).map(|i| ((i * 17 + 3) & 0xFF) as u8).collect();
        writer
            .add_q4_g256("embed_tokens.weight", 8, 256, 256, &q4_raw)
            .expect("add_q4_g256");

        // 5. Q6_G256: [8, 256], G=256 -> 8 * (4 + 192) = 1568 bytes
        let q6_raw: Vec<u8> = (0..1568).map(|i| ((i * 41 + 9) & 0xFF) as u8).collect();
        writer
            .add_q6_g256("lm_head.hot_weight", 8, 256, 256, &q6_raw)
            .expect("add_q6_g256");

        // 6. F32: [5] -> 20 bytes (tests non-64-byte payload size padding before/after)
        let f32_vals = vec![1.0f32, -2.5, 0.0, 3.125, 1e-6];
        writer
            .add_f32("clock_ode.lambda", vec![5], &f32_vals)
            .expect("add_f32");

        let path = temp_test_path("all6");
        writer.save(&path).expect("save .pfrt v2");

        let raw_file = std::fs::read(&path).expect("read raw file");
        assert_eq!(&raw_file[0..8], b"PFRT\x02\x00\x00\x00");
        let hlen = u64::from_le_bytes([
            raw_file[8],
            raw_file[9],
            raw_file[10],
            raw_file[11],
            raw_file[12],
            raw_file[13],
            raw_file[14],
            raw_file[15],
        ]) as usize;
        let expected_payload_start = align_up_64(16 + hlen);
        assert_eq!(expected_payload_start % 64, 0);
        assert!(raw_file[16 + hlen..expected_payload_start]
            .iter()
            .all(|&b| b == 0));

        // Header-only read
        let (hdr, hdr_start) = PfrtV2File::read_header_only(&path).expect("read_header_only");
        assert_eq!(hdr.format_version, 2);
        assert_eq!(hdr.arch, "pfrt_apex_v2");
        assert_eq!(hdr.config, cfg);
        assert_eq!(hdr.tensors.len(), 6);
        assert_eq!(hdr_start, expected_payload_start);

        // Full load + strict 64-byte alignment verification
        let loaded = PfrtV2File::load(&path).expect("load .pfrt v2");
        assert_eq!(loaded.config, cfg);
        assert_eq!(loaded.payload_start, expected_payload_start);
        loaded
            .verify_64_byte_alignment(true)
            .expect("strict 64-byte alignment");

        let (got_bc, r, c) = loaded
            .get_bitcos_parts("layers.0.self_attn.q_proj.weight")
            .unwrap();
        assert_eq!((r, c), (4, 256));
        assert_eq!(got_bc, bitcos_raw);

        let (got_i2s, r, c, sc) = loaded
            .get_i2s_parts("layers.0.self_attn.k_proj.weight")
            .unwrap();
        assert_eq!((r, c, sc), (4, 128, 0.25));
        assert_eq!(got_i2s, i2s_raw);

        let (got_b1, na, dim) = loaded.get_bit1_parts("sccbb.atoms").unwrap();
        assert_eq!((na, dim), (20, 256));
        assert_eq!(got_b1, bit1_raw);

        let (got_q4, r, c, gs) = loaded.get_q4_g256_parts("embed_tokens.weight").unwrap();
        assert_eq!((r, c, gs), (8, 256, 256));
        assert_eq!(got_q4, q4_raw);

        let (got_q6, r, c, gs) = loaded.get_q6_g256_parts("lm_head.hot_weight").unwrap();
        assert_eq!((r, c, gs), (8, 256, 256));
        assert_eq!(got_q6, q6_raw);

        let got_f32 = loaded.get_f32("clock_ode.lambda").unwrap();
        assert_eq!(got_f32, f32_vals);

        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn test_apex_3b_config_and_validation_rejections() {
        let cfg = ApexConfig::apex_3b();
        assert_eq!(cfg.q_dim(), 6144);
        assert_eq!(cfg.kv_dim(), 1024);
        assert_eq!(cfg.cold_vocab_size(), 149760);

        let mut writer = PfrtV2Writer::new(cfg.clone());
        writer.add_f32("norm.weight", vec![4], &[1.0, 2.0, 3.0, 4.0]).unwrap();
        let valid = writer.to_bytes().unwrap();

        let loaded = PfrtV2File::from_bytes(&valid).unwrap();
        assert_eq!(loaded.config, cfg);

        // Bad magic
        let mut bad_magic = valid.clone();
        bad_magic[4] = 0x01;
        assert!(PfrtV2File::from_bytes(&bad_magic).is_err());

        // Non-zero padding byte
        let hlen = u64::from_le_bytes([
            valid[8], valid[9], valid[10], valid[11], valid[12], valid[13], valid[14], valid[15],
        ]) as usize;
        let pad_start = 16 + hlen;
        let payload_start = align_up_64(pad_start);
        if pad_start < payload_start {
            let mut bad_pad = valid.clone();
            bad_pad[pad_start] = 0xAA;
            assert!(PfrtV2File::from_bytes(&bad_pad).is_err());
        }

        // Invalid Q6_G256 byte length
        let mut bad_w = PfrtV2Writer::new(ApexConfig::tiny_smoke());
        assert!(bad_w.add_q6_g256("bad", 2, 256, 256, &vec![0u8; 100]).is_err());
        // Duplicate tensor name
        bad_w.add_f32("dup", vec![1], &[0.0]).unwrap();
        assert!(bad_w.add_f32("dup", vec![1], &[1.0]).is_err());
    }

    #[test]
    fn test_v25_config_compat_and_i2s_meta_roundtrip() {
        let mut cfg = ApexConfig::tiny_smoke();
        cfg.enable_dtr_1pct = true;
        cfg.dtr_salient_fraction = 0.02;
        cfg.enable_xhc_flash = true;
        cfg.xhc_n_streams = 8;
        cfg.xhc_k_active = 2;
        cfg.enable_infiloop_anchor = true;
        cfg.infiloop_anchor_beta = 0.12;
        cfg.enable_l_prm = true;
        cfg.l_prm_hidden = 96;

        let mut writer = PfrtV2Writer::new(cfg.clone());
        let i2s_blob = vec![0x55u8; 4 * 32]; // 4x128 padded pure trits
        writer
            .add_i2s_with_meta(
                "layers.0.self_attn.q_proj.dtr_q2",
                4,
                128,
                1.0,
                &i2s_blob,
                true,
                Some([4, 32]),
            )
            .expect("add_i2s_with_meta");
        let bytes = writer.to_bytes().expect("serialize v2.5");
        let loaded = PfrtV2File::from_bytes(&bytes).expect("parse v2.5");
        loaded
            .verify_64_byte_alignment(true)
            .expect("v2.5 64-byte alignment");
        assert_eq!(loaded.config, cfg);

        let desc = loaded
            .get_desc("layers.0.self_attn.q_proj.dtr_q2")
            .expect("dtr_q2 desc");
        assert_eq!(desc.dtype, PfrtV2Dtype::I2S);
        assert_eq!(desc.shape, vec![4, 128]);
        assert_eq!(desc.scale, 1.0);
        let meta_obj = desc.meta.as_ref().and_then(|m| m.as_object()).expect("meta obj");
        assert_eq!(
            find_key(meta_obj, "pure_trits"),
            Some(&mini_json::JsonValue::Bool(true))
        );
        let lshape = find_key(meta_obj, "logical_shape")
            .and_then(|v| v.as_array())
            .expect("logical_shape");
        assert_eq!(lshape.len(), 2);
        assert_eq!(lshape[0].as_usize(), Some(4));
        assert_eq!(lshape[1].as_usize(), Some(32));

        // Backward compatibility: v2.0 config JSON missing all v2.5 fields parses with defaults
        let v20_json = concat!(
            "{\"format_version\":2,\"arch\":\"pfrt_apex_v2\",",
            "\"config\":{\"hidden_size\":256,\"intermediate_size\":512,",
            "\"num_hidden_layers\":4,\"num_attention_heads\":4,",
            "\"num_key_value_heads\":2,\"vocab_size\":512},\"tensors\":[]}"
        );
        let hdr = parse_header_json(v20_json.to_string()).expect("v2.0 compat parse");
        assert!(hdr.config.enable_dtr_1pct);
        assert_eq!(hdr.config.dtr_salient_fraction, 0.01);
        assert!(hdr.config.enable_xhc_flash);
        assert_eq!(hdr.config.xhc_n_streams, 16);
        assert_eq!(hdr.config.xhc_k_active, 4);
        assert!(hdr.config.enable_infiloop_anchor);
        assert_eq!(hdr.config.infiloop_anchor_beta, 0.08);
        assert!(hdr.config.enable_l_prm);
        assert_eq!(hdr.config.l_prm_hidden, 160);
    }
}
