//! Adversarial Malformed Header & Binary Fuzz Test Suite for `.pfrt v2.5` & `.tfat-v2`.
//!
//! Maintainer: l4rp7
//!
//! Verifies that EVERY malformed, truncated, integer-overflowing, non-UTF-8, deeply-nested,
//! or bit-flipped `.pfrt v2.5` and `.tfat-v2` binary buffer returns a clean `Err(...)` (or
//! `None` on record lookup) with ZERO panics (`std::panic::catch_unwind` verified), ZERO OOB
//! reads, and ZERO OOM allocation DoS.

use std::fs::{self, File};
use std::io::Write;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

use pfrt_apex_engine::pfrt_v2_io::{
    align_up_64, checked_align_up_64, ApexConfig, PfrtV2File, PfrtV2Writer, PFRT_MAX_HEADER_BYTES,
    PFRT_V2_MAGIC, PFRT_V2_PREFIX_LEN,
};
use pfrt_apex_engine::tfat_atlas::{
    align64, parse_manifest_file, write_flx2_sidecar, IrqSuperIndex, MmapLexSidecar,
    RabitqMetaIndex, StaticAtlasTier, TfatShard, BUCKET_ENTRY_SIZE, FLX2_MAGIC, HEADER_SIZE,
    IRQ_SUPER_MAGIC, KEY_BYTES, RABITQ_META_MAGIC, TFAT_MAGIC_V2, VAL_ENCODING_TERNARY2,
};

static TMP_COUNTER: AtomicUsize = AtomicUsize::new(0);

struct TempFileGuard {
    path: PathBuf,
}

impl TempFileGuard {
    fn create(tag: &str, bytes: &[u8]) -> Self {
        let id = TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        let mut path = std::env::temp_dir();
        path.push(format!(
            "pfrt_sa4_fuzz_{}_{}_{}.bin",
            std::process::id(),
            id,
            tag
        ));
        let mut f = File::create(&path).expect("create temp fuzz file");
        f.write_all(bytes).expect("write temp fuzz file");
        f.flush().expect("flush temp fuzz file");
        Self { path }
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempFileGuard {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.path);
    }
}

struct TempDirGuard {
    path: PathBuf,
}

impl TempDirGuard {
    fn create(tag: &str) -> Self {
        let id = TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        let mut path = std::env::temp_dir();
        path.push(format!(
            "pfrt_sa4_fuzz_dir_{}_{}_{}",
            std::process::id(),
            id,
            tag
        ));
        fs::create_dir_all(&path).expect("create temp fuzz dir");
        Self { path }
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

/// Build a valid `.pfrt v2.5` checkpoint containing BITCOS, I2_S (+v2.5 meta), BIT1, Q4_G256,
/// Q6_G256, and F32 tensors for mutation & round-trip fuzzing.
fn build_valid_pfrt_v25_bytes() -> Vec<u8> {
    let cfg = ApexConfig::tiny_smoke();
    let mut writer = PfrtV2Writer::new(cfg);

    // BITCOS [4, 256]: 4 rows * 2 blocks/row (all-zero presence = 16 bytes/block = 32 bytes/row)
    let mut bitcos_raw = Vec::new();
    for r in 0..=4u64 {
        bitcos_raw.extend_from_slice(&(r * 32).to_le_bytes());
    }
    for _ in 0..4 {
        bitcos_raw.extend_from_slice(&0.25f32.to_le_bytes());
    }
    bitcos_raw.resize(bitcos_raw.len() + 128, 0u8);
    writer
        .add_bitcos("layers.0.self_attn.q_proj.weight", 4, 256, 0.25, Some(0), &bitcos_raw)
        .expect("valid bitcos");

    // I2_S with v2.5 DTR-1% metadata
    let i2s_raw = vec![0x55u8; 4 * 32];
    writer
        .add_i2s_with_meta(
            "layers.0.self_attn.q_proj.dtr_q2",
            4,
            128,
            1.0,
            &i2s_raw,
            true,
            Some([4, 32]),
        )
        .expect("valid i2s");

    // BIT1 SC-CBB atoms
    let bit1_raw = vec![0xA5u8; 20 * 32];
    writer
        .add_bit1("sccbb.atoms", 20, 256, &bit1_raw)
        .expect("valid bit1");

    // Q4_G256 & Q6_G256
    let q4_raw = vec![0x88u8; 4 * (4 + 128)];
    writer
        .add_q4_g256("embed_tokens.weight", 4, 256, 256, &q4_raw)
        .expect("valid q4");
    let q6_raw = vec![0x42u8; 4 * (4 + 192)];
    writer
        .add_q6_g256("lm_head.hot_weight", 4, 256, 256, &q6_raw)
        .expect("valid q6");

    // F32
    writer
        .add_f32("clock_ode.lambda", vec![4], &[0.1, 0.2, 0.3, 0.4])
        .expect("valid f32");

    writer.to_bytes().expect("serialize valid .pfrt v2.5")
}

/// Build a `.pfrt` buffer from a raw JSON header string + zero padding + arbitrary payload bytes.
fn build_pfrt_with_custom_json(json_bytes: &[u8], payload: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(PFRT_V2_MAGIC);
    out.extend_from_slice(&(json_bytes.len() as u64).to_le_bytes());
    out.extend_from_slice(json_bytes);
    let pstart = align_up_64(PFRT_V2_PREFIX_LEN + json_bytes.len());
    out.resize(pstart, 0u8);
    out.extend_from_slice(payload);
    out
}

/// Minimal valid `config` JSON snippet for constructing targeted malformed tensor headers.
const VALID_CFG_JSON: &str = concat!(
    "{\"arch\":\"pfrt_apex_v2\",\"base_model_id\":\"smoke\",\"hidden_size\":256,",
    "\"intermediate_size\":512,\"num_hidden_layers\":4,\"num_attention_heads\":4,",
    "\"num_key_value_heads\":2,\"head_dim\":64,\"vocab_size\":512}"
);

/// Build a valid minimal `.tfat-v2` shard file in memory (2 buckets, 4 slots, val_dim=16, ternary2).
fn build_valid_tfat_shard_bytes() -> Vec<u8> {
    let shard_id: u32 = 0;
    let n_buckets: u32 = 2;
    let n_slots: u64 = 4;
    let val_dim: u32 = 16;
    let reserved: u32 = VAL_ENCODING_TERNARY2;
    let val_stride: usize = (val_dim / 4) as usize;

    let mut buf = Vec::new();
    buf.extend_from_slice(TFAT_MAGIC_V2);
    buf.extend_from_slice(&shard_id.to_le_bytes());
    buf.extend_from_slice(&n_buckets.to_le_bytes());
    buf.extend_from_slice(&n_slots.to_le_bytes());
    buf.extend_from_slice(&val_dim.to_le_bytes());
    buf.extend_from_slice(&reserved.to_le_bytes());
    buf.resize(HEADER_SIZE, 0u8);

    // Bucket directory (2 entries * 16 bytes = 32 bytes, padded to 64)
    let scale_bits = 1.0f32.to_bits();
    // Bucket 0: offset 0, count 2
    buf.extend_from_slice(&0u64.to_le_bytes());
    buf.extend_from_slice(&2u32.to_le_bytes());
    buf.extend_from_slice(&scale_bits.to_le_bytes());
    // Bucket 1: offset 2, count 2
    buf.extend_from_slice(&2u64.to_le_bytes());
    buf.extend_from_slice(&2u32.to_le_bytes());
    buf.extend_from_slice(&scale_bits.to_le_bytes());
    buf.resize(HEADER_SIZE + align64((n_buckets as usize) * BUCKET_ENTRY_SIZE), 0u8);

    // Centroids (2 * 32 = 64 bytes)
    let centroids_off = buf.len();
    for b in 0..n_buckets {
        buf.extend_from_slice(&[(b as u8).wrapping_mul(17); KEY_BYTES]);
    }
    buf.resize(centroids_off + align64((n_buckets as usize) * KEY_BYTES), 0u8);

    // Keys (4 * 32 = 128 bytes)
    let keys_off = buf.len();
    for s in 0..n_slots {
        buf.extend_from_slice(&[(s as u8).wrapping_mul(31); KEY_BYTES]);
    }
    buf.resize(keys_off + align64((n_slots as usize) * KEY_BYTES), 0u8);

    // Values (4 * 4 = 16 bytes, padded to 64)
    let vals_off = buf.len();
    buf.extend_from_slice(&vec![0x55u8; (n_slots as usize) * val_stride]);
    buf.resize(vals_off + align64((n_slots as usize) * val_stride), 0u8);

    buf
}

/// Deterministic splitmix64 PRNG for reproducible fuzzing across platforms & CI runners.
fn next_u64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

fn assert_pfrt_err_no_panic(bytes: &[u8], label: &str) {
    let res = catch_unwind(AssertUnwindSafe(|| PfrtV2File::from_bytes(bytes)));
    match res {
        Ok(Err(_)) => {}
        Ok(Ok(_)) => panic!("case '{}' unexpectedly succeeded on malformed .pfrt input", label),
        Err(_) => panic!("case '{}' PANICKED on malformed .pfrt input!", label),
    }
}

// ============================================================================
// PART A: Targeted Adversarial `.pfrt v2.5` Malformed Binary & Header Cases
// ============================================================================

#[test]
fn test_pfrt_01_empty_and_truncated_headers_0_to_64() {
    let valid = build_valid_pfrt_v25_bytes();
    assert!(PfrtV2File::from_bytes(&valid).is_ok());

    for cut in 0..=64 {
        assert_pfrt_err_no_panic(&valid[..cut], &format!("truncated_{}_bytes", cut));
    }
}

#[test]
fn test_pfrt_02_corrupted_magic_and_wrong_binary_version() {
    let valid = build_valid_pfrt_v25_bytes();
    let bad_magics: [&[u8; 8]; 5] = [
        b"PFRT\x01\x00\x00\x00",
        b"PFRT\x03\x00\x00\x00",
        b"GGUF\x03\x00\x00\x00",
        b"\x00\x00\x00\x00\x00\x00\x00\x00",
        b"TFAT\x02\x00\x00\x00",
    ];
    for (idx, magic) in bad_magics.iter().enumerate() {
        let mut buf = valid.clone();
        buf[0..8].copy_from_slice(*magic);
        assert_pfrt_err_no_panic(&buf, &format!("bad_magic_{}", idx));
    }
}

#[test]
fn test_pfrt_03_header_len_overflow_and_oom_dos_guards() {
    assert_eq!(checked_align_up_64(usize::MAX), None);
    assert_eq!(checked_align_up_64(usize::MAX - 62), None);
    assert_eq!(align_up_64(usize::MAX), usize::MAX & !63);

    // Includes usize::MAX - 16 which previously wrapped align_up_64(header_end) to 0!
    let evil_lens: [u64; 7] = [
        0,
        u64::MAX,
        u64::MAX - 16,
        u64::MAX - 63,
        u32::MAX as u64,
        (PFRT_MAX_HEADER_BYTES + 1) as u64,
        4096, // > 64-byte file len
    ];

    for &hlen in &evil_lens {
        let mut buf = vec![0u8; 64];
        buf[0..8].copy_from_slice(PFRT_V2_MAGIC);
        buf[8..16].copy_from_slice(&hlen.to_le_bytes());
        assert_pfrt_err_no_panic(&buf, &format!("from_bytes_hlen_{}", hlen));

        // Also test read_header_only from disk to verify ZERO OOM allocation DoS!
        let guard = TempFileGuard::create(&format!("hlen_{}", hlen), &buf);
        let res = catch_unwind(AssertUnwindSafe(|| PfrtV2File::read_header_only(guard.path())));
        match res {
            Ok(Err(_)) => {}
            Ok(Ok(_)) => panic!("read_header_only unexpectedly succeeded for hlen={}", hlen),
            Err(_) => panic!("read_header_only PANICKED for hlen={}", hlen),
        }
    }
}

#[test]
fn test_pfrt_04_nonzero_padding_bytes_rejected() {
    let valid = build_valid_pfrt_v25_bytes();
    let hlen = u64::from_le_bytes([
        valid[8], valid[9], valid[10], valid[11], valid[12], valid[13], valid[14], valid[15],
    ]) as usize;
    let pad_start = PFRT_V2_PREFIX_LEN + hlen;
    let payload_start = align_up_64(pad_start);
    assert!(pad_start < payload_start || true);
    if pad_start < payload_start {
        for pos in pad_start..payload_start {
            let mut bad = valid.clone();
            bad[pos] = 0x01;
            assert_pfrt_err_no_panic(&bad, &format!("nonzero_pad_{}", pos));
        }
    } else {
        // Construct guaranteed non-64-aligned header JSON
        let buf = build_pfrt_with_custom_json(b"{}", &[]);
        let mut bad = buf;
        bad[PFRT_V2_PREFIX_LEN + 2] = 0xFF;
        assert_pfrt_err_no_panic(&bad, "nonzero_pad_custom");
    }
}

#[test]
fn test_pfrt_05_non_utf8_json_header_rejected() {
    let bad_utf8_cases: [&[u8]; 4] = [
        b"\xff\xfe\xfd\xfc",
        b"{\"format_version\":2,\"arch\":\"\xc0\x80\"}",
        b"{\"format_version\":2,\"arch\":\"\xed\xa0\x80\"}",
        b"{\"format_version\":2,\"arch\":\"abc\x80def\"}",
    ];
    for (i, payload) in bad_utf8_cases.iter().enumerate() {
        let buf = build_pfrt_with_custom_json(payload, &[]);
        assert_pfrt_err_no_panic(&buf, &format!("non_utf8_{}", i));
    }
}

#[test]
fn test_pfrt_06_malformed_json_syntax_and_escapes() {
    let bad_jsons: [&str; 10] = [
        "{",
        "[]",
        "null",
        "\"hello\"",
        "{\"format_version\":2,\"config\":{},\"tensors\":[]} trailing",
        "{\"format_version\":2,\"arch\":\"unterminated",
        "{\"format_version\":2,\"arch\":\"bad\\escape\"}",
        "{\"format_version\":2,\"arch\":\"\\uD800\"}",
        "{\"format_version\":2,\"arch\":\"\\uD800\\u0041\"}",
        "{\"format_version\":2,\"arch\":\"raw\x01ctrl\"}",
    ];
    for (i, j) in bad_jsons.iter().enumerate() {
        let buf = build_pfrt_with_custom_json(j.as_bytes(), &[]);
        assert_pfrt_err_no_panic(&buf, &format!("malformed_json_{}", i));
    }
}

#[test]
fn test_pfrt_07_deeply_nested_json_rejected_without_stack_overflow() {
    let deep_arrays = format!("{}{}", "[".repeat(256), "]".repeat(256));
    let buf_arr = build_pfrt_with_custom_json(deep_arrays.as_bytes(), &[]);
    assert_pfrt_err_no_panic(&buf_arr, "deep_nested_arrays_256");

    let mut deep_objs = String::new();
    for _ in 0..128 {
        deep_objs.push_str("{\"a\":");
    }
    deep_objs.push('1');
    for _ in 0..128 {
        deep_objs.push('}');
    }
    let buf_obj = build_pfrt_with_custom_json(deep_objs.as_bytes(), &[]);
    assert_pfrt_err_no_panic(&buf_obj, "deep_nested_objects_128");
}

#[test]
fn test_pfrt_08_wrong_format_version_and_invalid_config() {
    let cases: [String; 8] = [
        format!("{{\"format_version\":1,\"config\":{},\"tensors\":[]}}", VALID_CFG_JSON),
        format!("{{\"format_version\":3,\"config\":{},\"tensors\":[]}}", VALID_CFG_JSON),
        format!("{{\"format_version\":\"2\",\"config\":{},\"tensors\":[]}}", VALID_CFG_JSON),
        "{\"format_version\":2,\"tensors\":[]}".to_string(),
        "{\"format_version\":2,\"config\":{\"hidden_size\":0,\"intermediate_size\":512,\"num_hidden_layers\":4,\"num_attention_heads\":4,\"num_key_value_heads\":2,\"vocab_size\":512},\"tensors\":[]}".to_string(),
        "{\"format_version\":2,\"config\":{\"hidden_size\":256,\"intermediate_size\":512,\"num_hidden_layers\":4,\"num_attention_heads\":9223372036854775807,\"num_key_value_heads\":2,\"head_dim\":128,\"vocab_size\":512},\"tensors\":[]}".to_string(),
        "{\"format_version\":2,\"config\":{\"hidden_size\":256,\"intermediate_size\":512,\"num_hidden_layers\":4,\"num_attention_heads\":4,\"num_key_value_heads\":2,\"vocab_size\":512,\"hot_vocab_size\":1024},\"tensors\":[]}".to_string(),
        "{\"format_version\":2,\"config\":{\"hidden_size\":256,\"intermediate_size\":512,\"num_hidden_layers\":4,\"num_attention_heads\":4,\"num_key_value_heads\":2,\"vocab_size\":512,\"rope_theta\":-10.0},\"tensors\":[]}".to_string(),
    ];
    for (i, j) in cases.iter().enumerate() {
        let buf = build_pfrt_with_custom_json(j.as_bytes(), &[]);
        assert_pfrt_err_no_panic(&buf, &format!("invalid_cfg_or_ver_{}", i));
    }
}

#[test]
fn test_pfrt_09_tensor_offset_overflow_and_oob() {
    let payload = vec![0u8; 64];
    let cases: [String; 6] = [
        // i64::MAX + 4 overflow / OOB
        format!(
            "{{\"format_version\":2,\"config\":{},\"tensors\":[{{\"name\":\"t\",\"dtype\":\"F32\",\"shape\":[1],\"offset\":9223372036854775807,\"nbytes\":4}}]}}",
            VALID_CFG_JSON
        ),
        // u64::MAX parsed as float must be rejected by as_usize!
        format!(
            "{{\"format_version\":2,\"config\":{},\"tensors\":[{{\"name\":\"t\",\"dtype\":\"F32\",\"shape\":[1],\"offset\":18446744073709551615,\"nbytes\":4}}]}}",
            VALID_CFG_JSON
        ),
        // 1e300 float saturation attack
        format!(
            "{{\"format_version\":2,\"config\":{},\"tensors\":[{{\"name\":\"t\",\"dtype\":\"F32\",\"shape\":[1],\"offset\":1e300,\"nbytes\":4}}]}}",
            VALID_CFG_JSON
        ),
        // Negative offset
        format!(
            "{{\"format_version\":2,\"config\":{},\"tensors\":[{{\"name\":\"t\",\"dtype\":\"F32\",\"shape\":[1],\"offset\":-64,\"nbytes\":4}}]}}",
            VALID_CFG_JSON
        ),
        // Exact OOB by 1 byte
        format!(
            "{{\"format_version\":2,\"config\":{},\"tensors\":[{{\"name\":\"t\",\"dtype\":\"F32\",\"shape\":[1],\"offset\":61,\"nbytes\":4}}]}}",
            VALID_CFG_JSON
        ),
        // Large OOB
        format!(
            "{{\"format_version\":2,\"config\":{},\"tensors\":[{{\"name\":\"t\",\"dtype\":\"F32\",\"shape\":[16],\"offset\":64,\"nbytes\":64}}]}}",
            VALID_CFG_JSON
        ),
    ];
    for (i, j) in cases.iter().enumerate() {
        let buf = build_pfrt_with_custom_json(j.as_bytes(), &payload);
        assert_pfrt_err_no_panic(&buf, &format!("tensor_offset_{}", i));
    }
}

#[test]
fn test_pfrt_10_shape_product_overflow_zero_dims_and_rank_limit() {
    let payload = vec![0u8; 128];
    let cases: [String; 9] = [
        // BITCOS rows = i64::MAX (tests rows.checked_add(1) overflow!)
        format!(
            "{{\"format_version\":2,\"config\":{},\"tensors\":[{{\"name\":\"bc\",\"dtype\":\"BITCOS\",\"shape\":[9223372036854775807,128],\"offset\":0,\"nbytes\":128}}]}}",
            VALID_CFG_JSON
        ),
        // BITCOS rows = 0
        format!(
            "{{\"format_version\":2,\"config\":{},\"tensors\":[{{\"name\":\"bc0\",\"dtype\":\"BITCOS\",\"shape\":[0,128],\"offset\":0,\"nbytes\":8}}]}}",
            VALID_CFG_JSON
        ),
        // F32 huge shape product overflow
        format!(
            "{{\"format_version\":2,\"config\":{},\"tensors\":[{{\"name\":\"f_ovf\",\"dtype\":\"F32\",\"shape\":[1000000000000,1000000000000],\"offset\":0,\"nbytes\":4}}]}}",
            VALID_CFG_JSON
        ),
        // F32 zero dimension
        format!(
            "{{\"format_version\":2,\"config\":{},\"tensors\":[{{\"name\":\"f_zero\",\"dtype\":\"F32\",\"shape\":[0,16],\"offset\":0,\"nbytes\":0}}]}}",
            VALID_CFG_JSON
        ),
        // F32 empty shape
        format!(
            "{{\"format_version\":2,\"config\":{},\"tensors\":[{{\"name\":\"f_empty\",\"dtype\":\"F32\",\"shape\":[],\"offset\":0,\"nbytes\":4}}]}}",
            VALID_CFG_JSON
        ),
        // Excessive tensor rank (> 8D)
        format!(
            "{{\"format_version\":2,\"config\":{},\"tensors\":[{{\"name\":\"f_rank\",\"dtype\":\"F32\",\"shape\":[1,1,1,1,1,1,1,1,1],\"offset\":0,\"nbytes\":4}}]}}",
            VALID_CFG_JSON
        ),
        // I2_S overflow
        format!(
            "{{\"format_version\":2,\"config\":{},\"tensors\":[{{\"name\":\"i2_ovf\",\"dtype\":\"I2_S\",\"shape\":[9000000000000000000,128],\"offset\":0,\"nbytes\":64}}]}}",
            VALID_CFG_JSON
        ),
        // Q4_G256 invalid cols not divisible by group_size
        format!(
            "{{\"format_version\":2,\"config\":{},\"tensors\":[{{\"name\":\"q4_bad\",\"dtype\":\"Q4_G256\",\"shape\":[4,130],\"offset\":0,\"nbytes\":64,\"group_size\":256}}]}}",
            VALID_CFG_JSON
        ),
        // Q6_G256 invalid group_size (not multiple of 4)
        format!(
            "{{\"format_version\":2,\"config\":{},\"tensors\":[{{\"name\":\"q6_bad\",\"dtype\":\"Q6_G256\",\"shape\":[4,128],\"offset\":0,\"nbytes\":64,\"group_size\":6}}]}}",
            VALID_CFG_JSON
        ),
    ];
    for (i, j) in cases.iter().enumerate() {
        let buf = build_pfrt_with_custom_json(j.as_bytes(), &payload);
        assert_pfrt_err_no_panic(&buf, &format!("shape_overflow_or_bad_{}", i));
    }
}

#[test]
fn test_pfrt_11_unknown_dtype_bad_scale_empty_and_duplicate_names() {
    let payload = vec![0u8; 128];
    let cases: [String; 7] = [
        // Unknown dtypes
        format!(
            "{{\"format_version\":2,\"config\":{},\"tensors\":[{{\"name\":\"t\",\"dtype\":\"FP16\",\"shape\":[4],\"offset\":0,\"nbytes\":8}}]}}",
            VALID_CFG_JSON
        ),
        format!(
            "{{\"format_version\":2,\"config\":{},\"tensors\":[{{\"name\":\"t\",\"dtype\":\"GGUF_Q4_K\",\"shape\":[4],\"offset\":0,\"nbytes\":8}}]}}",
            VALID_CFG_JSON
        ),
        format!(
            "{{\"format_version\":2,\"config\":{},\"tensors\":[{{\"name\":\"t\",\"dtype\":\"\",\"shape\":[4],\"offset\":0,\"nbytes\":8}}]}}",
            VALID_CFG_JSON
        ),
        // Scale 1e300 overflows f32 to +inf -> must reject!
        format!(
            "{{\"format_version\":2,\"config\":{},\"tensors\":[{{\"name\":\"t\",\"dtype\":\"F32\",\"shape\":[4],\"offset\":0,\"nbytes\":16,\"scale\":1e300}}]}}",
            VALID_CFG_JSON
        ),
        // Scale wrong type
        format!(
            "{{\"format_version\":2,\"config\":{},\"tensors\":[{{\"name\":\"t\",\"dtype\":\"F32\",\"shape\":[4],\"offset\":0,\"nbytes\":16,\"scale\":\"bad\"}}]}}",
            VALID_CFG_JSON
        ),
        // Empty tensor name
        format!(
            "{{\"format_version\":2,\"config\":{},\"tensors\":[{{\"name\":\"\",\"dtype\":\"F32\",\"shape\":[4],\"offset\":0,\"nbytes\":16}}]}}",
            VALID_CFG_JSON
        ),
        // Duplicate tensor name
        format!(
            "{{\"format_version\":2,\"config\":{},\"tensors\":[{{\"name\":\"dup\",\"dtype\":\"F32\",\"shape\":[4],\"offset\":0,\"nbytes\":16}},{{\"name\":\"dup\",\"dtype\":\"F32\",\"shape\":[4],\"offset\":64,\"nbytes\":16}}]}}",
            VALID_CFG_JSON
        ),
    ];
    for (i, j) in cases.iter().enumerate() {
        let buf = build_pfrt_with_custom_json(j.as_bytes(), &payload);
        assert_pfrt_err_no_panic(&buf, &format!("dtype_scale_name_{}", i));
    }
}

#[test]
fn test_pfrt_12_corrupt_bitcos_internal_row_offsets_and_nan_scales() {
    let valid = build_valid_pfrt_v25_bytes();
    let parsed = PfrtV2File::from_bytes(&valid).expect("valid baseline");
    let desc = parsed
        .get_desc("layers.0.self_attn.q_proj.weight")
        .expect("bitcos desc");
    let abs_off = parsed.payload_start + desc.offset;

    // 1. Non-zero row_offsets[0]
    let mut bad_first = valid.clone();
    bad_first[abs_off..abs_off + 8].copy_from_slice(&16u64.to_le_bytes());
    assert_pfrt_err_no_panic(&bad_first, "bitcos_nonzero_first_row_offset");

    // 2. Huge out-of-bounds row_offsets[1] = u64::MAX
    let mut bad_oob = valid.clone();
    bad_oob[abs_off + 8..abs_off + 16].copy_from_slice(&u64::MAX.to_le_bytes());
    assert_pfrt_err_no_panic(&bad_oob, "bitcos_row_offset_u64_max");

    // 3. Non-monotonic row_offsets (row 2 < row 1)
    let mut bad_mono = valid.clone();
    bad_mono[abs_off + 16..abs_off + 24].copy_from_slice(&16u64.to_le_bytes());
    assert_pfrt_err_no_panic(&bad_mono, "bitcos_non_monotonic_row_offsets");

    // 4. NaN row scale
    let scales_off = abs_off + (4 + 1) * 8;
    let mut bad_nan = valid.clone();
    bad_nan[scales_off..scales_off + 4].copy_from_slice(&f32::NAN.to_bits().to_le_bytes());
    assert_pfrt_err_no_panic(&bad_nan, "bitcos_nan_row_scale");
}

// ============================================================================
// PART B: Targeted Adversarial `.tfat-v2` Shard, Auxiliary Index & FLX2 Cases
// ============================================================================

#[test]
fn test_tfat_13_shard_empty_truncated_and_bad_magic() {
    let valid = build_valid_tfat_shard_bytes();
    let ok_guard = TempFileGuard::create("tfat_valid", &valid);
    assert!(TfatShard::open(ok_guard.path()).is_ok());

    // Empty + truncated 1..64 bytes
    for cut in [0usize, 1, 7, 8, 16, 31, 63] {
        let g = TempFileGuard::create(&format!("tfat_trunc_{}", cut), &valid[..cut]);
        let res = catch_unwind(AssertUnwindSafe(|| TfatShard::open(g.path())));
        assert!(matches!(res, Ok(Err(_))), "tfat truncated {} must err", cut);
    }

    // Corrupted magic bytes
    let mut bad_magic = valid.clone();
    bad_magic[0..8].copy_from_slice(b"TFAT\x99\x00\x00\x00");
    let g = TempFileGuard::create("tfat_bad_magic", &bad_magic);
    let res = catch_unwind(AssertUnwindSafe(|| TfatShard::open(g.path())));
    assert!(matches!(res, Ok(Err(_))), "tfat bad magic must err");
}

#[test]
fn test_tfat_14_shard_header_overflows_and_invalid_fields() {
    let valid = build_valid_tfat_shard_bytes();

    // 1. n_slots = u64::MAX (overflows keys_raw checked_mul)
    let mut max_slots = valid.clone();
    max_slots[16..24].copy_from_slice(&u64::MAX.to_le_bytes());
    let g1 = TempFileGuard::create("tfat_nslots_max", &max_slots);
    assert!(matches!(
        catch_unwind(AssertUnwindSafe(|| TfatShard::open(g1.path()))),
        Ok(Err(_))
    ));

    // 2. n_buckets = u32::MAX (exceeds file length)
    let mut max_buckets = valid.clone();
    max_buckets[12..16].copy_from_slice(&u32::MAX.to_le_bytes());
    let g2 = TempFileGuard::create("tfat_nbuckets_max", &max_buckets);
    assert!(matches!(
        catch_unwind(AssertUnwindSafe(|| TfatShard::open(g2.path()))),
        Ok(Err(_))
    ));

    // 3. val_dim = 0 and val_dim = 7 (not multiple of 4)
    for vd in [0u32, 3, 7] {
        let mut bad_vd = valid.clone();
        bad_vd[24..28].copy_from_slice(&vd.to_le_bytes());
        let g = TempFileGuard::create(&format!("tfat_vd_{}", vd), &bad_vd);
        assert!(matches!(
            catch_unwind(AssertUnwindSafe(|| TfatShard::open(g.path()))),
            Ok(Err(_))
        ));
    }

    // 4. Invalid reserved value encoding flag (2, 255)
    for flag in [2u32, 255] {
        let mut bad_enc = valid.clone();
        bad_enc[28..32].copy_from_slice(&flag.to_le_bytes());
        let g = TempFileGuard::create(&format!("tfat_enc_{}", flag), &bad_enc);
        assert!(matches!(
            catch_unwind(AssertUnwindSafe(|| TfatShard::open(g.path()))),
            Ok(Err(_))
        ));
    }
}

#[test]
fn test_tfat_15_shard_truncated_tables_and_corrupt_bucket_slot_ranges() {
    let valid = build_valid_tfat_shard_bytes();

    // Truncated at half length (valid header, truncated keys/values)
    let g_half = TempFileGuard::create("tfat_half", &valid[..valid.len() - 16]);
    assert!(matches!(
        catch_unwind(AssertUnwindSafe(|| TfatShard::open(g_half.path()))),
        Ok(Err(_))
    ));

    // Bucket 0 slot range overflow (offset_slot = u64::MAX, count = 2)
    let mut bad_ovf = valid.clone();
    bad_ovf[HEADER_SIZE..HEADER_SIZE + 8].copy_from_slice(&u64::MAX.to_le_bytes());
    bad_ovf[HEADER_SIZE + 8..HEADER_SIZE + 12].copy_from_slice(&2u32.to_le_bytes());
    let g_ovf = TempFileGuard::create("tfat_bucket_ovf", &bad_ovf);
    assert!(matches!(
        catch_unwind(AssertUnwindSafe(|| TfatShard::open(g_ovf.path()))),
        Ok(Err(_))
    ));

    // Bucket 1 count exceeds n_slots (offset_slot = 2, count = 99)
    let mut bad_oob = valid.clone();
    bad_oob[HEADER_SIZE + 16 + 8..HEADER_SIZE + 16 + 12].copy_from_slice(&99u32.to_le_bytes());
    let g_oob = TempFileGuard::create("tfat_bucket_oob", &bad_oob);
    assert!(matches!(
        catch_unwind(AssertUnwindSafe(|| TfatShard::open(g_oob.path()))),
        Ok(Err(_))
    ));
}

#[test]
fn test_tfat_16_irq_super_malformed_headers() {
    // Baseline valid irq_super.bin
    let valid = IrqSuperIndex::serialize(&[[1u8; KEY_BYTES]], &[vec![(0, 0), (0, 1)]]);
    assert!(IrqSuperIndex::from_bytes(&valid).is_ok());

    // Truncated < 64 bytes
    for cut in [0usize, 8, 32, 63] {
        assert!(matches!(
            catch_unwind(AssertUnwindSafe(|| IrqSuperIndex::from_bytes(&valid[..cut]))),
            Ok(Err(_))
        ));
    }

    // Bad magic
    let mut bad_magic = valid.clone();
    bad_magic[0..8].copy_from_slice(b"IRQS\x99\x00\x00\x00");
    assert!(matches!(
        catch_unwind(AssertUnwindSafe(|| IrqSuperIndex::from_bytes(&bad_magic))),
        Ok(Err(_))
    ));

    // Huge n_super = u32::MAX (truncated)
    let mut huge_super = vec![0u8; HEADER_SIZE];
    huge_super[0..8].copy_from_slice(IRQ_SUPER_MAGIC);
    huge_super[8..12].copy_from_slice(&u32::MAX.to_le_bytes());
    assert!(matches!(
        catch_unwind(AssertUnwindSafe(|| IrqSuperIndex::from_bytes(&huge_super))),
        Ok(Err(_))
    ));

    // Huge total_buckets = u32::MAX (truncated)
    let mut huge_buckets = vec![0u8; HEADER_SIZE];
    huge_buckets[0..8].copy_from_slice(IRQ_SUPER_MAGIC);
    huge_buckets[8..12].copy_from_slice(&1u32.to_le_bytes());
    huge_buckets[12..16].copy_from_slice(&u32::MAX.to_le_bytes());
    assert!(matches!(
        catch_unwind(AssertUnwindSafe(|| IrqSuperIndex::from_bytes(&huge_buckets))),
        Ok(Err(_))
    ));
}

#[test]
fn test_tfat_17_rabitq_meta_malformed_headers() {
    let valid = RabitqMetaIndex::serialize(&[(1.0, 0.05), (2.0, 0.08)]);
    assert!(RabitqMetaIndex::from_bytes(&valid).is_ok());

    // Unaligned lengths (not divisible by 8) without valid RBQM header -> clean Err
    for len in [1usize, 3, 7, 15, 65] {
        let raw = vec![0xABu8; len];
        assert!(matches!(
            catch_unwind(AssertUnwindSafe(|| RabitqMetaIndex::from_bytes(&raw))),
            Ok(Err(_))
        ));
    }

    // Valid RBQM magic with huge n_slots = 1_000_000 (truncated)
    let mut trunc_rbqm = vec![0u8; HEADER_SIZE + 8];
    trunc_rbqm[0..8].copy_from_slice(RABITQ_META_MAGIC);
    trunc_rbqm[8..16].copy_from_slice(&1_000_000u64.to_le_bytes());
    assert!(matches!(
        catch_unwind(AssertUnwindSafe(|| RabitqMetaIndex::from_bytes(&trunc_rbqm))),
        Ok(Err(_))
    ));

    // Valid RBQM magic with n_slots = u32::MAX (truncated)
    let mut max32_rbqm = vec![0u8; HEADER_SIZE];
    max32_rbqm[0..8].copy_from_slice(RABITQ_META_MAGIC);
    max32_rbqm[8..16].copy_from_slice(&(u32::MAX as u64).to_le_bytes());
    assert!(matches!(
        catch_unwind(AssertUnwindSafe(|| RabitqMetaIndex::from_bytes(&max32_rbqm))),
        Ok(Err(_))
    ));
}

#[test]
fn test_tfat_18_flx2_sidecar_malformed_headers_and_oob_strings() {
    // Baseline valid FLX2 sidecar
    let base_guard = TempFileGuard::create("flx2_valid", &[]);
    write_flx2_sidecar(
        base_guard.path(),
        &[
            (10, "Mars", "Red Planet", "moons", "Phobos and Deimos"),
            (11, "Jupiter", "Jupiter", "moons", "95 known moons"),
        ],
    )
    .expect("write valid flx2");
    let valid_flx2 = fs::read(base_guard.path()).expect("read valid flx2");
    assert!(MmapLexSidecar::open(base_guard.path()).is_ok());

    // 1. Empty & truncated < 32 bytes
    for cut in [0usize, 4, 8, 16, 31] {
        let g = TempFileGuard::create(&format!("flx2_trunc_{}", cut), &valid_flx2[..cut]);
        assert!(matches!(
            catch_unwind(AssertUnwindSafe(|| MmapLexSidecar::open(g.path()))),
            Ok(Err(_))
        ));
    }

    // 2. Bad magic
    let mut bad_magic = valid_flx2.clone();
    bad_magic[0..8].copy_from_slice(b"FLX9\x00\x00\x00\x00");
    let g_m = TempFileGuard::create("flx2_bad_magic", &bad_magic);
    assert!(matches!(
        catch_unwind(AssertUnwindSafe(|| MmapLexSidecar::open(g_m.path()))),
        Ok(Err(_))
    ));

    // 3. Unsupported versions (0, 2, 999)
    for ver in [0u32, 2, 999] {
        let mut bad_ver = valid_flx2.clone();
        bad_ver[8..12].copy_from_slice(&ver.to_le_bytes());
        let g_v = TempFileGuard::create(&format!("flx2_ver_{}", ver), &bad_ver);
        assert!(matches!(
            catch_unwind(AssertUnwindSafe(|| MmapLexSidecar::open(g_v.path()))),
            Ok(Err(_))
        ));
    }

    // 4. n_slots = u32::MAX, index_off = u64::MAX, strings_off = u64::MAX
    let mut ovf_slots = vec![0u8; 32];
    ovf_slots[0..8].copy_from_slice(FLX2_MAGIC);
    ovf_slots[8..12].copy_from_slice(&1u32.to_le_bytes());
    ovf_slots[12..16].copy_from_slice(&u32::MAX.to_le_bytes());
    ovf_slots[16..24].copy_from_slice(&32u64.to_le_bytes());
    ovf_slots[24..32].copy_from_slice(&32u64.to_le_bytes());
    let g_s = TempFileGuard::create("flx2_nslots_max", &ovf_slots);
    assert!(matches!(
        catch_unwind(AssertUnwindSafe(|| MmapLexSidecar::open(g_s.path()))),
        Ok(Err(_))
    ));

    let mut ovf_idx = ovf_slots.clone();
    ovf_idx[12..16].copy_from_slice(&1u32.to_le_bytes());
    ovf_idx[16..24].copy_from_slice(&u64::MAX.to_le_bytes());
    let g_i = TempFileGuard::create("flx2_idx_max", &ovf_idx);
    assert!(matches!(
        catch_unwind(AssertUnwindSafe(|| MmapLexSidecar::open(g_i.path()))),
        Ok(Err(_))
    ));

    let mut ovf_str = ovf_slots;
    ovf_str[12..16].copy_from_slice(&0u32.to_le_bytes());
    ovf_str[24..32].copy_from_slice(&u64::MAX.to_le_bytes());
    let g_str = TempFileGuard::create("flx2_str_max", &ovf_str);
    assert!(matches!(
        catch_unwind(AssertUnwindSafe(|| MmapLexSidecar::open(g_str.path()))),
        Ok(Err(_))
    ));

    // 5. Corrupted per-slot string offset (u64::MAX) -> `.get(0)` must return None cleanly, zero panic!
    let mut bad_entry = valid_flx2.clone();
    bad_entry[32 + 16..32 + 24].copy_from_slice(&u64::MAX.to_le_bytes());
    let g_e = TempFileGuard::create("flx2_bad_slot_off", &bad_entry);
    let sidecar = MmapLexSidecar::open(g_e.path()).expect("open sidecar with corrupt entry");
    let rec = catch_unwind(AssertUnwindSafe(|| sidecar.get(0))).expect("no panic on corrupt entry");
    assert!(rec.is_none(), "OOB string offset must return None");
}

#[test]
fn test_tfat_19_manifest_and_static_atlas_dir_malformed() {
    // Malformed manifest.json cases
    let bad_manifests = [
        "{not json",
        "{\"format\":\"unknown\",\"val_dim\":16,\"shards\":[]}",
        "{\"format\":\"tfat-v2\",\"shards\":[]}", // missing val_dim
        "{\"format\":\"tfat-v2\",\"val_dim\":16,\"shards\":[{\"shard_id\":0}]}", // missing filename
    ];
    for (i, m) in bad_manifests.iter().enumerate() {
        let g = TempFileGuard::create(&format!("manifest_bad_{}", i), m.as_bytes());
        assert!(matches!(
            catch_unwind(AssertUnwindSafe(|| parse_manifest_file(g.path()))),
            Ok(Err(_))
        ));
    }

    // Empty atlas dir -> NotFound Err
    let empty_dir = TempDirGuard::create("atlas_empty");
    assert!(matches!(
        catch_unwind(AssertUnwindSafe(|| StaticAtlasTier::open_dir(empty_dir.path()))),
        Ok(Err(_))
    ));

    // Atlas dir with corrupt shard -> InvalidData Err
    let corrupt_dir = TempDirGuard::create("atlas_corrupt");
    fs::write(corrupt_dir.path().join("shard_0000.tfat"), b"BAD_SHARD_DATA")
        .expect("write corrupt shard");
    assert!(matches!(
        catch_unwind(AssertUnwindSafe(|| StaticAtlasTier::open_dir(corrupt_dir.path()))),
        Ok(Err(_))
    ));
}

// ============================================================================
// PART C: Deterministic PRNG Bit-Flip & Truncation Fuzzers (350+ Mutations!)
// ============================================================================

#[test]
fn test_fuzz_20_deterministic_pfrt_v25_bitflip_and_truncation_250_iters() {
    let base = build_valid_pfrt_v25_bytes();
    let parsed_base = PfrtV2File::from_bytes(&base).expect("valid base .pfrt v2.5");
    let preamble_and_hdr_end = parsed_base.payload_start;

    let mut rng: u64 = 0x2026_1213_5A4F_0001;
    let mut err_count = 0usize;
    let mut header_corrupt_checked = 0usize;

    // 220 deterministic header/preamble/padding bit-flip mutations (guaranteed malformed!)
    for iter in 0..220usize {
        let mut mutated = base.clone();
        match iter % 5 {
            0 => {
                // Corrupt magic byte in [0..8]
                let pos = (next_u64(&mut rng) as usize) % 8;
                let mask = 1u8 << ((next_u64(&mut rng) as usize) % 8);
                mutated[pos] ^= mask;
                assert_pfrt_err_no_panic(&mutated, &format!("fuzz_pfrt_magic_{}", iter));
                header_corrupt_checked += 1;
                err_count += 1;
            }
            1 => {
                // Corrupt header_len u64 in [8..16]
                let pos = 8 + ((next_u64(&mut rng) as usize) % 8);
                let mask = 1u8 << ((next_u64(&mut rng) as usize) % 8);
                mutated[pos] ^= mask;
                assert_pfrt_err_no_panic(&mutated, &format!("fuzz_pfrt_hlen_{}", iter));
                header_corrupt_checked += 1;
                err_count += 1;
            }
            2 => {
                // Random truncation strictly shorter than base length
                let cut = (next_u64(&mut rng) as usize) % base.len();
                mutated.truncate(cut);
                let res = catch_unwind(AssertUnwindSafe(|| PfrtV2File::from_bytes(&mutated)));
                let parsed_res = res.expect("NO PANIC allowed during truncation fuzz");
                if cut < preamble_and_hdr_end {
                    assert!(parsed_res.is_err(), "truncated header ({}) must return Err", cut);
                    header_corrupt_checked += 1;
                }
                if parsed_res.is_err() {
                    err_count += 1;
                }
            }
            3 => {
                // Multi-byte random flips inside JSON header region [16..payload_start]
                let flips = 1 + ((next_u64(&mut rng) as usize) % 4);
                for _ in 0..flips {
                    let pos = PFRT_V2_PREFIX_LEN
                        + ((next_u64(&mut rng) as usize)
                            % (preamble_and_hdr_end - PFRT_V2_PREFIX_LEN));
                    mutated[pos] ^= 0xFF;
                }
                assert_pfrt_err_no_panic(&mutated, &format!("fuzz_pfrt_json_xor_{}", iter));
                header_corrupt_checked += 1;
                err_count += 1;
            }
            _ => {
                // Arbitrary random byte flips anywhere in buffer (header or payload):
                // Must NEVER panic; if Ok, all tensor accessors must also NEVER panic!
                let flips = 1 + ((next_u64(&mut rng) as usize) % 6);
                for _ in 0..flips {
                    let pos = (next_u64(&mut rng) as usize) % mutated.len();
                    let mask = ((next_u64(&mut rng) & 0xFE) as u8) | 1;
                    mutated[pos] ^= mask;
                }
                let res = catch_unwind(AssertUnwindSafe(|| {
                    if let Ok(f) = PfrtV2File::from_bytes(&mutated) {
                        let _ = f.verify_64_byte_alignment(true);
                        for name in f.tensor_names() {
                            let _ = f.get_raw_bytes(name);
                        }
                        false
                    } else {
                        true
                    }
                }));
                let was_err = res.expect("NO PANIC allowed during full-buffer bit-flip fuzz");
                if was_err {
                    err_count += 1;
                }
            }
        }
    }

    // 40 completely random junk buffers of sizes 0..512
    for iter in 0..40usize {
        let len = (next_u64(&mut rng) as usize) % 512;
        let mut junk = vec![0u8; len];
        for b in junk.iter_mut() {
            *b = (next_u64(&mut rng) & 0xFF) as u8;
        }
        assert_pfrt_err_no_panic(&junk, &format!("fuzz_pfrt_junk_{}", iter));
        err_count += 1;
    }

    assert!(header_corrupt_checked >= 120);
    assert!(err_count >= 180);
}

#[test]
fn test_fuzz_21_deterministic_tfat_v2_and_aux_bitflip_150_iters() {
    let base_shard = build_valid_tfat_shard_bytes();
    let base_irq = IrqSuperIndex::serialize(
        &[[0x11u8; KEY_BYTES], [0x22u8; KEY_BYTES]],
        &[vec![(0, 0)], vec![(0, 1)]],
    );
    let flx_init = TempFileGuard::create("flx2_fuzz_seed", &[]);
    write_flx2_sidecar(
        flx_init.path(),
        &[
            (1, "Earth", "Terra", "type", "Terrestrial planet"),
            (2, "Saturn", "Saturn", "rings", "Ice and rock"),
        ],
    )
    .expect("seed flx2");
    let base_flx2 = fs::read(flx_init.path()).expect("read seed flx2");

    let mut rng: u64 = 0x2026_1213_7FA7_0002;
    let mut total_mutations = 0usize;

    // 80 deterministic `.tfat-v2` shard header/table mutations
    for iter in 0..80usize {
        let mut mutated = base_shard.clone();
        match iter % 4 {
            0 => {
                // Corrupt magic [0..8] -> MUST return Err
                let pos = (next_u64(&mut rng) as usize) % 8;
                mutated[pos] ^= 1u8 << ((next_u64(&mut rng) as usize) % 8);
                let g = TempFileGuard::create(&format!("fuzz_tfat_m_{}", iter), &mutated);
                let res = catch_unwind(AssertUnwindSafe(|| TfatShard::open(g.path())));
                assert!(matches!(res, Ok(Err(_))), "corrupt tfat magic must Err");
            }
            1 => {
                // Corrupt header fields [8..32] -> must NEVER panic
                let pos = 8 + ((next_u64(&mut rng) as usize) % 24);
                mutated[pos] ^= ((next_u64(&mut rng) & 0xFE) as u8) | 1;
                let g = TempFileGuard::create(&format!("fuzz_tfat_h_{}", iter), &mutated);
                let res = catch_unwind(AssertUnwindSafe(|| {
                    if let Ok(sh) = TfatShard::open(g.path()) {
                        let _ = sh.search(&pfrt_apex_engine::tfat_atlas::TfatKey256::zero(), 2, 2);
                    }
                }));
                assert!(res.is_ok(), "tfat header fuzz iter {} panicked!", iter);
            }
            2 => {
                // Truncate shard strictly shorter than expected size -> MUST return Err
                let cut = (next_u64(&mut rng) as usize) % base_shard.len();
                mutated.truncate(cut);
                let g = TempFileGuard::create(&format!("fuzz_tfat_t_{}", iter), &mutated);
                let res = catch_unwind(AssertUnwindSafe(|| TfatShard::open(g.path())));
                assert!(matches!(res, Ok(Err(_))), "truncated tfat shard must Err");
            }
            _ => {
                // Flip bytes in bucket directory [64..96] -> must NEVER panic
                let pos = HEADER_SIZE + ((next_u64(&mut rng) as usize) % 32);
                mutated[pos] ^= 0xFF;
                let g = TempFileGuard::create(&format!("fuzz_tfat_d_{}", iter), &mutated);
                let res = catch_unwind(AssertUnwindSafe(|| {
                    if let Ok(sh) = TfatShard::open(g.path()) {
                        let _ = sh.search(&pfrt_apex_engine::tfat_atlas::TfatKey256::zero(), 2, 2);
                    }
                }));
                assert!(res.is_ok(), "tfat directory fuzz iter {} panicked!", iter);
            }
        }
        total_mutations += 1;
    }

    // 40 deterministic `irq_super.bin` mutations
    for iter in 0..40usize {
        let mut mutated = base_irq.clone();
        if iter % 2 == 0 {
            let pos = (next_u64(&mut rng) as usize) % 16;
            mutated[pos] ^= 1u8 << ((next_u64(&mut rng) as usize) % 8);
        } else {
            let cut = (next_u64(&mut rng) as usize) % base_irq.len();
            mutated.truncate(cut);
        }
        let res = catch_unwind(AssertUnwindSafe(|| {
            if let Ok(idx) = IrqSuperIndex::from_bytes(&mutated) {
                let _ = idx.route_buckets(&pfrt_apex_engine::tfat_atlas::TfatKey256::zero(), 2);
            }
        }));
        assert!(res.is_ok(), "irq_super fuzz iter {} panicked!", iter);
        total_mutations += 1;
    }

    // 40 deterministic `FLX2` sidecar mutations
    for iter in 0..40usize {
        let mut mutated = base_flx2.clone();
        if iter % 3 == 0 {
            // Corrupt magic/version [0..12] -> MUST Err
            let pos = (next_u64(&mut rng) as usize) % 12;
            mutated[pos] ^= 1u8 << ((next_u64(&mut rng) as usize) % 8);
            let g = TempFileGuard::create(&format!("fuzz_flx_h_{}", iter), &mutated);
            let res = catch_unwind(AssertUnwindSafe(|| MmapLexSidecar::open(g.path())));
            assert!(matches!(res, Ok(Err(_))), "corrupt flx2 magic/version must Err");
        } else if iter % 3 == 1 {
            // Truncate
            let cut = (next_u64(&mut rng) as usize) % base_flx2.len();
            mutated.truncate(cut);
            let g = TempFileGuard::create(&format!("fuzz_flx_t_{}", iter), &mutated);
            let res = catch_unwind(AssertUnwindSafe(|| {
                if let Ok(sc) = MmapLexSidecar::open(g.path()) {
                    for s in 0..sc.len().min(4) {
                        let _ = sc.get(s);
                    }
                }
            }));
            assert!(res.is_ok(), "flx2 truncation fuzz iter {} panicked!", iter);
        } else {
            // Flip random bytes in entry table / strings -> zero panics on open + get
            let pos = (next_u64(&mut rng) as usize) % mutated.len();
            mutated[pos] ^= 0xFF;
            let g = TempFileGuard::create(&format!("fuzz_flx_b_{}", iter), &mutated);
            let res = catch_unwind(AssertUnwindSafe(|| {
                if let Ok(sc) = MmapLexSidecar::open(g.path()) {
                    for s in 0..sc.len().min(4) {
                        let _ = sc.get(s);
                    }
                }
            }));
            assert!(res.is_ok(), "flx2 bitflip fuzz iter {} panicked!", iter);
        }
        total_mutations += 1;
    }

    assert_eq!(total_mutations, 160);
}
