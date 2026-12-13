//! CLI binary `pfrt_apex_engine` for `PFR-T-Apex-3B` Pure-Rust runtime.
//!
//! Subcommands:
//! - `info <model.pfrt>`
//! - `verify-smoke [--model <model.pfrt>] [--atlas <dir>] [--loops <K>] [--tokens <N>]`
//! - `bench-bitcos [--rows <R>] [--cols <C>] [--iters <N>]`
//! - `bench-loopmax <model.pfrt> [--k-draft 1 --k-verify 8 --tokens 32 --atlas <dir> --adaptive-halt --chain-aware --i2s-fast]`
//! - `atlas-bench <atlas_dir> [--queries 500 --top-k 4 --n-probe 8]`
//! - `infer <model.pfrt> <prompt_ids> [--atlas <dir> --max-tokens 16 --k-draft 1 --k-verify 8 --adaptive-halt --best-of-n 1 --soft-thinking --chain-aware --prm-beam --i2s-fast]`

use std::collections::BTreeMap;
use std::env;
use std::path::Path;
use std::process;
use std::sync::Arc;
use std::time::Instant;

use pfrt_apex_engine::loopmax::{
    benchmark_loopmax, generate_loopmax, generate_serial_deep, verify_best_of_n,
    verify_best_of_n_prm, BestOfNConfig, LoopMaxConfig, PrmBeamConfig,
    CHAIN_AWARE_DEFAULT_THRESHOLD,
};
use pfrt_apex_engine::model_apex::{ApexKvCache, PfrtApexModel, SoftThinkingConfig};
use pfrt_apex_engine::pfrt_v2_io::{PfrtV2Dtype, PfrtV2File};
use pfrt_apex_engine::server::{default_worker_threads, run_serve, ServeConfig};
use pfrt_apex_engine::simd_v2::{
    active_simd_backend_name, bitcos_loopfold_b8_matvec, bitcos_matvec, bitcos_unpack_block128,
    i2s_row4_matvec, loopfold_b8_matvec, quantize_act_i8_avx2, PackedBitcos, PackedI2S,
    BITCOS_BLOCK_WEIGHTS,
};
use pfrt_apex_engine::tfat_atlas::{
    scan_hamming256_batch, CrlemArbitrationPath, CrlemAuthorityBus, CrlemBusConfig,
    StaticAtlasTier, TfatKey256, KEY_BYTES,
};

fn print_usage() {
    eprintln!(
        "pfrt_apex_engine — Pure-Rust PFR-T-Apex-3B Runtime & LoopMax+Mature-V Speculator\n\
         \n\
         USAGE:\n\
         \x20 pfrt_apex_engine info <model.pfrt>\n\
         \x20 pfrt_apex_engine verify-smoke [--model <model.pfrt>] [--atlas <dir>] [--loops <K>] [--tokens <N>]\n\
         \x20 pfrt_apex_engine bench-bitcos [--rows <R>] [--cols <C>] [--iters <N>]\n\
         \x20 pfrt_apex_engine bench-loopmax <model.pfrt|smoke> [--k-draft 1 --k-verify 8 --tokens 32 --atlas <dir> --adaptive-halt --chain-aware --i2s-fast]\n\
         \x20 pfrt_apex_engine atlas-bench <atlas_dir> [--queries 500 --top-k 4 --n-probe 8]\n\
         \x20 pfrt_apex_engine infer <model.pfrt|smoke> <prompt_ids> [--atlas <dir> --max-tokens 16 --k-draft 1 --k-verify 8 --adaptive-halt --best-of-n 1 --soft-thinking --chain-aware --prm-beam --i2s-fast]\n\
         \x20 pfrt_apex_engine serve <model.pfrt|smoke> [--host 127.0.0.1 --port 8080 --atlas <dir> --threads <N> --unsafe-exec --max-context <N>]\n\
         \x20 pfrt_apex_engine --serve <model.pfrt|smoke> [same flags as serve]\n\
         \n\
         GLOBAL FLAGS:\n\
         \x20 --threads <N>  Worker threads for Rayon pool (default: max(1, available_parallelism - 1))"
    );
}

fn parse_usize_arg(args: &[String], idx: usize, flag: &str) -> Result<usize, String> {
    if idx + 1 >= args.len() {
        return Err(format!("missing value after {}", flag));
    }
    args[idx + 1]
        .parse::<usize>()
        .map_err(|e| format!("invalid integer for {} ('{}'): {}", flag, args[idx + 1], e))
}

fn parse_f32_arg(args: &[String], idx: usize, flag: &str) -> Result<f32, String> {
    if idx + 1 >= args.len() {
        return Err(format!("missing value after {}", flag));
    }
    args[idx + 1]
        .parse::<f32>()
        .map_err(|e| format!("invalid float for {} ('{}'): {}", flag, args[idx + 1], e))
}

fn parse_prompt_ids(raw: &str, vocab_size: usize) -> Result<Vec<usize>, String> {
    let mut ids = Vec::new();
    for part in raw.split(|c: char| c == ',' || c.is_whitespace()) {
        let trimmed = part.trim();
        if trimmed.is_empty() {
            continue;
        }
        let id = trimmed
            .parse::<usize>()
            .map_err(|e| format!("invalid token id '{}': {}", trimmed, e))?;
        if id >= vocab_size {
            return Err(format!(
                "token id {} out of range for vocab_size={}",
                id, vocab_size
            ));
        }
        ids.push(id);
    }
    if ids.is_empty() {
        return Err("prompt_ids must contain at least one integer token id".to_string());
    }
    Ok(ids)
}

fn load_model_or_smoke(spec: &str, unpack_i2s: bool) -> Result<PfrtApexModel, String> {
    let mut model = if spec == "smoke" || spec == "--smoke" {
        PfrtApexModel::new_smoke(42)
    } else {
        PfrtApexModel::load(spec).map_err(|e| format!("failed to load '{}': {}", spec, e))?
    };
    if unpack_i2s {
        model.unpack_bitcos_to_i2s();
    }
    Ok(model)
}

fn load_atlas_bus(dir: &str) -> Result<CrlemAuthorityBus, String> {
    let tier = StaticAtlasTier::open_dir(dir)
        .map_err(|e| format!("failed to open .tfat-v2 atlas '{}': {}", dir, e))?;
    Ok(CrlemAuthorityBus::new(tier, CrlemBusConfig::default()))
}

fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

// ============================================================================
// Subcommand 1: `info <model.pfrt>`
// ============================================================================

fn cmd_info(args: &[String]) -> Result<(), String> {
    if args.is_empty() {
        return Err("usage: pfrt_apex_engine info <model.pfrt>".to_string());
    }
    let path = &args[0];
    let file = PfrtV2File::load(path).map_err(|e| format!("failed to load '{}': {}", path, e))?;
    let payload_aligned = file.verify_64_byte_alignment(false).is_ok();
    let per_tensor_aligned = file.verify_64_byte_alignment(true).is_ok();

    let mut total_params: u64 = 0;
    let mut total_payload_bytes: u64 = 0;
    let mut bitcos_weights: u64 = 0;
    let mut bitcos_stream_bytes: u64 = 0;
    let mut bitcos_total_bytes: u64 = 0;
    let mut dtype_stats: BTreeMap<&'static str, (usize, u64, u64)> = BTreeMap::new();

    for desc in &file.tensors {
        let numel: u64 = desc
            .shape
            .iter()
            .fold(1u64, |acc, &d| acc.saturating_mul(d as u64));
        total_params = total_params.saturating_add(numel);
        total_payload_bytes = total_payload_bytes.saturating_add(desc.nbytes as u64);
        if desc.dtype == PfrtV2Dtype::Bitcos {
            let rows = desc.shape.first().copied().unwrap_or(0) as u64;
            let meta_bytes = (rows + 1) * 8 + rows * 4;
            let total_b = desc.nbytes as u64;
            bitcos_weights = bitcos_weights.saturating_add(numel);
            bitcos_total_bytes = bitcos_total_bytes.saturating_add(total_b);
            bitcos_stream_bytes = bitcos_stream_bytes.saturating_add(total_b.saturating_sub(meta_bytes));
        }
        let entry = dtype_stats
            .entry(desc.dtype.as_str())
            .or_insert((0usize, 0u64, 0u64));
        entry.0 += 1;
        entry.1 = entry.1.saturating_add(numel);
        entry.2 = entry.2.saturating_add(desc.nbytes as u64);
    }

    let bitcos_bpw = if bitcos_weights > 0 {
        (bitcos_stream_bytes as f64) * 8.0 / (bitcos_weights as f64)
    } else {
        0.0
    };
    let bitcos_total_bpw = if bitcos_weights > 0 {
        (bitcos_total_bytes as f64) * 8.0 / (bitcos_weights as f64)
    } else {
        0.0
    };
    let overall_bpw = if total_params > 0 {
        (total_payload_bytes as f64) * 8.0 / (total_params as f64)
    } else {
        0.0
    };

    let cfg = &file.config;
    let hot_v = cfg.hot_vocab_size;
    let cold_v = cfg.cold_vocab_size();
    let hot_pct = if cfg.vocab_size > 0 {
        100.0 * (hot_v as f64) / (cfg.vocab_size as f64)
    } else {
        0.0
    };

    println!("=== PFR-T-Apex .pfrt v2 Checkpoint Info ===");
    println!("File               : {}", path);
    println!("Format / Arch      : v{} / {}", file.format_version, file.arch);
    println!("Base Model ID      : {}", cfg.base_model_id);
    println!(
        "Dimensions         : hidden={} inter={} layers={} heads={}/{} head_dim={}",
        cfg.hidden_size,
        cfg.intermediate_size,
        cfg.num_hidden_layers,
        cfg.num_attention_heads,
        cfg.num_key_value_heads,
        cfg.head_dim
    );
    println!(
        "Recurrence / Atlas : K_base={} K_max={} arloop_W={} sccbb_atoms={} atlas_dim={}",
        cfg.num_loops_base, cfg.max_loops, cfg.arloop_window, cfg.sccbb_n_atoms, cfg.atlas_dim
    );
    println!(
        "FT-LMH Split       : vocab={} -> Hot INT6={} ({:.2}%), Cold INT4={} (tau={:.2})",
        cfg.vocab_size, hot_v, hot_pct, cold_v, cfg.ft_lmh_entropy_threshold
    );
    println!(
        "Boundary Guard     : L0/L{} Q4_G256={} | ResidualKV={}b",
        cfg.num_hidden_layers.saturating_sub(1),
        cfg.boundary_guard_int4,
        cfg.residual_kv_bits
    );
    println!("Tensor Count       : {}", file.tensors.len());
    println!(
        "Total Parameters   : {} ({:.3}M)",
        total_params,
        (total_params as f64) / 1e6
    );
    println!(
        "Payload Size       : {} bytes ({:.2} MiB, overall {:.3} bpw)",
        total_payload_bytes,
        (total_payload_bytes as f64) / (1024.0 * 1024.0),
        overall_bpw
    );
    println!(
        "BITCOS Average BPW : {:.4} bpw stream ({:.4} bpw total w/ row metadata; {} weights in {} bytes)",
        bitcos_bpw, bitcos_total_bpw, bitcos_weights, bitcos_total_bytes
    );
    println!(
        "64-Byte Alignment  : payload_start={} (ok={}) | per_tensor_64B={}",
        file.payload_start, payload_aligned, per_tensor_aligned
    );
    println!("Dtype Breakdown:");
    for (dtype, (count, numel, nbytes)) in &dtype_stats {
        let bpw = if *numel > 0 {
            (*nbytes as f64) * 8.0 / (*numel as f64)
        } else {
            0.0
        };
        println!(
            "  {:8} : {:4} tensors | {:12} elems | {:12} bytes ({:.3} bpw)",
            dtype, count, numel, nbytes, bpw
        );
    }

    println!(
        "JSON: {{\"format_version\":{},\"arch\":\"{}\",\"tensors\":{},\"total_params\":{},\"payload_bytes\":{},\"bitcos_bpw\":{:.4},\"overall_bpw\":{:.4},\"hot_vocab\":{},\"cold_vocab\":{},\"payload_aligned_64\":{},\"per_tensor_aligned_64\":{}}}",
        file.format_version,
        file.arch,
        file.tensors.len(),
        total_params,
        total_payload_bytes,
        bitcos_bpw,
        overall_bpw,
        hot_v,
        cold_v,
        payload_aligned,
        per_tensor_aligned
    );
    Ok(())
}

// ============================================================================
// Subcommand 2: `verify-smoke [--model <pfrt>] [--atlas <dir>] [--loops K] [--tokens N]`
// ============================================================================

fn cmd_verify_smoke(args: &[String]) -> Result<(), String> {
    let mut model_path: Option<String> = None;
    let mut atlas_dir: Option<String> = None;
    let mut k_verify: usize = 8;
    let mut max_tokens: usize = 16;

    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--model" => {
                if i + 1 >= args.len() {
                    return Err("missing value after --model".to_string());
                }
                model_path = Some(args[i + 1].clone());
                i += 2;
            }
            "--atlas" => {
                if i + 1 >= args.len() {
                    return Err("missing value after --atlas".to_string());
                }
                atlas_dir = Some(args[i + 1].clone());
                i += 2;
            }
            "--loops" | "--k-verify" => {
                k_verify = parse_usize_arg(args, i, &args[i])?;
                i += 2;
            }
            "--tokens" => {
                max_tokens = parse_usize_arg(args, i, "--tokens")?;
                i += 2;
            }
            other => return Err(format!("unknown argument to verify-smoke: {}", other)),
        }
    }

    let model = match &model_path {
        Some(p) => PfrtApexModel::load(p).map_err(|e| format!("failed to load '{}': {}", p, e))?,
        None => PfrtApexModel::new_smoke(42),
    };
    let atlas_bus = match &atlas_dir {
        Some(dir) => Some(load_atlas_bus(dir)?),
        None => None,
    };
    let atlas_ref = atlas_bus.as_ref();

    println!("=== PFR-T-Apex Smoke Verification ===");

    // 1. BITCOS + .pfrt v2 round-trip + 64B alignment + BITCOS->I2_S parity
    let bitcos_bpw = model.average_bitcos_bpw();
    let raw_bytes = model
        .to_pfrt_v2_bytes()
        .map_err(|e| format!("to_pfrt_v2_bytes failed: {}", e))?;
    let parsed = PfrtV2File::from_bytes(&raw_bytes)
        .map_err(|e| format!("PfrtV2File::from_bytes failed: {}", e))?;
    parsed
        .verify_64_byte_alignment(true)
        .map_err(|e| format!("64B alignment check failed: {}", e))?;
    let reloaded = PfrtApexModel::from_pfrt_v2(&parsed)
        .map_err(|e| format!("from_pfrt_v2 failed: {}", e))?;

    let mut c_orig = ApexKvCache::new(&model.config);
    let mut c_reld = ApexKvCache::new(&reloaded.config);
    let l_orig = model.forward_token(7, &mut c_orig, 4, false, atlas_ref);
    let l_reld = reloaded.forward_token(7, &mut c_reld, 4, false, atlas_ref);
    let rt_diff = l_orig
        .iter()
        .zip(l_reld.iter())
        .map(|(&a, &b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    if rt_diff != 0.0 {
        return Err(format!(
            "FAIL: .pfrt v2 round-trip max diff {:.3e} != 0",
            rt_diff
        ));
    }

    let mut i2s_model = model.clone();
    i2s_model.unpack_bitcos_to_i2s();
    let mut c_i2s = ApexKvCache::new(&i2s_model.config);
    let l_i2s = i2s_model.forward_token(7, &mut c_i2s, 4, false, atlas_ref);
    let i2s_diff = l_orig
        .iter()
        .zip(l_i2s.iter())
        .map(|(&a, &b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    if i2s_diff > 1e-4 {
        return Err(format!(
            "FAIL: BITCOS vs I2_S max diff {:.3e} > 1e-4",
            i2s_diff
        ));
    }
    println!(
        "[PASS] 1. BITCOS & .pfrt v2: bpw={:.4}, 64B aligned=true, roundtrip_diff={:.2e}, bitcos_vs_i2s_diff={:.2e}",
        bitcos_bpw, rt_diff, i2s_diff
    );

    // 2. FT-LMH Hot INT6 fast path + Cold INT4 entropy-gated fallback
    let h_probe = vec![0.15f32; model.config.hidden_size];
    let ft_auto = model.lm_head.project(&h_probe, false);
    let ft_cold = model.lm_head.project(&h_probe, true);
    let mut hot_only_head = model.lm_head.clone();
    hot_only_head.entropy_threshold = 1.1;
    let ft_hot = hot_only_head.project(&h_probe, false);
    if ft_hot.used_cold_fallback || !ft_cold.used_cold_fallback {
        return Err("FAIL: FT-LMH hot/cold gating did not behave as expected".to_string());
    }
    println!(
        "[PASS] 2. FT-LMH Head: hot_vocab={} (Q6_G256), cold_vocab={} (Q4_G256), probe_entropy={:.4}, auto_cold={}, forced_cold={}, hot_only_cold={}",
        model.config.hot_vocab_size,
        model.config.cold_vocab_size(),
        ft_auto.hot_entropy,
        ft_auto.used_cold_fallback,
        ft_cold.used_cold_fallback,
        ft_hot.used_cold_fallback
    );

    // 3. Zero-Growth ResidualQuant + Mature-V KV Cache & O(1) rollback
    let mut kv = ApexKvCache::new(&model.config);
    for tok in [2usize, 5, 9, 13, 17, 21] {
        let _ = model.forward_token(tok, &mut kv, k_verify, false, atlas_ref);
    }
    let st_k4 = kv.memory_stats(4);
    let st_k8 = kv.memory_stats(8);
    let st_k16 = kv.memory_stats(16);
    if st_k4.total_apex_kv_bytes != st_k8.total_apex_kv_bytes
        || st_k8.total_apex_kv_bytes != st_k16.total_apex_kv_bytes
    {
        return Err("FAIL: Apex KV footprint grew with loop depth K".to_string());
    }
    kv.truncate(3);
    if kv.seq_len() != 3 {
        return Err("FAIL: ApexKvCache::truncate did not roll back to 3".to_string());
    }
    println!(
        "[PASS] 3. Zero-Growth ResidualQuant+Mature-V KV: O(1) bytes={} across K=4/8/16 (savings@K=8 {:.1}%, savings@K=16 {:.1}%), O(1) truncate ok",
        st_k8.total_apex_kv_bytes,
        100.0 * st_k8.savings_vs_naive_fp16,
        100.0 * st_k16.savings_vs_naive_fp16
    );

    // 4. Batch8 LoopFold literal 0.00e0 max diff parity
    let prefix = [3usize, 11, 29];
    let batch8 = [4usize, 8, 12, 16, 20, 24, 28, 32];
    let mut c_ser = ApexKvCache::new(&model.config);
    let mut c_b8 = ApexKvCache::new(&model.config);
    for &t in &prefix {
        let _ = model.forward_token(t, &mut c_ser, k_verify, false, atlas_ref);
        let _ = model.forward_token(t, &mut c_b8, k_verify, false, atlas_ref);
    }
    let mut ser_logits: Vec<Vec<f32>> = Vec::with_capacity(8);
    for &t in &batch8 {
        ser_logits.push(model.forward_token(t, &mut c_ser, k_verify, false, atlas_ref));
    }
    let b8_logits = model.forward_batch8_loopfold(batch8, &mut c_b8, k_verify, false, atlas_ref);
    let mut max_b8_diff = 0.0f32;
    for lane in 0..8 {
        for (&a, &b) in ser_logits[lane].iter().zip(b8_logits[lane].iter()) {
            let d = (a - b).abs();
            if d > max_b8_diff {
                max_b8_diff = d;
            }
        }
    }
    if max_b8_diff != 0.0 {
        return Err(format!(
            "FAIL: Batch8 parity max diff {:.3e} != 0.00e0",
            max_b8_diff
        ));
    }
    println!(
        "[PASS] 4. Batch8 LoopFold Parity (K={}): max_diff={:.2e} across all 8 causal lanes",
        k_verify, max_b8_diff
    );

    // 5. LoopMax + DAS Mature-V exact greedy parity
    let prompt = [1usize, 7, 15, 23];
    let lm_cfg = LoopMaxConfig {
        k_draft: 1,
        k_verify,
        adaptive_halt: false,
        use_mature_v_prefix: true,
        chain_aware: false,
        chain_aware_threshold: CHAIN_AWARE_DEFAULT_THRESHOLD,
    };
    let (serial_toks, _) =
        generate_serial_deep(&model, &prompt, max_tokens, k_verify, false, atlas_ref);
    let lm_res = generate_loopmax(&model, &prompt, max_tokens, lm_cfg, atlas_ref);
    if lm_res.tokens != serial_toks {
        return Err(format!(
            "FAIL: LoopMax greedy parity mismatch:\n  serial ={:?}\n  loopmax={:?}",
            serial_toks, lm_res.tokens
        ));
    }
    println!(
        "[PASS] 5. LoopMax+Mature-V Parity (K_draft=1, K_verify={}, tokens={}): exact_greedy_parity=true, acceptance={:.1}%, verify_steps={}",
        k_verify,
        max_tokens,
        100.0 * lm_res.stats.acceptance_rate,
        lm_res.stats.verify_steps
    );

    // 6. Optional Atlas + TaH2 Reflexive Looping verification
    if let Some(bus) = &atlas_bus {
        let mut c_at = ApexKvCache::new(&model.config);
        let detailed = model.forward_token_detailed(9, &mut c_at, k_verify, true, Some(bus));
        println!(
            "[PASS] 6. Atlas + TaH2 Integration: shards={}, slots={}, loops_executed={}, reflex_triggers={}",
            bus.static_tier().num_shards(),
            bus.static_tier().total_slots(),
            detailed.loops_executed,
            detailed.atlas_reflex_triggers
        );
    }

    println!("ALL SMOKE CHECKS PASSED.");
    Ok(())
}

// ============================================================================
// Subcommand 3: `bench-bitcos [--rows R --cols C --iters N]`
// ============================================================================

fn cmd_bench_bitcos(args: &[String]) -> Result<(), String> {
    let mut rows: usize = 2048;
    let mut cols: usize = 2048;
    let mut iters: usize = 25;

    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--rows" => {
                rows = parse_usize_arg(args, i, "--rows")?;
                i += 2;
            }
            "--cols" => {
                cols = parse_usize_arg(args, i, "--cols")?;
                i += 2;
            }
            "--iters" => {
                iters = parse_usize_arg(args, i, "--iters")?;
                i += 2;
            }
            other => return Err(format!("unknown argument to bench-bitcos: {}", other)),
        }
    }
    if rows == 0 || cols == 0 || cols % BITCOS_BLOCK_WEIGHTS != 0 || iters == 0 {
        return Err("rows > 0, iters > 0, and cols must be a positive multiple of 128".to_string());
    }

    // Generate realistic ~50%-zero ternary matrix
    let mut rng = 0xB17C_0500_2026_1211u64;
    let mut trits = vec![0i8; rows * cols];
    for t in trits.iter_mut() {
        let r = (splitmix64(&mut rng) & 3) as u8;
        *t = match r {
            0 => -1,
            1 => 1,
            _ => 0,
        };
    }
    let row_scales: Vec<f32> = (0..rows)
        .map(|r| 0.04 + 0.0001 * ((r % 31) as f32))
        .collect();

    let w_bitcos = PackedBitcos::pack_from_trits(&trits, rows, cols, &row_scales);
    let w_i2s = PackedI2S::pack_ternary(&trits, rows, cols, 0.05);

    let mut xs = Vec::with_capacity(8);
    for lane in 0..8 {
        let mut v = vec![0.0f32; cols];
        for (j, slot) in v.iter_mut().enumerate() {
            *slot = ((((lane * 37 + j * 13) % 97) as f32) - 48.0) * 0.025;
        }
        xs.push(v);
    }

    // 1. BITCOS block-128 unpack throughput (BMI2 _pdep_u64 + AVX2)
    let blocks_per_row = cols / BITCOS_BLOCK_WEIGHTS;
    let mut block_buf = [0i8; BITCOS_BLOCK_WEIGHTS];
    let mut checksum: i64 = 0;
    let row_offsets = w_bitcos.row_offsets();
    let full_stream = w_bitcos.row_stream();
    let t_unpack = Instant::now();
    for _ in 0..iters {
        for r in 0..rows {
            let start = row_offsets[r] as usize;
            let end = row_offsets[r + 1] as usize;
            let stream = &full_stream[start..end];
            let mut off = 0usize;
            for _ in 0..blocks_per_row {
                let consumed = bitcos_unpack_block128(&stream[off..], &mut block_buf);
                checksum = checksum.wrapping_add(block_buf[0] as i64);
                off += consumed;
            }
        }
    }
    let unpack_s = t_unpack.elapsed().as_secs_f64();
    let total_weights = (rows as f64) * (cols as f64) * (iters as f64);
    let unpack_gweights_s = total_weights / unpack_s / 1e9;

    // 2. i2s_row4_matvec (single-token L3-fast I2_S AVX2 kernel)
    let mut x_q = vec![0i8; cols];
    let q_stats = quantize_act_i8_avx2(&xs[0], None, &mut x_q);
    let mut out1 = vec![0.0f32; rows];
    // Warmup
    i2s_row4_matvec(&w_i2s, &x_q, q_stats.scale, q_stats.y_sum, &mut out1);
    let t_i2s = Instant::now();
    for _ in 0..iters {
        i2s_row4_matvec(&w_i2s, &x_q, q_stats.scale, q_stats.y_sum, &mut out1);
    }
    let i2s_s = t_i2s.elapsed().as_secs_f64();
    let ops1 = 2.0 * (rows as f64) * (cols as f64) * (iters as f64);
    let i2s_gops = ops1 / i2s_s / 1e9;

    // 3. Direct bitcos_matvec (zero-unpack single-token)
    bitcos_matvec(&w_bitcos, &xs[0], None, None, None, &mut out1);
    let t_bc1 = Instant::now();
    for _ in 0..iters {
        bitcos_matvec(&w_bitcos, &xs[0], None, None, None, &mut out1);
    }
    let bc1_s = t_bc1.elapsed().as_secs_f64();
    let bc1_gops = ops1 / bc1_s / 1e9;

    // 4. LoopFold-B8 on I2_S (`loopfold_b8_matvec`)
    let x_refs: [&[f32]; 8] = [
        &xs[0], &xs[1], &xs[2], &xs[3], &xs[4], &xs[5], &xs[6], &xs[7],
    ];
    let mut o0 = vec![0.0f32; rows];
    let mut o1 = vec![0.0f32; rows];
    let mut o2 = vec![0.0f32; rows];
    let mut o3 = vec![0.0f32; rows];
    let mut o4 = vec![0.0f32; rows];
    let mut o5 = vec![0.0f32; rows];
    let mut o6 = vec![0.0f32; rows];
    let mut o7 = vec![0.0f32; rows];
    let phases = [0usize; 8];
    loopfold_b8_matvec(
        &w_i2s,
        x_refs,
        None,
        phases,
        None,
        phases,
        [
            &mut o0, &mut o1, &mut o2, &mut o3, &mut o4, &mut o5, &mut o6, &mut o7,
        ],
    );
    let t_lf_i2s = Instant::now();
    for _ in 0..iters {
        loopfold_b8_matvec(
            &w_i2s,
            x_refs,
            None,
            phases,
            None,
            phases,
            [
                &mut o0, &mut o1, &mut o2, &mut o3, &mut o4, &mut o5, &mut o6, &mut o7,
            ],
        );
    }
    let lf_i2s_s = t_lf_i2s.elapsed().as_secs_f64();
    let ops8 = 8.0 * ops1;
    let lf_i2s_gops = ops8 / lf_i2s_s / 1e9;

    // 5. LoopFold-B8 directly on BITCOS (`bitcos_loopfold_b8_matvec`)
    bitcos_loopfold_b8_matvec(
        &w_bitcos,
        x_refs,
        None,
        phases,
        None,
        phases,
        None,
        [
            &mut o0, &mut o1, &mut o2, &mut o3, &mut o4, &mut o5, &mut o6, &mut o7,
        ],
    );
    let t_lf_bc = Instant::now();
    for _ in 0..iters {
        bitcos_loopfold_b8_matvec(
            &w_bitcos,
            x_refs,
            None,
            phases,
            None,
            phases,
            None,
            [
                &mut o0, &mut o1, &mut o2, &mut o3, &mut o4, &mut o5, &mut o6, &mut o7,
            ],
        );
    }
    let lf_bc_s = t_lf_bc.elapsed().as_secs_f64();
    let lf_bc_gops = ops8 / lf_bc_s / 1e9;

    println!("=== PFR-T-Apex BITCOS + I2_S + LoopFold-B8 CPU Benchmark ===");
    println!(
        "Matrix             : {} x {} ({} iters) | BITCOS {:.4} bpw (total {:.4} bpw w/ metadata) | nnz={}",
        rows,
        cols,
        iters,
        w_bitcos.bits_per_weight(),
        w_bitcos.total_bits_per_weight(),
        w_bitcos.nnz()
    );
    println!(
        "1. BITCOS Unpack   : {:.2} Gweights/s ({:.2} ms total, checksum={})",
        unpack_gweights_s,
        unpack_s * 1000.0,
        checksum
    );
    println!(
        "2. i2s_row4_matvec : {:.2} GOPS ({:.3} ms/call, out[0]={:.4})",
        i2s_gops,
        (i2s_s * 1000.0) / (iters as f64),
        out1[0]
    );
    println!(
        "3. bitcos_matvec   : {:.2} GOPS ({:.3} ms/call)",
        bc1_gops,
        (bc1_s * 1000.0) / (iters as f64)
    );
    println!(
        "4. LoopFold-B8 I2S : {:.2} GOPS ({:.3} ms/8-tok, {:.2}x vs 8x i2s_row4)",
        lf_i2s_gops,
        (lf_i2s_s * 1000.0) / (iters as f64),
        lf_i2s_gops / i2s_gops.max(1e-9)
    );
    println!(
        "5. LoopFold-B8 BC  : {:.2} GOPS ({:.3} ms/8-tok, {:.2}x vs 8x bitcos_matvec, o0[0]={:.4})",
        lf_bc_gops,
        (lf_bc_s * 1000.0) / (iters as f64),
        lf_bc_gops / bc1_gops.max(1e-9),
        o0[0]
    );
    println!(
        "JSON: {{\"rows\":{},\"cols\":{},\"iters\":{},\"bitcos_bpw\":{:.4},\"unpack_gweights_s\":{:.3},\"i2s_row4_gops\":{:.3},\"bitcos_matvec_gops\":{:.3},\"loopfold_b8_i2s_gops\":{:.3},\"loopfold_b8_bitcos_gops\":{:.3}}}",
        rows,
        cols,
        iters,
        w_bitcos.bits_per_weight(),
        unpack_gweights_s,
        i2s_gops,
        bc1_gops,
        lf_i2s_gops,
        lf_bc_gops
    );
    Ok(())
}

// ============================================================================
// Subcommand 4: `bench-loopmax <model.pfrt|smoke> [--k-draft 1 --k-verify 8 --tokens 32]`
// ============================================================================

fn cmd_bench_loopmax(args: &[String]) -> Result<(), String> {
    if args.is_empty() {
        return Err(
            "usage: pfrt_apex_engine bench-loopmax <model.pfrt|smoke> [--k-draft 1 --k-verify 8 --tokens 32 --atlas <dir> --adaptive-halt --chain-aware --chain-threshold 0.55 --i2s-fast]"
                .to_string(),
        );
    }

    let model_spec = &args[0];
    let mut k_draft: usize = 1;
    let mut k_verify: usize = 8;
    let mut max_tokens: usize = 32;
    let mut atlas_dir: Option<String> = None;
    let mut adaptive_halt = false;
    let mut chain_aware = false;
    let mut chain_threshold: f32 = CHAIN_AWARE_DEFAULT_THRESHOLD;
    let mut unpack_i2s = false;

    let mut i = 1usize;
    while i < args.len() {
        match args[i].as_str() {
            "--k-draft" => {
                k_draft = parse_usize_arg(args, i, "--k-draft")?;
                i += 2;
            }
            "--k-verify" => {
                k_verify = parse_usize_arg(args, i, "--k-verify")?;
                i += 2;
            }
            "--tokens" | "--max-tokens" => {
                max_tokens = parse_usize_arg(args, i, &args[i])?;
                i += 2;
            }
            "--atlas" => {
                if i + 1 >= args.len() {
                    return Err("missing value after --atlas".to_string());
                }
                atlas_dir = Some(args[i + 1].clone());
                i += 2;
            }
            "--adaptive-halt" => {
                adaptive_halt = true;
                i += 1;
            }
            "--chain-aware" => {
                chain_aware = true;
                i += 1;
            }
            "--chain-threshold" => {
                chain_threshold = parse_f32_arg(args, i, "--chain-threshold")?;
                i += 2;
            }
            "--i2s-fast" => {
                unpack_i2s = true;
                i += 1;
            }
            other => return Err(format!("unknown argument to bench-loopmax: {}", other)),
        }
    }

    let model = load_model_or_smoke(model_spec, unpack_i2s)?;
    let atlas_bus = match &atlas_dir {
        Some(dir) => Some(load_atlas_bus(dir)?),
        None => None,
    };
    let v = model.config.vocab_size;
    let prompt: Vec<usize> = [1usize, 5, 13, 21, 34, 55]
        .iter()
        .map(|&t| t % v)
        .collect();

    let cfg = LoopMaxConfig {
        k_draft,
        k_verify,
        adaptive_halt,
        use_mature_v_prefix: true,
        chain_aware,
        chain_aware_threshold: chain_threshold,
    };
    let report = benchmark_loopmax(&model, &prompt, max_tokens, cfg, atlas_bus.as_ref());

    println!("=== LoopMax + Training-Free DAS Mature-V Benchmark ===");
    println!(
        "Model              : {} (params={:.2}M, hidden={}, layers={}, i2s_fast={})",
        model_spec,
        (model.total_parameters() as f64) / 1e6,
        model.config.hidden_size,
        model.config.num_hidden_layers,
        unpack_i2s
    );
    println!(
        "Config             : k_draft={} k_verify={} tokens={} adaptive_halt={} mature_v_prefix=true chain_aware={}",
        report.k_draft, report.k_verify, report.max_tokens, report.adaptive_halt, report.chain_aware
    );
    println!(
        "Exact Greedy Parity: {} (serial == loopmax)",
        report.exact_greedy_parity
    );
    println!(
        "Serial Deep (K={:<2}): {:.2} ms ({:.2} tok/s)",
        report.k_verify, report.serial_ms, report.serial_tok_per_sec
    );
    println!(
        "LoopMax + Mature-V : {:.2} ms ({:.2} tok/s) -> {:.2}x speedup",
        report.loopmax_ms, report.loopmax_tok_per_sec, report.speedup
    );
    println!(
        "Speculation Stats  : draft_steps={} verify_steps={} accepted={}/{} ({:.1}%) bonus={} mean_acc/step={:.2}",
        report.draft_steps,
        report.verify_steps,
        report.total_accepted,
        report.total_drafted,
        100.0 * report.acceptance_rate,
        report.bonus_tokens,
        report.mean_accepted_per_verify
    );
    if report.chain_aware {
        println!(
            "Chain-Aware Bandit : threshold={:.2} | final_best_K={} | mean_K={:.2}",
            chain_threshold, report.bandit_selected_k_final, report.bandit_mean_k
        );
    }
    println!(
        "Zero-Growth KV     : apex={}B vs naive_fp16={}B ({:.1}% memory saved)",
        report.kv_stats.total_apex_kv_bytes,
        report.kv_stats.naive_loop_fp16_bytes,
        100.0 * report.kv_stats.savings_vs_naive_fp16
    );
    println!("JSON: {}", report.to_json_string());

    if !report.chain_aware && !report.exact_greedy_parity {
        return Err("LoopMax exact greedy parity check FAILED!".to_string());
    }
    Ok(())
}

// ============================================================================
// Subcommand 5: `atlas-bench <atlas_dir> [--queries 500 --top-k 4 --n-probe 8]`
// ============================================================================

fn cmd_atlas_bench(args: &[String]) -> Result<(), String> {
    if args.is_empty() {
        return Err(
            "usage: pfrt_apex_engine atlas-bench <atlas_dir> [--queries 500 --top-k 4 --n-probe 8]"
                .to_string(),
        );
    }
    let atlas_dir = &args[0];
    let mut n_queries: usize = 500;
    let mut top_k: usize = 4;
    let mut n_probe: usize = 8;

    let mut i = 1usize;
    while i < args.len() {
        match args[i].as_str() {
            "--queries" => {
                n_queries = parse_usize_arg(args, i, "--queries")?;
                i += 2;
            }
            "--top-k" => {
                top_k = parse_usize_arg(args, i, "--top-k")?;
                i += 2;
            }
            "--n-probe" => {
                n_probe = parse_usize_arg(args, i, "--n-probe")?;
                i += 2;
            }
            other => return Err(format!("unknown argument to atlas-bench: {}", other)),
        }
    }
    if n_queries == 0 {
        return Err("--queries must be >= 1".to_string());
    }

    let tier = StaticAtlasTier::open_dir(atlas_dir)
        .map_err(|e| format!("failed to open .tfat-v2 atlas '{}': {}", atlas_dir, e))?;
    let val_dim = tier.val_dim();
    let num_shards = tier.num_shards();
    let total_buckets = tier.total_buckets();
    let total_slots = tier.total_slots();

    // Sample real stored keys from shard 0 for realistic hit queries + micro-benchmark
    let shard0 = tier
        .shards()
        .first()
        .ok_or_else(|| "atlas contains 0 shards".to_string())?;
    let shard0_slots = shard0.n_slots();
    if shard0_slots == 0 {
        return Err("atlas shard 0 contains 0 slots".to_string());
    }

    let anchor_key = shard0.slot_key(0);
    let mut query_keys = Vec::with_capacity(n_queries);
    let mut rng = 0xA71A_5002_2026_1211u64;
    for q in 0..n_queries {
        if q % 2 == 0 {
            let slot = (q * 131) % shard0_slots;
            let mut kb = *shard0.slot_key(slot).as_bytes();
            // Flip 1 bit on half of real queries to exercise near-exact Hamming routing
            kb[q % KEY_BYTES] ^= 1u8 << ((q / KEY_BYTES) & 7);
            query_keys.push(TfatKey256::from_bytes(kb));
        } else {
            let mut kb = [0u8; KEY_BYTES];
            for chunk in kb.chunks_exact_mut(8) {
                let w = splitmix64(&mut rng).to_le_bytes();
                chunk.copy_from_slice(&w);
            }
            query_keys.push(TfatKey256::from_bytes(kb));
        }
    }

    // 1. Raw AVX2 Hamming256 batch scan throughput on contiguous key table
    let batch_slots = shard0_slots.min(4096);
    let mut key_table = Vec::with_capacity(batch_slots * KEY_BYTES);
    for s in 0..batch_slots {
        key_table.extend_from_slice(shard0.slot_key(s).as_bytes());
    }
    let mut dists = vec![0u16; batch_slots];
    scan_hamming256_batch(anchor_key.as_bytes(), &key_table, &mut dists);
    let t_ham = Instant::now();
    let mut ham_checksum: u64 = 0;
    for qk in &query_keys {
        scan_hamming256_batch(qk.as_bytes(), &key_table, &mut dists);
        ham_checksum = ham_checksum.wrapping_add(dists[0] as u64);
    }
    let ham_s = t_ham.elapsed().as_secs_f64();
    let ham_us_per_query = (ham_s * 1e6) / (n_queries as f64);
    let ham_mkeys_per_sec = ((n_queries as f64) * (batch_slots as f64)) / ham_s / 1e6;

    // 2. Full StaticAtlasTier::search (IRQ super-index + RaBitQ pruning + AVX2 Hamming)
    let mut total_hits: usize = 0;
    let t_search = Instant::now();
    for qk in &query_keys {
        let hits = tier.search(qk, top_k, n_probe);
        total_hits += hits.len();
    }
    let search_s = t_search.elapsed().as_secs_f64();
    let search_us = (search_s * 1e6) / (n_queries as f64);
    let search_qps = (n_queries as f64) / search_s;

    // 3. Verify all 4 CRLEM-v2 arbitration paths (StaticFallback, ExactOverride, CalibratedBlend, AntipodalRetract)
    let mut bus_cfg = CrlemBusConfig::default();
    bus_cfg.static_top_k = top_k;
    bus_cfg.static_n_probe = n_probe;
    let mut bus = CrlemAuthorityBus::new(tier, bus_cfg);

    // Path 3: StaticFallback (empty episodic tier)
    let res_static = bus.query(&anchor_key);
    let static_val = res_static.value.clone();
    let ok_static = res_static.path == CrlemArbitrationPath::StaticFallback;

    // Path 1: ExactOverride (hamming <= 16, confidence >= 0.85)
    let ep_override_val = vec![1.25f32; val_dim];
    bus.write_episodic(anchor_key, ep_override_val.clone(), 0.96, 100, "override_test");
    let res_override = bus.query(&anchor_key);
    let ok_override = res_override.path == CrlemArbitrationPath::ExactOverride
        && (res_override.value[0] - 1.25).abs() < 1e-4;

    // Path 2: CalibratedBlend (flip 24 bits -> 16 < hamming=24 <= 48)
    let mut blend_bytes = *anchor_key.as_bytes();
    blend_bytes[0] ^= 0xFF; // 8 bits
    blend_bytes[1] ^= 0xFF; // 16 bits
    blend_bytes[2] ^= 0xFF; // 24 bits
    let blend_key = TfatKey256::from_bytes(blend_bytes);
    let res_blend = bus.query(&blend_key);
    let ok_blend = res_blend.path == CrlemArbitrationPath::CalibratedBlend
        && res_blend.episodic_weight > 0.0
        && res_blend.episodic_weight < 1.0;

    // Path 4: AntipodalRetract (UUE-L subtraction without mutating read-only mmap shards + had_conflict=true)
    bus.retract_episodic(
        anchor_key,
        Some(static_val.clone()),
        0.95,
        200,
        "retract_test",
    );
    let res_retract = bus.query(&anchor_key);
    let tah2_retract = bus.query_for_tah2(&anchor_key);
    let retract_residual_norm: f32 = res_retract
        .value
        .iter()
        .map(|&v| v * v)
        .sum::<f32>()
        .sqrt();
    let ok_retract = res_retract.path == CrlemArbitrationPath::AntipodalRetract
        && res_retract.had_conflict
        && tah2_retract.had_conflict;

    println!("=== .tfat-v2 Static Atlas + CRLEM-v2 4-Path Authority Benchmark ===");
    println!(
        "Atlas Dir          : {} | shards={} buckets={} slots={} val_dim={}",
        atlas_dir, num_shards, total_buckets, total_slots, val_dim
    );
    println!(
        "Acceleration       : IRQ_super={} | RaBitQ_meta={} | BG-DF={}",
        bus.static_tier().has_irq_super(),
        bus.static_tier().has_rabitq_meta(),
        bus.static_tier().has_bg_df()
    );
    println!(
        "AVX2 Hamming Batch : {:.2} us/query ({:.2} Mkeys/s over {} keys, checksum={})",
        ham_us_per_query, ham_mkeys_per_sec, batch_slots, ham_checksum
    );
    println!(
        "Full Atlas Search  : {:.2} us/query ({:.1} QPS, top_k={}, n_probe={}, hits={})",
        search_us, search_qps, top_k, n_probe, total_hits
    );
    println!(
        "CRLEM-v2 4-Path    : StaticFallback={} | ExactOverride={} | CalibratedBlend={} (w={:.3}) | AntipodalRetract={} (had_conflict={}, residual_norm={:.4})",
        ok_static,
        ok_override,
        ok_blend,
        res_blend.episodic_weight,
        ok_retract,
        tah2_retract.had_conflict,
        retract_residual_norm
    );
    println!(
        "JSON: {{\"shards\":{},\"buckets\":{},\"slots\":{},\"val_dim\":{},\"hamming_us\":{:.3},\"hamming_mkeys_s\":{:.3},\"search_us\":{:.3},\"search_qps\":{:.2},\"crlem_static_fallback\":{},\"crlem_exact_override\":{},\"crlem_calibrated_blend\":{},\"crlem_antipodal_retract\":{},\"tah2_had_conflict\":{}}}",
        num_shards,
        total_buckets,
        total_slots,
        val_dim,
        ham_us_per_query,
        ham_mkeys_per_sec,
        search_us,
        search_qps,
        ok_static,
        ok_override,
        ok_blend,
        ok_retract,
        tah2_retract.had_conflict
    );

    if !(ok_static && ok_override && ok_blend && ok_retract) {
        return Err("CRLEM-v2 4-path arbitration verification FAILED!".to_string());
    }
    Ok(())
}

// ============================================================================
// Subcommand 6: `infer <model.pfrt|smoke> <prompt_ids> [--atlas <dir> --max-tokens 16]`
// ============================================================================

fn cmd_infer(args: &[String]) -> Result<(), String> {
    if args.len() < 2 {
        return Err(
            "usage: pfrt_apex_engine infer <model.pfrt|smoke> <prompt_ids> [--atlas <dir> --max-tokens 16 --k-draft 1 --k-verify 8 --adaptive-halt --best-of-n 1 --soft-thinking --chain-aware --chain-threshold 0.55 --prm-beam --i2s-fast]"
                .to_string(),
        );
    }

    let model_spec = &args[0];
    let prompt_raw = &args[1];
    let mut atlas_dir: Option<String> = None;
    let mut max_tokens: usize = 16;
    let mut k_draft: usize = 1;
    let mut k_verify: usize = 8;
    let mut adaptive_halt = false;
    let mut best_of_n: usize = 1;
    let mut soft_thinking = false;
    let mut soft_temp: f32 = 0.7;
    let mut soft_top_k: usize = 8;
    let mut cold_entropy: f32 = 0.25;
    let mut chain_aware = false;
    let mut chain_threshold: f32 = CHAIN_AWARE_DEFAULT_THRESHOLD;
    let mut prm_beam = false;
    let mut unpack_i2s = false;

    let mut i = 2usize;
    while i < args.len() {
        match args[i].as_str() {
            "--atlas" => {
                if i + 1 >= args.len() {
                    return Err("missing value after --atlas".to_string());
                }
                atlas_dir = Some(args[i + 1].clone());
                i += 2;
            }
            "--max-tokens" | "--tokens" => {
                max_tokens = parse_usize_arg(args, i, &args[i])?;
                i += 2;
            }
            "--k-draft" => {
                k_draft = parse_usize_arg(args, i, "--k-draft")?;
                i += 2;
            }
            "--k-verify" | "--loops" => {
                k_verify = parse_usize_arg(args, i, &args[i])?;
                i += 2;
            }
            "--adaptive-halt" => {
                adaptive_halt = true;
                i += 1;
            }
            "--best-of-n" => {
                best_of_n = parse_usize_arg(args, i, "--best-of-n")?;
                i += 2;
            }
            "--soft-thinking" => {
                soft_thinking = true;
                i += 1;
            }
            "--soft-temp" => {
                soft_temp = parse_f32_arg(args, i, "--soft-temp")?;
                i += 2;
            }
            "--soft-top-k" => {
                soft_top_k = parse_usize_arg(args, i, "--soft-top-k")?;
                i += 2;
            }
            "--cold-entropy" => {
                cold_entropy = parse_f32_arg(args, i, "--cold-entropy")?;
                i += 2;
            }
            "--chain-aware" => {
                chain_aware = true;
                i += 1;
            }
            "--chain-threshold" => {
                chain_threshold = parse_f32_arg(args, i, "--chain-threshold")?;
                i += 2;
            }
            "--prm-beam" => {
                prm_beam = true;
                i += 1;
            }
            "--i2s-fast" => {
                unpack_i2s = true;
                i += 1;
            }
            other => return Err(format!("unknown argument to infer: {}", other)),
        }
    }

    let model = load_model_or_smoke(model_spec, unpack_i2s)?;
    let prompt = parse_prompt_ids(prompt_raw, model.config.vocab_size)?;
    let atlas_bus = match &atlas_dir {
        Some(dir) => Some(load_atlas_bus(dir)?),
        None => None,
    };

    println!("=== PFR-T-Apex Inference ===");
    println!(
        "Model     : {} (vocab={}, hidden={}, layers={})",
        model_spec, model.config.vocab_size, model.config.hidden_size, model.config.num_hidden_layers
    );
    println!("Prompt IDs: {:?}", prompt);
    if let Some(bus) = &atlas_bus {
        println!(
            "Atlas     : active ({} shards, {} slots)",
            bus.static_tier().num_shards(),
            bus.static_tier().total_slots()
        );
    }

    if prm_beam {
        let n_beam = if best_of_n > 1 { best_of_n } else { 4 };
        let cfg = PrmBeamConfig {
            n_samples: n_beam,
            k_verify,
            adaptive_halt,
            temperature: 0.7,
            top_k: 8,
            seed: 42,
            sandbox_pass_bonus: 3.0,
            sandbox_fail_penalty: 0.05,
            lprm_seed: 2026,
        };
        let res = verify_best_of_n_prm(&model, &prompt, max_tokens, cfg, None, atlas_bus.as_ref(), |_| None);
        println!(
            "Mode      : L-PRM Best-of-N Beam Reranker (n={}, lprm_params={}, mean_score={:.2} us, winner=#{}, weight={:.3}/{:.3}, {:.2} ms)",
            n_beam,
            res.lprm_param_count,
            res.mean_lprm_score_us,
            res.winning_candidate_idx,
            res.winning_vote_weight,
            res.total_vote_weight,
            res.elapsed_ms
        );
        println!("Output IDs: {:?}", res.winning_tokens);
    } else if soft_thinking {
        let cfg = SoftThinkingConfig {
            k_loops: k_verify,
            adaptive_halt,
            top_k: soft_top_k,
            temperature: soft_temp,
            cold_entropy_threshold: cold_entropy,
        };
        let res = model.generate_soft_thinking(&prompt, max_tokens, cfg, atlas_bus.as_ref());
        println!(
            "Mode      : Soft Thinking + Cold-Collapse Snap (k_loops={}, top_k={}, temp={:.2}, cold_tau={:.2})",
            k_verify, soft_top_k, soft_temp, cold_entropy
        );
        println!("Output IDs: {:?}", res.tokens);
        println!(
            "Telemetry : {:.2} ms | continuous_steps={} | snapped_steps={} | mean_entropy={:.4}",
            res.elapsed_ms, res.continuous_steps, res.snapped_steps, res.mean_entropy
        );
    } else if best_of_n > 1 {
        let cfg = BestOfNConfig {
            n_samples: best_of_n,
            k_draft,
            k_verify,
            adaptive_halt,
            use_mature_v_prefix: true,
            temperature: 0.7,
            top_k: 8,
            seed: 42,
        };
        let res = verify_best_of_n(&model, &prompt, max_tokens, cfg, atlas_bus.as_ref());
        println!(
            "Mode      : verify_best_of_n (maj@{}, votes={}/{}, agreement={:.1}%, {:.2} ms)",
            res.n_samples,
            res.consensus_votes,
            res.n_samples,
            100.0 * res.agreement_ratio,
            res.elapsed_ms
        );
        println!("Output IDs: {:?}", res.consensus_tokens);
    } else {
        let cfg = LoopMaxConfig {
            k_draft,
            k_verify,
            adaptive_halt,
            use_mature_v_prefix: true,
            chain_aware,
            chain_aware_threshold: chain_threshold,
        };
        let res = generate_loopmax(&model, &prompt, max_tokens, cfg, atlas_bus.as_ref());
        println!(
            "Mode      : LoopMax+Mature-V (k_draft={}, k_verify={}, adaptive_halt={}, chain_aware={})",
            k_draft, k_verify, adaptive_halt, chain_aware
        );
        println!("Output IDs: {:?}", res.tokens);
        if res.stats.chain_aware {
            println!(
                "Telemetry : {:.2} ms ({:.2} tok/s) | acceptance={:.1}% ({}/{}) | verify_steps={} | bandit_K={} (mean={:.2}) | kv_savings={:.1}%",
                res.stats.elapsed_ms,
                res.stats.tokens_per_sec,
                100.0 * res.stats.acceptance_rate,
                res.stats.total_accepted,
                res.stats.total_drafted,
                res.stats.verify_steps,
                res.stats.bandit_selected_k_final,
                res.stats.bandit_mean_k,
                100.0 * res.stats.kv_stats.savings_vs_naive_fp16
            );
        } else {
            println!(
                "Telemetry : {:.2} ms ({:.2} tok/s) | acceptance={:.1}% ({}/{}) | verify_steps={} | kv_savings={:.1}%",
                res.stats.elapsed_ms,
                res.stats.tokens_per_sec,
                100.0 * res.stats.acceptance_rate,
                res.stats.total_accepted,
                res.stats.total_drafted,
                res.stats.verify_steps,
                100.0 * res.stats.kv_stats.savings_vs_naive_fp16
            );
        }
    }

    Ok(())
}

// ============================================================================
// Subcommand 7: `serve` / `--serve` (Pure-Rust OpenAI HTTP/SSE Local Server)
// ============================================================================

fn parse_u16_arg(args: &[String], idx: usize, flag: &str) -> Result<u16, String> {
    if idx + 1 >= args.len() {
        return Err(format!("missing value after {}", flag));
    }
    args[idx + 1]
        .parse::<u16>()
        .map_err(|e| format!("invalid port for {} ('{}'): {}", flag, args[idx + 1], e))
}

fn configure_rayon_pool(threads: usize) {
    let _ = rayon::ThreadPoolBuilder::new()
        .num_threads(threads.max(1))
        .build_global();
}

fn derive_model_id(spec: &str) -> String {
    if spec == "smoke" || spec == "--smoke" {
        return "pfr-t-apex-smoke".to_string();
    }
    Path::new(spec)
        .file_stem()
        .and_then(|s| s.to_str())
        .filter(|s| !s.is_empty())
        .map(|s| s.to_string())
        .unwrap_or_else(|| "pfr-t-apex-3b".to_string())
}

fn cmd_serve(args: &[String], configured_threads: usize) -> Result<(), String> {
    if args.is_empty() {
        return Err(
            "usage: pfrt_apex_engine serve <model.pfrt|smoke> [--host 127.0.0.1 --port 8080 --atlas <dir> --threads <N> --unsafe-exec --max-context <N>]"
                .to_string(),
        );
    }

    let model_spec = &args[0];
    let mut cfg = ServeConfig::default();
    cfg.model_id = derive_model_id(model_spec);
    cfg.threads = configured_threads.max(1);
    let mut atlas_dir: Option<String> = None;
    let mut unpack_i2s = false;

    let mut i = 1usize;
    while i < args.len() {
        match args[i].as_str() {
            "--host" => {
                if i + 1 >= args.len() {
                    return Err("missing value after --host".to_string());
                }
                cfg.host = args[i + 1].clone();
                i += 2;
            }
            "--port" => {
                cfg.port = parse_u16_arg(args, i, "--port")?;
                i += 2;
            }
            "--atlas" => {
                if i + 1 >= args.len() {
                    return Err("missing value after --atlas".to_string());
                }
                atlas_dir = Some(args[i + 1].clone());
                i += 2;
            }
            "--threads" => {
                let t = parse_usize_arg(args, i, "--threads")?;
                if t == 0 {
                    return Err("--threads must be >= 1".to_string());
                }
                cfg.threads = t;
                i += 2;
            }
            "--unsafe-exec" => {
                cfg.unsafe_exec = true;
                i += 1;
            }
            "--max-context" => {
                let mc = parse_usize_arg(args, i, "--max-context")?;
                if mc == 0 {
                    return Err("--max-context must be >= 1".to_string());
                }
                cfg.max_context_len = mc;
                i += 2;
            }
            "--i2s-fast" => {
                unpack_i2s = true;
                i += 1;
            }
            other => return Err(format!("unknown argument to serve: {}", other)),
        }
    }

    // Validate loopback-only bind policy before loading weights
    let _ = cfg.validate_bind_addr()?;

    let t_boot = Instant::now();
    let model = Arc::new(load_model_or_smoke(model_spec, unpack_i2s)?);
    let atlas = match &atlas_dir {
        Some(dir) => Some(Arc::new(load_atlas_bus(dir)?)),
        None => None,
    };
    cfg.cold_start_ms = t_boot.elapsed().as_secs_f64() * 1000.0;

    if cfg.cold_start_ms >= 300.0 {
        eprintln!(
            "warning: cold-start load took {:.2} ms (>= 300 ms target) on backend={}",
            cfg.cold_start_ms,
            active_simd_backend_name()
        );
    }

    run_serve(model, atlas, cfg)
}

/// Extract optional `--threads <N>` from raw CLI arguments so all subcommands default cleanly
/// to `default_worker_threads() = max(1, available_parallelism - 1)` without freezing UI.
fn extract_threads_flag(raw_args: &[String]) -> Result<(usize, Vec<String>), String> {
    let mut threads = default_worker_threads();
    let mut filtered = Vec::with_capacity(raw_args.len());
    let mut i = 0usize;
    while i < raw_args.len() {
        if raw_args[i] == "--threads" {
            let t = parse_usize_arg(raw_args, i, "--threads")?;
            if t == 0 {
                return Err("--threads must be >= 1".to_string());
            }
            threads = t;
            i += 2;
        } else {
            filtered.push(raw_args[i].clone());
            i += 1;
        }
    }
    Ok((threads, filtered))
}

fn main() {
    let raw_args: Vec<String> = env::args().collect();
    if raw_args.len() < 2 {
        print_usage();
        process::exit(1);
    }

    let (threads, sub_args) = match extract_threads_flag(&raw_args[1..]) {
        Ok(parsed) => parsed,
        Err(err) => {
            eprintln!("error: {}", err);
            process::exit(1);
        }
    };
    if sub_args.is_empty() {
        print_usage();
        process::exit(1);
    }

    configure_rayon_pool(threads);

    let result = match sub_args[0].as_str() {
        "info" => cmd_info(&sub_args[1..]),
        "verify-smoke" => cmd_verify_smoke(&sub_args[1..]),
        "bench-bitcos" => cmd_bench_bitcos(&sub_args[1..]),
        "bench-loopmax" => cmd_bench_loopmax(&sub_args[1..]),
        "atlas-bench" => cmd_atlas_bench(&sub_args[1..]),
        "infer" => cmd_infer(&sub_args[1..]),
        "serve" | "--serve" => cmd_serve(&sub_args[1..], threads),
        "-h" | "--help" | "help" => {
            print_usage();
            Ok(())
        }
        other => Err(format!("unknown subcommand '{}'", other)),
    };

    if let Err(err) = result {
        eprintln!("error: {}", err);
        process::exit(1);
    }
}
