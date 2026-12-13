// PFR-T-Apex-3B (.pfrt v2.5) Fused Apple Silicon Metal Shading Language v3.1 Kernels
// Targets: Apple Silicon M1–M5 Max unified-memory GPUs (32-lane simdgroup execution)
// Maintainer: l4rp7
//
// Wire-format parity:
//   - I2_S 128-weight interleaved 2-bit ternary (python/apex/quant_ops.py, rust/src/simd_v2.rs)
//   - BITCOS 1.485-bit presence bitmap + compacted sign stream (PackedBitcos)
//   - SC-CBB 20-atom 3-factor XOR 1-bit virtual phase bank (BIT1 LSB-first, bit=1 => -1.0)
//   - DTR-1% salient-column dual-trit add/sub residual + LP-DST diagonal gain epilogue
//   - Kv4RlBlock INT8 sink/recent + INT4 biased-by-8 nibble bulk + IEEE-754 binary16 scales
//   - Unified-memory zero-copy Copy-on-Write (CoW) shared prefix + per-beam suffix KV attention

#include <metal_stdlib>
using namespace metal;

// === PFRT_METAL_HELPERS_START ===

// Feature bitflags shared across I2_S and BITCOS linear kernels.
constant uint PFRT_FLAG_PREQUANT_I8  = 1u << 0; // Use pre-quantized int8 x_q + y_sum exact AVX2 path
constant uint PFRT_FLAG_IN_SCCBB     = 1u << 1; // Apply input SC-CBB 3-factor XOR sign fold
constant uint PFRT_FLAG_OUT_SCCBB    = 1u << 2; // Apply output SC-CBB 3-factor XOR sign fold
constant uint PFRT_FLAG_ROW_RATIOS   = 1u << 3; // Multiply base projection by row_ratios[r]
constant uint PFRT_FLAG_LP_DST       = 1u << 4; // Multiply fused output by lp_dst_gains[beam, r]
constant uint PFRT_FLAG_DTR_1PCT     = 1u << 5; // Add fused DTR-1% salient-column residual

// Feature bitflags for Kv4RlBlock CoW attention kernel.
constant uint PFRT_KV4_FLAG_INT8_Q   = 1u << 0; // Symmetric int8 query dot matching Rust AVX2 path

// Constants matching CONTRACT_APEX_V2.md & rust/src/simd_v2.rs
constant uint PFRT_I2S_BLOCK_WEIGHTS    = 128u;
constant uint PFRT_I2S_BLOCK_BYTES      = 32u;
constant uint PFRT_BITCOS_BLOCK_WEIGHTS = 128u;
constant uint PFRT_BITCOS_BITMAP_BYTES  = 16u;
constant uint PFRT_SIMD_WIDTH           = 32u;
constant uint PFRT_SG_PER_TG            = 4u;
constant uint PFRT_BATCH_TILE           = 8u;
constant uint PFRT_MAX_HEAD_DIM         = 256u;

struct PfrtI2sParams {
    uint  rows;
    uint  cols;
    uint  batch;            // Supported B in [1..32] (Best-of-N TTT beams)
    float w_scale;          // Global I2_S tensor scale
    uint  in_atom_stride;   // Bytes per SC-CBB input atom (cols / 8)
    uint  out_atom_stride;  // Bytes per SC-CBB output atom (rows / 8)
    uint  n_sal;            // Number of DTR-1% salient columns (0 if disabled)
    uint  flags;            // Bitmask of PFRT_FLAG_*
};

struct PfrtBitcosParams {
    uint  rows;
    uint  cols;
    uint  batch;            // Supported B in [1..32]
    uint  stream_len;       // Exact byte length of BITCOS row_stream (bounds-safe raw mmap)
    uint  in_atom_stride;   // Bytes per SC-CBB input atom (cols / 8)
    uint  out_atom_stride;  // Bytes per SC-CBB output atom (rows / 8)
    uint  n_sal;            // Number of DTR-1% salient columns (0 if disabled)
    uint  flags;            // Bitmask of PFRT_FLAG_*
};

struct PfrtKv4CowParams {
    uint  batch;            // Number of Best-of-N beams (1..32)
    uint  n_q_heads;        // Query head count (e.g., 48 for Apex-3B)
    uint  n_kv_heads;       // KV head count (e.g., 8 for Apex-3B GQA 6:1)
    uint  head_dim;         // Even head dimension (<= 256, e.g., 128)
    uint  prefix_len;       // Shared immutable CoW prompt length (0 B duplicated across beams)
    uint  suffix_len;       // Per-beam generated suffix length
    uint  prefix_sink;      // Kv4RlBlock sink_tokens for shared prefix slab
    uint  prefix_recent;    // Kv4RlBlock recent_tokens for shared prefix slab
    uint  suffix_sink;      // Kv4RlBlock sink_tokens for per-beam suffix slab
    uint  suffix_recent;    // Kv4RlBlock recent_tokens for per-beam suffix slab
    uint  prefix_prot_rows; // Number of INT8 protected rows per KV head in prefix slab
    uint  prefix_bulk_rows; // Number of INT4 bulk rows per KV head in prefix slab
    uint  suffix_prot_rows; // Number of INT8 protected rows per KV head in suffix slab
    uint  suffix_bulk_rows; // Number of INT4 bulk rows per KV head in suffix slab
    float inv_sqrt_d;       // 1.0 / sqrt(head_dim)
    uint  flags;            // Bitmask of PFRT_KV4_FLAG_*
};

// Alignment-safe little-endian uint32 load from arbitrary byte offset in device memory.
inline uint pfrt_load_u32_le(device const uchar* base, ulong off, ulong limit) {
    uint b0 = (off + 0ul < limit) ? uint(base[off + 0ul]) : 0u;
    uint b1 = (off + 1ul < limit) ? uint(base[off + 1ul]) : 0u;
    uint b2 = (off + 2ul < limit) ? uint(base[off + 2ul]) : 0u;
    uint b3 = (off + 3ul < limit) ? uint(base[off + 3ul]) : 0u;
    return b0 | (b1 << 8u) | (b2 << 16u) | (b3 << 24u);
}

// Branchless bit extraction from a 128-bit compacted BITCOS sign buffer (s0..s3).
inline uint pfrt_extract_bit128(uint s0, uint s1, uint s2, uint s3, uint bit_idx) {
    uint clamped = min(bit_idx, 127u);
    uint word_id = clamped >> 5u;
    uint bit_off = clamped & 31u;
    uint word = (word_id == 0u) ? s0 : ((word_id == 1u) ? s1 : ((word_id == 2u) ? s2 : s3));
    return (word >> bit_off) & 1u;
}

// Branchless BITCOS single-weight decode using hardware popcount prefix rank:
//   present == 0 => 0
//   present == 1, sign_bit == 1 => +1
//   present == 1, sign_bit == 0 => -1
inline int pfrt_bitcos_decode_trit(
    uint mask_word,
    uint lane,
    uint base_rank,
    uint s0,
    uint s1,
    uint s2,
    uint s3
) {
    uint present = (mask_word >> lane) & 1u;
    uint prefix_mask = (1u << lane) - 1u;
    uint sign_rank = base_rank + popcount(mask_word & prefix_mask);
    uint sign_bit = pfrt_extract_bit128(s0, s1, s2, s3, sign_rank);
    return int(present) * (int(sign_bit << 1u) - 1);
}

// Live 3-factor XOR SC-CBB sign evaluation (BIT1 LSB-first: bit == 1 => -1.0f, 0 => +1.0f).
inline bool pfrt_sccbb_is_neg(
    device const uchar* atoms,
    uint atom_stride,
    uint i0,
    uint i1,
    uint i2,
    uint idx
) {
    uint byte_idx = idx >> 3u;
    uint bit_idx  = idx & 7u;
    uchar x = atoms[i0 * atom_stride + byte_idx]
            ^ atoms[i1 * atom_stride + byte_idx]
            ^ atoms[i2 * atom_stride + byte_idx];
    return (((x >> bit_idx) & 1u) != 0u);
}

inline float pfrt_sccbb_sign(
    device const uchar* atoms,
    uint atom_stride,
    uint i0,
    uint i1,
    uint i2,
    uint idx
) {
    return pfrt_sccbb_is_neg(atoms, atom_stride, i0, i1, i2, idx) ? -1.0f : 1.0f;
}

// Decode a single Kv4RlBlock element pair (2*p, 2*p+1) from either protected INT8
// (sink/recent) or bulk nibble-packed INT4 (biased by +8 into [1..15]).
inline int2 pfrt_kv4_load_pair(
    device const char*  prot_i8,
    device const uchar* bulk_u4,
    uint t,
    uint seq_len,
    uint sink_tokens,
    uint recent_tokens,
    uint head_dim,
    uint half_dim,
    uint p
) {
    uint bulk_start = min(sink_tokens, seq_len);
    uint eff_recent = min(recent_tokens, seq_len - bulk_start);
    uint bulk_end   = seq_len - eff_recent;

    if (t < bulk_start || t >= bulk_end) {
        uint prot_row = (t < bulk_start) ? t : (bulk_start + (t - bulk_end));
        ulong base = ulong(prot_row) * ulong(head_dim) + ulong(2u * p);
        return int2(int(prot_i8[base]), int(prot_i8[base + 1ul]));
    } else {
        uint bulk_row = t - bulk_start;
        uchar packed = bulk_u4[ulong(bulk_row) * ulong(half_dim) + ulong(p)];
        int q0 = int(packed & 0x0Fu) - 8;
        int q1 = int((packed >> 4u) & 0x0Fu) - 8;
        return int2(q0, q1);
    }
}

// === PFRT_METAL_HELPERS_END ===

// ============================================================================
// Kernel 1: pfrt_i2s_loopfold_b8_metal
// ============================================================================
// 32-lane simdgroup fused I2_S 128-weight interleaved 2-bit unpack + batched
// B=1..32 Best-of-N GEMV/GEMM with threadgroup activation caching + inline
// SC-CBB 3-factor XOR phase folding + DTR-1% salient-column residual + LP-DST
// diagonal gain epilogue.
//
// Dispatch geometry:
//   threads_per_threadgroup = (128, 1, 1)  [4 simdgroups x 32 lanes = 4 rows/TG]
//   threadgroups_per_grid   = (ceil(rows / 4), 1, 1)
kernel void pfrt_i2s_loopfold_b8_metal(
    device const uchar*      w_i2s          [[buffer(0)]],
    device const float*      x_batch        [[buffer(1)]],
    device const char*       x_q_batch      [[buffer(2)]],
    device const float*      x_scales       [[buffer(3)]],
    device const int*        x_ysums        [[buffer(4)]],
    device const uchar*      in_atoms       [[buffer(5)]],
    device const uint*       in_triples     [[buffer(6)]],
    device const uchar*      out_atoms      [[buffer(7)]],
    device const uint*       out_triples    [[buffer(8)]],
    device const float*      row_ratios     [[buffer(9)]],
    device const float*      lp_dst_gains   [[buffer(10)]],
    device const uint*       dtr_cols       [[buffer(11)]],
    device const char*       dtr_q2         [[buffer(12)]],
    device const float*      dtr_s2         [[buffer(13)]],
    device float*            y_out          [[buffer(14)]],
    constant PfrtI2sParams&  p              [[buffer(15)]],
    uint                     tg_id          [[threadgroup_position_in_grid]],
    uint                     tid_in_tg      [[thread_position_in_threadgroup]],
    uint                     lane           [[thread_index_in_simdgroup]],
    uint                     sg_id          [[simdgroup_index_in_threadgroup]]
) {
    // Cooperative threadgroup cache for up to 8 beams x 128-weight I2_S block.
    threadgroup float tg_x_f32[PFRT_BATCH_TILE][PFRT_I2S_BLOCK_WEIGHTS];
    threadgroup char  tg_x_i8[PFRT_BATCH_TILE][PFRT_I2S_BLOCK_WEIGHTS];

    const uint row = tg_id * PFRT_SG_PER_TG + sg_id;
    const bool row_valid = (row < p.rows);
    const uint n_blocks = p.cols / PFRT_I2S_BLOCK_WEIGHTS;
    const ulong row_bytes = ulong(n_blocks) * ulong(PFRT_I2S_BLOCK_BYTES);
    const ulong w_row_base = row_valid ? (ulong(row) * row_bytes) : 0ul;

    const bool use_prequant = (p.flags & PFRT_FLAG_PREQUANT_I8) != 0u;
    const bool use_in_sc    = (p.flags & PFRT_FLAG_IN_SCCBB)    != 0u;
    const bool use_out_sc   = (p.flags & PFRT_FLAG_OUT_SCCBB)   != 0u;
    const bool use_ratios   = (p.flags & PFRT_FLAG_ROW_RATIOS)  != 0u;
    const bool use_lp_dst   = (p.flags & PFRT_FLAG_LP_DST)      != 0u;
    const bool use_dtr      = ((p.flags & PFRT_FLAG_DTR_1PCT)   != 0u) && (p.n_sal > 0u);

    // Tile across B=1..32 beams in spill-free LoopFold-B8 sub-batches (<= 8 accumulators).
    for (uint b_base = 0u; b_base < p.batch; b_base += PFRT_BATCH_TILE) {
        const uint tile_b = min(PFRT_BATCH_TILE, p.batch - b_base);

        int   acc_i32[PFRT_BATCH_TILE];
        float acc_f32[PFRT_BATCH_TILE];
        for (uint l = 0u; l < PFRT_BATCH_TILE; ++l) {
            acc_i32[l] = 0;
            acc_f32[l] = 0.0f;
        }

        for (uint blk = 0u; blk < n_blocks; ++blk) {
            const uint col_base = blk * PFRT_I2S_BLOCK_WEIGHTS;

            // All 128 threads in the threadgroup cooperatively cache 128 activations per beam
            // and apply inline SC-CBB 3-factor XOR phase folding once per block.
            for (uint l = 0u; l < tile_b; ++l) {
                const uint beam = b_base + l;
                const uint col = col_base + tid_in_tg;
                if (use_prequant) {
                    tg_x_i8[l][tid_in_tg] = x_q_batch[ulong(beam) * ulong(p.cols) + ulong(col)];
                } else {
                    float xv = x_batch[ulong(beam) * ulong(p.cols) + ulong(col)];
                    if (use_in_sc) {
                        uint i0 = in_triples[beam * 3u + 0u];
                        uint i1 = in_triples[beam * 3u + 1u];
                        uint i2 = in_triples[beam * 3u + 2u];
                        xv *= pfrt_sccbb_sign(in_atoms, p.in_atom_stride, i0, i1, i2, col);
                    }
                    tg_x_f32[l][tid_in_tg] = xv;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (row_valid) {
                // Exact BitNet I2_S 128-weight interleaved layout:
                // byte[lane] holds [w[lane], w[lane+32], w[lane+64], w[lane+96]] in bits [7:6, 5:4, 3:2, 1:0].
                uchar packed = w_i2s[w_row_base + ulong(blk) * ulong(PFRT_I2S_BLOCK_BYTES) + ulong(lane)];
                int u0 = int((packed >> 6u) & 0x03u);
                int u1 = int((packed >> 4u) & 0x03u);
                int u2 = int((packed >> 2u) & 0x03u);
                int u3 = int( packed        & 0x03u);

                if (use_prequant) {
                    // Exact integer sum of u2 * x_q (y_sum cancelled in epilogue, matching Rust AVX2).
                    for (uint l = 0u; l < tile_b; ++l) {
                        int x0 = int(tg_x_i8[l][lane +  0u]);
                        int x1 = int(tg_x_i8[l][lane + 32u]);
                        int x2 = int(tg_x_i8[l][lane + 64u]);
                        int x3 = int(tg_x_i8[l][lane + 96u]);
                        acc_i32[l] += u0 * x0 + u1 * x1 + u2 * x2 + u3 * x3;
                    }
                } else {
                    float q0 = float(u0 - 1);
                    float q1 = float(u1 - 1);
                    float q2 = float(u2 - 1);
                    float q3 = float(u3 - 1);
                    for (uint l = 0u; l < tile_b; ++l) {
                        acc_f32[l] += q0 * tg_x_f32[l][lane +  0u]
                                    + q1 * tg_x_f32[l][lane + 32u]
                                    + q2 * tg_x_f32[l][lane + 64u]
                                    + q3 * tg_x_f32[l][lane + 96u];
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        // Hardware 32-lane simdgroup reduction + fused DTR-1% + SC-CBB + row_ratios + LP-DST epilogue.
        if (row_valid) {
            const float ratio = use_ratios ? row_ratios[row] : 1.0f;
            const float s2 = use_dtr ? dtr_s2[row] : 0.0f;
            const ulong dtr_row_base = use_dtr ? (ulong(row) * ulong(p.n_sal)) : 0ul;

            for (uint l = 0u; l < tile_b; ++l) {
                const uint beam = b_base + l;
                float base_val = 0.0f;
                if (use_prequant) {
                    int total_i32 = simd_sum(acc_i32[l]);
                    base_val = float(total_i32 - x_ysums[beam]) * (p.w_scale * x_scales[beam]);
                } else {
                    float total_f32 = simd_sum(acc_f32[l]);
                    base_val = total_f32 * p.w_scale;
                }

                // Parallel simdgroup DTR-1% salient-column add/sub residual (no multiplications).
                float dtr_partial = 0.0f;
                if (use_dtr) {
                    uint i0 = use_in_sc ? in_triples[beam * 3u + 0u] : 0u;
                    uint i1 = use_in_sc ? in_triples[beam * 3u + 1u] : 0u;
                    uint i2 = use_in_sc ? in_triples[beam * 3u + 2u] : 0u;
                    for (uint j = lane; j < p.n_sal; j += PFRT_SIMD_WIDTH) {
                        int q2 = int(dtr_q2[dtr_row_base + ulong(j)]);
                        if (q2 != 0) {
                            uint col = dtr_cols[j];
                            float xv = x_batch[ulong(beam) * ulong(p.cols) + ulong(col)];
                            if (use_in_sc) {
                                xv *= pfrt_sccbb_sign(in_atoms, p.in_atom_stride, i0, i1, i2, col);
                            }
                            dtr_partial += (q2 > 0) ? xv : -xv;
                        }
                    }
                }
                float dtr_delta = use_dtr ? (simd_sum(dtr_partial) * s2) : 0.0f;

                if (lane == 0u) {
                    bool sign_neg = false;
                    if (use_out_sc) {
                        uint o0 = out_triples[beam * 3u + 0u];
                        uint o1 = out_triples[beam * 3u + 1u];
                        uint o2 = out_triples[beam * 3u + 2u];
                        sign_neg = pfrt_sccbb_is_neg(out_atoms, p.out_atom_stride, o0, o1, o2, row);
                    }
                    float val = sign_neg ? -base_val : base_val;
                    if (use_ratios) {
                        val *= ratio;
                    }
                    float gain = use_lp_dst ? lp_dst_gains[ulong(beam) * ulong(p.rows) + ulong(row)] : 1.0f;
                    if (use_lp_dst) {
                        val *= gain;
                    }
                    if (use_dtr) {
                        float delta = sign_neg ? -dtr_delta : dtr_delta;
                        if (use_lp_dst) {
                            delta *= gain;
                        }
                        val += delta;
                    }
                    y_out[ulong(beam) * ulong(p.rows) + ulong(row)] = val;
                }
            }
        }
    }
}

// ============================================================================
// Kernel 2: pfrt_bitcos_gemv_metal
// ============================================================================
// Branchless popcount + bit-scatter BITCOS 1.485-bit presence bitmap + compacted
// sign stream dequant-free matvec / batched (B=1..32) kernel matching PackedBitcos
// wire bytes bit-for-bit, with fused SC-CBB, DTR-1%, and LP-DST epilogue.
//
// Dispatch geometry:
//   threads_per_threadgroup = (128, 1, 1)  [4 simdgroups x 32 lanes = 4 rows/TG]
//   threadgroups_per_grid   = (ceil(rows / 4), 1, 1)
kernel void pfrt_bitcos_gemv_metal(
    device const ulong*       row_offsets    [[buffer(0)]],
    device const float*       row_scales     [[buffer(1)]],
    device const uchar*       row_stream     [[buffer(2)]],
    device const float*       x_batch        [[buffer(3)]],
    device const char*        x_q_batch      [[buffer(4)]],
    device const float*       x_scales       [[buffer(5)]],
    device const uchar*       in_atoms       [[buffer(6)]],
    device const uint*        in_triples     [[buffer(7)]],
    device const uchar*       out_atoms      [[buffer(8)]],
    device const uint*        out_triples    [[buffer(9)]],
    device const float*       lp_dst_gains   [[buffer(10)]],
    device const uint*        dtr_cols       [[buffer(11)]],
    device const char*        dtr_q2         [[buffer(12)]],
    device const float*       dtr_s2         [[buffer(13)]],
    device float*             y_out          [[buffer(14)]],
    constant PfrtBitcosParams& p             [[buffer(15)]],
    uint                      tg_id          [[threadgroup_position_in_grid]],
    uint                      tid_in_tg      [[thread_position_in_threadgroup]],
    uint                      lane           [[thread_index_in_simdgroup]],
    uint                      sg_id          [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float tg_x_f32[PFRT_BATCH_TILE][PFRT_BITCOS_BLOCK_WEIGHTS];
    threadgroup char  tg_x_i8[PFRT_BATCH_TILE][PFRT_BITCOS_BLOCK_WEIGHTS];

    const uint row = tg_id * PFRT_SG_PER_TG + sg_id;
    const bool row_valid = (row < p.rows);
    const uint n_blocks = p.cols / PFRT_BITCOS_BLOCK_WEIGHTS;
    const ulong row_start = row_valid ? row_offsets[row] : 0ul;
    const ulong row_end   = row_valid ? row_offsets[row + 1u] : 0ul;
    const ulong stream_limit = min(ulong(p.stream_len), row_end);

    const bool use_prequant = (p.flags & PFRT_FLAG_PREQUANT_I8) != 0u;
    const bool use_in_sc    = (p.flags & PFRT_FLAG_IN_SCCBB)    != 0u;
    const bool use_out_sc   = (p.flags & PFRT_FLAG_OUT_SCCBB)   != 0u;
    const bool use_lp_dst   = (p.flags & PFRT_FLAG_LP_DST)      != 0u;
    const bool use_dtr      = ((p.flags & PFRT_FLAG_DTR_1PCT)   != 0u) && (p.n_sal > 0u);

    for (uint b_base = 0u; b_base < p.batch; b_base += PFRT_BATCH_TILE) {
        const uint tile_b = min(PFRT_BATCH_TILE, p.batch - b_base);

        int   acc_i32[PFRT_BATCH_TILE];
        float acc_f32[PFRT_BATCH_TILE];
        for (uint l = 0u; l < PFRT_BATCH_TILE; ++l) {
            acc_i32[l] = 0;
            acc_f32[l] = 0.0f;
        }

        ulong cursor = row_start;
        for (uint blk = 0u; blk < n_blocks; ++blk) {
            const uint col_base = blk * PFRT_BITCOS_BLOCK_WEIGHTS;

            // Cooperative threadgroup activation cache with inline SC-CBB phase folding.
            for (uint l = 0u; l < tile_b; ++l) {
                const uint beam = b_base + l;
                const uint col = col_base + tid_in_tg;
                if (use_prequant) {
                    tg_x_i8[l][tid_in_tg] = x_q_batch[ulong(beam) * ulong(p.cols) + ulong(col)];
                } else {
                    float xv = x_batch[ulong(beam) * ulong(p.cols) + ulong(col)];
                    if (use_in_sc) {
                        uint i0 = in_triples[beam * 3u + 0u];
                        uint i1 = in_triples[beam * 3u + 1u];
                        uint i2 = in_triples[beam * 3u + 2u];
                        xv *= pfrt_sccbb_sign(in_atoms, p.in_atom_stride, i0, i1, i2, col);
                    }
                    tg_x_f32[l][tid_in_tg] = xv;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (row_valid) {
                // Load 16-byte presence bitmap (4 x uint32 LE) and compute exact block popcount.
                uint m0 = pfrt_load_u32_le(row_stream, cursor +  0ul, stream_limit);
                uint m1 = pfrt_load_u32_le(row_stream, cursor +  4ul, stream_limit);
                uint m2 = pfrt_load_u32_le(row_stream, cursor +  8ul, stream_limit);
                uint m3 = pfrt_load_u32_le(row_stream, cursor + 12ul, stream_limit);

                uint c0 = popcount(m0);
                uint c1 = popcount(m1);
                uint c2 = popcount(m2);
                uint c3 = popcount(m3);
                uint nnz = c0 + c1 + c2 + c3;
                uint sign_nbytes = (nnz + 7u) >> 3u;
                ulong sign_base = cursor + ulong(PFRT_BITCOS_BITMAP_BYTES);
                ulong sign_end  = min(sign_base + ulong(sign_nbytes), stream_limit);

                // Bounds-safe load of up to 16 compacted sign bytes into 4 uint32 registers.
                uint s0 = pfrt_load_u32_le(row_stream, sign_base +  0ul, sign_end);
                uint s1 = pfrt_load_u32_le(row_stream, sign_base +  4ul, sign_end);
                uint s2 = pfrt_load_u32_le(row_stream, sign_base +  8ul, sign_end);
                uint s3 = pfrt_load_u32_le(row_stream, sign_base + 12ul, sign_end);

                // Branchless hardware popcount bit-scatter for all 4 weight slots owned by this lane.
                int q0 = pfrt_bitcos_decode_trit(m0, lane, 0u,            s0, s1, s2, s3);
                int q1 = pfrt_bitcos_decode_trit(m1, lane, c0,            s0, s1, s2, s3);
                int q2 = pfrt_bitcos_decode_trit(m2, lane, c0 + c1,       s0, s1, s2, s3);
                int q3 = pfrt_bitcos_decode_trit(m3, lane, c0 + c1 + c2,  s0, s1, s2, s3);

                // Decode once, reuse across all tile_b beams in this sub-batch.
                if (use_prequant) {
                    for (uint l = 0u; l < tile_b; ++l) {
                        acc_i32[l] += q0 * int(tg_x_i8[l][lane +  0u])
                                    + q1 * int(tg_x_i8[l][lane + 32u])
                                    + q2 * int(tg_x_i8[l][lane + 64u])
                                    + q3 * int(tg_x_i8[l][lane + 96u]);
                    }
                } else {
                    float fq0 = float(q0);
                    float fq1 = float(q1);
                    float fq2 = float(q2);
                    float fq3 = float(q3);
                    for (uint l = 0u; l < tile_b; ++l) {
                        acc_f32[l] += fq0 * tg_x_f32[l][lane +  0u]
                                    + fq1 * tg_x_f32[l][lane + 32u]
                                    + fq2 * tg_x_f32[l][lane + 64u]
                                    + fq3 * tg_x_f32[l][lane + 96u];
                    }
                }

                cursor = sign_base + ulong(sign_nbytes);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (row_valid) {
            const float r_scale = row_scales[row];
            const float s2 = use_dtr ? dtr_s2[row] : 0.0f;
            const ulong dtr_row_base = use_dtr ? (ulong(row) * ulong(p.n_sal)) : 0ul;

            for (uint l = 0u; l < tile_b; ++l) {
                const uint beam = b_base + l;
                float base_val = 0.0f;
                if (use_prequant) {
                    int total_i32 = simd_sum(acc_i32[l]);
                    base_val = float(total_i32) * (r_scale * x_scales[beam]);
                } else {
                    float total_f32 = simd_sum(acc_f32[l]);
                    base_val = total_f32 * r_scale;
                }

                float dtr_partial = 0.0f;
                if (use_dtr) {
                    uint i0 = use_in_sc ? in_triples[beam * 3u + 0u] : 0u;
                    uint i1 = use_in_sc ? in_triples[beam * 3u + 1u] : 0u;
                    uint i2 = use_in_sc ? in_triples[beam * 3u + 2u] : 0u;
                    for (uint j = lane; j < p.n_sal; j += PFRT_SIMD_WIDTH) {
                        int q2 = int(dtr_q2[dtr_row_base + ulong(j)]);
                        if (q2 != 0) {
                            uint col = dtr_cols[j];
                            float xv = x_batch[ulong(beam) * ulong(p.cols) + ulong(col)];
                            if (use_in_sc) {
                                xv *= pfrt_sccbb_sign(in_atoms, p.in_atom_stride, i0, i1, i2, col);
                            }
                            dtr_partial += (q2 > 0) ? xv : -xv;
                        }
                    }
                }
                float dtr_delta = use_dtr ? (simd_sum(dtr_partial) * s2) : 0.0f;

                if (lane == 0u) {
                    bool sign_neg = false;
                    if (use_out_sc) {
                        uint o0 = out_triples[beam * 3u + 0u];
                        uint o1 = out_triples[beam * 3u + 1u];
                        uint o2 = out_triples[beam * 3u + 2u];
                        sign_neg = pfrt_sccbb_is_neg(out_atoms, p.out_atom_stride, o0, o1, o2, row);
                    }
                    float val = sign_neg ? -base_val : base_val;
                    float gain = use_lp_dst ? lp_dst_gains[ulong(beam) * ulong(p.rows) + ulong(row)] : 1.0f;
                    if (use_lp_dst) {
                        val *= gain;
                    }
                    if (use_dtr) {
                        float delta = sign_neg ? -dtr_delta : dtr_delta;
                        if (use_lp_dst) {
                            delta *= gain;
                        }
                        val += delta;
                    }
                    y_out[ulong(beam) * ulong(p.rows) + ulong(row)] = val;
                }
            }
        }
    }
}

// ============================================================================
// Kernel 3: pfrt_kv4_cow_attn_metal
// ============================================================================
// Fused Kv4RlBlock INT8(sink/recent) + INT4(bulk nibbles) + native Metal `half`
// scales attention with unified-memory zero-copy Copy-on-Write (CoW) shared-prefix
// KV buffer indexing (`prefix_k/v` read-only shared across all N beams with 0 B
// prompt duplication + per-beam `suffix_k/v` delta) for Best-of-16/32 TTT.
//
// Dispatch geometry:
//   threads_per_threadgroup = (32, 1, 1)  [1 simdgroup per (q_head, beam)]
//   threadgroups_per_grid   = (n_q_heads, batch, 1)
kernel void pfrt_kv4_cow_attn_metal(
    device const float*          q_batch          [[buffer(0)]],  // [batch, n_q_heads, head_dim]
    device const char*           prefix_k_prot    [[buffer(1)]],  // [n_kv_heads, prefix_prot_rows, head_dim]
    device const uchar*          prefix_k_bulk    [[buffer(2)]],  // [n_kv_heads, prefix_bulk_rows, head_dim/2]
    device const half*           prefix_k_scales  [[buffer(3)]],  // [n_kv_heads, prefix_len]
    device const char*           prefix_v_prot    [[buffer(4)]],  // [n_kv_heads, prefix_prot_rows, head_dim]
    device const uchar*          prefix_v_bulk    [[buffer(5)]],  // [n_kv_heads, prefix_bulk_rows, head_dim/2]
    device const half*           prefix_v_scales  [[buffer(6)]],  // [n_kv_heads, prefix_len]
    device const char*           suffix_k_prot    [[buffer(7)]],  // [batch, n_kv_heads, suffix_prot_rows, head_dim]
    device const uchar*          suffix_k_bulk    [[buffer(8)]],  // [batch, n_kv_heads, suffix_bulk_rows, head_dim/2]
    device const half*           suffix_k_scales  [[buffer(9)]],  // [batch, n_kv_heads, suffix_len]
    device const char*           suffix_v_prot    [[buffer(10)]], // [batch, n_kv_heads, suffix_prot_rows, head_dim]
    device const uchar*          suffix_v_bulk    [[buffer(11)]], // [batch, n_kv_heads, suffix_bulk_rows, head_dim/2]
    device const half*           suffix_v_scales  [[buffer(12)]], // [batch, n_kv_heads, suffix_len]
    device float*                attn_out         [[buffer(13)]], // [batch, n_q_heads, head_dim]
    constant PfrtKv4CowParams&   p                [[buffer(14)]],
    uint2                        tg_id            [[threadgroup_position_in_grid]],
    uint                         lane             [[thread_index_in_simdgroup]]
) {
    const uint h_q  = tg_id.x;
    const uint beam = tg_id.y;
    if (h_q >= p.n_q_heads || beam >= p.batch) {
        return;
    }

    const uint gqa_group = max(1u, p.n_q_heads / max(1u, p.n_kv_heads));
    const uint h_kv = min(h_q / gqa_group, p.n_kv_heads - 1u);
    const uint d = p.head_dim;
    const uint half_d = d >> 1u;
    const uint total_len = p.prefix_len + p.suffix_len;

    const ulong q_off = (ulong(beam) * ulong(p.n_q_heads) + ulong(h_q)) * ulong(d);
    if (total_len == 0u) {
        for (uint j = lane; j < d; j += PFRT_SIMD_WIDTH) {
            attn_out[q_off + ulong(j)] = 0.0f;
        }
        return;
    }

    // Load query vector into fast threadgroup scratch and compute optional symmetric int8 quantization.
    threadgroup float tg_q[PFRT_MAX_HEAD_DIM];
    threadgroup int   tg_q_i8[PFRT_MAX_HEAD_DIM];
    threadgroup float tg_o[PFRT_MAX_HEAD_DIM];

    float local_amax = 0.0f;
    for (uint j = lane; j < d; j += PFRT_SIMD_WIDTH) {
        float qv = q_batch[q_off + ulong(j)];
        tg_q[j] = qv;
        tg_o[j] = 0.0f;
        local_amax = max(local_amax, fabs(qv));
    }
    const float q_amax = simd_max(local_amax);
    const bool use_int8_q = (p.flags & PFRT_KV4_FLAG_INT8_Q) != 0u;
    const float q_scale = max(q_amax / 127.0f, 1e-12f);
    const float q_inv = 1.0f / q_scale;
    const float q_factor = use_int8_q ? (q_scale * p.inv_sqrt_d) : p.inv_sqrt_d;

    if (use_int8_q) {
        for (uint j = lane; j < d; j += PFRT_SIMD_WIDTH) {
            float r = rint(tg_q[j] * q_inv);
            tg_q_i8[j] = int(clamp(r, -127.0f, 127.0f));
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Zero-copy CoW buffer base pointers:
    //   - Prefix slab is indexed ONLY by h_kv (zero beam stride -> 0 B duplication across all N beams).
    //   - Suffix slab is indexed by (beam * n_kv_heads + h_kv).
    const ulong pre_prot_off  = ulong(h_kv) * ulong(p.prefix_prot_rows) * ulong(d);
    const ulong pre_bulk_off  = ulong(h_kv) * ulong(p.prefix_bulk_rows) * ulong(half_d);
    const ulong pre_scale_off = ulong(h_kv) * ulong(p.prefix_len);

    const ulong suf_head_idx  = ulong(beam) * ulong(p.n_kv_heads) + ulong(h_kv);
    const ulong suf_prot_off  = suf_head_idx * ulong(p.suffix_prot_rows) * ulong(d);
    const ulong suf_bulk_off  = suf_head_idx * ulong(p.suffix_bulk_rows) * ulong(half_d);
    const ulong suf_scale_off = suf_head_idx * ulong(p.suffix_len);

    device const char*  pk_prot   = prefix_k_prot   + pre_prot_off;
    device const uchar* pk_bulk   = prefix_k_bulk   + pre_bulk_off;
    device const half*  pk_scales = prefix_k_scales + pre_scale_off;
    device const char*  pv_prot   = prefix_v_prot   + pre_prot_off;
    device const uchar* pv_bulk   = prefix_v_bulk   + pre_bulk_off;
    device const half*  pv_scales = prefix_v_scales + pre_scale_off;

    device const char*  sk_prot   = suffix_k_prot   + suf_prot_off;
    device const uchar* sk_bulk   = suffix_k_bulk   + suf_bulk_off;
    device const half*  sk_scales = suffix_k_scales + suf_scale_off;
    device const char*  sv_prot   = suffix_v_prot   + suf_prot_off;
    device const uchar* sv_bulk   = suffix_v_bulk   + suf_bulk_off;
    device const half*  sv_scales = suffix_v_scales + suf_scale_off;

    // Single-pass online-softmax fused Kv4RlBlock attention (zero FP32 KV expansion).
    float m_i = -INFINITY;
    float l_i = 0.0f;

    for (uint t = 0u; t < total_len; ++t) {
        const bool is_prefix = (t < p.prefix_len);
        const uint local_t   = is_prefix ? t : (t - p.prefix_len);
        const uint slab_len  = is_prefix ? p.prefix_len    : p.suffix_len;
        const uint slab_sink = is_prefix ? p.prefix_sink   : p.suffix_sink;
        const uint slab_rec  = is_prefix ? p.prefix_recent : p.suffix_recent;

        device const char*  k_prot = is_prefix ? pk_prot : sk_prot;
        device const uchar* k_bulk = is_prefix ? pk_bulk : sk_bulk;
        device const char*  v_prot = is_prefix ? pv_prot : sv_prot;
        device const uchar* v_bulk = is_prefix ? pv_bulk : sv_bulk;

        const float k_scale = float(is_prefix ? pk_scales[local_t] : sk_scales[local_t]);
        const float v_scale = float(is_prefix ? pv_scales[local_t] : sv_scales[local_t]);

        // 1. Direct packed INT8/INT4 key dot-product across 32 simdgroup lanes.
        float dot_partial = 0.0f;
        int   dot_i32_partial = 0;
        for (uint pair_idx = lane; pair_idx < half_d; pair_idx += PFRT_SIMD_WIDTH) {
            int2 k_pair = pfrt_kv4_load_pair(
                k_prot, k_bulk, local_t, slab_len, slab_sink, slab_rec, d, half_d, pair_idx
            );
            uint d0 = 2u * pair_idx;
            uint d1 = d0 + 1u;
            if (use_int8_q) {
                dot_i32_partial += k_pair.x * tg_q_i8[d0] + k_pair.y * tg_q_i8[d1];
            } else {
                dot_partial += float(k_pair.x) * tg_q[d0] + float(k_pair.y) * tg_q[d1];
            }
        }

        float score = 0.0f;
        if (use_int8_q) {
            int total_dot = simd_sum(dot_i32_partial);
            score = float(total_dot) * (k_scale * q_factor);
        } else {
            float total_dot = simd_sum(dot_partial);
            score = total_dot * (k_scale * q_factor);
        }

        // 2. Numerically stable online softmax update (identical across all 32 lanes).
        float m_new = max(m_i, score);
        float alpha = (t == 0u) ? 0.0f : exp(m_i - m_new);
        float beta  = exp(score - m_new);
        l_i = l_i * alpha + beta;
        m_i = m_new;

        // 3. Direct packed INT8/INT4 weighted value accumulation without FP32 materialization.
        float vw = beta * v_scale;
        for (uint pair_idx = lane; pair_idx < half_d; pair_idx += PFRT_SIMD_WIDTH) {
            int2 v_pair = pfrt_kv4_load_pair(
                v_prot, v_bulk, local_t, slab_len, slab_sink, slab_rec, d, half_d, pair_idx
            );
            uint d0 = 2u * pair_idx;
            uint d1 = d0 + 1u;
            tg_o[d0] = tg_o[d0] * alpha + float(v_pair.x) * vw;
            tg_o[d1] = tg_o[d1] * alpha + float(v_pair.y) * vw;
        }
    }

    // Final normalization write-out.
    const float inv_l = 1.0f / max(l_i, 1e-12f);
    for (uint j = lane; j < d; j += PFRT_SIMD_WIDTH) {
        attn_out[q_off + ulong(j)] = tg_o[j] * inv_l;
    }
}
