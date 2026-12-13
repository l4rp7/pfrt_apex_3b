// PFR-T-Apex-3B (.pfrt v2.5) Fused CUDA C++17 GPU Kernels
// Targets: NVIDIA RTX 3090 (sm_86), RTX 4090 (sm_89), H100 SXM5 (sm_90)
// Maintainer: l4rp7
// License: Apache-2.0
//
// Bit-exact wire parity with Pure-Rust AVX2 (`rust/src/simd_v2.rs`,
// `rust/src/frontier_2026.rs`, `rust/src/model_apex.rs`) and
// `python/apex/quant_ops.py`:
//   1. `pfrt_quantize_act_i8_sccbb_kernel`: fused absmax + SC-CBB 3-factor XOR
//      1-bit sign scatter + symmetric int8 ties-to-even quantization + y_sum.
//   2. `pfrt_i2s_loopfold_b8_kernel`: warp-specialized (__shfl_down_sync)
//      128-weight interleaved I2_S 2-bit ternary unpack + batched B=1..32
//      matmul + inline SC-CBB output sign flip + row_ratios + DTR-1% salient
//      residual + LP-DST diagonal gain epilogue.
//   3. `pfrt_bitcos_gemv_kernel`: branchless warp __popcll + prefix-rank bit
//      scatter BITCOS 1.485-bit bitmap + compacted sign stream matvec/GEMM
//      (B=1..32) + inline SC-CBB + DTR-1% + LP-DST epilogue.
//   4. `pfrt_kv4_rl_attn_kernel` & `pfrt_kv4_rl_scores_kernel`: fused
//      Kv4RlBlock INT8 sink/recent + INT4 nibble-packed bulk + IEEE-754 f16
//      scales (__half2float) + zero-copy CoW shared-prefix KV page table for
//      Best-of-N TTT with online FlashDecoding softmax.

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
#include <cstdio>

#ifndef PFRT_CUDA_MAX_BATCH
#define PFRT_CUDA_MAX_BATCH 32
#endif

#ifndef PFRT_WARP_SIZE
#define PFRT_WARP_SIZE 32
#endif

#ifndef PFRT_I2S_BLOCK_WEIGHTS
#define PFRT_I2S_BLOCK_WEIGHTS 128
#endif

#ifndef PFRT_I2S_BLOCK_BYTES
#define PFRT_I2S_BLOCK_BYTES 32
#endif

#ifndef PFRT_BITCOS_BLOCK_WEIGHTS
#define PFRT_BITCOS_BLOCK_WEIGHTS 128
#endif

#ifndef PFRT_BITCOS_BITMAP_BYTES
#define PFRT_BITCOS_BITMAP_BYTES 16
#endif

#define PFRT_CUDA_CHECK(call)                                                     \
    do {                                                                          \
        cudaError_t _pfrt_err = (call);                                           \
        if (_pfrt_err != cudaSuccess) {                                           \
            return _pfrt_err;                                                     \
        }                                                                         \
    } while (0)

// ============================================================================
// C-ABI Descriptors (Shared Across Host Launchers & Device Kernels)
// ============================================================================

extern "C" {

/// Descriptor for optional SC-CBB 3-factor XOR 1-bit sign bank (`BIT1` layout).
/// `atoms` has shape `[n_atoms, dim / 8]` (LSB-first; bit 1 => -1.0, bit 0 => +1.0).
/// `triples` has shape `[batch, 3]` holding atom indices `(a0, a1, a2)` per lane.
struct PfrtScCbbDesc {
    const uint8_t* atoms;
    const int32_t* triples;  // [B * 3] -> (i0, i1, i2) per batch item
    int32_t stride_bytes;    // dim / 8
    int32_t dim;
};

/// Descriptor for optional DTR-1% Salient-Column Dual-Trit Residual patch.
struct PfrtDtrDesc {
    const int32_t* salient_cols;  // [n_sal] sorted input column indices
    const int8_t* q2_trits;       // [rows, n_sal] strictly in {-1, 0, +1}
    const float* s2_scales;       // [rows] per-row residual scale
    int32_t n_sal;
};

/// Descriptor for a single `Kv4RlBlock` (`rust/src/frontier_2026.rs` layout).
/// Layout per head `h` in `[0, n_kv_heads)`:
///   - `scales_f16[h * seq_len + t]`: IEEE-754 binary16 scale for token `t`.
///   - `protected_i8`: `[n_kv_heads, (sink_tokens + recent_tokens) * dim]`.
///   - `bulk_u4_packed`: `[n_kv_heads, bulk_rows * (dim / 2)]` (lo nibble=even, hi=odd, bias +8).
struct PfrtKv4BlockView {
    const uint16_t* scales_f16;
    const int8_t* protected_i8;
    const uint8_t* bulk_u4_packed;
    int32_t seq_len;
    int32_t dim;
    int32_t sink_tokens;
    int32_t recent_tokens;
};

/// Zero-copy Copy-on-Write (`CoW`) page table for Best-of-N TTT attention.
/// All `num_beams` trajectories share one read-only `prefix_k` / `prefix_v` slab
/// (`0 B` prompt KV duplication), while each beam `n` indexes its private suffix
/// delta via `suffix_k_table[n]` / `suffix_v_table[n]`.
struct PfrtCowKv4PageTable {
    PfrtKv4BlockView prefix_k;
    PfrtKv4BlockView prefix_v;
    const PfrtKv4BlockView* suffix_k_table;  // [num_beams] device array (nullable if no suffix)
    const PfrtKv4BlockView* suffix_v_table;  // [num_beams] device array (nullable if no suffix)
    int32_t num_beams;
    int32_t num_q_heads;
    int32_t num_kv_heads;
    int32_t head_dim;
};

}  // extern "C"

// ============================================================================
// Device Inline Primitives (Warp Reductions, Bit-Exact Unpack, IEEE-754 f16)
// ============================================================================

__device__ __forceinline__ int32_t pfrt_warp_reduce_sum_i32(int32_t val) {
#pragma unroll
    for (int offset = PFRT_WARP_SIZE / 2; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xFFFFFFFFu, val, offset);
    }
    return val;
}

__device__ __forceinline__ float pfrt_warp_reduce_sum_f32(float val) {
#pragma unroll
    for (int offset = PFRT_WARP_SIZE / 2; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xFFFFFFFFu, val, offset);
    }
    return val;
}

__device__ __forceinline__ float pfrt_warp_reduce_max_f32(float val) {
#pragma unroll
    for (int offset = PFRT_WARP_SIZE / 2; offset > 0; offset >>= 1) {
        val = fmaxf(val, __shfl_down_sync(0xFFFFFFFFu, val, offset));
    }
    return val;
}

/// Branchless SC-CBB 3-factor XOR 1-bit lookup (`1 => negative flip`, `0 => +1`).
__device__ __forceinline__ uint32_t pfrt_sccbb_bit_at(
    const uint8_t* __restrict__ a0,
    const uint8_t* __restrict__ a1,
    const uint8_t* __restrict__ a2,
    int32_t idx
) {
    const int32_t byte_idx = idx >> 3;
    const int32_t bit_shift = idx & 7;
    const uint32_t x = static_cast<uint32_t>(a0[byte_idx] ^ a1[byte_idx] ^ a2[byte_idx]);
    return (x >> bit_shift) & 1u;
}

/// Branchless float sign flip matching `vxorps` with sign bit (`bit == 1 ? -x : x`).
__device__ __forceinline__ float pfrt_flip_sign_if(float x, uint32_t neg_bit) {
    uint32_t bits = __float_as_uint(x);
    bits ^= (neg_bit << 31);
    return __uint_as_float(bits);
}

/// Safe unaligned little-endian `u64` load from byte stream (handles arbitrary BITCOS cursor).
__device__ __forceinline__ uint64_t pfrt_read_u64_le_unaligned(const uint8_t* __restrict__ p) {
    uint64_t lo = static_cast<uint64_t>(p[0])
                | (static_cast<uint64_t>(p[1]) << 8)
                | (static_cast<uint64_t>(p[2]) << 16)
                | (static_cast<uint64_t>(p[3]) << 24);
    uint64_t hi = static_cast<uint64_t>(p[4])
                | (static_cast<uint64_t>(p[5]) << 8)
                | (static_cast<uint64_t>(p[6]) << 16)
                | (static_cast<uint64_t>(p[7]) << 24);
    return lo | (hi << 32);
}

/// Safe bounded load of up to 16 compacted BITCOS sign bytes into two little-endian `u64` words.
__device__ __forceinline__ void pfrt_read_bitcos_sign_words(
    const uint8_t* __restrict__ sign_ptr,
    int32_t sign_nbytes,
    uint64_t& s0,
    uint64_t& s1
) {
    s0 = 0ULL;
    s1 = 0ULL;
    const int32_t n0 = (sign_nbytes < 8) ? sign_nbytes : 8;
    for (int32_t i = 0; i < n0; ++i) {
        s0 |= static_cast<uint64_t>(sign_ptr[i]) << (i * 8);
    }
    if (sign_nbytes > 8) {
        const int32_t n1 = (sign_nbytes < 16) ? (sign_nbytes - 8) : 8;
        for (int32_t i = 0; i < n1; ++i) {
            s1 |= static_cast<uint64_t>(sign_ptr[8 + i]) << (i * 8);
        }
    }
}

/// Hardware IEEE-754 binary16 decode matching `rust/src/frontier_2026.rs::f16_to_f32`.
__device__ __forceinline__ float pfrt_f16_bits_to_f32(uint16_t bits) {
    __half h = __ushort_as_half(bits);
    return __half2float(h);
}

/// Pure add/sub warp-parallel DTR-1% salient-column dot product for one row and one batch lane.
__device__ __forceinline__ float pfrt_dtr_warp_dot_lane(
    const int8_t* __restrict__ q2_row,
    const int32_t* __restrict__ salient_cols,
    int32_t n_sal,
    const float* __restrict__ x_fp32_lane,
    const uint8_t* __restrict__ in_a0,
    const uint8_t* __restrict__ in_a1,
    const uint8_t* __restrict__ in_a2,
    int32_t lane
) {
    float partial = 0.0f;
    for (int32_t j = lane; j < n_sal; j += PFRT_WARP_SIZE) {
        const int8_t q = q2_row[j];
        if (q != 0) {
            const int32_t c = salient_cols[j];
            float xv = x_fp32_lane[c];
            if (in_a0 != nullptr) {
                xv = pfrt_flip_sign_if(xv, pfrt_sccbb_bit_at(in_a0, in_a1, in_a2, c));
            }
            partial += (q > 0) ? xv : -xv;
        }
    }
    return pfrt_warp_reduce_sum_f32(partial);
}

// ============================================================================
// Kernel 0: Fused Activation Quantizer + SC-CBB 3-Factor XOR Sign Scatter
// ============================================================================

/// Fused symmetric `int8` activation quantizer matching `rust/src/simd_v2.rs::quantize_act_i8_avx2`:
///   - Computes per-row `absmax` across `cols` via block reduction
///   - Applies optional 3-factor XOR `SC-CBB` input sign flip
///   - Quantizes `clamp(rintf(x_signed * (127.0f / absmax)), -127, 127)` (ties-to-even)
///   - Outputs `x_q [B, cols]`, `x_scales [B]`, and `y_sums [B]` (for `I2_S` `+1` bias cancellation).
__global__ void pfrt_quantize_act_i8_sccbb_kernel(
    const float* __restrict__ x_fp32,  // [B, cols]
    int8_t* __restrict__ x_q,          // [B, cols]
    float* __restrict__ x_scales,      // [B]
    int32_t* __restrict__ y_sums,      // [B]
    PfrtScCbbDesc in_sccbb,
    int32_t batch_size,
    int32_t cols
) {
    const int32_t b = blockIdx.x;
    if (b >= batch_size) {
        return;
    }

    const int32_t tid = threadIdx.x;
    const int32_t stride = blockDim.x;
    const int32_t warp_id = tid >> 5;
    const int32_t lane = tid & 31;
    const int32_t num_warps = (blockDim.x + 31) >> 5;

    __shared__ float smem_max[32];
    __shared__ int32_t smem_sum[32];

    const float* x_row = x_fp32 + static_cast<size_t>(b) * static_cast<size_t>(cols);
    int8_t* q_row = x_q + static_cast<size_t>(b) * static_cast<size_t>(cols);

    // Pass 1: per-row absmax reduction
    float local_max = 0.0f;
    for (int32_t c = tid; c < cols; c += stride) {
        local_max = fmaxf(local_max, fabsf(x_row[c]));
    }
    local_max = pfrt_warp_reduce_max_f32(local_max);
    if (lane == 0) {
        smem_max[warp_id] = local_max;
    }
    __syncthreads();

    float absmax = 0.0f;
    if (warp_id == 0) {
        absmax = (lane < num_warps) ? smem_max[lane] : 0.0f;
        absmax = pfrt_warp_reduce_max_f32(absmax);
        if (lane == 0) {
            smem_max[0] = absmax;
        }
    }
    __syncthreads();
    absmax = smem_max[0];

    if (absmax == 0.0f || !isfinite(absmax)) {
        for (int32_t c = tid; c < cols; c += stride) {
            q_row[c] = 0;
        }
        if (tid == 0) {
            x_scales[b] = 0.0f;
            y_sums[b] = 0;
        }
        return;
    }

    const float scale = absmax / 127.0f;
    const float inv_scale = 127.0f / absmax;

    const uint8_t* a0 = nullptr;
    const uint8_t* a1 = nullptr;
    const uint8_t* a2 = nullptr;
    if (in_sccbb.atoms != nullptr && in_sccbb.triples != nullptr) {
        const int32_t i0 = in_sccbb.triples[b * 3 + 0];
        const int32_t i1 = in_sccbb.triples[b * 3 + 1];
        const int32_t i2 = in_sccbb.triples[b * 3 + 2];
        a0 = in_sccbb.atoms + static_cast<size_t>(i0) * static_cast<size_t>(in_sccbb.stride_bytes);
        a1 = in_sccbb.atoms + static_cast<size_t>(i1) * static_cast<size_t>(in_sccbb.stride_bytes);
        a2 = in_sccbb.atoms + static_cast<size_t>(i2) * static_cast<size_t>(in_sccbb.stride_bytes);
    }

    // Pass 2: fused sign scatter + ties-to-even int8 quantization + y_sum accumulation
    int32_t local_sum = 0;
    for (int32_t c = tid; c < cols; c += stride) {
        float v = x_row[c];
        if (a0 != nullptr) {
            v = pfrt_flip_sign_if(v, pfrt_sccbb_bit_at(a0, a1, a2, c));
        }
        int32_t qi = __float2int_rn(v * inv_scale);
        qi = (qi < -127) ? -127 : ((qi > 127) ? 127 : qi);
        q_row[c] = static_cast<int8_t>(qi);
        local_sum += qi;
    }
    local_sum = pfrt_warp_reduce_sum_i32(local_sum);
    if (lane == 0) {
        smem_sum[warp_id] = local_sum;
    }
    __syncthreads();

    if (warp_id == 0) {
        int32_t total_sum = (lane < num_warps) ? smem_sum[lane] : 0;
        total_sum = pfrt_warp_reduce_sum_i32(total_sum);
        if (lane == 0) {
            x_scales[b] = scale;
            y_sums[b] = total_sum;
        }
    }
}

// ============================================================================
// Kernel 1: Fused I2_S 128-Weight Interleaved Unpack + LoopFold Batched GEMM
//           + SC-CBB + DTR-1% + LP-DST Epilogue (B = 1..32)
// ============================================================================

/// Warp-specialized (`__shfl_down_sync`) fused `I2_S` 2-bit unpack + batched `B=1..32`
/// matmul matching `CONTRACT_APEX_V2.md §2.1(1)` and `rust/src/simd_v2.rs::loopfold_b8_matvec_fused`.
///
/// Exact `I2_S` 128-weight interleaved layout (`cols % 128 == 0`):
///   - Each 128-weight block occupies 32 consecutive bytes (`w_row[blk * 32 + lane]`).
///   - Byte `j` (`0..31`) packs `[w[j], w[j+32], w[j+64], w[j+96]]` into bits `[7:6, 5:4, 3:2, 1:0]`.
///   - Code `u in {0, 1, 2}` encodes trit `q = u - 1 in {-1, 0, +1}`.
///   - Biased dot product: `dot(q, x_q) = sum(u * x_q) - y_sum`.
///   - Epilogue order matches `i2s_b8_fused_row_chunk_avx2` bit-for-bit:
///       1. `val = (acc - y_sum) * (w_scale * x_scale)`
///       2. SC-CBB output 3-factor XOR sign flip
///       3. Optional `row_ratios[r]`
///       4. Optional `lp_dst_gains[b, r]`
///       5. Optional `DTR-1%` salient residual (`q2 @ x_sal * s2_scales[r]`, flipped by out_sign & scaled by lp_dst_gain)
__global__ void pfrt_i2s_loopfold_b8_kernel(
    const uint8_t* __restrict__ w_i2s,      // [rows, cols / 4]
    float w_scale,
    const int8_t* __restrict__ x_q,         // [B, cols]
    const float* __restrict__ x_scales,     // [B]
    const int32_t* __restrict__ y_sums,     // [B]
    const float* __restrict__ x_fp32_dtr,   // [B, cols] (required only when dtr.n_sal > 0)
    const float* __restrict__ row_ratios,   // [rows] optional (nullable)
    const float* __restrict__ lp_dst_gains, // [B, rows] optional (nullable)
    PfrtScCbbDesc in_sccbb,                 // used for DTR-1% input sign alignment
    PfrtScCbbDesc out_sccbb,                // SC-CBB output sign flip
    PfrtDtrDesc dtr,                        // optional DTR-1% residual patch
    float* __restrict__ out,                // [B, rows]
    int32_t rows,
    int32_t cols,
    int32_t batch_size
) {
    const int32_t warps_per_block = blockDim.x >> 5;
    const int32_t warp_in_block = threadIdx.x >> 5;
    const int32_t lane = threadIdx.x & 31;
    const int32_t row = blockIdx.x * warps_per_block + warp_in_block;

    if (row >= rows || batch_size <= 0 || batch_size > PFRT_CUDA_MAX_BATCH) {
        return;
    }

    const int32_t n_blocks = cols / PFRT_I2S_BLOCK_WEIGHTS;
    const size_t row_bytes = static_cast<size_t>(n_blocks) * PFRT_I2S_BLOCK_BYTES;
    const uint8_t* w_row = w_i2s + static_cast<size_t>(row) * row_bytes;

    int32_t acc[PFRT_CUDA_MAX_BATCH];
#pragma unroll
    for (int32_t b = 0; b < PFRT_CUDA_MAX_BATCH; ++b) {
        acc[b] = 0;
    }

    // Coalesced 32-byte warp load per 128-weight block; decode once, reuse across B lanes
    for (int32_t blk = 0; blk < n_blocks; ++blk) {
        const uint8_t packed = w_row[blk * PFRT_I2S_BLOCK_BYTES + lane];
        const int32_t u0 = static_cast<int32_t>((packed >> 6) & 0x03u);
        const int32_t u1 = static_cast<int32_t>((packed >> 4) & 0x03u);
        const int32_t u2 = static_cast<int32_t>((packed >> 2) & 0x03u);
        const int32_t u3 = static_cast<int32_t>(packed & 0x03u);

        const int32_t col_base = blk * PFRT_I2S_BLOCK_WEIGHTS + lane;
        for (int32_t b = 0; b < batch_size; ++b) {
            const int8_t* x_row = x_q + static_cast<size_t>(b) * static_cast<size_t>(cols);
            const int32_t x0 = static_cast<int32_t>(x_row[col_base]);
            const int32_t x1 = static_cast<int32_t>(x_row[col_base + 32]);
            const int32_t x2 = static_cast<int32_t>(x_row[col_base + 64]);
            const int32_t x3 = static_cast<int32_t>(x_row[col_base + 96]);
            acc[b] += u0 * x0 + u1 * x1 + u2 * x2 + u3 * x3;
        }
    }

    const float rr = (row_ratios != nullptr) ? row_ratios[row] : 1.0f;
    const bool has_dtr = (dtr.n_sal > 0 && dtr.q2_trits != nullptr && dtr.salient_cols != nullptr
                          && dtr.s2_scales != nullptr && x_fp32_dtr != nullptr);
    const int8_t* q2_row =
        has_dtr ? (dtr.q2_trits + static_cast<size_t>(row) * static_cast<size_t>(dtr.n_sal)) : nullptr;
    const float s2_row = has_dtr ? dtr.s2_scales[row] : 0.0f;

    // Warp reduction + fused epilogue per batch lane
    for (int32_t b = 0; b < batch_size; ++b) {
        const int32_t total_i32 = pfrt_warp_reduce_sum_i32(acc[b]);

        float dtr_dot = 0.0f;
        if (has_dtr) {
            const uint8_t* in_a0 = nullptr;
            const uint8_t* in_a1 = nullptr;
            const uint8_t* in_a2 = nullptr;
            if (in_sccbb.atoms != nullptr && in_sccbb.triples != nullptr) {
                in_a0 = in_sccbb.atoms + static_cast<size_t>(in_sccbb.triples[b * 3 + 0]) * in_sccbb.stride_bytes;
                in_a1 = in_sccbb.atoms + static_cast<size_t>(in_sccbb.triples[b * 3 + 1]) * in_sccbb.stride_bytes;
                in_a2 = in_sccbb.atoms + static_cast<size_t>(in_sccbb.triples[b * 3 + 2]) * in_sccbb.stride_bytes;
            }
            const float* x_lane = x_fp32_dtr + static_cast<size_t>(b) * static_cast<size_t>(cols);
            dtr_dot = pfrt_dtr_warp_dot_lane(
                q2_row, dtr.salient_cols, dtr.n_sal, x_lane, in_a0, in_a1, in_a2, lane
            );
        }

        if (lane == 0) {
            const float combined_scale = w_scale * x_scales[b];
            float val = (combined_scale == 0.0f)
                            ? 0.0f
                            : (static_cast<float>(total_i32 - y_sums[b]) * combined_scale);

            uint32_t out_neg = 0u;
            if (out_sccbb.atoms != nullptr && out_sccbb.triples != nullptr) {
                const uint8_t* oa0 = out_sccbb.atoms + static_cast<size_t>(out_sccbb.triples[b * 3 + 0]) * out_sccbb.stride_bytes;
                const uint8_t* oa1 = out_sccbb.atoms + static_cast<size_t>(out_sccbb.triples[b * 3 + 1]) * out_sccbb.stride_bytes;
                const uint8_t* oa2 = out_sccbb.atoms + static_cast<size_t>(out_sccbb.triples[b * 3 + 2]) * out_sccbb.stride_bytes;
                out_neg = pfrt_sccbb_bit_at(oa0, oa1, oa2, row);
                val = pfrt_flip_sign_if(val, out_neg);
            }

            if (row_ratios != nullptr) {
                val *= rr;
            }

            float gain = 1.0f;
            if (lp_dst_gains != nullptr) {
                gain = lp_dst_gains[static_cast<size_t>(b) * static_cast<size_t>(rows) + row];
                val *= gain;
            }

            if (has_dtr) {
                float delta = dtr_dot * s2_row;
                if (out_neg != 0u) {
                    delta = -delta;
                }
                if (lp_dst_gains != nullptr) {
                    delta *= gain;
                }
                val += delta;
            }

            out[static_cast<size_t>(b) * static_cast<size_t>(rows) + row] = val;
        }
    }
}

// ============================================================================
// Kernel 2: Branchless Warp-Popc BITCOS 1.485-bit Dequant-Free GEMV / GEMM
// ============================================================================

/// Branchless GPU `BITCOS` 1.485-bit bitmap + compacted sign stream matvec / batched GEMM
/// (`B = 1..32`) matching `PackedBitcos` (`CONTRACT_APEX_V2.md §2.1(2)`) bit-for-bit.
///
/// Exact branchless bit-scatter using hardware `__popcll`:
///   For a 128-weight block with `presence_bitmap = (mask_lo, mask_hi)`:
///     - `nnz_lo = __popcll(mask_lo)`
///     - For weight `i` in `0..63`:
///         `pres = (mask_lo >> i) & 1ULL`
///         `rank = __popcll(mask_lo & ((1ULL << i) - 1ULL))`
///         `s_bit = (s0 >> rank) & 1ULL`
///         `q = pres * (2 * s_bit - 1)` in `{-1, 0, +1}`
///     - For weight `64 + i` (`i` in `0..63`):
///         `pres = (mask_hi >> i) & 1ULL`
///         `rank = nnz_lo + __popcll(mask_hi & ((1ULL << i) - 1ULL))`
///         `s_bit = (rank < 64) ? ((s0 >> rank) & 1ULL) : ((s1 >> (rank - 64)) & 1ULL)`
///         `q = pres * (2 * s_bit - 1)` in `{-1, 0, +1}`
__global__ void pfrt_bitcos_gemv_kernel(
    const uint64_t* __restrict__ row_offsets,  // [rows + 1] LE offsets into row_stream
    const float* __restrict__ row_scales,      // [rows]
    const uint8_t* __restrict__ row_stream,    // packed BITCOS row stream
    const int8_t* __restrict__ x_q,            // [B, cols]
    const float* __restrict__ x_scales,        // [B]
    const float* __restrict__ x_fp32_dtr,      // [B, cols] optional (when dtr.n_sal > 0)
    const float* __restrict__ lp_dst_gains,    // [B, rows] optional (nullable)
    PfrtScCbbDesc in_sccbb,                    // used for DTR-1% input sign alignment
    PfrtScCbbDesc out_sccbb,                   // SC-CBB output sign flip
    PfrtDtrDesc dtr,                           // optional DTR-1% residual patch
    float* __restrict__ out,                   // [B, rows]
    int32_t rows,
    int32_t cols,
    int32_t batch_size
) {
    const int32_t warps_per_block = blockDim.x >> 5;
    const int32_t warp_in_block = threadIdx.x >> 5;
    const int32_t lane = threadIdx.x & 31;
    const int32_t row = blockIdx.x * warps_per_block + warp_in_block;

    if (row >= rows || batch_size <= 0 || batch_size > PFRT_CUDA_MAX_BATCH) {
        return;
    }

    const int32_t n_blocks = cols / PFRT_BITCOS_BLOCK_WEIGHTS;
    uint64_t cursor = row_offsets[row];

    int32_t acc[PFRT_CUDA_MAX_BATCH];
#pragma unroll
    for (int32_t b = 0; b < PFRT_CUDA_MAX_BATCH; ++b) {
        acc[b] = 0;
    }

    const uint64_t pre_mask_lo = (1ULL << lane) - 1ULL;
    const uint64_t pre_mask_hi = (1ULL << (lane + 32)) - 1ULL;

    for (int32_t blk = 0; blk < n_blocks; ++blk) {
        const uint8_t* blk_ptr = row_stream + cursor;

        // Lane 0 loads header words & broadcasts to all 32 warp lanes via __shfl_sync
        uint64_t mask_lo = 0ULL;
        uint64_t mask_hi = 0ULL;
        uint64_t s0 = 0ULL;
        uint64_t s1 = 0ULL;
        int32_t sign_nbytes = 0;

        if (lane == 0) {
            mask_lo = pfrt_read_u64_le_unaligned(blk_ptr);
            mask_hi = pfrt_read_u64_le_unaligned(blk_ptr + 8);
            const int32_t nnz_tot = __popcll(mask_lo) + __popcll(mask_hi);
            sign_nbytes = (nnz_tot + 7) >> 3;
            pfrt_read_bitcos_sign_words(blk_ptr + PFRT_BITCOS_BITMAP_BYTES, sign_nbytes, s0, s1);
        }

        // Broadcast 64-bit words across warp as 32-bit halves
        uint32_t mlo_l = __shfl_sync(0xFFFFFFFFu, static_cast<uint32_t>(mask_lo), 0);
        uint32_t mlo_h = __shfl_sync(0xFFFFFFFFu, static_cast<uint32_t>(mask_lo >> 32), 0);
        uint32_t mhi_l = __shfl_sync(0xFFFFFFFFu, static_cast<uint32_t>(mask_hi), 0);
        uint32_t mhi_h = __shfl_sync(0xFFFFFFFFu, static_cast<uint32_t>(mask_hi >> 32), 0);
        uint32_t s0_l = __shfl_sync(0xFFFFFFFFu, static_cast<uint32_t>(s0), 0);
        uint32_t s0_h = __shfl_sync(0xFFFFFFFFu, static_cast<uint32_t>(s0 >> 32), 0);
        uint32_t s1_l = __shfl_sync(0xFFFFFFFFu, static_cast<uint32_t>(s1), 0);
        uint32_t s1_h = __shfl_sync(0xFFFFFFFFu, static_cast<uint32_t>(s1 >> 32), 0);
        sign_nbytes = __shfl_sync(0xFFFFFFFFu, sign_nbytes, 0);

        mask_lo = static_cast<uint64_t>(mlo_l) | (static_cast<uint64_t>(mlo_h) << 32);
        mask_hi = static_cast<uint64_t>(mhi_l) | (static_cast<uint64_t>(mhi_h) << 32);
        s0 = static_cast<uint64_t>(s0_l) | (static_cast<uint64_t>(s0_h) << 32);
        s1 = static_cast<uint64_t>(s1_l) | (static_cast<uint64_t>(s1_h) << 32);

        const int32_t nnz_lo = __popcll(mask_lo);

        // Branchless rank-scatter unpack of 4 weights per warp lane (128 weights total)
        const int32_t p0 = static_cast<int32_t>((mask_lo >> lane) & 1ULL);
        const int32_t r0 = __popcll(mask_lo & pre_mask_lo);
        const int32_t sb0 = static_cast<int32_t>((s0 >> r0) & 1ULL);
        const int32_t q0 = p0 * (2 * sb0 - 1);

        const int32_t p1 = static_cast<int32_t>((mask_lo >> (lane + 32)) & 1ULL);
        const int32_t r1 = __popcll(mask_lo & pre_mask_hi);
        const int32_t sb1 = static_cast<int32_t>((s0 >> r1) & 1ULL);
        const int32_t q1 = p1 * (2 * sb1 - 1);

        const int32_t p2 = static_cast<int32_t>((mask_hi >> lane) & 1ULL);
        const int32_t r2 = nnz_lo + __popcll(mask_hi & pre_mask_lo);
        const int32_t sb2 = static_cast<int32_t>((r2 < 64) ? ((s0 >> r2) & 1ULL) : ((s1 >> (r2 - 64)) & 1ULL));
        const int32_t q2 = p2 * (2 * sb2 - 1);

        const int32_t p3 = static_cast<int32_t>((mask_hi >> (lane + 32)) & 1ULL);
        const int32_t r3 = nnz_lo + __popcll(mask_hi & pre_mask_hi);
        const int32_t sb3 = static_cast<int32_t>((r3 < 64) ? ((s0 >> r3) & 1ULL) : ((s1 >> (r3 - 64)) & 1ULL));
        const int32_t q3 = p3 * (2 * sb3 - 1);

        const int32_t col_base = blk * PFRT_BITCOS_BLOCK_WEIGHTS + lane;
        for (int32_t b = 0; b < batch_size; ++b) {
            const int8_t* x_row = x_q + static_cast<size_t>(b) * static_cast<size_t>(cols);
            acc[b] += q0 * static_cast<int32_t>(x_row[col_base])
                    + q1 * static_cast<int32_t>(x_row[col_base + 32])
                    + q2 * static_cast<int32_t>(x_row[col_base + 64])
                    + q3 * static_cast<int32_t>(x_row[col_base + 96]);
        }

        cursor += static_cast<uint64_t>(PFRT_BITCOS_BITMAP_BYTES + sign_nbytes);
    }

    const float r_scale = row_scales[row];
    const bool has_dtr = (dtr.n_sal > 0 && dtr.q2_trits != nullptr && dtr.salient_cols != nullptr
                          && dtr.s2_scales != nullptr && x_fp32_dtr != nullptr);
    const int8_t* q2_row =
        has_dtr ? (dtr.q2_trits + static_cast<size_t>(row) * static_cast<size_t>(dtr.n_sal)) : nullptr;
    const float s2_row = has_dtr ? dtr.s2_scales[row] : 0.0f;

    for (int32_t b = 0; b < batch_size; ++b) {
        const int32_t total_i32 = pfrt_warp_reduce_sum_i32(acc[b]);

        float dtr_dot = 0.0f;
        if (has_dtr) {
            const uint8_t* in_a0 = nullptr;
            const uint8_t* in_a1 = nullptr;
            const uint8_t* in_a2 = nullptr;
            if (in_sccbb.atoms != nullptr && in_sccbb.triples != nullptr) {
                in_a0 = in_sccbb.atoms + static_cast<size_t>(in_sccbb.triples[b * 3 + 0]) * in_sccbb.stride_bytes;
                in_a1 = in_sccbb.atoms + static_cast<size_t>(in_sccbb.triples[b * 3 + 1]) * in_sccbb.stride_bytes;
                in_a2 = in_sccbb.atoms + static_cast<size_t>(in_sccbb.triples[b * 3 + 2]) * in_sccbb.stride_bytes;
            }
            const float* x_lane = x_fp32_dtr + static_cast<size_t>(b) * static_cast<size_t>(cols);
            dtr_dot = pfrt_dtr_warp_dot_lane(
                q2_row, dtr.salient_cols, dtr.n_sal, x_lane, in_a0, in_a1, in_a2, lane
            );
        }

        if (lane == 0) {
            const float xs = x_scales[b];
            float val = (xs == 0.0f) ? 0.0f : (static_cast<float>(total_i32) * (r_scale * xs));

            uint32_t out_neg = 0u;
            if (out_sccbb.atoms != nullptr && out_sccbb.triples != nullptr) {
                const uint8_t* oa0 = out_sccbb.atoms + static_cast<size_t>(out_sccbb.triples[b * 3 + 0]) * out_sccbb.stride_bytes;
                const uint8_t* oa1 = out_sccbb.atoms + static_cast<size_t>(out_sccbb.triples[b * 3 + 1]) * out_sccbb.stride_bytes;
                const uint8_t* oa2 = out_sccbb.atoms + static_cast<size_t>(out_sccbb.triples[b * 3 + 2]) * out_sccbb.stride_bytes;
                out_neg = pfrt_sccbb_bit_at(oa0, oa1, oa2, row);
                val = pfrt_flip_sign_if(val, out_neg);
            }

            float gain = 1.0f;
            if (lp_dst_gains != nullptr) {
                gain = lp_dst_gains[static_cast<size_t>(b) * static_cast<size_t>(rows) + row];
                val *= gain;
            }

            if (has_dtr) {
                float delta = dtr_dot * s2_row;
                if (out_neg != 0u) {
                    delta = -delta;
                }
                if (lp_dst_gains != nullptr) {
                    delta *= gain;
                }
                val += delta;
            }

            out[static_cast<size_t>(b) * static_cast<size_t>(rows) + row] = val;
        }
    }
}

// ============================================================================
// Kernel 3: Fused Kv4RlBlock INT4/INT8 Attention + Zero-Copy CoW Prefix Table
// ============================================================================

/// Helper: decode one token's key/value element `d` from a `PfrtKv4BlockView` for head `kv_head`.
/// Matches `rust/src/frontier_2026.rs::Kv4RlBlock` O(1) protected/bulk indexing bit-for-bit:
///   - `t < sink_tokens`: `prot_idx = t`
///   - `t >= seq_len - recent_tokens`: `prot_idx = sink_tokens + (t - bulk_end)`
///   - `sink_tokens <= t < bulk_end`: `bulk_idx = t - sink_tokens`, nibble byte `d >> 1`
///     (even `d` -> low nibble `(b & 0xF) - 8`, odd `d` -> high nibble `((b >> 4) & 0xF) - 8`).
__device__ __forceinline__ int32_t pfrt_kv4_load_elem_i32(
    const PfrtKv4BlockView& blk,
    int32_t kv_head,
    int32_t t,
    int32_t d
) {
    const int32_t sink = (blk.sink_tokens < blk.seq_len) ? blk.sink_tokens : blk.seq_len;
    const int32_t rem = blk.seq_len - sink;
    const int32_t recent = (blk.recent_tokens < rem) ? blk.recent_tokens : rem;
    const int32_t bulk_start = sink;
    const int32_t bulk_end = blk.seq_len - recent;
    const int32_t prot_rows = sink + recent;
    const int32_t bulk_rows = bulk_end - bulk_start;

    if (t < bulk_start || t >= bulk_end) {
        const int32_t prot_idx = (t < bulk_start) ? t : (sink + (t - bulk_end));
        const size_t head_stride = static_cast<size_t>(prot_rows) * static_cast<size_t>(blk.dim);
        const int8_t* ptr = blk.protected_i8
                          + static_cast<size_t>(kv_head) * head_stride
                          + static_cast<size_t>(prot_idx) * static_cast<size_t>(blk.dim);
        return static_cast<int32_t>(ptr[d]);
    } else {
        const int32_t bulk_idx = t - bulk_start;
        const int32_t half_d = blk.dim >> 1;
        const size_t head_stride = static_cast<size_t>(bulk_rows) * static_cast<size_t>(half_d);
        const uint8_t* ptr = blk.bulk_u4_packed
                           + static_cast<size_t>(kv_head) * head_stride
                           + static_cast<size_t>(bulk_idx) * static_cast<size_t>(half_d);
        const uint8_t byte_val = ptr[d >> 1];
        const int32_t nib = ((d & 1) == 0) ? static_cast<int32_t>(byte_val & 0x0Fu)
                                           : static_cast<int32_t>((byte_val >> 4) & 0x0Fu);
        return nib - 8;
    }
}

__device__ __forceinline__ float pfrt_kv4_load_scale(
    const PfrtKv4BlockView& blk,
    int32_t kv_head,
    int32_t t
) {
    const uint16_t h = blk.scales_f16[static_cast<size_t>(kv_head) * static_cast<size_t>(blk.seq_len) + t];
    return pfrt_f16_bits_to_f32(h);
}

/// Fused `Kv4RlBlock` INT4/INT8 attention kernel with **zero-copy CoW shared-prefix KV page table**
/// for Best-of-N TTT (`N` beams x `num_q_heads` GQA heads).
///
/// Launch configuration:
///   - `grid = dim3(num_q_heads, num_beams)`
///   - `block = dim3(32)` (1 warp per `(beam, q_head)`; supports `head_dim <= 256` with `head_dim % 2 == 0`).
///   - Supports both `use_i8_query_dot = 1` (exact bit-for-bit match to Rust
///     `Kv4RlBlock::attention_scores_i8_avx2`) and `use_i8_query_dot = 0` (FP32 query dot).
///   - Uses online FlashDecoding softmax across `[0..prefix_len)` (read-only shared across all beams)
///     and `[0..suffix_len[beam])` (private per-beam suffix delta), directly accumulating weighted `V`.
__global__ void pfrt_kv4_rl_attn_kernel(
    const float* __restrict__ q_all,      // [num_beams, num_q_heads, head_dim]
    PfrtCowKv4PageTable page_table,
    float inv_sqrt_d,
    int32_t use_i8_query_dot,
    float* __restrict__ out_all           // [num_beams, num_q_heads, head_dim]
) {
    const int32_t q_head = blockIdx.x;
    const int32_t beam = blockIdx.y;
    const int32_t lane = threadIdx.x & 31;

    if (q_head >= page_table.num_q_heads || beam >= page_table.num_beams) {
        return;
    }

    const int32_t head_dim = page_table.head_dim;
    const int32_t gqa_group = page_table.num_q_heads / page_table.num_kv_heads;
    const int32_t kv_head = q_head / gqa_group;

    const size_t q_offset =
        (static_cast<size_t>(beam) * static_cast<size_t>(page_table.num_q_heads) + static_cast<size_t>(q_head))
        * static_cast<size_t>(head_dim);
    const float* q_ptr = q_all + q_offset;
    float* out_ptr = out_all + q_offset;

    // Register-resident query slice (up to 8 elems/lane -> head_dim <= 256)
    constexpr int32_t MAX_ELEMS_PER_LANE = 8;
    float q_reg[MAX_ELEMS_PER_LANE];
    int32_t q_i8_reg[MAX_ELEMS_PER_LANE];
    float acc_reg[MAX_ELEMS_PER_LANE];

    float local_q_amax = 0.0f;
#pragma unroll
    for (int32_t e = 0; e < MAX_ELEMS_PER_LANE; ++e) {
        const int32_t d = lane + e * PFRT_WARP_SIZE;
        if (d < head_dim) {
            const float qv = q_ptr[d];
            q_reg[e] = qv;
            local_q_amax = fmaxf(local_q_amax, fabsf(qv));
        } else {
            q_reg[e] = 0.0f;
        }
        q_i8_reg[e] = 0;
        acc_reg[e] = 0.0f;
    }

    const float q_amax = __shfl_sync(0xFFFFFFFFu, pfrt_warp_reduce_max_f32(local_q_amax), 0);
    const float q_scale = fmaxf(q_amax / 127.0f, 1e-12f);
    const float q_inv = 1.0f / q_scale;
    const float q_factor = q_scale * inv_sqrt_d;

    if (use_i8_query_dot != 0) {
#pragma unroll
        for (int32_t e = 0; e < MAX_ELEMS_PER_LANE; ++e) {
            const int32_t d = lane + e * PFRT_WARP_SIZE;
            if (d < head_dim) {
                int32_t qi = __float2int_rn(q_reg[e] * q_inv);
                qi = (qi < -127) ? -127 : ((qi > 127) ? 127 : qi);
                q_i8_reg[e] = qi;
            }
        }
    }

    // Online FlashDecoding softmax state
    float m_max = -INFINITY;
    float l_sum = 0.0f;

    auto attend_kv4_segment = [&](const PfrtKv4BlockView& k_blk, const PfrtKv4BlockView& v_blk) {
        for (int32_t t = 0; t < k_blk.seq_len; ++t) {
            const float k_scale = pfrt_kv4_load_scale(k_blk, kv_head, t);
            float score = 0.0f;

            if (use_i8_query_dot != 0) {
                int32_t dot_i32 = 0;
#pragma unroll
                for (int32_t e = 0; e < MAX_ELEMS_PER_LANE; ++e) {
                    const int32_t d = lane + e * PFRT_WARP_SIZE;
                    if (d < head_dim) {
                        dot_i32 += pfrt_kv4_load_elem_i32(k_blk, kv_head, t, d) * q_i8_reg[e];
                    }
                }
                dot_i32 = pfrt_warp_reduce_sum_i32(dot_i32);
                dot_i32 = __shfl_sync(0xFFFFFFFFu, dot_i32, 0);
                score = static_cast<float>(dot_i32) * (k_scale * q_factor);
            } else {
                float dot_f32 = 0.0f;
#pragma unroll
                for (int32_t e = 0; e < MAX_ELEMS_PER_LANE; ++e) {
                    const int32_t d = lane + e * PFRT_WARP_SIZE;
                    if (d < head_dim) {
                        dot_f32 += static_cast<float>(pfrt_kv4_load_elem_i32(k_blk, kv_head, t, d)) * q_reg[e];
                    }
                }
                dot_f32 = pfrt_warp_reduce_sum_f32(dot_f32);
                dot_f32 = __shfl_sync(0xFFFFFFFFu, dot_f32, 0);
                score = dot_f32 * (k_scale * inv_sqrt_d);
            }

            // Online softmax update
            const float m_new = fmaxf(m_max, score);
            const float alpha = (l_sum == 0.0f) ? 0.0f : expf(m_max - m_new);
            const float p = expf(score - m_new);
            l_sum = l_sum * alpha + p;
            m_max = m_new;

            // Direct INT8/INT4 weighted value accumulation without FP32 KV expansion
            const float v_scale = pfrt_kv4_load_scale(v_blk, kv_head, t);
            const float vw = p * v_scale;
#pragma unroll
            for (int32_t e = 0; e < MAX_ELEMS_PER_LANE; ++e) {
                const int32_t d = lane + e * PFRT_WARP_SIZE;
                if (d < head_dim) {
                    const float vv = static_cast<float>(pfrt_kv4_load_elem_i32(v_blk, kv_head, t, d));
                    acc_reg[e] = acc_reg[e] * alpha + vw * vv;
                }
            }
        }
    };

    // Segment 1: Read-only shared prompt KV prefix slab (0 B duplication across N beams)
    if (page_table.prefix_k.seq_len > 0) {
        attend_kv4_segment(page_table.prefix_k, page_table.prefix_v);
    }

    // Segment 2: Private per-beam suffix KV delta
    if (page_table.suffix_k_table != nullptr && page_table.suffix_v_table != nullptr) {
        const PfrtKv4BlockView suf_k = page_table.suffix_k_table[beam];
        const PfrtKv4BlockView suf_v = page_table.suffix_v_table[beam];
        if (suf_k.seq_len > 0) {
            attend_kv4_segment(suf_k, suf_v);
        }
    }

    const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
#pragma unroll
    for (int32_t e = 0; e < MAX_ELEMS_PER_LANE; ++e) {
        const int32_t d = lane + e * PFRT_WARP_SIZE;
        if (d < head_dim) {
            out_ptr[d] = acc_reg[e] * inv_l;
        }
    }
}

/// Diagnostic raw attention score kernel matching `Kv4RlBlock::attention_scores_i8_avx2`.
__global__ void pfrt_kv4_rl_scores_kernel(
    const float* __restrict__ q_all,      // [num_q_heads, head_dim]
    PfrtKv4BlockView k_blk,
    int32_t num_q_heads,
    int32_t num_kv_heads,
    float inv_sqrt_d,
    float* __restrict__ scores_out        // [num_q_heads, seq_len]
) {
    const int32_t q_head = blockIdx.x;
    const int32_t lane = threadIdx.x & 31;
    if (q_head >= num_q_heads) {
        return;
    }

    const int32_t head_dim = k_blk.dim;
    const int32_t kv_head = q_head / (num_q_heads / num_kv_heads);
    const float* q_ptr = q_all + static_cast<size_t>(q_head) * static_cast<size_t>(head_dim);
    float* out_row = scores_out + static_cast<size_t>(q_head) * static_cast<size_t>(k_blk.seq_len);

    constexpr int32_t MAX_ELEMS_PER_LANE = 8;
    float q_reg[MAX_ELEMS_PER_LANE];
    int32_t q_i8_reg[MAX_ELEMS_PER_LANE];

    float local_amax = 0.0f;
#pragma unroll
    for (int32_t e = 0; e < MAX_ELEMS_PER_LANE; ++e) {
        const int32_t d = lane + e * PFRT_WARP_SIZE;
        if (d < head_dim) {
            q_reg[e] = q_ptr[d];
            local_amax = fmaxf(local_amax, fabsf(q_reg[e]));
        } else {
            q_reg[e] = 0.0f;
        }
        q_i8_reg[e] = 0;
    }

    const float q_amax = __shfl_sync(0xFFFFFFFFu, pfrt_warp_reduce_max_f32(local_amax), 0);
    const float q_scale = fmaxf(q_amax / 127.0f, 1e-12f);
    const float q_inv = 1.0f / q_scale;
    const float q_factor = q_scale * inv_sqrt_d;

#pragma unroll
    for (int32_t e = 0; e < MAX_ELEMS_PER_LANE; ++e) {
        const int32_t d = lane + e * PFRT_WARP_SIZE;
        if (d < head_dim) {
            int32_t qi = __float2int_rn(q_reg[e] * q_inv);
            qi = (qi < -127) ? -127 : ((qi > 127) ? 127 : qi);
            q_i8_reg[e] = qi;
        }
    }

    for (int32_t t = 0; t < k_blk.seq_len; ++t) {
        int32_t dot_i32 = 0;
#pragma unroll
        for (int32_t e = 0; e < MAX_ELEMS_PER_LANE; ++e) {
            const int32_t d = lane + e * PFRT_WARP_SIZE;
            if (d < head_dim) {
                dot_i32 += pfrt_kv4_load_elem_i32(k_blk, kv_head, t, d) * q_i8_reg[e];
            }
        }
        dot_i32 = pfrt_warp_reduce_sum_i32(dot_i32);
        if (lane == 0) {
            out_row[t] = static_cast<float>(dot_i32) * (pfrt_kv4_load_scale(k_blk, kv_head, t) * q_factor);
        }
    }
}

// ============================================================================
// Host C-API Launchers & Occupancy Helpers
// ============================================================================

extern "C" {

const char* pfrt_cuda_error_string(cudaError_t err) {
    return cudaGetErrorString(err);
}

/// Query optimal thread-block size and active blocks per SM for warp-specialized GEMV kernels.
cudaError_t pfrt_cuda_query_occupancy(
    int32_t kernel_kind,  // 0 = I2_S, 1 = BITCOS, 2 = KV4-RL Attn
    int32_t* out_block_size,
    int32_t* out_active_blocks_per_sm
) {
    if (out_block_size == nullptr || out_active_blocks_per_sm == nullptr) {
        return cudaErrorInvalidValue;
    }
    int min_grid = 0;
    int block_size = 128;
    int active_blocks = 0;
    if (kernel_kind == 0) {
        PFRT_CUDA_CHECK(cudaOccupancyMaxPotentialBlockSize(
            &min_grid, &block_size, pfrt_i2s_loopfold_b8_kernel, 0, 256
        ));
        block_size = ((block_size + 31) / 32) * 32;
        PFRT_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
            &active_blocks, pfrt_i2s_loopfold_b8_kernel, block_size, 0
        ));
    } else if (kernel_kind == 1) {
        PFRT_CUDA_CHECK(cudaOccupancyMaxPotentialBlockSize(
            &min_grid, &block_size, pfrt_bitcos_gemv_kernel, 0, 256
        ));
        block_size = ((block_size + 31) / 32) * 32;
        PFRT_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
            &active_blocks, pfrt_bitcos_gemv_kernel, block_size, 0
        ));
    } else if (kernel_kind == 2) {
        block_size = PFRT_WARP_SIZE;
        PFRT_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
            &active_blocks, pfrt_kv4_rl_attn_kernel, block_size, 0
        ));
    } else {
        return cudaErrorInvalidValue;
    }
    *out_block_size = block_size;
    *out_active_blocks_per_sm = active_blocks;
    return cudaSuccess;
}

cudaError_t pfrt_launch_quantize_act_i8_sccbb(
    const float* x_fp32,
    int8_t* x_q,
    float* x_scales,
    int32_t* y_sums,
    PfrtScCbbDesc in_sccbb,
    int32_t batch_size,
    int32_t cols,
    cudaStream_t stream
) {
    if (x_fp32 == nullptr || x_q == nullptr || x_scales == nullptr || y_sums == nullptr
        || batch_size <= 0 || cols <= 0) {
        return cudaErrorInvalidValue;
    }
    const int32_t threads = (cols >= 1024) ? 256 : 128;
    pfrt_quantize_act_i8_sccbb_kernel<<<batch_size, threads, 0, stream>>>(
        x_fp32, x_q, x_scales, y_sums, in_sccbb, batch_size, cols
    );
    return cudaGetLastError();
}

cudaError_t pfrt_launch_i2s_loopfold_batched(
    const uint8_t* w_i2s,
    float w_scale,
    const int8_t* x_q,
    const float* x_scales,
    const int32_t* y_sums,
    const float* x_fp32_dtr,
    const float* row_ratios,
    const float* lp_dst_gains,
    PfrtScCbbDesc in_sccbb,
    PfrtScCbbDesc out_sccbb,
    PfrtDtrDesc dtr,
    float* out,
    int32_t rows,
    int32_t cols,
    int32_t batch_size,
    cudaStream_t stream
) {
    if (w_i2s == nullptr || x_q == nullptr || x_scales == nullptr || y_sums == nullptr || out == nullptr
        || rows <= 0 || cols <= 0 || (cols % PFRT_I2S_BLOCK_WEIGHTS) != 0
        || batch_size <= 0 || batch_size > PFRT_CUDA_MAX_BATCH) {
        return cudaErrorInvalidValue;
    }
    constexpr int32_t WARPS_PER_BLOCK = 4;
    const int32_t block_threads = WARPS_PER_BLOCK * PFRT_WARP_SIZE;
    const int32_t grid_blocks = (rows + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK;

    pfrt_i2s_loopfold_b8_kernel<<<grid_blocks, block_threads, 0, stream>>>(
        w_i2s,
        w_scale,
        x_q,
        x_scales,
        y_sums,
        x_fp32_dtr,
        row_ratios,
        lp_dst_gains,
        in_sccbb,
        out_sccbb,
        dtr,
        out,
        rows,
        cols,
        batch_size
    );
    return cudaGetLastError();
}

cudaError_t pfrt_launch_bitcos_gemv_batched(
    const uint64_t* row_offsets,
    const float* row_scales,
    const uint8_t* row_stream,
    const int8_t* x_q,
    const float* x_scales,
    const float* x_fp32_dtr,
    const float* lp_dst_gains,
    PfrtScCbbDesc in_sccbb,
    PfrtScCbbDesc out_sccbb,
    PfrtDtrDesc dtr,
    float* out,
    int32_t rows,
    int32_t cols,
    int32_t batch_size,
    cudaStream_t stream
) {
    if (row_offsets == nullptr || row_scales == nullptr || row_stream == nullptr
        || x_q == nullptr || x_scales == nullptr || out == nullptr
        || rows <= 0 || cols <= 0 || (cols % PFRT_BITCOS_BLOCK_WEIGHTS) != 0
        || batch_size <= 0 || batch_size > PFRT_CUDA_MAX_BATCH) {
        return cudaErrorInvalidValue;
    }
    constexpr int32_t WARPS_PER_BLOCK = 4;
    const int32_t block_threads = WARPS_PER_BLOCK * PFRT_WARP_SIZE;
    const int32_t grid_blocks = (rows + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK;

    pfrt_bitcos_gemv_kernel<<<grid_blocks, block_threads, 0, stream>>>(
        row_offsets,
        row_scales,
        row_stream,
        x_q,
        x_scales,
        x_fp32_dtr,
        lp_dst_gains,
        in_sccbb,
        out_sccbb,
        dtr,
        out,
        rows,
        cols,
        batch_size
    );
    return cudaGetLastError();
}

cudaError_t pfrt_launch_kv4_rl_cow_attention(
    const float* q_all,
    PfrtCowKv4PageTable page_table,
    float inv_sqrt_d,
    int32_t use_i8_query_dot,
    float* out_all,
    cudaStream_t stream
) {
    if (q_all == nullptr || out_all == nullptr
        || page_table.num_beams <= 0 || page_table.num_q_heads <= 0
        || page_table.num_kv_heads <= 0 || (page_table.num_q_heads % page_table.num_kv_heads) != 0
        || page_table.head_dim <= 0 || (page_table.head_dim % 2) != 0 || page_table.head_dim > 256) {
        return cudaErrorInvalidValue;
    }
    const dim3 grid(static_cast<uint32_t>(page_table.num_q_heads), static_cast<uint32_t>(page_table.num_beams));
    const dim3 block(PFRT_WARP_SIZE);

    pfrt_kv4_rl_attn_kernel<<<grid, block, 0, stream>>>(
        q_all, page_table, inv_sqrt_d, use_i8_query_dot, out_all
    );
    return cudaGetLastError();
}

cudaError_t pfrt_launch_kv4_rl_scores(
    const float* q_all,
    PfrtKv4BlockView k_blk,
    int32_t num_q_heads,
    int32_t num_kv_heads,
    float inv_sqrt_d,
    float* scores_out,
    cudaStream_t stream
) {
    if (q_all == nullptr || scores_out == nullptr
        || num_q_heads <= 0 || num_kv_heads <= 0 || (num_q_heads % num_kv_heads) != 0
        || k_blk.dim <= 0 || (k_blk.dim % 2) != 0 || k_blk.dim > 256 || k_blk.seq_len < 0) {
        return cudaErrorInvalidValue;
    }
    if (k_blk.seq_len == 0) {
        return cudaSuccess;
    }
    pfrt_kv4_rl_scores_kernel<<<num_q_heads, PFRT_WARP_SIZE, 0, stream>>>(
        q_all, k_blk, num_q_heads, num_kv_heads, inv_sqrt_d, scores_out
    );
    return cudaGetLastError();
}

}  // extern "C"
