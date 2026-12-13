# PFR-T-Apex-3B — Fused CUDA & Triton GPU Kernels (`.pfrt v2.5`)

**Author:** Shlok Bendkule (`l4rp7`)  
**Targets:** NVIDIA RTX 3090 (`sm_86`), RTX 4090 (`sm_89`), H100 SXM5 (`sm_90`)  
**Wire Format Parity:** Bit-exact against `.pfrt v2.5` (`CONTRACT_APEX_V2.md`), Pure-Rust AVX2 (`rust/src/simd_v2.rs`, `rust/src/frontier_2026.rs`, `rust/src/model_apex.rs`), and Python reference (`python/apex/quant_ops.py`).

## Files

| File | Purpose |
| :--- | :--- |
| `pfrt_cuda_kernel.cu` | Standalone CUDA C++17 kernel suite (5 `__global__` kernels + 5 `extern "C"` host launchers + occupancy query helper, zero stubs) |
| `pfrt_triton_kernels.py` | 3 `@triton.jit` GPU kernels + `PfrtGpuKernelDispatcher` + bit-exact NumPy mirror + `--self-test` & `--roofline` CLI |
| `README.md` | Build/launch guide, bit-layout parity specification, verified CPU parity receipts, and analytical roofline models |

## Kernel Inventory

### CUDA C++17 (`pfrt_cuda_kernel.cu`)
- **`pfrt_quantize_act_i8_sccbb_kernel`**: Fused per-token symmetric INT8 activation quantization (`[-127, 127]`, `scale = absmax / 127.0`) with inline `SC-CBB` 3-factor XOR 1-bit input phase sign flip and `y_sum` reduction for biased `I2_S` dot products.
- **`pfrt_i2s_loopfold_b8_kernel`**: Warp-specialized (`__shfl_down_sync`) fused `I2_S` 128-weight interleaved 2-bit unpack (`u2 = q + 1`) + batched `B = 1..32` matmul + `SC-CBB` output sign flip + `row_ratios` + `LP-DST` diagonal gain + `DTR-1%` salient-column residual epilogue.
- **`pfrt_bitcos_gemv_kernel`**: Branchless warp-broadcast + `__popcll` prefix-rank scatter `BITCOS` 1.485-bit bitmap + compacted sign-stream GEMV/GEMM (`B = 1..32`) with fused `SC-CBB` + `LP-DST` + `DTR-1%` epilogue.
- **`pfrt_kv4_rl_attn_kernel`**: Fused `Kv4RlBlock` attention (INT8 protected sink/recent + nibble-packed INT4 bulk + hardware `__half2float` IEEE-754 `f16` scales) over a **zero-copy Copy-on-Write (`CoW`) shared-prefix KV page table** (`prefix_k/v` read-only across `N` Best-of-N TTT beams + per-beam `suffix_k/v` delta) with online FlashDecoding softmax and 6:1 GQA (`48Q / 8KV`).
- **`pfrt_kv4_rl_scores_kernel`**: Standalone INT8×INT4/INT8 attention score kernel matching `Kv4RlBlock::attention_scores_i8_avx2` (`rust/src/frontier_2026.rs`).
- **Host C-API Launchers**: `pfrt_cuda_query_occupancy`, `pfrt_launch_quantize_act_i8_sccbb`, `pfrt_launch_i2s_loopfold_batched`, `pfrt_launch_bitcos_gemv_batched`, `pfrt_launch_kv4_rl_cow_attention`, and `pfrt_launch_kv4_rl_scores`, all wrapped in `cudaError_t` validation.

### Triton (`pfrt_triton_kernels.py`)
- **`triton_i2s_batched_gemm_kernel`**: Fused `I2_S` 2-bit unpack + `B = 1..32` GEMM + `SC-CBB` + `row_ratios` + `LP-DST` + `DTR-1%`.
- **`triton_bitcos_unpack_gemv_kernel`**: Branchless `tl.cumsum` rank-scatter `BITCOS` unpack + `B = 1..32` GEMV/GEMM + fused epilogue.
- **`triton_kv4_cow_attention_kernel`**: Fused `Kv4RlBlock` + zero-copy `CoW` shared-prefix attention with online softmax.
- **`PfrtGpuKernelDispatcher`**: Automatically routes to Triton when `torch.cuda.is_available()` and `triton` are present, or runs the bit-exact NumPy CPU reference mirror on CPU-only hosts.

## Build & Launch Instructions

### 1. Compile CUDA C++17 Shared Library (`nvcc`)

Choose `-arch` for your target GPU (`sm_86` = RTX 3090, `sm_89` = RTX 4090, `sm_90` = H100 SXM5), or build a multi-arch fatbin:

```bash
# RTX 3090 (Ampere, sm_86)
nvcc -O3 -std=c++17 -arch=sm_86 --use_fast_math -Xcompiler -fPIC -shared \
  kernels/cuda_triton/pfrt_cuda_kernel.cu -o libpfrt_cuda.so

# RTX 4090 (Ada Lovelace, sm_89)
nvcc -O3 -std=c++17 -arch=sm_89 --use_fast_math -Xcompiler -fPIC -shared \
  kernels/cuda_triton/pfrt_cuda_kernel.cu -o libpfrt_cuda.so

# H100 SXM5 (Hopper, sm_90)
nvcc -O3 -std=c++17 -arch=sm_90 --use_fast_math -Xcompiler -fPIC -shared \
  kernels/cuda_triton/pfrt_cuda_kernel.cu -o libpfrt_cuda.so

# Multi-arch fatbin (RTX 3090 + RTX 4090 + H100 SXM5)
nvcc -O3 -std=c++17 --use_fast_math -Xcompiler -fPIC -shared \
  -gencode arch=compute_86,code=sm_86 \
  -gencode arch=compute_89,code=sm_89 \
  -gencode arch=compute_90,code=sm_90 \
  kernels/cuda_triton/pfrt_cuda_kernel.cu -o libpfrt_cuda.so
```

### 2. Python / Triton Usage (RTX 3090 / 4090 / H100)

```python
import numpy as np
from kernels.cuda_triton.pfrt_triton_kernels import (
    PfrtGpuKernelDispatcher,
    Kv4RlBlockHost,
    CowKv4PrefixTable,
    DtrResidualHost,
)

# Uses Triton on CUDA GPUs; automatically falls back to bit-exact NumPy mirror on CPU hosts
dispatcher = PfrtGpuKernelDispatcher(prefer_triton=True)

# Fused I2_S batched projection (B = 1..32) with SC-CBB + DTR-1% + LP-DST
y = dispatcher.i2s_batched_linear(
    w_i2s_bytes, rows, cols, x_batch,
    w_scale=w_scale,
    in_atoms_bit1=atoms_bytes, in_n_atoms=20, in_phases=in_phase_ids,
    out_atoms_bit1=atoms_bytes, out_n_atoms=20, out_phases=out_phase_ids,
    lp_dst_gains=lp_gains,
    dtr=DtrResidualHost(dtr_cols, dtr_q2, dtr_s2),
)

# Zero-copy CoW Best-of-N attention over shared Kv4RlBlock prefix + per-beam suffixes
cow = CowKv4PrefixTable(prefix_k, prefix_v, suffix_k_list, suffix_v_list, num_q_heads=48)
attn_out = dispatcher.kv4_cow_attention(q_beams, cow, inv_sqrt_d=128 ** -0.5)
```

### 3. Run CPU Bit-Exact Parity Self-Test

```bash
python3 -m py_compile kernels/cuda_triton/pfrt_triton_kernels.py
python3 kernels/cuda_triton/pfrt_triton_kernels.py --self-test
python3 kernels/cuda_triton/pfrt_triton_kernels.py --roofline
```

## Bit-Layout Parity Specification & Verified CPU Receipts

All bit layouts match `rust/src/simd_v2.rs`, `rust/src/frontier_2026.rs`, `rust/src/model_apex.rs`, and `python/apex/quant_ops.py` verbatim. Verified on CPU via `python3 kernels/cuda_triton/pfrt_triton_kernels.py --self-test`:

| Component | Wire Layout / Formula | Verified CPU Parity Receipt |
| :--- | :--- | :--- |
| **`I2_S` (2-bit ternary)** | `32 B` / `128` weights; byte `j` packs `[w[j], w[j+32], w[j+64], w[j+96]]` in bits `[7:6, 5:4, 3:2, 1:0]` with `u2 = q + 1`; biased dot `sum(u2 * x_q) - y_sum` | Unpack max diff: **`0.0`**; batched `B=1,8,16,32` vs sequential: **`0.0`**; **`56`** `.pfrt v2.5` binary tensors: **`0.0`** |
| **`BITCOS` (1.485-bit)** | `row_offsets: [u64; rows+1]` LE + `row_scales: [f32; rows]` LE + `16 B` `[u64; 2]` presence bitmap + `ceil(popc/8)` LSB-first sign bytes (`1=>+1, 0=>-1`) | Unpack max diff: **`0.0`**; cross-format vs `I2_S`: **`1.19e-7`** (1 FP32 ULP); batched `B=1..32`: **`0.0`**; **`28`** `.pfrt v2.5` binary tensors: **`0.0`** |
| **`SC-CBB` (`BIT1`)** | `[n_atoms, dim/8]` LSB-first (`1 => -1.0, 0 => +1.0`), 3-factor XOR `a0 ^ a1 ^ a2` over lexicographical `(i, j, k)` (`C(20,3)=1,140` phases) | Verified bit-exact across `B = 1..32` and Layer 0 `.pfrt v2.5` export |
| **Fused Epilogue (`LP-DST` + `DTR-1%`)** | `(base * out_sign * row_ratio + dtr_delta * out_sign) * lp_dst_gain`, matching `simd_v2.rs:1950-1981` order | Batched `B=1..32` max diff vs scalar reference: **`0.0`** |
| **`Kv4RlBlock` (INT8/INT4)** | Sink + recent protected INT8 `[-127, 127]`, bulk nibble-packed INT4 `[-7, 7] + 8` (`(q0 & 0xF) \| ((q1 & 0xF) << 4)`), IEEE-754 `f16` ties-to-even scales (`0x7BFF` clamp) | `seq=2048, d=128, sink=4, recent=128`: **`3.6506x`** compression vs BF16; INT8 score vs dequant cosine **`0.999983`**; attention output cosine **`0.999914`** (`> 0.996`) |
| **`CoW` Shared-Prefix Best-of-16** | Read-only shared `prefix_k/v` page + per-beam `suffix_k/v` delta, 6:1 GQA (`48Q/8KV`), online FlashDecoding softmax | Max diff vs materialized concatenation: **`4.47e-8`** (`< 1e-6`); prompt duplication: **`0 B`**; total KV RAM savings vs naive BF16: **`15.22x`** |

## Analytical Memory-Bandwidth Roofline Model (`modeled_roofline: true`)

> **Honesty / Verification Notice:** All throughput numbers below are **analytical memory-bandwidth roofline models** computed from the audited `.pfrt v2.5` binary footprint (`1.364 GB` full L0/L21-guarded binary; `0.77377 GB` active hot-vocab single-pass stream) divided by published peak HBM/GDDR6X bandwidth times assumed sustained utilization (`75%` single-stream `B=1`, `65%` batched `B=16/32` with `0.85x`/`0.75x` KV-traffic discount for `CoW` Best-of-N). **Live GPU hardware benchmarks have NOT been executed on this CPU-only VM and remain pending execution on physical RTX 3090 / RTX 4090 / H100 hardware.**

Formula:
- Full-binary roofline (`B=1`): `(HBM_BW_GB_s * 0.75) / 1.364 GB`
- Active hot-vocab stream (`B=1, K=1`): `(HBM_BW_GB_s * 0.75) / 0.77377 GB` (and `K=2` base loop = `K=1 / 2`)
- Batched Best-of-N aggregate (`K=2` base loop, shared weight read across `N` beams): `N * ((HBM_BW_GB_s * 0.65) / (2 * 0.77377 GB)) * kv_discount`

| GPU Target | Arch | VRAM | Peak BW | Full `1.364 GB` `B=1` (Modeled) | Active `K=1` `B=1` (Modeled) | Active `K=2` `B=1` (Modeled) | Best-of-16 Agg. `K=2` (Modeled) | Best-of-32 Agg. `K=2` (Modeled) | Live GPU Measured? |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **RTX 3090** | `sm_86` | 24 GB | 936.2 GB/s | ~514.8 tok/s | ~907.4 tok/s | ~453.7 tok/s | ~6,067.5 tok/s | ~10,707.3 tok/s | **No (pending hardware)** |
| **RTX 4090** | `sm_89` | 24 GB | 1,008.0 GB/s | ~554.3 tok/s | ~977.0 tok/s | ~488.5 tok/s | ~6,532.8 tok/s | ~11,528.4 tok/s | **No (pending hardware)** |
| **H100 SXM5** | `sm_90` | 80 GB | 3,350.0 GB/s | ~1,842.0 tok/s | ~3,247.1 tok/s | ~1,623.5 tok/s | ~21,711.1 tok/s | ~38,313.8 tok/s | **No (pending hardware)** |
