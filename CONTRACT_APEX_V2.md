# PFR-T-Apex-3B — Shared Engineering & Binary Contract (v2.0)

**Author / Maintainer Credit (docs/README/metadata only):** Shlok Bendkule (`l4rp7`)
**STRICT NAMING RULE:** NEVER use the author's surname in ANY filename, directory name, Cargo package, Rust/Python identifier, JSON field, or binary magic! Use `pfrt_apex`, `apex`, `l4rp7`.

---

## 1. Model Configurations (Exact `Nanbeige4.3-3B` Geometry + Smoke Test)

### 1.1 `Apex3BConfig` (Grafting Apache-2.0 `Nanbeige/Nanbeige4.3-3B`)
All linear dimensions are exact multiples of 128 (`I2_S` / `BITCOS` / AVX2 128-weight block aligned):
- `arch`: `"pfrt_apex_v2"`
- `base_model_id`: `"Nanbeige/Nanbeige4.3-3B"`
- `hidden_size`: `3072` (24 × 128)
- `intermediate_size`: `10752` (84 × 128)
- `num_hidden_layers`: `22`
- `num_attention_heads`: `48` (`head_dim = 128`, `q_dim = 6144 = 48 × 128`)
- `num_key_value_heads`: `8` (`kv_dim = 1024 = 8 × 128`, 6:1 GQA)
- `head_dim`: `128`
- `vocab_size`: `166144` (`tie_word_embeddings = false`)
- `hot_vocab_size`: `16384` (L3-resident `FT-LMH` Hot INT6 bank; remaining `149760` in Cold INT4)
- `max_position_embeddings`: `524288`
- `rope_theta`: `120000000.0`
- `num_loops_base`: `2` (exact step-0 match to stock `Nanbeige4.3-3B`)
- `max_loops`: `16` (adaptive `TaH2` $K \in \{1..16\}$)
- `arloop_window`: `4` (sliding-window depth attention across loop states)
- `sccbb_n_atoms`: `20` (1-bit orthogonal sign atoms, $\binom{20}{3} = 1140$ phases)
- `atlas_dim`: `512` (`.tfat-v2` value dimension; injected at entry $p=0$ and milestone $p \bmod 4 == 0$)
- `boundary_guard_int4`: `false` by default (auto-flips to `true` for `L0` and `L21` if Stage-1 short-form parity drops >1.5%)
- `ft_lmh_entropy_threshold`: `0.65` (cold-vocab fallback threshold on hot-16K softmax entropy)
- `residual_kv_bits`: `2` (`ResidualQuant` rotated INT2 residuals for Pass 1 vs Pass 2 anchor; `Mature-V` shared prefix for $p \ge 3$)

**Exact Analytical Parameter Accounting (`Apex3BConfig`):**
- Per physical layer:
  - Attn: `q_proj (6144×3072)` + `k_proj (1024×3072)` + `v_proj (1024×3072)` + `o_proj (3072×6144)` = `44,040,192`
  - SwiGLU: `gate_proj (10752×3072)` + `up_proj (10752×3072)` + `down_proj (3072×10752)` = `99,090,432`
  - Layer norms: `input_layernorm (3072)` + `post_attention_layernorm (3072)` = `6,144`
  - Total per layer = `143,136,768` (`22` layers = `3,149,008,896`, `~3.149B`)
- Untied Embeddings & `lm_head`:
  - `embed_tokens (166144×3072)` = `510,394,368`
  - `lm_head (166144×3072)` = `510,394,368`
  - Final RMSNorm = `3,072`
- `PFR-T-Apex` Adapters (`LP-DST` per-pass diagonal gains `22 × 16 × 3072`, `TaH2` halting head, `ARLoop` W=4 depth gates, `UltraMemV2` entry + milestone `.tfat-v2` SiLU-gated bridges, `Clocked ODE` retention scalars, `SC-CBB` 1-bit bank): `~18.5M` params
- **Total Neural Model**: `~4.188B` params (`~1.16 GB` `.pfrt` v2 pure `BITCOS`, `~1.25 GB` with `L0/L21` INT4 boundary guard) + **`43.5B` cold `.tfat-v2` Atlas**.

### 1.2 `TinyApexSmokeConfig` (Deterministic Fast VM & Cross-Language Parity Test)
Every linear dim divisible by 128 (`hidden_size=256`, `intermediate_size=512`, `q_dim=256`, `kv_dim=128`, `atlas_dim=128`):
- `hidden_size`: `256`
- `intermediate_size`: `512`
- `num_hidden_layers`: `4`
- `num_attention_heads`: `4` (`head_dim = 64`, `q_dim = 256`)
- `num_key_value_heads`: `2` (`kv_dim = 128`, 2:1 GQA)
- `head_dim`: `64`
- `vocab_size`: `512`
- `hot_vocab_size`: `128`
- `max_position_embeddings`: `2048`
- `rope_theta`: `10000.0`
- `num_loops_base`: `2`
- `max_loops`: `8`
- `arloop_window`: `4`
- `sccbb_n_atoms`: `20`
- `atlas_dim`: `128`
- `boundary_guard_int4`: `false`
- `ft_lmh_entropy_threshold`: `0.65`
- `residual_kv_bits`: `2`

---

## 2. `.pfrt` v2 Binary File Format (Bit-Exact Python <-> Rust Contract)

All integers are little-endian (`<`).
1. **Fixed Preamble (16 bytes)**:
   - Bytes `0..8`: `magic = b"PFRT\x02\x00\x00\x00"` (version 2)
   - Bytes `8..16`: `header_json_len` (`u64`)
2. **UTF-8 JSON Header** (`header_json_len` bytes):
   ```json
   {
     "format_version": 2,
     "arch": "pfrt_apex_v2",
     "config": { ... },
     "tensors": [
       {
         "name": "layers.0.self_attn.q_proj.weight",
         "dtype": "BITCOS",
         "shape": [256, 256],
         "offset": 0,
         "nbytes": 12288,
         "scale": 0.04125,
         "group_size": 128,
         "meta": {"nnz": 31000}
       }
     ]
   }
   ```
3. **Zero Padding**: Pad with `0x00` bytes so `payload_start = align_up_64(16 + header_json_len)`.
4. **Tensor Payload Region**: Every tensor `offset` is relative to `payload_start` and **64-byte aligned**.

### 2.1 Supported `dtype` Encodings (Exact Bit Layouts!)
1. **`I2_S`** (BitNet 128-weight interleaved 2-bit ternary):
   - Requires `cols % 128 == 0`. For each row `r`, each 128-weight chunk packs into 32 bytes:
   - Trit mapping: `-1 -> 0`, `0 -> 1`, `+1 -> 2`.
   - Byte `j` (`0..32`) packs `[w[j], w[j+32], w[j+64], w[j+96]]` into bits `[7:6, 5:4, 3:2, 1:0]`:
     `byte[j] = (code(j) << 6) | (code(j+32) << 4) | (code(j+64) << 2) | code(j+96)`.
   - Dequantization: `w_fp32 = (code - 1) * tensor.scale`.
2. **`BITCOS`** (1.485-bit Bitmap + Compacted Sign Stream, `arXiv:2609.16338`):
   - Row-major 128-weight blocks (`cols % 128 == 0`). Per-row structure for fast parallel AVX2/BMI2 `pdep` unpack:
   - Payload begins with `row_offsets: [u64; rows + 1]` (byte offsets into the packed row stream relative to start of row stream) followed by `row_scales: [f32; rows]` (per-row absmean scale), followed by packed rows:
   - Each 128-weight block inside a row stores:
     - `presence_bitmap`: `16 bytes` (`[u64; 2]` little-endian, bit `i` = `1` iff `q[i] != 0`).
     - `sign_bytes`: `ceil(popcount(presence_bitmap) / 8)` bytes, packing 1 bit per non-zero weight in ascending index order (`1` = `+1`, `0` = `-1`, LSB-first within each byte).
   - Exact storage: `1.0 + (1 - sparsity)` bits/weight (`~1.485 bpw` at 51.5% zeros; `~1.38 bpw` at 62% zeros!).
   - Unpack rule: For bit `i` in `0..128`: if `(bitmap >> i) & 1 == 0` -> `0`; else pop next sign bit `s` -> `+1` if `s == 1` else `-1`; multiply by `row_scales[r]`.
3. **`BIT1`** (1-bit packed `SC-CBB` sign atoms):
   - Shape `[n_atoms, dim]`, `dim % 64 == 0`. Packed LSB-first into `u64` words (`1` = negative flip `-1.0`, `0` = `+1.0`, matching `vpsllvd + vxorps` sign-bit XOR!).
4. **`Q4_G256`** (Symmetric INT4 group-256 for `embed_tokens`, Cold `FT-LMH`, optional `L0/L21` boundary guard):
   - Requires `cols % 256 == 0` (or `cols % 128 == 0` with `group_size = min(256, cols)` stored in descriptor `group_size`).
   - Per group of `G` weights: `scale: f32` (4 bytes, `max(|w|) / 7.0`) followed by `G / 2` bytes packing pairs `(q0, q1)` in `[-7, +7]` biased by `+8` into `[1, 15]`: `byte = ((q0 + 8) & 0xF) | (((q1 + 8) & 0xF) << 4)`.
5. **`Q6_G256`** (Symmetric INT6 group-256 for Hot `FT-LMH` `lm_head`):
   - Per group of `G` weights (`group_size` in descriptor, divisible by 4): `scale: f32` (4 bytes, `max(|w|) / 31.0`) followed by `G` signed `i8` bytes clamped to `[-31, +31]` (stored as `i8` for zero-unpack-overhead AVX2 `vpmaddubsw`/`vpmaddwd`, or packed 6-bit on disk; **CONTRACT CHOICE: store packed 6-bit on disk (`3 bytes` per 4 weights: `4 × 6 = 24 bits` LSB-first, biased by `+32` into `[1, 63]`) so disk size is strictly 6.125 bpw, unpacked into `i8` on load for L3-cache AVX2!**).
6. **`F32`** (Raw IEEE-754 little-endian `f32` array).

### 2.2 Canonical Tensor Names in `.pfrt` v2
- `embed_tokens.weight` (`Q4_G256`, `[vocab_size, hidden_size]`)
- `lm_head.hot_ids` (`F32` or `I32` — **CONTRACT: store `lm_head.hot_ids` in JSON `meta.hot_vocab_ids` OR `F32` exact integer indices `[hot_vocab_size]`, AND store `lm_head.cold_ids` as complement! Specifically: store `lm_head.hot_ids` as `F32` exact token IDs `[hot_vocab_size]` + `lm_head.hot_weight` (`Q6_G256`, `[hot_vocab_size, hidden_size]`) + `lm_head.cold_weight` (`Q4_G256`, `[vocab_size - hot_vocab_size, hidden_size]`)** — zero extra dtype needed!)
- `norm.weight` (`F32`, `[hidden_size]`)
- `sccbb.atoms` (`BIT1`, `[sccbb_n_atoms, hidden_size]`)
- `tah2.gate.weight` (`F32`, `[1, hidden_size + 4]`) — takes `[h_pooled (hidden_size), atlas_conf, atlas_min_hamming, loop_frac, entropy]` -> continuation logit!
- `tah2.gate.bias` (`F32`, `[1]`)
- `arloop.depth_q` (`F32`, `[arloop_window + 1, hidden_size]`) — lightweight depth attention query weights
- `clock_ode.lambda` (`F32`, `[num_hidden_layers]`) — positive retention rates $\lambda_l$, step-scaled as $\alpha_l = 1 - \lambda_l / K$
- `atlas.query_proj.weight` (`F32`, `[256, hidden_size]`)
- `atlas.gate_proj.weight` (`F32`, `[atlas_dim, hidden_size]`) — `UltraMemV2` SiLU gate
- `atlas.out_proj.weight` (`F32`, `[hidden_size, atlas_dim]`) — `UltraMemV2` value fusion out
- `atlas.norm.weight` (`F32`, `[atlas_dim]`)
- Per layer `i` in `0..num_hidden_layers`:
  - `layers.{i}.input_layernorm.weight` (`F32`, `[hidden_size]`)
  - `layers.{i}.post_attention_layernorm.weight` (`F32`, `[hidden_size]`)
  - `layers.{i}.self_attn.q_proj.weight` (`BITCOS` or `Q4_G256` if boundary guard, `[q_dim, hidden_size]`)
  - `layers.{i}.self_attn.k_proj.weight` (`BITCOS` or `Q4_G256`, `[kv_dim, hidden_size]`)
  - `layers.{i}.self_attn.v_proj.weight` (`BITCOS` or `Q4_G256`, `[kv_dim, hidden_size]`)
  - `layers.{i}.self_attn.o_proj.weight` (`BITCOS` or `Q4_G256`, `[hidden_size, q_dim]`)
  - `layers.{i}.mlp.gate_proj.weight` (`BITCOS` or `Q4_G256`, `[intermediate_size, hidden_size]`)
  - `layers.{i}.mlp.up_proj.weight` (`BITCOS` or `Q4_G256`, `[intermediate_size, hidden_size]`)
  - `layers.{i}.mlp.down_proj.weight` (`BITCOS` or `Q4_G256`, `[hidden_size, intermediate_size]`)
  - `layers.{i}.lp_dst.attn_gain` (`F32`, `[max_loops, hidden_size]`) — initialized to `1.0`
  - `layers.{i}.lp_dst.mlp_gain` (`F32`, `[max_loops, hidden_size]`) — initialized to `1.0`

---

## 3. `.tfat-v2` Fact Atlas Contract (Compatible + RaBitQ Upgraded)

Retains full compatibility with `pfrt_hybrid_512m/rust/src/tfat_atlas.rs`:
- Magic `b"TFAT\x02\x00\x00\x00"`, 64-byte header, bucket directory, SoA 256-bit `TfatKey256` keys (`[u64; 4]`) rotated by deterministic seeded Walsh-Hadamard + sign-flip orthogonal transform $P^{-1} = H \cdot \mathrm{diag}(s)$, packed INT4/ternary value payloads, optional `bg_df.bin` (`u16` IDF access counts) and `irq_super.bin` (2-level 256-super-centroid coarse index).
- `CRLEM-v2` Episodic Overlay supports `StaticFallback`, `ExactOverride`, `CalibratedBlend`, AND **`AntipodalRetract`** (`UUE-L`, `arXiv:2611.17864`: subtracts stale static value cleanly without mutating read-only `mmap` shards!).
- Returns `AtlasQueryResult { value: Vec<f32>, min_hamming: u32, confidence: f32, had_conflict: bool }` which feeds directly into **`TaH2` Atlas-Triggered Reflexive Looping**!

---

## 4. VM Environment & Verification Rules

- **VM Python**: `python3 3.11.2`, `numpy 2.1.3` (NO `jax` or `torch` installed on VM!). Every Python module MUST guard `jax`/`safetensors`/`huggingface_hub` imports gracefully so `py_compile`, config/HBM audits, pure-NumPy math/parity tests, `.pfrt` v2 export, and `.tfat-v2` compilation run 100% natively on this VM AND seamlessly accelerate on Free Colab TPU v5e-1 (`jax[tpu]`).
- **VM Rust**: `rustc 1.63.0`, offline cargo cache has ONLY `rayon = "1.10"`. Zero other external crates! No `let ... else`, no `is_some_and`, no `OnceLock`. Must compile with **0 warnings** under `RUSTFLAGS="-C target-cpu=native" cargo test --release --offline`.
- **Express Mode (Free Colab Friendly)**: Every stage supports `--mode express` (finishes Stage 0+1+2+export in a SINGLE **1–2 hour** Free Colab TPU v5e-1 session!) AND `--mode full` (multi-session auto-resuming overnight/across days with 7-min atomic Drive saves!).
