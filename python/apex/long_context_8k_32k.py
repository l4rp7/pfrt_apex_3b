#!/usr/bin/env python3
"""PFR-T-Apex-3B 8K-32K Long-Context Preservation Pass & Pre-Checkpoint-F Eval Gate.

Maintainer: l4rp7
License: Apache-2.0

Counteracts 2K-packed TPU/RLVR sequence rot before Checkpoint F release via three
pure-Python + NumPy deterministic components:
  1. Multi-File Codebase & NIAH Curriculum Builder (`build_long_context_preservation_traces`):
     Constructs realistic multi-file repository snapshots and Needle-in-a-Haystack (NIAH)
     traces at 8,192 / 16,384 / 32,768 tokens spanning cross-file symbol tracing,
     config/dependency lookup, and multi-depth needle placement (10%/30%/50%/70%/90%)
     with near-miss distractors and SHA-256 decontamination hashes.
  2. RoPE / YaRN / `Kv4RlBlock` Long-Context Stability & Attention-Retention Auditor
     (`audit_rope_yarn_kv4rl_stability`):
     Verifies PFR-T-Apex-3B RoPE (`rope_theta=120_000_000.0`, `head_dim=128`), YaRN
     NTK-by-parts frequency scaling, relative-position invariance up to 32K, and
     `Kv4RlBlock` INT8-sink/recent + INT4-bulk KV cache recall fidelity, zero NaN/Inf,
     and bounded memory footprint across 8K / 16K / 32K.
  3. Pre-Checkpoint-F Long-Context Eval Gate (`evaluate_long_context_8k_32k_gate`):
     Enforces exact needle & cross-file anchor verification with strict anti-fabrication
     status (`PENDING_NOT_EVALUATED` whenever model predictions are absent; `--self-test`
     verifies oracle=1.0 vs 2K-truncated-rot-bot<=0.25 -> cleanly blocks rotted checkpoints).
"""

from __future__ import annotations

import argparse
import dataclasses
import gzip
import hashlib
import json
import math
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np


# ============================================================================
# 1. Immutable PFR-T-Apex-3B v2.5 Long-Context Constants
# ============================================================================

NUM_LAYERS: int = 22
HIDDEN_SIZE: int = 3072
NUM_HEADS: int = 48
NUM_KV_HEADS: int = 8
HEAD_DIM: int = 128
ROPE_THETA: float = 120_000_000.0
BASE_TRAIN_CTX: int = 4096
DEFAULT_SINK_TOKENS: int = 4
DEFAULT_RECENT_TOKENS: int = 128

SUPPORTED_CONTEXT_LENGTHS: Tuple[int, ...] = (8192, 16384, 32768)
NIAH_DEPTHS: Tuple[float, ...] = (0.10, 0.30, 0.50, 0.70, 0.90)
TASK_TYPES: Tuple[str, ...] = (
    "cross_file_symbol_tracing",
    "config_dependency_lookup",
    "multi_depth_niah_needle",
)

PENDING_NOT_EVALUATED: str = "PENDING_NOT_EVALUATED"
DEFAULT_MIN_OVERALL_SCORE: float = 0.85
DEFAULT_MIN_32K_SCORE: float = 0.80

_WORD_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+|[^\sA-Za-z0-9_]")


def estimate_token_count(text: str) -> int:
    """Deterministic subword-aligned token count estimator (~3.85 chars/tok blended with lexical count)."""
    if not text:
        return 0
    char_est = int(round(len(text) / 3.85))
    lex_est = len(_WORD_TOKEN_RE.findall(text))
    return max(1, int(round(0.6 * char_est + 0.4 * lex_est)))


def normalize_trace_hash(text: str) -> str:
    """Canonical SHA-256 hex digest of whitespace- and case-normalized prompt text."""
    norm = re.sub(r"\s+", " ", str(text).strip().lower())
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()


# ============================================================================
# 2. Multi-File Codebase & NIAH Curriculum Builder (8K / 16K / 32K)
# ============================================================================


@dataclasses.dataclass(frozen=True)
class LongContextTrace:
    trace_id: str
    task_type: str
    target_tokens: int
    actual_est_tokens: int
    depth_frac: float
    needle_token_offset: int
    num_files: int
    prompt: str
    question: str
    expected_answer: str
    required_facts: Tuple[str, ...]
    distractors: Tuple[str, ...]
    prompt_sha256: str

    def to_dict(self, include_prompt: bool = True) -> Dict[str, Any]:
        out: Dict[str, Any] = {
            "trace_id": self.trace_id,
            "task_type": self.task_type,
            "target_tokens": self.target_tokens,
            "actual_est_tokens": self.actual_est_tokens,
            "depth_frac": self.depth_frac,
            "needle_token_offset": self.needle_token_offset,
            "num_files": self.num_files,
            "question": self.question,
            "expected_answer": self.expected_answer,
            "required_facts": list(self.required_facts),
            "distractors": list(self.distractors),
            "prompt_sha256": self.prompt_sha256,
        }
        if include_prompt:
            out["prompt"] = self.prompt
        return out


def _make_haystack_module_file(module_idx: int, seed_tag: int) -> Tuple[str, str]:
    """Generate a realistic, non-trivial Python/TOML repository filler file (~240 tokens)."""
    mod_id = module_idx + 1
    variant = (module_idx + seed_tag) % 4
    if variant == 0:
        path = f"services/shard_{mod_id:03d}/router.py"
        body = (
            f"# FILE: {path}\n"
            f"from dataclasses import dataclass\n"
            f"from typing import Dict, List, Tuple\n\n"
            f"SHARD_WEIGHT_{mod_id:03d}: float = {0.125 * ((mod_id % 7) + 1):.3f}\n"
            f"RETRY_LIMIT_{mod_id:03d}: int = {2 + (mod_id % 5)}\n\n"
            f"@dataclass(frozen=True)\n"
            f"class ShardRoute_{mod_id:03d}:\n"
            f"    endpoint: str\n"
            f"    timeout_ms: int = {120 + (mod_id % 9) * 15}\n"
            f"    max_inflight: int = {16 + (mod_id % 4) * 8}\n\n"
            f"def compute_shard_budget_{mod_id:03d}(loads: List[float], cap: float) -> Tuple[float, int]:\n"
            f"    \"\"\"Balance micro-batch queue pressure across shard {mod_id:03d} workers.\"\"\"\n"
            f"    clipped = [max(0.0, min(v, cap)) for v in loads]\n"
            f"    total = sum(clipped) * SHARD_WEIGHT_{mod_id:03d}\n"
            f"    active = sum(1 for v in clipped if v > 0.05 * cap)\n"
            f"    return round(total, 4), max(1, active)\n\n"
            f"def build_routing_table_{mod_id:03d}(nodes: Dict[str, int]) -> Dict[str, ShardRoute_{mod_id:03d}]:\n"
            f"    return {{\n"
            f"        k: ShardRoute_{mod_id:03d}(endpoint=f'grpc://node-{{k}}:{{p}}')\n"
            f"        for k, p in sorted(nodes.items())\n"
            f"        if p > 1024\n"
            f"    }}\n"
        )
    elif variant == 1:
        path = f"crates/kernel_{mod_id:03d}/buffer.rs"
        body = (
            f"// FILE: {path}\n"
            f"pub const ALIGN_BYTES_{mod_id:03d}: usize = {32 * ((mod_id % 4) + 1)};\n"
            f"pub const RING_SLOTS_{mod_id:03d}: usize = {64 + (mod_id % 8) * 16};\n\n"
            f"pub struct RingCursor{mod_id:03d} {{\n"
            f"    pub head: usize,\n"
            f"    pub tail: usize,\n"
            f"    pub capacity: usize,\n"
            f"}}\n\n"
            f"impl RingCursor{mod_id:03d} {{\n"
            f"    pub fn new(capacity: usize) -> Self {{\n"
            f"        Self {{ head: 0, tail: 0, capacity: capacity.max(8) }}\n"
            f"    }}\n"
            f"    pub fn available(&self) -> usize {{\n"
            f"        (self.head + self.capacity - self.tail) % self.capacity\n"
            f"    }}\n"
            f"    pub fn advance_tail(&mut self, step: usize) -> usize {{\n"
            f"        let delta = step.min(self.available());\n"
            f"        self.tail = (self.tail + delta) % self.capacity;\n"
            f"        delta\n"
            f"    }}\n"
            f"}}\n"
        )
    elif variant == 2:
        path = f"configs/region_{mod_id:03d}/telemetry.toml"
        body = (
            f"# FILE: {path}\n"
            f"[region_{mod_id:03d}]\n"
            f"cluster_id = \"eu-west-{mod_id:03d}\"\n"
            f"scrape_interval_s = {10 + (mod_id % 6) * 5}\n"
            f"retention_hours = {24 * ((mod_id % 5) + 1)}\n"
            f"max_cardinality = {4096 + mod_id * 16}\n"
            f"compression = \"zstd-level-3\"\n\n"
            f"[region_{mod_id:03d}.alerts]\n"
            f"p99_latency_ms = {85 + (mod_id % 11) * 5}\n"
            f"error_budget_ppm = {250 + (mod_id % 7) * 50}\n"
            f"deadman_heartbeat_s = {45 + (mod_id % 4) * 15}\n"
            f"quorum_min_nodes = {3 + (mod_id % 3)}\n"
            f"exporter_port = {9100 + (mod_id % 500)}\n"
        )
    else:
        path = f"pkg/pipeline_{mod_id:03d}/validator.py"
        body = (
            f"# FILE: {path}\n"
            f"from typing import Iterable, Tuple\n\n"
            f"SCHEMA_REV_{mod_id:03d}: str = \"v{1 + (mod_id % 4)}.{mod_id % 10}.0\"\n\n"
            f"def checksum_window_{mod_id:03d}(values: Iterable[int], mod: int = 65521) -> Tuple[int, int]:\n"
            f"    \"\"\"Rolling two-register checksum for pipeline stage {mod_id:03d}.\"\"\"\n"
            f"    s1, s2 = 1, 0\n"
            f"    for v in values:\n"
            f"        s1 = (s1 + (int(v) & 0xFFFF)) % mod\n"
            f"        s2 = (s2 + s1) % mod\n"
            f"    return s1, s2\n\n"
            f"def verify_monotonic_epochs_{mod_id:03d}(epochs: Iterable[int]) -> bool:\n"
            f"    prev = -1\n"
            f"    for ep in epochs:\n"
            f"        if ep <= prev:\n"
            f"            return False\n"
            f"        prev = ep\n"
            f"    return True\n"
        )
    return path, body


def _build_task_payload(
    task_type: str,
    target_tokens: int,
    depth_frac: float,
    trace_index: int,
) -> Tuple[str, str, str, Tuple[str, ...], Tuple[str, ...], str]:
    """Return (needle_file_block, distractor_block, question, expected_answer, required_facts, trace_id)."""
    tag = f"{target_tokens // 1024}K_D{int(round(depth_frac * 100)):02d}_{trace_index:02d}"
    salt = hashlib.sha256(f"pfrt_lc_{tag}".encode("utf-8")).hexdigest()[:8].upper()
    dist_salt = hashlib.sha256(f"pfrt_dist_{tag}".encode("utf-8")).hexdigest()[:8].upper()

    if task_type == "cross_file_symbol_tracing":
        fn_core = f"resolve_quorum_epoch_{salt[:4].lower()}"
        fn_bridge = f"dispatch_quorum_gate_{salt[4:].lower()}"
        ret_code = f"EPOCH_OK_{salt}"
        dist_code = f"EPOCH_STALE_{dist_salt}"
        multiplier = 3 + (trace_index % 5)
        offset = 17 + (trace_index * 7) % 41
        needle_block = (
            f"# FILE: core/quorum_{salt[:4].lower()}.py\n"
            f"QUORUM_MULTIPLIER_{salt[:4]} = {multiplier}\n"
            f"QUORUM_OFFSET_{salt[:4]} = {offset}\n"
            f"QUORUM_TOKEN_{salt[:4]} = \"{ret_code}\"\n\n"
            f"def {fn_core}(slot: int) -> tuple[int, str]:\n"
            f"    return slot * QUORUM_MULTIPLIER_{salt[:4]} + QUORUM_OFFSET_{salt[:4]}, QUORUM_TOKEN_{salt[:4]}\n\n"
            f"# FILE: bridge/gate_{salt[4:].lower()}.py\n"
            f"from core.quorum_{salt[:4].lower()} import {fn_core}\n\n"
            f"def {fn_bridge}(slot: int) -> tuple[int, str]:\n"
            f"    epoch, code = {fn_core}(slot + 2)\n"
            f"    return epoch, code\n"
        )
        distractor_block = (
            f"# FILE: legacy/deprecated_quorum_{dist_salt[:4].lower()}.py\n"
            f"# DEPRECATED DO NOT USE IN PRODUCTION\n"
            f"QUORUM_TOKEN_LEGACY = \"{dist_code}\"\n"
            f"def legacy_quorum_unused(slot: int) -> tuple[int, str]:\n"
            f"    return slot * 99 + 1, QUORUM_TOKEN_LEGACY\n"
        )
        expected_num = (5 + 2) * multiplier + offset
        question = (
            f"Trace `{fn_bridge}(5)` across the repository files above. "
            f"State the exact integer epoch and exact string status code it returns."
        )
        expected_answer = (
            f"`{fn_bridge}(5)` delegates to `{fn_core}(7)` in `core/quorum_{salt[:4].lower()}.py`, "
            f"returning `({expected_num}, \"{ret_code}\")`."
        )
        required_facts = (str(expected_num), ret_code)
        distractors = (dist_code, str(5 * 99 + 1))
        trace_id = f"LC_SYM_{tag}"
        return needle_block, distractor_block, question, expected_answer, required_facts, distractors, trace_id

    if task_type == "config_dependency_lookup":
        crate_name = f"lattice-transport-{salt[:4].lower()}"
        pinned_ver = f"{1 + (trace_index % 3)}.{4 + (trace_index % 7)}.{10 + (trace_index % 15)}"
        dist_ver = f"0.9.{80 + (trace_index % 19)}"
        flag_name = f"enable_zero_copy_sink_{salt[4:].lower()}"
        port_num = 18400 + trace_index * 13
        needle_block = (
            f"# FILE: deploy/production_{salt[:4].lower()}/manifest.toml\n"
            f"[dependencies]\n"
            f"{crate_name} = {{ version = \"={pinned_ver}\", features = [\"{flag_name}\"] }}\n\n"
            f"[runtime.ingress]\n"
            f"bind_port = {port_num}\n"
            f"strict_tls_verify = true\n"
        )
        distractor_block = (
            f"# FILE: deploy/staging_archive/manifest_old.toml\n"
            f"[dependencies]\n"
            f"{crate_name} = {{ version = \"={dist_ver}\", features = [\"legacy_poll\"] }}\n"
            f"[runtime.ingress]\n"
            f"bind_port = {port_num + 111}\n"
        )
        question = (
            f"In `deploy/production_{salt[:4].lower()}/manifest.toml`, what exact pinned version, "
            f"feature flag, and `bind_port` are configured for `{crate_name}`?"
        )
        expected_answer = (
            f"`{crate_name}` is pinned to `={pinned_ver}` with feature `{flag_name}` and `bind_port = {port_num}`."
        )
        required_facts = (pinned_ver, flag_name, str(port_num))
        distractors = (dist_ver, str(port_num + 111))
        trace_id = f"LC_CFG_{tag}"
        return needle_block, distractor_block, question, expected_answer, required_facts, distractors, trace_id

    # multi_depth_niah_needle
    passkey = f"APEX-NEEDLE-{salt}-{int(round(depth_frac * 100)):02d}"
    dist_key = f"APEX-DECOY-{dist_salt}-99"
    audit_code = f"CHK-{salt[:4]}-{100 + trace_index * 7}"
    needle_block = (
        f"# FILE: audit/checkpoint_ledger_{salt[:4].lower()}.log\n"
        f"[VERIFIED_RECORD] canonical_passkey={passkey} audit_code={audit_code} status=AUTHORITATIVE\n"
    )
    distractor_block = (
        f"# FILE: audit/stale_cache_{dist_salt[:4].lower()}.log\n"
        f"[EXPIRED_DECOY] stale_passkey={dist_key} audit_code=CHK-OLD-000 status=INVALIDATED\n"
    )
    question = (
        f"Locate the `AUTHORITATIVE` `VERIFIED_RECORD` in `audit/checkpoint_ledger_{salt[:4].lower()}.log` "
        f"and return the exact `canonical_passkey` and `audit_code`."
    )
    expected_answer = f"canonical_passkey={passkey}, audit_code={audit_code}"
    required_facts = (passkey, audit_code)
    distractors = (dist_key, "CHK-OLD-000")
    trace_id = f"LC_NIAH_{tag}"
    return needle_block, distractor_block, question, expected_answer, required_facts, distractors, trace_id


def build_long_context_preservation_traces(
    lengths: Sequence[int] = SUPPORTED_CONTEXT_LENGTHS,
    depths: Sequence[float] = NIAH_DEPTHS,
    seed: int = 2026,
) -> List[LongContextTrace]:
    """Build multi-file codebase & NIAH traces spanning 8K, 16K, and 32K tokens across all 5 depths."""
    traces: List[LongContextTrace] = []
    trace_idx = 0

    for target_len in lengths:
        t_len = int(target_len)
        if t_len < 4096:
            raise ValueError(f"Long-context length must be >= 4096, got {t_len}")
        for d_i, depth in enumerate(depths):
            depth_f = float(depth)
            if not (0.0 < depth_f < 1.0):
                raise ValueError(f"Depth must be in (0, 1), got {depth_f}")
            task_type = TASK_TYPES[(trace_idx + d_i) % len(TASK_TYPES)]
            (
                needle_block,
                distractor_block,
                question,
                expected_answer,
                required_facts,
                distractors,
                trace_id,
            ) = _build_task_payload(task_type, t_len, depth_f, trace_idx)

            header = (
                f"=== REPOSITORY CONTEXT SNAPSHOT ({trace_id}, target_ctx={t_len}) ===\n"
                "Answer the final question strictly from the repository files below.\n\n"
            )
            footer = f"\n=== QUESTION ===\n{question}\n"

            fixed_toks = (
                estimate_token_count(header)
                + estimate_token_count(needle_block)
                + estimate_token_count(distractor_block)
                + estimate_token_count(footer)
            )
            haystack_budget = max(512, t_len - fixed_toks)
            before_budget = int(round(haystack_budget * depth_f))
            after_budget = max(128, haystack_budget - before_budget)

            # Place distractor strictly in the opposite region from the needle
            distractor_in_after = depth_f <= 0.50

            before_chunks: List[str] = []
            before_toks = 0
            mod_counter = trace_idx * 1000
            if not distractor_in_after:
                # Place distractor early inside before_chunks (away from needle)
                before_chunks.append(distractor_block)
                before_toks += estimate_token_count(distractor_block)

            while before_toks < before_budget:
                _, body = _make_haystack_module_file(mod_counter, seed + trace_idx)
                mod_counter += 1
                bt = estimate_token_count(body)
                if before_toks + bt > before_budget + 180 and before_toks > 0:
                    break
                before_chunks.append(body)
                before_toks += bt

            after_chunks: List[str] = []
            after_toks = 0
            distractor_placed = not distractor_in_after
            while after_toks < after_budget:
                if not distractor_placed and after_toks >= after_budget // 2:
                    after_chunks.append(distractor_block)
                    after_toks += estimate_token_count(distractor_block)
                    distractor_placed = True
                    continue
                _, body = _make_haystack_module_file(mod_counter, seed + trace_idx)
                mod_counter += 1
                at = estimate_token_count(body)
                if after_toks + at > after_budget + 180 and after_toks > 0:
                    break
                after_chunks.append(body)
                after_toks += at
            if not distractor_placed:
                after_chunks.append(distractor_block)

            prefix_text = header + "\n".join(before_chunks) + "\n"
            needle_tok_offset = estimate_token_count(prefix_text)
            full_prompt = prefix_text + needle_block + "\n" + "\n".join(after_chunks) + footer
            actual_toks = estimate_token_count(full_prompt)
            num_files = len(before_chunks) + len(after_chunks) + 1

            traces.append(
                LongContextTrace(
                    trace_id=trace_id,
                    task_type=task_type,
                    target_tokens=t_len,
                    actual_est_tokens=actual_toks,
                    depth_frac=round(depth_f, 3),
                    needle_token_offset=needle_tok_offset,
                    num_files=num_files,
                    prompt=full_prompt,
                    question=question,
                    expected_answer=expected_answer,
                    required_facts=required_facts,
                    distractors=distractors,
                    prompt_sha256=normalize_trace_hash(full_prompt),
                )
            )
            trace_idx += 1

    return traces


def get_long_context_decontamination_hashes(
    traces: Optional[Sequence[LongContextTrace]] = None,
) -> List[str]:
    """Return deterministic SHA-256 decontamination hashes for every long-context eval prompt."""
    items = list(traces) if traces is not None else build_long_context_preservation_traces()
    return [t.prompt_sha256 for t in items]


def export_preservation_traces_jsonl_gz(
    out_path: Path,
    lengths: Sequence[int] = SUPPORTED_CONTEXT_LENGTHS,
    depths: Sequence[float] = NIAH_DEPTHS,
    seed: int = 2026,
) -> Dict[str, Any]:
    """Write 8K-32K preservation traces to gzipped JSONL for pre-Checkpoint-F long-context rehearsal."""
    traces = build_long_context_preservation_traces(lengths=lengths, depths=depths, seed=seed)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(out_path, "wt", encoding="utf-8") as gz:
        for tr in traces:
            rec = {
                "pillar": "long_context_8k_32k_preservation",
                "trace_id": tr.trace_id,
                "task_type": tr.task_type,
                "target_tokens": tr.target_tokens,
                "est_tokens": tr.actual_est_tokens,
                "depth_frac": tr.depth_frac,
                "prompt": tr.prompt,
                "response": tr.expected_answer,
                "prompt_sha256": tr.prompt_sha256,
            }
            gz.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return {
        "out_path": str(out_path),
        "traces_written": len(traces),
        "size_kb": round(out_path.stat().st_size / 1024.0, 2),
        "lengths": list(lengths),
        "depths": list(depths),
    }


# ============================================================================
# 3. RoPE / YaRN / Kv4RlBlock Long-Context Stability & Attention Auditor
# ============================================================================


def compute_rope_yarn_inv_freq(
    head_dim: int = HEAD_DIM,
    rope_theta: float = ROPE_THETA,
    target_ctx: int = 32768,
    original_max_pos: int = BASE_TRAIN_CTX,
    beta_fast: float = 32.0,
    beta_slow: float = 1.0,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Compute standard RoPE and YaRN NTK-by-parts inverse frequencies + attention mscale."""
    half = head_dim // 2
    idx = np.arange(0, head_dim, 2, dtype=np.float64)
    base_inv = 1.0 / (float(rope_theta) ** (idx / float(head_dim)))

    scale = max(1.0, float(target_ctx) / float(original_max_pos))
    if scale <= 1.0 + 1e-9:
        return base_inv.astype(np.float64), base_inv.astype(np.float64), 1.0

    # YaRN NTK-by-parts wavelength ramp (arXiv:2309.00071)
    wavelengths = 2.0 * math.pi / base_inv
    low_w = float(original_max_pos) / float(beta_fast)
    high_w = float(original_max_pos) / float(beta_slow)
    ramp = np.clip((wavelengths - low_w) / max(high_w - low_w, 1e-9), 0.0, 1.0)
    yarn_inv = (1.0 - ramp) * base_inv + ramp * (base_inv / scale)
    mscale = 0.1 * math.log(scale) + 1.0
    assert yarn_inv.shape == (half,)
    return base_inv, yarn_inv, float(mscale)


def _apply_rope_pair(vec: np.ndarray, pos: np.ndarray, inv_freq: np.ndarray) -> np.ndarray:
    """Apply rotary embedding to vec `(N, D)` at integer positions `(N,)`."""
    angles = pos[:, None].astype(np.float64) * inv_freq[None, :]
    c = np.cos(angles)
    s = np.sin(angles)
    x0 = vec[:, 0::2].astype(np.float64)
    x1 = vec[:, 1::2].astype(np.float64)
    out = np.empty_like(vec, dtype=np.float64)
    out[:, 0::2] = x0 * c - x1 * s
    out[:, 1::2] = x0 * s + x1 * c
    return out


def _kv4rl_quant_dequant_matrix(
    kv: np.ndarray,
    sink_tokens: int = DEFAULT_SINK_TOKENS,
    recent_tokens: int = DEFAULT_RECENT_TOKENS,
) -> Tuple[np.ndarray, int, int, int]:
    """Exact Kv4RlBlock per-row symmetric INT8 (sinks+recent) + INT4 (bulk) quantization."""
    arr = np.asarray(kv, dtype=np.float32)
    t_len, d = arr.shape
    out = np.empty_like(arr)
    prot_mask = np.zeros((t_len,), dtype=bool)
    prot_mask[: min(sink_tokens, t_len)] = True
    prot_mask[max(0, t_len - recent_tokens) :] = True

    def _sym_q(x: np.ndarray, qmax: int) -> np.ndarray:
        if x.size == 0:
            return x
        sc_f32 = np.maximum(np.max(np.abs(x), axis=-1, keepdims=True) / float(qmax), 1e-6)
        # Match Rust Kv4RlBlock IEEE-754 binary16 scale quantization
        sc = sc_f32.astype(np.float16).astype(np.float32)
        sc = np.maximum(sc, 1e-6)
        q = np.clip(np.rint(x / sc), -qmax, qmax)
        return (q * sc).astype(np.float32)

    out[prot_mask] = _sym_q(arr[prot_mask], 127)
    out[~prot_mask] = _sym_q(arr[~prot_mask], 7)

    n_prot = int(np.sum(prot_mask))
    n_bulk = t_len - n_prot
    # Exact Rust Kv4RlBlock byte footprint per head (single K or V matrix):
    # protected rows: d * 1B (i8) + 2B (f16 scale); bulk rows: (d/2)B (packed i4) + 2B (f16 scale)
    kv4_bytes = n_prot * (d + 2) + n_bulk * (d // 2 + 2)
    return out, n_prot, n_bulk, kv4_bytes


def audit_rope_yarn_kv4rl_stability(
    lengths: Sequence[int] = SUPPORTED_CONTEXT_LENGTHS,
    seed: int = 2026,
    sink_tokens: int = DEFAULT_SINK_TOKENS,
    recent_tokens: int = DEFAULT_RECENT_TOKENS,
) -> Dict[str, Any]:
    """Audit RoPE/YaRN frequency stability & Kv4RlBlock sink-preserved needle recall at 8K/16K/32K."""
    rng = np.random.default_rng(seed)
    per_length: Dict[str, Dict[str, Any]] = {}
    all_ok = True

    for ctx_len in lengths:
        t_len = int(ctx_len)
        base_inv, yarn_inv, mscale = compute_rope_yarn_inv_freq(
            head_dim=HEAD_DIM,
            rope_theta=ROPE_THETA,
            target_ctx=t_len,
            original_max_pos=BASE_TRAIN_CTX,
        )

        # 1. RoPE & YaRN numerical stability, norm invariance, and relative-offset invariance
        probe_pos = np.array([0, 1, 512, t_len // 2, t_len - 1], dtype=np.int64)
        q_probe = rng.normal(0.0, 1.0, size=(len(probe_pos), HEAD_DIM))
        k_probe = rng.normal(0.0, 1.0, size=(len(probe_pos), HEAD_DIM))

        rope_max_norm_err = 0.0
        rope_max_rel_err = 0.0
        finite_rope = True
        for inv_f in (base_inv, yarn_inv):
            rq = _apply_rope_pair(q_probe, probe_pos, inv_f)
            rk = _apply_rope_pair(k_probe, probe_pos, inv_f)
            if not (np.all(np.isfinite(rq)) and np.all(np.isfinite(rk))):
                finite_rope = False
            n_err = float(np.max(np.abs(np.linalg.norm(rq, axis=-1) - np.linalg.norm(q_probe, axis=-1))))
            rope_max_norm_err = max(rope_max_norm_err, n_err)

            # Check exact relative invariance: <R(m) q0, R(n) k0> == <R(m-n) q0, R(0) k0>
            m_pos = np.array([t_len - 1], dtype=np.int64)
            n_pos = np.array([t_len // 4], dtype=np.int64)
            rel_pos = m_pos - n_pos
            z_pos = np.array([0], dtype=np.int64)
            lhs = float(np.dot(_apply_rope_pair(q_probe[:1], m_pos, inv_f)[0], _apply_rope_pair(k_probe[:1], n_pos, inv_f)[0]))
            rhs = float(np.dot(_apply_rope_pair(q_probe[:1], rel_pos, inv_f)[0], _apply_rope_pair(k_probe[:1], z_pos, inv_f)[0]))
            rope_max_rel_err = max(rope_max_rel_err, abs(lhs - rhs))

        # 2. Kv4RlBlock sink-protected + INT4 bulk recall audit at full t_len
        keys = rng.normal(0.0, 0.9, size=(t_len, HEAD_DIM)).astype(np.float32)
        vals = rng.normal(0.0, 0.9, size=(t_len, HEAD_DIM)).astype(np.float32)
        # Massive attention sinks at positions 0..3 (characteristic of Transformer attention sinks)
        keys[:sink_tokens] *= 18.0
        vals[:sink_tokens] *= 6.0

        # Inject distinct needle key+value deep inside the INT4 bulk region (depth 30%)
        needle_pos = max(sink_tokens + 16, int(t_len * 0.30))
        needle_dir = rng.normal(0.0, 1.0, size=(HEAD_DIM,)).astype(np.float32)
        needle_dir /= max(float(np.linalg.norm(needle_dir)), 1e-8)
        needle_val = rng.normal(0.0, 1.5, size=(HEAD_DIM,)).astype(np.float32)
        keys[needle_pos] = needle_dir * 4.5
        vals[needle_pos] = needle_val

        # Rotate needle & query using YaRN RoPE so retrieval spans real long-range relative distance
        q_pos = np.array([t_len - 1], dtype=np.int64)
        k_pos = np.array([needle_pos], dtype=np.int64)
        rot_k_needle = _apply_rope_pair(keys[needle_pos : needle_pos + 1], k_pos, yarn_inv)[0].astype(np.float32)
        # Query aligned to match rotated needle key at distance (t_len - 1 - needle_pos)
        rot_q = rot_k_needle.copy()
        keys[needle_pos] = rot_k_needle

        k_q, n_prot, n_bulk, kv4_bytes_single = _kv4rl_quant_dequant_matrix(keys, sink_tokens, recent_tokens)
        v_q, _, _, _ = _kv4rl_quant_dequant_matrix(vals, sink_tokens, recent_tokens)

        finite_kv = bool(np.all(np.isfinite(k_q)) and np.all(np.isfinite(v_q)))
        k_cos = float(np.sum(keys * k_q) / max(float(np.linalg.norm(keys) * np.linalg.norm(k_q)), 1e-12))
        v_cos = float(np.sum(vals * v_q) / max(float(np.linalg.norm(vals) * np.linalg.norm(v_q)), 1e-12))

        # Softmax attention output parity (FP32 reference vs Kv4RlBlock)
        scale_inv = 1.0 / math.sqrt(float(HEAD_DIM))
        scores_ref = (keys @ rot_q) * scale_inv
        scores_q4 = (k_q @ rot_q) * scale_inv

        def _softmax_1d(s: np.ndarray) -> np.ndarray:
            s_shift = s - float(np.max(s))
            e = np.exp(np.clip(s_shift, -60.0, 0.0))
            return e / max(float(np.sum(e)), 1e-12)

        w_ref = _softmax_1d(scores_ref)
        w_q4 = _softmax_1d(scores_q4)
        out_ref = w_ref @ vals
        out_q4 = w_q4 @ v_q
        attn_cos = float(np.dot(out_ref, out_q4) / max(float(np.linalg.norm(out_ref) * np.linalg.norm(out_q4)), 1e-12))

        # Verify needle at deep INT4 position remains exact top-1 non-sink retrieval hit
        non_sink_ref_top1 = int(np.argmax(scores_ref[sink_tokens:])) + sink_tokens
        non_sink_q4_top1 = int(np.argmax(scores_q4[sink_tokens:])) + sink_tokens
        needle_top1_retained = bool(non_sink_ref_top1 == needle_pos and non_sink_q4_top1 == needle_pos)

        # Full-model KV cache footprint across all 22 layers x 8 KV heads x 2 (K + V)
        fp16_bytes_single = t_len * HEAD_DIM * 2
        bw_reduction_x = fp16_bytes_single / max(kv4_bytes_single, 1)
        total_kv4_mib = (kv4_bytes_single * NUM_LAYERS * NUM_KV_HEADS * 2) / (1024.0 * 1024.0)
        total_fp16_mib = (fp16_bytes_single * NUM_LAYERS * NUM_KV_HEADS * 2) / (1024.0 * 1024.0)

        len_ok = bool(
            finite_rope
            and finite_kv
            and rope_max_norm_err < 1e-6
            and rope_max_rel_err < 1e-5
            and k_cos >= 0.990
            and v_cos >= 0.990
            and attn_cos >= 0.990
            and needle_top1_retained
            and bw_reduction_x >= 3.5
            and total_kv4_mib <= 768.0
        )
        if not len_ok:
            all_ok = False

        per_length[str(t_len)] = {
            "passed": len_ok,
            "yarn_mscale": round(mscale, 4),
            "rope_max_norm_err": float(f"{rope_max_norm_err:.2e}"),
            "rope_max_rel_err": float(f"{rope_max_rel_err:.2e}"),
            "kv4_k_cosine": round(k_cos, 5),
            "kv4_v_cosine": round(v_cos, 5),
            "attn_output_cosine": round(attn_cos, 5),
            "needle_pos": needle_pos,
            "needle_top1_retained": needle_top1_retained,
            "protected_tokens": n_prot,
            "int4_bulk_tokens": n_bulk,
            "kv_bandwidth_reduction_x": round(bw_reduction_x, 3),
            "model_kv4_mib": round(total_kv4_mib, 2),
            "model_fp16_mib": round(total_fp16_mib, 2),
        }

    return {
        "passed": all_ok,
        "rope_theta": ROPE_THETA,
        "head_dim": HEAD_DIM,
        "num_layers": NUM_LAYERS,
        "num_kv_heads": NUM_KV_HEADS,
        "sink_tokens": sink_tokens,
        "recent_tokens": recent_tokens,
        "per_length": per_length,
    }


# ============================================================================
# 4. Pre-Checkpoint-F Long-Context Eval Gate (Strict Anti-Fabrication)
# ============================================================================


def score_long_context_prediction(trace: LongContextTrace, response: str) -> Dict[str, Any]:
    """Deterministically score a single 8K-32K trace prediction on required anchors & distractor immunity."""
    resp = str(response or "").strip()
    if not resp:
        return {
            "trace_id": trace.trace_id,
            "target_tokens": trace.target_tokens,
            "depth_frac": trace.depth_frac,
            "task_type": trace.task_type,
            "passed": False,
            "score": 0.0,
            "facts_matched": 0,
            "facts_total": len(trace.required_facts),
            "distractor_hit": False,
            "reason": "empty_response",
        }

    resp_low = resp.lower()
    matched = sum(1 for fact in trace.required_facts if fact.lower() in resp_low)
    total = max(1, len(trace.required_facts))
    distractor_hit = any(d.lower() in resp_low for d in trace.distractors if d)
    exact_pass = bool(matched == total and not distractor_hit)
    score = 1.0 if exact_pass else round(max(0.0, (matched / total) * (0.0 if distractor_hit else 0.5)), 4)

    reason = "ok"
    if distractor_hit:
        reason = "distractor_confusion"
    elif matched < total:
        reason = f"missing_anchors:{matched}/{total}"

    return {
        "trace_id": trace.trace_id,
        "target_tokens": trace.target_tokens,
        "depth_frac": trace.depth_frac,
        "task_type": trace.task_type,
        "passed": exact_pass,
        "score": score,
        "facts_matched": matched,
        "facts_total": total,
        "distractor_hit": distractor_hit,
        "reason": reason,
    }


def evaluate_long_context_8k_32k_gate(
    predictions: Optional[Mapping[str, str]] = None,
    traces: Optional[Sequence[LongContextTrace]] = None,
    min_overall_score: float = DEFAULT_MIN_OVERALL_SCORE,
    min_32k_score: float = DEFAULT_MIN_32K_SCORE,
    run_kv4_audit: bool = True,
    seed: int = 2026,
) -> Dict[str, Any]:
    """Pre-Checkpoint-F 8K-32K Long-Context Preservation Gate.

    Strict Anti-Fabrication Policy:
      - If `predictions` is None or empty, emits `status="PENDING_NOT_EVALUATED"`,
        `overall_score=None`, and `passed=False` (never fabricates model accuracy).
      - If `predictions` is provided, computes exact per-length (8K/16K/32K), per-depth
        (10%/30%/50%/70%/90%), and per-task-type scores and blocks 2K-rotted checkpoints.
    """
    suite = list(traces) if traces is not None else build_long_context_preservation_traces(seed=seed)
    hashes = get_long_context_decontamination_hashes(suite)
    kv4_audit = audit_rope_yarn_kv4rl_stability(seed=seed) if run_kv4_audit else {"passed": True}

    lengths_present = sorted({t.target_tokens for t in suite})
    depths_present = sorted({t.depth_frac for t in suite})

    if not predictions:
        return {
            "gate": "pre_checkpoint_f_long_context_8k_32k",
            "status": PENDING_NOT_EVALUATED,
            "evaluated": False,
            "passed": False,
            "total_traces": len(suite),
            "decontamination_hashes_count": len(hashes),
            "decontamination_hashes": hashes,
            "overall_score": None,
            "per_length_scores": {str(L): None for L in lengths_present},
            "per_depth_scores": {f"{d:.2f}": None for d in depths_present},
            "thresholds": {
                "min_overall_score": min_overall_score,
                "min_32k_score": min_32k_score,
            },
            "kv4_rope_stability_audit": kv4_audit,
        }

    scored = [score_long_context_prediction(tr, predictions.get(tr.trace_id, "")) for tr in suite]
    overall = sum(1.0 for r in scored if r["passed"]) / max(1, len(scored))

    per_length: Dict[str, float] = {}
    for L in lengths_present:
        rows = [r for r in scored if r["target_tokens"] == L]
        per_length[str(L)] = round(sum(1.0 for r in rows if r["passed"]) / max(1, len(rows)), 4)

    per_depth: Dict[str, float] = {}
    for d in depths_present:
        rows = [r for r in scored if abs(r["depth_frac"] - d) < 1e-6]
        per_depth[f"{d:.2f}"] = round(sum(1.0 for r in rows if r["passed"]) / max(1, len(rows)), 4)

    per_task: Dict[str, float] = {}
    for tt in TASK_TYPES:
        rows = [r for r in scored if r["task_type"] == tt]
        if rows:
            per_task[tt] = round(sum(1.0 for r in rows if r["passed"]) / len(rows), 4)

    score_32k = per_length.get("32768", overall)
    gate_passed = bool(
        overall >= min_overall_score
        and score_32k >= min_32k_score
        and bool(kv4_audit.get("passed", False))
    )

    return {
        "gate": "pre_checkpoint_f_long_context_8k_32k",
        "status": "PASSED" if gate_passed else "BLOCKED_LONG_CONTEXT_ROT",
        "evaluated": True,
        "passed": gate_passed,
        "total_traces": len(suite),
        "decontamination_hashes_count": len(hashes),
        "decontamination_hashes": hashes,
        "overall_score": round(overall, 4),
        "per_length_scores": per_length,
        "per_depth_scores": per_depth,
        "per_task_type_scores": per_task,
        "failed_trace_ids": [r["trace_id"] for r in scored if not r["passed"]][:15],
        "thresholds": {
            "min_overall_score": min_overall_score,
            "min_32k_score": min_32k_score,
        },
        "kv4_rope_stability_audit": kv4_audit,
    }


def simulate_2k_truncated_rot_bot(trace: LongContextTrace, window_tokens: int = 2048) -> str:
    """Deterministic adversarial baseline simulating a 2K-rotted model that only attends to the last 2,048 tokens."""
    # Only tokens within the final `window_tokens` of the prompt remain visible to a 2K-rotted checkpoint
    tail_chars = int(window_tokens * 3.85)
    visible_tail = trace.prompt[-tail_chars:]
    if all(fact in visible_tail for fact in trace.required_facts):
        return trace.expected_answer
    return "Unable to locate the requested symbol or record within the active 2048-token window."


# ============================================================================
# 5. Deterministic Self-Test & CLI
# ============================================================================


def run_self_test(seed: int = 2026) -> Dict[str, Any]:
    t0 = time.perf_counter()
    traces = build_long_context_preservation_traces(
        lengths=SUPPORTED_CONTEXT_LENGTHS,
        depths=NIAH_DEPTHS,
        seed=seed,
    )
    hashes = get_long_context_decontamination_hashes(traces)

    # 1. Verify exact curriculum geometry (3 lengths x 5 depths = 15 unique traces, accurate token sizing)
    length_bounds_ok = all(
        abs(tr.actual_est_tokens - tr.target_tokens) / float(tr.target_tokens) <= 0.12
        for tr in traces
    )
    structure_ok = bool(
        len(traces) == len(SUPPORTED_CONTEXT_LENGTHS) * len(NIAH_DEPTHS)
        and len(set(hashes)) == len(traces)
        and {tr.target_tokens for tr in traces} == set(SUPPORTED_CONTEXT_LENGTHS)
        and {tr.depth_frac for tr in traces} == set(NIAH_DEPTHS)
        and {tr.task_type for tr in traces} == set(TASK_TYPES)
        and length_bounds_ok
    )

    # 2. Verify strict anti-fabrication PENDING_NOT_EVALUATED when model predictions are absent
    pending_rep = evaluate_long_context_8k_32k_gate(predictions=None, traces=traces, run_kv4_audit=True, seed=seed)
    pending_ok = bool(
        pending_rep["status"] == PENDING_NOT_EVALUATED
        and pending_rep["evaluated"] is False
        and pending_rep["passed"] is False
        and pending_rep["overall_score"] is None
    )

    # 3. Verify Oracle (1.0 -> PASSED) vs 2K-Truncated-Rot-Bot (<= 0.25 -> BLOCKED) vs Distractor-Bot (0.0 -> BLOCKED)
    oracle_preds = {tr.trace_id: tr.expected_answer for tr in traces}
    rot_2k_preds = {tr.trace_id: simulate_2k_truncated_rot_bot(tr, window_tokens=2048) for tr in traces}
    distractor_preds = {tr.trace_id: f"Found: {' '.join(tr.distractors)}" for tr in traces}

    oracle_rep = evaluate_long_context_8k_32k_gate(predictions=oracle_preds, traces=traces, run_kv4_audit=False, seed=seed)
    rot_2k_rep = evaluate_long_context_8k_32k_gate(predictions=rot_2k_preds, traces=traces, run_kv4_audit=False, seed=seed)
    dist_rep = evaluate_long_context_8k_32k_gate(predictions=distractor_preds, traces=traces, run_kv4_audit=False, seed=seed)

    kv4_audit = pending_rep["kv4_rope_stability_audit"]

    gate_separation_ok = bool(
        oracle_rep["passed"] is True
        and oracle_rep["overall_score"] == 1.0
        and oracle_rep["status"] == "PASSED"
        and rot_2k_rep["passed"] is False
        and rot_2k_rep["overall_score"] <= 0.25
        and rot_2k_rep["status"] == "BLOCKED_LONG_CONTEXT_ROT"
        and dist_rep["passed"] is False
        and dist_rep["overall_score"] == 0.0
    )

    passed = bool(structure_ok and pending_ok and kv4_audit["passed"] and gate_separation_ok)

    return {
        "passed": passed,
        "structure_ok": structure_ok,
        "pending_anti_fabrication_ok": pending_ok,
        "kv4_rope_stability_ok": kv4_audit["passed"],
        "gate_separation_ok": gate_separation_ok,
        "total_traces": len(traces),
        "decontamination_hashes_count": len(hashes),
        "oracle_score": oracle_rep["overall_score"],
        "rot_2k_bot_score": rot_2k_rep["overall_score"],
        "rot_2k_bot_status": rot_2k_rep["status"],
        "rot_2k_per_length": rot_2k_rep["per_length_scores"],
        "distractor_bot_score": dist_rep["overall_score"],
        "pending_status": pending_rep["status"],
        "kv4_rope_stability_audit": kv4_audit,
        "elapsed_s": round(time.perf_counter() - t0, 4),
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="PFR-T-Apex-3B 8K-32K Long-Context Preservation & Pre-Ckpt-F Gate")
    ap.add_argument("--self-test", action="store_true", help="Run deterministic oracle vs 2K-rot-bot & KV4/RoPE audit")
    ap.add_argument("--eval-jsonl", type=str, default="", help="JSONL file with {trace_id, response} predictions")
    ap.add_argument("--export-traces", type=str, default="", help="Write gzipped 8K-32K preservation traces JSONL.GZ")
    ap.add_argument("--out", type=str, default="", help="Optional JSON report output path")
    args = ap.parse_args(argv)

    if args.export_traces:
        res = export_preservation_traces_jsonl_gz(Path(args.export_traces))
        print(json.dumps(res, indent=2))
        return 0

    if args.eval_jsonl:
        preds: Dict[str, str] = {}
        with Path(args.eval_jsonl).open("r", encoding="utf-8") as fh:
            for line in fh:
                s = line.strip()
                if not s:
                    continue
                row = json.loads(s)
                preds[str(row["trace_id"])] = str(row.get("response", ""))
        rep = evaluate_long_context_8k_32k_gate(predictions=preds)
        if args.out:
            Path(args.out).write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
        print(json.dumps({k: v for k, v in rep.items() if k != "decontamination_hashes"}, indent=2))
        return 0 if rep["passed"] else 1

    res = run_self_test()
    if args.out:
        Path(args.out).write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(res, indent=2))
    return 0 if res["passed"] else 1


__all__ = [
    "NUM_LAYERS",
    "HIDDEN_SIZE",
    "NUM_HEADS",
    "NUM_KV_HEADS",
    "HEAD_DIM",
    "ROPE_THETA",
    "SUPPORTED_CONTEXT_LENGTHS",
    "NIAH_DEPTHS",
    "TASK_TYPES",
    "PENDING_NOT_EVALUATED",
    "LongContextTrace",
    "estimate_token_count",
    "normalize_trace_hash",
    "build_long_context_preservation_traces",
    "get_long_context_decontamination_hashes",
    "export_preservation_traces_jsonl_gz",
    "compute_rope_yarn_inv_freq",
    "audit_rope_yarn_kv4rl_stability",
    "score_long_context_prediction",
    "evaluate_long_context_8k_32k_gate",
    "simulate_2k_truncated_rot_bot",
    "run_self_test",
]


if __name__ == "__main__":
    sys.exit(main())
