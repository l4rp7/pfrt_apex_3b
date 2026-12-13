#!/usr/bin/env python3
"""Streaming Multi-Million Real-Fact `.tfat-v2` Bulk Atlas Compiler & Hybrid v2.6 Querier (VM CPU).

Maintainer: l4rp7
License: Apache-2.0

Streams real open-web knowledge corpora (HuggingFace datasets-server Wikipedia,
STEM/math corpora, Python/POSIX/Git/Rust reference facts, Wikidata triples, or local
JSONL shards) into standard multi-shard `.tfat-v2` + `FLX2` directories readable
bit-for-bit by both Python (`fact_atlas_omniscience.py`) and Pure-Rust `pfrt_apex_engine`.

Key engineering properties:
  1. Bounded streaming RAM (`< 250 MB` per shard at `250K` slots/shard + compact `u64`
     open-addressed dedup table `~134 MB` at 10M keys instead of `1.6 GB` Python sets).
  2. Deterministic 256-bit RaBitQ key deduplication, `256` coarse buckets/shard,
     LSB-first 2-bit ternary packing, `scale_bits = 1.0f32` (`0x3F800000`), and
     zero-copy `FLX2` binary lexical sidecars (`facts_lex_XXXX.bin`).
  3. Dual-compatible `manifest.json` (`"format": "tfat-v2"` + `"total_shards"` alongside
     `"schema"` + `"n_shards"`) with both theoretical Binomial and empirical v2.6
     correlated-null `recommended_max_hamming_v26(total_slots)` (`48` @ 5.7M, `47` @ 10M).
  4. Multi-shard memory-mapped querier (`MultiShardFactAtlasQuerier`) with `fact_id`-deduped
     top-16 Stage-1 retrieval + zero-copy `FLX2` Stage-2 verification + Hybrid v2.6 gate.
"""

from __future__ import annotations

import argparse
import array
import dataclasses
import gzip
import hashlib
import json
import math
import re
import struct
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, Iterator, List, Optional, Sequence, Tuple

import numpy as np

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

try:
    from .atlas_v2 import (  # type: ignore
        KEY_BITS,
        KEY_BYTES,
        TFAT_MAGIC,
        VAL_FMT_TERNARY_2B,
        _pack_sign_bits_lsb,
        shard_section_offsets,
    )
    from .fact_atlas_omniscience import (  # type: ignore
        BUCKET_SCALE_ONE_BITS,
        FactRecord,
        HybridDecision,
        HybridGateConfigV26,
        LexRecord,
        MmapLexSidecar,
        NumericStatus,
        OmniscienceDecision,
        OmniscienceGateConfig,
        SemanticFactEncoder,
        Stage2Verification,
        empirical_ood_floor_v26,
        evaluate_omniscience_gate,
        evaluate_omniscience_gate_v26,
        hamming_distances_u8,
        recommended_max_hamming_v26,
        verify_candidate_stage2,
        write_flx2_sidecar,
    )
except Exception:
    from atlas_v2 import (  # type: ignore
        KEY_BITS,
        KEY_BYTES,
        TFAT_MAGIC,
        VAL_FMT_TERNARY_2B,
        _pack_sign_bits_lsb,
        shard_section_offsets,
    )
    from fact_atlas_omniscience import (  # type: ignore
        BUCKET_SCALE_ONE_BITS,
        FactRecord,
        HybridDecision,
        HybridGateConfigV26,
        LexRecord,
        MmapLexSidecar,
        NumericStatus,
        OmniscienceDecision,
        OmniscienceGateConfig,
        SemanticFactEncoder,
        Stage2Verification,
        empirical_ood_floor_v26,
        evaluate_omniscience_gate,
        evaluate_omniscience_gate_v26,
        hamming_distances_u8,
        recommended_max_hamming_v26,
        verify_candidate_stage2,
        write_flx2_sidecar,
    )

USER_AGENT = (
    "Mozilla/5.0 (compatible; Google-Agent; "
    "+https://developers.google.com/crawling/docs/crawlers-fetchers/google-agent)"
)

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
_PAREN_RE = re.compile(r"\([^)]{0,120}\)")
_WS_RE = re.compile(r"\s+")
_YEAR_RE = re.compile(r"\b(1[0-9]{3}|20[0-2][0-9])\b")
_CAPITAL_RE = re.compile(
    r"(?:capital(?:\s+and\s+largest\s+city)?\s+(?:of\s+[^.,;]+\s+)?is\s+)([A-Z][A-Za-z\-\s]{1,36})",
    re.IGNORECASE,
)


# ============================================================================
# 0. Compact Open-Addressed `uint64` Key Deduplicator (~8B/slot, ~134 MB @ 10M)
# ============================================================================


def dedup_key_u64(key_bytes: bytes, relation: str) -> int:
    """Compute a non-zero 64-bit blake2b digest for `(key_bits, relation)` deduplication."""
    digest = hashlib.blake2b(key_bytes + b"|" + relation.encode("utf-8"), digest_size=8).digest()
    val = int.from_bytes(digest, "little", signed=False)
    return val if val != 0 else 1


class CompactU64Dedup:
    """Memory-bounded open-addressed `array('Q')` hash set (~8 bytes/slot, ~134 MB at 10M keys)."""

    def __init__(self, initial_pow2: int = 16, max_load: float = 0.62) -> None:
        pow2 = max(10, int(initial_pow2))
        self._cap = 1 << pow2
        self._mask = self._cap - 1
        self._max_load = float(max_load)
        self._resize_at = int(self._cap * self._max_load)
        self._table = array.array("Q", [0]) * self._cap
        self._size = 0

    def __len__(self) -> int:
        return self._size

    @property
    def capacity(self) -> int:
        return self._cap

    @property
    def ram_bytes(self) -> int:
        return self._cap * 8

    def _grow(self) -> None:
        old = self._table
        new_cap = self._cap << 1
        new_mask = new_cap - 1
        new_tbl = array.array("Q", [0]) * new_cap
        for v in old:
            if v != 0:
                idx = (v ^ (v >> 33)) & new_mask
                while new_tbl[idx] != 0:
                    idx = (idx + 1) & new_mask
                new_tbl[idx] = v
        self._table = new_tbl
        self._cap = new_cap
        self._mask = new_mask
        self._resize_at = int(new_cap * self._max_load)

    def add_if_absent(self, h: int) -> bool:
        """Insert non-zero 64-bit hash `h`. Returns True if newly added, False if already present."""
        v = int(h) & 0xFFFFFFFFFFFFFFFF
        if v == 0:
            v = 1
        if self._size >= self._resize_at:
            self._grow()
        tbl = self._table
        mask = self._mask
        idx = (v ^ (v >> 33)) & mask
        while True:
            cur = tbl[idx]
            if cur == 0:
                tbl[idx] = v
                self._size += 1
                return True
            if cur == v:
                return False
            idx = (idx + 1) & mask

    def contains(self, h: int) -> bool:
        v = int(h) & 0xFFFFFFFFFFFFFFFF
        if v == 0:
            v = 1
        tbl = self._table
        mask = self._mask
        idx = (v ^ (v >> 33)) & mask
        while True:
            cur = tbl[idx]
            if cur == 0:
                return False
            if cur == v:
                return True
            idx = (idx + 1) & mask

    def seed_from_shard(self, tfat_path: Path, lex_path: Optional[Path] = None, payload_path: Optional[Path] = None) -> int:
        """Pre-seed dedup hashes directly from an existing `.tfat-v2` shard + `FLX2` or `.jsonl.gz` sidecar."""
        mm = np.memmap(tfat_path, dtype=np.uint8, mode="r")
        magic, _sid, n_buckets, n_slots, val_dim, val_fmt = struct.unpack_from("<8sIIQII", mm, 0)
        if magic != TFAT_MAGIC:
            raise ValueError(f"Invalid shard magic in {tfat_path}: {magic!r}")
        off = shard_section_offsets(n_buckets, n_slots, val_dim, val_fmt)
        keys = mm[off["keys_off"] : off["keys_off"] + n_slots * KEY_BYTES].reshape(n_slots, KEY_BYTES)

        added = 0
        if lex_path is not None and Path(lex_path).is_file():
            sidecar = MmapLexSidecar(Path(lex_path))
            try:
                for i in range(min(n_slots, sidecar.n_slots)):
                    lr = sidecar.get(i)
                    rel = lr.relation if lr is not None else "definition"
                    if self.add_if_absent(dedup_key_u64(keys[i].tobytes(), rel)):
                        added += 1
            finally:
                sidecar.close()
        elif payload_path is not None and Path(payload_path).is_file():
            opener = gzip.open if str(payload_path).endswith(".gz") else open
            with opener(payload_path, "rt", encoding="utf-8") as f:
                for i, line in enumerate(f):
                    if i >= n_slots:
                        break
                    if not line.strip():
                        continue
                    row = json.loads(line)
                    rel = str(row.get("relation", "definition"))
                    if self.add_if_absent(dedup_key_u64(keys[i].tobytes(), rel)):
                        added += 1
        else:
            for i in range(n_slots):
                if self.add_if_absent(dedup_key_u64(keys[i].tobytes(), "definition")):
                    added += 1
        del mm
        return added


def backfill_flx2_from_payload(payload_path: Path, lex_path: Path, max_answer_bytes: int = 160) -> Tuple[int, int]:
    """Stream an existing `facts_payload_XXXX.jsonl(.gz)` into a zero-copy `FLX2` sidecar without rebuilding `.tfat`."""
    payload_path = Path(payload_path)
    lex_path = Path(lex_path)
    opener = gzip.open if str(payload_path).endswith(".gz") else open
    rows: List[Dict[str, Any]] = []
    with opener(payload_path, "rt", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            rows.append(
                {
                    "fact_id": int(obj.get("fact_id", len(rows))),
                    "entity": str(obj.get("entity", "")),
                    "matched_alias": str(obj.get("matched_alias", obj.get("entity", ""))),
                    "relation": str(obj.get("relation", "definition")),
                    "answer": str(obj.get("answer", "")),
                }
            )
    n_bytes = write_flx2_sidecar(lex_path, rows, max_answer_bytes=max_answer_bytes)
    return len(rows), n_bytes


# ============================================================================
# 1. Scale-Aware Extreme-Value Max-Hamming Calibration (Binomial(256, 0.5))
# ============================================================================


def binomial_upper_tail_p(n: int, k: int) -> float:
    """Exact probability P(Binomial(n, 0.5) <= k) using log-space lgamma."""
    if k < 0:
        return 0.0
    if k >= n:
        return 1.0
    log_half_n = -n * math.log(2.0)
    log_fact_n = math.lgamma(n + 1)
    total = 0.0
    for j in range(0, k + 1):
        log_c = log_fact_n - math.lgamma(j + 1) - math.lgamma(n - j + 1)
        total += math.exp(log_c + log_half_n)
    return min(1.0, max(0.0, total))


def recommended_max_hamming(
    total_slots: int,
    target_ood_fp: float = 1e-4,
    hard_floor: int = 64,
    hard_cap: int = 92,
) -> int:
    """Compute theoretical Binomial(256, 0.5) bound (preserved for backward compatibility).

    For live multi-million semantic corpora with correlated relation/domain backgrounds,
    prefer `recommended_max_hamming_v26(total_slots)` (`48` @ 5.7M, `47` @ 10M).
    """
    m = max(1, int(total_slots))
    per_slot_target = target_ood_fp / float(m)
    best_d = hard_floor
    for d in range(hard_floor, hard_cap + 1):
        p_one = binomial_upper_tail_p(KEY_BITS, d)
        if p_one <= per_slot_target:
            best_d = d
        else:
            break
    return int(best_d)


# ============================================================================
# 2. Deterministic Open-Web Fact Extraction (Wikipedia + STEM + Coding)
# ============================================================================


def _clean_text(s: str) -> str:
    return _WS_RE.sub(" ", s.replace("\n", " ")).strip()


def extract_facts_from_wiki_article(
    title: str,
    text: str,
    next_fact_id: int,
    domain: str = "encyclopedia",
    source: str = "wikimedia/wikipedia",
) -> List[FactRecord]:
    """Deterministically extract crisp, high-precision `(entity, relation, answer)` facts."""
    title_clean = _clean_text(title)
    if not title_clean or len(title_clean) < 2 or len(title_clean) > 96:
        return []
    if title_clean.lower().startswith(("list of ", "category:", "template:", "file:", "wikipedia:")):
        return []

    body = _clean_text(text[:1800])
    if len(body) < 30:
        return []

    sentences = _SENTENCE_SPLIT_RE.split(body)
    lead = sentences[0].strip() if sentences else body[:240]
    lead_no_paren = _clean_text(_PAREN_RE.sub("", lead))
    if len(lead_no_paren) < 20 or len(lead_no_paren) > 260:
        lead_no_paren = lead[:240].strip()

    aliases: List[str] = []
    paren_m = _PAREN_RE.search(title_clean)
    if paren_m:
        base_name = _clean_text(_PAREN_RE.sub("", title_clean))
        if len(base_name) >= 2 and base_name.lower() != title_clean.lower():
            aliases.append(base_name)

    out: List[FactRecord] = []
    fid = int(next_fact_id)

    # 1. Canonical definition / summary fact
    out.append(
        FactRecord(
            fact_id=fid,
            entity=title_clean,
            relation="definition",
            answer=lead_no_paren,
            domain=domain,
            aliases=tuple(aliases),
            source=source,
        )
    )
    fid += 1

    # 2. Optional capital / key-year structured sub-facts when explicitly stated in lead
    cap_m = _CAPITAL_RE.search(body[:600])
    if cap_m:
        cap_ans = _clean_text(cap_m.group(1).rstrip(".,;:")).split(" and ")[0].strip()
        if 2 <= len(cap_ans) <= 40:
            out.append(
                FactRecord(
                    fact_id=fid,
                    entity=title_clean,
                    relation="capital",
                    answer=cap_ans,
                    domain="geography",
                    aliases=tuple(aliases),
                    source=source,
                )
            )
            fid += 1

    # 3. Notable founding/publication/birth year in lead sentence
    year_m = _YEAR_RE.search(lead)
    if year_m and any(k in lead.lower() for k in ("born", "founded", "established", "discovered", "published", "released")):
        out.append(
            FactRecord(
                fact_id=fid,
                entity=title_clean,
                relation="key_year",
                answer=year_m.group(1),
                domain=domain,
                aliases=tuple(aliases),
                source=source,
            )
        )
        fid += 1

    return out


def builtin_stem_code_seed_facts(start_id: int = 1) -> List[FactRecord]:
    """Deterministic zero-network STEM, Python/Linux/Git, and math constant seed facts."""
    raw: List[Tuple[str, str, str, str, Tuple[str, ...]]] = [
        ("speed of light in vacuum", "value", "299,792,458 m/s (exact, c)", "physics", ("speed of light", "c constant")),
        ("Planck constant", "value", "6.62607015e-34 J*s (exact, h)", "physics", ("h constant",)),
        ("Boltzmann constant", "value", "1.380649e-23 J/K (exact, k_B)", "physics", ("k_B",)),
        ("Avogadro constant", "value", "6.02214076e23 mol^-1 (exact, N_A)", "chemistry", ("Avogadro number",)),
        ("elementary charge", "value", "1.602176634e-19 C (exact, e)", "physics", ("electron charge",)),
        ("Euler identity", "formula", "e^(i*pi) + 1 = 0", "mathematics", ("Euler's identity",)),
        ("Riemann zeta at 2", "value", "pi^2 / 6 (Basel problem)", "mathematics", ("Basel problem", "zeta(2)")),
        ("prime number theorem", "asymptotic", "pi(x) ~ x / ln(x)", "mathematics", ("PNT",)),
        ("Shannon entropy", "formula", "H(X) = -sum_i p_i log2(p_i)", "information_theory", ("binary entropy",)),
        ("Python dict ordering", "guarantee", "Insertion-ordered guaranteed by language spec since Python 3.7", "coding", ("python dict order",)),
        ("Python GIL", "definition", "Global Interpreter Lock serializing CPython bytecode execution; optional free-threading PEP 703 in 3.13+", "coding", ("CPython GIL",)),
        ("git rebase vs merge", "difference", "rebase replays commits linearly onto new base rewriting hashes; merge preserves history via merge commit", "coding", ("git rebase",)),
        ("HTTP 429 status code", "meaning", "Too Many Requests (rate limit exceeded)", "systems", ("status 429",)),
        ("HTTP 503 status code", "meaning", "Service Unavailable (temporary overload or maintenance)", "systems", ("status 503",)),
        ("IEEE 754 float16", "layout", "1 sign bit, 5 exponent bits (bias 15), 10 mantissa bits; max finite 65504", "systems", ("fp16 format",)),
        ("IEEE 754 bfloat16", "layout", "1 sign bit, 8 exponent bits (bias 127), 7 mantissa bits; fp32 dynamic range", "systems", ("bf16 format",)),
        ("AVX2 register width", "value", "256 bits (16 x int16, 32 x int8, or 8 x float32 lanes)", "systems", ("ymm register",)),
        ("Linux SIGKILL signal", "number", "Signal 9 (cannot be caught, blocked, or ignored)", "systems", ("kill -9",)),
        ("Linux SIGTERM signal", "number", "Signal 15 (graceful termination request, catchable)", "systems", ("kill -15",)),
        ("PostgreSQL ACID", "isolation", "MVCC snapshot isolation with Read Committed default", "systems", ("Postgres MVCC",)),
        ("RSA security basis", "assumption", "Hardness of integer factorization of large semiprimes", "cryptography", ("RSA assumption",)),
        ("ML-KEM FIPS 203", "basis", "Module Learning With Errors (MLWE) post-quantum key encapsulation mechanism", "cryptography", ("Kyber FIPS 203",)),
        ("ML-DSA FIPS 204", "basis", "Module Lattice-based digital signature algorithm (Dilithium)", "cryptography", ("Dilithium FIPS 204",)),
        ("DNA base pairing", "rule", "Adenine pairs with Thymine (A-T, 2 H-bonds); Cytosine pairs with Guanine (C-G, 3 H-bonds)", "biology", ("Chargaff pairing",)),
    ]
    recs: List[FactRecord] = []
    for idx, (ent, rel, ans, dom, ali) in enumerate(raw, start=start_id):
        recs.append(
            FactRecord(
                fact_id=idx,
                entity=ent,
                relation=rel,
                answer=ans,
                domain=dom,
                aliases=ali,
                source="builtin_verified_stem_code",
            )
        )
    return recs


def stream_hf_wikipedia_facts(
    config: str = "20231101.simple",
    max_articles: int = 200,
    batch_size: int = 100,
    start_offset: int = 0,
    start_fact_id: int = 1,
    timeout_s: float = 12.0,
) -> Iterator[FactRecord]:
    """Stream real Wikipedia articles from HuggingFace datasets-server (no auth required)."""
    fetched = 0
    offset = int(start_offset)
    fid = int(start_fact_id)

    while fetched < max_articles:
        length = min(batch_size, max_articles - fetched, 100)
        url = (
            "https://datasets-server.huggingface.co/rows?"
            + urllib.parse.urlencode(
                {
                    "dataset": "wikimedia/wikipedia",
                    "config": config,
                    "split": "train",
                    "offset": offset,
                    "length": length,
                }
            )
        )
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        try:
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError):
            break

        rows = payload.get("rows", [])
        if not rows:
            break

        for wrapper in rows:
            row = wrapper.get("row", {})
            title = str(row.get("title", ""))
            text = str(row.get("text", ""))
            extracted = extract_facts_from_wiki_article(
                title=title,
                text=text,
                next_fact_id=fid,
                domain="wikipedia",
                source=f"wikimedia/wikipedia:{config}",
            )
            for rec in extracted:
                yield rec
                fid = max(fid, rec.fact_id + 1)

        fetched += len(rows)
        offset += len(rows)
        if len(rows) < length:
            break


def stream_jsonl_facts(jsonl_path: Path, start_fact_id: int = 1) -> Iterator[FactRecord]:
    """Stream FactRecord rows from a local `.jsonl` or `.jsonl.gz` dump."""
    opener = gzip.open if str(jsonl_path).endswith(".gz") else open
    fid = int(start_fact_id)
    with opener(jsonl_path, "rt", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            ent = str(obj.get("entity", "")).strip()
            ans = str(obj.get("answer", "")).strip()
            if not ent or not ans:
                continue
            rel = str(obj.get("relation", "definition")).strip() or "definition"
            dom = str(obj.get("domain", "general")).strip() or "general"
            aliases = tuple(str(a).strip() for a in obj.get("aliases", []) if str(a).strip())
            src = str(obj.get("source", jsonl_path.name))
            yield FactRecord(
                fact_id=int(obj.get("fact_id", fid)),
                entity=ent,
                relation=rel,
                answer=ans,
                domain=dom,
                aliases=aliases,
                source=src,
            )
            fid += 1


# ============================================================================
# 3. Bounded-RAM Multi-Shard Streaming `.tfat-v2` + `FLX2` Bulk Compiler
# ============================================================================


@dataclasses.dataclass
class BulkAtlasBuildStats:
    out_dir: str
    n_shards: int
    unique_facts: int
    total_slots: int
    dedup_skipped: int
    val_dim: int
    recommended_max_hamming: int
    total_bytes: int
    elapsed_s: float
    facts_per_sec: float
    recommended_max_hamming_v26: int = 48
    total_lex_bytes: int = 0


class StreamingBulkFactAtlasCompiler:
    """Compiles 1K to 20M+ real facts into multi-shard `.tfat-v2` + `FLX2` with bounded RAM.

    Each shard flushes once `max_slots_per_shard` is reached (`default=250_000`
    slots, `buckets_per_shard=256` -> `~16 MB` `.tfat-v2` + `~34 MB` `FLX2` +
    `~18 MB` gzipped payload per shard).
    """

    def __init__(
        self,
        out_dir: Path,
        val_dim: int = 128,
        max_slots_per_shard: int = 250_000,
        buckets_per_shard: int = 256,
        seed: int = 2026,
        compress_payloads: bool = True,
        deduplicate_keys: bool = True,
        emit_flx2: bool = True,
        start_shard_id: int = 0,
        compact_dedup: bool = True,
    ) -> None:
        self.out_dir = Path(out_dir)
        self.val_dim = int(val_dim)
        self.max_slots_per_shard = max(16, int(max_slots_per_shard))
        self.buckets_per_shard = max(1, int(buckets_per_shard))
        self.seed = int(seed)
        self.compress_payloads = bool(compress_payloads)
        self.deduplicate_keys = bool(deduplicate_keys)
        self.emit_flx2 = bool(emit_flx2)
        self.start_shard_id = max(0, int(start_shard_id))
        self.compact_dedup = bool(compact_dedup)
        self.encoder = SemanticFactEncoder(seed=self.seed, val_dim=self.val_dim)

    def _flush_shard(
        self,
        shard_id: int,
        keys_list: List[np.ndarray],
        rots_list: List[np.ndarray],
        vals_list: List[np.ndarray],
        payloads_list: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        n_slots = len(keys_list)
        n_buckets = min(self.buckets_per_shard, max(1, n_slots))
        keys_mat = np.stack(keys_list, axis=0).astype(np.uint8)
        rots_mat = np.stack(rots_list, axis=0).astype(np.float32)
        vals_mat = np.stack(vals_list, axis=0).astype(np.uint8)

        # Fast 2-pass spherical k-means bucketing (subsampled centroids for >16K slots)
        rng = np.random.default_rng(self.seed + shard_id * 9973)
        if n_buckets == 1:
            bucket_ids = np.zeros((n_slots,), dtype=np.int32)
            centroids = np.mean(rots_mat, axis=0, keepdims=True)
        else:
            sample_n = min(n_slots, max(n_buckets * 16, 8192))
            sample_idx = rng.choice(n_slots, size=sample_n, replace=False) if sample_n < n_slots else np.arange(n_slots)
            sample_rots = rots_mat[sample_idx]
            init_idx = rng.choice(sample_n, size=n_buckets, replace=False)
            centroids = sample_rots[init_idx].copy()
            for _ in range(3):
                dots = sample_rots @ centroids.T
                s_b = np.argmax(dots, axis=1)
                for b in range(n_buckets):
                    mask = s_b == b
                    if np.any(mask):
                        c = np.mean(sample_rots[mask], axis=0)
                        centroids[b] = c / max(float(np.linalg.norm(c)), 1e-8)
            bucket_ids = np.empty((n_slots,), dtype=np.int32)
            chunk = 16384
            for start in range(0, n_slots, chunk):
                end = min(n_slots, start + chunk)
                bucket_ids[start:end] = np.argmax(rots_mat[start:end] @ centroids.T, axis=1)

        centroid_keys = _pack_sign_bits_lsb(centroids)

        order = np.argsort(bucket_ids, kind="stable")
        keys_sorted = keys_mat[order]
        vals_sorted = vals_mat[order]
        buckets_sorted = bucket_ids[order]
        payloads_ordered = [payloads_list[int(orig_idx)] for orig_idx in order]

        # Bucket directory with canonical scale_bits = 1.0f32 (0x3F800000) for Rust parity
        dir_entries = bytearray()
        cursor = 0
        counts = np.bincount(buckets_sorted, minlength=n_buckets)
        for b in range(n_buckets):
            cnt = int(counts[b])
            dir_entries.extend(struct.pack("<QII", cursor, cnt, BUCKET_SCALE_ONE_BITS))
            cursor += cnt

        off = shard_section_offsets(
            n_buckets=n_buckets,
            n_slots=n_slots,
            val_dim=self.val_dim,
            val_format=VAL_FMT_TERNARY_2B,
        )
        shard_name = f"shard_{shard_id:04d}.tfat"
        shard_path = self.out_dir / shard_name

        # Stream binary sections directly to disk (avoids holding full bytearray in RAM)
        with shard_path.open("wb") as wf:
            hdr = bytearray(64)
            struct.pack_into(
                "<8sIIQII",
                hdr,
                0,
                TFAT_MAGIC,
                shard_id,
                n_buckets,
                n_slots,
                self.val_dim,
                VAL_FMT_TERNARY_2B,
            )
            wf.write(hdr)

            def _pad_to(target_off: int) -> None:
                cur = wf.tell()
                if cur < target_off:
                    wf.write(b"\x00" * (target_off - cur))

            _pad_to(off["dir_off"])
            wf.write(dir_entries)
            _pad_to(off["centroids_off"])
            wf.write(centroid_keys.tobytes())
            _pad_to(off["keys_off"])
            wf.write(keys_sorted.tobytes())
            _pad_to(off["values_off"])
            wf.write(vals_sorted.tobytes())
            _pad_to(off["file_size"])

        payload_name = (
            f"facts_payload_{shard_id:04d}.jsonl.gz"
            if self.compress_payloads
            else f"facts_payload_{shard_id:04d}.jsonl"
        )
        payload_path = self.out_dir / payload_name
        opener = gzip.open if self.compress_payloads else open
        with opener(payload_path, "wt", encoding="utf-8") as pf:
            for slot_idx, item in enumerate(payloads_ordered):
                row = {"slot_idx": slot_idx, **item}
                pf.write(json.dumps(row, ensure_ascii=False) + "\n")

        meta: Dict[str, Any] = {
            "shard_id": shard_id,
            "filename": shard_name,
            "payload_filename": payload_name,
            "n_buckets": n_buckets,
            "n_slots": n_slots,
            "file_size": off["file_size"],
        }
        if self.emit_flx2:
            lex_name = f"facts_lex_{shard_id:04d}.bin"
            lex_bytes = write_flx2_sidecar(self.out_dir / lex_name, payloads_ordered)
            meta["lex_filename"] = lex_name
            meta["lex_bytes"] = lex_bytes

        return meta

    def write_manifest(
        self,
        shards_meta: Sequence[Dict[str, Any]],
        unique_facts: int,
        dedup_skipped: int,
        elapsed_s: float,
        preset: str = "semantic_fact_bulk_streaming",
    ) -> Dict[str, Any]:
        """Write dual-compatible `manifest.json` readable by both Python & Rust `StaticAtlasTier::open_dir`."""
        ordered = sorted(shards_meta, key=lambda s: int(s["shard_id"]))
        total_slots = sum(int(s["n_slots"]) for s in ordered)
        total_buckets = sum(int(s["n_buckets"]) for s in ordered)
        rec_max_hamming = recommended_max_hamming(total_slots)
        rec_max_hamming_v26 = recommended_max_hamming_v26(total_slots, stage2_active=True)
        ood_floor_v26 = round(empirical_ood_floor_v26(total_slots), 3)

        manifest = {
            "format": "tfat-v2",
            "schema": "tfat_v2_semantic_fact_atlas_multishard",
            "version": 2,
            "preset": preset,
            "total_shards": len(ordered),
            "n_shards": len(ordered),
            "total_slots": total_slots,
            "total_buckets": total_buckets,
            "val_dim": self.val_dim,
            "val_format": VAL_FMT_TERNARY_2B,
            "rotation_seed": self.seed,
            "recommended_max_hamming": rec_max_hamming,
            "recommended_max_hamming_v26": rec_max_hamming_v26,
            "empirical_ood_floor_v26": ood_floor_v26,
            "unique_facts": int(unique_facts),
            "dedup_skipped": int(dedup_skipped),
            "shards": list(ordered),
            "compiled_s": round(float(elapsed_s), 3),
        }
        (self.out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        return manifest

    def compile_stream(
        self,
        records: Iterable[FactRecord],
        existing_shards_meta: Optional[Sequence[Dict[str, Any]]] = None,
        existing_unique_facts: int = 0,
        dedup_table: Optional[CompactU64Dedup] = None,
        on_shard_flushed: Optional[Callable[[Dict[str, Any], int, int], None]] = None,
    ) -> Tuple[Dict[str, Any], BulkAtlasBuildStats]:
        t0 = time.perf_counter()
        self.out_dir.mkdir(parents=True, exist_ok=True)

        dedup_u64: Optional[CompactU64Dedup] = None
        seen_hashes: Optional[set[bytes]] = None
        if self.deduplicate_keys:
            if dedup_table is not None:
                dedup_u64 = dedup_table
            elif self.compact_dedup:
                dedup_u64 = CompactU64Dedup(initial_pow2=16)
            else:
                seen_hashes = set()

        buf_keys: List[np.ndarray] = []
        buf_rots: List[np.ndarray] = []
        buf_vals: List[np.ndarray] = []
        buf_payloads: List[Dict[str, Any]] = []
        shards_meta: List[Dict[str, Any]] = list(existing_shards_meta or [])
        next_shard_id = max(
            self.start_shard_id,
            max((int(s["shard_id"]) + 1 for s in shards_meta), default=0),
        )

        unique_facts = int(existing_unique_facts)
        new_slots = 0
        dedup_skipped = 0

        for rec in records:
            unique_facts += 1
            names = (rec.entity,) + tuple(rec.aliases)
            val_packed, _ = self.encoder.encode_answer_ternary_packed(rec.answer)
            for name in names:
                k_u8, rot = self.encoder.encode_key_bits(name, rec.relation, rec.domain)
                if self.deduplicate_keys:
                    if dedup_u64 is not None:
                        if not dedup_u64.add_if_absent(dedup_key_u64(k_u8.tobytes(), rec.relation)):
                            dedup_skipped += 1
                            continue
                    elif seen_hashes is not None:
                        h = hashlib.blake2b(k_u8.tobytes() + rec.relation.encode("utf-8"), digest_size=12).digest()
                        if h in seen_hashes:
                            dedup_skipped += 1
                            continue
                        seen_hashes.add(h)
                buf_keys.append(k_u8)
                buf_rots.append(rot)
                buf_vals.append(val_packed)
                buf_payloads.append(
                    {
                        "fact_id": rec.fact_id,
                        "entity": rec.entity,
                        "matched_alias": name,
                        "relation": rec.relation,
                        "answer": rec.answer,
                        "domain": rec.domain,
                        "source": rec.source,
                    }
                )
                new_slots += 1
                if len(buf_keys) >= self.max_slots_per_shard:
                    meta = self._flush_shard(next_shard_id, buf_keys, buf_rots, buf_vals, buf_payloads)
                    shards_meta.append(meta)
                    next_shard_id += 1
                    buf_keys.clear()
                    buf_rots.clear()
                    buf_vals.clear()
                    buf_payloads.clear()
                    if on_shard_flushed is not None:
                        on_shard_flushed(meta, unique_facts, dedup_skipped)

        if buf_keys:
            meta = self._flush_shard(next_shard_id, buf_keys, buf_rots, buf_vals, buf_payloads)
            shards_meta.append(meta)
            next_shard_id += 1
            buf_keys.clear()
            buf_rots.clear()
            buf_vals.clear()
            buf_payloads.clear()
            if on_shard_flushed is not None:
                on_shard_flushed(meta, unique_facts, dedup_skipped)

        if not shards_meta:
            raise ValueError("Cannot compile bulk `.tfat-v2` Atlas from zero valid facts")

        elapsed_s = max(time.perf_counter() - t0, 1e-6)
        manifest = self.write_manifest(shards_meta, unique_facts, dedup_skipped, elapsed_s)
        total_slots = int(manifest["total_slots"])
        total_bytes = sum(int(s["file_size"]) for s in shards_meta)
        total_lex_bytes = sum(int(s.get("lex_bytes", 0)) for s in shards_meta)

        stats = BulkAtlasBuildStats(
            out_dir=str(self.out_dir),
            n_shards=len(shards_meta),
            unique_facts=unique_facts,
            total_slots=total_slots,
            dedup_skipped=dedup_skipped,
            val_dim=self.val_dim,
            recommended_max_hamming=int(manifest["recommended_max_hamming"]),
            total_bytes=total_bytes,
            elapsed_s=round(elapsed_s, 3),
            facts_per_sec=round(max(new_slots, total_slots) / elapsed_s, 1),
            recommended_max_hamming_v26=int(manifest["recommended_max_hamming_v26"]),
            total_lex_bytes=total_lex_bytes,
        )
        return manifest, stats


# ============================================================================
# 4. Multi-Shard Memory-Mapped Querier with Hybrid v2.6 Retrieval & Gate
# ============================================================================


class MultiShardFactAtlasQuerier:
    """Zero-copy memmap querier across multi-shard `.tfat-v2` + `FLX2` Atlas directories."""

    def __init__(self, atlas_dir: Path, probe_buckets_per_shard: int = 8) -> None:
        self.atlas_dir = Path(atlas_dir)
        self.manifest = json.loads((self.atlas_dir / "manifest.json").read_text(encoding="utf-8"))
        self.val_dim = int(self.manifest["val_dim"])
        self.seed = int(self.manifest.get("rotation_seed", 2026))
        self.probe_buckets = max(1, int(probe_buckets_per_shard))
        total_slots = int(self.manifest["total_slots"])
        self.total_slots = total_slots
        self.recommended_max_hamming = int(
            self.manifest.get(
                "recommended_max_hamming",
                recommended_max_hamming(total_slots),
            )
        )
        self.recommended_max_hamming_v26 = int(
            self.manifest.get(
                "recommended_max_hamming_v26",
                recommended_max_hamming_v26(total_slots, stage2_active=True),
            )
        )
        self.encoder = SemanticFactEncoder(seed=self.seed, val_dim=self.val_dim)
        self._shards: List[Dict[str, Any]] = []

        for s in self.manifest["shards"]:
            path = self.atlas_dir / s["filename"]
            n_b = int(s["n_buckets"])
            n_s = int(s["n_slots"])
            off = shard_section_offsets(
                n_buckets=n_b,
                n_slots=n_s,
                val_dim=self.val_dim,
                val_format=int(self.manifest.get("val_format", VAL_FMT_TERNARY_2B)),
            )
            mm = np.memmap(path, dtype=np.uint8, mode="r")
            dir_bytes = mm[off["dir_off"] : off["dir_off"] + n_b * 16].tobytes()
            buckets = [struct.unpack_from("<QII", dir_bytes, i * 16) for i in range(n_b)]
            centroids = mm[off["centroids_off"] : off["centroids_off"] + n_b * KEY_BYTES].reshape(n_b, KEY_BYTES)
            keys = mm[off["keys_off"] : off["keys_off"] + n_s * KEY_BYTES].reshape(n_s, KEY_BYTES)

            lex_sidecar: Optional[MmapLexSidecar] = None
            lex_fname = s.get("lex_filename") or f"facts_lex_{int(s['shard_id']):04d}.bin"
            lex_path = self.atlas_dir / lex_fname
            if lex_path.is_file():
                lex_sidecar = MmapLexSidecar(lex_path)

            self._shards.append(
                {
                    "meta": s,
                    "buckets": buckets,
                    "centroids": centroids,
                    "keys": keys,
                    "lex_sidecar": lex_sidecar,
                    "payload_cache": None,
                }
            )

    def close(self) -> None:
        for sh in self._shards:
            if sh.get("lex_sidecar") is not None:
                sh["lex_sidecar"].close()
                sh["lex_sidecar"] = None

    def _get_lex_record(self, shard_idx: int, slot_idx: int) -> LexRecord:
        sh = self._shards[shard_idx]
        sidecar: Optional[MmapLexSidecar] = sh.get("lex_sidecar")
        if sidecar is not None:
            lr = sidecar.get(slot_idx)
            if lr is not None:
                return lr
        row = self._get_payload_row(shard_idx, slot_idx)
        return LexRecord(
            fact_id=int(row.get("fact_id", slot_idx)),
            flags=0,
            entity=str(row.get("entity", "")),
            alias=str(row.get("matched_alias", row.get("entity", ""))),
            relation=str(row.get("relation", "")),
            answer=str(row.get("answer", "")),
        )

    def _get_payload_row(self, shard_idx: int, slot_idx: int) -> Dict[str, Any]:
        sh = self._shards[shard_idx]
        if sh["payload_cache"] is None:
            pfile = self.atlas_dir / sh["meta"]["payload_filename"]
            opener = gzip.open if str(pfile).endswith(".gz") else open
            rows: List[Dict[str, Any]] = []
            with opener(pfile, "rt", encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        rows.append(json.loads(line))
            sh["payload_cache"] = rows
        return sh["payload_cache"][slot_idx]

    def _stage1_top_k(
        self,
        q_u8: np.ndarray,
        top_k: int = 16,
        exhaustive: bool = False,
    ) -> List[Tuple[int, int, int]]:
        """Collect global top-K `(hamming, shard_idx, slot_idx)` candidates across all shards."""
        k_req = max(2, int(top_k))
        all_cands: List[Tuple[int, int, int]] = []

        for s_idx, sh in enumerate(self._shards):
            if exhaustive or len(sh["buckets"]) <= self.probe_buckets:
                dists = hamming_distances_u8(q_u8, sh["keys"])
                if dists.size == 0:
                    continue
                k = min(k_req, int(dists.size))
                part = np.argpartition(dists, k - 1)[:k] if k < dists.size else np.arange(dists.size)
                for local_i in part:
                    li = int(local_i)
                    all_cands.append((int(dists[li]), s_idx, li))
            else:
                c_dists = hamming_distances_u8(q_u8, sh["centroids"])
                top_b = np.argpartition(c_dists, self.probe_buckets - 1)[: self.probe_buckets]
                shard_cands: List[Tuple[int, int, int]] = []
                for b_idx in top_b:
                    start_off, cnt, _ = sh["buckets"][int(b_idx)]
                    if cnt <= 0:
                        continue
                    sub_dists = hamming_distances_u8(q_u8, sh["keys"][start_off : start_off + cnt])
                    k = min(k_req, int(sub_dists.size))
                    part = np.argpartition(sub_dists, k - 1)[:k] if k < sub_dists.size else np.arange(sub_dists.size)
                    for local_i in part:
                        li = int(local_i)
                        shard_cands.append((int(sub_dists[li]), s_idx, int(start_off + li)))
                shard_cands.sort(key=lambda x: (x[0], x[1], x[2]))
                all_cands.extend(shard_cands[:k_req])

        all_cands.sort(key=lambda x: (x[0], x[1], x[2]))
        return all_cands[:k_req]

    def query(
        self,
        entity: str,
        relation: str = "definition",
        domain: str = "",
        exhaustive: bool = False,
        top_k: int = 16,
    ) -> Dict[str, Any]:
        """Stage-1 SimHash query with `fact_id`-deduped top-2 Hamming margin (backward-compatible API)."""
        q_u8, _ = self.encoder.encode_key_bits(entity, relation, domain)
        cands = self._stage1_top_k(q_u8, top_k=top_k, exhaustive=exhaustive)
        if not cands:
            return {
                "hit": False,
                "min_hamming": 256,
                "second_hamming": 256,
                "margin": 0,
                "max_hamming_gate": self.recommended_max_hamming,
                "max_hamming_gate_v26": self.recommended_max_hamming_v26,
                "atlas_confidence": 0.0,
                "record": None,
                "top_k_candidates": [],
            }

        best_d1, best_s, best_slot = cands[0]
        best_lex = self._get_lex_record(best_s, best_slot)
        best_fid = best_lex.fact_id

        # Deduplicate aliases sharing `fact_id` so margin reflects nearest distinct fact
        best_d2 = 256
        for d_val, cs, cslot in cands[1:]:
            if self._get_lex_record(cs, cslot).fact_id != best_fid:
                best_d2 = d_val
                break

        margin = max(0, best_d2 - best_d1)
        hit = best_d1 <= self.recommended_max_hamming
        payload = self._get_payload_row(best_s, best_slot)
        atlas_conf = max(0.0, min(1.0, (128.0 - float(best_d1)) / 128.0))
        return {
            "hit": hit,
            "min_hamming": best_d1,
            "second_hamming": best_d2,
            "margin": margin,
            "max_hamming_gate": self.recommended_max_hamming,
            "max_hamming_gate_v26": self.recommended_max_hamming_v26,
            "atlas_confidence": round(atlas_conf, 4),
            "record": payload,
            "top_k_candidates": [
                {"hamming": d, "shard_idx": cs, "slot_idx": cslot}
                for d, cs, cslot in cands
            ],
        }

    def query_hybrid_v26(
        self,
        entity: str,
        relation: str = "definition",
        domain: str = "",
        exhaustive: bool = False,
        top_k: int = 16,
        token_entropy: float = 0.85,
        logit_margin: float = 2.0,
        loop_cos_sim: float = 0.90,
        gate_cfg: Optional[HybridGateConfigV26] = None,
    ) -> Dict[str, Any]:
        """Full Hybrid v2.6 retrieval: Stage-1 top-K + zero-copy FLX2 Stage-2 + 2-tier AA-Omniscience gate."""
        q_u8, _ = self.encoder.encode_key_bits(entity, relation, domain)
        cands = self._stage1_top_k(q_u8, top_k=top_k, exhaustive=exhaustive)
        cfg = gate_cfg or HybridGateConfigV26.for_atlas_scale(self.total_slots)

        if not cands:
            gate = evaluate_omniscience_gate_v26(
                token_entropy=token_entropy,
                logit_margin=logit_margin,
                loop_cos_sim=loop_cos_sim,
                atlas_min_hamming=256,
                atlas_second_hamming=256,
                atlas_confidence=0.0,
                stage2_score=0.0,
                salient_recall=0.0,
                had_conflict=False,
                cfg=cfg,
            )
            return {
                "hit": False,
                "decision": gate.decision.value,
                "should_answer": gate.should_answer,
                "min_hamming": 256,
                "second_hamming": 256,
                "margin": 0,
                "atlas_confidence": 0.0,
                "stage2": None,
                "gate": dataclasses.asdict(gate),
                "record": None,
            }

        scored: List[Tuple[int, int, int, LexRecord, Stage2Verification]] = []
        any_conflict = False
        for d_val, cs, cslot in cands:
            lr = self._get_lex_record(cs, cslot)
            ver = verify_candidate_stage2(entity, relation, lr.entity, lr.alias, lr.relation, lr.answer)
            if ver.hard_conflict and ver.salient_recall >= 0.50 and d_val <= cfg.stage1_rescue_max_hamming:
                any_conflict = True
            scored.append((d_val, cs, cslot, lr, ver))

        best = max(
            scored,
            key=lambda x: (
                1 if (not x[4].hard_conflict and x[0] <= cfg.stage1_max_hamming and x[4].stage2_score >= cfg.min_stage2_score) else 0,
                x[4].stage2_score - 0.004 * float(x[0]),
            ),
        )
        d1, best_s, best_slot, best_lr, best_ver = best
        best_fid = best_lr.fact_id
        has_clean_verified = (not best_ver.hard_conflict) and (
            (d1 <= cfg.stage1_max_hamming and best_ver.stage2_score >= cfg.min_stage2_score)
            or (
                d1 <= cfg.stage1_rescue_max_hamming
                and best_ver.stage2_score >= cfg.stage2_rescue_min_score
                and best_ver.salient_recall >= cfg.stage2_rescue_min_salient
            )
        )
        had_conflict = (not has_clean_verified) and any_conflict

        # Nearest distinct fact_id for true d2 - d1 margin
        d2 = 256
        for d_val, _cs, _cslot, lr, _ver in scored:
            if lr.fact_id != best_fid:
                d2 = d_val
                break

        margin = max(0, d2 - d1)
        atlas_conf = max(0.0, min(1.0, (128.0 - float(d1)) / 128.0))
        gate = evaluate_omniscience_gate_v26(
            token_entropy=token_entropy,
            logit_margin=logit_margin,
            loop_cos_sim=loop_cos_sim,
            atlas_min_hamming=d1,
            atlas_second_hamming=d2,
            atlas_confidence=atlas_conf,
            stage2_score=best_ver.stage2_score,
            salient_recall=best_ver.salient_recall,
            had_conflict=had_conflict,
            cfg=cfg,
        )
        rec_out = {
            "fact_id": best_lr.fact_id,
            "entity": best_lr.entity,
            "matched_alias": best_lr.alias,
            "relation": best_lr.relation,
            "answer": best_lr.answer,
            "shard_idx": best_s,
            "slot_idx": best_slot,
        }
        return {
            "hit": gate.decision == HybridDecision.ANSWER_GROUNDED,
            "decision": gate.decision.value,
            "should_answer": gate.should_answer,
            "min_hamming": d1,
            "second_hamming": d2,
            "margin": margin,
            "max_hamming_gate_v26": cfg.stage1_max_hamming,
            "atlas_confidence": round(atlas_conf, 4),
            "stage2": dataclasses.asdict(best_ver),
            "gate": dataclasses.asdict(gate),
            "record": rec_out,
        }


def run_self_test(live_wiki_articles: int = 0) -> Dict[str, Any]:
    """Verify multi-shard streaming build, FLX2 sidecar, Hybrid v2.6 gate, and exact recall."""
    with tempfile.TemporaryDirectory(prefix="tfat_bulk_test_") as tmp:
        out_dir = Path(tmp) / "atlas"
        recs = list(builtin_stem_code_seed_facts(start_id=1))
        live_count = 0
        if live_wiki_articles > 0:
            wiki_recs = list(
                stream_hf_wikipedia_facts(
                    config="20231101.simple",
                    max_articles=live_wiki_articles,
                    start_fact_id=len(recs) + 1,
                )
            )
            live_count = len(wiki_recs)
            recs.extend(wiki_recs)

        compiler = StreamingBulkFactAtlasCompiler(
            out_dir=out_dir,
            val_dim=128,
            max_slots_per_shard=max(16, len(recs) // 2),
            buckets_per_shard=8,
            seed=2026,
            compress_payloads=True,
            emit_flx2=True,
            compact_dedup=True,
        )
        manifest, stats = compiler.compile_stream(recs)
        querier = MultiShardFactAtlasQuerier(out_dir, probe_buckets_per_shard=8)

        # 0. Verify dual manifest format, FLX2 sidecar presence, and 1.0f32 bucket scale
        assert manifest.get("format") == "tfat-v2" and manifest.get("total_shards") == manifest.get("n_shards")
        shard0_bytes = (out_dir / manifest["shards"][0]["filename"]).read_bytes()
        _off, _cnt, scale_bits = struct.unpack_from("<QII", shard0_bytes, 64)
        assert scale_bits == BUCKET_SCALE_ONE_BITS, f"Expected 0x3F800000, got 0x{scale_bits:08x}"
        assert (out_dir / manifest["shards"][0]["lex_filename"]).is_file()

        # 1. Exact in-atlas recall check (v2.5 API preserved)
        q_exact = querier.query("speed of light in vacuum", "value", "physics", exhaustive=True)
        q_alias = querier.query("Kyber FIPS 203", "basis", "cryptography", exhaustive=True)
        # 2. OOD abstention check
        q_ood = querier.query("fictional_zxq91_lunar_parliament_tax", "rate", "unknown", exhaustive=True)

        # 3. Verify extreme-value tail calibration across 1K -> 20M -> 50M slots
        d_1k = recommended_max_hamming(1_000)
        d_5m = recommended_max_hamming(5_000_000)
        d_20m = recommended_max_hamming(20_000_000)
        d_50m = recommended_max_hamming(50_000_000)

        # 4. Evaluate v2.5 2-signal AA-Omniscience gate
        gate_cfg = OmniscienceGateConfig(
            atlas_grounding_max_hamming=querier.recommended_max_hamming,
            atlas_total_slots=stats.total_slots,
        )
        gate_in = evaluate_omniscience_gate(
            token_entropy=0.45,
            logit_margin=3.1,
            loop_cos_sim=0.96,
            atlas_min_hamming=q_exact["min_hamming"],
            atlas_second_hamming=q_exact["second_hamming"],
            atlas_confidence=q_exact["atlas_confidence"],
            had_conflict=False,
            cfg=gate_cfg,
        )
        gate_ood = evaluate_omniscience_gate(
            token_entropy=2.4,
            logit_margin=0.25,
            loop_cos_sim=0.55,
            atlas_min_hamming=q_ood["min_hamming"],
            atlas_second_hamming=q_ood["second_hamming"],
            atlas_confidence=q_ood["atlas_confidence"],
            had_conflict=False,
            cfg=gate_cfg,
        )

        # 5. Evaluate Hybrid v2.6 retrieval (exact, wrong number -> ConflictRetract, false-friend -> Abstain)
        v26_cfg = HybridGateConfigV26(stage1_max_hamming=48, atlas_total_slots=5_708_392, allow_parametric=False)
        h_exact = querier.query_hybrid_v26(
            "speed of light in vacuum", "value", "physics", exhaustive=True, gate_cfg=v26_cfg
        )
        h_conflict = querier.query_hybrid_v26(
            "speed of light in vacuum", "is 300000000 m/s", "physics", exhaustive=True, gate_cfg=v26_cfg
        )
        h_ff = querier.query_hybrid_v26(
            "Stefan-Boltzmann constant", "value", "physics", exhaustive=True, gate_cfg=v26_cfg
        )
        h_ood = querier.query_hybrid_v26(
            "fictional_zxq91_lunar_parliament_tax", "rate", "unknown", exhaustive=True, gate_cfg=v26_cfg
        )
        querier.close()

        ok = (
            manifest["n_shards"] >= 2
            and q_exact["hit"]
            and "299,792,458" in (q_exact["record"] or {}).get("answer", "")
            and q_alias["hit"]
            and "MLWE" in (q_alias["record"] or {}).get("answer", "")
            and (not q_ood["hit"])
            and gate_in.decision == OmniscienceDecision.ANSWER_GROUNDED
            and gate_ood.decision == OmniscienceDecision.ABSTAIN_UNCERTAIN
            and d_1k > d_5m >= d_20m >= d_50m
            and d_50m <= 76
            and h_exact["decision"] == HybridDecision.ANSWER_GROUNDED.value
            and h_conflict["decision"] == HybridDecision.CONFLICT_RETRACT.value
            and h_ff["decision"] == HybridDecision.ABSTAIN_UNCERTAIN.value
            and h_ood["decision"] == HybridDecision.ABSTAIN_UNCERTAIN.value
            and recommended_max_hamming_v26(5_708_392) == 48
            and recommended_max_hamming_v26(10_000_000) == 47
        )
        return {
            "passed": ok,
            "n_shards": manifest["n_shards"],
            "unique_facts": stats.unique_facts,
            "total_slots": stats.total_slots,
            "live_wiki_facts": live_count,
            "facts_per_sec": stats.facts_per_sec,
            "max_hamming_scale": {"1K": d_1k, "5M": d_5m, "20M": d_20m, "50M": d_50m},
            "max_hamming_v26_scale": {
                "5.7M": recommended_max_hamming_v26(5_708_392),
                "10M": recommended_max_hamming_v26(10_000_000),
                "50M": recommended_max_hamming_v26(50_000_000),
            },
            "exact_min_hamming": q_exact["min_hamming"],
            "ood_min_hamming": q_ood["min_hamming"],
            "gate_in": gate_in.decision.value,
            "gate_ood": gate_ood.decision.value,
            "hybrid_v26": {
                "exact": h_exact["decision"],
                "wrong_num_conflict": h_conflict["decision"],
                "false_friend": h_ff["decision"],
                "ood": h_ood["decision"],
                "flx2_bytes": stats.total_lex_bytes,
            },
        }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Streaming Multi-Million `.tfat-v2` Fact Atlas Compiler (Hybrid v2.6)")
    parser.add_argument("--out-dir", type=str, default="", help="Output directory for compiled `.tfat-v2` shards")
    parser.add_argument("--wiki-config", type=str, default="20231101.simple", help="HuggingFace Wikipedia config")
    parser.add_argument("--wiki-articles", type=int, default=0, help="Number of live HF Wikipedia articles to stream")
    parser.add_argument("--jsonl-in", type=str, default="", help="Optional local .jsonl/.jsonl.gz fact dump")
    parser.add_argument("--max-slots-per-shard", type=int, default=250_000)
    parser.add_argument("--buckets-per-shard", type=int, default=256)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args(argv)

    if args.self_test or not args.out_dir:
        res = run_self_test(live_wiki_articles=args.wiki_articles)
        print(json.dumps(res, indent=2))
        return 0 if res["passed"] else 1

    def _iter_all() -> Iterator[FactRecord]:
        fid = 1
        for r in builtin_stem_code_seed_facts(start_id=fid):
            yield r
            fid = max(fid, r.fact_id + 1)
        if args.jsonl_in:
            for r in stream_jsonl_facts(Path(args.jsonl_in), start_fact_id=fid):
                yield r
                fid = max(fid, r.fact_id + 1)
        if args.wiki_articles > 0:
            for r in stream_hf_wikipedia_facts(
                config=args.wiki_config,
                max_articles=args.wiki_articles,
                start_fact_id=fid,
            ):
                yield r

    compiler = StreamingBulkFactAtlasCompiler(
        out_dir=Path(args.out_dir),
        max_slots_per_shard=args.max_slots_per_shard,
        buckets_per_shard=args.buckets_per_shard,
        emit_flx2=True,
        compact_dedup=True,
    )
    _manifest, stats = compiler.compile_stream(_iter_all())
    print(json.dumps(dataclasses.asdict(stats), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
