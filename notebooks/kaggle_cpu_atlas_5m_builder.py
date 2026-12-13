#!/usr/bin/env python3
"""Zero-GPU-Quota Kaggle CPU Multi-Million Real-Fact `.tfat-v2` + `FLX2` Atlas Compiler (5M-6.5M Facts).

Maintainer: l4rp7
License: Apache-2.0

Runs on a free Kaggle CPU notebook (32 GB RAM, 0s GPU/TPU quota used!) by cloning
`l4rp7/pfrt_apex_3b` (or using a local checkout) and streaming all 41 Parquet shards of
English Wikipedia (`wikimedia/wikipedia` `20231101.en`) one shard at a time into
`/kaggle/temp/` (bounded disk < 500 MB) through `StreamingBulkFactAtlasCompiler`.

Hybrid v2.6 upgrades:
  - `256` coarse buckets/shard (976 slots/bucket at 250K slots/shard -> 4x faster routed scan).
  - Zero-copy `FLX2` binary lexical sidecars (`facts_lex_XXXX.bin`) emitted per shard.
  - `CompactU64Dedup` open-addressed `uint64` deduplicator (~80-134 MB RAM at 5.7M-10M slots).
  - Dual-compatible `manifest.json` (`"format": "tfat-v2"` + `"total_shards"` alongside
    `"schema"` + `"n_shards"`), LSB-first 2-bit ternary packing, and `scale_bits = 1.0f32`.
  - Live Hybrid v2.6 verification (`stage1_max_hamming=48` @ 5.7M + Stage-2 lexical/numeric guard).
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path
from typing import List, Optional, Sequence

os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")

UA = "Mozilla/5.0 (compatible; Google-Agent; +https://developers.google.com/crawling/docs/crawlers-fetchers/google-agent)"
WORK_DIR = Path("/kaggle/working") if Path("/kaggle/working").exists() else Path("./atlas_5m_out")
TEMP_DIR = Path("/kaggle/temp") if Path("/kaggle/temp").exists() else Path("/tmp/atlas_5m_tmp")

ATLAS_DIR = WORK_DIR / "tfat_v2_enwiki_5m"
REPO_DIR = TEMP_DIR / "pfrt_apex_3b"
TARGET_UNIQUE_FACTS = int(os.environ.get("TARGET_UNIQUE_FACTS", "5500000"))
MAX_RUN_HOURS = float(os.environ.get("MAX_RUN_HOURS", "6.5"))
BUCKETS_PER_SHARD = int(os.environ.get("BUCKETS_PER_SHARD", "256"))
MAX_SLOTS_PER_SHARD = int(os.environ.get("MAX_SLOTS_PER_SHARD", "250000"))
START_TIME = time.time()


def elapsed_h() -> float:
    return (time.time() - START_TIME) / 3600.0


def ensure_repo() -> Path:
    local_apex = Path(__file__).resolve().parent.parent / "python" / "apex"
    if (local_apex / "atlas_bulk_builder.py").is_file():
        if str(local_apex) not in sys.path:
            sys.path.insert(0, str(local_apex))
        return local_apex
    TEMP_DIR.mkdir(parents=True, exist_ok=True)
    if not (REPO_DIR / "python" / "apex" / "atlas_bulk_builder.py").is_file():
        if REPO_DIR.exists():
            shutil.rmtree(REPO_DIR)
        print("[Setup] Cloning https://github.com/l4rp7/pfrt_apex_3b.git ...", flush=True)
        subprocess.run(
            ["git", "clone", "--depth", "1", "https://github.com/l4rp7/pfrt_apex_3b.git", str(REPO_DIR)],
            check=True,
        )
    apex_dir = (REPO_DIR / "python" / "apex").resolve()
    if str(apex_dir) not in sys.path:
        sys.path.insert(0, str(apex_dir))
    return apex_dir


def download_file(url: str, dst: Path) -> float:
    t0 = time.time()
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=240) as resp, open(dst, "wb") as out:
        shutil.copyfileobj(resp, out, length=2 * 1024 * 1024)
    return time.time() - t0


def run_self_test() -> dict:
    """Offline dry-run verifying 256-bucket layout, FLX2 sidecar, CompactU64Dedup & Hybrid v2.6 gate."""
    ensure_repo()
    from atlas_bulk_builder import (
        MultiShardFactAtlasQuerier,
        StreamingBulkFactAtlasCompiler,
        builtin_stem_code_seed_facts,
    )
    from fact_atlas_omniscience import (
        FactRecord,
        HybridDecision,
        HybridGateConfigV26,
        recommended_max_hamming_v26,
    )

    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="atlas_5m_selftest_") as td:
        out_dir = Path(td) / "tfat_v2_enwiki_5m"
        recs: List[FactRecord] = list(builtin_stem_code_seed_facts(start_id=1))
        fid = len(recs) + 1
        # Synthetic encyclopedia filler to exercise 256 buckets + compact u64 dedup
        for i in range(600):
            recs.append(
                FactRecord(
                    fact_id=fid,
                    entity=f"Encyclopedia Topic {i:04d}",
                    relation="definition",
                    answer=f"Encyclopedia Topic {i:04d} is a verified reference entry #{i} established in {1800 + (i % 220)}.",
                    domain="encyclopedia",
                    aliases=(),
                    source="selftest_enwiki_sim",
                )
            )
            fid += 1

        compiler = StreamingBulkFactAtlasCompiler(
            out_dir=out_dir,
            val_dim=128,
            max_slots_per_shard=320,
            buckets_per_shard=256,
            compress_payloads=True,
            deduplicate_keys=True,
            emit_flx2=True,
            compact_dedup=True,
        )
        manifest, stats = compiler.compile_stream(recs)
        assert manifest["format"] == "tfat-v2" and manifest["total_shards"] == stats.n_shards
        assert all((out_dir / s["lex_filename"]).is_file() for s in manifest["shards"])

        querier = MultiShardFactAtlasQuerier(out_dir, probe_buckets_per_shard=8)
        cfg = HybridGateConfigV26(stage1_max_hamming=48, atlas_total_slots=5_708_392, allow_parametric=False)
        q_exact = querier.query_hybrid_v26("Avogadro constant", "value", "chemistry", exhaustive=True, gate_cfg=cfg)
        q_wiki = querier.query_hybrid_v26("Encyclopedia Topic 0042", "definition", "encyclopedia", exhaustive=True, gate_cfg=cfg)
        q_conflict = querier.query_hybrid_v26("speed of light in vacuum", "is 300000000 m/s", "physics", exhaustive=True, gate_cfg=cfg)
        q_ood = querier.query_hybrid_v26("Zorblaxian Quantum Hyperwidget 99421", "definition", "encyclopedia", exhaustive=True, gate_cfg=cfg)
        querier.close()

        assert q_exact["decision"] == HybridDecision.ANSWER_GROUNDED.value
        assert q_wiki["min_hamming"] == 0 and q_wiki["decision"] == HybridDecision.ANSWER_GROUNDED.value
        assert q_conflict["decision"] == HybridDecision.CONFLICT_RETRACT.value
        assert q_ood["decision"] == HybridDecision.ABSTAIN_UNCERTAIN.value

        return {
            "status": "PASS",
            "mode": "self_test",
            "n_shards": stats.n_shards,
            "total_slots": stats.total_slots,
            "buckets_per_shard": manifest["shards"][0]["n_buckets"],
            "flx2_bytes": stats.total_lex_bytes,
            "calibrated_5_7m_gate_v26": recommended_max_hamming_v26(5_708_392),
            "exact_decision": q_exact["decision"],
            "conflict_decision": q_conflict["decision"],
            "ood_decision": q_ood["decision"],
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }


def run_build() -> None:
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    TEMP_DIR.mkdir(parents=True, exist_ok=True)
    ensure_repo()
    import pyarrow.parquet as pq
    from atlas_bulk_builder import (
        MultiShardFactAtlasQuerier,
        StreamingBulkFactAtlasCompiler,
        builtin_stem_code_seed_facts,
        extract_facts_from_wiki_article,
    )
    from fact_atlas_omniscience import (
        HybridDecision,
        HybridGateConfigV26,
        recommended_max_hamming_v26,
    )

    print(
        f"=== PFR-T-Apex-3B Kaggle CPU 5M+ .tfat-v2 + FLX2 Fact Atlas Compiler "
        f"(TARGET={TARGET_UNIQUE_FACTS:,}, BUCKETS={BUCKETS_PER_SHARD}, MAX_RUN_HOURS={MAX_RUN_HOURS}) ===",
        flush=True,
    )

    sample_entities: List[str] = []
    shards_processed = 0

    def fact_stream():
        nonlocal shards_processed
        fid = 1
        emitted = 0

        # 1. Verified STEM, physics, math, and POSIX/Python seed facts
        for rec in builtin_stem_code_seed_facts(start_id=fid):
            yield rec
            fid = rec.fact_id + 1
            emitted += 1

        # 2. Stream all 41 English Wikipedia Parquet shards (20231101.en) sequentially
        for shard_idx in range(41):
            if emitted >= TARGET_UNIQUE_FACTS or elapsed_h() >= MAX_RUN_HOURS:
                break
            pq_name = f"train-{shard_idx:05d}-of-00041.parquet"
            pq_url = f"https://huggingface.co/datasets/wikimedia/wikipedia/resolve/main/20231101.en/{pq_name}"
            pq_path = TEMP_DIR / "cur_enwiki_shard.parquet"
            try:
                dt = download_file(pq_url, pq_path)
            except Exception as e:
                print(f"[Wiki] Retry/skip shard {shard_idx} after error: {e}", flush=True)
                continue
            sz_mb = pq_path.stat().st_size / 1e6
            print(
                f"[Wiki] Shard {shard_idx+1:02d}/41 ({pq_name}, {sz_mb:.1f} MB in {dt:.1f}s) "
                f"| emitted={emitted:,} | elapsed={elapsed_h():.2f}h",
                flush=True,
            )
            pf = pq.ParquetFile(pq_path)
            for batch in pf.iter_batches(batch_size=8192, columns=["title", "text"]):
                titles = batch.column("title").to_pylist()
                texts = batch.column("text").to_pylist()
                for title, text in zip(titles, texts):
                    if not title or not text:
                        continue
                    recs = extract_facts_from_wiki_article(
                        title=str(title),
                        text=str(text),
                        next_fact_id=fid,
                        domain="encyclopedia",
                        source=f"wikimedia/wikipedia:20231101.en:{shard_idx:02d}",
                    )
                    for rec in recs:
                        if len(sample_entities) < 5 and rec.relation == "definition" and len(rec.entity) >= 6:
                            sample_entities.append(rec.entity)
                        yield rec
                        fid = rec.fact_id + 1
                        emitted += 1
                        if emitted % 500_000 == 0:
                            print(
                                f"[Atlas5M] Streamed {emitted:,} facts at {elapsed_h():.2f}h "
                                f"({emitted / max(time.time() - START_TIME, 1.0):,.0f} facts/s)",
                                flush=True,
                            )
                        if emitted >= TARGET_UNIQUE_FACTS or elapsed_h() >= MAX_RUN_HOURS:
                            break
                    if emitted >= TARGET_UNIQUE_FACTS or elapsed_h() >= MAX_RUN_HOURS:
                        break
                if emitted >= TARGET_UNIQUE_FACTS or elapsed_h() >= MAX_RUN_HOURS:
                    break
            del pf
            if pq_path.exists():
                pq_path.unlink()
            shards_processed += 1
            gc.collect()

    compiler = StreamingBulkFactAtlasCompiler(
        out_dir=ATLAS_DIR,
        val_dim=128,
        max_slots_per_shard=MAX_SLOTS_PER_SHARD,
        buckets_per_shard=BUCKETS_PER_SHARD,
        compress_payloads=True,
        deduplicate_keys=True,
        emit_flx2=True,
        compact_dedup=True,
    )
    manifest, stats = compiler.compile_stream(fact_stream())
    print(
        f"[Atlas5M] DONE: {stats.unique_facts:,} unique facts / {stats.total_slots:,} slots "
        f"across {stats.n_shards} shards ({stats.total_bytes / 1e6:.2f} MB .tfat-v2, "
        f"{stats.total_lex_bytes / 1e6:.2f} MB FLX2) in {stats.elapsed_s / 60.0:.2f} min "
        f"({stats.facts_per_sec:,.1f} facts/s), max_hamming_v26={stats.recommended_max_hamming_v26}",
        flush=True,
    )

    calibrated_gate = recommended_max_hamming_v26(stats.total_slots, stage2_active=True)
    querier = MultiShardFactAtlasQuerier(ATLAS_DIR, probe_buckets_per_shard=8)
    v26_cfg = HybridGateConfigV26.for_atlas_scale(stats.total_slots, allow_parametric=False)

    q_exact = querier.query_hybrid_v26("Avogadro constant", "value", "chemistry", gate_cfg=v26_cfg)
    sample_ent = sample_entities[0] if sample_entities else "Albert Einstein"
    q_wiki = querier.query_hybrid_v26(sample_ent, "definition", "encyclopedia", gate_cfg=v26_cfg)
    q_ood = querier.query_hybrid_v26("Zorblaxian Quantum Hyperwidget 99421", "definition", "encyclopedia", gate_cfg=v26_cfg)
    querier.close()

    total_dir_mb = sum(p.stat().st_size for p in ATLAS_DIR.rglob("*") if p.is_file()) / 1e6
    summary = {
        "schema": "pfrt_apex_3b_tfat_atlas_5m_v26",
        "format": manifest["format"],
        "wiki_parquet_shards_processed": shards_processed,
        "unique_facts": stats.unique_facts,
        "total_slots": stats.total_slots,
        "dedup_skipped": stats.dedup_skipped,
        "n_shards": stats.n_shards,
        "buckets_per_shard": BUCKETS_PER_SHARD,
        "raw_tfat_mb": round(stats.total_bytes / 1e6, 2),
        "flx2_lex_mb": round(stats.total_lex_bytes / 1e6, 2),
        "total_output_dir_mb": round(total_dir_mb, 2),
        "recommended_max_hamming": stats.recommended_max_hamming,
        "recommended_max_hamming_v26": calibrated_gate,
        "compile_minutes": round(stats.elapsed_s / 60.0, 2),
        "facts_per_sec": round(stats.facts_per_sec, 1),
        "verify": {
            "exact_avogadro_hamming": q_exact["min_hamming"],
            "exact_avogadro_decision": q_exact["decision"],
            "wiki_sample_entity": sample_ent,
            "wiki_sample_hamming": q_wiki["min_hamming"],
            "wiki_sample_decision": q_wiki["decision"],
            "ood_hamming": q_ood["min_hamming"],
            "ood_decision": q_ood["decision"],
            "calibrated_v26_max_hamming": calibrated_gate,
        },
    }
    (WORK_DIR / "atlas_5m_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    assert q_wiki["min_hamming"] == 0 and q_wiki["decision"] == HybridDecision.ANSWER_GROUNDED.value
    assert q_exact["decision"] == HybridDecision.ANSWER_GROUNDED.value
    assert q_ood["decision"] == HybridDecision.ABSTAIN_UNCERTAIN.value


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Kaggle CPU 5M+ .tfat-v2 + FLX2 Fact Atlas Builder (Hybrid v2.6)")
    parser.add_argument("--self-test", "--dry-run", dest="self_test", action="store_true", help="Run offline self-test")
    args = parser.parse_args(argv)
    if args.self_test:
        print(json.dumps(run_self_test(), indent=2))
        return 0
    run_build()
    return 0


if __name__ == "__main__":
    sys.exit(main())
