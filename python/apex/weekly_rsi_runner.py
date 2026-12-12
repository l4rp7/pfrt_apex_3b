#!/usr/bin/env python3
"""Weekly 30-Hour Self-Improving RSI Orchestrator & 2-Sigma Monotonic Promotion Gate.

Maintainer: l4rp7
License: Apache-2.0

Powers PFR-T-Apex-3B's automated post-training weekly 30h Kaggle GPU evolution chain
(`v2.5.W0 -> v2.5.W1 -> v2.5.W2 -> ...`) once the initial 60h dual-account Kaggle graft +
Modal H100 post-training complete:
  1. **TwoSigmaPromotionGate**: Enforces strict statistical promotion using paired two-sigma
     significance (`delta_hat >= 2.0 * SE_paired`) across held-out verifiable benchmarks
     (`MATH + Code + Omniscience`), PLUS hard non-regression guards:
       - General held-out PPL regression `<= 1.01x`
       - Zero regression on the immutable `GoldenReplayBank` of previously solved items
       - Exported `.pfrt` v2.5 disk size `<= 1.38 GB` and strict binary audit PASS
  2. **GoldenReplayBank**: Append-only registry of previously solved problems so Week N can
     never silently forget skills earned in Week N-1.
  3. **WeeklyRsiOrchestrator**: Deterministic cycle planner & lineage tracker that produces
     reproducible weekly manifests (`weekly_rsi_receipt.json`) and automatically rolls back
     any noisy or regressive candidate checkpoint.
"""

from __future__ import annotations

import argparse
import dataclasses
import datetime
import json
import math
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

import numpy as np


def _utc_now_iso() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


# ============================================================================
# 1. Strict Paired 2-Sigma Non-Regression Promotion Gate
# ============================================================================


@dataclasses.dataclass(frozen=True)
class PromotionPolicy:
    min_z_score: float = 2.0  # Strict >= 2*SE paired statistical improvement
    max_ppl_ratio: float = 1.01  # <= 1% general language PPL drift allowed
    max_pfrt_gb: float = 1.38  # Strict edge deployment footprint cap
    min_golden_retention: float = 1.0  # Zero forgetting on immutable GoldenReplayBank
    min_eval_items: int = 32


def evaluate_two_sigma_promotion(
    incumbent_scores: Sequence[float],
    candidate_scores: Sequence[float],
    incumbent_ppl: float,
    candidate_ppl: float,
    golden_retention_rate: float,
    pfrt_size_gb: float,
    pfrt_audit_passed: bool,
    policy: PromotionPolicy = PromotionPolicy(),
) -> Dict[str, Any]:
    """Decide monotonically whether a weekly RSI candidate supersedes the incumbent."""
    inc = np.asarray(incumbent_scores, dtype=np.float64)
    cand = np.asarray(candidate_scores, dtype=np.float64)
    if inc.shape != cand.shape or inc.size < policy.min_eval_items:
        return {
            "promoted": False,
            "reason": f"insufficient_paired_eval_items (n={inc.size} < {policy.min_eval_items})",
            "delta_mean": 0.0,
            "se_paired": 0.0,
            "z_score": 0.0,
        }

    diffs = cand - inc
    delta_mean = float(np.mean(diffs))
    std_diff = float(np.std(diffs, ddof=1)) if diffs.size > 1 else 0.0
    se_paired = std_diff / math.sqrt(float(diffs.size))
    z_score = (delta_mean / se_paired) if se_paired > 1e-12 else (float("inf") if delta_mean > 0 else 0.0)
    ppl_ratio = float(candidate_ppl) / max(float(incumbent_ppl), 1e-8)

    failures: List[str] = []
    if not pfrt_audit_passed:
        failures.append("pfrt_binary_audit_failed")
    if float(pfrt_size_gb) > policy.max_pfrt_gb:
        failures.append(f"pfrt_size_exceeded ({pfrt_size_gb:.3f}GB > {policy.max_pfrt_gb:.2f}GB)")
    if ppl_ratio > policy.max_ppl_ratio:
        failures.append(f"ppl_regression ({ppl_ratio:.4f}x > {policy.max_ppl_ratio:.2f}x)")
    if float(golden_retention_rate) < policy.min_golden_retention:
        failures.append(f"golden_forgetting ({golden_retention_rate:.4f} < {policy.min_golden_retention:.2f})")
    if delta_mean <= 0.0 or z_score < policy.min_z_score:
        failures.append(f"below_2sigma_gain (delta={delta_mean:+.4f}, z={z_score:.2f} < {policy.min_z_score:.1f})")

    promoted = len(failures) == 0
    return {
        "promoted": promoted,
        "reason": "PROMOTED_MONOTONIC_2SIGMA" if promoted else "; ".join(failures),
        "incumbent_mean": round(float(np.mean(inc)), 5),
        "candidate_mean": round(float(np.mean(cand)), 5),
        "delta_mean": round(delta_mean, 5),
        "se_paired": round(se_paired, 5),
        "z_score": round(min(z_score, 999.0), 3),
        "ppl_ratio": round(ppl_ratio, 5),
        "golden_retention_rate": round(float(golden_retention_rate), 5),
        "pfrt_size_gb": round(float(pfrt_size_gb), 4),
    }


# ============================================================================
# 2. Immutable Golden Replay Bank (Zero Weekly Forgetting)
# ============================================================================


class GoldenReplayBank:
    """Append-only store of solved problem IDs guaranteeing zero skill regression across weeks."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.solved_ids: Dict[str, Dict[str, Any]] = {}
        if self.path.is_file():
            data = json.loads(self.path.read_text(encoding="utf-8"))
            self.solved_ids = dict(data.get("solved_ids", {}))

    def record_solved(self, week_tag: str, problem_ids: Sequence[str], domain: str) -> int:
        added = 0
        for pid in problem_ids:
            if pid not in self.solved_ids:
                self.solved_ids[pid] = {"first_solved_week": week_tag, "domain": domain}
                added += 1
        self.save()
        return added

    def retention_rate(self, candidate_solved_set: Sequence[str]) -> float:
        if not self.solved_ids:
            return 1.0
        cset = set(candidate_solved_set)
        kept = sum(1 for pid in self.solved_ids if pid in cset)
        return float(kept) / float(len(self.solved_ids))

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema": "apex_golden_replay_bank_v1",
            "updated_at_utc": _utc_now_iso(),
            "count": len(self.solved_ids),
            "solved_ids": self.solved_ids,
        }
        tmp = self.path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        tmp.replace(self.path)


# ============================================================================
# 3. Weekly RSI Cycle Orchestrator & Lineage Chain
# ============================================================================


class WeeklyRsiOrchestrator:
    """Manages monotonic weekly version lineage (`v2.5.W0 -> v2.5.W1 -> ...`) with automatic rollback."""

    def __init__(self, state_dir: Path, base_version: str = "v2.5.W0") -> None:
        self.state_dir = Path(state_dir)
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self.lineage_path = self.state_dir / "weekly_rsi_lineage.json"
        self.replay_bank = GoldenReplayBank(self.state_dir / "golden_replay_bank.json")
        if self.lineage_path.is_file():
            self.lineage = json.loads(self.lineage_path.read_text(encoding="utf-8"))
        else:
            self.lineage = {
                "schema": "apex_weekly_rsi_lineage_v1",
                "active_version": base_version,
                "week_index": 0,
                "history": [],
            }
            self._save_lineage()

    def _save_lineage(self) -> None:
        tmp = self.lineage_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(self.lineage, indent=2) + "\n", encoding="utf-8")
        tmp.replace(self.lineage_path)

    def plan_weekly_schedule(self, quota_hours: float = 30.0) -> Dict[str, Any]:
        """Partition a 30h weekly Kaggle GPU T4 x2 quota cleanly into 3 chained sessions."""
        usable = max(1.0, float(quota_hours) - 0.6)
        s1 = round(min(11.2, usable), 2)
        rem1 = max(0.0, usable - s1)
        s2 = round(min(11.2, rem1), 2)
        s3 = round(max(0.0, rem1 - s2), 2)
        next_week = int(self.lineage["week_index"]) + 1
        return {
            "candidate_version": f"v2.5.W{next_week}",
            "incumbent_version": self.lineage["active_version"],
            "sessions": [
                {"session": 1, "hours": s1, "mode": "stage2a", "focus": "goldilocks_hard_mining_and_focal_reverse_kl"},
                {"session": 2, "hours": s2, "mode": "stage2a", "focus": "drift_priority_reasoning_and_omniscience_rlvr"},
                {"session": 3, "hours": s3, "mode": "cooldown", "focus": "reverse_kl_cooldown_atlas_consolidate_and_2sigma_gate"},
            ],
            "total_planned_hours": round(s1 + s2 + s3, 2),
        }

    def finalize_week(
        self,
        incumbent_scores: Sequence[float],
        candidate_scores: Sequence[float],
        incumbent_ppl: float,
        candidate_ppl: float,
        candidate_solved_ids: Sequence[str],
        pfrt_size_gb: float,
        pfrt_audit_passed: bool,
        new_domain: str = "mixed_reasoning",
    ) -> Dict[str, Any]:
        retention = self.replay_bank.retention_rate(candidate_solved_ids)
        gate = evaluate_two_sigma_promotion(
            incumbent_scores=incumbent_scores,
            candidate_scores=candidate_scores,
            incumbent_ppl=incumbent_ppl,
            candidate_ppl=candidate_ppl,
            golden_retention_rate=retention,
            pfrt_size_gb=pfrt_size_gb,
            pfrt_audit_passed=pfrt_audit_passed,
        )
        next_week = int(self.lineage["week_index"]) + 1
        cand_ver = f"v2.5.W{next_week}"
        action = "PROMOTED" if gate["promoted"] else "ROLLED_BACK"
        newly_banked = 0
        if gate["promoted"]:
            self.lineage["week_index"] = next_week
            self.lineage["active_version"] = cand_ver
            newly_banked = self.replay_bank.record_solved(cand_ver, candidate_solved_ids, domain=new_domain)

        record = {
            "timestamp_utc": _utc_now_iso(),
            "candidate_version": cand_ver,
            "action": action,
            "active_version_after": self.lineage["active_version"],
            "newly_banked_golden": newly_banked,
            "total_golden_bank": len(self.replay_bank.solved_ids),
            "gate": gate,
        }
        self.lineage["history"].append(record)
        self._save_lineage()
        return record


# ============================================================================
# 4. Deterministic CPU Self-Test Suite
# ============================================================================


def run_self_test() -> Dict[str, Any]:
    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="apex_weekly_rsi_test_") as td:
        orch = WeeklyRsiOrchestrator(Path(td), base_version="v2.5.W0")
        plan = orch.plan_weekly_schedule(quota_hours=30.0)
        assert plan["candidate_version"] == "v2.5.W1"
        assert 29.0 <= plan["total_planned_hours"] <= 29.6

        # Week 1: Real statistically significant improvement (+15% paired gain, zero PPL drift) -> PROMOTED
        inc_w1 = [1.0 if i < 20 else 0.0 for i in range(64)]
        cand_w1 = [1.0 if i < 30 else 0.0 for i in range(64)]
        solved_w1 = [f"prob_{i}" for i in range(30)]
        r1 = orch.finalize_week(
            incumbent_scores=inc_w1,
            candidate_scores=cand_w1,
            incumbent_ppl=13.50,
            candidate_ppl=13.42,
            candidate_solved_ids=solved_w1,
            pfrt_size_gb=1.34,
            pfrt_audit_passed=True,
        )
        assert r1["action"] == "PROMOTED" and r1["active_version_after"] == "v2.5.W1"
        assert r1["gate"]["z_score"] >= 2.0 and r1["total_golden_bank"] == 30

        # Week 2A: Noisy gain (+1/64) -> MUST ROLL BACK (fails 2-sigma)
        cand_w2_noisy = [1.0 if i < 31 else 0.0 for i in range(64)]
        r2_noisy = orch.finalize_week(
            incumbent_scores=cand_w1,
            candidate_scores=cand_w2_noisy,
            incumbent_ppl=13.42,
            candidate_ppl=13.41,
            candidate_solved_ids=[f"prob_{i}" for i in range(31)],
            pfrt_size_gb=1.34,
            pfrt_audit_passed=True,
        )
        assert r2_noisy["action"] == "ROLLED_BACK" and r2_noisy["active_version_after"] == "v2.5.W1"

        # Week 2B: Higher average score BUT forgot 2 golden problems -> MUST ROLL BACK (zero-forgetting guard!)
        cand_w2_forgot = [0.0, 0.0] + [1.0 if i < 42 else 0.0 for i in range(2, 64)]
        r2_forgot = orch.finalize_week(
            incumbent_scores=cand_w1,
            candidate_scores=cand_w2_forgot,
            incumbent_ppl=13.42,
            candidate_ppl=13.40,
            candidate_solved_ids=[f"prob_{i}" for i in range(2, 42)],
            pfrt_size_gb=1.34,
            pfrt_audit_passed=True,
        )
        assert r2_forgot["action"] == "ROLLED_BACK" and "golden_forgetting" in r2_forgot["gate"]["reason"]

        # Week 2C: Clean monotonic improvement with 100% golden retention -> PROMOTED to v2.5.W2
        cand_w2_clean = [1.0 if i < 40 else 0.0 for i in range(64)]
        r2_clean = orch.finalize_week(
            incumbent_scores=cand_w1,
            candidate_scores=cand_w2_clean,
            incumbent_ppl=13.42,
            candidate_ppl=13.45,  # +0.2% PPL (<1% cap)
            candidate_solved_ids=[f"prob_{i}" for i in range(40)],
            pfrt_size_gb=1.35,
            pfrt_audit_passed=True,
        )
        assert r2_clean["action"] == "PROMOTED" and r2_clean["active_version_after"] == "v2.5.W2"
        assert r2_clean["total_golden_bank"] == 40

    return {
        "status": "PASS",
        "planned_weekly_hours": plan["total_planned_hours"],
        "w1_promoted_z": r1["gate"]["z_score"],
        "w2_noisy_rolled_back": True,
        "w2_forgetting_blocked": True,
        "w2_clean_promoted_version": r2_clean["active_version_after"],
        "final_golden_bank_size": r2_clean["total_golden_bank"],
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="PFR-T-Apex-3B Weekly 30h RSI Orchestrator")
    parser.add_argument("--self-test", action="store_true", help="Run deterministic CPU verification suite")
    args = parser.parse_args(argv)
    if args.self_test:
        print(json.dumps(run_self_test(), indent=2))
        return 0
    parser.print_help()
    return 0


__all__ = [
    "GoldenReplayBank",
    "PromotionPolicy",
    "WeeklyRsiOrchestrator",
    "evaluate_two_sigma_promotion",
    "run_self_test",
]

if __name__ == "__main__":
    sys.exit(main())
