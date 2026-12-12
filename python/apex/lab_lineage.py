#!/usr/bin/env python3
"""Continuous AI-Lab Iteration Lineage & TRC Cloud TPU Pod Blueprint Engine.

Maintainer: l4rp7

Manages the full multi-generation evolution of PFR-T-Apex-3B across compute
tiers (`v1.0 -> v1.5 -> v2.0 -> v3.0`):
  - Persistent `lineage.json` version graph with parent SHA-256 cryptographic
    provenance, compute tier (`kaggle_v5e8 | modal_h100 | trc_pod`), hardware
    topology, and benchmark deltas vs both immediate parent and stock
    `Nanbeige/Nanbeige4.3-3B`.
  - Strict Non-Regressing Promotion Gate enforcing:
      1. Previously-Correct Retention `PCR >= 0.98`
      2. Held-out statistical significance `z_score > 2.0`
      3. Zero AA-Omniscience proxy regression (`delta >= 0.0`)
      4. Parent SHA-256 chain integrity (when parent release exists)
  - Concrete, executable iteration blueprints and JAX `FSDP+TP` sharding specs
    for TRC Cloud TPU Pods (`v5e-32`, `v6e-16`, `v6e-32`, `v6e-64`, `v5p-32`),
    validated against exact `Apex3BConfig` geometry and per-chip HBM limits.

Pure Python stdlib + NumPy (zero JAX/PyTorch/Modal dependency required on VM).
"""

from __future__ import annotations

import argparse
import dataclasses
import datetime
import hashlib
import json
import math
import os
import sys
import tempfile
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

# Ensure sibling imports work cleanly whether run as script or package module.
_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

try:
    from config import Apex3BConfig  # type: ignore
except Exception:
    try:
        from .config import Apex3BConfig  # type: ignore
    except Exception:
        @dataclasses.dataclass
        class Apex3BConfig:  # type: ignore
            arch: str = "pfrt_apex_v2"
            base_model_id: str = "Nanbeige/Nanbeige4.3-3B"
            hidden_size: int = 3072
            intermediate_size: int = 10752
            num_hidden_layers: int = 22
            num_attention_heads: int = 48
            num_key_value_heads: int = 8
            head_dim: int = 128
            vocab_size: int = 166144
            hot_vocab_size: int = 16384
            max_position_embeddings: int = 524288
            rope_theta: float = 120_000_000.0
            num_loops_base: int = 2
            max_loops: int = 16
            arloop_window: int = 4
            sccbb_n_atoms: int = 20
            atlas_dim: int = 512

            @property
            def q_dim(self) -> int:
                return self.num_attention_heads * self.head_dim

            @property
            def kv_dim(self) -> int:
                return self.num_key_value_heads * self.head_dim


# ============================================================================
# 1. Core Lineage Data Structures & Cryptographic Provenance Helpers
# ============================================================================

LINEAGE_SCHEMA_VERSION = 2

VALID_COMPUTE_TIERS = ("kaggle_v5e8", "modal_h100", "trc_pod")


class ComputeTier(str, Enum):
    """Canonical compute tiers across the PFR-T-Apex-3B lab lifecycle."""

    KAGGLE_V5E8 = "kaggle_v5e8"
    MODAL_H100 = "modal_h100"
    TRC_POD = "trc_pod"


def utc_now_iso() -> str:
    """Return an ISO-8601 UTC timestamp with second precision."""
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def compute_file_sha256(path: Union[str, Path], chunk_size: int = 1 << 20) -> str:
    """Stream-hash a binary file (e.g., `.pfrt` v2 or checkpoint manifest) with SHA-256."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def compute_manifest_sha256(manifest: Mapping[str, Any]) -> str:
    """Deterministic canonical JSON SHA-256 for checkpoint or release metadata."""
    payload = json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


@dataclasses.dataclass
class HardwareTopology:
    """Exact accelerator hardware and parallelism topology for a lineage node."""

    accelerator: str  # e.g., "TPU v5e-8", "NVIDIA H100 80GB SXM", "TPU v5e-32"
    num_chips: int
    hbm_per_chip_gb: float
    mesh_dp: int = 1
    mesh_fsdp: int = 1
    mesh_tp: int = 1
    interconnect: str = "ICI"
    wall_hours: float = 0.0
    estimated_cost_usd: float = 0.0
    billing_source: str = "free_tier"  # "kaggle_free" | "modal_free_credit" | "google_trc_grant"

    @property
    def total_hbm_gb(self) -> float:
        return round(float(self.num_chips) * float(self.hbm_per_chip_gb), 2)

    def to_dict(self) -> Dict[str, Any]:
        d = dataclasses.asdict(self)
        d["total_hbm_gb"] = self.total_hbm_gb
        return d

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "HardwareTopology":
        valid = {f.name for f in dataclasses.fields(cls)}
        filtered = {k: v for k, v in data.items() if k in valid}
        return cls(**filtered)


@dataclasses.dataclass
class BenchmarkMetrics:
    """Standardized publishable benchmark & statistical gating metrics."""

    math_500: float
    humaneval: float
    mbpp: float
    gpqa_diamond_slice: float
    aa_omniscience_proxy: float
    pcr: float  # Previously-Correct Retention in [0.0, 1.0]
    z_score: float  # Held-out delta_hat / SE_hat
    avg_active_loops: float = 2.0
    l1_cleanup_ratio: float = 0.01
    short_form_parity: float = 1.0
    throughput_tok_s_cpu: float = 0.0
    artifact_size_gb: float = 1.16

    def to_dict(self) -> Dict[str, Any]:
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "BenchmarkMetrics":
        valid = {f.name for f in dataclasses.fields(cls)}
        filtered = {k: v for k, v in data.items() if k in valid}
        return cls(**filtered)

    def delta_against(self, ref: "BenchmarkMetrics") -> Dict[str, float]:
        """Compute signed benchmark deltas (`self - ref`) across core metrics."""
        return {
            "math_500": round(self.math_500 - ref.math_500, 6),
            "humaneval": round(self.humaneval - ref.humaneval, 6),
            "mbpp": round(self.mbpp - ref.mbpp, 6),
            "gpqa_diamond_slice": round(self.gpqa_diamond_slice - ref.gpqa_diamond_slice, 6),
            "aa_omniscience_proxy": round(
                self.aa_omniscience_proxy - ref.aa_omniscience_proxy, 6
            ),
            "avg_active_loops": round(self.avg_active_loops - ref.avg_active_loops, 6),
            "short_form_parity": round(self.short_form_parity - ref.short_form_parity, 6),
        }


@dataclasses.dataclass
class PromotionGateConfig:
    """Non-Regressing Promotion Gate thresholds for continuous lab releases."""

    min_pcr: float = 0.98
    min_z_score_exclusive: float = 2.0  # Strictly z_score > 2.0
    max_aa_omniscience_regression: float = 0.0  # Zero regression allowed
    max_l1_cleanup_ratio: float = 0.05
    require_parent_sha_match: bool = True


@dataclasses.dataclass
class PromotionDecision:
    """Auditable verdict returned by the Non-Regressing Promotion Gate."""

    version: str
    parent_version: Optional[str]
    approved: bool
    gate_checks: Dict[str, bool]
    reasons: List[str]
    deltas_vs_parent: Dict[str, float]
    evaluated_at_utc: str = dataclasses.field(default_factory=utc_now_iso)

    def to_dict(self) -> Dict[str, Any]:
        return dataclasses.asdict(self)


@dataclasses.dataclass
class LineageRelease:
    """Single immutable release node in `lineage.json`."""

    version: str  # e.g., "v1.0-rc1-kaggle", "v1.0-release", "v1.5-trc-wave1"
    generation: str  # "v1.0" | "v1.5" | "v2.0" | "v3.0"
    parent_version: Optional[str]
    parent_sha256: Optional[str]
    artifact_sha256: str
    compute_tier: str  # kaggle_v5e8 | modal_h100 | trc_pod
    topology: HardwareTopology
    metrics: BenchmarkMetrics
    artifact_uri: str  # e.g., "hf://l4rp7/PFR-T-Apex-3B-v1.0/pfrt_apex_3b_v1.0.pfrt"
    atlas_profile: str = "43.5b_tfat_v2"
    stages_completed: List[str] = dataclasses.field(default_factory=list)
    deltas_vs_parent: Dict[str, float] = dataclasses.field(default_factory=dict)
    deltas_vs_stock_base: Dict[str, float] = dataclasses.field(default_factory=dict)
    promotion_gate: Dict[str, Any] = dataclasses.field(default_factory=dict)
    created_at_utc: str = dataclasses.field(default_factory=utc_now_iso)
    notes: str = ""

    def __post_init__(self) -> None:
        if self.compute_tier not in VALID_COMPUTE_TIERS:
            raise ValueError(
                f"Invalid compute_tier '{self.compute_tier}'; expected one of {VALID_COMPUTE_TIERS}"
            )
        if not self.artifact_sha256 or len(self.artifact_sha256) < 16:
            raise ValueError("artifact_sha256 must be a valid hex digest")

    def to_dict(self) -> Dict[str, Any]:
        return {
            "version": self.version,
            "generation": self.generation,
            "parent_version": self.parent_version,
            "parent_sha256": self.parent_sha256,
            "artifact_sha256": self.artifact_sha256,
            "compute_tier": self.compute_tier,
            "topology": self.topology.to_dict(),
            "metrics": self.metrics.to_dict(),
            "artifact_uri": self.artifact_uri,
            "atlas_profile": self.atlas_profile,
            "stages_completed": list(self.stages_completed),
            "deltas_vs_parent": dict(self.deltas_vs_parent),
            "deltas_vs_stock_base": dict(self.deltas_vs_stock_base),
            "promotion_gate": dict(self.promotion_gate),
            "created_at_utc": self.created_at_utc,
            "notes": self.notes,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "LineageRelease":
        return cls(
            version=str(data["version"]),
            generation=str(data["generation"]),
            parent_version=data.get("parent_version"),
            parent_sha256=data.get("parent_sha256"),
            artifact_sha256=str(data["artifact_sha256"]),
            compute_tier=str(data["compute_tier"]),
            topology=HardwareTopology.from_dict(data["topology"]),
            metrics=BenchmarkMetrics.from_dict(data["metrics"]),
            artifact_uri=str(data["artifact_uri"]),
            atlas_profile=str(data.get("atlas_profile", "43.5b_tfat_v2")),
            stages_completed=list(data.get("stages_completed", [])),
            deltas_vs_parent=dict(data.get("deltas_vs_parent", {})),
            deltas_vs_stock_base=dict(data.get("deltas_vs_stock_base", {})),
            promotion_gate=dict(data.get("promotion_gate", {})),
            created_at_utc=str(data.get("created_at_utc", utc_now_iso())),
            notes=str(data.get("notes", "")),
        )


# ============================================================================
# 2. Non-Regressing Promotion Gate
# ============================================================================


def evaluate_promotion_gate(
    candidate: LineageRelease,
    parent: Optional[LineageRelease],
    gate_cfg: Optional[PromotionGateConfig] = None,
) -> PromotionDecision:
    """Enforce strict non-regressing promotion criteria before advancing lineage.

    Required gates:
      - `pcr >= 0.98` (Previously-Correct Retention)
      - `z_score > 2.0` (strictly > 2 sigma held-out improvement)
      - `aa_omniscience_delta >= 0.0` (zero AA-Omniscience regression vs parent)
      - `l1_cleanup_ratio <= 0.05` (LoopedWSP register cleanup invariant)
      - `parent_sha256 == parent.artifact_sha256` (cryptographic chain integrity)
    """
    cfg = gate_cfg or PromotionGateConfig()
    reasons: List[str] = []
    checks: Dict[str, bool] = {}

    m = candidate.metrics

    # Finite value sanity check
    numeric_fields = (
        m.math_500,
        m.humaneval,
        m.mbpp,
        m.gpqa_diamond_slice,
        m.aa_omniscience_proxy,
        m.pcr,
        m.z_score,
        m.l1_cleanup_ratio,
    )
    finite_ok = all(math.isfinite(float(v)) for v in numeric_fields)
    checks["metrics_finite"] = finite_ok
    if not finite_ok:
        reasons.append("non_finite_metric_detected")

    # Gate 1: Previously-Correct Retention (PCR >= 0.98)
    pcr_ok = float(m.pcr) >= float(cfg.min_pcr)
    checks["pcr_ge_0.98"] = pcr_ok
    if not pcr_ok:
        reasons.append(f"pcr_below_floor ({m.pcr:.4f} < {cfg.min_pcr:.4f})")

    # Gate 2: Statistical Significance (z_score > 2.0)
    z_ok = float(m.z_score) > float(cfg.min_z_score_exclusive)
    checks["z_score_gt_2.0"] = z_ok
    if not z_ok:
        reasons.append(
            f"z_score_not_significant ({m.z_score:.4f} <= {cfg.min_z_score_exclusive:.4f})"
        )

    # Gate 3: LoopedWSP L1 register cleanup invariant
    l1_ok = float(m.l1_cleanup_ratio) <= float(cfg.max_l1_cleanup_ratio)
    checks["l1_cleanup_ok"] = l1_ok
    if not l1_ok:
        reasons.append(
            f"l1_cleanup_violation ({m.l1_cleanup_ratio:.5f} > {cfg.max_l1_cleanup_ratio:.5f})"
        )

    # Gate 4 & 5: Parent deltas (zero AA-Omniscience regression) + SHA-256 chain
    deltas: Dict[str, float] = {}
    if parent is not None:
        deltas = m.delta_against(parent.metrics)
        aa_delta = deltas["aa_omniscience_proxy"]
        aa_ok = aa_delta >= -float(cfg.max_aa_omniscience_regression)
        checks["zero_aa_omniscience_regression"] = aa_ok
        if not aa_ok:
            reasons.append(
                f"aa_omniscience_regressed (delta={aa_delta:+.6f} < -{cfg.max_aa_omniscience_regression:.6f})"
            )

        if cfg.require_parent_sha_match:
            sha_ok = candidate.parent_sha256 == parent.artifact_sha256
            checks["parent_sha256_integrity"] = sha_ok
            if not sha_ok:
                reasons.append(
                    f"parent_sha256_mismatch (candidate={candidate.parent_sha256} != parent={parent.artifact_sha256})"
                )
        else:
            checks["parent_sha256_integrity"] = True
    else:
        checks["zero_aa_omniscience_regression"] = True
        checks["parent_sha256_integrity"] = True

    approved = all(checks.values())
    if approved:
        reasons.append("all_non_regressing_gates_passed")

    return PromotionDecision(
        version=candidate.version,
        parent_version=parent.version if parent is not None else candidate.parent_version,
        approved=approved,
        gate_checks=checks,
        reasons=reasons,
        deltas_vs_parent=deltas,
    )


# ============================================================================
# 3. Persistent `lineage.json` Store (Atomic Save + Rejection Audit Log)
# ============================================================================


class LineageStore:
    """Manages the persistent `lineage.json` release graph and promotion history."""

    def __init__(
        self,
        path: Union[str, Path],
        stock_base_metrics: Optional[BenchmarkMetrics] = None,
        gate_cfg: Optional[PromotionGateConfig] = None,
    ) -> None:
        self.path = Path(path)
        self.gate_cfg = gate_cfg or PromotionGateConfig()
        self.project: str = "PFR-T-Apex-3B"
        self.maintainer_handle: str = "l4rp7"
        self.base_model_id: str = "Nanbeige/Nanbeige4.3-3B"
        self.head_version: Optional[str] = None
        self.stock_base_metrics: Optional[BenchmarkMetrics] = stock_base_metrics
        self.releases: Dict[str, LineageRelease] = {}
        self.version_order: List[str] = []
        self.rejected_candidates: List[Dict[str, Any]] = []

        if self.path.exists():
            self.load()

    def load(self) -> None:
        with open(self.path, "r", encoding="utf-8") as f:
            raw = json.load(f)
        self.project = str(raw.get("project", "PFR-T-Apex-3B"))
        self.maintainer_handle = str(raw.get("maintainer_handle", "l4rp7"))
        self.base_model_id = str(raw.get("base_model_id", "Nanbeige/Nanbeige4.3-3B"))
        self.head_version = raw.get("head_version")
        if raw.get("stock_base_metrics"):
            self.stock_base_metrics = BenchmarkMetrics.from_dict(raw["stock_base_metrics"])
        self.releases = {}
        self.version_order = []
        for item in raw.get("releases", []):
            rel = LineageRelease.from_dict(item)
            self.releases[rel.version] = rel
            self.version_order.append(rel.version)
        self.rejected_candidates = list(raw.get("rejected_candidates", []))

    def to_dict(self) -> Dict[str, Any]:
        return {
            "schema_version": LINEAGE_SCHEMA_VERSION,
            "project": self.project,
            "maintainer_handle": self.maintainer_handle,
            "base_model_id": self.base_model_id,
            "head_version": self.head_version,
            "updated_at_utc": utc_now_iso(),
            "promotion_gate_policy": dataclasses.asdict(self.gate_cfg),
            "stock_base_metrics": (
                self.stock_base_metrics.to_dict() if self.stock_base_metrics else None
            ),
            "releases": [self.releases[v].to_dict() for v in self.version_order],
            "rejected_candidates": list(self.rejected_candidates),
            "iteration_blueprints": [b.to_dict() for b in get_all_iteration_blueprints()],
        }

    def save(self) -> Path:
        """Atomically persist `lineage.json` via temporary file + `os.replace`."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = self.path.with_suffix(self.path.suffix + ".tmp")
        payload = json.dumps(self.to_dict(), indent=2, sort_keys=False) + "\n"
        with open(tmp_path, "w", encoding="utf-8") as f:
            f.write(payload)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, self.path)
        return self.path

    def register_seed_checkpoint(self, release: LineageRelease) -> LineageRelease:
        """Register an initial unpromoted checkpoint (e.g., `v1.0-rc1-kaggle`) as root."""
        if release.version in self.releases:
            raise ValueError(f"Release version '{release.version}' already exists in lineage")
        if self.stock_base_metrics is not None:
            release.deltas_vs_stock_base = release.metrics.delta_against(self.stock_base_metrics)
        release.promotion_gate = {
            "status": "seed_registered",
            "evaluated_at_utc": utc_now_iso(),
        }
        self.releases[release.version] = release
        self.version_order.append(release.version)
        if self.head_version is None:
            self.head_version = release.version
        self.save()
        return release

    def promote_release(
        self,
        candidate: LineageRelease,
        gate_cfg: Optional[PromotionGateConfig] = None,
    ) -> PromotionDecision:
        """Evaluate candidate against Non-Regressing Promotion Gate and promote iff approved."""
        if candidate.version in self.releases:
            raise ValueError(f"Release version '{candidate.version}' already exists in lineage")

        parent: Optional[LineageRelease] = None
        if candidate.parent_version is not None:
            if candidate.parent_version not in self.releases:
                raise KeyError(
                    f"Declared parent_version '{candidate.parent_version}' not found in lineage"
                )
            parent = self.releases[candidate.parent_version]

        decision = evaluate_promotion_gate(
            candidate=candidate,
            parent=parent,
            gate_cfg=gate_cfg or self.gate_cfg,
        )

        if not decision.approved:
            self.rejected_candidates.append(
                {
                    "version": candidate.version,
                    "parent_version": candidate.parent_version,
                    "compute_tier": candidate.compute_tier,
                    "artifact_sha256": candidate.artifact_sha256,
                    "decision": decision.to_dict(),
                }
            )
            self.save()
            return decision

        candidate.deltas_vs_parent = dict(decision.deltas_vs_parent)
        if self.stock_base_metrics is not None:
            candidate.deltas_vs_stock_base = candidate.metrics.delta_against(
                self.stock_base_metrics
            )
        candidate.promotion_gate = decision.to_dict()
        self.releases[candidate.version] = candidate
        self.version_order.append(candidate.version)
        self.head_version = candidate.version
        self.save()
        return decision

    def trace_ancestry(self, version: Optional[str] = None) -> List[str]:
        """Return ordered ancestry chain from root seed to `version` (default `head_version`)."""
        cur = version or self.head_version
        chain: List[str] = []
        visited = set()
        while cur is not None:
            if cur in visited or cur not in self.releases:
                break
            visited.add(cur)
            chain.append(cur)
            cur = self.releases[cur].parent_version
        chain.reverse()
        return chain


# ============================================================================
# 4. Executable Multi-Generation Lab Blueprints (`v1.0 -> v1.5 -> v2.0 -> v3.0`)
# ============================================================================


@dataclasses.dataclass(frozen=True)
class IterationBlueprint:
    """Executable architectural & compute blueprint for each PFR-T-Apex generation."""

    generation: str
    codename: str
    compute_tier: str
    recommended_topologies: Tuple[str, ...]
    token_budget_billions: Tuple[float, float]
    max_loops_k: int
    context_length: int
    atlas_profile: str
    atlas_facts_billions: float
    attention_topology: str
    post_training_stack: Tuple[str, ...]
    continual_learning_stack: Tuple[str, ...]
    quantization_format: str
    promotion_requirements: Dict[str, Any]
    summary: str

    def to_dict(self) -> Dict[str, Any]:
        return dataclasses.asdict(self)


def get_all_iteration_blueprints() -> List[IterationBlueprint]:
    """Return concrete, executable blueprints for v1.0, v1.5, v2.0, and v3.0."""
    return [
        IterationBlueprint(
            generation="v1.0",
            codename="Apex-3B-ZeroCost-Publishable",
            compute_tier=ComputeTier.MODAL_H100.value,
            recommended_topologies=("kaggle_v5e-8", "modal_h100_1x80gb"),
            token_budget_billions=(0.5, 2.0),
            max_loops_k=16,
            context_length=524_288,
            atlas_profile="43.5b_tfat_v2_ram_nvme",
            atlas_facts_billions=43.5,
            attention_topology="22x_GQA_48q_8kv_ResidualQuant_INT2_MatureV",
            post_training_stack=(
                "Stage0_Calibration_FT_LMH_Hot16K_INT6_Cold150K_INT4",
                "Stage1_Kaggle_v5e8_BITCOS_1.485bit_Graft_LPDST_ClockedODE",
                "Stage2B_Modal_H100_OPD_CoT_Recovery_arXiv_2609_26708",
                "Stage2B_TerMA_DequantFree_Ternary_Merge_arXiv_2608_24469",
                "Stage3_TaH2_AdaptiveDepth_K1_16_arXiv_2609_35748",
                "Stage3_Atlas_Triggered_Reflexive_Looping",
                "Stage3_RLVR_SymPy_Python_Sandbox",
                "Stage3_TTRL_GRPO_maj8_arXiv_2504_16084",
                "Stage3_RandomDepth_Safety_arXiv_2610_15218",
            ),
            continual_learning_stack=(
                "MIT_WSP_LoopedWSP_L1_Cleanup_arXiv_2611_09382",
                "ALTER_SoftNullSpace_ProtectedGates_arXiv_2612_16706",
                "TFIDF_PlainSGD_Sparse_Memory_arXiv_2510_15103",
                "SEAL_lite_CRLEM_v2_AntipodalRetract_arXiv_2611_17864",
            ),
            quantization_format="pfrt_v2_BITCOS_1.485bpw_with_optional_L0_L21_Q4_G256",
            promotion_requirements={
                "pcr_min": 0.98,
                "z_score_gt": 2.0,
                "aa_omniscience_regression_max": 0.0,
                "modal_hard_cap_usd": 25.00,
            },
            summary=(
                "Zero-out-of-pocket publishable release: Kaggle TPU v5e-8 9h ternary "
                "graft of Nanbeige 4.3-3B + Modal $22.72 (<$25 cap) free H100 OPD/TaH2/"
                "RLVR/WSP post-training + 43.5B .tfat-v2 Atlas."
            ),
        ),
        IterationBlueprint(
            generation="v1.5",
            codename="Apex-3B-TRC-Wave1-DeepScale",
            compute_tier=ComputeTier.TRC_POD.value,
            recommended_topologies=("v5e-32", "v6e-16"),
            token_budget_billions=(50.0, 200.0),
            max_loops_k=32,
            context_length=524_288,
            atlas_profile="nvme_100b_split_rabitq_103b",
            atlas_facts_billions=103.0,
            attention_topology="22x_GQA_48q_8kv_FSDP_TP_ResidualQuant_INT2_MatureV",
            post_training_stack=(
                "Full_22Layer_FSDP_TP_50B_200B_Continual_OPD",
                "Verified_RLVR_MultiDomain_Math_Code_FormalLean",
                "SpyRL_SelfPlay_Adversarial_Proposer_Solver",
                "TaH2_AdaptiveDepth_K1_32_Extended_Deliberation",
                "RandomDepth_Safety_Uniform_K1_32",
            ),
            continual_learning_stack=(
                "nvme_100b_103B_Split_RaBitQ_TFAT_v2_Coarse256_SuperCentroids",
                "MIT_WSP_LoopedWSP_Automated_Nightly_Repair",
                "ALTER_NullSpace_MultiSkill_Consolidation",
            ),
            quantization_format="pfrt_v2_BITCOS_1.38bpw_sparsity_annealed",
            promotion_requirements={
                "pcr_min": 0.98,
                "z_score_gt": 2.0,
                "aa_omniscience_regression_max": 0.0,
                "parent_generation": "v1.0",
            },
            summary=(
                "TRC Pod Wave 1 (v5e-32 / v6e-16): full-22-layer FSDP+TP 50B-200B "
                "continual OPD + RLVR + SpyRL self-play + nvme_100b (103B Split-RaBitQ "
                "Atlas) + TaH2 adaptive depth K=1..32."
            ),
        ),
        IterationBlueprint(
            generation="v2.0",
            codename="Apex-3B-TRC-Wave2-GDN2-CRLEMv3",
            compute_tier=ComputeTier.TRC_POD.value,
            recommended_topologies=("v6e-32", "v5p-32", "v5e-64"),
            token_budget_billions=(200.0, 500.0),
            max_loops_k=32,
            context_length=1_048_576,
            atlas_profile="nvme_100b_microfit_shard_adapters",
            atlas_facts_billions=103.0,
            attention_topology="3to1_GDN2_deltanet_tpu_Pallas_LinearAttn_16_plus_6_GQA_1M_O1",
            post_training_stack=(
                "3to1_GDN2_deltanet_tpu_Pallas_Linear_Attention_Distillation",
                "O1_Memory_1M_Token_LongContext_Curriculum",
                "TTT_E2E_and_TTT_Discover_TestTime_Weight_Adaptation",
                "RLVR_plus_SpyRL_LongHorizon_Agentic_Trajectories",
            ),
            continual_learning_stack=(
                "CRLEM_v3_DeepMLP_OmegaRule_Memory_Caching",
                "PerShard_Microfitting_shard_XXXX_mfit_bin",
                "ALTER_Protected_GDN2_State_Gates",
                "UUE_L_AntipodalRetract_ZeroDrift_Unlearning",
            ),
            quantization_format="pfrt_v3_BITCOS_GDN2_RecurrentKernel_1.42bpw",
            promotion_requirements={
                "pcr_min": 0.985,
                "z_score_gt": 2.0,
                "aa_omniscience_regression_max": 0.0,
                "o1_1m_context_verified": True,
                "parent_generation": "v1.5",
            },
            summary=(
                "TRC Pod Wave 2 architectural evolution: 3:1 GDN-2 (deltanet-tpu "
                "Pallas) linear attention for O(1) 1M-token context + CRLEM-v3 Deep "
                "MLP Omega-Rule + Memory Caching + TTT-E2E/TTT-Discover + per-shard "
                "Microfitting (shard_XXXX.mfit.bin)."
            ),
        ),
        IterationBlueprint(
            generation="v3.0",
            codename="Apex-Frontier-ClosedLoop-RSI",
            compute_tier=ComputeTier.TRC_POD.value,
            recommended_topologies=("v6e-64", "v5p-64"),
            token_budget_billions=(500.0, 1500.0),
            max_loops_k=64,
            context_length=2_097_152,
            atlas_profile="nvme_250b_hierarchical_rabitq_microfit",
            atlas_facts_billions=250.0,
            attention_topology="3to1_GDN2_Pallas_v2_plus_6_GQA_2M_O1_Adaptive_K64",
            post_training_stack=(
                "ClosedLoop_Verified_SelfPlay_RLVR_FormalMath_SystemsCode",
                "Autonomous_TTT_Discover_Hypothesis_Synthesis",
                "Continuous_NonRegressing_Lineage_Daemon",
            ),
            continual_learning_stack=(
                "SEAL_v2_SelfEditing_Weight_Rewriting_with_PCR_99",
                "CRLEM_v3_OmegaRule_250B_Shard_Fleet",
                "Automated_WSP_ALTER_ZeroRegression_CI",
            ),
            quantization_format="pfrt_v3_BITCOS_Adaptive_MixedTernary_1.35bpw",
            promotion_requirements={
                "pcr_min": 0.99,
                "z_score_gt": 2.5,
                "aa_omniscience_regression_max": 0.0,
                "parent_generation": "v2.0",
            },
            summary=(
                "TRC Pod Wave 3 autonomous continual frontier lab: closed-loop "
                "verified ternary self-improvement with 250B hierarchical RaBitQ "
                "Atlas, K=1..64 TaH2 deliberation, and automated PCR>=0.99 gating."
            ),
        ),
    ]


def get_blueprint(generation: str) -> IterationBlueprint:
    norm = generation.strip().lower()
    for bp in get_all_iteration_blueprints():
        if bp.generation.lower() == norm:
            return bp
    available = [b.generation for b in get_all_iteration_blueprints()]
    raise KeyError(f"Unknown generation '{generation}'; available: {available}")


# ============================================================================
# 5. Executable TRC Cloud TPU Pod Sharding & HBM Spec Generator
# ============================================================================

TRC_TPU_SPECS: Dict[str, Dict[str, Any]] = {
    "v5e-8": {
        "accelerator_type": "v5litepod-8",
        "num_chips": 8,
        "hbm_per_chip_gb": 16.0,
        "bf16_tflops_per_chip": 197.0,
        "interconnect": "2D ICI Torus (2x4)",
        "default_mesh": (1, 8, 1),  # (dp, fsdp, tp)
    },
    "v5e-32": {
        "accelerator_type": "v5litepod-32",
        "num_chips": 32,
        "hbm_per_chip_gb": 16.0,
        "bf16_tflops_per_chip": 197.0,
        "interconnect": "2D ICI Torus (4x8)",
        "default_mesh": (2, 8, 2),
    },
    "v5e-64": {
        "accelerator_type": "v5litepod-64",
        "num_chips": 64,
        "hbm_per_chip_gb": 16.0,
        "bf16_tflops_per_chip": 197.0,
        "interconnect": "2D ICI Torus (8x8)",
        "default_mesh": (4, 8, 2),
    },
    "v6e-16": {
        "accelerator_type": "v6e-16",
        "num_chips": 16,
        "hbm_per_chip_gb": 32.0,
        "bf16_tflops_per_chip": 918.0,
        "interconnect": "2D ICI Torus (4x4)",
        "default_mesh": (2, 4, 2),
    },
    "v6e-32": {
        "accelerator_type": "v6e-32",
        "num_chips": 32,
        "hbm_per_chip_gb": 32.0,
        "bf16_tflops_per_chip": 918.0,
        "interconnect": "2D ICI Torus (4x8)",
        "default_mesh": (2, 8, 2),
    },
    "v6e-64": {
        "accelerator_type": "v6e-64",
        "num_chips": 64,
        "hbm_per_chip_gb": 32.0,
        "bf16_tflops_per_chip": 918.0,
        "interconnect": "2D ICI Torus (8x8)",
        "default_mesh": (4, 8, 2),
    },
    "v5p-32": {
        "accelerator_type": "v5p-32",
        "num_chips": 16,  # 32 cores = 16 dual-core chips
        "hbm_per_chip_gb": 95.0,
        "bf16_tflops_per_chip": 459.0,
        "interconnect": "3D ICI Torus",
        "default_mesh": (2, 4, 2),
    },
}


def generate_trc_pod_sharding_spec(
    generation: str,
    topology_name: str,
    model_cfg: Optional[Apex3BConfig] = None,
    seq_len: int = 4096,
    per_chip_micro_batch: int = 1,
    optimizer: str = "muon_rt",
) -> Dict[str, Any]:
    """Generate an executable JAX FSDP+TP sharding spec & per-chip HBM audit for TRC Pods."""
    bp = get_blueprint(generation)
    if topology_name not in TRC_TPU_SPECS:
        raise KeyError(
            f"Unknown topology '{topology_name}'; supported: {sorted(TRC_TPU_SPECS.keys())}"
        )
    spec = TRC_TPU_SPECS[topology_name]
    cfg = model_cfg or Apex3BConfig()

    dp, fsdp, tp = spec["default_mesh"]
    num_chips = int(spec["num_chips"])
    if dp * fsdp * tp != num_chips:
        raise ValueError(f"Mesh {(dp, fsdp, tp)} product does not equal num_chips={num_chips}")

    # Verify exact GQA & 128-block hardware alignment under TP sharding
    if cfg.num_key_value_heads % tp != 0:
        raise ValueError(
            f"num_key_value_heads={cfg.num_key_value_heads} not divisible by tp={tp}"
        )
    if cfg.num_attention_heads % tp != 0:
        raise ValueError(
            f"num_attention_heads={cfg.num_attention_heads} not divisible by tp={tp}"
        )
    if (cfg.q_dim // tp) % 128 != 0 or (cfg.kv_dim // tp) % 128 != 0:
        raise ValueError(f"TP={tp} breaks 128-weight BITCOS/I2_S block alignment")
    if (cfg.intermediate_size // tp) % 128 != 0:
        raise ValueError(f"TP={tp} breaks SwiGLU intermediate_size 128-block alignment")

    # Exact parameter accounting from CONTRACT_APEX_V2.md Section 1.1
    layer_params = (
        cfg.q_dim * cfg.hidden_size
        + 2 * cfg.kv_dim * cfg.hidden_size
        + cfg.hidden_size * cfg.q_dim
        + 3 * cfg.intermediate_size * cfg.hidden_size
        + 2 * cfg.hidden_size
    )
    total_layer_params = cfg.num_hidden_layers * layer_params
    embed_and_lm_params = 2 * cfg.vocab_size * cfg.hidden_size
    adapter_params = 18_500_000
    total_params = total_layer_params + embed_and_lm_params + adapter_params

    # Sharded memory per chip across (fsdp * tp) model-parallel group
    mp_shards = float(fsdp * tp)
    gib = float(1024**3)

    # Master FP32 weights + BF16 forward copy + EMA teacher (MuonRT has ZERO momentum buffer!)
    opt_multiplier = 4.0 if optimizer == "muon_rt" else 8.0  # MuonRT EMA vs AdamW m+v
    weights_and_opt_bytes_per_chip = (
        total_params * (4.0 + 2.0 + opt_multiplier)
    ) / mp_shards

    # Rematerialized activations with gradient checkpointing across looped passes
    remat_layers = cfg.num_hidden_layers
    active_bptt_window = min(4, bp.max_loops_k)
    act_bytes_per_chip = (
        per_chip_micro_batch
        * seq_len
        * cfg.hidden_size
        * 2.0  # bf16
        * (remat_layers * 2.5 + active_bptt_window * 6.0)
    ) / float(tp)

    # GDN-2 linear attention state vs GQA KV cache (v2.0+ uses 3:1 GDN-2 linear attention)
    uses_gdn2 = generation.lower() in ("v2.0", "v3.0")
    if uses_gdn2:
        gdn_layers = 16
        gqa_layers = cfg.num_hidden_layers - gdn_layers
        # O(1) fixed recurrent matrix state [head_dim, head_dim] per head for GDN-2
        gdn_state_bytes = (
            per_chip_micro_batch
            * gdn_layers
            * (cfg.num_attention_heads // tp)
            * cfg.head_dim
            * cfg.head_dim
            * 4.0
        )
        kv_bytes = (
            per_chip_micro_batch
            * gqa_layers
            * 2.0
            * seq_len
            * (cfg.kv_dim // tp)
            * 2.0
        )
        seq_state_bytes_per_chip = gdn_state_bytes + kv_bytes
    else:
        seq_state_bytes_per_chip = (
            per_chip_micro_batch
            * cfg.num_hidden_layers
            * 2.0
            * seq_len
            * (cfg.kv_dim // tp)
            * 2.0
        )

    # XLA compiler + communication collective workspace
    xla_workspace_gb = 1.75 if spec["hbm_per_chip_gb"] <= 16.0 else 3.0

    weights_gb = weights_and_opt_bytes_per_chip / gib
    act_gb = act_bytes_per_chip / gib
    state_gb = seq_state_bytes_per_chip / gib
    total_hbm_per_chip_gb = weights_gb + act_gb + state_gb + xla_workspace_gb
    hbm_limit_gb = float(spec["hbm_per_chip_gb"])
    fits_hbm = total_hbm_per_chip_gb < (hbm_limit_gb * 0.92)

    partition_specs: Dict[str, Tuple[Optional[str], ...]] = {
        "embed_tokens.weight": ("fsdp", "tp"),
        "lm_head.weight": ("fsdp", "tp"),
        "layers.*.self_attn.q_proj.weight": ("tp", "fsdp"),
        "layers.*.self_attn.k_proj.weight": ("tp", "fsdp"),
        "layers.*.self_attn.v_proj.weight": ("tp", "fsdp"),
        "layers.*.self_attn.o_proj.weight": ("fsdp", "tp"),
        "layers.*.mlp.gate_proj.weight": ("tp", "fsdp"),
        "layers.*.mlp.up_proj.weight": ("tp", "fsdp"),
        "layers.*.mlp.down_proj.weight": ("fsdp", "tp"),
        "layers.*.lp_dst.attn_gain": (None, "fsdp"),
        "layers.*.lp_dst.mlp_gain": (None, "fsdp"),
        "tah2.gate.weight": (None, None),
        "arloop.depth_q": (None, "fsdp"),
        "clock_ode.lambda": (None,),
        "atlas.query_proj.weight": (None, "fsdp"),
        "atlas.gate_proj.weight": (None, "fsdp"),
        "atlas.out_proj.weight": ("fsdp", None),
    }
    if uses_gdn2:
        partition_specs["layers.gdn2.beta_gate.weight"] = ("tp", "fsdp")
        partition_specs["layers.gdn2.conv1d.weight"] = ("tp", None)
        partition_specs["crlem_v3.omega_mlp.w1"] = ("fsdp", "tp")
        partition_specs["crlem_v3.omega_mlp.w2"] = ("tp", "fsdp")

    global_batch_tokens = dp * per_chip_micro_batch * seq_len * 8  # with 8x grad accum
    cluster_tflops = num_chips * float(spec["bf16_tflops_per_chip"])

    launch_cmd = (
        f"gcloud compute tpus tpu-vm ssh apex-{generation.replace('.', '')}-{topology_name} "
        f"--zone=us-central2-b --worker=all --command='"
        f"PJRT_DEVICE=TPU JAX_COMPILATION_CACHE_DIR=/mnt/gcs/xla_cache "
        f"XLA_FLAGS=\"--xla_tpu_enable_async_collective_fusion=true "
        f"--xla_tpu_enable_async_collective_fusion_fuse_all_gather=true\" "
        f"python3 -m apex.trc_pod_train --generation {generation} "
        f"--mesh {dp},{fsdp},{tp} --seq-len {seq_len} --max-loops {bp.max_loops_k} "
        f"--optimizer {optimizer}'"
    )

    return {
        "generation": generation,
        "codename": bp.codename,
        "topology": topology_name,
        "accelerator_type": spec["accelerator_type"],
        "num_chips": num_chips,
        "interconnect": spec["interconnect"],
        "mesh_axes": ("dp", "fsdp", "tp"),
        "mesh_shape": (dp, fsdp, tp),
        "total_model_params": total_params,
        "uses_gdn2_pallas_linear_attention": uses_gdn2,
        "gdn2_hybrid_split": "16_GDN2_6_GQA" if uses_gdn2 else "22_GQA",
        "optimizer": optimizer,
        "seq_len": seq_len,
        "global_batch_tokens": global_batch_tokens,
        "cluster_bf16_tflops": round(cluster_tflops, 1),
        "hbm_audit_per_chip_gb": {
            "weights_and_optimizer_gb": round(weights_gb, 3),
            "remat_activations_gb": round(act_gb, 3),
            "kv_or_gdn2_state_gb": round(state_gb, 3),
            "xla_workspace_gb": round(xla_workspace_gb, 3),
            "total_estimated_gb": round(total_hbm_per_chip_gb, 3),
            "chip_hbm_limit_gb": hbm_limit_gb,
            "headroom_gb": round(hbm_limit_gb - total_hbm_per_chip_gb, 3),
            "fits_per_chip_hbm": fits_hbm,
        },
        "partition_specs": {k: list(v) for k, v in partition_specs.items()},
        "launch_command": launch_cmd,
    }


# ============================================================================
# 6. Comprehensive Pure-NumPy/Stdlib Self-Test Suite
# ============================================================================


def run_self_test() -> Dict[str, Any]:
    """Verify lineage promotion, regression blocking, SHA-256 chain & TRC sharding specs."""
    results: Dict[str, Any] = {}

    with tempfile.TemporaryDirectory(prefix="apex_lineage_test_") as tmp_dir:
        lineage_path = Path(tmp_dir) / "lineage.json"
        stock_metrics = BenchmarkMetrics(
            math_500=0.740,
            humaneval=0.780,
            mbpp=0.760,
            gpqa_diamond_slice=0.410,
            aa_omniscience_proxy=0.620,
            pcr=1.000,
            z_score=0.0,
            avg_active_loops=2.0,
            l1_cleanup_ratio=0.0,
            short_form_parity=1.0,
            artifact_size_gb=8.38,
        )

        store = LineageStore(lineage_path, stock_base_metrics=stock_metrics)

        # 1. Register Kaggle TPU v5e-8 seed checkpoint (`v1.0-rc1-kaggle`)
        rc1_sha = compute_manifest_sha256({"version": "v1.0-rc1-kaggle", "stage": "stage1"})
        rc1 = LineageRelease(
            version="v1.0-rc1-kaggle",
            generation="v1.0",
            parent_version=None,
            parent_sha256=None,
            artifact_sha256=rc1_sha,
            compute_tier=ComputeTier.KAGGLE_V5E8.value,
            topology=HardwareTopology(
                accelerator="TPU v5e-8",
                num_chips=8,
                hbm_per_chip_gb=16.0,
                mesh_dp=1,
                mesh_fsdp=8,
                mesh_tp=1,
                interconnect="2D ICI Torus (2x4)",
                wall_hours=8.7,
                estimated_cost_usd=0.0,
                billing_source="kaggle_free",
            ),
            metrics=BenchmarkMetrics(
                math_500=0.728,
                humaneval=0.771,
                mbpp=0.752,
                gpqa_diamond_slice=0.402,
                aa_omniscience_proxy=0.635,
                pcr=0.985,
                z_score=2.40,
                avg_active_loops=2.1,
                l1_cleanup_ratio=0.012,
                short_form_parity=0.991,
                artifact_size_gb=1.16,
            ),
            artifact_uri="hf://l4rp7/PFR-T-Apex-3B-v1.0-rc1/pfrt_apex_3b_rc1.pfrt",
            stages_completed=["stage0_calib", "stage1_bitcos_graft", "atlas_43.5b_compile"],
        )
        store.register_seed_checkpoint(rc1)
        assert store.head_version == "v1.0-rc1-kaggle"

        # 2. Verify regression rejection #1: PCR < 0.98 MUST BE BLOCKED!
        bad_pcr = LineageRelease(
            version="v1.0-bad-pcr",
            generation="v1.0",
            parent_version="v1.0-rc1-kaggle",
            parent_sha256=rc1_sha,
            artifact_sha256=compute_manifest_sha256({"version": "v1.0-bad-pcr"}),
            compute_tier=ComputeTier.MODAL_H100.value,
            topology=HardwareTopology(
                accelerator="NVIDIA H100 80GB SXM",
                num_chips=1,
                hbm_per_chip_gb=80.0,
                wall_hours=5.75,
                estimated_cost_usd=22.71,
                billing_source="modal_free_credit",
            ),
            metrics=BenchmarkMetrics(
                math_500=0.790,
                humaneval=0.810,
                mbpp=0.785,
                gpqa_diamond_slice=0.450,
                aa_omniscience_proxy=0.680,
                pcr=0.942,  # < 0.98 VIOLATION
                z_score=3.40,
                avg_active_loops=4.2,
                l1_cleanup_ratio=0.018,
            ),
            artifact_uri="hf://l4rp7/PFR-T-Apex-3B-v1.0/bad_pcr.pfrt",
        )
        dec_bad_pcr = store.promote_release(bad_pcr)
        assert not dec_bad_pcr.approved, "Expected PCR < 0.98 candidate to be rejected!"
        assert not dec_bad_pcr.gate_checks["pcr_ge_0.98"]
        assert store.head_version == "v1.0-rc1-kaggle"

        # 3. Verify regression rejection #2: z_score <= 2.0 MUST BE BLOCKED!
        bad_z = dataclasses.replace(
            bad_pcr,
            version="v1.0-bad-z",
            artifact_sha256=compute_manifest_sha256({"version": "v1.0-bad-z"}),
            metrics=dataclasses.replace(bad_pcr.metrics, pcr=0.991, z_score=1.85),
        )
        dec_bad_z = store.promote_release(bad_z)
        assert not dec_bad_z.approved, "Expected z_score <= 2.0 candidate to be rejected!"
        assert not dec_bad_z.gate_checks["z_score_gt_2.0"]

        # 4. Verify regression rejection #3: AA-Omniscience regression MUST BE BLOCKED!
        bad_aa = dataclasses.replace(
            bad_pcr,
            version="v1.0-bad-aa",
            artifact_sha256=compute_manifest_sha256({"version": "v1.0-bad-aa"}),
            metrics=dataclasses.replace(
                bad_pcr.metrics, pcr=0.992, z_score=3.10, aa_omniscience_proxy=0.610
            ),
        )
        dec_bad_aa = store.promote_release(bad_aa)
        assert not dec_bad_aa.approved, "Expected AA-Omniscience regression to be rejected!"
        assert not dec_bad_aa.gate_checks["zero_aa_omniscience_regression"]

        # 5. Verify regression rejection #4: Parent SHA-256 tamper MUST BE BLOCKED!
        bad_sha = dataclasses.replace(
            bad_pcr,
            version="v1.0-bad-sha",
            parent_sha256="0" * 64,
            artifact_sha256=compute_manifest_sha256({"version": "v1.0-bad-sha"}),
            metrics=dataclasses.replace(bad_pcr.metrics, pcr=0.993, z_score=3.20),
        )
        dec_bad_sha = store.promote_release(bad_sha)
        assert not dec_bad_sha.approved, "Expected parent SHA-256 mismatch to be rejected!"
        assert not dec_bad_sha.gate_checks["parent_sha256_integrity"]

        # 6. Valid promotion: `v1.0-rc1-kaggle` -> `v1.0-release` (Modal H100)
        rel_sha = compute_manifest_sha256({"version": "v1.0-release", "parent": rc1_sha})
        v1_release = LineageRelease(
            version="v1.0-release",
            generation="v1.0",
            parent_version="v1.0-rc1-kaggle",
            parent_sha256=rc1_sha,
            artifact_sha256=rel_sha,
            compute_tier=ComputeTier.MODAL_H100.value,
            topology=HardwareTopology(
                accelerator="NVIDIA H100 80GB SXM",
                num_chips=1,
                hbm_per_chip_gb=80.0,
                mesh_dp=1,
                mesh_fsdp=1,
                mesh_tp=1,
                interconnect="SXM5 NVLink",
                wall_hours=5.75,
                estimated_cost_usd=22.71,
                billing_source="modal_free_credit",
            ),
            metrics=BenchmarkMetrics(
                math_500=0.794,
                humaneval=0.816,
                mbpp=0.792,
                gpqa_diamond_slice=0.456,
                aa_omniscience_proxy=0.712,
                pcr=0.988,
                z_score=3.65,
                avg_active_loops=4.4,
                l1_cleanup_ratio=0.015,
                short_form_parity=0.995,
                artifact_size_gb=1.16,
            ),
            artifact_uri="hf://l4rp7/PFR-T-Apex-3B-v1.0/pfrt_apex_3b_v1.0.pfrt",
            stages_completed=[
                "phase2a_opd_terma",
                "phase2b_tah2_rlvr_ttrl_safety",
                "phase2c_wsp_alter_bitcos_bench",
            ],
        )
        dec_v1 = store.promote_release(v1_release)
        assert dec_v1.approved, f"Expected v1.0-release to pass promotion gate: {dec_v1.reasons}"
        assert store.head_version == "v1.0-release"

        # 7. Reload persisted `lineage.json` and check ancestry & rejection log
        reloaded = LineageStore(lineage_path)
        assert reloaded.head_version == "v1.0-release"
        assert reloaded.trace_ancestry() == ["v1.0-rc1-kaggle", "v1.0-release"]
        assert len(reloaded.rejected_candidates) == 4
        assert reloaded.releases["v1.0-release"].deltas_vs_parent["math_500"] > 0.0
        assert reloaded.releases["v1.0-release"].deltas_vs_parent["aa_omniscience_proxy"] > 0.0

        # 8. Verify TRC Cloud TPU Pod sharding specs across v1.5, v2.0, v3.0
        sharding_audits: Dict[str, Any] = {}
        for gen, topo in (
            ("v1.0", "v5e-8"),
            ("v1.5", "v5e-32"),
            ("v1.5", "v6e-16"),
            ("v2.0", "v6e-32"),
            ("v3.0", "v6e-64"),
        ):
            sh = generate_trc_pod_sharding_spec(gen, topo)
            assert sh["hbm_audit_per_chip_gb"]["fits_per_chip_hbm"], (
                f"HBM overflow for {gen} on {topo}: {sh['hbm_audit_per_chip_gb']}"
            )
            sharding_audits[f"{gen}@{topo}"] = {
                "mesh": sh["mesh_shape"],
                "hbm_gb": sh["hbm_audit_per_chip_gb"]["total_estimated_gb"],
                "limit_gb": sh["hbm_audit_per_chip_gb"]["chip_hbm_limit_gb"],
                "gdn2": sh["uses_gdn2_pallas_linear_attention"],
            }

        results = {
            "status": "PASS",
            "ancestry": reloaded.trace_ancestry(),
            "head_version": reloaded.head_version,
            "rejected_regression_tests_passed": {
                "pcr_lt_0.98_blocked": not dec_bad_pcr.approved,
                "z_le_2.0_blocked": not dec_bad_z.approved,
                "aa_omniscience_regression_blocked": not dec_bad_aa.approved,
                "parent_sha256_mismatch_blocked": not dec_bad_sha.approved,
            },
            "v1_0_release_deltas_vs_parent": reloaded.releases["v1.0-release"].deltas_vs_parent,
            "blueprints_count": len(get_all_iteration_blueprints()),
            "trc_sharding_audits": sharding_audits,
        }

    return results


# ============================================================================
# 7. CLI Entrypoint
# ============================================================================


def _build_cli() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="PFR-T-Apex-3B Continuous AI-Lab Iteration Lineage & TRC Sharding Engine"
    )
    p.add_argument(
        "--self-test",
        action="store_true",
        help="Run full promotion-gate, regression-blocking, and TRC pod sharding self-tests.",
    )
    p.add_argument(
        "--print-blueprints",
        action="store_true",
        help="Print v1.0 -> v1.5 -> v2.0 -> v3.0 iteration blueprints as JSON.",
    )
    p.add_argument(
        "--sharding-spec",
        type=str,
        default=None,
        help="Generation for TRC sharding spec (e.g. v1.5, v2.0, v3.0).",
    )
    p.add_argument(
        "--topology",
        type=str,
        default="v5e-32",
        help="Target TPU topology (v5e-8, v5e-32, v6e-16, v6e-32, v6e-64, v5p-32).",
    )
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _build_cli().parse_args(argv)
    if args.self_test:
        out = run_self_test()
        print(json.dumps(out, indent=2))
        return 0
    if args.print_blueprints:
        print(json.dumps([b.to_dict() for b in get_all_iteration_blueprints()], indent=2))
        return 0
    if args.sharding_spec:
        spec = generate_trc_pod_sharding_spec(args.sharding_spec, args.topology)
        print(json.dumps(spec, indent=2))
        return 0
    # Default: run self-test
    out = run_self_test()
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
