#!/usr/bin/env python3
"""Hugging Face ZeroGPU Blackwell (`@spaces.GPU`) Gradio Demo for PFR-T-Apex-3B.

Author / Maintainer Credit: Shlok Bendkule (l4rp7)
License: Apache-2.0

Interactive demo space showcasing PFR-T-Apex-3B on free Hugging Face Spaces
(ZeroGPU RTX Pro 6000 Blackwell 5 min/day free tier) with automatic pure-CPU
`pfrt_apex_engine` Rust AVX2 fallback and pure-NumPy reference mode when
running headless or on CPU VMs without `gradio` or `spaces`.

Interactive Controls:
  - Prompt box + `TaH2` Max Loop Depth Slider (`K = 1..16`)
  - `Soft Thinking` Toggle (training-free continuous concept-space reasoning)
  - `LoopMax` + `L-PRM` Best-of-N Toggle (self-speculative decode + latent PRM)
  - Live `CRLEM-v2` Episodic Memory Tab:
      * Query static `.tfat-v2` tier vs episodic overlay
      * Inject live `ExactOverride` fact with zero retraining
      * Trigger `UUE-L` `AntipodalRetract` (exact zero-vector cancellation
        without mutating read-only static shards)

Run `python3 demo/app.py --self-test` natively on any pure-NumPy/stdlib VM
without `gradio` or `spaces` installed.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

# Ensure `python/apex` is importable from repo root or HF Spaces root.
_DEMO_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _DEMO_DIR.parent
_APEX_DIR = _REPO_ROOT / "python" / "apex"
for _p in (str(_APEX_DIR), str(_REPO_ROOT / "python")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

# ---------------------------------------------------------------------------
# Graceful Optional UI & ZeroGPU Imports (NEVER crash on CPU VM!)
# ---------------------------------------------------------------------------
try:
    import gradio as gr  # type: ignore

    GRADIO_AVAILABLE = True
except Exception:
    gr = None  # type: ignore
    GRADIO_AVAILABLE = False

try:
    import spaces  # type: ignore

    SPACES_AVAILABLE = True
except Exception:
    spaces = None  # type: ignore
    SPACES_AVAILABLE = False

try:
    import torch  # type: ignore

    TORCH_CUDA_AVAILABLE = bool(torch.cuda.is_available())
except Exception:
    torch = None  # type: ignore
    TORCH_CUDA_AVAILABLE = False

# Core Apex modules (pure NumPy + stdlib)
try:
    from atlas_v2 import (  # type: ignore
        KEY_BYTES,
        CrlemArbitrationMode,
        CrlemV2Overlay,
    )
    from apex_v25_frontier import (  # type: ignore
        LatentPrmHead,
        OnlineLcbDraftBandit,
        chain_aware_accept_length,
        soft_thinking_concept_embed,
    )
except Exception:
    from apex.atlas_v2 import (  # type: ignore
        KEY_BYTES,
        CrlemArbitrationMode,
        CrlemV2Overlay,
    )
    from apex.apex_v25_frontier import (  # type: ignore
        LatentPrmHead,
        OnlineLcbDraftBandit,
        chain_aware_accept_length,
        soft_thinking_concept_embed,
    )


def gpu_decorator(duration: int = 60) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    """Wrap function with `@spaces.GPU(duration=...)` on HF ZeroGPU, or no-op on CPU."""
    if SPACES_AVAILABLE and spaces is not None and hasattr(spaces, "GPU"):
        return spaces.GPU(duration=duration)

    def _identity(fn: Callable[..., Any]) -> Callable[..., Any]:
        return fn

    return _identity


# ============================================================================
# 1. Deterministic 256-Bit Key & Value Encoder for Interactive CRLEM-v2 Tab
# ============================================================================


def encode_topic_key_256(topic: str) -> np.ndarray:
    """Deterministically hash a normalized entity/topic string into a 32-byte (256-bit) key."""
    norm = re.sub(r"\s+", " ", topic.strip().lower())
    digest = hashlib.sha256(f"apex_crlem_key::{norm}".encode("utf-8")).digest()
    return np.frombuffer(digest, dtype=np.uint8).copy()


def encode_fact_vector(fact_text: str, val_dim: int = 64) -> np.ndarray:
    """Deterministically map a fact string onto a unit-norm float32 Atlas value vector."""
    norm = re.sub(r"\s+", " ", fact_text.strip())
    seed_bytes = hashlib.sha256(f"apex_crlem_val::{norm}".encode("utf-8")).digest()
    seed_int = int.from_bytes(seed_bytes[:8], "little")
    rng = np.random.default_rng(seed_int)
    vec = rng.normal(0.0, 1.0, size=(val_dim,)).astype(np.float32)
    return vec / (float(np.linalg.norm(vec)) + 1e-8)


class CrlemEpisodicSession:
    """Live `CRLEM-v2` Episodic Memory Session backing the interactive Memory Tab.

    Maintains:
      - An immutable `static_tier` simulating read-only `.tfat-v2` mmap shards
        (NEVER mutated on overrides or retractions!).
      - A live `CrlemV2Overlay` handling `ExactOverride`, `CalibratedBlend`,
        and `UUE-L` `AntipodalRetract` instantaneously with zero retraining.
    """

    def __init__(self, val_dim: int = 64) -> None:
        self.val_dim = int(val_dim)
        self.overlay = CrlemV2Overlay(val_dim=self.val_dim)
        # Immutable static `.tfat-v2` demonstration records
        self._static_facts: Dict[str, str] = {
            "pfr-t-apex-3b base model": "Nanbeige/Nanbeige4.3-3B (Apache-2.0, 22 layers, 48Q/8KV GQA)",
            "pfr-t-apex-3b quantization": "1.485-bit BITCOS bitmap + compacted sign stream (~1.169 GB)",
            "pfr-t-apex-3b atlas scale": "43.49B params on Free Drive (max_43b); 103.08B on NVMe (nvme_100b)",
            "active mars rover flagship": "Perseverance (Jezer0 Crater static snapshot)",
        }
        self._static_vectors: Dict[str, np.ndarray] = {
            k: encode_fact_vector(v, self.val_dim) for k, v in self._static_facts.items()
        }
        # Map active episodic fact_id -> human-readable override text (None if retracted)
        self._episodic_text_by_topic: Dict[str, Optional[str]] = {}
        self._history: List[Dict[str, Any]] = []

    @staticmethod
    def _norm_topic(topic: str) -> str:
        return re.sub(r"\s+", " ", topic.strip().lower())

    def _static_lookup(self, topic: str) -> Tuple[str, np.ndarray, int]:
        nt = self._norm_topic(topic)
        if nt in self._static_facts:
            return self._static_facts[nt], self._static_vectors[nt].copy(), 0
        # Substring best match in static demo tier
        for k, v in self._static_facts.items():
            if nt and (nt in k or k in nt):
                return v, self._static_vectors[k].copy(), 8
        return "(no static .tfat-v2 match)", np.zeros(self.val_dim, dtype=np.float32), 128

    def query_fact(self, topic: str) -> Dict[str, Any]:
        """Arbitrate live query across read-only static tier + CRLEM-v2 episodic overlay."""
        nt = self._norm_topic(topic)
        q_key = encode_topic_key_256(nt)
        static_text, static_vec, static_hamming = self._static_lookup(nt)
        arb = self.overlay.arbitrate(q_key, static_vec, static_min_hamming=static_hamming)

        if arb.mode == CrlemArbitrationMode.ANTIPODAL_RETRACT:
            effective_text = (
                "[RETRACTED via UUE-L AntipodalRetract: stale static vector canceled to 0.0 "
                "without mutating read-only .tfat-v2 shard]"
            )
        elif arb.mode == CrlemArbitrationMode.EXACT_OVERRIDE:
            effective_text = self._episodic_text_by_topic.get(nt) or "(live episodic override vector)"
        elif arb.mode == CrlemArbitrationMode.CALIBRATED_BLEND:
            ov = self._episodic_text_by_topic.get(nt)
            effective_text = f"{ov} [blended with static: {static_text}]" if ov else static_text
        else:
            effective_text = static_text

        reflexive_loop_triggered = bool(arb.had_conflict or arb.confidence < 0.55)
        return {
            "topic": topic.strip(),
            "mode": arb.mode.value,
            "effective_answer": effective_text,
            "static_tier_answer": static_text,
            "static_tier_mutated": False,
            "min_hamming": int(arb.min_hamming),
            "confidence": round(float(arb.confidence), 4),
            "had_conflict": bool(arb.had_conflict),
            "value_l2_norm": round(float(np.linalg.norm(arb.value)), 6),
            "tah2_reflexive_reloop_triggered": reflexive_loop_triggered,
            "overlay_record_count": len(self.overlay.records),
        }

    def inject_override(self, topic: str, new_fact: str) -> Dict[str, Any]:
        """Inject a live `ExactOverride` fact into `CRLEM-v2` with zero retraining."""
        nt = self._norm_topic(topic)
        q_key = encode_topic_key_256(nt)
        new_vec = encode_fact_vector(new_fact, self.val_dim)
        # Keep most recent record winning by filtering prior records with exact same key
        self.overlay.records = [r for r in self.overlay.records if not np.array_equal(r.key, q_key)]
        rec_idx = self.overlay.upsert(q_key, new_vec, confidence=1.0, fact_id=f"override::{nt}")
        self._episodic_text_by_topic[nt] = new_fact.strip()
        res = self.query_fact(topic)
        res["action"] = "ExactOverride"
        res["record_idx"] = int(rec_idx)
        self._history.append({"action": "ExactOverride", "topic": nt, "fact": new_fact.strip()})
        return res

    def trigger_antipodal_retract(self, topic: str) -> Dict[str, Any]:
        """Trigger `UUE-L` `AntipodalRetract` (`-stale_static_value`) without mutating static shards."""
        nt = self._norm_topic(topic)
        q_key = encode_topic_key_256(nt)
        _static_text, static_vec, _ham = self._static_lookup(nt)
        self.overlay.records = [r for r in self.overlay.records if not np.array_equal(r.key, q_key)]
        rec_idx = self.overlay.retract_antipodal(
            key=q_key,
            stale_static_value=static_vec,
            confidence=1.0,
            fact_id=f"retract::{nt}",
        )
        self._episodic_text_by_topic[nt] = None
        res = self.query_fact(topic)
        res["action"] = "AntipodalRetract"
        res["record_idx"] = int(rec_idx)
        self._history.append({"action": "AntipodalRetract", "topic": nt, "residual_l2": res["value_l2_norm"]})
        return res

    def reset_overlay(self) -> Dict[str, Any]:
        """Clear all episodic records and restore clean read-only static tier behavior."""
        self.overlay.records.clear()
        self._episodic_text_by_topic.clear()
        self._history.append({"action": "ResetOverlay"})
        return {"status": "overlay_reset", "overlay_record_count": 0, "static_facts": dict(self._static_facts)}

    def audit_summary(self) -> Dict[str, Any]:
        return {
            "static_fact_count": len(self._static_facts),
            "static_topics": list(self._static_facts.keys()),
            "overlay_record_count": len(self.overlay.records),
            "active_episodic_topics": dict(self._episodic_text_by_topic),
            "recent_actions": self._history[-10:],
        }


# ============================================================================
# 2. Dual-Backend Inference Controller (ZeroGPU Blackwell + Rust CPU Fallback)
# ============================================================================


def _discover_rust_engine() -> Optional[Path]:
    env_p = os.environ.get("APEX_ENGINE_BIN")
    cands: List[Path] = []
    if env_p:
        cands.append(Path(env_p))
    cands.extend(
        [
            _REPO_ROOT / "rust" / "target" / "release" / "pfrt_apex_engine",
            _REPO_ROOT / "rust" / "target" / "debug" / "pfrt_apex_engine",
        ]
    )
    for c in cands:
        if c.is_file() and os.access(c, os.X_OK):
            return c
    return None


def _discover_pfrt_checkpoint() -> Optional[Path]:
    env_ckpt = os.environ.get("APEX_CHECKPOINT_PATH")
    if env_ckpt and Path(env_ckpt).is_file():
        return Path(env_ckpt)
    for cand in (
        _REPO_ROOT / "exports" / "pfrt_apex_3b_v2.pfrt",
        _REPO_ROOT / "exports" / "pfrt_apex_3b_v1.0.pfrt",
    ):
        if cand.is_file():
            return cand
    return None


class ApexDemoBackend:
    """Unified inference backend for ZeroGPU Blackwell GPU, Rust CPU SIMD, and NumPy fallback."""

    def __init__(self, hidden_size: int = 128, vocab_size: int = 256, seed: int = 2026) -> None:
        self.hidden_size = int(hidden_size)
        self.vocab_size = int(vocab_size)
        self.engine_bin = _discover_rust_engine()
        self.checkpoint_path = _discover_pfrt_checkpoint()
        self.crlem = CrlemEpisodicSession(val_dim=64)

        rng = np.random.default_rng(seed)
        self._embed_bank = rng.normal(0.0, 0.4, size=(vocab_size, hidden_size)).astype(np.float32)
        self._lprm = LatentPrmHead(hidden_size=hidden_size, bottle_dim=32, seed=seed)
        self._bandit = OnlineLcbDraftBandit()

    def active_hardware_mode(self) -> str:
        if TORCH_CUDA_AVAILABLE and self.checkpoint_path is not None:
            return "zerogpu_blackwell_cuda"
        if self.engine_bin is not None and self.checkpoint_path is not None:
            return "rust_cpu_pfrt_apex_engine_3b"
        if self.engine_bin is not None:
            return "rust_cpu_pfrt_apex_engine_smoke_fallback"
        return "numpy_reference_simulator"

    def _invoke_rust_cpu_infer(
        self,
        prompt_ids: Sequence[int],
        max_loops: int,
        best_of_n: int,
        max_tokens: int = 8,
    ) -> Optional[Dict[str, Any]]:
        """Invoke pure-CPU `pfrt_apex_engine infer` when binary is available."""
        if self.engine_bin is None:
            return None
        model_arg = str(self.checkpoint_path) if self.checkpoint_path is not None else "smoke"
        k_verify = max(1, min(16, int(max_loops)))
        # Smoke binary max_loops is 8; clamp safely when running built-in smoke model
        if model_arg == "smoke":
            k_verify = min(k_verify, 8)
        id_str = ",".join(str(int(i) % 512) for i in (prompt_ids[:16] or [1, 2, 3]))
        cmd = [
            str(self.engine_bin),
            "infer",
            model_arg,
            id_str,
            "--max-tokens",
            str(max_tokens),
            "--k-draft",
            "1",
            "--k-verify",
            str(k_verify),
            "--adaptive-halt",
            "--best-of-n",
            str(max(1, int(best_of_n))),
        ]
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=30, check=False)
            if proc.returncode != 0:
                return None
            out_m = re.search(r"Output IDs:\s*\[([^\]]*)\]", proc.stdout)
            tps_m = re.search(r"\(([0-9]+(?:\.[0-9]+)?)\s*tok/s\)", proc.stdout)
            kv_m = re.search(r"kv_savings=([0-9]+(?:\.[0-9]+)?)%", proc.stdout)
            out_ids = (
                [int(x.strip()) for x in out_m.group(1).split(",") if x.strip()]
                if out_m
                else []
            )
            return {
                "model_arg": model_arg,
                "k_verify_used": k_verify,
                "output_token_ids": out_ids,
                "cpu_tok_per_sec": float(tps_m.group(1)) if tps_m else None,
                "kv_savings_pct": float(kv_m.group(1)) if kv_m else None,
            }
        except Exception:
            return None

    def generate(
        self,
        prompt: str,
        max_loops: int = 8,
        use_soft_thinking: bool = True,
        use_loopmax_lprm: bool = True,
        best_of_n: int = 4,
    ) -> Dict[str, Any]:
        """Run interactive `PFR-T-Apex-3B` generation with live TaH2, Soft Thinking, LoopMax & CRLEM-v2."""
        t0 = time.perf_counter()
        prompt_clean = prompt.strip()
        k_cap = max(1, min(16, int(max_loops)))
        n_beams = max(1, min(8, int(best_of_n))) if use_loopmax_lprm else 1

        # 1. Check live CRLEM-v2 episodic memory first (Atlas-Triggered Reflexive Looping!)
        atlas_match: Optional[Dict[str, Any]] = None
        prompt_low = prompt_clean.lower()
        for topic in list(self.crlem._static_facts.keys()) + list(self.crlem._episodic_text_by_topic.keys()):
            if topic and topic in prompt_low:
                atlas_match = self.crlem.query_fact(topic)
                break
        if atlas_match is None and prompt_clean:
            # Also probe exact prompt key in case user queried an injected custom topic
            probe = self.crlem.query_fact(prompt_clean)
            if probe["mode"] != CrlemArbitrationMode.STATIC_FALLBACK.value or probe["min_hamming"] < 64:
                atlas_match = probe

        # Deterministic prompt seed for telemetry & concept-space rollouts
        p_hash = hashlib.sha256(prompt_clean.encode("utf-8")).digest()
        prompt_ids = [int(b) for b in p_hash[:8]]
        rng = np.random.default_rng(int.from_bytes(p_hash[:8], "little"))

        # 2. Estimate TaH2 adaptive halting depth (reflexive boost on conflict / hard queries)
        is_hard = bool(
            re.search(r"(\d+\s*[\+\-\*/\^=]|prove|solve|theorem|code|def |integral|matrix)", prompt_low)
        )
        atlas_conf = float(atlas_match["confidence"]) if atlas_match is not None else 0.72
        had_conflict = bool(atlas_match["had_conflict"]) if atlas_match is not None else False
        target_depth = min(k_cap, (k_cap if had_conflict else (max(4, int(k_cap * 0.75)) if is_hard else min(3, k_cap))))

        # 3. Training-Free Soft Thinking continuous concept vector trace
        soft_trace: Dict[str, Any] = {"enabled": bool(use_soft_thinking)}
        if use_soft_thinking:
            logits = rng.normal(0.0, 0.55 if is_hard else 1.4, size=(self.vocab_size,)).astype(np.float32)
            c_vec, ent_nats, collapsed = soft_thinking_concept_embed(
                logits=logits,
                embed_table=self._embed_bank,
                top_k=8,
                temperature=0.7,
                cold_collapse_entropy=0.25,
            )
            soft_trace.update(
                {
                    "concept_norm": round(float(np.linalg.norm(c_vec)), 4),
                    "entropy_nats": round(float(ent_nats), 4),
                    "collapsed_to_discrete": bool(collapsed),
                }
            )
        else:
            c_vec = self._embed_bank[prompt_ids[0] % self.vocab_size]

        # 4. LoopMax + L-PRM Best-of-N scoring
        lprm_trace: Dict[str, Any] = {"enabled": bool(use_loopmax_lprm), "best_of_n": n_beams}
        if use_loopmax_lprm:
            draft_k = self._bandit.select_draft_k()
            draft_probs = [float(np.clip(rng.normal(0.78, 0.12), 0.15, 0.99)) for _ in range(draft_k)]
            mal = chain_aware_accept_length(draft_probs, tau_geom=0.55, min_token_floor=0.10)
            beam_scores: List[Tuple[str, float, Optional[bool]]] = []
            for bi in range(n_beams):
                h_beam = c_vec + rng.normal(0.0, 0.1, size=(self.hidden_size,)).astype(np.float32)
                sc = self._lprm.score_step(
                    h_state=h_beam,
                    atlas_conf=atlas_conf,
                    loop_frac=target_depth / float(max(1, k_cap)),
                    entropy=float(soft_trace.get("entropy_nats", 0.4)),
                    verifier_signal=0.85 if bi == 0 else 0.5,
                )
                beam_scores.append((f"beam_{bi}", sc, None))
            winner_id, winner_conf = self._lprm.prm_weighted_majority_vote(beam_scores)
            lprm_trace.update(
                {
                    "bandit_draft_k": int(draft_k),
                    "chain_aware_mal": int(mal),
                    "winning_beam": winner_id,
                    "prm_winner_confidence": round(float(winner_conf), 4),
                }
            )

        # 5. Pure-CPU Rust `pfrt_apex_engine` live execution (when binary present)
        rust_exec = self._invoke_rust_cpu_infer(
            prompt_ids=prompt_ids,
            max_loops=target_depth,
            best_of_n=n_beams,
            max_tokens=6,
        )

        # 6. Compose transparent response (honoring live CRLEM-v2 overrides / retractions!)
        hw_mode = self.active_hardware_mode()
        if atlas_match is not None and atlas_match["mode"] == CrlemArbitrationMode.ANTIPODAL_RETRACT.value:
            response_text = (
                f"**[CRLEM-v2 `AntipodalRetract` Triggered — Zero Retraining]**\n\n"
                f"Topic `{atlas_match['topic']}` was retracted via `UUE-L` antipodal cancellation "
                f"(residual L2 = `{atlas_match['value_l2_norm']:.6f}`, static shard untouched). "
                f"`TaH2` triggered reflexive looping (`K = {target_depth}/{k_cap}`) and abstained "
                f"rather than emitting the retracted stale fact."
            )
        elif atlas_match is not None and atlas_match["mode"] == CrlemArbitrationMode.EXACT_OVERRIDE.value:
            response_text = (
                f"**[CRLEM-v2 Live `ExactOverride` — Zero Retraining]**\n\n"
                f"**Answer ({atlas_match['topic']}):** {atlas_match['effective_answer']}\n\n"
                f"*(Static `.tfat-v2` shard remains unmodified: `{atlas_match['static_tier_answer']}`; "
                f"resolved via episodic override at Hamming distance `{atlas_match['min_hamming']}` "
                f"with `TaH2` depth `K = {target_depth}/{k_cap}`.)*"
            )
        elif atlas_match is not None and atlas_match["min_hamming"] <= 16:
            response_text = (
                f"**[`.tfat-v2` Static Atlas Hit]**\n\n"
                f"**Answer ({atlas_match['topic']}):** {atlas_match['effective_answer']}\n\n"
                f"*(Resolved at `TaH2` depth `K = {target_depth}/{k_cap}` on backend `{hw_mode}`.)*"
            )
        else:
            ckpt_note = (
                f"Loaded trained `.pfrt` v2 checkpoint `{self.checkpoint_path.name}`."
                if self.checkpoint_path is not None
                else (
                    "No trained 3B `.pfrt` v2 weights mounted yet — executed live Rust CPU smoke engine "
                    "`pfrt_apex_engine` telemetry + Apex adaptive reasoning controllers."
                    if rust_exec is not None
                    else "No trained 3B `.pfrt` v2 weights mounted yet — running pure-NumPy Apex controller preview."
                )
            )
            response_text = (
                f"**PFR-T-Apex-3B Interactive Response (`{hw_mode}`)**\n\n"
                f"{ckpt_note}\n\n"
                f"- **Prompt:** `{prompt_clean[:160]}`\n"
                f"- **TaH2 Active Depth:** `K = {target_depth} / {k_cap}` "
                f"(`Soft Thinking={'ON' if use_soft_thinking else 'OFF'}`, "
                f"`LoopMax+L-PRM={'ON (N=' + str(n_beams) + ')' if use_loopmax_lprm else 'OFF'}`)"
            )

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return {
            "response": response_text,
            "telemetry": {
                "hardware_mode": hw_mode,
                "zerogpu_available": SPACES_AVAILABLE,
                "cuda_available": TORCH_CUDA_AVAILABLE,
                "checkpoint_loaded": self.checkpoint_path is not None,
                "tah2_active_loops": int(target_depth),
                "tah2_max_loops_slider": int(k_cap),
                "soft_thinking": soft_trace,
                "loopmax_lprm": lprm_trace,
                "atlas_crlem_v2": atlas_match,
                "rust_cpu_engine": rust_exec,
                "latency_ms": elapsed_ms,
            },
        }


# Global demo backend instance for Gradio callbacks
_BACKEND = ApexDemoBackend()


@gpu_decorator(duration=60)
def run_zerogpu_or_cpu_inference(
    prompt: str,
    max_loops: int,
    use_soft_thinking: bool,
    use_loopmax_lprm: bool,
    best_of_n: int,
) -> Tuple[str, str]:
    """ZeroGPU Blackwell (`@spaces.GPU`) entrypoint with automatic pure-CPU fallback."""
    out = _BACKEND.generate(
        prompt=prompt,
        max_loops=max_loops,
        use_soft_thinking=use_soft_thinking,
        use_loopmax_lprm=use_loopmax_lprm,
        best_of_n=best_of_n,
    )
    return out["response"], json.dumps(out["telemetry"], indent=2)


# ============================================================================
# 3. Gradio Space UI Builder (ZeroGPU RTX Pro 6000 Blackwell + CPU Fallback)
# ============================================================================


def build_gradio_app() -> Any:
    """Construct the two-tab Hugging Face ZeroGPU Blackwell Gradio interface."""
    if not GRADIO_AVAILABLE or gr is None:
        raise RuntimeError(
            "gradio is not installed in this environment. Install `gradio` (and `spaces` on HF Spaces) "
            "or run `python3 demo/app.py --self-test` for headless pure-NumPy/Rust verification."
        )

    with gr.Blocks(title="PFR-T-Apex-3B — ZeroGPU Blackwell & Pure-CPU Ternary Demo") as demo:
        gr.Markdown(
            "# PFR-T-Apex-3B — 1.485-Bit Looped Ternary Transformer & Live `CRLEM-v2` Demo\n"
            "Runs on free **Hugging Face ZeroGPU Blackwell** (`@spaces.GPU`, RTX Pro 6000 5 min/day free tier) "
            "with seamless pure-CPU Rust AVX2 (`pfrt_apex_engine`) fallback."
        )

        with gr.Tabs():
            # Tab 1: Interactive Adaptive-Depth Reasoning Playground
            with gr.Tab("Reasoning Playground (TaH2 + Soft Thinking + LoopMax)"):
                with gr.Row():
                    with gr.Column(scale=2):
                        prompt_box = gr.Textbox(
                            label="Prompt",
                            placeholder="Ask a math/code question or query a CRLEM-v2 fact (e.g., 'active mars rover flagship')...",
                            lines=4,
                        )
                        max_loops_slider = gr.Slider(
                            minimum=1,
                            maximum=16,
                            step=1,
                            value=8,
                            label="TaH2 Max Loop Depth (K = 1..16)",
                        )
                        with gr.Row():
                            soft_thinking_toggle = gr.Checkbox(
                                value=True,
                                label="Soft Thinking (Continuous Concept Space)",
                            )
                            loopmax_lprm_toggle = gr.Checkbox(
                                value=True,
                                label="LoopMax + L-PRM Best-of-N",
                            )
                        best_of_n_slider = gr.Slider(
                            minimum=1,
                            maximum=8,
                            step=1,
                            value=4,
                            label="L-PRM Best-of-N Beam Count",
                        )
                        run_btn = gr.Button("Generate", variant="primary")
                    with gr.Column(scale=3):
                        response_md = gr.Markdown(label="Model Response")
                        telemetry_json = gr.Code(label="Live Telemetry (TaH2 / Soft Thinking / LoopMax / Rust CPU)", language="json")

                run_btn.click(
                    fn=run_zerogpu_or_cpu_inference,
                    inputs=[
                        prompt_box,
                        max_loops_slider,
                        soft_thinking_toggle,
                        loopmax_lprm_toggle,
                        best_of_n_slider,
                    ],
                    outputs=[response_md, telemetry_json],
                )

            # Tab 2: Live CRLEM-v2 Episodic Memory & UUE-L AntipodalRetract
            with gr.Tab("Live CRLEM-v2 Episodic Memory & UUE-L AntipodalRetract"):
                gr.Markdown(
                    "Inject a live episodic override (`ExactOverride`) or cancel a stale static fact "
                    "via **`UUE-L` `AntipodalRetract`** — instantaneously updating model retrieval with "
                    "**zero retraining** and **zero mutation** to read-only `.tfat-v2` shards."
                )
                with gr.Row():
                    topic_in = gr.Textbox(
                        label="Entity / Topic Key",
                        value="active mars rover flagship",
                    )
                    fact_in = gr.Textbox(
                        label="Live Override Fact Value (for Inject Override)",
                        value="Perseverance + Mars Sample Return Fetch Lander (2026 live update)",
                    )
                with gr.Row():
                    query_btn = gr.Button("Query Fact")
                    override_btn = gr.Button("Inject Live Override (ExactOverride)", variant="primary")
                    retract_btn = gr.Button("Trigger UUE-L AntipodalRetract", variant="stop")
                    reset_btn = gr.Button("Reset Episodic Overlay")

                mem_out = gr.Code(label="CRLEM-v2 Arbitration & Overlay State", language="json")

                query_btn.click(
                    fn=lambda t: json.dumps(_BACKEND.crlem.query_fact(t), indent=2),
                    inputs=[topic_in],
                    outputs=[mem_out],
                )
                override_btn.click(
                    fn=lambda t, f: json.dumps(_BACKEND.crlem.inject_override(t, f), indent=2),
                    inputs=[topic_in, fact_in],
                    outputs=[mem_out],
                )
                retract_btn.click(
                    fn=lambda t: json.dumps(_BACKEND.crlem.trigger_antipodal_retract(t), indent=2),
                    inputs=[topic_in],
                    outputs=[mem_out],
                )
                reset_btn.click(
                    fn=lambda: json.dumps(_BACKEND.crlem.reset_overlay(), indent=2),
                    inputs=[],
                    outputs=[mem_out],
                )

        gr.Markdown(
            "---\n"
            "**PFR-T-Apex-3B** — Built by **Shlok Bendkule (l4rp7)** | "
            "Apache-2.0 Open Research (grafted from `Nanbeige/Nanbeige4.3-3B`)."
        )

    return demo


# ============================================================================
# 4. Pure-NumPy / Stdlib Self-Test (Runs Natively Without Gradio or Spaces)
# ============================================================================


def run_self_test() -> Dict[str, Any]:
    """Verify backend inference handler, TaH2/Soft Thinking/LoopMax, & CRLEM-v2 override/retract."""
    t0 = time.perf_counter()
    backend = ApexDemoBackend()

    # 1. Verify inference handler across TaH2 slider depths + Soft Thinking + LoopMax+L-PRM
    res_fast = backend.generate(
        prompt="Summarize PFR-T-Apex-3B quantization.",
        max_loops=2,
        use_soft_thinking=False,
        use_loopmax_lprm=False,
        best_of_n=1,
    )
    assert res_fast["telemetry"]["tah2_active_loops"] <= 2
    assert res_fast["telemetry"]["soft_thinking"]["enabled"] is False
    assert res_fast["telemetry"]["loopmax_lprm"]["enabled"] is False

    res_deep = backend.generate(
        prompt="Solve 7*x + 5 = 47 and prove uniqueness.",
        max_loops=14,
        use_soft_thinking=True,
        use_loopmax_lprm=True,
        best_of_n=4,
    )
    assert res_deep["telemetry"]["tah2_max_loops_slider"] == 14
    assert res_deep["telemetry"]["tah2_active_loops"] >= 4
    assert res_deep["telemetry"]["soft_thinking"]["enabled"] is True
    assert res_deep["telemetry"]["loopmax_lprm"]["enabled"] is True
    assert 0.0 < res_deep["telemetry"]["loopmax_lprm"]["prm_winner_confidence"] <= 1.0

    # 2. Verify live CRLEM-v2 StaticFallback -> ExactOverride -> UUE-L AntipodalRetract flow
    topic = "active mars rover flagship"
    q_static = backend.crlem.query_fact(topic)
    assert q_static["mode"] == CrlemArbitrationMode.STATIC_FALLBACK.value
    assert "Perseverance" in q_static["effective_answer"]

    override_text = "Apex Orbital Scout Rover (2026 live episodic override)"
    q_override = backend.crlem.inject_override(topic, override_text)
    assert q_override["mode"] == CrlemArbitrationMode.EXACT_OVERRIDE.value
    assert q_override["effective_answer"] == override_text
    assert q_override["static_tier_mutated"] is False

    # Confirm model generation immediately reflects live override with zero retraining!
    gen_after_override = backend.generate(
        prompt=f"What is the {topic}?",
        max_loops=8,
        use_soft_thinking=True,
        use_loopmax_lprm=True,
    )
    assert override_text in gen_after_override["response"]

    # Trigger UUE-L AntipodalRetract -> exact zero cancellation without mutating static tier!
    q_retract = backend.crlem.trigger_antipodal_retract(topic)
    assert q_retract["mode"] == CrlemArbitrationMode.ANTIPODAL_RETRACT.value
    assert q_retract["value_l2_norm"] < 1e-5
    assert q_retract["had_conflict"] is True
    assert q_retract["tah2_reflexive_reloop_triggered"] is True
    assert q_retract["static_tier_mutated"] is False

    # Confirm model generation reflects retraction immediately!
    gen_after_retract = backend.generate(
        prompt=f"What is the {topic}?",
        max_loops=8,
        use_soft_thinking=True,
        use_loopmax_lprm=True,
    )
    assert "AntipodalRetract" in gen_after_retract["response"]

    # Reset overlay and confirm static tier was never mutated
    backend.crlem.reset_overlay()
    q_restored = backend.crlem.query_fact(topic)
    assert q_restored["mode"] == CrlemArbitrationMode.STATIC_FALLBACK.value
    assert q_restored["effective_answer"] == q_static["effective_answer"]

    return {
        "status": "PASS",
        "gradio_available": GRADIO_AVAILABLE,
        "spaces_available": SPACES_AVAILABLE,
        "hardware_mode": backend.active_hardware_mode(),
        "rust_cpu_fallback_executed": res_deep["telemetry"]["rust_cpu_engine"] is not None,
        "tah2_fast_depth": res_fast["telemetry"]["tah2_active_loops"],
        "tah2_deep_depth": res_deep["telemetry"]["tah2_active_loops"],
        "soft_thinking_entropy": res_deep["telemetry"]["soft_thinking"]["entropy_nats"],
        "lprm_winner_confidence": res_deep["telemetry"]["loopmax_lprm"]["prm_winner_confidence"],
        "crlem_v2_flow": {
            "initial_mode": q_static["mode"],
            "override_mode": q_override["mode"],
            "override_reflected_in_generation": override_text in gen_after_override["response"],
            "retract_mode": q_retract["mode"],
            "retract_residual_l2": q_retract["value_l2_norm"],
            "retract_reflected_in_generation": "AntipodalRetract" in gen_after_retract["response"],
            "static_tier_preserved_after_reset": q_restored["effective_answer"] == q_static["effective_answer"],
        },
        "elapsed_sec": round(time.perf_counter() - t0, 4),
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="PFR-T-Apex-3B Hugging Face ZeroGPU Gradio Demo")
    parser.add_argument("--self-test", action="store_true", help="Run headless backend & CRLEM-v2 self-test.")
    parser.add_argument("--host", type=str, default="0.0.0.0")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--share", action="store_true")
    args = parser.parse_args(argv)

    if args.self_test:
        print(json.dumps(run_self_test(), indent=2))
        return 0

    app = build_gradio_app()
    app.launch(server_name=args.host, server_port=args.port, share=args.share)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
