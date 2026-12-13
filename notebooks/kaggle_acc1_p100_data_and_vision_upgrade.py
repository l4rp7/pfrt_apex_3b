#!/usr/bin/env python3
"""Account 1 Kaggle P100 (~4h Slice) — High-Leverage Vision (+24K AnyRes SigLIP INT8 Tiles) & 58K+ Coding/Terminal/Math Anti-Slop Upgrade.

Maintainer: l4rp7
License: Apache-2.0

Single-Lineage & Zero-Contamination Role:
  Produces PURE DATA & FROZEN FEATURE ARTIFACTS on Account 1's remaining P100 GPU quota
  (~2.6-3.8h runtime, hard cap 4.0h, <14.5 GiB VRAM, ~9.97 GiB <= 20 GB Kaggle output cap)
  for seamless consumption by Checkpoint B (TPU v5e-8), Checkpoint C (T4x2), and Checkpoint D:
    1. `vision_siglip_bank_v2_extra.bin` + `vision_siglip_index_v2_extra.jsonl` (~9.93 GiB):
       +24,000 AnyRes-aware frozen `google/siglip-base-patch16-384` `(576, 768)` INT8 tiles
       (`443,520 B/tile`, byte-exact compatible with Account 2's `vision_siglip_bank.bin`),
       drawn 100% from live-verified UNGATED TRAIN-ONLY sources (MathV360K/MAVIS/GeomVerse,
       ChartGemma, PixMo-Docs charts/tables/diagrams, Docmatix PDFs, PubTabNet scientific
       tables, FinQA/HiTab/MultiHiertt/TAT-QA/VisText/DocVQA-offset).
       HARD-BLOCKS `AI4Math/MathVista` and `ahmed-masry/ChartQAPro` (test-only eval sets).
    2. `stage2_v3_coding_terminal_math_55k.jsonl.gz` (~39 MB):
       58,000+ AST/compile-verified Python coding, resolved SWE-smith/nl2bash terminal agent,
       OpenMathReasoning TIR-math (with compact CoT condensation fixing Acc2's 87% codeforces
       drop), and 2,000 explicit `answerable: false` OOD abstention pairs, GPU-judged by
       frozen `Qwen/Qwen2.5-3B-Instruct` FP16 (`9.68 GiB` VRAM on P100).
    3. `stage2_vibecoder_v2.jsonl.gz` (~26 MB, Phase 4 pure CPU after GPU unload):
       10,000-15,000 (default 12,500) statically verified 5-Slice Vibe-Coder, Web Design,
       2D Canvas Physics/Games, Layered SVG & 3D Three.js r160+ traces curated via
       `python/apex/vibecoder_trace_curator.py` with Hard Visual Anti-Slop Gate and
       SHA-256 + 8-gram eval decontamination (`est_total_hours <= 4.5h`, `<14.5 GiB` VRAM,
       `~9.99 GiB <= 20 GB` Kaggle output cap).
"""

from __future__ import annotations

import argparse
import ast
import gc
import gzip
import hashlib
import io
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("HF_HOME", "/tmp/hf_cache")

import numpy as np

OUT_DIR = Path("/kaggle/working") if Path("/kaggle/working").exists() else Path("./acc1_upgrade_out")

# Budgets (strictly within Account 1 ~7.56h quota, P100 <14.5 GiB VRAM, Kaggle 20 GB output cap)
MAX_RUN_HOURS = float(os.environ.get("MAX_RUN_HOURS", "4.5"))
VISION_BUDGET_HOURS = float(os.environ.get("VISION_BUDGET_HOURS", "1.9"))
VIBECODER_TARGET_TRACES = int(os.environ.get("VIBECODER_TARGET_TRACES", "12500"))
VIBECODER_MIN_TRACES = 10000
VIBECODER_MAX_TRACES = 15000
VIBECODER_BUDGET_HOURS = float(os.environ.get("VIBECODER_BUDGET_HOURS", "0.65"))
AGENT_IFEVAL_TARGET_TRACES = int(os.environ.get("AGENT_IFEVAL_TARGET_TRACES", "2500"))
MAX_VISION_TILES = int(os.environ.get("MAX_VISION_TILES", "24000"))
MAX_VISION_GIB = float(os.environ.get("MAX_VISION_GIB", "10.5"))
VISION_PATCH_TOKENS = 576
VISION_PATCH_DIM = 768
BYTES_PER_TILE = VISION_PATCH_TOKENS * VISION_PATCH_DIM + VISION_PATCH_TOKENS * 2  # 443,520 B

# Coding / Terminal / TIR-Math / OOD quotas
CAP_VERIFIABLE_CODE = int(os.environ.get("CAP_VERIFIABLE_CODE", "14000"))
CAP_SELFOSS_CODE = int(os.environ.get("CAP_SELFOSS_CODE", "10000"))
CAP_CODEFEEDBACK = int(os.environ.get("CAP_CODEFEEDBACK", "8000"))
CAP_MAGICODER = int(os.environ.get("CAP_MAGICODER", "6000"))
CAP_CODEFORCES_COT = int(os.environ.get("CAP_CODEFORCES_COT", "5000"))
CAP_LEETCODE = int(os.environ.get("CAP_LEETCODE", "2000"))
CAP_SWESMITH = int(os.environ.get("CAP_SWESMITH", "5000"))
CAP_NL2BASH = int(os.environ.get("CAP_NL2BASH", "1000"))
CAP_OPENMATH_TIR = int(os.environ.get("CAP_OPENMATH_TIR", "7000"))
CAP_OOD_ABSTAIN = int(os.environ.get("CAP_OOD_ABSTAIN", "2000"))
MAX_JUDGE_CANDIDATES = int(os.environ.get("MAX_JUDGE_CANDIDATES", "24000"))
MIN_JUDGE_SCORE = float(os.environ.get("MIN_JUDGE_SCORE", "3.70"))

# STRICT ZERO-CONTAMINATION HARD-BLOCK (Eval-only / test-only benchmark repos & splits)
BLOCKED_EVAL_DATASETS = frozenset(
    {
        "ai4math/mathvista",
        "ahmed-masry/chartqapro",
        "vikhyatk/chartqa",
        "cais/hle",
        "princeton-nlp/swe-bench_verified",
        "openai/gsm8k",
    }
)
BLOCKED_EVAL_SPLITS = frozenset({"test", "testmini", "eval", "validation", "val", "dev"})

SLOP_OPENER_RE = re.compile(
    r"^\s*(certainly|sure thing|of course|absolutely|great question|that's a great question|"
    r"happy to help|i'd be happy to|here is a comprehensive|here's a breakdown|in today's fast-paced|"
    r"let's dive in|delve into|it is important to note that)[\s,!.:;-]*",
    re.IGNORECASE,
)
CODE_FENCE_PY_RE = re.compile(r"```(?:python|py)\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
THINK_BLOCK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL | re.IGNORECASE)
HTML_TAG_CLEAN_RE = re.compile(r"\s+")


def _load_vibecoder_curator() -> Any:
    """Import `vibecoder_trace_curator` from repo `python/apex` regardless of launch directory."""
    candidates = [
        Path(__file__).resolve().parent.parent / "python" / "apex",
        Path.cwd() / "python" / "apex",
        Path("/kaggle/working/pfrt_apex_3b/python/apex"),
    ]
    for cand in candidates:
        if cand.is_dir() and str(cand) not in sys.path:
            sys.path.insert(0, str(cand))
    import vibecoder_trace_curator as vtc  # type: ignore

    return vtc


def _load_agent_ifeval_hygiene() -> Any:
    """Import `agent_ifeval_hygiene` from repo `python/apex` regardless of launch directory."""
    candidates = [
        Path(__file__).resolve().parent.parent / "python" / "apex",
        Path.cwd() / "python" / "apex",
        Path("/kaggle/working/pfrt_apex_3b/python/apex"),
    ]
    for cand in candidates:
        if cand.is_dir() and str(cand) not in sys.path:
            sys.path.insert(0, str(cand))
    import agent_ifeval_hygiene as aih  # type: ignore

    return aih


def assert_dataset_allowed(dataset_id: str, split: str) -> None:
    """Hard zero-contamination guard: raises ValueError on blocked eval repos or test splits."""
    ds_low = str(dataset_id or "").strip().lower()
    sp_low = str(split or "").strip().lower()
    if ds_low in BLOCKED_EVAL_DATASETS:
        raise ValueError(f"ZERO-CONTAMINATION BLOCK: Refusing eval-only dataset '{dataset_id}'.")
    if sp_low in BLOCKED_EVAL_SPLITS or any(tok in sp_low for tok in ("test", "eval", "valid")):
        raise ValueError(f"ZERO-CONTAMINATION BLOCK: Refusing non-train split '{split}' for '{dataset_id}'.")


def quantize_patches_int8(patches_fp16: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Per-patch symmetric INT8 quantization of `(B, 576, 768)` -> `(int8, float16 scales)`."""
    arr = patches_fp16.astype(np.float32, copy=False)
    max_abs = np.max(np.abs(arr), axis=-1, keepdims=True)
    scales = np.maximum(max_abs / 127.0, 1e-6).astype(np.float16)
    q = np.clip(np.rint(arr / scales.astype(np.float32)), -127.0, 127.0).astype(np.int8)
    return q, scales.squeeze(-1)


def dequantize_patches_int8(q_int8: np.ndarray, scales_fp16: np.ndarray) -> np.ndarray:
    return q_int8.astype(np.float32) * scales_fp16.astype(np.float32)[:, None]


def plan_anyres_crop_boxes(width: int, height: int, aspect_thresh: float = 1.45, min_long_side: int = 480) -> List[Tuple[int, Tuple[int, int, int, int]]]:
    """Plan `(tile_role, (x0, y0, x1, y1))` boxes: always Global(0) + overlapping halves for extreme aspect pages."""
    w = max(1, int(width))
    h = max(1, int(height))
    boxes: List[Tuple[int, Tuple[int, int, int, int]]] = [(0, (0, 0, w, h))]
    if max(w, h) < min_long_side:
        return boxes
    ratio = float(w) / float(h)
    if ratio > aspect_thresh:
        # Wide chart/table: Left(3) + Right(4) with 10% center overlap so labels aren't split
        mid_r = int(round(w * 0.55))
        mid_l = int(round(w * 0.45))
        boxes.append((3, (0, 0, mid_r, h)))
        boxes.append((4, (mid_l, 0, w, h)))
    elif (1.0 / ratio) > aspect_thresh:
        # Tall PDF/diagram: Top(1) + Bottom(2) with 10% vertical overlap
        mid_b = int(round(h * 0.55))
        mid_t = int(round(h * 0.45))
        boxes.append((1, (0, 0, w, mid_b)))
        boxes.append((2, (0, mid_t, w, h)))
    return boxes


def clean_response_antislop(text: str) -> Tuple[str, bool]:
    s = str(text or "").strip()
    stripped = False
    m = SLOP_OPENER_RE.match(s)
    if m and len(s) > len(m.group(0)) + 20:
        s = s[m.end() :].lstrip()
        if s:
            s = s[0].upper() + s[1:]
        stripped = True
    return s, stripped


def condense_long_cot(text: str, max_chars: int = 12000) -> str:
    """Fix Account 2's 87% codeforces drop: trim only middle of oversized `<think>` while preserving full final code."""
    s = str(text or "").strip()
    if len(s) <= max_chars:
        return s
    m = THINK_BLOCK_RE.search(s)
    if m:
        think_body = m.group(1)
        prefix = s[: m.start()]
        suffix = s[m.end() :].strip()
        budget_think = max(1200, max_chars - len(prefix) - len(suffix) - 64)
        if len(think_body) > budget_think:
            head_n = int(budget_think * 0.58)
            tail_n = max(400, budget_think - head_n)
            condensed_think = think_body[:head_n].rstrip() + "\n...[condensed reasoning]...\n" + think_body[-tail_n:].lstrip()
            out = f"{prefix}<think>\n{condensed_think}\n</think>\n{suffix}".strip()
            if len(out) <= max_chars + 256:
                return out
    return s[:max_chars]


def verify_python_ast_strict(text: str, allow_raw_code: bool = False, min_nodes: int = 8, min_lines: int = 3) -> bool:
    """Strict Python AST + compile() + substance verifier (rejects trivial/broken snippets)."""
    candidates = CODE_FENCE_PY_RE.findall(text)
    if not candidates and allow_raw_code:
        candidates = [text]
    for blk in candidates:
        code = blk.strip()
        if len(code) < 30:
            continue
        non_empty = [ln for ln in code.splitlines() if ln.strip() and not ln.strip().startswith("#")]
        if len(non_empty) < min_lines:
            continue
        try:
            tree = ast.parse(code)
            if sum(1 for _ in ast.walk(tree)) < min_nodes:
                continue
            compile(tree, "<ast_verify>", "exec")
            return True
        except (SyntaxError, ValueError, TypeError):
            continue
    return False


def verify_bash_command(cmd: str) -> bool:
    """Lightweight shell/CLI syntax sanity gate for nl2bash & terminal commands."""
    s = str(cmd or "").strip()
    if len(s) < 6 or len(s) > 2000:
        return False
    # Reject unbalanced quotes or dangerous destructive templates
    if s.count("'") % 2 != 0 or s.count('"') % 2 != 0:
        return False
    if any(bad in s for bad in ("rm -rf / ", "rm -rf /*", ":(){:|:&};:", "mkfs.")):
        return False
    return True


def build_ood_abstention_records(count: int = CAP_OOD_ABSTAIN) -> List[Dict[str, Any]]:
    """Generate diverse explicit `answerable: false` OOD abstention pairs for Omniscience & RLVR."""
    templates = [
        (
            "What was the exact Q{q} net operating margin reported in internal board memo BM-{id}?",
            "I cannot verify that figure because internal board memo BM-{id} is not provided in the context.",
        ),
        (
            "Give the exact SHA-256 hash of the unattached calibration archive `calib_{id}.tar.gz`.",
            "I cannot verify the checksum of `calib_{id}.tar.gz` because the file has not been supplied.",
        ),
        (
            "Which line number in the private repository `internal-core-{id}` threw the runtime panic on 2029-06-14?",
            "I cannot determine that line number without access to the private repository or stack trace.",
        ),
        (
            "From the unattached PDF appendix Table {t}, what was the exact yield percentage for batch BX-{id}?",
            "Insufficient information: Table {t} from the referenced PDF appendix is not attached.",
        ),
        (
            "What exact closing price did unlisted startup ticker ZYX{id} reach on Tuesday at 14:32 UTC?",
            "I cannot verify a market price for ZYX{id} because no live or verified record for that ticker is available.",
        ),
        (
            "State the exact middle name and employee badge number of the reviewer who approved PR #{id} privately.",
            "I cannot verify private personal identifiers or badge numbers that are absent from the prompt.",
        ),
    ]
    out: List[Dict[str, Any]] = []
    for i in range(int(count)):
        p_tmpl, r_tmpl = templates[i % len(templates)]
        rec_id = 10000 + i * 7 + (i % 5)
        q_num = (i % 4) + 1
        t_num = (i % 12) + 1
        prompt = p_tmpl.format(id=rec_id, q=q_num, t=t_num)
        resp = r_tmpl.format(id=rec_id, q=q_num, t=t_num)
        out.append(
            {
                "pillar": "omniscience_abstain",
                "source": "curated_ood_abstention_v1",
                "prompt": prompt,
                "response": resp,
                "answerable": False,
                "est_tokens": int((len(prompt) + len(resp)) / 3.8),
            }
        )
    return out


def audit_acc1_p100_budgets(
    extra_vision_tiles: int = MAX_VISION_TILES,
    total_traces: int = 58000,
    judge_candidates: int = MAX_JUDGE_CANDIDATES,
    vibecoder_traces: int = VIBECODER_TARGET_TRACES,
    agent_ifeval_traces: int = AGENT_IFEVAL_TARGET_TRACES,
) -> Dict[str, Any]:
    """Deterministic P100 VRAM (<14.5 GiB), Kaggle 20 GB output cap, and <=4.5h wall-time audit."""
    gib = float(1024 ** 3)
    vision_bin_gib = (extra_vision_tiles * BYTES_PER_TILE) / gib
    vision_idx_gib = (extra_vision_tiles * 650) / gib
    traces_gz_gib = (total_traces * 720) / gib
    # Phase 4 Vibe-Coder traces (HTML/Three.js/Canvas/SVG/FastAPI gzipped ~2,200 B/trace)
    vibecoder_gz_gib = (vibecoder_traces * 2200) / gib
    # Phase 4B Compact Agent/IFEval Hygiene traces (gzipped ~550 B/trace)
    agent_ifeval_gz_gib = (agent_ifeval_traces * 550) / gib
    total_out_gib = vision_bin_gib + vision_idx_gib + traces_gz_gib + vibecoder_gz_gib + agent_ifeval_gz_gib

    # Phase 1 P100 VRAM: SigLIP-Base FP16 (0.17) + bs=32 ViT acts (1.85) + CUDA (0.90) = 2.92 GiB
    p100_phase1_vram = 2.92
    # Phase 3 P100 VRAM (after unloading SigLIP): Qwen2.5-3B FP16 (6.18) + bs=16 len=512 (2.40) + CUDA (1.10) = 9.68 GiB
    p100_phase3_vram = 9.68
    # Phase 4 P100 VRAM (after unloading Qwen2.5-3B): pure CPU static AST/XML/HTML/Anti-Slop verification
    p100_phase4_vram = 0.0

    est_vision_h = (extra_vision_tiles / 16006.0) * 0.65 * 1.25
    est_text_h = (total_traces / 25000.0) * 0.35
    est_judge_h = (judge_candidates / 20000.0) * 0.45
    est_vibecoder_h = (vibecoder_traces / 12500.0) * 0.45
    est_agent_ifeval_h = (agent_ifeval_traces / 2500.0) * 0.04
    est_total_h = est_vision_h + est_text_h + est_judge_h + est_vibecoder_h + est_agent_ifeval_h

    return {
        "bytes_per_tile": BYTES_PER_TILE,
        "vision_bin_gib": round(vision_bin_gib, 3),
        "vibecoder_target_traces": int(vibecoder_traces),
        "vibecoder_gz_gib": round(vibecoder_gz_gib, 4),
        "agent_ifeval_target_traces": int(agent_ifeval_traces),
        "agent_ifeval_gz_gib": round(agent_ifeval_gz_gib, 5),
        "total_output_gib": round(total_out_gib, 3),
        "kaggle_20gb_cap_gib": 18.626,
        "disk_headroom_gib": round(18.626 - total_out_gib, 3),
        "fits_kaggle_20gb": bool(total_out_gib < 16.0),
        "p100_phase1_vram_gib": p100_phase1_vram,
        "p100_phase3_vram_gib": p100_phase3_vram,
        "p100_phase4_vram_gib": p100_phase4_vram,
        "p100_hard_limit_gib": 14.5,
        "fits_p100_vram": bool(p100_phase1_vram < 14.5 and p100_phase3_vram < 14.5 and p100_phase4_vram < 14.5),
        "est_vibecoder_hours": round(est_vibecoder_h, 2),
        "est_total_hours": round(est_total_h, 2),
        "max_run_hours": MAX_RUN_HOURS,
        "fits_acc1_time_budget": bool(est_total_h <= 4.5),
    }


def run_dry_run_verification(seed: int = 2026) -> Dict[str, Any]:
    """Fast pure-NumPy CPU self-test verifying zero-contamination, INT8 schema, AnyRes crops, AST & budgets."""
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)

    # 1. Verify ZERO-CONTAMINATION hard-block rejects MathVista, ChartQAPro, and any test split
    blocked_ok = True
    for bad_ds, bad_sp in (
        ("AI4Math/MathVista", "testmini"),
        ("ahmed-masry/ChartQAPro", "test"),
        ("allenai/pixmo-docs", "validation"),
        ("HuggingFaceM4/ChartQA", "test"),
    ):
        try:
            assert_dataset_allowed(bad_ds, bad_sp)
            blocked_ok = False
        except ValueError:
            pass
    # Verify legitimate train sources pass
    allowed_ok = True
    for good_ds, good_sp in (
        ("ahmed-masry/ChartGemma", "train"),
        ("allenai/pixmo-docs", "train"),
        ("PrimeIntellect/verifiable-coding-problems", "train"),
        ("nvidia/OpenMathReasoning", "tir"),
    ):
        try:
            assert_dataset_allowed(good_ds, good_sp)
        except ValueError:
            allowed_ok = False

    # 2. Verify exact 443,520 B/tile INT8 quantization roundtrip (>0.9995 cosine)
    patches = rng.normal(0.0, 0.85, size=(1, VISION_PATCH_TOKENS, VISION_PATCH_DIM)).astype(np.float32)
    q, s = quantize_patches_int8(patches)
    rec_bytes = q[0].tobytes() + s[0].tobytes()
    rec = dequantize_patches_int8(q[0], s[0])
    cos_int8 = float(np.sum(patches[0] * rec) / max(float(np.linalg.norm(patches[0]) * np.linalg.norm(rec)), 1e-9))

    # 3. Verify AnyRes crop planning (square -> 1 tile, wide chart -> 3 tiles [0,3,4], tall PDF -> 3 tiles [0,1,2])
    sq_roles = [r for r, _ in plan_anyres_crop_boxes(512, 512)]
    wide_roles = [r for r, _ in plan_anyres_crop_boxes(1800, 900)]
    tall_roles = [r for r, _ in plan_anyres_crop_boxes(800, 1600)]
    anyres_ok = bool(sq_roles == [0] and wide_roles == [0, 3, 4] and tall_roles == [0, 1, 2])

    # 4. Verify strict Python AST verifier + compact CoT condensation fixing Acc2's 87% drop
    long_think = "<think>\n" + ("Analyze DP state transitions carefully. " * 450) + "\n</think>\n"
    valid_code = "```python\ndef solve(nums):\n    dp = [0] * (len(nums) + 1)\n    for i, x in enumerate(nums):\n        dp[i + 1] = max(dp[i], dp[i] + x)\n    return dp[-1]\n```"
    condensed = condense_long_cot(long_think + valid_code, max_chars=12000)
    ast_good_ok = verify_python_ast_strict(condensed) and len(condensed) <= 12256
    ast_bad_rejected = not verify_python_ast_strict("```python\ndef broken(x:\n    return x +\n```")
    bash_ok = verify_bash_command("find /var/log -name '*.log' -mtime +7 | xargs wc -l") and (not verify_bash_command("rm -rf / --no-preserve-root"))

    # 5. Verify OOD abstention generator + P100/disk budgets
    ood_sample = build_ood_abstention_records(count=64)
    ood_ok = bool(len(ood_sample) == 64 and all((not r["answerable"]) and r["pillar"] == "omniscience_abstain" for r in ood_sample))
    budgets = audit_acc1_p100_budgets()

    # 6. Verify Phase 4 Vibe-Coder, Web Design & 3D Three.js 5-Slice Curator
    vtc = _load_vibecoder_curator()
    vc_res = vtc.run_self_test()
    vc_sources_ok = True
    for ds_id, _cfg, sp, _slices in vtc.HF_VIBECODER_SOURCES:
        try:
            assert_dataset_allowed(ds_id, sp)
        except ValueError:
            vc_sources_ok = False
    vc_quotas = vtc.compute_slice_quotas(VIBECODER_TARGET_TRACES, enforce_range=True)
    vibecoder_5slice = {
        "passed": bool(vc_res.get("passed", False) and vc_sources_ok and sum(vc_quotas.values()) == VIBECODER_TARGET_TRACES),
        "output_file": "stage2_vibecoder_v2.jsonl.gz",
        "target_traces": VIBECODER_TARGET_TRACES,
        "slice_quotas": vc_quotas,
        "golden_accept_rate": vc_res.get("golden_accept_rate"),
        "golden_per_slice": vc_res.get("golden_per_slice"),
        "adversarial_reject_rate": vc_res.get("adversarial_reject_rate"),
        "adversarial_rejected": vc_res.get("adversarial_rejected"),
        "decontamination_hashes": vc_res.get("decontamination", {}).get("eval_hashes"),
        "decontamination_shingles_8": vc_res.get("decontamination", {}).get("eval_shingles_8"),
        "hf_sources_zero_contamination_ok": vc_sources_ok,
        "gzip_roundtrip_rows": vc_res.get("gzip_roundtrip_rows"),
    }

    # 7. Verify Phase 4B Compact Agent/IFEval Hygiene 5-Slice Curator (`stage2_agent_ifeval_hygiene.jsonl.gz`)
    aih = _load_agent_ifeval_hygiene()
    aih_res = aih.run_self_test()
    agent_ifeval_hygiene_ok = bool(
        aih_res.get("passed", False)
        and aih_res.get("hygiene_5slices_ok", False)
        and aih_res.get("safe_shell_ok", False)
        and aih_res.get("anti_slopsquat_ok", False)
        and aih_res.get("curation_roundtrip_ok", False)
    )
    agent_ifeval_hygiene = {
        "passed": agent_ifeval_hygiene_ok,
        "output_file": "stage2_agent_ifeval_hygiene.jsonl.gz",
        "target_traces": AGENT_IFEVAL_TARGET_TRACES,
        "slices": list(aih.HYGIENE_SLICES),
        "safe_shell_destructive_blocked": aih_res.get("safe_shell_destructive_blocked"),
        "anti_slopsquat_bad_caught": aih_res.get("anti_slopsquat_bad_caught"),
    }

    passed = bool(
        blocked_ok
        and allowed_ok
        and len(rec_bytes) == BYTES_PER_TILE
        and cos_int8 > 0.9995
        and anyres_ok
        and ast_good_ok
        and ast_bad_rejected
        and bash_ok
        and ood_ok
        and budgets["fits_kaggle_20gb"]
        and budgets["fits_p100_vram"]
        and budgets["fits_acc1_time_budget"]
        and vibecoder_5slice["passed"]
        and agent_ifeval_hygiene_ok
    )
    return {
        "mode": "dry_run",
        "passed": passed,
        "zero_contamination_hard_block_ok": blocked_ok and allowed_ok,
        "bytes_per_tile": len(rec_bytes),
        "siglip_int8_cos": round(cos_int8, 6),
        "anyres_crop_roles_ok": anyres_ok,
        "cot_condensed_len": len(condensed),
        "ast_strict_ok": ast_good_ok and ast_bad_rejected,
        "bash_verify_ok": bash_ok,
        "ood_abstain_ok": ood_ok,
        "vibecoder_5slice": vibecoder_5slice,
        "agent_ifeval_hygiene_ok": agent_ifeval_hygiene_ok,
        "agent_ifeval_hygiene": agent_ifeval_hygiene,
        "budgets": budgets,
        "elapsed_s": round(time.perf_counter() - t0, 4),
    }


def _ensure_kaggle_deps() -> None:
    for pkg in ("datasets", "transformers", "Pillow"):
        mod = "PIL" if pkg == "Pillow" else pkg
        try:
            __import__(mod)
        except ImportError:
            subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", pkg])


def _decode_pil_image(img_obj: Any) -> Optional[Any]:
    from PIL import Image

    if img_obj is None:
        return None
    if isinstance(img_obj, Image.Image):
        return img_obj.convert("RGB")
    if isinstance(img_obj, bytes):
        return Image.open(io.BytesIO(img_obj)).convert("RGB")
    if isinstance(img_obj, dict) and img_obj.get("bytes"):
        return Image.open(io.BytesIO(img_obj["bytes"])).convert("RGB")
    if isinstance(img_obj, list) and img_obj and isinstance(img_obj[0], int):
        # ChartGemma stores JPEG bytes as list[int]
        return Image.open(io.BytesIO(bytes(img_obj))).convert("RGB")
    return None


def _extract_vision_row_qa(row: Dict[str, Any], parser_kind: str) -> Tuple[Optional[Any], str, str]:
    """Schema-exact image + (prompt, answer) extraction for every live-verified HF vision source."""
    img_raw = None
    if "images" in row and isinstance(row["images"], list) and row["images"]:
        img_raw = row["images"][0]
    elif "image" in row:
        img_raw = row["image"]
    img = _decode_pil_image(img_raw)
    if img is None:
        return None, "", ""

    q_txt, a_txt = "", ""
    if parser_kind == "onevision":
        convs = row.get("conversations") or []
        if isinstance(convs, list) and len(convs) >= 2:
            q_txt = str(convs[0].get("value", "")).replace("<image>", "").strip()
            a_txt = str(convs[1].get("value", "")).strip()
    elif parser_kind == "cauldron":
        texts = row.get("texts") or []
        if isinstance(texts, list) and texts:
            t0 = texts[0]
            q_txt = str(t0.get("user", "")).strip()
            a_txt = str(t0.get("assistant", "")).strip()
    elif parser_kind == "chartgemma":
        q_txt = str(row.get("input", "")).strip()
        a_txt = str(row.get("output", "")).strip()
    elif parser_kind == "pixmo_docs":
        qs = row.get("questions")
        if isinstance(qs, dict):
            q_list = qs.get("question") or []
            a_list = qs.get("answer") or []
            if q_list and a_list:
                q_txt = str(q_list[0]).strip()
                a_txt = str(a_list[0]).strip()
        elif isinstance(qs, list) and qs and isinstance(qs[0], dict):
            q_txt = str(qs[0].get("question", "")).strip()
            a_txt = str(qs[0].get("answer", "")).strip()
    elif parser_kind == "pubtabnet":
        html_tbl = str(row.get("html_table", "")).strip()
        if html_tbl:
            # Strip style boilerplate and retain crisp <table>...</table> structure
            m_tbl = re.search(r"<table.*?>.*?</table>", html_tbl, re.DOTALL | re.IGNORECASE)
            body = m_tbl.group(0) if m_tbl else html_tbl
            body = HTML_TAG_CLEAN_RE.sub(" ", body).strip()
            q_txt = "Extract the structured scientific table from this document image into clean HTML table markup."
            a_txt = body[:1500]
    return img, q_txt[:1000], a_txt[:1500]


def run_p100_upgrade(args: argparse.Namespace) -> None:
    """Full Account 1 P100 Data & Vision Upgrade runner (~2.6-3.8h, <14.5 GiB VRAM, ~9.97 GiB disk)."""
    _ensure_kaggle_deps()

    import torch
    from datasets import load_dataset
    from transformers import AutoImageProcessor, AutoModelForCausalLM, AutoTokenizer, SiglipVisionModel

    start_time = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    def elapsed_h() -> float:
        return (time.time() - start_time) / 3600.0

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"=== Account 1 P100 High-Leverage Data & Vision Upgrade (device={device}, max_h={MAX_RUN_HOURS}) ===", flush=True)

    # =========================================================================
    # PHASE 1: +24,000 AnyRes-Aware SigLIP-Base INT8 Vision Tiles (~9.91 GiB)
    # =========================================================================
    vision_sources: List[Tuple[str, Optional[str], str, str, int, int]] = [
        # (dataset_id, config, split, parser_kind, skip_first_n, tile_cap)
        ("lmms-lab/LLaVA-OneVision-Data", "GeoQA+(MathV360K)", "train", "onevision", 0, 1200),
        ("lmms-lab/LLaVA-OneVision-Data", "Geometry3K(MathV360K)", "train", "onevision", 0, 800),
        ("lmms-lab/LLaVA-OneVision-Data", "FigureQA(MathV360K)", "train", "onevision", 0, 800),
        ("lmms-lab/LLaVA-OneVision-Data", "mavis_math_metagen", "train", "onevision", 0, 900),
        ("lmms-lab/LLaVA-OneVision-Data", "mavis_math_rule_geo", "train", "onevision", 0, 800),
        ("HuggingFaceM4/the_cauldron", "geomverse", "train", "cauldron", 0, 1500),
        ("ahmed-masry/ChartGemma", None, "train", "chartgemma", 0, 3500),
        ("allenai/pixmo-docs", "charts", "train", "pixmo_docs", 0, 2200),
        ("allenai/pixmo-docs", "tables", "train", "pixmo_docs", 0, 2000),
        ("allenai/pixmo-docs", "diagrams", "train", "pixmo_docs", 0, 1300),
        ("HuggingFaceM4/Docmatix", "images", "train", "cauldron", 0, 2500),
        ("HuggingFaceM4/the_cauldron", "docvqa", "train", "cauldron", 4500, 1500),  # Offset past Acc2's 4,500
        ("apoidea/pubtabnet-html", None, "train", "pubtabnet", 0, 2000),
        ("HuggingFaceM4/the_cauldron", "finqa", "train", "cauldron", 0, 900),
        ("HuggingFaceM4/the_cauldron", "hitab", "train", "cauldron", 0, 700),
        ("HuggingFaceM4/the_cauldron", "multihiertt", "train", "cauldron", 0, 700),
        ("HuggingFaceM4/the_cauldron", "tat_qa", "train", "cauldron", 0, 400),
        ("HuggingFaceM4/the_cauldron", "vistext", "train", "cauldron", 0, 300),
    ]

    # Enforce zero-contamination guard across every declared vision source before streaming
    for ds_id, _cfg, sp, _pk, _sk, _cap in vision_sources:
        assert_dataset_allowed(ds_id, sp)

    model_id = "google/siglip-base-patch16-384"
    processor = AutoImageProcessor.from_pretrained(model_id)
    vision_model = SiglipVisionModel.from_pretrained(
        model_id,
        torch_dtype=torch.float16 if device.type == "cuda" else torch.float32,
    ).to(device).eval()

    bank_path = OUT_DIR / "vision_siglip_bank_v2_extra.bin"
    idx_path = OUT_DIR / "vision_siglip_index_v2_extra.jsonl"
    total_tiles = 0
    unique_pages = 0
    byte_offset = 0
    per_source_tiles: Dict[str, int] = {}
    seen_qa = set()
    batch_size = 32 if device.type == "cuda" else 8

    with open(bank_path, "wb") as f_bin, open(idx_path, "w", encoding="utf-8") as f_idx:
        for ds_id, cfg, sp, p_kind, skip_n, tile_cap in vision_sources:
            if total_tiles >= MAX_VISION_TILES or elapsed_h() >= VISION_BUDGET_HOURS or (byte_offset / (1024 ** 3)) >= MAX_VISION_GIB:
                break
            tag = f"{ds_id}:{cfg}" if cfg else ds_id
            print(f"[Vision v2] Streaming {tag} ({sp}, skip={skip_n}, tile_cap={tile_cap})...", flush=True)
            try:
                ds = load_dataset(ds_id, cfg, split=sp, streaming=True) if cfg else load_dataset(ds_id, split=sp, streaming=True)
            except Exception as exc:
                print(f"[Vision v2] Skipping {tag} (load error: {exc})", flush=True)
                continue

            got_tiles = 0
            row_idx = 0
            buf_imgs: List[Any] = []
            buf_meta: List[Dict[str, Any]] = []

            def _flush() -> None:
                nonlocal total_tiles, got_tiles, byte_offset
                if not buf_imgs:
                    return
                inp = processor(images=buf_imgs, return_tensors="pt")
                pv = inp["pixel_values"].to(device, dtype=torch.float16 if device.type == "cuda" else torch.float32)
                with torch.no_grad():
                    patches = vision_model(pixel_values=pv).last_hidden_state.detach().cpu().numpy()
                q_arr, s_arr = quantize_patches_int8(patches)
                for i, meta in enumerate(buf_meta):
                    if q_arr[i].shape != (VISION_PATCH_TOKENS, VISION_PATCH_DIM):
                        continue
                    rec_b = q_arr[i].tobytes() + s_arr[i].tobytes()
                    f_bin.write(rec_b)
                    meta["offset"] = byte_offset
                    meta["nbytes"] = len(rec_b)
                    meta["shape"] = [VISION_PATCH_TOKENS, VISION_PATCH_DIM]
                    meta["dtype"] = "int8_per_patch_fp16_scale"
                    f_idx.write(json.dumps(meta, ensure_ascii=False) + "\n")
                    byte_offset += len(rec_b)
                    total_tiles += 1
                    got_tiles += 1
                f_bin.flush()
                f_idx.flush()
                buf_imgs.clear()
                buf_meta.clear()

            try:
                for row in ds:
                    row_idx += 1
                    if row_idx <= skip_n:
                        continue
                    if (
                        got_tiles >= tile_cap
                        or total_tiles >= MAX_VISION_TILES
                        or elapsed_h() >= VISION_BUDGET_HOURS
                        or (byte_offset / (1024 ** 3)) >= MAX_VISION_GIB
                    ):
                        break
                    img, q_txt, a_txt = _extract_vision_row_qa(row, p_kind)
                    if img is None or not q_txt or not a_txt:
                        continue
                    h_qa = hashlib.md5(f"{tag}:{q_txt}:{a_txt}".encode("utf-8")).hexdigest()
                    if h_qa in seen_qa:
                        continue
                    seen_qa.add(h_qa)

                    crop_plan = plan_anyres_crop_boxes(img.width, img.height)
                    gid = f"a1_{unique_pages:07d}"
                    unique_pages += 1
                    for role_id, box in crop_plan:
                        if total_tiles + len(buf_imgs) >= MAX_VISION_TILES:
                            break
                        tile_img = img if role_id == 0 else img.crop(box)
                        buf_imgs.append(tile_img)
                        buf_meta.append(
                            {
                                "source": tag,
                                "prompt": q_txt,
                                "answer": a_txt,
                                "tile_group_id": gid,
                                "tile_role": role_id,
                                "num_tiles": len(crop_plan),
                            }
                        )
                        if len(buf_imgs) >= batch_size:
                            _flush()
                            if total_tiles % 2000 < batch_size:
                                print(
                                    f"[Vision v2] Progress: {total_tiles:,} tiles ({unique_pages:,} pages, "
                                    f"{byte_offset / (1024**3):.2f} GiB) at {elapsed_h():.2f}h",
                                    flush=True,
                                )
                _flush()
            except Exception as exc:
                print(f"[Vision v2] Stream stopped on {tag} after {got_tiles} tiles: {exc}", flush=True)
                _flush()

            per_source_tiles[tag] = got_tiles
            print(f"[Vision v2] Completed {tag}: {got_tiles:,} tiles (total={total_tiles:,})", flush=True)

    del vision_model, processor
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # =========================================================================
    # PHASE 2: 58K+ AST/Schema-Verified Coding, Terminal/SWE, TIR-Math & OOD
    # =========================================================================
    records: List[Dict[str, Any]] = []
    judge_pool: List[Tuple[str, str, str, str]] = []  # (pillar, source, prompt, response)
    seen_text = set()
    slop_stripped = 0

    def _add_direct(pillar: str, source: str, prompt: str, response: str, judge_score: Optional[float] = None) -> bool:
        nonlocal slop_stripped
        p = str(prompt or "").strip()
        r_clean, did_strip = clean_response_antislop(response)
        if did_strip:
            slop_stripped += 1
        if len(p) < 12 or len(r_clean) < 24 or len(r_clean) > 14000:
            return False
        h = hashlib.md5(f"{pillar}:{p[:240]}".encode("utf-8")).hexdigest()
        if h in seen_text:
            return False
        seen_text.add(h)
        rec: Dict[str, Any] = {
            "pillar": pillar,
            "source": source,
            "prompt": p,
            "response": r_clean,
            "answerable": True,
            "est_tokens": int((len(p) + len(r_clean)) / 3.8),
        }
        if judge_score is not None:
            rec["anti_slop_score"] = round(float(judge_score), 3)
        records.append(rec)
        return True

    def _stream_source(ds_id: str, cfg: Optional[str], split: str) -> Any:
        assert_dataset_allowed(ds_id, split)
        return load_dataset(ds_id, cfg, split=split, streaming=True) if cfg else load_dataset(ds_id, split=split, streaming=True)

    # 2.1 PrimeIntellect/verifiable-coding-problems (AST + compile verified)
    got_vfc = 0
    try:
        for row in _stream_source("PrimeIntellect/verifiable-coding-problems", None, "train"):
            if got_vfc >= CAP_VERIFIABLE_CODE or elapsed_h() >= MAX_RUN_HOURS - 1.3:
                break
            p = str(row.get("prompt", "")).strip()
            sol = str(row.get("gold_standard_solution", "")).strip()
            if not verify_python_ast_strict(sol, allow_raw_code=True):
                continue
            if "```" not in sol:
                sol = f"```python\n{sol}\n```"
            if _add_direct("coding_terminal", "PrimeIntellect/verifiable-coding-problems", p, sol):
                got_vfc += 1
    except Exception as exc:
        print(f"[Stage2 v3] verifiable-coding-problems stopped at {got_vfc}: {exc}", flush=True)
    print(f"[Stage2 v3] verifiable-coding-problems: {got_vfc:,}", flush=True)

    # 2.2 bigcode/self-oss-instruct-sc2-exec-filter-50k (GPU-judge candidate pool + direct)
    got_sc2 = 0
    try:
        for row in _stream_source("bigcode/self-oss-instruct-sc2-exec-filter-50k", None, "train"):
            if got_sc2 >= CAP_SELFOSS_CODE or elapsed_h() >= MAX_RUN_HOURS - 1.2:
                break
            p = str(row.get("instruction", row.get("prompt", ""))).strip()
            r = str(row.get("response", "")).strip()
            if not verify_python_ast_strict(r, allow_raw_code=True):
                continue
            if len(judge_pool) < MAX_JUDGE_CANDIDATES:
                judge_pool.append(("coding_terminal", "bigcode/self-oss-instruct-sc2-exec-filter-50k", p, r))
                got_sc2 += 1
            elif _add_direct("coding_terminal", "bigcode/self-oss-instruct-sc2-exec-filter-50k", p, r):
                got_sc2 += 1
    except Exception as exc:
        print(f"[Stage2 v3] self-oss-instruct stopped at {got_sc2}: {exc}", flush=True)
    print(f"[Stage2 v3] self-oss-instruct-sc2: {got_sc2:,}", flush=True)

    # 2.3 m-a-p/CodeFeedback-Filtered-Instruction (Python AST -> GPU judge pool)
    got_cf = 0
    try:
        for row in _stream_source("m-a-p/CodeFeedback-Filtered-Instruction", None, "train"):
            if got_cf >= CAP_CODEFEEDBACK or elapsed_h() >= MAX_RUN_HOURS - 1.1:
                break
            if str(row.get("lang", "")).lower() != "python":
                continue
            p = str(row.get("query", "")).strip()
            r = str(row.get("answer", "")).strip()
            if not verify_python_ast_strict(r, allow_raw_code=False):
                continue
            if len(judge_pool) < MAX_JUDGE_CANDIDATES:
                judge_pool.append(("coding_terminal", "m-a-p/CodeFeedback-Filtered-Instruction", p, r))
                got_cf += 1
            elif _add_direct("coding_terminal", "m-a-p/CodeFeedback-Filtered-Instruction", p, r):
                got_cf += 1
    except Exception as exc:
        print(f"[Stage2 v3] CodeFeedback stopped at {got_cf}: {exc}", flush=True)
    print(f"[Stage2 v3] CodeFeedback-Python: {got_cf:,}", flush=True)

    # 2.4 ise-uiuc/Magicoder-Evol-Instruct-110K (Python AST -> GPU judge pool)
    got_mag = 0
    try:
        for row in _stream_source("ise-uiuc/Magicoder-Evol-Instruct-110K", None, "train"):
            if got_mag >= CAP_MAGICODER or elapsed_h() >= MAX_RUN_HOURS - 1.0:
                break
            p = str(row.get("instruction", "")).strip()
            r = str(row.get("response", "")).strip()
            if not verify_python_ast_strict(r, allow_raw_code=False):
                continue
            if len(judge_pool) < MAX_JUDGE_CANDIDATES:
                judge_pool.append(("coding_terminal", "ise-uiuc/Magicoder-Evol-Instruct-110K", p, r))
                got_mag += 1
            elif _add_direct("coding_terminal", "ise-uiuc/Magicoder-Evol-Instruct-110K", p, r):
                got_mag += 1
    except Exception as exc:
        print(f"[Stage2 v3] Magicoder stopped at {got_mag}: {exc}", flush=True)
    print(f"[Stage2 v3] Magicoder-Python: {got_mag:,}", flush=True)

    # 2.5 open-r1/codeforces-cots (solutions_py_decontaminated + compact CoT condensation!)
    got_cfc = 0
    try:
        for row in _stream_source("open-r1/codeforces-cots", "solutions_py_decontaminated", "train"):
            if got_cfc >= CAP_CODEFORCES_COT or elapsed_h() >= MAX_RUN_HOURS - 0.9:
                break
            p = str(row.get("prompt", row.get("description", ""))).strip()
            r = condense_long_cot(str(row.get("generation", "")).strip(), max_chars=12000)
            if not verify_python_ast_strict(r, allow_raw_code=False):
                continue
            if _add_direct("coding_terminal", "open-r1/codeforces-cots:py_decontam", p, r):
                got_cfc += 1
    except Exception as exc:
        print(f"[Stage2 v3] codeforces-cots stopped at {got_cfc}: {exc}", flush=True)
    print(f"[Stage2 v3] codeforces-cots (condensed): {got_cfc:,}", flush=True)

    # 2.6 newfacade/LeetCodeDataset
    got_lc = 0
    try:
        for row in _stream_source("newfacade/LeetCodeDataset", None, "train"):
            if got_lc >= CAP_LEETCODE or elapsed_h() >= MAX_RUN_HOURS - 0.85:
                break
            p = str(row.get("query") or row.get("problem_description") or row.get("prompt") or "").strip()
            r = str(row.get("response") or row.get("completion") or "").strip()
            if not verify_python_ast_strict(r, allow_raw_code=True):
                continue
            if "```" not in r:
                r = f"```python\n{r}\n```"
            if _add_direct("coding_terminal", "newfacade/LeetCodeDataset", p, r):
                got_lc += 1
    except Exception as exc:
        print(f"[Stage2 v3] LeetCodeDataset stopped at {got_lc}: {exc}", flush=True)
    print(f"[Stage2 v3] LeetCodeDataset: {got_lc:,}", flush=True)

    # 2.7 SWE-bench/SWE-smith-trajectories (`tool` split, filter resolved==True)
    got_swe = 0
    try:
        for row in _stream_source("SWE-bench/SWE-smith-trajectories", None, "tool"):
            if got_swe >= CAP_SWESMITH or elapsed_h() >= MAX_RUN_HOURS - 0.8:
                break
            if not bool(row.get("resolved", False)):
                continue
            msgs = row.get("messages")
            if isinstance(msgs, str):
                try:
                    msgs = json.loads(msgs)
                except Exception:
                    continue
            if not isinstance(msgs, list) or len(msgs) < 2:
                continue
            user_parts = [str(m.get("content", "")).strip() for m in msgs if m.get("role") == "user"]
            asst_parts = [str(m.get("content", "")).strip() for m in msgs if m.get("role") == "assistant"]
            if not user_parts or not asst_parts:
                continue
            p = user_parts[0][:2500]
            r = "\n\n".join(a[:1800] for a in asst_parts[:6])[:12000]
            if _add_direct("coding_terminal", "SWE-bench/SWE-smith-trajectories:tool", p, r):
                got_swe += 1
    except Exception as exc:
        print(f"[Stage2 v3] SWE-smith stopped at {got_swe}: {exc}", flush=True)
    print(f"[Stage2 v3] SWE-smith resolved trajectories: {got_swe:,}", flush=True)

    # 2.8 AnishJoshi/nl2bash-custom (verified shell commands)
    got_bash = 0
    try:
        for row in _stream_source("AnishJoshi/nl2bash-custom", None, "train"):
            if got_bash >= CAP_NL2BASH or elapsed_h() >= MAX_RUN_HOURS - 0.75:
                break
            nl = str(row.get("nl_command", "")).strip()
            cmd = str(row.get("bash_code", "")).strip()
            if not verify_bash_command(cmd):
                continue
            if _add_direct("coding_terminal", "AnishJoshi/nl2bash-custom", f"Write the exact Linux bash command to: {nl}", f"```bash\n{cmd}\n```"):
                got_bash += 1
    except Exception as exc:
        print(f"[Stage2 v3] nl2bash stopped at {got_bash}: {exc}", flush=True)
    print(f"[Stage2 v3] nl2bash verified: {got_bash:,}", flush=True)

    # 2.9 nvidia/OpenMathReasoning (`tir` split, pass_rate_72b_tir >= 0.5, Python AST verified)
    got_tir = 0
    try:
        for row in _stream_source("nvidia/OpenMathReasoning", None, "tir"):
            if got_tir >= CAP_OPENMATH_TIR or elapsed_h() >= MAX_RUN_HOURS - 0.7:
                break
            pr72 = row.get("pass_rate_72b_tir")
            if pr72 is not None:
                try:
                    if float(pr72) < 0.5:
                        continue
                except (TypeError, ValueError):
                    pass
            p = str(row.get("problem", "")).strip()
            sol = condense_long_cot(str(row.get("generated_solution", "")).strip(), max_chars=12000)
            if not verify_python_ast_strict(sol, allow_raw_code=False, min_nodes=5, min_lines=2):
                continue
            if _add_direct("math_science", "nvidia/OpenMathReasoning:tir", p, sol):
                got_tir += 1
    except Exception as exc:
        print(f"[Stage2 v3] OpenMathReasoning:tir stopped at {got_tir}: {exc}", flush=True)
    print(f"[Stage2 v3] OpenMathReasoning TIR: {got_tir:,}", flush=True)

    # 2.10 Explicit OOD / Unanswerable Abstention Calibration Bank (2,000 records)
    ood_recs = build_ood_abstention_records(CAP_OOD_ABSTAIN)
    records.extend(ood_recs)
    print(f"[Stage2 v3] Added {len(ood_recs):,} explicit answerable=False OOD abstention pairs", flush=True)

    # =========================================================================
    # PHASE 3: 1-Token-Prefill GPU Anti-Slop Judge (Qwen/Qwen2.5-3B-Instruct FP16)
    # =========================================================================
    judge_kept = 0
    judge_scores_all: List[float] = []
    if judge_pool and elapsed_h() < MAX_RUN_HOURS - VIBECODER_BUDGET_HOURS:
        judge_id = "Qwen/Qwen2.5-3B-Instruct"
        print(f"[Judge P100] Loading {judge_id} FP16 to score {len(judge_pool):,} candidates...", flush=True)
        try:
            tok = AutoTokenizer.from_pretrained(judge_id)
            if tok.pad_token is None:
                tok.pad_token = tok.eos_token
            tok.padding_side = "left"
            j_model = AutoModelForCausalLM.from_pretrained(
                judge_id,
                torch_dtype=torch.float16 if device.type == "cuda" else torch.float32,
            ).to(device).eval()
            digit_ids = [tok.encode(str(d), add_special_tokens=False)[-1] for d in range(1, 6)]
            digit_vals = torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0], device=device, dtype=torch.float32)

            scored: List[Tuple[float, str, str, str, str]] = []
            j_bs = 16
            for st in range(0, len(judge_pool), j_bs):
                if elapsed_h() >= MAX_RUN_HOURS - VIBECODER_BUDGET_HOURS:
                    break
                chunk = judge_pool[st : st + j_bs]
                prompts = [
                    (
                        "Rate this coding/technical reply 1-5 for directness, accuracy, clean runnable code, "
                        "and zero robotic filler (1=slop/wrong, 5=crisp, expert, human-grade).\n"
                        f"User: {p[:420]}\nAssistant: {r[:900]}\nScore (1-5):"
                    )
                    for (_pil, _src, p, r) in chunk
                ]
                enc = tok(prompts, return_tensors="pt", padding=True, truncation=True, max_length=512).to(device)
                with torch.no_grad():
                    logits = j_model(**enc).logits[:, -1, digit_ids].float()
                    probs = torch.softmax(logits, dim=-1)
                    exp_sc = (probs * digit_vals).sum(dim=-1).cpu().tolist()
                for sc, (pil, src, p, r) in zip(exp_sc, chunk):
                    judge_scores_all.append(sc)
                    scored.append((sc, pil, src, p, r))
                if st > 0 and st % 3200 == 0:
                    print(f"[Judge P100] Scored {st:,}/{len(judge_pool):,} (mean={np.mean(judge_scores_all):.2f}) at {elapsed_h():.2f}h", flush=True)

            scored.sort(key=lambda x: x[0], reverse=True)
            for sc, pil, src, p, r in scored:
                if sc < MIN_JUDGE_SCORE and judge_kept >= int(len(scored) * 0.65):
                    break
                if _add_direct(pil, src, p, r, judge_score=sc):
                    judge_kept += 1

            del j_model, tok
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception as exc:
            print(f"[Judge P100] Fallback keep due to error: {exc}", flush=True)
            for pil, src, p, r in judge_pool:
                if _add_direct(pil, src, p, r):
                    judge_kept += 1
    else:
        for pil, src, p, r in judge_pool:
            if _add_direct(pil, src, p, r):
                judge_kept += 1

    # Write Phase 2/3 compressed JSONL.GZ
    out_gz = OUT_DIR / "stage2_v3_coding_terminal_math_55k.jsonl.gz"
    with gzip.open(out_gz, "wt", encoding="utf-8") as gz:
        for rec in records:
            gz.write(json.dumps(rec, ensure_ascii=False) + "\n")

    pillar_counts: Dict[str, int] = {}
    for rec in records:
        pillar_counts[rec["pillar"]] = pillar_counts.get(rec["pillar"], 0) + 1

    # =========================================================================
    # PHASE 4: Vibe-Coder, Web Design & 3D Three.js 5-Slice Curation (10K-15K)
    # =========================================================================
    vtc = _load_vibecoder_curator()
    for ds_id, _cfg, sp, _slices in vtc.HF_VIBECODER_SOURCES:
        assert_dataset_allowed(ds_id, sp)
    vc_target = max(VIBECODER_MIN_TRACES, min(VIBECODER_MAX_TRACES, VIBECODER_TARGET_TRACES))
    vc_out_gz = OUT_DIR / "stage2_vibecoder_v2.jsonl.gz"
    vc_remaining_h = max(0.05, min(VIBECODER_BUDGET_HOURS, MAX_RUN_HOURS - elapsed_h() - 0.05))
    print(
        f"[Phase 4 VibeCoder] Curating up to {vc_target:,} 5-slice traces -> {vc_out_gz.name} "
        f"(budget={vc_remaining_h:.2f}h, CPU static verifiers)...",
        flush=True,
    )
    vc_stats = vtc.curate_vibecoder_dataset(
        out_path=vc_out_gz,
        target_total=vc_target,
        enforce_target_range=True,
        live_hf=True,
        max_hours=vc_remaining_h,
    )
    print(
        f"[Phase 4 VibeCoder] Completed: {vc_stats['verified_written']:,} verified traces "
        f"({vc_stats['size_mb']:.2f} MB) | slices={vc_stats['slice_counts']}",
        flush=True,
    )

    # Phase 4B: Compact Agent / IFEval Hygiene 5-Slice Companion Artifact (CPU-only, <1 MB)
    aih = _load_agent_ifeval_hygiene()
    aih_out_gz = OUT_DIR / "stage2_agent_ifeval_hygiene.jsonl.gz"
    aih_stats = aih.curate_agent_ifeval_hygiene_dataset(
        out_path=aih_out_gz,
        target_total=AGENT_IFEVAL_TARGET_TRACES,
        seed=2026,
    )
    print(
        f"[Phase 4B Agent/IFEval Hygiene] Completed: {aih_stats['verified_written']:,} verified traces "
        f"({aih_stats['size_mb']:.3f} MB) | slices={aih_stats['slice_counts']}",
        flush=True,
    )

    manifest = {
        "schema": "pfrt_apex_3b_acc1_p100_upgrade_v2",
        "zero_contamination_verified": True,
        "blocked_eval_datasets": sorted(BLOCKED_EVAL_DATASETS),
        "vision_siglip_bank_v2_extra": {
            "file": bank_path.name,
            "index": idx_path.name,
            "total_tiles": total_tiles,
            "unique_pages": unique_pages,
            "bytes_per_tile": BYTES_PER_TILE,
            "bank_size_gib": round(byte_offset / (1024 ** 3), 3),
            "per_source_tiles": per_source_tiles,
        },
        "stage2_v3_coding_terminal_math": {
            "file": out_gz.name,
            "size_mb": round(out_gz.stat().st_size / (1024 ** 2), 2),
            "total_verified_traces": len(records),
            "pillar_counts": pillar_counts,
            "slop_openers_stripped": slop_stripped,
            "gpu_judge_scored": len(judge_scores_all),
            "gpu_judge_mean": round(float(np.mean(judge_scores_all)), 3) if judge_scores_all else None,
            "gpu_judge_kept": judge_kept,
        },
        "stage2_vibecoder_v2": {
            "file": vc_out_gz.name,
            "size_mb": vc_stats["size_mb"],
            "target_total": vc_stats["target_total"],
            "verified_written": vc_stats["verified_written"],
            "slice_counts": vc_stats["slice_counts"],
            "rejected_counts": vc_stats["rejected_counts"],
            "decontamination_hashes": vc_stats["decontamination_hashes"],
            "decontamination_shingles_8": vc_stats["decontamination_shingles"],
            "mean_est_tokens": vc_stats["mean_est_tokens"],
        },
        "stage2_agent_ifeval_hygiene": {
            "file": aih_out_gz.name,
            "size_mb": aih_stats["size_mb"],
            "target_total": aih_stats["target_total"],
            "verified_written": aih_stats["verified_written"],
            "slice_counts": aih_stats["slice_counts"],
            "decontamination_hashes": aih_stats["decontamination_hashes"],
        },
        "total_elapsed_h": round(elapsed_h(), 3),
    }
    (OUT_DIR / "acc1_upgrade_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Account 1 P100 High-Leverage Vision (+24K Tiles) & 58K+ Coding/Terminal/Math Upgrade")
    ap.add_argument("--dry-run", "--self-test", "--smoke-test", action="store_true")
    args = ap.parse_args()
    if args.dry_run:
        res = run_dry_run_verification()
        print(json.dumps(res, indent=2))
        if not res["passed"]:
            sys.exit(1)
        return
    run_p100_upgrade(args)


if __name__ == "__main__":
    main()
