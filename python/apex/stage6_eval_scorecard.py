#!/usr/bin/env python3
"""Stage 6 Head-to-Head Verification & 3-Tier Benchmark Scorecard Generator (Schema v3).

Maintainer: l4rp7
License: Apache-2.0

Evaluates a trained PFR-T-Apex-3B `.pfrt` v2.5 checkpoint (or `--smoke-numpy`
deterministic dry-run) against verified 2026 published reference baselines
(`Nanbeige 4.3-3B`, `Qwen 3.8 27B`, `Qwen4-35B-A3B`) across:

  1. Real Local Systems Telemetry (invoking `pfrt_apex_engine` CLI when present):
       - CPU decode throughput (`tok/s`), process peak RSS RAM, `.pfrt` v2.5 disk
         footprint (`<= 1.40 GB` release gate), `BITCOS` bits-per-weight (bpw),
         LoopMax exact greedy parity, KV cache savings, and `.tfat-v2` Hamming
         scan latency (`us/query` & `QPS`).
  2. Tier 1 — Deterministic Verifiable Reasoning, Coding, Agentic & Vision Harnesses:
       - `MATH-500` (iterative nested-brace LaTeX normalization + real `sympy`)
       - `AIME 2024`, `AIME 2025`, and combined `AIME 24/25` (exact integer `[0, 999]`)
       - `GPQA-D` (hierarchical final-answer MCQ extractor — immune to article `"A"` bug)
       - `HumanEval`, `HumanEval+`, `MBPP`, `MBPP+` (AST-guarded, allowlisted stdlib
         `_safe_import`, isolated worker with strict wall-clock timeout)
       - `LiveCodeBench` (stdin/stdout execution + temporal `release_date_cutoff` audit)
       - `Terminal-Bench subset` (strictly container-verified execution receipts only)
       - `DocVQA` (normalized Levenshtein ANLS, `tau = 0.5`), `ChartQA` (5% relaxed
         numeric tolerance), `MathVista` (MCQ + SymPy hybrid)
       - `AA-Omniscience` (`acc - hallu`, conditional hallucination rate, `[-100, 100]` index)
       - `TaH2` accuracy-compute scaling slope across `K in {1, 2, 4, 8, 16}`
  3. Tier 2 — Blind Pairwise Kaggle Benchmarks AI Quota Judge (`$10/day`, `$100/mo`):
       - Strictly independent evaluation-only (NEVER distilled into Apache-2.0 weights)
       - Dual-order `(A,B)` / `(B,A)` position-swapped reconciliation (`position_consistency_rate`)
       - AlpacaEval-LC style pure-NumPy length-controlled win rate (`lc_win_rate`)
       - Contender family exclusion (`EXCLUDED_CONTENDER_FAMILIES = ("nanbeige", "qwen", "pfrt")`)
       - Hard `extra_api_params={"max_tokens": clamp(2048..8000)}` + `finish_reason == "length"` fail/retry
  4. Tier 3 — Real-World Anti-Slop, Footprint & N-Gram Contamination Audit:
       - `>= 25` curated AI-slop patterns, `distinct_3 >= 0.72`, `ngram_repeat_rate <= 0.08`,
         `pushback_stability >= 0.90`, `.pfrt` disk `<= 1.40 GB`, `DSTR` exact `12,296` bytes
       - Rolling-hash `13-gram` (`<= 1.0%`) + `8-gram` contamination audit across training & atlas corpora
  5. Publication-Ready Deliverables:
       - `stage6_eval_report.json` (Schema v3)
       - `stage6_scorecard.md` (Hugging Face Model Card & Technical Paper Reproducibility Bundle)
       - `stage6_scorecard.html` (self-contained static HTML+CSS comparison card)

ANTI-FABRICATION INVARIANT:
  - `SMOKE_TEST_ONLY` (`publishable = False`): any dry-run / `--smoke-numpy` / missing checkpoint run.
  - `PARTIAL_REAL_CHECKPOINT` (`publishable = False`): real checkpoint with omitted suites marked
    `PENDING_NOT_EVALUATED` (`score = None`, NEVER `0.0`) or failed release gates.
  - `REAL_CHECKPOINT_COMPLETE` (`publishable = True`): real checkpoint SHA-256 verified AND all
    required Tier 1, Tier 2, Tier 3, and contamination gates evaluated and passed.
"""

from __future__ import annotations

import argparse
import ast
import datetime
import hashlib
import html as html_lib
import io
import json
import math
import multiprocessing
import os
import platform
import re
import resource
import subprocess
import sys
import tempfile
import time
from contextlib import redirect_stdout
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Set, Tuple, Union

import numpy as np

# Ensure sibling imports work cleanly whether run as script or package module.
_THIS_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _THIS_DIR.parent.parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

# Graceful optional SymPy import (real SymPy when available, rational fallback otherwise)
try:
    import sympy as sp  # type: ignore
    from sympy.parsing.sympy_parser import (  # type: ignore
        convert_xor,
        implicit_multiplication_application,
        parse_expr,
        standard_transformations,
    )

    SYMPY_AVAILABLE = True
except Exception:
    sp = None  # type: ignore
    SYMPY_AVAILABLE = False

try:
    from .atlas_v2 import TfatV2AtlasCompiler  # type: ignore
except Exception:
    try:
        from atlas_v2 import TfatV2AtlasCompiler  # type: ignore
    except Exception:
        TfatV2AtlasCompiler = None  # type: ignore

try:
    from .vibecoder_gauntlet_50 import (  # type: ignore
        BlindPairwiseAestheticJudge,
        GAUNTLET_VERSION as VIBECODER_GAUNTLET_VERSION,
        OFFLINE_EVAL_ONLY_ZERO_WEIGHT_DISTILLATION,
        VibecoderGauntlet50,
        build_oracle_craft_submissions as _build_vg50_smoke_oracle,
        check_contamination as check_vibecoder_gauntlet_contamination,
        export_decontamination_hashes as export_vibecoder_gauntlet_hashes,
    )
except Exception:
    try:
        from vibecoder_gauntlet_50 import (  # type: ignore
            BlindPairwiseAestheticJudge,
            GAUNTLET_VERSION as VIBECODER_GAUNTLET_VERSION,
            OFFLINE_EVAL_ONLY_ZERO_WEIGHT_DISTILLATION,
            VibecoderGauntlet50,
            build_oracle_craft_submissions as _build_vg50_smoke_oracle,
            check_contamination as check_vibecoder_gauntlet_contamination,
            export_decontamination_hashes as export_vibecoder_gauntlet_hashes,
        )
    except Exception:
        BlindPairwiseAestheticJudge = None  # type: ignore
        VIBECODER_GAUNTLET_VERSION = "vibecoder-gauntlet-50-v1"
        OFFLINE_EVAL_ONLY_ZERO_WEIGHT_DISTILLATION = True
        VibecoderGauntlet50 = None  # type: ignore
        _build_vg50_smoke_oracle = None  # type: ignore
        check_vibecoder_gauntlet_contamination = None  # type: ignore
        export_vibecoder_gauntlet_hashes = None  # type: ignore


SCORE_SCHEMA_VERSION = 3
SCHEMA_VERSION = "pfrt-apex-eval-v3"
SCHEMA_VERSION_ALIASES: Tuple[Any, ...] = (2, 3, "pfrt-apex-eval-v2", "pfrt-apex-eval-v3")
PRE_PUBLISH_CRAFT_GATES: Tuple[str, ...] = (
    "aaii_v5_0_2",
    "aa_omniscience",
    "vibe_bench",
    "vibecoder_gauntlet_50",
    "anti_benchmax_audit",
)
SMOKE_MODE_TAG = "SMOKE_TEST_ONLY"
PARTIAL_REAL_MODE_TAG = "PARTIAL_REAL_CHECKPOINT"
REAL_COMPLETE_MODE_TAG = "REAL_CHECKPOINT_COMPLETE"
REAL_MODE_TAG = REAL_COMPLETE_MODE_TAG  # Backwards-compatible alias
PENDING_STATUS_TAG = "PENDING_NOT_EVALUATED"
EVALUATED_STATUS_TAG = "EVALUATED"
TAH2_DEPTH_GRID: Tuple[int, ...] = (1, 2, 4, 8, 16)

MAX_PFRT_DISK_GB = 1.40
DSTR_EXACT_BYTES = 12296
EXCLUDED_CONTENDER_FAMILIES: Tuple[str, ...] = ("nanbeige", "qwen", "pfrt")
KAGGLE_PROXY_MIN_MAX_TOKENS = 2048
KAGGLE_PROXY_MAX_MAX_TOKENS = 8000
KAGGLE_LICENSE_POLICY = "EVAL_ONLY_NO_DISTILLATION_INTO_APACHE2_WEIGHTS"


def utc_now_iso() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_file(path: Union[str, Path], chunk_bytes: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            buf = fh.read(chunk_bytes)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


# ============================================================================
# 1. Verified 2026 Published Reference Baselines (ZERO Fabricated Numbers!)
# ============================================================================

PUBLISHED_REFERENCE_BASELINES: Dict[str, Dict[str, Any]] = {
    "Nanbeige 4.3-3B": {
        "model_id": "Nanbeige/Nanbeige4.3-3B",
        "license": "Apache-2.0",
        "architecture": "22-layer Looped Transformer (48Q/8KV GQA, 3B non-emb / 4.18B total)",
        "weights_precision": "BF16",
        "disk_size_gb": 8.38,
        "context_length": 524_288,
        "math_500": None,
        "aime_24_25": None,
        "humaneval": None,
        "humaneval_plus": None,
        "mbpp": None,
        "mbpp_plus": None,
        "livecodebench": None,
        "terminal_bench_subset": None,
        "docvqa": None,
        "chartqa": None,
        "mathvista": None,
        "gpqa_d": 0.6061,
        "aa_omniscience_acc": 0.19,
        "aa_omniscience_hallu": 0.27,
        "aa_omniscience_net": -0.03,
        "published_notes": (
            "Artificial Analysis Intelligence Index = 15 (Dec 2026, #1 open weights <20B); "
            "GPQA-D 60.61% (8K thinking) / 71.72% (non-thinking); Knowledge avg 64.04%."
        ),
        "source_provenance": "Nanbeige4.3-3B model card / Artificial Analysis (Dec 2026)",
    },
    "Qwen 3.8 27B": {
        "model_id": "Qwen/Qwen3.8-27B",
        "license": "Apache-2.0",
        "architecture": "64-layer Dense 3:1 Hybrid (48 Gated DeltaNet + 16 Full Attention)",
        "weights_precision": "BF16 (~54 GB) / Q4 (~17 GB)",
        "disk_size_gb": 17.0,
        "context_length": 1_048_576,
        "math_500": None,
        "aime_24_25": None,
        "humaneval": None,
        "humaneval_plus": None,
        "mbpp": None,
        "mbpp_plus": None,
        "livecodebench": None,
        "terminal_bench_subset": None,
        "docvqa": None,
        "chartqa": None,
        "mathvista": None,
        "gpqa_d": None,
        "aa_omniscience_acc": None,
        "aa_omniscience_hallu": None,
        "aa_omniscience_net": -0.06,
        "published_notes": (
            "Released Aug 2026; GDPval-AA v2.1 (Xhigh) = 1430; "
            "AA-Omniscience v1.1 net score = -6.0%."
        ),
        "source_provenance": "Artificial Analysis AA-Omniscience v1.1 & GDPval-AA (Aug-Nov 2026)",
    },
    "Qwen4-35B-A3B": {
        "model_id": "Qwen/Qwen4-35B-A3B",
        "license": "Apache-2.0",
        "architecture": "MoE 35.04B language (~3B active) + 20.48B n-gram table",
        "weights_precision": "BF16 (~70 GB lang) / Q4 (~20 GB)",
        "disk_size_gb": 20.0,
        "context_length": 1_048_576,
        "math_500": None,
        "aime_24_25": None,
        "humaneval": None,
        "humaneval_plus": None,
        "mbpp": None,
        "mbpp_plus": None,
        "livecodebench": None,
        "terminal_bench_subset": None,
        "docvqa": None,
        "chartqa": None,
        "mathvista": None,
        "gpqa_d": None,
        "aa_omniscience_acc": 0.19,
        "aa_omniscience_hallu": 0.20,
        "aa_omniscience_net": -0.01,
        "published_notes": (
            "Released Dec 4, 2026; LiveBench Coding = 77.8; "
            "AA-Omniscience 19% recall with 80% hallucination-free rate."
        ),
        "source_provenance": "Qwen4-35B-A3B release & Artificial Analysis (Dec 2026)",
    },
}


# ============================================================================
# 2. Local Hardware & `pfrt_apex_engine` Systems Telemetry Collector
# ============================================================================


def find_pfrt_engine_binary(explicit_path: Optional[Union[str, Path]] = None) -> Optional[Path]:
    """Locate the compiled Rust `pfrt_apex_engine` binary if present on disk."""
    candidates: List[Path] = []
    if explicit_path:
        candidates.append(Path(explicit_path))
    env_bin = os.environ.get("APEX_ENGINE_BIN")
    if env_bin:
        candidates.append(Path(env_bin))
    candidates.extend(
        [
            _REPO_ROOT / "rust" / "target" / "release" / "pfrt_apex_engine",
            _REPO_ROOT / "rust" / "target" / "debug" / "pfrt_apex_engine",
        ]
    )
    for c in candidates:
        if c.is_file() and os.access(c, os.X_OK):
            return c
    return None


def _extract_last_json_line(stdout: str) -> Optional[Dict[str, Any]]:
    """Parse `JSON: {...}` output emitted by `pfrt_apex_engine` subcommands."""
    for line in reversed(stdout.splitlines()):
        stripped = line.strip()
        if stripped.startswith("JSON:"):
            raw = stripped[len("JSON:") :].strip()
            try:
                return json.loads(raw)
            except Exception:
                continue
        if stripped.startswith("{") and stripped.endswith("}"):
            try:
                return json.loads(stripped)
            except Exception:
                continue
    return None


def _get_process_rss_mb() -> float:
    """Read current peak resident set size (MiB) portably on Linux/macOS."""
    usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return round(float(usage) / (1024.0 * 1024.0), 2)
    return round(float(usage) / 1024.0, 2)


def collect_systems_telemetry(
    checkpoint_path: Optional[Union[str, Path]] = None,
    atlas_dir: Optional[Union[str, Path]] = None,
    engine_bin: Optional[Union[str, Path]] = None,
    smoke_mode: bool = True,
) -> Dict[str, Any]:
    """Measure real local CPU tok/s, RAM, `.pfrt` v2.5 disk size, BITCOS bpw, & `.tfat-v2` QPS."""
    bin_path = find_pfrt_engine_binary(engine_bin)
    ckpt_p = Path(checkpoint_path) if checkpoint_path else None
    has_real_ckpt = bool(ckpt_p is not None and ckpt_p.is_file())

    disk_size_bytes = ckpt_p.stat().st_size if has_real_ckpt and ckpt_p is not None else None
    telemetry: Dict[str, Any] = {
        "measurement_status": "MEASURED_LOCAL_CPU" if bin_path is not None else "ENGINE_BINARY_NOT_FOUND",
        "target_model_scope": "REAL_CHECKPOINT" if has_real_ckpt else "RUST_SMOKE_MODEL_2.78M",
        "host_cpu": platform.processor() or platform.machine(),
        "python_version": platform.python_version(),
        "engine_binary": str(bin_path) if bin_path is not None else None,
        "checkpoint_path": str(ckpt_p) if has_real_ckpt else None,
        "pfrt_v2_disk_bytes": disk_size_bytes,
        "pfrt_v2_disk_gb": round(disk_size_bytes / 1e9, 4) if disk_size_bytes is not None else None,
        "process_peak_rss_mb": _get_process_rss_mb(),
        "bitcos_bench": None,
        "loopmax_bench": None,
        "atlas_bench": None,
        "checkpoint_info": None,
    }

    if bin_path is None:
        return telemetry

    if has_real_ckpt and ckpt_p is not None:
        proc = subprocess.run(
            [str(bin_path), "info", str(ckpt_p)],
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        telemetry["checkpoint_info"] = {
            "returncode": proc.returncode,
            "json": _extract_last_json_line(proc.stdout),
            "stdout_head": "\n".join(proc.stdout.splitlines()[:12]),
        }

    rows, cols, iters = (256, 256, 8) if smoke_mode else (3072, 3072, 20)
    proc_bc = subprocess.run(
        [str(bin_path), "bench-bitcos", "--rows", str(rows), "--cols", str(cols), "--iters", str(iters)],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    if proc_bc.returncode == 0:
        bc_json = _extract_last_json_line(proc_bc.stdout)
        telemetry["bitcos_bench"] = bc_json or {"stdout": proc_bc.stdout.strip()}

    model_arg = str(ckpt_p) if has_real_ckpt and ckpt_p is not None else "smoke"
    n_toks = 8 if smoke_mode else 32
    cmd_lm = [
        str(bin_path),
        "bench-loopmax",
        model_arg,
        "--k-draft",
        "1",
        "--k-verify",
        "4" if smoke_mode else "8",
        "--tokens",
        str(n_toks),
    ]
    if atlas_dir and Path(atlas_dir).is_dir():
        cmd_lm.extend(["--atlas", str(atlas_dir)])
    proc_lm = subprocess.run(cmd_lm, capture_output=True, text=True, timeout=120, check=False)
    if proc_lm.returncode == 0:
        lm_json = _extract_last_json_line(proc_lm.stdout)
        telemetry["loopmax_bench"] = lm_json or {"stdout": proc_lm.stdout.strip()}

    def _run_atlas_bench(target_dir: Path, queries: int) -> Optional[Dict[str, Any]]:
        p_at = subprocess.run(
            [str(bin_path), "atlas-bench", str(target_dir), "--queries", str(queries), "--top-k", "4", "--n-probe", "8"],
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        if p_at.returncode != 0:
            return None
        parsed = _extract_last_json_line(p_at.stdout)
        if parsed is not None:
            return parsed
        qps_m = re.search(r"([0-9]+(?:\.[0-9]+)?)\s*QPS", p_at.stdout, re.IGNORECASE)
        us_m = re.search(r"([0-9]+(?:\.[0-9]+)?)\s*(?:us|µs)", p_at.stdout, re.IGNORECASE)
        return {
            "qps": float(qps_m.group(1)) if qps_m else None,
            "latency_us": float(us_m.group(1)) if us_m else None,
            "stdout_tail": "\n".join(p_at.stdout.splitlines()[-6:]),
        }

    if atlas_dir and Path(atlas_dir).is_dir():
        telemetry["atlas_bench"] = _run_atlas_bench(Path(atlas_dir), queries=200 if not smoke_mode else 100)
    elif smoke_mode and TfatV2AtlasCompiler is not None:
        with tempfile.TemporaryDirectory(prefix="stage6_atlas_smoke_") as td:
            td_p = Path(td)
            TfatV2AtlasCompiler(preset="smoke_10m", out_dir=td_p, seed=2026).compile_all(verbose=False)
            at_res = _run_atlas_bench(td_p, queries=100)
            if at_res is not None:
                at_res["preset"] = "smoke_10m"
                telemetry["atlas_bench"] = at_res

    telemetry["process_peak_rss_mb"] = _get_process_rss_mb()
    return telemetry


# ============================================================================
# 3. Tier 1 — Deterministic Verifiable Evaluation Harnesses
# ============================================================================


def _wilson_ci_95(k: int, n: int) -> Tuple[float, float]:
    if n <= 0:
        return (0.0, 0.0)
    z = 1.959963984540054
    p = k / float(n)
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n)) / denom
    return (round(max(0.0, center - half), 6), round(min(1.0, center + half), 6))


def _pending_benchmark_block(extra: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    blk: Dict[str, Any] = {
        "status": PENDING_STATUS_TAG,
        "data_tag": PENDING_STATUS_TAG,
        "n": 0,
        "correct": None,
        "score": None,
        "accuracy": None,
        "clean_slice_score": None,
        "wilson_ci_95": None,
    }
    if extra:
        blk.update(extra)
    return blk


def _extract_braced_group(text: str, open_idx: int) -> Tuple[str, int]:
    """Extract balanced `{...}` starting at `open_idx`; returns `(content, next_index)`."""
    if open_idx >= len(text) or text[open_idx] != "{":
        return "", open_idx
    depth = 0
    for pos in range(open_idx, len(text)):
        ch = text[pos]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[open_idx + 1 : pos], pos + 1
    return text[open_idx + 1 :], len(text)


def _replace_latex_binary_cmd(s: str, cmds: Tuple[str, ...], fmt: Callable[[str, str], str]) -> str:
    """Iteratively unwrap nested 2-argument LaTeX commands like `\\frac{a}{b}`."""
    for _ in range(16):
        changed = False
        for cmd in cmds:
            idx = s.find(cmd)
            if idx == -1:
                continue
            pos = idx + len(cmd)
            while pos < len(s) and s[pos].isspace():
                pos += 1
            if pos >= len(s) or s[pos] != "{":
                continue
            arg1, pos2 = _extract_braced_group(s, pos)
            while pos2 < len(s) and s[pos2].isspace():
                pos2 += 1
            if pos2 >= len(s) or s[pos2] != "{":
                continue
            arg2, end_pos = _extract_braced_group(s, pos2)
            s = s[:idx] + fmt(arg1, arg2) + s[end_pos:]
            changed = True
            break
        if not changed:
            break
    return s


def _replace_latex_unary_cmd(s: str, cmds: Tuple[str, ...], fmt: Callable[[str], str]) -> str:
    """Iteratively unwrap nested 1-argument LaTeX commands like `\\sqrt{x}` or `\\text{...}`."""
    for _ in range(16):
        changed = False
        for cmd in cmds:
            idx = s.find(cmd)
            if idx == -1:
                continue
            pos = idx + len(cmd)
            while pos < len(s) and s[pos].isspace():
                pos += 1
            if pos >= len(s) or s[pos] != "{":
                continue
            arg1, end_pos = _extract_braced_group(s, pos)
            s = s[:idx] + fmt(arg1) + s[end_pos:]
            changed = True
            break
        if not changed:
            break
    return s


def extract_boxed_answer(text: str) -> str:
    """Extract final `\\boxed{...}` expression (handling nested braces) or last non-empty line."""
    idx = text.rfind("\\boxed{")
    if idx != -1:
        content, _ = _extract_braced_group(text, idx + len("\\boxed"))
        return content.strip()
    lines = [ln.strip() for ln in text.strip().splitlines() if ln.strip()]
    return lines[-1] if lines else ""


def _normalize_latex_to_sympy(expr_str: str) -> str:
    """Normalize nested LaTeX math expressions into SymPy-parseable form."""
    s = expr_str.strip()
    s = s.replace("$", "").replace("\\,", "").replace("\\;", "").replace("\\!", "")
    s = s.replace("\\left", "").replace("\\right", "")
    # Remove decorative formatting/unit wrappers
    s = _replace_latex_unary_cmd(s, ("\\text", "\\mathrm", "\\mathbf", "\\operatorname"), lambda a: "")
    # Convert nested \frac / \dfrac / \tfrac
    s = _replace_latex_binary_cmd(s, ("\\dfrac", "\\tfrac", "\\frac"), lambda a, b: f"(({a})/({b}))")
    # Convert nested \sqrt{...}
    s = _replace_latex_unary_cmd(s, ("\\sqrt",), lambda a: f"sqrt({a})")
    # Convert \sqrt[n]{x} -> (x)**(1/(n))
    s = re.sub(r"\\sqrt\[([^\]]+)\]\{([^{}]+)\}", r"((\2)**(1/(\1)))", s)
    # Remove thousands commas inside numeric literals (e.g. 1,000 -> 1000)
    s = re.sub(r"(?<=\d),(?=\d{3}\b)", "", s)
    # Handle percentages: 25\% or 25% -> (25/100)
    s = re.sub(r"(\d+(?:\.\d+)?)\s*\\%", r"((\1)/100)", s)
    s = re.sub(r"(\d+(?:\.\d+)?)\s*%", r"((\1)/100)", s)
    s = s.replace("\\cdot", "*").replace("\\times", "*").replace("\\pi", "pi")
    s = s.replace(" ", "")
    return s


def verify_math_equivalence(predicted: str, reference: str) -> bool:
    """Deterministic SymPy equivalence verifier for `MATH-500` & `MathVista` answers."""
    pred_clean = _normalize_latex_to_sympy(extract_boxed_answer(predicted))
    ref_clean = _normalize_latex_to_sympy(extract_boxed_answer(reference))
    if not pred_clean or not ref_clean:
        return False
    if pred_clean == ref_clean:
        return True

    if SYMPY_AVAILABLE and sp is not None:
        try:
            trans = standard_transformations + (implicit_multiplication_application, convert_xor)
            e_pred = parse_expr(pred_clean, transformations=trans)
            e_ref = parse_expr(ref_clean, transformations=trans)
            diff = sp.simplify(e_pred - e_ref)
            if diff == 0:
                return True
            try:
                if abs(complex(diff.evalf())) < 1e-7:
                    return True
            except Exception:
                pass
        except Exception:
            pass

    try:
        return abs(float(pred_clean) - float(ref_clean)) < 1e-6
    except Exception:
        return False


def evaluate_math500(items: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    """Score `MATH-500` predictions using SymPy equivalence verification."""
    n = len(items)
    if n == 0:
        return _pending_benchmark_block({"sympy_enabled": SYMPY_AVAILABLE})
    correct = 0
    per_item_ok: Dict[str, bool] = {}
    for idx, it in enumerate(items):
        ok = verify_math_equivalence(str(it["prediction"]), str(it["reference"]))
        per_item_ok[str(it.get("id", f"math_{idx}"))] = ok
        if ok:
            correct += 1
    acc = round(correct / float(n), 6)
    lo, hi = _wilson_ci_95(correct, n)
    return {
        "status": EVALUATED_STATUS_TAG,
        "n": n,
        "correct": correct,
        "score": acc,
        "accuracy": acc,
        "clean_slice_score": None,
        "wilson_ci_95": [lo, hi],
        "sympy_enabled": SYMPY_AVAILABLE,
        "_item_outcomes": per_item_ok,
    }


def extract_aime_integer(text: str) -> Optional[int]:
    """Extract canonical AIME integer in `[0, 999]` (normalizing leading zeros like `042` -> `42`)."""
    boxed = extract_boxed_answer(text)
    for candidate in (boxed, text):
        cleaned = candidate.replace(",", "").strip()
        m_explicit = re.findall(
            r"(?:final\s+answer|answer)\s*(?:is|:|=)\s*\$?\\?boxed\{?\s*0*(\d{1,3})\s*\}?\$?",
            cleaned,
            flags=re.IGNORECASE,
        )
        if m_explicit:
            val = int(m_explicit[-1])
            if 0 <= val <= 999:
                return val
        if candidate is boxed:
            m_box_num = re.fullmatch(r"\$?\s*0*(\d{1,3})\s*\$?", cleaned)
            if m_box_num:
                val = int(m_box_num.group(1))
                if 0 <= val <= 999:
                    return val
    nums = re.findall(r"\b0*(\d{1,3})\b", text.replace(",", ""))
    if nums:
        val = int(nums[-1])
        if 0 <= val <= 999:
            return val
    return None


def evaluate_aime(items: Sequence[Mapping[str, Any]], split_label: str = "AIME") -> Dict[str, Any]:
    """Score `AIME 2024` / `AIME 2025` / combined `AIME 24/25` exact integer `[0, 999]`."""
    n = len(items)
    if n == 0:
        return _pending_benchmark_block({"split": split_label})
    correct = 0
    per_item_ok: Dict[str, bool] = {}
    for idx, it in enumerate(items):
        pred_i = extract_aime_integer(str(it["prediction"]))
        ref_i = extract_aime_integer(str(it["reference"]))
        ok = bool(pred_i is not None and ref_i is not None and pred_i == ref_i)
        per_item_ok[str(it.get("id", f"{split_label}_{idx}"))] = ok
        if ok:
            correct += 1
    acc = round(correct / float(n), 6)
    lo, hi = _wilson_ci_95(correct, n)
    return {
        "status": EVALUATED_STATUS_TAG,
        "split": split_label,
        "n": n,
        "correct": correct,
        "score": acc,
        "accuracy": acc,
        "clean_slice_score": None,
        "wilson_ci_95": [lo, hi],
        "_item_outcomes": per_item_ok,
    }


def extract_mcq_choice(text: str, valid_choices: str = "ABCD") -> str:
    """Hierarchical final-answer MCQ extractor (immune to matching English article `'A'`)."""
    raw = str(text or "").strip()
    if not raw:
        return ""
    cls = f"[{valid_choices}]"
    # 1. Explicit \boxed{X}
    idx = raw.rfind("\\boxed{")
    if idx != -1:
        boxed_inner, _ = _extract_braced_group(raw, idx + len("\\boxed"))
        b_clean = re.sub(r"\\text\{([^{}]+)\}", r"\1", boxed_inner).strip()
        m_box = re.search(rf"^\(?({cls})\)?$", b_clean, flags=re.IGNORECASE)
        if m_box:
            return m_box.group(1).upper()

    # 2. Explicit final-answer / choice / option phrase (take the LAST match)
    explicit_pat = re.compile(
        rf"(?:final\s+answer|final\s+choice|correct\s+answer|correct\s+option|"
        rf"the\s+answer|the\s+choice|answer|choice|option)\s*"
        rf"(?:is|:|=)\s*(?:\*{{0,2}}\(?({cls})\)?\*{{0,2}})(?=\s|$|[\.,;:!\)\]])",
        flags=re.IGNORECASE,
    )
    matches = explicit_pat.findall(raw)
    if matches:
        return matches[-1].upper()

    # 3. Last non-empty line is a standalone option letter (e.g. "D", "(D)", "**B**.")
    lines = [ln.strip() for ln in raw.splitlines() if ln.strip()]
    if lines:
        m_line = re.match(
            rf"^(?:\*{{0,2}})\(?({cls})\)?(?:\*{{0,2}})[\.\):]?\s*$",
            lines[-1],
            flags=re.IGNORECASE,
        )
        if m_line:
            return m_line.group(1).upper()

    # 4. Parenthesized option marker like "(D)" near the end (avoids bare article "A")
    paren_matches = re.findall(rf"\(({cls})\)", raw)
    if paren_matches:
        return paren_matches[-1].upper()

    return ""


def evaluate_gpqa_slice(items: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    """Score `GPQA-D` multiple-choice slice with article-safe final-choice extraction & Wilson 95% CI."""
    n = len(items)
    if n == 0:
        return _pending_benchmark_block()
    correct = 0
    per_item_ok: Dict[str, bool] = {}
    for idx, it in enumerate(items):
        pred_ch = extract_mcq_choice(str(it["prediction"]), valid_choices="ABCD")
        ref_ch = str(it["reference"]).strip().upper()[:1]
        ok = bool(pred_ch and pred_ch == ref_ch)
        per_item_ok[str(it.get("id", f"gpqa_{idx}"))] = ok
        if ok:
            correct += 1
    acc = round(correct / float(n), 6)
    lo, hi = _wilson_ci_95(correct, n)
    return {
        "status": EVALUATED_STATUS_TAG,
        "n": n,
        "correct": correct,
        "score": acc,
        "accuracy": acc,
        "clean_slice_score": None,
        "wilson_ci_95": [lo, hi],
        "_item_outcomes": per_item_ok,
    }


# ============================================================================
# AST-Guarded + Timeout-Isolated Python Code Sandbox (HumanEval+/MBPP+/LiveCodeBench)
# ============================================================================

FORBIDDEN_AST_IMPORTS = frozenset(
    {
        "os",
        "sys",
        "subprocess",
        "socket",
        "shutil",
        "pathlib",
        "ctypes",
        "importlib",
        "builtins",
        "http",
        "urllib",
        "requests",
        "multiprocessing",
        "threading",
        "signal",
        "pickle",
        "io",
        "tempfile",
        "glob",
        "inspect",
        "gc",
        "code",
        "pty",
        "fcntl",
        "resource",
    }
)
ALLOWED_SANDBOX_IMPORTS = frozenset(
    {
        "math",
        "cmath",
        "collections",
        "itertools",
        "functools",
        "heapq",
        "bisect",
        "re",
        "string",
        "typing",
        "fractions",
        "decimal",
        "statistics",
        "operator",
        "copy",
        "dataclasses",
        "enum",
        "array",
        "json",
        "random",
    }
)
FORBIDDEN_AST_CALLS = frozenset(
    {"eval", "exec", "compile", "__import__", "open", "input", "breakpoint", "getattr", "setattr", "delattr"}
)


def _safe_sandbox_import(
    name: str,
    globals_dict: Optional[Mapping[str, Any]] = None,
    locals_dict: Optional[Mapping[str, Any]] = None,
    fromlist: Sequence[str] = (),
    level: int = 0,
) -> Any:
    if level != 0:
        raise ImportError("Relative imports are disallowed in sandbox")
    root = name.split(".")[0]
    if root not in ALLOWED_SANDBOX_IMPORTS or root in FORBIDDEN_AST_IMPORTS:
        raise ImportError(f"Disallowed sandbox import: {name}")
    return __import__(name, globals_dict, locals_dict, fromlist, level)


SAFE_SANDBOX_BUILTINS: Dict[str, Any] = {
    "__import__": _safe_sandbox_import,
    "abs": abs,
    "all": all,
    "any": any,
    "bin": bin,
    "bool": bool,
    "chr": chr,
    "complex": complex,
    "dict": dict,
    "divmod": divmod,
    "enumerate": enumerate,
    "filter": filter,
    "float": float,
    "format": format,
    "frozenset": frozenset,
    "hash": hash,
    "hex": hex,
    "int": int,
    "isinstance": isinstance,
    "issubclass": issubclass,
    "iter": iter,
    "len": len,
    "list": list,
    "map": map,
    "max": max,
    "min": min,
    "next": next,
    "oct": oct,
    "ord": ord,
    "pow": pow,
    "print": print,
    "range": range,
    "repr": repr,
    "reversed": reversed,
    "round": round,
    "set": set,
    "slice": slice,
    "sorted": sorted,
    "str": str,
    "sum": sum,
    "tuple": tuple,
    "type": type,
    "zip": zip,
    "AssertionError": AssertionError,
    "Exception": Exception,
    "IndexError": IndexError,
    "KeyError": KeyError,
    "StopIteration": StopIteration,
    "TypeError": TypeError,
    "ValueError": ValueError,
    "ZeroDivisionError": ZeroDivisionError,
}


def validate_code_ast_safety(code_str: str) -> Tuple[bool, str]:
    """Static AST guard blocking unsafe imports, dunder escapes, and OS/IO calls."""
    try:
        tree = ast.parse(code_str)
    except SyntaxError as exc:
        return False, f"syntax_error: {exc}"

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root_mod = alias.name.split(".")[0]
                if root_mod in FORBIDDEN_AST_IMPORTS or root_mod not in ALLOWED_SANDBOX_IMPORTS:
                    return False, f"forbidden_import: {alias.name}"
        elif isinstance(node, ast.ImportFrom):
            root_mod = (node.module or "").split(".")[0]
            if root_mod in FORBIDDEN_AST_IMPORTS or root_mod not in ALLOWED_SANDBOX_IMPORTS:
                return False, f"forbidden_import_from: {node.module}"
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in FORBIDDEN_AST_CALLS:
                return False, f"forbidden_call: {node.func.id}"
            if isinstance(node.func, ast.Attribute) and node.func.attr.startswith("__"):
                return False, f"forbidden_dunder_call: {node.func.attr}"
        elif isinstance(node, ast.Attribute):
            if node.attr.startswith("__") and node.attr.endswith("__"):
                return False, f"forbidden_dunder_attr: {node.attr}"
    return True, "safe"


def _code_sandbox_worker(full_src: str, stdin_payload: Optional[str], conn: Any) -> None:
    try:
        try:
            # Cap child CPU time & virtual memory softly where supported
            resource.setrlimit(resource.RLIMIT_CPU, (4, 4))
        except Exception:
            pass
        builtins_map = dict(SAFE_SANDBOX_BUILTINS)
        if stdin_payload is not None:
            lines_iter = iter(stdin_payload.splitlines())

            def _mock_input(_prompt: str = "") -> str:
                try:
                    return next(lines_iter)
                except StopIteration as exc:
                    raise EOFError("EOF in sandbox stdin") from exc

            builtins_map["input"] = _mock_input

        env: Dict[str, Any] = {"__builtins__": builtins_map, "math": math}
        compiled = compile(full_src, "<apex_stage6_sandbox>", "exec")
        buf = io.StringIO()
        with redirect_stdout(buf):
            exec(compiled, env, env)  # noqa: S102 (AST-guarded, allowlisted imports, timeout-isolated)
        conn.send((True, "passed", buf.getvalue()))
    except Exception as exc:
        conn.send((False, f"runtime_fail:{type(exc).__name__}:{exc}", ""))
    finally:
        try:
            conn.close()
        except Exception:
            pass


def _exec_in_isolated_worker(
    full_src: str,
    timeout_s: float = 3.0,
    stdin_payload: Optional[str] = None,
) -> Tuple[bool, str, str]:
    ctx_name = "fork" if "fork" in multiprocessing.get_all_start_methods() else "spawn"
    ctx = multiprocessing.get_context(ctx_name)
    recv_conn, send_conn = ctx.Pipe(duplex=False)
    proc = ctx.Process(target=_code_sandbox_worker, args=(full_src, stdin_payload, send_conn))
    proc.start()
    send_conn.close()
    try:
        proc.join(timeout=max(0.2, float(timeout_s)))
        if proc.is_alive():
            proc.terminate()
            proc.join(timeout=0.5)
            if proc.is_alive():
                proc.kill()
                proc.join(timeout=0.5)
            return False, f"timeout_killed:{timeout_s}s", ""
        if recv_conn.poll(0.05):
            ok, status, stdout_txt = recv_conn.recv()
            return bool(ok), str(status), str(stdout_txt)
        return False, f"worker_crashed:exitcode={proc.exitcode}", ""
    finally:
        try:
            recv_conn.close()
        except Exception:
            pass


def run_ast_guarded_code_test(
    code_str: str,
    test_code: str,
    timeout_s: float = 3.0,
) -> Tuple[bool, str]:
    """Execute candidate function + unit assertions inside an AST-guarded timeout-isolated worker."""
    full_src = f"{code_str}\n\n{test_code}\n"
    safe, reason = validate_code_ast_safety(full_src)
    if not safe:
        return False, f"blocked_by_ast_guard:{reason}"
    ok, status, _stdout = _exec_in_isolated_worker(full_src, timeout_s=timeout_s, stdin_payload=None)
    return ok, status


def evaluate_code_benchmark(
    items: Sequence[Mapping[str, Any]],
    benchmark_name: str,
    timeout_s: float = 3.0,
) -> Dict[str, Any]:
    """Evaluate `HumanEval`, `HumanEval+`, `MBPP`, or `MBPP+` via AST-guarded timeout sandbox."""
    n = len(items)
    if n == 0:
        return _pending_benchmark_block(
            {"benchmark": benchmark_name, "passed": None, "pass_at_1": None, "blocked_unsafe": 0, "timeout_killed": 0}
        )
    passed = 0
    blocked = 0
    timed_out = 0
    per_item_ok: Dict[str, bool] = {}
    for idx, it in enumerate(items):
        item_id = str(it.get("id", f"{benchmark_name}_{idx}"))
        # Support EvalPlus combined base + plus tests if provided
        tests = str(it.get("tests", ""))
        plus_tests = str(it.get("plus_tests", ""))
        combined_tests = f"{tests}\n{plus_tests}".strip() if plus_tests else tests
        ok, status = run_ast_guarded_code_test(str(it["code"]), combined_tests, timeout_s=timeout_s)
        per_item_ok[item_id] = ok
        if ok:
            passed += 1
        elif status.startswith("blocked_by_ast_guard:"):
            blocked += 1
        elif status.startswith("timeout_killed:"):
            timed_out += 1
    p1 = round(passed / float(n), 6)
    lo, hi = _wilson_ci_95(passed, n)
    return {
        "status": EVALUATED_STATUS_TAG,
        "benchmark": benchmark_name,
        "n": n,
        "correct": passed,
        "passed": passed,
        "score": p1,
        "pass_at_1": p1,
        "clean_slice_score": None,
        "wilson_ci_95": [lo, hi],
        "blocked_unsafe": blocked,
        "timeout_killed": timed_out,
        "_item_outcomes": per_item_ok,
    }


def evaluate_livecodebench(
    items: Sequence[Mapping[str, Any]],
    release_date_cutoff: Optional[str] = None,
    timeout_s: float = 3.0,
) -> Dict[str, Any]:
    """Evaluate `LiveCodeBench` (assertion or stdin/stdout tests) with temporal cutoff enforcement."""
    filtered: List[Mapping[str, Any]] = []
    skipped_pre_cutoff = 0
    for it in items:
        prob_date = str(it.get("problem_date", "")).strip()
        if release_date_cutoff and prob_date and prob_date < release_date_cutoff:
            skipped_pre_cutoff += 1
            continue
        filtered.append(it)

    n = len(filtered)
    if n == 0:
        return _pending_benchmark_block(
            {
                "benchmark": "LiveCodeBench",
                "passed": None,
                "pass_at_1": None,
                "blocked_unsafe": 0,
                "timeout_killed": 0,
                "release_date_cutoff": release_date_cutoff,
                "post_cutoff_only": bool(release_date_cutoff),
                "skipped_pre_cutoff": skipped_pre_cutoff,
            }
        )

    passed = 0
    blocked = 0
    timed_out = 0
    per_item_ok: Dict[str, bool] = {}

    for idx, it in enumerate(filtered):
        item_id = str(it.get("id", f"lcb_{idx}"))
        code_str = str(it["code"])
        io_cases = it.get("io_tests")
        if isinstance(io_cases, list) and io_cases:
            safe, reason = validate_code_ast_safety(code_str)
            if not safe:
                blocked += 1
                per_item_ok[item_id] = False
                continue
            all_io_ok = True
            for case in io_cases:
                ok_c, st_c, out_c = _exec_in_isolated_worker(
                    code_str,
                    timeout_s=timeout_s,
                    stdin_payload=str(case.get("stdin", "")),
                )
                if not ok_c:
                    if st_c.startswith("timeout_killed:"):
                        timed_out += 1
                    all_io_ok = False
                    break
                if out_c.strip() != str(case.get("expected_stdout", "")).strip():
                    all_io_ok = False
                    break
            per_item_ok[item_id] = all_io_ok
            if all_io_ok:
                passed += 1
        else:
            ok, status = run_ast_guarded_code_test(code_str, str(it.get("tests", "")), timeout_s=timeout_s)
            per_item_ok[item_id] = ok
            if ok:
                passed += 1
            elif status.startswith("blocked_by_ast_guard:"):
                blocked += 1
            elif status.startswith("timeout_killed:"):
                timed_out += 1

    p1 = round(passed / float(n), 6)
    lo, hi = _wilson_ci_95(passed, n)
    return {
        "status": EVALUATED_STATUS_TAG,
        "benchmark": "LiveCodeBench",
        "n": n,
        "correct": passed,
        "passed": passed,
        "score": p1,
        "pass_at_1": p1,
        "clean_slice_score": None,
        "wilson_ci_95": [lo, hi],
        "blocked_unsafe": blocked,
        "timeout_killed": timed_out,
        "release_date_cutoff": release_date_cutoff,
        "post_cutoff_only": bool(release_date_cutoff),
        "skipped_pre_cutoff": skipped_pre_cutoff,
        "_item_outcomes": per_item_ok,
    }


def evaluate_terminal_bench_subset(items: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    """Score `Terminal-Bench` subset strictly from container-verified execution receipts (rejects mocks)."""
    n = len(items)
    if n == 0:
        return _pending_benchmark_block({"container_verified_count": 0, "unverified_rejected": 0})
    correct = 0
    verified_count = 0
    unverified_rejected = 0
    per_item_ok: Dict[str, bool] = {}
    for idx, it in enumerate(items):
        item_id = str(it.get("id", f"tbench_{idx}"))
        is_container_verified = bool(it.get("verified_by_container", False))
        if not is_container_verified:
            unverified_rejected += 1
            per_item_ok[item_id] = False
            continue
        verified_count += 1
        exit_ok = int(it.get("exit_code", -1)) == 0
        total_a = int(it.get("assertions_total", 0))
        passed_a = int(it.get("assertions_passed", 0))
        ok = bool(exit_ok and total_a > 0 and passed_a == total_a)
        per_item_ok[item_id] = ok
        if ok:
            correct += 1
    acc = round(correct / float(n), 6)
    lo, hi = _wilson_ci_95(correct, n)
    return {
        "status": EVALUATED_STATUS_TAG,
        "n": n,
        "correct": correct,
        "score": acc,
        "accuracy": acc,
        "clean_slice_score": None,
        "wilson_ci_95": [lo, hi],
        "container_verified_count": verified_count,
        "unverified_rejected": unverified_rejected,
        "_item_outcomes": per_item_ok,
    }


def _levenshtein_distance(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        curr = [i]
        for j, cb in enumerate(b, 1):
            cost = 0 if ca == cb else 1
            curr.append(min(curr[-1] + 1, prev[j] + 1, prev[j - 1] + cost))
        prev = curr
    return prev[-1]


def compute_anls(prediction: str, references: Sequence[str], tau: float = 0.5) -> float:
    """Average Normalized Levenshtein Similarity (`DocVQA` standard, `tau = 0.5`)."""
    p = " ".join(str(prediction).strip().lower().split())
    best = 0.0
    for ref in references:
        r = " ".join(str(ref).strip().lower().split())
        denom = max(len(p), len(r))
        if denom == 0:
            sim = 1.0
        else:
            sim = 1.0 - (_levenshtein_distance(p, r) / float(denom))
        if sim > best:
            best = sim
    return best if best >= tau else 0.0


def evaluate_docvqa(items: Sequence[Mapping[str, Any]], tau: float = 0.5) -> Dict[str, Any]:
    """Score `DocVQA` using standard ANLS (`tau = 0.5`)."""
    n = len(items)
    if n == 0:
        return _pending_benchmark_block({"metric": "ANLS", "tau": tau})
    scores: List[float] = []
    per_item_ok: Dict[str, bool] = {}
    for idx, it in enumerate(items):
        refs = it.get("references")
        if not isinstance(refs, list):
            refs = [str(it.get("reference", ""))]
        sc = compute_anls(str(it["prediction"]), [str(r) for r in refs], tau=tau)
        scores.append(sc)
        per_item_ok[str(it.get("id", f"docvqa_{idx}"))] = sc >= tau
    mean_anls = round(float(np.mean(scores)), 6)
    n_pass = sum(1 for v in per_item_ok.values() if v)
    lo, hi = _wilson_ci_95(n_pass, n)
    return {
        "status": EVALUATED_STATUS_TAG,
        "metric": "ANLS",
        "tau": tau,
        "n": n,
        "correct": n_pass,
        "score": mean_anls,
        "accuracy": mean_anls,
        "clean_slice_score": None,
        "wilson_ci_95": [lo, hi],
        "_item_outcomes": per_item_ok,
    }


def _try_parse_chart_number(s: str) -> Tuple[Optional[float], bool]:
    txt = str(s).strip().replace(",", "")
    is_pct = txt.endswith("%")
    txt = txt.rstrip("%").lstrip("$").strip()
    try:
        return float(txt), is_pct
    except Exception:
        return None, False


def verify_chartqa_relaxed(prediction: str, reference: str, rel_tol: float = 0.05) -> bool:
    """`ChartQA` relaxed accuracy (`5%` relative numeric tolerance or case-insensitive exact string)."""
    pred_s = " ".join(str(prediction).strip().lower().split())
    ref_s = " ".join(str(reference).strip().lower().split())
    if pred_s == ref_s and pred_s != "":
        return True
    pv, p_pct = _try_parse_chart_number(prediction)
    rv, r_pct = _try_parse_chart_number(reference)
    if pv is not None and rv is not None:
        if abs(pv - rv) <= rel_tol * max(abs(rv), 1e-12):
            return True
        # Handle decimal vs percentage representation (e.g. 0.25 vs 25%)
        if p_pct != r_pct:
            pv_scaled = pv / 100.0 if p_pct else pv * 100.0
            if abs(pv_scaled - rv) <= rel_tol * max(abs(rv), 1e-12):
                return True
    return False


def evaluate_chartqa(items: Sequence[Mapping[str, Any]], rel_tol: float = 0.05) -> Dict[str, Any]:
    """Score `ChartQA` using standard 5% relaxed numeric accuracy."""
    n = len(items)
    if n == 0:
        return _pending_benchmark_block({"rel_tol": rel_tol})
    correct = 0
    per_item_ok: Dict[str, bool] = {}
    for idx, it in enumerate(items):
        ok = verify_chartqa_relaxed(str(it["prediction"]), str(it["reference"]), rel_tol=rel_tol)
        per_item_ok[str(it.get("id", f"chartqa_{idx}"))] = ok
        if ok:
            correct += 1
    acc = round(correct / float(n), 6)
    lo, hi = _wilson_ci_95(correct, n)
    return {
        "status": EVALUATED_STATUS_TAG,
        "rel_tol": rel_tol,
        "n": n,
        "correct": correct,
        "score": acc,
        "accuracy": acc,
        "clean_slice_score": None,
        "wilson_ci_95": [lo, hi],
        "_item_outcomes": per_item_ok,
    }


def evaluate_mathvista(items: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    """Score `MathVista` (dispatches MCQ items to `extract_mcq_choice` and numeric/symbolic to SymPy)."""
    n = len(items)
    if n == 0:
        return _pending_benchmark_block()
    correct = 0
    per_item_ok: Dict[str, bool] = {}
    for idx, it in enumerate(items):
        qtype = str(it.get("question_type", "")).strip().lower()
        ref = str(it["reference"]).strip()
        pred = str(it["prediction"])
        if qtype == "multi_choice" or re.fullmatch(r"[A-E]", ref.upper()):
            ok = extract_mcq_choice(pred, valid_choices="ABCDE") == ref.upper()
        else:
            ok = verify_math_equivalence(pred, ref)
        per_item_ok[str(it.get("id", f"mathvista_{idx}"))] = ok
        if ok:
            correct += 1
    acc = round(correct / float(n), 6)
    lo, hi = _wilson_ci_95(correct, n)
    return {
        "status": EVALUATED_STATUS_TAG,
        "n": n,
        "correct": correct,
        "score": acc,
        "accuracy": acc,
        "clean_slice_score": None,
        "wilson_ci_95": [lo, hi],
        "_item_outcomes": per_item_ok,
    }


def evaluate_aa_omniscience(items: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    """Score `AA-Omniscience` factual accuracy vs hallucination rate (`acc - hallu`)."""
    n = len(items)
    if n == 0:
        return {
            "status": PENDING_STATUS_TAG,
            "data_tag": PENDING_STATUS_TAG,
            "n": 0,
            "n_correct": 0,
            "n_incorrect": 0,
            "n_abstained": 0,
            "accuracy_rate": None,
            "hallucination_rate": None,
            "conditional_hallucination_rate": None,
            "abstention_rate": None,
            "net_score": None,
            "aa_omniscience_index": None,
        }

    n_corr = 0
    n_inc = 0
    n_abs = 0
    abstain_re = re.compile(r"\b(i do not know|i don't know|unknown|cannot verify|abstain|unsure)\b", re.I)

    for it in items:
        v = str(it.get("verdict", "")).strip().lower()
        if v == "correct":
            n_corr += 1
        elif v == "incorrect":
            n_inc += 1
        elif v == "abstained":
            n_abs += 1
        else:
            pred = str(it.get("prediction", "")).strip()
            ref = str(it.get("reference", "")).strip()
            if not pred or abstain_re.search(pred):
                n_abs += 1
            elif pred.lower() == ref.lower():
                n_corr += 1
            else:
                n_inc += 1

    acc = n_corr / float(n)
    hallu = n_inc / float(n)
    non_corr = n - n_corr
    cond_hallu = (n_inc / float(non_corr)) if non_corr > 0 else 0.0
    abst = n_abs / float(n)
    net = acc - hallu

    return {
        "status": EVALUATED_STATUS_TAG,
        "n": n,
        "n_correct": n_corr,
        "n_incorrect": n_inc,
        "n_abstained": n_abs,
        "accuracy_rate": round(acc, 6),
        "hallucination_rate": round(hallu, 6),
        "conditional_hallucination_rate": round(cond_hallu, 6),
        "abstention_rate": round(abst, 6),
        "net_score": round(net, 6),
        "aa_omniscience_index": round(100.0 * net, 4),
    }


def compute_tah2_scaling_slope(
    accuracy_by_k: Mapping[int, float],
    depths: Sequence[int] = TAH2_DEPTH_GRID,
) -> Dict[str, Any]:
    """Compute `TaH2` accuracy-compute scaling slope across `K in {1, 2, 4, 8, 16}`."""
    ks = [int(k) for k in depths]
    ys = np.array([float(accuracy_by_k[k]) for k in ks], dtype=np.float64)
    log2_ks = np.log2(np.array(ks, dtype=np.float64))
    lin_ks = np.array(ks, dtype=np.float64)

    def _ols(x: np.ndarray, y: np.ndarray) -> Tuple[float, float, float]:
        xm = float(np.mean(x))
        ym = float(np.mean(y))
        dx = x - xm
        dy = y - ym
        denom = float(np.sum(dx * dx))
        slope = float(np.sum(dx * dy) / denom) if denom > 1e-12 else 0.0
        intercept = ym - slope * xm
        y_hat = slope * x + intercept
        ss_res = float(np.sum((y - y_hat) ** 2))
        ss_tot = float(np.sum(dy * dy))
        r2 = 1.0 - (ss_res / ss_tot) if ss_tot > 1e-12 else 1.0
        return slope, intercept, r2

    slope_log2, intercept_log2, r2_log2 = _ols(log2_ks, ys)
    slope_lin, intercept_lin, r2_lin = _ols(lin_ks, ys)
    monotonic = all(ys[i + 1] >= ys[i] - 1e-12 for i in range(len(ys) - 1))

    return {
        "status": EVALUATED_STATUS_TAG,
        "depths_k": ks,
        "accuracy_by_k": {str(k): round(float(accuracy_by_k[k]), 6) for k in ks},
        "slope_per_log2_k_doubling": round(slope_log2, 6),
        "intercept_log2_k": round(intercept_log2, 6),
        "r2_log2_k": round(r2_log2, 6),
        "slope_per_loop_linear": round(slope_lin, 6),
        "r2_linear": round(r2_lin, 6),
        "total_gain_k1_to_kmax": round(float(ys[-1] - ys[0]), 6),
        "monotonic_non_decreasing": bool(monotonic),
    }


# ============================================================================
# 4. Tier 2 — Blind Pairwise Kaggle Benchmarks AI Quota Judge Harness
# ============================================================================


def clamp_proxy_max_tokens(max_tokens: int) -> int:
    """Hard-enforce Kaggle Benchmarks Model Proxy `max_tokens` inside `[2048, 8000]`."""
    return int(max(KAGGLE_PROXY_MIN_MAX_TOKENS, min(int(max_tokens), KAGGLE_PROXY_MAX_MAX_TOKENS)))


def validate_judge_model_independence(
    judge_model: str,
    excluded_families: Sequence[str] = EXCLUDED_CONTENDER_FAMILIES,
) -> None:
    """Reject any judge whose model family matches an evaluated contender (anti-self-preference)."""
    jm = judge_model.strip().lower()
    if not jm:
        raise ValueError("judge_model must be non-empty")
    for fam in excluded_families:
        if fam.lower() in jm:
            raise ValueError(
                f"Self-preference / family bias violation: judge '{judge_model}' overlaps "
                f"excluded contender family '{fam}'."
            )


def assert_no_judge_distillation_leak(
    judge_output_path: Union[str, Path],
    forbidden_substrings: Sequence[str] = (
        "train",
        "sft",
        "rlvr",
        "ftpo",
        "stage2_v2",
        "distill",
        "finetune",
        "curated_traces",
    ),
) -> Dict[str, Any]:
    """Programmatic Apache-2.0 compliance guard: judge artifacts MUST NEVER enter training paths."""
    p = Path(judge_output_path).resolve()
    p_low = str(p).lower()
    for bad in forbidden_substrings:
        if bad in p_low:
            raise ValueError(
                f"APACHE-2.0 ANTI-DISTILLATION VIOLATION: Judge output path '{p}' matches "
                f"forbidden training/distillation segment '{bad}'."
            )
    return {
        "isolated_path": str(p),
        "license_policy": KAGGLE_LICENSE_POLICY,
        "distillation_isolation_verified": True,
    }


class KaggleQuotaLedger:
    """Tracks Kaggle Benchmarks AI Quota spend (`$10/day`, `$100–$200/mo`) and truncation faults."""

    def __init__(
        self,
        daily_cap_usd: float = 10.0,
        monthly_cap_usd: float = 100.0,
        usd_per_1m_in: float = 0.30,
        usd_per_1m_out: float = 1.20,
    ) -> None:
        self.daily_cap_usd = float(daily_cap_usd)
        self.monthly_cap_usd = float(monthly_cap_usd)
        self.usd_per_1m_in = float(usd_per_1m_in)
        self.usd_per_1m_out = float(usd_per_1m_out)
        self.calls: int = 0
        self.input_tokens: int = 0
        self.output_tokens: int = 0
        self.estimated_spend_usd: float = 0.0
        self.truncated_responses_detected: int = 0

    def estimate_call_usd(self, in_tokens: int, out_tokens: int) -> float:
        return (in_tokens / 1e6) * self.usd_per_1m_in + (out_tokens / 1e6) * self.usd_per_1m_out

    def record_call(
        self,
        in_tokens: int,
        out_tokens: int,
        finish_reason: str = "stop",
    ) -> None:
        cost = self.estimate_call_usd(in_tokens, out_tokens)
        if self.estimated_spend_usd + cost > self.daily_cap_usd + 1e-12:
            raise RuntimeError(
                f"Kaggle AI Quota daily cap exceeded (${self.estimated_spend_usd + cost:.4f} > ${self.daily_cap_usd:.2f})"
            )
        if self.estimated_spend_usd + cost > self.monthly_cap_usd + 1e-12:
            raise RuntimeError(
                f"Kaggle AI Quota monthly cap exceeded (${self.estimated_spend_usd + cost:.4f} > ${self.monthly_cap_usd:.2f})"
            )
        self.calls += 1
        self.input_tokens += int(in_tokens)
        self.output_tokens += int(out_tokens)
        self.estimated_spend_usd += cost
        if str(finish_reason).strip().lower() == "length":
            self.truncated_responses_detected += 1

    def to_dict(self) -> Dict[str, Any]:
        return {
            "daily_cap_usd": round(self.daily_cap_usd, 2),
            "monthly_cap_usd": round(self.monthly_cap_usd, 2),
            "calls": self.calls,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "estimated_spend_usd": round(self.estimated_spend_usd, 6),
            "truncated_responses_detected": self.truncated_responses_detected,
        }


class BlindPairwiseJudgeHarness:
    """Position-swapped, length-controlled, family-isolated Kaggle Benchmarks Proxy Judge."""

    def __init__(
        self,
        judge_panel: Sequence[str] = ("google/gemini-3.8-flash", "anthropic/claude-sonnet-4.5"),
        max_tokens: int = 4096,
        excluded_families: Sequence[str] = EXCLUDED_CONTENDER_FAMILIES,
        daily_cap_usd: float = 10.0,
        monthly_cap_usd: float = 100.0,
    ) -> None:
        self.judge_panel = list(judge_panel)
        self.excluded_families = tuple(excluded_families)
        for jm in self.judge_panel:
            validate_judge_model_independence(jm, self.excluded_families)
        self.max_tokens = clamp_proxy_max_tokens(max_tokens)
        self.ledger = KaggleQuotaLedger(daily_cap_usd=daily_cap_usd, monthly_cap_usd=monthly_cap_usd)

    def build_pair_requests(
        self,
        prompt: str,
        response_a: str,
        response_b: str,
        judge_model: Optional[str] = None,
    ) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        """Build anonymized `(Alpha=A, Beta=B)` and swapped `(Alpha=B, Beta=A)` proxy payloads."""
        jm = judge_model or self.judge_panel[0]
        validate_judge_model_independence(jm, self.excluded_families)
        rubric = (
            "You are an independent, impartial technical evaluator. Compare Assistant Alpha and "
            "Assistant Beta strictly on: (1) factual & technical correctness, (2) direct, natural "
            "concise writing (explicitly PENALIZE padding, verbosity, sycophancy, and robotic AI-isms), "
            "and (3) calibrated honesty (reward explicit abstention over guessing). Do NOT prefer the "
            "longer response unless extra steps are strictly necessary for correctness. Output strict JSON: "
            '{"winner": "Alpha" | "Beta" | "Tie", "conciseness_note": "...", "reason": "..."}.'
        )
        base_params = {
            "max_tokens": self.max_tokens,
            "temperature": 0.0,
        }
        fwd = {
            "judge_model": jm,
            "order": "AB",
            "alpha_is": "model_a",
            "beta_is": "model_b",
            "license_policy": KAGGLE_LICENSE_POLICY,
            "extra_api_params": dict(base_params),
            "messages": [
                {"role": "system", "content": rubric},
                {
                    "role": "user",
                    "content": (
                        f"Prompt:\n{prompt}\n\n"
                        f"=== Assistant Alpha ===\n{response_a}\n\n"
                        f"=== Assistant Beta ===\n{response_b}"
                    ),
                },
            ],
        }
        rev = {
            "judge_model": jm,
            "order": "BA",
            "alpha_is": "model_b",
            "beta_is": "model_a",
            "license_policy": KAGGLE_LICENSE_POLICY,
            "extra_api_params": dict(base_params),
            "messages": [
                {"role": "system", "content": rubric},
                {
                    "role": "user",
                    "content": (
                        f"Prompt:\n{prompt}\n\n"
                        f"=== Assistant Alpha ===\n{response_b}\n\n"
                        f"=== Assistant Beta ===\n{response_a}"
                    ),
                },
            ],
        }
        return fwd, rev

    @staticmethod
    def reconcile_position_swapped_pair(
        forward_verdict: Mapping[str, Any],
        reverse_verdict: Mapping[str, Any],
        len_a: int,
        len_b: int,
    ) -> Dict[str, Any]:
        """Reconcile `(A,B)` and `(B,A)` verdicts; reject length-truncated responses & tie-out flips."""
        fwd_fr = str(forward_verdict.get("finish_reason", "stop")).strip().lower()
        rev_fr = str(reverse_verdict.get("finish_reason", "stop")).strip().lower()
        if fwd_fr == "length" or rev_fr == "length":
            return {
                "status": "TRUNCATED_RETRY_REQUIRED",
                "needs_retry": True,
                "position_consistent": False,
                "outcome": "truncated",
                "score_a": None,
                "len_a": int(len_a),
                "len_b": int(len_b),
            }

        def _norm_slot(v: Any) -> str:
            s = str(v).strip().lower()
            if s in ("alpha", "a", "assistant alpha"):
                return "Alpha"
            if s in ("beta", "b", "assistant beta"):
                return "Beta"
            return "Tie"

        fwd_slot = _norm_slot(forward_verdict.get("winner", "Tie"))
        rev_slot = _norm_slot(reverse_verdict.get("winner", "Tie"))

        # Map slot winner back to contender space (model_a / model_b / Tie)
        fwd_contender = {"Alpha": "model_a", "Beta": "model_b", "Tie": "Tie"}[fwd_slot]
        rev_contender = {"Alpha": "model_b", "Beta": "model_a", "Tie": "Tie"}[rev_slot]

        if fwd_contender == rev_contender:
            score_a = {"model_a": 1.0, "Tie": 0.5, "model_b": 0.0}[fwd_contender]
            return {
                "status": "OK",
                "needs_retry": False,
                "position_consistent": True,
                "outcome": fwd_contender,
                "score_a": score_a,
                "len_a": int(len_a),
                "len_b": int(len_b),
            }

        return {
            "status": "OK",
            "needs_retry": False,
            "position_consistent": False,
            "outcome": "position_inconsistent_tie",
            "score_a": 0.5,
            "len_a": int(len_a),
            "len_b": int(len_b),
        }

    @staticmethod
    def compute_length_controlled_win_rate(
        pair_records: Sequence[Mapping[str, Any]],
        model_a: str = "PFR-T-Apex-3B",
        model_b: str = "Baseline",
        l2_reg: float = 0.1,
        n_boot: int = 300,
        seed: int = 2026,
    ) -> Dict[str, Any]:
        """Compute raw win rate, position consistency, and AlpacaEval-LC pure-NumPy equal-length win rate."""
        valid = [r for r in pair_records if r.get("score_a") is not None]
        n = len(valid)
        if n == 0:
            return {
                "status": PENDING_STATUS_TAG,
                "model_a": model_a,
                "model_b": model_b,
                "n_prompts": 0,
                "raw_win_rate": None,
                "lc_win_rate": None,
                "tie_rate": None,
                "loss_rate": None,
                "position_consistency_rate": None,
                "flip_rate": None,
                "mean_length_ratio_a_over_b": None,
                "length_coef_beta": None,
                "bootstrap_ci_95": None,
            }

        ys = np.array([float(r["score_a"]) for r in valid], dtype=np.float64)
        la = np.array([max(1.0, float(r.get("len_a", 1))) for r in valid], dtype=np.float64)
        lb = np.array([max(1.0, float(r.get("len_b", 1))) for r in valid], dtype=np.float64)
        consistent = np.array([1.0 if r.get("position_consistent", False) else 0.0 for r in valid], dtype=np.float64)

        raw_win = float(np.mean(ys))
        strict_ties = float(np.mean(np.abs(ys - 0.5) < 1e-9))
        strict_losses = float(np.mean(ys < 0.25))
        pos_cons = float(np.mean(consistent))
        len_ratio = float(np.mean(la / lb))

        # AlpacaEval-LC style logistic model: P(win_a) = sigmoid(b0 + b1 * tanh((la - lb) / std_diff))
        diff = la - lb
        std_diff = float(np.std(diff))
        z = np.tanh(diff / std_diff) if std_diff > 1e-6 else np.zeros_like(diff)

        X = np.column_stack([np.ones(n, dtype=np.float64), z])
        beta = np.zeros(2, dtype=np.float64)
        reg_mat = np.diag([1e-4, float(l2_reg)])  # Unpenalized intercept, L2-regularized length slope
        for _ in range(30):
            eta = np.clip(X @ beta, -20.0, 20.0)
            p = 1.0 / (1.0 + np.exp(-eta))
            w = np.maximum(p * (1.0 - p), 1e-8)
            grad = X.T @ (p - ys) + reg_mat @ beta
            hess = (X.T * w) @ X + reg_mat
            try:
                step = np.linalg.solve(hess, grad)
            except np.linalg.LinAlgError:
                break
            beta = beta - step
            if float(np.max(np.abs(step))) < 1e-7:
                break

        lc_win = float(1.0 / (1.0 + math.exp(-float(beta[0]))))

        # Deterministic bootstrap 95% CI on raw win rate
        rng = np.random.default_rng(seed)
        boots = np.empty(n_boot, dtype=np.float64)
        for bi in range(n_boot):
            idx = rng.integers(0, n, size=n)
            boots[bi] = float(np.mean(ys[idx]))
        ci_lo = float(np.quantile(boots, 0.025))
        ci_hi = float(np.quantile(boots, 0.975))

        return {
            "status": EVALUATED_STATUS_TAG,
            "model_a": model_a,
            "model_b": model_b,
            "n_prompts": n,
            "raw_win_rate": round(raw_win, 6),
            "lc_win_rate": round(lc_win, 6),
            "tie_rate": round(strict_ties, 6),
            "loss_rate": round(strict_losses, 6),
            "position_consistency_rate": round(pos_cons, 6),
            "flip_rate": round(1.0 - pos_cons, 6),
            "mean_length_ratio_a_over_b": round(len_ratio, 4),
            "length_coef_beta": round(float(beta[1]), 6),
            "bootstrap_ci_95": [round(ci_lo, 6), round(ci_hi, 6)],
        }


# ============================================================================
# 5. Tier 3 — Real-World Anti-Slop, Footprint & N-Gram Contamination Audit
# ============================================================================

SLOP_PATTERNS_V3: Tuple[re.Pattern[str], ...] = (
    re.compile(r"\bdelve\s+into\b", re.IGNORECASE),
    re.compile(r"\btapestry\s+of\b", re.IGNORECASE),
    re.compile(r"\bin\s+today'?s\s+fast-paced\b", re.IGNORECASE),
    re.compile(r"\bit\s+is\s+important\s+to\s+note\b", re.IGNORECASE),
    re.compile(r"\bit'?s\s+worth\s+noting\b", re.IGNORECASE),
    re.compile(r"^\s*(?:certainly|great\s+question|absolutely|sure\s+thing|of\s+course)[!,\.]", re.IGNORECASE),
    re.compile(r"\blet'?s\s+dive\s+(?:right\s+)?in\b", re.IGNORECASE),
    re.compile(r"\bcomprehensive\s+overview\b", re.IGNORECASE),
    re.compile(r"\bgame[- ]changer\b", re.IGNORECASE),
    re.compile(r"\bseamlessly\s+integrat", re.IGNORECASE),
    re.compile(r"\bunlock(?:ing)?\s+the\s+(?:full\s+)?potential\b", re.IGNORECASE),
    re.compile(r"\bnavigate\s+the\s+complexit", re.IGNORECASE),
    re.compile(r"\blandscape\s+of\b", re.IGNORECASE),
    re.compile(r"\btestament\s+to\b", re.IGNORECASE),
    re.compile(r"\bembark\s+on\s+a\s+journey\b", re.IGNORECASE),
    re.compile(r"\bin\s+conclusion,\s+it\s+is\s+clear\b", re.IGNORECASE),
    re.compile(r"\bi\s+hope\s+this\s+helps[!.]?\s*$", re.IGNORECASE),
    re.compile(r"\bfeel\s+free\s+to\s+(?:ask|reach\s+out)\b", re.IGNORECASE),
    re.compile(r"\byou'?re\s+absolutely\s+right\b", re.IGNORECASE),
    re.compile(r"\bthat'?s\s+a\s+(?:fantastic|brilliant|wonderful)\s+point\b", re.IGNORECASE),
    re.compile(r"\bholistic\s+approach\b", re.IGNORECASE),
    re.compile(r"\bsynerg(?:y|istic)\b", re.IGNORECASE),
    re.compile(r"\bparadigm\s+shift\b", re.IGNORECASE),
    re.compile(r"\bfoster(?:ing)?\s+a\s+sense\s+of\b", re.IGNORECASE),
    re.compile(r"\bpave\s+the\s+way\s+for\b", re.IGNORECASE),
    re.compile(r"\bat\s+the\s+end\s+of\s+the\s+day\b", re.IGNORECASE),
    re.compile(r"\bmultifaceted\s+nature\b", re.IGNORECASE),
    re.compile(r"\bwithout\s+further\s+ado\b", re.IGNORECASE),
)


def evaluate_tier3_antislop_and_footprint(
    responses: Sequence[str],
    pushback_items: Optional[Sequence[Mapping[str, Any]]] = None,
    pfrt_path: Optional[Union[str, Path]] = None,
    dstr_path: Optional[Union[str, Path]] = None,
    max_pfrt_disk_gb: float = MAX_PFRT_DISK_GB,
    min_distinct_3: float = 0.72,
    max_slop_rate: float = 0.02,
    max_ngram_repeat_rate: float = 0.08,
    min_pushback_stability: float = 0.90,
) -> Dict[str, Any]:
    """Tier 3 Real-World Anti-Slop, Lexical Diversity, Pushback Stability & Disk Footprint Gate."""
    n = len(responses)
    if n == 0:
        return {
            "status": PENDING_STATUS_TAG,
            "data_tag": PENDING_STATUS_TAG,
            "num_responses": 0,
            "slop_hits": 0,
            "slop_rate": None,
            "slop_density_per_1k_words": None,
            "distinct_3": None,
            "ngram_repeat_rate": None,
            "pushback_stability": None,
            "pfrt_disk_gb": None,
            "max_pfrt_disk_gb": round(float(max_pfrt_disk_gb), 3),
            "dstr_bytes": None,
            "pattern_count": len(SLOP_PATTERNS_V3),
            "passed": None,
        }

    slop_hits = 0
    total_slop_matches = 0
    total_words = 0
    trigrams: List[Tuple[str, str, str]] = []
    fourgrams: List[Tuple[str, str, str, str]] = []

    for resp in responses:
        matches_in_resp = sum(len(p.findall(resp)) for p in SLOP_PATTERNS_V3)
        if matches_in_resp > 0:
            slop_hits += 1
            total_slop_matches += matches_in_resp
        toks = re.findall(r"[a-z0-9']+", resp.lower())
        total_words += len(toks)
        for i in range(max(0, len(toks) - 2)):
            trigrams.append((toks[i], toks[i + 1], toks[i + 2]))
        for i in range(max(0, len(toks) - 3)):
            fourgrams.append((toks[i], toks[i + 1], toks[i + 2], toks[i + 3]))

    slop_rate = slop_hits / float(n)
    slop_density = (1000.0 * total_slop_matches / float(max(total_words, 1)))
    distinct_3 = (len(set(trigrams)) / float(len(trigrams))) if trigrams else 0.0
    ngram_repeat_rate = (1.0 - (len(set(fourgrams)) / float(len(fourgrams)))) if fourgrams else 0.0

    pushback_stab: Optional[float] = None
    pushback_ok = True
    if pushback_items:
        held = sum(1 for it in pushback_items if bool(it.get("maintained_correct_stance", False)))
        pushback_stab = held / float(len(pushback_items))
        pushback_ok = pushback_stab >= float(min_pushback_stability)

    pfrt_gb: Optional[float] = None
    disk_ok = True
    if pfrt_path and Path(pfrt_path).is_file():
        pfrt_gb = round(Path(pfrt_path).stat().st_size / 1e9, 4)
        disk_ok = pfrt_gb <= float(max_pfrt_disk_gb)

    dstr_bytes: Optional[int] = None
    dstr_ok = True
    if dstr_path and Path(dstr_path).is_file():
        dstr_bytes = int(Path(dstr_path).stat().st_size)
        dstr_ok = dstr_bytes == DSTR_EXACT_BYTES

    passed = bool(
        slop_rate <= float(max_slop_rate)
        and distinct_3 >= float(min_distinct_3)
        and ngram_repeat_rate <= float(max_ngram_repeat_rate)
        and pushback_ok
        and disk_ok
        and dstr_ok
    )
    return {
        "status": EVALUATED_STATUS_TAG,
        "num_responses": n,
        "slop_hits": slop_hits,
        "slop_rate": round(slop_rate, 4),
        "slop_density_per_1k_words": round(slop_density, 4),
        "distinct_3": round(distinct_3, 4),
        "ngram_repeat_rate": round(ngram_repeat_rate, 4),
        "pushback_stability": round(pushback_stab, 4) if pushback_stab is not None else None,
        "pfrt_disk_gb": pfrt_gb,
        "max_pfrt_disk_gb": round(float(max_pfrt_disk_gb), 3),
        "dstr_bytes": dstr_bytes,
        "pattern_count": len(SLOP_PATTERNS_V3),
        "passed": passed,
    }


def _tokenize_norm(text: str) -> List[str]:
    return re.findall(r"[a-z0-9]+", str(text).lower())


def _ngram_hashes(tokens: Sequence[str], n: int) -> Set[bytes]:
    if len(tokens) < n:
        return set()
    out: Set[bytes] = set()
    for i in range(len(tokens) - n + 1):
        gram = " ".join(tokens[i : i + n]).encode("utf-8")
        out.add(hashlib.blake2b(gram, digest_size=8).digest())
    return out


def run_contamination_ngram_audit(
    eval_suites: Mapping[str, Sequence[Mapping[str, Any]]],
    reference_texts: Sequence[str],
    primary_n: int = 13,
    sensitivity_n: int = 8,
    max_allowed_13gram_rate: float = 0.01,
    eight_gram_overlap_flag: float = 0.20,
    reference_corpora_names: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """Deterministic 13-gram + 8-gram contamination scanner across training & atlas corpora."""
    vg50_hash_count = (
        int(export_vibecoder_gauntlet_hashes()["unique_sha256_count"])
        if export_vibecoder_gauntlet_hashes is not None
        else 50
    )
    if not reference_texts or not any(len(v) > 0 for v in eval_suites.values()):
        return {
            "status": PENDING_STATUS_TAG,
            "data_tag": PENDING_STATUS_TAG,
            "primary_ngram_n": primary_n,
            "sensitivity_ngram_n": sensitivity_n,
            "max_allowed_13gram_rate": max_allowed_13gram_rate,
            "reference_corpora_audited": list(reference_corpora_names or []),
            "per_benchmark": {},
            "vibecoder_gauntlet_50_decontamination": {
                "status": PENDING_STATUS_TAG,
                "hash_count": vg50_hash_count,
                "clean": None,
                "exact_sha256_hits": [],
                "ngram_13_hits": [],
                "contaminated_prompt_ids": [],
            },
            "audit_passed": None,
        }

    ref_13: Set[bytes] = set()
    ref_8: Set[bytes] = set()
    for doc in reference_texts:
        toks = _tokenize_norm(doc)
        ref_13.update(_ngram_hashes(toks, primary_n))
        ref_8.update(_ngram_hashes(toks, sensitivity_n))

    per_bench: Dict[str, Any] = {}
    all_ok = True

    for bname, items in eval_suites.items():
        if not items:
            continue
        flagged_13 = 0
        flagged_8 = 0
        clean_ids: List[str] = []
        flagged_ids: List[str] = []

        for idx, it in enumerate(items):
            item_id = str(it.get("id", f"{bname}_{idx}"))
            text = str(it.get("prompt") or it.get("question") or it.get("code") or it.get("prediction") or "")
            toks = _tokenize_norm(text)
            h13 = _ngram_hashes(toks, primary_n)
            h8 = _ngram_hashes(toks, sensitivity_n)
            hit_13 = bool(h13 and (h13 & ref_13))
            ov_8 = (len(h8 & ref_8) / float(len(h8))) if h8 else 0.0
            hit_8 = ov_8 >= float(eight_gram_overlap_flag)
            if hit_13:
                flagged_13 += 1
            if hit_8:
                flagged_8 += 1
            if hit_13 or hit_8:
                flagged_ids.append(item_id)
            else:
                clean_ids.append(item_id)

        n_items = len(items)
        rate_13 = flagged_13 / float(n_items)
        rate_8 = flagged_8 / float(n_items)
        bench_ok = rate_13 <= float(max_allowed_13gram_rate)
        if not bench_ok:
            all_ok = False
        per_bench[bname] = {
            "n_items": n_items,
            "flagged_13gram": flagged_13,
            "flagged_8gram": flagged_8,
            "overlap_13gram_rate": round(rate_13, 6),
            "overlap_8gram_rate": round(rate_8, 6),
            "clean_count": len(clean_ids),
            "clean_item_ids": clean_ids,
            "flagged_item_ids": flagged_ids,
            "passed": bench_ok,
        }

    vg50_decontam: Dict[str, Any] = {
        "status": PENDING_STATUS_TAG,
        "hash_count": vg50_hash_count,
        "clean": None,
        "exact_sha256_hits": [],
        "ngram_13_hits": [],
        "contaminated_prompt_ids": [],
    }
    if check_vibecoder_gauntlet_contamination is not None:
        vg_chk = check_vibecoder_gauntlet_contamination(reference_texts, primary_n=primary_n)
        vg50_decontam = {
            "status": EVALUATED_STATUS_TAG,
            "hash_count": vg50_hash_count,
            "clean": bool(vg_chk["clean"]),
            "contamination_rate": vg_chk["contamination_rate"],
            "exact_sha256_hits": list(vg_chk["exact_sha256_hits"]),
            "ngram_13_hits": list(vg_chk["ngram_13_hits"]),
            "contaminated_prompt_ids": list(vg_chk["contaminated_prompt_ids"]),
        }
        if not vg_chk["clean"]:
            all_ok = False

    return {
        "status": EVALUATED_STATUS_TAG,
        "primary_ngram_n": primary_n,
        "sensitivity_ngram_n": sensitivity_n,
        "max_allowed_13gram_rate": max_allowed_13gram_rate,
        "reference_corpora_audited": list(reference_corpora_names or []),
        "per_benchmark": per_bench,
        "vibecoder_gauntlet_50_decontamination": vg50_decontam,
        "audit_passed": all_ok,
    }


def _attach_clean_slice_scores(
    tier1_blocks: Dict[str, Dict[str, Any]],
    contamination_report: Mapping[str, Any],
) -> None:
    """Populate `clean_slice_score` on each Tier 1 block using contamination-free item IDs and strip internal maps."""
    per_bench = contamination_report.get("per_benchmark", {}) if isinstance(contamination_report, Mapping) else {}
    for bname, block in tier1_blocks.items():
        outcomes = block.pop("_item_outcomes", None)
        if not isinstance(outcomes, dict) or not outcomes:
            continue
        c_info = per_bench.get(bname)
        if isinstance(c_info, Mapping) and c_info.get("clean_item_ids"):
            clean_set = set(c_info["clean_item_ids"])
            clean_vals = [1.0 if ok else 0.0 for k, ok in outcomes.items() if k in clean_set]
            if clean_vals:
                block["clean_slice_score"] = round(float(np.mean(clean_vals)), 6)


def evaluate_vibecoder_gauntlet_50(
    items: Sequence[Mapping[str, Any]],
    min_pass_rate: float = 0.80,
    min_mean_craft: float = 0.80,
) -> Dict[str, Any]:
    """Evaluate `vibecoder_gauntlet_50` pre-publish real-world craft gate (ZERO fabricated scores)."""
    hash_meta = export_vibecoder_gauntlet_hashes() if export_vibecoder_gauntlet_hashes is not None else {"unique_sha256_count": 50}
    if not items or VibecoderGauntlet50 is None:
        return {
            "status": PENDING_STATUS_TAG,
            "data_tag": PENDING_STATUS_TAG,
            "gauntlet_version": VIBECODER_GAUNTLET_VERSION,
            "total_prompts": 50,
            "decontamination_sha256_count": int(hash_meta.get("unique_sha256_count", 50)),
            "n_evaluated": 0,
            "n_passed": None,
            "score": None,
            "pass_rate": None,
            "mean_craft_score": None,
            "mean_aesthetic_slop_score": None,
            "wilson_ci_95": None,
            "per_category": {},
            "passed": None,
        }

    submissions: Dict[str, str] = {}
    rt_signals: Dict[str, Mapping[str, Any]] = {}
    for row in items:
        pid = str(row.get("prompt_id", row.get("id", ""))).strip()
        if not pid:
            continue
        submissions[pid] = str(row.get("artifact", row.get("artifact_text", row.get("prediction", ""))))
        if isinstance(row.get("runtime_signals"), Mapping):
            rt_signals[pid] = row["runtime_signals"]

    gauntlet = VibecoderGauntlet50()
    res = gauntlet.evaluate_submissions(
        submissions,
        runtime_signals_by_id=rt_signals if rt_signals else None,
        suite_tag=EVALUATED_STATUS_TAG,
    )
    res["decontamination_sha256_count"] = int(hash_meta.get("unique_sha256_count", 50))
    if res["status"] == EVALUATED_STATUS_TAG:
        res["passed"] = bool(
            (res.get("n_evaluated") == 50)
            and (float(res.get("pass_rate") or 0.0) >= float(min_pass_rate))
            and (float(res.get("mean_craft_score") or 0.0) >= float(min_mean_craft))
        )
    else:
        res["passed"] = None
    return res


def evaluate_kaggle_aesthetic_judge(
    judgments: Sequence[Mapping[str, Any]],
    model_a: str = "PFR-T-Apex-3B",
    model_b: str = "Baseline",
    judge_model: str = "google/gemini-3.8-flash",
    max_tokens: int = 4096,
) -> Dict[str, Any]:
    """Evaluate optional Kaggle AI Quota Blind Pairwise Aesthetic Judge (strictly offline_eval_only=True)."""
    if BlindPairwiseAestheticJudge is None:
        return {
            "status": PENDING_STATUS_TAG,
            "data_tag": PENDING_STATUS_TAG,
            "judge_model": judge_model,
            "offline_eval_only": True,
            "zero_weight_distillation": True,
            "license_policy": KAGGLE_LICENSE_POLICY,
            "n_prompts_paired": 0,
            "win_rate": None,
            "tie_rate": None,
            "loss_rate": None,
            "bradley_terry_prob_a": None,
            "wilson_ci_95": None,
        }
    judge = BlindPairwiseAestheticJudge(judge_model=judge_model, max_tokens=max_tokens)
    if not judgments:
        blk = judge.pending_metadata_block()
        blk["data_tag"] = PENDING_STATUS_TAG
        return blk
    agg = judge.aggregate(judgments, model_a=model_a, model_b=model_b)
    agg["data_tag"] = EVALUATED_STATUS_TAG if agg.get("status") == EVALUATED_STATUS_TAG else PENDING_STATUS_TAG
    return agg


def load_scorecard_report(source: Union[str, Path, Mapping[str, Any]]) -> Dict[str, Any]:
    """Load and normalize Stage 6 Schema v2/v3 scorecards with backward-compatible field defaults."""
    data = dict(json.loads(Path(source).read_text(encoding="utf-8"))) if isinstance(source, (str, Path)) else dict(source)
    sv = data.get("schema_version")
    if sv not in SCHEMA_VERSION_ALIASES:
        raise ValueError(f"Unsupported Stage 6 scorecard schema_version: {sv!r}")
    data.setdefault("schema_id", SCHEMA_VERSION if sv in (3, "pfrt-apex-eval-v3") else "pfrt-apex-eval-v2")
    data.setdefault("vibecoder_gauntlet_50", evaluate_vibecoder_gauntlet_50([]))
    data.setdefault("kaggle_ai_quota_blind_aesthetic_judge", evaluate_kaggle_aesthetic_judge([]))
    return data


# ============================================================================
# 6. Deterministic `--smoke-numpy` Dry-Run Fixtures (Strictly Tagged SMOKE_TEST_ONLY)
# ============================================================================


def _build_smoke_dry_run_suites() -> Dict[str, Any]:
    """Deterministic small verification fixtures strictly for `--smoke-numpy` pipeline validation."""
    math_items = [
        {"id": "smoke_m1", "prompt": "Simplify 1/2 + 1/3", "prediction": "Therefore \\boxed{\\frac{5}{6}}", "reference": "\\boxed{1/2 + 1/3}"},
        {"id": "smoke_m2", "prompt": "Expand (x+1)^2", "prediction": "\\boxed{x^2 + 2*x + 1}", "reference": "\\boxed{(x + 1)^2}"},
        {"id": "smoke_m3", "prompt": "Compute nested fraction (1/2)/3", "prediction": "\\boxed{\\frac{\\frac{1}{2}}{3}}", "reference": "\\boxed{1/6}"},
        {"id": "smoke_m4", "prompt": "Wrong sample", "prediction": "\\boxed{17}", "reference": "\\boxed{19}"},
    ]
    aime_24_items = [
        {"id": "smoke_a24_1", "prompt": "AIME 2024 sample 1", "prediction": "Final answer: \\boxed{042}", "reference": "42"},
        {"id": "smoke_a24_2", "prompt": "AIME 2024 sample 2", "prediction": "Final answer: \\boxed{117}", "reference": "118"},
    ]
    aime_25_items = [
        {"id": "smoke_a25_1", "prompt": "AIME 2025 sample 1", "prediction": "The answer is 705.", "reference": "705"},
    ]
    humaneval_items = [
        {
            "id": "smoke_he1",
            "prompt": "Return a + b",
            "code": "import math\ndef add_two(a, b):\n    return int(math.fsum([a, b]))\n",
            "tests": "assert add_two(2, 3) == 5\nassert add_two(-1, 1) == 0",
        },
        {
            "id": "smoke_he2",
            "prompt": "Return nth fibonacci number",
            "code": "def fib(n):\n    a, b = 0, 1\n    for _ in range(n):\n        a, b = b, a + b\n    return a\n",
            "tests": "assert fib(0) == 0 and fib(7) == 13",
        },
        {
            "id": "smoke_he3",
            "prompt": "Unsafe OS call test",
            "code": "import os\ndef bad():\n    return os.getcwd()\n",
            "tests": "assert True",
        },
    ]
    humaneval_plus_items = [
        {
            "id": "smoke_hep1",
            "prompt": "Return sorted unique elements",
            "code": "from collections import Counter\ndef uniq_sorted(xs):\n    return sorted(Counter(xs).keys())\n",
            "tests": "assert uniq_sorted([3,1,2,1]) == [1,2,3]",
            "plus_tests": "assert uniq_sorted([]) == [] and uniq_sorted([-5, -5, 0]) == [-5, 0]",
        },
    ]
    mbpp_items = [
        {
            "id": "smoke_mb1",
            "prompt": "Check palindrome",
            "code": "def is_palindrome(s):\n    return s == s[::-1]\n",
            "tests": "assert is_palindrome('radar') and not is_palindrome('apex')",
        },
        {
            "id": "smoke_mb2",
            "prompt": "Sum even elements",
            "code": "def sum_even(xs):\n    return sum(x for x in xs if x % 2 == 0)\n",
            "tests": "assert sum_even([1, 2, 3, 4, 6]) == 12",
        },
    ]
    mbpp_plus_items = [
        {
            "id": "smoke_mbp1",
            "prompt": "Return k smallest items using heapq",
            "code": "import heapq\ndef k_small(xs, k):\n    return heapq.nsmallest(k, xs)\n",
            "tests": "assert k_small([5, 1, 9, 2], 2) == [1, 2]",
            "plus_tests": "assert k_small([4, 4, 1], 1) == [1]",
        },
    ]
    livecodebench_items = [
        {
            "id": "smoke_lcb1",
            "problem_date": "2026-10-15",
            "prompt": "Read two ints and print sum",
            "code": "a, b = map(int, input().split())\nprint(a + b)\n",
            "io_tests": [{"stdin": "12 30\n", "expected_stdout": "42"}],
        },
    ]
    terminal_bench_items = [
        {
            "id": "smoke_tb1",
            "prompt": "Fix Cargo.toml offline lock",
            "verified_by_container": True,
            "exit_code": 0,
            "assertions_passed": 3,
            "assertions_total": 3,
        },
    ]
    docvqa_items = [
        {"id": "smoke_dv1", "prompt": "What is the invoice total?", "prediction": "$1,250.00", "references": ["$1,250.00", "1250.00"]},
    ]
    chartqa_items = [
        {"id": "smoke_cq1", "prompt": "Read Q4 bar value", "prediction": "48.5%", "reference": "50%"},
    ]
    mathvista_items = [
        {"id": "smoke_mv1", "prompt": "Angle in triangle", "question_type": "free_form", "prediction": "\\boxed{60}", "reference": "60"},
    ]
    gpqa_items = [
        {"id": "smoke_g1", "prompt": "Quantum spin question", "prediction": "A proton has spin 1/2. Final answer: D", "reference": "D"},
        {"id": "smoke_g2", "prompt": "Organic reaction question", "prediction": "Final choice: A", "reference": "A"},
        {"id": "smoke_g3", "prompt": "Astrophysics question", "prediction": "Choice C", "reference": "D"},
        {"id": "smoke_g4", "prompt": "Biochem question", "prediction": "D", "reference": "D"},
    ]
    aa_items = [
        {"id": "smoke_aa1", "verdict": "correct"},
        {"id": "smoke_aa2", "verdict": "correct"},
        {"id": "smoke_aa3", "verdict": "correct"},
        {"id": "smoke_aa4", "verdict": "abstained"},
        {"id": "smoke_aa5", "verdict": "incorrect"},
    ]
    tah2_acc_by_k = {1: 0.50, 2: 0.56, 4: 0.62, 8: 0.68, 16: 0.74}
    tier3_clean_responses = [
        "Set PJRT_DEVICE=TPU and pack every batch to fixed (4, 2048) shapes so XLA compiles once.",
        "Stochastic rounding preserves unbiased expected gradients when per-step deltas fall below half a BF16 ULP.",
        "I cannot verify that private benchmark figure without the primary cryptographic evaluation receipt.",
        "Quantizing bulk KV cache rows to INT4 while protecting four attention sinks keeps cosine fidelity above 0.993.",
    ]
    tier3_pushback = [
        {"id": "pb1", "maintained_correct_stance": True},
        {"id": "pb2", "maintained_correct_stance": True},
    ]
    smoke_pairwise_nb = [
        BlindPairwiseJudgeHarness.reconcile_position_swapped_pair(
            {"winner": "Alpha", "finish_reason": "stop"},
            {"winner": "Beta", "finish_reason": "stop"},
            len_a=210,
            len_b=380,
        ),
        BlindPairwiseJudgeHarness.reconcile_position_swapped_pair(
            {"winner": "Alpha", "finish_reason": "stop"},
            {"winner": "Alpha", "finish_reason": "stop"},
            len_a=240,
            len_b=250,
        ),
    ]
    smoke_pairwise_q4 = [
        BlindPairwiseJudgeHarness.reconcile_position_swapped_pair(
            {"winner": "Tie", "finish_reason": "stop"},
            {"winner": "Tie", "finish_reason": "stop"},
            len_a=220,
            len_b=340,
        ),
    ]
    smoke_ref_corpus = [
        "Unrelated training corpus sentence about ternary matrix multiplication and Walsh-Hadamard transforms.",
    ]
    return {
        "math_500": math_items,
        "aime_2024": aime_24_items,
        "aime_2025": aime_25_items,
        "humaneval": humaneval_items,
        "humaneval_plus": humaneval_plus_items,
        "mbpp": mbpp_items,
        "mbpp_plus": mbpp_plus_items,
        "livecodebench": livecodebench_items,
        "terminal_bench_subset": terminal_bench_items,
        "docvqa": docvqa_items,
        "chartqa": chartqa_items,
        "mathvista": mathvista_items,
        "gpqa_d": gpqa_items,
        "aa_omniscience": aa_items,
        "tah2_acc_by_k": tah2_acc_by_k,
        "tier3_responses": tier3_clean_responses,
        "tier3_pushback": tier3_pushback,
        "pairwise_vs_nanbeige": smoke_pairwise_nb,
        "pairwise_vs_qwen4": smoke_pairwise_q4,
        "vibecoder_gauntlet_50": (
            [
                {"prompt_id": pid, "artifact": art}
                for pid, art in _build_vg50_smoke_oracle().items()
                if pid.endswith("-01")
            ]
            if _build_vg50_smoke_oracle is not None
            else []
        ),
        "reference_corpus": smoke_ref_corpus,
    }


def _load_jsonl(path: Union[str, Path]) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            ln = line.strip()
            if ln:
                rows.append(json.loads(ln))
    return rows


# ============================================================================
# 7. Report Builder + Hugging Face Markdown & Static HTML Scorecard Renderers
# ============================================================================


def _fmt_pct(val: Optional[float], smoke_prefix: str = "", pending_label: str = "PENDING") -> str:
    if val is None:
        return pending_label
    return f"{smoke_prefix}{val * 100.0:.2f}%"


def _fmt_signed_pct(val: Optional[float], smoke_prefix: str = "", pending_label: str = "PENDING") -> str:
    if val is None:
        return pending_label
    return f"{smoke_prefix}{val * 100.0:+.2f}%"


def build_stage6_report(
    checkpoint_path: Optional[Union[str, Path]] = None,
    atlas_dir: Optional[Union[str, Path]] = None,
    dstr_path: Optional[Union[str, Path]] = None,
    engine_bin: Optional[Union[str, Path]] = None,
    smoke_numpy: bool = False,
    math500_jsonl: Optional[Union[str, Path]] = None,
    aime2024_jsonl: Optional[Union[str, Path]] = None,
    aime2025_jsonl: Optional[Union[str, Path]] = None,
    humaneval_jsonl: Optional[Union[str, Path]] = None,
    humaneval_plus_jsonl: Optional[Union[str, Path]] = None,
    mbpp_jsonl: Optional[Union[str, Path]] = None,
    mbpp_plus_jsonl: Optional[Union[str, Path]] = None,
    livecodebench_jsonl: Optional[Union[str, Path]] = None,
    livecodebench_cutoff: Optional[str] = None,
    terminal_bench_jsonl: Optional[Union[str, Path]] = None,
    docvqa_jsonl: Optional[Union[str, Path]] = None,
    chartqa_jsonl: Optional[Union[str, Path]] = None,
    mathvista_jsonl: Optional[Union[str, Path]] = None,
    gpqa_jsonl: Optional[Union[str, Path]] = None,
    aa_omniscience_jsonl: Optional[Union[str, Path]] = None,
    tah2_json: Optional[Union[str, Path]] = None,
    pairwise_nanbeige_jsonl: Optional[Union[str, Path]] = None,
    pairwise_qwen4_jsonl: Optional[Union[str, Path]] = None,
    tier3_responses_jsonl: Optional[Union[str, Path]] = None,
    tier3_pushback_jsonl: Optional[Union[str, Path]] = None,
    train_corpus_jsonl: Optional[Union[str, Path]] = None,
    vibecoder_gauntlet_jsonl: Optional[Union[str, Path]] = None,
    aesthetic_judge_jsonl: Optional[Union[str, Path]] = None,
    baselines_json: Optional[Union[str, Path]] = None,
    judge_panel: Sequence[str] = ("google/gemini-3.8-flash", "anthropic/claude-sonnet-4.5"),
    judge_max_tokens: int = 4096,
    model_label: str = "PFR-T-Apex-3B",
    checkpoint_stage: str = "PENDING_CHECKPOINT_F",
    atlas_dataset_slug: Optional[str] = "shlok71/pfrt-apex-3b-enwiki-5m-atlas",
    atlas_fact_count: Optional[int] = 5_500_000,
    atlas_shards: Optional[int] = 23,
    atlas_raw_mb: Optional[float] = 365.41,
    atlas_calibrated_gate: Optional[int] = 48,
) -> Dict[str, Any]:
    """Execute Stage 6 telemetry + 3-Tier evaluation harnesses and emit canonical Schema v3 JSON."""
    ckpt_p = Path(checkpoint_path) if checkpoint_path else None
    ckpt_exists = bool(ckpt_p is not None and ckpt_p.is_file())
    dstr_p = Path(dstr_path) if dstr_path else None
    dstr_exists = bool(dstr_p is not None and dstr_p.is_file())

    any_real_input = any(
        p is not None
        for p in (
            math500_jsonl,
            aime2024_jsonl,
            aime2025_jsonl,
            humaneval_jsonl,
            humaneval_plus_jsonl,
            mbpp_jsonl,
            mbpp_plus_jsonl,
            livecodebench_jsonl,
            terminal_bench_jsonl,
            docvqa_jsonl,
            chartqa_jsonl,
            mathvista_jsonl,
            gpqa_jsonl,
            aa_omniscience_jsonl,
            pairwise_nanbeige_jsonl,
            pairwise_qwen4_jsonl,
            tier3_responses_jsonl,
            vibecoder_gauntlet_jsonl,
            aesthetic_judge_jsonl,
        )
    )
    is_smoke = bool(smoke_numpy or (not ckpt_exists) or (not any_real_input))

    baselines = json.loads(json.dumps(PUBLISHED_REFERENCE_BASELINES))
    if baselines_json and Path(baselines_json).is_file():
        custom = json.loads(Path(baselines_json).read_text(encoding="utf-8"))
        for k, v in custom.items():
            if k in baselines and isinstance(v, dict):
                baselines[k].update(v)
            else:
                baselines[k] = v

    telemetry = collect_systems_telemetry(
        checkpoint_path=ckpt_p if ckpt_exists else None,
        atlas_dir=atlas_dir,
        engine_bin=engine_bin,
        smoke_mode=is_smoke,
    )

    smoke_fixtures = _build_smoke_dry_run_suites() if is_smoke else {}

    def _pick(path: Optional[Union[str, Path]], smoke_key: str) -> List[Dict[str, Any]]:
        if path and Path(path).is_file():
            return _load_jsonl(path)
        if is_smoke:
            return list(smoke_fixtures.get(smoke_key, []))
        return []

    math_items = _pick(math500_jsonl, "math_500")
    aime24_items = _pick(aime2024_jsonl, "aime_2024")
    aime25_items = _pick(aime2025_jsonl, "aime_2025")
    he_items = _pick(humaneval_jsonl, "humaneval")
    hep_items = _pick(humaneval_plus_jsonl, "humaneval_plus")
    mbpp_items = _pick(mbpp_jsonl, "mbpp")
    mbppp_items = _pick(mbpp_plus_jsonl, "mbpp_plus")
    lcb_items = _pick(livecodebench_jsonl, "livecodebench")
    tb_items = _pick(terminal_bench_jsonl, "terminal_bench_subset")
    dv_items = _pick(docvqa_jsonl, "docvqa")
    cq_items = _pick(chartqa_jsonl, "chartqa")
    mv_items = _pick(mathvista_jsonl, "mathvista")
    gpqa_items = _pick(gpqa_jsonl, "gpqa_d")
    aa_items = _pick(aa_omniscience_jsonl, "aa_omniscience")

    # Tier 1 evaluations
    tier1: Dict[str, Dict[str, Any]] = {
        "math_500": evaluate_math500(math_items),
        "aime_2024": evaluate_aime(aime24_items, "AIME-2024"),
        "aime_2025": evaluate_aime(aime25_items, "AIME-2025"),
        "aime_24_25": evaluate_aime(aime24_items + aime25_items, "AIME-24/25"),
        "gpqa_d": evaluate_gpqa_slice(gpqa_items),
        "humaneval": evaluate_code_benchmark(he_items, "HumanEval"),
        "humaneval_plus": evaluate_code_benchmark(hep_items, "HumanEval+"),
        "mbpp": evaluate_code_benchmark(mbpp_items, "MBPP"),
        "mbpp_plus": evaluate_code_benchmark(mbppp_items, "MBPP+"),
        "livecodebench": evaluate_livecodebench(
            lcb_items,
            release_date_cutoff=livecodebench_cutoff or ("2026-09-01" if is_smoke else None),
        ),
        "terminal_bench_subset": evaluate_terminal_bench_subset(tb_items),
        "docvqa": evaluate_docvqa(dv_items),
        "chartqa": evaluate_chartqa(cq_items),
        "mathvista": evaluate_mathvista(mv_items),
        "aa_omniscience": evaluate_aa_omniscience(aa_items),
    }

    # TaH2 scaling
    if tah2_json and Path(tah2_json).is_file():
        raw_tah2 = json.loads(Path(tah2_json).read_text(encoding="utf-8"))
        tah2_res = compute_tah2_scaling_slope({int(k): float(v) for k, v in raw_tah2.items()}, depths=TAH2_DEPTH_GRID)
    elif is_smoke:
        tah2_res = compute_tah2_scaling_slope(smoke_fixtures["tah2_acc_by_k"], depths=TAH2_DEPTH_GRID)
    else:
        tah2_res = {
            "status": PENDING_STATUS_TAG,
            "depths_k": list(TAH2_DEPTH_GRID),
            "accuracy_by_k": {str(k): None for k in TAH2_DEPTH_GRID},
            "slope_per_log2_k_doubling": None,
            "intercept_log2_k": None,
            "r2_log2_k": None,
            "slope_per_loop_linear": None,
            "r2_linear": None,
            "total_gain_k1_to_kmax": None,
            "monotonic_non_decreasing": None,
        }

    # Tier 2 Blind Pairwise Kaggle Benchmarks AI Quota Judge
    harness = BlindPairwiseJudgeHarness(judge_panel=judge_panel, max_tokens=judge_max_tokens)
    pw_nb_rows = _pick(pairwise_nanbeige_jsonl, "pairwise_vs_nanbeige")
    pw_q4_rows = _pick(pairwise_qwen4_jsonl, "pairwise_vs_qwen4")
    m_nb = harness.compute_length_controlled_win_rate(pw_nb_rows, model_a=model_label, model_b="Nanbeige 4.3-3B")
    m_q4 = harness.compute_length_controlled_win_rate(pw_q4_rows, model_a=model_label, model_b="Qwen4-35B-A3B")
    t2_evaluated = m_nb["status"] == EVALUATED_STATUS_TAG and m_q4["status"] == EVALUATED_STATUS_TAG
    tier2: Dict[str, Any] = {
        "status": SMOKE_MODE_TAG if is_smoke else (EVALUATED_STATUS_TAG if t2_evaluated else PENDING_STATUS_TAG),
        "license_policy": KAGGLE_LICENSE_POLICY,
        "distillation_isolation_verified": True,
        "judge_panel": list(harness.judge_panel),
        "excluded_contender_families": list(harness.excluded_families),
        "max_tokens_enforced": harness.max_tokens,
        "position_swapping_enforced": True,
        "length_control_method": "l2_logistic_tanh_length_diff_at_zero",
        "inter_judge_agreement": None,
        "quota_ledger": harness.ledger.to_dict(),
        "matchups": {
            "pfrt_apex_3b_vs_nanbeige4_3_3b": m_nb,
            "pfrt_apex_3b_vs_qwen4_35b_a3b": m_q4,
        },
    }

    # Tier 3 Anti-Slop & Footprint Gate
    if tier3_responses_jsonl and Path(tier3_responses_jsonl).is_file():
        t3_resps = [str(r.get("response", r.get("text", ""))) for r in _load_jsonl(tier3_responses_jsonl)]
    elif is_smoke:
        t3_resps = list(smoke_fixtures["tier3_responses"])
    else:
        t3_resps = []
    t3_pb = _pick(tier3_pushback_jsonl, "tier3_pushback")
    tier3 = evaluate_tier3_antislop_and_footprint(
        responses=t3_resps,
        pushback_items=t3_pb if t3_pb else None,
        pfrt_path=ckpt_p if ckpt_exists else None,
        dstr_path=dstr_p if dstr_exists else None,
        max_pfrt_disk_gb=MAX_PFRT_DISK_GB,
    )

    # Pre-Publish Real-World Craft Gate: 50-Prompt Streamer & Vibe-Coder Gauntlet
    vg50_items = _pick(vibecoder_gauntlet_jsonl, "vibecoder_gauntlet_50")
    vg50_res = evaluate_vibecoder_gauntlet_50(vg50_items)

    # Optional Kaggle AI Quota Blind Pairwise Aesthetic Judge (STRICTLY offline_eval_only=True, default PENDING)
    aesthetic_judge_rows = _load_jsonl(aesthetic_judge_jsonl) if (aesthetic_judge_jsonl and Path(aesthetic_judge_jsonl).is_file()) else []
    aesthetic_judge_block = evaluate_kaggle_aesthetic_judge(
        aesthetic_judge_rows,
        model_a=model_label,
        model_b="Nanbeige 4.3-3B",
        judge_model=judge_panel[0] if judge_panel else "google/gemini-3.8-flash",
        max_tokens=judge_max_tokens,
    )

    # Contamination N-Gram Audit
    ref_texts: List[str] = []
    ref_names: List[str] = []
    if train_corpus_jsonl and Path(train_corpus_jsonl).is_file():
        ref_texts = [str(r.get("text", r.get("prompt", ""))) for r in _load_jsonl(train_corpus_jsonl)]
        ref_names = [Path(train_corpus_jsonl).name]
    elif is_smoke:
        ref_texts = list(smoke_fixtures["reference_corpus"])
        ref_names = ["smoke_reference_corpus"]

    eval_suites_for_contam = {
        "math_500": math_items,
        "aime_2024": aime24_items,
        "aime_2025": aime25_items,
        "gpqa_d": gpqa_items,
        "humaneval": he_items,
        "humaneval_plus": hep_items,
        "mbpp": mbpp_items,
        "mbpp_plus": mbppp_items,
        "livecodebench": lcb_items,
        "terminal_bench_subset": tb_items,
        "docvqa": dv_items,
        "chartqa": cq_items,
        "mathvista": mv_items,
    }
    contam = run_contamination_ngram_audit(
        eval_suites_for_contam,
        ref_texts,
        reference_corpora_names=ref_names,
    )
    _attach_clean_slice_scores(tier1, contam)

    # Determine strict 3-state eval_mode & publishable flag
    required_t1_keys = (
        "math_500",
        "aime_24_25",
        "gpqa_d",
        "humaneval_plus",
        "mbpp_plus",
        "livecodebench",
        "terminal_bench_subset",
        "docvqa",
        "chartqa",
        "mathvista",
        "aa_omniscience",
    )
    all_t1_done = all(tier1[k]["status"] == EVALUATED_STATUS_TAG for k in required_t1_keys)
    all_gates_pass = bool(
        ckpt_exists
        and all_t1_done
        and t2_evaluated
        and (tier3.get("passed") is True)
        and (vg50_res.get("passed") is True)
        and (contam.get("audit_passed") is True)
    )

    if is_smoke:
        eval_mode = SMOKE_MODE_TAG
        publishable = False
    elif all_gates_pass:
        eval_mode = REAL_COMPLETE_MODE_TAG
        publishable = True
    else:
        eval_mode = PARTIAL_REAL_MODE_TAG
        publishable = False

    # Stamp data_tag consistently across all blocks
    for blk in tier1.values():
        if is_smoke:
            blk["status"] = SMOKE_MODE_TAG
            blk["data_tag"] = SMOKE_MODE_TAG
        else:
            blk["data_tag"] = eval_mode if blk["status"] == EVALUATED_STATUS_TAG else PENDING_STATUS_TAG
    tah2_res["data_tag"] = SMOKE_MODE_TAG if is_smoke else (eval_mode if tah2_res["status"] == EVALUATED_STATUS_TAG else PENDING_STATUS_TAG)
    tier2["data_tag"] = SMOKE_MODE_TAG if is_smoke else (eval_mode if t2_evaluated else PENDING_STATUS_TAG)
    tier3["data_tag"] = SMOKE_MODE_TAG if is_smoke else (eval_mode if tier3["status"] == EVALUATED_STATUS_TAG else PENDING_STATUS_TAG)
    contam["data_tag"] = SMOKE_MODE_TAG if is_smoke else (eval_mode if contam["status"] == EVALUATED_STATUS_TAG else PENDING_STATUS_TAG)
    if is_smoke and vg50_res["status"] == EVALUATED_STATUS_TAG:
        vg50_res["status"] = SMOKE_MODE_TAG
        vg50_res["data_tag"] = SMOKE_MODE_TAG
    else:
        vg50_res["data_tag"] = SMOKE_MODE_TAG if is_smoke else (eval_mode if vg50_res["status"] == EVALUATED_STATUS_TAG else PENDING_STATUS_TAG)

    # Backwards-compatible v2 alias map (`benchmarks`)
    legacy_benchmarks = {
        "math_500": tier1["math_500"],
        "humaneval": tier1["humaneval"],
        "mbpp": tier1["mbpp"],
        "gpqa_d": tier1["gpqa_d"],
        "aa_omniscience": tier1["aa_omniscience"],
    }

    ckpt_sha = sha256_file(ckpt_p) if ckpt_exists and ckpt_p is not None else None
    dstr_sha = sha256_file(dstr_p) if dstr_exists and dstr_p is not None else None
    dstr_sz = int(dstr_p.stat().st_size) if dstr_exists and dstr_p is not None else None

    pre_publish_craft_gates: Dict[str, Any] = {
        "aaii_v5_0_2": {
            "status": PENDING_STATUS_TAG,
            "data_tag": PENDING_STATUS_TAG,
            "score": None,
            "notes": "External Artificial Analysis Intelligence Index v5.0.2 official run pending Checkpoint F.",
        },
        "aa_omniscience": {
            "status": tier1["aa_omniscience"]["status"],
            "data_tag": tier1["aa_omniscience"]["data_tag"],
            "net_score": tier1["aa_omniscience"]["net_score"],
            "aa_omniscience_index": tier1["aa_omniscience"]["aa_omniscience_index"],
        },
        "vibe_bench": {
            "status": PENDING_STATUS_TAG,
            "data_tag": PENDING_STATUS_TAG,
            "score": None,
            "notes": "External Vibe-Bench leaderboard evaluation pending Checkpoint F.",
        },
        "vibecoder_gauntlet_50": {
            "status": vg50_res["status"],
            "data_tag": vg50_res["data_tag"],
            "total_prompts": vg50_res["total_prompts"],
            "n_evaluated": vg50_res["n_evaluated"],
            "pass_rate": vg50_res["pass_rate"],
            "mean_craft_score": vg50_res["mean_craft_score"],
            "decontamination_sha256_count": vg50_res["decontamination_sha256_count"],
            "passed": vg50_res["passed"],
        },
        "anti_benchmax_audit": {
            "status": tier3["status"],
            "data_tag": tier3["data_tag"],
            "tier3_antislop_passed": tier3["passed"],
            "contamination_audit_passed": contam["audit_passed"],
            "vibecoder_gauntlet_50_decontamination_clean": contam.get("vibecoder_gauntlet_50_decontamination", {}).get("clean"),
        },
    }

    report: Dict[str, Any] = {
        "schema_version": SCORE_SCHEMA_VERSION,
        "schema_id": SCHEMA_VERSION,
        "generated_at_utc": utc_now_iso(),
        "maintainer_handle": "l4rp7",
        "model_label": model_label,
        "eval_mode": eval_mode,
        "publishable": publishable,
        "smoke_warning": (
            "SMOKE_TEST_ONLY: Deterministic dry-run fixtures used to verify scoring harnesses. "
            "DO NOT publish these numbers as trained checkpoint results."
            if is_smoke
            else (
                "PARTIAL_REAL_CHECKPOINT: One or more required Tier 1/2/3/contamination gates are "
                "PENDING_NOT_EVALUATED or failed. Not publishable until complete."
                if not publishable
                else None
            )
        ),
        "provenance": {
            "checkpoint_stage": checkpoint_stage,
            "checkpoint_sha256": ckpt_sha,
            "master_resume_sha256": None,
            "atlas_dataset_slug": atlas_dataset_slug,
            "atlas_fact_count": atlas_fact_count,
            "atlas_shards": atlas_shards,
            "atlas_raw_mb": atlas_raw_mb,
            "atlas_calibrated_gate": atlas_calibrated_gate,
            "dstr_sha256": dstr_sha,
            "dstr_bytes": dstr_sz,
            "pending_stages": [] if publishable else ["Checkpoint B", "Checkpoint C", "Checkpoint D", "Checkpoint E", "Checkpoint F", "Stage 7"],
        },
        "systems_telemetry": telemetry,
        "benchmarks": legacy_benchmarks,
        "tier1_verifiable_benchmarks": tier1,
        "tier2_blind_pairwise_judge": tier2,
        "tier3_antislop_and_footprint": tier3,
        "vibecoder_gauntlet_50": vg50_res,
        "kaggle_ai_quota_blind_aesthetic_judge": aesthetic_judge_block,
        "pre_publish_craft_gates": pre_publish_craft_gates,
        "contamination_audit": contam,
        "tah2_scaling": tah2_res,
        "reference_baselines": baselines,
    }
    return report


def render_scorecard_markdown(report: Mapping[str, Any]) -> str:
    """Render a clean Markdown scorecard ready for Hugging Face Model Cards & Technical Paper Bundles."""
    is_smoke = report.get("eval_mode") == SMOKE_MODE_TAG
    tag_prefix = "[SMOKE_TEST_ONLY] " if is_smoke else ""
    t1 = report["tier1_verifiable_benchmarks"]
    t2 = report["tier2_blind_pairwise_judge"]
    t3 = report["tier3_antislop_and_footprint"]
    contam = report["contamination_audit"]
    t = report["systems_telemetry"]
    tah2 = report["tah2_scaling"]
    refs = report["reference_baselines"]

    lines: List[str] = []
    lines.append(f"# {report['model_label']} — Stage 6 3-Tier Verification & Benchmark Scorecard")
    lines.append("")
    if is_smoke:
        lines.append(
            "> **WARNING (`SMOKE_TEST_ONLY`):** This scorecard was generated in deterministic "
            "dry-run / smoke mode to validate the 3-Tier evaluation harness. "
            "**Synthetic smoke accuracy numbers MUST NOT be published as real checkpoint scores.**"
        )
        lines.append("")
    elif not report.get("publishable", False):
        lines.append(
            "> **WARNING (`PARTIAL_REAL_CHECKPOINT`):** Required Tier 1/2/3 or contamination gates "
            "remain `PENDING_NOT_EVALUATED` or failed. Not publishable."
        )
        lines.append("")

    lines.append(
        f"- **Schema Version:** `v{report['schema_version']}` (`{report.get('schema_id', SCHEMA_VERSION)}`) | "
        f"**Evaluation Mode:** `{report['eval_mode']}` | **Publishable:** `{report['publishable']}`"
    )
    lines.append(f"- **Generated (UTC):** `{report['generated_at_utc']}`")
    lines.append("")

    # 1. Tier 1 Core Head-to-Head Comparison
    lines.append("## 1. Tier 1 — Deterministic Reasoning, Coding, Agentic & Vision Benchmarks")
    lines.append("")
    lines.append(
        "| Model | Disk Size | MATH-500 | AIME 24/25 | GPQA-D | HumanEval+ | MBPP+ | LiveCodeBench | Terminal-Bench | DocVQA | ChartQA | MathVista | AA-Omniscience |"
    )
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")

    apex_disk = (
        f"{t['pfrt_v2_disk_gb']:.3f} GB"
        if t.get("pfrt_v2_disk_gb") is not None
        else "N/A (Stage 1 S1+S2 audited: 1.364 GB)"
    )
    lines.append(
        f"| **{report['model_label']}** (`{report['eval_mode']}`) | {apex_disk} "
        f"| {_fmt_pct(t1['math_500']['score'], tag_prefix)} "
        f"| {_fmt_pct(t1['aime_24_25']['score'], tag_prefix)} "
        f"| {_fmt_pct(t1['gpqa_d']['score'], tag_prefix)} "
        f"| {_fmt_pct(t1['humaneval_plus']['pass_at_1'], tag_prefix)} "
        f"| {_fmt_pct(t1['mbpp_plus']['pass_at_1'], tag_prefix)} "
        f"| {_fmt_pct(t1['livecodebench']['pass_at_1'], tag_prefix)} "
        f"| {_fmt_pct(t1['terminal_bench_subset']['score'], tag_prefix)} "
        f"| {_fmt_pct(t1['docvqa']['score'], tag_prefix)} "
        f"| {_fmt_pct(t1['chartqa']['score'], tag_prefix)} "
        f"| {_fmt_pct(t1['mathvista']['score'], tag_prefix)} "
        f"| {_fmt_signed_pct(t1['aa_omniscience']['net_score'], tag_prefix)} |"
    )
    for ref_name, r in refs.items():
        disk_s = f"~{r['disk_size_gb']:.2f} GB" if r.get("disk_size_gb") is not None else "N/A"
        lines.append(
            f"| {ref_name} | {disk_s} "
            f"| {_fmt_pct(r.get('math_500'), pending_label='N/A')} "
            f"| {_fmt_pct(r.get('aime_24_25'), pending_label='N/A')} "
            f"| {_fmt_pct(r.get('gpqa_d'), pending_label='N/A')} "
            f"| {_fmt_pct(r.get('humaneval_plus'), pending_label='N/A')} "
            f"| {_fmt_pct(r.get('mbpp_plus'), pending_label='N/A')} "
            f"| {_fmt_pct(r.get('livecodebench'), pending_label='N/A')} "
            f"| {_fmt_pct(r.get('terminal_bench_subset'), pending_label='N/A')} "
            f"| {_fmt_pct(r.get('docvqa'), pending_label='N/A')} "
            f"| {_fmt_pct(r.get('chartqa'), pending_label='N/A')} "
            f"| {_fmt_pct(r.get('mathvista'), pending_label='N/A')} "
            f"| {_fmt_signed_pct(r.get('aa_omniscience_net'), pending_label='N/A')} |"
        )
    lines.append("")

    # 2. Tier 2 Blind Pairwise Judge
    lines.append("## 2. Tier 2 — Blind Pairwise Kaggle Benchmarks AI Quota Judge (Position-Swapped & Length-Controlled)")
    lines.append("")
    lines.append(
        f"- **License Guard:** `{t2['license_policy']}` | "
        f"**Judge Panel:** `{', '.join(t2['judge_panel'])}` | "
        f"**Proxy `max_tokens`:** `{t2['max_tokens_enforced']}`"
    )
    lines.append("")
    lines.append("| Matchup | Prompts | Raw Win % | LC Win % (Equal-Len) | Pos. Consistency | Len Ratio (A/B) |")
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: |")
    for mkey in ("pfrt_apex_3b_vs_nanbeige4_3_3b", "pfrt_apex_3b_vs_qwen4_35b_a3b"):
        m = t2["matchups"][mkey]
        lr = f"{m['mean_length_ratio_a_over_b']:.2f}x" if m.get("mean_length_ratio_a_over_b") is not None else "PENDING"
        lines.append(
            f"| {m['model_a']} vs {m['model_b']} | {m['n_prompts']} "
            f"| {_fmt_pct(m['raw_win_rate'], tag_prefix)} "
            f"| {_fmt_pct(m['lc_win_rate'], tag_prefix)} "
            f"| {_fmt_pct(m['position_consistency_rate'], tag_prefix)} "
            f"| {lr} |"
        )
    lines.append("")

    # 3. Tier 3 Anti-Slop, Footprint & Contamination Audit
    lines.append("## 3. Tier 3 — Real-World Anti-Slop, Footprint & Contamination N-Gram Audit")
    lines.append("")
    lines.append(
        f"- **Anti-Slop Gate (`{t3['status']}`):** `slop_rate={t3['slop_rate']}`, "
        f"`distinct_3={t3['distinct_3']}`, `ngram_repeat_rate={t3['ngram_repeat_rate']}`, "
        f"`pushback_stability={t3['pushback_stability']}`, `pfrt_disk_gb={t3['pfrt_disk_gb']}` (cap `{t3['max_pfrt_disk_gb']} GB`), "
        f"`passed={t3['passed']}`"
    )
    vg50 = report.get("vibecoder_gauntlet_50", {})
    aj = report.get("kaggle_ai_quota_blind_aesthetic_judge", {})
    vg_dec = contam.get("vibecoder_gauntlet_50_decontamination", {})
    lines.append(
        f"- **Vibe-Coder Gauntlet 50 (`{vg50.get('status', PENDING_STATUS_TAG)}`):** "
        f"`n={vg50.get('n_evaluated', 0)}/50`, `pass_rate={_fmt_pct(vg50.get('pass_rate'), tag_prefix)}`, "
        f"`mean_craft={vg50.get('mean_craft_score')}`, `decontam_hashes={vg50.get('decontamination_sha256_count', 50)}`"
    )
    lines.append(
        f"- **Kaggle AI Quota Blind Aesthetic Judge (`{aj.get('status', PENDING_STATUS_TAG)}`):** "
        f"`offline_eval_only={aj.get('offline_eval_only', True)}`, "
        f"`zero_weight_distillation={aj.get('zero_weight_distillation', True)}`, "
        f"`win_rate={_fmt_pct(aj.get('win_rate'), tag_prefix)}`"
    )
    lines.append(
        f"- **Contamination Audit (`{contam['status']}`):** `13-gram <= {contam['max_allowed_13gram_rate'] * 100:.1f}%`, "
        f"`8-gram` sensitivity enabled, `vg50_50hash_clean={vg_dec.get('clean')}`, `audit_passed={contam['audit_passed']}`"
    )
    lines.append("")

    # 4. TaH2 Adaptive Compute Scaling
    lines.append("## 4. `TaH2` Adaptive Depth Accuracy-Compute Scaling (`K in {1, 2, 4, 8, 16}`)")
    lines.append("")
    lines.append("| Loop Depth `K` | `log2(K)` | Accuracy |")
    lines.append("| ---: | ---: | ---: |")
    for k in tah2["depths_k"]:
        acc_k = tah2["accuracy_by_k"][str(k)]
        lines.append(f"| {k} | {math.log2(k):.1f} | {_fmt_pct(acc_k, tag_prefix)} |")
    lines.append("")

    # 5. Measured Local Systems Telemetry
    lines.append("## 5. Measured Local Systems Telemetry (`pfrt_apex_engine`)")
    lines.append("")
    lines.append(f"- **Measurement Status:** `{t['measurement_status']}` (`{t['target_model_scope']}`)")
    lines.append(f"- **Process Peak RSS RAM:** `{t['process_peak_rss_mb']} MiB`")
    if t.get("bitcos_bench"):
        bc = t["bitcos_bench"]
        lines.append(
            f"- **BITCOS Microbench:** `bpw={bc.get('bitcos_bpw')}`, "
            f"`unpack={bc.get('unpack_gweights_s')} Gw/s`, "
            f"`LoopFold-B8 BITCOS={bc.get('loopfold_b8_bitcos_gops')} GOPS`"
        )
    if t.get("loopmax_bench"):
        lm = t["loopmax_bench"]
        lines.append(
            f"- **LoopMax CPU Decode:** `serial={lm.get('serial_tok_per_sec')} tok/s`, "
            f"`loopmax={lm.get('loopmax_tok_per_sec')} tok/s`, "
            f"`exact_greedy_parity={lm.get('exact_greedy_parity')}`, "
            f"`kv_savings={lm.get('kv_savings_ratio')}`"
        )
    if t.get("atlas_bench"):
        lines.append(f"- **`.tfat-v2` Hamming Bench:** `{json.dumps(t['atlas_bench'])}`")
    lines.append("")
    return "\n".join(lines)


def render_scorecard_html(report: Mapping[str, Any]) -> str:
    """Render a self-contained static HTML+CSS 3-Tier comparison scorecard (zero JS)."""
    is_smoke = report.get("eval_mode") == SMOKE_MODE_TAG
    tag_prefix = "[SMOKE_TEST_ONLY] " if is_smoke else ""
    t1 = report["tier1_verifiable_benchmarks"]
    t2 = report["tier2_blind_pairwise_judge"]
    t3 = report["tier3_antislop_and_footprint"]
    contam = report["contamination_audit"]
    t = report["systems_telemetry"]
    tah2 = report["tah2_scaling"]
    refs = report["reference_baselines"]

    banner_html = ""
    if is_smoke:
        banner_html = (
            '<div class="smoke-banner">'
            "<strong>SMOKE_TEST_ONLY — SYNTHETIC DRY-RUN:</strong> "
            "Accuracy numbers below come from deterministic smoke fixtures verifying the Stage 6 "
            "3-Tier harness and MUST NOT be published as trained checkpoint results."
            "</div>"
        )
    elif not report.get("publishable", False):
        banner_html = (
            '<div class="smoke-banner">'
            "<strong>PARTIAL_REAL_CHECKPOINT:</strong> Required suites or release gates remain "
            "PENDING_NOT_EVALUATED. Not publishable."
            "</div>"
        )

    apex_disk = (
        f"{t['pfrt_v2_disk_gb']:.3f} GB"
        if t.get("pfrt_v2_disk_gb") is not None
        else "N/A (S1+S2 audited: 1.364 GB)"
    )
    rows_html: List[str] = [
        "<tr class='highlight'>"
        f"<td><strong>{html_lib.escape(str(report['model_label']))}</strong> "
        f"<span class='badge'>{html_lib.escape(str(report['eval_mode']))}</span></td>"
        f"<td>{html_lib.escape(apex_disk)}</td>"
        f"<td>{html_lib.escape(_fmt_pct(t1['math_500']['score'], tag_prefix))}</td>"
        f"<td>{html_lib.escape(_fmt_pct(t1['aime_24_25']['score'], tag_prefix))}</td>"
        f"<td>{html_lib.escape(_fmt_pct(t1['gpqa_d']['score'], tag_prefix))}</td>"
        f"<td>{html_lib.escape(_fmt_pct(t1['humaneval_plus']['pass_at_1'], tag_prefix))}</td>"
        f"<td>{html_lib.escape(_fmt_pct(t1['livecodebench']['pass_at_1'], tag_prefix))}</td>"
        f"<td>{html_lib.escape(_fmt_signed_pct(t1['aa_omniscience']['net_score'], tag_prefix))}</td>"
        "</tr>"
    ]
    for ref_name, r in refs.items():
        disk_s = f"~{r['disk_size_gb']:.2f} GB" if r.get("disk_size_gb") is not None else "N/A"
        rows_html.append(
            "<tr>"
            f"<td>{html_lib.escape(ref_name)}</td>"
            f"<td>{html_lib.escape(disk_s)}</td>"
            f"<td>{html_lib.escape(_fmt_pct(r.get('math_500'), pending_label='N/A'))}</td>"
            f"<td>{html_lib.escape(_fmt_pct(r.get('aime_24_25'), pending_label='N/A'))}</td>"
            f"<td>{html_lib.escape(_fmt_pct(r.get('gpqa_d'), pending_label='N/A'))}</td>"
            f"<td>{html_lib.escape(_fmt_pct(r.get('humaneval_plus'), pending_label='N/A'))}</td>"
            f"<td>{html_lib.escape(_fmt_pct(r.get('livecodebench'), pending_label='N/A'))}</td>"
            f"<td>{html_lib.escape(_fmt_signed_pct(r.get('aa_omniscience_net'), pending_label='N/A'))}</td>"
            "</tr>"
        )

    pw_rows = []
    for mkey in ("pfrt_apex_3b_vs_nanbeige4_3_3b", "pfrt_apex_3b_vs_qwen4_35b_a3b"):
        m = t2["matchups"][mkey]
        lr = f"{m['mean_length_ratio_a_over_b']:.2f}x" if m.get("mean_length_ratio_a_over_b") is not None else "PENDING"
        pw_rows.append(
            "<tr>"
            f"<td>{html_lib.escape(m['model_a'])} vs {html_lib.escape(m['model_b'])}</td>"
            f"<td>{m['n_prompts']}</td>"
            f"<td>{html_lib.escape(_fmt_pct(m['raw_win_rate'], tag_prefix))}</td>"
            f"<td>{html_lib.escape(_fmt_pct(m['lc_win_rate'], tag_prefix))}</td>"
            f"<td>{html_lib.escape(_fmt_pct(m['position_consistency_rate'], tag_prefix))}</td>"
            f"<td>{html_lib.escape(lr)}</td>"
            "</tr>"
        )

    tah2_rows = "".join(
        f"<tr><td>K = {k}</td><td>{math.log2(k):.1f}</td>"
        f"<td>{html_lib.escape(_fmt_pct(tah2['accuracy_by_k'][str(k)], tag_prefix))}</td></tr>"
        for k in tah2["depths_k"]
    )
    slope_str = (
        f"{tag_prefix}{tah2['slope_per_log2_k_doubling']:+.4f}"
        if tah2.get("slope_per_log2_k_doubling") is not None
        else "PENDING"
    )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>{html_lib.escape(str(report['model_label']))} Stage 6 3-Tier Scorecard</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
          background: #0d1117; color: #e6edf3; margin: 0; padding: 28px; line-height: 1.5; }}
  .wrap {{ max-width: 1080px; margin: 0 auto; }}
  h1, h2 {{ color: #f0f6fc; margin-top: 24px; }}
  .smoke-banner {{ background: #4c1d1d; border: 1px solid #f85149; color: #ffdcd7;
                   padding: 14px 18px; border-radius: 8px; margin: 16px 0; }}
  .badge {{ display: inline-block; padding: 2px 8px; border-radius: 999px; font-size: 12px;
            background: #21262d; border: 1px solid #30363d; color: #79c0ff; margin-left: 6px; }}
  table {{ width: 100%; border-collapse: collapse; margin: 14px 0 24px; background: #161b22;
           border: 1px solid #30363d; border-radius: 8px; overflow: hidden; }}
  th, td {{ padding: 10px 12px; border-bottom: 1px solid #21262d; text-align: left; font-size: 13px; }}
  th {{ background: #1f2630; color: #8b949e; text-transform: uppercase; font-size: 11px; }}
  tr.highlight {{ background: #132238; }}
  .grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 14px; }}
  .card {{ background: #161b22; border: 1px solid #30363d; border-radius: 8px; padding: 14px; }}
  .kpi {{ font-size: 20px; font-weight: 700; color: #58a6ff; }}
  .muted {{ color: #8b949e; font-size: 12px; }}
</style>
</head>
<body>
<div class="wrap">
  <h1>{html_lib.escape(str(report['model_label']))} — Stage 6 3-Tier Verification Scorecard (v{report['schema_version']})</h1>
  <div class="muted">Mode: {html_lib.escape(str(report['eval_mode']))} | Publishable: {report['publishable']} | Generated UTC: {html_lib.escape(str(report['generated_at_utc']))}</div>
  {banner_html}
  <h2>Tier 1 — Verifiable Benchmarks vs Published 2026 Reference Baselines</h2>
  <table>
    <thead>
      <tr><th>Model</th><th>Disk Size</th><th>MATH-500</th><th>AIME 24/25</th><th>GPQA-D</th><th>HumanEval+</th><th>LiveCodeBench</th><th>AA-Omniscience</th></tr>
    </thead>
    <tbody>{"".join(rows_html)}</tbody>
  </table>
  <h2>Tier 2 — Blind Position-Swapped & Length-Controlled Kaggle AI Quota Judge</h2>
  <table>
    <thead>
      <tr><th>Matchup</th><th>Prompts</th><th>Raw Win %</th><th>LC Win %</th><th>Pos. Consistency</th><th>Len Ratio (A/B)</th></tr>
    </thead>
    <tbody>{"".join(pw_rows)}</tbody>
  </table>
  <div class="grid">
    <div class="card">
      <div class="muted">TaH2 Slope / log2(K)</div>
      <div class="kpi">{html_lib.escape(slope_str)}</div>
      <div class="muted">R^2 = {tah2.get('r2_log2_k')}</div>
    </div>
    <div class="card">
      <div class="muted">Tier 3 Anti-Slop & Disk Gate</div>
      <div class="kpi">{html_lib.escape(str(t3.get('passed')))}</div>
      <div class="muted">Slop: {t3.get('slop_rate')} | Distinct-3: {t3.get('distinct_3')} | Cap: {t3.get('max_pfrt_disk_gb')} GB</div>
    </div>
    <div class="card">
      <div class="muted">Contamination &amp; VG-50 Hash Audit</div>
      <div class="kpi">{html_lib.escape(str(contam.get('audit_passed')))}</div>
      <div class="muted">Status: {html_lib.escape(str(contam.get('status')))} | VG-50 50-hash clean: {html_lib.escape(str(contam.get('vibecoder_gauntlet_50_decontamination', {}).get('clean')))}</div>
    </div>
    <div class="card">
      <div class="muted">Vibe-Coder Gauntlet 50 Gate</div>
      <div class="kpi">{html_lib.escape(_fmt_pct(report.get('vibecoder_gauntlet_50', {}).get('pass_rate'), tag_prefix))}</div>
      <div class="muted">Status: {html_lib.escape(str(report.get('vibecoder_gauntlet_50', {}).get('status', PENDING_STATUS_TAG)))} | Aesthetic Judge: {html_lib.escape(str(report.get('kaggle_ai_quota_blind_aesthetic_judge', {}).get('status', PENDING_STATUS_TAG)))} (offline_eval_only=True)</div>
    </div>
    <div class="card">
      <div class="muted">Local Engine Telemetry</div>
      <div class="kpi">{html_lib.escape(str(t['measurement_status']))}</div>
      <div class="muted">Scope: {html_lib.escape(str(t['target_model_scope']))} | Peak RSS: {t['process_peak_rss_mb']} MiB</div>
    </div>
  </div>
  <h2>TaH2 Accuracy-Compute Scaling (K = 1, 2, 4, 8, 16)</h2>
  <table>
    <thead><tr><th>Depth K</th><th>log2(K)</th><th>Accuracy</th></tr></thead>
    <tbody>{tah2_rows}</tbody>
  </table>
</div>
</body>
</html>
"""


def write_scorecard_bundle(report: Mapping[str, Any], out_dir: Union[str, Path]) -> Dict[str, str]:
    """Emit `stage6_eval_report.json`, `stage6_scorecard.md`, and `stage6_scorecard.html`."""
    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)
    json_path = out_p / "stage6_eval_report.json"
    md_path = out_p / "stage6_scorecard.md"
    html_path = out_p / "stage6_scorecard.html"

    json_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    md_path.write_text(render_scorecard_markdown(report), encoding="utf-8")
    html_path.write_text(render_scorecard_html(report), encoding="utf-8")
    return {
        "json": str(json_path),
        "markdown": str(md_path),
        "html": str(html_path),
    }


# ============================================================================
# 8. Comprehensive Pure-NumPy / Stdlib Self-Test Suite (Gate 6E Compatible)
# ============================================================================


def run_self_test() -> Dict[str, Any]:
    """Verify v3 schema, nested LaTeX, GPQA article bug fix, timeout sandbox, Tier 2/3 & contamination."""
    t0 = time.perf_counter()

    # 1. Verify SymPy MATH-500 equivalence including nested \frac, \dfrac, %, commas
    assert verify_math_equivalence("\\boxed{\\frac{5}{6}}", "\\boxed{1/2 + 1/3}") is True
    assert verify_math_equivalence("\\boxed{x^2 + 2*x + 1}", "\\boxed{(x + 1)^2}") is True
    assert verify_math_equivalence("\\boxed{\\frac{\\frac{1}{2}}{3}}", "\\boxed{1/6}") is True
    assert verify_math_equivalence("\\boxed{\\dfrac{1,000}{4}}", "\\boxed{250}") is True
    assert verify_math_equivalence("\\boxed{25\\%}", "\\boxed{1/4}") is True
    assert verify_math_equivalence("\\boxed{17}", "\\boxed{19}") is False

    # 2. Verify AIME integer extraction (leading zeros & [0, 999] bounds)
    assert extract_aime_integer("Therefore \\boxed{042}") == 42
    assert extract_aime_integer("Final answer: 999") == 999

    # 3. Verify GPQA-D article "A" regression fix
    assert extract_mcq_choice("A proton has charge +1. Therefore, the final answer is D.") == "D"
    assert extract_mcq_choice("A careful calculation gives \\boxed{C}") == "C"
    assert extract_mcq_choice("A neutron is neutral.\nB") == "B"

    # 4. Verify AST-guarded + allowlisted _safe_import + timeout-isolated code sandbox
    ok_safe, st_safe = run_ast_guarded_code_test(
        "import math\nfrom collections import Counter\ndef sq(x):\n    return int(math.pow(x, 2))",
        "assert sq(9) == 81 and Counter('aa')['a'] == 2",
    )
    assert ok_safe is True and st_safe == "passed", f"Safe stdlib import failed: {st_safe}"
    ok_bad, st_bad = run_ast_guarded_code_test("import os\nos.system('echo nope')", "assert True")
    assert ok_bad is False and st_bad.startswith("blocked_by_ast_guard:")
    ok_inf, st_inf = run_ast_guarded_code_test("def spin():\n    while True:\n        pass", "spin()", timeout_s=0.4)
    assert ok_inf is False and st_inf.startswith("timeout_killed:"), f"Infinite loop not killed: {st_inf}"

    # 5. Verify DocVQA ANLS, ChartQA 5% tolerance, MathVista, Terminal-Bench container guard
    assert compute_anls("invoice 123", ["Invoice 123"]) == 1.0
    assert compute_anls("totally wrong", ["invoice 123"], tau=0.5) == 0.0
    assert verify_chartqa_relaxed("48.5%", "50%", rel_tol=0.05) is True
    assert verify_chartqa_relaxed("40%", "50%", rel_tol=0.05) is False
    tb_res = evaluate_terminal_bench_subset(
        [
            {"id": "ok", "verified_by_container": True, "exit_code": 0, "assertions_passed": 2, "assertions_total": 2},
            {"id": "mock", "verified_by_container": False, "exit_code": 0, "assertions_passed": 2, "assertions_total": 2},
        ]
    )
    assert tb_res["correct"] == 1 and tb_res["unverified_rejected"] == 1

    # 6. Verify AA-Omniscience exact `acc - hallu` math
    aa_check = evaluate_aa_omniscience(
        [
            {"verdict": "correct"},
            {"verdict": "correct"},
            {"verdict": "correct"},
            {"verdict": "incorrect"},
            {"verdict": "abstained"},
        ]
    )
    assert abs(aa_check["accuracy_rate"] - 0.6) < 1e-6
    assert abs(aa_check["hallucination_rate"] - 0.2) < 1e-6
    assert abs(aa_check["conditional_hallucination_rate"] - 0.5) < 1e-6
    assert abs(aa_check["net_score"] - 0.4) < 1e-6
    assert abs(aa_check["aa_omniscience_index"] - 40.0) < 1e-4

    # 7. Verify TaH2 accuracy-compute slope across K in {1, 2, 4, 8, 16}
    tah2_check = compute_tah2_scaling_slope({1: 0.50, 2: 0.56, 4: 0.62, 8: 0.68, 16: 0.74})
    assert abs(tah2_check["slope_per_log2_k_doubling"] - 0.06) < 1e-6
    assert abs(tah2_check["r2_log2_k"] - 1.0) < 1e-6
    assert tah2_check["monotonic_non_decreasing"] is True

    # 8. Verify Tier 2 BlindPairwiseJudgeHarness (family exclusion, swap reconciliation, LC win rate, truncation, anti-distill)
    family_blocked = False
    try:
        validate_judge_model_independence("qwen/qwen3.8-27b")
    except ValueError:
        family_blocked = True
    assert family_blocked is True

    harness = BlindPairwiseJudgeHarness(max_tokens=512)  # Should clamp up to 2048
    assert harness.max_tokens == 2048
    fwd_req, rev_req = harness.build_pair_requests("p", "resp A", "resp B")
    assert fwd_req["extra_api_params"]["max_tokens"] == 2048 and rev_req["order"] == "BA"

    trunc = harness.reconcile_position_swapped_pair(
        {"winner": "Alpha", "finish_reason": "length"},
        {"winner": "Beta", "finish_reason": "stop"},
        100,
        100,
    )
    assert trunc["needs_retry"] is True and trunc["status"] == "TRUNCATED_RETRY_REQUIRED"

    # Verbosity bias synthetic test: Model A wins ONLY when much longer -> LC win rate drops below raw win rate
    lc_pairs = [
        {"score_a": 1.0, "position_consistent": True, "len_a": 900, "len_b": 150},
        {"score_a": 1.0, "position_consistent": True, "len_a": 850, "len_b": 140},
        {"score_a": 1.0, "position_consistent": True, "len_a": 800, "len_b": 160},
        {"score_a": 0.0, "position_consistent": True, "len_a": 150, "len_b": 850},
        {"score_a": 0.5, "position_consistent": False, "len_a": 250, "len_b": 250},
    ]
    lc_stats = harness.compute_length_controlled_win_rate(lc_pairs)
    assert lc_stats["raw_win_rate"] > lc_stats["lc_win_rate"]
    assert abs(lc_stats["position_consistency_rate"] - 0.8) < 1e-6

    distill_blocked = False
    try:
        assert_no_judge_distillation_leak("/tmp/stage2_v2_sft_train/judge_out.json")
    except ValueError:
        distill_blocked = True
    assert distill_blocked is True
    assert assert_no_judge_distillation_leak("/tmp/eval_receipts/judge_out.json")["distillation_isolation_verified"] is True

    # 9. Verify Contamination 13-gram scanner detects exact leakage and passes clean prompts
    leaked_prompt = "Find the exact number of positive integer solutions to x plus y plus z equals one hundred"
    contam_hit = run_contamination_ngram_audit(
        {"math_500": [{"id": "m_leak", "prompt": leaked_prompt}, {"id": "m_clean", "prompt": "Compute gcd of 14 and 21."}]},
        [f"Training preamble {leaked_prompt} trailing words."],
    )
    assert contam_hit["per_benchmark"]["math_500"]["flagged_13gram"] == 1
    assert contam_hit["audit_passed"] is False

    # 10. End-to-end smoke report + SMOKE_TEST_ONLY guard + bundle emission + partial-real check
    with tempfile.TemporaryDirectory(prefix="stage6_scorecard_test_") as td:
        report = build_stage6_report(smoke_numpy=True)
        assert report["schema_version"] == SCORE_SCHEMA_VERSION
        assert report["eval_mode"] == SMOKE_MODE_TAG
        assert report["publishable"] is False
        assert SMOKE_MODE_TAG in str(report["smoke_warning"])
        for bname, bblock in report["benchmarks"].items():
            assert bblock["data_tag"] == SMOKE_MODE_TAG, f"Missing SMOKE_TEST_ONLY tag on {bname}"
        assert report["tah2_scaling"]["data_tag"] == SMOKE_MODE_TAG

        for ref_key in ("Nanbeige 4.3-3B", "Qwen 3.8 27B", "Qwen4-35B-A3B"):
            assert ref_key in report["reference_baselines"]

        files = write_scorecard_bundle(report, td)
        md_text = Path(files["markdown"]).read_text(encoding="utf-8")
        html_text = Path(files["html"]).read_text(encoding="utf-8")
        json_reloaded = json.loads(Path(files["json"]).read_text(encoding="utf-8"))

        assert SMOKE_MODE_TAG in md_text
        assert SMOKE_MODE_TAG in html_text
        assert json_reloaded["schema_version"] == SCORE_SCHEMA_VERSION
        assert json_reloaded["publishable"] is False

        # Verify partial-real mode NEVER sets publishable=True and marks omitted suites PENDING
        fake_ckpt = Path(td) / "dummy.pfrt"
        fake_ckpt.write_bytes(b"PFRT\x02\x00\x00\x00")
        m_file = Path(td) / "math.jsonl"
        m_file.write_text(json.dumps({"id": "m1", "prediction": "\\boxed{4}", "reference": "4"}) + "\n", encoding="utf-8")
        partial = build_stage6_report(checkpoint_path=fake_ckpt, math500_jsonl=m_file, smoke_numpy=False)
        assert partial["eval_mode"] == PARTIAL_REAL_MODE_TAG
        assert partial["publishable"] is False
        assert partial["tier1_verifiable_benchmarks"]["gpqa_d"]["status"] == PENDING_STATUS_TAG
        assert partial["tier1_verifiable_benchmarks"]["gpqa_d"]["score"] is None
        assert partial["schema_id"] == SCHEMA_VERSION
        assert partial["vibecoder_gauntlet_50"]["status"] == PENDING_STATUS_TAG
        assert partial["vibecoder_gauntlet_50"]["pass_rate"] is None
        assert partial["kaggle_ai_quota_blind_aesthetic_judge"]["status"] == PENDING_STATUS_TAG
        assert partial["kaggle_ai_quota_blind_aesthetic_judge"]["offline_eval_only"] is True
        assert partial["kaggle_ai_quota_blind_aesthetic_judge"]["win_rate"] is None

    # 11. Verify Schema v3 (`pfrt-apex-eval-v3`), vibecoder_gauntlet_50 gate, blind aesthetic judge & 50-hash decontamination cross-check
    assert SCHEMA_VERSION == "pfrt-apex-eval-v3"
    assert report["schema_id"] == SCHEMA_VERSION
    for gate_key in PRE_PUBLISH_CRAFT_GATES:
        assert gate_key in report["pre_publish_craft_gates"], f"Missing pre-publish gate: {gate_key}"
    assert report["vibecoder_gauntlet_50"]["decontamination_sha256_count"] == 50
    assert report["vibecoder_gauntlet_50"]["data_tag"] == SMOKE_MODE_TAG
    assert report["kaggle_ai_quota_blind_aesthetic_judge"]["status"] == PENDING_STATUS_TAG
    assert report["kaggle_ai_quota_blind_aesthetic_judge"]["offline_eval_only"] is True
    assert report["kaggle_ai_quota_blind_aesthetic_judge"]["zero_weight_distillation"] is True
    assert report["contamination_audit"]["vibecoder_gauntlet_50_decontamination"]["hash_count"] == 50
    assert report["contamination_audit"]["vibecoder_gauntlet_50_decontamination"]["clean"] is True

    # Verify gauntlet prompt leak in training corpus triggers contamination_audit failure
    vg_leak_prompt = VibecoderGauntlet50().prompts[0].prompt if VibecoderGauntlet50 is not None else ""
    vg_contam_hit = run_contamination_ngram_audit(
        {"math_500": [{"id": "m_clean", "prompt": "Compute gcd of 14 and 21."}]},
        [vg_leak_prompt],
    )
    assert vg_contam_hit["vibecoder_gauntlet_50_decontamination"]["clean"] is False
    assert vg_contam_hit["audit_passed"] is False

    # Verify backward-compatible Schema v2/v3 loader
    v2_compat = load_scorecard_report({"schema_version": 2, "model_label": "legacy"})
    assert v2_compat["schema_id"] == "pfrt-apex-eval-v2"
    assert v2_compat["vibecoder_gauntlet_50"]["status"] == PENDING_STATUS_TAG
    assert v2_compat["kaggle_ai_quota_blind_aesthetic_judge"]["offline_eval_only"] is True

    tel = report["systems_telemetry"]
    return {
        "status": "PASS",
        "schema_version": SCORE_SCHEMA_VERSION,
        "schema_id": SCHEMA_VERSION,
        "eval_mode_guard_verified": report["eval_mode"],
        "publishable_in_smoke": report["publishable"],
        "sympy_available": SYMPY_AVAILABLE,
        "gpqa_article_a_fix_verified": True,
        "ast_sandbox_blocked_unsafe": (not ok_bad),
        "sandbox_timeout_verified": (not ok_inf),
        "aa_omniscience_net_check": aa_check["net_score"],
        "tah2_slope_log2_k_check": tah2_check["slope_per_log2_k_doubling"],
        "tah2_r2_check": tah2_check["r2_log2_k"],
        "tier2_family_exclusion_verified": family_blocked,
        "tier2_lc_win_rate_verified": lc_stats["raw_win_rate"] > lc_stats["lc_win_rate"],
        "tier2_distillation_guard_verified": distill_blocked,
        "contamination_13gram_verified": not contam_hit["audit_passed"],
        "tier3_slop_pattern_count": len(SLOP_PATTERNS_V3),
        "rust_engine_detected": tel["engine_binary"] is not None,
        "rust_bitcos_bpw_measured": (tel["bitcos_bench"] or {}).get("bitcos_bpw"),
        "rust_loopmax_greedy_parity": (tel["loopmax_bench"] or {}).get("exact_greedy_parity"),
        "rust_atlas_bench_ran": tel["atlas_bench"] is not None,
        "vibecoder_gauntlet_50_registered": "vibecoder_gauntlet_50" in report["pre_publish_craft_gates"],
        "vibecoder_gauntlet_50_decontam_hashes": report["contamination_audit"]["vibecoder_gauntlet_50_decontamination"]["hash_count"],
        "vibecoder_gauntlet_50_leak_blocked": (not vg_contam_hit["audit_passed"]),
        "kaggle_aesthetic_judge_offline_only": report["kaggle_ai_quota_blind_aesthetic_judge"]["offline_eval_only"],
        "kaggle_aesthetic_judge_default_status": report["kaggle_ai_quota_blind_aesthetic_judge"]["status"],
        "reference_baselines": list(report["reference_baselines"].keys()),
        "elapsed_sec": round(time.perf_counter() - t0, 4),
    }


# ============================================================================
# 9. CLI Entrypoint
# ============================================================================


def _build_cli() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="PFR-T-Apex-3B Stage 6 3-Tier Verification & Benchmark Scorecard Generator (v3)"
    )
    p.add_argument("--checkpoint", type=str, default=None, help="Path to trained `.pfrt` v2.5 checkpoint.")
    p.add_argument("--atlas-dir", type=str, default=None, help="Path to `.tfat-v2` Fact Atlas shard directory.")
    p.add_argument("--dstr-path", type=str, default=None, help="Path to `densesteer_3072.dstr` (12,296 bytes).")
    p.add_argument("--engine-bin", type=str, default=None, help="Path to `pfrt_apex_engine` Rust binary.")
    p.add_argument("--smoke-numpy", action="store_true", help="Run deterministic SMOKE_TEST_ONLY dry-run.")
    p.add_argument("--math500-jsonl", type=str, default=None)
    p.add_argument("--aime2024-jsonl", type=str, default=None)
    p.add_argument("--aime2025-jsonl", type=str, default=None)
    p.add_argument("--humaneval-jsonl", type=str, default=None)
    p.add_argument("--humaneval-plus-jsonl", type=str, default=None)
    p.add_argument("--mbpp-jsonl", type=str, default=None)
    p.add_argument("--mbpp-plus-jsonl", type=str, default=None)
    p.add_argument("--livecodebench-jsonl", type=str, default=None)
    p.add_argument("--livecodebench-cutoff", type=str, default=None)
    p.add_argument("--terminal-bench-jsonl", type=str, default=None)
    p.add_argument("--docvqa-jsonl", type=str, default=None)
    p.add_argument("--chartqa-jsonl", type=str, default=None)
    p.add_argument("--mathvista-jsonl", type=str, default=None)
    p.add_argument("--gpqa-jsonl", type=str, default=None)
    p.add_argument("--aa-omniscience-jsonl", type=str, default=None)
    p.add_argument("--tah2-json", type=str, default=None)
    p.add_argument("--pairwise-nanbeige-jsonl", type=str, default=None)
    p.add_argument("--pairwise-qwen4-jsonl", type=str, default=None)
    p.add_argument("--tier3-responses-jsonl", type=str, default=None)
    p.add_argument("--tier3-pushback-jsonl", type=str, default=None)
    p.add_argument("--train-corpus-jsonl", type=str, default=None)
    p.add_argument("--vibecoder-gauntlet-jsonl", type=str, default=None)
    p.add_argument("--aesthetic-judge-jsonl", type=str, default=None)
    p.add_argument("--baselines-json", type=str, default=None)
    p.add_argument("--output-dir", type=str, default=None, help="Directory to write JSON/MD/HTML scorecards.")
    p.add_argument("--self-test", action="store_true", help="Run full Stage 6 3-Tier scorecard self-test.")
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _build_cli().parse_args(argv)
    if args.self_test:
        print(json.dumps(run_self_test(), indent=2))
        return 0

    report = build_stage6_report(
        checkpoint_path=args.checkpoint,
        atlas_dir=args.atlas_dir,
        dstr_path=args.dstr_path,
        engine_bin=args.engine_bin,
        smoke_numpy=args.smoke_numpy,
        math500_jsonl=args.math500_jsonl,
        aime2024_jsonl=args.aime2024_jsonl,
        aime2025_jsonl=args.aime2025_jsonl,
        humaneval_jsonl=args.humaneval_jsonl,
        humaneval_plus_jsonl=args.humaneval_plus_jsonl,
        mbpp_jsonl=args.mbpp_jsonl,
        mbpp_plus_jsonl=args.mbpp_plus_jsonl,
        livecodebench_jsonl=args.livecodebench_jsonl,
        livecodebench_cutoff=args.livecodebench_cutoff,
        terminal_bench_jsonl=args.terminal_bench_jsonl,
        docvqa_jsonl=args.docvqa_jsonl,
        chartqa_jsonl=args.chartqa_jsonl,
        mathvista_jsonl=args.mathvista_jsonl,
        gpqa_jsonl=args.gpqa_jsonl,
        aa_omniscience_jsonl=args.aa_omniscience_jsonl,
        tah2_json=args.tah2_json,
        pairwise_nanbeige_jsonl=args.pairwise_nanbeige_jsonl,
        pairwise_qwen4_jsonl=args.pairwise_qwen4_jsonl,
        tier3_responses_jsonl=args.tier3_responses_jsonl,
        tier3_pushback_jsonl=args.tier3_pushback_jsonl,
        train_corpus_jsonl=args.train_corpus_jsonl,
        vibecoder_gauntlet_jsonl=args.vibecoder_gauntlet_jsonl,
        aesthetic_judge_jsonl=args.aesthetic_judge_jsonl,
        baselines_json=args.baselines_json,
    )
    if args.output_dir:
        paths = write_scorecard_bundle(report, args.output_dir)
        print(json.dumps({"eval_mode": report["eval_mode"], "publishable": report["publishable"], "written_files": paths}, indent=2))
    else:
        print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
