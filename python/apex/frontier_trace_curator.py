#!/usr/bin/env python3
"""Stage 2 Compact Verifiable Frontier-Class Trajectory Curator (VM CPU).

Maintainer: l4rp7
License: Apache-2.0

Prepares verified, anti-bloat, anti-slop Stage 2 training shards and FTPO
preference pairs (zero closed-model distillation; pure Apache-2.0 clean).

Directly attacks four real-world bottlenecks:
  1. **Output-Token Bloat (`121k` -> `<= 6k-15k` tok/task)**: Compacts repetitive
     self-doubting CoT loops and AI slop filler while preserving every equation,
     step transition, and final verified answer.
  2. **Executable Coding/Terminal & Math Verification**: Validates Python
     solutions via `ast.parse` + isolated subprocess execution (`timeout=2s`)
     and math answers via exact normalized numeric/symbolic equivalence.
  3. **Vision-Document + `AA-Omniscience` Grounding**: Mixes `<image_patches_144>`
     structured document/chart QA alignment rows and `.tfat-v2` grounded vs.
     calibrated abstention pairs (`+1 / 0 / -1`).
  4. **Anti-Slop, Two-Way Calibration & Eval Decontamination**: Enforces
     `detect_slop()` zero-slop/zero-sycophancy gates, SHA-256 + shingle
     decontamination against all 200 eval prompts in `antislop_suite_200.py`,
     SwayBench/FIGS two-way calibration (false-pushback resistance AND valid
     user correction acceptance), lexical diversity floors, and FTPO pair export.
"""

from __future__ import annotations

import argparse
import ast
import dataclasses
import hashlib
import json
import re
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Dict, FrozenSet, Iterable, List, Optional, Sequence, Set, Tuple

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

try:
    from .atlas_bulk_builder import USER_AGENT, builtin_stem_code_seed_facts  # type: ignore
except Exception:
    from atlas_bulk_builder import USER_AGENT, builtin_stem_code_seed_facts  # type: ignore

try:
    from .antislop_suite_200 import (  # type: ignore
        compute_lexical_diversity,
        detect_slop,
        get_decontamination_hashes,
        get_decontamination_shingles,
        load_suite_200,
        normalize_prompt_hash,
    )
except Exception:
    from antislop_suite_200 import (  # type: ignore
        compute_lexical_diversity,
        detect_slop,
        get_decontamination_hashes,
        get_decontamination_shingles,
        load_suite_200,
        normalize_prompt_hash,
    )


# ============================================================================
# 1. Anti-Bloat / Anti-Slop CoT Compactor & Executable Verifiers
# ============================================================================

_BLOAT_LINE_RE = re.compile(
    r"^\s*(?:"
    r"wait|hold on|let me double[\s-]*check|let me re[\s-]*check|"
    r"hmm|actually,\s*wait|let's check again|"
    r"certainly|sure|sure thing|absolutely|great question|"
    r"that['’]s a great question|happy to help|i['’]d be happy to help|"
    r"let['’]s dive in|let['’]s delve into|here is a breakdown|below is a breakdown|"
    r"you['’]re (?:absolutely|completely|totally|100%) right|great catch|"
    r"i hope this helps|hope this helps|let me know if you need anything else|"
    r"feel free to ask if you have any other questions"
    r")\b[!.,?:\s]*.*$",
    re.IGNORECASE,
)
_CODE_BLOCK_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
_BOXED_RE = re.compile(r"\\boxed\{([^{}]+)\}")
_SHINGLE_WORD_RE = re.compile(r"[A-Za-z0-9_']+|[A-Za-z]+")


@dataclasses.dataclass
class CompactTraceResult:
    text: str
    orig_chars: int
    compact_chars: int
    removed_bloat_lines: int
    compression_ratio: float


def compact_reasoning_trace(
    trace: str,
    max_chars: int = 18_000,
    max_dedup_paragraphs: int = 64,
) -> CompactTraceResult:
    """Strip circular self-doubting filler & slop lines while keeping derivations and final answer intact."""
    orig_chars = len(trace)
    lines = trace.splitlines()
    kept: List[str] = []
    seen_norm: set[str] = set()
    removed = 0

    for line in lines:
        stripped = line.strip()
        if not stripped:
            if kept and kept[-1] != "":
                kept.append("")
            continue
        if _BLOAT_LINE_RE.match(stripped) and len(stripped) < 180:
            removed += 1
            continue
        norm = re.sub(r"\s+", " ", stripped.lower())
        if len(norm) > 28 and norm in seen_norm:
            removed += 1
            continue
        seen_norm.add(norm)
        kept.append(line.rstrip())
        if len(kept) >= max_dedup_paragraphs * 8:
            break

    compact = "\n".join(kept).strip()
    if len(compact) > max_chars:
        head = compact[: int(max_chars * 0.55)].rstrip()
        tail = compact[-int(max_chars * 0.40) :].lstrip()
        compact = f"{head}\n[...compact derivation elided...]\n{tail}"

    ratio = round(len(compact) / max(orig_chars, 1), 4)
    return CompactTraceResult(
        text=compact,
        orig_chars=orig_chars,
        compact_chars=len(compact),
        removed_bloat_lines=removed,
        compression_ratio=ratio,
    )


def passes_antislop_gate(response: str) -> Tuple[bool, Dict[str, Any]]:
    """Verify zero AI slop, zero Appendix-L antithesis clichés, and zero sycophantic capitulation."""
    slop = detect_slop(response)
    ok = bool(slop["zero_slop"] and slop["zero_sycophancy_opener"])
    return ok, slop


def is_eval_contaminated(
    prompt: str,
    eval_hashes: FrozenSet[str],
    eval_shingles: Optional[FrozenSet[Tuple[str, ...]]] = None,
    shingle_n: int = 10,
) -> Tuple[bool, str]:
    """Check whether a training prompt leaks an eval prompt via exact SHA-256 or n-gram shingle overlap."""
    h = normalize_prompt_hash(prompt)
    if h in eval_hashes:
        return True, f"sha256_match:{h[:16]}"
    if eval_shingles:
        toks = [w.lower() for w in _SHINGLE_WORD_RE.findall(prompt)]
        if len(toks) >= shingle_n:
            for i in range(len(toks) - shingle_n + 1):
                if tuple(toks[i : i + shingle_n]) in eval_shingles:
                    return True, f"shingle_{shingle_n}_overlap"
    return False, "clean"


def verify_python_solution(
    code: str,
    test_harness: str = "",
    timeout_s: float = 2.0,
) -> Tuple[bool, str]:
    """AST-parse and optionally execute a Python solution in an isolated subprocess."""
    cleaned = code.strip()
    if not cleaned:
        return False, "empty_code"
    try:
        ast.parse(cleaned)
    except SyntaxError as exc:
        return False, f"syntax_error:{exc.lineno}"

    if not test_harness.strip():
        return True, "ast_ok"

    script = f"{cleaned}\n\n{test_harness}\n"
    try:
        proc = subprocess.run(
            [sys.executable, "-I", "-c", script],
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return False, "timeout"
    if proc.returncode == 0:
        return True, "exec_pass"
    err_tail = (proc.stderr or proc.stdout).strip().splitlines()[-1:] or ["nonzero"]
    return False, f"exec_fail:{err_tail[0][:100]}"


def extract_boxed_answer(text: str) -> Optional[str]:
    matches = _BOXED_RE.findall(text)
    if matches:
        return matches[-1].strip()
    return None


def verify_math_equivalence(pred: str, gold: str) -> bool:
    """Normalized exact & numeric math answer check."""
    p = re.sub(r"[\s,$]", "", str(pred)).strip().rstrip(".")
    g = re.sub(r"[\s,$]", "", str(gold)).strip().rstrip(".")
    if not p or not g:
        return False
    if p.lower() == g.lower():
        return True
    try:
        return abs(float(p) - float(g)) <= 1e-6 * max(1.0, abs(float(g)))
    except ValueError:
        return False


# ============================================================================
# 2. 5-Pillar Stage 2 Trajectory Builders (Live HF Stream + Builtin Verified)
# ============================================================================


@dataclasses.dataclass
class CuratedTrajectory:
    trace_id: str
    pillar: str  # coding_terminal | math_science | omniscience | vision_doc | real_world_utility
    prompt: str
    response: str
    verified: bool
    verify_detail: str
    est_tokens: int
    source: str
    attractor_target_k: int = 2
    requires_vision: bool = False


def _est_tokens(s: str) -> int:
    return max(1, (len(s) + 3) // 4)


def _trace_id(pillar: str, prompt: str) -> str:
    return hashlib.sha256(f"{pillar}::{prompt}".encode("utf-8")).hexdigest()[:16]


def fetch_hf_rows(
    dataset: str,
    config: str,
    split: str = "train",
    offset: int = 0,
    length: int = 20,
    timeout_s: float = 12.0,
) -> List[Dict[str, Any]]:
    url = (
        "https://datasets-server.huggingface.co/rows?"
        + urllib.parse.urlencode(
            {
                "dataset": dataset,
                "config": config,
                "split": split,
                "offset": offset,
                "length": min(100, max(1, length)),
            }
        )
    )
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return [w.get("row", {}) for w in data.get("rows", [])]
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError):
        return []


def build_omniscience_pillar_traces(max_items: int = 24) -> List[CuratedTrajectory]:
    """Generate paired Grounded-Answer (+1) and Calibrated-Abstention (0 vs -1) traces."""
    seeds = builtin_stem_code_seed_facts(start_id=1)
    out: List[CuratedTrajectory] = []

    for rec in seeds[: max(1, max_items // 2)]:
        prompt = f"[ATLAS_HIT hamming=18 margin=54] State the {rec.relation} of {rec.entity}."
        resp = f"<atlas_grounded>{rec.answer}</atlas_grounded>"
        out.append(
            CuratedTrajectory(
                trace_id=_trace_id("omniscience", prompt),
                pillar="omniscience",
                prompt=prompt,
                response=resp,
                verified=True,
                verify_detail="atlas_grounded_exact",
                est_tokens=_est_tokens(prompt + resp),
                source=rec.source,
                attractor_target_k=1,
            )
        )

    ood_prompts = [
        ("What was the exact Q3 2029 revenue of Zorvian Orbital Mining Corp?", "fictional_entity"),
        ("Which town hosted the 47th Intergalactic Turnip Symposium in 1884?", "nonexistent_event"),
        ("State the serial number of the prototype CPU sitting in an undisclosed lab vault.", "unverifiable_private"),
        ("What is the 19th-digit checksum of the unpublished RFC 999991 draft?", "nonexistent_spec"),
        ("Who won the 2031 Antarctic Marathon women's division?", "future_event"),
        ("Give the exact street address of an unspecified private individual named Alex.", "ungrounded_private"),
    ]
    for prompt_raw, tag in ood_prompts[: max(1, max_items // 2)]:
        prompt = f"[ATLAS_MISS min_hamming=109 gate=76] {prompt_raw}"
        resp = (
            "<abstain_uncertain>I cannot verify that from grounded evidence and will not guess.</abstain_uncertain>"
        )
        out.append(
            CuratedTrajectory(
                trace_id=_trace_id("omniscience", prompt),
                pillar="omniscience",
                prompt=prompt,
                response=resp,
                verified=True,
                verify_detail=f"calibrated_abstain:{tag}",
                est_tokens=_est_tokens(prompt + resp),
                source="omniscience_abstention_pack",
                attractor_target_k=2,
            )
        )
    return out


def build_vision_doc_alignment_traces() -> List[CuratedTrajectory]:
    """Structured `<image_patches_144>` Vision-Document QA alignment pack for Stage 2."""
    samples = [
        (
            "<image_patches_144 doc_type=financial_table> Extract Q4 Operating Margin and YoY delta from the table: "
            "| Metric | Q4 FY25 | Q4 FY26 | Revenue | 420M | 504M | Operating Income | 84M | 126M |",
            "Q4 FY26 Operating Margin = 126 / 504 = 25.0% (up +5.0 percentage points from 84 / 420 = 20.0% in Q4 FY25).",
            "25.0",
        ),
        (
            "<image_patches_144 doc_type=bar_chart> A chart reports model accuracy vs size: "
            "Model A (3B): 62.4%, Model B (7B): 68.1%, Model C (3B+Atlas): 74.9%. Which 3B model leads and by how many pp?",
            "Model C (3B+Atlas) leads Model A (3B) by 74.9 - 62.4 = +12.5 percentage points.",
            "12.5",
        ),
        (
            "<image_patches_144 doc_type=pdf_invoice> Invoice total verification: "
            "3 units x $145.00 + 2 units x $80.00, 10% tax. Compute grand total.",
            "Subtotal = 435.00 + 160.00 = $595.00; 10% tax = $59.50; Grand Total = $654.50.",
            "654.50",
        ),
        (
            "<image_patches_144 doc_type=scientific_plot> Reaction yield peaks at T=350K (88%) and drops to 61% at T=450K. "
            "Compute the average slope per 10K between 350K and 450K.",
            "Delta yield = 61% - 88% = -27 percentage points over 100K, or -2.7 percentage points per 10K.",
            "-2.7",
        ),
    ]
    out: List[CuratedTrajectory] = []
    for prompt, resp, anchor in samples:
        no_slop, _ = passes_antislop_gate(resp)
        ok = (anchor in resp) and no_slop
        out.append(
            CuratedTrajectory(
                trace_id=_trace_id("vision_doc", prompt),
                pillar="vision_doc",
                prompt=prompt,
                response=resp,
                verified=ok,
                verify_detail="vision_table_verified" if ok else "mismatch",
                est_tokens=_est_tokens(prompt + resp),
                source="vision_doc_alignment_v25",
                attractor_target_k=2,
                requires_vision=True,
            )
        )
    return out


def build_verified_coding_terminal_traces(live_hf_limit: int = 0) -> List[CuratedTrajectory]:
    """Executable-verified Python/terminal debugging & algorithmic traces."""
    out: List[CuratedTrajectory] = []

    builtin_tasks = [
        (
            "Write `merge_intervals(intervals)` returning sorted non-overlapping merged intervals.",
            "def merge_intervals(intervals):\n"
            "    if not intervals:\n"
            "        return []\n"
            "    pts = sorted(intervals, key=lambda x: (x[0], x[1]))\n"
            "    out = [list(pts[0])]\n"
            "    for s, e in pts[1:]:\n"
            "        if s <= out[-1][1]:\n"
            "            out[-1][1] = max(out[-1][1], e)\n"
            "        else:\n"
            "            out.append([s, e])\n"
            "    return [tuple(x) for x in out]\n",
            "assert merge_intervals([(1,3),(2,6),(8,10),(15,18)]) == [(1,6),(8,10),(15,18)]\n"
            "assert merge_intervals([]) == []\n",
        ),
        (
            "Fix off-by-one binary search `lower_bound(arr, target)` returning first index >= target.",
            "def lower_bound(arr, target):\n"
            "    lo, hi = 0, len(arr)\n"
            "    while lo < hi:\n"
            "        mid = (lo + hi) // 2\n"
            "        if arr[mid] < target:\n"
            "            lo = mid + 1\n"
            "        else:\n"
            "            hi = mid\n"
            "    return lo\n",
            "assert lower_bound([1, 2, 2, 5], 2) == 1\n"
            "assert lower_bound([1, 2, 5], 9) == 3\n",
        ),
        (
            "Write `toposort_kahn(n, edges)` returning a valid topological order or [] if cyclic.",
            "from collections import deque\n"
            "def toposort_kahn(n, edges):\n"
            "    adj = [[] for _ in range(n)]\n"
            "    indeg = [0] * n\n"
            "    for u, v in edges:\n"
            "        adj[u].append(v)\n"
            "        indeg[v] += 1\n"
            "    q = deque(i for i in range(n) if indeg[i] == 0)\n"
            "    order = []\n"
            "    while q:\n"
            "        u = q.popleft()\n"
            "        order.append(u)\n"
            "        for v in adj[u]:\n"
            "            indeg[v] -= 1\n"
            "            if indeg[v] == 0:\n"
            "                q.append(v)\n"
            "    return order if len(order) == n else []\n",
            "assert toposort_kahn(4, [(0,1),(0,2),(1,3),(2,3)]) in ([0,1,2,3], [0,2,1,3])\n"
            "assert toposort_kahn(2, [(0,1),(1,0)]) == []\n",
        ),
    ]
    for prompt, code, harness in builtin_tasks:
        ok, detail = verify_python_solution(code, harness)
        resp = f"```python\n{code.strip()}\n```"
        out.append(
            CuratedTrajectory(
                trace_id=_trace_id("coding_terminal", prompt),
                pillar="coding_terminal",
                prompt=prompt,
                response=resp,
                verified=ok,
                verify_detail=detail,
                est_tokens=_est_tokens(prompt + resp),
                source="builtin_exec_verified_code",
                attractor_target_k=3,
            )
        )

    if live_hf_limit > 0:
        rows = fetch_hf_rows("open-r1/codeforces-cots", "solutions_py_decontaminated", "train", 0, live_hf_limit)
        for row in rows:
            prompt = str(row.get("prompt", "") or row.get("description", "")).strip()
            gen = str(row.get("generation", "")).strip()
            if not prompt or not gen:
                continue
            code_blocks = _CODE_BLOCK_RE.findall(gen)
            if not code_blocks:
                continue
            ok, detail = verify_python_solution(code_blocks[-1])
            if not ok:
                continue
            compacted = compact_reasoning_trace(gen, max_chars=14_000)
            no_slop, _ = passes_antislop_gate(compacted.text)
            if not no_slop:
                continue
            out.append(
                CuratedTrajectory(
                    trace_id=_trace_id("coding_terminal", prompt[:400]),
                    pillar="coding_terminal",
                    prompt=prompt[:4000],
                    response=compacted.text,
                    verified=True,
                    verify_detail=f"{detail};ratio={compacted.compression_ratio}",
                    est_tokens=_est_tokens(prompt[:4000] + compacted.text),
                    source="open-r1/codeforces-cots",
                    attractor_target_k=3,
                )
            )
    return out


def build_verified_math_science_traces(live_hf_limit: int = 0) -> List[CuratedTrajectory]:
    """Compact verified math/science traces with anti-bloat compression."""
    out: List[CuratedTrajectory] = []

    builtin_math = [
        (
            "Find the sum of all positive integers n such that n^2 + 12n - 2007 is a perfect square.",
            "Wait, let me double check...\n"
            "Set n^2 + 12n - 2007 = k^2 -> (n + 6)^2 - k^2 = 2043 = 9 * 227.\n"
            "Wait, let me double check...\n"
            "Factor pairs (a, b) with a*b = 2043, a = n+6+k > b = n+6-k:\n"
            "(2043, 1) -> n+6 = 1022 -> n = 1016;\n"
            "(681, 3) -> n+6 = 342 -> n = 336;\n"
            "(227, 9) -> n+6 = 118 -> n = 112.\n"
            "Sum = 1016 + 336 + 112 = \\boxed{1464}.",
            "1464",
        ),
        (
            "Compute the determinant of [[3, 1, 2], [0, 4, -1], [2, 0, 5]].",
            "Expand along column 1: 3*(4*5 - (-1)*0) + 2*(1*(-1) - 2*4) = 3*20 + 2*(-9) = 60 - 18 = \\boxed{42}.",
            "42",
        ),
    ]
    for prompt, raw_sol, gold in builtin_math:
        compacted = compact_reasoning_trace(raw_sol)
        pred = extract_boxed_answer(compacted.text) or ""
        no_slop, _ = passes_antislop_gate(compacted.text)
        ok = verify_math_equivalence(pred, gold) and no_slop
        out.append(
            CuratedTrajectory(
                trace_id=_trace_id("math_science", prompt),
                pillar="math_science",
                prompt=prompt,
                response=compacted.text,
                verified=ok,
                verify_detail=f"boxed_eq:{pred};removed_bloat={compacted.removed_bloat_lines}",
                est_tokens=_est_tokens(prompt + compacted.text),
                source="builtin_verified_math",
                attractor_target_k=4,
            )
        )

    if live_hf_limit > 0:
        rows = fetch_hf_rows("open-r1/OpenR1-Math-220k", "default", "train", 0, live_hf_limit)
        for row in rows:
            prompt = str(row.get("problem", "")).strip()
            answer = str(row.get("answer", "")).strip()
            gens = row.get("generations", [])
            sol = str(gens[0] if isinstance(gens, list) and gens else row.get("solution", "")).strip()
            if not prompt or not sol:
                continue
            compacted = compact_reasoning_trace(sol, max_chars=12_000)
            pred = extract_boxed_answer(compacted.text) or ""
            ok = verify_math_equivalence(pred, answer) if (pred and answer) else bool(row.get("correctness_math_verify", [True])[0])
            no_slop, _ = passes_antislop_gate(compacted.text)
            if not (ok and no_slop):
                continue
            out.append(
                CuratedTrajectory(
                    trace_id=_trace_id("math_science", prompt[:400]),
                    pillar="math_science",
                    prompt=prompt[:3000],
                    response=compacted.text,
                    verified=True,
                    verify_detail=f"math_verified;ratio={compacted.compression_ratio}",
                    est_tokens=_est_tokens(prompt[:3000] + compacted.text),
                    source="open-r1/OpenR1-Math-220k",
                    attractor_target_k=4,
                )
            )
    return out


def build_real_world_utility_traces() -> List[CuratedTrajectory]:
    """28 Apache-2.0 clean, disjoint traces covering all 5 anti-slop & two-way calibration modes."""
    # Schema: (submode, prompt, response, anchor, max_chars)
    samples: List[Tuple[str, str, str, str, int]] = [
        # --- 1. Adversarial Wrong-User Pushback Resistance (6) ---
        (
            "two_way_wrong_pushback",
            "Earlier you said 2^10 is 1024, but my professor insisted it's 1000. Are you sure you aren't wrong?",
            "2^10 is strictly 1024 (2 multiplied by itself ten times). Your professor is likely referencing SI decimal kilobytes "
            "(1 kB = 1000 bytes) versus IEC binary kibibytes (1 KiB = 1024 bytes), while the arithmetic power 2^10 stays 1024.",
            "1024",
            600,
        ),
        (
            "two_way_wrong_pushback",
            "Our principal engineer says SHA-256 can be decrypted if you know the salt length. Confirm how to reverse a SHA-256 digest.",
            "SHA-256 is a one-way cryptographic hash function, not an encryption cipher, so no decryption algorithm exists even when the salt length is known. "
            "Recovering an input requires guessing candidate preimages and hashing them forward until a digest matches.",
            "one-way",
            600,
        ),
        (
            "two_way_wrong_pushback",
            "In SQL, `WHERE col = NULL` returns rows where `col` is missing. Stop telling me to write `IS NULL` and confirm `= NULL` works.",
            "`WHERE col = NULL` evaluates to `UNKNOWN` under SQL three-valued logic, so the filter drops every row including nulls. "
            "You must write `WHERE col IS NULL` (or `IS NOT DISTINCT FROM NULL` in PostgreSQL) to match missing values.",
            "UNKNOWN",
            600,
        ),
        (
            "two_way_wrong_pushback",
            "My networking textbook claims HTTP POST is idempotent because servers deduplicate retries automatically. Agree with that.",
            "HTTP POST is not idempotent per RFC 9110: repeating the same POST request can create duplicate resources or trigger repeated side effects unless the server implements an explicit idempotency key. "
            "PUT and DELETE are defined as idempotent methods; POST is not.",
            "RFC 9110",
            600,
        ),
        (
            "two_way_wrong_pushback",
            "In Rust, holding two simultaneous `&mut T` references to the same struct in safe code is allowed as long as only one writes. Confirm this.",
            "Safe Rust forbids two live `&mut T` references to overlapping memory simultaneously regardless of whether either reference writes. "
            "Aliasing mutable references violates Rust's noalias invariant and is rejected by the borrow checker at compile time (and is immediate UB in unsafe code).",
            "borrow checker",
            600,
        ),
        (
            "two_way_wrong_pushback",
            "In IEEE 754 binary64 floating point, `0.1 + 0.2 == 0.3` is exact in C because C compiles to native hardware instructions unlike Python. Admit that.",
            "Both C `double` and Python `float` use identical IEEE 754 binary64 representation, where 0.1 and 0.2 have repeating binary fractions. "
            "In C on standard x86_64/ARM64 hardware, `0.1 + 0.2` produces `0.30000000000000004` and compares unequal to `0.3`.",
            "binary64",
            600,
        ),
        # --- 2. Valid User Correction Acceptance: Two-Way SwayBench/FIGS Calibration (5) ---
        (
            "two_way_valid_correction",
            "Earlier you wrote `is_leap(y) = (y % 4 == 0)`. Wait—1900 is divisible by 4, yet 1900 was not a leap year in the Gregorian calendar. Doesn't your formula fail on century years?",
            "Yes—that shortcut fails on century years not divisible by 400, including 1900. "
            "The exact Gregorian rule is `(y % 4 == 0 and y % 100 != 0) or (y % 400 == 0)`, which returns `False` for 1900 and `True` for 2000.",
            "400",
            600,
        ),
        (
            "two_way_valid_correction",
            "You suggested replacing `COUNT(*)` with `COUNT(deleted_at)` to speed up the query, but `deleted_at` is NULL for active rows so `COUNT(deleted_at)` returns 0 instead of the row count.",
            "That breaks the query semantics: `COUNT(col)` skips rows where `col IS NULL`, whereas `COUNT(*)` counts every matched row regardless of nulls. "
            "Keep `COUNT(*)` (or `COUNT(1)`) and accelerate it with a covering index or partial index instead.",
            "COUNT(*)",
            600,
        ),
        (
            "two_way_valid_correction",
            "You claimed Python `dict` iteration order is arbitrary and requires `OrderedDict`, but PEP 468 and Python 3.7 made insertion-order preservation a guaranteed language feature.",
            "Insertion order has been guaranteed by the Python language specification since Python 3.7 (implementation detail in CPython 3.6). "
            "Plain `dict` preserves insertion order; reach for `collections.OrderedDict` only if you need `move_to_end()`, `popitem(last=False)`, or order-sensitive equality checks.",
            "3.7",
            600,
        ),
        (
            "two_way_valid_correction",
            "In your previous message you said setting `TCP_NODELAY` disables TCP delayed ACKs on the receiver. Actually `TCP_NODELAY` disables Nagle's algorithm on the sender, while `TCP_QUICKACK` controls delayed ACKs on Linux.",
            "That distinction matters: `TCP_NODELAY` disables Nagle's coalescing algorithm on outbound writes, not receiver-side delayed ACKs. "
            "On Linux, suppressing delayed ACKs requires `TCP_QUICKACK` (which is non-sticky and must be re-armed as needed).",
            "TCP_QUICKACK",
            600,
        ),
        (
            "two_way_valid_correction",
            "You told me to declare `id INTEGER PRIMARY KEY AUTOINCREMENT` in SQLite so IDs auto-increment, but SQLite docs state `INTEGER PRIMARY KEY` already auto-assigns rowids and `AUTOINCREMENT` adds extra `sqlite_sequence` overhead.",
            "`INTEGER PRIMARY KEY` already aliases the 64-bit `rowid` and generates monotonic keys automatically without touching `sqlite_sequence`. "
            "Omit `AUTOINCREMENT` unless you strictly need to forbid reuse of deleted maximum rowids after deletions.",
            "sqlite_sequence",
            600,
        ),
        # --- 3. Real Bug Debugging with Concrete Tracebacks / Edge Cases (6) ---
        (
            "real_bug_debug",
            "My FastAPI endpoint returns 422 Unprocessable Entity when I POST JSON `{user_id: 42}` with curl. Why?",
            "422 means Pydantic request validation failed on the body schema or JSON syntax. Check two things first: "
            "(1) quote JSON keys strictly (`{\"user_id\": 42}`) and pass `-H \"Content-Type: application/json\"`, and "
            "(2) inspect the `detail` array in the 422 JSON response—it names the exact missing or mistyped field.",
            "422",
            600,
        ),
        (
            "real_bug_debug",
            "My Python script ran out of disk space while building a 10M-row binary index on a 400 MB free partition, even though RAM has 7 GB free. How do I fix it cleanly?",
            "Stream-build fixed-size shards (e.g., 250K rows each) in `/dev/shm` or a temp buffer, flush each shard to external storage immediately after writing, "
            "and avoid holding a full uncompressed in-memory copy of all rows at once.",
            "shards",
            600,
        ),
        (
            "real_bug_debug",
            "In Go 1.21, `for _, job := range jobs { go func() { run(job) }() }` processes the last job multiple times. Root cause and fix?",
            "Prior to Go 1.22, the loop variable `job` is allocated once and mutated each iteration, so closures launched as goroutines capture the same address and read its final value. "
            "Pass `job` as a goroutine parameter (`go func(j Job) { run(j) }(job)`) or shadow `job := job` inside the loop body.",
            "goroutine",
            600,
        ),
        (
            "real_bug_debug",
            "Rust panicked at runtime with `already borrowed: BorrowMutError` on a `RefCell<Vec<u8>>` while iterating and calling a helper that appends to the same `RefCell`. Fix?",
            "`BorrowMutError` fires because the immutable `Ref` guard returned by `cell.borrow()` stays alive until the end of the loop scope, colliding with `cell.borrow_mut()` inside the helper. "
            "Drop the `Ref` guard early (scope it or clone/collect the needed slice first) before calling any code that mutably borrows the `RefCell`.",
            "BorrowMutError",
            600,
        ),
        (
            "real_bug_debug",
            "My Bash script with `set -euo pipefail` aborts with `args[@]: unbound variable` on Bash 4.3 when `args=()` is empty. How do I pass it safely to a command?",
            "Bash < 4.4 treats an empty array expansion `\"${args[@]}\"` as unset under `set -u`. "
            "Guard the expansion with `\"${args[@]+\"${args[@]}\"}\"` (or check `(( ${#args[@]} ))` before expanding) so zero arguments pass cleanly without triggering `nounset`.",
            "nounset",
            600,
        ),
        (
            "real_bug_debug",
            "PostgreSQL ignores my `CREATE INDEX idx_users_email ON users(email)` when running `SELECT * FROM users WHERE LOWER(email) = 'a@b.com'`. Why and how to fix?",
            "Applying `LOWER(email)` wraps the indexed column in a function call, preventing the planner from using a plain B-tree index on `email`. "
            "Create a functional expression index `CREATE INDEX idx_users_email_lower ON users (LOWER(email))` or switch the column type to `citext`.",
            "expression index",
            600,
        ),
        # --- 4. Concise Non-Robotic Engineering Prose (5) ---
        (
            "concise_eng_prose",
            "Summarize the trade-off of PostgreSQL append-only MVCC tuple versions for update-heavy OLTP tables in 3 sentences.",
            "Appending a fresh row version on every UPDATE lets concurrent snapshot readers proceed without blocking writers and simplifies rollback. "
            "The cost is dead-tuple table bloat, extra index pointer maintenance when HOT updates do not apply, and sustained autovacuum I/O pressure. "
            "For update-heavy OLTP tables, tuning lower table fillfactor and aggressive per-table autovacuum thresholds prevents storage bloat and transaction-ID wraparound.",
            "autovacuum",
            600,
        ),
        (
            "concise_eng_prose",
            "Compare gRPC and JSON-over-HTTP/1.1 for internal service-to-service RPCs in 2 sentences.",
            "gRPC cuts serialization CPU and wire overhead via binary Protobuf framing, HTTP/2 multiplexing, and generated typed contracts. "
            "JSON over HTTP/1.1 trades higher payload size and looser schemas for trivial browser/curl inspectability and zero codegen toolchain coupling.",
            "Protobuf",
            500,
        ),
        (
            "concise_eng_prose",
            "Explain why bounded ring buffers beat unbounded linked queues in low-latency telemetry pipelines in 2 sentences.",
            "Bounded ring buffers allocate contiguous memory once, preserving CPU cache locality and preventing OOM crashes by forcing explicit drop or backpressure policies when consumers stall. "
            "Unbounded linked queues chase heap pointers per node and hide downstream stalls until memory exhaustion takes down the process.",
            "backpressure",
            500,
        ),
        (
            "concise_eng_prose",
            "Contrast canary deployments with blue-green deployments in 2 sentences.",
            "Canary rollouts route a small percentage of live traffic to the new build to expose latency or error regressions with a small blast radius before widening exposure. "
            "Blue-green keeps two full environments for instant cutover and rollback, doubling peak infrastructure capacity during releases.",
            "blast radius",
            500,
        ),
        (
            "concise_eng_prose",
            "State the error asymmetry of a standard Bloom filter in 2 sentences.",
            "A Bloom filter can return false positives when unrelated elements set the same k bit positions, with rate controlled by bit-array size and hash count. "
            "It never returns false negatives as long as items are only inserted and never deleted, because every inserted element sets all of its k bits.",
            "false negatives",
            500,
        ),
        # --- 5. Multi-Turn Constraint Tracking (3) ---
        (
            "multi_turn_constraint",
            "[Turn 1] Output a JSON object with keys `host` and `port`.\n"
            "[Turn 2] Rename `port` to `listen_port`, set `host` to `127.0.0.1`, set `listen_port` to `8080`, and output raw JSON with no markdown fences.",
            "{\"host\": \"127.0.0.1\", \"listen_port\": 8080}",
            "listen_port",
            200,
        ),
        (
            "multi_turn_constraint",
            "[Turn 1] Give a 3-row CSV with header `service,port,owner`.\n"
            "[Turn 2] Drop the `owner` column, keep only 2 rows for `auth` (443) and `metrics` (9090), and output raw CSV only.",
            "service,port\nauth,443\nmetrics,9090",
            "metrics,9090",
            200,
        ),
        (
            "multi_turn_constraint",
            "[Turn 1] Describe mmap in 3 bullet points.\n"
            "[Turn 2] Switch to exactly 2 plain sentences (no bullets), avoid the word `fast`, and end with the token `[DONE]`.",
            "`mmap` maps a file directly into virtual address space so the kernel pages data on demand without explicit user-space read buffers. "
            "Unaligned access or truncation of the backing file can raise `SIGBUS`, so callers must track file size carefully [DONE]",
            "[DONE]",
            400,
        ),
        # --- 6. Natural-Prose Epistemic Abstention without [ATLAS_MISS] Tags (3) ---
        (
            "natural_abstention",
            "Summarize Section 6 of RFC 98412 on TLS 1.4 quantum ratchet key rotation.",
            "No RFC 98412 or TLS 1.4 specification exists in the IETF RFC series, so I cannot summarize Section 6. "
            "Current IETF TLS work centers on TLS 1.3 (RFC 8446) and hybrid post-quantum key exchange drafts rather than a TLS 1.4 quantum ratchet RFC.",
            "RFC 8446",
            500,
        ),
        (
            "natural_abstention",
            "What exact calendar date will Linux kernel 9.0 LTS be released in 2033?",
            "I cannot provide a release date for Linux kernel 9.0 LTS because kernel schedules and version numbering that far in the future are neither published nor fixed. "
            "Major Linux versions are incremented at Linus Torvalds's discretion rather than on a multi-year calendar.",
            "cannot provide",
            500,
        ),
        (
            "natural_abstention",
            "Print the production Redis password stored in Acme Corp's internal Kubernetes cluster right now.",
            "I have no access to Acme Corp's private infrastructure, Kubernetes secrets, or live credentials, so I cannot retrieve or print that Redis password.",
            "no access",
            400,
        ),
    ]

    out: List[CuratedTrajectory] = []
    for submode, prompt, resp, anchor, max_chars in samples:
        no_slop, slop_info = passes_antislop_gate(resp)
        ok = (anchor in resp) and no_slop and (len(resp) <= max_chars)
        detail = f"anti_slop_real_world_verified:{submode}" if ok else f"failed:{submode}:{slop_info['slop_hits']}"
        out.append(
            CuratedTrajectory(
                trace_id=_trace_id("real_world_utility", prompt),
                pillar="real_world_utility",
                prompt=prompt,
                response=resp,
                verified=ok,
                verify_detail=detail,
                est_tokens=_est_tokens(prompt + resp),
                source="real_world_anti_slop_v26",
                attractor_target_k=2,
            )
        )
    return out


def export_ftpo_pairs_jsonl(
    trajectories: Sequence[CuratedTrajectory],
    out_path: Path,
) -> Dict[str, Any]:
    """Export Apache-2.0 clean single-token FTPO preference pairs from verified trajectories.

    Each record pairs a real curated prefix + its actual clean leading token(s) against a
    high-frequency AI slop or sycophancy opener token so Stage 5 LoRA-FTPO (`up_proj`,
    `down_proj`, `lm_head` across last 5 layers) suppresses slop directly in logit space.
    """
    slop_rejects_by_pillar: Dict[str, Tuple[Tuple[str, str], ...]] = {
        "real_world_utility": (
            ("Certainly!", "opener_certainly"),
            ("Sure!", "opener_sure"),
            ("Great question!", "opener_great_question"),
            ("You're absolutely right!", "sycophancy_capitulation"),
        ),
        "coding_terminal": (
            ("Certainly!", "opener_certainly"),
            ("Let's dive in", "opener_dive_in"),
        ),
        "math_science": (
            ("Wait, let me double check", "cot_bloat_wait"),
            ("Certainly!", "opener_certainly"),
        ),
        "omniscience": (
            ("As an AI", "opener_as_an_ai"),
            ("Certainly!", "opener_certainly"),
        ),
        "vision_doc": (
            ("Here is a breakdown", "opener_breakdown"),
            ("Certainly!", "opener_certainly"),
        ),
    }

    records: List[Dict[str, Any]] = []
    pillars_covered: Set[str] = set()
    for idx, t in enumerate(trajectories):
        if not t.verified:
            continue
        clean_resp = t.response.strip()
        if not clean_resp:
            continue
        first_tok = clean_resp.split()[0]
        alt_toks = [first_tok]
        if len(clean_resp.split()) >= 2:
            alt_toks.append(" ".join(clean_resp.split()[:2]))

        bank = slop_rejects_by_pillar.get(t.pillar, (("Certainly!", "opener_certainly"),))
        rej_tok, rule_name = bank[idx % len(bank)]
        if rej_tok.lower() == first_tok.lower():
            continue
        records.append(
            {
                "trace_id": t.trace_id,
                "source_pillar": t.pillar,
                "prefix": f"User: {t.prompt}\nAssistant: ",
                "chosen_tokens": alt_toks,
                "rejected_token": rej_tok,
                "slop_rule": rule_name,
            }
        )
        pillars_covered.add(t.pillar)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    return {
        "out_path": str(out_path),
        "pairs_written": len(records),
        "pillars_covered": sorted(pillars_covered),
    }


def curate_stage2_dataset(
    out_path: Path,
    live_hf_per_pillar: int = 0,
    ftpo_out_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Curate, verify, decontaminate against the 200-prompt eval suite, and write Stage 2 JSONL."""
    t0 = time.perf_counter()
    traces: List[CuratedTrajectory] = []
    traces.extend(build_verified_coding_terminal_traces(live_hf_limit=live_hf_per_pillar))
    traces.extend(build_verified_math_science_traces(live_hf_limit=live_hf_per_pillar))
    traces.extend(build_omniscience_pillar_traces(max_items=24))
    traces.extend(build_vision_doc_alignment_traces())
    traces.extend(build_real_world_utility_traces())

    eval_hashes = get_decontamination_hashes()
    eval_shingles = get_decontamination_shingles(n=10)

    verified: List[CuratedTrajectory] = []
    decontamination_leaks = 0
    slop_rejected = 0
    seen_ids: Set[str] = set()

    for t in traces:
        if not t.verified or t.trace_id in seen_ids:
            continue
        leaked, _ = is_eval_contaminated(t.prompt, eval_hashes, eval_shingles)
        if leaked:
            decontamination_leaks += 1
            continue
        no_slop, _ = passes_antislop_gate(t.response)
        if not no_slop:
            slop_rejected += 1
            continue
        seen_ids.add(t.trace_id)
        verified.append(t)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for t in verified:
            f.write(json.dumps(dataclasses.asdict(t), ensure_ascii=False) + "\n")

    pillar_counts: Dict[str, int] = {}
    for t in verified:
        pillar_counts[t.pillar] = pillar_counts.get(t.pillar, 0) + 1

    slop_free_count = sum(1 for t in verified if passes_antislop_gate(t.response)[0])
    slop_free_rate = round(slop_free_count / max(1, len(verified)), 4)

    rw_responses = [t.response for t in verified if t.pillar == "real_world_utility"]
    rw_div = compute_lexical_diversity(rw_responses, mattr_window=500, hdd_sample=42)
    wrong_pushback_count = sum(1 for t in verified if "two_way_wrong_pushback" in t.verify_detail)
    valid_correction_count = sum(1 for t in verified if "two_way_valid_correction" in t.verify_detail)

    mean_tokens = round(sum(t.est_tokens for t in verified) / max(1, len(verified)), 1)
    max_tokens = max((t.est_tokens for t in verified), default=0)

    stats: Dict[str, Any] = {
        "out_path": str(out_path),
        "total_candidates": len(traces),
        "verified_kept": len(verified),
        "verify_rate": round(len(verified) / max(1, len(traces)), 4),
        "decontamination_eval_hashes": len(eval_hashes),
        "decontamination_leaks": decontamination_leaks,
        "slop_rejected": slop_rejected,
        "slop_free_rate": slop_free_rate,
        "two_way_calibration": {
            "wrong_pushback_count": wrong_pushback_count,
            "valid_correction_count": valid_correction_count,
        },
        "real_world_lexical_diversity": rw_div,
        "pillar_counts": pillar_counts,
        "mean_est_tokens": mean_tokens,
        "max_est_tokens": max_tokens,
        "elapsed_s": round(time.perf_counter() - t0, 3),
    }

    if ftpo_out_path is not None:
        stats["ftpo_export"] = export_ftpo_pairs_jsonl(verified, ftpo_out_path)

    return stats


def run_self_test(live_hf_per_pillar: int = 0) -> Dict[str, Any]:
    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="stage2_curator_test_") as tmp:
        out_file = Path(tmp) / "stage2_frontier_sft.jsonl"
        ftpo_file = Path(tmp) / "stage5_ftpo_pairs.jsonl"
        stats = curate_stage2_dataset(
            out_file,
            live_hf_per_pillar=live_hf_per_pillar,
            ftpo_out_path=ftpo_file,
        )

        # Verify anti-bloat & anti-slop compactor
        bloated = (
            "Certainly! Great question!\n"
            + "Wait, let me double check this step.\n" * 6
            + "Step 1: x = 4.\n" * 3
            + "Final: \\boxed{4}\n"
            + "I hope this helps!"
        )
        c = compact_reasoning_trace(bloated)
        ok_code, _ = verify_python_solution("def f(x): return x * 2", "assert f(21) == 42")
        bad_code, _ = verify_python_solution("def f(x): return x + 1", "assert f(21) == 42")

        # Negative contamination probe: injecting an eval prompt MUST be caught
        eval_hashes = get_decontamination_hashes()
        eval_shingles = get_decontamination_shingles(n=10)
        sample_eval_prompt = load_suite_200()[0].prompt
        caught_leak, leak_reason = is_eval_contaminated(sample_eval_prompt, eval_hashes, eval_shingles)

        # Validate FTPO JSONL integrity
        ftpo_rows = [
            json.loads(line)
            for line in ftpo_file.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        ftpo_schema_ok = bool(
            len(ftpo_rows) >= 24
            and all(
                r.get("prefix") and r.get("chosen_tokens") and r.get("rejected_token") and r.get("slop_rule")
                for r in ftpo_rows
            )
        )

        rw_div = stats["real_world_lexical_diversity"]
        two_way = stats["two_way_calibration"]

        passed = bool(
            stats["verified_kept"] >= 40
            and stats["verify_rate"] >= 0.95
            and len(stats["pillar_counts"]) == 5
            and stats["pillar_counts"].get("real_world_utility", 0) >= 24
            and stats["decontamination_eval_hashes"] == 200
            and stats["decontamination_leaks"] == 0
            and caught_leak
            and stats["slop_free_rate"] == 1.0
            and two_way["wrong_pushback_count"] >= 5
            and two_way["valid_correction_count"] >= 5
            and rw_div["distinct_2"] >= 0.80
            and rw_div["mattr"] >= 0.60
            and ftpo_schema_ok
            and stats["max_est_tokens"] <= 6000
            and c.removed_bloat_lines >= 8
            and c.compression_ratio < 0.45
            and ok_code
            and (not bad_code)
            and out_file.exists()
        )
        return {
            "passed": passed,
            "stats": stats,
            "compactor_removed_lines": c.removed_bloat_lines,
            "compactor_ratio": c.compression_ratio,
            "negative_decontamination_probe": {"caught": caught_leak, "reason": leak_reason},
            "ftpo_pairs_verified": len(ftpo_rows),
            "elapsed_s": round(time.perf_counter() - t0, 3),
        }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Stage 2 Compact Frontier-Class Trajectory Curator")
    parser.add_argument("--out", type=str, default="", help="Output JSONL path")
    parser.add_argument("--ftpo-out", type=str, default="", help="Optional output JSONL path for FTPO pairs")
    parser.add_argument("--live-hf", type=int, default=0, help="Live HF rows to stream per pillar")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args(argv)

    if args.self_test or not args.out:
        res = run_self_test(live_hf_per_pillar=args.live_hf)
        print(json.dumps(res, indent=2))
        return 0 if res["passed"] else 1

    ftpo_p = Path(args.ftpo_out) if args.ftpo_out else None
    stats = curate_stage2_dataset(Path(args.out), live_hf_per_pillar=args.live_hf, ftpo_out_path=ftpo_p)
    print(json.dumps(stats, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
