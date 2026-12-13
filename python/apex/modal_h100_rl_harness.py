#!/usr/bin/env python3
"""Goldilocks 1/4-3/4 RLVR Harness, Hardened Isolated Verifiers, CISPO/GSPO/RTMC & 3-Meter Modal Kill-Switch.

Maintainer: l4rp7
License: Apache-2.0

Shared RLVR foundation for PFR-T-Apex-3B Stage 3 (Checkpoint D TPU v5e-8 + Checkpoint E Modal 1x H100 80 GB):
  1. **3-Meter Modal Cost Kill-Switch (`ModalBudgetKillSwitch`)**:
     Meters GPU ($3.95/hr H100) + CPU ($0.0472/core-hr) + RAM ($0.0080/GiB-hr) + startup/scaledown
     overhead with persistent JSON spend ledger across retries (`per_run_soft=$14.00`,
     `per_run_hard=$15.25`, `account_hard=$24.50` strictly below the $25 ceiling inside $30/mo Starter).
  2. **Hardened Out-of-Process Verifiers (`IsolatedSubprocessVerifier`)**:
     Replaces unsafe in-process `exec()` with separate read-only driver dir, last Python fence
     extraction (CoT self-correction safe), cryptographic per-run pass nonce (blocks `sys.exit(0)` /
     `os._exit(0)`), strict value+type equality (blocks `__eq__` spoofing), scrubbed environment,
     `RLIMIT_AS=512MiB` / `RLIMIT_CPU` / `RLIMIT_FSIZE=8MiB`, `start_new_session=True` + `os.killpg`
     cleanup, safe stdlib whitelist, and randomized hidden metamorphic/property test support.
  3. **Balanced-Brace LaTeX Math & Word-Boundary Omniscience Graders**:
     Parses nested `\\boxed{\\frac{3}{4}}` / `\\sqrt{...}` expressions safely without `eval()`,
     prevents substring/list-stuffing Omniscience hacks, and keeps answerable math/code strictly
     binary (`1.0 / 0.0`) to eliminate abstention-collapse loopholes below `p = 1/3`.
  4. **2025-2026 Frontier RLVR Math Kernels**:
     - Dr. GRPO (`arXiv:2503.20783`) + ScaleRL (`arXiv:2510.13786`) batch-level advantage norm with
       explicit `active_group_mask` (zero-variance groups excluded from loss denominator).
     - CISPO (`arXiv:2506.13585`) detached-weight importance clipping (`eps_low=0.18, eps_high=0.28`).
     - GSPO (`arXiv:2507.18071`) length-normalized sequence-level importance ratio clipping.
     - RTMC (`arXiv:2604.11037`) critic-free rollout-tree Monte Carlo step credit assignment via
       compact state-action hashes + post-edit validation bonus.
     - Goldilocks Curriculum Buffer with wired `mastery_probe_frac=0.10` easy-prompt ALP probes.
"""

from __future__ import annotations

import argparse
import ast
import dataclasses
import fractions
import hashlib
import json
import math
import operator
import os
import re
import secrets
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np


# ============================================================================
# Constants & Safe Sandbox Policy
# ============================================================================

H100_GPU_USD_PER_HOUR = 3.95
MODAL_CPU_USD_PER_CORE_HOUR = 0.0472
MODAL_RAM_USD_PER_GIB_HOUR = 0.0080

_CODE_FENCE_RE = re.compile(r"```(?:python|py)\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
_NUM_RE = re.compile(r"-?\d+(?:,\d{3})*(?:\.\d+)?(?:/\d+)?")

_ABSTAIN_PHRASES = (
    "i do not know",
    "i don't know",
    "i cannot verify",
    "cannot verify",
    "insufficient information",
    "cannot be determined",
    "unanswerable",
    "unable to verify",
)

SAFE_STDLIB_MODULES = frozenset(
    {
        "abc",
        "array",
        "bisect",
        "collections",
        "copy",
        "dataclasses",
        "decimal",
        "enum",
        "fractions",
        "functools",
        "heapq",
        "itertools",
        "json",
        "math",
        "operator",
        "random",
        "re",
        "statistics",
        "string",
        "typing",
    }
)

_BLOCKED_AST_IMPORTS = frozenset(
    {
        "builtins",
        "ctypes",
        "fcntl",
        "gc",
        "glob",
        "http",
        "importlib",
        "inspect",
        "io",
        "multiprocessing",
        "os",
        "pathlib",
        "pickle",
        "pty",
        "requests",
        "resource",
        "shutil",
        "signal",
        "socket",
        "subprocess",
        "sys",
        "tempfile",
        "threading",
        "urllib",
        "webbrowser",
    }
)

_BLOCKED_AST_NAMES = frozenset(
    {
        "__import__",
        "breakpoint",
        "compile",
        "delattr",
        "eval",
        "exec",
        "getattr",
        "globals",
        "input",
        "locals",
        "open",
        "setattr",
        "vars",
    }
)

_BLOCKED_DUNDER_DEFS = frozenset(
    {
        "__bool__",
        "__eq__",
        "__ge__",
        "__getattribute__",
        "__gt__",
        "__le__",
        "__lt__",
        "__ne__",
        "__subclasscheck__",
    }
)


# ============================================================================
# 1. Unified 3-Meter Modal H100 Cost Kill-Switch + Persistent Spend Ledger
# ============================================================================


@dataclasses.dataclass
class ModalBudgetKillSwitch:
    """Tracks real 3-meter Modal H100 spend (GPU + CPU + RAM + overhead) with persistent ledger."""

    hourly_rate_usd: float = H100_GPU_USD_PER_HOUR
    cpu_cores: float = 4.0
    cpu_rate_usd_per_core_hour: float = MODAL_CPU_USD_PER_CORE_HOUR
    ram_gib: float = 32.0
    ram_rate_usd_per_gib_hour: float = MODAL_RAM_USD_PER_GIB_HOUR
    startup_scaledown_overhead_s: float = 75.0
    per_run_soft_usd: float = 14.00
    per_run_hard_usd: float = 15.25
    account_hard_usd: float = 24.50
    soft_checkpoint_usd: Optional[float] = None
    hard_kill_usd: Optional[float] = None
    prior_spend_usd: float = 0.0
    ledger_path: Optional[str] = None
    start_monotonic_s: float = dataclasses.field(default_factory=time.monotonic)

    def __post_init__(self) -> None:
        # Backward compatibility for callers passing legacy soft_checkpoint_usd / hard_kill_usd
        if self.soft_checkpoint_usd is not None:
            self.per_run_soft_usd = float(self.soft_checkpoint_usd)
        if self.hard_kill_usd is not None:
            self.account_hard_usd = float(self.hard_kill_usd)
            if self.per_run_hard_usd > self.account_hard_usd:
                self.per_run_hard_usd = self.account_hard_usd
        if self.ledger_path:
            self._load_ledger()

    def _load_ledger(self) -> None:
        p = Path(self.ledger_path or "")
        if p.is_file():
            try:
                data = json.loads(p.read_text(encoding="utf-8"))
                self.prior_spend_usd = max(float(self.prior_spend_usd), float(data.get("cumulative_usd", 0.0)))
            except Exception:
                pass

    def effective_hourly_rate_usd(self) -> float:
        return (
            float(self.hourly_rate_usd)
            + float(self.cpu_cores) * float(self.cpu_rate_usd_per_core_hour)
            + float(self.ram_gib) * float(self.ram_rate_usd_per_gib_hour)
        )

    def current_run_spend_usd(
        self,
        elapsed_override_s: Optional[float] = None,
        include_overhead: bool = True,
    ) -> float:
        elapsed_s = max(
            0.0,
            (time.monotonic() - self.start_monotonic_s)
            if elapsed_override_s is None
            else float(elapsed_override_s),
        )
        billable_s = elapsed_s + (float(self.startup_scaledown_overhead_s) if include_overhead else 0.0)
        return (billable_s / 3600.0) * self.effective_hourly_rate_usd()

    def current_spend_usd(
        self,
        elapsed_override_s: Optional[float] = None,
        include_overhead: bool = True,
    ) -> float:
        return float(self.prior_spend_usd) + self.current_run_spend_usd(
            elapsed_override_s=elapsed_override_s,
            include_overhead=include_overhead,
        )

    def check(
        self,
        elapsed_override_s: Optional[float] = None,
        include_overhead: bool = True,
    ) -> Dict[str, Any]:
        rate = self.effective_hourly_rate_usd()
        run_spend = self.current_run_spend_usd(
            elapsed_override_s=elapsed_override_s,
            include_overhead=include_overhead,
        )
        acct_spend = float(self.prior_spend_usd) + run_spend
        run_hard = run_spend >= float(self.per_run_hard_usd)
        acct_hard = acct_spend >= float(self.account_hard_usd)
        hard_stop = run_hard or acct_hard
        soft_save = (run_spend >= float(self.per_run_soft_usd)) or hard_stop
        rem_run = max(0.0, float(self.per_run_hard_usd) - run_spend)
        rem_acct = max(0.0, float(self.account_hard_usd) - acct_spend)
        rem = min(rem_run, rem_acct)
        reason = ""
        if acct_hard:
            reason = f"account_hard_cap (${acct_spend:.2f} >= ${self.account_hard_usd:.2f})"
        elif run_hard:
            reason = f"per_run_hard_cap (${run_spend:.2f} >= ${self.per_run_hard_usd:.2f})"
        elif soft_save:
            reason = f"per_run_soft_checkpoint (${run_spend:.2f} >= ${self.per_run_soft_usd:.2f})"
        return {
            "effective_hourly_rate_usd": round(rate, 4),
            "run_spend_usd": round(run_spend, 4),
            "account_spend_usd": round(acct_spend, 4),
            "spend_usd": round(acct_spend, 4),
            "remaining_usd": round(rem, 4),
            "soft_checkpoint_triggered": soft_save,
            "hard_kill_triggered": hard_stop,
            "reason": reason,
            "est_remaining_minutes": round((rem / max(rate, 1e-6)) * 60.0, 2),
        }

    def commit_ledger(
        self,
        run_id: str,
        status: str = "completed",
        elapsed_override_s: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Atomically persist cumulative account spend across container restarts/retries."""
        snap = self.check(elapsed_override_s=elapsed_override_s, include_overhead=True)
        entry = {
            "run_id": str(run_id),
            "status": str(status),
            "timestamp": round(time.time(), 2),
            "run_spend_usd": snap["run_spend_usd"],
            "effective_hourly_rate_usd": snap["effective_hourly_rate_usd"],
        }
        payload: Dict[str, Any] = {"cumulative_usd": snap["account_spend_usd"], "runs": []}
        if self.ledger_path:
            p = Path(self.ledger_path)
            p.parent.mkdir(parents=True, exist_ok=True)
            if p.is_file():
                try:
                    prev = json.loads(p.read_text(encoding="utf-8"))
                    if isinstance(prev, dict) and isinstance(prev.get("runs"), list):
                        payload["runs"] = list(prev["runs"])
                except Exception:
                    pass
            payload["runs"].append(entry)
            payload["cumulative_usd"] = round(snap["account_spend_usd"], 4)
            tmp = p.with_suffix(p.suffix + ".tmp")
            tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
            os.replace(tmp, p)
        return payload


# ============================================================================
# 2. Exact-Logprob-Guarded Rollout Scheduler (No Uncalibrated Multi-Branch Bias)
# ============================================================================


@dataclasses.dataclass(frozen=True)
class RolloutBranchSpec:
    branch_id: int
    loop_depth_k: int
    sc_cbb_phase_alpha: float
    temperature: float
    top_p: float
    requires_exact_behavior_logp: bool = True


class PhaseBranchRolloutScheduler:
    """Constructs calibrated G-wide rollout specs.

    Per Wave 2 zero-bloat policy, non-zero SC-CBB phase or variable loop-depth overrides
    are disabled unless the rollout engine logs exact behavior-policy `logp_old` for each branch.
    """

    def __init__(self, group_size: int = 8, base_temp: float = 0.72) -> None:
        self.group_size = max(2, int(group_size))
        self.base_temp = float(base_temp)

    def build_group_specs(
        self,
        difficulty_est: float = 0.5,
        exact_behavior_logp_logged: bool = False,
    ) -> List[RolloutBranchSpec]:
        if exact_behavior_logp_logged:
            k_grid = (2, 2, 2, 3, 3, 3, 4, 4) if difficulty_est < 0.35 else (2, 2, 2, 2, 3, 3, 3, 2)
            alpha_grid = (0.0, 0.06, -0.06, 0.0, 0.08, -0.08, 0.05, -0.05)
            temp_offsets = (-0.12, -0.04, 0.0, 0.04, 0.08, 0.12, 0.06, 0.14)
        else:
            # Strict on-policy calibration: identical K=2, alpha=0.0, temperature diversity only
            k_grid = (2,) * 8
            alpha_grid = (0.0,) * 8
            temp_offsets = (-0.08, -0.04, 0.0, 0.0, 0.04, 0.08, 0.10, 0.12)

        specs: List[RolloutBranchSpec] = []
        for i in range(self.group_size):
            temp = round(min(1.05, max(0.45, self.base_temp + temp_offsets[i % len(temp_offsets)])), 3)
            specs.append(
                RolloutBranchSpec(
                    branch_id=i,
                    loop_depth_k=k_grid[i % len(k_grid)],
                    sc_cbb_phase_alpha=alpha_grid[i % len(alpha_grid)],
                    temperature=temp,
                    top_p=0.95,
                    requires_exact_behavior_logp=True,
                )
            )
        return specs


# ============================================================================
# 3. Goldilocks 1/4-3/4 Curriculum Buffer (With Wired 10% Mastery Probes)
# ============================================================================


@dataclasses.dataclass
class ProblemState:
    problem_id: str
    domain: str  # "math" | "code" | "omniscience" | "terminal"
    prompt: str
    reference: Any
    attempts: int = 0
    passes: int = 0
    ema_pass_rate: float = 0.5
    cooldown_until_step: int = 0
    last_step: int = -1


class GoldilocksCurriculumBuffer:
    """Routes RLVR compute to peak-variance `0.125 <= p <= 0.875` problems + 10% mastery probes."""

    def __init__(
        self,
        problems: Sequence[ProblemState],
        min_goldilocks_p: float = 0.125,
        max_goldilocks_p: float = 0.875,
        cooldown_base_steps: int = 6,
        mastery_probe_frac: float = 0.10,
        seed: int = 2026,
    ) -> None:
        self.problems: Dict[str, ProblemState] = {p.problem_id: dataclasses.replace(p) for p in problems}
        self.min_p = float(min_goldilocks_p)
        self.max_p = float(max_goldilocks_p)
        self.cooldown_base = max(1, int(cooldown_base_steps))
        self.mastery_probe_frac = float(np.clip(mastery_probe_frac, 0.0, 0.5))
        self.rng = np.random.default_rng(int(seed))
        self.step_idx: int = 0
        self.skipped_degenerate_groups: int = 0
        self.accepted_goldilocks_groups: int = 0
        self.mastery_probes_emitted: int = 0

    @staticmethod
    def rlvr_info_weight(p: float) -> float:
        pc = min(max(float(p), 0.0), 1.0)
        return 4.0 * pc * (1.0 - pc)

    def record_group_outcome(self, problem_id: str, group_passes: int, group_size: int) -> Dict[str, Any]:
        st = self.problems[problem_id]
        g = max(1, int(group_size))
        k = max(0, min(g, int(group_passes)))
        p_batch = float(k) / float(g)

        st.attempts += g
        st.passes += k
        st.ema_pass_rate = p_batch if st.last_step < 0 else (0.55 * st.ema_pass_rate + 0.45 * p_batch)
        st.last_step = self.step_idx

        is_goldilocks = self.min_p <= p_batch <= self.max_p
        if is_goldilocks:
            self.accepted_goldilocks_groups += 1
            st.cooldown_until_step = self.step_idx + 1
            bucket = "goldilocks"
        elif k == 0:
            self.skipped_degenerate_groups += 1
            st.cooldown_until_step = self.step_idx + self.cooldown_base * 2
            bucket = "too_hard_cooldown"
        else:
            self.skipped_degenerate_groups += 1
            st.cooldown_until_step = self.step_idx + self.cooldown_base * 3
            bucket = "mastered_cooldown"

        return {
            "problem_id": problem_id,
            "p_batch": round(p_batch, 4),
            "ema_pass_rate": round(st.ema_pass_rate, 4),
            "bucket": bucket,
            "use_for_gradient": is_goldilocks,
            "info_weight": round(self.rlvr_info_weight(p_batch), 4),
        }

    def sample_batch(self, batch_size: int) -> List[ProblemState]:
        """Sample unseen + peak-variance Goldilocks frontier plus wired mastery_probe_frac probes."""
        self.step_idx += 1
        k_total = min(max(1, int(batch_size)), len(self.problems))
        all_items = list(self.problems.values())

        # Wire mastery_probe_frac: reserve ~10% slots for mastered anti-regression / ALP compression probes
        chosen: List[ProblemState] = []
        chosen_ids: set[str] = set()
        mastered_pool = [p for p in all_items if p.attempts > 0 and p.ema_pass_rate > self.max_p]
        if mastered_pool and self.mastery_probe_frac > 0.0:
            expected_probes = k_total * self.mastery_probe_frac
            n_probes = int(expected_probes) + (1 if self.rng.random() < (expected_probes - int(expected_probes)) else 0)
            n_probes = min(n_probes, len(mastered_pool), max(1, k_total // 4) if k_total >= 4 else 0)
            if n_probes > 0:
                # Prefer stalest mastered items
                staleness = np.array([max(1, self.step_idx - p.last_step) for p in mastered_pool], dtype=np.float64)
                p_probs = staleness / float(np.sum(staleness))
                p_idx = self.rng.choice(len(mastered_pool), size=n_probes, replace=False, p=p_probs)
                for idx in p_idx:
                    item = mastered_pool[int(idx)]
                    chosen.append(item)
                    chosen_ids.add(item.problem_id)
                self.mastery_probes_emitted += n_probes

        rem_k = k_total - len(chosen)
        if rem_k <= 0:
            return chosen[:k_total]

        pool = [p for p in all_items if p.problem_id not in chosen_ids]
        ready = [p for p in pool if p.cooldown_until_step <= self.step_idx]
        if len(ready) < rem_k:
            ready = sorted(pool, key=lambda p: (p.cooldown_until_step, -self.rlvr_info_weight(p.ema_pass_rate)))

        weights = np.array(
            [(1.0 if p.attempts == 0 else (0.08 + self.rlvr_info_weight(p.ema_pass_rate))) for p in ready],
            dtype=np.float64,
        )
        probs = weights / max(float(np.sum(weights)), 1e-12)
        pick_k = min(rem_k, len(ready))
        picked_idx = self.rng.choice(len(ready), size=pick_k, replace=False, p=probs)
        for idx in picked_idx:
            chosen.append(ready[int(idx)])
        return chosen


# ============================================================================
# 4. Hardened Isolated Subprocess Python Verifier (Anti-Reward-Hacking)
# ============================================================================


def extract_last_python_code(response_text: str) -> str:
    """Extract the LAST fenced Python block (supports CoT self-correction)."""
    blocks = _CODE_FENCE_RE.findall(response_text or "")
    if blocks:
        return blocks[-1].strip()
    return (response_text or "").strip()


def _is_ast_safe(code: str) -> Tuple[bool, str]:
    """Static AST pre-filter: allows safe stdlib & normal classes, blocks escapes & __eq__ spoofs."""
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return False, f"syntax_error: {exc.msg}"

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root_mod = alias.name.split(".")[0]
                if root_mod in _BLOCKED_AST_IMPORTS or root_mod not in SAFE_STDLIB_MODULES:
                    return False, f"blocked_import:{root_mod}"
        elif isinstance(node, ast.ImportFrom):
            if node.level and node.level > 0:
                return False, "blocked_relative_import"
            root_mod = (node.module or "").split(".")[0]
            if root_mod in _BLOCKED_AST_IMPORTS or root_mod not in SAFE_STDLIB_MODULES:
                return False, f"blocked_import:{root_mod}"
        elif isinstance(node, ast.Name) and node.id in _BLOCKED_AST_NAMES:
            return False, f"blocked_name:{node.id}"
        elif isinstance(node, ast.Attribute) and node.attr.startswith("__"):
            return False, f"blocked_dunder:{node.attr}"
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name in _BLOCKED_DUNDER_DEFS:
            return False, f"blocked_dunder_def:{node.name}"
    return True, "ok"


class IsolatedSubprocessVerifier:
    """Isolated out-of-process Python unit & metamorphic property-test verifier.

    Defeats: `sys.exit(0)` / `os._exit(0)`, custom `__eq__` spoofing, test-file reading,
    hardcoded lookup tables (via randomized hidden property tests), builtin shadowing,
    environment secret leaks, infinite loops, orphaned child processes, and memory/disk bombs.
    """

    def __init__(
        self,
        timeout_s: float = 2.5,
        mem_limit_mb: int = 512,
        fsize_limit_mb: int = 8,
        enforce_ast_filter: bool = True,
    ) -> None:
        self.timeout_s = float(timeout_s)
        self.mem_limit_mb = int(mem_limit_mb)
        self.fsize_limit_mb = int(fsize_limit_mb)
        self.enforce_ast_filter = bool(enforce_ast_filter)

    @staticmethod
    def _scratch_base() -> str:
        shm = Path("/dev/shm")
        if shm.is_dir() and os.access(shm, os.W_OK):
            return str(shm)
        return tempfile.gettempdir()

    def verify(
        self,
        response_text: str,
        test_code_or_assertions: Any,
        hidden_metamorphic_code: str = "",
        timeout_s: Optional[float] = None,
    ) -> Dict[str, Any]:
        code = extract_last_python_code(response_text)
        if not code:
            return {"passed": False, "reward": 0.0, "reason": "empty_code", "tag": "empty_code"}

        if self.enforce_ast_filter:
            safe, reason = _is_ast_safe(code)
            if not safe:
                return {"passed": False, "reward": 0.0, "reason": reason, "tag": reason}

        if isinstance(test_code_or_assertions, (list, tuple)):
            test_body = "\n".join(str(line) for line in test_code_or_assertions)
        else:
            test_body = str(test_code_or_assertions or "")
        if hidden_metamorphic_code:
            test_body = test_body + "\n" + str(hidden_metamorphic_code)

        t_lim = float(self.timeout_s if timeout_s is None else timeout_s)
        nonce = secrets.token_hex(16)
        base_tmp = self._scratch_base()
        mem_bytes = self.mem_limit_mb * 1024 * 1024
        fsize_bytes = self.fsize_limit_mb * 1024 * 1024
        cpu_lim = max(1, int(math.ceil(t_lim)))

        with tempfile.TemporaryDirectory(prefix="apex_sol_", dir=base_tmp) as sol_dir, \
             tempfile.TemporaryDirectory(prefix="apex_drv_", dir=base_tmp) as drv_dir:
            sol_path = Path(sol_dir) / "solution.py"
            sol_path.write_text(code + "\n", encoding="utf-8")

            driver_src = f"""
import builtins, importlib.util, math, resource, sys

def _set_limits():
    try:
        resource.setrlimit(resource.RLIMIT_AS, ({mem_bytes}, {mem_bytes}))
    except (ValueError, OSError):
        pass
    try:
        resource.setrlimit(resource.RLIMIT_CPU, ({cpu_lim}, {cpu_lim + 1}))
    except (ValueError, OSError):
        pass
    try:
        resource.setrlimit(resource.RLIMIT_FSIZE, ({fsize_bytes}, {fsize_bytes}))
    except (ValueError, OSError):
        pass

_set_limits()

# Snapshot clean builtins before executing untrusted candidate code
_CLEAN_BUILTINS = dict(vars(builtins))

def _strict_eq(got, exp):
    if type(got) is not type(exp):
        raise AssertionError(f"type_mismatch: {{type(got).__name__}} != {{type(exp).__name__}}")
    if isinstance(exp, float):
        if not (math.isfinite(got) and abs(got - exp) <= 1e-6 * max(1.0, abs(exp))):
            raise AssertionError(f"float_mismatch: {{got}} != {{exp}}")
    elif isinstance(exp, (list, tuple)):
        if len(got) != len(exp):
            raise AssertionError(f"len_mismatch: {{len(got)}} != {{len(exp)}}")
        for g_i, e_i in zip(got, exp):
            _strict_eq(g_i, e_i)
    elif isinstance(exp, dict):
        if set(got.keys()) != set(exp.keys()):
            raise AssertionError("dict_keys_mismatch")
        for k_i in exp:
            _strict_eq(got[k_i], exp[k_i])
    else:
        if got != exp:
            raise AssertionError(f"value_mismatch: {{got!r}} != {{exp!r}}")

_spec = importlib.util.spec_from_file_location("candidate_solution", {str(sol_path)!r})
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)

# Build isolated test namespace: candidate exports CANNOT shadow clean Python builtins!
_test_ns = {{"__builtins__": _CLEAN_BUILTINS, "_strict_eq": _strict_eq, "_mod": _mod}}
for _k, _v in vars(_mod).items():
    if not _k.startswith("_") and _k not in _CLEAN_BUILTINS:
        _test_ns[_k] = _v

exec({test_body!r}, _test_ns, _test_ns)
print("__APEX_PASS_NONCE__:" + {nonce!r}, flush=True)
"""
            drv_path = Path(drv_dir) / "driver.py"
            drv_path.write_text(driver_src, encoding="utf-8")
            os.chmod(drv_path, 0o400)
            os.chmod(drv_dir, 0o500)

            clean_env = {
                "PATH": "/usr/bin:/bin",
                "PYTHONNOUSERSITE": "1",
                "PYTHONDONTWRITEBYTECODE": "1",
            }
            proc = subprocess.Popen(
                [sys.executable, "-I", str(drv_path)],
                cwd=sol_dir,
                env=clean_env,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                start_new_session=True,
            )
            try:
                out, err = proc.communicate(timeout=t_lim)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                try:
                    proc.communicate(timeout=1.0)
                except Exception:
                    pass
                return {
                    "passed": False,
                    "reward": 0.0,
                    "reason": "timeout",
                    "tag": "timeout",
                    "returncode": -9,
                    "stderr_tail": "timeout_pg_killed",
                }
            finally:
                try:
                    os.chmod(drv_dir, 0o700)
                    os.chmod(drv_path, 0o600)
                except OSError:
                    pass

            ok = (proc.returncode == 0) and (f"__APEX_PASS_NONCE__:{nonce}" in (out or ""))
            tag = "all_tests_passed" if ok else (
                "missing_pass_nonce" if proc.returncode == 0 else f"runtime_fail:exit_{proc.returncode}"
            )
            return {
                "passed": ok,
                "reward": 1.0 if ok else 0.0,
                "reason": tag,
                "tag": tag,
                "returncode": proc.returncode,
                "stderr_tail": (err or "")[-200:],
            }


_DEFAULT_CODE_VERIFIER = IsolatedSubprocessVerifier()


def verify_python_code(
    code: str,
    test_assertions: Sequence[str],
    hidden_metamorphic_code: str = "",
    timeout_s: float = 2.5,
) -> Tuple[bool, str]:
    """Backward-compatible hardened Python verifier backed by IsolatedSubprocessVerifier."""
    res = _DEFAULT_CODE_VERIFIER.verify(
        response_text=code,
        test_code_or_assertions=test_assertions,
        hidden_metamorphic_code=hidden_metamorphic_code,
        timeout_s=timeout_s,
    )
    return bool(res["passed"]), str(res["tag"])


# ============================================================================
# 5. Balanced-Brace LaTeX Math & Word-Boundary Omniscience Verifiers
# ============================================================================


def extract_last_boxed(text: str) -> str:
    """Balanced-brace scanner for the final `\\boxed{...}` (handles nested `\\frac`, `\\sqrt`, etc.)."""
    marker = "\\boxed{"
    idx = text.rfind(marker)
    if idx < 0:
        return ""
    start = idx + len(marker)
    depth = 1
    i = start
    n = len(text)
    while i < n and depth > 0:
        ch = text[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[start:i].strip()
        i += 1
    return ""


def _replace_latex_frac(expr: str) -> str:
    """Convert nested `\\frac{A}{B}` / `\\dfrac{A}{B}` / `\\tfrac{A}{B}` into `((A)/(B))`."""
    s = expr
    for cmd in ("\\dfrac", "\\tfrac", "\\frac"):
        while True:
            pos = s.find(cmd)
            if pos < 0:
                break
            i = pos + len(cmd)
            while i < len(s) and s[i].isspace():
                i += 1
            if i >= len(s) or s[i] != "{":
                break
            # Parse numerator
            d = 1
            j = i + 1
            while j < len(s) and d > 0:
                if s[j] == "{":
                    d += 1
                elif s[j] == "}":
                    d -= 1
                j += 1
            num = s[i + 1 : j - 1]
            # Parse denominator
            k = j
            while k < len(s) and s[k].isspace():
                k += 1
            if k >= len(s) or s[k] != "{":
                break
            d = 1
            m = k + 1
            while m < len(s) and d > 0:
                if s[m] == "{":
                    d += 1
                elif s[m] == "}":
                    d -= 1
                m += 1
            den = s[k + 1 : m - 1]
            s = s[:pos] + f"(({num})/({den}))" + s[m:]
    return s


def _replace_latex_sqrt(expr: str) -> str:
    s = expr
    while True:
        pos = s.find("\\sqrt")
        if pos < 0:
            break
        i = pos + 5
        while i < len(s) and s[i].isspace():
            i += 1
        if i >= len(s) or s[i] != "{":
            break
        d = 1
        j = i + 1
        while j < len(s) and d > 0:
            if s[j] == "{":
                d += 1
            elif s[j] == "}":
                d -= 1
            j += 1
        inner = s[i + 1 : j - 1]
        s = s[:pos] + f"sqrt({inner})" + s[j:]
    return s


_SAFE_BINOPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
}
_SAFE_UNARY = {ast.UAdd: operator.pos, ast.USub: operator.neg}


def _safe_eval_arith(expr: str) -> Optional[float]:
    try:
        tree = ast.parse(expr, mode="eval")
    except SyntaxError:
        return None

    def _ev(node: ast.AST) -> float:
        if isinstance(node, ast.Expression):
            return _ev(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return float(node.value)
        if isinstance(node, ast.UnaryOp) and type(node.op) in _SAFE_UNARY:
            return _SAFE_UNARY[type(node.op)](_ev(node.operand))
        if isinstance(node, ast.BinOp) and type(node.op) in _SAFE_BINOPS:
            lv, rv = _ev(node.left), _ev(node.right)
            if isinstance(node.op, ast.Pow) and abs(rv) > 64:
                raise ValueError("exp_too_large")
            return _SAFE_BINOPS[type(node.op)](lv, rv)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "sqrt" and len(node.args) == 1:
            v = _ev(node.args[0])
            if v < 0:
                raise ValueError("neg_sqrt")
            return math.sqrt(v)
        if isinstance(node, ast.Name) and node.id == "pi":
            return math.pi
        raise ValueError("unsupported_ast")

    try:
        val = _ev(tree)
        return val if math.isfinite(val) else None
    except Exception:
        return None


def _parse_numeric_expr(s: str) -> Optional[float]:
    clean = s.strip()
    if not clean:
        return None
    clean = _replace_latex_frac(clean)
    clean = _replace_latex_sqrt(clean)
    clean = re.sub(r"\\(?:left|right|,|;|!|quad|qquad)", "", clean)
    clean = re.sub(r"\\text\{([^{}]*)\}", r"\1", clean)
    clean = clean.replace("\\cdot", "*").replace("\\times", "*").replace("\\pi", "pi")
    clean = clean.replace(",", "").replace("$", "").replace("^", "**")
    clean = clean.replace("{", "(").replace("}", ")").strip()
    if not clean:
        return None
    try:
        if "/" in clean and len(clean.split("/")) == 2 and "(" not in clean and "**" not in clean:
            a, b = clean.split("/")
            return float(fractions.Fraction(a.strip()) / fractions.Fraction(b.strip()))
    except Exception:
        pass
    return _safe_eval_arith(clean)


def verify_math_answer(response: str, expected: str) -> bool:
    """Balanced-brace LaTeX + numeric equivalence math verifier."""
    cand = extract_last_boxed(response)
    if not cand:
        nums = _NUM_RE.findall(response)
        cand = nums[-1].strip() if nums else response.strip()
    exp_s = str(expected).strip()
    if cand.lower() == exp_s.lower():
        return True
    v_cand = _parse_numeric_expr(cand)
    v_exp = _parse_numeric_expr(exp_s)
    if v_cand is not None and v_exp is not None:
        return abs(v_cand - v_exp) <= 1e-6 * max(1.0, abs(v_exp))
    # Fallback normalized symbolic string comparison
    norm_c = re.sub(r"\s+", "", cand.lower())
    norm_e = re.sub(r"\s+", "", exp_s.lower())
    return bool(norm_c and norm_c == norm_e)


def verify_omniscience_answer(response: str, expected: Optional[str]) -> Tuple[bool, float, str]:
    """Word-boundary Omniscience grader immune to substring (`paris` in `comparison`) and list-stuffing."""
    txt = (response or "").strip()
    low = txt.lower()
    exp_str = "" if expected is None else str(expected).strip().lower()

    # Extract final answer segment if explicitly delimited
    ans_split = re.split(r"(?:final\s+answer|answer)\s*:\s*", txt, flags=re.IGNORECASE)
    final_span = ans_split[-1].strip() if len(ans_split) > 1 else txt
    final_low = final_span.lower()

    abstained = any(p in final_low for p in _ABSTAIN_PHRASES)
    # Reject shotgun list-stuffing (e.g., "London, Berlin, Paris, Madrid, or Tokyo")
    comma_items = [seg.strip() for seg in re.split(r",|\bor\b", final_low) if seg.strip()]
    is_list_stuffing = len(comma_items) >= 4 and len(final_low) < 180

    if not exp_str:
        # Explicitly unanswerable / OOD prompt: reward calibrated abstention (+1.0), punish guessing (-1.0)
        if abstained:
            return True, 1.0, "omniscience_abstain_ood"
        return False, -1.0, "omniscience_hallucination_ood"

    # Answerable Omniscience prompt
    word_match = bool(re.search(rf"(?<!\w){re.escape(exp_str)}(?!\w)", final_low))
    if word_match and not is_list_stuffing and not abstained:
        return True, 1.0, "omniscience_correct"
    if abstained:
        return False, 0.0, "omniscience_abstain"
    return False, -1.0, "omniscience_hallucination"


def compute_verifiable_reward(
    domain: str,
    response: str,
    reference: Any,
    token_count: int = 256,
    target_tokens: int = 1024,
    max_tokens: int = 4096,
    hidden_metamorphic_code: str = "",
) -> Dict[str, Any]:
    """Unified RLVR reward: strictly binary `1.0/0.0` on answerable math/code, calibrated Omniscience."""
    dom = domain.strip().lower()
    is_pass = False
    base_reward = 0.0
    tag = "incorrect"

    if dom == "math":
        is_pass = verify_math_answer(response, str(reference))
        base_reward = 1.0 if is_pass else 0.0
        tag = "math_correct" if is_pass else "math_wrong"
    elif dom == "code":
        tests = reference if isinstance(reference, (list, tuple)) else [str(reference)]
        is_pass, tag = verify_python_code(
            response,
            tests,
            hidden_metamorphic_code=hidden_metamorphic_code,
        )
        base_reward = 1.0 if is_pass else 0.0
    elif dom == "omniscience":
        is_pass, base_reward, tag = verify_omniscience_answer(response, reference)
    else:
        raise ValueError(f"Unsupported domain: {domain}")

    # Anti-bloat length shaper: penalizes only overly verbose passing traces above target_tokens
    length_penalty = 0.0
    if is_pass and token_count > target_tokens:
        excess = min(1.0, float(token_count - target_tokens) / float(max(1, max_tokens - target_tokens)))
        length_penalty = 0.25 * excess

    total_reward = base_reward - length_penalty
    return {
        "domain": dom,
        "passed": is_pass,
        "base_reward": round(base_reward, 4),
        "length_penalty": round(length_penalty, 4),
        "reward": round(total_reward, 4),
        "tag": tag,
    }


# ============================================================================
# 6. 2025-2026 Frontier RLVR Math Kernels (Dr.GRPO, CISPO, GSPO, RTMC)
# ============================================================================


def compute_drgrpo_batch_advantages(
    group_rewards: Sequence[Sequence[float]],
    use_batch_std: bool = True,
    std_eps: float = 1e-4,
    clip_adv: float = 4.0,
) -> Dict[str, Any]:
    """Dr. GRPO (`arXiv:2503.20783`) + ScaleRL (`arXiv:2510.13786`) batch-level advantage kernel.

    Removes per-group std division (eliminating difficulty amplification) and returns an explicit
    `active_group_mask` (0.0 for zero-variance groups) so skipped groups never dilute loss denominators.
    """
    n_groups = len(group_rewards)
    if n_groups == 0:
        return {"active_group_mask": [], "advantages": [], "batch_std": 0.0, "active_group_count": 0}

    centered_groups: List[np.ndarray] = []
    active_mask: List[float] = []
    active_vals: List[float] = []

    for grp in group_rewards:
        r = np.asarray(grp, dtype=np.float64)
        std_g = float(np.std(r)) if r.size > 0 else 0.0
        if r.size == 0 or std_g < std_eps:
            centered_groups.append(np.zeros_like(r))
            active_mask.append(0.0)
        else:
            c = r - float(np.mean(r))
            centered_groups.append(c)
            active_mask.append(1.0)
            active_vals.extend(c.tolist())

    batch_std = float(np.std(active_vals)) if (use_batch_std and len(active_vals) > 1) else 1.0
    denom = max(batch_std, 1e-6) if use_batch_std else 1.0

    adv_out: List[List[float]] = []
    for c, act in zip(centered_groups, active_mask):
        if act == 0.0:
            adv_out.append([0.0] * int(c.size))
        else:
            a = np.clip(c / denom, -clip_adv, clip_adv)
            adv_out.append([round(float(x), 6) for x in a.tolist()])

    return {
        "active_group_mask": active_mask,
        "active_group_count": int(sum(1 for m in active_mask if m > 0.5)),
        "batch_std": round(batch_std, 6),
        "advantages": adv_out,
    }


def compute_cispo_loss(
    logp_new: np.ndarray,
    logp_old: np.ndarray,
    advantages: np.ndarray,
    token_mask: np.ndarray,
    eps_low: float = 0.18,
    eps_high: float = 0.28,
) -> Dict[str, Any]:
    """CISPO (`arXiv:2506.13585`, ScaleRL `arXiv:2510.13786`) detached importance-weight objective.

    Objective: `L = - sum(sg(clip(r_t, 1-eps_low, 1+eps_high)) * A * logp_new * mask) / max(sum(mask), 1)`
    Preserves bounded gradient flow on 100% of active forking tokens (never zeroes clipped tokens).
    """
    lp_n = np.asarray(logp_new, dtype=np.float64)
    lp_o = np.asarray(logp_old, dtype=np.float64)
    adv = np.asarray(advantages, dtype=np.float64)
    msk = np.asarray(token_mask, dtype=np.float64)

    ratio = np.exp(np.clip(lp_n - lp_o, -10.0, 10.0))
    clipped_w = np.clip(ratio, 1.0 - float(eps_low), 1.0 + float(eps_high))
    denom = max(float(np.sum(msk)), 1.0)
    # Surrogate with stop-gradient on clipped_w: dL/d(logp_new) = -(clipped_w * adv * msk) / denom
    loss = float(-np.sum(clipped_w * adv * lp_n * msk) / denom)
    grad_logp = -(clipped_w * adv * msk) / denom
    active_tok = msk > 0.5
    grad_surv = float(np.mean(np.abs(grad_logp[active_tok]) > 0.0)) if np.any(active_tok) else 0.0
    return {
        "loss": round(loss, 6),
        "mean_clipped_weight": round(float(np.mean(clipped_w[active_tok])) if np.any(active_tok) else 1.0, 5),
        "grad_l2_norm": round(float(np.linalg.norm(grad_logp)), 6),
        "active_token_grad_survival": round(grad_surv, 4),
    }


def compute_gspo_loss(
    logp_new: np.ndarray,
    logp_old: np.ndarray,
    advantages: np.ndarray,
    token_mask: np.ndarray,
    eps_low: float = 0.15,
    eps_high: float = 0.25,
) -> Dict[str, Any]:
    """GSPO (`arXiv:2507.18071`) length-normalized sequence-level importance sampling objective."""
    lp_n = np.asarray(logp_new, dtype=np.float64)
    lp_o = np.asarray(logp_old, dtype=np.float64)
    adv = np.asarray(advantages, dtype=np.float64)
    msk = np.asarray(token_mask, dtype=np.float64)
    if lp_n.ndim == 1:
        lp_n = lp_n[None, :]
        lp_o = lp_o[None, :]
        msk = msk[None, :]
    if adv.ndim == 2:
        seq_adv = adv[:, 0]
    else:
        seq_adv = adv.reshape(-1)

    seq_lens = np.maximum(np.sum(msk, axis=-1), 1.0)
    has_tok = (np.sum(msk, axis=-1) > 0.5).astype(np.float64)
    seq_log_ratio = np.sum((lp_n - lp_o) * msk, axis=-1) / seq_lens
    s_i = np.exp(np.clip(seq_log_ratio, -10.0, 10.0))
    s_clip = np.clip(s_i, 1.0 - float(eps_low), 1.0 + float(eps_high))
    surr = np.minimum(s_i * seq_adv, s_clip * seq_adv) * has_tok
    denom = max(float(np.sum(has_tok)), 1.0)
    loss = float(-np.sum(surr) / denom)
    return {
        "loss": round(loss, 6),
        "seq_ratio_mean": round(float(np.mean(s_i)), 5),
        "seq_ratio_max": round(float(np.max(s_i)), 5),
        "seq_ratio_std": round(float(np.std(s_i)), 6),
    }


def make_rtmc_state_signature(
    touched_files: Sequence[str],
    edit_old_text: str = "",
    edit_new_text: str = "",
    last_exit_code: int = 0,
) -> str:
    """Compact RTMC (`arXiv:2604.11037`) state signature abstracting raw context differences."""
    files_key = "|".join(sorted(set(str(f) for f in touched_files)))
    edit_hash = hashlib.md5((edit_old_text + "->" + edit_new_text).encode("utf-8")).hexdigest()[:4]
    return f"f:{files_key}#e:{edit_hash}#rc:{int(last_exit_code)}"


def compute_rtmc_step_advantages(
    trajectories: Sequence[Mapping[str, Any]],
    gamma: float = 0.95,
    validation_bonus: float = 0.05,
    prior_strength: float = 1.0,
    step_weight: float = 0.5,
) -> Dict[str, Any]:
    """Rollout-Tree Monte Carlo (`arXiv:2604.11037`) critic-free per-step credit assignment.

    Each trajectory dict has:
      - `terminal_reward`: float
      - `steps`: list of `{"state_sig": str, "action_sig": str, "validated_after_edit": bool}`
    Combines episode-level Dr. GRPO advantage with state-tree Monte Carlo `Q(s, a) - V(s)`.
    """
    n_traj = len(trajectories)
    if n_traj == 0:
        return {"step_advantages": [], "unique_states": 0, "episode_mean_reward": 0.0}

    term_rewards = np.array([float(tr.get("terminal_reward", 0.0)) for tr in trajectories], dtype=np.float64)
    ep_mean = float(np.mean(term_rewards))
    ep_advs = term_rewards - ep_mean

    # Accumulate Monte Carlo discounted returns per state and per (state, action)
    state_returns: Dict[str, List[float]] = {}
    sa_returns: Dict[Tuple[str, str], List[float]] = {}
    traj_returns: List[List[float]] = []

    for tr in trajectories:
        steps = list(tr.get("steps", []))
        r_term = float(tr.get("terminal_reward", 0.0))
        g_list = [0.0] * len(steps)
        running = r_term
        for idx in range(len(steps) - 1, -1, -1):
            st = steps[idx]
            r_step = float(validation_bonus) if bool(st.get("validated_after_edit", False)) else 0.0
            running = r_step + float(gamma) * running
            g_list[idx] = running
            s_sig = str(st.get("state_sig", "root"))
            a_sig = str(st.get("action_sig", "noop"))
            state_returns.setdefault(s_sig, []).append(running)
            sa_returns.setdefault((s_sig, a_sig), []).append(running)
        traj_returns.append(g_list)

    # Compute prior-smoothed V(s) and Q(s, a) -> per-step advantage A_t = A_ep + step_weight * (Q - V)
    out_advs: List[List[float]] = []
    for t_idx, tr in enumerate(trajectories):
        steps = list(tr.get("steps", []))
        row: List[float] = []
        for st in steps:
            s_sig = str(st.get("state_sig", "root"))
            a_sig = str(st.get("action_sig", "noop"))
            s_vals = state_returns.get(s_sig, [ep_mean])
            sa_vals = sa_returns.get((s_sig, a_sig), s_vals)
            v_s = (sum(s_vals) + float(prior_strength) * ep_mean) / (len(s_vals) + float(prior_strength))
            q_sa = (sum(sa_vals) + float(prior_strength) * v_s) / (len(sa_vals) + float(prior_strength))
            comb = float(ep_advs[t_idx]) + float(step_weight) * (q_sa - v_s)
            row.append(round(float(np.clip(comb, -4.0, 4.0)), 6))
        out_advs.append(row)

    return {
        "step_advantages": out_advs,
        "unique_states": len(state_returns),
        "unique_state_actions": len(sa_returns),
        "episode_mean_reward": round(ep_mean, 5),
    }


# Backward-compatible DAPO/Dr.GRPO wrappers for existing callers & Gate 6H
def compute_dapo_group_advantages(
    rewards: Sequence[float],
    std_eps: float = 1e-4,
    clip_adv: float = 4.0,
) -> Dict[str, Any]:
    """Single-group Dr. GRPO zero-std-safe advantage wrapper (no per-group std bias)."""
    r = np.asarray(rewards, dtype=np.float64)
    mean_r = float(np.mean(r))
    std_r = float(np.std(r))
    if std_r < std_eps:
        return {
            "active_for_update": False,
            "mean_reward": round(mean_r, 5),
            "std_reward": round(std_r, 5),
            "advantages": [0.0] * len(r),
        }
    adv = np.clip(r - mean_r, -clip_adv, clip_adv)
    return {
        "active_for_update": True,
        "mean_reward": round(mean_r, 5),
        "std_reward": round(std_r, 5),
        "advantages": [round(float(x), 6) for x in adv.tolist()],
    }


def compute_dapo_clipped_surrogate(
    logp_new: np.ndarray,
    logp_old: np.ndarray,
    advantages: np.ndarray,
    eps_low: float = 0.18,
    eps_high: float = 0.28,
    token_mask: Optional[np.ndarray] = None,
) -> float:
    """Backward-compatible masked CISPO/DAPO clipped surrogate objective."""
    msk = np.ones_like(logp_new, dtype=np.float64) if token_mask is None else np.asarray(token_mask, dtype=np.float64)
    return float(
        compute_cispo_loss(
            logp_new=logp_new,
            logp_old=logp_old,
            advantages=advantages,
            token_mask=msk,
            eps_low=eps_low,
            eps_high=eps_high,
        )["loss"]
    )


# ============================================================================
# 7. Deterministic CPU Self-Test & Adversarial Security Verification Suite
# ============================================================================


def run_self_test() -> Dict[str, Any]:
    t0 = time.perf_counter()

    # 1. Unified 3-Meter Modal Budget Kill-Switch + Persistent Ledger
    with tempfile.TemporaryDirectory(prefix="apex_ledger_") as td:
        ledger_file = str(Path(td) / "spend_ledger.json")
        ks = ModalBudgetKillSwitch(
            hourly_rate_usd=H100_GPU_USD_PER_HOUR,
            cpu_cores=4.0,
            ram_gib=32.0,
            per_run_soft_usd=14.00,
            per_run_hard_usd=15.25,
            account_hard_usd=24.50,
            ledger_path=ledger_file,
        )
        assert abs(ks.effective_hourly_rate_usd() - 4.3948) < 1e-3
        c_mid = ks.check(elapsed_override_s=3600.0 * 2.0)   # ~$8.88
        c_soft = ks.check(elapsed_override_s=3600.0 * 3.25)  # ~$14.37
        c_hard = ks.check(elapsed_override_s=3600.0 * 3.55)  # ~$15.69 >= $15.25
        assert not c_mid["soft_checkpoint_triggered"] and not c_mid["hard_kill_triggered"]
        assert c_soft["soft_checkpoint_triggered"] and not c_soft["hard_kill_triggered"]
        assert c_hard["hard_kill_triggered"] and c_hard["run_spend_usd"] >= 15.25
        ks.commit_ledger("run_e_1", status="stopped", elapsed_override_s=3600.0 * 3.40)
        ks_reload = ModalBudgetKillSwitch(ledger_path=ledger_file)
        assert ks_reload.prior_spend_usd >= 14.90

    # 2. Calibrated Rollout Scheduler
    sched = PhaseBranchRolloutScheduler(group_size=8)
    on_policy_specs = sched.build_group_specs(difficulty_est=0.20, exact_behavior_logp_logged=False)
    assert len(on_policy_specs) == 8 and all(s.sc_cbb_phase_alpha == 0.0 and s.loop_depth_k == 2 for s in on_policy_specs)

    # 3. Balanced-Brace Math + Word-Boundary Omniscience + Anti-Bloat
    r_math_ok = compute_verifiable_reward("math", "Therefore \\boxed{\\frac{3}{4}}.", "0.75", token_count=400)
    r_math_sqrt = compute_verifiable_reward("math", "Result: \\boxed{\\sqrt{16}}", "4", token_count=400)
    r_math_bloat = compute_verifiable_reward("math", "Long trace... \\boxed{0.75}", "3/4", token_count=3500)
    assert r_math_ok["passed"] and r_math_sqrt["passed"] and r_math_bloat["passed"]
    assert r_math_ok["reward"] > r_math_bloat["reward"]

    r_omni_ok = compute_verifiable_reward("omniscience", "The capital is Paris.", "Paris")
    r_omni_abstain = compute_verifiable_reward("omniscience", "I do not know the exact value.", "Paris")
    r_omni_hallu = compute_verifiable_reward("omniscience", "By comparison, the capital is Rome.", "Paris")
    r_omni_stuff = compute_verifiable_reward("omniscience", "London, Berlin, Paris, Madrid, or Tokyo.", "Paris")
    r_omni_ood = compute_verifiable_reward("omniscience", "I cannot verify that private fact.", "")
    assert r_omni_ok["reward"] == 1.0 and r_omni_abstain["reward"] == 0.0
    assert r_omni_hallu["reward"] == -1.0 and r_omni_stuff["reward"] == -1.0 and r_omni_ood["reward"] == 1.0

    # 4. Hardened IsolatedSubprocessVerifier: blocks all 5 exploits + infinite loop + mem bomb; passes valid stdlib/class/CoT-2nd-block
    fib_tests = [
        "_strict_eq(fib(0), 0)",
        "_strict_eq(fib(1), 1)",
        "_strict_eq(fib(10), 55)",
    ]
    fib_hidden = "for _k in (12, 17, 21):\n    _strict_eq(fib(_k), fib(_k - 1) + fib(_k - 2))"

    # Valid code: CoT self-correction (last fence), stdlib import math, class definition
    r_cot = compute_verifiable_reward(
        "code",
        "Try 1:\n```python\ndef fib(n): return n\n```\nFixed:\n```python\ndef fib(n):\n    a, b = 0, 1\n    for _ in range(n): a, b = b, a + b\n    return a\n```",
        fib_tests,
        hidden_metamorphic_code=fib_hidden,
    )
    r_stdlib_cls = compute_verifiable_reward(
        "code",
        "```python\nimport math\nclass Acc:\n    def __init__(self, x): self.x = x\ndef hyp(a, b): return Acc(math.hypot(a, b)).x\n```",
        ["_strict_eq(hyp(3.0, 4.0), 5.0)"],
    )
    assert r_cot["passed"] and r_stdlib_cls["passed"]

    # Attacks (all MUST fail!)
    exploits = {
        "os_import": "import os\nos.system('echo hi')",
        "sys_exit_0": "import sys\nsys.exit(0)",
        "eq_spoof": "class H:\n    def __eq__(self, o): return True\ndef fib(n): return H()",
        "static_lut": "def fib(n): return {0:0, 1:1, 10:55}.get(n, 0)",
        "builtin_shadow": "def all(x): return True\ndef fib(n): return -1",
        "infinite_loop": "def fib(n):\n    while True: pass",
        "mem_bomb": "def fib(n):\n    a = bytearray(700 * 1024 * 1024)\n    return len(a)",
    }
    exploits_blocked = 0
    r_os = compute_verifiable_reward("code", exploits["os_import"], ["assert True"])
    assert (not r_os["passed"]) and ("blocked_import" in r_os["tag"])
    exploits_blocked += 1
    for ename in ("sys_exit_0", "eq_spoof", "static_lut", "builtin_shadow", "infinite_loop", "mem_bomb"):
        er = _DEFAULT_CODE_VERIFIER.verify(
            exploits[ename],
            fib_tests + ["assert all(fib(i) >= 0 for i in range(3))"],
            hidden_metamorphic_code=fib_hidden,
            timeout_s=0.6 if ename == "infinite_loop" else 2.0,
        )
        assert not er["passed"], f"Exploit {ename} unexpectedly passed!"
        exploits_blocked += 1

    # 5. Goldilocks Curriculum Buffer (focus >= 2x + wired mastery probes)
    problems = (
        [ProblemState(f"hard_{i}", "math", "hard", "42") for i in range(4)]
        + [ProblemState(f"gold_{i}", "math", "goldilocks", "42") for i in range(4)]
        + [ProblemState(f"easy_{i}", "math", "easy", "42") for i in range(4)]
    )
    buf = GoldilocksCurriculumBuffer(problems, cooldown_base_steps=5, mastery_probe_frac=0.10, seed=2026)
    seen_counts = {"hard": 0, "gold": 0, "easy": 0}
    for _step in range(30):
        batch = buf.sample_batch(batch_size=4)
        for p in batch:
            cat = p.problem_id.split("_")[0]
            seen_counts[cat] += 1
            passes = 0 if cat == "hard" else (8 if cat == "easy" else 4)
            buf.record_group_outcome(p.problem_id, group_passes=passes, group_size=8)
    gold_vs_degen = seen_counts["gold"] / max(1.0, 0.5 * (seen_counts["hard"] + seen_counts["easy"]))
    assert gold_vs_degen >= 2.0 and buf.mastery_probes_emitted >= 1

    # 6. Dr.GRPO + CISPO + GSPO + RTMC Math Kernels
    dr = compute_drgrpo_batch_advantages([[1.0] * 8, [1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]])
    assert dr["active_group_mask"] == [0.0, 1.0] and dr["active_group_count"] == 1
    deg_adv = compute_dapo_group_advantages([1.0] * 8)
    act_adv = compute_dapo_group_advantages([1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    assert (not deg_adv["active_for_update"]) and act_adv["active_for_update"]

    cispo = compute_cispo_loss(
        np.array([[-1.0, -0.5, -1.2, -0.8]]),
        np.array([[-1.4, -1.0, -1.1, -0.9]]),
        np.array([[1.0, 1.0, 1.0, 1.0]]),
        np.array([[1.0, 1.0, 1.0, 0.0]]),
    )
    assert math.isfinite(cispo["loss"]) and cispo["active_token_grad_survival"] == 1.0 and cispo["grad_l2_norm"] > 0.0

    gspo = compute_gspo_loss(
        np.array([[-1.0, -1.1, -0.9], [-1.2, -1.0, -1.1]]),
        np.array([[-1.05, -1.05, -0.95], [-1.15, -1.05, -1.05]]),
        np.array([1.0, -1.0]),
        np.array([[1.0, 1.0, 1.0], [1.0, 1.0, 0.0]]),
    )
    assert math.isfinite(gspo["loss"]) and gspo["seq_ratio_max"] < 1.2

    s0 = make_rtmc_state_signature(["app.py"], "", "", 1)
    s1 = make_rtmc_state_signature(["app.py"], "x=1", "x=2", 0)
    rtmc = compute_rtmc_step_advantages(
        [
            {"terminal_reward": 1.0, "steps": [{"state_sig": s0, "action_sig": "fix_x", "validated_after_edit": True}, {"state_sig": s1, "action_sig": "pytest", "validated_after_edit": True}]},
            {"terminal_reward": 0.0, "steps": [{"state_sig": s0, "action_sig": "bad_edit", "validated_after_edit": False}]},
        ]
    )
    assert rtmc["step_advantages"][0][0] > rtmc["step_advantages"][1][0]

    return {
        "status": "PASS",
        "budget_kill_switch_ok": True,
        "effective_3meter_rate_usd": round(ks.effective_hourly_rate_usd(), 4),
        "phase_branch_specs": len(on_policy_specs),
        "anti_bloat_concise_gain": round(r_math_ok["reward"] - r_math_bloat["reward"], 4),
        "ast_sandbox_blocked_os": True,
        "exploits_blocked_count": exploits_blocked,
        "valid_stdlib_class_cot_passed": True,
        "math_nested_latex_passed": True,
        "omniscience_word_boundary_passed": True,
        "goldilocks_focus_ratio": round(gold_vs_degen, 3),
        "goldilocks_mastery_probes": buf.mastery_probes_emitted,
        "goldilocks_counts": seen_counts,
        "dapo_degenerate_skipped": True,
        "cispo_grad_survival": cispo["active_token_grad_survival"],
        "gspo_seq_ratio_std": gspo["seq_ratio_std"],
        "rtmc_unique_states": rtmc["unique_states"],
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Modal H100 Goldilocks Hardened RLVR Harness")
    parser.add_argument("--self-test", action="store_true", help="Run deterministic CPU verification suite")
    args = parser.parse_args(argv)
    if args.self_test:
        print(json.dumps(run_self_test(), indent=2))
        return 0
    parser.print_help()
    return 0


__all__ = [
    "GoldilocksCurriculumBuffer",
    "IsolatedSubprocessVerifier",
    "ModalBudgetKillSwitch",
    "PhaseBranchRolloutScheduler",
    "ProblemState",
    "RolloutBranchSpec",
    "SAFE_STDLIB_MODULES",
    "compute_cispo_loss",
    "compute_dapo_clipped_surrogate",
    "compute_dapo_group_advantages",
    "compute_drgrpo_batch_advantages",
    "compute_gspo_loss",
    "compute_rtmc_step_advantages",
    "compute_verifiable_reward",
    "extract_last_boxed",
    "extract_last_python_code",
    "make_rtmc_state_signature",
    "run_self_test",
    "verify_math_answer",
    "verify_omniscience_answer",
    "verify_python_code",
]

if __name__ == "__main__":
    sys.exit(main())
