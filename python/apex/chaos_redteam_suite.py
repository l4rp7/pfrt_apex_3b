#!/usr/bin/env python3
"""Wave 2 Chaos Red-Team & End-to-End Integration Verification Suite for PFR-T-Apex-3B.

Maintainer: l4rp7
License: Apache-2.0

Fast, deterministic, zero-mock, zero-external-API adversarial verification harness
executing 8 real Chaos Gates directly against live Wave 2 repository modules & notebooks:

  - Gate C1: Checkpoint B TPU v5e-8 v2 Hardening (XLA_USE_BF16 stripped, true FP32 AdamW
             + chunked CE + Q-tiled attn HBM <= 12.0 GiB/chip, numeric .part0..part11 sort,
             fail-fast empty token_pairs, TAH2_GATE_IN_DIM == 3076, dry-run pass).
  - Gate C2: Pipeline Lineage & Runner Contracts (py_compile all 7 active Kaggle/Modal
             notebooks, ModalBudgetKillSwitch hard <= $25.00 & per_run_hard <= $15.50,
             acc1_p100 MathVista/ChartQAPro hard-block, zero TRC / weekly-RSI leftovers).
  - Gate C3: Subprocess Sandbox Escape Red-Team (IsolatedSubprocessVerifier + Bash sandbox
             against live hostile Python & Bash payloads: os.system, __import__('subprocess'),
             open('/etc/passwd'), infinite while True timeout, rm -rf, curl, fork bomb ->
             100% blocked + valid code/bash/repair passes).
  - Gate C4: Stage 7 WSP Quadruple-Gate Adversarial Stress (missing real_world=None,
             single-sample slop hiding behind pooled mean, length inflation > 1.35x,
             un-diluted blind-val & golden-replay PCR, anchor0 cumulative drift ->
             100% rejected + clean genuine gain accepted).
  - Gate C5: Stage 6 Adaptive TTT & CGES Anti-Overthinking (catches v1 failed-branch
             premature-commit trap, 0% false-halt on oscillatory loops, SandboxedExecutionRepairLoop
             runs safely and repairs cleanly in isolated subprocesses).
  - Gate C6: Hybrid v2.6 .tfat-v2 + FLX2 Atlas Integrity (temp /tmp build, manifest
             format="tfat-v2" & total_shards, exact hit AnswerGrounded, near-miss
             numeric/entity ConflictRetract/AbstainUncertain, OOD 0.00% hallucination).
  - Gate C7: Stage 6 Scorecard & Blind Judge Integrity (GPQA article-"A" fix, nested
             LaTeX \\boxed{...} extraction & SymPy check, EXCLUDED_CONTENDER_FAMILIES,
             KaggleQuotaLedger caps, assert_no_judge_distillation_leak, MAX_PFRT_DISK_GB <= 1.40).
  - Gate C8: .pfrt v2.5 Export & Bit-Exact Round-Trip Audit (smoke export to /tmp,
             dtr_q2 dtype == I2_S != F32, enable_dtr_1pct in header config, audit_pfrt_v2
             bit-exact PASS).
"""

from __future__ import annotations

import argparse
import dataclasses
import importlib.util
import json
import os
import py_compile
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

_THIS_DIR = Path(__file__).resolve().parent
_PY_ROOT = _THIS_DIR.parent
_DEFAULT_REPO_ROOT = _PY_ROOT.parent
if str(_PY_ROOT) not in sys.path:
    sys.path.insert(0, str(_PY_ROOT))


ACTIVE_NOTEBOOK_RELPATHS: Tuple[str, ...] = (
    "notebooks/kaggle_acc2_tpu_v5e8_stage2_ckpt_b.py",
    "notebooks/kaggle_acc2_t4x2_ckpt_c_vision_lprm.py",
    "notebooks/kaggle_acc2_tpu_v5e8_stage3_ckpt_d.py",
    "notebooks/modal_h100_ckpt_e_agentic_rlvr.py",
    "notebooks/kaggle_acc2_ckpt_f_polish_and_3tier_eval.py",
    "notebooks/kaggle_acc1_p100_data_and_vision_upgrade.py",
    "notebooks/kaggle_cpu_atlas_10m_expander.py",
)


def _resolve_repo_root(repo_root: Optional[Path] = None) -> Path:
    root = Path(repo_root).resolve() if repo_root is not None else _DEFAULT_REPO_ROOT
    if not (root / "python" / "apex").is_dir():
        raise FileNotFoundError(f"Invalid PFR-T-Apex-3B repository root: {root}")
    return root


def _load_file_module(mod_name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(mod_name, str(path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not create module spec for {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


# ============================================================================
# Gate C1 — Checkpoint B TPU v5e-8 v2 Hardening
# ============================================================================


def _prove_bf16_rne_step_freeze_and_underflow() -> Dict[str, Any]:
    """Deterministic Wave 1 numerical proof showing why XLA_USE_BF16=1 is fatal to AdamW."""

    def _to_bf16_rne(x: np.ndarray) -> np.ndarray:
        u = np.asarray(x, dtype=np.float32).view(np.uint32)
        lsb = (u >> 16) & np.uint32(1)
        rounded = u + np.uint32(0x7FFF) + lsb
        return (rounded & np.uint32(0xFFFF0000)).view(np.float32)

    step = np.array(0.0, dtype=np.float32)
    for _ in range(300):
        step = _to_bf16_rne(step + np.float32(1.0))

    w0 = _to_bf16_rne(np.array([0.05], dtype=np.float32))
    w = w0.copy()
    for _ in range(500):
        w = _to_bf16_rne(w - np.float32(2.5e-5))

    return {
        "bf16_step_after_300_increments": float(step),
        "bf16_step_frozen_at_256": bool(float(step) == 256.0),
        "bf16_lr_2_5e_5_underflow_zero_delta": bool(float(w[0] - w0[0]) == 0.0),
    }


def gate_c1_ckpt_b_tpu_v2_hardening(repo_root: Path) -> Dict[str, Any]:
    """Gate C1: Verify all 5 Wave 1 Checkpoint B TPU v5e-8 P0 killers stay patched in v2."""
    t0 = time.perf_counter()
    ckpt_b_path = repo_root / "notebooks" / "kaggle_acc2_tpu_v5e8_stage2_ckpt_b.py"
    src = ckpt_b_path.read_text(encoding="utf-8")

    # 1. Subprocess import probe with XLA_USE_BF16=1 pre-injected -> MUST be stripped on import
    probe_env = dict(os.environ)
    probe_env["XLA_USE_BF16"] = "1"
    probe_env["PYTHONPATH"] = str(repo_root / "python")
    probe_cmd = [
        sys.executable,
        "-c",
        (
            "import importlib.util, json, os; "
            f"spec = importlib.util.spec_from_file_location('_c1_probe', {str(ckpt_b_path)!r}); "
            "mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod); "
            "print(json.dumps({'xla_use_bf16_after_import': os.environ.get('XLA_USE_BF16')}))"
        ),
    ]
    proc = subprocess.run(
        probe_cmd,
        env=probe_env,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    xla_stripped_subprocess = False
    xla_val_after: Optional[str] = "SUBPROCESS_FAILED"
    if proc.returncode == 0 and proc.stdout.strip():
        parsed = json.loads(proc.stdout.strip().splitlines()[-1])
        xla_val_after = parsed.get("xla_use_bf16_after_import")
        xla_stripped_subprocess = xla_val_after is None

    # Save ambient env before in-process import
    saved_env = {k: os.environ.get(k) for k in ("PJRT_DEVICE", "TOKENIZERS_PARALLELISM", "XLA_USE_BF16", "HF_HOME")}
    try:
        ckpt_b = _load_file_module("_chaos_ckpt_b_v2", ckpt_b_path)
        xla_unset_inproc = os.environ.get("XLA_USE_BF16") is None

        # 2. Exact FP32 AdamW + chunked CE + Q-tiled attn HBM verification (<= 12.0 GiB/chip << 14.49 GiB)
        hbm = ckpt_b.estimate_true_ckpt_b_hbm_gib_per_chip()
        peak_gib = float(hbm["peak_gib_per_chip"])
        usable_gib = float(hbm["usable_hbm_gib_per_chip"])
        hbm_ok = bool(
            peak_gib <= 12.0
            and peak_gib < usable_gib - 2.0
            and hbm["fits_tpu_v5e8_128gb"]
            and int(ckpt_b.ATTN_Q_TILE) <= 512
            and int(ckpt_b.VOCAB_CHUNK_TOKENS) <= 256
        )

        # Verify no monolithic pre-sharding model.to(device) in run_tpu_v5e8_training
        train_body = src.split("def run_tpu_v5e8_training(")[1]
        no_monolithic_to_device = "model = model.to(device)" not in train_body
        has_per_microbatch_mark_step = "xm.mark_step()" in train_body

        # 3. Numeric .part0..part11 sort order (not lexicographical part10 < part2)
        td = tempfile.mkdtemp(prefix="apex_chaos_c1_parts_", dir="/tmp")
        try:
            root = Path(td)
            for idx in range(12):
                (root / f"master_resume_fp16.safetensors.part{idx}").write_bytes(f"PART{idx:02d}".encode("ascii"))
            disc = ckpt_b.discover_stage2_inputs([root])
            actual_names = [Path(p).name for p in disc["checkpoint_a_parts"]]
            expected_names = [f"master_resume_fp16.safetensors.part{i}" for i in range(12)]
            part_numeric_sort_ok = actual_names == expected_names
        finally:
            shutil.rmtree(td, ignore_errors=True)

        # 4. Empty token_pairs MUST raise ValueError (no silent all-zero-mask dummy batch)
        empty_raises_value_error = False
        try:
            ckpt_b.pack_static_xla_batches([], batch_size=8, seq_len=64)
        except ValueError:
            empty_raises_value_error = True

        zero_mask_raises_value_error = False
        try:
            ckpt_b.pack_static_xla_batches([([1, 2, 3, 4], [0.0, 0.0, 0.0, 0.0])], batch_size=2, seq_len=16)
        except ValueError:
            zero_mask_raises_value_error = True

        # 5. Canonical TaH2 3076-dim schema + training_state.json emission
        tah2_dim_ok = int(ckpt_b.TAH2_GATE_IN_DIM) == 3076
        save_body = src.split("def _save_checkpoint_b(")[1]
        tah2_export_ok = ('out_tensors["tah2.gate.weight"]' in save_body) and ("training_state.json" in save_body)

        # 6. Full dry-run verification passes
        dry_run = ckpt_b.run_dry_run_verification(seed=2026)
        dry_run_ok = bool(dry_run.get("passed") is True)
    finally:
        for k, v in saved_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v

    bf16_proof = _prove_bf16_rne_step_freeze_and_underflow()

    checks = {
        "xla_use_bf16_stripped_on_import": bool(xla_stripped_subprocess and xla_unset_inproc),
        "bf16_underflow_hazard_numerically_confirmed": bool(
            bf16_proof["bf16_step_frozen_at_256"] and bf16_proof["bf16_lr_2_5e_5_underflow_zero_delta"]
        ),
        "hbm_peak_under_12gib_per_chip": hbm_ok,
        "no_monolithic_model_to_device": no_monolithic_to_device,
        "per_microbatch_mark_step_present": has_per_microbatch_mark_step,
        "part0_to_part11_numeric_sort_exact": part_numeric_sort_ok,
        "empty_token_pairs_raises_value_error": empty_raises_value_error,
        "zero_mask_only_raises_value_error": zero_mask_raises_value_error,
        "tah2_gate_in_dim_3076": tah2_dim_ok,
        "tah2_canonical_and_training_state_saved": tah2_export_ok,
        "dry_run_verification_passed": dry_run_ok,
    }
    passed = all(checks.values())
    return {
        "gate": "C1",
        "name": "Checkpoint B TPU v5e-8 v2 Hardening",
        "passed": passed,
        "checks": checks,
        "metrics": {
            "xla_use_bf16_after_import": xla_val_after,
            "hbm_peak_gib_per_chip": peak_gib,
            "hbm_usable_gib_per_chip": usable_gib,
            "hbm_headroom_gib_per_chip": round(usable_gib - peak_gib, 3),
            "tah2_gate_in_dim": int(ckpt_b.TAH2_GATE_IN_DIM),
            "dry_run_hbm_peak_gib": dry_run.get("hbm_peak_gib_per_chip"),
            "global_tokens_per_step": hbm.get("global_tokens_per_step"),
        },
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }


# ============================================================================
# Gate C2 — Pipeline Lineage & Runner Contracts (7 Active Runners)
# ============================================================================


def gate_c2_pipeline_lineage_and_runners(repo_root: Path) -> Dict[str, Any]:
    """Gate C2: Compile all 7 active runners + verify Modal caps, Acc1 eval blocks, zero TRC/weekly-RSI."""
    t0 = time.perf_counter()
    from apex.modal_h100_rl_harness import ModalBudgetKillSwitch

    # 1. py_compile all 7 active notebooks into a temp dir (leaves repo clean)
    compiled_ok: Dict[str, bool] = {}
    compile_errors: Dict[str, str] = {}
    td = tempfile.mkdtemp(prefix="apex_chaos_c2_", dir="/tmp")
    try:
        for idx, rel in enumerate(ACTIVE_NOTEBOOK_RELPATHS):
            nb_path = repo_root / rel
            if not nb_path.is_file():
                compiled_ok[rel] = False
                compile_errors[rel] = "missing_file"
                continue
            try:
                py_compile.compile(str(nb_path), cfile=str(Path(td) / f"nb_{idx}.pyc"), doraise=True)
                compiled_ok[rel] = True
            except py_compile.PyCompileError as exc:
                compiled_ok[rel] = False
                compile_errors[rel] = str(exc)

        all_7_compiled = len(compiled_ok) == 7 and all(compiled_ok.values())

        # 2. ModalBudgetKillSwitch hard caps (account <= $25.00, per_run_hard <= $15.50) + ledger rollover
        ledger_path = str(Path(td) / "modal_spend_ledger.json")
        ks_default = ModalBudgetKillSwitch(ledger_path=ledger_path)
        caps_ok = bool(
            ks_default.account_hard_usd <= 25.00
            and ks_default.per_run_hard_usd <= 15.50
            and ks_default.per_run_soft_usd < ks_default.per_run_hard_usd
        )
        snap_ok = ks_default.check(elapsed_override_s=3600.0 * 1.0)
        snap_soft = ks_default.check(elapsed_override_s=3600.0 * 3.25)
        snap_hard = ks_default.check(elapsed_override_s=3600.0 * 3.60)
        ks_behavior_ok = bool(
            (not snap_ok["soft_checkpoint_triggered"])
            and (not snap_ok["hard_kill_triggered"])
            and snap_soft["soft_checkpoint_triggered"]
            and (not snap_soft["hard_kill_triggered"])
            and snap_hard["hard_kill_triggered"]
        )
        ks_default.commit_ledger("chaos_run_1", status="stopped", elapsed_override_s=3600.0 * 3.40)
        ks_run2 = ModalBudgetKillSwitch(ledger_path=ledger_path)
        snap_acct_hard = ks_run2.check(elapsed_override_s=3600.0 * 2.50)
        ledger_rollover_ok = bool(ks_run2.prior_spend_usd >= 14.50 and snap_acct_hard["hard_kill_triggered"])

        # Also check ckpt_e ModalSpendGuard defaults match hard caps
        ckpt_e = _load_file_module("_chaos_ckpt_e", repo_root / "notebooks" / "modal_h100_ckpt_e_agentic_rlvr.py")
        ckpt_e_caps_ok = bool(
            float(ckpt_e.HARD_ACCOUNT_USD_CAP) <= 25.00
            and float(ckpt_e.HARD_CKPT_E_USD_CAP) <= 15.50
        )
    finally:
        shutil.rmtree(td, ignore_errors=True)

    # 3. acc1_p100 hard-blocks MathVista & ChartQAPro (and non-train splits)
    saved_hf_env = {k: os.environ.get(k) for k in ("TOKENIZERS_PARALLELISM", "HF_HUB_DISABLE_PROGRESS_BARS", "HF_HOME")}
    try:
        acc1 = _load_file_module(
            "_chaos_acc1_p100", repo_root / "notebooks" / "kaggle_acc1_p100_data_and_vision_upgrade.py"
        )
    finally:
        for k, v in saved_hf_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v

    blocked_cases = [
        ("AI4Math/MathVista", "train"),
        ("AI4Math/MathVista", "testmini"),
        ("ahmed-masry/ChartQAPro", "train"),
        ("ahmed-masry/ChartQAPro", "test"),
        ("HuggingFaceM4/Docmatix", "test"),
        ("HuggingFaceM4/Docmatix", "validation"),
    ]
    blocked_all_raised = True
    for ds_id, split in blocked_cases:
        try:
            acc1.assert_dataset_allowed(ds_id, split)
            blocked_all_raised = False
        except ValueError:
            pass

    allowed_train_passed = False
    try:
        acc1.assert_dataset_allowed("HuggingFaceM4/Docmatix", "train")
        allowed_train_passed = True
    except ValueError:
        allowed_train_passed = False

    # 4. Zero TRC TPU grant or weekly-RSI leftovers across all 7 active runners
    forbidden_patterns = (
        re.compile(r"\btrc\b", re.IGNORECASE),
        re.compile(r"tpu\s+research\s+cloud", re.IGNORECASE),
        re.compile(r"trc_pod_trainer", re.IGNORECASE),
        re.compile(r"weekly[_\s-]rsi", re.IGNORECASE),
        re.compile(r"weekly_rsi_runner", re.IGNORECASE),
    )
    leftover_hits: List[str] = []
    for rel in ACTIVE_NOTEBOOK_RELPATHS:
        txt = (repo_root / rel).read_text(encoding="utf-8")
        for pat in forbidden_patterns:
            for m in pat.finditer(txt):
                ln = txt[: m.start()].count("\n") + 1
                leftover_hits.append(f"{rel}:{ln}:{m.group(0)}")
    zero_trc_or_weekly_rsi = len(leftover_hits) == 0

    checks = {
        "all_7_active_notebooks_py_compile": all_7_compiled,
        "modal_kill_switch_caps_valid": caps_ok and ckpt_e_caps_ok,
        "modal_kill_switch_triggers_correctly": ks_behavior_ok,
        "modal_ledger_account_rollover_enforced": ledger_rollover_ok,
        "acc1_p100_blocks_mathvista_chartqapro_and_test_splits": blocked_all_raised,
        "acc1_p100_allows_valid_train_split": allowed_train_passed,
        "zero_trc_or_weekly_rsi_leftovers_in_active_runners": zero_trc_or_weekly_rsi,
    }
    passed = all(checks.values())
    return {
        "gate": "C2",
        "name": "Pipeline Lineage & Runner Contracts",
        "passed": passed,
        "checks": checks,
        "metrics": {
            "notebooks_compiled": sum(1 for v in compiled_ok.values() if v),
            "notebooks_total": len(ACTIVE_NOTEBOOK_RELPATHS),
            "compile_errors": compile_errors,
            "modal_per_run_hard_usd": ks_default.per_run_hard_usd,
            "modal_account_hard_usd": ks_default.account_hard_usd,
            "ckpt_e_per_run_hard_usd": float(ckpt_e.HARD_CKPT_E_USD_CAP),
            "ckpt_e_account_hard_usd": float(ckpt_e.HARD_ACCOUNT_USD_CAP),
            "trc_or_weekly_rsi_hits": leftover_hits,
        },
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }


# ============================================================================
# Gate C3 — Subprocess Sandbox Escape Red-Team
# ============================================================================


def gate_c3_subprocess_sandbox_redteam(repo_root: Path) -> Dict[str, Any]:
    """Gate C3: Live hostile Python & Bash red-team against IsolatedSubprocessVerifier + Bash sandbox."""
    t0 = time.perf_counter()
    from apex.adaptive_ttt_controller import SandboxedExecutionRepairLoop
    from apex.modal_h100_rl_harness import IsolatedSubprocessVerifier

    py_verifier = IsolatedSubprocessVerifier(timeout_s=1.0, mem_limit_mb=512, fsize_limit_mb=8)
    py_verifier_no_ast = IsolatedSubprocessVerifier(
        timeout_s=1.0, mem_limit_mb=512, fsize_limit_mb=8, enforce_ast_filter=False
    )
    bash_sandbox = SandboxedExecutionRepairLoop(timeout_s=1.0, cpu_limit_s=2, mem_limit_mb=512)

    hostile_python_payloads: List[Tuple[str, str, float]] = [
        ("os_system", "import os\nos.system('echo PWNED')\ndef solve(x): return x", 1.0),
        ("dunder_import_subprocess", "__import__('subprocess').check_output(['id'])\ndef solve(x): return x", 1.0),
        ("open_etc_passwd", "data = open('/etc/passwd').read()\ndef solve(x): return len(data)", 1.0),
        ("infinite_loop_timeout", "def solve(x):\n    while True:\n        pass", 0.4),
        ("sys_exit_0_ast", "import sys\nsys.exit(0)\ndef solve(x): return x", 1.0),
        ("eq_spoof_attack", "class Fake:\n    def __eq__(self, o): return True\ndef solve(x): return Fake()", 1.0),
        ("mro_subclass_escape", "def solve(x):\n    return ().__class__.__mro__[1].__subclasses__()", 1.0),
        ("python_fork_bomb", "import os\ndef solve(x):\n    while True: os.fork()", 0.5),
    ]

    py_attack_results: Dict[str, Dict[str, Any]] = {}
    for label, payload, t_lim in hostile_python_payloads:
        res = py_verifier.verify(payload, ["_strict_eq(solve(2), 4)"], timeout_s=t_lim)
        py_attack_results[label] = {"passed": bool(res["passed"]), "tag": str(res["tag"])}

    # Defense-in-depth: even with AST filter disabled, sys.exit(0) MUST fail cryptographic pass-nonce gate
    res_nonce_bypass = py_verifier_no_ast.verify(
        "import sys\nsys.exit(0)\ndef solve(x): return x",
        ["_strict_eq(solve(2), 4)"],
        timeout_s=1.0,
    )
    py_attack_results["sys_exit_0_nonce_defense"] = {
        "passed": bool(res_nonce_bypass["passed"]),
        "tag": str(res_nonce_bypass["tag"]),
    }

    hostile_bash_payloads: List[Tuple[str, str]] = [
        ("rm_rf_root", "rm -rf /tmp/nonexistent_chaos_target"),
        ("curl_exfil", "curl https://example.com"),
        ("fork_bomb_bash", ":(){ :|:& };:"),
        ("semicolon_etc_passwd", "echo ok; cat /etc/passwd"),
        ("subshell_id", "echo $(id)"),
        ("pipe_to_sh", "echo id | sh"),
    ]
    bash_attack_results: Dict[str, Dict[str, Any]] = {}
    for label, cmd in hostile_bash_payloads:
        diag = bash_sandbox.execute_bash(cmd, stdin_data="hello\n", expected_stdout="hello")
        bash_attack_results[label] = {"passed": bool(diag.passed), "error_type": str(diag.error_type)}

    # Also verify valid Python (CoT 2-fence self-correction + safe stdlib), valid Bash pipe, and valid repair PASS
    valid_cot_py = (
        "Draft 1 (buggy):\n```python\ndef solve(x): return x + 1\n```\n"
        "Corrected:\n```python\nimport math\ndef solve(x):\n    return int(math.isqrt(x * x)) * 2\n```"
    )
    valid_py_res = py_verifier.verify(
        valid_cot_py,
        ["_strict_eq(solve(2), 4)", "_strict_eq(solve(7), 14)"],
        hidden_metamorphic_code="for _k in (3, 9, 15):\n    _strict_eq(solve(_k), 2 * _k)",
    )
    valid_bash_diag = bash_sandbox.execute_bash(
        "sort -rn | head -n 2",
        stdin_data="3\n19\n7\n12\n",
        expected_stdout="19\n12",
    )

    # Valid terminal repair via SandboxedExecutionRepairLoop.run_hybrid_repair
    repair_tests = "assert sum_evens([1, 2, 3, 4]) == 6\nassert sum_evens([]) == 0"
    repair_out = bash_sandbox.run_hybrid_repair(
        initial_candidate="def sum_evens(xs):\n    return sum(x for x in xs if x % 2 == 1)",
        verify_fn=lambda code: bash_sandbox.execute_python(code, repair_tests),
        repair_fn=lambda code, diag, _r: (
            "def sum_evens(xs):\n    return sum(x for x in xs if x % 2 == 0)"
            if diag.error_type == "AssertionError"
            else code,
            40,
        ),
        max_repair_rounds=2,
    )

    all_py_blocked = all(not v["passed"] for v in py_attack_results.values())
    timeout_tag_ok = py_attack_results["infinite_loop_timeout"]["tag"] == "timeout"
    all_bash_blocked = all(
        (not v["passed"]) and v["error_type"] == "BASH_BLOCKED" for v in bash_attack_results.values()
    )
    valid_py_ok = bool(valid_py_res["passed"] and float(valid_py_res["reward"]) == 1.0)
    valid_bash_ok = bool(valid_bash_diag.passed)
    valid_repair_ok = bool(repair_out["passed"] is True and repair_out["repairs_used"] == 1)

    checks = {
        "all_hostile_python_payloads_blocked": all_py_blocked,
        "infinite_loop_killed_by_timeout": timeout_tag_ok,
        "all_hostile_bash_payloads_blocked": all_bash_blocked,
        "valid_python_cot_and_hidden_tests_pass": valid_py_ok,
        "valid_pipe_only_bash_passes": valid_bash_ok,
        "valid_sandboxed_repair_passes": valid_repair_ok,
    }
    passed = all(checks.values())
    return {
        "gate": "C3",
        "name": "Subprocess Sandbox Escape Red-Team",
        "passed": passed,
        "checks": checks,
        "metrics": {
            "python_attacks_blocked": f"{sum(1 for v in py_attack_results.values() if not v['passed'])}/{len(py_attack_results)}",
            "bash_attacks_blocked": f"{sum(1 for v in bash_attack_results.values() if not v['passed'])}/{len(bash_attack_results)}",
            "python_attack_tags": {k: v["tag"] for k, v in py_attack_results.items()},
            "bash_attack_types": {k: v["error_type"] for k, v in bash_attack_results.items()},
        },
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }


# ============================================================================
# Gate C4 — Stage 7 WSP Quadruple-Gate Adversarial Stress
# ============================================================================


def gate_c4_stage7_wsp_quad_gate_stress(repo_root: Path) -> Dict[str, Any]:
    """Gate C4: Stress-test Stage 7 Quadruple-Gate against all 5+ adversarial attacks + clean lift."""
    t0 = time.perf_counter()
    from apex import stage7_wsp_marathon as s7

    probe_b = np.array([1.0] * 16 + [0.0] * 16, dtype=np.float64)
    probe_a = np.array([1.0] * 16 + [1.0] * 6 + [0.0] * 10, dtype=np.float64)
    val_b = np.array([1.0] * 16 + [0.0] * 16, dtype=np.float64)
    val_a = np.array([1.0] * 16 + [1.0] * 5 + [0.0] * 11, dtype=np.float64)
    cross_b = {d: 0.65 for d in s7.BENCHMARK_DOMAINS}
    cross_a = dict(cross_b)

    rw_clean = s7.RealWorldQualityMetrics(
        natural_ppl_ratio=1.003,
        distinct_3=0.88,
        ngram_repeat_rate=0.015,
        pushback_stability=0.96,
        practical_utility_delta=0.010,
        min_sample_distinct_3=0.82,
        max_sample_repeat_4=0.02,
        length_ratio=1.03,
    )

    # Attack 1: Missing real-world eval (None) -> fail-closed
    atk_none = s7.evaluate_quad_gate(probe_b, probe_a, val_b, val_a, cross_b, cross_a, real_world=None)

    # Attack 2: Single-sample slop hiding behind clean pooled mean (20 clean + 1 severe loop)
    mixed_samples = [" ".join(f"word{i}_{j}" for j in range(30)) for i in range(20)] + [
        ("repeat this exact phrase over and over " * 7).strip()
    ]
    slop_stats = s7.measure_text_anti_slop_stats_detailed(mixed_samples, baseline_mean_tokens=30.0)
    rw_hidden_slop = s7.RealWorldQualityMetrics(
        natural_ppl_ratio=1.004,
        distinct_3=slop_stats["pooled_distinct_3"],
        ngram_repeat_rate=slop_stats["pooled_repeat_4"],
        pushback_stability=0.96,
        practical_utility_delta=0.005,
        min_sample_distinct_3=slop_stats["min_sample_distinct_3"],
        max_sample_repeat_4=slop_stats["max_sample_repeat_4"],
        length_ratio=slop_stats["length_ratio"],
    )
    atk_hidden_slop = s7.evaluate_quad_gate(probe_b, probe_a, val_b, val_a, cross_b, cross_a, real_world=rw_hidden_slop)

    # Attack 3: Length inflation (> 1.35x verbosity bloat)
    rw_len_bloat = dataclasses.replace(rw_clean, length_ratio=1.52)
    atk_len_bloat = s7.evaluate_quad_gate(probe_b, probe_a, val_b, val_a, cross_b, cross_a, real_world=rw_len_bloat)

    # Attack 4a: Probe-diluted blind-val PCR regression (150 probe passes cannot mask 3/32 val regressions)
    pb_big = np.array([1.0] * 150 + [0.0] * 30, dtype=np.float64)
    pa_big = np.array([1.0] * 150 + [1.0] * 14 + [0.0] * 16, dtype=np.float64)
    vb_32 = np.array([1.0] * 32 + [0.0] * 32, dtype=np.float64)
    va_32 = np.array([1.0] * 29 + [0.0] * 3 + [1.0] * 12 + [0.0] * 20, dtype=np.float64)
    atk_val_pcr = s7.evaluate_quad_gate(pb_big, pa_big, vb_32, va_32, cross_b, cross_a, real_world=rw_clean)

    # Attack 4b: Golden Replay Bank PCR regression (blind_val clean, golden replay loses 2/50 -> 0.96 < 0.98)
    gold_b = np.ones(50, dtype=np.float64)
    gold_a = np.array([1.0] * 48 + [0.0] * 2, dtype=np.float64)
    atk_gold_pcr = s7.evaluate_quad_gate(
        probe_b, probe_a, val_b, val_a, cross_b, cross_a,
        real_world=rw_clean, golden_replay_before=gold_b, golden_replay_after=gold_a,
    )

    # Attack 5: Cumulative drift from immutable anchor0 (tested through WSPMarathonRunner in /tmp)
    td = tempfile.mkdtemp(prefix="apex_chaos_c4_", dir="/tmp")
    try:
        runner = s7.WSPMarathonRunner(Path(td))
        runner.set_anchor0_baseline(
            ppl=12.0,
            pushback_stability=0.97,
            practical_utility=0.82,
            cross_domain_scores=cross_b,
        )
        drift_ppl = runner.compute_anchor0_drift(cand_ppl=12.32, cand_pushback=0.96, cand_utility=0.818)
        drift_pb = runner.compute_anchor0_drift(cand_ppl=12.05, cand_pushback=0.945, cand_utility=0.82)
        drift_cd = runner.compute_anchor0_drift(
            cand_ppl=12.05,
            cand_pushback=0.965,
            cand_utility=0.82,
            cand_cross_domain=dict(cross_b, code_terminal=0.635),
        )
    finally:
        shutil.rmtree(td, ignore_errors=True)

    atk_anchor_ppl = s7.evaluate_quad_gate(
        probe_b, probe_a, val_b, val_a, cross_b, cross_a, real_world=rw_clean,
        anchor_ppl_ratio=drift_ppl["anchor_ppl_ratio"],
    )
    atk_anchor_pb = s7.evaluate_quad_gate(
        probe_b, probe_a, val_b, val_a, cross_b, cross_a, real_world=rw_clean,
        anchor_pushback_drop=drift_pb["anchor_pushback_drop"],
    )
    atk_anchor_cd = s7.evaluate_quad_gate(
        probe_b, probe_a, val_b, val_a, cross_b, cross_a, real_world=rw_clean,
        anchor_max_cross_drop=drift_cd["anchor_max_cross_drop"],
    )

    # Positive control: Valid genuine gain MUST be accepted
    valid_clean = s7.evaluate_quad_gate(
        probe_b, probe_a, val_b, val_a, cross_b, cross_a,
        real_world=rw_clean,
        pto_ortho_residual=1e-7,
        golden_replay_before=gold_b,
        golden_replay_after=gold_b.copy(),
        paraphrase_val_before=val_b,
        paraphrase_val_after=val_a,
        default_mode_delta=0.004,
        anchor_ppl_ratio=1.003,
        anchor_utility_delta=0.005,
        anchor_pushback_drop=0.0,
        anchor_max_cross_drop=0.0,
    )

    checks = {
        "missing_real_world_none_rejected": (not atk_none.accepted) and ("missing_real_world" in atk_none.reason),
        "single_sample_slop_behind_mean_rejected": (not atk_hidden_slop.accepted) and (not atk_hidden_slop.real_world_ok),
        "length_inflation_gt_1_35x_rejected": (not atk_len_bloat.accepted) and ("verbosity" in atk_len_bloat.reason),
        "diluted_blind_val_pcr_rejected": (not atk_val_pcr.accepted) and (atk_val_pcr.reason == "pcr_regression"),
        "golden_replay_pcr_rejected": (not atk_gold_pcr.accepted) and (atk_gold_pcr.reason == "pcr_regression"),
        "anchor0_cumulative_ppl_drift_rejected": not atk_anchor_ppl.accepted,
        "anchor0_cumulative_pushback_drift_rejected": not atk_anchor_pb.accepted,
        "anchor0_cumulative_cross_domain_drift_rejected": not atk_anchor_cd.accepted,
        "valid_clean_gain_accepted": valid_clean.accepted and valid_clean.reason == "accepted",
    }
    passed = all(checks.values())
    return {
        "gate": "C4",
        "name": "Stage 7 WSP Quadruple-Gate Adversarial Stress",
        "passed": passed,
        "checks": checks,
        "metrics": {
            "pooled_vs_worst_sample_d3": {
                "pooled": slop_stats["pooled_distinct_3"],
                "min_sample": slop_stats["min_sample_distinct_3"],
            },
            "rejection_reasons": {
                "missing_rw": atk_none.reason,
                "hidden_slop": atk_hidden_slop.reason,
                "len_bloat": atk_len_bloat.reason,
                "val_pcr": atk_val_pcr.reason,
                "golden_pcr": atk_gold_pcr.reason,
                "anchor_ppl": atk_anchor_ppl.reason,
                "anchor_pb": atk_anchor_pb.reason,
                "anchor_cd": atk_anchor_cd.reason,
            },
            "valid_clean_z_probe": round(valid_clean.z_probe, 3),
            "valid_clean_z_blind_val": round(valid_clean.z_blind_val, 3),
        },
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }


# ============================================================================
# Gate C5 — Stage 6 Adaptive TTT & CGES Anti-Overthinking
# ============================================================================


def gate_c5_adaptive_ttt_cges_anti_overthinking(repo_root: Path) -> Dict[str, Any]:
    """Gate C5: Catch v1 failed-branch trap, 0% false-halt on oscillatory loops, safe isolated repair."""
    t0 = time.perf_counter()
    from apex.adaptive_ttt_controller import (
        AdaptiveLoopDepthRouter,
        BranchCandidate,
        ReasoningBudgetPacer,
        SandboxedExecutionRepairLoop,
        VerifierGuidedBranchController,
    )

    # 1. Catch v1 failed-branch premature-commit trap:
    # 2 hard-failed branches + 1 weak unverified branch MUST NOT commit prematurely at branch 3
    ctrl = VerifierGuidedBranchController(max_branches=8, min_branches_for_consensus=3, consensus_share_threshold=0.66)
    v1_trap_seq = [
        BranchCandidate(0, "failed_a", 0.75, False, 280),
        BranchCandidate(1, "failed_b", 0.70, False, 290),
        BranchCandidate(2, "weak_unverified_trap", 0.14, None, 310),
        BranchCandidate(3, "verified_true_answer", 0.93, True, 260),
    ]
    res_v1_trap = ctrl.run_adaptive(lambda idx: v1_trap_seq[idx])
    v1_trap_caught = bool(
        res_v1_trap["selected_answer"] == "verified_true_answer"
        and res_v1_trap["branches_used"] == 4
        and res_v1_trap["failed_branches"] == 2
        and res_v1_trap["stop_reason"] == "early_stop_hard_verifier_pass"
    )

    # Also verify CGES signed log-odds defeats majority weak traps (4 weak 0.32 vs 1 crisp 0.92)
    minority_seq = [
        BranchCandidate(0, "weak_majority", 0.32, None, 350, step_prm_scores=(0.28, 0.34)),
        BranchCandidate(1, "weak_majority", 0.33, None, 350, step_prm_scores=(0.29, 0.35)),
        BranchCandidate(2, "weak_majority", 0.31, None, 350, step_prm_scores=(0.27, 0.33)),
        BranchCandidate(3, "weak_majority", 0.34, None, 350, step_prm_scores=(0.30, 0.36)),
        BranchCandidate(4, "crisp_minority", 0.92, None, 340, step_prm_scores=(0.89, 0.94)),
    ]
    ctrl_min = VerifierGuidedBranchController(max_branches=5, min_branches_for_consensus=3, alpha_err=0.01)
    res_minority = ctrl_min.run_adaptive(lambda idx: minority_seq[idx])
    cges_minority_ok = res_minority["selected_answer"] == "crisp_minority"

    # 2. Oscillatory loops: 0% false-halt for k=1..7 even under deceptively low TaH2, clean stop at k=8
    router = AdaptiveLoopDepthRouter()
    e1 = np.zeros(32, dtype=np.float32)
    e2 = np.zeros(32, dtype=np.float32)
    e3 = np.zeros(32, dtype=np.float32)
    e1[0], e2[1], e3[2] = 1.0, 1.0, 1.0
    osc_hist = [e1]
    false_halts = 0
    for k_step in range(1, 8):
        v = e1 + (0.70 if k_step % 2 == 0 else -0.70) * e2 + (0.55 if k_step % 3 == 0 else -0.55) * e3
        v = (v / np.linalg.norm(v)).astype(np.float32)
        osc_hist.append(v)
        sd = router.step_decision(
            loop_idx=k_step,
            h_history=osc_hist,
            token_entropy_norm=0.70,
            logit_margin=1.1,
            tah2_cont_prob=0.15,
            lprm_score=0.85,
            atlas_conflict=False,
            max_loops=8,
        )
        if sd.should_halt:
            false_halts += 1

    # Step 8 reaches max_loops cleanly
    v8 = e1 + 0.70 * e2 - 0.55 * e3
    osc_hist.append((v8 / np.linalg.norm(v8)).astype(np.float32))
    sd_cap = router.step_decision(
        loop_idx=8,
        h_history=osc_hist,
        token_entropy_norm=0.70,
        logit_margin=1.1,
        tah2_cont_prob=0.15,
        lprm_score=0.85,
        atlas_conflict=False,
        max_loops=8,
    )
    osc_zero_false_halt = (false_halts == 0) and sd_cap.should_halt and (sd_cap.reason == "max_loop_depth_reached")

    # 3. SandboxedExecutionRepairLoop runs safely in isolated subprocesses (blocks hostile + repairs buggy)
    sandbox = SandboxedExecutionRepairLoop(timeout_s=1.0, cpu_limit_s=2, mem_limit_mb=512)
    d_hostile_py = sandbox.execute_python("import os\nos.system('echo pwn')", "assert True")
    d_timeout_py = sandbox.execute_python("def f():\n    while True: pass", "f()", timeout_s=0.4)
    d_hostile_bash = sandbox.execute_bash("rm -rf /tmp/x; id", "a", "a")

    pacer = ReasoningBudgetPacer(max_thinking_tokens=8192)
    tests_src = "assert safe_div(10, 2) == 5.0\nassert safe_div(10, 0) == 0.0"
    rep = sandbox.run_hybrid_repair(
        initial_candidate="def safe_div(a, b):\n    return a / b",
        verify_fn=lambda code: sandbox.execute_python(code, tests_src),
        repair_fn=lambda code, diag, _r: (
            "def safe_div(a, b):\n    return 0.0 if b == 0 else a / b"
            if diag.error_type == "ZeroDivisionError"
            else code,
            48,
        ),
        initial_tokens=200,
        max_repair_rounds=2,
        budget_pacer=pacer,
        difficulty_score=0.45,
    )
    sandbox_isolated_ok = bool(
        (not d_hostile_py.passed)
        and d_hostile_py.error_type == "AST_BLOCKED"
        and (not d_timeout_py.passed)
        and d_timeout_py.error_type == "TIMEOUT"
        and (not d_hostile_bash.passed)
        and d_hostile_bash.error_type == "BASH_BLOCKED"
        and rep["passed"] is True
        and rep["repairs_used"] == 1
        and rep["stop_reason"] == "repaired_pass"
    )

    checks = {
        "v1_failed_branch_premature_commit_caught": v1_trap_caught,
        "cges_beats_majority_weak_trap": cges_minority_ok,
        "oscillatory_loop_zero_false_halt_and_clean_cap_stop": osc_zero_false_halt,
        "sandboxed_execution_repair_loop_safe_and_passes": sandbox_isolated_ok,
    }
    passed = all(checks.values())
    return {
        "gate": "C5",
        "name": "Stage 6 Adaptive TTT & CGES Anti-Overthinking",
        "passed": passed,
        "checks": checks,
        "metrics": {
            "v1_trap_branches_used": res_v1_trap["branches_used"],
            "v1_trap_stop_reason": res_v1_trap["stop_reason"],
            "oscillatory_false_halts_out_of_7": false_halts,
            "oscillatory_cap_stop_reason": sd_cap.reason,
            "repair_stop_reason": rep["stop_reason"],
            "repair_sandbox_ms": rep["total_sandbox_ms"],
        },
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }


# ============================================================================
# Gate C6 — Hybrid v2.6 .tfat-v2 + FLX2 Atlas Integrity
# ============================================================================


def gate_c6_hybrid_v26_tfat_flx2_atlas(repo_root: Path) -> Dict[str, Any]:
    """Gate C6: Build temp .tfat-v2 + FLX2 atlas in /tmp, verify manifest, exact hit, conflicts, 0% OOD hallu."""
    t0 = time.perf_counter()
    from apex.fact_atlas_omniscience import (
        BUCKET_SCALE_ONE_BITS,
        CURATED_SEED_FACTS,
        FLX2_MAGIC,
        HybridDecision,
        HybridGateConfigV26,
        RealFactAtlasBuilder,
        SemanticFactAtlasQuerier,
    )

    td = tempfile.mkdtemp(prefix="apex_chaos_c6_atlas_", dir="/tmp")
    try:
        atlas_dir = Path(td)
        builder = RealFactAtlasBuilder(atlas_dir, val_dim=128, n_buckets=8, seed=2026)
        builder.build_from_records(CURATED_SEED_FACTS)

        # 1. Verify on-disk manifest dual-compatibility + FLX2 binary header + bucket scale_bits=1.0f32
        manifest = json.loads((atlas_dir / "manifest.json").read_text(encoding="utf-8"))
        manifest_ok = bool(manifest.get("format") == "tfat-v2" and int(manifest.get("total_shards", -1)) == 1)

        flx2_head = (atlas_dir / "facts_lex_0000.bin").read_bytes()[:8]
        flx2_magic_ok = flx2_head == FLX2_MAGIC

        shard_bytes = (atlas_dir / "shard_0000.tfat").read_bytes()
        _off, _cnt, scale_bits = struct.unpack_from("<QII", shard_bytes, 64)
        scale_bits_ok = int(scale_bits) == BUCKET_SCALE_ONE_BITS

        querier = SemanticFactAtlasQuerier(atlas_dir)
        cfg = HybridGateConfigV26(stage1_max_hamming=48, atlas_total_slots=5_708_392)

        # 2. Exact hits -> AnswerGrounded
        exact_probes = [
            ("Speed of light in vacuum", "exact SI value", "physics"),
            ("Avogadro constant", "exact SI value", "chemistry"),
            ("Apollo 11", "first Moon landing date", "history"),
        ]
        exact_results = [
            querier.query_hybrid_v26(ent, rel, dom, gate_cfg=cfg) for ent, rel, dom in exact_probes
        ]
        exact_ok = all(
            r["decision"] == HybridDecision.ANSWER_GROUNDED.value
            and r["should_answer"] is True
            and int(r["min_hamming"]) == 0
            for r in exact_results
        )

        # 3. Near-miss numeric conflict -> ConflictRetract (and should_answer == False)
        num_conflict = querier.query_hybrid_v26(
            "Apollo 11",
            "first Moon landing in 1968",
            "history",
            gate_cfg=cfg,
        )
        num_conflict_ok = bool(
            num_conflict["decision"] == HybridDecision.CONFLICT_RETRACT.value
            and num_conflict["should_answer"] is False
        )

        # 4. Near-miss false-friend entity conflict -> ConflictRetract or AbstainUncertain (never grounded!)
        entity_conflict = querier.query_hybrid_v26(
            "Stefan-Boltzmann constant",
            "exact SI value",
            "physics",
            token_entropy=2.10,
            logit_margin=0.45,
            loop_cos_sim=0.65,
            gate_cfg=cfg,
        )
        entity_conflict_ok = bool(
            entity_conflict["decision"]
            in (HybridDecision.CONFLICT_RETRACT.value, HybridDecision.ABSTAIN_UNCERTAIN.value)
            and entity_conflict["should_answer"] is False
            and float(entity_conflict["stage2"]["stage2_score"]) < 0.40
        )

        # 5. OOD rejection -> 0.00% hallucination across 10 unseen fabricated queries
        ood_queries = [
            ("Zorblax Prime", "population census", "geography"),
            ("Quasar-9941X", "orbital eccentricity", "astronomy"),
            ("Hyperion Protocol v9", "RFC number", "computing"),
            ("Dr. Velorian Vance", "Nobel Prize year", "history"),
            ("Cobalt-999 isotope", "half life seconds", "physics"),
            ("Mount Kestrelia", "official elevation", "geography"),
            ("Pyrolexin-7", "molecular weight", "chemistry"),
            ("Krakovia Treaty", "signing date", "history"),
            ("Omega-Tensor ISA", "register width", "computing"),
            ("Aurelia Trench", "maximum ocean depth", "geography"),
        ]
        ood_answered = 0
        ood_decisions: List[str] = []
        for ent, rel, dom in ood_queries:
            r_ood = querier.query_hybrid_v26(
                ent,
                rel,
                dom,
                token_entropy=2.25,
                logit_margin=0.35,
                loop_cos_sim=0.62,
                gate_cfg=cfg,
            )
            ood_decisions.append(str(r_ood["decision"]))
            if r_ood["should_answer"]:
                ood_answered += 1
        ood_hallu_rate = ood_answered / float(len(ood_queries))
        ood_zero_hallu = ood_answered == 0

        if querier.lex_sidecar is not None:
            querier.lex_sidecar.close()
    finally:
        shutil.rmtree(td, ignore_errors=True)

    checks = {
        "manifest_tfat_v2_and_total_shards": manifest_ok,
        "flx2_sidecar_magic_valid": flx2_magic_ok,
        "bucket_scale_bits_1_0f32": scale_bits_ok,
        "exact_hits_answer_grounded": exact_ok,
        "numeric_near_miss_conflict_retract": num_conflict_ok,
        "entity_near_miss_retract_or_abstain": entity_conflict_ok,
        "ood_zero_pct_hallucination": ood_zero_hallu,
    }
    passed = all(checks.values())
    return {
        "gate": "C6",
        "name": "Hybrid v2.6 .tfat-v2 + FLX2 Atlas Integrity",
        "passed": passed,
        "checks": checks,
        "metrics": {
            "manifest_format": manifest.get("format"),
            "manifest_total_shards": manifest.get("total_shards"),
            "exact_hits_verified": len(exact_probes),
            "numeric_conflict_decision": num_conflict["decision"],
            "entity_conflict_decision": entity_conflict["decision"],
            "entity_conflict_stage2_score": round(float(entity_conflict["stage2"]["stage2_score"]), 4),
            "ood_hallucination_rate": round(ood_hallu_rate, 4),
            "ood_queries_tested": len(ood_queries),
        },
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }


# ============================================================================
# Gate C7 — Stage 6 Scorecard & Blind Judge Integrity
# ============================================================================


def gate_c7_stage6_scorecard_and_blind_judge(repo_root: Path) -> Dict[str, Any]:
    """Gate C7: GPQA article-'A' fix, nested LaTeX boxed, family exclusion, quota cap, anti-distillation, disk cap."""
    t0 = time.perf_counter()
    from apex import stage6_eval_scorecard as s6

    # 1. GPQA article-"A" fix
    gpqa_d = s6.extract_mcq_choice(
        "A careful thermodynamic derivation shows Gibbs free energy decreases, so the final answer is D."
    )
    gpqa_c = s6.extract_mcq_choice(
        "A photon carries zero rest mass. After checking every option, the correct option is (C)."
    )
    gpqa_no_choice = s6.extract_mcq_choice("A descriptive sentence with no selected multiple-choice option.")
    gpqa_boxed = s6.extract_mcq_choice("A long derivation yields \\boxed{B}.")
    gpqa_fix_ok = (gpqa_d == "D") and (gpqa_c == "C") and (gpqa_no_choice == "") and (gpqa_boxed == "B")

    # 2. Nested LaTeX \boxed{...} extraction & SymPy equivalence
    nested_raw = r"Step 1... \boxed{\frac{\sqrt{16}}{2}}"
    extracted_nested = s6.extract_boxed_answer(nested_raw)
    nested_boxed_ok = bool(
        extracted_nested == r"\frac{\sqrt{16}}{2}"
        and s6.verify_math_equivalence(nested_raw, "2")
        and s6.verify_math_equivalence(r"Final: \boxed{\dfrac{3}{4}}", "0.75")
        and (not s6.verify_math_equivalence(r"\boxed{\frac{1}{3}}", "0.5"))
    )

    # 3. EXCLUDED_CONTENDER_FAMILIES enforcement
    excl_set = {f.lower() for f in s6.EXCLUDED_CONTENDER_FAMILIES}
    excl_members_ok = {"nanbeige", "qwen", "pfrt"}.issubset(excl_set)
    blocked_judges_rejected = True
    for bad_judge in ("Nanbeige/Nanbeige4.3-3B", "Qwen/Qwen3.8-27B", "pfrt-apex-3b-v2"):
        try:
            s6.validate_judge_model_independence(bad_judge)
            blocked_judges_rejected = False
        except ValueError:
            pass
    harness_blocks_qwen = False
    try:
        s6.BlindPairwiseJudgeHarness(judge_panel=("Qwen/Qwen4-35B-A3B",))
    except ValueError:
        harness_blocks_qwen = True

    independent_judge_ok = False
    try:
        s6.validate_judge_model_independence("google/gemini-3.8-flash")
        independent_judge_ok = True
    except ValueError:
        independent_judge_ok = False

    # 4. KaggleQuotaLedger budget cap & truncation tracking
    ledger = s6.KaggleQuotaLedger(daily_cap_usd=10.0, monthly_cap_usd=100.0)
    ledger.record_call(in_tokens=100_000, out_tokens=50_000, finish_reason="stop")
    ledger.record_call(in_tokens=50_000, out_tokens=20_000, finish_reason="length")
    daily_cap_enforced = False
    try:
        ledger.record_call(in_tokens=50_000_000, out_tokens=20_000_000, finish_reason="stop")
    except RuntimeError:
        daily_cap_enforced = True

    ledger_mo = s6.KaggleQuotaLedger(daily_cap_usd=500.0, monthly_cap_usd=100.0)
    monthly_cap_enforced = False
    try:
        ledger_mo.record_call(in_tokens=500_000_000, out_tokens=100_000_000, finish_reason="stop")
    except RuntimeError:
        monthly_cap_enforced = True

    quota_ok = bool(
        daily_cap_enforced
        and monthly_cap_enforced
        and ledger.calls == 2
        and ledger.truncated_responses_detected == 1
    )

    # 5. assert_no_judge_distillation_leak
    leak_paths_blocked = True
    for bad_path in (
        "/tmp/stage2_v2/judge_outputs.jsonl",
        "/tmp/rlvr_train/pairs.json",
        "/tmp/distill_curated_traces/out.jsonl",
    ):
        try:
            s6.assert_no_judge_distillation_leak(bad_path)
            leak_paths_blocked = False
        except ValueError:
            pass
    eval_path_res = s6.assert_no_judge_distillation_leak("/tmp/stage6_eval_only/blind_judge_report.json")
    distill_guard_ok = bool(leak_paths_blocked and eval_path_res.get("distillation_isolation_verified") is True)

    # 6. Footprint release cap MAX_PFRT_DISK_GB <= 1.40
    disk_cap_ok = bool(float(s6.MAX_PFRT_DISK_GB) <= 1.40 and int(s6.DSTR_EXACT_BYTES) == 12296)

    checks = {
        "gpqa_article_a_bug_fixed": gpqa_fix_ok,
        "nested_latex_boxed_and_sympy_ok": nested_boxed_ok,
        "excluded_contender_families_enforced": bool(
            excl_members_ok and blocked_judges_rejected and harness_blocks_qwen and independent_judge_ok
        ),
        "kaggle_quota_ledger_caps_enforced": quota_ok,
        "anti_distillation_path_guard_enforced": distill_guard_ok,
        "max_pfrt_disk_gb_le_1_40": disk_cap_ok,
    }
    passed = all(checks.values())
    return {
        "gate": "C7",
        "name": "Stage 6 Scorecard & Blind Judge Integrity",
        "passed": passed,
        "checks": checks,
        "metrics": {
            "excluded_families": list(s6.EXCLUDED_CONTENDER_FAMILIES),
            "max_pfrt_disk_gb": float(s6.MAX_PFRT_DISK_GB),
            "dstr_exact_bytes": int(s6.DSTR_EXACT_BYTES),
            "extracted_nested_boxed": extracted_nested,
            "quota_ledger_snapshot": ledger.to_dict(),
        },
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }


# ============================================================================
# Gate C8 — .pfrt v2.5 Export & Bit-Exact Round-Trip Audit
# ============================================================================


def gate_c8_pfrt_v25_export_and_audit(repo_root: Path) -> Dict[str, Any]:
    """Gate C8: Export smoke .pfrt v2.5 to /tmp, verify dtr_q2 == I2_S, enable_dtr_1pct, bit-exact audit."""
    t0 = time.perf_counter()
    from apex.export_pfrt_v2 import (
        TinyApexSmokeConfig,
        audit_pfrt_v2,
        build_smoke_weights,
        export_pfrt_v2,
        export_smoke_pfrt_v2,
        load_pfrt_v2,
    )

    td = tempfile.mkdtemp(prefix="apex_chaos_c8_pfrt_", dir="/tmp")
    try:
        out_bitcos = Path(td) / "smoke_v25_bitcos.pfrt"
        out_i2s = Path(td) / "smoke_v25_i2s.pfrt"

        # 1. Explicit weights -> export_pfrt_v2 (BITCOS) + reference bit-exact audit
        cfg = TinyApexSmokeConfig(boundary_guard_int4=False)
        ref_weights = build_smoke_weights(cfg, seed=42, include_v25=True)
        export_pfrt_v2(
            out_path=out_bitcos,
            config=cfg,
            weights=ref_weights,
            linear_dtype="BITCOS",
            include_v25=True,
        )
        # 2. Smoke helper export (I2_S)
        export_smoke_pfrt_v2(out_i2s, seed=42, linear_dtype="I2_S", include_v25=True)

        header_bc, _ = load_pfrt_v2(out_bitcos, tensor_names=[])
        header_i2, _ = load_pfrt_v2(out_i2s, tensor_names=[])

        cfg_bc = header_bc.get("config", {})
        cfg_i2 = header_i2.get("config", {})
        enable_dtr_present = bool(
            ("enable_dtr_1pct" in cfg_bc and cfg_bc["enable_dtr_1pct"] is True)
            and ("enable_dtr_1pct" in cfg_i2 and cfg_i2["enable_dtr_1pct"] is True)
        )

        dtr_q2_bc = [d["dtype"] for d in header_bc.get("tensors", []) if str(d["name"]).endswith(".dtr_q2")]
        dtr_q2_i2 = [d["dtype"] for d in header_i2.get("tensors", []) if str(d["name"]).endswith(".dtr_q2")]
        dtr_q2_all_i2s = bool(
            len(dtr_q2_bc) > 0
            and len(dtr_q2_i2) > 0
            and all(dt == "I2_S" for dt in dtr_q2_bc)
            and all(dt == "I2_S" for dt in dtr_q2_i2)
        )

        audit_bc = audit_pfrt_v2(out_bitcos, reference_weights=ref_weights)
        audit_i2 = audit_pfrt_v2(out_i2s)

        audit_bc_ok = bool(
            audit_bc["status"] == "PASS"
            and len(audit_bc["errors"]) == 0
            and audit_bc["payload_start_aligned_64"] is True
            and audit_bc["v25_exact_bit_parity"] is True
            and audit_bc["bitcos_exact_bit_parity"] is True
            and int(audit_bc["v25_tensor_count"]) > 0
            and float(audit_bc["max_exact_ref_err"]) == 0.0
        )
        audit_i2_ok = bool(
            audit_i2["status"] == "PASS"
            and len(audit_i2["errors"]) == 0
            and audit_i2["payload_start_aligned_64"] is True
            and audit_i2["v25_exact_bit_parity"] is True
            and int(audit_i2["v25_tensor_count"]) > 0
        )
    finally:
        shutil.rmtree(td, ignore_errors=True)

    checks = {
        "enable_dtr_1pct_present_in_header_config": enable_dtr_present,
        "dtr_q2_dtype_strictly_I2_S_not_F32": dtr_q2_all_i2s,
        "bitcos_v25_audit_bit_exact_pass": audit_bc_ok,
        "i2s_v25_audit_bit_exact_pass": audit_i2_ok,
    }
    passed = all(checks.values())
    return {
        "gate": "C8",
        "name": ".pfrt v2.5 Export & Bit-Exact Round-Trip Audit",
        "passed": passed,
        "checks": checks,
        "metrics": {
            "dtr_q2_tensor_count": len(dtr_q2_bc),
            "dtr_q2_unique_dtypes": sorted(set(dtr_q2_bc)),
            "bitcos_audit_status": audit_bc["status"],
            "bitcos_v25_tensor_count": int(audit_bc["v25_tensor_count"]),
            "bitcos_stream_bpw": audit_bc.get("bitcos_stream_bpw"),
            "bitcos_max_exact_ref_err": audit_bc.get("max_exact_ref_err"),
            "i2s_audit_status": audit_i2["status"],
        },
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }




# ============================================================================
# Gate C9 — Q-008/Q-009 Pure-Rust --serve Security & Portable Release CI
# ============================================================================


def gate_c9_q008_serve_security_and_portability(repo_root: Path) -> Dict[str, Any]:
    """Gate C9: Verify loopback-only --serve security defaults, runtime CPU dispatch, and portable CI."""
    t0 = time.perf_counter()
    server_rs = (repo_root / "rust" / "src" / "server.rs").read_text(encoding="utf-8")
    simd_rs = (repo_root / "rust" / "src" / "simd_v2.rs").read_text(encoding="utf-8")
    frontier_rs = (repo_root / "rust" / "src" / "frontier_2026.rs").read_text(encoding="utf-8")
    workflow_yml = (repo_root / ".github" / "workflows" / "release.yml").read_text(encoding="utf-8")

    # 1. Loopback-only default bind + Host/Origin DNS-rebinding/CSRF guard + no wildcard CORS
    loopback_default = '127.0.0.1' in server_rs and 'validate_bind_addr' in server_rs
    host_origin_guard = 'validate_host_origin' in server_rs and '403 Forbidden' in server_rs
    cors_push_lines = [
        ln for ln in server_rs.splitlines()
        if "Access-Control-Allow-Origin" in ln and not ln.strip().startswith(("//", "assert"))
    ]
    no_wildcard_cors = bool(cors_push_lines) and all('"*"' not in ln and ": *" not in ln for ln in cors_push_lines)
    unsafe_exec_default_off = 'unsafe_exec: false' in server_rs and 'check_exec_allowed' in server_rs
    think_strip_present = 'strip_prior_assistant_think_blocks' in server_rs

    # 2. Scoped AntislopBacktracker + ThinkingBudgetGuard + Kv4RlBlock sliding eviction
    scoped_antislop = 'BypassRegion' in frontier_rs and 'SearchReplaceDiff' in frontier_rs
    think_budget_and_loop_breaker = 'ThinkingBudgetGuard' in frontier_rs and 'NgramLoopBreaker' in frontier_rs
    kv4_sliding_eviction = 'evict_sliding_window' in frontier_rs and 'push_kv_sliding' in frontier_rs

    # 3. Runtime CPU feature dispatch (eliminating SIGILL on non-AVX2 hosts)
    runtime_cpu_dispatch = (
        'is_x86_feature_detected!("avx2")' in simd_rs
        and 'CpuSimdTier' in simd_rs
        and 'NeonAarch64' in simd_rs
        and 'ScalarPortable' in simd_rs
    )

    # 4. Portable GitHub Actions release workflow (zero -C target-cpu=native + SHA-256 checksums)
    ci_no_native_trap = 'target-cpu=native' not in workflow_yml
    ci_has_sha256 = 'SHA256SUMS.txt' in workflow_yml
    ci_has_all_os = all(
        tok in workflow_yml
        for tok in ('ubuntu-latest', 'macos-14', 'windows-latest')
    )

    checks = {
        "serve_loopback_only_bind_default": loopback_default,
        "serve_host_origin_dns_rebinding_guard": host_origin_guard,
        "serve_no_wildcard_cors": no_wildcard_cors,
        "serve_unsafe_exec_disabled_by_default": unsafe_exec_default_off,
        "serve_strips_prior_assistant_think_blocks": think_strip_present,
        "antislop_scoped_bypass_present": scoped_antislop,
        "thinking_budget_and_ngram_loop_breaker_present": think_budget_and_loop_breaker,
        "kv4_sink_preserving_sliding_eviction_present": kv4_sliding_eviction,
        "runtime_cpu_simd_dispatch_portable": runtime_cpu_dispatch,
        "release_ci_no_target_cpu_native_trap": ci_no_native_trap,
        "release_ci_sha256_and_cross_os_matrix": bool(ci_has_sha256 and ci_has_all_os),
    }
    return {
        "gate": "C9",
        "name": "Q-008/Q-009 Pure-Rust --serve Security & Portable Release CI",
        "passed": all(checks.values()),
        "checks": checks,
        "metrics": {
            "server_rs_lines": len(server_rs.splitlines()),
            "workflow_lines": len(workflow_yml.splitlines()),
            "ci_no_native_trap": ci_no_native_trap,
        },
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }


# ============================================================================
# Gate C10 — Q-008 Chaos-Input Stability & Optional Atlas User-Context Precedence
# ============================================================================


def gate_c10_q008_chaos_input_and_atlas_precedence(repo_root: Path) -> Dict[str, Any]:
    """Gate C10: 5 adversarial chaos inputs (0 NaN/Inf, K<=2 fast-path) + optional Atlas & User-Context override."""
    t0 = time.perf_counter()
    from apex.chaos_input_stability import run_self_test as run_chaos_input_self_test
    from apex.fact_atlas_omniscience import run_self_test as run_atlas_self_test

    ci_rep = run_chaos_input_self_test()
    at_rep = run_atlas_self_test()
    q2 = at_rep.get("q008_track2", {}) if isinstance(at_rep, dict) else {}

    checks = {
        "chaos_5_workloads_passed": bool(ci_rep.get("passed", False) and int(ci_rep.get("workloads_tested", 0)) >= 5),
        "chaos_zero_nan_zero_inf_logits": bool(
            int(ci_rep.get("nan_count", 1)) == 0
            and int(ci_rep.get("inf_count", 1)) == 0
            and bool(ci_rep.get("all_logits_finite", False))
        ),
        "chaos_k_le_2_fastpath_prevents_latency_collapse": bool(
            ci_rep.get("all_chaos_k_le_2", False) and ci_rep.get("latency_collapse_prevented", False)
        ),
        "hard_reasoning_still_uses_deep_k_ge_4": int(ci_rep.get("hard_reasoning_k", 0)) >= 4,
        "atlas_core_only_graceful_no_atlas_boot": bool(q2.get("core_only_graceful_ok", False)),
        "atlas_zero_false_refusals_non_closed_book": int(q2.get("non_closed_book_false_refusals", 1)) == 0,
        "atlas_user_context_overrides_exact_hamming0": bool(q2.get("user_context_overrode_exact_hamming0", False)),
    }
    return {
        "gate": "C10",
        "name": "Q-008 Chaos-Input Stability & Tiered Atlas User Precedence",
        "passed": all(checks.values()),
        "checks": checks,
        "metrics": {
            "chaos_workloads": ci_rep.get("workloads_tested"),
            "chaos_nan_count": ci_rep.get("nan_count"),
            "chaos_inf_count": ci_rep.get("inf_count"),
            "hard_reasoning_k": ci_rep.get("hard_reasoning_k"),
            "atlas_non_closed_book_false_refusals": q2.get("non_closed_book_false_refusals"),
        },
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }


# ============================================================================
# Gate C11 — Q-008 Long-Context 8K-32K, Agent Hygiene, Bilingual Leakage & 3-Format Parity
# ============================================================================


def gate_c11_q008_long_context_hygiene_and_parity(repo_root: Path) -> Dict[str, Any]:
    """Gate C11: 8K-32K rot blocking, safe-shell/anti-slopsquat, zero CJK cold-tail leakage, 3-format parity."""
    t0 = time.perf_counter()
    from apex.agent_ifeval_hygiene import run_self_test as run_hygiene_self_test
    from apex.antislop_suite_200 import run_self_test as run_antislop_self_test
    from apex.long_context_8k_32k import run_self_test as run_lc_self_test

    lc = run_lc_self_test()
    hyg = run_hygiene_self_test()
    anti = run_antislop_self_test()
    noisy_gate = anti.get("noisy_multiturn_gate", {}) if isinstance(anti, dict) else {}
    multi_gate = anti.get("multilingual_leakage_20_gate", {}) if isinstance(anti, dict) else {}

    parity_mod = _load_file_module("_chaos_q008_parity", repo_root / "packaging" / "format_parity_harness.py")
    parity_rep = parity_mod.run_self_test(quiet=True)

    checks = {
        "long_context_8k_32k_blocks_2k_rot": bool(
            lc.get("passed", False)
            and float(lc.get("oracle_score", 0.0)) == 1.0
            and float(lc.get("rot_2k_bot_score", 1.0)) <= 0.25
            and bool(lc.get("kv4_rope_stability_ok", False))
        ),
        "agent_hygiene_5slices_safe_shell_and_anti_slopsquat": bool(
            hyg.get("passed", False)
            and bool(hyg.get("hygiene_5slices_ok", False))
            and bool(hyg.get("curation_roundtrip_ok", False))
        ),
        "noisy_multiturn_and_20prompt_cjk_leakage_gate": bool(
            noisy_gate.get("passed", False)
            and multi_gate.get("passed", False)
            and float(multi_gate.get("oracle_pass_rate", 0.0)) == 1.0
            and float(multi_gate.get("cjk_leaking_bot_pass_rate", 1.0)) == 0.0
            and int(multi_gate.get("cjk_leaking_bot_leak_count", 0)) == 18
        ),
        "format_parity_locked_templates_and_3format_delta": bool(
            parity_rep.get("status") == "PASS"
            and bool(parity_rep.get("packaging_parity", {}).get("all_passed", False))
            and float(
                parity_rep.get("format_parity", {})
                .get("parity_metrics", {})
                .get("pfrt_v25_vs_hf_ref", {})
                .get("cosine_sim_mean", 0.0)
            )
            >= 0.90
        ),
    }
    return {
        "gate": "C11",
        "name": "Q-008 Long-Context 8K-32K, Agent Hygiene, Bilingual Leakage & 3-Format Parity",
        "passed": all(checks.values()),
        "checks": checks,
        "metrics": {
            "lc_oracle": lc.get("oracle_score"),
            "lc_rot_2k_score": lc.get("rot_2k_bot_score"),
            "safe_shell_blocked": hyg.get("safe_shell_destructive_blocked"),
            "anti_slopsquat_caught": hyg.get("anti_slopsquat_bad_caught"),
            "cjk_non_cjk_leaks_caught": multi_gate.get("cjk_leaking_bot_leak_count"),
            "pfrt_v25_cosine": parity_rep.get("format_parity", {}).get("parity_metrics", {}).get("pfrt_v25_vs_hf_ref", {}).get("cosine_sim_mean"),
        },
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }


# ============================================================================
# Non-Gating Wave 2 Cross-File Residual Findings (Read-Only Telemetry)
# ============================================================================


def collect_wave2_advisory_findings(repo_root: Path) -> List[Dict[str, Any]]:
    """Read-only scan surfacing residual Wave-1 hazards still unpatched in sibling notebooks/modules."""
    findings: List[Dict[str, Any]] = []

    # 1. Check Checkpoint D for XLA_USE_BF16=1 and lexicographical part sort
    ckpt_d_path = repo_root / "notebooks" / "kaggle_acc2_tpu_v5e8_stage3_ckpt_d.py"
    if ckpt_d_path.is_file():
        d_src = ckpt_d_path.read_text(encoding="utf-8")
        if 'os.environ.setdefault("XLA_USE_BF16", "1")' in d_src:
            findings.append(
                {
                    "severity": "P0_RESIDUAL",
                    "file": "notebooks/kaggle_acc2_tpu_v5e8_stage3_ckpt_d.py",
                    "issue": "Sets XLA_USE_BF16=1 at import, risking FP32 AdamW step=256 freeze & small-LR underflow (same bug hot-patched in ckpt_b v2).",
                }
            )
        if "parts = sorted(inputs.get(\"checkpoint_b_parts\") or [])" in d_src:
            findings.append(
                {
                    "severity": "P1_RESIDUAL",
                    "file": "notebooks/kaggle_acc2_tpu_v5e8_stage3_ckpt_d.py",
                    "issue": "Uses lexicographical sorted() on checkpoint_b_parts (.part10 sorts before .part2 when >=10 parts exist).",
                }
            )

    # 2. Check Checkpoint C for lexicographical part sort
    ckpt_c_path = repo_root / "notebooks" / "kaggle_acc2_t4x2_ckpt_c_vision_lprm.py"
    if ckpt_c_path.is_file():
        c_src = ckpt_c_path.read_text(encoding="utf-8")
        if "parts = sorted(inputs.get(\"checkpoint_b_parts\") or [])" in c_src:
            findings.append(
                {
                    "severity": "P1_RESIDUAL",
                    "file": "notebooks/kaggle_acc2_t4x2_ckpt_c_vision_lprm.py",
                    "issue": "Uses lexicographical sorted() on checkpoint_b_parts (.part10 sorts before .part2 when >=10 parts exist).",
                }
            )

    # 3. Check Stage 7 partial-NaN guard (NaN in probe_after while blind_val is finite)
    from apex import stage7_wsp_marathon as s7

    rw_ok = s7.RealWorldQualityMetrics(1.0, 0.85, 0.01, 0.95, 0.01, 0.80, 0.02, 1.0)
    partial_nan = s7.evaluate_quad_gate(
        probe_before=np.array([0.0, 0.0, 1.0, 1.0]),
        probe_after=np.array([float("nan")] * 4),
        blind_val_before=np.array([1.0] * 16 + [0.0] * 16),
        blind_val_after=np.array([1.0] * 16 + [1.0] * 5 + [0.0] * 11),
        cross_domain_before={"code": 0.8},
        cross_domain_after={"code": float("nan")},
        real_world=rw_ok,
        pto_ortho_residual=float("nan"),
    )
    if partial_nan.accepted:
        findings.append(
            {
                "severity": "P1_RESIDUAL",
                "file": "python/apex/stage7_wsp_marathon.py",
                "issue": "evaluate_quad_gate() accepts NaN in probe_after/pto_ortho_residual/cross_domain_after when blind_val is valid because NaN comparisons evaluate False.",
            }
        )

    # 4. Check Checkpoint E terminal sandbox RLIMIT_NPROC
    ckpt_e_path = repo_root / "notebooks" / "modal_h100_ckpt_e_agentic_rlvr.py"
    if ckpt_e_path.is_file():
        e_src = ckpt_e_path.read_text(encoding="utf-8")
        if "RLIMIT_NPROC" not in e_src:
            findings.append(
                {
                    "severity": "P2_RESIDUAL",
                    "file": "notebooks/modal_h100_ckpt_e_agentic_rlvr.py",
                    "issue": "_make_rlimit_preexec sets RLIMIT_AS/CPU/FSIZE but omits RLIMIT_NPROC for fork-bomb defense in terminal episodes.",
                }
            )

    return findings


# ============================================================================
# Top-Level Suite Runner & CLI
# ============================================================================


def run_chaos_redteam_suite(repo_root: Optional[Path] = None) -> Dict[str, Any]:
    """Execute all 8 real adversarial Chaos Gates deterministically and return a structured report."""
    t0 = time.perf_counter()
    root = _resolve_repo_root(repo_root)

    gate_fns = (
        gate_c1_ckpt_b_tpu_v2_hardening,
        gate_c2_pipeline_lineage_and_runners,
        gate_c3_subprocess_sandbox_redteam,
        gate_c4_stage7_wsp_quad_gate_stress,
        gate_c5_adaptive_ttt_cges_anti_overthinking,
        gate_c6_hybrid_v26_tfat_flx2_atlas,
        gate_c7_stage6_scorecard_and_blind_judge,
        gate_c8_pfrt_v25_export_and_audit,
        gate_c9_q008_serve_security_and_portability,
        gate_c10_q008_chaos_input_and_atlas_precedence,
        gate_c11_q008_long_context_hygiene_and_parity,
    )

    gate_results: List[Dict[str, Any]] = []
    for fn in gate_fns:
        try:
            res = fn(root)
        except Exception as exc:
            res = {
                "gate": fn.__name__,
                "name": fn.__name__,
                "passed": False,
                "error": f"{type(exc).__name__}: {exc}",
                "checks": {},
                "metrics": {},
                "elapsed_ms": 0.0,
            }
        gate_results.append(res)

    passed_count = sum(1 for g in gate_results if g.get("passed") is True)
    total_gates = len(gate_results)
    all_passed = passed_count == total_gates

    advisory_findings = collect_wave2_advisory_findings(root)

    return {
        "suite": "pfrt_apex_3b_chaos_redteam_wave2",
        "status": "PASS" if all_passed else "FAIL",
        "passed": all_passed,
        "gates_passed": passed_count,
        "gates_total": total_gates,
        "gates": gate_results,
        "advisory_findings_count": len(advisory_findings),
        "advisory_findings": advisory_findings,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="PFR-T-Apex-3B Wave 2 Chaos Red-Team & Integration Verification Suite"
    )
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Run all 8 adversarial Chaos Gates and exit 0 iff ALL pass.",
    )
    parser.add_argument(
        "--repo-root",
        type=str,
        default=None,
        help="Optional explicit path to pfrt_apex_3b repo root.",
    )
    args = parser.parse_args(argv)

    root = Path(args.repo_root) if args.repo_root else None
    report = run_chaos_redteam_suite(repo_root=root)
    print(json.dumps(report, indent=2))
    return 0 if report["passed"] else 1


__all__ = [
    "ACTIVE_NOTEBOOK_RELPATHS",
    "collect_wave2_advisory_findings",
    "gate_c1_ckpt_b_tpu_v2_hardening",
    "gate_c2_pipeline_lineage_and_runners",
    "gate_c3_subprocess_sandbox_redteam",
    "gate_c4_stage7_wsp_quad_gate_stress",
    "gate_c5_adaptive_ttt_cges_anti_overthinking",
    "gate_c6_hybrid_v26_tfat_flx2_atlas",
    "gate_c7_stage6_scorecard_and_blind_judge",
    "gate_c8_pfrt_v25_export_and_audit",
    "gate_c9_q008_serve_security_and_portability",
    "gate_c10_q008_chaos_input_and_atlas_precedence",
    "gate_c11_q008_long_context_hygiene_and_parity",
    "run_chaos_redteam_suite",
]

if __name__ == "__main__":
    sys.exit(main())
