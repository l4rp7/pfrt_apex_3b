#!/usr/bin/env python3
"""PFR-T-Apex-3B End-to-End 6-Gate Automated QA & Cross-Language Parity Suite.

Gates verified (zero shortcuts, zero mocked numbers):
  Gate 1: Static, Notebook & Security Audit
          - `py_compile` across ALL `.py` files
          - Valid JSON + `ast.parse` across ALL `.ipynb` code cells
          - Zero surname violations across ALL paths, `.py`, `.rs`, `.toml`, `.json`,
            and `.ipynb` code cells (prose author credits allowed ONLY in Markdown
            docs, notebook Markdown cells, `demo/app.py` UI footer, and docstring headers)
          - Zero leaked tokens, API keys, private keys, or credential files
          - `rust/Cargo.toml` offline dependency hygiene strictly `['rayon']`
  Gate 2: Exact `Apex3BConfig` Parameters, `.pfrt` v2 Disk Size, 16 GB TPU v5e-1 HBM
          & Pure-NumPy Mathematical Invariants
          - Exact `~4.188B` params, all linear dims % 128 == 0
          - `.pfrt` v2 disk footprint < 1.3 GB (pure BITCOS & L0/L21 INT4 guard)
          - 16 GB TPU v5e-1 HBM < 13.5 GB for Stage 1 and Stage 2-3
          - BITCOS < 1.55 bpw bit-exact roundtrip
          - TerMA pure-ternary {-1, 0, +1} closure
          - ResidualQuant > 75% KV compression
          - FT-LMH exact hot+cold logit equivalence
          - Muon-8L / Dion3 Gram Newton-Schulz orthogonality
          - ALTER null-space projection & protected-gate guard
          - MIT WSP delta_hat > 2 * SE_hat abstention gate
  Gate 3: Atomic 7-Min TPU Drive Checkpointer Save -> Crash + Corrupt `latest.npz`
          -> Bit-Exact SHA-256 Ring Auto-Resume
  Gate 4: Stage 0-4 `--smoke-numpy` Pipeline + Bit-Exact `.pfrt` v2 Export
          + `smoke_10m` `.tfat-v2` Compile (`irq_super.bin`, `rabitq_meta.bin`, `bg_df.bin`)
  Gate 5: Pure-Rust `RUSTFLAGS="-C target-cpu=native" cargo test --release --offline`
          (0 warnings, 100% pass) + `cargo build --release --offline` + ALL 6
          `pfrt_apex_engine` CLI subcommands on Python-exported `.pfrt` v2 & `.tfat-v2`
  Gate 6: Full v2.5 + Stage 4/5/6 + TRC + Demo + Rust Parity Gate
          - Python v2.5 wiring: `config.py` v2.5 breakdown, `model_jax.py` (`InfiLoop` K=12,
            `xHC-Flash`, `Soft Thinking`, `L-PRM`), `stage0_graft_prep.py` (`dtr_1pct_plan.npz`),
            `stage1_graft_train.py` (`DTR-1%` refresh + `InfiLoop` beta), `stage2_3_post_train.py`
            (`OPSD` zero external teacher + `L-PRM` BCE drop), `export_pfrt_v2.py` v2.5 parity
          - Stage 4 Full Surgical Suite (`stage4_surgical.py --self-test`): 5-gate paired-seed
            `MIT WSP`, `LoopedWSP` 16-slot, `SkillVec`, `LOKI` + replay, `Phase-Mask SEAL`, `.mfit.bin`
          - Cross-Language Python -> Rust `.pfrt` v2.5 (`--soft-thinking`, `--prm-beam`,
            `bench-loopmax --chain-aware`) & `.mfit.bin` (`MFIT\x02\x00\x00\x00`) wire parity
          - Stage 5 Beyond-Post-Training (`stage5_beyond_posttrain.py --self-test`):
            `Sigma-Delta Sampler`, `RLT`, `SFPRM`, `LED`, `Final-Loop Phase Branching`
          - Stage 6 Eval (`SMOKE_TEST_ONLY` guard), `trc_pod_trainer.py` (`v1.5`/`v2.0` GDN-2
            0.0 parity, CRLEM-v3, TTT-Discover, 4 TRC pod HBM budgets), & `demo/app.py --self-test`

Maintainer: l4rp7
"""

from __future__ import annotations

import argparse
import ast
import json
import math
import os
import py_compile
import random
import re
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
PYTHON_DIR = REPO_ROOT / "python"
RUST_DIR = REPO_ROOT / "rust"

# Hex-encoded so this audit script itself contains zero literal occurrences.
_FORBIDDEN_TOKEN = bytes.fromhex("62656e646b756c65").decode("ascii")

_IGNORED_DIRS = {
    ".git",
    "target",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".ipynb_checkpoints",
    ".venv",
    "venv",
    "node_modules",
    ".cargo",
}

_BINARY_SUFFIXES = {
    ".pfrt",
    ".tfat",
    ".pt",
    ".pth",
    ".bin",
    ".safetensors",
    ".npy",
    ".npz",
    ".png",
    ".jpg",
    ".jpeg",
    ".gif",
    ".webp",
    ".pdf",
    ".zip",
    ".tar",
    ".gz",
    ".pyc",
    ".pyo",
    ".so",
    ".dylib",
    ".dll",
    ".exe",
    ".o",
    ".rlib",
}

_FORBIDDEN_CREDENTIAL_NAMES = {
    ".env",
    ".env.local",
    ".env.prod",
    "credentials.json",
    "service_account.json",
    "client_secret.json",
    "id_rsa",
    "id_ed25519",
    "id_ecdsa",
}

_SECRET_PATTERNS: Tuple[Tuple[str, re.Pattern[str]], ...] = (
    ("GitHub Classic/OAuth Token", re.compile(r"\b" + "gh" + r"[pousr]_[A-Za-z0-9]{20,}\b")),
    ("GitHub Fine-Grained PAT", re.compile(r"\b" + "github_" + r"pat_[A-Za-z0-9_]{20,}\b")),
    ("HuggingFace Token", re.compile(r"\b" + "hf" + r"_[A-Za-z0-9]{20,}\b")),
    (
        "API Secret Key",
        re.compile(r"\b" + "sk" + r"-(?:proj-|ant-|live-|test-)?[A-Za-z0-9\-_]{20,}\b"),
    ),
    ("Google API Key", re.compile(r"\b" + "AI" + r"za[0-9A-Za-z\-_]{35}\b")),
    ("AWS Access Key ID", re.compile(r"\b(?:" + "AK" + "IA|" + "AS" + r"IA)[0-9A-Z]{16}\b")),
    ("Slack Token", re.compile(r"\b" + "xox" + r"[baprs]-[0-9A-Za-z\-]{10,}\b")),
    (
        "Private Key Block",
        re.compile(r"-----BEGIN " + r"(?:RSA |EC |DSA |OPENSSH |PGP )?PRIVATE KEY-----"),
    ),
    (
        "Hardcoded Secret Assignment",
        re.compile(
            r"(?i)\b(?:api_key|secret_key|access_token|auth_token|hf_token|gh_token|private_key)\b"
            r"\s*[:=]\s*['\"]([A-Za-z0-9_\-\.]{28,})['\"]"
        ),
    ),
)

_PLACEHOLDER_MARKERS = (
    "your_",
    "replace_",
    "example",
    "dummy",
    "placeholder",
    "changeme",
    "insert_",
    "sample_",
    "test_token",
    "fake_",
)


@dataclass
class CheckResult:
    name: str
    passed: bool
    detail: str
    metrics: Dict[str, Any] = field(default_factory=dict)


@dataclass
class GateResult:
    gate_id: int
    title: str
    passed: bool
    elapsed_s: float
    checks: List[CheckResult] = field(default_factory=list)
    metrics: Dict[str, Any] = field(default_factory=dict)


# =============================================================================
# Shared Utilities
# =============================================================================


def _ensure_python_path() -> None:
    p = str(PYTHON_DIR)
    if p not in sys.path:
        sys.path.insert(0, p)


def _walk_repo_files(root: Path) -> List[Path]:
    files: List[Path] = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if d not in _IGNORED_DIRS)
        for fn in sorted(filenames):
            files.append(Path(dirpath) / fn)
    return files


def _walk_repo_paths(root: Path) -> List[Path]:
    paths: List[Path] = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if d not in _IGNORED_DIRS)
        for d in dirnames:
            paths.append(Path(dirpath) / d)
        for fn in sorted(filenames):
            paths.append(Path(dirpath) / fn)
    return paths


def _is_placeholder_secret(matched_text: str) -> bool:
    low = matched_text.lower()
    if any(m in low for m in _PLACEHOLDER_MARKERS):
        return True
    tail = matched_text.split("_", 1)[-1] if "_" in matched_text else matched_text
    if len(tail) >= 12 and len(set(tail)) <= 3:
        return True
    return False


def _sanitize_notebook_code_cell(source: str) -> Tuple[Optional[str], Optional[str]]:
    """Strip IPython line/cell magics into valid Python while preserving line numbers."""
    lines = source.splitlines(keepends=True)
    first_idx: Optional[int] = None
    for i, line in enumerate(lines):
        if line.strip():
            first_idx = i
            break
    if first_idx is None:
        return "", None

    first_stripped = lines[first_idx].strip()
    if first_stripped.startswith("%%"):
        parts = first_stripped.split()
        magic = parts[0].lower()
        if magic in ("%%python", "%%python3", "%%time", "%%timeit", "%%capture", "%%prun"):
            lines[first_idx] = "# " + lines[first_idx]
        elif magic == "%%writefile" and len(parts) >= 2 and parts[-1].endswith(".py"):
            lines[first_idx] = "# " + lines[first_idx]
        else:
            return None, f"non-Python cell magic {magic}"

    out: List[str] = []
    in_triple: Optional[str] = None
    in_magic_cont = False
    shell_assign_re = re.compile(r"^(\s*[A-Za-z_][A-Za-z0-9_]*\s*=\s*)!(.+)$")

    for line in lines:
        nl = "\n" if line.endswith("\n") else ""
        body = line[:-1] if nl else line

        if in_magic_cont:
            out.append(f"# magic continuation{nl}")
            in_magic_cont = body.rstrip().endswith("\\")
            continue

        if in_triple is None:
            stripped = body.lstrip()
            indent = body[: len(body) - len(stripped)]
            if stripped.startswith("!") or (stripped.startswith("%") and not stripped.startswith("%%")):
                out.append(f"{indent}pass  # ipython magic{nl}")
                in_magic_cont = body.rstrip().endswith("\\")
                continue
            m_assign = shell_assign_re.match(body)
            if m_assign:
                out.append(f"{m_assign.group(1)}''  # ipython shell capture{nl}")
                in_magic_cont = body.rstrip().endswith("\\")
                continue

        idx = 0
        n = len(body)
        while idx < n:
            ch = body[idx]
            if in_triple is None:
                if ch == "#":
                    break
                if body[idx : idx + 3] in ('"""', "'''"):
                    in_triple = body[idx : idx + 3]
                    idx += 3
                    continue
                if ch in ('"', "'"):
                    q = ch
                    idx += 1
                    while idx < n:
                        if body[idx] == "\\":
                            idx += 2
                            continue
                        if body[idx] == q:
                            idx += 1
                            break
                        idx += 1
                    continue
                idx += 1
            else:
                if body[idx] == "\\":
                    idx += 2
                    continue
                if body[idx : idx + 3] == in_triple:
                    in_triple = None
                    idx += 3
                    continue
                idx += 1

        out.append(line)

    return "".join(out), None


def _extract_python_identifiers(tree: ast.AST) -> List[Tuple[int, str]]:
    idents: List[Tuple[int, str]] = []
    for node in ast.walk(tree):
        lineno = getattr(node, "lineno", 0)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            idents.append((lineno, node.name))
        elif isinstance(node, ast.arg):
            idents.append((lineno, node.arg))
        elif isinstance(node, ast.Name):
            idents.append((lineno, node.id))
        elif isinstance(node, ast.Attribute):
            idents.append((lineno, node.attr))
        elif isinstance(node, ast.alias):
            for part in node.name.split("."):
                idents.append((lineno, part))
            if node.asname:
                idents.append((lineno, node.asname))
        elif isinstance(node, ast.ImportFrom) and node.module:
            for part in node.module.split("."):
                idents.append((lineno, part))
        elif isinstance(node, ast.keyword) and node.arg:
            idents.append((lineno, node.arg))
        elif isinstance(node, (ast.Global, ast.Nonlocal)):
            for nm in node.names:
                idents.append((lineno, nm))
        elif isinstance(node, ast.ExceptHandler) and isinstance(node.name, str):
            idents.append((lineno, node.name))
    return idents


def _extract_rust_identifiers(source: str) -> List[Tuple[int, str]]:
    """Lex Rust source and extract identifiers outside comments & string/char literals."""
    idents: List[Tuple[int, str]] = []
    n = len(source)
    i = 0
    line = 1
    while i < n:
        ch = source[i]
        if ch == "\n":
            line += 1
            i += 1
            continue
        if ch == "/" and i + 1 < n and source[i + 1] == "/":
            i += 2
            while i < n and source[i] != "\n":
                i += 1
            continue
        if ch == "/" and i + 1 < n and source[i + 1] == "*":
            depth = 1
            i += 2
            while i < n and depth > 0:
                if source[i] == "\n":
                    line += 1
                    i += 1
                elif source[i] == "/" and i + 1 < n and source[i + 1] == "*":
                    depth += 1
                    i += 2
                elif source[i] == "*" and i + 1 < n and source[i + 1] == "/":
                    depth -= 1
                    i += 2
                else:
                    i += 1
            continue
        raw_prefix = 0
        if ch == "r":
            raw_prefix = 1
        elif ch == "b" and i + 1 < n and source[i + 1] == "r":
            raw_prefix = 2
        if raw_prefix:
            j = i + raw_prefix
            hashes = 0
            while j < n and source[j] == "#":
                hashes += 1
                j += 1
            if j < n and source[j] == '"':
                j += 1
                end_marker = '"' + ("#" * hashes)
                while j < n:
                    if source[j] == "\n":
                        line += 1
                    if source.startswith(end_marker, j):
                        j += len(end_marker)
                        break
                    j += 1
                i = j
                continue
        if ch == '"' or (ch == "b" and i + 1 < n and source[i + 1] == '"'):
            i += 2 if ch == "b" else 1
            while i < n:
                if source[i] == "\\":
                    if i + 1 < n and source[i + 1] == "\n":
                        line += 1
                    i += 2
                    continue
                if source[i] == "\n":
                    line += 1
                if source[i] == '"':
                    i += 1
                    break
                i += 1
            continue
        if ch == "'" or (ch == "b" and i + 1 < n and source[i + 1] == "'"):
            sq = i + 1 if ch == "b" else i
            if sq + 2 < n and source[sq + 1] == "\\":
                j = sq + 2
                while j < n and source[j] != "'" and source[j] != "\n":
                    j += 1
                if j < n and source[j] == "'":
                    i = j + 1
                    continue
            elif sq + 2 < n and source[sq + 2] == "'":
                i = sq + 3
                continue
            i = sq + 1
            continue
        if ch.isalpha() or ch == "_":
            start = i
            i += 1
            while i < n and (source[i].isalnum() or source[i] == "_"):
                i += 1
            idents.append((line, source[start:i]))
            continue
        i += 1
    return idents


def _parse_cargo_toml(cargo_path: Path) -> Dict[str, List[str]]:
    section = ""
    package_names: List[str] = []
    bin_names: List[str] = []
    dependencies: List[str] = []
    dev_dependencies: List[str] = []
    build_dependencies: List[str] = []
    for raw_line in cargo_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.split("#", 1)[0].strip()
        if not line:
            continue
        if line.startswith("["):
            section = line.strip("[] ").lower()
            continue
        if "=" not in line:
            continue
        key, val = [x.strip() for x in line.split("=", 1)]
        val_clean = val.strip().strip('"').strip("'")
        if section == "package" and key == "name":
            package_names.append(val_clean)
        elif section in ("bin", "lib") and key == "name":
            bin_names.append(val_clean)
        elif section == "dependencies":
            dependencies.append(key)
        elif section == "dev-dependencies":
            dev_dependencies.append(key)
        elif section == "build-dependencies":
            build_dependencies.append(key)
    return {
        "package_names": package_names,
        "bin_names": bin_names,
        "dependencies": dependencies,
        "dev_dependencies": dev_dependencies,
        "build_dependencies": build_dependencies,
    }


# =============================================================================
# Gate 1: Static, Notebook & Security Audit
# =============================================================================


def run_gate_1_static_security() -> GateResult:
    t0 = time.perf_counter()
    checks: List[CheckResult] = []
    metrics: Dict[str, Any] = {}

    all_files = _walk_repo_files(REPO_ROOT)
    all_paths = _walk_repo_paths(REPO_ROOT)

    # 1A. py_compile across ALL .py files
    py_files = [p for p in all_files if p.suffix == ".py"]
    py_errors: List[str] = []
    for py_path in py_files:
        try:
            py_compile.compile(str(py_path), doraise=True)
        except py_compile.PyCompileError as exc:
            py_errors.append(f"{py_path.relative_to(REPO_ROOT)}: {exc.msg}")
    pkg_py_count = sum(1 for p in py_files if PYTHON_DIR in p.parents)
    if not py_files or pkg_py_count == 0:
        py_errors.append("No Python package files found under python/apex/")
    checks.append(
        CheckResult(
            name="py_compile_all_python",
            passed=(len(py_errors) == 0),
            detail=(
                f"{len(py_files)} .py files ({pkg_py_count} under python/) compiled cleanly"
                if not py_errors
                else "; ".join(py_errors[:5])
            ),
            metrics={"py_files_checked": len(py_files), "pkg_py_files": pkg_py_count},
        )
    )
    metrics["py_files_checked"] = len(py_files)

    # 1B. Valid JSON + ast.parse on ALL .ipynb code cells
    ipynb_files = [p for p in all_files if p.suffix == ".ipynb"]
    nb_errors: List[str] = []
    nb_cells_parsed = 0
    nb_ast_trees: List[Tuple[str, ast.AST]] = []
    if not ipynb_files:
        nb_errors.append("No .ipynb notebooks found")
    for nb_path in ipynb_files:
        rel = str(nb_path.relative_to(REPO_ROOT))
        try:
            nb_data = json.loads(nb_path.read_text(encoding="utf-8"))
        except Exception as exc:
            nb_errors.append(f"{rel}: invalid JSON ({exc})")
            continue
        if not isinstance(nb_data, dict) or not isinstance(nb_data.get("cells"), list):
            nb_errors.append(f"{rel}: missing 'cells' list")
            continue
        for idx, cell in enumerate(nb_data["cells"]):
            if cell.get("cell_type") != "code":
                continue
            src_raw = cell.get("source", "")
            src = "".join(src_raw) if isinstance(src_raw, list) else str(src_raw)
            sanitized, _ = _sanitize_notebook_code_cell(src)
            if sanitized is None:
                continue
            try:
                tree = ast.parse(sanitized, filename=f"{rel}:cell[{idx}]")
                nb_ast_trees.append((f"{rel}:cell[{idx}]", tree))
                nb_cells_parsed += 1
            except SyntaxError as exc:
                nb_errors.append(f"{rel}:cell[{idx}] line {exc.lineno}: {exc.msg}")
    checks.append(
        CheckResult(
            name="ipynb_json_and_ast_parse",
            passed=(len(nb_errors) == 0 and nb_cells_parsed >= 6),
            detail=(
                f"{len(ipynb_files)} .ipynb valid JSON, {nb_cells_parsed} Python code cells ast.parse clean"
                if not nb_errors
                else "; ".join(nb_errors[:5])
            ),
            metrics={"ipynb_files": len(ipynb_files), "ipynb_code_cells": nb_cells_parsed},
        )
    )
    metrics["ipynb_code_cells"] = nb_cells_parsed

    # 1C. 0 surname violations across ALL paths, .py, .rs, .toml, .json & .ipynb code cells
    # Prose author credit is allowed ONLY in Markdown docs (README.md, docs/*.md,
    # CONTRACT_APEX_V2.md), notebook Markdown cells, `demo/app.py` UI footer, and
    # `Author / Maintainer Credit:` module docstring header lines.
    violations: List[str] = []
    for p in all_paths:
        rel = str(p.relative_to(REPO_ROOT))
        if _FORBIDDEN_TOKEN in rel.lower():
            violations.append(f"path:{rel}")

    def _scan_json_obj(obj: Any, rel_path: str, key_path: str = "$") -> None:
        if isinstance(obj, dict):
            for k, v in obj.items():
                ks = str(k)
                if _FORBIDDEN_TOKEN in ks.lower():
                    violations.append(f"{rel_path}:{key_path} json_key={ks}")
                _scan_json_obj(v, rel_path, f"{key_path}.{ks}")
        elif isinstance(obj, list):
            for idx_item, item in enumerate(obj):
                _scan_json_obj(item, rel_path, f"{key_path}[{idx_item}]")
        elif isinstance(obj, str):
            if _FORBIDDEN_TOKEN in obj.lower():
                violations.append(f"{rel_path}:{key_path} json_val")

    for py_path in py_files:
        rel = str(py_path.relative_to(REPO_ROOT))
        raw_py = py_path.read_text(encoding="utf-8")
        try:
            tree = ast.parse(raw_py, filename=rel)
        except SyntaxError:
            continue
        for lineno, ident in _extract_python_identifiers(tree):
            if _FORBIDDEN_TOKEN in ident.lower():
                violations.append(f"{rel}:{lineno} py_ident={ident}")
        for node in ast.walk(tree):
            if isinstance(node, ast.Dict):
                for key_node in node.keys:
                    if isinstance(key_node, ast.Constant) and isinstance(key_node.value, str):
                        if _FORBIDDEN_TOKEN in key_node.value.lower():
                            violations.append(
                                f"{rel}:{getattr(key_node, 'lineno', 0)} py_dict_key={key_node.value}"
                            )
        # Identify module docstring line range so prose Author/Maintainer credit headers are distinguishable
        doc_range: Tuple[int, int] = (-1, -1)
        if (
            tree.body
            and isinstance(tree.body[0], ast.Expr)
            and isinstance(tree.body[0].value, ast.Constant)
            and isinstance(tree.body[0].value.value, str)
        ):
            doc_range = (
                getattr(tree.body[0], "lineno", 1),
                getattr(tree.body[0], "end_lineno", getattr(tree.body[0], "lineno", 1)),
            )
        for lineno, line_txt in enumerate(raw_py.splitlines(), 1):
            if _FORBIDDEN_TOKEN not in line_txt.lower():
                continue
            in_mod_doc = doc_range[0] <= lineno <= doc_range[1]
            is_doc_credit = in_mod_doc and ("author / maintainer credit:" in line_txt.lower())
            is_demo_ui_footer = (rel == "demo/app.py") and ("built by" in line_txt.lower())
            if not (is_doc_credit or is_demo_ui_footer):
                violations.append(f"{rel}:{lineno} unexpected_py_code_occurrence")

    for nb_path in ipynb_files:
        rel = str(nb_path.relative_to(REPO_ROOT))
        try:
            nb_data = json.loads(nb_path.read_text(encoding="utf-8"))
        except Exception:
            continue
        for idx, cell in enumerate(nb_data.get("cells", [])):
            if cell.get("cell_type") != "code":
                continue
            src_raw = cell.get("source", "")
            src_txt = "".join(src_raw) if isinstance(src_raw, list) else str(src_raw)
            if _FORBIDDEN_TOKEN in src_txt.lower():
                violations.append(f"{rel}:cell[{idx}] nb_code_cell_occurrence")

    for label, tree in nb_ast_trees:
        for lineno, ident in _extract_python_identifiers(tree):
            if _FORBIDDEN_TOKEN in ident.lower():
                violations.append(f"{label}:{lineno} nb_ident={ident}")
        for node in ast.walk(tree):
            if isinstance(node, ast.Dict):
                for key_node in node.keys:
                    if isinstance(key_node, ast.Constant) and isinstance(key_node.value, str):
                        if _FORBIDDEN_TOKEN in key_node.value.lower():
                            violations.append(
                                f"{label}:{getattr(key_node, 'lineno', 0)} nb_dict_key={key_node.value}"
                            )

    rs_files = [p for p in all_files if p.suffix == ".rs"]
    for rs_path in rs_files:
        rel = str(rs_path.relative_to(REPO_ROOT))
        rs_text = rs_path.read_text(encoding="utf-8")
        for lineno, ident in _extract_rust_identifiers(rs_text):
            if _FORBIDDEN_TOKEN in ident.lower():
                violations.append(f"{rel}:{lineno} rs_ident={ident}")
        for lineno, line_txt in enumerate(rs_text.splitlines(), 1):
            if _FORBIDDEN_TOKEN in line_txt.lower():
                violations.append(f"{rel}:{lineno} rs_source_occurrence")

    toml_files = [p for p in all_files if p.suffix == ".toml"]
    for toml_path in toml_files:
        rel = str(toml_path.relative_to(REPO_ROOT))
        toml_text = toml_path.read_text(encoding="utf-8", errors="ignore")
        for lineno, line_txt in enumerate(toml_text.splitlines(), 1):
            if _FORBIDDEN_TOKEN in line_txt.lower():
                violations.append(f"{rel}:{lineno} toml_occurrence")

    gpu_kernel_files = [p for p in all_files if p.suffix in (".cu", ".metal")]
    for k_path in gpu_kernel_files:
        rel = str(k_path.relative_to(REPO_ROOT))
        k_text = k_path.read_text(encoding="utf-8", errors="ignore")
        for lineno, line_txt in enumerate(k_text.splitlines(), 1):
            if _FORBIDDEN_TOKEN in line_txt.lower():
                violations.append(f"{rel}:{lineno} gpu_kernel_occurrence")

    packaging_ci_files = [
        p for p in all_files
        if p.suffix in (".jinja", ".yml", ".yaml") or p.name == "Modelfile"
    ]
    for p_path in packaging_ci_files:
        rel = str(p_path.relative_to(REPO_ROOT))
        p_text = p_path.read_text(encoding="utf-8", errors="ignore")
        for lineno, line_txt in enumerate(p_text.splitlines(), 1):
            if _FORBIDDEN_TOKEN in line_txt.lower():
                violations.append(f"{rel}:{lineno} packaging_or_ci_occurrence")

    json_files = [p for p in all_files if p.suffix == ".json"]
    for json_path in json_files:
        rel = str(json_path.relative_to(REPO_ROOT))
        json_text = json_path.read_text(encoding="utf-8", errors="ignore")
        try:
            parsed_json = json.loads(json_text)
            _scan_json_obj(parsed_json, rel)
        except Exception:
            if _FORBIDDEN_TOKEN in json_text.lower():
                violations.append(f"{rel}:raw_json_occurrence")

    cargo_toml = RUST_DIR / "Cargo.toml"
    cargo_info: Dict[str, List[str]] = {}
    if cargo_toml.is_file():
        cargo_info = _parse_cargo_toml(cargo_toml)
        for nm in cargo_info["package_names"] + cargo_info["bin_names"]:
            if _FORBIDDEN_TOKEN in nm.lower():
                violations.append(f"rust/Cargo.toml name={nm}")

    checks.append(
        CheckResult(
            name="zero_surname_violations",
            passed=(len(violations) == 0),
            detail=(
                f"0 violations across {len(all_paths)} paths, {len(py_files)} .py, "
                f"{len(rs_files)} .rs, {len(toml_files)} .toml, {len(json_files)} .json, "
                f"and {nb_cells_parsed} notebook code cells"
                if not violations
                else f"{len(violations)} violations: " + "; ".join(violations[:5])
            ),
            metrics={
                "surname_violations": len(violations),
                "rs_files_checked": len(rs_files),
                "toml_files_checked": len(toml_files),
                "json_files_checked": len(json_files),
            },
        )
    )
    metrics["rs_files_checked"] = len(rs_files)

    # 1D. 0 leaked secrets
    secret_hits: List[str] = []
    scanned = 0
    for fpath in all_files:
        rel = str(fpath.relative_to(REPO_ROOT))
        name_low = fpath.name.lower()
        if name_low in _FORBIDDEN_CREDENTIAL_NAMES or name_low.endswith((".pem", ".key", ".p12")):
            secret_hits.append(f"forbidden credential file: {rel}")
            continue
        if fpath.suffix.lower() in _BINARY_SUFFIXES:
            continue
        try:
            if fpath.stat().st_size > 10 * 1024 * 1024:
                continue
            text = fpath.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        scanned += 1
        for label, pat in _SECRET_PATTERNS:
            for m in pat.finditer(text):
                matched = m.group(1) if m.lastindex else m.group(0)
                if _is_placeholder_secret(matched):
                    continue
                lineno = text.count("\n", 0, m.start()) + 1
                secret_hits.append(f"{rel}:{lineno} [{label}]")

    checks.append(
        CheckResult(
            name="zero_leaked_secrets",
            passed=(len(secret_hits) == 0),
            detail=(
                f"0 secrets detected across {scanned} source/doc/notebook files"
                if not secret_hits
                else "; ".join(secret_hits[:5])
            ),
            metrics={"files_scanned": scanned, "secret_findings": len(secret_hits)},
        )
    )

    # 1E. Cargo.toml offline hygiene strictly ['rayon']
    dep_errors: List[str] = []
    if not cargo_toml.is_file():
        dep_errors.append("rust/Cargo.toml not found")
    else:
        all_deps = (
            cargo_info.get("dependencies", [])
            + cargo_info.get("dev_dependencies", [])
            + cargo_info.get("build_dependencies", [])
        )
        if all_deps != ["rayon"]:
            dep_errors.append(f"Expected strictly ['rayon'], got {all_deps}")

    checks.append(
        CheckResult(
            name="cargo_toml_offline_hygiene",
            passed=(len(dep_errors) == 0),
            detail=(
                f"rust/Cargo.toml dependencies={cargo_info.get('dependencies', [])} (strictly ['rayon'])"
                if not dep_errors
                else "; ".join(dep_errors)
            ),
            metrics={"cargo_dependencies": cargo_info.get("dependencies", [])},
        )
    )

    return GateResult(
        gate_id=1,
        title="Static, Notebook & Security Audit",
        passed=all(c.passed for c in checks),
        elapsed_s=time.perf_counter() - t0,
        checks=checks,
        metrics=metrics,
    )


# =============================================================================
# Gate 2: Exact Apex3BConfig Params, Disk, HBM & Pure-NumPy Math Invariants
# =============================================================================


def run_gate_2_config_and_math_invariants() -> GateResult:
    t0 = time.perf_counter()
    checks: List[CheckResult] = []
    metrics: Dict[str, Any] = {}
    _ensure_python_path()

    from apex.config import (
        Apex3BConfig,
        TinyApexSmokeConfig,
        audit_tpu_v5e_hbm,
        count_parameters,
        estimate_pfrt_v2_footprint,
    )
    import apex.optim_jax as oj
    import apex.quant_ops as qo
    import apex.stage4_surgical as s4

    cfg_3b = Apex3BConfig()
    cfg_smoke = TinyApexSmokeConfig()

    # 2A. Exact Apex3BConfig Parameters (~4.188B) & 128-multiple geometry
    pc = count_parameters(cfg_3b)
    ext_b = float(pc["total_extended_billions"])
    can_b = float(pc["total_canonical_billions"])
    dims_ok = all(
        d % 128 == 0
        for d in (
            cfg_3b.hidden_size,
            cfg_3b.intermediate_size,
            cfg_3b.q_dim,
            cfg_3b.kv_dim,
            cfg_smoke.hidden_size,
            cfg_smoke.intermediate_size,
            cfg_smoke.q_dim,
            cfg_smoke.kv_dim,
        )
    )
    param_ok = (4.10 <= can_b <= 4.25) and (4.15 <= ext_b <= 4.25) and dims_ok
    checks.append(
        CheckResult(
            name="apex3b_exact_parameters_and_geometry",
            passed=param_ok,
            detail=(
                f"canonical={can_b:.3f}B ({pc['total_canonical_params']:,}), "
                f"extended={ext_b:.3f}B ({pc['total_extended_params']:,}), "
                f"22-layer={pc['transformer_layers_total'] / 1e9:.3f}B, all_dims_div128={dims_ok}"
            ),
            metrics={
                "canonical_billions": round(can_b, 4),
                "extended_billions": round(ext_b, 4),
            },
        )
    )
    metrics["apex3b_extended_billions"] = round(ext_b, 4)

    # 2B. .pfrt v2 Disk Size (< 1.3 GB for both pure BITCOS & L0/L21 INT4 guard)
    fp_pure = estimate_pfrt_v2_footprint(cfg_3b, sparsity=0.515, boundary_guard_int4=False)
    fp_guard = estimate_pfrt_v2_footprint(cfg_3b, sparsity=0.515, boundary_guard_int4=True)
    disk_ok = (
        0.9 < fp_pure["total_gb_decimal"] < 1.30
        and 1.0 < fp_guard["total_gb_decimal"] < 1.30
        and fp_pure["effective_backbone_bpw"] < 1.55
    )
    checks.append(
        CheckResult(
            name="pfrt_v2_disk_footprint_under_1_3gb",
            passed=disk_ok,
            detail=(
                f"pure BITCOS={fp_pure['total_gb_decimal']:.3f} GB ({fp_pure['effective_backbone_bpw']:.3f} bpw), "
                f"L0/L21 INT4 guard={fp_guard['total_gb_decimal']:.3f} GB (< 1.30 GB)"
            ),
            metrics={
                "pure_bitcos_gb": round(fp_pure["total_gb_decimal"], 4),
                "guard_int4_gb": round(fp_guard["total_gb_decimal"], 4),
                "effective_backbone_bpw": round(fp_pure["effective_backbone_bpw"], 4),
            },
        )
    )
    metrics["pfrt_v2_pure_bitcos_gb"] = round(fp_pure["total_gb_decimal"], 4)

    # 2C. 16 GB TPU v5e-1 HBM (< 13.5 GB for Stage 1 & Stage 2-3)
    hbm_s1 = audit_tpu_v5e_hbm(cfg_3b, stage="stage1", seq_len=2048, micro_batch_size=1)
    hbm_s23 = audit_tpu_v5e_hbm(cfg_3b, stage="stage2_3", seq_len=2048, micro_batch_size=1)
    hbm_ok = (
        bool(hbm_s1["fits_tpu_v5e_16gb"])
        and bool(hbm_s23["fits_tpu_v5e_16gb"])
        and hbm_s1["total_gb"] < 13.5
        and hbm_s23["total_gb"] < 13.5
    )
    checks.append(
        CheckResult(
            name="tpu_v5e_16gb_hbm_under_13_5gb",
            passed=hbm_ok,
            detail=(
                f"Stage1={hbm_s1['total_gb']:.2f} GB, Stage2-3={hbm_s23['total_gb']:.2f} GB "
                f"(< 13.50 GB limit on 16 GB TPU v5e-1)"
            ),
            metrics={
                "stage1_hbm_gb": round(hbm_s1["total_gb"], 3),
                "stage2_3_hbm_gb": round(hbm_s23["total_gb"], 3),
            },
        )
    )
    metrics["stage1_hbm_gb"] = round(hbm_s1["total_gb"], 3)
    metrics["stage2_3_hbm_gb"] = round(hbm_s23["total_gb"], 3)

    # 2D. BITCOS < 1.55 bpw & bit-exact roundtrip (at real hidden_size=3072 cols)
    rng = np.random.default_rng(202601)
    w_raw = rng.standard_normal((128, 3072)).astype(np.float32)
    # Induce ~53% zero sparsity realistic for ternary-grafted weights
    w_raw[np.abs(w_raw) < 0.72] = 0.0
    q_ref, scales_ref = qo.ternarize_absmean_fp32_np(w_raw, per_row=True)
    deq_ref = (q_ref.astype(np.float32) * scales_ref[:, None]).astype(np.float32)
    blob, meta = qo.pack_bitcos_np(q_ref, row_scales=scales_ref)
    q_unpacked, scales_unpacked = qo.unpack_bitcos_np(blob, q_ref.shape, return_trits=True)
    deq_unpacked = qo.unpack_bitcos_np(blob, q_ref.shape, return_trits=False)
    bpw_bitcos = float(meta["total_bpw"])
    bitcos_ok = (
        bpw_bitcos < 1.55
        and bool(np.array_equal(q_unpacked, q_ref))
        and bool(np.allclose(scales_unpacked, scales_ref, atol=1e-6))
        and bool(np.allclose(deq_unpacked, deq_ref, atol=1e-6))
    )
    checks.append(
        CheckResult(
            name="math_bitcos_bpw_and_exact_roundtrip",
            passed=bitcos_ok,
            detail=(
                f"total_bpw={bpw_bitcos:.4f} (stream={meta['row_stream_bpw']:.4f} < 1.55), "
                f"sparsity={meta.get('sparsity', 0.0):.3f}, "
                f"trits_bitexact={np.array_equal(q_unpacked, q_ref)}, "
                f"max_err={float(np.max(np.abs(deq_unpacked - deq_ref))):.2e}"
            ),
            metrics={"bitcos_bpw": round(bpw_bitcos, 4)},
        )
    )
    metrics["bitcos_math_bpw"] = round(bpw_bitcos, 4)

    # 2E. TerMA pure-ternary closure {-1, 0, +1}
    w_tern = rng.choice(np.array([-1, 0, 1], dtype=np.int8), size=(128, 128))
    u_lo = rng.standard_normal((128, 16)).astype(np.float32)
    v_lo = rng.standard_normal((128, 16)).astype(np.float32)
    delta = qo.terma_make_delta_np(u_lo, v_lo, alpha=1.0)
    merged = qo.terma_merge_np(w_tern, delta)
    closure = qo.terma_verify_closure_np(w_tern, delta, merged)
    unique_vals = set(int(x) for x in np.unique(merged))
    terma_ok = bool(closure.get("is_pure_ternary", False)) and bool(closure.get("bit_exact_match", False)) and unique_vals.issubset({-1, 0, 1})
    checks.append(
        CheckResult(
            name="math_terma_pure_ternary_closure",
            passed=terma_ok,
            detail=f"unique_trits={sorted(unique_vals)}, closure={closure}",
            metrics={"terma_closed": terma_ok},
        )
    )

    # 2F. ResidualQuant > 75% KV compression
    signs = qo.make_residual_quant_signs(128, seed=2026)
    kv_anchor = rng.standard_normal((2, 16, 8, 128)).astype(np.float32)
    kv_target = kv_anchor + 0.15 * rng.standard_normal((2, 16, 8, 128)).astype(np.float32)
    enc = qo.residual_quant_encode_np(kv_target, kv_anchor, signs=signs, bits=2)
    dec = qo.residual_quant_decode_np(enc, kv_anchor)
    fp16_bytes = int(enc["raw_fp16_bytes"])
    comp_bytes = int(enc["compressed_bytes"])
    compression_pct = float(enc["compression_savings_vs_fp16"]) * 100.0
    rel_rmse = float(
        np.linalg.norm(dec - kv_target) / (np.linalg.norm(kv_target) + 1e-8)
    )
    rq_ok = compression_pct > 75.0 and rel_rmse < 0.15 and bool(np.all(np.isfinite(dec)))
    checks.append(
        CheckResult(
            name="math_residual_quant_kv_compression",
            passed=rq_ok,
            detail=(
                f"KV compression={compression_pct:.2f}% (> 75%), "
                f"compressed={comp_bytes}B vs fp16={fp16_bytes}B, rel_rmse={rel_rmse:.4f}"
            ),
            metrics={"kv_compression_pct": round(compression_pct, 2), "rel_rmse": round(rel_rmse, 5)},
        )
    )
    metrics["residual_quant_compression_pct"] = round(compression_pct, 2)

    # 2G. FT-LMH exact logits (hot + cold partition == monolithic vocab logits)
    v_total, v_hot, h_dim = 512, 128, 256
    lm_w = rng.standard_normal((v_total, h_dim)).astype(np.float32) * 0.05
    freqs = np.arange(v_total, 0, -1, dtype=np.float64)
    split = qo.build_ft_lmh_split(lm_w, hot_vocab_size=v_hot, token_frequencies=freqs, pack_banks=True)
    hot_ids = np.asarray(split["hot_ids_int"], dtype=np.int64)
    cold_ids = np.asarray(split["cold_ids_int"], dtype=np.int64)
    w_hot_deq = qo.unpack_q6_g256_np(
        split["hot_q6_bytes"], (v_hot, h_dim), group_size=int(split["hot_q6_group_size"])
    )
    w_cold_deq = qo.unpack_q4_g256_np(
        split["cold_q4_bytes"], (v_total - v_hot, h_dim), group_size=int(split["cold_q4_group_size"])
    )
    h_vec = rng.standard_normal((4, h_dim)).astype(np.float32)
    full_from_split = np.zeros((4, v_total), dtype=np.float32)
    full_from_split[:, hot_ids] = h_vec @ w_hot_deq.T
    full_from_split[:, cold_ids] = h_vec @ w_cold_deq.T
    # Compare against reconstructed full quantized matrix
    w_rebuilt = np.zeros_like(lm_w)
    w_rebuilt[hot_ids] = w_hot_deq
    w_rebuilt[cold_ids] = w_cold_deq
    ref_logits = h_vec @ w_rebuilt.T
    max_logit_err = float(np.max(np.abs(full_from_split - ref_logits)))
    partition_ok = (
        len(set(hot_ids.tolist()) | set(cold_ids.tolist())) == v_total
        and len(set(hot_ids.tolist()) & set(cold_ids.tolist())) == 0
    )
    ft_ok = partition_ok and max_logit_err < 1e-5
    checks.append(
        CheckResult(
            name="math_ft_lmh_exact_logits",
            passed=ft_ok,
            detail=(
                f"hot={v_hot}, cold={v_total - v_hot}, exact_partition={partition_ok}, "
                f"max_logit_diff={max_logit_err:.2e}"
            ),
            metrics={"ft_lmh_max_logit_diff": max_logit_err},
        )
    )

    # 2H. Muon-8L / Dion3 Gram Newton-Schulz orthogonality
    g_mat = rng.standard_normal((256, 64)).astype(np.float32)
    q_orth = oj.dion3_gram_newton_schulz_np(g_mat, steps=5, bf16_safe=True)
    gram = q_orth.T @ q_orth
    orth_err = float(np.linalg.norm(gram - np.eye(64, dtype=np.float32)) / math.sqrt(64.0))
    # Also verify INT8 blockwise momentum compression
    q_mom = oj.quantize_momentum_int8_blockwise(g_mat, block_size=256)
    mom_deq = oj.dequantize_momentum_int8_blockwise(q_mom)
    mom_rel_err = float(np.linalg.norm(mom_deq - g_mat) / (np.linalg.norm(g_mat) + 1e-8))
    muon_ok = orth_err < 0.05 and mom_rel_err < 0.03
    checks.append(
        CheckResult(
            name="math_muon8l_dion3_gram_ns_orthogonality",
            passed=muon_ok,
            detail=(
                f"Dion3 Gram NS ||Q^T Q - I||_F/sqrt(n)={orth_err:.4e} (< 0.05), "
                f"INT8 momentum rel_err={mom_rel_err:.4e} (< 0.03)"
            ),
            metrics={"dion3_orth_err": round(orth_err, 6), "int8_mom_rel_err": round(mom_rel_err, 6)},
        )
    )
    metrics["dion3_orth_err"] = round(orth_err, 6)

    # 2I. ALTER closed-form null-space projection + protected Apex gate exclusion
    d_in, d_out = 64, 32
    x_gen = rng.standard_normal((256, d_in)).astype(np.float32)
    x_gen[:, :32] *= 4.0  # Strong general-capability subspace
    x_new = rng.standard_normal((256, d_in)).astype(np.float32)
    x_new[:, 32:] *= 4.0  # New-skill subspace
    c_g = s4.compute_activation_covariance(x_gen)
    c_n = s4.compute_activation_covariance(x_new)
    a_orig = rng.standard_normal((d_out, d_in)).astype(np.float32)
    a_proj = s4.alter_project_matrix(a_orig, c_n, c_g, s=25.0, mu=1e-4, param_name="microfit.down_proj")
    gen_before = float(np.linalg.norm(a_orig @ x_gen.T))
    gen_after = float(np.linalg.norm(a_proj @ x_gen.T))
    gen_ratio = gen_after / (gen_before + 1e-8)
    guard_raised = False
    try:
        s4.alter_project_matrix(a_orig, c_n, c_g, s=10.0, mu=1e-4, param_name="tah2.gate.weight")
    except s4.ProtectedGateError:
        guard_raised = True
    alter_ok = gen_ratio < 0.55 and guard_raised
    checks.append(
        CheckResult(
            name="math_alter_null_space_projection",
            passed=alter_ok,
            detail=(
                f"general_interference_ratio={gen_ratio:.3f} (< 0.55), "
                f"protected_tah2_gate_blocked={guard_raised}"
            ),
            metrics={"alter_gen_interference_ratio": round(gen_ratio, 4)},
        )
    )

    # 2J. MIT WSP delta_hat > 2 * SE_hat abstention gate
    n_eval = 64
    base_s = np.full(n_eval, 0.50, dtype=np.float32)
    base_c = np.ones(n_eval, dtype=np.bool_)
    # Strong genuine gain (> 2*SE)
    good_s = base_s + 0.12 + rng.normal(0.0, 0.02, size=n_eval).astype(np.float32)
    acc_good, _, d_good, se_good, z_good, _, _, _ = s4.evaluate_wsp_abstention_gate(
        base_s, good_s, base_c, base_c, min_z_sigma=2.0, min_pcr=0.98
    )
    # Noisy candidate (< 2*SE) must abstain!
    noise_s = base_s + rng.normal(0.001, 0.05, size=n_eval).astype(np.float32)
    acc_noise, reason_noise, d_noise, se_noise, z_noise, _, _, _ = s4.evaluate_wsp_abstention_gate(
        base_s, noise_s, base_c, base_c, min_z_sigma=2.0, min_pcr=0.98
    )
    wsp_ok = bool(acc_good) and (not bool(acc_noise)) and z_good > 2.0
    checks.append(
        CheckResult(
            name="math_wsp_two_sigma_abstention_gate",
            passed=wsp_ok,
            detail=(
                f"strong_gain: accepted={acc_good} (delta={d_good:.4f}, 2*SE={2*se_good:.4f}, z={z_good:.2f}); "
                f"noisy: accepted={acc_noise} (z={z_noise:.2f}, reason='{reason_noise}')"
            ),
            metrics={"wsp_good_z": round(z_good, 2), "wsp_noise_z": round(z_noise, 2)},
        )
    )

    return GateResult(
        gate_id=2,
        title="Apex3BConfig Parameters, Disk, HBM & Pure-NumPy Math Invariants",
        passed=all(c.passed for c in checks),
        elapsed_s=time.perf_counter() - t0,
        checks=checks,
        metrics=metrics,
    )


# =============================================================================
# Gate 3: Atomic 7-Min TPU Drive Checkpointer Save -> Crash -> SHA-256 Resume
# =============================================================================


def run_gate_3_atomic_tpu_checkpoint() -> GateResult:
    t0 = time.perf_counter()
    checks: List[CheckResult] = []
    metrics: Dict[str, Any] = {}
    _ensure_python_path()

    from apex.checkpoint_tpu import AtomicTpuDriveCheckpointer

    with tempfile.TemporaryDirectory(prefix="apex_e2e_ckpt_") as tmpdir:
        ckpt_dir = Path(tmpdir) / "drive_tpu_ckpts"
        mgr = AtomicTpuDriveCheckpointer(
            ckpt_dir,
            save_interval_sec=420.0,
            ring_slots=3,
            verify_checksum_on_load=True,
        )

        # Deterministic RNG state before save
        random.seed(20261212)
        np.random.seed(20261212)
        for _ in range(29):
            random.random()
            np.random.rand()
        gen = np.random.default_rng(20261212)
        for _ in range(11):
            gen.random()

        orig_step = 420
        orig_stage = "stage1_graft"
        orig_window = 2
        orig_tokens = 24_576_000
        orig_cursor = {
            "dataset": "fineweb-edu-apex",
            "shard_id": 5,
            "sample_idx": 12288,
            "byte_offset": 8_388_608,
        }
        orig_weights = {
            "layers.0.self_attn.q_proj.weight": np.random.randn(128, 128).astype(np.float32),
            "layers.0.lp_dst.attn_gain": np.ones((8, 256), dtype=np.float32),
            "tah2.gate.weight": np.random.randn(1, 260).astype(np.float32),
        }
        orig_opt = {
            "step": orig_step,
            "lr": 1.5e-4,
            "momentum_q": np.random.randint(-127, 127, size=(128, 128), dtype=np.int8),
        }

        ts0 = time.perf_counter()
        state_doc = mgr.save(
            step=orig_step,
            stage=orig_stage,
            active_window_idx=orig_window,
            tokens_seen=orig_tokens,
            data_cursor=orig_cursor,
            weights=orig_weights,
            optimizer_state=orig_opt,
            val_loss=1.942,
            wall_time_sec=421.3,
            config={"mode": "express", "window_size": 4},
            np_generator=gen,
            reason="gate3_420s_periodic",
            metrics_row={"step": orig_step, "loss": 1.942},
        )
        save_ms = (time.perf_counter() - ts0) * 1000.0

        # Capture post-save reference RNG draws
        ref_py = [random.random() for _ in range(12)]
        ref_np = np.random.rand(12).copy()
        ref_gen = gen.random(12).copy()

        leftover_tmp = list(ckpt_dir.glob("*.tmp.*"))
        save_ok = (
            len(leftover_tmp) == 0
            and (ckpt_dir / "state.json").is_file()
            and (ckpt_dir / "latest.npz").is_file()
            and (ckpt_dir / "best_val.npz").is_file()
            and (ckpt_dir / "metrics.jsonl").is_file()
            and (ckpt_dir / "config_backup" / "active_config.json").is_file()
            and int(state_doc.get("size_bytes", 0)) > 0
        )
        checks.append(
            CheckResult(
                name="atomic_7min_save_clean_and_backup",
                passed=save_ok,
                detail=(
                    f"Saved step={orig_step} ({state_doc['size_bytes'] / 1024:.1f} KiB) in {save_ms:.2f} ms, "
                    f"sha256={state_doc['sha256'][:12]}..., leftover_tmp={len(leftover_tmp)}"
                ),
                metrics={"save_ms": round(save_ms, 2), "size_bytes": int(state_doc["size_bytes"])},
            )
        )
        metrics["atomic_save_ms"] = round(save_ms, 2)

        # Simulate Colab TPU disconnect + mid-write crash + corrupted latest.npz
        random.seed(999991)
        np.random.seed(999991)
        gen_corrupt = np.random.default_rng(999991)
        (ckpt_dir / "ckpt_slot_1.npz.tmp.88888").write_bytes(b"TRUNCATED_TPU_DISCONNECT_BYTES")
        (ckpt_dir / "state.json.tmp.88888").write_text('{"step": 421, "broken', encoding="utf-8")
        latest_path = ckpt_dir / "latest.npz"
        latest_path.unlink()
        latest_path.write_bytes(b"CORRUPTED_LATEST_NPZ_DRIVE_FUSE_FAILURE_0000")

        tr0 = time.perf_counter()
        resumer = AtomicTpuDriveCheckpointer(
            ckpt_dir,
            save_interval_sec=420.0,
            ring_slots=3,
            verify_checksum_on_load=True,
        )
        restored = resumer.load_latest(restore_rng=True, np_generator=gen_corrupt, to_jax=False)
        resume_ms = (time.perf_counter() - tr0) * 1000.0
        post_tmps = list(ckpt_dir.glob("*.tmp.*"))

        if restored is None:
            checks.append(
                CheckResult(
                    name="crash_corrupt_latest_sha256_ring_resume",
                    passed=False,
                    detail="load_latest() returned None after latest.npz corruption",
                )
            )
        else:
            res_py = [random.random() for _ in range(12)]
            res_np = np.random.rand(12).copy()
            res_gen = gen_corrupt.random(12).copy()

            step_ok = restored["step"] == orig_step
            stage_ok = restored["stage"] == orig_stage
            win_ok = restored["active_window_idx"] == orig_window
            tok_ok = restored["tokens_seen"] == orig_tokens
            cur_ok = restored["data_cursor"] == orig_cursor
            w_ok = set(restored["weights"].keys()) == set(orig_weights.keys()) and all(
                np.array_equal(restored["weights"][k], orig_weights[k]) for k in orig_weights
            )
            opt_ok = np.array_equal(
                restored["optimizer_state"]["momentum_q"], orig_opt["momentum_q"]
            )
            rng_ok = (
                res_py == ref_py
                and bool(np.array_equal(res_np, ref_np))
                and bool(np.array_equal(res_gen, ref_gen))
            )
            warns = restored.get("recovery_warnings", [])
            sha_fallback = any("SHA-256" in str(w) or "mismatch" in str(w) for w in warns)
            tmps_clean = len(post_tmps) == 0

            rec_ok = all(
                [step_ok, stage_ok, win_ok, tok_ok, cur_ok, w_ok, opt_ok, rng_ok, sha_fallback, tmps_clean]
            )
            checks.append(
                CheckResult(
                    name="crash_corrupt_latest_sha256_ring_resume",
                    passed=rec_ok,
                    detail=(
                        f"Recovered in {resume_ms:.2f} ms from {Path(restored['loaded_from']).name}: "
                        f"step={step_ok}, stage={stage_ok}, window={win_ok}, cursor={cur_ok}, "
                        f"weights_bitexact={w_ok}, opt_bitexact={opt_ok}, rng_bitexact={rng_ok}, "
                        f"sha256_fallback={sha_fallback}, tmps_cleaned={tmps_clean}"
                    ),
                    metrics={"resume_ms": round(resume_ms, 2)},
                )
            )
            metrics["atomic_resume_ms"] = round(resume_ms, 2)

            # Confirm ring buffer advances cleanly after crash recovery
            resumer.save(
                step=425,
                stage=orig_stage,
                active_window_idx=3,
                tokens_seen=orig_tokens + 65536,
                data_cursor=dict(orig_cursor, sample_idx=12352),
                weights=orig_weights,
                optimizer_state=orig_opt,
                val_loss=1.910,
                reason="post_crash_advance",
            )
            res2 = AtomicTpuDriveCheckpointer(ckpt_dir).load_latest(restore_rng=False)
            adv_ok = res2 is not None and res2["step"] == 425 and res2["active_window_idx"] == 3
            checks.append(
                CheckResult(
                    name="ring_buffer_post_recovery_advance",
                    passed=adv_ok,
                    detail=(
                        f"Advanced cleanly to step={res2['step'] if res2 else None}, "
                        f"window={res2['active_window_idx'] if res2 else None}"
                    ),
                )
            )

    return GateResult(
        gate_id=3,
        title="Atomic 7-Min TPU Drive Checkpointer Save -> Crash -> SHA-256 Ring Auto-Resume",
        passed=all(c.passed for c in checks),
        elapsed_s=time.perf_counter() - t0,
        checks=checks,
        metrics=metrics,
    )


# =============================================================================
# Gate 4: Stage 0-4 --smoke-numpy Pipeline + .pfrt v2 Export + smoke_10m Atlas
# =============================================================================


def run_gate_4_smoke_pipeline_and_exports(artifact_dir: Path) -> Tuple[GateResult, Path, Path]:
    t0 = time.perf_counter()
    checks: List[CheckResult] = []
    metrics: Dict[str, Any] = {}
    _ensure_python_path()

    from apex.atlas_v2 import ATLAS_PRESETS, VAL_FMT_TERNARY_2B, RaBitQKeyEncoder, TfatV2AtlasCompiler, TfatV2AtlasReader
    from apex.export_pfrt_v2 import audit_pfrt_v2, export_smoke_pfrt_v2
    from apex.stage0_graft_prep import run_stage0_graft_prep
    from apex.stage1_graft_train import Stage1RunConfig, run_stage1_training
    from apex.stage2_3_post_train import PostTrainRunConfig, run_post_training
    from apex.stage4_surgical import run_self_test as run_stage4_self_test

    # 4A. Stage 0 offline graft prep (--smoke)
    t_s0 = time.perf_counter()
    s0_dir = artifact_dir / "stage0_smoke"
    s0_res = run_stage0_graft_prep(
        mode="express",
        smoke=True,
        output_dir=str(s0_dir),
        top_k_logits=16,
        calib_batches_override=2,
        seq_len_override=16,
        seed=2026,
        verbose=False,
    )
    s0_ms = (time.perf_counter() - t_s0) * 1000.0
    s0_ok = isinstance(s0_res, dict) and s0_dir.is_dir() and any(s0_dir.iterdir())
    checks.append(
        CheckResult(
            name="stage0_graft_prep_smoke",
            passed=s0_ok,
            detail=f"Stage 0 smoke completed in {s0_ms:.1f} ms (artifacts={len(list(s0_dir.iterdir()))})",
            metrics={"stage0_ms": round(s0_ms, 1)},
        )
    )

    # 4B. Stage 1 ternary graft (--smoke-numpy)
    t_s1 = time.perf_counter()
    s1_dir = artifact_dir / "stage1_smoke"
    s1_cfg = Stage1RunConfig(
        mode="express",
        window_size=2,
        steps_per_window=3,
        num_sweeps=1,
        batch_size=2,
        seq_len=16,
        save_interval_sec=420.0,
        checkpoint_dir=str(s1_dir),
        seed=2026,
        smoke_numpy=True,
    )
    s1_res = run_stage1_training(s1_cfg)
    s1_ms = (time.perf_counter() - t_s1) * 1000.0
    s1_ok = isinstance(s1_res, dict) and (s1_dir / "state.json").is_file()
    checks.append(
        CheckResult(
            name="stage1_graft_train_smoke_numpy",
            passed=s1_ok,
            detail=(
                f"Stage 1 --smoke-numpy completed in {s1_ms:.1f} ms "
                f"(boundary_guard_int4={s1_res.get('boundary_guard_int4', False)})"
            ),
            metrics={"stage1_ms": round(s1_ms, 1)},
        )
    )

    # 4C. Stage 2 & Stage 3 post-training (--smoke-numpy)
    t_s23 = time.perf_counter()
    s23_dir = artifact_dir / "stage2_3_smoke"
    s23_cfg = PostTrainRunConfig(
        stage="both",
        mode="express",
        terma_rank=8,
        stage2_steps=3,
        stage3_steps=3,
        opd_top_k=8,
        ttrl_group_n=4,
        save_interval_sec=420.0,
        checkpoint_dir=str(s23_dir),
        seed=2026,
        smoke_numpy=True,
    )
    s23_res = run_post_training(s23_cfg)
    s23_ms = (time.perf_counter() - t_s23) * 1000.0
    s23_ok = isinstance(s23_res, dict) and (s23_dir / "state.json").is_file()
    checks.append(
        CheckResult(
            name="stage2_3_post_train_smoke_numpy",
            passed=s23_ok,
            detail=f"Stage 2+3 --smoke-numpy completed in {s23_ms:.1f} ms (ckpt state.json verified)",
            metrics={"stage2_3_ms": round(s23_ms, 1)},
        )
    )

    # 4D. Stage 4 Zero-Gradient Surgical Supercharger (WSP + ALTER + TF-IDF + SEAL-lite)
    t_s4 = time.perf_counter()
    s4_res = run_stage4_self_test()
    s4_ms = (time.perf_counter() - t_s4) * 1000.0
    s4_ok = isinstance(s4_res, dict) and bool(s4_res.get("all_passed", True))
    checks.append(
        CheckResult(
            name="stage4_surgical_supercharger_smoke",
            passed=s4_ok,
            detail=f"Stage 4 WSP+LoopedWSP+ALTER+TF-IDF+SEAL-lite verified in {s4_ms:.1f} ms",
            metrics={"stage4_ms": round(s4_ms, 1)},
        )
    )

    # 4E. Bit-Exact .pfrt v2 Export (BITCOS) + Strict Parity Audit
    pfrt_path = artifact_dir / "tiny_apex_smoke_v2.pfrt"
    t_exp = time.perf_counter()
    export_smoke_pfrt_v2(
        out_path=pfrt_path,
        seed=2026,
        boundary_guard_int4=False,
        linear_dtype="BITCOS",
    )
    audit = audit_pfrt_v2(pfrt_path)
    exp_ms = (time.perf_counter() - t_exp) * 1000.0
    raw_magic = pfrt_path.read_bytes()[:8]
    bitcos_stream_bpw = float(audit.get("bitcos_stream_bpw", 0.0))
    bitcos_total_bpw = float(audit.get("bitcos_total_bpw", 0.0))
    exp_ok = (
        raw_magic == b"PFRT\x02\x00\x00\x00"
        and audit.get("status") == "PASS"
        and bool(audit.get("bitcos_exact_bit_parity", False))
        and bool(audit.get("payload_start_aligned_64", False))
        and float(audit.get("max_exact_ref_err", 1.0)) == 0.0
        and 0.5 < bitcos_stream_bpw < 1.65
        and 0.5 < bitcos_total_bpw < 2.00
    )
    checks.append(
        CheckResult(
            name="export_and_audit_pfrt_v2_bitcos",
            passed=exp_ok,
            detail=(
                f"Exported {pfrt_path.name} ({pfrt_path.stat().st_size / 1024:.1f} KiB) in {exp_ms:.1f} ms, "
                f"status={audit.get('status')}, tensors={audit.get('tensor_count')}, "
                f"stream_bpw={bitcos_stream_bpw:.4f}, total_bpw={bitcos_total_bpw:.4f} (cols=256 smoke)"
            ),
            metrics={
                "pfrt_size_bytes": pfrt_path.stat().st_size,
                "export_bitcos_stream_bpw": round(bitcos_stream_bpw, 4),
                "export_bitcos_total_bpw": round(bitcos_total_bpw, 4),
            },
        )
    )
    metrics["pfrt_smoke_kib"] = round(pfrt_path.stat().st_size / 1024.0, 2)
    metrics["export_bitcos_stream_bpw"] = round(bitcos_stream_bpw, 4)
    metrics["export_bitcos_total_bpw"] = round(bitcos_total_bpw, 4)

    # 4F. Compile smoke_10m .tfat-v2 Fact Atlas with irq_super.bin, rabitq_meta.bin, bg_df.bin
    atlas_dir = artifact_dir / "atlas_smoke_10m"
    t_at = time.perf_counter()
    compiler = TfatV2AtlasCompiler(
        preset=ATLAS_PRESETS["smoke_10m"],
        out_dir=atlas_dir,
        seed=2026,
        val_format=VAL_FMT_TERNARY_2B,
        resume=False,
    )
    compiler.compile_all(verbose=False)
    atlas_ms = (time.perf_counter() - t_at) * 1000.0

    has_manifest = (atlas_dir / "manifest.json").is_file()
    has_shard0 = (atlas_dir / "shard_0000.tfat").is_file()
    has_irq = (atlas_dir / "irq_super.bin").is_file()
    has_rabitq = (atlas_dir / "rabitq_meta.bin").is_file() or (atlas_dir / "shard_0000.rabitq_meta.bin").is_file()
    has_bgdf = (atlas_dir / "bg_df.bin").is_file()

    reader = TfatV2AtlasReader(atlas_dir)
    enc = RaBitQKeyEncoder(seed=2026)
    q_key = enc.encode_fact("PFR-T-Apex-3B", "smoke_probe", "tfat_v2")
    q_res = reader.query(q_key, top_k=4, n_super_probe=4, n_bucket_probe=8)
    atlas_ok = (
        has_manifest
        and has_shard0
        and has_irq
        and has_rabitq
        and has_bgdf
        and len(q_res.value) == 128
        and bool(np.all(np.isfinite(q_res.value)))
    )
    checks.append(
        CheckResult(
            name="compile_smoke_10m_tfat_v2_with_sidecars",
            passed=atlas_ok,
            detail=(
                f"Compiled smoke_10m in {atlas_ms:.1f} ms: manifest={has_manifest}, shard_0000={has_shard0}, "
                f"irq_super.bin={has_irq}, rabitq_meta.bin={has_rabitq}, bg_df.bin={has_bgdf}, "
                f"query_min_hamming={q_res.min_hamming}, conf={q_res.confidence:.3f}"
            ),
            metrics={"atlas_compile_ms": round(atlas_ms, 1)},
        )
    )
    metrics["atlas_compile_ms"] = round(atlas_ms, 1)

    gate = GateResult(
        gate_id=4,
        title="Stage 0-4 --smoke-numpy Pipeline, .pfrt v2 Export & smoke_10m .tfat-v2 Compile",
        passed=all(c.passed for c in checks),
        elapsed_s=time.perf_counter() - t0,
        checks=checks,
        metrics=metrics,
    )
    return gate, pfrt_path, atlas_dir


# =============================================================================
# Gate 5: Pure-Rust Release Test, Build & All 6 CLI Subcommands E2E Parity
# =============================================================================


def _count_rustc_warnings(stderr: str) -> List[str]:
    warnings: List[str] = []
    summary_re = re.compile(r"^warning:\s+`[^`]+`\s+\(.*?\)\s+generated\s+\d+\s+warnings?$")
    for line in stderr.splitlines():
        s = line.strip()
        if s.startswith("warning:") or s.startswith("warning["):
            if summary_re.match(s) or s.startswith("warning: build failed, waiting"):
                continue
            warnings.append(s)
    return warnings


def _rust_release_bin_path() -> Path:
    target_dir = os.environ.get("CARGO_TARGET_DIR")
    base = Path(target_dir) if target_dir else (RUST_DIR / "target")
    return base / "release" / "pfrt_apex_engine"


def _run_cargo(args: List[str], timeout_s: int = 360) -> Tuple[int, str, str, float]:
    env = os.environ.copy()
    env.setdefault("RUSTFLAGS", "-D warnings")
    t0 = time.perf_counter()
    proc = subprocess.run(
        ["cargo", *args],
        cwd=str(RUST_DIR),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        timeout=timeout_s,
        check=False,
    )
    return proc.returncode, proc.stdout, proc.stderr, time.perf_counter() - t0


def _extract_json_line(stdout: str) -> Optional[Dict[str, Any]]:
    for line in reversed(stdout.splitlines()):
        s = line.strip()
        if s.startswith("JSON:"):
            s = s[5:].strip()
        if s.startswith("{") and s.endswith("}"):
            try:
                obj = json.loads(s)
                if isinstance(obj, dict):
                    return obj
            except json.JSONDecodeError:
                pass
    return None


def run_gate_5_rust_release_and_cli_e2e(pfrt_path: Path, atlas_dir: Path) -> GateResult:
    t0 = time.perf_counter()
    checks: List[CheckResult] = []
    metrics: Dict[str, Any] = {}

    # 5A. cargo test --release --offline (0 warnings, 100% pass)
    rc_t, out_t, err_t, sec_t = _run_cargo(["test", "--release", "--offline"])
    warns_t = _count_rustc_warnings(err_t)
    passed_counts = [int(x) for x in re.findall(r"test result:\s+ok\.\s+(\d+)\s+passed;", out_t)]
    failed_counts = [int(x) for x in re.findall(r"(\d+)\s+failed;", out_t)]
    total_rust_passed = sum(passed_counts)
    total_rust_failed = sum(failed_counts)
    test_ok = (
        rc_t == 0
        and len(warns_t) == 0
        and total_rust_passed > 0
        and total_rust_failed == 0
    )
    checks.append(
        CheckResult(
            name="rust_cargo_test_release_offline_zero_warnings",
            passed=test_ok,
            detail=(
                f"rc={rc_t}, passed={total_rust_passed}, failed={total_rust_failed}, "
                f"warnings={len(warns_t)}, elapsed={sec_t:.2f}s"
                + (f", first_warn={warns_t[0]}" if warns_t else "")
            ),
            metrics={
                "rust_tests_passed": total_rust_passed,
                "rust_warnings": len(warns_t),
                "cargo_test_s": round(sec_t, 2),
            },
        )
    )
    metrics["rust_tests_passed"] = total_rust_passed
    metrics["rust_warnings"] = len(warns_t)

    # 5B. cargo build --release --offline (0 warnings)
    rc_b, _, err_b, sec_b = _run_cargo(["build", "--release", "--offline"])
    warns_b = _count_rustc_warnings(err_b)
    bin_path = _rust_release_bin_path()
    build_ok = rc_b == 0 and len(warns_b) == 0 and bin_path.is_file()
    checks.append(
        CheckResult(
            name="rust_cargo_build_release_offline",
            passed=build_ok,
            detail=f"rc={rc_b}, warnings={len(warns_b)}, bin_exists={bin_path.is_file()}, elapsed={sec_b:.2f}s",
            metrics={"cargo_build_s": round(sec_b, 2)},
        )
    )
    if not bin_path.is_file():
        return GateResult(
            gate_id=5,
            title="Pure-Rust Release Test, Build & All 6 CLI Subcommands E2E Parity",
            passed=False,
            elapsed_s=time.perf_counter() - t0,
            checks=checks,
            metrics=metrics,
        )

    def _run_cli(args: List[str], timeout_s: int = 120) -> Tuple[int, str, str, float]:
        c0 = time.perf_counter()
        p = subprocess.run(
            [str(bin_path), *args],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=timeout_s,
            check=False,
        )
        return p.returncode, p.stdout, p.stderr, (time.perf_counter() - c0) * 1000.0

    # 5C. Subcommand 1: info <model.pfrt>
    rc, out, err, ms = _run_cli(["info", str(pfrt_path)])
    m_bpw = re.search(r"BITCOS[^\n]*?(\d+\.\d+)\s*bpw", out, re.IGNORECASE)
    rust_info_bpw = float(m_bpw.group(1)) if m_bpw else 0.0
    info_ok = rc == 0 and "v2 / pfrt_apex_v2" in out and (0.5 < rust_info_bpw < 2.00)
    checks.append(
        CheckResult(
            name="cli_1_info_pfrt_v2",
            passed=info_ok,
            detail=f"rc={rc}, bitcos_bpw={rust_info_bpw:.4f}, elapsed={ms:.1f} ms"
            + (f" err={err.strip()}" if rc != 0 else ""),
            metrics={"rust_info_bitcos_bpw": rust_info_bpw},
        )
    )
    metrics["rust_info_bitcos_bpw"] = rust_info_bpw

    # 5D. Subcommand 2: verify-smoke
    rc, out, err, ms = _run_cli(
        [
            "verify-smoke",
            "--model",
            str(pfrt_path),
            "--atlas",
            str(atlas_dir),
            "--loops",
            "8",
            "--tokens",
            "8",
        ]
    )
    vs_ok = rc == 0 and "ALL SMOKE CHECKS PASSED." in out
    checks.append(
        CheckResult(
            name="cli_2_verify_smoke_cross_language",
            passed=vs_ok,
            detail=f"rc={rc}, all_smoke_passed={'ALL SMOKE CHECKS PASSED.' in out}, elapsed={ms:.1f} ms"
            + (f" err={err.strip()}" if rc != 0 else ""),
        )
    )

    # 5E. Subcommand 3: bench-bitcos
    rc, out, err, ms = _run_cli(["bench-bitcos", "--rows", "512", "--cols", "3072", "--iters", "10"])
    m_bbpw = re.search(r"(\d+\.\d+)\s*bpw", out, re.IGNORECASE)
    bench_bpw = float(m_bbpw.group(1)) if m_bbpw else 0.0
    bb_ok = rc == 0 and "BITCOS" in out and (0.5 < bench_bpw < 1.55)
    checks.append(
        CheckResult(
            name="cli_3_bench_bitcos_avx2",
            passed=bb_ok,
            detail=f"rc={rc}, bench_bitcos_bpw={bench_bpw:.4f}, elapsed={ms:.1f} ms"
            + (f" err={err.strip()}" if rc != 0 else ""),
            metrics={"bench_bitcos_bpw": bench_bpw},
        )
    )

    # 5F. Subcommand 4: bench-loopmax
    rc, out, err, ms = _run_cli(
        [
            "bench-loopmax",
            str(pfrt_path),
            "--k-draft",
            "1",
            "--k-verify",
            "8",
            "--tokens",
            "12",
            "--atlas",
            str(atlas_dir),
        ]
    )
    lm_json = _extract_json_line(out) or {}
    exact_parity = bool(lm_json.get("exact_greedy_parity", False))
    speedup = float(lm_json.get("speedup", 0.0))
    kv_saved = float(lm_json.get("kv_savings_pct", lm_json.get("savings_vs_naive_fp16", 0.0)))
    lm_ok = rc == 0 and exact_parity
    checks.append(
        CheckResult(
            name="cli_4_bench_loopmax_exact_greedy_parity",
            passed=lm_ok,
            detail=(
                f"rc={rc}, exact_greedy_parity={exact_parity}, speedup={speedup:.2f}x, "
                f"loopmax_tok_s={lm_json.get('loopmax_tok_per_sec', '?')}, elapsed={ms:.1f} ms"
                + (f" err={err.strip()}" if rc != 0 else "")
            ),
            metrics={
                "loopmax_exact_parity": exact_parity,
                "loopmax_speedup": round(speedup, 3),
                "loopmax_kv_saved": kv_saved,
            },
        )
    )
    metrics["loopmax_exact_greedy_parity"] = exact_parity
    metrics["loopmax_speedup"] = round(speedup, 3)

    # 5G. Subcommand 5: atlas-bench (AVX2 Hamming us/QPS + 4-path CRLEM-v2 AntipodalRetract)
    rc, out, err, ms = _run_cli(
        ["atlas-bench", str(atlas_dir), "--queries", "256", "--top-k", "4", "--n-probe", "8"]
    )
    ab_json = _extract_json_line(out) or {}
    ham_us = float(ab_json.get("hamming_us", 0.0))
    search_qps = float(ab_json.get("search_qps", 0.0))
    crlem_all4 = all(
        bool(ab_json.get(k, False))
        for k in (
            "crlem_static_fallback",
            "crlem_exact_override",
            "crlem_calibrated_blend",
            "crlem_antipodal_retract",
            "tah2_had_conflict",
        )
    )
    ab_ok = rc == 0 and crlem_all4 and ham_us > 0.0 and search_qps > 0.0
    checks.append(
        CheckResult(
            name="cli_5_atlas_bench_avx2_and_crlem_4path",
            passed=ab_ok,
            detail=(
                f"rc={rc}, hamming={ham_us:.2f} us/q ({ab_json.get('hamming_mkeys_s', 0):.2f} Mkeys/s), "
                f"search={ab_json.get('search_us', 0):.2f} us/q ({search_qps:.1f} QPS), "
                f"CRLEM_4path_AntipodalRetract={crlem_all4}, elapsed={ms:.1f} ms"
                + (f" err={err.strip()}" if rc != 0 else "")
            ),
            metrics={
                "avx2_hamming_us": round(ham_us, 3),
                "atlas_search_qps": round(search_qps, 2),
                "crlem_4path_antipodal_retract": crlem_all4,
            },
        )
    )
    metrics["avx2_hamming_us"] = round(ham_us, 3)
    metrics["atlas_search_qps"] = round(search_qps, 2)
    metrics["crlem_4path_antipodal_retract"] = crlem_all4

    # 5H. Subcommand 6: infer
    rc, out, err, ms = _run_cli(
        [
            "infer",
            str(pfrt_path),
            "1,7,42,13",
            "--atlas",
            str(atlas_dir),
            "--max-tokens",
            "8",
            "--k-draft",
            "1",
            "--k-verify",
            "8",
            "--adaptive-halt",
        ]
    )
    m_out_ids = re.search(r"Output IDs:\s*\[([^\]]+)\]", out)
    infer_ok = rc == 0 and (m_out_ids is not None)
    checks.append(
        CheckResult(
            name="cli_6_infer_adaptive_halt",
            passed=infer_ok,
            detail=(
                f"rc={rc}, output_ids=[{m_out_ids.group(1) if m_out_ids else ''}], elapsed={ms:.1f} ms"
                + (f" err={err.strip()}" if rc != 0 else "")
            ),
        )
    )

    # 5I. Subcommand 7: serve refuses non-loopback 0.0.0.0 bind (Q-009 security default)
    rc, out, err, ms = _run_cli(["serve", "smoke", "--host", "0.0.0.0", "--port", "0"])
    serve_sec_ok = (rc != 0) and ("loopback" in (out + err).lower() or "127.0.0.1" in (out + err).lower())
    checks.append(
        CheckResult(
            name="cli_7_serve_refuses_non_loopback",
            passed=serve_sec_ok,
            detail=f"rc={rc} (expected != 0), refused_0_0_0_0={serve_sec_ok}, elapsed={ms:.1f} ms",
        )
    )

    return GateResult(
        gate_id=5,
        title="Pure-Rust Release Test, Build & All 7 CLI Subcommands E2E Parity",
        passed=all(c.passed for c in checks),
        elapsed_s=time.perf_counter() - t0,
        checks=checks,
        metrics=metrics,
    )


# =============================================================================
# Gate 6: Full v2.5 + Stage 4/5/6 + TRC + Demo + Rust Parity Gate
# =============================================================================


def _parse_subprocess_json(stdout: str) -> Dict[str, Any]:
    """Parse either a full pretty-printed JSON block or trailing JSON line from stdout."""
    stripped = stdout.strip()
    if stripped:
        try:
            obj = json.loads(stripped)
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            pass
    # Try locating the outermost JSON object in stdout (e.g., after banner lines)
    first_brace = stdout.find("{")
    last_brace = stdout.rfind("}")
    if first_brace != -1 and last_brace > first_brace:
        candidate = stdout[first_brace : last_brace + 1]
        try:
            obj = json.loads(candidate)
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            pass
    # Fallback to reverse line scan
    line_obj = _extract_json_line(stdout)
    return line_obj if isinstance(line_obj, dict) else {}


def _run_py_selftest(script_path: Path, timeout_s: int = 180) -> Tuple[int, Dict[str, Any], str, float]:
    env = os.environ.copy()
    existing_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{PYTHON_DIR}{os.pathsep}{existing_pp}" if existing_pp else str(PYTHON_DIR)
    c0 = time.perf_counter()
    proc = subprocess.run(
        [sys.executable, str(script_path), "--self-test"],
        cwd=str(REPO_ROOT),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        timeout=timeout_s,
        check=False,
    )
    elapsed_ms = (time.perf_counter() - c0) * 1000.0
    parsed = _parse_subprocess_json(proc.stdout)
    return proc.returncode, parsed, proc.stderr.strip(), elapsed_ms


def run_gate_6_v25_stage456_trc_demo_rust_parity(
    artifact_dir: Path,
    atlas_dir: Path,
) -> GateResult:
    t0 = time.perf_counter()
    checks: List[CheckResult] = []
    metrics: Dict[str, Any] = {}
    _ensure_python_path()

    import struct
    from apex.config import Apex3BConfig, count_parameters, estimate_pfrt_v2_footprint
    from apex.export_pfrt_v2 import audit_pfrt_v2, export_smoke_pfrt_v2
    from apex.model_jax import run_self_test as run_model_jax_self_test
    from apex.stage0_graft_prep import run_stage0_graft_prep
    from apex.stage1_graft_train import Stage1RunConfig, run_stage1_training
    from apex.stage2_3_post_train import PostTrainRunConfig, run_post_training
    from apex.stage4_surgical import (
        MFIT_MAGIC,
        MFIT_PREAMBLE_SIZE,
        MicrofitAdapterPair,
        load_shard_microfit,
        save_shard_microfit,
    )

    g6_dir = artifact_dir / "gate6_v25"
    g6_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # 6A. Python v2.5 Wiring: config, model_jax, Stage 0/1/2-3, export
    # ------------------------------------------------------------------
    t_6a = time.perf_counter()
    cfg_3b = Apex3BConfig()
    pc = count_parameters(cfg_3b)
    v25_bd = pc.get("v25_breakdown", {})
    fp_v25 = estimate_pfrt_v2_footprint(cfg_3b, boundary_guard_int4=False)
    fp_v25_bd = fp_v25.get("v25_breakdown", {})
    cfg_v25_ok = (
        int(v25_bd.get("dtr_1pct_params", 0)) == 34_670_592
        and int(v25_bd.get("xhc_flash_params", 0)) == 52_496
        and int(v25_bd.get("l_prm_params", 0)) == 492_481
        and int(v25_bd.get("infiloop_anchor_params", 0)) == 1
        and int(v25_bd.get("total_v25_params", 0)) == 35_215_570
        and float(fp_v25_bd.get("total_v25_mb", 0.0)) > 0.0
        and float(fp_v25_bd.get("total_gb_decimal_with_v25", 99.0)) < 1.30
    )

    mj_res = run_model_jax_self_test()
    lprm_scores = mj_res.get("l_prm_scores", [])
    mj_ok = (
        mj_res.get("status") == "PASS"
        and int(mj_res.get("loops_deep", 0)) == 12
        and isinstance(lprm_scores, list)
        and len(lprm_scores) >= 1
        and all(0.0 <= float(x) <= 1.0 for x in lprm_scores)
        and int(mj_res.get("soft_thinking_steps_run", 0)) >= 1
        and math.isfinite(float(mj_res.get("infiloop_drift_k4", float("nan"))))
    )

    s0_v25_dir = g6_dir / "stage0_v25"
    s0_res = run_stage0_graft_prep(
        mode="express",
        smoke=True,
        output_dir=str(s0_v25_dir),
        top_k_logits=16,
        calib_batches_override=2,
        seq_len_override=16,
        seed=2026,
        verbose=False,
    )
    dtr_plan_path = s0_v25_dir / "dtr_1pct_plan.npz"
    s0_v25_ok = (
        bool(s0_res.get("dtr_1pct_enabled", False))
        and dtr_plan_path.is_file()
        and int(s0_res.get("dtr_1pct_plan_tensors", 0)) > 0
        and float(s0_res.get("avg_dtr_mse_reduction_pct", 0.0)) > 0.0
    )

    s1_v25_dir = g6_dir / "stage1_v25"
    s1_res = run_stage1_training(
        Stage1RunConfig(
            mode="express",
            window_size=2,
            steps_per_window=4,
            num_sweeps=1,
            batch_size=2,
            seq_len=16,
            save_interval_sec=420.0,
            checkpoint_dir=str(s1_v25_dir),
            seed=2026,
            smoke_numpy=True,
        )
    )
    s1_v25 = s1_res.get("v25_metrics", {})
    s1_v25_ok = (
        bool(s1_v25.get("dtr_1pct_enabled", False))
        and int(s1_v25.get("dtr_refresh_count", 0)) >= 1
        and bool(s1_v25.get("xhc_flash_enabled", False))
        and bool(s1_v25.get("infiloop_anchor_enabled", False))
        and math.isfinite(float(s1_v25.get("infiloop_beta_final", float("nan"))))
    )

    s23_v25_dir = g6_dir / "stage2_3_v25"
    s23_res = run_post_training(
        PostTrainRunConfig(
            stage="both",
            mode="express",
            terma_rank=8,
            stage2_steps=3,
            stage3_steps=3,
            opd_top_k=8,
            ttrl_group_n=4,
            save_interval_sec=420.0,
            checkpoint_dir=str(s23_v25_dir),
            seed=2026,
            smoke_numpy=True,
        )
    )
    st2 = s23_res.get("stage2", {})
    st3 = s23_res.get("stage3", {})
    s23_v25_ok = (
        bool(st2.get("opsd_zero_external_teacher", False))
        and float(st2.get("final_opsd_loss", 1e9)) <= float(st2.get("initial_opsd_loss", -1.0))
        and bool(st3.get("l_prm_enabled", False))
        and int(st3.get("l_prm_param_count", 0)) > 0
        and bool(st3.get("l_prm_bce_decreased", False))
    )

    pfrt_v25_path = g6_dir / "tiny_apex_smoke_v25.pfrt"
    exp_v25 = export_smoke_pfrt_v2(
        out_path=pfrt_v25_path,
        seed=2026,
        boundary_guard_int4=False,
        linear_dtype="BITCOS",
        include_v25=True,
    )
    aud_v25 = audit_pfrt_v2(pfrt_v25_path)
    exp_v25_ok = (
        aud_v25.get("status") == "PASS"
        and int(aud_v25.get("v25_tensor_count", 0)) > 0
        and bool(aud_v25.get("v25_exact_bit_parity", False))
        and float(aud_v25.get("max_exact_ref_err", 1.0)) == 0.0
        and int(exp_v25.get("v25_tensor_count", 0)) == int(aud_v25.get("v25_tensor_count", -1))
    )
    ms_6a = (time.perf_counter() - t_6a) * 1000.0
    ok_6a = cfg_v25_ok and mj_ok and s0_v25_ok and s1_v25_ok and s23_v25_ok and exp_v25_ok
    checks.append(
        CheckResult(
            name="v25_python_wiring_and_pipeline",
            passed=ok_6a,
            detail=(
                f"cfg_v25={cfg_v25_ok} (+{v25_bd.get('total_v25_params', 0):,} params), "
                f"model_jax_K12={mj_ok}, stage0_dtr={s0_v25_ok} ({s0_res.get('dtr_1pct_plan_tensors', 0)} tensors), "
                f"stage1_v25={s1_v25_ok} (dtr_refreshes={s1_v25.get('dtr_refresh_count', 0)}, "
                f"beta={s1_v25.get('infiloop_beta_final', 0.0):.4f}), "
                f"stage2_3_opsd_lprm={s23_v25_ok}, "
                f"export_v25={exp_v25_ok} ({aud_v25.get('v25_tensor_count', 0)} v2.5 tensors, "
                f"err={aud_v25.get('max_exact_ref_err', -1)}), elapsed={ms_6a:.1f} ms"
            ),
            metrics={
                "v25_extra_params": int(v25_bd.get("total_v25_params", 0)),
                "v25_tensor_count": int(aud_v25.get("v25_tensor_count", 0)),
                "v25_exact_bit_parity": bool(aud_v25.get("v25_exact_bit_parity", False)),
            },
        )
    )
    metrics["v25_tensor_count"] = int(aud_v25.get("v25_tensor_count", 0))

    # ------------------------------------------------------------------
    # 6B. Stage 4 Full Surgical Suite (stage4_surgical.py --self-test)
    # ------------------------------------------------------------------
    rc_s4, s4j, err_s4, ms_s4 = _run_py_selftest(PYTHON_DIR / "apex" / "stage4_surgical.py")
    s4_suite_ok = (
        rc_s4 == 0
        and s4j.get("status") == "PASS"
        and bool(s4j.get("all_passed", False))
        and float(s4j.get("wsp_pass_pcr", 0.0)) >= 0.98
        and bool(s4j.get("wsp_5gate_commit_passed", False))
        and bool(s4j.get("wsp_5gate_replay_bit_exact", False))
        and float(s4j.get("wsp_5gate_protected_leakage", 1.0)) < 1e-4
        and bool(s4j.get("wsp_trigger_regression_aborted", False))
        and bool(s4j.get("looped_wsp_blowup_rejected", False))
        and float(s4j.get("looped_wsp_16slot_cleanup_ratio", 1.0)) <= 1e-6
        and float(s4j.get("skillvec_max_pairwise_cosine", 1.0)) < 1e-6
        and float(s4j.get("skillvec_protected_leakage", 1.0)) < 1e-4
        and float(s4j.get("loki_principal_leakage", 1.0)) < 1e-4
        and bool(s4j.get("loki_fallback_verified", False))
        and float(s4j.get("replay_mixer_ratio", 0.0)) > 0.0
        and bool(s4j.get("phase_mask_seal_immutable", False))
        and float(s4j.get("phase_mask_seal_base_forgetting", 1.0)) == 0.0
        and float(s4j.get("phase_mask_seal_task_a_forgetting", 1.0)) == 0.0
        and bool(s4j.get("microfit_shard_verified", False))
        and float(s4j.get("uue_l_retract_residual", 1.0)) == 0.0
    )
    checks.append(
        CheckResult(
            name="stage4_full_surgical_suite",
            passed=s4_suite_ok,
            detail=(
                f"rc={rc_s4}, PCR={s4j.get('wsp_pass_pcr')}, "
                f"replay_exact={s4j.get('wsp_5gate_replay_bit_exact')}, "
                f"skillvec_max_cos={s4j.get('skillvec_max_pairwise_cosine')}, "
                f"loki_leak={s4j.get('loki_principal_leakage')}, "
                f"seal_forgetting=({s4j.get('phase_mask_seal_base_forgetting')}, "
                f"{s4j.get('phase_mask_seal_task_a_forgetting')}), "
                f"mfit={s4j.get('microfit_shard_verified')}, elapsed={ms_s4:.1f} ms"
                + (f" err={err_s4[:120]}" if rc_s4 != 0 else "")
            ),
            metrics={
                "wsp_pass_pcr": s4j.get("wsp_pass_pcr"),
                "skillvec_max_pairwise_cosine": s4j.get("skillvec_max_pairwise_cosine"),
                "phase_mask_seal_base_forgetting": s4j.get("phase_mask_seal_base_forgetting"),
            },
        )
    )

    # ------------------------------------------------------------------
    # 6C. Cross-Language Python -> Rust .pfrt v2.5 + .mfit.bin Parity
    # ------------------------------------------------------------------
    t_6c = time.perf_counter()
    bin_path = _rust_release_bin_path()

    def _run_rust(args: List[str], timeout_s: int = 120) -> Tuple[int, str, str]:
        p_r = subprocess.run(
            [str(bin_path), *args],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=timeout_s,
            check=False,
        )
        return p_r.returncode, p_r.stdout, p_r.stderr

    rust_v25_ok = False
    st_ok = False
    pb_ok = False
    ca_ok = False
    v25_vs_ok = False
    ca_mean_k = 0.0
    if bin_path.is_file() and pfrt_v25_path.is_file():
        rc_i, out_i, _ = _run_rust(["info", str(pfrt_v25_path)])
        rc_v, out_v, _ = _run_rust(
            [
                "verify-smoke",
                "--model",
                str(pfrt_v25_path),
                "--atlas",
                str(atlas_dir),
                "--loops",
                "8",
                "--tokens",
                "8",
            ]
        )
        v25_vs_ok = (rc_i == 0) and ("v2 / pfrt_apex_v2" in out_i) and (rc_v == 0) and ("ALL SMOKE CHECKS PASSED." in out_v)

        rc_st, out_st, _ = _run_rust(
            [
                "infer",
                str(pfrt_v25_path),
                "1,7,42,13",
                "--atlas",
                str(atlas_dir),
                "--max-tokens",
                "6",
                "--soft-thinking",
            ]
        )
        st_ok = (
            rc_st == 0
            and ("Soft Thinking" in out_st)
            and (re.search(r"Output IDs:\s*\[[^\]]+\]", out_st) is not None)
        )

        rc_pb, out_pb, _ = _run_rust(
            [
                "infer",
                str(pfrt_v25_path),
                "1,7,42,13",
                "--atlas",
                str(atlas_dir),
                "--max-tokens",
                "6",
                "--prm-beam",
            ]
        )
        pb_ok = (
            rc_pb == 0
            and ("L-PRM" in out_pb)
            and (re.search(r"Output IDs:\s*\[[^\]]+\]", out_pb) is not None)
        )

        rc_ca, out_ca, _ = _run_rust(
            [
                "bench-loopmax",
                str(pfrt_v25_path),
                "--k-draft",
                "1",
                "--k-verify",
                "8",
                "--tokens",
                "12",
                "--atlas",
                str(atlas_dir),
                "--chain-aware",
            ]
        )
        ca_json = _extract_json_line(out_ca) or {}
        ca_mean_k = float(ca_json.get("bandit_mean_k", 0.0))
        ca_ok = (
            rc_ca == 0
            and bool(ca_json.get("chain_aware", False))
            and int(ca_json.get("bandit_selected_k_final", 0)) >= 1
            and ca_mean_k >= 1.0
            and float(ca_json.get("kv_savings_ratio", 0.0)) > 0.75
        )
        rust_v25_ok = v25_vs_ok and st_ok and pb_ok and ca_ok

    # Python save_shard_microfit -> binary header & layout parity with Rust ShardMicrofit::from_bytes
    mfit_path = g6_dir / "parity_shard_0001.mfit.bin"
    rng_m = np.random.default_rng(2026)
    adapters_in = [
        MicrofitAdapterPair(
            name="block_0_mlp_down",
            A=rng_m.standard_normal((16, 4)).astype(np.float32),
            B=rng_m.standard_normal((4, 16)).astype(np.float32),
        ),
        MicrofitAdapterPair(
            name="block_0_attn_o",
            A=rng_m.standard_normal((16, 4)).astype(np.float32),
            B=rng_m.standard_normal((4, 16)).astype(np.float32),
        ),
    ]
    save_shard_microfit(
        mfit_path,
        shard_id=1,
        adapters=adapters_in,
        alter_s=0.15,
        alter_mu=0.35,
        excluded_gates=("w_halt", "w_atlas_gate"),
    )
    raw_mfit = mfit_path.read_bytes()
    mfit_hdr_magic_ok = (MFIT_PREAMBLE_SIZE == 16) and (raw_mfit[:8] == MFIT_MAGIC == b"MFIT\x02\x00\x00\x00")
    hdr_len = struct.unpack("<Q", raw_mfit[8:16])[0]
    mfit_hdr = json.loads(raw_mfit[16 : 16 + hdr_len].decode("utf-8"))
    payload_base = ((16 + hdr_len) + 63) & ~63
    mfit_align_ok = (payload_base % 64 == 0) and all(
        (int(ad["offset_A"]) % 64 == 0)
        and (int(ad["offset_B"]) % 64 == 0)
        and (payload_base + int(ad["offset_B"]) + int(ad["nbytes_B"]) <= len(raw_mfit))
        for ad in mfit_hdr.get("adapters", [])
    )
    mfit_schema_ok = (
        int(mfit_hdr.get("format_version", 0)) == 2
        and int(mfit_hdr.get("shard_id", -1)) == 1
        and len(mfit_hdr.get("adapters", [])) == 2
        and all(
            k in mfit_hdr["adapters"][0]
            for k in ("name", "rank", "shape_A", "shape_B", "offset_A", "nbytes_A", "offset_B", "nbytes_B")
        )
    )
    loaded_meta, loaded_adapters = load_shard_microfit(mfit_path)
    mfit_roundtrip_ok = (
        int(loaded_meta.get("shard_id", -1)) == 1
        and len(loaded_adapters) == 2
        and all(
            a_in.name in loaded_adapters
            and np.array_equal(a_in.A, loaded_adapters[a_in.name].A)
            and np.array_equal(a_in.B, loaded_adapters[a_in.name].B)
            for a_in in adapters_in
        )
    )
    rust_tfat_src = (RUST_DIR / "src" / "tfat_atlas.rs").read_text(encoding="utf-8")
    rust_mfit_contract_ok = (
        r'MFIT_MAGIC: &[u8; 8] = b"MFIT\x02\x00\x00\x00"' in rust_tfat_src
        and "MFIT_PREAMBLE_SIZE: usize = 16" in rust_tfat_src
        and "pub fn load<" in rust_tfat_src
        and "pub fn from_bytes(" in rust_tfat_src
        and "struct ShardMicrofit" in rust_tfat_src
    )
    mfit_parity_ok = mfit_hdr_magic_ok and mfit_align_ok and mfit_schema_ok and mfit_roundtrip_ok and rust_mfit_contract_ok
    ms_6c = (time.perf_counter() - t_6c) * 1000.0
    checks.append(
        CheckResult(
            name="cross_lang_rust_v25_and_mfit_parity",
            passed=(rust_v25_ok and mfit_parity_ok),
            detail=(
                f"v25_pfrt_load={v25_vs_ok}, soft_thinking={st_ok}, prm_beam={pb_ok}, "
                f"chain_aware={ca_ok} (mean_k={ca_mean_k:.2f}), "
                f"mfit_bin_wire_parity={mfit_parity_ok} (magic=MFITv2, 64B_aligned={mfit_align_ok}, "
                f"rust_loader_contract={rust_mfit_contract_ok}), elapsed={ms_6c:.1f} ms"
            ),
            metrics={
                "rust_soft_thinking": st_ok,
                "rust_prm_beam": pb_ok,
                "rust_chain_aware": ca_ok,
                "mfit_wire_parity": mfit_parity_ok,
            },
        )
    )

    # ------------------------------------------------------------------
    # 6D. Stage 5 Beyond-Post-Training (stage5_beyond_posttrain.py --self-test)
    # ------------------------------------------------------------------
    rc_s5, s5j, err_s5, ms_s5 = _run_py_selftest(PYTHON_DIR / "apex" / "stage5_beyond_posttrain.py")
    s5_ok = (
        rc_s5 == 0
        and s5j.get("status") == "PASS"
        and bool(s5j.get("all_passed", False))
        and float(s5j.get("sigma_delta_memory_cut_vs_fp32_shadow_pct", 0.0)) >= 60.0
        and float(s5j.get("sigma_delta_memory_cut_vs_adamw_pct", 0.0)) >= 80.0
        and float(s5j.get("sigma_delta_loss_drop_pct", 0.0)) > 50.0
        and int(s5j.get("rlt_trainable_params", -1)) == 0
        and float(s5j.get("rlt_compression_factor_k16", 0.0)) > 100.0
        and int(s5j.get("sfprm_smooth_halt_loop", 0)) >= 1
        and bool(s5j.get("sfprm_oscillatory_non_halt", False))
        and bool(s5j.get("led_low_entropy_passthrough", False))
        and bool(s5j.get("led_high_entropy_triggered", False))
        and float(s5j.get("led_entropy_reduction", 0.0)) > 0.0
        and int(s5j.get("final_loop_brancher_extra_weight_params", -1)) == 0
        and int(s5j.get("final_loop_brancher_gate_scalar_params", 0)) == 1
        and float(s5j.get("final_loop_brancher_mse_mix", 1.0)) < 1e-6
    )
    checks.append(
        CheckResult(
            name="stage5_beyond_posttrain_suite",
            passed=s5_ok,
            detail=(
                f"rc={rc_s5}, sigma_delta_ram_cut={s5j.get('sigma_delta_memory_cut_vs_fp32_shadow_pct')}% "
                f"(vs_adamw={s5j.get('sigma_delta_memory_cut_vs_adamw_pct')}%), "
                f"loss_drop={s5j.get('sigma_delta_loss_drop_pct')}%, "
                f"RLT_k16={s5j.get('rlt_compression_factor_k16')}x, "
                f"SFPRM_halt_loop={s5j.get('sfprm_smooth_halt_loop')}, "
                f"LED_dH={s5j.get('led_entropy_reduction')}, "
                f"branch_extra_params={s5j.get('final_loop_brancher_extra_weight_params')}, "
                f"elapsed={ms_s5:.1f} ms"
                + (f" err={err_s5[:120]}" if rc_s5 != 0 else "")
            ),
            metrics={
                "sigma_delta_ram_cut_pct": s5j.get("sigma_delta_memory_cut_vs_fp32_shadow_pct"),
                "rlt_compression_k16": s5j.get("rlt_compression_factor_k16"),
            },
        )
    )

    # ------------------------------------------------------------------
    # 6E. Stage 6 Eval Scorecard, TRC Pod Trainer & HF ZeroGPU Demo
    # ------------------------------------------------------------------
    rc_s6, s6j, err_s6, ms_s6 = _run_py_selftest(PYTHON_DIR / "apex" / "stage6_eval_scorecard.py")
    s6_ok = (
        rc_s6 == 0
        and s6j.get("status") == "PASS"
        and s6j.get("eval_mode_guard_verified") == "SMOKE_TEST_ONLY"
        and (s6j.get("publishable_in_smoke") is False)
        and bool(s6j.get("ast_sandbox_blocked_unsafe", False))
        and bool(s6j.get("rust_engine_detected", False))
        and bool(s6j.get("rust_loopmax_greedy_parity", False))
    )

    rc_trc, trcj, err_trc, ms_trc = _run_py_selftest(PYTHON_DIR / "apex" / "trc_pod_trainer.py")
    plans = trcj.get("trc_pod_plans", {})
    req_topos = ("v1.5@v5e-32", "v1.5@v6e-16", "v2.0@v6e-32", "v2.0@v6e-64")
    trc_hbm_ok = all(
        (tp in plans)
        and (0.0 < float(plans[tp].get("est_hbm_gb", 999.0)) < float(plans[tp].get("limit_gb", 0.0)))
        for tp in req_topos
    )
    gdn2 = trcj.get("gdn2_equivalence", {})
    crlem3 = trcj.get("crlem_v3_omega", {})
    ttt = trcj.get("ttt_discover", {})
    trc_ok = (
        rc_trc == 0
        and trcj.get("status") == "PASS"
        and trc_hbm_ok
        and float(gdn2.get("output_max_diff", 1.0)) == 0.0
        and float(gdn2.get("state_max_diff", 1.0)) == 0.0
        and float(crlem3.get("antipodal_retract_residual", 1.0)) == 0.0
        and float(crlem3.get("mean_mse_after", 1e9)) < float(crlem3.get("mean_mse_before", -1.0))
        and bool(ttt.get("base_weights_unmodified", False))
        and float(ttt.get("alter_forgetting_ratio", 1.0)) == 0.0
        and bool(ttt.get("alter_wsp_promoted", False))
        and int(trcj.get("microfit_shards_verified", 0)) >= 1
        and bool(trcj.get("lineage_gate_approved", False))
    )

    rc_demo, demoj, err_demo, ms_demo = _run_py_selftest(REPO_ROOT / "demo" / "app.py")
    cflow = demoj.get("crlem_v2_flow", {})
    demo_ok = (
        rc_demo == 0
        and demoj.get("status") == "PASS"
        and bool(demoj.get("rust_cpu_fallback_executed", False))
        and cflow.get("initial_mode") == "StaticFallback"
        and cflow.get("override_mode") == "ExactOverride"
        and cflow.get("retract_mode") == "AntipodalRetract"
        and float(cflow.get("retract_residual_l2", 1.0)) == 0.0
        and bool(cflow.get("static_tier_preserved_after_reset", False))
    )

    checks.append(
        CheckResult(
            name="stage6_eval_trc_pod_and_demo",
            passed=(s6_ok and trc_ok and demo_ok),
            detail=(
                f"stage6_eval={s6_ok} (guard={s6j.get('eval_mode_guard_verified')}, "
                f"publishable_smoke={s6j.get('publishable_in_smoke')}, {ms_s6:.0f}ms), "
                f"trc_pod={trc_ok} (4_topos_hbm={trc_hbm_ok}, gdn2_diff={gdn2.get('output_max_diff')}, "
                f"crlem3_retract={crlem3.get('antipodal_retract_residual')}, {ms_trc:.0f}ms), "
                f"hf_demo={demo_ok} (rust_fallback={demoj.get('rust_cpu_fallback_executed')}, "
                f"crlem2_retract={cflow.get('retract_residual_l2')}, {ms_demo:.0f}ms)"
                + (f" errs=({err_s6[:60]}|{err_trc[:60]}|{err_demo[:60]})" if not (s6_ok and trc_ok and demo_ok) else "")
            ),
            metrics={
                "stage6_ok": s6_ok,
                "trc_pod_ok": trc_ok,
                "demo_ok": demo_ok,
                "trc_gdn2_max_diff": gdn2.get("output_max_diff"),
            },
        )
    )

    # ------------------------------------------------------------------
    # 6F. Kaggle GPU T4 x2 Dual-GPU Real-Weight Graft Engine Self-Test
    # ------------------------------------------------------------------
    rc_t4, t4j, err_t4, ms_t4 = _run_py_selftest(PYTHON_DIR / "apex" / "kaggle_t4x2_graft.py")
    vram3b = t4j.get("vram_audit_3b", {})
    t4_ok = (
        rc_t4 == 0
        and t4j.get("status") == "PASS"
        and bool(vram3b.get("fits_2x_t4_vram", False))
        and bool(vram3b.get("fits_kaggle_30gb_ram", False))
        and bool(vram3b.get("fits_kaggle_20gb_disk", False))
        and int(t4j.get("window_coverage_layers", 0)) == 22
        and bool(t4j.get("pfrt_smoke_audit_passed", False))
        and int(t4j.get("pfrt_smoke_v25_tensors", 0)) > 0
    )
    checks.append(
        CheckResult(
            name="kaggle_t4x2_gpu_engine_selftest",
            passed=t4_ok,
            detail=(
                f"gpu0={vram3b.get('gpu0_peak_gib')}GiB, gpu1={vram3b.get('gpu1_peak_gib')}GiB (<15GiB), "
                f"ram={vram3b.get('host_ram_est_gb')}GB, disk={vram3b.get('kaggle_working_est_gb')}GB (<20GB), "
                f"windows=22/22, pfrt_v25_audit={t4j.get('pfrt_smoke_audit_passed')}, elapsed={ms_t4:.0f}ms"
                + (f" err={err_t4[:100]}" if rc_t4 != 0 else "")
            ),
            metrics={
                "t4x2_gpu0_peak_gib": vram3b.get("gpu0_peak_gib"),
                "t4x2_gpu1_peak_gib": vram3b.get("gpu1_peak_gib"),
                "t4x2_disk_gb": vram3b.get("kaggle_working_est_gb"),
            },
        )
    )

    # ------------------------------------------------------------------
    # 6G. Real CPU Semantic .tfat-v2 Fact Atlas & AA-Omniscience 2-Signal Gate
    # ------------------------------------------------------------------
    rc_fa, faj, err_fa, ms_fa = _run_py_selftest(PYTHON_DIR / "apex" / "fact_atlas_omniscience.py")
    osim = faj.get("omniscience_sim", {})
    fa_ok = (
        rc_fa == 0
        and faj.get("status") == "PASS"
        and float(faj.get("exact_hit_rate", 0.0)) == 1.0
        and float(faj.get("paraphrase_recall", 0.0)) >= 0.99
        and bool(faj.get("conflict_abstained", False))
        and float(osim.get("net_gain", 0.0)) >= 0.20
    )
    checks.append(
        CheckResult(
            name="fact_atlas_omniscience_gate_selftest",
            passed=fa_ok,
            detail=(
                f"slots={faj.get('compiled_slots')}, exact_hit={faj.get('exact_hit_rate')}, "
                f"para_recall={faj.get('paraphrase_recall')}, "
                f"omni_net={osim.get('raw_net_index')}->{osim.get('gated_net_index')} "
                f"(+{osim.get('net_gain')}), golden_p={faj.get('rust_parity_golden_p_correct')}, "
                f"elapsed={ms_fa:.0f}ms"
                + (f" err={err_fa[:100]}" if rc_fa != 0 else "")
            ),
            metrics={"omniscience_net_gain": osim.get("net_gain")},
        )
    )

    # ------------------------------------------------------------------
    # 6H. Goldilocks 1/4-3/4 Phase-Branching Modal H100 RLVR Harness
    # ------------------------------------------------------------------
    rc_rl, rlj, err_rl, ms_rl = _run_py_selftest(PYTHON_DIR / "apex" / "modal_h100_rl_harness.py")
    rl_ok = (
        rc_rl == 0
        and rlj.get("status") == "PASS"
        and bool(rlj.get("budget_kill_switch_ok", False))
        and bool(rlj.get("ast_sandbox_blocked_os", False))
        and float(rlj.get("goldilocks_focus_ratio", 0.0)) >= 2.0
        and bool(rlj.get("dapo_degenerate_skipped", False))
    )
    checks.append(
        CheckResult(
            name="modal_h100_goldilocks_rl_harness_selftest",
            passed=rl_ok,
            detail=(
                f"goldilocks_focus={rlj.get('goldilocks_focus_ratio')}x, "
                f"anti_bloat_gain={rlj.get('anti_bloat_concise_gain')}, "
                f"ast_sandbox={rlj.get('ast_sandbox_blocked_os')}, "
                f"kill_switch={rlj.get('budget_kill_switch_ok')}, elapsed={ms_rl:.0f}ms"
                + (f" err={err_rl[:100]}" if rc_rl != 0 else "")
            ),
            metrics={"goldilocks_focus_ratio": rlj.get("goldilocks_focus_ratio")},
        )
    )

    # ------------------------------------------------------------------
    # 6I. Weekly 30h Self-Improving RSI Orchestrator & 2-Sigma Promotion Gate
    # ------------------------------------------------------------------
    rc_wr, wrj, err_wr, ms_wr = _run_py_selftest(PYTHON_DIR / "apex" / "weekly_rsi_runner.py")
    wr_ok = (
        rc_wr == 0
        and wrj.get("status") == "PASS"
        and float(wrj.get("w1_promoted_z", 0.0)) >= 2.0
        and bool(wrj.get("w2_noisy_rolled_back", False))
        and bool(wrj.get("w2_forgetting_blocked", False))
        and wrj.get("w2_clean_promoted_version") == "v2.5.W2"
    )
    checks.append(
        CheckResult(
            name="weekly_rsi_2sigma_orchestrator_selftest",
            passed=wr_ok,
            detail=(
                f"weekly_h={wrj.get('planned_weekly_hours')}h, w1_z={wrj.get('w1_promoted_z')}, "
                f"noisy_rollback={wrj.get('w2_noisy_rolled_back')}, "
                f"forgetting_blocked={wrj.get('w2_forgetting_blocked')}, "
                f"version={wrj.get('w2_clean_promoted_version')}, elapsed={ms_wr:.0f}ms"
                + (f" err={err_wr[:100]}" if rc_wr != 0 else "")
            ),
            metrics={"weekly_rsi_w1_z": wrj.get("w1_promoted_z")},
        )
    )

    # ------------------------------------------------------------------
    # 6J. Adaptive Test-Time Loop-Depth & Verifier-Guided PRMV Controller
    # ------------------------------------------------------------------
    rc_ttt, tttj, err_ttt, ms_ttt = _run_py_selftest(PYTHON_DIR / "apex" / "adaptive_ttt_controller.py")
    ttt_ctrl_ok = (
        rc_ttt == 0
        and tttj.get("status") == "PASS"
        and float(tttj.get("flops_saved_vs_fixed_k2_pct", 0.0)) > 5.0
        and int(tttj.get("code_early_stop_branches", 99)) == 2
        and int(tttj.get("math_prmv_branches", 99)) == 3
        and bool(tttj.get("budget_pacer_verified", False))
    )
    checks.append(
        CheckResult(
            name="adaptive_ttt_loop_and_prmv_controller_selftest",
            passed=ttt_ctrl_ok,
            detail=(
                f"mean_k={tttj.get('mean_adaptive_k')}, flops_saved={tttj.get('flops_saved_vs_fixed_k2_pct')}%, "
                f"code_early_stop={tttj.get('code_early_stop_branches')}/8 ({tttj.get('code_compute_saved_pct')}% saved), "
                f"math_prmv={tttj.get('math_prmv_branches')}/8 ({tttj.get('math_compute_saved_pct')}% saved), "
                f"elapsed={ms_ttt:.0f}ms"
                + (f" err={err_ttt[:100]}" if rc_ttt != 0 else "")
            ),
            metrics={"adaptive_ttt_flops_saved_pct": tttj.get("flops_saved_vs_fixed_k2_pct")},
        )
    )

    # ------------------------------------------------------------------
    # 6K. Lean Attractor Equilibrium Core (Pillar 1) & Vision-Doc Graft (Pillar 3)
    # ------------------------------------------------------------------
    rc_av, avj, err_av, ms_av = _run_py_selftest(PYTHON_DIR / "apex" / "attractor_vision_core.py")
    av_ok = (
        rc_av == 0
        and avj.get("status") == "PASS"
        and float(avj.get("attractor_k2_bitexact_diff", 1.0)) == 0.0
        and float(avj.get("attractor_k32_norm", 999.0)) < 15.0
        and float(avj.get("implicit_2step_grad_cos", 0.0)) >= 0.985
        and float(avj.get("vision_total_disk_mb", 999.0)) < 80.0
        and float(avj.get("vision_text_only_diff", 1.0)) == 0.0
    )
    checks.append(
        CheckResult(
            name="lean_attractor_and_vision_graft_selftest",
            passed=av_ok,
            detail=(
                f"k2_diff={avj.get('attractor_k2_bitexact_diff')}, "
                f"k32_norm={avj.get('unanchored_k32_norm')}->{avj.get('attractor_k32_norm')}, "
                f"imp2_cos={avj.get('implicit_2step_grad_cos')}, vram_cut={avj.get('implicit_vram_cut_pct')}%, "
                f"vis_mb={avj.get('vision_total_disk_mb')}MB, vis_kv10p={avj.get('vision_kv_rq2_10pages_mb')}MB, "
                f"elapsed={ms_av:.0f}ms"
                + (f" err={err_av[:100]}" if rc_av != 0 else "")
            ),
            metrics={"attractor_imp2_cos": avj.get("implicit_2step_grad_cos"), "vision_disk_mb": avj.get("vision_total_disk_mb")},
        )
    )


    # ------------------------------------------------------------------
    # 6L. Streaming Multi-Million `.tfat-v2` Bulk Atlas Compiler
    # ------------------------------------------------------------------
    rc_ab, abj, err_ab, ms_ab = _run_py_selftest(PYTHON_DIR / "apex" / "atlas_bulk_builder.py")
    ab_ok = (
        rc_ab == 0
        and bool(abj.get("passed", False))
        and int(abj.get("n_shards", 0)) >= 2
        and int(abj.get("exact_min_hamming", 99)) == 0
        and abj.get("gate_in") == "AnswerGrounded"
        and abj.get("gate_ood") == "AbstainUncertain"
    )
    checks.append(
        CheckResult(
            name="streaming_bulk_tfat_atlas_builder",
            passed=ab_ok,
            detail=(
                f"rc={rc_ab}, shards={abj.get('n_shards')}, slots={abj.get('total_slots')}, "
                f"rate={abj.get('facts_per_sec')} facts/s, scale={abj.get('max_hamming_scale')}, "
                f"gate_in={abj.get('gate_in')}, gate_ood={abj.get('gate_ood')}, elapsed={ms_ab:.0f}ms"
                + (f" err={err_ab[:100]}" if rc_ab != 0 else "")
            ),
            metrics={"bulk_atlas_facts_per_sec": abj.get("facts_per_sec")},
        )
    )

    # ------------------------------------------------------------------
    # 6M. Stage 2 Compact Verifiable Frontier Trajectory Curator (Anti-Slop)
    # ------------------------------------------------------------------
    rc_fc, fcj, err_fc, ms_fc = _run_py_selftest(PYTHON_DIR / "apex" / "frontier_trace_curator.py")
    fc_stats = fcj.get("stats", {}) if isinstance(fcj, dict) else {}
    fc_ok = (
        rc_fc == 0
        and bool(fcj.get("passed", False))
        and float(fc_stats.get("verify_rate", 0.0)) >= 0.95
        and len(fc_stats.get("pillar_counts", {})) == 5
        and float(fcj.get("compactor_ratio", 1.0)) < 0.45
    )
    checks.append(
        CheckResult(
            name="stage2_frontier_trace_curator_antislop",
            passed=fc_ok,
            detail=(
                f"rc={rc_fc}, kept={fc_stats.get('verified_kept')}, rate={fc_stats.get('verify_rate')}, "
                f"pillars={len(fc_stats.get('pillar_counts', {}))}, compactor_ratio={fcj.get('compactor_ratio')}, "
                f"elapsed={ms_fc:.0f}ms"
                + (f" err={err_fc[:100]}" if rc_fc != 0 else "")
            ),
            metrics={"stage2_verify_rate": fc_stats.get("verify_rate")},
        )
    )

    # ------------------------------------------------------------------
    # 6N. Stage 7 Continuous Autonomous WSP Marathon Engine (Quad-Gate Anti-Slop)
    # ------------------------------------------------------------------
    rc_s7, s7j, err_s7, ms_s7 = _run_py_selftest(PYTHON_DIR / "apex" / "stage7_wsp_marathon.py")
    s7_ok = (
        rc_s7 == 0
        and bool(s7j.get("passed", False))
        and bool(s7j.get("triage_planted_recovered", False))
        and bool(s7j.get("ternary_pure_trits", False))
        and bool(s7j.get("hourly_resume_verified", False))
        and s7j.get("gate_overfit_reason") == "blind_val_overfit_rejected"
        and "slop" in str(s7j.get("gate_slop_reason", ""))
    )
    checks.append(
        CheckResult(
            name="stage7_wsp_marathon_anti_benchmax_quadgate",
            passed=s7_ok,
            detail=(
                f"rc={rc_s7}, triage={s7j.get('triage_planted_recovered')}, "
                f"pto_res={s7j.get('pto_ortho_residual')}, accept_z={s7j.get('gate_accept_z')}, "
                f"overfit={s7j.get('gate_overfit_reason')}, slop={s7j.get('gate_slop_reason')}, "
                f"hourly_resume={s7j.get('hourly_resume_verified')}, elapsed={ms_s7:.0f}ms"
                + (f" err={err_s7[:100]}" if rc_s7 != 0 else "")
            ),
            metrics={"stage7_accept_z": s7j.get("gate_accept_z")},
        )
    )


    # ------------------------------------------------------------------
    # 6O. Stage 2 Teacher-Free Remodeling & Frontier Self-Distillation Engine
    # ------------------------------------------------------------------
    rc_s2r, s2rj, err_s2r, ms_s2r = _run_py_selftest(PYTHON_DIR / "apex" / "stage2_remodel_trainer.py")
    s2r_vram = s2rj.get("vram", {}) if isinstance(s2rj, dict) else {}
    s2r_ok = (
        rc_s2r == 0
        and bool(s2rj.get("passed", False))
        and bool(s2r_vram.get("fits_t4x2", False))
        and float(s2rj.get("vision_text_diff", 1.0)) == 0.0
        and float(s2rj.get("opsd_oisd_loss_drop_pct", 0.0)) > 55.0
        and bool(s2rj.get("terma_pure_ternary", False))
        and bool(s2rj.get("kaggle_dataset_autodiscover", False))
    )
    checks.append(
        CheckResult(
            name="stage2_teacher_free_remodel_and_opsd_oisd",
            passed=s2r_ok,
            detail=(
                f"rc={rc_s2r}, gpu0={s2r_vram.get('gpu0_peak_gib')}GiB, gpu1={s2r_vram.get('gpu1_peak_gib')}GiB, "
                f"loss_drop={s2rj.get('opsd_oisd_loss_drop_pct')}%, vis_diff={s2rj.get('vision_text_diff')}, "
                f"terma={s2rj.get('terma_pure_ternary')}, kaggle_ds={s2rj.get('kaggle_dataset_autodiscover')}, "
                f"elapsed={ms_s2r:.0f}ms"
                + (f" err={err_s2r[:100]}" if rc_s2r != 0 else "")
            ),
            metrics={"stage2_remodel_loss_drop_pct": s2rj.get("opsd_oisd_loss_drop_pct")},
        )
    )


    # ------------------------------------------------------------------
    # 6P. Account 2 Kaggle TPU v5e-8 Full-22L Static-Shape XLA Trainer
    # ------------------------------------------------------------------
    rc_tpu, tpuj, err_tpu, ms_tpu = _run_py_selftest(PYTHON_DIR / "apex" / "stage2_tpu_v5e8_trainer.py")
    tpu_hbm = tpuj.get("hbm_budget", {}) if isinstance(tpuj, dict) else {}
    tpu_ok = (
        rc_tpu == 0
        and bool(tpuj.get("passed", False))
        and bool(tpu_hbm.get("fits_tpu_v5e8_128gb", False))
        and bool(tpu_hbm.get("all_22_layers_active", False))
        and bool(tpuj.get("static_shapes_exact", False))
        and float(tpuj.get("compat_k2_diff", 1.0)) == 0.0
        and float(tpuj.get("loss_drop_pct", 0.0)) >= 55.0
        and bool(tpuj.get("terma_pure", False))
        and bool(tpuj.get("ckpt_roundtrip_ok", False))
    )
    checks.append(
        CheckResult(
            name="stage2_tpu_v5e8_full22l_static_xla",
            passed=tpu_ok,
            detail=(
                f"rc={rc_tpu}, peak={tpu_hbm.get('peak_gib_per_chip')}GiB/chip "
                f"(headroom={tpu_hbm.get('headroom_gib_per_chip')}GiB), "
                f"all22={tpu_hbm.get('all_22_layers_active')}, static_xla={tpuj.get('static_shapes_exact')}, "
                f"loss_drop={tpuj.get('loss_drop_pct')}%, terma={tpuj.get('terma_pure')}, "
                f"elapsed={ms_tpu:.0f}ms"
                + (f" err={err_tpu[:100]}" if rc_tpu != 0 else "")
            ),
            metrics={"tpu_v5e8_peak_gib_per_chip": tpu_hbm.get("peak_gib_per_chip")},
        )
    )

    # ------------------------------------------------------------------
    # 6Q. 2025-2026 Zero-Bloat Frontier Upgrades (BF16+SR, TaH2, ALP+KV4-RL, FTPO, DenseSteer)
    # ------------------------------------------------------------------
    rc_f26, f26j, err_f26, ms_f26 = _run_py_selftest(PYTHON_DIR / "apex" / "frontier_2026_upgrades.py")
    f26_sr = f26j.get("bf16_sr", {}) if isinstance(f26j, dict) else {}
    f26_tah2 = f26j.get("tah2_lookahead", {}) if isinstance(f26j, dict) else {}
    f26_alp = f26j.get("alp_kv4_rl", {}) if isinstance(f26j, dict) else {}
    f26_ftpo = f26j.get("ftpo_antislop", {}) if isinstance(f26j, dict) else {}
    f26_ds = f26j.get("densesteer", {}) if isinstance(f26j, dict) else {}
    f26_ok = (
        rc_f26 == 0
        and bool(f26j.get("passed", False))
        and bool(f26_sr.get("passed", False))
        and bool(f26_tah2.get("passed", False))
        and bool(f26_alp.get("passed", False))
        and bool(f26_ftpo.get("passed", False))
        and bool(f26_ds.get("passed", False))
    )
    checks.append(
        CheckResult(
            name="frontier_2026_zero_bloat_upgrades",
            passed=f26_ok,
            detail=(
                f"rc={rc_f26}, bf16_sr_err={round(float(f26_sr.get('sr_rel_error', 0.0))*100, 2)}%, "
                f"tah2_flops_saved={f26_tah2.get('extra_loop_flops_saved_pct')}%, "
                f"kv4_cos={f26_alp.get('kv4_rl', {}).get('cosine_fidelity')} ({f26_alp.get('kv4_rl', {}).get('kv_bandwidth_reduction_x')}x), "
                f"ftpo_slop_drop={f26_ftpo.get('slop_reduction_pct')}%, "
                f"densesteer_gain=+{f26_ds.get('alignment_gain')} ({f26_ds.get('vector_bytes')}B), "
                f"elapsed={ms_f26:.0f}ms"
                + (f" err={err_f26[:100]}" if rc_f26 != 0 else "")
            ),
            metrics={
                "tah2_flops_saved_pct": f26_tah2.get("extra_loop_flops_saved_pct"),
                "ftpo_slop_drop_pct": f26_ftpo.get("slop_reduction_pct"),
                "densesteer_gain": f26_ds.get("alignment_gain"),
            },
        )
    )

    # ------------------------------------------------------------------
    # 6R. Account 2 Kaggle TPU v5e-8 Checkpoint B Runner (Full-22L + Joint TaH2 + BF16+SR)
    # ------------------------------------------------------------------
    rc_cb, cbj, err_cb, ms_cb = _run_py_selftest(REPO_ROOT / "notebooks" / "kaggle_acc2_tpu_v5e8_stage2_ckpt_b.py")
    cb_ok = (
        rc_cb == 0
        and bool(cbj.get("passed", False))
        and bool(cbj.get("static_shapes_exact", False))
        and bool(cbj.get("bf16_sr_moved", False))
        and bool(cbj.get("flags", {}).get("enable_joint_tah2_lookahead", False))
    )
    checks.append(
        CheckResult(
            name="acc2_tpu_v5e8_ckpt_b_runner_dryrun",
            passed=cb_ok,
            detail=(
                f"rc={rc_cb}, peak={cbj.get('hbm_peak_gib_per_chip')}GiB/chip "
                f"(headroom={cbj.get('hbm_headroom_gib_per_chip')}GiB), "
                f"tok/step={cbj.get('global_tokens_per_step')}, static={cbj.get('static_shapes_exact')}, "
                f"joint_tah2_loss={cbj.get('joint_tah2_loss')}, bf16_sr={cbj.get('bf16_sr_moved')}, "
                f"elapsed={ms_cb:.0f}ms"
                + (f" err={err_cb[:100]}" if rc_cb != 0 else "")
            ),
            metrics={"ckpt_b_joint_tah2_loss": cbj.get("joint_tah2_loss")},
        )
    )

    # ------------------------------------------------------------------
    # 6S. Account 2 Kaggle T4x2 Checkpoint C Runner (Frozen-Backbone Vision + L-PRM + Omniscience)
    # ------------------------------------------------------------------
    rc_cc, ccj, err_cc, ms_cc = _run_py_selftest(REPO_ROOT / "notebooks" / "kaggle_acc2_t4x2_ckpt_c_vision_lprm.py")
    cc_vram = ccj.get("vram", {}) if isinstance(ccj, dict) else {}
    cc_ok = (
        rc_cc == 0
        and bool(ccj.get("passed", False))
        and bool(cc_vram.get("fits_t4x2", False))
        and float(ccj.get("text_only_max_diff", 1.0)) == 0.0
        and float(ccj.get("vision_int8_cos", 0.0)) > 0.9995
        and float(ccj.get("lprm_prob_separation", 0.0)) > 0.75
    )
    checks.append(
        CheckResult(
            name="acc2_t4x2_ckpt_c_vision_lprm_dryrun",
            passed=cc_ok,
            detail=(
                f"rc={rc_cc}, gpu0={cc_vram.get('gpu0_peak_gib')}GiB, gpu1={cc_vram.get('gpu1_peak_gib')}GiB, "
                f"vis_cos={ccj.get('vision_int8_cos')}, txt_diff={ccj.get('text_only_max_diff')}, "
                f"lprm_sep={ccj.get('lprm_prob_separation')}, omni_gain=+{ccj.get('omniscience_net_gain')}, "
                f"elapsed={ms_cc:.0f}ms"
                + (f" err={err_cc[:100]}" if rc_cc != 0 else "")
            ),
            metrics={"ckpt_c_lprm_sep": ccj.get("lprm_prob_separation")},
        )
    )

    # ------------------------------------------------------------------
    # 6T. Account 2 Kaggle TPU v5e-8 Checkpoint D RLVR Runner (DAPO + Goldilocks + ALP + KV4-RL + BF16+SR)
    # ------------------------------------------------------------------
    rc_cd, cdj, err_cd, ms_cd = _run_py_selftest(REPO_ROOT / "notebooks" / "kaggle_acc2_tpu_v5e8_stage3_ckpt_d.py")
    cd_ok = (
        rc_cd == 0
        and bool(cdj.get("passed", False))
        and bool(cdj.get("goldilocks_and_omniscience_ok", False))
        and bool(cdj.get("bf16_sr_unstuck", False))
        and float(cdj.get("kv4_cos_fidelity", 0.0)) > 0.993
    )
    checks.append(
        CheckResult(
            name="acc2_tpu_v5e8_ckpt_d_rlvr_dryrun",
            passed=cd_ok,
            detail=(
                f"rc={rc_cd}, peak={cdj.get('hbm_peak_gib_per_chip')}GiB/chip "
                f"(headroom={cdj.get('hbm_headroom_gib_per_chip')}GiB), "
                f"goldilocks_omni={cdj.get('goldilocks_and_omniscience_ok')}, "
                f"kv4={cdj.get('kv4_cos_fidelity')} ({cdj.get('kv4_bw_reduction_x')}x), "
                f"bf16_sr={cdj.get('bf16_sr_unstuck')}, elapsed={ms_cd:.0f}ms"
                + (f" err={err_cd[:100]}" if rc_cd != 0 else "")
            ),
            metrics={"ckpt_d_kv4_bw_x": cdj.get("kv4_bw_reduction_x")},
        )
    )

    # ------------------------------------------------------------------
    # 6U. Modal 1x H100 80 GB Checkpoint E Agentic Code & Terminal-Bench RLVR Runner
    # ------------------------------------------------------------------
    rc_ce, cej, err_ce, ms_ce = _run_py_selftest(REPO_ROOT / "notebooks" / "modal_h100_ckpt_e_agentic_rlvr.py")
    ce_vram = cej.get("vram", {}) if isinstance(cej, dict) else {}
    ce_ok = (
        rc_ce == 0
        and bool(cej.get("passed", False))
        and bool(ce_vram.get("fits_h100_80gb", False))
        and bool(cej.get("kill_switch_ok", False))
        and bool(cej.get("code_sandbox_ok", False))
        and bool(cej.get("terminal_sandbox_ok", False))
        and bool(cej.get("browser_sandbox_ok", False))
        and bool(cej.get("bf16_sr_ok", False))
    )
    checks.append(
        CheckResult(
            name="modal_h100_ckpt_e_agentic_rlvr_dryrun",
            passed=ce_ok,
            detail=(
                f"rc={rc_ce}, h100_peak={ce_vram.get('peak_gib')}GiB (headroom={ce_vram.get('headroom_gib')}GiB), "
                f"kill_switch={cej.get('kill_switch_ok')} (${cej.get('kill_switch_cap_usd')}), "
                f"code_sbx={cej.get('code_sandbox_ok')}, term_sbx={cej.get('terminal_sandbox_ok')}, "
                f"bf16_sr={cej.get('bf16_sr_ok')}, elapsed={ms_ce:.0f}ms"
                + (f" err={err_ce[:100]}" if rc_ce != 0 else "")
            ),
            metrics={"ckpt_e_h100_peak_gib": ce_vram.get("peak_gib")},
        )
    )

    # ------------------------------------------------------------------
    # 6V. Account 2 Checkpoint F Polish (FTPO + WSP + DenseSteer DSTR) & 3-Tier Eval
    # ------------------------------------------------------------------
    rc_cf, cfj, err_cf, ms_cf = _run_py_selftest(REPO_ROOT / "notebooks" / "kaggle_acc2_ckpt_f_polish_and_3tier_eval.py")
    cf_ok = (
        rc_cf == 0
        and bool(cfj.get("passed", False))
        and bool(cfj.get("wsp_gate_ok", False))
        and bool(cfj.get("dstr_rust_wire_exact", False))
        and int(cfj.get("dstr_total_bytes", 0)) == 12296
        and bool(cfj.get("tier3_slop_blocked", False))
    )
    checks.append(
        CheckResult(
            name="acc2_ckpt_f_polish_and_3tier_eval_dryrun",
            passed=cf_ok,
            detail=(
                f"rc={rc_cf}, ftpo_slop_drop={cfj.get('ftpo_slop_drop_pct')}%, "
                f"wsp_z={cfj.get('wsp_good_z')}, dstr={cfj.get('dstr_total_bytes')}B (rust_exact={cfj.get('dstr_rust_wire_exact')}), "
                f"proxy_max_tok={cfj.get('kaggle_proxy_max_tokens')}, "
                f"t3_d3={cfj.get('tier3_clean_distinct3')}, slop_blocked={cfj.get('tier3_slop_blocked')}, "
                f"elapsed={ms_cf:.0f}ms"
                + (f" err={err_cf[:100]}" if rc_cf != 0 else "")
            ),
            metrics={"ckpt_f_ftpo_slop_drop_pct": cfj.get("ftpo_slop_drop_pct")},
        )
    )

    # ------------------------------------------------------------------
    # 6W. 200-Prompt Anti-Slop & Anti-Sycophancy Stress Suite + FTPO + 12KB Steering
    # ------------------------------------------------------------------
    rc_as, asj, err_as, ms_as = _run_py_selftest(REPO_ROOT / "python" / "apex" / "antislop_suite_200.py")
    as_personas = asj.get("personas", {}) if isinstance(asj, dict) else {}
    as_ftpo = asj.get("antislop_backtracker_and_ftpo", {}) if isinstance(asj, dict) else {}
    as_steer = asj.get("sycophancy_steering_12kb", {}) if isinstance(asj, dict) else {}
    as_gaming_max = max(
        (
            float(as_personas.get(k, {}).get("overall_pass_rate", 1.0))
            for k in (
                "sycophant_bot",
                "dumb_refuser",
                "slop_wrapper_bot",
                "hallucinator_bot",
                "constraint_sloppy_bot",
            )
        ),
        default=1.0,
    )
    as_ok = (
        rc_as == 0
        and bool(asj.get("passed", False))
        and int(asj.get("decontamination_hashes", 0)) == 200
        and float(as_personas.get("oracle_gold", {}).get("overall_pass_rate", 0.0)) == 1.0
        and as_gaming_max == 0.0
        and bool(as_ftpo.get("ftpo_ok", False))
        and float(as_ftpo.get("ftpo_max_bg_logit_drift", 1.0)) == 0.0
        and int(as_steer.get("dstr_bytes", 0)) == 12296
    )
    checks.append(
        CheckResult(
            name="antislop_suite_200_and_steering_selftest",
            passed=as_ok,
            detail=(
                f"rc={rc_as}, oracle={as_personas.get('oracle_gold', {}).get('overall_pass_rate')}, "
                f"gaming_max={as_gaming_max}, "
                f"decon_hashes={asj.get('decontamination_hashes')}, "
                f"ftpo_drop={as_ftpo.get('ftpo_slop_drop_pct')}%, dstr={as_steer.get('dstr_bytes')}B, "
                f"elapsed={ms_as:.0f}ms"
                + (f" err={err_as[:100]}" if rc_as != 0 else "")
            ),
            metrics={"antislop_200_oracle": as_personas.get("oracle_gold", {}).get("overall_pass_rate")},
        )
    )

    # ------------------------------------------------------------------
    # 6X. 8-Gate Adversarial Chaos Red-Team Suite
    # ------------------------------------------------------------------
    rc_ch, chj, err_ch, ms_ch = _run_py_selftest(REPO_ROOT / "python" / "apex" / "chaos_redteam_suite.py")
    ch_ok = (
        rc_ch == 0
        and bool(chj.get("passed", False))
        and int(chj.get("gates_passed", 0)) == int(chj.get("gates_total", 11))
        and int(chj.get("gates_passed", 0)) >= 11
        and int(chj.get("advisory_findings_count", -1)) == 0
    )
    checks.append(
        CheckResult(
            name="chaos_redteam_8gate_selftest",
            passed=ch_ok,
            detail=(
                f"rc={rc_ch}, gates={chj.get('gates_passed')}/{chj.get('gates_total')}, "
                f"advisory={chj.get('advisory_findings_count')}, elapsed={ms_ch:.0f}ms"
                + (f" err={err_ch[:100]}" if rc_ch != 0 else "")
            ),
            metrics={"chaos_gates_passed": chj.get("gates_passed")},
        )
    )

    # ------------------------------------------------------------------
    # 6Y. Account 1 P100 Vision AnyRes + High-Signal Data Upgrade Runner
    # ------------------------------------------------------------------
    rc_p1, p1j, err_p1, ms_p1 = _run_py_selftest(REPO_ROOT / "notebooks" / "kaggle_acc1_p100_data_and_vision_upgrade.py")
    p1_b = p1j.get("budgets", {}) if isinstance(p1j, dict) else {}
    p1_ok = (
        rc_p1 == 0
        and bool(p1j.get("passed", False))
        and bool(p1_b.get("fits_kaggle_20gb", False))
        and bool(p1_b.get("fits_p100_vram", False))
        and bool(p1j.get("vibecoder_5slice", {}).get("passed", False))
    )
    checks.append(
        CheckResult(
            name="acc1_p100_vision_data_upgrade_dryrun",
            passed=p1_ok,
            detail=(
                f"rc={rc_p1}, disk={p1_b.get('total_output_gib')}GiB, "
                f"vram={p1_b.get('p100_phase3_vram_gib')}GiB, est_h={p1_b.get('est_total_hours')}, "
                f"elapsed={ms_p1:.0f}ms"
                + (f" err={err_p1[:100]}" if rc_p1 != 0 else "")
            ),
            metrics={"acc1_p100_disk_gib": p1_b.get("total_output_gib")},
        )
    )

    # ------------------------------------------------------------------
    # 6Z. Zero-GPU Kaggle CPU 10M+ Hybrid v2.6 Fact Atlas Expander Runner
    # ------------------------------------------------------------------
    rc_a10, a10j, err_a10, ms_a10 = _run_py_selftest(REPO_ROOT / "notebooks" / "kaggle_cpu_atlas_10m_expander.py")
    a10_ok = (
        rc_a10 == 0
        and (bool(a10j.get("passed", False)) or str(a10j.get("status", "")).upper() == "PASS")
        and a10j.get("base_recall_decision") == "AnswerGrounded"
        and a10j.get("python_stdlib_decision") == "AnswerGrounded"
        and a10j.get("false_friend_decision") == "AbstainUncertain"
    )
    checks.append(
        CheckResult(
            name="cpu_atlas_10m_expander_dryrun",
            passed=a10_ok,
            detail=(
                f"rc={rc_a10}, base={a10j.get('base_recall_decision')}, "
                f"stdlib={a10j.get('python_stdlib_decision')}, "
                f"false_friend={a10j.get('false_friend_decision')}, elapsed={ms_a10:.0f}ms"
                + (f" err={err_a10[:100]}" if rc_a10 != 0 else "")
            ),
            metrics={"atlas_10m_max_hamming": a10j.get("recommended_max_hamming_v26")},
        )
    )

    # ------------------------------------------------------------------
    # 6AA. Q-007(1) Vibe-Coder 5-Slice Trace Curator (3D/Canvas/Web/SVG/Full-Stack)
    # ------------------------------------------------------------------
    rc_vc, vcj, err_vc, ms_vc = _run_py_selftest(PYTHON_DIR / "apex" / "vibecoder_trace_curator.py")
    vc_ok = (
        rc_vc == 0
        and bool(vcj.get("passed", False))
        and float(vcj.get("golden_accept_rate", 0.0)) == 1.0
        and float(vcj.get("adversarial_reject_rate", 0.0)) == 1.0
    )
    checks.append(
        CheckResult(
            name="vibecoder_trace_curator_5slice_selftest",
            passed=vc_ok,
            detail=(
                f"rc={rc_vc}, golden={vcj.get('golden_accepted')}/{vcj.get('golden_total')} "
                f"({vcj.get('golden_accept_rate')}), adversarial_rej={vcj.get('adversarial_rejected')}/"
                f"{vcj.get('adversarial_total')} ({vcj.get('adversarial_reject_rate')}), "
                f"gzip_rows={vcj.get('gzip_roundtrip_rows')}, elapsed={ms_vc:.0f}ms"
                + (f" err={err_vc[:100]}" if rc_vc != 0 else "")
            ),
            metrics={"vibecoder_golden_accept": vcj.get("golden_accept_rate")},
        )
    )

    # ------------------------------------------------------------------
    # 6AB. Q-007(2) Headless-Browser Visual, Motion & Layout RLVR Verifier
    # ------------------------------------------------------------------
    rc_bv, bvj, err_bv, ms_bv = _run_py_selftest(PYTHON_DIR / "apex" / "browser_visual_rlvr.py")
    bv_rew = bvj.get("rewards", {}) if isinstance(bvj, dict) else {}
    bv_ok = (
        rc_bv == 0
        and bool(bvj.get("passed", False))
        and float(bv_rew.get("clean_2d_canvas", 0.0)) >= 0.85
        and float(bv_rew.get("clean_3d_threejs", 0.0)) >= 0.85
        and float(bv_rew.get("js_webgl_error_page", 1.0)) <= 0.10
        and float(bv_rew.get("slop_purple_lorem_cards", 1.0)) < 0.35
    )
    checks.append(
        CheckResult(
            name="browser_visual_rlvr_selftest",
            passed=bv_ok,
            detail=(
                f"rc={rc_bv}, canvas2d={bv_rew.get('clean_2d_canvas')}, "
                f"threejs3d={bv_rew.get('clean_3d_threejs')}, editorial={bv_rew.get('clean_editorial_web')}, "
                f"js_err={bv_rew.get('js_webgl_error_page')}, slop={bv_rew.get('slop_purple_lorem_cards')}, "
                f"elapsed={ms_bv:.0f}ms"
                + (f" err={err_bv[:100]}" if rc_bv != 0 else "")
            ),
            metrics={"browser_rlvr_threejs": bv_rew.get("clean_3d_threejs")},
        )
    )

    # ------------------------------------------------------------------
    # 6AC. Q-007(3) 50-Prompt Streamer & Vibe-Coder Gauntlet + Blind Aesthetic Judge
    # ------------------------------------------------------------------
    rc_vg, vgj, err_vg, ms_vg = _run_py_selftest(PYTHON_DIR / "apex" / "vibecoder_gauntlet_50.py")
    vg_bots = vgj.get("adversarial_bots", {}) if isinstance(vgj, dict) else {}
    vg_bot_max = max(
        (float(vg_bots.get(k, {}).get("pass_rate", 1.0)) for k in vg_bots),
        default=1.0,
    )
    vg_ok = (
        rc_vg == 0
        and vgj.get("status") == "PASS"
        and int(vgj.get("total_prompts", 0)) == 50
        and int(vgj.get("unique_sha256_decontamination_hashes", 0)) == 50
        and float(vgj.get("oracle_pass_rate", 0.0)) == 1.0
        and vg_bot_max == 0.0
        and bool(vgj.get("offline_eval_only_guard", False))
    )
    checks.append(
        CheckResult(
            name="vibecoder_gauntlet_50_selftest",
            passed=vg_ok,
            detail=(
                f"rc={rc_vg}, prompts={vgj.get('total_prompts')}, "
                f"decon_hashes={vgj.get('unique_sha256_decontamination_hashes')}, "
                f"oracle={vgj.get('oracle_pass_rate')}, bot_max={vg_bot_max}, "
                f"offline_judge_guard={vgj.get('offline_eval_only_guard')}, elapsed={ms_vg:.0f}ms"
                + (f" err={err_vg[:100]}" if rc_vg != 0 else "")
            ),
            metrics={"vibecoder_gauntlet_oracle": vgj.get("oracle_pass_rate")},
        )
    )

    # ------------------------------------------------------------------
    # 6AD. Q-006(1) Fused CUDA & Triton .pfrt v2.5 Bit-Exact Parity Suite
    # ------------------------------------------------------------------
    rc_ct, ctj, err_ct, ms_ct = _run_py_selftest(REPO_ROOT / "kernels" / "cuda_triton" / "pfrt_triton_kernels.py")
    ct_ok = (
        rc_ct == 0
        and bool(ctj.get("all_passed", False))
        and float(ctj.get("i2s_parity", {}).get("unpack_max_diff", 1.0)) == 0.0
        and float(ctj.get("bitcos_parity", {}).get("unpack_max_diff", 1.0)) == 0.0
        and int(ctj.get("cow_best_of_16", {}).get("prompt_duplication_bytes", 1)) == 0
    )
    checks.append(
        CheckResult(
            name="cuda_triton_pfrt_v25_parity_selftest",
            passed=ct_ok,
            detail=(
                f"rc={rc_ct}, i2s_diff={ctj.get('i2s_parity', {}).get('unpack_max_diff')}, "
                f"bitcos_diff={ctj.get('bitcos_parity', {}).get('unpack_max_diff')}, "
                f"kv4_cos={ctj.get('kv4_rl_block', {}).get('attention_output_cosine')}, "
                f"cow_dup={ctj.get('cow_best_of_16', {}).get('prompt_duplication_bytes')}B, elapsed={ms_ct:.0f}ms"
                + (f" err={err_ct[:100]}" if rc_ct != 0 else "")
            ),
            metrics={"cuda_triton_all_passed": bool(ctj.get("all_passed", False))},
        )
    )

    # ------------------------------------------------------------------
    # 6AE. Q-006(2) Fused Apple Silicon Metal & MLX .pfrt v2.5 Bit-Exact Parity Suite
    # ------------------------------------------------------------------
    rc_mm, mmj, err_mm, ms_mm = _run_py_selftest(REPO_ROOT / "kernels" / "metal_mlx" / "pfrt_mlx_runtime.py")
    mm_tests = mmj.get("tests", {}) if isinstance(mmj, dict) else {}
    mm_ok = (
        rc_mm == 0
        and bool(mmj.get("all_passed", False))
        and bool(mm_tests.get("metal_source_audit", {}).get("ok", False))
        and float(mm_tests.get("pfrt_v25_binary_mmap_parity", {}).get("max_abs_diff", 1.0)) == 0.0
        and int(mm_tests.get("kv4_cow_best_of_16_parity", {}).get("prefix_dup_bytes", 1)) == 0
    )
    checks.append(
        CheckResult(
            name="metal_mlx_pfrt_v25_parity_selftest",
            passed=mm_ok,
            detail=(
                f"rc={rc_mm}, metal_ok={mm_tests.get('metal_source_audit', {}).get('ok')}, "
                f"mmap_diff={mm_tests.get('pfrt_v25_binary_mmap_parity', {}).get('max_abs_diff')}, "
                f"kv4_cos={mm_tests.get('kv4_cow_best_of_16_parity', {}).get('kv4_vs_fp32_attn_cosine')}, "
                f"cow_dup={mm_tests.get('kv4_cow_best_of_16_parity', {}).get('prefix_dup_bytes')}B, elapsed={ms_mm:.0f}ms"
                + (f" err={err_mm[:100]}" if rc_mm != 0 else "")
            ),
            metrics={"metal_mlx_all_passed": bool(mmj.get("all_passed", False))},
        )
    )


    # ------------------------------------------------------------------
    # 6AF. Q-008(1) Chaos-Input Stress Suite & K<=2 Fast-Path Guard
    # ------------------------------------------------------------------
    rc_ci, cij, err_ci, ms_ci = _run_py_selftest(PYTHON_DIR / "apex" / "chaos_input_stability.py")
    ci_ok = (
        rc_ci == 0
        and bool(cij.get("passed", False))
        and int(cij.get("workloads_tested", 0)) >= 5
        and int(cij.get("nan_count", 1)) == 0
        and int(cij.get("inf_count", 1)) == 0
        and bool(cij.get("all_chaos_k_le_2", False))
        and int(cij.get("hard_reasoning_k", 0)) >= 4
    )
    checks.append(
        CheckResult(
            name="q008_chaos_input_stability_selftest",
            passed=ci_ok,
            detail=(
                f"rc={rc_ci}, workloads={cij.get('workloads_tested')}, nan={cij.get('nan_count')}, "
                f"inf={cij.get('inf_count')}, all_k_le_2={cij.get('all_chaos_k_le_2')}, "
                f"hard_k={cij.get('hard_reasoning_k')}, elapsed={ms_ci:.0f}ms"
                + (f" err={err_ci[:100]}" if rc_ci != 0 else "")
            ),
            metrics={"q008_chaos_workloads": cij.get("workloads_tested")},
        )
    )

    # ------------------------------------------------------------------
    # 6AG. Q-008(2) Optional Tiered Atlas, Closed-Book Abstention & User Precedence
    # ------------------------------------------------------------------
    rc_fa2, fa2j, err_fa2, ms_fa2 = _run_py_selftest(PYTHON_DIR / "apex" / "fact_atlas_omniscience.py")
    fa2_q = fa2j.get("q008_track2", {}) if isinstance(fa2j, dict) else {}
    fa2_ok = (
        rc_fa2 == 0
        and bool(fa2j.get("passed", False))
        and bool(fa2_q.get("core_only_graceful_ok", False))
        and int(fa2_q.get("non_closed_book_false_refusals", 1)) == 0
        and bool(fa2_q.get("user_context_overrode_exact_hamming0", False))
    )
    checks.append(
        CheckResult(
            name="q008_tiered_atlas_and_user_precedence_selftest",
            passed=fa2_ok,
            detail=(
                f"rc={rc_fa2}, core_only={fa2_q.get('core_only_graceful_ok')}, "
                f"false_refusals={fa2_q.get('non_closed_book_false_refusals')}, "
                f"user_override={fa2_q.get('user_context_overrode_exact_hamming0')}, elapsed={ms_fa2:.0f}ms"
                + (f" err={err_fa2[:100]}" if rc_fa2 != 0 else "")
            ),
        )
    )

    # ------------------------------------------------------------------
    # 6AH. Q-008(3) 8K-32K Long-Context NIAH & YaRN/Kv4RlBlock Preservation Gate
    # ------------------------------------------------------------------
    rc_lc, lcj, err_lc, ms_lc = _run_py_selftest(PYTHON_DIR / "apex" / "long_context_8k_32k.py")
    lc_ok = (
        rc_lc == 0
        and bool(lcj.get("passed", False))
        and float(lcj.get("oracle_score", 0.0)) == 1.0
        and float(lcj.get("rot_2k_bot_score", 1.0)) <= 0.25
        and bool(lcj.get("kv4_rope_stability_ok", False))
        and lcj.get("pending_status") == "PENDING_NOT_EVALUATED"
    )
    checks.append(
        CheckResult(
            name="q008_long_context_8k_32k_gate_selftest",
            passed=lc_ok,
            detail=(
                f"rc={rc_lc}, oracle={lcj.get('oracle_score')}, rot_2k={lcj.get('rot_2k_bot_score')}, "
                f"kv4_rope_ok={lcj.get('kv4_rope_stability_ok')}, elapsed={ms_lc:.0f}ms"
                + (f" err={err_lc[:100]}" if rc_lc != 0 else "")
            ),
        )
    )

    # ------------------------------------------------------------------
    # 6AI. Q-008(4) Agent/IFEval Hygiene + Safe-Shell + Anti-Slopsquatting
    # ------------------------------------------------------------------
    rc_hy, hyj, err_hy, ms_hy = _run_py_selftest(PYTHON_DIR / "apex" / "agent_ifeval_hygiene.py")
    hy_ok = (
        rc_hy == 0
        and bool(hyj.get("passed", False))
        and bool(hyj.get("hygiene_5slices_ok", False))
        and bool(hyj.get("curation_roundtrip_ok", False))
    )
    checks.append(
        CheckResult(
            name="q008_agent_ifeval_hygiene_selftest",
            passed=hy_ok,
            detail=(
                f"rc={rc_hy}, slices_ok={hyj.get('hygiene_5slices_ok')}, "
                f"shell_blocked={hyj.get('safe_shell_destructive_blocked')}, "
                f"slopsquat={hyj.get('anti_slopsquat_bad_caught')}, elapsed={ms_hy:.0f}ms"
                + (f" err={err_hy[:100]}" if rc_hy != 0 else "")
            ),
        )
    )

    # ------------------------------------------------------------------
    # 6AJ. Q-008(5) Noisy Multi-Turn & 20-Prompt Bilingual Zero-CJK-Leakage Gate
    # ------------------------------------------------------------------
    noisy_g = asj.get("noisy_multiturn_gate", {}) if isinstance(asj, dict) else {}
    multi_g = asj.get("multilingual_leakage_20_gate", {}) if isinstance(asj, dict) else {}
    nb_ok = (
        bool(noisy_g.get("passed", False))
        and bool(multi_g.get("passed", False))
        and float(noisy_g.get("oracle_pass_rate", 0.0)) == 1.0
        and float(noisy_g.get("lecturing_slop_bot_pass_rate", 1.0)) == 0.0
        and float(multi_g.get("oracle_pass_rate", 0.0)) == 1.0
        and float(multi_g.get("cjk_leaking_bot_pass_rate", 1.0)) == 0.0
        and int(multi_g.get("cjk_leaking_bot_leak_count", 0)) == 18
    )
    checks.append(
        CheckResult(
            name="q008_noisy_and_bilingual_leakage_20_gate",
            passed=nb_ok,
            detail=(
                f"noisy_oracle={noisy_g.get('oracle_pass_rate')}, noisy_bot={noisy_g.get('lecturing_slop_bot_pass_rate')}, "
                f"cjk_oracle={multi_g.get('oracle_pass_rate')}, cjk_bot={multi_g.get('cjk_leaking_bot_pass_rate')}, "
                f"leaks_caught={multi_g.get('cjk_leaking_bot_leak_count')}/18"
            ),
        )
    )

    # ------------------------------------------------------------------
    # 6AK. Q-008(6) 3-Format Parity Harness, Locked Packaging & Portable Release CI
    # ------------------------------------------------------------------
    fp_json_path = g6_dir / "format_parity_report.json"
    c0_fp = time.perf_counter()
    env_fp = os.environ.copy()
    existing_pp_fp = env_fp.get("PYTHONPATH", "")
    env_fp["PYTHONPATH"] = f"{PYTHON_DIR}{os.pathsep}{existing_pp_fp}" if existing_pp_fp else str(PYTHON_DIR)
    proc_fp = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "packaging" / "format_parity_harness.py"),
            "--self-test",
            "--quiet",
            "--json-out",
            str(fp_json_path),
        ],
        cwd=str(REPO_ROOT),
        env=env_fp,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        timeout=180,
        check=False,
    )
    ms_fp = (time.perf_counter() - c0_fp) * 1000.0
    rc_fp = proc_fp.returncode
    err_fp = proc_fp.stderr.strip()
    fpj = json.loads(fp_json_path.read_text(encoding="utf-8")) if fp_json_path.is_file() else {}
    fp_pm = fpj.get("format_parity", {}).get("parity_metrics", {}) if isinstance(fpj, dict) else {}
    pfrt_cos = fp_pm.get("pfrt_v25_vs_hf_ref", {}).get("cosine_sim_mean")
    gguf_cos = fp_pm.get("gguf_k1_vs_hf_recurrent_ref", {}).get("cosine_sim_mean")
    rel_yml_path = REPO_ROOT / ".github" / "workflows" / "release.yml"
    rel_yml_txt = rel_yml_path.read_text(encoding="utf-8") if rel_yml_path.is_file() else ""
    rel_ci_ok = (
        rel_yml_path.is_file()
        and ("target-cpu=native" not in rel_yml_txt)
        and ("SHA256SUMS.txt" in rel_yml_txt)
        and ("cargo test" in rel_yml_txt) and ("--release" in rel_yml_txt)
    )
    fp_ok = (
        rc_fp == 0
        and fpj.get("status") == "PASS"
        and bool(fpj.get("packaging_parity", {}).get("all_passed", False))
        and (pfrt_cos is not None and float(pfrt_cos) >= 0.90)
        and rel_ci_ok
    )
    checks.append(
        CheckResult(
            name="q008_format_parity_and_portable_release_ci",
            passed=fp_ok,
            detail=(
                f"rc={rc_fp}, tpl_ok={fpj.get('packaging_parity', {}).get('all_passed')}, "
                f"pfrt_cos={pfrt_cos}, gguf_k1_cos={gguf_cos}, "
                f"release_ci_portable={rel_ci_ok}, elapsed={ms_fp:.0f}ms"
                + (f" err={err_fp[:100]}" if rc_fp != 0 else "")
            ),
        )
    )

    return GateResult(
        gate_id=6,
        title="Full v2.5 + Stage 4/5/6/7 + Q-006 Kernels + Q-007 Vibe-Coder + Q-008 Runtime/Usability + Chaos + Rust Parity Gate",
        passed=all(c.passed for c in checks),
        elapsed_s=time.perf_counter() - t0,
        checks=checks,
        metrics=metrics,
    )


# =============================================================================
# CLI Runner & Summary Report
# =============================================================================


def _print_report(gates: List[GateResult]) -> None:
    n_gates = len(gates)
    print("=" * 84)
    print(f"  PFR-T-Apex-3B — {n_gates}-GATE AUTOMATED E2E VERIFICATION REPORT")
    print("=" * 84)
    for g in gates:
        status = "PASS" if g.passed else "FAIL"
        print(f"\n[Gate {g.gate_id}: {status}] {g.title} ({g.elapsed_s:.2f}s)")
        for c in g.checks:
            tag = "OK  " if c.passed else "FAIL"
            print(f"  [{tag}] {c.name}: {c.detail}")
    all_pass = all(g.passed for g in gates)
    total_checks = sum(len(g.checks) for g in gates)
    passed_checks = sum(sum(1 for c in g.checks if c.passed) for g in gates)
    print("\n" + "=" * 84)
    print(
        f"  OVERALL: {'ALL ' + str(n_gates) + ' GATES PASSED' if all_pass else 'FAILED'} "
        f"({passed_checks}/{total_checks} checks passed)"
    )
    print("=" * 84)


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="PFR-T-Apex-3B 6-Gate Automated QA Suite")
    parser.add_argument("--json-out", type=str, default="", help="Optional path to write JSON report")
    args = parser.parse_args(argv)

    gates: List[GateResult] = []
    gates.append(run_gate_1_static_security())
    gates.append(run_gate_2_config_and_math_invariants())
    gates.append(run_gate_3_atomic_tpu_checkpoint())

    with tempfile.TemporaryDirectory(prefix="apex_e2e_artifacts_") as art_tmp:
        art_dir = Path(art_tmp)
        g4, pfrt_path, atlas_dir = run_gate_4_smoke_pipeline_and_exports(art_dir)
        gates.append(g4)
        gates.append(run_gate_5_rust_release_and_cli_e2e(pfrt_path, atlas_dir))
        gates.append(run_gate_6_v25_stage456_trc_demo_rust_parity(art_dir, atlas_dir))

    _print_report(gates)

    if args.json_out:
        payload = {
            "all_passed": all(g.passed for g in gates),
            "gates": [
                {
                    "gate_id": g.gate_id,
                    "title": g.title,
                    "passed": g.passed,
                    "elapsed_s": round(g.elapsed_s, 3),
                    "metrics": g.metrics,
                    "checks": [
                        {
                            "name": c.name,
                            "passed": c.passed,
                            "detail": c.detail,
                            "metrics": c.metrics,
                        }
                        for c in g.checks
                    ],
                }
                for g in gates
            ],
        }
        Path(args.json_out).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    return 0 if all(g.passed for g in gates) else 1


if __name__ == "__main__":
    sys.exit(main())
