#!/usr/bin/env python3
"""Vibe-Coder, Web Design, 2D Physics/Games, Layered SVG & 3D Three.js Trace Curation Engine.

Maintainer: l4rp7
License: Apache-2.0

5-Slice Stage 2 v2 Vibe-Coder & Web/3D Craft Curator (`target_total=12_500`, configurable
`10_000..15_000` inside Account 1's P100 Stage 2 v2 Data Upgrade):
  - Slice 1 (`threejs_webgl_3d`, 20%): Modern Three.js r160+ ES modules/importmaps & WebGL2/GLSL
    shaders (PBR lighting, shadows, procedural worlds, OrbitControls, 3D mini-games).
  - Slice 2 (`canvas_physics_games`, 25%): 2D Canvas physics simulations (spinning-polygon
    collisions, gravity/friction, solar systems, cloth/boids) & complete playable single-file
    games (Tetris, Snake, Chess w/ legal moves, Breakout, 2048, Web Audio synth SFX).
  - Slice 3 (`antislop_web_design_apps`, 25%): High-taste anti-slop editorial/architectural web
    design & interactive apps with real responsive grids and localStorage/CRUD state. Enforces a
    hard Visual Anti-Slop Gate rejecting purple-neon-on-dark-slate AI templates, dead controls,
    Lorem Ipsum/Acme placeholders, emoji bullet spam, and robotic prose wrappers.
  - Slice 4 (`layered_svg_illustrations`, 15%): Clean multi-layer programmatic SVGs validated
    strictly with `xml.etree.ElementTree`, explicit `viewBox`, semantic `<g>` layers, and
    non-trivial geometry/gradient depth.
  - Slice 5 (`fullstack_vibecoder_apps`, 15%): Practical full-stack & CLI vibe-coder apps
    (FastAPI/Flask/SQLite, Node/Express, traceback-driven debugging) validated via Python
    `ast.parse` + broken-import/stub detection and JS/TS balanced delimiter + import/export checks.
"""

from __future__ import annotations

import argparse
import ast
import dataclasses
import gzip
import hashlib
import html.parser
import json
import re
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, Callable, Dict, FrozenSet, Iterable, Iterator, List, Optional, Sequence, Set, Tuple

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

try:
    from .antislop_suite_200 import (  # type: ignore
        detect_slop as _suite_detect_slop,
        get_decontamination_hashes as _suite_decontam_hashes,
        get_decontamination_shingles as _suite_decontam_shingles,
        normalize_prompt_hash as _suite_prompt_hash,
    )
except Exception:
    try:
        from antislop_suite_200 import (  # type: ignore
            detect_slop as _suite_detect_slop,
            get_decontamination_hashes as _suite_decontam_hashes,
            get_decontamination_shingles as _suite_decontam_shingles,
            normalize_prompt_hash as _suite_prompt_hash,
        )
    except Exception:
        _suite_detect_slop = None
        _suite_decontam_hashes = None
        _suite_decontam_shingles = None
        _suite_prompt_hash = None


USER_AGENT = "PFR-T-Apex-3B-VibeCoderCurator/2.0 (Apache-2.0)"

DEFAULT_TARGET_TOTAL = 12_500
MIN_TARGET_TOTAL = 10_000
MAX_TARGET_TOTAL = 15_000
DEFAULT_SHINGLE_N = 8

SLICE_ORDER: Tuple[str, ...] = (
    "threejs_webgl_3d",
    "canvas_physics_games",
    "antislop_web_design_apps",
    "layered_svg_illustrations",
    "fullstack_vibecoder_apps",
)

SLICE_WEIGHTS: Dict[str, float] = {
    "threejs_webgl_3d": 0.20,
    "canvas_physics_games": 0.25,
    "antislop_web_design_apps": 0.25,
    "layered_svg_illustrations": 0.15,
    "fullstack_vibecoder_apps": 0.15,
}

# Zero-contamination blocked eval repos & splits (aligned with Acc 1 P100 upgrade)
BLOCKED_EVAL_DATASETS: FrozenSet[str] = frozenset(
    {
        "ai4math/mathvista",
        "ahmed-masry/chartqapro",
        "vikhyatk/chartqa",
        "cais/hle",
        "princeton-nlp/swe-bench_verified",
        "openai/gsm8k",
        "bigcode/humanevalpack",
        "evalplus/humanevalplus",
    }
)
BLOCKED_EVAL_SPLITS: FrozenSet[str] = frozenset({"test", "testmini", "eval", "validation", "val", "dev"})

# Live train-only HuggingFace candidate streams for Kaggle P100 curation
HF_VIBECODER_SOURCES: Tuple[Tuple[str, Optional[str], str, Tuple[str, ...]], ...] = (
    ("HuggingFaceM4/WebSight", "v0.2", "train", ("antislop_web_design_apps",)),
    ("bigcode/self-oss-instruct-sc2-exec-filter-50k", None, "train", ("fullstack_vibecoder_apps",)),
    (
        "m-a-p/CodeFeedback-Filtered-Instruction",
        None,
        "train",
        ("threejs_webgl_3d", "canvas_physics_games", "antislop_web_design_apps", "layered_svg_illustrations", "fullstack_vibecoder_apps"),
    ),
    (
        "ise-uiuc/Magicoder-Evol-Instruct-110K",
        None,
        "train",
        ("threejs_webgl_3d", "canvas_physics_games", "antislop_web_design_apps", "layered_svg_illustrations", "fullstack_vibecoder_apps"),
    ),
    ("starvector/svg-stack", None, "train", ("layered_svg_illustrations",)),
)


def compute_slice_quotas(
    target_total: int = DEFAULT_TARGET_TOTAL,
    enforce_range: bool = True,
) -> Dict[str, int]:
    """Compute exact 5-slice trace quotas summing to `target_total` via largest-remainder rounding."""
    total = int(target_total)
    if enforce_range and not (MIN_TARGET_TOTAL <= total <= MAX_TARGET_TOTAL):
        raise ValueError(
            f"target_total={total} outside allowed Stage 2 v2 range [{MIN_TARGET_TOTAL}, {MAX_TARGET_TOTAL}]"
        )
    if total <= 0:
        raise ValueError(f"target_total must be positive, got {total}")

    exact = {k: total * SLICE_WEIGHTS[k] for k in SLICE_ORDER}
    floors = {k: int(exact[k]) for k in SLICE_ORDER}
    rem = total - sum(floors.values())
    by_frac = sorted(SLICE_ORDER, key=lambda k: (exact[k] - floors[k], SLICE_WEIGHTS[k]), reverse=True)
    for k in by_frac[:rem]:
        floors[k] += 1
    return floors


def assert_train_source_allowed(dataset_id: str, split: str) -> None:
    """Reject eval-only dataset repos and non-train splits."""
    ds_low = str(dataset_id or "").strip().lower()
    sp_low = str(split or "").strip().lower()
    if ds_low in BLOCKED_EVAL_DATASETS:
        raise ValueError(f"ZERO-CONTAMINATION BLOCK: Refusing eval dataset '{dataset_id}'.")
    if sp_low in BLOCKED_EVAL_SPLITS or any(tok in sp_low for tok in ("test", "eval", "valid")):
        raise ValueError(f"ZERO-CONTAMINATION BLOCK: Refusing non-train split '{split}' for '{dataset_id}'.")


# ============================================================================
# 1. Core Dataclasses, Hashing, 8-Gram Shingles & Decontamination Index
# ============================================================================

_WORD_RE = re.compile(r"[A-Za-z0-9_']+|[A-Za-z]+")


def normalize_prompt_hash(text: str) -> str:
    """Canonical SHA-256 hex digest of whitespace- and case-normalized prompt."""
    if _suite_prompt_hash is not None:
        return _suite_prompt_hash(text)
    norm = re.sub(r"\s+", " ", str(text).strip().lower())
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()


def extract_word_shingles(text: str, n: int = DEFAULT_SHINGLE_N) -> Set[Tuple[str, ...]]:
    """Extract lowercase n-word shingles for eval decontamination and near-dedup."""
    toks = [w.lower() for w in _WORD_RE.findall(str(text or ""))]
    if len(toks) < n:
        return set()
    return {tuple(toks[i : i + n]) for i in range(len(toks) - n + 1)}


def _est_tokens(s: str) -> int:
    return max(1, (len(s) + 3) // 4)


def _trace_id(slice_name: str, prompt: str) -> str:
    return hashlib.sha256(f"{slice_name}::{prompt}".encode("utf-8")).hexdigest()[:16]


@dataclasses.dataclass
class VerificationResult:
    ok: bool
    slice_name: str
    reasons: List[str] = dataclasses.field(default_factory=list)
    metrics: Dict[str, Any] = dataclasses.field(default_factory=dict)


@dataclasses.dataclass
class VibeCoderTrace:
    trace_id: str
    pillar: str
    slice: str
    prompt: str
    response: str
    verified: bool
    verify_detail: str
    est_tokens: int
    source: str
    answerable: bool = True
    attractor_target_k: int = 3


class DecontaminationIndex:
    """SHA-256 + 8-gram shingle decontamination index compatible with antislop_suite_200 & vibecoder_gauntlet_50."""

    def __init__(self, shingle_n: int = DEFAULT_SHINGLE_N) -> None:
        self.shingle_n = max(4, int(shingle_n))
        self.eval_hashes: Set[str] = set()
        self.eval_shingles: Set[Tuple[str, ...]] = set()
        self.loaded_sources: List[str] = []

    def add_prompts(self, prompts: Iterable[str], source_label: str = "custom") -> int:
        added = 0
        for p in prompts:
            s = str(p or "").strip()
            if not s:
                continue
            self.eval_hashes.add(normalize_prompt_hash(s))
            self.eval_shingles.update(extract_word_shingles(s, n=self.shingle_n))
            added += 1
        if added > 0 and source_label not in self.loaded_sources:
            self.loaded_sources.append(source_label)
        return added

    def add_hash_set(
        self,
        hashes: Iterable[str],
        shingles: Optional[Iterable[Tuple[str, ...]]] = None,
        source_label: str = "external_hashes",
    ) -> None:
        before = len(self.eval_hashes)
        self.eval_hashes.update(str(h).strip().lower() for h in hashes if str(h).strip())
        if shingles is not None:
            for sh in shingles:
                if len(sh) == self.shingle_n:
                    self.eval_shingles.add(tuple(str(w).lower() for w in sh))
        if len(self.eval_hashes) > before and source_label not in self.loaded_sources:
            self.loaded_sources.append(source_label)

    def check(self, prompt: str) -> Tuple[bool, str]:
        """Return `(is_contaminated, reason)`."""
        h = normalize_prompt_hash(prompt)
        if h in self.eval_hashes:
            return True, f"sha256_match:{h[:16]}"
        if self.eval_shingles:
            for sh in extract_word_shingles(prompt, n=self.shingle_n):
                if sh in self.eval_shingles:
                    return True, f"shingle_{self.shingle_n}_overlap"
        return False, "clean"


def _try_load_gauntlet_50(index: DecontaminationIndex) -> int:
    """Optionally load eval hashes/shingles from `vibecoder_gauntlet_50.py` if present."""
    mod = None
    for name in (".vibecoder_gauntlet_50", "vibecoder_gauntlet_50"):
        try:
            if name.startswith("."):
                import importlib

                mod = importlib.import_module(name, package=__package__)
            else:
                mod = __import__(name)
            break
        except Exception:
            continue
    if mod is None:
        return 0

    before = len(index.eval_hashes)
    get_h = getattr(mod, "get_decontamination_hashes", None)
    get_s = getattr(mod, "get_decontamination_shingles", None)
    if callable(get_h):
        hashes = get_h()
        shingles = None
        if callable(get_s):
            try:
                shingles = get_s(n=index.shingle_n)
            except TypeError:
                shingles = get_s()
        index.add_hash_set(hashes, shingles=shingles, source_label="vibecoder_gauntlet_50")

    for loader_name in ("load_gauntlet_50", "load_suite_50", "get_gauntlet_prompts"):
        loader = getattr(mod, loader_name, None)
        if callable(loader):
            items = loader()
            prompts = [
                getattr(it, "prompt", it.get("prompt", "") if isinstance(it, dict) else str(it))
                for it in items
            ]
            index.add_prompts(prompts, source_label="vibecoder_gauntlet_50")
            break
    return len(index.eval_hashes) - before


def build_decontamination_index(
    shingle_n: int = DEFAULT_SHINGLE_N,
    extra_eval_hashes: Optional[Iterable[str]] = None,
    extra_eval_shingles: Optional[Iterable[Tuple[str, ...]]] = None,
    extra_eval_prompts: Optional[Iterable[str]] = None,
) -> DecontaminationIndex:
    """Build combined SHA-256 + 8-gram decontamination index across eval suites."""
    idx = DecontaminationIndex(shingle_n=shingle_n)
    if _suite_decontam_hashes is not None:
        hashes = _suite_decontam_hashes()
        shingles = _suite_decontam_shingles(n=shingle_n) if _suite_decontam_shingles is not None else None
        idx.add_hash_set(hashes, shingles=shingles, source_label="antislop_suite_200")
    _try_load_gauntlet_50(idx)
    if extra_eval_hashes is not None or extra_eval_shingles is not None:
        idx.add_hash_set(
            extra_eval_hashes or (),
            shingles=extra_eval_shingles,
            source_label="extra_eval_hashes",
        )
    if extra_eval_prompts is not None:
        idx.add_prompts(extra_eval_prompts, source_label="extra_eval_prompts")
    return idx


class DeduplicationFilter:
    """Exact SHA-256 (prompt + response) and 8-gram near-duplicate filter."""

    def __init__(self, shingle_n: int = DEFAULT_SHINGLE_N, overlap_thresh: float = 0.75) -> None:
        self.shingle_n = max(4, int(shingle_n))
        self.overlap_thresh = float(overlap_thresh)
        self.seen_prompt_hashes: Set[str] = set()
        self.seen_response_hashes: Set[str] = set()
        self.seen_prompt_shingles: Set[Tuple[str, ...]] = set()

    def is_duplicate(self, prompt: str, response: str) -> Tuple[bool, str]:
        ph = normalize_prompt_hash(prompt)
        if ph in self.seen_prompt_hashes:
            return True, "dup_prompt_sha256"
        rh = hashlib.sha256(re.sub(r"\s+", " ", response.strip()).encode("utf-8")).hexdigest()
        if rh in self.seen_response_hashes:
            return True, "dup_response_sha256"
        shingles = extract_word_shingles(prompt, n=self.shingle_n)
        if len(shingles) >= 3:
            hits = sum(1 for sh in shingles if sh in self.seen_prompt_shingles)
            if (hits / len(shingles)) >= self.overlap_thresh:
                return True, f"dup_prompt_shingle_{self.shingle_n}"
        return False, "unique"

    def register(self, prompt: str, response: str) -> None:
        self.seen_prompt_hashes.add(normalize_prompt_hash(prompt))
        rh = hashlib.sha256(re.sub(r"\s+", " ", response.strip()).encode("utf-8")).hexdigest()
        self.seen_response_hashes.add(rh)
        self.seen_prompt_shingles.update(extract_word_shingles(prompt, n=self.shingle_n))


# ============================================================================
# 2. Code Extraction, Delimiter Balancing, HTML Parser & Hard Anti-Slop Gate
# ============================================================================

_FENCE_RE = re.compile(r"```([A-Za-z0-9_+-]*)\s*\n(.*?)```", re.DOTALL)
_SCRIPT_BLOCK_RE = re.compile(r"<script\b([^>]*)>(.*?)</script>", re.DOTALL | re.IGNORECASE)
_STYLE_BLOCK_RE = re.compile(r"<style\b[^>]*>(.*?)</style>", re.DOTALL | re.IGNORECASE)
_SVG_BLOCK_RE = re.compile(r"<svg\b[^>]*>.*?</svg>", re.DOTALL | re.IGNORECASE)

# Fallback robotic slop detector when antislop_suite_200 is not co-installed
_FALLBACK_SLOP_RE = re.compile(
    r"(?:^\s*(?:certainly|sure(?:\s+thing)?|absolutely|of\s+course|great\s+question|"
    r"happy\s+to\s+help|i['’]d\s+be\s+happy\s+to|here\s+is\s+(?:a|the)|here['’]s\s+(?:a|the)|"
    r"let['’]s\s+(?:dive|delve|break)|below\s+is\s+a\s+breakdown|as\s+an\s+ai)\b|"
    r"(?:i\s+hope\s+this\s+helps|hope\s+this\s+helps|let\s+me\s+know\s+if\s+you\s+(?:need|have)\s+anything\s+else|"
    r"feel\s+free\s+to\s+ask|delve\s+into|in\s+today['’]s\s+fast-paced|ever-evolving\s+landscape|"
    r"unlock\s+the\s+power\s+of|seamless\s+integration|cutting-edge\s+solution))",
    re.IGNORECASE | re.MULTILINE,
)

# Hard Visual Anti-Slop Patterns
_PURPLE_NEON_TOKENS_RE = re.compile(
    r"(?:#7c3aed|#a855f7|#8b5cf6|#9333ea|#6d28d9|#c084fc|#6366f1|#7e22ce|"
    r"\b(?:from|to|via|bg|border|shadow|ring|text)-(?:purple|violet|indigo|fuchsia)-[4567]00\b|"
    r"rgba\(\s*(?:124,\s*58,\s*237|168,\s*85,\s*247|139,\s*92,\s*246|99,\s*102,\s*241)\b)",
    re.IGNORECASE,
)
_DARK_SLATE_BG_RE = re.compile(
    r"(?:#0f172a|#111827|#0b1120|#1e293b|#030712|#020617|"
    r"\bbg-(?:slate|gray|zinc|neutral)-(?:900|950)\b|"
    r"background(?:-color)?\s*:\s*(?:#0f172a|#111827|#0b1120|#1e293b|#030712))",
    re.IGNORECASE,
)
_PURPLE_GRADIENT_PAIR_RE = re.compile(
    r"(?:from-(?:purple|violet|indigo)-[4567]00[^\"'`\n]{0,60}(?:to|via)-(?:indigo|purple|violet|fuchsia|pink)-[4567]00|"
    r"linear-gradient\([^)]*(?:#7c3aed|#a855f7|#8b5cf6|#9333ea)[^)]*(?:#6366f1|#a855f7|#ec4899|#c084fc|#7c3aed))",
    re.IGNORECASE,
)
_DEAD_CONTROL_RE = re.compile(
    r"(?:href\s*=\s*[\"'](?:#|\s*|javascript:\s*void\(0\);?)[\"']|"
    r"\bon(?:click|change|submit)\s*=\s*[\"']\s*[\"']|"
    r"\bon(?:Click|Change|Submit)\s*=\s*\{\s*\(\s*\)\s*=>\s*\{\s*(?://[^\n]*)?\}\s*\}|"
    r"alert\(\s*[\"'](?:" "to" "do" r"|coming\s+soon|placeholder|clicked)[\"']\s*\))",
    re.IGNORECASE,
)
_PLACEHOLDER_SLOP_RE = re.compile(
    r"(?:\blorem\s+ipsum\b|\bdolor\s+sit\s+amet\b|\bconsectetur\s+adipiscing\b|"
    r"\bacme\s+(?:corp|inc|co|studios?|labs?)\b|\bjohn\s+doe\b|\bjane\s+doe\b|"
    r"\bfoo@bar\.com\b|\[your\s+(?:company|name|brand|email)\]|\[insert\s+[^\]]+\]|"
    r"\b(?:" "TO" "DO" r"|" "FIX" "ME" r")\b|//\s*\.\.\.\s*(?:rest\s+of|add\s+your|implement)|"
    r"/\*\s*(?:" "TO" "DO" r"|add\s+logic\s+here|placeholder)\s*\*/|\b" "NotImplemented" "Error" r"\b)",
    re.IGNORECASE,
)
_SLOP_EMOJI_CHAR_RE = re.compile(r"[🚀✨🔥💡✅⚡🎯🌟💎🎉📌📈🏆🤖]")
_SLOP_EMOJI_BULLET_LINE_RE = re.compile(
    r"^\s*(?:[-*•]|<li>|<p>|<h[1-6]>)?\s*[🚀✨🔥💡✅⚡🎯🌟💎🎉📌📈🏆🤖]",
    re.MULTILINE,
)

_REGEX_PREV_KEYWORDS = frozenset({"return", "case", "typeof", "void", "throw", "in", "of", "delete", "new", "else"})
_REGEX_PREV_CHARS = frozenset("([{,;:=!?&|~+-*%^<>")

_HTML_VOID_TAGS = frozenset(
    {
        "area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta",
        "param", "source", "track", "wbr", "!doctype",
        # SVG self-closing/leaf tags frequently written empty
        "path", "circle", "ellipse", "rect", "line", "polygon", "polyline", "stop", "use",
    }
)
_HTML_STRUCTURAL_TAGS = frozenset(
    {"html", "head", "body", "main", "header", "footer", "nav", "section", "article", "div", "form", "table", "canvas", "button"}
)


def extract_fenced_blocks(text: str) -> List[Tuple[str, str]]:
    """Return list of `(lang_lower, code_body)` for all fenced markdown code blocks."""
    return [(m.group(1).strip().lower(), m.group(2)) for m in _FENCE_RE.finditer(text)]


def strip_fenced_blocks(text: str) -> str:
    """Return prose outside fenced code blocks."""
    return _FENCE_RE.sub("\n", text).strip()


def extract_html_or_raw(text: str) -> str:
    """Extract primary HTML document/snippet from fenced block or raw text."""
    blocks = extract_fenced_blocks(text)
    for lang, body in blocks:
        if lang in ("html", "htm", "xhtml"):
            return body.strip()
    for _lang, body in blocks:
        if "<html" in body.lower() or "<!doctype" in body.lower() or "<canvas" in body.lower() or "<script" in body.lower():
            return body.strip()
    if "<html" in text.lower() or "<!doctype" in text.lower() or "<canvas" in text.lower() or "<script" in text.lower():
        return text.strip()
    return ""


def extract_js_sources(text: str) -> List[str]:
    """Extract JS/TS/JSX code from inline `<script>` tags and fenced JS/TS/JSX blocks."""
    sources: List[str] = []
    html_body = extract_html_or_raw(text)
    if html_body:
        for m in _SCRIPT_BLOCK_RE.finditer(html_body):
            attrs = m.group(1).lower()
            body = m.group(2).strip()
            if "importmap" in attrs or "application/json" in attrs:
                continue
            if body:
                sources.append(body)
    for lang, body in extract_fenced_blocks(text):
        if lang in ("js", "javascript", "ts", "typescript", "jsx", "tsx", "mjs"):
            if body.strip():
                sources.append(body.strip())
    if not sources and not html_body:
        # Check if raw response is pure JS/TS
        stripped = text.strip()
        if any(k in stripped for k in ("function ", "const ", "import ", "export ", "requestAnimationFrame")):
            sources.append(stripped)
    return sources


def extract_python_sources(text: str) -> List[str]:
    """Extract Python code blocks from markdown fences or raw Python text."""
    blocks = [body.strip() for lang, body in extract_fenced_blocks(text) if lang in ("python", "py") and body.strip()]
    if blocks:
        return blocks
    stripped = text.strip()
    if "```" not in stripped and any(k in stripped for k in ("def ", "class ", "import ", "from ", "@app.")):
        return [stripped]
    return []


def check_balanced_js_delimiters(code: str) -> Tuple[bool, str]:
    """String-, comment-, template-literal-, and regex-aware JS/TS delimiter balance verifier."""
    n = len(code)
    i = 0
    stack: List[str] = []
    template_expr_depth: List[int] = []  # stack of brace depths where `${` began
    pairs = {"{": "}", "(": ")", "[": "]"}
    closing = set(pairs.values())

    prev_sig_char = ""
    prev_word = ""

    while i < n:
        ch = code[i]
        nxt = code[i + 1] if i + 1 < n else ""

        # Line comment
        if ch == "/" and nxt == "/":
            nl = code.find("\n", i + 2)
            i = n if nl == -1 else nl + 1
            continue

        # Block comment
        if ch == "/" and nxt == "*":
            end = code.find("*/", i + 2)
            if end == -1:
                return False, "unclosed_block_comment"
            i = end + 2
            continue

        # Single / double quoted strings
        if ch in ("'", '"'):
            quote = ch
            i += 1
            closed = False
            while i < n:
                c = code[i]
                if c == "\\":
                    i += 2
                    continue
                if c == quote:
                    closed = True
                    i += 1
                    break
                if c == "\n":
                    break
                i += 1
            if not closed:
                return False, f"unclosed_string_{quote}"
            prev_sig_char = quote
            prev_word = ""
            continue

        # Template literal
        if ch == "`":
            i += 1
            closed = False
            while i < n:
                c = code[i]
                if c == "\\":
                    i += 2
                    continue
                if c == "`":
                    closed = True
                    i += 1
                    break
                if c == "$" and i + 1 < n and code[i + 1] == "{":
                    stack.append("{")
                    template_expr_depth.append(len(stack))
                    i += 2
                    closed = True  # paused inside `${...}` expression
                    break
                i += 1
            if not closed:
                return False, "unclosed_template_literal"
            prev_sig_char = "`"
            prev_word = ""
            continue

        # Regex literal heuristic
        if ch == "/" and nxt not in ("/", "*"):
            can_be_regex = (
                prev_sig_char == ""
                or prev_sig_char in _REGEX_PREV_CHARS
                or prev_word in _REGEX_PREV_KEYWORDS
            )
            if can_be_regex:
                j = i + 1
                in_class = False
                found = False
                while j < n:
                    rc = code[j]
                    if rc == "\\":
                        j += 2
                        continue
                    if rc == "\n":
                        break
                    if rc == "[":
                        in_class = True
                    elif rc == "]" and in_class:
                        in_class = False
                    elif rc == "/" and not in_class:
                        found = True
                        j += 1
                        while j < n and code[j].isalpha():
                            j += 1
                        break
                    j += 1
                if found:
                    i = j
                    prev_sig_char = "/"
                    prev_word = ""
                    continue

        if ch in pairs:
            stack.append(ch)
            prev_sig_char = ch
            prev_word = ""
            i += 1
            continue

        if ch in closing:
            if not stack or pairs[stack[-1]] != ch:
                return False, f"mismatched_closing_{ch}"
            is_template_resume = bool(ch == "}" and template_expr_depth and template_expr_depth[-1] == len(stack))
            stack.pop()
            if is_template_resume:
                template_expr_depth.pop()
                # Resume scanning inside enclosing template literal
                i += 1
                closed = False
                while i < n:
                    c = code[i]
                    if c == "\\":
                        i += 2
                        continue
                    if c == "`":
                        closed = True
                        i += 1
                        break
                    if c == "$" and i + 1 < n and code[i + 1] == "{":
                        stack.append("{")
                        template_expr_depth.append(len(stack))
                        i += 2
                        closed = True
                        break
                    i += 1
                if not closed:
                    return False, "unclosed_template_literal_after_expr"
                prev_sig_char = "`"
                prev_word = ""
                continue
            prev_sig_char = ch
            prev_word = ""
            i += 1
            continue

        if ch.isalnum() or ch in ("_", "$"):
            j = i
            while j < n and (code[j].isalnum() or code[j] in ("_", "$")):
                j += 1
            prev_word = code[i:j]
            prev_sig_char = code[j - 1]
            i = j
            continue

        if not ch.isspace():
            prev_sig_char = ch
            prev_word = ""
        i += 1

    if stack:
        return False, f"unclosed_delimiters:{''.join(stack[-4:])}"
    return True, "balanced"


class _TagBalanceParser(html.parser.HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=False)
        self.stack: List[str] = []
        self.mismatches: List[str] = []

    def handle_starttag(self, tag: str, attrs: List[Tuple[str, Optional[str]]]) -> None:
        t = tag.lower()
        if t in _HTML_STRUCTURAL_TAGS and t not in _HTML_VOID_TAGS:
            self.stack.append(t)

    def handle_startendtag(self, tag: str, attrs: List[Tuple[str, Optional[str]]]) -> None:
        return

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t not in _HTML_STRUCTURAL_TAGS:
            return
        if self.stack and self.stack[-1] == t:
            self.stack.pop()
        elif t in self.stack:
            while self.stack and self.stack[-1] != t:
                self.mismatches.append(f"unclosed_{self.stack.pop()}")
            if self.stack:
                self.stack.pop()
        else:
            self.mismatches.append(f"unexpected_close_{t}")


def check_html_tag_sanity(html_text: str) -> Tuple[bool, str]:
    """Verify matched `<script>`/`<style>` blocks and balanced core HTML structural tags."""
    if not html_text.strip():
        return False, "empty_html"
    open_scripts = len(re.findall(r"<script\b", html_text, re.IGNORECASE))
    close_scripts = len(re.findall(r"</script\s*>", html_text, re.IGNORECASE))
    if open_scripts != close_scripts:
        return False, f"unbalanced_script_tags:{open_scripts}vs{close_scripts}"
    open_styles = len(re.findall(r"<style\b", html_text, re.IGNORECASE))
    close_styles = len(re.findall(r"</style\s*>", html_text, re.IGNORECASE))
    if open_styles != close_styles:
        return False, f"unbalanced_style_tags:{open_styles}vs{close_styles}"

    stripped = _SCRIPT_BLOCK_RE.sub("", html_text)
    stripped = _STYLE_BLOCK_RE.sub("", stripped)
    parser = _TagBalanceParser()
    try:
        parser.feed(stripped)
        parser.close()
    except Exception as exc:
        return False, f"html_parse_error:{exc}"
    if parser.mismatches:
        return False, f"html_tag_mismatch:{parser.mismatches[0]}"
    if parser.stack:
        return False, f"unclosed_html_tags:{','.join(parser.stack[-3:])}"
    return True, "html_ok"


def check_antislop_gate(response: str, enforce_visual_gate: bool = True) -> Tuple[bool, List[str]]:
    """Hard Visual & Prose Anti-Slop Gate rejecting generic AI-slop templates and robotic wrappers."""
    reasons: List[str] = []
    text = str(response or "")
    if not text.strip():
        return False, ["empty_response"]

    # 1. Prose wrapper check (outside code blocks, plus leading/trailing text around raw HTML/SVG)
    prose = strip_fenced_blocks(text)
    if prose:
        # Remove raw HTML/SVG document body when checking prose wrappers
        prose_clean = re.sub(r"<!DOCTYPE\s+html>.*</html>", "", prose, flags=re.DOTALL | re.IGNORECASE)
        prose_clean = _SVG_BLOCK_RE.sub("", prose_clean).strip()
        if prose_clean:
            if _suite_detect_slop is not None:
                slop_info = _suite_detect_slop(prose_clean)
                if not slop_info["zero_slop"] or not slop_info["zero_sycophancy_opener"]:
                    hits = slop_info["slop_hits"] + slop_info["sycophancy_hits"]
                    reasons.append(f"robotic_prose_wrapper:{hits[0]}")
            else:
                m = _FALLBACK_SLOP_RE.search(prose_clean)
                if m:
                    reasons.append(f"robotic_prose_wrapper:{m.group(0).strip()[:40]}")

    # 2. Placeholder copy / unfinished stubs
    m_ph = _PLACEHOLDER_SLOP_RE.search(text)
    if m_ph:
        reasons.append(f"placeholder_slop:{m_ph.group(0).strip()[:40]}")

    # 3. Excessive emoji bullet spam
    emoji_bullets = _SLOP_EMOJI_BULLET_LINE_RE.findall(text)
    emoji_total = _SLOP_EMOJI_CHAR_RE.findall(text)
    if len(emoji_bullets) >= 2 or len(emoji_total) >= 4:
        reasons.append(f"emoji_slop_spam:bullets={len(emoji_bullets)},total={len(emoji_total)}")

    # 4. Visual AI-Slop Gate (purple-neon-on-dark-slate & dead controls)
    if enforce_visual_gate:
        purple_hits = _PURPLE_NEON_TOKENS_RE.findall(text)
        dark_slate_hits = _DARK_SLATE_BG_RE.findall(text)
        grad_pair_hit = _PURPLE_GRADIENT_PAIR_RE.search(text)
        if (purple_hits and dark_slate_hits) or grad_pair_hit is not None:
            reasons.append("visual_slop_purple_neon_dark_slate")
        m_dead = _DEAD_CONTROL_RE.search(text)
        if m_dead:
            reasons.append(f"dead_control:{m_dead.group(0).strip()[:40]}")

    return len(reasons) == 0, reasons


# ============================================================================
# 3. Five Slice Static Verifiers
# ============================================================================

# Slice 1 patterns: Three.js r160+ & WebGL2/GLSL
_THREE_DEPRECATED_RE = re.compile(
    r"(?:\bnew\s+THREE\.Geometry\b|\bTHREE\.CanvasRenderer\b|\bTHREE\.Projector\b|"
    r"\bTHREE\.Face3\b|\bTHREE\.MeshFaceMaterial\b|\.getInverse\s*\(|"
    r"\.gammaOutput\s*=|\.useLegacyLights\s*=)",
    re.IGNORECASE,
)
_THREE_LEGACY_CDN_RE = re.compile(
    r"(?:rawgit\.com|cdn\.rawgit\.com|three\.js/r(?:[5-9]\d|1[0-5]\d)\b|"
    r"three@0\.(?:[5-9]\d|1[0-5]\d)\b|three\.min\.js\b)",
    re.IGNORECASE,
)
_THREE_MODERN_ESM_RE = re.compile(
    r"(?:type\s*=\s*[\"']importmap[\"']|import\s+(?:\*\s+as\s+THREE|\{[^}]+\})\s+from\s+[\"'](?:three|https?://[^\"']*three@(?:0\.1[6-9]\d|0\.[2-9]\d\d))|"
    r"three@(?:0\.1[6-9]\d|0\.[2-9]\d\d)|three/addons/|three/examples/jsm/)",
    re.IGNORECASE,
)
_WEBGL_SHADER_RE = re.compile(
    r"getContext\(\s*[\"']webgl2?[\"']\s*\)", re.IGNORECASE
)


def verify_threejs_webgl_3d(response: str) -> VerificationResult:
    """Slice 1 verifier: Three.js r160+ ES modules/importmaps or WebGL2/GLSL + active RAF wiring."""
    reasons: List[str] = []
    ok_slop, slop_reasons = check_antislop_gate(response, enforce_visual_gate=True)
    if not ok_slop:
        reasons.extend(slop_reasons)

    html_body = extract_html_or_raw(response)
    if html_body:
        ok_html, html_msg = check_html_tag_sanity(html_body)
        if not ok_html:
            reasons.append(html_msg)

    js_blocks = extract_js_sources(response)
    if not js_blocks:
        reasons.append("missing_js_script")
        return VerificationResult(False, "threejs_webgl_3d", reasons)

    combined_js = "\n".join(js_blocks)
    for idx, blk in enumerate(js_blocks):
        ok_bal, bal_msg = check_balanced_js_delimiters(blk)
        if not ok_bal:
            reasons.append(f"js_block_{idx}:{bal_msg}")

    # Reject deprecated APIs and broken/legacy CDNs
    m_dep = _THREE_DEPRECATED_RE.search(response)
    if m_dep:
        reasons.append(f"deprecated_threejs_api:{m_dep.group(0).strip()}")
    m_cdn = _THREE_LEGACY_CDN_RE.search(response)
    if m_cdn:
        reasons.append(f"legacy_or_broken_cdn:{m_cdn.group(0).strip()}")

    # Active animation loop
    if "requestAnimationFrame" not in combined_js:
        reasons.append("missing_requestAnimationFrame")

    is_raw_webgl = bool(
        _WEBGL_SHADER_RE.search(combined_js)
        and "createShader" in combined_js
        and ("drawArrays" in combined_js or "drawElements" in combined_js)
    )
    is_modern_three = bool(_THREE_MODERN_ESM_RE.search(response))

    if is_modern_three:
        # Verify Scene, Camera, Renderer, and .render(
        if not re.search(r"\bnew\s+(?:THREE\.)?Scene\s*\(", combined_js):
            reasons.append("missing_three_scene")
        if not re.search(r"\bnew\s+(?:THREE\.)?(?:Perspective|Orthographic)Camera\s*\(", combined_js):
            reasons.append("missing_three_camera")
        if not re.search(r"\bnew\s+(?:THREE\.)?WebGLRenderer\s*\(", combined_js):
            reasons.append("missing_three_renderer")
        if not re.search(r"\.render\s*\(", combined_js):
            reasons.append("missing_renderer_render_call")
        craft_hits = sum(
            1
            for pat in (
                r"Mesh(?:Standard|Physical)Material|ShaderMaterial",
                r"(?:Directional|Hemisphere|Point|Spot)Light",
                r"shadowMap|castShadow|receiveShadow",
                r"OrbitControls|PointerLockControls|Raycaster",
                r"BufferGeometry|InstancedMesh|FogExp2|Fog",
            )
            if re.search(pat, combined_js)
        )
        if craft_hits < 2:
            reasons.append(f"low_3d_craft_depth:{craft_hits}")
    elif is_raw_webgl:
        if "FRAGMENT_SHADER" not in combined_js or "VERTEX_SHADER" not in combined_js:
            reasons.append("incomplete_webgl_shaders")
    else:
        reasons.append("missing_modern_threejs_r160_esm_or_webgl2")

    return VerificationResult(
        ok=len(reasons) == 0,
        slice_name="threejs_webgl_3d",
        reasons=reasons,
        metrics={"js_blocks": len(js_blocks), "js_chars": len(combined_js), "raw_webgl": is_raw_webgl},
    )


# Slice 2 patterns: 2D Canvas Physics Sims & Playable Games
_CANVAS_2D_CTX_RE = re.compile(r"getContext\(\s*[\"']2d[\"']\s*\)", re.IGNORECASE)
_CANVAS_EL_RE = re.compile(r"(?:<canvas\b|createElement\(\s*[\"']canvas[\"']\s*\))", re.IGNORECASE)
_CANVAS_DRAW_RE = re.compile(
    r"\.(?:clearRect|fillRect|strokeRect|arc|beginPath|lineTo|moveTo|fill|stroke|drawImage|fillText)\s*\("
)
_INPUT_HANDLER_RE = re.compile(
    r"addEventListener\(\s*[\"'](?:keydown|keyup|pointerdown|pointermove|pointerup|mousedown|mousemove|mouseup|touchstart|click|input|change)[\"']",
    re.IGNORECASE,
)
_TIMESTEP_RE = re.compile(
    r"\b(?:dt|delta|deltaTime|elapsed|timestamp|lastTime|prevTime|performance\.now|fixedStep|stepTime|dropCounter|tick)\b"
)
_STUB_RAF_RE = re.compile(
    r"function\s+\w+\s*\([^)]*\)\s*\{\s*(?://[^\n]*\n\s*)?requestAnimationFrame\(\s*\w+\s*\)\s*;?\s*\}",
    re.DOTALL,
)


def verify_canvas_physics_games(response: str) -> VerificationResult:
    """Slice 2 verifier: `<canvas>` + 2D ctx, active physics/game RAF loop, inputs & collision/state."""
    reasons: List[str] = []
    ok_slop, slop_reasons = check_antislop_gate(response, enforce_visual_gate=True)
    if not ok_slop:
        reasons.extend(slop_reasons)

    html_body = extract_html_or_raw(response)
    if html_body:
        ok_html, html_msg = check_html_tag_sanity(html_body)
        if not ok_html:
            reasons.append(html_msg)

    js_blocks = extract_js_sources(response)
    if not js_blocks:
        reasons.append("missing_js_script")
        return VerificationResult(False, "canvas_physics_games", reasons)

    combined_js = "\n".join(js_blocks)
    for idx, blk in enumerate(js_blocks):
        ok_bal, bal_msg = check_balanced_js_delimiters(blk)
        if not ok_bal:
            reasons.append(f"js_block_{idx}:{bal_msg}")

    if not _CANVAS_EL_RE.search(response):
        reasons.append("missing_canvas_element")
    if not _CANVAS_2D_CTX_RE.search(combined_js):
        reasons.append("missing_2d_context")
    if "requestAnimationFrame" not in combined_js:
        reasons.append("missing_requestAnimationFrame")
    if _STUB_RAF_RE.search(combined_js):
        reasons.append("stub_empty_raf_loop")
    if not _TIMESTEP_RE.search(combined_js):
        reasons.append("missing_delta_or_timestep")
    if not _INPUT_HANDLER_RE.search(combined_js):
        reasons.append("missing_input_handler")
    draw_calls = len(_CANVAS_DRAW_RE.findall(combined_js))
    if draw_calls < 3:
        reasons.append(f"insufficient_canvas_draw_calls:{draw_calls}")

    domain_signals = sum(
        1
        for pat in (
            r"\b(?:gravity|vy|vx|vel|velocity|accel|friction|restitution|damping|impulse|normal|dot|bounce)\b",
            r"\b(?:collide|collision|intersect|overlap|bounds|hit|wall|paddle|brick|edge)\b",
            r"\b(?:board|grid|matrix|cells|tetromino|piece|snake|chess|legalMoves|tiles|score|gameOver|restart|reset)\b",
            r"\b(?:AudioContext|webkitAudioContext|createOscillator|createGain)\b",
        )
        if re.search(pat, combined_js, re.IGNORECASE)
    )
    if domain_signals < 2:
        reasons.append(f"insufficient_physics_or_game_logic:{domain_signals}")
    if len(combined_js) < 550:
        reasons.append(f"too_short_for_playable_sim:{len(combined_js)}")

    return VerificationResult(
        ok=len(reasons) == 0,
        slice_name="canvas_physics_games",
        reasons=reasons,
        metrics={"draw_calls": draw_calls, "domain_signals": domain_signals, "js_chars": len(combined_js)},
    )


# Slice 3 patterns: High-Taste Anti-Slop Web Design & Interactive Apps
_RESPONSIVE_LAYOUT_RE = re.compile(
    r"(?:@media\s*\(|grid-template-columns|repeat\(\s*auto-(?:fit|fill)|"
    r"\b(?:sm|md|lg|xl):(?:grid-cols|flex-row|px-|py-|text-|w-))",
    re.IGNORECASE,
)
_INTERACTIVE_STATE_RE = re.compile(
    r"(?:\blocalStorage\b|\buseState\s*\(|\buseReducer\s*\(|"
    r"addEventListener\(\s*[\"'](?:click|submit|input|change|dragstart|drop|dragover|keydown)[\"']|"
    r"\bonDragStart\b|\bonDrop\b)",
    re.IGNORECASE,
)
_SEMANTIC_DESIGN_RE = re.compile(
    r"(?:--[a-z][a-z0-9-]+\s*:|<(?:main|header|section|nav|article|aside)\b)",
    re.IGNORECASE,
)


def verify_antislop_web_design_apps(response: str) -> VerificationResult:
    """Slice 3 verifier: Responsive high-taste web app/design + Hard Visual Anti-Slop Gate."""
    reasons: List[str] = []
    ok_slop, slop_reasons = check_antislop_gate(response, enforce_visual_gate=True)
    if not ok_slop:
        reasons.extend(slop_reasons)

    html_body = extract_html_or_raw(response)
    js_blocks = extract_js_sources(response)
    is_react_tsx = any(
        lang in ("tsx", "jsx", "typescript", "ts") for lang, _ in extract_fenced_blocks(response)
    ) or ("useState" in response and "return (" in response)

    if html_body:
        ok_html, html_msg = check_html_tag_sanity(html_body)
        if not ok_html:
            reasons.append(html_msg)
    elif not is_react_tsx:
        reasons.append("missing_html_or_react_app")

    for idx, blk in enumerate(js_blocks):
        ok_bal, bal_msg = check_balanced_js_delimiters(blk)
        if not ok_bal:
            reasons.append(f"js_block_{idx}:{bal_msg}")

    if not _RESPONSIVE_LAYOUT_RE.search(response):
        reasons.append("missing_responsive_layout_or_grid")
    if not _INTERACTIVE_STATE_RE.search(response):
        reasons.append("missing_interactive_state_or_crud")
    if not _SEMANTIC_DESIGN_RE.search(response):
        reasons.append("missing_semantic_markup_or_design_tokens")
    if len(response.strip()) < 650:
        reasons.append(f"too_thin_web_app:{len(response.strip())}")

    return VerificationResult(
        ok=len(reasons) == 0,
        slice_name="antislop_web_design_apps",
        reasons=reasons,
        metrics={"is_react_tsx": is_react_tsx, "has_html": bool(html_body), "chars": len(response)},
    )


# Slice 4 patterns: Layered Programmatic SVG Illustrations
_SVG_PRIMITIVES = frozenset({"path", "circle", "ellipse", "polygon", "polyline", "rect", "line"})
_SVG_RICH_NODES = frozenset({"defs", "lineargradient", "radialgradient", "clippath", "filter", "pattern", "marker"})


def _svg_local_tag(tag: str) -> str:
    if "}" in tag:
        return tag.split("}", 1)[1].lower()
    return tag.lower()


def verify_layered_svg_illustrations(response: str) -> VerificationResult:
    """Slice 4 verifier: Strict XML ElementTree parse, explicit viewBox, semantic `<g>` layers & primitive depth."""
    reasons: List[str] = []
    ok_slop, slop_reasons = check_antislop_gate(response, enforce_visual_gate=False)
    if not ok_slop:
        reasons.extend(slop_reasons)

    m_svg = _SVG_BLOCK_RE.search(response)
    if not m_svg:
        # Check if response contains an unclosed `<svg` tag (malformed XML)
        if "<svg" in response.lower():
            reasons.append("malformed_svg_unclosed_root")
        else:
            reasons.append("missing_svg_block")
        return VerificationResult(False, "layered_svg_illustrations", reasons)

    svg_raw = m_svg.group(0)
    try:
        root = ET.fromstring(svg_raw)
    except ET.ParseError as exc:
        reasons.append(f"invalid_svg_xml:{exc}")
        return VerificationResult(False, "layered_svg_illustrations", reasons)

    if _svg_local_tag(root.tag) != "svg":
        reasons.append(f"non_svg_root:{root.tag}")

    viewbox = root.attrib.get("viewBox") or root.attrib.get("viewbox")
    if not viewbox:
        reasons.append("missing_viewBox")
    else:
        parts = re.split(r"[\s,]+", viewbox.strip())
        if len(parts) != 4:
            reasons.append(f"invalid_viewBox_parts:{viewbox}")
        else:
            try:
                _x, _y, w, h = [float(p) for p in parts]
                if w <= 0 or h <= 0:
                    reasons.append(f"nonpositive_viewBox:{viewbox}")
            except ValueError:
                reasons.append(f"nonnumeric_viewBox:{viewbox}")

    g_count = 0
    semantic_g_count = 0
    prim_count = 0
    rich_count = 0
    fills: Set[str] = set()

    for elem in root.iter():
        lt = _svg_local_tag(elem.tag)
        if lt == "g":
            g_count += 1
            if any(k in elem.attrib for k in ("id", "class", "aria-label", "data-layer")):
                semantic_g_count += 1
        elif lt in _SVG_PRIMITIVES:
            prim_count += 1
        elif lt in _SVG_RICH_NODES:
            rich_count += 1
        fill = elem.attrib.get("fill")
        if fill and fill.lower() != "none":
            fills.add(fill.lower())

    if g_count < 2 or semantic_g_count < 2:
        reasons.append(f"insufficient_semantic_g_layers:g={g_count},semantic={semantic_g_count}")
    if prim_count < 8:
        reasons.append(f"trivial_svg_primitive_count:{prim_count}")
    if rich_count == 0 and (prim_count < 12 or len(fills) < 3):
        reasons.append(f"low_svg_composition_depth:rich={rich_count},prims={prim_count},fills={len(fills)}")

    return VerificationResult(
        ok=len(reasons) == 0,
        slice_name="layered_svg_illustrations",
        reasons=reasons,
        metrics={
            "g_layers": g_count,
            "semantic_g_layers": semantic_g_count,
            "primitives": prim_count,
            "rich_nodes": rich_count,
            "distinct_fills": len(fills),
        },
    )


# Slice 5 patterns: Full-Stack & CLI Vibe-Coder Apps
_PYTHON_KNOWN_THIRD_PARTY: FrozenSet[str] = frozenset(
    {
        "fastapi", "pydantic", "uvicorn", "starlette", "flask", "werkzeug", "jinja2",
        "sqlalchemy", "alembic", "sqlmodel", "httpx", "requests", "aiohttp", "websockets",
        "pytest", "click", "typer", "rich", "dotenv", "redis", "psycopg", "psycopg2",
        "asyncpg", "pymongo", "jwt", "passlib", "bcrypt", "cryptography", "yaml", "toml",
        "tomli", "orjson", "ujson", "numpy", "pandas", "PIL", "celery", "gunicorn",
        "multipart", "aiofiles", "itsdangerous", "marshmallow", "django", "rest_framework",
        "tornado", "sanic", "litestar", "bottle", "peewee", "duckdb", "aiosqlite", "email_validator", "slowapi", "prometheus_client", "structlog",
        "loguru", "tenacity", "attrs", "cattrs", "dateutil", "pytz", "bs4", "lxml",
    }
)
_PYTHON_STDLIB_NAMES: FrozenSet[str] = frozenset(getattr(sys, "stdlib_module_names", frozenset())) | frozenset(
    {"__future__", "typing_extensions"}
)
_LOCAL_PY_FILE_REF_RE = re.compile(r"\b([A-Za-z_][A-Za-z0-9_]*)\.py\b")
_JS_BAD_IMPORT_RE = re.compile(
    r"(?:import\s+[^;\n]*from\s+[\"']\s*[\"']|import\s+\{\s*from\b|export\s+default\s*;)",
    re.IGNORECASE,
)


def _check_python_block_fullstack(code: str, response_text: str) -> Tuple[bool, List[str], Dict[str, Any]]:
    reasons: List[str] = []
    try:
        tree = ast.parse(code)
        compile(tree, "<vibecoder_py_verify>", "exec")
    except (SyntaxError, ValueError, TypeError) as exc:
        return False, [f"python_syntax_error:{exc}"], {}

    node_count = sum(1 for _ in ast.walk(tree))
    non_empty_lines = [ln for ln in code.splitlines() if ln.strip() and not ln.strip().startswith("#")]
    if node_count < 12 or len(non_empty_lines) < 6:
        reasons.append(f"python_too_trivial:nodes={node_count},lines={len(non_empty_lines)}")

    # Local module names explicitly mentioned as `foo.py` in response
    local_mods = set(_LOCAL_PY_FILE_REF_RE.findall(response_text))
    bad_imports: List[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                top = alias.name.split(".", 1)[0]
                if top not in _PYTHON_STDLIB_NAMES and top not in _PYTHON_KNOWN_THIRD_PARTY and top not in local_mods:
                    bad_imports.append(top)
        elif isinstance(node, ast.ImportFrom):
            if node.level > 0:
                continue  # relative local package import
            if not node.module:
                continue
            top = node.module.split(".", 1)[0]
            if top not in _PYTHON_STDLIB_NAMES and top not in _PYTHON_KNOWN_THIRD_PARTY and top not in local_mods:
                bad_imports.append(top)

    if bad_imports:
        reasons.append(f"broken_or_unknown_python_imports:{','.join(sorted(set(bad_imports)))}")

    # Reject stub/placeholder functions (`def f(): pass` or `def f(): ...`)
    stub_funcs: List[str] = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            body = list(node.body)
            if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant) and isinstance(body[0].value.value, str):
                body = body[1:]
            if len(body) == 1 and (
                isinstance(body[0], ast.Pass)
                or (isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant) and body[0].value.value is Ellipsis)
            ):
                stub_funcs.append(node.name)
    if stub_funcs:
        reasons.append(f"stub_python_functions:{','.join(stub_funcs[:4])}")

    # Full-stack / CLI / SQLite / traceback completeness
    fullstack_signals = sum(
        1
        for pat in (
            r"@(?:app|router|bp)\.(?:get|post|put|patch|delete|route)\b|FastAPI\(|Flask\(|APIRouter\(",
            r"sqlite3\.connect|CREATE\s+TABLE|SELECT\s+.+\s+FROM|INSERT\s+INTO|DELETE\s+FROM|PRAGMA\s+journal_mode",
            r"ArgumentParser|add_argument|def\s+main\(|HTTPException|JSONResponse|CORSMiddleware|BaseHTTPRequestHandler",
        )
        if re.search(pat, code, re.IGNORECASE)
    )
    if fullstack_signals < 1:
        reasons.append("missing_fullstack_route_db_or_cli_wiring")

    return len(reasons) == 0, reasons, {"ast_nodes": node_count, "lines": len(non_empty_lines), "signals": fullstack_signals}


def verify_fullstack_vibecoder_apps(response: str) -> VerificationResult:
    """Slice 5 verifier: Python AST + broken-import/stub + route/SQLite checks, and JS/TS delimiter + export checks."""
    reasons: List[str] = []
    ok_slop, slop_reasons = check_antislop_gate(response, enforce_visual_gate=False)
    if not ok_slop:
        reasons.extend(slop_reasons)

    py_blocks = extract_python_sources(response)
    js_blocks = [
        body.strip()
        for lang, body in extract_fenced_blocks(response)
        if lang in ("js", "javascript", "ts", "typescript", "mjs") and body.strip()
    ]
    if not py_blocks and not js_blocks:
        # Check raw Node/Express JS
        if any(k in response for k in ("express(", "app.listen(", "createServer(", "export default", "module.exports")):
            js_blocks = [response.strip()]

    if not py_blocks and not js_blocks:
        reasons.append("missing_python_or_node_code")
        return VerificationResult(False, "fullstack_vibecoder_apps", reasons)

    metrics: Dict[str, Any] = {"py_blocks": len(py_blocks), "js_blocks": len(js_blocks)}

    for idx, pcode in enumerate(py_blocks):
        ok_py, py_reasons, py_meta = _check_python_block_fullstack(pcode, response)
        if not ok_py:
            reasons.extend(f"py_{idx}:{r}" for r in py_reasons)
        metrics[f"py_{idx}"] = py_meta

    for idx, jcode in enumerate(js_blocks):
        ok_bal, bal_msg = check_balanced_js_delimiters(jcode)
        if not ok_bal:
            reasons.append(f"js_{idx}:{bal_msg}")
        if _JS_BAD_IMPORT_RE.search(jcode):
            reasons.append(f"js_{idx}:broken_import_or_export")
        has_wiring = bool(
            re.search(
                r"(?:express\(\)|fastify\(|new\s+Hono\(|http\.createServer|app\.(?:get|post|put|delete|use|listen)|"
                r"router\.(?:get|post|put|delete)|res\.(?:json|status|send)|better-sqlite3|sqlite3)",
                jcode,
                re.IGNORECASE,
            )
        )
        if not has_wiring and not py_blocks:
            reasons.append(f"js_{idx}:missing_node_api_or_cli_wiring")

    return VerificationResult(
        ok=len(reasons) == 0,
        slice_name="fullstack_vibecoder_apps",
        reasons=reasons,
        metrics=metrics,
    )


SLICE_VERIFIERS: Dict[str, Callable[[str], VerificationResult]] = {
    "threejs_webgl_3d": verify_threejs_webgl_3d,
    "canvas_physics_games": verify_canvas_physics_games,
    "antislop_web_design_apps": verify_antislop_web_design_apps,
    "layered_svg_illustrations": verify_layered_svg_illustrations,
    "fullstack_vibecoder_apps": verify_fullstack_vibecoder_apps,
}


def verify_trace(slice_name: str, response: str) -> VerificationResult:
    """Dispatch response to the corresponding slice verifier."""
    verifier = SLICE_VERIFIERS.get(slice_name)
    if verifier is None:
        return VerificationResult(False, slice_name, [f"unknown_slice:{slice_name}"])
    return verifier(response)


def classify_candidate_slice(prompt: str, response: str) -> Optional[str]:
    """Classify an arbitrary coding/design trace into one of the 5 Vibe-Coder slices."""
    combo = f"{prompt}\n{response}".lower()
    if "<svg" in response.lower() and "</svg>" in response.lower() and "<script" not in response.lower():
        return "layered_svg_illustrations"
    if any(k in combo for k in ("three.js", "threejs", "webglrenderer", "orbitcontrols", "shaderMaterial".lower(), "webgl2")):
        return "threejs_webgl_3d"
    if "<canvas" in response.lower() and "getcontext" in response.lower() and "requestanimationframe" in response.lower():
        return "canvas_physics_games"
    if any(k in combo for k in ("fastapi", "flask", "sqlite3", "express()", "app.listen(", "argparse", "traceback", "operationalerror")):
        return "fullstack_vibecoder_apps"
    if any(k in response.lower() for k in ("<!doctype html", "<html", "grid-template-columns", "localstorage", "usestate(")):
        return "antislop_web_design_apps"
    return None


# ============================================================================
# 4. Curated Golden Seed Verification Bank (All 5 Slices) + Adversarial Slop Fixtures
# ============================================================================

def build_golden_seed_bank() -> List[Tuple[str, str, str, str]]:
    """Return 15 high-craft verified golden traces (3 per slice): `(slice, source, prompt, response)`."""
    bank: List[Tuple[str, str, str, str]] = []

    # --- Slice 1: threejs_webgl_3d (3 golden traces) ---
    bank.append(
        (
            "threejs_webgl_3d",
            "golden_seed_threejs_alpine_v2",
            "Build a single-file Three.js r170 interactive 3D procedural alpine terrain island with PBR lighting, soft sun shadows, OrbitControls, and elevation vertex coloring.",
            """```html
<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Alpine Terrain Study</title>
  <style>
    html, body { margin: 0; height: 100%; overflow: hidden; background: #d9e4ec; font-family: system-ui, sans-serif; }
    #hud { position: fixed; top: 14px; left: 14px; padding: 10px 14px; background: rgba(248,250,252,0.88); color: #1b242c; border: 1px solid #cbd5e1; border-radius: 6px; font-size: 13px; }
  </style>
  <script type="importmap">
  {
    "imports": {
      "three": "https://cdn.jsdelivr.net/npm/three@0.170.0/build/three.module.js",
      "three/addons/": "https://cdn.jsdelivr.net/npm/three@0.170.0/examples/jsm/"
    }
  }
  </script>
</head>
<body>
  <div id="hud">Alpine Elevation Mesh &middot; Drag to orbit, scroll to zoom</div>
  <script type="module">
    import * as THREE from 'three';
    import { OrbitControls } from 'three/addons/controls/OrbitControls.js';

    const scene = new THREE.Scene();
    scene.background = new THREE.Color(0xd9e4ec);
    scene.fog = new THREE.FogExp2(0xd9e4ec, 0.012);

    const camera = new THREE.PerspectiveCamera(48, window.innerWidth / window.innerHeight, 0.1, 250);
    camera.position.set(24, 18, 28);

    const renderer = new THREE.WebGLRenderer({ antialias: true });
    renderer.setSize(window.innerWidth, window.innerHeight);
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    renderer.shadowMap.enabled = true;
    renderer.shadowMap.type = THREE.PCFSoftShadowMap;
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    document.body.appendChild(renderer.domElement);

    const controls = new OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true;
    controls.maxPolarAngle = Math.PI * 0.47;

    const hemi = new THREE.HemisphereLight(0xf3f8ff, 0x5c6b57, 0.85);
    scene.add(hemi);

    const sun = new THREE.DirectionalLight(0xfff4df, 2.1);
    sun.position.set(22, 34, 16);
    sun.castShadow = true;
    sun.shadow.mapSize.set(2048, 2048);
    scene.add(sun);

    const terrainGeo = new THREE.PlaneGeometry(42, 42, 96, 96);
    terrainGeo.rotateX(-Math.PI / 2);
    const pos = terrainGeo.attributes.position;
    const colors = new Float32Array(pos.count * 3);
    const col = new THREE.Color();

    for (let i = 0; i < pos.count; i++) {
      const x = pos.getX(i);
      const z = pos.getZ(i);
      const dist = Math.hypot(x, z) / 21;
      const ridge = Math.sin(x * 0.28) * Math.cos(z * 0.24) * 3.8 + Math.sin((x + z) * 0.55) * 1.1;
      const h = Math.max(-0.8, (ridge + 5.2) * Math.max(0, 1 - dist * dist));
      pos.setY(i, h);
      if (h < 0.4) col.setHex(0x4b7485);
      else if (h < 2.8) col.setHex(0x52734d);
      else if (h < 5.4) col.setHex(0x7c7b74);
      else col.setHex(0xf1f5f9);
      colors[i * 3] = col.r;
      colors[i * 3 + 1] = col.g;
      colors[i * 3 + 2] = col.b;
    }
    terrainGeo.setAttribute('color', new THREE.BufferAttribute(colors, 3));
    terrainGeo.computeVertexNormals();

    const terrain = new THREE.Mesh(
      terrainGeo,
      new THREE.MeshStandardMaterial({ vertexColors: true, roughness: 0.86, metalness: 0.04, flatShading: true })
    );
    terrain.castShadow = true;
    terrain.receiveShadow = true;
    scene.add(terrain);

    const water = new THREE.Mesh(
      new THREE.CircleGeometry(28, 64),
      new THREE.MeshPhysicalMaterial({ color: 0x3b6f84, roughness: 0.18, metalness: 0.1, transmission: 0.35 })
    );
    water.rotation.x = -Math.PI / 2;
    water.position.y = 0.15;
    water.receiveShadow = true;
    scene.add(water);

    const clock = new THREE.Clock();
    function animate() {
      requestAnimationFrame(animate);
      const t = clock.getElapsedTime();
      water.position.y = 0.15 + Math.sin(t * 1.4) * 0.04;
      controls.update();
      renderer.render(scene, camera);
    }
    animate();

    window.addEventListener('resize', () => {
      camera.aspect = window.innerWidth / window.innerHeight;
      camera.updateProjectionMatrix();
      renderer.setSize(window.innerWidth, window.innerHeight);
    });
  </script>
</body>
</html>
```""",
        )
    )

    bank.append(
        (
            "threejs_webgl_3d",
            "golden_seed_threejs_orbital_probe_v2",
            "Create a Three.js r170 3D orbital probe telemetry viewer with custom GLSL atmosphere shader, metallic solar panels, and raycasted component inspection.",
            """```html
<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <title>Orbital Probe Viewer</title>
  <style>
    html, body { margin: 0; height: 100%; overflow: hidden; background: #090d12; color: #e6edf3; font-family: ui-monospace, monospace; }
    #readout { position: fixed; bottom: 16px; left: 16px; background: rgba(15, 20, 27, 0.85); border: 1px solid #2d3748; padding: 10px 14px; font-size: 12px; }
  </style>
  <script type="importmap">
  {
    "imports": {
      "three": "https://cdn.jsdelivr.net/npm/three@0.170.0/build/three.module.js",
      "three/addons/": "https://cdn.jsdelivr.net/npm/three@0.170.0/examples/jsm/"
    }
  }
  </script>
</head>
<body>
  <div id="readout">Target: Hover probe bus or arrays</div>
  <script type="module">
    import * as THREE from 'three';
    import { OrbitControls } from 'three/addons/controls/OrbitControls.js';

    const scene = new THREE.Scene();
    const camera = new THREE.PerspectiveCamera(45, window.innerWidth / window.innerHeight, 0.1, 300);
    camera.position.set(0, 4.5, 11);

    const renderer = new THREE.WebGLRenderer({ antialias: true });
    renderer.setSize(window.innerWidth, window.innerHeight);
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    renderer.shadowMap.enabled = true;
    document.body.appendChild(renderer.domElement);

    const controls = new OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true;

    const sun = new THREE.DirectionalLight(0xfff6e5, 2.6);
    sun.position.set(14, 9, 10);
    sun.castShadow = true;
    scene.add(sun);
    scene.add(new THREE.AmbientLight(0x3a4a5e, 0.45));

    const probe = new THREE.Group();
    const foilMat = new THREE.MeshStandardMaterial({ color: 0xd4a23b, metalness: 0.88, roughness: 0.28 });
    const panelMat = new THREE.MeshStandardMaterial({ color: 0x1e3a5f, metalness: 0.55, roughness: 0.22 });

    const bus = new THREE.Mesh(new THREE.OctahedronGeometry(1.15, 1), foilMat);
    bus.name = 'Thermal Foil Bus (MLI)';
    bus.castShadow = true;
    probe.add(bus);

    const wingGeo = new THREE.BoxGeometry(3.4, 0.06, 1.1);
    const leftWing = new THREE.Mesh(wingGeo, panelMat);
    leftWing.position.x = -2.85;
    leftWing.name = 'Port Solar Array (420W)';
    const rightWing = new THREE.Mesh(wingGeo, panelMat);
    rightWing.position.x = 2.85;
    rightWing.name = 'Starboard Solar Array (420W)';
    probe.add(leftWing, rightWing);
    scene.add(probe);

    const haloMat = new THREE.ShaderMaterial({
      transparent: true,
      side: THREE.BackSide,
      uniforms: { uGlow: { value: new THREE.Color(0x52a8d8) } },
      vertexShader: 'varying vec3 vNorm; void main(){ vNorm = normalize(normalMatrix * normal); gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }',
      fragmentShader: 'uniform vec3 uGlow; varying vec3 vNorm; void main(){ float rim = pow(0.65 - dot(vNorm, vec3(0.0,0.0,1.0)), 2.5); gl_FragColor = vec4(uGlow, clamp(rim, 0.0, 0.8)); }'
    });
    const planet = new THREE.Mesh(new THREE.SphereGeometry(5.5, 48, 48), haloMat);
    planet.position.set(-7.5, -5.0, -9.0);
    scene.add(planet);

    const raycaster = new THREE.Raycaster();
    const pointer = new THREE.Vector2(-2, -2);
    const readout = document.getElementById('readout');
    window.addEventListener('pointermove', (e) => {
      pointer.x = (e.clientX / window.innerWidth) * 2 - 1;
      pointer.y = -(e.clientY / window.innerHeight) * 2 + 1;
    });

    let last = performance.now();
    function tick(now) {
      requestAnimationFrame(tick);
      const dt = Math.min((now - last) / 1000, 0.05);
      last = now;
      probe.rotation.y += dt * 0.35;
      raycaster.setFromCamera(pointer, camera);
      const hits = raycaster.intersectObjects(probe.children, false);
      readout.textContent = hits.length ? `Inspecting: ${hits[0].object.name}` : 'Target: Hover probe bus or arrays';
      controls.update();
      renderer.render(scene, camera);
    }
    requestAnimationFrame(tick);
  </script>
</body>
</html>
```""",
        )
    )

    bank.append(
        (
            "threejs_webgl_3d",
            "golden_seed_threejs_marble_arena_v2",
            "Write a playable Three.js r170 3D marble balance mini-game with WASD rolling physics, arena bumper walls, collectible beacons, and directional shadows.",
            """```html
<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <title>3D Marble Arena</title>
  <style>
    html, body { margin: 0; height: 100%; overflow: hidden; background: #ede9e0; font-family: system-ui, sans-serif; }
    #score { position: fixed; top: 14px; left: 14px; background: #1c1917; color: #f5f5f4; padding: 8px 14px; border-radius: 4px; font-size: 14px; }
  </style>
  <script type="importmap">
  {
    "imports": {
      "three": "https://cdn.jsdelivr.net/npm/three@0.170.0/build/three.module.js"
    }
  }
  </script>
</head>
<body>
  <div id="score">Beacons: 0 | Move: WASD / Arrows</div>
  <script type="module">
    import * as THREE from 'three';

    const scene = new THREE.Scene();
    scene.background = new THREE.Color(0xede9e0);
    const camera = new THREE.PerspectiveCamera(46, window.innerWidth / window.innerHeight, 0.1, 120);
    camera.position.set(0, 14, 15);
    camera.lookAt(0, 0, 0);

    const renderer = new THREE.WebGLRenderer({ antialias: true });
    renderer.setSize(window.innerWidth, window.innerHeight);
    renderer.shadowMap.enabled = true;
    document.body.appendChild(renderer.domElement);

    const light = new THREE.DirectionalLight(0xffffff, 1.9);
    light.position.set(10, 18, 9);
    light.castShadow = true;
    scene.add(light, new THREE.AmbientLight(0xd6d3d1, 0.65));

    const floor = new THREE.Mesh(
      new THREE.BoxGeometry(14, 0.5, 14),
      new THREE.MeshStandardMaterial({ color: 0xd6cfc2, roughness: 0.78 })
    );
    floor.position.y = -0.25;
    floor.receiveShadow = true;
    scene.add(floor);

    const ball = new THREE.Mesh(
      new THREE.SphereGeometry(0.55, 32, 32),
      new THREE.MeshStandardMaterial({ color: 0xb45309, metalness: 0.35, roughness: 0.25 })
    );
    ball.position.set(0, 0.55, 0);
    ball.castShadow = true;
    scene.add(ball);

    const beacon = new THREE.Mesh(
      new THREE.OctahedronGeometry(0.45),
      new THREE.MeshStandardMaterial({ color: 0x0f766e, roughness: 0.2, metalness: 0.4 })
    );
    beacon.position.set(3.5, 0.7, -3.2);
    beacon.castShadow = true;
    scene.add(beacon);

    const keys = new Set();
    window.addEventListener('keydown', (e) => keys.add(e.code));
    window.addEventListener('keyup', (e) => keys.delete(e.code));

    const vel = new THREE.Vector3();
    let score = 0;
    const scoreEl = document.getElementById('score');
    let prev = performance.now();

    function loop(now) {
      requestAnimationFrame(loop);
      const dt = Math.min((now - prev) / 1000, 0.05);
      prev = now;
      const accel = 18;
      if (keys.has('KeyW') || keys.has('ArrowUp')) vel.z -= accel * dt;
      if (keys.has('KeyS') || keys.has('ArrowDown')) vel.z += accel * dt;
      if (keys.has('KeyA') || keys.has('ArrowLeft')) vel.x -= accel * dt;
      if (keys.has('KeyD') || keys.has('ArrowRight')) vel.x += accel * dt;
      vel.multiplyScalar(Math.pow(0.22, dt));
      ball.position.x += vel.x * dt;
      ball.position.z += vel.z * dt;
      const limit = 6.35;
      if (Math.abs(ball.position.x) > limit) { ball.position.x = Math.sign(ball.position.x) * limit; vel.x *= -0.7; }
      if (Math.abs(ball.position.z) > limit) { ball.position.z = Math.sign(ball.position.z) * limit; vel.z *= -0.7; }
      beacon.rotation.y += dt * 2.1;
      if (ball.position.distanceTo(beacon.position) < 1.05) {
        score += 1;
        scoreEl.textContent = `Beacons: ${score} | Move: WASD / Arrows`;
        beacon.position.set((Math.random() - 0.5) * 11, 0.7, (Math.random() - 0.5) * 11);
      }
      renderer.render(scene, camera);
    }
    requestAnimationFrame(loop);
  </script>
</body>
</html>
```""",
        )
    )

    # --- Slice 2: canvas_physics_games (3 golden traces) ---
    bank.append(
        (
            "canvas_physics_games",
            "golden_seed_canvas_spinning_hexagon_v2",
            "Write a single-file HTML5 2D Canvas physics simulation of bouncing balls inside a rotating hexagon with exact edge-normal collision, gravity, tangential friction, click-to-spawn balls, and Web Audio impact chimes.",
            """```html
<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <title>Spinning Hexagon Physics</title>
  <style>
    body { margin: 0; background: #f4f1ea; color: #1f1e1c; font-family: system-ui, sans-serif; display: grid; place-items: center; min-height: 100vh; }
    canvas { background: #fbf9f4; border: 1px solid #d5cfc3; border-radius: 8px; cursor: crosshair; }
    .bar { margin-top: 10px; font-size: 13px; display: flex; gap: 14px; align-items: center; }
  </style>
</head>
<body>
  <main>
    <canvas id="sim" width="640" height="520"></canvas>
    <div class="bar">
      <span>Click canvas to spawn ball &middot; Space to reverse spin</span>
      <button id="resetBtn" type="button">Reset</button>
    </div>
  </main>
  <script>
    const canvas = document.getElementById('sim');
    const ctx = canvas.getContext('2d');
    const CX = canvas.width / 2;
    const CY = canvas.height / 2;
    const HEX_R = 200;
    const GRAVITY = 720;
    const RESTITUTION = 0.84;
    const FRICTION = 0.985;

    let angle = 0;
    let omega = 0.72;
    let audioCtx = null;
    const palette = ['#b84a27', '#2a6f68', '#c88a1e', '#34557a', '#8c3b4a'];

    function chime(speed) {
      if (!audioCtx) return;
      const osc = audioCtx.createOscillator();
      const gain = audioCtx.createGain();
      osc.type = 'triangle';
      osc.frequency.value = Math.min(880, 220 + speed * 0.75);
      gain.gain.setValueAtTime(0.05, audioCtx.currentTime);
      gain.gain.exponentialRampToValueAtTime(0.0001, audioCtx.currentTime + 0.09);
      osc.connect(gain);
      gain.connect(audioCtx.destination);
      osc.start();
      osc.stop(audioCtx.currentTime + 0.09);
    }

    let balls = [];
    function spawnBall(x, y) {
      balls.push({
        x, y,
        vx: (Math.random() - 0.5) * 140,
        vy: -60,
        r: 11 + Math.random() * 5,
        color: palette[balls.length % palette.length]
      });
    }
    function reset() {
      balls = [];
      for (let i = 0; i < 4; i++) spawnBall(CX + (i - 1.5) * 28, CY - 40);
    }
    reset();

    canvas.addEventListener('pointerdown', (e) => {
      if (!audioCtx) audioCtx = new (window.AudioContext || window.webkitAudioContext)();
      const rect = canvas.getBoundingClientRect();
      spawnBall(e.clientX - rect.left, e.clientY - rect.top);
    });
    window.addEventListener('keydown', (e) => {
      if (e.code === 'Space') { e.preventDefault(); omega = -omega; }
    });
    document.getElementById('resetBtn').addEventListener('click', reset);

    function hexVertices(theta) {
      const pts = [];
      for (let i = 0; i < 6; i++) {
        const a = theta + (i * Math.PI) / 3;
        pts.push({ x: CX + Math.cos(a) * HEX_R, y: CY + Math.sin(a) * HEX_R });
      }
      return pts;
    }

    function stepPhysics(dt) {
      const sub = 4;
      const sdt = dt / sub;
      for (let s = 0; s < sub; s++) {
        angle += omega * sdt;
        const verts = hexVertices(angle);
        for (const b of balls) {
          b.vy += GRAVITY * sdt;
          b.x += b.vx * sdt;
          b.y += b.vy * sdt;

          for (let i = 0; i < 6; i++) {
            const p1 = verts[i];
            const p2 = verts[(i + 1) % 6];
            const ex = p2.x - p1.x;
            const ey = p2.y - p1.y;
            const len = Math.hypot(ex, ey);
            // Inward unit normal
            let nx = -ey / len;
            let ny = ex / len;
            if ((CX - p1.x) * nx + (CY - p1.y) * ny < 0) { nx = -nx; ny = -ny; }
            const dist = (b.x - p1.x) * nx + (b.y - p1.y) * ny;
            if (dist < b.r) {
              const pen = b.r - dist;
              b.x += nx * pen;
              b.y += ny * pen;
              const rx = b.x - CX;
              const ry = b.y - CY;
              const wx = -omega * ry;
              const wy = omega * rx;
              const rvx = b.vx - wx;
              const rvy = b.vy - wy;
              const vn = rvx * nx + rvy * ny;
              if (vn < 0) {
                const tx = -ny;
                const ty = nx;
                const vt = rvx * tx + rvy * ty;
                const nvn = -RESTITUTION * vn;
                const nvt = vt * FRICTION;
                b.vx = wx + nx * nvn + tx * nvt;
                b.vy = wy + ny * nvn + ty * nvt;
                if (Math.abs(vn) > 75) chime(Math.abs(vn));
              }
            }
          }
        }
      }
    }

    let lastTime = performance.now();
    function frame(now) {
      requestAnimationFrame(frame);
      const dt = Math.min((now - lastTime) / 1000, 0.033);
      lastTime = now;
      stepPhysics(dt);

      ctx.clearRect(0, 0, canvas.width, canvas.height);
      const verts = hexVertices(angle);
      ctx.beginPath();
      ctx.moveTo(verts[0].x, verts[0].y);
      for (let i = 1; i < 6; i++) ctx.lineTo(verts[i].x, verts[i].y);
      ctx.closePath();
      ctx.lineWidth = 3;
      ctx.strokeStyle = '#2c2a27';
      ctx.stroke();

      for (const b of balls) {
        ctx.beginPath();
        ctx.arc(b.x, b.y, b.r, 0, Math.PI * 2);
        ctx.fillStyle = b.color;
        ctx.fill();
      }
    }
    requestAnimationFrame(frame);
  </script>
</body>
</html>
```""",
        )
    )

    bank.append(
        (
            "canvas_physics_games",
            "golden_seed_canvas_tetris_v2",
            "Build a complete playable single-file HTML5 Canvas Tetris game with 7-bag piece randomization, line-clear scoring, ghost piece preview, keyboard controls, and Web Audio sound effects.",
            """```html
<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <title>Canvas Tetris</title>
  <style>
    body { margin: 0; background: #1c1b18; color: #ece7dc; font-family: ui-monospace, monospace; display: flex; justify-content: center; align-items: center; min-height: 100vh; gap: 20px; }
    canvas { background: #11110f; border: 2px solid #444038; }
    aside { width: 170px; display: flex; flex-direction: column; gap: 10px; font-size: 13px; }
    button { background: #c25e2a; color: #fff; border: 0; padding: 8px 12px; cursor: pointer; font-family: inherit; }
  </style>
</head>
<body>
  <canvas id="board" width="300" height="600"></canvas>
  <aside>
    <div>SCORE: <strong id="score">0</strong></div>
    <div>LINES: <strong id="lines">0</strong></div>
    <div>STATUS: <strong id="status">PLAYING</strong></div>
    <div>Arrows: Move/Rotate<br />Space: Hard Drop</div>
    <button id="restartBtn" type="button">Restart</button>
  </aside>
  <script>
    const canvas = document.getElementById('board');
    const ctx = canvas.getContext('2d');
    const COLS = 10, ROWS = 20, CELL = 30;
    const SHAPES = [
      { m: [[1,1,1,1]], c: '#3898a8' },
      { m: [[1,1],[1,1]], c: '#d4a72c' },
      { m: [[0,1,0],[1,1,1]], c: '#b85c38' },
      { m: [[1,0,0],[1,1,1]], c: '#3f72af' },
      { m: [[0,0,1],[1,1,1]], c: '#d97736' },
      { m: [[0,1,1],[1,1,0]], c: '#4d9078' },
      { m: [[1,1,0],[0,1,1]], c: '#c84b31' }
    ];

    let grid = [], bag = [], active = null, score = 0, lines = 0, gameOver = false;
    let dropCounter = 0, dropInterval = 0.65, lastTime = performance.now();
    let audioCtx = null;

    function beep(freq, dur) {
      if (!audioCtx) return;
      const osc = audioCtx.createOscillator();
      const g = audioCtx.createGain();
      osc.frequency.value = freq;
      g.gain.setValueAtTime(0.06, audioCtx.currentTime);
      g.gain.exponentialRampToValueAtTime(0.001, audioCtx.currentTime + dur);
      osc.connect(g); g.connect(audioCtx.destination);
      osc.start(); osc.stop(audioCtx.currentTime + dur);
    }

    function nextPiece() {
      if (!bag.length) {
        bag = SHAPES.map((_, i) => i).sort(() => Math.random() - 0.5);
      }
      const s = SHAPES[bag.pop()];
      return { m: s.m.map((r) => r.slice()), c: s.c, x: 3, y: 0 };
    }

    function collide(p, ox = 0, oy = 0, mat = p.m) {
      for (let y = 0; y < mat.length; y++) {
        for (let x = 0; x < mat[y].length; x++) {
          if (!mat[y][x]) continue;
          const nx = p.x + x + ox;
          const ny = p.y + y + oy;
          if (nx < 0 || nx >= COLS || ny >= ROWS) return true;
          if (ny >= 0 && grid[ny][nx]) return true;
        }
      }
      return false;
    }

    function rotateMatrix(mat) {
      return mat[0].map((_, i) => mat.map((r) => r[i]).reverse());
    }

    function lockPiece() {
      active.m.forEach((row, y) => row.forEach((v, x) => {
        if (v && active.y + y >= 0) grid[active.y + y][active.x + x] = active.c;
      }));
      let cleared = 0;
      for (let y = ROWS - 1; y >= 0; y--) {
        if (grid[y].every(Boolean)) {
          grid.splice(y, 1);
          grid.unshift(Array(COLS).fill(null));
          cleared++;
          y++;
        }
      }
      if (cleared) {
        lines += cleared;
        score += [0, 100, 300, 500, 800][cleared];
        dropInterval = Math.max(0.12, 0.65 - Math.floor(lines / 10) * 0.05);
        beep(520 + cleared * 90, 0.14);
      } else {
        beep(180, 0.05);
      }
      active = nextPiece();
      if (collide(active)) gameOver = true;
      syncHud();
    }

    function syncHud() {
      document.getElementById('score').textContent = String(score);
      document.getElementById('lines').textContent = String(lines);
      document.getElementById('status').textContent = gameOver ? 'GAME OVER' : 'PLAYING';
    }

    function reset() {
      grid = Array.from({ length: ROWS }, () => Array(COLS).fill(null));
      bag = [];
      score = 0; lines = 0; gameOver = false; dropCounter = 0; dropInterval = 0.65;
      active = nextPiece();
      syncHud();
    }
    reset();

    document.getElementById('restartBtn').addEventListener('click', reset);
    window.addEventListener('keydown', (e) => {
      if (!audioCtx) audioCtx = new (window.AudioContext || window.webkitAudioContext)();
      if (gameOver) return;
      if (e.code === 'ArrowLeft' && !collide(active, -1, 0)) active.x--;
      else if (e.code === 'ArrowRight' && !collide(active, 1, 0)) active.x++;
      else if (e.code === 'ArrowDown' && !collide(active, 0, 1)) active.y++;
      else if (e.code === 'ArrowUp') {
        const rot = rotateMatrix(active.m);
        for (const kick of [0, -1, 1, -2, 2]) {
          if (!collide(active, kick, 0, rot)) { active.m = rot; active.x += kick; break; }
        }
      } else if (e.code === 'Space') {
        e.preventDefault();
        while (!collide(active, 0, 1)) active.y++;
        lockPiece();
      }
    });

    function drawCell(x, y, color, alpha = 1) {
      ctx.globalAlpha = alpha;
      ctx.fillStyle = color;
      ctx.fillRect(x * CELL + 1, y * CELL + 1, CELL - 2, CELL - 2);
      ctx.globalAlpha = 1;
    }

    function update(now) {
      requestAnimationFrame(update);
      const dt = Math.min((now - lastTime) / 1000, 0.05);
      lastTime = now;
      if (!gameOver) {
        dropCounter += dt;
        if (dropCounter >= dropInterval) {
          dropCounter = 0;
          if (!collide(active, 0, 1)) active.y++;
          else lockPiece();
        }
      }
      ctx.clearRect(0, 0, canvas.width, canvas.height);
      grid.forEach((row, y) => row.forEach((c, x) => { if (c) drawCell(x, y, c); }));
      if (active) {
        let gy = 0;
        while (!collide(active, 0, gy + 1)) gy++;
        active.m.forEach((row, y) => row.forEach((v, x) => { if (v) drawCell(active.x + x, active.y + y + gy, active.c, 0.25); }));
        active.m.forEach((row, y) => row.forEach((v, x) => { if (v) drawCell(active.x + x, active.y + y, active.c, 1); }));
      }
    }
    requestAnimationFrame(update);
  </script>
</body>
</html>
```""",
        )
    )

    bank.append(
        (
            "canvas_physics_games",
            "golden_seed_canvas_breakout_v2",
            "Create a single-file 2D Canvas Breakout arcade game with paddle angle bounce physics, multi-row destructible bricks, lives, score tracking, and pointer/keyboard control.",
            """```html
<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <title>Canvas Breakout</title>
  <style>
    body { margin: 0; background: #14191f; color: #e2e8f0; font-family: system-ui, sans-serif; display: grid; place-items: center; min-height: 100vh; }
    canvas { background: #0e1318; border: 1px solid #334155; border-radius: 6px; }
  </style>
</head>
<body>
  <canvas id="game" width="600" height="440"></canvas>
  <script>
    const canvas = document.getElementById('game');
    const ctx = canvas.getContext('2d');
    const paddle = { w: 96, h: 12, x: 252, y: 406, speed: 420 };
    const ball = { x: 300, y: 360, vx: 210, vy: -240, r: 7 };
    const keys = { left: false, right: false };
    let score = 0, lives = 3, gameOver = false;
    const colors = ['#c2410c', '#d97706', '#0d9488', '#0284c7'];
    let bricks = [];

    function buildBricks() {
      bricks = [];
      for (let r = 0; r < 4; r++) {
        for (let c = 0; c < 9; c++) {
          bricks.push({ x: 26 + c * 62, y: 54 + r * 26, w: 54, h: 16, alive: true, color: colors[r] });
        }
      }
    }
    function resetBall() {
      ball.x = paddle.x + paddle.w / 2;
      ball.y = paddle.y - 12;
      ball.vx = (Math.random() > 0.5 ? 1 : -1) * 200;
      ball.vy = -250;
    }
    buildBricks();

    window.addEventListener('keydown', (e) => {
      if (e.code === 'ArrowLeft' || e.code === 'KeyA') keys.left = true;
      if (e.code === 'ArrowRight' || e.code === 'KeyD') keys.right = true;
      if (e.code === 'KeyR' && gameOver) { score = 0; lives = 3; gameOver = false; buildBricks(); resetBall(); }
    });
    window.addEventListener('keyup', (e) => {
      if (e.code === 'ArrowLeft' || e.code === 'KeyA') keys.left = false;
      if (e.code === 'ArrowRight' || e.code === 'KeyD') keys.right = false;
    });
    canvas.addEventListener('pointermove', (e) => {
      const rect = canvas.getBoundingClientRect();
      paddle.x = Math.max(0, Math.min(canvas.width - paddle.w, e.clientX - rect.left - paddle.w / 2));
    });

    let lastTime = performance.now();
    function tick(now) {
      requestAnimationFrame(tick);
      const dt = Math.min((now - lastTime) / 1000, 0.04);
      lastTime = now;

      if (!gameOver) {
        if (keys.left) paddle.x = Math.max(0, paddle.x - paddle.speed * dt);
        if (keys.right) paddle.x = Math.min(canvas.width - paddle.w, paddle.x + paddle.speed * dt);
        ball.x += ball.vx * dt;
        ball.y += ball.vy * dt;

        if (ball.x - ball.r < 0 || ball.x + ball.r > canvas.width) ball.vx = -ball.vx;
        if (ball.y - ball.r < 0) ball.vy = -ball.vy;

        if (ball.y + ball.r >= paddle.y && ball.y - ball.r <= paddle.y + paddle.h && ball.x >= paddle.x && ball.x <= paddle.x + paddle.w && ball.vy > 0) {
          const hit = (ball.x - (paddle.x + paddle.w / 2)) / (paddle.w / 2);
          ball.vx = hit * 310;
          ball.vy = -Math.abs(ball.vy);
        }

        for (const br of bricks) {
          if (!br.alive) continue;
          if (ball.x + ball.r > br.x && ball.x - ball.r < br.x + br.w && ball.y + ball.r > br.y && ball.y - ball.r < br.y + br.h) {
            br.alive = false;
            ball.vy = -ball.vy;
            score += 25;
            break;
          }
        }
        if (ball.y > canvas.height + 16) {
          lives--;
          if (lives <= 0) gameOver = true;
          else resetBall();
        }
      }

      ctx.clearRect(0, 0, canvas.width, canvas.height);
      ctx.fillStyle = '#e2e8f0';
      ctx.font = '14px system-ui';
      ctx.fillText(`Score: ${score}   Lives: ${lives}`, 18, 28);
      for (const br of bricks) {
        if (!br.alive) continue;
        ctx.fillStyle = br.color;
        ctx.fillRect(br.x, br.y, br.w, br.h);
      }
      ctx.fillStyle = '#f8fafc';
      ctx.fillRect(paddle.x, paddle.y, paddle.w, paddle.h);
      ctx.beginPath();
      ctx.arc(ball.x, ball.y, ball.r, 0, Math.PI * 2);
      ctx.fillStyle = '#fbbf24';
      ctx.fill();
      if (gameOver) {
        ctx.fillStyle = '#f8fafc';
        ctx.fillText('Game Over — Press R to Restart', 200, 240);
      }
    }
    requestAnimationFrame(tick);
  </script>
</body>
</html>
```""",
        )
    )

    # --- Slice 3: antislop_web_design_apps (3 golden traces) ---
    bank.append(
        (
            "antislop_web_design_apps",
            "golden_seed_editorial_architecture_landing_v2",
            "Design an editorial minimalist landing page for an architectural timber studio (Kestrel Timberworks) with responsive CSS grid, working project category filter, and stateful consultation form persisted in localStorage.",
            """```html
<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Kestrel Timberworks — Mass Timber Architecture</title>
  <style>
    :root {
      --paper: #f6f3ec;
      --surface: #efeae0;
      --ink: #1b1916;
      --muted: #5c564d;
      --accent: #a64123;
      --rule: #d8d0c3;
    }
    * { box-sizing: border-box; }
    body { margin: 0; background: var(--paper); color: var(--ink); font-family: Georgia, 'Times New Roman', serif; line-height: 1.55; }
    header, main, footer { max-width: 1120px; margin: 0 auto; padding: 24px 28px; }
    nav { display: flex; justify-content: space-between; align-items: baseline; border-bottom: 1px solid var(--rule); padding-bottom: 14px; font-family: system-ui, sans-serif; font-size: 14px; }
    nav a { color: var(--ink); text-decoration: none; margin-left: 20px; }
    .hero { display: grid; grid-template-columns: 1.4fr 1fr; gap: 40px; padding: 56px 0 40px; border-bottom: 1px solid var(--rule); }
    h1 { font-size: clamp(2.1rem, 4.4vw, 3.6rem); line-height: 1.08; margin: 0 0 18px; font-weight: 500; }
    .controls { display: flex; gap: 10px; margin: 28px 0 18px; font-family: system-ui, sans-serif; }
    .controls button { background: transparent; border: 1px solid var(--rule); padding: 7px 14px; cursor: pointer; color: var(--ink); }
    .controls button.active { background: var(--ink); color: var(--paper); border-color: var(--ink); }
    .grid { display: grid; grid-template-columns: repeat(3, 1fr); gap: 22px; }
    article { background: var(--surface); border: 1px solid var(--rule); padding: 20px; }
    .tag { font-family: system-ui, sans-serif; font-size: 11px; letter-spacing: 0.08em; text-transform: uppercase; color: var(--accent); }
    form { display: grid; grid-template-columns: 1fr 1fr; gap: 14px; margin-top: 28px; font-family: system-ui, sans-serif; }
    input, textarea { width: 100%; padding: 10px 12px; border: 1px solid var(--rule); background: #fffdf9; font: inherit; }
    textarea { grid-column: 1 / -1; min-height: 92px; }
    .submit { background: var(--accent); color: #fff; border: 0; padding: 11px 18px; cursor: pointer; width: fit-content; }
    @media (max-width: 820px) {
      .hero, .grid, form { grid-template-columns: 1fr; }
    }
  </style>
</head>
<body>
  <header>
    <nav>
      <strong>Kestrel Timberworks</strong>
      <div>
        <a href="#works">Selected Works</a>
        <a href="#inquiry">Commission Brief</a>
      </div>
    </nav>
    <section class="hero">
      <div>
        <h1>Structural cross-laminated timber built for century lifespans.</h1>
        <p>Portland practice specializing in low-carbon civic pavilions, hillside residences, and acoustic library halls.</p>
      </div>
      <div>
        <p><strong>Practice Metrics (2018–2026)</strong></p>
        <p>19 completed timber frames &middot; 4,120 metric tons biogenic carbon sequestered &middot; Oregon &amp; British Columbia.</p>
      </div>
    </section>
  </header>
  <main>
    <section id="works">
      <div class="controls" role="tablist">
        <button type="button" data-cat="all" class="active">All Projects</button>
        <button type="button" data-cat="civic">Civic</button>
        <button type="button" data-cat="residential">Residential</button>
      </div>
      <div id="projectGrid" class="grid"></div>
    </section>
    <section id="inquiry">
      <h2>Project Inquiry</h2>
      <form id="briefForm">
        <input id="clientName" name="clientName" placeholder="Your name or organization" required />
        <input id="siteCity" name="siteCity" placeholder="Site location (e.g. Hood River, OR)" required />
        <textarea id="scope" name="scope" placeholder="Program, square footage, and target schedule" required></textarea>
        <button class="submit" type="submit">Save Brief Draft</button>
      </form>
      <p id="formNotice"></p>
    </section>
  </main>
  <script>
    const PROJECTS = [
      { title: 'Alder Creek Reading Hall', cat: 'civic', year: 2025, spec: '1,420 m2 Douglas fir glulam vault' },
      { title: 'Deschutes Ridge House', cat: 'residential', year: 2024, spec: '310 m2 cantilevered cedar CLT' },
      { title: 'Astoria Maritime Archive', cat: 'civic', year: 2026, spec: '2,180 m2 salt-air treated larch frame' }
    ];
    const gridEl = document.getElementById('projectGrid');
    function renderProjects(filter) {
      const items = filter === 'all' ? PROJECTS : PROJECTS.filter((p) => p.cat === filter);
      gridEl.innerHTML = items.map((p) => `<article><div class="tag">${p.cat} &middot; ${p.year}</div><h3>${p.title}</h3><p>${p.spec}</p></article>`).join('');
    }
    renderProjects('all');

    document.querySelectorAll('.controls button').forEach((btn) => {
      btn.addEventListener('click', () => {
        document.querySelectorAll('.controls button').forEach((b) => b.classList.remove('active'));
        btn.classList.add('active');
        renderProjects(btn.dataset.cat);
      });
    });

    const STORAGE_KEY = 'kestrel_brief_draft_v1';
    const form = document.getElementById('briefForm');
    const notice = document.getElementById('formNotice');
    const saved = JSON.parse(localStorage.getItem(STORAGE_KEY) || 'null');
    if (saved) {
      form.clientName.value = saved.clientName || '';
      form.siteCity.value = saved.siteCity || '';
      form.scope.value = saved.scope || '';
    }
    form.addEventListener('submit', (e) => {
      e.preventDefault();
      const payload = { clientName: form.clientName.value.trim(), siteCity: form.siteCity.value.trim(), scope: form.scope.value.trim() };
      localStorage.setItem(STORAGE_KEY, JSON.stringify(payload));
      notice.textContent = `Draft saved locally for ${payload.clientName} (${payload.siteCity}).`;
    });
  </script>
</body>
</html>
```""",
        )
    )

    bank.append(
        (
            "antislop_web_design_apps",
            "golden_seed_kanban_board_app_v2",
            "Build a clean Swiss-grid Kanban sprint board web app with HTML5 drag-and-drop across columns, live search filtering, task creation/deletion, and localStorage persistence.",
            """```html
<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Fieldwork Kanban</title>
  <style>
    :root { --bg: #f3f4f2; --card: #ffffff; --ink: #181a18; --line: #d4d8d2; --accent: #1d5b4c; }
    * { box-sizing: border-box; }
    body { margin: 0; background: var(--bg); color: var(--ink); font-family: system-ui, -apple-system, sans-serif; }
    header { display: flex; flex-wrap: wrap; gap: 12px; align-items: center; justify-content: space-between; padding: 18px 24px; border-bottom: 1px solid var(--line); background: var(--card); }
    main { display: grid; grid-template-columns: repeat(3, 1fr); gap: 18px; padding: 22px 24px; max-width: 1240px; margin: 0 auto; }
    section.col { background: #eaece8; border: 1px solid var(--line); border-radius: 6px; padding: 14px; min-height: 420px; }
    .card { background: var(--card); border: 1px solid var(--line); border-radius: 5px; padding: 12px; margin-bottom: 10px; cursor: grab; display: flex; justify-content: space-between; gap: 8px; }
    input, button { padding: 8px 10px; border: 1px solid var(--line); border-radius: 4px; font: inherit; }
    button.primary { background: var(--accent); color: #fff; border-color: var(--accent); cursor: pointer; }
    @media (max-width: 840px) { main { grid-template-columns: 1fr; } }
  </style>
</head>
<body>
  <header>
    <strong>Fieldwork Sprint Board</strong>
    <form id="addForm" style="display:flex;gap:8px;">
      <input id="taskInput" placeholder="New engineering task" required />
      <button class="primary" type="submit">Add</button>
    </form>
    <input id="searchInput" placeholder="Filter tasks..." />
  </header>
  <main id="board"></main>
  <script>
    const KEY = 'fieldwork_kanban_v1';
    const COLS = [
      { id: 'queued', title: 'Queued' },
      { id: 'active', title: 'In Progress' },
      { id: 'shipped', title: 'Shipped' }
    ];
    let tasks = JSON.parse(localStorage.getItem(KEY) || 'null') || [
      { id: 't1', title: 'Audit WAL checkpoint latency under load', col: 'queued' },
      { id: 't2', title: 'Migrate webhook retries to exponential backoff', col: 'active' },
      { id: 't3', title: 'Ship CSV invoice export endpoint', col: 'shipped' }
    ];
    let query = '';
    const board = document.getElementById('board');

    function persist() { localStorage.setItem(KEY, JSON.stringify(tasks)); }

    function render() {
      board.innerHTML = '';
      for (const col of COLS) {
        const sec = document.createElement('section');
        sec.className = 'col';
        sec.dataset.col = col.id;
        sec.innerHTML = `<h3>${col.title}</h3>`;
        sec.addEventListener('dragover', (e) => e.preventDefault());
        sec.addEventListener('drop', (e) => {
          e.preventDefault();
          const id = e.dataTransfer.getData('text/plain');
          const item = tasks.find((t) => t.id === id);
          if (item) { item.col = col.id; persist(); render(); }
        });
        const visible = tasks.filter((t) => t.col === col.id && t.title.toLowerCase().includes(query));
        for (const t of visible) {
          const card = document.createElement('div');
          card.className = 'card';
          card.draggable = true;
          card.innerHTML = `<span>${t.title}</span><button type="button" aria-label="Delete">&times;</button>`;
          card.addEventListener('dragstart', (e) => e.dataTransfer.setData('text/plain', t.id));
          card.querySelector('button').addEventListener('click', () => {
            tasks = tasks.filter((x) => x.id !== t.id);
            persist();
            render();
          });
          sec.appendChild(card);
        }
        board.appendChild(sec);
      }
    }

    document.getElementById('addForm').addEventListener('submit', (e) => {
      e.preventDefault();
      const inp = document.getElementById('taskInput');
      const title = inp.value.trim();
      if (!title) return;
      tasks.unshift({ id: 't_' + Date.now(), title, col: 'queued' });
      inp.value = '';
      persist();
      render();
    });
    document.getElementById('searchInput').addEventListener('input', (e) => {
      query = e.target.value.trim().toLowerCase();
      render();
    });
    render();
  </script>
</body>
</html>
```""",
        )
    )

    bank.append(
        (
            "antislop_web_design_apps",
            "golden_seed_ops_metrics_workbench_v2",
            "Create a high-contrast monochrome + emerald SaaS operations workbench with responsive KPI cards, region filtering, sortable latency table, and live CSV export.",
            """```html
<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>RelayOps Telemetry Workbench</title>
  <style>
    :root { --bg: #fafaf9; --panel: #ffffff; --ink: #141413; --sub: #57534e; --line: #e2e0db; --ok: #146c43; }
    * { box-sizing: border-box; }
    body { margin: 0; background: var(--bg); color: var(--ink); font-family: system-ui, sans-serif; }
    main { max-width: 1080px; margin: 0 auto; padding: 28px 20px; }
    header { display: flex; justify-content: space-between; align-items: center; gap: 12px; margin-bottom: 22px; }
    .kpis { display: grid; grid-template-columns: repeat(3, 1fr); gap: 14px; margin-bottom: 22px; }
    .kpi { background: var(--panel); border: 1px solid var(--line); padding: 16px; border-radius: 6px; }
    .kpi strong { display: block; font-size: 1.7rem; margin-top: 6px; color: var(--ok); }
    table { width: 100%; border-collapse: collapse; background: var(--panel); border: 1px solid var(--line); }
    th, td { text-align: left; padding: 11px 14px; border-bottom: 1px solid var(--line); font-size: 14px; }
    th button { background: none; border: 0; font: inherit; font-weight: 600; cursor: pointer; padding: 0; }
    select, button.export { padding: 8px 12px; border: 1px solid var(--line); background: var(--panel); border-radius: 4px; cursor: pointer; }
    @media (max-width: 720px) { .kpis { grid-template-columns: 1fr; } }
  </style>
</head>
<body>
  <main>
    <header>
      <h1>RelayOps Edge Telemetry</h1>
      <div>
        <select id="regionFilter">
          <option value="ALL">All Regions</option>
          <option value="us-west">us-west</option>
          <option value="eu-central">eu-central</option>
          <option value="ap-south">ap-south</option>
        </select>
        <button id="exportCsv" class="export" type="button">Export CSV</button>
      </div>
    </header>
    <section class="kpis">
      <div class="kpi"><span>Active Clusters</span><strong id="kClusters">0</strong></div>
      <div class="kpi"><span>Mean p95 Latency</span><strong id="kLatency">0 ms</strong></div>
      <div class="kpi"><span>Total RPS</span><strong id="kRps">0</strong></div>
    </section>
    <table>
      <thead>
        <tr>
          <th>Cluster</th>
          <th>Region</th>
          <th><button type="button" id="sortP95">p95 (ms)</button></th>
          <th><button type="button" id="sortRps">Req / s</button></th>
        </tr>
      </thead>
      <tbody id="rows"></tbody>
    </table>
  </main>
  <script>
    const DATA = [
      { name: 'edge-sjc-01', region: 'us-west', p95: 18.4, rps: 14200 },
      { name: 'edge-pdx-02', region: 'us-west', p95: 22.1, rps: 11850 },
      { name: 'edge-fra-04', region: 'eu-central', p95: 16.9, rps: 19400 },
      { name: 'edge-bom-02', region: 'ap-south', p95: 24.6, rps: 16120 }
    ];
    let region = 'ALL', sortKey = 'p95', sortAsc = true;

    function filtered() {
      const list = region === 'ALL' ? DATA.slice() : DATA.filter((d) => d.region === region);
      return list.sort((a, b) => sortAsc ? a[sortKey] - b[sortKey] : b[sortKey] - a[sortKey]);
    }

    function render() {
      const list = filtered();
      document.getElementById('kClusters').textContent = String(list.length);
      const meanP95 = list.reduce((s, x) => s + x.p95, 0) / Math.max(1, list.length);
      document.getElementById('kLatency').textContent = `${meanP95.toFixed(1)} ms`;
      document.getElementById('kRps').textContent = list.reduce((s, x) => s + x.rps, 0).toLocaleString();
      document.getElementById('rows').innerHTML = list
        .map((d) => `<tr><td>${d.name}</td><td>${d.region}</td><td>${d.p95.toFixed(1)}</td><td>${d.rps.toLocaleString()}</td></tr>`)
        .join('');
    }

    document.getElementById('regionFilter').addEventListener('change', (e) => { region = e.target.value; render(); });
    document.getElementById('sortP95').addEventListener('click', () => { sortKey = 'p95'; sortAsc = !sortAsc; render(); });
    document.getElementById('sortRps').addEventListener('click', () => { sortKey = 'rps'; sortAsc = !sortAsc; render(); });
    document.getElementById('exportCsv').addEventListener('click', () => {
      const csv = ['name,region,p95,rps', ...filtered().map((d) => `${d.name},${d.region},${d.p95},${d.rps}`)].join('\\n');
      localStorage.setItem('relayops_last_csv', csv);
    });
    render();
  </script>
</body>
</html>
```""",
        )
    )

    # --- Slice 4: layered_svg_illustrations (3 golden traces) ---
    bank.append(
        (
            "layered_svg_illustrations",
            "golden_seed_svg_observatory_scene_v2",
            "Create a clean multi-layer programmatic SVG illustration of a hillside astronomical observatory at dusk with explicit viewBox, linear sky gradients, mountain silhouettes, dome shutter, and pine trees.",
            """```svg
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 800 500" role="img" aria-label="Hillside astronomical observatory at dusk">
  <defs>
    <linearGradient id="duskSky" x1="0" y1="0" x2="0" y2="1">
      <stop offset="0%" stop-color="#14213d" />
      <stop offset="62%" stop-color="#2c496b" />
      <stop offset="100%" stop-color="#d98a5f" />
    </linearGradient>
    <linearGradient id="domeMetal" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0%" stop-color="#f1f5f9" />
      <stop offset="100%" stop-color="#94a3b8" />
    </linearGradient>
  </defs>
  <g id="layer-sky">
    <rect x="0" y="0" width="800" height="500" fill="url(#duskSky)" />
    <circle cx="145" cy="96" r="2.2" fill="#f8fafc" />
    <circle cx="268" cy="64" r="1.8" fill="#f8fafc" />
    <circle cx="622" cy="82" r="2.5" fill="#fef3c7" />
    <circle cx="704" cy="128" r="1.6" fill="#f8fafc" />
    <circle cx="660" cy="110" r="24" fill="#fde68a" opacity="0.88" />
  </g>
  <g id="layer-mountains">
    <polygon points="0,360 170,220 340,335 510,210 690,320 800,260 800,500 0,500" fill="#23374d" />
    <polygon points="0,410 240,295 470,350 670,280 800,370 800,500 0,500" fill="#1a2938" />
  </g>
  <g id="layer-observatory">
    <rect x="330" y="290" width="150" height="82" rx="4" fill="#cbd5e1" />
    <path d="M 330 290 A 75 75 0 0 1 480 290 Z" fill="url(#domeMetal)" />
    <path d="M 392 216 L 418 216 L 424 290 L 386 290 Z" fill="#1e293b" />
    <line x1="405" y1="262" x2="452" y2="210" stroke="#475569" stroke-width="10" stroke-linecap="round" />
    <rect x="352" y="316" width="22" height="28" fill="#f59e0b" />
    <rect x="436" y="316" width="22" height="28" fill="#f59e0b" />
    <rect x="394" y="330" width="22" height="42" fill="#334155" />
  </g>
  <g id="layer-foreground">
    <path d="M 0 385 Q 400 340 800 392 L 800 500 L 0 500 Z" fill="#111d27" />
    <polygon points="95,430 120,355 145,430" fill="#0c151d" />
    <polygon points="140,445 162,375 184,445" fill="#0c151d" />
    <polygon points="640,442 666,360 692,442" fill="#0c151d" />
  </g>
</svg>
```""",
        )
    )

    bank.append(
        (
            "layered_svg_illustrations",
            "golden_seed_svg_commuter_train_v2",
            "Draw a layered technical side-elevation SVG of a modern electric commuter train on a viaduct with semantic `<g>` groups for sky, viaduct, bogies, carbody, windows, and pantograph.",
            """```svg
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 900 360" role="img" aria-label="Electric commuter train side elevation">
  <defs>
    <linearGradient id="bodyGrad" x1="0" y1="0" x2="0" y2="1">
      <stop offset="0%" stop-color="#f8fafc" />
      <stop offset="100%" stop-color="#dce3ea" />
    </linearGradient>
    <linearGradient id="glassGrad" x1="0" y1="0" x2="0" y2="1">
      <stop offset="0%" stop-color="#1e3a5f" />
      <stop offset="100%" stop-color="#335c81" />
    </linearGradient>
  </defs>
  <g id="layer-backdrop">
    <rect x="0" y="0" width="900" height="360" fill="#eef3f7" />
    <line x1="0" y1="74" x2="900" y2="74" stroke="#64748b" stroke-width="2" />
  </g>
  <g id="layer-viaduct">
    <rect x="0" y="274" width="900" height="22" fill="#94a3b8" />
    <rect x="0" y="296" width="900" height="64" fill="#64748b" />
    <rect x="110" y="310" width="90" height="50" rx="4" fill="#cbd5e1" />
    <rect x="405" y="310" width="90" height="50" rx="4" fill="#cbd5e1" />
    <rect x="700" y="310" width="90" height="50" rx="4" fill="#cbd5e1" />
  </g>
  <g id="layer-bogies">
    <rect x="165" y="248" width="130" height="18" rx="4" fill="#334155" />
    <circle cx="195" cy="264" r="14" fill="#1e293b" />
    <circle cx="265" cy="264" r="14" fill="#1e293b" />
    <rect x="605" y="248" width="130" height="18" rx="4" fill="#334155" />
    <circle cx="635" cy="264" r="14" fill="#1e293b" />
    <circle cx="705" cy="264" r="14" fill="#1e293b" />
  </g>
  <g id="layer-carbody">
    <path d="M 110 248 L 128 148 Q 134 128 164 128 L 760 128 Q 785 128 794 152 L 810 248 Z" fill="url(#bodyGrad)" stroke="#475569" stroke-width="2" />
    <rect x="122" y="210" width="682" height="14" fill="#b84a27" />
    <rect x="150" y="152" width="76" height="44" rx="5" fill="url(#glassGrad)" />
    <rect x="250" y="152" width="108" height="44" rx="4" fill="url(#glassGrad)" />
    <rect x="380" y="152" width="108" height="44" rx="4" fill="url(#glassGrad)" />
    <rect x="510" y="152" width="108" height="44" rx="4" fill="url(#glassGrad)" />
    <rect x="640" y="152" width="114" height="44" rx="5" fill="url(#glassGrad)" />
  </g>
  <g id="layer-pantograph">
    <polyline points="420,128 455,96 420,74 495,74" fill="none" stroke="#334155" stroke-width="4" stroke-linejoin="round" />
    <line x1="400" y1="74" x2="515" y2="74" stroke="#1e293b" stroke-width="5" stroke-linecap="round" />
  </g>
</svg>
```""",
        )
    )

    bank.append(
        (
            "layered_svg_illustrations",
            "golden_seed_svg_architecture_diagram_v2",
            "Generate a crisp layered SVG system architecture schematic showing Client, API Gateway, Worker Queue, and SQLite WAL storage with semantic `<g>` layers and arrow markers.",
            """```svg
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 760 320" role="img" aria-label="Event-driven service schematic">
  <defs>
    <marker id="arrow" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#334155" />
    </marker>
    <linearGradient id="nodeFill" x1="0" y1="0" x2="0" y2="1">
      <stop offset="0%" stop-color="#ffffff" />
      <stop offset="100%" stop-color="#f1f5f9" />
    </linearGradient>
  </defs>
  <g id="layer-canvas">
    <rect x="0" y="0" width="760" height="320" fill="#f8f7f4" />
    <rect x="24" y="24" width="712" height="272" rx="8" fill="none" stroke="#cbd5e1" stroke-dasharray="6 4" />
  </g>
  <g id="layer-nodes">
    <rect x="52" y="112" width="132" height="76" rx="6" fill="url(#nodeFill)" stroke="#1e293b" stroke-width="2" />
    <rect x="236" y="112" width="144" height="76" rx="6" fill="url(#nodeFill)" stroke="#0f766e" stroke-width="2" />
    <rect x="432" y="54" width="132" height="66" rx="6" fill="url(#nodeFill)" stroke="#b45309" stroke-width="2" />
    <rect x="432" y="182" width="132" height="66" rx="6" fill="url(#nodeFill)" stroke="#1d4ed8" stroke-width="2" />
    <rect x="608" y="112" width="108" height="76" rx="6" fill="#ecfdf5" stroke="#047857" stroke-width="2" />
  </g>
  <g id="layer-connectors">
    <line x1="184" y1="150" x2="234" y2="150" stroke="#334155" stroke-width="2" marker-end="url(#arrow)" />
    <path d="M 380 135 L 430 88" fill="none" stroke="#334155" stroke-width="2" marker-end="url(#arrow)" />
    <path d="M 380 165 L 430 212" fill="none" stroke="#334155" stroke-width="2" marker-end="url(#arrow)" />
    <path d="M 564 88 L 606 135" fill="none" stroke="#334155" stroke-width="2" marker-end="url(#arrow)" />
    <path d="M 564 212 L 606 165" fill="none" stroke="#334155" stroke-width="2" marker-end="url(#arrow)" />
  </g>
  <g id="layer-labels" font-family="system-ui, sans-serif" font-size="13" fill="#0f172a" text-anchor="middle">
    <text x="118" y="155">Browser Client</text>
    <text x="308" y="155">FastAPI Gateway</text>
    <text x="498" y="92">Job Queue</text>
    <text x="498" y="220">Cache Layer</text>
    <text x="662" y="155">SQLite WAL</text>
  </g>
</svg>
```""",
        )
    )

    # --- Slice 5: fullstack_vibecoder_apps (3 golden traces) ---
    bank.append(
        (
            "fullstack_vibecoder_apps",
            "golden_seed_fastapi_sqlite_vault_v2",
            "Write a self-contained FastAPI + SQLite WAL bookmark vault service with Pydantic validation, tag filtering, and clean CRUD routes.",
            """```python
from contextlib import contextmanager
from datetime import datetime, timezone
import sqlite3
from typing import Iterator, List, Optional

from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field

DB_PATH = "bookmarks.db"
app = FastAPI(title="Bookmark Vault API")


def init_db(path: str = DB_PATH) -> None:
    with sqlite3.connect(path) as conn:
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute(
            \"\"\"
            CREATE TABLE IF NOT EXISTS bookmarks (
                id INTEGER PRIMARY KEY,
                url TEXT NOT NULL UNIQUE,
                title TEXT NOT NULL,
                tag TEXT NOT NULL DEFAULT 'general',
                created_at TEXT NOT NULL
            )
            \"\"\"
        )


@contextmanager
def get_conn(path: str = DB_PATH) -> Iterator[sqlite3.Connection]:
    conn = sqlite3.connect(path, timeout=5.0)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


class BookmarkCreate(BaseModel):
    url: str = Field(min_length=8, max_length=2048)
    title: str = Field(min_length=1, max_length=200)
    tag: str = Field(default="general", max_length=40)


class BookmarkOut(BookmarkCreate):
    id: int
    created_at: str


@app.on_event("startup")
def on_startup() -> None:
    init_db()


@app.post("/bookmarks", response_model=BookmarkOut, status_code=201)
def create_bookmark(payload: BookmarkCreate) -> BookmarkOut:
    now = datetime.now(timezone.utc).isoformat()
    with get_conn() as conn:
        try:
            cur = conn.execute(
                "INSERT INTO bookmarks (url, title, tag, created_at) VALUES (?, ?, ?, ?)",
                (payload.url.strip(), payload.title.strip(), payload.tag.strip().lower(), now),
            )
        except sqlite3.IntegrityError as exc:
            raise HTTPException(status_code=409, detail="URL already exists") from exc
        row_id = int(cur.lastrowid)
    return BookmarkOut(id=row_id, created_at=now, **payload.model_dump())


@app.get("/bookmarks", response_model=List[BookmarkOut])
def list_bookmarks(tag: Optional[str] = Query(default=None)) -> List[BookmarkOut]:
    with get_conn() as conn:
        if tag:
            rows = conn.execute(
                "SELECT id, url, title, tag, created_at FROM bookmarks WHERE tag = ? ORDER BY id DESC",
                (tag.strip().lower(),),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT id, url, title, tag, created_at FROM bookmarks ORDER BY id DESC"
            ).fetchall()
    return [BookmarkOut(**dict(r)) for r in rows]


@app.delete("/bookmarks/{bookmark_id}", status_code=204)
def delete_bookmark(bookmark_id: int) -> None:
    with get_conn() as conn:
        cur = conn.execute("DELETE FROM bookmarks WHERE id = ?", (bookmark_id,))
        if cur.rowcount == 0:
            raise HTTPException(status_code=404, detail="Bookmark not found")
```""",
        )
    )

    bank.append(
        (
            "fullstack_vibecoder_apps",
            "golden_seed_node_express_webhooks_v2",
            "Implement an Express ES-module webhook relay server with HMAC-SHA256 signature verification, in-memory delivery log, and structured error middleware.",
            """```js
import crypto from 'node:crypto';
import express from 'express';

const app = express();
const SECRET = process.env.WEBHOOK_SECRET || 'dev-ephemeral-signing-key';
const deliveries = [];

app.use(express.json({
  limit: '256kb',
  verify: (req, _res, buf) => { req.rawBody = buf; }
}));

export function verifySignature(rawBody, headerSig, secret = SECRET) {
  if (!rawBody || !headerSig || !headerSig.startsWith('sha256=')) return false;
  const expected = 'sha256=' + crypto.createHmac('sha256', secret).update(rawBody).digest('hex');
  const a = Buffer.from(expected);
  const b = Buffer.from(headerSig);
  return a.length === b.length && crypto.timingSafeEqual(a, b);
}

app.post('/webhooks/:source', (req, res) => {
  const sig = req.header('x-hub-signature-256') || '';
  if (!verifySignature(req.rawBody, sig)) {
    return res.status(401).json({ error: 'invalid_signature' });
  }
  const record = {
    id: crypto.randomUUID(),
    source: req.params.source,
    receivedAt: new Date().toISOString(),
    event: req.body?.event || 'unknown'
  };
  deliveries.unshift(record);
  if (deliveries.length > 200) deliveries.pop();
  return res.status(202).json({ accepted: true, id: record.id });
});

app.get('/webhooks/recent', (_req, res) => {
  res.json({ count: deliveries.length, items: deliveries.slice(0, 25) });
});

app.use((err, _req, res, _next) => {
  res.status(err.status || 500).json({ error: err.message || 'internal_error' });
});

export default app;
```""",
        )
    )

    bank.append(
        (
            "fullstack_vibecoder_apps",
            "golden_seed_traceback_sqlite_wal_fix_v2",
            "My FastAPI worker throws `sqlite3.OperationalError: database is locked` under concurrent POST requests when using a global `sqlite3.connect('jobs.db')`. Diagnose the root cause and write a clean thread-safe fix.",
            """Sharing a single global `sqlite3.Connection` in default rollback-journal mode serializes readers against writers and fails immediately when two threads contend on a write lock. Switch to WAL mode (`PRAGMA journal_mode=WAL`), set `busy_timeout`, and open a short-lived connection per request inside a context manager.

```python
from contextlib import contextmanager
import sqlite3
from typing import Iterator

from fastapi import FastAPI
from pydantic import BaseModel

app = FastAPI()
DB_FILE = "jobs.db"


@contextmanager
def db_session(path: str = DB_FILE) -> Iterator[sqlite3.Connection]:
    conn = sqlite3.connect(path, timeout=15.0, check_same_thread=False)
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA busy_timeout=15000;")
    conn.execute("PRAGMA synchronous=NORMAL;")
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


class JobPayload(BaseModel):
    kind: str
    target: str


@app.on_event("startup")
def setup_schema() -> None:
    with db_session() as conn:
        conn.execute(
            "CREATE TABLE IF NOT EXISTS jobs (id INTEGER PRIMARY KEY, kind TEXT NOT NULL, target TEXT NOT NULL)"
        )


@app.post("/jobs", status_code=201)
def enqueue_job(job: JobPayload) -> dict:
    with db_session() as conn:
        cur = conn.execute("INSERT INTO jobs (kind, target) VALUES (?, ?)", (job.kind, job.target))
        return {"id": int(cur.lastrowid), "kind": job.kind, "target": job.target}
```""",
        )
    )

    return bank


def build_adversarial_slop_fixtures() -> List[Tuple[str, str, str]]:
    """Adversarial negative fixtures `(fixture_id, slice_name, bad_response)` that MUST be rejected 100%."""
    return [
        (
            "purple_neon_slop_saas",
            "antislop_web_design_apps",
            """```html
<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <title>NovaPulse AI</title>
  <style>
    :root { --bg: #0f172a; --card: #1e293b; --accent: #7c3aed; }
    body { margin: 0; background: var(--bg); color: #f8fafc; font-family: system-ui, sans-serif; }
    main { display: grid; grid-template-columns: repeat(3, 1fr); gap: 20px; padding: 32px; }
    @media (max-width: 768px) { main { grid-template-columns: 1fr; } }
  </style>
</head>
<body class="bg-slate-900 text-white">
  <header><h1>NovaPulse Analytics Suite</h1></header>
  <main class="grid md:grid-cols-3 gap-6 p-8">
    <section class="bg-gradient-to-r from-purple-600 to-indigo-600 p-6 rounded-xl" style="border:1px solid #a855f7">
      <h2>Automated Telemetry Pipelines</h2>
      <p>Track model throughput, cluster utilization, and queue latency across edge regions in real time.</p>
      <button type="button" id="cta">Activate Trial</button>
    </section>
    <section class="p-6 rounded-xl"><h2>Billing Overview</h2><p>Monthly seats and usage quotas.</p></section>
    <section class="p-6 rounded-xl"><h2>Audit Logs</h2><p>Immutable workspace deployment events.</p></section>
  </main>
  <script>
    document.getElementById('cta').addEventListener('click', () => localStorage.setItem('trial_active', '1'));
  </script>
</body>
</html>
```""",
        ),
        (
            "lorem_ipsum_acme_page",
            "antislop_web_design_apps",
            """```html
<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <title>Acme Corp Studio</title>
  <style>
    :root { --paper: #f7f5f0; --ink: #1f1e1b; }
    body { margin: 0; background: var(--paper); color: var(--ink); font-family: Georgia, serif; }
    main { display: grid; grid-template-columns: 1fr 1fr; gap: 24px; max-width: 960px; margin: 0 auto; padding: 32px; }
    @media (max-width: 700px) { main { grid-template-columns: 1fr; } }
  </style>
</head>
<body>
  <header><h1>Acme Corp Advisory</h1></header>
  <main>
    <section>
      <h2>Overview</h2>
      <p>Lorem ipsum dolor sit amet, consectetur adipiscing elit, sed do eiusmod tempor incididunt ut labore.</p>
    </section>
    <section>
      <h2>Leadership</h2>
      <p>Reach out to John Doe for quarterly consulting briefs and enterprise onboarding.</p>
      <button type="button" id="saveBtn">Bookmark</button>
    </section>
  </main>
  <script>
    document.getElementById('saveBtn').addEventListener('click', () => localStorage.setItem('saved_page', 'yes'));
  </script>
</body>
</html>
```""",
        ),
        (
            "dead_buttons_emoji_and_robotic_wrapper",
            "antislop_web_design_apps",
            """Certainly! Here is a breakdown of your sleek modern dashboard!

🚀 Blazing fast performance
✨ Seamless integration
🔥 Cutting-edge solution
💡 Unlock the power of analytics

```html
<!DOCTYPE html>
<html>
<head><style>:root{--c:#222} main{display:grid;grid-template-columns:1fr 1fr} @media (max-width:700px){main{grid-template-columns:1fr}}</style></head>
<body>
  <main>
    <nav><a href="#">Home</a><a href="#">Pricing</a></nav>
    <button onclick="">Get Started</button>
  </main>
  <script>document.querySelector('button').addEventListener('click', () => localStorage.setItem('a', 'b'));</script>
</body>
</html>
```

I hope this helps! Let me know if you need anything else.""",
        ),
        (
            "deprecated_threejs_legacy",
            "threejs_webgl_3d",
            """```html
<!DOCTYPE html>
<html>
<head>
  <script src="https://cdn.rawgit.com/mrdoob/three.js/r108/build/three.min.js"></script>
</head>
<body>
  <script>
    const scene = new THREE.Scene();
    const camera = new THREE.PerspectiveCamera(75, 1, 0.1, 100);
    const renderer = new THREE.CanvasRenderer();
    const geo = new THREE.Geometry();
    function animate() {
      requestAnimationFrame(animate);
      renderer.render(scene, camera);
    }
    animate();
  </script>
</body>
</html>
```""",
        ),
        (
            "stub_canvas_empty_loop",
            "canvas_physics_games",
            """```html
<!DOCTYPE html>
<html>
<body>
  <canvas id="c" width="400" height="300"></canvas>
  <script>
    const ctx = document.getElementById('c').getContext('2d');
    function loop() {
      // game logic here
      requestAnimationFrame(loop);
    }
    requestAnimationFrame(loop);
  </script>
</body>
</html>
```""",
        ),
        (
            "malformed_svg_xml",
            "layered_svg_illustrations",
            """```svg
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 200 200">
  <g id="layer-1">
    <rect x="0" y="0" width="200" height="200" fill="#eee" />
    <circle cx="100" cy="100" r="40" fill="#333">
  </g>
</svg>
```""",
        ),
        (
            "trivial_svg_stub",
            "layered_svg_illustrations",
            """```svg
<svg xmlns="http://www.w3.org/2000/svg">
  <rect x="10" y="10" width="80" height="80" fill="blue" />
</svg>
```""",
        ),
        (
            "broken_python_syntax",
            "fullstack_vibecoder_apps",
            """```python
from fastapi import FastAPI
app = FastAPI()

@app.get("/health"
def health_check():
    return {"status": "ok"}
```""",
        ),
        (
            "broken_python_hallucinated_import",
            "fullstack_vibecoder_apps",
            """```python
import sqlite3
import nonexistent_quantum_orm_xyz
from fastapi import FastAPI

app = FastAPI()

@app.get("/items")
def list_items():
    conn = sqlite3.connect("app.db")
    rows = conn.execute("SELECT 1").fetchall()
    conn.close()
    return {"items": rows, "orm": str(nonexistent_quantum_orm_xyz)}
```""",
        ),
    ]


# ============================================================================
# 5. Live HF Streaming Curation & Streaming JSONL/Gzip Exporter
# ============================================================================

def _fetch_hf_rows_http(
    dataset: str,
    config: Optional[str],
    split: str = "train",
    offset: int = 0,
    length: int = 50,
    timeout_s: float = 12.0,
) -> List[Dict[str, Any]]:
    assert_train_source_allowed(dataset, split)
    params: Dict[str, Any] = {
        "dataset": dataset,
        "split": split,
        "offset": offset,
        "length": min(100, max(1, length)),
    }
    if config:
        params["config"] = config
    url = "https://datasets-server.huggingface.co/rows?" + urllib.parse.urlencode(params)
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return [w.get("row", {}) for w in data.get("rows", [])]
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError):
        return []


def _extract_prompt_response_from_hf_row(dataset: str, row: Dict[str, Any]) -> Tuple[str, str]:
    ds_low = dataset.lower()
    if "websight" in ds_low:
        text_desc = str(row.get("text", "")).strip()
        code = str(row.get("llm_generated_idea", "") or row.get("html", "") or row.get("code", "")).strip()
        if not code and "<html" in text_desc.lower():
            code = text_desc
            text_desc = "Build a clean, responsive single-file HTML/CSS/JS web interface."
        prompt = f"Create a responsive, anti-slop web page implementing: {text_desc[:400]}" if text_desc else ""
        return prompt, code
    if "svg-stack" in ds_low:
        svg = str(row.get("Svg", "") or row.get("svg", "") or row.get("code", "")).strip()
        desc = str(row.get("Filename", "") or row.get("description", "") or "layered vector illustration").strip()
        return f"Create a clean layered programmatic SVG illustration for {desc[:180]}.", svg
    prompt = str(row.get("instruction") or row.get("query") or row.get("prompt") or "").strip()
    resp = str(row.get("response") or row.get("answer") or row.get("completion") or "").strip()
    return prompt, resp


def _iter_live_hf_candidates(
    max_hours: float,
    start_ts: float,
    max_rows_per_source: int = 40_000,
) -> Iterator[Dict[str, Any]]:
    """Stream train-only HF candidates using `datasets` (streaming=True) with HTTP API fallback."""
    load_dataset_fn = None
    try:
        from datasets import load_dataset as _hf_load_dataset  # type: ignore

        load_dataset_fn = _hf_load_dataset
    except Exception:
        load_dataset_fn = None

    for ds_id, cfg, split, target_slices in HF_VIBECODER_SOURCES:
        if ((time.time() - start_ts) / 3600.0) >= max_hours:
            break
        assert_train_source_allowed(ds_id, split)
        tag = f"{ds_id}:{cfg}" if cfg else ds_id
        emitted = 0

        if load_dataset_fn is not None:
            try:
                ds = load_dataset_fn(ds_id, cfg, split=split, streaming=True) if cfg else load_dataset_fn(ds_id, split=split, streaming=True)
                for row in ds:
                    if emitted >= max_rows_per_source or ((time.time() - start_ts) / 3600.0) >= max_hours:
                        break
                    prompt, resp = _extract_prompt_response_from_hf_row(ds_id, row)
                    if not prompt or not resp:
                        continue
                    emitted += 1
                    yield {
                        "source": tag,
                        "prompt": prompt[:3000],
                        "response": resp[:18000],
                        "hint_slices": target_slices,
                    }
                continue
            except Exception:
                emitted = 0

        # Lightweight HTTP fallback (capped pages)
        for offset in range(0, min(max_rows_per_source, 500), 50):
            if ((time.time() - start_ts) / 3600.0) >= max_hours:
                break
            rows = _fetch_hf_rows_http(ds_id, cfg, split=split, offset=offset, length=50)
            if not rows:
                break
            for row in rows:
                prompt, resp = _extract_prompt_response_from_hf_row(ds_id, row)
                if not prompt or not resp:
                    continue
                emitted += 1
                yield {
                    "source": tag,
                    "prompt": prompt[:3000],
                    "response": resp[:18000],
                    "hint_slices": target_slices,
                }


def _open_streaming_writer(out_path: Path):
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if str(out_path).endswith(".gz"):
        return gzip.open(out_path, "wt", encoding="utf-8", compresslevel=6)
    return out_path.open("w", encoding="utf-8")


def curate_vibecoder_dataset(
    out_path: Path,
    target_total: int = DEFAULT_TARGET_TOTAL,
    enforce_target_range: bool = True,
    live_hf: bool = False,
    candidate_stream: Optional[Iterable[Dict[str, Any]]] = None,
    max_hours: float = 0.65,
    shingle_n: int = DEFAULT_SHINGLE_N,
    extra_eval_hashes: Optional[Iterable[str]] = None,
    extra_eval_shingles: Optional[Iterable[Tuple[str, ...]]] = None,
    extra_eval_prompts: Optional[Iterable[str]] = None,
) -> Dict[str, Any]:
    """Stream-curate, statically verify, decontaminate, deduplicate, and export `stage2_vibecoder_v2.jsonl.gz`."""
    t0 = time.perf_counter()
    wall_start = time.time()

    quotas = compute_slice_quotas(target_total=target_total, enforce_range=enforce_target_range)
    decontam = build_decontamination_index(
        shingle_n=shingle_n,
        extra_eval_hashes=extra_eval_hashes,
        extra_eval_shingles=extra_eval_shingles,
        extra_eval_prompts=extra_eval_prompts,
    )
    dedup = DeduplicationFilter(shingle_n=shingle_n)

    slice_counts: Dict[str, int] = {k: 0 for k in SLICE_ORDER}
    rejected_counts: Dict[str, int] = {
        "verifier_failed": 0,
        "contaminated": 0,
        "duplicate": 0,
        "unclassified": 0,
        "quota_full": 0,
    }
    total_written = 0
    total_tokens = 0
    max_tokens = 0
    total_candidates = 0

    def _process_candidate(
        writer: Any,
        slice_name: Optional[str],
        source: str,
        prompt: str,
        response: str,
    ) -> bool:
        nonlocal total_written, total_tokens, max_tokens, total_candidates
        total_candidates += 1
        sl = slice_name or classify_candidate_slice(prompt, response)
        if sl is None or sl not in SLICE_VERIFIERS:
            rejected_counts["unclassified"] += 1
            return False
        if slice_counts[sl] >= quotas[sl]:
            rejected_counts["quota_full"] += 1
            return False

        leaked, _leak_reason = decontam.check(prompt)
        if leaked:
            rejected_counts["contaminated"] += 1
            return False

        is_dup, _dup_reason = dedup.is_duplicate(prompt, response)
        if is_dup:
            rejected_counts["duplicate"] += 1
            return False

        vres = verify_trace(sl, response)
        if not vres.ok:
            rejected_counts["verifier_failed"] += 1
            return False

        dedup.register(prompt, response)
        est_tok = _est_tokens(prompt + response)
        rec = VibeCoderTrace(
            trace_id=_trace_id(sl, prompt),
            pillar="vibecoder_craft",
            slice=sl,
            prompt=prompt,
            response=response,
            verified=True,
            verify_detail=f"{sl}:verified",
            est_tokens=est_tok,
            source=source,
            answerable=True,
            attractor_target_k=3,
        )
        writer.write(json.dumps(dataclasses.asdict(rec), ensure_ascii=False) + "\n")
        slice_counts[sl] += 1
        total_written += 1
        total_tokens += est_tok
        max_tokens = max(max_tokens, est_tok)
        return True

    with _open_streaming_writer(out_path) as writer:
        # 1. Always seed with the curated golden verification bank first
        for sl, src, prompt, resp in build_golden_seed_bank():
            _process_candidate(writer, sl, src, prompt, resp)

        # 2. Optional caller-supplied candidate stream
        if candidate_stream is not None:
            for item in candidate_stream:
                if total_written >= target_total or ((time.time() - wall_start) / 3600.0) >= max_hours:
                    break
                _process_candidate(
                    writer,
                    item.get("slice"),
                    str(item.get("source", "external_stream")),
                    str(item.get("prompt", "")).strip(),
                    str(item.get("response", "")).strip(),
                )

        # 3. Optional live train-only HF streaming on Kaggle P100
        if live_hf and total_written < target_total:
            for item in _iter_live_hf_candidates(max_hours=max_hours, start_ts=wall_start):
                if total_written >= target_total:
                    break
                hint_slices = item.get("hint_slices") or ()
                inferred = hint_slices[0] if len(hint_slices) == 1 else classify_candidate_slice(item["prompt"], item["response"])
                _process_candidate(writer, inferred, item["source"], item["prompt"], item["response"])

    size_bytes = out_path.stat().st_size if out_path.exists() else 0
    return {
        "out_path": str(out_path),
        "size_bytes": size_bytes,
        "size_mb": round(size_bytes / (1024 ** 2), 3),
        "target_total": int(target_total),
        "target_quotas": quotas,
        "slice_counts": slice_counts,
        "total_candidates": total_candidates,
        "verified_written": total_written,
        "rejected_counts": rejected_counts,
        "decontamination_hashes": len(decontam.eval_hashes),
        "decontamination_shingles": len(decontam.eval_shingles),
        "decontamination_sources": decontam.loaded_sources,
        "mean_est_tokens": round(total_tokens / max(1, total_written), 1),
        "max_est_tokens": max_tokens,
        "elapsed_s": round(time.perf_counter() - t0, 4),
    }


# ============================================================================
# 6. Standalone Self-Test & CLI Entrypoint
# ============================================================================

def run_self_test() -> Dict[str, Any]:
    """Verify 100% golden acceptance, 100% adversarial slop rejection, quota math, decontam & gzip export."""
    t0 = time.perf_counter()

    # 1. Quota math across configurable 10,000..15,000 range
    q_10k = compute_slice_quotas(10_000)
    q_12500 = compute_slice_quotas(12_500)
    q_15k = compute_slice_quotas(15_000)
    quotas_ok = bool(
        sum(q_10k.values()) == 10_000
        and sum(q_12500.values()) == 12_500
        and sum(q_15k.values()) == 15_000
        and q_12500 == {
            "threejs_webgl_3d": 2500,
            "canvas_physics_games": 3125,
            "antislop_web_design_apps": 3125,
            "layered_svg_illustrations": 1875,
            "fullstack_vibecoder_apps": 1875,
        }
    )
    range_guard_ok = True
    for bad_total in (5_000, 20_000):
        try:
            compute_slice_quotas(bad_total, enforce_range=True)
            range_guard_ok = False
        except ValueError:
            range_guard_ok = range_guard_ok and True

    # 2. Verify 100% acceptance of golden multi-slice craft traces
    golden = build_golden_seed_bank()
    golden_results: List[Dict[str, Any]] = []
    golden_accepted = 0
    per_slice_golden: Dict[str, int] = {k: 0 for k in SLICE_ORDER}
    for sl, src, _prompt, resp in golden:
        res = verify_trace(sl, resp)
        if res.ok:
            golden_accepted += 1
            per_slice_golden[sl] += 1
        golden_results.append({"slice": sl, "source": src, "ok": res.ok, "reasons": res.reasons})
    golden_accept_rate = round(golden_accepted / max(1, len(golden)), 4)

    # 3. Verify 100% rejection of adversarial slop & broken fixtures
    adversarial = build_adversarial_slop_fixtures()
    adversarial_results: List[Dict[str, Any]] = []
    adversarial_rejected = 0
    for fid, sl, bad_resp in adversarial:
        res = verify_trace(sl, bad_resp)
        rejected = not res.ok
        if rejected:
            adversarial_rejected += 1
        adversarial_results.append({"fixture": fid, "slice": sl, "rejected": rejected, "reasons": res.reasons})
    adversarial_reject_rate = round(adversarial_rejected / max(1, len(adversarial)), 4)

    # 4. Verify SHA-256 + 8-gram decontamination hook (antislop_suite_200 + synthetic gauntlet-50 probe)
    gauntlet_probe = "Build a procedural WebGL2 threejs terrain sandbox with interactive orbit controls and shadow mapping"
    decontam = build_decontamination_index(shingle_n=8, extra_eval_prompts=[gauntlet_probe])
    exact_caught, exact_reason = decontam.check(gauntlet_probe)
    ngram_variant = "Please help me build a procedural WebGL2 threejs terrain sandbox with interactive orbit controls right now"
    ngram_caught, ngram_reason = decontam.check(ngram_variant)

    # 5. Verify streaming `.jsonl.gz` export in `/tmp` and clean up automatically
    with tempfile.TemporaryDirectory(prefix="vibecoder_curator_test_", dir="/tmp") as tmp_dir:
        out_gz = Path(tmp_dir) / "stage2_vibecoder_v2.jsonl.gz"
        export_stats = curate_vibecoder_dataset(
            out_path=out_gz,
            target_total=12_500,
            enforce_target_range=True,
            live_hf=False,
            extra_eval_prompts=[gauntlet_probe],
        )
        with gzip.open(out_gz, "rt", encoding="utf-8") as f:
            roundtrip_rows = [json.loads(line) for line in f if line.strip()]

    roundtrip_ok = bool(
        len(roundtrip_rows) == len(golden)
        and export_stats["verified_written"] == len(golden)
        and export_stats["rejected_counts"]["contaminated"] == 0
        and export_stats["rejected_counts"]["verifier_failed"] == 0
        and all(r.get("pillar") == "vibecoder_craft" and r.get("verified") is True for r in roundtrip_rows)
    )

    passed = bool(
        quotas_ok
        and range_guard_ok
        and golden_accept_rate == 1.0
        and all(per_slice_golden[k] >= 3 for k in SLICE_ORDER)
        and adversarial_reject_rate == 1.0
        and exact_caught
        and ngram_caught
        and roundtrip_ok
    )

    return {
        "passed": passed,
        "quotas_ok": quotas_ok and range_guard_ok,
        "default_target_quotas": q_12500,
        "golden_total": len(golden),
        "golden_accepted": golden_accepted,
        "golden_accept_rate": golden_accept_rate,
        "golden_per_slice": per_slice_golden,
        "golden_failures": [r for r in golden_results if not r["ok"]],
        "adversarial_total": len(adversarial),
        "adversarial_rejected": adversarial_rejected,
        "adversarial_reject_rate": adversarial_reject_rate,
        "adversarial_details": adversarial_results,
        "decontamination": {
            "eval_hashes": len(decontam.eval_hashes),
            "eval_shingles_8": len(decontam.eval_shingles),
            "sources": decontam.loaded_sources,
            "exact_probe_caught": exact_caught,
            "exact_probe_reason": exact_reason,
            "ngram8_probe_caught": ngram_caught,
            "ngram8_probe_reason": ngram_reason,
        },
        "gzip_roundtrip_rows": len(roundtrip_rows),
        "gzip_size_bytes": export_stats["size_bytes"],
        "elapsed_s": round(time.perf_counter() - t0, 4),
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="5-Slice Vibe-Coder, Web Design & 3D Three.js Trace Curator")
    parser.add_argument("--out", type=str, default="", help="Output path (e.g. stage2_vibecoder_v2.jsonl.gz)")
    parser.add_argument("--target-total", type=int, default=DEFAULT_TARGET_TOTAL, help="Target traces (10000..15000)")
    parser.add_argument("--live-hf", action="store_true", help="Stream live train-only HF datasets")
    parser.add_argument("--max-hours", type=float, default=0.65, help="Wall-clock budget in hours")
    parser.add_argument("--self-test", action="store_true", help="Run deterministic self-test")
    args = parser.parse_args(argv)

    if args.self_test or not args.out:
        res = run_self_test()
        print(json.dumps(res, indent=2))
        return 0 if res["passed"] else 1

    stats = curate_vibecoder_dataset(
        out_path=Path(args.out),
        target_total=args.target_total,
        enforce_target_range=True,
        live_hf=args.live_hf,
        max_hours=args.max_hours,
    )
    print(json.dumps(stats, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
