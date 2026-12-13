#!/usr/bin/env python3
"""Headless-Browser Visual, Motion & Layout RLVR Verifier for PFR-T-Apex-3B Checkpoint E.

Maintainer: l4rp7
License: Apache-2.0

Provides deterministic and live-Chromium RLVR verification for interactive 2D Canvas
simulations, 3D Three.js / WebGL scenes, static editorial web apps, and SVG graphics:

  1. **Live Headless Chromium / Playwright Backend** (Modal H100 Docker container & hosts
     with Playwright + Chromium):
     - Sandboxed Chromium with ANGLE/SwiftShader software WebGL (`--no-sandbox
       --disable-gpu-sandbox --use-gl=angle --use-angle=swiftshader`).
     - Strict outbound network firewall blocking external exfiltration (allows only
       temp-dir `file://`, `data:`, `blob:`, `about:`, localhost, and explicit allowlist).
     - Strict wall-clock budget (`<= 6.0s`), `pageerror` / `console` / `requestfailed`
       hooks, 3 multi-timestamp captures (`t=0.20s, 0.75s, 1.40s`) across desktop
       (`1280x800`) and mobile (`390x844`), DOM overflow / clipped-button / zero-size
       control auditing, real click + keyboard interactive state probing, and multi-frame
       NumPy L1 motion delta + Shannon visual entropy computation.

  2. **Deterministic Offline Static + Raster-Frame Verifier Backend** (CPU `--dry-run`
     without Playwright, and fast pre-filter on Modal prior to browser spin-up):
     - Real HTML/DOM parsing (`html.parser`), XML SVG validation (`xml.etree.ElementTree`),
       JavaScript lexical/syntax & Canvas/Three.js/WebGL liveness checks, responsive CSS
       layout auditing, deterministic multi-timestamp RGB frame rasterization (`t=0.20s,
       0.75s, 1.40s`) fed through the exact same NumPy L1-motion & entropy analyzer, and
       an Anti-Slop Visual Aesthetic Scorer rejecting purple-on-slate AI-slop gradients,
       Lorem Ipsum, dead `#` links, and low-contrast palettes.

  3. **Composite RLVR Reward + SigLIP Visual TTT Export**:
     - `zero_error_gate` hard multiplier (any JS/WebGL/console/XML error caps reward `<= 0.10`).
     - `motion_liveness_score` (mandatory for animated 2D Canvas / 3D Three.js; skipped for
       static editorial pages / SVGs).
     - `layout_responsive_score` (desktop + mobile zero-overflow, unclipped controls,
       real interactive DOM/state wiring).
     - `aesthetic_antislop_score` (intentional palettes, clean typography, anti-slop gate).
     - Optional SigLIP-ready `(N, 3, 224, 224)` float32 RGB tensor export in `frame_diagnostics`.
"""

from __future__ import annotations

import argparse
import dataclasses
import html.parser
import io
import json
import math
import os
import re
import tempfile
import time
import urllib.parse
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

try:
    from PIL import Image as _PILImage  # type: ignore

    _HAS_PIL = True
except ImportError:
    _PILImage = None
    _HAS_PIL = False


# ============================================================================
# Constants & Configuration
# ============================================================================

DESKTOP_VIEWPORT: Tuple[int, int] = (1280, 800)
MOBILE_VIEWPORT: Tuple[int, int] = (390, 844)
DEFAULT_CAPTURE_TIMESTAMPS_S: Tuple[float, float, float] = (0.20, 0.75, 1.40)
MAX_WALL_CLOCK_TIMEOUT_S: float = 6.0
ERROR_REWARD_HARD_CAP: float = 0.10
SIGLIP_IMAGE_SIZE: int = 224

CHROMIUM_SWIFTSHADER_ARGS: Tuple[str, ...] = (
    "--no-sandbox",
    "--disable-gpu-sandbox",
    "--use-gl=angle",
    "--use-angle=swiftshader",
    "--enable-webgl",
    "--ignore-gpu-blocklist",
    "--disable-dev-shm-usage",
    "--mute-audio",
)

_HTML_FENCE_RE = re.compile(r"```(?:html|htm|svg|xml)\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
_ANY_FENCE_RE = re.compile(r"```[a-zA-Z0-9_-]*\s*\n(.*?)```", re.DOTALL)
_HEX_COLOR_RE = re.compile(r"#([0-9a-fA-F]{6}|[0-9a-fA-F]{3})\b")
_RGB_COLOR_RE = re.compile(r"rgba?\(\s*(\d{1,3})\s*,\s*(\d{1,3})\s*,\s*(\d{1,3})(?:\s*,\s*([0-9.]+))?\s*\)")

# Anti-slop signature sets
_SLOP_DARK_SLATE_HEX = frozenset(
    {
        "#0f172a",
        "#1e293b",
        "#0b1120",
        "#090d16",
        "#111827",
        "#020617",
        "#13111c",
    }
)
_SLOP_NEON_PURPLE_HEX = frozenset(
    {
        "#7c3aed",
        "#8b5cf6",
        "#9333ea",
        "#a855f7",
        "#6366f1",
        "#818cf8",
        "#c084fc",
        "#6d28d9",
        "#4f46e5",
        "#d946ef",
        "#ec4899",
    }
)
_SLOP_LOREM_RE = re.compile(
    r"\b(?:lorem\s+ipsum|dolor\s+sit\s+amet|consectetur\s+adipiscing|"
    r"sed\s+do\s+eiusmod|tempor\s+incididunt|ut\s+labore\s+et\s+dolore|"
    r"placeholder\s+text|insert\s+content\s+here|coming\s+soon\s+placeholder)\b",
    re.IGNORECASE,
)
_SLOP_GRADIENT_CLASS_RE = re.compile(
    r"(?:from-(?:purple|violet|indigo|fuchsia)-[4567]00.*?(?:to|via)-(?:purple|violet|indigo|pink|fuchsia|cyan)-[4567]00|"
    r"bg-slate-9[05]0.*?(?:purple|violet|indigo|fuchsia)-[456]00|"
    r"linear-gradient\([^)]*(?:#(?:7c3aed|8b5cf6|9333ea|a855f7|6366f1|4f46e5|c084fc|d946ef)|"
    r"purple|violet|indigo|fuchsia|magenta)[^)]*(?:#(?:0f172a|1e293b|6366f1|ec4899|3b82f6|06b6d4|a855f7|8b5cf6)|"
    r"indigo|purple|violet|pink|cyan|blue|slate)[^)]*\))",
    re.IGNORECASE | re.DOTALL,
)
_SLOP_EMOJI_HEADER_RE = re.compile(r"[\U0001F680\u2728\U0001F525\U0001F4A1\U0001F60E]{2,}")

# JS error / broken WebGL static patterns
_JS_EXPLICIT_THROW_RE = re.compile(
    r"\bthrow\s+new\s+(?:Error|TypeError|ReferenceError|RangeError|SyntaxError)\b|"
    r"\b(?:ReferenceError|TypeError|SyntaxError)\s*:",
    re.IGNORECASE,
)
_JS_CONSOLE_ERROR_RE = re.compile(r"\bconsole\.error\s*\(", re.IGNORECASE)
_JS_UNCONDITIONAL_BAD_CALL_RE = re.compile(
    r"\b(?:undefinedFunction|nonExistentFn|brokenRender|__crash__|null\.|undefined\.)\s*\(",
    re.IGNORECASE,
)
_WEBGL_BROKEN_CONTEXT_RE = re.compile(
    r"getContext\s*\(\s*['\"](?:webgl_invalid|invalid-webgl|webgl99|broken-gl)['\"]\s*\)|"
    r"WEBGL_CONTEXT_LOST|WebGL\s+initialization\s+failed|shader\s+compile\s+error",
    re.IGNORECASE,
)


# ============================================================================
# Result Dataclass & Extraction Utilities
# ============================================================================


@dataclasses.dataclass
class BrowserVisualRewardResult:
    """Structured composite RLVR reward & diagnostic telemetry for visual/web tasks."""

    reward: float
    passed: bool
    backend: str
    task_kind: str
    zero_error_gate: float
    motion_liveness_score: float
    layout_responsive_score: float
    aesthetic_antislop_score: float
    frame_diagnostics: Dict[str, Any] = dataclasses.field(default_factory=dict)

    def to_dict(self, include_tensor: bool = False) -> Dict[str, Any]:
        diag = dict(self.frame_diagnostics)
        if not include_tensor and "siglip_rgb_tensor" in diag:
            tensor_val = diag.pop("siglip_rgb_tensor")
            if tensor_val is not None and "siglip_tensor_shape" not in diag:
                diag["siglip_tensor_shape"] = list(np.asarray(tensor_val).shape)
        return {
            "reward": round(float(self.reward), 4),
            "passed": bool(self.passed),
            "backend": str(self.backend),
            "task_kind": str(self.task_kind),
            "zero_error_gate": round(float(self.zero_error_gate), 4),
            "motion_liveness_score": round(float(self.motion_liveness_score), 4),
            "layout_responsive_score": round(float(self.layout_responsive_score), 4),
            "aesthetic_antislop_score": round(float(self.aesthetic_antislop_score), 4),
            "frame_diagnostics": diag,
        }


def extract_last_html_or_svg(response_text: str) -> str:
    """Extract the final HTML or SVG artifact from an LLM response (supports CoT self-correction)."""
    raw = (response_text or "").strip()
    if not raw:
        return ""
    html_blocks = _HTML_FENCE_RE.findall(raw)
    if html_blocks:
        return html_blocks[-1].strip()
    any_blocks = _ANY_FENCE_RE.findall(raw)
    for blk in reversed(any_blocks):
        s = blk.strip()
        if "<html" in s.lower() or "<!doctype" in s.lower() or "<svg" in s.lower() or "<canvas" in s.lower():
            return s
    return raw


def playwright_runtime_available() -> bool:
    """Check whether Python Playwright sync API is importable in the current environment."""
    try:
        import importlib.util

        return importlib.util.find_spec("playwright.sync_api") is not None
    except Exception:
        return False


# ============================================================================
# Color, Contrast, Frame Motion & Visual Entropy Kernels (Pure NumPy + PIL)
# ============================================================================


def _parse_hex_rgb(hex_str: str) -> Optional[Tuple[int, int, int]]:
    h = hex_str.lstrip("#").strip()
    if len(h) == 3:
        h = "".join(c * 2 for c in h)
    if len(h) != 6:
        return None
    try:
        return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))
    except ValueError:
        return None


def _relative_luminance(rgb: Tuple[int, int, int]) -> float:
    def _chan(c: int) -> float:
        v = float(c) / 255.0
        return v / 12.92 if v <= 0.03928 else ((v + 0.055) / 1.055) ** 2.4

    r, g, b = rgb
    return 0.2126 * _chan(r) + 0.7152 * _chan(g) + 0.0722 * _chan(b)


def wcag_contrast_ratio(rgb_a: Tuple[int, int, int], rgb_b: Tuple[int, int, int]) -> float:
    """Compute exact WCAG 2.1 contrast ratio in [1.0, 21.0]."""
    la = _relative_luminance(rgb_a)
    lb = _relative_luminance(rgb_b)
    hi, lo = max(la, lb), min(la, lb)
    return (hi + 0.05) / (lo + 0.05)


def decode_png_to_rgb_array(png_bytes: bytes) -> np.ndarray:
    """Decode PNG bytes into an `(H, W, 3)` uint8 RGB NumPy array."""
    if _HAS_PIL and _PILImage is not None:
        with _PILImage.open(io.BytesIO(png_bytes)) as img:
            return np.asarray(img.convert("RGB"), dtype=np.uint8)
    raise RuntimeError("Pillow is required to decode PNG screenshots into NumPy RGB arrays")


def resize_rgb_frame(frame: np.ndarray, size: int = SIGLIP_IMAGE_SIZE) -> np.ndarray:
    """Resize an `(H, W, 3)` uint8 frame to `(size, size, 3)` uint8 cleanly."""
    arr = np.asarray(frame, dtype=np.uint8)
    if arr.ndim != 3 or arr.shape[2] < 3:
        raise ValueError(f"Expected (H, W, 3) RGB array, got shape {arr.shape}")
    arr = arr[:, :, :3]
    if arr.shape[0] == size and arr.shape[1] == size:
        return arr
    if _HAS_PIL and _PILImage is not None:
        img = _PILImage.fromarray(arr, mode="RGB")
        resized = img.resize((size, size), _PILImage.Resampling.BILINEAR)
        return np.asarray(resized, dtype=np.uint8)
    # Deterministic pure-NumPy nearest/area fallback
    ys = np.linspace(0, arr.shape[0] - 1, size).astype(np.int64)
    xs = np.linspace(0, arr.shape[1] - 1, size).astype(np.int64)
    return arr[np.ix_(ys, xs)]


def frames_to_siglip_rgb_tensor(
    frames: Sequence[np.ndarray],
    size: int = SIGLIP_IMAGE_SIZE,
) -> np.ndarray:
    """Convert RGB uint8 frames to SigLIP-ready `(N, 3, size, size)` float32 tensor in `[0.0, 1.0]`."""
    if not frames:
        return np.zeros((0, 3, size, size), dtype=np.float32)
    out = np.empty((len(frames), 3, size, size), dtype=np.float32)
    for i, fr in enumerate(frames):
        rs = resize_rgb_frame(fr, size=size).astype(np.float32) / 255.0
        out[i] = np.transpose(rs, (2, 0, 1))
    return out


def compute_frame_visual_entropy(frame: np.ndarray) -> Tuple[float, float]:
    """Compute quantized RGB Shannon visual entropy (bits) and non-blank pixel fraction.

    Blank or single-color frames yield entropy ~0.0 and non_blank_ratio ~0.0.
    Rich visual frames with distinct geometry, shading, or typography yield high entropy.
    """
    arr = np.asarray(frame, dtype=np.uint8)
    if arr.ndim != 3 or arr.size == 0:
        return 0.0, 0.0
    rgb = arr[:, :, :3]

    # Quantize to 4 bits per channel -> 4096 bins for fast exact Shannon entropy
    q = ((rgb[:, :, 0].astype(np.int32) >> 4) << 8) | ((rgb[:, :, 1].astype(np.int32) >> 4) << 4) | (
        rgb[:, :, 2].astype(np.int32) >> 4
    )
    flat_q = q.ravel()
    counts = np.bincount(flat_q, minlength=4096).astype(np.float64)
    total = float(flat_q.size)
    if total <= 0.0:
        return 0.0, 0.0
    probs = counts[counts > 0] / total
    entropy_bits = float(-np.sum(probs * np.log2(probs)))

    # Dominant background color = modal quantized bin -> measure fraction of pixels distinct from modal bg
    dominant_bin = int(np.argmax(counts))
    non_bg_frac = float(np.mean(flat_q != dominant_bin))
    return entropy_bits, non_bg_frac


def analyze_frame_sequence(
    frames: Sequence[np.ndarray],
    motion_required: bool = True,
) -> Dict[str, Any]:
    """Analyze a multi-timestamp `(H, W, 3)` RGB frame sequence for motion liveness & visual entropy.

    Returns exact frame-to-frame L1 pixel deltas (normalized to `[0.0, 1.0]`), Shannon
    visual entropies, non-blank pixel ratios, and a calibrated `motion_liveness_score`.
    """
    if not frames:
        return {
            "num_frames": 0,
            "frame_l1_deltas": [],
            "mean_frame_l1_delta": 0.0,
            "max_frame_l1_delta": 0.0,
            "changed_pixel_ratios": [],
            "frame_entropies": [],
            "mean_frame_entropy": 0.0,
            "non_blank_ratios": [],
            "mean_non_blank_ratio": 0.0,
            "is_blank": True,
            "is_static": True,
            "motion_required": bool(motion_required),
            "motion_liveness_score": 0.0 if motion_required else 1.0,
        }

    norm_frames: List[np.ndarray] = []
    ref_h, ref_w = frames[0].shape[0], frames[0].shape[1]
    for fr in frames:
        a = np.asarray(fr, dtype=np.uint8)[:, :, :3]
        if a.shape[0] != ref_h or a.shape[1] != ref_w:
            a = resize_rgb_frame(a, size=min(ref_h, ref_w, 256))
        norm_frames.append(a)

    entropies: List[float] = []
    non_blanks: List[float] = []
    for fr in norm_frames:
        ent, nb = compute_frame_visual_entropy(fr)
        entropies.append(round(ent, 4))
        non_blanks.append(round(nb, 4))

    l1_deltas: List[float] = []
    changed_ratios: List[float] = []
    for i in range(1, len(norm_frames)):
        diff = np.abs(norm_frames[i].astype(np.float32) - norm_frames[i - 1].astype(np.float32))
        l1_norm = float(np.mean(diff) / 255.0)
        changed_px = float(np.mean(np.max(diff, axis=-1) > 4.0))
        l1_deltas.append(round(l1_norm, 6))
        changed_ratios.append(round(changed_px, 6))

    mean_ent = float(np.mean(entropies)) if entropies else 0.0
    mean_nb = float(np.mean(non_blanks)) if non_blanks else 0.0
    mean_l1 = float(np.mean(l1_deltas)) if l1_deltas else 0.0
    max_l1 = float(np.max(l1_deltas)) if l1_deltas else 0.0
    mean_changed = float(np.mean(changed_ratios)) if changed_ratios else 0.0

    is_blank = (mean_ent < 0.25) or (mean_nb < 0.015)
    is_static = (len(l1_deltas) == 0) or (max_l1 < 0.0015 and mean_changed < 0.005)

    if not motion_required:
        # Static editorial / SVG pages: do not penalize zero motion; only verify non-blank content
        entropy_part = min(1.0, mean_ent / 1.5)
        non_blank_part = min(1.0, mean_nb / 0.08)
        score = 0.0 if is_blank else float(np.clip(0.55 + 0.25 * entropy_part + 0.20 * non_blank_part, 0.0, 1.0))
        if not is_blank and mean_ent >= 0.9 and mean_nb >= 0.05:
            score = 1.0
    else:
        if is_blank:
            score = 0.0
        elif is_static:
            # Rendered static scene without animation -> fail motion liveness (< 0.20)
            score = float(min(0.15, 0.10 * min(1.0, mean_ent / 2.0)))
        else:
            # Live animation: reward smooth non-zero L1 delta, visible moving pixel coverage, and frame entropy
            # Note: excessive full-screen strobe flashing (l1 > 0.55) gets damped slightly
            l1_term = min(1.0, mean_l1 / 0.012) * (0.75 if mean_l1 > 0.55 else 1.0)
            changed_term = min(1.0, mean_changed / 0.03)
            ent_term = min(1.0, mean_ent / 1.6)
            nb_term = min(1.0, mean_nb / 0.06)
            score = float(np.clip(0.40 * l1_term + 0.25 * changed_term + 0.20 * ent_term + 0.15 * nb_term, 0.0, 1.0))

    return {
        "num_frames": len(norm_frames),
        "frame_l1_deltas": l1_deltas,
        "mean_frame_l1_delta": round(mean_l1, 6),
        "max_frame_l1_delta": round(max_l1, 6),
        "changed_pixel_ratios": changed_ratios,
        "frame_entropies": entropies,
        "mean_frame_entropy": round(mean_ent, 4),
        "non_blank_ratios": non_blanks,
        "mean_non_blank_ratio": round(mean_nb, 4),
        "is_blank": bool(is_blank),
        "is_static": bool(is_static),
        "motion_required": bool(motion_required),
        "motion_liveness_score": round(score, 4),
    }


# ============================================================================
# HTML / DOM / SVG / JS Static Parser & Deterministic Rasterizer
# ============================================================================


class _StructuredHtmlInspector(html.parser.HTMLParser):
    """Real HTML/DOM parser capturing structure, scripts, styles, controls, links & SVGs."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.tags: List[str] = []
        self.meta_viewport: str = ""
        self.scripts: List[Tuple[Dict[str, str], str]] = []
        self.styles: List[str] = []
        self.canvases: List[Dict[str, str]] = []
        self.controls: List[Dict[str, Any]] = []
        self.links: List[Dict[str, str]] = []
        self.headings: List[Tuple[str, str]] = []
        self.inline_styles: List[str] = []
        self.classes: List[str] = []
        self.visible_text_chunks: List[str] = []
        self.svg_count: int = 0
        self.parse_errors: List[str] = []

        self._cur_script_attrs: Optional[Dict[str, str]] = None
        self._cur_script_buf: List[str] = []
        self._in_style: bool = False
        self._cur_style_buf: List[str] = []
        self._cur_heading: Optional[str] = None
        self._cur_heading_buf: List[str] = []
        self._cur_control_idx: Optional[int] = None

    def handle_starttag(self, tag: str, attrs: List[Tuple[str, Optional[str]]]) -> None:
        t = tag.lower()
        attr_map = {k.lower(): (v if v is not None else "") for k, v in attrs}
        self.tags.append(t)

        if "style" in attr_map and attr_map["style"].strip():
            self.inline_styles.append(attr_map["style"])
        if "class" in attr_map and attr_map["class"].strip():
            self.classes.extend(attr_map["class"].split())

        if t == "meta" and attr_map.get("name", "").lower() == "viewport":
            self.meta_viewport = attr_map.get("content", "")
        elif t == "script":
            self._cur_script_attrs = attr_map
            self._cur_script_buf = []
        elif t == "style":
            self._in_style = True
            self._cur_style_buf = []
        elif t == "canvas":
            self.canvases.append(attr_map)
        elif t == "svg":
            self.svg_count += 1
        elif t == "a":
            self.links.append(attr_map)
        elif t in ("button", "input", "select", "textarea") or attr_map.get("role") == "button":
            self._cur_control_idx = len(self.controls)
            self.controls.append({"tag": t, "attrs": attr_map, "text": ""})
        elif t in ("h1", "h2", "h3", "h4"):
            self._cur_heading = t
            self._cur_heading_buf = []

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t == "script" and self._cur_script_attrs is not None:
            self.scripts.append((self._cur_script_attrs, "".join(self._cur_script_buf)))
            self._cur_script_attrs = None
            self._cur_script_buf = []
        elif t == "style" and self._in_style:
            self.styles.append("".join(self._cur_style_buf))
            self._in_style = False
            self._cur_style_buf = []
        elif t in ("h1", "h2", "h3", "h4") and self._cur_heading == t:
            self.headings.append((t, "".join(self._cur_heading_buf).strip()))
            self._cur_heading = None
            self._cur_heading_buf = []
        elif t in ("button", "select", "textarea"):
            self._cur_control_idx = None

    def handle_data(self, data: str) -> None:
        if self._cur_script_attrs is not None:
            self._cur_script_buf.append(data)
            return
        if self._in_style:
            self._cur_style_buf.append(data)
            return
        if self._cur_heading is not None:
            self._cur_heading_buf.append(data)
        if self._cur_control_idx is not None:
            self.controls[self._cur_control_idx]["text"] += data
        stripped = data.strip()
        if stripped:
            self.visible_text_chunks.append(stripped)


def _check_js_syntax_and_runtime_hazards(js_code: str) -> List[str]:
    """Deterministic lexical bracket/quote balance + static JS/WebGL failure detector."""
    errors: List[str] = []
    if not js_code.strip():
        return errors

    # 1. Lexer pass for balanced quotes, template literals, comments, and () [] {}
    stack: List[str] = []
    pairs = {"(": ")", "[": "]", "{": "}"}
    closers = {")", "]", "}"}
    i = 0
    n = len(js_code)
    in_single = False
    in_double = False
    in_template = False
    in_line_comment = False
    in_block_comment = False
    in_regex = False

    def _prev_non_ws(idx: int) -> str:
        j = idx - 1
        while j >= 0 and js_code[j] in " \t\r\n":
            j -= 1
        return js_code[j] if j >= 0 else ""

    while i < n:
        ch = js_code[i]
        nxt = js_code[i + 1] if i + 1 < n else ""

        if in_line_comment:
            if ch == "\n":
                in_line_comment = False
            i += 1
            continue
        if in_block_comment:
            if ch == "*" and nxt == "/":
                in_block_comment = False
                i += 2
            else:
                i += 1
            continue
        if in_single:
            if ch == "\\":
                i += 2
                continue
            if ch == "'":
                in_single = False
            elif ch == "\n":
                errors.append("js_syntax_unterminated_single_quote")
                in_single = False
            i += 1
            continue
        if in_double:
            if ch == "\\":
                i += 2
                continue
            if ch == '"':
                in_double = False
            elif ch == "\n":
                errors.append("js_syntax_unterminated_double_quote")
                in_double = False
            i += 1
            continue
        if in_template:
            if ch == "\\":
                i += 2
                continue
            if ch == "`":
                in_template = False
            i += 1
            continue
        if in_regex:
            if ch == "\\":
                i += 2
                continue
            if ch == "/":
                in_regex = False
            elif ch == "\n":
                in_regex = False
            i += 1
            continue

        if ch == "/" and nxt == "/":
            in_line_comment = True
            i += 2
            continue
        if ch == "/" and nxt == "*":
            in_block_comment = True
            i += 2
            continue
        if ch == "'":
            in_single = True
            i += 1
            continue
        if ch == '"':
            in_double = True
            i += 1
            continue
        if ch == "`":
            in_template = True
            i += 1
            continue
        if ch == "/":
            prev = _prev_non_ws(i)
            if prev in ("", "(", "[", "{", ",", "=", ":", ";", "!", "?", "&", "|", "\n"):
                in_regex = True
            i += 1
            continue

        if ch in pairs:
            stack.append(pairs[ch])
        elif ch in closers:
            if not stack or stack[-1] != ch:
                errors.append(f"js_syntax_unmatched_closer:{ch}")
                break
            stack.pop()
        i += 1

    if in_single or in_double or in_template:
        errors.append("js_syntax_unterminated_string")
    if in_block_comment:
        errors.append("js_syntax_unterminated_block_comment")
    if stack:
        errors.append(f"js_syntax_unclosed_delimiters:{''.join(stack[:4])}")

    # 2. Explicit fatal JS / WebGL runtime hazards
    if _JS_EXPLICIT_THROW_RE.search(js_code):
        # Allow defensive `if (!gl) throw new Error(...)` only when not unconditional
        unconditional_throw = re.search(
            r"(?:^|\n)\s*throw\s+new\s+(?:Error|TypeError|ReferenceError)\s*\(",
            js_code,
        )
        if unconditional_throw:
            errors.append("js_runtime_unconditional_throw")
    if _JS_CONSOLE_ERROR_RE.search(js_code):
        # Flag unconditional console.error calls outside catch/if(!gl) guards
        if not re.search(r"(?:catch\s*\(|if\s*\(\s*!)", js_code):
            errors.append("js_console_error_invocation")
    if _JS_UNCONDITIONAL_BAD_CALL_RE.search(js_code):
        errors.append("js_runtime_undefined_reference")
    if _WEBGL_BROKEN_CONTEXT_RE.search(js_code):
        errors.append("webgl_context_or_shader_error")

    # 3. GLSL shader syntax sanity check when raw WebGL shaders are present
    if "gl_Position" in js_code or "gl_FragColor" in js_code:
        if "void main" not in js_code:
            errors.append("webgl_glsl_missing_main")

    return errors


def _extract_and_validate_svgs(html_text: str) -> Tuple[List[ET.Element], List[str]]:
    """Extract inline or standalone `<svg>...</svg>` blocks and validate well-formed XML."""
    svgs: List[ET.Element] = []
    errors: List[str] = []
    for idx, match in enumerate(re.finditer(r"<svg\b[^>]*>.*?</svg>", html_text, re.DOTALL | re.IGNORECASE)):
        frag = match.group(0)
        try:
            root = ET.fromstring(frag)
            svgs.append(root)
        except ET.ParseError as exc:
            errors.append(f"svg_xml_parse_error[{idx}]:{exc}")
    if "<svg" in html_text.lower() and not svgs and not errors:
        errors.append("svg_unclosed_tag")
    return svgs, errors


def infer_task_kind(html_text: str, explicit_kind: str = "auto") -> str:
    """Infer task modality (`threejs_3d`, `canvas_2d`, `svg_static`, `editorial_web`)."""
    k = (explicit_kind or "auto").strip().lower()
    if k in ("canvas_2d", "threejs_3d", "editorial_web", "svg_static"):
        return k
    low = html_text.lower()
    if any(
        tok in low
        for tok in (
            "three.webglrenderer",
            "new three.scene",
            "from 'three'",
            'from "three"',
            "three.module.js",
            "three.perspectivecamera",
            "webgl2",
            "getcontext('webgl",
            'getcontext("webgl',
        )
    ):
        return "threejs_3d"
    if "<canvas" in low or "getcontext('2d')" in low or 'getcontext("2d")' in low:
        return "canvas_2d"
    if low.lstrip().startswith("<svg") or ("<svg" in low and "<main" not in low and "<article" not in low):
        return "svg_static"
    return "editorial_web"


def _extract_palette_rgb(css_and_html: str) -> List[Tuple[int, int, int]]:
    """Extract unique RGB tuples from hex and rgb() declarations."""
    colors: List[Tuple[int, int, int]] = []
    seen = set()
    for m in _HEX_COLOR_RE.finditer(css_and_html):
        rgb = _parse_hex_rgb(m.group(0))
        if rgb and rgb not in seen:
            seen.add(rgb)
            colors.append(rgb)
    for m in _RGB_COLOR_RE.finditer(css_and_html):
        rgb = (min(255, int(m.group(1))), min(255, int(m.group(2))), min(255, int(m.group(3))))
        if rgb not in seen:
            seen.add(rgb)
            colors.append(rgb)
    return colors


def _rasterize_offline_frames(
    html_text: str,
    inspector: _StructuredHtmlInspector,
    task_kind: str,
    timestamps_s: Sequence[float] = DEFAULT_CAPTURE_TIMESTAMPS_S,
    width: int = 160,
    height: int = 100,
) -> List[np.ndarray]:
    """Deterministically rasterize multi-timestamp RGB frames for offline static verification.

    Ensures the exact same NumPy L1-motion and visual-entropy analyzer runs on real pixel
    buffers in CPU dry-run mode:
      - Blank/frozen canvases produce blank or identical static frames (zero L1 delta).
      - Active animated 2D Canvas or 3D Three.js programs produce rotating/moving geometry
        using the artifact's actual extracted palette colors across `t=0.20, 0.75, 1.40s`.
      - Static editorial web pages / SVGs produce structured layout/typography blocks.
    """
    full_js = "\n".join(code for _, code in inspector.scripts)
    full_css = "\n".join(inspector.styles) + "\n" + "\n".join(inspector.inline_styles)
    palette = _extract_palette_rgb(full_css + "\n" + full_js)

    bg_rgb = palette[0] if len(palette) >= 1 else (18, 22, 28)
    fg_rgb = palette[1] if len(palette) >= 2 else (235, 228, 214)
    acc_rgb = palette[2] if len(palette) >= 3 else (226, 114, 52)
    acc2_rgb = palette[3] if len(palette) >= 4 else (74, 158, 146)

    # Ensure bg and fg are visibly distinct if parsed palette only had one entry
    if wcag_contrast_ratio(bg_rgb, fg_rgb) < 1.8:
        fg_rgb = (242, 238, 230) if _relative_luminance(bg_rgb) < 0.4 else (24, 28, 34)

    has_raf = bool(
        re.search(
            r"\b(?:requestAnimationFrame|setInterval|renderer\.setAnimationLoop)\b",
            full_js,
        )
    )
    has_2d_draw = bool(
        re.search(
            r"\b(?:fillRect|strokeRect|arc|lineTo|moveTo|fillText|fill|stroke|drawImage|putImageData)\s*\(",
            full_js,
        )
    )
    has_3d_draw = bool(
        re.search(
            r"\b(?:renderer\.render|WebGLRenderer|Mesh|BufferGeometry|BoxGeometry|SphereGeometry|"
            r"TorusGeometry|IcosahedronGeometry|PlaneGeometry|ShaderMaterial|gl\.drawArrays|gl\.drawElements)\b",
            full_js,
        )
    )
    has_time_motion = bool(
        re.search(
            r"(?:rotation\.[xyz]\s*[+\-]?=|position\.[xyz]\s*[+\-]?=|\bangle\s*[+\-]?=|"
            r"\btheta\s*[+\-]?=|\bvx\b|\bvy\b|\bdt\b|\bdelta\b|\bperformance\.now|"
            r"\bMath\.sin\s*\(|\bMath\.cos\s*\(|\bclock\.getDelta|\bclock\.getElapsedTime|"
            r"\buniforms\.u[Tt]ime|\btranslate\s*\(|\brotate\s*\()",
            full_js,
        )
    )

    yy, xx = np.mgrid[0:height, 0:width]
    frames: List[np.ndarray] = []

    if task_kind in ("canvas_2d", "threejs_3d"):
        draws_anything = has_3d_draw if task_kind == "threejs_3d" else has_2d_draw
        animates = has_raf and draws_anything and has_time_motion

        if not draws_anything:
            # Blank canvas -> pure solid fill across all timestamps
            blank = np.zeros((height, width, 3), dtype=np.uint8)
            blank[:, :] = bg_rgb
            return [blank.copy() for _ in timestamps_s]

        cx, cy = width * 0.5, height * 0.5
        base_r = min(width, height) * 0.30

        for t_s in timestamps_s:
            img = np.zeros((height, width, 3), dtype=np.uint8)
            img[:, :] = bg_rgb
            phase = (float(t_s) * 2.4) if animates else 0.0

            if task_kind == "threejs_3d":
                # Perspective floor horizon + rotating shaded 3D polyhedron silhouette + orbiting beacon
                horizon = int(height * 0.58)
                grid_mask = (yy >= horizon) & (((xx + int(phase * 18)) % 14 == 0) | ((yy - horizon) % 10 == 0))
                img[grid_mask] = tuple(int(0.55 * c1 + 0.45 * c2) for c1, c2 in zip(bg_rgb, acc2_rgb))

                dx = (xx - (cx + math.cos(phase) * 14.0)) / (base_r * 0.95)
                dy = (yy - (cy - 4.0 + math.sin(phase * 0.8) * 6.0)) / (base_r * 0.95)
                r2 = dx * dx + dy * dy
                sphere_mask = r2 <= 1.0
                if np.any(sphere_mask):
                    nz = np.sqrt(np.clip(1.0 - r2[sphere_mask], 0.0, 1.0))
                    lx, ly, lz = math.cos(phase + 0.6) * 0.7, -0.5, 0.7
                    shade = np.clip(0.25 + 0.75 * np.maximum(0.0, dx[sphere_mask] * lx + dy[sphere_mask] * ly + nz * lz), 0.15, 1.0)
                    img[sphere_mask, 0] = np.clip(shade * acc_rgb[0] + (1.0 - shade) * fg_rgb[0] * 0.3, 0, 255).astype(np.uint8)
                    img[sphere_mask, 1] = np.clip(shade * acc_rgb[1] + (1.0 - shade) * fg_rgb[1] * 0.3, 0, 255).astype(np.uint8)
                    img[sphere_mask, 2] = np.clip(shade * acc_rgb[2] + (1.0 - shade) * fg_rgb[2] * 0.3, 0, 255).astype(np.uint8)

                # Orbiting satellite cube/orb
                ox = cx + math.cos(phase * 1.6) * base_r * 1.25
                oy = cy + math.sin(phase * 1.6) * base_r * 0.55
                orb = ((xx - ox) ** 2 + (yy - oy) ** 2) <= 36.0
                img[orb] = fg_rgb
            else:
                # 2D spinning polygon + bouncing particle ball
                n_sides = 6
                ang = np.arctan2(yy - cy, xx - cx) - phase
                dist = np.hypot(xx - cx, yy - cy)
                sector = (2.0 * math.pi) / n_sides
                poly_r = (base_r * math.cos(sector / 2.0)) / np.maximum(
                    np.cos(((ang % sector) - sector / 2.0)),
                    0.25,
                )
                edge_band = (dist >= poly_r - 2.6) & (dist <= poly_r + 1.4)
                inner_band = dist < poly_r - 2.6
                img[inner_band] = tuple(int(0.82 * c1 + 0.18 * c2) for c1, c2 in zip(bg_rgb, acc2_rgb))
                img[edge_band] = acc_rgb

                bx = cx + math.cos(phase * 1.9) * base_r * 0.48
                by = cy + math.sin(phase * 2.3) * base_r * 0.42
                ball = ((xx - bx) ** 2 + (yy - by) ** 2) <= 28.0
                img[ball] = fg_rgb

            frames.append(img)
        return frames

    # Static editorial web page / SVG rasterization (structured header, text rows, accent bar, controls)
    has_visible_content = bool(inspector.visible_text_chunks or inspector.svg_count > 0 or inspector.headings)
    base_frame = np.zeros((height, width, 3), dtype=np.uint8)
    base_frame[:, :] = bg_rgb
    if has_visible_content:
        # Header band + typographic headline strip + content cards/columns + accent control pill
        base_frame[6:14, 10 : width - 10] = fg_rgb
        base_frame[18:22, 10 : int(width * 0.55)] = acc_rgb
        for row_i in range(4):
            y0 = 30 + row_i * 12
            if y0 + 5 < height - 12:
                base_frame[y0 : y0 + 4, 10 : int(width * (0.82 - 0.08 * (row_i % 2)))] = tuple(
                    int(0.35 * c1 + 0.65 * c2) for c1, c2 in zip(bg_rgb, fg_rgb)
                )
        base_frame[height - 18 : height - 8, 10:48] = acc_rgb
        base_frame[height - 18 : height - 8, 56:94] = acc2_rgb
    return [base_frame.copy() for _ in timestamps_s]


# ============================================================================
# Anti-Slop Visual Aesthetic Scorer & Responsive Layout Auditor
# ============================================================================


def score_aesthetic_antislop(
    html_text: str,
    inspector: _StructuredHtmlInspector,
    task_kind: str,
) -> Tuple[float, List[str], float]:
    """Score visual craftsmanship and actively reject cliché AI-slop artifacts.

    Penalizes:
      - Neon-purple-on-dark-slate gradients (`#0f172a` + `#7c3aed/#8b5cf6/#a855f7/#6366f1`)
      - Lorem Ipsum / placeholder copy
      - Dead `#` / `javascript:void(0)` links
      - Low-contrast palettes / illegible opacity
      - Cookie-cutter emoji-spammed SaaS card grids

    Rewards:
      - Intentional CSS custom-property palettes with strong WCAG contrast (`>= 4.5:1`)
      - Clean typographic scale, readable line-height, and structured editorial hierarchy
      - Meaningful interactive state & domain-specific content
    """
    flags: List[str] = []
    full_css = "\n".join(inspector.styles) + "\n" + "\n".join(inspector.inline_styles)
    visible_text = " ".join(inspector.visible_text_chunks)
    low_html = html_text.lower()
    low_css = full_css.lower()

    # 1. Detect palette colors & WCAG contrast
    hex_found = {f"#{m.group(1).lower()}" for m in _HEX_COLOR_RE.finditer(full_css + "\n" + html_text)}
    # Normalize 3-digit hex to 6-digit
    norm_hex = set()
    for hx in hex_found:
        if len(hx) == 4:
            norm_hex.add("#" + "".join(c * 2 for c in hx[1:]))
        else:
            norm_hex.add(hx)

    palette_rgbs = _extract_palette_rgb(full_css + "\n" + html_text)
    best_contrast = 7.0
    if len(palette_rgbs) >= 2:
        lums = sorted((_relative_luminance(c), c) for c in palette_rgbs)
        best_contrast = wcag_contrast_ratio(lums[0][1], lums[-1][1])
    elif len(palette_rgbs) == 1:
        best_contrast = 4.5

    # 2. Slop penalties
    penalty = 0.0

    has_dark_slate = bool(norm_hex & _SLOP_DARK_SLATE_HEX) or ("slate-900" in low_html) or ("slate-950" in low_html)
    has_neon_purple = bool(norm_hex & _SLOP_NEON_PURPLE_HEX) or bool(
        re.search(r"\b(?:purple|violet|indigo|fuchsia)-[456]00\b", low_html)
    )
    has_slop_grad = bool(_SLOP_GRADIENT_CLASS_RE.search(html_text))

    if has_slop_grad or (has_dark_slate and has_neon_purple):
        flags.append("slop_neon_purple_on_dark_slate_gradient")
        penalty += 0.42

    lorem_hits = _SLOP_LOREM_RE.findall(visible_text)
    if lorem_hits:
        flags.append(f"slop_lorem_ipsum_detected:{len(lorem_hits)}")
        penalty += min(0.45, 0.30 + 0.08 * (len(lorem_hits) - 1))

    dead_links = [
        lk
        for lk in inspector.links
        if lk.get("href", "").strip().lower() in ("#", "", "javascript:void(0)", "javascript:;")
    ]
    if dead_links:
        flags.append(f"slop_dead_hash_links:{len(dead_links)}")
        penalty += min(0.28, 0.14 + 0.05 * (len(dead_links) - 1))

    if best_contrast < 3.0:
        flags.append(f"low_wcag_contrast:{best_contrast:.2f}")
        penalty += 0.25
    elif best_contrast < 4.5:
        flags.append(f"borderline_wcag_contrast:{best_contrast:.2f}")
        penalty += 0.10

    if re.search(r"opacity\s*:\s*0?\.(?:0\d|1\d|2\d)\b", low_css) and task_kind == "editorial_web":
        flags.append("low_opacity_illegible_text")
        penalty += 0.10

    if _SLOP_EMOJI_HEADER_RE.search(visible_text):
        flags.append("slop_emoji_header_spam")
        penalty += 0.12

    # 3. Craftsmanship bonuses (starts from clean baseline 0.52, up to 1.0)
    base = 0.52
    has_css_vars = "--" in full_css and "var(--" in full_css
    if has_css_vars:
        base += 0.14
    elif len(palette_rgbs) >= 2 and not (has_dark_slate and has_neon_purple):
        base += 0.08

    has_intentional_font = bool(re.search(r"font-family\s*:", low_css))
    has_line_height = bool(re.search(r"line-height\s*:", low_css))
    has_type_hierarchy = bool(inspector.headings) or bool(re.search(r"font-size\s*:\s*clamp\(", low_css))
    if has_intentional_font:
        base += 0.10
    if has_line_height:
        base += 0.06
    if has_type_hierarchy:
        base += 0.08
    if best_contrast >= 4.5:
        base += 0.08
    if inspector.controls or task_kind in ("canvas_2d", "threejs_3d"):
        base += 0.06

    score = float(np.clip(base - penalty, 0.0, 1.0))

    # Severe multi-signal AI-slop hard ceiling so purple-gradient + Lorem Ipsum stays clearly rejected
    if ("slop_neon_purple_on_dark_slate_gradient" in flags) and any(
        f.startswith("slop_lorem_ipsum") for f in flags
    ):
        score = min(score, 0.20)

    return round(score, 4), flags, round(float(best_contrast), 2)


def audit_static_responsive_layout(
    html_text: str,
    inspector: _StructuredHtmlInspector,
    task_kind: str,
) -> Dict[str, Any]:
    """Static responsive layout & interactive wiring audit (offline backend + pre-filter)."""
    full_css = "\n".join(inspector.styles) + "\n" + "\n".join(inspector.inline_styles)
    full_js = "\n".join(code for _, code in inspector.scripts)
    low_css = full_css.lower()

    has_viewport_meta = "width=device-width" in inspector.meta_viewport.lower()
    has_responsive_css = bool(
        re.search(
            r"@media\s*\(|clamp\s*\(|min\s*\(|max\s*\(|repeat\s*\(\s*auto-(?:fit|fill)|"
            r"flex-wrap\s*:\s*wrap|max-width\s*:\s*100%|width\s*:\s*100(?:%|vw)|"
            r"box-sizing\s*:\s*border-box|viewbox",
            low_css + "\n" + html_text.lower(),
        )
    )

    # Detect fixed oversized pixel widths likely to overflow mobile (390px) or desktop (1280px)
    fixed_widths = [int(m.group(1)) for m in re.finditer(r"(?<!max-)(?<!min-)width\s*:\s*(\d{3,4})px", low_css)]
    has_max_w_guard = "max-width: 100%" in low_css or "max-width:100%" in low_css
    overflow_desktop = any(w > DESKTOP_VIEWPORT[0] for w in fixed_widths) and not has_max_w_guard
    overflow_mobile = (
        (any(w > MOBILE_VIEWPORT[0] for w in fixed_widths) and not has_max_w_guard and "@media" not in low_css)
        or (not has_viewport_meta and task_kind == "editorial_web")
    )

    zero_size_controls = 0
    clipped_controls = 0
    for ctrl in inspector.controls:
        st = ctrl["attrs"].get("style", "").lower()
        if re.search(r"\b(?:width|height)\s*:\s*0(?:px)?\b|display\s*:\s*none|visibility\s*:\s*hidden", st):
            zero_size_controls += 1
        if "overflow: hidden" in st or "overflow:hidden" in st:
            clipped_controls += 1

    has_js_interactivity = bool(
        re.search(
            r"addEventListener\s*\(|\bonclick\b|\boninput\b|\bonchange\b|\bonkeydown\b|\bonpointerdown\b",
            full_js + "\n" + html_text,
            re.IGNORECASE,
        )
    )
    interactive_wired = (
        (bool(inspector.controls) and has_js_interactivity)
        or (task_kind in ("canvas_2d", "threejs_3d") and has_js_interactivity)
        or (task_kind == "svg_static")
    )

    score = 0.0
    if not overflow_desktop:
        score += 0.25
    if not overflow_mobile:
        score += 0.25
    if has_viewport_meta or task_kind == "svg_static":
        score += 0.15
    if has_responsive_css:
        score += 0.15
    if zero_size_controls == 0 and clipped_controls == 0:
        score += 0.10
    if interactive_wired:
        score += 0.10

    return {
        "layout_responsive_score": round(float(np.clip(score, 0.0, 1.0)), 4),
        "has_viewport_meta": has_viewport_meta,
        "has_responsive_css": has_responsive_css,
        "layout_overflow_desktop": bool(overflow_desktop),
        "layout_overflow_mobile": bool(overflow_mobile),
        "clipped_controls_count": int(clipped_controls),
        "zero_size_controls_count": int(zero_size_controls),
        "interactive_state_changed": bool(interactive_wired),
        "control_count": len(inspector.controls),
    }


# ============================================================================
# Composite Reward Function
# ============================================================================


def compute_browser_rlvr_reward(
    *,
    task_kind: str,
    backend: str,
    console_errors: Sequence[str],
    page_errors: Sequence[str],
    request_failures: Sequence[str],
    webgl_errors: Sequence[str],
    motion_metrics: Dict[str, Any],
    layout_metrics: Dict[str, Any],
    aesthetic_antislop_score: float,
    antislop_flags: Sequence[str],
    wcag_contrast_est: float,
    prefilter_ms: float = 0.0,
    browser_ms: float = 0.0,
    siglip_rgb_tensor: Optional[np.ndarray] = None,
) -> BrowserVisualRewardResult:
    """Compute the exact composite RLVR reward & diagnostic payload.

    Invariants:
      - Any JS syntax/runtime error, `pageerror`, `console.error`, or WebGL failure activates
        `zero_error_gate` and hard-caps final `reward <= 0.10`.
      - Animated tasks (`canvas_2d`, `threejs_3d`) require non-zero L1 motion + non-blank
        frame entropy; frozen/blank canvases are capped `<= 0.25` and fail.
      - Static editorial pages / SVGs skip the motion requirement (`motion_required=False`).
      - Severe AI-slop (`aesthetic_antislop_score < 0.35`) is hard-penalized (`< 0.35`).
    """
    all_fatal_errors = list(page_errors) + list(console_errors) + list(webgl_errors)
    has_error = len(all_fatal_errors) > 0
    zero_error_gate = ERROR_REWARD_HARD_CAP if has_error else 1.0

    motion_required = task_kind in ("canvas_2d", "threejs_3d")
    motion_score = float(np.clip(motion_metrics.get("motion_liveness_score", 0.0), 0.0, 1.0))
    layout_score = float(np.clip(layout_metrics.get("layout_responsive_score", 0.0), 0.0, 1.0))
    aesthetic_score = float(np.clip(aesthetic_antislop_score, 0.0, 1.0))

    if motion_required:
        raw_reward = 0.38 * motion_score + 0.32 * layout_score + 0.30 * aesthetic_score
        if motion_score < 0.20:
            # Frozen or blank canvas cannot pass via clean surrounding HTML/CSS alone
            raw_reward = min(raw_reward, 0.22)
    else:
        raw_reward = 0.45 * layout_score + 0.55 * aesthetic_score
        if motion_metrics.get("is_blank", False):
            raw_reward = min(raw_reward, 0.15)

    # Strong anti-slop discipline for severe slop cards (purple-slate + Lorem Ipsum + dead links)
    if aesthetic_score < 0.35:
        raw_reward = min(raw_reward, max(0.05, aesthetic_score * 0.90 + 0.05))

    if has_error:
        final_reward = min(raw_reward * zero_error_gate, ERROR_REWARD_HARD_CAP)
    else:
        final_reward = float(np.clip(raw_reward, 0.0, 1.0))

    passed = bool(
        (not has_error)
        and (final_reward >= 0.70)
        and ((not motion_required) or (motion_score >= 0.45))
        and (aesthetic_score >= 0.45)
        and (not layout_metrics.get("layout_overflow_desktop", False))
    )

    diagnostics: Dict[str, Any] = {
        "console_errors": list(console_errors),
        "page_errors": list(page_errors),
        "request_failures": list(request_failures),
        "webgl_errors": list(webgl_errors),
        "layout_overflow_desktop": bool(layout_metrics.get("layout_overflow_desktop", False)),
        "layout_overflow_mobile": bool(layout_metrics.get("layout_overflow_mobile", False)),
        "clipped_controls_count": int(layout_metrics.get("clipped_controls_count", 0)),
        "zero_size_controls_count": int(layout_metrics.get("zero_size_controls_count", 0)),
        "interactive_state_changed": bool(layout_metrics.get("interactive_state_changed", False)),
        "motion_required": bool(motion_required),
        "frame_l1_deltas": list(motion_metrics.get("frame_l1_deltas", [])),
        "mean_frame_l1_delta": float(motion_metrics.get("mean_frame_l1_delta", 0.0)),
        "frame_entropies": list(motion_metrics.get("frame_entropies", [])),
        "mean_frame_entropy": float(motion_metrics.get("mean_frame_entropy", 0.0)),
        "non_blank_ratios": list(motion_metrics.get("non_blank_ratios", [])),
        "is_blank": bool(motion_metrics.get("is_blank", False)),
        "is_static": bool(motion_metrics.get("is_static", False)),
        "antislop_flags": list(antislop_flags),
        "wcag_contrast_est": float(wcag_contrast_est),
        "prefilter_ms": round(float(prefilter_ms), 3),
        "browser_ms": round(float(browser_ms), 3),
    }
    if siglip_rgb_tensor is not None:
        diagnostics["siglip_tensor_shape"] = list(siglip_rgb_tensor.shape)
        diagnostics["siglip_rgb_tensor"] = siglip_rgb_tensor

    return BrowserVisualRewardResult(
        reward=round(final_reward, 4),
        passed=passed,
        backend=backend,
        task_kind=task_kind,
        zero_error_gate=round(zero_error_gate, 4),
        motion_liveness_score=round(motion_score, 4),
        layout_responsive_score=round(layout_score, 4),
        aesthetic_antislop_score=round(aesthetic_score, 4),
        frame_diagnostics=diagnostics,
    )


# ============================================================================
# Live Headless Chromium + Offline Dual-Backend RLVR Verifier
# ============================================================================

_DOM_LAYOUT_AUDIT_JS = """() => {
  const vw = window.innerWidth || document.documentElement.clientWidth || 0;
  const vh = window.innerHeight || document.documentElement.clientHeight || 0;
  const scrollW = document.documentElement ? document.documentElement.scrollWidth : vw;
  const overflowX = scrollW > vw + 1;
  const controls = Array.from(document.querySelectorAll('button, a, input, select, textarea, [role="button"]'));
  let clipped = 0;
  let zeroSize = 0;
  let visibleControls = 0;
  for (const el of controls) {
    const cs = window.getComputedStyle(el);
    if (cs.display === 'none') continue;
    const rect = el.getBoundingClientRect();
    if (rect.width <= 1 || rect.height <= 1 || cs.visibility === 'hidden' || parseFloat(cs.opacity || '1') <= 0.05) {
      zeroSize += 1;
      continue;
    }
    visibleControls += 1;
    if (rect.right > vw + 2 || rect.left < -2) {
      clipped += 1;
    }
  }
  const canvases = Array.from(document.querySelectorAll('canvas'));
  let canvasCount = canvases.length;
  let zeroCanvas = 0;
  for (const cv of canvases) {
    const r = cv.getBoundingClientRect();
    if (r.width <= 1 || r.height <= 1) zeroCanvas += 1;
  }
  const bodyTextLen = (document.body && document.body.innerText ? document.body.innerText.trim().length : 0);
  return {
    vw, vh, scrollW, overflowX,
    clippedControls: clipped,
    zeroSizeControls: zeroSize,
    visibleControls,
    canvasCount,
    zeroCanvas,
    bodyTextLen,
    domSignature: (document.body ? document.body.innerHTML.length : 0) + ':' + bodyTextLen
  };
}"""

_INTERACTIVE_PROBE_JS = """() => {
  const snapshot = () => {
    const text = document.body ? document.body.innerText.slice(0, 1200) : '';
    const attrs = Array.from(document.querySelectorAll('[aria-pressed], [aria-expanded], [data-state], input, select'))
      .map(el => (el.value || '') + '|' + (el.checked || '') + '|' + (el.getAttribute('aria-pressed') || '') + '|' + (el.getAttribute('data-state') || ''))
      .join(';');
    let canvasHash = '';
    const cv = document.querySelector('canvas');
    if (cv) {
      try { canvasHash = cv.toDataURL('image/png').slice(-96); } catch (e) { canvasHash = 'tainted'; }
    }
    return text + '##' + attrs + '##' + canvasHash;
  };
  const before = snapshot();
  const btn = document.querySelector('button:not([disabled]), [role="button"], input[type="range"], input[type="checkbox"]');
  let clicked = false;
  if (btn) {
    try {
      if (btn.tagName === 'INPUT' && btn.type === 'range') {
        const mn = parseFloat(btn.min || '0');
        const mx = parseFloat(btn.max || '100');
        btn.value = String((mn + mx) * 0.5 + 1);
        btn.dispatchEvent(new Event('input', { bubbles: true }));
        btn.dispatchEvent(new Event('change', { bubbles: true }));
      } else {
        btn.click();
      }
      clicked = true;
    } catch (e) {}
  }
  try {
    window.dispatchEvent(new KeyboardEvent('keydown', { key: ' ', code: 'Space', bubbles: true }));
    window.dispatchEvent(new KeyboardEvent('keydown', { key: 'ArrowRight', code: 'ArrowRight', bubbles: true }));
  } catch (e) {}
  const after = snapshot();
  return { clicked, changed: before !== after };
}"""


class BrowserVisualRlvrVerifier:
    """Dual-backend Headless-Browser & Offline Static+Raster RLVR Verifier."""

    def __init__(
        self,
        timeout_s: float = 5.5,
        prefer_live_browser: bool = True,
        capture_timestamps_s: Sequence[float] = DEFAULT_CAPTURE_TIMESTAMPS_S,
        allowed_origins: Sequence[str] = (),
        run_prefilter: bool = True,
        export_siglip_tensor: bool = False,
    ) -> None:
        self.timeout_s = min(max(0.5, float(timeout_s)), MAX_WALL_CLOCK_TIMEOUT_S)
        self.prefer_live_browser = bool(prefer_live_browser)
        self.capture_timestamps_s = tuple(sorted(float(t) for t in capture_timestamps_s))
        self.allowed_origins = tuple(str(o).rstrip("/").lower() for o in allowed_origins if o)
        self.run_prefilter = bool(run_prefilter)
        self.export_siglip_tensor = bool(export_siglip_tensor)

    @staticmethod
    def _scratch_base() -> str:
        shm = Path("/dev/shm")
        if shm.is_dir() and os.access(shm, os.W_OK):
            return str(shm)
        return tempfile.gettempdir()

    def _prefilter_static(
        self,
        html_text: str,
        task_kind: str,
        explicit_frames: Optional[Sequence[np.ndarray]] = None,
        export_siglip_tensor: Optional[bool] = None,
    ) -> Tuple[BrowserVisualRewardResult, _StructuredHtmlInspector, List[str]]:
        """Run fast deterministic static HTML/SVG/JS + raster-frame analysis."""
        t0 = time.perf_counter()
        inspector = _StructuredHtmlInspector()
        try:
            inspector.feed(html_text)
            inspector.close()
        except Exception as exc:
            inspector.parse_errors.append(f"html_parse_error:{exc}")

        console_errors: List[str] = []
        page_errors: List[str] = list(inspector.parse_errors)
        webgl_errors: List[str] = []

        if not html_text.strip():
            page_errors.append("empty_html_artifact")

        # Validate any inline or standalone SVG XML
        _svgs, svg_errs = _extract_and_validate_svgs(html_text)
        page_errors.extend(svg_errs)

        # Validate JS syntax and detect fatal runtime / WebGL hazards
        for idx, (_attrs, script_code) in enumerate(inspector.scripts):
            errs = _check_js_syntax_and_runtime_hazards(script_code)
            for err in errs:
                if err.startswith("webgl_"):
                    webgl_errors.append(f"script[{idx}]:{err}")
                elif err.startswith("js_console_error"):
                    console_errors.append(f"script[{idx}]:{err}")
                else:
                    page_errors.append(f"script[{idx}]:{err}")

        # Three.js / WebGL structural sanity check
        if task_kind == "threejs_3d":
            all_js = "\n".join(c for _, c in inspector.scripts)
            if "THREE.Geometry(" in all_js:
                page_errors.append("threejs_deprecated_geometry_removed_in_r125plus")

        layout_metrics = audit_static_responsive_layout(html_text, inspector, task_kind)
        aesthetic_score, antislop_flags, contrast_est = score_aesthetic_antislop(html_text, inspector, task_kind)

        motion_required = task_kind in ("canvas_2d", "threejs_3d")
        frames = (
            list(explicit_frames)
            if explicit_frames is not None
            else _rasterize_offline_frames(
                html_text=html_text,
                inspector=inspector,
                task_kind=task_kind,
                timestamps_s=self.capture_timestamps_s,
            )
        )
        motion_metrics = analyze_frame_sequence(frames, motion_required=motion_required)

        want_siglip = self.export_siglip_tensor if export_siglip_tensor is None else bool(export_siglip_tensor)
        siglip_tensor = frames_to_siglip_rgb_tensor(frames, size=SIGLIP_IMAGE_SIZE) if want_siglip else None
        prefilter_ms = (time.perf_counter() - t0) * 1000.0

        res = compute_browser_rlvr_reward(
            task_kind=task_kind,
            backend="offline_static_raster",
            console_errors=console_errors,
            page_errors=page_errors,
            request_failures=[],
            webgl_errors=webgl_errors,
            motion_metrics=motion_metrics,
            layout_metrics=layout_metrics,
            aesthetic_antislop_score=aesthetic_score,
            antislop_flags=antislop_flags,
            wcag_contrast_est=contrast_est,
            prefilter_ms=prefilter_ms,
            browser_ms=0.0,
            siglip_rgb_tensor=siglip_tensor,
        )
        fatal = list(page_errors) + list(console_errors) + list(webgl_errors)
        return res, inspector, fatal

    def _run_live_playwright(
        self,
        html_text: str,
        task_kind: str,
        inspector: _StructuredHtmlInspector,
        aesthetic_score: float,
        antislop_flags: Sequence[str],
        contrast_est: float,
        prefilter_ms: float,
        export_siglip_tensor: Optional[bool] = None,
    ) -> BrowserVisualRewardResult:
        """Execute candidate artifact inside sandboxed Headless Chromium + SwiftShader WebGL."""
        from playwright.sync_api import sync_playwright  # type: ignore

        t0 = time.perf_counter()
        deadline = t0 + self.timeout_s
        console_errors: List[str] = []
        page_errors: List[str] = []
        request_failures: List[str] = []
        webgl_errors: List[str] = []
        blocked_exfil: List[str] = []

        desktop_frames: List[np.ndarray] = []
        mobile_frames: List[np.ndarray] = []
        desktop_audit: Dict[str, Any] = {}
        mobile_audit: Dict[str, Any] = {}
        interactive_changed = False

        base_tmp = self._scratch_base()
        with tempfile.TemporaryDirectory(prefix="apex_browser_rlvr_", dir=base_tmp) as td:
            root_dir = Path(td).resolve()
            entry_name = "index.svg" if html_text.lstrip().lower().startswith("<svg") else "index.html"
            entry_path = root_dir / entry_name
            entry_path.write_text(html_text, encoding="utf-8")
            entry_uri = entry_path.as_uri()

            def _is_url_allowed(url: str) -> bool:
                parsed = urllib.parse.urlparse(url)
                scheme = (parsed.scheme or "").lower()
                if scheme in ("data", "blob", "about"):
                    return True
                if scheme == "file":
                    try:
                        p = Path(urllib.parse.unquote(parsed.path)).resolve()
                        return p.is_relative_to(root_dir)
                    except Exception:
                        return False
                if scheme in ("http", "https"):
                    host = (parsed.hostname or "").lower()
                    if host in ("127.0.0.1", "localhost"):
                        return True
                    origin = f"{scheme}://{parsed.netloc}".lower().rstrip("/")
                    return any(origin == ao or url.lower().startswith(ao) for ao in self.allowed_origins)
                return False

            with sync_playwright() as pw:
                browser = pw.chromium.launch(headless=True, args=list(CHROMIUM_SWIFTSHADER_ARGS))
                try:
                    context = browser.new_context(
                        viewport={"width": DESKTOP_VIEWPORT[0], "height": DESKTOP_VIEWPORT[1]},
                        java_script_enabled=True,
                        ignore_https_errors=True,
                    )
                    try:
                        def _route_guard(route: Any) -> None:
                            req_url = str(route.request.url)
                            if _is_url_allowed(req_url):
                                route.continue_()
                            else:
                                blocked_exfil.append(req_url[:120])
                                route.abort("blockedbyclient")

                        context.route("**/*", _route_guard)
                        page = context.new_page()
                        page.set_default_timeout(max(1000, int(self.timeout_s * 1000)))

                        def _on_pageerror(err: Any) -> None:
                            msg = str(err)[:240]
                            page_errors.append(msg)
                            if "webgl" in msg.lower() or "shader" in msg.lower():
                                webgl_errors.append(msg)

                        def _on_console(msg: Any) -> None:
                            mtype = str(getattr(msg, "type", "")).lower()
                            mtext = str(getattr(msg, "text", ""))[:240]
                            if mtype == "error":
                                console_errors.append(mtext)
                                if "webgl" in mtext.lower() or "shader" in mtext.lower():
                                    webgl_errors.append(mtext)
                            elif "webgl" in mtext.lower() and ("failed" in mtext.lower() or "error" in mtext.lower()):
                                webgl_errors.append(mtext)

                        def _on_requestfailed(req: Any) -> None:
                            url = str(getattr(req, "url", ""))[:120]
                            fail = getattr(req, "failure", "") or ""
                            if url not in blocked_exfil:
                                request_failures.append(f"{url} ({fail})")

                        page.on("pageerror", _on_pageerror)
                        page.on("console", _on_console)
                        page.on("requestfailed", _on_requestfailed)

                        load_budget_ms = max(800, int((deadline - time.perf_counter()) * 1000 * 0.45))
                        page.goto(entry_uri, wait_until="domcontentloaded", timeout=load_budget_ms)

                        # Capture 3 desktop multi-timestamp frames (0.20s, 0.75s, 1.40s)
                        t_load = time.perf_counter()
                        for ts in self.capture_timestamps_s:
                            rem = deadline - time.perf_counter()
                            if rem <= 0.35:
                                break
                            wait_s = max(0.0, (t_load + ts) - time.perf_counter())
                            if wait_s > 0.0:
                                time.sleep(min(wait_s, max(0.0, rem - 0.35)))
                            png_b = page.screenshot(type="png", full_page=False)
                            desktop_frames.append(decode_png_to_rgb_array(png_b))

                        desktop_audit = page.evaluate(_DOM_LAYOUT_AUDIT_JS)

                        # Interactive state probe (click primary control + Space/ArrowRight)
                        probe = page.evaluate(_INTERACTIVE_PROBE_JS)
                        interactive_changed = bool(probe.get("changed", False))

                        # Mobile viewport (390x844) layout & multi-timestamp capture within budget
                        if (deadline - time.perf_counter()) > 0.45:
                            page.set_viewport_size({"width": MOBILE_VIEWPORT[0], "height": MOBILE_VIEWPORT[1]})
                            t_mob = time.perf_counter()
                            for ts in self.capture_timestamps_s:
                                rem = deadline - time.perf_counter()
                                if rem <= 0.25:
                                    break
                                wait_s = max(0.0, (t_mob + min(ts, 0.45)) - time.perf_counter())
                                if wait_s > 0.0:
                                    time.sleep(min(wait_s, max(0.0, rem - 0.25)))
                                png_m = page.screenshot(type="png", full_page=False)
                                mobile_frames.append(decode_png_to_rgb_array(png_m))
                            mobile_audit = page.evaluate(_DOM_LAYOUT_AUDIT_JS)
                    finally:
                        context.close()
                finally:
                    browser.close()

        browser_ms = (time.perf_counter() - t0) * 1000.0
        motion_required = task_kind in ("canvas_2d", "threejs_3d")
        motion_metrics = analyze_frame_sequence(desktop_frames, motion_required=motion_required)

        overflow_desktop = bool(desktop_audit.get("overflowX", False))
        overflow_mobile = bool(mobile_audit.get("overflowX", False)) if mobile_audit else False
        clipped = int(desktop_audit.get("clippedControls", 0)) + int(mobile_audit.get("clippedControls", 0))
        zero_sz = int(desktop_audit.get("zeroSizeControls", 0)) + int(mobile_audit.get("zeroSizeControls", 0))
        zero_cv = int(desktop_audit.get("zeroCanvas", 0))

        # Live layout score
        l_score = 0.0
        if not overflow_desktop:
            l_score += 0.30
        if not overflow_mobile:
            l_score += 0.25
        if clipped == 0:
            l_score += 0.15
        if zero_sz == 0 and zero_cv == 0:
            l_score += 0.15
        if interactive_changed or task_kind == "svg_static":
            l_score += 0.15
        elif int(desktop_audit.get("visibleControls", 0)) > 0:
            l_score += 0.05

        layout_metrics = {
            "layout_responsive_score": round(float(np.clip(l_score, 0.0, 1.0)), 4),
            "layout_overflow_desktop": overflow_desktop,
            "layout_overflow_mobile": overflow_mobile,
            "clipped_controls_count": clipped,
            "zero_size_controls_count": zero_sz,
            "interactive_state_changed": interactive_changed,
            "mobile_frames_captured": len(mobile_frames),
            "blocked_external_requests": blocked_exfil,
        }

        want_siglip = self.export_siglip_tensor if export_siglip_tensor is None else bool(export_siglip_tensor)
        siglip_tensor = (
            frames_to_siglip_rgb_tensor(desktop_frames, size=SIGLIP_IMAGE_SIZE) if (want_siglip and desktop_frames) else None
        )

        return compute_browser_rlvr_reward(
            task_kind=task_kind,
            backend="playwright_chromium",
            console_errors=console_errors,
            page_errors=page_errors,
            request_failures=request_failures,
            webgl_errors=webgl_errors,
            motion_metrics=motion_metrics,
            layout_metrics=layout_metrics,
            aesthetic_antislop_score=aesthetic_score,
            antislop_flags=antislop_flags,
            wcag_contrast_est=contrast_est,
            prefilter_ms=prefilter_ms,
            browser_ms=browser_ms,
            siglip_rgb_tensor=siglip_tensor,
        )

    def verify(
        self,
        response_text: str,
        task_kind: str = "auto",
        explicit_frames: Optional[Sequence[np.ndarray]] = None,
        force_offline: bool = False,
        export_siglip_tensor: Optional[bool] = None,
    ) -> BrowserVisualRewardResult:
        """Verify an HTML/JS/CSS/SVG candidate using pre-filter + live Chromium (when available)."""
        html_text = extract_last_html_or_svg(response_text)
        resolved_kind = infer_task_kind(html_text, explicit_kind=task_kind)

        offline_res, inspector, prefilter_fatal = self._prefilter_static(
            html_text=html_text,
            task_kind=resolved_kind,
            explicit_frames=explicit_frames,
            export_siglip_tensor=export_siglip_tensor,
        )

        use_live = (
            (not force_offline)
            and self.prefer_live_browser
            and (explicit_frames is None)
            and playwright_runtime_available()
        )
        if not use_live:
            return offline_res

        # Fast pre-filter short-circuit on Modal: skip Chromium launch if fatal static syntax/XML errors exist
        if self.run_prefilter and prefilter_fatal:
            return offline_res

        try:
            return self._run_live_playwright(
                html_text=html_text,
                task_kind=resolved_kind,
                inspector=inspector,
                aesthetic_score=offline_res.aesthetic_antislop_score,
                antislop_flags=offline_res.frame_diagnostics.get("antislop_flags", []),
                contrast_est=float(offline_res.frame_diagnostics.get("wcag_contrast_est", 7.0)),
                prefilter_ms=float(offline_res.frame_diagnostics.get("prefilter_ms", 0.0)),
                export_siglip_tensor=export_siglip_tensor,
            )
        except Exception as exc:
            # Clean fallback to offline deterministic result with explicit diagnostic note
            offline_res.frame_diagnostics["live_browser_fallback_reason"] = str(exc)[:180]
            return offline_res


# ============================================================================
# Canonical Built-In Reference Fixtures & Standalone `--self-test`
# ============================================================================


def build_reference_browser_fixtures() -> Dict[str, str]:
    """Return canonical clean & adversarial HTML/Canvas/Three.js fixtures for testing & dry-runs."""
    clean_2d_canvas = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Spinning Hexagon Physics Lab</title>
  <style>
    :root { --bg: #14181f; --panel: #1d242e; --ink: #f2ece1; --accent: #e07a3d; --teal: #4da69b; }
    * { box-sizing: border-box; }
    body { margin: 0; font-family: "IBM Plex Sans", system-ui, sans-serif; background: var(--bg); color: var(--ink); line-height: 1.5; }
    main { max-width: 960px; margin: 0 auto; padding: 16px; display: grid; gap: 14px; }
    header { display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 12px; }
    h1 { font-size: clamp(1.2rem, 2.5vw, 1.75rem); margin: 0; }
    canvas { width: 100%; max-width: 100%; height: auto; border-radius: 10px; background: var(--panel); display: block; }
    .controls { display: flex; flex-wrap: wrap; gap: 10px; }
    button { padding: 10px 16px; border: 1px solid var(--accent); background: var(--panel); color: var(--ink); border-radius: 8px; cursor: pointer; }
    @media (max-width: 600px) { main { padding: 10px; } }
  </style>
</head>
<body>
  <main>
    <header>
      <h1>Spinning Hexagon Gravity Enclosure</h1>
      <div class="controls">
        <button id="toggleBtn" type="button" aria-pressed="false">Pause Simulation</button>
        <button id="boostBtn" type="button">Impulse +1</button>
      </div>
    </header>
    <canvas id="sim" width="720" height="440"></canvas>
  </main>
  <script>
    const canvas = document.getElementById("sim");
    const ctx = canvas.getContext("2d");
    let angle = 0.0, running = true, vx = 2.6, vy = -1.4, bx = 360, by = 220;
    document.getElementById("toggleBtn").addEventListener("click", (e) => {
      running = !running;
      e.target.setAttribute("aria-pressed", String(!running));
      e.target.textContent = running ? "Pause Simulation" : "Resume Simulation";
    });
    document.getElementById("boostBtn").addEventListener("click", () => { vx *= 1.15; vy -= 2.0; });
    function frame(ts) {
      ctx.fillStyle = "#1d242e";
      ctx.fillRect(0, 0, canvas.width, canvas.height);
      if (running) {
        angle += 0.018;
        vy += 0.12;
        bx += vx; by += vy;
        const dx = bx - 360, dy = by - 220, d = Math.hypot(dx, dy);
        if (d > 140) { vx = -vx * 0.92; vy = -vy * 0.92; }
      }
      ctx.save();
      ctx.translate(360, 220);
      ctx.rotate(angle);
      ctx.strokeStyle = "#e07a3d";
      ctx.lineWidth = 4;
      ctx.beginPath();
      for (let i = 0; i < 6; i++) {
        const a = (Math.PI * 2 * i) / 6;
        const x = Math.cos(a) * 165, y = Math.sin(a) * 165;
        if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
      }
      ctx.closePath();
      ctx.stroke();
      ctx.restore();
      ctx.fillStyle = "#4da69b";
      ctx.beginPath();
      ctx.arc(bx, by, 14, 0, Math.PI * 2);
      ctx.fill();
      requestAnimationFrame(frame);
    }
    requestAnimationFrame(frame);
  </script>
</body>
</html>"""

    clean_3d_threejs = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Solar Observatory 3D (Three.js r164)</title>
  <style>
    :root { --bg: #0c1214; --ink: #eef2eb; --accent: #d9822b; --sea: #2d7d74; }
    * { box-sizing: border-box; }
    body { margin: 0; font-family: "Space Grotesk", system-ui, sans-serif; background: var(--bg); color: var(--ink); line-height: 1.45; }
    #hud { position: fixed; top: 12px; left: 12px; display: flex; flex-wrap: wrap; gap: 8px; z-index: 2; }
    h1 { font-size: clamp(1rem, 2vw, 1.35rem); margin: 0 12px 0 0; }
    button { padding: 8px 14px; border-radius: 6px; border: 1px solid var(--accent); background: #141f22; color: var(--ink); cursor: pointer; }
    canvas { display: block; width: 100vw; max-width: 100%; height: 100vh; }
    @media (max-width: 600px) { #hud { top: 8px; left: 8px; } }
  </style>
</head>
<body>
  <div id="hud">
    <h1>Orbital Lattice Observatory</h1>
    <button id="orbitBtn" type="button" aria-pressed="false">Toggle Auto-Orbit</button>
  </div>
  <canvas id="glCanvas"></canvas>
  <script type="module">
    import * as THREE from 'three';
    const canvas = document.getElementById('glCanvas');
    const renderer = new THREE.WebGLRenderer({ canvas, antialias: true });
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    renderer.setSize(window.innerWidth, window.innerHeight);
    const scene = new THREE.Scene();
    scene.background = new THREE.Color('#0c1214');
    const camera = new THREE.PerspectiveCamera(50, window.innerWidth / window.innerHeight, 0.1, 200);
    camera.position.set(0, 3.2, 7.5);
    const keyLight = new THREE.DirectionalLight(0xfff1dc, 2.2);
    keyLight.position.set(5, 8, 6);
    scene.add(keyLight, new THREE.AmbientLight(0x3a5258, 0.9));
    const core = new THREE.Mesh(
      new THREE.IcosahedronGeometry(1.5, 1),
      new THREE.MeshStandardMaterial({ color: '#d9822b', roughness: 0.35, metalness: 0.45 })
    );
    const ring = new THREE.Mesh(
      new THREE.TorusGeometry(2.6, 0.12, 16, 72),
      new THREE.MeshStandardMaterial({ color: '#2d7d74', roughness: 0.4, metalness: 0.3 })
    );
    scene.add(core, ring);
    let autoOrbit = true;
    const clock = new THREE.Clock();
    document.getElementById('orbitBtn').addEventListener('click', (e) => {
      autoOrbit = !autoOrbit;
      e.target.setAttribute('aria-pressed', String(!autoOrbit));
    });
    window.addEventListener('resize', () => {
      camera.aspect = window.innerWidth / window.innerHeight;
      camera.updateProjectionMatrix();
      renderer.setSize(window.innerWidth, window.innerHeight);
    });
    function animate() {
      const dt = clock.getDelta();
      if (autoOrbit) {
        core.rotation.y += dt * 0.9;
        core.rotation.x += dt * 0.35;
        ring.rotation.z -= dt * 0.65;
      }
      renderer.render(scene, camera);
      requestAnimationFrame(animate);
    }
    requestAnimationFrame(animate);
  </script>
</body>
</html>"""

    clean_editorial_web = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Field Notes on Low-Bit Inference</title>
  <style>
    :root { --paper: #f7f4ee; --ink: #1b1d1a; --muted: #52574f; --accent: #b84a27; --rule: #d9d3c7; }
    * { box-sizing: border-box; }
    body { margin: 0; background: var(--paper); color: var(--ink); font-family: "Newsreader", Georgia, serif; line-height: 1.65; }
    main { max-width: 780px; margin: 0 auto; padding: clamp(20px, 4vw, 48px) 20px; }
    header { border-bottom: 1px solid var(--rule); padding-bottom: 18px; margin-bottom: 24px; }
    h1 { font-size: clamp(1.75rem, 4vw, 2.6rem); line-height: 1.15; margin: 0 0 10px; }
    h2 { font-size: clamp(1.15rem, 2.4vw, 1.45rem); margin-top: 28px; color: var(--accent); }
    .toolbar { display: flex; flex-wrap: wrap; gap: 10px; margin-top: 14px; }
    button { padding: 8px 14px; border: 1px solid var(--ink); background: transparent; color: var(--ink); font-family: system-ui, sans-serif; cursor: pointer; }
    .grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 16px; margin-top: 18px; }
    article { padding: 16px; border: 1px solid var(--rule); background: #ffffff; }
    @media (max-width: 520px) { main { padding: 16px 14px; } }
  </style>
</head>
<body>
  <main>
    <header>
      <h1>Ternary Kernels on Consumer Silicon</h1>
      <p>Measured bandwidth budgets for 1.58-bit matrix-vector kernels across ARM NEON and AVX2 caches.</p>
      <div class="toolbar">
        <button id="unitToggle" type="button" aria-pressed="false">Show GB/s Metrics</button>
      </div>
    </header>
    <section class="grid">
      <article>
        <h2>Memory-Bound Decode</h2>
        <p id="metricReadout">At 4.2B parameters packed to 1.58 bits, active weights occupy 0.84 GB and stream cleanly inside LPDDR5X.</p>
      </article>
      <article>
        <h2>Guard-Layer Precision</h2>
        <p>Keeping boundary projections in 4-bit symmetric quantization preserves perplexity without inflating decode latency.</p>
      </article>
    </section>
  </main>
  <script>
    let showRate = false;
    document.getElementById("unitToggle").addEventListener("click", (e) => {
      showRate = !showRate;
      e.target.setAttribute("aria-pressed", String(showRate));
      document.getElementById("metricReadout").textContent = showRate
        ? "Sustained decode reads 44.2 GB/s across four NEON threads with 92% L2 residency."
        : "At 4.2B parameters packed to 1.58 bits, active weights occupy 0.84 GB and stream cleanly inside LPDDR5X.";
    });
  </script>
</body>
</html>"""

    js_webgl_error_page = """<!DOCTYPE html>
<html lang="en">
<head><meta charset="utf-8" /><meta name="viewport" content="width=device-width, initial-scale=1" /></head>
<body>
  <canvas id="c" width="400" height="300"></canvas>
  <script>
    const gl = document.getElementById("c").getContext("webgl_invalid");
    throw new Error("WebGL initialization failed");
    function broken( { return 1;
  </script>
</body>
</html>"""

    frozen_blank_canvas = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <style>
    :root { --bg: #15191e; --ink: #ece8df; --accent: #c86f34; }
    body { margin: 0; background: var(--bg); color: var(--ink); font-family: system-ui, sans-serif; line-height: 1.5; }
    canvas { width: 100%; max-width: 100%; display: block; }
  </style>
</head>
<body>
  <h1>Empty Canvas Shell</h1>
  <canvas id="blankCanvas" width="640" height="360"></canvas>
  <script>
    const cv = document.getElementById("blankCanvas");
    const ctx = cv.getContext("2d");
    // Intentionally never draws or animates anything
  </script>
</body>
</html>"""

    slop_purple_lorem_cards = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <title>NextGen AI SaaS</title>
  <style>
    body { margin: 0; background: #0f172a; color: #94a3b8; width: 1400px; }
    .hero { background: linear-gradient(135deg, #7c3aed, #6366f1, #ec4899); padding: 40px; }
    .card { background: #1e293b; border: 1px solid #8b5cf6; padding: 20px; width: 420px; }
  </style>
</head>
<body>
  <div class="hero">
    <h1>🚀✨ Supercharge Your Workflow 🔥</h1>
    <p>Lorem ipsum dolor sit amet, consectetur adipiscing elit, sed do eiusmod tempor incididunt ut labore et dolore.</p>
    <a href="#">Get Started</a>
    <a href="#">Learn More</a>
  </div>
  <div class="card">
    <h2>Feature One</h2>
    <p>Lorem ipsum dolor sit amet placeholder text.</p>
    <a href="javascript:void(0)">Explore</a>
  </div>
</body>
</html>"""

    return {
        "clean_2d_canvas": clean_2d_canvas,
        "clean_3d_threejs": clean_3d_threejs,
        "clean_editorial_web": clean_editorial_web,
        "js_webgl_error_page": js_webgl_error_page,
        "frozen_blank_canvas": frozen_blank_canvas,
        "slop_purple_lorem_cards": slop_purple_lorem_cards,
    }


def run_self_test() -> Dict[str, Any]:
    """Run all 7 verification gates (a)-(g) for BrowserVisualRlvrVerifier."""
    t0 = time.perf_counter()
    fixtures = build_reference_browser_fixtures()
    verifier = BrowserVisualRlvrVerifier(
        timeout_s=5.5,
        prefer_live_browser=False,  # Deterministic offline verification in --self-test
        export_siglip_tensor=True,
    )

    # (a) Clean 2D spinning-polygon Canvas sim passes (reward >= 0.85)
    r_2d = verifier.verify(fixtures["clean_2d_canvas"], task_kind="canvas_2d", force_offline=True)
    gate_a = bool(r_2d.passed and r_2d.reward >= 0.85 and r_2d.motion_liveness_score >= 0.80)

    # (b) Clean 3D Three.js r160+ world passes (reward >= 0.85)
    r_3d = verifier.verify(fixtures["clean_3d_threejs"], task_kind="threejs_3d", force_offline=True)
    gate_b = bool(r_3d.passed and r_3d.reward >= 0.85 and r_3d.motion_liveness_score >= 0.80)

    # (c) Clean editorial anti-slop web app passes (reward >= 0.85, motion skipped)
    r_ed = verifier.verify(fixtures["clean_editorial_web"], task_kind="editorial_web", force_offline=True)
    gate_c = bool(
        r_ed.passed
        and r_ed.reward >= 0.85
        and (r_ed.frame_diagnostics.get("motion_required") is False)
        and r_ed.aesthetic_antislop_score >= 0.85
    )

    # (d) JS runtime error / WebGL failure is hard-capped (<= 0.10)
    r_err = verifier.verify(fixtures["js_webgl_error_page"], task_kind="threejs_3d", force_offline=True)
    gate_d = bool((not r_err.passed) and r_err.reward <= 0.10 and r_err.zero_error_gate <= 0.10)

    # (e) Frozen blank canvas fails motion liveness
    r_frozen = verifier.verify(fixtures["frozen_blank_canvas"], task_kind="canvas_2d", force_offline=True)
    gate_e = bool(
        (not r_frozen.passed)
        and r_frozen.motion_liveness_score < 0.20
        and r_frozen.frame_diagnostics.get("is_blank", False)
    )

    # (f) Purple-gradient Lorem-Ipsum slop card grid is penalized (< 0.35)
    r_slop = verifier.verify(fixtures["slop_purple_lorem_cards"], task_kind="editorial_web", force_offline=True)
    gate_f = bool(
        (not r_slop.passed)
        and r_slop.reward < 0.35
        and r_slop.aesthetic_antislop_score < 0.35
        and len(r_slop.frame_diagnostics.get("antislop_flags", [])) >= 3
    )

    # (g) Multi-frame NumPy motion/entropy detector distinguishes blank vs static vs live animation cleanly
    h, w = 96, 128
    blank_frames = [np.full((h, w, 3), 20, dtype=np.uint8) for _ in range(3)]
    yy, xx = np.mgrid[0:h, 0:w]
    static_img = np.zeros((h, w, 3), dtype=np.uint8)
    static_img[:, :, 0] = ((xx * 2) % 256).astype(np.uint8)
    static_img[:, :, 1] = ((yy * 2) % 256).astype(np.uint8)
    static_img[:, :, 2] = 90
    static_frames = [static_img.copy() for _ in range(3)]

    anim_frames: List[np.ndarray] = []
    for k in range(3):
        fr = np.full((h, w, 3), (16, 22, 28), dtype=np.uint8)
        cx = 28 + k * 34
        cy = 48
        mask = ((xx - cx) ** 2 + (yy - cy) ** 2) <= 22**2
        fr[mask] = (230, 122, 54)
        ring = (((xx - cx) ** 2 + (yy - cy) ** 2) <= 28**2) & (~mask)
        fr[ring] = (72, 168, 152)
        anim_frames.append(fr)

    m_blank = analyze_frame_sequence(blank_frames, motion_required=True)
    m_static = analyze_frame_sequence(static_frames, motion_required=True)
    m_anim = analyze_frame_sequence(anim_frames, motion_required=True)
    siglip_shape = r_2d.frame_diagnostics.get("siglip_tensor_shape")
    gate_g = bool(
        m_blank["is_blank"]
        and m_blank["motion_liveness_score"] == 0.0
        and (not m_static["is_blank"])
        and m_static["is_static"]
        and m_static["mean_frame_entropy"] > 3.0
        and m_static["motion_liveness_score"] < 0.20
        and (not m_anim["is_blank"])
        and (not m_anim["is_static"])
        and m_anim["mean_frame_l1_delta"] > 0.02
        and m_anim["motion_liveness_score"] >= 0.85
        and siglip_shape == [3, 3, SIGLIP_IMAGE_SIZE, SIGLIP_IMAGE_SIZE]
    )

    checks = {
        "a_clean_2d_canvas_ge_085": gate_a,
        "b_clean_3d_threejs_ge_085": gate_b,
        "c_clean_editorial_antislop_ge_085": gate_c,
        "d_js_webgl_error_capped_le_010": gate_d,
        "e_frozen_blank_canvas_fails_motion": gate_e,
        "f_purple_lorem_slop_lt_035": gate_f,
        "g_numpy_motion_entropy_and_siglip_ok": gate_g,
    }
    passed = all(checks.values())
    return {
        "module": "browser_visual_rlvr",
        "passed": passed,
        "playwright_installed": playwright_runtime_available(),
        "pil_installed": _HAS_PIL,
        "checks": checks,
        "rewards": {
            "clean_2d_canvas": r_2d.reward,
            "clean_3d_threejs": r_3d.reward,
            "clean_editorial_web": r_ed.reward,
            "js_webgl_error_page": r_err.reward,
            "frozen_blank_canvas": r_frozen.reward,
            "slop_purple_lorem_cards": r_slop.reward,
        },
        "numpy_motion_probe": {
            "blank_score": m_blank["motion_liveness_score"],
            "static_score": m_static["motion_liveness_score"],
            "static_entropy": m_static["mean_frame_entropy"],
            "anim_score": m_anim["motion_liveness_score"],
            "anim_l1_delta": m_anim["mean_frame_l1_delta"],
            "siglip_tensor_shape": siglip_shape,
        },
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Headless-Browser Visual, Motion & Layout RLVR Verifier")
    ap.add_argument("--self-test", action="store_true", help="Run all 7 standalone verification gates")
    ap.add_argument("--verify-file", type=str, default="", help="Verify an HTML/SVG file from disk")
    ap.add_argument("--task-kind", type=str, default="auto", choices=["auto", "canvas_2d", "threejs_3d", "editorial_web", "svg_static"])
    ap.add_argument("--force-offline", action="store_true", help="Force deterministic offline backend")
    args = ap.parse_args()

    if args.verify_file:
        text = Path(args.verify_file).read_text(encoding="utf-8")
        verifier = BrowserVisualRlvrVerifier(prefer_live_browser=not args.force_offline)
        res = verifier.verify(text, task_kind=args.task_kind, force_offline=args.force_offline)
        print(json.dumps(res.to_dict(include_tensor=False), indent=2))
        if not res.passed:
            raise SystemExit(1)
        return

    res = run_self_test()
    print(json.dumps(res, indent=2))
    if not res["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
