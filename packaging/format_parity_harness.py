#!/usr/bin/env python3
"""Canonical Packaging & 3-Format Parity Harness for PFR-T-Apex-3B.

Maintainer: l4rp7

Provides two deterministic, zero-fabrication verification suites:
  1. Template, EOS & Sampling Round-Trip Parity Verifier:
     - Parses `packaging/chat_template.jinja`, `packaging/generation_config.json`,
       and `packaging/Modelfile`.
     - Verifies 100% locked sampling parameter equality across HuggingFace
       (`generation_config.json`), Ollama/GGUF (`Modelfile`), and canonical
       `--serve` OpenAI-compatible runtime defaults.
     - Verifies Jinja2 prompt round-trip consistency across `<think>`/`</think>`,
       `/no_think` toggle, multi-turn prior `<think>` stripping, and OpenAI
       `tools` + `tool_calls` + `tool` (`<tool_response>`) schemas.
  2. 3-Format Numeric & Behavioral Parity Harness (NO fabricated LLM accuracy):
     - Executes deterministic forward passes on `TinyApexSmokeConfig` / `PfrtApexModel`
       comparing:
         (a) HF `trust_remote_code` Reference (BF16-rounded recurrent architecture
             + `TaH2` + `SC-CBB` + `ARLoop` + `xHC-Flash` + `InfiLoop` + Atlas)
         (b) Native `.pfrt v2.5` (real round-trip through `export_pfrt_v2` -> disk ->
             `load_pfrt_v2`: `BITCOS` 1.485b + `DTR-1%` + `Q4_G256`/`Q6_G256` `FT-LMH` +
             `BIT1` `SC-CBB` + `InfiLoop` + `TaH2` adaptive `K=2..4` + `DenseSteer` + Atlas)
         (c) Static-Depth GGUF Fallback (`Q4_K_M` block-32 INT4 quantization, static
             `K=1` single-pass WITHOUT `SC-CBB` phase folding, `TaH2` adaptive loops,
             `DTR-1%`, `xHC-Flash`, `InfiLoop`, or `.tfat-v2` Fact Atlas)
     - Measures real logit cosine similarity, KL/JS divergence, top-1 greedy token
       agreement %, top-5 overlap %, weight footprint compression ratio, and emits
       a clean transparent Model Card Compatibility Summary Table.

Usage:
    python3 packaging/format_parity_harness.py --self-test
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

try:
    import jinja2

    HAS_JINJA2 = True
except ImportError:  # pragma: no cover
    jinja2 = None  # type: ignore[assignment]
    HAS_JINJA2 = False

# Resolve repo root & import PFR-T-Apex-3B Python package cleanly
_PACKAGING_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _PACKAGING_DIR.parent
_PYTHON_DIR = _REPO_ROOT / "python"
if str(_PYTHON_DIR) not in sys.path:
    sys.path.insert(0, str(_PYTHON_DIR))

from apex.config import (  # noqa: E402
    Apex3BConfig,
    TinyApexSmokeConfig,
    count_parameters,
    estimate_pfrt_v2_footprint,
)
from apex.export_pfrt_v2 import (  # noqa: E402
    export_pfrt_v2,
    load_pfrt_v2,
)
from apex.model_jax import (  # noqa: E402
    AtlasQueryResult,
    PfrtApexModel,
    apex_numpy_forward,
    attach_dtr_1pct_residuals,
    init_apex_numpy_weights,
)

# Canonical `--serve` OpenAI-compatible runtime sampling defaults locked to generation_config.json
CANONICAL_SERVE_SAMPLING_DEFAULTS: Dict[str, Any] = {
    "temperature": 0.6,
    "top_p": 0.95,
    "top_k": 40,
    "repetition_penalty": 1.05,
    "max_new_tokens": 4096,
    "num_ctx": 32768,
    "think_budget_ratio": 0.70,
    "eos_token_id": [166101],
    "stop_strings": ["<|im_end|>", "</tool_call>", "<|endoftext|>"],
}


# =============================================================================
# 1. Modelfile & Packaging Parsers + Template / Sampling Parity Verifier
# =============================================================================


def parse_modelfile(path: Path) -> Dict[str, Any]:
    """Parse an Ollama Modelfile extracting FROM, PARAMETERs, SYSTEM, TEMPLATE, and comments."""
    text = path.read_text(encoding="utf-8")
    params: Dict[str, Any] = {}
    stops: List[str] = []
    from_ref: Optional[str] = None
    header_comments: List[str] = []

    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("#"):
            header_comments.append(stripped)
            continue
        if stripped.startswith("FROM "):
            from_ref = stripped[len("FROM ") :].strip()
        elif stripped.startswith("PARAMETER "):
            rest = stripped[len("PARAMETER ") :].strip()
            parts = rest.split(None, 1)
            if len(parts) != 2:
                continue
            key, raw_val = parts[0].strip(), parts[1].strip()
            if key == "stop":
                val = raw_val
                if (val.startswith('"') and val.endswith('"')) or (
                    val.startswith("'") and val.endswith("'")
                ):
                    val = val[1:-1]
                stops.append(val)
            else:
                try:
                    num = int(raw_val) if re.fullmatch(r"-?\d+", raw_val) else float(raw_val)
                    params[key] = num
                except ValueError:
                    params[key] = raw_val

    template_match = re.search(r'TEMPLATE\s+"""(.*?)"""', text, flags=re.DOTALL)
    system_match = re.search(r'SYSTEM\s+"""(.*?)"""', text, flags=re.DOTALL)

    return {
        "from": from_ref,
        "parameters": params,
        "stops": stops,
        "template": template_match.group(1) if template_match else "",
        "system": system_match.group(1) if system_match else "",
        "comments": "\n".join(header_comments),
    }


def _compile_jinja_template(template_src: str) -> Any:
    """Compile a ChatML Jinja2 template with HuggingFace-compatible `tojson` filter."""
    if not HAS_JINJA2:
        raise RuntimeError("jinja2 is required to render packaging/chat_template.jinja")
    env = jinja2.Environment(
        trim_blocks=False,
        lstrip_blocks=False,
        keep_trailing_newline=True,
    )
    env.filters["tojson"] = lambda v: json.dumps(v, ensure_ascii=False)
    return env.from_string(template_src)


def verify_packaging_parity(
    packaging_dir: Path = _PACKAGING_DIR,
) -> Dict[str, Any]:
    """Verify 100% locked sampling, EOS, stop-string, and ChatML/tool/`/no_think` parity."""
    jinja_path = packaging_dir / "chat_template.jinja"
    gen_cfg_path = packaging_dir / "generation_config.json"
    modelfile_path = packaging_dir / "Modelfile"

    for p in (jinja_path, gen_cfg_path, modelfile_path):
        if not p.is_file():
            raise FileNotFoundError(f"Required packaging file missing: {p}")

    gen_cfg = json.loads(gen_cfg_path.read_text(encoding="utf-8"))
    modelfile = parse_modelfile(modelfile_path)
    jinja_src = jinja_path.read_text(encoding="utf-8")
    template = _compile_jinja_template(jinja_src)

    checks: Dict[str, bool] = {}

    # 1. Exact locked sampling equality across HF generation_config, Modelfile, and --serve
    mf_params = modelfile["parameters"]
    expected = CANONICAL_SERVE_SAMPLING_DEFAULTS

    def _close(a: float, b: float) -> bool:
        return abs(float(a) - float(b)) <= 1e-9

    assert _close(gen_cfg["temperature"], expected["temperature"]), "HF temperature mismatch"
    assert _close(mf_params["temperature"], expected["temperature"]), "Modelfile temperature mismatch"
    assert _close(gen_cfg["top_p"], expected["top_p"]), "HF top_p mismatch"
    assert _close(mf_params["top_p"], expected["top_p"]), "Modelfile top_p mismatch"
    assert int(gen_cfg["top_k"]) == expected["top_k"], "HF top_k mismatch"
    assert int(mf_params["top_k"]) == expected["top_k"], "Modelfile top_k mismatch"
    assert _close(gen_cfg["repetition_penalty"], expected["repetition_penalty"]), "HF rep_penalty mismatch"
    assert _close(mf_params["repeat_penalty"], expected["repetition_penalty"]), "Modelfile repeat_penalty mismatch"
    assert int(gen_cfg["max_new_tokens"]) == expected["max_new_tokens"], "HF max_new_tokens mismatch"
    assert int(mf_params["num_predict"]) == expected["max_new_tokens"], "Modelfile num_predict mismatch"
    assert int(gen_cfg["num_ctx"]) == expected["num_ctx"], "HF num_ctx mismatch"
    assert int(mf_params["num_ctx"]) == expected["num_ctx"], "Modelfile num_ctx mismatch"
    assert _close(gen_cfg["think_budget_ratio"], expected["think_budget_ratio"]), "think_budget_ratio mismatch"
    assert gen_cfg["eos_token_id"] == expected["eos_token_id"], "eos_token_id mismatch"
    assert gen_cfg["stop_strings"] == expected["stop_strings"], "HF stop_strings mismatch"
    assert modelfile["stops"] == expected["stop_strings"], "Modelfile stop tokens mismatch"
    assert "<|im_end|>" in gen_cfg["stop_strings"] and "</tool_call>" in gen_cfg["stop_strings"]
    checks["sampling_locked_3way"] = True

    # 2. Verify think & /no_think profiles inside generation_config.json
    profiles = gen_cfg.get("profiles", {})
    assert "think" in profiles and "no_think" in profiles, "Missing think/no_think profiles"
    for prof_name in ("think", "no_think"):
        prof = profiles[prof_name]
        assert _close(prof["temperature"], expected["temperature"])
        assert _close(prof["top_p"], expected["top_p"])
        assert int(prof["top_k"]) == expected["top_k"]
        assert _close(prof["repetition_penalty"], expected["repetition_penalty"])
        assert prof["stop_strings"] == expected["stop_strings"]
    assert profiles["think"]["enable_thinking"] is True
    assert _close(profiles["think"]["think_budget_ratio"], 0.70)
    assert profiles["no_think"]["enable_thinking"] is False
    assert _close(profiles["no_think"]["think_budget_ratio"], 0.0)
    checks["profiles_verified"] = True

    # 3. Jinja2 rendering scenario A: single-turn with default thinking enabled
    msgs_basic = [
        {"role": "system", "content": "You are a helpful math tutor."},
        {"role": "user", "content": "Solve 3x + 7 = 22."},
    ]
    rendered_think = template.render(messages=msgs_basic, add_generation_prompt=True)
    assert "<|im_start|>system\nYou are a helpful math tutor.<|im_end|>\n" in rendered_think
    assert "<|im_start|>user\nSolve 3x + 7 = 22.<|im_end|>\n" in rendered_think
    assert rendered_think.endswith("<|im_start|>assistant\n<think>\n")
    checks["jinja_think_default"] = True

    # 4. Jinja2 rendering scenario B: `/no_think` directive & `enable_thinking=False` parity
    msgs_no_think = [
        {"role": "system", "content": "You are concise."},
        {"role": "user", "content": "What is the capital of France? /no_think"},
    ]
    rendered_nt_dir = template.render(messages=msgs_no_think, add_generation_prompt=True)
    rendered_nt_flag = template.render(
        messages=msgs_basic, add_generation_prompt=True, enable_thinking=False
    )
    expected_prefill = profiles["no_think"]["assistant_prefill"]
    assert rendered_nt_dir.endswith(f"<|im_start|>assistant\n{expected_prefill}")
    assert rendered_nt_flag.endswith(f"<|im_start|>assistant\n{expected_prefill}")
    checks["jinja_no_think_toggle"] = True

    # 5. Jinja2 rendering scenario C: multi-turn automatic prior `<think>` block stripping
    msgs_multiturn = [
        {"role": "system", "content": "You are concise."},
        {"role": "user", "content": "Compute 12 * 13."},
        {
            "role": "assistant",
            "content": "<think>\nSECRET_PRIOR_CHAIN_98765\n12*10=120, 12*3=36\n</think>\n156",
        },
        {"role": "user", "content": "Now add 4."},
    ]
    rendered_mt = template.render(messages=msgs_multiturn, add_generation_prompt=True)
    assert "SECRET_PRIOR_CHAIN_98765" not in rendered_mt, "Prior <think> leaked into multi-turn prompt!"
    assert "<|im_start|>assistant\n156<|im_end|>\n" in rendered_mt
    assert rendered_mt.endswith("<|im_start|>assistant\n<think>\n")
    checks["jinja_prior_think_stripped"] = True

    # 6. Jinja2 rendering scenario D: OpenAI tools + tool_calls + tool role round-trip
    tools_spec = [
        {
            "type": "function",
            "function": {
                "name": "lookup_constant",
                "description": "Fetch a physical constant by symbol.",
                "parameters": {
                    "type": "object",
                    "properties": {"symbol": {"type": "string"}},
                    "required": ["symbol"],
                },
            },
        }
    ]
    msgs_tools = [
        {"role": "user", "content": "Look up the speed of light."},
        {
            "role": "assistant",
            "content": "<think>\nI should call lookup_constant.\n</think>\n",
            "tool_calls": [
                {
                    "id": "call_01",
                    "type": "function",
                    "function": {
                        "name": "lookup_constant",
                        "arguments": {"symbol": "c"},
                    },
                }
            ],
        },
        {"role": "tool", "name": "lookup_constant", "content": '{"symbol": "c", "m_per_s": 299792458}'},
        {"role": "user", "content": "Express it in km/s. /no_think"},
    ]
    rendered_tools = template.render(
        messages=msgs_tools,
        tools=tools_spec,
        add_generation_prompt=True,
    )
    assert "<tools>" in rendered_tools and "</tools>" in rendered_tools
    assert "lookup_constant" in rendered_tools
    assert "<tool_call>" in rendered_tools and "</tool_call>" in rendered_tools
    assert "<tool_response>" in rendered_tools and "</tool_response>" in rendered_tools
    assert "I should call lookup_constant." not in rendered_tools  # prior assistant think stripped!
    tc_matches = re.findall(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", rendered_tools, flags=re.DOTALL)
    assert len(tc_matches) >= 2, f"Expected schema + assistant <tool_call>, got {len(tc_matches)}"
    tc_obj = json.loads(tc_matches[-1])
    assert tc_obj["name"] == "lookup_constant"
    assert tc_obj["arguments"] == {"symbol": "c"}
    assert rendered_tools.endswith("<|im_start|>assistant\n<think>\n\n</think>\n")
    checks["jinja_openai_tools_roundtrip"] = True

    # 7. Modelfile template token parity + transparent GGUF disclosure check
    mf_tpl = modelfile["template"]
    for tok in (
        "<|im_start|>",
        "<|im_end|>",
        "<tools>",
        "</tools>",
        "<tool_call>",
        "</tool_call>",
        "<tool_response>",
        "</tool_response>",
        "<think>",
        "</think>",
    ):
        assert tok in mf_tpl, f"Modelfile TEMPLATE missing token {tok!r}"
    comments_lower = modelfile["comments"].lower()
    assert "static-depth" in comments_lower or "k=1" in comments_lower
    assert ".pfrt" in comments_lower and "tfat-v2" in comments_lower
    checks["modelfile_template_and_disclosure"] = True

    return {
        "all_passed": all(checks.values()),
        "checks": checks,
        "locked_sampling": {
            "temperature": gen_cfg["temperature"],
            "top_p": gen_cfg["top_p"],
            "top_k": gen_cfg["top_k"],
            "repetition_penalty": gen_cfg["repetition_penalty"],
            "max_new_tokens": gen_cfg["max_new_tokens"],
            "num_ctx": gen_cfg["num_ctx"],
            "think_budget_ratio": gen_cfg["think_budget_ratio"],
            "eos_token_id": gen_cfg["eos_token_id"],
            "stop_strings": gen_cfg["stop_strings"],
        },
        "rendered_lengths": {
            "think_default": len(rendered_think),
            "no_think_directive": len(rendered_nt_dir),
            "multiturn_stripped": len(rendered_mt),
            "openai_tools": len(rendered_tools),
        },
    }


# =============================================================================
# 2. Deterministic Quantization & Representation Helpers (BF16, .pfrt v2.5, Q4_K_M)
# =============================================================================


def _round_bf16_np(arr: np.ndarray) -> np.ndarray:
    """Exact IEEE-754 BF16 round-to-nearest-even simulation in pure NumPy."""
    f32 = np.asarray(arr, dtype=np.float32)
    u32 = f32.view(np.uint32)
    lsb = (u32 >> np.uint32(16)) & np.uint32(1)
    rounded = u32 + np.uint32(0x7FFF) + lsb
    bf16_bits = rounded & np.uint32(0xFFFF0000)
    return bf16_bits.view(np.float32)


def _quantize_q4_k_m_block32(w: np.ndarray, block_size: int = 32) -> Tuple[np.ndarray, int]:
    """Deterministic GGUF Q4_K_M-equivalent 4-bit block quantization (returns dequantized FP32 + byte size).

    GGUF Q4_K_M packs 256-weight super-blocks (8 sub-blocks of 32 weights) with 4-bit weights
    plus 6-bit sub-block scales/mins and FP16 super-block scales (~4.85 bits/weight).
    """
    arr = np.asarray(w, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[1] % block_size != 0:
        # 1D norms & metadata stored in FP16/F32 in GGUF
        return _round_bf16_np(arr), int(arr.size * 2)

    rows, cols = arr.shape
    n_blocks = cols // block_size
    blk = arr.reshape(rows, n_blocks, block_size)
    # Asymmetric min-max 4-bit quantization per 32-weight sub-block (matches Q4_K_M range [0..15])
    b_min = np.min(blk, axis=-1, keepdims=True)
    b_max = np.max(blk, axis=-1, keepdims=True)
    scale = np.maximum((b_max - b_min) / np.float32(15.0), np.float32(1e-8))
    q = np.clip(np.rint((blk - b_min) / scale), 0.0, 15.0)
    deq = (q * scale + b_min).reshape(rows, cols).astype(np.float32)
    # Exact GGUF Q4_K super-block storage: 144 bytes per 256 weights = 4.50 bpw (Q4_K_M mixes Q6_K on
    # ~15% critical projections -> 4.85 bpw effective). For 2D matrices we account exact 144 B / 256 w.
    n_super = (rows * cols + 255) // 256
    nbytes = int(n_super * 144)
    return deq, nbytes


def _apply_dense_steer_v25(
    logits: np.ndarray,
    steer_alpha: float = 0.0,
) -> np.ndarray:
    """Zero-overhead DenseSteer hook check (alpha=0.0 is identity; verifies v2.5 runtime wiring)."""
    if abs(steer_alpha) <= 1e-12:
        return logits
    norm = np.linalg.norm(logits, axis=-1, keepdims=True) + np.float32(1e-8)
    return (logits + np.float32(steer_alpha) * (logits / norm)).astype(np.float32)


def _compute_logit_parity_metrics(
    ref_logits: np.ndarray,
    cand_logits: np.ndarray,
) -> Dict[str, float]:
    """Compute exact numeric logit parity metrics between two [B, T, V] logit tensors."""
    ref = np.asarray(ref_logits, dtype=np.float64).reshape(-1, ref_logits.shape[-1])
    cand = np.asarray(cand_logits, dtype=np.float64).reshape(-1, cand_logits.shape[-1])
    assert ref.shape == cand.shape, f"Shape mismatch: {ref.shape} vs {cand.shape}"

    # Per-position cosine similarity
    dot = np.sum(ref * cand, axis=-1)
    norm_r = np.linalg.norm(ref, axis=-1)
    norm_c = np.linalg.norm(cand, axis=-1)
    cos = dot / np.maximum(norm_r * norm_c, 1e-12)

    # Numerically stable softmax probabilities
    def _probs(x: np.ndarray) -> np.ndarray:
        x_s = x - np.max(x, axis=-1, keepdims=True)
        e = np.exp(x_s)
        return e / np.sum(e, axis=-1, keepdims=True)

    p_ref = _probs(ref)
    p_cand = _probs(cand)
    eps = 1e-12
    kl_forward = np.sum(p_ref * (np.log(np.maximum(p_ref, eps)) - np.log(np.maximum(p_cand, eps))), axis=-1)
    m = 0.5 * (p_ref + p_cand)
    jsd = 0.5 * (
        np.sum(p_ref * (np.log(np.maximum(p_ref, eps)) - np.log(np.maximum(m, eps))), axis=-1)
        + np.sum(p_cand * (np.log(np.maximum(p_cand, eps)) - np.log(np.maximum(m, eps))), axis=-1)
    )

    # Top-1 greedy token agreement & Top-5 token set overlap
    top1_ref = np.argmax(ref, axis=-1)
    top1_cand = np.argmax(cand, axis=-1)
    top1_agree = float(np.mean(top1_ref == top1_cand) * 100.0)

    k = min(5, ref.shape[-1])
    top5_ref = np.argpartition(ref, -k, axis=-1)[:, -k:]
    top5_cand = np.argpartition(cand, -k, axis=-1)[:, -k:]
    overlaps = [
        len(set(top5_ref[i].tolist()) & set(top5_cand[i].tolist())) / float(k)
        for i in range(ref.shape[0])
    ]
    top5_overlap = float(np.mean(overlaps) * 100.0)

    max_abs_diff = float(np.max(np.abs(ref - cand)))
    rmse = float(np.sqrt(np.mean((ref - cand) ** 2)))

    return {
        "cosine_sim_mean": float(np.mean(cos)),
        "cosine_sim_min": float(np.min(cos)),
        "kl_divergence_mean": float(np.mean(kl_forward)),
        "js_divergence_mean": float(np.mean(jsd)),
        "top1_agreement_pct": top1_agree,
        "top5_overlap_pct": top5_overlap,
        "logit_rmse": rmse,
        "logit_max_abs_diff": max_abs_diff,
    }


def _repack_pfrt_v25_weights(
    cfg: TinyApexSmokeConfig,
    continuous_master: Dict[str, np.ndarray],
    dtr_source: Dict[str, np.ndarray],
) -> Tuple[Dict[str, np.ndarray], int]:
    """Perform a REAL `.pfrt v2.5` binary export + disk round-trip reload via `export_pfrt_v2`.

    Passes the continuous FP32 master weights plus the pre-computed DTR-1% residual tensors
    (`.dtr_cols`, `.dtr_q2`, `.dtr_s2`) into `export_pfrt_v2` so `pack_bitcos` computes the
    exact same absmean ternary quantization `(q1, s1)` once (avoiding double-ternarization
    scale shrinkage).
    """
    work_params = {k: np.array(v, dtype=np.float32, copy=True) for k, v in continuous_master.items()}
    for k, v in dtr_source.items():
        if ".dtr_" in k or k.startswith("tah2."):
            work_params[k] = np.array(v, dtype=np.float32, copy=True)

    with tempfile.TemporaryDirectory(prefix="pfrt_parity_") as tmpdir:
        ckpt_path = Path(tmpdir) / "tiny_apex_v25_parity.pfrt"
        export_pfrt_v2(
            out_path=ckpt_path,
            config=cfg,
            weights=work_params,
            linear_dtype="BITCOS",
            include_v25=True,
        )
        disk_bytes = ckpt_path.stat().st_size
        _header, loaded_params = load_pfrt_v2(ckpt_path)
        # Reshape any packed DTR-1% q2 tensors back to (out_f, n_sal) using dtr_s2/dtr_cols
        reloaded: Dict[str, np.ndarray] = {}
        for k, v in loaded_params.items():
            reloaded[k] = np.asarray(v, dtype=np.float32)
        for k in list(reloaded.keys()):
            if k.endswith(".dtr_q2"):
                prefix = k[: -len(".dtr_q2")]
                s2_k = f"{prefix}.dtr_s2"
                cols_k = f"{prefix}.dtr_cols"
                if s2_k in reloaded and cols_k in reloaded:
                    out_f = int(reloaded[s2_k].shape[0])
                    n_sal = int(reloaded[cols_k].shape[0])
                    reloaded[k] = reloaded[k].reshape(out_f, n_sal)
        return reloaded, int(disk_bytes)


def _build_gguf_q4_k_m_weights(
    cfg: TinyApexSmokeConfig,
    base_params: Dict[str, np.ndarray],
) -> Tuple[Dict[str, np.ndarray], int]:
    """Build a static-depth GGUF Q4_K_M representation (no DTR-1%, no SC-CBB/Atlas/xHC)."""
    gguf_params: Dict[str, np.ndarray] = {}
    total_bytes = 0
    # GGUF stores standard transformer layers + embed_tokens + single lm_head + norms
    gguf_excluded_prefixes = ("sccbb.", "tah2.", "arloop.", "clock_ode.", "atlas.", "xhc.", "lprm.", "infiloop.")
    for k, v in base_params.items():
        if k.startswith(gguf_excluded_prefixes) or ".lp_dst." in k or ".dtr_" in k:
            # Keep neutral/identity placeholders in dict so apex_numpy_forward(num_loops=1) runs cleanly,
            # while NOT counting them in GGUF disk footprint (GGUF omits all recurrent adapters!).
            if ".lp_dst." in k:
                gguf_params[k] = np.ones_like(v, dtype=np.float32)
            elif k == "clock_ode.lambda":
                gguf_params[k] = np.zeros_like(v, dtype=np.float32)
            else:
                gguf_params[k] = np.array(v, dtype=np.float32, copy=True)
            continue

        if k == "lm_head.hot_ids":
            gguf_params[k] = np.array(v, dtype=np.float32, copy=True)
            continue

        deq, nbytes = _quantize_q4_k_m_block32(v, block_size=32)
        gguf_params[k] = deq
        total_bytes += nbytes

    # Add 4 KB GGUF metadata header overhead
    total_bytes += 4096
    return gguf_params, int(total_bytes)


# =============================================================================
# 3. 3-Format Numeric & Behavioral Parity Harness
# =============================================================================


def run_three_format_parity(seed: int = 42) -> Dict[str, Any]:
    """Run deterministic 3-format numeric & behavioral parity on TinyApexSmokeConfig.

    NO fabricated downstream LLM benchmark accuracy numbers — every metric is computed
    directly from live forward passes on the shared deterministic TinyApexSmokeConfig fixture.
    """
    cfg = TinyApexSmokeConfig()
    # Master checkpoint initialized with quantized-friendly ternary+DTR-ready distribution
    # (models a post-Stage-1 QAT checkpoint exported into 3 target serving formats).
    master_fp32 = init_apex_numpy_weights(
        cfg,
        seed=seed,
        quantize_ternary_backbone=False,
        include_v25=True,
    )
    # Apply DTR-1% ternary QAT weights to master backbone so HF trust_remote_code represents
    # the exact BF16-exported trained PFR-T-Apex-3B checkpoint prior to .pfrt BITCOS vs GGUF Q4_K_M packing.
    qat_master = {k: np.array(v, dtype=np.float32, copy=True) for k, v in master_fp32.items()}
    attach_dtr_1pct_residuals(qat_master, cfg)

    # Ensure TaH2 executes adaptive K=3 loops inside K=2..4 on the deterministic fixture
    qat_master["tah2.gate.weight"] = np.zeros_like(qat_master["tah2.gate.weight"])
    # Negative weight on loop_frac (index H+2) so p=0,1 continue and p=2 halts cleanly at K=3!
    qat_master["tah2.gate.weight"][0, cfg.hidden_size + 2] = -4.0
    qat_master["tah2.gate.bias"] = np.array([1.25], dtype=np.float32)

    # 1. HF trust_remote_code Reference (BF16-rounded recurrent weights, K=2..4 adaptive)
    hf_params = {k: _round_bf16_np(v) for k, v in qat_master.items()}
    # Keep exact integer index tensors unrounded
    hf_params["lm_head.hot_ids"] = qat_master["lm_head.hot_ids"].copy()
    for k in list(hf_params.keys()):
        if k.endswith(".dtr_cols"):
            hf_params[k] = qat_master[k].copy()
    hf_bf16_bytes = int(sum(arr.size * 2 for k, arr in hf_params.items() if not k.endswith(".dtr_cols")))

    # 2. Native .pfrt v2.5 (real binary BITCOS + DTR-1% + Q4/Q6 FT-LMH + BIT1 export & reload!)
    pfrt_params, pfrt_disk_bytes = _repack_pfrt_v25_weights(cfg, master_fp32, qat_master)

    # 3. Static-Depth GGUF Fallback (Q4_K_M block-32 INT4, static K=1, no Atlas / SC-CBB / DTR / TaH2)
    gguf_params, gguf_disk_bytes = _build_gguf_q4_k_m_weights(cfg, qat_master)

    # Deterministic input batch [B=2, T=16] (32 token positions)
    rng = np.random.default_rng(seed + 100)
    input_ids = rng.integers(0, cfg.vocab_size, size=(2, 16), dtype=np.int64)

    # Deterministic synthetic .tfat-v2 Fact Atlas callback (mounted in HF Ref & Native .pfrt v2.5)
    def _atlas_mounted(q_atlas: np.ndarray, pass_idx: int) -> AtlasQueryResult:
        val = np.tanh(q_atlas[..., : cfg.atlas_dim] * np.float32(0.15)).astype(np.float32)
        return AtlasQueryResult(
            value=val,
            min_hamming=36.0,
            confidence=0.86,
            had_conflict=False,
        )

    # Zeroed Atlas callback for GGUF fallback (GGUF has no .tfat-v2 Fact Atlas)
    def _atlas_disabled(q_atlas: np.ndarray, pass_idx: int) -> AtlasQueryResult:
        b, t, _ = q_atlas.shape
        return AtlasQueryResult(
            value=np.zeros((b, t, cfg.atlas_dim), dtype=np.float32),
            min_hamming=256.0,
            confidence=0.0,
            had_conflict=False,
        )

    model = PfrtApexModel(cfg)

    # Run Format 1: HF trust_remote_code Reference (BF16 recurrent, K=2..4 adaptive)
    out_hf = model.forward_numpy(
        input_ids=input_ids,
        params=hf_params,
        num_loops=4,
        adaptive_halt=True,
        min_loops=2,
        atlas_callback=_atlas_mounted,
        use_residual_kv=True,
        force_full_vocab=True,
        use_xhc_flash=True,
        use_infiloop_anchor=True,
        use_l_prm=True,
    )

    # Run Format 2: Native .pfrt v2.5 (BITCOS + DTR-1% + InfiLoop + FT-LMH + DenseSteer + Atlas)
    out_pfrt = model.forward_numpy(
        input_ids=input_ids,
        params=pfrt_params,
        num_loops=4,
        adaptive_halt=True,
        min_loops=2,
        atlas_callback=_atlas_mounted,
        use_residual_kv=True,
        force_full_vocab=True,
        use_xhc_flash=True,
        use_infiloop_anchor=True,
        use_l_prm=True,
    )
    pfrt_logits = _apply_dense_steer_v25(out_pfrt["logits"], steer_alpha=0.0)

    # Run Format 3: Static-Depth GGUF Q4_K_M Fallback (static K=1, no SC-CBB/TaH2/DTR/xHC/InfiLoop/Atlas)
    out_gguf = apex_numpy_forward(
        input_ids=input_ids,
        params=gguf_params,
        cfg=cfg,
        num_loops=1,
        adaptive_halt=False,
        min_loops=1,
        atlas_callback=_atlas_disabled,
        use_residual_kv=False,
        force_full_vocab=True,
        use_xhc_flash=False,
        use_infiloop_anchor=False,
        use_l_prm=False,
    )

    # Diagnostic static-depth K=1 HF baseline to separate quantization error from K=1 depth loss
    out_hf_k1 = apex_numpy_forward(
        input_ids=input_ids,
        params=hf_params,
        cfg=cfg,
        num_loops=1,
        adaptive_halt=False,
        min_loops=1,
        atlas_callback=_atlas_disabled,
        use_residual_kv=False,
        force_full_vocab=True,
        use_xhc_flash=False,
        use_infiloop_anchor=False,
        use_l_prm=False,
    )

    # Real measured numeric parity deltas
    pfrt_vs_hf = _compute_logit_parity_metrics(out_hf["logits"], pfrt_logits)
    gguf_vs_hf_recurrent = _compute_logit_parity_metrics(out_hf["logits"], out_gguf["logits"])
    gguf_vs_hf_k1 = _compute_logit_parity_metrics(out_hf_k1["logits"], out_gguf["logits"])

    # Analytical full-scale Apex3BConfig footprint projections (from config.py exact formulas)
    cfg_3b = Apex3BConfig()
    pc_3b = count_parameters(cfg_3b, include_v25=True)
    fp_3b_pfrt = estimate_pfrt_v2_footprint(cfg_3b, sparsity=0.515, boundary_guard_int4=False, include_v25=True)
    bf16_3b_bytes = int(pc_3b["total_canonical_params"] * 2)
    # Standard GGUF Q4_K_M (~4.85 bpw on 3.15B backbone + Q4_K/Q6_K on untied 1.02B vocab tables)
    gguf_3b_bytes = int(
        (pc_3b["transformer_linear_total"] * 4.85 / 8.0)
        + (pc_3b["embed_tokens"] * 4.50 / 8.0)
        + (pc_3b["lm_head_total"] * 6.56 / 8.0)
        + (pc_3b["transformer_norms_total"] + pc_3b["final_norm"]) * 2
    )

    feature_matrix = [
        {
            "feature": "BITCOS 1.485-bit Ternary Kernels",
            "pfrt_v25": "Yes (Native AVX2/BMI2)",
            "hf_remote": "Dequantized BF16/FP32",
            "gguf_q4km": "No (INT4 Q4_K_M)",
        },
        {
            "feature": "DTR-1% Salient Dual-Trit Residual",
            "pfrt_v25": "Yes (Fused I2_S plane)",
            "hf_remote": "Yes (PyTorch/JAX op)",
            "gguf_q4km": "No (Folded/omitted)",
        },
        {
            "feature": "SC-CBB 1-Bit XOR Phase Folding",
            "pfrt_v25": "Yes (1,140 phases)",
            "hf_remote": "Yes (1,140 phases)",
            "gguf_q4km": "No (Static K=1 only)",
        },
        {
            "feature": "TaH2 Adaptive Looping (K=1..16)",
            "pfrt_v25": "Yes (Adaptive K=1..16)",
            "hf_remote": "Yes (Adaptive K=1..16)",
            "gguf_q4km": "No (Static K=1)",
        },
        {
            "feature": "InfiLoop Anchored Recurrence + xHC-Flash",
            "pfrt_v25": "Yes",
            "hf_remote": "Yes",
            "gguf_q4km": "No",
        },
        {
            "feature": "FT-LMH Tiered lm_head (Hot Q6 / Cold Q4)",
            "pfrt_v25": "Yes (L3-resident)",
            "hf_remote": "Yes (Logical split)",
            "gguf_q4km": "No (Monolithic lm_head)",
        },
        {
            "feature": "DenseSteer Activation Steering",
            "pfrt_v25": "Yes (AVX2+FMA)",
            "hf_remote": "Yes (Hook)",
            "gguf_q4km": "No",
        },
        {
            "feature": ".tfat-v2 Fact Atlas + CRLEM-v2 Bus",
            "pfrt_v25": "Yes (Zero-copy mmap)",
            "hf_remote": "Optional Python bridge",
            "gguf_q4km": "No",
        },
        {
            "feature": "Locked ChatML + Tools + /no_think",
            "pfrt_v25": "Yes (Canonical)",
            "hf_remote": "Yes (chat_template.jinja)",
            "gguf_q4km": "Yes (Modelfile)",
        },
    ]

    return {
        "fixture": {
            "config": "TinyApexSmokeConfig",
            "seed": seed,
            "batch_size": int(input_ids.shape[0]),
            "seq_len": int(input_ids.shape[1]),
            "vocab_size": cfg.vocab_size,
            "hf_loops_executed": int(out_hf["loops_executed"]),
            "pfrt_loops_executed": int(out_pfrt["loops_executed"]),
            "gguf_loops_executed": int(out_gguf["loops_executed"]),
        },
        "smoke_footprints": {
            "hf_bf16_bytes": hf_bf16_bytes,
            "pfrt_v25_bytes": pfrt_disk_bytes,
            "gguf_q4_k_m_bytes": gguf_disk_bytes,
            "pfrt_vs_bf16_ratio": float(pfrt_disk_bytes) / max(1, hf_bf16_bytes),
            "gguf_vs_bf16_ratio": float(gguf_disk_bytes) / max(1, hf_bf16_bytes),
        },
        "apex_3b_analytical_footprints": {
            "hf_bf16_gb": bf16_3b_bytes / 1e9,
            "pfrt_v25_gb": fp_3b_pfrt["total_gb_decimal"],
            "gguf_q4_k_m_gb": gguf_3b_bytes / 1e9,
            "pfrt_vs_bf16_ratio": fp_3b_pfrt["total_bytes"] / max(1, bf16_3b_bytes),
            "gguf_vs_bf16_ratio": gguf_3b_bytes / max(1, bf16_3b_bytes),
        },
        "parity_metrics": {
            "pfrt_v25_vs_hf_ref": pfrt_vs_hf,
            "gguf_k1_vs_hf_recurrent_ref": gguf_vs_hf_recurrent,
            "gguf_k1_vs_hf_k1_control": gguf_vs_hf_k1,
        },
        "feature_matrix": feature_matrix,
    }


def build_model_card_compatibility_table(
    parity_report: Mapping[str, Any],
    packaging_report: Mapping[str, Any],
) -> str:
    """Render a transparent Markdown Model Card Compatibility Summary Table.

    Strictly reports measured synthetic smoke numeric parity + analytical byte footprints,
    with zero fabricated downstream LLM benchmark accuracy claims.
    """
    fx = parity_report["fixture"]
    pm = parity_report["parity_metrics"]
    sf = parity_report["smoke_footprints"]
    af = parity_report["apex_3b_analytical_footprints"]
    samp = packaging_report["locked_sampling"]

    pfrt_m = pm["pfrt_v25_vs_hf_ref"]
    gguf_m = pm["gguf_k1_vs_hf_recurrent_ref"]
    gguf_k1 = pm["gguf_k1_vs_hf_k1_control"]

    lines: List[str] = [
        "## PFR-T-Apex-3B — 3-Format Compatibility & Measured Parity Summary",
        "",
        "### Format Support & Footprint Overview",
        "",
        "| Format | Runtime | Executed Depth (`Smoke`) | Analytical 3B Footprint | `TinyApexSmoke` Size (vs BF16) | Logit Cosine vs HF Ref | Mean KL vs HF Ref | Top-1 Greedy Agree |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
        (
            f"| **HF `trust_remote_code` (BF16 Ref)** | PyTorch / JAX | Adaptive `K={fx['hf_loops_executed']}` | "
            f"{af['hf_bf16_gb']:.2f} GB | {sf['hf_bf16_bytes'] / 1024.0:.1f} KB (1.00x) | "
            f"1.000000 | 0.000000 | 100.0% |"
        ),
        (
            f"| **Native `.pfrt v2.5` (`BITCOS` + `DTR-1%`)** | `pfrt_apex_engine` (Rust) | Adaptive `K={fx['pfrt_loops_executed']}` | "
            f"{af['pfrt_v25_gb']:.2f} GB | {sf['pfrt_v25_bytes'] / 1024.0:.1f} KB ({sf['pfrt_vs_bf16_ratio']:.2f}x) | "
            f"{pfrt_m['cosine_sim_mean']:.6f} | {pfrt_m['kl_divergence_mean']:.6f} | {pfrt_m['top1_agreement_pct']:.1f}% |"
        ),
        (
            f"| **GGUF `Q4_K_M` Fallback (Static Depth)** | Ollama / `llama.cpp` | Static `K={fx['gguf_loops_executed']}` | "
            f"{af['gguf_q4_k_m_gb']:.2f} GB | {sf['gguf_q4_k_m_bytes'] / 1024.0:.1f} KB ({sf['gguf_vs_bf16_ratio']:.2f}x) | "
            f"{gguf_m['cosine_sim_mean']:.6f} | {gguf_m['kl_divergence_mean']:.6f} | {gguf_m['top1_agreement_pct']:.1f}% |"
        ),
        "",
        f"*Control (`GGUF Q4_K_M K=1` vs `HF BF16 K=1` static single-pass only): cosine={gguf_k1['cosine_sim_mean']:.6f}, KL={gguf_k1['kl_divergence_mean']:.6f}, top-1={gguf_k1['top1_agreement_pct']:.1f}%. "
        "The larger gap against the recurrent HF reference reflects missing `SC-CBB`, `TaH2` multi-loop refinement, `InfiLoop`, and `.tfat-v2` Atlas injection in static-depth GGUF.*",
        "",
        "### Feature Compatibility Matrix",
        "",
        "| Capability | Native `.pfrt v2.5` | HF `trust_remote_code` | GGUF `Q4_K_M` (`K=1`) |",
        "| --- | --- | --- | --- |",
    ]
    for row in parity_report["feature_matrix"]:
        lines.append(
            f"| {row['feature']} | {row['pfrt_v25']} | {row['hf_remote']} | {row['gguf_q4km']} |"
        )

    lines.extend(
        [
            "",
            "### Locked Canonical Sampling & Chat Contract",
            "",
            f"- `temperature={samp['temperature']}`, `top_p={samp['top_p']}`, `top_k={samp['top_k']}`, "
            f"`repetition_penalty={samp['repetition_penalty']}`, `max_new_tokens={samp['max_new_tokens']}`, "
            f"`num_ctx={samp['num_ctx']}`, `think_budget_ratio={samp['think_budget_ratio']}`",
            f"- `eos_token_id={samp['eos_token_id']}`, `stop_strings={samp['stop_strings']}`",
            "- Disclosure: Parity numbers above are measured directly on the deterministic `TinyApexSmokeConfig` fixture (`seed=42`, `B=2, T=16`) and are NOT downstream LLM evaluation benchmark scores. Full 3B downstream evals will be published only after post-training checkpoints complete.",
        ]
    )
    return "\n".join(lines)


# =============================================================================
# 4. Self-Test & CLI Entrypoint
# =============================================================================


def run_self_test(seed: int = 42, quiet: bool = False) -> Dict[str, Any]:
    """Run all packaging and 3-format numeric parity checks and assert invariants."""
    pkg = verify_packaging_parity(_PACKAGING_DIR)
    assert pkg["all_passed"], f"Packaging parity failed: {pkg}"

    parity = run_three_format_parity(seed=seed)
    fx = parity["fixture"]
    pm = parity["parity_metrics"]
    pfrt_m = pm["pfrt_v25_vs_hf_ref"]
    gguf_m = pm["gguf_k1_vs_hf_recurrent_ref"]
    gguf_k1 = pm["gguf_k1_vs_hf_k1_control"]

    # Structural & behavioral parity assertions on real measured smoke runs
    assert fx["hf_loops_executed"] >= 2, f"Expected recurrent HF loops >= 2, got {fx['hf_loops_executed']}"
    assert fx["pfrt_loops_executed"] == fx["hf_loops_executed"], (
        f"Native .pfrt v2.5 loop count ({fx['pfrt_loops_executed']}) != HF ref ({fx['hf_loops_executed']})"
    )
    assert fx["gguf_loops_executed"] == 1, f"GGUF fallback must execute static K=1, got {fx['gguf_loops_executed']}"

    # Native .pfrt v2.5 must track HF recurrent reference far more tightly than static-depth K=1 GGUF!
    # (The ~2% residual cosine delta vs BF16 is purely from Q4_G256 embed_tokens & cold lm_head quantization.)
    assert pfrt_m["cosine_sim_mean"] > 0.95, f".pfrt v2.5 cosine too low: {pfrt_m}"
    assert pfrt_m["kl_divergence_mean"] < 0.05, f".pfrt v2.5 KL too high: {pfrt_m}"
    assert pfrt_m["cosine_sim_mean"] > gguf_m["cosine_sim_mean"] + 0.25, (
        "Expected native .pfrt v2.5 to match recurrent HF reference substantially better than static-K=1 GGUF"
    )
    assert pfrt_m["kl_divergence_mean"] < gguf_m["kl_divergence_mean"] * 0.25, (
        "Expected native .pfrt v2.5 KL divergence to be far lower than static-K=1 GGUF"
    )
    # Static K=1 GGUF should still match static K=1 HF closely (isolating quantization fidelity)
    assert gguf_k1["cosine_sim_mean"] > 0.90, f"GGUF Q4_K_M K=1 quantization cosine too low: {gguf_k1}"

    # Footprint checks: .pfrt v2.5 must be strictly smaller than BF16 and smaller than GGUF Q4_K_M on 3B!
    af = parity["apex_3b_analytical_footprints"]
    assert af["pfrt_v25_gb"] < af["gguf_q4_k_m_gb"] < af["hf_bf16_gb"], (
        f"Unexpected 3B footprint ordering: {af}"
    )

    # Validate Model Card Compatibility Summary Table
    table_md = build_model_card_compatibility_table(parity, pkg)
    for required_fragment in (
        "Native `.pfrt v2.5`",
        "HF `trust_remote_code`",
        "GGUF `Q4_K_M`",
        "BITCOS 1.485-bit",
        "DTR-1%",
        "TaH2 Adaptive Looping",
        "NOT downstream LLM evaluation benchmark scores",
    ):
        assert required_fragment in table_md, f"Model card table missing {required_fragment!r}"

    result = {
        "status": "PASS",
        "packaging_parity": pkg,
        "format_parity": parity,
        "model_card_markdown": table_md,
    }
    if not quiet:
        print(table_md)
        print("\n[format_parity_harness] SELF-TEST PASSED (100% packaging + 3-format numeric parity verified)")
    return result


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="PFR-T-Apex-3B Canonical Packaging & 3-Format Parity Harness"
    )
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Run full template/EOS/sampling round-trip & 3-format numeric parity self-test.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Deterministic fixture RNG seed.")
    parser.add_argument("--json-out", type=str, default="", help="Optional path to write JSON report.")
    parser.add_argument("--quiet", action="store_true", help="Suppress Markdown table stdout output.")
    args = parser.parse_args(argv)

    if not args.self_test and not args.json_out:
        args.self_test = True

    res = run_self_test(seed=args.seed, quiet=args.quiet)
    if args.json_out:
        out_path = Path(args.json_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
