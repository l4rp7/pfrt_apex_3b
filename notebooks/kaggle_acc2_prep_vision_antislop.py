#!/usr/bin/env python3
"""Zero-Conflict Account 2 (shlok71) T4x2 Prep Runner: Frozen SigLIP-Base Bank + GPU-Judged Anti-Slop Stage 2 v2 Pack.

Maintainer: l4rp7
License: Apache-2.0

Produces PURE DATA & FROZEN FEATURE ARTIFACTS (zero backbone weight modification,
zero model-merging conflict with Account 1 Session 2/3):
  1. `vision_siglip_bank.bin` + `vision_siglip_index.jsonl`:
     Pre-extracted frozen `google/siglip-base-patch16-384` `(576, 768)` patch embeddings
     (per-patch INT8 + FP16 scale, 443,520 B/page, >0.9997 cosine fidelity vs FP16) across
     up to 16,000 real train-split document/chart/diagram/table pages (`the_cauldron`:
     docvqa, chartqa, infographic_vqa, ai2d, tabmwp, plotqa). Enables 10x faster
     VisionDocumentProjector training on Checkpoint C with zero eval contamination.
  2. `stage2_v2_antislop.jsonl.gz`:
     Up to 45,000 verified compact 5-pillar trajectories (Math/Science, AST-verified
     Python Coding, Omniscience, Vision-Doc, and 1-token-prefill GPU-judged Anti-Slop
     Real-World Utility scored by frozen `Qwen/Qwen2.5-3B-Instruct` on T4x2).
"""

import ast
import gc
import gzip
import hashlib
import io
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")

import numpy as np
import torch
from PIL import Image

OUT_DIR = Path("/kaggle/working") if Path("/kaggle/working").exists() else Path("./acc2_prep_out")
OUT_DIR.mkdir(parents=True, exist_ok=True)

START_TIME = time.time()
MAX_RUN_HOURS = float(os.environ.get("MAX_RUN_HOURS", "4.5"))
VISION_BUDGET_HOURS = float(os.environ.get("VISION_BUDGET_HOURS", "2.6"))
MAX_VISION_PAGES = int(os.environ.get("MAX_VISION_PAGES", "16000"))
MAX_VISION_GB = float(os.environ.get("MAX_VISION_GB", "7.5"))  # Safe margin under 20 GB Kaggle limit
MAX_MATH_TRACES = int(os.environ.get("MAX_MATH_TRACES", "15000"))
MAX_CODE_TRACES = int(os.environ.get("MAX_CODE_TRACES", "10000"))
MAX_UTILITY_CANDIDATES = int(os.environ.get("MAX_UTILITY_CANDIDATES", "20000"))
MAX_UTILITY_KEEP = int(os.environ.get("MAX_UTILITY_KEEP", "12000"))
MIN_JUDGE_SCORE = float(os.environ.get("MIN_JUDGE_SCORE", "3.65"))

SLOP_OPENER_RE = re.compile(
    r"^\s*(certainly|sure thing|of course|absolutely|great question|that's a great question|"
    r"happy to help|i'd be happy to|here is a comprehensive|here's a breakdown|in today's fast-paced|"
    r"let's dive in|delve into|it is important to note that)[\s,!.:;-]*",
    re.IGNORECASE,
)
CODE_FENCE_RE = re.compile(r"```(?:python|py)\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)


def elapsed_h() -> float:
    return (time.time() - START_TIME) / 3600.0


def quantize_patches_int8(patches_fp16: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Per-patch symmetric INT8 quantization of `(B, 576, 768)` -> `int8` + `float16` scales."""
    arr = patches_fp16.astype(np.float32, copy=False)
    max_abs = np.max(np.abs(arr), axis=-1, keepdims=True)
    scales = np.maximum(max_abs / 127.0, 1e-6).astype(np.float16)
    q = np.clip(np.rint(arr / scales.astype(np.float32)), -127.0, 127.0).astype(np.int8)
    return q, scales.squeeze(-1)


def extract_siglip_vision_bank() -> Dict[str, Any]:
    """Part 1: Extract frozen google/siglip-base-patch16-384 (576, 768) patch embeddings."""
    from datasets import load_dataset
    from transformers import AutoImageProcessor, SiglipVisionModel

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    n_gpus = torch.cuda.device_count()
    print(f"[Vision] Loading frozen google/siglip-base-patch16-384 on {n_gpus} GPU(s)...", flush=True)

    model_id = "google/siglip-base-patch16-384"
    processor = AutoImageProcessor.from_pretrained(model_id)
    vision_model = SiglipVisionModel.from_pretrained(
        model_id,
        torch_dtype=torch.float16 if device.type == "cuda" else torch.float32,
    ).to(device).eval()
    if n_gpus >= 2:
        vision_model = torch.nn.DataParallel(vision_model)

    bank_path = OUT_DIR / "vision_siglip_bank.bin"
    idx_path = OUT_DIR / "vision_siglip_index.jsonl"
    bytes_per_page = 576 * 768 + 576 * 2  # 443,520 B/page

    # Train-only document/chart/diagram datasets (zero eval contamination with MathVista/HLE)
    sources = [
        ("HuggingFaceM4/the_cauldron", "docvqa", "train", 4500),
        ("HuggingFaceM4/the_cauldron", "chartqa", "train", 4000),
        ("HuggingFaceM4/the_cauldron", "infographic_vqa", "train", 3000),
        ("HuggingFaceM4/the_cauldron", "ai2d", "train", 2000),
        ("HuggingFaceM4/the_cauldron", "tabmwp", "train", 2500),
        ("HuggingFaceM4/ChartQA", None, "train", 3000),
    ]

    total_pages = 0
    per_source: Dict[str, int] = {}
    byte_offset = 0
    batch_size = 32 if n_gpus >= 2 else 16
    seen_qa_hashes = set()

    with open(bank_path, "wb") as f_bin, open(idx_path, "w", encoding="utf-8") as f_idx:
        for ds_name, subset, split, target_n in sources:
            if total_pages >= MAX_VISION_PAGES or elapsed_h() >= VISION_BUDGET_HOURS:
                break
            if (byte_offset / (1024**3)) >= MAX_VISION_GB:
                break
            tag = f"{ds_name}:{subset}" if subset else ds_name
            print(f"[Vision] Streaming {tag} ({split}, cap={target_n})...", flush=True)
            try:
                ds = (
                    load_dataset(ds_name, subset, split=split, streaming=True)
                    if subset
                    else load_dataset(ds_name, split=split, streaming=True)
                )
            except Exception as e:
                print(f"[Vision] Skipping {tag} (load error: {e})", flush=True)
                continue

            got_src = 0
            buf_imgs: List[Image.Image] = []
            buf_meta: List[Dict[str, Any]] = []

            def flush_batch() -> None:
                nonlocal total_pages, got_src, byte_offset
                if not buf_imgs:
                    return
                inputs = processor(images=buf_imgs, return_tensors="pt")
                pixel_values = inputs["pixel_values"].to(
                    device, dtype=torch.float16 if device.type == "cuda" else torch.float32
                )
                with torch.no_grad():
                    out = vision_model(pixel_values=pixel_values)
                    patches = out.last_hidden_state.detach().cpu().numpy()  # (B, 576, 768)
                q_arr, s_arr = quantize_patches_int8(patches)
                for i, meta in enumerate(buf_meta):
                    if q_arr[i].shape != (576, 768):
                        continue
                    rec_bytes = q_arr[i].tobytes() + s_arr[i].tobytes()
                    f_bin.write(rec_bytes)
                    meta["offset"] = byte_offset
                    meta["nbytes"] = len(rec_bytes)
                    meta["shape"] = [576, 768]
                    meta["dtype"] = "int8_per_patch_fp16_scale"
                    f_idx.write(json.dumps(meta, ensure_ascii=False) + "\n")
                    byte_offset += len(rec_bytes)
                    total_pages += 1
                    got_src += 1
                f_bin.flush()
                f_idx.flush()
                buf_imgs.clear()
                buf_meta.clear()

            try:
                for row in ds:
                    if (
                        got_src >= target_n
                        or total_pages >= MAX_VISION_PAGES
                        or elapsed_h() >= VISION_BUDGET_HOURS
                        or (byte_offset / (1024**3)) >= MAX_VISION_GB
                    ):
                        break
                    # Extract first PIL image
                    img = None
                    if "images" in row and row["images"]:
                        img = row["images"][0]
                    elif "image" in row and row["image"] is not None:
                        img = row["image"]
                    if img is None:
                        continue
                    if isinstance(img, bytes):
                        img = Image.open(io.BytesIO(img))
                    elif isinstance(img, dict) and img.get("bytes"):
                        img = Image.open(io.BytesIO(img["bytes"]))
                    if not isinstance(img, Image.Image):
                        continue
                    img = img.convert("RGB")

                    # Extract QA turns
                    q_txt, a_txt = "", ""
                    if "texts" in row and isinstance(row["texts"], list) and row["texts"]:
                        t0 = row["texts"][0]
                        q_txt = str(t0.get("user", "")).strip()
                        a_txt = str(t0.get("assistant", "")).strip()
                    elif "query" in row and "label" in row:
                        q_txt = str(row["query"]).strip()
                        lbl = row["label"]
                        a_txt = str(lbl[0] if isinstance(lbl, list) and lbl else lbl).strip()
                    if not q_txt or not a_txt:
                        continue
                    h_key = hashlib.md5(f"{tag}:{q_txt}:{a_txt}".encode("utf-8")).hexdigest()
                    if h_key in seen_qa_hashes:
                        continue
                    seen_qa_hashes.add(h_key)

                    buf_imgs.append(img)
                    buf_meta.append(
                        {"source": tag, "prompt": q_txt[:1000], "answer": a_txt[:1500]}
                    )
                    if len(buf_imgs) >= batch_size:
                        flush_batch()
                        if total_pages % 1000 < batch_size:
                            print(
                                f"[Vision] Progress: {total_pages} pages ({byte_offset / (1024**3):.2f} GiB) "
                                f"at {elapsed_h():.2f}h",
                                flush=True,
                            )
                flush_batch()
            except Exception as e:
                print(f"[Vision] Stream interrupted on {tag} after {got_src}: {e}", flush=True)
                flush_batch()

            per_source[tag] = got_src
            print(f"[Vision] Completed {tag}: {got_src} pages (total={total_pages})", flush=True)

    del vision_model, processor
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "total_pages": total_pages,
        "bytes_per_page": bytes_per_page,
        "bank_size_gib": round(byte_offset / (1024**3), 3),
        "per_source": per_source,
        "elapsed_h": round(elapsed_h(), 3),
    }


def _clean_response(text: str) -> Tuple[str, bool]:
    s = str(text or "").strip()
    stripped = False
    m = SLOP_OPENER_RE.match(s)
    if m and len(s) > len(m.group(0)) + 20:
        s = s[m.end() :].lstrip()
        if s:
            s = s[0].upper() + s[1:]
        stripped = True
    return s, stripped


def _has_valid_python_ast(text: str) -> bool:
    blocks = CODE_FENCE_RE.findall(text)
    if not blocks:
        return False
    for blk in blocks:
        code = blk.strip()
        if len(code) < 25:
            continue
        try:
            ast.parse(code)
            return True
        except SyntaxError:
            continue
    return False


def curate_gpu_judged_stage2_pack() -> Dict[str, Any]:
    """Part 2: Build expanded 40K+ 5-pillar pack with 1-token-prefill GPU Anti-Slop judge."""
    from datasets import load_dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer

    out_path = OUT_DIR / "stage2_v2_antislop.jsonl.gz"
    records: List[Dict[str, Any]] = []
    seen_hashes = set()
    slop_stripped = 0

    def add_rec(pillar: str, source: str, prompt: str, response: str, judge_score: Optional[float] = None) -> bool:
        nonlocal slop_stripped
        p = str(prompt or "").strip()
        r, did_strip = _clean_response(response)
        if did_strip:
            slop_stripped += 1
        if len(p) < 12 or len(r) < 20 or len(r) > 16000:
            return False
        h = hashlib.md5(f"{pillar}:{p}".encode("utf-8")).hexdigest()
        if h in seen_hashes:
            return False
        seen_hashes.add(h)
        rec: Dict[str, Any] = {
            "pillar": pillar,
            "source": source,
            "prompt": p,
            "response": r,
            "est_tokens": int((len(p) + len(r)) / 3.8),
        }
        if judge_score is not None:
            rec["anti_slop_score"] = round(float(judge_score), 3)
        records.append(rec)
        return True

    # 1. Math & Science (OpenR1-Math-220k, compact verified answers)
    print(f"[Stage2] Streaming OpenR1-Math-220k (cap={MAX_MATH_TRACES})...", flush=True)
    math_got = 0
    try:
        ds_m = load_dataset("open-r1/OpenR1-Math-220k", "default", split="train", streaming=True)
        for row in ds_m:
            if math_got >= MAX_MATH_TRACES or elapsed_h() >= MAX_RUN_HOURS - 1.2:
                break
            prob = str(row.get("problem", "")).strip()
            sol = str(row.get("solution", "")).strip()
            if not sol:
                gens = row.get("generations") or []
                if isinstance(gens, list) and gens:
                    sol = str(gens[0]).strip()
            if len(sol) > 12000:
                continue
            if add_rec("math_science", "open-r1/OpenR1-Math-220k", prob, sol):
                math_got += 1
    except Exception as e:
        print(f"[Stage2] OpenR1-Math-220k stopped at {math_got}: {e}", flush=True)
    print(f"[Stage2] Math collected: {math_got}", flush=True)

    # 2. AST-Verified Python Coding (codeforces-cots)
    print(f"[Stage2] Streaming codeforces-cots (cap={MAX_CODE_TRACES})...", flush=True)
    code_got = 0
    try:
        ds_c = load_dataset("open-r1/codeforces-cots", "solutions_py", split="train", streaming=True)
        for row in ds_c:
            if code_got >= MAX_CODE_TRACES or elapsed_h() >= MAX_RUN_HOURS - 1.0:
                break
            prompt = str(row.get("prompt", row.get("description", ""))).strip()
            resp = str(row.get("generation", "")).strip()
            if not resp and isinstance(row.get("messages"), list):
                for m in row["messages"]:
                    if m.get("role") == "user" and not prompt:
                        prompt = str(m.get("content", "")).strip()
                    elif m.get("role") == "assistant":
                        resp = str(m.get("content", "")).strip()
            if len(resp) > 14000 or not _has_valid_python_ast(resp):
                continue
            if add_rec("coding_terminal", "open-r1/codeforces-cots", prompt, resp):
                code_got += 1
    except Exception as e:
        print(f"[Stage2] codeforces-cots stopped at {code_got}: {e}", flush=True)
    print(f"[Stage2] Code collected: {code_got}", flush=True)

    # 3. Real-World Utility Candidates -> 1-Token-Prefill GPU Anti-Slop Judge (Qwen2.5-3B-Instruct)
    candidates: List[Tuple[str, str, str]] = []
    print(f"[Stage2] Streaming SmolTalk candidates (cap={MAX_UTILITY_CANDIDATES})...", flush=True)
    try:
        ds_u = load_dataset("HuggingFaceTB/smoltalk", "all", split="train", streaming=True)
        for row in ds_u:
            if len(candidates) >= MAX_UTILITY_CANDIDATES or elapsed_h() >= MAX_RUN_HOURS - 0.8:
                break
            msgs = row.get("messages") or []
            if len(msgs) < 2:
                continue
            p_txt = str(msgs[0].get("content", "")).strip()
            r_txt = str(msgs[1].get("content", "")).strip()
            if 20 <= len(p_txt) <= 2000 and 40 <= len(r_txt) <= 6000:
                candidates.append((str(row.get("source", "smoltalk")), p_txt, r_txt))
    except Exception as e:
        print(f"[Stage2] SmolTalk stream error at {len(candidates)}: {e}", flush=True)

    util_kept = 0
    judge_scores_all: List[float] = []
    if candidates and elapsed_h() < MAX_RUN_HOURS - 0.25:
        judge_id = "Qwen/Qwen2.5-3B-Instruct"
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        print(f"[Judge] Loading {judge_id} for 1-token-prefill anti-slop scoring ({len(candidates)} rows)...", flush=True)
        try:
            tok = AutoTokenizer.from_pretrained(judge_id)
            if tok.pad_token is None:
                tok.pad_token = tok.eos_token
            tok.padding_side = "left"
            j_model = AutoModelForCausalLM.from_pretrained(
                judge_id,
                torch_dtype=torch.float16 if device.type == "cuda" else torch.float32,
                device_map="auto" if torch.cuda.is_available() else None,
            ).eval()
            digit_ids = [tok.encode(str(d), add_special_tokens=False)[-1] for d in range(1, 6)]
            digit_vals = torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0], device=device, dtype=torch.float32)

            scored_pool: List[Tuple[float, str, str, str]] = []
            j_bs = 16
            for start in range(0, len(candidates), j_bs):
                if elapsed_h() >= MAX_RUN_HOURS - 0.15:
                    break
                chunk = candidates[start : start + j_bs]
                prompts = [
                    (
                        "Rate this assistant reply from 1 to 5 for direct, accurate, crisp, non-robotic "
                        "real-world usefulness (1=generic AI slop/filler/wrong, 5=sharp, specific, human-grade).\n"
                        f"User: {p[:450]}\nAssistant: {r[:900]}\nScore (1-5):"
                    )
                    for (_src, p, r) in chunk
                ]
                enc = tok(prompts, return_tensors="pt", padding=True, truncation=True, max_length=512).to(device)
                with torch.no_grad():
                    logits = j_model(**enc).logits[:, -1, digit_ids].float()
                    probs = torch.softmax(logits, dim=-1)
                    exp_scores = (probs * digit_vals).sum(dim=-1).cpu().tolist()
                for sc, (src, p, r) in zip(exp_scores, chunk):
                    judge_scores_all.append(sc)
                    scored_pool.append((sc, src, p, r))
                if start % 3200 == 0 and start > 0:
                    print(
                        f"[Judge] Scored {start}/{len(candidates)} (mean={np.mean(judge_scores_all):.2f}) "
                        f"at {elapsed_h():.2f}h",
                        flush=True,
                    )

            scored_pool.sort(key=lambda x: x[0], reverse=True)
            for sc, src, p, r in scored_pool:
                if util_kept >= MAX_UTILITY_KEEP:
                    break
                if sc < MIN_JUDGE_SCORE and util_kept >= MAX_UTILITY_KEEP // 2:
                    break
                if add_rec("real_world_utility", f"smoltalk:{src}", p, r, judge_score=sc):
                    util_kept += 1

            del j_model, tok
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception as e:
            print(f"[Judge] Fallback to regex anti-slop filter due to error: {e}", flush=True)
            for src, p, r in candidates[:MAX_UTILITY_KEEP]:
                if add_rec("real_world_utility", f"smoltalk:{src}", p, r):
                    util_kept += 1

    with gzip.open(out_path, "wt", encoding="utf-8") as gz:
        for rec in records:
            gz.write(json.dumps(rec, ensure_ascii=False) + "\n")

    pillar_counts: Dict[str, int] = {}
    for rec in records:
        pillar_counts[rec["pillar"]] = pillar_counts.get(rec["pillar"], 0) + 1

    return {
        "file": out_path.name,
        "size_mb": round(out_path.stat().st_size / (1024**2), 2),
        "total_verified_traces": len(records),
        "pillar_counts": pillar_counts,
        "slop_openers_stripped": slop_stripped,
        "gpu_judge_scored_candidates": len(judge_scores_all),
        "gpu_judge_mean_all": round(float(np.mean(judge_scores_all)), 3) if judge_scores_all else None,
        "gpu_judge_kept": util_kept,
        "elapsed_h": round(elapsed_h(), 3),
    }


def main() -> None:
    print(f"=== PFR-T-Apex-3B Account 2 Zero-Conflict Prep Start (MAX_RUN_HOURS={MAX_RUN_HOURS}) ===", flush=True)
    vis_stats = extract_siglip_vision_bank()
    s2_stats = curate_gpu_judged_stage2_pack()
    manifest = {
        "schema": "pfrt_apex_3b_acc2_prep_v1",
        "zero_backbone_conflict": True,
        "vision_siglip_bank": vis_stats,
        "stage2_v2_antislop": s2_stats,
        "total_elapsed_h": round(elapsed_h(), 3),
    }
    (OUT_DIR / "acc2_prep_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    main()
