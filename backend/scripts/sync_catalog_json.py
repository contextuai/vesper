"""
Daily Living Model Catalog Updater (SPEC-34).

Queries HuggingFace Hub for newly trending verified GGUF repositories,
selects the sweet-spot Q4_K_M quant (or best quantized fallback), extracts
real file sizes and LFS SHA-256 digests, and merges new entries over the
hand-curated `catalog/models.json` baseline without overwriting curated models.

Can update `catalog/models.json` in place OR generate a static GitHub Pages
bundle (`--site-dir _site`) containing `models.json`, `.nojekyll`, and `index.html`.

Usage (from repo root or backend/):
    python backend/scripts/sync_catalog_json.py
    python backend/scripts/sync_catalog_json.py --base catalog/models.json --site-dir _site --live-url https://contextuai.github.io/vesper/models.json
"""
from __future__ import annotations

import argparse
import copy
import html
import json
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import quote

import httpx

REPO_ROOT = Path(__file__).resolve().parents[2]
_BACKEND_DIR = str(REPO_ROOT / "backend")
if _BACKEND_DIR not in sys.path:
    sys.path.insert(0, _BACKEND_DIR)

from services.model_logos import (  # noqa: E402
    EXTERNAL_LOGO_URLS,
    get_external_logo_url,
    infer_model_family,
    is_stale_placeholder_logo,
)

CATALOG_PATH = REPO_ROOT / "catalog" / "models.json"
DEFAULT_LIVE_URL = "https://contextuai.github.io/vesper/models.json"

VERIFIED_ORG_AUTHORS = (
    # Trusted GGUF quantizers
    "unsloth",
    "bartowski",
    "ggml-org",
    "lmstudio-community",
    # Official AI Labs & Recursive Learning Orgs
    "Qwen",
    "google",
    "meta-models",
    "meta-llama",
    "deepseek-ai",
    "mistralai",
    "openai",
    "microsoft",
    "nvidia",
    "zai-org",
    "moonshotai",
    "stabilityai",
    "PaddlePaddle",
    "baidu",
    "RecursiveSI",
    "SakanaAI",
    "ibm-granite",
    "CohereLabs",
    "CohereForAI",
    "MiniMaxAI",
    "HuggingFaceTB",
    "LiquidAI",
    "allenai",
    "stepfun-ai",
    "internlm",
    "NousResearch",
    "tiiuae",
    "LGAI-EXAONE",
    "arcee-ai",
    "upstage",
    "01-ai",
)

VERIFIED_ORGS = tuple(org.lower() for org in VERIFIED_ORG_AUTHORS)

FAMILY_PROVIDERS: Dict[str, str] = {
    "qwen": "Qwen",
    "gemma": "Google",
    "codegemma": "Google",
    "llama": "Meta",
    "deepseek": "DeepSeek",
    "mistral": "Mistral AI",
    "phi": "Microsoft",
    "smollm": "HuggingFace",
    "nvidia": "NVIDIA",
    "cohere": "Cohere",
    "zhipu": "Zhipu AI",
    "moonshot": "Moonshot AI",
    "baidu": "Baidu",
    "stability": "Stability AI",
    "recursive": "RecursiveSI",
    "sakana": "Sakana AI",
    "minimax": "MiniMax",
    "yi": "01.AI",
    "internlm": "InternLM",
    "stepfun": "StepFun",
    "ibm": "IBM",
    "liquid": "Liquid AI",
    "allenai": "AI2",
    "nous": "Nous Research",
    "tii": "TII",
    "lgai": "LG AI Research",
    "arcee": "Arcee AI",
    "upstage": "Upstage",
    "openai": "OpenAI",
    "claude": "Anthropic",
}

_CANONICAL_BASE_ORG_PROVIDERS: Dict[str, str] = {
    "qwen": "Qwen",
    "google": "Google",
    "meta-models": "Meta",
    "meta-llama": "Meta",
    "deepseek-ai": "DeepSeek",
    "mistralai": "Mistral AI",
    "microsoft": "Microsoft",
    "nvidia": "NVIDIA",
    "zai-org": "Zhipu AI",
    "thudm": "Zhipu AI",
    "moonshotai": "Moonshot AI",
    "baidu": "Baidu",
    "paddlepaddle": "Baidu",
    "stabilityai": "Stability AI",
    "recursivesi": "RecursiveSI",
    "sakanaai": "Sakana AI",
    "ibm-granite": "IBM",
    "coherelabs": "Cohere",
    "cohereforai": "Cohere",
    "minimaxai": "MiniMax",
    "huggingfacetb": "HuggingFace",
    "liquidai": "Liquid AI",
    "allenai": "AI2",
    "stepfun-ai": "StepFun",
    "internlm": "InternLM",
    "nousresearch": "Nous Research",
    "tiiuae": "TII",
    "lgai-exaone": "LG AI Research",
    "arcee-ai": "Arcee AI",
    "upstage": "Upstage",
    "01-ai": "01.AI",
    "openai": "OpenAI",
    "anthropic": "Anthropic",
}

_QUANTIZER_ORGS = {"unsloth", "bartowski", "ggml-org", "lmstudio-community"}
_PROVIDER_ALIASES = {
    "alibaba qwen",
    "alibaba",
    "mistral",
    "meta ai",
    "meta-models",
    "meta-llama",
    "google deepmind",
    "zai-org",
    "thudm",
    "zhipu",
    "moonshotai",
    "stabilityai",
    "paddlepaddle",
    "ibm-granite",
    "coherelabs",
    "cohereforai",
    "huggingfacetb",
    "liquidai",
    "stepfun-ai",
    "nousresearch",
    "tiiuae",
    "lgai-exaone",
    "arcee-ai",
    "01-ai",
    "sakanaai",
}

ALLOWED_PIPELINES = {None, "", "text-generation", "image-text-to-text"}
DISALLOWED_TAGS = {
    "text-to-image",
    "text-to-video",
    "text-to-speech",
    "diffusers",
    "image-generation",
    "audio-to-audio",
    "automatic-speech-recognition",
    "feature-extraction",
    "sentence-similarity",
    "any-to-any",
    "audio-text-to-text",
    "image-text-to-video",
    "video-text-to-text",
    "speech-recognition",
    "ocr",
    "zero-shot-image-classification",
    "text-ranking",
    "reranker",
}

_NON_LLM_REPO_RE = re.compile(
    r"(?:^|[-_/])(asr|tts|audio|parakeet|diarization|whisper|paddleocr|ocr|embed|embedding|reranker|music)(?:[-_/0-9.]|$)",
    re.IGNORECASE,
)

QUANT_PREFERENCE = (
    "Q4_K_M",
    "Q4_K_XL",
    "Q4_K_L",
    "Q4_K_S",
    "Q4_K",
    "Q5_K_M",
    "Q5_K_XL",
    "Q5_K_S",
    "Q4_0",
    "Q4_1",
    "MXFP4",
    "NVFP4",
    "IQ4_XS",
    "IQ4_NL",
    "Q6_K",
    "Q6_K_XL",
    "Q8_0",
    "Q8_K_XL",
    "TQ2_0",
    "TQ1_0",
)

_QUANT_TOKEN_RE = re.compile(
    r"(?:^|[^a-z0-9])("
    r"Q4_K_XL|Q4_K_M|Q4_K_L|Q4_K_S|Q4_K|"
    r"Q5_K_XL|Q5_K_M|Q5_K_S|"
    r"Q6_K_XL|Q6_K|"
    r"Q8_K_XL|Q8_0|"
    r"Q4_0|Q4_1|MXFP4|NVFP4|IQ4_XS|IQ4_NL|Q3_K_M|Q2_K|TQ2_0|TQ1_0|BF16|F16|F32"
    r")(?:[^a-z0-9]|$)",
    re.IGNORECASE,
)
_SPLIT_SHARD_RE = re.compile(r"-(\d{5})-of-(\d{5})\.gguf$", re.IGNORECASE)
_BLOCKED_DIRS = {"mtp", "imatrix", "vocab", "draft", "dflash", "eagle"}
_SHA256_RE = re.compile(r"^[0-9a-fA-F]{64}$")

FAMILY_LOGOS = EXTERNAL_LOGO_URLS


def _infer_family(repo_id: str) -> str:
    return infer_model_family(repo_id)


def _infer_provider(
    family: str,
    repo_id: str,
    info: Optional[Dict[str, Any]] = None,
) -> str:
    """Map recognized model families or base_model metadata to canonical creator names."""
    if family in FAMILY_PROVIDERS:
        return FAMILY_PROVIDERS[family]

    card = info.get("cardData") if isinstance((info or {}).get("cardData"), dict) else {}
    base_model = card.get("base_model")
    if isinstance(base_model, list):
        base_model = base_model[0] if base_model else None
    if isinstance(base_model, str) and "/" in base_model:
        base_org = base_model.split("/", 1)[0].strip()
        if base_org and base_org.lower() not in _QUANTIZER_ORGS:
            return _CANONICAL_BASE_ORG_PROVIDERS.get(base_org.lower(), base_org)

    if "/" in repo_id:
        owner = repo_id.split("/", 1)[0].strip()
        if owner:
            return _CANONICAL_BASE_ORG_PROVIDERS.get(owner.lower(), owner)
    return "Community"


def _resolve_hf_creator_avatar(repo_id: str, info: Dict[str, Any]) -> Optional[str]:
    """Resolve creator org/user avatar from ``cardData.base_model`` (falling back to repo owner)."""
    card = info.get("cardData") if isinstance(info.get("cardData"), dict) else {}
    base_model = card.get("base_model")
    if isinstance(base_model, list):
        base_model = base_model[0] if base_model else None

    candidates: List[str] = []
    if isinstance(base_model, str) and "/" in base_model:
        candidates.append(base_model.split("/", 1)[0].strip())
    if "/" in repo_id:
        owner = repo_id.split("/", 1)[0].strip()
        if owner and owner not in candidates:
            candidates.append(owner)

    for org in candidates:
        for endpoint in (
            f"https://huggingface.co/api/organizations/{quote(org, safe='')}/avatar",
            f"https://huggingface.co/api/users/{quote(org, safe='')}/avatar",
        ):
            try:
                data = _http_get_json(endpoint, timeout=8.0, retries=1)
                avatar_url = data.get("avatarUrl") if isinstance(data, dict) else None
                if isinstance(avatar_url, str) and avatar_url.startswith("https://"):
                    return avatar_url
            except Exception:
                continue
    return None


def _infer_params(name: str) -> tuple[str, float]:
    m = re.search(r"(\d+(?:\.\d+)?)\s*[bB]\b", name)
    if not m:
        return "7B", 7.0
    val = float(m.group(1))
    label = f"{int(val)}B" if val.is_integer() else f"{val}B"
    return label, val


def _slugify(repo_id: str) -> str:
    base = repo_id.split("/")[-1].lower()
    base = re.sub(r"-gguf$", "", base)
    return re.sub(r"[^a-z0-9]+", "-", base).strip("-")[:48]


def _infer_quantization(filename: str) -> Optional[str]:
    stem = filename[:-5] if filename.lower().endswith(".gguf") else filename
    basename = stem.rsplit("/", 1)[-1]
    match = _QUANT_TOKEN_RE.search(basename)
    if not match and "/" in stem:
        match = _QUANT_TOKEN_RE.search(stem)
    if not match:
        return None
    return match.group(1).upper()


def _extract_size_and_sha256(sibling: Dict[str, Any]) -> Tuple[int, Optional[str]]:
    if not isinstance(sibling, dict):
        return 0, None
    lfs = sibling.get("lfs") if isinstance(sibling.get("lfs"), dict) else {}
    raw_size = sibling.get("size") or lfs.get("size") or 0
    try:
        size_bytes = max(0, int(raw_size))
    except (TypeError, ValueError):
        size_bytes = 0

    raw_sha = lfs.get("sha256")
    sha256: Optional[str] = None
    if isinstance(raw_sha, str):
        cleaned = raw_sha.strip()
        if _SHA256_RE.fullmatch(cleaned):
            sha256 = cleaned.lower()
    return size_bytes, sha256


def _is_valid_relative_path(filename: str) -> bool:
    if not filename or "\\" in filename or filename.startswith("/"):
        return False
    parts = filename.split("/")
    if any(p in ("", ".", "..") for p in parts):
        return False
    if any(p.lower() in _BLOCKED_DIRS for p in parts[:-1]):
        return False
    return True


def _is_candidate_gguf(filename: str) -> bool:
    if not _is_valid_relative_path(filename):
        return False
    base = filename.rsplit("/", 1)[-1].lower()
    if not base.endswith(".gguf"):
        return False
    for blocked in (
        "mmproj",
        "imatrix",
        "vocab",
        "draft",
        "mtp-",
        "dflash",
        "eagle-",
        "eagle2-",
        "eagle3-",
    ):
        if blocked in base:
            return False
    return True


def _pick_q4km(siblings: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    unsharded: List[Tuple[str, Dict[str, Any]]] = []
    shard_groups: Dict[Tuple[str, int], Dict[int, Dict[str, Any]]] = {}

    for sib in siblings or []:
        if not isinstance(sib, dict):
            continue
        rfilename = str(sib.get("rfilename") or "")
        if not _is_candidate_gguf(rfilename):
            continue

        shard_match = _SPLIT_SHARD_RE.search(rfilename)
        if shard_match:
            shard_idx = int(shard_match.group(1))
            total_shards = int(shard_match.group(2))
            if total_shards < 2 or shard_idx < 1 or shard_idx > total_shards:
                continue
            prefix = _SPLIT_SHARD_RE.sub("", rfilename).lower()
            shard_groups.setdefault((prefix, total_shards), {})[shard_idx] = sib
        else:
            quant = _infer_quantization(rfilename)
            if quant in QUANT_PREFERENCE:
                unsharded.append((quant, sib))

    candidates: List[Tuple[str, bool, Dict[str, Any]]] = [
        (quant, False, sib) for quant, sib in unsharded
    ]

    for (_prefix, total_shards), shard_map in shard_groups.items():
        if any(idx not in shard_map for idx in range(1, total_shards + 1)):
            continue
        shard1 = shard_map[1]
        rfilename1 = str(shard1.get("rfilename") or "")
        quant = _infer_quantization(rfilename1)
        if quant not in QUANT_PREFERENCE:
            continue
        total_size = sum(
            _extract_size_and_sha256(shard_map[idx])[0]
            for idx in range(1, total_shards + 1)
        )
        if total_size <= 0:
            continue
        merged_shard = copy.deepcopy(shard1)
        merged_shard["size"] = total_size
        merged_shard["shard_count"] = total_shards
        candidates.append((quant, True, merged_shard))

    for target_quant in QUANT_PREFERENCE:
        tier = [(is_sharded, sib) for q, is_sharded, sib in candidates if q == target_quant]
        if tier:
            def _sort_key(item: Tuple[bool, Dict[str, Any]]) -> Tuple[int, int, int]:
                is_sharded, sib = item
                rfn = str(sib.get("rfilename") or "")
                low = rfn.lower()
                is_subdir = 1 if "/" in rfn else 0
                is_ud = 1 if ("-ud-" in low or "/ud-" in low) else 0
                return (1 if is_sharded else 0, is_subdir, is_ud)

            return min(tier, key=_sort_key)[1]
    return None


def _pick_mmproj(siblings: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    mmproj_candidates: List[Dict[str, Any]] = []
    for sib in siblings or []:
        if not isinstance(sib, dict):
            continue
        rfilename = str(sib.get("rfilename") or "")
        if not _is_valid_relative_path(rfilename):
            continue
        base = rfilename.rsplit("/", 1)[-1].lower()
        if not base.endswith(".gguf") or "mmproj" not in base:
            continue
        if _SPLIT_SHARD_RE.search(base):
            continue
        mmproj_candidates.append(sib)

    if not mmproj_candidates:
        return None

    def _rank(sib: Dict[str, Any]) -> Tuple[int, int, int]:
        rfn = str(sib.get("rfilename") or "")
        low = rfn.rsplit("/", 1)[-1].lower()
        if "f16" in low and "bf16" not in low:
            tier = 3
        elif "bf16" in low:
            tier = 2
        elif "f32" in low:
            tier = 1
        else:
            tier = 0
        is_root = 0 if "/" in rfn else 1
        size_bytes, _ = _extract_size_and_sha256(sib)
        return (tier, is_root, -size_bytes)

    return max(mmproj_candidates, key=_rank)


def _build_request_headers(url: str) -> Dict[str, str]:
    headers = {
        "User-Agent": "Vesper-Catalog-Sync/1.0",
        "Accept": "application/json",
    }
    if url.startswith("https://huggingface.co/"):
        token = (os.getenv("HF_TOKEN") or "").strip()
        if token:
            headers["Authorization"] = f"Bearer {token}"
    return headers


def _http_get_json(
    url: str,
    params: Optional[Dict[str, Any]] = None,
    timeout: float = 15.0,
    retries: int = 3,
) -> Any:
    headers = _build_request_headers(url)
    last_exc: Optional[Exception] = None
    for attempt in range(retries):
        try:
            resp = httpx.get(url, params=params, headers=headers, timeout=timeout)
            if resp.status_code in (429, 500, 502, 503, 504) and attempt < retries - 1:
                time.sleep(min(2.0 ** attempt, 8.0))
                continue
            resp.raise_for_status()
            return resp.json()
        except httpx.HTTPStatusError as exc:
            last_exc = exc
            if exc.response is not None and exc.response.status_code in (429, 500, 502, 503, 504) and attempt < retries - 1:
                time.sleep(min(2.0 ** attempt, 8.0))
                continue
            raise
        except httpx.HTTPError as exc:
            last_exc = exc
            if attempt < retries - 1:
                time.sleep(min(2.0 ** attempt, 8.0))
                continue
            raise
    if last_exc is not None:
        raise last_exc
    raise RuntimeError(f"Failed to fetch JSON from {url}")


def _is_eligible_llm_repo(meta: Dict[str, Any]) -> bool:
    if not isinstance(meta, dict):
        return False
    if bool(meta.get("gated")) or bool(meta.get("private")) or bool(meta.get("disabled")):
        return False
    repo_id = str(meta.get("id") or meta.get("modelId") or "")
    if repo_id and _NON_LLM_REPO_RE.search(repo_id):
        return False
    pipeline_tag = meta.get("pipeline_tag")
    if pipeline_tag not in ALLOWED_PIPELINES:
        return False
    raw_tags = meta.get("tags") or []
    tags = {str(t).strip().lower() for t in raw_tags if isinstance(t, str)}
    if tags & DISALLOWED_TAGS:
        return False
    return True


def _is_valid_catalog_entry(entry: Any) -> bool:
    return (
        isinstance(entry, dict)
        and bool(entry.get("id"))
        and bool(entry.get("name"))
        and bool(entry.get("hf_repo"))
        and bool(entry.get("hf_filename"))
    )


def _fetch_candidate_repos(limit: int) -> List[Dict[str, Any]]:
    """Query global trending + each verified org on HuggingFace and merge by trendingScore."""
    by_repo: Dict[str, Dict[str, Any]] = {}
    global_exc: Optional[Exception] = None
    global_succeeded = False

    def _merge(items: Any) -> None:
        if not isinstance(items, list):
            return
        for item in items:
            if not isinstance(item, dict):
                continue
            rid = str(item.get("id") or "").strip()
            if not rid:
                continue
            key = rid.lower()
            existing = by_repo.get(key)
            if existing is None:
                by_repo[key] = item
            else:
                new_score = float(item.get("trendingScore") or 0.0)
                old_score = float(existing.get("trendingScore") or 0.0)
                if new_score > old_score:
                    by_repo[key] = item

    try:
        global_items = _http_get_json(
            "https://huggingface.co/api/models",
            params={"filter": "gguf", "sort": "trendingScore", "limit": max(limit, 100)},
            timeout=20.0,
        )
        _merge(global_items)
        global_succeeded = True
    except Exception as exc:
        global_exc = exc

    org_limit = min(max(limit, 15), 30)
    org_succeeded = False

    def _fetch_org(org: str) -> Any:
        return _http_get_json(
            "https://huggingface.co/api/models",
            params={"author": org, "filter": "gguf", "sort": "trendingScore", "limit": org_limit},
            timeout=15.0,
        )

    with ThreadPoolExecutor(max_workers=6) as executor:
        futures = {executor.submit(_fetch_org, org): org for org in VERIFIED_ORG_AUTHORS}
        for fut in as_completed(futures):
            try:
                _merge(fut.result())
                org_succeeded = True
            except Exception:
                continue

    if not global_succeeded and not org_succeeded and global_exc is not None:
        raise global_exc

    def _candidate_rank(item: Dict[str, Any]) -> Tuple[int, float, int]:
        rid = str(item.get("id") or "")
        owner = rid.split("/", 1)[0].lower() if "/" in rid else ""
        fam = _infer_family(rid)
        is_priority = 1 if (fam != "custom" or (owner and owner not in _QUANTIZER_ORGS)) else 0
        return (
            is_priority,
            float(item.get("trendingScore") or 0.0),
            int(item.get("downloads") or 0),
        )

    merged = list(by_repo.values())
    merged.sort(key=_candidate_rank, reverse=True)
    return merged


def _fetch_live_models(live_url: str) -> List[Dict[str, Any]]:
    try:
        data = _http_get_json(live_url, timeout=10.0, retries=2)
    except Exception:
        return []
    if isinstance(data, dict) and isinstance(data.get("models"), list):
        return [m for m in data["models"] if _is_valid_catalog_entry(m)]
    if isinstance(data, list):
        return [m for m in data if _is_valid_catalog_entry(m)]
    return []


def _render_site_html(payload: Dict[str, Any], baseline_ids: Optional[set[str]] = None) -> str:
    updated_at = html.escape(str(payload.get("updated_at") or ""))
    models = payload.get("models") or []
    curated = baseline_ids or set()
    rows_html: List[str] = []
    for model in models:
        mid = str(model.get("id") or "")
        name = html.escape(str(model.get("name") or mid))
        provider = html.escape(str(model.get("provider") or ""))
        params = html.escape(str(model.get("parameter_size") or ""))
        quant = html.escape(str(model.get("quantization") or "Q4_K_M"))
        size_gb = html.escape(f"{float(model.get('size_gb') or 0):.2f} GB")
        raw_sha = str(model.get("sha256") or "")
        sha_display = html.escape(raw_sha[:12] if raw_sha else "—")
        hf_repo = str(model.get("hf_repo") or "")
        hf_repo_esc = html.escape(hf_repo)
        hf_href = html.escape(f"https://huggingface.co/{quote(hf_repo, safe='/-_.')}")
        badge = "Curated" if (mid in curated or not model.get("is_new")) else "Trending"
        rows_html.append(
            "<tr>"
            f"<td><strong>{name}</strong></td>"
            f"<td>{provider}</td>"
            f"<td>{params}</td>"
            f"<td><code>{quant}</code></td>"
            f"<td>{size_gb}</td>"
            f"<td><code>{sha_display}</code></td>"
            f"<td><a href=\"{hf_href}\" rel=\"noopener noreferrer\">{hf_repo_esc}</a></td>"
            f"<td>{badge}</td>"
            "</tr>"
        )

    tbody = "\n      ".join(rows_html)
    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Vesper Living Model Catalog</title>
  <style>
    :root {{ color-scheme: light dark; font-family: system-ui, -apple-system, sans-serif; }}
    body {{ max-width: 1080px; margin: 2rem auto; padding: 0 1.25rem; line-height: 1.5; }}
    h1 {{ margin-bottom: 0.25rem; }}
    .meta {{ color: #6b7280; margin-bottom: 1.5rem; font-size: 0.95rem; }}
    table {{ width: 100%; border-collapse: collapse; font-size: 0.9rem; }}
    th, td {{ text-align: left; padding: 0.6rem 0.75rem; border-bottom: 1px solid rgba(128,128,128,0.25); }}
    th {{ font-weight: 600; }}
    code {{ font-size: 0.85em; }}
  </style>
</head>
<body>
  <h1>Vesper Living Model Catalog</h1>
  <p class="meta">
    Updated: <code>{updated_at}</code> &middot;
    Models: <strong>{len(models)}</strong> &middot;
    JSON Manifest: <a href="./models.json"><code>models.json</code></a>
  </p>
  <table>
    <thead>
      <tr>
        <th>Model</th>
        <th>Provider</th>
        <th>Params</th>
        <th>Quant</th>
        <th>Size</th>
        <th>SHA-256</th>
        <th>HuggingFace Repo</th>
        <th>Tier</th>
      </tr>
    </thead>
    <tbody>
      {tbody}
    </tbody>
  </table>
</body>
</html>
"""


def sync_catalog(
    limit: int = 30,
    max_new: int = 5,
    base_path: Optional[Path] = None,
    output_path: Optional[Path] = None,
    live_url: Optional[str] = None,
    max_trending: int = 25,
    site_dir: Optional[Path] = None,
) -> int:
    baseline_file = Path(base_path) if base_path is not None else CATALOG_PATH
    payload = json.loads(baseline_file.read_text(encoding="utf-8"))
    baseline_models: List[Dict[str, Any]] = [
        copy.deepcopy(m)
        for m in (payload.get("models") or [])
        if isinstance(m, dict) and m.get("id")
    ]

    baseline_ids = {str(m["id"]) for m in baseline_models}
    seen_ids = set(baseline_ids)
    seen_repos = {
        str(m.get("hf_repo") or "").lower()
        for m in baseline_models
        if m.get("hf_repo")
    }

    trending_models: List[Dict[str, Any]] = []
    if live_url:
        for live_entry in _fetch_live_models(live_url):
            mid = str(live_entry["id"])
            repo_raw = str(live_entry.get("hf_repo") or "")
            repo_low = repo_raw.lower()
            if not _is_candidate_gguf(str(live_entry.get("hf_filename") or "")):
                continue
            if repo_raw and _NON_LLM_REPO_RE.search(repo_raw):
                continue
            if mid in seen_ids or repo_low in seen_repos:
                continue
            cleaned = copy.deepcopy(live_entry)
            inferred_fam = _infer_family(
                " ".join(str(cleaned.get(k) or "") for k in ("id", "name", "hf_repo"))
            )
            if inferred_fam != "custom":
                cleaned["family"] = inferred_fam
                if is_stale_placeholder_logo(cleaned.get("logo_url")):
                    cleaned["logo_url"] = get_external_logo_url(inferred_fam)
                cur_prov = str(cleaned.get("provider") or "").strip().lower()
                if (
                    not cur_prov
                    or cur_prov in _QUANTIZER_ORGS
                    or cur_prov in _PROVIDER_ALIASES
                ):
                    canonical_prov = FAMILY_PROVIDERS.get(inferred_fam)
                    if canonical_prov:
                        cleaned["provider"] = canonical_prov
            trending_models.append(cleaned)
            seen_ids.add(mid)
            seen_repos.add(repo_low)

    repos = _fetch_candidate_repos(limit)

    added = 0
    for item in repos:
        if added >= max_new:
            break
        if not isinstance(item, dict):
            continue
        repo_id = str(item.get("id") or "")
        owner = repo_id.split("/")[0].lower() if "/" in repo_id else ""
        if owner not in VERIFIED_ORGS or repo_id.lower() in seen_repos:
            continue
        if not _is_eligible_llm_repo(item):
            continue

        try:
            info = _http_get_json(
                f"https://huggingface.co/api/models/{repo_id}",
                params={"blobs": "true"},
                timeout=15.0,
            )
        except Exception:
            continue
        if not _is_eligible_llm_repo(info):
            continue

        chosen = _pick_q4km(info.get("siblings") or [])
        if not chosen:
            continue

        filename = str(chosen["rfilename"])
        quantization = _infer_quantization(filename)
        if not quantization:
            continue

        size_bytes, sha256 = _extract_size_and_sha256(chosen)
        if size_bytes <= 0:
            continue
        size_gb = round(size_bytes / (1024 ** 3), 2)
        if size_gb < 0.3 or size_gb > 64.0:
            continue

        quant_suffix = re.sub(r"[^a-z0-9]+", "", quantization.lower())
        mid = f"{_slugify(repo_id)}-{quant_suffix}"
        if mid in seen_ids:
            continue

        fam = _infer_family(repo_id)
        provider = _infer_provider(fam, repo_id, info)
        param_str, param_num = _infer_params(repo_id)
        ram_req = max(2, int(round(size_gb * 1.25)))
        display_name = repo_id.split("/")[-1].replace("-GGUF", "").replace("_", " ").replace("-", " ")
        now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        raw_mod = str(info.get("lastModified") or item.get("lastModified") or info.get("createdAt") or now_iso)
        released_at = raw_mod[:10] if len(raw_mod) >= 10 else now_iso[:10]

        mmproj_sib = _pick_mmproj(info.get("siblings") or [])
        supports_vision = bool(
            mmproj_sib is not None
            or info.get("pipeline_tag") == "image-text-to-text"
            or "vl" in repo_id.lower()
            or "vision" in repo_id.lower()
        )
        categories = ["general", "vision"] if supports_vision else ["general"]
        if fam in ("recursive", "sakana") and "recursive" not in categories:
            categories.append("recursive")

        logo_url = (
            get_external_logo_url(fam)
            if fam != "custom"
            else (_resolve_hf_creator_avatar(repo_id, info) or get_external_logo_url("smollm"))
        )

        entry: Dict[str, Any] = {
            "id": mid,
            "name": display_name[:52],
            "family": fam,
            "provider": provider,
            "parameter_size": param_str,
            "parameter_count": param_num,
            "size_gb": size_gb,
            "ram_required_gb": ram_req,
            "ram_recommended_gb": ram_req + 4,
            "categories": categories,
            "description": f"Trending verified GGUF from {repo_id} ({param_str}).",
            "hf_repo": repo_id,
            "hf_filename": filename,
            "logo_url": logo_url,
            "quantization": quantization,
            "context_window": 32768,
            "supports_vision": supports_vision,
            "supports_tools": True,
            "quality_tier": "great",
            "speed_tier": "fast" if param_num <= 9 else "medium",
            "chat_template": "chatml",
            "is_new": True,
            "released_at": released_at,
            "added_at": now_iso,
        }
        if sha256:
            entry["sha256"] = sha256
        if mmproj_sib is not None:
            entry["mmproj_filename"] = str(mmproj_sib["rfilename"])
            _, mmproj_sha256 = _extract_size_and_sha256(mmproj_sib)
            if mmproj_sha256:
                entry["mmproj_sha256"] = mmproj_sha256

        trending_models.append(entry)
        seen_ids.add(mid)
        seen_repos.add(repo_id.lower())
        added += 1

    if max_trending == 0:
        trending_models = []
    elif max_trending > 0 and len(trending_models) > max_trending:
        trending_models = trending_models[-max_trending:]

    existing_models = baseline_models + trending_models

    resolved_output = Path(output_path) if output_path is not None else None
    resolved_site = Path(site_dir) if site_dir is not None else None
    writing_separate_target = (
        resolved_site is not None
        or (resolved_output is not None and resolved_output.resolve() != baseline_file.resolve())
    )

    if added > 0 or writing_separate_target:
        payload["updated_at"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        payload["models"] = existing_models

    serialized = json.dumps(payload, indent=2) + "\n"

    if resolved_site is not None:
        resolved_site.mkdir(parents=True, exist_ok=True)
        site_json_path = resolved_site / "models.json"
        site_json_path.write_text(serialized, encoding="utf-8")
        (resolved_site / ".nojekyll").write_text("", encoding="utf-8")
        (resolved_site / "index.html").write_text(
            _render_site_html(payload, baseline_ids=baseline_ids),
            encoding="utf-8",
        )
        if resolved_output is not None and resolved_output.resolve() != site_json_path.resolve():
            resolved_output.parent.mkdir(parents=True, exist_ok=True)
            resolved_output.write_text(serialized, encoding="utf-8")
    elif resolved_output is not None:
        if added > 0 or resolved_output.resolve() != baseline_file.resolve():
            resolved_output.parent.mkdir(parents=True, exist_ok=True)
            resolved_output.write_text(serialized, encoding="utf-8")
    elif added > 0:
        baseline_file.write_text(serialized, encoding="utf-8")

    print(f"Catalog sync complete: +{added} new models (total={len(existing_models)})")
    return added


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Sync Vesper Living Model Catalog")
    parser.add_argument("--base", type=Path, default=None, help="Path to baseline models.json")
    parser.add_argument("--output", type=Path, default=None, help="Output models.json path")
    parser.add_argument("--site-dir", type=Path, default=None, help="Static site directory to populate")
    parser.add_argument("--live-url", type=str, default=None, help="Existing live models.json URL to merge")
    parser.add_argument("--limit", type=int, default=30, help="HF trending query limit")
    parser.add_argument("--max-new", type=int, default=5, help="Max newly discovered models to add per run")
    parser.add_argument("--max-trending", type=int, default=25, help="Max retained non-baseline models")
    args = parser.parse_args(argv)

    sync_catalog(
        limit=args.limit,
        max_new=args.max_new,
        base_path=args.base,
        output_path=args.output,
        live_url=args.live_url,
        max_trending=args.max_trending,
        site_dir=args.site_dir,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
