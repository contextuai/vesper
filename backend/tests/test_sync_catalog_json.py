"""Unit tests for backend/scripts/sync_catalog_json.py (Living Model Catalog sync & GitHub Pages export)."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import httpx
import pytest

from scripts import sync_catalog_json as sc


class _FakeResponse:
    def __init__(self, status_code: int, payload: Any):
        self.status_code = status_code
        self._payload = payload
        self.request = httpx.Request("GET", "https://example.test")

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise httpx.HTTPStatusError(
                f"HTTP {self.status_code}",
                request=self.request,
                response=httpx.Response(self.status_code, request=self.request),
            )

    def json(self) -> Any:
        return self._payload


def test_extract_size_and_sha256():
    valid_sha = "A" * 64
    size, sha = sc._extract_size_and_sha256(
        {"rfilename": "model-Q4_K_M.gguf", "size": 5_000_000_000, "lfs": {"sha256": valid_sha, "size": 5_000_000_000}}
    )
    assert size == 5_000_000_000
    assert sha == "a" * 64

    # Fallback to lfs.size when top-level size is absent, reject invalid sha256
    size2, sha2 = sc._extract_size_and_sha256(
        {"rfilename": "model-Q4_K_M.gguf", "lfs": {"size": 2_500_000_000, "sha256": "not-a-sha"}}
    )
    assert size2 == 2_500_000_000
    assert sha2 is None

    # Missing size -> 0
    size3, sha3 = sc._extract_size_and_sha256({"rfilename": "model-Q4_K_M.gguf"})
    assert size3 == 0
    assert sha3 is None


def test_pick_q4km_and_infer_quantization():
    assert sc._infer_quantization("Qwen3-8B-Q4_K_M.gguf") == "Q4_K_M"
    assert sc._infer_quantization("google_gemma-3-12b-it-Q5_K_M.gguf") == "Q5_K_M"
    assert sc._infer_quantization("Model-BF16.gguf") == "BF16"
    assert sc._infer_quantization("medgemma-2-26B-A4B-it-UD-Q4_K_XL.gguf") == "Q4_K_XL"
    assert sc._infer_quantization("Q5_K_XL/Model-00001-of-00002.gguf") == "Q5_K_XL"

    # Ignores mmproj and MTP/ subdirectories; prefers unsharded Q4_K_M over sharded
    siblings = [
        {"rfilename": "mmproj-model-f16.gguf", "size": 800_000_000},
        {"rfilename": "MTP/mtp-model-Q4_K_M.gguf", "size": 2_000_000_000},
        {"rfilename": "Model-Q4_K_M-00001-of-00003.gguf", "size": 2_000_000_000},
        {"rfilename": "Model-Q4_K_M-00002-of-00003.gguf", "size": 2_000_000_000},
        {"rfilename": "Model-Q4_K_M-00003-of-00003.gguf", "size": 1_000_000_000},
        {"rfilename": "Model-Q5_K_M.gguf", "size": 6_000_000_000},
        {"rfilename": "Model-Q4_K_M.gguf", "size": 5_000_000_000},
    ]
    picked = sc._pick_q4km(siblings)
    assert picked is not None
    assert picked["rfilename"] == "Model-Q4_K_M.gguf"

    # Supports complete sharded + subdirectory GGUFs and sums all shard sizes
    sharded_subdir = [
        {"rfilename": "MTP/mtp-Model-Q4_K_M.gguf", "size": 2_000_000_000},
        {
            "rfilename": "UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf",
            "size": 11_000_000_000,
            "lfs": {"size": 11_000_000_000, "sha256": "1" * 64},
        },
        {
            "rfilename": "UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf",
            "size": 10_000_000_000,
            "lfs": {"size": 10_000_000_000, "sha256": "2" * 64},
        },
    ]
    picked_sharded = sc._pick_q4km(sharded_subdir)
    assert picked_sharded is not None
    assert picked_sharded["rfilename"] == "UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf"
    total_size, shard1_sha = sc._extract_size_and_sha256(picked_sharded)
    assert total_size == 21_000_000_000
    assert shard1_sha == "1" * 64

    # Incomplete shard set must not be picked
    incomplete_shards = [
        {"rfilename": "UD-Q4_K_M/Model-Q4_K_M-00001-of-00002.gguf", "size": 11_000_000_000},
    ]
    assert sc._pick_q4km(incomplete_shards) is None

    # Falls back to Q5_K_M with accurate quant label when Q4_K_* not present
    fallback_siblings = [
        {"rfilename": "MTP/mtp-Model-Q4_K_M.gguf", "size": 2_000_000_000},
        {"rfilename": "Model-BF16.gguf", "size": 16_000_000_000},
        {"rfilename": "Model-Q5_K_M.gguf", "size": 6_500_000_000},
    ]
    fallback = sc._pick_q4km(fallback_siblings)
    assert fallback is not None
    assert fallback["rfilename"] == "Model-Q5_K_M.gguf"
    assert sc._infer_quantization(fallback["rfilename"]) == "Q5_K_M"

    # Returns None for BF16-only / unquantized repos
    bf16_only = [
        {"rfilename": "Model-BF16.gguf", "size": 16_000_000_000},
        {"rfilename": "Model-F16.gguf", "size": 16_000_000_000},
        {"rfilename": "mmproj-Q4_K_M.gguf", "size": 500_000_000},
    ]
    assert sc._pick_q4km(bf16_only) is None


def test_sync_catalog_merges_live_filters_non_llm_and_renders_site(tmp_path: Path, monkeypatch):
    baseline_path = tmp_path / "models.json"
    baseline_models: List[Dict[str, Any]] = [
        {
            "id": "curated-qwen3-8b-q4km",
            "name": "Curated Qwen3 8B",
            "family": "qwen",
            "provider": "Alibaba Qwen",
            "parameter_size": "8B",
            "parameter_count": 8.0,
            "size_gb": 5.0,
            "ram_required_gb": 7,
            "ram_recommended_gb": 10,
            "categories": ["general", "coding"],
            "description": "Hand-curated entry",
            "hf_repo": "Qwen/Qwen3-8B-GGUF",
            "hf_filename": "Qwen3-8B-Q4_K_M.gguf",
            "quantization": "Q4_K_M",
            "is_new": False,
        }
    ]
    baseline_path.write_text(
        json.dumps({"schema_version": 1, "updated_at": "2026-11-15T00:00:00Z", "models": baseline_models}),
        encoding="utf-8",
    )

    live_url = "https://contextuai.github.io/vesper/models.json"
    site_dir = tmp_path / "_site"

    valid_sha_qwen = "b" * 64
    valid_sha_gemma = "c" * 64
    size_15gb = int(15.5 * (1024 ** 3))
    size_8gb = int(8.25 * (1024 ** 3))

    def fake_get(url: str, params=None, headers=None, timeout=None):
        if url == live_url:
            return _FakeResponse(
                200,
                {
                    "schema_version": 1,
                    "models": [
                        # Baseline duplicate should be skipped cleanly
                        baseline_models[0],
                        # Old live trending entries (cap test: keep newest)
                        {
                            "id": "older-live-1",
                            "name": "Older Live 1",
                            "hf_repo": "bartowski/Older-1-GGUF",
                            "hf_filename": "Older-1-Q4_K_M.gguf",
                            "size_gb": 4.2,
                            "quantization": "Q4_K_M",
                            "is_new": True,
                        },
                        {
                            "id": "recent-live-2",
                            "name": "Recent Live <script>alert(1)</script>",
                            "hf_repo": "bartowski/Recent-2-GGUF",
                            "hf_filename": "Recent-2-Q4_K_M.gguf",
                            "size_gb": 6.1,
                            "quantization": "Q4_K_M",
                            "is_new": True,
                        },
                    ],
                },
            )
        if url == "https://huggingface.co/api/models":
            return _FakeResponse(
                200,
                [
                    {"id": "unverified/Random-Model-GGUF"},
                    {"id": "unsloth/Gated-Model-7B-GGUF"},
                    {"id": "unsloth/MiniMax-H3-Image-GGUF", "pipeline_tag": "text-to-image"},
                    {"id": "unsloth/Mtp-Only-Model-GGUF"},
                    {"id": "unsloth/Qwen3.8-27B-GGUF", "pipeline_tag": "text-generation"},
                    {"id": "bartowski/gemma-3-12b-vl-GGUF", "pipeline_tag": "image-text-to-text"},
                ],
            )
        if url == "https://huggingface.co/api/models/unsloth/Gated-Model-7B-GGUF":
            assert params == {"blobs": "true"}
            return _FakeResponse(
                200,
                {
                    "gated": "manual",
                    "pipeline_tag": "text-generation",
                    "siblings": [{"rfilename": "Gated-Q4_K_M.gguf", "size": size_8gb}],
                },
            )
        if url == "https://huggingface.co/api/models/unsloth/Mtp-Only-Model-GGUF":
            return _FakeResponse(
                200,
                {
                    "gated": False,
                    "pipeline_tag": "text-generation",
                    "siblings": [
                        {"rfilename": "MTP/mtp-Model-Q4_K_M.gguf", "size": size_8gb},
                        {"rfilename": "Model-BF16.gguf", "size": size_15gb},
                    ],
                },
            )
        if url == "https://huggingface.co/api/models/unsloth/Qwen3.8-27B-GGUF":
            assert params == {"blobs": "true"}
            return _FakeResponse(
                200,
                {
                    "gated": False,
                    "pipeline_tag": "text-generation",
                    "tags": ["gguf", "qwen3"],
                    "siblings": [
                        {"rfilename": "MTP/mtp-Qwen3.8-27B-Q4_K_M.gguf", "size": 2_000_000_000},
                        {
                            "rfilename": "Qwen3.8-27B-UD-Q4_K_M.gguf",
                            "size": size_15gb,
                            "lfs": {"size": size_15gb, "sha256": valid_sha_qwen},
                        },
                    ],
                },
            )
        if url == "https://huggingface.co/api/models/bartowski/gemma-3-12b-vl-GGUF":
            assert params == {"blobs": "true"}
            return _FakeResponse(
                200,
                {
                    "gated": False,
                    "pipeline_tag": "image-text-to-text",
                    "tags": ["gguf"],
                    "siblings": [
                        {"rfilename": "mmproj-model-f16.gguf", "size": 900_000_000},
                        {
                            "rfilename": "gemma-3-12b-vl-Q5_K_M.gguf",
                            "lfs": {"size": size_8gb, "sha256": valid_sha_gemma},
                        },
                    ],
                },
            )
        raise AssertionError(f"Unexpected HTTP GET: {url}")

    monkeypatch.setattr(httpx, "get", fake_get)

    added = sc.sync_catalog(
        limit=25,
        max_new=5,
        base_path=baseline_path,
        live_url=live_url,
        max_trending=3,
        site_dir=site_dir,
    )
    assert added == 2

    # Curated baseline file stays untouched on disk
    orig_baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
    assert len(orig_baseline["models"]) == 1

    # Generated static bundle exists
    manifest_file = site_dir / "models.json"
    nojekyll_file = site_dir / ".nojekyll"
    index_file = site_dir / "index.html"
    assert manifest_file.is_file()
    assert nojekyll_file.is_file()
    assert index_file.is_file()

    out = json.loads(manifest_file.read_text(encoding="utf-8"))
    # 1 baseline + capped 3 trending (recent-live-2, Qwen3.8-27B, gemma-3-12b-vl)
    out_ids = [m["id"] for m in out["models"]]
    assert out_ids[0] == "curated-qwen3-8b-q4km"
    assert "older-live-1" not in out_ids
    assert "recent-live-2" in out_ids
    assert len(out["models"]) == 4

    by_id = {m["id"]: m for m in out["models"]}
    qwen_entry = by_id["qwen3-8-27b-q4km"]
    assert qwen_entry["size_gb"] == 15.5
    assert qwen_entry["quantization"] == "Q4_K_M"
    assert qwen_entry["sha256"] == valid_sha_qwen
    assert qwen_entry["provider"] == "Qwen"
    assert qwen_entry["supports_vision"] is False

    gemma_entry = by_id["gemma-3-12b-vl-q5km"]
    assert gemma_entry["size_gb"] == 8.25
    assert gemma_entry["quantization"] == "Q5_K_M"
    assert gemma_entry["sha256"] == valid_sha_gemma
    assert gemma_entry["provider"] == "Google"
    assert gemma_entry["supports_vision"] is True
    assert gemma_entry["mmproj_filename"] == "mmproj-model-f16.gguf"
    assert "vision" in gemma_entry["categories"]

    # Ensure index.html escapes HTML from model names/metadata and distinguishes tiers
    html_text = index_file.read_text(encoding="utf-8")
    assert "<script>alert(1)</script>" not in html_text
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in html_text
    assert "<td>Curated</td>" in html_text
    assert "<td>Trending</td>" in html_text
    assert "./models.json" in html_text


def test_resolve_local_logo_url_and_creator_avatar(monkeypatch):
    from services.model_logos import resolve_local_logo_url

    # Qwen & Gemma 4 always resolve to bundled official SVGs (even overriding stale simpleicons)
    assert resolve_local_logo_url({
        "id": "qwen3-8b",
        "name": "Qwen 3 8B",
        "family": "qwen",
        "logo_url": "https://cdn.simpleicons.org/alibabacloud/FF6A00",
    }) == "/model-logos/qwen.svg"
    assert resolve_local_logo_url({
        "id": "gemma4-e4b",
        "name": "Gemma 4 E4B",
        "family": "gemma",
        "logo_url": "https://cdn.simpleicons.org/googlegemini/4285F4",
    }) == "/model-logos/gemma.svg"

    # Custom/unknown family keeps HF creator avatar URL
    custom_avatar = "https://cdn-avatars.huggingface.co/v1/production/uploads/radixark.png"
    assert resolve_local_logo_url({
        "id": "radixark-daisyrose-27b-q4km",
        "name": "RadixArk DaisyRose 27B",
        "family": "custom",
        "logo_url": custom_avatar,
    }) == custom_avatar

    # Creator avatar resolver inspects cardData.base_model (string or list) before repo owner
    def fake_get(url: str, params=None, headers=None, timeout=None):
        if "organizations/thinkingmachines/avatar" in url:
            return _FakeResponse(200, {"avatarUrl": "https://cdn-avatars.huggingface.co/tm.png"})
        if "organizations/RadixArk/avatar" in url:
            return _FakeResponse(200, {"avatarUrl": "https://cdn-avatars.huggingface.co/ra.png"})
        return _FakeResponse(404, {})

    monkeypatch.setattr(httpx, "get", fake_get)
    assert sc._resolve_hf_creator_avatar(
        "unsloth/Inkling-2-Mini-GGUF",
        {"cardData": {"base_model": ["thinkingmachines/Inkling-2-Mini"]}},
    ) == "https://cdn-avatars.huggingface.co/tm.png"
    assert sc._resolve_hf_creator_avatar(
        "bartowski/RadixArk_DaisyRose-27B-GGUF",
        {"cardData": {"base_model": "RadixArk/DaisyRose-27B"}},
    ) == "https://cdn-avatars.huggingface.co/ra.png"


def test_per_org_discovery_ud_xl_mmproj_sha256_and_canonical_providers(tmp_path: Path, monkeypatch):
    baseline_path = tmp_path / "models.json"
    baseline_path.write_text(
        json.dumps({"schema_version": 1, "updated_at": "2026-12-01T00:00:00Z", "models": []}),
        encoding="utf-8",
    )
    live_url = "https://contextuai.github.io/vesper/models.json"
    site_dir = tmp_path / "_site"

    shard1_sha = "d" * 64
    shard2_sha = "e" * 64
    medgemma_sha = "f" * 64
    mmproj_sha = "a" * 64

    shard1_bytes = int(11.0 * (1024 ** 3))
    shard2_bytes = int(10.5 * (1024 ** 3))
    medgemma_bytes = int(16.0 * (1024 ** 3))
    mmproj_bytes = int(0.8 * (1024 ** 3))

    def fake_get(url: str, params=None, headers=None, timeout=None):
        if url == live_url:
            return _FakeResponse(
                200,
                {
                    "schema_version": 1,
                    "models": [
                        {
                            "id": "existing-qwen3-5-9b-q4km",
                            "name": "Qwen 3.5 9B",
                            "provider": "unsloth",
                            "hf_repo": "unsloth/Qwen3.5-9B-GGUF",
                            "hf_filename": "Qwen3.5-9B-Q4_K_M.gguf",
                            "size_gb": 5.5,
                            "quantization": "Q4_K_M",
                            "is_new": True,
                        }
                    ],
                },
            )
        if url == "https://huggingface.co/api/models":
            author = (params or {}).get("author")
            if not author:
                # Global trending crowded by unverified community repos
                return _FakeResponse(
                    200,
                    [{"id": f"random-user/fork-{i}-GGUF", "trendingScore": 100 - i} for i in range(30)],
                )
            if author == "unsloth":
                return _FakeResponse(
                    200,
                    [
                        {
                            "id": "unsloth/Qwen4-35B-A3B-GGUF",
                            "pipeline_tag": "text-generation",
                            "trendingScore": 950,
                        },
                        {
                            "id": "unsloth/medgemma-2-26B-A4B-it-GGUF",
                            "pipeline_tag": "image-text-to-text",
                            "trendingScore": 620,
                        },
                    ],
                )
            if author == "Qwen":
                return _FakeResponse(
                    200,
                    [
                        {
                            "id": "Qwen/Qwen4-14B-GGUF",
                            "pipeline_tag": "text-generation",
                            "trendingScore": 800,
                        }
                    ],
                )
            return _FakeResponse(200, [])

        if url == "https://huggingface.co/api/models/unsloth/Qwen4-35B-A3B-GGUF":
            return _FakeResponse(
                200,
                {
                    "gated": False,
                    "pipeline_tag": "text-generation",
                    "siblings": [
                        {
                            "rfilename": "UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf",
                            "size": shard1_bytes,
                            "lfs": {"size": shard1_bytes, "sha256": shard1_sha},
                        },
                        {
                            "rfilename": "UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf",
                            "size": shard2_bytes,
                            "lfs": {"size": shard2_bytes, "sha256": shard2_sha},
                        },
                    ],
                },
            )
        if url == "https://huggingface.co/api/models/Qwen/Qwen4-14B-GGUF":
            return _FakeResponse(
                200,
                {
                    "gated": False,
                    "pipeline_tag": "text-generation",
                    "siblings": [
                        {
                            "rfilename": "Qwen4-14B-Q4_K_M.gguf",
                            "size": int(9.0 * (1024 ** 3)),
                            "lfs": {"size": int(9.0 * (1024 ** 3)), "sha256": "9" * 64},
                        }
                    ],
                },
            )
        if url == "https://huggingface.co/api/models/unsloth/medgemma-2-26B-A4B-it-GGUF":
            return _FakeResponse(
                200,
                {
                    "gated": False,
                    "pipeline_tag": "image-text-to-text",
                    "siblings": [
                        {
                            "rfilename": "medgemma-2-26B-A4B-it-UD-Q4_K_XL.gguf",
                            "size": medgemma_bytes,
                            "lfs": {"size": medgemma_bytes, "sha256": medgemma_sha},
                        },
                        {
                            "rfilename": "mmproj-F16.gguf",
                            "size": mmproj_bytes,
                            "lfs": {"size": mmproj_bytes, "sha256": mmproj_sha},
                        },
                    ],
                },
            )
        raise AssertionError(f"Unexpected HTTP GET: {url}")

    monkeypatch.setattr(httpx, "get", fake_get)

    added = sc.sync_catalog(
        limit=30,
        max_new=5,
        base_path=baseline_path,
        live_url=live_url,
        max_trending=10,
        site_dir=site_dir,
    )
    assert added == 3

    out = json.loads((site_dir / "models.json").read_text(encoding="utf-8"))
    by_id = {m["id"]: m for m in out["models"]}

    # Stale live entry provider "unsloth" was upgraded to canonical "Qwen"
    assert by_id["existing-qwen3-5-9b-q4km"]["provider"] == "Qwen"

    # Sharded + subdirectory GGUF from unsloth/Qwen4-35B-A3B-GGUF
    qwen4 = by_id["qwen4-35b-a3b-q4km"]
    assert qwen4["provider"] == "Qwen"
    assert qwen4["hf_filename"] == "UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf"
    assert qwen4["size_gb"] == 21.5
    assert qwen4["sha256"] == shard1_sha

    # Unsloth UD-Q4_K_XL + mmproj_sha256 + vision category
    medgemma = by_id["medgemma-2-26b-a4b-it-q4kxl"]
    assert medgemma["provider"] == "Google"
    assert medgemma["quantization"] == "Q4_K_XL"
    assert medgemma["supports_vision"] is True
    assert "vision" in medgemma["categories"]
    assert medgemma["mmproj_filename"] == "mmproj-F16.gguf"
    assert medgemma["mmproj_sha256"] == mmproj_sha

    # Newly added models appear ordered by trendingScore descending
    newly_added_repos = [m["hf_repo"] for m in out["models"] if m["id"] != "existing-qwen3-5-9b-q4km"]
    assert newly_added_repos == [
        "unsloth/Qwen4-35B-A3B-GGUF",
        "Qwen/Qwen4-14B-GGUF",
        "unsloth/medgemma-2-26B-A4B-it-GGUF",
    ]


def test_infer_provider_fallback_for_custom_family():
    assert sc._infer_provider("qwen", "unsloth/Qwen4-35B-A3B-GGUF") == "Qwen"
    assert sc._infer_provider("mistral", "bartowski/Devstral-24B-GGUF") == "Mistral AI"
    assert (
        sc._infer_provider(
            "custom",
            "bartowski/RadixArk_DaisyRose-27B-GGUF",
            {"cardData": {"base_model": "RadixArk/DaisyRose-27B"}},
        )
        == "RadixArk"
    )
    assert sc._infer_provider("custom", "unsloth/Unknown-Model-GGUF", {}) == "unsloth"


def test_verified_orgs_parity_between_discovery_and_sync():
    from services import hf_hub_discovery

    discovery_set = {org.lower() for org in hf_hub_discovery.VERIFIED_QUANTIZERS}
    sync_set = {org.lower() for org in sc.VERIFIED_ORGS}
    sync_authors_set = {org.lower() for org in sc.VERIFIED_ORG_AUTHORS}
    assert discovery_set == sync_set == sync_authors_set
    # Must cover explicitly requested labs & recursive learning models
    for required in (
        "meta-models",
        "recursivesi",
        "mistralai",
        "moonshotai",
        "stabilityai",
        "openai",
        "zai-org",
        "baidu",
        "paddlepaddle",
        "qwen",
        "google",
        "deepseek-ai",
        "microsoft",
        "nvidia",
        "ibm-granite",
        "coherelabs",
        "minimaxai",
        "huggingfacetb",
        "liquidai",
        "allenai",
        "stepfun-ai",
        "internlm",
        "nousresearch",
        "tiiuae",
        "lgai-exaone",
        "arcee-ai",
        "upstage",
        "01-ai",
        "sakanaai",
    ):
        assert required in sync_set, f"Missing verified org: {required}"


@pytest.mark.parametrize(
    ("repo_id", "expected_family", "expected_provider"),
    [
        ("meta-models/Muse-Glimmer-1.5-30B-GGUF", "llama", "Meta"),
        ("RecursiveSI/flint-int4-gguf", "recursive", "RecursiveSI"),
        ("SakanaAI/TinySwallow-1.5B-Instruct-GGUF", "sakana", "Sakana AI"),
        ("unsloth/ERNIE-4.5-21B-A3B-Thinking-GGUF", "baidu", "Baidu"),
        ("PaddlePaddle/PaddleOCR-VL-1.8-GGUF", "baidu", "Baidu"),
        ("stabilityai/stable-code-instruct-3b", "stability", "Stability AI"),
        ("bartowski/moonshotai_Kimi-Linear-48B-A3B-Instruct-GGUF", "moonshot", "Moonshot AI"),
        ("zai-org/glm-edge-4b-chat-gguf", "zhipu", "Zhipu AI"),
        ("unsloth/GLM-4.7-Flash-GGUF", "zhipu", "Zhipu AI"),
        ("unsloth/gpt-oss-20b-GGUF", "openai", "OpenAI"),
        ("NousResearch/Hermes-3-Llama-3.1-8B-GGUF", "nous", "Nous Research"),
        ("nvidia/Llama-3.1-Nemotron-Nano-8B-GGUF", "nvidia", "NVIDIA"),
        ("unsloth/DeepSeek-R1-0528-Qwen3-8B-GGUF", "deepseek", "DeepSeek"),
        ("unsloth/MiniMax-H3-GGUF", "minimax", "MiniMax"),
        ("arcee-ai/SuperNova-Medius-GGUF", "arcee", "Arcee AI"),
        ("LGAI-EXAONE/EXAONE-4.5-33B-GGUF", "lgai", "LG AI Research"),
        ("tiiuae/Falcon3-7B-Instruct-GGUF", "tii", "TII"),
        ("allenai/OLMoE-1B-7B-0125-Instruct-GGUF", "allenai", "AI2"),
        ("LiquidAI/LFM3-1.7B-GGUF", "liquid", "Liquid AI"),
        ("internlm/internlm3-8b-instruct-gguf", "internlm", "InternLM"),
        ("CohereLabs/tiny-aya-global-GGUF", "cohere", "Cohere"),
        ("ibm-granite/granite-4.2-8b-GGUF", "ibm", "IBM"),
        ("HuggingFaceTB/SmolLM2-1.7B-Instruct-GGUF", "smollm", "HuggingFace"),
        ("unsloth/flint-v1.1-GGUF", "recursive", "RecursiveSI"),
        ("unsloth/MiniMax-M2.1-GGUF", "minimax", "MiniMax"),
        ("bartowski/Yi-1.5-9B-Chat-GGUF", "yi", "01.AI"),
    ],
)
def test_family_and_provider_resolution_top_labs(repo_id, expected_family, expected_provider):
    fam = sc._infer_family(repo_id)
    assert fam == expected_family, f"{repo_id}: expected {expected_family}, got {fam}"
    prov = sc._infer_provider(fam, repo_id)
    assert prov == expected_provider, f"{repo_id}: expected {expected_provider}, got {prov}"


def test_pick_q4km_skips_speculative_draft_heads():
    muse_siblings = [
        {"rfilename": "dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf", "size": 1_800_000_000},
        {"rfilename": "Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf", "size": 15_600_000_000},
    ]
    picked = sc._pick_q4km(muse_siblings)
    assert picked is not None
    assert picked["rfilename"] == "Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf"
    assert sc._infer_quantization(picked["rfilename"]) == "Q4_K"

    gpt_oss_siblings = [
        {"rfilename": "eagle3-gpt-oss-20b-BF16.gguf", "size": 1_700_000_000},
        {"rfilename": "eagle3-gpt-oss-20b-Q8_0.gguf", "size": 900_000_000},
        {"rfilename": "gpt-oss-20b-MXFP4.gguf", "size": 12_100_000_000},
    ]
    picked_gpt = sc._pick_q4km(gpt_oss_siblings)
    assert picked_gpt is not None
    assert picked_gpt["rfilename"] == "gpt-oss-20b-MXFP4.gguf"
    assert sc._infer_quantization(picked_gpt["rfilename"]) == "MXFP4"

    # Also skip dflash/ and eagle/ subdirs and eagle2-/mid-name draft tokens
    subdir_drafts = [
        {"rfilename": "dflash/Muse-Glimmer-Q4_K_M.gguf", "size": 1_000_000_000},
        {"rfilename": "eagle/gpt-oss-Q4_K_M.gguf", "size": 1_000_000_000},
        {"rfilename": "model-dflash-Q4_K_M.gguf", "size": 1_000_000_000},
        {"rfilename": "eagle2-model-Q4_K_M.gguf", "size": 1_000_000_000},
        {"rfilename": "Model-UD-TQ1_0.gguf", "size": 5_000_000_000},
    ]
    picked_tq = sc._pick_q4km(subdir_drafts)
    assert picked_tq is not None
    assert picked_tq["rfilename"] == "Model-UD-TQ1_0.gguf"
    assert sc._infer_quantization(picked_tq["rfilename"]) == "TQ1_0"


def test_non_llm_modality_rejection():
    # Audio, ASR, diarization, OCR, and video models must be rejected
    assert sc._is_eligible_llm_repo({"id": "LiquidAI/LFM2.5-Audio-1.5B-GGUF", "pipeline_tag": None}) is False
    assert sc._is_eligible_llm_repo({"id": "microsoft/VibeVoice-ASR-BitNet", "pipeline_tag": None}) is False
    assert sc._is_eligible_llm_repo({"id": "nvidia/Nemotron-3-Diarization", "pipeline_tag": None}) is False
    assert sc._is_eligible_llm_repo({"id": "PaddlePaddle/PaddleOCR-VL-1.8-GGUF", "pipeline_tag": "image-text-to-text"}) is False
    assert sc._is_eligible_llm_repo({"id": "unsloth/MiniMax-H3-GGUF", "pipeline_tag": "image-text-to-video"}) is False
    assert sc._is_eligible_llm_repo({"id": "org/Some-Model-GGUF", "pipeline_tag": "text-generation", "tags": ["ocr"]}) is False
    assert sc._is_eligible_llm_repo({"id": "org/Some-Model-GGUF", "pipeline_tag": "text-generation", "tags": ["any-to-any"]}) is False

    # Real text/vision LLM repos must be accepted
    assert sc._is_eligible_llm_repo({"id": "LiquidAI/LFM3-1.7B-GGUF", "pipeline_tag": "text-generation"}) is True
    assert sc._is_eligible_llm_repo({"id": "SakanaAI/TinySwallow-1.5B-Instruct-GGUF", "pipeline_tag": "text-generation"}) is True
    assert sc._is_eligible_llm_repo({"id": "unsloth/MiniMax-M2.1-GGUF", "pipeline_tag": "text-generation"}) is True


def test_live_url_evicts_speculative_drafts_and_non_llms_and_tags_sakana(tmp_path: Path, monkeypatch):
    from services import model_logos

    baseline_path = tmp_path / "models.json"
    baseline_path.write_text(
        json.dumps({"schema_version": 1, "updated_at": "2026-12-01T00:00:00Z", "models": []}),
        encoding="utf-8",
    )
    live_url = "https://contextuai.github.io/vesper/models.json"
    site_dir = tmp_path / "_site"
    size_1gb = int(1.0 * (1024 ** 3))
    sakana_sha = "c" * 64

    def fake_get(url: str, params=None, headers=None, timeout=None):
        if url == live_url:
            return _FakeResponse(
                200,
                {
                    "schema_version": 1,
                    "models": [
                        {
                            "id": "stale-dflash-muse",
                            "name": "Stale DFlash Muse",
                            "hf_repo": "meta-models/Muse-Glimmer-1.5-30B-GGUF",
                            "hf_filename": "dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf",
                            "size_gb": 1.8,
                            "quantization": "Q4_K_M",
                            "is_new": True,
                        },
                        {
                            "id": "stale-eagle3-gpt",
                            "name": "Stale Eagle3 GPT",
                            "hf_repo": "unsloth/gpt-oss-20b-GGUF",
                            "hf_filename": "eagle3-gpt-oss-20b-Q8_0.gguf",
                            "size_gb": 0.9,
                            "quantization": "Q8_0",
                            "is_new": True,
                        },
                        {
                            "id": "stale-audio",
                            "name": "Stale Audio",
                            "hf_repo": "LiquidAI/LFM2.5-Audio-1.5B-GGUF",
                            "hf_filename": "LFM2.5-Audio-1.5B-Q4_K_M.gguf",
                            "size_gb": 1.1,
                            "quantization": "Q4_K_M",
                            "is_new": True,
                        },
                    ],
                },
            )
        if url == "https://huggingface.co/api/models":
            author = (params or {}).get("author")
            if author == "SakanaAI":
                return _FakeResponse(
                    200,
                    [
                        {
                            "id": "SakanaAI/TinySwallow-1.5B-Instruct-GGUF",
                            "pipeline_tag": "text-generation",
                            "trendingScore": 500,
                        }
                    ],
                )
            return _FakeResponse(200, [])
        if url == "https://huggingface.co/api/models/SakanaAI/TinySwallow-1.5B-Instruct-GGUF":
            return _FakeResponse(
                200,
                {
                    "gated": False,
                    "pipeline_tag": "text-generation",
                    "siblings": [
                        {
                            "rfilename": "TinySwallow-1.5B-Instruct-Q4_K_M.gguf",
                            "size": size_1gb,
                            "lfs": {"size": size_1gb, "sha256": sakana_sha},
                        }
                    ],
                },
            )
        raise AssertionError(f"Unexpected HTTP GET: {url}")

    monkeypatch.setattr(httpx, "get", fake_get)

    added = sc.sync_catalog(
        limit=20,
        max_new=5,
        base_path=baseline_path,
        live_url=live_url,
        max_trending=10,
        site_dir=site_dir,
    )
    assert added == 1

    out = json.loads((site_dir / "models.json").read_text(encoding="utf-8"))
    out_ids = [m["id"] for m in out["models"]]
    assert "stale-dflash-muse" not in out_ids
    assert "stale-eagle3-gpt" not in out_ids
    assert "stale-audio" not in out_ids

    sakana_entry = out["models"][0]
    assert sakana_entry["family"] == "sakana"
    assert sakana_entry["provider"] == "Sakana AI"
    assert "recursive" in sakana_entry["categories"]
    assert model_logos.resolve_local_logo_url(sakana_entry) == "/model-logos/sakana.svg"


def test_gguf_inspector_quant_recognition_tq():
    from services.gguf_inspector import infer_quantization_from_filename

    assert infer_quantization_from_filename("MiniMax-M2.1-UD-TQ1_0.gguf") == "TQ1_0"
    assert infer_quantization_from_filename("Model-TQ2_0.gguf") == "TQ2_0"
    assert infer_quantization_from_filename("gpt-oss-20b-MXFP4.gguf") == "MXFP4"
    assert infer_quantization_from_filename("Model-NVFP4.gguf") == "NVFP4"
    assert infer_quantization_from_filename("Model-Q4_K.gguf") == "Q4_K"
    assert infer_quantization_from_filename("Model-Q4_1.gguf") == "Q4_1"


def test_curated_manifest_and_offline_catalog_and_svgs():
    import xml.etree.ElementTree as ET
    from services import model_catalog, model_logos

    repo_root = Path(__file__).resolve().parents[2]
    manifest_path = repo_root / "catalog" / "models.json"
    logos_dir = repo_root / "frontend" / "public" / "model-logos"

    # Every canonical local logo path must exist as a valid non-empty SVG file
    for key, rel_path in model_logos.LOCAL_LOGO_PATHS.items():
        svg_path = logos_dir / Path(rel_path).name
        assert svg_path.is_file(), f"Missing SVG for family {key}: {svg_path}"
        raw = svg_path.read_text(encoding="utf-8")
        assert "<svg" in raw and len(raw) > 50
        ET.fromstring(raw)

    # Validate catalog/models.json
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    models = manifest["models"]
    ids = [m["id"] for m in models]
    assert len(ids) == len(set(ids)), "Duplicate IDs in catalog/models.json"

    providers = set()
    for m in models:
        for field in ("id", "name", "family", "provider", "hf_repo", "hf_filename"):
            assert m.get(field), f"Missing {field} in {m.get('id')}"
        assert float(m["size_gb"]) > 0
        assert sc._SHA256_RE.fullmatch(m["sha256"]), f"Invalid sha256 in {m['id']}"
        assert model_logos.resolve_local_logo_url(m), f"Missing local logo for {m['id']}"
        fn_low = m["hf_filename"].lower()
        assert "dflash" not in fn_low and "eagle" not in fn_low, f"Draft head in manifest: {m['hf_filename']}"
        assert "minimax-h3" not in m["hf_repo"].lower(), f"Non-LLM MiniMax-H3 repo in manifest: {m['hf_repo']}"
        assert not sc._NON_LLM_REPO_RE.search(m["hf_repo"]), f"Non-LLM repo in manifest: {m['hf_repo']}"
        providers.add(m["provider"])

    assert len(providers) >= 22, f"Expected >=22 providers in catalog/models.json, got {len(providers)}: {sorted(providers)}"
    assert "RecursiveSI" in providers
    assert "Meta" in providers
    assert any(m["hf_repo"] == "meta-models/Muse-Glimmer-1.5-30B-GGUF" for m in models)
    assert any("recursive" in m["categories"] for m in models)
    assert any("sakana-tinyswallow-1.5b" in m["id"].lower() for m in models)
    assert any("minimax-m2.1" in m["id"].lower() for m in models)

    # Validate offline LOCAL_MODEL_CATALOG
    offline_ids = [m["id"] for m in model_catalog.LOCAL_MODEL_CATALOG]
    assert len(offline_ids) == len(set(offline_ids)), "Duplicate IDs in LOCAL_MODEL_CATALOG"
    offline_providers = {m["provider"] for m in model_catalog.LOCAL_MODEL_CATALOG}
    assert len(offline_providers) >= 22
    assert "recursive" in model_catalog.MODEL_CATEGORIES
    for m in model_catalog.LOCAL_MODEL_CATALOG:
        assert model_logos.resolve_local_logo_url(m), f"Missing local logo for offline model {m['id']}"
        fn_low = str(m.get("hf_filename") or "").lower()
        repo_str = str(m.get("hf_repo") or "")
        assert "dflash" not in fn_low and "eagle" not in fn_low, f"Draft head in offline catalog: {fn_low}"
        assert "minimax-h3" not in repo_str.lower(), f"Non-LLM MiniMax-H3 repo in offline catalog: {repo_str}"
        assert not sc._NON_LLM_REPO_RE.search(repo_str), f"Non-LLM repo in offline catalog: {repo_str}"
    assert any("sakana-tinyswallow-1.5b" in mid.lower() for mid in offline_ids)
    assert any("minimax-m2.1" in mid.lower() for mid in offline_ids)
