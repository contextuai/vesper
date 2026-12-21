"""Unit tests for subdirectory GGUF downloads, sharded GGUFs, and HF URL normalization."""
from __future__ import annotations

import hashlib
import http.server
import queue
import struct
import threading
import urllib.request
from pathlib import Path
from typing import Any, Dict, List

import pytest
import requests

from services import hf_hub_discovery as hhd
from services.enterprise_policy import resolve_expected_sha256
from services.local_model_seeder import sync_local_models_to_db
from services.local_model_service import LocalModelService
from services.model_manager import ModelManager


def _make_gguf_bytes(payload: bytes = b"dummy-gguf") -> bytes:
    buf = bytearray()
    buf.extend(b"GGUF")
    buf.extend(struct.pack("<I", 3))
    buf.extend(struct.pack("<Q", 0))
    buf.extend(struct.pack("<Q", 0))
    buf.extend(payload)
    return bytes(buf)


@pytest.mark.asyncio
async def test_download_sharded_subdir_gguf_preserves_slashes_and_registers_cleanly(
    tmp_path, db_proxy, monkeypatch
):
    shard1_bytes = _make_gguf_bytes(b"qwen4-shard-1-weights")
    shard2_bytes = _make_gguf_bytes(b"qwen4-shard-2-weights")
    mmproj_bytes = _make_gguf_bytes(b"qwen4-mmproj-weights")
    shard1_sha = hashlib.sha256(shard1_bytes).hexdigest()
    mmproj_sha = hashlib.sha256(mmproj_bytes).hexdigest()

    models_dir = tmp_path / "models"
    models_dir.mkdir()

    requested_paths: List[str] = []
    routes = {
        "/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf": shard1_bytes,
        "/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf": shard2_bytes,
        "/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/mmproj-F16.gguf": mmproj_bytes,
    }

    class _Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            pass

        def do_HEAD(self):
            requested_paths.append(f"HEAD:{self.path}")
            body = routes.get(self.path)
            if body is None:
                self.send_response(404)
                self.end_headers()
                return
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()

        def do_GET(self):
            requested_paths.append(f"GET:{self.path}")
            body = routes.get(self.path)
            if body is None:
                self.send_response(404)
                self.end_headers()
                return
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    port = httpd.server_address[1]
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()

    try:
        catalog_entry: Dict[str, Any] = {
            "id": "qwen4-35b-a3b-subdir-test",
            "name": "Qwen4 35B A3B",
            "family": "qwen",
            "provider": "Qwen",
            "parameter_size": "35B",
            "parameter_count": 35.0,
            "size_gb": 21.5,
            "ram_required_gb": 27,
            "ram_recommended_gb": 31,
            "categories": ["general", "vision"],
            "hf_repo": "unsloth/Qwen4-35B-A3B-GGUF",
            "hf_filename": "UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf",
            "sha256": shard1_sha,
            "mmproj_filename": "mmproj-F16.gguf",
            "mmproj_sha256": mmproj_sha,
            "supports_vision": True,
        }
        hhd.merge_catalog_entries([catalog_entry])

        orig_head = requests.Session.head
        orig_get = requests.Session.get

        def _rewrite(url: str) -> str:
            if url.startswith("https://huggingface.co/"):
                return f"http://127.0.0.1:{port}/" + url[len("https://huggingface.co/") :]
            return url

        monkeypatch.setattr(
            requests.Session,
            "head",
            lambda self, url, **kw: orig_head(self, _rewrite(url), **kw),
        )
        monkeypatch.setattr(
            requests.Session,
            "get",
            lambda self, url, **kw: orig_get(self, _rewrite(url), **kw),
        )
        monkeypatch.setattr(urllib.request, "urlopen", lambda *a, **kw: None)

        mgr = ModelManager(models_dir=str(models_dir))
        events = [e async for e in mgr.download_model("qwen4-35b-a3b-subdir-test")]
        assert events[-1]["status"] == "done"

        # Slashes in subdirectory path must be preserved (never %2F)
        assert any(
            "/resolve/main/UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf" in p
            for p in requested_paths
        )
        assert not any("%2F" in p or "%2f" in p for p in requested_paths)

        shard1_dest = models_dir / "Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf"
        shard2_dest = models_dir / "Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf"
        mmproj_dest = models_dir / "qwen4-35b-a3b-mmproj-F16.gguf"
        assert shard1_dest.read_bytes() == shard1_bytes
        assert shard2_dest.read_bytes() == shard2_bytes
        assert mmproj_dest.read_bytes() == mmproj_bytes

        assert mgr.is_installed("qwen4-35b-a3b-subdir-test") is True
        assert mgr.get_model_path("qwen4-35b-a3b-subdir-test") == str(shard1_dest)

        installed = mgr.list_installed()
        assert len(installed) == 1
        assert installed[0]["id"] == "qwen4-35b-a3b-subdir-test"
        assert installed[0]["filename"] == "Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf"

        # LocalModelService path + catalog matching and enterprise policy basename matching
        monkeypatch.setattr("services.local_model_service.MODELS_DIR", str(models_dir))
        svc = LocalModelService()
        resolved = svc._resolve_model_path(
            "local:qwen4-35b-a3b-subdir-test",
            {"model_metadata": {"hf_filename": catalog_entry["hf_filename"]}},
        )
        assert resolved == str(shard1_dest)
        matched_cat = svc._find_matching_catalog_entry(str(shard1_dest))
        assert matched_cat is not None and matched_cat["id"] == "qwen4-35b-a3b-subdir-test"
        assert resolve_expected_sha256(
            model_id="qwen4-35b-a3b-subdir-test",
            filename=shard1_dest.name,
            catalog_entry=catalog_entry,
        ) == shard1_sha

        # Seeder registers 1 vision-capable model (not 2 shards)
        monkeypatch.setattr("services.local_model_seeder.MODELS_DIR", str(models_dir))
        synced = await sync_local_models_to_db(db_proxy)
        assert synced == 1
        docs = [d async for d in db_proxy["models"].find({})]
        assert len(docs) == 1
        assert docs[0]["id"] == "local:qwen4-35b-a3b-subdir-test"
        assert docs[0]["supports_vision"] is True
        assert docs[0]["model_metadata"]["mmproj_path"] == str(mmproj_dest)
    finally:
        hhd.restore_builtin_catalog()
        httpd.shutdown()
        httpd.server_close()


def test_stream_one_creates_nested_parent_directories(tmp_path):
    payload = b"nested-stream-payload"

    class _FakeResp:
        status_code = 200
        headers = {"Content-Length": str(len(payload))}

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def iter_content(self, chunk_size=1024):
            yield payload

    class _FakeSession:
        def get(self, url, **kwargs):
            return _FakeResp()

    mgr = ModelManager(models_dir=str(tmp_path))
    nested_dest = tmp_path / "UD-Q4_K_M" / "nested" / "model.gguf"
    assert not nested_dest.parent.exists()

    res = mgr._stream_one(
        _FakeSession(),
        "https://huggingface.co/org/repo/resolve/main/UD-Q4_K_M/model.gguf",
        str(nested_dest),
        "custom:org/repo/model.gguf",
        queue.Queue(),
        0,
        len(payload),
    )
    assert res == {"size": len(payload)}
    assert nested_dest.read_bytes() == payload


@pytest.mark.asyncio
async def test_download_custom_normalizes_hf_url_and_rejects_traversal(tmp_path, monkeypatch):
    models_dir = tmp_path / "models"
    models_dir.mkdir()
    mgr = ModelManager(models_dir=str(models_dir))

    # Path traversal is rejected cleanly
    bad_events = [
        e
        async for e in mgr.download_custom(
            "unsloth/Qwen4-35B-A3B-GGUF",
            "../escape.gguf",
        )
    ]
    assert bad_events[-1]["status"] == "error"
    assert "invalid" in bad_events[-1]["detail"].lower()

    captured: Dict[str, Any] = {}

    async def _fake_stream(
        repo_id, filename, model_id, dest_path, hf_token=None, download_url=None,
        mmproj_filename=None, mmproj_sha256=None,
    ):
        captured["repo_id"] = repo_id
        captured["filename"] = filename
        captured["dest_path"] = dest_path
        yield {"status": "done", "path": dest_path, "completed": 10, "total": 10, "percent": 100.0}

    monkeypatch.setattr(mgr, "_run_and_stream", _fake_stream)
    events = [
        e
        async for e in mgr.download_custom(
            "https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/main/UD-Q4_K_M",
            "UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf",
        )
    ]
    assert events[-1]["status"] == "done"
    assert captured["repo_id"] == "unsloth/Qwen4-35B-A3B-GGUF"
    assert captured["filename"] == "UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf"
    assert Path(captured["dest_path"]) == models_dir / "Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf"


@pytest.mark.asyncio
async def test_list_hf_repo_gguf_files_normalizes_url_sums_shards_and_ranks_xl(monkeypatch):
    class _FakeResp:
        def raise_for_status(self):
            pass

        def json(self):
            return {
                "siblings": [
                    {
                        "rfilename": "UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf",
                        "size": 11_000_000_000,
                    },
                    {
                        "rfilename": "UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf",
                        "size": 10_500_000_000,
                    },
                    {
                        "rfilename": "Qwen4-35B-A3B-UD-Q4_K_XL.gguf",
                        "size": 22_000_000_000,
                    },
                    {
                        "rfilename": "MTP/mtp-Qwen4-Q4_K_M.gguf",
                        "size": 1_500_000_000,
                    },
                ]
            }

    requested_urls: List[str] = []

    class _FakeClient:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def get(self, url, params=None, headers=None):
            requested_urls.append(url)
            return _FakeResp()

    monkeypatch.setattr(hhd.httpx, "AsyncClient", lambda timeout=15.0, **kwargs: _FakeClient())

    hw = {
        "total_ram_gb": 64.0,
        "available_ram_gb": 48.0,
        "has_gpu": True,
        "gpu_vram_gb": 24.0,
        "recommended_backend": "cuda",
    }
    res = await hhd.list_hf_repo_gguf_files(
        "https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/main/UD-Q4_K_M",
        hardware_profile=hw,
    )
    assert res["repo_id"] == "unsloth/Qwen4-35B-A3B-GGUF"
    assert requested_urls == ["https://huggingface.co/api/models/unsloth/Qwen4-35B-A3B-GGUF"]

    filenames = [f["filename"] for f in res["files"]]
    assert "UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf" in filenames
    assert "UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf" not in filenames
    assert "MTP/mtp-Qwen4-Q4_K_M.gguf" not in filenames

    by_fn = {f["filename"]: f for f in res["files"]}
    sharded_entry = by_fn["UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf"]
    assert sharded_entry["size_bytes"] == 21_500_000_000
    assert by_fn["Qwen4-35B-A3B-UD-Q4_K_XL.gguf"]["quantization"] == "Q4_K_XL"
    assert res["recommended_filename"] == "UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf"
