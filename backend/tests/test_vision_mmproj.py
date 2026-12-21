"""Tests for S2: Vision Catalog, mmproj Hygiene, Strict Pairing, and Multimodal Chat Flow."""
from __future__ import annotations

import asyncio
import hashlib
import http.server
import json
import struct
import threading
from pathlib import Path
from typing import Any, Dict, List
from unittest.mock import AsyncMock, patch

import pytest

from services import hf_hub_discovery as hhd
from services.gguf_inspector import find_matching_mmproj, inspect_gguf_file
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


# ---------------------------------------------------------------------------
# 1. HF Hub discovery: lfs.sha256 & mmproj_files + _normalize_catalog_entry
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_hf_repo_gguf_files_extracts_sha256_and_mmproj(monkeypatch):
    main_sha = "a" * 64
    mmproj_f16_sha = "b" * 64
    mmproj_f32_sha = "c" * 64

    class _FakeResp:
        def raise_for_status(self):
            pass

        def json(self):
            return {
                "siblings": [
                    {
                        "rfilename": "Demo-VL-7B-Q4_K_M.gguf",
                        "size": 4_000_000_000,
                        "lfs": {"size": 4_000_000_000, "sha256": main_sha.upper()},
                    },
                    {
                        "rfilename": "mmproj-Demo-VL-7B-f32.gguf",
                        "size": 1_200_000_000,
                        "lfs": {"size": 1_200_000_000, "sha256": mmproj_f32_sha},
                    },
                    {
                        "rfilename": "mmproj-Demo-VL-7B-f16.gguf",
                        "size": 600_000_000,
                        "lfs": {"size": 600_000_000, "sha256": mmproj_f16_sha},
                    },
                ]
            }

    class _FakeClient:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def get(self, url, params=None, headers=None):
            assert params == {"blobs": "true"}
            return _FakeResp()

    monkeypatch.setattr(hhd.httpx, "AsyncClient", lambda timeout=15.0, **kwargs: _FakeClient())

    res = await hhd.list_hf_repo_gguf_files(
        "unsloth/Demo-VL-7B-GGUF",
        hardware_profile={
            "total_ram_gb": 32,
            "available_ram_gb": 24,
            "gpu_vram_gb": 16,
            "recommended_backend": "cuda",
            "apple_unified_memory": False,
        },
    )
    assert res["supports_vision"] is True
    assert res["recommended_mmproj"] == "mmproj-Demo-VL-7B-f16.gguf"
    assert len(res["mmproj_files"]) == 2
    by_mm = {m["filename"]: m for m in res["mmproj_files"]}
    assert by_mm["mmproj-Demo-VL-7B-f16.gguf"]["sha256"] == mmproj_f16_sha
    assert by_mm["mmproj-Demo-VL-7B-f32.gguf"]["sha256"] == mmproj_f32_sha

    assert len(res["files"]) == 1
    assert res["files"][0]["sha256"] == main_sha
    assert res["files"][0]["mmproj_filename"] == "mmproj-Demo-VL-7B-f16.gguf"


def test_normalize_catalog_entry_normalizes_mmproj_and_sha256():
    norm = hhd._normalize_catalog_entry({
        "id": "demo-vl",
        "name": "Demo VL",
        "hf_repo": "org/Demo-VL-GGUF",
        "hf_filename": "Demo-VL-Q4_K_M.gguf",
        "sha256": "SHA256:" + "D" * 64,
        "mmproj_filename": "  mmproj-F16.gguf  ",
        "mmproj_sha256": "sha256:" + "E" * 64,
    })
    assert norm is not None
    assert norm["sha256"] == "d" * 64
    assert norm["mmproj_filename"] == "mmproj-F16.gguf"
    assert norm["mmproj_sha256"] == "e" * 64
    assert norm["supports_vision"] is True


# ---------------------------------------------------------------------------
# 2. Filtering mmproj out of list_installed, disk_usage, and seeder
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_mmproj_excluded_from_installed_disk_usage_and_seeder(
    tmp_path, db_proxy, monkeypatch
):
    models_dir = tmp_path / "models"
    models_dir.mkdir()
    (models_dir / "Qwen3.5-4B-Q4_K_M.gguf").write_bytes(_make_gguf_bytes(b"qwen-4b"))
    (models_dir / "mmproj-F16.gguf").write_bytes(_make_gguf_bytes(b"projector"))

    mgr = ModelManager(models_dir=str(models_dir))
    installed = mgr.list_installed()
    assert len(installed) == 1
    assert installed[0]["filename"] == "Qwen3.5-4B-Q4_K_M.gguf"

    usage = mgr.get_disk_usage()
    assert usage["model_count"] == 1

    monkeypatch.setattr("services.local_model_seeder.MODELS_DIR", str(models_dir))
    synced = await sync_local_models_to_db(db_proxy)
    assert synced == 1

    docs = []
    async for d in db_proxy["models"].find({}):
        docs.append(d)
    assert len(docs) == 1
    doc = docs[0]
    assert "mmproj" not in doc["id"].lower()
    assert doc["supports_vision"] is True
    assert doc["model_metadata"]["mmproj_filename"] == "mmproj-F16.gguf"
    assert doc["model_metadata"]["mmproj_path"] == str(models_dir / "mmproj-F16.gguf")


# ---------------------------------------------------------------------------
# 3. Strict mmproj matching (NO blind candidates[0] fallback)
# ---------------------------------------------------------------------------


def test_strict_mmproj_matching_never_uses_blind_fallback(tmp_path):
    qwen_text = tmp_path / "Qwen3-8B-Q4_K_M.gguf"
    qwen_text.write_bytes(_make_gguf_bytes(b"qwen3-8b"))

    gemma_vl = tmp_path / "google_gemma-3-12b-it-Q4_K_M.gguf"
    gemma_vl.write_bytes(_make_gguf_bytes(b"gemma3-12b"))

    unrelated_mmproj = tmp_path / "mmproj-gemma-3-12b-it-f16.gguf"
    unrelated_mmproj.write_bytes(_make_gguf_bytes(b"gemma-proj"))

    generic_mmproj = tmp_path / "mmproj-F16.gguf"
    generic_mmproj.write_bytes(_make_gguf_bytes(b"generic-proj"))

    # Qwen3-8B must NOT pick gemma mmproj or generic mmproj-F16.gguf blindly
    info_qwen = inspect_gguf_file(qwen_text)
    assert info_qwen["has_mmproj"] is False
    assert info_qwen["mmproj_path"] is None
    assert LocalModelService._find_mmproj_for_model(str(qwen_text)) is None

    # Gemma 3 12B matches normalized mmproj-gemma-3-12b-it-f16.gguf
    info_gemma = inspect_gguf_file(gemma_vl)
    assert info_gemma["has_mmproj"] is True
    assert info_gemma["mmproj_path"] == str(unrelated_mmproj)

    # Explicit mmproj_filename resolves generic mmproj-F16.gguf
    assert (
        LocalModelService._find_mmproj_for_model(str(qwen_text), mmproj_filename="mmproj-F16.gguf")
        == str(generic_mmproj)
    )
    # Missing explicit mmproj_filename returns None rather than falling back
    assert (
        find_matching_mmproj(gemma_vl, mmproj_filename="missing-mmproj.gguf")
        is None
    )


# ---------------------------------------------------------------------------
# 4. download_model missing mmproj + mmproj_sha256 verification + download_custom + delete_model
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_download_model_fetches_missing_mmproj_and_verifies_sha256(tmp_path, monkeypatch):
    main_bytes = _make_gguf_bytes(b"main-weights")
    mmproj_bytes = _make_gguf_bytes(b"good-projector")
    main_sha = hashlib.sha256(main_bytes).hexdigest()
    mmproj_sha = hashlib.sha256(mmproj_bytes).hexdigest()

    models_dir = tmp_path / "models"
    models_dir.mkdir()
    # Pre-populate main file ONLY — mmproj is missing!
    (models_dir / "vision-demo-Q4_K_M.gguf").write_bytes(main_bytes)

    class _Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            pass

        def do_HEAD(self):
            self.send_response(200)
            self.send_header("Content-Length", str(len(mmproj_bytes)))
            self.end_headers()

        def do_GET(self):
            if "mmproj-vision-demo-f16.gguf" in self.path:
                self.send_response(200)
                self.send_header("Content-Length", str(len(mmproj_bytes)))
                self.end_headers()
                self.wfile.write(mmproj_bytes)
                return
            self.send_response(404)
            self.end_headers()

    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    port = httpd.server_address[1]
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()

    try:
        hhd.merge_catalog_entries([
            {
                "id": "vision-demo",
                "name": "Vision Demo",
                "hf_repo": "org/vision-demo-GGUF",
                "hf_filename": "vision-demo-Q4_K_M.gguf",
                "sha256": main_sha,
                "mmproj_filename": "mmproj-vision-demo-f16.gguf",
                "mmproj_sha256": mmproj_sha,
                "supports_vision": True,
            }
        ])

        # Redirect huggingface.co requests in requests.Session to local mock server
        import requests

        orig_head = requests.Session.head
        orig_get = requests.Session.get

        def _rewrite(url: str) -> str:
            if "huggingface.co/org/vision-demo-GGUF/resolve/main/" in url:
                fname = url.rsplit("/", 1)[-1]
                return f"http://127.0.0.1:{port}/{fname}"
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
        # Skip external preflight HEAD to huggingface.co/api/models/...
        import urllib.request
        monkeypatch.setattr(urllib.request, "urlopen", lambda *a, **kw: None)

        mgr = ModelManager(models_dir=str(models_dir))
        events = [e async for e in mgr.download_model("vision-demo")]
        assert events[-1]["status"] == "done"
        assert events[-1].get("already_exists") is not True
        assert (models_dir / "mmproj-vision-demo-f16.gguf").read_bytes() == mmproj_bytes

        # Now both exist -> already_exists=True
        events_cached = [e async for e in mgr.download_model("vision-demo")]
        assert events_cached[-1]["status"] == "done"
        assert events_cached[-1]["already_exists"] is True

        # Tamper mmproj -> integrity error unlinks tampered projector
        (models_dir / "mmproj-vision-demo-f16.gguf").write_bytes(b"corrupted")
        events_bad = [e async for e in mgr.download_model("vision-demo")]
        assert events_bad[-1]["status"] == "error"
        assert "mismatch" in events_bad[-1]["detail"].lower()
        assert not (models_dir / "mmproj-vision-demo-f16.gguf").exists()
    finally:
        httpd.shutdown()
        httpd.server_close()


def test_delete_model_cleans_shards_and_unshared_mmproj(tmp_path):
    models_dir = tmp_path / "models"
    models_dir.mkdir()
    shard1 = models_dir / "sharded-vl-00001-of-00002.gguf"
    shard2 = models_dir / "sharded-vl-00002-of-00002.gguf"
    mmproj = models_dir / "mmproj-sharded-vl-f16.gguf"
    shard1.write_bytes(_make_gguf_bytes(b"s1"))
    shard2.write_bytes(_make_gguf_bytes(b"s2"))
    mmproj.write_bytes(_make_gguf_bytes(b"mm"))

    hhd.merge_catalog_entries([
        {
            "id": "sharded-vl-test",
            "name": "Sharded VL",
            "hf_repo": "org/sharded-vl",
            "hf_filename": "sharded-vl-00001-of-00002.gguf",
            "mmproj_filename": "mmproj-sharded-vl-f16.gguf",
            "supports_vision": True,
        }
    ])

    mgr = ModelManager(models_dir=str(models_dir))
    res = mgr.delete_model("sharded-vl-test")
    assert res["status"] == "deleted"
    assert not shard1.exists()
    assert not shard2.exists()
    assert not mmproj.exists()


@pytest.mark.asyncio
async def test_download_custom_accepts_mmproj_filename_kwarg(tmp_path, monkeypatch):
    models_dir = tmp_path / "models"
    models_dir.mkdir()
    mgr = ModelManager(models_dir=str(models_dir))

    captured: Dict[str, Any] = {}

    async def _fake_stream(
        repo_id, filename, model_id, dest_path, hf_token=None, download_url=None,
        mmproj_filename=None, mmproj_sha256=None,
    ):
        captured["repo_id"] = repo_id
        captured["filename"] = filename
        captured["mmproj_filename"] = mmproj_filename
        yield {"status": "done", "path": dest_path, "completed": 10, "total": 10, "percent": 100.0}

    monkeypatch.setattr(mgr, "_run_and_stream", _fake_stream)
    events = [
        e
        async for e in mgr.download_custom(
            "org/custom-vl",
            "custom-Q4_K_M.gguf",
            mmproj_filename="mmproj-custom-f16.gguf",
        )
    ]
    assert events[-1]["status"] == "done"
    assert captured["mmproj_filename"] == "mmproj-custom-f16.gguf"


# ---------------------------------------------------------------------------
# 5. Multimodal message formatting & ai_chat vision flow
# ---------------------------------------------------------------------------


def test_local_model_service_build_messages_multimodal():
    msgs = LocalModelService._build_messages(
        "What is in this screenshot?",
        persona_context={"system_prompt": "Be concise."},
        conversation_history=[{"role": "user", "content": "hi"}],
        image_urls=["data:image/png;base64,AAAA"],
    )
    assert msgs[0] == {"role": "system", "content": "Be concise."}
    assert msgs[1] == {"role": "user", "content": "hi"}
    assert msgs[2]["role"] == "user"
    assert msgs[2]["content"] == [
        {"type": "text", "text": "What is in this screenshot?"},
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
    ]


def test_ai_chat_local_vision_image_only_and_unsupported_warning(
    test_app, db_proxy, tmp_path, monkeypatch
):
    from services.file_storage_service import file_storage_service

    storage_dir = tmp_path / "uploads"
    storage_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(file_storage_service, "upload_dir", storage_dir, raising=False)
    monkeypatch.setattr(file_storage_service, "storage_dir", storage_dir, raising=False)

    png_bytes = b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR"
    upload_res = asyncio.get_event_loop().run_until_complete(
        file_storage_service.upload_file(
            user_id="test-user",
            filename="diagram.png",
            content=png_bytes,
            content_type="image/png",
        )
    )
    file_id = upload_res["file_id"]

    # Case A: supports_vision=True + empty prompt
    captured_call: Dict[str, Any] = {}

    async def _fake_call_model(**kwargs):
        captured_call.update(kwargs)

        async def _gen():
            yield {"chunk": "This is a PNG diagram.", "is_final": False}

        return _gen()

    vision_status = {
        "loaded": True,
        "model_id": "local:qwen3.5-4b",
        "n_ctx": 8192,
        "supports_vision": True,
        "cpu_fallback": False,
        "n_ctx_reduced": False,
        "runtime_backend": "cuda",
    }

    with patch(
        "services.local_model_service.local_model_service.ensure_loaded",
        new=AsyncMock(return_value=vision_status),
    ), patch(
        "services.local_model_service.local_model_service.get_status",
        return_value=vision_status,
    ), patch(
        "services.local_model_service.local_model_service.call_model",
        side_effect=_fake_call_model,
    ):
        resp = test_app.post(
            "/api/v1/ai-chat/",
            json={
                "prompt": "",
                "model_id": "local:qwen3.5-4b",
                "stream": True,
                "file_ids": [file_id],
            },
        )

    assert resp.status_code == 200, resp.text
    assert "Describe and analyze the attached image(s)." in captured_call["prompt"]
    assert captured_call["image_urls"] and len(captured_call["image_urls"]) == 1
    assert captured_call["image_urls"][0].startswith("data:image/png;base64,")

    # Case B: supports_vision=False -> runtime_warning emitted, image_urls omitted
    captured_call.clear()
    no_vision_status = {
        "loaded": True,
        "model_id": "local:qwen3-8b",
        "n_ctx": 4096,
        "supports_vision": False,
        "cpu_fallback": False,
        "n_ctx_reduced": False,
        "runtime_backend": "cpu",
    }

    with patch(
        "services.local_model_service.local_model_service.ensure_loaded",
        new=AsyncMock(return_value=no_vision_status),
    ), patch(
        "services.local_model_service.local_model_service.get_status",
        return_value=no_vision_status,
    ), patch(
        "services.local_model_service.local_model_service.call_model",
        side_effect=_fake_call_model,
    ):
        resp2 = test_app.post(
            "/api/v1/ai-chat/",
            json={
                "prompt": "What is in this image?",
                "model_id": "local:qwen3-8b",
                "stream": True,
                "file_ids": [file_id],
            },
        )

    assert resp2.status_code == 200, resp2.text
    assert captured_call.get("image_urls") is None
    lines = [
        json.loads(line[len("data: "):])
        for line in resp2.text.splitlines()
        if line.startswith("data: ") and line != "data: [DONE]"
    ]
    meta_events = [p for p in lines if "metadata" in p]
    assert len(meta_events) >= 2  # early is_final=False + final is_final=True
    assert any(not p.get("is_final") for p in meta_events)
    assert any(p.get("is_final") is True for p in meta_events)
    for evt in meta_events:
        assert "vision projector" in evt["metadata"]["runtime_warning"].lower()


# ---------------------------------------------------------------------------
# 6. Regression tests: generic mmproj collision, shard preservation, custom ID
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_two_vision_models_sharing_generic_mmproj_filename_do_not_collide(
    tmp_path, db_proxy, monkeypatch
):
    import requests
    import urllib.request
    from services.gguf_inspector import find_matching_mmproj, resolve_local_mmproj_filename

    model_a_bytes = _make_gguf_bytes(b"qwen35-main")
    mmproj_a_bytes = _make_gguf_bytes(b"qwen35-mmproj")
    model_b_bytes = _make_gguf_bytes(b"qwen4-main")
    mmproj_b_bytes = _make_gguf_bytes(b"qwen4-mmproj")

    files = {
        "/org/qwen35-GGUF/resolve/main/Qwen3.5-9B-Q4_K_M.gguf": model_a_bytes,
        "/org/qwen35-GGUF/resolve/main/mmproj-F16.gguf": mmproj_a_bytes,
        "/org/qwen4-GGUF/resolve/main/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf": model_b_bytes,
        "/org/qwen4-GGUF/resolve/main/Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf": model_b_bytes,
        "/org/qwen4-GGUF/resolve/main/mmproj-F16.gguf": mmproj_b_bytes,
    }

    class _Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            pass

        def do_HEAD(self):
            body = files.get(self.path)
            if body is None:
                self.send_response(404)
                self.end_headers()
                return
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()

        def do_GET(self):
            body = files.get(self.path)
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
        hhd.merge_catalog_entries([
            {
                "id": "qwen35-collision-a",
                "name": "Qwen3.5 9B",
                "hf_repo": "org/qwen35-GGUF",
                "hf_filename": "Qwen3.5-9B-Q4_K_M.gguf",
                "sha256": hashlib.sha256(model_a_bytes).hexdigest(),
                "mmproj_filename": "mmproj-F16.gguf",
                "mmproj_sha256": hashlib.sha256(mmproj_a_bytes).hexdigest(),
                "supports_vision": True,
            },
            {
                "id": "qwen4-collision-b",
                "name": "Qwen4 35B A3B",
                "hf_repo": "org/qwen4-GGUF",
                "hf_filename": "Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf",
                "sha256": hashlib.sha256(model_b_bytes).hexdigest(),
                "mmproj_filename": "mmproj-F16.gguf",
                "mmproj_sha256": hashlib.sha256(mmproj_b_bytes).hexdigest(),
                "supports_vision": True,
            },
        ])

        orig_head = requests.Session.head
        orig_get = requests.Session.get

        def _rewrite(url: str) -> str:
            if url.startswith("https://huggingface.co/"):
                return f"http://127.0.0.1:{port}/" + url[len("https://huggingface.co/"):]
            return url

        monkeypatch.setattr(requests.Session, "head", lambda self, url, **kw: orig_head(self, _rewrite(url), **kw))
        monkeypatch.setattr(requests.Session, "get", lambda self, url, **kw: orig_get(self, _rewrite(url), **kw))
        monkeypatch.setattr(urllib.request, "urlopen", lambda *a, **kw: None)

        models_dir = tmp_path / "models"
        models_dir.mkdir()
        mgr = ModelManager(models_dir=str(models_dir))

        events_a = [e async for e in mgr.download_model("qwen35-collision-a")]
        assert events_a[-1]["status"] == "done"
        events_b = [e async for e in mgr.download_model("qwen4-collision-b")]
        assert events_b[-1]["status"] == "done"

        scoped_a = models_dir / resolve_local_mmproj_filename("Qwen3.5-9B-Q4_K_M.gguf", "mmproj-F16.gguf")
        scoped_b = models_dir / resolve_local_mmproj_filename(
            "Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf", "mmproj-F16.gguf"
        )
        assert scoped_a != scoped_b
        assert scoped_a.read_bytes() == mmproj_a_bytes
        assert scoped_b.read_bytes() == mmproj_b_bytes

        # Each model pairs with its own scoped projector
        model_a_path = models_dir / "Qwen3.5-9B-Q4_K_M.gguf"
        model_b_path = models_dir / "Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf"
        assert find_matching_mmproj(model_a_path, mmproj_filename="mmproj-F16.gguf") == str(scoped_a)
        assert find_matching_mmproj(model_b_path, mmproj_filename="mmproj-F16.gguf") == str(scoped_b)
        assert find_matching_mmproj(model_a_path) == str(scoped_a)
        assert find_matching_mmproj(model_b_path) == str(scoped_b)

        # Seeder registers both with their distinct scoped mmproj paths
        monkeypatch.setattr("services.local_model_seeder.MODELS_DIR", str(models_dir))
        synced = await sync_local_models_to_db(db_proxy)
        assert synced == 2
        docs = {d["id"]: d async for d in db_proxy["models"].find({})}
        assert docs["local:qwen35-collision-a"]["model_metadata"]["mmproj_path"] == str(scoped_a)
        assert docs["local:qwen4-collision-b"]["model_metadata"]["mmproj_path"] == str(scoped_b)

        # Deleting model A removes only model A's projector, leaving model B intact
        del_res = mgr.delete_model("qwen35-collision-a")
        assert del_res["status"] == "deleted"
        assert not scoped_a.exists()
        assert scoped_b.exists()
    finally:
        hhd.restore_builtin_catalog()
        httpd.shutdown()
        httpd.server_close()


@pytest.mark.asyncio
async def test_mmproj_sha_mismatch_preserves_verified_main_shards(tmp_path, monkeypatch):
    import requests
    import urllib.request

    shard1_bytes = _make_gguf_bytes(b"verified-shard-1")
    shard2_bytes = _make_gguf_bytes(b"verified-shard-2")
    bad_mmproj_bytes = _make_gguf_bytes(b"wrong-mmproj")

    files = {
        "/org/sharded-vl/resolve/main/ShardedVL-00001-of-00002.gguf": shard1_bytes,
        "/org/sharded-vl/resolve/main/ShardedVL-00002-of-00002.gguf": shard2_bytes,
        "/org/sharded-vl/resolve/main/mmproj-F16.gguf": bad_mmproj_bytes,
    }

    class _Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            pass

        def do_HEAD(self):
            body = files.get(self.path)
            if body is None:
                self.send_response(404)
                self.end_headers()
                return
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()

        def do_GET(self):
            body = files.get(self.path)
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
        hhd.merge_catalog_entries([
            {
                "id": "sharded-vl-mismatch",
                "name": "Sharded VL",
                "hf_repo": "org/sharded-vl",
                "hf_filename": "ShardedVL-00001-of-00002.gguf",
                "sha256": hashlib.sha256(shard1_bytes).hexdigest(),
                "mmproj_filename": "mmproj-F16.gguf",
                "mmproj_sha256": "0" * 64,
                "supports_vision": True,
            }
        ])

        orig_head = requests.Session.head
        orig_get = requests.Session.get

        def _rewrite(url: str) -> str:
            if url.startswith("https://huggingface.co/"):
                return f"http://127.0.0.1:{port}/" + url[len("https://huggingface.co/"):]
            return url

        monkeypatch.setattr(requests.Session, "head", lambda self, url, **kw: orig_head(self, _rewrite(url), **kw))
        monkeypatch.setattr(requests.Session, "get", lambda self, url, **kw: orig_get(self, _rewrite(url), **kw))
        monkeypatch.setattr(urllib.request, "urlopen", lambda *a, **kw: None)

        models_dir = tmp_path / "models"
        models_dir.mkdir()
        mgr = ModelManager(models_dir=str(models_dir))

        events = [e async for e in mgr.download_model("sharded-vl-mismatch")]
        assert events[-1]["status"] == "error"
        assert "mismatch" in events[-1]["detail"].lower()

        # Verified main shards must remain intact; only bad projector is deleted
        assert (models_dir / "ShardedVL-00001-of-00002.gguf").read_bytes() == shard1_bytes
        assert (models_dir / "ShardedVL-00002-of-00002.gguf").read_bytes() == shard2_bytes
        assert not (models_dir / "shardedvl-mmproj-F16.gguf").exists()
    finally:
        hhd.restore_builtin_catalog()
        httpd.shutdown()
        httpd.server_close()


@pytest.mark.asyncio
async def test_list_installed_custom_id_matches_seeder(tmp_path, db_proxy, monkeypatch):
    models_dir = tmp_path / "models"
    models_dir.mkdir()
    gguf_path = models_dir / "My Custom Model Q4_K_M.gguf"
    gguf_path.write_bytes(_make_gguf_bytes(b"custom-weights"))

    mgr = ModelManager(models_dir=str(models_dir))
    installed = mgr.list_installed()
    assert len(installed) == 1
    assert installed[0]["id"] == "custom-my-custom-model-q4_k_m"

    monkeypatch.setattr("services.local_model_seeder.MODELS_DIR", str(models_dir))
    synced = await sync_local_models_to_db(db_proxy)
    assert synced == 1
    docs = [d async for d in db_proxy["models"].find({})]
    assert len(docs) == 1
    assert docs[0]["id"] == f"local:{installed[0]['id']}"
