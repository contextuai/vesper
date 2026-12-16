"""
Tests for S4 managed llama-server runtime:
- Manifest & hardware-selected backend resolution
- Binary discovery order
- Airplane Lock blocking external runtime download while permitting loopback inference
- Safe zip/tar extraction (zip-slip / tar-slip guards)
- Mock HTTP llama-server /health, /v1/chat/completions (sync & SSE), /v1/completions (sync & SSE), /tokenize
- GPU -> CPU -> 4096 -> 512 fallback cascade + immediate abort on unknown model architecture
- SHA-256 ModelIntegrityError blocking process launch
- Local models router runtime endpoints & model_dispatcher local streaming
"""

from __future__ import annotations

import hashlib
import http.server
import io
import json
import sys
import tarfile
import threading
import zipfile
from pathlib import Path
from typing import Any, Dict, List
from unittest.mock import AsyncMock, patch

import pytest

import services.enterprise_policy as ep
import services.hf_hub_discovery as hhd
import services.llama_runtime_manifest as manifest
import services.local_model_service as lms
from services import net_guard
from services.llama_runtime_manager import LlamaRuntimeManager


@pytest.fixture(autouse=True)
def _reset_net_guard_and_env(monkeypatch):
    net_guard.clear_egress_ledger()
    try:
        net_guard.set_airplane_lock(False)
    except PermissionError:
        pass
    monkeypatch.delenv("VESPER_LLAMA_SERVER_BIN", raising=False)
    monkeypatch.delenv("VESPER_LLAMA_BACKEND", raising=False)
    monkeypatch.delenv("VESPER_LLAMA_RUNTIME_TAG", raising=False)
    monkeypatch.delenv("VESPER_LLAMA_DRAFT_MTP", raising=False)
    monkeypatch.delenv("VESPER_LLAMA_SPEC_DRAFT_N_MAX", raising=False)
    monkeypatch.delenv("VESPER_LLAMA_PARALLEL", raising=False)
    monkeypatch.delenv("VESPER_RUNTIMES_DIR", raising=False)
    monkeypatch.delenv("LOCAL_MODEL_GPU_LAYERS", raising=False)
    yield
    net_guard.clear_egress_ledger()
    try:
        net_guard.set_airplane_lock(False)
    except PermissionError:
        pass


def _make_gguf_bytes(payload: bytes = b"dummy-gguf") -> bytes:
    return b"GGUF\x03\x00\x00\x00" + payload


# ---------------------------------------------------------------------------
# 1. Manifest & fallback specs
# ---------------------------------------------------------------------------

def test_manifest_exact_assets_and_fallback(monkeypatch):
    assert manifest.DEFAULT_LLAMA_RUNTIME_TAG == "b13334"

    win_cuda = manifest.get_runtime_spec("windows", "AMD64", "cuda")
    assert win_cuda is not None
    assert [a["filename"] for a in win_cuda["archives"]] == [
        "llama-b13334-bin-win-cuda-12.4-x64.zip",
        "cudart-llama-bin-win-cuda-12.4-x64.zip",
    ]
    assert all(a["sha256"] for a in win_cuda["archives"])

    linux_cuda = manifest.get_runtime_spec("linux", "x86_64", "cuda")
    assert linux_cuda is not None
    assert [a["filename"] for a in linux_cuda["archives"]] == [
        "llama-b13334-bin-ubuntu-cuda-12.8-x64.tar.gz",
        "cudart-llama-b13334-bin-ubuntu-cuda-12.8-x64.tar.gz",
    ]
    assert all(a["sha256"] for a in linux_cuda["archives"])

    mac_metal = manifest.get_runtime_spec("darwin", "arm64", "metal")
    assert mac_metal is not None
    assert [a["filename"] for a in mac_metal["archives"]] == [
        "llama-b13334-bin-macos-arm64.tar.gz"
    ]
    assert mac_metal["archives"][0]["sha256"] == (
        "4a240b639fe857c7ae3cbce9a703eed8ed472e269943905ca42f6d060bb5e82e"
    )

    # Missing accelerated backend falls back to cpu (or metal on darwin/arm64)
    win_metal_fallback = manifest.get_runtime_spec("windows", "x86_64", "metal")
    assert win_metal_fallback is not None
    assert win_metal_fallback["backend"] == "cpu"
    assert win_metal_fallback["fallback_to_cpu"] is True
    assert win_metal_fallback["archives"][0]["filename"] == "llama-b13334-bin-win-cpu-x64.zip"

    # Tag override omits default tag digests
    monkeypatch.setenv("VESPER_LLAMA_RUNTIME_TAG", "b99999")
    lin_cpu = manifest.get_runtime_spec("linux", "x86_64", "cpu")
    assert lin_cpu is not None
    assert lin_cpu["tag"] == "b99999"
    assert lin_cpu["archives"][0]["filename"] == "llama-b13334-bin-ubuntu-x64.tar.gz".replace("b13334", "b99999")
    assert lin_cpu["archives"][0]["sha256"] is None


# ---------------------------------------------------------------------------
# 2. Binary discovery order
# ---------------------------------------------------------------------------

def test_runtime_discovery_priority(tmp_path, monkeypatch):
    mgr = LlamaRuntimeManager()
    bin_name = "llama-server.exe" if sys.platform == "win32" else "llama-server"

    monkeypatch.setenv("VESPER_RUNTIMES_DIR", str(tmp_path / "runtimes"))
    monkeypatch.setenv("VESPER_LLAMA_BACKEND", "cpu")
    monkeypatch.setattr("shutil.which", lambda _: None)

    # Managed cache discovery
    cache_dir = mgr.get_cache_dir(tag="b13334", backend="cpu") / "nested"
    cache_dir.mkdir(parents=True, exist_ok=True)
    cached_bin = cache_dir / bin_name
    cached_bin.write_bytes(b"fake-bin")

    # Ensure sidecar dir doesn't shadow cache during this check
    monkeypatch.setattr(
        "services.llama_runtime_manager._REPO_ROOT",
        tmp_path / "empty_repo",
    )
    assert mgr.find_binary() == cached_bin

    # Explicit VESPER_LLAMA_SERVER_BIN takes highest precedence
    env_bin = tmp_path / "override" / bin_name
    env_bin.parent.mkdir(parents=True, exist_ok=True)
    env_bin.write_bytes(b"override-bin")
    monkeypatch.setenv("VESPER_LLAMA_SERVER_BIN", str(env_bin))
    assert mgr.find_binary() == env_bin
    assert mgr.is_available() is True


# ---------------------------------------------------------------------------
# 3. Airplane Lock blocks external runtime download & zip/tar-slip guards
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_airplane_lock_blocks_runtime_download(tmp_path, monkeypatch):
    monkeypatch.setenv("VESPER_RUNTIMES_DIR", str(tmp_path / "runtimes"))
    monkeypatch.setenv("VESPER_LLAMA_BACKEND", "cpu")
    net_guard.set_airplane_lock(True)

    mgr = LlamaRuntimeManager()
    events: List[Dict[str, Any]] = []
    async for evt in mgr.install_runtime(backend="cpu"):
        events.append(evt)

    assert len(events) == 1
    assert events[0]["status"] == "error"
    assert events[0]["blocked"] is True
    assert "Airplane Lock" in events[0]["detail"]

    ledger = net_guard.get_egress_ledger()
    assert ledger["total_blocked_requests"] >= 1
    assert ledger["total_allowed_requests"] == 0


def test_safe_archive_extraction_blocks_traversal(tmp_path):
    evil_zip = tmp_path / "evil.zip"
    with zipfile.ZipFile(evil_zip, "w") as zf:
        zf.writestr("../../escaped.txt", "pwned")

    dest = tmp_path / "dest"
    dest.mkdir()
    with pytest.raises(ValueError, match="traversal|Unsafe"):
        LlamaRuntimeManager._safe_extract_zip(evil_zip, dest)

    evil_tar = tmp_path / "evil.tar.gz"
    with tarfile.open(evil_tar, "w:gz") as tf:
        data = b"pwned"
        info = tarfile.TarInfo(name="../escaped.txt")
        info.size = len(data)
        tf.addfile(info, io.BytesIO(data))

    with pytest.raises(ValueError, match="traversal|Unsafe"):
        LlamaRuntimeManager._safe_extract_tar(evil_tar, dest)


# ---------------------------------------------------------------------------
# 4. Mock HTTP llama-server (/health, /v1/chat/completions, /v1/completions, /tokenize)
# ---------------------------------------------------------------------------

class _MockLlamaServer:
    def __init__(self) -> None:
        self.requests: List[Dict[str, Any]] = []
        self.health_calls = 0
        self._server = None
        self._thread = None
        self.port = 0

    def __enter__(self):
        parent = self

        class _Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, format, *args):
                pass

            def do_GET(self):
                if self.path == "/health":
                    parent.health_calls += 1
                    if parent.health_calls == 1:
                        body = json.dumps({"status": "loading model"}).encode()
                        self.send_response(503)
                    else:
                        body = json.dumps({"status": "ok"}).encode()
                        self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                self.send_response(404)
                self.end_headers()

            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length) if length > 0 else b"{}"
                payload = json.loads(raw.decode("utf-8"))
                parent.requests.append({"path": self.path, "payload": payload})

                if self.path == "/tokenize":
                    tokens = list(range(len(payload.get("content", "").split())))
                    body = json.dumps({"tokens": tokens}).encode()
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return

                if self.path == "/v1/chat/completions":
                    if payload.get("stream"):
                        self.send_response(200)
                        self.send_header("Content-Type", "text/event-stream")
                        self.end_headers()
                        chunks = [
                            {"choices": [{"index": 0, "delta": {"content": "<think>plan</think>Hello "}, "finish_reason": None}]},
                            {"choices": [{"index": 0, "delta": {"content": "world"}, "finish_reason": None}]},
                            {"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 5, "completion_tokens": 4, "total_tokens": 9}},
                        ]
                        for ch in chunks:
                            self.wfile.write(f"data: {json.dumps(ch)}\n\n".encode())
                        self.wfile.write(b"data: [DONE]\n\n")
                        self.wfile.flush()
                        return

                    body = json.dumps({
                        "id": "llama-srv-1",
                        "object": "chat.completion",
                        "created": 123,
                        "model": payload.get("model", "local"),
                        "choices": [{
                            "index": 0,
                            "message": {
                                "role": "assistant",
                                "content": "<think>reasoning</think>Answer!",
                            },
                            "finish_reason": "stop",
                        }],
                        "usage": {"prompt_tokens": 10, "completion_tokens": 6, "total_tokens": 16},
                    }).encode()
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return

                if self.path == "/v1/completions":
                    if payload.get("stream"):
                        self.send_response(200)
                        self.send_header("Content-Type", "text/event-stream")
                        self.end_headers()
                        for txt, fin in [("return ", None), ("42", "stop")]:
                            ch = {"choices": [{"index": 0, "text": txt, "finish_reason": fin}]}
                            self.wfile.write(f"data: {json.dumps(ch)}\n\n".encode())
                        self.wfile.write(b"data: [DONE]\n\n")
                        self.wfile.flush()
                        return

                    body = json.dumps({
                        "id": "cmpl-srv-1",
                        "object": "text_completion",
                        "created": 123,
                        "choices": [{"index": 0, "text": "return 42", "finish_reason": "stop"}],
                        "usage": {"prompt_tokens": 4, "completion_tokens": 2, "total_tokens": 6},
                    }).encode()
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return

                self.send_response(404)
                self.end_headers()

        self._server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self.port = self._server.server_address[1]
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, exc_type, exc, tb):
        if self._server:
            self._server.shutdown()
            self._server.server_close()


@pytest.mark.asyncio
async def test_loopback_inference_under_airplane_lock(tmp_path):
    """Airplane Lock allows loopback HTTP inference across sync/stream chat, FIM, and tokenize."""
    gguf = tmp_path / "demo.gguf"
    gguf.write_bytes(_make_gguf_bytes(b"demo-weights"))

    with _MockLlamaServer() as mock_srv:
        class _LoopbackMgr:
            @property
            def is_running(self) -> bool:
                return True

            @property
            def base_url(self) -> str:
                return f"http://127.0.0.1:{mock_srv.port}"

            def is_available(self) -> bool:
                return True

            def get_recent_stderr(self):
                return []

            def get_runtime_status(self):
                return {"available": True, "binary_path": "/bin/llama-server", "backend": "cpu"}

            async def start(self, **kwargs):
                return self.base_url

            async def stop(self):
                pass

            def stop_sync(self):
                pass

        net_guard.set_airplane_lock(True)
        svc = lms.LocalModelService(runtime_manager=_LoopbackMgr())
        svc._loaded_model_path = str(gguf.resolve())
        svc._loaded_model_id = "demo"
        svc._loaded_n_ctx = 4096
        svc._loaded_n_gpu_layers = 0

        cfg = {"model_metadata": {"runtime": "llama-server", "gguf_path": str(gguf)}}

        # Sync chat via call_model (forwarding tools + grammar)
        res = await svc.call_model(
            prompt="Hi",
            model_id="demo",
            stream=False,
            model_config=cfg,
            tools=[{"type": "function", "function": {"name": "ping"}}],
            grammar='root ::= "Answer!"',
        )
        assert res["content"] == "Answer!"
        assert res["reasoning"] == "reasoning"
        assert res["tokens_used"]["total_tokens"] == 16

        # Streaming chat via call_model
        stream_gen = await svc.call_model(
            prompt="Hi",
            model_id="demo",
            stream=True,
            model_config=cfg,
        )
        chunks = [c async for c in stream_gen]
        joined = "".join(c.get("chunk", "") for c in chunks)
        thinking = "".join(c.get("thinking", "") for c in chunks)
        assert joined == "Hello world"
        assert thinking == "plan"
        assert chunks[-1]["is_final"] is True

        # Non-streaming & streaming /v1/completions
        comp = await svc.text_completion("demo", "def f():\n    ", model_config=cfg)
        assert comp["choices"][0]["text"] == "return 42"

        stream_comp = [c async for c in svc.stream_text_completion("demo", "def f():\n    ", model_config=cfg)]
        assert "".join(c["choices"][0]["text"] for c in stream_comp) == "return 42"

        # /tokenize
        tok_count = await svc.tokenize("one two three four")
        assert tok_count == 4

        # Zero external egress triggered
        assert net_guard.get_egress_ledger()["total_blocked_requests"] == 0


# ---------------------------------------------------------------------------
# 5. GPU -> CPU -> 4096 -> 512 fallback cascade & architecture abort
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_fallback_cascade_records_diagnostics(tmp_path, monkeypatch):
    gguf = tmp_path / "big.gguf"
    gguf.write_bytes(_make_gguf_bytes(b"big-weights"))

    calls: List[Dict[str, Any]] = []

    class _CascadeMgr:
        def __init__(self):
            self._running = False
            self._stderr = []

        @property
        def is_running(self):
            return self._running

        @property
        def base_url(self):
            return "http://127.0.0.1:17777" if self._running else None

        def is_available(self):
            return True

        def get_recent_stderr(self):
            return list(self._stderr)

        def get_runtime_status(self):
            return {"available": True, "binary_path": "/bin/llama-server", "backend": "cuda"}

        async def start(self, **kwargs):
            calls.append(kwargs)
            # Fail GPU (ngl=-1), fail CPU@16384, succeed at CPU@4096
            if kwargs["n_gpu_layers"] != 0 or kwargs["n_ctx"] > 4096:
                self._stderr = ["CUDA out of memory"]
                raise RuntimeError("llama-server exited early with code 1: CUDA out of memory")
            self._running = True
            return "http://127.0.0.1:17777"

        async def stop(self):
            self._running = False

        def stop_sync(self):
            self._running = False

    monkeypatch.setattr(lms, "_supports_gpu_offload", lambda: True)
    svc = lms.LocalModelService(runtime_manager=_CascadeMgr())
    monkeypatch.setattr(svc, "_compute_dynamic_n_ctx", lambda *a, **kw: 16384)

    await svc._ensure_model(str(gguf), model_id="big")

    assert len(calls) == 3
    assert calls[0]["n_gpu_layers"] == -1 and calls[0]["flash_attn"] is True
    assert calls[1]["n_gpu_layers"] == 0 and calls[1]["n_ctx"] == 16384 and calls[1]["flash_attn"] is False
    assert calls[2]["n_gpu_layers"] == 0 and calls[2]["n_ctx"] == 4096 and calls[2]["flash_attn"] is False

    status = svc.get_status()
    assert status["loaded"] is True
    assert status["cpu_fallback"] is True
    assert status["n_ctx_reduced"] is True
    assert status["requested_n_ctx"] == 16384
    assert status["n_ctx"] == 4096
    assert status["requested_n_gpu_layers"] == -1
    assert status["n_gpu_layers"] == 0
    assert "CUDA out of memory" in (status["fallback_reason"] or "")


@pytest.mark.asyncio
async def test_unknown_model_architecture_aborts_immediately(tmp_path, monkeypatch):
    gguf = tmp_path / "future.gguf"
    gguf.write_bytes(_make_gguf_bytes(b"future-weights"))

    attempts = []

    class _ArchFailMgr:
        @property
        def is_running(self):
            return False

        @property
        def base_url(self):
            return None

        def is_available(self):
            return True

        def get_recent_stderr(self):
            return ["error: unknown model architecture: 'gemma99'"]

        def get_runtime_status(self):
            return {"available": True, "binary_path": "/bin/llama-server", "backend": "cuda"}

        async def start(self, **kwargs):
            attempts.append(kwargs)
            raise RuntimeError("llama-server exited early with code 1")

        async def stop(self):
            pass

        def stop_sync(self):
            pass

    monkeypatch.setattr(lms, "_supports_gpu_offload", lambda: True)
    svc = lms.LocalModelService(runtime_manager=_ArchFailMgr())
    monkeypatch.setattr(svc, "_compute_dynamic_n_ctx", lambda *a, **kw: 8192)

    with pytest.raises(RuntimeError, match="gemma99"):
        await svc._ensure_model(str(gguf), model_id="future")

    assert len(attempts) == 1


# ---------------------------------------------------------------------------
# 6. SHA-256 ModelIntegrityError blocks process launch
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_sha256_integrity_error_blocks_process_launch(tmp_path):
    gguf = tmp_path / "tampered-s4.gguf"
    gguf.write_bytes(_make_gguf_bytes(b"bad-bytes"))

    hhd.merge_catalog_entries([
        {
            "id": "tampered-s4",
            "name": "Tampered S4",
            "hf_repo": "corp/s4",
            "hf_filename": "tampered-s4.gguf",
            "sha256": hashlib.sha256(b"expected-good-bytes").hexdigest(),
        }
    ])

    start_called = False

    class _GuardMgr:
        @property
        def is_running(self):
            return False

        @property
        def base_url(self):
            return None

        def is_available(self):
            return True

        def get_recent_stderr(self):
            return []

        async def start(self, **kwargs):
            nonlocal start_called
            start_called = True
            return "http://127.0.0.1:18888"

        async def stop(self):
            pass

    svc = lms.LocalModelService(runtime_manager=_GuardMgr())
    with pytest.raises(ep.ModelIntegrityError):
        await svc._ensure_model(str(gguf))

    assert start_called is False


# ---------------------------------------------------------------------------
# 7. Router runtime endpoints & model_dispatcher custom GGUF support
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_local_models_runtime_endpoints():
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from routers.local_models import router as lm_router

    app = FastAPI()
    app.include_router(lm_router)
    client = TestClient(app)

    res = client.get("/api/v1/local-models/runtime/status")
    assert res.status_code == 200
    data = res.json()
    assert "available" in data
    assert "backend" in data

    with patch(
        "services.local_model_service.local_model_service.unload_model",
        new=AsyncMock(return_value=None),
    ):
        unload_res = client.post("/api/v1/local-models/unload")
        assert unload_res.status_code == 200
        assert unload_res.json()["status"] == "unloaded"

    async def _fake_install(backend=None):
        yield {"status": "starting", "percent": 0.0}
        yield {"status": "done", "percent": 100.0, "backend": backend or "cpu"}

    with patch(
        "services.llama_runtime_manager.llama_runtime_manager.install_runtime",
        side_effect=_fake_install,
    ):
        sse_res = client.post("/api/v1/local-models/runtime/install", json={"backend": "cpu"})
        assert sse_res.status_code == 200
        assert '"status": "done"' in sse_res.text


@pytest.mark.asyncio
async def test_model_dispatcher_local_stream_supports_custom_gguf(tmp_path):
    from services.model_dispatcher import _local_stream

    custom_gguf = tmp_path / "my-custom-model.gguf"
    custom_gguf.write_bytes(_make_gguf_bytes(b"custom"))

    async def _fake_stream(**kwargs):
        assert kwargs["model_config"]["model_metadata"]["gguf_path"] == str(custom_gguf)
        yield {"choices": [{"delta": {"content": "hello "}, "finish_reason": None}]}
        yield {"choices": [{"delta": {"content": "custom"}, "finish_reason": "stop"}], "usage": {"total_tokens": 2}}

    with patch(
        "services.local_model_service.local_model_service.is_runtime_available",
        return_value=True,
    ), patch(
        "services.model_manager.model_manager.list_installed",
        return_value=[{
            "id": "custom-my-custom-model",
            "filename": "my-custom-model.gguf",
            "path": str(custom_gguf),
        }],
    ), patch(
        "services.local_model_service.local_model_service.stream_chat_completion",
        side_effect=_fake_stream,
    ):
        events = [
            evt
            async for evt in _local_stream(
                "custom-my-custom-model",
                [{"role": "user", "content": "hi"}],
                temperature=0.5,
                max_tokens=100,
                top_p=1.0,
                stop=None,
            )
        ]

    assert [e.get("content") for e in events if e["type"] == "delta"] == ["hello ", "custom"]
    assert events[-1]["type"] == "done"
    assert events[-1]["finish_reason"] == "stop"


@pytest.mark.asyncio
async def test_ensure_model_enables_draft_mtp_with_fallback_retry(tmp_path, monkeypatch):
    import struct

    def _pstr(s: str) -> bytes:
        raw = s.encode("utf-8")
        return struct.pack("<Q", len(raw)) + raw

    pairs = [
        ("general.architecture", 8, "qwen4exp"),
        ("qwen4exp.context_length", 4, 1048576),
        ("qwen4exp.block_count", 4, 41),
        ("qwen4exp.expert_count", 4, 256),
        ("qwen4exp.expert_used_count", 4, 8),
        ("qwen4exp.nextn_predict_layers", 4, 1),
    ]
    hdr = bytearray(b"GGUF" + struct.pack("<IQQ", 3, 120, len(pairs)))
    for k, vt, val in pairs:
        hdr.extend(_pstr(k) + struct.pack("<I", vt))
        hdr.extend(struct.pack("<I", int(val)) if vt == 4 else _pstr(str(val)))

    gguf = tmp_path / "qwen4exp-mtp.gguf"
    gguf.write_bytes(bytes(hdr))

    calls: List[Dict[str, Any]] = []

    class _MtpMgr:
        def __init__(self, fail_first: bool = False):
            self._running = False
            self._fail_first = fail_first

        @property
        def is_running(self):
            return self._running

        @property
        def base_url(self):
            return "http://127.0.0.1:17799" if self._running else None

        def is_available(self):
            return True

        def get_recent_stderr(self):
            return []

        def get_runtime_status(self):
            return {"available": True, "binary_path": "/bin/llama-server", "backend": "metal"}

        async def start(self, **kwargs):
            calls.append(kwargs)
            if self._fail_first and len(calls) == 1:
                raise RuntimeError("draft-mtp initialization failed")
            self._running = True
            return "http://127.0.0.1:17799"

        async def stop(self):
            self._running = False

        def stop_sync(self):
            self._running = False

    monkeypatch.setattr(lms, "_supports_gpu_offload", lambda: True)

    # Default auto: enables draft-mtp with n_max=2, and if MTP init fails retries GPU without draft-mtp
    svc = lms.LocalModelService(runtime_manager=_MtpMgr(fail_first=True))
    await svc._ensure_model(str(gguf), model_id="qwen4exp-mtp")
    assert len(calls) == 2
    assert calls[0]["n_gpu_layers"] == -1
    assert calls[0]["spec_type"] == "draft-mtp"
    assert calls[0]["spec_draft_n_max"] == 2
    assert calls[1]["n_gpu_layers"] == -1
    assert "spec_type" not in calls[1]

    # Env override disables draft-mtp cleanly
    calls.clear()
    monkeypatch.setenv("VESPER_LLAMA_DRAFT_MTP", "off")
    svc2 = lms.LocalModelService(runtime_manager=_MtpMgr(fail_first=False))
    await svc2._ensure_model(str(gguf), model_id="qwen4exp-mtp")
    assert len(calls) == 1
    assert "spec_type" not in calls[0]
