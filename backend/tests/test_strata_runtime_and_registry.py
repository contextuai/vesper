"""
Tests for SPEC-35 Phase 2 Backend:
- Strata runtime manifest & GitHub asset matching
- StrataRuntimeManager discovery, Airplane Lock, safe archive extraction, SHA-256,
  strict MoE compatibility gating, and subprocess start/health/stop
- RuntimeRegistry settings persistence, auto/pinned routing, and compatibility errors
- LocalModelService dual-runtime mutual exclusion, physical-core threading, offload_plan
  cascade, and active_runtime_id / offload_mode status & benchmark fields
- FastAPI router endpoints (/runtimes, /runtimes/config, /{model_id}/compatibility,
  /runtime/install with runtime_id, /{model_id}/preload & /benchmark with runtime_id,
  and /catalog + /installed enrichment)
"""

from __future__ import annotations

import hashlib
import http.server
import io
import json
import os
import stat
import struct
import sys
import tarfile
import threading
import zipfile
from pathlib import Path
from typing import Any, Dict, List
from unittest.mock import AsyncMock, patch

import pytest

import services.local_model_service as lms
import services.strata_runtime_manifest as strata_manifest
from services import net_guard
from services.runtime_base import (
    ModelProfile,
    RuntimeCompatibility,
    RuntimeCompatibilityError,
    RuntimeLaunchConfig,
    safe_extract_archive,
)
from services.runtime_registry import RuntimeRegistry
from services.strata_runtime_manager import StrataRuntimeManager


@pytest.fixture(autouse=True)
def _reset_env_and_net_guard(tmp_path, monkeypatch):
    net_guard.clear_egress_ledger()
    try:
        net_guard.set_airplane_lock(False)
    except PermissionError:
        pass
    monkeypatch.setenv("VESPER_DEVELOPER_SETTINGS_PATH", str(tmp_path / "developer_settings.json"))
    monkeypatch.delenv("VESPER_STRATA_BIN", raising=False)
    monkeypatch.delenv("VESPER_STRATA_BACKEND", raising=False)
    monkeypatch.delenv("VESPER_STRATA_RUNTIME_TAG", raising=False)
    monkeypatch.delenv("VESPER_LLAMA_SERVER_BIN", raising=False)
    monkeypatch.delenv("VESPER_LLAMA_BACKEND", raising=False)
    monkeypatch.delenv("VESPER_RUNTIMES_DIR", raising=False)
    monkeypatch.delenv("LOCAL_MODEL_GPU_LAYERS", raising=False)
    yield
    net_guard.clear_egress_ledger()
    try:
        net_guard.set_airplane_lock(False)
    except PermissionError:
        pass


def _pack_str(s: str) -> bytes:
    raw = s.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def _make_gguf_header(
    arch: str = "qwen3moe",
    file_type: int = 15,
    ctx_len: int = 32768,
    block_count: int = 48,
    expert_count: int = 128,
    expert_used_count: int = 8,
) -> bytes:
    kv_pairs: List[bytes] = []

    def add_str(k: str, v: str) -> None:
        kv_pairs.append(_pack_str(k) + struct.pack("<I", 8) + _pack_str(v))

    def add_u32(k: str, v: int) -> None:
        kv_pairs.append(_pack_str(k) + struct.pack("<I", 4) + struct.pack("<I", v))

    add_str("general.architecture", arch)
    add_u32("general.file_type", file_type)
    add_u32(f"{arch}.context_length", ctx_len)
    if block_count > 0:
        add_u32(f"{arch}.block_count", block_count)
    if expert_count > 0:
        add_u32(f"{arch}.expert_count", expert_count)
    if expert_used_count > 0:
        add_u32(f"{arch}.expert_used_count", expert_used_count)

    buf = bytearray()
    buf.extend(b"GGUF")
    buf.extend(struct.pack("<I", 3))
    buf.extend(struct.pack("<Q", 1))
    buf.extend(struct.pack("<Q", len(kv_pairs)))
    for item in kv_pairs:
        buf.extend(item)
    return bytes(buf)


# ---------------------------------------------------------------------------
# 1. Strata Manifest & Asset Selection
# ---------------------------------------------------------------------------

def test_strata_manifest_spec_and_asset_selection(monkeypatch):
    assert strata_manifest.DEFAULT_STRATA_RUNTIME_TAG == "latest"
    assert strata_manifest.STRATA_GITHUB_REPO == "Niko1221/Strata"
    assert strata_manifest.STRATA_RELEASES_API == "https://api.github.com/repos/Niko1221/Strata/releases"

    win_cuda = strata_manifest.get_strata_runtime_spec("windows", "AMD64", "cuda")
    assert win_cuda["license"] == "MIT"
    assert win_cuda["os"] == "windows"
    assert win_cuda["arch"] == "x86_64"
    assert win_cuda["backend"] == "cuda"
    assert win_cuda["tag"] == "latest"
    assert "windows" in win_cuda["os_tokens"]
    assert "x64" in win_cuda["arch_tokens"]

    mac_metal = strata_manifest.get_strata_runtime_spec("darwin", "arm64", None)
    assert mac_metal["os"] == "darwin"
    assert mac_metal["arch"] == "arm64"
    assert mac_metal["backend"] == "metal"

    monkeypatch.setenv("VESPER_STRATA_RUNTIME_TAG", "v0.4.1")
    lin_vk = strata_manifest.get_strata_runtime_spec("linux", "x86_64", "vulkan")
    assert lin_vk["tag"] == "v0.4.1"
    assert lin_vk["release_url"].endswith("/tags/v0.4.1")

    assets = [
        {"name": "strata-linux-x86_64-vulkan.tar.gz.sha256", "browser_download_url": "https://example/sha"},
        {"name": "strata-windows-x64-cuda.zip", "browser_download_url": "https://example/win-cuda.zip"},
        {"name": "strata-linux-x86_64-cpu.tar.gz", "browser_download_url": "https://example/lin-cpu.tar.gz"},
        {"name": "strata-linux-x86_64-vulkan.tar.gz", "browser_download_url": "https://example/lin-vk.tar.gz"},
        {"name": "strata-macos-arm64-metal.tar.gz", "browser_download_url": "https://example/mac-metal.tar.gz"},
    ]
    assert strata_manifest.select_release_asset(assets, win_cuda)["name"] == "strata-windows-x64-cuda.zip"
    assert strata_manifest.select_release_asset(assets, lin_vk)["name"] == "strata-linux-x86_64-vulkan.tar.gz"
    assert strata_manifest.select_release_asset(assets, mac_metal)["name"] == "strata-macos-arm64-metal.tar.gz"

    # When cuda asset is missing on linux, falls back to linux cpu build rather than windows cuda
    lin_cuda = strata_manifest.get_strata_runtime_spec("linux", "x86_64", "cuda")
    assert strata_manifest.select_release_asset(assets, lin_cuda)["name"] == "strata-linux-x86_64-cpu.tar.gz"

    # Real Niko1221/Strata release layout: prefer strata-control CLI over GUI installers & helper packs
    real_release_assets = [
        {"name": "Strata-0.2.31-macos-arm64.dmg", "browser_download_url": "https://example/Strata.dmg"},
        {"name": "Strata-0.2.31-linux-x86_64.AppImage", "browser_download_url": "https://example/Strata.AppImage"},
        {"name": "Strata-0.2.31-windows-x64-setup.exe", "browser_download_url": "https://example/Strata-setup.exe"},
        {"name": "Strata.app.tar.gz", "browser_download_url": "https://example/Strata.app.tar.gz"},
        {"name": "strata-q4-lite-0.1.79-macos-arm64-metal.tar.gz", "browser_download_url": "https://example/q4-lite.tar.gz"},
        {"name": "strata-control-0.1.80-macos-arm64.tar.gz", "browser_download_url": "https://example/control-mac.tar.gz"},
        {"name": "strata-control-0.1.80-linux-x86_64.tar.gz", "browser_download_url": "https://example/control-lin.tar.gz"},
        {"name": "strata-control-0.1.80-windows-x86_64.zip", "browser_download_url": "https://example/control-win.zip"},
    ]
    assert strata_manifest.select_release_asset(real_release_assets, mac_metal)["name"] == "strata-control-0.1.80-macos-arm64.tar.gz"
    assert strata_manifest.select_release_asset(real_release_assets, lin_cuda)["name"] == "strata-control-0.1.80-linux-x86_64.tar.gz"
    assert strata_manifest.select_release_asset(real_release_assets, win_cuda)["name"] == "strata-control-0.1.80-windows-x86_64.zip"


# ---------------------------------------------------------------------------
# 2. StrataRuntimeManager Discovery, Security Guards & Installer
# ---------------------------------------------------------------------------

def test_strata_discovery_priority(tmp_path, monkeypatch):
    mgr = StrataRuntimeManager()
    bin_name = "strata.exe" if sys.platform == "win32" else "strata"

    monkeypatch.setenv("VESPER_RUNTIMES_DIR", str(tmp_path / "runtimes"))
    monkeypatch.setenv("VESPER_STRATA_BACKEND", "cpu")
    monkeypatch.setattr("shutil.which", lambda _: None)
    monkeypatch.setattr("services.strata_runtime_manager._REPO_ROOT", tmp_path / "empty_repo")

    assert mgr.find_binary() is None
    assert mgr.is_available() is False

    # 3. Managed cache
    cache_bin = mgr.get_cache_dir(tag="latest", backend="cpu") / bin_name
    cache_bin.parent.mkdir(parents=True, exist_ok=True)
    cache_bin.write_bytes(b"cache-strata")
    assert mgr.find_binary() == cache_bin

    # 2. Bundled sidecar runtimes/strata beats cache
    sidecar_bin = tmp_path / "repo" / "frontend" / "src-tauri" / "sidecar" / "runtimes" / "strata" / "cpu" / bin_name
    sidecar_bin.parent.mkdir(parents=True, exist_ok=True)
    sidecar_bin.write_bytes(b"bundled-strata")
    monkeypatch.setattr("services.strata_runtime_manager._REPO_ROOT", tmp_path / "repo")
    assert mgr.find_binary() == sidecar_bin

    # 1. Explicit VESPER_STRATA_BIN beats everything
    env_bin = tmp_path / "override" / bin_name
    env_bin.parent.mkdir(parents=True, exist_ok=True)
    env_bin.write_bytes(b"env-strata")
    monkeypatch.setenv("VESPER_STRATA_BIN", str(env_bin))
    assert mgr.find_binary() == env_bin
    assert mgr.is_available() is True


@pytest.mark.asyncio
async def test_strata_airplane_lock_blocks_install(tmp_path, monkeypatch):
    monkeypatch.setenv("VESPER_RUNTIMES_DIR", str(tmp_path / "runtimes"))
    monkeypatch.setenv("VESPER_STRATA_BACKEND", "cpu")
    net_guard.set_airplane_lock(True)

    mgr = StrataRuntimeManager()
    events = [evt async for evt in mgr.install_runtime(backend="cpu")]

    assert len(events) == 1
    assert events[0]["status"] == "error"
    assert events[0]["blocked"] is True
    assert "Airplane Lock" in events[0]["detail"]
    ledger = net_guard.get_egress_ledger()
    assert ledger["total_blocked_requests"] >= 1
    assert ledger["total_allowed_requests"] == 0


def test_strata_safe_archive_blocks_zip_and_tar_slip(tmp_path):
    dest = tmp_path / "extract"
    dest.mkdir()

    evil_zip = tmp_path / "evil.zip"
    with zipfile.ZipFile(evil_zip, "w") as zf:
        zf.writestr("../../pwn.txt", "bad")
    with pytest.raises(ValueError, match="traversal|Unsafe"):
        safe_extract_archive(evil_zip, dest)

    evil_tar = tmp_path / "evil.tar.gz"
    with tarfile.open(evil_tar, "w:gz") as tf:
        info = tarfile.TarInfo("../pwn.txt")
        info.size = 3
        tf.addfile(info, io.BytesIO(b"bad"))
    with pytest.raises(ValueError, match="traversal|Unsafe"):
        safe_extract_archive(evil_tar, dest)


@pytest.mark.asyncio
async def test_strata_install_from_mock_release_and_sha256_mismatch(tmp_path, monkeypatch):
    monkeypatch.setenv("VESPER_RUNTIMES_DIR", str(tmp_path / "runtimes"))
    monkeypatch.setenv("VESPER_STRATA_BACKEND", "cpu")

    bin_name = "strata.exe" if sys.platform == "win32" else "strata"
    tar_buf = io.BytesIO()
    with tarfile.open(fileobj=tar_buf, mode="w:gz") as tf:
        payload = b"#!/bin/sh\necho strata\n"
        info = tarfile.TarInfo(f"strata-pkg/{bin_name}")
        info.size = len(payload)
        tf.addfile(info, io.BytesIO(payload))
    tar_bytes = tar_buf.getvalue()
    good_sha = hashlib.sha256(tar_bytes).hexdigest()

    spec = strata_manifest.get_strata_runtime_spec(backend="cpu")
    asset_name = f"strata-{spec['os']}-{spec['arch']}-cpu.tar.gz"

    class _FakeStreamResp:
        def __init__(self, data: bytes, status_code: int = 200):
            self._data = data
            self.status_code = status_code
            self.headers = {"Content-Length": str(len(data))}

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        def raise_for_status(self):
            if self.status_code >= 400:
                raise RuntimeError(f"HTTP {self.status_code}")

        async def aiter_bytes(self, chunk_size: int = 1024):
            yield self._data

    class _FakeJsonResp:
        def __init__(self, payload: Dict[str, Any], status_code: int = 200):
            self._payload = payload
            self.status_code = status_code

        def raise_for_status(self):
            if self.status_code >= 400:
                raise RuntimeError(f"HTTP {self.status_code}")

        def json(self):
            return self._payload

    expected_digest = f"sha256:{good_sha}"

    class _FakeClient:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def get(self, url, **kwargs):
            return _FakeJsonResp({
                "tag_name": "v0.4.0",
                "assets": [{
                    "name": asset_name,
                    "browser_download_url": f"https://github.com/Niko1221/Strata/releases/download/v0.4.0/{asset_name}",
                    "digest": expected_digest,
                    "size": len(tar_bytes),
                }],
            })

        def stream(self, method, url, **kwargs):
            return _FakeStreamResp(tar_bytes)

    monkeypatch.setattr("httpx.AsyncClient", _FakeClient)

    mgr = StrataRuntimeManager()
    events = [evt async for evt in mgr.install_runtime(backend="cpu")]
    statuses = [e["status"] for e in events]
    assert statuses[0] == "starting"
    assert "downloading" in statuses
    assert "extracting" in statuses
    assert statuses[-1] == "done"

    installed_bin = Path(events[-1]["binary_path"])
    assert installed_bin.is_file()
    if os.name != "nt":
        assert bool(installed_bin.stat().st_mode & stat.S_IXUSR)

    # Now test SHA-256 mismatch in a fresh cache dir
    monkeypatch.setenv("VESPER_RUNTIMES_DIR", str(tmp_path / "runtimes_bad"))
    expected_digest = "sha256:" + ("0" * 64)
    events_bad = [evt async for evt in mgr.install_runtime(backend="cpu")]
    assert events_bad[-1]["status"] == "error"
    assert "SHA-256 mismatch" in events_bad[-1]["detail"]


# ---------------------------------------------------------------------------
# 3. Compatibility Gating
# ---------------------------------------------------------------------------

def test_strata_compatibility_checks():
    mgr = StrataRuntimeManager()
    assert mgr.runtime_id == "strata"
    assert mgr.display_name == "Strata (MoE Turbo)"
    assert mgr.license_name == "MIT"
    assert mgr.capabilities.supports_arbitrary_gguf is False
    assert mgr.capabilities.supports_moe_expert_cache is True
    assert mgr.capabilities.supports_gbnf_grammar is False

    dense = ModelProfile(
        model_id="llama-3-8b",
        model_path="/tmp/llama.gguf",
        architecture="llama",
        quantization="Q4_K_M",
        is_moe=False,
    )
    res_dense = mgr.check_model_compatibility(dense)
    assert res_dense.compatible is False
    assert "llama-server" in res_dense.reason

    unsupported_moe = ModelProfile(
        model_id="gemma4-26b-a4b",
        model_path="/tmp/gemma4.gguf",
        architecture="gemma4",
        quantization="Q4_K_M",
        is_moe=True,
        expert_count=128,
    )
    res_gemma = mgr.check_model_compatibility(unsupported_moe)
    assert res_gemma.compatible is False

    bad_quant_moe = ModelProfile(
        model_id="qwen3-moe-q3",
        model_path="/tmp/qwen3moe.gguf",
        architecture="qwen3moe",
        quantization="Q3_K_S",
        is_moe=True,
        expert_count=128,
    )
    res_quant = mgr.check_model_compatibility(bad_quant_moe)
    assert res_quant.compatible is False
    assert res_quant.requires_repack is True

    good_moe = ModelProfile(
        model_id="qwen3-30b-a3b",
        model_path="/tmp/qwen3-30b-a3b.gguf",
        architecture="qwen3moe",
        quantization="UD-Q4_K_XL",
        is_moe=True,
        expert_count=128,
        expert_used_count=8,
    )
    res_good = mgr.check_model_compatibility(good_moe)
    assert res_good.compatible is True
    assert res_good.recommended is True

    qwen4_exp = ModelProfile(
        model_id="qwen4-35b-a3b",
        model_path="/tmp/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf",
        architecture="qwen4exp",
        quantization="UD-Q4_K_XL",
        is_moe=True,
        expert_count=256,
        expert_used_count=8,
    )
    res_qwen4 = mgr.check_model_compatibility(qwen4_exp)
    assert res_qwen4.compatible is True
    assert res_qwen4.recommended is True

    pack = ModelProfile(
        model_id="strata-pack",
        model_path="/tmp/pack/strata-qwen.json",
        strata_config_path="/tmp/pack/strata-qwen.json",
    )
    res_pack = mgr.check_model_compatibility(pack)
    assert res_pack.compatible is True
    assert res_pack.recommended is True

    catalog_forced = mgr.check_model_compatibility(
        dense,
        catalog_entry={"supported_runtimes": ["llama-server", "strata"]},
    )
    assert catalog_forced.compatible is True


# ---------------------------------------------------------------------------
# 4. Mock Strata Server Subprocess Lifecycle (start_with_config / health / stop)
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_strata_start_with_config_health_and_stop(tmp_path, monkeypatch):
    args_log = tmp_path / "strata_args.json"
    mock_script = tmp_path / "mock_strata.py"
    mock_script.write_text(
        f"""#!/usr/bin/env python3
import http.server
import json
import sys
from pathlib import Path

Path({str(args_log)!r}).write_text(json.dumps(sys.argv[1:]), encoding="utf-8")

args = sys.argv[1:]
port = int(args[args.index("--port") + 1])

class Handler(http.server.BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass
    def do_GET(self):
        if self.path in ("/health", "/v1/models"):
            body = json.dumps({{"status": "ok", "data": []}}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        self.send_response(404)
        self.end_headers()

srv = http.server.ThreadingHTTPServer(("127.0.0.1", port), Handler)
srv.serve_forever()
""",
        encoding="utf-8",
    )

    if sys.platform == "win32":
        wrapper = tmp_path / "strata.bat"
        wrapper.write_text(f'@"{sys.executable}" "{mock_script}" %*\n', encoding="utf-8")
        bin_path = wrapper
    else:
        mock_script.chmod(0o755)
        bin_path = mock_script

    monkeypatch.setenv("VESPER_STRATA_BIN", str(bin_path))
    monkeypatch.setenv("VESPER_STRATA_START_TIMEOUT", "10")

    mgr = StrataRuntimeManager()
    # 1. Raw GGUF launch uses `strata launch --model-path ... --access local --listen 127.0.0.1 --port ... --context ...`
    base_url = await mgr.start_with_config(
        RuntimeLaunchConfig(model_path="/tmp/qwen3-moe.gguf", model_id="qwen3-30b-a3b")
    )
    try:
        assert mgr.is_running is True
        assert mgr.base_url == base_url
        argv = json.loads(args_log.read_text(encoding="utf-8"))
        assert argv[0] == "launch"
        assert argv[argv.index("--model-path") + 1] == "/tmp/qwen3-moe.gguf"
        assert "--config" not in argv
        assert "--host" not in argv
        assert argv[argv.index("--access") + 1] == "local"
        assert argv[argv.index("--listen") + 1] == "127.0.0.1"
        assert "--yes" in argv
        assert "--no-tui" in argv
        assert "--no-api-key" in argv
        assert argv[argv.index("--context") + 1] == "8192"
    finally:
        await mgr.stop()

    assert mgr.is_running is False
    assert mgr.base_url is None

    # 2. Config-backed run uses `strata serve --config <json> --host 127.0.0.1 --port <port> --quiet`
    cfg_file = tmp_path / "strata-qwen4.json"
    cfg_file.write_text("{}", encoding="utf-8")
    base_url_cfg = await mgr.start_with_config(
        RuntimeLaunchConfig(
            model_path="/tmp/qwen4.gguf",
            model_id="qwen4-35b-a3b",
            strata_config_path=str(cfg_file),
        )
    )
    try:
        assert mgr.is_running is True
        assert mgr.base_url == base_url_cfg
        argv_cfg = json.loads(args_log.read_text(encoding="utf-8"))
        assert argv_cfg[0] == "serve"
        assert argv_cfg[argv_cfg.index("--config") + 1] == str(cfg_file)
        assert argv_cfg[argv_cfg.index("--host") + 1] == "127.0.0.1"
        assert "--quiet" in argv_cfg
        assert "--no-tui" not in argv_cfg
    finally:
        await mgr.stop()

    assert mgr.is_running is False
    assert mgr.base_url is None


@pytest.mark.asyncio
async def test_strata_detached_launch_lifecycle_and_stop(tmp_path, monkeypatch):
    calls_log = tmp_path / "detached_calls.json"
    mock_bin = tmp_path / "mock_strata_detached.py"
    mock_bin.write_text(
        f"""#!/usr/bin/env python3
import http.server
import json
import os
import signal
import sys
import time
from pathlib import Path

log_file = Path({str(calls_log)!r})
args = sys.argv[1:]
pid_file = Path({str(tmp_path / "daemon.pid")!r})
if "--serve-daemon" in args:
    port = int(args[args.index("--port") + 1])
    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass
        def do_GET(self):
            if self.path == "/health":
                body = json.dumps({{"status": "ok"}}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            self.send_response(404)
            self.end_headers()
    http.server.ThreadingHTTPServer(("127.0.0.1", port), Handler).serve_forever()
    sys.exit(0)

prev = json.loads(log_file.read_text(encoding="utf-8")) if log_file.exists() else []
prev.append(args)
log_file.write_text(json.dumps(prev), encoding="utf-8")

if args[:1] == ["launch"] and "--stop" in args:
    if pid_file.exists():
        os.kill(int(pid_file.read_text()), signal.SIGTERM)
        pid_file.unlink(missing_ok=True)
    sys.exit(0)

port = int(args[args.index("--port") + 1])

# Real `strata launch --no-tui` starts background daemon and exits 0
import subprocess
daemon = subprocess.Popen(
    [sys.executable, __file__, "--serve-daemon", "--port", str(port)],
    start_new_session=True,
    stdout=subprocess.DEVNULL,
    stderr=subprocess.DEVNULL,
)
pid_file.write_text(str(daemon.pid), encoding="utf-8")
sys.exit(0)
""",
        encoding="utf-8",
    )
    if sys.platform != "win32":
        mock_bin.chmod(0o755)
        bin_path = mock_bin
    else:
        wrapper = tmp_path / "strata_detached.bat"
        wrapper.write_text(f'@"{sys.executable}" "{mock_bin}" %*\n', encoding="utf-8")
        bin_path = wrapper

    monkeypatch.setenv("VESPER_STRATA_BIN", str(bin_path))
    monkeypatch.setenv("VESPER_STRATA_START_TIMEOUT", "10")

    mgr = StrataRuntimeManager()
    base_url = await mgr.start_with_config(
        RuntimeLaunchConfig(model_path="/tmp/qwen4-35b-a3b.gguf", model_id="qwen4-35b-a3b")
    )
    assert base_url.startswith("http://127.0.0.1:")
    assert mgr.is_running is True

    await mgr.stop()
    assert mgr.is_running is False
    recorded = json.loads(calls_log.read_text(encoding="utf-8"))
    assert recorded[-1] == ["launch", "--stop"]


@pytest.mark.skipif(os.name == "nt", reason="POSIX execute permission test")
def test_strata_extract_and_python312_executable_permissions(tmp_path):
    archive = tmp_path / "strata-control-v0.2.31-macos-arm64.tar.gz"
    with tarfile.open(archive, "w:gz") as tf:
        for rel_path, content in [
            ("strata/bin/strata", b"#!/bin/sh\necho ok\n"),
            ("strata/python/bin/python3.12", b"#!/bin/sh\necho py\n"),
            ("strata/lib/libggml.dylib", b"dylib"),
        ]:
            info = tarfile.TarInfo(name=rel_path)
            info.size = len(content)
            # Explicitly clear +x in archive metadata to ensure installer/repair sets it
            info.mode = 0o644
            tf.addfile(info, io.BytesIO(content))

    dest = tmp_path / "extracted"
    dest.mkdir()
    safe_extract_archive(archive, dest)
    StrataRuntimeManager._ensure_posix_executable(dest)

    strata_bin = dest / "strata" / "bin" / "strata"
    py_bin = dest / "strata" / "python" / "bin" / "python3.12"
    dylib = dest / "strata" / "lib" / "libggml.dylib"
    assert strata_bin.stat().st_mode & stat.S_IXUSR
    assert py_bin.stat().st_mode & stat.S_IXUSR
    assert dylib.stat().st_mode & stat.S_IXUSR

    # Also verify pre-launch repair for pre-existing cached extractions
    py_bin.chmod(0o644)
    assert not (py_bin.stat().st_mode & stat.S_IXUSR)
    StrataRuntimeManager._ensure_bundled_python_executable(strata_bin)
    assert py_bin.stat().st_mode & stat.S_IXUSR


# ---------------------------------------------------------------------------
# 5. RuntimeRegistry Persistence & Routing
# ---------------------------------------------------------------------------

def test_runtime_registry_persistence_and_routing(tmp_path):
    settings_file = tmp_path / "developer_settings.json"
    settings_file.write_text(json.dumps({"local_server_enabled": True}), encoding="utf-8")

    class _MockLlama:
        runtime_id = "llama-server"
        display_name = "llama-server (llama.cpp)"
        license_name = "MIT"
        is_running = False
        base_url = None

        def is_available(self):
            return True

        def get_runtime_status(self):
            return {"available": True, "backend": "cuda", "running": False}

        def check_model_compatibility(self, profile, catalog_entry=None):
            return RuntimeCompatibility("llama-server", True, not bool(profile.strata_config_path), "OK")

    class _MockStrata(StrataRuntimeManager):
        def __init__(self, available: bool = True):
            super().__init__()
            self._avail = available

        def is_available(self, backend=None):
            return self._avail

        def get_runtime_status(self, backend=None):
            return {"available": self._avail, "backend": "cuda", "running": False}

    strata_rt = _MockStrata(available=True)
    reg = RuntimeRegistry(
        runtimes={"llama-server": _MockLlama(), "strata": strata_rt},
        settings_path=settings_file,
    )

    assert reg.get_default_runtime() == "auto"
    reg.set_default_runtime("strata")
    assert reg.get_default_runtime() == "strata"
    # Existing developer settings preserved
    raw_saved = json.loads(settings_file.read_text(encoding="utf-8"))
    assert raw_saved["local_server_enabled"] is True

    dense_prof = ModelProfile(model_id="qwen2.5-7b", model_path="/tmp/q.gguf", architecture="llama", size_gb=4.7, is_moe=False)
    moe_prof = ModelProfile(model_id="qwen3-30b-a3b", model_path="/tmp/m.gguf", architecture="qwen3moe", quantization="Q4_K_M", size_gb=18.0, is_moe=True, expert_count=128)

    # Pinning dense model to strata raises RuntimeCompatibilityError
    with pytest.raises(RuntimeCompatibilityError):
        reg.set_model_runtime_override("qwen2.5-7b", "strata", profile=dense_prof)

    # Pinning compatible MoE persists
    overrides = reg.set_model_runtime_override("qwen3-30b-a3b", "strata", profile=moe_prof)
    assert overrides["qwen3-30b-a3b"] == "strata"

    # default_runtime == "strata" falls back cleanly to llama-server for dense model
    rt_id, _, _ = reg.resolve_runtime_for_model("qwen2.5-7b", dense_prof)
    assert rt_id == "llama-server"

    # Clear override & switch to auto
    reg.set_model_runtime_override("qwen3-30b-a3b", "auto")
    reg.set_default_runtime("auto")

    # Auto mode: oversized MoE (18GB > 8GB VRAM) picks strata when installed
    rt_id_big, _, _ = reg.resolve_runtime_for_model(
        "qwen3-30b-a3b",
        moe_prof,
        hardware_profile={"gpu_vram_gb": 8.0},
    )
    assert rt_id_big == "strata"

    # Auto mode: MoE fits inside 24GB VRAM -> picks llama-server
    rt_id_fits, _, _ = reg.resolve_runtime_for_model(
        "qwen3-30b-a3b",
        moe_prof,
        hardware_profile={"gpu_vram_gb": 24.0},
    )
    assert rt_id_fits == "llama-server"

    # Catalog architecture inference maps qwen4* MoE -> qwen4exp (supported by Strata)
    assert (
        RuntimeRegistry._infer_arch_from_catalog(
            {"id": "qwen4-35b-a3b-ud-q4-k-xl", "family": "qwen", "parameter_size": "35B-A3B"},
            is_moe=True,
        )
        == "qwen4exp"
    )
    # Lazy-PLE split qwen4exp (total 33.75 GB, resident 23.02 GB <= 36 GB VRAM) runs on llama-server in auto
    qwen4_ple_prof = ModelProfile(
        model_id="qwen4-35b-a3b-ud-q4-k-xl",
        model_path="/tmp/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf",
        architecture="qwen4exp",
        quantization="UD-Q4_K_XL",
        size_gb=33.75,
        resident_size_gb=23.021,
        lazy_ple_gb=10.729,
        has_lazy_ple=True,
        is_moe=True,
        expert_count=256,
        expert_used_count=8,
    )
    assert (
        reg.resolve_runtime_for_model(
            "qwen4-35b-a3b-ud-q4-k-xl",
            qwen4_ple_prof,
            hardware_profile={"gpu_vram_gb": 36.0},
        )[0]
        == "llama-server"
    )
    assert (
        reg.resolve_runtime_for_model(
            "qwen4-35b-a3b-ud-q4-k-xl",
            qwen4_ple_prof,
            hardware_profile={"gpu_vram_gb": 16.0},
        )[0]
        == "strata"
    )

    # Explicitly requesting Strata when not installed raises RuntimeError
    strata_rt._avail = False
    with pytest.raises(RuntimeError, match="not installed"):
        reg.resolve_runtime_for_model("qwen3-30b-a3b", moe_prof, requested_runtime_id="strata")

    # Auto mode when Strata not installed falls back to llama-server
    rt_id_uninstalled, _, _ = reg.resolve_runtime_for_model(
        "qwen3-30b-a3b",
        moe_prof,
        hardware_profile={"gpu_vram_gb": 8.0},
    )
    assert rt_id_uninstalled == "llama-server"


# ---------------------------------------------------------------------------
# 6. LocalModelService Mutual Exclusion, Threading, Status & Benchmark
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_local_model_service_mutual_exclusion_and_benchmark(tmp_path, monkeypatch):
    moe_gguf = tmp_path / "qwen3-30b-a3b-Q4_K_M.gguf"
    moe_gguf.write_bytes(_make_gguf_header(arch="qwen3moe", block_count=48, expert_count=128, expert_used_count=8))

    events_log: List[str] = []

    class _DualLlama:
        runtime_id = "llama-server"
        display_name = "llama-server (llama.cpp)"
        license_name = "MIT"

        def __init__(self):
            self._running = False
            self.start_kwargs = []

        @property
        def is_running(self):
            return self._running

        @property
        def base_url(self):
            return "http://127.0.0.1:18101" if self._running else None

        def is_available(self):
            return True

        def get_recent_stderr(self):
            return []

        def get_runtime_status(self):
            return {"available": True, "binary_path": "/bin/llama-server", "backend": "cuda"}

        def check_model_compatibility(self, profile, catalog_entry=None):
            return RuntimeCompatibility("llama-server", True, True, "OK")

        async def start(
            self,
            model_path,
            n_ctx,
            n_batch,
            n_threads,
            n_gpu_layers,
            mmproj_path=None,
            flash_attn=True,
            n_threads_batch=None,
            **kwargs,
        ):
            self.start_kwargs.append({
                "n_threads": n_threads,
                "n_threads_batch": n_threads_batch,
                "n_gpu_layers": n_gpu_layers,
            })
            events_log.append("llama:start")
            self._running = True
            return "http://127.0.0.1:18101"

        async def stop(self):
            if self._running:
                events_log.append("llama:stop")
            self._running = False

        def stop_sync(self):
            self._running = False

    class _DualStrata:
        runtime_id = "strata"
        display_name = "Strata (MoE Turbo)"
        license_name = "MIT"

        def __init__(self):
            self._running = False
            self.configs = []

        @property
        def is_running(self):
            return self._running

        @property
        def base_url(self):
            return "http://127.0.0.1:18102" if self._running else None

        def is_available(self):
            return True

        def get_recent_stderr(self):
            return []

        def get_runtime_status(self):
            return {"available": True, "binary_path": "/bin/strata", "backend": "cuda", "supports_gpu_offload": True}

        def check_model_compatibility(self, profile, catalog_entry=None):
            return RuntimeCompatibility("strata", bool(profile.is_moe), bool(profile.is_moe), "MoE")

        async def start_with_config(self, config: RuntimeLaunchConfig):
            self.configs.append(config)
            events_log.append("strata:start")
            self._running = True
            return "http://127.0.0.1:18102"

        async def stop(self):
            if self._running:
                events_log.append("strata:stop")
            self._running = False

        def stop_sync(self):
            self._running = False

    llama_rt = _DualLlama()
    strata_rt = _DualStrata()
    reg = RuntimeRegistry(
        runtimes={"llama-server": llama_rt, "strata": strata_rt},
        settings_path=tmp_path / "dev_settings.json",
    )

    monkeypatch.setattr(
        "services.hardware.get_hardware_profile",
        lambda: {
            "total_ram_gb": 32.0,
            "available_ram_gb": 24.0,
            "has_gpu": True,
            "gpu_vram_gb": 8.0,
            "recommended_backend": "cuda",
            "cpu": {"physical_cores": 6, "logical_cores": 12},
        },
    )

    svc = lms.LocalModelService(runtime_manager=llama_rt, runtime_registry=reg)
    cfg = {"model_metadata": {"gguf_path": str(moe_gguf)}}

    # 1. Load on llama-server explicitly
    status1 = await svc.ensure_loaded("qwen3-30b-a3b", model_config=cfg, runtime_id="llama-server")
    assert status1["active_runtime_id"] == "llama-server"
    assert status1["active_runtime_name"] == "llama-server (llama.cpp)"
    assert status1["model_profile"]["is_moe"] is True
    assert status1["offload_mode"] is not None
    assert llama_rt.start_kwargs[0]["n_threads"] == 6
    assert llama_rt.start_kwargs[0]["n_threads_batch"] == 12

    # 2. Switch to strata -> must stop llama-server BEFORE starting strata
    status2 = await svc.ensure_loaded("qwen3-30b-a3b", model_config=cfg, runtime_id="strata")
    assert status2["active_runtime_id"] == "strata"
    assert status2["active_runtime_name"] == "Strata (MoE Turbo)"
    assert llama_rt.is_running is False
    assert strata_rt.is_running is True
    assert events_log == ["llama:start", "llama:stop", "strata:start"]

    # 3. Benchmark propagates active_runtime_id, offload_mode & rich engine timings
    with patch.object(
        svc,
        "call_model",
        new=AsyncMock(
            return_value={
                "content": "Local AI privacy.",
                "tokens_used": {"output_tokens": 8},
                "timings": {
                    "predicted_per_second": 28.4,
                    "prompt_per_second": 135.2,
                    "prompt_ms": 142.3,
                },
            }
        ),
    ):
        bench = await svc.benchmark_model("qwen3-30b-a3b", model_config=cfg, runtime_id="strata")
    assert bench["active_runtime_id"] == "strata"
    assert bench["active_runtime_name"] == "Strata (MoE Turbo)"
    assert bench["offload_mode"] == "moe_hybrid_cache"
    assert bench["model_profile"]["architecture"] == "qwen3moe"
    assert bench["tokens_per_second"] == 28.4
    assert bench["prompt_tokens_per_second"] == 135.2
    assert bench["ttft_ms"] == 142
    assert bench["words_per_second"] == 21.3
    assert bench["speed_label"] == "Fast"
    assert bench["timings_source"] == "engine"

    await svc.unload_model()
    assert svc.get_status()["loaded"] is False
    assert svc.get_status()["active_runtime_id"] is None


@pytest.mark.asyncio
async def test_local_model_service_partial_gpu_and_moe_hybrid_cascade(tmp_path, monkeypatch):
    moe_gguf = tmp_path / "qwen3-30b-a3b-Q4_K_M.gguf"
    moe_gguf.write_bytes(_make_gguf_header(arch="qwen3moe", block_count=48, expert_count=128, expert_used_count=8))

    dense_gguf = tmp_path / "qwen2.5-14b-Q4_K_M.gguf"
    dense_gguf.write_bytes(_make_gguf_header(arch="qwen2", block_count=40, expert_count=0, expert_used_count=0))

    recorded_calls: List[Dict[str, Any]] = []

    class _ProbedLlama:
        runtime_id = "llama-server"
        display_name = "llama-server (llama.cpp)"
        license_name = "MIT"

        def __init__(self):
            self._running = False

        @property
        def is_running(self):
            return self._running

        @property
        def base_url(self):
            return "http://127.0.0.1:18109" if self._running else None

        def is_available(self):
            return True

        def get_recent_stderr(self):
            return []

        def get_runtime_status(self):
            return {"available": True, "binary_path": "/bin/llama-server", "backend": "cuda"}

        async def start(
            self,
            model_path,
            n_ctx,
            n_batch,
            n_threads,
            n_gpu_layers,
            mmproj_path=None,
            flash_attn=True,
            n_threads_batch=None,
            cpu_moe=False,
            moe_cache_mib=None,
            moe_cache_cpu_share=None,
        ):
            recorded_calls.append({
                "model_path": model_path,
                "n_ctx": n_ctx,
                "n_gpu_layers": n_gpu_layers,
                "cpu_moe": cpu_moe,
                "moe_cache_mib": moe_cache_mib,
                "moe_cache_cpu_share": moe_cache_cpu_share,
                "n_threads": n_threads,
                "n_threads_batch": n_threads_batch,
            })
            self._running = True
            return "http://127.0.0.1:18109"

        async def stop(self):
            self._running = False

        def stop_sync(self):
            self._running = False

    llama_rt = _ProbedLlama()
    monkeypatch.setattr(lms, "_supports_gpu_offload", lambda: True)
    monkeypatch.setattr(
        "services.hardware.get_hardware_profile",
        lambda: {
            "total_ram_gb": 32.0,
            "available_ram_gb": 24.0,
            "has_gpu": True,
            "gpu_vram_gb": 8.0,
            "recommended_backend": "cuda",
            "cpu": {"physical_cores": 8, "logical_cores": 16},
        },
    )

    # Case 1: MoE hybrid cache plan when block_count > 0
    reg = RuntimeRegistry(
        runtimes={"llama-server": llama_rt, "strata": StrataRuntimeManager()},
        settings_path=tmp_path / "dev_settings2.json",
    )
    svc = lms.LocalModelService(runtime_manager=llama_rt, runtime_registry=reg)
    monkeypatch.setattr(
        "services.model_fit_engine.classify_model_fit",
        lambda *a, **kw: {
            "verdict": "partial_offload",
            "recommended_n_ctx": 8192,
            "offload_plan": {
                "is_moe": True,
                "active_gb": 4.0,
                "mode": "moe_hybrid_cache",
                "recommended_gpu_layers": 24,
                "recommended_cpu_moe": True,
                "recommended_moe_cache_mib": 3993,
                "recommended_moe_cache_cpu_share": 0.35,
            },
        },
    )
    st_moe = await svc.ensure_loaded("qwen3-30b-a3b", model_config={"model_metadata": {"gguf_path": str(moe_gguf)}}, runtime_id="llama-server")
    assert st_moe["offload_mode"] == "moe_hybrid_cache"
    assert recorded_calls[-1]["cpu_moe"] is True
    assert recorded_calls[-1]["moe_cache_mib"] == 3993
    assert recorded_calls[-1]["moe_cache_cpu_share"] == 0.35
    assert recorded_calls[-1]["n_threads"] == 8
    assert recorded_calls[-1]["n_threads_batch"] == 16

    # Case 2: Dense partial GPU plan uses proportional recommended_gpu_layers instead of jumping to 0
    monkeypatch.setattr(
        "services.model_fit_engine.classify_model_fit",
        lambda *a, **kw: {
            "verdict": "partial_offload",
            "recommended_n_ctx": 8192,
            "offload_plan": {
                "is_moe": False,
                "active_gb": 9.0,
                "mode": "partial_gpu",
                "recommended_gpu_layers": 22,
                "recommended_cpu_moe": False,
                "recommended_moe_cache_mib": None,
                "recommended_moe_cache_cpu_share": None,
            },
        },
    )
    st_dense = await svc.ensure_loaded("qwen2.5-14b", model_config={"model_metadata": {"gguf_path": str(dense_gguf)}}, runtime_id="llama-server")
    assert st_dense["offload_mode"] == "partial_gpu"
    assert recorded_calls[-1]["n_gpu_layers"] == 22
    assert recorded_calls[-1]["cpu_moe"] is False

    await svc.unload_model()


# ---------------------------------------------------------------------------
# 7. FastAPI Router Endpoints (/runtimes, /runtimes/config, /compatibility, etc.)
# ---------------------------------------------------------------------------

def test_local_models_dual_runtime_router_endpoints(tmp_path, monkeypatch):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from routers.local_models import router as lm_router
    import services.local_model_service as lms_mod
    from services.runtime_registry import runtime_registry

    models_dir = tmp_path / "models"
    models_dir.mkdir()
    dense_gguf = models_dir / "qwen2.5-0.5b-instruct-q4_k_m.gguf"
    dense_gguf.write_bytes(_make_gguf_header(arch="qwen2", block_count=24, expert_count=0, expert_used_count=0))
    monkeypatch.setattr("services.model_manager.model_manager.models_dir", str(models_dir))

    app = FastAPI()
    app.include_router(lm_router)
    client = TestClient(app)

    # 1. GET /runtimes
    r_rt = client.get("/api/v1/local-models/runtimes")
    assert r_rt.status_code == 200
    rt_data = r_rt.json()
    assert {r["runtime_id"] for r in rt_data["runtimes"]} == {"llama-server", "strata"}
    assert rt_data["default_runtime"] == "auto"

    # 2. POST /runtimes/config: default_runtime + MoE pin succeed; dense pin returns 400
    r_cfg_ok = client.post(
        "/api/v1/local-models/runtimes/config",
        json={"default_runtime": "auto", "model_id": "qwen3-30b-a3b", "runtime_id": "strata"},
    )
    assert r_cfg_ok.status_code == 200
    assert r_cfg_ok.json()["model_runtime_overrides"]["qwen3-30b-a3b"] == "strata"

    r_cfg_bad = client.post(
        "/api/v1/local-models/runtimes/config",
        json={"model_id": "qwen2.5-7b", "runtime_id": "strata"},
    )
    assert r_cfg_bad.status_code == 400
    assert "incompatible" in r_cfg_bad.json()["detail"].lower()

    # Reset override
    client.post(
        "/api/v1/local-models/runtimes/config",
        json={"model_id": "qwen3-30b-a3b", "runtime_id": "auto"},
    )

    # 3. GET /{model_id}/compatibility
    r_compat_moe = client.get("/api/v1/local-models/qwen3-30b-a3b/compatibility")
    assert r_compat_moe.status_code == 200
    c_moe = r_compat_moe.json()
    assert c_moe["is_moe"] is True
    assert set(c_moe["supported_runtimes"]) == {"llama-server", "strata"}
    assert "offload_plan" in c_moe

    r_compat_dense = client.get("/api/v1/local-models/qwen2.5-7b/compatibility")
    assert r_compat_dense.status_code == 200
    c_dense = r_compat_dense.json()
    assert c_dense["is_moe"] is False
    assert c_dense["supported_runtimes"] == ["llama-server"]

    r_compat_404 = client.get("/api/v1/local-models/nonexistent-model-xyz/compatibility")
    assert r_compat_404.status_code == 404

    # 4. GET /catalog and /installed enrichment
    r_cat = client.get("/api/v1/local-models/catalog")
    assert r_cat.status_code == 200
    cat_by_id = {m["id"]: m for m in r_cat.json()["models"]}
    assert cat_by_id["qwen3-30b-a3b"]["is_moe"] is True
    assert "strata" in cat_by_id["qwen3-30b-a3b"]["supported_runtimes"]
    assert cat_by_id["qwen2.5-7b"]["is_moe"] is False
    assert cat_by_id["qwen2.5-7b"]["supported_runtimes"] == ["llama-server"]

    r_inst = client.get("/api/v1/local-models/installed")
    assert r_inst.status_code == 200
    inst_models = r_inst.json()["models"]
    assert len(inst_models) == 1
    assert "supported_runtimes" in inst_models[0]
    assert "selected_runtime" in inst_models[0]
    assert "runtime_compatibilities" in inst_models[0]

    # 5. POST /runtime/install with runtime_id="strata" does NOT touch LLAMA_CPP_AVAILABLE
    lms_mod.LLAMA_CPP_AVAILABLE = False

    async def _fake_strata_install(backend=None):
        yield {"status": "starting", "runtime_id": "strata", "percent": 0.0}
        yield {"status": "done", "runtime_id": "strata", "percent": 100.0, "backend": backend or "cpu"}

    with patch(
        "services.strata_runtime_manager.strata_runtime_manager.install_runtime",
        side_effect=_fake_strata_install,
    ):
        r_inst_strata = client.post(
            "/api/v1/local-models/runtime/install",
            json={"runtime_id": "strata", "backend": "cpu"},
        )
        assert r_inst_strata.status_code == 200
        assert '"runtime_id": "strata"' in r_inst_strata.text
    assert lms_mod.LLAMA_CPP_AVAILABLE is False

    r_inst_invalid = client.post(
        "/api/v1/local-models/runtime/install",
        json={"runtime_id": "unknown-engine"},
    )
    assert r_inst_invalid.status_code == 400

    # 6. POST /{model_id}/preload and /benchmark forward runtime_id and map RuntimeCompatibilityError -> 400
    with patch(
        "services.local_model_service.local_model_service.preload_model",
        new=AsyncMock(return_value={"loaded": True, "active_runtime_id": "strata"}),
    ) as mock_preload:
        r_pre = client.post("/api/v1/local-models/qwen3-30b-a3b/preload", json={"runtime_id": "strata"})
        assert r_pre.status_code == 200
        assert r_pre.json()["active_runtime_id"] == "strata"
        mock_preload.assert_awaited_once_with("qwen3-30b-a3b", runtime_id="strata")

    with patch(
        "services.local_model_service.local_model_service.benchmark_model",
        new=AsyncMock(side_effect=RuntimeCompatibilityError("strata", "qwen2.5-7b", "Dense model")),
    ):
        r_bench_err = client.post("/api/v1/local-models/qwen2.5-7b/benchmark", json={"runtime_id": "strata"})
        assert r_bench_err.status_code == 400

    # Ensure registry state is clean
    assert runtime_registry.get_default_runtime() == "auto"
