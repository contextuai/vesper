"""
Tests for OpenCode runtime manifest resolution, safe installation (Airplane Lock,
SHA-256 verification, zip extraction), secret-scrubbed child environment, ABOM
reporting, and coding readiness assessment.
"""

from __future__ import annotations

import hashlib
import io
import os
import stat
import sys
import zipfile
from pathlib import Path
from typing import AsyncIterator, List

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from services import audit_service
from services import enterprise_policy as ep
from services import net_guard
from services.model_fit_engine import assess_coding_readiness, classify_model_fit
from services.opencode_manifest import get_opencode_spec
from services.opencode_runtime_manager import (
    OpenCodeRuntimeManager,
    build_scrubbed_env,
)


@pytest.fixture(autouse=True)
def _isolate_runtime_env(tmp_path: Path, monkeypatch):
    for var in (
        "VESPER_RUNTIMES_DIR",
        "VESPER_OPENCODE_TAG",
        "VESPER_OPENCODE_BINARY_PATH",
        "VESPER_POLICY_FILE",
        "VESPER_ENTERPRISE_SETTINGS_PATH",
        "VESPER_SHA256_CACHE_PATH",
        "VESPER_AUDIT_DB_PATH",
        "VESPER_AIRPLANE_LOCK_ENFORCED",
    ):
        monkeypatch.delenv(var, raising=False)

    monkeypatch.setenv("VESPER_RUNTIMES_DIR", str(tmp_path / "runtimes"))
    monkeypatch.setenv("VESPER_POLICY_FILE", str(tmp_path / "missing_policy.json"))
    monkeypatch.setenv(
        "VESPER_ENTERPRISE_SETTINGS_PATH",
        str(tmp_path / "user_enterprise_settings.json"),
    )
    monkeypatch.setenv("VESPER_SHA256_CACHE_PATH", str(tmp_path / "sha_cache.json"))
    monkeypatch.setenv("VESPER_AUDIT_DB_PATH", str(tmp_path / "audit.db"))

    ep._SHA256_CACHE.clear()
    net_guard._AIRPLANE_LOCK = False
    net_guard.clear_egress_ledger()

    yield

    ep._SHA256_CACHE.clear()
    net_guard._AIRPLANE_LOCK = False
    net_guard.clear_egress_ledger()


def _make_opencode_zip(binary_name: str = "opencode", payload: bytes = b"#!/bin/sh\necho ok\n") -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(binary_name, payload)
    return buf.getvalue()


class _FakeDownloadResp:
    def __init__(self, data: bytes):
        self._data = data
        self.headers = {"Content-Length": str(len(data))}

    def raise_for_status(self) -> None:
        return None

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        return False

    async def aiter_bytes(self, chunk_size: int = 1024) -> AsyncIterator[bytes]:
        mid = max(1, len(self._data) // 2)
        yield self._data[:mid]
        if mid < len(self._data):
            yield self._data[mid:]


class _FakeDownloadClient:
    def __init__(self, data: bytes):
        self._data = data
        self.requested_urls: List[str] = []

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        return False

    def stream(self, method: str, url: str):
        self.requested_urls.append(url)
        return _FakeDownloadResp(self._data)


# ---------------------------------------------------------------------------
# Manifest resolution
# ---------------------------------------------------------------------------


def test_get_opencode_spec_platforms_and_tag_override(monkeypatch):
    spec_mac = get_opencode_spec("darwin", "arm64")
    assert spec_mac is not None
    assert spec_mac["filename"] == "opencode-darwin-arm64.zip"
    assert spec_mac["os"] == "darwin"
    assert spec_mac["arch"] == "arm64"

    spec_linux = get_opencode_spec("linux", "x86_64")
    assert spec_linux is not None
    assert spec_linux["filename"] == "opencode-linux-x64.tar.gz"

    spec_win = get_opencode_spec("windows", "x86_64")
    assert spec_win is not None
    assert spec_win["filename"] == "opencode-windows-x64.zip"

    assert get_opencode_spec("freebsd", "riscv64") is None

    monkeypatch.setenv("VESPER_OPENCODE_TAG", "v9.9.9-test")
    spec_env = get_opencode_spec("darwin", "arm64")
    assert spec_env is not None
    assert spec_env["tag"] == "v9.9.9-test"
    assert "/v9.9.9-test/opencode-darwin-arm64.zip" in spec_env["url"]


# ---------------------------------------------------------------------------
# install_runtime() guards & extraction
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_install_runtime_blocked_by_airplane_lock_before_sockets(monkeypatch):
    mgr = OpenCodeRuntimeManager()
    net_guard._AIRPLANE_LOCK = True

    fake_spec = {
        "tag": "v1.2.15",
        "os": "darwin",
        "arch": "arm64",
        "filename": "opencode-darwin-arm64.zip",
        "url": "https://github.com/anomalyco/opencode/releases/download/v1.2.15/opencode-darwin-arm64.zip",
        "sha256": None,
        "license": "MIT",
    }
    monkeypatch.setattr("services.opencode_runtime_manager.get_opencode_spec", lambda tag=None: fake_spec)

    def _forbid_client(*args, **kwargs):
        raise AssertionError("httpx.AsyncClient must not be opened when Airplane Lock is active")

    monkeypatch.setattr("services.opencode_runtime_manager.httpx.AsyncClient", _forbid_client)

    events = [ev async for ev in mgr.install_runtime()]
    assert len(events) == 1
    assert events[0]["status"] == "error"
    assert events[0]["blocked"] is True


@pytest.mark.asyncio
async def test_install_runtime_rejects_sha256_mismatch_and_cleans_up(monkeypatch):
    mgr = OpenCodeRuntimeManager()
    zip_bytes = _make_opencode_zip()
    fake_spec = {
        "tag": "v1.2.15",
        "os": "darwin",
        "arch": "arm64",
        "filename": "opencode-darwin-arm64.zip",
        "url": "https://github.com/anomalyco/opencode/releases/download/v1.2.15/opencode-darwin-arm64.zip",
        "sha256": None,
        "license": "MIT",
    }
    monkeypatch.setattr("services.opencode_runtime_manager.get_opencode_spec", lambda tag=None: fake_spec)
    monkeypatch.setattr(
        "services.opencode_runtime_manager.httpx.AsyncClient",
        lambda *a, **kw: _FakeDownloadClient(zip_bytes),
    )

    events = [ev async for ev in mgr.install_runtime(expected_sha256="0" * 64)]
    assert events[-1]["status"] == "error"
    assert "mismatch" in events[-1]["detail"].lower()

    cache_dir = mgr.get_cache_dir(tag="v1.2.15", os_name="darwin", arch="arm64")
    staging_dir = cache_dir / ".downloads"
    assert not (staging_dir / "opencode-darwin-arm64.zip").exists()
    assert not (staging_dir / "opencode-darwin-arm64.zip.part").exists()
    assert mgr._find_binary_in_dir(cache_dir) is None


@pytest.mark.asyncio
async def test_install_runtime_extracts_valid_zip_with_matching_sha256(monkeypatch):
    mgr = OpenCodeRuntimeManager()
    payload = b"#!/bin/sh\necho opencode-fake\n"
    zip_bytes = _make_opencode_zip("opencode", payload)
    expected_sha = hashlib.sha256(zip_bytes).hexdigest()

    fake_spec = {
        "tag": "v1.2.15",
        "os": "darwin",
        "arch": "arm64",
        "filename": "opencode-darwin-arm64.zip",
        "url": "https://github.com/anomalyco/opencode/releases/download/v1.2.15/opencode-darwin-arm64.zip",
        "sha256": expected_sha,
        "license": "MIT",
    }
    monkeypatch.setattr("services.opencode_runtime_manager.get_opencode_spec", lambda tag=None: fake_spec)
    fake_client = _FakeDownloadClient(zip_bytes)
    monkeypatch.setattr(
        "services.opencode_runtime_manager.httpx.AsyncClient",
        lambda *a, **kw: fake_client,
    )

    events = [ev async for ev in mgr.install_runtime()]
    statuses = [e["status"] for e in events]
    assert "starting" in statuses
    assert "downloading" in statuses
    assert "extracting" in statuses
    assert statuses[-1] == "done"

    binary_path = Path(events[-1]["binary_path"])
    assert binary_path.is_file()
    assert binary_path.read_bytes() == payload
    if os.name != "nt":
        assert binary_path.stat().st_mode & stat.S_IXUSR

    cache_dir = mgr.get_cache_dir(tag="v1.2.15", os_name="darwin", arch="arm64")
    assert not (cache_dir / ".downloads").exists()


# ---------------------------------------------------------------------------
# Scrubbed child environment
# ---------------------------------------------------------------------------


def test_build_scrubbed_env_strips_provider_secrets_and_sets_controls(tmp_path: Path):
    config_path = tmp_path / ".vesper-opencode.json"
    base_env = {
        "PATH": "/usr/bin:/bin",
        "HOME": "/tmp/home",
        "ANTHROPIC_API_KEY": "sk-ant-secret",
        "OPENAI_API_KEY": "sk-openai-secret",
        "GEMINI_API_KEY": "gem-secret",
        "GOOGLE_API_KEY": "goog-secret",
        "AWS_ACCESS_KEY_ID": "AKIASECRET",
        "AWS_SECRET_ACCESS_KEY": "aws-secret",
        "AWS_SESSION_TOKEN": "aws-session",
        "OPENROUTER_API_KEY": "or-secret",
        "AZURE_OPENAI_API_KEY": "az-secret",
        "openai_api_key": "lower-case-secret",
    }

    env = build_scrubbed_env(config_path, "pw-123", base_env=base_env)

    assert env["PATH"] == "/usr/bin:/bin"
    assert env["HOME"] == "/tmp/home"
    for key in (
        "ANTHROPIC_API_KEY",
        "OPENAI_API_KEY",
        "GEMINI_API_KEY",
        "GOOGLE_API_KEY",
        "AWS_ACCESS_KEY_ID",
        "AWS_SECRET_ACCESS_KEY",
        "AWS_SESSION_TOKEN",
        "OPENROUTER_API_KEY",
        "AZURE_OPENAI_API_KEY",
        "openai_api_key",
    ):
        assert key not in env

    assert env["OPENCODE_CONFIG"] == str(config_path)
    assert env["OPENCODE_SERVER_PASSWORD"] == "pw-123"
    assert env["OPENCODE_DISABLE_AUTOUPDATE"] == "1"
    assert env["OPENCODE_DISABLE_TELEMETRY"] == "1"


# ---------------------------------------------------------------------------
# ABOM coding_runtime section
# ---------------------------------------------------------------------------


def test_generate_abom_includes_coding_runtime_and_cached_sha256(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(
        "services.model_manager.model_manager.list_installed", lambda: []
    )
    # 1. Missing binary still includes coding_runtime schema keys.
    abom_missing = audit_service.generate_abom()
    assert "coding_runtime" in abom_missing
    cr_missing = abom_missing["coding_runtime"]
    for key in (
        "runtime_id",
        "available",
        "running",
        "version",
        "license",
        "binary_path",
        "sha256",
        "expected_sha256",
        "integrity_verified",
        "hash_status",
    ):
        assert key in cr_missing
    assert cr_missing["runtime_id"] == "opencode"
    assert cr_missing["license"] == "MIT"

    # 2. Installed binary populates sha256 and serves cached digest on repeat call.
    fake_bin = tmp_path / "opencode"
    raw = b"fake-opencode-binary-v1"
    fake_bin.write_bytes(raw)
    expected_sha = hashlib.sha256(raw).hexdigest()
    monkeypatch.setenv("VESPER_OPENCODE_BINARY_PATH", str(fake_bin))

    abom_first = audit_service.generate_abom()
    cr_first = abom_first["coding_runtime"]
    assert cr_first["available"] is True
    assert cr_first["binary_path"] == str(fake_bin)
    assert cr_first["sha256"] == expected_sha
    assert cr_first["hash_status"] in ("computed", "cached")

    abom_second = audit_service.generate_abom()
    cr_second = abom_second["coding_runtime"]
    assert cr_second["sha256"] == expected_sha
    assert cr_second["hash_status"] == "cached"


# ---------------------------------------------------------------------------
# Coding readiness assessment
# ---------------------------------------------------------------------------


def test_assess_coding_readiness_tiers():
    # Cloud unlocked -> optimal; cloud + Airplane Lock -> not_recommended.
    cloud_model = {
        "id": "anthropic:claude-sonnet-4-20250514",
        "supports_tools": True,
        "context_window": 200000,
    }
    res_cloud_ok = assess_coding_readiness(cloud_model, airplane_lock=False)
    assert res_cloud_ok["tier"] == "optimal"
    assert res_cloud_ok["is_cloud"] is True

    res_cloud_locked = assess_coding_readiness(cloud_model, airplane_lock=True)
    assert res_cloud_locked["tier"] == "not_recommended"
    assert "Airplane Lock" in res_cloud_locked["label"]

    # OpenAI-compatible remote endpoint -> caution.
    compat_model = {"id": "openai_compat:custom-coder", "context_window": 32768}
    res_compat = assess_coding_readiness(compat_model, airplane_lock=False)
    assert res_compat["tier"] == "caution"
    assert res_compat["is_cloud"] is True

    # 8GB / small-context local scenario -> not_recommended.
    hw_8gb = {
        "total_ram_gb": 8.0,
        "available_ram_gb": 5.0,
        "gpu_vram_gb": 0.0,
        "has_gpu": False,
        "estimated_bandwidth_gbs": 30.0,
    }
    small_model = {
        "id": "local-small-coder",
        "size_gb": 4.5,
        "context_window": 4096,
        "parameter_count": 7.0,
        "supports_tools": True,
        "categories": ["coding"],
    }
    fit_8gb = classify_model_fit(small_model, hw_8gb)
    res_8gb = assess_coding_readiness(small_model, fit=fit_8gb, hardware_profile=hw_8gb, is_cloud=False)
    assert res_8gb["tier"] == "not_recommended"

    # 32GB / coding-capable GPU local scenario -> optimal.
    hw_32gb_gpu = {
        "total_ram_gb": 32.0,
        "available_ram_gb": 26.0,
        "gpu_vram_gb": 24.0,
        "has_gpu": True,
        "unified_memory": True,
        "estimated_bandwidth_gbs": 400.0,
    }
    strong_model = {
        "id": "qwen2.5-coder-14b",
        "size_gb": 9.0,
        "context_window": 32768,
        "parameter_count": 14.0,
        "supports_tools": True,
        "categories": ["coding"],
    }
    fit_32gb = classify_model_fit(strong_model, hw_32gb_gpu)
    res_32gb = assess_coding_readiness(
        strong_model, fit=fit_32gb, hardware_profile=hw_32gb_gpu, is_cloud=False
    )
    assert res_32gb["tier"] == "optimal"

    # Local caution scenario (capable hardware & ctx, but unconfirmed tool support).
    unconfirmed_model = {**strong_model, "supports_tools": None}
    res_caution = assess_coding_readiness(
        unconfirmed_model, fit=fit_32gb, hardware_profile=hw_32gb_gpu, is_cloud=False
    )
    assert res_caution["tier"] == "caution"
