"""Unit tests for TLS/SSL CA bundle bootstrap, pre-flight context, and OTA sync."""
from __future__ import annotations

import logging
import os
import ssl
import sys
import urllib.request
from typing import Any, Dict
from unittest.mock import patch

import certifi
import httpx
import pytest

from services import hf_hub_discovery as hhd
from services import net_guard
from services.model_manager import ModelManager
from services.ssl_bootstrap import (
    configure_ssl_certificates,
    create_ssl_context,
    get_ca_bundle_path,
)


@pytest.fixture(autouse=True)
def _clean_ssl_env(monkeypatch):
    """Ensure CA environment variables do not leak across tests."""
    for var in ("SSL_CERT_FILE", "REQUESTS_CA_BUNDLE", "CURL_CA_BUNDLE"):
        monkeypatch.delenv(var, raising=False)
    yield


def test_configure_ssl_certificates_sets_certifi_when_unset():
    expected = certifi.where()
    assert expected and os.path.isfile(expected)

    resolved = configure_ssl_certificates()

    assert resolved == expected
    assert os.environ["SSL_CERT_FILE"] == expected
    assert os.environ["REQUESTS_CA_BUNDLE"] == expected


def test_configure_ssl_certificates_preserves_and_propagates_valid_env_vars(
    tmp_path, monkeypatch
):
    custom_ca = tmp_path / "custom-ca.pem"
    custom_ca.write_text("dummy-pem-content", encoding="utf-8")

    # REQUESTS_CA_BUNDLE set -> preserved and propagated to SSL_CERT_FILE
    monkeypatch.setenv("REQUESTS_CA_BUNDLE", str(custom_ca))
    monkeypatch.delenv("SSL_CERT_FILE", raising=False)

    resolved = configure_ssl_certificates()
    assert resolved == str(custom_ca)
    assert os.environ["REQUESTS_CA_BUNDLE"] == str(custom_ca)
    assert os.environ["SSL_CERT_FILE"] == str(custom_ca)

    # SSL_CERT_FILE set -> preserved and propagated to REQUESTS_CA_BUNDLE
    monkeypatch.delenv("REQUESTS_CA_BUNDLE", raising=False)
    monkeypatch.setenv("SSL_CERT_FILE", str(custom_ca))

    resolved2 = configure_ssl_certificates()
    assert resolved2 == str(custom_ca)
    assert os.environ["SSL_CERT_FILE"] == str(custom_ca)
    assert os.environ["REQUESTS_CA_BUNDLE"] == str(custom_ca)


def test_configure_ssl_certificates_invalid_path_falls_back_to_certifi(
    tmp_path, monkeypatch, caplog
):
    missing_ca = tmp_path / "does-not-exist.pem"
    monkeypatch.setenv("SSL_CERT_FILE", str(missing_ca))

    with caplog.at_level(logging.WARNING):
        resolved = configure_ssl_certificates()

    expected = certifi.where()
    assert resolved == expected
    assert os.environ["SSL_CERT_FILE"] == expected
    assert os.environ["REQUESTS_CA_BUNDLE"] == expected
    assert any("does not point to an existing file" in r.message for r in caplog.records)


def test_meipass_fallback_when_certifi_missing(tmp_path, monkeypatch):
    meipass_dir = tmp_path / "_meipass"
    bundled_ca = meipass_dir / "certifi" / "cacert.pem"
    bundled_ca.parent.mkdir(parents=True)
    bundled_ca.write_text("bundled-cacert", encoding="utf-8")

    monkeypatch.setattr(certifi, "where", lambda: str(tmp_path / "missing-certifi.pem"))
    monkeypatch.setattr(sys, "_MEIPASS", str(meipass_dir), raising=False)

    assert get_ca_bundle_path() == str(bundled_ca)
    resolved = configure_ssl_certificates()
    assert resolved == str(bundled_ca)
    assert os.environ["SSL_CERT_FILE"] == str(bundled_ca)
    assert os.environ["REQUESTS_CA_BUNDLE"] == str(bundled_ca)


def test_create_ssl_context_has_loaded_ca_certs():
    ctx = create_ssl_context()
    assert isinstance(ctx, ssl.SSLContext)
    assert ctx.cert_store_stats()["x509_ca"] > 0


@pytest.mark.asyncio
async def test_model_manager_preflight_passes_ssl_context_and_handles_none(
    tmp_path, monkeypatch
):
    models_dir = tmp_path / "models"
    models_dir.mkdir()
    mgr = ModelManager(models_dir=str(models_dir))

    fake_entry = {
        "id": "ssl-preflight-test",
        "name": "SSL Preflight Test",
        "hf_repo": "org/ssl-preflight-GGUF",
        "hf_filename": "ssl-preflight-Q4_K_M.gguf",
        "supports_vision": False,
    }
    monkeypatch.setattr("services.model_catalog.get_model", lambda mid: fake_entry)

    captured: Dict[str, Any] = {}

    def _fake_urlopen(req, timeout=None, context=None):
        captured["url"] = req.full_url
        captured["timeout"] = timeout
        captured["context"] = context
        return None  # Match test_vision_mmproj.py monkeypatch behavior

    monkeypatch.setattr(urllib.request, "urlopen", _fake_urlopen)

    async def _fake_stream(*args, **kwargs):
        yield {
            "status": "done",
            "path": str(models_dir / fake_entry["hf_filename"]),
            "completed": 10,
            "total": 10,
            "percent": 100.0,
        }

    monkeypatch.setattr(mgr, "_run_and_stream", _fake_stream)

    with patch.object(net_guard, "_AIRPLANE_LOCK", False):
        events = [e async for e in mgr.download_model("ssl-preflight-test")]

    assert events[-1]["status"] == "done"
    assert isinstance(captured.get("context"), ssl.SSLContext)
    assert captured["context"].cert_store_stats()["x509_ca"] > 0


@pytest.mark.asyncio
async def test_refresh_ota_catalog_follows_redirects_and_warns_on_failure(
    tmp_path, monkeypatch, caplog
):
    for var in (
        "VESPER_AIRPLANE_LOCK_ENFORCED",
        "VESPER_CATALOG_URL",
        "CATALOG_JSON_URL",
        "VESPER_CATALOG_EXCLUSIVE",
    ):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("VESPER_POLICY_FILE", str(tmp_path / "missing_policy.json"))
    monkeypatch.setenv(
        "VESPER_ENTERPRISE_SETTINGS_PATH",
        str(tmp_path / "user_enterprise_settings.json"),
    )
    monkeypatch.setenv("VESPER_AUDIT_DB_PATH", str(tmp_path / "audit.db"))
    monkeypatch.setattr(hhd, "DEFAULT_OTA_CACHE_PATH", str(tmp_path / "catalog_cache.json"))

    client_kwargs_list = []

    class _FakeResp:
        content = b'{"models": []}'

        def raise_for_status(self):
            pass

        def json(self):
            return {
                "models": [
                    {
                        "id": "ota-redirect-test-model",
                        "name": "OTA Redirect Test",
                        "hf_repo": "org/ota-redirect-GGUF",
                        "hf_filename": "ota-redirect-Q4_K_M.gguf",
                    }
                ]
            }

    class _SuccessClient:
        def __init__(self, **kwargs):
            client_kwargs_list.append(kwargs)

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def get(self, url):
            return _FakeResp()

    try:
        monkeypatch.setattr(hhd.httpx, "AsyncClient", _SuccessClient)
        with patch.object(net_guard, "_AIRPLANE_LOCK", False):
            res_ok = await hhd.refresh_ota_catalog()

        assert client_kwargs_list[-1].get("follow_redirects") is True
        assert res_ok["source"] == "remote"
        assert res_ok["merged_count"] == 1

        # Now verify non-egress failure logs a warning and falls back cleanly
        class _FailingClient:
            def __init__(self, **kwargs):
                client_kwargs_list.append(kwargs)

            async def __aenter__(self):
                return self

            async def __aexit__(self, *args):
                return False

            async def get(self, url):
                raise httpx.ConnectError("simulated TLS failure")

        monkeypatch.setattr(hhd.httpx, "AsyncClient", _FailingClient)
        with caplog.at_level(logging.WARNING, logger=hhd.logger.name):
            with patch.object(net_guard, "_AIRPLANE_LOCK", False):
                res_fail = await hhd.refresh_ota_catalog()

        assert client_kwargs_list[-1].get("follow_redirects") is True
        assert res_fail["status"] == "ok"
        assert any(
            r.levelno == logging.WARNING and "Remote OTA catalog sync from" in r.message
            for r in caplog.records
        )
    finally:
        hhd.restore_builtin_catalog()


@pytest.mark.asyncio
async def test_model_manager_tracks_active_download_progress_and_cleans_up(
    tmp_path, monkeypatch
):
    import http.server
    import threading
    import time
    import requests
    from routers import local_models as lm_router

    models_dir = tmp_path / "models"
    models_dir.mkdir()
    mgr = ModelManager(models_dir=str(models_dir))

    payload = b"GGUF" + b"\x00" * (128 * 1024)

    class _SlowHandler(http.server.BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_HEAD(self):
            self.send_response(200)
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()

        def do_GET(self):
            self.send_response(200)
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            mid = len(payload) // 2
            self.wfile.write(payload[:mid])
            self.wfile.flush()
            time.sleep(0.35)
            self.wfile.write(payload[mid:])
            self.wfile.flush()

    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _SlowHandler)
    port = httpd.server_address[1]
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()

    try:
        fake_entry = {
            "id": "progress-track-test",
            "name": "Progress Track Test",
            "hf_repo": "org/progress-test-GGUF",
            "hf_filename": "progress-test.gguf",
            "download_url": f"http://127.0.0.1:{port}/progress-test.gguf",
            "supports_vision": False,
        }
        monkeypatch.setattr("services.model_catalog.get_model", lambda mid: fake_entry)
        monkeypatch.setattr(urllib.request, "urlopen", lambda *a, **kw: None)

        seen_active_snapshots = []
        events = []
        async for ev in mgr.download_model("progress-track-test"):
            events.append(ev)
            snap = mgr.get_active_downloads()
            if "progress-track-test" in snap:
                seen_active_snapshots.append(snap["progress-track-test"])

        assert events[-1]["status"] == "done"
        assert any(s.get("status") in ("starting", "connecting", "downloading") for s in seen_active_snapshots)
        assert mgr.get_active_downloads() == {}

        # Verify /downloads/active router endpoint delegates to model_manager
        monkeypatch.setattr(lm_router, "model_manager", mgr)
        resp = await lm_router.get_active_downloads()
        assert resp == {"downloads": {}}
    finally:
        httpd.shutdown()
        httpd.server_close()
