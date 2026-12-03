"""Smoke-test a PyInstaller-frozen Vesper sidecar against live HTTPS endpoints.

Launches the compiled ``contextuai-solo-backend`` binary inside a stripped
environment (deliberately omitting ``SSL_CERT_FILE``, ``REQUESTS_CA_BUNDLE``,
and ``CURL_CA_BUNDLE``) to simulate a macOS/desktop GUI launch and verifies:
1. ``POST /api/v1/local-models/catalog/refresh`` succeeds with ``source="remote"``.
2. ``GET /api/v1/local-models/hf-search`` returns live HuggingFace GGUF results.
3. ``POST /api/v1/local-models/download`` passes TLS pre-flight and starts
   streaming bytes, then cancels cleanly.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, Optional


def _build_stripped_env(temp_home: str) -> Dict[str, str]:
    """Return a clean environment without TLS CA override variables."""
    if os.name == "nt":
        env: Dict[str, str] = {}
        for key in (
            "SYSTEMROOT",
            "WINDIR",
            "COMSPEC",
            "PATH",
            "TEMP",
            "TMP",
            "PATHEXT",
            "PROCESSOR_ARCHITECTURE",
        ):
            val = os.environ.get(key)
            if val:
                env[key] = val
        appdata = os.path.join(temp_home, "AppData", "Roaming")
        local_appdata = os.path.join(temp_home, "AppData", "Local")
        os.makedirs(appdata, exist_ok=True)
        os.makedirs(local_appdata, exist_ok=True)
        env["USERPROFILE"] = temp_home
        env["HOME"] = temp_home
        env["APPDATA"] = appdata
        env["LOCALAPPDATA"] = local_appdata
        return env

    return {
        "HOME": temp_home,
        "PATH": "/usr/bin:/bin",
        "LANG": "en_US.UTF-8",
    }


def _http_json(
    url: str,
    *,
    method: str = "GET",
    payload: Optional[Dict[str, Any]] = None,
    timeout: int = 30,
) -> Dict[str, Any]:
    """Perform an HTTP request and parse its JSON response body."""
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Accept": "application/json"}
    if data is not None:
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        status = getattr(resp, "status", 200)
        if status >= 400:
            raise RuntimeError(f"HTTP {status} from {url}")
        raw = resp.read().decode("utf-8")
        return json.loads(raw)


def _wait_for_health(
    base_url: str,
    proc: subprocess.Popen[bytes],
    timeout_seconds: int,
) -> None:
    """Poll ``/health`` until HTTP 200 or fail early if the child exits."""
    deadline = time.monotonic() + timeout_seconds
    health_url = f"{base_url}/health"
    while time.monotonic() < deadline:
        exit_code = proc.poll()
        if exit_code is not None:
            raise RuntimeError(
                f"Sidecar exited prematurely with code {exit_code} before becoming healthy"
            )
        try:
            with urllib.request.urlopen(health_url, timeout=2) as resp:
                if getattr(resp, "status", 200) == 200:
                    return
        except (urllib.error.URLError, OSError):
            pass
        time.sleep(1.0)
    raise TimeoutError(
        f"Sidecar did not become healthy at {health_url} within {timeout_seconds}s"
    )


def _run_https_checks(base_url: str, model_id: str) -> None:
    """Execute live OTA catalog, HF search, and download pre-flight/stream checks."""
    # Check 1: OTA Model Catalog sync
    catalog_res = _http_json(
        f"{base_url}/api/v1/local-models/catalog/refresh",
        method="POST",
        payload={},
        timeout=30,
    )
    if catalog_res.get("status") != "ok":
        raise RuntimeError(f"Catalog refresh failed: {catalog_res}")
    if catalog_res.get("source") != "remote":
        raise RuntimeError(
            f"Expected OTA catalog source='remote', got {catalog_res!r}"
        )
    if int(catalog_res.get("merged_count") or 0) < 1:
        raise RuntimeError(f"Expected >= 1 merged catalog model, got {catalog_res!r}")
    print(
        f"[smoke] OTA catalog OK: source={catalog_res['source']}, "
        f"merged={catalog_res['merged_count']}"
    )

    # Check 2: HuggingFace Hub live search
    hf_res = _http_json(
        f"{base_url}/api/v1/local-models/hf-search?query=qwen&limit=3",
        method="GET",
        timeout=30,
    )
    if int(hf_res.get("count") or 0) < 1:
        raise RuntimeError(f"Expected >= 1 HF search result, got {hf_res!r}")
    print(f"[smoke] HF search OK: count={hf_res['count']}")

    # Check 3: Model download pre-flight + SSE streaming + clean cancel
    dl_req = urllib.request.Request(
        f"{base_url}/api/v1/local-models/download",
        data=json.dumps({"model_id": model_id}).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Accept": "text/event-stream",
        },
        method="POST",
    )
    saw_connecting = False
    saw_streaming = False
    with urllib.request.urlopen(dl_req, timeout=60) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            payload_str = line[5:].strip()
            if not payload_str:
                continue
            event = json.loads(payload_str)
            status = event.get("status")
            if status == "error":
                raise RuntimeError(
                    f"Download failed for {model_id}: {event.get('detail') or event}"
                )
            if status == "connecting":
                saw_connecting = True
                print(f"[smoke] Download pre-flight OK: {event.get('detail', '')}")
            elif status in ("downloading", "done"):
                saw_streaming = True
                print(
                    f"[smoke] Download streaming OK: status={status}, "
                    f"completed={event.get('completed', 0)}"
                )
                if status == "downloading":
                    _http_json(
                        f"{base_url}/api/v1/local-models/download/cancel",
                        method="POST",
                        payload={"model_id": model_id},
                        timeout=15,
                    )
                break

    if not (saw_connecting and saw_streaming):
        raise RuntimeError(
            f"Incomplete download lifecycle for {model_id}: "
            f"saw_connecting={saw_connecting}, saw_streaming={saw_streaming}"
        )


def run_smoke_test(binary: str, port: int, model_id: str, timeout: int) -> None:
    """Spawn the frozen sidecar with a clean env, run checks, and clean up."""
    binary_path = Path(binary).resolve()
    if not binary_path.is_file():
        raise FileNotFoundError(f"Sidecar binary not found: {binary_path}")

    temp_home = tempfile.mkdtemp(prefix="vesper-smoke-home-")
    log_fd, log_path = tempfile.mkstemp(prefix="vesper-smoke-", suffix=".log")
    os.close(log_fd)

    env = _build_stripped_env(temp_home)
    base_url = f"http://127.0.0.1:{port}"
    proc: Optional[subprocess.Popen[bytes]] = None
    failed = False

    try:
        with open(log_path, "wb") as log_fh:
            proc = subprocess.Popen(
                [str(binary_path), "--port", str(port), "--host", "127.0.0.1"],
                cwd=str(binary_path.parent),
                env=env,
                stdout=log_fh,
                stderr=subprocess.STDOUT,
            )
            _wait_for_health(base_url, proc, timeout)
            print(f"[smoke] Sidecar healthy at {base_url}")
            _run_https_checks(base_url, model_id)
    except Exception:
        failed = True
        raise
    finally:
        if proc is not None and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5)
        if failed and os.path.isfile(log_path):
            try:
                lines = Path(log_path).read_text(
                    encoding="utf-8", errors="replace"
                ).splitlines()
                tail = "\n".join(lines[-120:])
                print("=== Sidecar log tail (last 120 lines) ===", file=sys.stderr)
                print(tail, file=sys.stderr)
            except OSError:
                pass
        if os.path.exists(log_path):
            try:
                os.remove(log_path)
            except OSError:
                pass
        shutil.rmtree(temp_home, ignore_errors=True)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Smoke-test frozen Vesper sidecar HTTPS connectivity."
    )
    parser.add_argument(
        "--binary",
        required=True,
        help="Path to the PyInstaller contextuai-solo-backend binary.",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=18749,
        help="Local port for the temporary smoke-test sidecar (default: 18749).",
    )
    parser.add_argument(
        "--model-id",
        default="qwen2.5-0.5b",
        help="Catalog model ID to test download pre-flight and streaming.",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=90,
        help="Cold-start health check timeout in seconds (default: 90).",
    )
    args = parser.parse_args()
    run_smoke_test(args.binary, args.port, args.model_id, args.timeout)
    print("[smoke] All frozen sidecar HTTPS checks passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
