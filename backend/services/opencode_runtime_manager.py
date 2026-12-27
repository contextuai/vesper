"""
Managed OpenCode Coding Runtime Manager.

Discovers, installs on demand (with Airplane Lock & SHA-256 verification),
and supervises one or more isolated ``opencode serve`` subprocesses keyed
by ``task_id`` over loopback HTTP (``127.0.0.1:<ephemeral_port>``).
"""

from __future__ import annotations

import asyncio
import atexit
import logging
import os
import secrets
import shutil
import signal
import subprocess
import sys
import threading
import time
import weakref
from collections import deque
from pathlib import Path
from typing import Any, AsyncGenerator, Deque, Dict, List, Optional, Tuple

import httpx

from services.opencode_manifest import (
    _normalize_arch,
    _normalize_os,
    get_opencode_spec,
    get_opencode_tag,
)
from services.runtime_base import (
    compute_sha256,
    pick_free_port,
    safe_extract_archive,
)

logger = logging.getLogger(__name__)

_REPO_ROOT = Path(__file__).resolve().parent.parent.parent

_SCRUBBED_ENV_KEYS: Tuple[str, ...] = (
    "ANTHROPIC_API_KEY",
    "OPENAI_API_KEY",
    "GEMINI_API_KEY",
    "GOOGLE_API_KEY",
    "AWS_ACCESS_KEY_ID",
    "AWS_SECRET_ACCESS_KEY",
    "AWS_SESSION_TOKEN",
    "OPENROUTER_API_KEY",
    "XAI_API_KEY",
    "DEEPSEEK_API_KEY",
    "GROQ_API_KEY",
    "MISTRAL_API_KEY",
    "COHERE_API_KEY",
    "TOGETHER_API_KEY",
    "AZURE_OPENAI_API_KEY",
)
_SCRUBBED_ENV_KEYS_UPPER = frozenset(k.upper() for k in _SCRUBBED_ENV_KEYS)

_SERVER_LOCKS: "weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, Dict[str, asyncio.Lock]]" = (
    weakref.WeakKeyDictionary()
)


def _get_server_lock(task_id: str) -> asyncio.Lock:
    """Return a per-event-loop, per-task ``asyncio.Lock`` serializing start/stop."""
    loop = asyncio.get_running_loop()
    per_loop = _SERVER_LOCKS.get(loop)
    if per_loop is None:
        per_loop = {}
        _SERVER_LOCKS[loop] = per_loop
    key = str(task_id)
    lock = per_loop.get(key)
    if lock is None:
        lock = asyncio.Lock()
        per_loop[key] = lock
    return lock


def _binary_candidates() -> Tuple[str, ...]:
    if sys.platform == "win32":
        return ("opencode.exe", "opencode")
    return ("opencode", "opencode.exe")


def build_scrubbed_env(
    config_path: Path,
    password: str,
    base_env: Optional[Dict[str, str]] = None,
) -> Dict[str, str]:
    """Return a child process environment with cloud provider secrets scrubbed."""
    source = base_env if base_env is not None else os.environ
    env: Dict[str, str] = {
        k: v
        for k, v in source.items()
        if k.upper() not in _SCRUBBED_ENV_KEYS_UPPER
    }
    env["OPENCODE_CONFIG"] = str(config_path)
    env["OPENCODE_SERVER_PASSWORD"] = password
    env["OPENCODE_DISABLE_AUTOUPDATE"] = "1"
    env["OPENCODE_DISABLE_TELEMETRY"] = "1"
    return env


class OpenCodeRuntimeManager:
    """Discover, download, and supervise per-task ``opencode serve`` processes."""

    def __init__(self) -> None:
        self._handles: Dict[str, Dict[str, Any]] = {}
        self._lock = threading.Lock()
        self._last_error: Optional[str] = None
        atexit.register(self.stop_all_sync)

    @property
    def runtime_id(self) -> str:
        return "opencode"

    @property
    def display_name(self) -> str:
        return "OpenCode Coding Runtime"

    @property
    def license_name(self) -> str:
        return "MIT"

    @staticmethod
    def get_runtimes_root() -> Path:
        override = (os.getenv("VESPER_RUNTIMES_DIR") or "").strip()
        if override:
            return Path(override).expanduser()
        return Path.home() / ".contextuai-solo" / "runtimes"

    @classmethod
    def get_cache_dir(
        cls,
        tag: Optional[str] = None,
        os_name: Optional[str] = None,
        arch: Optional[str] = None,
    ) -> Path:
        resolved_tag = (tag or "").strip() or get_opencode_tag()
        norm_os = _normalize_os(os_name)
        norm_arch = _normalize_arch(arch)
        return cls.get_runtimes_root() / "opencode" / resolved_tag / f"{norm_os}-{norm_arch}"

    @staticmethod
    def _find_binary_in_dir(root: Path) -> Optional[Path]:
        if not root.is_dir():
            return None
        names = set(_binary_candidates())
        for candidate_name in _binary_candidates():
            direct = root / candidate_name
            if direct.is_file():
                return direct
        for path in sorted(root.rglob("*")):
            if path.name in names and path.is_file():
                return path
        return None

    @staticmethod
    def _ensure_posix_executable(root: Path) -> None:
        if os.name == "nt":
            return
        for item in root.rglob("*"):
            if item.is_symlink() or not item.is_file():
                continue
            if item.name == "opencode":
                try:
                    mode = item.stat().st_mode
                    os.chmod(item, mode | 0o755)
                except OSError:
                    pass

    def find_binary(self) -> Optional[Path]:
        """Locate ``opencode`` using deterministic discovery precedence:

        1. ``VESPER_OPENCODE_BINARY_PATH`` env var or enterprise policy ``opencode_binary_path``
        2. Bundled sidecar directory (``runtimes/opencode``)
        3. Managed cache directory (``<runtimes_root>/opencode/<tag>/<os>-<arch>``)
        4. ``shutil.which("opencode")``
        """
        # 1. Explicit env override or enterprise policy path
        env_bin = (os.getenv("VESPER_OPENCODE_BINARY_PATH") or "").strip()
        if env_bin:
            p = Path(env_bin).expanduser()
            if p.is_file():
                return p

        try:
            from services import enterprise_policy

            policy_bin = (enterprise_policy.get_enterprise_policy().get("opencode_binary_path") or "").strip()
            if policy_bin:
                p = Path(policy_bin).expanduser()
                if p.is_file():
                    return p
        except Exception:
            pass

        # 2. Bundled sidecar runtimes/opencode directory
        sidecar_roots: List[Path] = []
        if getattr(sys, "frozen", False):
            sidecar_roots.append(Path(sys.executable).parent / "runtimes" / "opencode")
            meipass = getattr(sys, "_MEIPASS", None)
            if meipass:
                sidecar_roots.append(Path(meipass) / "runtimes" / "opencode")
        else:
            sidecar_roots.append(_REPO_ROOT / "frontend" / "src-tauri" / "sidecar" / "runtimes" / "opencode")

        for sroot in sidecar_roots:
            found = self._find_binary_in_dir(sroot)
            if found is not None:
                return found

        # 3. Managed cache directory
        cache_dir = self.get_cache_dir()
        found = self._find_binary_in_dir(cache_dir)
        if found is not None:
            return found

        # 4. System PATH
        which_path = shutil.which("opencode")
        if which_path:
            p = Path(which_path)
            if p.is_file():
                return p

        return None

    def is_available(self) -> bool:
        return self.find_binary() is not None

    def _live_task_ids(self) -> List[str]:
        with self._lock:
            live: List[str] = []
            for tid, handle in self._handles.items():
                proc: subprocess.Popen = handle["proc"]
                if proc.poll() is None:
                    live.append(tid)
            return live

    def get_runtime_status(self) -> Dict[str, Any]:
        spec = get_opencode_spec()
        binary = self.find_binary()
        active_ids = self._live_task_ids()
        return {
            "runtime_id": self.runtime_id,
            "display_name": self.display_name,
            "license": self.license_name,
            "installable": spec is not None,
            "available": binary is not None,
            "binary_path": str(binary) if binary else None,
            "tag": spec["tag"] if spec else get_opencode_tag(),
            "running": len(active_ids) > 0,
            "active_sessions": len(active_ids),
            "active_task_ids": active_ids,
            "cache_dir": str(self.get_cache_dir(tag=(spec["tag"] if spec else None))),
            "spec": spec,
            "last_error": self._last_error,
        }

    def get_abom_info(self) -> Dict[str, Any]:
        """Return ABOM metadata including cached SHA-256 digest of the installed binary."""
        spec = get_opencode_spec()
        binary = self.find_binary()
        active_ids = self._live_task_ids()
        version = spec["tag"] if spec else get_opencode_tag()

        sha256: Optional[str] = None
        expected_sha256: Optional[str] = None
        integrity_verified: Optional[bool] = None
        hash_status = "missing"

        if binary is not None and binary.is_file():
            binary_str = str(binary)
            try:
                from services import enterprise_policy as _ep

                cached = _ep.get_cached_file_sha256(binary_str)
                if cached:
                    sha256 = cached
                    hash_status = "cached"
                else:
                    sha256 = _ep.compute_file_sha256(binary_str)
                    hash_status = "computed"
            except ImportError:
                sha256 = compute_sha256(binary)
                hash_status = "computed"
            except Exception as exc:
                logger.debug("Failed to hash OpenCode binary %s: %s", binary_str, exc)
                hash_status = "error"

            raw_expected = spec.get("binary_sha256") if isinstance(spec, dict) else None
            if isinstance(raw_expected, str) and raw_expected.strip():
                expected_sha256 = raw_expected.strip().lower()
                if expected_sha256.startswith("sha256:"):
                    expected_sha256 = expected_sha256[7:].strip()
                if sha256 is not None:
                    integrity_verified = sha256.lower() == expected_sha256

        return {
            "runtime_id": self.runtime_id,
            "available": binary is not None,
            "running": len(active_ids) > 0,
            "version": version,
            "license": self.license_name,
            "binary_path": str(binary) if binary else None,
            "sha256": sha256,
            "expected_sha256": expected_sha256,
            "integrity_verified": integrity_verified,
            "hash_status": hash_status,
        }

    # ------------------------------------------------------------------
    # On-demand runtime installer (SSE progress async generator)
    # ------------------------------------------------------------------

    async def install_runtime(
        self,
        tag: Optional[str] = None,
        expected_sha256: Optional[str] = None,
    ) -> AsyncGenerator[Dict[str, Any], None]:
        """Download and extract OpenCode runtime archive with Airplane Lock & SHA-256 guards."""
        spec = get_opencode_spec(tag=tag)
        if spec is None:
            yield {
                "status": "error",
                "detail": "No prebuilt OpenCode runtime available for this platform.",
            }
            return

        resolved_tag = str(spec["tag"])
        filename = str(spec["filename"])
        url = str(spec["url"])
        target_dir = self.get_cache_dir(
            tag=resolved_tag,
            os_name=spec["os"],
            arch=spec["arch"],
        )

        existing = self._find_binary_in_dir(target_dir)
        if existing is not None:
            self._ensure_posix_executable(target_dir)
            yield {
                "status": "done",
                "tag": resolved_tag,
                "binary_path": str(existing),
                "percent": 100.0,
                "already_exists": True,
            }
            return

        from services import net_guard

        # Enforce Airplane Lock BEFORE creating directories or opening any socket.
        try:
            net_guard.assert_egress_allowed(url, "runtime_download")
        except net_guard.EgressBlockedError as exc:
            yield {
                "status": "error",
                "detail": str(exc),
                "blocked": True,
                "url": url,
            }
            return

        raw_expected = (expected_sha256 or spec.get("sha256") or "").strip().lower()
        if raw_expected.startswith("sha256:"):
            raw_expected = raw_expected[7:].strip()
        resolved_expected_sha: Optional[str] = raw_expected or None

        target_dir.mkdir(parents=True, exist_ok=True)
        staging_dir = target_dir / ".downloads"
        staging_dir.mkdir(parents=True, exist_ok=True)

        yield {
            "status": "starting",
            "tag": resolved_tag,
            "filename": filename,
            "percent": 0.0,
        }

        final_archive = staging_dir / filename
        part_path = staging_dir / f"{filename}.part"

        try:
            async with httpx.AsyncClient(
                follow_redirects=True,
                timeout=httpx.Timeout(30.0, read=180.0),
            ) as client:
                net_guard.assert_egress_allowed(url, "runtime_download")
                async with client.stream("GET", url) as resp:
                    resp.raise_for_status()
                    content_length = resp.headers.get("Content-Length")
                    total_bytes = (
                        int(content_length)
                        if content_length and content_length.isdigit()
                        else 0
                    )
                    completed = 0
                    with open(part_path, "wb") as fh:
                        async for chunk in resp.aiter_bytes(chunk_size=1024 * 256):
                            if not chunk:
                                continue
                            fh.write(chunk)
                            completed += len(chunk)
                            pct = round(
                                (completed / total_bytes if total_bytes > 0 else 0.5) * 90.0,
                                1,
                            )
                            yield {
                                "status": "downloading",
                                "filename": filename,
                                "completed": completed,
                                "total": total_bytes,
                                "percent": pct,
                            }

            net_guard.record_egress(url, "runtime_download", bytes_sent=0)

            if final_archive.exists():
                final_archive.unlink()
            part_path.replace(final_archive)

            if resolved_expected_sha:
                actual_sha = await asyncio.to_thread(compute_sha256, final_archive)
                if actual_sha != resolved_expected_sha:
                    final_archive.unlink(missing_ok=True)
                    part_path.unlink(missing_ok=True)
                    yield {
                        "status": "error",
                        "detail": (
                            f"SHA-256 mismatch for runtime archive {filename}: "
                            f"expected {resolved_expected_sha}, got {actual_sha}"
                        ),
                    }
                    return

            yield {
                "status": "extracting",
                "filename": filename,
                "percent": 95.0,
            }
            await asyncio.to_thread(safe_extract_archive, final_archive, target_dir)
            final_archive.unlink(missing_ok=True)
            shutil.rmtree(staging_dir, ignore_errors=True)
            self._ensure_posix_executable(target_dir)

            binary = self._find_binary_in_dir(target_dir)
            if binary is None:
                yield {
                    "status": "error",
                    "detail": (
                        f"Runtime extracted to {target_dir}, "
                        "but opencode binary was not found."
                    ),
                }
                return

            yield {
                "status": "done",
                "tag": resolved_tag,
                "binary_path": str(binary),
                "percent": 100.0,
            }
        except net_guard.EgressBlockedError as exc:
            yield {
                "status": "error",
                "detail": str(exc),
                "blocked": True,
                "url": url,
            }
        except Exception as exc:
            logger.exception("Failed to install OpenCode runtime")
            part_path.unlink(missing_ok=True)
            yield {
                "status": "error",
                "detail": str(exc),
                "blocked": False,
            }

    # ------------------------------------------------------------------
    # Multi-handle subprocess server manager (keyed by task_id)
    # ------------------------------------------------------------------

    @staticmethod
    def _drain_stderr(pipe, buffer: Deque[str]) -> None:
        try:
            for raw_line in iter(pipe.readline, b""):
                if not raw_line:
                    break
                line = raw_line.decode("utf-8", errors="replace").rstrip("\r\n")
                if line:
                    buffer.append(line)
        except Exception:
            pass
        finally:
            try:
                pipe.close()
            except Exception:
                pass

    async def start_server(
        self,
        task_id: str,
        workspace_dir: str,
        config_path: Path,
        *,
        timeout_seconds: float = 30.0,
    ) -> Dict[str, Any]:
        """Spawn an isolated ``opencode serve`` process for ``task_id`` and await health."""
        binary = self.find_binary()
        if binary is None:
            raise RuntimeError(
                "OpenCode runtime binary not found. "
                "Install it or set VESPER_OPENCODE_BINARY_PATH."
            )

        async with _get_server_lock(task_id):
            await self._stop_server_unlocked(task_id)

            port = pick_free_port()
            password = secrets.token_urlsafe(24)
            base_url = f"http://127.0.0.1:{port}"
            cmd = [
                str(binary),
                "serve",
                "--hostname",
                "127.0.0.1",
                "--port",
                str(port),
            ]
            env = build_scrubbed_env(Path(config_path), password)

            popen_kwargs: Dict[str, Any] = {
                "stdout": subprocess.DEVNULL,
                "stderr": subprocess.PIPE,
                "cwd": str(workspace_dir),
                "env": env,
            }
            if sys.platform == "win32":
                popen_kwargs["creationflags"] = (
                    subprocess.CREATE_NO_WINDOW | subprocess.CREATE_NEW_PROCESS_GROUP
                )
            else:
                popen_kwargs["start_new_session"] = True

            stderr_lines: Deque[str] = deque(maxlen=200)
            logger.info(
                "Starting opencode server for task=%s on 127.0.0.1:%d (cwd=%s)",
                task_id,
                port,
                workspace_dir,
            )
            proc = await asyncio.to_thread(subprocess.Popen, cmd, **popen_kwargs)

            stderr_thread: Optional[threading.Thread] = None
            if proc.stderr is not None:
                stderr_thread = threading.Thread(
                    target=self._drain_stderr,
                    args=(proc.stderr, stderr_lines),
                    name=f"opencode-stderr-{task_id[:12]}",
                    daemon=True,
                )
                stderr_thread.start()

            handle: Dict[str, Any] = {
                "task_id": task_id,
                "proc": proc,
                "port": port,
                "base_url": base_url,
                "password": password,
                "stderr_lines": stderr_lines,
                "stderr_thread": stderr_thread,
            }
            with self._lock:
                self._handles[task_id] = handle

            deadline = time.monotonic() + max(1.0, float(timeout_seconds))
            health_url = f"{base_url}/global/health"
            auth = httpx.BasicAuth("opencode", password)

            try:
                async with httpx.AsyncClient(timeout=httpx.Timeout(2.0)) as client:
                    while time.monotonic() < deadline:
                        rc = proc.poll()
                        if rc is not None:
                            if stderr_thread is not None:
                                await asyncio.to_thread(stderr_thread.join, 0.5)
                            stderr_tail = "\n".join(stderr_lines)
                            msg = (
                                f"opencode server (task={task_id}) exited early with code {rc}"
                                + (f": {stderr_tail}" if stderr_tail else "")
                            )
                            self._last_error = msg
                            await self._stop_server_unlocked(
                                task_id, expected_handle=handle
                            )
                            raise RuntimeError(msg)

                        try:
                            resp = await client.get(health_url, auth=auth)
                            if resp.status_code == 200:
                                return {
                                    "task_id": task_id,
                                    "base_url": base_url,
                                    "port": port,
                                    "password": password,
                                    "pid": proc.pid,
                                }
                        except (
                            httpx.ConnectError,
                            httpx.ReadTimeout,
                            httpx.ConnectTimeout,
                            OSError,
                        ):
                            pass

                        await asyncio.sleep(0.15)
            except BaseException:
                try:
                    await asyncio.shield(
                        self._stop_server_unlocked(task_id, expected_handle=handle)
                    )
                except BaseException:
                    pass
                raise

            stderr_tail = "\n".join(stderr_lines)
            msg = (
                f"opencode server (task={task_id}) failed to become healthy "
                f"within {timeout_seconds:.0f}s"
                + (f": {stderr_tail}" if stderr_tail else "")
            )
            self._last_error = msg
            await self._stop_server_unlocked(task_id, expected_handle=handle)
            raise RuntimeError(msg)

    def stop_server_sync(
        self,
        task_id: str,
        *,
        expected_handle: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Synchronously terminate and reap the OpenCode subprocess for ``task_id``."""
        with self._lock:
            current = self._handles.get(task_id)
            if current is None:
                return
            if expected_handle is not None and current is not expected_handle:
                return
            handle = self._handles.pop(task_id, None)
        if not handle:
            return

        proc: subprocess.Popen = handle["proc"]
        stderr_thread: Optional[threading.Thread] = handle.get("stderr_thread")

        try:
            if proc.poll() is None:
                if sys.platform != "win32":
                    try:
                        os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
                    except (ProcessLookupError, PermissionError, OSError):
                        proc.terminate()
                else:
                    proc.terminate()
                try:
                    proc.wait(timeout=5.0)
                except subprocess.TimeoutExpired:
                    if sys.platform != "win32":
                        try:
                            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                        except (ProcessLookupError, PermissionError, OSError):
                            proc.kill()
                    else:
                        try:
                            subprocess.run(
                                ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                                stdout=subprocess.DEVNULL,
                                stderr=subprocess.DEVNULL,
                                timeout=5.0,
                                check=False,
                            )
                        except Exception:
                            pass
                        try:
                            proc.kill()
                        except OSError:
                            pass
                    proc.wait(timeout=5.0)
            else:
                proc.wait(timeout=1.0)
        except Exception as exc:
            logger.debug("Error stopping opencode server for task=%s: %s", task_id, exc)
        finally:
            if stderr_thread is not None:
                stderr_thread.join(timeout=0.5)

    async def _stop_server_unlocked(
        self,
        task_id: str,
        *,
        expected_handle: Optional[Dict[str, Any]] = None,
    ) -> None:
        await asyncio.to_thread(
            self.stop_server_sync, task_id, expected_handle=expected_handle
        )

    async def stop_server(
        self,
        task_id: str,
        *,
        expected_handle: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Asynchronously terminate and reap the OpenCode subprocess for ``task_id``."""
        async with _get_server_lock(task_id):
            await self._stop_server_unlocked(
                task_id, expected_handle=expected_handle
            )

    def stop_all_sync(self) -> None:
        """Synchronously terminate all active OpenCode subprocesses."""
        with self._lock:
            task_ids = list(self._handles.keys())
        for task_id in task_ids:
            self.stop_server_sync(task_id)

    async def stop_all(self) -> None:
        """Asynchronously terminate all active OpenCode subprocesses."""
        await asyncio.to_thread(self.stop_all_sync)


opencode_runtime_manager = OpenCodeRuntimeManager()
