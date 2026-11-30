"""
Managed llama-server Runtime Manager (S4).

Discovers, installs on demand (with Airplane Lock & path-traversal guards),
and supervises the hardware-selected ``llama-server`` subprocess over loopback
HTTP (``127.0.0.1:<ephemeral_port>``).
"""

from __future__ import annotations

import asyncio
import atexit
import hashlib
import logging
import os
import shutil
import signal
import socket
import subprocess
import sys
import tarfile
import threading
import time
import zipfile
from collections import deque
from pathlib import Path
from typing import Any, AsyncGenerator, Deque, Dict, List, Optional, Tuple

import httpx

from services.llama_runtime_manifest import get_runtime_spec, get_runtime_tag

logger = logging.getLogger(__name__)

_BINARY_NAME = "llama-server.exe" if sys.platform == "win32" else "llama-server"
_REPO_ROOT = Path(__file__).resolve().parent.parent.parent


def _binary_candidates() -> Tuple[str, ...]:
    if sys.platform == "win32":
        return ("llama-server.exe", "llama-server")
    return ("llama-server", "llama-server.exe")


class LlamaRuntimeManager:
    """Discover, download, and manage the lifecycle of ``llama-server``."""

    def __init__(self) -> None:
        self._proc: Optional[subprocess.Popen] = None
        self._port: Optional[int] = None
        self._stderr_lines: Deque[str] = deque(maxlen=200)
        self._stderr_thread: Optional[threading.Thread] = None
        self._last_error: Optional[str] = None
        self._active_binary: Optional[Path] = None
        self._active_backend: Optional[str] = None
        atexit.register(self.stop_sync)

    # ------------------------------------------------------------------
    # Properties & helpers
    # ------------------------------------------------------------------

    @property
    def is_running(self) -> bool:
        return self._proc is not None and self._proc.poll() is None and self._port is not None

    @property
    def base_url(self) -> Optional[str]:
        if self._port is None:
            return None
        return f"http://127.0.0.1:{self._port}"

    def get_recent_stderr(self) -> List[str]:
        return list(self._stderr_lines)

    @staticmethod
    def get_runtimes_root() -> Path:
        override = (os.getenv("VESPER_RUNTIMES_DIR") or "").strip()
        if override:
            return Path(override).expanduser()
        return Path.home() / ".contextuai-solo" / "runtimes"

    @classmethod
    def get_cache_dir(cls, tag: Optional[str] = None, backend: Optional[str] = None) -> Path:
        resolved_tag = (tag or "").strip() or get_runtime_tag()
        resolved_backend = (backend or cls.get_preferred_backend()).strip().lower()
        return cls.get_runtimes_root() / "llama-server" / resolved_tag / resolved_backend

    @staticmethod
    def get_preferred_backend() -> str:
        env_backend = (os.getenv("VESPER_LLAMA_BACKEND") or "").strip().lower()
        if env_backend:
            return env_backend
        try:
            from services.hardware import get_hardware_profile
            profile = get_hardware_profile()
            rec = str(profile.get("recommended_backend") or "cpu").strip().lower()
            if rec:
                return rec
        except Exception:
            pass
        return "cpu"

    @staticmethod
    def _find_binary_in_dir(root: Path, backend_hint: Optional[str] = None) -> Optional[Path]:
        if not root.is_dir():
            return None
        names = set(_binary_candidates())

        # Prefer backend-specific subdirectory if present
        search_roots: List[Path] = []
        if backend_hint:
            hint_dir = root / backend_hint
            if hint_dir.is_dir():
                search_roots.append(hint_dir)
        search_roots.append(root)

        for base in search_roots:
            for candidate_name in _binary_candidates():
                direct = base / candidate_name
                if direct.is_file():
                    return direct
            for path in sorted(base.rglob("*")):
                if path.name in names and path.is_file():
                    return path
        return None

    def find_binary(self, backend: Optional[str] = None) -> Optional[Path]:
        """Locate ``llama-server`` binary using the deterministic priority order:

        1. ``VESPER_LLAMA_SERVER_BIN`` env var
        2. Bundled sidecar directory (frozen or repo ``frontend/src-tauri/sidecar/runtimes``)
        3. Managed user cache (``<VESPER_RUNTIMES_DIR>/llama-server/<tag>/<backend>``)
        4. ``shutil.which("llama-server")``
        """
        # 1. Explicit env override (dev / CI / tests)
        env_bin = (os.getenv("VESPER_LLAMA_SERVER_BIN") or "").strip()
        if env_bin:
            p = Path(env_bin).expanduser()
            if p.is_file():
                return p

        preferred = (backend or self.get_preferred_backend()).strip().lower()
        spec = get_runtime_spec(backend=preferred)
        resolved_backend = spec["backend"] if spec else preferred
        tag = spec["tag"] if spec else get_runtime_tag()

        # 2. Bundled sidecar runtimes directory
        sidecar_roots: List[Path] = []
        if getattr(sys, "frozen", False):
            sidecar_roots.append(Path(sys.executable).parent / "runtimes")
            meipass = getattr(sys, "_MEIPASS", None)
            if meipass:
                sidecar_roots.append(Path(meipass) / "runtimes")
        else:
            sidecar_roots.append(_REPO_ROOT / "frontend" / "src-tauri" / "sidecar" / "runtimes")

        for sroot in sidecar_roots:
            found = self._find_binary_in_dir(sroot, backend_hint=resolved_backend)
            if found is not None:
                return found

        # 3. Managed user cache
        cache_dirs = [self.get_cache_dir(tag=tag, backend=resolved_backend)]
        if preferred != resolved_backend:
            cache_dirs.append(self.get_cache_dir(tag=tag, backend=preferred))
        for cdir in cache_dirs:
            found = self._find_binary_in_dir(cdir)
            if found is not None:
                return found

        # 4. System PATH
        which_path = shutil.which("llama-server")
        if which_path:
            p = Path(which_path)
            if p.is_file():
                return p

        return None

    def is_available(self, backend: Optional[str] = None) -> bool:
        return self.find_binary(backend=backend) is not None

    def get_runtime_status(self, backend: Optional[str] = None) -> Dict[str, Any]:
        preferred = (backend or self.get_preferred_backend()).strip().lower()
        spec = get_runtime_spec(backend=preferred)
        resolved_backend = spec["backend"] if spec else preferred
        binary = self.find_binary(backend=preferred)

        recommended_backend = preferred
        try:
            from services.hardware import get_hardware_profile
            recommended_backend = str(get_hardware_profile().get("recommended_backend") or "cpu").lower()
        except Exception:
            pass

        return {
            "available": binary is not None,
            "binary_path": str(binary) if binary else None,
            "tag": spec["tag"] if spec else get_runtime_tag(),
            "backend": resolved_backend,
            "requested_backend": preferred,
            "recommended_backend": recommended_backend,
            "supports_gpu_offload": bool(binary is not None and resolved_backend in ("cuda", "metal", "vulkan")),
            "running": self.is_running,
            "base_url": self.base_url,
            "port": self._port,
            "cache_dir": str(self.get_cache_dir(tag=(spec["tag"] if spec else None), backend=resolved_backend)),
            "spec": spec,
            "last_error": self._last_error,
        }

    # ------------------------------------------------------------------
    # Safe archive extraction & permissions
    # ------------------------------------------------------------------

    @staticmethod
    def _safe_extract_zip(archive_path: Path, dest_dir: Path) -> None:
        dest_resolved = dest_dir.resolve()
        with zipfile.ZipFile(archive_path, "r") as zf:
            for info in zf.infolist():
                member_name = info.filename
                if not member_name or member_name.startswith(("/", "\\")):
                    raise ValueError(f"Unsafe zip member path: {member_name!r}")
                target = (dest_resolved / member_name).resolve()
                if not target.is_relative_to(dest_resolved):
                    raise ValueError(f"Zip-slip path traversal blocked: {member_name!r}")
                # Reject symlinks inside zip (POSIX symlink mode 0o120000)
                unix_mode = (info.external_attr >> 16) & 0o170000
                if unix_mode == 0o120000:
                    raise ValueError(f"Symlink in zip archive blocked: {member_name!r}")
                if info.is_dir():
                    target.mkdir(parents=True, exist_ok=True)
                else:
                    target.parent.mkdir(parents=True, exist_ok=True)
                    with zf.open(info, "r") as src, open(target, "wb") as dst:
                        shutil.copyfileobj(src, dst)

    @staticmethod
    def _safe_extract_tar(archive_path: Path, dest_dir: Path) -> None:
        dest_resolved = dest_dir.resolve()
        with tarfile.open(archive_path, "r:*") as tf:
            for member in tf.getmembers():
                name = member.name
                if not name or name.startswith(("/", "\\")):
                    raise ValueError(f"Unsafe tar member path: {name!r}")
                target = (dest_resolved / name).resolve()
                if not target.is_relative_to(dest_resolved):
                    raise ValueError(f"Tar-slip path traversal blocked: {name!r}")

                if member.isdir():
                    target.mkdir(parents=True, exist_ok=True)
                elif member.isfile():
                    target.parent.mkdir(parents=True, exist_ok=True)
                    src = tf.extractfile(member)
                    if src is not None:
                        with src, open(target, "wb") as dst:
                            shutil.copyfileobj(src, dst)
                elif member.issym():
                    linkname = member.linkname
                    if not linkname or linkname.startswith(("/", "\\")):
                        raise ValueError(f"Unsafe tar symlink target: {linkname!r}")
                    link_target = (target.parent / linkname).resolve()
                    if not link_target.is_relative_to(dest_resolved):
                        raise ValueError(f"Tar-slip symlink traversal blocked: {name!r} -> {linkname!r}")
                    target.parent.mkdir(parents=True, exist_ok=True)
                    if target.exists() or target.is_symlink():
                        target.unlink()
                    os.symlink(linkname, target)
                elif member.islnk():
                    linkname = member.linkname
                    if not linkname or linkname.startswith(("/", "\\")):
                        raise ValueError(f"Unsafe tar hardlink target: {linkname!r}")
                    link_target = (dest_resolved / linkname).resolve()
                    if not link_target.is_relative_to(dest_resolved):
                        raise ValueError(f"Tar-slip hardlink traversal blocked: {name!r} -> {linkname!r}")
                    target.parent.mkdir(parents=True, exist_ok=True)
                    if target.exists() or target.is_symlink():
                        target.unlink()
                    if link_target.exists():
                        os.link(link_target, target)
                else:
                    raise ValueError(f"Unsupported special file in tar archive: {name!r}")

    @classmethod
    def _extract_archive(cls, archive_path: Path, dest_dir: Path) -> None:
        lower = archive_path.name.lower()
        if lower.endswith(".zip"):
            cls._safe_extract_zip(archive_path, dest_dir)
        elif lower.endswith((".tar.gz", ".tgz", ".tar.bz2", ".tar.xz", ".tar")):
            cls._safe_extract_tar(archive_path, dest_dir)
        else:
            raise ValueError(f"Unsupported archive format: {archive_path.name}")

    @staticmethod
    def _ensure_posix_executable(root: Path) -> None:
        if os.name == "nt":
            return
        for item in root.rglob("*"):
            if item.is_symlink() or not item.is_file():
                continue
            name = item.name
            if name == "llama-server" or name.endswith(".dylib") or ".so" in name:
                try:
                    mode = item.stat().st_mode
                    os.chmod(item, mode | 0o755)
                except OSError:
                    pass

    @staticmethod
    def _compute_sha256(path: Path) -> str:
        h = hashlib.sha256()
        with open(path, "rb") as f:
            while True:
                chunk = f.read(1024 * 1024)
                if not chunk:
                    break
                h.update(chunk)
        return h.hexdigest().lower()

    # ------------------------------------------------------------------
    # On-demand runtime installer (SSE progress async generator)
    # ------------------------------------------------------------------

    async def install_runtime(
        self, backend: Optional[str] = None
    ) -> AsyncGenerator[Dict[str, Any], None]:
        """Download and extract ``llama-server`` runtime archives with Airplane Lock enforcement."""
        preferred = (backend or self.get_preferred_backend()).strip().lower()
        spec = get_runtime_spec(backend=preferred)
        if spec is None:
            yield {
                "status": "error",
                "detail": f"No prebuilt llama-server runtime available for this platform ({preferred}).",
            }
            return

        resolved_backend = spec["backend"]
        tag = spec["tag"]
        target_dir = self.get_cache_dir(tag=tag, backend=resolved_backend)

        existing = self._find_binary_in_dir(target_dir)
        if existing is not None:
            self._ensure_posix_executable(target_dir)
            yield {
                "status": "done",
                "tag": tag,
                "backend": resolved_backend,
                "binary_path": str(existing),
                "percent": 100.0,
                "already_exists": True,
            }
            return

        from services import net_guard

        archives: List[Dict[str, Optional[str]]] = spec["archives"]
        # Enforce Airplane Lock before creating directories or opening any socket
        for arch in archives:
            url = arch["url"] or ""
            try:
                net_guard.assert_egress_allowed(url, "runtime_download")
            except Exception as exc:
                yield {
                    "status": "error",
                    "detail": str(exc),
                    "blocked": True,
                    "url": url,
                }
                return

        target_dir.mkdir(parents=True, exist_ok=True)
        staging_dir = target_dir / ".downloads"
        staging_dir.mkdir(parents=True, exist_ok=True)

        yield {
            "status": "starting",
            "tag": tag,
            "backend": resolved_backend,
            "archives": [a["filename"] for a in archives],
            "percent": 0.0,
        }

        total_archives = len(archives)
        downloaded_paths: List[Path] = []

        try:
            async with httpx.AsyncClient(
                follow_redirects=True,
                timeout=httpx.Timeout(30.0, read=180.0),
            ) as client:
                for idx, arch in enumerate(archives):
                    filename = str(arch["filename"])
                    url = str(arch["url"])
                    expected_sha = (arch.get("sha256") or "").strip().lower() or None

                    # Re-check Airplane Lock right before each request
                    net_guard.assert_egress_allowed(url, "runtime_download")

                    final_archive = staging_dir / filename
                    part_path = staging_dir / f"{filename}.part"
                    resume_pos = part_path.stat().st_size if part_path.is_file() else 0

                    headers: Dict[str, str] = {}
                    if resume_pos > 0:
                        headers["Range"] = f"bytes={resume_pos}-"

                    async with client.stream("GET", url, headers=headers) as resp:
                        if resp.status_code == 416 and part_path.is_file():
                            pass
                        elif resp.status_code == 206:
                            content_length = resp.headers.get("Content-Length")
                            total_bytes = resume_pos + (int(content_length) if content_length and content_length.isdigit() else 0)
                            completed = resume_pos
                            with open(part_path, "ab") as fh:
                                async for chunk in resp.aiter_bytes(chunk_size=1024 * 256):
                                    if not chunk:
                                        continue
                                    fh.write(chunk)
                                    completed += len(chunk)
                                    pct = round(((idx + (completed / total_bytes if total_bytes > 0 else 0.5)) / total_archives) * 90.0, 1)
                                    yield {
                                        "status": "downloading",
                                        "filename": filename,
                                        "completed": completed,
                                        "total": total_bytes,
                                        "percent": pct,
                                        "archive_index": idx + 1,
                                        "archive_count": total_archives,
                                    }
                        else:
                            resp.raise_for_status()
                            content_length = resp.headers.get("Content-Length")
                            total_bytes = int(content_length) if content_length and content_length.isdigit() else 0
                            completed = 0
                            with open(part_path, "wb") as fh:
                                async for chunk in resp.aiter_bytes(chunk_size=1024 * 256):
                                    if not chunk:
                                        continue
                                    fh.write(chunk)
                                    completed += len(chunk)
                                    pct = round(((idx + (completed / total_bytes if total_bytes > 0 else 0.5)) / total_archives) * 90.0, 1)
                                    yield {
                                        "status": "downloading",
                                        "filename": filename,
                                        "completed": completed,
                                        "total": total_bytes,
                                        "percent": pct,
                                        "archive_index": idx + 1,
                                        "archive_count": total_archives,
                                    }

                    net_guard.record_egress(url, "runtime_download", bytes_sent=0)

                    if final_archive.exists():
                        final_archive.unlink()
                    part_path.replace(final_archive)

                    if expected_sha:
                        actual_sha = await asyncio.to_thread(self._compute_sha256, final_archive)
                        if actual_sha != expected_sha:
                            final_archive.unlink(missing_ok=True)
                            yield {
                                "status": "error",
                                "detail": (
                                    f"SHA-256 mismatch for runtime archive {filename}: "
                                    f"expected {expected_sha}, got {actual_sha}"
                                ),
                            }
                            return

                    downloaded_paths.append(final_archive)

            for archive_path in downloaded_paths:
                yield {
                    "status": "extracting",
                    "filename": archive_path.name,
                    "percent": 95.0,
                }
                await asyncio.to_thread(self._extract_archive, archive_path, target_dir)
                archive_path.unlink(missing_ok=True)

            shutil.rmtree(staging_dir, ignore_errors=True)
            self._ensure_posix_executable(target_dir)

            binary = self._find_binary_in_dir(target_dir)
            if binary is None:
                yield {
                    "status": "error",
                    "detail": f"Runtime extracted to {target_dir}, but llama-server binary was not found.",
                }
                return

            yield {
                "status": "done",
                "tag": tag,
                "backend": resolved_backend,
                "binary_path": str(binary),
                "percent": 100.0,
            }
        except Exception as exc:
            logger.exception("Failed to install llama-server runtime")
            yield {
                "status": "error",
                "detail": str(exc),
                "blocked": isinstance(exc, net_guard.EgressBlockedError),
            }

    # ------------------------------------------------------------------
    # Subprocess lifecycle
    # ------------------------------------------------------------------

    @staticmethod
    def _pick_free_port() -> int:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.bind(("127.0.0.1", 0))
            return int(s.getsockname()[1])

    def _drain_stderr(self, pipe) -> None:
        try:
            for raw_line in iter(pipe.readline, b""):
                if not raw_line:
                    break
                line = raw_line.decode("utf-8", errors="replace").rstrip("\r\n")
                if line:
                    self._stderr_lines.append(line)
        except Exception:
            pass
        finally:
            try:
                pipe.close()
            except Exception:
                pass

    async def start(
        self,
        model_path: str,
        n_ctx: int,
        n_batch: int,
        n_threads: int,
        n_gpu_layers: int,
        mmproj_path: Optional[str] = None,
        flash_attn: bool = True,
    ) -> str:
        """Spawn ``llama-server`` on an ephemeral loopback port and wait until healthy."""
        binary = self.find_binary()
        if binary is None:
            raise RuntimeError(
                "llama-server runtime binary not found. "
                "Install it via POST /api/v1/local-models/runtime/install or set VESPER_LLAMA_SERVER_BIN."
            )

        if self.is_running:
            await self.stop()

        port = self._pick_free_port()
        ngl = 999 if int(n_gpu_layers) < 0 else int(n_gpu_layers)

        cmd: List[str] = [
            str(binary),
            "--model",
            str(model_path),
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--ctx-size",
            str(int(n_ctx)),
            "--n-gpu-layers",
            str(ngl),
            "--threads",
            str(int(n_threads)),
            "--batch-size",
            str(int(n_batch)),
            "--parallel",
            "2",
            "--jinja",
            "--no-webui",
            "--cache-type-k",
            "q8_0",
            "--cache-type-v",
            "q8_0",
        ]

        if flash_attn and ngl != 0:
            cmd.extend(["--flash-attn", "on"])

        if mmproj_path:
            cmd.extend(["--mmproj", str(mmproj_path)])
            if ngl == 0:
                cmd.append("--no-mmproj-offload")

        env = os.environ.copy()
        bin_dir = str(binary.parent)
        if sys.platform == "win32":
            env["PATH"] = f"{bin_dir}{os.pathsep}{env.get('PATH', '')}"
        elif sys.platform == "darwin":
            prev = env.get("DYLD_LIBRARY_PATH", "")
            env["DYLD_LIBRARY_PATH"] = f"{bin_dir}:{prev}" if prev else bin_dir
        else:
            prev = env.get("LD_LIBRARY_PATH", "")
            env["LD_LIBRARY_PATH"] = f"{bin_dir}:{prev}" if prev else bin_dir

        popen_kwargs: Dict[str, Any] = {
            "stdout": subprocess.DEVNULL,
            "stderr": subprocess.PIPE,
            "cwd": bin_dir,
            "env": env,
        }

        if sys.platform == "win32":
            popen_kwargs["creationflags"] = (
                subprocess.CREATE_NO_WINDOW | subprocess.CREATE_NEW_PROCESS_GROUP
            )
        else:
            popen_kwargs["start_new_session"] = True
            if sys.platform.startswith("linux"):
                def _set_pdeathsig() -> None:
                    try:
                        import ctypes
                        libc = ctypes.CDLL("libc.so.6", use_errno=True)
                        pr_set_pdeathsig = 1
                        libc.prctl(pr_set_pdeathsig, signal.SIGTERM)
                    except Exception:
                        pass

                popen_kwargs["preexec_fn"] = _set_pdeathsig

        self._stderr_lines.clear()
        self._last_error = None
        self._port = port
        self._active_binary = binary
        self._active_backend = self.get_preferred_backend()

        logger.info("Starting llama-server on 127.0.0.1:%d: %s", port, " ".join(cmd))
        proc = subprocess.Popen(cmd, **popen_kwargs)
        self._proc = proc

        if proc.stderr is not None:
            t = threading.Thread(
                target=self._drain_stderr,
                args=(proc.stderr,),
                name="llama-server-stderr",
                daemon=True,
            )
            t.start()
            self._stderr_thread = t

        timeout_s = float(os.getenv("VESPER_LLAMA_START_TIMEOUT", "120"))
        deadline = time.monotonic() + max(1.0, timeout_s)
        health_url = f"http://127.0.0.1:{port}/health"

        try:
            async with httpx.AsyncClient(timeout=httpx.Timeout(2.0)) as client:
                while time.monotonic() < deadline:
                    rc = proc.poll()
                    if rc is not None:
                        if self._stderr_thread is not None:
                            self._stderr_thread.join(timeout=0.5)
                        stderr_tail = "\n".join(self._stderr_lines)
                        msg = (
                            f"llama-server exited early with code {rc}"
                            + (f": {stderr_tail}" if stderr_tail else "")
                        )
                        self._last_error = msg
                        self.stop_sync()
                        raise RuntimeError(msg)

                    try:
                        resp = await client.get(health_url)
                        if resp.status_code == 200:
                            status_val = ""
                            try:
                                body = resp.json()
                                if isinstance(body, dict):
                                    status_val = str(body.get("status") or "").strip().lower()
                            except Exception:
                                pass
                            if status_val in ("ok", "no slot available", ""):
                                return f"http://127.0.0.1:{port}"
                        # 503 ("loading model") -> keep waiting
                    except (httpx.ConnectError, httpx.ReadTimeout, httpx.ConnectTimeout, OSError):
                        pass

                    await asyncio.sleep(0.15)
        except Exception:
            if self._proc is proc:
                self.stop_sync()
            raise

        stderr_tail = "\n".join(self._stderr_lines)
        msg = (
            f"llama-server failed to become healthy within {timeout_s:.0f}s"
            + (f": {stderr_tail}" if stderr_tail else "")
        )
        self._last_error = msg
        self.stop_sync()
        raise RuntimeError(msg)

    def stop_sync(self) -> None:
        """Synchronously terminate and reap the managed ``llama-server`` subprocess."""
        proc = self._proc
        self._proc = None
        self._port = None
        self._active_binary = None
        self._active_backend = None

        if proc is None:
            return

        try:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=5.0)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=5.0)
            else:
                proc.wait(timeout=1.0)
        except Exception as exc:
            logger.debug("Error stopping llama-server process: %s", exc)
        finally:
            if self._stderr_thread is not None:
                self._stderr_thread.join(timeout=0.5)
                self._stderr_thread = None

    async def stop(self) -> None:
        """Asynchronously terminate and reap the managed ``llama-server`` subprocess."""
        await asyncio.to_thread(self.stop_sync)


# Singleton
llama_runtime_manager = LlamaRuntimeManager()
