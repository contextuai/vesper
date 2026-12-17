"""
Auto-Managed Strata Runtime Manager (SPEC-35).

Discovers, installs on demand from GitHub Releases (with Airplane Lock &
path-traversal guards), checks strict per-model MoE compatibility, and
supervises the ``strata`` subprocess over loopback HTTP.
"""

from __future__ import annotations

import asyncio
import atexit
import logging
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any, AsyncGenerator, Deque, Dict, List, Optional, Tuple

import httpx

from services.runtime_base import (
    InferenceRuntime,
    ModelProfile,
    RuntimeCapabilities,
    RuntimeCompatibility,
    RuntimeLaunchConfig,
    compute_sha256,
    pick_free_port,
    safe_extract_archive,
)
from services.strata_runtime_manifest import (
    STRATA_RELEASES_API,
    get_strata_runtime_spec,
    get_strata_runtime_tag,
    select_release_asset,
)

logger = logging.getLogger(__name__)

_REPO_ROOT = Path(__file__).resolve().parent.parent.parent

SUPPORTED_STRATA_ARCHS = frozenset({
    "qwen3moe",
    "qwen3_moe",
    "qwen4exp",
    "qwen4moe",
    "qwen4_moe",
    "deepseek2",
    "deepseek_v4",
    "hunyuan_moe",
})

SUPPORTED_STRATA_QUANTS = frozenset({
    "UD-Q4_K_XL",
    "Q4_K_XL",
    "IQ4_XS",
    "IQ4_NL",
    "IQ3_S",
    "IQ3_XXS",
    "Q4_K_M",
    "Q2_K",
    "Q8_0",
    "UNKNOWN",
})

_ARCHIVE_SUFFIXES = (".tar.gz", ".tgz", ".tar.bz2", ".tar.xz", ".tar", ".zip")


def _binary_candidates() -> Tuple[str, ...]:
    if sys.platform == "win32":
        return ("strata.exe", "strata")
    return ("strata", "strata.exe")


class StrataRuntimeManager(InferenceRuntime):
    """Discover, download, validate compatibility, and manage ``strata``."""

    _CAPABILITIES = RuntimeCapabilities(
        supports_arbitrary_gguf=False,
        supports_vision_mmproj=True,
        supports_gbnf_grammar=False,
        supports_openai_tools=True,
        supports_fim_completions=False,
        supports_moe_expert_cache=True,
        supports_slot_kv_cache=False,
    )

    def __init__(self) -> None:
        self._proc: Optional[subprocess.Popen] = None
        self._port: Optional[int] = None
        self._stderr_lines: Deque[str] = deque(maxlen=200)
        self._stderr_thread: Optional[threading.Thread] = None
        self._last_error: Optional[str] = None
        self._active_binary: Optional[Path] = None
        self._active_backend: Optional[str] = None
        self._detached_daemon: bool = False
        self._launch_mode: Optional[str] = None
        self._healthy_started: bool = False
        atexit.register(self.stop_sync)

    # ------------------------------------------------------------------
    # InferenceRuntime identity & state properties
    # ------------------------------------------------------------------

    @property
    def runtime_id(self) -> str:
        return "strata"

    @property
    def display_name(self) -> str:
        return "Strata (MoE Turbo)"

    @property
    def license_name(self) -> str:
        return "MIT"

    @property
    def capabilities(self) -> RuntimeCapabilities:
        return self._CAPABILITIES

    @property
    def is_running(self) -> bool:
        if self._port is None:
            return False
        if self._detached_daemon:
            return True
        if self._proc is None:
            return False
        rc = self._proc.poll()
        if rc is None:
            return True
        return self._launch_mode == "launch" and rc == 0 and self._healthy_started

    @property
    def base_url(self) -> Optional[str]:
        if self._port is None:
            return None
        return f"http://127.0.0.1:{self._port}"

    def get_recent_stderr(self) -> List[str]:
        return list(self._stderr_lines)

    # ------------------------------------------------------------------
    # Paths & binary discovery
    # ------------------------------------------------------------------

    @staticmethod
    def get_runtimes_root() -> Path:
        override = (os.getenv("VESPER_RUNTIMES_DIR") or "").strip()
        if override:
            return Path(override).expanduser()
        return Path.home() / ".contextuai-solo" / "runtimes"

    @classmethod
    def get_cache_dir(cls, tag: Optional[str] = None, backend: Optional[str] = None) -> Path:
        resolved_tag = (tag or "").strip() or get_strata_runtime_tag()
        resolved_backend = (backend or cls.get_preferred_backend()).strip().lower()
        return cls.get_runtimes_root() / "strata" / resolved_tag / resolved_backend

    @staticmethod
    def get_preferred_backend() -> str:
        env_backend = (
            os.getenv("VESPER_STRATA_BACKEND")
            or os.getenv("VESPER_LLAMA_BACKEND")
            or ""
        ).strip().lower()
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
        """Locate ``strata`` binary using deterministic priority order:

        1. ``VESPER_STRATA_BIN`` env var
        2. Bundled sidecar directory (frozen or repo ``frontend/src-tauri/sidecar/runtimes/strata``)
        3. Managed cache (``<VESPER_RUNTIMES_DIR>/strata/<tag>/<backend>``)
        4. ``shutil.which("strata")``
        """
        env_bin = (os.getenv("VESPER_STRATA_BIN") or "").strip()
        if env_bin:
            p = Path(env_bin).expanduser()
            if p.is_file():
                return p

        preferred = (backend or self.get_preferred_backend()).strip().lower()
        spec = get_strata_runtime_spec(backend=preferred)
        resolved_backend = str(spec["backend"])
        tag = str(spec["tag"])

        # 2. Bundled sidecar runtimes/strata directory
        sidecar_roots: List[Path] = []
        if getattr(sys, "frozen", False):
            sidecar_roots.append(Path(sys.executable).parent / "runtimes" / "strata")
            meipass = getattr(sys, "_MEIPASS", None)
            if meipass:
                sidecar_roots.append(Path(meipass) / "runtimes" / "strata")
        else:
            sidecar_roots.append(_REPO_ROOT / "frontend" / "src-tauri" / "sidecar" / "runtimes" / "strata")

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
        for candidate_name in _binary_candidates():
            which_path = shutil.which(candidate_name)
            if which_path:
                p = Path(which_path)
                if p.is_file():
                    return p

        return None

    def is_available(self, backend: Optional[str] = None) -> bool:
        return self.find_binary(backend=backend) is not None

    def get_runtime_status(self, backend: Optional[str] = None) -> Dict[str, Any]:
        preferred = (backend or self.get_preferred_backend()).strip().lower()
        spec = get_strata_runtime_spec(backend=preferred)
        resolved_backend = str(spec["backend"])
        binary = self.find_binary(backend=preferred)

        recommended_backend = preferred
        try:
            from services.hardware import get_hardware_profile

            recommended_backend = str(
                get_hardware_profile().get("recommended_backend") or "cpu"
            ).lower()
        except Exception:
            pass

        return {
            "runtime_id": self.runtime_id,
            "display_name": self.display_name,
            "license": self.license_name,
            "capabilities": self.capabilities.to_dict(),
            "installable": True,
            "available": binary is not None,
            "binary_path": str(binary) if binary else None,
            "tag": spec["tag"],
            "backend": resolved_backend,
            "requested_backend": preferred,
            "recommended_backend": recommended_backend,
            "supports_gpu_offload": bool(
                binary is not None and resolved_backend in ("cuda", "metal", "vulkan", "rocm")
            ),
            "running": self.is_running,
            "base_url": self.base_url,
            "port": self._port,
            "cache_dir": str(self.get_cache_dir(tag=spec["tag"], backend=resolved_backend)),
            "spec": spec,
            "last_error": self._last_error,
        }

    # ------------------------------------------------------------------
    # Compatibility gating
    # ------------------------------------------------------------------

    def check_model_compatibility(
        self,
        profile: ModelProfile,
        catalog_entry: Optional[Dict[str, Any]] = None,
    ) -> RuntimeCompatibility:
        """Assess whether ``profile`` can execute cleanly on Strata."""
        if profile.strata_config_path:
            return RuntimeCompatibility(
                runtime_id=self.runtime_id,
                compatible=True,
                recommended=True,
                reason="Strata Pack configuration detected; Strata provides tiered MoE acceleration.",
                requires_repack=False,
            )

        supported_runtimes = [
            str(r).strip().lower()
            for r in ((catalog_entry or {}).get("supported_runtimes") or [])
        ]
        if self.runtime_id in supported_runtimes:
            return RuntimeCompatibility(
                runtime_id=self.runtime_id,
                compatible=True,
                recommended=bool(profile.is_moe),
                reason="Verified Strata-compatible MoE model from catalog.",
                requires_repack=False,
            )

        arch = (profile.architecture or "").strip().lower()
        quant = (profile.quantization or "UNKNOWN").strip().upper()

        if not profile.is_moe:
            return RuntimeCompatibility(
                runtime_id=self.runtime_id,
                compatible=False,
                recommended=False,
                reason=(
                    f"Dense/non-MoE model ('{profile.architecture}') is not supported by Strata; "
                    "dense and arbitrary .gguf models run on llama-server."
                ),
                requires_repack=False,
            )

        if arch not in SUPPORTED_STRATA_ARCHS:
            return RuntimeCompatibility(
                runtime_id=self.runtime_id,
                compatible=False,
                recommended=False,
                reason=(
                    f"MoE architecture '{profile.architecture}' is not supported by Strata "
                    f"(supported: {', '.join(sorted(SUPPORTED_STRATA_ARCHS))}); "
                    "unsupported .gguf models run on llama-server."
                ),
                requires_repack=False,
            )

        if quant not in SUPPORTED_STRATA_QUANTS:
            return RuntimeCompatibility(
                runtime_id=self.runtime_id,
                compatible=False,
                recommended=False,
                reason=(
                    f"Quantization '{profile.quantization}' is not supported by Strata "
                    "(requires UD-Q4_K_XL, IQ4_XS, IQ4_NL, IQ3_S, Q4_K_M, Q8_0, etc.); "
                    "unsupported .gguf models run on llama-server."
                ),
                requires_repack=True,
            )

        return RuntimeCompatibility(
            runtime_id=self.runtime_id,
            compatible=True,
            recommended=True,
            reason=(
                f"Compatible MoE architecture '{profile.architecture}' ({profile.quantization}); "
                "switchable between llama-server and Strata."
            ),
            requires_repack=False,
        )

    # ------------------------------------------------------------------
    # Permissions & safe installation
    # ------------------------------------------------------------------

    @staticmethod
    def _ensure_posix_executable(root: Path) -> None:
        if os.name == "nt" or not root.exists():
            return
        for item in root.rglob("*"):
            if item.is_symlink() or not item.is_file():
                continue
            name = item.name
            in_bin_dir = item.parent.name == "bin"
            is_python_bin = in_bin_dir and (name.startswith("python3") or name == "python")
            if (
                name == "strata"
                or name.startswith("strata-")
                or is_python_bin
                or (in_bin_dir and name.startswith("pip"))
                or name.endswith(".dylib")
                or ".so" in name
            ):
                try:
                    mode = item.stat().st_mode
                    os.chmod(item, mode | 0o755)
                except OSError:
                    pass

    @classmethod
    def _ensure_bundled_python_executable(cls, binary: Path) -> None:
        """Ensure ``python/bin/python3*`` beside a managed ``strata`` install is executable."""
        if os.name == "nt":
            return
        py_bin_dir = binary.parent.parent / "python" / "bin"
        if py_bin_dir.is_dir():
            cls._ensure_posix_executable(py_bin_dir)

    @staticmethod
    def _extract_expected_sha256(asset: Dict[str, Any]) -> Optional[str]:
        raw = str(asset.get("sha256") or asset.get("digest") or "").strip().lower()
        if raw.startswith("sha256:"):
            raw = raw[7:].strip()
        return raw or None

    async def install_runtime(
        self, backend: Optional[str] = None
    ) -> AsyncGenerator[Dict[str, Any], None]:
        """Download and install Strata from GitHub Releases with Airplane Lock enforcement."""
        preferred = (backend or self.get_preferred_backend()).strip().lower()
        spec = get_strata_runtime_spec(backend=preferred)
        resolved_backend = str(spec["backend"])
        tag = str(spec["tag"])
        target_dir = self.get_cache_dir(tag=tag, backend=resolved_backend)

        existing = self._find_binary_in_dir(target_dir)
        if existing is not None:
            self._ensure_posix_executable(target_dir)
            yield {
                "status": "done",
                "runtime_id": self.runtime_id,
                "tag": tag,
                "backend": resolved_backend,
                "binary_path": str(existing),
                "percent": 100.0,
                "already_exists": True,
            }
            return

        from services import net_guard

        release_url = str(spec["release_url"])
        # Enforce Airplane Lock BEFORE creating directories or opening any socket
        try:
            net_guard.assert_egress_allowed(release_url, "runtime_download")
        except Exception as exc:
            yield {
                "status": "error",
                "runtime_id": self.runtime_id,
                "detail": str(exc),
                "blocked": True,
                "url": release_url,
            }
            return

        yield {
            "status": "starting",
            "runtime_id": self.runtime_id,
            "tag": tag,
            "backend": resolved_backend,
            "percent": 0.0,
        }

        staging_dir = target_dir / ".downloads"
        try:
            async with httpx.AsyncClient(
                follow_redirects=True,
                timeout=httpx.Timeout(30.0, read=180.0),
            ) as client:
                # 1. Fetch release metadata from GitHub Releases API
                net_guard.assert_egress_allowed(release_url, "runtime_download")
                resp = await client.get(
                    release_url,
                    headers={"Accept": "application/vnd.github+json"},
                )
                if resp.status_code == 404 and tag.lower() == "latest":
                    net_guard.assert_egress_allowed(STRATA_RELEASES_API, "runtime_download")
                    list_resp = await client.get(
                        STRATA_RELEASES_API,
                        headers={"Accept": "application/vnd.github+json"},
                    )
                    list_resp.raise_for_status()
                    net_guard.record_egress(STRATA_RELEASES_API, "runtime_download", bytes_sent=0)
                    releases = list_resp.json()
                    release_data = releases[0] if isinstance(releases, list) and releases else {}
                else:
                    resp.raise_for_status()
                    net_guard.record_egress(release_url, "runtime_download", bytes_sent=0)
                    release_data = resp.json()

                assets = release_data.get("assets") if isinstance(release_data, dict) else []
                asset = select_release_asset(assets or [], spec)
                if not asset:
                    yield {
                        "status": "error",
                        "runtime_id": self.runtime_id,
                        "detail": (
                            f"No prebuilt Strata release asset matched "
                            f"os={spec['os']}, arch={spec['arch']}, backend={resolved_backend}."
                        ),
                    }
                    return

                asset_name = str(asset["name"])
                asset_url = str(asset.get("browser_download_url") or asset.get("url") or "")
                expected_sha = self._extract_expected_sha256(asset)

                # Enforce Airplane Lock BEFORE downloading the release asset
                net_guard.assert_egress_allowed(asset_url, "runtime_download")

                target_dir.mkdir(parents=True, exist_ok=True)
                staging_dir.mkdir(parents=True, exist_ok=True)

                final_download = staging_dir / Path(asset_name).name
                part_path = staging_dir / f"{Path(asset_name).name}.part"

                async with client.stream("GET", asset_url) as dl_resp:
                    dl_resp.raise_for_status()
                    content_length = dl_resp.headers.get("Content-Length")
                    total_bytes = (
                        int(content_length)
                        if content_length and content_length.isdigit()
                        else int(asset.get("size") or 0)
                    )
                    completed = 0
                    with open(part_path, "wb") as fh:
                        async for chunk in dl_resp.aiter_bytes(chunk_size=1024 * 256):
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
                                "runtime_id": self.runtime_id,
                                "filename": asset_name,
                                "completed": completed,
                                "total": total_bytes,
                                "percent": pct,
                            }

                net_guard.record_egress(asset_url, "runtime_download", bytes_sent=0)

                if final_download.exists():
                    final_download.unlink()
                part_path.replace(final_download)

                if expected_sha:
                    actual_sha = await asyncio.to_thread(compute_sha256, final_download)
                    if actual_sha != expected_sha:
                        final_download.unlink(missing_ok=True)
                        yield {
                            "status": "error",
                            "runtime_id": self.runtime_id,
                            "detail": (
                                f"SHA-256 mismatch for Strata asset {asset_name}: "
                                f"expected {expected_sha}, got {actual_sha}"
                            ),
                        }
                        return

                yield {
                    "status": "extracting",
                    "runtime_id": self.runtime_id,
                    "filename": asset_name,
                    "percent": 95.0,
                }

                low_name = final_download.name.lower()
                if any(low_name.endswith(sfx) for sfx in _ARCHIVE_SUFFIXES):
                    await asyncio.to_thread(safe_extract_archive, final_download, target_dir)
                    final_download.unlink(missing_ok=True)
                else:
                    dest_bin_name = (
                        "strata.exe"
                        if (sys.platform == "win32" or low_name.endswith(".exe"))
                        else "strata"
                    )
                    dest_bin = target_dir / dest_bin_name
                    shutil.move(str(final_download), str(dest_bin))

                shutil.rmtree(staging_dir, ignore_errors=True)
                self._ensure_posix_executable(target_dir)

                binary = self._find_binary_in_dir(target_dir)
                if binary is None:
                    yield {
                        "status": "error",
                        "runtime_id": self.runtime_id,
                        "detail": f"Strata installed to {target_dir}, but executable was not found.",
                    }
                    return

                yield {
                    "status": "done",
                    "runtime_id": self.runtime_id,
                    "tag": tag,
                    "backend": resolved_backend,
                    "binary_path": str(binary),
                    "percent": 100.0,
                }
        except Exception as exc:
            logger.exception("Failed to install Strata runtime")
            yield {
                "status": "error",
                "runtime_id": self.runtime_id,
                "detail": str(exc),
                "blocked": isinstance(exc, net_guard.EgressBlockedError),
            }

    # ------------------------------------------------------------------
    # Subprocess lifecycle
    # ------------------------------------------------------------------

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

    async def start_with_config(self, config: RuntimeLaunchConfig) -> str:
        """Spawn ``strata serve`` (config-backed) or ``strata launch`` on loopback and wait until healthy."""
        binary = self.find_binary()
        if binary is None:
            raise RuntimeError(
                "Strata runtime binary not found. "
                "Install it via POST /api/v1/local-models/runtime/install with runtime_id='strata' "
                "or set VESPER_STRATA_BIN."
            )

        self._ensure_bundled_python_executable(binary)

        if self.is_running:
            await self.stop()

        port = pick_free_port()
        if config.strata_config_path:
            launch_mode = "serve"
            cmd: List[str] = [
                str(binary),
                "serve",
                "--config",
                str(config.strata_config_path),
                "--host",
                "127.0.0.1",
                "--port",
                str(port),
                "--quiet",
            ]
        else:
            launch_mode = "launch"
            cmd = [
                str(binary),
                "launch",
                "--model-path",
                str(config.model_path),
                "--access",
                "local",
                "--listen",
                "127.0.0.1",
                "--port",
                str(port),
                "--yes",
                "--no-tui",
                "--no-api-key",
            ]
            if config.n_ctx and int(config.n_ctx) > 0:
                cmd.extend(["--context", str(int(config.n_ctx))])

        if config.extra_args:
            cmd.extend(str(a) for a in config.extra_args)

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
        self._detached_daemon = False
        self._launch_mode = launch_mode
        self._healthy_started = False

        logger.info("Starting strata on 127.0.0.1:%d: %s", port, " ".join(cmd))
        proc = subprocess.Popen(cmd, **popen_kwargs)
        self._proc = proc

        if proc.stderr is not None:
            t = threading.Thread(
                target=self._drain_stderr,
                args=(proc.stderr,),
                name="strata-stderr",
                daemon=True,
            )
            t.start()
            self._stderr_thread = t

        timeout_s = float(os.getenv("VESPER_STRATA_START_TIMEOUT", "120"))
        deadline = time.monotonic() + max(1.0, timeout_s)
        health_url = f"http://127.0.0.1:{port}/health"
        models_url = f"http://127.0.0.1:{port}/v1/models"
        launcher_exited_ok = False
        detached_grace_deadline: Optional[float] = None

        try:
            async with httpx.AsyncClient(timeout=httpx.Timeout(2.0)) as client:
                while time.monotonic() < deadline:
                    rc = proc.poll()
                    if rc is not None:
                        if rc != 0 or launch_mode == "serve":
                            if self._stderr_thread is not None:
                                self._stderr_thread.join(timeout=0.5)
                            stderr_tail = "\n".join(self._stderr_lines)
                            msg = (
                                f"strata exited early with code {rc}"
                                + (f": {stderr_tail}" if stderr_tail else "")
                            )
                            self._last_error = msg
                            self.stop_sync()
                            raise RuntimeError(msg)
                        if not launcher_exited_ok:
                            launcher_exited_ok = True
                            detached_grace_deadline = min(deadline, time.monotonic() + 3.0)

                    for probe_url in (health_url, models_url):
                        try:
                            resp = await client.get(probe_url)
                            if resp.status_code == 200:
                                self._healthy_started = True
                                if launcher_exited_ok or (launch_mode == "launch" and proc.poll() == 0):
                                    self._detached_daemon = True
                                return f"http://127.0.0.1:{port}"
                        except (httpx.ConnectError, httpx.ReadTimeout, httpx.ConnectTimeout, OSError):
                            pass

                    if detached_grace_deadline is not None and time.monotonic() >= detached_grace_deadline:
                        if self._stderr_thread is not None:
                            self._stderr_thread.join(timeout=0.5)
                        stderr_tail = "\n".join(self._stderr_lines)
                        msg = (
                            "strata launch exited with code 0 without an active server on "
                            f"127.0.0.1:{port}"
                            + (f": {stderr_tail}" if stderr_tail else "")
                        )
                        self._last_error = msg
                        self.stop_sync()
                        raise RuntimeError(msg)

                    await asyncio.sleep(0.15)
        except Exception:
            if self._proc is proc:
                self.stop_sync()
            raise

        stderr_tail = "\n".join(self._stderr_lines)
        msg = (
            f"strata failed to become healthy within {timeout_s:.0f}s"
            + (f": {stderr_tail}" if stderr_tail else "")
        )
        self._last_error = msg
        self.stop_sync()
        raise RuntimeError(msg)

    def stop_sync(self) -> None:
        """Synchronously terminate and reap the managed ``strata`` subprocess."""
        proc = self._proc
        prev_binary = self._active_binary
        was_detached = self._detached_daemon
        prev_mode = self._launch_mode
        was_healthy = self._healthy_started
        self._proc = None
        self._port = None
        self._active_binary = None
        self._active_backend = None
        self._detached_daemon = False
        self._launch_mode = None
        self._healthy_started = False

        proc_rc = proc.poll() if proc is not None else None
        should_stop_daemon = was_detached or (
            prev_mode == "launch" and proc_rc == 0 and was_healthy
        )
        if should_stop_daemon and prev_binary is not None and prev_binary.exists():
            try:
                subprocess.run(
                    [str(prev_binary), "launch", "--stop"],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    timeout=15.0,
                )
            except Exception as exc:
                logger.debug("Error stopping detached strata daemon: %s", exc)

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
            logger.debug("Error stopping strata process: %s", exc)
        finally:
            if self._stderr_thread is not None:
                self._stderr_thread.join(timeout=0.5)
                self._stderr_thread = None

    async def stop(self) -> None:
        """Asynchronously terminate and reap the managed ``strata`` subprocess."""
        await asyncio.to_thread(self.stop_sync)


strata_runtime_manager = StrataRuntimeManager()
