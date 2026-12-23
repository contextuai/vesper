"""
Async Git Worktree Sandbox Service for Vesper's Code Agent.

Isolates every coding task (and every Mode B subtask) inside a dedicated git
worktree and branch under ``~/.contextuai-solo/worktrees`` (overridable via
``VESPER_WORKTREES_DIR``). Never uses ``shell=True``.
"""

from __future__ import annotations

import asyncio
import os
import re
import shutil
import weakref
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

_OPENCODE_CONFIG_FILENAME = ".vesper-opencode.json"
_MAX_UNTRACKED_DIFF_BYTES = 200 * 1024

_FORBIDDEN_SYSTEM_PREFIXES = (
    "/etc",
    "/private/etc",
    "/System",
    "/bin",
    "/sbin",
    "/usr/bin",
    "/usr/sbin",
    "C:\\Windows",
    "C:/Windows",
)

_GIT_IDENTITY_ARGS = (
    "-c",
    "user.name=Vesper Code Agent",
    "-c",
    "user.email=code-agent@vesper.local",
)

_STATUS_MAP = {
    "A": "added",
    "M": "modified",
    "D": "deleted",
    "R": "renamed",
    "C": "copied",
    "T": "typechange",
}

_SKIP_TREE_DIRS = {".git", "node_modules", "__pycache__", ".venv", "venv", "dist", "build"}

_REPO_LOCKS: "weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, Dict[str, asyncio.Lock]]" = (
    weakref.WeakKeyDictionary()
)


def _get_repo_lock(repo_root: Path) -> asyncio.Lock:
    """Return a per-event-loop, per-resolved-repository ``asyncio.Lock``."""
    loop = asyncio.get_running_loop()
    per_loop = _REPO_LOCKS.get(loop)
    if per_loop is None:
        per_loop = {}
        _REPO_LOCKS[loop] = per_loop
    key = os.path.normcase(str(repo_root.resolve()))
    lock = per_loop.get(key)
    if lock is None:
        lock = asyncio.Lock()
        per_loop[key] = lock
    return lock


async def _run_git(
    args: List[str],
    *,
    cwd: Optional[Path] = None,
    check: bool = True,
    allow_codes: Tuple[int, ...] = (0,),
    timeout: float = 120.0,
) -> Tuple[int, str, str]:
    """Execute ``git`` via ``create_subprocess_exec`` (never shell=True)."""
    proc = await asyncio.create_subprocess_exec(
        "git",
        *args,
        cwd=str(cwd) if cwd is not None else None,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    try:
        stdout_b, stderr_b = await asyncio.wait_for(
            proc.communicate(), timeout=timeout
        )
    except BaseException:
        if proc.returncode is None:
            try:
                proc.kill()
            except ProcessLookupError:
                pass
            except Exception:
                pass
        try:
            await asyncio.shield(proc.wait())
        except BaseException:
            pass
        raise
    stdout = stdout_b.decode("utf-8", errors="replace")
    stderr = stderr_b.decode("utf-8", errors="replace")
    rc = proc.returncode if proc.returncode is not None else -1

    if check and rc not in allow_codes:
        detail = stderr.strip() or stdout.strip() or f"exit code {rc}"
        raise RuntimeError(f"git {' '.join(args)} failed: {detail}")
    return rc, stdout, stderr


def _is_forbidden_system_path(path_obj: Path) -> Optional[str]:
    text = str(path_obj)
    for prefix in _FORBIDDEN_SYSTEM_PREFIXES:
        norm = prefix.rstrip("/\\")
        if text == norm or text.startswith(norm + os.sep) or text.startswith(norm + "/"):
            return prefix
        if norm.lower().startswith("c:") and text.lower().startswith(norm.lower()):
            rest = text[len(norm):]
            if not rest or rest[0] in ("\\", "/"):
                return prefix
    if path_obj == path_obj.parent:
        return text
    return None


def get_worktrees_root() -> Path:
    """Return the root directory where isolated coding worktrees live."""
    env_dir = (os.getenv("VESPER_WORKTREES_DIR") or "").strip()
    root = (
        Path(env_dir).expanduser()
        if env_dir
        else Path.home() / ".contextuai-solo" / "worktrees"
    )
    root.mkdir(parents=True, exist_ok=True)
    return root.resolve()


async def validate_workspace_root(
    workspace_root: str,
    allowed_roots: Optional[List[str]] = None,
) -> Path:
    """Validate that ``workspace_root`` is a safe, policy-allowed git repo."""
    if not workspace_root or not isinstance(workspace_root, str):
        raise ValueError("workspace_root is required")
    if "\x00" in workspace_root:
        raise ValueError("workspace_root must not contain null bytes")

    expanded = Path(workspace_root.strip()).expanduser()
    resolved = expanded.resolve()

    if not resolved.exists() or not resolved.is_dir():
        raise ValueError(f"workspace_root does not exist or is not a directory: {workspace_root}")

    for candidate in (expanded, resolved):
        forbidden = _is_forbidden_system_path(candidate)
        if forbidden:
            raise ValueError(f"Refusing to run Code Agent inside system directory '{forbidden}'")

    roots = [str(r).strip() for r in (allowed_roots or []) if r and str(r).strip()]
    if roots:
        allowed_resolved = [Path(r).expanduser().resolve() for r in roots]
        if not any(resolved.is_relative_to(ar) for ar in allowed_resolved):
            raise PermissionError(
                f"Workspace '{resolved}' is outside enterprise code_agent_allowed_roots."
            )

    rc, stdout, stderr = await _run_git(
        ["-C", str(resolved), "rev-parse", "--show-toplevel"],
        check=False,
    )
    if rc != 0 or not stdout.strip():
        detail = stderr.strip() or "not a git repository"
        raise ValueError(f"workspace_root must be a git repository: {detail}")

    toplevel = Path(stdout.strip()).resolve()
    forbidden_top = _is_forbidden_system_path(toplevel)
    if forbidden_top:
        raise ValueError(f"Git repository root resolves inside system directory '{forbidden_top}'")
    if roots:
        allowed_resolved = [Path(r).expanduser().resolve() for r in roots]
        if not any(toplevel.is_relative_to(ar) for ar in allowed_resolved):
            raise PermissionError(
                f"Git repository root '{toplevel}' is outside enterprise code_agent_allowed_roots."
            )

    return toplevel


async def get_head_commit(repo_root: Path, ref: str = "HEAD") -> str:
    """Resolve ``ref`` to a full commit SHA in ``repo_root``."""
    _, stdout, _ = await _run_git(["-C", str(repo_root), "rev-parse", ref])
    return stdout.strip()


async def create_worktree(
    repo_root: Path,
    task_id: str,
    suffix: str = "",
    base_ref: str = "HEAD",
) -> Dict[str, str]:
    """Create an isolated git worktree and branch ``vesper/code-<short><suffix>``."""
    short_id = re.sub(r"[^a-zA-Z0-9_-]", "", str(task_id or ""))[:12] or "task"
    clean_suffix = re.sub(r"[^a-zA-Z0-9_-]", "", str(suffix or ""))
    branch_name = f"vesper/code-{short_id}{clean_suffix}"
    worktree_path = get_worktrees_root() / f"{short_id}{clean_suffix}"

    async with _get_repo_lock(repo_root):
        await _run_git(["-C", str(repo_root), "worktree", "prune"], check=False)

        if worktree_path.exists():
            await _discard_worktree_unlocked(repo_root, worktree_path, branch_name)

        await _run_git(
            [
                "-C",
                str(repo_root),
                "worktree",
                "add",
                "-b",
                branch_name,
                str(worktree_path),
                base_ref,
            ]
        )
    return {
        "worktree_path": str(worktree_path),
        "branch_name": branch_name,
    }


def _synthesize_untracked_diff(worktree_path: Path, rel_path: str) -> Tuple[str, int]:
    """Render an untracked file as a unified ``git diff`` hunk."""
    fpath = worktree_path / rel_path
    try:
        raw = fpath.read_bytes()
    except OSError:
        return "", 0

    if b"\x00" in raw[:8192]:
        patch = (
            f"diff --git a/{rel_path} b/{rel_path}\n"
            f"new file mode 100644\n"
            f"Binary files /dev/null and b/{rel_path} differ\n"
        )
        return patch, 0

    truncated = False
    if len(raw) > _MAX_UNTRACKED_DIFF_BYTES:
        raw = raw[:_MAX_UNTRACKED_DIFF_BYTES]
        truncated = True

    text = raw.decode("utf-8", errors="replace")
    lines = text.splitlines()
    count = len(lines)
    header = (
        f"diff --git a/{rel_path} b/{rel_path}\n"
        f"new file mode 100644\n"
        f"--- /dev/null\n"
        f"+++ b/{rel_path}\n"
    )
    if count == 0:
        return header + "@@ -0,0 +0,0 @@\n", 0
    body = "".join(f"+{line}\n" for line in lines)
    if truncated:
        body += "+... [truncated]\n"
    return f"{header}@@ -0,0 +1,{count} @@\n{body}", count


async def get_worktree_diff(
    worktree_path: Path,
    base_ref: str = "HEAD",
) -> Dict[str, Any]:
    """Return tracked + untracked file stats and unified patch against ``base_ref``."""
    exclude_spec = f":(exclude){_OPENCODE_CONFIG_FILENAME}"

    _, name_status_out, _ = await _run_git(
        ["-C", str(worktree_path), "diff", "--name-status", base_ref, "--", ".", exclude_spec],
        check=False,
    )
    _, numstat_out, _ = await _run_git(
        ["-C", str(worktree_path), "diff", "--numstat", base_ref, "--", ".", exclude_spec],
        check=False,
    )
    _, tracked_patch, _ = await _run_git(
        ["-C", str(worktree_path), "diff", base_ref, "--", ".", exclude_spec],
        check=False,
    )
    _, untracked_out, _ = await _run_git(
        ["-C", str(worktree_path), "ls-files", "--others", "--exclude-standard"],
        check=False,
    )

    status_by_path: Dict[str, str] = {}
    for line in name_status_out.splitlines():
        parts = line.split("\t")
        if len(parts) >= 2:
            code = parts[0].strip()[:1]
            path = parts[-1].strip()
            status_by_path[path] = _STATUS_MAP.get(code, "modified")

    stats_by_path: Dict[str, Tuple[int, int]] = {}
    for line in numstat_out.splitlines():
        parts = line.split("\t")
        if len(parts) >= 3:
            add_raw, del_raw, path = parts[0].strip(), parts[1].strip(), parts[-1].strip()
            additions = int(add_raw) if add_raw.isdigit() else 0
            deletions = int(del_raw) if del_raw.isdigit() else 0
            stats_by_path[path] = (additions, deletions)

    files: List[Dict[str, Any]] = []
    seen_paths = set()
    for path in list(status_by_path.keys()) + [p for p in stats_by_path if p not in status_by_path]:
        if path == _OPENCODE_CONFIG_FILENAME or path in seen_paths:
            continue
        seen_paths.add(path)
        additions, deletions = stats_by_path.get(path, (0, 0))
        files.append(
            {
                "path": path,
                "status": status_by_path.get(path, "modified"),
                "additions": additions,
                "deletions": deletions,
            }
        )

    patch_parts: List[str] = []
    if tracked_patch.strip():
        patch_parts.append(tracked_patch.rstrip("\n") + "\n")

    for rel in sorted(untracked_out.splitlines()):
        rel_clean = rel.strip()
        if not rel_clean or rel_clean == _OPENCODE_CONFIG_FILENAME or rel_clean in seen_paths:
            continue
        full_path = worktree_path / rel_clean
        if not full_path.is_file():
            continue
        untracked_patch, line_count = await asyncio.to_thread(
            _synthesize_untracked_diff, worktree_path, rel_clean
        )
        if untracked_patch:
            patch_parts.append(untracked_patch)
        files.append(
            {
                "path": rel_clean,
                "status": "added",
                "additions": line_count,
                "deletions": 0,
            }
        )
        seen_paths.add(rel_clean)

    combined_patch = "".join(patch_parts)
    return {
        "files": files,
        "patch": combined_patch,
        "has_changes": bool(files or combined_patch.strip()),
    }


async def commit_worktree_changes(worktree_path: Path, message: str) -> bool:
    """Stage and commit all worktree changes except ``.vesper-opencode.json``."""
    exclude_spec = f":(exclude){_OPENCODE_CONFIG_FILENAME}"
    _, status_out, _ = await _run_git(["-C", str(worktree_path), "status", "--porcelain"])
    relevant_lines = [
        line for line in status_out.splitlines()
        if line.strip() and line[3:].strip() != _OPENCODE_CONFIG_FILENAME
    ]
    if not relevant_lines:
        return False

    await _run_git(["-C", str(worktree_path), "add", "-A", "--", ".", exclude_spec])
    rc, _, _ = await _run_git(
        ["-C", str(worktree_path), "diff", "--cached", "--quiet"],
        allow_codes=(0, 1),
    )
    if rc == 0:
        return False

    await _run_git(
        ["-C", str(worktree_path), *_GIT_IDENTITY_ARGS, "commit", "-m", message]
    )
    return True


async def merge_branch_into_worktree(target_worktree: Path, source_branch: str) -> None:
    """Merge ``source_branch`` into ``target_worktree``; abort cleanly on conflict."""
    rc, stdout, stderr = await _run_git(
        [
            "-C",
            str(target_worktree),
            *_GIT_IDENTITY_ARGS,
            "merge",
            "--no-ff",
            "-m",
            f"Merge Vesper subtask branch {source_branch}",
            source_branch,
        ],
        check=False,
    )
    if rc != 0:
        _, conflict_out, _ = await _run_git(
            ["-C", str(target_worktree), "diff", "--name-only", "--diff-filter=U"],
            check=False,
        )
        conflicts = [line.strip() for line in conflict_out.splitlines() if line.strip()]
        await _run_git(["-C", str(target_worktree), "merge", "--abort"], check=False)
        detail = ", ".join(conflicts) if conflicts else (stderr.strip() or stdout.strip())
        raise RuntimeError(f"Merge conflict integrating '{source_branch}': {detail}")


async def apply_worktree_to_repo(
    repo_root: Path,
    worktree_path: Path,
    branch_name: str,
    *,
    commit_message: Optional[str] = None,
    target_branch: Optional[str] = None,
) -> Dict[str, Any]:
    """Commit dirty worktree edits, merge ``--no-ff`` into ``repo_root``, remove worktree."""
    msg = commit_message or f"Apply Vesper code task ({branch_name})"

    async with _get_repo_lock(repo_root):
        if worktree_path.exists():
            await commit_worktree_changes(worktree_path, msg)

        if target_branch and target_branch.strip():
            _, cur_branch_out, _ = await _run_git(
                ["-C", str(repo_root), "rev-parse", "--abbrev-ref", "HEAD"],
                check=False,
            )
            if cur_branch_out.strip() != target_branch.strip():
                await _run_git(["-C", str(repo_root), "checkout", target_branch.strip()])

        rc, stdout, stderr = await _run_git(
            [
                "-C",
                str(repo_root),
                *_GIT_IDENTITY_ARGS,
                "merge",
                "--no-ff",
                "-m",
                msg,
                branch_name,
            ],
            check=False,
        )
        if rc != 0:
            _, conflict_out, _ = await _run_git(
                ["-C", str(repo_root), "diff", "--name-only", "--diff-filter=U"],
                check=False,
            )
            conflicts = [line.strip() for line in conflict_out.splitlines() if line.strip()]
            await _run_git(["-C", str(repo_root), "merge", "--abort"], check=False)
            detail = ", ".join(conflicts) if conflicts else (stderr.strip() or stdout.strip())
            raise RuntimeError(f"Merge conflict applying '{branch_name}': {detail}")

        commit_sha = await get_head_commit(repo_root, "HEAD")

        await _run_git(
            ["-C", str(repo_root), "worktree", "remove", "--force", str(worktree_path)],
            check=False,
        )
        if worktree_path.exists():
            await asyncio.to_thread(shutil.rmtree, worktree_path, ignore_errors=True)
        await _run_git(["-C", str(repo_root), "worktree", "prune"], check=False)

    return {
        "applied": True,
        "branch_name": branch_name,
        "commit_sha": commit_sha,
        "message": msg,
    }


async def _discard_worktree_unlocked(
    repo_root: Path,
    worktree_path: Path,
    branch_name: Optional[str] = None,
) -> None:
    """Force-remove a worktree directory and optionally delete its branch (caller holds lock)."""
    await _run_git(
        ["-C", str(repo_root), "worktree", "remove", "--force", str(worktree_path)],
        check=False,
    )
    if worktree_path.exists():
        await asyncio.to_thread(shutil.rmtree, worktree_path, ignore_errors=True)
    await _run_git(["-C", str(repo_root), "worktree", "prune"], check=False)
    if branch_name:
        await _run_git(["-C", str(repo_root), "branch", "-D", branch_name], check=False)


async def discard_worktree(
    repo_root: Path,
    worktree_path: Path,
    branch_name: Optional[str] = None,
) -> None:
    """Force-remove a worktree directory and optionally delete its branch."""
    async with _get_repo_lock(repo_root):
        await _discard_worktree_unlocked(repo_root, worktree_path, branch_name)


async def list_repo_tree_summary(repo_root: Path, max_entries: int = 120) -> List[str]:
    """List up to ``max_entries`` tracked repository paths for planning context."""
    rc, stdout, _ = await _run_git(
        ["-C", str(repo_root), "ls-files"],
        check=False,
    )
    if rc == 0 and stdout.strip():
        return [line.strip() for line in stdout.splitlines() if line.strip()][:max_entries]

    def _walk_repo_tree() -> List[str]:
        entries: List[str] = []
        for current_root, dirs, files in os.walk(repo_root):
            dirs[:] = [
                d for d in sorted(dirs) if d not in _SKIP_TREE_DIRS and not d.startswith(".git")
            ]
            for fname in sorted(files):
                rel = str((Path(current_root) / fname).relative_to(repo_root))
                entries.append(rel)
                if len(entries) >= max_entries:
                    return entries
        return entries

    return await asyncio.to_thread(_walk_repo_tree)
