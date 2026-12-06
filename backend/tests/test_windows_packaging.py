"""Regression tests for Windows sidecar lock prevention, Job Object cleanup, and vesper-backend rename."""

from pathlib import Path
import re


BACKEND_ROOT = Path(__file__).resolve().parent.parent
REPO_ROOT = BACKEND_ROOT.parent


def _extract_nsis_macro(content: str, macro_name: str) -> str:
    match = re.search(
        rf"!macro\s+{re.escape(macro_name)}\b(.*?)!macroend",
        content,
        flags=re.DOTALL,
    )
    assert match is not None, f"Missing NSIS macro !macro {macro_name}"
    return match.group(1)


def _extract_rust_fn(content: str, fn_name: str) -> str:
    match = re.search(
        rf"pub\s+(?:async\s+)?fn\s+{re.escape(fn_name)}\b(.*?)(?=\npub\s+(?:async\s+)?fn\s+|\Z)",
        content,
        flags=re.DOTALL,
    )
    assert match is not None, f"Missing Rust function {fn_name}"
    return match.group(1)


def test_pyinstaller_spec_renamed_to_vesper_backend():
    new_spec = BACKEND_ROOT / "vesper-backend.spec"
    legacy_spec = BACKEND_ROOT / "contextuai-solo-backend.spec"

    assert new_spec.is_file(), "Expected backend/vesper-backend.spec to exist"
    assert not legacy_spec.exists(), "Legacy backend/contextuai-solo-backend.spec should be removed"

    spec_text = new_spec.read_text(encoding="utf-8")
    assert len(re.findall(r"name\s*=\s*['\"]vesper-backend['\"]", spec_text)) >= 2
    assert "contextuai-solo-backend" not in spec_text


def test_nsis_hooks_kill_sidecar_and_manage_firewall_rules():
    nsis_path = REPO_ROOT / "frontend" / "src-tauri" / "nsis-hooks.nsh"
    nsis_text = nsis_path.read_text(encoding="utf-8")

    preinstall = _extract_nsis_macro(nsis_text, "NSIS_HOOK_PREINSTALL")
    postinstall = _extract_nsis_macro(nsis_text, "NSIS_HOOK_POSTINSTALL")
    preuninstall = _extract_nsis_macro(nsis_text, "NSIS_HOOK_PREUNINSTALL")
    postuninstall = _extract_nsis_macro(nsis_text, "NSIS_HOOK_POSTUNINSTALL")

    for block in (preinstall, preuninstall):
        assert "taskkill /F /T /IM vesper-backend.exe" in block
        assert "taskkill /F /T /IM contextuai-solo-backend.exe" in block
        assert "taskkill /F /T /IM llama-server.exe" in block
        assert re.search(r"\bSleep\s+\d+", block), "Expected Sleep after taskkill to let handles close"

    delete_idx = postinstall.find('netsh advfirewall firewall delete rule name="Vesper Backend"')
    add_idx = postinstall.find(
        'netsh advfirewall firewall add rule name="Vesper Backend" dir=out action=allow program="$INSTDIR\\sidecar\\vesper-backend.exe"'
    )
    assert delete_idx != -1, "POSTINSTALL must delete stale 'Vesper Backend' firewall rule"
    assert add_idx != -1, "POSTINSTALL must add 'Vesper Backend' firewall rule for vesper-backend.exe"
    assert delete_idx < add_idx, "Stale firewall rule must be deleted before adding the updated rule"
    assert 'program="$INSTDIR\\Vesper.exe"' in postinstall

    assert 'netsh advfirewall firewall delete rule name="Vesper"' in postuninstall
    assert 'netsh advfirewall firewall delete rule name="Vesper Backend"' in postuninstall


def test_rust_sidecar_uses_vesper_backend_job_object_and_unconditional_stop():
    sidecar_path = REPO_ROOT / "frontend" / "src-tauri" / "src" / "sidecar.rs"
    sidecar_text = sidecar_path.read_text(encoding="utf-8")

    assert '"vesper-backend.exe"' in sidecar_text
    assert '"vesper-backend"' in sidecar_text
    assert "contextuai-solo-backend" not in sidecar_text

    # Windows Job Object binding with kill-on-close
    assert "JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE" in sidecar_text
    assert "0x0000_2000" in sidecar_text
    assert "CreateJobObjectW" in sidecar_text
    assert "SetInformationJobObject" in sidecar_text
    assert "AssignProcessToJobObject" in sidecar_text
    assert "win_job::assign_process(&child)" in sidecar_text

    # stop_sidecar must not skip SIDECAR_CHILD cleanup when SIDECAR_RUNNING is false
    stop_fn = _extract_rust_fn(sidecar_text, "stop_sidecar")
    lock_idx = stop_fn.find("SIDECAR_CHILD.lock()")
    assert lock_idx != -1, "stop_sidecar must lock SIDECAR_CHILD"
    assert "SIDECAR_RUNNING.load" not in stop_fn[:lock_idx], (
        "stop_sidecar must not return early on !SIDECAR_RUNNING before checking SIDECAR_CHILD"
    )
    assert "guard.take()" in stop_fn

    # Startup timeout must clean up the spawned sidecar
    start_fn = _extract_rust_fn(sidecar_text, "start_sidecar")
    assert "stop_sidecar();" in start_fn


def test_tray_quit_stops_sidecar():
    tray_path = REPO_ROOT / "frontend" / "src-tauri" / "src" / "tray.rs"
    tray_text = tray_path.read_text(encoding="utf-8")

    quit_match = re.search(
        r'"quit"\s*=>\s*\{(.*?)\}',
        tray_text,
        flags=re.DOTALL,
    )
    assert quit_match is not None, 'Missing "quit" handler in tray.rs'
    quit_body = quit_match.group(1)
    stop_idx = quit_body.find("stop_sidecar()")
    exit_idx = quit_body.find("app.exit(0)")
    assert stop_idx != -1, 'Tray "quit" handler must call stop_sidecar()'
    assert exit_idx != -1, 'Tray "quit" handler must call app.exit(0)'
    assert stop_idx < exit_idx, "stop_sidecar() must run before app.exit(0)"


def test_workflows_and_build_script_reference_vesper_backend():
    release_yml = (REPO_ROOT / ".github" / "workflows" / "release.yml").read_text(encoding="utf-8")
    assert "vesper-backend.spec" in release_yml
    assert "vesper-backend.exe" in release_yml
    assert "contextuai-solo-backend" not in release_yml

    dmg_yml = (REPO_ROOT / ".github" / "workflows" / "macos-test-dmg.yml").read_text(encoding="utf-8")
    assert "backend/vesper-backend.spec" in dmg_yml
    assert "pyinstaller vesper-backend.spec" in dmg_yml
    assert "--binary frontend/src-tauri/sidecar/vesper-backend" in dmg_yml
    assert "Resources/sidecar/vesper-backend" in dmg_yml
    # Only allow the negative check ensuring legacy binary is not bundled
    for line in dmg_yml.splitlines():
        if "contextuai-solo-backend" in line:
            assert "test ! -e" in line, f"Unexpected active legacy sidecar reference in macos-test-dmg.yml: {line}"

    build_ps1 = (REPO_ROOT / "build.ps1").read_text(encoding="utf-8")
    assert "vesper-backend.spec" in build_ps1
    assert '$exe = "$sidecar\\vesper-backend.exe"' in build_ps1
    # Only allow cleanup of stale legacy exe in build.ps1
    for line in build_ps1.splitlines():
        if "contextuai-solo-backend" in line:
            assert "Remove-Item" in line, f"Unexpected active legacy sidecar reference in build.ps1: {line}"
