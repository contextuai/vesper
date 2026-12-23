"""
Tests for enterprise Code Agent policy fields, precedence (env > admin > user),
locking rules, user-settings write enforcement, and EnterprisePolicyUpdateRequest.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from routers import enterprise as enterprise_router
from routers.enterprise import EnterprisePolicyUpdateRequest
from services import enterprise_policy as ep


CODE_POLICY_FIELDS = (
    "allow_code_agent",
    "code_agent_allowed_roots",
    "code_agent_allow_shell",
    "require_code_approval",
    "opencode_binary_path",
)


@pytest.fixture(autouse=True)
def _isolate_code_policy_env(tmp_path: Path, monkeypatch):
    for var in (
        "VESPER_AIRPLANE_LOCK_ENFORCED",
        "VESPER_CATALOG_URL",
        "CATALOG_JSON_URL",
        "VESPER_CATALOG_EXCLUSIVE",
        "VESPER_REQUIRE_SHA256",
        "VESPER_ALLOW_AUTOMATIONS",
        "VESPER_ALLOW_CODE_AGENT",
        "VESPER_CODE_AGENT_ALLOWED_ROOTS",
        "VESPER_CODE_AGENT_ALLOW_SHELL",
        "VESPER_REQUIRE_CODE_APPROVAL",
        "VESPER_OPENCODE_BINARY_PATH",
        "VESPER_POLICY_FILE",
        "VESPER_ENTERPRISE_SETTINGS_PATH",
        "VESPER_AUDIT_DB_PATH",
    ):
        monkeypatch.delenv(var, raising=False)

    monkeypatch.setenv("VESPER_POLICY_FILE", str(tmp_path / "missing_policy.json"))
    monkeypatch.setenv(
        "VESPER_ENTERPRISE_SETTINGS_PATH",
        str(tmp_path / "user_enterprise_settings.json"),
    )
    monkeypatch.setenv("VESPER_AUDIT_DB_PATH", str(tmp_path / "audit.db"))
    yield


def test_code_policy_defaults():
    policy = ep.get_enterprise_policy()
    assert policy["policy_source"] == "default"
    assert policy["allow_code_agent"] is True
    assert policy["code_agent_allowed_roots"] is None
    assert policy["code_agent_allow_shell"] is True
    assert policy["require_code_approval"] is True
    assert policy["opencode_binary_path"] is None
    assert policy["locked_fields"] == []
    assert ep.is_code_agent_allowed() is True

    subset = ep.get_code_agent_policy()
    assert subset["policy_source"] == "default"
    assert subset["locked_fields"] == []


def test_env_precedence_and_roots_parsing_json_and_csv(tmp_path: Path, monkeypatch):
    # Seed lower-precedence user and admin files.
    user_path = tmp_path / "user_enterprise_settings.json"
    user_path.write_text(
        json.dumps({
            "allow_code_agent": True,
            "code_agent_allowed_roots": ["/user/repo"],
            "code_agent_allow_shell": True,
            "require_code_approval": True,
        }),
        encoding="utf-8",
    )
    admin_path = tmp_path / "policy.json"
    admin_path.write_text(
        json.dumps({
            "allow_code_agent": True,
            "code_agent_allowed_roots": ["/admin/repo"],
            "code_agent_allow_shell": True,
            "require_code_approval": False,
            "opencode_binary_path": "/opt/admin/opencode",
        }),
        encoding="utf-8",
    )
    monkeypatch.setenv("VESPER_POLICY_FILE", str(admin_path))

    # Override all 5 via env (JSON array format for allowed roots).
    monkeypatch.setenv("VESPER_ALLOW_CODE_AGENT", "false")
    monkeypatch.setenv("VESPER_CODE_AGENT_ALLOWED_ROOTS", '["/repo/a", "/repo/b"]')
    monkeypatch.setenv("VESPER_CODE_AGENT_ALLOW_SHELL", "0")
    monkeypatch.setenv("VESPER_REQUIRE_CODE_APPROVAL", "true")
    monkeypatch.setenv("VESPER_OPENCODE_BINARY_PATH", "/usr/local/bin/opencode")

    policy_json = ep.get_enterprise_policy()
    assert policy_json["policy_source"] == "env"
    assert policy_json["allow_code_agent"] is False
    assert policy_json["code_agent_allowed_roots"] == ["/repo/a", "/repo/b"]
    assert policy_json["code_agent_allow_shell"] is False
    assert policy_json["require_code_approval"] is True
    assert policy_json["opencode_binary_path"] == "/usr/local/bin/opencode"
    assert ep.is_code_agent_allowed() is False
    for field in CODE_POLICY_FIELDS:
        assert field in policy_json["locked_fields"]

    # Comma-separated format for VESPER_CODE_AGENT_ALLOWED_ROOTS.
    monkeypatch.setenv("VESPER_CODE_AGENT_ALLOWED_ROOTS", "/repo/x, /repo/y , /repo/z")
    policy_csv = ep.get_enterprise_policy()
    assert policy_csv["code_agent_allowed_roots"] == ["/repo/x", "/repo/y", "/repo/z"]


def test_admin_policy_json_locks_all_five_code_fields(tmp_path: Path, monkeypatch):
    admin_path = tmp_path / "policy.json"
    admin_path.write_text(
        json.dumps({
            "allow_code_agent": False,
            "code_agent_allowed_roots": ["/corp/src", "/corp/tools"],
            "code_agent_allow_shell": False,
            "require_code_approval": True,
            "opencode_binary_path": "/opt/corp/opencode",
        }),
        encoding="utf-8",
    )
    monkeypatch.setenv("VESPER_POLICY_FILE", str(admin_path))

    policy = ep.get_enterprise_policy()
    assert policy["policy_source"] == "admin_policy"
    assert policy["allow_code_agent"] is False
    assert policy["code_agent_allowed_roots"] == ["/corp/src", "/corp/tools"]
    assert policy["code_agent_allow_shell"] is False
    assert policy["require_code_approval"] is True
    assert policy["opencode_binary_path"] == "/opt/corp/opencode"
    for field in CODE_POLICY_FIELDS:
        assert field in policy["locked_fields"]

    subset = ep.get_code_agent_policy()
    assert set(subset["locked_fields"]) == set(CODE_POLICY_FIELDS)


def test_save_user_enterprise_settings_writable_locked_and_admin_only(
    tmp_path: Path, monkeypatch
):
    # 1. With no locks, the 4 writable fields succeed.
    updated = ep.save_user_enterprise_settings({
        "allow_code_agent": False,
        "code_agent_allowed_roots": ["/dev/repos"],
        "code_agent_allow_shell": False,
        "require_code_approval": False,
    })
    assert updated["policy_source"] == "user_settings"
    assert updated["allow_code_agent"] is False
    assert updated["code_agent_allowed_roots"] == ["/dev/repos"]
    assert updated["code_agent_allow_shell"] is False
    assert updated["require_code_approval"] is False

    # 2. opencode_binary_path is ALWAYS admin/env-only even when unlocked.
    with pytest.raises(PermissionError, match="opencode_binary_path"):
        ep.save_user_enterprise_settings({"opencode_binary_path": "/tmp/evil-opencode"})

    # 3. Admin policy locks specified fields against modification.
    admin_path = tmp_path / "policy.json"
    admin_path.write_text(
        json.dumps({
            "allow_code_agent": True,
            "code_agent_allowed_roots": ["/corp/allowed"],
            "code_agent_allow_shell": False,
            "require_code_approval": True,
        }),
        encoding="utf-8",
    )
    monkeypatch.setenv("VESPER_POLICY_FILE", str(admin_path))

    for bad_patch in (
        {"allow_code_agent": False},
        {"code_agent_allowed_roots": ["/somewhere/else"]},
        {"code_agent_allow_shell": True},
        {"require_code_approval": False},
        {"opencode_binary_path": "/usr/bin/opencode"},
    ):
        with pytest.raises(PermissionError):
            ep.save_user_enterprise_settings(bad_patch)

    # 4. Invalid types raise ValueError.
    with pytest.raises(ValueError):
        ep.save_user_enterprise_settings({"allow_code_agent": "maybe"})
    with pytest.raises(ValueError):
        ep.save_user_enterprise_settings({"code_agent_allowed_roots": "[invalid json"})


def test_enterprise_policy_update_request_and_router_accept_all_five_fields():
    req = EnterprisePolicyUpdateRequest(
        allow_code_agent=False,
        code_agent_allowed_roots=["/repo/one", "/repo/two"],
        code_agent_allow_shell=False,
        require_code_approval=True,
        opencode_binary_path="/opt/bin/opencode",
    )
    dumped = req.model_dump(exclude_unset=True)
    assert dumped == {
        "allow_code_agent": False,
        "code_agent_allowed_roots": ["/repo/one", "/repo/two"],
        "code_agent_allow_shell": False,
        "require_code_approval": True,
        "opencode_binary_path": "/opt/bin/opencode",
    }

    mini_app = FastAPI()
    mini_app.include_router(enterprise_router.router)
    client = TestClient(mini_app)

    r_ok = client.put(
        "/api/v1/enterprise/policy",
        json={
            "allow_code_agent": True,
            "code_agent_allowed_roots": ["/repo/one"],
            "code_agent_allow_shell": False,
            "require_code_approval": True,
        },
    )
    assert r_ok.status_code == 200
    assert r_ok.json()["code_agent_allowed_roots"] == ["/repo/one"]
    assert r_ok.json()["code_agent_allow_shell"] is False

    r_bin = client.put(
        "/api/v1/enterprise/policy",
        json={"opencode_binary_path": "/opt/bin/opencode"},
    )
    assert r_bin.status_code == 403
