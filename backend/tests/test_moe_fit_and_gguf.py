"""Tests for Phase 1 MoE GGUF Inspection, Fit Engine & llama-server Speedups (SPEC-35)."""

from __future__ import annotations

import struct
import subprocess
from pathlib import Path
from typing import Any, Dict, List
from unittest.mock import MagicMock, patch

import pytest

from services.gguf_inspector import inspect_gguf_bytes
from services.llama_runtime_manager import LlamaRuntimeManager
from services.model_fit_engine import classify_model_fit
from services.runtime_base import (
    InferenceRuntime,
    ModelProfile,
    RuntimeLaunchConfig,
)


def _pack_str(s: str) -> bytes:
    raw = s.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def _build_synthetic_gguf_kv(
    kv_pairs: List[tuple[str, int, Any]],
    version: int = 3,
    tensor_count: int = 120,
    tensor_names: List[str] | None = None,
) -> bytes:
    """Build a synthetic GGUF v2/v3 header with KV pairs and optional tensor info entries."""
    names = list(tensor_names or [])
    effective_tensor_count = len(names) if names else tensor_count
    buf = bytearray()
    buf.extend(b"GGUF")
    buf.extend(struct.pack("<I", version))
    if version == 1:
        buf.extend(struct.pack("<II", effective_tensor_count, len(kv_pairs)))
    else:
        buf.extend(struct.pack("<QQ", effective_tensor_count, len(kv_pairs)))

    for key, vtype, val in kv_pairs:
        buf.extend(_pack_str(key))
        buf.extend(struct.pack("<I", vtype))
        if vtype == 4:  # UINT32
            buf.extend(struct.pack("<I", int(val)))
        elif vtype == 8:  # STRING
            buf.extend(_pack_str(str(val)))
        elif vtype == 9:  # ARRAY(elem_type, values)
            elem_type, items = val
            buf.extend(struct.pack("<IQ", int(elem_type), len(items)))
            for item in items:
                if elem_type == 4:
                    buf.extend(struct.pack("<I", int(item)))
                elif elem_type == 8:
                    buf.extend(_pack_str(str(item)))
                else:
                    raise ValueError(f"Unsupported test GGUF array elem_type: {elem_type}")
        else:
            raise ValueError(f"Unsupported test GGUF vtype: {vtype}")

    for tname in names:
        buf.extend(_pack_str(tname))
        buf.extend(struct.pack("<I", 2))  # n_dims
        buf.extend(struct.pack("<QQ", 128, 1024))  # dims
        buf.extend(struct.pack("<IQ", 0, 0))  # ggml_type, offset
    return bytes(buf)


# ---------------------------------------------------------------------------
# 1. GGUF MoE Header Inspection
# ---------------------------------------------------------------------------


def test_gguf_inspector_extracts_moe_metadata():
    raw = _build_synthetic_gguf_kv(
        [
            ("general.architecture", 8, "qwen3moe"),
            ("general.name", 8, "Qwen3-30B-A3B"),
            ("general.file_type", 4, 15),
            ("qwen3moe.context_length", 4, 40960),
            ("qwen3moe.block_count", 4, 48),
            ("qwen3moe.expert_count", 4, 128),
            ("qwen3moe.expert_used_count", 4, 8),
        ]
    )
    meta = inspect_gguf_bytes(raw, filename="Qwen3-30B-A3B-Q4_K_M.gguf")
    assert meta["valid"] is True
    assert meta["architecture"] == "qwen3moe"
    assert meta["context_length"] == 40960
    assert meta["block_count"] == 48
    assert meta["expert_count"] == 128
    assert meta["expert_used_count"] == 8
    assert meta["is_moe"] is True
    assert meta["active_param_ratio"] == round(min(1.0, (8 / 128) + 0.08), 3)

    profile = ModelProfile.from_gguf_info(
        model_id="qwen3-30b-a3b",
        model_path="/tmp/Qwen3-30B-A3B-Q4_K_M.gguf",
        info=meta,
        size_gb=17.0,
    )
    assert profile.block_count == 48
    assert profile.expert_count == 128
    assert profile.expert_used_count == 8
    assert profile.is_moe is True


def test_gguf_inspector_wildcard_fallback_and_dense_defaults():
    # Wildcard fallback when architecture prefix differs from tensor KV prefix
    wildcard_raw = _build_synthetic_gguf_kv(
        [
            ("general.architecture", 8, "custom"),
            ("other.block_count", 4, 32),
            ("other.expert_count", 4, 8),
            ("other.expert_used_count", 4, 2),
        ]
    )
    meta = inspect_gguf_bytes(wildcard_raw)
    assert meta["block_count"] == 32
    assert meta["expert_count"] == 8
    assert meta["expert_used_count"] == 2
    assert meta["is_moe"] is True
    assert meta["active_param_ratio"] == 0.33

    # Dense model: expert_count omitted or <= 1
    dense_raw = _build_synthetic_gguf_kv(
        [
            ("general.architecture", 8, "llama"),
            ("llama.block_count", 4, 32),
            ("llama.context_length", 4, 8192),
        ]
    )
    dense = inspect_gguf_bytes(dense_raw)
    assert dense["block_count"] == 32
    assert dense["expert_count"] == 0
    assert dense["expert_used_count"] == 0
    assert dense["is_moe"] is False
    assert dense["active_param_ratio"] == 1.0


def test_gguf_inspector_clamps_active_param_ratio():
    raw = _build_synthetic_gguf_kv(
        [
            ("general.architecture", 8, "mixtral"),
            ("mixtral.block_count", 4, 32),
            ("mixtral.expert_count", 4, 4),
            ("mixtral.expert_used_count", 4, 4),
        ]
    )
    meta = inspect_gguf_bytes(raw)
    assert meta["is_moe"] is True
    assert meta["active_param_ratio"] == 1.0

    # Filename fallback recognizes MXFP4 / NVFP4 / FP8 quant tags
    mxfp4_meta = inspect_gguf_bytes(raw, filename="gpt-oss-20b-MXFP4.gguf")
    assert mxfp4_meta["quantization"] == "MXFP4"


# ---------------------------------------------------------------------------
# 2. Fit Engine: Dense vs MoE & Offload Plans
# ---------------------------------------------------------------------------


def test_fit_engine_dense_offload_plans():
    dense_14b = {
        "id": "qwen2.5-14b",
        "name": "Qwen 2.5 14B",
        "parameter_size": "14B",
        "parameter_count": 14.0,
        "size_gb": 9.0,
        "block_count": 48,
        "context_window": 32768,
    }
    # Fits completely in 16GB GPU
    fit_full = classify_model_fit(
        dense_14b,
        {"total_ram_gb": 32.0, "gpu_vram_gb": 16.0, "has_gpu": True, "estimated_bandwidth_gbs": 450.0},
    )
    assert fit_full["verdict"] == "fits_gpu"
    assert fit_full["offload_plan"] == {
        "is_moe": False,
        "active_gb": 9.0,
        "mode": "full_gpu",
        "recommended_gpu_layers": -1,
        "recommended_cpu_moe": False,
        "recommended_moe_cache_mib": None,
        "recommended_moe_cache_cpu_share": None,
    }

    # Partial GPU offload on 8GB GPU + 32GB RAM
    fit_partial = classify_model_fit(
        dense_14b,
        {"total_ram_gb": 32.0, "gpu_vram_gb": 8.0, "has_gpu": True},
    )
    assert fit_partial["verdict"] == "partial_offload"
    assert fit_partial["offload_plan"]["mode"] == "partial_gpu"
    assert fit_partial["offload_plan"]["is_moe"] is False
    assert 1 <= fit_partial["offload_plan"]["recommended_gpu_layers"] < 48
    assert fit_partial["offload_plan"]["recommended_cpu_moe"] is False

    # CPU-only
    fit_cpu = classify_model_fit(
        dense_14b,
        {"total_ram_gb": 32.0, "gpu_vram_gb": 0.0, "has_gpu": False},
    )
    assert fit_cpu["verdict"] == "partial_offload"
    assert fit_cpu["offload_plan"]["mode"] == "cpu"
    assert fit_cpu["offload_plan"]["recommended_gpu_layers"] == 0

    # Won't fit on 8GB RAM
    fit_wont = classify_model_fit(
        dense_14b,
        {"total_ram_gb": 8.0, "gpu_vram_gb": 0.0, "has_gpu": False},
    )
    assert fit_wont["verdict"] == "wont_fit"
    assert fit_wont["offload_plan"]["mode"] == "cpu"
    assert fit_wont["offload_plan"]["recommended_gpu_layers"] == 0


def test_fit_engine_moe_detection_and_hybrid_cache():
    moe_30b = {
        "id": "qwen3-30b-a3b",
        "name": "Qwen 3 30B-A3B",
        "parameter_size": "30B-A3B",
        "parameter_count": 30.0,
        "size_gb": 17.0,
        "ram_required_gb": 20.0,
        "block_count": 48,
        "context_window": 32768,
    }
    dense_equivalent = {
        "id": "dense-30b",
        "name": "Dense 30B",
        "parameter_size": "30B",
        "parameter_count": 30.0,
        "size_gb": 17.0,
        "ram_required_gb": 20.0,
        "block_count": 48,
        "context_window": 32768,
    }

    rtx_8gb_32ram = {
        "total_ram_gb": 32.0,
        "gpu_vram_gb": 8.0,
        "has_gpu": True,
        "unified_memory": False,
    }
    fit_moe = classify_model_fit(moe_30b, rtx_8gb_32ram)
    fit_dense = classify_model_fit(dense_equivalent, rtx_8gb_32ram)

    assert fit_moe["verdict"] == "partial_offload"
    assert fit_moe["badge_label"].startswith("MoE Hybrid Cache (")
    assert fit_moe["estimated_tps"] > fit_dense["estimated_tps"]

    plan = fit_moe["offload_plan"]
    assert plan["is_moe"] is True
    assert plan["mode"] == "moe_hybrid_cache"
    assert plan["active_gb"] == round(17.0 * 0.12, 2)
    assert plan["recommended_gpu_layers"] == -1
    assert plan["recommended_cpu_moe"] is True
    assert plan["recommended_moe_cache_mib"] == int(round((8.0 - 2.0) * 0.65 * 1024))
    assert plan["recommended_moe_cache_cpu_share"] == 0.35

    # Unified memory should NOT set recommended_moe_cache_cpu_share
    mac_oversized = {
        "total_ram_gb": 32.0,
        "gpu_vram_gb": 8.0,
        "has_gpu": True,
        "unified_memory": True,
    }
    fit_mac = classify_model_fit(moe_30b, mac_oversized)
    assert fit_mac["offload_plan"]["recommended_cpu_moe"] is True
    assert fit_mac["offload_plan"]["recommended_moe_cache_cpu_share"] is None

    # 4GB GPU (< 6GB): cpu_moe enabled, moe_cache_mib is None
    gpu_4gb = {
        "total_ram_gb": 32.0,
        "gpu_vram_gb": 4.0,
        "has_gpu": True,
        "unified_memory": False,
    }
    fit_4gb = classify_model_fit(moe_30b, gpu_4gb)
    assert fit_4gb["offload_plan"]["recommended_cpu_moe"] is True
    assert fit_4gb["offload_plan"]["recommended_moe_cache_mib"] is None
    assert fit_4gb["offload_plan"]["recommended_moe_cache_cpu_share"] == 0.35

    # Pattern variants: 125B-A6B & expert_count metadata
    moe_125b = {
        "name": "Big MoE",
        "parameter_size": "125B-A6B",
        "size_gb": 60.0,
        "ram_required_gb": 68.0,
    }
    fit_125b = classify_model_fit(
        moe_125b,
        {"total_ram_gb": 128.0, "gpu_vram_gb": 24.0, "has_gpu": True, "estimated_bandwidth_gbs": 900.0},
    )
    assert fit_125b["offload_plan"]["is_moe"] is True
    assert fit_125b["offload_plan"]["active_gb"] == round(60.0 * 0.12, 2)

    # Full GPU MoE (e.g. 24GB+ VRAM / unified memory) keeps active_gb scaled and boosts estimated_tps
    fit_full_moe = classify_model_fit(
        moe_30b,
        {"total_ram_gb": 36.0, "gpu_vram_gb": 24.0, "has_gpu": True, "unified_memory": True, "estimated_bandwidth_gbs": 400.0},
    )
    assert fit_full_moe["verdict"] == "fits_gpu"
    assert fit_full_moe["offload_plan"]["mode"] == "full_gpu"
    assert fit_full_moe["offload_plan"]["is_moe"] is True
    assert fit_full_moe["estimated_tps"] > 30


# ---------------------------------------------------------------------------
# 3. LlamaRuntimeManager: InferenceRuntime, Probing & Speedup Flags
# ---------------------------------------------------------------------------


def test_llama_runtime_manager_contract_and_compatibility():
    mgr = LlamaRuntimeManager()
    assert isinstance(mgr, InferenceRuntime)
    assert mgr.runtime_id == "llama-server"
    assert mgr.display_name == "llama-server (llama.cpp)"
    assert mgr.license_name == "MIT"
    assert mgr.capabilities.supports_arbitrary_gguf is True
    assert mgr.capabilities.supports_moe_expert_cache is True
    assert mgr.capabilities.supports_slot_kv_cache is True

    status = mgr.get_runtime_status()
    assert status["runtime_id"] == "llama-server"
    assert status["display_name"] == "llama-server (llama.cpp)"
    assert status["license"] == "MIT"
    assert status["installable"] is True
    assert status["capabilities"]["supports_moe_expert_cache"] is True

    std_profile = ModelProfile(model_id="demo", model_path="/models/demo.gguf")
    compat_std = mgr.check_model_compatibility(std_profile)
    assert compat_std.compatible is True
    assert compat_std.recommended is True

    strata_profile = ModelProfile(
        model_id="demo-strata",
        model_path="/models/demo.gguf",
        strata_config_path="/models/strata-config.json",
    )
    compat_strata = mgr.check_model_compatibility(strata_profile)
    assert compat_strata.compatible is True
    assert compat_strata.recommended is False

    non_gguf = ModelProfile(model_id="bad", model_path="/models/weights.safetensors")
    compat_bad = mgr.check_model_compatibility(non_gguf)
    assert compat_bad.compatible is False
    assert compat_bad.recommended is False


def test_llama_probe_supported_flags_caches_and_handles_errors(tmp_path):
    mgr = LlamaRuntimeManager()
    bin_path = tmp_path / "llama-server"
    bin_path.write_bytes(b"binary")

    help_text = (
        "usage: llama-server [options]\n"
        "  -tb, --threads-batch N\n"
        "  -ub, --ubatch-size N\n"
        "  --cpu-moe\n"
        "  --moe-cache-mib N\n"
        "  --fit [on|off]\n"
    )
    ok_res = subprocess.CompletedProcess(args=[str(bin_path), "--help"], returncode=0, stdout=help_text, stderr="")

    with patch("subprocess.run", return_value=ok_res) as mock_run:
        flags1 = mgr._probe_supported_flags(bin_path)
        flags2 = mgr._probe_supported_flags(bin_path)

    assert mock_run.call_count == 1
    assert "--threads-batch" in flags1
    assert "--ubatch-size" in flags1
    assert "--cpu-moe" in flags1
    assert "--moe-cache-mib" in flags1
    assert "--fit" in flags1
    assert flags1 == flags2

    # Non-zero exit or timeout returns empty set
    err_bin = tmp_path / "broken-llama-server"
    err_bin.write_bytes(b"broken")
    bad_res = subprocess.CompletedProcess(args=[str(err_bin), "--help"], returncode=1, stdout="", stderr="err")
    with patch("subprocess.run", return_value=bad_res):
        assert mgr._probe_supported_flags(err_bin) == set()

    timeout_bin = tmp_path / "slow-llama-server"
    timeout_bin.write_bytes(b"slow")
    with patch("subprocess.run", side_effect=subprocess.TimeoutExpired(cmd="llama-server", timeout=2)):
        assert mgr._probe_supported_flags(timeout_bin) == set()


@pytest.mark.asyncio
async def test_llama_start_applies_parallel_and_probed_speedup_flags(tmp_path, monkeypatch):
    bin_path = tmp_path / "llama-server"
    bin_path.write_bytes(b"fake-bin")
    model_path = tmp_path / "qwen3-30b-a3b.gguf"
    model_path.write_bytes(b"GGUF\x03\x00\x00\x00")

    monkeypatch.setenv("VESPER_LLAMA_SERVER_BIN", str(bin_path))
    monkeypatch.delenv("VESPER_LLAMA_PARALLEL", raising=False)

    captured_cmds: List[List[str]] = []

    class _FakeProc:
        def __init__(self):
            self.stderr = None

        def poll(self):
            return None

        def terminate(self):
            pass

        def wait(self, timeout=None):
            return 0

    def _fake_popen(cmd, **kwargs):
        captured_cmds.append(list(cmd))
        return _FakeProc()

    class _OkHealthResp:
        status_code = 200

        def json(self):
            return {"status": "ok"}

    class _FakeAsyncClient:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            pass

        async def get(self, url):
            return _OkHealthResp()

    help_full = (
        "--threads-batch --ubatch-size --cpu-moe --n-cpu-moe "
        "--moe-cache-mib --moe-cache-cpu-share --fit --slot-save-path"
    )
    ok_help = subprocess.CompletedProcess(args=[], returncode=0, stdout=help_full, stderr="")

    mgr = LlamaRuntimeManager()
    with patch("subprocess.run", return_value=ok_help), patch(
        "subprocess.Popen", side_effect=_fake_popen
    ), patch("httpx.AsyncClient", _FakeAsyncClient):
        cfg = RuntimeLaunchConfig(
            model_path=str(model_path),
            model_id="qwen3-30b-a3b",
            n_ctx=16384,
            n_batch=512,
            n_ubatch=256,
            n_threads=8,
            n_threads_batch=16,
            n_gpu_layers=-1,
            parallel=1,
            flash_attn=True,
            cpu_moe=True,
            n_cpu_moe=12,
            moe_cache_mib=3994,
            moe_cache_cpu_share=0.35,
            use_fit=True,
            slot_save_path=str(tmp_path / "slots"),
        )
        url = await mgr.start_with_config(cfg)
        assert url.startswith("http://127.0.0.1:")
        await mgr.stop()

    assert len(captured_cmds) == 1
    cmd = captured_cmds[0]
    assert cmd[cmd.index("--parallel") + 1] == "1"
    assert cmd[cmd.index("--threads-batch") + 1] == "16"
    assert cmd[cmd.index("--ubatch-size") + 1] == "256"
    assert "--cpu-moe" in cmd
    assert cmd[cmd.index("--n-cpu-moe") + 1] == "12"
    assert cmd[cmd.index("--moe-cache-mib") + 1] == "3994"
    assert cmd[cmd.index("--moe-cache-cpu-share") + 1] == "0.35"
    assert cmd[cmd.index("--fit") + 1] == "on"
    assert cmd[cmd.index("--slot-save-path") + 1] == str(tmp_path / "slots")

    # Verify unsupported flags are omitted cleanly when binary --help doesn't advertise them
    captured_cmds.clear()
    mgr_limited = LlamaRuntimeManager()
    limited_help = subprocess.CompletedProcess(args=[], returncode=0, stdout="--threads-batch", stderr="")
    with patch("subprocess.run", return_value=limited_help), patch(
        "subprocess.Popen", side_effect=_fake_popen
    ), patch("httpx.AsyncClient", _FakeAsyncClient):
        await mgr_limited.start(
            model_path=str(model_path),
            n_ctx=8192,
            n_batch=512,
            n_threads=4,
            n_gpu_layers=-1,
            n_threads_batch=8,
            n_ubatch=256,
            cpu_moe=True,
            moe_cache_mib=2048,
            use_fit=True,
            slot_save_path=str(tmp_path / "slots"),
        )
        await mgr_limited.stop()

    cmd2 = captured_cmds[0]
    assert cmd2[cmd2.index("--parallel") + 1] == "1"
    assert "--threads-batch" in cmd2
    assert "--ubatch-size" not in cmd2
    assert "--cpu-moe" not in cmd2
    assert "--moe-cache-mib" not in cmd2
    assert "--fit" not in cmd2
    assert "--slot-save-path" not in cmd2


def test_fit_engine_respects_available_ram_for_context_budget():
    small_1_7b = {
        "id": "qwen3-1.7b",
        "name": "Qwen 3 1.7B",
        "parameter_size": "1.7B",
        "parameter_count": 1.7,
        "size_gb": 1.03,
        "context_window": 40960,
    }
    med_3b = {
        "id": "gemma4-e2b",
        "name": "Gemma 4 E2B",
        "parameter_size": "E2B (2B active)",
        "parameter_count": 5.1,
        "size_gb": 3.0,
        "context_window": 131072,
    }
    # 14.9 GB total RAM but only 6.9 GB currently free -> caps context safely
    constrained_hw = {
        "total_ram_gb": 14.9,
        "available_ram_gb": 6.9,
        "has_gpu": False,
        "gpu_vram_gb": 0.0,
    }
    fit_1_7b = classify_model_fit(small_1_7b, constrained_hw)
    assert fit_1_7b["verdict"] == "partial_offload"
    assert fit_1_7b["recommended_n_ctx"] == 16384
    assert "available RAM" in fit_1_7b["reason"]

    fit_3b = classify_model_fit(med_3b, constrained_hw)
    assert fit_3b["recommended_n_ctx"] == 8192
    assert "available RAM" in fit_3b["reason"]


# ---------------------------------------------------------------------------
# 4. Qwen4-35B-A3B (qwen4exp) MTP, Lazy PLE Split Shards & draft-mtp Support
# ---------------------------------------------------------------------------


def _write_sparse_gguf(path: Path, header: bytes, size_gb: float) -> None:
    target_bytes = int(round(size_gb * (1024 ** 3)))
    with open(path, "wb") as fh:
        fh.write(header)
        if target_bytes > len(header):
            fh.seek(target_bytes - 1)
            fh.write(b"\x00")


def test_gguf_split_lazy_ple_and_mtp_extraction(tmp_path):
    from services.gguf_inspector import inspect_gguf_file

    shard1_hdr = _build_synthetic_gguf_kv(
        [
            ("general.architecture", 8, "qwen4exp"),
            ("general.name", 8, "Qwen4-35B-A3B"),
            ("general.file_type", 4, 15),
            ("qwen4exp.context_length", 4, 1048576),
            ("qwen4exp.block_count", 4, 41),
            ("qwen4exp.expert_count", 4, 256),
            ("qwen4exp.expert_used_count", 4, 8),
            ("qwen4exp.nextn_predict_layers", 4, 1),
            ("qwen4exp.embedding_length_per_layer_input", 4, 128),
            ("qwen4exp.ple.layers", 9, (4, [1])),
            ("split.no", 4, 0),
            ("split.count", 4, 2),
        ],
        tensor_count=911,
    )
    shard2_ple_hdr = _build_synthetic_gguf_kv(
        [
            ("split.no", 4, 1),
            ("split.count", 4, 2),
        ],
        tensor_names=["per_layer_token_embd.weight"],
    )

    s1 = tmp_path / "Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"
    s2 = tmp_path / "Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf"
    _write_sparse_gguf(s1, shard1_hdr, 23.021)
    _write_sparse_gguf(s2, shard2_ple_hdr, 10.729)

    info = inspect_gguf_file(s1)
    assert info["architecture"] == "qwen4exp"
    assert info["has_mtp"] is True
    assert info["nextn_predict_layers"] == 1
    assert info["shard_count"] == 2
    assert info["has_lazy_ple"] is True
    assert info["total_size_gb"] == pytest.approx(33.75, abs=0.05)
    assert info["resident_size_gb"] == pytest.approx(23.021, abs=0.05)
    assert info["lazy_ple_gb"] == pytest.approx(10.729, abs=0.05)

    profile = ModelProfile.from_gguf_info(
        model_id="qwen4-35b-a3b-ud-q4-k-xl",
        model_path=str(s1),
        info=info,
    )
    assert profile.architecture == "qwen4exp"
    assert profile.has_mtp is True
    assert profile.nextn_predict_layers == 1
    assert profile.has_lazy_ple is True
    assert profile.resident_size_gb == pytest.approx(23.021, abs=0.05)
    assert profile.lazy_ple_gb == pytest.approx(10.729, abs=0.05)

    # Regular non-PLE split GGUF sums all shards into resident_size_gb
    reg_dir = tmp_path / "regular_split"
    reg_dir.mkdir()
    reg_s1_hdr = _build_synthetic_gguf_kv(
        [
            ("general.architecture", 8, "qwen2"),
            ("qwen2.context_length", 4, 32768),
            ("qwen2.block_count", 4, 64),
            ("split.no", 4, 0),
            ("split.count", 4, 2),
        ],
        tensor_count=200,
    )
    reg_s2_hdr = _build_synthetic_gguf_kv(
        [("split.no", 4, 1), ("split.count", 4, 2)],
        tensor_names=["blk.32.attn_q.weight"],
    )
    r1 = reg_dir / "Qwen2.5-32B-Q4_K_M-00001-of-00002.gguf"
    r2 = reg_dir / "Qwen2.5-32B-Q4_K_M-00002-of-00002.gguf"
    _write_sparse_gguf(r1, reg_s1_hdr, 10.0)
    _write_sparse_gguf(r2, reg_s2_hdr, 9.5)

    reg_info = inspect_gguf_file(r1)
    assert reg_info["shard_count"] == 2
    assert reg_info["has_lazy_ple"] is False
    assert reg_info["lazy_ple_gb"] == 0.0
    assert reg_info["resident_size_gb"] == pytest.approx(19.5, abs=0.05)


def test_fit_engine_and_dynamic_n_ctx_qwen4_lazy_ple_m4_pro(tmp_path, monkeypatch):
    import services.local_model_service as lms

    m4_pro_48gb = {
        "total_ram_gb": 48.0,
        "available_ram_gb": 36.0,
        "gpu_vram_gb": 36.0,
        "has_gpu": True,
        "unified_memory": True,
        "apple_unified_memory": True,
        "estimated_bandwidth_gbs": 273.0,
    }

    # Control: combined 33.75 GB without lazy PLE misclassifies as partial_offload
    combined_no_ple = classify_model_fit(
        {
            "id": "qwen4-35b-a3b-ud-q4-k-xl",
            "name": "Qwen4-35B-A3B-UD-Q4_K_XL",
            "size_gb": 33.75,
            "context_window": 1048576,
            "is_moe": True,
            "expert_count": 256,
            "expert_used_count": 8,
            "block_count": 41,
        },
        m4_pro_48gb,
    )
    assert combined_no_ple["verdict"] == "partial_offload"

    # With lazy PLE awareness: scores fits_gpu (~54 tok/s) and 65,536 context
    ple_fit = classify_model_fit(
        {
            "id": "qwen4-35b-a3b-ud-q4-k-xl",
            "name": "Qwen4-35B-A3B-UD-Q4_K_XL",
            "architecture": "qwen4exp",
            "size_gb": 33.75,
            "resident_size_gb": 23.021,
            "lazy_ple_gb": 10.729,
            "has_lazy_ple": True,
            "ram_required_gb": 42.2,
            "context_window": 1048576,
            "is_moe": True,
            "expert_count": 256,
            "expert_used_count": 8,
            "block_count": 41,
        },
        m4_pro_48gb,
    )
    assert ple_fit["verdict"] == "fits_gpu"
    assert ple_fit["has_lazy_ple"] is True
    assert ple_fit["resident_size_gb"] == pytest.approx(23.02, abs=0.05)
    assert ple_fit["lazy_ple_gb"] == pytest.approx(10.73, abs=0.05)
    assert ple_fit["recommended_n_ctx"] == 65536
    assert ple_fit["estimated_tps"] >= 40
    assert ple_fit["offload_plan"]["mode"] == "full_gpu"
    assert "lazy PLE" in ple_fit["reason"]

    # End-to-end _compute_dynamic_n_ctx even when given combined 33.75 GB size alongside split files
    shard1_hdr = _build_synthetic_gguf_kv(
        [
            ("general.architecture", 8, "qwen4exp"),
            ("qwen4exp.context_length", 4, 1048576),
            ("qwen4exp.block_count", 4, 41),
            ("qwen4exp.expert_count", 4, 256),
            ("qwen4exp.expert_used_count", 4, 8),
            ("qwen4exp.nextn_predict_layers", 4, 1),
            ("qwen4exp.embedding_length_per_layer_input", 4, 128),
            ("split.no", 4, 0),
            ("split.count", 4, 2),
        ],
        tensor_count=911,
    )
    shard2_hdr = _build_synthetic_gguf_kv(
        [("split.no", 4, 1), ("split.count", 4, 2)],
        tensor_names=["per_layer_token_embd.weight"],
    )
    s1 = tmp_path / "Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"
    s2 = tmp_path / "Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf"
    _write_sparse_gguf(s1, shard1_hdr, 23.021)
    _write_sparse_gguf(s2, shard2_hdr, 10.729)

    monkeypatch.setattr("services.hardware.get_hardware_profile", lambda *a, **kw: m4_pro_48gb)
    monkeypatch.setattr("services.model_fit_engine.get_hardware_profile", lambda *a, **kw: m4_pro_48gb)
    monkeypatch.delenv("LOCAL_MODEL_MAX_CTX", raising=False)
    assert lms.LocalModelService._compute_dynamic_n_ctx(33.75, str(s1)) == 65536

    cpu_16gb = {
        "total_ram_gb": 16.0,
        "available_ram_gb": 12.0,
        "gpu_vram_gb": 0.0,
        "has_gpu": False,
    }
    monkeypatch.setattr("services.hardware.get_hardware_profile", lambda *a, **kw: cpu_16gb)
    monkeypatch.setattr("services.model_fit_engine.get_hardware_profile", lambda *a, **kw: cpu_16gb)
    assert lms.LocalModelService._compute_dynamic_n_ctx(33.75, str(s1)) == 4096


@pytest.mark.asyncio
async def test_llama_start_probes_and_gates_draft_mtp_flags(tmp_path, monkeypatch):
    bin_path = tmp_path / "llama-server"
    bin_path.write_bytes(b"fake-bin")
    model_path = tmp_path / "qwen4-35b-a3b.gguf"
    model_path.write_bytes(b"GGUF\x03\x00\x00\x00")
    monkeypatch.setenv("VESPER_LLAMA_SERVER_BIN", str(bin_path))

    captured_cmds: List[List[str]] = []

    class _FakeProc:
        def __init__(self):
            self.stderr = None

        def poll(self):
            return None

        def terminate(self):
            pass

        def wait(self, timeout=None):
            return 0

    class _OkHealthResp:
        status_code = 200

        def json(self):
            return {"status": "ok"}

    class _FakeAsyncClient:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            pass

        async def get(self, url):
            return _OkHealthResp()

    help_b13334 = (
        "--threads-batch --spec-type none,draft-simple,draft-eagle3,draft-mtp "
        "--spec-draft-n-max N\n"
    )
    mgr_modern = LlamaRuntimeManager()
    with patch(
        "subprocess.run",
        return_value=subprocess.CompletedProcess(args=[], returncode=0, stdout=help_b13334, stderr=""),
    ), patch("subprocess.Popen", side_effect=lambda cmd, **kw: captured_cmds.append(list(cmd)) or _FakeProc()), patch(
        "httpx.AsyncClient", _FakeAsyncClient
    ):
        await mgr_modern.start_with_config(
            RuntimeLaunchConfig(
                model_path=str(model_path),
                n_ctx=8192,
                n_batch=512,
                n_threads=8,
                n_gpu_layers=-1,
                spec_type="draft-mtp",
                spec_draft_n_max=2,
            )
        )
        await mgr_modern.stop()

    assert len(captured_cmds) == 1
    cmd_mod = captured_cmds[0]
    assert cmd_mod[cmd_mod.index("--spec-type") + 1] == "draft-mtp"
    assert cmd_mod[cmd_mod.index("--spec-draft-n-max") + 1] == "2"

    # Older binary (e.g. b12864) lists --spec-type none,draft-simple,draft-eagle3 WITHOUT draft-mtp
    captured_cmds.clear()
    help_legacy = "--threads-batch --spec-type none,draft-simple,draft-eagle3 --spec-draft-n-max N\n"
    mgr_legacy = LlamaRuntimeManager()
    with patch(
        "subprocess.run",
        return_value=subprocess.CompletedProcess(args=[], returncode=0, stdout=help_legacy, stderr=""),
    ), patch("subprocess.Popen", side_effect=lambda cmd, **kw: captured_cmds.append(list(cmd)) or _FakeProc()), patch(
        "httpx.AsyncClient", _FakeAsyncClient
    ):
        await mgr_legacy.start(
            model_path=str(model_path),
            n_ctx=8192,
            n_batch=512,
            n_threads=8,
            n_gpu_layers=-1,
            spec_type="draft-mtp",
            spec_draft_n_max=2,
        )
        await mgr_legacy.stop()

    assert len(captured_cmds) == 1
    assert "--spec-type" not in captured_cmds[0]
    assert "--spec-draft-n-max" not in captured_cmds[0]
