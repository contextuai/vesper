"""
Per-Quant Model Fit & Dynamic Context Engine (SPEC-27 & SPEC-15).

Classifies whether any GGUF model (catalog entry or raw HF file) fits in the
user's GPU VRAM or system RAM, estimates generation speed (tok/s), computes
the optimal dynamic context window (4096 to 65536), and picks the best model
for the machine.
"""

from __future__ import annotations

import logging
import re
from typing import Any, Dict, List, Optional

from services.hardware import get_hardware_profile

logger = logging.getLogger(__name__)

_CONTEXT_TIERS = [4096, 8192, 16384, 32768, 65536]

_QUALITY_ORDER = {
    "basic": 1,
    "good": 2,
    "great": 3,
    "best": 4,
}

_ACTIVE_SUFFIX_RE = re.compile(r"-A(\d+(?:\.\d+)?)B", re.IGNORECASE)
_ACTIVE_PAREN_RE = re.compile(r"\((\d+(?:\.\d+)?)\s*B\s+active\)", re.IGNORECASE)
_TOTAL_PARAMS_RE = re.compile(r"(\d+(?:\.\d+)?)\s*B", re.IGNORECASE)


def _compute_recommended_n_ctx(
    free_mem_gb: float,
    model_max_ctx: int = 32768,
) -> int:
    """Choose the largest power-of-two context (4096..65536) that fits safely in free memory."""
    # Rough rule: ~0.5 GB KV cache per 8K context on Q8/FP16 for typical 7B-14B models
    if free_mem_gb >= 12.0:
        target = 65536
    elif free_mem_gb >= 6.0:
        target = 32768
    elif free_mem_gb >= 3.0:
        target = 16384
    elif free_mem_gb >= 1.5:
        target = 8192
    else:
        target = 4096

    capped = min(target, max(4096, model_max_ctx or 32768))
    best = 4096
    for tier in _CONTEXT_TIERS:
        if tier <= capped:
            best = tier
    return best


def _detect_moe_profile(model_entry: Dict[str, Any]) -> Dict[str, Any]:
    """Infer whether ``model_entry`` is MoE and compute its bounded active-parameter ratio."""
    expert_count = int(model_entry.get("expert_count") or 0)
    expert_used_count = int(model_entry.get("expert_used_count") or 0)

    active_param_count: Optional[float] = None
    raw_active = model_entry.get("active_parameter_count")
    if raw_active is not None:
        try:
            val = float(raw_active)
            if val > 0:
                active_param_count = val
        except (TypeError, ValueError):
            pass

    param_size_str = str(model_entry.get("parameter_size") or "")
    name_str = str(model_entry.get("name") or "")
    if active_param_count is None:
        for text in (param_size_str, name_str):
            m = _ACTIVE_SUFFIX_RE.search(text) or _ACTIVE_PAREN_RE.search(text)
            if m:
                active_param_count = float(m.group(1))
                break

    total_param_count: Optional[float] = None
    raw_total = model_entry.get("parameter_count")
    if raw_total is not None:
        try:
            val = float(raw_total)
            if val > 0:
                total_param_count = val
        except (TypeError, ValueError):
            pass
    if total_param_count is None and param_size_str:
        m_tot = _TOTAL_PARAMS_RE.search(param_size_str)
        if m_tot:
            total_param_count = float(m_tot.group(1))

    is_moe = bool(
        model_entry.get("is_moe")
        or expert_count > 1
        or (active_param_count is not None and active_param_count > 0)
        or "(moe)" in name_str.lower()
    )

    if not is_moe:
        return {"is_moe": False, "active_ratio": 1.0}

    explicit_ratio = model_entry.get("active_param_ratio")
    if expert_count > 1 and expert_used_count > 0:
        raw_ratio = (expert_used_count / expert_count) + 0.08
    elif isinstance(explicit_ratio, (int, float)) and 0 < float(explicit_ratio) < 1.0:
        raw_ratio = float(explicit_ratio)
    elif active_param_count is not None and total_param_count and total_param_count > 0:
        raw_ratio = active_param_count / total_param_count
    else:
        raw_ratio = 0.22

    active_ratio = round(max(0.12, min(1.0, float(raw_ratio))), 3)
    return {"is_moe": True, "active_ratio": active_ratio}


def _resolve_weight_footprint(model_entry: Dict[str, Any]) -> Dict[str, Any]:
    """Compute total disk size vs GPU/RAM-resident weight footprint (PLE-aware)."""
    total_size_gb = float(model_entry.get("size_gb") or 0.0)
    raw_ram_req = model_entry.get("ram_required_gb")
    if total_size_gb <= 0:
        ram_req = float(raw_ram_req or 4.0)
        total_size_gb = round(ram_req * 0.75, 2)

    raw_lazy_ple = float(model_entry.get("lazy_ple_gb") or 0.0)
    raw_resident = model_entry.get("resident_size_gb")
    resident_arg = float(raw_resident) if raw_resident is not None else 0.0

    lazy_ple_gb = 0.0
    has_lazy_ple = False
    resident_gb = total_size_gb

    if 0 < resident_arg < total_size_gb:
        resident_gb = resident_arg
        lazy_ple_gb = round(
            raw_lazy_ple if raw_lazy_ple > 0 else (total_size_gb - resident_gb), 2
        )
        has_lazy_ple = True
    elif 0 < raw_lazy_ple < total_size_gb:
        lazy_ple_gb = round(raw_lazy_ple, 2)
        resident_gb = round(max(0.5, total_size_gb - lazy_ple_gb), 2)
        has_lazy_ple = True
    elif resident_arg > 0:
        resident_gb = resident_arg
        lazy_ple_gb = round(max(0.0, raw_lazy_ple), 2)
        has_lazy_ple = bool(model_entry.get("has_lazy_ple") or lazy_ple_gb > 0)

    resident_ram_floor = max(1.0, round(resident_gb * 1.25, 1))
    if raw_ram_req is None:
        ram_required_gb = resident_ram_floor
    elif has_lazy_ple and float(raw_ram_req) > resident_ram_floor:
        # Lazy mmap PLE lives on SSD; exclude it when ram_required_gb reflects combined shard size
        ram_required_gb = resident_ram_floor
    else:
        ram_required_gb = float(raw_ram_req)

    return {
        "total_size_gb": total_size_gb,
        "resident_gb": resident_gb,
        "lazy_ple_gb": lazy_ple_gb,
        "has_lazy_ple": has_lazy_ple,
        "ram_required_gb": ram_required_gb,
    }


def classify_model_fit(
    model_entry: Dict[str, Any],
    hardware_profile: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Classify how well ``model_entry`` fits on ``hardware_profile`` (SPEC-27 & SPEC-35).

    Returns a dict with:
    - ``verdict``: ``"fits_gpu"`` | ``"partial_offload"`` | ``"wont_fit"``
    - ``badge_label``: human-friendly badge string
    - ``estimated_tps``: estimated generation tokens/sec
    - ``recommended_n_ctx``: 4096..65536
    - ``reason``: plain-English explanation
    - ``offload_plan``: MoE & partial-GPU layer/cache offload plan
    - ``resident_size_gb`` / ``lazy_ple_gb`` / ``has_lazy_ple``: PLE-aware memory footprint
    """
    hw = hardware_profile or get_hardware_profile()
    total_ram_gb = float(hw.get("total_ram_gb") or 8.0)
    gpu_vram_gb = float(hw.get("gpu_vram_gb") or 0.0)
    has_gpu = bool(hw.get("has_gpu", gpu_vram_gb > 0) and gpu_vram_gb > 0)
    unified_memory = bool(hw.get("unified_memory") or hw.get("apple_unified_memory"))
    est_bw_gbs = float(hw.get("estimated_bandwidth_gbs") or (250.0 if has_gpu else 45.0))

    footprint = _resolve_weight_footprint(model_entry)
    resident_gb = float(footprint["resident_gb"])
    lazy_ple_gb = float(footprint["lazy_ple_gb"])
    has_lazy_ple = bool(footprint["has_lazy_ple"])
    ram_required_gb = float(footprint["ram_required_gb"])

    model_max_ctx = int(model_entry.get("context_window") or 32768)
    block_count = int(model_entry.get("block_count") or 0)

    moe_info = _detect_moe_profile(model_entry)
    is_moe = bool(moe_info["is_moe"])
    active_ratio = float(moe_info["active_ratio"])
    effective_active_gb = round(resident_gb * active_ratio, 2)

    # Overhead for KV cache + runtime buffers (~0.8 GB minimum or 18% of resident weights)
    kv_overhead_gb = max(0.8, round(resident_gb * 0.18, 2))
    needed_vram_gb = round(resident_gb + kv_overhead_gb, 2)
    ple_note = f"; +{lazy_ple_gb:.1f} GB lazy PLE via mmap" if has_lazy_ple and lazy_ple_gb > 0 else ""

    # Case 1: Fits completely inside GPU VRAM (or Apple Silicon unified memory budget)
    if has_gpu and gpu_vram_gb >= needed_vram_gb:
        free_vram = max(0.0, gpu_vram_gb - resident_gb)
        rec_ctx = _compute_recommended_n_ctx(free_vram, model_max_ctx)
        raw_tps = (est_bw_gbs / max(effective_active_gb, 0.4)) * 0.55
        est_tps = int(max(12, min(180, round(raw_tps))))
        gpu_label = "Unified Memory" if unified_memory else f"{gpu_vram_gb:.0f}GB VRAM"
        return {
            "verdict": "fits_gpu",
            "badge_label": f"Runs Fast in GPU (~{est_tps} tok/s)",
            "estimated_tps": est_tps,
            "recommended_n_ctx": rec_ctx,
            "resident_size_gb": round(resident_gb, 2),
            "lazy_ple_gb": round(lazy_ple_gb, 2),
            "has_lazy_ple": has_lazy_ple,
            "reason": (
                f"Model weights ({resident_gb:.1f} GB{ple_note}) fit completely in {gpu_label} "
                f"with {free_vram:.1f} GB headroom for a {rec_ctx:,}-token context window."
            ),
            "offload_plan": {
                "is_moe": is_moe,
                "active_gb": effective_active_gb,
                "mode": "full_gpu",
                "recommended_gpu_layers": -1,
                "recommended_cpu_moe": False,
                "recommended_moe_cache_mib": None,
                "recommended_moe_cache_cpu_share": None,
            },
        }

    # Case 2: Doesn't fit in total system RAM at all
    # Allow slight tolerance: usable system RAM is ~total_ram_gb - 1.5 GB OS reserve
    usable_system_ram_gb = max(1.0, total_ram_gb - 1.5)
    if resident_gb > usable_system_ram_gb and ram_required_gb > total_ram_gb:
        return {
            "verdict": "wont_fit",
            "badge_label": f"Won't Fit (Needs ~{ram_required_gb:.0f} GB RAM)",
            "estimated_tps": 0,
            "recommended_n_ctx": 4096,
            "resident_size_gb": round(resident_gb, 2),
            "lazy_ple_gb": round(lazy_ple_gb, 2),
            "has_lazy_ple": has_lazy_ple,
            "reason": (
                f"Needs ~{ram_required_gb:.0f} GB memory ({resident_gb:.1f} GB weights{ple_note}), "
                f"but your system has {total_ram_gb:.0f} GB total RAM."
            ),
            "offload_plan": {
                "is_moe": is_moe,
                "active_gb": effective_active_gb,
                "mode": "cpu",
                "recommended_gpu_layers": 0,
                "recommended_cpu_moe": False,
                "recommended_moe_cache_mib": None,
                "recommended_moe_cache_cpu_share": None,
            },
        }

    # Case 3: Fits in system RAM (CPU inference, partial GPU offload, or MoE hybrid cache)
    raw_avail_ram = hw.get("available_ram_gb")
    avail_ram_capped = False
    effective_ram_for_ctx = usable_system_ram_gb
    if raw_avail_ram is not None:
        try:
            avail_val = float(raw_avail_ram)
            if avail_val > 0:
                avail_budget = max(0.0, avail_val - 1.0)
                if avail_budget < usable_system_ram_gb:
                    effective_ram_for_ctx = avail_budget
                    avail_ram_capped = True
        except (TypeError, ValueError):
            pass

    free_ram = max(0.0, effective_ram_for_ctx - resident_gb)
    rec_ctx = _compute_recommended_n_ctx(free_ram, min(model_max_ctx, 32768))
    uncapped_ctx = _compute_recommended_n_ctx(
        max(0.0, usable_system_ram_gb - resident_gb), min(model_max_ctx, 32768)
    )
    ctx_capped_by_avail = avail_ram_capped and rec_ctx < uncapped_ctx
    ctx_note = (
        f" (capped from {uncapped_ctx:,} based on {float(raw_avail_ram):.1f} GB available RAM)"
        if ctx_capped_by_avail
        else ""
    )
    recommended_cpu_moe = bool(is_moe and has_gpu and resident_gb > gpu_vram_gb)

    if recommended_cpu_moe:
        recommended_moe_cache_mib: Optional[int] = (
            int(max(1024, round((gpu_vram_gb - 2.0) * 0.65 * 1024)))
            if gpu_vram_gb >= 6.0
            else None
        )
        recommended_moe_cache_cpu_share: Optional[float] = (
            0.35 if (not unified_memory and total_ram_gb >= 32.0) else None
        )
        eff_bw = 85.0 if recommended_moe_cache_mib else 65.0
        raw_tps = (eff_bw / max(effective_active_gb, 0.5)) * 0.5
        est_tps = int(max(3, min(65, round(raw_tps))))
        return {
            "verdict": "partial_offload",
            "badge_label": f"MoE Hybrid Cache (~{est_tps} tok/s)",
            "estimated_tps": est_tps,
            "recommended_n_ctx": rec_ctx,
            "resident_size_gb": round(resident_gb, 2),
            "lazy_ple_gb": round(lazy_ple_gb, 2),
            "has_lazy_ple": has_lazy_ple,
            "reason": (
                f"Fits in {total_ram_gb:.0f} GB system RAM with MoE expert hybrid caching"
                f"{ple_note}. "
                f"Recommended context window: {rec_ctx:,} tokens{ctx_note}."
            ),
            "offload_plan": {
                "is_moe": True,
                "active_gb": effective_active_gb,
                "mode": "moe_hybrid_cache",
                "recommended_gpu_layers": -1,
                "recommended_cpu_moe": True,
                "recommended_moe_cache_mib": recommended_moe_cache_mib,
                "recommended_moe_cache_cpu_share": recommended_moe_cache_cpu_share,
            },
        }

    cpu_bw = 55.0 if has_gpu else 42.0
    raw_tps = (cpu_bw / max(effective_active_gb, 0.5)) * 0.5
    est_tps = int(max(3, min(45, round(raw_tps))))

    if has_gpu:
        mode = "partial_gpu"
        usable_vram = max(0.0, gpu_vram_gb - min(1.5, gpu_vram_gb * 0.25))
        recommended_gpu_layers = (
            max(1, min(block_count, int(block_count * (usable_vram / max(resident_gb, 0.1)))))
            if block_count > 0
            else 0
        )
        mode_desc = "Partial GPU Offload"
    else:
        mode = "cpu"
        recommended_gpu_layers = 0
        mode_desc = "CPU Mode"

    return {
        "verdict": "partial_offload",
        "badge_label": f"{mode_desc} (~{est_tps} tok/s)",
        "estimated_tps": est_tps,
        "recommended_n_ctx": rec_ctx,
        "resident_size_gb": round(resident_gb, 2),
        "lazy_ple_gb": round(lazy_ple_gb, 2),
        "has_lazy_ple": has_lazy_ple,
        "reason": (
            f"Fits in {total_ram_gb:.0f} GB system RAM ({mode_desc.lower()}{ple_note}). "
            f"Recommended context window: {rec_ctx:,} tokens{ctx_note}."
        ),
        "offload_plan": {
            "is_moe": is_moe,
            "active_gb": effective_active_gb,
            "mode": mode,
            "recommended_gpu_layers": recommended_gpu_layers,
            "recommended_cpu_moe": False,
            "recommended_moe_cache_mib": None,
            "recommended_moe_cache_cpu_share": None,
        },
    }


def select_best_model_for_machine(
    catalog: List[Dict[str, Any]],
    hardware_profile: Optional[Dict[str, Any]] = None,
    category: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    """Select the single best model from ``catalog`` for ``hardware_profile`` (SPEC-27)."""
    if not catalog:
        return None

    hw = hardware_profile or get_hardware_profile()
    candidates: List[Dict[str, Any]] = []

    for entry in catalog:
        if category and category not in (entry.get("categories") or []):
            continue
        fit = classify_model_fit(entry, hw)
        if fit["verdict"] == "wont_fit":
            continue
        enriched = dict(entry)
        enriched["fit"] = fit
        candidates.append(enriched)

    if not candidates:
        return None

    def _score(m: Dict[str, Any]):
        fit = m["fit"]
        is_gpu = 1 if fit["verdict"] == "fits_gpu" else 0
        # Prefer models with strong tool + reasoning support that run at >= 18 tok/s
        fast_enough = 1 if fit["estimated_tps"] >= 18 else 0
        quality = _QUALITY_ORDER.get(m.get("quality_tier", "good"), 2)
        rec_flag = 1 if m.get("recommended") else 0
        tools_flag = 1 if m.get("supports_tools") else 0
        params = float(m.get("parameter_count") or 0.0)
        return (is_gpu, fast_enough, quality, tools_flag, rec_flag, params)

    candidates.sort(key=_score, reverse=True)
    return candidates[0]
