# SPEC-35 — Dual-Runtime Auto-Managed Inference & MoE Speedup Engine

- **Links:** `SPEC-15` (GPU & Local Runtimes), `SPEC-27` (Hardware X-Ray & Model Fit), `SPEC-28` (Privacy Shield / Airplane Lock), `SPEC-34` (Living Model Catalog & GGUF Inspector)
- **Branch:** `feat/dual-runtime-moe-engine`
- **Status:** In Implementation
- **Licenses:** Vesper (Apache-2.0) · `llama-server` (MIT) · `Strata` (`Niko1221/Strata`, MIT)

---

## 1. Problem & Goal

Vesper currently runs all local GGUF models through a single managed `llama-server` process with three key performance gaps and one capability gap:
1. **All-or-nothing GPU cliff:** If a model barely exceeds VRAM, `local_model_service.py` drops straight from `n_gpu_layers=-1` to `n_gpu_layers=0` (CPU-only, Flash Attention disabled).
2. **No MoE awareness:** `gguf_inspector.py` and `model_fit_engine.py` treat Mixture-of-Experts (MoE) models like dense models, ignoring `expert_count` / `expert_used_count` and never passing `llama-server` MoE expert cache flags (`--cpu-moe`, `--moe-cache-mib`, `--moe-cache-cpu-share`).
3. **Decode thread & KV-cache waste:** `n_threads = os.cpu_count()` over-subscribes logical hyperthreads/E-cores during decode, and hardcoded `--parallel 2` doubles KV-cache VRAM consumption for single-user desktop chat.
4. **No Strata MoE Turbo runtime:** Users cannot auto-manage `Strata` (MIT-licensed tiered VRAM/RAM/NVMe MoE engine) inside Vesper or switch compatible models between `llama-server` and `Strata` to compare `tok/s`.

### Why arbitrary `.gguf` files cannot blindly use Strata
Unlike `llama-server`, Strata uses compiled model-specific geometries (Qwen3/4 MoE, DeepSeek MoE, Hy4-Flash) and often expects repacked/split layouts (`strata-*.json`, `--ple-gguf`, `UD-Q4_K_XL` / `IQ4_XS`). Standard dense `.gguf` files (Llama, Gemma, Mistral, dense Qwen) must stay on `llama-server`. Vesper enforces **strict per-model compatibility gating** so switching engines is safe, transparent, and never crashes an incompatible model.

---

## 2. Clean Object Model (Class Hierarchy & Contracts)

Defined in [`backend/services/runtime_base.py`](../../../backend/services/runtime_base.py):

```text
RuntimeKind (Enum): "llama-server" | "strata"
ComputeBackend (Enum): "cuda" | "metal" | "vulkan" | "rocm" | "cpu"

ModelProfile (dataclass)
 ├── model_id, model_path, architecture, quantization, size_gb, context_length
 ├── block_count, expert_count, expert_used_count, is_moe
 ├── has_mmproj, mmproj_path
 └── strata_pack_dir, strata_config_path

RuntimeLaunchConfig (dataclass)
 ├── model_path, model_id, n_ctx, n_batch, n_ubatch
 ├── n_threads (physical), n_threads_batch (logical), n_gpu_layers, parallel (default 1)
 ├── flash_attn, mmproj_path
 ├── cpu_moe, n_cpu_moe, moe_cache_mib, moe_cache_cpu_share, use_fit, slot_save_path
 └── strata_config_path, extra_args

RuntimeCapabilities (dataclass)
 └── supports_arbitrary_gguf, supports_vision_mmproj, supports_gbnf_grammar,
     supports_openai_tools, supports_fim_completions, supports_moe_expert_cache,
     supports_slot_kv_cache

RuntimeCompatibility (dataclass)
 └── runtime_id, compatible, recommended, reason, requires_repack

InferenceRuntime (ABC)
 ├── LlamaRuntimeManager   (backend/services/llama_runtime_manager.py)
 └── StrataRuntimeManager  (backend/services/strata_runtime_manager.py)

RuntimeRegistry            (backend/services/runtime_registry.py)
 └── Resolves default_runtime ("auto" | "llama-server" | "strata") + per-model overrides,
     validates RuntimeCompatibilityError, enforces VRAM mutual exclusion via LocalModelService.
```

---

## 3. Compatibility & Routing Rules

| Model Category | `llama-server` | `Strata` | `auto` Policy |
|---|---|---|---|
| Dense `.gguf` (Llama, Gemma, Mistral, Qwen dense) | ✅ Compatible & Recommended | ❌ Incompatible (clear tooltip/error) | `llama-server` |
| Standard MoE `.gguf` (compatible arch & quant) | ✅ Compatible (uses `--moe-cache-mib` / `--cpu-moe` when supported) | ✅ Compatible (switchable!) | `Strata` if installed & oversized (`size_gb > gpu_vram_gb`), else `llama-server` |
| Strata Pack (`strata-*.json` present) | ⚠️ Fallback only if standard `.gguf` | ✅ Compatible & Recommended | `Strata` |

---

## 4. API Surface (`backend/routers/local_models.py`)

- `GET /api/v1/local-models/runtimes` — Status of all managed runtimes (`llama-server`, `strata`), `default_runtime`, `model_runtime_overrides`, `active_runtime_id`.
- `POST /api/v1/local-models/runtimes/config` — Persist `default_runtime` and/or per-model `runtime_id` override (returns HTTP 400 on `RuntimeCompatibilityError`).
- `GET /api/v1/local-models/{model_id}/compatibility` — Inspect model profile, per-runtime compatibility, selected runtime, and `offload_plan`.
- `POST /api/v1/local-models/runtime/install` — Accepts optional `runtime_id` (`"llama-server"` default, or `"strata"`) + `backend` and streams SSE progress (enforcing Airplane Lock & safe archive extraction).
- `POST /api/v1/local-models/{model_id}/preload` & `POST /api/v1/local-models/{model_id}/benchmark` — Accept optional `{ "runtime_id": "..." }` body to test/benchmark either engine on the same compatible model.

---

## 5. Verification Plan

1. `backend/tests/test_moe_fit_and_gguf.py` — GGUF v3 synthetic MoE header parsing (`block_count`, `expert_count`, `expert_used_count`), MoE active-param `classify_model_fit()` + `offload_plan`, and `LlamaRuntimeManager` probed speedup flags (`--parallel 1`, `--threads-batch`, `--moe-cache-mib`).
2. `backend/tests/test_strata_runtime_and_registry.py` — `StrataRuntimeManager` binary discovery, Airplane Lock blocking, zip-slip/tar-slip guards, mock HTTP launch/health/stop, compatibility gating, `RuntimeRegistry` persistence & mutual exclusion, and new router endpoints.
3. Full `pytest tests/ -v` regression suite + `npx tsc --noEmit` + `npm run build`.
