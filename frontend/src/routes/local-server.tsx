/**
 * SPEC-33: Local Server Control Panel (`/server`)
 *
 * Developer-focused control panel for `http://127.0.0.1:18741/v1` (OpenAI-compatible
 * Chat Completions + Fill-in-the-Middle `/v1/completions` code autocomplete + MCP snippets)
 * and live `/v1` request inspector.
 */
import { useState, useEffect, useCallback } from "react";
import { Server, Copy, Check, RefreshCw, Terminal, Code2, Cpu, Play, CheckCircle2, Download, Power, Zap } from "lucide-react";
import { api } from "@/lib/transport";
import {
  formatComputeBackendLabel,
  getManagedRuntimes,
  getRuntimeStatus,
  installRuntime,
  unloadLocalModel,
  updateRuntimeConfig,
  type DefaultRuntimeMode,
  type ManagedRuntimeInfo,
  type RuntimeCapabilities,
  type RuntimeId,
  type RuntimeStatus,
  type RuntimesOverviewResponse,
} from "@/lib/api/local-models-client";
import { cn } from "@/lib/utils";

interface V1RequestEntry {
  timestamp: string;
  endpoint: string;
  model: string;
  prompt_tokens: number;
  completion_tokens: number;
  latency_ms: number;
  tokens_per_second?: number;
  tps?: number;
}

interface ServerConfigResponse {
  enabled?: boolean;
  server_enabled?: boolean;
  endpoint_base?: string;
  require_auth?: boolean;
  has_api_key?: boolean;
}

interface ServerKeyResponse {
  api_key?: string | null;
}

interface LoadedModelInfo {
  loaded?: boolean;
  model_id?: string | null;
  context_window?: number | null;
  n_ctx?: number | null;
  runtime_backend?: string | null;
  gpu_active?: boolean;
  n_gpu_layers?: number | null;
  cpu_fallback?: boolean;
  fallback_reason?: string | null;
  mmproj_path?: string | null;
  llama_cpp_available?: boolean;
  gpu_offload_supported?: boolean;
  models_dir?: string;
  active_runtime_id?: string | null;
  active_runtime_name?: string | null;
  offload_mode?: string | null;
  last_benchmark?: {
    tokens_per_second?: number;
    prompt_tokens_per_second?: number | null;
    ttft_ms?: number | null;
    words_per_second?: number;
    speed_label?: string;
    memory_rss_mb?: number | null;
  } | null;
}

const RUNTIME_CAPABILITY_LABELS: { key: keyof RuntimeCapabilities; label: string }[] = [
  { key: "supports_arbitrary_gguf", label: "Universal GGUF" },
  { key: "supports_vision_mmproj", label: "Vision (mmproj)" },
  { key: "supports_gbnf_grammar", label: "GBNF Grammar" },
  { key: "supports_openai_tools", label: "OpenAI Tools" },
  { key: "supports_fim_completions", label: "FIM Autocomplete" },
  { key: "supports_moe_expert_cache", label: "MoE Expert Cache" },
  { key: "supports_slot_kv_cache", label: "Slot KV Cache" },
];

const OFFLOAD_MODE_META: Record<string, { label: string; tone: string }> = {
  full_gpu: {
    label: "Full GPU",
    tone: "bg-emerald-500/12 text-emerald-700 dark:text-emerald-300 border-emerald-500/25",
  },
  moe_hybrid_cache: {
    label: "MoE Hybrid Cache",
    tone: "bg-violet-500/12 text-violet-700 dark:text-violet-300 border-violet-500/25",
  },
  partial_gpu: {
    label: "Partial GPU",
    tone: "bg-amber-500/12 text-amber-700 dark:text-amber-300 border-amber-500/25",
  },
  cpu: {
    label: "CPU",
    tone: "bg-neutral-100 dark:bg-neutral-800 text-neutral-600 dark:text-neutral-300 border-neutral-200 dark:border-neutral-700",
  },
};

const DEFAULT_LLAMA_CAPABILITIES: RuntimeCapabilities = {
  supports_arbitrary_gguf: true,
  supports_vision_mmproj: true,
  supports_gbnf_grammar: true,
  supports_openai_tools: true,
  supports_fim_completions: true,
  supports_moe_expert_cache: true,
  supports_slot_kv_cache: true,
};

const DEFAULT_STRATA_CAPABILITIES: RuntimeCapabilities = {
  supports_arbitrary_gguf: false,
  supports_vision_mmproj: true,
  supports_gbnf_grammar: false,
  supports_openai_tools: true,
  supports_fim_completions: false,
  supports_moe_expert_cache: true,
  supports_slot_kv_cache: false,
};

interface ServerStatsResponse {
  loaded_model: LoadedModelInfo | string | null;
  loaded_context_window?: number | null;
  loaded_mmproj?: string | null;
  endpoint_base?: string;
  recent_requests: V1RequestEntry[];
}

export default function LocalServerPage() {
  const [stats, setStats] = useState<ServerStatsResponse | null>(null);
  const [runtimeStatus, setRuntimeStatus] = useState<RuntimeStatus | null>(null);
  const [runtimesOverview, setRuntimesOverview] = useState<RuntimesOverviewResponse | null>(null);
  const [installingRuntimes, setInstallingRuntimes] = useState<Record<string, boolean>>({});
  const [runtimeInstallMsgs, setRuntimeInstallMsgs] = useState<Record<string, string | null>>({});
  const [savingDefaultRuntime, setSavingDefaultRuntime] = useState(false);
  const [runtimeConfigError, setRuntimeConfigError] = useState<string | null>(null);
  const [unloading, setUnloading] = useState(false);
  const [requireAuth, setRequireAuth] = useState(false);
  const [bearerKey, setBearerKey] = useState<string>("");
  const [copiedId, setCopiedId] = useState<string | null>(null);
  const [activeSnippet, setActiveSnippet] = useState<"continue" | "cursor" | "spark_cline" | "python" | "curl">("continue");
  const [pingResult, setPingResult] = useState<string | null>(null);
  const [pinging, setPinging] = useState(false);
  const [testPrompt, setTestPrompt] = useState("Reply in one sentence: confirm that the local /v1 OpenAI server is operational.");
  const [testingChat, setTestingChat] = useState(false);
  const [testChatOutput, setTestChatOutput] = useState<{
    reply: string;
    latencyMs: number;
    model: string;
  } | null>(null);

  const fetchStats = useCallback(async () => {
    try {
      const [{ data }, cfgRes, rtRes, runtimesRes] = await Promise.all([
        api.get<ServerStatsResponse>("/local-models/server-stats"),
        api.get<ServerConfigResponse>("/local-models/server-config").catch(() => ({ data: null })),
        getRuntimeStatus().catch(() => null),
        getManagedRuntimes().catch(() => null),
      ]);
      setStats(data);
      if (rtRes) {
        setRuntimeStatus(rtRes);
      }
      if (runtimesRes) {
        setRuntimesOverview(runtimesRes);
      }
      const authReq = Boolean(cfgRes?.data?.require_auth);
      setRequireAuth(authReq);
      if (authReq && cfgRes?.data?.has_api_key) {
        const keyRes = await api.get<ServerKeyResponse>("/local-models/server-config/key").catch(() => ({ data: null }));
        if (keyRes?.data?.api_key) {
          setBearerKey(keyRes.data.api_key);
        }
      }
    } catch {
      // ignore
    }
  }, []);

  useEffect(() => {
    fetchStats();
    const timer = setInterval(fetchStats, 5000);
    return () => clearInterval(timer);
  }, [fetchStats]);

  const loadedObj: LoadedModelInfo | null =
    stats?.loaded_model && typeof stats.loaded_model === "object"
      ? stats.loaded_model
      : typeof stats?.loaded_model === "string"
        ? { loaded: true, model_id: stats.loaded_model }
        : null;

  const activeModelName = loadedObj?.model_id || null;
  const activeContextWindow =
    loadedObj?.n_ctx || loadedObj?.context_window || stats?.loaded_context_window || null;
  const activeRuntimeId = loadedObj?.active_runtime_id || runtimesOverview?.active_runtime_id || null;
  const offloadMode = loadedObj?.offload_mode || null;
  const installingRuntime = Boolean(installingRuntimes["llama-server"]);
  const runtimeInstallMsg = runtimeInstallMsgs["llama-server"] ?? null;
  const runtimeAvailable = runtimeStatus?.available ?? Boolean(loadedObj?.llama_cpp_available);
  const runtimeBackend = runtimeStatus?.backend || loadedObj?.runtime_backend || "auto";
  const backendLabel = formatComputeBackendLabel(runtimeBackend);
  const gpuSupported = Boolean(loadedObj?.gpu_offload_supported || runtimeStatus?.supports_gpu_offload);
  const gpuLayersTooltip =
    loadedObj?.n_gpu_layers === -1
      ? "All layers offloaded to GPU"
      : typeof loadedObj?.n_gpu_layers === "number" && loadedObj.n_gpu_layers > 0
        ? `${loadedObj.n_gpu_layers} layers offloaded to GPU`
        : "GPU offload active";

  const handleInstallRuntime = async (
    runtimeId: RuntimeId = "llama-server",
    recommendedBackend?: string
  ) => {
    setInstallingRuntimes((prev) => ({ ...prev, [runtimeId]: true }));
    setRuntimeInstallMsgs((prev) => ({
      ...prev,
      [runtimeId]: `Starting ${runtimeId} download...`,
    }));
    try {
      await installRuntime(
        recommendedBackend ?? runtimeStatus?.recommended_backend,
        (p) => {
          if (p.detail) {
            setRuntimeInstallMsgs((prev) => ({ ...prev, [runtimeId]: p.detail ?? null }));
          } else if (typeof p.percent === "number") {
            setRuntimeInstallMsgs((prev) => ({
              ...prev,
              [runtimeId]: `Downloading ${runtimeId} (${Math.round(p.percent ?? 0)}%)...`,
            }));
          } else if (p.status === "done") {
            setRuntimeInstallMsgs((prev) => ({
              ...prev,
              [runtimeId]: `${runtimeId} installed & ready.`,
            }));
          }
        },
        undefined,
        runtimeId
      );
      await fetchStats();
    } catch (err) {
      setRuntimeInstallMsgs((prev) => ({
        ...prev,
        [runtimeId]: `Install failed: ${err instanceof Error ? err.message : String(err)}`,
      }));
    } finally {
      setInstallingRuntimes((prev) => ({ ...prev, [runtimeId]: false }));
    }
  };

  const handleDefaultRuntimeChange = async (mode: DefaultRuntimeMode) => {
    setSavingDefaultRuntime(true);
    setRuntimeConfigError(null);
    try {
      const updated = await updateRuntimeConfig({ default_runtime: mode });
      setRuntimesOverview(updated);
    } catch (err) {
      setRuntimeConfigError(
        err instanceof Error ? err.message : "Could not update default runtime"
      );
    } finally {
      setSavingDefaultRuntime(false);
    }
  };

  const llamaOverview = runtimesOverview?.runtimes.find(
    (r) => r.runtime_id === "llama-server"
  );
  const strataOverview = runtimesOverview?.runtimes.find(
    (r) => r.runtime_id === "strata"
  );

  const managedRuntimes: (ManagedRuntimeInfo & {
    subtitle: string;
    shortLabel: string;
    installButtonLabel: string;
  })[] = [
    {
      runtime_id: "llama-server",
      display_name: "llama-server",
      subtitle: "Universal GGUF · MIT",
      shortLabel: "llama-server",
      installButtonLabel: "Install llama-server",
      license: llamaOverview?.license || "MIT",
      available: llamaOverview?.available ?? runtimeAvailable,
      running: llamaOverview?.running ?? runtimeStatus?.running ?? (Boolean(activeModelName) && activeRuntimeId === "llama-server"),
      backend: llamaOverview?.backend ?? runtimeStatus?.backend ?? runtimeBackend,
      recommended_backend: llamaOverview?.recommended_backend ?? runtimeStatus?.recommended_backend,
      supports_gpu_offload: llamaOverview?.supports_gpu_offload ?? gpuSupported,
      binary_path: llamaOverview?.binary_path ?? runtimeStatus?.binary_path,
      tag: llamaOverview?.tag ?? runtimeStatus?.tag,
      last_error: llamaOverview?.last_error ?? runtimeStatus?.last_error,
      capabilities: llamaOverview?.capabilities ?? DEFAULT_LLAMA_CAPABILITIES,
      installable: llamaOverview?.installable ?? true,
    },
    {
      runtime_id: "strata",
      display_name: "Strata",
      subtitle: "MoE Turbo · MIT",
      shortLabel: "Strata",
      installButtonLabel: "Install Strata",
      license: strataOverview?.license || "MIT",
      available: strataOverview?.available ?? false,
      running: strataOverview?.running ?? (Boolean(activeModelName) && activeRuntimeId === "strata"),
      backend: strataOverview?.backend ?? strataOverview?.recommended_backend ?? runtimeStatus?.recommended_backend ?? "auto",
      recommended_backend: strataOverview?.recommended_backend ?? runtimeStatus?.recommended_backend,
      supports_gpu_offload: strataOverview?.supports_gpu_offload ?? false,
      binary_path: strataOverview?.binary_path,
      tag: strataOverview?.tag,
      last_error: strataOverview?.last_error,
      capabilities: strataOverview?.capabilities ?? DEFAULT_STRATA_CAPABILITIES,
      installable: strataOverview?.installable ?? true,
    },
  ];
  const defaultRuntimeMode: DefaultRuntimeMode = runtimesOverview?.default_runtime ?? "auto";

  const handleUnload = async () => {
    setUnloading(true);
    try {
      await unloadLocalModel();
      await fetchStats();
    } finally {
      setUnloading(false);
    }
  };
  const modelId = activeModelName ? `local:${activeModelName}` : "local:qwen2.5-coder-7b";
  const baseUrl = stats?.endpoint_base || "http://127.0.0.1:18741/v1";

  const effectiveApiKey = requireAuth && bearerKey ? bearerKey : "sk-local";

  const authHeaders = (): Record<string, string> => {
    const h: Record<string, string> = {};
    if (requireAuth && bearerKey) {
      h["Authorization"] = `Bearer ${bearerKey}`;
    }
    return h;
  };

  const testV1ModelsEndpoint = async () => {
    setPinging(true);
    try {
      const resp = await fetch(`${baseUrl}/models`, {
        headers: authHeaders(),
      });
      const json = await resp.json();
      if (!resp.ok) {
        setPingResult(`HTTP ${resp.status}: ${json?.error?.message || json?.detail || JSON.stringify(json)}`);
      } else {
        const count = Array.isArray(json?.data) ? json.data.length : 0;
        setPingResult(`200 OK · ${count} model(s) exposed on ${baseUrl}/models`);
      }
    } catch (err) {
      setPingResult(`Failed: ${err instanceof Error ? err.message : String(err)}`);
    } finally {
      setPinging(false);
    }
  };

  const runLiveChatCompletionTest = async () => {
    if (!testPrompt.trim()) return;
    setTestingChat(true);
    setTestChatOutput(null);
    const t0 = performance.now();
    try {
      const resp = await fetch(`${baseUrl}/chat/completions`, {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          ...authHeaders(),
        },
        body: JSON.stringify({
          model: modelId,
          messages: [{ role: "user", content: testPrompt.trim() }],
          max_tokens: 128,
        }),
      });
      const json = await resp.json();
      const latencyMs = Math.round(performance.now() - t0);
      if (!resp.ok) {
        setTestChatOutput({
          reply: `HTTP ${resp.status}: ${json?.error?.message || json?.detail || JSON.stringify(json)}`,
          latencyMs,
          model: modelId,
        });
      } else {
        const content =
          json?.choices?.[0]?.message?.content ||
          JSON.stringify(json, null, 2);
        setTestChatOutput({
          reply: content,
          latencyMs,
          model: json?.model || modelId,
        });
      }
      fetchStats();
    } catch (err) {
      setTestChatOutput({
        reply: `Request error: ${err instanceof Error ? err.message : String(err)}`,
        latencyMs: Math.round(performance.now() - t0),
        model: modelId,
      });
    } finally {
      setTestingChat(false);
    }
  };

  const snippets: Record<string, { label: string; code: string }> = {
    continue: {
      label: "Continue.dev (Chat + FIM Autocomplete)",
      code: JSON.stringify(
        {
          models: [
            {
              title: "Vesper / ContextuAI Local",
              provider: "openai",
              model: modelId,
              apiBase: baseUrl,
              apiKey: effectiveApiKey,
            },
          ],
          tabAutocompleteModel: {
            title: "Vesper Local FIM",
            provider: "openai",
            model: modelId,
            apiBase: baseUrl,
            apiKey: effectiveApiKey,
          },
        },
        null,
        2
      ),
    },
    cursor: {
      label: "Cursor / Aider / OpenAI-Compatible IDE",
      code: `# Base URL: ${baseUrl}\n# API Key: ${effectiveApiKey}\n# Model: ${modelId}\n\naider --openai-api-base ${baseUrl} --openai-api-key ${effectiveApiKey} --model openai/${modelId}`,
    },
    spark_cline: {
      label: "Hey Spark / Cline / Cursor /v1 OpenAI-Compatible Provider",
      code: JSON.stringify(
        {
          provider: "openai-compatible",
          baseUrl: baseUrl,
          apiKey: effectiveApiKey,
          modelId: modelId,
          supportsTools: true,
        },
        null,
        2
      ),
    },
    python: {
      label: "OpenAI Python SDK",
      code: `from openai import OpenAI\n\nclient = OpenAI(\n    base_url="${baseUrl}",\n    api_key="${effectiveApiKey}",\n)\n\nresp = client.chat.completions.create(\n    model="${modelId}",\n    messages=[{"role": "user", "content": "Write a fast binary search in Rust."}],\n)\nprint(resp.choices[0].message.content)`,
    },
    curl: {
      label: "cURL (Chat & Tool Calling)",
      code: requireAuth && bearerKey
        ? `curl ${baseUrl}/chat/completions \\\n  -H "Content-Type: application/json" \\\n  -H "Authorization: Bearer ${effectiveApiKey}" \\\n  -d '{"model": "${modelId}", "messages": [{"role": "user", "content": "Hello!"}]}'`
        : `curl ${baseUrl}/chat/completions \\\n  -H "Content-Type: application/json" \\\n  -d '{"model": "${modelId}", "messages": [{"role": "user", "content": "Hello!"}]}'`,
    },
  };

  const copySnippet = (key: string, text: string) => {
    navigator.clipboard.writeText(text);
    setCopiedId(key);
    setTimeout(() => setCopiedId(null), 1800);
  };

  return (
    <div className="flex flex-col h-full overflow-y-auto">
      {/* M3 Page Header */}
      <header className="px-6 pt-6 pb-4 border-b border-neutral-200/75 dark:border-neutral-800/90 bg-white/80 dark:bg-neutral-900/75 backdrop-blur-md">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-3.5">
            <div className="flex items-center justify-center w-11 h-11 rounded-2xl bg-primary-500/12 text-primary-600 dark:text-primary-400 border border-primary-500/20 shrink-0">
              <Server className="w-5 h-5" />
            </div>
            <div>
              <h1 className="text-xl font-bold tracking-tight text-neutral-900 dark:text-white flex items-center gap-2">
                Local OpenAI <code className="text-base font-mono text-primary-600 dark:text-primary-400">/v1</code> & MCP Server
              </h1>
              <p className="text-xs sm:text-sm text-neutral-500 dark:text-neutral-400 mt-0.5">
                Drop-in local <code className="font-mono text-xs">/v1/chat/completions</code> & Fill-in-the-Middle <code className="font-mono text-xs">/v1/completions</code> for Cursor, Continue.dev, Aider, Claude Code & Python SDKs.
              </p>
            </div>
          </div>
          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={testV1ModelsEndpoint}
              disabled={pinging}
              className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded-full text-xs font-semibold bg-primary-500/15 text-primary-700 dark:text-primary-300 border border-primary-500/25 hover:bg-primary-500/25 transition-colors"
            >
              <Play className="w-3.5 h-3.5" />
              {pinging ? "Testing /v1/models..." : "Test /v1/models Live"}
            </button>
            <button
              type="button"
              onClick={fetchStats}
              className="p-2 rounded-full border border-neutral-200/80 dark:border-neutral-700/80 bg-white/80 dark:bg-neutral-800/80 hover:bg-neutral-100 dark:hover:bg-neutral-700 transition-colors"
              title="Refresh server stats"
            >
              <RefreshCw className="w-4 h-4 text-neutral-500" />
            </button>
          </div>
        </div>
      </header>

      <div className="p-6 space-y-6">
        {pingResult && (
          <div className="flex items-center gap-2 px-4 py-2.5 rounded-2xl m3-card-tonal text-xs font-medium text-primary-700 dark:text-primary-300">
            <CheckCircle2 className="w-4 h-4 flex-shrink-0" />
            <span>{pingResult}</span>
          </div>
        )}

        {/* M3 Status Cards */}
        <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
          <div className="p-4 m3-card">
            <div className="text-xs font-medium text-neutral-500 mb-1">Local OpenAI Base URL</div>
            <div className="font-mono text-sm font-semibold text-neutral-900 dark:text-white flex items-center justify-between">
              <span>{baseUrl}</span>
              <span className="inline-flex items-center gap-1 px-2.5 py-0.5 rounded-full text-[10px] font-semibold bg-primary-500/15 text-primary-700 dark:text-primary-300">
                Listening
              </span>
            </div>
            {loadedObj?.models_dir && (
              <div className="text-[11px] text-neutral-400 mt-1.5 truncate" title={loadedObj.models_dir}>
                Models Dir: {loadedObj.models_dir}
              </div>
            )}
          </div>

          <div className="p-4 m3-card">
            <div className="text-xs font-medium text-neutral-500 mb-1 flex items-center justify-between gap-2">
              <span className="flex items-center gap-1">
                <Cpu className="w-3.5 h-3.5 text-primary-500" /> Active Loaded GGUF Model
              </span>
              <div className="flex items-center gap-1.5">
                {activeModelName && loadedObj?.gpu_active ? (
                  <span
                    data-testid="server-gpu-active-badge"
                    title={gpuLayersTooltip}
                    className="inline-flex items-center gap-1 px-2 py-0.5 rounded-full text-[10px] font-semibold border bg-emerald-50 dark:bg-emerald-500/15 text-emerald-700 dark:text-emerald-300 border-emerald-200 dark:border-emerald-500/30"
                  >
                    <span className="w-1.5 h-1.5 rounded-full bg-emerald-500 shrink-0" />
                    {backendLabel ? `GPU Active · ${backendLabel}` : "GPU Active"}
                  </span>
                ) : activeModelName && loadedObj?.cpu_fallback ? (
                  <span
                    data-testid="server-cpu-fallback-badge"
                    title={loadedObj?.fallback_reason || "GPU offload failed — running on CPU"}
                    className="inline-flex items-center gap-1 px-2 py-0.5 rounded-full text-[10px] font-semibold border bg-amber-50 dark:bg-amber-500/15 text-amber-700 dark:text-amber-300 border-amber-200 dark:border-amber-500/30"
                  >
                    CPU Fallback
                  </span>
                ) : activeModelName ? (
                  <span
                    data-testid="server-cpu-only-badge"
                    title="Running on CPU (no GPU offload active)"
                    className="inline-flex items-center gap-1 px-2 py-0.5 rounded-full text-[10px] font-semibold border bg-neutral-100 dark:bg-neutral-800 text-neutral-600 dark:text-neutral-300 border-neutral-200 dark:border-neutral-700"
                  >
                    CPU Only
                  </span>
                ) : runtimeAvailable ? (
                  gpuSupported ? (
                    <span
                      data-testid="server-gpu-ready-badge"
                      title="GPU acceleration ready — model will offload to GPU when loaded"
                      className="inline-flex items-center gap-1 px-2 py-0.5 rounded-full text-[10px] font-semibold border bg-emerald-50/70 dark:bg-emerald-500/10 text-emerald-700 dark:text-emerald-300 border-emerald-200/80 dark:border-emerald-500/25"
                    >
                      <span className="w-1.5 h-1.5 rounded-full bg-emerald-500 shrink-0" />
                      {backendLabel ? `GPU Ready · ${backendLabel}` : "GPU Ready"}
                    </span>
                  ) : (
                    <span
                      data-testid="server-cpu-ready-badge"
                      title="No supported GPU detected — model will run on CPU"
                      className="inline-flex items-center gap-1 px-2 py-0.5 rounded-full text-[10px] font-semibold border bg-neutral-100 dark:bg-neutral-800 text-neutral-600 dark:text-neutral-300 border-neutral-200 dark:border-neutral-700"
                    >
                      CPU Ready
                    </span>
                  )
                ) : null}
                {activeModelName && (
                  <button
                    type="button"
                    onClick={handleUnload}
                    disabled={unloading}
                    className="inline-flex items-center gap-1 px-2 py-0.5 rounded-full text-[10px] font-medium border border-neutral-200 dark:border-neutral-700 hover:bg-neutral-100 dark:hover:bg-neutral-800 text-neutral-600 dark:text-neutral-300"
                    title="Unload model and stop llama-server"
                  >
                    <Power className="w-2.5 h-2.5" />
                    {unloading ? "Unloading..." : "Unload"}
                  </button>
                )}
              </div>
            </div>
            <div className="text-sm font-semibold text-neutral-900 dark:text-white">
              {activeModelName || "On-demand (loads automatically on first request)"}
            </div>
            {activeModelName && (activeRuntimeId || offloadMode) && (
              <div className="flex flex-wrap items-center gap-1.5 mt-1.5">
                {activeRuntimeId && (
                  <span
                    data-testid="server-active-runtime-badge"
                    className="inline-flex items-center gap-1 px-2 py-0.5 rounded-full text-[10px] font-medium font-mono bg-primary-500/10 text-primary-700 dark:text-primary-300 border border-primary-500/20"
                  >
                    {activeRuntimeId}
                  </span>
                )}
                {offloadMode && (
                  <span
                    data-testid="server-offload-mode-badge"
                    title={`Offload mode: ${offloadMode}`}
                    className={cn(
                      "inline-flex items-center gap-1 px-2 py-0.5 rounded-full text-[10px] font-medium border",
                      OFFLOAD_MODE_META[offloadMode]?.tone ||
                        "bg-neutral-100 dark:bg-neutral-800 text-neutral-600 dark:text-neutral-300 border-neutral-200 dark:border-neutral-700"
                    )}
                  >
                    {OFFLOAD_MODE_META[offloadMode]?.label ?? offloadMode}
                    <code className="font-mono opacity-75">({offloadMode})</code>
                  </span>
                )}
                {typeof loadedObj?.last_benchmark?.tokens_per_second === "number" && (
                  <span
                    data-testid="server-last-benchmark-badge"
                    className="inline-flex items-center gap-1 px-2 py-0.5 rounded-full text-[10px] font-semibold bg-primary-500/12 text-primary-700 dark:text-primary-300 border border-primary-500/25 tabular-nums"
                  >
                    {loadedObj.last_benchmark.tokens_per_second.toFixed(1)} tok/s
                    {loadedObj.last_benchmark.speed_label
                      ? ` · ${loadedObj.last_benchmark.speed_label}`
                      : ""}
                  </span>
                )}
              </div>
            )}
            <div className="text-[11px] text-neutral-400 mt-1.5 flex flex-wrap items-center justify-between gap-2">
              <span>
                llama-server ({runtimeBackend}): {runtimeAvailable ? "Installed & Ready" : "Not installed"}
              </span>
              {!runtimeAvailable && (
                <button
                  type="button"
                  onClick={() => handleInstallRuntime("llama-server")}
                  disabled={installingRuntime}
                  className="inline-flex items-center gap-1 px-2.5 py-0.5 rounded-full text-[10px] font-semibold bg-primary-500/15 text-primary-700 dark:text-primary-300 border border-primary-500/25 hover:bg-primary-500/25"
                >
                  <Download className="w-2.5 h-2.5" />
                  {installingRuntime ? "Installing..." : "Install llama-server"}
                </button>
              )}
            </div>
            {runtimeInstallMsg && (
              <div className="text-[11px] text-primary-600 dark:text-primary-400 mt-1 truncate" title={runtimeInstallMsg}>
                {runtimeInstallMsg}
              </div>
            )}
          </div>

          <div className="p-4 m3-card">
            <div className="text-xs font-medium text-neutral-500 mb-1">Active Context Window</div>
            <div className="text-sm font-semibold text-neutral-900 dark:text-white">
              {activeContextWindow
                ? `${activeContextWindow.toLocaleString()} tokens`
                : "Dynamic (Auto-sized by Hardware Fit Engine)"}
            </div>
            <div className="text-[11px] text-neutral-400 mt-1.5">
              Supports Chat, Tool Calling (GBNF) & FIM Code Completion
            </div>
          </div>
        </div>

        {/* Managed Inference Runtimes */}
        <div className="p-5 m3-card space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div>
              <h2 className="text-sm font-semibold text-neutral-900 dark:text-white flex items-center gap-2">
                <Zap className="w-4 h-4 text-primary-500" />
                Managed Inference Runtimes
              </h2>
              <p className="text-xs text-neutral-500 dark:text-neutral-400 mt-0.5">
                Auto-managed local engines with strict per-model compatibility gating and single-process VRAM mutual exclusion.
              </p>
            </div>
            <div className="flex flex-col items-end gap-1">
              <div className="flex items-center gap-2">
                <span className="text-[11px] font-medium text-neutral-500 dark:text-neutral-400">
                  Default Runtime
                </span>
                <div
                  role="group"
                  aria-label="Default Runtime"
                  className="inline-flex flex-wrap items-center gap-1 p-1 rounded-2xl bg-neutral-100/80 dark:bg-neutral-950/70 border border-neutral-200/70 dark:border-neutral-800"
                >
                  {(
                    [
                      { value: "auto", label: "Auto" },
                      { value: "llama-server", label: "llama-server" },
                      { value: "strata", label: "Strata (when compatible)" },
                    ] as const
                  ).map((opt) => (
                    <button
                      key={opt.value}
                      type="button"
                      disabled={savingDefaultRuntime}
                      onClick={() => handleDefaultRuntimeChange(opt.value)}
                      className={cn(
                        "px-3 py-1 rounded-xl text-xs font-medium transition-all disabled:opacity-60",
                        defaultRuntimeMode === opt.value
                          ? "bg-primary-500/15 text-primary-700 dark:text-primary-300 shadow-sm ring-1 ring-primary-500/25"
                          : "text-neutral-600 dark:text-neutral-400 hover:text-neutral-900 dark:hover:text-neutral-200"
                      )}
                    >
                      {opt.label}
                    </button>
                  ))}
                </div>
              </div>
              {runtimeConfigError && (
                <span className="text-[11px] text-red-500">{runtimeConfigError}</span>
              )}
            </div>
          </div>

          <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
            {managedRuntimes.map((rt) => {
              const rtId = rt.runtime_id as RuntimeId;
              const isInstalling = Boolean(installingRuntimes[rtId]);
              const installMsg = runtimeInstallMsgs[rtId];
              const rtComputeLabel = formatComputeBackendLabel(
                rt.backend || rt.recommended_backend
              );
              const capEntries = RUNTIME_CAPABILITY_LABELS.filter(
                ({ key }) => rt.capabilities?.[key]
              );

              return (
                <div
                  key={rt.runtime_id}
                  data-testid={`runtime-card-${rt.runtime_id}`}
                  className="p-4 rounded-xl border border-neutral-200/80 dark:border-neutral-800 bg-neutral-50/60 dark:bg-neutral-950/50 flex flex-col gap-3"
                >
                  <div className="flex flex-wrap items-start justify-between gap-2">
                    <div>
                      <div className="flex items-center gap-2 flex-wrap">
                        <span className="text-sm font-semibold text-neutral-900 dark:text-white">
                          {rt.shortLabel}
                        </span>
                        <span className="text-[11px] text-neutral-500 dark:text-neutral-400">
                          ({rt.subtitle})
                        </span>
                        {rtComputeLabel && (
                          <span className="px-2 py-0.5 rounded-full text-[10px] font-semibold bg-primary-500/12 text-primary-700 dark:text-primary-300 border border-primary-500/20">
                            {rtComputeLabel}
                          </span>
                        )}
                      </div>
                      {rt.tag && (
                        <div className="text-[11px] text-neutral-400 mt-0.5 font-mono truncate" title={rt.binary_path || undefined}>
                          Release {rt.tag}
                        </div>
                      )}
                    </div>

                    <div className="flex items-center gap-2">
                      {rt.running ? (
                        <span className="inline-flex items-center gap-1 px-2.5 py-0.5 rounded-full text-[10px] font-semibold bg-emerald-50 dark:bg-emerald-500/15 text-emerald-700 dark:text-emerald-300 border border-emerald-200 dark:border-emerald-500/30">
                          <span className="w-1.5 h-1.5 rounded-full bg-emerald-500 animate-pulse" />
                          Running
                        </span>
                      ) : rt.available ? (
                        <span className="inline-flex items-center gap-1 px-2.5 py-0.5 rounded-full text-[10px] font-semibold bg-emerald-50/70 dark:bg-emerald-500/10 text-emerald-700 dark:text-emerald-300 border border-emerald-200/80 dark:border-emerald-500/25">
                          Installed &amp; Ready
                        </span>
                      ) : (
                        <span className="inline-flex items-center gap-1 px-2.5 py-0.5 rounded-full text-[10px] font-semibold bg-neutral-100 dark:bg-neutral-800 text-neutral-600 dark:text-neutral-300 border border-neutral-200 dark:border-neutral-700">
                          Not installed
                        </span>
                      )}

                      {!rt.available && (
                        <button
                          type="button"
                          onClick={() => handleInstallRuntime(rtId, rt.recommended_backend)}
                          disabled={isInstalling}
                          className="inline-flex items-center gap-1 px-2.5 py-1 rounded-full text-[11px] font-semibold bg-primary-500/15 text-primary-700 dark:text-primary-300 border border-primary-500/25 hover:bg-primary-500/25 disabled:opacity-60 transition-colors"
                        >
                          <Download className="w-3 h-3" />
                          {isInstalling ? "Installing..." : rt.installButtonLabel}
                        </button>
                      )}
                    </div>
                  </div>

                  {capEntries.length > 0 && (
                    <div className="flex flex-wrap gap-1.5">
                      {capEntries.map(({ key, label }) => (
                        <span
                          key={key}
                          className="px-2 py-0.5 rounded-full text-[10px] font-medium bg-white dark:bg-neutral-900 text-neutral-600 dark:text-neutral-300 border border-neutral-200/80 dark:border-neutral-800"
                        >
                          {label}
                        </span>
                      ))}
                    </div>
                  )}

                  {installMsg && (
                    <div
                      className="text-[11px] text-primary-600 dark:text-primary-400 truncate"
                      title={installMsg}
                    >
                      {installMsg}
                    </div>
                  )}
                  {!installMsg && rt.last_error && (
                    <div
                      className="text-[11px] text-amber-600 dark:text-amber-400 truncate"
                      title={rt.last_error}
                    >
                      {rt.last_error}
                    </div>
                  )}
                </div>
              );
            })}
          </div>
        </div>

        {/* IDE & SDK Snippets */}
        <div className="p-5 m3-card">
          <div className="flex flex-wrap items-center justify-between gap-2 mb-3">
            <h2 className="text-sm font-semibold text-neutral-900 dark:text-white flex items-center gap-2">
              <Code2 className="w-4 h-4 text-primary-500" />
              1-Click IDE & SDK Configuration Snippets
            </h2>
            <div className="inline-flex flex-wrap items-center gap-1 p-1 rounded-2xl bg-neutral-100/80 dark:bg-neutral-950/70 border border-neutral-200/70 dark:border-neutral-800">
              {(["continue", "cursor", "spark_cline", "python", "curl"] as const).map((k) => (
                <button
                  key={k}
                  type="button"
                  onClick={() => setActiveSnippet(k)}
                  className={cn(
                    "px-3 py-1 rounded-xl text-xs font-medium transition-all",
                    activeSnippet === k
                      ? "bg-primary-500/15 text-primary-700 dark:text-primary-300 shadow-sm ring-1 ring-primary-500/25"
                      : "text-neutral-600 dark:text-neutral-400 hover:text-neutral-900 dark:hover:text-neutral-200"
                  )}
                >
                  {k === "continue"
                    ? "Continue.dev"
                    : k === "cursor"
                      ? "Cursor / Aider"
                      : k === "spark_cline"
                        ? "Hey Spark / Cline"
                        : k === "python"
                          ? "Python SDK"
                          : "cURL"}
                </button>
              ))}
            </div>
          </div>
        <div className="text-xs text-neutral-500 dark:text-neutral-400 mb-2">
          {snippets[activeSnippet].label}
        </div>
        <div className="relative">
          <pre className="p-4 rounded-xl bg-neutral-950 text-neutral-100 font-mono text-xs overflow-x-auto">
            {snippets[activeSnippet].code}
          </pre>
          <button
            type="button"
            onClick={() => copySnippet(activeSnippet, snippets[activeSnippet].code)}
            className="absolute top-3 right-3 inline-flex items-center gap-1 px-2.5 py-1 rounded-md bg-neutral-800 hover:bg-neutral-700 text-neutral-200 text-xs"
          >
            {copiedId === activeSnippet ? (
              <>
                <Check className="w-3.5 h-3.5 text-emerald-400" /> Copied
              </>
            ) : (
              <>
                <Copy className="w-3.5 h-3.5" /> Copy
              </>
            )}
          </button>
        </div>
      </div>

      {/* Interactive /v1 Live Inference Playground */}
      <div className="p-5 rounded-xl bg-white dark:bg-neutral-900 border border-neutral-200 dark:border-neutral-800 space-y-3">
        <div className="flex items-center justify-between">
          <h2 className="text-sm font-semibold text-neutral-900 dark:text-white flex items-center gap-2">
            <Play className="w-4 h-4 text-emerald-500" />
            Interactive <code className="font-mono text-xs">/v1/chat/completions</code> Sandbox
          </h2>
          <span className="text-[11px] font-mono text-neutral-400">
            Target: {modelId}
          </span>
        </div>
        <div className="flex flex-col sm:flex-row gap-2">
          <input
            type="text"
            value={testPrompt}
            onChange={(e) => setTestPrompt(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === "Enter") runLiveChatCompletionTest();
            }}
            placeholder="Send a test prompt to /v1/chat/completions..."
            className="flex-1 px-3 py-2 rounded-lg border border-neutral-200 dark:border-neutral-700 bg-neutral-50 dark:bg-neutral-800 text-xs text-neutral-900 dark:text-white focus:outline-none focus:ring-2 focus:ring-primary-500/40"
          />
          <button
            type="button"
            onClick={runLiveChatCompletionTest}
            disabled={testingChat || !testPrompt.trim()}
            className="inline-flex items-center justify-center gap-1.5 px-4 py-2 rounded-lg text-xs font-medium bg-primary-500 hover:bg-primary-600 text-on-primary disabled:opacity-50 transition-colors"
          >
            <Play className="w-3.5 h-3.5" />
            {testingChat ? "Running..." : "Send /v1 Request"}
          </button>
        </div>
        {testChatOutput && (
          <div className="p-3.5 rounded-xl bg-neutral-950 text-neutral-100 text-xs font-mono space-y-1.5">
            <div className="flex items-center justify-between text-[11px] text-neutral-400 border-b border-neutral-800 pb-1.5">
              <span>Model: {testChatOutput.model}</span>
              <span className="text-emerald-400">{testChatOutput.latencyMs} ms</span>
            </div>
            <div className="whitespace-pre-wrap leading-relaxed text-neutral-200">
              {testChatOutput.reply}
            </div>
          </div>
        )}
      </div>

      {/* Live Request Log */}
      <div className="p-5 m3-card">
        <h2 className="text-sm font-semibold text-neutral-900 dark:text-white flex items-center gap-2 mb-3">
          <Terminal className="w-4 h-4 text-primary-500" />
          Live <code className="font-mono text-xs">/v1</code> Request Telemetry Stream
        </h2>
        {!stats?.recent_requests || stats.recent_requests.length === 0 ? (
          <div className="text-center py-8 text-xs text-neutral-500 border border-dashed border-neutral-200 dark:border-neutral-800 rounded-2xl">
            No <code className="font-mono">/v1</code> inference requests recorded yet. Connect Cursor, Continue.dev, or run the cURL snippet above to watch real-time token/sec speed and latency here.
          </div>
        ) : (
          <div className="divide-y divide-neutral-100 dark:divide-neutral-800">
            {stats.recent_requests.map((req, idx) => (
              <div key={idx} className="flex items-center justify-between py-2.5 text-xs">
                <div className="flex items-center gap-3">
                  <span className="font-mono font-semibold text-primary-600 dark:text-primary-400">
                    {req.endpoint}
                  </span>
                  <span className="font-medium text-neutral-900 dark:text-white">
                    {req.model}
                  </span>
                </div>
                <div className="flex items-center gap-4 text-neutral-500 tabular-nums">
                  <span>{req.prompt_tokens} in / {req.completion_tokens} out</span>
                  <span>{req.tokens_per_second ?? req.tps ?? 0} tok/s</span>
                  <span>{req.latency_ms} ms</span>
                </div>
              </div>
            ))}
          </div>
        )}
      </div>
      </div>
    </div>
  );
}
