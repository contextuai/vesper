/**
 * SPEC-15 & SPEC-09: Context Window Usage Meter & Local Model Warmth Pill
 *
 * Displays estimated active context tokens vs model context window in Chat
 * (`~1.4k / 32k ctx`) with a visual warning when approaching truncation threshold,
 * plus 1-click Preload into RAM/VRAM for local GGUF models.
 */
import { useState, useEffect, useMemo } from "react";
import { Cpu, Zap, AlertTriangle, Loader2, CheckCircle2 } from "lucide-react";
import { cn } from "@/lib/utils";
import type { ChatMessage } from "@/types/chat";
import type { ModelConfig } from "@/lib/api/models-client";
import {
  formatComputeBackendLabel,
  getLoadedModel,
  preloadLocalModel,
  type LoadedModelStatus,
} from "@/lib/api/local-models-client";

interface ContextMeterProps {
  messages: ChatMessage[];
  draftInput: string;
  selectedModel: ModelConfig | null;
}

function estimateTokens(text: string): number {
  if (!text) return 0;
  // Standard ~4 chars/token heuristic for English/code
  return Math.ceil(text.length / 4);
}

function formatTokenCount(n: number): string {
  if (n >= 1000) {
    return `${(n / 1000).toFixed(n >= 10000 ? 0 : 1)}k`;
  }
  return String(n);
}

export function ContextMeter({
  messages,
  draftInput,
  selectedModel,
}: ContextMeterProps) {
  const [loadedStatus, setLoadedStatus] = useState<LoadedModelStatus | null>(null);
  const [preloading, setPreloading] = useState(false);

  const isLocal = useMemo(() => {
    if (!selectedModel) return false;
    return (
      selectedModel.provider?.toLowerCase() === "local" ||
      selectedModel.id.startsWith("local:") ||
      selectedModel.id.startsWith("local-")
    );
  }, [selectedModel]);

  useEffect(() => {
    let mounted = true;
    if (!isLocal) {
      setLoadedStatus(null);
      return;
    }
    getLoadedModel()
      .then((res) => {
        if (mounted) setLoadedStatus(res);
      })
      .catch(() => {});
    return () => {
      mounted = false;
    };
  }, [isLocal, selectedModel?.id, messages.length]);

  const cleanSelectedId = selectedModel?.id.replace(/^local:/, "") ?? "";
  const loadedModelId = loadedStatus?.model_id ?? null;
  const isWarm =
    isLocal &&
    !!loadedStatus?.loaded &&
    !!loadedModelId &&
    (loadedModelId === cleanSelectedId ||
      loadedModelId === selectedModel?.id ||
      cleanSelectedId.includes(loadedModelId));

  const usedTokens = useMemo(() => {
    let total = estimateTokens(draftInput);
    for (const m of messages) {
      total += estimateTokens(m.content || "");
      if (m.reasoning) total += estimateTokens(m.reasoning);
    }
    // Add system prompt / overhead buffer when conversation has started
    if (messages.length > 0) total += 250;
    return total;
  }, [messages, draftInput]);

  const maxContext = useMemo(() => {
    if (isWarm && loadedStatus?.n_ctx && loadedStatus.n_ctx > 0) {
      return loadedStatus.n_ctx;
    }
    const raw =
      (selectedModel as unknown as { context_window?: number })?.context_window ||
      (selectedModel as unknown as { max_tokens?: number })?.max_tokens ||
      32768;
    const numeric = Number(raw);
    return Number.isFinite(numeric) && numeric >= 256 ? numeric : 32768;
  }, [isWarm, loadedStatus?.n_ctx, selectedModel]);

  const ratio = Math.min(1, usedTokens / maxContext);
  const pct = Math.round(ratio * 100);
  const isNearLimit = ratio >= 0.8;
  const isWarning = ratio >= 0.6 && ratio < 0.8;
  const isCpuFallback = Boolean(isWarm && loadedStatus?.cpu_fallback);
  const isGpuActive = Boolean(isWarm && loadedStatus?.gpu_active);
  const isCpuActive = Boolean(isWarm && !loadedStatus?.gpu_active && !isCpuFallback);
  const isGpuReady = Boolean(!isWarm && loadedStatus?.gpu_offload_supported);
  const backendLabel = formatComputeBackendLabel(loadedStatus?.runtime_backend);
  const offloadTooltip =
    loadedStatus?.n_gpu_layers === -1
      ? "all layers offloaded"
      : typeof loadedStatus?.n_gpu_layers === "number" && loadedStatus.n_gpu_layers > 0
        ? `${loadedStatus.n_gpu_layers} layers offloaded`
        : "GPU offload active";

  const handlePreload = async () => {
    if (!selectedModel || preloading) return;
    setPreloading(true);
    try {
      const res = await preloadLocalModel(selectedModel.id);
      const fresh = await getLoadedModel().catch(() => null);
      if (fresh) {
        setLoadedStatus(fresh);
      } else {
        setLoadedStatus({
          loaded: true,
          model_id: res.model_id || cleanSelectedId,
          n_ctx: res.context_window,
        });
      }
    } catch {
      // ignore if llama-cpp not installed in test env
    } finally {
      setPreloading(false);
    }
  };

  return (
    <div className="flex items-center gap-2">
      {/* Local GGUF Warmth / Preload Pill */}
      {isLocal && selectedModel && (
        <button
          type="button"
          onClick={handlePreload}
          disabled={preloading || isWarm}
          title={
            isWarm
              ? `${selectedModel.name} is warm in RAM/VRAM — zero cold-start delay`
              : "Click to preload GGUF weights into RAM/VRAM before sending your first message"
          }
          className={cn(
            "inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full text-[11px] font-medium border transition-colors",
            isWarm
              ? "bg-emerald-50 dark:bg-emerald-500/10 text-emerald-700 dark:text-emerald-300 border-emerald-200 dark:border-emerald-500/25 cursor-default"
              : "bg-neutral-100 dark:bg-neutral-800 text-neutral-600 dark:text-neutral-300 border-neutral-200 dark:border-neutral-700 hover:border-primary-400"
          )}
        >
          {preloading ? (
            <>
              <Loader2 className="w-3 h-3 animate-spin text-primary-500" />
              <span>Loading GGUF...</span>
            </>
          ) : isWarm ? (
            <>
              <CheckCircle2 className="w-3 h-3 text-emerald-500" />
              <span>{isGpuActive ? "Warm in VRAM" : "Warm in RAM"}</span>
            </>
          ) : (
            <>
              <Zap className="w-3 h-3 text-amber-500" />
              <span>Preload Model</span>
            </>
          )}
        </button>
      )}

      {/* Compute Accelerator Badge (GPU Active / GPU Ready / CPU Fallback / CPU) */}
      {isLocal && isGpuActive && (
        <span
          data-testid="gpu-active-badge"
          title={`Running on GPU${backendLabel ? ` (${backendLabel})` : ""} — ${offloadTooltip}`}
          className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full text-[11px] font-medium border bg-emerald-50 dark:bg-emerald-500/15 text-emerald-700 dark:text-emerald-300 border-emerald-200 dark:border-emerald-500/30"
        >
          <span className="w-1.5 h-1.5 rounded-full bg-emerald-500 shrink-0" />
          <span>{backendLabel ? `GPU · ${backendLabel}` : "GPU"}</span>
        </span>
      )}

      {/* CPU Fallback Badge */}
      {isLocal && isCpuFallback && (
        <span
          data-testid="cpu-fallback-badge"
          title={
            loadedStatus?.fallback_reason
              ? `CPU Fallback: ${loadedStatus.fallback_reason}`
              : "GPU offload failed or was unavailable — running on CPU"
          }
          className="inline-flex items-center gap-1 px-2.5 py-1 rounded-full text-[11px] font-medium border bg-amber-50 dark:bg-amber-500/15 text-amber-700 dark:text-amber-300 border-amber-200 dark:border-amber-500/30"
        >
          <AlertTriangle className="w-3 h-3 text-amber-500 shrink-0" />
          <span>CPU Fallback</span>
        </span>
      )}

      {/* Active CPU-only Badge */}
      {isLocal && isCpuActive && (
        <span
          data-testid="cpu-active-badge"
          title="Running on CPU (no GPU offload active)"
          className="inline-flex items-center gap-1 px-2.5 py-1 rounded-full text-[11px] font-medium border bg-neutral-100 dark:bg-neutral-800 text-neutral-600 dark:text-neutral-300 border-neutral-200 dark:border-neutral-700"
        >
          <Cpu className="w-3 h-3 text-neutral-500 shrink-0" />
          <span>CPU</span>
        </span>
      )}

      {/* Idle Readiness Badge */}
      {isLocal && !isWarm && loadedStatus && (
        isGpuReady ? (
          <span
            data-testid="gpu-ready-badge"
            title="GPU acceleration ready — model will offload to GPU when loaded"
            className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full text-[11px] font-medium border bg-emerald-50/70 dark:bg-emerald-500/10 text-emerald-700 dark:text-emerald-300 border-emerald-200/80 dark:border-emerald-500/25"
          >
            <span className="w-1.5 h-1.5 rounded-full bg-emerald-500 shrink-0" />
            <span>{backendLabel ? `GPU Ready · ${backendLabel}` : "GPU Ready"}</span>
          </span>
        ) : (
          <span
            data-testid="cpu-ready-badge"
            title="No supported GPU detected — model will run on CPU"
            className="inline-flex items-center gap-1 px-2.5 py-1 rounded-full text-[11px] font-medium border bg-neutral-100 dark:bg-neutral-800 text-neutral-600 dark:text-neutral-300 border-neutral-200 dark:border-neutral-700"
          >
            <Cpu className="w-3 h-3 text-neutral-500 shrink-0" />
            <span>CPU Mode</span>
          </span>
        )
      )}

      {/* Context Window Usage Pill */}
      <div
        className={cn(
          "inline-flex items-center gap-2 px-2.5 py-1 rounded-full text-[11px] font-medium border transition-colors",
          isNearLimit
            ? "bg-red-50 dark:bg-red-500/15 text-red-700 dark:text-red-300 border-red-200 dark:border-red-500/30"
            : isWarning
              ? "bg-amber-50 dark:bg-amber-500/15 text-amber-700 dark:text-amber-300 border-amber-200 dark:border-amber-500/30"
              : "bg-neutral-50 dark:bg-neutral-800/80 text-neutral-600 dark:text-neutral-400 border-neutral-200 dark:border-neutral-700"
        )}
        title={`Estimated context usage: ~${usedTokens.toLocaleString()} of ${maxContext.toLocaleString()} tokens (${pct}%).${
          loadedStatus?.n_ctx_reduced
            ? " Context window was reduced during model load to fit available memory."
            : ""
        }${
          isNearLimit
            ? " Context window is over 80% full — older messages may be truncated."
            : ""
        }`}
      >
        {isNearLimit ? (
          <AlertTriangle className="w-3 h-3 text-red-500 shrink-0" />
        ) : (
          <Cpu className="w-3 h-3 text-neutral-400 shrink-0" />
        )}
        <span className="tabular-nums">
          {formatTokenCount(usedTokens)} / {formatTokenCount(maxContext)} ctx
        </span>
        <div className="w-10 h-1.5 rounded-full bg-neutral-200 dark:bg-neutral-700 overflow-hidden">
          <div
            className={cn(
              "h-full rounded-full transition-all duration-300",
              isNearLimit
                ? "bg-red-500"
                : isWarning
                  ? "bg-amber-500"
                  : "bg-emerald-500"
            )}
            style={{ width: `${Math.max(4, pct)}%` }}
          />
        </div>
      </div>
    </div>
  );
}
