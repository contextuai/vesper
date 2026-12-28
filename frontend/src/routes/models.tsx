import { useState, useEffect, useCallback, useRef } from "react";
import { Link, useNavigate } from "react-router-dom";
import { cn } from "@/lib/utils";
import {
  Download,
  Trash2,
  Check,
  HardDrive,
  Cpu,
  Search,
  Star,
  Loader2,
  X,
  ExternalLink,
  MessageSquare,
  Brain,
  Code,
  Palette,
  Globe,
  Eye,
  AlertTriangle,
  RefreshCw,
  Zap,
  Gauge,
  ArrowRight,
  ArrowUpDown,
  LayoutGrid,
  List,
  Filter,
} from "lucide-react";
import {
  getCatalog,
  getInstalledModels,
  getSystemInfo,
  getHardwareProfile,
  getLoadedModel,
  getManagedRuntimes,
  updateRuntimeConfig,
  preloadLocalModel,
  benchmarkLocalModel,
  refreshModelCatalog,
  downloadModel,
  getActiveDownloads,
  cancelDownload,
  deleteModel,
  syncLocalModels,
  listHfRepoGgufFiles,
  searchHfGgufModels,
  importLocalGguf,
  type CatalogModel,
  type InstalledModel,
  type SystemInfo,
  type DiskUsage,
  type DownloadProgress,
  type HardwareProfile,
  type HfRepoFile,
  type HfSearchModel,
  type RuntimeId,
  type RuntimesOverviewResponse,
  type BenchmarkResult,
} from "@/lib/api/local-models-client";
import { getApiBaseUrl, getSidecarToken } from "@/lib/transport";
import { isHuggingFaceUrl, parseHuggingFaceInput } from "@/lib/hf-url";
import { useBackendStatus } from "@/contexts/backend-status-context";
import { BackendWaiting } from "@/components/backend-waiting";
import { Dialog } from "@/components/ui/dialog";
import { CloudProvidersTab } from "@/components/cloud-providers/cloud-providers-tab";

// ── Constants ────────────────────────────────────────────────────────────

const CATEGORY_ICONS: Record<string, React.ElementType> = {
  general: MessageSquare,
  reasoning: Brain,
  recursive: RefreshCw,
  coding: Code,
  creative: Palette,
  multilingual: Globe,
  vision: Eye,
};

const QUALITY_COLORS: Record<string, string> = {
  basic: "bg-neutral-100 text-neutral-600 dark:bg-neutral-700 dark:text-neutral-300",
  good: "bg-blue-100 text-blue-700 dark:bg-blue-500/20 dark:text-blue-400",
  great: "bg-purple-100 text-purple-700 dark:bg-purple-500/20 dark:text-purple-400",
  best: "bg-amber-100 text-amber-700 dark:bg-amber-500/20 dark:text-amber-400",
};

const SPEED_LABELS: Record<string, string> = {
  fast: "Fast",
  medium: "Medium",
  slow: "Slow",
};

const QUANT_TOOLTIPS: Record<string, string> = {
  Q4_K_M: "Q4_K_M — Sweet-spot 4-bit quantization: ~99% of FP16 quality at 1/3 the RAM/VRAM.",
  Q4_K_XL: "Q4_K_XL — Unsloth Dynamic 2.0 4-bit quantization with extra precision on sensitive layers.",
  Q4_K_S: "Q4_K_S — Compact 4-bit quantization for tighter RAM/VRAM budgets.",
  Q5_K_M: "Q5_K_M — High-precision 5-bit quantization with minimal perplexity loss.",
  Q5_K_XL: "Q5_K_XL — Unsloth Dynamic 2.0 5-bit quantization for near-FP16 fidelity.",
  Q6_K: "Q6_K — Near-lossless 6-bit quantization for high-VRAM machines.",
  Q6_K_XL: "Q6_K_XL — Unsloth Dynamic 2.0 6-bit quantization for high-VRAM machines.",
  Q8_0: "Q8_0 — Maximum 8-bit GGUF precision, virtually indistinguishable from original weights.",
  Q8_K_XL: "Q8_K_XL — Unsloth Dynamic 2.0 8-bit quantization for maximum local precision.",
};

type Tab = "discover" | "installed" | "cloud";

const PROVIDER_ALIASES: Record<string, string> = {
  "alibaba qwen": "Qwen",
  alibaba: "Qwen",
  qwen: "Qwen",
  mistral: "Mistral AI",
  "mistral ai": "Mistral AI",
  mistralai: "Mistral AI",
  meta: "Meta",
  "meta ai": "Meta",
  "meta-models": "Meta",
  "meta-llama": "Meta",
  google: "Google",
  "google deepmind": "Google",
  microsoft: "Microsoft",
  deepseek: "DeepSeek",
  "deepseek-ai": "DeepSeek",
  openai: "OpenAI",
  nvidia: "NVIDIA",
  "zai-org": "Zhipu AI",
  thudm: "Zhipu AI",
  zhipu: "Zhipu AI",
  "zhipu ai": "Zhipu AI",
  moonshotai: "Moonshot AI",
  "moonshot ai": "Moonshot AI",
  baidu: "Baidu",
  paddlepaddle: "Baidu",
  stabilityai: "Stability AI",
  "stability ai": "Stability AI",
  recursivesi: "RecursiveSI",
  sakanaai: "Sakana AI",
  sakana: "Sakana AI",
  "ibm-granite": "IBM",
  ibm: "IBM",
  coherelabs: "Cohere",
  cohereforai: "Cohere",
  cohere: "Cohere",
  minimaxai: "MiniMax",
  minimax: "MiniMax",
  huggingfacetb: "HuggingFace",
  huggingface: "HuggingFace",
  liquidai: "Liquid AI",
  "liquid ai": "Liquid AI",
  allenai: "AI2",
  ai2: "AI2",
  "stepfun-ai": "StepFun",
  stepfun: "StepFun",
  internlm: "InternLM",
  nousresearch: "Nous Research",
  "nous research": "Nous Research",
  tiiuae: "TII",
  tii: "TII",
  "lgai-exaone": "LG AI Research",
  "lg ai research": "LG AI Research",
  "arcee-ai": "Arcee AI",
  "arcee ai": "Arcee AI",
  upstage: "Upstage",
  "01-ai": "01.AI",
  "01.ai": "01.AI",
};

function normalizeProviderLabel(provider?: string): string {
  const trimmed = (provider ?? "").trim();
  if (!trimmed) return "Other";
  return PROVIDER_ALIASES[trimmed.toLowerCase()] ?? trimmed;
}

// ── RAM indicator ────────────────────────────────────────────────────────

function RamIndicator({ required, systemRam }: { required: number; systemRam: number }) {
  const fits = required <= systemRam;
  const tight = required > systemRam * 0.7;
  return (
    <span
      className={cn(
        "inline-flex items-center gap-1 text-[11px] font-medium px-1.5 py-0.5 rounded",
        fits && !tight && "bg-green-100 text-green-700 dark:bg-green-500/20 dark:text-green-400",
        fits && tight && "bg-yellow-100 text-yellow-700 dark:bg-yellow-500/20 dark:text-yellow-400",
        !fits && "bg-red-100 text-red-700 dark:bg-red-500/20 dark:text-red-400"
      )}
    >
      {required} GB RAM
      {!fits && <AlertTriangle className="w-3 h-3" />}
    </span>
  );
}

// ── Model Family Logo (Remote URL + Instant Offline Fallback) ────────────

const FAMILY_BADGE_COLORS: Record<string, { bg: string; text: string; abbr: string }> = {
  gemma: { bg: "bg-blue-500/15", text: "text-blue-600 dark:text-blue-400", abbr: "G" },
  gemma4: { bg: "bg-blue-500/15", text: "text-blue-600 dark:text-blue-400", abbr: "G4" },
  codegemma: { bg: "bg-blue-500/15", text: "text-blue-600 dark:text-blue-400", abbr: "CG" },
  llama: { bg: "bg-sky-500/15", text: "text-sky-600 dark:text-sky-400", abbr: "L" },
  qwen: { bg: "bg-orange-500/15", text: "text-orange-600 dark:text-orange-400", abbr: "Q" },
  qwen3: { bg: "bg-orange-500/15", text: "text-orange-600 dark:text-orange-400", abbr: "Q3" },
  "qwen3.5": { bg: "bg-orange-500/15", text: "text-orange-600 dark:text-orange-400", abbr: "Q3" },
  deepseek: { bg: "bg-indigo-500/15", text: "text-indigo-600 dark:text-indigo-400", abbr: "DS" },
  mistral: { bg: "bg-amber-500/15", text: "text-amber-600 dark:text-amber-400", abbr: "M" },
  phi: { bg: "bg-cyan-500/15", text: "text-cyan-600 dark:text-cyan-400", abbr: "Φ" },
  smollm: { bg: "bg-yellow-500/15", text: "text-yellow-600 dark:text-yellow-400", abbr: "S" },
  baidu: { bg: "bg-blue-500/15", text: "text-blue-600 dark:text-blue-400", abbr: "ER" },
  stability: { bg: "bg-violet-500/15", text: "text-violet-600 dark:text-violet-400", abbr: "ST" },
  recursive: { bg: "bg-indigo-500/15", text: "text-indigo-600 dark:text-indigo-400", abbr: "RS" },
  sakana: { bg: "bg-rose-500/15", text: "text-rose-600 dark:text-rose-400", abbr: "SK" },
  liquid: { bg: "bg-neutral-500/15", text: "text-neutral-700 dark:text-neutral-300", abbr: "LF" },
  allenai: { bg: "bg-pink-500/15", text: "text-pink-600 dark:text-pink-400", abbr: "AI2" },
  nous: { bg: "bg-neutral-500/15", text: "text-neutral-700 dark:text-neutral-300", abbr: "NH" },
  tii: { bg: "bg-teal-500/15", text: "text-teal-600 dark:text-teal-400", abbr: "F3" },
  lgai: { bg: "bg-rose-500/15", text: "text-rose-600 dark:text-rose-400", abbr: "EX" },
  arcee: { bg: "bg-purple-500/15", text: "text-purple-600 dark:text-purple-400", abbr: "AR" },
  upstage: { bg: "bg-indigo-500/15", text: "text-indigo-600 dark:text-indigo-400", abbr: "UP" },
};

const LOCAL_FAMILY_LOGOS: Record<string, string> = {
  qwen: "/model-logos/qwen.svg",
  qwen3: "/model-logos/qwen.svg",
  "qwen3.5": "/model-logos/qwen.svg",
  gemma: "/model-logos/gemma.svg",
  gemma4: "/model-logos/gemma.svg",
  codegemma: "/model-logos/gemma.svg",
  llama: "/model-logos/llama.svg",
  "meta-models": "/model-logos/llama.svg",
  deepseek: "/model-logos/deepseek.svg",
  mistral: "/model-logos/mistral.svg",
  phi: "/model-logos/phi.svg",
  smollm: "/model-logos/smollm.svg",
  nvidia: "/model-logos/nvidia.svg",
  cohere: "/model-logos/cohere.svg",
  zhipu: "/model-logos/zhipu.svg",
  moonshot: "/model-logos/moonshot.svg",
  baidu: "/model-logos/baidu.svg",
  stability: "/model-logos/stability.svg",
  recursive: "/model-logos/recursive.svg",
  sakana: "/model-logos/sakana.svg",
  minimax: "/model-logos/minimax.svg",
  yi: "/model-logos/yi.svg",
  internlm: "/model-logos/internlm.svg",
  stepfun: "/model-logos/stepfun.svg",
  ibm: "/model-logos/ibm.svg",
  liquid: "/model-logos/liquid.svg",
  allenai: "/model-logos/allenai.svg",
  nous: "/model-logos/nous.svg",
  tii: "/model-logos/tii.svg",
  lgai: "/model-logos/lgai.svg",
  arcee: "/model-logos/arcee.svg",
  upstage: "/model-logos/upstage.svg",
  openai: "/model-logos/openai.svg",
  claude: "/model-logos/claude.svg",
};

function resolveUiLogoSrc(model: Pick<CatalogModel, "name" | "family" | "logo_url">): string | null {
  const fam = (model.family || "").toLowerCase();
  if (fam && LOCAL_FAMILY_LOGOS[fam]) {
    return LOCAL_FAMILY_LOGOS[fam];
  }
  const lowerName = (model.name || "").toLowerCase();
  if (lowerName.includes("recursivesi") || lowerName.includes("flint")) return LOCAL_FAMILY_LOGOS.recursive;
  if (lowerName.includes("tinyswallow") || lowerName.includes("sakana")) return LOCAL_FAMILY_LOGOS.sakana;
  if (lowerName.includes("deepseek")) return LOCAL_FAMILY_LOGOS.deepseek;
  if (lowerName.includes("hermes") || lowerName.includes("nousresearch")) return LOCAL_FAMILY_LOGOS.nous;
  if (lowerName.includes("nemotron")) return LOCAL_FAMILY_LOGOS.nvidia;
  if (lowerName.includes("ernie") || lowerName.includes("paddle")) return LOCAL_FAMILY_LOGOS.baidu;
  if (lowerName.includes("stablelm") || lowerName.includes("stable-code") || lowerName.includes("stable code")) return LOCAL_FAMILY_LOGOS.stability;
  if (lowerName.includes("kimi")) return LOCAL_FAMILY_LOGOS.moonshot;
  if (lowerName.includes("glm")) return LOCAL_FAMILY_LOGOS.zhipu;
  if (lowerName.includes("aya") || lowerName.includes("cohere")) return LOCAL_FAMILY_LOGOS.cohere;
  if (lowerName.includes("minimax")) return LOCAL_FAMILY_LOGOS.minimax;
  if (lowerName.includes("lfm") || lowerName.includes("liquid")) return LOCAL_FAMILY_LOGOS.liquid;
  if (lowerName.includes("olmo")) return LOCAL_FAMILY_LOGOS.allenai;
  if (lowerName.includes("falcon")) return LOCAL_FAMILY_LOGOS.tii;
  if (lowerName.includes("exaone")) return LOCAL_FAMILY_LOGOS.lgai;
  if (lowerName.includes("arcee") || lowerName.includes("supernova")) return LOCAL_FAMILY_LOGOS.arcee;
  if (lowerName.includes("solar") || lowerName.includes("upstage")) return LOCAL_FAMILY_LOGOS.upstage;
  if (lowerName.includes("granite")) return LOCAL_FAMILY_LOGOS.ibm;
  if (lowerName.includes("internlm")) return LOCAL_FAMILY_LOGOS.internlm;
  if (lowerName.includes("stepfun")) return LOCAL_FAMILY_LOGOS.stepfun;
  if (lowerName.includes("smollm")) return LOCAL_FAMILY_LOGOS.smollm;
  if (lowerName.includes("gpt-oss")) return LOCAL_FAMILY_LOGOS.openai;
  if (lowerName.includes("qwen") || lowerName.includes("qwq")) return LOCAL_FAMILY_LOGOS.qwen;
  if (lowerName.includes("gemma")) return LOCAL_FAMILY_LOGOS.gemma;
  if (lowerName.includes("llama") || lowerName.includes("muse glimmer") || lowerName.includes("muse-glimmer")) return LOCAL_FAMILY_LOGOS.llama;
  if (lowerName.includes("mistral") || lowerName.includes("mixtral") || lowerName.includes("devstral") || lowerName.includes("ministral")) return LOCAL_FAMILY_LOGOS.mistral;
  if (lowerName.includes("phi-") || lowerName.includes("phi4")) return LOCAL_FAMILY_LOGOS.phi;
  return model.logo_url || null;
}

function ModelLogo({
  model,
  size = "md",
}: {
  model: Pick<CatalogModel, "name" | "family" | "logo_url">;
  size?: "sm" | "md";
}) {
  const logoSrc = resolveUiLogoSrc(model);
  const [imgFailed, setImgFailed] = useState(false);
  useEffect(() => {
    setImgFailed(false);
  }, [logoSrc]);

  const fam = (model.family || "").toLowerCase();
  const badge = FAMILY_BADGE_COLORS[fam];
  const boxClass = size === "sm" ? "w-8 h-8 rounded-xl" : "w-9 h-9 rounded-xl";

  if (logoSrc && !imgFailed) {
    return (
      <div
        className={cn(
          boxClass,
          "flex items-center justify-center bg-white dark:bg-neutral-800 border border-neutral-200/80 dark:border-neutral-700/80 p-1.5 shrink-0 overflow-hidden"
        )}
      >
        <img
          src={logoSrc}
          alt={model.name}
          loading="lazy"
          onError={() => setImgFailed(true)}
          className="w-full h-full object-contain rounded-md"
        />
      </div>
    );
  }

  return (
    <div
      className={cn(
        boxClass,
        "flex items-center justify-center font-bold text-xs shrink-0",
        badge ? `${badge.bg} ${badge.text}` : "bg-primary-500/12 text-primary-600 dark:text-primary-400"
      )}
    >
      {badge ? badge.abbr : <Cpu className="w-4 h-4" />}
    </div>
  );
}

function formatDownloadSpeed(bytesPerSec?: number): string | null {
  if (!bytesPerSec || bytesPerSec <= 0) return null;
  if (bytesPerSec >= 1024 * 1024) {
    return `${(bytesPerSec / (1024 * 1024)).toFixed(1)} MB/s`;
  }
  return `${Math.round(bytesPerSec / 1024)} KB/s`;
}

function DownloadProgressBar({
  modelId,
  progress,
  onCancel,
  barWidthClass = "w-24",
}: {
  modelId: string;
  progress?: DownloadProgress;
  onCancel: (id: string) => void;
  barWidthClass?: string;
}) {
  if (progress?.status === "error") {
    return (
      <div className="flex flex-col gap-1 max-w-xs">
        <span className="text-[11px] text-red-500 font-semibold">Download failed</span>
        <span className="text-[10px] text-red-400 leading-tight">
          {progress.detail || "Unknown error"}
        </span>
      </div>
    );
  }

  if (!progress || progress.status === "starting" || progress.status === "connecting") {
    return (
      <div className="flex items-center gap-2">
        <Loader2 className="w-3.5 h-3.5 animate-spin text-primary-500" />
        <span className="text-[11px] text-neutral-500 dark:text-neutral-400">
          {progress?.status === "connecting" ? "Connecting..." : "Preparing..."}
        </span>
        <button
          type="button"
          onClick={() => onCancel(modelId)}
          className="p-1 rounded-full hover:bg-neutral-100 dark:hover:bg-neutral-800"
          title="Cancel download"
        >
          <X className="w-3.5 h-3.5 text-neutral-400" />
        </button>
      </div>
    );
  }

  const percent = Math.min(100, Math.max(0, progress.percent ?? 0));
  const speedLabel = formatDownloadSpeed(progress.speed);

  return (
    <div className="flex items-center gap-2 flex-wrap">
      <div className={cn(barWidthClass, "h-1.5 rounded-full bg-neutral-200 dark:bg-neutral-700 overflow-hidden")}>
        <div
          className="h-full rounded-full bg-primary-500 transition-all duration-300"
          style={{ width: `${percent}%` }}
        />
      </div>
      <span className="text-[11px] text-neutral-700 dark:text-neutral-200 tabular-nums font-semibold">
        {Math.round(percent)}%
      </span>
      {progress.total_mb ? (
        <span className="text-[10px] text-neutral-500 dark:text-neutral-400 tabular-nums">
          {progress.completed_mb ?? 0} / {progress.total_mb} MB
          {speedLabel ? ` · ${speedLabel}` : ""}
        </span>
      ) : speedLabel ? (
        <span className="text-[10px] text-neutral-500 dark:text-neutral-400 tabular-nums">
          {speedLabel}
        </span>
      ) : null}
      <button
        type="button"
        onClick={() => onCancel(modelId)}
        className="p-1 rounded-full hover:bg-neutral-100 dark:hover:bg-neutral-800"
        title="Cancel download"
      >
        <X className="w-3.5 h-3.5 text-neutral-400" />
      </button>
    </div>
  );
}

// ── Model Card ───────────────────────────────────────────────────────────

function MoeBadge() {
  return (
    <span
      title="Mixture-of-Experts (MoE) architecture"
      className="px-1.5 py-0.5 rounded-full text-[9px] font-bold uppercase bg-violet-500/15 text-violet-700 dark:text-violet-300 border border-violet-500/25 shrink-0"
    >
      MoE
    </span>
  );
}

function ModelCard({
  model,
  systemRam,
  downloading,
  progress,
  onDownload,
  onCancel,
  onChat,
}: {
  model: CatalogModel;
  systemRam: number;
  downloading: boolean;
  progress?: DownloadProgress;
  onDownload: (id: string) => void;
  onCancel: (id: string) => void;
  onChat: (id: string) => void;
}) {
  const quantTip =
    QUANT_TOOLTIPS[model.quantization] ||
    `${model.quantization} — GGUF quantized weights optimized for local inference.`;

  return (
    <div
      className={cn(
        "relative flex flex-col p-4 rounded-xl border bg-white dark:bg-neutral-900 transition-all",
        model.is_recommended
          ? "border-primary-300 dark:border-primary-700 ring-1 ring-primary-200 dark:ring-primary-800"
          : "border-neutral-200 dark:border-neutral-800"
      )}
    >
      {model.is_recommended && (
        <span className="absolute -top-2.5 left-3 px-2 py-0.5 text-[10px] font-bold bg-primary-500 text-on-primary rounded-full flex items-center gap-1">
          <Star className="w-3 h-3" /> Recommended
        </span>
      )}

      {/* Header */}
      <div className="flex items-start justify-between gap-2 mb-2">
        <div className="flex items-start gap-2.5 min-w-0">
          <ModelLogo model={model} size="sm" />
          <div className="min-w-0">
            <h3 className="text-sm font-semibold text-neutral-900 dark:text-white truncate flex items-center gap-1.5">
              <span className="truncate">{model.name}</span>
              {model.is_moe && <MoeBadge />}
              {model.is_new && (
                <span className="px-1.5 py-0.5 rounded-full text-[9px] font-bold uppercase bg-emerald-500/15 text-emerald-700 dark:text-emerald-300 border border-emerald-500/25 shrink-0">
                  New
                </span>
              )}
            </h3>
          <p className="text-[11px] text-neutral-500 flex items-center gap-1 flex-wrap">
            <span>
              {model.provider} · {model.parameter_size} · {model.size_gb} GB
            </span>
            {model.quantization && (
              <span
                title={quantTip}
                className="px-1.5 py-0.2 rounded bg-neutral-100 dark:bg-neutral-800 text-[10px] font-mono text-neutral-600 dark:text-neutral-400 cursor-help border border-neutral-200/70 dark:border-neutral-700"
              >
                {model.quantization}
              </span>
            )}
          </p>
          </div>
        </div>
        <span className={cn("text-[10px] font-medium px-1.5 py-0.5 rounded shrink-0", QUALITY_COLORS[model.quality_tier])}>
          {model.quality_tier}
        </span>
      </div>

      {/* Description */}
      <p className="text-xs text-neutral-500 dark:text-neutral-400 mb-2 line-clamp-2">
        {model.description}
      </p>

      {/* Source link */}
      {model.hf_repo && (
        <a
          href={`https://huggingface.co/${model.hf_repo}`}
          target="_blank"
          rel="noopener noreferrer"
          className="inline-flex items-center gap-1 text-[11px] text-primary-500 hover:text-primary-400 underline underline-offset-2 mb-3"
        >
          <ExternalLink className="w-3 h-3" />
          View on HuggingFace
        </a>
      )}

      {/* Tags */}
      <div className="flex flex-wrap gap-1.5 mb-3">
        {model.categories.map((cat) => {
          const Icon = CATEGORY_ICONS[cat] || MessageSquare;
          return (
            <span
              key={cat}
              className="inline-flex items-center gap-1 text-[10px] font-medium px-1.5 py-0.5 rounded bg-neutral-100 dark:bg-neutral-800 text-neutral-600 dark:text-neutral-400"
            >
              <Icon className="w-3 h-3" />
              {cat}
            </span>
          );
        })}
        <span className="text-[10px] text-neutral-400 px-1.5 py-0.5">
          {SPEED_LABELS[model.speed_tier]} · {model.context_window >= 100000 ? "128K ctx" : `${Math.round(model.context_window / 1024)}K ctx`}
        </span>
      </div>

      {/* RAM + Fit Badge + Action */}
      {model.fit && (
        <div
          className={cn(
            "mb-2 px-2 py-1 rounded-md text-[11px] font-medium flex items-center justify-between",
            model.fit.verdict === "fits_gpu" &&
              "bg-emerald-50 text-emerald-700 dark:bg-emerald-500/15 dark:text-emerald-300",
            model.fit.verdict === "partial_offload" &&
              "bg-amber-50 text-amber-700 dark:bg-amber-500/15 dark:text-amber-300",
            model.fit.verdict === "wont_fit" &&
              "bg-red-50 text-red-700 dark:bg-red-500/15 dark:text-red-300"
          )}
          title={model.fit.reason}
        >
          <span>{model.fit.badge_label}</span>
          {model.fit.estimated_tps > 0 && (
            <span className="tabular-nums opacity-80">~{model.fit.estimated_tps} tok/s</span>
          )}
        </div>
      )}
      <div className="flex items-center justify-between mt-auto pt-2 border-t border-neutral-100 dark:border-neutral-800">
        <RamIndicator required={model.ram_required_gb} systemRam={systemRam} />

        {model.installed ? (
          <div className="flex items-center gap-2">
            <span className="inline-flex items-center gap-1 text-xs font-medium text-green-600 dark:text-green-400">
              <Check className="w-3.5 h-3.5" /> Installed
            </span>
            <button
              type="button"
              onClick={() => onChat(model.id)}
              className="inline-flex items-center gap-1 px-2.5 py-1 text-xs font-semibold rounded-lg bg-primary-50 dark:bg-primary-500/15 text-primary-600 dark:text-primary-400 hover:bg-primary-100 dark:hover:bg-primary-500/25 transition-colors"
            >
              Chat <ArrowRight className="w-3 h-3" />
            </button>
          </div>
        ) : downloading ? (
          <DownloadProgressBar
            modelId={model.id}
            progress={progress}
            onCancel={onCancel}
            barWidthClass="w-24"
          />
        ) : (
          <button
            onClick={() => onDownload(model.id)}
            className="inline-flex items-center gap-1.5 px-3.5 py-1.5 text-xs font-medium rounded-full bg-primary-500 hover:bg-primary-600 text-on-primary shadow-sm shadow-primary-500/25 transition-all active:scale-[0.98]"
          >
            <Download className="w-3.5 h-3.5" />
            Download
          </button>
        )}
      </div>
    </div>
  );
}

function ModelListRow({
  model,
  systemRam,
  downloading,
  progress,
  onDownload,
  onCancel,
  onChat,
}: {
  model: CatalogModel;
  systemRam: number;
  downloading: boolean;
  progress?: DownloadProgress;
  onDownload: (id: string) => void;
  onCancel: (id: string) => void;
  onChat: (id: string) => void;
}) {
  const fit = model.fit;
  const fitBadgeClassMap: Record<string, string> = {
    fits_gpu: "bg-emerald-500/15 text-emerald-700 dark:text-emerald-300",
    fits_ram: "bg-sky-500/15 text-sky-700 dark:text-sky-300",
    partial_offload: "bg-amber-500/15 text-amber-700 dark:text-amber-300",
    wont_fit: "bg-red-500/15 text-red-700 dark:text-red-300",
  };
  const fitBadgeClass = (fit?.verdict && fitBadgeClassMap[fit.verdict]) || "bg-sky-500/15 text-sky-700 dark:text-sky-300";

  return (
    <div className="m3-card px-4 py-3 flex flex-wrap items-center justify-between gap-3 hover:border-primary-500/35 transition-all">
      <div className="flex items-center gap-3 min-w-0 flex-1">
        <ModelLogo model={model} size="md" />
        <div className="min-w-0 flex-1">
          <div className="flex items-center gap-2 flex-wrap">
            <span className="text-sm font-semibold text-neutral-900 dark:text-white truncate">
              {model.name}
            </span>
            {model.is_moe && <MoeBadge />}
            {model.is_new && (
              <span className="px-1.5 py-0.5 rounded-full text-[9px] font-bold uppercase bg-emerald-500/15 text-emerald-700 dark:text-emerald-300 border border-emerald-500/25">
                New
              </span>
            )}
            {model.is_recommended && (
              <span className="px-1.5 py-0.5 rounded-full text-[9px] font-bold uppercase bg-primary-500/15 text-primary-700 dark:text-primary-300">
                Recommended
              </span>
            )}
            <span className={cn("text-[10px] font-medium px-1.5 py-0.5 rounded", QUALITY_COLORS[model.quality_tier])}>
              {model.quality_tier}
            </span>
            {fit && (
              <span className={cn("inline-flex items-center gap-1 px-2 py-0.5 rounded-full text-[10px] font-medium", fitBadgeClass)}>
                {fit.badge_label}
                {fit.estimated_tps ? ` · ~${fit.estimated_tps} tok/s` : ""}
              </span>
            )}
          </div>
          <div className="text-xs text-neutral-500 dark:text-neutral-400 flex items-center gap-2 flex-wrap mt-0.5">
            <span>{model.provider}</span>
            <span>·</span>
            <span>{model.parameter_size}</span>
            <span>·</span>
            <span className="font-mono text-[11px]">{model.quantization}</span>
            <span>·</span>
            <span>{model.size_gb} GB</span>
            <span>·</span>
            <RamIndicator required={model.ram_required_gb} systemRam={systemRam} />
          </div>
        </div>
      </div>

      <div className="flex items-center gap-2 shrink-0">
        {model.hf_repo && (
          <a
            href={`https://huggingface.co/${model.hf_repo}`}
            target="_blank"
            rel="noopener noreferrer"
            className="p-2 rounded-full text-neutral-400 hover:text-primary-500 hover:bg-neutral-100 dark:hover:bg-neutral-800 transition-colors"
            title="View on HuggingFace"
          >
            <ExternalLink className="w-3.5 h-3.5" />
          </a>
        )}
        {model.installed ? (
          <button
            onClick={() => onChat(model.id)}
            className="inline-flex items-center gap-1.5 px-3.5 py-1.5 text-xs font-medium rounded-full bg-primary-500/15 text-primary-700 dark:text-primary-300 hover:bg-primary-500/25 transition-colors"
          >
            <Check className="w-3.5 h-3.5" />
            Chat <ArrowRight className="w-3 h-3" />
          </button>
        ) : downloading ? (
          <DownloadProgressBar
            modelId={model.id}
            progress={progress}
            onCancel={onCancel}
            barWidthClass="w-28"
          />
        ) : (
          <button
            onClick={() => onDownload(model.id)}
            className="inline-flex items-center gap-1.5 px-3.5 py-1.5 text-xs font-medium rounded-full bg-primary-500 hover:bg-primary-600 text-on-primary shadow-sm shadow-primary-500/25 transition-all active:scale-[0.98]"
          >
            <Download className="w-3.5 h-3.5" />
            Download
          </button>
        )}
      </div>
    </div>
  );
}

// ── Installed Model Row ──────────────────────────────────────────────────

function getModelRuntimeState(
  model: InstalledModel,
  runtimesOverview: RuntimesOverviewResponse | null
) {
  const llamaCompat = model.runtime_compatibilities?.find(
    (c) => c.runtime_id === "llama-server"
  );
  const strataCompat = model.runtime_compatibilities?.find(
    (c) => c.runtime_id === "strata"
  );
  const llamaCompatible = llamaCompat
    ? llamaCompat.compatible
    : model.supported_runtimes
      ? model.supported_runtimes.includes("llama-server")
      : true;
  const strataCompatible = strataCompat
    ? strataCompat.compatible
    : Boolean(model.supported_runtimes?.includes("strata"));
  const strataReason =
    strataCompat?.reason ||
    "Strata only supports compatible MoE models (dense/unsupported GGUF models run on llama-server).";

  const cleanModelId = model.id.replace(/^local:/, "");
  const overrideRuntime =
    runtimesOverview?.model_runtime_overrides?.[model.id] ||
    runtimesOverview?.model_runtime_overrides?.[cleanModelId];
  const rawSelected =
    model.selected_runtime && model.selected_runtime !== "auto"
      ? model.selected_runtime
      : overrideRuntime && overrideRuntime !== "auto"
        ? overrideRuntime
        : "llama-server";
  const selectedRuntime: RuntimeId =
    rawSelected === "strata" && strataCompatible ? "strata" : "llama-server";

  const strataRuntimeInfo = runtimesOverview?.runtimes.find(
    (r) => r.runtime_id === "strata"
  );
  const strataInstalled = Boolean(strataRuntimeInfo?.available);

  return {
    llamaCompat,
    strataCompat,
    llamaCompatible,
    strataCompatible,
    strataReason,
    selectedRuntime,
    strataInstalled,
  };
}

function InstalledRow({
  model,
  deleting,
  isLoaded,
  preloading,
  benchmarking,
  benchmarkResult,
  runtimesOverview,
  switchingRuntime,
  onSelectRuntime,
  onPreload,
  onBenchmark,
  onChat,
  onDelete,
}: {
  model: InstalledModel;
  deleting: boolean;
  isLoaded: boolean;
  preloading: boolean;
  benchmarking: boolean;
  benchmarkResult?: BenchmarkResult;
  runtimesOverview: RuntimesOverviewResponse | null;
  switchingRuntime: boolean;
  onSelectRuntime: (id: string, runtimeId: RuntimeId) => void;
  onPreload: (id: string, runtimeId?: RuntimeId) => void;
  onBenchmark: (id: string, runtimeId?: RuntimeId) => void;
  onChat: (id: string) => void;
  onDelete: (id: string) => void;
}) {
  const {
    llamaCompat,
    strataCompat,
    llamaCompatible,
    strataCompatible,
    strataReason,
    selectedRuntime,
    strataInstalled,
  } = getModelRuntimeState(model, runtimesOverview);

  const benchmarkTps = benchmarkResult?.tokens_per_second;

  return (
    <div className="flex flex-wrap items-center justify-between gap-3 p-4 bg-white dark:bg-neutral-900 rounded-xl border border-neutral-200 dark:border-neutral-800">
      <div className="flex items-center gap-3 min-w-0">
        <div className="p-2 rounded-lg bg-green-100 dark:bg-green-500/20 shrink-0">
          <Check className="w-4 h-4 text-green-600 dark:text-green-400" />
        </div>
        <div className="min-w-0">
          <div className="flex items-center gap-2 flex-wrap">
            <h4 className="text-sm font-semibold text-neutral-900 dark:text-white truncate">
              {model.name}
            </h4>
            {model.is_moe && <MoeBadge />}
            {isLoaded && (
              <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded-full text-[10px] font-semibold bg-emerald-100 text-emerald-700 dark:bg-emerald-500/20 dark:text-emerald-300">
                <span className="w-1.5 h-1.5 rounded-full bg-emerald-500 animate-pulse" />
                Warm in RAM
              </span>
            )}
            {benchmarkTps !== undefined && (
              <span
                title={
                  benchmarkResult
                    ? `${benchmarkTps.toFixed(1)} tokens/sec (~${(benchmarkResult.words_per_second ?? benchmarkTps * 0.75).toFixed(1)} words/sec)${benchmarkResult.speed_label ? ` · ${benchmarkResult.speed_label}` : ""}`
                    : undefined
                }
                className="inline-flex items-center gap-1 px-2 py-0.5 rounded-full text-[10px] font-semibold bg-primary-100 text-primary-700 dark:bg-primary-500/20 dark:text-primary-300 tabular-nums"
              >
                <Gauge className="w-3 h-3" />
                {benchmarkTps.toFixed(1)} tok/s
                {benchmarkResult?.speed_label ? ` · ${benchmarkResult.speed_label}` : ""}
              </span>
            )}
          </div>
          <p className="text-[11px] text-neutral-500 truncate">
            {model.provider} · {model.parameter_size} · {model.size_gb} GB on disk
          </p>
          {benchmarkResult && (
            <p className="text-[11px] text-primary-700 dark:text-primary-300 mt-1 tabular-nums">
              Generate {benchmarkResult.tokens_per_second.toFixed(1)} tok/s (~
              {(
                benchmarkResult.words_per_second ??
                benchmarkResult.tokens_per_second * 0.75
              ).toFixed(1)}{" "}
              words/s)
              {typeof benchmarkResult.prompt_tokens_per_second === "number"
                ? ` · Read ${benchmarkResult.prompt_tokens_per_second.toFixed(1)} tok/s`
                : ""}
              {typeof benchmarkResult.ttft_ms === "number"
                ? ` · TTFT ${benchmarkResult.ttft_ms} ms`
                : ""}
              {typeof benchmarkResult.memory_rss_mb === "number"
                ? ` · ${(benchmarkResult.memory_rss_mb / 1024).toFixed(2)} GB RAM`
                : ""}
              {benchmarkResult.active_runtime_id
                ? ` · ${benchmarkResult.active_runtime_id}`
                : ""}
            </p>
          )}
          <div className="flex flex-wrap items-center gap-2 mt-1.5">
            <div
              role="group"
              aria-label={`Runtime for ${model.name}`}
              className="inline-flex items-center gap-0.5 p-0.5 rounded-lg bg-neutral-100 dark:bg-neutral-800/90 border border-neutral-200/80 dark:border-neutral-700/80"
            >
              <button
                type="button"
                disabled={!llamaCompatible || switchingRuntime}
                onClick={() => onSelectRuntime(model.id, "llama-server")}
                title={
                  llamaCompat?.reason ||
                  "Run with llama-server (Universal GGUF)"
                }
                className={cn(
                  "px-2 py-0.5 rounded-md text-[11px] font-medium transition-all disabled:opacity-50",
                  selectedRuntime === "llama-server"
                    ? "bg-white dark:bg-neutral-900 text-neutral-900 dark:text-white shadow-sm"
                    : "text-neutral-500 dark:text-neutral-400 hover:text-neutral-800 dark:hover:text-neutral-200"
                )}
              >
                llama-server
              </button>
              <button
                type="button"
                disabled={!strataCompatible || switchingRuntime}
                onClick={() => onSelectRuntime(model.id, "strata")}
                title={
                  strataCompatible
                    ? strataCompat?.reason || "Run with Strata (MoE Turbo)"
                    : strataReason
                }
                className={cn(
                  "px-2 py-0.5 rounded-md text-[11px] font-medium transition-all disabled:opacity-45 disabled:cursor-not-allowed",
                  selectedRuntime === "strata"
                    ? "bg-violet-500/15 text-violet-700 dark:text-violet-300 shadow-sm ring-1 ring-violet-500/25"
                    : "text-neutral-500 dark:text-neutral-400 hover:text-neutral-800 dark:hover:text-neutral-200"
                )}
              >
                Strata
              </button>
            </div>
            {strataCompatible && runtimesOverview !== null && !strataInstalled && (
              <Link
                to="/server"
                className="text-[11px] text-primary-600 dark:text-primary-400 hover:underline"
              >
                Install Strata in Local Server
              </Link>
            )}
          </div>
        </div>
      </div>

      <div className="flex items-center gap-2 flex-wrap">
        <button
          type="button"
          onClick={() => onChat(model.id)}
          className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-semibold rounded-lg bg-primary-500 hover:bg-primary-600 text-on-primary transition-colors"
        >
          <MessageSquare className="w-3.5 h-3.5" />
          Open in Chat
        </button>
        <button
          type="button"
          onClick={() => onPreload(model.id, selectedRuntime)}
          disabled={preloading || isLoaded}
          className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium rounded-lg border border-neutral-200 dark:border-neutral-700 text-neutral-700 dark:text-neutral-300 hover:bg-neutral-50 dark:hover:bg-neutral-800 transition-colors disabled:opacity-50"
          title="Preload GGUF weights into RAM/VRAM for instant first-token response"
        >
          {preloading ? (
            <Loader2 className="w-3.5 h-3.5 animate-spin" />
          ) : (
            <Zap className="w-3.5 h-3.5 text-amber-500" />
          )}
          {isLoaded ? "Loaded" : "Preload"}
        </button>
        <button
          type="button"
          onClick={() => onBenchmark(model.id, selectedRuntime)}
          disabled={benchmarking}
          className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium rounded-lg border border-neutral-200 dark:border-neutral-700 text-neutral-700 dark:text-neutral-300 hover:bg-neutral-50 dark:hover:bg-neutral-800 transition-colors disabled:opacity-50"
          title="Run quick speed benchmark on your hardware"
        >
          {benchmarking ? (
            <Loader2 className="w-3.5 h-3.5 animate-spin text-primary-500" />
          ) : (
            <Gauge className="w-3.5 h-3.5 text-primary-500" />
          )}
          {benchmarking ? "Benchmarking..." : "Benchmark"}
        </button>
        {model.hf_repo && (
          <a
            href={`https://huggingface.co/${model.hf_repo}`}
            target="_blank"
            rel="noopener noreferrer"
            className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium rounded-lg border border-neutral-200 dark:border-neutral-700 text-neutral-600 dark:text-neutral-400 hover:bg-neutral-50 dark:hover:bg-neutral-800 transition-colors"
          >
            <ExternalLink className="w-3.5 h-3.5" />
            Source
          </a>
        )}
        <button
          onClick={() => onDelete(model.id)}
          disabled={deleting}
          className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium rounded-lg border border-red-200 dark:border-red-800 text-red-600 dark:text-red-400 hover:bg-red-50 dark:hover:bg-red-500/10 transition-colors disabled:opacity-50"
        >
          {deleting ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <Trash2 className="w-3.5 h-3.5" />}
          Delete
        </button>
      </div>
    </div>
  );
}

// ── Custom Model Input (Live HF Search + Auto-Quant File Picker + Disk Import) ──

function CustomModelInput({ onDownload }: { onDownload: () => void }) {
  const [repo, setRepo] = useState("");
  const [filename, setFilename] = useState("");
  const [repoFiles, setRepoFiles] = useState<HfRepoFile[]>([]);
  const [mmprojFiles, setMmprojFiles] = useState<{ filename: string; size_gb: number }[]>([]);
  const [mmprojFilename, setMmprojFilename] = useState("");
  const [includeMmproj, setIncludeMmproj] = useState(true);
  const [loadingFiles, setLoadingFiles] = useState(false);
  const [hfQuery, setHfQuery] = useState("");
  const [hfResults, setHfResults] = useState<HfSearchModel[]>([]);
  const [searchingHf, setSearchingHf] = useState(false);
  const [downloading, setDownloading] = useState(false);
  const [status, setStatus] = useState<string | null>(null);
  const [localGgufPath, setLocalGgufPath] = useState("");
  const [importingLocal, setImportingLocal] = useState(false);

  const handleSearchHf = async () => {
    const trimmedQuery = hfQuery.trim();
    if (isHuggingFaceUrl(trimmedQuery)) {
      await handleInspectRepo(trimmedQuery);
      return;
    }
    setSearchingHf(true);
    try {
      const res = await searchHfGgufModels(trimmedQuery, true);
      setHfResults(res.models || []);
    } catch {
      setHfResults([]);
    } finally {
      setSearchingHf(false);
    }
  };

  const handleInspectRepo = async (targetRepo: string) => {
    const parsed = parseHuggingFaceInput(targetRepo);
    const clean = parsed.repo;
    if (!clean) return;
    setRepo(clean);
    if (parsed.filename) {
      setFilename(parsed.filename);
    }
    setLoadingFiles(true);
    try {
      const res = await listHfRepoGgufFiles(clean);
      const files = res.files || [];
      setRepoFiles(files);
      const projectors = res.mmproj_files || [];
      setMmprojFiles(projectors);
      if (projectors.length > 0) {
        const preferred =
          res.recommended_mmproj ||
          projectors.find((m) => /f16|bf16/i.test(m.filename))?.filename ||
          projectors[0].filename;
        setMmprojFilename(preferred);
        setIncludeMmproj(true);
      } else {
        setMmprojFilename("");
        setIncludeMmproj(false);
      }
      if (parsed.filename) {
        const exact = files.find(
          (f) => f.filename.toLowerCase() === parsed.filename!.toLowerCase()
        );
        setFilename(exact ? exact.filename : parsed.filename);
      } else if (parsed.subdirHint) {
        const prefix = `${parsed.subdirHint.toLowerCase()}/`;
        const subdirMatch = files.find((f) =>
          f.filename.toLowerCase().startsWith(prefix)
        );
        if (subdirMatch) {
          setFilename(subdirMatch.filename);
        } else if (res.recommended_filename) {
          setFilename(res.recommended_filename);
        } else if (files.length > 0) {
          setFilename(files[0].filename);
        }
      } else if (res.recommended_filename) {
        setFilename(res.recommended_filename);
      } else if (files.length > 0) {
        setFilename(files[0].filename);
      }
    } catch {
      setRepoFiles([]);
      setMmprojFiles([]);
      setMmprojFilename("");
    } finally {
      setLoadingFiles(false);
    }
  };

  const handleImportDisk = async () => {
    if (!localGgufPath.trim()) return;
    setImportingLocal(true);
    setStatus("Importing local .gguf...");
    try {
      await importLocalGguf(localGgufPath.trim(), false);
      setStatus("Imported local .gguf!");
      setLocalGgufPath("");
      onDownload();
    } catch (err) {
      setStatus(`Import error: ${err instanceof Error ? err.message : String(err)}`);
    } finally {
      setImportingLocal(false);
    }
  };

  const handleCustomDownload = async () => {
    const parsed = parseHuggingFaceInput(repo);
    const resolvedRepo = parsed.repo || repo.trim();
    const resolvedFilename = filename.trim() || parsed.filename || "";
    if (!resolvedRepo || !resolvedFilename) return;
    setDownloading(true);
    setStatus("Downloading...");

    try {
      const baseUrl = await getApiBaseUrl();
      const token = await getSidecarToken();
      const headers: Record<string, string> = { "Content-Type": "application/json" };
      if (token) headers["X-ContextuAI-Token"] = token;
      const payload: Record<string, string> = {
        hf_repo: resolvedRepo,
        hf_filename: resolvedFilename,
      };
      if (includeMmproj && mmprojFilename.trim()) {
        payload.mmproj_filename = mmprojFilename.trim();
      }
      const response = await fetch(`${baseUrl}/local-models/download/custom`, {
        method: "POST",
        headers,
        body: JSON.stringify(payload),
      });

      const reader = response.body?.getReader();
      if (!reader) throw new Error("No response body");

      const decoder = new TextDecoder();
      let buffer = "";

      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });
        const lines = buffer.split("\n");
        buffer = lines.pop() || "";
        for (const line of lines) {
          const trimmed = line.trim();
          if (trimmed.startsWith("data: ")) {
            try {
              const parsed = JSON.parse(trimmed.substring(6));
              if (parsed.status === "done") {
                setStatus("Download complete!");
                setTimeout(() => {
                  setStatus(null);
                  setRepo("");
                  setFilename("");
                  setRepoFiles([]);
                  setMmprojFiles([]);
                  setMmprojFilename("");
                  onDownload();
                }, 1000);
              } else if (parsed.status === "error") {
                setStatus(`Error: ${parsed.detail}`);
              } else if (parsed.percent) {
                setStatus(`Downloading... ${Math.round(parsed.percent)}%`);
              }
            } catch { /* skip */ }
          }
        }
      }
    } catch (err) {
      setStatus(`Error: ${err}`);
    } finally {
      setDownloading(false);
    }
  };

  return (
    <div className="space-y-4">
      {/* Live HuggingFace Hub Search */}
      <div className="flex items-center gap-2">
        <input
          type="text"
          value={hfQuery}
          onChange={(e) => setHfQuery(e.target.value)}
          onKeyDown={(e) => e.key === "Enter" && handleSearchHf()}
          placeholder="Search live HuggingFace GGUF repos (e.g. Qwen3, Llama-3.3, DeepSeek)..."
          className="flex-1 px-3 py-2 text-xs rounded-lg border border-neutral-200 dark:border-neutral-700 bg-neutral-50 dark:bg-neutral-800 text-neutral-900 dark:text-white"
        />
        <button
          type="button"
          onClick={handleSearchHf}
          disabled={searchingHf}
          className="px-3 py-2 text-xs font-medium rounded-lg border border-neutral-200 dark:border-neutral-700 hover:bg-neutral-100 dark:hover:bg-neutral-800"
        >
          {searchingHf ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : "Search HF Hub"}
        </button>
      </div>

      {hfResults.length > 0 && (
        <div className="flex flex-wrap gap-2">
          {hfResults.slice(0, 8).map((r) => (
            <button
              key={r.repo_id}
              type="button"
              onClick={() => handleInspectRepo(r.repo_id)}
              className="px-2.5 py-1 text-xs rounded-lg border border-neutral-200 dark:border-neutral-700 bg-neutral-50 dark:bg-neutral-800 hover:border-primary-500 text-neutral-800 dark:text-neutral-200"
            >
              {r.repo_id}
            </button>
          ))}
        </div>
      )}

      {/* Repo + Auto-Quant File Picker */}
      <div className="flex items-end gap-2">
        <div className="flex-1">
          <label className="block text-[11px] text-neutral-500 mb-1">HuggingFace Repo</label>
          <div className="flex gap-1.5">
            <input
              type="text"
              value={repo}
              onChange={(e) => {
                const val = e.target.value;
                if (isHuggingFaceUrl(val)) {
                  const parsed = parseHuggingFaceInput(val);
                  if (parsed.repo.includes("/")) {
                    setRepo(parsed.repo);
                    if (parsed.filename) {
                      setFilename(parsed.filename);
                    }
                    void handleInspectRepo(val);
                    return;
                  }
                }
                setRepo(val);
              }}
              onBlur={() => repo.includes("/") && repoFiles.length === 0 && handleInspectRepo(repo)}
              placeholder="e.g. unsloth/Qwen4-35B-A3B-GGUF or https://huggingface.co/..."
              disabled={downloading}
              className="w-full px-3 py-2 text-xs rounded-lg border border-neutral-200 dark:border-neutral-700 bg-neutral-50 dark:bg-neutral-800 text-neutral-900 dark:text-white placeholder:text-neutral-400 focus:outline-none focus:ring-2 focus:ring-primary-500/40"
            />
            <button
              type="button"
              onClick={() => handleInspectRepo(repo)}
              disabled={loadingFiles || !repo.trim()}
              className="px-2.5 py-2 text-xs rounded-lg border border-neutral-200 dark:border-neutral-700 hover:bg-neutral-100 dark:hover:bg-neutral-800 whitespace-nowrap"
            >
              {loadingFiles ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : "List Quants"}
            </button>
          </div>
        </div>
        <div className="flex-1">
          <label className="block text-[11px] text-neutral-500 mb-1">
            GGUF Quantization File {repoFiles.length > 0 && `(${repoFiles.length} available)`}
          </label>
          {repoFiles.length > 0 ? (
            <select
              value={filename}
              onChange={(e) => setFilename(e.target.value)}
              disabled={downloading}
              className="w-full px-3 py-2 text-xs rounded-lg border border-neutral-200 dark:border-neutral-700 bg-neutral-50 dark:bg-neutral-800 text-neutral-900 dark:text-white"
            >
              {repoFiles.map((f) => (
                <option key={f.filename} value={f.filename}>
                  {f.is_recommended_quant ? "★ Recommended · " : ""}
                  {f.filename} ({f.size_gb} GB · {f.fit.badge_label})
                </option>
              ))}
            </select>
          ) : (
            <input
              type="text"
              value={filename}
              onChange={(e) => setFilename(e.target.value)}
              placeholder="e.g. Qwen2.5-7B-Instruct-Q4_K_M.gguf"
              disabled={downloading}
              className="w-full px-3 py-2 text-xs rounded-lg border border-neutral-200 dark:border-neutral-700 bg-neutral-50 dark:bg-neutral-800 text-neutral-900 dark:text-white placeholder:text-neutral-400 focus:outline-none focus:ring-2 focus:ring-primary-500/40"
            />
          )}
        </div>
        <button
          onClick={handleCustomDownload}
          disabled={downloading || !repo.trim() || !filename.trim()}
          className="px-4 py-2 text-xs font-medium rounded-lg bg-neutral-900 dark:bg-white text-white dark:text-neutral-900 hover:bg-neutral-800 dark:hover:bg-neutral-100 transition-colors disabled:opacity-50"
        >
          {downloading ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : "Pull"}
        </button>
      </div>

      {/* Companion Vision Projector (mmproj) Auto-Pairing */}
      {mmprojFiles.length > 0 && (
        <div className="flex flex-wrap items-center justify-between gap-2 px-3 py-2 rounded-lg border border-primary-200/80 dark:border-primary-800/50 bg-primary-50/60 dark:bg-primary-500/10 text-xs">
          <label className="inline-flex items-center gap-2 cursor-pointer select-none text-neutral-800 dark:text-neutral-200">
            <input
              type="checkbox"
              checked={includeMmproj}
              onChange={(e) => setIncludeMmproj(e.target.checked)}
              disabled={downloading}
              className="rounded border-neutral-300 text-primary-500 focus:ring-primary-500"
            />
            <Eye className="w-3.5 h-3.5 text-primary-500" />
            <span className="font-medium">
              Include companion vision projector (<code className="font-mono">mmproj</code>)
            </span>
          </label>
          {includeMmproj && (
            <select
              value={mmprojFilename}
              onChange={(e) => setMmprojFilename(e.target.value)}
              disabled={downloading}
              className="px-2 py-1 text-[11px] rounded border border-neutral-200 dark:border-neutral-700 bg-white dark:bg-neutral-900 text-neutral-800 dark:text-neutral-200"
            >
              {mmprojFiles.map((m) => (
                <option key={m.filename} value={m.filename}>
                  {m.filename} ({m.size_gb} GB)
                </option>
              ))}
            </select>
          )}
        </div>
      )}

      {/* Import Local .gguf from Disk */}
      <div className="pt-3 border-t border-neutral-200 dark:border-neutral-800 flex items-end gap-2">
        <div className="flex-1">
          <label className="block text-[11px] text-neutral-500 mb-1">
            Import Existing <code className="font-mono">.gguf</code> File from Disk (Zero Re-Download)
          </label>
          <input
            type="text"
            value={localGgufPath}
            onChange={(e) => setLocalGgufPath(e.target.value)}
            placeholder="Absolute path to local .gguf file (e.g. C:\Models\qwen2.5-7b-q4_k_m.gguf)"
            disabled={importingLocal}
            className="w-full px-3 py-2 text-xs rounded-lg border border-neutral-200 dark:border-neutral-700 bg-neutral-50 dark:bg-neutral-800 text-neutral-900 dark:text-white"
          />
        </div>
        <button
          type="button"
          onClick={handleImportDisk}
          disabled={importingLocal || !localGgufPath.trim()}
          className="px-4 py-2 text-xs font-medium rounded-lg border border-neutral-300 dark:border-neutral-700 hover:bg-neutral-100 dark:hover:bg-neutral-800 text-neutral-800 dark:text-neutral-200 disabled:opacity-50"
        >
          {importingLocal ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : "Import .gguf"}
        </button>
      </div>

      {status && (
        <div className="text-[11px] text-neutral-500">{status}</div>
      )}
    </div>
  );
}

// ── Main Page ────────────────────────────────────────────────────────────

export default function ModelsPage() {
  const navigate = useNavigate();
  const { status: backendStatus } = useBackendStatus();
  const [tab, setTab] = useState<Tab>("discover");
  const [systemInfo, setSystemInfo] = useState<SystemInfo | null>(null);
  const [hardwareProfile, setHardwareProfile] = useState<HardwareProfile | null>(null);
  const [bestModel, setBestModel] = useState<CatalogModel | null>(null);
  const [catalog, setCatalog] = useState<CatalogModel[]>([]);
  const [installed, setInstalled] = useState<InstalledModel[]>([]);
  const [diskUsage, setDiskUsage] = useState<DiskUsage | null>(null);
  const [loadedModelId, setLoadedModelId] = useState<string | null>(null);
  const [loadedRuntimeId, setLoadedRuntimeId] = useState<string | null>(null);
  const [runtimesOverview, setRuntimesOverview] = useState<RuntimesOverviewResponse | null>(null);
  const [switchingRuntimeId, setSwitchingRuntimeId] = useState<string | null>(null);
  const [preloadingId, setPreloadingId] = useState<string | null>(null);
  const [benchmarkingId, setBenchmarkingId] = useState<string | null>(null);
  const [benchmarks, setBenchmarks] = useState<Record<string, BenchmarkResult>>({});
  const [rescanningHw, setRescanningHw] = useState(false);
  const [viewMode, setViewMode] = useState<"grid" | "list">(() => {
    try {
      const saved = localStorage.getItem("contextuai.models.viewMode");
      return saved === "list" ? "list" : "grid";
    } catch {
      return "grid";
    }
  });
  const setPersistedViewMode = (mode: "grid" | "list") => {
    setViewMode(mode);
    try {
      localStorage.setItem("contextuai.models.viewMode", mode);
    } catch {
      // ignore
    }
  };
  const [wontFitGuardModel, setWontFitGuardModel] = useState<CatalogModel | null>(null);
  const [loading, setLoading] = useState(true);
  const [search, setSearch] = useState("");
  const [activeCategory, setActiveCategory] = useState<string | null>(null);
  const [activeProvider, setActiveProvider] = useState<string>("");
  type ModelSortBy = "recent" | "best_fit" | "size_asc" | "size_desc" | "params_desc" | "name";
  const [sortBy, setSortBy] = useState<ModelSortBy>(() => {
    try {
      const saved = localStorage.getItem("vesper.models.sort") as ModelSortBy | null;
      if (
        saved === "recent" ||
        saved === "best_fit" ||
        saved === "size_asc" ||
        saved === "size_desc" ||
        saved === "params_desc" ||
        saved === "name"
      ) {
        return saved;
      }
    } catch {
      // ignore
    }
    return "recent";
  });
  const setPersistedSortBy = (next: ModelSortBy) => {
    setSortBy(next);
    try {
      localStorage.setItem("vesper.models.sort", next);
    } catch {
      // ignore
    }
  };
  const [downloads, setDownloads] = useState<Record<string, DownloadProgress>>({});
  const downloadsRef = useRef<Record<string, DownloadProgress>>({});
  downloadsRef.current = downloads;
  const hasActiveDownloads = Object.keys(downloads).length > 0;
  const [deletingId, setDeletingId] = useState<string | null>(null);
  const [errorModal, setErrorModal] = useState<{ title: string; message: string } | null>(null);
  const abortControllers = useRef<Record<string, AbortController>>({});

  // ── Load data ──────────────────────────────────────────────────────────

  const loadData = useCallback(async () => {
    setLoading(true);
    try {
      const [sysInfo, catalogRes, installedRes, loadedRes, activeRes, runtimesRes] = await Promise.all([
        getSystemInfo(),
        getCatalog(),
        getInstalledModels(),
        getLoadedModel().catch(() => ({ loaded: false, model_id: undefined, active_runtime_id: undefined })),
        getActiveDownloads().catch(() => ({ downloads: {} as Record<string, DownloadProgress> })),
        getManagedRuntimes().catch(() => null),
      ]);
      setSystemInfo(sysInfo);
      setCatalog(catalogRes.models);
      setHardwareProfile(catalogRes.hardware_profile ?? null);
      setBestModel(catalogRes.best_for_machine ?? null);
      setInstalled(installedRes.models);
      setDiskUsage(installedRes.disk_usage);
      setLoadedModelId(loadedRes.model_id ?? null);
      setLoadedRuntimeId(loadedRes.active_runtime_id ?? null);
      if (runtimesRes) {
        setRuntimesOverview(runtimesRes);
      }
      const serverActive = activeRes?.downloads || {};
      if (Object.keys(serverActive).length > 0) {
        setDownloads((prev) => {
          const next = { ...prev };
          for (const [id, info] of Object.entries(serverActive)) {
            const cur = next[id];
            if (!cur || (info.completed ?? 0) >= (cur.completed ?? 0)) {
              next[id] = info;
            }
          }
          return next;
        });
      }
    } catch (err) {
      console.error("Failed to load model data:", err);
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    loadData();
  }, [loadData]);

  useEffect(() => {
    if (!hasActiveDownloads) return;
    let cancelled = false;
    const poll = async () => {
      try {
        const res = await getActiveDownloads();
        if (cancelled) return;
        const serverActive = res?.downloads || {};
        const prevSnapshot = downloadsRef.current;
        const finishedWithoutStream = Object.keys(prevSnapshot).some(
          (id) => !serverActive[id] && !abortControllers.current[id]
        );
        setDownloads((prev) => {
          let changed = false;
          const next: Record<string, DownloadProgress> = { ...prev };
          for (const [id, info] of Object.entries(serverActive)) {
            const cur = next[id];
            if (
              !cur ||
              (info.completed ?? 0) > (cur.completed ?? 0) ||
              (cur.status !== "downloading" && info.status === "downloading")
            ) {
              next[id] = info;
              changed = true;
            }
          }
          for (const id of Object.keys(next)) {
            if (!serverActive[id] && !abortControllers.current[id]) {
              delete next[id];
              changed = true;
            }
          }
          return changed ? next : prev;
        });
        if (finishedWithoutStream) {
          void loadData();
        }
      } catch {
        // ignore transient poll failures while SSE is active
      }
    };
    const timer = window.setInterval(() => {
      void poll();
    }, 1000);
    return () => {
      cancelled = true;
      window.clearInterval(timer);
    };
  }, [hasActiveDownloads, loadData]);

  const handleRescanHardware = async () => {
    setRescanningHw(true);
    try {
      const hw = await getHardwareProfile(true);
      setHardwareProfile(hw);
      await refreshModelCatalog().catch(() => {});
      await loadData();
    } catch {
      // ignore
    } finally {
      setRescanningHw(false);
    }
  };

  const handleSelectModelRuntime = async (modelId: string, runtimeId: RuntimeId) => {
    setSwitchingRuntimeId(modelId);
    try {
      const updated = await updateRuntimeConfig({
        model_id: modelId,
        runtime_id: runtimeId,
      });
      setRuntimesOverview(updated);
      setInstalled((prev) =>
        prev.map((m) =>
          m.id === modelId ? { ...m, selected_runtime: runtimeId } : m
        )
      );
    } catch (err) {
      setErrorModal({
        title: "Runtime Switch Notice",
        message:
          err instanceof Error
            ? err.message
            : "Could not switch runtime for this model.",
      });
    } finally {
      setSwitchingRuntimeId(null);
    }
  };

  const handlePreload = async (modelId: string, runtimeId?: RuntimeId) => {
    setPreloadingId(modelId);
    try {
      const res = await preloadLocalModel(modelId, runtimeId);
      setLoadedModelId(res.model_id ?? modelId);
      if (res.active_runtime_id !== undefined) {
        setLoadedRuntimeId(res.active_runtime_id ?? null);
      } else if (runtimeId) {
        setLoadedRuntimeId(runtimeId);
      }
    } catch (err) {
      setErrorModal({
        title: "Preload Notice",
        message:
          err instanceof Error
            ? err.message
            : "Could not preload model into memory.",
      });
    } finally {
      setPreloadingId(null);
    }
  };

  const handleBenchmark = async (modelId: string, runtimeId?: RuntimeId) => {
    setBenchmarkingId(modelId);
    try {
      const res = await benchmarkLocalModel(modelId, runtimeId);
      if (typeof res.tokens_per_second === "number") {
        setBenchmarks((prev) => ({ ...prev, [modelId]: res }));
      }
      setLoadedModelId(res.model_id || modelId);
      if (res.active_runtime_id !== undefined) {
        setLoadedRuntimeId(res.active_runtime_id ?? null);
      } else if (runtimeId) {
        setLoadedRuntimeId(runtimeId);
      }
    } catch (err) {
      setErrorModal({
        title: "Benchmark Notice",
        message:
          err instanceof Error
            ? err.message
            : "Could not complete speed benchmark.",
      });
    } finally {
      setBenchmarkingId(null);
    }
  };

  const handleOpenInChat = useCallback(
    (modelId: string) => {
      navigate(`/?model=${encodeURIComponent(modelId)}`);
    },
    [navigate]
  );

  // ── Download handler ───────────────────────────────────────────────────

  const handleDownload = useCallback(async (modelId: string) => {
    const controller = new AbortController();
    abortControllers.current[modelId] = controller;

    setDownloads((prev) => ({
      ...prev,
      [modelId]: { status: "starting", percent: 0, detail: "Preparing..." },
    }));

    try {
      await downloadModel(
        modelId,
        (progress) => {
          setDownloads((prev) => ({ ...prev, [modelId]: progress }));

          if (progress.status === "done") {
            // If file already existed, skip animation and refresh immediately
            const delay = progress.already_exists ? 0 : 500;
            setTimeout(() => {
              setDownloads((prev) => {
                const next = { ...prev };
                delete next[modelId];
                return next;
              });
              loadData();
            }, delay);
          } else if (progress.status === "error") {
            setErrorModal({
              title: "Download Failed",
              message: progress.detail || "An unexpected error occurred during download.",
            });
            setDownloads((prev) => {
              const next = { ...prev };
              delete next[modelId];
              return next;
            });
          } else if (progress.status === "cancelled") {
            setDownloads((prev) => {
              const next = { ...prev };
              delete next[modelId];
              return next;
            });
          }
        },
        controller.signal
      );
    } catch (err) {
      // Network error or fetch failure
      setDownloads((prev) => {
        const next = { ...prev };
        delete next[modelId];
        return next;
      });
      const msg = err instanceof Error ? err.message : "Network error";
      if (!controller.signal.aborted) {
        setErrorModal({ title: "Download Failed", message: msg });
      }
    } finally {
      delete abortControllers.current[modelId];
    }
  }, [loadData]);

  const handleCancel = useCallback(async (modelId: string) => {
    abortControllers.current[modelId]?.abort();
    delete abortControllers.current[modelId];
    await cancelDownload(modelId).catch(() => {});
    setDownloads((prev) => {
      const next = { ...prev };
      delete next[modelId];
      return next;
    });
  }, []);

  // ── Delete handler ─────────────────────────────────────────────────────

  const handleDelete = useCallback(async (modelId: string) => {
    if (!confirm(`Delete this model? This will free up disk space.`)) return;
    setDeletingId(modelId);
    try {
      await deleteModel(modelId);
      await loadData();
    } catch (err) {
      console.error("Delete failed:", err);
      setErrorModal({ title: "Delete Failed", message: err instanceof Error ? err.message : "Could not delete model." });
    } finally {
      setDeletingId(null);
    }
  }, [loadData]);

  const requestDownload = useCallback(
    (modelId: string) => {
      const target = catalog.find((m) => m.id === modelId);
      if (target?.fit?.verdict === "wont_fit") {
        setWontFitGuardModel(target);
        return;
      }
      void handleDownload(modelId);
    },
    [catalog, handleDownload]
  );

  // ── Filter catalog ─────────────────────────────────────────────────────

  const providerOptions = Array.from(
    catalog.reduce((map, m) => {
      const label = normalizeProviderLabel(m.provider);
      map.set(label, (map.get(label) ?? 0) + 1);
      return map;
    }, new Map<string, number>())
  )
    .map(([label, count]) => ({ label, count }))
    .sort((a, b) => a.label.localeCompare(b.label));

  const hasActiveFilters = Boolean(search || activeCategory || activeProvider);

  const filteredCatalog = catalog
    .filter((m) => {
      if (activeCategory && !m.categories.includes(activeCategory)) return false;
      if (activeProvider && normalizeProviderLabel(m.provider) !== activeProvider) return false;
      if (search) {
        const q = search.toLowerCase();
        return (
          m.name.toLowerCase().includes(q) ||
          m.provider.toLowerCase().includes(q) ||
          normalizeProviderLabel(m.provider).toLowerCase().includes(q) ||
          m.description.toLowerCase().includes(q) ||
          m.categories.some((c) => c.includes(q))
        );
      }
      return true;
    })
    .slice()
    .sort((a, b) => {
      if (sortBy === "best_fit") {
        const rank: Record<string, number> = {
          fits_gpu: 3,
          fits_ram: 2,
          partial_offload: 1,
          wont_fit: 0,
        };
        const ra = rank[a.fit?.verdict ?? ""] ?? 0;
        const rb = rank[b.fit?.verdict ?? ""] ?? 0;
        if (rb !== ra) return rb - ra;
        const ta = a.fit?.estimated_tps ?? 0;
        const tb = b.fit?.estimated_tps ?? 0;
        if (tb !== ta) return tb - ta;
        return a.name.localeCompare(b.name);
      }
      if (sortBy === "size_asc") {
        return a.size_gb - b.size_gb || a.name.localeCompare(b.name);
      }
      if (sortBy === "size_desc") {
        return b.size_gb - a.size_gb || a.name.localeCompare(b.name);
      }
      if (sortBy === "params_desc") {
        return b.parameter_count - a.parameter_count || a.name.localeCompare(b.name);
      }
      if (sortBy === "name") {
        return a.name.localeCompare(b.name);
      }
      // "recent" (default): newest release/OTA date first, then OTA batch order
      const dateA = (a.released_at || (a.catalog_source === "ota" ? "2026-11-01" : "0000-00-00")).slice(0, 10);
      const dateB = (b.released_at || (b.catalog_source === "ota" ? "2026-11-01" : "0000-00-00")).slice(0, 10);
      if (dateB !== dateA) return dateB.localeCompare(dateA);
      const newA = a.catalog_source === "ota" || a.is_new ? 1 : 0;
      const newB = b.catalog_source === "ota" || b.is_new ? 1 : 0;
      if (newB !== newA) return newB - newA;
      const otaA = a.ota_order ?? 0;
      const otaB = b.ota_order ?? 0;
      if (otaB !== otaA) return otaB - otaA;
      return a.name.localeCompare(b.name);
    });

  const recommendedModels = filteredCatalog.filter((m) => m.is_recommended);
  const otherModels = filteredCatalog.filter((m) => !m.is_recommended);

  const categories = [
    { id: null, label: "All" },
    { id: "general", label: "General" },
    { id: "reasoning", label: "Reasoning" },
    { id: "recursive", label: "Recursive" },
    { id: "coding", label: "Coding" },
    { id: "creative", label: "Creative" },
    { id: "multilingual", label: "Multilingual" },
    { id: "vision", label: "Vision" },
  ];

  const activeDownloadCount = Object.keys(downloads).length;

  // ── Render ─────────────────────────────────────────────────────────────

  if (loading && backendStatus !== "ready") {
    return (
      <div className="flex items-center justify-center h-full">
        <BackendWaiting />
      </div>
    );
  }

  if (loading) {
    return (
      <div className="flex items-center justify-center h-full">
        <Loader2 className="w-6 h-6 animate-spin text-primary-500" />
      </div>
    );
  }

  return (
    <div className="flex flex-col h-full">
      {/* M3 Header */}
      <div className="px-6 pt-6 pb-4 border-b border-neutral-200/75 dark:border-neutral-800/90 bg-white/80 dark:bg-neutral-900/75 backdrop-blur-md">
        <div className="flex items-center justify-between mb-4">
          <div className="flex items-center gap-3.5">
            <div className="flex items-center justify-center w-11 h-11 rounded-2xl bg-primary-500/12 text-primary-600 dark:text-primary-400 border border-primary-500/20">
              <Cpu className="w-5 h-5" />
            </div>
            <div>
              <h1 className="text-xl font-bold tracking-tight text-neutral-900 dark:text-white">
                Model Hub
              </h1>
              <p className="text-xs sm:text-sm text-neutral-500 dark:text-neutral-400">
                Download, inspect, and benchmark local GGUF models tailored to your hardware
              </p>
            </div>
          </div>
          <button
            onClick={loadData}
            className="inline-flex items-center gap-1.5 px-3 py-2 rounded-full text-xs font-medium border border-neutral-200/80 dark:border-neutral-700/80 bg-white/80 dark:bg-neutral-800/80 hover:bg-neutral-100 dark:hover:bg-neutral-700 transition-colors"
            title="Refresh"
          >
            <RefreshCw className="w-3.5 h-3.5 text-neutral-500" />
            <span className="hidden sm:inline text-neutral-600 dark:text-neutral-300">Refresh</span>
          </button>
        </div>

        {/* M3 Hardware X-Ray Tonal Hero Card (SPEC-27) */}
        {systemInfo && (
          <div className="flex flex-wrap items-center gap-3 p-4 rounded-2xl m3-card-tonal mb-4">
            <div className="flex items-center gap-3">
              <div className="p-2 rounded-xl bg-primary-500/15 text-primary-600 dark:text-primary-400">
                <Cpu className="w-4 h-4" />
              </div>
              <div>
                <div className="flex items-center gap-1.5 flex-wrap">
                  <span className="text-xs font-bold uppercase tracking-wider text-primary-700 dark:text-primary-300">
                    Hardware X-Ray
                  </span>
                  {hardwareProfile?.recommended_backend && (
                    <span className="px-2 py-0.5 rounded-full text-[10px] font-semibold uppercase bg-primary-500/15 text-primary-700 dark:text-primary-300">
                      {hardwareProfile.recommended_backend} Engine
                    </span>
                  )}
                  {hardwareProfile?.avx2 && (
                    <span className="px-2 py-0.5 rounded-full text-[10px] font-mono bg-white/80 dark:bg-neutral-900/70 text-neutral-600 dark:text-neutral-300 border border-neutral-200/70 dark:border-neutral-700">
                      AVX2
                    </span>
                  )}
                </div>
                <div className="text-xs text-neutral-600 dark:text-neutral-300 mt-0.5 flex items-center gap-2 flex-wrap">
                  <span className="font-semibold text-neutral-900 dark:text-white">
                    {systemInfo.total_ram_gb} GB RAM
                  </span>
                  {hardwareProfile?.cpu_cores_physical && (
                    <span>· {hardwareProfile.cpu_cores_physical}C/{hardwareProfile.cpu_cores_logical}T CPU</span>
                  )}
                  <span>· Up to {systemInfo.max_recommended_params} params recommended</span>
                </div>
              </div>
            </div>
            {(hardwareProfile?.gpu_name || systemInfo.gpu) && (
              <div className="flex items-center gap-1.5 px-3 py-1.5 rounded-full bg-white/90 dark:bg-neutral-900/80 border border-neutral-200/80 dark:border-neutral-700 text-xs text-neutral-700 dark:text-neutral-300">
                <Zap className="w-3.5 h-3.5 text-primary-500" />
                <span className="font-medium">{hardwareProfile?.gpu_name || systemInfo.gpu}</span>
                {(hardwareProfile?.gpu_vram_gb || systemInfo.gpu_vram_gb) && (
                  <span className="text-neutral-500">
                    ({hardwareProfile?.gpu_vram_gb ?? systemInfo.gpu_vram_gb} GB VRAM)
                  </span>
                )}
              </div>
            )}
            <div className="ml-auto flex items-center gap-2.5">
              {diskUsage && (
                <div className="flex items-center gap-1.5 px-3 py-1.5 rounded-full bg-white/70 dark:bg-neutral-900/60 text-xs text-neutral-600 dark:text-neutral-300">
                  <HardDrive className="w-3.5 h-3.5 text-primary-500" />
                  {diskUsage.models_gb} GB used · {diskUsage.disk_free_gb} GB free
                </div>
              )}
              <button
                type="button"
                onClick={handleRescanHardware}
                disabled={rescanningHw}
                className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-full text-xs font-medium bg-primary-500/15 hover:bg-primary-500/25 text-primary-700 dark:text-primary-300 transition-colors"
                title="Rescan GPU/RAM & sync OTA catalog"
              >
                <RefreshCw className={cn("w-3 h-3", rescanningHw && "animate-spin")} />
                Rescan HW
              </button>
            </div>
          </div>
        )}

        {/* M3 Segmented Tabs */}
        <div className="flex flex-wrap items-center gap-2">
          <div className="inline-flex gap-1 p-1 rounded-2xl bg-neutral-100/80 dark:bg-neutral-950/70 border border-neutral-200/70 dark:border-neutral-800">
            <button
              onClick={() => setTab("discover")}
              className={cn(
                "px-4 py-1.5 text-sm font-medium rounded-xl transition-all",
                tab === "discover"
                  ? "bg-primary-500/15 text-primary-700 dark:text-primary-300 shadow-sm ring-1 ring-primary-500/25"
                  : "text-neutral-600 dark:text-neutral-400 hover:text-neutral-900 dark:hover:text-neutral-200"
              )}
            >
              Discover
            </button>
            <button
              onClick={() => setTab("installed")}
              className={cn(
                "px-4 py-1.5 text-sm font-medium rounded-xl transition-all flex items-center gap-2",
                tab === "installed"
                  ? "bg-primary-500/15 text-primary-700 dark:text-primary-300 shadow-sm ring-1 ring-primary-500/25"
                  : "text-neutral-600 dark:text-neutral-400 hover:text-neutral-900 dark:hover:text-neutral-200"
              )}
            >
              Installed
              {installed.length > 0 && (
                <span className="px-1.5 py-0.5 text-[10px] font-bold rounded-full bg-primary-500 text-on-primary">
                  {installed.length}
                </span>
              )}
            </button>
            <button
              onClick={() => setTab("cloud")}
              className={cn(
                "px-4 py-1.5 text-sm font-medium rounded-xl transition-all flex items-center gap-2",
                tab === "cloud"
                  ? "bg-primary-500/15 text-primary-700 dark:text-primary-300 shadow-sm ring-1 ring-primary-500/25"
                  : "text-neutral-600 dark:text-neutral-400 hover:text-neutral-900 dark:hover:text-neutral-200"
              )}
            >
              Cloud
            </button>
          </div>
          {activeDownloadCount > 0 && (() => {
            const activeList = Object.values(downloads);
            const avgPercent = Math.round(
              activeList.reduce((acc, d) => acc + (d.percent ?? 0), 0) / activeList.length
            );
            const singleProgress = activeList.length === 1 ? activeList[0] : null;
            return (
              <span className="ml-2 px-2.5 py-1 text-[11px] font-bold rounded-full bg-primary-500/15 text-primary-700 dark:text-primary-300 tabular-nums animate-pulse">
                {singleProgress
                  ? singleProgress.status === "downloading"
                    ? `Downloading ${Math.round(singleProgress.percent ?? 0)}%`
                    : singleProgress.status === "connecting"
                    ? "Connecting..."
                    : "Preparing download..."
                  : `${activeDownloadCount} downloading (${avgPercent}%)`}
              </span>
            );
          })()}
        </div>
      </div>

      {/* Content */}
      <div className="flex-1 overflow-y-auto px-6 py-6">
        {/* ── Discover Tab ──────────────────────────────────────────────── */}
        {tab === "discover" && (
          <>
            {/* Search + Filters */}
            <div className="flex flex-wrap items-center gap-3 mb-6">
              <div className="relative flex-1 min-w-[220px] max-w-md">
                <Search className="absolute left-3.5 top-1/2 -translate-y-1/2 w-4 h-4 text-neutral-400" />
                <input
                  type="text"
                  value={search}
                  onChange={(e) => setSearch(e.target.value)}
                  placeholder="Search models..."
                  className="w-full pl-10 pr-4 py-2 text-sm rounded-full border border-neutral-200/80 dark:border-neutral-700/80 bg-white/90 dark:bg-neutral-900/90 text-neutral-900 dark:text-white placeholder:text-neutral-400 focus:outline-none focus:ring-2 focus:ring-primary-500/40"
                />
              </div>
              <div className="flex items-center gap-1.5 overflow-x-auto">
                {categories.map((cat) => (
                  <button
                    key={cat.id ?? "all"}
                    onClick={() => setActiveCategory(cat.id)}
                    className={cn(
                      "px-3 py-1.5 text-xs font-medium rounded-full whitespace-nowrap transition-colors",
                      activeCategory === cat.id
                        ? "bg-primary-500 text-on-primary"
                        : "bg-neutral-100 dark:bg-neutral-800 text-neutral-600 dark:text-neutral-400 hover:bg-neutral-200 dark:hover:bg-neutral-700"
                    )}
                  >
                    {cat.label}
                  </button>
                ))}
              </div>
              {/* Provider + Order By + M3 Grid / List View Toggle */}
              <div className="ml-auto flex flex-wrap items-center gap-2">
                <label className="inline-flex items-center gap-1.5 px-3 py-1 rounded-full bg-neutral-100/90 dark:bg-neutral-900 border border-neutral-200/75 dark:border-neutral-800 text-xs text-neutral-600 dark:text-neutral-300">
                  <Filter className="w-3.5 h-3.5 text-neutral-400 shrink-0" />
                  <span className="hidden sm:inline text-neutral-500">Provider</span>
                  <select
                    aria-label="Filter models by provider"
                    value={activeProvider}
                    onChange={(e) => setActiveProvider(e.target.value)}
                    className="bg-transparent font-medium text-neutral-800 dark:text-neutral-200 focus:outline-none cursor-pointer"
                  >
                    <option value="">All Providers</option>
                    {providerOptions.map((p) => (
                      <option key={p.label} value={p.label}>
                        {p.label} ({p.count})
                      </option>
                    ))}
                  </select>
                </label>
                <label className="inline-flex items-center gap-1.5 px-3 py-1 rounded-full bg-neutral-100/90 dark:bg-neutral-900 border border-neutral-200/75 dark:border-neutral-800 text-xs text-neutral-600 dark:text-neutral-300">
                  <ArrowUpDown className="w-3.5 h-3.5 text-neutral-400 shrink-0" />
                  <span className="hidden sm:inline text-neutral-500">Order by</span>
                  <select
                    aria-label="Order models by"
                    value={sortBy}
                    onChange={(e) => setPersistedSortBy(e.target.value as ModelSortBy)}
                    className="bg-transparent font-medium text-neutral-800 dark:text-neutral-200 focus:outline-none cursor-pointer"
                  >
                    <option value="recent">Most Recent</option>
                    <option value="best_fit">Best Hardware Fit</option>
                    <option value="size_asc">Smallest Size</option>
                    <option value="size_desc">Largest Size</option>
                    <option value="params_desc">Most Parameters</option>
                    <option value="name">Name (A–Z)</option>
                  </select>
                </label>
                <div className="inline-flex items-center gap-0.5 p-1 rounded-full bg-neutral-100/90 dark:bg-neutral-900 border border-neutral-200/75 dark:border-neutral-800">
                <button
                  type="button"
                  onClick={() => setPersistedViewMode("grid")}
                  className={cn(
                    "inline-flex items-center gap-1 px-2.5 py-1 rounded-full text-xs font-medium transition-all",
                    viewMode === "grid"
                      ? "bg-primary-500/15 text-primary-700 dark:text-primary-300 shadow-sm"
                      : "text-neutral-500 hover:text-neutral-800 dark:hover:text-neutral-200"
                  )}
                  title="Card Grid View"
                >
                  <LayoutGrid className="w-3.5 h-3.5" />
                  <span className="hidden sm:inline">Cards</span>
                </button>
                <button
                  type="button"
                  onClick={() => setPersistedViewMode("list")}
                  className={cn(
                    "inline-flex items-center gap-1 px-2.5 py-1 rounded-full text-xs font-medium transition-all",
                    viewMode === "list"
                      ? "bg-primary-500/15 text-primary-700 dark:text-primary-300 shadow-sm"
                      : "text-neutral-500 hover:text-neutral-800 dark:hover:text-neutral-200"
                  )}
                  title="Compact List View"
                >
                  <List className="w-3.5 h-3.5" />
                  <span className="hidden sm:inline">List</span>
                </button>
                </div>
              </div>
            </div>

            {/* SPEC-27: Best Model for Your Machine Hero Banner */}
            {bestModel && !hasActiveFilters && (
              <div className="mb-6 p-4 m3-card-tonal flex flex-col md:flex-row items-start md:items-center justify-between gap-4">
                <div>
                  <div className="flex items-center gap-2 text-xs font-bold uppercase tracking-wider text-primary-600 dark:text-primary-400 mb-1">
                    <Star className="w-3.5 h-3.5" />
                    Best Model for Your Machine
                    {hardwareProfile?.recommended_backend && (
                      <span className="px-2 py-0.5 rounded-full bg-primary-100 dark:bg-primary-900/40 text-[10px]">
                        {hardwareProfile.recommended_backend.toUpperCase()} Accelerated
                      </span>
                    )}
                  </div>
                  <h3 className="text-base font-bold text-neutral-900 dark:text-white">
                    {bestModel.name} ({bestModel.parameter_size} · {bestModel.quantization})
                  </h3>
                  <p className="text-xs text-neutral-600 dark:text-neutral-400 mt-0.5">
                    {bestModel.description} —{" "}
                    <span className="font-medium">
                      {bestModel.fit?.badge_label || `${bestModel.size_gb} GB`}
                      {bestModel.fit?.estimated_tps ? ` · ~${bestModel.fit.estimated_tps} tok/s` : ""}
                    </span>
                  </p>
                </div>
                <div className="shrink-0">
                  {bestModel.installed ? (
                    <span className="inline-flex items-center gap-1.5 px-3.5 py-2 text-xs font-semibold rounded-lg bg-emerald-100 dark:bg-emerald-500/20 text-emerald-700 dark:text-emerald-300">
                      <Check className="w-4 h-4" /> Ready on Disk
                    </span>
                  ) : downloads[bestModel.id] ? (
                    <div className="px-3 py-2 rounded-lg bg-white/80 dark:bg-neutral-900/80 border border-primary-500/25">
                      <DownloadProgressBar
                        modelId={bestModel.id}
                        progress={downloads[bestModel.id]}
                        onCancel={handleCancel}
                        barWidthClass="w-28"
                      />
                    </div>
                  ) : (
                    <button
                      onClick={() => handleDownload(bestModel.id)}
                      className="inline-flex items-center gap-1.5 px-4 py-2 text-xs font-semibold rounded-lg bg-primary-500 hover:bg-primary-600 text-on-primary transition-colors"
                    >
                      <Download className="w-4 h-4" />
                      {`1-Click Download (${bestModel.size_gb} GB)`}
                    </button>
                  )}
                </div>
              </div>
            )}

            {/* Recommended section */}
            {recommendedModels.length > 0 && !hasActiveFilters && (
              <div className="mb-8">
                <h2 className="flex items-center gap-2 text-sm font-semibold text-neutral-900 dark:text-white mb-3">
                  <Star className="w-4 h-4 text-primary-500" />
                  Recommended for You
                </h2>
                <div className={viewMode === "list" ? "space-y-2.5" : "grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-4"}>
                  {recommendedModels.map((m) =>
                    viewMode === "list" ? (
                      <ModelListRow
                        key={m.id}
                        model={m}
                        systemRam={systemInfo?.total_ram_gb ?? 8}
                        downloading={!!downloads[m.id]}
                        progress={downloads[m.id]}
                        onDownload={requestDownload}
                        onCancel={handleCancel}
                        onChat={handleOpenInChat}
                      />
                    ) : (
                      <ModelCard
                        key={m.id}
                        model={m}
                        systemRam={systemInfo?.total_ram_gb ?? 8}
                        downloading={!!downloads[m.id]}
                        progress={downloads[m.id]}
                        onDownload={requestDownload}
                        onCancel={handleCancel}
                        onChat={handleOpenInChat}
                      />
                    )
                  )}
                </div>
              </div>
            )}

            {/* All models */}
            <div>
              <h2 className="text-sm font-semibold text-neutral-900 dark:text-white mb-3">
                {hasActiveFilters ? `Results (${filteredCatalog.length})` : "All Models"}
              </h2>
              {(hasActiveFilters ? filteredCatalog : otherModels).length === 0 ? (
                <div className="text-center py-12 space-y-2">
                  <p className="text-sm text-neutral-500">No models found matching your filters.</p>
                  {hasActiveFilters && (
                    <button
                      type="button"
                      onClick={() => {
                        setSearch("");
                        setActiveCategory(null);
                        setActiveProvider("");
                      }}
                      className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium rounded-full bg-primary-500/15 text-primary-700 dark:text-primary-300 hover:bg-primary-500/25 transition-colors"
                    >
                      Clear filters
                    </button>
                  )}
                </div>
              ) : (
                <div className={viewMode === "list" ? "space-y-2.5" : "grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-4"}>
                  {(hasActiveFilters ? filteredCatalog : otherModels).map((m) =>
                    viewMode === "list" ? (
                      <ModelListRow
                        key={m.id}
                        model={m}
                        systemRam={systemInfo?.total_ram_gb ?? 8}
                        downloading={!!downloads[m.id]}
                        progress={downloads[m.id]}
                        onDownload={requestDownload}
                        onCancel={handleCancel}
                        onChat={handleOpenInChat}
                      />
                    ) : (
                      <ModelCard
                        key={m.id}
                        model={m}
                        systemRam={systemInfo?.total_ram_gb ?? 8}
                        downloading={!!downloads[m.id]}
                        progress={downloads[m.id]}
                        onDownload={requestDownload}
                        onCancel={handleCancel}
                        onChat={handleOpenInChat}
                      />
                    )
                  )}
                </div>
              )}
            </div>

            {/* Custom model input */}
            <div className="mt-8 p-4 rounded-xl border border-dashed border-neutral-300 dark:border-neutral-700 bg-white dark:bg-neutral-900">
              <div className="flex items-center gap-2 mb-2">
                <ExternalLink className="w-4 h-4 text-neutral-500" />
                <span className="text-sm font-medium text-neutral-900 dark:text-white">
                  Custom Model
                </span>
              </div>
              <p className="text-xs text-neutral-500 dark:text-neutral-400 mb-3">
                Don't see your model?{" "}
                <a
                  href="https://huggingface.co/models?sort=trending&search=gguf"
                  target="_blank"
                  rel="noopener noreferrer"
                  className="text-primary-500 hover:text-primary-400 underline underline-offset-2 inline-flex items-center gap-1"
                >
                  Browse GGUF models on HuggingFace
                  <ExternalLink className="w-3 h-3" />
                </a>{" "}
                and enter the repo and filename below.
              </p>
              <CustomModelInput onDownload={loadData} />
            </div>
          </>
        )}

        {/* ── Installed Tab ─────────────────────────────────────────────── */}
        {tab === "installed" && (
          <>
            {installed.length === 0 ? (
              <div className="text-center py-16">
                <HardDrive className="w-10 h-10 text-neutral-300 dark:text-neutral-600 mx-auto mb-3" />
                <h3 className="text-sm font-semibold text-neutral-900 dark:text-white mb-1">
                  No models installed
                </h3>
                <p className="text-xs text-neutral-500 dark:text-neutral-400 mb-4">
                  Browse the Discover tab to download your first model, or copy a .gguf file into the models folder and sync.
                </p>
                <div className="flex items-center justify-center gap-3">
                  <button
                    onClick={() => setTab("discover")}
                    className="px-4 py-2 text-sm font-medium rounded-lg bg-primary-500 text-on-primary hover:bg-primary-600 transition-colors"
                  >
                    Browse Models
                  </button>
                  <button
                    onClick={async () => {
                      await syncLocalModels().catch(() => {});
                      loadData();
                    }}
                    className="inline-flex items-center gap-1.5 px-4 py-2 text-sm font-medium rounded-lg border border-neutral-300 dark:border-neutral-600 text-neutral-700 dark:text-neutral-300 hover:bg-neutral-100 dark:hover:bg-neutral-800 transition-colors"
                  >
                    <RefreshCw className="w-3.5 h-3.5" />
                    Sync Models
                  </button>
                </div>
              </div>
            ) : (
              <div className="space-y-3">
                {diskUsage && (
                  <div className="flex items-center justify-between mb-4">
                    <div className="flex items-center gap-2 text-xs text-neutral-500">
                      <HardDrive className="w-3.5 h-3.5" />
                      {diskUsage.model_count} model{diskUsage.model_count !== 1 ? "s" : ""} ·{" "}
                      {diskUsage.models_gb} GB used · {diskUsage.disk_free_gb} GB free on disk
                    </div>
                    <button
                      onClick={async () => {
                        await syncLocalModels().catch(() => {});
                        loadData();
                      }}
                      className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium rounded-lg border border-neutral-200 dark:border-neutral-700 text-neutral-600 dark:text-neutral-400 hover:bg-neutral-100 dark:hover:bg-neutral-800 transition-colors"
                      title="Sync manually-added models to the database"
                    >
                      <RefreshCw className="w-3 h-3" />
                      Sync to DB
                    </button>
                  </div>
                )}
                {installed.map((m) => {
                  const modelMatchesLoaded =
                    !!loadedModelId &&
                    (loadedModelId === m.id ||
                      loadedModelId === m.id.replace(/^local:/, ""));
                  const { selectedRuntime } = getModelRuntimeState(
                    m,
                    runtimesOverview
                  );
                  const isLoadedOnSelectedRuntime =
                    modelMatchesLoaded &&
                    (!loadedRuntimeId || loadedRuntimeId === selectedRuntime);

                  return (
                    <InstalledRow
                      key={m.id}
                      model={m}
                      deleting={deletingId === m.id}
                      isLoaded={isLoadedOnSelectedRuntime}
                      preloading={preloadingId === m.id}
                      benchmarking={benchmarkingId === m.id}
                      benchmarkResult={benchmarks[m.id]}
                      runtimesOverview={runtimesOverview}
                      switchingRuntime={switchingRuntimeId === m.id}
                      onSelectRuntime={handleSelectModelRuntime}
                      onPreload={handlePreload}
                      onBenchmark={handleBenchmark}
                      onChat={handleOpenInChat}
                      onDelete={handleDelete}
                    />
                  );
                })}
              </div>
            )}
          </>
        )}

        {/* ── Cloud Tab ─────────────────────────────────────────────────── */}
        {tab === "cloud" && <CloudProvidersTab />}
      </div>

      {/* Won't Fit Hardware Guardrail Modal (SPEC-27) */}
      <Dialog
        open={!!wontFitGuardModel}
        onClose={() => setWontFitGuardModel(null)}
        title="Hardware Memory Guardrail"
        actions={
          <div className="flex items-center justify-end gap-2">
            <button
              type="button"
              onClick={() => setWontFitGuardModel(null)}
              className="px-4 py-2 text-xs font-medium rounded-lg border border-neutral-200 dark:border-neutral-700 text-neutral-700 dark:text-neutral-300 hover:bg-neutral-100 dark:hover:bg-neutral-800"
            >
              Cancel
            </button>
            {bestModel && !bestModel.installed && (
              <button
                type="button"
                onClick={() => {
                  const recId = bestModel.id;
                  setWontFitGuardModel(null);
                  void handleDownload(recId);
                }}
                className="px-4 py-2 text-xs font-semibold rounded-lg bg-primary-500 hover:bg-primary-600 text-on-primary"
              >
                Download Recommended ({bestModel.name})
              </button>
            )}
            <button
              type="button"
              onClick={() => {
                if (wontFitGuardModel) {
                  const id = wontFitGuardModel.id;
                  setWontFitGuardModel(null);
                  void handleDownload(id);
                }
              }}
              className="px-4 py-2 text-xs font-medium rounded-lg bg-amber-500 hover:bg-amber-600 text-white"
            >
              Download Anyway
            </button>
          </div>
        }
      >
        {wontFitGuardModel && (
          <div className="space-y-3 text-sm text-neutral-700 dark:text-neutral-300">
            <div className="flex items-start gap-3 p-3 rounded-xl bg-red-50 dark:bg-red-500/10 border border-red-200 dark:border-red-500/20 text-red-700 dark:text-red-300 text-xs">
              <AlertTriangle className="w-5 h-5 shrink-0 mt-0.5" />
              <div>
                <div className="font-semibold">
                  {wontFitGuardModel.name} requires ~{wontFitGuardModel.ram_required_gb} GB memory
                </div>
                <div className="mt-0.5">
                  {wontFitGuardModel.fit?.reason ||
                    `Your system has ${systemInfo?.total_ram_gb ?? 8} GB total RAM. Loading this model may cause heavy swap thrashing or out-of-memory errors.`}
                </div>
              </div>
            </div>
            {bestModel && (
              <p className="text-xs text-neutral-500 dark:text-neutral-400">
                For optimal speed on your machine, Hardware X-Ray recommends{" "}
                <strong className="text-neutral-900 dark:text-white">
                  {bestModel.name} ({bestModel.size_gb} GB)
                </strong>
                .
              </p>
            )}
          </div>
        )}
      </Dialog>

      {/* Error modal */}
      <Dialog
        open={!!errorModal}
        onClose={() => setErrorModal(null)}
        title={errorModal?.title || "Error"}
        actions={
          <button
            onClick={() => setErrorModal(null)}
            className="px-4 py-2 text-sm font-medium text-on-primary bg-primary-500 hover:bg-primary-600 rounded-lg transition-colors"
          >
            OK
          </button>
        }
      >
        <div className="flex items-start gap-3">
          <AlertTriangle className="w-5 h-5 text-amber-500 mt-0.5 shrink-0" />
          <p className="text-sm text-neutral-700 dark:text-neutral-300 whitespace-pre-wrap">
            {errorModal?.message}
          </p>
        </div>
      </Dialog>
    </div>
  );
}
