import { api, getApiBaseUrl, getSidecarToken } from "@/lib/transport";

// ── Types ──────────────────────────────────────────────────────────────

export interface SystemInfo {
  total_ram_gb: number;
  available_ram_gb: number;
  capped_ram_gb: number;
  os: string;
  arch: string;
  gpu: string | null;
  gpu_vram_gb: number | null;
  max_recommended_params: string;
}

export interface ModelCategory {
  id: string;
  label: string;
  icon: string;
  description: string;
}

export type RuntimeId = "llama-server" | "strata";
export type DefaultRuntimeMode = "auto" | RuntimeId;

export interface RuntimeCapabilities {
  supports_arbitrary_gguf: boolean;
  supports_vision_mmproj: boolean;
  supports_gbnf_grammar: boolean;
  supports_openai_tools: boolean;
  supports_fim_completions: boolean;
  supports_moe_expert_cache: boolean;
  supports_slot_kv_cache: boolean;
}

export interface RuntimeCompatibility {
  runtime_id: RuntimeId | string;
  compatible: boolean;
  recommended: boolean;
  reason: string;
  requires_repack?: boolean;
}

export interface ModelOffloadPlan {
  is_moe: boolean;
  active_gb: number;
  mode: "full_gpu" | "moe_hybrid_cache" | "partial_gpu" | "cpu";
  recommended_gpu_layers: number;
  recommended_cpu_moe: boolean;
  recommended_moe_cache_mib?: number | null;
  recommended_moe_cache_cpu_share?: number | null;
}

export interface ModelProfile {
  model_id: string;
  model_path: string;
  architecture: string;
  quantization: string;
  size_gb: number;
  context_length: number;
  block_count: number;
  expert_count: number;
  expert_used_count: number;
  is_moe: boolean;
  has_mmproj: boolean;
  mmproj_path?: string | null;
  strata_pack_dir?: string | null;
  strata_config_path?: string | null;
}

export interface ModelFit {
  verdict: "fits_gpu" | "partial_offload" | "wont_fit";
  badge_label: string;
  estimated_tps: number;
  recommended_n_ctx: number;
  reason: string;
  offload_plan?: ModelOffloadPlan;
}

export interface ModelCompatibilityResponse {
  model_id: string;
  is_moe?: boolean;
  profile: ModelProfile;
  compatibilities: RuntimeCompatibility[];
  supported_runtimes?: string[];
  selected_runtime: RuntimeId | string;
  offload_plan?: ModelOffloadPlan | null;
  fit?: ModelFit;
}

export interface HardwareProfile {
  os: string;
  arch: string;
  cpu_cores_physical: number;
  cpu_cores_logical: number;
  avx2: boolean;
  total_ram_gb: number;
  available_ram_gb: number;
  gpu_vendor: string | null;
  gpu_name: string | null;
  gpu_vram_gb: number | null;
  apple_unified_memory: boolean;
  recommended_backend: string;
}

export interface CatalogModel {
  id: string;
  name: string;
  family: string;
  provider: string;
  parameter_size: string;
  parameter_count: number;
  size_gb: number;
  ram_required_gb: number;
  ram_recommended_gb: number;
  categories: string[];
  description: string;
  quantization: string;
  context_window: number;
  supports_vision: boolean;
  supports_tools: boolean;
  quality_tier: "basic" | "good" | "great" | "best";
  speed_tier: "fast" | "medium" | "slow";
  hf_repo: string;
  hf_filename: string;
  logo_url?: string;
  chat_template: string;
  installed: boolean;
  is_recommended?: boolean;
  is_new?: boolean;
  released_at?: string;
  catalog_source?: string;
  ota_order?: number;
  fit?: ModelFit;
  is_moe?: boolean;
  supported_runtimes?: string[];
  selected_runtime?: string;
  runtime_compatibilities?: RuntimeCompatibility[];
}

export interface InstalledModel {
  id: string;
  name: string;
  filename: string;
  path: string;
  size_gb: number;
  provider: string;
  parameter_size: string;
  categories: string[];
  ram_required_gb: number | null;
  hf_repo?: string;
  modified_at: string;
  is_moe?: boolean;
  supported_runtimes?: string[];
  selected_runtime?: string;
  runtime_compatibilities?: RuntimeCompatibility[];
}

export interface DiskUsage {
  models_gb: number;
  model_count: number;
  disk_free_gb: number;
  disk_total_gb: number;
}

export interface DownloadProgress {
  status: "starting" | "connecting" | "downloading" | "done" | "error" | "cancelled";
  model_id?: string;
  completed?: number;
  total?: number;
  percent?: number;
  completed_mb?: number;
  total_mb?: number;
  speed?: number;
  path?: string;
  detail?: string;
  already_exists?: boolean;
}

// ── API calls ──────────────────────────────────────────────────────────

const BASE = "/local-models";

export async function getSystemInfo(): Promise<SystemInfo> {
  const { data } = await api.get<SystemInfo>(`${BASE}/system-info`);
  return data;
}

export async function getCatalog(params?: {
  category?: string;
  max_ram_gb?: number;
}): Promise<{
  models: CatalogModel[];
  total: number;
  system_ram_gb: number;
  max_recommended_params: string;
  categories: ModelCategory[];
  hardware?: HardwareProfile;
  hardware_profile?: HardwareProfile;
  best_for_machine?: CatalogModel | null;
  recommended_model_id?: string | null;
}> {
  const query = new URLSearchParams();
  if (params?.category) query.set("category", params.category);
  if (params?.max_ram_gb) query.set("max_ram_gb", String(params.max_ram_gb));
  const qs = query.toString();
  const path = qs ? `${BASE}/catalog?${qs}` : `${BASE}/catalog`;
  const { data } = await api.get<{
    models: CatalogModel[];
    total: number;
    system_ram_gb: number;
    max_recommended_params: string;
    categories: ModelCategory[];
    hardware?: HardwareProfile;
    hardware_profile?: HardwareProfile;
    best_for_machine?: CatalogModel | null;
    recommended_model_id?: string | null;
  }>(path);
  return {
    ...data,
    hardware_profile: data.hardware_profile ?? data.hardware,
  };
}

export async function getHardwareProfile(rescan = false): Promise<HardwareProfile> {
  const { data } = await api.get<HardwareProfile>(
    `${BASE}/hardware${rescan ? "?rescan=true" : ""}`
  );
  return data;
}

export interface HfSearchModel {
  repo_id: string;
  author: string;
  name: string;
  downloads: number;
  likes: number;
  verified_quantizer: boolean;
}

export interface HfRepoFile {
  filename: string;
  size_bytes: number;
  size_gb: number;
  quantization: string;
  fit: ModelFit;
  is_recommended_quant: boolean;
  mmproj_filename?: string | null;
}

export async function searchHfGgufModels(
  query = "",
  verifiedOnly = true
): Promise<{ models: HfSearchModel[] }> {
  const params = new URLSearchParams({
    query,
    verified_only: String(verifiedOnly),
  });
  const { data } = await api.get<{ models: HfSearchModel[] }>(
    `${BASE}/hf-search?${params.toString()}`
  );
  return data;
}

export async function listHfRepoGgufFiles(repoId: string): Promise<{
  repo_id: string;
  files: HfRepoFile[];
  recommended_filename: string | null;
  recommended_mmproj?: string | null;
  mmproj_files: { filename: string; size_bytes?: number; size_gb: number; sha256?: string | null }[];
  supports_vision?: boolean;
}> {
  const params = new URLSearchParams({ repo_id: repoId });
  const { data } = await api.get<{
    repo_id: string;
    files: HfRepoFile[];
    recommended_filename: string | null;
    recommended_mmproj?: string | null;
    mmproj_files: { filename: string; size_bytes?: number; size_gb: number; sha256?: string | null }[];
    supports_vision?: boolean;
  }>(`${BASE}/hf-repo-files?${params.toString()}`);
  return data;
}

export async function importLocalGguf(
  sourcePath: string,
  copyFile = false
): Promise<{ status: string; model: InstalledModel; synced: number }> {
  const { data } = await api.post<{
    status: string;
    model: InstalledModel;
    synced: number;
  }>(`${BASE}/import`, {
    source_path: sourcePath,
    copy_file: copyFile,
  });
  return data;
}

export async function getRecommended(limit = 3): Promise<{
  models: CatalogModel[];
  system_ram_gb: number;
  max_recommended_params: string;
}> {
  const { data } = await api.get<{
    models: CatalogModel[];
    system_ram_gb: number;
    max_recommended_params: string;
  }>(`${BASE}/recommended?limit=${limit}`);
  return data;
}

export async function getInstalledModels(): Promise<{
  models: InstalledModel[];
  count: number;
  disk_usage: DiskUsage;
}> {
  const { data } = await api.get<{
    models: InstalledModel[];
    count: number;
    disk_usage: DiskUsage;
  }>(`${BASE}/installed`);
  return data;
}

export async function deleteModel(
  modelId: string
): Promise<{ status: string; freed_gb?: number }> {
  const { data } = await api.delete<{ status: string; freed_gb?: number }>(
    `${BASE}/${modelId}`
  );
  return data;
}

export async function getDiskUsage(): Promise<DiskUsage> {
  const { data } = await api.get<DiskUsage>(`${BASE}/disk-usage`);
  return data;
}

export interface LoadedModelStatus {
  loaded: boolean;
  model_id?: string;
  idle_seconds?: number;
  n_ctx?: number;
  gpu_active?: boolean;
  gpu_offload_supported?: boolean;
  n_gpu_layers?: number;
  cpu_fallback?: boolean;
  fallback_reason?: string | null;
  n_ctx_reduced?: boolean;
  supports_vision?: boolean;
  runtime_backend?: string | null;
  active_runtime_id?: string | null;
  active_runtime_name?: string | null;
  offload_mode?: string | null;
}

const COMPUTE_BACKEND_LABELS: Record<string, string> = {
  cuda: "CUDA",
  metal: "Metal",
  vulkan: "Vulkan",
};

export function formatComputeBackendLabel(backend?: string | null): string | null {
  const normalized = (backend || "").trim().toLowerCase();
  if (!normalized || normalized === "cpu" || normalized === "auto") {
    return null;
  }
  return COMPUTE_BACKEND_LABELS[normalized] ?? normalized.toUpperCase();
}

export async function getLoadedModel(): Promise<LoadedModelStatus> {
  const { data } = await api.get<LoadedModelStatus>(`${BASE}/loaded`);
  return { ...data, loaded: Boolean(data.loaded ?? data.model_id) };
}

// ── Download with SSE progress ─────────────────────────────────────────

async function readSseProgressStream(
  response: Response,
  onProgress: (progress: DownloadProgress) => void
): Promise<void> {
  if (!response.ok) {
    onProgress({ status: "error", detail: `HTTP ${response.status}` });
    return;
  }

  const reader = response.body?.getReader();
  if (!reader) {
    onProgress({ status: "error", detail: "No response body" });
    return;
  }

  const decoder = new TextDecoder();
  let buffer = "";

  const emitLine = (rawLine: string) => {
    const trimmed = rawLine.trim();
    if (trimmed.startsWith("data:")) {
      const jsonStr = trimmed.slice(5).trim();
      if (!jsonStr) return;
      try {
        const parsed = JSON.parse(jsonStr) as DownloadProgress;
        onProgress(parsed);
      } catch {
        // skip malformed lines
      }
    }
  };

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;

    buffer += decoder.decode(value, { stream: true });
    const lines = buffer.split("\n");
    buffer = lines.pop() || "";

    for (const line of lines) {
      emitLine(line);
    }
  }

  const tail = buffer + decoder.decode();
  if (tail.trim()) {
    for (const line of tail.split("\n")) {
      emitLine(line);
    }
  }
}

export async function downloadModel(
  modelId: string,
  onProgress: (progress: DownloadProgress) => void,
  signal?: AbortSignal
): Promise<void> {
  const baseUrl = await getApiBaseUrl();
  const url = `${baseUrl}${BASE}/download`;
  const token = await getSidecarToken();
  const headers: Record<string, string> = { "Content-Type": "application/json" };
  if (token) {
    headers["X-ContextuAI-Token"] = token;
  }

  const response = await fetch(url, {
    method: "POST",
    headers,
    body: JSON.stringify({ model_id: modelId }),
    signal,
  });

  await readSseProgressStream(response, onProgress);
}

export async function getActiveDownloads(): Promise<{
  downloads: Record<string, DownloadProgress>;
}> {
  const { data } = await api.get<{
    downloads: Record<string, DownloadProgress>;
  }>(`${BASE}/downloads/active`);
  return data;
}

export async function cancelDownload(
  modelId: string
): Promise<{ status: string }> {
  const { data } = await api.post<{ status: string }>(
    `${BASE}/download/cancel`,
    { model_id: modelId }
  );
  return data;
}

/** Sync downloaded models into the DB so they appear in the chat dropdown. */
export async function syncLocalModels(): Promise<{ synced: number }> {
  const { data } = await api.post<{ synced: number }>("/local-models/sync");
  return data;
}

export interface BenchmarkResult {
  model_id: string;
  tokens_generated?: number;
  elapsed_seconds?: number;
  elapsed_ms?: number;
  tokens_per_second: number;
  prompt_tokens_per_second?: number | null;
  ttft_ms?: number | null;
  words_per_second?: number;
  speed_label?: string;
  load_time_ms?: number | null;
  memory_rss_mb?: number | null;
  timings_source?: "engine" | "wall_clock";
  n_ctx?: number | null;
  context_window?: number;
  gpu_offload?: boolean;
  gpu_active?: boolean;
  active_runtime_id?: string | null;
  active_runtime_name?: string | null;
  offload_mode?: string | null;
}

/** Preload a local GGUF model into RAM/VRAM so first-token latency is instant (SPEC-09). */
export async function preloadLocalModel(
  modelId: string,
  runtimeId?: RuntimeId
): Promise<{
  status?: string;
  model_id?: string;
  context_window?: number;
  active_runtime_id?: string | null;
  offload_mode?: string | null;
}> {
  const clean = modelId.replace(/^local:/, "");
  const body = runtimeId ? { runtime_id: runtimeId } : {};
  const { data } = await api.post<{
    status?: string;
    model_id?: string;
    context_window?: number;
    active_runtime_id?: string | null;
    offload_mode?: string | null;
  }>(`${BASE}/${encodeURIComponent(clean)}/preload`, body);
  return data;
}

/** Run a quick 64-token warmup + speed benchmark on a local GGUF model (SPEC-15). */
export async function benchmarkLocalModel(
  modelId: string,
  runtimeId?: RuntimeId
): Promise<BenchmarkResult> {
  const clean = modelId.replace(/^local:/, "");
  const body = runtimeId ? { runtime_id: runtimeId } : {};
  const { data } = await api.post<BenchmarkResult>(
    `${BASE}/${encodeURIComponent(clean)}/benchmark`,
    body
  );
  return data;
}

export interface RuntimeStatus {
  available: boolean;
  binary_path?: string | null;
  tag?: string;
  backend?: string;
  requested_backend?: string;
  recommended_backend?: string;
  supports_gpu_offload?: boolean;
  running?: boolean;
  base_url?: string | null;
  port?: number | null;
  cache_dir?: string;
  last_error?: string | null;
}

export interface ManagedRuntimeInfo extends RuntimeStatus {
  runtime_id: RuntimeId | string;
  display_name: string;
  license: string;
  capabilities?: RuntimeCapabilities;
  installable?: boolean;
}

export interface RuntimesOverviewResponse {
  runtimes: ManagedRuntimeInfo[];
  default_runtime: DefaultRuntimeMode;
  model_runtime_overrides: Record<string, RuntimeId | "auto" | string>;
  active_runtime_id?: RuntimeId | string | null;
}

function normalizeRuntimesOverview(raw: RuntimesOverviewResponse | {
  runtimes: ManagedRuntimeInfo[] | Record<string, ManagedRuntimeInfo>;
  default_runtime?: DefaultRuntimeMode;
  model_runtime_overrides?: Record<string, string>;
  active_runtime_id?: string | null;
}): RuntimesOverviewResponse {
  const runtimesList = Array.isArray(raw.runtimes)
    ? raw.runtimes
    : Object.values(raw.runtimes ?? {});
  return {
    runtimes: runtimesList,
    default_runtime: raw.default_runtime ?? "auto",
    model_runtime_overrides: raw.model_runtime_overrides ?? {},
    active_runtime_id: raw.active_runtime_id ?? null,
  };
}

export async function getRuntimeStatus(): Promise<RuntimeStatus> {
  const { data } = await api.get<RuntimeStatus>(`${BASE}/runtime/status`);
  return data;
}

export async function getManagedRuntimes(): Promise<RuntimesOverviewResponse> {
  const { data } = await api.get<RuntimesOverviewResponse>(`${BASE}/runtimes`);
  return normalizeRuntimesOverview(data);
}

export async function updateRuntimeConfig(payload: {
  default_runtime?: DefaultRuntimeMode;
  model_id?: string;
  runtime_id?: RuntimeId | "auto";
}): Promise<RuntimesOverviewResponse> {
  const { data } = await api.post<RuntimesOverviewResponse>(
    `${BASE}/runtimes/config`,
    payload
  );
  return normalizeRuntimesOverview(data);
}

export async function getModelRuntimeCompatibility(
  modelId: string
): Promise<ModelCompatibilityResponse> {
  const clean = modelId.replace(/^local:/, "");
  const { data } = await api.get<ModelCompatibilityResponse>(
    `${BASE}/${encodeURIComponent(clean)}/compatibility`
  );
  return data;
}

export async function unloadLocalModel(): Promise<{ status: string }> {
  const { data } = await api.post<{ status: string }>(`${BASE}/unload`, {});
  return data;
}

export async function installRuntime(
  backend: string | undefined,
  onProgress: (progress: DownloadProgress) => void,
  signal?: AbortSignal,
  runtimeId?: RuntimeId
): Promise<void> {
  const baseUrl = await getApiBaseUrl();
  const url = `${baseUrl}${BASE}/runtime/install`;
  const token = await getSidecarToken();
  const headers: Record<string, string> = { "Content-Type": "application/json" };
  if (token) {
    headers["X-ContextuAI-Token"] = token;
  }

  const bodyPayload: { backend?: string; runtime_id?: RuntimeId } = {};
  if (backend) bodyPayload.backend = backend;
  if (runtimeId) bodyPayload.runtime_id = runtimeId;

  const response = await fetch(url, {
    method: "POST",
    headers,
    body: JSON.stringify(bodyPayload),
    signal,
  });

  await readSseProgressStream(response, onProgress);
}

/** Refresh curated catalog from OTA manifest cache (SPEC-34). */
export async function refreshModelCatalog(): Promise<{
  status?: string;
  total_models?: number;
  new_models?: number;
}> {
  const { data } = await api.post<{
    status?: string;
    total_models?: number;
    new_models?: number;
  }>(`${BASE}/catalog/refresh`, {});
  return data;
}
