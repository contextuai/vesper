import { api } from "@/lib/transport";

export type TriggerType = "manual" | "interval" | "cron" | "folder_watch";
export type ExecutionPolicy = "read_only" | "ask_approval" | "trusted";
export type TargetType = "prompt" | "code_task";
export type RunStatus =
  | "running"
  | "completed"
  | "awaiting_approval"
  | "approved"
  | "rejected"
  | "failed"
  | "blocked_policy"
  | "deferred";

export interface CodeTaskConfig {
  workspace_root: string;
  team?: Record<string, unknown>;
  base_branch?: string | null;
  timeout_seconds?: number;
  [key: string]: unknown;
}

export interface Automation {
  id: string;
  name: string;
  description?: string | null;
  prompt: string;
  model_id: string;
  knowledge_base_id?: string | null;
  trigger_type: TriggerType;
  interval_minutes?: number | null;
  cron_expression?: string | null;
  watch_folder_path?: string | null;
  execution_policy: ExecutionPolicy;
  output_save_path?: string | null;
  target_type?: TargetType;
  code_task_config?: CodeTaskConfig | null;
  max_tokens: number;
  timeout_seconds: number;
  enabled: boolean;
  misfire_catchup: boolean;
  last_run_at?: string | null;
  last_run_status?: string | null;
  next_run_at?: string | null;
  run_count: number;
  created_at?: string | null;
  updated_at?: string | null;
}

export interface AutomationCreateInput {
  name: string;
  description?: string | null;
  prompt: string;
  model_id: string;
  knowledge_base_id?: string | null;
  trigger_type: TriggerType;
  interval_minutes?: number | null;
  cron_expression?: string | null;
  watch_folder_path?: string | null;
  execution_policy: ExecutionPolicy;
  output_save_path?: string | null;
  target_type?: TargetType;
  code_task_config?: CodeTaskConfig | null;
  max_tokens: number;
  timeout_seconds: number;
  enabled: boolean;
  misfire_catchup: boolean;
}

export interface AutomationRun {
  id: string;
  automation_id: string;
  automation_name: string;
  status: RunStatus;
  trigger_source: string;
  dry_run: boolean;
  model_id: string;
  output_text: string;
  error_message?: string | null;
  citations: Array<{ index: number; source: string; score?: number | null; page?: number | null }>;
  folder_changes: string[];
  proposed_artifact_path?: string | null;
  artifact_written: boolean;
  code_task_id?: string | null;
  diff_summary?: Record<string, unknown> | null;
  dlp_redactions: number;
  dlp_categories: string[];
  prompt_tokens: number;
  completion_tokens: number;
  duration_ms: number;
  review_note?: string | null;
  reviewed_at?: string | null;
  started_at?: string | null;
  completed_at?: string | null;
}

export interface AutomationTemplate {
  id: string;
  name: string;
  description: string;
  prompt: string;
  trigger_type: TriggerType;
  interval_minutes?: number | null;
  cron_expression?: string | null;
  execution_policy: ExecutionPolicy;
  max_tokens: number;
  timeout_seconds: number;
}

export interface AutomationsListResponse {
  automations: Automation[];
  pending_approvals: number;
  policy_allowed: boolean;
}

export interface SchedulerStatus {
  running: boolean;
  policy_allowed: boolean;
  tick_seconds: number;
  in_flight_count: number;
  last_tick_at?: string | null;
  pending_approvals: number;
}

const BASE = "/automations";

export async function listAutomations(): Promise<AutomationsListResponse> {
  const { data } = await api.get<AutomationsListResponse>(BASE);
  return data;
}

export async function listAutomationTemplates(): Promise<AutomationTemplate[]> {
  const { data } = await api.get<{ templates: AutomationTemplate[] }>(`${BASE}/templates`);
  return data.templates ?? [];
}

export async function getSchedulerStatus(): Promise<SchedulerStatus> {
  const { data } = await api.get<SchedulerStatus>(`${BASE}/scheduler-status`);
  return data;
}

export async function listAutomationRuns(params?: {
  automation_id?: string;
  status?: string;
  limit?: number;
}): Promise<AutomationRun[]> {
  const qs = new URLSearchParams();
  if (params?.automation_id) qs.set("automation_id", params.automation_id);
  if (params?.status) qs.set("status", params.status);
  if (params?.limit) qs.set("limit", String(params.limit));
  const suffix = qs.toString() ? `?${qs.toString()}` : "";
  const { data } = await api.get<{ runs: AutomationRun[] }>(`${BASE}/runs${suffix}`);
  return data.runs ?? [];
}

export async function createAutomation(input: AutomationCreateInput): Promise<Automation> {
  const { data } = await api.post<Automation>(BASE, input);
  return data;
}

export async function updateAutomation(
  id: string,
  patch: Partial<AutomationCreateInput>
): Promise<Automation> {
  const { data } = await api.put<Automation>(`${BASE}/${encodeURIComponent(id)}`, patch);
  return data;
}

export async function deleteAutomation(id: string): Promise<void> {
  await api.delete(`${BASE}/${encodeURIComponent(id)}`);
}

export async function runAutomation(id: string, dryRun = false): Promise<AutomationRun> {
  const { data } = await api.post<AutomationRun>(
    `${BASE}/${encodeURIComponent(id)}/run`,
    { dry_run: dryRun }
  );
  return data;
}

export async function approveAutomationRun(
  runId: string,
  note?: string
): Promise<AutomationRun> {
  const { data } = await api.post<AutomationRun>(
    `${BASE}/runs/${encodeURIComponent(runId)}/approve`,
    { note: note || null }
  );
  return data;
}

export async function rejectAutomationRun(
  runId: string,
  note?: string
): Promise<AutomationRun> {
  const { data } = await api.post<AutomationRun>(
    `${BASE}/runs/${encodeURIComponent(runId)}/reject`,
    { note: note || null }
  );
  return data;
}

// ── Close-to-Tray background mode IPC helpers ────────────────────────────────

const TRAY_STORAGE_KEY = "vesper.keep_running_in_tray";
const isTauri = typeof window !== "undefined" && "__TAURI_INTERNALS__" in window;

export async function getKeepRunningInTray(): Promise<boolean> {
  if (isTauri) {
    try {
      const { invoke } = await import("@tauri-apps/api/core");
      return Boolean(await invoke<boolean>("get_keep_running_in_tray"));
    } catch {
      return true;
    }
  }
  try {
    const raw = localStorage.getItem(TRAY_STORAGE_KEY);
    return raw === null ? true : raw === "1";
  } catch {
    return true;
  }
}

export async function setKeepRunningInTray(enabled: boolean): Promise<boolean> {
  if (isTauri) {
    const { invoke } = await import("@tauri-apps/api/core");
    return Boolean(await invoke<boolean>("set_keep_running_in_tray", { enabled }));
  }
  try {
    localStorage.setItem(TRAY_STORAGE_KEY, enabled ? "1" : "0");
  } catch {
    // ignore storage errors
  }
  return enabled;
}
