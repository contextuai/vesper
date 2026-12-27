import { api, streamSseEvents } from "@/lib/transport";
import type { Automation } from "@/lib/api/automations-client";

export type OrchestrationMode = "delegated" | "decomposed";
export type SubAgentRole = "coder" | "tester" | "reviewer" | "researcher";
export type CodeTaskStatus =
  | "draft"
  | "planning"
  | "awaiting_plan_approval"
  | "running"
  | "awaiting_permission"
  | "ready_to_apply"
  | "completed"
  | "applied"
  | "discarded"
  | "failed"
  | "aborted"
  | "blocked_policy";

export interface SubAgentRoleConfig {
  id: string;
  name: string;
  role: SubAgentRole;
  model_id: string;
  description: string;
  system_prompt: string;
  allow_edit: boolean;
  allow_shell: boolean;
}

export interface CodingTeamConfig {
  orchestrator_model_id: string;
  orchestration_mode: OrchestrationMode;
  sub_agents: SubAgentRoleConfig[];
  auto_approve_plan: boolean;
  run_reviewer_pass: boolean;
}

export interface CodeSubtaskSpec {
  id: string;
  title: string;
  description: string;
  assigned_agent_id?: string | null;
  assigned_model_id: string;
  status: string;
  worktree_path?: string | null;
  branch_name?: string | null;
  output_summary: string;
  diff_summary?: Record<string, unknown> | null;
  error_message?: string | null;
}

export interface CodeTaskCreateInput {
  title: string;
  prompt: string;
  workspace_root: string;
  team?: Partial<CodingTeamConfig>;
  base_branch?: string | null;
  timeout_seconds?: number;
}

export interface CodePermissionItem {
  id: string;
  session_id?: string;
  permission: string;
  patterns: string[];
  metadata: Record<string, unknown>;
  title: string;
  child_key?: string;
  status?: string;
  decision?: "allow" | "deny";
  resolved_at?: string;
}

export interface CodeDiffFile {
  path: string;
  status: string;
  additions: number;
  deletions: number;
}

export interface CodeDiffResponse {
  files: CodeDiffFile[];
  patch: string;
  has_changes: boolean;
}

export interface CodeStreamEvent {
  type: string;
  task_id?: string;
  status?: CodeTaskStatus;
  subtasks?: CodeSubtaskSpec[];
  pending_permissions?: CodePermissionItem[];
  events?: CodeStreamEvent[];
  diff_summary?: Record<string, unknown> | null;
  permission?: CodePermissionItem;
  permission_id?: string;
  decision?: "allow" | "deny";
  commit_sha?: string;
  data?: unknown;
  [key: string]: unknown;
}

export interface CodeTask {
  id: string;
  _id?: string;
  title: string;
  prompt: string;
  workspace_root: string;
  base_branch?: string | null;
  base_commit?: string | null;
  team: CodingTeamConfig;
  orchestration_mode: OrchestrationMode;
  timeout_seconds: number;
  status: CodeTaskStatus;
  worktree_path?: string | null;
  branch_name?: string | null;
  session_id?: string | null;
  subtasks: CodeSubtaskSpec[];
  pending_permissions: CodePermissionItem[];
  permission_history: CodePermissionItem[];
  events: CodeStreamEvent[];
  output_summary: string;
  diff_summary?: {
    files?: CodeDiffFile[];
    has_changes?: boolean;
    [key: string]: unknown;
  } | null;
  review_summary?: string | null;
  applied_commit_sha?: string | null;
  applied_at?: string | null;
  error_message?: string | null;
  created_at?: string | null;
  updated_at?: string | null;
}

export interface CodingModelInfo {
  id: string;
  name: string;
  provider: string;
  is_cloud: boolean;
  parameter_size?: string | null;
  context_window?: number | null;
  supports_tools: boolean;
  fit?: Record<string, unknown> | null;
  readiness?: {
    tier?: "optimal" | "caution" | "not_recommended" | string;
    label?: string;
    reasons?: string[];
    recommended_n_ctx?: number | null;
    supports_tools?: boolean | null;
    is_cloud?: boolean;
    [key: string]: unknown;
  };
}

export interface CodingPreset {
  id: string;
  name: string;
  description: string;
  team: CodingTeamConfig;
}

export interface RuntimeStatus {
  runtime_id: string;
  display_name: string;
  license: string;
  installable: boolean;
  available: boolean;
  binary_path: string | null;
  tag: string;
  running: boolean;
  active_sessions: number;
  active_task_ids: string[];
  cache_dir: string;
  spec: Record<string, unknown> | null;
  last_error: string | null;
  policy_allowed: boolean;
}

export interface RuntimeInstallEvent {
  status: "starting" | "downloading" | "verifying" | "extracting" | "done" | "error" | string;
  tag?: string;
  filename?: string;
  binary_path?: string;
  percent?: number;
  already_exists?: boolean;
  detail?: string;
  error?: string;
  blocked?: boolean;
  url?: string;
  [key: string]: unknown;
}

export interface CodeApplyInput {
  target_branch?: string | null;
  commit_message?: string | null;
}

export interface CodePromoteAutomationInput {
  name: string;
  description?: string | null;
  trigger_type: "manual" | "interval" | "cron" | "folder_watch";
  interval_minutes?: number | null;
  cron_expression?: string | null;
  watch_folder_path?: string | null;
  execution_policy: "read_only" | "ask_approval" | "trusted";
}

const BASE = "/code";

export async function getRuntimeStatus(): Promise<RuntimeStatus> {
  const { data } = await api.get<RuntimeStatus>(`${BASE}/runtime/status`);
  return data;
}

export function installOpenCodeRuntime(
  params?: { tag?: string | null; expected_sha256?: string | null },
  signal?: AbortSignal
): AsyncGenerator<RuntimeInstallEvent> {
  return streamSseEvents<RuntimeInstallEvent>(
    "POST",
    `${BASE}/runtime/install`,
    params ?? {},
    signal
  );
}

export async function listCodingModels(): Promise<CodingModelInfo[]> {
  const { data } = await api.get<{ models: CodingModelInfo[] }>(`${BASE}/models`);
  return data.models ?? [];
}

export async function listCodingPresets(): Promise<CodingPreset[]> {
  const { data } = await api.get<{ presets: CodingPreset[] }>(`${BASE}/presets`);
  return data.presets ?? [];
}

export async function listCodeTasks(
  limit = 100
): Promise<{ tasks: CodeTask[]; policy_allowed: boolean }> {
  const qs = new URLSearchParams({ limit: String(limit) });
  const { data } = await api.get<{ tasks: CodeTask[]; policy_allowed: boolean }>(
    `${BASE}/tasks?${qs.toString()}`
  );
  return data;
}

export async function createCodeTask(input: CodeTaskCreateInput): Promise<CodeTask> {
  const { data } = await api.post<CodeTask>(`${BASE}/tasks`, input);
  return data;
}

export async function getCodeTask(taskId: string): Promise<CodeTask> {
  const { data } = await api.get<CodeTask>(
    `${BASE}/tasks/${encodeURIComponent(taskId)}`
  );
  return data;
}

export function streamCodeTask(
  taskId: string,
  signal?: AbortSignal
): AsyncGenerator<CodeStreamEvent> {
  return streamSseEvents<CodeStreamEvent>(
    "GET",
    `${BASE}/tasks/${encodeURIComponent(taskId)}/stream`,
    undefined,
    signal
  );
}

export async function approveCodePlan(
  taskId: string,
  subtasks: CodeSubtaskSpec[],
  executeNow = true
): Promise<CodeTask> {
  const { data } = await api.post<CodeTask>(
    `${BASE}/tasks/${encodeURIComponent(taskId)}/plan/approve`,
    { subtasks, execute_now: executeNow }
  );
  return data;
}

export async function resolveCodePermission(
  taskId: string,
  permissionId: string,
  decision: "allow" | "deny",
  rememberForSession = false
): Promise<CodeTask> {
  const { data } = await api.post<CodeTask>(
    `${BASE}/tasks/${encodeURIComponent(taskId)}/permissions/${encodeURIComponent(permissionId)}`,
    { decision, remember_for_session: rememberForSession }
  );
  return data;
}

export async function getCodeTaskDiff(taskId: string): Promise<CodeDiffResponse> {
  const { data } = await api.get<CodeDiffResponse>(
    `${BASE}/tasks/${encodeURIComponent(taskId)}/diff`
  );
  return data;
}

export async function applyCodeTask(
  taskId: string,
  input?: CodeApplyInput
): Promise<{ task: CodeTask; apply_result: Record<string, unknown> }> {
  const { data } = await api.post<{
    task: CodeTask;
    apply_result: Record<string, unknown>;
  }>(`${BASE}/tasks/${encodeURIComponent(taskId)}/apply`, input ?? {});
  return data;
}

export async function discardCodeTask(taskId: string): Promise<CodeTask> {
  const { data } = await api.post<CodeTask>(
    `${BASE}/tasks/${encodeURIComponent(taskId)}/discard`
  );
  return data;
}

export async function abortCodeTask(taskId: string): Promise<CodeTask> {
  const { data } = await api.post<CodeTask>(
    `${BASE}/tasks/${encodeURIComponent(taskId)}/abort`
  );
  return data;
}

export async function promoteCodeTaskToAutomation(
  taskId: string,
  input: CodePromoteAutomationInput
): Promise<Automation> {
  const { data } = await api.post<Automation>(
    `${BASE}/tasks/${encodeURIComponent(taskId)}/promote-automation`,
    input
  );
  return data;
}
