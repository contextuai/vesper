import { useCallback, useEffect, useMemo, useState } from "react";
import { Link } from "react-router-dom";
import {
  AlertCircle,
  ArrowUpRight,
  Check,
  Clock,
  Code2,
  Eye,
  FileText,
  FlaskConical,
  FolderOpen,
  GitBranch,
  Inbox,
  Loader2,
  Lock,
  Pencil,
  Play,
  Plus,
  RefreshCw,
  Shield,
  ShieldCheck,
  Trash2,
  X,
  Zap,
} from "lucide-react";
import {
  Badge,
  Button,
  Dialog,
  Input,
  M3Card,
  M3EmptyState,
  M3PageHeader,
  M3StatTile,
  Select,
  Tabs,
  Textarea,
} from "@/components/ui";
import { Switch } from "@/components/ui/switch";
import {
  approveAutomationRun,
  createAutomation,
  deleteAutomation,
  getKeepRunningInTray,
  getSchedulerStatus,
  listAutomations,
  listAutomationRuns,
  listAutomationTemplates,
  rejectAutomationRun,
  runAutomation,
  setKeepRunningInTray,
  updateAutomation,
  type Automation,
  type AutomationCreateInput,
  type AutomationRun,
  type AutomationTemplate,
  type ExecutionPolicy,
  type RunStatus,
  type SchedulerStatus,
  type TargetType,
  type TriggerType,
} from "@/lib/api/automations-client";
import {
  listCodingPresets,
  type CodingPreset,
  type OrchestrationMode,
} from "@/lib/api/code-client";
import { getModels, type ModelConfig } from "@/lib/api/models-client";
import {
  listKnowledgeBases,
  type KnowledgeBase,
} from "@/lib/api/knowledge-base-client";

const CRON_PRESETS = [
  { label: "Weekdays 8:30 AM (UTC)", value: "30 8 * * 1-5" },
  { label: "Daily 9:00 AM (UTC)", value: "0 9 * * *" },
  { label: "Mondays 9:00 AM (UTC)", value: "0 9 * * 1" },
  { label: "Every 6 hours", value: "0 */6 * * *" },
];

const DEFAULT_FORM: AutomationCreateInput = {
  name: "",
  description: "",
  prompt: "",
  model_id: "__DEFAULT__",
  knowledge_base_id: null,
  trigger_type: "manual",
  interval_minutes: 60,
  cron_expression: "30 8 * * 1-5",
  watch_folder_path: "",
  execution_policy: "read_only",
  output_save_path: "",
  target_type: "prompt",
  code_task_config: null,
  max_tokens: 2048,
  timeout_seconds: 120,
  enabled: true,
  misfire_catchup: true,
};

function policyBadge(policy: ExecutionPolicy) {
  if (policy === "trusted") {
    return (
      <Badge variant="warning" dot>
        Trusted
      </Badge>
    );
  }
  if (policy === "ask_approval") {
    return (
      <Badge variant="info" dot>
        Ask Approval
      </Badge>
    );
  }
  return (
    <Badge variant="default" dot>
      Read-Only
    </Badge>
  );
}

function statusBadge(status: RunStatus) {
  switch (status) {
    case "completed":
    case "approved":
      return (
        <Badge variant="success" dot>
          {status === "approved" ? "Approved" : "Completed"}
        </Badge>
      );
    case "awaiting_approval":
      return (
        <Badge variant="info" dot>
          Awaiting Approval
        </Badge>
      );
    case "running":
      return (
        <Badge variant="default" dot>
          Running
        </Badge>
      );
    case "deferred":
      return (
        <Badge variant="warning" dot>
          Deferred (GPU Busy)
        </Badge>
      );
    case "rejected":
    case "blocked_policy":
      return (
        <Badge variant="warning" dot>
          {status === "blocked_policy" ? "Blocked by Policy" : "Rejected"}
        </Badge>
      );
    case "failed":
    default:
      return (
        <Badge variant="error" dot>
          Failed
        </Badge>
      );
  }
}

function formatTrigger(a: Automation): string {
  if (a.trigger_type === "interval") return `Every ${a.interval_minutes ?? 60}m`;
  if (a.trigger_type === "cron") return `Cron: ${a.cron_expression ?? ""}`;
  if (a.trigger_type === "folder_watch") return "Folder Watch";
  return "Manual";
}

function formatDateTime(iso?: string | null): string {
  if (!iso) return "—";
  try {
    return new Date(iso).toLocaleString();
  } catch {
    return iso;
  }
}

function DiffSummaryPill({
  diffSummary,
}: {
  diffSummary?: Record<string, unknown> | null;
}) {
  if (!diffSummary) return null;
  const files = Array.isArray(diffSummary.files) ? diffSummary.files : [];
  const fileCount = Number(diffSummary.file_count ?? files.length ?? 0);
  const additions = Number(diffSummary.additions ?? 0);
  const deletions = Number(diffSummary.deletions ?? 0);
  if (fileCount === 0 && additions === 0 && deletions === 0 && !diffSummary.has_changes) {
    return null;
  }
  return (
    <span className="inline-flex items-center gap-1.5 px-2 py-0.5 rounded-lg text-[11px] font-mono bg-neutral-100 dark:bg-neutral-800 text-neutral-700 dark:text-neutral-300">
      <span>
        {fileCount} {fileCount === 1 ? "file" : "files"}
      </span>
      <span className="text-emerald-600 dark:text-emerald-400">+{additions}</span>
      <span>/</span>
      <span className="text-red-600 dark:text-red-400">-{deletions}</span>
    </span>
  );
}

function CodeTaskLink({ codeTaskId }: { codeTaskId?: string | null }) {
  if (!codeTaskId) return null;
  return (
    <Link
      to={`/code?task=${encodeURIComponent(codeTaskId)}`}
      className="inline-flex items-center gap-1 px-2 py-0.5 rounded-lg text-[11px] font-medium bg-primary-500/10 text-primary-700 dark:text-primary-300 hover:bg-primary-500/20 transition-colors"
    >
      <Code2 className="w-3 h-3" />
      <span>Open in Coding Agent</span>
      <ArrowUpRight className="w-3 h-3" />
    </Link>
  );
}

export default function AutomationsPage() {
  const [activeTab, setActiveTab] = useState("routines");
  const [automations, setAutomations] = useState<Automation[]>([]);
  const [runs, setRuns] = useState<AutomationRun[]>([]);
  const [templates, setTemplates] = useState<AutomationTemplate[]>([]);
  const [scheduler, setScheduler] = useState<SchedulerStatus | null>(null);
  const [policyAllowed, setPolicyAllowed] = useState(true);
  const [pendingApprovals, setPendingApprovals] = useState(0);
  const [keepInTray, setKeepInTray] = useState(true);

  const [models, setModels] = useState<ModelConfig[]>([]);
  const [knowledgeBases, setKnowledgeBases] = useState<KnowledgeBase[]>([]);
  const [presets, setPresets] = useState<CodingPreset[]>([]);

  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [runningIds, setRunningIds] = useState<Record<string, boolean>>({});
  const [expandedRuns, setExpandedRuns] = useState<Record<string, boolean>>({});
  const [reviewNotes, setReviewNotes] = useState<Record<string, string>>({});

  // Create / edit dialog state
  const [dialogOpen, setDialogOpen] = useState(false);
  const [editingId, setEditingId] = useState<string | null>(null);
  const [form, setForm] = useState<AutomationCreateInput>(DEFAULT_FORM);
  const [codeWorkspaceRoot, setCodeWorkspaceRoot] = useState("");
  const [codeBaseBranch, setCodeBaseBranch] = useState("");
  const [codePresetId, setCodePresetId] = useState("");
  const [codeOrchestratorModelId, setCodeOrchestratorModelId] = useState("__DEFAULT__");
  const [codeOrchestrationMode, setCodeOrchestrationMode] =
    useState<OrchestrationMode>("delegated");
  const [saving, setSaving] = useState(false);
  const [formError, setFormError] = useState<string | null>(null);

  const loadAll = useCallback(async () => {
    setError(null);
    try {
      const [listRes, runsRes, tmplRes, schedRes, trayPref] = await Promise.all([
        listAutomations(),
        listAutomationRuns({ limit: 50 }),
        listAutomationTemplates(),
        getSchedulerStatus().catch(() => null),
        getKeepRunningInTray(),
      ]);
      setAutomations(listRes.automations ?? []);
      setPendingApprovals(listRes.pending_approvals ?? 0);
      setPolicyAllowed(listRes.policy_allowed ?? true);
      setRuns(runsRes);
      setTemplates(tmplRes);
      if (schedRes) setScheduler(schedRes);
      setKeepInTray(trayPref);
    } catch (err) {
      setError(
        err instanceof Error ? err.message : "Failed to load automations"
      );
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void loadAll();
    getModels().then(setModels).catch(() => {});
    listKnowledgeBases().then(setKnowledgeBases).catch(() => {});
    listCodingPresets().then(setPresets).catch(() => {});
  }, [loadAll]);

  const modelOptions = useMemo(() => {
    const opts = [{ value: "__DEFAULT__", label: "Default Active Model" }];
    for (const m of models) {
      const id = m.id;
      if (id && !opts.some((o) => o.value === id)) {
        opts.push({
          value: id,
          label: m.name || id,
        });
      }
    }
    return opts;
  }, [models]);

  const kbOptions = useMemo(() => {
    const opts = [{ value: "", label: "None (no Local Docs context)" }];
    for (const kb of knowledgeBases) {
      const id = (kb as { id?: string; _id?: string }).id || (kb as { _id?: string })._id || "";
      if (id) {
        opts.push({ value: id, label: kb.name || id });
      }
    }
    return opts;
  }, [knowledgeBases]);

  const awaitingRuns = useMemo(
    () => runs.filter((r) => r.status === "awaiting_approval"),
    [runs]
  );

  const openCreateDialog = (template?: AutomationTemplate) => {
    setEditingId(null);
    setFormError(null);
    setCodeWorkspaceRoot("");
    setCodeBaseBranch("");
    setCodePresetId("");
    setCodeOrchestratorModelId("__DEFAULT__");
    setCodeOrchestrationMode("delegated");
    if (template) {
      setForm({
        ...DEFAULT_FORM,
        name: template.name,
        description: template.description,
        prompt: template.prompt,
        trigger_type: template.trigger_type,
        interval_minutes: template.interval_minutes ?? 60,
        cron_expression: template.cron_expression ?? "30 8 * * 1-5",
        execution_policy: template.execution_policy,
        max_tokens: template.max_tokens,
        timeout_seconds: template.timeout_seconds,
      });
    } else {
      setForm(DEFAULT_FORM);
    }
    setDialogOpen(true);
  };

  const openEditDialog = (item: Automation) => {
    setEditingId(item.id);
    setFormError(null);
    const targetType: TargetType = item.target_type ?? "prompt";
    const cfg = item.code_task_config ?? null;
    const team = (cfg?.team ?? {}) as Record<string, unknown>;
    setCodeWorkspaceRoot(cfg?.workspace_root ?? "");
    setCodeBaseBranch(cfg?.base_branch ?? "");
    setCodePresetId("");
    setCodeOrchestratorModelId(
      String(team.orchestrator_model_id || item.model_id || "__DEFAULT__")
    );
    setCodeOrchestrationMode(
      team.orchestration_mode === "decomposed" ? "decomposed" : "delegated"
    );
    setForm({
      name: item.name,
      description: item.description ?? "",
      prompt: item.prompt,
      model_id: item.model_id || "__DEFAULT__",
      knowledge_base_id: item.knowledge_base_id ?? null,
      trigger_type: item.trigger_type,
      interval_minutes: item.interval_minutes ?? 60,
      cron_expression: item.cron_expression ?? "30 8 * * 1-5",
      watch_folder_path: item.watch_folder_path ?? "",
      execution_policy: item.execution_policy,
      output_save_path: item.output_save_path ?? "",
      target_type: targetType,
      code_task_config: cfg,
      max_tokens: item.max_tokens,
      timeout_seconds: item.timeout_seconds,
      enabled: item.enabled,
      misfire_catchup: item.misfire_catchup,
    });
    setDialogOpen(true);
  };

  const handleSave = async () => {
    if (!form.name.trim() || !form.prompt.trim()) {
      setFormError("Name and prompt are required.");
      return;
    }
    const isCodeTask = form.target_type === "code_task";
    if (isCodeTask && !codeWorkspaceRoot.trim()) {
      setFormError("Workspace root is required for Coding Agent tasks.");
      return;
    }
    setSaving(true);
    setFormError(null);
    try {
      const selectedPreset = presets.find((p) => p.id === codePresetId);
      const existingTeam =
        (form.code_task_config?.team as Record<string, unknown> | undefined) ?? {};
      const baseTeam = selectedPreset?.team ?? existingTeam;
      const effectiveOrchModel =
        codeOrchestratorModelId || form.model_id || "__DEFAULT__";

      const payload: AutomationCreateInput = {
        ...form,
        name: form.name.trim(),
        description: form.description?.trim() || null,
        prompt: form.prompt.trim(),
        model_id: isCodeTask ? effectiveOrchModel : form.model_id,
        knowledge_base_id: isCodeTask ? null : form.knowledge_base_id || null,
        interval_minutes:
          form.trigger_type === "interval" ? Number(form.interval_minutes || 60) : null,
        cron_expression:
          form.trigger_type === "cron" ? form.cron_expression?.trim() || null : null,
        watch_folder_path:
          form.trigger_type === "folder_watch"
            ? form.watch_folder_path?.trim() || null
            : null,
        output_save_path: isCodeTask ? null : form.output_save_path?.trim() || null,
        target_type: isCodeTask ? "code_task" : "prompt",
        code_task_config: isCodeTask
          ? {
              workspace_root: codeWorkspaceRoot.trim(),
              base_branch: codeBaseBranch.trim() || null,
              team: {
                ...baseTeam,
                orchestrator_model_id: effectiveOrchModel,
                orchestration_mode: codeOrchestrationMode,
              },
            }
          : null,
        max_tokens: Number(form.max_tokens || 2048),
        timeout_seconds: Number(form.timeout_seconds || 120),
      };
      if (editingId) {
        await updateAutomation(editingId, payload);
      } else {
        await createAutomation(payload);
      }
      setDialogOpen(false);
      await loadAll();
    } catch (err) {
      setFormError(
        err instanceof Error ? err.message : "Failed to save automation"
      );
    } finally {
      setSaving(false);
    }
  };

  const handleToggleEnabled = async (item: Automation, enabled: boolean) => {
    try {
      await updateAutomation(item.id, { enabled });
      await loadAll();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to update routine");
    }
  };

  const handleDelete = async (item: Automation) => {
    try {
      await deleteAutomation(item.id);
      await loadAll();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to delete routine");
    }
  };

  const handleRun = async (item: Automation, dryRun: boolean) => {
    setRunningIds((prev) => ({ ...prev, [item.id]: true }));
    setError(null);
    try {
      const result = await runAutomation(item.id, dryRun);
      await loadAll();
      setExpandedRuns((prev) => ({ ...prev, [result.id]: true }));
      setActiveTab(result.status === "awaiting_approval" ? "approvals" : "runs");
    } catch (err) {
      setError(err instanceof Error ? err.message : "Automation run failed");
    } finally {
      setRunningIds((prev) => ({ ...prev, [item.id]: false }));
    }
  };

  const handleReview = async (runId: string, decision: "approve" | "reject") => {
    setError(null);
    try {
      const note = reviewNotes[runId];
      if (decision === "approve") {
        await approveAutomationRun(runId, note);
      } else {
        await rejectAutomationRun(runId, note);
      }
      await loadAll();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Review action failed");
    }
  };

  const handleTrayToggle = async (next: boolean) => {
    try {
      const saved = await setKeepRunningInTray(next);
      setKeepInTray(saved);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Unable to update tray mode");
    }
  };

  const activeCount = automations.filter((a) => a.enabled).length;

  return (
    <div className="flex flex-col min-h-full">
      <M3PageHeader
        icon={<Zap className="w-5 h-5" />}
        title="Automations"
        subtitle="Governed local schedules, folder watchers, dry-run previews, and approval-gated outputs."
        actions={
          <>
            <div className="hidden sm:flex items-center gap-2 px-3 py-1.5 rounded-full border border-neutral-200 dark:border-neutral-800 bg-white/80 dark:bg-neutral-900/80">
              <span className="text-xs font-medium text-neutral-600 dark:text-neutral-300">
                Close-to-Tray
              </span>
              <Switch
                size="sm"
                checked={keepInTray}
                onChange={handleTrayToggle}
                label="Keep Vesper running in background tray"
              />
            </div>
            <Button variant="secondary" size="sm" onClick={() => void loadAll()}>
              <RefreshCw className="w-3.5 h-3.5" />
              Refresh
            </Button>
            <Button
              variant="primary"
              size="sm"
              pill
              disabled={!policyAllowed}
              onClick={() => openCreateDialog()}
              data-testid="new-automation-btn"
            >
              <Plus className="w-4 h-4" />
              New Automation
            </Button>
          </>
        }
      >
        <div className="grid grid-cols-2 lg:grid-cols-4 gap-3">
          <M3StatTile
            label="Active Routines"
            value={activeCount}
            sublabel={`${automations.length} total configured`}
            icon={<Zap className="w-4 h-4" />}
          />
          <M3StatTile
            label="Pending Approvals"
            value={pendingApprovals}
            sublabel={pendingApprovals > 0 ? "Awaiting review" : "All clear"}
            icon={<ShieldCheck className="w-4 h-4" />}
            accent={pendingApprovals > 0}
          />
          <M3StatTile
            label="Recent Runs"
            value={runs.length}
            sublabel="Audit-logged executions"
            icon={<Inbox className="w-4 h-4" />}
          />
          <M3StatTile
            label="Scheduler"
            value={!policyAllowed ? "Policy Disabled" : scheduler?.running ? "Running" : "Idle"}
            sublabel={
              scheduler?.tick_seconds ? `Sweep every ${scheduler.tick_seconds}s` : "Background loop"
            }
            icon={<Clock className="w-4 h-4" />}
          />
        </div>
      </M3PageHeader>

      <div className="flex-1 p-6 max-w-6xl w-full mx-auto space-y-5">
        {!policyAllowed && (
          <div className="flex items-center gap-2.5 p-3.5 rounded-2xl border border-amber-200 dark:border-amber-500/30 bg-amber-50/70 dark:bg-amber-500/10 text-xs text-amber-800 dark:text-amber-200">
            <Lock className="w-4 h-4 shrink-0" />
            <span>
              Background automations are disabled by enterprise policy (
              <code className="font-mono">allow_automations=false</code>). Update policy settings or contact your administrator.
            </span>
          </div>
        )}

        {error && (
          <div className="flex items-center gap-2.5 p-3.5 rounded-2xl border border-red-200 dark:border-red-500/30 bg-red-50/70 dark:bg-red-500/10 text-xs text-red-700 dark:text-red-300">
            <AlertCircle className="w-4 h-4 shrink-0" />
            <span>{error}</span>
          </div>
        )}

        <Tabs
          activeTab={activeTab}
          onChange={setActiveTab}
          tabs={[
            { id: "routines", label: "Routines", icon: <Zap className="w-4 h-4" /> },
            { id: "runs", label: "Run Inbox", icon: <Inbox className="w-4 h-4" />, badge: runs.length || undefined },
            {
              id: "approvals",
              label: "Approvals",
              icon: <Shield className="w-4 h-4" />,
              badge: pendingApprovals || undefined,
            },
          ]}
        />

        {loading ? (
          <div className="flex items-center justify-center py-16 text-sm text-neutral-500 gap-2">
            <Loader2 className="w-4 h-4 animate-spin" />
            Loading automations...
          </div>
        ) : activeTab === "routines" ? (
          <div className="space-y-6">
            {automations.length === 0 ? (
              <M3EmptyState
                icon={<Zap className="w-6 h-6" />}
                title="No automations yet"
                description="Create a governed schedule, folder watcher, or manual briefing. Every run passes through DLP, Airplane Lock, and optional approval gates."
                action={
                  <Button
                    variant="primary"
                    pill
                    disabled={!policyAllowed}
                    onClick={() => openCreateDialog()}
                  >
                    <Plus className="w-4 h-4" />
                    Create First Automation
                  </Button>
                }
              />
            ) : (
              <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
                {automations.map((item) => {
                  const isRunning = Boolean(runningIds[item.id]);
                  return (
                    <M3Card key={item.id} className="p-5 flex flex-col gap-4">
                      <div className="flex items-start justify-between gap-3">
                        <div className="min-w-0">
                          <div className="flex items-center gap-2 flex-wrap">
                            <h3 className="text-sm font-semibold text-neutral-900 dark:text-white truncate">
                              {item.name}
                            </h3>
                            {item.target_type === "code_task" && (
                              <Badge variant="info">Coding Agent</Badge>
                            )}
                            {policyBadge(item.execution_policy)}
                          </div>
                          {item.description && (
                            <p className="text-xs text-neutral-500 dark:text-neutral-400 mt-1 line-clamp-2">
                              {item.description}
                            </p>
                          )}
                        </div>
                        <Switch
                          size="sm"
                          checked={item.enabled}
                          disabled={!policyAllowed}
                          onChange={(checked) => void handleToggleEnabled(item, checked)}
                          label={`Toggle ${item.name}`}
                        />
                      </div>

                      <div className="flex flex-wrap items-center gap-2 text-[11px] text-neutral-600 dark:text-neutral-400">
                        <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded-lg bg-neutral-100 dark:bg-neutral-800">
                          {item.trigger_type === "folder_watch" ? (
                            <FolderOpen className="w-3 h-3" />
                          ) : (
                            <Clock className="w-3 h-3" />
                          )}
                          {formatTrigger(item)}
                        </span>
                        <span className="px-2 py-0.5 rounded-lg bg-neutral-100 dark:bg-neutral-800 font-mono">
                          {item.model_id === "__DEFAULT__" ? "Default model" : item.model_id}
                        </span>
                        {item.target_type === "code_task" && item.code_task_config?.workspace_root && (
                          <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded-lg bg-neutral-100 dark:bg-neutral-800 truncate max-w-[220px] font-mono">
                            <GitBranch className="w-3 h-3 shrink-0" />
                            <span className="truncate">{item.code_task_config.workspace_root}</span>
                          </span>
                        )}
                        {item.output_save_path && (
                          <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded-lg bg-neutral-100 dark:bg-neutral-800 truncate max-w-[200px]">
                            <FileText className="w-3 h-3 shrink-0" />
                            <span className="truncate">{item.output_save_path}</span>
                          </span>
                        )}
                      </div>

                      <div className="text-[11px] text-neutral-500 dark:text-neutral-400 flex flex-wrap justify-between gap-2 pt-2 border-t border-neutral-100 dark:border-neutral-800">
                        <span>Next: {formatDateTime(item.next_run_at)}</span>
                        <span>
                          Runs: {item.run_count}
                          {item.last_run_status ? ` · ${item.last_run_status}` : ""}
                        </span>
                      </div>

                      <div className="flex items-center justify-between gap-2 flex-wrap">
                        <div className="flex items-center gap-2">
                          <Button
                            variant="secondary"
                            size="sm"
                            disabled={!policyAllowed || isRunning}
                            onClick={() => void handleRun(item, true)}
                          >
                            {isRunning ? (
                              <Loader2 className="w-3.5 h-3.5 animate-spin" />
                            ) : (
                              <FlaskConical className="w-3.5 h-3.5" />
                            )}
                            Dry Run
                          </Button>
                          <Button
                            variant="primary"
                            size="sm"
                            disabled={!policyAllowed || isRunning}
                            onClick={() => void handleRun(item, false)}
                          >
                            <Play className="w-3.5 h-3.5" />
                            Run Now
                          </Button>
                        </div>
                        <div className="flex items-center gap-1">
                          <Button
                            variant="ghost"
                            size="sm"
                            onClick={() => openEditDialog(item)}
                            title="Edit automation"
                          >
                            <Pencil className="w-3.5 h-3.5" />
                          </Button>
                          <Button
                            variant="ghost"
                            size="sm"
                            onClick={() => void handleDelete(item)}
                            title="Delete automation"
                          >
                            <Trash2 className="w-3.5 h-3.5" />
                          </Button>
                        </div>
                      </div>
                    </M3Card>
                  );
                })}
              </div>
            )}

            {/* Starter Templates */}
            {templates.length > 0 && (
              <div className="space-y-3">
                <h2 className="text-xs font-semibold uppercase tracking-wider text-neutral-500 dark:text-neutral-400">
                  Starter Templates
                </h2>
                <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
                  {templates.map((t) => (
                    <M3Card
                      key={t.id}
                      variant="tonal"
                      className="p-4 flex items-start justify-between gap-3"
                    >
                      <div className="min-w-0">
                        <div className="flex items-center gap-2 flex-wrap">
                          <span className="text-sm font-semibold text-neutral-900 dark:text-white">
                            {t.name}
                          </span>
                          {policyBadge(t.execution_policy)}
                        </div>
                        <p className="text-xs text-neutral-600 dark:text-neutral-400 mt-1">
                          {t.description}
                        </p>
                      </div>
                      <Button
                        variant="secondary"
                        size="sm"
                        disabled={!policyAllowed}
                        onClick={() => openCreateDialog(t)}
                      >
                        Use
                      </Button>
                    </M3Card>
                  ))}
                </div>
              </div>
            )}
          </div>
        ) : activeTab === "runs" ? (
          runs.length === 0 ? (
            <M3EmptyState
              icon={<Inbox className="w-6 h-6" />}
              title="No runs yet"
              description="Run or dry-run an automation to see output previews, DLP redactions, citations, and execution telemetry here."
            />
          ) : (
            <div className="space-y-3">
              {runs.map((run) => {
                const expanded = Boolean(expandedRuns[run.id]);
                return (
                  <M3Card key={run.id} className="p-4 space-y-3">
                    <div className="flex flex-wrap items-center justify-between gap-3">
                      <div className="flex items-center gap-2 flex-wrap min-w-0">
                        <span className="text-sm font-semibold text-neutral-900 dark:text-white">
                          {run.automation_name}
                        </span>
                        {statusBadge(run.status)}
                        {run.dry_run && <Badge variant="info">Dry Run</Badge>}
                        {run.dlp_redactions > 0 && (
                          <Badge variant="warning">
                            DLP: {run.dlp_redactions} redacted
                          </Badge>
                        )}
                        <DiffSummaryPill diffSummary={run.diff_summary} />
                        <CodeTaskLink codeTaskId={run.code_task_id} />
                      </div>
                      <div className="flex items-center gap-2 text-[11px] text-neutral-500 dark:text-neutral-400">
                        <span>{run.trigger_source}</span>
                        <span>·</span>
                        <span>{run.duration_ms}ms</span>
                        <span>·</span>
                        <span>{formatDateTime(run.started_at)}</span>
                        <Button
                          variant="ghost"
                          size="sm"
                          onClick={() =>
                            setExpandedRuns((prev) => ({
                              ...prev,
                              [run.id]: !expanded,
                            }))
                          }
                        >
                          <Eye className="w-3.5 h-3.5" />
                          {expanded ? "Hide" : "Inspect"}
                        </Button>
                      </div>
                    </div>

                    {run.error_message && (
                      <div className="text-xs text-red-600 dark:text-red-400 bg-red-50/60 dark:bg-red-500/10 rounded-xl px-3 py-2">
                        {run.error_message}
                      </div>
                    )}

                    {expanded && (
                      <div className="space-y-3 pt-2 border-t border-neutral-100 dark:border-neutral-800">
                        <pre className="whitespace-pre-wrap text-xs font-sans bg-neutral-50 dark:bg-neutral-950 border border-neutral-200 dark:border-neutral-800 rounded-xl p-3 text-neutral-800 dark:text-neutral-200 max-h-96 overflow-y-auto">
                          {run.output_text || "(no output text)"}
                        </pre>
                        {run.citations.length > 0 && (
                          <div className="flex flex-wrap gap-1.5">
                            {run.citations.map((c) => (
                              <Badge key={c.index} variant="default">
                                [{c.index}] {c.source}
                              </Badge>
                            ))}
                          </div>
                        )}
                        {run.proposed_artifact_path && (
                          <p className="text-[11px] text-neutral-500 dark:text-neutral-400 font-mono">
                            Artifact: {run.proposed_artifact_path}{" "}
                            {run.artifact_written ? "(written)" : "(not written)"}
                          </p>
                        )}
                        {run.status === "awaiting_approval" && (
                          <div className="flex items-center gap-2">
                            <Button
                              variant="primary"
                              size="sm"
                              onClick={() => void handleReview(run.id, "approve")}
                            >
                              <Check className="w-3.5 h-3.5" />
                              Approve
                            </Button>
                            <Button
                              variant="secondary"
                              size="sm"
                              onClick={() => void handleReview(run.id, "reject")}
                            >
                              <X className="w-3.5 h-3.5" />
                              Reject
                            </Button>
                          </div>
                        )}
                      </div>
                    )}
                  </M3Card>
                );
              })}
            </div>
          )
        ) : awaitingRuns.length === 0 ? (
          <M3EmptyState
            icon={<ShieldCheck className="w-6 h-6" />}
            title="Approval queue is clear"
            description="Outputs from automations using the Ask Approval policy will wait here before any artifact is written to disk."
          />
        ) : (
          <div className="space-y-4">
            {awaitingRuns.map((run) => (
              <M3Card key={run.id} className="p-5 space-y-3">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div className="flex items-center gap-2 flex-wrap">
                    <span className="text-sm font-semibold text-neutral-900 dark:text-white">
                      {run.automation_name}
                    </span>
                    {statusBadge(run.status)}
                    {run.dlp_redactions > 0 && (
                      <Badge variant="warning">
                        DLP: {run.dlp_redactions} redacted
                      </Badge>
                    )}
                    <DiffSummaryPill diffSummary={run.diff_summary} />
                    <CodeTaskLink codeTaskId={run.code_task_id} />
                  </div>
                  <span className="text-xs text-neutral-500">
                    {formatDateTime(run.started_at)}
                  </span>
                </div>

                {run.proposed_artifact_path && (
                  <p className="text-xs font-mono text-neutral-600 dark:text-neutral-300 bg-neutral-100 dark:bg-neutral-800/80 px-3 py-1.5 rounded-lg">
                    Will write to: {run.proposed_artifact_path}
                  </p>
                )}

                <pre className="whitespace-pre-wrap text-xs font-sans bg-neutral-50 dark:bg-neutral-950 border border-neutral-200 dark:border-neutral-800 rounded-xl p-3 text-neutral-800 dark:text-neutral-200 max-h-80 overflow-y-auto">
                  {run.output_text || "(empty output)"}
                </pre>

                <Input
                  placeholder="Optional review note..."
                  value={reviewNotes[run.id] ?? ""}
                  onChange={(e) =>
                    setReviewNotes((prev) => ({ ...prev, [run.id]: e.target.value }))
                  }
                />

                <div className="flex items-center justify-end gap-2">
                  <Button
                    variant="secondary"
                    size="sm"
                    onClick={() => void handleReview(run.id, "reject")}
                  >
                    <X className="w-3.5 h-3.5" />
                    Reject
                  </Button>
                  <Button
                    variant="primary"
                    size="sm"
                    onClick={() => void handleReview(run.id, "approve")}
                  >
                    <Check className="w-3.5 h-3.5" />
                    Approve &amp; Save
                  </Button>
                </div>
              </M3Card>
            ))}
          </div>
        )}
      </div>

      {/* Create / Edit Dialog */}
      <Dialog
        open={dialogOpen}
        onClose={() => setDialogOpen(false)}
        title={editingId ? "Edit Automation" : "New Automation"}
        className="max-w-2xl"
        actions={
          <>
            <Button variant="ghost" onClick={() => setDialogOpen(false)}>
              Cancel
            </Button>
            <Button variant="primary" onClick={() => void handleSave()} disabled={saving}>
              {saving ? <Loader2 className="w-4 h-4 animate-spin" /> : null}
              {editingId ? "Save Changes" : "Create Automation"}
            </Button>
          </>
        }
      >
        <div className="space-y-4">
          {formError && (
            <div className="text-xs text-red-700 dark:text-red-300 bg-red-50 dark:bg-red-500/10 border border-red-200 dark:border-red-500/30 rounded-xl px-3 py-2">
              {formError}
            </div>
          )}

          <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
            <Input
              label="Name"
              placeholder="e.g., Morning Local Docs Briefing"
              value={form.name}
              onChange={(e) => setForm((f) => ({ ...f, name: e.target.value }))}
            />
            <Input
              label="Description (optional)"
              placeholder="Short summary of what this routine produces"
              value={form.description ?? ""}
              onChange={(e) => setForm((f) => ({ ...f, description: e.target.value }))}
            />
          </div>

          <Select
            label="Target Type"
            value={form.target_type ?? "prompt"}
            onChange={(e) =>
              setForm((f) => ({
                ...f,
                target_type: e.target.value as TargetType,
              }))
            }
            options={[
              { value: "prompt", label: "Prompt Routine" },
              { value: "code_task", label: "Coding Agent Task" },
            ]}
          />

          <Textarea
            label="Prompt"
            rows={4}
            placeholder="Supports {date} and {folder_changes} placeholders..."
            value={form.prompt}
            onChange={(e) => setForm((f) => ({ ...f, prompt: e.target.value }))}
          />

          {form.target_type === "code_task" ? (
            <div className="rounded-xl border border-neutral-200 dark:border-neutral-800 bg-neutral-50/70 dark:bg-neutral-900/70 p-4 space-y-3">
              <div className="flex items-center gap-2 text-xs font-semibold text-neutral-800 dark:text-neutral-200">
                <Code2 className="w-4 h-4 text-primary-500" />
                <span>Coding Agent Configuration</span>
              </div>
              <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
                <Input
                  label="Workspace Root"
                  placeholder="/Users/you/Projects/my-repo"
                  value={codeWorkspaceRoot}
                  onChange={(e) => setCodeWorkspaceRoot(e.target.value)}
                />
                <Input
                  label="Base Branch (optional)"
                  placeholder="main"
                  value={codeBaseBranch}
                  onChange={(e) => setCodeBaseBranch(e.target.value)}
                />
              </div>
              <div className="grid grid-cols-1 sm:grid-cols-3 gap-3">
                <Select
                  label="Team Preset"
                  value={codePresetId}
                  onChange={(e) => {
                    const nextId = e.target.value;
                    setCodePresetId(nextId);
                    const preset = presets.find((p) => p.id === nextId);
                    if (preset) {
                      setCodeOrchestratorModelId(
                        preset.team.orchestrator_model_id || "__DEFAULT__"
                      );
                      setCodeOrchestrationMode(preset.team.orchestration_mode);
                    }
                  }}
                  options={[
                    { value: "", label: "Custom / Default Team" },
                    ...presets.map((p) => ({ value: p.id, label: p.name })),
                  ]}
                />
                <Select
                  label="Orchestrator Model"
                  value={codeOrchestratorModelId}
                  onChange={(e) => setCodeOrchestratorModelId(e.target.value)}
                  options={modelOptions}
                />
                <Select
                  label="Orchestration Mode"
                  value={codeOrchestrationMode}
                  onChange={(e) =>
                    setCodeOrchestrationMode(e.target.value as OrchestrationMode)
                  }
                  options={[
                    { value: "delegated", label: "Delegated" },
                    { value: "decomposed", label: "Step-by-Step Plan" },
                  ]}
                />
              </div>
            </div>
          ) : (
            <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
              <Select
                label="Model"
                value={form.model_id}
                onChange={(e) => setForm((f) => ({ ...f, model_id: e.target.value }))}
                options={modelOptions}
              />
              <Select
                label="Local Docs Knowledge Base"
                value={form.knowledge_base_id ?? ""}
                onChange={(e) =>
                  setForm((f) => ({
                    ...f,
                    knowledge_base_id: e.target.value || null,
                  }))
                }
                options={kbOptions}
              />
            </div>
          )}

          <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
            <Select
              label="Trigger"
              value={form.trigger_type}
              onChange={(e) =>
                setForm((f) => ({
                  ...f,
                  trigger_type: e.target.value as TriggerType,
                }))
              }
              options={[
                { value: "manual", label: "Manual only" },
                { value: "interval", label: "Interval (every N minutes)" },
                { value: "cron", label: "Cron schedule (UTC)" },
                { value: "folder_watch", label: "Folder Watch" },
              ]}
            />
            <Select
              label="Execution Policy"
              value={form.execution_policy}
              onChange={(e) =>
                setForm((f) => ({
                  ...f,
                  execution_policy: e.target.value as ExecutionPolicy,
                }))
              }
              options={[
                { value: "read_only", label: "Read-Only (inbox only)" },
                { value: "ask_approval", label: "Ask Approval before writing" },
                { value: "trusted", label: "Trusted (auto-write output)" },
              ]}
            />
          </div>

          {form.trigger_type === "interval" && (
            <Input
              label="Interval (minutes, 5–10080)"
              type="number"
              min={5}
              max={10080}
              value={String(form.interval_minutes ?? 60)}
              onChange={(e) =>
                setForm((f) => ({
                  ...f,
                  interval_minutes: Number(e.target.value || 60),
                }))
              }
            />
          )}

          {form.trigger_type === "cron" && (
            <div className="space-y-2">
              <Input
                label="Cron Expression (5-field UTC)"
                placeholder="30 8 * * 1-5"
                value={form.cron_expression ?? ""}
                onChange={(e) =>
                  setForm((f) => ({ ...f, cron_expression: e.target.value }))
                }
              />
              <div className="flex flex-wrap gap-1.5">
                {CRON_PRESETS.map((p) => (
                  <button
                    key={p.value}
                    type="button"
                    onClick={() =>
                      setForm((f) => ({ ...f, cron_expression: p.value }))
                    }
                    className="px-2.5 py-1 rounded-full text-[11px] bg-neutral-100 dark:bg-neutral-800 text-neutral-700 dark:text-neutral-300 hover:bg-neutral-200 dark:hover:bg-neutral-700"
                  >
                    {p.label}
                  </button>
                ))}
              </div>
            </div>
          )}

          {form.trigger_type === "folder_watch" && (
            <Input
              label="Folder Path to Watch"
              placeholder="/Users/you/Documents/Inbox"
              value={form.watch_folder_path ?? ""}
              onChange={(e) =>
                setForm((f) => ({ ...f, watch_folder_path: e.target.value }))
              }
            />
          )}

          {form.target_type !== "code_task" && (
            <Input
              label="Optional Markdown Output Path"
              placeholder="/Users/you/Documents/Vesper/briefing.md"
              helperText="Only written when policy is Trusted or after approval (never written on Dry Run)."
              value={form.output_save_path ?? ""}
              onChange={(e) =>
                setForm((f) => ({ ...f, output_save_path: e.target.value }))
              }
            />
          )}

          <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
            <Input
              label="Max Output Tokens"
              type="number"
              min={128}
              max={16384}
              value={String(form.max_tokens)}
              onChange={(e) =>
                setForm((f) => ({
                  ...f,
                  max_tokens: Number(e.target.value || 2048),
                }))
              }
            />
            <Input
              label="Timeout (seconds)"
              type="number"
              min={10}
              max={600}
              value={String(form.timeout_seconds)}
              onChange={(e) =>
                setForm((f) => ({
                  ...f,
                  timeout_seconds: Number(e.target.value || 120),
                }))
              }
            />
          </div>

          <div className="flex items-center justify-between pt-2 border-t border-neutral-100 dark:border-neutral-800">
            <div>
              <p className="text-sm font-medium text-neutral-900 dark:text-white">
                Catch up once after sleep
              </p>
              <p className="text-xs text-neutral-500 dark:text-neutral-400">
                Coalesce missed ticks into a single run when your computer wakes.
              </p>
            </div>
            <Switch
              checked={form.misfire_catchup}
              onChange={(checked) =>
                setForm((f) => ({ ...f, misfire_catchup: checked }))
              }
              label="Catch up once after sleep"
            />
          </div>
        </div>
      </Dialog>
    </div>
  );
}
