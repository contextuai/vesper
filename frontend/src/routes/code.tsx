import { useCallback, useEffect, useMemo, useState } from "react";
import { useSearchParams } from "react-router-dom";
import {
  Code2,
  FolderGit2,
  Loader2,
  Plus,
  RefreshCw,
} from "lucide-react";
import {
  Badge,
  Button,
  M3Card,
  M3EmptyState,
  M3PageHeader,
  type BadgeVariant,
} from "@/components/ui";
import { RuntimeBanner } from "@/components/code/runtime-banner";
import { TeamBuilderPanel } from "@/components/code/team-builder-panel";
import { PlanApprovalCard } from "@/components/code/plan-approval-card";
import { TaskStreamTimeline } from "@/components/code/task-stream-timeline";
import { PermissionGateCard } from "@/components/code/permission-gate-card";
import { DiffReviewPanel } from "@/components/code/diff-review-panel";
import { PromoteAutomationModal } from "@/components/code/promote-automation-modal";
import { api } from "@/lib/transport";
import {
  abortCodeTask,
  applyCodeTask,
  approveCodePlan,
  createCodeTask,
  discardCodeTask,
  getCodeTask,
  getRuntimeStatus,
  listCodeTasks,
  listCodingModels,
  listCodingPresets,
  resolveCodePermission,
  type CodeApplyInput,
  type CodeSubtaskSpec,
  type CodeTask,
  type CodeTaskCreateInput,
  type CodeTaskStatus,
  type CodingModelInfo,
  type CodingPreset,
  type RuntimeStatus,
} from "@/lib/api/code-client";

type FilterGroup = "all" | "active" | "review" | "done";

function statusMeta(status: CodeTaskStatus): {
  label: string;
  variant: BadgeVariant;
} {
  switch (status) {
    case "draft":
    case "planning":
      return { label: status === "planning" ? "Planning" : "Draft", variant: "info" };
    case "awaiting_plan_approval":
      return { label: "Plan Approval", variant: "info" };
    case "running":
      return { label: "Running", variant: "info" };
    case "awaiting_permission":
      return { label: "Needs Approval", variant: "warning" };
    case "ready_to_apply":
      return { label: "Ready to Apply", variant: "success" };
    case "completed":
    case "applied":
      return {
        label: status === "applied" ? "Applied" : "Completed",
        variant: "success",
      };
    case "discarded":
    case "aborted":
      return {
        label: status === "discarded" ? "Discarded" : "Aborted",
        variant: "default",
      };
    case "blocked_policy":
      return { label: "Policy Blocked", variant: "warning" };
    case "failed":
      return { label: "Failed", variant: "error" };
    default:
      return { label: status, variant: "default" };
  }
}

function matchesFilter(status: CodeTaskStatus, filter: FilterGroup): boolean {
  if (filter === "all") return true;
  if (filter === "active") {
    return (
      status === "draft" ||
      status === "planning" ||
      status === "awaiting_plan_approval" ||
      status === "running" ||
      status === "awaiting_permission"
    );
  }
  if (filter === "review") {
    return status === "ready_to_apply" || status === "completed";
  }
  return (
    status === "applied" ||
    status === "discarded" ||
    status === "failed" ||
    status === "aborted" ||
    status === "blocked_policy"
  );
}

function basename(path: string): string {
  const parts = path.split(/[/\\]/).filter(Boolean);
  return parts[parts.length - 1] || path;
}

export default function CodePage() {
  const [searchParams, setSearchParams] = useSearchParams();
  const deepLinkedTaskId = searchParams.get("task");

  const [runtime, setRuntime] = useState<RuntimeStatus | null>(null);
  const [models, setModels] = useState<CodingModelInfo[]>([]);
  const [presets, setPresets] = useState<CodingPreset[]>([]);
  const [tasks, setTasks] = useState<CodeTask[]>([]);
  const [policyAllowed, setPolicyAllowed] = useState(true);
  const [airplaneLocked, setAirplaneLocked] = useState(false);

  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [filter, setFilter] = useState<FilterGroup>("all");
  const [selectedTaskId, setSelectedTaskId] = useState<string | null>(
    deepLinkedTaskId
  );
  const [creating, setCreating] = useState(false);
  const [aborting, setAborting] = useState(false);
  const [promoteOpen, setPromoteOpen] = useState(false);

  const loadAll = useCallback(async () => {
    setError(null);
    try {
      const [rt, mdls, prsts, taskRes, ledgerRes] = await Promise.all([
        getRuntimeStatus().catch(() => null),
        listCodingModels().catch(() => []),
        listCodingPresets().catch(() => []),
        listCodeTasks(100),
        api
          .get<{ airplane_lock?: boolean }>("/privacy/ledger?limit=1")
          .then((r) => r.data)
          .catch(() => null),
      ]);

      if (rt) setRuntime(rt);
      setModels(mdls);
      setPresets(prsts);
      setTasks(taskRes.tasks ?? []);
      setPolicyAllowed(
        (taskRes.policy_allowed ?? true) && (rt?.policy_allowed ?? true)
      );
      if (ledgerRes && typeof ledgerRes.airplane_lock === "boolean") {
        setAirplaneLocked(ledgerRes.airplane_lock);
      }
    } catch (err) {
      setError(
        err instanceof Error ? err.message : "Failed to load Coding Agent state."
      );
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void loadAll();
  }, [loadAll]);

  // Sync deep-link ?task={id}
  useEffect(() => {
    if (!deepLinkedTaskId) return;
    setSelectedTaskId(deepLinkedTaskId);
    const exists = tasks.some((t) => t.id === deepLinkedTaskId);
    if (!exists) {
      void getCodeTask(deepLinkedTaskId)
        .then((fetched) => {
          setTasks((prev) =>
            prev.some((t) => t.id === fetched.id) ? prev : [fetched, ...prev]
          );
        })
        .catch(() => {});
    }
  }, [deepLinkedTaskId, tasks]);

  const selectTask = (taskId: string | null) => {
    setSelectedTaskId(taskId);
    if (taskId) {
      setSearchParams({ task: taskId }, { replace: true });
    } else {
      setSearchParams({}, { replace: true });
    }
  };

  const handleTaskUpdate = useCallback(
    (taskId: string, updater: (prev: CodeTask) => CodeTask) => {
      setTasks((prev) =>
        prev.map((t) => (t.id === taskId ? updater(t) : t))
      );
    },
    []
  );

  const selectedTask = useMemo(
    () => tasks.find((t) => t.id === selectedTaskId) ?? null,
    [tasks, selectedTaskId]
  );

  const filteredTasks = useMemo(
    () => tasks.filter((t) => matchesFilter(t.status, filter)),
    [tasks, filter]
  );

  const handleCreateTask = async (input: CodeTaskCreateInput) => {
    setCreating(true);
    try {
      const created = await createCodeTask(input);
      setTasks((prev) => [created, ...prev]);
      selectTask(created.id);
    } finally {
      setCreating(false);
    }
  };

  const handleApprovePlan = async (subtasks: CodeSubtaskSpec[]) => {
    if (!selectedTask) return;
    const updated = await approveCodePlan(selectedTask.id, subtasks, true);
    handleTaskUpdate(selectedTask.id, () => updated);
  };

  const handleResolvePermission = async (
    permissionId: string,
    decision: "allow" | "deny",
    rememberForSession: boolean
  ) => {
    if (!selectedTask) return;
    const updated = await resolveCodePermission(
      selectedTask.id,
      permissionId,
      decision,
      rememberForSession
    );
    handleTaskUpdate(selectedTask.id, () => updated);
  };

  const handleAbort = async () => {
    if (!selectedTask) return;
    setAborting(true);
    try {
      const updated = await abortCodeTask(selectedTask.id);
      handleTaskUpdate(selectedTask.id, () => updated);
    } finally {
      setAborting(false);
    }
  };

  const handleApply = async (input: CodeApplyInput) => {
    if (!selectedTask) return;
    const { task: updated } = await applyCodeTask(selectedTask.id, input);
    handleTaskUpdate(selectedTask.id, () => updated);
  };

  const handleDiscard = async () => {
    if (!selectedTask) return;
    const updated = await discardCodeTask(selectedTask.id);
    handleTaskUpdate(selectedTask.id, () => updated);
  };

  const showDiffPanel = Boolean(
    selectedTask &&
      selectedTask.status !== "discarded" &&
      (selectedTask.worktree_path ||
        selectedTask.status === "ready_to_apply" ||
        selectedTask.status === "completed" ||
        selectedTask.status === "applied" ||
        selectedTask.status === "failed" ||
        selectedTask.status === "aborted")
  );

  return (
    <div className="flex flex-col h-full overflow-hidden bg-neutral-50/50 dark:bg-neutral-950">
      <M3PageHeader
        icon={<Code2 className="w-5 h-5" />}
        title="Coding Agent"
        subtitle="Autonomous multi-agent coding in isolated Git worktrees with human-in-the-loop review."
        badge={
          tasks.length > 0 ? (
            <Badge variant="default">{tasks.length} tasks</Badge>
          ) : undefined
        }
        actions={
          <div className="flex items-center gap-2">
            <Button
              variant="secondary"
              size="sm"
              onClick={() => void loadAll()}
              disabled={loading}
            >
              <RefreshCw className={`w-3.5 h-3.5 ${loading ? "animate-spin" : ""}`} />
              Refresh
            </Button>
            <Button
              variant="primary"
              size="sm"
              onClick={() => selectTask(null)}
            >
              <Plus className="w-4 h-4" />
              New Task
            </Button>
          </div>
        }
      />

      <div className="flex-1 overflow-y-auto px-6 py-5 space-y-5">
        <RuntimeBanner
          runtime={runtime}
          policyAllowed={policyAllowed}
          airplaneLocked={airplaneLocked}
          onRuntimeUpdated={loadAll}
        />

        {error && (
          <div className="text-xs text-red-700 dark:text-red-300 bg-red-50 dark:bg-red-500/10 border border-red-200 dark:border-red-500/30 rounded-xl px-4 py-3">
            {error}
          </div>
        )}

        <div className="grid grid-cols-1 lg:grid-cols-12 gap-5 items-start">
          {/* Left Task List Sidebar */}
          <aside className="lg:col-span-4 xl:col-span-3 space-y-3">
            <M3Card className="p-3 space-y-3">
              <div className="flex items-center justify-between">
                <h2 className="text-xs font-semibold uppercase tracking-wider text-neutral-500 dark:text-neutral-400">
                  Tasks
                </h2>
                <button
                  type="button"
                  onClick={() => selectTask(null)}
                  className="text-xs font-medium text-primary-600 dark:text-primary-400 hover:underline"
                >
                  + New
                </button>
              </div>

              <div className="flex flex-wrap gap-1">
                {(
                  [
                    { id: "all", label: "All" },
                    { id: "active", label: "Active" },
                    { id: "review", label: "Review" },
                    { id: "done", label: "Done" },
                  ] as const
                ).map((f) => {
                  const active = filter === f.id;
                  return (
                    <button
                      key={f.id}
                      type="button"
                      onClick={() => setFilter(f.id)}
                      className={
                        active
                          ? "px-2.5 py-1 rounded-full text-[11px] font-medium bg-primary-500 text-on-primary"
                          : "px-2.5 py-1 rounded-full text-[11px] font-medium bg-neutral-100 dark:bg-neutral-800 text-neutral-600 dark:text-neutral-300 hover:bg-neutral-200 dark:hover:bg-neutral-700"
                      }
                    >
                      {f.label}
                    </button>
                  );
                })}
              </div>

              {loading && tasks.length === 0 ? (
                <div className="flex items-center justify-center py-8 text-xs text-neutral-500 dark:text-neutral-400 gap-2">
                  <Loader2 className="w-4 h-4 animate-spin" />
                  Loading tasks…
                </div>
              ) : filteredTasks.length === 0 ? (
                <M3EmptyState
                  icon={<FolderGit2 className="w-5 h-5" />}
                  title="No tasks yet"
                  description="Create a coding task to get started."
                  className="py-6"
                />
              ) : (
                <div className="space-y-1.5 max-h-[60vh] overflow-y-auto pr-0.5">
                  {filteredTasks.map((t) => {
                    const active = selectedTask?.id === t.id;
                    const meta = statusMeta(t.status);
                    const modeLabel =
                      t.orchestration_mode === "decomposed"
                        ? "Step-by-Step Plan"
                        : "Delegated";

                    return (
                      <button
                        key={t.id}
                        type="button"
                        onClick={() => selectTask(t.id)}
                        className={
                          active
                            ? "w-full text-left p-3 rounded-xl border border-primary-500 bg-primary-500/8 dark:bg-primary-500/15 transition-all"
                            : "w-full text-left p-3 rounded-xl border border-neutral-200/80 dark:border-neutral-800 bg-white dark:bg-neutral-900/60 hover:border-neutral-300 dark:hover:border-neutral-700 transition-all"
                        }
                      >
                        <div className="flex items-start justify-between gap-2">
                          <span className="text-xs font-semibold text-neutral-900 dark:text-white line-clamp-1">
                            {t.title}
                          </span>
                          <Badge variant={meta.variant} dot className="shrink-0">
                            {meta.label}
                          </Badge>
                        </div>
                        <div className="flex items-center gap-2 mt-1.5 text-[11px] text-neutral-500 dark:text-neutral-400">
                          <span className="truncate">{basename(t.workspace_root)}</span>
                          <span>·</span>
                          <span className="shrink-0">{modeLabel}</span>
                        </div>
                      </button>
                    );
                  })}
                </div>
              )}
            </M3Card>
          </aside>

          {/* Right Active Pane */}
          <section className="lg:col-span-8 xl:col-span-9 space-y-5">
            {!selectedTask ? (
              <TeamBuilderPanel
                models={models}
                presets={presets}
                disabled={!policyAllowed}
                creating={creating}
                onCreateTask={handleCreateTask}
              />
            ) : (
              <div className="space-y-4">
                {/* Active Task Header */}
                <M3Card className="p-5 space-y-3">
                  <div className="flex flex-wrap items-start justify-between gap-3">
                    <div className="min-w-0 space-y-1">
                      <div className="flex items-center gap-2.5 flex-wrap">
                        <h2 className="text-lg font-bold text-neutral-900 dark:text-white">
                          {selectedTask.title}
                        </h2>
                        <Badge
                          variant={statusMeta(selectedTask.status).variant}
                          dot
                        >
                          {statusMeta(selectedTask.status).label}
                        </Badge>
                        <Badge variant="default">
                          {selectedTask.orchestration_mode === "decomposed"
                            ? "Step-by-Step Plan"
                            : "Delegated"}
                        </Badge>
                      </div>
                      <p className="text-xs font-mono text-neutral-500 dark:text-neutral-400 break-all">
                        {selectedTask.workspace_root}
                        {selectedTask.branch_name
                          ? ` • branch: ${selectedTask.branch_name}`
                          : selectedTask.base_branch
                            ? ` • base: ${selectedTask.base_branch}`
                            : ""}
                      </p>
                    </div>

                    <Button
                      variant="secondary"
                      size="sm"
                      onClick={() => selectTask(null)}
                    >
                      <Plus className="w-3.5 h-3.5" />
                      New Task
                    </Button>
                  </div>

                  <p className="text-sm text-neutral-700 dark:text-neutral-300 whitespace-pre-wrap bg-neutral-50 dark:bg-neutral-900/60 border border-neutral-200/70 dark:border-neutral-800 rounded-xl p-3">
                    {selectedTask.prompt}
                  </p>

                  {selectedTask.error_message && (
                    <div className="text-xs text-red-700 dark:text-red-300 bg-red-50 dark:bg-red-500/10 border border-red-200 dark:border-red-500/30 rounded-xl px-3 py-2">
                      {selectedTask.error_message}
                    </div>
                  )}
                </M3Card>

                {/* Plan Approval */}
                {selectedTask.status === "awaiting_plan_approval" && (
                  <PlanApprovalCard
                    task={selectedTask}
                    models={models}
                    onApprove={handleApprovePlan}
                    onAbort={handleAbort}
                  />
                )}

                {/* Permission Gates */}
                {selectedTask.pending_permissions &&
                  selectedTask.pending_permissions.length > 0 && (
                    <PermissionGateCard
                      permissions={selectedTask.pending_permissions}
                      onResolve={handleResolvePermission}
                    />
                  )}

                {/* Live Timeline & Subtasks */}
                <TaskStreamTimeline
                  task={selectedTask}
                  models={models}
                  onTaskUpdate={handleTaskUpdate}
                  onAbort={handleAbort}
                  aborting={aborting}
                />

                {/* Diff & Review */}
                {showDiffPanel && (
                  <DiffReviewPanel
                    task={selectedTask}
                    onApply={handleApply}
                    onDiscard={handleDiscard}
                    onOpenPromote={() => setPromoteOpen(true)}
                  />
                )}

                <PromoteAutomationModal
                  open={promoteOpen}
                  onClose={() => setPromoteOpen(false)}
                  task={selectedTask}
                />
              </div>
            )}
          </section>
        </div>
      </div>
    </div>
  );
}
