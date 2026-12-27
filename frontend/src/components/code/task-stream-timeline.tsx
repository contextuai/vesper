import { useEffect, useMemo, useRef, useState } from "react";
import {
  Activity,
  AlertCircle,
  CheckCircle2,
  Cloud,
  Cpu,
  GitBranch,
  Loader2,
  Square,
  Terminal,
} from "lucide-react";
import { Badge, Button, M3Card, type BadgeVariant } from "@/components/ui";
import {
  streamCodeTask,
  type CodeStreamEvent,
  type CodeTask,
  type CodeTaskStatus,
  type CodingModelInfo,
} from "@/lib/api/code-client";

interface TaskStreamTimelineProps {
  task: CodeTask;
  models: CodingModelInfo[];
  onTaskUpdate: (taskId: string, updater: (prev: CodeTask) => CodeTask) => void;
  onAbort: () => Promise<void>;
  aborting?: boolean;
}

const STREAMABLE_STATUSES = new Set<CodeTaskStatus>([
  "draft",
  "planning",
  "awaiting_plan_approval",
  "running",
  "awaiting_permission",
]);

function subtaskBadge(status: string): BadgeVariant {
  switch (status) {
    case "completed":
    case "done":
      return "success";
    case "running":
    case "in_progress":
      return "info";
    case "failed":
    case "error":
      return "error";
    case "aborted":
      return "warning";
    default:
      return "default";
  }
}

function summarizeEvent(ev: CodeStreamEvent): string {
  if (typeof ev.message === "string" && ev.message) return ev.message;
  if (typeof ev.detail === "string" && ev.detail) return ev.detail;
  if (typeof ev.title === "string" && ev.title) return ev.title;
  if (ev.permission?.title) return `Permission: ${ev.permission.title}`;
  if (ev.status) return `Status → ${ev.status}`;
  if (ev.data && typeof ev.data === "object") {
    const d = ev.data as Record<string, unknown>;
    if (typeof d.message === "string") return d.message;
    if (typeof d.tool === "string") return `Tool: ${d.tool}`;
    try {
      const s = JSON.stringify(d);
      return s.length > 180 ? `${s.slice(0, 180)}…` : s;
    } catch {
      return "";
    }
  }
  return "";
}

export function TaskStreamTimeline({
  task,
  models,
  onTaskUpdate,
  onAbort,
  aborting = false,
}: TaskStreamTimelineProps) {
  const [streamConnected, setStreamConnected] = useState(false);
  const [streamError, setStreamError] = useState<string | null>(null);
  const feedEndRef = useRef<HTMLDivElement | null>(null);

  const isActive = STREAMABLE_STATUSES.has(task.status);

  const modelMap = useMemo(() => {
    const map = new Map<string, CodingModelInfo>();
    for (const m of models) map.set(m.id, m);
    return map;
  }, [models]);

  useEffect(() => {
    if (!isActive) {
      setStreamConnected(false);
      return;
    }

    const controller = new AbortController();
    setStreamError(null);
    setStreamConnected(true);

    void (async () => {
      try {
        for await (const ev of streamCodeTask(task.id, controller.signal)) {
          if (controller.signal.aborted) break;

          onTaskUpdate(task.id, (prev) => {
            if (ev.type === "snapshot") {
              return {
                ...prev,
                status: ev.status ?? prev.status,
                subtasks: ev.subtasks ?? prev.subtasks,
                pending_permissions:
                  ev.pending_permissions ?? prev.pending_permissions,
                events: ev.events ?? prev.events,
                diff_summary:
                  ev.diff_summary !== undefined
                    ? (ev.diff_summary as CodeTask["diff_summary"])
                    : prev.diff_summary,
              };
            }

            const nextEvents = [...(prev.events ?? []), ev];
            let nextPending = prev.pending_permissions ?? [];

            if (ev.type === "permission_requested" && ev.permission) {
              const exists = nextPending.some((p) => p.id === ev.permission!.id);
              if (!exists) nextPending = [...nextPending, ev.permission];
            } else if (ev.type === "permission_resolved" && ev.permission_id) {
              nextPending = nextPending.filter((p) => p.id !== ev.permission_id);
            } else if (ev.pending_permissions) {
              nextPending = ev.pending_permissions;
            }

            return {
              ...prev,
              status: ev.status ?? prev.status,
              subtasks: ev.subtasks ?? prev.subtasks,
              pending_permissions: nextPending,
              diff_summary:
                ev.diff_summary !== undefined
                  ? (ev.diff_summary as CodeTask["diff_summary"])
                  : prev.diff_summary,
              applied_commit_sha: ev.commit_sha ?? prev.applied_commit_sha,
              events: nextEvents,
            };
          });
        }
      } catch (err) {
        if ((err as { name?: string })?.name !== "AbortError") {
          setStreamError(
            err instanceof Error ? err.message : "Live stream disconnected."
          );
        }
      } finally {
        if (!controller.signal.aborted) {
          setStreamConnected(false);
        }
      }
    })();

    return () => {
      controller.abort();
    };
  }, [task.id, isActive, onTaskUpdate]);

  useEffect(() => {
    feedEndRef.current?.scrollIntoView({ behavior: "smooth", block: "nearest" });
  }, [task.events?.length]);

  const subtasks = task.subtasks ?? [];
  const events = task.events ?? [];

  return (
    <div className="space-y-4">
      {/* Subtask Execution Cards */}
      {subtasks.length > 0 && (
        <M3Card className="p-4 space-y-3">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex items-center gap-2">
              <Activity className="w-4 h-4 text-neutral-600 dark:text-neutral-300" />
              <h3 className="text-sm font-semibold text-neutral-900 dark:text-white">
                Execution Steps ({subtasks.length})
              </h3>
            </div>

            {isActive && (
              <Button
                type="button"
                variant="danger"
                size="sm"
                onClick={() => void onAbort()}
                disabled={aborting}
              >
                {aborting ? (
                  <Loader2 className="w-3.5 h-3.5 animate-spin" />
                ) : (
                  <Square className="w-3.5 h-3.5" />
                )}
                {aborting ? "Aborting…" : "Abort Task"}
              </Button>
            )}
          </div>

          <div className="grid grid-cols-1 gap-2.5">
            {subtasks.map((st, idx) => {
              const model = modelMap.get(st.assigned_model_id);
              const isCloud = Boolean(model?.is_cloud);

              return (
                <div
                  key={st.id}
                  className="p-3 rounded-xl border border-neutral-200 dark:border-neutral-800 bg-neutral-50/70 dark:bg-neutral-900/50 space-y-1.5"
                >
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div className="flex items-center gap-2 min-w-0">
                      <span className="text-xs font-mono text-neutral-400">
                        #{idx + 1}
                      </span>
                      <span className="text-sm font-medium text-neutral-900 dark:text-white truncate">
                        {st.title}
                      </span>
                    </div>

                    <div className="flex items-center gap-1.5 flex-wrap">
                      <Badge variant="default">
                        {isCloud ? (
                          <Cloud className="w-3 h-3" />
                        ) : (
                          <Cpu className="w-3 h-3" />
                        )}
                        {isCloud ? "Parallel (Cloud)" : "Sequential (Local)"}
                      </Badge>
                      <Badge variant={subtaskBadge(st.status)} dot>
                        {st.status}
                      </Badge>
                    </div>
                  </div>

                  {st.description && (
                    <p className="text-xs text-neutral-600 dark:text-neutral-400">
                      {st.description}
                    </p>
                  )}

                  <div className="flex flex-wrap items-center gap-3 text-[11px] text-neutral-500 dark:text-neutral-400 pt-0.5">
                    <span>Model: {model?.name || st.assigned_model_id || "Default"}</span>
                    {st.branch_name && (
                      <span className="inline-flex items-center gap-1">
                        <GitBranch className="w-3 h-3" />
                        {st.branch_name}
                      </span>
                    )}
                  </div>

                  {st.output_summary && (
                    <p className="text-xs text-neutral-700 dark:text-neutral-300 bg-white dark:bg-neutral-800/70 border border-neutral-200 dark:border-neutral-700/80 rounded-lg px-2.5 py-1.5 mt-1">
                      {st.output_summary}
                    </p>
                  )}

                  {st.error_message && (
                    <p className="text-xs text-red-700 dark:text-red-300 bg-red-50 dark:bg-red-500/10 border border-red-200 dark:border-red-500/30 rounded-lg px-2.5 py-1.5 mt-1">
                      {st.error_message}
                    </p>
                  )}
                </div>
              );
            })}
          </div>
        </M3Card>
      )}

      {/* Live Engine / Tool Event Feed */}
      <M3Card className="p-4 space-y-3">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-2">
            <Terminal className="w-4 h-4 text-neutral-600 dark:text-neutral-300" />
            <h3 className="text-sm font-semibold text-neutral-900 dark:text-white">
              Live Activity Feed
            </h3>
            {streamConnected ? (
              <Badge variant="info" dot>
                Streaming
              </Badge>
            ) : task.status === "completed" ||
              task.status === "ready_to_apply" ||
              task.status === "applied" ? (
              <Badge variant="success">
                <CheckCircle2 className="w-3 h-3" />
                Finished
              </Badge>
            ) : null}
          </div>

          {subtasks.length === 0 && isActive && (
            <Button
              type="button"
              variant="danger"
              size="sm"
              onClick={() => void onAbort()}
              disabled={aborting}
            >
              {aborting ? (
                <Loader2 className="w-3.5 h-3.5 animate-spin" />
              ) : (
                <Square className="w-3.5 h-3.5" />
              )}
              {aborting ? "Aborting…" : "Abort Task"}
            </Button>
          )}
        </div>

        {streamError && (
          <div className="flex items-center gap-2 text-xs text-amber-700 dark:text-amber-300 bg-amber-50 dark:bg-amber-500/10 border border-amber-200 dark:border-amber-500/30 rounded-xl px-3 py-2">
            <AlertCircle className="w-3.5 h-3.5 shrink-0" />
            <span>{streamError}</span>
          </div>
        )}

        {events.length === 0 ? (
          <div className="text-xs text-neutral-500 dark:text-neutral-400 py-4 text-center border border-dashed border-neutral-200 dark:border-neutral-800 rounded-xl">
            {isActive ? "Waiting for engine events…" : "No activity events recorded."}
          </div>
        ) : (
          <div className="max-h-72 overflow-y-auto space-y-1.5 pr-1 font-mono text-xs">
            {events.map((ev, idx) => {
              const summary = summarizeEvent(ev);
              return (
                <div
                  key={`${ev.type}-${idx}`}
                  className="flex items-start gap-2 px-2.5 py-1.5 rounded-lg bg-neutral-50 dark:bg-neutral-900/70 border border-neutral-200/70 dark:border-neutral-800"
                >
                  <span className="px-1.5 py-0.5 rounded bg-neutral-200/80 dark:bg-neutral-800 text-neutral-700 dark:text-neutral-300 text-[10px] font-semibold shrink-0">
                    {ev.type}
                  </span>
                  <span className="text-neutral-700 dark:text-neutral-300 break-words min-w-0">
                    {summary || "—"}
                  </span>
                </div>
              );
            })}
            <div ref={feedEndRef} />
          </div>
        )}
      </M3Card>
    </div>
  );
}
