import { useEffect, useMemo, useState } from "react";
import {
  ArrowDown,
  ArrowUp,
  Check,
  ListChecks,
  Loader2,
  Plus,
  Trash2,
  XCircle,
} from "lucide-react";
import {
  Badge,
  Button,
  Input,
  M3Card,
  Select,
  Textarea,
} from "@/components/ui";
import type {
  CodeSubtaskSpec,
  CodeTask,
  CodingModelInfo,
} from "@/lib/api/code-client";

interface PlanApprovalCardProps {
  task: CodeTask;
  models: CodingModelInfo[];
  onApprove: (subtasks: CodeSubtaskSpec[]) => Promise<void>;
  onAbort?: () => Promise<void>;
}

export function PlanApprovalCard({
  task,
  models,
  onApprove,
  onAbort,
}: PlanApprovalCardProps) {
  const [subtasks, setSubtasks] = useState<CodeSubtaskSpec[]>(task.subtasks ?? []);
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    setSubtasks(task.subtasks ?? []);
  }, [task.id, task.subtasks]);

  const agentOptions = useMemo(() => {
    const opts = [{ value: "", label: "Orchestrator (Auto)" }];
    for (const sa of task.team?.sub_agents ?? []) {
      opts.push({ value: sa.id, label: `${sa.name} (${sa.role})` });
    }
    return opts;
  }, [task.team]);

  const modelOptions = useMemo(() => {
    const opts = [
      {
        value: task.team?.orchestrator_model_id || "",
        label: "Orchestrator Default",
      },
    ];
    for (const m of models) {
      if (!opts.some((o) => o.value === m.id)) {
        opts.push({
          value: m.id,
          label: `${m.name || m.id}${m.is_cloud ? " (Cloud)" : " (Local)"}`,
        });
      }
    }
    return opts;
  }, [models, task.team]);

  const updateSubtask = (index: number, patch: Partial<CodeSubtaskSpec>) => {
    setSubtasks((prev) =>
      prev.map((st, i) => (i === index ? { ...st, ...patch } : st))
    );
  };

  const moveSubtask = (index: number, delta: -1 | 1) => {
    const target = index + delta;
    if (target < 0 || target >= subtasks.length) return;
    setSubtasks((prev) => {
      const next = [...prev];
      const [item] = next.splice(index, 1);
      next.splice(target, 0, item);
      return next;
    });
  };

  const removeSubtask = (index: number) => {
    setSubtasks((prev) => prev.filter((_, i) => i !== index));
  };

  const addSubtask = () => {
    const defaultAgent = task.team?.sub_agents?.[0];
    setSubtasks((prev) => [
      ...prev,
      {
        id: `subtask-${Date.now()}-${prev.length + 1}`,
        title: `Step ${prev.length + 1}`,
        description: "",
        assigned_agent_id: defaultAgent?.id ?? null,
        assigned_model_id:
          defaultAgent?.model_id || task.team?.orchestrator_model_id || "",
        status: "pending",
        output_summary: "",
      },
    ]);
  };

  const handleApprove = async () => {
    if (subtasks.length === 0) {
      setError("Add at least one step before approving the plan.");
      return;
    }
    if (subtasks.some((st) => !st.title.trim())) {
      setError("Every step must have a title.");
      return;
    }
    setError(null);
    setSubmitting(true);
    try {
      await onApprove(subtasks);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to approve plan.");
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <M3Card className="p-5 space-y-4 border-primary-500/30">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="flex items-center gap-2.5">
          <ListChecks className="w-5 h-5 text-primary-600 dark:text-primary-400" />
          <div>
            <h3 className="text-base font-semibold text-neutral-900 dark:text-white">
              Review &amp; Approve Step-by-Step Plan
            </h3>
            <p className="text-xs text-neutral-500 dark:text-neutral-400">
              Edit, reorder, or reassign steps before execution begins.
            </p>
          </div>
        </div>
        <Badge variant="info" dot>
          Awaiting Plan Approval
        </Badge>
      </div>

      {error && (
        <div className="text-xs text-red-700 dark:text-red-300 bg-red-50 dark:bg-red-500/10 border border-red-200 dark:border-red-500/30 rounded-xl px-3 py-2">
          {error}
        </div>
      )}

      <div className="space-y-3">
        {subtasks.map((st, idx) => (
          <div
            key={st.id}
            className="p-3.5 rounded-xl border border-neutral-200 dark:border-neutral-800 bg-neutral-50/70 dark:bg-neutral-900/50 space-y-3"
          >
            <div className="flex items-center justify-between gap-2">
              <span className="text-xs font-semibold text-neutral-500 dark:text-neutral-400">
                Step {idx + 1}
              </span>
              <div className="flex items-center gap-1">
                <button
                  type="button"
                  onClick={() => moveSubtask(idx, -1)}
                  disabled={idx === 0}
                  className="p-1 rounded-lg text-neutral-500 hover:bg-neutral-200/70 dark:hover:bg-neutral-800 disabled:opacity-40"
                  title="Move up"
                >
                  <ArrowUp className="w-3.5 h-3.5" />
                </button>
                <button
                  type="button"
                  onClick={() => moveSubtask(idx, 1)}
                  disabled={idx === subtasks.length - 1}
                  className="p-1 rounded-lg text-neutral-500 hover:bg-neutral-200/70 dark:hover:bg-neutral-800 disabled:opacity-40"
                  title="Move down"
                >
                  <ArrowDown className="w-3.5 h-3.5" />
                </button>
                <button
                  type="button"
                  onClick={() => removeSubtask(idx)}
                  className="p-1 rounded-lg text-neutral-400 hover:text-red-600 dark:hover:text-red-400 hover:bg-neutral-200/70 dark:hover:bg-neutral-800"
                  title="Remove step"
                >
                  <Trash2 className="w-3.5 h-3.5" />
                </button>
              </div>
            </div>

            <Input
              label="Step Title"
              value={st.title}
              onChange={(e) => updateSubtask(idx, { title: e.target.value })}
            />

            <Textarea
              label="Instructions"
              rows={2}
              value={st.description}
              onChange={(e) =>
                updateSubtask(idx, { description: e.target.value })
              }
            />

            <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
              <Select
                label="Assigned Sub-Agent"
                value={st.assigned_agent_id ?? ""}
                onChange={(e) =>
                  updateSubtask(idx, {
                    assigned_agent_id: e.target.value || null,
                  })
                }
                options={agentOptions}
              />
              <Select
                label="Assigned Model"
                value={st.assigned_model_id ?? ""}
                onChange={(e) =>
                  updateSubtask(idx, { assigned_model_id: e.target.value })
                }
                options={modelOptions}
              />
            </div>
          </div>
        ))}
      </div>

      <div className="flex flex-wrap items-center justify-between gap-3 pt-2 border-t border-neutral-100 dark:border-neutral-800">
        <Button type="button" variant="secondary" size="sm" onClick={addSubtask}>
          <Plus className="w-3.5 h-3.5" />
          Add Step
        </Button>

        <div className="flex items-center gap-2">
          {onAbort && (
            <Button
              type="button"
              variant="ghost"
              size="sm"
              onClick={() => void onAbort()}
              disabled={submitting}
            >
              <XCircle className="w-3.5 h-3.5" />
              Abort
            </Button>
          )}
          <Button
            type="button"
            variant="primary"
            onClick={() => void handleApprove()}
            disabled={submitting}
          >
            {submitting ? (
              <Loader2 className="w-4 h-4 animate-spin" />
            ) : (
              <Check className="w-4 h-4" />
            )}
            {submitting ? "Executing…" : "Approve & Execute Plan"}
          </Button>
        </div>
      </div>
    </M3Card>
  );
}
