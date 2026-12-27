import { useEffect, useState } from "react";
import { open as openDialog } from "@tauri-apps/plugin-dialog";
import { CheckCircle2, FolderOpen, Loader2, Sparkles } from "lucide-react";
import { Button, Dialog, Input, Select } from "@/components/ui";
import {
  promoteCodeTaskToAutomation,
  type CodePromoteAutomationInput,
  type CodeTask,
} from "@/lib/api/code-client";
import type { Automation } from "@/lib/api/automations-client";

interface PromoteAutomationModalProps {
  open: boolean;
  onClose: () => void;
  task: CodeTask;
  onPromoted?: (automation: Automation) => void;
}

const CRON_PRESETS = [
  { label: "Weekdays 8:30 AM (UTC)", value: "30 8 * * 1-5" },
  { label: "Daily 9:00 AM (UTC)", value: "0 9 * * *" },
  { label: "Every 6 hours", value: "0 */6 * * *" },
];

export function PromoteAutomationModal({
  open,
  onClose,
  task,
  onPromoted,
}: PromoteAutomationModalProps) {
  const [name, setName] = useState(task.title);
  const [description, setDescription] = useState("");
  const [triggerType, setTriggerType] =
    useState<CodePromoteAutomationInput["trigger_type"]>("manual");
  const [intervalMinutes, setIntervalMinutes] = useState("60");
  const [cronExpression, setCronExpression] = useState("30 8 * * 1-5");
  const [watchFolderPath, setWatchFolderPath] = useState(task.workspace_root);
  const [executionPolicy, setExecutionPolicy] =
    useState<CodePromoteAutomationInput["execution_policy"]>("ask_approval");
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [promoted, setPromoted] = useState<Automation | null>(null);

  useEffect(() => {
    if (open) {
      setName(task.title);
      setDescription("");
      setTriggerType("manual");
      setIntervalMinutes("60");
      setCronExpression("30 8 * * 1-5");
      setWatchFolderPath(task.workspace_root);
      setExecutionPolicy("ask_approval");
      setError(null);
      setPromoted(null);
    }
  }, [open, task.id, task.title, task.workspace_root]);

  const handleBrowseWatchFolder = async () => {
    if ("__TAURI_INTERNALS__" in window) {
      try {
        const picked = await openDialog({ directory: true, multiple: false });
        if (picked) {
          const path = Array.isArray(picked) ? picked[0] ?? "" : picked;
          if (path) setWatchFolderPath(path);
        }
      } catch {
        // Ignore picker cancellation
      }
    }
  };

  const handleSubmit = async () => {
    if (!name.trim()) {
      setError("Automation name is required.");
      return;
    }
    setSaving(true);
    setError(null);
    try {
      const payload: CodePromoteAutomationInput = {
        name: name.trim(),
        description: description.trim() || null,
        trigger_type: triggerType,
        interval_minutes:
          triggerType === "interval" ? Number(intervalMinutes || 60) : null,
        cron_expression:
          triggerType === "cron" ? cronExpression.trim() || null : null,
        watch_folder_path:
          triggerType === "folder_watch"
            ? watchFolderPath.trim() || null
            : null,
        execution_policy: executionPolicy,
      };
      const created = await promoteCodeTaskToAutomation(task.id, payload);
      setPromoted(created);
      onPromoted?.(created);
    } catch (err) {
      setError(
        err instanceof Error ? err.message : "Failed to promote to automation."
      );
    } finally {
      setSaving(false);
    }
  };

  return (
    <Dialog
      open={open}
      onClose={() => !saving && onClose()}
      title="Promote to Automation"
      className="max-w-lg"
      actions={
        promoted ? (
          <Button variant="primary" onClick={onClose}>
            Done
          </Button>
        ) : (
          <>
            <Button variant="secondary" onClick={onClose} disabled={saving}>
              Cancel
            </Button>
            <Button
              variant="primary"
              onClick={() => void handleSubmit()}
              disabled={saving}
            >
              {saving ? (
                <Loader2 className="w-4 h-4 animate-spin" />
              ) : (
                <Sparkles className="w-4 h-4" />
              )}
              {saving ? "Creating…" : "Create Automation"}
            </Button>
          </>
        )
      }
    >
      {promoted ? (
        <div className="space-y-3 py-2">
          <div className="flex items-start gap-2.5 text-emerald-700 dark:text-emerald-300 bg-emerald-50 dark:bg-emerald-500/10 border border-emerald-200 dark:border-emerald-500/30 rounded-xl p-3">
            <CheckCircle2 className="w-4 h-4 mt-0.5 shrink-0" />
            <div className="text-xs space-y-1">
              <p className="font-semibold">Automation Created</p>
              <p>
                <span className="font-medium">{promoted.name}</span> is now
                available in Automations and linked back to this coding task.
              </p>
            </div>
          </div>
        </div>
      ) : (
        <div className="space-y-4">
          {error && (
            <div className="text-xs text-red-700 dark:text-red-300 bg-red-50 dark:bg-red-500/10 border border-red-200 dark:border-red-500/30 rounded-xl px-3 py-2">
              {error}
            </div>
          )}

          <Input
            label="Automation Name"
            value={name}
            onChange={(e) => setName(e.target.value)}
          />

          <Input
            label="Description (optional)"
            placeholder="Recurring summary or repository maintenance routine"
            value={description}
            onChange={(e) => setDescription(e.target.value)}
          />

          <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
            <Select
              label="Trigger"
              value={triggerType}
              onChange={(e) =>
                setTriggerType(
                  e.target.value as CodePromoteAutomationInput["trigger_type"]
                )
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
              value={executionPolicy}
              onChange={(e) =>
                setExecutionPolicy(
                  e.target.value as CodePromoteAutomationInput["execution_policy"]
                )
              }
              options={[
                { value: "read_only", label: "Read-Only (inbox only)" },
                { value: "ask_approval", label: "Ask Approval before writing" },
                { value: "trusted", label: "Trusted (auto-apply)" },
              ]}
            />
          </div>

          {triggerType === "interval" && (
            <Input
              label="Interval (minutes, 5–10080)"
              type="number"
              min={5}
              max={10080}
              value={intervalMinutes}
              onChange={(e) => setIntervalMinutes(e.target.value)}
            />
          )}

          {triggerType === "cron" && (
            <div className="space-y-2">
              <Input
                label="Cron Expression (5-field UTC)"
                placeholder="30 8 * * 1-5"
                value={cronExpression}
                onChange={(e) => setCronExpression(e.target.value)}
              />
              <div className="flex flex-wrap gap-1.5">
                {CRON_PRESETS.map((p) => (
                  <button
                    key={p.value}
                    type="button"
                    onClick={() => setCronExpression(p.value)}
                    className="px-2.5 py-1 rounded-full text-[11px] bg-neutral-100 dark:bg-neutral-800 text-neutral-700 dark:text-neutral-300 hover:bg-neutral-200 dark:hover:bg-neutral-700"
                  >
                    {p.label}
                  </button>
                ))}
              </div>
            </div>
          )}

          {triggerType === "folder_watch" && (
            <div>
              <label className="block text-sm font-medium text-neutral-700 dark:text-neutral-300 mb-1.5">
                Folder Path to Watch
              </label>
              <div className="flex gap-2">
                <input
                  type="text"
                  value={watchFolderPath}
                  onChange={(e) => setWatchFolderPath(e.target.value)}
                  className="flex-1 px-4 py-2.5 rounded-xl text-sm bg-neutral-50 dark:bg-neutral-800 border border-neutral-200 dark:border-neutral-700 text-neutral-900 dark:text-white focus:outline-none focus:ring-2 focus:ring-primary-500/40 focus:border-primary-500"
                />
                <Button
                  type="button"
                  variant="secondary"
                  onClick={() => void handleBrowseWatchFolder()}
                >
                  <FolderOpen className="w-4 h-4" />
                  Browse
                </Button>
              </div>
            </div>
          )}
        </div>
      )}
    </Dialog>
  );
}
