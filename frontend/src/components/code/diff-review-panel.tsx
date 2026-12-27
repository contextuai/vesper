import { useEffect, useMemo, useState } from "react";
import {
  Check,
  FileCode2,
  GitCommit,
  Loader2,
  RefreshCw,
  ShieldCheck,
  Sparkles,
  Trash2,
} from "lucide-react";
import {
  Badge,
  Button,
  Dialog,
  Input,
  M3Card,
  Textarea,
} from "@/components/ui";
import {
  getCodeTaskDiff,
  type CodeApplyInput,
  type CodeDiffResponse,
  type CodeTask,
} from "@/lib/api/code-client";

interface DiffReviewPanelProps {
  task: CodeTask;
  onApply: (input: CodeApplyInput) => Promise<void>;
  onDiscard: () => Promise<void>;
  onOpenPromote: () => void;
}

export function DiffReviewPanel({
  task,
  onApply,
  onDiscard,
  onOpenPromote,
}: DiffReviewPanelProps) {
  const [diff, setDiff] = useState<CodeDiffResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [selectedFile, setSelectedFile] = useState<string | null>(null);

  // Apply modal
  const [applyOpen, setApplyOpen] = useState(false);
  const [targetBranch, setTargetBranch] = useState(task.base_branch ?? "");
  const [commitMessage, setCommitMessage] = useState(
    `feat: ${task.title}`
  );
  const [applying, setApplying] = useState(false);

  // Discard confirmation modal
  const [discardOpen, setDiscardOpen] = useState(false);
  const [discarding, setDiscarding] = useState(false);

  const loadDiff = async () => {
    setLoading(true);
    setError(null);
    try {
      const res = await getCodeTaskDiff(task.id);
      setDiff(res);
      if (res.files.length > 0 && !selectedFile) {
        setSelectedFile(res.files[0].path);
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load diff.");
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    setSelectedFile(null);
    setTargetBranch(task.base_branch ?? "");
    setCommitMessage(`feat: ${task.title}`);
    void loadDiff();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [task.id, task.status, task.updated_at]);

  const totals = useMemo(() => {
    let additions = 0;
    let deletions = 0;
    for (const f of diff?.files ?? []) {
      additions += f.additions ?? 0;
      deletions += f.deletions ?? 0;
    }
    return { additions, deletions };
  }, [diff]);

  const patchLines = useMemo(() => {
    if (!diff?.patch) return [];
    return diff.patch.split("\n");
  }, [diff?.patch]);

  const isFinalized =
    task.status === "applied" || task.status === "discarded";

  const handleConfirmApply = async () => {
    setApplying(true);
    try {
      await onApply({
        target_branch: targetBranch.trim() || null,
        commit_message: commitMessage.trim() || null,
      });
      setApplyOpen(false);
    } finally {
      setApplying(false);
    }
  };

  const handleConfirmDiscard = async () => {
    setDiscarding(true);
    try {
      await onDiscard();
      setDiscardOpen(false);
    } finally {
      setDiscarding(false);
    }
  };

  return (
    <div className="space-y-4">
      {/* AI Reviewer Summary */}
      {task.review_summary && (
        <M3Card variant="tonal" className="p-4 space-y-2">
          <div className="flex items-center gap-2">
            <ShieldCheck className="w-4 h-4 text-primary-600 dark:text-primary-400" />
            <h3 className="text-sm font-semibold text-neutral-900 dark:text-white">
              Reviewer Pass Summary
            </h3>
          </div>
          <p className="text-xs text-neutral-700 dark:text-neutral-300 whitespace-pre-wrap leading-relaxed">
            {task.review_summary}
          </p>
        </M3Card>
      )}

      {/* Diff & Actions Card */}
      <M3Card className="p-4 space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-2.5 flex-wrap">
            <FileCode2 className="w-4 h-4 text-neutral-600 dark:text-neutral-300" />
            <h3 className="text-sm font-semibold text-neutral-900 dark:text-white">
              Changes &amp; Diff Review
            </h3>
            {diff && (
              <div className="flex items-center gap-1.5 text-xs font-mono">
                <Badge variant="default">
                  {diff.files.length}{" "}
                  {diff.files.length === 1 ? "file" : "files"}
                </Badge>
                <span className="px-2 py-0.5 rounded-md bg-neutral-100 dark:bg-neutral-800 text-neutral-800 dark:text-neutral-200 font-semibold">
                  +{totals.additions}
                </span>
                <span className="px-2 py-0.5 rounded-md bg-neutral-100 dark:bg-neutral-800 text-neutral-500 dark:text-neutral-400 font-semibold">
                  -{totals.deletions}
                </span>
              </div>
            )}
            {task.applied_commit_sha && (
              <Badge variant="success">
                <GitCommit className="w-3 h-3" />
                {task.applied_commit_sha.slice(0, 8)}
              </Badge>
            )}
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <Button
              type="button"
              variant="ghost"
              size="sm"
              onClick={() => void loadDiff()}
              disabled={loading}
            >
              <RefreshCw className={`w-3.5 h-3.5 ${loading ? "animate-spin" : ""}`} />
              Refresh Diff
            </Button>

            <Button
              type="button"
              variant="secondary"
              size="sm"
              onClick={onOpenPromote}
            >
              <Sparkles className="w-3.5 h-3.5" />
              Promote to Automation
            </Button>

            {!isFinalized && (
              <>
                <Button
                  type="button"
                  variant="secondary"
                  size="sm"
                  onClick={() => setDiscardOpen(true)}
                >
                  <Trash2 className="w-3.5 h-3.5" />
                  Discard Worktree
                </Button>
                <Button
                  type="button"
                  variant="primary"
                  size="sm"
                  disabled={!diff?.has_changes}
                  onClick={() => setApplyOpen(true)}
                >
                  <Check className="w-3.5 h-3.5" />
                  Apply to Repo
                </Button>
              </>
            )}
          </div>
        </div>

        {error && (
          <div className="text-xs text-red-700 dark:text-red-300 bg-red-50 dark:bg-red-500/10 border border-red-200 dark:border-red-500/30 rounded-xl px-3 py-2">
            {error}
          </div>
        )}

        {loading && !diff ? (
          <div className="flex items-center justify-center py-8 text-xs text-neutral-500 dark:text-neutral-400 gap-2">
            <Loader2 className="w-4 h-4 animate-spin" />
            Loading worktree diff…
          </div>
        ) : !diff?.has_changes || diff.files.length === 0 ? (
          <div className="text-xs text-neutral-500 dark:text-neutral-400 py-6 text-center border border-dashed border-neutral-200 dark:border-neutral-800 rounded-xl">
            No uncommitted file changes in the isolated worktree.
          </div>
        ) : (
          <div className="grid grid-cols-1 lg:grid-cols-3 gap-3">
            {/* File Change Tree */}
            <div className="space-y-1 max-h-96 overflow-y-auto pr-1">
              {diff.files.map((f) => {
                const active = selectedFile === f.path;
                return (
                  <button
                    key={f.path}
                    type="button"
                    onClick={() => setSelectedFile(f.path)}
                    className={
                      active
                        ? "w-full text-left px-3 py-2 rounded-xl bg-primary-500 text-on-primary text-xs transition-colors"
                        : "w-full text-left px-3 py-2 rounded-xl bg-neutral-50 dark:bg-neutral-900/60 hover:bg-neutral-100 dark:hover:bg-neutral-800 text-neutral-800 dark:text-neutral-200 border border-neutral-200/70 dark:border-neutral-800 text-xs transition-colors"
                    }
                  >
                    <div className="font-mono truncate">{f.path}</div>
                    <div
                      className={
                        active
                          ? "flex items-center gap-2 mt-0.5 text-[11px] opacity-90"
                          : "flex items-center gap-2 mt-0.5 text-[11px] text-neutral-500 dark:text-neutral-400"
                      }
                    >
                      <span className="uppercase">{f.status}</span>
                      <span>+{f.additions}</span>
                      <span>-{f.deletions}</span>
                    </div>
                  </button>
                );
              })}
            </div>

            {/* Monochrome-safe Unified Patch Viewer */}
            <div className="lg:col-span-2 rounded-xl border border-neutral-200 dark:border-neutral-800 bg-neutral-50 dark:bg-neutral-950 overflow-auto max-h-96 font-mono text-[11px] leading-5">
              {patchLines.map((line, idx) => {
                const isAdd = line.startsWith("+") && !line.startsWith("+++");
                const isDel = line.startsWith("-") && !line.startsWith("---");
                const isHunk = line.startsWith("@@") || line.startsWith("diff ");

                return (
                  <div
                    key={idx}
                    className={
                      isAdd
                        ? "px-3 bg-neutral-200/70 dark:bg-neutral-800/80 text-neutral-950 dark:text-neutral-50 border-l-2 border-neutral-800 dark:border-neutral-200 whitespace-pre"
                        : isDel
                          ? "px-3 bg-neutral-100 dark:bg-neutral-900/90 text-neutral-500 dark:text-neutral-400 border-l-2 border-neutral-400 dark:border-neutral-600 line-through/30 whitespace-pre"
                          : isHunk
                            ? "px-3 bg-neutral-100 dark:bg-neutral-900 text-neutral-700 dark:text-neutral-300 font-semibold whitespace-pre"
                            : "px-3 text-neutral-700 dark:text-neutral-300 whitespace-pre"
                    }
                  >
                    {line || " "}
                  </div>
                );
              })}
            </div>
          </div>
        )}
      </M3Card>

      {/* Apply to Repo Modal */}
      <Dialog
        open={applyOpen}
        onClose={() => !applying && setApplyOpen(false)}
        title="Apply Changes to Repository"
        actions={
          <>
            <Button
              variant="secondary"
              onClick={() => setApplyOpen(false)}
              disabled={applying}
            >
              Cancel
            </Button>
            <Button
              variant="primary"
              onClick={() => void handleConfirmApply()}
              disabled={applying}
            >
              {applying ? (
                <Loader2 className="w-4 h-4 animate-spin" />
              ) : (
                <Check className="w-4 h-4" />
              )}
              {applying ? "Applying…" : "Apply & Commit"}
            </Button>
          </>
        }
      >
        <div className="space-y-4">
          <p className="text-xs text-neutral-500 dark:text-neutral-400">
            Merges the isolated worktree changes into your repository and creates
            a commit.
          </p>
          <Input
            label="Target Branch (optional)"
            placeholder="Leave blank to apply to current branch"
            value={targetBranch}
            onChange={(e) => setTargetBranch(e.target.value)}
          />
          <Textarea
            label="Commit Message"
            rows={3}
            value={commitMessage}
            onChange={(e) => setCommitMessage(e.target.value)}
          />
        </div>
      </Dialog>

      {/* Discard Worktree Confirmation Modal */}
      <Dialog
        open={discardOpen}
        onClose={() => !discarding && setDiscardOpen(false)}
        title="Discard Worktree?"
        actions={
          <>
            <Button
              variant="secondary"
              onClick={() => setDiscardOpen(false)}
              disabled={discarding}
            >
              Cancel
            </Button>
            <Button
              variant="danger"
              onClick={() => void handleConfirmDiscard()}
              disabled={discarding}
            >
              {discarding ? (
                <Loader2 className="w-4 h-4 animate-spin" />
              ) : (
                <Trash2 className="w-4 h-4" />
              )}
              {discarding ? "Discarding…" : "Discard Worktree"}
            </Button>
          </>
        }
      >
        <p className="text-sm text-neutral-600 dark:text-neutral-300">
          This permanently removes the isolated Git worktree and all unapplied
          changes for <span className="font-semibold">{task.title}</span>. Your
          main workspace remains untouched.
        </p>
      </Dialog>
    </div>
  );
}
