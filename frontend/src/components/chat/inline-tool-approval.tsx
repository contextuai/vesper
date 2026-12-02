import { useState } from "react";
import { Check, X, ShieldAlert, Loader2, Server, Wrench } from "lucide-react";
import { api } from "@/lib/transport";
import { Button, Badge } from "@/components/ui";
import { cn } from "@/lib/utils";

export interface ToolApprovalRequest {
  approval_id: string;
  tool_name: string;
  arguments: Record<string, unknown>;
  server_name?: string;
}

interface InlineToolApprovalProps {
  request: ToolApprovalRequest;
  initialDecision?: "approved" | "denied" | null;
  onResolved?: (approvalId: string, approved: boolean) => void;
  className?: string;
}

export function InlineToolApproval({
  request,
  initialDecision = null,
  onResolved,
  className,
}: InlineToolApprovalProps) {
  const [decision, setDecision] = useState<"approved" | "denied" | null>(initialDecision);
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const formattedArgs = (() => {
    try {
      return JSON.stringify(request.arguments ?? {}, null, 2);
    } catch {
      return String(request.arguments ?? "");
    }
  })();

  const handleDecision = async (approved: boolean) => {
    if (submitting || decision !== null) return;
    setSubmitting(true);
    setError(null);
    try {
      await api.post(`/tool-approvals/${encodeURIComponent(request.approval_id)}`, {
        approved,
      });
      setDecision(approved ? "approved" : "denied");
      onResolved?.(request.approval_id, approved);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to submit decision");
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <div
      className={cn(
        "rounded-xl border p-3.5 space-y-2.5 text-xs transition-colors",
        decision === "approved"
          ? "border-emerald-500/30 bg-emerald-50/60 dark:bg-emerald-500/5"
          : decision === "denied"
            ? "border-red-500/30 bg-red-50/60 dark:bg-red-500/5"
            : "border-amber-500/35 bg-amber-50/50 dark:bg-amber-500/5",
        className
      )}
    >
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-2 min-w-0">
          <ShieldAlert className="w-4 h-4 text-amber-500 shrink-0" />
          <span className="font-semibold text-neutral-900 dark:text-neutral-100">
            Tool Approval Required
          </span>
          <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded-md bg-neutral-900/5 dark:bg-white/10 font-mono text-[11px] font-medium text-neutral-800 dark:text-neutral-200">
            <Wrench className="w-3 h-3 text-primary-500" />
            {request.tool_name}
          </span>
          {request.server_name && (
            <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded-md bg-purple-500/10 text-purple-700 dark:text-purple-300 text-[11px] font-medium">
              <Server className="w-3 h-3" />
              {request.server_name}
            </span>
          )}
        </div>

        {decision !== null && (
          <Badge variant={decision === "approved" ? "success" : "error"} dot>
            {decision === "approved" ? "Approved" : "Denied"}
          </Badge>
        )}
      </div>

      <pre className="p-2.5 rounded-lg bg-neutral-950 text-neutral-100 font-mono text-[11px] overflow-x-auto max-h-48">
        {formattedArgs}
      </pre>

      {error && (
        <div className="text-[11px] text-red-600 dark:text-red-400 font-medium">
          {error}
        </div>
      )}

      {decision === null && (
        <div className="flex items-center justify-end gap-2 pt-0.5">
          <Button
            type="button"
            variant="secondary"
            size="sm"
            onClick={() => handleDecision(false)}
            disabled={submitting}
          >
            <X className="w-3.5 h-3.5 text-red-500" />
            Deny
          </Button>
          <Button
            type="button"
            variant="primary"
            size="sm"
            onClick={() => handleDecision(true)}
            disabled={submitting}
          >
            {submitting ? (
              <Loader2 className="w-3.5 h-3.5 animate-spin" />
            ) : (
              <Check className="w-3.5 h-3.5" />
            )}
            Approve
          </Button>
        </div>
      )}
    </div>
  );
}

export default InlineToolApproval;
