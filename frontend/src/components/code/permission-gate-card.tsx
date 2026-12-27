import { useState } from "react";
import { Check, Loader2, ShieldAlert, ShieldCheck, X } from "lucide-react";
import { Badge, Button, M3Card } from "@/components/ui";
import type { CodePermissionItem } from "@/lib/api/code-client";

interface PermissionGateCardProps {
  permissions: CodePermissionItem[];
  onResolve: (
    permissionId: string,
    decision: "allow" | "deny",
    rememberForSession: boolean
  ) => Promise<void>;
}

export function PermissionGateCard({
  permissions,
  onResolve,
}: PermissionGateCardProps) {
  const [resolvingId, setResolvingId] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  if (!permissions || permissions.length === 0) return null;

  const handleAction = async (
    permissionId: string,
    decision: "allow" | "deny",
    rememberForSession: boolean
  ) => {
    setResolvingId(permissionId);
    setError(null);
    try {
      await onResolve(permissionId, decision, rememberForSession);
    } catch (err) {
      setError(
        err instanceof Error ? err.message : "Failed to resolve permission."
      );
    } finally {
      setResolvingId(null);
    }
  };

  return (
    <div className="space-y-3">
      {error && (
        <div className="text-xs text-red-700 dark:text-red-300 bg-red-50 dark:bg-red-500/10 border border-red-200 dark:border-red-500/30 rounded-xl px-3 py-2">
          {error}
        </div>
      )}

      {permissions.map((perm) => {
        const busy = resolvingId === perm.id;
        const metadataEntries = Object.entries(perm.metadata ?? {});

        return (
          <M3Card
            key={perm.id}
            className="p-4 space-y-3 border-amber-300 dark:border-amber-500/40 bg-amber-50/40 dark:bg-amber-500/5"
          >
            <div className="flex flex-wrap items-start justify-between gap-2">
              <div className="flex items-start gap-2.5 min-w-0">
                <ShieldAlert className="w-5 h-5 text-amber-600 dark:text-amber-400 mt-0.5 shrink-0" />
                <div className="min-w-0">
                  <div className="flex items-center gap-2 flex-wrap">
                    <span className="text-sm font-semibold text-neutral-900 dark:text-white">
                      {perm.title || "Permission Requested"}
                    </span>
                    <Badge variant="warning">{perm.permission}</Badge>
                  </div>
                  <p className="text-xs text-neutral-500 dark:text-neutral-400 mt-0.5">
                    Action paused awaiting your approval.
                  </p>
                </div>
              </div>
            </div>

            {perm.patterns && perm.patterns.length > 0 && (
              <div className="space-y-1">
                <p className="text-[11px] font-medium uppercase tracking-wider text-neutral-500 dark:text-neutral-400">
                  Targets / Patterns
                </p>
                <div className="flex flex-wrap gap-1.5">
                  {perm.patterns.map((pattern, idx) => (
                    <code
                      key={`${perm.id}-pat-${idx}`}
                      className="px-2 py-0.5 rounded-md text-xs font-mono bg-neutral-100 dark:bg-neutral-800 text-neutral-800 dark:text-neutral-200 border border-neutral-200 dark:border-neutral-700 break-all"
                    >
                      {pattern}
                    </code>
                  ))}
                </div>
              </div>
            )}

            {metadataEntries.length > 0 && (
              <div className="rounded-xl bg-neutral-100/80 dark:bg-neutral-900/70 border border-neutral-200 dark:border-neutral-800 p-2.5 text-xs font-mono text-neutral-700 dark:text-neutral-300 overflow-x-auto">
                {metadataEntries.map(([k, v]) => (
                  <div key={k} className="flex gap-2">
                    <span className="text-neutral-500 dark:text-neutral-400 shrink-0">
                      {k}:
                    </span>
                    <span className="break-all">
                      {typeof v === "string" ? v : JSON.stringify(v)}
                    </span>
                  </div>
                ))}
              </div>
            )}

            <div className="flex flex-wrap items-center justify-end gap-2 pt-1">
              <Button
                type="button"
                variant="danger"
                size="sm"
                disabled={busy}
                onClick={() => void handleAction(perm.id, "deny", false)}
              >
                <X className="w-3.5 h-3.5" />
                Deny
              </Button>
              <Button
                type="button"
                variant="secondary"
                size="sm"
                disabled={busy}
                onClick={() => void handleAction(perm.id, "allow", false)}
              >
                {busy ? (
                  <Loader2 className="w-3.5 h-3.5 animate-spin" />
                ) : (
                  <Check className="w-3.5 h-3.5" />
                )}
                Allow Once
              </Button>
              <Button
                type="button"
                variant="primary"
                size="sm"
                disabled={busy}
                onClick={() => void handleAction(perm.id, "allow", true)}
              >
                <ShieldCheck className="w-3.5 h-3.5" />
                Always Allow for Session
              </Button>
            </div>
          </M3Card>
        );
      })}
    </div>
  );
}
