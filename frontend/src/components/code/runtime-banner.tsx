import { useEffect, useRef, useState } from "react";
import {
  AlertCircle,
  CheckCircle2,
  Download,
  Loader2,
  Lock,
  Plane,
  RefreshCw,
  ShieldCheck,
  Terminal,
  X,
} from "lucide-react";
import { Badge, Button, M3Card } from "@/components/ui";
import {
  installOpenCodeRuntime,
  type RuntimeInstallEvent,
  type RuntimeStatus,
} from "@/lib/api/code-client";

interface RuntimeBannerProps {
  runtime: RuntimeStatus | null;
  policyAllowed: boolean;
  airplaneLocked?: boolean;
  onRuntimeUpdated: () => void | Promise<void>;
}

export function RuntimeBanner({
  runtime,
  policyAllowed,
  airplaneLocked = false,
  onRuntimeUpdated,
}: RuntimeBannerProps) {
  const [installing, setInstalling] = useState(false);
  const [installEvent, setInstallEvent] = useState<RuntimeInstallEvent | null>(null);
  const [installError, setInstallError] = useState<string | null>(null);
  const abortRef = useRef<AbortController | null>(null);

  useEffect(() => {
    return () => {
      abortRef.current?.abort();
    };
  }, []);

  const handleInstall = async () => {
    if (installing || !policyAllowed || airplaneLocked) return;
    abortRef.current?.abort();
    const controller = new AbortController();
    abortRef.current = controller;

    setInstalling(true);
    setInstallError(null);
    setInstallEvent({ status: "starting", percent: 0 });

    try {
      for await (const ev of installOpenCodeRuntime({}, controller.signal)) {
        setInstallEvent(ev);
        if (ev.status === "error" || ev.blocked) {
          setInstallError(ev.error || ev.detail || "Runtime installation failed.");
          break;
        }
        if (ev.status === "done") {
          await onRuntimeUpdated();
          break;
        }
      }
    } catch (err) {
      if ((err as { name?: string })?.name !== "AbortError") {
        setInstallError(
          err instanceof Error ? err.message : "Failed to install OpenCode runtime."
        );
      }
    } finally {
      setInstalling(false);
      abortRef.current = null;
    }
  };

  const handleCancelInstall = () => {
    abortRef.current?.abort();
    setInstalling(false);
    setInstallEvent(null);
  };

  if (!policyAllowed) {
    return (
      <M3Card
        variant="tonal"
        className="border-amber-200 dark:border-amber-500/30 bg-amber-50/80 dark:bg-amber-500/10 px-4 py-3"
      >
        <div className="flex items-start gap-3">
          <Lock className="w-4 h-4 text-amber-600 dark:text-amber-400 mt-0.5 shrink-0" />
          <div className="min-w-0 flex-1">
            <p className="text-sm font-semibold text-neutral-900 dark:text-white">
              Coding Agent Disabled by Enterprise Policy
            </p>
            <p className="text-xs text-neutral-600 dark:text-neutral-400 mt-0.5">
              Your organization&apos;s Enterprise Policy currently restricts autonomous coding
              tasks. Contact your administrator or review Settings → Enterprise Policy.
            </p>
          </div>
          <Badge variant="warning" dot>
            Policy Blocked
          </Badge>
        </div>
      </M3Card>
    );
  }

  const available = Boolean(runtime?.available);
  const shaVerified = Boolean(
    available &&
      (runtime?.spec?.sha256 ||
        runtime?.spec?.expected_sha256 ||
        runtime?.spec?.verified !== false)
  );
  const percent =
    typeof installEvent?.percent === "number"
      ? Math.max(0, Math.min(100, Math.round(installEvent.percent)))
      : null;

  return (
    <div className="space-y-2">
      {airplaneLocked && (
        <div className="flex items-center justify-between gap-3 px-4 py-2.5 rounded-xl border border-neutral-200 dark:border-neutral-700 bg-neutral-100/80 dark:bg-neutral-800/70">
          <div className="flex items-center gap-2.5 min-w-0">
            <Plane className="w-4 h-4 text-neutral-700 dark:text-neutral-300 shrink-0" />
            <p className="text-xs text-neutral-700 dark:text-neutral-300">
              <span className="font-semibold">Airplane Lock Active:</span> Offline mode
              enforced. Remote runtime downloads and cloud models are blocked; local models
              and cached runtimes remain available.
            </p>
          </div>
          <Badge variant="default" dot>
            Offline
          </Badge>
        </div>
      )}

      <M3Card className="px-4 py-3">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-3 min-w-0">
            <div className="flex items-center justify-center w-9 h-9 rounded-xl bg-neutral-100 dark:bg-neutral-800 text-neutral-700 dark:text-neutral-200 border border-neutral-200 dark:border-neutral-700 shrink-0">
              <Terminal className="w-4 h-4" />
            </div>
            <div className="min-w-0">
              <div className="flex items-center gap-2 flex-wrap">
                <span className="text-sm font-semibold text-neutral-900 dark:text-white">
                  {runtime?.display_name ?? "OpenCode Runtime"}
                </span>
                {runtime?.tag && (
                  <Badge variant="default">{runtime.tag}</Badge>
                )}
                {available ? (
                  <Badge variant="success" dot>
                    Ready
                  </Badge>
                ) : (
                  <Badge variant="warning" dot>
                    Not Installed
                  </Badge>
                )}
                {shaVerified && (
                  <Badge variant="info">
                    <ShieldCheck className="w-3 h-3" />
                    SHA-256 Verified
                  </Badge>
                )}
                {runtime?.running && (
                  <Badge variant="default" dot>
                    {runtime.active_sessions} active{" "}
                    {runtime.active_sessions === 1 ? "session" : "sessions"}
                  </Badge>
                )}
              </div>
              <p className="text-xs text-neutral-500 dark:text-neutral-400 mt-0.5 truncate">
                {available && runtime?.binary_path
                  ? `Binary: ${runtime.binary_path}`
                  : runtime?.license
                    ? `License: ${runtime.license} • Managed isolated coding engine`
                    : "Isolated coding runtime for delegated and step-by-step execution"}
              </p>
            </div>
          </div>

          <div className="flex items-center gap-2 shrink-0">
            {!available && runtime?.installable !== false && (
              <Button
                variant="primary"
                size="sm"
                onClick={() => void handleInstall()}
                disabled={installing || airplaneLocked}
                title={
                  airplaneLocked
                    ? "Disable Airplane Lock to download OpenCode"
                    : "Download and verify OpenCode runtime"
                }
              >
                {installing ? (
                  <Loader2 className="w-3.5 h-3.5 animate-spin" />
                ) : (
                  <Download className="w-3.5 h-3.5" />
                )}
                {installing ? "Installing…" : "Install OpenCode"}
              </Button>
            )}
            {available && (
              <Button
                variant="secondary"
                size="sm"
                onClick={() => void onRuntimeUpdated()}
                disabled={installing}
              >
                <RefreshCw className="w-3.5 h-3.5" />
                Check Status
              </Button>
            )}
            {installing && (
              <Button
                variant="ghost"
                size="sm"
                onClick={handleCancelInstall}
              >
                <X className="w-3.5 h-3.5" />
                Cancel
              </Button>
            )}
          </div>
        </div>

        {installing && installEvent && (
          <div className="mt-3 pt-3 border-t border-neutral-100 dark:border-neutral-800 space-y-1.5">
            <div className="flex items-center justify-between text-xs text-neutral-600 dark:text-neutral-400">
              <span className="capitalize font-medium">
                {installEvent.status}
                {installEvent.filename ? ` — ${installEvent.filename}` : ""}
              </span>
              <span>{percent !== null ? `${percent}%` : "Working…"}</span>
            </div>
            <div className="w-full h-1.5 rounded-full bg-neutral-200 dark:bg-neutral-800 overflow-hidden">
              <div
                className="h-full bg-primary-500 transition-all duration-200"
                style={{ width: `${percent ?? 30}%` }}
              />
            </div>
            {installEvent.detail && (
              <p className="text-[11px] text-neutral-500 dark:text-neutral-400">
                {installEvent.detail}
              </p>
            )}
          </div>
        )}

        {!installing && installEvent?.status === "done" && !installError && (
          <div className="mt-2.5 flex items-center gap-2 text-xs text-emerald-600 dark:text-emerald-400">
            <CheckCircle2 className="w-3.5 h-3.5 shrink-0" />
            <span>
              OpenCode runtime installed and verified
              {installEvent.already_exists ? " (already cached)." : "."}
            </span>
          </div>
        )}

        {(installError || runtime?.last_error) && (
          <div className="mt-2.5 flex items-start gap-2 text-xs text-red-700 dark:text-red-300 bg-red-50 dark:bg-red-500/10 border border-red-200 dark:border-red-500/30 rounded-xl px-3 py-2">
            <AlertCircle className="w-3.5 h-3.5 mt-0.5 shrink-0" />
            <span>{installError || runtime?.last_error}</span>
          </div>
        )}
      </M3Card>
    </div>
  );
}
