import { useCallback, useEffect, useState } from "react";
import {
  AlertCircle,
  Building2,
  CheckCircle2,
  Code2,
  Loader2,
  Lock,
  Plane,
  RefreshCw,
  ShieldCheck,
} from "lucide-react";
import { Badge, Button, Input, Textarea } from "@/components/ui";
import { Switch } from "@/components/ui/switch";
import {
  getEnterprisePolicy,
  syncEnterpriseCatalog,
  updateEnterprisePolicy,
  type CatalogSyncResult,
  type EnterprisePolicy,
  type EnterprisePolicyUpdate,
} from "@/lib/api/enterprise-client";

function PolicySourceBadge({ source }: { source: string }) {
  if (source === "env") {
    return (
      <Badge variant="info" dot>
        Environment Policy
      </Badge>
    );
  }
  if (source === "admin_policy") {
    return (
      <Badge variant="warning" dot>
        IT Admin Policy
      </Badge>
    );
  }
  if (source === "user_settings") {
    return (
      <Badge variant="success" dot>
        Custom Configured
      </Badge>
    );
  }
  return <Badge variant="default">Default</Badge>;
}

function LockedBadge() {
  return (
    <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded-md text-[10px] font-semibold bg-amber-100 dark:bg-amber-500/15 text-amber-700 dark:text-amber-300 border border-amber-200 dark:border-amber-500/30">
      <Lock className="w-3 h-3" />
      IT-Managed
    </span>
  );
}

export function EnterprisePolicyPanel() {
  const [policy, setPolicy] = useState<EnterprisePolicy | null>(null);
  const [catalogUrl, setCatalogUrl] = useState("");
  const [catalogExclusive, setCatalogExclusive] = useState(false);
  const [requireSha256, setRequireSha256] = useState(false);
  const [allowAutomations, setAllowAutomations] = useState(true);
  const [allowCodeAgent, setAllowCodeAgent] = useState(true);
  const [codeAgentAllowShell, setCodeAgentAllowShell] = useState(false);
  const [requireCodeApproval, setRequireCodeApproval] = useState(true);
  const [codeAgentAllowedRootsText, setCodeAgentAllowedRootsText] = useState("");

  const [loading, setLoading] = useState(true);
  const [saving, setSaving] = useState(false);
  const [syncing, setSyncing] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [saveMessage, setSaveMessage] = useState<string | null>(null);
  const [syncResult, setSyncResult] = useState<CatalogSyncResult | null>(null);

  const applyPolicy = useCallback((p: EnterprisePolicy) => {
    setPolicy(p);
    setCatalogUrl(p.catalog_url ?? "");
    setCatalogExclusive(p.catalog_exclusive);
    setRequireSha256(p.require_sha256);
    setAllowAutomations(p.allow_automations ?? true);
    setAllowCodeAgent(p.allow_code_agent ?? true);
    setCodeAgentAllowShell(p.code_agent_allow_shell ?? false);
    setRequireCodeApproval(p.require_code_approval ?? true);
    setCodeAgentAllowedRootsText((p.code_agent_allowed_roots ?? []).join("\n"));
  }, []);

  const loadPolicy = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const data = await getEnterprisePolicy();
      applyPolicy(data);
    } catch (err) {
      setError(
        err instanceof Error ? err.message : "Failed to load enterprise policy"
      );
    } finally {
      setLoading(false);
    }
  }, [applyPolicy]);

  useEffect(() => {
    void loadPolicy();
  }, [loadPolicy]);

  const lockedSet = new Set(policy?.locked_fields ?? []);
  const urlLocked = lockedSet.has("catalog_url");
  const exclusiveLocked = lockedSet.has("catalog_exclusive");
  const shaLocked = lockedSet.has("require_sha256");
  const automationsLocked = lockedSet.has("allow_automations");
  const allowCodeAgentLocked = lockedSet.has("allow_code_agent");
  const codeShellLocked = lockedSet.has("code_agent_allow_shell");
  const requireCodeApprovalLocked = lockedSet.has("require_code_approval");
  const allowedRootsLocked = lockedSet.has("code_agent_allowed_roots");
  const opencodeBinaryLocked = lockedSet.has("opencode_binary_path");
  const airplaneLocked =
    lockedSet.has("airplane_lock_enforced") ||
    Boolean(policy?.airplane_lock_enforced);

  const normalizedAllowedRoots = codeAgentAllowedRootsText
    .split(/\r?\n/)
    .map((s) => s.trim())
    .filter(Boolean);

  const hasUnlockedChanges =
    !!policy &&
    ((!urlLocked && (catalogUrl.trim() || null) !== (policy.catalog_url ?? null)) ||
      (!exclusiveLocked && catalogExclusive !== policy.catalog_exclusive) ||
      (!shaLocked && requireSha256 !== policy.require_sha256) ||
      (!automationsLocked && allowAutomations !== (policy.allow_automations ?? true)) ||
      (!allowCodeAgentLocked && allowCodeAgent !== (policy.allow_code_agent ?? true)) ||
      (!codeShellLocked && codeAgentAllowShell !== (policy.code_agent_allow_shell ?? false)) ||
      (!requireCodeApprovalLocked &&
        requireCodeApproval !== (policy.require_code_approval ?? true)) ||
      (!allowedRootsLocked &&
        JSON.stringify(normalizedAllowedRoots) !==
          JSON.stringify(policy.code_agent_allowed_roots ?? [])));

  const buildUnlockedPatch = (): EnterprisePolicyUpdate => {
    const patch: EnterprisePolicyUpdate = {};
    if (!urlLocked) patch.catalog_url = catalogUrl.trim() || null;
    if (!exclusiveLocked) patch.catalog_exclusive = catalogExclusive;
    if (!shaLocked) patch.require_sha256 = requireSha256;
    if (!automationsLocked) patch.allow_automations = allowAutomations;
    if (!allowCodeAgentLocked) patch.allow_code_agent = allowCodeAgent;
    if (!codeShellLocked) patch.code_agent_allow_shell = codeAgentAllowShell;
    if (!requireCodeApprovalLocked) patch.require_code_approval = requireCodeApproval;
    if (!allowedRootsLocked) patch.code_agent_allowed_roots = normalizedAllowedRoots;
    return patch;
  };

  const handleSave = async () => {
    if (!policy) return;
    setSaving(true);
    setError(null);
    setSaveMessage(null);
    try {
      const updated = await updateEnterprisePolicy(buildUnlockedPatch());
      applyPolicy(updated);
      setSaveMessage("Enterprise policy settings saved.");
    } catch (err) {
      setError(
        err instanceof Error ? err.message : "Failed to save enterprise policy"
      );
    } finally {
      setSaving(false);
    }
  };

  const handleSyncCatalog = async () => {
    setSyncing(true);
    setError(null);
    setSyncResult(null);
    try {
      // Save any pending unlocked URL / exclusive changes before syncing
      if (hasUnlockedChanges) {
        const updated = await updateEnterprisePolicy(buildUnlockedPatch());
        applyPolicy(updated);
      }
      const result = await syncEnterpriseCatalog();
      setSyncResult(result);
    } catch (err) {
      setError(
        err instanceof Error ? err.message : "Catalog sync failed"
      );
    } finally {
      setSyncing(false);
    }
  };

  if (loading) {
    return (
      <div className="flex items-center gap-2 py-8 justify-center text-xs text-neutral-500">
        <Loader2 className="w-4 h-4 animate-spin text-primary-500" />
        Loading enterprise policy...
      </div>
    );
  }

  return (
    <div className="space-y-5" data-testid="enterprise-policy-panel">
      {/* Header */}
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div className="flex items-start gap-3">
          <div className="flex items-center justify-center w-10 h-10 rounded-xl bg-primary-50 dark:bg-primary-500/10 shrink-0">
            <Building2 className="w-5 h-5 text-primary-500" />
          </div>
          <div>
            <h3 className="text-base font-semibold text-neutral-900 dark:text-white">
              Enterprise Model Catalog &amp; Integrity Policy
            </h3>
            <p className="text-xs text-neutral-500 dark:text-neutral-400 mt-0.5">
              Override the model catalog with an internal mirror or local manifest, enforce SHA-256 verification, and inspect IT-locked controls.
            </p>
          </div>
        </div>
        {policy && <PolicySourceBadge source={policy.policy_source} />}
      </div>

      {policy?.policy_file && (
        <div className="flex items-center gap-2 px-3.5 py-2.5 rounded-xl border border-amber-200 dark:border-amber-500/30 bg-amber-50/60 dark:bg-amber-500/10 text-xs text-amber-800 dark:text-amber-200">
          <Lock className="w-3.5 h-3.5 shrink-0" />
          <span>
            Active admin policy file:{" "}
            <code className="font-mono">{policy.policy_file}</code>
          </span>
        </div>
      )}

      {error && (
        <div className="flex items-center gap-2 p-3 rounded-xl bg-red-50 dark:bg-red-500/10 border border-red-200 dark:border-red-500/30 text-xs text-red-700 dark:text-red-300">
          <AlertCircle className="w-4 h-4 shrink-0" />
          <span>{error}</span>
        </div>
      )}

      {saveMessage && (
        <div className="flex items-center gap-2 p-3 rounded-xl bg-emerald-50 dark:bg-emerald-500/10 border border-emerald-200 dark:border-emerald-500/30 text-xs text-emerald-700 dark:text-emerald-300">
          <CheckCircle2 className="w-4 h-4 shrink-0" />
          <span>{saveMessage}</span>
        </div>
      )}

      {syncResult && (
        <div className="flex items-center gap-2 p-3 rounded-xl bg-emerald-50 dark:bg-emerald-500/10 border border-emerald-200 dark:border-emerald-500/30 text-xs text-emerald-700 dark:text-emerald-300">
          <CheckCircle2 className="w-4 h-4 shrink-0" />
          <span>
            Synced {syncResult.merged_count} model(s) from{" "}
            <span className="font-semibold">{syncResult.source}</span> (total in
            catalog: {syncResult.total_catalog_models}).
          </span>
        </div>
      )}

      {/* Custom Catalog Source */}
      <div className="rounded-2xl border border-neutral-200 dark:border-neutral-800 bg-white dark:bg-neutral-900 p-5 space-y-4">
        <div className="flex items-center justify-between gap-2">
          <div>
            <h4 className="text-sm font-semibold text-neutral-900 dark:text-white">
              Custom Model Catalog URL or Local File Path
            </h4>
            <p className="text-xs text-neutral-500 dark:text-neutral-400 mt-0.5">
              Accepts <code className="font-mono">https://</code> mirror URLs,{" "}
              <code className="font-mono">file://</code> URIs, or local filesystem paths (works offline under Airplane Lock).
            </p>
          </div>
          {urlLocked && <LockedBadge />}
        </div>

        <Input
          value={catalogUrl}
          onChange={(e) => {
            setCatalogUrl(e.target.value);
            setSaveMessage(null);
          }}
          disabled={urlLocked || saving}
          placeholder="https://internal.corp/vesper/models.json or /etc/vesper/models.json"
          aria-label="Custom models.json URL or local file path"
        />

        {/* Exclusive Mode Toggle */}
        <div className="flex items-center justify-between gap-4 pt-3 border-t border-neutral-100 dark:border-neutral-800">
          <div className="min-w-0">
            <div className="flex items-center gap-2">
              <span className="text-sm font-medium text-neutral-900 dark:text-white">
                Exclusive Catalog Mode
              </span>
              {exclusiveLocked && <LockedBadge />}
            </div>
            <p className="text-xs text-neutral-500 dark:text-neutral-400 mt-0.5">
              Hide built-in community models and expose only models approved in your enterprise catalog.
            </p>
          </div>
          <Switch
            checked={catalogExclusive}
            onChange={(checked) => {
              setCatalogExclusive(checked);
              setSaveMessage(null);
            }}
            disabled={exclusiveLocked || saving}
            label="Exclusive Catalog Mode"
          />
        </div>

        {/* Require SHA-256 Toggle */}
        <div className="flex items-center justify-between gap-4 pt-3 border-t border-neutral-100 dark:border-neutral-800">
          <div className="min-w-0">
            <div className="flex items-center gap-2">
              <ShieldCheck className="w-4 h-4 text-emerald-500 shrink-0" />
              <span className="text-sm font-medium text-neutral-900 dark:text-white">
                Require SHA-256 Verification
              </span>
              {shaLocked && <LockedBadge />}
            </div>
            <p className="text-xs text-neutral-500 dark:text-neutral-400 mt-0.5">
              Block loading or downloading any GGUF file that lacks a verified SHA-256 checksum or fails verification.
            </p>
          </div>
          <Switch
            checked={requireSha256}
            onChange={(checked) => {
              setRequireSha256(checked);
              setSaveMessage(null);
            }}
            disabled={shaLocked || saving}
            label="Require SHA-256 Verification"
          />
        </div>

        {/* Airplane Lock Policy Status */}
        <div className="flex items-center justify-between gap-4 pt-3 border-t border-neutral-100 dark:border-neutral-800">
          <div className="min-w-0">
            <div className="flex items-center gap-2">
              <Plane className="w-4 h-4 text-amber-500 shrink-0" />
              <span className="text-sm font-medium text-neutral-900 dark:text-white">
                Policy-Enforced Airplane Lock
              </span>
              {airplaneLocked && <LockedBadge />}
            </div>
            <p className="text-xs text-neutral-500 dark:text-neutral-400 mt-0.5">
              {policy?.airplane_lock_enforced
                ? "Airplane Lock is enforced by IT policy and cannot be disabled by users."
                : "Not enforced by IT policy. Users may toggle Airplane Lock from the Privacy Shield."}
            </p>
          </div>
          <Badge variant={policy?.airplane_lock_enforced ? "warning" : "default"} dot>
            {policy?.airplane_lock_enforced ? "Enforced" : "Not Enforced"}
          </Badge>
        </div>

        {/* Allow Background Automations Toggle */}
        <div className="flex items-center justify-between gap-4 pt-3 border-t border-neutral-100 dark:border-neutral-800">
          <div className="min-w-0">
            <div className="flex items-center gap-2">
              <span className="text-sm font-medium text-neutral-900 dark:text-white">
                Allow Background Automations
              </span>
              {automationsLocked && <LockedBadge />}
            </div>
            <p className="text-xs text-neutral-500 dark:text-neutral-400 mt-0.5">
              Permit scheduled, cron, and folder-watch routines to execute locally or via approved providers.
            </p>
          </div>
          <Switch
            checked={allowAutomations}
            onChange={(checked) => {
              setAllowAutomations(checked);
              setSaveMessage(null);
            }}
            disabled={automationsLocked || saving}
            label="Allow Background Automations"
          />
        </div>

        {/* Coding Agent Policy */}
        <div className="pt-4 border-t border-neutral-100 dark:border-neutral-800 space-y-4">
          <div className="flex items-center gap-2">
            <Code2 className="w-4 h-4 text-primary-500 shrink-0" />
            <h4 className="text-sm font-semibold text-neutral-900 dark:text-white">
              Coding Agent Policy
            </h4>
          </div>

          <div className="flex items-center justify-between gap-4">
            <div className="min-w-0">
              <div className="flex items-center gap-2">
                <span className="text-sm font-medium text-neutral-900 dark:text-white">
                  Allow Coding Agent
                </span>
                {allowCodeAgentLocked && <LockedBadge />}
              </div>
              <p className="text-xs text-neutral-500 dark:text-neutral-400 mt-0.5">
                Permit launching isolated git worktree coding tasks and multi-agent orchestrations.
              </p>
            </div>
            <Switch
              checked={allowCodeAgent}
              onChange={(checked) => {
                setAllowCodeAgent(checked);
                setSaveMessage(null);
              }}
              disabled={allowCodeAgentLocked || saving}
              label="Allow Coding Agent"
            />
          </div>

          <div className="flex items-center justify-between gap-4 pt-3 border-t border-neutral-100 dark:border-neutral-800">
            <div className="min-w-0">
              <div className="flex items-center gap-2">
                <span className="text-sm font-medium text-neutral-900 dark:text-white">
                  Allow Shell Execution
                </span>
                {codeShellLocked && <LockedBadge />}
              </div>
              <p className="text-xs text-neutral-500 dark:text-neutral-400 mt-0.5">
                Allow coding agents to run shell commands (tests, builds, linters) inside task worktrees.
              </p>
            </div>
            <Switch
              checked={codeAgentAllowShell}
              onChange={(checked) => {
                setCodeAgentAllowShell(checked);
                setSaveMessage(null);
              }}
              disabled={codeShellLocked || saving}
              label="Allow Shell Execution"
            />
          </div>

          <div className="flex items-center justify-between gap-4 pt-3 border-t border-neutral-100 dark:border-neutral-800">
            <div className="min-w-0">
              <div className="flex items-center gap-2">
                <span className="text-sm font-medium text-neutral-900 dark:text-white">
                  Require Code Apply Approval
                </span>
                {requireCodeApprovalLocked && <LockedBadge />}
              </div>
              <p className="text-xs text-neutral-500 dark:text-neutral-400 mt-0.5">
                Require explicit user or reviewer approval before merging worktree changes into target branches.
              </p>
            </div>
            <Switch
              checked={requireCodeApproval}
              onChange={(checked) => {
                setRequireCodeApproval(checked);
                setSaveMessage(null);
              }}
              disabled={requireCodeApprovalLocked || saving}
              label="Require Code Apply Approval"
            />
          </div>

          <div className="pt-3 border-t border-neutral-100 dark:border-neutral-800 space-y-2">
            <div className="flex items-center justify-between gap-2">
              <span className="text-sm font-medium text-neutral-900 dark:text-white">
                Allowed Workspace Roots
              </span>
              {allowedRootsLocked && <LockedBadge />}
            </div>
            <Textarea
              rows={3}
              value={codeAgentAllowedRootsText}
              onChange={(e) => {
                setCodeAgentAllowedRootsText(e.target.value);
                setSaveMessage(null);
              }}
              disabled={allowedRootsLocked || saving}
              placeholder={"/Users/you/Projects\n/workspace/repos"}
              helperText="One allowed directory path per line. Leave empty to allow any local git repository."
              aria-label="Allowed Workspace Roots"
            />
          </div>

          {(policy?.opencode_binary_path || opencodeBinaryLocked) && (
            <div className="pt-3 border-t border-neutral-100 dark:border-neutral-800 space-y-1.5">
              <div className="flex items-center justify-between gap-2">
                <span className="text-sm font-medium text-neutral-900 dark:text-white">
                  Managed Runtime Binary Path
                </span>
                {opencodeBinaryLocked && <LockedBadge />}
              </div>
              <div className="px-3 py-2 rounded-xl bg-neutral-100 dark:bg-neutral-800/80 border border-neutral-200 dark:border-neutral-700 text-xs font-mono text-neutral-700 dark:text-neutral-300 break-all">
                {policy?.opencode_binary_path || "Not configured"}
              </div>
            </div>
          )}
        </div>

        {/* Actions */}
        <div className="flex flex-wrap items-center justify-between gap-3 pt-4 border-t border-neutral-100 dark:border-neutral-800">
          <Button
            variant="secondary"
            size="sm"
            onClick={handleSyncCatalog}
            disabled={syncing || saving}
          >
            {syncing ? (
              <Loader2 className="w-3.5 h-3.5 animate-spin" />
            ) : (
              <RefreshCw className="w-3.5 h-3.5" />
            )}
            Sync Catalog Now
          </Button>

          <Button
            variant="primary"
            size="sm"
            onClick={handleSave}
            disabled={saving || syncing || !hasUnlockedChanges}
          >
            {saving ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : null}
            Save Policy Settings
          </Button>
        </div>
      </div>
    </div>
  );
}
