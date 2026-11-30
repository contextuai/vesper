import { useState, useEffect, useCallback } from "react";
import { useNavigate } from "react-router-dom";
import { Server, Copy, Check, ExternalLink, Loader2, KeyRound, RefreshCw, ShieldCheck } from "lucide-react";
import { api } from "@/lib/transport";
import { Button, Badge } from "@/components/ui";
import { Switch } from "@/components/ui/switch";

const DEFAULT_ENDPOINT_BASE = "http://127.0.0.1:18741/v1";

interface ServerConfigResponse {
  enabled?: boolean;
  server_enabled?: boolean;
  endpoint_base?: string;
  require_auth?: boolean;
  has_api_key?: boolean;
  api_key_masked?: string | null;
}

interface ServerKeyResponse {
  api_key?: string | null;
  has_api_key?: boolean;
  api_key_masked?: string | null;
  require_auth?: boolean;
}

export function DeveloperTab() {
  const navigate = useNavigate();

  const [serverEnabled, setServerEnabled] = useState<boolean>(true);
  const [endpointBase, setEndpointBase] = useState<string>(DEFAULT_ENDPOINT_BASE);
  const [requireAuth, setRequireAuth] = useState<boolean>(false);
  const [hasApiKey, setHasApiKey] = useState<boolean>(false);
  const [apiKeyMasked, setApiKeyMasked] = useState<string | null>(null);
  const [fullApiKey, setFullApiKey] = useState<string | null>(null);

  const [loadingConfig, setLoadingConfig] = useState<boolean>(true);
  const [savingServer, setSavingServer] = useState<boolean>(false);
  const [savingAuth, setSavingAuth] = useState<boolean>(false);
  const [rotatingKey, setRotatingKey] = useState<boolean>(false);
  const [copied, setCopied] = useState<boolean>(false);
  const [copiedKey, setCopiedKey] = useState<boolean>(false);

  const loadServerConfig = useCallback(async () => {
    setLoadingConfig(true);
    try {
      const { data } = await api.get<ServerConfigResponse>("/local-models/server-config");
      const enabled = data?.enabled ?? data?.server_enabled ?? true;
      setServerEnabled(Boolean(enabled));
      if (data?.endpoint_base) {
        setEndpointBase(data.endpoint_base);
      }
      setRequireAuth(Boolean(data?.require_auth));
      setHasApiKey(Boolean(data?.has_api_key));
      setApiKeyMasked(data?.api_key_masked ?? null);
    } catch {
      // Graceful default when endpoint isn't wired yet or sidecar is warming up
      setServerEnabled(true);
      setEndpointBase(DEFAULT_ENDPOINT_BASE);
    } finally {
      setLoadingConfig(false);
    }
  }, []);

  useEffect(() => {
    loadServerConfig();
  }, [loadServerConfig]);

  const applyConfigPayload = (data?: ServerConfigResponse) => {
    if (!data) return;
    const confirmed = data.enabled ?? data.server_enabled;
    if (typeof confirmed === "boolean") {
      setServerEnabled(confirmed);
    }
    if (typeof data.require_auth === "boolean") {
      setRequireAuth(data.require_auth);
    }
    if (typeof data.has_api_key === "boolean") {
      setHasApiKey(data.has_api_key);
    }
    if (data.api_key_masked !== undefined) {
      setApiKeyMasked(data.api_key_masked ?? null);
    }
  };

  const handleToggleServer = async (next: boolean) => {
    setServerEnabled(next);
    setSavingServer(true);
    try {
      const { data } = await api.post<ServerConfigResponse>(
        "/local-models/server-config",
        { enabled: next }
      );
      applyConfigPayload(data);
    } catch {
      // Keep optimistic toggle state if backend route is not wired yet
    } finally {
      setSavingServer(false);
    }
  };

  const handleToggleRequireAuth = async (next: boolean) => {
    setRequireAuth(next);
    setSavingAuth(true);
    try {
      const { data } = await api.post<ServerConfigResponse>(
        "/local-models/server-config",
        { require_auth: next }
      );
      applyConfigPayload(data);
      if (data?.has_api_key && !fullApiKey) {
        const keyRes = await api.get<ServerKeyResponse>("/local-models/server-config/key");
        if (keyRes.data?.api_key) {
          setFullApiKey(keyRes.data.api_key);
        }
      }
    } catch {
      // Keep optimistic toggle state
    } finally {
      setSavingAuth(false);
    }
  };

  const handleRotateKey = async () => {
    setRotatingKey(true);
    try {
      const { data } = await api.post<ServerKeyResponse>("/local-models/server-config/rotate-key");
      if (data?.api_key) {
        setFullApiKey(data.api_key);
        setHasApiKey(true);
        setApiKeyMasked(data.api_key_masked ?? null);
      }
    } catch {
      // ignore errors
    } finally {
      setRotatingKey(false);
    }
  };

  const handleCopyKey = async () => {
    try {
      let keyToCopy = fullApiKey;
      if (!keyToCopy) {
        const { data } = await api.get<ServerKeyResponse>("/local-models/server-config/key");
        keyToCopy = data?.api_key ?? null;
        if (keyToCopy) {
          setFullApiKey(keyToCopy);
        }
      }
      if (!keyToCopy) return;
      await navigator.clipboard.writeText(keyToCopy);
      setCopiedKey(true);
      setTimeout(() => setCopiedKey(false), 1800);
    } catch {
      // ignore clipboard errors
    }
  };

  const handleCopyEndpoint = async () => {
    try {
      await navigator.clipboard.writeText(endpointBase);
      setCopied(true);
      setTimeout(() => setCopied(false), 1800);
    } catch {
      // ignore clipboard errors
    }
  };

  return (
    <div className="space-y-6">
      {/* Local OpenAI /v1 Server Card */}
      <div className="p-5 rounded-2xl border border-neutral-200 dark:border-neutral-800 bg-white dark:bg-neutral-900 space-y-4">
        <div className="flex items-start justify-between gap-4">
          <div className="flex items-start gap-3">
            <div className="flex items-center justify-center w-10 h-10 rounded-xl bg-primary-500/10 text-primary-600 dark:text-primary-400 shrink-0">
              <Server className="w-5 h-5" />
            </div>
            <div>
              <div className="flex items-center gap-2">
                <h3 className="text-sm font-semibold text-neutral-900 dark:text-white">
                  Local OpenAI /v1 Server
                </h3>
                <Badge variant={serverEnabled ? "success" : "default"} dot>
                  {serverEnabled ? "Enabled" : "Disabled"}
                </Badge>
              </div>
              <p className="text-xs text-neutral-500 dark:text-neutral-400 mt-1">
                Expose an OpenAI-compatible local endpoint for Cursor, Continue.dev, Aider, and external tools.
              </p>
            </div>
          </div>

          <div className="flex items-center gap-2 shrink-0">
            {(loadingConfig || savingServer) && (
              <Loader2 className="w-3.5 h-3.5 animate-spin text-neutral-400" />
            )}
            <Switch
              checked={serverEnabled}
              onChange={handleToggleServer}
              disabled={savingServer}
              label="Toggle Local OpenAI /v1 Server"
            />
          </div>
        </div>

        <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3 p-3.5 rounded-xl bg-neutral-50 dark:bg-neutral-800/60 border border-neutral-200/80 dark:border-neutral-700/70">
          <div className="flex items-center gap-2 min-w-0">
            <span className="text-[11px] font-medium uppercase tracking-wider text-neutral-400 shrink-0">
              Endpoint
            </span>
            <code className="text-xs font-mono text-neutral-800 dark:text-neutral-200 truncate">
              {endpointBase}
            </code>
          </div>
          <div className="flex items-center gap-2 shrink-0">
            <Button
              type="button"
              variant="secondary"
              size="sm"
              onClick={handleCopyEndpoint}
            >
              {copied ? (
                <>
                  <Check className="w-3.5 h-3.5 text-emerald-500" />
                  Copied
                </>
              ) : (
                <>
                  <Copy className="w-3.5 h-3.5" />
                  Copy URL
                </>
              )}
            </Button>
            <Button
              type="button"
              variant="tonal"
              size="sm"
              onClick={() => navigate("/server")}
            >
              <ExternalLink className="w-3.5 h-3.5" />
              Open Full Server Inspector
            </Button>
          </div>
        </div>

        {/* Optional Bearer Auth for /v1 */}
        <div className="pt-3 border-t border-neutral-200/80 dark:border-neutral-800 space-y-3">
          <div className="flex items-start justify-between gap-4">
            <div className="flex items-start gap-2.5">
              <div className="flex items-center justify-center w-8 h-8 rounded-lg bg-amber-500/10 text-amber-600 dark:text-amber-400 shrink-0 mt-0.5">
                <ShieldCheck className="w-4 h-4" />
              </div>
              <div>
                <div className="flex items-center gap-2">
                  <h4 className="text-xs font-semibold text-neutral-900 dark:text-white">
                    Require Bearer Auth for /v1
                  </h4>
                  <Badge variant={requireAuth ? "warning" : "default"}>
                    {requireAuth ? "Protected" : "Open on Loopback"}
                  </Badge>
                </div>
                <p className="text-xs text-neutral-500 dark:text-neutral-400 mt-0.5">
                  When enabled, clients calling <code className="font-mono">/v1/*</code> must pass <code className="font-mono">Authorization: Bearer &lt;key&gt;</code>.
                </p>
              </div>
            </div>
            <div className="flex items-center gap-2 shrink-0">
              {savingAuth && <Loader2 className="w-3.5 h-3.5 animate-spin text-neutral-400" />}
              <Switch
                checked={requireAuth}
                onChange={handleToggleRequireAuth}
                disabled={savingAuth}
                label="Require Bearer Auth for /v1"
              />
            </div>
          </div>

          <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3 p-3.5 rounded-xl bg-neutral-50 dark:bg-neutral-800/60 border border-neutral-200/80 dark:border-neutral-700/70">
            <div className="flex items-center gap-2 min-w-0">
              <KeyRound className="w-3.5 h-3.5 text-neutral-400 shrink-0" />
              <span className="text-[11px] font-medium uppercase tracking-wider text-neutral-400 shrink-0">
                API Key
              </span>
              <code className="text-xs font-mono text-neutral-800 dark:text-neutral-200 truncate">
                {fullApiKey || apiKeyMasked || "No key generated yet"}
              </code>
            </div>
            <div className="flex items-center gap-2 shrink-0">
              {hasApiKey && (
                <Button
                  type="button"
                  variant="secondary"
                  size="sm"
                  onClick={handleCopyKey}
                >
                  {copiedKey ? (
                    <>
                      <Check className="w-3.5 h-3.5 text-emerald-500" />
                      Copied
                    </>
                  ) : (
                    <>
                      <Copy className="w-3.5 h-3.5" />
                      Copy Key
                    </>
                  )}
                </Button>
              )}
              <Button
                type="button"
                variant="tonal"
                size="sm"
                onClick={handleRotateKey}
                disabled={rotatingKey}
              >
                <RefreshCw className={`w-3.5 h-3.5 ${rotatingKey ? "animate-spin" : ""}`} />
                {hasApiKey ? "Rotate Key" : "Generate Key"}
              </Button>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}

export default DeveloperTab;
