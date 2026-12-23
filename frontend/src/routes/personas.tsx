import { useState, useEffect, useCallback, useRef } from "react";
import { cn } from "@/lib/utils";
import {
  Sparkles,
  Plus,
  Search,
  Pencil,
  Trash2,
  X,
  MessageSquare,
  Code,
  Database,
  Globe,
  FileText,
  Bot,
  Plug,
  RefreshCw,
  Loader2,
  Check,
  AlertCircle,
  ArrowLeft,
  ArrowRight,
  Cloud,
  Server,
  Zap,
  ShieldCheck,
  ShieldAlert,
  Share2,
  FileCode2,
  Network,
} from "lucide-react";
import {
  getPersonas,
  getPersona,
  getPersonaTypes,
  createPersona,
  updatePersona,
  deletePersona,
  testConnection,
  type Persona,
  type PersonaType,
  type CredentialField,
  type CreatePersonaRequest,
  type DiscoveredTool,
  type DiscoveredMethod,
  type ToolPolicy,
} from "@/lib/api/personas-client";

const CONNECTOR_TYPE_FILTERS = [
  { id: "all", label: "All" },
  { id: "mcp", label: "MCP" },
  { id: "api", label: "API & Specs" },
  { id: "agents", label: "Agents" },
  { id: "data", label: "Data" },
  { id: "web", label: "Web" },
] as const;

type ConnectorFilterId = (typeof CONNECTOR_TYPE_FILTERS)[number]["id"];

const STANDARD_HTTP_METHODS: DiscoveredMethod[] = [
  { method: "GET", description: "Read resources", risk: "read", default_policy: "allow" },
  { method: "HEAD", description: "Fetch headers / check existence", risk: "read", default_policy: "allow" },
  { method: "OPTIONS", description: "Query supported capabilities", risk: "read", default_policy: "allow" },
  { method: "POST", description: "Create resources or trigger actions", risk: "write", default_policy: "allow" },
  { method: "PUT", description: "Replace resources", risk: "write", default_policy: "allow" },
  { method: "PATCH", description: "Partially update resources", risk: "write", default_policy: "allow" },
  { method: "DELETE", description: "Delete resources", risk: "destructive", default_policy: "block" },
];

function getConnectorTypeId(persona: Persona): string {
  return persona.persona_type_id || persona.type || "generic";
}

function matchesTypeFilter(typeId: string, filter: ConnectorFilterId): boolean {
  if (filter === "all") return true;
  const t = typeId.toLowerCase();
  if (filter === "mcp") return t === "mcp" || t === "mcp_server";
  if (filter === "api") {
    return ["api_integration", "api_connector", "openapi_spec", "graphql_endpoint"].includes(t);
  }
  if (filter === "agents") return ["generic", "nexus_agent", "a2a_agent"].includes(t);
  if (filter === "data") return ["postgresql", "mysql", "mssql", "snowflake", "mongodb"].includes(t);
  if (filter === "web") return t === "web_search" || t === "web_researcher";
  return false;
}

const PERSONA_TYPE_ICONS: Record<string, React.ElementType> = {
  generic: Bot,
  nexus_agent: Bot,
  web_search: Globe,
  web_researcher: Globe,
  postgresql: Database,
  mysql: Database,
  mssql: Database,
  snowflake: Cloud,
  mongodb: Database,
  mcp: Server,
  mcp_server: Server,
  api_integration: Plug,
  api_connector: Plug,
  a2a_agent: Network,
  openapi_spec: FileCode2,
  graphql_endpoint: Share2,
  chat: MessageSquare,
  code: Code,
  document: FileText,
  default: Bot,
};

function getPersonaTypeIcon(typeId: string) {
  return PERSONA_TYPE_ICONS[typeId] || PERSONA_TYPE_ICONS.default;
}

const TYPE_COLORS: Record<string, { bg: string; text: string }> = {
  generic: { bg: "bg-sky-50 dark:bg-sky-500/10", text: "text-sky-600 dark:text-sky-400" },
  nexus_agent: { bg: "bg-sky-50 dark:bg-sky-500/10", text: "text-sky-600 dark:text-sky-400" },
  web_search: { bg: "bg-emerald-50 dark:bg-emerald-500/10", text: "text-emerald-600 dark:text-emerald-400" },
  web_researcher: { bg: "bg-emerald-50 dark:bg-emerald-500/10", text: "text-emerald-600 dark:text-emerald-400" },
  postgresql: { bg: "bg-blue-50 dark:bg-blue-500/10", text: "text-blue-600 dark:text-blue-400" },
  mysql: { bg: "bg-orange-50 dark:bg-orange-500/10", text: "text-orange-600 dark:text-orange-400" },
  mssql: { bg: "bg-red-50 dark:bg-red-500/10", text: "text-red-600 dark:text-red-400" },
  snowflake: { bg: "bg-cyan-50 dark:bg-cyan-500/10", text: "text-cyan-600 dark:text-cyan-400" },
  mongodb: { bg: "bg-green-50 dark:bg-green-500/10", text: "text-green-600 dark:text-green-400" },
  mcp: { bg: "bg-purple-50 dark:bg-purple-500/10", text: "text-purple-600 dark:text-purple-400" },
  mcp_server: { bg: "bg-purple-50 dark:bg-purple-500/10", text: "text-purple-600 dark:text-purple-400" },
  api_integration: { bg: "bg-indigo-50 dark:bg-indigo-500/10", text: "text-indigo-600 dark:text-indigo-400" },
  api_connector: { bg: "bg-indigo-50 dark:bg-indigo-500/10", text: "text-indigo-600 dark:text-indigo-400" },
  a2a_agent: { bg: "bg-violet-50 dark:bg-violet-500/10", text: "text-violet-600 dark:text-violet-400" },
  openapi_spec: { bg: "bg-teal-50 dark:bg-teal-500/10", text: "text-teal-600 dark:text-teal-400" },
  graphql_endpoint: { bg: "bg-pink-50 dark:bg-pink-500/10", text: "text-pink-600 dark:text-pink-400" },
};

function getTypeColors(typeId: string) {
  return TYPE_COLORS[typeId] ?? { bg: "bg-neutral-50 dark:bg-neutral-800", text: "text-neutral-600 dark:text-neutral-400" };
}

function getDefaultCredentials(typeId: string): Record<string, string> {
  switch (typeId) {
    case "mcp":
    case "mcp_server":
      return { transport: "stdio", auth_type: "none" };
    case "api_integration":
    case "api_connector":
    case "a2a_agent":
    case "openapi_spec":
    case "graphql_endpoint":
      return { auth_type: "none" };
    case "snowflake":
      return { auth_type: "pat" };
    case "postgresql":
    case "mysql":
    case "mssql":
      return { auth_type: "password" };
    case "web_search":
      return { provider: "tavily", maxResults: "10" };
    default:
      return {};
  }
}

function getVisibleCredentialFields(
  typeId: string,
  rawFields: CredentialField[],
  creds: Record<string, string>,
): CredentialField[] {
  const t = typeId.toLowerCase();

  const authFieldGroup = (authType: string, fieldName: string): boolean | null => {
    if (fieldName === "auth_type") return true;
    if (fieldName === "bearer_token") return authType === "bearer";
    if (["api_key_location", "api_key_header", "api_key_name", "api_key", "apiKey"].includes(fieldName)) {
      return authType === "api_key";
    }
    if (["username", "password"].includes(fieldName)) {
      return authType === "basic";
    }
    if (["oauth_token_url", "oauth_client_id", "oauth_client_secret", "oauth_scope", "oauth_access_token"].includes(fieldName)) {
      return authType === "oauth2";
    }
    if (fieldName === "headers") {
      return authType === "custom_headers";
    }
    return null;
  };

  if (t === "mcp" || t === "mcp_server") {
    const transport = creds.transport || (creds.endpoint_url ? "sse" : "stdio");
    const authType = creds.auth_type || "none";
    return rawFields.filter((f) => {
      if (f.name === "transport") return true;
      if (transport === "stdio") {
        return ["command", "args", "server_url", "env"].includes(f.name);
      }
      if (f.name === "endpoint_url") return true;
      if (["command", "args", "server_url", "env"].includes(f.name)) return false;
      const ag = authFieldGroup(authType, f.name);
      return ag === null ? true : ag;
    });
  }

  if (["api_integration", "api_connector", "a2a_agent", "openapi_spec", "graphql_endpoint"].includes(t)) {
    const authType = creds.auth_type || "none";
    return rawFields.filter((f) => {
      const ag = authFieldGroup(authType, f.name);
      return ag === null ? true : ag;
    });
  }

  if (t === "snowflake") {
    const authType = creds.auth_type || "pat";
    return rawFields.filter((f) => {
      if (["account", "auth_type", "warehouse", "database", "schema", "role"].includes(f.name)) return true;
      if (f.name === "pat_token") return authType === "pat";
      if (f.name === "username") return authType === "key_pair" || authType === "password_mfa";
      if (["private_key_pem", "private_key_passphrase"].includes(f.name)) return authType === "key_pair";
      if (["oauth_token_url", "oauth_client_id", "oauth_client_secret", "oauth_access_token", "oauth_scope"].includes(f.name)) {
        return authType === "oauth2";
      }
      if (["password", "mfa_passcode"].includes(f.name)) return authType === "password_mfa";
      return true;
    });
  }

  if (["postgresql", "mysql", "mssql"].includes(t)) {
    const authType = creds.auth_type || "password";
    return rawFields.filter((f) => {
      if (f.name === "auth_type") return true;
      if (f.name === "connection_uri") return authType === "connection_uri";
      if (["host", "server", "port", "database"].includes(f.name)) return authType !== "connection_uri";
      if (["username", "password"].includes(f.name)) return authType === "password" || authType === "ssl_cert";
      if (["ssl_mode", "ssl_ca_cert", "ssl_client_cert", "ssl_client_key"].includes(f.name)) {
        return authType === "ssl_cert";
      }
      if (["aws_region", "aws_access_key_id", "aws_secret_access_key"].includes(f.name)) {
        return authType === "aws_rds_iam";
      }
      if (["tenant_id", "client_id", "client_secret"].includes(f.name)) {
        return authType === "azure_entra_id";
      }
      if (f.name === "encrypt") return authType !== "connection_uri";
      return true;
    });
  }

  if (t === "web_search" || t === "web_researcher") {
    const provider = creds.provider || "tavily";
    return rawFields.filter((f) => {
      if (f.name === "provider" || f.name === "maxResults") return true;
      if (f.name === "api_key") return ["tavily", "brave", "exa"].includes(provider);
      if (f.name === "searxng_url") return provider === "searxng";
      return true;
    });
  }

  return rawFields;
}

interface PersonaFormData {
  name: string;
  description: string;
  type: string;
  system_prompt: string;
  credentials: Record<string, string>;
  tool_policy: ToolPolicy;
}

const emptyForm: PersonaFormData = {
  name: "",
  description: "",
  type: "generic",
  system_prompt: "",
  credentials: {},
  tool_policy: {},
};

const QUICK_START_PRESETS: Array<{
  id: string;
  label: string;
  badge: string;
  form: PersonaFormData;
}> = [
  {
    id: "mcp_fs",
    label: "Local Filesystem MCP",
    badge: "MCP stdio",
    form: {
      name: "Local Filesystem MCP",
      description: "Read & inspect files in your workspace via the Model Context Protocol",
      type: "mcp",
      system_prompt: "Use the attached MCP filesystem tools to inspect files accurately before answering.",
      credentials: {
        transport: "stdio",
        auth_type: "none",
        command: "npx",
        args: "-y @modelcontextprotocol/server-filesystem ./",
        server_url: "npx -y @modelcontextprotocol/server-filesystem ./",
      },
      tool_policy: {},
    },
  },
  {
    id: "mcp_git",
    label: "Git / Repo MCP",
    badge: "MCP stdio",
    form: {
      name: "Git Repository Inspector",
      description: "Inspect git history, diffs, and branches using MCP",
      type: "mcp",
      system_prompt: "Analyze git commits, diffs, and branch state before proposing code changes.",
      credentials: {
        transport: "stdio",
        auth_type: "none",
        command: "npx",
        args: "-y @modelcontextprotocol/server-git",
        server_url: "npx -y @modelcontextprotocol/server-git",
      },
      tool_policy: {},
    },
  },
  {
    id: "web_search",
    label: "Web Search & Grounding",
    badge: "Web Tool",
    form: {
      name: "Live Web Researcher",
      description: "Search and synthesize live web sources with citations",
      type: "web_search",
      system_prompt: "Search the web when up-to-date facts are required and cite sources clearly.",
      credentials: {
        provider: "duckduckgo",
        maxResults: "10",
      },
      tool_policy: {},
    },
  },
  {
    id: "rest_api",
    label: "REST API Endpoint",
    badge: "HTTP API",
    form: {
      name: "REST API Endpoint",
      description: "Connect to a REST API with scoped auth and HTTP method controls",
      type: "api_integration",
      system_prompt: "Use only allowed HTTP methods to query or update the connected API.",
      credentials: {
        baseUrl: "https://api.example.com",
        auth_type: "bearer",
      },
      tool_policy: {
        allowed_methods: ["GET", "HEAD", "OPTIONS", "POST", "PUT", "PATCH"],
        blocked_methods: ["DELETE"],
      },
    },
  },
];

export default function PersonasPage() {
  const [personas, setPersonas] = useState<Persona[]>([]);
  const [loading, setLoading] = useState(true);
  const [search, setSearch] = useState("");
  const [activeTypeFilter, setActiveTypeFilter] = useState<ConnectorFilterId>("all");
  const [wizardOpen, setWizardOpen] = useState(false);
  const [wizardStep, setWizardStep] = useState<1 | 2>(1);
  const [typeSearch, setTypeSearch] = useState("");
  const [editingId, setEditingId] = useState<string | null>(null);
  const [form, setForm] = useState<PersonaFormData>(emptyForm);
  const [saving, setSaving] = useState(false);
  const [deleteConfirm, setDeleteConfirm] = useState<string | null>(null);
  const [personaTypes, setPersonaTypes] = useState<PersonaType[]>([]);
  const [testing, setTesting] = useState(false);
  const [testResult, setTestResult] = useState<{ success: boolean; message: string } | null>(null);
  const [discoveredTools, setDiscoveredTools] = useState<DiscoveredTool[]>([]);
  const [discoveredMethods, setDiscoveredMethods] = useState<DiscoveredMethod[]>([]);
  const [toolFilter, setToolFilter] = useState("");
  const [loadingEditCreds, setLoadingEditCreds] = useState(false);
  const [credLoadFailed, setCredLoadFailed] = useState(false);
  const [saveError, setSaveError] = useState<string | null>(null);
  const editSeqRef = useRef(0);

  const loadPersonas = useCallback(async () => {
    setLoading(true);
    try {
      const data = await getPersonas();
      setPersonas(data);
      return data;
    } catch (err) {
      console.warn("Failed to load personas:", err);
      return [];
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    loadPersonas();
    getPersonaTypes()
      .then(setPersonaTypes)
      .catch((err) => console.warn("Failed to load persona types:", err));
  }, [loadPersonas]);

  const filtered = personas.filter((p) => {
    const typeId = getConnectorTypeId(p);
    const matchesSearch =
      !search ||
      p.name.toLowerCase().includes(search.toLowerCase()) ||
      p.description?.toLowerCase().includes(search.toLowerCase()) ||
      typeId.toLowerCase().includes(search.toLowerCase());
    const matchesType = matchesTypeFilter(typeId, activeTypeFilter);
    return matchesSearch && matchesType;
  });

  function resetDiscoveryState() {
    setTestResult(null);
    setDiscoveredTools([]);
    setDiscoveredMethods([]);
    setToolFilter("");
    setSaveError(null);
    setCredLoadFailed(false);
    setLoadingEditCreds(false);
  }

  function openCreate() {
    editSeqRef.current += 1;
    setForm(emptyForm);
    setEditingId(null);
    setWizardStep(1);
    setTypeSearch("");
    resetDiscoveryState();
    setWizardOpen(true);
  }

  function openPreset(presetForm: PersonaFormData) {
    editSeqRef.current += 1;
    setForm({
      ...presetForm,
      credentials: { ...presetForm.credentials },
      tool_policy: { ...presetForm.tool_policy },
    });
    setEditingId(null);
    setWizardStep(2);
    setTypeSearch("");
    resetDiscoveryState();
    if (
      presetForm.tool_policy?.allowed_methods?.length ||
      presetForm.tool_policy?.blocked_methods?.length
    ) {
      setDiscoveredMethods(STANDARD_HTTP_METHODS);
    }
    setWizardOpen(true);
  }

  async function openEdit(persona: Persona) {
    const seq = ++editSeqRef.current;
    const typeId = getConnectorTypeId(persona);
    const initialPolicy = persona.tool_policy || {};
    setForm({
      name: persona.name,
      description: persona.description || "",
      type: typeId,
      system_prompt: persona.system_prompt || "",
      credentials: {},
      tool_policy: initialPolicy,
    });
    setEditingId(persona.id);
    setWizardStep(2);
    resetDiscoveryState();
    setLoadingEditCreds(true);
    if (initialPolicy.discovered_tools && initialPolicy.discovered_tools.length > 0) {
      setDiscoveredTools(initialPolicy.discovered_tools);
    }
    if (
      ["api_integration", "api_connector", "openapi_spec"].includes(typeId.toLowerCase()) &&
      (initialPolicy.allowed_methods?.length || initialPolicy.blocked_methods?.length)
    ) {
      setDiscoveredMethods(STANDARD_HTTP_METHODS);
    }
    setWizardOpen(true);

    // Fetch full persona with real credentials so editing never overwrites with {_encrypted: true}
    try {
      const full = await getPersona(persona.id, true);
      if (seq !== editSeqRef.current) return;

      const rawCreds = (full.credentials || {}) as Record<string, unknown>;
      if (rawCreds._encrypted) {
        setCredLoadFailed(true);
        setSaveError("Saved credentials could not be decrypted. Reload or cancel to avoid overwriting credentials.");
        return;
      }

      const stringCreds: Record<string, string> = {};
      for (const [k, v] of Object.entries(rawCreds)) {
        if (v !== undefined && v !== null) {
          stringCreds[k] = typeof v === "string" ? v : JSON.stringify(v);
        }
      }
      const fullPolicy = full.tool_policy || initialPolicy;
      setForm({
        name: full.name || persona.name,
        description: full.description || "",
        type: getConnectorTypeId(full) || typeId,
        system_prompt: full.system_prompt || persona.system_prompt || "",
        credentials: stringCreds,
        tool_policy: fullPolicy,
      });
      if (fullPolicy.discovered_tools && fullPolicy.discovered_tools.length > 0) {
        setDiscoveredTools(fullPolicy.discovered_tools);
      }
    } catch (err) {
      if (seq !== editSeqRef.current) return;
      const msg = err instanceof Error ? err.message : "Failed to load saved credentials";
      setCredLoadFailed(true);
      setSaveError(`Could not load connector credentials (${msg}). Saving is disabled to protect saved secrets.`);
    } finally {
      if (seq === editSeqRef.current) {
        setLoadingEditCreds(false);
      }
    }
  }

  async function handleSave() {
    if (!form.name.trim() || loadingEditCreds || credLoadFailed) return;
    setSaving(true);
    setSaveError(null);
    try {
      const payload: CreatePersonaRequest = {
        name: form.name,
        description: form.description,
        persona_type_id: form.type,
        type: form.type,
        system_prompt: form.system_prompt || undefined,
        credentials: form.credentials,
        tool_policy: form.tool_policy,
      };

      if (editingId) {
        await updatePersona(editingId, payload);
      } else {
        await createPersona(payload);
      }
      setWizardOpen(false);
      await loadPersonas();
    } catch (err) {
      const msg = err instanceof Error ? err.message : "Failed to save connector";
      setSaveError(msg);
      console.error("Failed to save persona:", err);
    } finally {
      setSaving(false);
    }
  }

  async function handleDelete(id: string) {
    try {
      await deletePersona(id);
      setDeleteConfirm(null);
      await loadPersonas();
    } catch (err) {
      console.error("Failed to delete persona:", err);
    }
  }

  return (
    <div className="p-6 max-w-6xl mx-auto">
      {/* M3 Header */}
      <div className="flex flex-wrap items-center justify-between gap-4 mb-6">
        <div className="flex items-center gap-3.5">
          <div className="flex items-center justify-center w-11 h-11 rounded-2xl bg-primary-500/12 text-primary-600 dark:text-primary-400 border border-primary-500/20">
            <Sparkles className="w-5 h-5" />
          </div>
          <div>
            <h1 className="text-xl font-bold tracking-tight text-neutral-900 dark:text-neutral-100">
              Connectors &amp; MCP
            </h1>
            <p className="text-xs sm:text-sm text-neutral-500 dark:text-neutral-400">
              {personas.length} connector{personas.length !== 1 ? "s" : ""} &middot; Plug in MCP servers, A2A agents, APIs, OpenAPI/GraphQL, and data sources with per-tool governance
            </p>
          </div>
        </div>
        <div className="flex items-center gap-2">
          <button
            onClick={loadPersonas}
            disabled={loading}
            className="p-2.5 rounded-full border border-neutral-200/80 dark:border-neutral-700/80 bg-white/80 dark:bg-neutral-800/80 hover:bg-neutral-100 dark:hover:bg-neutral-700 text-neutral-500 transition-colors"
            title="Refresh connectors"
          >
            <RefreshCw className={cn("w-4 h-4", loading && "animate-spin")} />
          </button>
          <button
            onClick={openCreate}
            className="flex items-center gap-2 px-4 py-2.5 bg-primary-500 hover:bg-primary-600 text-on-primary rounded-full text-sm font-medium shadow-sm shadow-primary-500/25 transition-all active:scale-[0.98]"
          >
            <Plus className="w-4 h-4" />
            Add MCP / Connector
          </button>
        </div>
      </div>

      {/* 1-Click MCP & Tool Quick-Start Presets */}
      <div className="mb-6 p-4 m3-card">
        <div className="flex flex-wrap items-center justify-between gap-2 mb-2.5">
          <span className="text-xs font-semibold text-neutral-700 dark:text-neutral-300 flex items-center gap-1.5">
            <Zap className="w-3.5 h-3.5 text-primary-500" />
            1-Click MCP &amp; Connector Quick-Start Templates
          </span>
          <span className="text-[11px] text-neutral-400">
            Pre-fills configuration and opens directly on Step 2
          </span>
        </div>
        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-2">
          {QUICK_START_PRESETS.map((preset) => (
            <button
              key={preset.id}
              type="button"
              onClick={() => openPreset(preset.form)}
              className="flex flex-col items-start p-2.5 rounded-lg border border-neutral-200 dark:border-neutral-700/80 hover:border-primary-500/50 hover:bg-primary-50/30 dark:hover:bg-primary-500/5 text-left transition-all group"
            >
              <div className="flex items-center justify-between w-full mb-1">
                <span className="text-xs font-semibold text-neutral-900 dark:text-white group-hover:text-primary-600 dark:group-hover:text-primary-400">
                  {preset.label}
                </span>
                <span className="px-1.5 py-0.5 rounded text-[10px] font-medium bg-purple-500/10 text-purple-600 dark:text-purple-400">
                  {preset.badge}
                </span>
              </div>
              <span className="text-[11px] text-neutral-500 dark:text-neutral-400 line-clamp-1">
                {preset.form.description}
              </span>
            </button>
          ))}
        </div>
      </div>

      {/* Search + Connector Type Filter Chips */}
      <div className="flex flex-wrap items-center gap-3 mb-6">
        <div className="relative flex-1 min-w-[220px] max-w-sm">
          <Search className="absolute left-3.5 top-1/2 -translate-y-1/2 w-4 h-4 text-neutral-400" />
          <input
            type="text"
            value={search}
            onChange={(e) => setSearch(e.target.value)}
            placeholder="Search connectors..."
            className="w-full pl-10 pr-4 py-2 rounded-full border border-neutral-200/80 dark:border-neutral-700/80 bg-white/90 dark:bg-neutral-900/90 text-sm text-neutral-900 dark:text-neutral-100 placeholder-neutral-400 focus:outline-none focus:ring-2 focus:ring-primary-500/40"
          />
        </div>
        <div className="flex flex-wrap items-center gap-1.5">
          {CONNECTOR_TYPE_FILTERS.map((flt) => (
            <button
              key={flt.id}
              onClick={() => setActiveTypeFilter(flt.id)}
              className={cn(
                "px-3.5 py-1.5 rounded-full text-xs font-medium transition-all",
                activeTypeFilter === flt.id
                  ? "bg-primary-500/15 text-primary-700 dark:text-primary-300 ring-1 ring-primary-500/30 font-semibold"
                  : "bg-white/80 dark:bg-neutral-900/70 border border-neutral-200/80 dark:border-neutral-800 text-neutral-600 dark:text-neutral-400 hover:bg-neutral-100 dark:hover:bg-neutral-800"
              )}
            >
              {flt.label}
            </button>
          ))}
        </div>
      </div>

      {/* Connector grid */}
      {loading ? (
        <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-4">
          {[1, 2, 3].map((i) => (
            <div
              key={i}
              className="h-40 rounded-2xl bg-neutral-100 dark:bg-neutral-800 animate-pulse"
            />
          ))}
        </div>
      ) : filtered.length === 0 ? (
        <div className="text-center py-16 m3-card">
          <Sparkles className="w-12 h-12 text-primary-400/70 mx-auto mb-4" />
          <h3 className="text-lg font-semibold text-neutral-700 dark:text-neutral-300 mb-1">
            {personas.length === 0 ? "No connectors yet" : "No matches"}
          </h3>
          <p className="text-sm text-neutral-500 dark:text-neutral-400 mb-4">
            {personas.length === 0
              ? "Create your first connector to plug in external data sources, APIs, or MCP servers."
              : "Try a different search or connector type filter."}
          </p>
          {personas.length === 0 && (
            <button
              onClick={openCreate}
              className="inline-flex items-center gap-2 px-4 py-2 bg-primary-500 hover:bg-primary-600 text-on-primary rounded-full text-sm font-medium transition-all active:scale-[0.98]"
            >
              <Plus className="w-4 h-4" />
              Create Connector
            </button>
          )}
        </div>
      ) : (
        <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-4">
          {filtered.map((persona) => {
            const typeId = getConnectorTypeId(persona);
            const typeMeta = personaTypes.find(
              (pt) => pt.id === typeId || (typeId === "mcp_server" && pt.id === "mcp")
            );
            const Icon = getPersonaTypeIcon(typeId);
            const colors = getTypeColors(typeId);
            const blockedToolsCount = persona.tool_policy?.blocked_tools?.length ?? 0;
            const allowedMethods = persona.tool_policy?.allowed_methods ?? [];
            const blockedMethodsCount = persona.tool_policy?.blocked_methods?.length ?? 0;

            return (
              <div
                key={persona.id}
                className="m3-card p-5 hover:shadow-md hover:border-primary-500/35 transition-all group"
              >
                <div className="flex items-start justify-between mb-3">
                  <div className="flex items-center gap-3">
                    <div className={cn("p-2 rounded-lg", colors.bg)}>
                      <Icon className={cn("w-5 h-5", colors.text)} />
                    </div>
                    <div>
                      <h3 className="font-semibold text-neutral-900 dark:text-neutral-100 text-sm">
                        {persona.name}
                      </h3>
                      <span className="text-xs text-neutral-400">
                        {typeMeta?.name || typeId}
                      </span>
                    </div>
                  </div>
                  <div className="flex items-center gap-1 opacity-0 group-hover:opacity-100 transition-opacity">
                    <button
                      onClick={() => openEdit(persona)}
                      className="p-1.5 rounded-md hover:bg-neutral-100 dark:hover:bg-neutral-700 text-neutral-400 hover:text-neutral-600 dark:hover:text-neutral-300 transition-colors"
                      title="Edit connector"
                    >
                      <Pencil className="w-3.5 h-3.5" />
                    </button>
                    <button
                      onClick={() => setDeleteConfirm(persona.id)}
                      className="p-1.5 rounded-md hover:bg-red-50 dark:hover:bg-red-500/10 text-neutral-400 hover:text-red-500 transition-colors"
                      title="Delete connector"
                    >
                      <Trash2 className="w-3.5 h-3.5" />
                    </button>
                  </div>
                </div>
                <p className="text-sm text-neutral-600 dark:text-neutral-400 line-clamp-2 mb-3">
                  {persona.description || "No description"}
                </p>
                {(blockedToolsCount > 0 || blockedMethodsCount > 0 || allowedMethods.length > 0) && (
                  <div className="flex flex-wrap items-center gap-1.5 mb-2">
                    {allowedMethods.length > 0 && (
                      <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded-full text-[10px] font-medium bg-emerald-500/10 text-emerald-700 dark:text-emerald-300">
                        <ShieldCheck className="w-3 h-3" />
                        {allowedMethods.join(", ")} allowed
                      </span>
                    )}
                    {(blockedToolsCount > 0 || blockedMethodsCount > 0) && (
                      <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded-full text-[10px] font-medium bg-amber-500/10 text-amber-700 dark:text-amber-300">
                        <ShieldAlert className="w-3 h-3" />
                        {blockedToolsCount + blockedMethodsCount} blocked
                      </span>
                    )}
                  </div>
                )}
                {persona.system_prompt && (
                  <div className="text-xs text-neutral-400 dark:text-neutral-500 bg-neutral-50 dark:bg-neutral-900 rounded-lg px-3 py-2 line-clamp-2 font-mono">
                    {persona.system_prompt}
                  </div>
                )}
              </div>
            );
          })}
        </div>
      )}

      {/* Delete confirmation */}
      {deleteConfirm && (
        <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/50">
          <div className="bg-white dark:bg-neutral-800 rounded-xl p-6 max-w-sm mx-4 shadow-xl">
            <h3 className="text-lg font-semibold text-neutral-900 dark:text-neutral-100 mb-2">
              Delete connector?
            </h3>
            <p className="text-sm text-neutral-500 dark:text-neutral-400 mb-4">
              This action cannot be undone.
            </p>
            <div className="flex justify-end gap-2">
              <button
                onClick={() => setDeleteConfirm(null)}
                className="px-4 py-2 rounded-lg text-sm font-medium bg-neutral-100 dark:bg-neutral-700 text-neutral-700 dark:text-neutral-300 hover:bg-neutral-200 dark:hover:bg-neutral-600 transition-colors"
              >
                Cancel
              </button>
              <button
                onClick={() => handleDelete(deleteConfirm)}
                className="px-4 py-2 rounded-lg text-sm font-medium bg-red-500 text-white hover:bg-red-600 transition-colors"
              >
                Delete
              </button>
            </div>
          </div>
        </div>
      )}

      {/* Create/Edit Wizard */}
      {wizardOpen && (() => {
        const selectedType = personaTypes.find(
          (pt) => pt.id === form.type || (form.type === "mcp_server" && pt.id === "mcp")
        );
        const rawCredFields = selectedType?.credentialFields ?? [];
        const credFields = getVisibleCredentialFields(form.type, rawCredFields, form.credentials);
        const isEdit = !!editingId;

        const filteredTypes = personaTypes.filter(
          (pt) =>
            !typeSearch ||
            pt.name.toLowerCase().includes(typeSearch.toLowerCase()) ||
            pt.description?.toLowerCase().includes(typeSearch.toLowerCase())
        );

        function selectType(typeId: string) {
          setForm((prev) => ({
            ...prev,
            type: typeId,
            credentials: getDefaultCredentials(typeId),
            tool_policy: {},
          }));
          resetDiscoveryState();
          setWizardStep(2);
        }

        function updateCredential(fieldName: string, value: string) {
          setForm((prev) => ({
            ...prev,
            credentials: { ...prev.credentials, [fieldName]: value },
          }));
        }

        function toggleToolAllowed(toolName: string) {
          setForm((prev) => {
            const allNames = discoveredTools.map((t) => t.name);
            const currentBlocked = new Set(prev.tool_policy.blocked_tools || []);
            if (currentBlocked.has(toolName)) {
              currentBlocked.delete(toolName);
            } else {
              currentBlocked.add(toolName);
            }
            const blockedList = Array.from(currentBlocked);
            const allowedList = allNames.filter((n) => !currentBlocked.has(n));
            return {
              ...prev,
              tool_policy: {
                ...prev.tool_policy,
                allowed_tools: allowedList,
                blocked_tools: blockedList,
                discovered_tools: discoveredTools,
              },
            };
          });
        }

        function setAllToolsPolicy(allowAll: boolean) {
          const allNames = discoveredTools.map((t) => t.name);
          setForm((prev) => ({
            ...prev,
            tool_policy: {
              ...prev.tool_policy,
              allowed_tools: allowAll ? allNames : [],
              blocked_tools: allowAll ? [] : allNames,
              discovered_tools: discoveredTools,
            },
          }));
        }

        function toggleMethodAllowed(methodName: string) {
          setForm((prev) => {
            const upper = methodName.toUpperCase();
            const methodsSource = discoveredMethods.length > 0 ? discoveredMethods : STANDARD_HTTP_METHODS;
            const allMethodNames = methodsSource.map((m) => m.method.toUpperCase());
            const currentBlocked = new Set(
              (prev.tool_policy.blocked_methods || []).map((m) => m.toUpperCase())
            );
            if (currentBlocked.has(upper)) {
              currentBlocked.delete(upper);
            } else {
              currentBlocked.add(upper);
            }
            const blockedList = Array.from(currentBlocked);
            const allowedList = allMethodNames.filter((m) => !currentBlocked.has(m));
            return {
              ...prev,
              tool_policy: {
                ...prev.tool_policy,
                allowed_methods: allowedList,
                blocked_methods: blockedList,
              },
            };
          });
        }

        function applyMethodPreset(preset: "readonly" | "allow_all" | "block_all") {
          const methodsSource = discoveredMethods.length > 0 ? discoveredMethods : STANDARD_HTTP_METHODS;
          const allMethodNames = methodsSource.map((m) => m.method.toUpperCase());
          let allowed: string[] = [];
          let blocked: string[] = [];
          if (preset === "readonly") {
            const readVerbs = new Set(["GET", "HEAD", "OPTIONS"]);
            allowed = allMethodNames.filter((m) => readVerbs.has(m));
            blocked = allMethodNames.filter((m) => !readVerbs.has(m));
          } else if (preset === "allow_all") {
            allowed = allMethodNames;
            blocked = [];
          } else {
            allowed = [];
            blocked = allMethodNames;
          }
          setForm((prev) => ({
            ...prev,
            tool_policy: {
              ...prev.tool_policy,
              allowed_methods: allowed,
              blocked_methods: blocked,
            },
          }));
        }

        function renderCredentialField(field: CredentialField) {
          const inputClass =
            "w-full px-3 py-2 rounded-lg border border-neutral-200 dark:border-neutral-700 bg-white dark:bg-neutral-900 text-sm text-neutral-900 dark:text-neutral-100 focus:outline-none focus:ring-2 focus:ring-primary-500/50";
          const val = form.credentials[field.name] ?? "";

          if (field.type === "textarea") {
            return (
              <textarea
                value={val}
                onChange={(e) => updateCredential(field.name, e.target.value)}
                rows={3}
                placeholder={field.placeholder}
                className={cn(inputClass, "resize-none font-mono")}
              />
            );
          }
          if (field.type === "select" && field.options) {
            return (
              <select
                value={val}
                onChange={(e) => updateCredential(field.name, e.target.value)}
                className={inputClass}
              >
                <option value="">Select...</option>
                {field.options.map((opt) => (
                  <option key={opt} value={opt}>
                    {opt}
                  </option>
                ))}
              </select>
            );
          }
          if (field.type === "boolean") {
            return (
              <label className="flex items-center gap-2 text-sm text-neutral-700 dark:text-neutral-300">
                <input
                  type="checkbox"
                  checked={val === "true"}
                  onChange={(e) => updateCredential(field.name, e.target.checked ? "true" : "false")}
                  className="rounded border-neutral-300 dark:border-neutral-600 text-primary-500 focus:ring-primary-500/50"
                />
                {field.label}
              </label>
            );
          }
          const inputType =
            field.type === "number"
              ? "number"
              : field.type === "password"
              ? "password"
              : field.type === "email"
              ? "email"
              : field.type === "url"
              ? "url"
              : "text";
          return (
            <input
              type={inputType}
              value={val}
              onChange={(e) => updateCredential(field.name, e.target.value)}
              placeholder={field.placeholder}
              className={inputClass}
            />
          );
        }

        const testableTypes = [
          "postgresql",
          "mysql",
          "mssql",
          "snowflake",
          "mongodb",
          "mcp",
          "mcp_server",
          "api_integration",
          "api_connector",
          "web_search",
          "web_researcher",
          "a2a_agent",
          "openapi_spec",
          "graphql_endpoint",
        ];
        const canTest = testableTypes.includes(form.type);

        async function handleTestConnection() {
          setTesting(true);
          setTestResult(null);
          try {
            const result = await testConnection(form.type, form.credentials);
            setTestResult({
              success: result.success,
              message: result.success
                ? result.message || "Connection successful"
                : result.error || "Connection failed",
            });

            if (result.success && result.details) {
              const details = result.details;
              // Extract discovered tools / operations / skills
              const rawTools = (details.tools || details.operations) as Array<Record<string, unknown>> | undefined;
              let nextTools: DiscoveredTool[] = [];
              if (Array.isArray(rawTools)) {
                nextTools = rawTools
                  .map((t) => {
                    if (typeof t === "string") return { name: t };
                    return {
                      name: String(t.name || ""),
                      description: t.description ? String(t.description) : undefined,
                      input_schema: (t.input_schema as Record<string, unknown>) || undefined,
                      operation_type: t.operation_type ? String(t.operation_type) : undefined,
                      method: t.method ? String(t.method) : undefined,
                      path: t.path ? String(t.path) : undefined,
                      display_name: t.display_name ? String(t.display_name) : undefined,
                      risk: t.risk ? String(t.risk) : undefined,
                      default_policy: t.default_policy ? String(t.default_policy) : undefined,
                    };
                  })
                  .filter((t) => t.name);
              }
              setDiscoveredTools(nextTools);

              // Extract HTTP methods if returned (API Endpoint / OpenAPI)
              const rawMethods = details.methods as DiscoveredMethod[] | undefined;
              const nextMethods = Array.isArray(rawMethods) ? rawMethods : [];
              setDiscoveredMethods(nextMethods);

              // Reconcile policy with newly discovered items (preserve user choices if editing)
              setForm((prev) => {
                const existingPolicy = prev.tool_policy || {};
                let nextAllowedTools = existingPolicy.allowed_tools;
                let nextBlockedTools = existingPolicy.blocked_tools;

                if (nextTools.length > 0) {
                  const prevBlocked = new Set(existingPolicy.blocked_tools || []);
                  const hasExistingSelection =
                    (existingPolicy.allowed_tools?.length ?? 0) > 0 ||
                    (existingPolicy.blocked_tools?.length ?? 0) > 0;
                  if (!hasExistingSelection) {
                    nextBlockedTools = nextTools
                      .filter((t) => t.default_policy === "block")
                      .map((t) => t.name);
                  } else {
                    nextBlockedTools = nextTools
                      .filter((t) => prevBlocked.has(t.name))
                      .map((t) => t.name);
                  }
                  const blockedSet = new Set(nextBlockedTools);
                  nextAllowedTools = nextTools
                    .filter((t) => !blockedSet.has(t.name))
                    .map((t) => t.name);
                }

                let nextAllowedMethods = existingPolicy.allowed_methods;
                let nextBlockedMethods = existingPolicy.blocked_methods;
                if (nextMethods.length > 0) {
                  const hasExistingMethods =
                    (existingPolicy.allowed_methods?.length ?? 0) > 0 ||
                    (existingPolicy.blocked_methods?.length ?? 0) > 0;
                  if (!hasExistingMethods) {
                    nextBlockedMethods = nextMethods
                      .filter((m) => m.default_policy === "block")
                      .map((m) => m.method.toUpperCase());
                  } else {
                    const prevBlockedM = new Set(
                      (existingPolicy.blocked_methods || []).map((m) => m.toUpperCase())
                    );
                    nextBlockedMethods = nextMethods
                      .filter((m) => prevBlockedM.has(m.method.toUpperCase()))
                      .map((m) => m.method.toUpperCase());
                  }
                  const blockedMSet = new Set(nextBlockedMethods);
                  nextAllowedMethods = nextMethods
                    .filter((m) => !blockedMSet.has(m.method.toUpperCase()))
                    .map((m) => m.method.toUpperCase());
                }

                return {
                  ...prev,
                  tool_policy: {
                    ...existingPolicy,
                    allowed_tools: nextAllowedTools,
                    blocked_tools: nextBlockedTools,
                    discovered_tools: nextTools.length > 0 ? nextTools : existingPolicy.discovered_tools,
                    allowed_methods: nextAllowedMethods,
                    blocked_methods: nextBlockedMethods,
                  },
                };
              });
            }
          } catch (err) {
            const msg = err instanceof Error ? err.message : "Connection test failed";
            setTestResult({ success: false, message: msg });
          } finally {
            setTesting(false);
          }
        }

        const showMethodsPanel =
          discoveredMethods.length > 0 ||
          (isEdit &&
            ["api_integration", "api_connector", "openapi_spec"].includes(form.type.toLowerCase()) &&
            ((form.tool_policy.allowed_methods?.length ?? 0) > 0 ||
              (form.tool_policy.blocked_methods?.length ?? 0) > 0));

        const showToolsPanel = discoveredTools.length > 0;

        const filteredDiscoveredTools = discoveredTools.filter(
          (t) =>
            !toolFilter ||
            t.name.toLowerCase().includes(toolFilter.toLowerCase()) ||
            (t.description || "").toLowerCase().includes(toolFilter.toLowerCase())
        );
        const blockedToolsSet = new Set(form.tool_policy.blocked_tools || []);
        const allowedToolsCount = discoveredTools.filter((t) => !blockedToolsSet.has(t.name)).length;
        const blockedToolsCount = discoveredTools.length - allowedToolsCount;

        const activeMethods = discoveredMethods.length > 0 ? discoveredMethods : STANDARD_HTTP_METHODS;
        const blockedMethodsSet = new Set(
          (form.tool_policy.blocked_methods || []).map((m) => m.toUpperCase())
        );

        return (
          <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/50 backdrop-blur-sm">
            <div className="bg-white dark:bg-neutral-900 rounded-2xl w-full max-w-4xl mx-4 shadow-2xl border border-neutral-200 dark:border-neutral-700 max-h-[90vh] flex flex-col overflow-hidden">
              {/* Header with step indicator */}
              <div className="flex items-center justify-between px-6 py-4 border-b border-neutral-200 dark:border-neutral-800 shrink-0">
                <div className="flex items-center gap-3">
                  <div className="p-2 rounded-lg bg-primary-50 dark:bg-primary-500/10">
                    <Sparkles className="w-5 h-5 text-primary-500" />
                  </div>
                  <div>
                    <h2 className="text-lg font-semibold text-neutral-900 dark:text-white">
                      {isEdit ? "Edit Connector" : "Add New Connector"}
                    </h2>
                    <p className="text-xs text-neutral-500 dark:text-neutral-400">
                      {wizardStep === 1
                        ? "Choose the type of connector you want to create"
                        : `Configure your ${selectedType?.name ?? "connector"}`}
                    </p>
                  </div>
                </div>
                <div className="flex items-center gap-4">
                  {/* Step indicator */}
                  <div className="flex items-center gap-2">
                    <div
                      className={cn(
                        "w-7 h-7 rounded-full flex items-center justify-center text-xs font-bold transition-colors",
                        wizardStep >= 1
                          ? "bg-primary-500 text-on-primary"
                          : "bg-neutral-200 dark:bg-neutral-700 text-neutral-500"
                      )}
                    >
                      {wizardStep > 1 ? <Check className="w-3.5 h-3.5" /> : "1"}
                    </div>
                    <div className="w-8 h-0.5 bg-neutral-200 dark:bg-neutral-700">
                      <div
                        className={cn(
                          "h-full transition-all",
                          wizardStep >= 2 ? "w-full bg-primary-500" : "w-0"
                        )}
                      />
                    </div>
                    <div
                      className={cn(
                        "w-7 h-7 rounded-full flex items-center justify-center text-xs font-bold transition-colors",
                        wizardStep >= 2
                          ? "bg-primary-500 text-on-primary"
                          : "bg-neutral-200 dark:bg-neutral-700 text-neutral-500"
                      )}
                    >
                      2
                    </div>
                  </div>
                  <button
                    onClick={() => {
                      editSeqRef.current += 1;
                      setWizardOpen(false);
                    }}
                    className="p-2 rounded-lg hover:bg-neutral-100 dark:hover:bg-neutral-800 transition-colors"
                  >
                    <X className="w-5 h-5 text-neutral-500" />
                  </button>
                </div>
              </div>

              {/* Body */}
              <div className="flex-1 overflow-y-auto">
                {/* ─── Step 1: Select Connector Type ─── */}
                {wizardStep === 1 && (
                  <div className="p-6 space-y-4">
                    <div>
                      <h3 className="text-lg font-semibold text-neutral-900 dark:text-white mb-1">
                        Select Connector Type
                      </h3>
                      <p className="text-sm text-neutral-500 dark:text-neutral-400">
                        Choose the type of connector you want to create
                      </p>
                    </div>

                    {/* Search */}
                    <div className="relative">
                      <Search className="absolute left-3 top-1/2 -translate-y-1/2 w-4 h-4 text-neutral-400" />
                      <input
                        type="text"
                        value={typeSearch}
                        onChange={(e) => setTypeSearch(e.target.value)}
                        placeholder="Search connector types..."
                        className="w-full pl-10 pr-4 py-2.5 rounded-lg border border-neutral-200 dark:border-neutral-700 bg-neutral-50 dark:bg-neutral-800 text-sm text-neutral-900 dark:text-neutral-100 placeholder-neutral-400 focus:outline-none focus:ring-2 focus:ring-primary-500/50"
                      />
                    </div>

                    {/* Type grid */}
                    <div className="grid grid-cols-2 sm:grid-cols-3 md:grid-cols-4 lg:grid-cols-5 gap-3">
                      {filteredTypes.map((pt) => {
                        const Icon = getPersonaTypeIcon(pt.id);
                        const colors = getTypeColors(pt.id);
                        return (
                          <button
                            key={pt.id}
                            type="button"
                            onClick={() => selectType(pt.id)}
                            className={cn(
                              "flex flex-col items-center gap-2 p-4 rounded-xl border-2 transition-all hover:shadow-md text-center group",
                              form.type === pt.id
                                ? "border-primary-500 bg-primary-50 dark:bg-primary-500/10 shadow-md"
                                : "border-neutral-200 dark:border-neutral-700 hover:border-primary-300 dark:hover:border-primary-700"
                            )}
                          >
                            <div
                              className={cn(
                                "w-10 h-10 rounded-lg flex items-center justify-center transition-colors",
                                form.type === pt.id ? "bg-primary-100 dark:bg-primary-500/20" : colors.bg
                              )}
                            >
                              <Icon
                                className={cn(
                                  "w-5 h-5 transition-colors",
                                  form.type === pt.id ? "text-primary-500" : colors.text
                                )}
                              />
                            </div>
                            <div>
                              <p className="text-sm font-medium text-neutral-900 dark:text-white leading-tight">
                                {pt.name}
                              </p>
                              <p className="text-[11px] text-neutral-500 dark:text-neutral-400 line-clamp-2 mt-0.5">
                                {pt.description}
                              </p>
                            </div>
                          </button>
                        );
                      })}
                    </div>

                    {filteredTypes.length === 0 && (
                      <div className="text-center py-8 text-sm text-neutral-400">
                        No connector types match your search
                      </div>
                    )}
                  </div>
                )}

                {/* ─── Step 2: Configure Details ─── */}
                {wizardStep === 2 && (
                  <div className="p-6 space-y-4">
                    {/* Selected type badge */}
                    {selectedType && !isEdit && (
                      <div className="flex items-center gap-2 mb-2">
                        <button
                          type="button"
                          onClick={() => setWizardStep(1)}
                          className="flex items-center gap-1.5 text-xs font-medium text-primary-600 dark:text-primary-400 hover:text-primary-700 dark:hover:text-primary-300 transition-colors"
                        >
                          <ArrowLeft className="w-3.5 h-3.5" />
                          Change type
                        </button>
                        <span className="text-neutral-300 dark:text-neutral-600">|</span>
                        <span className="text-xs font-medium text-neutral-500 dark:text-neutral-400">
                          {selectedType.icon ? `${selectedType.icon} ` : ""}
                          {selectedType.name}
                        </span>
                      </div>
                    )}

                    {/* Name (Category removed as requested) */}
                    <div>
                      <label className="block text-sm font-medium text-neutral-700 dark:text-neutral-300 mb-1">
                        Name <span className="text-red-500">*</span>
                      </label>
                      <input
                        type="text"
                        value={form.name}
                        onChange={(e) => setForm({ ...form, name: e.target.value })}
                        placeholder="e.g., Production API or Filesystem MCP"
                        className="w-full px-3 py-2 rounded-lg border border-neutral-200 dark:border-neutral-700 bg-white dark:bg-neutral-900 text-sm text-neutral-900 dark:text-neutral-100 focus:outline-none focus:ring-2 focus:ring-primary-500/50"
                      />
                    </div>

                    {/* Description */}
                    <div>
                      <label className="block text-sm font-medium text-neutral-700 dark:text-neutral-300 mb-1">
                        Description
                      </label>
                      <input
                        type="text"
                        value={form.description}
                        onChange={(e) => setForm({ ...form, description: e.target.value })}
                        placeholder="A short description of what this connector does"
                        className="w-full px-3 py-2 rounded-lg border border-neutral-200 dark:border-neutral-700 bg-white dark:bg-neutral-900 text-sm text-neutral-900 dark:text-neutral-100 focus:outline-none focus:ring-2 focus:ring-primary-500/50"
                      />
                    </div>

                    {/* Type-specific credential fields */}
                    {credFields.length > 0 && (
                      <div className="space-y-3 pt-3 border-t border-neutral-200 dark:border-neutral-700">
                        <p className="text-xs font-medium text-neutral-500 dark:text-neutral-400 uppercase tracking-wider">
                          {selectedType?.name} Configuration
                        </p>
                        {credFields.map((field) => (
                          <div key={field.name}>
                            {field.type !== "boolean" && (
                              <label className="block text-sm font-medium text-neutral-700 dark:text-neutral-300 mb-1">
                                {field.label}
                                {field.required && <span className="text-red-500 ml-0.5">*</span>}
                              </label>
                            )}
                            {renderCredentialField(field)}
                          </div>
                        ))}

                        {canTest && (
                          <div className="flex flex-wrap items-center gap-3 pt-1">
                            <button
                              type="button"
                              onClick={handleTestConnection}
                              disabled={testing}
                              className="flex items-center gap-2 px-3.5 py-2 rounded-lg text-xs font-medium border border-neutral-200 dark:border-neutral-700 bg-neutral-50 dark:bg-neutral-800 text-neutral-700 dark:text-neutral-200 hover:bg-neutral-100 dark:hover:bg-neutral-700 disabled:opacity-50 transition-colors"
                            >
                              {testing ? (
                                <Loader2 className="w-3.5 h-3.5 animate-spin" />
                              ) : (
                                <Plug className="w-3.5 h-3.5" />
                              )}
                              {testing ? "Testing & Discovering..." : "Test Connection"}
                            </button>
                            {testResult && (
                              <span
                                className={cn(
                                  "flex items-center gap-1.5 text-xs font-medium",
                                  testResult.success
                                    ? "text-emerald-600 dark:text-emerald-400"
                                    : "text-red-600 dark:text-red-400"
                                )}
                              >
                                {testResult.success ? (
                                  <Check className="w-3.5 h-3.5" />
                                ) : (
                                  <AlertCircle className="w-3.5 h-3.5" />
                                )}
                                {testResult.message}
                              </span>
                            )}
                          </div>
                        )}
                      </div>
                    )}

                    {/* HTTP Methods Governance Panel (API Endpoint / OpenAPI) */}
                    {showMethodsPanel && (
                      <div className="space-y-3 pt-3 border-t border-neutral-200 dark:border-neutral-700">
                        <div className="flex flex-wrap items-center justify-between gap-2">
                          <div>
                            <p className="text-xs font-semibold text-neutral-800 dark:text-neutral-200 flex items-center gap-1.5">
                              <ShieldCheck className="w-4 h-4 text-primary-500" />
                              Allowed HTTP Methods for Model Usage
                            </p>
                            <p className="text-[11px] text-neutral-500 dark:text-neutral-400">
                              Control which HTTP methods the AI model is permitted to invoke on this endpoint
                            </p>
                          </div>
                          <div className="flex items-center gap-1.5">
                            <button
                              type="button"
                              onClick={() => applyMethodPreset("readonly")}
                              className="px-2.5 py-1 rounded-md text-[11px] font-medium border border-neutral-200 dark:border-neutral-700 hover:bg-neutral-100 dark:hover:bg-neutral-800 text-neutral-700 dark:text-neutral-300"
                            >
                              Read-Only
                            </button>
                            <button
                              type="button"
                              onClick={() => applyMethodPreset("allow_all")}
                              className="px-2.5 py-1 rounded-md text-[11px] font-medium border border-emerald-200 dark:border-emerald-700/60 bg-emerald-50/50 dark:bg-emerald-500/10 text-emerald-700 dark:text-emerald-300"
                            >
                              Allow All
                            </button>
                            <button
                              type="button"
                              onClick={() => applyMethodPreset("block_all")}
                              className="px-2.5 py-1 rounded-md text-[11px] font-medium border border-red-200 dark:border-red-700/60 bg-red-50/50 dark:bg-red-500/10 text-red-700 dark:text-red-300"
                            >
                              Block All
                            </button>
                          </div>
                        </div>
                        <div className="grid grid-cols-1 sm:grid-cols-2 gap-2">
                          {activeMethods.map((m) => {
                            const upper = m.method.toUpperCase();
                            const isBlocked = blockedMethodsSet.has(upper);
                            return (
                              <div
                                key={upper}
                                className={cn(
                                  "flex items-center justify-between gap-2 px-3 py-2 rounded-lg border transition-colors",
                                  isBlocked
                                    ? "border-red-200/70 dark:border-red-500/30 bg-red-50/40 dark:bg-red-500/5"
                                    : "border-neutral-200 dark:border-neutral-700/80 bg-neutral-50/50 dark:bg-neutral-800/40"
                                )}
                              >
                                <div className="min-w-0">
                                  <div className="flex items-center gap-1.5">
                                    <span className="font-mono text-xs font-bold text-neutral-900 dark:text-neutral-100">
                                      {upper}
                                    </span>
                                    <span
                                      className={cn(
                                        "px-1.5 py-0.2 rounded text-[10px] font-medium capitalize",
                                        m.risk === "destructive"
                                          ? "bg-red-500/15 text-red-700 dark:text-red-300"
                                          : m.risk === "write"
                                          ? "bg-amber-500/15 text-amber-700 dark:text-amber-300"
                                          : "bg-sky-500/15 text-sky-700 dark:text-sky-300"
                                      )}
                                    >
                                      {m.risk || "read"}
                                    </span>
                                    {m.detected && (
                                      <span className="px-1.5 py-0.2 rounded text-[10px] font-medium bg-emerald-500/15 text-emerald-700 dark:text-emerald-300">
                                        Supported
                                      </span>
                                    )}
                                  </div>
                                  {m.description && (
                                    <p className="text-[11px] text-neutral-500 dark:text-neutral-400 truncate mt-0.5">
                                      {m.description}
                                    </p>
                                  )}
                                </div>
                                <button
                                  type="button"
                                  onClick={() => toggleMethodAllowed(upper)}
                                  className={cn(
                                    "shrink-0 px-2.5 py-1 rounded-full text-[11px] font-semibold transition-colors",
                                    isBlocked
                                      ? "bg-red-500/15 text-red-700 dark:text-red-300 hover:bg-red-500/25"
                                      : "bg-emerald-500/15 text-emerald-700 dark:text-emerald-300 hover:bg-emerald-500/25"
                                  )}
                                >
                                  {isBlocked ? "Blocked" : "Allowed"}
                                </button>
                              </div>
                            );
                          })}
                        </div>
                      </div>
                    )}

                    {/* Discovered Tools / Skills / Operations Governance Panel */}
                    {showToolsPanel && (
                      <div className="space-y-3 pt-3 border-t border-neutral-200 dark:border-neutral-700">
                        <div className="flex flex-wrap items-center justify-between gap-2">
                          <div>
                            <p className="text-xs font-semibold text-neutral-800 dark:text-neutral-200 flex items-center gap-1.5">
                              <ShieldCheck className="w-4 h-4 text-primary-500" />
                              Discovered Capabilities ({discoveredTools.length})
                            </p>
                            <p className="text-[11px] text-neutral-500 dark:text-neutral-400">
                              {allowedToolsCount} Allowed &middot; {blockedToolsCount} Blocked for model usage
                            </p>
                          </div>
                          <div className="flex items-center gap-1.5">
                            <button
                              type="button"
                              onClick={() => setAllToolsPolicy(true)}
                              className="px-2.5 py-1 rounded-md text-[11px] font-medium border border-emerald-200 dark:border-emerald-700/60 bg-emerald-50/50 dark:bg-emerald-500/10 text-emerald-700 dark:text-emerald-300"
                            >
                              Allow All
                            </button>
                            <button
                              type="button"
                              onClick={() => setAllToolsPolicy(false)}
                              className="px-2.5 py-1 rounded-md text-[11px] font-medium border border-red-200 dark:border-red-700/60 bg-red-50/50 dark:bg-red-500/10 text-red-700 dark:text-red-300"
                            >
                              Block All
                            </button>
                          </div>
                        </div>

                        {discoveredTools.length > 5 && (
                          <div className="relative">
                            <Search className="absolute left-3 top-1/2 -translate-y-1/2 w-3.5 h-3.5 text-neutral-400" />
                            <input
                              type="text"
                              value={toolFilter}
                              onChange={(e) => setToolFilter(e.target.value)}
                              placeholder="Filter discovered tools..."
                              className="w-full pl-8 pr-3 py-1.5 rounded-lg border border-neutral-200 dark:border-neutral-700 bg-neutral-50 dark:bg-neutral-800 text-xs text-neutral-900 dark:text-neutral-100 placeholder-neutral-400 focus:outline-none focus:ring-2 focus:ring-primary-500/40"
                            />
                          </div>
                        )}

                        <div className="max-h-64 overflow-y-auto space-y-1.5 pr-1">
                          {filteredDiscoveredTools.map((tool) => {
                            const isBlocked = blockedToolsSet.has(tool.name);
                            return (
                              <div
                                key={tool.name}
                                className={cn(
                                  "flex items-center justify-between gap-3 px-3 py-2 rounded-lg border transition-colors",
                                  isBlocked
                                    ? "border-red-200/70 dark:border-red-500/30 bg-red-50/40 dark:bg-red-500/5"
                                    : "border-neutral-200 dark:border-neutral-700/80 bg-neutral-50/50 dark:bg-neutral-800/40"
                                )}
                              >
                                <div className="min-w-0 flex-1">
                                  <div className="flex items-center gap-1.5">
                                    <span className="font-mono text-xs font-semibold text-neutral-900 dark:text-neutral-100 truncate">
                                      {tool.display_name || tool.name}
                                    </span>
                                    {tool.operation_type && (
                                      <span className="px-1.5 py-0.2 rounded text-[10px] font-medium bg-indigo-500/10 text-indigo-700 dark:text-indigo-300">
                                        {tool.operation_type}
                                      </span>
                                    )}
                                    {tool.risk && (
                                      <span
                                        className={cn(
                                          "px-1.5 py-0.2 rounded text-[10px] font-medium capitalize",
                                          tool.risk === "destructive"
                                            ? "bg-red-500/15 text-red-700 dark:text-red-300"
                                            : tool.risk === "write"
                                            ? "bg-amber-500/15 text-amber-700 dark:text-amber-300"
                                            : "bg-sky-500/15 text-sky-700 dark:text-sky-300"
                                        )}
                                      >
                                        {tool.risk}
                                      </span>
                                    )}
                                  </div>
                                  {tool.description && (
                                    <p className="text-[11px] text-neutral-500 dark:text-neutral-400 line-clamp-1 mt-0.5">
                                      {tool.description}
                                    </p>
                                  )}
                                </div>
                                <button
                                  type="button"
                                  onClick={() => toggleToolAllowed(tool.name)}
                                  className={cn(
                                    "shrink-0 px-2.5 py-1 rounded-full text-[11px] font-semibold transition-colors",
                                    isBlocked
                                      ? "bg-red-500/15 text-red-700 dark:text-red-300 hover:bg-red-500/25"
                                      : "bg-emerald-500/15 text-emerald-700 dark:text-emerald-300 hover:bg-emerald-500/25"
                                  )}
                                >
                                  {isBlocked ? "Blocked" : "Allowed"}
                                </button>
                              </div>
                            );
                          })}
                        </div>
                      </div>
                    )}

                    {/* System prompt */}
                    <div>
                      <label className="block text-sm font-medium text-neutral-700 dark:text-neutral-300 mb-1">
                        System Prompt
                      </label>
                      <textarea
                        value={form.system_prompt}
                        onChange={(e) => setForm({ ...form, system_prompt: e.target.value })}
                        rows={4}
                        placeholder="Optional instructions that define how this connector behaves..."
                        className="w-full px-3 py-2 rounded-lg border border-neutral-200 dark:border-neutral-700 bg-white dark:bg-neutral-900 text-sm text-neutral-900 dark:text-neutral-100 font-mono focus:outline-none focus:ring-2 focus:ring-primary-500/50 resize-none"
                      />
                    </div>

                    {saveError && (
                      <div className="flex items-center gap-2 px-3 py-2 rounded-lg border border-red-200 dark:border-red-500/30 bg-red-50/70 dark:bg-red-500/10 text-xs text-red-700 dark:text-red-300">
                        <AlertCircle className="w-4 h-4 shrink-0" />
                        <span>{saveError}</span>
                      </div>
                    )}
                  </div>
                )}
              </div>

              {/* Footer */}
              <div className="flex items-center justify-between px-6 py-4 border-t border-neutral-200 dark:border-neutral-800 shrink-0">
                <div>
                  {wizardStep === 2 && !isEdit && (
                    <button
                      type="button"
                      onClick={() => setWizardStep(1)}
                      className="flex items-center gap-2 px-4 py-2 rounded-lg text-sm font-medium text-neutral-700 dark:text-neutral-300 hover:bg-neutral-100 dark:hover:bg-neutral-800 transition-colors"
                    >
                      <ArrowLeft className="w-4 h-4" />
                      Back
                    </button>
                  )}
                </div>
                <div className="flex items-center gap-2">
                  <button
                    onClick={() => {
                      editSeqRef.current += 1;
                      setWizardOpen(false);
                    }}
                    className="px-4 py-2 rounded-lg text-sm font-medium bg-neutral-100 dark:bg-neutral-700 text-neutral-700 dark:text-neutral-300 hover:bg-neutral-200 dark:hover:bg-neutral-600 transition-colors"
                  >
                    Cancel
                  </button>
                  {wizardStep === 1 && (
                    <button
                      onClick={() => setWizardStep(2)}
                      className="flex items-center gap-2 px-5 py-2 rounded-lg bg-primary-500 text-on-primary hover:bg-primary-600 transition-colors text-sm font-medium"
                    >
                      Next <ArrowRight className="w-4 h-4" />
                    </button>
                  )}
                  {wizardStep === 2 && (
                    <button
                      onClick={handleSave}
                      disabled={!form.name.trim() || saving || loadingEditCreds || credLoadFailed}
                      className="flex items-center gap-2 px-5 py-2 rounded-lg bg-primary-500 text-on-primary hover:bg-primary-600 disabled:opacity-50 disabled:cursor-not-allowed transition-colors text-sm font-medium"
                    >
                      {saving || loadingEditCreds ? (
                        <Loader2 className="w-4 h-4 animate-spin" />
                      ) : (
                        <Check className="w-4 h-4" />
                      )}
                      {loadingEditCreds
                        ? "Loading..."
                        : saving
                        ? "Saving..."
                        : isEdit
                        ? "Update"
                        : "Create"}
                    </button>
                  )}
                </div>
              </div>
            </div>
          </div>
        );
      })()}
    </div>
  );
}
