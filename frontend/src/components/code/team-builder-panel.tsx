import { useMemo, useRef, useState } from "react";
import { open as openDialog } from "@tauri-apps/plugin-dialog";
import {
  Bot,
  Cpu,
  FolderOpen,
  GitBranch,
  Layers,
  Loader2,
  Lock,
  Play,
  Plus,
  Sparkles,
  Trash2,
} from "lucide-react";
import {
  Badge,
  Button,
  Input,
  M3Card,
  Select,
  Textarea,
  type BadgeVariant,
} from "@/components/ui";
import { Switch } from "@/components/ui/switch";
import type {
  CodeTaskCreateInput,
  CodingModelInfo,
  CodingPreset,
  CodingTeamConfig,
  OrchestrationMode,
  SubAgentRole,
  SubAgentRoleConfig,
} from "@/lib/api/code-client";

interface TeamBuilderPanelProps {
  models: CodingModelInfo[];
  presets: CodingPreset[];
  disabled?: boolean;
  creating: boolean;
  onCreateTask: (input: CodeTaskCreateInput) => Promise<void>;
}

const ROLE_LABELS: Record<SubAgentRole, string> = {
  coder: "Coder",
  tester: "Tester",
  reviewer: "Reviewer",
  researcher: "Researcher",
};

const ROLE_DEFAULTS: Record<SubAgentRole, Omit<SubAgentRoleConfig, "id" | "model_id">> = {
  coder: {
    name: "Coder",
    role: "coder",
    description: "Implements requested code changes cleanly and safely.",
    system_prompt: "Implement the requested changes and keep edits minimal and tested.",
    allow_edit: true,
    allow_shell: true,
  },
  tester: {
    name: "Tester",
    role: "tester",
    description: "Runs tests and verifies behavior.",
    system_prompt: "Write and run unit or integration tests to validate the changes.",
    allow_edit: true,
    allow_shell: true,
  },
  reviewer: {
    name: "Reviewer",
    role: "reviewer",
    description: "Read-only code review for correctness, edge cases, and security.",
    system_prompt: "Inspect diffs and report issues without modifying files.",
    allow_edit: false,
    allow_shell: false,
  },
  researcher: {
    name: "Researcher",
    role: "researcher",
    description: "Read-only codebase exploration and architecture mapping.",
    system_prompt: "Explore files and summarize relevant symbols and patterns.",
    allow_edit: false,
    allow_shell: false,
  },
};

function isReadOnlyRole(role: SubAgentRole): boolean {
  return role === "reviewer" || role === "researcher";
}

function getReadinessInfo(model?: CodingModelInfo): {
  variant: BadgeVariant;
  label: string;
  detail: string;
} {
  if (!model) {
    return { variant: "default", label: "Unknown", detail: "Select a model" };
  }
  const tier = model.readiness?.tier;
  let variant: BadgeVariant = "default";
  let label = model.readiness?.label || "Ready";

  if (tier === "optimal" || tier === "ready") {
    variant = "success";
    label = model.readiness?.label || "Ready";
  } else if (tier === "caution" || tier === "warning") {
    variant = "warning";
    label = model.readiness?.label || "Warning";
  } else if (tier === "not_recommended" || tier === "blocked") {
    variant = "error";
    label = model.readiness?.label || "Blocked";
  } else if (!model.supports_tools) {
    variant = "warning";
    label = "No Tool Support";
  } else {
    variant = "success";
    label = "Ready";
  }

  const parts: string[] = [];
  if (model.context_window) {
    parts.push(`${Math.round(model.context_window / 1024)}k ctx`);
  }
  parts.push(model.supports_tools ? "Tools OK" : "No Tools");
  if (model.is_cloud) {
    parts.push("Cloud");
  } else if (model.parameter_size) {
    parts.push(`Local ${model.parameter_size}`);
  } else {
    parts.push("Local");
  }

  const fitStatus =
    typeof model.fit?.status === "string"
      ? model.fit.status
      : typeof model.fit?.label === "string"
        ? model.fit.label
        : null;
  if (fitStatus) {
    parts.push(`Fit: ${fitStatus}`);
  }

  return { variant, label, detail: parts.join(" · ") };
}

export function TeamBuilderPanel({
  models,
  presets,
  disabled = false,
  creating,
  onCreateTask,
}: TeamBuilderPanelProps) {
  const [title, setTitle] = useState("");
  const [prompt, setPrompt] = useState("");
  const [workspaceRoot, setWorkspaceRoot] = useState("");
  const [baseBranch, setBaseBranch] = useState("");
  const [selectedPresetId, setSelectedPresetId] = useState<string>("");
  const [formError, setFormError] = useState<string | null>(null);
  const workspaceInputRef = useRef<HTMLInputElement | null>(null);

  const defaultModelId = models[0]?.id ?? "";

  const [team, setTeam] = useState<CodingTeamConfig>(() => ({
    orchestrator_model_id: defaultModelId,
    orchestration_mode: "delegated",
    sub_agents: [
      {
        id: "coder-1",
        ...ROLE_DEFAULTS.coder,
        model_id: defaultModelId,
      },
    ],
    auto_approve_plan: false,
    run_reviewer_pass: true,
  }));

  const effectiveOrchestratorId = team.orchestrator_model_id || defaultModelId;

  const modelOptions = useMemo(() => {
    if (models.length === 0) {
      return [{ value: "", label: "No models configured" }];
    }
    return models.map((m) => ({
      value: m.id,
      label: `${m.name || m.id}${m.is_cloud ? " (Cloud)" : " (Local)"}`,
    }));
  }, [models]);

  const modelMap = useMemo(() => {
    const map = new Map<string, CodingModelInfo>();
    for (const m of models) {
      map.set(m.id, m);
    }
    return map;
  }, [models]);

  const handleBrowseWorkspace = async () => {
    if ("__TAURI_INTERNALS__" in window) {
      try {
        const picked = await openDialog({ directory: true, multiple: false });
        if (picked) {
          const path = Array.isArray(picked) ? picked[0] ?? "" : picked;
          if (path) setWorkspaceRoot(path);
        }
        return;
      } catch {
        // Fall through to input focus if dialog plugin fails
      }
    }
    workspaceInputRef.current?.focus();
  };

  const applyPreset = (preset: CodingPreset) => {
    setSelectedPresetId(preset.id);
    setTeam({
      ...preset.team,
      orchestrator_model_id: preset.team.orchestrator_model_id || defaultModelId,
      sub_agents: preset.team.sub_agents.map((sa) => ({
        ...sa,
        model_id: sa.model_id || defaultModelId,
        allow_edit: isReadOnlyRole(sa.role) ? false : sa.allow_edit,
        allow_shell: isReadOnlyRole(sa.role) ? false : sa.allow_shell,
      })),
    });
  };

  const addSubAgent = (role: SubAgentRole) => {
    const nextIndex = team.sub_agents.length + 1;
    const base = ROLE_DEFAULTS[role];
    setTeam((prev) => ({
      ...prev,
      sub_agents: [
        ...prev.sub_agents,
        {
          id: `${role}-${Date.now()}-${nextIndex}`,
          ...base,
          model_id: effectiveOrchestratorId,
        },
      ],
    }));
  };

  const updateSubAgent = (id: string, patch: Partial<SubAgentRoleConfig>) => {
    setTeam((prev) => ({
      ...prev,
      sub_agents: prev.sub_agents.map((sa) => {
        if (sa.id !== id) return sa;
        const nextRole = patch.role ?? sa.role;
        const locked = isReadOnlyRole(nextRole);
        return {
          ...sa,
          ...patch,
          allow_edit: locked ? false : patch.allow_edit ?? sa.allow_edit,
          allow_shell: locked ? false : patch.allow_shell ?? sa.allow_shell,
        };
      }),
    }));
  };

  const removeSubAgent = (id: string) => {
    setTeam((prev) => ({
      ...prev,
      sub_agents: prev.sub_agents.filter((sa) => sa.id !== id),
    }));
  };

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    setFormError(null);

    if (!title.trim()) {
      setFormError("Task title is required.");
      return;
    }
    if (!prompt.trim()) {
      setFormError("Task prompt is required.");
      return;
    }
    if (!workspaceRoot.trim()) {
      setFormError("Workspace folder path is required.");
      return;
    }

    try {
      await onCreateTask({
        title: title.trim(),
        prompt: prompt.trim(),
        workspace_root: workspaceRoot.trim(),
        base_branch: baseBranch.trim() || null,
        team: {
          ...team,
          orchestrator_model_id: effectiveOrchestratorId,
          sub_agents: team.sub_agents.map((sa) => ({
            ...sa,
            model_id: sa.model_id || effectiveOrchestratorId,
          })),
        },
      });
    } catch (err) {
      setFormError(
        err instanceof Error ? err.message : "Failed to create coding task."
      );
    }
  };

  const orchestratorModel = modelMap.get(effectiveOrchestratorId);
  const orchestratorReadiness = getReadinessInfo(orchestratorModel);

  return (
    <form onSubmit={(e) => void handleSubmit(e)} className="space-y-5">
      {formError && (
        <div className="text-xs text-red-700 dark:text-red-300 bg-red-50 dark:bg-red-500/10 border border-red-200 dark:border-red-500/30 rounded-xl px-3.5 py-2.5">
          {formError}
        </div>
      )}

      {/* Task Details */}
      <M3Card className="p-5 space-y-4">
        <div className="flex items-center justify-between gap-2">
          <div>
            <h2 className="text-base font-semibold text-neutral-900 dark:text-white">
              New Coding Task
            </h2>
            <p className="text-xs text-neutral-500 dark:text-neutral-400">
              Runs in an isolated Git worktree so your main branch stays untouched until you
              apply changes.
            </p>
          </div>
        </div>

        <Input
          label="Task Title"
          placeholder="e.g., Add rate limiting middleware to API routes"
          value={title}
          onChange={(e) => setTitle(e.target.value)}
        />

        <Textarea
          label="Task Prompt"
          rows={4}
          placeholder="Describe what to build, refactor, or fix, including test expectations..."
          value={prompt}
          onChange={(e) => setPrompt(e.target.value)}
        />

        <div className="grid grid-cols-1 lg:grid-cols-3 gap-3 items-end">
          <div className="lg:col-span-2">
            <label className="block text-sm font-medium text-neutral-700 dark:text-neutral-300 mb-1.5">
              Workspace Folder
            </label>
            <div className="flex gap-2">
              <input
                ref={workspaceInputRef}
                type="text"
                placeholder="/Users/you/Projects/my-repo"
                value={workspaceRoot}
                onChange={(e) => setWorkspaceRoot(e.target.value)}
                className="flex-1 px-4 py-2.5 rounded-xl text-sm bg-neutral-50 dark:bg-neutral-800 border border-neutral-200 dark:border-neutral-700 text-neutral-900 dark:text-white placeholder:text-neutral-400 dark:placeholder:text-neutral-500 focus:outline-none focus:ring-2 focus:ring-primary-500/40 focus:border-primary-500 transition-all"
              />
              <Button
                type="button"
                variant="secondary"
                onClick={() => void handleBrowseWorkspace()}
              >
                <FolderOpen className="w-4 h-4" />
                Browse
              </Button>
            </div>
          </div>

          <Input
            label="Base Branch (optional)"
            placeholder="main"
            value={baseBranch}
            onChange={(e) => setBaseBranch(e.target.value)}
          />
        </div>
      </M3Card>

      {/* Presets & Orchestration Mode */}
      <M3Card className="p-5 space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-2">
            <Sparkles className="w-4 h-4 text-neutral-600 dark:text-neutral-300" />
            <h3 className="text-sm font-semibold text-neutral-900 dark:text-white">
              Team Preset &amp; Orchestration
            </h3>
          </div>
          {presets.length > 0 && (
            <div className="flex flex-wrap gap-1.5">
              {presets.map((preset) => {
                const active = selectedPresetId === preset.id;
                return (
                  <button
                    key={preset.id}
                    type="button"
                    onClick={() => applyPreset(preset)}
                    title={preset.description}
                    className={
                      active
                        ? "px-3 py-1 rounded-full text-xs font-medium bg-primary-500 text-on-primary transition-colors"
                        : "px-3 py-1 rounded-full text-xs font-medium bg-neutral-100 dark:bg-neutral-800 text-neutral-700 dark:text-neutral-300 hover:bg-neutral-200 dark:hover:bg-neutral-700 transition-colors"
                    }
                  >
                    {preset.name}
                  </button>
                );
              })}
            </div>
          )}
        </div>

        {/* Mode toggle: Delegated vs Step-by-Step Plan */}
        <div className="space-y-1.5">
          <label className="block text-sm font-medium text-neutral-700 dark:text-neutral-300">
            Execution Mode
          </label>
          <div className="grid grid-cols-1 sm:grid-cols-2 gap-2.5">
            {(
              [
                {
                  id: "delegated" as OrchestrationMode,
                  label: "Delegated",
                  desc: "Orchestrator dynamically dispatches subtasks to your roster.",
                },
                {
                  id: "decomposed" as OrchestrationMode,
                  label: "Step-by-Step Plan",
                  desc: "Generates an editable plan for your approval before running.",
                },
              ] as const
            ).map((opt) => {
              const active = team.orchestration_mode === opt.id;
              return (
                <button
                  key={opt.id}
                  type="button"
                  onClick={() =>
                    setTeam((prev) => ({ ...prev, orchestration_mode: opt.id }))
                  }
                  className={
                    active
                      ? "text-left p-3.5 rounded-xl border border-primary-500 bg-primary-500 text-on-primary transition-all"
                      : "text-left p-3.5 rounded-xl border border-neutral-200 dark:border-neutral-700 bg-neutral-50/70 dark:bg-neutral-800/50 text-neutral-800 dark:text-neutral-200 hover:border-neutral-300 dark:hover:border-neutral-600 transition-all"
                  }
                >
                  <div className="flex items-center gap-2 text-sm font-semibold">
                    <Layers className="w-4 h-4 shrink-0" />
                    <span>{opt.label}</span>
                  </div>
                  <p
                    className={
                      active
                        ? "text-xs opacity-90 mt-1"
                        : "text-xs text-neutral-500 dark:text-neutral-400 mt-1"
                    }
                  >
                    {opt.desc}
                  </p>
                </button>
              );
            })}
          </div>
        </div>

        {/* Orchestrator Model + Readiness */}
        <div className="grid grid-cols-1 md:grid-cols-2 gap-4 items-start pt-1">
          <div className="space-y-1.5">
            <Select
              label="Orchestrator Model"
              value={effectiveOrchestratorId}
              onChange={(e) =>
                setTeam((prev) => ({
                  ...prev,
                  orchestrator_model_id: e.target.value,
                }))
              }
              options={modelOptions}
            />
            {orchestratorModel && (
              <div className="flex flex-wrap items-center gap-2 pt-1">
                <Badge variant={orchestratorReadiness.variant} dot>
                  {orchestratorReadiness.label}
                </Badge>
                <span className="text-[11px] text-neutral-500 dark:text-neutral-400">
                  {orchestratorReadiness.detail}
                </span>
              </div>
            )}
          </div>

          <div className="space-y-3 pt-1">
            <div className="flex items-center justify-between gap-3">
              <div>
                <p className="text-sm font-medium text-neutral-900 dark:text-white">
                  Auto-approve Plan
                </p>
                <p className="text-xs text-neutral-500 dark:text-neutral-400">
                  Skip manual plan review and start executing immediately.
                </p>
              </div>
              <Switch
                checked={team.auto_approve_plan}
                onChange={(checked) =>
                  setTeam((prev) => ({ ...prev, auto_approve_plan: checked }))
                }
                label="Auto-approve Plan"
              />
            </div>

            <div className="flex items-center justify-between gap-3">
              <div>
                <p className="text-sm font-medium text-neutral-900 dark:text-white">
                  Run Reviewer Pass
                </p>
                <p className="text-xs text-neutral-500 dark:text-neutral-400">
                  Automatically summarize and audit the diff before applying.
                </p>
              </div>
              <Switch
                checked={team.run_reviewer_pass}
                onChange={(checked) =>
                  setTeam((prev) => ({ ...prev, run_reviewer_pass: checked }))
                }
                label="Run Reviewer Pass"
              />
            </div>
          </div>
        </div>
      </M3Card>

      {/* Sub-Agents Roster */}
      <M3Card className="p-5 space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-2">
            <Bot className="w-4 h-4 text-neutral-600 dark:text-neutral-300" />
            <div>
              <h3 className="text-sm font-semibold text-neutral-900 dark:text-white">
                Sub-Agents Roster
              </h3>
              <p className="text-xs text-neutral-500 dark:text-neutral-400">
                Assign models and tool permissions per specialist role.
              </p>
            </div>
          </div>

          <div className="flex flex-wrap gap-1.5">
            {(["coder", "tester", "reviewer", "researcher"] as SubAgentRole[]).map(
              (role) => (
                <Button
                  key={role}
                  type="button"
                  variant="secondary"
                  size="sm"
                  onClick={() => addSubAgent(role)}
                >
                  <Plus className="w-3.5 h-3.5" />
                  {ROLE_LABELS[role]}
                </Button>
              )
            )}
          </div>
        </div>

        {team.sub_agents.length === 0 ? (
          <div className="text-xs text-neutral-500 dark:text-neutral-400 border border-dashed border-neutral-200 dark:border-neutral-700 rounded-xl p-4 text-center">
            No sub-agents in roster. Add a Coder, Tester, Reviewer, or Researcher above.
          </div>
        ) : (
          <div className="space-y-3">
            {team.sub_agents.map((sa) => {
              const readOnly = isReadOnlyRole(sa.role);
              const saModel = modelMap.get(sa.model_id || effectiveOrchestratorId);
              const readiness = getReadinessInfo(saModel);

              return (
                <div
                  key={sa.id}
                  className="p-3.5 rounded-xl border border-neutral-200 dark:border-neutral-800 bg-neutral-50/60 dark:bg-neutral-900/50 space-y-3"
                >
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div className="flex items-center gap-2 flex-wrap">
                      <Badge variant="default">{ROLE_LABELS[sa.role]}</Badge>
                      {readOnly && (
                        <Badge variant="info">
                          <Lock className="w-3 h-3" />
                          Read-Only
                        </Badge>
                      )}
                      <Badge variant={readiness.variant} dot>
                        {readiness.label}
                      </Badge>
                      <span className="text-[11px] text-neutral-500 dark:text-neutral-400">
                        {readiness.detail}
                      </span>
                    </div>

                    <button
                      type="button"
                      onClick={() => removeSubAgent(sa.id)}
                      className="p-1.5 rounded-lg text-neutral-400 hover:text-red-600 dark:hover:text-red-400 hover:bg-neutral-100 dark:hover:bg-neutral-800 transition-colors"
                      title="Remove sub-agent"
                    >
                      <Trash2 className="w-4 h-4" />
                    </button>
                  </div>

                  <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
                    <Input
                      label="Agent Name"
                      value={sa.name}
                      onChange={(e) =>
                        updateSubAgent(sa.id, { name: e.target.value })
                      }
                    />
                    <Select
                      label="Assigned Model"
                      value={sa.model_id || effectiveOrchestratorId}
                      onChange={(e) =>
                        updateSubAgent(sa.id, { model_id: e.target.value })
                      }
                      options={modelOptions}
                    />
                  </div>

                  <div className="flex flex-wrap items-center gap-6 pt-1">
                    <div className="flex items-center gap-2.5">
                      <Switch
                        size="sm"
                        checked={readOnly ? false : sa.allow_edit}
                        disabled={readOnly}
                        onChange={(checked) =>
                          updateSubAgent(sa.id, { allow_edit: checked })
                        }
                        label={`Allow file edits for ${sa.name}`}
                      />
                      <span className="text-xs text-neutral-700 dark:text-neutral-300">
                        Allow File Edits
                      </span>
                    </div>

                    <div className="flex items-center gap-2.5">
                      <Switch
                        size="sm"
                        checked={readOnly ? false : sa.allow_shell}
                        disabled={readOnly}
                        onChange={(checked) =>
                          updateSubAgent(sa.id, { allow_shell: checked })
                        }
                        label={`Allow shell commands for ${sa.name}`}
                      />
                      <span className="text-xs text-neutral-700 dark:text-neutral-300">
                        Allow Shell Commands
                      </span>
                    </div>

                    {readOnly && (
                      <span className="text-[11px] text-neutral-500 dark:text-neutral-400">
                        {ROLE_LABELS[sa.role]} agents are locked read-only.
                      </span>
                    )}
                  </div>
                </div>
              );
            })}
          </div>
        )}
      </M3Card>

      {/* Submit */}
      <div className="flex items-center justify-between gap-3">
        <div className="flex items-center gap-2 text-xs text-neutral-500 dark:text-neutral-400">
          <GitBranch className="w-3.5 h-3.5" />
          <span>Isolated worktree execution</span>
          <span>·</span>
          <Cpu className="w-3.5 h-3.5" />
          <span>{team.sub_agents.length} sub-agents</span>
        </div>

        <Button
          type="submit"
          variant="primary"
          disabled={disabled || creating}
        >
          {creating ? (
            <Loader2 className="w-4 h-4 animate-spin" />
          ) : (
            <Play className="w-4 h-4" />
          )}
          {creating ? "Starting Task…" : "Launch Coding Task"}
        </Button>
      </div>
    </form>
  );
}
