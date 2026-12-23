import { useState, useRef, useEffect } from "react";
import { cn } from "@/lib/utils";
import {
  Sun,
  Moon,
  Pencil,
  History,
  Brain,
  FolderKanban,
  FolderPlus,
  Tag,
  Plus,
  X,
  ChevronDown,
  Check,
} from "lucide-react";
import { useTheme } from "@/components/providers/theme-provider";
import { ContextMeter } from "./context-meter";
import type { ChatMessage, ChatProject } from "@/types/chat";
import type { ModelConfig } from "@/lib/api/models-client";

const PROJECT_COLORS = [
  "#6366f1", // indigo
  "#0ea5e9", // sky
  "#10b981", // emerald
  "#f59e0b", // amber
  "#ec4899", // pink
  "#8b5cf6", // violet
];

interface ChatHeaderProps {
  sessionTitle: string;
  onRenameSession: (title: string) => void;
  projects?: ChatProject[];
  currentProjectId?: string | null;
  onChangeProject?: (projectId: string | null) => void;
  onCreateProject?: (opts: {
    name: string;
    color: string;
  }) => Promise<ChatProject | null | boolean | void>;
  currentTags?: string[];
  onUpdateTags?: (tags: string[]) => void;
  messages?: ChatMessage[];
  draftInput?: string;
  selectedModel?: ModelConfig | null;
  sessionsCount?: number;
  historyOpen?: boolean;
  onToggleHistory?: () => void;
  memoryOpen?: boolean;
  onToggleMemory?: () => void;
}

export default function ChatHeader({
  sessionTitle,
  onRenameSession,
  projects = [],
  currentProjectId = null,
  onChangeProject,
  onCreateProject,
  currentTags = [],
  onUpdateTags,
  messages = [],
  draftInput = "",
  selectedModel = null,
  sessionsCount = 0,
  historyOpen = false,
  onToggleHistory,
  memoryOpen = false,
  onToggleMemory,
}: ChatHeaderProps) {
  const { resolvedTheme, setTheme } = useTheme();
  const [isEditing, setIsEditing] = useState(false);
  const [editTitle, setEditTitle] = useState(sessionTitle);
  const [tagPopoverOpen, setTagPopoverOpen] = useState(false);
  const [newTagInput, setNewTagInput] = useState("");
  const [projectPopoverOpen, setProjectPopoverOpen] = useState(false);
  const [showCreateProjectForm, setShowCreateProjectForm] = useState(false);
  const [newProjectName, setNewProjectName] = useState("");
  const [newProjectColor, setNewProjectColor] = useState(PROJECT_COLORS[0]);
  const [creatingProject, setCreatingProject] = useState(false);
  const [projectCreateError, setProjectCreateError] = useState<string | null>(null);
  const inputRef = useRef<HTMLInputElement>(null);
  const tagPopoverRef = useRef<HTMLDivElement>(null);
  const projectPopoverRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    setEditTitle(sessionTitle);
  }, [sessionTitle]);

  useEffect(() => {
    if (isEditing) {
      inputRef.current?.focus();
      inputRef.current?.select();
    }
  }, [isEditing]);

  useEffect(() => {
    if (!tagPopoverOpen) return;
    const onPointerDown = (e: MouseEvent) => {
      if (tagPopoverRef.current && !tagPopoverRef.current.contains(e.target as Node)) {
        setTagPopoverOpen(false);
      }
    };
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") setTagPopoverOpen(false);
    };
    window.addEventListener("mousedown", onPointerDown);
    window.addEventListener("keydown", onKeyDown);
    return () => {
      window.removeEventListener("mousedown", onPointerDown);
      window.removeEventListener("keydown", onKeyDown);
    };
  }, [tagPopoverOpen]);

  useEffect(() => {
    if (!projectPopoverOpen) return;
    const onPointerDown = (e: MouseEvent) => {
      if (projectPopoverRef.current && !projectPopoverRef.current.contains(e.target as Node)) {
        setProjectPopoverOpen(false);
      }
    };
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") setProjectPopoverOpen(false);
    };
    window.addEventListener("mousedown", onPointerDown);
    window.addEventListener("keydown", onKeyDown);
    return () => {
      window.removeEventListener("mousedown", onPointerDown);
      window.removeEventListener("keydown", onKeyDown);
    };
  }, [projectPopoverOpen]);

  const handleSubmitCreateProject = async () => {
    const trimmed = newProjectName.trim();
    if (!trimmed || !onCreateProject || creatingProject) return;
    setCreatingProject(true);
    setProjectCreateError(null);
    try {
      const created = await onCreateProject({ name: trimmed, color: newProjectColor });
      if (created === false || created === null) {
        setProjectCreateError("Failed to create project");
        return;
      }
      if (created && typeof created === "object" && "id" in created && onChangeProject) {
        onChangeProject(created.id);
      }
      setNewProjectName("");
      setNewProjectColor(PROJECT_COLORS[0]);
      setShowCreateProjectForm(false);
      setProjectPopoverOpen(false);
    } finally {
      setCreatingProject(false);
    }
  };

  const handleSaveTitle = () => {
    const trimmed = editTitle.trim();
    if (trimmed && trimmed !== sessionTitle) {
      onRenameSession(trimmed);
    } else {
      setEditTitle(sessionTitle);
    }
    setIsEditing(false);
  };

  const activeProject = projects.find((p) => p.id === currentProjectId) || null;

  const handleAddTag = () => {
    const clean = newTagInput.trim().replace(/^#/, "");
    if (!clean || !onUpdateTags) return;
    if (!currentTags.some((t) => t.toLowerCase() === clean.toLowerCase())) {
      onUpdateTags([...currentTags, clean].slice(0, 10));
    }
    setNewTagInput("");
  };

  const handleRemoveTag = (tagToRemove: string) => {
    if (!onUpdateTags) return;
    onUpdateTags(currentTags.filter((t) => t.toLowerCase() !== tagToRemove.toLowerCase()));
  };

  return (
    <div className="relative z-20 flex items-center justify-between h-12 px-4 border-b border-neutral-200/75 dark:border-neutral-800/90 bg-white/75 dark:bg-neutral-900/75 backdrop-blur-md">
      {/* Left: Chats History Drawer Trigger + Title + Project + Tags */}
      <div className="flex items-center gap-2 min-w-0 flex-shrink">
        {onToggleHistory && (
          <button
            type="button"
            onClick={onToggleHistory}
            className={cn(
              "inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full text-xs font-medium border transition-all shrink-0",
              historyOpen
                ? "bg-primary-500/15 text-primary-700 dark:text-primary-300 border-primary-500/30"
                : "bg-white/80 dark:bg-neutral-800/80 text-neutral-600 dark:text-neutral-300 border-neutral-200/80 dark:border-neutral-700/80 hover:bg-neutral-100 dark:hover:bg-neutral-700"
            )}
            title="Toggle Chat History"
          >
            <History className="w-3.5 h-3.5 text-primary-500" />
            <span>Chats</span>
            {sessionsCount > 0 && (
              <span className="px-1.5 py-0.2 rounded-full text-[10px] font-semibold bg-neutral-200/80 dark:bg-neutral-700 text-neutral-700 dark:text-neutral-200 tabular-nums">
                {sessionsCount}
              </span>
            )}
          </button>
        )}
        {isEditing ? (
          <input
            ref={inputRef}
            value={editTitle}
            onChange={(e) => setEditTitle(e.target.value)}
            onBlur={handleSaveTitle}
            onKeyDown={(e) => {
              if (e.key === "Enter") handleSaveTitle();
              if (e.key === "Escape") {
                setEditTitle(sessionTitle);
                setIsEditing(false);
              }
            }}
            className={cn(
              "px-2 py-0.5 text-sm font-medium rounded border",
              "bg-transparent border-primary-400 text-neutral-900 dark:text-white",
              "focus:outline-none focus:ring-1 focus:ring-primary-400"
            )}
          />
        ) : (
          <button
            onClick={() => setIsEditing(true)}
            className="flex items-center gap-1.5 text-sm font-medium text-neutral-900 dark:text-white hover:text-primary-500 transition-colors group min-w-0"
          >
            <span className="truncate max-w-[180px]">{sessionTitle}</span>
            <Pencil className="w-3 h-3 opacity-0 group-hover:opacity-100 text-neutral-400 transition-opacity shrink-0" />
          </button>
        )}

        {/* Project popover (assign or create project directly from chat) */}
        {onChangeProject && (
          <div ref={projectPopoverRef} className="relative shrink-0">
            <button
              type="button"
              onClick={() => {
                const next = !projectPopoverOpen;
                setTagPopoverOpen(false);
                setProjectCreateError(null);
                if (next && projects.length === 0) {
                  setShowCreateProjectForm(true);
                } else if (!next) {
                  setShowCreateProjectForm(false);
                }
                setProjectPopoverOpen(next);
              }}
              aria-label="Chat Project"
              data-testid="header-project-trigger"
              className={cn(
                "inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full border text-xs transition-all",
                activeProject
                  ? "border-neutral-200/90 dark:border-neutral-700 bg-white/85 dark:bg-neutral-800/85 text-neutral-800 dark:text-neutral-100 hover:border-primary-400"
                  : "border-dashed border-neutral-300 dark:border-neutral-700 bg-white/60 dark:bg-neutral-800/60 text-neutral-600 dark:text-neutral-300 hover:text-primary-600 dark:hover:text-primary-400 hover:border-primary-400"
              )}
              title={activeProject ? `Project: ${activeProject.name}` : "Add this chat to a project"}
            >
              {activeProject ? (
                <>
                  <span
                    className="w-2 h-2 rounded-full shrink-0"
                    style={{ backgroundColor: activeProject.color || "#6366f1" }}
                  />
                  <span className="max-w-[160px] truncate font-medium">
                    {activeProject.name}
                  </span>
                </>
              ) : (
                <>
                  <FolderKanban className="w-3.5 h-3.5 text-neutral-400 shrink-0" />
                  <span>Add to Project</span>
                </>
              )}
              <ChevronDown className="w-3 h-3 text-neutral-400 shrink-0" />
            </button>

            {projectPopoverOpen && (
              <div
                data-testid="header-project-popover"
                className="absolute left-0 top-full mt-1.5 z-30 w-64 p-2.5 rounded-xl shadow-xl border border-neutral-200 dark:border-neutral-700 bg-white dark:bg-neutral-800 space-y-2"
              >
                <div className="flex items-center justify-between">
                  <span className="text-[11px] font-semibold text-neutral-700 dark:text-neutral-200">
                    Chat Project
                  </span>
                  <button
                    type="button"
                    onClick={() => setProjectPopoverOpen(false)}
                    className="text-neutral-400 hover:text-neutral-600 dark:hover:text-neutral-200"
                  >
                    <X className="w-3.5 h-3.5" />
                  </button>
                </div>

                <div className="max-h-48 overflow-y-auto space-y-0.5">
                  <button
                    type="button"
                    onClick={() => {
                      onChangeProject(null);
                      setProjectPopoverOpen(false);
                    }}
                    className={cn(
                      "w-full flex items-center justify-between gap-2 px-2 py-1.5 rounded-lg text-xs transition-colors",
                      !currentProjectId
                        ? "bg-primary-500/10 text-primary-700 dark:text-primary-300 font-medium"
                        : "text-neutral-600 dark:text-neutral-300 hover:bg-neutral-100 dark:hover:bg-neutral-700/60"
                    )}
                  >
                    <span className="truncate">No Project</span>
                    {!currentProjectId && <Check className="w-3.5 h-3.5 shrink-0" />}
                  </button>

                  {projects.map((p) => {
                    const selected = p.id === currentProjectId;
                    return (
                      <button
                        key={p.id}
                        type="button"
                        onClick={() => {
                          onChangeProject(p.id);
                          setProjectPopoverOpen(false);
                        }}
                        className={cn(
                          "w-full flex items-center justify-between gap-2 px-2 py-1.5 rounded-lg text-xs transition-colors",
                          selected
                            ? "bg-primary-500/10 text-primary-700 dark:text-primary-300 font-medium"
                            : "text-neutral-700 dark:text-neutral-200 hover:bg-neutral-100 dark:hover:bg-neutral-700/60"
                        )}
                      >
                        <span className="flex items-center gap-2 min-w-0 flex-1 text-left">
                          <span
                            className="w-2.5 h-2.5 rounded-full shrink-0"
                            style={{ backgroundColor: p.color || "#6366f1" }}
                          />
                          <span className="truncate">{p.name}</span>
                        </span>
                        <span className="flex items-center gap-1.5 shrink-0">
                          {typeof p.session_count === "number" && (
                            <span className="text-[10px] text-neutral-400 tabular-nums">
                              {p.session_count}
                            </span>
                          )}
                          {selected && <Check className="w-3.5 h-3.5 text-primary-500" />}
                        </span>
                      </button>
                    );
                  })}
                </div>

                {onCreateProject && (
                  <div className="pt-2 border-t border-neutral-200 dark:border-neutral-700">
                    {!showCreateProjectForm ? (
                      <button
                        type="button"
                        onClick={() => {
                          setProjectCreateError(null);
                          setShowCreateProjectForm(true);
                        }}
                        className="w-full flex items-center justify-center gap-1.5 px-2.5 py-1.5 rounded-lg text-xs font-medium text-primary-600 dark:text-primary-400 bg-primary-500/10 hover:bg-primary-500/20 transition-colors"
                      >
                        <FolderPlus className="w-3.5 h-3.5" />
                        <span>New Project</span>
                      </button>
                    ) : (
                      <div className="space-y-2">
                        <input
                          type="text"
                          value={newProjectName}
                          onChange={(e) => setNewProjectName(e.target.value)}
                          onKeyDown={(e) => {
                            if (e.key === "Enter") {
                              e.preventDefault();
                              handleSubmitCreateProject();
                            }
                          }}
                          placeholder="Project name (e.g., Qwen Research)"
                          autoFocus
                          className="w-full px-2.5 py-1.5 rounded-lg border border-neutral-200 dark:border-neutral-700 bg-neutral-50 dark:bg-neutral-900 text-xs text-neutral-900 dark:text-neutral-100 focus:outline-none focus:ring-1 focus:ring-primary-400"
                        />
                        <div className="flex items-center gap-1.5">
                          {PROJECT_COLORS.map((color) => (
                            <button
                              key={color}
                              type="button"
                              onClick={() => setNewProjectColor(color)}
                              aria-label={`Project color ${color}`}
                              className={cn(
                                "w-4 h-4 rounded-full transition-transform",
                                newProjectColor === color &&
                                  "ring-2 ring-offset-2 ring-neutral-400 dark:ring-offset-neutral-800 scale-110"
                              )}
                              style={{ backgroundColor: color }}
                            />
                          ))}
                        </div>
                        {projectCreateError && (
                          <p className="text-[11px] text-red-500">{projectCreateError}</p>
                        )}
                        <div className="flex items-center gap-1.5">
                          <button
                            type="button"
                            onClick={handleSubmitCreateProject}
                            disabled={!newProjectName.trim() || creatingProject}
                            className="flex-1 px-2.5 py-1.5 rounded-lg text-xs font-medium bg-primary-500 hover:bg-primary-600 disabled:opacity-50 disabled:cursor-not-allowed text-on-primary transition-colors"
                          >
                            {creatingProject ? "Creating..." : "Create & Assign"}
                          </button>
                          {projects.length > 0 && (
                            <button
                              type="button"
                              onClick={() => {
                                setShowCreateProjectForm(false);
                                setProjectCreateError(null);
                              }}
                              className="px-2 py-1.5 rounded-lg text-xs text-neutral-500 hover:bg-neutral-100 dark:hover:bg-neutral-700"
                            >
                              Cancel
                            </button>
                          )}
                        </div>
                      </div>
                    )}
                  </div>
                )}
              </div>
            )}
          </div>
        )}

        {/* Tags pills + quick add popover */}
        {onUpdateTags && (
          <div ref={tagPopoverRef} className="relative flex items-center gap-1 shrink-0">
            {currentTags.slice(0, 2).map((tag) => (
              <span
                key={tag}
                className="inline-flex items-center gap-1 px-2 py-0.5 rounded-full text-[10px] font-medium bg-primary-500/10 text-primary-700 dark:text-primary-300"
              >
                #{tag}
                <button
                  type="button"
                  onClick={() => handleRemoveTag(tag)}
                  className="hover:text-red-500"
                  title={`Remove #${tag}`}
                >
                  <X className="w-2.5 h-2.5" />
                </button>
              </span>
            ))}
            {currentTags.length > 2 && (
              <span className="text-[10px] text-neutral-400">
                +{currentTags.length - 2}
              </span>
            )}
            <button
              type="button"
              onClick={() => {
                setProjectPopoverOpen(false);
                setTagPopoverOpen((v) => !v);
              }}
              className="inline-flex items-center gap-1 px-2 py-0.5 rounded-full border border-dashed border-neutral-300 dark:border-neutral-700 text-[10px] text-neutral-500 hover:text-primary-500 hover:border-primary-400 transition-colors"
              title="Add or manage tags"
            >
              <Tag className="w-2.5 h-2.5" />
              <span>Tag</span>
            </button>

            {tagPopoverOpen && (
              <div className="absolute left-0 top-full mt-1.5 z-30 w-56 p-2.5 rounded-xl shadow-xl border border-neutral-200 dark:border-neutral-700 bg-white dark:bg-neutral-800 space-y-2">
                <div className="flex items-center justify-between">
                  <span className="text-[11px] font-semibold text-neutral-700 dark:text-neutral-200">
                    Discussion Tags
                  </span>
                  <button
                    type="button"
                    onClick={() => setTagPopoverOpen(false)}
                    className="text-neutral-400 hover:text-neutral-600"
                  >
                    <X className="w-3.5 h-3.5" />
                  </button>
                </div>
                {currentTags.length > 0 && (
                  <div className="flex flex-wrap gap-1">
                    {currentTags.map((tag) => (
                      <span
                        key={tag}
                        className="inline-flex items-center gap-1 px-2 py-0.5 rounded-full text-[10px] font-medium bg-primary-500/10 text-primary-700 dark:text-primary-300"
                      >
                        #{tag}
                        <button
                          type="button"
                          onClick={() => handleRemoveTag(tag)}
                          className="hover:text-red-500"
                        >
                          <X className="w-2.5 h-2.5" />
                        </button>
                      </span>
                    ))}
                  </div>
                )}
                <div className="flex items-center gap-1">
                  <input
                    type="text"
                    value={newTagInput}
                    onChange={(e) => setNewTagInput(e.target.value)}
                    onKeyDown={(e) => {
                      if (e.key === "Enter") {
                        e.preventDefault();
                        handleAddTag();
                      }
                    }}
                    placeholder="e.g., architecture"
                    className="flex-1 min-w-0 px-2 py-1 rounded border border-neutral-200 dark:border-neutral-700 bg-neutral-50 dark:bg-neutral-900 text-xs"
                  />
                  <button
                    type="button"
                    onClick={handleAddTag}
                    className="p-1 rounded bg-primary-500 text-on-primary hover:bg-primary-600"
                    title="Add tag"
                  >
                    <Plus className="w-3.5 h-3.5" />
                  </button>
                </div>
              </div>
            )}
          </div>
        )}
      </div>

      {/* Right: Memory Drawer + Context Meter + Theme toggle */}
      <div className="flex items-center gap-2.5 shrink-0">
        {onToggleMemory && (
          <button
            type="button"
            onClick={onToggleMemory}
            className={cn(
              "inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full text-xs font-medium border transition-all",
              memoryOpen
                ? "bg-primary-500/15 text-primary-700 dark:text-primary-300 border-primary-500/30"
                : "bg-white/80 dark:bg-neutral-800/80 text-neutral-600 dark:text-neutral-300 border-neutral-200/80 dark:border-neutral-700/80 hover:bg-neutral-100 dark:hover:bg-neutral-700"
            )}
            title="Toggle Memory Drawer"
          >
            <Brain className="w-3.5 h-3.5 text-primary-500" />
            <span>Memory</span>
          </button>
        )}
        <ContextMeter
          messages={messages}
          draftInput={draftInput}
          selectedModel={selectedModel}
        />
        <button
          onClick={() => setTheme(resolvedTheme === "dark" ? "light" : "dark")}
          className={cn(
            "p-2 rounded-lg transition-colors",
            "hover:bg-neutral-100 dark:hover:bg-neutral-800",
            "text-neutral-500 dark:text-neutral-400"
          )}
          title={`Switch to ${resolvedTheme === "dark" ? "light" : "dark"} mode`}
        >
          {resolvedTheme === "dark" ? (
            <Sun className="w-4 h-4" />
          ) : (
            <Moon className="w-4 h-4" />
          )}
        </button>
      </div>
    </div>
  );
}
