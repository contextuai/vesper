import { useState, useMemo, useEffect } from "react";
import { cn } from "@/lib/utils";
import {
  Plus,
  Search,
  MessageSquare,
  Trash2,
  Archive,
  MoreHorizontal,
  PanelLeftClose,
  FolderKanban,
  FolderPlus,
  Pencil,
  Tag,
  X,
  Check,
  Inbox,
} from "lucide-react";
import type { ChatProject, ChatSession } from "@/types/chat";

const PROJECT_COLORS = [
  "#6366f1", // indigo
  "#0ea5e9", // sky
  "#10b981", // emerald
  "#f59e0b", // amber
  "#ec4899", // pink
  "#8b5cf6", // violet
];

interface ChatSidebarProps {
  sessions: ChatSession[];
  projects: ChatProject[];
  activeSessionId: string | null;
  activeProjectId: string | null; // null = All Chats, "unassigned" = No Project, else project id
  activeTag: string | null;
  onSelectProject: (projectId: string | null) => void;
  onSelectTag: (tag: string | null) => void;
  onCreateProject: (opts: { name: string; color: string }) => Promise<ChatProject | boolean | null | void> | boolean | void;
  onRenameProject: (projectId: string, name: string) => Promise<void> | void;
  onDeleteProject: (projectId: string) => Promise<void> | void;
  onMoveSessionToProject: (sessionId: string, projectId: string | null) => Promise<void> | void;
  onUpdateSessionTags: (sessionId: string, tags: string[]) => Promise<void> | void;
  onSelectSession: (sessionId: string) => void;
  onNewChat: (projectId?: string | null) => void;
  onDeleteSession: (sessionId: string) => void;
  onArchiveSession: (sessionId: string) => void;
  collapsed: boolean;
  onToggleCollapse: () => void;
}

function formatDate(dateStr?: string): string {
  if (!dateStr) return "";
  const d = new Date(dateStr);
  const now = new Date();
  const diffMs = now.getTime() - d.getTime();
  const diffDays = Math.floor(diffMs / (1000 * 60 * 60 * 24));

  if (diffDays === 0) return "Today";
  if (diffDays === 1) return "Yesterday";
  if (diffDays < 7) return `${diffDays}d ago`;
  return d.toLocaleDateString("en-US", { month: "short", day: "numeric" });
}

function getSessionTitle(session: ChatSession): string {
  return session.title || "New Chat";
}

function getSessionId(session: ChatSession): string {
  return session.id || session.sessionId || session.session_id || "";
}

function getSessionProjectId(session: ChatSession): string | null {
  return session.projectId ?? session.project_id ?? null;
}

export default function ChatSidebar({
  sessions,
  projects,
  activeSessionId,
  activeProjectId,
  activeTag,
  onSelectProject,
  onSelectTag,
  onCreateProject,
  onRenameProject,
  onDeleteProject,
  onMoveSessionToProject,
  onUpdateSessionTags,
  onSelectSession,
  onNewChat,
  onDeleteSession,
  onArchiveSession,
  collapsed,
  onToggleCollapse,
}: ChatSidebarProps) {
  const [search, setSearch] = useState("");
  const [menuOpen, setMenuOpen] = useState<string | null>(null);
  const [tagEditSessionId, setTagEditSessionId] = useState<string | null>(null);
  const [tagDraft, setTagDraft] = useState("");

  // New / rename project inline UI
  const [creatingProject, setCreatingProject] = useState(false);
  const [newProjectName, setNewProjectName] = useState("");
  const [newProjectColor, setNewProjectColor] = useState(PROJECT_COLORS[0]);
  const [projectError, setProjectError] = useState<string | null>(null);
  const [renamingProjectId, setRenamingProjectId] = useState<string | null>(null);
  const [renameProjectDraft, setRenameProjectDraft] = useState("");

  // Close session context menu on outside click or Escape
  useEffect(() => {
    if (!menuOpen) return;
    const onDocClick = () => setMenuOpen(null);
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") setMenuOpen(null);
    };
    window.addEventListener("click", onDocClick);
    window.addEventListener("keydown", onKeyDown);
    return () => {
      window.removeEventListener("click", onDocClick);
      window.removeEventListener("keydown", onKeyDown);
    };
  }, [menuOpen]);

  const projectMap = useMemo(() => {
    const map = new Map<string, ChatProject>();
    for (const p of projects) map.set(p.id, p);
    return map;
  }, [projects]);

  const projectCounts = useMemo(() => {
    const counts = new Map<string, number>();
    let unassigned = 0;
    for (const s of sessions) {
      const pid = getSessionProjectId(s);
      if (!pid) {
        unassigned += 1;
      } else {
        counts.set(pid, (counts.get(pid) || 0) + 1);
      }
    }
    return { counts, unassigned };
  }, [sessions]);

  const allTags = useMemo(() => {
    const counts = new Map<string, { label: string; count: number }>();
    for (const s of sessions) {
      const seen = new Set<string>();
      for (const raw of s.tags || []) {
        const clean = raw.trim();
        if (!clean) continue;
        const key = clean.toLowerCase();
        if (seen.has(key)) continue;
        seen.add(key);
        const existing = counts.get(key);
        if (existing) {
          existing.count += 1;
        } else {
          counts.set(key, { label: clean, count: 1 });
        }
      }
    }
    return Array.from(counts.values()).sort((a, b) => b.count - a.count || a.label.localeCompare(b.label));
  }, [sessions]);

  const filtered = sessions.filter((s) => {
    const pid = getSessionProjectId(s);
    if (activeProjectId === "unassigned") {
      if (pid) return false;
    } else if (activeProjectId !== null) {
      if (pid !== activeProjectId) return false;
    }

    if (activeTag) {
      const target = activeTag.toLowerCase();
      const hasTag = (s.tags || []).some((t) => t.trim().toLowerCase() === target);
      if (!hasTag) return false;
    }

    if (!search) return true;
    const q = search.toLowerCase();
    const qTag = q.replace(/^#/, "");
    const titleMatch = getSessionTitle(s).toLowerCase().includes(q);
    const projName = pid ? projectMap.get(pid)?.name.toLowerCase() || "" : "";
    const projectMatch = projName.includes(q);
    const tagMatch = qTag.length > 0 && (s.tags || []).some((t) => t.toLowerCase().includes(qTag));
    return titleMatch || projectMatch || tagMatch;
  });

  if (collapsed) {
    return null;
  }

  async function submitCreateProject() {
    const name = newProjectName.trim();
    if (!name) return;
    setProjectError(null);
    const res = await onCreateProject({ name, color: newProjectColor });
    if (res === false || res === null) {
      setProjectError("Failed to create project");
      return;
    }
    setNewProjectName("");
    setNewProjectColor(PROJECT_COLORS[0]);
    setCreatingProject(false);
  }

  async function submitRenameProject(projectId: string) {
    const name = renameProjectDraft.trim();
    if (name) {
      await onRenameProject(projectId, name);
    }
    setRenamingProjectId(null);
    setRenameProjectDraft("");
  }

  function handleAddTagToSession(session: ChatSession, rawTag: string) {
    const clean = rawTag.trim().replace(/^#/, "");
    if (!clean) return;
    const sid = getSessionId(session);
    const existing = session.tags || [];
    if (existing.some((t) => t.toLowerCase() === clean.toLowerCase())) {
      setTagDraft("");
      return;
    }
    onUpdateSessionTags(sid, [...existing, clean].slice(0, 10));
    setTagDraft("");
  }

  function handleRemoveTagFromSession(session: ChatSession, tagToRemove: string) {
    const sid = getSessionId(session);
    const next = (session.tags || []).filter(
      (t) => t.toLowerCase() !== tagToRemove.toLowerCase()
    );
    onUpdateSessionTags(sid, next);
  }

  return (
    <div className="flex flex-col w-80 h-full border-r border-neutral-200/80 dark:border-neutral-800 bg-white/95 dark:bg-neutral-900/95 backdrop-blur-xl shadow-2xl">
      {/* Header */}
      <div className="flex items-center justify-between px-4 py-3 border-b border-neutral-200/75 dark:border-neutral-800">
        <h2 className="text-sm font-bold text-neutral-900 dark:text-white">
          Chat History
        </h2>
        <div className="flex items-center gap-1.5">
          <button
            onClick={() => onNewChat(activeProjectId && activeProjectId !== "unassigned" ? activeProjectId : undefined)}
            className={cn(
              "flex items-center gap-1.5 px-3 py-1.5 rounded-full text-xs font-medium",
              "bg-primary-500 hover:bg-primary-600 text-on-primary shadow-sm transition-all active:scale-[0.98]"
            )}
          >
            <Plus className="w-3.5 h-3.5" />
            New
          </button>
          <button
            onClick={onToggleCollapse}
            className="p-1.5 rounded-full hover:bg-neutral-100 dark:hover:bg-neutral-800 text-neutral-500 dark:text-neutral-400"
            title="Close chat history"
          >
            <PanelLeftClose className="w-4 h-4" />
          </button>
        </div>
      </div>

      {/* Projects / Workspaces section */}
      <div className="px-3 pt-2.5 pb-2 border-b border-neutral-200/60 dark:border-neutral-800/80">
        <div className="flex items-center justify-between mb-1.5 px-1">
          <span className="text-[10px] font-semibold uppercase tracking-wider text-neutral-400 dark:text-neutral-500 flex items-center gap-1">
            <FolderKanban className="w-3 h-3" />
            Projects
          </span>
          <button
            type="button"
            onClick={() => setCreatingProject((v) => !v)}
            className="p-1 rounded hover:bg-neutral-100 dark:hover:bg-neutral-800 text-neutral-500 hover:text-primary-500 transition-colors"
            title="New Project"
          >
            <FolderPlus className="w-3.5 h-3.5" />
          </button>
        </div>

        {creatingProject && (
          <div className="mb-2 p-2 rounded-lg border border-neutral-200 dark:border-neutral-700 bg-neutral-50 dark:bg-neutral-800/70 space-y-2">
            <input
              type="text"
              value={newProjectName}
              onChange={(e) => setNewProjectName(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === "Enter") submitCreateProject();
                if (e.key === "Escape") setCreatingProject(false);
              }}
              placeholder="Project name..."
              autoFocus
              className="w-full px-2.5 py-1 rounded border border-neutral-200 dark:border-neutral-700 bg-white dark:bg-neutral-900 text-xs text-neutral-900 dark:text-white focus:outline-none focus:ring-1 focus:ring-primary-500"
            />
            <div className="flex items-center justify-between">
              <div className="flex items-center gap-1">
                {PROJECT_COLORS.map((c) => (
                  <button
                    key={c}
                    type="button"
                    onClick={() => setNewProjectColor(c)}
                    className={cn(
                      "w-4 h-4 rounded-full transition-transform",
                      newProjectColor === c && "ring-2 ring-offset-1 ring-neutral-400 scale-110"
                    )}
                    style={{ backgroundColor: c }}
                    title={`Select color ${c}`}
                  />
                ))}
              </div>
              <div className="flex items-center gap-1">
                <button
                  type="button"
                  onClick={() => {
                    setCreatingProject(false);
                    setProjectError(null);
                  }}
                  className="px-2 py-0.5 text-[11px] rounded text-neutral-500 hover:bg-neutral-200 dark:hover:bg-neutral-700"
                >
                  Cancel
                </button>
                <button
                  type="button"
                  onClick={submitCreateProject}
                  disabled={!newProjectName.trim()}
                  className="px-2 py-0.5 text-[11px] rounded bg-primary-500 text-on-primary hover:bg-primary-600 disabled:opacity-50"
                >
                  Save
                </button>
              </div>
            </div>
            {projectError && (
              <p className="text-[11px] text-red-600 dark:text-red-400">{projectError}</p>
            )}
          </div>
        )}

        <div className="space-y-0.5 max-h-36 overflow-y-auto">
          <button
            type="button"
            onClick={() => onSelectProject(null)}
            className={cn(
              "w-full flex items-center justify-between px-2 py-1.5 rounded-lg text-xs transition-colors",
              activeProjectId === null
                ? "bg-primary-500/12 text-primary-700 dark:text-primary-300 font-semibold"
                : "text-neutral-600 dark:text-neutral-300 hover:bg-neutral-100 dark:hover:bg-neutral-800/60"
            )}
          >
            <span className="truncate">All Chats</span>
            <span className="text-[10px] tabular-nums text-neutral-400">{sessions.length}</span>
          </button>

          {projects.length > 0 && (
            <button
              type="button"
              onClick={() => onSelectProject("unassigned")}
              className={cn(
                "w-full flex items-center justify-between px-2 py-1.5 rounded-lg text-xs transition-colors",
                activeProjectId === "unassigned"
                  ? "bg-primary-500/12 text-primary-700 dark:text-primary-300 font-semibold"
                  : "text-neutral-600 dark:text-neutral-300 hover:bg-neutral-100 dark:hover:bg-neutral-800/60"
              )}
            >
              <span className="flex items-center gap-1.5 truncate">
                <Inbox className="w-3 h-3 text-neutral-400" />
                Unassigned
              </span>
              <span className="text-[10px] tabular-nums text-neutral-400">
                {projectCounts.unassigned}
              </span>
            </button>
          )}

          {projects.map((proj) => {
            const count = projectCounts.counts.get(proj.id) ?? 0;
            const isSelected = activeProjectId === proj.id;
            const isRenaming = renamingProjectId === proj.id;

            return (
              <div
                key={proj.id}
                className={cn(
                  "group flex items-center justify-between px-2 py-1.5 rounded-lg text-xs transition-colors",
                  isSelected
                    ? "bg-primary-500/12 text-primary-700 dark:text-primary-300 font-semibold"
                    : "text-neutral-600 dark:text-neutral-300 hover:bg-neutral-100 dark:hover:bg-neutral-800/60"
                )}
              >
                {isRenaming ? (
                  <div className="flex items-center gap-1 flex-1 min-w-0">
                    <input
                      type="text"
                      value={renameProjectDraft}
                      onChange={(e) => setRenameProjectDraft(e.target.value)}
                      onKeyDown={(e) => {
                        if (e.key === "Enter") submitRenameProject(proj.id);
                        if (e.key === "Escape") setRenamingProjectId(null);
                      }}
                      autoFocus
                      className="flex-1 min-w-0 px-1.5 py-0.5 rounded border border-primary-400 bg-white dark:bg-neutral-900 text-xs"
                    />
                    <button
                      type="button"
                      onClick={() => submitRenameProject(proj.id)}
                      className="p-0.5 text-emerald-500"
                    >
                      <Check className="w-3 h-3" />
                    </button>
                  </div>
                ) : (
                  <>
                    <button
                      type="button"
                      onClick={() => onSelectProject(proj.id)}
                      className="flex items-center gap-2 flex-1 min-w-0 text-left"
                    >
                      <span
                        className="w-2.5 h-2.5 rounded-full shrink-0"
                        style={{ backgroundColor: proj.color || "#6366f1" }}
                      />
                      <span className="truncate">{proj.name}</span>
                    </button>
                    <div className="flex items-center gap-1 shrink-0">
                      <div className="hidden group-hover:flex items-center gap-0.5">
                        <button
                          type="button"
                          onClick={(e) => {
                            e.stopPropagation();
                            onNewChat(proj.id);
                          }}
                          className="p-0.5 rounded hover:bg-neutral-200 dark:hover:bg-neutral-700 text-neutral-400 hover:text-primary-500"
                          title="New chat in project"
                        >
                          <Plus className="w-3 h-3" />
                        </button>
                        <button
                          type="button"
                          onClick={(e) => {
                            e.stopPropagation();
                            setRenamingProjectId(proj.id);
                            setRenameProjectDraft(proj.name);
                          }}
                          className="p-0.5 rounded hover:bg-neutral-200 dark:hover:bg-neutral-700 text-neutral-400 hover:text-neutral-600"
                          title="Rename project"
                        >
                          <Pencil className="w-3 h-3" />
                        </button>
                        <button
                          type="button"
                          onClick={(e) => {
                            e.stopPropagation();
                            onDeleteProject(proj.id);
                          }}
                          className="p-0.5 rounded hover:bg-red-50 dark:hover:bg-red-500/10 text-neutral-400 hover:text-red-500"
                          title="Delete project"
                        >
                          <Trash2 className="w-3 h-3" />
                        </button>
                      </div>
                      <span className="text-[10px] tabular-nums text-neutral-400 group-hover:hidden">
                        {count}
                      </span>
                    </div>
                  </>
                )}
              </div>
            );
          })}
        </div>
      </div>

      {/* Search */}
      <div className="px-3 py-2">
        <div className="relative">
          <Search className="absolute left-2.5 top-1/2 -translate-y-1/2 w-3.5 h-3.5 text-neutral-400" />
          <input
            type="text"
            value={search}
            onChange={(e) => setSearch(e.target.value)}
            placeholder="Search chats, projects, #tags..."
            className={cn(
              "w-full pl-8 pr-3 py-1.5 rounded-lg text-xs",
              "bg-neutral-50 dark:bg-neutral-800 border border-neutral-200 dark:border-neutral-700",
              "text-neutral-900 dark:text-white placeholder:text-neutral-400",
              "focus:outline-none focus:border-primary-400 dark:focus:border-primary-500"
            )}
          />
        </div>

        {/* Tags filter strip */}
        {allTags.length > 0 && (
          <div className="flex items-center gap-1 overflow-x-auto pt-2 pb-0.5 no-scrollbar">
            <Tag className="w-3 h-3 text-neutral-400 shrink-0" />
            {allTags.map((t) => {
              const isSelected = activeTag?.toLowerCase() === t.label.toLowerCase();
              return (
                <button
                  key={t.label}
                  type="button"
                  onClick={() => onSelectTag(isSelected ? null : t.label)}
                  className={cn(
                    "shrink-0 inline-flex items-center gap-1 px-2 py-0.5 rounded-full text-[10px] font-medium transition-colors",
                    isSelected
                      ? "bg-primary-500 text-on-primary"
                      : "bg-neutral-100 dark:bg-neutral-800 text-neutral-600 dark:text-neutral-300 hover:bg-neutral-200 dark:hover:bg-neutral-700"
                  )}
                >
                  #{t.label}
                  <span className="opacity-70">{t.count}</span>
                </button>
              );
            })}
          </div>
        )}
      </div>

      {/* Session list */}
      <div className="flex-1 overflow-y-auto px-2 py-1 space-y-0.5">
        {filtered.length === 0 ? (
          <div className="flex flex-col items-center justify-center py-12 text-center">
            <MessageSquare className="w-8 h-8 text-neutral-300 dark:text-neutral-600 mb-2" />
            <p className="text-xs text-neutral-400 dark:text-neutral-500">
              {search || activeProjectId || activeTag ? "No matching chats" : "No conversations yet"}
            </p>
          </div>
        ) : (
          filtered.map((session) => {
            const sid = getSessionId(session);
            const isActive = sid === activeSessionId;
            const pid = getSessionProjectId(session);
            const proj = pid ? projectMap.get(pid) : undefined;
            const tags = session.tags || [];

            return (
              <div
                key={sid}
                className={cn(
                  "group relative flex items-start gap-2 px-3 py-2.5 rounded-lg cursor-pointer",
                  "transition-colors text-sm",
                  isActive
                    ? "bg-primary-50 dark:bg-primary-500/10"
                    : "hover:bg-neutral-50 dark:hover:bg-neutral-800/50"
                )}
                onClick={() => onSelectSession(sid)}
              >
                <MessageSquare
                  className={cn(
                    "w-4 h-4 flex-shrink-0 mt-0.5",
                    isActive
                      ? "text-primary-500"
                      : "text-neutral-400 dark:text-neutral-500"
                  )}
                />
                <div className="flex-1 min-w-0">
                  <div className="flex items-center gap-1.5 min-w-0">
                    {proj && activeProjectId === null && (
                      <span
                        className="w-2 h-2 rounded-full shrink-0"
                        style={{ backgroundColor: proj.color || "#6366f1" }}
                        title={`Project: ${proj.name}`}
                      />
                    )}
                    <p
                      className={cn(
                        "truncate text-xs font-medium",
                        isActive
                          ? "text-primary-700 dark:text-primary-300"
                          : "text-neutral-700 dark:text-neutral-300"
                      )}
                    >
                      {getSessionTitle(session)}
                    </p>
                  </div>
                  <p className="text-[10px] text-neutral-400 dark:text-neutral-500 mt-0.5">
                    {formatDate(session.lastMessageAt || session.updatedAt)}
                    {session.messageCount > 0 &&
                      ` \u00b7 ${session.messageCount} msgs`}
                  </p>
                  {tags.length > 0 && (
                    <div className="flex flex-wrap gap-1 mt-1">
                      {tags.slice(0, 3).map((t) => (
                        <span
                          key={t}
                          className="px-1.5 py-0.2 rounded-full text-[9px] font-medium bg-neutral-100 dark:bg-neutral-800 text-neutral-600 dark:text-neutral-300"
                        >
                          #{t}
                        </span>
                      ))}
                      {tags.length > 3 && (
                        <span className="text-[9px] text-neutral-400">
                          +{tags.length - 3}
                        </span>
                      )}
                    </div>
                  )}
                </div>

                {/* Context menu trigger */}
                <button
                  onClick={(e) => {
                    e.stopPropagation();
                    setMenuOpen(menuOpen === sid ? null : sid);
                    setTagEditSessionId(null);
                  }}
                  className={cn(
                    "flex-shrink-0 p-1 rounded opacity-0 group-hover:opacity-100",
                    "hover:bg-neutral-200 dark:hover:bg-neutral-700 transition-opacity"
                  )}
                >
                  <MoreHorizontal className="w-3.5 h-3.5 text-neutral-500" />
                </button>

                {/* Dropdown */}
                {menuOpen === sid && (
                  <div
                    className={cn(
                      "absolute right-2 top-full z-30 mt-1 py-1.5 w-52 rounded-xl shadow-xl",
                      "bg-white dark:bg-neutral-800 border border-neutral-200 dark:border-neutral-700"
                    )}
                    onClick={(e) => e.stopPropagation()}
                  >
                    {/* Move to Project */}
                    <div className="px-3 py-1">
                      <span className="block text-[10px] font-semibold uppercase tracking-wider text-neutral-400 mb-1">
                        Move to Project
                      </span>
                      <select
                        value={pid || ""}
                        onChange={(e) => {
                          const nextPid = e.target.value || null;
                          onMoveSessionToProject(sid, nextPid);
                          setMenuOpen(null);
                        }}
                        className="w-full px-2 py-1 rounded border border-neutral-200 dark:border-neutral-700 bg-neutral-50 dark:bg-neutral-900 text-xs text-neutral-800 dark:text-neutral-200"
                      >
                        <option value="">No Project</option>
                        {projects.map((p) => (
                          <option key={p.id} value={p.id}>
                            {p.name}
                          </option>
                        ))}
                      </select>
                    </div>

                    {/* Edit Tags */}
                    <div className="px-3 py-1 border-t border-neutral-100 dark:border-neutral-700/60 mt-1">
                      <button
                        type="button"
                        onClick={() =>
                          setTagEditSessionId(tagEditSessionId === sid ? null : sid)
                        }
                        className="flex items-center justify-between w-full py-1 text-xs text-neutral-700 dark:text-neutral-300 hover:text-primary-500"
                      >
                        <span className="flex items-center gap-1.5">
                          <Tag className="w-3.5 h-3.5" />
                          Edit Tags
                        </span>
                        <span className="text-[10px] text-neutral-400">{tags.length}</span>
                      </button>

                      {tagEditSessionId === sid && (
                        <div className="mt-1.5 space-y-1.5">
                          {tags.length > 0 && (
                            <div className="flex flex-wrap gap-1">
                              {tags.map((t) => (
                                <span
                                  key={t}
                                  className="inline-flex items-center gap-1 px-1.5 py-0.5 rounded-full text-[10px] bg-primary-500/10 text-primary-700 dark:text-primary-300"
                                >
                                  #{t}
                                  <button
                                    type="button"
                                    onClick={() => handleRemoveTagFromSession(session, t)}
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
                              value={tagDraft}
                              onChange={(e) => setTagDraft(e.target.value)}
                              onKeyDown={(e) => {
                                if (e.key === "Enter") {
                                  e.preventDefault();
                                  handleAddTagToSession(session, tagDraft);
                                }
                              }}
                              placeholder="Add tag + Enter"
                              className="flex-1 min-w-0 px-2 py-1 rounded border border-neutral-200 dark:border-neutral-700 bg-neutral-50 dark:bg-neutral-900 text-[11px]"
                            />
                            <button
                              type="button"
                              onClick={() => handleAddTagToSession(session, tagDraft)}
                              className="p-1 rounded bg-primary-500 text-on-primary"
                            >
                              <Plus className="w-3 h-3" />
                            </button>
                          </div>
                        </div>
                      )}
                    </div>

                    <div className="border-t border-neutral-100 dark:border-neutral-700/60 mt-1 pt-1">
                      <button
                        onClick={() => {
                          onArchiveSession(sid);
                          setMenuOpen(null);
                        }}
                        className="flex items-center gap-2 w-full px-3 py-1.5 text-xs text-neutral-700 dark:text-neutral-300 hover:bg-neutral-50 dark:hover:bg-neutral-700"
                      >
                        <Archive className="w-3.5 h-3.5" />
                        Archive
                      </button>
                      <button
                        onClick={() => {
                          onDeleteSession(sid);
                          setMenuOpen(null);
                        }}
                        className="flex items-center gap-2 w-full px-3 py-1.5 text-xs text-red-600 dark:text-red-400 hover:bg-red-50 dark:hover:bg-red-500/10"
                      >
                        <Trash2 className="w-3.5 h-3.5" />
                        Delete
                      </button>
                    </div>
                  </div>
                )}
              </div>
            );
          })
        )}
      </div>
    </div>
  );
}
