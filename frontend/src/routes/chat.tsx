import { useState, useEffect, useCallback, useRef } from "react";
import type {
  ChatProject,
  ChatSession,
  ChatMessage,
  ChatMessageMetadata,
  StreamingStats,
  ToolApprovalRequest,
} from "@/types/chat";
import type { ModelConfig } from "@/lib/api/models-client";
import type { Persona } from "@/lib/api/personas-client";
import type { KnowledgeBase } from "@/lib/api/knowledge-base-client";
import { getModels } from "@/lib/api/models-client";
import { useAiMode } from "@/contexts/ai-mode-context";
import { getPersonas } from "@/lib/api/personas-client";
import { listKnowledgeBases } from "@/lib/api/knowledge-base-client";
import {
  generateSessionId,
  createSession,
  listUserSessions,
  listMessages,
  sendMessageStream,
  deleteSession,
  archiveSession,
  updateSession,
  uploadChatFile,
  listProjects,
  createProject,
  updateProject,
  deleteProject,
} from "@/lib/api/chat-client";
import ChatSidebar from "@/components/chat/chat-sidebar";
import ChatHeader from "@/components/chat/chat-header";
import ChatInput, { type AttachedChatFile } from "@/components/chat/chat-input";
import MessageList from "@/components/chat/message-list";
import { MemoryDrawer } from "@/components/chat/memory-drawer";
import { InlineToolApproval } from "@/components/chat/inline-tool-approval";
import { Dialog } from "@/components/ui/dialog";
import { AlertTriangle, X } from "lucide-react";

export default function ChatPage() {
  const { aiMode, setAiMode } = useAiMode();
  const aiModeRef = useRef(aiMode);
  aiModeRef.current = aiMode;
  const modelsFetchSeqRef = useRef(0);

  // ── Data state ─────────────────────────────────────────────────
  const [models, setModels] = useState<ModelConfig[]>([]);
  // True once the first models fetch has resolved — avoids flashing the
  // no-model nudge during initial load before the model list arrives.
  const [modelsLoaded, setModelsLoaded] = useState(false);
  const [personas, setPersonas] = useState<Persona[]>([]);
  const [knowledgeBases, setKnowledgeBases] = useState<KnowledgeBase[]>([]);
  const [sessions, setSessions] = useState<ChatSession[]>([]);
  const [projects, setProjects] = useState<ChatProject[]>([]);

  // ── Active session & grouping state ────────────────────────────
  const [activeSessionId, setActiveSessionId] = useState<string | null>(null);
  const [sessionTitle, setSessionTitle] = useState("New Chat");
  const [draftProjectId, setDraftProjectId] = useState<string | null>(null);
  const [draftTags, setDraftTags] = useState<string[]>([]);
  const [activeFilterProjectId, setActiveFilterProjectId] = useState<string | null>(null);
  const [activeFilterTag, setActiveFilterTag] = useState<string | null>(null);
  const [selectedModelId, setSelectedModelId] = useState<string | null>(null);
  const [selectedPersonaId, setSelectedPersonaId] = useState<string | null>(null);
  const [selectedKnowledgeBaseId, setSelectedKnowledgeBaseId] = useState<string | null>(null);
  const [messages, setMessages] = useState<ChatMessage[]>([]);

  // ── UI state ───────────────────────────────────────────────────
  const [input, setInput] = useState("");
  const [attachedFiles, setAttachedFiles] = useState<AttachedChatFile[]>([]);
  const [uploadingFiles, setUploadingFiles] = useState(false);
  const [memoryDrawerOpen, setMemoryDrawerOpen] = useState(false);
  const [isStreaming, setIsStreaming] = useState(false);
  const [streamingContent, setStreamingContent] = useState("");
  const [streamingThinking, setStreamingThinking] = useState("");
  const [streamingStats, setStreamingStats] = useState<StreamingStats | null>(null);
  const [sidebarCollapsed, setSidebarCollapsed] = useState(true);
  const [errorModal, setErrorModal] = useState<string | null>(null);
  const [runtimeWarning, setRuntimeWarning] = useState<string | null>(null);
  const [pendingToolApprovals, setPendingToolApprovals] = useState<
    Array<{ request: ToolApprovalRequest; decision: "approved" | "denied" | null }>
  >([]);

  // Abort controller for stopping stream
  const abortRef = useRef(false);
  const abortControllerRef = useRef<AbortController | null>(null);

  // ── Load initial data (wait for backend to be ready) ──────────
  useEffect(() => {
    let cancelled = false;

    async function waitForBackend() {
      // Poll /health until the backend responds (handles cold-start delay)
      for (let i = 0; i < 60; i++) {
        if (cancelled) return;
        try {
          const resp = await fetch("http://127.0.0.1:18741/health");
          if (resp.ok) break;
        } catch {
          // backend not ready yet
        }
        await new Promise((r) => setTimeout(r, 1000));
      }
      if (cancelled) return;

      // Backend is ready — load all data
      import("@/lib/api/local-models-client")
        .then((m) => m.syncLocalModels())
        .catch(() => {})
        .finally(() => loadModels());
      loadPersonas();
      loadKnowledgeBases();
      loadSessions();
      loadProjects();
    }

    waitForBackend();
    return () => { cancelled = true; };
  }, []);

  // Re-fetch models when AI mode changes
  useEffect(() => {
    loadModels(aiMode);
  }, [aiMode]);

  // Keyboard shortcut: Ctrl/Cmd+N or M3 sidebar FAB for new chat
  useEffect(() => {
    const handleKeyDown = (e: KeyboardEvent) => {
      if ((e.metaKey || e.ctrlKey) && e.key === "n") {
        e.preventDefault();
        handleNewChat();
      }
    };
    const handleNewChatEvent = () => handleNewChat();
    window.addEventListener("keydown", handleKeyDown);
    window.addEventListener("contextuai:new-chat", handleNewChatEvent);
    return () => {
      window.removeEventListener("keydown", handleKeyDown);
      window.removeEventListener("contextuai:new-chat", handleNewChatEvent);
    };
  }, []);

  // Cross-mode handoff: pre-fill the chat input from `?prefill=...`, `?kb=...`, or `?model=...`
  // and then strip the params so a refresh doesn't repopulate them.
  useEffect(() => {
    try {
      const params = new URLSearchParams(window.location.search);
      const prefill = params.get("prefill");
      const kbParam = params.get("kb");
      const modelParam = params.get("model");
      let changed = false;
      if (prefill) {
        setInput(prefill);
        params.delete("prefill");
        changed = true;
      }
      if (kbParam) {
        setSelectedKnowledgeBaseId(kbParam);
        params.delete("kb");
        changed = true;
      }
      if (modelParam) {
        const normalized = modelParam.startsWith("local:") ? modelParam : `local:${modelParam}`;
        setSelectedModelId(normalized);
        if (aiModeRef.current !== "local" && normalized.startsWith("local:")) {
          setAiMode("local");
        }
        params.delete("model");
        changed = true;
      }
      if (changed) {
        const newSearch = params.toString();
        const newUrl =
          window.location.pathname +
          (newSearch ? `?${newSearch}` : "") +
          window.location.hash;
        window.history.replaceState({}, "", newUrl);
      }
    } catch {
      // ignore — best-effort prefill
    }
  }, []);

  async function loadModels(modeOverride?: typeof aiMode) {
    const seq = ++modelsFetchSeqRef.current;
    const targetMode = modeOverride ?? aiModeRef.current;
    try {
      const data = await getModels(targetMode);
      if (seq !== modelsFetchSeqRef.current) return;
      setModels(data);

      // Auto-select: if current selection is not in the new list, pick first
      setSelectedModelId((prevSelected) => {
        const currentValid = data.some((m) => m.id === prevSelected && m.enabled);
        if (currentValid) return prevSelected;
        if (prevSelected && prevSelected.startsWith("local:") && !prevSelected.startsWith("local:custom-")) {
          const customAlias = `local:custom-${prevSelected.slice("local:".length)}`;
          const aliasMatch = data.find((m) => m.id === customAlias && m.enabled);
          if (aliasMatch) return aliasMatch.id;
        }
        const first = data.find((m) => m.enabled);
        return first ? first.id : null;
      });
    } catch (err) {
      console.warn("Failed to load models:", err);
    } finally {
      if (seq === modelsFetchSeqRef.current) {
        setModelsLoaded(true);
      }
    }
  }

  async function loadPersonas() {
    try {
      const data = await getPersonas();
      setPersonas(data);
    } catch (err) {
      console.warn("Failed to load personas:", err);
    }
  }

  async function loadKnowledgeBases() {
    try {
      setKnowledgeBases(await listKnowledgeBases());
    } catch (err) {
      console.warn("Failed to load knowledge bases:", err);
    }
  }

  async function loadSessions(syncActiveSessionId?: string | null) {
    try {
      const response = await listUserSessions({
        limit: 100,
        status: "active",
        sortBy: "updated_at",
        sortOrder: "desc",
      });
      const list = response.sessions || [];
      setSessions(list);
      const targetId = syncActiveSessionId ?? activeSessionId;
      if (targetId) {
        const match = list.find(
          (s) => (s.id || s.sessionId || s.session_id) === targetId
        );
        if (match?.title) {
          setSessionTitle(match.title);
        }
      }
    } catch (err) {
      console.warn("Failed to load sessions:", err);
    }
  }

  async function loadProjects() {
    try {
      setProjects(await listProjects());
    } catch (err) {
      console.warn("Failed to load chat projects:", err);
    }
  }

  // ── Session switching ──────────────────────────────────────────

  const handleSelectSession = useCallback(async (sessionId: string) => {
    setActiveSessionId(sessionId);
    setMessages([]);
    setStreamingContent("");
    setStreamingThinking("");
    setInput("");
    setAttachedFiles((prev) => {
      prev.forEach((f) => f.previewUrl && URL.revokeObjectURL(f.previewUrl));
      return [];
    });
    setRuntimeWarning(null);
    setPendingToolApprovals([]);

    // Find session in list for title/model/persona
    const session = sessions.find(
      (s) => (s.id || s.sessionId || s.session_id) === sessionId
    );
    if (session) {
      setSessionTitle(session.title || "New Chat");
      if (session.modelId) setSelectedModelId(session.modelId);
      if (session.personaId) setSelectedPersonaId(session.personaId);
      setDraftProjectId(session.projectId ?? session.project_id ?? null);
      setDraftTags(session.tags || []);
    }

    // Load messages
    try {
      const res = await listMessages(sessionId, {
        limit: 100,
        sortOrder: "asc",
      });
      setMessages(res.messages || []);
    } catch (err) {
      console.warn("Failed to load messages:", err);
    }
  }, [sessions]);

  const handleNewChat = useCallback((projectId?: string | null) => {
    setActiveSessionId(null);
    setMessages([]);
    setStreamingContent("");
    setStreamingThinking("");
    setSessionTitle("New Chat");
    setDraftProjectId(projectId ?? null);
    setDraftTags([]);
    setInput("");
    setAttachedFiles((prev) => {
      prev.forEach((f) => f.previewUrl && URL.revokeObjectURL(f.previewUrl));
      return [];
    });
    setRuntimeWarning(null);
    setPendingToolApprovals([]);
  }, []);

  // ── File attachments ───────────────────────────────────────────

  const handleAttachFiles = useCallback(async (files: FileList | File[]) => {
    const fileArray = Array.from(files);
    if (fileArray.length === 0) return;
    setUploadingFiles(true);
    try {
      const uploaded = await Promise.all(
        fileArray.map(async (file) => {
          const res = await uploadChatFile(file);
          const isImage =
            file.type.startsWith("image/") ||
            /\.(png|jpe?g|gif|webp)$/i.test(res.original_filename || file.name);
          const previewUrl = isImage ? URL.createObjectURL(file) : undefined;
          return {
            file_id: res.file_id,
            filename: res.original_filename || file.name,
            size: res.size ?? file.size,
            isImage,
            previewUrl,
          };
        })
      );
      setAttachedFiles((prev) => {
        const existing = new Set(prev.map((f) => f.file_id));
        const deduped = uploaded.filter((u) => {
          if (existing.has(u.file_id)) {
            if (u.previewUrl) URL.revokeObjectURL(u.previewUrl);
            return false;
          }
          return true;
        });
        return [...prev, ...deduped];
      });
    } catch (err) {
      setErrorModal(
        err instanceof Error ? err.message : "Failed to upload attached file"
      );
    } finally {
      setUploadingFiles(false);
    }
  }, []);

  const handleRemoveFile = useCallback((fileId: string) => {
    setAttachedFiles((prev) => {
      const removed = prev.find((f) => f.file_id === fileId);
      if (removed?.previewUrl) URL.revokeObjectURL(removed.previewUrl);
      return prev.filter((f) => f.file_id !== fileId);
    });
  }, []);

  // ── Sending messages ───────────────────────────────────────────

  const handleSend = useCallback(async () => {
    const prompt = input.trim();
    if ((!prompt && attachedFiles.length === 0) || isStreaming || uploadingFiles) return;

    const fileIds = attachedFiles.map((f) => f.file_id);
    const displayPrompt = prompt || "Describe and analyze the attached image(s).";
    attachedFiles.forEach((f) => {
      if (f.previewUrl) URL.revokeObjectURL(f.previewUrl);
    });
    setInput("");
    setAttachedFiles([]);
    setPendingToolApprovals([]);
    abortRef.current = false;

    let sessionId = activeSessionId;

    // Create session on first message
    if (!sessionId) {
      const newId = generateSessionId();
      sessionId = newId;
      setActiveSessionId(newId);

      // Create backend session
      try {
        const created = await createSession({
          title: displayPrompt.slice(0, 30),
          modelId: selectedModelId || undefined,
          personaId: selectedPersonaId || undefined,
          projectId: draftProjectId ?? undefined,
          tags: draftTags.length > 0 ? draftTags : undefined,
        });
        const realId =
          created.id || created.sessionId || created.session_id || newId;
        sessionId = realId;
        setActiveSessionId(realId);
        setSessionTitle(displayPrompt.slice(0, 30));

        // Refresh session list from backend (avoids duplicates from optimistic add + reload)
        loadSessions();
        loadProjects();
      } catch (err) {
        console.warn("Failed to create session, using local ID:", err);
      }
    }

    // Optimistic user message
    const userMsg: ChatMessage = {
      message_id: `msg_${Date.now()}_user`,
      session_id: sessionId,
      content: displayPrompt,
      message_type: "user",
      timestamp: new Date().toISOString(),
    };
    setMessages((prev) => [...prev, userMsg]);

    // Start streaming
    setIsStreaming(true);
    setStreamingContent("");
    setStreamingThinking("");
    setStreamingStats(null);

    const controller = new AbortController();
    abortControllerRef.current = controller;

    let fullResponse = "";
    let fullThinking = "";
    let lastMetadata: ChatMessageMetadata | undefined = undefined;
    const streamStart = performance.now();
    let firstTokenAt: number | null = null;
    let lastStatsPaint = 0;

    const updateLiveStats = () => {
      const now = performance.now();
      if (firstTokenAt !== null && (lastStatsPaint === 0 || now - lastStatsPaint >= 150)) {
        lastStatsPaint = now;
        const approxTokens = Math.max(
          1,
          Math.round((fullResponse.length + fullThinking.length) / 4)
        );
        const genSec = Math.max((now - firstTokenAt) / 1000, 0.05);
        setStreamingStats({
          tokensPerSecond: Math.round((approxTokens / genSec) * 10) / 10,
          outputTokens: approxTokens,
          ttftMs: Math.round(firstTokenAt - streamStart),
          elapsedMs: Math.round(now - streamStart),
        });
      }
    };

    try {
      for await (const chunk of sendMessageStream(
        prompt,
        sessionId,
        selectedModelId || undefined,
        selectedPersonaId || undefined,
        controller.signal,
        selectedKnowledgeBaseId || undefined,
        fileIds.length > 0 ? fileIds : undefined
      )) {
        if (abortRef.current) break;

        if (chunk.type === "thinking") {
          if (chunk.data && firstTokenAt === null) {
            firstTokenAt = performance.now();
          }
          fullThinking += chunk.data;
          setStreamingThinking(fullThinking);
          updateLiveStats();
        } else if (chunk.type === "chunk") {
          if (chunk.data && firstTokenAt === null) {
            firstTokenAt = performance.now();
          }
          fullResponse += chunk.data;
          setStreamingContent(fullResponse);
          updateLiveStats();
        } else if (chunk.type === "tool_approval_required" && chunk.toolApproval) {
          const req = chunk.toolApproval;
          setPendingToolApprovals((prev) =>
            prev.some((p) => p.request.approval_id === req.approval_id)
              ? prev
              : [...prev, { request: req, decision: null }]
          );
        } else if (chunk.type === "tool_approval_resolved" && chunk.toolData) {
          const aid = String(chunk.toolData.approval_id || "");
          const approved = Boolean(chunk.toolData.approved);
          if (aid) {
            setPendingToolApprovals((prev) =>
              prev.map((p) =>
                p.request.approval_id === aid
                  ? { ...p, decision: approved ? "approved" : "denied" }
                  : p
              )
            );
          }
        } else if (chunk.type === "tool_loop_tripped" && chunk.toolData) {
          const reason = String(chunk.toolData.reason || "Tool loop circuit breaker tripped.");
          setRuntimeWarning(reason);
        } else if (chunk.type === "tool_discovery_error" && chunk.toolData) {
          const srv = String(chunk.toolData.server_name || "MCP server");
          const errMsg = String(chunk.toolData.error || "Discovery failed");
          setRuntimeWarning(`${srv}: ${errMsg}`);
        } else if (chunk.type === "metadata" && chunk.metadata) {
          lastMetadata = { ...(lastMetadata ?? {}), ...chunk.metadata };
          const meta = chunk.metadata;
          const cpuFallback = Boolean(meta.cpu_fallback ?? meta.runtime_info?.cpu_fallback);
          const nCtxReduced = Boolean(meta.n_ctx_reduced ?? meta.runtime_info?.n_ctx_reduced);
          if (typeof meta.runtime_warning === "string" && meta.runtime_warning.trim()) {
            setRuntimeWarning(meta.runtime_warning.trim());
          } else if (cpuFallback || nCtxReduced) {
            const parts: string[] = [];
            if (cpuFallback) {
              const reason = meta.fallback_reason || meta.runtime_info?.fallback_reason;
              parts.push(
                reason ? `CPU Fallback: ${reason}` : "Model fell back to CPU inference."
              );
            }
            if (nCtxReduced) {
              const ctx = meta.n_ctx ?? meta.runtime_info?.n_ctx;
              parts.push(
                ctx
                  ? `Context window reduced to ${ctx.toLocaleString()} tokens to fit memory.`
                  : "Context window reduced to fit available memory."
              );
            }
            setRuntimeWarning(parts.join(" "));
          }
        } else if (chunk.type === "error") {
          setErrorModal(chunk.data);
        }
      }
    } catch (err) {
      // Ignore abort errors — those are intentional stops
      const isAbort = abortRef.current || (err instanceof DOMException && err.name === "AbortError");
      if (!isAbort) {
        setErrorModal(err instanceof Error ? err.message : "An unexpected error occurred");
      }
    }
    abortControllerRef.current = null;

    // Finalize: add assistant message
    if (fullResponse || fullThinking) {
      let finalMetadata = lastMetadata;
      if (finalMetadata?.tokens_per_second == null && firstTokenAt !== null) {
        const now = performance.now();
        const approxTokens = Math.max(
          1,
          Math.round((fullResponse.length + fullThinking.length) / 4)
        );
        const genSec = Math.max((now - firstTokenAt) / 1000, 0.05);
        finalMetadata = {
          ...(finalMetadata ?? {}),
          tokens_per_second: Math.round((approxTokens / genSec) * 10) / 10,
          output_tokens: approxTokens,
          tokens_estimated: true,
          ttft_ms: Math.round(firstTokenAt - streamStart),
          total_time_ms: Math.round(now - streamStart),
        };
      }
      const assistantMsg: ChatMessage = {
        message_id: `msg_${Date.now()}_assistant`,
        session_id: sessionId,
        content: fullResponse,
        reasoning: fullThinking || undefined,
        message_type: "assistant",
        timestamp: new Date().toISOString(),
        metadata: finalMetadata,
      };
      setMessages((prev) => [...prev, assistantMsg]);
    }

    setIsStreaming(false);
    setStreamingContent("");
    setStreamingThinking("");
    setStreamingStats(null);

    // Refresh session list to update message counts & backend smart title
    loadSessions(sessionId);
  }, [input, isStreaming, uploadingFiles, attachedFiles, activeSessionId, selectedModelId, selectedPersonaId, selectedKnowledgeBaseId, draftProjectId, draftTags]);

  const handleStop = useCallback(() => {
    abortRef.current = true;
    abortControllerRef.current?.abort();
    abortControllerRef.current = null;
  }, []);

  // ── Session management ─────────────────────────────────────────

  const handleDeleteSession = useCallback(
    async (sessionId: string) => {
      try {
        await deleteSession(sessionId);
        setSessions((prev) =>
          prev.filter(
            (s) => (s.id || s.sessionId || s.session_id) !== sessionId
          )
        );
        if (activeSessionId === sessionId) {
          handleNewChat();
        }
        loadProjects();
      } catch (err) {
        console.warn("Failed to delete session:", err);
      }
    },
    [activeSessionId, handleNewChat]
  );

  const handleArchiveSession = useCallback(
    async (sessionId: string) => {
      try {
        await archiveSession(sessionId);
        setSessions((prev) =>
          prev.filter(
            (s) => (s.id || s.sessionId || s.session_id) !== sessionId
          )
        );
        if (activeSessionId === sessionId) {
          handleNewChat();
        }
        loadProjects();
      } catch (err) {
        console.warn("Failed to archive session:", err);
      }
    },
    [activeSessionId, handleNewChat]
  );

  const handleRenameSession = useCallback(
    async (title: string) => {
      setSessionTitle(title);
      if (activeSessionId) {
        try {
          await updateSession(activeSessionId, { title });
          setSessions((prev) =>
            prev.map((s) => {
              const sid = s.id || s.sessionId || s.session_id;
              return sid === activeSessionId ? { ...s, title } : s;
            })
          );
        } catch (err) {
          console.warn("Failed to rename session:", err);
        }
      }
    },
    [activeSessionId]
  );

  // ── Project & Tag management ───────────────────────────────────

  const handleCreateProject = useCallback(
    async (opts: { name: string; color: string }): Promise<ChatProject | null> => {
      try {
        const created = await createProject(opts);
        setProjects((prev) =>
          [...prev, created].sort((a, b) => a.name.localeCompare(b.name))
        );
        return created;
      } catch (err) {
        console.warn("Failed to create project:", err);
        return null;
      }
    },
    []
  );

  const handleRenameProject = useCallback(
    async (projectId: string, name: string) => {
      try {
        const updated = await updateProject(projectId, { name });
        setProjects((prev) =>
          prev
            .map((p) => (p.id === projectId ? { ...p, ...updated, name } : p))
            .sort((a, b) => a.name.localeCompare(b.name))
        );
      } catch (err) {
        console.warn("Failed to rename project:", err);
      }
    },
    []
  );

  const handleDeleteProject = useCallback(
    async (projectId: string) => {
      try {
        await deleteProject(projectId);
        setProjects((prev) => prev.filter((p) => p.id !== projectId));
        setSessions((prev) =>
          prev.map((s) => {
            const pid = s.projectId ?? s.project_id ?? null;
            return pid === projectId ? { ...s, projectId: null, project_id: null } : s;
          })
        );
        if (activeFilterProjectId === projectId) {
          setActiveFilterProjectId(null);
        }
        if (draftProjectId === projectId) {
          setDraftProjectId(null);
        }
      } catch (err) {
        console.warn("Failed to delete project:", err);
      }
    },
    [activeFilterProjectId, draftProjectId]
  );

  const handleMoveSessionToProject = useCallback(
    async (sessionId: string, projectId: string | null) => {
      setSessions((prev) =>
        prev.map((s) => {
          const sid = s.id || s.sessionId || s.session_id;
          return sid === sessionId ? { ...s, projectId, project_id: projectId } : s;
        })
      );
      if (activeSessionId === sessionId) {
        setDraftProjectId(projectId);
      }
      try {
        await updateSession(sessionId, { projectId });
        loadProjects();
      } catch (err) {
        console.warn("Failed to move session to project:", err);
        loadSessions();
      }
    },
    [activeSessionId]
  );

  const handleUpdateSessionTags = useCallback(
    async (sessionId: string, tags: string[]) => {
      setSessions((prev) =>
        prev.map((s) => {
          const sid = s.id || s.sessionId || s.session_id;
          return sid === sessionId ? { ...s, tags } : s;
        })
      );
      if (activeSessionId === sessionId) {
        setDraftTags(tags);
      }
      try {
        await updateSession(sessionId, { tags });
      } catch (err) {
        console.warn("Failed to update session tags:", err);
        loadSessions();
      }
    },
    [activeSessionId]
  );

  const handleActiveHeaderProjectChange = useCallback(
    (projectId: string | null) => {
      setDraftProjectId(projectId);
      if (activeSessionId) {
        handleMoveSessionToProject(activeSessionId, projectId);
      }
    },
    [activeSessionId, handleMoveSessionToProject]
  );

  const handleActiveHeaderTagsChange = useCallback(
    (tags: string[]) => {
      setDraftTags(tags);
      if (activeSessionId) {
        handleUpdateSessionTags(activeSessionId, tags);
      }
    },
    [activeSessionId, handleUpdateSessionTags]
  );

  const activeSessionObj = activeSessionId
    ? sessions.find((s) => (s.id || s.sessionId || s.session_id) === activeSessionId)
    : undefined;
  const headerProjectId = activeSessionObj
    ? (activeSessionObj.projectId ?? activeSessionObj.project_id ?? null)
    : draftProjectId;
  const headerTags = activeSessionObj ? (activeSessionObj.tags || []) : draftTags;

  // ── Render ─────────────────────────────────────────────────────

  return (
    <div className="relative flex h-full overflow-hidden">
      {/* M3 Floating Chat History Drawer (collapsed by default for full-width chat) */}
      {!sidebarCollapsed && (
        <>
          <div
            className="fixed inset-0 z-20 bg-black/20 backdrop-blur-[1px]"
            onClick={() => setSidebarCollapsed(true)}
          />
          <div className="absolute inset-y-0 left-0 z-30 h-full">
            <ChatSidebar
              sessions={sessions}
              projects={projects}
              activeSessionId={activeSessionId}
              activeProjectId={activeFilterProjectId}
              activeTag={activeFilterTag}
              onSelectProject={setActiveFilterProjectId}
              onSelectTag={setActiveFilterTag}
              onCreateProject={handleCreateProject}
              onRenameProject={handleRenameProject}
              onDeleteProject={handleDeleteProject}
              onMoveSessionToProject={handleMoveSessionToProject}
              onUpdateSessionTags={handleUpdateSessionTags}
              onSelectSession={(id) => {
                handleSelectSession(id);
                setSidebarCollapsed(true);
              }}
              onNewChat={(projId) => {
                handleNewChat(projId);
                setSidebarCollapsed(true);
              }}
              onDeleteSession={handleDeleteSession}
              onArchiveSession={handleArchiveSession}
              collapsed={false}
              onToggleCollapse={() => setSidebarCollapsed(true)}
            />
          </div>
        </>
      )}

      <div className="flex-1 flex flex-col min-w-0">
        <ChatHeader
          sessionTitle={sessionTitle}
          onRenameSession={handleRenameSession}
          projects={projects}
          currentProjectId={headerProjectId}
          onChangeProject={handleActiveHeaderProjectChange}
          onCreateProject={handleCreateProject}
          currentTags={headerTags}
          onUpdateTags={handleActiveHeaderTagsChange}
          messages={messages}
          draftInput={input}
          selectedModel={models.find((m) => m.id === selectedModelId) ?? null}
          sessionsCount={sessions.length}
          historyOpen={!sidebarCollapsed}
          onToggleHistory={() => setSidebarCollapsed((c) => !c)}
          memoryOpen={memoryDrawerOpen}
          onToggleMemory={() => setMemoryDrawerOpen((o) => !o)}
        />

        <MessageList
          messages={messages}
          streamingContent={streamingContent}
          streamingThinking={streamingThinking}
          streamingStats={streamingStats}
          isStreaming={isStreaming}
          noModel={modelsLoaded && !models.some((m) => m.enabled)}
          onSelectStarterPrompt={(prompt) => setInput(prompt)}
        />

        {runtimeWarning && (
          <div className="px-4 pt-2">
            <div
              data-testid="runtime-warning-banner"
              className="max-w-3xl mx-auto flex items-start justify-between gap-2 px-3 py-2 rounded-xl border border-amber-200 dark:border-amber-500/30 bg-amber-50/90 dark:bg-amber-500/15 text-amber-800 dark:text-amber-200 text-xs"
            >
              <div className="flex items-start gap-2 min-w-0">
                <AlertTriangle className="w-4 h-4 text-amber-500 shrink-0 mt-0.5" />
                <span className="leading-relaxed">{runtimeWarning}</span>
              </div>
              <button
                type="button"
                onClick={() => setRuntimeWarning(null)}
                className="p-0.5 rounded hover:bg-amber-200/60 dark:hover:bg-amber-500/25 shrink-0"
                title="Dismiss warning"
                aria-label="Dismiss runtime warning"
              >
                <X className="w-3.5 h-3.5" />
              </button>
            </div>
          </div>
        )}

        {pendingToolApprovals.length > 0 && (
          <div className="px-4 pt-2 space-y-2">
            <div className="max-w-3xl mx-auto space-y-2">
              {pendingToolApprovals.map(({ request: apprReq, decision }) => (
                <InlineToolApproval
                  key={apprReq.approval_id}
                  request={apprReq}
                  initialDecision={decision}
                  onResolved={(approvalId, approved) => {
                    setPendingToolApprovals((prev) =>
                      prev.map((p) =>
                        p.request.approval_id === approvalId
                          ? { ...p, decision: approved ? "approved" : "denied" }
                          : p
                      )
                    );
                  }}
                />
              ))}
            </div>
          </div>
        )}

        <ChatInput
          value={input}
          onChange={setInput}
          onSend={handleSend}
          onStop={handleStop}
          isStreaming={isStreaming}
          models={models}
          personas={personas}
          knowledgeBases={knowledgeBases}
          selectedModelId={selectedModelId}
          selectedPersonaId={selectedPersonaId}
          selectedKnowledgeBaseId={selectedKnowledgeBaseId}
          onSelectModel={setSelectedModelId}
          onSelectPersona={setSelectedPersonaId}
          onSelectKnowledgeBase={setSelectedKnowledgeBaseId}
          attachedFiles={attachedFiles}
          onAttachFiles={handleAttachFiles}
          onRemoveFile={handleRemoveFile}
          uploadingFiles={uploadingFiles}
        />
      </div>

      <MemoryDrawer
        open={memoryDrawerOpen}
        onClose={() => setMemoryDrawerOpen(false)}
      />

      {/* Error modal */}
      <Dialog
        open={!!errorModal}
        onClose={() => setErrorModal(null)}
        title="Model Error"
        actions={
          <button
            onClick={() => setErrorModal(null)}
            className="px-4 py-2 text-sm font-medium text-on-primary bg-primary-500 hover:bg-primary-600 rounded-lg transition-colors"
          >
            OK
          </button>
        }
      >
        <div className="flex items-start gap-3">
          <AlertTriangle className="w-5 h-5 text-amber-500 mt-0.5 shrink-0" />
          <p className="text-sm text-neutral-700 dark:text-neutral-300 whitespace-pre-wrap">
            {errorModal}
          </p>
        </div>
      </Dialog>
    </div>
  );
}
