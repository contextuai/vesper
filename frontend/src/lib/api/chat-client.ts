import { api, streamRequest, getApiBaseUrl, getSidecarToken } from "@/lib/transport";
import type {
  ChatProject,
  ChatSession,
  ChatMessage,
  StreamChunk,
  SessionListResponse,
  MessagesListResponse,
} from "@/types/chat";

export type { StreamChunk };

const USER_ID = "local-user";

// ── Project helpers ──────────────────────────────────────────────

export async function listProjects(): Promise<ChatProject[]> {
  const { data } = await api.get<{ success: boolean; projects: ChatProject[] }>(
    `/chat-projects/?user_id=${encodeURIComponent(USER_ID)}`
  );
  return data.projects ?? [];
}

export async function createProject(opts: {
  name: string;
  description?: string;
  color?: string;
}): Promise<ChatProject> {
  const { data } = await api.post<{ success: boolean; project: ChatProject }>(
    "/chat-projects/",
    {
      user_id: USER_ID,
      name: opts.name,
      description: opts.description,
      color: opts.color || "#6366f1",
    }
  );
  return data.project;
}

export async function updateProject(
  projectId: string,
  updates: { name?: string; description?: string; color?: string }
): Promise<ChatProject> {
  const { data } = await api.put<{ success: boolean; project: ChatProject }>(
    `/chat-projects/${projectId}`,
    updates
  );
  return data.project;
}

export async function deleteProject(projectId: string): Promise<void> {
  await api.delete(`/chat-projects/${projectId}`);
}

// ── Session helpers ──────────────────────────────────────────────

export function generateSessionId(): string {
  const ts = Date.now();
  const rand = Math.random().toString(36).substring(2, 11);
  return `session_${ts}_${rand}`;
}

export async function createSession(opts?: {
  title?: string;
  personaId?: string;
  modelId?: string;
  projectId?: string | null;
  tags?: string[];
}): Promise<ChatSession> {
  const { data } = await api.post<{ success: boolean; session: ChatSession }>(
    `/chat-sessions/?user_id=${encodeURIComponent(USER_ID)}`,
    {
      userId: USER_ID,
      title: opts?.title,
      personaId: opts?.personaId,
      modelId: opts?.modelId,
      projectId: opts?.projectId ?? undefined,
      tags: opts?.tags,
    }
  );
  return data.session;
}

export async function listUserSessions(options?: {
  limit?: number;
  status?: "active" | "archived" | "deleted";
  search?: string;
  projectId?: string;
  tag?: string;
  sortBy?: "created_at" | "updated_at" | "last_message_at";
  sortOrder?: "asc" | "desc";
}): Promise<SessionListResponse> {
  const params = new URLSearchParams();
  if (options?.limit) params.append("limit", options.limit.toString());
  if (options?.status) params.append("status", options.status);
  if (options?.search) params.append("search", options.search);
  if (options?.projectId) params.append("project_id", options.projectId);
  if (options?.tag) params.append("tag", options.tag);
  if (options?.sortBy) params.append("sort_by", options.sortBy);
  if (options?.sortOrder) params.append("sort_order", options.sortOrder);

  const qs = params.toString();
  const { data } = await api.get<SessionListResponse>(
    `/chat-sessions/user/${USER_ID}${qs ? `?${qs}` : ""}`
  );
  return data;
}

export async function updateSession(
  sessionId: string,
  update: {
    title?: string;
    personaId?: string;
    modelId?: string;
    projectId?: string | null;
    tags?: string[];
  }
): Promise<ChatSession> {
  const { data } = await api.put<ChatSession>(
    `/chat-sessions/${sessionId}`,
    update
  );
  return data;
}

export async function deleteSession(sessionId: string): Promise<void> {
  await api.delete(`/chat-sessions/${sessionId}`);
}

export async function archiveSession(sessionId: string): Promise<void> {
  await api.post(`/chat-sessions/${sessionId}/archive`);
}

// ── Message helpers ──────────────────────────────────────────────

/** Normalize a message from the API (camelCase) to our internal format (snake_case). */
function normalizeMessage(raw: Record<string, unknown>): ChatMessage {
  return {
    message_id:
      (raw.message_id as string) ||
      (raw.messageId as string) ||
      String(raw.id || Date.now()),
    session_id:
      (raw.session_id as string) || (raw.sessionId as string) || "",
    content: (raw.content as string) || "",
    reasoning: (raw.reasoning as string) || undefined,
    message_type:
      ((raw.message_type as string) ||
        (raw.messageType as string) ||
        (raw.role as string) ||
        "user") as ChatMessage["message_type"],
    timestamp:
      (raw.timestamp as string) ||
      (raw.createdAt as string) ||
      new Date().toISOString(),
    metadata: raw.metadata as ChatMessage["metadata"],
  };
}

export async function listMessages(
  sessionId: string,
  options?: {
    limit?: number;
    sortOrder?: "asc" | "desc";
  }
): Promise<MessagesListResponse> {
  const params = new URLSearchParams();
  if (options?.limit) params.append("limit", options.limit.toString());
  if (options?.sortOrder) params.append("sort_order", options.sortOrder);

  const qs = params.toString();
  const { data } = await api.get<MessagesListResponse>(
    `/chat-messages/${sessionId}/messages${qs ? `?${qs}` : ""}`
  );
  // Normalize messages from API camelCase to our snake_case format
  if (data.messages) {
    data.messages = data.messages.map((m) =>
      normalizeMessage(m as unknown as Record<string, unknown>)
    );
  }
  return data;
}

// ── Streaming chat ───────────────────────────────────────────────

export async function uploadChatFile(
  file: File
): Promise<{ file_id: string; original_filename: string; size: number }> {
  const formData = new FormData();
  formData.append("file", file);
  formData.append("user_id", USER_ID);

  const baseUrl = await getApiBaseUrl();
  const token = await getSidecarToken();
  const headers: Record<string, string> = {};
  if (token) {
    headers["X-ContextuAI-Token"] = token;
  }

  const response = await fetch(`${baseUrl}/files/upload`, {
    method: "POST",
    headers,
    body: formData,
  });
  if (!response.ok) {
    let detail = response.statusText;
    try {
      const errBody = (await response.json()) as {
        detail?: string;
        message?: string;
      };
      detail = errBody.detail || errBody.message || detail;
    } catch {
      const text = await response.text().catch(() => "");
      if (text) detail = text;
    }
    throw new Error(`Upload failed (${response.status}): ${detail}`);
  }
  return (await response.json()) as {
    file_id: string;
    original_filename: string;
    size: number;
  };
}

export async function* sendMessageStream(
  prompt: string,
  sessionId: string,
  modelId?: string,
  personaId?: string,
  signal?: AbortSignal,
  knowledgeBaseId?: string,
  fileIds?: string[]
): AsyncGenerator<StreamChunk, void, unknown> {
  const body: Record<string, unknown> = {
    model_name: modelId || "default",
    prompt,
    session: sessionId,
    method: "POST",
    stream: true,
    persona_id: personaId,
    userId: USER_ID,
  };
  if (knowledgeBaseId) body.knowledge_base_id = knowledgeBaseId;
  if (fileIds && fileIds.length > 0) body.file_ids = fileIds;

  for await (const raw of streamRequest("/ai-chat/", body, signal)) {
    // streamRequest already parses SSE into { type, data }
    if (raw.type === "error") {
      yield { type: "error", data: raw.data };
    } else if (raw.type === "thinking") {
      yield { type: "thinking", data: raw.data };
    } else if (raw.type === "tool_approval_required") {
      try {
        const toolApproval = JSON.parse(raw.data);
        yield { type: "tool_approval_required", data: raw.data, toolApproval };
      } catch {
        // ignore malformed approval payload
      }
    } else if (
      raw.type === "tool_approval_resolved" ||
      raw.type === "tool_executing" ||
      raw.type === "tool_result" ||
      raw.type === "tool_loop_tripped" ||
      raw.type === "tool_discovery_error"
    ) {
      try {
        const toolData = JSON.parse(raw.data);
        yield { type: raw.type, data: raw.data, toolData };
      } catch {
        yield { type: raw.type, data: raw.data };
      }
    } else if (raw.type === "metadata") {
      try {
        const meta = JSON.parse(raw.data);
        yield { type: "metadata", data: "", metadata: meta };
      } catch {
        yield { type: "metadata", data: raw.data };
      }
    } else {
      // "chunk" (most common)
      yield { type: "chunk", data: raw.data };
    }
  }
}
