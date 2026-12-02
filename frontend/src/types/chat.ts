export interface ChatProject {
  id: string;
  user_id?: string;
  name: string;
  description?: string;
  color: string;
  session_count?: number;
  created_at?: string;
  updated_at?: string;
}

export interface ChatSession {
  id: string;
  sessionId?: string;
  session_id?: string;
  userId: string;
  title?: string;
  personaId?: string;
  modelId?: string;
  projectId?: string | null;
  project_id?: string | null;
  tags?: string[];
  messageCount: number;
  lastMessageAt?: string;
  createdAt: string;
  updatedAt: string;
  status: "active" | "archived" | "deleted";
}

export interface ChatCitation {
  index: number;
  doc_id?: string;
  filename: string;
  page?: number | null;
  chunk_index?: number;
  score?: number;
  vector_score?: number;
  bm25_score?: number;
  excerpt: string;
  mode?: "full_context" | "hybrid_rag";
}

export interface DlpRedactionSummary {
  total: number;
  categories: string[];
}

export interface ContextBudgetSummary {
  n_ctx: number;
  reserved_output: number;
  available_input: number;
  system_tokens: number;
  prompt_tokens: number;
  image_tokens: number;
  memory_tokens: number;
  memory_budget?: number;
  rag_tokens: number;
  file_tokens: number;
  rag_budget: number;
  file_budget: number;
  rag_and_files_cap?: number;
  history_tokens: number;
  total_input_tokens: number;
  dropped_memory: boolean;
  trimmed_messages_count: number;
  kept_messages_count?: number;
}

export interface RuntimeInfo {
  cpu_fallback?: boolean;
  fallback_reason?: string | null;
  n_ctx_reduced?: boolean;
  n_ctx?: number;
  runtime_backend?: string | null;
  supports_vision?: boolean;
}

export interface ChatMessageMetadata {
  citations?: ChatCitation[];
  rag_mode?: "full_context" | "hybrid_rag";
  dlp_redaction?: DlpRedactionSummary;
  context_budget?: ContextBudgetSummary;
  runtime_info?: RuntimeInfo;
  runtime_warning?: string;
  cpu_fallback?: boolean;
  fallback_reason?: string | null;
  n_ctx_reduced?: boolean;
  n_ctx?: number;
  trimmed_messages_count?: number;
  tokens_per_second?: number;
  output_tokens?: number;
  tokens_estimated?: boolean;
  ttft_ms?: number;
  total_time_ms?: number;
  [key: string]: unknown;
}

export interface StreamingStats {
  tokensPerSecond: number;
  outputTokens: number;
  ttftMs: number | null;
  elapsedMs: number;
}

export interface ChatMessage {
  message_id: string;
  session_id: string;
  content: string;
  reasoning?: string;
  message_type: "user" | "assistant" | "system";
  timestamp: string;
  metadata?: ChatMessageMetadata;
}

export interface ToolApprovalRequest {
  approval_id: string;
  tool_name: string;
  arguments: Record<string, unknown>;
  server_name?: string;
}

export interface StreamChunk {
  type:
    | "chunk"
    | "thinking"
    | "tool"
    | "tool_approval_required"
    | "tool_approval_resolved"
    | "tool_executing"
    | "tool_result"
    | "tool_loop_tripped"
    | "tool_discovery_error"
    | "metadata"
    | "error";
  data: string;
  toolApproval?: ToolApprovalRequest;
  toolData?: Record<string, unknown>;
  metadata?: ChatMessageMetadata & {
    model_used?: string;
    tokens_used?: number;
    processing_time?: number;
  };
}

export interface SessionListResponse {
  success: boolean;
  sessions: ChatSession[];
  totalCount: number;
  hasMore: boolean;
  lastEvaluatedKey?: string;
  lastUpdated: string;
  error?: string;
}

export interface MessagesListResponse {
  success: boolean;
  messages: ChatMessage[];
  total_count: number;
  has_more: boolean;
  last_evaluated_key?: string;
  last_updated: string;
  error?: string;
}
