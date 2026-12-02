"""
Unified Dynamic Context Budgeter (S5).

Allocates input token budgets across system prompt, current user prompt,
attached images, Unified Memory recall, Knowledge Base RAG + attached files
(under a single shared 45% cap so they never double-allocate to 100%), and
conversation history (trimmed newest-first).
"""

from __future__ import annotations

from typing import Any, Awaitable, Callable, Dict, List, Optional


def estimate_tokens(text: str) -> int:
    """Rough ~4 chars/token estimator (matches rag_service.estimate_tokens)."""
    if not text:
        return 0
    return max(1, (len(text) + 3) // 4)


def _extract_message_text(msg: Dict[str, Any]) -> str:
    content = msg.get("content", "")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: List[str] = []
        for item in content:
            if isinstance(item, dict) and item.get("text"):
                parts.append(str(item["text"]))
        return "\n".join(parts)
    return str(content or "")


def _truncate_to_tokens(
    text: str,
    max_tokens: int,
    counter: Callable[[str], int],
) -> str:
    """Truncate ``text`` cleanly so ``counter(result) <= max_tokens``."""
    if not text or max_tokens <= 0:
        return ""
    if counter(text) <= max_tokens:
        return text
    # Binary search on character length so custom tokenizers work too
    lo, hi = 0, min(len(text), max_tokens * 6)
    best = ""
    while lo <= hi:
        mid = (lo + hi) // 2
        candidate = text[:mid].rstrip()
        if counter(candidate) <= max_tokens:
            best = candidate
            lo = mid + 1
        else:
            hi = mid - 1
    return best


class ContextBudgeter:
    """Computes and enforces unified per-turn token budgets for LLM chat calls."""

    MEMORY_RATIO = 0.10
    RAG_AND_FILES_RATIO = 0.45
    IMAGE_TOKENS_PER_IMAGE = 512

    def __init__(
        self,
        token_counter: Optional[Callable[[str], int]] = None,
    ) -> None:
        self._token_counter = token_counter

    def count_tokens(
        self,
        text: str,
        *,
        actual_tokens: Optional[int] = None,
    ) -> int:
        """Count tokens using ``actual_tokens``, custom ``token_counter``, or heuristic."""
        if not text and actual_tokens is None:
            return 0
        if actual_tokens is not None:
            return max(0, int(actual_tokens))
        if self._token_counter is not None:
            return max(0, int(self._token_counter(text)))
        return estimate_tokens(text)

    async def acount_tokens(
        self,
        text: str,
        tokenize_fn: Optional[Callable[[str], Awaitable[Optional[int]]]] = None,
    ) -> int:
        """Async token count using an optional ``tokenize_fn`` (e.g. llama-server /tokenize)."""
        if not text:
            return 0
        if tokenize_fn is not None:
            try:
                tok = await tokenize_fn(text)
                if isinstance(tok, int) and tok >= 0:
                    return tok
            except Exception:
                pass
        return self.count_tokens(text)

    @classmethod
    def compute_window(
        cls,
        n_ctx: int,
        max_tokens: Optional[int] = 2048,
    ) -> Dict[str, int]:
        """Compute ``reserved_output`` and ``available_input`` from ``n_ctx``."""
        eff_n_ctx = max(256, int(n_ctx or 8192))
        reserved_output = min(int(max_tokens or 2048), max(256, eff_n_ctx // 4))
        available_input = max(256, eff_n_ctx - reserved_output - 64)
        memory_cap = max(0, int(available_input * cls.MEMORY_RATIO))
        rag_and_files_cap = max(0, int(available_input * cls.RAG_AND_FILES_RATIO))
        return {
            "n_ctx": eff_n_ctx,
            "reserved_output": reserved_output,
            "available_input": available_input,
            "memory_cap": memory_cap,
            "rag_and_files_cap": rag_and_files_cap,
        }

    @classmethod
    def compute_budgets(
        cls,
        *,
        n_ctx: int,
        max_tokens: Optional[int] = 2048,
        has_rag: bool = False,
        has_files: bool = False,
    ) -> Dict[str, int]:
        """Plan pre-retrieval budgets for RAG, attached files, and memory."""
        win = cls.compute_window(n_ctx=n_ctx, max_tokens=max_tokens)
        rf_cap = win["rag_and_files_cap"]
        if has_rag and has_files:
            rag_budget = rf_cap // 2
            file_budget = rf_cap - rag_budget
        elif has_rag:
            rag_budget = rf_cap
            file_budget = 0
        elif has_files:
            rag_budget = 0
            file_budget = rf_cap
        else:
            rag_budget = 0
            file_budget = 0
        return {
            **win,
            "rag_budget": rag_budget,
            "file_budget": file_budget,
        }

    def allocate(
        self,
        *,
        n_ctx: int,
        max_tokens: Optional[int] = 2048,
        system_prompt: str = "",
        current_prompt: str = "",
        image_count: int = 0,
        memory_block: str = "",
        rag_context: str = "",
        file_context: str = "",
        history_messages: Optional[List[Dict[str, Any]]] = None,
        actual_tokens: Optional[Dict[str, int]] = None,
    ) -> Dict[str, Any]:
        """Allocate input tokens across all prompt components and trim newest-first."""
        actual = actual_tokens or {}
        win = self.compute_window(n_ctx=n_ctx, max_tokens=max_tokens)
        available_input = win["available_input"]
        memory_cap = win["memory_cap"]
        rag_and_files_cap = win["rag_and_files_cap"]

        system_tokens = self.count_tokens(
            system_prompt, actual_tokens=actual.get("system_prompt")
        )
        prompt_tokens = self.count_tokens(
            current_prompt, actual_tokens=actual.get("current_prompt")
        )
        image_tokens = self.IMAGE_TOKENS_PER_IMAGE * max(0, int(image_count or 0))

        remaining = max(0, available_input - system_tokens - prompt_tokens - image_tokens)

        # 1. Memory block (capped at 10% of available_input and remaining budget)
        mem_in_tokens = self.count_tokens(
            memory_block, actual_tokens=actual.get("memory_block")
        )
        effective_mem_cap = min(memory_cap, remaining)
        dropped_memory = False
        if not memory_block:
            memory_out = ""
            memory_tokens = 0
        elif mem_in_tokens <= effective_mem_cap:
            memory_out = memory_block
            memory_tokens = mem_in_tokens
        else:
            dropped_memory = True
            if effective_mem_cap < 16:
                memory_out = ""
                memory_tokens = 0
            else:
                memory_out = _truncate_to_tokens(
                    memory_block, effective_mem_cap, self.count_tokens
                )
                memory_tokens = self.count_tokens(memory_out)

        remaining = max(0, remaining - memory_tokens)

        # 2. Combined RAG + attached files (single shared 45% cap)
        effective_rf_cap = min(rag_and_files_cap, remaining)
        rag_in_tokens = self.count_tokens(
            rag_context, actual_tokens=actual.get("rag_context")
        )
        file_in_tokens = self.count_tokens(
            file_context, actual_tokens=actual.get("file_context")
        )

        if rag_context and file_context:
            half = effective_rf_cap // 2
            if rag_in_tokens + file_in_tokens <= effective_rf_cap:
                rag_budget = rag_in_tokens
                file_budget = file_in_tokens
            elif rag_in_tokens <= half:
                rag_budget = rag_in_tokens
                file_budget = effective_rf_cap - rag_budget
            elif file_in_tokens <= half:
                file_budget = file_in_tokens
                rag_budget = effective_rf_cap - file_budget
            else:
                rag_budget = half
                file_budget = effective_rf_cap - half
        elif rag_context:
            rag_budget = effective_rf_cap
            file_budget = 0
        elif file_context:
            rag_budget = 0
            file_budget = effective_rf_cap
        else:
            rag_budget = 0
            file_budget = 0

        rag_out = (
            rag_context
            if rag_in_tokens <= rag_budget
            else _truncate_to_tokens(rag_context, rag_budget, self.count_tokens)
        )
        file_out = (
            file_context
            if file_in_tokens <= file_budget
            else _truncate_to_tokens(file_context, file_budget, self.count_tokens)
        )
        rag_tokens = self.count_tokens(rag_out)
        file_tokens = self.count_tokens(file_out)

        remaining = max(0, remaining - (rag_tokens + file_tokens))

        # 3. Conversation history (newest-first contiguous suffix within remaining budget)
        history_list = list(history_messages or [])
        kept_reversed: List[Dict[str, Any]] = []
        history_tokens = 0
        for msg in reversed(history_list):
            msg_text = _extract_message_text(msg)
            msg_toks = self.count_tokens(msg_text)
            if history_tokens + msg_toks <= remaining:
                kept_reversed.append(msg)
                history_tokens += msg_toks
            else:
                break

        kept_history = list(reversed(kept_reversed))
        trimmed_messages_count = len(history_list) - len(kept_history)

        total_input_tokens = (
            system_tokens
            + prompt_tokens
            + image_tokens
            + memory_tokens
            + rag_tokens
            + file_tokens
            + history_tokens
        )

        summary: Dict[str, Any] = {
            "n_ctx": win["n_ctx"],
            "reserved_output": win["reserved_output"],
            "available_input": available_input,
            "system_tokens": system_tokens,
            "prompt_tokens": prompt_tokens,
            "image_tokens": image_tokens,
            "memory_tokens": memory_tokens,
            "memory_budget": memory_cap,
            "rag_tokens": rag_tokens,
            "file_tokens": file_tokens,
            "rag_budget": rag_budget,
            "file_budget": file_budget,
            "rag_and_files_cap": rag_and_files_cap,
            "history_tokens": history_tokens,
            "total_input_tokens": total_input_tokens,
            "dropped_memory": dropped_memory,
            "trimmed_messages_count": trimmed_messages_count,
            "kept_messages_count": len(kept_history),
        }

        return {
            **summary,
            "memory_block": memory_out,
            "rag_context": rag_out,
            "file_context": file_out,
            "history_messages": kept_history,
            "summary": summary,
        }
