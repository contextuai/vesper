"""Tests for S5: Unified ContextBudgeter, RAG fallback caps, and ai_chat budget wiring."""
from __future__ import annotations

import asyncio
import json
from typing import Any, Dict, List
from unittest.mock import AsyncMock, patch

import numpy as np
import pytest

from repositories.chunk_repository import ChunkRepository
from repositories.document_repository import DocumentRepository
from repositories.knowledge_base_repository import KnowledgeBaseRepository
from services import rag_service as rag_mod
from services.context_budgeter import ContextBudgeter, estimate_tokens
from services.rag_service import RAGService


def _unit_vec(values: List[float], dim: int = 384) -> List[float]:
    vec = np.zeros(dim, dtype=np.float32)
    for i, v in enumerate(values):
        vec[i] = v
    norm = float(np.linalg.norm(vec))
    if norm > 0:
        vec = vec / norm
    return vec.tolist()


def test_context_budgeter_enforces_shared_45_percent_cap_and_memory_cap():
    budgeter = ContextBudgeter()
    n_ctx = 4096
    # reserved_output = min(2048, max(256, 4096 // 4)) = 1024
    # available_input = max(256, 4096 - 1024 - 64) = 3008
    # memory_cap = int(3008 * 0.10) = 300
    # rag_and_files_cap = int(3008 * 0.45) = 1353
    alloc = budgeter.allocate(
        n_ctx=n_ctx,
        max_tokens=2048,
        system_prompt="You are helpful.",
        current_prompt="Compare both documents.",
        image_count=0,
        memory_block="M " * 1000,  # ~500 tokens > 300 cap
        rag_context="R " * 4000,   # ~2000 tokens
        file_context="F " * 4000,  # ~2000 tokens
        history_messages=[],
    )

    assert alloc["reserved_output"] == 1024
    assert alloc["available_input"] == 3008
    assert alloc["memory_tokens"] <= int(3008 * 0.10)
    assert alloc["dropped_memory"] is True
    # Combined RAG + files NEVER exceeds 45% of available_input (fixes 50%+50%=100% bug)
    assert alloc["rag_tokens"] + alloc["file_tokens"] <= int(3008 * 0.45)
    assert alloc["total_input_tokens"] <= alloc["available_input"]


def test_context_budgeter_trims_history_newest_first_and_accounts_for_images():
    budgeter = ContextBudgeter()
    history = [
        {"role": "user", "content": f"Message {i} " + ("x" * 190)}
        for i in range(10)
    ]
    # Each message is ~50 tokens. With n_ctx=1024:
    # reserved_output = 256, available_input = 704
    # 1 image = 512 tokens -> remaining for history ~180 tokens -> keeps ~3 newest messages
    alloc = budgeter.allocate(
        n_ctx=1024,
        max_tokens=2048,
        system_prompt="",
        current_prompt="Describe",
        image_count=1,
        history_messages=history,
    )

    assert alloc["image_tokens"] == 512
    assert alloc["trimmed_messages_count"] > 0
    assert alloc["kept_messages_count"] == len(alloc["history_messages"])
    assert alloc["trimmed_messages_count"] + alloc["kept_messages_count"] == 10
    # Kept messages must be the newest suffix in chronological order
    kept = alloc["history_messages"]
    assert kept[-1]["content"].startswith("Message 9 ")
    assert alloc["total_input_tokens"] <= alloc["available_input"]


@pytest.mark.asyncio
async def test_context_budgeter_custom_token_counter_and_acount():
    budgeter = ContextBudgeter(token_counter=lambda s: len(s.split()))
    assert budgeter.count_tokens("one two three") == 3
    assert budgeter.count_tokens("one two three", actual_tokens=9) == 9

    async def _fake_tokenize(text: str) -> int:
        return len(text.split()) * 2

    assert await budgeter.acount_tokens("alpha beta", tokenize_fn=_fake_tokenize) == 4


@pytest.mark.asyncio
async def test_rag_smart_retrieve_hybrid_fallback_respects_max_tokens(db_proxy, monkeypatch):
    await db_proxy["knowledge_bases"].insert_one({
        "_id": "kb-cap",
        "name": "Cap Test KB",
        "embedding_model": "all-MiniLM-L6-v2",
        "embedding_dim": 384,
        "doc_count": 5,
        "chunk_count": 5,
        "created_at": "2026-11-19T00:00:00",
        "updated_at": "2026-11-19T00:00:00",
    })
    q_vec = _unit_vec([1.0, 0.0])
    monkeypatch.setattr(rag_mod.embedding_service, "embed", lambda _q: q_vec)

    for i in range(5):
        await db_proxy["kb_chunks"].insert_one({
            "_id": f"c-{i}",
            "kb_id": "kb-cap",
            "doc_id": f"d-{i}",
            "doc_filename": f"doc-{i}.txt",
            "chunk_index": 0,
            "page": 1,
            "text": f"Chunk {i} " + ("detail " * 80),  # ~142 tokens per chunk
            "embedding": q_vec,
            "created_at": "2026-11-19T00:00:00",
            "updated_at": "2026-11-19T00:00:00",
        })

    rag = RAGService(
        KnowledgeBaseRepository(db_proxy),
        DocumentRepository(db_proxy),
        ChunkRepository(db_proxy),
    )

    # Without explicit max_tokens on n_ctx=512 (budget=256), top_k=5 must NOT return all 5 (~710 tokens)
    res_512 = await rag.smart_retrieve("kb-cap", "detail", n_ctx=512, top_k=5)
    assert res_512["mode"] == "hybrid_rag"
    tok_512 = sum(estimate_tokens(c["excerpt"]) for c in res_512["citations"])
    assert tok_512 <= 256
    assert len(res_512["citations"]) < 5

    # Explicit max_tokens=160 strictly bounds citations
    res_explicit = await rag.smart_retrieve("kb-cap", "detail", n_ctx=8192, top_k=5, max_tokens=160)
    assert res_explicit["mode"] == "hybrid_rag"
    tok_exp = sum(estimate_tokens(c["excerpt"]) for c in res_explicit["citations"])
    assert tok_exp <= 160


def test_ai_chat_calls_ensure_loaded_before_budgeting_and_emits_runtime_metadata(
    test_app, db_proxy
):
    session_id = "sess_budget_test"

    async def _seed_model_and_history():
        # Model claims 131072 catalog context_window, but runtime falls back to CPU@512
        await db_proxy["models"].insert_one({
            "_id": "local:qwen3-8b",
            "id": "local:qwen3-8b",
            "name": "Qwen 3 8B (Local)",
            "provider": "Local",
            "model": "local:qwen3-8b",
            "enabled": True,
            "context_window": 131072,
            "supports_vision": False,
            "model_metadata": {
                "runtime": "llama-cpp",
                "gguf_path": "/tmp/qwen3-8b.gguf",
            },
        })
        await db_proxy["sessions"].insert_one({
            "_id": session_id,
            "session_id": session_id,
            "user_id": "desktop-user",
            "title": "Budget Test",
            "model_id": "local:qwen3-8b",
            "message_count": 12,
            "status": "active",
            "created_at": "2026-11-30T00:00:00Z",
            "updated_at": "2026-11-30T00:00:00Z",
        })
        for idx in range(12):
            await db_proxy["messages"].insert_one({
                "_id": f"m_{idx}",
                "message_id": f"m_{idx}",
                "session_id": session_id,
                "message_type": "user" if idx % 2 == 0 else "assistant",
                "content": f"Historical turn {idx}: " + ("context " * 30),
                "timestamp": f"2026-11-30T00:{idx:02d}:00Z",
            })

    asyncio.get_event_loop().run_until_complete(_seed_model_and_history())

    call_order: List[str] = []
    captured_history: List[Dict[str, Any]] = []

    fallback_status = {
        "loaded": True,
        "model_id": "local:qwen3-8b",
        "n_ctx": 512,
        "requested_n_ctx": 8192,
        "n_gpu_layers": 0,
        "cpu_fallback": True,
        "fallback_reason": "CUDA out of memory",
        "n_ctx_reduced": True,
        "supports_vision": False,
        "runtime_backend": "cuda",
    }

    async def _fake_ensure_loaded(model_id, model_config=None):
        call_order.append("ensure_loaded")
        return fallback_status

    async def _fake_call_model(**kwargs):
        call_order.append("call_model")
        captured_history.extend(kwargs.get("conversation_history") or [])

        async def _gen():
            yield {"chunk": "Answer within 512 ctx."}

        return _gen()

    with patch(
        "services.local_model_service.local_model_service.ensure_loaded",
        side_effect=_fake_ensure_loaded,
    ), patch(
        "services.local_model_service.local_model_service.get_status",
        return_value=fallback_status,
    ), patch(
        "services.local_model_service.local_model_service.call_model",
        side_effect=_fake_call_model,
    ):
        resp = test_app.post(
            "/api/v1/ai-chat/",
            json={
                "prompt": "Summarize our latest discussion.",
                "session_id": session_id,
                "model_id": "local:qwen3-8b",
                "stream": True,
            },
        )

    assert resp.status_code == 200, resp.text
    assert call_order == ["ensure_loaded", "call_model"]

    events = [
        json.loads(line[len("data: "):])
        for line in resp.text.splitlines()
        if line.startswith("data: ") and line != "data: [DONE]"
    ]
    early_meta_events = [e for e in events if e.get("is_final") is False and "metadata" in e]
    final_meta_events = [e for e in events if e.get("is_final") is True and "metadata" in e]
    assert len(early_meta_events) == 1
    assert len(final_meta_events) == 1

    meta = final_meta_events[0]["metadata"]
    assert meta["context_budget"]["n_ctx"] == 512
    assert meta["trimmed_messages_count"] > 0
    assert len(captured_history) < 12
    assert meta["cpu_fallback"] is True
    assert meta["n_ctx_reduced"] is True
    assert meta["runtime_info"]["cpu_fallback"] is True
    assert "CUDA out of memory" in meta["runtime_warning"]

    # Verify metadata was persisted on the assistant message in MongoDB
    async def _get_last_assistant():
        msgs = []
        async for m in db_proxy["messages"].find({"session_id": session_id, "message_type": "assistant"}):
            msgs.append(m)
        return msgs[-1]

    saved = asyncio.get_event_loop().run_until_complete(_get_last_assistant())
    assert saved["metadata"]["context_budget"]["n_ctx"] == 512
    assert saved["metadata"]["cpu_fallback"] is True
    assert saved["metadata"]["trimmed_messages_count"] > 0
