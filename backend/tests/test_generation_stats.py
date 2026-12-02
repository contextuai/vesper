import types
import pytest

from routers.ai_chat import _compute_generation_stats
from services.local_model_service import LocalModelService
from services.ollama_service import OllamaService


def test_compute_generation_stats_prefers_exact_llama_timings():
    stats = _compute_generation_stats(
        stream_start=100.0,
        first_token_at=100.4,
        stream_end=103.0,
        full_text="Hello world response",
        timings={
            "predicted_n": 120,
            "predicted_ms": 2500.0,
            "predicted_per_second": 48.26,
            "prompt_ms": 380.0,
        },
        tokens_used={"input_tokens": 20, "output_tokens": 118, "total_tokens": 138},
    )

    assert stats["tokens_per_second"] == 48.3
    assert stats["output_tokens"] == 120
    assert stats["tokens_estimated"] is False
    assert stats["ttft_ms"] == 400
    assert stats["total_time_ms"] == 3000


def test_compute_generation_stats_uses_usage_when_timings_absent():
    stats = _compute_generation_stats(
        stream_start=10.0,
        first_token_at=10.5,
        stream_end=12.5,
        full_text="Some text from provider",
        tokens_used={"input_tokens": 15, "output_tokens": 80, "total_tokens": 95},
    )

    assert stats["output_tokens"] == 80
    assert stats["tokens_estimated"] is False
    assert stats["tokens_per_second"] == 40.0
    assert stats["ttft_ms"] == 500
    assert stats["total_time_ms"] == 2500


def test_compute_generation_stats_fallback_estimates_from_chars():
    # 40 chars combined -> ~10 estimated tokens over 2.0s generation = 5.0 tok/s
    stats = _compute_generation_stats(
        stream_start=50.0,
        first_token_at=50.25,
        stream_end=52.25,
        full_text="a" * 30,
        full_thinking="b" * 10,
    )

    assert stats["output_tokens"] == 10
    assert stats["tokens_estimated"] is True
    assert stats["tokens_per_second"] == 5.0
    assert stats["ttft_ms"] == 250
    assert stats["total_time_ms"] == 2250


def test_compute_generation_stats_empty_output_returns_empty_dict():
    stats = _compute_generation_stats(
        stream_start=1.0,
        first_token_at=None,
        stream_end=2.0,
        full_text="",
        full_thinking="",
    )
    assert stats == {}


@pytest.mark.asyncio
async def test_local_stream_call_model_handles_empty_choices_and_forwards_timings(monkeypatch):
    service = LocalModelService()

    async def fake_stream_chat_completion(**kwargs):
        yield {"choices": [{"delta": {"content": "Hello "}}]}
        yield {
            "choices": [{"delta": {"content": "world"}}],
            "timings": {
                "predicted_n": 2,
                "predicted_ms": 50.0,
                "predicted_per_second": 40.0,
                "prompt_ms": 120.0,
            },
        }
        # OpenAI stream_options.include_usage trailing chunk has choices: []
        yield {
            "choices": [],
            "usage": {"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12},
        }

    monkeypatch.setattr(service, "stream_chat_completion", fake_stream_chat_completion)

    chunks = []
    async for item in service._stream_call_model(
        model_id="test-gguf",
        messages=[{"role": "user", "content": "hi"}],
        max_tokens=64,
        temperature=0.7,
    ):
        chunks.append(item)

    assert "".join(c.get("chunk", "") for c in chunks) == "Hello world"
    final = chunks[-1]
    assert final["is_final"] is True
    assert final["timings"]["predicted_per_second"] == 40.0
    assert final["timings"]["predicted_n"] == 2
    assert final["tokens_used"] == {
        "input_tokens": 10,
        "output_tokens": 2,
        "total_tokens": 12,
    }


@pytest.mark.asyncio
async def test_ollama_stream_response_emits_exact_timings(monkeypatch):
    svc = OllamaService(base_url="http://localhost:11434")

    class _FakeClient:
        async def chat(self, **kwargs):
            async def _gen():
                yield types.SimpleNamespace(
                    message=types.SimpleNamespace(content="Hi "),
                    done=False,
                )
                yield types.SimpleNamespace(
                    message=types.SimpleNamespace(content="there"),
                    done=True,
                    prompt_eval_count=12,
                    eval_count=50,
                    eval_duration=1_000_000_000,  # 1s in ns -> 50.0 tok/s
                    prompt_eval_duration=200_000_000,  # 200ms
                )
            return _gen()

    svc._client = _FakeClient()

    chunks = []
    async for item in svc._stream_response(
        ollama_model="llama3.2",
        messages=[{"role": "user", "content": "hi"}],
        options={"temperature": 0.7, "num_predict": 64},
        model_id="ollama:llama3.2",
    ):
        chunks.append(item)

    final = chunks[-1]
    assert final["is_final"] is True
    assert final["timings"]["predicted_n"] == 50
    assert final["timings"]["predicted_per_second"] == 50.0
    assert final["timings"]["prompt_ms"] == 200.0
    assert final["tokens_used"]["output_tokens"] == 50
