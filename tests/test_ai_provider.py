from __future__ import annotations

import json
from types import SimpleNamespace

import httpx
import pytest

from app.config import AiTarget, Settings
from app.services import ai_provider


@pytest.mark.asyncio
async def test_ollama_provider_planner_and_streaming(monkeypatch) -> None:
    fake_settings = SimpleNamespace(
        ai_provider="ollama",
        ai_model="qwen3.5:9b",
        ai_base_url="http://localhost:11434/v1",
        ai_api_key="",
        groq_api_key="",
        openai_api_key="",
        gemini_api_key="",
        ollama_base_url="http://localhost:11434",
        ollama_model="qwen3.5:9b",
        ollama_think=False,
        ollama_num_ctx=16384,
        ai_auto_fallback_local=True,
        cloud_ai_configured=False,
        local_ai_configured=True,
        resolved_ai_api_key="ollama",
        resolve_ai_target=lambda profile="auto": AiTarget(
            profile="local",
            provider="ollama",
            model="qwen3.5:9b",
            base_url="http://localhost:11434",
            api_key="ollama",
        ),
    )
    monkeypatch.setattr(ai_provider, "get_settings", lambda: fake_settings)

    captured_payload: dict = {}

    class FakeStreamResp:
        def raise_for_status(self) -> None:
            return None

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def aiter_lines(self):
            yield json.dumps({"message": {"content": "Hello "}, "done": False})
            yield json.dumps({"message": {"content": "from Ollama!"}, "done": True})

    class FakeAsyncClient:
        def __init__(self, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def post(self, url, json=None):
            captured_payload["url"] = url
            captured_payload["json"] = json
            req = httpx.Request("POST", url)
            return httpx.Response(
                200,
                json={
                    "message": {
                        "content": '{"intent_summary":"Greet user","action":"chat","conversational_reply":"Hi there!"}'
                    }
                },
                request=req,
            )

        def stream(self, method, url, json=None):
            return FakeStreamResp()

    monkeypatch.setattr(httpx, "AsyncClient", FakeAsyncClient)

    res = await ai_provider.select_operation_with_llm(
        system_prompt="SYS",
        user_prompt="Hi",
    )
    assert captured_payload["url"] == "http://localhost:11434/api/chat"
    assert captured_payload["json"]["think"] is False
    assert captured_payload["json"]["options"]["num_ctx"] == 16384
    assert res.decision.action == "chat"

    chunks = []
    async for delta in ai_provider.stream_text_response(system_prompt="SYS", user_prompt="Hi"):
        chunks.append(delta)
    assert "".join(chunks) == "Hello from Ollama!"


def test_settings_dual_target_switching() -> None:
    s = Settings(
        ai_third_party_enabled=True,
        ai_provider="groq",
        ai_model="openai/gpt-oss-120b",
        ai_api_key="gsk_dummy",
        ollama_model="qwen3.5:9b",
        ollama_base_url="http://localhost:11434",
    )
    assert s.cloud_ai_configured is True
    assert s.local_ai_configured is True
    assert s.resolve_ai_target("auto").profile == "local"
    assert s.resolve_ai_target("auto").provider == "ollama"
    assert s.resolve_ai_target("cloud").provider == "groq"
    assert s.resolve_ai_target("local").provider == "ollama"
    assert s.resolve_ai_target("local").model == "qwen3.5:9b"


@pytest.mark.asyncio
async def test_third_party_llm_disabled_by_env_flag(monkeypatch) -> None:
    s = Settings(
        ai_third_party_enabled=False,
        ai_default_profile="cloud",
        ai_provider="groq",
        ai_model="openai/gpt-oss-120b",
        ai_api_key="gsk_dummy",
        groq_api_key="gsk_dummy",
        ollama_model="gemma4:12b-mlx",
        ollama_base_url="http://localhost:11434",
    )
    assert s.cloud_ai_configured is False
    assert s.local_ai_configured is True
    assert s.resolve_ai_target("auto").provider == "ollama"
    assert s.resolve_ai_target("cloud").provider == "ollama"
    assert s.resolve_ai_target("local").model == "gemma4:12b-mlx"

    monkeypatch.setattr(ai_provider, "get_settings", lambda: s)
    cloud_target = AiTarget(
        profile="cloud",
        provider="groq",
        model="openai/gpt-oss-120b",
        base_url="https://api.groq.com/openai/v1",
        api_key="gsk_dummy",
    )
    with pytest.raises(ai_provider.AIProviderError, match="AI_THIRD_PARTY_ENABLED=false"):
        await ai_provider._invoke_planner_target(
            target=cloud_target,
            system_prompt="SYS",
            messages=[{"role": "user", "content": "Hi"}],
        )
    with pytest.raises(ai_provider.AIProviderError, match="AI_THIRD_PARTY_ENABLED=false"):
        async for _ in ai_provider._stream_target_text(
            target=cloud_target,
            system_prompt="SYS",
            messages=[{"role": "user", "content": "Hi"}],
        ):
            pass


@pytest.mark.asyncio
async def test_cloud_rate_limit_automatically_falls_back_to_local(monkeypatch) -> None:
    s = Settings(
        ai_third_party_enabled=True,
        ai_provider="groq",
        ai_model="openai/gpt-oss-120b",
        ai_api_key="gsk_dummy",
        ollama_model="qwen3.5:9b",
        ollama_base_url="http://localhost:11434",
        ai_auto_fallback_local=True,
    )
    monkeypatch.setattr(ai_provider, "get_settings", lambda: s)

    calls: list[str] = []

    async def fake_invoke(*, target, system_prompt, messages):
        calls.append(target.profile)
        if target.profile == "cloud":
            raise ai_provider.AIRateLimitError("Error code: 429 - Rate limit reached")
        return ai_provider.PlannerCallResult(
            decision=ai_provider.OperationSelectionDecision(
                intent_summary="Greet",
                action="chat",
                conversational_reply="Local fallback reply!",
            ),
            profile="local",
            provider="ollama",
            model="qwen3.5:9b",
            message_count=2,
            estimated_input_tokens=20,
            estimated_output_tokens=15,
            retry_count=0,
            duration_ms=50,
        )

    monkeypatch.setattr(ai_provider, "_invoke_planner_target", fake_invoke)

    res = await ai_provider.select_operation_with_llm(
        system_prompt="SYS",
        user_prompt="Hi",
        ai_profile="cloud",
    )
    assert calls == ["cloud", "local"]
    assert res.profile == "local"
    assert res.provider == "ollama"
    assert res.fallback_used is True
    assert "429" in (res.fallback_reason or "")


@pytest.mark.asyncio
async def test_stream_rate_limit_automatically_falls_back_to_local(monkeypatch) -> None:
    s = Settings(
        ai_third_party_enabled=True,
        ai_provider="groq",
        ai_model="openai/gpt-oss-120b",
        ai_api_key="gsk_dummy",
        ollama_model="qwen3.5:9b",
        ollama_base_url="http://localhost:11434",
        ai_auto_fallback_local=True,
    )
    monkeypatch.setattr(ai_provider, "get_settings", lambda: s)

    async def fake_stream_target(*, target, system_prompt, messages):
        if target.profile == "cloud":
            raise ai_provider.AIRateLimitError("429 Too Many Requests")
        yield "Streamed "
        yield "from local."

    monkeypatch.setattr(ai_provider, "_stream_target_text", fake_stream_target)

    out = []
    async for delta in ai_provider.stream_text_response(
        system_prompt="SYS", user_prompt="Summarize", ai_profile="cloud"
    ):
        out.append(delta)
    assert "".join(out) == "Streamed from local."
