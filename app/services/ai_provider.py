from __future__ import annotations

import json
import re
import time
from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Any, Literal

from pydantic import BaseModel, Field

from app.config import AiTarget, get_settings
from app.services.context_manager import estimate_messages_tokens, estimate_tokens


class AIProviderError(RuntimeError):
    """Raised when the configured LLM provider is missing credentials or fails."""


class AIRateLimitError(AIProviderError):
    """Raised when a third-party AI provider rejects a request due to rate/quota limits."""


def is_rate_limit_error(exc: Exception) -> bool:
    status_code = getattr(exc, "status_code", None)
    if status_code == 429:
        return True
    response = getattr(exc, "response", None)
    if response is not None and getattr(response, "status_code", None) == 429:
        return True
    msg = str(exc).lower()
    return any(
        token in msg
        for token in (
            "429",
            "rate limit",
            "rate_limit",
            "too many requests",
            "tokens per day",
            "tokens per minute",
            "insufficient_quota",
            "resource_exhausted",
            "quota exceeded",
        )
    )


class OperationSelectionDecision(BaseModel):
    intent_summary: str = Field(..., min_length=1)
    action: Literal["execute", "discover", "clarify", "unsupported", "chat", "done"]
    selected_operation_id: str | None = None
    discovery_query: str | None = None
    path_params: dict[str, Any] = Field(default_factory=dict)
    query_params: dict[str, Any] = Field(default_factory=dict)
    continue_chain: bool = False
    clarification_question: str | None = None
    conversational_reply: str | None = None
    reason: str = ""


@dataclass(slots=True)
class PlannerCallResult:
    decision: OperationSelectionDecision
    profile: Literal["cloud", "local"]
    provider: str
    model: str
    message_count: int
    estimated_input_tokens: int
    estimated_output_tokens: int
    retry_count: int
    duration_ms: int
    fallback_used: bool = False
    fallback_reason: str | None = None
    reasoning_trace: str | None = None
    raw_output_preview: str | None = None
    cached_input_tokens: int = 0
    token_source: Literal["provider", "estimated"] = "estimated"


def _extract_json_object(raw_text: str) -> dict[str, Any]:
    text = raw_text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    match = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if match:
        try:
            parsed = json.loads(match.group(0))
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            pass

    raise AIProviderError("LLM did not return a valid JSON decision object.")


def format_provider_messages(
    *,
    system_prompt: str,
    history_messages: list[dict[str, Any]],
    current_user_content: str,
    use_native_tool_roles: bool = False,
) -> list[dict[str, Any]]:
    """Build ordered provider messages while preserving tool-call / tool-result sequences."""
    formatted: list[dict[str, Any]] = [{"role": "system", "content": system_prompt}]
    pending_tool_call_id: str | None = None
    call_counter = 0

    for msg in history_messages:
        role = msg.get("role", "user")
        content = str(msg.get("content", ""))

        if role == "assistant" and msg.get("type") == "tool_call":
            if use_native_tool_roles:
                call_counter += 1
                call_id = f"call_hist_{call_counter}"
                pending_tool_call_id = call_id
                op_name = "api_lookup"
                try:
                    parsed = json.loads(content)
                    op_name = str(parsed.get("operation_id") or op_name)
                except ValueError:
                    pass
                formatted.append(
                    {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "id": call_id,
                                "type": "function",
                                "function": {"name": op_name, "arguments": content},
                            }
                        ],
                    }
                )
            else:
                formatted.append({"role": "assistant", "content": f"[API_CALL] {content}"})
        elif role == "tool":
            if use_native_tool_roles and pending_tool_call_id is not None:
                formatted.append(
                    {
                        "role": "tool",
                        "tool_call_id": pending_tool_call_id,
                        "content": content,
                    }
                )
                pending_tool_call_id = None
            else:
                formatted.append({"role": "user", "content": f"[API_RESULT] {content}"})
        elif role in ("user", "assistant", "system"):
            pending_tool_call_id = None
            formatted.append({"role": role, "content": content})

    formatted.append({"role": "user", "content": current_user_content})
    return formatted


def _flatten_messages_for_gemini(messages: list[dict[str, Any]]) -> str:
    lines: list[str] = []
    for msg in messages:
        role = msg.get("role", "user").upper()
        if "tool_calls" in msg:
            lines.append(f"[ASSISTANT TOOL_CALL]: {json.dumps(msg['tool_calls'])}")
        else:
            lines.append(f"[{role}]: {msg.get('content', '')}")
    return "\n\n".join(lines)


def _ollama_chat_url(base_url: str) -> str:
    cleaned = (base_url or "http://localhost:11434").strip().rstrip("/")
    if cleaned.endswith("/v1"):
        cleaned = cleaned[:-3].rstrip("/")
    return f"{cleaned}/api/chat"


async def _invoke_planner_target(
    *,
    target: AiTarget,
    system_prompt: str,
    messages: list[dict[str, Any]],
) -> PlannerCallResult:
    settings = get_settings()
    if target.provider != "ollama" and not getattr(settings, "ai_third_party_enabled", True):
        raise AIProviderError(
            "Third-party cloud LLMs are disabled (AI_THIRD_PARTY_ENABLED=false)."
        )
    if target.provider != "ollama" and not target.api_key.strip():
        raise AIProviderError(
            f"Missing API key for AI provider '{target.provider}'. Set AI_API_KEY or provider key in .env."
        )

    est_in = estimate_messages_tokens(messages)
    start_ns = time.perf_counter_ns()
    last_exc: Exception | None = None

    for attempt in range(2):
        reasoning_text: str | None = None
        provider_in_tokens: int | None = None
        provider_out_tokens: int | None = None
        cached_in_tokens = 0
        try:
            if target.provider == "ollama":
                import httpx

                url = _ollama_chat_url(target.base_url)
                payload = {
                    "model": target.model,
                    "stream": False,
                    "think": settings.ollama_think,
                    "format": "json",
                    "options": {
                        "num_ctx": settings.ollama_num_ctx,
                        "temperature": 0.0,
                    },
                    "messages": messages,
                }
                async with httpx.AsyncClient(timeout=httpx.Timeout(90.0)) as client:
                    resp = await client.post(url, json=payload)
                    resp.raise_for_status()
                    resp_json = resp.json()
                    msg_obj = resp_json.get("message") or {}
                    content = msg_obj.get("content") or "{}"
                    raw_thinking = msg_obj.get("thinking")
                    if raw_thinking:
                        reasoning_text = str(raw_thinking)[:3000]
                    if isinstance(resp_json.get("prompt_eval_count"), int):
                        provider_in_tokens = resp_json["prompt_eval_count"]
                    if isinstance(resp_json.get("eval_count"), int):
                        provider_out_tokens = resp_json["eval_count"]
            elif target.provider in ("groq", "openai", "openai_compatible"):
                from openai import AsyncOpenAI

                base_url = target.base_url or (
                    "https://api.groq.com/openai/v1" if target.provider == "groq" else None
                )
                client = AsyncOpenAI(api_key=target.api_key, base_url=base_url)
                kwargs: dict[str, Any] = {
                    "model": target.model,
                    "temperature": 0.0,
                    "response_format": {"type": "json_object"},
                    "messages": messages,
                }
                if (
                    target.provider == "openai_compatible"
                    and base_url
                    and "11434" in base_url
                    and not settings.ollama_think
                ):
                    kwargs["reasoning_effort"] = "none"
                resp = await client.chat.completions.create(**kwargs)
                choice_msg = resp.choices[0].message
                content = choice_msg.content or "{}"
                raw_reasoning = getattr(choice_msg, "reasoning_content", None) or getattr(
                    choice_msg, "reasoning", None
                )
                if raw_reasoning:
                    reasoning_text = str(raw_reasoning)[:3000]
                usage = getattr(resp, "usage", None)
                if usage is not None:
                    if getattr(usage, "prompt_tokens", None) is not None:
                        provider_in_tokens = int(usage.prompt_tokens)
                    if getattr(usage, "completion_tokens", None) is not None:
                        provider_out_tokens = int(usage.completion_tokens)
                    details = getattr(usage, "prompt_tokens_details", None)
                    if details is not None and getattr(details, "cached_tokens", None) is not None:
                        cached_in_tokens = int(details.cached_tokens)
            elif target.provider == "gemini":
                from google import genai
                from google.genai import types

                client = genai.Client(api_key=target.api_key)
                flattened = _flatten_messages_for_gemini(messages[1:])
                resp = await client.aio.models.generate_content(
                    model=target.model,
                    contents=flattened,
                    config=types.GenerateContentConfig(
                        system_instruction=system_prompt,
                        temperature=0.0,
                        response_mime_type="application/json",
                    ),
                )
                content = resp.text or "{}"
                usage_meta = getattr(resp, "usage_metadata", None)
                if usage_meta is not None:
                    if getattr(usage_meta, "prompt_token_count", None) is not None:
                        provider_in_tokens = int(usage_meta.prompt_token_count)
                    if getattr(usage_meta, "candidates_token_count", None) is not None:
                        provider_out_tokens = int(usage_meta.candidates_token_count)
                    if getattr(usage_meta, "cached_content_token_count", None) is not None:
                        cached_in_tokens = int(usage_meta.cached_content_token_count)
            else:
                raise AIProviderError(f"Unsupported AI provider: {target.provider}")

            data = _extract_json_object(content)
            decision = OperationSelectionDecision.model_validate(data)
            duration_ms = max(1, (time.perf_counter_ns() - start_ns) // 1_000_000)
            used_provider_tokens = provider_in_tokens is not None and provider_out_tokens is not None
            return PlannerCallResult(
                decision=decision,
                profile=target.profile,
                provider=target.provider,
                model=target.model,
                message_count=len(messages),
                estimated_input_tokens=provider_in_tokens if provider_in_tokens is not None else est_in,
                estimated_output_tokens=(
                    provider_out_tokens if provider_out_tokens is not None else estimate_tokens(content)
                ),
                retry_count=attempt,
                duration_ms=duration_ms,
                reasoning_trace=reasoning_text,
                raw_output_preview=content[:2000] if content else None,
                cached_input_tokens=cached_in_tokens,
                token_source="provider" if used_provider_tokens else "estimated",
            )
        except Exception as exc:
            if is_rate_limit_error(exc):
                raise AIRateLimitError(f"{target.provider} rate limit reached: {exc}") from exc
            last_exc = exc
            if attempt == 0:
                continue

    raise AIProviderError(f"{target.provider} request failed after retry: {last_exc}") from last_exc


async def select_operation_with_llm(
    *,
    system_prompt: str,
    user_prompt: str,
    history_messages: list[dict[str, Any]] | None = None,
    ai_profile: Literal["auto", "cloud", "local"] = "auto",
    model_override: str | None = None,
) -> PlannerCallResult:
    """Select an operation using the requested profile, auto-falling back to local on cloud 429."""
    settings = get_settings()
    messages = format_provider_messages(
        system_prompt=system_prompt,
        history_messages=history_messages or [],
        current_user_content=user_prompt,
    )
    target = settings.resolve_ai_target(ai_profile)
    if model_override and target.profile == "local":
        target = AiTarget(
            profile=target.profile,
            provider=target.provider,
            model=model_override,
            base_url=target.base_url,
            api_key=target.api_key,
        )

    try:
        return await _invoke_planner_target(
            target=target,
            system_prompt=system_prompt,
            messages=messages,
        )
    except AIRateLimitError as exc:
        if (
            target.profile == "cloud"
            and settings.ai_auto_fallback_local
            and settings.local_ai_configured
        ):
            local_target = settings.resolve_ai_target("local")
            res = await _invoke_planner_target(
                target=local_target,
                system_prompt=system_prompt,
                messages=messages,
            )
            res.fallback_used = True
            res.fallback_reason = str(exc)[:300]
            return res
        raise


async def _stream_target_text(
    *,
    target: AiTarget,
    system_prompt: str,
    messages: list[dict[str, Any]],
    telemetry_out: dict[str, Any] | None = None,
) -> AsyncIterator[str]:
    settings = get_settings()
    if target.provider != "ollama" and not getattr(settings, "ai_third_party_enabled", True):
        raise AIProviderError(
            "Third-party cloud LLMs are disabled (AI_THIRD_PARTY_ENABLED=false)."
        )
    if target.provider != "ollama" and not target.api_key.strip():
        raise AIProviderError(
            f"Missing API key for AI provider '{target.provider}'. Set AI_API_KEY or provider key in .env."
        )

    if target.provider == "ollama":
        import httpx

        url = _ollama_chat_url(target.base_url)
        payload = {
            "model": target.model,
            "stream": True,
            "think": settings.ollama_think,
            "options": {
                "num_ctx": settings.ollama_num_ctx,
                "temperature": 0.2,
            },
            "messages": messages,
        }
        try:
            async with httpx.AsyncClient(timeout=httpx.Timeout(120.0)) as client:
                async with client.stream("POST", url, json=payload) as resp:
                    resp.raise_for_status()
                    async for line in resp.aiter_lines():
                        if not line.strip():
                            continue
                        chunk = json.loads(line)
                        if chunk.get("done") and telemetry_out is not None:
                            if isinstance(chunk.get("prompt_eval_count"), int):
                                telemetry_out["input_tokens"] = chunk["prompt_eval_count"]
                                telemetry_out["token_source"] = "provider"
                            if isinstance(chunk.get("eval_count"), int):
                                telemetry_out["output_tokens"] = chunk["eval_count"]
                        delta = (chunk.get("message") or {}).get("content")
                        if delta:
                            yield delta
        except Exception as exc:
            if is_rate_limit_error(exc):
                raise AIRateLimitError(f"Ollama rate limit: {exc}") from exc
            raise AIProviderError(f"Ollama streaming failed: {exc}") from exc
        return

    if target.provider in ("groq", "openai", "openai_compatible"):
        from openai import AsyncOpenAI

        base_url = target.base_url or (
            "https://api.groq.com/openai/v1" if target.provider == "groq" else None
        )
        client = AsyncOpenAI(api_key=target.api_key, base_url=base_url)
        try:
            kwargs: dict[str, Any] = {
                "model": target.model,
                "temperature": 0.2,
                "stream": True,
                "messages": messages,
            }
            if (
                target.provider == "openai_compatible"
                and base_url
                and "11434" in base_url
                and not settings.ollama_think
            ):
                kwargs["reasoning_effort"] = "none"
            stream = await client.chat.completions.create(**kwargs)
            async for chunk in stream:
                if chunk.choices and chunk.choices[0].delta.content:
                    yield chunk.choices[0].delta.content
        except Exception as exc:
            if is_rate_limit_error(exc):
                raise AIRateLimitError(f"{target.provider} rate limit reached: {exc}") from exc
            raise AIProviderError(f"{target.provider} streaming failed: {exc}") from exc
        return

    if target.provider == "gemini":
        from google import genai
        from google.genai import types

        client = genai.Client(api_key=target.api_key)
        flattened = _flatten_messages_for_gemini(messages[1:])
        try:
            async for chunk in await client.aio.models.generate_content_stream(
                model=target.model,
                contents=flattened,
                config=types.GenerateContentConfig(
                    system_instruction=system_prompt,
                    temperature=0.2,
                ),
            ):
                if chunk.text:
                    yield chunk.text
        except Exception as exc:
            if is_rate_limit_error(exc):
                raise AIRateLimitError(f"Gemini rate limit reached: {exc}") from exc
            raise AIProviderError(f"Gemini streaming failed: {exc}") from exc
        return

    raise AIProviderError(f"Unsupported AI provider: {target.provider}")


async def stream_text_response(
    *,
    system_prompt: str,
    user_prompt: str,
    history_messages: list[dict[str, Any]] | None = None,
    ai_profile: Literal["auto", "cloud", "local"] = "auto",
    model_override: str | None = None,
    telemetry_out: dict[str, Any] | None = None,
) -> AsyncIterator[str]:
    """Stream natural-language response chunks using the configured or fallback target."""
    settings = get_settings()
    messages = format_provider_messages(
        system_prompt=system_prompt,
        history_messages=history_messages or [],
        current_user_content=user_prompt,
    )
    target = settings.resolve_ai_target(ai_profile)
    if model_override and target.profile == "local":
        target = AiTarget(
            profile=target.profile,
            provider=target.provider,
            model=model_override,
            base_url=target.base_url,
            api_key=target.api_key,
        )
    yielded_any = False

    stream_kwargs: dict[str, Any] = {
        "target": target,
        "system_prompt": system_prompt,
        "messages": messages,
    }
    if telemetry_out is not None:
        stream_kwargs["telemetry_out"] = telemetry_out

    try:
        async for delta in _stream_target_text(**stream_kwargs):
            yielded_any = True
            yield delta
    except AIRateLimitError:
        if (
            not yielded_any
            and target.profile == "cloud"
            and settings.ai_auto_fallback_local
            and settings.local_ai_configured
        ):
            local_target = settings.resolve_ai_target("local")
            stream_kwargs["target"] = local_target
            async for delta in _stream_target_text(**stream_kwargs):
                yield delta
            return
        raise
