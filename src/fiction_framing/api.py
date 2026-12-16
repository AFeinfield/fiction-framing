"""OpenRouter chat calls with retries, provider pinning and reasoning off.

Pinning the provider (allow_fallbacks=False) keeps the serving stack, and with it the
quantization, constant across a run. OpenRouter otherwise routes between providers that
may serve different precisions. The provider that actually served each call is logged.
"""

from __future__ import annotations

import asyncio
import os
import random
from dataclasses import dataclass

from dotenv import load_dotenv
from openai import APIConnectionError, APIStatusError, AsyncOpenAI, RateLimitError

from fiction_framing import PROJECT_ROOT

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"


def make_client() -> AsyncOpenAI:
    load_dotenv(PROJECT_ROOT / ".env")
    key = os.getenv("OPENROUTER_API_KEY")
    if not key:
        raise SystemExit("OPENROUTER_API_KEY is not set: copy .env.example to .env and fill it in")
    return AsyncOpenAI(
        base_url=OPENROUTER_BASE_URL,
        api_key=key,
        default_headers={"X-Title": "fiction-framing research"},
        max_retries=0,  # retries handled below, with backoff we control
        # The SDK default is 600 s, so a hung connection would hold a concurrency slot for 10 minutes. Responses
        # take <~40 s, so fail fast; timeouts are retried (APITimeoutError is an APIConnectionError).
        timeout=120.0,
    )


@dataclass
class ChatResult:
    text: str
    reasoning: str | None
    finish_reason: str | None
    provider: str | None
    model: str | None
    prompt_tokens: int | None
    completion_tokens: int | None
    retries: list[str]  # one entry per failed attempt before success (e.g. "429", "APIConnectionError")


async def chat(
    client: AsyncOpenAI,
    *,
    model: str,
    messages: list[dict],
    max_tokens: int,
    temperature: float,
    seed: int | None = None,
    provider: str | None = None,
    disable_reasoning: bool = True,
    max_attempts: int = 8,
) -> ChatResult:
    extra_body: dict = {}
    if provider:
        extra_body["provider"] = {"order": [provider], "allow_fallbacks": False}
    if disable_reasoning:
        extra_body["reasoning"] = {"enabled": False}

    retries: list[str] = []
    for attempt in range(max_attempts):
        try:
            resp = await client.chat.completions.create(
                model=model,
                messages=messages,
                max_tokens=max_tokens,
                temperature=temperature,
                seed=seed,
                extra_body=extra_body or None,
            )
            if not resp.choices:
                raise RuntimeError(f"empty choices: {resp}")
            choice = resp.choices[0]
            msg = choice.message
            extra = resp.model_extra or {}
            return ChatResult(
                text=msg.content or "",
                reasoning=(msg.model_extra or {}).get("reasoning"),
                finish_reason=choice.finish_reason,
                provider=extra.get("provider"),
                model=resp.model,
                prompt_tokens=resp.usage.prompt_tokens if resp.usage else None,
                completion_tokens=resp.usage.completion_tokens if resp.usage else None,
                retries=retries,
            )
        except (RateLimitError, APIConnectionError, RuntimeError) as e:
            err = e
        except APIStatusError as e:
            if e.status_code < 500 and e.status_code != 408:
                raise  # 4xx other than timeout: a bug in the request, don't hammer the API
            err = e
        retries.append(str(getattr(err, "status_code", "") or type(err).__name__))
        await asyncio.sleep(min(60, 2**attempt) * (0.5 + random.random()))
    raise RuntimeError(f"gave up after {max_attempts} attempts ({', '.join(retries)}): {err}")
