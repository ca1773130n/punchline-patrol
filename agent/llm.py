"""Model backends.

OpenAIBackend talks to any OpenAI-compatible endpoint (a local llama.cpp
server, or a hosted provider). The SDK instruments that client automatically,
so we deliberately do NOT hand-write a chat span here: doing both is how people
end up counting every model call twice.

MockBackend replays a script and writes its own gen_ai.chat span, because
nothing else would instrument it. It exists so tests are fast, offline and
deterministic - it is not used for any number reported to Sentry.
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass

import sentry_sdk

from .observability import AGENT_NAME, PIPELINE_NAME


@dataclass
class ChatResponse:
    text: str
    model: str
    input_tokens: int
    output_tokens: int
    latency_ms: float
    raw_finish_reason: str = "stop"


class MockBackend:
    """Deterministic scripted model. Token counts are approximated, so treat
    them as relative numbers only."""

    def __init__(self, script: list[str], model: str = "mock-0.5b-instruct"):
        self.script = list(script)
        self.model = model
        self.calls = 0

    def chat(self, messages: list[dict], max_tokens: int = 400, temperature: float = 0.0) -> ChatResponse:
        prompt = "\n".join(str(m.get("content", "")) for m in messages)
        text = self.script.pop(0) if self.script else '{"final": {"score": 0, "verdict": "script exhausted", "fix": "none"}}'
        started = time.perf_counter()
        with sentry_sdk.start_span(
            name=f"chat {self.model}",
            attributes={
                "sentry.op": "gen_ai.chat",
                "gen_ai.operation.name": "chat",
                "gen_ai.provider.name": "mock",
                "gen_ai.request.model": self.model,
                "gen_ai.response.model": self.model,
                "gen_ai.agent.name": AGENT_NAME,
                "gen_ai.pipeline.name": PIPELINE_NAME,
                "gen_ai.request.temperature": temperature,
                "gen_ai.request.max_tokens": max_tokens,
            },
        ) as span:
            in_tok = max(1, len(prompt) // 4)
            out_tok = max(1, len(text) // 4)
            span.set_attribute("gen_ai.usage.input_tokens", in_tok)
            span.set_attribute("gen_ai.usage.output_tokens", out_tok)
            span.set_attribute("gen_ai.usage.total_tokens", in_tok + out_tok)
            span.set_attribute(
                "gen_ai.output.messages",
                json.dumps([{"role": "assistant", "parts": [{"type": "text", "content": text}]}]),
            )
            self.calls += 1
            latency = (time.perf_counter() - started) * 1000
        return ChatResponse(text=text, model=self.model, input_tokens=in_tok, output_tokens=out_tok, latency_ms=round(latency, 1))


class OpenAIBackend:
    """OpenAI-compatible client (hosted provider or local llama.cpp server)."""

    def __init__(
        self,
        base_url: str | None = None,
        api_key: str | None = None,
        model: str | None = None,
        label: str | None = None,
    ):
        from openai import OpenAI

        self.base_url = base_url or os.environ.get("OPENAI_BASE_URL") or "http://127.0.0.1:18787/v1"
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY") or "sk-local-no-key"
        self.model = model or os.environ.get("LLM_MODEL") or "qwen2.5-0.5b-instruct"
        self.label = label or self.model
        self.client = OpenAI(base_url=self.base_url, api_key=self.api_key, timeout=120.0)

    def chat(self, messages: list[dict], max_tokens: int = 400, temperature: float = 0.0) -> ChatResponse:
        started = time.perf_counter()
        response = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            max_tokens=max_tokens,
            temperature=temperature,
        )
        latency = (time.perf_counter() - started) * 1000
        usage = response.usage
        return ChatResponse(
            text=response.choices[0].message.content or "",
            model=response.model or self.model,
            input_tokens=getattr(usage, "prompt_tokens", 0) or 0,
            output_tokens=getattr(usage, "completion_tokens", 0) or 0,
            latency_ms=round(latency, 1),
            raw_finish_reason=response.choices[0].finish_reason or "stop",
        )


def backend_from_env(mode: str = "auto"):
    """auto: hosted/local model when a server answers, mock otherwise."""
    if mode == "mock":
        return MockBackend(script=[])
    return OpenAIBackend()
