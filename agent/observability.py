"""Sentry setup and the two span shapes this agent uses.

Follows the Python manual instrumentation contract for SDK 3.x:
  invoke_agent <Agent Name>   gen_ai.invoke_agent   (one per agent run)
  execute_tool <tool name>    gen_ai.execute_tool   (one per tool execution)
Model calls are ``chat <model>`` spans, created by the SDK's OpenAI
integration - see agent/llm.py.
"""

from __future__ import annotations

import json
import os
from contextlib import contextmanager
from typing import Any, Iterator

import sentry_sdk

AGENT_NAME = "Punchline Patrol"
PIPELINE_NAME = "punchline-patrol"
FAKE_DSN = "https://00000000000000000000000000000000@o0.ingest.sentry.io/1"


def init_sentry(transport=None, traces_sample_rate: float = 1.0):
    """Initialise the SDK once per process.

    - With SENTRY_DSN set, spans go to Sentry.
    - Without it, spans are produced against a throwaway DSN and kept in
      process memory (agent.capture.MemoryTransport) so they can be inspected
      and asserted in tests. Nothing is sent anywhere.
    """
    from .capture import DiscardTransport, MemoryTransport

    dsn = os.environ.get("SENTRY_DSN") or FAKE_DSN
    if transport is None and dsn == FAKE_DSN:
        if os.environ.get("SENTRY_KEEP_SPANS", "1") == "0":
            transport = DiscardTransport()
        else:
            transport = MemoryTransport()

    sentry_sdk.init(
        dsn=dsn,
        traces_sample_rate=traces_sample_rate,
        environment=os.environ.get("SENTRY_ENVIRONMENT", "local-demo"),
        release=os.environ.get("SENTRY_RELEASE") or None,
        transport=transport,
        # Agent Tracing wants prompts and completions for the Conversations view.
        data_collection={"gen_ai": {"inputs": True, "outputs": True}},
    )
    return transport


def begin_session(conversation_id: str | None, user: dict | None = None) -> None:
    """Group every AI span of a chat session into one Sentry Conversation."""
    if conversation_id:
        import sentry_sdk.ai as sdk_ai

        sdk_ai.set_conversation_id(conversation_id)
    if user:
        sentry_sdk.set_user(user)
    sentry_sdk.set_tag("pipeline", PIPELINE_NAME)


def end_session() -> None:
    try:
        sentry_sdk.get_current_scope().remove_conversation_id()
    except Exception:  # pragma: no cover - SDK version differences
        pass


@contextmanager
def agent_span(input_messages: list[dict], tool_names: list[str]) -> Iterator[Any]:
    with sentry_sdk.start_span(
        name=f"invoke_agent {AGENT_NAME}",
        attributes={
            "sentry.op": "gen_ai.invoke_agent",
            "gen_ai.operation.name": "invoke_agent",
            "gen_ai.agent.name": AGENT_NAME,
            "gen_ai.pipeline.name": PIPELINE_NAME,
            "gen_ai.input.messages": json.dumps(input_messages, ensure_ascii=False),
            "gen_ai.tool.definitions": json.dumps(
                [{"name": n} for n in tool_names], ensure_ascii=False
            ),
        },
    ) as span:
        yield span


@contextmanager
def tool_span(tool_name: str, arguments: dict, description: str = "") -> Iterator[Any]:
    with sentry_sdk.start_span(
        name=f"execute_tool {tool_name}",
        attributes={
            "sentry.op": "gen_ai.execute_tool",
            "gen_ai.operation.name": "execute_tool",
            "gen_ai.agent.name": AGENT_NAME,
            "gen_ai.pipeline.name": PIPELINE_NAME,
            "gen_ai.tool.name": tool_name,
            "gen_ai.tool.description": description,
            "gen_ai.tool.call.arguments": json.dumps(arguments, ensure_ascii=False),
        },
    ) as span:
        yield span


def mark_failed(span: Any, exc: BaseException) -> None:
    """A failed tool must be an error span, or it hides in the Tool Errors widget."""
    span.status = "error"
    span.set_attribute("error.type", type(exc).__name__)
    span.set_attribute("sentry.status.message", str(exc)[:200])
    try:
        span.set_attribute("error.type.code", getattr(exc, "code", "tool_error"))
    except Exception:  # pragma: no cover
        pass
