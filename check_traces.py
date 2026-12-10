"""Check that a run produces the trace the challenge asks for.

Asserts, from captured spans:
  * one invoke_agent span per agent run
  * chat spans with real token usage (model calls)
  * execute_tool spans with tool name + arguments, and error status on failures
  * a conversation id on every AI span (needed for the Conversations view)

    python check_traces.py            # offline, mock backend
    python check_traces.py --live     # against the local llama.cpp server

Exit code 0 means every required element was present.
"""

from __future__ import annotations

import argparse
import sys

from agent.agent import PunchlinePatrol
from agent.capture import MemoryTransport, attr, summarise
from agent.llm import MockBackend, OpenAIBackend
from agent.observability import init_sentry

MOCK_SCRIPT = [
    '{"thought": "rubric", "tool": "get_rubric", "args": {"style": "one-liner"}}',
    '{"thought": "duplicates", "tool": "find_similar_jokes", "args": {"text": "A printer that only talks to the paper tray."}}',
    '{"thought": "score", "tool": "compute_score", "args": {"style": "one-liner", "components": {"surprise": "8/10", "wordplay": 6, "brevity": 9}}}',
    '{"thought": "numbers only", "tool": "compute_score", "args": {"style": "one-liner", "components": {"surprise": 8, "wordplay": 6, "brevity": 9}}}',
    '{"final": {"score": 7.7, "verdict": "Familiar office twist, clean delivery.", "fix": "Drop the second sentence to three words."}}',
]


def check(scenario: str, live: bool) -> tuple[bool, list[str]]:
    checks: list[str] = []
    ok = True
    transport = MemoryTransport()
    init_sentry(transport=transport)
    llm = OpenAIBackend() if live else MockBackend(script=MOCK_SCRIPT)
    agent = PunchlinePatrol(llm, profile="v2", scenario=scenario)
    agent.evaluate(
        "I told my printer we should see other people. Now it only speaks to the paper tray.",
        conversation_id="conv_check",
        user={"id": "check-user"},
    )
    import sentry_sdk

    sentry_sdk.flush(timeout=5)

    spans = transport.gen_ai_spans()
    by_op: dict[str, list[dict]] = {}
    for span in spans:
        op = attr(span, "gen_ai.operation.name") or attr(span, "sentry.op") or "?"
        by_op.setdefault(op, []).append(span)

    def record(passed: bool, message: str) -> None:
        nonlocal ok
        ok = ok and passed
        checks.append(("PASS " if passed else "FAIL ") + message)

    record(bool(by_op.get("invoke_agent")), f"invoke_agent span present ({len(by_op.get('invoke_agent', []))})")

    chats = by_op.get("chat", [])
    with_tokens = [s for s in chats if (attr(s, "gen_ai.usage.input_tokens") or 0) > 0 and (attr(s, "gen_ai.usage.output_tokens") or 0) > 0]
    record(bool(chats), f"model call spans present ({len(chats)})")
    record(len(with_tokens) == len(chats) and bool(chats), f"every model call carries input/output tokens ({len(with_tokens)}/{len(chats)})")
    record(any(attr(s, "gen_ai.request.model") for s in chats), "model calls name the requested model")

    tools = by_op.get("execute_tool", [])
    record(bool(tools), f"tool call spans present ({len(tools)})")
    record(all(attr(s, "gen_ai.tool.name") for s in tools), "every tool span names the tool")
    record(all(attr(s, "gen_ai.tool.call.arguments") is not None for s in tools), "every tool span records its arguments")
    errored = [s for s in tools if s.get("status") == "error"]
    record(bool(errored), f"a failed tool call is an error span ({len(errored)})")
    record(all(attr(s, "error.type") for s in errored), "failed tool spans carry error.type")

    conv_ids = {attr(s, "gen_ai.conversation.id") for s in spans if attr(s, "gen_ai.conversation.id")}
    record(("conv_check" in conv_ids), f"conversation id reaches the AI spans ({sorted(conv_ids)})")

    summary = summarise(transport)
    totals = summary["totals"]
    checks.append(f"     totals: {totals['model_calls']} model calls, {totals['tool_calls']} tool calls "
                  f"({totals['failed_tool_calls']} failed), {totals['input_tokens']} in / {totals['output_tokens']} out tokens, "
                  f"{totals['llm_latency_ms']}ms in model calls")
    return ok, checks


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scenario", default="clean", choices=["clean", "stale-index", "flaky-index"])
    parser.add_argument("--live", action="store_true", help="use the local model server instead of the mock")
    args = parser.parse_args(argv)

    ok, lines = check(args.scenario, args.live)
    print("\n".join(lines))
    print("\nRESULT:", "OK - trace contract satisfied" if ok else "MISSING ELEMENTS")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
