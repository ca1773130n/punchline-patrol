"""Run Punchline Patrol once and show what the trace contains.

    python run_demo.py --profile v2 --scenario clean
    python run_demo.py --profile v1 --scenario stale-index --joke "..."

With SENTRY_DSN set the spans go to Sentry. Without it they are captured in
memory and summarised here, so the run is inspectable either way.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

from agent.agent import PunchlinePatrol
from agent.capture import MemoryTransport, summarise
from agent.llm import MockBackend, OpenAIBackend
from agent.observability import init_sentry

DEMO_JOKES = [
    "I told my printer we should see other people. Now it only speaks to the paper tray.",
    "My router has one bar of signal and a hundred percent confidence.",
    "I asked my fridge for advice. It said cool down.",
]

MOCK_SCRIPT = [
    '{"thought": "check the rubric", "tool": "get_rubric", "args": {"style": "one-liner"}}',
    '{"thought": "check for duplicates", "tool": "find_similar_jokes", "args": {"text": "I told my printer we should see other people."}}',
    '{"thought": "score it", "tool": "compute_score", "args": {"style": "one-liner", "components": {"surprise": "7/10", "wordplay": 5, "brevity": 8}}}',
    '{"thought": "retry with numbers", "tool": "compute_score", "args": {"style": "one-liner", "components": {"surprise": 7, "wordplay": 5, "brevity": 8}}}',
    '{"final": {"score": 6.6, "verdict": "The printer twist is familiar but the personification earns it.", "fix": "Cut the second sentence to four words so the turn lands on the last one."}}',
]


def build_backend(mode: str):
    if mode == "mock":
        return MockBackend(script=MOCK_SCRIPT)
    return OpenAIBackend()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Grade a joke with Punchline Patrol and print its trace.")
    parser.add_argument("--joke", default=DEMO_JOKES[0])
    parser.add_argument("--profile", default="v2", choices=["v1", "v2"])
    parser.add_argument("--scenario", default="clean", choices=["clean", "stale-index", "flaky-index"])
    parser.add_argument("--backend", default="openai", choices=["openai", "mock"])
    parser.add_argument("--conversation", default=None, help="conversation id to group this run under")
    parser.add_argument("--multi", action="store_true", help="grade three jokes in one conversation")
    parser.add_argument("--save", default=None)
    args = parser.parse_args(argv)

    transport = init_sentry()
    llm = build_backend(args.backend)
    agent = PunchlinePatrol(llm, profile=args.profile, scenario=args.scenario)

    conversation_id = args.conversation or f"conv_{int(time.time())}"
    jokes = DEMO_JOKES if args.multi else [args.joke]

    results = []
    for joke in jokes:
        result = agent.evaluate(joke, conversation_id=conversation_id, user={"id": "demo-user", "username": "demo"})
        results.append(result.as_dict())
        print(f"\n[{args.profile}] {joke}\n  score={result.score} verdict={result.verdict!r}")
        print(f"  model_calls={result.model_calls} tool_calls={result.tool_calls} failed_tools={result.failed_tool_calls}"
              f" tokens={result.input_tokens}+{result.output_tokens} wall={result.wall_ms}ms")

    import sentry_sdk

    sentry_sdk.flush(timeout=5)
    summary = summarise(transport) if isinstance(transport, MemoryTransport) else {}
    if summary:
        totals = summary["totals"]
        print("\nTRACE SUMMARY (captured, not sent - no SENTRY_DSN)")
        print(json.dumps(totals, indent=2))
        for call in summary["model_calls"]:
            print(f"  chat  in={call['input_tokens']} out={call['output_tokens']} {call['duration_ms']}ms conv={call['conversation_id']}")
        for call in summary["tool_calls"]:
            print(f"  tool  {call['name']} status={call['status']} err={call['error_type']} {call['duration_ms']}ms")

    out = {"profile": args.profile, "scenario": args.scenario, "conversation_id": conversation_id,
           "results": results, "trace": summary}
    path = args.save or os.path.join("traces", f"run-{args.profile}-{args.scenario}-{int(time.time())}.json")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2, ensure_ascii=False, default=str)
    print(f"\nsaved: {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
