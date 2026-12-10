"""Replay one recorded agent plan through both profiles, so the incident is
reproducible on any machine and any model size.

The plan below is a transcript a model actually produced. Replaying it keeps
the interesting part - what the instrumentation and the tools do - fixed while
the two profiles run against it.

    python scripts/incident_replay.py                 # clean index
    python scripts/incident_replay.py --scenario stale-index
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import sentry_sdk

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from agent.agent import PunchlinePatrol  # noqa: E402
from agent.capture import MemoryTransport, attr, duration_ms, summarise  # noqa: E402
from agent.llm import MockBackend  # noqa: E402
from agent.observability import init_sentry  # noqa: E402

JOKE = "I told my printer we should see other people. Now it only speaks to the paper tray."
PLAN = [
    '{"thought": "rubric", "tool": "get_rubric", "args": {"style": "one-liner"}}',
    '{"thought": "duplicates", "tool": "find_similar_jokes", "args": {"text": "A printer that only speaks to the paper tray."}}',
    '{"thought": "score", "tool": "compute_score", "args": {"style": "one-liner", "components": {"surprise": "8/10", "wordplay": 6, "brevity": 9}}}',
    '{"thought": "numbers", "tool": "compute_score", "args": {"style": "one-liner", "components": {"surprise": 8, "wordplay": 6, "brevity": 9}}}',
    '{"final": {"score": 7.7, "verdict": "Familiar office twist, clean delivery.", "fix": "Cut the setup to four words."}}',
]


def run(transport: MemoryTransport, profile: str, scenario: str) -> dict:
    transport.clear()
    agent = PunchlinePatrol(MockBackend(script=list(PLAN)), profile=profile, scenario=scenario)
    result = agent.evaluate(JOKE, conversation_id=f"conv_{profile}_{scenario}", user={"id": "replay"})
    sentry_sdk.flush(timeout=5)
    spans = transport.gen_ai_spans()
    tool_spans = [s for s in spans if attr(s, "gen_ai.operation.name") == "execute_tool"]
    return {
        "profile": profile,
        "scenario": scenario,
        "answer": {"score": result.score, "verdict": result.verdict},
        "model_calls": summary_model_calls(spans),
        "tool_spans": [
            {
                "tool": attr(s, "gen_ai.tool.name"),
                "status": s.get("status"),
                "error_type": attr(s, "error.type"),
                "ms": duration_ms(s),
            }
            for s in tool_spans
        ],
        "tokens": summarise(transport)["totals"],
        "per_call_input_tokens": [
            attr(s, "gen_ai.usage.input_tokens")
            for s in sorted(spans, key=lambda s: s.get("start_timestamp") or 0)
            if attr(s, "gen_ai.operation.name") == "chat"
        ],
        "conversation_ids": sorted({attr(s, "gen_ai.conversation.id") for s in spans if attr(s, "gen_ai.conversation.id")}),
    }


def summary_model_calls(spans) -> int:
    return sum(1 for s in spans if attr(s, "gen_ai.operation.name") == "chat")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scenario", default="clean", choices=["clean", "stale-index"])
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()

    transport = MemoryTransport()
    init_sentry(transport=transport)
    report = [run(transport, profile, args.scenario) for profile in ("v1", "v2")]

    out_path = os.path.join(ROOT, "traces", f"incident-{args.scenario}.json")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2, ensure_ascii=False)

    if args.json:
        print(json.dumps(report, indent=2, ensure_ascii=False))
        return 0

    for row in report:
        print(f"\n[{row['profile']}] {row['scenario']}: {row['model_calls']} model calls, "
              f"{len(row['tool_spans'])} tool spans, {row['tokens']['total_tokens']} tokens")
        for tool in row["tool_spans"]:
            print(f"   {tool['tool']:<20} status={tool['status']:<5} err={tool['error_type']} {tool['ms']}ms")
        print(f"   input tokens per model call: {row['per_call_input_tokens']}")
        print(f"   conversation ids: {row['conversation_ids']}")
        print(f"   answer: {row['answer']}")
    print(f"\nsaved: {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
