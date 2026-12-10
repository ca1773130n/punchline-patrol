"""Tests for the agent, its tools, and the trace contract.

    python -m pytest tests -q
"""

from __future__ import annotations

import json

import pytest
import sentry_sdk

from agent.agent import PROFILES, PunchlinePatrol, parse_action
from agent.capture import MemoryTransport, attr, summarise
from agent.llm import MockBackend
from agent.observability import init_sentry
from agent.tools import (
    SCENARIOS,
    IndexNotReady,
    Scenario,
    ToolValidationError,
    compute_score,
    find_similar_jokes,
    get_rubric,
)

SCRIPT = [
    '{"thought": "rubric", "tool": "get_rubric", "args": {"style": "one-liner"}}',
    '{"thought": "duplicates", "tool": "find_similar_jokes", "args": {"text": "A printer that only talks to the paper tray."}}',
    '{"thought": "score", "tool": "compute_score", "args": {"style": "one-liner", "components": {"surprise": "8/10", "wordplay": 6, "brevity": 9}}}',
    '{"thought": "numbers", "tool": "compute_score", "args": {"style": "one-liner", "components": {"surprise": 8, "wordplay": 6, "brevity": 9}}}',
    '{"final": {"score": 7.7, "verdict": "Familiar twist, clean delivery.", "fix": "Cut the setup to four words."}}',
]


@pytest.fixture(scope="module")
def transport():
    t = MemoryTransport()
    init_sentry(transport=t)
    yield t
    t.clear()


def run(profile: str, scenario: str = "clean", script=None, conversation_id: str | None = "conv_test"):
    agent = PunchlinePatrol(MockBackend(script=list(script or SCRIPT)), profile=profile, scenario=scenario)
    result = agent.evaluate("A printer that only talks to the paper tray.", conversation_id=conversation_id, user={"id": "u1"})
    sentry_sdk.flush(timeout=5)
    return result


# -- parsing ---------------------------------------------------------------
def test_parse_tool_action():
    action = parse_action('{"thought": "x", "tool": "get_rubric", "args": {"style": "pun"}}')
    assert action.kind == "tool" and action.tool == "get_rubric" and action.args == {"style": "pun"}


def test_parse_final_action_coerces_score():
    action = parse_action('{"final": {"score": "7/10", "verdict": "v", "fix": "f"}}')
    assert action.kind == "final" and action.final["score"] == 7.0


def test_parse_fenced_json():
    action = parse_action('```json\n{"tool": "compute_score", "args": {}}\n```')
    assert action.kind == "tool"


def test_parse_trailing_comma():
    action = parse_action('{"tool": "get_rubric", "args": {"style": "pun",},}')
    assert action.kind == "tool"


def test_parse_invalid():
    action = parse_action("Sure! Here is my answer.")
    assert action.kind == "invalid"


# -- tools -----------------------------------------------------------------
def test_get_rubric():
    rubric = get_rubric("pun")
    assert rubric["weights"]["wordplay"] == 0.5


def test_get_rubric_rejects_unknown_style():
    with pytest.raises(ToolValidationError):
        get_rubric("limerick")


def test_compute_score_rejects_strings():
    with pytest.raises(ToolValidationError) as excinfo:
        compute_score("one-liner", {"surprise": "8/10", "wordplay": 6, "brevity": 9})
    assert "string" in str(excinfo.value)


def test_compute_score_numbers():
    result = compute_score("one-liner", {"surprise": 8, "wordplay": 6, "brevity": 9})
    assert result["score"] == pytest.approx(8 * 0.5 + 6 * 0.3 + 9 * 0.2)


def test_similarity_finds_duplicate():
    result = find_similar_jokes(
        "I told my printer we should see other people. Now it only speaks to the paper tray.",
        Scenario(name="clean", similarity_latency_ms=0),
    )
    assert result["matches"][0]["id"] == "j01"
    assert result["duplicate_risk"] == "high"


def test_stale_index_raises():
    with pytest.raises(IndexNotReady):
        find_similar_jokes("anything", SCENARIOS["stale-index"])


# -- the agent -------------------------------------------------------------
def test_run_completes_with_score(transport):
    transport.clear()
    result = run("v2")
    assert result.score == pytest.approx(7.7)
    assert result.model_calls == len(SCRIPT)
    assert result.failed_tool_calls == 1  # the "8/10" attempt


def test_v1_retries_validation_errors_v2_does_not(transport):
    transport.clear()
    run("v1")
    v1_tools = [s for s in transport.gen_ai_spans() if attr(s, "gen_ai.operation.name") == "execute_tool"]
    v1_errors = [s for s in v1_tools if s.get("status") == "error"]

    transport.clear()
    run("v2")
    v2_tools = [s for s in transport.gen_ai_spans() if attr(s, "gen_ai.operation.name") == "execute_tool"]
    v2_errors = [s for s in v2_tools if s.get("status") == "error"]

    assert len(v1_errors) == PROFILES["v1"]["retry_attempts"]  # 3 identical red spans
    assert len(v2_errors) == 1
    assert len(v1_tools) > len(v2_tools)


def test_v1_does_not_group_conversation(transport):
    transport.clear()
    run("v1")
    assert not [s for s in transport.gen_ai_spans() if attr(s, "gen_ai.conversation.id")]


def test_v2_groups_conversation(transport):
    transport.clear()
    run("v2")
    conv_ids = {attr(s, "gen_ai.conversation.id") for s in transport.gen_ai_spans() if attr(s, "gen_ai.conversation.id")}
    assert conv_ids == {"conv_test"}


def test_v1_burns_more_input_tokens_than_v2(transport):
    transport.clear()
    v1 = summarise(transport)["totals"]["input_tokens"] if run("v1") else 0
    transport.clear()
    run("v2")
    v2 = summarise(transport)["totals"]["input_tokens"]
    assert v1 > v2 * 1.2


def test_v1_hides_tool_result_from_model(transport):
    transport.clear()
    result = run("v1", scenario="stale-index")
    # v1 tells the model "done" for a failed tool, so the agent keeps going
    # without knowing the duplicate check never ran.
    assert result.failed_tool_calls >= 1
    assert all(step.get("action") != "tool" or step.get("tool") != "find_similar_jokes" or step.get("tool_ok") is False
               for step in result.steps if step.get("tool"))


def test_trace_contract(transport):
    transport.clear()
    run("v2")
    spans = transport.gen_ai_spans()
    ops = [attr(s, "gen_ai.operation.name") for s in spans]
    assert ops.count("invoke_agent") == 1
    chats = [s for s in spans if attr(s, "gen_ai.operation.name") == "chat"]
    assert chats and all((attr(s, "gen_ai.usage.input_tokens") or 0) > 0 for s in chats)
    tools = [s for s in spans if attr(s, "gen_ai.operation.name") == "execute_tool"]
    assert tools and all(attr(s, "gen_ai.tool.name") for s in tools)
    assert all(json.loads(attr(s, "gen_ai.tool.call.arguments")) is not None for s in tools)


def test_agent_span_records_input_and_output(transport):
    transport.clear()
    run("v2")
    root = [s for s in transport.gen_ai_spans() if attr(s, "gen_ai.operation.name") == "invoke_agent"][0]
    assert "printer" in attr(root, "gen_ai.input.messages")
    assert "Score" in attr(root, "gen_ai.output.messages")


def test_weak_model_falls_back_instead_of_crashing(transport):
    transport.clear()
    result = run("v2", script=["I refuse to answer in JSON."] * 6)
    assert result.score is not None
    assert result.parse_failures == 6
