"""Punchline Patrol: the agent loop, and the two profiles that make the demo
worth writing about.

Profile "v1" is the version that shipped first and misbehaved in production.
Profile "v2" is the same agent after the traces told us what was wrong. The
differences are all listed in PROFILES so the write-up can point at them.
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from typing import Any

from .llm import ChatResponse
from .observability import (
    AGENT_NAME,
    agent_span,
    begin_session,
    end_session,
    mark_failed,
    tool_span,
)
from .tools import SCENARIOS, TOOL_DESCRIPTIONS, Scenario, ToolError, TransientToolError, dispatch

TOOL_NAMES = list(TOOL_DESCRIPTIONS)

SYSTEM_PROMPT = """You are Punchline Patrol, a comedy coach. You grade ONE joke out of 10.

Reply with exactly one JSON object and nothing else.
Use a tool:  {"thought": "why", "tool": "get_rubric", "args": {"style": "one-liner"}}
Final:       {"final": {"score": 7, "verdict": "one sentence", "fix": "one concrete fix"}}

Tools:
- get_rubric {"style": "one-liner"}   (also: pun, observational, roast)
- find_similar_jokes {"text": "the joke"}
- compute_score {"style": "one-liner", "components": {"surprise": 7, "wordplay": 8, "brevity": 6}}

Order: get_rubric, find_similar_jokes, compute_score, then final.
Components must be numbers 0-10. Strings like "7/10" are rejected.
If a tool result says ok=false, adapt. Never repeat the same call."""

# v1 re-injected this block on every turn "to be safe". It is cheap per turn and
# expensive per run: the context grows with every step.
CONTEXT_PACK = """HOUSE RULES (re-read before every reply):
1. A punchline lands or it does not; no hedging.
2. Every word must earn its place.
3. The turn must be set up but not telegraphed.
4. Sound and double meaning beat clever explanation.
5. Never grade a joke you have not checked for duplicates.
6. Numbers only. "7/10" is rejected.
7. One concrete rewrite beats three vague notes.
8. Observational jokes need recognition first, then a small twist.
9. Roasts aim at something that can take it.
10. If the joke explains itself, cut the explanation."""

PROFILES: dict[str, dict[str, Any]] = {
    "v1": {
        "retry_attempts": 3,
        "retry_all_errors": True,
        "backoff": False,
        "reinject_context": True,
        "truncate_tool_output": None,
        "pass_tool_result": False,  # sends "done" instead of the payload
        "group_conversation": False,
        "stage_hint": False,
        "dedupe_tool_calls": False,
        "max_steps": 6,
    },
    "v2": {
        "retry_attempts": 2,
        "retry_all_errors": False,
        "backoff": True,
        "reinject_context": False,
        "truncate_tool_output": 400,
        "pass_tool_result": True,
        "group_conversation": True,
        # The 0.5B model called get_rubric five times in a row and never
        # answered. These two turn the loop into something it can finish.
        "stage_hint": True,
        "dedupe_tool_calls": True,
        "max_steps": 6,
    },
}

STAGE_ORDER = ["get_rubric", "find_similar_jokes", "compute_score"]

TEMPLATE_RE = re.compile(
    r"\b(one|two|three)\s+(sentence|sentences|concrete|fix|fixes|word|words)\b|what works or fails",
    re.I,
)


def _looks_like_template(text: str) -> bool:
    return bool(TEMPLATE_RE.search(text or "")) or len((text or "").strip()) < 8


@dataclass
class Action:
    kind: str  # "tool" | "final" | "invalid"
    tool: str | None = None
    args: dict = field(default_factory=dict)
    final: dict | None = None
    error: str | None = None
    raw: str = ""


@dataclass
class AgentResult:
    joke: str
    profile: str
    score: float | None
    verdict: str
    fix: str
    steps: list[dict]
    model_calls: int = 0
    tool_calls: int = 0
    failed_tool_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    wall_ms: float = 0.0
    parse_failures: int = 0
    trace_id: str | None = None

    def as_dict(self) -> dict:
        return {
            "joke": self.joke,
            "profile": self.profile,
            "score": self.score,
            "verdict": self.verdict,
            "fix": self.fix,
            "model_calls": self.model_calls,
            "tool_calls": self.tool_calls,
            "failed_tool_calls": self.failed_tool_calls,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "total_tokens": self.input_tokens + self.output_tokens,
            "parse_failures": self.parse_failures,
            "wall_ms": self.wall_ms,
            "trace_id": self.trace_id,
            "steps": self.steps,
        }


def _first_json_object(text: str) -> dict | None:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```[a-zA-Z]*\s*", "", cleaned)
        cleaned = re.sub(r"```\s*$", "", cleaned).strip()
    start = cleaned.find("{")
    if start < 0:
        return None
    depth, in_string, escape = 0, False, False
    for i in range(start, len(cleaned)):
        ch = cleaned[i]
        if in_string:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                chunk = cleaned[start : i + 1]
                try:
                    obj = json.loads(chunk)
                except json.JSONDecodeError:
                    try:
                        obj = json.loads(re.sub(r",\s*([}\]])", r"\1", chunk))
                    except json.JSONDecodeError:
                        return None
                return obj if isinstance(obj, dict) else None
    return None


def _coerce_score(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        match = re.search(r"-?\d+(?:\.\d+)?", value)
        if match:
            return float(match.group(0))
    return None


def parse_action(text: str) -> Action:
    obj = _first_json_object(text or "")
    if obj is None:
        return Action(kind="invalid", error="no JSON object in reply", raw=text or "")
    if isinstance(obj.get("final"), dict):
        final = dict(obj["final"])
        final["score"] = _coerce_score(final.get("score"))
        return Action(kind="final", final=final, raw=text)
    if isinstance(obj.get("tool"), str):
        args = obj.get("args")
        return Action(kind="tool", tool=obj["tool"], args=args if isinstance(args, dict) else {}, raw=text)
    return Action(kind="invalid", error="JSON without 'tool' or 'final'", raw=text)


class PunchlinePatrol:
    def __init__(self, llm, profile: str = "v2", scenario: Scenario | str = "clean"):
        if profile not in PROFILES:
            raise ValueError(f"unknown profile {profile!r}")
        self.llm = llm
        self.profile = profile
        self.settings = PROFILES[profile]
        self.scenario = SCENARIOS[scenario] if isinstance(scenario, str) else scenario

    # -- tool execution ----------------------------------------------------
    def _run_tool(self, name: str, args: dict) -> dict:
        attempts = self.settings["retry_attempts"]
        last: ToolError | None = None
        for attempt in range(1, attempts + 1):
            with tool_span(name, args, TOOL_DESCRIPTIONS.get(name, "")) as span:
                try:
                    data = dispatch(name, args, self.scenario)
                    span.set_attribute("gen_ai.tool.call.result", json.dumps(data, ensure_ascii=False)[:4000])
                    return {"ok": True, "data": data, "attempts": attempt}
                except ToolError as exc:
                    mark_failed(span, exc)
                    last = exc
                    retryable = isinstance(exc, TransientToolError) if not self.settings["retry_all_errors"] else True
                    if not retryable:
                        break
            if self.settings["backoff"]:
                time.sleep(0.15 * attempt)
        assert last is not None
        return {"ok": False, "error": last.code, "message": str(last)}

    # -- the loop ----------------------------------------------------------
    def evaluate(self, joke: str, conversation_id: str | None = None, user: dict | None = None) -> AgentResult:
        started = time.perf_counter()
        result = AgentResult(joke=joke, profile=self.profile, score=None, verdict="", fix="", steps=[])

        if self.settings["group_conversation"]:
            begin_session(conversation_id, user)

        base = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"Joke to grade:\n{joke}"},
        ]
        history: list[dict] = []
        final: dict | None = None
        done: list[str] = []
        facts: dict[str, Any] = {}
        last_tool: str | None = None
        last_call: tuple | None = None

        with agent_span(base, TOOL_NAMES) as agent_root:
            try:
                result.trace_id = str(agent_root.trace_id)
            except Exception:  # pragma: no cover - SDK shape differences
                result.trace_id = None
            for step in range(1, self.settings["max_steps"] + 1):
                if self.settings["reinject_context"]:
                    history.append({"role": "system", "content": CONTEXT_PACK})

                messages = base + history
                next_tool = next((t for t in STAGE_ORDER if t not in done), "final")
                if self.settings["stage_hint"]:
                    hint = f"Progress: {', '.join(done) or 'none'}. NEXT: {next_tool}."
                    if facts:
                        hint += f" Facts so far: {json.dumps(facts, ensure_ascii=False)}"
                    messages = messages + [{"role": "system", "content": hint}]

                response: ChatResponse = self.llm.chat(messages, max_tokens=220, temperature=0.0)
                result.model_calls += 1
                result.input_tokens += response.input_tokens
                result.output_tokens += response.output_tokens

                action = parse_action(response.text)
                step_row = {
                    "step": step,
                    "input_tokens": response.input_tokens,
                    "output_tokens": response.output_tokens,
                    "latency_ms": response.latency_ms,
                    "action": action.kind,
                    "tool": action.tool,
                }

                if action.kind == "final":
                    result.steps.append(step_row)
                    final = action.final
                    break

                if action.kind == "tool":
                    call_key = (action.tool, json.dumps(action.args, sort_keys=True, default=str))
                    if self.settings["dedupe_tool_calls"] and action.tool in done:
                        # The small model kept re-calling a finished stage; block it
                        # instead of paying for the tool again.
                        step_row["blocked"] = "stage_already_done"
                        result.steps.append(step_row)
                        history.append({"role": "assistant", "content": response.text})
                        history.append(
                            {
                                "role": "user",
                                "content": f"{action.tool} is already done. NEXT: {next_tool}. Reply with that call or a final answer.",
                            }
                        )
                        continue
                    if self.settings["dedupe_tool_calls"] and action.tool == last_tool and call_key == last_call:
                        step_row["blocked"] = "duplicate_call"
                        result.steps.append(step_row)
                        history.append({"role": "assistant", "content": response.text})
                        history.append(
                            {
                                "role": "user",
                                "content": f"You already called {action.tool} with those arguments. NEXT: {next_tool}.",
                            }
                        )
                        continue
                    last_tool = action.tool
                    last_call = call_key

                    outcome = self._run_tool(action.tool or "", action.args)
                    result.tool_calls += 1
                    if not outcome["ok"]:
                        result.failed_tool_calls += 1
                    if outcome["ok"]:
                        data = outcome.get("data") or {}
                        if action.tool == "find_similar_jokes":
                            facts["duplicate_risk"] = data.get("duplicate_risk")
                            matches = data.get("matches") or []
                            if matches:
                                facts["closest_joke"] = matches[0].get("text")
                                facts["closest_similarity"] = matches[0].get("similarity")
                        elif action.tool == "compute_score":
                            facts["computed_score"] = data.get("score")
                            facts["weights"] = data.get("weights")
                        if action.tool in STAGE_ORDER and action.tool not in done:
                            done.append(action.tool)
                    step_row.update(
                        {
                            "tool_ok": outcome["ok"],
                            "tool_error": outcome.get("error"),
                        }
                    )
                    result.steps.append(step_row)
                    history.append({"role": "assistant", "content": response.text})
                    if self.settings["pass_tool_result"]:
                        payload = json.dumps(outcome, ensure_ascii=False, default=str)
                        if self.settings["truncate_tool_output"]:
                            payload = payload[: self.settings["truncate_tool_output"]]
                        history.append({"role": "user", "content": f"TOOL RESULT ({action.tool}): {payload}"})
                    else:
                        # v1 bug: the model is told "done" no matter what happened.
                        history.append({"role": "user", "content": "TOOL RESULT: done"})
                    continue

                result.parse_failures += 1
                result.steps.append({**step_row, "parse_error": action.error})
                history.append({"role": "assistant", "content": response.text})
                history.append({"role": "user", "content": "That was not one JSON object. Reply with one JSON object only."})

            if final is None and self.settings["stage_hint"]:
                facts_line = f"Facts: {json.dumps(facts, ensure_ascii=False)} " if facts else ""
                forced = base + history + [
                    {
                        "role": "system",
                        "content": (
                            "Stop using tools. "
                            + facts_line
                            + 'Reply with ONE JSON object and do not copy the template wording: '
                            '{"final": {"score": 7, "verdict": "what works or fails in this joke", "fix": "one concrete rewrite"}}'
                        ),
                    }
                ]
                response = self.llm.chat(forced, max_tokens=160, temperature=0.0)
                result.model_calls += 1
                result.input_tokens += response.input_tokens
                result.output_tokens += response.output_tokens
                action = parse_action(response.text)
                if action.kind == "final":
                    final = action.final
                    result.steps.append({"step": "forced_final", "action": "final"})

            if final is None:
                final = self._fallback_final(result)
                result.steps.append({"step": "fallback", "action": "final_synthesised"})

            if final:
                result.score = _coerce_score(final.get("score"))
                if result.score is None and facts.get("computed_score") is not None:
                    result.score = float(facts["computed_score"])
                result.verdict = str(final.get("verdict") or "").strip()
                result.fix = str(final.get("fix") or "").strip()
                if _looks_like_template(result.verdict) or _looks_like_template(result.fix):
                    composed = self._compose_from_facts(facts, result.score)
                    replaced = []
                    if _looks_like_template(result.verdict):
                        result.verdict = composed["verdict"]
                        replaced.append("verdict")
                    if _looks_like_template(result.fix):
                        result.fix = composed["fix"]
                        replaced.append("fix")
                    result.steps.append(
                        {
                            "step": "compose",
                            "action": "composed_from_tools",
                            "reason": f"model echoed the template ({', '.join(replaced)})",
                        }
                    )
                agent_root.set_attribute(
                    "gen_ai.output.messages",
                    json.dumps(
                        [
                            {
                                "role": "assistant",
                                "parts": [
                                    {
                                        "type": "text",
                                        "content": f"Score {result.score}/10 - {result.verdict} Fix: {result.fix}",
                                    }
                                ],
                            }
                        ],
                        ensure_ascii=False,
                    ),
                )

        result.wall_ms = round((time.perf_counter() - started) * 1000, 1)
        if self.settings["group_conversation"]:
            end_session()
        return result

    # -- last resort, so a weak model cannot break the demo ----------------
    def _compose_from_facts(self, facts: dict, score: float | None) -> dict:
        """Deterministic sentence from tool output, used when the model echoes
        the template instead of writing anything of its own."""
        parts = [f"Scored {score}/10" if score is not None else "Scored from the rubric"]
        risk = facts.get("duplicate_risk")
        if risk:
            line = f"duplicate risk {risk}"
            if facts.get("closest_similarity") is not None:
                line += f" (closest known joke at {facts['closest_similarity']} similarity)"
            parts.append(line)
        return {
            "verdict": "; ".join(parts) + ".",
            "fix": "Cut the setup to the fewest words that still set up the turn.",
        }

    def _fallback_final(self, result: AgentResult) -> dict:
        score = None
        for step in reversed(result.steps):
            if step.get("tool") == "compute_score" and step.get("tool_ok"):
                score = None
        rubric_seen = any(step.get("tool") == "get_rubric" and step.get("tool_ok") for step in result.steps)
        return {
            "score": score if score is not None else 5,
            "verdict": "Graded without a clean reply from the model"
            + ("" if rubric_seen else "; rubric was never loaded"),
            "fix": "Run again with a stronger model, or tighten the JSON instruction.",
        }
