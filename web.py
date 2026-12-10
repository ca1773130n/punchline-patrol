"""A one-page demo judges can click.

    python web.py         # http://127.0.0.1:5000  (PORT overrides; host 0.0.0.0
                          #                                   so a container can reach it)

Each request is one agent run; the page shows the score, the steps the agent
took, and the trace id so the same run can be found in Sentry. With
SENTRY_DSN set, the "Open in Sentry" link appears for real.
"""

from __future__ import annotations

import os
import time
import uuid

from flask import Flask, jsonify, render_template_string, request

from agent.agent import PunchlinePatrol
from agent.llm import MockBackend, OpenAIBackend
from agent.observability import init_sentry

app = Flask(__name__)
init_sentry()

if os.environ.get("LLM_BACKEND") == "mock":
    MOCK_PLAN = [
        '{"thought": "rubric", "tool": "get_rubric", "args": {"style": "one-liner"}}',
        '{"thought": "duplicates", "tool": "find_similar_jokes", "args": {"text": "test joke"}}',
        '{"thought": "score", "tool": "compute_score", "args": {"style": "one-liner", "components": {"surprise": 7, "wordplay": 5, "brevity": 8}}}',
        '{"final": {"score": 6.6, "verdict": "Familiar office twist, clean delivery.", "fix": "Cut the setup to four words."}}',
    ]


def make_agent() -> PunchlinePatrol:
    if os.environ.get("LLM_BACKEND") == "mock":
        llm = MockBackend(script=list(MOCK_PLAN))
    else:
        llm = OpenAIBackend()
    return PunchlinePatrol(llm, profile="v2", scenario=os.environ.get("DEMO_SCENARIO", "clean"))

PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Punchline Patrol</title>
<style>
  :root { color-scheme: dark; }
  body { font: 16px/1.5 ui-sans-serif, system-ui, sans-serif; background:#0f1115; color:#e7e9ee; margin:0; padding:40px 20px; }
  main { max-width: 760px; margin: 0 auto; }
  h1 { font-size: 28px; margin: 0 0 4px; }
  p.sub { color:#9aa3b2; margin-top:0; }
  textarea { width:100%; min-height:80px; padding:12px; border-radius:10px; border:1px solid #2a2f3a; background:#161a22; color:#e7e9ee; font: inherit; }
  button { margin-top:10px; padding:10px 18px; border-radius:10px; border:0; background:#ffd166; color:#1a1a1a; font-weight:700; cursor:pointer; }
  .card { margin-top:24px; border:1px solid #232936; border-radius:14px; padding:18px; background:#141821; }
  .score { font-size:44px; font-weight:800; color:#ffd166; }
  table { width:100%; border-collapse:collapse; margin-top:12px; font-size:14px; }
  td, th { text-align:left; padding:6px 8px; border-bottom:1px solid #232936; }
  code { color:#9fd3ff; }
  .err { color:#ff8f8f; }
</style>
</head>
<body>
<main>
  <h1>Punchline Patrol</h1>
  <p class="sub">An agent that grades your joke out of 10. Every model call, tool call and token is traced
  with Sentry Agent Tracing.</p>
  <p class="sub">Running a 0.5B model on a free CPU Space: the first grade after the Space wakes up can take
  30-90 seconds. Later ones are quicker (about 10-20 s).</p>
  <form method="post">
    <textarea name="joke" placeholder="Type a joke...">{{ joke }}</textarea>
    <button type="submit">Grade it</button>
  </form>
  {% if result %}
  <div class="card">
    <div class="score">{{ result.score }}/10</div>
    <p>{{ result.verdict }}</p>
    <p><strong>Fix:</strong> {{ result.fix }}</p>
    <table>
      <tr><th>#</th><th>action</th><th>tool</th><th>in</th><th>out</th><th>ms</th></tr>
      {% for step in result.steps %}
      <tr>
        <td>{{ step.step }}</td>
        <td class="{{ 'err' if step.get('tool_error') }}">{{ step.action }}{% if step.get('blocked') %} ({{ step.blocked }}){% endif %}</td>
        <td>{{ step.tool or '' }}{% if step.get('tool_error') %} <span class="err">{{ step.tool_error }}</span>{% endif %}</td>
        <td>{{ step.input_tokens or '' }}</td>
        <td>{{ step.output_tokens or '' }}</td>
        <td>{{ step.latency_ms or '' }}</td>
      </tr>
      {% endfor %}
    </table>
    <p class="sub">run <code>{{ run_id }}</code> &middot; conversation <code>{{ conversation_id }}</code>
    {% if sentry_url %} &middot; <a href="{{ sentry_url }}">Open in Sentry</a>{% endif %}</p>
  </div>
  {% endif %}
</main>
</body>
</html>"""


@app.route("/", methods=["GET", "POST"])
def index():
    result = None
    joke = ""
    run_id = ""
    trace_id = ""
    conversation_id = request.args.get("conversation") or f"web_{uuid.uuid4().hex[:8]}"
    if request.method == "POST":
        joke = (request.form.get("joke") or "").strip()
        if joke:
            agent_run = make_agent().evaluate(
                joke,
                conversation_id=conversation_id,
                user={"id": "web-visitor", "username": "web"},
            )
            result = agent_run.as_dict()
            trace_id = agent_run.trace_id or ""
            run_id = trace_id[:12]
    return render_template_string(
        PAGE,
        result=result,
        joke=joke,
        run_id=run_id,
        conversation_id=conversation_id,
        sentry_url=_sentry_url(trace_id),
    )


@app.route("/api/grade", methods=["POST"])
def api_grade():
    payload = request.get_json(silent=True) or {}
    joke = (payload.get("joke") or "").strip()
    if not joke:
        return jsonify({"error": "joke is required"}), 400
    conversation_id = payload.get("conversation_id") or f"api_{uuid.uuid4().hex[:8]}"
    started = time.time()
    result = make_agent().evaluate(joke, conversation_id=conversation_id, user={"id": "api-caller"})
    return jsonify({"result": result.as_dict(), "seconds": round(time.time() - started, 2)})


def _sentry_url(trace_id: str) -> str | None:
    """Deep link placeholder: set SENTRY_UI_BASE (e.g. https://sentry.io/organizations/<org>/traces/)
    once the project exists. Kept out of the page until then."""
    base = os.environ.get("SENTRY_UI_BASE")
    return f"{base}{trace_id}" if base and trace_id else None


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", "5000")), debug=False)
