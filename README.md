# Punchline Patrol

A small AI agent that grades a joke out of 10 — and an honest look at what its
Sentry Agent Tracing traces showed.

Built for the [Sentry Agent Tracing Challenge](https://dev.to/challenges/sentry-2026-12-02).

The agent is deliberately small and runs on an open-weight model you can host on
a laptop, because the point is the instrumentation: every model call, tool call
and token is a span, and two versions of the same agent (a buggy `v1` and a fixed
`v2`) are kept side by side so the difference is measurable.

## Demo

**Live: https://huggingface.co/spaces/JokerKR/punchline-patrol** — type a joke,
press *Grade it*.

The Space runs this repo's `agent/` code on Qwen2.5-0.5B-Instruct through
`transformers` on a free ZeroGPU slice, with a Gradio front-end (`app.py` in
`deploy/huggingface/`) instead of the Flask page. It is a real agent run per
joke; a 0.5B model is allowed to be wrong and the step table shows why. The free
Space sleeps when idle, so the first grade after it wakes can take 30-60 s.

Docker Spaces now require a paid plan, so `deploy/huggingface/docker/` (llama.cpp
server + `web.py` on port 7860) is the same demo for a paid CPU Space, and the
Flask page below still runs locally.

![One real grade in the hosted demo: 7/10 for the two-antenna joke, with the step table showing a validation error, a blocked duplicate call and one forced final](docs/images/space-demo.png)

## What it does

1. `get_rubric` — loads the scoring weights for a comedy style.
2. `find_similar_jokes` — compares the joke against 12 known jokes (character
   trigram cosine) and reports duplicate risk.
3. `compute_score` — validates numeric components and returns the weighted score.
4. The model then writes a one-sentence verdict and one concrete fix.

Tools fail in realistic ways (a missing index, a model that sends `"8/10"`
instead of `8`), which is what makes the traces worth reading.

## The two runs, measured

The same joke through both profiles, live 0.5B model on CPU, spans sent to the
`punchline-patrol` project (`hyped-p1.sentry.io`):

| | v1 (shipped first) | v2 (after reading the traces) |
| --- | --- | --- |
| Model calls | 6 | 4 |
| Input tokens | 5,451 | 2,171 |
| Output tokens | 306 | 170 |
| Trace root duration in Sentry | 12.59 s | 7.73 s |
| Final answer | none — fell back to 5/10 | 7/10, duplicate risk high |

![Sentry trace waterfall for the v1 run: invoke_agent Punchline Patrol, root duration 12.59 s, 23 spans, six execute_tool get_rubric spans in a row](docs/images/sentry-v1-loop-waterfall.png)

*The v1 run that made me rewrite the loop: six `gen_ai.chat` spans, each
followed by the same `execute_tool get_rubric` span with the same arguments, and
no final answer.*

| | |
| --- | --- |
| ![Agent Activity timeline of the v1 run, six get_rubric tool calls at 244 B each](docs/images/sentry-v1-agent-activity.png) | ![Agent Activity timeline of the v2 run, 7.73 s, rubric then similarity then a blocked repeat](docs/images/sentry-v2-agent-activity.png) |
| **v1 Agent Activity** — the same tool, six times; the chat span on the right is 3.22 s. | **v2 Agent Activity** — `get_rubric`, `find_similar_jokes`, then the repeat is blocked instead of re-run (7.73 s). |

![AI Agents overview: 4 agent runs, 12 tool calls (get_rubric 9, find_similar_jokes 3), and the Conversations list with one grouped session](docs/images/sentry-agents-overview.png)

*Dashboards → AI Agents: agent runs, tool calls per tool, and a conversation with
its turns grouped (`conv_demo`, 15 messages) — what v1 could not show because it
never set a conversation id.*

![Traces list for the agent project: the v2 trace at 23.31 s / 15 LLM calls / 9.6K tokens and the v1 trace at 12.59 s / 6 LLM calls / 5.7K tokens](docs/images/sentry-agents-traces.png)

*Traces for the project, per trace: LLM calls, tool calls and total tokens.*

## Quick start

```bash
pip install -r requirements.txt

# 1. No model, no DSN: replay a recorded plan through both profiles
python scripts/incident_replay.py --scenario stale-index

# 2. Real model calls, real token counts, still no DSN needed
#    (one GGUF file, ~470 MB: Qwen2.5-0.5B-Instruct Q4_K_M)
python scripts/run_with_local_model.py -- --profile v2

# 3. Check the trace carries what the challenge requires
python check_traces.py            # offline, mock backend
python -m pytest tests -q         # 20 tests

# 4. Web demo
python web.py                     # http://127.0.0.1:5000
```

To download the model used in the write-up:

```bash
huggingface-cli download Qwen/Qwen2.5-0.5B-Instruct-GGUF \
  qwen2.5-0.5b-instruct-q4_k_m.gguf --local-dir models
```

Any OpenAI-compatible endpoint works instead — a hosted provider or a local
llama.cpp server:

```bash
export OPENAI_BASE_URL=http://127.0.0.1:18788/v1
export OPENAI_API_KEY=sk-...
export LLM_MODEL=qwen2.5-0.5b-instruct
python run_demo.py --profile v2 --backend openai
```

## Sending traces to Sentry

```bash
export SENTRY_DSN=https://<key>@o<org>.ingest.sentry.io/<project>
python run_demo.py --profile v2          # spans go to Sentry
```

Nothing else changes: without a DSN the SDK is pointed at a throwaway DSN and a
memory transport, so the spans are still produced, asserted and summarised
locally. In Sentry the runs appear under **Dashboards → AI Agents** (Overview,
Models, Tools), in the trace waterfall (filter with AI Spans) and in
**Conversations** — the page and API both set `gen_ai.conversation.id` and a
user, so a multi-turn session groups correctly.

The free Developer plan includes Agent Tracing. No promo code.

## What is traced

| Span | op | Attributes that matter |
| --- | --- | --- |
| `invoke_agent Punchline Patrol` | `gen_ai.invoke_agent` | input messages, tool definitions, agent name, final output |
| `chat <model>` | `gen_ai.chat` | model, prompt/completion tokens, input+output messages (auto-instrumented by the OpenAI integration) |
| `execute_tool <tool>` | `gen_ai.execute_tool` | tool name, arguments, result, `error.type` and error status on failure |

Tool failures are marked as error spans, not swallowed, so the Sentry Tool
Errors widget shows them.

## The two profiles

| | v1 (shipped first) | v2 (after the traces) |
| --- | --- | --- |
| Tool retries | 3 attempts on **any** error, no backoff | retry only transient errors, once, with backoff |
| Tool result to the model | always `"done"` | the real payload |
| Tool output size | unbounded | truncated to 400 chars |
| Context | re-injects a rules block every turn | injected once |
| Conversation id + user | not set | set (`set_conversation_id`, `set_user`) |
| Repeated tool calls | allowed (model loops) | finished stages blocked, next stage hinted |

`scripts/incident_replay.py` replays one recorded plan through both, so the
numbers do not depend on model luck:

```
[v1] stale-index: 8 tool spans (3 red on find_similar_jokes, 3 red on compute_score), 3,510 tokens
[v2] stale-index: 4 tool spans (2 red), 2,090 tokens, conversation id present
```

With the live 0.5B model, `v1` never managed to answer at all (6 model calls,
5,451 input tokens, fell back to a placeholder), while `v2` answered in 4 model
calls and 2,171 input tokens.

## Files

```
agent/observability.py   Sentry init, invoke_agent and execute_tool spans
agent/capture.py         in-memory transport + span summary (no DSN needed)
agent/llm.py             OpenAI-compatible backend, deterministic mock backend
agent/tools.py           rubric, similarity index, strict score validation
agent/agent.py           the loop and the v1/v2 profiles
run_demo.py              one run, printed summary, saved JSON under traces/
check_traces.py          asserts the required span elements are present
scripts/incident_replay.py   record plan replayed through v1 and v2
scripts/run_with_local_model.py   one-process llama.cpp + demo
web.py                   Flask page and /api/grade
tests/                   20 tests
docs/images/             the Sentry screenshots above
```

## Notes and limitations

- The bundled model is a 0.5B instruct model. It follows the JSON protocol most
  of the time and produces mediocre comedy criticism; swap `LLM_MODEL` for a
  larger model to get better writing. The instrumentation is the same.
- Sentry cannot price an unknown local model id, so the cost column reads $0.00
  for these runs. The `chat` spans still carry exact token counts, which is what
  the cost estimate is built from.
- `data_collection={"gen_ai": {"inputs": True, "outputs": True}}` sends prompts
  and completions to Sentry. Turn it off for anything with real user text.
