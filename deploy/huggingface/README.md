---
title: Punchline Patrol
emoji: 🎤
colorFrom: purple
colorTo: yellow
sdk: gradio
app_file: app.py
pinned: false
license: mit
short_description: A 0.5B agent that grades your joke, traced with Sentry
---

# Punchline Patrol — live demo

Type a joke, get a score out of 10, one concrete fix, and the steps the agent
took: `get_rubric` → `find_similar_jokes` → `compute_score` → final answer,
with input/output tokens and latency for every model call.

This Space is the demo for a [Sentry Agent Tracing Challenge](https://dev.to/challenges/sentry-2026-12-02)
entry. The agent is a plain Python loop (no framework) — Qwen2.5-0.5B-Instruct,
three tools, one JSON object per turn — and `sentry-sdk` 3.x spans for the agent
run, each tool call and each chat completion.

- Code: https://github.com/ca1773130n/punchline-patrol (MIT)
- Two profiles live in the repo: `v1`, which called `get_rubric` six times and
  never answered, and `v2`, which finishes in four model calls. This demo runs
  `v2`.
- `app.py` here is the Gradio front-end; the repo's `web.py` is the same page as
  a Flask app for local runs (`python web.py`).

**Why Gradio and not Docker:** Docker Spaces now need a paid plan, while a free
personal account can host Gradio Spaces on ZeroGPU. So the model runs on the
ZeroGPU slice through `transformers` and the Gradio SDK, and one grade takes one
GPU allocation of about 5-10 seconds (free visitors get a few minutes a day,
which is dozens of grades).

**Cold start:** a free Space sleeps when nobody uses it. The first grade after
it wakes can take 30-60 s while the model loads; later ones are a few seconds.
The grade is a real model run — a 0.5B model is allowed to be wrong.

No Sentry DSN is configured here, so spans stay inside the Space: the page shows
the run id and step table, and the screenshots in the write-up come from runs
sent to the project itself.
