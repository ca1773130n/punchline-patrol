"""Punchline Patrol on a Hugging Face Space (Gradio SDK, ZeroGPU).

Same agent as the Flask page in the repo root (`web.py`) and the same spans:
`invoke_agent` -> `chat <model>` / `execute_tool <tool>` -> final answer. The
only difference is the model transport: here the 0.5B model is loaded with
transformers onto the ZeroGPU slice, because Docker Spaces now require a paid
plan and the Gradio SDK is the free path.

One grade = one GPU allocation of ~5-10 s, so the free usage tiers
(unauthenticated visitor: 2 min/day) go a long way.
"""

from __future__ import annotations

import json
import os
import time
import uuid

import gradio as gr
import sentry_sdk

from agent.agent import PunchlinePatrol
from agent.llm import ChatResponse
from agent.observability import AGENT_NAME, PIPELINE_NAME, init_sentry

try:  # present only inside a ZeroGPU Space
    import spaces
except ImportError:  # local run: no decorator, plain CPU/GPU as available

    class _NoSpaces:
        @staticmethod
        def GPU(*_args, **_kwargs):
            def deco(fn):
                return fn

            return deco

    spaces = _NoSpaces()

init_sentry()

MODEL_REPO = os.environ.get("LLM_MODEL_REPO", "Qwen/Qwen2.5-0.5B-Instruct")
MODEL_LABEL = os.environ.get("LLM_MODEL", "qwen2.5-0.5b-instruct")
ON_ZERO_GPU = "SPACES_ZERO_GPU" in os.environ or "SPACES_APP_PORT" in os.environ
DEVICE = os.environ.get("DEMO_DEVICE") or ("cuda" if ON_ZERO_GPU else "cpu")

_model = None


def load_model():
    """Loaded once per Space process. ZeroGPU wants the move to cuda at module
    level, not inside the decorated function."""
    global _model
    if _model is None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(MODEL_REPO)
        kwargs = {"torch_dtype": torch.bfloat16 if DEVICE == "cuda" else torch.float32}
        model = AutoModelForCausalLM.from_pretrained(MODEL_REPO, **kwargs)
        model.to(DEVICE).eval()
        _model = (tokenizer, model)
    return _model


class TransformersBackend:
    """The same `chat()` contract as agent/llm.py, on transformers.

    A manual `gen_ai.chat` span is written here for the same reason
    MockBackend writes its own: no SDK auto-instrumentation covers a local
    transformers call, and the trace is the point of this demo.
    """

    def __init__(self, label: str = MODEL_LABEL):
        self.label = label

    def chat(self, messages: list[dict], max_tokens: int = 400, temperature: float = 0.0) -> ChatResponse:
        tokenizer, model = load_model()
        prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
        started = time.perf_counter()
        with sentry_sdk.start_span(
            name=f"chat {self.label}",
            attributes={
                "sentry.op": "gen_ai.chat",
                "gen_ai.operation.name": "chat",
                "gen_ai.provider.name": "transformers",
                "gen_ai.request.model": self.label,
                "gen_ai.response.model": self.label,
                "gen_ai.agent.name": AGENT_NAME,
                "gen_ai.pipeline.name": PIPELINE_NAME,
                "gen_ai.request.temperature": temperature,
                "gen_ai.request.max_tokens": max_tokens,
            },
        ) as span:
            import torch

            with torch.no_grad():
                output = model.generate(
                    **inputs,
                    max_new_tokens=max_tokens,
                    do_sample=temperature > 0,
                    temperature=temperature or None,
                    top_p=None,
                    pad_token_id=tokenizer.eos_token_id,
                )
            in_tok = int(inputs["input_ids"].shape[1])
            out_tok = int(output.shape[1]) - in_tok
            text = tokenizer.decode(output[0][in_tok:], skip_special_tokens=True)
            latency = (time.perf_counter() - started) * 1000
            span.set_attribute("gen_ai.usage.input_tokens", in_tok)
            span.set_attribute("gen_ai.usage.output_tokens", out_tok)
            span.set_attribute("gen_ai.usage.total_tokens", in_tok + out_tok)
            span.set_attribute(
                "gen_ai.output.messages",
                json.dumps([{"role": "assistant", "parts": [{"type": "text", "content": text}]}], ensure_ascii=False),
            )
        return ChatResponse(
            text=text,
            model=self.label,
            input_tokens=in_tok,
            output_tokens=out_tok,
            latency_ms=round(latency, 1),
            raw_finish_reason="stop",
        )


@spaces.GPU(duration=60)
def grade(joke: str) -> tuple[str, str]:
    """One whole agent run inside one GPU allocation."""
    joke = (joke or "").strip()
    if not joke:
        return "### Type a joke first\nGive the agent something to grade.", ""
    agent = PunchlinePatrol(TransformersBackend(), profile="v2", scenario="clean")
    started = time.perf_counter()
    run = agent.evaluate(
        joke,
        conversation_id=f"space_{uuid.uuid4().hex[:8]}",
        user={"id": "space-visitor", "username": "space"},
    )
    wall = round(time.perf_counter() - started, 1)
    data = run.as_dict()

    score = data.get("score")
    score_line = f"## {score:g}/10" if isinstance(score, (int, float)) else "## no score"
    summary = "\n\n".join(
        [
            score_line,
            f"**Verdict.** {data.get('verdict') or '-'}",
            f"**Fix.** {data.get('fix') or '-'}",
            (
                f"<small>{data['model_calls']} model calls · {data['tool_calls']} tool calls · "
                f"{data['input_tokens']:,} in / {data['output_tokens']:,} out tokens · "
                f"{wall:g} s wall · model {MODEL_LABEL} · profile v2 · run "
                f"<code>{data.get('trace_id') or '-'}</code></small>"
            ),
        ]
    )

    rows = ["| # | action | tool | in | out | ms |", "| --- | --- | --- | --- | --- | --- |"]
    for step in data.get("steps", []):
        action = str(step.get("action") or "")
        if step.get("blocked"):
            action += f" (blocked: {step['blocked']})"
        if step.get("parse_error"):
            action += " (unparseable reply)"
        tool = str(step.get("tool") or "")
        if step.get("tool_error"):
            tool += f" ⚠ {step['tool_error']}"
        rows.append(
            "| {s} | {a} | {t} | {i} | {o} | {ms} |".format(
                s=step.get("step", ""),
                a=action,
                t=tool,
                i=step.get("input_tokens") or "",
                o=step.get("output_tokens") or "",
                ms=int(step.get("latency_ms") or 0) if step.get("latency_ms") else "",
            )
        )
    return summary, "\n".join(rows)


CSS = """
footer { display: none !important; }
.grade-note { color: #8b949e; font-size: 0.9rem; }
"""

with gr.Blocks(title="Punchline Patrol", theme=gr.themes.Base(), css=CSS) as demo:
    gr.Markdown(
        """
# Punchline Patrol
An agent that grades your joke out of 10 and tells you the one thing to fix.
Every model call, tool call and token is traced with Sentry Agent Tracing — the
step table is the run itself.

It runs **Qwen2.5-0.5B-Instruct** on a free ZeroGPU Space. A grade is a real
model run, not a recording, and a 0.5B model is allowed to be wrong. The first
grade after the Space wakes up can take 30-60 s; after that it is a few seconds.
"""
    )
    with gr.Row():
        with gr.Column(scale=2):
            joke_box = gr.Textbox(
                label="Your joke",
                lines=4,
                placeholder="Two antennas met on a roof, fell in love and got married. The ceremony was rubbish but the reception was brilliant.",
            )
            grade_btn = gr.Button("Grade it", variant="primary")
            gr.Markdown(
                "<div class='grade-note'>Free ZeroGPU tier: each visitor gets a few minutes of GPU "
                "a day, and a grade here uses about 5-10 seconds of it.</div>"
            )
            gr.Examples(
                examples=[
                    ["Two antennas met on a roof, fell in love and got married. The ceremony was rubbish but the reception was brilliant."],
                    ["I told my wife she was drawing her eyebrows too high. She looked surprised."],
                    ["Why do programmers prefer dark mode? Because light attracts bugs."],
                ],
                inputs=joke_box,
            )
        with gr.Column(scale=3):
            summary = gr.Markdown("### The score lands here")
            steps = gr.Markdown()

    grade_btn.click(grade, inputs=joke_box, outputs=[summary, steps])
    joke_box.submit(grade, inputs=joke_box, outputs=[summary, steps])

if __name__ == "__main__":
    demo.launch()
