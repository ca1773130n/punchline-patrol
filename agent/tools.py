"""Tools the agent can call.

Each tool is plain Python with real work behind it (a file read, a similarity
computation, a weighted score). Each one can fail in a realistic way, because
the interesting part of the demo is what those failures look like in a trace.
"""

from __future__ import annotations

import json
import math
import os
import time
from collections import Counter
from dataclasses import dataclass
from typing import Any

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")


class ToolError(Exception):
    code = "tool_error"


class ToolValidationError(ToolError):
    code = "validation_error"


class IndexNotReady(ToolError):
    code = "index_unavailable"


class TransientToolError(ToolError):
    code = "transient"


@dataclass
class Scenario:
    """Knobs for reproducing incidents on demand."""

    name: str = "clean"
    index_ready: bool = True
    similarity_latency_ms: int = 45
    transient_tool_failures: int = 0


SCENARIOS = {
    "clean": Scenario(name="clean"),
    # The nightly job that builds the similarity index has not finished, so the
    # tool raises. This is the incident the write-up is about.
    "stale-index": Scenario(name="stale-index", index_ready=False),
    # Index comes back on the second attempt: only a transient error should retry.
    "flaky-index": Scenario(name="flaky-index", transient_tool_failures=1),
}


TOOL_DESCRIPTIONS = {
    "get_rubric": "Return the scoring weights and notes for a comedy style.",
    "find_similar_jokes": "Compare the joke with a corpus of known jokes; returns the closest matches.",
    "compute_score": "Compute the 0-10 weighted score from numeric components.",
}


def _read_json(name: str) -> Any:
    path = os.path.join(DATA_DIR, name)
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def _trigrams(text: str) -> Counter:
    cleaned = "".join(ch.lower() if ch.isalnum() else " " for ch in text)
    words = cleaned.split()
    padded = f" {' '.join(words)} "
    return Counter(padded[i : i + 3] for i in range(max(0, len(padded) - 2)))


def _cosine(a: Counter, b: Counter) -> float:
    if not a or not b:
        return 0.0
    common = set(a) & set(b)
    dot = sum(a[g] * b[g] for g in common)
    norm = math.sqrt(sum(v * v for v in a.values())) * math.sqrt(sum(v * v for v in b.values()))
    return dot / norm if norm else 0.0


def get_rubric(style: str) -> dict:
    rubrics = _read_json("rubrics.json")
    key = (style or "").strip().lower()
    if key not in rubrics:
        raise ToolValidationError(
            f"unknown style {style!r}; pick one of {sorted(rubrics)}"
        )
    rubric = rubrics[key]
    return {"style": key, **rubric}


def find_similar_jokes(text: str, scenario: Scenario) -> dict:
    if not (text or "").strip():
        raise ToolValidationError("text must be a non-empty string")
    if not scenario.index_ready:
        raise IndexNotReady("similarity index 'v2' is not built yet (build job still running)")
    if scenario.transient_tool_failures > 0:
        scenario.transient_tool_failures -= 1
        raise TransientToolError("similarity index read timed out; safe to retry")

    # Real work: the corpus read and the comparisons cost time, as they would
    # against a vector store.
    started = time.perf_counter()
    corpus = _read_json("jokes.json")["jokes"]
    probe = _trigrams(text)
    scored = []
    for joke in corpus:
        scored.append({"id": joke["id"], "text": joke["text"], "similarity": round(_cosine(probe, _trigrams(joke["text"])), 3)})
    scored.sort(key=lambda row: row["similarity"], reverse=True)
    elapsed_ms = (time.perf_counter() - started) * 1000
    if elapsed_ms < scenario.similarity_latency_ms:
        time.sleep((scenario.similarity_latency_ms - elapsed_ms) / 1000)

    return {
        "corpus_size": len(corpus),
        "matches": scored[:3],
        "duplicate_risk": "high" if scored and scored[0]["similarity"] >= 0.85 else "low",
    }


def compute_score(style: str, components: dict) -> dict:
    rubric = get_rubric(style)
    weights = rubric["weights"]
    if not isinstance(components, dict):
        raise ToolValidationError("components must be an object with numeric fields")

    missing = [k for k in weights if k not in components]
    if missing:
        raise ToolValidationError(f"components missing keys: {missing}")

    numeric: dict[str, float] = {}
    bad: list[str] = []
    for key in weights:
        value = components[key]
        if isinstance(value, bool):
            bad.append(f"{key}=true/false")
            continue
        if isinstance(value, str):
            bad.append(f"{key}={value!r} is a string; send a number")
            continue
        if not isinstance(value, (int, float)):
            bad.append(f"{key}={value!r} is not a number")
            continue
        if not 0 <= float(value) <= 10:
            bad.append(f"{key}={value!r} is outside 0-10")
            continue
        numeric[key] = float(value)
    if bad:
        raise ToolValidationError("invalid components: " + "; ".join(bad))

    total = sum(numeric[k] * w for k, w in weights.items())
    return {
        "style": rubric["style"],
        "score": round(total, 2),
        "weights": weights,
        "components": numeric,
    }


def dispatch(name: str, args: dict | None, scenario: Scenario) -> dict:
    args = args or {}
    if name == "get_rubric":
        return get_rubric(args.get("style", "one-liner"))
    if name == "find_similar_jokes":
        return find_similar_jokes(args.get("text", ""), scenario)
    if name == "compute_score":
        return compute_score(args.get("style", "one-liner"), args.get("components", {}))
    raise ToolValidationError(f"unknown tool {name!r}")
