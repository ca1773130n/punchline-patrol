"""Local capture of what would be sent to Sentry.

With a real DSN the SDK ships spans to Sentry. Without one we still want to
check that the spans carry the attributes the challenge asks for (model calls,
tool calls, tokens), so this transport keeps every envelope item in memory and
can dump it to JSON. Nothing leaves the machine.
"""

from __future__ import annotations

import json
import time
from typing import Any

from sentry_sdk.transport import Transport


class MemoryTransport(Transport):
    """Collects envelope payloads instead of sending them."""

    def __init__(self, options: Any = None, out_path: str | None = None):
        super().__init__(options)
        self.out_path = out_path
        self.spans: list[dict] = []
        self.transactions: list[dict] = []
        self.events: list[dict] = []
        self.raw_items: list[dict] = []

    # -- Transport API -----------------------------------------------------
    def capture_envelope(self, envelope) -> None:
        for item in envelope.items:
            payload = item.payload.json
            self.raw_items.append({"type": item.type, "payload": payload})
            if item.type == "span":
                self.spans.extend(_flatten(payload))
            elif item.type == "transaction":
                self.transactions.append(payload)
            elif item.type == "event":
                self.events.append(payload)
        if self.out_path:
            self.dump(self.out_path)

    # -- helpers -----------------------------------------------------------
    def clear(self) -> None:
        self.spans.clear()
        self.transactions.clear()
        self.events.clear()
        self.raw_items.clear()

    def dump(self, path: str) -> str:
        doc = {
            "captured_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "spans": self.spans,
            "transactions": self.transactions,
            "events": self.events,
        }
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(doc, fh, indent=2, ensure_ascii=False, default=str)
        return path

    # -- view --------------------------------------------------------------
    def gen_ai_spans(self) -> list[dict]:
        out = []
        for span in self.all_spans():
            attrs = span.get("attributes", {}) or {}
            op = _attr(attrs, "sentry.op") or ""
            if str(op).startswith("gen_ai.") or span.get("name", "").startswith(
                ("chat ", "execute_tool ", "invoke_agent ")
            ):
                out.append(span)
        return sorted(out, key=lambda s: s.get("start_timestamp") or 0)

    def all_spans(self) -> list[dict]:
        return list(self.spans) + _transaction_spans(self.transactions)


class DiscardTransport(Transport):
    """Drops every envelope. A public demo keeps spans only for the run ids on
    the page, so nothing piles up in memory over a day of visitors."""

    def capture_envelope(self, envelope) -> None:
        return None


def _flatten(payload: Any) -> list[dict]:
    """Span envelope items are versioned documents that carry a list of spans."""
    if isinstance(payload, dict):
        if isinstance(payload.get("items"), list):
            return [s for s in payload["items"] if isinstance(s, dict)]
        if "name" in payload:
            return [payload]
    if isinstance(payload, list):
        return [s for s in payload if isinstance(s, dict)]
    return []


def _transaction_spans(transactions: list[dict]) -> list[dict]:
    out = []
    for txn in transactions:
        out.append(txn)
        for span in txn.get("spans", []) or []:
            if isinstance(span, dict):
                out.append(span)
    return out


def _attr(attrs: dict, key: str):
    value = attrs.get(key)
    if isinstance(value, dict) and "value" in value:
        return value["value"]
    return value


def attr(span: dict, key: str):
    """Public reader for a span attribute in either the v2 envelope shape
    ({"value": x, "type": "string"}) or a plain key/value shape."""
    attrs = span.get("attributes") or {}
    return _attr(attrs, key)


def duration_ms(span: dict) -> float:
    start = span.get("start_timestamp") or 0
    end = span.get("end_timestamp") or 0
    return round(max(0.0, (end - start) * 1000), 1)


def summarise(transport: MemoryTransport) -> dict:
    """The numbers this project reports: per-call tokens, latency, tool errors."""
    model_calls, tool_calls = [], []
    for span in transport.gen_ai_spans():
        op = attr(span, "gen_ai.operation.name") or attr(span, "sentry.op")
        if op == "chat":
            model_calls.append(
                {
                    "name": span.get("name"),
                    "model": attr(span, "gen_ai.request.model"),
                    "input_tokens": attr(span, "gen_ai.usage.input_tokens"),
                    "output_tokens": attr(span, "gen_ai.usage.output_tokens"),
                    "duration_ms": duration_ms(span),
                    "conversation_id": attr(span, "gen_ai.conversation.id"),
                }
            )
        elif op == "execute_tool":
            tool_calls.append(
                {
                    "name": attr(span, "gen_ai.tool.name"),
                    "arguments": attr(span, "gen_ai.tool.call.arguments"),
                    "status": span.get("status"),
                    "error_type": attr(span, "error.type"),
                    "duration_ms": duration_ms(span),
                }
            )
    total_in = sum(c["input_tokens"] or 0 for c in model_calls)
    total_out = sum(c["output_tokens"] or 0 for c in model_calls)
    return {
        "model_calls": model_calls,
        "tool_calls": tool_calls,
        "totals": {
            "model_calls": len(model_calls),
            "tool_calls": len(tool_calls),
            "failed_tool_calls": sum(1 for t in tool_calls if t["status"] == "error"),
            "input_tokens": total_in,
            "output_tokens": total_out,
            "total_tokens": total_in + total_out,
            "llm_latency_ms": round(sum(c["duration_ms"] for c in model_calls), 1),
        },
    }
