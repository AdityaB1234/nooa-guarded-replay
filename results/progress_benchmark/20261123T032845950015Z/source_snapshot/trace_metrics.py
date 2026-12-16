"""Read recorded OTLP spans without counting generation aggregates twice."""

import json
from pathlib import Path


def _value(value):
    for key in ("stringValue", "intValue", "doubleValue", "boolValue"):
        if key in value:
            raw = value[key]
            return int(raw) if key == "intValue" else raw
    return None


def read_trace_metrics(path: Path) -> dict:
    spans = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            record = json.loads(line)
            for resource in record.get("resourceSpans", []):
                for scope in resource.get("scopeSpans", []):
                    for span in scope.get("spans", []):
                        # Imported/exported copies of a span count only once.
                        spans[(span["traceId"], span["spanId"])] = span

    calls, cells = [], []
    prefill_count = 0
    for span in spans.values():
        attrs = {a["key"]: _value(a["value"]) for a in span.get("attributes", [])}
        if attrs.get("openinference.span.kind") == "LLM":
            calls.append((span, attrs))
        if span.get("name") == "code_execution":
            tool_id = str(attrs.get("tool_call.id", attrs.get("tool_call_id", "")))
            if tool_id.startswith("prefill_"):
                prefill_count += 1
                continue
            raw = attrs.get("input.value")
            try:
                code = json.loads(raw).get("code") if raw else None
            except (ValueError, TypeError, AttributeError):
                code = None
            cells.append({
                "tool_call_id": tool_id,
                "code": code,
                "error": span.get("status", {}).get("code") == 2,
            })

    def token_sum(key):
        values = [attrs.get(key) for _, attrs in calls]
        if not values or any(value is None for value in values):
            return None
        return sum(values)

    prompt = token_sum("llm.token_count.prompt")
    completion = token_sum("llm.token_count.completion")
    total = token_sum("llm.token_count.total")
    if total is None and prompt is not None and completion is not None:
        total = prompt + completion
    return {
        "llm_requests": len(calls),
        "failed_llm_requests": sum(span.get("status", {}).get("code") == 2 for span, _ in calls),
        "prompt_tokens": prompt,
        "completion_tokens": completion,
        "total_tokens": total,
        "cached_prompt_tokens": token_sum("llm.token_count.prompt_details.cache_read"),
        # Reasoning is a subset of completion tokens, not an extra charge here.
        "reasoning_tokens": token_sum("llm.token_count.completion_details.reasoning"),
        "token_usage_complete": bool(calls) and prompt is not None and completion is not None,
        "generated_python_cells": len(cells),
        "framework_prefill_cells": prefill_count,
        "code_cells": cells,
        "trace_exists": path.exists(),
    }
