
import argparse
import asyncio
import copy
import hashlib
import json
import math
import platform
import statistics
import time
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from urllib.parse import urlparse

from ..trace_metrics import read_trace_metrics
from .old_workloads import load_dataset, make_dataset


PROJECT_ROOT = Path(__file__).resolve().parents[3]


def write_json(path: Path, value) -> None:
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def summarize(records: list[dict], planned: int) -> dict:
    timings = sorted(row["latency_seconds"] for row in records)
    correct = sum(row["correct"] for row in records)
    result = {
        "planned_calls": planned,
        "completed_calls": len(records),
        "correct": correct,
        "accuracy": correct / len(records) if records else None,
        "errors": sum(row["error_type"] is not None for row in records),
        "incorrect_case_ids": [row["case_id"] for row in records if not row["correct"]],
        "mean_latency_seconds": statistics.mean(timings) if timings else None,
        "median_latency_seconds": statistics.median(timings) if timings else None,
        "p95_latency_seconds": timings[math.ceil(0.95 * len(timings)) - 1] if timings else None,
        "p95_method": "nearest rank; includes failed attempts",
        "sum_method_latency_seconds": sum(timings),
        "llm_requests": sum(row["llm_requests"] for row in records),
        "failed_llm_requests": sum(row["failed_llm_requests"] for row in records),
        "generated_python_cells": sum(row["generated_python_cells"] for row in records),
        "calls_without_generated_python": sum(row["generated_python_cells"] == 0 for row in records),
        "token_usage_complete": bool(records) and all(row["token_usage_complete"] for row in records),
        "estimated_cost_usd": None,
        "cost_note": "Provider pricing is not configured; token usage is reported instead.",
    }
    for key in ("prompt_tokens", "completion_tokens", "total_tokens", "cached_prompt_tokens", "reasoning_tokens"):
        values = [row[key] for row in records]
        result[key] = sum(values) if values and all(v is not None for v in values) else None
    result["by_split"] = {}
    for split in ("development", "evaluation"):
        group = [row for row in records if row["split"] == split]
        if group:
            result["by_split"][split] = {
                "calls": len(group),
                "correct": sum(row["correct"] for row in group),
                "accuracy": sum(row["correct"] for row in group) / len(group),
            }
    return result


def report_text(summary: dict, model: str) -> str:
    accuracy = summary["accuracy"]
    lines = [
        "NOOA Guarded Replay: initial baseline",
        f"Model: {model}",
        f"Calls completed: {summary['completed_calls']}/{summary['planned_calls']}",
        f"Correct: {summary['correct']} ({accuracy:.1%})" if accuracy is not None else "Correct: no observations",
        f"Operational errors: {summary['errors']}",
        f"Actual model requests: {summary['llm_requests']}",
        f"Reported total tokens: {summary['total_tokens']}",
        f"Generated Python cells: {summary['generated_python_cells']}",
        f"Calls without generated Python: {summary['calls_without_generated_python']}",
    ]
    if summary["mean_latency_seconds"] is not None:
        lines.extend([
            f"Mean method latency: {summary['mean_latency_seconds']:.3f} s",
            f"Median method latency: {summary['median_latency_seconds']:.3f} s",
            f"P95 method latency (nearest rank): {summary['p95_latency_seconds']:.3f} s",
        ])
    for split, group in summary["by_split"].items():
        lines.append(f"{split.title()}: {group['correct']}/{group['calls']} correct")
    lines.extend([
        "",
        "Scope: one synthetic invoice workload, one model, sequential calls, fresh agent per call.",
        "All cases use the same valid schema. Malformed inputs and other workloads are not evaluated.",
        "Four development cases are reserved for future cache construction; sixteen are evaluation cases.",
        "This run does not construct a code cache or claim a speedup or false-reuse rate.",
        "Method latency excludes client setup and trace/report writing; network and inference are included.",
        "Repeated calls can vary even at temperature zero. One repeat is an initial measurement.",
        "Missing token usage is null, not zero. Reasoning tokens are included in completion tokens.",
        summary["cost_note"],
    ])
    if summary["incorrect_case_ids"]:
        lines.append("Incorrect/error cases: " + ", ".join(summary["incorrect_case_ids"]))
    return "\n".join(lines) + "\n"


async def run_baseline(args, dataset: dict, cases: list[dict]) -> int:
    from nooa.secrets import load_secrets_into_env
    from nooa.tracing import enable_tracing, exporters, flush_traces, session_scope
    from nooa.unifiedllm import get_llm_client

    from .old_agent import InvoiceAgent, STRATEGY_SETTINGS

    load_secrets_into_env()
    llm = get_llm_client(args.model)
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    output = args.output_root / run_id
    output.mkdir(parents=True, exist_ok=False)
    traces = output / "traces"
    enable_tracing(exporters=[exporters.journal_file(traces)])
    write_json(output / "dataset.json", dataset)
    selected_ids = [case["id"] for case in cases]
    metadata = {
        "schema_version": 1,
        "run_id": run_id,
        "mode": "plain_nooa_baseline",
        "model_alias": args.model,
        "model": llm.model,
        "endpoint_hostname": urlparse(llm.config.get("api_base", "")).hostname,
        "python_version": platform.python_version(),
        "nooa_version": version("nooa"),
        "strategy": "CodeActStrategy",
        "strategy_settings": STRATEGY_SETTINGS,
        "saved_reasoning_level": getattr(llm, "reasoning_level", None),
        "saved_reasoning_effort": llm.config.get("reasoning_effort"),
        "timeout_seconds": args.timeout,
        "repeats": args.repeats,
        "selected_case_ids": selected_ids,
        "dataset_sha256": hashlib.sha256(args.dataset.read_bytes()).hexdigest(),
        "dataset_seed": dataset["seed"],
        "source_sha256": {
            name: hashlib.sha256((Path(__file__).resolve().parents[1] / name).read_bytes()).hexdigest()
            for name in ("legacy/old_agent.py", "legacy/old_evaluation.py", "trace_metrics.py", "legacy/old_workloads.py")
        },
        "uv_lock_sha256": hashlib.sha256((PROJECT_ROOT / "uv.lock").read_bytes()).hexdigest(),
        "client_reuse": "one client; fresh agent and method REPL for each call",
        "provider_prompt_caching": "provider default; cache-read tokens recorded when available",
    }
    write_json(output / "metadata.json", metadata)
    records = []
    planned = len(cases) * args.repeats
    started = time.perf_counter()
    consecutive_errors = 0
    try:
        with (output / "results.jsonl").open("w", encoding="utf-8") as log:
            for repeat in range(1, args.repeats + 1):
                for case in cases:
                    session_id = f"{run_id}-{case['id']}-r{repeat}"
                    trace_path = traces / f"{session_id}.nooa.jsonl"
                    agent = InvoiceAgent(llm=llm)
                    record = {
                        "case_id": case["id"], "category": case["category"],
                        "split": case["split"], "repeat": repeat,
                        "input_records": len(case["invoices"]),
                        "expected": case["expected"], "actual": None,
                        "correct": False, "error_type": None,
                        "trace_file": str(trace_path.relative_to(output)),
                    }
                    print(f"[{len(records) + 1}/{planned}] {case['id']} r{repeat}", flush=True)
                    with session_scope(session_id):
                        call_start = time.perf_counter()
                        try:
                            record["actual"] = await asyncio.wait_for(
                                agent.total_paid(copy.deepcopy(case["invoices"])),
                                timeout=args.timeout,
                            )
                            record["correct"] = type(record["actual"]) is int and record["actual"] == case["expected"]
                        except Exception as exc:
                            record["error_type"] = type(exc).__name__
                        finally:
                            record["latency_seconds"] = round(time.perf_counter() - call_start, 6)
                            flush_traces(timeout_millis=5000)
                    record.update(read_trace_metrics(trace_path))
                    records.append(record)
                    log.write(json.dumps(record) + "\n")
                    log.flush()
                    print(f"  correct={record['correct']} latency={record['latency_seconds']:.2f}s "
                          f"requests={record['llm_requests']} tokens={record['total_tokens']} "
                          f"python_cells={record['generated_python_cells']}", flush=True)
                    consecutive_errors = consecutive_errors + 1 if record["error_type"] else 0
                    if consecutive_errors >= 3:
                        print("Stopping after three consecutive operational errors.", flush=True)
                        break
                if consecutive_errors >= 3:
                    break
    finally:
        try:
            await llm.aclose()
        finally:
            flush_traces(timeout_millis=5000)
            summary = summarize(records, planned)
            summary["wall_clock_seconds"] = round(time.perf_counter() - started, 6)
            summary["complete"] = len(records) == planned
            write_json(output / "summary.json", summary)
            report = report_text(summary, llm.model)
            (output / "report.txt").write_text(report, encoding="utf-8")
            print("\n" + report, flush=True)
            print(f"Saved run: {output}", flush=True)
    return 0 if summary["complete"] and summary["correct"] == planned else 1


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("Must be at least 1")
    return number


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="baseline", help="Saved NOOA model alias")
    parser.add_argument("--dataset", type=Path, default=PROJECT_ROOT / "data" / "invoice_cases.json")
    parser.add_argument("--output-root", type=Path, default=PROJECT_ROOT / "results" / "baseline")
    parser.add_argument("--split", choices=("all", "development", "evaluation"), default="all")
    parser.add_argument("--limit", type=positive_int, help="Run only the first N selected cases")
    parser.add_argument("--repeats", type=positive_int, default=1)
    parser.add_argument("--timeout", type=positive_int, default=120, help="Seconds per method call")
    parser.add_argument("--generate-only", action="store_true", help="Create/validate the fixed dataset without model requests")
    args = parser.parse_args()
    if not args.dataset.exists():
        args.dataset.parent.mkdir(parents=True, exist_ok=True)
        write_json(args.dataset, make_dataset())
    dataset = load_dataset(args.dataset)
    if args.generate_only:
        print(f"Validated {len(dataset['cases'])} cases: {args.dataset}")
        return
    cases = [case for case in dataset["cases"] if args.split == "all" or case["split"] == args.split]
    if args.limit:
        cases = cases[:args.limit]
    if not cases:
        parser.error("No cases selected")
    raise SystemExit(asyncio.run(run_baseline(args, dataset, cases)))


if __name__ == "__main__":
    main()
