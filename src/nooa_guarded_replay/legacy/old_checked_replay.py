
import argparse
import asyncio
import json
import platform
import time
from datetime import datetime, timezone
from pathlib import Path

from .overwrite_v1 import POLICY, inspect_admission
from .old_failure_study import digest, fresh_call, load_frozen, write_json
from .old_failure_workloads import load_failure_dataset
from .old_format_runner import replay_cells


ROOT = Path(__file__).resolve().parents[3]


async def execute_checked(program, decision, value, fallback, replay=replay_cells):
    attempted_replay = None
    if not program["eligible"]:
        reason = "source_ineligible"
    elif not decision["admitted"]:
        reason = "admission_rejected"
    else:
        try:
            attempted_replay = replay(program["original_cells"], value)
        except Exception as exc:
            attempted_replay = {"actual": None, "error_type": type(exc).__name__}
        if attempted_replay.get("error_type") is None and type(attempted_replay.get("actual")) is int:
            return {"route": "replay", "fallback_reason": None,
                    "actual": attempted_replay["actual"], "error_type": None,
                    "replay": attempted_replay, "fallback": None,
                    "llm_requests": 0, "total_tokens": 0}
        reason = "replay_execution_or_type_failure"
    fresh = await fallback()
    return {"route": "fallback", "fallback_reason": reason,
            "actual": fresh["actual"], "error_type": fresh["error_type"],
            "replay": attempted_replay, "fallback": fresh,
            "llm_requests": fresh["llm_requests"], "total_tokens": fresh["total_tokens"]}


def summarize_checked(records, original_rows):
    prior = {row["case_id"]: row for row in original_rows}
    if len(prior) != len(original_rows) or set(prior) != {row["case_id"] for row in records}:
        raise ValueError("Comparison must pair the exact same unique evaluation cases")
    requests = sum(row["llm_requests"] for row in records)
    fresh_requests = sum(prior[row["case_id"]]["fresh"]["llm_requests"] for row in records)
    tokens = [row["total_tokens"] for row in records]
    result = {
        "evaluation_cases": len(records),
        "plain_nooa_correct": sum(prior[row["case_id"]]["fresh"]["correct"] for row in records),
        "naive_replay_correct": sum(prior[row["case_id"]]["replay"]["correct"] for row in records),
        "checked_correct": sum(row["correct"] for row in records),
        "checked_accuracy": sum(row["correct"] for row in records) / len(records),
        "replay_cases": sum(row["route"] == "replay" for row in records),
        "fallback_cases": sum(row["route"] == "fallback" for row in records),
        "admission_rejection_cases": sum(row["fallback_reason"] == "admission_rejected" for row in records),
        "runtime_fallback_cases": sum(row["fallback_reason"] == "replay_execution_or_type_failure" for row in records),
        "checked_errors": sum(row["error_type"] is not None for row in records),
        "checked_false_reuses": sum(row["route"] == "replay" and not row["correct"] and prior[row["case_id"]]["fresh"]["correct"] for row in records),
        "plain_nooa_model_backed_cases": len(records),
        "plain_nooa_model_requests": fresh_requests,
        "naive_replay_model_requests": 0,
        "checked_model_requests": requests,
        "checked_total_tokens": sum(tokens) if all(value is not None for value in tokens) else None,
        "observed_request_reduction_vs_recorded_plain": 1 - requests / fresh_requests if fresh_requests else None,
        "sum_checked_route_seconds": sum(row["route_seconds"] for row in records),
        "incorrect_case_ids": [row["case_id"] for row in records if not row["correct"]],
        "by_workload": {},
    }
    for workload in sorted({row["workload"] for row in records}):
        group = [row for row in records if row["workload"] == workload]
        result["by_workload"][workload] = {
            "cases": len(group), "correct": sum(row["correct"] for row in group),
            "replay_cases": sum(row["route"] == "replay" for row in group),
            "fallback_cases": sum(row["route"] == "fallback" for row in group),
            "model_requests": sum(row["llm_requests"] for row in group),
        }
    return result


def report(summary, decisions, output):
    lines = ["NOOA Guarded Replay: admission check and fallback", f"Run: {output}",
             f"Policy: {POLICY}", f"Evaluation cases: {summary['evaluation_cases']}",
             f"Recorded plain NOOA: {summary['plain_nooa_correct']} correct; {summary['plain_nooa_model_requests']} model requests",
             f"Recorded naive replay: {summary['naive_replay_correct']} correct; 0 model requests",
             f"Checked replay + actual fallback: {summary['checked_correct']} correct; {summary['checked_model_requests']} model requests",
             f"Answered by replay: {summary['replay_cases']}", f"Answered via fallback: {summary['fallback_cases']}",
             f"Checked false reuses: {summary['checked_false_reuses']}",
             f"Checked operational errors: {summary['checked_errors']}",
             f"New reported tokens: {summary['checked_total_tokens']}", "", "Admission decisions:"]
    for workload, decision in decisions.items():
        reasons = ", ".join(item["kind"] for item in decision["findings"]) or "no targeted pattern found"
        lines.append(f"  {workload}: admitted={decision['admitted']}; {reasons}")
    lines.extend(["", "Interpretation:",
                  "The rule inspects source code only and is computed once per candidate before execution.",
                  "Routing receives no reference answer. Expected answers are used only after the route finishes.",
                  "Rejected entries use new, live NOOA calls with unchanged task contracts; historical answers are not substituted.",
                  "Replay execution/type failures also fall back. A wrong integer can still pass this narrow rule.",
                  "Literal overwrites of the original argument are rejected; unrelated constants and format strings remain allowed.",
                  "This is a targeted v1 admission rule, not full provenance/taint analysis or a proof of general correctness.",
                  "It can miss aliases, computed constants, helper-mediated overwrites, and hard-coded return values.",
                  "It can conservatively reject an overwrite even when an earlier alias preserved the real input.",
                  "These are previously inspected regression cases, not a new blind generalization evaluation.",
                  "Plain and naive comparison records are historical; checked fallback calls were run anew.",
                  "Actual request counts can differ across fresh calls. One method call may issue multiple model requests.",
                  "Fallback outputs are not re-cached. Original frozen code and the earlier study remain unchanged.",
                  "Historical cache-building cost is excluded from all three evaluation request counts.",
                  "No dollar prices are inferred. This standalone runner is not yet a NOOA strategy plugin."])
    return "\n".join(lines) + "\n"


async def run_checked(args):
    study = args.study_run.resolve()
    study_metadata, programs = load_frozen(study)
    dataset = load_failure_dataset(study / "dataset.json")
    cases = [case for case in dataset["cases"] if case["split"] == "evaluation"]
    original = [json.loads(line) for line in (study / "evaluation.jsonl").read_text().splitlines() if line.strip()]
    if len(original) != len(cases) or {row["case_id"] for row in original} != {case["id"] for case in cases}:
        raise ValueError("Need the complete paired original evaluation")
    admission_start = time.perf_counter()
    decisions = {workload: inspect_admission(program["original_cells"])
                 for workload, program in programs.items()}
    admission_seconds = time.perf_counter() - admission_start
    for workload, decision in decisions.items():
        print(f"Admission {workload}: {decision['admitted']}; findings={decision['findings']}", flush=True)
    if args.inspect_only:
        return None

    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    output = args.output_root / run_id
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "admissions.json", decisions)
    write_json(output / "dataset.json", dataset)
    metadata = {"mode": "checked_replay_with_live_fallback", "policy": POLICY,
                "evaluation_role": "Targeted regression on previously inspected format-variation cases",
                "study_run": str(study), "model_alias": args.model,
                "model": study_metadata["model"], "python_version": platform.python_version(),
                "dataset_sha256": digest(study / "dataset.json"),
                "frozen_programs_sha256": digest(study / "frozen_programs.json"),
                "historical_evaluation_sha256": digest(study / "evaluation.jsonl"),
                "admissions_sha256": digest(output / "admissions.json"),
                "source_sha256": {name: digest(Path(__file__).resolve().parents[1] / name) for name in ("legacy/overwrite_v1.py", "legacy/old_checked_replay.py")},
                "admission_seconds": admission_seconds,
                "admission_frozen_at": datetime.now(timezone.utc).isoformat(),
                "fallback_outputs_recached": False}
    write_json(output / "metadata.json", metadata)

    llm = None
    records = []

    async def fallback(case):
        nonlocal llm
        if llm is None:
            from nooa.secrets import load_secrets_into_env
            from nooa.tracing import enable_tracing, exporters
            from nooa.unifiedllm import get_llm_client

            load_secrets_into_env()
            llm = get_llm_client(args.model)
            if llm.model != study_metadata["model"]:
                raise ValueError("Fallback alias now points to a different model")
            enable_tracing(exporters=[exporters.journal_file(output / "traces")])
        return await fresh_call(llm, case, output, run_id)

    try:
        with (output / "results.jsonl").open("w") as log:
            for case in cases:
                start = time.perf_counter()
                result = await execute_checked(programs[case["workload"]], decisions[case["workload"]],
                                               copy_value(case["value"]), lambda case=case: fallback(case))
                elapsed = time.perf_counter() - start
                result.update({"case_id": case["id"], "workload": case["workload"],
                               "expected": case["expected"], "route_seconds": elapsed,
                               "correct": result["error_type"] is None and type(result["actual"]) is int
                                          and result["actual"] == case["expected"]})
                records.append(result)
                log.write(json.dumps(result) + "\n")
                log.flush()
                print(f"{case['id']}: route={result['route']} correct={result['correct']} "
                      f"actual={result['actual']} requests={result['llm_requests']}", flush=True)
    finally:
        if llm is not None:
            await llm.aclose()
            from nooa.tracing import flush_traces

            flush_traces(timeout_millis=5000)
    summary = summarize_checked(records, original)
    write_json(output / "summary.json", summary)
    text = report(summary, decisions, output)
    (output / "report.txt").write_text(text)
    load_frozen(study)
    if digest(output / "admissions.json") != metadata["admissions_sha256"]:
        raise ValueError("Admission decisions changed during execution")
    print("\n" + text, flush=True)
    return summary


def copy_value(value):
    import copy

    return copy.deepcopy(value)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--study-run", type=Path, required=True)
    parser.add_argument("--model", default="baseline")
    parser.add_argument("--output-root", type=Path, default=ROOT / "results" / "checked_replay")
    parser.add_argument("--inspect-only", action="store_true", help="Print offline admission decisions; no API requests or run artifacts")
    args = parser.parse_args()
    summary = asyncio.run(run_checked(args))
    if summary is not None and summary["checked_correct"] != summary["evaluation_cases"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
