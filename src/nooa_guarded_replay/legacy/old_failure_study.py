
import argparse
import ast
import asyncio
import copy
import hashlib
import json
import platform
import time
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

from .old_failure_workloads import load_failure_dataset, make_failure_dataset
from ..format_executor import IneligibleTrace, build_tree
from ..legacy.old_format_runner import replay_cells
from ..trace_metrics import read_trace_metrics


ROOT = Path(__file__).resolve().parents[3]
SOURCE_FILES = ("legacy/old_format_agent.py", "format_executor.py", "legacy/old_format_runner.py", "legacy/old_failure_workloads.py", "legacy/old_failure_study.py", "trace_metrics.py")


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_frozen(run):
    metadata = json.loads((run / "metadata.json").read_text())
    path = run / "frozen_programs.json"
    if digest(path) != metadata["frozen_programs_sha256"]:
        raise ValueError("Frozen programs changed after capture")
    if digest(run / "dataset.json") != metadata["dataset_sha256"]:
        raise ValueError("Dataset changed after capture")
    for name, checksum in metadata["source_sha256"].items():
        if digest(Path(__file__).resolve().parents[1] / name) != checksum:
            raise ValueError(f"Study implementation changed after capture: {name}")
    return metadata, json.loads(path.read_text())


def classify(fresh, replay):
    if not replay["eligible"]:
        return "source_ineligible"
    if not fresh["correct"]:
        return "fresh_nooa_incorrect"
    if replay.get("error_type") == "ReturnTypeError":
        return "confirmed_replay_type_failure"
    if replay.get("error_type"):
        return "confirmed_replay_exception"
    if not replay["correct"]:
        return "confirmed_false_reuse"
    return "both_correct"


def refreeze(run):
    if (run / "evaluation.jsonl").exists():
        raise ValueError("Cannot change extraction after evaluation has started")
    metadata = json.loads((run / "metadata.json").read_text())
    if digest(run / "frozen_programs.json") != metadata["frozen_programs_sha256"] or digest(run / "dataset.json") != metadata["dataset_sha256"]:
        raise ValueError("Existing frozen artifacts changed")
    programs = json.loads((run / "frozen_programs.json").read_text())
    dataset = load_failure_dataset(run / "dataset.json")
    if (run / "capture_metadata.json").exists():
        raise ValueError("Development-only extraction revision already recorded")
    write_json(run / "capture_metadata.json", metadata)
    write_json(run / "capture_frozen_programs.json", programs)
    for case in dataset["cases"]:
        if case["split"] != "development":
            continue
        program = programs[case["workload"]]
        trace = run / program["source_trace_file"]
        if digest(trace) != program["source_trace_sha256"]:
            raise ValueError("Original source trace changed")
        cells = [cell["code"] for cell in read_trace_metrics(trace)["code_cells"]]
        if cells != program["original_cells"]:
            raise ValueError("Original source code changed")
        try:
            tree = build_tree(cells)
            validation = replay_cells(cells, case["value"])
            if validation["error_type"] or validation["actual"] != case["expected"]:
                raise IneligibleTrace("Captured code failed development replay validation")
            program.update({"eligible": True, "ineligible_reason": None, "development_validation": validation})
            (run / f"cached_{case['workload']}.py").write_text(ast.unparse(tree) + "\n")
        except IneligibleTrace as exc:
            program.update({"eligible": False, "ineligible_reason": str(exc)})
        print(f"{case['id']}: eligible={program['eligible']}; original source unchanged", flush=True)
    write_json(run / "frozen_programs.json", programs)
    metadata["frozen_programs_sha256"] = digest(run / "frozen_programs.json")
    metadata["source_sha256"] = {name: digest(Path(__file__).resolve().parents[1] / name) for name in SOURCE_FILES}
    metadata["frozen_before_evaluation"] = datetime.now(timezone.utc).isoformat()
    write_json(run / "metadata.json", metadata)
    load_frozen(run)
    print("Revised extraction and froze unchanged programs before evaluation; model requests: 0", flush=True)


async def fresh_call(llm, case, run, session_prefix):
    from nooa.tracing import flush_traces, session_scope
    from .old_format_agent import FormatAgent

    session_id = f"{session_prefix}-{case['id']}"
    trace_file = run / "traces" / f"{session_id}.nooa.jsonl"
    record = {"case_id": case["id"], "split": case["split"], "workload": case["workload"],
              "method": case["method"], "expected": case["expected"], "actual": None,
              "correct": False, "error_type": None,
              "trace_file": str(trace_file.relative_to(run))}
    agent = FormatAgent(llm=llm)
    with session_scope(session_id):
        start = time.perf_counter()
        try:
            record["actual"] = await asyncio.wait_for(
                getattr(agent, case["method"])(copy.deepcopy(case["value"])), timeout=120)
            record["correct"] = type(record["actual"]) is int and record["actual"] == case["expected"]
        except Exception as exc:
            record["error_type"] = type(exc).__name__
        finally:
            record["latency_seconds"] = time.perf_counter() - start
            flush_traces(timeout_millis=5000)
    record.update(read_trace_metrics(trace_file))
    return record


async def capture(args, llm):
    from nooa.tracing import enable_tracing, exporters
    from .old_format_agent import FORMAT_SETTINGS

    dataset = load_failure_dataset(args.dataset)
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    run = args.output_root / run_id
    run.mkdir(parents=True, exist_ok=False)
    write_json(run / "dataset.json", dataset)
    enable_tracing(exporters=[exporters.journal_file(run / "traces")])
    metadata = {"study": "valid_format_variations", "run_id": run_id,
                "model_alias": args.model, "model": llm.model,
                "nooa_version": version("nooa"), "python_version": platform.python_version(),
                "strategy_settings": FORMAT_SETTINGS, "method_timeout_seconds": 120,
                "replay_timeout_seconds": 5, "dataset_sha256": digest(run / "dataset.json"),
                "source_sha256": {name: digest(Path(__file__).resolve().parents[1] / name) for name in SOURCE_FILES},
                "uv_lock_sha256": digest(ROOT / "uv.lock"),
                "selection_policy": "One fixed development case per workload; no evaluation-dependent source selection",
                "handwritten_replay_programs": 0}
    write_json(run / "metadata.json", metadata)
    programs = {}
    with (run / "development.jsonl").open("w") as log:
        for case in dataset["cases"]:
            if case["split"] != "development":
                continue
            print(f"Capturing {case['id']}...", flush=True)
            result = await fresh_call(llm, case, run, run_id)
            log.write(json.dumps(result) + "\n")
            log.flush()
            cells = [cell["code"] for cell in result["code_cells"]]
            program = {"source_case_id": case["id"], "method": case["method"],
                       "original_cells": cells, "eligible": False, "ineligible_reason": None,
                       "source_trace_file": result["trace_file"],
                       "source_trace_sha256": digest(run / result["trace_file"]) if (run / result["trace_file"]).exists() else None}
            try:
                if not result["correct"]:
                    raise IneligibleTrace("Source NOOA call failed its development reference answer")
                if any(cell["error"] for cell in result["code_cells"]):
                    raise IneligibleTrace("Source contains failed computational cells")
                tree = build_tree(cells)
                validation = replay_cells(cells, case["value"])
                program["development_validation"] = validation
                if validation["error_type"] or validation["actual"] != case["expected"]:
                    raise IneligibleTrace("Captured code failed development replay validation")
                program["eligible"] = True
                (run / f"cached_{case['workload']}.py").write_text(ast.unparse(tree) + "\n")
            except IneligibleTrace as exc:
                program["ineligible_reason"] = str(exc)
            programs[case["workload"]] = program
            print(f"  source_correct={result['correct']} cells={len(cells)} eligible={program['eligible']} "
                  f"reason={program['ineligible_reason']}", flush=True)
    write_json(run / "frozen_programs.json", programs)
    metadata["frozen_programs_sha256"] = digest(run / "frozen_programs.json")
    metadata["frozen_before_evaluation"] = datetime.now(timezone.utc).isoformat()
    write_json(run / "metadata.json", metadata)
    print(f"Captured and froze {len(programs)} source programs. Study run: {run}", flush=True)
    return run


def summarize_study(records, development):
    result = {"evaluation_cases": len(records), "fresh_nooa_correct": sum(row["fresh"]["correct"] for row in records),
              "eligible_replay_cases": sum(row["replay"]["eligible"] for row in records),
              "replay_correct": sum(row["replay"]["correct"] for row in records),
              "confirmed_false_reuses": sum(row["outcome"] == "confirmed_false_reuse" for row in records),
              "confirmed_replay_exceptions": sum(row["outcome"] == "confirmed_replay_exception" for row in records),
              "confirmed_replay_type_failures": sum(row["outcome"] == "confirmed_replay_type_failure" for row in records),
              "source_ineligible_cases": sum(row["outcome"] == "source_ineligible" for row in records),
              "fresh_nooa_incorrect_cases": sum(not row["fresh"]["correct"] for row in records),
              "development_model_requests": sum(row["llm_requests"] for row in development),
              "evaluation_model_requests": sum(row["fresh"]["llm_requests"] for row in records),
              "replay_model_requests": 0, "handwritten_replay_programs": 0,
              "by_workload": {}}
    result["type_valid_replay_cases"] = sum(row["replay"]["eligible"] and row["replay"].get("error_type") is None for row in records)
    denom = result["type_valid_replay_cases"]
    result["false_reuse_rate_among_type_valid_reuses"] = result["confirmed_false_reuses"] / denom if denom else None
    all_fresh = development + [row["fresh"] for row in records]
    result["total_model_requests"] = sum(row["llm_requests"] for row in all_fresh)
    result["reported_total_tokens"] = sum(row["total_tokens"] for row in all_fresh) if all(row["total_tokens"] is not None for row in all_fresh) else None
    for workload in sorted({row["workload"] for row in records}):
        group = [row for row in records if row["workload"] == workload]
        result["by_workload"][workload] = {
            "cases": len(group), "fresh_correct": sum(row["fresh"]["correct"] for row in group),
            "replay_correct": sum(row["replay"]["correct"] for row in group),
            "false_reuses": sum(row["outcome"] == "confirmed_false_reuse" for row in group),
            "exceptions": sum(row["outcome"] == "confirmed_replay_exception" for row in group),
            "type_failures": sum(row["outcome"] == "confirmed_replay_type_failure" for row in group),
            "source_ineligible": sum(not row["replay"]["eligible"] for row in group),
        }
    return result


def report(run, summary, records):
    lines = ["NOOA Guarded Replay: valid-format failure study", f"Study run: {run}",
             f"Evaluation cases: {summary['evaluation_cases']}",
             f"Fresh NOOA correct: {summary['fresh_nooa_correct']}/{summary['evaluation_cases']}",
             f"Replay correct: {summary['replay_correct']}/{summary['eligible_replay_cases']} eligible cases",
             f"Confirmed type-valid wrong returns: {summary['confirmed_false_reuses']}",
             f"Confirmed replay exceptions: {summary['confirmed_replay_exceptions']}",
             f"Confirmed replay type failures: {summary['confirmed_replay_type_failures']}",
             f"Unsupported-source cases (not reuse failures): {summary['source_ineligible_cases']}",
             f"Model requests: {summary['total_model_requests']} (replay: 0)",
             f"Reported tokens: {summary['reported_total_tokens']}", "", "Per-workload results:"]
    for name, row in summary["by_workload"].items():
        lines.append(f"  {name}: fresh {row['fresh_correct']}/{row['cases']}; replay {row['replay_correct']}/{row['cases']}; "
                     f"false reuse {row['false_reuses']}; exceptions {row['exceptions']}; type errors {row['type_failures']}; unsupported {row['source_ineligible']}")
    lines.extend(["", "Confirmed natural counterexamples:"])
    failures = [row for row in records if row["outcome"].startswith("confirmed_")]
    failures.sort(key=lambda row: row["outcome"] != "confirmed_false_reuse")
    for row in failures[:6]:
        lines.extend([f"  {row['case_id']}: {row['outcome']}",
                      f"    Input: {json.dumps(row['value'])}",
                      f"    Expected / fresh NOOA: {row['expected']} / {row['fresh']['actual']}",
                      f"    Replay: {row['replay'].get('actual')} ({row['replay'].get('error_type')})"])
    if not failures:
        lines.append("  None.")
    return "\n".join(lines) + "\n"


async def evaluate(args, llm, run):
    from nooa.tracing import enable_tracing, exporters

    metadata, programs = load_frozen(run)
    if llm.model != metadata["model"]:
        raise ValueError("Saved model alias now points to a different model")
    dataset = load_failure_dataset(run / "dataset.json")
    enable_tracing(exporters=[exporters.journal_file(run / "traces")])
    if (run / "evaluation.jsonl").exists():
        raise ValueError("This study already has evaluation results; refusing to overwrite them")
    records = []
    with (run / "evaluation.jsonl").open("w") as log:
        for case in dataset["cases"]:
            if case["split"] != "evaluation":
                continue
            program = programs[case["workload"]]
            print(f"Evaluating {case['id']}...", flush=True)
            if program["eligible"]:
                replay = replay_cells(program["original_cells"], case["value"])
                replay["eligible"] = True
                replay["correct"] = replay["error_type"] is None and replay["actual"] == case["expected"]
            else:
                replay = {"eligible": False, "correct": False, "actual": None,
                          "error_type": None, "ineligible_reason": program["ineligible_reason"]}
            fresh = await fresh_call(llm, case, run, metadata["run_id"])
            row = {"case_id": case["id"], "workload": case["workload"], "value": case["value"],
                   "expected": case["expected"], "fresh": fresh, "replay": replay,
                   "source_case_id": program["source_case_id"], "outcome": classify(fresh, replay)}
            records.append(row)
            log.write(json.dumps(row) + "\n")
            log.flush()
            print(f"  fresh={fresh['actual']} replay={replay['actual']} expected={case['expected']} "
                  f"outcome={row['outcome']}", flush=True)
    development = [json.loads(line) for line in (run / "development.jsonl").read_text().splitlines()]
    summary = summarize_study(records, development)
    write_json(run / "summary.json", summary)
    examples = [{**row, "original_source_cells": programs[row["workload"]]["original_cells"],
                 "source_trace_file": programs[row["workload"]]["source_trace_file"]}
                for row in records if row["outcome"].startswith("confirmed_")]
    write_json(run / "counterexamples.json", examples)
    text = report(run, summary, records)
    (run / "report.txt").write_text(text)
    load_frozen(run)
    print("\n" + text, flush=True)


async def execute(args):
    from nooa.secrets import load_secrets_into_env
    from nooa.tracing import flush_traces
    from nooa.unifiedllm import get_llm_client

    load_secrets_into_env()
    llm = get_llm_client(args.model)
    try:
        if args.phase == "capture":
            await capture(args, llm)
        else:
            if args.run is None:
                raise ValueError("--run is required for evaluation")
            await evaluate(args, llm, args.run.resolve())
    finally:
        await llm.aclose()
        flush_traces(timeout_millis=5000)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=("capture", "refreeze", "evaluate"), default="capture")
    parser.add_argument("--run", type=Path, help="Frozen study directory for evaluation")
    parser.add_argument("--model", default="baseline")
    parser.add_argument("--dataset", type=Path, default=ROOT / "data" / "format_variations.json")
    parser.add_argument("--output-root", type=Path, default=ROOT / "results" / "failure_study")
    parser.add_argument("--generate-only", action="store_true")
    args = parser.parse_args()
    if not args.dataset.exists():
        args.dataset.parent.mkdir(parents=True, exist_ok=True)
        write_json(args.dataset, make_failure_dataset())
    if args.generate_only:
        dataset = load_failure_dataset(args.dataset)
        print(f"Validated {len(dataset['cases'])} cases; no model requests.")
        return
    if args.phase == "refreeze":
        if args.run is None:
            parser.error("--run is required for refreeze")
        refreeze(args.run.resolve())
        return
    asyncio.run(execute(args))


if __name__ == "__main__":
    main()
