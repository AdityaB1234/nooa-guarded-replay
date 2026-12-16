
import argparse
import ast
import contextlib
import copy
import hashlib
import io
import json
import math
import multiprocessing
import platform
import statistics
import time
from datetime import datetime, timezone
from pathlib import Path

from ..trace_metrics import read_trace_metrics
from .old_workloads import load_dataset


PROJECT_ROOT = Path(__file__).resolve().parents[3]
BUILTINS = {"sum": sum, "len": len, "min": min, "max": max, "abs": abs, "print": print}
SUPPORTED_NODES = (
    ast.Module, ast.Assign, ast.Expr, ast.Name, ast.Load, ast.Store, ast.Constant,
    ast.Call, ast.Subscript, ast.Slice, ast.List, ast.Tuple, ast.Dict,
    ast.GeneratorExp, ast.ListComp, ast.comprehension, ast.JoinedStr,
    ast.FormattedValue, ast.BinOp, ast.UnaryOp, ast.BoolOp, ast.Compare,
    ast.IfExp, ast.keyword, ast.Add, ast.Sub, ast.Mult, ast.Div, ast.FloorDiv,
    ast.Mod, ast.And, ast.Or, ast.Not, ast.USub, ast.UAdd, ast.Eq, ast.NotEq,
    ast.Lt, ast.LtE, ast.Gt, ast.GtE, ast.Is, ast.IsNot, ast.In, ast.NotIn,
)


class UnsupportedProgram(ValueError):
    pass


def program_tree(code: str) -> ast.Module:
    
    try:
        tree = ast.parse(code)
    except (SyntaxError, TypeError) as exc:
        raise UnsupportedProgram("Captured cell is not valid Python") from exc
    if not tree.body:
        raise UnsupportedProgram("Captured cell is empty")
    final = tree.body[-1]
    if not (isinstance(final, ast.Expr) and isinstance(final.value, ast.Call)
            and isinstance(final.value.func, ast.Name)
            and final.value.func.id == "return_result"
            and len(final.value.args) == 1 and not final.value.keywords):
        raise UnsupportedProgram("Cell must end with return_result(one_expression)")
    calls = [node for node in ast.walk(tree) if isinstance(node, ast.Call)
             and isinstance(node.func, ast.Name) and node.func.id == "return_result"]
    if len(calls) != 1:
        raise UnsupportedProgram("Only one terminal return_result call is supported")
    bindings = {"invoices"}
    for node in ast.walk(tree):
        if not isinstance(node, SUPPORTED_NODES):
            raise UnsupportedProgram(f"Unsupported Python construct: {type(node).__name__}")
        if isinstance(node, ast.Name):
            if node.id.startswith("_"):
                raise UnsupportedProgram("Private names are not supported")
            if isinstance(node.ctx, ast.Store):
                if node.id in BUILTINS or node.id in ("invoices", "return_result"):
                    raise UnsupportedProgram(f"Cannot rebind {node.id}")
                bindings.add(node.id)
        if isinstance(node, ast.Assign) and any(not isinstance(target, ast.Name) for target in node.targets):
            raise UnsupportedProgram("Assignments may only bind local variable names")
        if isinstance(node, ast.comprehension) and (node.is_async or not isinstance(node.target, ast.Name)):
            raise UnsupportedProgram("Only synchronous comprehensions with a name target are supported")
        if isinstance(node, ast.Call) and not (
            isinstance(node.func, ast.Name) and node.func.id in {*BUILTINS, "return_result"}
        ):
            raise UnsupportedProgram("Only supported builtins may be called")
    allowed_names = bindings | set(BUILTINS) | {"return_result"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and node.id not in allowed_names:
            raise UnsupportedProgram(f"Unresolved external name: {node.id}")
    tree.body[-1] = ast.copy_location(ast.Return(value=final.value.args[0]), final)
    function = ast.FunctionDef(
        name="cached_program",
        args=ast.arguments(posonlyargs=[], args=[ast.arg(arg="invoices")],
                           kwonlyargs=[], kw_defaults=[], defaults=[]),
        body=tree.body, decorator_list=[],
    )
    return ast.fix_missing_locations(ast.Module(body=[function], type_ignores=[]))


def compile_program(code: str):
    namespace = {"__builtins__": dict(BUILTINS)}
    exec(compile(program_tree(code), "<cached-development-program>", "exec"), namespace)
    return namespace["cached_program"]


def _worker(code: str, invoices: list[dict], connection) -> None:
    stdout, stderr = io.StringIO(), io.StringIO()
    record = {"actual": None, "error_type": None, "error_message": None,
              "execution_seconds": None, "preparation_seconds": None}
    try:
        started = time.perf_counter()
        program = compile_program(code)
        record["preparation_seconds"] = time.perf_counter() - started
        with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            started = time.perf_counter()
            try:
                result = program(invoices)
            finally:
                record["execution_seconds"] = time.perf_counter() - started
        record["actual"] = result if type(result) is int else None
        if type(result) is not int:
            record["error_type"] = "ReturnTypeError"
            record["error_message"] = f"Expected int, received {type(result).__name__}"
    except Exception as exc:
        record["error_type"] = type(exc).__name__
        record["error_message"] = str(exc)
    finally:
        record["stdout"] = stdout.getvalue()
        record["stderr"] = stderr.getvalue()
        connection.send(record)
        connection.close()


def run_cached(code: str, invoices: list[dict], timeout: float = 5.0) -> dict:
    context = multiprocessing.get_context("spawn")
    receiving, sending = context.Pipe(duplex=False)
    process = context.Process(target=_worker, args=(code, copy.deepcopy(invoices), sending))
    started = time.perf_counter()
    try:
        process.start()
        sending.close()
        if not receiving.poll(timeout):
            record = {"actual": None, "error_type": "ReplayTimeout",
                      "error_message": f"Worker did not return within {timeout} seconds",
                      "execution_seconds": None, "preparation_seconds": None,
                      "stdout": "", "stderr": ""}
        else:
            try:
                record = receiving.recv()
            except EOFError:
                record = {"actual": None, "error_type": "WorkerExited",
                          "error_message": "Worker exited without returning a result",
                          "execution_seconds": None, "preparation_seconds": None,
                          "stdout": "", "stderr": ""}
    finally:
        if process.pid is not None:
            process.join(timeout=0.1)
            if process.is_alive():
                process.terminate()
                process.join(timeout=1)
            if process.is_alive():
                process.kill()
                process.join()
        receiving.close()
        sending.close()
    record["end_to_end_seconds"] = time.perf_counter() - started
    return record


def extract_development_program(baseline_run: Path, source_case_id: str) -> tuple[dict, dict, list[dict]]:
    dataset = load_dataset(baseline_run / "dataset.json")
    source = next((case for case in dataset["cases"] if case["id"] == source_case_id), None)
    if source is None or source["split"] != "development":
        raise UnsupportedProgram("Program source must be a development case")
    rows = [json.loads(line) for line in (baseline_run / "results.jsonl").read_text().splitlines() if line.strip()]
    matches = [row for row in rows if row["case_id"] == source_case_id and row["repeat"] == 1]
    if len(matches) != 1 or not matches[0]["correct"] or matches[0]["error_type"] is not None:
        raise UnsupportedProgram("Source must have exactly one successful repeat-1 baseline result")
    row = matches[0]
    trace = (baseline_run / row["trace_file"]).resolve()
    if not trace.is_relative_to(baseline_run.resolve()):
        raise UnsupportedProgram("Source trace must belong to the selected baseline run")
    metrics = read_trace_metrics(trace)
    cells = metrics["code_cells"]
    if not metrics["trace_exists"] or len(cells) != 1 or cells[0]["error"] or not cells[0]["code"]:
        raise UnsupportedProgram("Source trace must contain exactly one successful generated cell")
    code = cells[0]["code"]
    program_tree(code)  
    artifact = {
        "schema_version": 1, "mode": "naive_single_program_replay",
        "source_case_id": source_case_id, "source_repeat": 1,
        "source_split": source["split"], "original_code": code,
        "source_trace_file": str(trace),
        "source_trace_sha256": hashlib.sha256(trace.read_bytes()).hexdigest(),
        "source_code_sha256": hashlib.sha256(code.encode()).hexdigest(),
        "source_model_requests": row["llm_requests"],
        "source_total_tokens": row["total_tokens"],
        "source_model_latency_seconds": row["latency_seconds"],
        "reuse_guards": [],
        "eligibility": "One successful cell using the supported Python subset and a terminal return_result call",
    }
    return artifact, source, dataset["cases"]


def distribution(values: list[float]) -> dict:
    ordered = sorted(values)
    return {"count": len(values), "mean": statistics.mean(values),
            "median": statistics.median(values),
            "p95": ordered[math.ceil(len(ordered) * 0.95) - 1],
            "min": ordered[0], "max": ordered[-1], "sum": sum(values)}


def compare(records: list[dict], baseline_rows: list[dict], build_seconds: float) -> dict:
    by_id = {row["case_id"]: row for row in baseline_rows}
    paired = [by_id[row["case_id"]] for row in records]
    successful_reuses = [row for row in records if row["error_type"] is None]
    false_reuses = [row for row in successful_reuses if not row["correct"] and by_id[row["case_id"]]["correct"]]
    baseline_latency = distribution([row["latency_seconds"] for row in paired])
    replay_latency = distribution([row["end_to_end_seconds"] for row in records])
    inner = [row["execution_seconds"] for row in records if row["execution_seconds"] is not None]
    return {
        "evaluation_cases": len(records), "baseline_correct": sum(row["correct"] for row in paired),
        "replay_correct": sum(row["correct"] for row in records),
        "replay_accuracy": sum(row["correct"] for row in records) / len(records),
        "replay_errors": sum(row["error_type"] is not None for row in records),
        "type_valid_reuses": len(successful_reuses),
        "false_reuses": len(false_reuses),
        "false_reuse_rate_among_type_valid_reuses": len(false_reuses) / len(successful_reuses) if successful_reuses else None,
        "false_reuse_definition": "Replay returns an int but is wrong on a case where recorded plain NOOA was correct",
        "baseline_model_requests": sum(row["llm_requests"] for row in paired),
        "replay_model_requests": 0, "new_model_requests_for_experiment": 0,
        "baseline_total_tokens": sum(row["total_tokens"] for row in paired) if all(row["total_tokens"] is not None for row in paired) else None,
        "replay_total_tokens": 0,
        "baseline_method_seconds": baseline_latency,
        "replay_end_to_end_seconds": replay_latency,
        "replay_execution_only_seconds": distribution(inner) if inner else None,
        "median_latency_ratio_baseline_to_replay": baseline_latency["median"] / replay_latency["median"],
        "extraction_and_development_validation_seconds": build_seconds,
        "replay_total_with_build_seconds": build_seconds + replay_latency["sum"],
        "incorrect_case_ids": [row["case_id"] for row in records if not row["correct"]],
    }


def format_report(summary: dict, artifact: dict, baseline_run: Path) -> str:
    return "\n".join([
        "NOOA Guarded Replay: naive replay comparison",
        f"Recorded baseline: {baseline_run}",
        f"Program source: {artifact['source_case_id']} (development split, repeat 1)",
        f"Evaluation cases: {summary['evaluation_cases']}",
        f"Plain NOOA correct: {summary['baseline_correct']}/{summary['evaluation_cases']}",
        f"Replay correct: {summary['replay_correct']}/{summary['evaluation_cases']}",
        f"Replay exceptions/type errors: {summary['replay_errors']}",
        f"False reuses: {summary['false_reuses']}",
        f"Plain NOOA model requests on these cases: {summary['baseline_model_requests']}",
        "New model requests for extraction, development validation, and evaluation: 0",
        f"Plain NOOA reported tokens on these cases: {summary['baseline_total_tokens']}",
        "Replay tokens: 0",
        f"Plain NOOA median method latency: {summary['baseline_method_seconds']['median']:.6f} s",
        f"Replay median end-to-end latency: {summary['replay_end_to_end_seconds']['median']:.6f} s",
        f"Observed median latency ratio: {summary['median_latency_ratio_baseline_to_replay']:.2f}x",
        f"Extraction + development validation: {summary['extraction_and_development_validation_seconds']:.6f} s",
        f"Historical source-call cost: {artifact['source_model_requests']} request(s), {artifact['source_total_tokens']} tokens",
        "",
        "The program was selected by its fixed development case ID, not by evaluation accuracy.",
        "Each replay receives fresh inputs and a fresh spawned process; reference answers stay in the parent harness.",
        "Replay timing includes worker startup, input transfer, compilation, execution, type checking, and cleanup.",
        "Extraction and source validation are reported separately; the historical source model call was already paid.",
        "This is a standalone prototype compared with previously recorded NOOA calls, not a NOOA strategy plugin.",
        "The observed latency ratio is one small run, not a general or statistically established speedup.",
        "Only one successful cell in a restricted Python subset is supported. Unsupported programs are rejected.",
        "There are no per-input reuse guards, taint analysis, semantic checks, or model fallback.",
        "One synthetic workload with a fixed schema cannot establish general replay reliability.",
        "False reuse counts type-valid wrong returns where recorded NOOA was correct; exceptions are reported separately.",
        "Dollar costs are unspecified because provider prices are not configured.",
    ]) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline-run", type=Path, required=True, help="Completed saved baseline directory")
    parser.add_argument("--source-case", default="dev_mixed", help="Fixed development case used to populate the cache")
    parser.add_argument("--output-root", type=Path, default=PROJECT_ROOT / "results" / "replay")
    parser.add_argument("--timeout", type=float, default=5.0, help="Worker timeout in seconds")
    args = parser.parse_args()
    if not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error("--timeout must be a positive finite number")
    baseline_run = args.baseline_run.resolve()
    build_start = time.perf_counter()
    artifact, development, cases = extract_development_program(baseline_run, args.source_case)
    validation = run_cached(artifact["original_code"], development["invoices"], args.timeout)
    if validation["error_type"] or validation["actual"] != development["expected"]:
        raise UnsupportedProgram("Extracted program failed its development example")
    artifact["development_validation"] = validation
    build_seconds = time.perf_counter() - build_start

    baseline_rows = [json.loads(line) for line in (baseline_run / "results.jsonl").read_text().splitlines() if line.strip()]
    evaluation = [case for case in cases if case["split"] == "evaluation"]
    if not evaluation:
        parser.error("The selected baseline has no evaluation cases")
    paired = [row for row in baseline_rows if row["split"] == "evaluation" and row["repeat"] == 1]
    if len(paired) != len(evaluation) or {row["case_id"] for row in paired} != {case["id"] for case in evaluation}:
        parser.error("Need exactly one repeat-1 baseline record for every evaluation case")
    output = args.output_root / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    output.mkdir(parents=True, exist_ok=False)

    def save(name, data):
        (output / name).write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")

    save("program.json", artifact)
    (output / "captured_code.py").write_text(artifact["original_code"] + "\n", encoding="utf-8")
    (output / "cached_program.py").write_text(ast.unparse(program_tree(artifact["original_code"])) + "\n", encoding="utf-8")
    save("metadata.json", {
        "mode": "naive_offline_replay", "baseline_run": str(baseline_run),
        "python_version": platform.python_version(), "worker_timeout_seconds": args.timeout,
        "source_case_id": args.source_case, "evaluation_case_ids": [case["id"] for case in evaluation],
        "dataset_sha256": hashlib.sha256((baseline_run / "dataset.json").read_bytes()).hexdigest(),
        "baseline_results_sha256": hashlib.sha256((baseline_run / "results.jsonl").read_bytes()).hexdigest(),
        "replay_source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "trace_metrics_source_sha256": hashlib.sha256((Path(__file__).resolve().parents[1] / "trace_metrics.py").read_bytes()).hexdigest(),
        "new_model_requests": 0,
    })
    records = []
    with (output / "results.jsonl").open("w", encoding="utf-8") as log:
        for case in evaluation:
            result = run_cached(artifact["original_code"], case["invoices"], args.timeout)
            result.update({"case_id": case["id"], "split": case["split"], "expected": case["expected"],
                           "correct": result["error_type"] is None and result["actual"] == case["expected"],
                           "input_records": len(case["invoices"]), "model_requests": 0})
            records.append(result)
            log.write(json.dumps(result) + "\n")
            log.flush()
            print(f"{case['id']}: correct={result['correct']} replay={result['end_to_end_seconds']:.4f}s", flush=True)
    summary = compare(records, paired, build_seconds)
    save("summary.json", summary)
    report = format_report(summary, artifact, baseline_run)
    (output / "report.txt").write_text(report, encoding="utf-8")
    print("\n" + report + f"Saved replay: {output}", flush=True)
    raise SystemExit(0 if summary["replay_correct"] == len(evaluation) else 1)


if __name__ == "__main__":
    main()
