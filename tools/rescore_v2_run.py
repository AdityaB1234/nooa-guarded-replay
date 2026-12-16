import argparse
from collections import Counter
import json
from pathlib import Path
import sys

PROJECT = next((root for root in Path(__file__).resolve().parents
                if (root/'pyproject.toml').exists() and (root/'src/nooa_guarded_replay').exists()), None)
if PROJECT is None:
    raise SystemExit('Run this tool from inside the nooa-guarded-replay checkout')
sys.path.insert(0, str(PROJECT/'src'))
from nooa_guarded_replay.legacy.overwrite_v1 import inspect_admission
from nooa_guarded_replay.legacy.input_lineage_v2 import analyze as analyze_v2
from nooa_guarded_replay.program_cache import input_guard
from nooa_guarded_replay.provenance import POLICY, analyze as analyze_v3, contains_float

POLICIES = ("naive", "v1", "v2", "v3_no_numeric", "v3_lineage_only", "schema_only", "v3")
V2_SUMMARY_NAMES = {"naive": "naive", "v1": "narrow", "v2": "lineage"}


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def check_program(program, recorded_v2):
    v1 = inspect_admission(program["cells"])
    v2 = analyze_v2(program["cells"], ["value"])
    for name, recomputed, recorded in (("v1", v1, program["narrow_admission"]), ("v2", v2, recorded_v2)):
        if recomputed["admitted"] != recorded["admitted"]:
            raise SystemExit(f"{name} decision not reproduced for {program['family']} capture {program['repeat']}: "
                             f"recorded {recorded['admitted']}, recomputed {recomputed['admitted']}")


def route(program, value, policy, cache):
    if not program["eligible"]:
        return False, "source_ineligible"
    schema_ok = program["guard"] == input_guard({"value": value})
    if policy == "naive":
        return True, "unchecked_source"
    if policy == "v1":
        return (True, "admitted") if program["narrow_admission"]["admitted"] else (False, "admission_rejected")
    if policy == "schema_only":
        return (True, "admitted") if schema_ok else (False, "schema_guard_miss")
    if policy == "v2":
        admitted = program["v2_available"] and program["lineage_admission"]["admitted"]
    else:
        floats = ("value",) if contains_float(value) else ()
        key = (id(program), policy, floats)
        if key not in cache:
            cache[key] = analyze_v3(program["cells"], ["value"], numeric=policy != "v3_no_numeric", float_inputs=floats)
        admitted = cache[key]["admitted"]
    if not admitted:
        return False, "admission_rejected"
    if policy != "v3_lineage_only" and not schema_ok:
        return False, "schema_guard_miss"
    return True, "admitted"


def outcome(row, admitted, reason):
    replay = row["replay"]
    if not admitted:
        return reason
    if not replay["ok"]:
        return "replay_exception"
    if type(replay["actual"]) is not int:
        return "type_failure"
    return "accepted_correct" if replay["actual"] == row["expected"] else "accepted_wrong"


def group(rows, policy):
    counts = Counter(row["outcomes"][policy] for row in rows)
    accepted = counts["accepted_correct"] + counts["accepted_wrong"]
    return {"attempted": len(rows), "accepted": accepted,
            "accepted_correct": counts["accepted_correct"], "accepted_wrong": counts["accepted_wrong"],
            "coverage": accepted / len(rows) if rows else None,
            "accepted_wrong_rate": counts["accepted_wrong"] / accepted if accepted else None,
            "not_accepted": len(rows) - accepted,
            "not_accepted_by_reason": {reason: counts[reason] for reason in
                                       ("source_ineligible", "admission_rejected", "schema_guard_miss",
                                        "replay_exception", "type_failure")}}


def main(run, out):
    dataset = json.loads((run/"dataset.json").read_text())
    programs = json.loads((run/"programs.json").read_text())
    offline = read_jsonl(run/"offline.jsonl")
    v2_summary = json.loads((run/"summary.json").read_text())
    cases = {case["id"]: case for case in dataset["cases"]}
    by_slot = {(p["family"], p["repeat"]): p for p in programs}

    for program in programs:
        check_program(program, program["lineage_admission"])

    cache = {}
    rows = []
    for row in offline:
        program = by_slot[(row["family"], row["repeat"])]
        value = cases[row["case_id"]]["value"]
        outcomes = {}
        for policy in POLICIES:
            admitted, reason = route(program, value, policy, cache)
            outcomes[policy] = outcome(row, admitted, reason)
        rows.append({"case_id": row["case_id"], "family": row["family"], "category": row["category"],
                     "repeat": row["repeat"], "pilot": row["pilot"], "expected": row["expected"],
                     "replay_actual": row["replay"].get("actual"), "outcomes": outcomes})

    for policy, old in V2_SUMMARY_NAMES.items():
        mine, theirs = group(rows, policy), v2_summary["offline"][old]
        for field in ("accepted", "accepted_correct", "accepted_wrong"):
            if mine[field] != theirs[field]:
                raise SystemExit(f"{policy}.{field}: recomputed {mine[field]} but the v2 summary says {theirs[field]}")

    families = sorted({row["family"] for row in rows})
    repeats = sorted({row["repeat"] for row in rows})
    admissions = []
    for program in programs:
        v3 = analyze_v3(program["cells"], ["value"])
        v3_no_numeric = analyze_v3(program["cells"], ["value"], numeric=False)
        admissions.append({"family": program["family"], "capture": program["repeat"], "eligible": program["eligible"],
                           "v1": program["narrow_admission"]["admitted"],
                           "v2": program["v2_available"] and program["lineage_admission"]["admitted"],
                           "v3_no_numeric": program["eligible"] and v3_no_numeric["admitted"],
                           "v3": program["eligible"] and v3["admitted"],
                           "v3_findings": sorted({f if isinstance(f, str) else json.dumps(f, sort_keys=True)
                                                  for f in v3.get("findings", [])})})

    wrong = [{"case_id": row["case_id"], "capture": row["repeat"], "expected": row["expected"],
              "replay": row["replay_actual"],
              "accepted_by": [p for p in POLICIES if row["outcomes"][p] == "accepted_wrong"]}
             for row in rows if any(row["outcomes"][p] == "accepted_wrong" for p in POLICIES)]

    summary = {
        "label": "after-the-fact re-scoring of the v2 run under v3 admission; not an independent evaluation",
        "source_run": run.name, "v3_policy": POLICY, "policies": list(POLICIES),
        "checks": {"v1_and_v2_decisions_reproduced": len(programs),
                   "naive_v1_v2_totals_match_v2_summary": True},
        "approximations": [
            "v3 availability = v2 cold check (eligible) and the v3 analyzer; shadowed-builtin check not re-run",
            "float_inputs computed per case from the current value, as the v3 strategy does on warm calls",
            "replay outcomes are the v2 run's saved executions; nothing was re-executed"],
        "offline": {p: group(rows, p) for p in POLICIES},
        "offline_by_family": {f: {p: group([r for r in rows if r["family"] == f], p) for p in POLICIES} for f in families},
        "offline_by_capture": {str(c): {p: group([r for r in rows if r["repeat"] == c], p) for p in POLICIES} for c in repeats},
        "program_admissions": admissions,
        "accepted_wrong_cases": wrong,
    }
    out.mkdir(parents=True, exist_ok=True)
    write_json(out/"summary.json", summary)
    with (out/"rows.jsonl").open("w") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True) + "\n")
    print(f"{'policy':<16}{'accepted':>9}{'wrong':>7}{'coverage':>10}")
    for policy in POLICIES:
        g = summary["offline"][policy]
        print(f"{policy:<16}{g['accepted']:>9}{g['accepted_wrong']:>7}{g['coverage']:>10.3f}")
    print(f"Wrote {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    run = args.run.resolve()
    main(run, (args.out or PROJECT/"results/rescore"/f"{run.name}_under_v3").resolve())
