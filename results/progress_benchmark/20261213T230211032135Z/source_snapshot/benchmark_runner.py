"""Frozen-program stress evaluation and matched live pilot (v3: progress_benchmark_v2).

Offline arms compare admission policies on one shared execution artifact:
naive, v1 (literal overwrite rule), v2 (frozen input_lineage_v2 + schema guard),
v3 variants, and v3 (the actual GuardedReplayStrategy decision + schema guard).
"""

import argparse
import asyncio
from collections import Counter
import copy
from datetime import datetime, timezone
import hashlib
from importlib.metadata import version
import json
import math
from pathlib import Path
import platform
import random
import re
import shutil
import sqlite3
import statistics
import time

from .admission import inspect_admission
from .benchmark_agent import PROMPT, SETTINGS, agent_type
from .benchmark_data import FAMILIES, make_benchmark, sha, validate_dataset
from .program_cache import ProgramCache, canonical, input_guard
from .program_executor import execute_program
from .legacy.input_lineage_v2 import analyze as analyze_v2
from .provenance import analyze
from .strategy import GuardedReplayStrategy
from .trace_metrics import read_trace_metrics

SOURCE_FILES=("benchmark_data.py","benchmark_agent.py","benchmark_runner.py","admission.py","provenance.py",
              "strategy.py","program_cache.py","program_executor.py","format_executor.py","trace_metrics.py","failure_workloads.py",
              "legacy/input_lineage_v2.py")
POLICIES=("naive","v1","v2","v3_no_numeric","v3_lineage_only","schema_only","v3")
PACKAGE=Path(__file__).parent
FROZEN_CACHE_TTL=365*86400  # evaluation caches must not expire during a checkpointed run


class BudgetExhausted(RuntimeError):
    """The pre-registered model-call cap for this phase was reached; the phase stops."""


class ServiceFailure(RuntimeError):
    """A provider/credential/timeout failure, not a task outcome; the phase stops."""


SERVICE_ERROR_TYPES={"TimeoutError","APIConnectionError","APIError","AuthenticationError","RateLimitError",
                     "ServiceUnavailableError","InternalServerError","BadRequestError","NotFoundError"}
# Provider failures reach the method as NOOA's "LLM API error ... Original error: ..." wrapper.
# Only that wrapper is searched: task-failure messages echo model output (e.g. "Got: 500").
PROVIDER_WRAPPER=re.compile(r"LLM API error|Original error:|Provider NOT provided")


def service_error(row):
    """Classify a method-call error as a service failure rather than a model/task outcome."""
    return bool(row.get("error_type")) and (row["error_type"] in SERVICE_ERROR_TYPES
                                             or bool(PROVIDER_WRAPPER.search(row.get("error_message") or "")))


def write_json(path,value):
    path.write_text(json.dumps(value,indent=2,sort_keys=True)+"\n")


def file_sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare(args):
    run_id=datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    run=args.output_root/run_id
    run.mkdir(parents=True,exist_ok=False)
    dataset=validate_dataset(make_benchmark(args.seed,args.per_family,args.pilot_per_family))
    write_json(run/"dataset.json",dataset)
    pilot=[case["id"] for case in dataset["cases"] if case["pilot"]]
    random.Random(args.seed+1).shuffle(pilot)
    snapshot=run/"source_snapshot"
    snapshot.mkdir()
    hashes={}
    for name in SOURCE_FILES:
        source=PACKAGE/name
        hashes[name]=file_sha(source)
        (snapshot/name).parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(source,snapshot/name)
    root=Path(__file__).resolve().parents[2]
    shutil.copyfile(root/"uv.lock",snapshot/"uv.lock")
    metadata={"study":"progress_benchmark_v2","policy_under_test":"input_lineage_v3","run_id":run_id,"dataset_sha256":file_sha(run/"dataset.json"),
              "source_sha256":hashes,"uv_lock_sha256":file_sha(root/"uv.lock"),"nooa_version":version("nooa"),
              "python_version":platform.python_version(),
              "capture_repeats":args.repeats,"model_alias":args.model,"settings":SETTINGS,"prompt":PROMPT,
              "request_pacing_rpm":args.rpm,"model_call_caps":{"capture":args.capture_max_requests,"live":args.live_max_requests},
              "pilot_order":pilot,"policies":list(POLICIES),
              "protocol":"Three captures per family, each from a different fixed development input. Full offline evaluation for every capture. Matched live pilot uses capture 1 and the actual GuardedReplayStrategy with program additions/deletions disabled after capture. Both arms receive the same numeric-precision prompt paragraph (plain: GuidedCodeActStrategy; guarded: numeric_guidance=True over plain CodeAct). Fresh agent per method call; paired route order alternates. No expected answer is passed to an agent or replay policy. Capture aborts on service failures; live aborts on service failures or repeated disagreement with the offline v3 prediction.",
              "scope":"Synthetic stress suite with new exact inputs and previously explored task formats. Frozen before execution; not a blind task-generalization or production-distribution benchmark."}
    write_json(run/"metadata.json",metadata)
    write_json(run/"metadata_lock.json",{"metadata.json_sha256":file_sha(run/"metadata.json")})
    return run


def load_run(run,*,frozen=False):
    lock_file=run/"metadata_lock.json"
    if not lock_file.exists() or file_sha(run/"metadata.json")!=json.loads(lock_file.read_text())["metadata.json_sha256"]:
        raise ValueError("Frozen run metadata changed or is unprotected")
    metadata=json.loads((run/"metadata.json").read_text())
    if file_sha(run/"dataset.json")!=metadata["dataset_sha256"]:
        raise ValueError("Frozen dataset changed")
    if set(metadata["source_sha256"])!=set(SOURCE_FILES):
        raise ValueError("Frozen implementation file list changed")
    for name,checksum in metadata["source_sha256"].items():
        if file_sha(PACKAGE/name)!=checksum or file_sha(run/"source_snapshot"/name)!=checksum:
            raise ValueError(f"Frozen implementation changed: {name}")
    root=PACKAGE.resolve().parents[1]
    environment={"uv_lock_sha256":file_sha(root/"uv.lock"),"nooa_version":version("nooa"),
                 "python_version":platform.python_version()}
    for field,current in environment.items():
        if metadata[field]!=current:
            raise ValueError(f"Frozen environment changed: {field}")
    dataset=validate_dataset(json.loads((run/"dataset.json").read_text()))
    if frozen:
        lock=json.loads((run/"frozen.json").read_text())
        for name in ("programs.json","captures.jsonl"):
            if file_sha(run/name)!=lock[name+"_sha256"]:
                raise ValueError(f"Captured programs changed: {name}")
    return metadata,dataset


class FrozenCache:
    """Use the production strategy while preventing evaluation-time learning."""
    def __init__(self,path):
        self.cache=ProgramCache(path,ttl_seconds=FROZEN_CACHE_TTL)
        self.frozen=False

    @property
    def accepts_writes(self):
        return not self.frozen

    def get(self,key):
        # A frozen cache never deletes, even an expired or invalid row.
        return self.cache.get(key,evict=not self.frozen)

    def put(self,*args,**kwargs):
        if self.frozen:
            raise PermissionError("Evaluation cache is frozen")
        return self.cache.put(*args,**kwargs)

    def delete(self,*args,**kwargs):
        if self.frozen:
            raise PermissionError("Evaluation cache is frozen")
        return self.cache.delete(*args,**kwargs)

    def fingerprint(self):
        with sqlite3.connect(self.cache.path) as db:
            # LRU timestamps can change on reads; programs and guards cannot.
            return sha(list(db.execute("SELECT key,payload,checksum,created FROM programs ORDER BY key")))


def policy_for(run,repeat):
    from nooa.config import CodeActConfig
    from nooa.strategies import CodeActStrategy
    cache=FrozenCache(run/f"cache-{repeat}.sqlite")
    # numeric_guidance appends the same paragraph GuidedCodeActStrategy gives the plain arm.
    policy=GuardedReplayStrategy(cache,namespace=f"progress-{run.name}-capture-{repeat}",pure=True,numeric_guidance=True,
                                fallback=CodeActStrategy(config=CodeActConfig(**SETTINGS)))
    return policy


class RequestBudget:
    def __init__(self,rpm,maximum):
        self.rpm,self.maximum=rpm,maximum
        self.calls=0
        self.last=0.0
        self.exhausted=False
        self.lock=asyncio.Lock()

    async def intercept(self,ctx,nxt):
        async with self.lock:
            if self.calls>=self.maximum:
                self.exhausted=True
                raise BudgetExhausted("Progress benchmark model-call budget exhausted")
            await asyncio.sleep(max(0,60/self.rpm-(time.monotonic()-self.last)))
            self.calls+=1
            self.last=time.monotonic()
        return await nxt(ctx)


def check_model_alias(alias):
    """Fail before any write or request when the alias is not configured."""
    from nooa.unifiedllm import registry
    registry.ensure_loaded()
    if alias not in registry.MODELS:
        raise SystemExit(f"Model alias {alias!r} is not configured; run `uv run --locked nooa connect` first")


def llm_setup(run,metadata):
    from nooa.secrets import load_secrets_into_env
    from nooa.tracing import enable_tracing,exporters
    from nooa.unifiedllm import get_llm_client
    load_secrets_into_env()
    llm=get_llm_client(metadata["model_alias"])
    enable_tracing(exporters=[exporters.journal_file(run/"traces")])
    return llm


async def method_call(llm,case,run,session,budget,policy=None):
    from nooa.tracing import session_scope,flush_traces
    agent=agent_type(policy)(llm=llm)
    unsubscribe=agent.runtime.event_manager.intercept("llm_call",budget.intercept)
    before=len(policy.events) if policy is not None else 0
    row={"actual":None,"correct":False,"error_type":None,"trace_file":f"traces/{session}.nooa.jsonl"}
    if (run/row["trace_file"]).exists():
        # NOOA's journal exporter appends: a rerun would silently double-count requests and cells.
        raise ValueError(f"Trace {row['trace_file']} already exists; start a new run instead of rerunning a phase")
    with session_scope(session):
        start=time.perf_counter()
        try:
            row["actual"]=await asyncio.wait_for(getattr(agent,case["method"])(copy.deepcopy(case["value"])),timeout=120)
            row["correct"]=type(row["actual"]) is int and row["actual"]==case["expected"]
        except Exception as exc:
            row["error_type"]=type(exc).__name__
            row["error_message"]=str(exc)[:800]
        finally:
            row["seconds"]=time.perf_counter()-start
            unsubscribe()
            flush_traces(timeout_millis=5000)
    if budget.exhausted:
        # Never record a budget stop as an ordinary case error or availability failure.
        raise BudgetExhausted(f"Model-call cap {budget.maximum} reached during {session}; this phase's outputs are incomplete")
    row.update(read_trace_metrics(run/row["trace_file"]))
    if row["llm_requests"]==0:
        row["total_tokens"]=0
    row["events"]=list(policy.events)[before:] if policy is not None else []
    row["route"]="replay" if any(event["route"]=="replay" for event in row["events"]) else "fresh_nooa"
    row["service_error"]=service_error(row)
    return row


async def capture(run,llm,budget):
    metadata,dataset=load_run(run)
    if (run/"captures.jsonl").exists():
        raise ValueError("Capture artifacts already exist; use a new run")
    programs=[]
    with (run/"captures.jsonl").open("w") as log:
        for repeat in range(1,metadata["capture_repeats"]+1):
            policy=policy_for(run,repeat)
            # Capture r uses each family's r-th development input, so captures differ in input.
            development=[case for case in dataset["cases"] if case["split"]=="development" and case["capture"]==repeat]
            for case in development:
                row=await method_call(llm,case,run,f"capture-{run.name}-{repeat}-{case['family']}",budget,policy)
                row.update(case_id=case["id"],family=case["family"],repeat=repeat)
                log.write(json.dumps(row)+"\n")
                log.flush()
                if row["service_error"]:
                    # Never freeze a program set that lost a capture to the service.
                    raise ServiceFailure(f"Capture {repeat} {case['family']}: {row['error_type']}: {row.get('error_message','')[:200]}")
                cells=[cell["code"] for cell in row["code_cells"]]
                errors=any(cell["error"] for cell in row["code_cells"])
                validation=execute_program(cells,{"value":case["value"]}) if cells and not errors else {"ok":False,"error_type":"MissingOrFailedCells"}
                eligible=bool(not row["error_type"] and validation["ok"] and type(validation["actual"]) is int
                              and canonical(validation["actual"])==canonical(row["actual"]))
                program={"family":case["family"],"repeat":repeat,"cells":cells,"eligible":eligible,
                         "source_correct":row["correct"],"source_actual":row["actual"],"source_case_id":case["id"],
                         "source_trace":row["trace_file"],"source_trace_sha256":file_sha(run/row["trace_file"]),
                         "validation":validation,"guard":input_guard({"value":case["value"]}),
                         "narrow_admission":inspect_admission(cells),
                         "lineage_v2_admission":analyze_v2(cells,["value"]),
                         "lineage_v3_no_numeric_admission":analyze(cells,["value"],numeric=False),
                         "lineage_admission":analyze(cells,["value"]),
                         "v3_available":any(event.get("stored") is True for event in row["events"])}
                programs.append(program)
                print(f"CAPTURE {repeat} {case['family']}: correct={row['correct']} eligible={eligible} cached={program['v3_available']}",flush=True)
            policy.cache.cache.close()
    write_json(run/"programs.json",programs)
    # The strategy's stored decision should equal the cold check plus the v3 analysis.
    mismatches=[{"family":p["family"],"capture":p["repeat"],"v3_available":p["v3_available"],
                 "predicted":bool(p["eligible"] and p["lineage_admission"]["admitted"])}
                for p in programs if p["v3_available"]!=bool(p["eligible"] and p["lineage_admission"]["admitted"])]
    available={f"{p['family']}/{p['repeat']}":p["v3_available"] for p in programs}
    write_json(run/"capture_check.json",{"mismatches":mismatches,"v3_available":available,
                                         "capture1_available":sum(p["v3_available"] for p in programs if p["repeat"]==1)})
    write_json(run/"frozen.json",{"frozen_at":datetime.now(timezone.utc).isoformat(),
                                  "programs.json_sha256":file_sha(run/"programs.json"),
                                  "captures.jsonl_sha256":file_sha(run/"captures.jsonl"),
                                  "cache_fingerprints":{str(r):FrozenCache(run/f"cache-{r}.sqlite").fingerprint()
                                                        for r in range(1,metadata["capture_repeats"]+1)}})
    for family_capture,stored in available.items():
        print(f"CAPTURE CHECK {family_capture}: v3_available={stored}",flush=True)
    if mismatches:
        print(f"CAPTURE CHECK: {len(mismatches)} program(s) where the strategy's decision differs from eligible+v3 analysis; "
              "live will refuse to run. Inspect captures.jsonl events.",flush=True)


def admission_route(program,value,policy):
    """Routing decisions use source and current input only; never labels.

    `eligible` already includes the cold-call check (independent replay equals the
    completed NOOA answer). v3 uses the actual strategy's stored decision.
    """
    if not program["eligible"]:
        return False,"source_ineligible"
    schema_ok=program["guard"]==input_guard({"value":value})
    if policy=="naive":
        return True,"unchecked_source"
    if policy=="v1":
        return (True,"v1_admitted") if program["narrow_admission"]["admitted"] else (False,"v1_rejected")
    if policy=="schema_only":
        return (True,"schema_admitted") if schema_ok else (False,"schema_guard_miss")
    lineage={"v2":program["lineage_v2_admission"]["admitted"],
             "v3_no_numeric":program["lineage_v3_no_numeric_admission"]["admitted"],
             "v3_lineage_only":program["v3_available"],
             "v3":program["v3_available"]}
    if policy not in lineage:
        raise ValueError("Unknown replay policy")
    if not lineage[policy]:
        return False,"lineage_or_candidate_rejected"
    if policy!="v3_lineage_only" and not schema_ok:
        return False,"schema_guard_miss"
    return True,"lineage_admitted"


def evaluate_offline(run):
    _,dataset=load_run(run,frozen=True)
    output=run/"offline.jsonl"
    if output.exists():
        raise ValueError("Offline evaluation already exists")
    programs=json.loads((run/"programs.json").read_text())
    count=0
    with output.open("w") as log:
        for program in programs:
            for case in dataset["cases"]:
                if case["split"]!="evaluation" or case["family"]!=program["family"]:
                    continue
                # All ablations share this pure execution artifact. Their offline
                # accuracy/coverage can be compared; these are not independent
                # latency measurements of three separately executed systems.
                replay=execute_program(program["cells"],{"value":case["value"]}) if program["eligible"] else {"ok":False,"actual":None,"error_type":"SourceIneligible"}
                strict=replay["ok"] and type(replay["actual"]) is int
                decisions={}
                for policy in POLICIES:
                    admitted,reason=admission_route(program,case["value"],policy)
                    accepted=bool(admitted and strict)
                    decisions[policy]={"admitted":admitted,"accepted":accepted,"reason":reason,
                                       "accepted_correct":accepted and replay["actual"]==case["expected"],
                                       "accepted_wrong":accepted and replay["actual"]!=case["expected"]}
                row={"case_id":case["id"],"family":case["family"],"category":case["category"],"repeat":program["repeat"],
                     "expected":case["expected"],"replay":replay,"policies":decisions,"pilot":case["pilot"]}
                log.write(json.dumps(row)+"\n")
                count+=1
            log.flush()
            print(f"OFFLINE capture={program['repeat']} family={program['family']} completed={count}",flush=True)


async def evaluate_live(run,llm,budget):
    metadata,dataset=load_run(run,frozen=True)
    if not (run/"offline.jsonl").exists():
        raise ValueError("Run the offline phase before the live phase")
    if (run/"live.jsonl").exists():
        raise ValueError("Live evaluation already exists; refusing to overwrite")
    check=json.loads((run/"capture_check.json").read_text())
    if check["mismatches"]:
        raise ValueError(f"Capture check failed: {check['mismatches']}")
    if check["capture1_available"]<1:
        raise ValueError("Capture 1 stored no v3 program; the guarded arm would be plain NOOA")
    policy=policy_for(run,1)
    policy.cache.frozen=True
    fingerprint=policy.cache.fingerprint()
    if fingerprint!=json.loads((run/"frozen.json").read_text())["cache_fingerprints"]["1"]:
        raise ValueError("cache-1.sqlite changed after capture")
    cases={case["id"]:case for case in dataset["cases"]}
    predicted={row["case_id"]:row["policies"]["v3"]["accepted"]
               for row in read_jsonl(run/"offline.jsonl") if row["repeat"]==1}
    errors=0
    disagreements=0
    try:
        with (run/"live.jsonl").open("w") as log:
            for index,case_id in enumerate(metadata["pilot_order"]):
                case=cases[case_id]
                row={"case_id":case_id,"family":case["family"],"category":case["category"],"expected":case["expected"]}
                for route in (("plain","guarded") if index%2==0 else ("guarded","plain")):
                    row[route]=await method_call(llm,case,run,f"live-{run.name}-{index:03}-{route}",budget,
                                                 policy if route=="guarded" else None)
                if policy.cache.fingerprint()!=fingerprint:
                    raise ValueError("Evaluation changed the frozen program cache")
                row["confirmed_false_reuse"]=bool(row["guarded"]["route"]=="replay" and not row["guarded"]["correct"] and row["plain"]["correct"])
                row["offline_v3_predicted_replay"]=predicted[case_id]
                row["route_matches_offline"]=(row["guarded"]["route"]=="replay")==predicted[case_id]
                log.write(json.dumps(row)+"\n")
                log.flush()
                print(f"LIVE {index+1}/{len(metadata['pilot_order'])} {case_id}: plain={row['plain']['correct']} guarded={row['guarded']['correct']} route={row['guarded']['route']}"
                      f"{'' if row['route_matches_offline'] else ' (DISAGREES with offline v3 prediction)'}",flush=True)
                if row["plain"]["service_error"] or row["guarded"]["service_error"]:
                    errors+=1
                    if errors>=3:
                        raise ServiceFailure("Three live pairs with service failures; stopping the live phase")
                disagreements+=not row["route_matches_offline"]
                if disagreements>=3:
                    raise ValueError("Live guarded routes disagree with the offline v3 prediction three times; "
                                     "stopping before the guarded arm is wasted (check cache key / replay timeouts)")
    finally:
        write_json(run/"cache_freeze_check.json",{"before":fingerprint,"after":policy.cache.fingerprint(),
                                                "unchanged":fingerprint==policy.cache.fingerprint()})
        policy.cache.cache.close()


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()] if path.exists() else []


def summarize(run):
    metadata,dataset=load_run(run,frozen=True)
    offline=read_jsonl(run/"offline.jsonl")
    live=read_jsonl(run/"live.jsonl")
    captures=read_jsonl(run/"captures.jsonl")

    def offline_group(rows,policy):
        decisions=[row["policies"][policy] for row in rows]
        return {"attempted":len(rows),"admitted":sum(d["admitted"] for d in decisions),
                "accepted":sum(d["accepted"] for d in decisions),"accepted_correct":sum(d["accepted_correct"] for d in decisions),
                "accepted_wrong":sum(d["accepted_wrong"] for d in decisions),
                "fallback_needed":sum(not d["accepted"] for d in decisions),
                "runtime_or_type_failures_after_admission":sum(d["admitted"] and not d["accepted"] for d in decisions)}

    def live_group(rows,route):
        values=[row[route] for row in rows]
        timings=sorted(value["seconds"] for value in values)
        tokens=[value["total_tokens"] for value in values]
        return {"cases":len(values),"correct":sum(value["correct"] for value in values),
                "errors":sum(value["error_type"] is not None for value in values),
                "replay_cases":sum(value["route"]=="replay" for value in values),
                "model_requests":sum(value["llm_requests"] for value in values),
                "total_tokens":sum(tokens) if all(token is not None for token in tokens) else None,
                "median_seconds":statistics.median(timings) if timings else None,
                "p95_seconds":timings[min(len(timings)-1,math.ceil(.95*len(timings))-1)] if timings else None,
                "total_seconds":sum(timings)}

    summary={"scope":metadata["scope"],"dataset_cases":len(dataset["cases"]),"evaluation_cases":sum(case["split"]=="evaluation" for case in dataset["cases"]),
             "development_cases":sum(case["split"]=="development" for case in dataset["cases"]),"capture_runs":len(captures),"capture_correct":sum(row["correct"] for row in captures),
             "capture_model_requests":sum(row["llm_requests"] for row in captures),"offline_attempts":len(offline),
             "offline":{policy:offline_group(offline,policy) for policy in POLICIES},
             "offline_by_family":{family:{policy:offline_group([row for row in offline if row["family"]==family],policy) for policy in POLICIES} for family in FAMILIES},
             "offline_by_capture":{str(repeat):{policy:offline_group([row for row in offline if row["repeat"]==repeat],policy) for policy in POLICIES} for repeat in range(1,metadata["capture_repeats"]+1)},
             "live_complete":len(live)==len(metadata["pilot_order"]),"live_cases":len(live),
             "live":{route:live_group(live,route) for route in ("plain","guarded")},
             "live_by_family":{family:{route:live_group([row for row in live if row["family"]==family],route) for route in ("plain","guarded")} for family in FAMILIES},
             "confirmed_false_reuses":sum(row["confirmed_false_reuse"] for row in live),
             "live_service_error_pairs":sum(bool(row["plain"].get("service_error") or row["guarded"].get("service_error")) for row in live),
             "live_route_disagreements":sum(not row.get("route_matches_offline",True) for row in live),
             "live_wrong_replays":sum(row["guarded"]["route"]=="replay" and not row["guarded"]["correct"] for row in live),
             "output_directory":str(run.resolve())}
    matched={row["case_id"]:row for row in live}
    first=[row for row in offline if row["repeat"]==1 and row["case_id"] in matched]
    summary["matched_naive"]={"cases":len(first),"correct":sum(row["replay"]["ok"] and type(row["replay"]["actual"]) is int and row["replay"]["actual"]==row["expected"] for row in first),
                               "confirmed_false_reuses":sum(row["policies"]["naive"]["accepted_wrong"] and matched[row["case_id"]]["plain"]["correct"] for row in first),
                               "not_accepted":sum(not row["policies"]["naive"]["accepted"] for row in first),
                               "source_ineligible":sum(row["replay"].get("error_type")=="SourceIneligible" for row in first),
                               "replay_exceptions":sum(not row["replay"]["ok"] and row["replay"].get("error_type")!="SourceIneligible" for row in first),
                               "type_failures":sum(row["replay"]["ok"] and type(row["replay"]["actual"]) is not int for row in first),
                               "model_requests":0,
                               "timing_note":"Offline cached-program execution; not a separately randomized live latency measurement."}
    write_json(run/"summary.json",summary)
    return summary


async def main_async(args):
    run=args.run or prepare(args)
    metadata,_=load_run(run)
    if args.phase=="prepare":
        print(run.resolve())
        return
    budgets={phase:RequestBudget(metadata["request_pacing_rpm"],cap) for phase,cap in metadata["model_call_caps"].items()}
    llm=None
    if args.phase=="live" and not (run/"offline.jsonl").exists():
        raise SystemExit("Run the offline phase before the live phase")  # checked before loading credentials
    if args.phase in ("all","capture","live"):
        check_model_alias(metadata["model_alias"])  # before credentials, traces or any request
        llm=llm_setup(run,metadata)
        model_file=run/"model_identity.json"
        if model_file.exists() and json.loads(model_file.read_text())["model"]!=llm.model:
            raise ValueError("Saved alias points to a different model")
        if not model_file.exists():
            write_json(model_file,{"model":llm.model,"client_type":type(llm).__name__})
    try:
        if args.phase in ("all","capture"):
            await capture(run,llm,budgets["capture"])
        if args.phase in ("all","offline"):
            evaluate_offline(run)
        if args.phase in ("all","live"):
            await evaluate_live(run,llm,budgets["live"])
    finally:
        for phase,budget in budgets.items():
            if budget.calls or budget.exhausted:
                path=run/f"request_budget_{phase}.json"
                if path.exists():
                    path=run/f"request_budget_{phase}_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')}.json"
                write_json(path,{"admitted_model_calls":budget.calls,"cap":budget.maximum,
                                 "rpm":budget.rpm,"exhausted":budget.exhausted})
    if args.phase in ("all","summarize","live","offline"):
        summary=summarize(run)
        print(json.dumps(summary,indent=2),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase",choices=("all","prepare","capture","offline","live","summarize"),default="all")
    parser.add_argument("--run",type=Path)
    parser.add_argument("--output-root",type=Path,default=Path("results/progress_benchmark"))
    parser.add_argument("--model",default="baseline")
    parser.add_argument("--seed",type=int,default=5832030)
    parser.add_argument("--per-family",type=int,default=60)
    parser.add_argument("--pilot-per-family",type=int,default=12)
    parser.add_argument("--repeats",type=int,default=3)
    parser.add_argument("--rpm",type=float,default=24)
    parser.add_argument("--capture-max-requests",type=int,default=120,help="Model-call cap for the capture phase, fixed at prepare")
    parser.add_argument("--live-max-requests",type=int,default=400,help="Model-call cap for the live phase, fixed at prepare")
    args=parser.parse_args()
    if not 1<=args.repeats<=3:
        parser.error("--repeats must be 1-3: the dataset has three development inputs per family")
    if args.capture_max_requests<1 or args.live_max_requests<1 or not 0<args.rpm<=40:
        parser.error("Positive budgets and 0 < rpm <= 40 required")
    if args.phase not in ("all","prepare") and args.run is None:
        parser.error("--run is required for resuming a phase")
    asyncio.run(main_async(args))


if __name__=="__main__":
    main()
