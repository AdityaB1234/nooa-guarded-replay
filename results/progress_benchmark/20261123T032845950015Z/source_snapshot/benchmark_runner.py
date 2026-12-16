"""Frozen-program stress evaluation and matched live pilot for the progress report."""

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
import shutil
import sqlite3
import statistics
import time

from .admission import inspect_admission
from .benchmark_agent import agent_type, SETTINGS
from .benchmark_data import FAMILIES, make_benchmark, sha, validate_dataset
from .program_cache import ProgramCache, canonical, input_guard
from .program_executor import execute_program
from .provenance import analyze
from .strategy import GuardedReplayStrategy
from .trace_metrics import read_trace_metrics

SOURCE_FILES=("benchmark_data.py","benchmark_agent.py","benchmark_runner.py","admission.py","provenance.py",
              "strategy.py","program_cache.py","program_executor.py","format_executor.py","trace_metrics.py","failure_workloads.py")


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
        source=Path(__file__).with_name(name)
        hashes[name]=file_sha(source)
        shutil.copyfile(source,snapshot/name)
    root=Path(__file__).resolve().parents[2]
    shutil.copyfile(root/"uv.lock",snapshot/"uv.lock")
    metadata={"study":"progress_benchmark_v1","run_id":run_id,"dataset_sha256":file_sha(run/"dataset.json"),
              "source_sha256":hashes,"uv_lock_sha256":file_sha(root/"uv.lock"),"nooa_version":version("nooa"),
              "python_version":platform.python_version(),
              "capture_repeats":args.repeats,"model_alias":args.model,"settings":SETTINGS,
              "request_pacing_rpm":args.rpm,"model_call_cap":args.max_requests,"pilot_order":pilot,
              "protocol":"Three independent captures per family; one fixed development input each. Full offline evaluation for every capture. Matched live pilot uses capture 1 and the actual GuardedReplayStrategy with program additions/deletions disabled after capture. Fresh agent per method call; paired route order alternates. No expected answer is passed to an agent or replay policy.",
              "scope":"Synthetic stress suite with new exact inputs and previously explored task formats. Frozen before execution; not a blind task-generalization or production-distribution benchmark."}
    write_json(run/"metadata.json",metadata)
    return run


def load_run(run,*,frozen=False):
    metadata=json.loads((run/"metadata.json").read_text())
    if file_sha(run/"dataset.json")!=metadata["dataset_sha256"]:
        raise ValueError("Frozen dataset changed")
    for name,checksum in metadata["source_sha256"].items():
        if file_sha(Path(__file__).with_name(name))!=checksum or file_sha(run/"source_snapshot"/name)!=checksum:
            raise ValueError(f"Frozen implementation changed: {name}")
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
        self.cache=ProgramCache(path)
        self.frozen=False

    def get(self,key):
        return self.cache.get(key)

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
    policy=GuardedReplayStrategy(cache,namespace=f"progress-{run.name}-capture-{repeat}",pure=True,
                                fallback=CodeActStrategy(config=CodeActConfig(**SETTINGS)))
    return policy


class RequestBudget:
    def __init__(self,rpm,maximum):
        self.rpm,self.maximum=rpm,maximum
        self.calls=0
        self.last=0.0
        self.lock=asyncio.Lock()

    async def intercept(self,ctx,nxt):
        async with self.lock:
            if self.calls>=self.maximum:
                raise RuntimeError("Progress benchmark model-call budget exhausted")
            await asyncio.sleep(max(0,60/self.rpm-(time.monotonic()-self.last)))
            self.calls+=1
            self.last=time.monotonic()
        return await nxt(ctx)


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
    row.update(read_trace_metrics(run/row["trace_file"]))
    if row["llm_requests"]==0:
        row["total_tokens"]=0
    row["events"]=list(policy.events)[before:] if policy is not None else []
    row["route"]="replay" if any(event["route"]=="replay" for event in row["events"]) else "fresh_nooa"
    return row


async def capture(run,llm,budget):
    metadata,dataset=load_run(run)
    if (run/"captures.jsonl").exists():
        raise ValueError("Capture artifacts already exist; use a new run")
    development=[case for case in dataset["cases"] if case["split"]=="development"]
    programs=[]
    with (run/"captures.jsonl").open("w") as log:
        for repeat in range(1,metadata["capture_repeats"]+1):
            policy=policy_for(run,repeat)
            for case in development:
                row=await method_call(llm,case,run,f"capture-{run.name}-{repeat}-{case['family']}",budget,policy)
                row.update(case_id=case["id"],family=case["family"],repeat=repeat)
                log.write(json.dumps(row)+"\n")
                log.flush()
                cells=[cell["code"] for cell in row["code_cells"]]
                errors=any(cell["error"] for cell in row["code_cells"])
                validation=execute_program(cells,{"value":case["value"]}) if cells and not errors else {"ok":False,"error_type":"MissingOrFailedCells"}
                eligible=bool(not row["error_type"] and validation["ok"] and type(validation["actual"]) is int
                              and canonical(validation["actual"])==canonical(row["actual"]))
                program={"family":case["family"],"repeat":repeat,"cells":cells,"eligible":eligible,
                         "source_correct":row["correct"],"source_actual":row["actual"],"source_case_id":case["id"],
                         "source_trace":row["trace_file"],"source_trace_sha256":file_sha(run/row["trace_file"]),
                         "validation":validation,"guard":input_guard({"value":case["value"]}),
                         "narrow_admission":inspect_admission(cells),"lineage_admission":analyze(cells,["value"]),
                         "v2_available":any(event.get("stored") is True for event in row["events"])}
                programs.append(program)
                print(f"CAPTURE {repeat} {case['family']}: correct={row['correct']} eligible={eligible} cached={program['v2_available']}",flush=True)
            policy.cache.cache.close()
    write_json(run/"programs.json",programs)
    write_json(run/"frozen.json",{"frozen_at":datetime.now(timezone.utc).isoformat(),
                                  "programs.json_sha256":file_sha(run/"programs.json"),
                                  "captures.jsonl_sha256":file_sha(run/"captures.jsonl")})


def admission_route(program,value,policy):
    """Routing decisions use source and current input only; never labels."""
    if not program["eligible"]:
        return False,"source_ineligible"
    if policy=="naive":
        return True,"unchecked_source"
    if policy=="narrow":
        return (True,"narrow_admitted") if program["narrow_admission"]["admitted"] else (False,"narrow_rejected")
    if policy!="lineage":
        raise ValueError("Unknown replay policy")
    if not program["v2_available"] or not program["lineage_admission"]["admitted"]:
        return False,"lineage_or_candidate_rejected"
    if program["guard"]!=input_guard({"value":value}):
        return False,"schema_guard_miss"
    return True,"lineage_and_schema_admitted"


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
                for policy in ("naive","narrow","lineage"):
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
    if (run/"live.jsonl").exists():
        raise ValueError("Live evaluation already exists; refusing to overwrite")
    policy=policy_for(run,1)
    policy.cache.frozen=True
    fingerprint=policy.cache.fingerprint()
    cases={case["id"]:case for case in dataset["cases"]}
    errors=0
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
                log.write(json.dumps(row)+"\n")
                log.flush()
                print(f"LIVE {index+1}/{len(metadata['pilot_order'])} {case_id}: plain={row['plain']['correct']} guarded={row['guarded']['correct']} route={row['guarded']['route']}",flush=True)
                errors=errors+1 if row["plain"]["error_type"] and row["guarded"]["error_type"] else 0
                if errors>=3 or budget.calls>=budget.maximum:
                    break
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
             "development_cases":4,"capture_runs":len(captures),"capture_correct":sum(row["correct"] for row in captures),
             "capture_model_requests":sum(row["llm_requests"] for row in captures),"offline_attempts":len(offline),
             "offline":{policy:offline_group(offline,policy) for policy in ("naive","narrow","lineage")},
             "offline_by_family":{family:{policy:offline_group([row for row in offline if row["family"]==family],policy) for policy in ("naive","narrow","lineage")} for family in FAMILIES},
             "offline_by_capture":{str(repeat):{policy:offline_group([row for row in offline if row["repeat"]==repeat],policy) for policy in ("naive","narrow","lineage")} for repeat in range(1,metadata["capture_repeats"]+1)},
             "live_complete":len(live)==len(metadata["pilot_order"]),"live_cases":len(live),
             "live":{route:live_group(live,route) for route in ("plain","guarded")},
             "live_by_family":{family:{route:live_group([row for row in live if row["family"]==family],route) for route in ("plain","guarded")} for family in FAMILIES},
             "confirmed_false_reuses":sum(row["confirmed_false_reuse"] for row in live),
             "live_wrong_replays":sum(row["guarded"]["route"]=="replay" and not row["guarded"]["correct"] for row in live),
             "output_directory":str(run.resolve())}
    matched={row["case_id"]:row for row in live}
    first=[row for row in offline if row["repeat"]==1 and row["case_id"] in matched]
    summary["matched_naive"]={"cases":len(first),"correct":sum(row["replay"]["ok"] and type(row["replay"]["actual"]) is int and row["replay"]["actual"]==row["expected"] for row in first),
                               "confirmed_false_reuses":sum(row["policies"]["naive"]["accepted_wrong"] and matched[row["case_id"]]["plain"]["correct"] for row in first),
                               "exceptions_or_type_failures":sum(not row["policies"]["naive"]["accepted"] for row in first),"model_requests":0,
                               "timing_note":"Offline cached-program execution; not a separately randomized live latency measurement."}
    write_json(run/"summary.json",summary)
    return summary


async def main_async(args):
    run=args.run or prepare(args)
    metadata,_=load_run(run)
    if args.phase=="prepare":
        print(run.resolve())
        return
    budget=RequestBudget(metadata["request_pacing_rpm"],metadata["model_call_cap"])
    llm=None
    if args.phase in ("all","capture","live"):
        llm=llm_setup(run,metadata)
        model_file=run/"model_identity.json"
        if model_file.exists() and json.loads(model_file.read_text())["model"]!=llm.model:
            raise ValueError("Saved alias points to a different model")
        if not model_file.exists():
            write_json(model_file,{"model":llm.model,"client_type":type(llm).__name__})
    if args.phase in ("all","capture"):
        await capture(run,llm,budget)
    if args.phase in ("all","offline"):
        evaluate_offline(run)
    if args.phase in ("all","live"):
        await evaluate_live(run,llm,budget)
    if args.phase in ("all","summarize","live","offline"):
        summary=summarize(run)
        print(json.dumps(summary,indent=2),flush=True)
    if llm is not None:
        write_json(run/f"request_budget_{args.phase}.json",{"admitted_model_calls":budget.calls,"cap":budget.maximum,"rpm":budget.rpm})


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase",choices=("all","prepare","capture","offline","live","summarize"),default="all")
    parser.add_argument("--run",type=Path)
    parser.add_argument("--output-root",type=Path,default=Path("results/progress_benchmark"))
    parser.add_argument("--model",default="baseline")
    parser.add_argument("--seed",type=int,default=5832026)
    parser.add_argument("--per-family",type=int,default=60)
    parser.add_argument("--pilot-per-family",type=int,default=12)
    parser.add_argument("--repeats",type=int,default=3)
    parser.add_argument("--rpm",type=float,default=24)
    parser.add_argument("--max-requests",type=int,default=160)
    args=parser.parse_args()
    if args.repeats<1 or args.max_requests<1 or not 0<args.rpm<=40:
        parser.error("Positive repeats/budget and 0 < rpm <= 40 required")
    if args.phase not in ("all","prepare") and args.run is None:
        parser.error("--run is required for resuming a phase")
    asyncio.run(main_async(args))


if __name__=="__main__":
    main()
