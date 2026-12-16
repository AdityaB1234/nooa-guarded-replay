"""Bounded live integration validation, separate from a blind research benchmark."""

import argparse
import asyncio
import copy
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import time

from nooa import Agent, strategy
from nooa.config import CodeActConfig
from nooa.strategies import CodeActStrategy

from .program_cache import ProgramCache
from .strategy import GuardedReplayStrategy, implementation_identity
from .trace_metrics import read_trace_metrics


def agent_type(policy):
    class ValidationAgent(Agent):
        """Compute from the current method inputs with Python. Keep parameters
        as variables; do not replace them with literal copies of example inputs.
        Each task is pure, independent of history, and fixed by its docstring.
        """
        @strategy(policy)
        async def paid_total(self, value:list[dict[str,int|bool]])->int:
            """Sum amount_cents from every record whose paid field is true.
            Values are integer cents, possibly negative or zero. Preserve
            duplicates, and return 0 for an empty list. Use current value.
            """
            ...

        @strategy(policy)
        async def normalize_date(self,value:str)->int:
            """Convert a valid date to integer YYYYMMDD using Python.
            Support YYYY-MM-DD, US MM/DD/YYYY, and DD Month YYYY with a full
            English month name. Preserve year/month/day from current value.
            """
            ...

        @strategy(policy)
        async def length_mm(self,value:list[dict[str,str]])->int:
            """Return the sum of current value's lengths in millimeters.
            Each record has nonnegative decimal-string amount and unit mm, cm,
            or m. Use each record's unit: factors 1, 10, 1000 respectively.
            Mixed units are valid; all conversions are exact integer millimeters.
            Empty list returns 0. Compute from current value with Python.
            """
            ...
    return ValidationAgent


def validation_cases():
    return [
        {"id":"paid-cold","method":"paid_total","value":[{"amount_cents":125,"paid":True},{"amount_cents":999,"paid":False}],"expected":125},
        {"id":"paid-new-values","method":"paid_total","value":[{"amount_cents":-5,"paid":True},{"amount_cents":200,"paid":True},{"amount_cents":70,"paid":False}],"expected":195},
        {"id":"paid-large-duplicates","method":"paid_total","value":[{"amount_cents":10**12,"paid":True}]*30,"expected":30*10**12},
        {"id":"paid-empty-guard-change","method":"paid_total","value":[],"expected":0},
        {"id":"date-cold","method":"normalize_date","value":"2026-03-05","expected":20260305},
        {"id":"date-us","method":"normalize_date","value":"12/31/2027","expected":20271231},
        {"id":"date-english","method":"normalize_date","value":"29 February 2028","expected":20280229},
        {"id":"date-iso-leap","method":"normalize_date","value":"2028-02-29","expected":20280229},
        {"id":"length-cold","method":"length_mm","value":[{"amount":"1.25","unit":"m"},{"amount":"12.5","unit":"cm"}],"expected":1375},
        {"id":"length-mixed","method":"length_mm","value":[{"amount":"1","unit":"m"},{"amount":"50","unit":"cm"},{"amount":"250","unit":"mm"}],"expected":1750},
        {"id":"length-fraction","method":"length_mm","value":[{"amount":"0.003","unit":"m"}],"expected":3},
        {"id":"length-zero","method":"length_mm","value":[{"amount":"0","unit":"mm"}],"expected":0},
    ]


async def run(args):
    from nooa.secrets import load_secrets_into_env
    from nooa.tracing import enable_tracing, exporters, flush_traces, session_scope
    from nooa.unifiedllm import get_llm_client

    load_secrets_into_env()
    llm=get_llm_client(args.model)
    run_id=datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    output=args.output_root/run_id
    output.mkdir(parents=True,exist_ok=False)
    enable_tracing(exporters=[exporters.journal_file(output/"traces")])
    cases=validation_cases()
    (output/"dataset.json").write_text(json.dumps(cases,indent=2)+"\n")
    fallback=CodeActStrategy(config=CodeActConfig(max_iterations=4,max_retries=1,max_tokens=4096,temperature=0,cell_timeout=10))
    policy=GuardedReplayStrategy(ProgramCache(output/"cache.sqlite"),namespace="runtime-validation-v1",pure=True,fallback=fallback)
    AgentType=agent_type(policy)
    request_count=0
    last_request=0.0
    rate_lock=asyncio.Lock()

    async def limit_requests(ctx,nxt):
        nonlocal request_count,last_request
        async with rate_lock:
            if request_count>=args.max_requests:
                raise RuntimeError("Validation model-call budget exhausted")
            await asyncio.sleep(max(0,60/args.rpm-(time.monotonic()-last_request)))
            request_count+=1
            last_request=time.monotonic()
        return await nxt(ctx)

    metadata={"mode":"live_runtime_integration_regression","model":llm.model,"alias":args.model,
              "scope":"12 integration cases across 3 fixed pure task contracts; not a blind benchmark or speedup study",
              "max_model_calls":args.max_requests,"request_pacing_rpm":args.rpm,
              "implementation_sha256":implementation_identity(),"started":run_id}
    snapshot=output/"source_snapshot"
    snapshot.mkdir()
    source_files=("strategy.py","provenance.py","program_cache.py","program_executor.py",
                  "format_executor.py","trace_metrics.py","runtime_validation.py")
    metadata["source_sha256"]={}
    for name in source_files:
        source=Path(__file__).with_name(name)
        shutil.copyfile(source,snapshot/name)
        metadata["source_sha256"][name]=hashlib.sha256(source.read_bytes()).hexdigest()
    (output/"metadata.json").write_text(json.dumps(metadata,indent=2)+"\n")
    rows=[]
    try:
        with (output/"results.jsonl").open("w") as log:
            for case in cases:
                row={"case_id":case["id"],"method":case["method"],"expected":case["expected"],
                     "actual":None,"correct":False,"error_type":None}
                agent=AgentType(llm=llm)
                unsubscribe=agent.runtime.event_manager.intercept("llm_call",limit_requests)
                before=len(policy.events)
                session=f"runtime-{run_id}-{case['id']}"
                start=time.perf_counter()
                with session_scope(session):
                    try:
                        row["actual"]=await asyncio.wait_for(getattr(agent,case["method"])(copy.deepcopy(case["value"])),timeout=120)
                        row["correct"]=type(row["actual"]) is int and row["actual"]==case["expected"]
                    except Exception as exc:
                        row["error_type"]=type(exc).__name__
                    finally:
                        unsubscribe()
                        row["seconds"]=time.perf_counter()-start
                        flush_traces(timeout_millis=5000)
                row["events"]=list(policy.events)[before:]
                row["trace_file"]=f"traces/{session}.nooa.jsonl"
                row.update(read_trace_metrics(output/row["trace_file"]))
                rows.append(row)
                log.write(json.dumps(row)+"\n")
                log.flush()
                print(f"{case['id']}: correct={row['correct']} model_requests={row['llm_requests']}",flush=True)
                if request_count>=args.max_requests and row["error_type"]:
                    break
    finally:
        policy.cache.close()
    tokens=[row["total_tokens"] for row in rows if row["llm_requests"]]
    summary={"cases":len(rows),"planned_cases":len(cases),"correct":sum(row["correct"] for row in rows),
             "errors":sum(row["error_type"] is not None for row in rows),
             "replay_cases":sum(any(event["route"]=="replay" for event in row["events"]) for row in rows),
             "model_requests":sum(row["llm_requests"] for row in rows),"observed_model_call_attempts":request_count,
             "total_tokens":sum(tokens) if all(token is not None for token in tokens) else None,
             "output_directory":str(output),"scope":metadata["scope"]}
    (output/"summary.json").write_text(json.dumps(summary,indent=2)+"\n")
    print(json.dumps(summary,indent=2))
    return 0 if len(rows)==len(cases) and all(row["correct"] for row in rows) else 1


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model",default="baseline")
    parser.add_argument("--max-requests",type=int,default=12)
    parser.add_argument("--rpm",type=float,default=24)
    parser.add_argument("--output-root",type=Path,default=Path("results/runtime_validation"))
    args=parser.parse_args()
    if args.max_requests<1 or not 0<args.rpm<=40:
        parser.error("Use a positive model-call budget and 0 < rpm <= 40")
    raise SystemExit(asyncio.run(run(args)))


if __name__=="__main__":
    main()
