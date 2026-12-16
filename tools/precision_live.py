import asyncio
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path
import shutil
import sys

PROJECT=next((root for root in Path(__file__).resolve().parents if (root/'pyproject.toml').exists() and (root/'src/nooa_guarded_replay').exists()), None)
if PROJECT is None:
    raise SystemExit('Run this tool from inside the nooa-guarded-replay checkout')
sys.path.insert(0,str(PROJECT/'src'))
from nooa.config import CodeActConfig
from nooa.strategies import CodeActStrategy
from nooa.secrets import load_secrets_into_env
from nooa.tracing import enable_tracing,exporters
from nooa.unifiedllm import get_llm_client
from nooa_guarded_replay.benchmark_agent import SETTINGS
from nooa_guarded_replay.benchmark_runner import RequestBudget,method_call,write_json
from nooa_guarded_replay.legacy.old_precision import PrecisionGuardedReplayStrategy
from nooa_guarded_replay.program_cache import ProgramCache


async def main():
    load_secrets_into_env()
    llm=get_llm_client('baseline')
    run=PROJECT/'results/precision_regression'/datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    run.mkdir(parents=True)
    enable_tracing(exporters=[exporters.journal_file(run/'traces')])
    policy=PrecisionGuardedReplayStrategy(ProgramCache(run/'cache.sqlite'),namespace='numeric-live-regression-v1',pure=True,
        fallback=CodeActStrategy(config=CodeActConfig(**SETTINGS)))
    cases=[
      {'id':'unit-cold','method':'total_length_mm','value':[{'amount':'1.137','unit':'m'},{'amount':'0.863','unit':'m'}],'expected':2000},
      {'id':'unit-precision-duplicate','method':'total_length_mm','value':[{'amount':'65.017','unit':'m'}]*5,'expected':325085},
      {'id':'unit-mixed','method':'total_length_mm','value':[{'amount':'333','unit':'mm'},{'amount':'0.5','unit':'m'}],'expected':833},
      {'id':'unit-other-fraction','method':'total_length_mm','value':[{'amount':'12.3','unit':'cm'},{'amount':'0.007','unit':'m'}],'expected':130},
    ]
    write_json(run/'dataset.json',cases)
    snapshot=run/'source_snapshot';snapshot.mkdir()
    for name in ('precision.py','strategy.py','provenance.py','program_executor.py','program_cache.py','benchmark_agent.py'):
        shutil.copyfile(PROJECT/'src/nooa_guarded_replay'/name,snapshot/name)
    write_json(run/'metadata.json',{'mode':'post_failure_numeric_guard_regression','model':llm.model,
        'scope':'Developed after observing the v2 numeric failure. This is a targeted regression, not blind validation.',
        'source_sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in snapshot.iterdir()}})
    budget=RequestBudget(24,12)
    rows=[]
    with (run/'results.jsonl').open('w') as log:
        for case in cases:
            row=await method_call(llm,case,run,f'precision-{run.name}-{case["id"]}',budget,policy)
            row.update(case_id=case['id'],expected=case['expected'])
            log.write(json.dumps(row)+'\n');log.flush();rows.append(row)
            print(case['id'],row['correct'],row['route'],row['llm_requests'],flush=True)
    summary={'cases':len(rows),'correct':sum(row['correct'] for row in rows),
        'replay_cases':sum(row['route']=='replay' for row in rows),'model_requests':sum(row['llm_requests'] for row in rows),
        'output_directory':str(run),'scope':'Post-failure targeted regression; not an independent held-out result.'}
    write_json(run/'summary.json',summary)
    policy.cache.close()
    print(json.dumps(summary,indent=2))


if __name__=='__main__':
    asyncio.run(main())
