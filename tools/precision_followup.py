import contextlib
from datetime import datetime,timezone
import hashlib
import io
import json
import multiprocessing
from pathlib import Path
import sys

PROJECT=next((root for root in Path(__file__).resolve().parents if (root/'pyproject.toml').exists() and (root/'src/nooa_guarded_replay').exists()), None)
if PROJECT is None:
    raise SystemExit('Run this tool from inside the nooa-guarded-replay checkout')
sys.path.insert(0,str(PROJECT/'src'))


def worker(cells,values,sender):
    from nooa_guarded_replay.program_executor import compile_program
    try:
        import resource
        resource.setrlimit(resource.RLIMIT_CPU,(4,5))
        program=compile_program(cells,['value'])
        outputs=[]
        with contextlib.redirect_stdout(io.StringIO()):
            for value in values:
                try:
                    outputs.append({'actual':program(value),'error_type':None})
                except Exception as exc:
                    outputs.append({'actual':None,'error_type':type(exc).__name__})
        sender.send(outputs)
    finally:
        sender.close()


def main():
    from nooa_guarded_replay.benchmark_data import make_benchmark
    from nooa_guarded_replay.program_cache import input_guard
    from nooa_guarded_replay.trace_metrics import read_trace_metrics
    from nooa_guarded_replay.legacy.old_precision import inspect_numeric_precision
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--capture-run',type=Path,required=True)
    capture=parser.parse_args().capture_run
    source_case=json.loads((capture/'dataset.json').read_text())[0]
    source_record=json.loads((capture/'results.jsonl').read_text().splitlines()[0])
    assert source_record['events'][-1].get('stored')
    cells=[cell['code'] for cell in read_trace_metrics(capture/source_record['trace_file'])['code_cells']]
    assert inspect_numeric_precision(cells,{'value':source_case['value']})['admitted']
    dataset=make_benchmark(seed=5832027)
    cases=[case for case in dataset['cases'] if case['family']=='length_units' and case['split']=='evaluation']
    run=PROJECT/'results/precision_followup'/datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    run.mkdir(parents=True)
    (run/'dataset.json').write_text(json.dumps(cases,indent=2)+'\n')
    (run/'program.json').write_text(json.dumps({'cells':cells,'source_trace':str(capture/source_record['trace_file'])},indent=2)+'\n')
    (run/'freeze.json').write_text(json.dumps({'seed':5832027,'frozen_at':datetime.now(timezone.utc).isoformat(),
        'dataset_sha256':hashlib.sha256((run/'dataset.json').read_bytes()).hexdigest(),
        'program_sha256':hashlib.sha256((run/'program.json').read_bytes()).hexdigest(),
        'scope':'New exact values after the precision revision; same twelve predeclared unit categories, including standard empty cases. No new model capture or tuning on these outcomes.'},indent=2)+'\n')
    context=multiprocessing.get_context('spawn')
    receiver,sender=context.Pipe(duplex=False)
    process=context.Process(target=worker,args=(cells,[case['value'] for case in cases],sender))
    try:
        process.start();sender.close()
        if not receiver.poll(15):
            raise RuntimeError('Precision follow-up worker timeout')
        outputs=receiver.recv()
    finally:
        if process.pid is not None:
            process.join(timeout=.1)
            if process.is_alive():
                process.terminate();process.join()
        receiver.close();sender.close()
    rows=[]
    source_guard=input_guard({'value':source_case['value']})
    for case,result in zip(cases,outputs,strict=True):
        rows.append({'case_id':case['id'],'category':case['category'],'expected':case['expected'],**result,
                     'correct':type(result['actual']) is int and result['actual']==case['expected'],
                     'guard_compatible':input_guard({'value':case['value']})==source_guard})
    (run/'results.jsonl').write_text(''.join(json.dumps(row)+'\n' for row in rows))
    summary={'cases':len(rows),'program_correct':sum(row['correct'] for row in rows),
        'guard_compatible':sum(row['guard_compatible'] for row in rows),
        'guard_compatible_correct':sum(row['guard_compatible'] and row['correct'] for row in rows),
        'fallback_needed':sum(not row['guard_compatible'] for row in rows),'model_requests':0,
        'output_directory':str(run),'scope':'New-value follow-up on the captured Decimal program. Incompatible schemas require fallback; their fallback accuracy is not measured here. No latency claim.'}
    (run/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(summary,indent=2))


if __name__=='__main__':
    main()
