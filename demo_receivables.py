import asyncio
from datetime import datetime, timezone
from pathlib import Path
import time

from nooa import Agent, strategy
from nooa.config import CodeActConfig
from nooa.secrets import load_secrets_into_env
from nooa.strategies import CodeActStrategy
from nooa.tracing import enable_tracing, exporters, flush_traces, session_scope
from nooa.unifiedllm import get_llm_client

from nooa_guarded_replay.program_cache import ProgramCache
from nooa_guarded_replay.strategy import GuardedReplayStrategy
from nooa_guarded_replay.trace_metrics import read_trace_metrics


def report(total, unpaid, invoices):
    return {"total_outstanding_cents":total,"unpaid_invoice_count":unpaid,"invoices":invoices}


def invoice(invoice_id, paid, outstanding, status):
    return {"invoice_id":invoice_id,"paid_cents":paid,"outstanding_cents":outstanding,"status":status}


async def main():
    load_secrets_into_env()
    llm = get_llm_client("nemotron-3-ultra-550b-a55b")
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    output = Path("results/demo/receivables") / run_id
    traces = output / "traces"
    traces.mkdir(parents=True)

    enable_tracing(exporters=[exporters.journal_file(traces)])
    cache = ProgramCache(output / "cache.sqlite")


    fallback = CodeActStrategy(config=CodeActConfig(
        max_iterations=4, max_retries=2, max_tokens=4096, temperature=0.0
    ))

    original = GuardedReplayStrategy(cache,namespace="receivables-report-v1",pure=True,fallback=fallback)
    revised = GuardedReplayStrategy(cache,namespace="receivables-report-v2",pure=True,fallback=fallback)

    class ReceivablesAgent(Agent):
        @strategy(original)
        async def receivables_report(self,value:list[dict])->dict:
            """Create an accounts receivable report from ledger events. Invoice events
            have event_type invoice, status issued, invoice_id, and amount_cents.
            Payment events have event_type payment, invoice_id, amount_cents, event_id,
            and status. Count only posted payments, count each payment event_id once,
            ignore payments for unknown invoices, pending payments, void payments, and
            extra fields. Invoice IDs are unique. Events can appear in any order.
            Return total_outstanding_cents, unpaid_invoice_count, and invoices sorted
            by invoice_id. Each invoice report has invoice_id, paid_cents capped at the
            invoice amount, outstanding_cents, and status: open if nothing was paid,
            partial if some but not all was paid, paid if the balance is zero. The
            unpaid count includes partial invoices with a positive balance. Use exact
            integer arithmetic. Use local comprehensions or lookup tables; do not
            mutate input records. Write the calculation directly against value, do
            not wrap it in a function or print the result.
            """
            ...

    class RevisedReceivablesAgent(Agent):
        @strategy(revised)
        async def receivables_report(self,value:list[dict])->dict:
            """Create the same accounts receivable report from invoice and payment
            events as the original contract, and also return settled_invoice_ids as
            the sorted list of invoice IDs whose outstanding balance is zero. Use
            exact integer arithmetic. Write the calculation directly against value,
            do not wrap it in a function or print the result.
            """
            ...

    cold_value = [
        {"event_id":"I-100","event_type":"invoice","invoice_id":"INV-100","amount_cents":12500,"status":"issued"},
        {"event_id":"P-100","event_type":"payment","invoice_id":"INV-100","amount_cents":4000,"status":"posted"},
    ]

    warm_value = [
        {"event_id":"P-200","event_type":"payment","invoice_id":"INV-200","amount_cents":8000,"status":"posted"},
        {"event_id":"I-201","event_type":"invoice","invoice_id":"INV-201","amount_cents":5000,"status":"issued"},
        {"event_id":"I-200","event_type":"invoice","invoice_id":"INV-200","amount_cents":24000,"status":"issued"},
        {"event_id":"P-200","event_type":"payment","invoice_id":"INV-200","amount_cents":8000,"status":"posted"},
        {"event_id":"P-201","event_type":"payment","invoice_id":"INV-200","amount_cents":3000,"status":"posted"},
        {"event_id":"P-202","event_type":"payment","invoice_id":"INV-200","amount_cents":6000,"status":"pending"},
        {"event_id":"P-203","event_type":"payment","invoice_id":"INV-201","amount_cents":5000,"status":"posted"},
        {"event_id":"P-204","event_type":"payment","invoice_id":"MISSING","amount_cents":9000,"status":"posted"},
    ]

    revision_value = [
        {"event_id":"I-300","event_type":"invoice","invoice_id":"INV-300","amount_cents":17000,"status":"issued"},
        {"event_id":"P-300","event_type":"payment","invoice_id":"INV-300","amount_cents":5000,"status":"posted"},
        {"event_id":"I-301","event_type":"invoice","invoice_id":"INV-301","amount_cents":6000,"status":"issued"},
        {"event_id":"P-301","event_type":"payment","invoice_id":"INV-301","amount_cents":6000,"status":"posted"},
    ]
    examples = (
        ("cold_capture", ReceivablesAgent, original, cold_value,
         report(8500,1,[invoice("INV-100",4000,8500,"partial")])),
        ("warm_replay", ReceivablesAgent, original, warm_value,
         report(13000,1,[invoice("INV-200",11000,13000,"partial"),invoice("INV-201",5000,0,"paid")])),
        ("contract_revision", RevisedReceivablesAgent, revised, revision_value,
         {**report(12000,1,[invoice("INV-300",5000,12000,"partial"),invoice("INV-301",6000,0,"paid")]),
          "settled_invoice_ids":["INV-301"]}),
    )
    try:
        for name, agent_type, policy, value, expected in examples:
            session = f"demo-{run_id}-{name}"
            before = len(policy.events)
            started = time.perf_counter()


            with session_scope(session):
                actual = await agent_type(llm=llm).receivables_report(value)


                
            latency = time.perf_counter() - started
            flush_traces(timeout_millis=5000)
            event = list(policy.events)[before:][-1]
            metrics = read_trace_metrics(traces / f"{session}.nooa.jsonl")
            tokens = 0 if metrics["llm_requests"] == 0 else metrics["total_tokens"]
            token_count = "unknown" if tokens is None else str(tokens)


            print(f"\n{name}: correct={actual == expected} route={event['route']} "
                  f"reason={event['reason']} stored={event.get('stored',False)} "
                  f"model_requests={metrics['llm_requests']} latency={latency:.3f}s "
                  f"tokens={token_count}\n",flush=True)
    finally:
        cache.close()
        await llm.aclose()
        flush_traces(timeout_millis=5000)


if __name__ == "__main__":
    asyncio.run(main())
