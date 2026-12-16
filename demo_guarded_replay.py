import asyncio
from collections.abc import Sequence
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


async def main():
    load_secrets_into_env()
    llm = get_llm_client("nemotron-3-ultra-550b-a55b")
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    output = Path("results/demo") / run_id
    traces = output / "traces"
    traces.mkdir(parents=True)
    enable_tracing(exporters=[exporters.journal_file(traces)])
    cache = ProgramCache(output / "cache.sqlite")


    replay = GuardedReplayStrategy(
        cache,
        namespace="paid-total-demo-v1",
        pure=True,
        fallback=CodeActStrategy(config=CodeActConfig(
            max_iterations=4, max_retries=2, max_tokens=2048, temperature=0.0
        )),
    )
    revision = GuardedReplayStrategy(
        cache,
        namespace="paid-total-demo-v2",
        pure=True,
        fallback=replay.fallback,
    )

    class InvoiceAgent(Agent):
        @strategy(replay)
        async def paid_total(self, value: Sequence[dict[str, int | bool]]) -> int:
            """Sum amount_cents for paid records in the current value using Python."""
            ...

    class RevisedInvoiceAgent(Agent):
        @strategy(revision)
        async def paid_total(self, value: Sequence[dict[str, int | bool]]) -> int:
            """Sum paid amount_cents, counting at most 1500 cents per record."""
            ...

    # This contract revision keeps the input types but uses a new namespace, so the old program must miss.
    examples = (
        ("cold", InvoiceAgent, replay, [{"amount_cents": 1300, "paid": True}, {"amount_cents": 500, "paid": False}], 1300),
        ("warm", InvoiceAgent, replay, [{"amount_cents": 1700, "paid": True}, {"amount_cents": 300, "paid": True}], 2000),
        ("revision_miss", RevisedInvoiceAgent, revision,
         [{"amount_cents": 2400, "paid": True}, {"amount_cents": 100, "paid": False}], 1500),
    )
    try:


        for name, agent_type, policy, value, expected in examples:
            session = f"demo-{run_id}-{name}"
            before = len(policy.events)
            started = time.perf_counter()
            with session_scope(session):
                actual = await agent_type(llm=llm).paid_total(value)


            latency = time.perf_counter() - started

            flush_traces(timeout_millis=5000)
            event = list(policy.events)[before:][-1]
            metrics = read_trace_metrics(traces / f"{session}.nooa.jsonl")
            tokens = metrics["total_tokens"]
            if metrics["llm_requests"] == 0:
                tokens = 0
            token_count = "unknown" if tokens is None else str(tokens)


            print(f"\n\n{name}: actual={actual} expected={expected} route={event['route']} "
                  f"reason={event['reason']} "
                  f"stored={event.get('stored', False)} model_requests={metrics['llm_requests']} "
                  f"latency={latency:.3f}s tokens={token_count}\n\n", flush=True)

            
    finally:
        cache.close()
        await llm.aclose()
        flush_traces(timeout_millis=5000)


if __name__ == "__main__":
    asyncio.run(main())
