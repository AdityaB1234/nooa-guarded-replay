
import asyncio
import json
import time
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

from nooa.secrets import load_secrets_into_env
from nooa.tracing import enable_tracing, exporters, flush_traces
from nooa.unifiedllm import get_llm_client

from nooa_guarded_replay.legacy.old_agent import STRATEGY_SETTINGS, InvoiceAgent


async def main() -> None:
    load_secrets_into_env()
    llm = get_llm_client("baseline")
    invoices = [
        {"amount_cents": 1300, "paid": True},
        {"amount_cents": 500, "paid": False},
        {"amount_cents": 700, "paid": True},
    ]
    expected = 2000
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    output = Path(__file__).resolve().parent / "results" / "smoke" / run_id
    output.mkdir(parents=True)
    enable_tracing(exporters=[exporters.journal_file(output / "traces")])

    record = {
        "nooa_version": version("nooa"),
        "model_alias": "baseline",
        "strategy": "CodeActStrategy",
        "settings": STRATEGY_SETTINGS,
        "timeout_seconds": 120,
        "invoices": invoices,
        "expected": expected,
        "actual": None,
        "correct": False,
        "error_type": None,
    }
    start = time.perf_counter()
    try:
        agent = InvoiceAgent(llm=llm)
        record["actual"] = await asyncio.wait_for(
            agent.total_paid(invoices), timeout=120
        )
        record["correct"] = type(record["actual"]) is int and record["actual"] == expected
    except Exception as exc:
        record["error_type"] = type(exc).__name__
        raise
    finally:
        record["latency_seconds"] = round(time.perf_counter() - start, 3)
        try:
            await llm.aclose()
        finally:
            flush_traces(timeout_millis=5000)
            (output / "result.json").write_text(
                json.dumps(record, indent=2) + "\n", encoding="utf-8"
            )
            print(json.dumps(record, indent=2), flush=True)
            print(f"Saved result and trace: {output}", flush=True)

    if not record["correct"]:
        raise SystemExit("Smoke test failed: result differs from the reference answer.")


if __name__ == "__main__":
    asyncio.run(main())
