import inspect
from pathlib import Path
import tempfile
import unittest

from nooa_guarded_replay.benchmark_data import FAMILIES,make_benchmark,output_valid,reference,validate_dataset,sha
from nooa_guarded_replay.benchmark_runner import POLICIES,FrozenCache,admission_route,prepare,load_run
from nooa_guarded_replay.benchmark_agent import agent_type
from nooa_guarded_replay.program_cache import input_guard


class DatasetTests(unittest.TestCase):
    def test_reproducible_balanced_splits_and_predeclared_pilot(self):
        data=validate_dataset(make_benchmark())
        self.assertEqual(sha(data),sha(make_benchmark()))
        self.assertEqual(len(data["cases"]),315)
        self.assertEqual(sum(case["pilot"] for case in data["cases"]),60)
        for family in FAMILIES:
            rows=[case for case in data["cases"] if case["family"]==family]
            self.assertEqual(sorted(case["capture"] for case in rows if case["split"]=="development"),[1,2,3])
            self.assertEqual(len({case["category"] for case in rows if case["pilot"]}),12)

    def test_changed_seed_changes_values_with_stable_case_identity(self):
        a,b=make_benchmark(),make_benchmark(seed=777)
        self.assertEqual([row["id"] for row in a["cases"]],[row["id"] for row in b["cases"]])
        self.assertNotEqual(sha(a),sha(b))

    def test_aggregation_metamorphic_properties(self):
        for case in make_benchmark()["cases"]:
            if case["family"]!="aggregation":
                continue
            rows=case["value"]
            expected=case["expected"]
            self.assertEqual(reference("aggregation",list(reversed(rows))),expected)
            self.assertEqual(reference("aggregation",rows+[{"amount_cents":999999,"paid":False}]),expected)
            self.assertEqual(reference("aggregation",rows+rows),2*expected)

    def test_unit_metamorphic_properties(self):
        for case in make_benchmark()["cases"]:
            if case["family"]!="length_units":
                continue
            rows=case["value"]
            self.assertEqual(reference("length_units",list(reversed(rows))),case["expected"])
            self.assertEqual(reference("length_units",rows+rows),2*case["expected"])

    def test_large_integer_precision_is_required(self):
        self.assertEqual(reference("aggregation",[{"amount_cents":2**53+1,"paid":True}]),2**53+1)
        self.assertEqual(reference("length_units",[{"amount":"1000000000000.001","unit":"m"}]),1000000000000001)

    def test_label_priority_whitespace_and_ambiguous_dates(self):
        self.assertEqual(reference("invoice_text","Subtotal: $9.00\n  Total : USD 3.00\n Amount Due: $1.01  "),101)
        self.assertEqual(reference("date_formats","11/07/2032"),20321107)
        self.assertEqual(reference("date_formats","29 February 2032"),20320229)

    def test_receivables_report_deduplicates_and_validates_partial_balances(self):
        rows=[{"event_id":"I-1","event_type":"invoice","invoice_id":"INV-1","amount_cents":100,"status":"issued"},
              {"event_id":"P-1","event_type":"payment","invoice_id":"INV-1","amount_cents":40,"status":"posted"},
              {"event_id":"P-1","event_type":"payment","invoice_id":"INV-1","amount_cents":40,"status":"posted"},
              {"event_id":"P-2","event_type":"payment","invoice_id":"INV-1","amount_cents":50,"status":"pending"},
              {"event_id":"P-3","event_type":"payment","invoice_id":"MISSING","amount_cents":900,"status":"posted"}]
        expected={"total_outstanding_cents":60,"unpaid_invoice_count":1,
                   "invoices":[{"invoice_id":"INV-1","paid_cents":40,"outstanding_cents":60,"status":"partial"}]}
        self.assertEqual(reference("receivables",rows),expected)
        self.assertTrue(output_valid("receivables",expected))
        expected["unpaid_invoice_count"]=0
        self.assertFalse(output_valid("receivables",expected))

    def test_corrupt_reference_is_rejected(self):
        data=make_benchmark()
        data["cases"][0]["expected"]+=1
        with self.assertRaises(ValueError):
            validate_dataset(data)

    def test_invalid_sizes_are_rejected(self):
        for size,pilot in ((11,12),(60,13),(12,24)):
            with self.assertRaises(ValueError):
                make_benchmark(per_family=size,pilot_per_family=pilot)


class FrozenProtocolTests(unittest.TestCase):
    def test_cache_preserves_programs_after_freeze(self):
        with tempfile.TemporaryDirectory() as temp:
            cache=FrozenCache(Path(temp)/"cache.sqlite")
            cache.put("a",cells=["return_result(value)"],guard={},admission={})
            before=cache.fingerprint()
            cache.frozen=True
            cache.get("a")
            with self.assertRaises(PermissionError):
                cache.put("b",cells=[],guard={},admission={})
            with self.assertRaises(PermissionError):
                cache.delete("a")
            self.assertEqual(cache.fingerprint(),before)

    def test_policy_decisions_do_not_take_expected_answers(self):
        self.assertEqual(list(inspect.signature(admission_route).parameters),( ["program","value","policy"]))
        program={"eligible":True,"eligible_v3":True,"cells":["return_result(len(value))"],
                 "narrow_admission":{"admitted":True},"lineage_v2_admission":{"admitted":True},
                 "lineage_v3_no_numeric_admission":{"admitted":True},"lineage_v3_admission":{"admitted":True},"v3_available":True,
                 "lineage_v4_admission":{"admitted":True},
                 "guard":input_guard({"value":"old"})}
        self.assertTrue(admission_route(program,"new","v3")[0])
        self.assertFalse(admission_route(program,[],"v3")[0])
        self.assertTrue(admission_route(program,[],"v3_lineage_only")[0])
        self.assertFalse(admission_route(program,[],"schema_only")[0])
        self.assertTrue(admission_route(program,[],"v1")[0])
        program["lineage_v3_admission"]["admitted"]=False
        self.assertFalse(admission_route(program,"new","v3")[0])
        self.assertTrue(admission_route(program,"new","v2")[0])
        self.assertTrue(admission_route(program,"new","v4")[0])
        self.assertTrue(admission_route(program,"new","naive")[0])
        program["eligible"]=False
        program["eligible_v3"]=False
        self.assertFalse(any(admission_route(program,"new",policy)[0] for policy in POLICIES))

    def test_plain_and_guarded_factories_have_identical_contracts(self):
        from nooa.strategies import CodeActStrategy
        a,b=agent_type(),agent_type(CodeActStrategy())
        for name in ("paid_total","invoice_total_cents","normalize_date","total_length_mm",
                     "outstanding_receivables_cents"):
            self.assertEqual(getattr(a,name).__doc__,getattr(b,name).__doc__)
            self.assertEqual(str(inspect.signature(getattr(a,name))),str(inspect.signature(getattr(b,name))))

    def test_plain_and_guarded_first_prompts_are_identical_with_guidance(self):
        import asyncio,json,re
        from nooa.llm_types import LLMResponse,ToolCall
        from nooa.unifiedllm.fake import FakeLLMClient
        from nooa_guarded_replay.benchmark_runner import policy_for
        def response():
            return LLMResponse(parts=(ToolCall(id="python-1",name="execute_python",
                                               arguments=json.dumps({"code":"return_result(0)"})),),finish_reason="tool_calls")
        async def prompt(policy):
            llm=FakeLLMClient([response()])
            await agent_type(policy)(llm=llm).total_length_mm([])
            text=json.dumps([m for call in llm._calls for m in call.messages],default=str)
            text=re.sub(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}","<uuid>",text)
            return re.sub(r"prefill_[0-9a-f]{8}","prefill_X",text)
        with tempfile.TemporaryDirectory() as temp:
            plain=asyncio.run(prompt(None))
            guarded=asyncio.run(prompt(policy_for(Path(temp),1)))
        self.assertIn("Numerical precision for reusable programs",plain)
        self.assertEqual(plain,guarded)

    def test_float_boundary_cases_expose_float_programs(self):
        from nooa_guarded_replay.benchmark_data import float_programs
        cases=[c for c in make_benchmark()["cases"] if c["category"]=="float_boundary"]
        self.assertEqual(len(cases),5)
        self.assertEqual(sum(c["pilot"] for c in cases),1)
        for case in cases:
            self.assertTrue(all(answer!=case["expected"] for answer in float_programs(case["value"])))

    def test_service_errors_are_not_task_outcomes(self):
        from nooa_guarded_replay.benchmark_runner import check_model_alias,service_error
        self.assertTrue(service_error({"error_type":"GenerationError","error_message":"LLM API error: 429 Too Many Requests"}))
        self.assertTrue(service_error({"error_type":"TimeoutError","error_message":""}))
        self.assertFalse(service_error({"error_type":"GenerationError","error_message":"max retries exceeded: NameError in cell"}))
        self.assertFalse(service_error({"error_type":"GenerationError",
                                        "error_message":"return_result validation failed after 2 attempts. Got: str (value: '500')"}))
        self.assertFalse(service_error({"error_type":"GenerationError","error_message":"CodeAct aborted: Last text: 'connection timeout 503'"}))
        self.assertFalse(service_error({"error_type":None}))
        with self.assertRaises(SystemExit):
            check_model_alias("no-such-alias-for-tests")

    def test_dataset_and_source_hashes_are_enforced(self):
        from argparse import Namespace
        with tempfile.TemporaryDirectory() as temp:
            args=Namespace(output_root=Path(temp),seed=5832030,per_family=12,pilot_per_family=12,repeats=1,model="baseline",rpm=24,
                           capture_max_requests=100,live_max_requests=100)
            run=prepare(args)
            load_run(run)
            (run/"dataset.json").write_text("{}")
            with self.assertRaisesRegex(ValueError,"dataset changed"):
                load_run(run)

    def test_metadata_tampering_is_detected(self):
        import json
        from argparse import Namespace
        with tempfile.TemporaryDirectory() as temp:
            args=Namespace(output_root=Path(temp),seed=5832030,per_family=12,pilot_per_family=12,repeats=1,model="baseline",rpm=24,
                           capture_max_requests=100,live_max_requests=100)
            run=prepare(args)
            metadata=json.loads((run/"metadata.json").read_text())
            metadata["pilot_order"]=metadata["pilot_order"][:3]
            del metadata["source_sha256"]["strategy.py"]
            (run/"metadata.json").write_text(json.dumps(metadata))
            with self.assertRaisesRegex(ValueError,"metadata changed"):
                load_run(run)

    def test_frozen_cache_never_evicts_expired_entries(self):
        import sqlite3
        with tempfile.TemporaryDirectory() as temp:
            cache=FrozenCache(Path(temp)/"cache.sqlite")
            cache.put("a",cells=["return_result(value)"],guard={},admission={})
            with sqlite3.connect(cache.cache.path) as db:
                db.execute("UPDATE programs SET created=0, accessed=0")
            before=cache.fingerprint()
            cache.frozen=True
            self.assertFalse(cache.accepts_writes)
            self.assertIsNone(cache.get("a"))
            self.assertEqual(cache.fingerprint(),before)


if __name__=="__main__":
    unittest.main()
