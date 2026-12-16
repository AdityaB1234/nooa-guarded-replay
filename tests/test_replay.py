import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from nooa_guarded_replay.legacy.old_replay import (
    UnsupportedProgram, compare, compile_program, extract_development_program, run_cached,
)
from nooa_guarded_replay.legacy.old_workloads import make_dataset


GENERAL_CODE = """total = sum(invoice['amount_cents'] for invoice in invoices if invoice['paid'])
print(f'Total: {total}')
return_result(total)
"""


class ProgramTests(unittest.TestCase):
    def test_actual_computation_and_return_are_preserved(self):
        program = compile_program(GENERAL_CODE)
        with contextlib.redirect_stdout(io.StringIO()) as output:
            self.assertEqual(program([
                {"amount_cents": 50, "paid": True},
                {"amount_cents": 1000, "paid": False},
                {"amount_cents": 75, "paid": True},
            ]), 125)
            self.assertEqual(program([]), 0)
        self.assertIn("Total: 125", output.getvalue())

    def test_naive_replay_accepts_a_type_valid_overfit_answer(self):
        program = compile_program("return_result(2000)")
        self.assertEqual(program([]), 2000)
        self.assertNotEqual(program([]), 0)

    def test_unsupported_external_state_and_io_are_rejected(self):
        for code in (
            "import os\nreturn_result(0)",
            "return_result(self.total)",
            "return_result(expected)",
            "return_result(open('file'))",
            "invoices[0]['amount_cents'] = 0\nreturn_result(0)",
        ):
            with self.subTest(code=code), self.assertRaises(UnsupportedProgram):
                compile_program(code)

    def test_missing_multiple_and_nonterminal_returns_are_rejected(self):
        for code in ("total = 2", "return_result(1)\nprint(2)",
                     "return_result(1)\nreturn_result(2)", "return_result(1, 2)"):
            with self.subTest(code=code), self.assertRaises(UnsupportedProgram):
                compile_program(code)

    def test_fresh_workers_capture_stdout_and_do_not_mutate_parent_input(self):
        rows = [{"amount_cents": 25, "paid": True}]
        first = run_cached(GENERAL_CODE, rows)
        second = run_cached(GENERAL_CODE, [{"amount_cents": 40, "paid": True}])
        self.assertEqual(first["actual"], 25)
        self.assertEqual(second["actual"], 40)
        self.assertIsNone(first["error_type"])
        self.assertIn("Total: 25", first["stdout"])
        self.assertEqual(rows, [{"amount_cents": 25, "paid": True}])

    def test_wrong_return_type_is_an_error(self):
        result = run_cached("return_result('2000')", [])
        self.assertEqual(result["error_type"], "ReturnTypeError")
        self.assertIsNone(result["actual"])

    def test_nonserializable_wrong_return_is_still_a_type_error(self):
        result = run_cached("return_result(invoice for invoice in invoices)", [])
        self.assertEqual(result["error_type"], "ReturnTypeError")

    def test_timeout_terminates_worker_and_closes_pipes(self):
        receiver, sender, process, context = Mock(), Mock(), Mock(), Mock()
        context.Pipe.return_value = (receiver, sender)
        context.Process.return_value = process
        receiver.poll.return_value = False
        process.pid = 123
        process.is_alive.side_effect = [True, False]
        with patch("nooa_guarded_replay.legacy.old_replay.multiprocessing.get_context", return_value=context):
            result = run_cached("return_result(0)", [], timeout=0.01)
        self.assertEqual(result["error_type"], "ReplayTimeout")
        process.terminate.assert_called_once()
        receiver.close.assert_called_once()
        self.assertTrue(sender.close.called)


class ExtractionTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        (self.root / "traces").mkdir()
        (self.root / "dataset.json").write_text(json.dumps(make_dataset()))
        self.row = {
            "case_id": "dev_mixed", "split": "development", "repeat": 1,
            "correct": True, "error_type": None, "trace_file": "traces/source.nooa.jsonl",
            "llm_requests": 1, "total_tokens": 100, "latency_seconds": 1.0,
                        "code_cells": [{"code": "return_result(999)"}],
        }
        self.save([GENERAL_CODE])

    def tearDown(self):
        self.temporary.cleanup()

    def save(self, codes, error=False):
        spans = [{"traceId": "t", "spanId": str(index), "name": "code_execution",
                  "status": {"code": 2 if error else 1}, "attributes": [
                      {"key": "tool_call.id", "value": {"stringValue": f"call-{index}"}},
                      {"key": "input.value", "value": {"stringValue": json.dumps({"code": code})}},
                  ]} for index, code in enumerate(codes)]
        spans.append({"traceId": "t", "spanId": "prefill", "name": "code_execution", "attributes": [
            {"key": "tool_call.id", "value": {"stringValue": "prefill_1"}},
            {"key": "input.value", "value": {"stringValue": json.dumps({"code": "print(invoices)"})}},
        ]})
        (self.root / "traces/source.nooa.jsonl").write_text(json.dumps({"resourceSpans": [{"scopeSpans": [{"spans": spans}]}]}))
        (self.root / "results.jsonl").write_text(json.dumps(self.row) + "\n")

    def test_extracts_actual_trace_cell_without_prefill(self):
        artifact, source, cases = extract_development_program(self.root, "dev_mixed")
        self.assertEqual(artifact["original_code"], GENERAL_CODE)
        self.assertEqual(source["expected"], 2000)
        self.assertEqual(len(cases), 20)
        self.assertEqual(artifact["reuse_guards"], [])

    def test_evaluation_case_cannot_populate_the_cache(self):
        with self.assertRaisesRegex(UnsupportedProgram, "development"):
            extract_development_program(self.root, "single_paid")

    def test_multicell_and_error_traces_are_not_eligible(self):
        self.save(["x = 1", GENERAL_CODE])
        with self.assertRaisesRegex(UnsupportedProgram, "exactly one"):
            extract_development_program(self.root, "dev_mixed")
        self.save([GENERAL_CODE], error=True)
        with self.assertRaises(UnsupportedProgram):
            extract_development_program(self.root, "dev_mixed")

    def test_trace_path_cannot_escape_selected_baseline(self):
        self.row["trace_file"] = "../outside.nooa.jsonl"
        self.save([GENERAL_CODE])
        with self.assertRaisesRegex(UnsupportedProgram, "belong"):
            extract_development_program(self.root, "dev_mixed")


class ComparisonTests(unittest.TestCase):
    def test_false_reuse_is_distinct_from_type_errors(self):
        baseline = [{"case_id": case_id, "correct": True, "llm_requests": 1,
                     "total_tokens": 100, "latency_seconds": 2.0}
                    for case_id in ("good", "wrong", "type_error")]
        records = [{"case_id": "good", "correct": True, "error_type": None,
                    "execution_seconds": 0.001, "end_to_end_seconds": 0.1},
                   {"case_id": "wrong", "correct": False, "error_type": None,
                    "execution_seconds": 0.001, "end_to_end_seconds": 0.1},
                   {"case_id": "type_error", "correct": False, "error_type": "ReturnTypeError",
                    "execution_seconds": 0.001, "end_to_end_seconds": 0.1}]
        result = compare(records, baseline, build_seconds=0.2)
        self.assertEqual(result["false_reuses"], 1)
        self.assertEqual(result["replay_errors"], 1)
        self.assertEqual(result["false_reuse_rate_among_type_valid_reuses"], 0.5)
        self.assertEqual(result["baseline_model_requests"], 3)
        self.assertEqual(result["replay_model_requests"], 0)
        self.assertAlmostEqual(result["replay_total_with_build_seconds"], 0.5)


if __name__ == "__main__":
    unittest.main()
