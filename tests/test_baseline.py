import json
import tempfile
import unittest
from pathlib import Path

from nooa_guarded_replay.legacy.old_evaluation import summarize
from nooa_guarded_replay.trace_metrics import read_trace_metrics
from nooa_guarded_replay.legacy.old_workloads import load_dataset, make_dataset, reference_total


class WorkloadTests(unittest.TestCase):
    def test_fixed_examples_and_cross_case_relations(self):
        dataset = make_dataset()
        self.assertEqual(dataset, make_dataset())
        cases = {case["id"]: case for case in dataset["cases"]}
        self.assertEqual(len(cases), 20)
        self.assertEqual(sum(case["split"] == "evaluation" for case in cases.values()), 16)
        for case_id, expected in {
            "dev_mixed": 2000, "dev_all_paid": 3180, "dev_all_unpaid": 0,
            "dev_empty": 0, "single_paid": 731, "single_unpaid": 0,
            "zero_paid": 0, "zero_mixed": 0, "duplicates": 375,
            "large_amounts": 2000000000007, "all_paid_50": 1275,
            "all_unpaid_50": 0,
        }.items():
            self.assertEqual(cases[case_id]["expected"], expected, case_id)
        self.assertEqual(cases["ordered"]["expected"], 990)
        self.assertEqual(cases["reversed"]["expected"], 990)
        self.assertEqual(cases["extra_unpaid"]["expected"], 990)
        self.assertEqual(len(cases["random_250"]["invoices"]), 250)

    def test_reference_rejects_ambiguous_schema(self):
        for rows in ([{"amount_cents": True, "paid": True}],
                     [{"amount_cents": 10, "paid": 1}],
                     [{"amount_cents": -1, "paid": True}]):
            with self.assertRaises(ValueError):
                reference_total(rows)

    def test_invalid_labels_and_duplicate_ids_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "dataset.json"
            dataset = make_dataset()
            path.write_text(json.dumps(dataset))
            self.assertEqual(len(load_dataset(path)["cases"]), 20)
            dataset["cases"][0]["expected"] = 123
            path.write_text(json.dumps(dataset))
            with self.assertRaisesRegex(ValueError, "reference answer"):
                load_dataset(path)
            dataset = make_dataset()
            dataset["cases"][1]["id"] = dataset["cases"][0]["id"]
            path.write_text(json.dumps(dataset))
            with self.assertRaisesRegex(ValueError, "unique"):
                load_dataset(path)


class TraceMetricTests(unittest.TestCase):
    def span(self, span_id, name, attrs, error=False):
        def encode(value):
            return {"intValue": str(value)} if type(value) is int else {"stringValue": value}
        return {"traceId": "trace", "spanId": span_id, "name": name,
                "status": {"code": 2 if error else 1},
                "attributes": [{"key": key, "value": encode(value)} for key, value in attrs.items()]}

    def read(self, spans):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "trace.nooa.jsonl"
            record = {"resourceSpans": [{"scopeSpans": [{"spans": spans}]}]}
            path.write_text(json.dumps({"nooaJournal": {"type": "manifest"}}) + "\n" + json.dumps(record))
            return read_trace_metrics(path)

    def test_counts_requests_once_and_excludes_prefill(self):
        llm = self.span("1", "acompletion", {
            "openinference.span.kind": "LLM", "llm.token_count.prompt": 100,
            "llm.token_count.completion": 20, "llm.token_count.total": 120,
            "llm.token_count.completion_details.reasoning": 5,
        })
        metrics = self.read([
            llm, llm,
            self.span("2", "generation", {"llm.token_count.total": 120}),
            self.span("3", "code_execution", {"tool_call.id": "prefill_1", "input.value": json.dumps({"code": "print(invoices)"})}),
            self.span("4", "code_execution", {"tool_call.id": "call-1", "input.value": json.dumps({"code": "return_result(42)"})}),
        ])
        self.assertEqual(metrics["llm_requests"], 1)
        self.assertEqual(metrics["total_tokens"], 120)
        self.assertEqual(metrics["reasoning_tokens"], 5)
        self.assertEqual(metrics["generated_python_cells"], 1)
        self.assertEqual(metrics["framework_prefill_cells"], 1)
        self.assertEqual(metrics["code_cells"][0]["code"], "return_result(42)")

    def test_failed_request_without_usage_does_not_become_zero(self):
        metrics = self.read([self.span("1", "acompletion", {"openinference.span.kind": "LLM"}, error=True)])
        self.assertEqual(metrics["llm_requests"], 1)
        self.assertEqual(metrics["failed_llm_requests"], 1)
        self.assertIsNone(metrics["total_tokens"])
        self.assertFalse(metrics["token_usage_complete"])

    def test_missing_trace_is_explicit(self):
        with tempfile.TemporaryDirectory() as directory:
            metrics = read_trace_metrics(Path(directory) / "missing.jsonl")
        self.assertFalse(metrics["trace_exists"])
        self.assertIsNone(metrics["prompt_tokens"])


class SummaryTests(unittest.TestCase):
    def test_errors_stay_in_accuracy_and_latency_denominators(self):
        base = {"case_id": "ok", "split": "evaluation", "correct": True,
                "error_type": None, "latency_seconds": 1.0, "llm_requests": 1,
                "failed_llm_requests": 0, "generated_python_cells": 1,
                "token_usage_complete": True, "prompt_tokens": 100,
                "completion_tokens": 20, "total_tokens": 120,
                "cached_prompt_tokens": 0, "reasoning_tokens": 5}
        failed = {**base, "case_id": "timeout", "correct": False,
                  "error_type": "TimeoutError", "latency_seconds": 9.0,
                  "token_usage_complete": False, "total_tokens": None}
        result = summarize([base, failed], planned=3)
        self.assertEqual(result["accuracy"], 0.5)
        self.assertEqual(result["mean_latency_seconds"], 5.0)
        self.assertEqual(result["p95_latency_seconds"], 9.0)
        self.assertEqual(result["completed_calls"], 2)
        self.assertEqual(result["planned_calls"], 3)
        self.assertIsNone(result["total_tokens"])
        self.assertEqual(result["incorrect_case_ids"], ["timeout"])


if __name__ == "__main__":
    unittest.main()
