import json
import tempfile
import unittest
from pathlib import Path

from nooa_guarded_replay.legacy.old_failure_study import classify, digest, load_frozen, summarize_study
from nooa_guarded_replay.legacy.old_failure_workloads import load_failure_dataset, make_failure_dataset
from nooa_guarded_replay.benchmark_data import reference_answer
from nooa_guarded_replay.format_executor import IneligibleTrace
from nooa_guarded_replay.legacy.old_format_runner import compile_cells, replay_cells


class ReferenceTests(unittest.TestCase):
    def test_every_fixed_label_against_independently_listed_answers(self):
        dataset = make_failure_dataset()
        expected = [2000, 725, 4275, 123456, 10000, 10000, 8000,
                    20260305, 20271231, 20260305, 20271231, 20260305, 20271231, 20280229,
                    2000, 1250, 1750, 3, 125, 0, 3456789]
        self.assertEqual([case["expected"] for case in dataset["cases"]], expected)
        self.assertEqual(sum(case["split"] == "development" for case in dataset["cases"]), 3)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "dataset.json"
            path.write_text(json.dumps(dataset))
            self.assertEqual(len(load_failure_dataset(path)["cases"]), 21)
            dataset["cases"][1]["expected"] = 0
            path.write_text(json.dumps(dataset))
            with self.assertRaisesRegex(ValueError, "reference"):
                load_failure_dataset(path)

    def test_priority_and_subtotal_are_unambiguous(self):
        self.assertEqual(reference_answer("invoice_text", "Subtotal: $999.00\nTotal: $100.00\nAmount Due: USD 50.00"), 5000)
        self.assertEqual(reference_answer("date_formats", "03/05/2026"), 20260305)
        with self.assertRaises(ValueError):
            reference_answer("date_formats", "2027-02-29")


class ExecutorTests(unittest.TestCase):
    def test_regex_and_decimal_imports_execute_in_worker(self):
        cells = ["import re\nfrom decimal import Decimal\namount = re.search(r'Total: \\$([0-9.]+)', value).group(1)\nreturn_result(int(Decimal(amount) * 100))"]
        result = replay_cells(cells, "Total: $12.34")
        self.assertEqual(result["actual"], 1234)
        self.assertIsNone(result["error_type"])

    def test_multiple_successful_cells_and_local_helper(self):
        cells = ["from datetime import datetime\ndef parse(text):\n    return datetime.strptime(text, '%Y-%m-%d')",
                 "parsed = parse(value)\nreturn_result(int(parsed.strftime('%Y%m%d')))"]
        result = replay_cells(cells, "2028-02-29")
        self.assertEqual(result["actual"], 20280229)
        shifted = replay_cells(cells, "02/29/2028")
        self.assertEqual(shifted["error_type"], "ValueError")

    def test_builtin_map_and_generic_value_binding(self):
        function = compile_cells(["year, month, day = map(int, value.split('-'))\nreturn_result(year * 10000 + month * 100 + day)"])
        self.assertEqual(function("2026-03-05"), 20260305)

    def test_no_semantic_guard_is_inserted(self):
        self.assertEqual(compile_cells(["return_result(2000)"])("a different input"), 2000)

    def test_returns_in_outer_conditional_branches_are_preserved(self):
        function = compile_cells(["if value:\n    return_result(10)\nelse:\n    return_result(0)"])
        self.assertEqual(function("present"), 10)
        self.assertEqual(function(""), 0)

    def test_result_submission_inside_helper_is_not_silently_rewritten(self):
        with self.assertRaisesRegex(IneligibleTrace, "helper"):
            compile_cells(["def helper():\n    return_result(10)\nhelper()"])

    def test_unsupported_execution_is_coverage_not_wrong_answer(self):
        for code in ("import os\nreturn_result(1)", "return_result(value.__class__)", "return_result(open('x'))"):
            with self.subTest(code=code), self.assertRaises(IneligibleTrace):
                compile_cells([code])


class ProtocolTests(unittest.TestCase):
    def test_classification_requires_fresh_nooa_to_be_correct(self):
        wrong = {"eligible": True, "correct": False, "error_type": None}
        self.assertEqual(classify({"correct": True}, wrong), "confirmed_false_reuse")
        self.assertEqual(classify({"correct": False}, wrong), "fresh_nooa_incorrect")
        self.assertEqual(classify({"correct": True}, {**wrong, "error_type": "ValueError"}), "confirmed_replay_exception")
        self.assertEqual(classify({"correct": True}, {**wrong, "error_type": "ReturnTypeError"}), "confirmed_replay_type_failure")
        self.assertEqual(classify({"correct": True}, {**wrong, "eligible": False}), "source_ineligible")

    def test_changed_frozen_artifact_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            run = Path(directory)
            (run / "frozen_programs.json").write_text('{"original_cells": []}')
            (run / "dataset.json").write_text('{}')
            metadata = {"frozen_programs_sha256": digest(run / "frozen_programs.json"),
                        "dataset_sha256": digest(run / "dataset.json"), "source_sha256": {}}
            (run / "metadata.json").write_text(json.dumps(metadata))
            load_frozen(run)
            (run / "frozen_programs.json").write_text('{"original_cells": ["changed"]}')
            with self.assertRaisesRegex(ValueError, "changed after capture"):
                load_frozen(run)

    def test_summary_keeps_unsupported_sources_separate(self):
        fresh = {"correct": True, "llm_requests": 1, "total_tokens": 100}
        rows = [{"workload": "example", "fresh": fresh, "replay": {"eligible": True, "correct": False, "error_type": None}, "outcome": "confirmed_false_reuse"},
                {"workload": "example", "fresh": fresh, "replay": {"eligible": False, "correct": False, "error_type": None}, "outcome": "source_ineligible"}]
        summary = summarize_study(rows, [])
        self.assertEqual(summary["confirmed_false_reuses"], 1)
        self.assertEqual(summary["source_ineligible_cases"], 1)
        self.assertEqual(summary["type_valid_replay_cases"], 1)
        self.assertEqual(summary["evaluation_model_requests"], 2)
        self.assertEqual(summary["reported_total_tokens"], 200)


if __name__ == "__main__":
    unittest.main()
