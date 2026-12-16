import unittest
from unittest.mock import AsyncMock, Mock

from nooa_guarded_replay.legacy.overwrite_v1 import inspect_admission
from nooa_guarded_replay.legacy.old_checked_replay import execute_checked, summarize_checked


class AdmissionTests(unittest.TestCase):
    def test_direct_literal_overwrite_is_rejected_with_location(self):
        decision = inspect_admission(["import re\nvalue = 'old invoice'\nreturn_result(2000)"])
        self.assertFalse(decision["admitted"])
        self.assertEqual(decision["findings"][0]["kind"], "literal_argument_overwrite")
        self.assertEqual(decision["findings"][0]["line"], 2)

    def test_literals_in_other_variables_and_format_strings_are_allowed(self):
        decision = inspect_admission(["factor = 1000\nfmt = '%Y-%m-%d'\ntotal = 0\nreturn_result(len(value) * factor)"])
        self.assertTrue(decision["admitted"])

    def test_normalization_of_current_argument_is_allowed(self):
        self.assertTrue(inspect_admission(["value = value.strip()\nreturn_result(len(value))"])["admitted"])

    def test_argument_scope_and_name_are_explicit(self):
        self.assertTrue(inspect_admission(["def helper(value):\n    value = 'local'\n    return value\nreturn_result(len(value))"])["admitted"])
        self.assertFalse(inspect_admission(["invoices = []\nreturn_result(0)"], argument="invoices")["admitted"])

    def test_branches_annotations_and_multiple_cells_are_checked(self):
        for cells in (["if value:\n    value = 'old'\nreturn_result(0)"],
                      ["value: str = 'old'\nreturn_result(0)"],
                      ["x = 1", "value = []\nreturn_result(0)"]):
            with self.subTest(cells=cells):
                self.assertFalse(inspect_admission(cells)["admitted"])

    def test_bad_source_is_rejected(self):
        for cells in ([], [None], ["if broken"]):
            with self.subTest(cells=cells):
                self.assertFalse(inspect_admission(cells)["admitted"])

    def test_known_limitations_are_not_mislabeled_as_full_taint_analysis(self):
        for code in ("old = 'stale'\nvalue = old\nreturn_result(len(value))", "return_result(2000)"):
            with self.subTest(code=code):
                self.assertTrue(inspect_admission([code])["admitted"])

    def test_alias_preserving_overwrite_is_conservatively_rejected(self):
        self.assertFalse(inspect_admission(["original = value\nvalue = 'old'\nreturn_result(len(original))"])["admitted"])


class RoutingTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.program = {"eligible": True, "original_cells": ["return_result(len(value))"]}
        self.allow = {"admitted": True}
        self.fallback = AsyncMock(return_value={"actual": 725, "error_type": None,
                                                "llm_requests": 2, "total_tokens": 100})

    async def test_rejected_program_is_never_executed(self):
        replay = Mock(side_effect=AssertionError("Rejected program must not run"))
        result = await execute_checked(self.program, {"admitted": False}, "new", self.fallback, replay=replay)
        self.assertEqual(result["route"], "fallback")
        self.assertEqual(result["fallback_reason"], "admission_rejected")
        self.assertEqual(result["actual"], 725)
        self.assertEqual(result["llm_requests"], 2)
        replay.assert_not_called()
        self.fallback.assert_awaited_once()

    async def test_successful_replay_makes_no_fallback_call(self):
        replay = Mock(return_value={"actual": 3, "error_type": None})
        result = await execute_checked(self.program, self.allow, "new", self.fallback, replay=replay)
        self.assertEqual(result["route"], "replay")
        self.assertEqual(result["llm_requests"], 0)
        self.fallback.assert_not_awaited()

    async def test_runtime_exception_falls_back(self):
        replay = Mock(return_value={"actual": None, "error_type": "ValueError"})
        result = await execute_checked(self.program, self.allow, "new", self.fallback, replay=replay)
        self.assertEqual(result["fallback_reason"], "replay_execution_or_type_failure")
        self.assertEqual(result["actual"], 725)

    async def test_wrong_return_type_falls_back_even_if_worker_omits_error(self):
        replay = Mock(return_value={"actual": "725", "error_type": None})
        result = await execute_checked(self.program, self.allow, "new", self.fallback, replay=replay)
        self.assertEqual(result["route"], "fallback")

    async def test_unexpected_worker_failure_falls_back(self):
        replay = Mock(side_effect=RuntimeError("worker failed"))
        result = await execute_checked(self.program, self.allow, "new", self.fallback, replay=replay)
        self.assertEqual(result["route"], "fallback")
        self.assertEqual(result["replay"]["error_type"], "RuntimeError")

    async def test_type_valid_wrong_answer_is_not_oracle_routed(self):
        replay = Mock(return_value={"actual": 999, "error_type": None})
        result = await execute_checked(self.program, self.allow, "new", self.fallback, replay=replay)
        self.assertEqual(result["route"], "replay")
        self.assertEqual(result["actual"], 999)
        self.fallback.assert_not_awaited()

    async def test_ineligible_source_falls_back(self):
        result = await execute_checked({**self.program, "eligible": False}, self.allow, "new", self.fallback)
        self.assertEqual(result["fallback_reason"], "source_ineligible")


class ComparisonTests(unittest.TestCase):
    def test_three_way_comparison_uses_actual_request_counts(self):
        original = [
            {"case_id": "a", "fresh": {"correct": True, "llm_requests": 2}, "replay": {"correct": False}},
            {"case_id": "b", "fresh": {"correct": True, "llm_requests": 1}, "replay": {"correct": True}},
        ]
        common = {"correct": True, "actual": 725, "error_type": None, "route_seconds": 0.1, "workload": "example"}
        records = [
            {**common, "case_id": "a", "route": "fallback", "fallback_reason": "admission_rejected", "llm_requests": 1, "total_tokens": 100},
            {**common, "case_id": "b", "route": "replay", "fallback_reason": None, "llm_requests": 0, "total_tokens": 0},
        ]
        summary = summarize_checked(records, original)
        self.assertEqual(summary["plain_nooa_correct"], 2)
        self.assertEqual(summary["naive_replay_correct"], 1)
        self.assertEqual(summary["checked_correct"], 2)
        self.assertEqual(summary["plain_nooa_model_requests"], 3)
        self.assertEqual(summary["checked_model_requests"], 1)
        self.assertEqual(summary["replay_cases"], 1)
        self.assertEqual(summary["fallback_cases"], 1)
        with self.assertRaisesRegex(ValueError, "same unique"):
            summarize_checked(records, original[:1])


if __name__ == "__main__":
    unittest.main()
