import unittest

from nooa_guarded_replay.provenance import analyze
from nooa_guarded_replay.program_cache import guards_compatible, input_guard
from nooa_guarded_replay.program_executor import execute_program


CASES = (
    ([], "paid", 0),
    ([{"group": "paid", "amount": 4}, {"group": "open", "amount": 9}], "paid", 1),
    ([{"group": "open", "amount": 9, "tag": "a"}, {"group": "paid", "amount": 4, "tag": "b"}], "paid", 1),
    ([{"group": "paid", "amount": 4}, {"group": "paid", "amount": 5}], "paid", 2),
    ([{"group": "open", "amount": 9}], "missing", 0),
)

FIELD_PROGRAM = "return_result(sum(1 for record in records if record.get('group') == group))"
WHOLE_RECORD_PROGRAM = "return_result(sum(len(record) for record in records) + len(group))"
ITEMS_PROGRAM = "return_result(sum(len(list(record.items())) for record in records) + len(group))"
DYNAMIC_KEY_PROGRAM = "return_result(sum(record[key] for record in records if record.get('group') == group))"


def reference(records, group):
    return sum(record["group"] == group for record in records)


class GroupCountFamilyTests(unittest.TestCase):
    def test_reference_cases(self):
        for records, group, expected in CASES:
            with self.subTest(records=records, group=group):
                self.assertEqual(reference(records, group), expected)

    def test_field_only_program_handles_extra_fields_and_record_order(self):
        decision = analyze([FIELD_PROGRAM], ["records", "group"], record_inputs=["records"])
        self.assertTrue(decision["admitted"], decision)
        self.assertFalse(decision["whole_record_use"])
        for records, group, expected in CASES:
            result = execute_program([FIELD_PROGRAM], {"records": records, "group": group})
            self.assertTrue(result["ok"], result)
            self.assertEqual(result["actual"], expected)
        original = input_guard({"records": CASES[1][0], "group": "paid"})
        extra = input_guard({"records": CASES[2][0], "group": "paid"})
        self.assertTrue(guards_compatible(original, extra, allow_extra_fields=True))

    def test_empty_list_program_is_admitted_for_fallback_coverage(self):
        decision = analyze([FIELD_PROGRAM], ["records", "group"], record_inputs=["records"])
        empty = input_guard({"records": [], "group": "paid"})
        populated = input_guard({"records": CASES[1][0], "group": "paid"})
        self.assertTrue(decision["admitted"], decision)
        self.assertTrue(guards_compatible(populated, empty))
        self.assertFalse(guards_compatible(empty, populated))
        result = execute_program([FIELD_PROGRAM], {"records": [], "group": "paid"})
        self.assertTrue(result["ok"], result)
        self.assertEqual(result["actual"], 0)
        self.assertEqual(reference([], "paid"), 0)

    def test_whole_record_and_dynamic_key_programs_block_extra_fields(self):
        for source in (WHOLE_RECORD_PROGRAM, ITEMS_PROGRAM, DYNAMIC_KEY_PROGRAM):
            with self.subTest(source=source):
                decision = analyze([source], ["records", "group", "key"] if "key" in source else ["records", "group"], record_inputs=["records"])
                self.assertTrue(decision["admitted"], decision)
                self.assertTrue(decision["whole_record_use"])
                a = input_guard({"records": CASES[1][0], "group": "paid"})
                b = input_guard({"records": CASES[2][0], "group": "paid"})
                self.assertFalse(guards_compatible(a, b, allow_extra_fields=not decision["whole_record_use"]))

    def test_missing_fields_and_changed_shared_types_remain_incompatible(self):
        source = input_guard({"records": [{"group": "paid", "amount": 4}], "group": "paid"})
        missing = input_guard({"records": [{"amount": 4}], "group": "paid"})
        changed = input_guard({"records": [{"group": 1, "amount": 4, "tag": "x"}], "group": "paid"})
        self.assertFalse(guards_compatible(source, missing, allow_extra_fields=True))
        self.assertFalse(guards_compatible(source, changed, allow_extra_fields=True))


if __name__ == "__main__":
    unittest.main()
