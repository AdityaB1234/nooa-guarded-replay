import json
import unittest

from nooa_guarded_replay.provenance import analyze
from nooa_guarded_replay.program_executor import execute_program


CASES = (
    ("", 0),
    ('{"amount": 12, "paid": true}\n{"amount": 7, "paid": false}', 12),
    ('{"paid": true, "tag": "x", "amount": 4}\n{"amount": 9, "paid": true}', 13),
    ('{"amount": 5, "paid": true}\n{"amount": 5, "paid": true}', 10),
)

EXACT_PROGRAM = """import json
from decimal import Decimal
total = 0
for line in value.splitlines():
    record = json.loads(line, parse_float=Decimal)
    if record.get('paid') is True:
        total += int(record['amount'])
return_result(total)"""

FLOAT_PROGRAM = """import json
total = 0
for line in value.splitlines():
    record = json.loads(line)
    total += int(record['amount'])
return_result(total)"""


def reference(source):
    return sum(int(row["amount"]) for row in map(json.loads, source.splitlines()) if row.get("paid") is True)


class JsonLinesFamilyTests(unittest.TestCase):
    def test_exact_program_matches_reference(self):
        decision = analyze([EXACT_PROGRAM], ["value"])
        self.assertTrue(decision["admitted"], decision)
        for source, expected in CASES:
            result = execute_program([EXACT_PROGRAM], {"value": source})
            self.assertTrue(result["ok"], result)
            self.assertEqual(reference(source), expected)
            self.assertEqual(result["actual"], expected)

    def test_default_json_float_origin_keeps_numeric_guard(self):
        decision = analyze([FLOAT_PROGRAM], ["value"])
        self.assertFalse(decision["admitted"])
        self.assertIn("float_to_integer_conversion", {finding["kind"] for finding in decision["findings"]})

    def test_unparseable_line_fails_replay(self):
        result = execute_program([EXACT_PROGRAM], {"value": '{"amount": 3, "paid": true}\nnot-json'})
        self.assertFalse(result["ok"])


if __name__ == "__main__":
    unittest.main()
