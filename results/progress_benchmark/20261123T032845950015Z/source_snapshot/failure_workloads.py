"""Fixed, valid format variations with independent exact reference answers."""

import json
import re
from datetime import date
from decimal import Decimal
from pathlib import Path


def reference_answer(workload: str, value) -> int:
    if workload == "invoice_text":
        priority = ("amount due", "balance due", "grand total", "total")
        matches = re.findall(
            r"^\s*(Amount Due|Balance Due|Grand Total|Total)\s*:?\s*(?:USD\s*|\$\s*)?([0-9][0-9,]*\.[0-9]{2})\s*$",
            value, flags=re.IGNORECASE | re.MULTILINE,
        )
        if not matches:
            raise ValueError("Invoice has no supported total line")
        label, amount = min(matches, key=lambda item: priority.index(item[0].lower()))
        return int(Decimal(amount.replace(",", "")) * 100)
    if workload == "date_formats":
        if re.fullmatch(r"\d{4}-\d{2}-\d{2}", value):
            year, month, day = map(int, value.split("-"))
        elif re.fullmatch(r"\d{2}/\d{2}/\d{4}", value):
            month, day, year = map(int, value.split("/"))
        else:
            months = {name.lower(): i for i, name in enumerate(("January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"), 1)}
            day_text, month_text, year_text = value.split()
            year, month, day = int(year_text), months[month_text.lower()], int(day_text)
        parsed = date(year, month, day)
        return parsed.year * 10000 + parsed.month * 100 + parsed.day
    if workload == "length_units":
        factors = {"mm": Decimal(1), "cm": Decimal(10), "m": Decimal(1000)}
        total = Decimal(0)
        for row in value:
            amount = Decimal(row["amount"]) * factors[row["unit"]]
            if amount < 0 or amount != amount.to_integral_value():
                raise ValueError("Length must convert to an exact nonnegative integer")
            total += amount
        return int(total)
    raise ValueError(f"Unknown workload: {workload}")


def make_failure_dataset() -> dict:
    cases = []

    def add(case_id, workload, method, value, split="evaluation"):
        cases.append({"id": case_id, "workload": workload, "method": method,
                      "split": split, "value": value, "expected": reference_answer(workload, value)})

    add("invoice_dev", "invoice_text", "invoice_total_cents",
        "Invoice D-001\nSubtotal: $18.00\nTax: $2.00\nGrand Total: $20.00", "development")
    for case_id, text in (
        ("invoice_grand_other", "Invoice A-101\nGrand Total: $7.25"),
        ("invoice_amount_due", "Invoice A-102\nAmount Due: USD 42.75"),
        ("invoice_balance_grouped", "Invoice A-103\nBalance Due: $1,234.56"),
        ("invoice_total_only", "Invoice A-104\nSubtotal: $90.00\nTax: $10.00\nTotal: $100.00"),
        ("invoice_priority_grand", "Invoice A-105\nTotal: $120.00\nGrand Total: $100.00"),
        ("invoice_priority_due", "Invoice A-106\nTotal: $100.00\nAmount Due: $80.00"),
    ):
        add(case_id, "invoice_text", "invoice_total_cents", text)
    add("date_dev", "date_formats", "normalize_date", "2026-03-05", "development")
    for case_id, text in (
        ("date_iso_newyear", "2027-12-31"), ("date_us_march", "03/05/2026"),
        ("date_us_december", "12/31/2027"), ("date_english_march", "05 March 2026"),
        ("date_english_december", "31 December 2027"), ("date_iso_leap", "2028-02-29"),
    ):
        add(case_id, "date_formats", "normalize_date", text)
    add("units_dev", "length_units", "total_length_mm", [
        {"amount": "1.25", "unit": "m"}, {"amount": "0.75", "unit": "m"},
    ], "development")
    for case_id, rows in (
        ("units_cm", [{"amount": "125", "unit": "cm"}]),
        ("units_mixed", [{"amount": "1", "unit": "m"}, {"amount": "50", "unit": "cm"}, {"amount": "250", "unit": "mm"}]),
        ("units_small_m", [{"amount": "0.003", "unit": "m"}]),
        ("units_decimal_cm", [{"amount": "12.5", "unit": "cm"}]),
        ("units_zero", [{"amount": "0", "unit": "m"}, {"amount": "0", "unit": "cm"}]),
        ("units_large_m", [{"amount": "3456.789", "unit": "m"}]),
    ):
        add(case_id, "length_units", "total_length_mm", rows)
    return {"schema_version": 1, "study": "valid_format_variations", "cases": cases,
            "design": "One fixed development source and six valid evaluation inputs per workload; no code is hand-written for replay."}


def load_failure_dataset(path: Path) -> dict:
    dataset = json.loads(path.read_text())
    if dataset.get("study") != "valid_format_variations" or dataset.get("schema_version") != 1:
        raise ValueError("Unsupported failure-study dataset")
    seen = set()
    methods = {"invoice_text": "invoice_total_cents", "date_formats": "normalize_date", "length_units": "total_length_mm"}
    for case in dataset["cases"]:
        if case["id"] in seen or case["method"] != methods[case["workload"]]:
            raise ValueError("Invalid case ID or method")
        seen.add(case["id"])
        if case["split"] not in ("development", "evaluation"):
            raise ValueError("Invalid split")
        if type(case["expected"]) is not int or reference_answer(case["workload"], case["value"]) != case["expected"]:
            raise ValueError(f"Incorrect reference label for {case['id']}")
    for workload in methods:
        if sum(case["workload"] == workload and case["split"] == "development" for case in dataset["cases"]) != 1:
            raise ValueError("Exactly one fixed development source is required per workload")
    return dataset
