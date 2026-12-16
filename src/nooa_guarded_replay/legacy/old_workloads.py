
import json
import random
from pathlib import Path


def reference_total(invoices: list[dict]) -> int:
    total = 0
    for row in invoices:
        if type(row.get("amount_cents")) is not int or row["amount_cents"] < 0:
            raise ValueError("amount_cents must be a nonnegative integer")
        if type(row.get("paid")) is not bool:
            raise ValueError("paid must be a boolean")
        if row["paid"]:
            total += row["amount_cents"]
    return total


def make_dataset(seed: int = 583) -> dict:
    rng = random.Random(seed)
    cases = []

    def add(case_id, category, rows, split="evaluation"):
        cases.append({
            "id": case_id,
            "category": category,
            "split": split,
            "invoices": rows,
            "expected": reference_total(rows),
        })

    def rows(amounts, paid):
        return [{"amount_cents": amount, "paid": flag}
                for amount, flag in zip(amounts, paid, strict=True)]

    add("dev_mixed", "mixed", rows([1300, 500, 700], [True, False, True]), "development")
    add("dev_all_paid", "all_paid", rows([1, 29, 100, 3050], [True] * 4), "development")
    add("dev_all_unpaid", "all_unpaid", rows([50, 100, 150], [False] * 3), "development")
    add("dev_empty", "empty", [], "development")
    add("single_paid", "single", rows([731], [True]))
    add("single_unpaid", "single", rows([9999], [False]))
    add("zero_paid", "zero", rows([0, 0, 0], [True] * 3))
    add("zero_mixed", "zero", rows([0, 99999, 0], [True, False, True]))
    add("duplicates", "duplicates", rows([125, 125, 125, 125], [True, True, False, True]))
    add("large_amounts", "large_amounts", rows([10**12, 10**12 + 7, 10**15], [True, True, False]))
    ordered = rows([110, 220, 330, 440, 550], [True, False, True, False, True])
    add("ordered", "ordering", ordered)
    add("reversed", "ordering", list(reversed(ordered)))
    add("extra_unpaid", "unpaid_extension", ordered + rows([999999, 888888], [False, False]))
    add("all_paid_50", "all_paid", rows(list(range(1, 51)), [True] * 50))
    add("all_unpaid_50", "all_unpaid", rows(list(range(1, 51)), [False] * 50))
    for size in (5, 12, 25, 100, 250):
        add(f"random_{size}", "random", [
            {"amount_cents": rng.randint(0, 100000), "paid": bool(rng.getrandbits(1))}
            for _ in range(size)
        ])
    return {"schema_version": 1, "workload": "paid_invoice_total", "seed": seed, "cases": cases}


def load_dataset(path: Path) -> dict:
    dataset = json.loads(path.read_text(encoding="utf-8"))
    if dataset.get("schema_version") != 1 or dataset.get("workload") != "paid_invoice_total":
        raise ValueError("Unsupported dataset schema or workload")
    cases = dataset.get("cases")
    if not isinstance(cases, list) or not cases:
        raise ValueError("Dataset must contain at least one case")
    seen = set()
    for case in cases:
        if not isinstance(case.get("id"), str) or not case["id"] or case["id"] in seen:
            raise ValueError("Case IDs must be unique nonempty strings")
        seen.add(case["id"])
        if case.get("split") not in ("development", "evaluation"):
            raise ValueError(f"Invalid split for {case['id']}")
        if not isinstance(case.get("invoices"), list):
            raise ValueError(f"Invalid invoices for {case['id']}")
        expected = reference_total(case["invoices"])
        if type(case.get("expected")) is not int or case["expected"] != expected:
            raise ValueError(f"Incorrect reference answer for {case['id']}")
    return dataset
