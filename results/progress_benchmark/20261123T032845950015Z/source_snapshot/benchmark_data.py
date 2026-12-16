"""Predeclared multi-family progress benchmark and independent exact labels.

The inputs are synthetic stress cases, not a production distribution. Categories
are deliberately represented in both development-independent evaluation and the
matched live pilot; the pilot is selected by index before any model calls.
"""

from collections import Counter
from datetime import date, timedelta
from decimal import Decimal
import hashlib
import json
import random

from .failure_workloads import reference_answer

FAMILIES = ("aggregation", "invoice_text", "date_formats", "length_units")
METHODS = dict(zip(FAMILIES, ("paid_total", "invoice_total_cents", "normalize_date", "total_length_mm")))


def reference(family, value):
    if family == "aggregation":
        total = 0
        if type(value) is not list:
            raise ValueError("Aggregation input must be a list")
        for row in value:
            if type(row.get("amount_cents")) is not int or row["amount_cents"] < 0 or type(row.get("paid")) is not bool:
                raise ValueError("Invalid aggregation row")
            if row["paid"]:
                total += row["amount_cents"]
        return total
    return reference_answer(family, value)


def sha(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def make_benchmark(seed=5832026, per_family=60, pilot_per_family=12):
    if per_family < 12 or per_family % 12 or pilot_per_family < 12 or pilot_per_family % 12 or pilot_per_family > per_family:
        raise ValueError("Family sizes must be positive multiples of 12, with pilot <= evaluation size")
    rng = random.Random(seed)
    cases = []

    def add(family, category, value, index=None):
        split = "development" if index is None else "evaluation"
        case_id = f"{family}-dev" if index is None else f"{family}-{index:03}"
        cases.append({"id": case_id, "family": family, "method": METHODS[family], "category": category,
                      "split": split, "pilot": index is not None and index < pilot_per_family,
                      "value": value, "expected": reference(family, value)})

    add("aggregation", "mixed", [{"amount_cents":1427,"paid":True},{"amount_cents":316,"paid":False},{"amount_cents":83,"paid":True}])
    add("invoice_text", "grand_total", "Invoice DEV-583\nSubtotal: $23.00\nTax: $1.87\nGrand Total: $24.87")
    add("date_formats", "iso", "2031-07-19")
    add("length_units", "meters", [{"amount":"1.137","unit":"m"},{"amount":"0.863","unit":"m"}])

    aggregation_categories=("mixed","all_paid","all_unpaid","zero","single_paid","single_unpaid",
                            "duplicates","large_integer","reordered","extra_fields","long_list","empty")
    for i in range(per_family):
        category=aggregation_categories[i%12]
        n=rng.randint(3,20)
        rows=[{"amount_cents":rng.randint(1,900000),"paid":bool(rng.randrange(2))} for _ in range(n)]
        if category in ("all_paid","all_unpaid"):
            for row in rows:
                row["paid"]=category=="all_paid"
        elif category=="zero":
            rows=[{"amount_cents":0,"paid":bool(rng.randrange(2))} for _ in range(n)]
        elif category.startswith("single"):
            rows=[{"amount_cents":rng.randint(1,100000),"paid":category=="single_paid"}]
        elif category=="duplicates":
            rows=[{"amount_cents":rng.randint(1,5000),"paid":True}]*rng.randint(2,20)
        elif category=="large_integer":
            rows=[{"amount_cents":2**53+rng.randint(1,10000),"paid":True},{"amount_cents":10**18+rng.randint(1,10000),"paid":True}]
        elif category=="reordered":
            rows=sorted(rows,key=lambda item:item["amount_cents"],reverse=True)
        elif category=="extra_fields":
            for j,row in enumerate(rows):
                row["record_id"]=f"R{i}-{j}"
        elif category=="long_list":
            rows=[{"amount_cents":rng.randint(0,1000000),"paid":bool(rng.randrange(2))} for _ in range(250)]
        elif category=="empty":
            rows=[]
        add("aggregation",category,rows,i)

    invoice_categories=("grand_total","amount_due","balance_grouped","total_only","priority_due","priority_grand",
                        "lowercase","uppercase","whitespace","no_colon","usd_marker","distractors")
    for i in range(per_family):
        category=invoice_categories[i%12]
        cents=rng.randint(100001,9999999) if category=="balance_grouped" else rng.randint(1,99999)
        amount=f"{cents//100:,}.{cents%100:02}" if category=="balance_grouped" else f"{cents//100}.{cents%100:02}"
        line={"amount_due":f"Amount Due: ${amount}","balance_grouped":f"Balance Due: ${amount}",
              "total_only":f"Total: ${amount}","priority_due":f"Total: $9999.99\nAmount Due: ${amount}",
              "priority_grand":f"Total: $9999.99\nGrand Total: ${amount}","lowercase":f"grand total: ${amount}",
              "uppercase":f"GRAND TOTAL: ${amount}","whitespace":f"   Grand Total  :   USD  {amount}   ",
              "no_colon":f"Grand Total ${amount}","usd_marker":f"Grand Total: USD {amount}",
              "distractors":f"Subtotal: $9999.99\nTax: $3.00\nGrand Total: ${amount}\nNotes: total is above"}.get(category,f"Grand Total: ${amount}")
        add("invoice_text",category,f"Invoice E-{seed}-{i:03}\n{line}",i)

    months=("January","February","March","April","May","June","July","August","September","October","November","December")
    date_categories=("iso","us","english","iso_leap","us_ambiguous","english_leap",
                     "iso_year_end","us_year_end","english_year_end","iso_month_end","us_month_end","english_month_end")
    for i in range(per_family):
        category=date_categories[i%12]
        year=2032+4*(i//12)
        if "leap" in category:
            parsed=date(year,2,29)
        elif "year_end" in category:
            parsed=date(year,12,31)
        elif "month_end" in category:
            parsed=date(year,4,30)
        elif "ambiguous" in category:
            parsed=date(year,11,7)
        else:
            parsed=date(year,1,1)+timedelta(days=rng.randrange(350))
        if category.startswith("us"):
            value=f"{parsed.month:02}/{parsed.day:02}/{parsed.year:04}"
        elif category.startswith("english"):
            value=f"{parsed.day:02} {months[parsed.month-1]} {parsed.year:04}"
        else:
            value=parsed.isoformat()
        add("date_formats",category,value,i)

    unit_categories=("meters","centimeters","millimeters","mixed","fraction_meters","fraction_centimeters",
                     "zero","large_decimal","duplicates","reordered","extra_fields","empty")
    factors={"m":Decimal(1000),"cm":Decimal(10),"mm":Decimal(1)}
    for i in range(per_family):
        category=unit_categories[i%12]
        if category=="empty":
            rows=[]
        else:
            count=rng.randint(2,12)
            unit={"meters":"m","centimeters":"cm","millimeters":"mm","fraction_meters":"m",
                  "fraction_centimeters":"cm","large_decimal":"m"}.get(category)
            rows=[]
            for j in range(count):
                selected=unit or ("m","cm","mm")[j%3]
                mm=0 if category=="zero" else (10**15+rng.randint(1,10000) if category=="large_decimal" else rng.randint(1,100000))
                amount=format(Decimal(mm)/factors[selected],"f")
                row={"amount":amount,"unit":selected}
                if category=="extra_fields":
                    row["label"]=f"part-{i}-{j}"
                rows.append(row)
            if category=="duplicates":
                rows=[rows[0]]*count
            elif category=="reordered":
                rows.reverse()
        add("length_units",category,rows,i)

    return {"schema_version":1,"name":"progress_benchmark_v1","seed":seed,"per_family":per_family,
            "pilot_per_family":pilot_per_family,"cases":cases,
            "design":"Synthetic stress suite; one fixed development input and predeclared category-balanced evaluation per family. Exact inputs are new, but task formats were previously explored; not a blind task-generalization claim."}


def validate_dataset(dataset):
    ids=set()
    for case in dataset["cases"]:
        if case["id"] in ids or case["family"] not in FAMILIES or case["method"]!=METHODS[case["family"]]:
            raise ValueError("Duplicate case or invalid family/method")
        ids.add(case["id"])
        if type(case["expected"]) is not int or case["expected"]!=reference(case["family"],case["value"]):
            raise ValueError(f"Incorrect reference: {case['id']}")
    for family in FAMILIES:
        selected=[case for case in dataset["cases"] if case["family"]==family]
        if Counter(case["split"] for case in selected)!={"development":1,"evaluation":dataset["per_family"]}:
            raise ValueError("Incorrect family split")
        if sum(case["pilot"] for case in selected)!=dataset["pilot_per_family"]:
            raise ValueError("Incorrect live pilot size")
    return dataset
