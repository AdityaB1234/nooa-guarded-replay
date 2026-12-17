
from collections import Counter
from datetime import date, timedelta
from decimal import Decimal
import hashlib
import json
import random
import re


def reference_answer(workload: str, value) -> int:
    if workload == "invoice_text":
        priority = ("amount due", "balance due", "grand total", "total")
        matches = re.findall(
            r"^\s*(Amount Due|Balance Due|Grand Total|Total)\s*:?\s*(?:USD\s*|\$\s*)?([0-9][0-9,]*\.[0-9]{2})\s*$",
            value, flags=re.IGNORECASE | re.MULTILINE,
        )
        if not matches:
            raise ValueError("Invoice has no supported total line")
        _, amount = min(matches, key=lambda item: priority.index(item[0].lower()))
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


FAMILIES = ("aggregation", "invoice_text", "date_formats", "length_units", "receivables")
CAPTURES = 3
DEVELOPMENT_INPUTS = {
    "aggregation": (("mixed", [{"amount_cents":1427,"paid":True},{"amount_cents":316,"paid":False},{"amount_cents":83,"paid":True}]),
                    ("mixed", [{"amount_cents":5000,"paid":False},{"amount_cents":2210,"paid":True}]),
                    ("mixed", [{"amount_cents":99,"paid":True},{"amount_cents":1,"paid":True},{"amount_cents":700,"paid":False},{"amount_cents":12,"paid":True}])),
    "invoice_text": (("grand_total", "Invoice DEV-583\nSubtotal: $23.00\nTax: $1.87\nGrand Total: $24.87"),
                     ("amount_due", "Invoice DEV-584\nAmount Due: $105.40"),
                     ("total_only", "Invoice DEV-585\nSubtotal: $8.00\nTotal: $8.64")),
    "date_formats": (("iso", "2031-07-19"), ("us", "07/04/2030"), ("english", "12 March 2029")),
    "length_units": (("meters", [{"amount":"1.137","unit":"m"},{"amount":"0.863","unit":"m"}]),
                     ("mixed", [{"amount":"25","unit":"cm"},{"amount":"340","unit":"mm"}]),
                     ("mixed", [{"amount":"2.5","unit":"m"},{"amount":"0.7","unit":"cm"}])),
    "receivables": (("partial_payment", [
                        {"event_id":"I-1","event_type":"invoice","invoice_id":"INV-1","amount_cents":12500,"status":"issued"},
                        {"event_id":"P-1","event_type":"payment","invoice_id":"INV-1","amount_cents":4000,"status":"posted"}]),
                    ("pending_payment", [
                        {"event_id":"I-2","event_type":"invoice","invoice_id":"INV-2","amount_cents":8600,"status":"issued"},
                        {"event_id":"P-2","event_type":"payment","invoice_id":"INV-2","amount_cents":8600,"status":"pending"}]),
                    ("multiple_invoices", [
                        {"event_id":"I-3","event_type":"invoice","invoice_id":"INV-3","amount_cents":5100,"status":"issued"},
                        {"event_id":"I-4","event_type":"invoice","invoice_id":"INV-4","amount_cents":7200,"status":"issued"},
                        {"event_id":"P-3","event_type":"payment","invoice_id":"INV-3","amount_cents":5100,"status":"posted"},
                        {"event_id":"P-4","event_type":"payment","invoice_id":"INV-4","amount_cents":2000,"status":"posted"}])),
}
METHODS = dict(zip(FAMILIES, ("paid_total", "invoice_total_cents", "normalize_date", "total_length_mm",
                              "outstanding_receivables_cents")))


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
    if family == "receivables":
        if type(value) is not list:
            raise ValueError("Receivables input must be a list")
        invoices = {}
        payments = {}
        seen = set()
        for row in value:
            if type(row.get("invoice_id")) is not str:
                raise ValueError("Invoice identifiers must be strings")
            if type(row.get("amount_cents")) is not int or row["amount_cents"] < 0:
                raise ValueError("Ledger amounts must be nonnegative integers")
            if row.get("event_type") == "invoice" and row.get("status") == "issued":
                if row["invoice_id"] in invoices:
                    raise ValueError("Invoice identifiers must be unique")
                invoices[row["invoice_id"]] = row["amount_cents"]
            elif row.get("event_type") == "payment":
                if type(row.get("event_id")) is not str:
                    raise ValueError("Payment event identifiers must be strings")
                if row.get("status") != "posted" or row["event_id"] in seen:
                    continue
                seen.add(row["event_id"])
                payments[row["invoice_id"]] = payments.get(row["invoice_id"], 0) + row["amount_cents"]
            else:
                raise ValueError("Unsupported ledger event")
        report = []
        for invoice_id, amount in sorted(invoices.items()):
            paid = min(amount, payments.get(invoice_id, 0))
            balance = amount - paid
            status = "paid" if balance == 0 else "partial" if paid else "open"
            report.append({"invoice_id":invoice_id,"paid_cents":paid,
                           "outstanding_cents":balance,"status":status})
        return {"total_outstanding_cents":sum(row["outstanding_cents"] for row in report),
                "unpaid_invoice_count":sum(row["outstanding_cents"] > 0 for row in report),
                "invoices":report}
    return reference_answer(family, value)


def output_valid(family, value):
    if family != "receivables":
        return type(value) is int
    if type(value) is not dict or set(value) != {"total_outstanding_cents", "unpaid_invoice_count", "invoices"}:
        return False
    if type(value["total_outstanding_cents"]) is not int or type(value["unpaid_invoice_count"]) is not int:
        return False
    if type(value["invoices"]) is not list:
        return False
    seen = set()
    invoice_ids = []
    for row in value["invoices"]:
        if (type(row) is not dict or set(row) != {"invoice_id", "paid_cents", "outstanding_cents", "status"}
                or type(row["invoice_id"]) is not str
                or type(row["paid_cents"]) is not int or row["paid_cents"] < 0
                or type(row["outstanding_cents"]) is not int or row["outstanding_cents"] < 0
                or type(row["status"]) is not str or row["status"] not in {"open", "partial", "paid"}
                or row["invoice_id"] in seen):
            return False
        seen.add(row["invoice_id"])
        invoice_ids.append(row["invoice_id"])
        expected_status = "paid" if row["outstanding_cents"] == 0 else "partial" if row["paid_cents"] else "open"
        if row["status"] != expected_status:
            return False
    return (invoice_ids == sorted(invoice_ids)
            and value["total_outstanding_cents"] == sum(row["outstanding_cents"] for row in value["invoices"])
            and value["unpaid_invoice_count"] == sum(row["outstanding_cents"] > 0 for row in value["invoices"]))


def json_equal(left, right):
    return json.dumps(left, sort_keys=True, separators=(",", ":"), allow_nan=False) == json.dumps(
        right, sort_keys=True, separators=(",", ":"), allow_nan=False)


def float_programs(value):
    factor = {"m": 1000, "cm": 10, "mm": 1}
    return (sum(int(float(r["amount"]) * factor[r["unit"]]) for r in value),
            int(sum(float(r["amount"]) * factor[r["unit"]] for r in value)),
            int(sum(float(r["amount"]) * factor[r["unit"]] / 1000 for r in value) * 1000))


def float_boundary_amount(rng):
    while True:
        mm = rng.randint(1000, 100000)
        amount = format(Decimal(mm) / Decimal(1000), "f")
        if int(float(amount) * 1000) != mm:
            return amount


def sha(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def make_benchmark(seed=5832030, per_family=60, pilot_per_family=12):
    if per_family < 12 or per_family % 12 or pilot_per_family < 12 or pilot_per_family % 12 or pilot_per_family > per_family:
        raise ValueError("Family sizes must be positive multiples of 12, with pilot <= evaluation size")
    rng = random.Random(seed)
    cases = []

    def add(family, category, value, index=None, capture=None):
        split = "development" if index is None else "evaluation"
        if index is None:
            case_id = f"{family}-dev" if capture == 1 else f"{family}-dev{capture}"
        else:
            case_id = f"{family}-{index:03}"
        cases.append({"id": case_id, "family": family, "method": METHODS[family], "category": category,
                      "split": split, "capture": capture, "pilot": index is not None and index < pilot_per_family,
                      "value": value, "expected": reference(family, value)})

    for capture in range(1, CAPTURES + 1):
        for family in FAMILIES:
            category, value = DEVELOPMENT_INPUTS[family][capture - 1]
            add(family, category, value, capture=capture)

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
        year=2031+3*(i//12)  
        if "leap" in category:
            parsed=date(year+(-year%4),2,29)
        elif "year_end" in category:
            parsed=date(year,12,31)
        elif "month_end" in category:
            parsed=date(year,4,30)
        elif "ambiguous" in category:
            month=rng.randint(1,12)
            parsed=date(year,month,rng.choice([day for day in range(1,13) if day!=month]))
        else:
            parsed=date(year,1,1)+timedelta(days=rng.randrange(350))
        if category.startswith("us"):
            value=f"{parsed.month:02}/{parsed.day:02}/{parsed.year:04}"
        elif category.startswith("english"):
            value=f"{parsed.day:02} {months[parsed.month-1]} {parsed.year:04}"
        else:
            value=parsed.isoformat()
        add("date_formats",category,value,i)

    unit_categories=("meters","centimeters","millimeters","mixed","float_boundary","fraction_centimeters",
                     "zero","large_decimal","duplicates","reordered","extra_fields","empty")
    factors={"m":Decimal(1000),"cm":Decimal(10),"mm":Decimal(1)}
    for i in range(per_family):
        category=unit_categories[i%12]
        if category=="empty":
            rows=[]
        else:
            count=rng.randint(2,12)
            unit={"meters":"m","centimeters":"cm","millimeters":"mm","float_boundary":"m",
                  "fraction_centimeters":"cm","large_decimal":"m"}.get(category)
            rows=[]
            for j in range(count):
                selected=unit or ("m","cm","mm")[j%3]
                if category=="zero":
                    mm=0
                elif category=="large_decimal":
                    mm=10**15+rng.randint(1,10000)
                elif category=="float_boundary":
                    mm=None
                else:
                    mm=rng.randint(1,100000)
                amount=float_boundary_amount(rng) if mm is None else format(Decimal(mm)/factors[selected],"f")
                row={"amount":amount,"unit":selected}
                if category=="extra_fields":
                    row["label"]=f"part-{i}-{j}"
                rows.append(row)
            if category=="float_boundary":
                while any(answer==reference("length_units",rows) for answer in float_programs(rows)):
                    rows=[{"amount":float_boundary_amount(rng),"unit":"m"} for _ in range(count)]
            if category=="duplicates":
                rows=[rows[0]]*count
            elif category=="reordered":
                rows.reverse()
        add("length_units",category,rows,i)

    receivables_categories=("partial_payment","multiple_invoices","duplicate_delivery","overpayment",
                            "empty_ledger","large_amounts","many_invoices","long_payment_history",
                            "pending_and_void","shuffled_events","unmatched_payment","extra_fields",
                            "single_open","paid_in_full","zero_invoice","multiple_partial_payments",
                            "no_payments","case_sensitive_ids")
    for i in range(per_family):
        category=receivables_categories[i%len(receivables_categories)]
        rows=[]
        base=f"INV-{seed}-{i:03}"
        amount=rng.randint(100,500000)

        def add_invoice(invoice_id, cents, suffix):
            rows.append({"event_id":f"I-{i}-{suffix}","event_type":"invoice","invoice_id":invoice_id,
                         "amount_cents":cents,"status":"issued"})

        def add_payment(invoice_id, cents, suffix, status="posted"):
            rows.append({"event_id":f"P-{i}-{suffix}","event_type":"payment","invoice_id":invoice_id,
                         "amount_cents":cents,"status":status})

        if category=="empty_ledger":
            pass
        elif category in ("single_open","no_payments"):
            for j in range(1 if category=="single_open" else 5):
                add_invoice(f"{base}-{j}",rng.randint(100,500000),f"{j}")
        elif category in ("paid_in_full","partial_payment","pending_and_void","overpayment","zero_invoice",
                         "duplicate_delivery","unmatched_payment","extra_fields","multiple_partial_payments",
                         "large_amounts","long_payment_history"):
            cents=(10**18+rng.randint(1,10000) if category=="large_amounts" else
                   0 if category=="zero_invoice" else amount)
            add_invoice(base,cents,"0")
            if category=="paid_in_full":
                add_payment(base,cents,"0")
            elif category in ("partial_payment","multiple_partial_payments"):
                pieces=1 if category=="partial_payment" else 5
                for j in range(pieces):
                    add_payment(base,max(1,cents//(pieces*3)),f"{j}")
            elif category=="pending_and_void":
                add_payment(base,cents//3,"pending","pending")
                add_payment(base,cents//3,"void","void")
            elif category=="overpayment":
                add_payment(base,cents+rng.randint(1,cents),"0")
            elif category=="duplicate_delivery":
                add_payment(base,cents//2,"duplicate")
                rows.append(dict(rows[-1]))
            elif category=="unmatched_payment":
                add_payment(f"MISSING-{i}",cents//2,"orphan")
            elif category=="extra_fields":
                add_payment(base,cents//2,"0")
                for row in rows:
                    row.update(source={"system":"billing-export","batch":i},exported=True)
            elif category=="large_amounts":
                add_payment(base,cents//3,"0")
            elif category=="long_payment_history":
                for j in range(100):
                    add_payment(base,10,f"history-{j}")
                    if j%10==0:
                        rows.append(dict(rows[-1]))
        elif category in ("multiple_invoices","many_invoices","shuffled_events","case_sensitive_ids"):
            count=4 if category!="many_invoices" else 75
            ids=("INV-A","inv-a") if category=="case_sensitive_ids" else tuple(f"{base}-{j:03}" for j in range(count))
            for j,invoice_id in enumerate(ids):
                cents=rng.randint(100,500000)
                add_invoice(invoice_id,cents,f"{j}")
                if category=="case_sensitive_ids":
                    if j==0:
                        add_payment(invoice_id,cents,"pay-0")
                    else:
                        add_payment(invoice_id,cents//2,"pay-1")
                elif j%2==0:
                    add_payment(invoice_id,cents//2,f"pay-{j}")
            if category=="shuffled_events":
                rng.shuffle(rows)
        if category=="extra_fields":
            for row in rows:
                row["region"]="north"
        add("receivables",category,rows,i)

    return {"schema_version":5,"name":"progress_benchmark_v5","seed":seed,"per_family":per_family,
            "pilot_per_family":pilot_per_family,"captures":CAPTURES,"cases":cases}

def validate_dataset(dataset):
    ids=set()
    for case in dataset["cases"]:
        if case["id"] in ids or case["family"] not in FAMILIES or case["method"]!=METHODS[case["family"]]:
            raise ValueError("Duplicate case or invalid family/method")
        ids.add(case["id"])
        expected=reference(case["family"],case["value"])
        if not output_valid(case["family"],case["expected"]) or not json_equal(case["expected"],expected):
            raise ValueError(f"Incorrect reference: {case['id']}")
        if case["category"]=="float_boundary" and any(answer==case["expected"] for answer in float_programs(case["value"])):
            raise ValueError(f"float_boundary case does not expose float truncation: {case['id']}")
    for family in FAMILIES:
        selected=[case for case in dataset["cases"] if case["family"]==family]
        if Counter(case["split"] for case in selected)!={"development":dataset["captures"],"evaluation":dataset["per_family"]}:
            raise ValueError("Incorrect family split")
        if sorted(case["capture"] for case in selected if case["split"]=="development")!=list(range(1,dataset["captures"]+1)):
            raise ValueError("Each capture needs exactly one development input per family")
        if sum(case["pilot"] for case in selected)!=dataset["pilot_per_family"]:
            raise ValueError("Incorrect live pilot size")
    return dataset
