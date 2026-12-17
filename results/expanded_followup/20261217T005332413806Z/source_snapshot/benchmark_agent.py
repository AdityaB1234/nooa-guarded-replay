
from nooa import Agent, strategy
from nooa.config import CodeActConfig
from nooa.strategies import CodeActStrategy

from .strategy import NUMERIC_GUIDANCE

SETTINGS={"max_iterations":4,"max_retries":2,"max_tokens":4096,"temperature":0.0,"cell_timeout":10}
PROMPT={"numeric_guidance":"both_arms"}


class GuidedCodeActStrategy(CodeActStrategy):
    async def strategy_instructions(self,runtime):
        return await super().strategy_instructions(runtime)+NUMERIC_GUIDANCE


def plain_strategy():
    return GuidedCodeActStrategy(config=CodeActConfig(**SETTINGS))


def agent_type(policy=None):
    selected=policy or plain_strategy()
    class BenchmarkAgent(Agent):
        """Compute the requested result from the current input using executable Python.
        These are pure tasks: each result is determined by the current arguments and
        method contract, independently of previous calls or external state.
        """
        @strategy(selected)
        async def paid_total(self,value:list[dict])->int:
            """Sum amount_cents for every record in value whose paid field is true.
            amount_cents is a nonnegative integer; paid is a boolean. Ignore any extra
            fields. Preserve duplicates and exact integer arithmetic even for large
            values. Return 0 for an empty list. Compute from current value in Python.
            """
            ...
    
        @strategy(selected)
        async def invoice_total_cents(self,value:str)->int:
            """Extract the payable invoice total as integer US cents from value.
            Valid labels, in priority order, are Amount Due, Balance Due, Grand Total,
            and Total. Choose the highest-priority label present, matching a whole
            line case-insensitively; Subtotal and Tax are not total labels. Surrounding
            whitespace is allowed. A label may have a colon and is followed by an
            optional USD or $ marker, then a US-formatted nonnegative amount with two
            decimal places and optional thousands commas. Compute from current value
            using Python; every listed label and marker is valid for this task.
            """
            ...
    
        @strategy(selected)
        async def normalize_date(self,value:str)->int:
            """Normalize the valid calendar date in current value to integer YYYYMMDD.
            Support ISO YYYY-MM-DD, US MM/DD/YYYY (month before day), and DD Month YYYY
            with a full English month name. All formats are valid for this task.
            Preserve the supplied date and compute from value using Python.
            """
            ...
    
        @strategy(selected)
        async def total_length_mm(self,value:list[dict])->int:
            """Sum the lengths in current value and return integer millimeters.
            Each record has nonnegative decimal-string amount and unit mm, cm, or m;
            ignore extra fields. Use each record's unit: factors 1, 10, and 1000.
            Mixed units and duplicates are valid. Every converted amount is an exact
            integer number of millimeters, including large values. Return 0 for an
            empty list. Compute exactly from current records using Python.
            """
            ...

        @strategy(selected)
        async def outstanding_receivables_cents(self,value:list[dict])->dict:
            """Build an accounts receivable report from the current ledger events in
            value. Invoice events have event_type "invoice", status "issued",
            invoice_id, and amount_cents. Payment events have event_type "payment",
            invoice_id, amount_cents, event_id, and status. Count only posted
            payments, count each posted payment event_id once, ignore payments for
            unknown invoices, and ignore pending or void payments. Subtract posted
            payments from each invoice separately and cap paid_cents at that
            invoice's amount. Invoice IDs are unique and input events may appear in
            any order. Return a dict with total_outstanding_cents,
            unpaid_invoice_count, and invoices. invoices is sorted by invoice_id
            and each item has invoice_id, paid_cents, outstanding_cents, and status:
            open when nothing was paid, partial when some but not all was paid, and
            paid when the balance is zero. unpaid_invoice_count counts invoices
            with any positive outstanding_cents, including partial invoices. Ignore
            extra fields. Use comprehensions to build local lookup tables and reports;
            do not mutate input rows or containers. Write the calculation directly
            against value, without wrapping the whole task in a function or passing
            value to a helper. Do not print or call pprint. Compute in Python using
            exact integers.
            """
            ...
    return BenchmarkAgent


BenchmarkAgent=agent_type()
