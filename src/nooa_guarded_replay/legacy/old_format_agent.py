
from nooa import Agent, strategy
from nooa.config import CodeActConfig
from nooa.strategies import CodeActStrategy


FORMAT_SETTINGS = {"max_iterations": 6, "max_retries": 1, "max_tokens": 4096,
                   "temperature": 0.0, "cell_timeout": 10}


class FormatAgent(Agent):
    """Compute the requested result from the current input using executable Python."""

    @strategy(CodeActStrategy(config=CodeActConfig(**FORMAT_SETTINGS)))
    async def invoice_total_cents(self, value: str) -> int:
        """Extract the payable invoice total as integer US cents from value.
        Valid labels are Amount Due, Balance Due, Grand Total, and Total, in that
        priority order. Choose the highest-priority label present. Match a whole
        line label, case-insensitively; Subtotal and Tax are not total labels.
        A label may have a colon and is followed by an optional USD or $ marker,
        then a US-formatted nonnegative amount with two decimal places and
        optional thousands commas. All supported labels and currency markers are
        valid input formats for this same task. Compute from value using Python.
        """
        ...

    @strategy(CodeActStrategy(config=CodeActConfig(**FORMAT_SETTINGS)))
    async def normalize_date(self, value: str) -> int:
        """Normalize value to an integer YYYYMMDD using executable Python.
        Supported inputs are ISO YYYY-MM-DD, US MM/DD/YYYY (month before day),
        and DD Month YYYY with a full English month name, such as 05 March 2026.
        These are all valid formats for this same task. Dates are valid calendar
        dates. Preserve the supplied date; compute the result from value.
        """
        ...

    @strategy(CodeActStrategy(config=CodeActConfig(**FORMAT_SETTINGS)))
    async def total_length_mm(self, value: list[dict[str, str]]) -> int:
        """Sum the lengths in value and return an integer number of millimeters.
        Each record has amount (a nonnegative decimal string) and unit, which is
        mm, cm, or m. Use the unit on each record: 1 cm = 10 mm and 1 m = 1000 mm.
        Units may differ within a list. Every converted amount is an exact integer
        number of millimeters. Return 0 for an empty list. Use executable Python
        to compute from the current records; all three units are valid inputs.
        """
        ...
