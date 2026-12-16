
from nooa import Agent, strategy
from nooa.config import CodeActConfig
from nooa.strategies import CodeActStrategy


STRATEGY_SETTINGS = {
    "max_iterations": 4,
    "max_retries": 1,
    "max_tokens": 2048,
    "temperature": 0.0,
    "cell_timeout": 10,
}


class InvoiceAgent(Agent):
    """Calculate totals from invoice records."""

    @strategy(CodeActStrategy(config=CodeActConfig(**STRATEGY_SETTINGS)))
    async def total_paid(self, invoices: list[dict[str, int | bool]]) -> int:
        """Use executable Python to sum amount_cents for paid invoices.
        Calculate from the current input records and return an integer.
        Return 0 if there are no paid invoices.
        """
        ...
