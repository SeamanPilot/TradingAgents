"""Rules the three deciding agents share for using figures from the reports."""

from __future__ import annotations

EVIDENCE_RULES = """**Using the figures** (these apply to bullish and bearish arguments alike):
- A P/E on forecast earnings rests on that forecast. Wherever you use one, name the fiscal year it covers, the profit growth it assumes, and the P/E on the lowest estimate, as far as the evidence gives them. Do not call a stock cheap or expensive on a forward P/E without them.
- Purchase, supply, lease and similar commitments are amounts the company owes. They are not orders, backlog or revenue, and do not show customer demand by themselves. Name the largest, and the largest guarantee of another party's debts, among the risks.
- Counts of raised and cut estimates are revisions, not a share of all analysts. Give the number of analysts separately.
- If an argument uses a figure the evidence contradicts, use the evidence and say so."""


def fundamentals_section(state) -> str:
    """The fundamentals report for a deciding agent, or "" when that analyst did not run.

    The deciding agents otherwise see its figures only as the debate quoted them.
    """
    report = (state.get("fundamentals_report") or "").strip()
    if not report:
        return ""
    return ("**Fundamentals Report** (the source for company figures; it outranks the debate's "
            "account of them. The market, news and sentiment reports are not shown here, and the debate "
            "cites them too, for prices, rates, recent filings and events. A figure is not wrong because "
            "this report lacks it: weigh it, and say it comes from the debate):\n"
            f"{report}\n\n---\n\n")
