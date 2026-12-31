"""The deciding agents see the fundamentals report and state what they rest on."""

from unittest.mock import MagicMock

import pytest

from tradingagents.agents.evidence import EVIDENCE_RULES, fundamentals_section
from tradingagents.agents.managers.portfolio_manager import create_portfolio_manager
from tradingagents.agents.managers.research_manager import create_research_manager
from tradingagents.agents.schemas import PortfolioDecision, render_pm_decision
from tradingagents.agents.trader.trader import create_trader

pytestmark = pytest.mark.unit
REPORT = "FY2028 EPS average 16.64 assumes +72.4%"


def _state(**extra):
    risk = dict.fromkeys(("history", "aggressive_history", "conservative_history", "neutral_history",
                          "current_aggressive_response", "current_conservative_response",
                          "current_neutral_response"), "debate")
    return {"company_of_interest": "NVDA", "trade_date": "2026-12-30", "asset_type": "stock",
            "market_report": "", "fundamentals_report": REPORT, "investment_plan": "plan",
            "trader_investment_plan": "proposal", "risk_debate_state": {**risk, "count": 1},
            "investment_debate_state": {"history": "debate", "count": 1}, **extra}


def _prompt(create, state):
    """What the agent sends, over its free-text path."""
    llm = MagicMock()
    llm.with_structured_output.side_effect = NotImplementedError
    llm.invoke.return_value.content = "**Rating**: Hold"
    create(llm)(state)
    return str(llm.invoke.call_args.args[0])


@pytest.mark.parametrize("create", [create_research_manager, create_portfolio_manager])
def test_the_managers_read_the_fundamentals_report_itself(create):
    prompt = _prompt(create, _state())
    assert REPORT in prompt and EVIDENCE_RULES in prompt
    assert "Fundamentals Report" not in _prompt(create, _state(fundamentals_report=""))


def test_a_figure_from_another_report_is_not_dropped():
    """A decision threw out a real debt buyback because this report did not have it."""
    assert "not wrong because this report lacks it" in fundamentals_section(_state())


def test_the_trader_gets_the_same_rules():
    assert "amounts the company owes" in _prompt(create_trader, _state())


def test_a_state_without_the_report_has_no_section():
    assert fundamentals_section({}) == ""


def _decision(**extra):
    return PortfolioDecision(rating="Hold", executive_summary="s", investment_thesis="t", **extra)


def test_the_decision_shows_its_assumption_and_target_basis():
    out = render_pm_decision(_decision(valuation_assumption="FY2028, +72%", price_target=162,
                                       target_basis="50-day average"))
    assert "**Valuation Assumption**: FY2028, +72%" in out and "**Target Basis**: 50-day average" in out


def test_a_target_without_a_basis_says_so():
    assert "**Target Basis**: not provided" in render_pm_decision(_decision(price_target=162))
    assert "Target Basis" not in render_pm_decision(_decision())
