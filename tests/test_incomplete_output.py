"""Placeholder prices and cut-off text from small models do not reach a report."""

import pytest
from pydantic import ValidationError

from tradingagents.agents.schemas import (
    PortfolioDecision,
    SentimentReport,
    TraderProposal,
    render_pm_decision,
)

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("value", [-0.0, 0, "0", "-5", "-0.0"])
def test_a_price_of_zero_or_less_is_not_a_price(value):
    decision = PortfolioDecision(rating="Underweight", executive_summary="s", investment_thesis="t",
                                 price_target=value, target_basis="b")
    assert decision.price_target is None
    assert "**Price Target**: not provided" in render_pm_decision(decision)
    assert TraderProposal(action="Sell", reasoning="r", stop_loss=value).stop_loss is None


@pytest.mark.parametrize("value", [120.5, "120.5", "$120.50"])
def test_a_real_price_is_kept(value):
    assert TraderProposal(action="Buy", reasoning="r", entry_price=value).entry_price == 120.5


def test_a_narrative_cut_inside_bold_text_is_refused():
    fields = {"overall_band": "Mixed", "overall_score": 5.5, "confidence": "low"}
    with pytest.raises(ValidationError, match="middle of bold"):
        SentimentReport(narrative="**Themes:**\n1. **The ", **fields)
    assert SentimentReport(narrative="**Themes:** all here.", **fields).narrative
