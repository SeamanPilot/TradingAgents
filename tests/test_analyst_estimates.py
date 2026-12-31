"""Analyst estimates and the profit implied by guidance."""

from unittest import mock

import pytest

from tradingagents.agents import tools
from tradingagents.agents.analysts import fundamentals_analyst
from tradingagents.dataflows import date_window, router
from tradingagents.dataflows.errors import NoMarketDataError
from tradingagents.dataflows.vendors.yahoo import common, estimates

pytestmark = pytest.mark.unit
TODAY = "2026-12-31"


def _raw(**values):
    return {key: {"raw": value} for key, value in values.items()}


def _item(period, end, eps, before=2.0, up=5):
    low, average, high = eps
    return {
        "period": period, "endDate": end,
        "earningsEstimate": {**_raw(low=low, avg=average, high=high, numberOfAnalysts=40, yearAgoEps=before),
                             "earningsCurrency": "USD"},
        "revenueEstimate": {**_raw(low=3.0e11, avg=4.0e11, high=5.0e11, numberOfAnalysts=41,
                                   yearAgoRevenue=2.0e11), "revenueCurrency": "USD"},
        "epsTrend": {**_raw(**{"current": average, "7daysAgo": average, "30daysAgo": average,
                               "60daysAgo": average, "90daysAgo": average / 1.25}), "epsTrendCurrency": "USD"},
        "epsRevisions": {**_raw(upLast30days=up, downLast30days=1), "epsRevisionsCurrency": "USD"},
    }


TREND = [_item("0q", "2027-01-31", (2.5, 2.8, 3.0)), _item("+1q", "2027-04-30", (2.6, 2.9, 3.2)),
         _item("0y", "2027-01-31", (9.0, 9.5, 10.0)), _item("+1y", "2028-01-31", (10.0, 16.0, 20.0), before=9.5)]
INFO = {"currentPrice": 160.0, "currency": "USD", "forwardEps": 16.0}


def _serve(trend=TREND, info=INFO, as_of_date=TODAY):
    """Runs yfinance's own parsing, so a change in its tables or its cache shows here."""
    answer = {"quoteSummary": {"result": [{"earningsTrend": {"trend": trend, "defaultMethodology": "nongaap"}}]}}
    with mock.patch.object(date_window, "get_current_date", return_value=TODAY), \
         mock.patch("yfinance.scrapers.analysis.Analysis._fetch", return_value=answer), \
         mock.patch("yfinance.Ticker.info", new_callable=mock.PropertyMock, return_value=info):
        return estimates.get_analyst_estimates("NVDA", as_of_date)


def test_each_period_carries_its_end_range_count_and_growth():
    out = _serve()
    assert "| Next fiscal year, ends 2028-01-31 | 10.00 | 16.00 | 20.00 | 40 | 9.50 | +68.4% |" in out
    assert "EPS estimates (USD, normalized)" in out
    assert "| 300.00B | 400.00B | 500.00B | 41 | 200.00B | +100.0% |" in out


def test_revisions_show_the_move_over_90_days():
    assert "| 12.80 | 16.00 | 16.00 | 16.00 | 16.00 | +25.0% | 5 | 1 |" in _serve()


def test_forward_pe_is_tied_to_its_year_and_given_on_the_low_estimate():
    out = _serve()
    assert "Next fiscal year, ends 2028-01-31: 10.0x on the average, 16.0x on the low estimate, 8.0x" in out
    assert "forward EPS of 16.00, the base of its forward P/E, is the average for: Next fiscal year" in out
    assert "its period is not known" in _serve(info={**INFO, "forwardEps": 12.0})


def test_no_multiple_across_currencies():
    assert "x on the average" not in _serve(info={**INFO, "currency": "TWD"})


def test_a_missing_figure_is_not_a_number():
    item = _item("+1y", "2028-01-31", (1.0, 2.0, 3.0), before=-1.0)
    item["earningsEstimate"]["low"] = {}
    item["epsRevisions"] = {}
    out = _serve([item])
    assert "| n/a | 2.00 | 3.00 | 40 | -1.00 | n/a |" in out and "| nan" not in out


def test_a_past_run_is_withheld_without_a_request():
    with mock.patch.object(estimates.yf, "Ticker") as ticker:
        out = _serve(as_of_date="2026-12-30")
    assert "withheld" in out and not ticker.called


def test_no_estimates_is_no_data(monkeypatch):
    monkeypatch.setattr(common, "vendor_reachable", lambda url: True)
    with pytest.raises(NoMarketDataError):
        _serve([])


def test_an_outage_does_not_end_the_run(monkeypatch):
    def broken(*args):
        raise RuntimeError("boom")
    monkeypatch.setitem(router.VENDOR_METHODS["get_analyst_estimates"], "yfinance", broken)
    assert "UNAVAILABLE" in router.route_to_vendor("get_analyst_estimates", "NVDA", TODAY)


GUIDANCE = {"revenue_low": 127.4, "revenue_high": 132.6, "gross_margin_low": 71.0, "gross_margin_high": 72.0,
            "operating_expenses_low": 11.0, "operating_expenses_high": 11.0, "guided_weeks": 14,
            "latest_operating_income": 77.52, "latest_weeks": 13}


def test_guided_profit_per_week_at_each_end():
    low, middle, high, *_ = tools.compute_guided_profit.invoke(GUIDANCE).splitlines()
    assert "= 79.45" in low and "-4.8% per week" in low
    assert "= 81.95" in middle and "+5.7% as stated, -1.8% per week" in middle
    assert "= 84.47" in high and "+1.2% per week" in high


@pytest.mark.parametrize("change, reason", [
    ({"gross_margin_low": 0.71, "gross_margin_high": 0.72}, "in percent"),
    ({"revenue_low": 140}, "above its high end"),
    ({"latest_weeks": 0}, "above zero"),
    ({"latest_operating_income": -5}, "No growth is given"),
])
def test_guided_profit_refuses_what_it_cannot_compute(change, reason):
    assert reason in tools.compute_guided_profit.invoke({**GUIDANCE, **change})


def test_the_fundamentals_analyst_is_offered_both():
    assert {"get_analyst_estimates", "compute_guided_profit"} <= {t.name for t in fundamentals_analyst.TOOLS}
