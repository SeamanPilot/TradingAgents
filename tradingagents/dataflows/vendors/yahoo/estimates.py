"""Analyst estimates from Yahoo: what the profit in a forward P/E assumes."""

import pandas as pd
import yfinance as yf

from tradingagents.dataflows.date_window import is_historical
from tradingagents.dataflows.symbols import normalize_symbol
from tradingagents.dataflows.vendors.yahoo.common import raise_for_empty, yf_retry

_PERIODS = {"0q": "Current quarter", "+1q": "Next quarter",
            "0y": "Current fiscal year", "+1y": "Next fiscal year"}
_SCALES = ((1e12, "T"), (1e9, "B"), (1e6, "M"))


def _period_ends(ticker) -> dict:
    """The date each period ends. yfinance drops it from its tables but keeps the
    answer they came from, so this makes no request; {} if it stops doing so."""
    try:
        trend = ticker._analysis._fetch_earnings_trend().get("trend", [])
        return {item["period"]: item["endDate"] for item in trend if item.get("endDate")}
    except (AttributeError, KeyError, TypeError):
        return {}


def _fetch(canonical: str) -> dict:
    ticker = yf.Ticker(canonical)
    return {"eps": ticker.earnings_estimate, "revenue": ticker.revenue_estimate,
            "trend": ticker.eps_trend, "revisions": ticker.eps_revisions,
            "ends": _period_ends(ticker), "info": ticker.info or {}}


def _value(frame, period: str, column: str):
    """One figure, or None where Yahoo gives none."""
    if frame is None or period not in frame.index or column not in frame.columns:
        return None
    value = frame.at[period, column]
    return None if pd.isna(value) else value


def _amount(value) -> str:
    if value is None:
        return "n/a"
    for size, letter in _SCALES:
        if abs(value) >= size:
            return f"{value / size:.2f}{letter}"
    return f"{value:.2f}"


def _count(value) -> str:
    return "n/a" if value is None else f"{value:.0f}"


def _growth(value, base) -> str:
    return "n/a" if value is None or base is None or base <= 0 else f"{value / base - 1:+.1%}"


def _table(header: list[str], rows: list[list[str]]) -> str:
    lines = [header, ["---"] * len(header), *rows]
    return "\n".join(f"| {' | '.join(line)} |" for line in lines)


def _estimates(frame, periods: dict, year_ago: str) -> str:
    rows = []
    for period, label in periods.items():
        average, before = _value(frame, period, "avg"), _value(frame, period, year_ago)
        if average is None:
            continue
        rows.append([label, _amount(_value(frame, period, "low")), _amount(average),
                     _amount(_value(frame, period, "high")),
                     _count(_value(frame, period, "numberOfAnalysts")),
                     _amount(before), _growth(average, before)])
    return _table(["Period", "Low", "Average", "High", "Analysts", "Year ago", "Growth"], rows) if rows else ""


def _changes(trend, revisions, periods: dict) -> str:
    rows = []
    for period, label in periods.items():
        now, before = _value(trend, period, "current"), _value(trend, period, "90daysAgo")
        if now is None:
            continue
        rows.append([label, *(_amount(_value(trend, period, column)) for column in
                              ("90daysAgo", "60daysAgo", "30daysAgo", "7daysAgo", "current")),
                     _growth(now, before),
                     _count(_value(revisions, period, "upLast30days")),
                     _count(_value(revisions, period, "downLast30days"))])
    return (_table(["Period", "90 days ago", "60 days ago", "30 days ago", "7 days ago", "Now",
                   "Change", "Raised, 30 days", "Cut, 30 days"], rows)
            + "\n\nRaised and cut count revisions. They are not a share of the analysts, "
            "whose number is in the EPS table.") if rows else ""


def _multiples(frame, periods: dict, info: dict) -> str:
    """Price over each year's estimates, only where both are in one currency."""
    price, quote = info.get("currentPrice"), info.get("currency")
    lines = []
    for period in ("0y", "+1y"):
        average = _value(frame, period, "avg")
        if not price or not quote or average is None or average <= 0:
            continue
        if _value(frame, period, "currency") != quote:
            continue
        spread = [f"{price / eps:.1f}x on the {name} estimate" for name, eps in
                  (("low", _value(frame, period, "low")), ("high", _value(frame, period, "high")))
                  if eps is not None and eps > 0]
        lines.append(f"- {periods[period]}: {price / average:.1f}x on the average"
                     + (f", {', '.join(spread)}" if spread else ""))
    forward = info.get("forwardEps")
    if forward is not None:
        match = [label for period, label in periods.items()
                 if (average := _value(frame, period, "avg")) is not None
                 and period.endswith("y") and abs(average - forward) < 0.01]
        lines.append(f"- Yahoo's forward EPS of {forward:.2f}, the base of its forward P/E, "
                     + (f"is the average for: {match[0]}" if len(match) == 1
                        else "matches neither year's average alone; its period is not known"))
    if not lines:
        return ""
    return (f"Price used: {price} {quote}\n" if price and quote else "") + "\n".join(lines)


def get_analyst_estimates(ticker: str, as_of_date: str | None = None) -> str:
    """Analysts' EPS and revenue estimates: range, count, and how they moved.

    Yahoo serves only today's estimates, so a past run is told they are withheld.
    """
    canonical = normalize_symbol(ticker)
    title = f"# Analyst estimates for {canonical}"
    if is_historical(as_of_date):
        return (f"{title}\n# Point-in-time as of: {as_of_date}\n\n"
                f"Analyst estimates are withheld for this date. This vendor serves only today's "
                f"estimates, which include revisions made after {as_of_date}.")

    data = yf_retry(lambda: _fetch(canonical)) or {}
    periods = {period: label + (f", ends {data['ends'][period]}" if period in data.get("ends", {}) else "")
               for period, label in _PERIODS.items()}
    eps, info = data.get("eps"), data.get("info", {})
    basis = [str(v) for v in (_value(eps, "0y", "currency"), _value(eps, "0y", "methodology")) if v]
    revenue_currency = _value(data.get("revenue"), "0y", "currency")
    sections = [
        ("EPS estimates" + (f" ({', '.join(basis)})" if basis else ""), _estimates(eps, periods, "yearAgoEps")),
        ("Revenue estimates" + (f" ({revenue_currency})" if revenue_currency else ""),
         _estimates(data.get("revenue"), periods, "yearAgoRevenue")),
        ("How the average EPS estimate moved", _changes(data.get("trend"), data.get("revisions"), periods)),
    ]
    if not any(body for _, body in sections):
        raise_for_empty(ticker, canonical, "analyst estimates")
    sections.append(("Price against the EPS estimates", _multiples(eps, periods, info)))

    parts = [title, "Source: Yahoo Finance. These are analysts' forecasts, not company guidance or results."]
    parts += [f"## {heading}\n\n{body}" for heading, body in sections if body]
    return "\n\n".join(parts)
