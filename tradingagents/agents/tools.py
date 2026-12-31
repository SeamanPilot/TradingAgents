"""The data tools the analysts call.

Each dated tool takes the run's ``trade_date`` from graph state (``InjectedState``)
and never serves data past it, whatever date the model asks for.
"""

from typing import Annotated, Literal

from langchain_core.tools import tool
from langgraph.prebuilt import InjectedState

from tradingagents.dataflows.date_window import as_of, as_of_window
from tradingagents.dataflows.errors import NoMarketDataError, VendorUnavailableError
from tradingagents.dataflows.router import no_data_available, route_to_vendor, vendor_unavailable
from tradingagents.dataflows.vendors.yahoo.snapshot import build_verified_market_snapshot


@tool
def get_stock_data(
    symbol: Annotated[str, InjectedState("company_of_interest")],
    start_date: Annotated[str, "Start date in yyyy-mm-dd format"],
    end_date: Annotated[str, "End date in yyyy-mm-dd format"],
    trade_date: Annotated[str, InjectedState("trade_date")] = "",
) -> str:
    """
    Retrieve stock price data (OHLCV) for the instrument under analysis.
    Uses the configured core_stock_apis vendor.
    Args:
        start_date (str): Start date in yyyy-mm-dd format
        end_date (str): End date in yyyy-mm-dd format
    Returns:
        str: A formatted dataframe containing the price data for the instrument over the date range.
    """
    try:
        start_date, end_date = as_of_window(start_date, end_date, trade_date)
    except ValueError as e:
        return str(e)
    return route_to_vendor("get_stock_data", symbol, start_date, end_date)


@tool
def get_indicators(
    symbol: Annotated[str, InjectedState("company_of_interest")],
    indicator: Annotated[str, "technical indicator to get the analysis and report of"],
    curr_date: Annotated[str, "The current trading date you are trading on, YYYY-mm-dd"],
    look_back_days: Annotated[int, "how many days to look back"] = 30,
    trade_date: Annotated[str, InjectedState("trade_date")] = "",
) -> str:
    """
    Retrieve a single technical indicator for the instrument under analysis.
    Uses the configured technical_indicators vendor.
    Args:
        indicator (str): A single technical indicator name, e.g. 'rsi', 'macd'. Call this tool once per indicator.
        curr_date (str): The current trading date you are trading on, YYYY-mm-dd
        look_back_days (int): How many days to look back, default is 30
    Returns:
        str: A formatted dataframe containing the technical indicators for the instrument and indicator.
    """
    # LLMs sometimes pass multiple indicators as a comma-separated string;
    # split and process each individually.
    curr_date = as_of(curr_date, trade_date)
    indicators = [i.strip().lower() for i in indicator.split(",") if i.strip()]
    results = []
    for ind in indicators:
        try:
            results.append(route_to_vendor("get_indicators", symbol, ind, curr_date, look_back_days))
        except ValueError as e:
            results.append(str(e))
    return "\n\n".join(results)


@tool
def get_verified_market_snapshot(
    symbol: Annotated[str, InjectedState("company_of_interest")],
    curr_date: Annotated[str, "the current trading date, YYYY-mm-dd"],
    look_back_days: Annotated[
        int, "number of recent trading rows to include for sanity-checking"
    ] = 30,
    trade_date: Annotated[str, InjectedState("trade_date")] = "",
) -> str:
    """Deterministic verification snapshot for exact market-data claims.

    Returns the latest OHLCV row on or before curr_date, common technical
    indicators, and recent closes. Call this before making exact claims about
    price levels, Bollinger bands, RSI, MACD, moving averages, support /
    resistance, or historical comparisons, and treat it as the source of truth.
    """
    # An exception out of a tool would end the run.
    try:
        return build_verified_market_snapshot(symbol, as_of(curr_date, trade_date), look_back_days)
    except VendorUnavailableError as exc:
        return vendor_unavailable("get_verified_market_snapshot", exc)
    except NoMarketDataError as exc:
        return no_data_available(exc)


@tool
def get_fundamentals(
    ticker: Annotated[str, InjectedState("company_of_interest")],
    curr_date: Annotated[str, "current date you are trading at, yyyy-mm-dd"],
    trade_date: Annotated[str, InjectedState("trade_date")] = "",
) -> str:
    """
    Retrieve comprehensive fundamental data for the instrument under analysis.
    Uses the configured fundamental_data vendor.
    Args:
        curr_date (str): Current date you are trading at, yyyy-mm-dd
    Returns:
        str: A formatted report containing comprehensive fundamental data
    """
    return route_to_vendor("get_fundamentals", ticker, as_of(curr_date, trade_date))


@tool
def get_balance_sheet(
    ticker: Annotated[str, InjectedState("company_of_interest")],
    freq: Annotated[Literal["annual", "quarterly"], "reporting frequency"] = "quarterly",
    curr_date: Annotated[str, "current date you are trading at, yyyy-mm-dd"] = None,
    trade_date: Annotated[str, InjectedState("trade_date")] = "",
) -> str:
    """
    Retrieve balance sheet data for the instrument under analysis.
    Uses the configured fundamental_data vendor.
    Args:
        freq (str): Reporting frequency: annual/quarterly (default quarterly)
        curr_date (str): Current date you are trading at, yyyy-mm-dd
    Returns:
        str: A formatted report containing balance sheet data
    """
    return route_to_vendor("get_balance_sheet", ticker, freq, as_of(curr_date, trade_date))


@tool
def get_cashflow(
    ticker: Annotated[str, InjectedState("company_of_interest")],
    freq: Annotated[Literal["annual", "quarterly"], "reporting frequency"] = "quarterly",
    curr_date: Annotated[str, "current date you are trading at, yyyy-mm-dd"] = None,
    trade_date: Annotated[str, InjectedState("trade_date")] = "",
) -> str:
    """
    Retrieve cash flow statement data for the instrument under analysis.
    Uses the configured fundamental_data vendor.
    Args:
        freq (str): Reporting frequency: annual/quarterly (default quarterly)
        curr_date (str): Current date you are trading at, yyyy-mm-dd
    Returns:
        str: A formatted report containing cash flow statement data
    """
    return route_to_vendor("get_cashflow", ticker, freq, as_of(curr_date, trade_date))


@tool
def get_income_statement(
    ticker: Annotated[str, InjectedState("company_of_interest")],
    freq: Annotated[Literal["annual", "quarterly"], "reporting frequency"] = "quarterly",
    curr_date: Annotated[str, "current date you are trading at, yyyy-mm-dd"] = None,
    trade_date: Annotated[str, InjectedState("trade_date")] = "",
) -> str:
    """
    Retrieve income statement data for the instrument under analysis.
    Uses the configured fundamental_data vendor.
    Args:
        freq (str): Reporting frequency: annual/quarterly (default quarterly)
        curr_date (str): Current date you are trading at, yyyy-mm-dd
    Returns:
        str: A formatted report containing income statement data
    """
    return route_to_vendor("get_income_statement", ticker, freq, as_of(curr_date, trade_date))


@tool
def get_earnings_release(
    ticker: Annotated[str, InjectedState("company_of_interest")],
    trade_date: Annotated[str, InjectedState("trade_date")] = "",
) -> str:
    """
    Retrieve the company's latest earnings release as of the analysis date: its
    reported results, its own guidance for the next period where it gives any,
    and the dates of its recent releases. US filers only.
    Uses the configured earnings_releases vendor.
    Returns:
        str: The text of the release, headed by its filing date and source
    """
    return route_to_vendor("get_earnings_release", ticker, trade_date or None)


@tool
def get_periodic_report(
    ticker: Annotated[str, InjectedState("company_of_interest")],
    trade_date: Annotated[str, InjectedState("trade_date")] = "",
) -> str:
    """
    Retrieve the legal, risk factor and internal controls sections of the
    company's latest 10-Q or 10-K as of the analysis date. US filers only.
    Uses the configured periodic_reports vendor.
    Returns:
        str: The sections, headed by the report's filing date and source
    """
    return route_to_vendor("get_periodic_report", ticker, trade_date or None)


@tool
def compare_period_growth(
    earlier_value: Annotated[float, "The earlier period's figure, e.g. reported revenue"],
    earlier_weeks: Annotated[float, "Weeks in the earlier period, usually 13 for a quarter"],
    later_value: Annotated[float, "The later period's figure in the same unit, e.g. guided revenue"],
    later_weeks: Annotated[float, "Weeks in the later period, 14 for a quarter with an extra week"],
) -> str:
    """
    Compute growth between two periods of different length, as stated and per
    week. A longer period inflates growth as stated. For revenue, expenses and
    other flows; not for margins or balances.
    Returns:
        str: Growth as stated and growth per week
    """
    if min(earlier_value, earlier_weeks, later_weeks) <= 0:
        return "Growth cannot be computed: the earlier figure and both lengths must be above zero."
    stated = later_value / earlier_value - 1
    weekly = (later_value / later_weeks) / (earlier_value / earlier_weeks) - 1
    return (f"Growth as stated: {stated:+.1%} ({earlier_value:g} over {earlier_weeks:g} weeks to "
            f"{later_value:g} over {later_weeks:g} weeks). Growth per week: {weekly:+.1%}.")


@tool
def get_analyst_estimates(
    ticker: Annotated[str, InjectedState("company_of_interest")],
    trade_date: Annotated[str, InjectedState("trade_date")] = "",
) -> str:
    """
    Retrieve analysts' EPS and revenue estimates for the current and next quarter
    and fiscal year: range, number of analysts, revisions over 90 days, and the
    P/E on each year's estimates. Withheld when the analysis date is in the past.
    Uses the configured analyst_estimates vendor.
    Returns:
        str: The estimates as tables, with the period each covers
    """
    return route_to_vendor("get_analyst_estimates", ticker, trade_date or None)


@tool
def compute_guided_profit(
    revenue_low: Annotated[float, "Low end of guided revenue"],
    revenue_high: Annotated[float, "High end of guided revenue, same unit"],
    gross_margin_low: Annotated[float, "Low end of guided gross margin in percent, e.g. 71.0"],
    gross_margin_high: Annotated[float, "High end of guided gross margin in percent, e.g. 72.0"],
    operating_expenses_low: Annotated[float, "Low end of guided operating expenses, same unit as revenue"],
    operating_expenses_high: Annotated[float, "High end; repeat the low end if one figure is guided"],
    guided_weeks: Annotated[float, "Weeks in the guided quarter, 13 or 14"],
    latest_operating_income: Annotated[float, "Latest quarter's reported operating income, same unit and basis (GAAP or non-GAAP)"],
    latest_weeks: Annotated[float, "Weeks in the latest quarter, usually 13"],
) -> str:
    """
    Compute the operating profit a company's own guidance implies (revenue times
    gross margin, less operating expenses) and compare it per week with the
    latest quarter. Only for a company that guides all three; never estimate one.
    Returns:
        str: Implied operating profit at the low end, midpoint and high end
    """
    if min(revenue_low, guided_weeks, latest_weeks) <= 0:
        return "Guided profit cannot be computed: revenue and both lengths must be above zero."
    if (revenue_low > revenue_high or gross_margin_low > gross_margin_high
            or operating_expenses_low > operating_expenses_high):
        return "Guided profit cannot be computed: a low end is above its high end."
    if 0 < gross_margin_high <= 1:
        return "Guided profit cannot be computed: give gross margin in percent, such as 71.5, not 0.715."
    cases = (
        ("Low end", revenue_low, gross_margin_low, operating_expenses_high),
        ("Midpoint", (revenue_low + revenue_high) / 2, (gross_margin_low + gross_margin_high) / 2,
         (operating_expenses_low + operating_expenses_high) / 2),
        ("High end", revenue_high, gross_margin_high, operating_expenses_low),
    )
    lines = []
    for name, revenue, margin, expenses in cases:
        profit = revenue * margin / 100 - expenses
        line = f"{name}: {revenue:g} x {margin:g}% - {expenses:g} = {profit:.2f}, {profit / revenue:.1%} of revenue"
        if latest_operating_income > 0:
            weekly = (profit / guided_weeks) / (latest_operating_income / latest_weeks) - 1
            line += (f"; against the latest quarter {profit / latest_operating_income - 1:+.1%} as stated, "
                     f"{weekly:+.1%} per week")
        lines.append(line + ".")
    if latest_operating_income <= 0:
        lines.append("No growth is given: the latest quarter had no operating profit.")
    lines.append("Low and high ends assume every guided figure lands at its worst or best together. "
                 "Before interest, other income and tax. An implication of guidance, not guidance itself.")
    return "\n".join(lines)


@tool
def get_company_filings(
    ticker: Annotated[str, InjectedState("company_of_interest")],
    trade_date: Annotated[str, InjectedState("trade_date")] = "",
) -> str:
    """
    Retrieve the events the company reported to SEC in the 90 days up to the
    analysis date: executive changes, mergers, large agreements, impairments,
    restatements and the like. US filers only.
    Uses the configured company_filings vendor.
    Returns:
        str: The event reports, oldest first, each headed by its filing date
    """
    return route_to_vendor("get_company_filings", ticker, trade_date or None)


@tool
def get_news(
    ticker: Annotated[str, InjectedState("company_of_interest")],
    start_date: Annotated[str, "Start date in yyyy-mm-dd format"],
    end_date: Annotated[str, "End date in yyyy-mm-dd format"],
    trade_date: Annotated[str, InjectedState("trade_date")] = "",
) -> str:
    """
    Retrieve news data for the instrument under analysis.
    Uses the configured news_data vendor.
    Args:
        start_date (str): Start date in yyyy-mm-dd format
        end_date (str): End date in yyyy-mm-dd format
    Returns:
        str: A formatted string containing news data
    """
    try:
        start_date, end_date = as_of_window(start_date, end_date, trade_date)
    except ValueError as e:
        return str(e)
    return route_to_vendor("get_news", ticker, start_date, end_date)


@tool
def get_global_news(
    curr_date: Annotated[str, "Current date in yyyy-mm-dd format"],
    look_back_days: Annotated[int | None, "Days to look back; omit to use the configured default"] = None,
    limit: Annotated[int | None, "Max articles to return; omit to use the configured default"] = None,
    trade_date: Annotated[str, InjectedState("trade_date")] = "",
) -> str:
    """
    Retrieve global news data.
    Uses the configured news_data vendor. Defaults for look_back_days and
    limit come from DEFAULT_CONFIG (global_news_lookback_days,
    global_news_article_limit); pass explicit values to override.

    Args:
        curr_date (str): Current date in yyyy-mm-dd format
        look_back_days (int): Number of days to look back; omit to inherit config
        limit (int): Maximum number of articles to return; omit to inherit config

    Returns:
        str: A formatted string containing global news data
    """
    return route_to_vendor("get_global_news", as_of(curr_date, trade_date), look_back_days, limit)


@tool
def get_insider_transactions(
    ticker: Annotated[str, InjectedState("company_of_interest")],
    trade_date: Annotated[str, InjectedState("trade_date")] = "",
) -> str:
    """
    Retrieve insider transaction information about a company.
    Uses the configured news_data vendor.
    Returns:
        str: A report of insider transaction data
    """
    return route_to_vendor("get_insider_transactions", ticker, trade_date or None)


@tool
def get_macro_indicators(
    indicator: Annotated[
        str,
        "Macro indicator: a friendly alias such as 'cpi', 'core_pce', "
        "'unemployment', 'fed_funds_rate', '10y_treasury', 'yield_curve', "
        "'real_gdp', 'vix', euro-area aliases such as 'ecb_deposit_rate', "
        "'euro_hicp', 'euro_core_hicp', 'euro_real_gdp', 'germany_10y', "
        "'france_10y', 'eur_usd', or a raw FRED series ID such as 'CPIAUCSL'.",
    ],
    curr_date: Annotated[str, "Current date in yyyy-mm-dd format; the end of the window"],
    look_back_days: Annotated[
        int | None, "Trailing window length in days; omit for a 1-year window"
    ] = None,
    trade_date: Annotated[str, InjectedState("trade_date")] = "",
) -> str:
    """
    Retrieve a macroeconomic indicator time series from FRED (Federal Reserve
    Economic Data): policy rates, Treasury yields, inflation, labor, and growth,
    for the US and, through FRED's mirrored series, the euro area.
    Returns the series title, units, frequency, the latest value, the change
    over the window, and a recent observation table. Uses the configured
    macro_data vendor.

    Args:
        indicator (str): Friendly alias or raw FRED series ID
        curr_date (str): Current date in yyyy-mm-dd format
        look_back_days (int): Trailing window length; omit for a 1-year window

    Returns:
        str: A formatted markdown report of the macro series
    """
    return route_to_vendor("get_macro_indicators", indicator, as_of(curr_date, trade_date), look_back_days)


@tool
def get_prediction_markets(
    topic: Annotated[
        str,
        "Event topic/keyword, e.g. 'Fed rate cut', 'recession 2026', "
        "'US election', or a sector/company event.",
    ],
    limit: Annotated[int | None, "Max markets to return; omit for a default of 6"] = None,
    trade_date: Annotated[str, InjectedState("trade_date")] = "",
) -> str:
    """
    Retrieve live, market-implied probabilities for forward-looking events from
    prediction markets (Polymarket): Fed decisions, recession, elections,
    geopolitics, crypto. Returns the most-traded open markets matching the
    topic, each with its implied probability, traded volume, resolution date,
    and recent move. Uses the configured prediction_markets vendor.

    Args:
        topic (str): Event keyword(s) to search
        limit (int): Max markets to return; omit for a default of 6

    Returns:
        str: A formatted markdown report of matching prediction markets
    """
    return route_to_vendor("get_prediction_markets", topic, limit, trade_date or None)
