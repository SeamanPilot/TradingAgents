"""Scoring logged ratings against later prices, with no model call."""

from __future__ import annotations

import pytest
from typer.testing import CliRunner

import tradingagents.scoring as scoring
from tradingagents.memory import TradingMemoryLog

CONFIG = {"benchmark_map": {"": "SPY"}}


def _log(tmp_path, *ratings):
    path = tmp_path / "trading_memory.md"
    log = TradingMemoryLog({"memory_log_path": str(path)})
    for date, ticker, rating in ratings:
        log.store_decision(ticker, date, f"Rating: {rating}", rating=rating)
    return path


@pytest.fixture
def prices(monkeypatch):
    """Returns by ticker; a window past ``traded`` days has not closed yet."""
    table = {"returns": {}, "traded": 20, "calls": []}

    def fetch(ticker, date, days, benchmark):
        table["calls"].append((ticker, days, benchmark))
        if ticker not in table["returns"]:
            raise RuntimeError("no price data")
        if days > table["traded"]:
            return None, None, None, None
        ret = table["returns"][ticker]
        return ret, ret - 0.01, days, date

    monkeypatch.setattr(scoring, "fetch_returns", fetch)
    return table


@pytest.mark.unit
def test_a_stock_is_compared_with_the_others_of_its_date(tmp_path, prices):
    prices["returns"] = {"A": 0.10, "B": 0.02, "C": 0.04, "D": 0.50}
    path = _log(tmp_path, ("2026-08-03", "A", "Buy"), ("2026-08-03", "B", "Hold"),
                ("2026-08-03", "C", "Sell"), ("2026-08-31", "D", "Buy"))
    before = path.read_bytes()
    result = scoring.score_log(path, CONFIG, [20])
    by_ticker = {s.ticker: s for s in result.scored}
    assert by_ticker["A"].vs_peers == pytest.approx(0.07)
    assert by_ticker["A"].vs_benchmark == pytest.approx(0.09)
    assert by_ticker["D"].vs_peers is None
    assert path.read_bytes() == before


@pytest.mark.unit
def test_a_window_that_has_not_traded_is_left_out(tmp_path, prices):
    prices["returns"] = {"A": 0.1}
    result = scoring.score_log(_log(tmp_path, ("2026-08-03", "A", "Buy")), CONFIG, [60, 5, 20])
    assert [s.days for s in result.scored] == [5, 20]
    assert "After 60 trading days: 0 of 1 scored" in result.render()


@pytest.mark.unit
def test_a_ticker_without_prices_does_not_stop_the_rest(tmp_path, prices):
    prices["returns"] = {"B": 0.1}
    result = scoring.score_log(
        _log(tmp_path, ("2026-08-03", "A", "Buy"), ("2026-08-03", "B", "Buy")), CONFIG)
    assert result.failures == [("A", "2026-08-03", "no price data")]
    assert {s.ticker for s in result.scored} == {"B"}


@pytest.mark.unit
def test_gap_and_its_margin(tmp_path, prices):
    prices["returns"] = {"A": 0.10, "B": 0.06, "C": 0.02, "D": -0.02}
    result = scoring.score_log(
        _log(tmp_path, *[("2026-08-03", t, r) for t, r in
                         zip("ABCD", ("Buy", "Overweight", "Hold", "Sell"), strict=True)]), CONFIG, [20])
    size, margin = result.gap(20)
    # Each vs_peers is 4/3 of the distance from the mean of the four.
    assert size == pytest.approx(0.08 * 4 / 3)
    assert margin == pytest.approx(2 * 0.04 * 4 / 3 / 2 ** 0.5)
    assert "Too few ratings" in result.render()


@pytest.mark.unit
def test_one_sided_ratings_are_called_out(tmp_path, prices):
    ratings = [("2026-08-03", f"T{i}", "Overweight") for i in range(9)]
    mixed = [("2026-08-03", f"U{i}", "Hold") for i in range(2)]
    one = scoring.score_log(_log(tmp_path, *ratings, mixed[0]), CONFIG)
    assert "Nearly all ratings are on one side" in one.render()
    two = scoring.score_log(_log(tmp_path, *mixed), CONFIG)
    assert "one side" not in two.render()


@pytest.mark.unit
def test_command_scores_a_named_run_and_writes_the_csv(tmp_path, prices, monkeypatch):
    import cli.main as main

    prices["returns"] = {"A": 0.10, "B": 0.02}
    run = tmp_path / "backtest" / "live-test"
    run.mkdir(parents=True)
    _log(run, ("2026-08-03", "A", "Buy"), ("2026-08-03", "B", "Hold"))
    monkeypatch.setitem(main.DEFAULT_CONFIG, "results_dir", str(tmp_path))
    out = tmp_path / "scores.csv"
    done = CliRunner().invoke(main.app, ["score", "--run-id", "live-test", "--csv", str(out)])
    assert done.exit_code == 0, done.output
    assert "2 ratings: 1 high" in done.output
    assert "2026-08-03,A,Buy,20,0.1000,0.0900,0.0800" in out.read_text()

    missing = CliRunner().invoke(main.app, ["score", "--run-id", "other"])
    assert missing.exit_code == 1 and "no memory log" in missing.output
    assert CliRunner().invoke(main.app, ["score", "--run-id", "live-test", "--days", "x"]).exit_code == 1
