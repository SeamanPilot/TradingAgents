"""Events reported to SEC in the 90 days before the run date reach the News Analyst."""

from __future__ import annotations

import pytest

from tradingagents.agents.analysts import news_analyst
from tradingagents.dataflows import router
from tradingagents.dataflows.errors import VendorUnavailableError
from tradingagents.dataflows.vendors import sec_edgar, sec_filings

TICKERS = {"0": {"cik_str": 1045810, "ticker": "NVDA", "title": "NVIDIA CORP"}}
COLUMNS = ("form", "filingDate", "reportDate", "items", "accessionNumber", "primaryDocument")


def _row(form, filed, items="", number=0, event=""):
    return (form, filed, event, items, f"0001045810-26-{number:06d}", f"d{number}.htm")


def _table(rows):
    return {name: [row[i] for row in rows] for i, name in enumerate(COLUMNS)}


ROWS = [
    _row("8-K", "2026-11-23", "5.02,9.01", 4, "2026-11-22"),
    _row("10-Q", "2026-11-17", "", 3),
    _row("8-K", "2026-11-17", "2.02,9.01", 2),
    _row("4", "2026-11-13", "", 9),
    _row("8-K", "2026-11-12", "5.02,9.01", 1, "2026-11-11"),
    _row("8-K", "2026-08-01", "1.01", 8),             # before the window
]


def _page(text):
    return (f"<html><body><div style='display:none'><ix:header><ix:hidden>0001045810 false</ix:hidden></ix:header></div>"
            f"<p>FORM 8-K</p><p>Cover page</p><p>Item&nbsp;5.02 Departure of Officers.</p><p>{text}</p>"
            f"<p>Item 9.01 Exhibits.</p><p>104 Cover Page</p><p>SIGNATURE</p></body></html>")


INDEX = ("<table><tr><td>2</td><td>PR</td><td><a href='/Archives/edgar/data/1045810/x/pr.htm'>pr.htm</a>"
         "</td><td>EX-99.1</td></tr></table>")


@pytest.fixture
def edgar(monkeypatch, tmp_path):
    """EDGAR offline; returns the filing rows and pages, to edit."""
    monkeypatch.setattr(sec_edgar, "get_config", lambda: {"data_cache_dir": str(tmp_path)})
    site = {"rows": list(ROWS), "older": [], "cache": tmp_path, "fetched": [], "pages": {
        "d1.htm": _page("The chief executive resigned."),
        "d4.htm": _page("The board reinstated the chief executive."),
        "-index.htm": INDEX, "pr.htm": "<p>Press release text.</p>"}}

    def fetch_json(url):
        if "company_tickers" in url:
            return TICKERS
        if "submissions-001" in url:
            return _table(site["older"])
        return {"filings": {"recent": _table(site["rows"]), "files": [
            {"name": "CIK0001045810-submissions-001.json", "filingFrom": "2020-01-01", "filingTo": "2025-12-31"}]}}

    def fetch_text(url):
        site["fetched"].append(url)
        for end, text in site["pages"].items():
            if url.endswith(end):
                return text
        raise VendorUnavailableError("404")

    monkeypatch.setattr(sec_edgar, "_fetch_json", fetch_json)
    monkeypatch.setattr(sec_edgar, "_fetch_text", fetch_text)
    return site


@pytest.mark.unit
def test_events_are_served_in_order_with_their_text(edgar):
    out = sec_filings.get_company_filings("NVDA", "2026-12-30")

    assert out.index("resigned") < out.index("Results of operations") < out.index("reinstated")
    assert "Filed 2026-11-23 (8-K, event dated 2026-11-22): 5.02 Directors or officers" in out
    assert "Press release text." in out
    assert "A later one can reverse an earlier one" in out
    assert "not read: 10-Q (2026-11-17)" in out
    for noise in ("Cover page", "104 Cover", "SIGNATURE", "false", "2026-08-01", "2026-11-13"):
        assert noise not in out
    assert not [u for u in edgar["fetched"] if u.endswith("d2.htm")]     # results have their own tool


@pytest.mark.unit
def test_a_past_run_sees_only_what_was_on_file(edgar):
    out = sec_filings.get_company_filings("NVDA", "2026-11-22")
    assert "resigned" in out and "reinstated" not in out and "2026-11-23" not in out


@pytest.mark.unit
def test_a_run_far_back_reads_the_older_list(edgar):
    edgar["older"] = [_row("8-K", "2025-03-01", "5.02", 1)]
    assert "Filed 2025-03-01" in sec_filings.get_company_filings("NVDA", "2025-04-01")


@pytest.mark.unit
def test_routine_filings_do_not_crowd_out_a_major_event(edgar):
    edgar["rows"] = [_row("8-K", "2026-12-20", "8.01", n) for n in range(100, 160)] + [ROWS[4]]
    out = sec_filings.get_company_filings("NVDA", "2026-12-30")
    assert "The chief executive resigned." in out
    assert out.count("## Filed") == sec_filings._MAX_LISTED
    assert "21 older, lower-priority filings are not listed." in out


@pytest.mark.unit
def test_an_unreadable_filing_is_named_and_the_rest_are_served(edgar):
    del edgar["pages"]["d4.htm"]
    out = sec_filings.get_company_filings("NVDA", "2026-12-30")
    assert "resigned" in out and "Filed 2026-11-23" in out and "could not be read" in out


@pytest.mark.unit
def test_a_late_filing_notice_is_read_with_whether_the_report_came(edgar):
    edgar["rows"].insert(0, _row("NT 10-Q", "2026-12-04", "", 5))
    edgar["pages"]["d5.htm"] = "<p>FORM 12b-25</p><p>PART III \u2014 NARRATIVE</p><p>The review needs more time.</p>"
    out = sec_filings.get_company_filings("NVDA", "2026-12-30")
    assert "Filed 2026-12-04 (NT 10-Q): Notice that a periodic report is late\nPART III" in out
    assert "The review needs more time." in out and "12b-25" not in out
    assert "[No 10-Q filed since, as of the analysis date.]" in out

    edgar["rows"].insert(0, _row("10-Q", "2026-12-09", "", 6))
    # A 10-Q filed the same hour is served only once the cached list is stale.
    for cached in edgar["cache"].glob("sec_edgar/submissions-*"):
        cached.unlink()
    assert "filed on 2026-12-09. It is no longer pending." in sec_filings.get_company_filings("NVDA", "2026-12-30")
    assert "[No 10-Q filed since" in sec_filings.get_company_filings("NVDA", "2026-12-08")


@pytest.mark.unit
def test_long_texts_are_cut(edgar):
    edgar["pages"]["d1.htm"] = _page("A sentence. " * 2000)
    edgar["pages"]["pr.htm"] = "<p>" + "Another one. " * 2000 + "</p>"
    out = sec_filings.get_company_filings("NVDA", "2026-11-12")
    assert out.count("[cut here]") == 2
    assert len(out) < sec_filings._MAX_BODY_CHARS + sec_filings._MAX_EXHIBIT_CHARS + 1000


@pytest.mark.unit
@pytest.mark.parametrize("ticker, as_of_date, notice", [
    ("0700.HK", "2026-12-30", "does not mean there were none"),
    ("NVDA", "2019-06-01", "No 8-K event report in this period"),
])
def test_nothing_found_is_said_plainly(edgar, ticker, as_of_date, notice):
    assert notice in sec_filings.get_company_filings(ticker, as_of_date)


@pytest.mark.unit
def test_an_outage_is_a_notice_not_the_end_of_the_run(edgar, monkeypatch):
    def down(url):
        raise VendorUnavailableError("down")
    monkeypatch.setattr(sec_edgar, "_fetch_json", down)
    assert "UNAVAILABLE" in router.route_to_vendor("get_company_filings", "NVDA", "2026-12-30")


@pytest.mark.unit
def test_the_news_analyst_is_offered_the_filings():
    assert "get_company_filings" in [tool.name for tool in news_analyst.TOOLS]
