"""The latest earnings release, as filed by the run date, reaches the Fundamentals Analyst."""

from __future__ import annotations

import pytest

from tradingagents.agents.analysts import fundamentals_analyst
from tradingagents.dataflows import router
from tradingagents.dataflows.errors import VendorUnavailableError
from tradingagents.dataflows.vendors import sec_earnings, sec_edgar

TICKERS = {"0": {"cik_str": 1045810, "ticker": "NVDA", "title": "NVIDIA CORP"}}


def _table(*rows):
    form, filed, items, accession = zip(*rows, strict=True) if rows else ((), (), (), ())
    return {"form": list(form), "filingDate": list(filed), "items": list(items),
            "accessionNumber": list(accession), "primaryDocument": ["main.htm"] * len(rows)}


NOVEMBER = ("8-K", "2026-11-17", "2.02,9.01", "0001045810-26-000088")
AUGUST = ("8-K", "2026-08-26", "2.02,9.01", "0001045810-26-000070")
SUBMISSIONS = {"filings": {
    "recent": _table(
        ("8-K", "2026-12-10", "5.02", "0001045810-26-000095"),      # not results, but later
        ("4", "2026-12-01", "", "0001045810-26-000091"),
        NOVEMBER,
        ("10-Q", "2026-11-17", "", "0001045810-26-000089"),
        AUGUST,
    ),
    "files": [{"name": "CIK0001045810-submissions-001.json",
               "filingFrom": "2020-01-01", "filingTo": "2025-12-31"}],
}}
OLDER = _table(("8-K", "2025-02-26", "2.02,9.01", "0001045810-25-000021"))

INDEX = """<table><tr><th>Seq</th><th>Description</th><th>Document</th><th>Type</th></tr>
<tr><td>1</td><td>8-K</td><td><a href="/ix?doc=/Archives/edgar/data/1045810/{a}/nvda.htm">nvda.htm</a></td><td>8-K</td></tr>
<tr><td>2</td><td>CFO</td><td><a href="/Archives/edgar/data/1045810/{a}/cfo.htm">cfo.htm</a></td><td>EX-99.2</td></tr>
<tr><td>3</td><td>PR</td><td><a href="/Archives/edgar/data/1045810/{a}/pr.htm">pr.htm</a></td><td>EX-99.1</td></tr>
</table>"""
RELEASE = """<html><head><style>p {color: red}</style></head><body>
<p>Outlook for the <b>fourth</b> quarter:</p>
<ul><li>Revenue is expected to be $130.0&nbsp;billion, plus or minus 3%.</li></ul>
<table><tr><td>Gross margin</td><td></td><td><div>74.8</div></td><td>%</td></tr>
<tr><td>Free cash flow</td><td>$</td><td>43,777</td></tr></table></body></html>"""


@pytest.fixture
def edgar(monkeypatch, tmp_path):
    """EDGAR offline; returns the pages by the end of their address, to edit."""
    monkeypatch.setattr(sec_edgar, "get_config", lambda: {"data_cache_dir": str(tmp_path)})
    pages = {"-index.htm": INDEX, "pr.htm": RELEASE, "cfo.htm": "<p>CFO commentary</p>",
             "main.htm": "<p>Item 5.02 Officers.</p><p>The board reinstated the chief executive.</p>"}

    def fetch_json(url):
        if "company_tickers" in url:
            return TICKERS
        return OLDER if "submissions-001" in url else SUBMISSIONS

    def fetch_text(url):
        assert url.startswith("https://www.sec.gov/Archives/edgar/data/1045810/")
        page = next(text for end, text in pages.items() if url.endswith(end))
        return page.replace("{a}", url.split("/")[-2])

    monkeypatch.setattr(sec_edgar, "_fetch_json", fetch_json)
    monkeypatch.setattr(sec_edgar, "_fetch_text", fetch_text)
    return pages


@pytest.mark.unit
def test_the_release_is_served_with_its_guidance_and_dates(edgar):
    out = sec_earnings.get_earnings_release("NVDA", "2026-12-30")

    assert "Filed 2026-11-17, 43 days before" in out
    assert "True as of the filing date only" in out
    assert "/000104581026000088/pr.htm" in out                     # exhibit 99.1, not 99.2
    assert "Outlook for the fourth quarter:\nRevenue is expected to be $130.0 billion, plus or minus 3%." in out
    assert "Gross margin | 74.8%\nFree cash flow | $43,777" in out
    assert "color: red" not in out
    assert "newest first: 2026-11-17, 2026-08-26, 2025-02-26" in out


@pytest.mark.unit
@pytest.mark.parametrize("as_of_date, filed", [
    ("2026-11-17", "2026-11-17"),
    ("2026-11-16", "2026-08-26"),
    ("2025-06-01", "2025-02-26"),       # only in the older page
])
def test_a_past_run_reads_the_release_on_file_that_day(edgar, as_of_date, filed):
    out = sec_earnings.get_earnings_release("NVDA", as_of_date)
    assert f"Filed {filed}," in out
    assert not [d for d in ("2026-11-17", "2026-08-26") if d > as_of_date and d in out]


@pytest.mark.unit
@pytest.mark.parametrize("ticker, as_of_date", [("0700.HK", "2026-12-30"), ("NVDA", "2019-01-01")])
def test_no_release_says_so_without_claiming_no_guidance(edgar, ticker, as_of_date):
    out = sec_earnings.get_earnings_release(ticker, as_of_date)
    assert out.startswith(f"No earnings release for {ticker}")
    assert "does not mean the company gave none" in out


@pytest.mark.unit
def test_events_since_the_release_are_shown_before_it(edgar):
    out = sec_earnings.get_earnings_release("NVDA", "2026-12-30")
    assert out.index("these are current") < out.index("The board reinstated") < out.index("Outlook for")
    assert "reinstated" not in sec_earnings.get_earnings_release("NVDA", "2026-12-09")


@pytest.mark.unit
def test_an_unreadable_latest_release_is_not_replaced_by_an_older_one(edgar):
    edgar["-index.htm"] = "<table></table>"
    with pytest.raises(VendorUnavailableError, match="2026-11-17"):
        sec_earnings.get_earnings_release("NVDA", "2026-12-30")
    # Through the router it is a notice, not the end of the run.
    assert "UNAVAILABLE" in router.route_to_vendor("get_earnings_release", "NVDA", "2026-12-30")


@pytest.mark.unit
def test_a_long_release_keeps_later_outlook_and_cash_flow_lines(edgar):
    filler = "<p>Boilerplate sentence.</p>" * 4000
    edgar["pr.htm"] = f"<p>Results</p>{filler}<p>Free cash flow was $43.8 billion.</p>"
    out = sec_earnings.get_earnings_release("NVDA", "2026-12-30")
    assert "was cut here" in out and "Free cash flow was $43.8 billion." in out
    assert len(out) < sec_earnings._MAX_CHARS + sec_earnings._MAX_EXTRA_CHARS + 1000


@pytest.mark.unit
def test_a_fundamentals_vendor_choice_does_not_disable_the_release(edgar):
    from tradingagents.dataflows.config import set_config

    set_config({"data_vendors": {"fundamental_data": "yfinance"}})
    assert "$130.0 billion" in router.route_to_vendor("get_earnings_release", "NVDA", "2026-12-30")


@pytest.mark.unit
@pytest.mark.parametrize("body", ["caf\u00e9 \u2014".encode(), "caf\u00e9 \u2014".encode("cp1252")])
def test_a_page_decodes_whatever_charset_it_uses(monkeypatch, body):
    monkeypatch.setattr(sec_edgar, "_fetch", lambda url: type("R", (), {"content": body}))
    assert sec_edgar._fetch_text("https://www.sec.gov/x") == "caf\u00e9 \u2014"


@pytest.mark.unit
def test_the_fundamentals_analyst_is_offered_the_release():
    assert "get_earnings_release" in [tool.name for tool in fundamentals_analyst.TOOLS]
