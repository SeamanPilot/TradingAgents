"""The legal, risk and controls text of the latest 10-Q or 10-K reaches the Fundamentals Analyst."""

from __future__ import annotations

import pytest

from tradingagents.agents import tools
from tradingagents.agents.analysts import fundamentals_analyst
from tradingagents.dataflows import router
from tradingagents.dataflows.errors import VendorUnavailableError
from tradingagents.dataflows.vendors import sec_edgar, sec_reports

TICKERS = {"0": {"cik_str": 1045810, "ticker": "NVDA", "title": "NVIDIA CORP"}}

# Laid out as filers do: a contents table repeating every heading, notes inside
# Item 1, a cross-reference for the legal item, page numbers between paragraphs.
REPORT = """<html><body><div style="display:none"><ix:header>hidden</ix:header></div>
<table><tr><td>Item 1.</td><td>Financial Statements</td><td>3</td></tr>
<tr><td>Item 4.</td><td>Controls and Procedures</td><td>40</td></tr>
<tr><td>Item 1.</td><td>Legal Proceedings</td><td>41</td></tr>
<tr><td>Item 1A.</td><td>Risk Factors</td><td>41</td></tr></table>
<p>Part I. Financial Information</p><p>Item 1. Financial Statements</p>
<p>Note 11 - Commitments and Contingencies</p><p>Purchase commitments were $10 billion.</p>
<p>12.5 billion of that is due next year.</p>
<p>We received a grand jury subpoena. A loss is reasonably possible.</p>
<p>Note 12 - Shareholders' Equity</p><p>We repurchased shares.</p>
<p>Item 2. Management's Discussion</p><p>Revenue rose.</p>
<p>Item 4. Controls and Procedures</p><p>Our disclosure controls were not effective.</p><div>40</div>
<p>We are hiring a chief compliance officer.</p>
<p>Part II. Other Information</p>
<p>Item 1. Legal Proceedings</p><p>Refer to Note 11.</p>
<p>Item 1A. Risk Factors</p>{risks}
<p>Item 2. Unregistered Sales of Equity Securities</p><p>Buyback table.</p>
<p>Signatures</p></body></html>"""


@pytest.fixture
def edgar(monkeypatch, tmp_path):
    """EDGAR offline; returns the filing rows and the report page, to edit."""
    monkeypatch.setattr(sec_edgar, "get_config", lambda: {"data_cache_dir": str(tmp_path)})
    site = {"page": REPORT.replace("{risks}", "<p>Export controls may cut our sales.</p>"), "rows": [
        ("8-K", "2026-12-20"), ("10-Q", "2026-12-09"), ("10-Q", "2026-08-27"), ("10-K", "2026-02-25")]}

    def fetch_json(url):
        if "company_tickers" in url:
            return TICKERS
        rows = site["rows"]
        return {"filings": {"recent": {
            "form": [r[0] for r in rows], "filingDate": [r[1] for r in rows], "items": [""] * len(rows),
            "reportDate": ["2026-10-25"] * len(rows), "primaryDocument": ["q.htm"] * len(rows),
            "accessionNumber": [f"0001045810-26-{i:06d}" for i in range(len(rows))]}}}

    monkeypatch.setattr(sec_edgar, "_fetch_json", fetch_json)
    monkeypatch.setattr(sec_edgar, "_fetch_text", lambda url: site["page"])
    return site


def _part(out, name):
    return out.split(f"## {name}\n")[1].split("\n\n## ")[0]


@pytest.mark.unit
def test_each_section_is_found_past_the_contents_page(edgar):
    out = sec_reports.get_periodic_report("NVDA", "2026-12-30")

    assert "10-Q for the period ended 2026-10-25" in out
    assert "Filed 2026-12-09, 21 days before the analysis date. It is filed, not pending." in out
    controls = _part(out, "Controls and procedures")
    assert "not effective" in controls and "compliance officer" in controls and "\n40\n" not in controls
    note = _part(out, "Note on contingencies and litigation")
    assert "12.5 billion" in note and "reasonably possible" in note and "repurchased" not in note
    assert "Refer to Note 11." in _part(out, "Legal proceedings")
    risks = _part(out, "Risk factors")
    assert "Export controls" in risks and "Buyback" not in risks
    assert "hidden" not in out and "Revenue rose" not in out


@pytest.mark.unit
@pytest.mark.parametrize("as_of_date, form, filed", [
    ("2026-12-09", "10-Q", "2026-12-09"),
    ("2026-12-08", "10-Q", "2026-08-27"),
    ("2026-05-01", "10-K", "2026-02-25"),
])
def test_a_past_run_reads_the_report_on_file_that_day(edgar, as_of_date, form, filed):
    out = sec_reports.get_periodic_report("NVDA", as_of_date)
    assert f": {form} for" in out and f"# Filed {filed}," in out


@pytest.mark.unit
def test_an_amendment_filed_since_is_named(edgar):
    edgar["rows"].insert(0, ("10-Q/A", "2026-12-22"))
    assert "not read here: 2026-12-22" in sec_reports.get_periodic_report("NVDA", "2026-12-30")


@pytest.mark.unit
def test_headings_without_punctuation_or_split_over_lines_are_found(edgar):
    edgar["page"] = ("<p>ITEM 4 Controls and Procedures</p><p>Controls were effective.</p>"
                     "<p>ITEM 1A.</p><p>RISK FACTORS</p><p>Demand may fall.</p>")
    out = sec_reports.get_periodic_report("NVDA", "2026-12-30")
    assert "Controls were effective." in _part(out, "Controls and procedures")
    assert "Demand may fall." in _part(out, "Risk factors")
    assert "[Not found in the document. This does not mean there is nothing to report.]" in _part(out, "Legal proceedings")


@pytest.mark.unit
def test_a_note_numbered_in_brackets_is_found(edgar):
    """Whirlpool heads its notes "(6) COMMITMENTS AND CONTINGENCIES"."""
    edgar["page"] = (edgar["page"].replace("Note 11 - Commitments", "(11)    Commitments")
                     .replace("Note 12 - Shareholders", "(12)    Shareholders"))
    note = _part(sec_reports.get_periodic_report("NVDA", "2026-12-30"), "Note on contingencies and litigation")
    assert "reasonably possible" in note and "repurchased" not in note


@pytest.mark.unit
def test_a_long_section_keeps_what_matters_and_says_it_was_cut(edgar):
    filler = "<p>We operate in a competitive industry.</p>" * 3000
    edgar["page"] = REPORT.replace("{risks}", filler + "<p>Our committee is investigating export violations.</p>")
    risks = _part(sec_reports.get_periodic_report("NVDA", "2026-12-30"), "Risk factors")
    assert "Shortened from here on" in risks and "committee is investigating" in risks
    assert len(risks) < 21_000


@pytest.mark.unit
def test_early_mentions_do_not_crowd_out_an_investigation_at_the_end(edgar):
    early = "<p>We recorded an impairment on some assets.</p>" * 3000
    edgar["page"] = REPORT.replace("{risks}", early + "<p>A subpoena came in an export control investigation.</p>")
    risks = _part(sec_reports.get_periodic_report("NVDA", "2026-12-30"), "Risk factors")
    assert "A subpoena came" in risks and "more on such matters did not fit" in risks


@pytest.mark.unit
@pytest.mark.parametrize("ticker, as_of_date", [("0700.HK", "2026-12-30"), ("NVDA", "2019-01-01")])
def test_no_report_says_so_without_claiming_a_clean_record(edgar, ticker, as_of_date):
    assert "does not mean there are none" in sec_reports.get_periodic_report(ticker, as_of_date)


@pytest.mark.unit
def test_an_outage_is_a_notice_not_the_end_of_the_run(edgar, monkeypatch):
    def down(url):
        raise VendorUnavailableError("down")
    monkeypatch.setattr(sec_edgar, "_fetch_text", down)
    assert "UNAVAILABLE" in router.route_to_vendor("get_periodic_report", "NVDA", "2026-12-30")


@pytest.mark.unit
def test_growth_is_compared_per_week():
    call = {"earlier_value": 115.84, "earlier_weeks": 13, "later_value": 130.0, "later_weeks": 14}
    out = tools.compare_period_growth.invoke(call)
    assert "as stated: +12.2%" in out and "per week: +4.2%" in out
    assert "cannot be computed" in tools.compare_period_growth.invoke({**call, "earlier_value": -1})


@pytest.mark.unit
def test_the_fundamentals_analyst_is_offered_both_tools():
    offered = [tool.name for tool in fundamentals_analyst.TOOLS]
    assert {"get_periodic_report", "compare_period_growth"} <= set(offered)
