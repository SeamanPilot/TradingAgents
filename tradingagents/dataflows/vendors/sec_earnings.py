"""The latest earnings release a company had filed by the run date, from SEC EDGAR.

Statements say what a company earned; only its release says what it expects next.
US companies furnish the release to SEC as an exhibit to an 8-K under Item 2.02
("Results of Operations and Financial Condition"), so it carries a filing date
and a past run reads the release that was public then, guidance included.
"""

from __future__ import annotations

import re
from datetime import date, datetime

from tradingagents.dataflows.errors import VendorUnavailableError
from tradingagents.dataflows.vendors import sec_documents, sec_edgar, sec_filings

_RESULTS_ITEM = "2.02"
# Releases to list, newest first: enough to show when in each quarter a company reports.
_HISTORY = 5

# A release with its tables runs to about 45,000 characters. Past the cap, only
# lines on the outlook and on free cash flow (reconciled at the end) are kept.
_MAX_CHARS = 45_000
_MAX_EXTRA_CHARS = 6_000
_KEEP = re.compile(r"\b(outlook|guidance|expects?|expected|free cash flow)\b", re.IGNORECASE)


def _results_filings(cik: str, as_of_date: str) -> list[dict]:
    """The company's 8-Ks reporting results, filed by the date, newest first."""
    found: list[dict] = []
    for table in sec_documents.filing_tables(cik, as_of_date):
        found += [f for f in sec_documents.rows(table) if f["form"] == "8-K" and f["filed"] <= as_of_date
                  and _RESULTS_ITEM in f["items"].split(",")]
        if len(found) >= _HISTORY:
            break
    return sorted(found, key=lambda f: f["filed"], reverse=True)[:_HISTORY]


def _shorten(text: str) -> str:
    if len(text) <= _MAX_CHARS:
        return text
    cut = text.rfind("\n", 0, _MAX_CHARS)
    cut = cut if cut > 0 else _MAX_CHARS
    kept, size = [], 0
    for line in text[cut:].splitlines():
        if _KEEP.search(line) and size + len(line) <= _MAX_EXTRA_CHARS:
            kept.append(line)
            size += len(line)
    note = "\n\n[The release is longer and was cut here.]"
    if kept:
        note += " Later lines on outlook or free cash flow:\n" + "\n".join(kept)
    return text[:cut] + note


def get_earnings_release(ticker: str, as_of_date: str | None = None) -> str:
    """The newest earnings release filed on or before ``as_of_date``, as text."""
    as_of_date = as_of_date or datetime.now().strftime("%Y-%m-%d")
    cik = sec_edgar.cik_for(ticker)
    if cik is None:
        return (f"No earnings release for {ticker.upper()}: it is not in SEC EDGAR's list of filers. "
                f"Company guidance is unavailable here, which does not mean the company gave none.")
    filings = _results_filings(cik, as_of_date)
    if not filings:
        return (f"No earnings release for {ticker.upper()}: SEC EDGAR lists no 8-K reporting results by "
                f"{as_of_date} (foreign companies file theirs on other forms). Company guidance is "
                f"unavailable here, which does not mean the company gave none.")

    latest = filings[0]
    index = sec_documents.index_url(cik, latest["accession"])
    link = sec_documents.release_link(sec_edgar._fetch_text(index))
    # An older release would pass its guidance off as current, so none stands in.
    if link is None:
        raise VendorUnavailableError(f"the results filing of {latest['filed']} has no readable release")
    text = sec_documents.to_text(sec_edgar._fetch_text(link))
    if not text:
        raise VendorUnavailableError(f"the results filing of {latest['filed']} has an empty release")

    later = sec_filings.events_since(cik, latest["filed"], as_of_date)
    age = (date.fromisoformat(as_of_date) - date.fromisoformat(latest["filed"])).days
    return (
        f"# Latest earnings release for {ticker.upper()} filed on or before {as_of_date}\n"
        f"# Filed {latest['filed']}, {age} days before the analysis date. Source: {link}\n"
        f"# Results filings, newest first: {', '.join(f['filed'] for f in filings)}\n"
        f"# True as of the filing date only: executives, plans or guidance may have changed since.\n"
        f"# The next earnings date is not in this data. Any date inferred from the list is an estimate.\n\n"
        + (f"# Reported since this release; where they differ, these are current:\n{later}\n\n" if later else "")
        + _shorten(text) + "\n"
    )
