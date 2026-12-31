"""The latest earnings release a company had filed by the run date, from SEC EDGAR.

Statements say what a company earned; only its release says what it expects next.
US companies furnish the release to SEC as an exhibit to an 8-K under Item 2.02
("Results of Operations and Financial Condition"), so it carries a filing date
and a past run reads the release that was public then, guidance included.
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from datetime import date, datetime
from html.parser import HTMLParser

from tradingagents.dataflows.errors import VendorUnavailableError
from tradingagents.dataflows.vendors import sec_edgar

_SUBMISSIONS_URL = "https://data.sec.gov/submissions/{name}"
_ARCHIVE_URL = "https://www.sec.gov/Archives/edgar/data/{cik}/{folder}/{accession}-index.htm"
_SEC_HOST = "https://www.sec.gov"

_RESULTS_ITEM = "2.02"
# Releases to list, newest first: enough to show when in each quarter a company reports.
_HISTORY = 5
# The filing list grows within a day, unlike the facts behind the statements: a
# run on the evening of a release must not read a list saved that morning.
_LIST_TTL_SECONDS = 60 * 60

# A release with its tables runs to about 45,000 characters. Past the cap, only
# lines on the outlook and on free cash flow (reconciled at the end) are kept.
_MAX_CHARS = 45_000
_MAX_EXTRA_CHARS = 6_000
_KEEP = re.compile(r"\b(outlook|guidance|expects?|expected|free cash flow)\b", re.IGNORECASE)

_BLOCKS = {"p", "div", "br", "tr", "table", "li", "ul", "ol", "h1", "h2", "h3", "h4", "h5", "h6"}

# "ix:header" holds an inline XBRL filing's machine data, which a browser hides.
_HIDDEN = {"script", "style", "ix:header"}


class _Text(HTMLParser):
    """An exhibit as plain text, a table row to a line."""

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.lines: list[str] = []
        self._line: list[str] = []
        self._cells: list[str] | None = None   # the open row's cells
        self._skip = 0

    def _flush(self):
        text = " ".join("".join(self._line).split())
        self._line = []
        if text:
            self.lines.append(text)

    def handle_starttag(self, tag, attrs):
        if tag in _HIDDEN:
            self._skip += 1
        elif tag == "tr":
            self._flush()
            self._cells = []
        elif tag in ("td", "th") and self._cells is not None:
            self._line = []
        elif tag in _BLOCKS:
            # Inside a cell a block only separates words; the row is the line.
            if self._cells is None:
                self._flush()
            else:
                self._line.append(" ")

    def handle_endtag(self, tag):
        if tag in _HIDDEN:
            self._skip = max(0, self._skip - 1)
        elif tag in ("td", "th") and self._cells is not None:
            self._cells.append(" ".join("".join(self._line).split()))
            self._line = []
        elif tag == "tr" and self._cells is not None:
            row = _join_cells(self._cells)
            self._cells = None
            self._line = []
            if row:
                self.lines.append(row)
        elif tag in _BLOCKS and self._cells is None:
            self._flush()

    def handle_data(self, data):
        if not self._skip:
            self._line.append(data)


def _join_cells(cells: list[str]) -> str:
    """One row's cells; filers put "$", "%" and ")" in cells of their own."""
    joined: list[str] = []
    for cell in filter(None, cells):
        if joined and (joined[-1] in ("$", "($") or cell in ("%", ")", ")%", "pts")):
            joined[-1] += cell
        else:
            joined.append(cell)
    return " | ".join(joined)


def _to_text(html: str) -> str:
    parser = _Text()
    parser.feed(html)
    parser.close()
    parser._flush()
    return "\n".join(parser.lines)


class _Exhibits(HTMLParser):
    """The rows of a filing's index page: (document type, link)."""

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.found: list[tuple[str, str]] = []
        self._cells: list[str] = []
        self._link = ""

    def handle_starttag(self, tag, attrs):
        if tag == "tr":
            self._cells, self._link = [], ""
        elif tag == "td":
            self._cells.append("")
        elif tag == "a" and self._cells and not self._link:
            self._link = dict(attrs).get("href") or ""

    def handle_data(self, data):
        if self._cells:
            self._cells[-1] += data

    def handle_endtag(self, tag):
        if tag == "tr" and self._link:
            kind = next((c.strip() for c in self._cells if c.strip().upper().startswith("EX-99")), "")
            if kind:
                self.found.append((kind.upper(), self._link))


def _release_link(index_html: str) -> str | None:
    """The release's address: exhibit 99.1, else the filing's first exhibit 99."""
    parser = _Exhibits()
    parser.feed(index_html)
    parser.close()
    pages = [(kind, link) for kind, link in parser.found
             if link.startswith("/Archives/") and link.lower().endswith((".htm", ".html", ".txt"))]
    first = next((link for kind, link in pages if kind in ("EX-99.1", "EX-99.01")), None)
    link = first or (pages[0][1] if pages else None)
    return _SEC_HOST + link if link else None


def _filing_tables(cik: str, as_of_date: str, since: str = "") -> Iterator[dict]:
    """The company's filing lists that can reach into the period, newest first."""
    name = f"CIK{cik}.json"
    filings = sec_edgar._cached_json(
        _SUBMISSIONS_URL.format(name=name), f"submissions-{name}", _LIST_TTL_SECONDS,
    ).get("filings") or {}
    yield filings.get("recent") or {}
    # The main list holds the latest filings only; a run far in the past needs older pages.
    for page in sorted(filings.get("files") or [], key=lambda p: p.get("filingTo", ""), reverse=True):
        if page.get("filingFrom", "") <= as_of_date and page.get("filingTo", "9999") >= since:
            yield sec_edgar._cached_json(_SUBMISSIONS_URL.format(name=page["name"]), page["name"])


def _rows(table: dict) -> Iterator[dict]:
    """A filing list, which EDGAR serves by column, as one record per filing."""
    forms = table.get("form", [])
    blank = [""] * len(forms)
    for form, filed, items, accession, event, document in zip(
        forms, table.get("filingDate", []), table.get("items") or blank,
        table.get("accessionNumber", []), table.get("reportDate") or blank,
        table.get("primaryDocument") or blank, strict=False,
    ):
        yield {"form": form, "filed": filed, "items": items or "", "accession": accession,
               "event": event or "", "document": document or ""}


def _results_filings(cik: str, as_of_date: str) -> list[dict]:
    """The company's 8-Ks reporting results, filed by the date, newest first."""
    found: list[dict] = []
    for table in _filing_tables(cik, as_of_date):
        found += [f for f in _rows(table) if f["form"] == "8-K" and f["filed"] <= as_of_date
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
    index = _ARCHIVE_URL.format(cik=int(cik), folder=latest["accession"].replace("-", ""),
                                accession=latest["accession"])
    link = _release_link(sec_edgar._fetch_text(index))
    # An older release would pass its guidance off as current, so none stands in.
    if link is None:
        raise VendorUnavailableError(f"the results filing of {latest['filed']} has no readable release")
    text = _to_text(sec_edgar._fetch_text(link))
    if not text:
        raise VendorUnavailableError(f"the results filing of {latest['filed']} has an empty release")

    age = (date.fromisoformat(as_of_date) - date.fromisoformat(latest["filed"])).days
    return (
        f"# Latest earnings release for {ticker.upper()} filed on or before {as_of_date}\n"
        f"# Filed {latest['filed']}, {age} days before the analysis date. Source: {link}\n"
        f"# Results filings, newest first: {', '.join(f['filed'] for f in filings)}\n"
        f"# True as of the filing date only: executives, plans or guidance may have changed since.\n"
        f"# The next earnings date is not in this data. Any date inferred from the list is an estimate.\n\n"
        + _shorten(text) + "\n"
    )
