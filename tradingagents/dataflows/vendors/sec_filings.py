"""What a company told SEC had happened to it, over the 90 days before the run date.

News feeds reach back about a week, so an event that still shapes the price, such
as a chief executive leaving or a merger, is gone from them a few weeks later. US
companies must report such events on Form 8-K, most within four business days,
under numbered items that say what kind of event it was.
"""

from __future__ import annotations

import re
from datetime import date, datetime, timedelta

from tradingagents.dataflows.errors import VendorUnavailableError
from tradingagents.dataflows.vendors import sec_documents, sec_edgar

_WINDOW_DAYS = 90

_ITEMS = {
    "1.01": "Material agreement signed",
    "1.02": "Material agreement ended",
    "1.03": "Bankruptcy or receivership",
    "1.04": "Mine safety",
    "1.05": "Material cybersecurity incident",
    "2.01": "Acquisition or sale of assets completed",
    "2.02": "Results of operations",
    "2.03": "New financial obligation",
    "2.04": "Financial obligation accelerated",
    "2.05": "Exit or restructuring costs",
    "2.06": "Material impairment",
    "3.01": "Delisting notice or listing transfer",
    "3.02": "Unregistered sale of equity",
    "3.03": "Change to security holders' rights",
    "4.01": "Auditor changed",
    "4.02": "Past financial statements not to be relied on",
    "5.01": "Change in control",
    "5.02": "Directors or officers: departure, election, appointment or pay",
    "5.03": "Charter, bylaws or fiscal year changed",
    "5.07": "Shareholder vote results",
    "7.01": "Regulation FD disclosure",
    "8.01": "Other events",
    "9.01": "Exhibits",
}
# Some filers, banks above all, file 8-Ks by the dozen. The kinds that change what
# a company is worth are read first, so routine ones cannot crowd them out.
_MAJOR = {"1.01", "1.02", "1.03", "1.05", "2.01", "2.04", "2.05", "2.06",
          "3.01", "4.01", "4.02", "5.01", "5.02"}
# Results have a tool of their own, and an exhibit list says nothing.
_NOT_READ = {"2.02", "9.01"}
_MAX_READ = 12
_MAX_LISTED = 40
_MAX_BODY_CHARS = 3_500
_MAX_EXHIBIT_CHARS = 6_000
# Events shown beside an earnings release, which they may have overtaken.
_MAX_BRIEF = 4
_MAX_BRIEF_CHARS = 1_200

# A company that cannot file its accounts on time must say so, and why.
_LATE_FORMS = {"NT 10-K", "NT 10-Q", "NT 20-F"}
_READ_FORMS = {"8-K", "8-K/A"} | _LATE_FORMS

# Other forms that mark an event. Listed by date only.
_OTHER_FORMS = {
    "10-K", "10-Q", "20-F", "40-F", "6-K", "10-K/A", "10-Q/A",
    "S-4", "F-4", "PREM14A", "DEFM14A", "SC TO-T", "SC TO-I", "SC 14D9", "SC 13E3",
    "SC 13D", "SCHEDULE 13D", "25", "25-NSE", "15-12G", "15-12B",
}
_MAX_OTHER = 20

_FIRST_ITEM = re.compile(r"^item\s*\d\.\d\d", re.IGNORECASE)
_REASON = re.compile(r"^part\s*iii\b", re.IGNORECASE)      # of a late-filing notice
_END = re.compile(r"^(item\s*9\.01|signatures?\W*$|pursuant to the requirements of the securities exchange act)",
                  re.IGNORECASE)


def _filings(cik: str, since: str, as_of_date: str) -> list[dict]:
    """Every filing dated within the window, newest first."""
    found = [
        filing
        for table in sec_documents.filing_tables(cik, as_of_date, since)
        for filing in sec_documents.rows(table)
        if since <= filing["filed"] <= as_of_date
    ]
    return sorted(found, key=lambda f: f["filed"], reverse=True)


def _items(filing: dict) -> list[str]:
    return [item.strip() for item in filing["items"].split(",") if item.strip()]


def _to_read(filings: list[dict]) -> set[str]:
    """The accession numbers worth reading: major events first, then the newest."""
    readable = [f for f in filings if not _items(f) or set(_items(f)) - _NOT_READ]
    # Newest first within each group: the sort is stable.
    readable.sort(key=lambda f: not (f["form"] in _LATE_FORMS or _MAJOR.intersection(_items(f))))
    return {f["accession"] for f in readable[:_MAX_READ]}


def _cut(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    cut = max(text.rfind("\n", 0, limit), text.rfind(". ", 0, limit) + 1)
    return text[:cut if cut > 0 else limit].rstrip() + " [cut here]"


def _body(text: str) -> str:
    """The reported items, without the cover page, exhibit list and signature."""
    lines = text.splitlines()
    start = next((i for i, line in enumerate(lines)
                  if _FIRST_ITEM.match(line) and not _END.match(line)), None)
    if start is None:
        return ""
    end = next((i for i in range(start + 1, len(lines)) if _END.match(lines[i])), len(lines))
    return "\n".join(lines[start:end])


def _reason(text: str) -> str:
    """A late-filing notice from its reason on, else whole; the form itself is boilerplate."""
    lines = text.splitlines()
    start = next((i for i, line in enumerate(lines) if _REASON.match(line)), 0)
    return "\n".join(lines[start:])


def _read(cik: str, filing: dict, limit: int = _MAX_BODY_CHARS, exhibit: bool = True) -> str:
    """The text of one 8-K, with the start of its press release if it has one."""
    parts = []
    try:
        extract = _reason if filing["form"] in _LATE_FORMS else _body
        body = extract(sec_documents.to_text(sec_edgar._fetch_text(sec_documents.document_url(cik, filing)))) if filing["document"] else ""
        if body:
            parts.append(_cut(body, limit))
        if exhibit and "2.02" not in _items(filing):
            index = sec_documents.index_url(cik, filing["accession"])
            link = sec_documents.release_link(sec_edgar._fetch_text(index))
            release = sec_documents.to_text(sec_edgar._fetch_text(link)) if link else ""
            if release:
                parts.append("Attached exhibit:\n" + _cut(release, _MAX_EXHIBIT_CHARS))
    except VendorUnavailableError:
        # The date and kind of event stand without the text, so the rest goes on.
        parts.append("[Part or all of this filing could not be read. Its content is unknown.]")
    return "\n".join(parts) or "[No readable text in this filing. Its content is unknown.]"


def _heading(filing: dict) -> str:
    if filing["form"] in _LATE_FORMS:
        return f"Filed {filing['filed']} ({filing['form']}): Notice that a periodic report is late"
    names = [f"{item} {_ITEMS.get(item, 'Other item')}" for item in _items(filing) if item != "9.01"]
    event = f", event dated {filing['event']}" if filing["event"] else ""
    return f"Filed {filing['filed']} ({filing['form']}{event}): {'; '.join(names) or 'no item given'}"


def events_since(cik: str, filed: str, as_of_date: str) -> str:
    """Major events reported after a date, oldest first, in brief; "" if there are none."""
    major = [f for f in _filings(cik, filed, as_of_date)
             if f["form"] in ("8-K", "8-K/A") and f["filed"] > filed and _MAJOR.intersection(_items(f))]
    return "\n".join(
        f"{_heading(f)}\n{_read(cik, f, _MAX_BRIEF_CHARS, exhibit=False)}" for f in reversed(major[:_MAX_BRIEF])
    )


def _late_report_filed(notice: dict, filings: list[dict]) -> str:
    """Whether the report a late-filing notice was about has come in since."""
    form = notice["form"].removeprefix("NT ")
    filed = min((f["filed"] for f in filings if f["form"] == form and f["filed"] >= notice["filed"]), default="")
    return (f"[The late {form} was filed on {filed}. It is no longer pending.]" if filed
            else f"[No {form} filed since, as of the analysis date.]")


def get_company_filings(ticker: str, as_of_date: str | None = None) -> str:
    """The company's 8-Ks and late-filing notices from the 90 days up to ``as_of_date``, oldest first."""
    as_of_date = as_of_date or datetime.now().strftime("%Y-%m-%d")
    since = (date.fromisoformat(as_of_date) - timedelta(days=_WINDOW_DAYS)).isoformat()
    cik = sec_edgar.cik_for(ticker)
    if cik is None:
        return (f"No company filings for {ticker.upper()}: it is not in SEC EDGAR's list of filers. "
                f"Company events are unavailable here, which does not mean there were none.")

    filings = _filings(cik, since, as_of_date)
    reports = [f for f in filings if f["form"] in _READ_FORMS]
    others = [f for f in filings if f["form"] in _OTHER_FORMS]
    read = _to_read(reports)
    # Whatever is read is shown; the rest of the list gives way to it.
    room = max(0, _MAX_LISTED - len(read))
    unread = [f["accession"] for f in reports if f["accession"] not in read]
    shown = read | set(unread[:room])

    out = [
        f"# Company filings for {ticker.upper()} with SEC, {since} to {as_of_date}, oldest first",
        "# Each filing is true as of its date only. A later one can reverse an earlier one.",
        "",
    ]
    for filing in reversed(reports):
        if filing["accession"] not in shown:
            continue
        out.append(f"## {_heading(filing)}")
        if filing["accession"] in read:
            out.append(_read(cik, filing))
            if filing["form"] in _LATE_FORMS:
                out.append(_late_report_filed(filing, filings))
        elif set(_items(filing)) <= _NOT_READ:
            out.append("[Earnings release or exhibits only. Not repeated here.]")
        else:
            out.append("[Listed only, not read.]")
        out.append("")
    if not any(f["form"].startswith("8-K") for f in reports):
        out += ["No 8-K event report in this period. Foreign companies report events on Form 6-K instead.", ""]
    if len(unread) > room:
        out += [f"{len(unread) - room} older, lower-priority filings are not listed.", ""]
    if others:
        listed = ", ".join(f"{f['form']} ({f['filed']})" for f in others[:_MAX_OTHER])
        more = f", and {len(others) - _MAX_OTHER} older" if len(others) > _MAX_OTHER else ""
        out += [f"Other notable filings, newest first, not read: {listed}{more}", ""]
    return "\n".join(out)
