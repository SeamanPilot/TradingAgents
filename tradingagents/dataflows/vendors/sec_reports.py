"""What a company's latest 10-Q or 10-K says beside the statements, from SEC EDGAR.

The statements carry the figures. Lawsuits, investigations, weak controls and new
risks are in the text around them, and an earnings release leaves most of it out.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from datetime import date, datetime

from tradingagents.dataflows.errors import VendorUnavailableError
from tradingagents.dataflows.vendors import sec_documents, sec_edgar

_FORMS = ("10-Q", "10-K")

# A heading is short; a longer line that starts the same way is a sentence.
_MAX_HEADING = 160
_ITEM = re.compile(r"^(?:part\s+i+\W+)?item\s*\d+[a-c]?\s*(?:[.:|\u2014\u2013-]|\s(?-i:[A-Z])|$)", re.IGNORECASE)
_STOP = re.compile(r"^(?:part\s+i+\b|signatures?\W*$)", re.IGNORECASE)
_NOTE = re.compile(r"^(?:note\s*(?P<a>\d{1,2})\W+|\(?(?P<b>\d{1,2})\s*[.:|)\u2014\u2013-]+\s*)[a-z]", re.IGNORECASE)
_PAGE_FURNITURE = re.compile(r"^(?:\d{1,3}|table of contents)$", re.IGNORECASE)

# Long sections keep their opening and the paragraphs on what can hurt suddenly.
_KEEP = re.compile(
    r"investigat|subpoena|grand jury|class action|derivative (?:suit|action|complaint)|lawsuit|complaint|"
    r"material weakness|not effective|restat|no longer be relied|reasonably possible|penalt|"
    r"export control|sanction|antitrust|going concern|default|covenant|impairment|"
    r"customers? (?:accounted|represent)|concentration|cybersecurity incident|assessments?\b|guarantee",
    re.IGNORECASE,
)

# (title in the output, words in the heading, whether it is a note, characters kept)
_SECTIONS = (
    ("Controls and procedures", re.compile(r"controls\s+and\s+procedures", re.IGNORECASE), False, 7_000),
    ("Legal proceedings", re.compile(r"legal\s+proceedings", re.IGNORECASE), False, 4_000),
    ("Note on contingencies and litigation",
     re.compile(r"contingenc|litigation|legal\s+(?:matters|proceedings)", re.IGNORECASE), True, 20_000),
    ("Risk factors", re.compile(r"risk\s+factors", re.IGNORECASE), False, 20_000),
)


def _is_item(line: str) -> bool:
    return len(line) <= _MAX_HEADING and bool(_ITEM.match(line))


def _note_number(line: str) -> int | None:
    found = _NOTE.match(line) if len(line) <= _MAX_HEADING else None
    return int(found["a"] or found["b"]) if found else None


def _longest(lines: list[str], starts: list[int], ends: Callable[[str], bool]) -> str:
    """The section under a heading. The contents page and cross-references repeat
    the heading with next to nothing below it, so the longest is the section."""
    best: list[str] = []
    for start in starts:
        end = next((i for i in range(start + 1, len(lines)) if ends(lines[i])), len(lines))
        if sum(map(len, lines[start:end])) > sum(map(len, best)):
            best = lines[start:end]
    return "\n".join(best)


def _item_section(lines: list[str], title: re.Pattern) -> str:
    starts = [i for i, line in enumerate(lines) if _is_item(line)
              # Some filers put the item number on a line of its own.
              and title.search(line if len(line) > 12 else " ".join(lines[i:i + 2]))]
    return _longest(lines, starts, lambda line: _is_item(line)
                    or (len(line) <= _MAX_HEADING and bool(_STOP.match(line))))


def _note_section(lines: list[str], title: re.Pattern) -> str:
    best = ""
    for i, line in enumerate(lines):
        number = _note_number(line)
        if number is None or not title.search(line):
            continue
        section = _longest(lines, [i], lambda text, following=number + 1:
                           _is_item(text) or _note_number(text) == following)
        best = max(best, section, key=len)
    return best


def _weight(line: str) -> int:
    """How many different warning signs a paragraph names."""
    return len({found.group().lower() for found in _KEEP.finditer(line)})


def _shorten(text: str, limit: int) -> str:
    """A section within its cap: its opening, then the paragraphs that matter most.

    Taking matches in page order would spend the room on early ones, and filers
    put lawsuits and investigations at the end of a long note.
    """
    if len(text) <= limit:
        return text
    lines = text.splitlines()
    kept, size = set(), 0
    for i, line in enumerate(lines):
        if size + len(line) > limit // 5:
            break
        kept.add(i)
        size += len(line) + 1
    opening = len(kept)
    matching = [i for i in range(opening, len(lines)) if _weight(lines[i])]
    for i in sorted(matching, key=lambda i: -_weight(lines[i])):
        if size + len(lines[i]) <= limit:
            kept.add(i)
            size += len(lines[i]) + 1
    left_out = len(set(matching) - kept)
    note = "[Shortened from here on: only selected paragraphs follow"
    note += f"; {left_out} more on such matters did not fit.]" if left_out else ".]"
    return "\n".join([lines[i] for i in range(opening)] + [note]
                     + [lines[i] for i in sorted(kept) if i >= opening])


def get_periodic_report(ticker: str, as_of_date: str | None = None) -> str:
    """Legal, risk and controls sections of the newest 10-Q or 10-K filed by ``as_of_date``."""
    as_of_date = as_of_date or datetime.now().strftime("%Y-%m-%d")
    unknown = "Its legal, risk and controls disclosures are unavailable here, which does not mean there are none."
    cik = sec_edgar.cik_for(ticker)
    if cik is None:
        return f"No 10-Q or 10-K for {ticker.upper()}: it is not in SEC EDGAR's list of filers. {unknown}"

    latest, amended = None, []
    for table in sec_documents.filing_tables(cik, as_of_date):
        filings = [f for f in sec_documents.rows(table) if f["filed"] <= as_of_date]
        latest = max((f for f in filings if f["form"] in _FORMS), key=lambda f: f["filed"], default=None)
        amended += [f for f in filings if f["form"] in ("10-Q/A", "10-K/A")]
        if latest:
            break
    if latest is None:
        return (f"No 10-Q or 10-K for {ticker.upper()} filed by {as_of_date} "
                f"(foreign companies file other forms). {unknown}")
    if not latest["document"]:
        raise VendorUnavailableError(f"the {latest['form']} of {latest['filed']} names no document")

    link = sec_documents.document_url(cik, latest)
    lines = [line for line in sec_documents.to_text(sec_edgar._fetch_text(link)).splitlines()
             if not _PAGE_FURNITURE.match(line)]
    if not lines:
        raise VendorUnavailableError(f"the {latest['form']} of {latest['filed']} has no readable text")

    age = (date.fromisoformat(as_of_date) - date.fromisoformat(latest["filed"])).days
    period = f" for the period ended {latest['event']}" if latest["event"] else ""
    out = [
        f"# Latest periodic report for {ticker.upper()} filed on or before {as_of_date}: {latest['form']}{period}",
        f"# Filed {latest['filed']}, {age} days before the analysis date. It is filed, not pending. Source: {link}",
        "# Selected sections only. True as of the filing date.",
    ]
    later = sorted(f["filed"] for f in amended if f["filed"] >= latest["filed"])
    if later:
        out.append(f"# Amended reports filed since, not read here: {', '.join(later)}")
    for name, title, is_note, limit in _SECTIONS:
        section = (_note_section if is_note else _item_section)(lines, title)
        out += ["", f"## {name}", _shorten(section, limit) if section
                else "[Not found in the document. This does not mean there is nothing to report.]"]
    return "\n".join(out) + "\n"
