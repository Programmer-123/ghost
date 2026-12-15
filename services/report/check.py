"""The number check: every numeral on the page must be a number in report.json. Owner: aryan.

In the spirit of coach/numbers.py, but simpler, because the page is written by code and not by Claude: the
page's visible text (no tags, styles or scripts) is scanned for numerals, dates and ids are set aside (a date
or an id never vouches for a measurement), and each numeral left must be one of the numerals in the ledger's
`shown` texts. The builder runs this before it writes anything, and the tests run it again on the files.
"""

from __future__ import annotations

import html as html_lib
import re
from typing import Any, Iterable

_HIDDEN = re.compile(r"<(style|script|svg|title)\b.*?</\1\s*>", re.S | re.I)
_TAG = re.compile(r"<[^>]+>")
_DATE = re.compile(r"\b\d{4}-\d{2}-\d{2}\b")
_DATE_WORDS = re.compile(r"\b\d{1,2} (?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]* \d{4}\b")
# ids: a word holding letters and digits joined by - _ . (mock-2026-12-05-009, GC_20261204, P01, T05)
_ID = re.compile(r"(?<![\w.])(?=[\w.\-]*[A-Za-z])(?=[\w.\-]*\d)[A-Za-z0-9]+(?:[-_.][A-Za-z0-9]+)*(?![\w])")
_NUM = re.compile(r"\d+(?:\.\d+)?")


def visible_text(page: str) -> str:
    text = _HIDDEN.sub(" ", page)
    text = _TAG.sub(" ", text)
    return html_lib.unescape(text)


def numerals(text: str) -> list[str]:
    """The numerals in text, with dates and ids set aside."""
    text = _ID.sub(" ", text)  # first, so a date inside an id goes with the id
    text = _DATE.sub(" ", text)
    text = _DATE_WORDS.sub(" ", text)
    return _NUM.findall(text)


def allowed(numbers: dict[str, dict[str, Any]]) -> set[str]:
    out: set[str] = set()
    for entry in numbers.values():
        out.update(numerals(str(entry.get("shown", ""))))
    return out


def unsourced(page_or_text: str, numbers: dict[str, dict[str, Any]], is_html: bool = True) -> list[str]:
    """Numerals on the page (or in a text) that no ledger entry shows, in order, each once."""
    text = visible_text(page_or_text) if is_html else page_or_text
    ok = allowed(numbers)
    return list(dict.fromkeys(n for n in numerals(text) if n not in ok))


def sentences(text: str) -> list[str]:
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s.strip()]


def keep_sourced(text: str, numbers: dict[str, dict[str, Any]]) -> tuple[list[str], int]:
    """(sentences whose every numeral is in the ledger, how many were left out)."""
    kept, dropped = [], 0
    for s in sentences(text):
        if unsourced(s, numbers, is_html=False):
            dropped += 1
        else:
            kept.append(s)
    return kept, dropped


def external_urls(page: str, allow: Iterable[str] = ()) -> list[str]:
    """Every http(s) or protocol-relative URL in a src, href, url() or @import, except the allowed links."""
    found = re.findall(r"""(?:src|href)\s*=\s*["']?\s*((?:https?:)?//[^"'\s>]+)""", page, re.I)
    found += re.findall(r"""url\(\s*["']?\s*((?:https?:)?//[^"')\s]+)""", page, re.I)
    found += re.findall(r"""@import\s+["']?\s*((?:https?:)?//[^"';\s]+)""", page, re.I)
    allow = set(allow)
    return [u for u in found if u not in allow]
