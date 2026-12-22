"""Read and write the sheets of a plain .xlsx workbook with the standard library only. Owner: aryan.

An .xlsx file is a zip of XML parts. read() returns each sheet as a list of rows (lists of cell values: str,
float, or None for an empty cell), with shared strings and inline strings resolved; numbers stay numbers. Dates
are left as the serial numbers Excel stores (svimport reads no date). write() makes the smallest workbook Excel,
Numbers and LibreOffice open, for the MOCK export. No package beyond the standard library is needed, so svimport
adds no dependency.
"""

from __future__ import annotations

import re
import zipfile
from pathlib import Path
from typing import Any
from xml.etree import ElementTree as ET
from xml.sax.saxutils import escape

NS = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main",
      "r": "http://schemas.openxmlformats.org/officeDocument/2006/relationships",
      "rel": "http://schemas.openxmlformats.org/package/2006/relationships"}
_REF = re.compile(r"([A-Z]+)(\d+)")


class XlsxError(ValueError):
    """A file that is not a readable .xlsx workbook."""


def _col(letters: str) -> int:
    n = 0
    for ch in letters:
        n = n * 26 + (ord(ch) - 64)
    return n - 1


def _letters(i: int) -> str:
    out = ""
    i += 1
    while i:
        i, r = divmod(i - 1, 26)
        out = chr(65 + r) + out
    return out


def _text(el: ET.Element | None) -> str:
    if el is None:
        return ""
    return "".join(t.text or "" for t in el.iter(f"{{{NS['m']}}}t"))


def read(path: str | Path) -> dict[str, list[list[Any]]]:
    """{sheet name: rows}; XlsxError when the file is not a workbook."""
    try:
        zf = zipfile.ZipFile(path)
    except (OSError, zipfile.BadZipFile) as exc:
        raise XlsxError(f"{path}: not a readable .xlsx file ({exc})") from None
    with zf:
        names = set(zf.namelist())
        try:
            wb = ET.fromstring(zf.read("xl/workbook.xml"))
            rels = ET.fromstring(zf.read("xl/_rels/workbook.xml.rels"))
        except (KeyError, ET.ParseError) as exc:
            raise XlsxError(f"{path}: not a readable .xlsx file ({exc})") from None
        target = {r.get("Id"): r.get("Target", "") for r in rels.findall("rel:Relationship", NS)}
        shared: list[str] = []
        if "xl/sharedStrings.xml" in names:
            sst = ET.fromstring(zf.read("xl/sharedStrings.xml"))
            shared = [_text(si) for si in sst.findall("m:si", NS)]
        out: dict[str, list[list[Any]]] = {}
        for sh in wb.findall("m:sheets/m:sheet", NS):
            rid = sh.get(f"{{{NS['r']}}}id")
            t = target.get(rid, "").lstrip("/")
            part = t if t.startswith("xl/") else "xl/" + t
            if part not in names:
                continue
            out[sh.get("name", "")] = _rows(ET.fromstring(zf.read(part)), shared)
        return out


def _rows(sheet: ET.Element, shared: list[str]) -> list[list[Any]]:
    rows: list[list[Any]] = []
    for row in sheet.findall("m:sheetData/m:row", NS):
        cells: dict[int, Any] = {}
        for j, c in enumerate(row.findall("m:c", NS)):
            m = _REF.match(c.get("r", ""))
            col = _col(m.group(1)) if m else j
            kind, v = c.get("t", "n"), c.find("m:v", NS)
            if kind == "s" and v is not None:
                val: Any = shared[int(v.text or 0)]
            elif kind == "inlineStr":
                val = _text(c.find("m:is", NS))
            elif kind in ("str", "e"):
                val = v.text if v is not None else None
            elif kind == "b":
                val = (v.text == "1") if v is not None else None
            else:
                val = None if v is None or v.text in (None, "") else float(v.text)
            if isinstance(val, str) and val == "":
                val = None
            cells[col] = val
        idx = int(row.get("r", len(rows) + 1)) - 1
        while len(rows) < idx:
            rows.append([])
        width = max(cells) + 1 if cells else 0
        rows.append([cells.get(k) for k in range(width)])
    return rows


def _cell(ref: str, v: Any) -> str:
    if v is None:
        return ""
    if isinstance(v, bool):
        return f'<c r="{ref}" t="b"><v>{int(v)}</v></c>'
    if isinstance(v, (int, float)):
        return f'<c r="{ref}"><v>{v!r}</v></c>'
    return f'<c r="{ref}" t="inlineStr"><is><t xml:space="preserve">{escape(str(v))}</t></is></c>'


def write(path: str | Path, sheets: dict[str, list[list[Any]]]) -> Path:
    """Write {sheet name: rows} as an .xlsx file (inline strings, no styles)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    main = NS["m"]
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as zf:
        over = "".join(f'<Override PartName="/xl/worksheets/sheet{i}.xml" ContentType="application/'
                       'vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>'
                       for i in range(1, len(sheets) + 1))
        zf.writestr("[Content_Types].xml", '<?xml version="1.0" encoding="UTF-8"?><Types xmlns="http://schemas.'
                    'openxmlformats.org/package/2006/content-types"><Default Extension="rels" ContentType="'
                    'application/vnd.openxmlformats-package.relationships+xml"/><Default Extension="xml" '
                    'ContentType="application/xml"/><Override PartName="/xl/workbook.xml" ContentType="application/'
                    'vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>' + over + "</Types>")
        zf.writestr("_rels/.rels", f'<?xml version="1.0" encoding="UTF-8"?><Relationships xmlns="{NS["rel"]}">'
                    '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/'
                    'relationships/officeDocument" Target="xl/workbook.xml"/></Relationships>')
        sh = "".join(f'<sheet name="{escape(n)}" sheetId="{i}" r:id="rId{i}"/>' for i, n in enumerate(sheets, 1))
        zf.writestr("xl/workbook.xml", f'<?xml version="1.0" encoding="UTF-8"?><workbook xmlns="{main}" '
                    f'xmlns:r="{NS["r"]}"><sheets>{sh}</sheets></workbook>')
        rl = "".join(f'<Relationship Id="rId{i}" Type="http://schemas.openxmlformats.org/officeDocument/2006/'
                     f'relationships/worksheet" Target="worksheets/sheet{i}.xml"/>' for i in range(1, len(sheets) + 1))
        zf.writestr("xl/_rels/workbook.xml.rels", f'<?xml version="1.0" encoding="UTF-8"?><Relationships '
                    f'xmlns="{NS["rel"]}">{rl}</Relationships>')
        for i, rows in enumerate(sheets.values(), 1):
            body = "".join(f'<row r="{r + 1}">' + "".join(_cell(f"{_letters(c)}{r + 1}", v) for c, v in
                                                          enumerate(row)) + "</row>" for r, row in enumerate(rows))
            zf.writestr(f"xl/worksheets/sheet{i}.xml", f'<?xml version="1.0" encoding="UTF-8"?><worksheet '
                        f'xmlns="{main}"><sheetData>{body}</sheetData></worksheet>')
    return path


__all__ = ["XlsxError", "read", "write"]
