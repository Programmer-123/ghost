"""python -m strokebank summary | export --out FILE [--commercial]

summary: rows per source, sport, skill and licence.
export:  one combined stroke-row-v1 JSONL. --commercial keeps only rows whose source
         licence allows commercial use (today: none of the downloaded sources).
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from strokebank.rows import commercial_only, read_rows
from strokebank.sources import catalogue


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m strokebank")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("summary")
    sub.add_parser("sources")
    ex = sub.add_parser("export")
    ex.add_argument("--out", type=Path, required=True)
    ex.add_argument("--commercial", action="store_true")
    a = ap.parse_args(argv)
    if a.cmd == "sources":
        for s in catalogue().values():
            tag = "commercial OK" if s["commercial_ok"] else "research only"
            chk = "" if s["licence_checked"] else " (licence not read yet)"
            print(f"{s['id']:<20} {s['sport']:<12} {tag}{chk}: {s['status']}")
        return 0
    rows = read_rows()
    if a.cmd == "summary":
        c = Counter((r["source"], r["sport"], r["skill"], r["commercial_ok"]) for r in rows)
        for (src, sport, skill, ok), n in sorted(c.items()):
            print(f"{src:<14} {sport:<9} {skill:<13} {'commercial OK' if ok else 'research only'}: {n}")
        print(f"total {len(rows)}")
        return 0
    keep = commercial_only(rows) if a.commercial else rows
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with a.out.open("w") as f:
        for r in keep:
            f.write(json.dumps(r, sort_keys=True) + "\n")
    print(f"{len(keep)} of {len(rows)} rows -> {a.out}" + (" (commercial only)" if a.commercial else ""))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
