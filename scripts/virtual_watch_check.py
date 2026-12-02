"""Check the skeleton's arm against the real watch, and write c3.virtual_watch into docs/showcase/results.json.

For each chosen hit, the virtual watch (services/reference/virtual_watch.py), worked out from the hit's
skeleton, is compared with what the real watch read, on the phone's clock: the correlation of the two
turn-rate traces, the peak-time difference and the peak ratio. results.json gets the median correlation, the
median peak-time difference, the median peak ratio and the number of hits, with every hit's numbers and every
hit that couldn't be checked and why. MOCK inputs are never written.

Run from the repo root (or anywhere: paths are the repo's):

    python scripts/virtual_watch_check.py 2026-12-05-data1 --block Normal --n 10
    python scripts/virtual_watch_check.py 2026-12-05-data1 --hits <hit_id> <hit_id> ... --no-write

Inputs for each hit:
- its row: coach.hits.load_table (player1's rows, never a REF block),
- its skeleton: data/processed/sessions/<session>/swings/<hit_id>.json (services/reference/normalise.py),
- the sync.json for its clip (python -m sync.run ... --json): from --sync, else every
  data/processed/sessions/<session>/sync/*.json, matched on the clip's file name in sync.json's source.clip.
  Its source.watch names the watch export the clock fit was made with, and that export is read,
- the watch's crown setting from session.yaml (services/reference/watch.py watch_wear).

A median correlation below 0.7 makes the comparison tool mark the video's arm angles not trusted
(services/reference/compare.py arm_trust reads this entry).
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "services"))

from acoustic.geometry import load_geometry  # noqa: E402
from coach.hits import PROCESSED_SESSIONS, RAW_SESSIONS, load_table  # noqa: E402
from reference.compare import TRUST_CORRELATION  # noqa: E402
from reference.normalise import load_skeleton  # noqa: E402
from reference.virtual_watch import VirtualWatchError, clock_from_sync, compare_to_watch  # noqa: E402
from reference.watch import watch_wear  # noqa: E402
from wrist.load import LoadError, Recording, load_recording  # noqa: E402

RESULTS = ROOT / "docs" / "showcase" / "results.json"
DEFAULT_N = 10


def choose_hits(rows: list[dict[str, Any]], hits: list[str] | None = None, block: str | None = None,
                n: int = DEFAULT_N) -> list[dict[str, Any]]:
    """The named hits, or the first n clean hits of the blocks whose name contains `block` (all blocks without)."""
    if hits:
        by_id = {str(r["hit_id"]): r for r in rows}
        missing = [h for h in hits if h not in by_id]
        if missing:
            raise SystemExit(f"no such hits in the table: {', '.join(missing)}")
        return [by_id[h] for h in hits]
    picked = [r for r in rows if r.get("clean") is True
              and (block is None or block.lower() in str(r.get("block")).lower())]
    return picked[:n]


def find_syncs(session: str, extra: list[Path], sessions_dir: Path) -> dict[str, tuple[Path, dict[str, Any]]]:
    """clip file name (lower case) -> (sync.json path, its contents)."""
    paths = list(extra) + sorted((sessions_dir / session / "sync").glob("*.json"))
    out: dict[str, tuple[Path, dict[str, Any]]] = {}
    for p in paths:
        try:
            data = json.loads(Path(p).read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        clip = (data.get("source") or {}).get("clip") if isinstance(data, dict) else None
        if clip:
            out.setdefault(Path(str(clip)).name.lower(), (Path(p), data))
    return out


def run(session: str | None, hit_ids: list[str] | None = None, block: str | None = None, n: int = DEFAULT_N,
        sync_files: list[Path] | None = None, sessions_dir: Path | None = None,
        raw_dir: Path | None = None) -> dict[str, Any]:
    sessions_dir = PROCESSED_SESSIONS if sessions_dir is None else sessions_dir
    raw_dir = RAW_SESSIONS if raw_dir is None else raw_dir
    table = load_table(session, sessions_dir=sessions_dir)
    rows = choose_hits(table.rows, hit_ids, block, n)
    yaml_path = raw_dir / table.session / "session.yaml"
    geo = load_geometry(yaml_path) if yaml_path.is_file() else None
    syncs = find_syncs(table.session, list(sync_files or []), sessions_dir)
    recordings: dict[str, Recording] = {}
    per_hit, skipped, mock = [], [], table.mock
    for row in rows:
        hid = str(row["hit_id"])
        skeleton = None if table.mock else load_skeleton(table.session, hid, sessions_dir)
        if skeleton is None:
            skipped.append({"hit": hid, "why": "no skeleton file (data/processed/sessions/<session>/swings/<hit_id>.json)"})
            continue
        found = syncs.get(Path(str(row.get("clip"))).name.lower())
        if found is None:
            skipped.append({"hit": hid, "why": f"no sync.json for clip {row.get('clip')}"})
            continue
        sync_path, sync = found
        watch_path = (sync.get("source") or {}).get("watch")
        try:
            fit = clock_from_sync(sync)  # before the watch is read: a sync.json without a clock fit says so
            if not watch_path:
                raise VirtualWatchError(f"{sync_path.name} does not name its watch export (source.watch)")
            if watch_path not in recordings:
                recordings[watch_path] = load_recording(watch_path)
            rec = recordings[watch_path]
            wrist, crown = watch_wear(geo, block=row.get("block"), clip=row.get("clip"))
            result = compare_to_watch(skeleton, rec, fit, hand="R" if wrist == "right" else "L", crown=crown,
                                      t_contact_s=row.get("t_contact_s"))
        except (LoadError, OSError, VirtualWatchError, ValueError, TypeError) as exc:
            skipped.append({"hit": hid, "why": str(exc)})
            continue
        mock = mock or rec.mock or sync.get("label") == "MOCK" or result["label"] == "MOCK"
        per_hit.append({"hit": hid, "block": row.get("block"), "sync": str(sync_path.name),
                        **{k: result[k] for k in ("correlation", "roll_rate_correlation", "peak_dt_ms", "peak_ratio",
                                                  "virtual_peak_dps", "real_peak_dps", "n_samples")}})

    def med(key: str) -> float | None:
        vals = [h[key] for h in per_hit if isinstance(h.get(key), (int, float))]
        return float(statistics.median(vals)) if vals else None

    corr = med("correlation")
    return {
        "label": "MOCK" if mock else "MEASURED",
        "what": "the skeleton's virtual watch against the real watch, per hit, on the phone's clock",
        "session": table.session,
        "blocks": block or "all",
        "n_hits": len(per_hit),
        "median_correlation": corr,
        "median_peak_dt_ms": med("peak_dt_ms"),
        "median_peak_ratio": med("peak_ratio"),
        "median_roll_rate_correlation": med("roll_rate_correlation"),
        "trusted": None if corr is None else corr >= TRUST_CORRELATION,
        "rule": f"a median turn-rate correlation below {TRUST_CORRELATION} marks the video's arm angles not trusted "
                "in the comparison tool (services/reference/compare.py)",
        "peak_dt_sign": "virtual minus real, ms: + = the skeleton's peak comes later",
        "per_hit": per_hit,
        "skipped": skipped,
        "script": "scripts/virtual_watch_check.py",
        "written_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }


def write_results(entry: dict[str, Any], path: Path = RESULTS) -> None:
    """Set results["c3"]["virtual_watch"], keeping everything else."""
    try:
        results = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(results, dict):
            raise ValueError("results.json is not an object")
    except FileNotFoundError:
        results = {}
    c3 = results.setdefault("c3", {})
    if not isinstance(c3, dict):
        raise ValueError("results.json c3 is not an object")
    c3["virtual_watch"] = entry
    path.write_text(json.dumps(results, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Check the skeleton's virtual watch against the real watch (c3.virtual_watch).")
    ap.add_argument("session", nargs="?", help="session folder name (default: the newest)")
    ap.add_argument("--hits", nargs="+", help="these hit ids")
    ap.add_argument("--block", help="clean hits from blocks whose name contains this (for example Normal)")
    ap.add_argument("--n", type=int, default=DEFAULT_N, help=f"how many hits (default {DEFAULT_N})")
    ap.add_argument("--sync", nargs="+", type=Path, default=[], help="sync.json files (sync/run.py --json)")
    ap.add_argument("--results", type=Path, default=RESULTS)
    ap.add_argument("--no-write", action="store_true", help="print only")
    args = ap.parse_args(argv)
    entry = run(args.session, args.hits, args.block, args.n, args.sync)
    print(json.dumps({k: entry[k] for k in ("label", "session", "n_hits", "median_correlation", "median_peak_dt_ms",
                                            "median_peak_ratio", "trusted")}, indent=1))
    for s in entry["skipped"]:
        print(f"  skipped {s['hit']}: {s['why']}")
    if args.no_write:
        return 0
    if entry["label"] != "MEASURED":
        print("Refused to write results.json: these inputs are MOCK.", file=sys.stderr)
        return 2
    if not entry["n_hits"]:
        print("Refused to write results.json: no hit could be checked.", file=sys.stderr)
        return 2
    write_results(entry, args.results)
    print(f"wrote c3.virtual_watch to {args.results}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
