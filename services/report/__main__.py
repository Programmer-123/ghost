"""Command line: python -m report session | build | coach. Owner: aryan.

    python -m report session <processed session folder> --player P07 [--consent <record.json>] [--out <dir>]
        [--previous <last report.json> --cue-from <hit_id>]
        (the one command for the night: checks the folder, runs shotq if needed, builds, prints a checklist;
        with --previous it also tests last time's fix, report/retest.py; see report/session.py and
        docs/frontier/REPORT.md)

    python -m report build <session folder | hits.parquet | hits JSON | mock> --player P01 --out <dir>
        [--player-id player1] [--fix-on worst|all|block:<name>] [--coach-run public/agent-runs/<run>.json]
        [--video <clip>]
    python -m report coach <session folder> [<session folder> ...] --out <dir> [--players P01,P02,...]

Exit codes: 0 written, 2 bad input (or a missing input, or no consent record), 3 the page failed its own number
check (nothing written).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from report import check, coach_page, consent, inputs, page, retest
from report import session as session_cmd
from report.build import BuildError, build

EXIT_OK, EXIT_INPUT, EXIT_CHECK = 0, 2, 3


def _json_ready(rep: dict[str, Any]) -> dict[str, Any]:
    """report.json: the report without the skeleton frames (the figure is drawn from them; ids are kept)."""
    out = dict(rep)
    sk = dict(rep.get("skeleton") or {})
    for k in ("typical", "best", "ghost"):
        if isinstance(sk.get(k), dict):
            sk[k] = {kk: vv for kk, vv in sk[k].items() if kk != "swing"}
    out["skeleton"] = sk
    if isinstance(rep.get("stills"), dict):  # the JPEGs stay in report.html only
        out["stills"] = {k: ({kk: vv for kk, vv in v.items() if kk != "src"} | {"shown": "src" in v}
                             if isinstance(v, dict) else v) for k, v in rep["stills"].items()}
    if isinstance(rep.get("practice"), dict):  # the targets as session.yaml holds them
        out["practice"] = dict(rep["practice"], blocks=[
            {k: (dict(v.as_yaml(), source=v.source) if k == "target" else v) for k, v in b.items()}
            for b in rep["practice"]["blocks"]])
    return out


def write(out: Path, html_text: str, data: dict[str, Any], stem: str) -> None:
    bad = check.unsourced(html_text, data["numbers"])
    if bad:
        raise BuildError(f"the page shows numbers that are not in {stem}.json: {', '.join(bad[:8])}")
    urls = check.external_urls(html_text, [u for u in (page.LINK_BACK,) if u])
    if urls:
        raise BuildError(f"the page would make external requests: {urls[:3]}")
    if stem == "report":
        data["prediction_seal"] = retest.seal_record(data)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{stem}.html").write_text(html_text, encoding="utf-8")
    (out / f"{stem}.json").write_text(json.dumps(data, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


def make_report(source: str, player: str, player_id: str | None = None, fix_on: str = "worst",
                coach_run: str | None = None, video: str | None = None) -> tuple[str, dict[str, Any]]:
    sess = inputs.load(source, player_id)
    rep = build(sess, player, fix_on=fix_on, coach_run_path=coach_run, video=video)
    return page.render(rep), _json_ready(rep)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m report", description="Ghost session reports")
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="one player's session report")
    b.add_argument("source", help="processed session folder, hits.parquet, hits JSON, or mock")
    b.add_argument("--player", required=True, help="the code printed on the report, e.g. P01 (never a name)")
    b.add_argument("--player-id", default=None, help="whose rows to read (default: the session's player)")
    b.add_argument("--fix-on", default="worst", help="worst (default), all, or block:<name>")
    b.add_argument("--coach-run", default=None, help="a saved coach turn, public/agent-runs/<run>.json")
    b.add_argument("--video", default=None, help="the player's clip: the typical and best drives' contact frames "
                                                 "go on page 1 (optional)")
    b.add_argument("--out", required=True)
    c = sub.add_parser("coach", help="one page across pupils")
    c.add_argument("sources", nargs="+")
    c.add_argument("--players", default=None, help="comma-separated codes, one per session, in order")
    c.add_argument("--out", required=True)
    session_cmd.add_parser(sub)
    a = ap.parse_args(argv)
    try:
        if a.cmd == "session":
            code, text = session_cmd.run(a)
            print(text)
            return code
        if a.cmd == "build":
            text, data = make_report(a.source, a.player, a.player_id, a.fix_on, a.coach_run, a.video)
            write(Path(a.out), text, data, "report")
            fx = data["fix"].get("title") or "no fix backed"
            print(f"report: {data['session']} ({data['data_label']}) for {a.player}: {fx} -> {a.out}")
        else:
            summ = coach_page.summarise(a.sources, a.players.split(",") if a.players else None)
            write(Path(a.out), coach_page.render(summ), summ, "coach")
            print(f"report coach: {len(summ['pupils'])} pupils -> {a.out}")
    except (session_cmd.Stop, consent.ConsentError, retest.RetestError) as exc:
        print(f"report: stopped. {exc}", file=sys.stderr)
        return EXIT_INPUT
    except inputs.InputError as exc:
        print(f"report: {exc}", file=sys.stderr)
        return EXIT_INPUT
    except BuildError as exc:
        print(f"report: {exc}", file=sys.stderr)
        return EXIT_CHECK
    return EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
