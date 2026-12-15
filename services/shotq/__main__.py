"""Command line: python -m shotq label|reel|contrast --session <folder> --hits <parquet> --out <dir>. Owner: aryan.

    python -m shotq label    --session ../data/raw/sessions/<s> --hits <hits.parquet> [--bounces <bounces.json>] \\
        [--bounce-calibration <calibration.json>] [--wall-calibration <wall-calibration.json>] --out <dir> \\
        [--wall-predicted] [--rule wall|full]
    python -m shotq contrast ... [--seed 0]
    python -m shotq reel     ...

--rule defaults to "full" (wall and bounce) when --bounces is given, else "wall". Wall points are PREDICTED unless
--wall-hand-clicked states that a person clicked the session's pilot_eye.yaml wall_px (shotq cannot check that);
--wall-predicted forces PREDICTED whatever else is given. The hit table must belong to the session folder.
--bounce-calibration (added 14 Dec) takes bounce.courttest's calibration.json (contract bounce-calibration-v1, for this
session): it widens every found bounce's uncertainty by the scales measured on court and caps the bounce labels at the
calibration's label (shotq.calibration). A file that breaks the contract or is for another session is refused (exit 2).
--wall-calibration (added 15 Dec) takes mapclick.walltest's wall-calibration.json (wall-calibration-v1, for this
session): it widens the wall points' uncertainty per axis for its phone spot and caps their labels the same way
(shotq.wallcal). Either calibration is refused when its map_hash is not the session's pilot_eye.yaml map now.
--out defaults to ../data/processed/frontier/shotq/<session>/<command>. Exit 0 done, 2 bad input, 3 not enough data.
Report only.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from shotq import io
from shotq import run as rn
from shotq.rule import RULES, RuleError

OUTPUTS = {"label": ("labels.json", "labels.md"), "contrast": ("contrast.json", "contrast.md"),
           "reel": ("reel.json", "reel.mp4")}


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="python -m shotq", description="Label each drive by its ball outcome, cut "
                                 "the best and worst, contrast good with bad on the body. Report only.")
    ap.add_argument("command", choices=sorted(OUTPUTS))
    ap.add_argument("--session", required=True, help="the raw session folder (with session.yaml)")
    ap.add_argument("--hits", required=True, help="the session's hits.parquet")
    ap.add_argument("--bounces", help="bounces.json from python -m bounce (read as data)")
    ap.add_argument("--bounce-calibration", help="calibration.json from python -m bounce.courttest for this session "
                    "(bounce-calibration-v1): widens bounce's uncertainties by the scales measured on court; needs "
                    "--bounces")
    ap.add_argument("--wall-calibration", help="wall-calibration.json from python -m mapclick.walltest for this "
                    "session (wall-calibration-v1): widens the wall points' uncertainty by the scales measured on "
                    "court")
    ap.add_argument("--out", help="a new folder for the outputs (never over an existing file)")
    ap.add_argument("--rule", choices=sorted(RULES), help="wall (front wall only) or full (wall and bounce)")
    ap.add_argument("--wall-hand-clicked", action="store_true",
                    help="you state that a person clicked this session's pilot_eye.yaml wall_px: only then can a wall "
                         "point be MEASURED (shotq cannot check it)")
    ap.add_argument("--wall-predicted", action="store_true",
                    help="label every wall point PREDICTED whatever else is given (the default without "
                         "--wall-hand-clicked)")
    ap.add_argument("--seed", type=int, default=0, help="bootstrap seed for contrast")
    return ap


def _refuse_existing(out: Path, command: str) -> None:
    names = list(OUTPUTS[command])
    if out.is_dir():
        if command == "reel":
            names += [p.name for p in out.iterdir() if p.name.startswith(("best-", "worst-")) and p.suffix == ".mp4"]
        for n in names:
            if (out / n).exists() or (out / n).is_symlink():
                raise io.ShotqIOError(f"{out / n} already exists: shotq never overwrites, give a new --out")


def main(argv: list[str] | None = None) -> int:
    a = parser().parse_args(argv)
    try:
        session = Path(a.session).expanduser()
        ctx = rn.load(session, Path(a.hits).expanduser(), Path(a.bounces).expanduser() if a.bounces else None,
                      a.wall_predicted, a.rule, a.wall_hand_clicked,
                      Path(a.bounce_calibration).expanduser() if a.bounce_calibration else None,
                      Path(a.wall_calibration).expanduser() if a.wall_calibration else None)
        out = io.check_out(Path(a.out) if a.out else io.default_out(ctx.session, a.command), session)
        _refuse_existing(out, a.command)
        out.mkdir(parents=True, exist_ok=True)
        if a.command == "label":
            return rn.cmd_label(ctx, out)
        if a.command == "contrast":
            return rn.cmd_contrast(ctx, out, a.seed)
        return rn.cmd_reel(ctx, out)
    except rn.NotEnoughData as exc:
        print(f"shotq: not enough data: {exc}", file=sys.stderr)
        return rn.EXIT_NOT_ENOUGH
    except (io.ShotqIOError, RuleError) as exc:
        print(f"shotq: {exc}", file=sys.stderr)
        return rn.EXIT_BAD_INPUT


if __name__ == "__main__":
    sys.exit(main())
