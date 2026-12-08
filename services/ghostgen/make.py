"""python -m ghostgen.make: one generated ghost for one hit and one wanted change. Report only. Owner: aryan.

    python -m ghostgen.make --session NAME --hit ID --change hand_vs_front_foot_m=+0.05 [--change elbow_deg=-3]
                            [--out ghost.json] [--model PATH] [--sessions-dir DIR]

The ghost is the hit's own swing moved the smallest distance, in the player's own spread, that makes the
change, with bones at the player's own lengths. The gate may shrink the change, and says so. The file is a
swing in the repo's swing format, labelled PREDICTED (MOCK when the session is made up), with
"report_only": true. By default it goes to data/processed/frontier/ghostgen/<session>/<hit>-ghostgen.json.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from ghostgen import body, edit, io
from ghostgen import features as ft
from ghostgen.fit import fit_session
from ghostgen.model import GhostModel


def parse_changes(items: list[str]) -> dict[str, float]:
    out: dict[str, float] = {}
    for item in items:
        name, sep, value = item.partition("=")
        try:
            out[name.strip()] = float(value)
        except ValueError:
            sep = ""
        if not sep:
            raise edit.EditError(f"--change {item!r} is not understood: write it as name=+0.05, with a name from "
                                 f"{', '.join(ft.FEATURES)}")
    ft.check_names(list(out))
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m ghostgen.make", description=__doc__.split("\n")[0])
    ap.add_argument("--session", required=True)
    ap.add_argument("--hit", required=True, help="the hit id of the base swing")
    ap.add_argument("--change", action="append", required=True, help="feature=change, e.g. hand_vs_front_foot_m=+0.05")
    ap.add_argument("--out", help="where to write the ghost (default data/processed/frontier/ghostgen/<session>/)")
    ap.add_argument("--model", help="a model written by ghostgen.fit (default: that session's, else fitted now)")
    ap.add_argument("--sessions-dir", help="where the sessions are (default data/processed/sessions)")
    args = ap.parse_args(argv)
    sessions_dir = Path(args.sessions_dir) if args.sessions_dir else None
    try:
        changes = parse_changes(args.change)
        model_file = Path(args.model) if args.model else io.model_path(args.session)
        if model_file.is_file():
            model = GhostModel.from_dict(io.read_json(model_file))
            sess = io.load_session(args.session, sessions_dir)
        else:
            if args.model:
                raise io.GhostIOError(f"no model file at {model_file}: fit one with python -m ghostgen.fit")
            model, sess = fit_session(args.session, sessions_dir)
        if args.hit not in sess["swings"]:
            raise io.GhostIOError(f"hit {args.hit!r} is not a clean drive with a skeleton file in session "
                                  f"{args.session!r}. Some that are: {', '.join(list(sess['swings'])[:3])}")
        swing, t_hit = sess["swings"][args.hit]
        ghost = edit.make_ghost(model, body.prepare(swing, t_hit, model.basis, model.hand), swing, changes)
        path = io.write_json(args.out or io.ghost_path(args.session, args.hit), ghost.swing)
    except ValueError as exc:
        print(f"ghostgen.make: {exc}", file=sys.stderr)
        return 2
    lab = model.label
    print(f"ghostgen make   session {args.session}   hit {args.hit}   {lab}   report only")
    for name in ghost.asked:
        repo = ghost.repo.get(name)
        ruler = f", measure.body on the ghost: {repo}" if repo is not None else ""
        print(f"  {name}: asked {ghost.asked[name]:+.4g}, allowed {ghost.allowed[name]:+.4g}; base "
              f"{ghost.base[name]:.4g} -> ghost {ghost.reached[name]:.4g} ({lab}{ruler})")
    g = ghost.gate
    share = ("" if g["habit_share"] is None else
             f" (the F distribution puts it further out than {100 * g['habit_share']:.0f}% of new swings: not "
             "calibrated, P3 FAILs on real swings)")
    print(f"  habit: distance {g['habit_d2']:.2f} against a contour of {g['habit_contour']:.2f}{share}; base swing "
          f"{g['habit_d2_base']:.2f} ({lab})")
    for note in g["notes"]:
        print(f"  gate: {note}")
    if not ghost.converged:
        print("  WARNING: the solver did not reach the target features exactly; the numbers above are what it reached")
    print(f"  bones: within {ghost.bone_error_m:.1e} m of the player's own lengths")
    print(f"written: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
