"""python -m ghostgen.fit: fit one player's swing model from a session's swings. Report only. Owner: aryan.

    python -m ghostgen.fit --session NAME [--out PATH] [--sessions-dir DIR]

Reads the session's clean drives and their skeleton files, fits the model (rank by held-out likelihood) and
writes it as JSON, by default to data/processed/frontier/ghostgen/<session>/model.json (git-ignored). The
coach, the trial runner and the measuring code never read that file.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

from ghostgen import body, io
from ghostgen import features as ft
from ghostgen.basis import Basis
from ghostgen.model import GhostModel, ModelError, fit_model


def fit_session(session: str, sessions_dir: Path | None = None, basis: Basis | None = None) -> tuple[GhostModel,
                                                                                                    dict[str, Any]]:
    """(the session's model, the loaded session). Raises a ValueError subclass, saying why, when it can't."""
    basis = basis or Basis()
    sess = io.load_session(session, sessions_dir)
    preps, left = [], list(sess["left_out"])
    mock = bool(sess["table"].mock)
    for hid, (swing, t_hit) in sess["swings"].items():
        mock = mock or bool((swing.get("metadata") or {}).get("synthetic"))
        try:
            preps.append(body.prepare(swing, t_hit, basis, sess["hand"]))
        except body.BodyError as exc:
            left.append((hid, str(exc)))
    if not preps:
        raise ModelError(f"session {session!r} has no clean drive with a usable skeleton file "
                         f"({len(sess['swings'])} files found). Build the session's skeletons first (measure.build)")
    model = fit_model(preps, basis, sess["hand"], sess["height_m"], mock=mock, session=session, left_out=left)
    return model, sess


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m ghostgen.fit", description=__doc__.split("\n")[0])
    ap.add_argument("--session", required=True, help="the session's name (a folder under data/processed/sessions)")
    ap.add_argument("--out", help="where to write the model (default "
                                  "data/processed/frontier/ghostgen/<session>/model.json)")
    ap.add_argument("--sessions-dir", help="where the sessions are (default data/processed/sessions)")
    args = ap.parse_args(argv)
    try:
        model, _ = fit_session(args.session, Path(args.sessions_dir) if args.sessions_dir else None)
        path = io.write_json(args.out or io.model_path(args.session), model.to_dict())
    except ValueError as exc:
        print(f"ghostgen.fit: {exc}", file=sys.stderr)
        return 2
    lab = model.label
    print(f"ghostgen fit   session {args.session}   {lab}   report only")
    print(f"swings used: {model.factor.n}   left out: {len(model.left_out)}   rank: {model.factor.q} "
          f"(held-out likelihood)   habit contour: {model.contour:.2f} at {100 * model.gate_level:.0f}%")
    for name in ft.FEATURES:
        if name in model.own_range:
            lo, hi = model.own_range[name]
            print(f"  own range {name}: {lo:.4g} to {hi:.4g} ({lab}, each swing's own frames on the player's bones)")
    print(f"written: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
