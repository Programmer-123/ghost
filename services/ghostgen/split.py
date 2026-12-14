"""The fixed TUNE / SCORE split of the pro clips for ghostgen v2, by a hash of each clip's name. Owner: aryan.

Why it exists. v2 was designed after v1's results on all 705 usable pro swings had been seen, so those swings
cannot give v2 a fully clean test. The clips are therefore cut into two halves by a rule that looks at nothing
but each clip's name:

    key(clip) = sha256("ghostgen-v2-split|" + clip), as hex
    the clips with usable swings are sorted by key; the first half (rounded down) is TUNE, the rest SCORE

Both tracker slots of a two-player match clip are the same clip, so they always land in the same half. Every
design choice and setting of v2 is made on TUNE only. SCORE is run once, at the end, and reported whatever it
says. The salt and the rule are fixed in this file, which is committed on its own before any v2 score on real
data exists; git shows that order (see docs/frontier/GHOSTGEN.md, the v2 section).

    python -m ghostgen.split [--pro-dir DIR]     print both halves with their usable swings (counts only)

The command prints counts only: no error, no model, no score. The clips are REFERENCE data.
"""

from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

SALT = "ghostgen-v2-split|"
TUNE, SCORE = "TUNE", "SCORE"


def key(clip: str) -> str:
    """The clip's sort key: the sha256 of the salt and its name, as hex."""
    return hashlib.sha256((SALT + str(clip)).encode("utf-8")).hexdigest()


def halves(clips: list[str] | tuple[str, ...]) -> dict[str, str]:
    """Each clip -> TUNE or SCORE. The clips sorted by key; the first half (rounded down) is TUNE."""
    names = sorted(set(str(c) for c in clips), key=key)
    cut = len(names) // 2
    return {c: (TUNE if i < cut else SCORE) for i, c in enumerate(names)}


def clips_in(assignment: dict[str, str], half: str) -> list[str]:
    """The clips of one half, in key order."""
    if half not in (TUNE, SCORE):
        raise ValueError(f"a half is {TUNE} or {SCORE}, not {half!r}")
    return sorted((c for c, h in assignment.items() if h == half), key=key)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m ghostgen.split", description=__doc__.split("\n")[0])
    ap.add_argument("--pro-dir", help="the pro_shape folder (default data/processed/pro_shape)")
    args = ap.parse_args(argv)
    from ghostgen import io, prodata
    from ghostgen.basis import Basis

    root = Path(args.pro_dir) if args.pro_dir else io.PRO_DIR
    if not (root / "swings.json").is_file():
        print(f"ghostgen.split: no pro swings at {root}", file=sys.stderr)
        return 2
    data = prodata.load(root, Basis())
    usable = {name: c["usable"] for name, c in data.counts.items() if c["usable"] > 0}
    units = data.units(1)
    assignment = halves(list(usable))
    print(f"ghostgen.split: {len(usable)} clips with usable swings (REFERENCE pro clips, counts only; salt "
          f"{SALT!r})")
    for half in (TUNE, SCORE):
        names = clips_in(assignment, half)
        players = {u: len(v) for u, v in units.items() if v[0].clip in names}
        big = {u: n for u, n in players.items() if n >= prodata.MIN_UNIT}
        print(f"{half}: {len(names)} clips, {sum(usable[c] for c in names)} usable swings; "
              f"{len(big)} players with {prodata.MIN_UNIT} or more ({sum(big.values())} swings)")
        for c in names:
            slots = ", ".join(f"{u[len(c) + 1:] or 'one track'} {n}" for u, n in sorted(players.items())
                              if u == c or u.startswith(c + "-p"))
            print(f"    {c}: {usable[c]} usable ({slots}); key {key(c)[:10]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
