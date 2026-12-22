"""Pack v2 files ported from the spec seeds (report only, not wired into the product). Owner: aryan.

    squash_forehand_drive.json   seed/squash.json in the v2 schema
    tennis_serve.json            seed/tennis.json in the v2 schema
    cricket_fast_bowling.json    seed/cricket_bowling.json in the v2 schema (ECB load gate, no-verdict elbow rule)
    cricket_batting.json         seed/cricket_batting.json in the v2 schema (feed matching, shot selection)
    tennis_forehand.json         tennis.md's fh_drive on the squash kernel (grip and stance pick rules)
    badminton_clear.json         seed/badminton.json in the v2 schema (shuttle coefficients, watch-first timing)
    golf_7iron.json              seed/golf.json in the v2 schema (launch-monitor kit tier; no drag or lift number)
    boxing.json                  seed/boxing.json in the v2 schema (no flight; shadow and bag only; strict guards)

Nothing outside the strike package's own tests loads these, except the report-only services/cricketpack and
services/packdemo. Every cue is unsigned (LORE or a paraphrase), so none is shown as advice; every candidate rule
carries its tag; every coefficient its label, basis and source. The cricket, badminton, golf and boxing specs list
no candidate rules.
"""

from __future__ import annotations

from pathlib import Path

from strike.kernel.pack_v2 import PackV2, load_file

DIR = Path(__file__).resolve().parent
NAMES: tuple[str, ...] = ("squash_forehand_drive", "tennis_serve", "cricket_fast_bowling", "cricket_batting",
                          "tennis_forehand", "badminton_clear", "golf_7iron", "boxing")


def load(name: str) -> PackV2:
    """One ported pack by name."""
    if name not in NAMES:
        raise KeyError(f"no v2 pack {name!r}; there are {', '.join(NAMES)}")
    return load_file(DIR / f"{name}.json")


def all_packs() -> dict[str, PackV2]:
    return {n: load(n) for n in NAMES}


__all__ = ["DIR", "NAMES", "all_packs", "load"]
