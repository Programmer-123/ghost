"""python -m simbody --obp <openbiomechanics clone> --full-sig <folder with landmarks.csv> --part dev|test --out x.json

Owner: aryan. Report only. The dev run saves the group's muscles; the test run needs them.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .data import load
from .evaluate import build, judge


def main() -> None:
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("--obp", type=Path, required=True)
    a.add_argument("--full-sig", type=Path, required=True)
    a.add_argument("--part", choices=("dev", "test"), required=True)
    a.add_argument("--prior", type=Path, help="the dev run's output (needed for test)")
    a.add_argument("--out", type=Path, required=True)
    n = a.parse_args()
    if n.out.exists():
        a.error(f"{n.out} exists already: the test is run once")
    if n.part == "test" and not n.prior:
        a.error("the test run takes the group's muscles from the dev run: pass --prior")
    prior = np.array(json.loads(n.prior.read_text())["group_muscles"]) if n.prior else None
    players, prior, table = build(load(n.obp, n.full_sig, n.part), prior)
    out = judge(players, table) | {"part": n.part, "group_muscles": [float(v) for v in prior]}
    n.out.write_text(json.dumps(out, indent=1))
    np.savez(n.out.with_suffix(".npz"), **vars(table), size=[p.size for p in players],
             mean_speed=[p.mean_speed for p in players])
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
