"""The coachmodel command line: simulate players, run the bake-off, print a what-if card, check for TabPFN.
Owner: aryan.

    python -m coachmodel simulate --pack wall_drive --players 3 [--seed S] [--json PATH]
    python -m coachmodel bakeoff --quick|--full [--out DIR] [--json PATH] [--seed S] [--procs N]
    python -m coachmodel card --pack wall_drive --player-seed S [--weights DIR]
    python -m coachmodel tabpfn-check
    python -m coachmodel zoo --quick|--full [--out DIR] [--json PATH] [--seed S] [--procs N] [--net-threads N]
                             [--resume DIR]
    python -m coachmodel zoo --add-transfer RUN_DIR [--json PATH] [--procs N] [--net-threads N]
    python -m coachmodel zoo --add-review RUN_DIR [--json PATH] [--procs N]

Files go only where --out or --json says (default: a new folder under data/processed/frontier/coachmodel/).
Every number printed is MOCK: simulated players, ASSUMED constants.
"""

from __future__ import annotations

import argparse
import json
import sys

import numpy as np

from coachmodel import io
from coachmodel import params as P


def cmd_simulate(a: argparse.Namespace) -> int:
    from coachmodel import features as F
    from coachmodel import sim
    from coachmodel.packs import make_named_pack, prior
    pack = make_named_pack(a.pack)
    out = {"label": P.MOCK, "report_only": True, "pack": a.pack, "physics": pack.physics, "V0": pack.V0,
           "shared_slots": [P.SLOTS[j] for j in np.flatnonzero(pack.shared)], "players": []}
    print(f"{a.pack} ({pack.physics} tail, V0 {pack.V0:g} m/s), shared-rule slots: {', '.join(out['shared_slots'])}"
          " (MOCK)")
    for i in range(a.players):
        level = P.LEVELS[i % 3]
        pl, dr = sim.make_player(pack, (a.seed, P.PURPOSE["simulate"], i), "nominal", level, P.N_MC_TEST)
        tr = sim.truth(pack, pl, dr)
        sh = sim.observed_baseline(pack, pl)
        pf = F.player_features(F.Observed(sh, pl.z, pl.level, sim.r_obs(pl), prior(pack)))
        best = np.argsort(-tr.G)[:3]
        rec = {"player": i, "level": pl.level, "kappa_hidden": round(pl.kappa, 3),
               "faults_hidden_nu": {P.SLOTS[j]: round(float(pl.faults[j]), 2) for j in np.flatnonzero(pl.faults)},
               "observed_speed_mps": round(float(sh.v.mean()), 2),
               "observed_score_mean": round(float(sh.score.mean()), 2),
               "observed_score_sd": round(pf.score_sd, 3), "observed_in_rate": round(float(sh.inn.mean()), 3),
               "true_best": [{"cue": sim.cand_text(int(c)), "G": round(float(tr.G[c]), 3),
                              "pts": round(float(tr.pts[c]), 3)} for c in best],
               "share_harmful": round(float((tr.G < -P.HARM_DELTA).mean()), 3)}
        out["players"].append(rec)
        print(f"player {i} ({pl.level}, kappa {pl.kappa:.2f} hidden): speed {rec['observed_speed_mps']} m/s, score "
              f"{rec['observed_score_mean']} +- {rec['observed_score_sd']} pts, in-rate {rec['observed_in_rate']}")
        print(f"  hidden faults (nu): {rec['faults_hidden_nu'] or 'none'}; {100 * rec['share_harmful']:.0f}% of the 64 "
              "cues are harmful")
        for b in rec["true_best"]:
            print(f"  true best: {b['cue']:28s} G {b['G']:+.3f} own-SD ({b['pts']:+.3f} pts)")
    if a.json:
        print(f"wrote {io.write_json(a.json, out)}")
    return 0


def cmd_bakeoff(a: argparse.Namespace) -> int:
    from coachmodel import bakeoff
    if a.quick == a.full:
        raise P.CoachModelError("give exactly one of --quick or --full")
    r = bakeoff.run("quick" if a.quick else "full", a.seed, a.out, a.json, a.procs)
    return 0 if r["bars"] else 1


def cmd_zoo(a: argparse.Namespace) -> int:
    """Phase 2, the architecture zoo (ZOO.md)."""
    from coachmodel import zoo
    if a.add_transfer:
        zoo.add_transfer(a.add_transfer, procs=a.procs, net_threads=a.net_threads, json_path=a.json)
        return 0
    if a.add_review:
        from coachmodel import zoo_review
        zoo_review.add_review(a.add_review, procs=a.procs, json_path=a.json)
        return 0
    if a.quick == a.full:
        raise P.CoachModelError("give exactly one of --quick or --full")
    r = zoo.run("quick" if a.quick else "full", a.seed, a.out, a.json, a.procs, resume=a.resume,
                net_threads=a.net_threads)
    return 0 if r["bars"] else 1


def cmd_card(a: argparse.Namespace) -> int:
    from coachmodel import baselines as B
    from coachmodel import card as C
    from coachmodel import decide as D
    from coachmodel import protocol as L
    from coachmodel.data import generate
    from coachmodel.packs import make_named_pack
    from coachmodel.bakeoff import load_net
    net = load_net()
    if net is None:
        raise P.CoachModelError("the card needs the trained network, and torch is not installed here")
    wdir = a.weights or io.latest_weights(a.pack)
    pred = net.NetPredictor.from_bytes(io.read_bytes(f"{wdir}/specialist_{a.pack}.pt"))
    pack = make_named_pack(a.pack)
    w = generate(a.pack, [pack], [(0, (a.player_seed, P.PURPOSE["card"]), None)], "nominal", P.N_MC_TEST, "test",
                 True, procs=1)
    x = B.make_inputs(w, ctx="k0")
    h = pred.forecast(x)
    g = D.guards(L.guard_inputs(w, np.arange(1)))
    cand, decision = C.first_decision(x, h, 0, g)
    card = C.make_card(x, h, 0, cand, g, decision, truth_G=float(w.G[0, cand]))
    print(json.dumps(io.jsonable(card), indent=1))
    return 0


def cmd_tabpfn(a: argparse.Namespace) -> int:
    import importlib.util
    from pathlib import Path
    if importlib.util.find_spec("tabpfn") is None:
        print("TABPFN NOT RUN: the tabpfn package is not installed (nothing is ever downloaded)")
        return 0
    found = [p for d in (Path.home() / ".cache" / "tabpfn", Path.home() / ".tabpfn") if d.is_dir()
             for p in d.glob("*.ckpt")]
    if not found:
        print("TABPFN NOT RUN: tabpfn is installed but no local weights (*.ckpt) were found; nothing is downloaded")
        return 0
    from tabpfn import TabPFNRegressor
    from coachmodel import baselines as B
    from coachmodel import data
    from coachmodel import metrics as M
    sizes = P.SIZES["quick"]
    w = data.specialist("wall_drive", sizes, a.seed, procs=1)
    tw = data.test_world("wall_drive", sizes, a.seed, procs=1)
    X, y, _, _, _ = B.train_rows(w, np.flatnonzero(w.split != 2), a.seed)
    keep = np.random.default_rng([a.seed, P.PURPOSE["fit"], 9]).choice(len(y), min(5000, len(y)), replace=False)
    model = TabPFNRegressor(model_path=str(found[0])).fit(X[keep], y[keep])
    Xt = B.tab_rows(B.make_inputs(tw, ctx="k0"))
    mu = model.predict(Xt).reshape(len(tw), P.N_CAND)
    print(f"TABPFN (MOCK, quick sizes, <= 5000 rows): MAE of the mean {np.abs(mu - tw.G).mean():.4f}; "
          f"no-change MAE {np.abs(tw.G).mean():.4f}; CRPS not computed (no variance head)")
    _ = M
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m coachmodel", description="The coach-model prototype (report only).")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("simulate")
    s.add_argument("--pack", default="wall_drive", choices=P.NAMED_PACKS)
    s.add_argument("--players", type=int, default=3)
    s.add_argument("--seed", type=int, default=P.SEED_DEFAULT)
    s.add_argument("--json")
    s.set_defaults(func=cmd_simulate)
    s = sub.add_parser("bakeoff")
    s.add_argument("--quick", action="store_true")
    s.add_argument("--full", action="store_true")
    s.add_argument("--out")
    s.add_argument("--json")
    s.add_argument("--seed", type=int, default=P.SEED_DEFAULT)
    s.add_argument("--procs", type=int, default=4)
    s.set_defaults(func=cmd_bakeoff)
    s = sub.add_parser("card")
    s.add_argument("--pack", default="wall_drive", choices=P.NAMED_PACKS)
    s.add_argument("--player-seed", type=int, required=True)
    s.add_argument("--weights")
    s.set_defaults(func=cmd_card)
    s = sub.add_parser("zoo")
    s.add_argument("--quick", action="store_true")
    s.add_argument("--full", action="store_true")
    s.add_argument("--out")
    s.add_argument("--json")
    s.add_argument("--seed", type=int, default=P.SEED_DEFAULT)
    s.add_argument("--procs", type=int, default=4)
    s.add_argument("--resume", help="a previous zoo run folder whose models/ to reuse")
    s.add_argument("--add-transfer", metavar="RUN_DIR",
                   help="add the generalist transfer rows of the validated variants to a finished zoo run")
    s.add_argument("--add-review", metavar="RUN_DIR",
                   help="add the reviewer's post-hoc rows (strict keep rule, paired differences, the phase-1 bars "
                        "read for every model) to a finished run")
    s.add_argument("--net-threads", type=int, default=None,
                   help="torch threads while training networks (default --procs; trees and scoring use --procs)")
    s.set_defaults(func=cmd_zoo)
    s = sub.add_parser("tabpfn-check")
    s.add_argument("--seed", type=int, default=P.SEED_DEFAULT)
    s.set_defaults(func=cmd_tabpfn)
    a = ap.parse_args(argv)
    try:
        return a.func(a)
    except P.CoachModelError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
