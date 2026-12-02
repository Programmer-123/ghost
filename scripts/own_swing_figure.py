"""The own-swing ghost figure: the ghost's hitting-wrist path over the raw paths of the swings it averages.

Run from services/:

    python ../scripts/own_swing_figure.py --demo
    python ../scripts/own_swing_figure.py --session 2026-12-05 --fix turn_shoulders_more --size 8

--demo draws made-up swings (coach/own_swing.py demo_swing) and stamps the figure SYNTHETIC: it shows what
the figure will look like, never a result. Without --demo it reads the session's hit table, the player's
frozen baseline and the training days' skeleton files (data/processed/sessions/<session>/swings/<hit_id>.json),
takes the current block (the session's last block unless --block names one), finds the nearest training
swings to the fix and averages them. When the ghost falls back to the geometric edit it says why and draws
nothing.

Orange: what the player did (each similar swing, thin). Cyan: the ghost (their average, thick).
The figure goes to data/processed/own_swing/ (git-ignored); it writes nothing to results.json.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "services"))

import numpy as np  # noqa: E402

from coach import own_swing  # noqa: E402
from coach.baseline import for_table as baseline_for_table  # noqa: E402
from coach.hits import HitTableError, load_table  # noqa: E402
from coach.rules_fix import FixError, change_for  # noqa: E402
from physics.skeleton import ARM  # noqa: E402

OUT_DIR = ROOT / "data" / "processed" / "own_swing"
ORANGE, CYAN = "#FF8A3D", "#5BE7F0"


def wrist_paths(swings: dict[str, tuple[dict, float | None]], hand: str) -> list[np.ndarray]:
    wr = ARM[hand]["wr"]
    return [own_swing.align(s, tc)[0][:, wr] for s, tc in swings.values()]


def draw(paths: list[np.ndarray], ghost: np.ndarray, contact: int, hand: str, title: str, stamp: str,
         out: Path) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    wr = ARM[hand]["wr"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.6), facecolor="#0b0d10")
    views = (("from the side", 2, 1, "forward (m)", "up (m)"), ("from above", 0, 2, "across (m)", "forward (m)"))
    for ax, (name, a, b, xl, yl) in zip(axes, views):
        ax.set_facecolor("#0b0d10")
        for p in paths:
            ax.plot(p[:, a], p[:, b], color=ORANGE, alpha=0.45, lw=1)
        ax.plot(ghost[:, wr, a], ghost[:, wr, b], color=CYAN, lw=3)
        ax.plot([ghost[contact, wr, a]], [ghost[contact, wr, b]], "o", color=CYAN, ms=7)
        ax.set_title(f"Hitting wrist, {name}", color="white", fontsize=11)
        ax.set_xlabel(xl, color="#c8cdd4")
        ax.set_ylabel(yl, color="#c8cdd4")
        ax.tick_params(colors="#c8cdd4")
        for sp in ax.spines.values():
            sp.set_color("#3a3f47")
        ax.set_aspect("equal", adjustable="datalim")
    fig.suptitle(title, color="white", fontsize=12)
    fig.text(0.01, 0.01, f"{stamp}   orange: each similar swing the player played   cyan: the ghost, their "
             "average (dot = contact)", color="#c8cdd4", fontsize=8)
    fig.tight_layout(rect=(0, 0.04, 1, 0.94))
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)
    return out


def demo(out: Path, n: int = 8, seed: int = 7) -> Path:
    rng = np.random.default_rng(seed)
    swings = {}
    for i in range(n):
        tc = 0.45 + 0.013 * i
        swings[f"demo-{i:03d}"] = (own_swing.demo_swing(rng, f"demo-{i:03d}", t_contact_s=tc,
                                                         timing_jitter_s=float(rng.normal(0, 0.004)),
                                                         arc_jitter_deg=4.0, drop_jitter=0.06), tc)
    avg = own_swing.average_swing(swings, "R")
    return draw(wrist_paths(swings, "R"), avg.P, avg.swing["contactFrame"], "R",
                f"{own_swing.REAL} of {n} swings (SYNTHETIC)", "SYNTHETIC (made-up swings, not a result)", out)


def real(session: str, fix: str, size: float, block: str | None, out: Path) -> Path | None:
    table = load_table(session)
    if table.mock:
        raise HitTableError(f"no hit table for session {session}: the MOCK table has no skeleton files")
    block = block or str(table.rows[-1].get("block"))
    current = [r for r in table.rows if str(r.get("block")) == block]
    if not current:
        raise HitTableError(f"session {session} has no block {block}")
    ch = change_for(fix, size)
    built = own_swing.build_ghost(ch.column, ch.delta, table, current, baseline_for_table(table))
    if built["ghost"] != own_swing.REAL:
        print(f"{own_swing.GEOMETRIC}: {built['why']}. No figure drawn.")
        return None
    hand = "L" if str(table.geometry.hand).lower().startswith("l") else "R"
    swings = {}
    for r in built["neighbours"].rows:
        s = own_swing.load_swing(r)
        if s is not None:
            swings[str(r["hit_id"])] = (s, r.get("t_contact_s"))
    avg = built["averaged"]
    return draw(wrist_paths(swings, hand), avg.P, avg.swing["contactFrame"], hand,
                f"{own_swing.REAL} for {fix} {size:g} ({len(swings)} of the player's swings)",
                f"MEASURED skeletons, session {session}, block {block}", out)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--demo", action="store_true", help="made-up swings, stamped SYNTHETIC")
    ap.add_argument("--session")
    ap.add_argument("--fix")
    ap.add_argument("--size", type=float)
    ap.add_argument("--block")
    ap.add_argument("--out", type=Path)
    a = ap.parse_args(argv)
    if a.demo:
        path = demo(a.out or OUT_DIR / "own_swing_demo.png")
        print(f"wrote {path} (SYNTHETIC)")
        return 0
    if not (a.session and a.fix and a.size):
        ap.error("give --demo, or --session, --fix and --size")
    try:
        path = real(a.session, a.fix, a.size, a.block, a.out or OUT_DIR / f"{a.session}-{a.fix}-{a.size:g}.png")
    except (HitTableError, FixError, own_swing.OwnSwingError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if path is not None:
        print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
