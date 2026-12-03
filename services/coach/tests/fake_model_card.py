"""A stand-in for Claude's model-card session (coach/model_card.py): for the tests, and for the evidence
page's fixture. No API, no key and no sandbox.

The scripts below are never run. Each one's "result" is made up (MOCK), and it goes through the real session:
the real number checker, write_model_card with its refusals, and the real writer of the card and of its JSON.
So the fixture is exactly what `python -m coach.model_card --mock` writes beside a MOCK card, for this card.

    python -m coach.tests.fake_model_card      # from services/: rewrite tests/fixtures/evidence/results-model_card.json

services/coach/tests/test_model_card_results.py fails when that file is not what this module makes, so the page's
fixture can't drift from what the script writes.
"""

from __future__ import annotations

import json
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from unittest import mock

from coach import analysis as an
from coach.hits import REPO_ROOT, HitTable, load_mock
from coach.model_card import RESULTS_KEY, ModelCardSession
from coach.tools import ToolContext

FIXTURE = REPO_ROOT / "tests" / "fixtures" / "evidence" / "results-model_card.json"
HELD_OUT = "2026-12-06-data2"  # what a real session's runs say they left out

# (purpose, the script, what it "returned"). Made-up numbers on the MOCK table's 23 clean drives in 3 blocks.
RUNS: list[tuple[str, str, dict[str, Any]]] = [
    ("columns check: how many clean drives, how many blocks, which columns are mostly empty",
     "d = hits[hits.clean & (hits.event == 'drive')]\n"
     "result = {'n_clean_drives': int(len(d)), 'n_blocks': int(d.block.nunique()),\n"
     "          'empty_rows': {c[:-4]: int(d[c].isna().sum()) for c in ('shoulder_turn_deg', 'elbow_deg')}}\n",
     {"n_clean_drives": 23, "n_blocks": 3, "empty_rows": {"shoulder_turn": 5, "elbow": 0}}),
    ("(a) leave one block out, ridge against predict-the-average, 1,000-shuffle null for each outcome",
     "# ridge on the body and watch columns at contact, each block held out in turn\n"
     "result = lobo_with_shuffles(hits, outcomes=('speed_launch_mps', 'wall_y_m', 'wall_x_m'), shuffles=1000)\n",
     {"n_clean_drives": 23, "n_blocks": 3, "n_shuffles": 1000,
      "speed_launch_mps": {"model_rmse_mps": 1.94, "average_rmse_mps": 2.61, "p_value": 0.004},
      "wall_y_m": {"model_rmse_m": 0.212, "average_rmse_m": 0.243, "p_value": 0.09},
      "wall_x_m": {"model_rmse_m": 0.311, "average_rmse_m": 0.288, "p_value": 0.62}}),
    ("(b) camera only against watch only against both, same folds",
     "result = {o: {k: lobo_rmse(hits, o, cols) for k, cols in SETS.items()} for o in OUTCOMES}\n",
     {"speed_launch_mps": {"camera_rmse_mps": 2.31, "watch_rmse_mps": 2.08, "both_rmse_mps": 1.94},
      "wall_y_m": {"camera_rmse_m": 0.229, "watch_rmse_m": 0.221, "both_rmse_m": 0.212},
      "wall_x_m": {"camera_rmse_m": 0.301, "watch_rmse_m": 0.334, "both_rmse_m": 0.311}}),
    ("(c) within a block: roll rate at contact against the size of the wall-height miss",
     "g = d.groupby('block')\n"
     "x = d.roll_rate_dps - g.roll_rate_dps.transform('mean')\n"
     "y = (d.wall_y_m - g.wall_y_m.transform('mean')).abs()\n"
     "result = {'r': float(np.corrcoef(x, y)[0, 1]), 'p_value': shuffle_p(x, y, 1000), 'n_hits': int(len(d))}\n",
     {"r": -0.118, "p_value": 0.58, "n_hits": 23, "n_shuffles": 1000}),
    ("(d) which outcome's 80% range is widest",
     "result = {o: {'range_width_m': width80(hits, o)} for o in ('wall_y_m', 'wall_x_m')} | {'range_pct': 80}\n",
     {"range_pct": 80, "wall_y_m": {"range_width_m": 0.52}, "wall_x_m": {"range_width_m": 0.74},
      "widest": "wall_x_m"}),
    ("(d) clean drives and wall-side scatter in each block",
     "result = {b: {'n_clean': int(len(g)), 'wall_x_sd_m': float(g.wall_x_m.std())} for b, g in d.groupby('block')}\n",
     {"late": {"n_clean": 7, "wall_x_sd_m": 0.34}, "normal": {"n_clean": 8, "wall_x_sd_m": 0.19},
      "retest": {"n_clean": 8, "wall_x_sd_m": 0.27}}),
]

CARD = """# Model card: one player's forehand drives (MOCK)

MOCK data: made-up hits for building the tools, not measurements. The table has 23 clean drives in 3 blocks, \
from one session. `shoulder_turn_deg` is empty in 5 of 23 clean drives, so it is the weakest camera column here.

## (a) Which outcomes beat predict-the-average

Only ball speed does.

| Outcome | Model error | Predict-the-average error | Shuffle p |
|---|---|---|---|
| Ball speed | 1.9 m/s | 2.6 m/s | 0.004 |
| Wall height | 0.21 m | 0.24 m | 0.09 |
| Wall side | 0.31 m | 0.29 m | 0.62 |

Wall height is close, but its shuffle p is 0.09, so it does **not** count as beating the average. Wall side is no \
better than guessing the average.

### How it was tested

Ridge regression on the body and watch columns at contact, each block held out in turn, against 1,000 shuffles \
of the outcome on the same folds.

## (b) Camera only, watch only, or both

| Outcome | Camera only | Watch only | Both |
|---|---|---|---|
| Ball speed | 2.3 m/s | 2.1 m/s | 1.9 m/s |
| Wall height | 0.23 m | 0.22 m | 0.21 m |
| Wall side | 0.30 m | 0.33 m | 0.31 m |

- For ball speed the watch alone does nearly as well as both.
- For wall side the watch adds nothing: camera only is the best of the three.

## (c) Roll rate and the wall-height miss

Within a block, the forearm's roll rate at contact does not predict the size of the wall-height miss: \
r = -0.12 over 23 hits, shuffle p = 0.58. That is a null result on this data.

## (d) Which blocks to repeat

The widest 80% range is wall side, 0.74 m wide; wall height's is 0.52 m.

- Repeat the *late* block first: it has the fewest clean drives (7 clean drives) and the widest wall-side scatter \
(0.34 m).
- Then the *retest* block (8 clean drives, 0.27 m).

## What it cannot predict

- **Wall side.** The model is no better than predict-the-average (shuffle p = 0.62), so no promise about a \
sideways change is backed by these hits.
- **Wall height from the forearm's roll rate alone.** The within-block link is a null result (p = 0.58).
- **Anything but one player's self-fed forehand straight drives.** No rally ball, no backhand and no other player \
is in the table.
- **Another day.** Every run used one session, so nothing here says the fit carries over to a new day.
"""

RUN_CLOCK = datetime(2026, 12, 7, 10, 30, tzinfo=timezone.utc)


def clock() -> datetime:
    return datetime(2026, 12, 7, 10, 42, tzinfo=timezone.utc)


def fake_run_analysis(code: str, purpose: str, table: HitTable, *, include_held_out: bool = False,
                      **_: Any) -> dict[str, Any]:
    """Stands in for coach.analysis.run_analysis: the same record, with the made-up result, and nothing run or
    saved. A script not in RUNS "returns" the dict in its own first line, after "# result: "."""
    results = {c: r for _, c, r in RUNS}
    order = [c for _, c, _ in RUNS]
    if code in results:
        result, n = results[code], order.index(code)
    elif code.startswith("# result: "):
        result, n = json.loads(code.splitlines()[0].removeprefix("# result: ")), len(order)
    else:
        raise an.AnalysisError("the code failed: not one of the fake session's scripts")
    sha = an.code_hash(code)
    base = "data/processed/mock/analysis" if table.mock else "runs/analysis"
    return {
        "hash": sha, "purpose": " ".join(str(purpose).split()), "label": "MOCK" if table.mock else "MEASURED",
        "player": table.player, "sessions": [table.session], "held_out_sessions": [] if table.mock else [HELD_OUT],
        "held_out_included": bool(include_held_out), "rows": len(table.rows), "seconds": 0.5, "result": result,
        "stdout": "", "ran_at": RUN_CLOCK.replace(minute=30 + n).isoformat(timespec="seconds"),
        "saved": f"{base}/{RUN_CLOCK.replace(minute=30 + n):%Y%m%d-%H%M%S}-{sha[:12]}",
    }


@contextmanager
def no_sandbox() -> Iterator[None]:
    """While this is open, run_analysis gives the made-up results instead of running anything."""
    with mock.patch.object(an, "run_analysis", fake_run_analysis):
        yield


def context(tmp: Path, table: HitTable | None = None) -> ToolContext:
    """A tool context that reads and writes nothing outside tmp."""
    return ToolContext(table=table or load_mock(), trials_dir=tmp / "trials", players_dir=tmp / "players",
                       baselines_dir=tmp / "baselines", sessions_dir=tmp / "sessions", clock=clock, baseline=None,
                       blind=False, vision=False, vision_mode="advise", analysis=True, own_swing=False)


def play(session: ModelCardSession, card: str = CARD) -> dict[str, Any]:
    """What Claude does in a session: run every script, then write the card."""
    for purpose, code, _ in RUNS:
        session.run_analysis(code, purpose)
    return session.write_model_card(card)


def build() -> dict[str, Any]:
    """The JSON the script writes beside a MOCK card, for this session. The card's own path is given as the
    --mock one, since the card here goes to a scratch folder."""
    with tempfile.TemporaryDirectory(prefix="ghost-fake-card-") as tmp, no_sandbox():
        out = Path(tmp) / "model-card.md"
        session = ModelCardSession(context(Path(tmp)), out_path=out, clock=clock)
        play(session)
        made = json.loads(out.with_suffix(".json").read_text(encoding="utf-8"))
    made[RESULTS_KEY]["card"] = "data/processed/mock/model-card.md"
    return made


def main() -> int:
    FIXTURE.write_text(json.dumps(build(), indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {FIXTURE}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
