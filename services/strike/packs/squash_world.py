"""The squash pack's synthetic world: model/synthetic.py's made-up session, and simulated players (MOCK). Owner: aryan.

    session   model/synthetic.py's session(seed, null, per_block), each row turned into a strike by the adapter
    player    one simulated player for the fix search's check: model/synthetic.py's session to train on (one per
              seed, so a seed is one player who can hit all four faults, as in the blind trial), then the blind
              trial's baseline balls (coach/trial_design.py's BASELINE_BALLS) with one of its four faults (late,
              early, open, closed). A fault is the shift model/synthetic.py's block of that name makes, drawn
              with that file's spreads, launch rule and noise, and flown to the front wall by coach/rules_fix.py.
              The target is where the normal swing lands (every feature at its block mean, from the hitting spot),
              so the fault is the only thing wrong. The planted fix is the one the blind trial counts as naming the
              fault (FAULT_FIXES), read as a column and a direction through FIX_COLUMNS.
    truth     the same rules with no noise: the world's own outcomes for any features (the oracle check)

Every number is MOCK.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from types import SimpleNamespace
from typing import Any

import numpy as np

from acoustic.geometry import geometry_from_dict
from coach.hit_table import HIT_TABLE_COLUMNS
from coach.rules_fix import FIX_COLUMNS, contact_point, fly_to_front_wall
from coach.trial_design import BASELINE_BALLS, FAULT_CONDITIONS, FAULT_FIXES
from model import synthetic
from strike.kernel.event import MOCK, StrikeError, StrikeEvent
from strike.kernel.pack import SimPlayer, Target

# model/synthetic.py draws each hit's contact_x_m and contact_z_m around the hitting spot with these spreads (m).
CONTACT_SPREAD_M = {"contact_x_m": 0.1, "contact_z_m": 0.15}


class SquashWorld:
    """model/synthetic.py as a pack's world. to_event and target come from the pack (packs/squash.py)."""

    candidates: tuple[str, ...] = FAULT_CONDITIONS
    faults: tuple[str, ...] = FAULT_CONDITIONS

    def __init__(self, to_event: Callable[[dict[str, Any], str], StrikeEvent],
                 target: Callable[[float, float], Target], features: Sequence[str],
                 kept: dict[int, list[StrikeEvent]] | None = None) -> None:
        self.to_event = to_event
        self.target = target
        self.features = tuple(features)
        self.kept = kept  # seed -> training session, when the caller passes a dict to keep them in
        self.geometry = geometry_from_dict(synthetic.INFO)
        spot = synthetic.INFO["hitting_spot"]
        self.spot = {"contact_x_m": float(spot["from_forehand_wall_m"]),
                     "contact_z_m": float(spot["from_front_wall_m"])}

    def session(self, seed: int, null: bool = False, per_block: int | None = None) -> list[StrikeEvent]:
        table = synthetic.session(seed=seed, null=null, **({} if per_block is None else {"per_block": per_block}))
        return [self.to_event(r, table.data_label) for r in table.rows]

    def player(self, seed: int, fault: str) -> SimPlayer:
        if fault not in self.candidates:
            raise StrikeError(f"the squash world can't plant {fault!r}; it can plant {', '.join(self.candidates)}")
        rng = np.random.default_rng([seed, 1 + self.candidates.index(fault)])
        strikes = [self.to_event(r, MOCK) for r in self._rows(fault, seed, rng)]
        normal = {c: m for c, (m, _) in synthetic.BASE.items()}
        wall = self._fly(normal, self.spot)
        column, sign = FIX_COLUMNS[FAULT_FIXES[fault][0]]
        return SimPlayer(fault=fault, planted=(str(column), 1 if sign > 0 else -1), training=self._training(seed),
                         strikes=strikes, target=self.target(wall["wall_x_m"], wall["wall_y_m"]), truth=self.truth)

    def _training(self, seed: int) -> list[StrikeEvent]:
        """The player's session: one per seed, the same whatever the fault, like one player in the blind trial."""
        if self.kept is None:
            return self.session(seed)
        if seed not in self.kept:
            self.kept[seed] = self.session(seed)
        return self.kept[seed]

    def _fly(self, f: dict[str, float], contact: dict[str, Any], noise: tuple[float, float, float] = (0, 0, 0)
             ) -> dict[str, float]:
        sp, el, az = (a + b for a, b in zip(synthetic.launch_for(f), noise))
        row = {**contact, "contact_height_m": f["contact_height_m"]}
        p = fly_to_front_wall(contact_point(SimpleNamespace(geometry=self.geometry), row), sp, el, az)
        return {"speed_launch_mps": float(sp), "launch_elev_deg": float(el), "launch_dir_deg": float(az),
                "wall_y_m": float(p[1]), "wall_x_m": float(self.geometry.forehand_x(p[0]))}

    def _rows(self, fault: str, seed: int, rng: np.random.Generator) -> list[dict[str, Any]]:
        shift = synthetic.BLOCKS[fault]
        rows = []
        for i in range(1, BASELINE_BALLS + 1):
            f = {c: float(rng.normal(m + shift.get(c, 0.0), s)) for c, (m, s) in synthetic.BASE.items()}
            noise = tuple(float(rng.normal(0, synthetic.NOISE[k])) for k in ("speed", "elev", "dir"))
            contact = {c: float(rng.normal(self.spot[c], s)) for c, s in CONTACT_SPREAD_M.items()}
            row: dict[str, Any] = {c: None for c in HIT_TABLE_COLUMNS}
            row.update(f)
            row.update(contact)
            row.update({"hit_id": f"mock-trial-{seed}-{fault}-{i}", "session": synthetic.SESSION,
                        "player_id": "player1", "block": f"trial-{fault}", "hit_no": 1000 + i, "event": "drive",
                        "clean": True, "flags": ""})
            row.update(self._fly(f, contact, noise))
            rows.append(row)
        return rows

    def truth(self, strikes: list[StrikeEvent], X: np.ndarray) -> dict[str, np.ndarray]:
        """The noiseless ball for each strike at these features, from the strike's own contact point."""
        out: dict[str, list[float]] = {"speed_launch_mps": [], "wall_y_m": [], "wall_x_m": []}
        for e, x in zip(strikes, X):
            f = dict(zip(self.features, (float(v) for v in x)))
            contact = {c: e.extras.get(c) for c in CONTACT_SPREAD_M}
            ball = self._fly(f, contact)
            for c in out:
                out[c].append(ball[c])
        return {c: np.array(v) for c, v in out.items()}


__all__ = ["CONTACT_SPREAD_M", "SquashWorld"]
