"""The squash pack: the hit table as strikes, without loss, and today's features, outcomes and target. Owner: aryan.

Nothing here restates today's squash code; it points at it:

    features   coach/hit_table.py's FEATURE_COLUMNS (the model's nine), each the watch's or the camera's (WATCH,
               BODY). A feature is changeable when a fix in coach/rules_fix.py's FIX_COLUMNS moves it, in that
               fix's direction, with physics/ghost.py's largest edit, model/fix.py's smallest change and the
               trial's plain-words cue (coach/trial_run.py's CODE_CUES)
    outcomes   coach/hit_table.py's OUTCOME_COLUMNS: ball speed, wall height, wall sideways
    target     the miss distance on the front wall in cm, from the session's target (model/fix.py's gain)
    gates      a drive, and clean (model/data.py's select_rows)
    left out   a feature a session left out on purpose (coach/hit_table.py LEFT_OUT: hand speed in a 4K60 session) is
               left out for every strike given with it (features_for), as model/data.py's dataset does: the features
               every strike has, never filled in
    blocks     the data day's ten blocks (model/synthetic.py's BLOCKS)
    world      model/synthetic.py's made-up session and the blind trial's four faults (squash_world.py, MOCK)

The adapter moves values and never converts them: hit_id, player_id, session, block and t_contact_s become the
typed fields; the nine features, the three outcomes and the quality flags (with event) their own dicts; every other
column goes to extras, and the row's column order to fields. So None stays None and NaN stays NaN.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import numpy as np

from acoustic.geometry import Geometry, geometry_from_dict
from coach.hit_table import FEATURE_COLUMNS, OUTCOME_COLUMNS, QUALITY, WATCH, unit_of
from coach.hits import HitTable, features_left_out
from coach.rules_fix import FIX_COLUMNS
from coach.trial_run import CODE_CUES, CONDITION_SCREEN
from model import synthetic
from model.fix import MIN_CHANGE
from model.store import FIX_OUTCOMES
from physics.ghost import EDITS, FIXES
from strike.kernel.event import StrikeEvent
from strike.kernel.pack import Block, Feature, Gate, Outcome, SportPack, Target
from strike.packs.squash_world import SquashWorld

TYPED = (("hit_id", "id"), ("player_id", "player"), ("session", "session"), ("block", "block"),
         ("t_contact_s", "time"))
FLAGS: tuple[str, ...] = ("event", *QUALITY)
MAPPED = {c for c, _ in TYPED} | set(FEATURE_COLUMNS) | set(OUTCOME_COLUMNS) | set(FLAGS)

WATCH_SENSOR = "watch on the hitting wrist"
CAMERA_SENSOR = "phone video, 240 fps"
BALL_SENSOR = "phone video and sound"

# Cues for the directions no fix offers (the search never suggests them; every feature still has a cue).
OWN_CUES = {
    ("stance_deg", 1): "Open the stance a little, chest more square to the front wall.",
    ("hand_speed_mps", 1): "Swing the racket through a little faster.",
    ("hand_speed_mps", -1): "Swing a little slower and smoother.",
    ("contact_height_m", 1): "Take the ball a little higher.",
    ("contact_height_m", -1): "Let the ball drop a little lower before you hit it.",
    ("roll_rate_dps", 1): "Roll the forearm over faster through contact.",
    ("roll_rate_dps", -1): "Roll the forearm over more slowly through contact.",
    ("heading_change_deg", 1): "Swing the forearm further round before contact.",
    ("heading_change_deg", -1): "Swing the forearm less far round before contact.",
}
# Safe ranges, wide on purpose: the player's own range is the rule that binds. ASSUMED unless the comment cites.
SAFE = {
    "elbow_deg": (0.0, 180.0),  # a joint angle, 180 = straight (coach/rules_fix.py)
    "shoulder_turn_deg": (-90.0, 180.0),
    "stance_deg": (0.0, 90.0),  # 0 = side-on, 90 = square: the whole range (physics/ghost.py EDITS)
    "forearm_roll_deg": (-180.0, 360.0),
    "hand_vs_front_foot_m": (-1.0, 1.0),
    "contact_height_m": (0.1, 2.5),  # the band coach/rules_fix.py's contact_point trusts
}
BETTER = {"speed_launch_mps": "higher", "wall_y_m": "closer to the target", "wall_x_m": "closer to the target"}
INSTRUCTIONS = {
    **{name: line for name, (_, line) in CONDITION_SCREEN.items()},  # the blind trial's own words
    "slow": "Swing slower than usual.",
    "hard": "Swing harder than usual.",
    "big-turn": "Turn your shoulders further than usual.",
    "arm-only": "Hit with the arm only: little shoulder turn and a more bent elbow.",
    "normal-2": "Your usual straight drive, again.",
}


def _fixes(column: str) -> list[tuple[str, int]]:
    """(fix, direction) for each fix that moves this column, in physics/ghost.py's order."""
    return [(fix, 1 if FIX_COLUMNS[fix][1] > 0 else -1) for fix in FIXES if FIX_COLUMNS[fix][0] == column]


def _feature(column: str) -> Feature:
    fixes = _fixes(column)
    cues = {d: next((CODE_CUES[fix] for fix, s in fixes if s == d), OWN_CUES.get((column, d), "")) for d in (-1, 1)}
    sensor = WATCH_SENSOR if column in WATCH else CAMERA_SENSOR
    if not fixes:
        return Feature(column, unit_of(column) or "", sensor, False, cues[-1], cues[1], SAFE.get(column))
    edits = {FIXES[fix][0] for fix, _ in fixes}
    steps = {(EDITS[e]["max_abs"], MIN_CHANGE.get(EDITS[e]["unit"], 0.0)) for e in edits}
    assert len(steps) == 1, f"the fixes on {column} disagree on their largest or smallest edit"
    max_step, min_step = steps.pop()
    return Feature(column, unit_of(column) or "", sensor, True, cues[-1], cues[1], SAFE[column],
                   directions=tuple(dict.fromkeys(d for _, d in fixes)), max_step=float(max_step),
                   min_step=float(min_step))


def to_event(row: dict[str, Any], label: str) -> StrikeEvent:
    """One hit-table row as a strike, every value moved as it is."""
    return StrikeEvent(**{attr: row.get(col) for col, attr in TYPED},
                       features={c: row[c] for c in FEATURE_COLUMNS if c in row},
                       outcomes={c: row[c] for c in OUTCOME_COLUMNS if c in row},
                       quality={c: row[c] for c in FLAGS if c in row}, label=label,
                       extras={k: v for k, v in row.items() if k not in MAPPED}, fields=tuple(row))


def to_row(event: StrikeEvent) -> dict[str, Any]:
    """The hit-table row a strike came from: the same columns, in the same order, holding the same values."""
    typed = {"hit_id": event.id, "player_id": event.player, "session": event.session, "block": event.block,
             "t_contact_s": event.time}
    out: dict[str, Any] = {}
    for k in event.fields:
        for source in (typed, event.features, event.outcomes, event.quality, event.extras):
            if k in source:
                out[k] = source[k]
                break
    return out


def features_for(events: list[StrikeEvent], features: tuple[str, ...] = FEATURE_COLUMNS) -> tuple[str, ...]:
    """The features to build these strikes on: model/data.py's usable_features, on the strikes that pass the pack's
    gates. FEATURE_COLUMNS for every 120 and 240 fps session; without hand_speed_mps when a strike's session left it
    out (its flags, kept in extras, say so)."""
    gated = [to_row(e) for e in events if all(g.passes(e.quality.get(g.flag, g.default)) for g in GATES)]
    left = features_left_out(gated, features)
    return tuple(c for c in features if c not in left)


def events_from_table(table: HitTable) -> list[StrikeEvent]:
    """Every row of a hit table as a strike, labelled MOCK for the fixture or made-up data, else MEASURED."""
    return [to_event(r, table.data_label) for r in table.rows]


def miss_target(tx: float, ty: float) -> Target:
    """The miss distance on the front wall, in cm, from the target point (wall sideways tx, wall height ty)."""
    def loss(v: dict[str, np.ndarray]) -> np.ndarray:
        return 100.0 * np.hypot(v["wall_x_m"] - tx, v["wall_y_m"] - ty)
    return Target(name="miss distance on the front wall", unit="cm", outcomes=FIX_OUTCOMES, loss=loss,
                  aim={"wall_x_m": tx, "wall_y_m": ty},
                  description="how far the ball hits the front wall from the session's target point")


def target_for(geometry: Geometry) -> Target:
    """A session's target, read from its geometry the way model/fix.py reads it."""
    return miss_target(float(geometry.forehand_x(float(geometry.target[0]))), float(geometry.target[1]))


FEATURES: tuple[Feature, ...] = tuple(_feature(c) for c in FEATURE_COLUMNS)
OUTCOMES: tuple[Outcome, ...] = tuple(Outcome(c, unit_of(c) or "", BALL_SENSOR, BETTER[c]) for c in OUTCOME_COLUMNS)
GATES = (Gate("event", "drive", "not a drive", default="drive"), Gate("clean", True, "not clean"))
BLOCKS = tuple(Block(name, INSTRUCTIONS[name], tuple(shift)) for name, shift in synthetic.BLOCKS.items())

# The pack's default target only fills its declaration (the lint reads it). Its aim is model/synthetic.py's made-up
# target point, so it is labelled MOCK. A real session's fix always uses that session's own target (target_for of the
# table's geometry), as model/fix.py does, and so do the checks.
DEFAULT_TARGET = replace(target_for(geometry_from_dict(synthetic.INFO)),
                         name="miss distance on the front wall (MOCK default target)",
                         description="MOCK: aimed at model/synthetic.py's made-up target point; a real session's fix "
                                     "uses that session's own target")

PACK = SportPack(name="squash", title="Squash forehand straight drive", features=FEATURES, outcomes=OUTCOMES,
                 target=DEFAULT_TARGET, gates=GATES, blocks=BLOCKS,
                 world=SquashWorld(to_event=to_event, target=miss_target, features=FEATURE_COLUMNS))



def pack_keeping_sessions() -> SportPack:
    """The pack with a world of its own that keeps each simulated player's session, so the four faults of one seed
    share it instead of making it again (the checks use it; the result is the same)."""
    return replace(PACK, world=SquashWorld(to_event=to_event, target=miss_target, features=FEATURE_COLUMNS, kept={}))


__all__ = ["DEFAULT_TARGET", "FEATURES", "GATES", "OUTCOMES", "PACK", "events_from_table", "features_for",
           "miss_target", "pack_keeping_sessions", "target_for", "to_event", "to_row"]
