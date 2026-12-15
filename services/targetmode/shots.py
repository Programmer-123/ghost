"""The shots a block can practise, each with its preset target and the squash spec's rules for it. Owner: aryan.

A block of target practice names one shot (session.yaml targets: <block>: shot:). Each shot has a preset target:
a front-wall box, a floor landing zone (where the first bounce should land), or both. Every preset number is
ASSUMED: a starting point a player moves to their own aim on the web page (/ghost/target), never a measurement
and never fitted to data. The presets are for a right-handed player's forehand side and are given from the forehand
side wall, so they mirror for a left-hander by themselves.

Coordinates, as everywhere in target mode: on the front wall, from the forehand side wall across and up from the
floor (shotq's wall_x_m, wall_y_m); on the floor, from the forehand side wall across and from the front wall along
(bounce's bounce_x_m, bounce_y_m).

The rules come only from the squash spec (sports-engines/specs/squash.md, 15 Dec 2026, SPEC ONLY): its one built
skill is the forehand drive (fh_drive), with six faults. They are listed for the two forehand drives that bounce
before they are hit. The spec's symptom words are written for the straight drive (contact_behind's symptom is a pull
across court, which is a cross-court drive's aim), and the page says so. The spec has nothing for drops, boasts,
lobs or volleys, so those say "no shot-specific rules yet". Its cues are marked LORE (a coach signs them off before
they are shown), so no cue is copied here. Nothing here is advice.

A boast reaches the side wall before the front wall. Ghost maps the front wall and the floor only, so the side-wall
hit is never measured: a boast's target is its front-wall box and its floor zone, and the words say the side wall is
not measured.
"""

from __future__ import annotations

from dataclasses import dataclass

NO_RULES = "no shot-specific rules yet"
SPEC = "sports-engines/specs/squash.md (15 Dec 2026, SPEC ONLY)"
SIDE_WALL_WORDS = "the side-wall hit is not measured (Ghost maps the front wall and the floor only)"


@dataclass(frozen=True)
class Fault:
    """One of the spec's faults for its forehand drive: its id, plain name and the spec's measures."""
    id: str
    name: str
    measures: tuple[str, ...]
    hit_table: str = ""  # the hit table's nearest column, when Ghost has one today


# The squash spec's fh_drive faults (section 4), copied: id, measures. Cues are LORE there and are not copied.
FH_DRIVE_FAULTS = (
    Fault("open_face", "open racket face", ("face_angle_contact",)),
    Fault("late_racket_up", "late racket up", ("peak_order",)),
    Fault("dropped_wrist", "dropped wrist", ("wrist_ext_contact",)),
    Fault("contact_behind", "contact behind the front foot", ("contact_vs_front_foot",), "hand_vs_front_foot_m"),
    Fault("arm_only", "arm only (the trunk's peak missing or late)", ("peak_order",)),
    Fault("straight_leg_lunge", "straight-leg lunge", ("front_knee_flex",)),
)


@dataclass(frozen=True)
class Shot:
    """A shot: its id (as session.yaml may write it), words, preset target and the spec's rules for it."""
    id: str
    words: str  # one shot, in words
    plural: str  # several of them, for "your in-zone ..."
    wall: tuple[float, float, float, float] | None  # preset box: across, height, half width, half height (ASSUMED)
    floor: tuple[float, float, float, float] | None  # preset zone: across, from front, half width, half length
    about: str  # what the preset aims at, in words a player can find on court
    skill: str = ""  # the spec's skill whose rules apply, or "" for none
    rules_note: str = ""
    side_wall: bool = False  # the shot reaches a side wall before the front wall (not measured)

    @property
    def faults(self) -> tuple[Fault, ...]:
        return FH_DRIVE_FAULTS if self.skill == "fh_drive" else ()

    def rules_words(self) -> str:
        """The spec's rules for this shot, in words, or NO_RULES."""
        if not self.faults:
            return f"{NO_RULES} (the squash spec covers the forehand drive only)"
        names = ", ".join(f.name for f in self.faults)
        return (f"the squash spec's forehand drive faults (fh_drive): {names}. Their cues are LORE in the spec, so "
                "they are not shown" + (f". {self.rules_note}" if self.rules_note else ""))


DRIVE_FLOOR = (0.50, 7.20, 0.50, 1.00)
SHOTS: dict[str, Shot] = {s.id: s for s in (
    Shot("straight-drive", "straight drive", "straight drives", (0.80, 1.78, 0.40, 0.50), DRIVE_FLOOR,
         "the front wall on the service line, 0.80 m from the side wall (shotq's own target and box); the first "
         "bounce in a strip 1.00 m wide along the side wall, 6.20 to 8.20 m from the front wall", "fh_drive"),
    Shot("cross-court-drive", "cross-court drive", "cross-court drives", (3.60, 1.90, 0.50, 0.50),
         (5.60, 7.20, 0.80, 1.00),
         "the front wall 0.40 m past the middle, 1.90 m high; the first bounce on the far side, 4.80 m to 6.40 m "
         "from your forehand side wall, 6.20 to 8.20 m from the front wall", "fh_drive",
         "The spec's symptom words are written for the straight drive: its pull across court is this shot's aim"),
    Shot("drop", "drop", "drops", (0.60, 0.80, 0.40, 0.30), (0.50, 1.00, 0.50, 0.70),
         "the front wall just above the tin near the side wall; the first bounce within 1.70 m of the front wall, "
         "near the side wall"),
    Shot("boast", "boast", "boasts", (5.40, 0.90, 0.50, 0.35), (5.60, 1.80, 0.80, 1.00),
         "off your forehand side wall onto the front wall 1.00 m from the far side wall, 0.90 m high; the first "
         "bounce in the far front corner", side_wall=True),
    Shot("lob", "lob", "lobs", (1.00, 3.60, 0.50, 0.50), (0.60, 9.00, 0.60, 0.75),
         "high on the front wall, 3.60 m up; the first bounce in the back corner, 8.25 m from the front wall to "
         "the back wall"),
    Shot("volley-drive", "volley drive", "volley drives", (0.80, 1.78, 0.40, 0.50), DRIVE_FLOOR,
         "as the straight drive, hit before the ball bounces"),
    Shot("volley-drop", "volley drop", "volley drops", (0.60, 0.80, 0.40, 0.30), (0.50, 1.00, 0.50, 0.70),
         "as the drop, hit before the ball bounces"),
)}
NAMES = tuple(s.words for s in SHOTS.values())


def shot_id(name: object) -> str | None:
    """The shot's id for a name as a person may write it ("cross-court drive", "Cross court", "volley_drop"), or
    None when it names no shot."""
    if not isinstance(name, str):
        return None
    key = "-".join(name.strip().lower().replace("_", " ").replace("-", " ").split())
    aliases = {"straight": "straight-drive", "drive": "straight-drive", "cross-court": "cross-court-drive",
               "crosscourt-drive": "cross-court-drive", "crosscourt": "cross-court-drive",
               "cross": "cross-court-drive", "volley": "volley-drive", "two-wall-boast": "boast"}
    key = aliases.get(key, key)
    return key if key in SHOTS else None


__all__ = ["FH_DRIVE_FAULTS", "NAMES", "NO_RULES", "SHOTS", "SIDE_WALL_WORDS", "Fault", "Shot", "shot_id"]
