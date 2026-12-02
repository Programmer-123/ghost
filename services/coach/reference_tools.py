"""The reference layer's tools for the coach agent (Prompt 14). Owner: aryan.

The only module outside services/reference/ that imports it (reference/tests/test_mirror.py checks that), and
coach/session_agent.py imports this module only when the reference tools are on.

    list_references()                                   the reference sets on file, with hit counts and dates
    compare_to_reference(hit_ids, feature=None)         these hits beside the reference template (reference/compare.py)
    get_contact_sheet(hit_id, ref_hit_id=None)          the contact sheet as a picture (reference/contact_sheet.py)
    zoom(sheet_id, panel, box=None)                     one panel of it, enlarged up to 2x
    check_difference(feature, phase, direction, ...)    a difference Claude saw, measured on the same hits:
                                                        SUPPORTED, NOT SUPPORTED or CANNOT MEASURE (reference/difference.py)

and, when PRO SHAPE's template is on file (data/processed/pro_shape/pro_template.json, made on the Mac by
Prompt 16), PRO SHAPE's three tools from proshape/tools.py TOOL_SPECS, dispatched through
ProShapeTools(...).run(name, args). Two changes to them: the group is never Claude's to choose, it is the
player's "compare me with" setting (all, men or women); and compare_to_pro_shape takes a hit id, never a file
path, and finds the hit's swing file itself.

When the tools are on (GHOST_REFERENCE):
- a real session: on when a reference template is on file (python -m reference.template <session>); "0" turns
  them off;
- the MOCK table: off in the coaching chat unless GHOST_REFERENCE=1, so the MOCK coaching demo keeps the same
  tools and prompt; on for watch-both (coach/watch_both.py), which asks for them. Then the MOCK reference set
  and its made-up skeletons stand in, labelled MOCK.
Which reference: GHOST_REFERENCE_SESSION and GHOST_REFERENCE_PLAYER, else the newest session with a template file.

Conventions, as coach/tools.py: every number goes out as {"value", "unit", "label"} (with "range" for an 80%
range and "direction" for a signed difference), so the number checker can vouch for a quote. The reference's
numbers are MEASURED (they are real hits) or MOCK, and carry "who": "reference"; the screen labels them
REFERENCE. In a blind trial every result is scanned for the condition words, as the coach's own tools are.

toward_reference (reference/compare.py) is added to each find_smallest_fix candidate. It is shown only: it is
added after the candidates are ranked and the recommendation is made, so it never changes which fix is picked,
in blind trials or out of them.
"""

from __future__ import annotations

import copy
import functools
import json
import os
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal

from anthropic import beta_tool

from coach import vision_check
from coach.hits import PROCESSED_SESSIONS, RAW_SESSIONS, REPO_ROOT, HitTable, HitTableError, finite
from coach.tools import (CHANGE_SENSE, CONDITION_WORDS, VALUE_SENSE, CoachTools, ToolContext, ToolInputError, _guarded,
                         q)
from proshape import PHASES as PRO_PHASES
from proshape.compare import DEFAULT_TEMPLATE as PRO_TEMPLATE
from proshape.shape import FEATURES as PRO_FEATURES
from proshape.template import GROUPS as PRO_GROUPS
from proshape.tools import TOOL_SPECS as PRO_TOOL_SPECS
from proshape.tools import ProShapeTools
from reference import contact_sheet
from reference.compare import CANNOT, RESULTS, compare, toward_reference
from reference.difference import (AGAINST, DIRECTIONS, NOT_SUPPORTED, REFERENCE_PHASES, SUPPORTED, check_pro,
                                  check_reference)
from reference.features import BY_NAME, FEATURE_NAMES, FEATURES
from reference.normalise import NormaliseError, load_skeleton, normalise_row, skeleton_path
from reference.rows import ReferenceSet, load_reference, mock_reference, mock_swing_for, reference_sets
from reference.template import REFERENCE, build_template, load_template, template_swing

REFERENCE_ENV = "GHOST_REFERENCE"
SESSION_ENV = "GHOST_REFERENCE_SESSION"
PLAYER_ENV = "GHOST_REFERENCE_PLAYER"
MOCK_SHEETS = REPO_ROOT / "data" / "processed" / "mock" / "reference" / "sheets"
TEMPLATE_FILE = re.compile(r"^template-(?P<player>[A-Za-z0-9][A-Za-z0-9._-]*)\.json$")
TOOL_NAMES = ("list_references", "compare_to_reference", "get_contact_sheet", "zoom", "check_difference")
PRO_TOOL_NAMES = tuple(spec["name"] for spec in PRO_TOOL_SPECS)
ON_SCREEN = {SUPPORTED: "measured", NOT_SUPPORTED: "looked different, measurement says no",
             CANNOT: "looked different, can't be measured"}
LOOK_ONLY = "Look only: never read a number off the picture. check_difference measures what you see."
# The word a signed difference (yours minus the reference's) goes out with; coach/numbers.py has the words.
DIFF_SENSE: dict[str, str] = {
    "forearm_roll_at_contact_deg": CHANGE_SENSE["forearm_roll_deg"],
    "forearm_roll_range_150ms_deg": "more",
    "peak_rot_dps": "more",
    "wrist_ext_at_contact_deg": "straighter",
    "hand_vs_front_foot_m": "forward",
    "hand_vs_front_foot_per_leg": "forward",
    "shoulder_turn_top_deg": "more",
    "elbow_at_contact_deg": "straighter",
    "elbow_top_deg": "straighter",
    "speed_launch_mps": "more",
    "wall_x_m": "more",
    "wall_y_m": "higher",
}
assert set(DIFF_SENSE) == set(FEATURE_NAMES)
VALUE_SENSES = {"hand_vs_front_foot_m": VALUE_SENSE["hand_vs_front_foot_m"],
                "hand_vs_front_foot_per_leg": VALUE_SENSE["hand_vs_front_foot_m"]}
PRO_SENSE = {"hand_ahead_ratio": "forward"}


def _env_choice() -> str:
    v = os.environ.get(REFERENCE_ENV, "").strip().lower()
    if v in ("0", "false", "no", "off"):
        return "off"
    return "on" if v in ("1", "true", "yes", "on") else "auto"


def find_template(sessions_dir: Path = PROCESSED_SESSIONS) -> tuple[str, str] | None:
    """(session, player) of the reference template to use: GHOST_REFERENCE_SESSION / _PLAYER, else the newest
    session with one. None when there is none. Raises HitTableError when it can't tell which player."""
    want_session = os.environ.get(SESSION_ENV, "").strip() or None
    want_player = os.environ.get(PLAYER_ENV, "").strip() or None
    found: dict[str, list[str]] = {}
    for path in sorted(sessions_dir.glob("*/reference/template-*.json")) if sessions_dir.is_dir() else []:
        m = TEMPLATE_FILE.match(path.name)
        if m:
            found.setdefault(path.parent.parent.name, []).append(m.group("player"))
    if want_session is not None:
        found = {k: v for k, v in found.items() if k == want_session}
    if want_player is not None:
        found = {k: [p for p in v if p == want_player] for k, v in found.items()}
        found = {k: v for k, v in found.items() if v}
    if not found:
        return None
    session = sorted(found)[-1]  # session folders start with their date
    players = sorted(found[session])
    if len(players) > 1:
        raise HitTableError(f"session {session} has reference templates for {players}; say which with {PLAYER_ENV}")
    return session, players[0]


@functools.lru_cache(maxsize=1)
def _mock_template() -> tuple[ReferenceSet, dict[str, Any], dict[str, dict]]:
    ref = mock_reference()
    skeletons = ref.mock_skeletons()
    template = build_template(ref.rows, skeletons, hands=ref.hands_by_hit(), label="MOCK", player=ref.player,
                              session=ref.session)
    return ref, template, skeletons


class ReferenceSource:
    """The reference set, its template and its skeletons (on file, or the MOCK ones)."""

    def __init__(self, ref: ReferenceSet, template: dict[str, Any], sessions_dir: Path = PROCESSED_SESSIONS,
                 raw_dir: Path = RAW_SESSIONS, skeletons: dict[str, dict] | None = None) -> None:
        self.ref, self.template = ref, template
        self.sessions_dir, self.raw_dir = sessions_dir, raw_dir
        self._skeletons: dict[str, dict | None] = dict(skeletons or {})

    @property
    def mock(self) -> bool:
        return self.ref.mock

    @classmethod
    def mock_set(cls) -> "ReferenceSource":
        ref, template, skeletons = _mock_template()
        return cls(ref, template, skeletons=skeletons)

    @classmethod
    def on_file(cls, sessions_dir: Path = PROCESSED_SESSIONS, raw_dir: Path = RAW_SESSIONS) -> "ReferenceSource | None":
        picked = find_template(sessions_dir)
        if picked is None:
            return None
        session, player = picked
        template = load_template(session, player, sessions_dir)
        if template is None:  # pragma: no cover - find_template just saw the file
            return None
        ref = load_reference(session, player, sessions_dir, raw_dir)
        return cls(ref, template, sessions_dir, raw_dir)

    def skeleton(self, hit_id: str) -> dict | None:
        if hit_id not in self._skeletons:
            self._skeletons[hit_id] = None if self.mock else load_skeleton(self.ref.session, hit_id, self.sessions_dir)
        return self._skeletons[hit_id]

    def clip_path(self, row: dict[str, Any]) -> Path | None:
        clip = row.get("clip")
        return None if self.mock or not clip else self.raw_dir / self.ref.session / "phone" / str(clip)


def source_for(table: HitTable, sessions_dir: Path = PROCESSED_SESSIONS, raw_dir: Path = RAW_SESSIONS,
               asked: bool = False) -> ReferenceSource | None:
    """The reference to use with this table, or None when the reference tools are off (see the module docstring).
    asked: a mode that needs them (watch-both) asked for them, so the MOCK table gets the MOCK reference."""
    choice = _env_choice()
    if choice == "off":
        return None
    if table.mock:
        return ReferenceSource.mock_set() if (choice == "on" or asked) else None
    try:
        return ReferenceSource.on_file(sessions_dir, raw_dir)
    except (HitTableError, ValueError, OSError):  # an unreadable template or hit table: the coach goes on without
        return None


def reference_available(table: HitTable, sessions_dir: Path = PROCESSED_SESSIONS, asked: bool = False) -> bool:
    """Would source_for find a reference? Cheap: it builds nothing (for GET /agent/status)."""
    choice = _env_choice()
    if choice == "off":
        return False
    if table.mock:
        return choice == "on" or asked
    try:
        return find_template(sessions_dir) is not None
    except HitTableError:
        return False


def stroke_of(swing: dict) -> str | None:
    """The stroke a swing file is labelled with ("forehand" or "backhand": its stroke or side, as physics reads
    it), or None."""
    meta = swing.get("metadata") if isinstance(swing.get("metadata"), dict) else {}
    for value in (swing.get("stroke"), swing.get("side"), meta.get("stroke"), meta.get("side")):
        if value in ("forehand", "backhand"):
            return str(value)
    return None


class ReferenceUnavailable(LookupError):
    """No reference to show: no template on file (and GHOST_REFERENCE is not 1), or GHOST_REFERENCE=0."""


def view_source(sessions_dir: Path = PROCESSED_SESSIONS, raw_dir: Path = RAW_SESSIONS) -> ReferenceSource:
    """The reference for the Ghost 3D view, which shows one swing and no hit table: the template on file, else the
    MOCK set when GHOST_REFERENCE=1. Raises ReferenceUnavailable otherwise (and when GHOST_REFERENCE=0)."""
    choice = _env_choice()
    if choice == "off":
        raise ReferenceUnavailable("the reference is turned off (GHOST_REFERENCE=0)")
    try:
        source = ReferenceSource.on_file(sessions_dir, raw_dir)
    except (HitTableError, ValueError, OSError) as exc:
        raise ReferenceUnavailable(f"the reference template on file can't be read: {exc}") from None
    if source is not None:
        return source
    if choice == "on":
        return ReferenceSource.mock_set()
    raise ReferenceUnavailable("no reference template on file yet (python -m reference.template <session> makes it)")


def reference_swing_for(swing: dict, sessions_dir: Path = PROCESSED_SESSIONS, raw_dir: Path = RAW_SESSIONS) -> dict:
    """The reference drawn beside this swing for the Ghost 3D view (reference/template.py template_swing): the
    swing's own frames and coordinates, its bone lengths, the reference player's median bone directions at each
    frame's phase time. Raises ReferenceUnavailable, or ValueError when the swing can't be lined up with it."""
    if stroke_of(swing) == "backhand":
        raise ValueError("the reference is a forehand drive and this swing is labelled a backhand")
    source = view_source(sessions_dir, raw_dir)
    drawn = template_swing(source.template, swing)
    meta = drawn.get("metadata") or {}
    return {
        "label": REFERENCE, "data_label": "MOCK" if source.mock else "MEASURED", "mock": source.mock,
        "shown_as": f"{REFERENCE} · {'MOCK' if source.mock else 'MEASURED'}",
        "player_id": source.ref.player, "session": source.ref.session,
        "clean_hits": source.template.get("clean_hits"), "how": meta.get("how"),
        "held_frames": meta.get("held_frames"), "swing": drawn,
    }


def find_sheet(sheet_id: str, sessions_dir: Path = PROCESSED_SESSIONS) -> Path | None:
    """A saved contact sheet's PNG by its id (the MOCK sheets, then each session's), or None. Raises
    ContactSheetError for an id that is not 16 hex characters."""
    found = [contact_sheet.sheet_path(MOCK_SHEETS, sheet_id)]
    if sessions_dir.is_dir():
        found += [contact_sheet.sheet_path(d / "reference" / "sheets", sheet_id)
                  for d in sorted(sessions_dir.iterdir()) if d.is_dir()]
    return next((p for p in found if p.is_file()), None)


# ---- the tools ----------------------------------------------------------------------------------------

# Units the number checker can't read in a reply: the number goes out unitless, with the unit in words, so
# "0.31 leg lengths" in a reply is checked as the bare number it is.
UNITLESS = ("leg lengths",)


def _num(value: Any, unit: str, label: str, *, sense: str | None = None, rng: list[float] | None = None,
         **extra: Any) -> dict[str, Any] | None:
    """A number the way the coach's tools give it (coach/tools.py q()), with its 80% range rounded the same way."""
    if unit in UNITLESS:
        extra = {**extra, "in": unit}
        unit = ""
    out = q(value, unit, label, sense=sense, **extra)
    if out is not None and rng is not None:
        r = q(rng[0], unit, label), q(rng[1], unit, label)
        if r[0] is not None and r[1] is not None:
            out["range"] = [r[0]["value"], r[1]["value"]]
    return out


class ReferenceTools:
    """The reference tools for one agent session. Each method returns a JSON-able dict; bad input raises
    ToolInputError, whose message goes back to Claude."""

    def __init__(self, ctx: ToolContext, impl: CoachTools, source: ReferenceSource, *,
                 sessions_dir: Path = PROCESSED_SESSIONS, raw_dir: Path = RAW_SESSIONS, sheets_dir: Path | None = None,
                 pro_template: Path | None = PRO_TEMPLATE, results_path: Path = RESULTS) -> None:
        self.ctx, self.impl, self.source = ctx, impl, source
        self.sessions_dir, self.raw_dir, self.results_path = sessions_dir, raw_dir, results_path
        if sheets_dir is None:
            sheets_dir = MOCK_SHEETS if ctx.table.mock else sessions_dir / ctx.table.session / "reference" / "sheets"
        self.sheets_dir = sheets_dir
        self.pro: ProShapeTools | None = None
        if pro_template is not None and Path(pro_template).is_file():
            try:
                self.pro = ProShapeTools(pro_template, swing_root=sessions_dir)
            except (OSError, ValueError):  # an unreadable template: the coach goes on without PRO SHAPE
                self.pro = None
        self.pro_group = "all"  # the player's "compare me with" setting
        self.turn_hits: list[str] | None = None  # the hits of this turn's compare_to_reference
        self.look_hits: list[str] | None = None  # the hits a watch-both look measures on
        self.checks: list[dict[str, Any]] = []  # this turn's check_difference results
        self.max_checks: int | None = None  # watch-both: at most three differences per look
        self.images: dict[str, bytes] = {}  # pictures waiting for the tool wrapper
        self._yours: dict[str, dict | None] = {}

    # ---- state -----------------------------------------------------------------------------------------

    @property
    def mock(self) -> bool:
        return self.ctx.table.mock or self.source.mock

    @property
    def label(self) -> str:
        return "MOCK" if self.mock else "MEASURED"

    @property
    def ref_label(self) -> str:
        return "MOCK" if self.source.mock else "MEASURED"

    def new_turn(self) -> None:
        self.turn_hits = None
        self.checks = []
        self.images = {}

    def set_pro_group(self, group: str | None) -> None:
        if group is None:
            return
        if group not in PRO_GROUPS:
            raise ValueError(f"the compare-me-with setting must be one of {list(PRO_GROUPS)}, not {group!r}")
        self.pro_group = group

    def tool_names(self) -> tuple[str, ...]:
        return TOOL_NAMES + (PRO_TOOL_NAMES if self.pro is not None else ())

    def summary(self) -> dict[str, Any]:
        """Which reference is in use, for the session event and the recording (no numbers)."""
        return {"player_id": self.source.ref.player, "session": self.source.ref.session, "label": self.ref_label,
                "mock": self.source.mock, "pro_shape": self.pro is not None, "compare_me_with": self.pro_group}

    # ---- skeletons -------------------------------------------------------------------------------------

    def your_skeleton(self, row: dict[str, Any]) -> dict | None:
        hid = str(row["hit_id"])
        if hid not in self._yours:
            if self.ctx.table.mock:
                seed = next((i for i, r in enumerate(self.ctx.table.rows) if str(r["hit_id"]) == hid), 0)
                self._yours[hid] = mock_swing_for(row, 100 + seed)
            else:
                self._yours[hid] = load_skeleton(self.ctx.table.session, hid, self.sessions_dir)
        return self._yours[hid]

    def _your_skeletons(self, rows: list[dict[str, Any]]) -> dict[str, dict]:
        return {str(r["hit_id"]): s for r in rows if (s := self.your_skeleton(r)) is not None}

    def _compare(self, rows: list[dict[str, Any]], feature: str | None) -> dict[str, Any]:
        return compare(rows, self.source.template, feature, you_skeletons=self._your_skeletons(rows),
                       you_label=self.ctx.table.data_label, results_path=self.results_path)

    def _head(self) -> dict[str, Any]:
        head: dict[str, Any] = {"label": self.label, "mock": self.mock, "shown_as": "REFERENCE",
                                "reference_player": self.source.ref.player, "reference_session": self.source.ref.session}
        if self.mock:
            head["warning"] = "MOCK data: made-up hits for building the agent, not measurements"
        return head

    # ---- 1. list_references ------------------------------------------------------------------------------

    @_guarded
    def list_references(self) -> dict[str, Any]:
        t = self.source.template
        if self.source.mock:
            sets = [self.source.ref.summary()]
        else:
            try:
                sets = reference_sets(sessions_dir=self.sessions_dir, raw_dir=self.raw_dir)
            except HitTableError:
                sets = [self.source.ref.summary()]
        return {
            **self._head(),
            "in_use": {"session": self.source.ref.session, "player_id": self.source.ref.player,
                       "date": self.source.ref.date, "blocks": t.get("blocks"), "hands": self.source.ref.hands,
                       "clean_hits": t.get("clean_hits"), "of_hits": t.get("of_hits"), "override": t.get("override"),
                       "template_skeleton": bool(t.get("skeleton")), "built_at": t.get("built_at")},
            "reference_sets": sets,
            "note": "The reference is another player filmed the same way on the same court, measured by the same "
                    "code. Their numbers are real hits, shown as REFERENCE. They are a comparison, never the fix.",
        }

    # ---- 2. compare_to_reference -------------------------------------------------------------------------

    def _feature_out(self, f: dict[str, Any]) -> dict[str, Any]:
        name, unit = f["feature"], f["unit"]
        item: dict[str, Any] = {"feature": name, "source": f["source"], "phase": f["phase"], "means": f["means"],
                                "status": f["status"]}
        if "trusted" in f:
            item["trusted"], item["trust_why"] = f["trusted"], f["trust_why"]
        if f["status"] == CANNOT:
            item["why"] = f["why"]
            return item
        sense = VALUE_SENSES.get(name)
        you, ref, d = f["you"], f["reference"], f["difference"]
        item["you"] = {"median": _num(you["median"], unit, you["label"], sense=sense), "hits": you["n"]}
        item["reference"] = {"median": _num(ref["median"], unit, ref["label"], sense=sense, who="reference"),
                             "p10": _num(ref["p10"], unit, ref["label"], sense=sense, who="reference"),
                             "p90": _num(ref["p90"], unit, ref["label"], sense=sense, who="reference"),
                             "hits": ref["n"], "shown_as": "REFERENCE"}
        item["difference"] = _num(d["value"], unit, d["label"], sense=DIFF_SENSE[name], rng=d["range80"],
                                  note="your median minus the reference's median, with its 80% range")
        item["clear_of_zero"] = d["clear_of_zero"]
        item["position"] = f["position"]
        return item

    @_guarded
    def compare_to_reference(self, hit_ids: list[str], feature: str | None = None) -> dict[str, Any]:
        if feature is not None and feature not in BY_NAME:
            raise ToolInputError(f"unknown feature {feature!r}; the fixed list is {list(FEATURE_NAMES)}")
        rows = self.impl._rows(hit_ids)
        self.turn_hits = [str(r["hit_id"]) for r in rows]
        out = self._compare(rows, feature)
        return {
            **self._head(), "hit_ids": self.turn_hits, "your_clean_hits": out["your_clean_hits"],
            "reference_clean_hits": out["reference_clean_hits"], "reference_override": out["reference_override"],
            "range": out["range"], "arm_trust": out["arm_trust"],
            "features": [self._feature_out(f) for f in out["features"]],
            **self.impl._left_out(),
        }

    # ---- 3. get_contact_sheet ----------------------------------------------------------------------------

    def _reference_hit(self, ref_hit_id: str | None) -> tuple[dict[str, Any], str]:
        rows = self.source.ref.rows
        if ref_hit_id is not None:
            row = next((r for r in rows if str(r["hit_id"]) == str(ref_hit_id)), None)
            if row is None:
                raise ToolInputError(f"{ref_hit_id} is not one of the reference player's hits")
            if self.source.skeleton(str(row["hit_id"])) is None:
                raise ToolInputError(f"reference hit {ref_hit_id} has no skeleton on file; leave ref_hit_id out")
            return row, "the reference hit you named"
        candidates = [r for r in rows if r.get("clean") is True and self.source.skeleton(str(r["hit_id"])) is not None]
        if not candidates:
            raise ToolInputError("none of the reference's clean hits has a skeleton on file, so there is no "
                                 "contact sheet to make")
        median = finite(((self.source.template.get("features") or {}).get("speed_launch_mps") or {}).get("median"))
        with_speed = [r for r in candidates if finite(r.get("speed_launch_mps")) is not None]
        if median is None or not with_speed:
            return candidates[0], "the first clean reference hit with a skeleton (no launch speeds to choose by)"
        row = min(with_speed, key=lambda r: abs(float(r["speed_launch_mps"]) - median))
        return row, "the clean reference hit whose launch speed is nearest the reference median"

    def _side(self, row_name: str, row: dict[str, Any], swing: dict, hand: str | None, clip: Path | None,
              mock: bool) -> contact_sheet.Side:
        try:
            norm = normalise_row(row, swing, hand)
        except NormaliseError as exc:
            raise ToolInputError(f"hit {row['hit_id']}'s skeleton can't be lined up: {exc}") from None
        return contact_sheet.Side(row_name, str(row["hit_id"]), swing, norm, clip, mock)

    @_guarded
    def get_contact_sheet(self, hit_id: str, ref_hit_id: str | None = None) -> dict[str, Any]:
        row = self.impl._row(hit_id)
        swing = self.your_skeleton(row)
        if swing is None:
            raise ToolInputError(f"hit {row['hit_id']} has no skeleton file yet (the pipeline writes "
                                 f"swings/<hit_id>.json), so there is no contact sheet for it")
        clip = None
        if not self.ctx.table.mock and row.get("clip"):
            clip = self.raw_dir / self.ctx.table.session / "phone" / str(row["clip"])
        you = self._side("you", row, swing, None, clip, self.ctx.table.mock)
        ref_row, chosen = self._reference_hit(ref_hit_id)
        rid = str(ref_row["hit_id"])
        ref = self._side("reference", ref_row, self.source.skeleton(rid), self.source.ref.hands_by_hit().get(rid),
                         self.source.clip_path(ref_row), self.source.mock)
        try:
            sheet = contact_sheet.build_sheet(you, ref)
            sheet_id = contact_sheet.save_sheet(sheet, self.sheets_dir, extra={
                "session": self.ctx.table.session, "reference_session": self.source.ref.session,
                "reference_player": self.source.ref.player})
        except contact_sheet.ContactSheetError as exc:
            raise ToolInputError(str(exc)) from None
        self.images[sheet_id] = contact_sheet.jpeg(sheet.image)
        rows = sheet.info["rows"]
        median = (self.source.template.get("features") or {}).get("speed_launch_mps") or {}
        reference = {"hit_id": rid, "row": "bottom", "colour": "violet", "chosen": chosen,
                     "player_id": self.source.ref.player,
                     "speed_launch": _num(ref_row.get("speed_launch_mps"), "m/s", self.ref_label, who="reference"),
                     "reference_median_speed": _num(median.get("median"), "m/s", self.ref_label, who="reference"),
                     **{k: rows["reference"][k] for k in ("source", "why_not_video", "mirrored", "held")}}
        return {
            **self._head(), "sheet_id": sheet_id, "look_only": LOOK_ONLY,
            "you": {"hit_id": str(row["hit_id"]), "row": "top", "colour": "orange",
                    **{k: rows["you"][k] for k in ("source", "why_not_video", "held")}},
            "reference": reference,
            "phases": list(contact_sheet.PHASE_NAMES), "panels": list(contact_sheet.PANELS),
            "on_the_picture": sheet.info["text_on_picture"],
        }

    # ---- 4. zoom -----------------------------------------------------------------------------------------

    @_guarded
    def zoom(self, sheet_id: str, panel: str, box: list[float] | None = None) -> dict[str, Any]:
        try:
            img, info = contact_sheet.zoom(self.sheets_dir, sheet_id, panel, box)
        except contact_sheet.ContactSheetError as exc:
            raise ToolInputError(str(exc)) from None
        key = f"{sheet_id}:{panel}"
        self.images[key] = contact_sheet.jpeg(img)
        return {"sheet_id": sheet_id, "panel": panel, "box": info["box"], "enlarged": info["scale"],
                "label": info.get("label"), "look_only": LOOK_ONLY, "image_key": key}

    # ---- 5. check_difference -----------------------------------------------------------------------------

    def _pro_compare(self, hit_id: str) -> dict[str, Any]:
        """PRO SHAPE's comparison of one of your hits, through ProShapeTools.run (the group is the setting)."""
        if self.pro is None:
            return {"error": "no PRO SHAPE template"}
        try:
            path = skeleton_path(self.ctx.table.session, hit_id, self.sessions_dir)
        except ValueError:
            return {"error": "not a plain hit id"}
        if not path.is_file():
            return {"error": "no swing file"}
        try:
            result = self.pro.run("compare_to_pro_shape", {"swing_path": str(path), "group": self.pro_group})
        except (ValueError, KeyError, TypeError, IndexError, OSError) as exc:  # a swing file it can't use
            return {"error": f"its swing file could not be compared ({type(exc).__name__})"}
        if "error" in result:  # never hand on PRO SHAPE's own message: it can name a file path
            return {"error": "its swing file could not be compared"}
        return result

    def _check_out(self, v: dict[str, Any], n_hits: int) -> dict[str, Any]:
        unit = v.get("unit", "")
        out: dict[str, Any] = {k: v[k] for k in ("verdict", "feature", "phase", "direction", "against", "reads_as",
                                                 "why") if k in v}
        out.update({"on_screen": ON_SCREEN[v["verdict"]], "hits_given": n_hits, "label": self.label})
        if v["against"] == "reference":
            out["reference_player"] = self.source.ref.player
            if v["verdict"] != CANNOT:
                name = v["feature"]
                sense = VALUE_SENSES.get(name)
                you, ref, d = v["you"], v["reference"], v["difference"]
                out["you"] = {"median": _num(you["median"], unit, you["label"], sense=sense), "hits": you["n"]}
                out["reference"] = {"median": _num(ref["median"], unit, ref["label"], sense=sense, who="reference"),
                                    "p10": _num(ref["p10"], unit, ref["label"], sense=sense, who="reference"),
                                    "p90": _num(ref["p90"], unit, ref["label"], sense=sense, who="reference"),
                                    "hits": ref["n"], "shown_as": "REFERENCE"}
                out["difference"] = _num(d["value"], unit, d["label"], sense=DIFF_SENSE[name], rng=d["range80"],
                                         note="your median minus the reference's median, with its 80% range")
            if v.get("trust_note"):
                out["trust_note"] = v["trust_note"]
        else:
            out["pro_label"] = "PRO SHAPE · shape only"
            out["compare_me_with"] = self.pro_group
            if v.get("group_note"):
                out["group_note"] = v["group_note"]
            if v["verdict"] != CANNOT:
                sense = PRO_SENSE.get(v["feature"])
                you, pro = v["you"], v["pro"]
                out["you"] = {"median": _num(you["median"], unit, self.ctx.table.data_label, sense=sense,
                                             rng=you["range80"], note="your median, with its 80% range"),
                              "hits": you["n"]}
                out["pros"] = {"median": _num(pro["median"], unit, "MEASURED", sense=sense, who="pro shape"),
                               "p10": _num(pro["p10"], unit, "MEASURED", sense=sense, who="pro shape"),
                               "p90": _num(pro["p90"], unit, "MEASURED", sense=sense, who="pro shape"),
                               "swings": pro["n"], "shown_as": "PRO SHAPE · SHAPE ONLY"}
            if v.get("left_out"):
                out["left_out"] = v["left_out"]
        return out

    @_guarded
    def check_difference(self, feature: str, phase: str, direction: str, against: str = "reference",
                         hit_ids: list[str] | None = None) -> dict[str, Any]:
        if self.max_checks is not None and len(self.checks) >= self.max_checks:
            raise ToolInputError(f"at most {self.max_checks} differences per look; explain the ones you have")
        if direction not in DIRECTIONS:
            raise ToolInputError(f"direction must be one of {list(DIRECTIONS)}")
        if phase not in contact_sheet.PHASE_NAMES:
            raise ToolInputError(f"phase must be one of {list(contact_sheet.PHASE_NAMES)}")
        if against not in AGAINST:
            raise ToolInputError(f"against must be one of {list(AGAINST)}")
        if against == "reference" and feature not in BY_NAME:
            hint = " (that is a PRO SHAPE feature: use against='pro')" if feature in PRO_FEATURES else ""
            raise ToolInputError(f"unknown feature {feature!r}{hint}; the fixed list is {list(FEATURE_NAMES)}")
        if against == "pro" and feature not in PRO_FEATURES:
            raise ToolInputError(f"unknown PRO SHAPE feature {feature!r}; PRO SHAPE's features are {list(PRO_FEATURES)}")
        ids = hit_ids or self.turn_hits or self.look_hits
        if not ids:
            raise ToolInputError("give hit_ids, the hits to measure on (or call compare_to_reference first)")
        rows = self.impl._rows(ids)
        if against == "reference":
            compared = self._compare(rows, feature)["features"][0]
            v = check_reference(feature, phase, direction, compared)
        elif self.pro is None:
            v = {"verdict": CANNOT, "feature": feature, "phase": phase, "direction": direction, "against": "pro",
                 "why": "no PRO SHAPE template is on file (Prompt 16 makes it on the Mac)"}
        else:
            v = check_pro(feature, phase, direction, [(str(r["hit_id"]), self._pro_compare(str(r["hit_id"])))
                                                       for r in rows])
        out = self._check_out(v, len(rows))
        self.checks.append(out)
        return out

    # ---- toward_reference, beside each fix ----------------------------------------------------------------

    def annotate_fixes(self, result: dict[str, Any]) -> dict[str, Any]:
        """Add toward_reference to each find_smallest_fix candidate. Shown only: the ranking and the
        recommendation are already made and are not touched: the result is copied, so the fix search the
        other tools check against (ctx.fix_search_this_turn) stays exactly as find_smallest_fix left it."""
        try:
            rows = [self.ctx.table.row(h) for h in result.get("hit_ids") or []]
        except HitTableError:
            return result
        result = copy.deepcopy(result)
        added = []
        for c in result.get("candidates") or []:
            size = (c.get("size") or {}).get("value") if isinstance(c.get("size"), dict) else None
            try:
                t = toward_reference(c["fix"], rows, self.source.template, size=size)
            except (ValueError, KeyError):
                continue
            unit = BY_NAME[t["feature"]].unit if t.get("feature") else ""
            item: dict[str, Any] = {"verdict": t["verdict"], "feature": t.get("feature"), "why": t.get("why"),
                                    "shown_only": True, "rule": t["rule"], "label": self.label}
            if t.get("your_median") is not None:
                item["your_median"] = _num(t["your_median"], unit, self.ctx.table.data_label)
                lo, hi = t["band"]
                item["reference_band"] = {"p10": _num(lo, unit, self.ref_label, who="reference"),
                                          "p90": _num(hi, unit, self.ref_label, who="reference")}
            if t.get("after") is not None:
                item["after_the_fix"] = _num(t["after"], unit, "PREDICTED")
                item["lands"] = t.get("lands")
            c["toward_reference"] = item
            added.append(item)
        if self.ctx.blind and CONDITION_WORDS.search(json.dumps(added, ensure_ascii=False, default=str)):
            for c in result.get("candidates") or []:
                c.pop("toward_reference", None)
            result["toward_reference"] = "withheld in a blind trial"
        return result

    # ---- the reference's wall points, on the front-wall panel ---------------------------------------------

    def annotate_show(self, result: dict[str, Any]) -> dict[str, Any]:
        """Add the reference's measured wall points to a show result's front-wall panel (display.wall.reference),
        drawn as violet dots labelled REFERENCE · MEASURED (MOCK for the MOCK set). Their clean hits only, in
        the same units as the player's points: metres from the forehand side wall, which is the left wall for a
        left-hander (reference/mirror.py keeps wall_x_m as it is). Copied, as annotate_fixes is."""
        wall = (result.get("display") or {}).get("wall") if isinstance(result, dict) else None
        if not isinstance(wall, dict):
            return result
        points = []
        for r in self.source.ref.rows:
            x, y = finite(r.get("wall_x_m")), finite(r.get("wall_y_m"))
            if r.get("clean") is True and x is not None and y is not None:
                points.append({"hit_id": str(r["hit_id"]), "wall_x_m": round(x, 3), "wall_y_m": round(y, 3)})
        added = {"points": points, "label": self.ref_label, "shown_as": f"REFERENCE · {self.ref_label}",
                 "player_id": self.source.ref.player, "x_from": "forehand side wall"}
        if self.ctx.blind and CONDITION_WORDS.search(json.dumps(added, ensure_ascii=False)):
            return result
        result = copy.deepcopy(result)
        result["display"]["wall"]["reference"] = added
        return result

    # ---- PRO SHAPE's tools ------------------------------------------------------------------------------

    def _pro_out(self, result: dict[str, Any]) -> dict[str, Any]:
        if "error" in result:
            raise ToolInputError(str(result["error"]))
        out = dict(result)
        out["compare_me_with"] = self.pro_group
        return out

    @_guarded
    def list_pro_sources(self) -> dict[str, Any]:
        assert self.pro is not None
        return self._pro_out(self.pro.run("list_pro_sources", {"group": self.pro_group}))

    @_guarded
    def get_pro_shape(self, phase: str) -> dict[str, Any]:
        assert self.pro is not None
        out = self._pro_out(self.pro.run("get_pro_shape", {"phase": phase, "group": self.pro_group}))
        feats = {}
        for f, v in (out.get("features") or {}).items():
            unit = "deg" if PRO_FEATURES.get(f, {}).get("kind") == "deg" else ""
            item = {k: v[k] for k in ("n", "measurable", "basis", "label", "note") if k in v}
            for k in ("median", "p10", "p90"):
                if v.get(k) is not None:
                    item[k] = _num(v[k], unit, "MEASURED", sense=PRO_SENSE.get(f), who="pro shape")
            feats[f] = item
        out["features"] = feats
        return out

    @_guarded
    def compare_to_pro_shape(self, hit_id: str) -> dict[str, Any]:
        assert self.pro is not None
        row = self.impl._row(hit_id)
        hid = str(row["hit_id"])
        result = self._pro_compare(hid)
        if "error" in result:
            raise ToolInputError(f"hit {hid} can't be compared with PRO SHAPE: {result['error']} (the pipeline "
                                 "writes swings/<hit_id>.json)")
        out = {k: result[k] for k in ("label", "note", "swing", "hand", "dense", "group_note") if k in result}
        # The clip titles stay with list_pro_sources (a title like "... Open 2024" would trip a blind trial's scan).
        out["template"] = {k: v for k, v in (result.get("template") or {}).items() if k != "sources"}
        out["fps_real"] = _num(result.get("fps_real"), "fps", self.ctx.table.data_label,
                               note="your clip's real frame rate")
        out["compare_me_with"] = self.pro_group
        rows = []
        for r in result.get("rows") or []:
            unit = r.get("unit") or ""
            sense = PRO_SENSE.get(r["feature"])
            item = {k: r[k] for k in ("phase", "feature", "label", "verdict", "depth_sensitive") if k in r}
            if r.get("verdict") == "YOUR CLIP TOO SLOW":  # PRO SHAPE's own rule: no number to quote
                item["you"] = None
                item["why"] = "your clip's frame rate is too low to measure this safely at this phase"
            else:
                item["you"] = _num(r.get("you"), unit, self.ctx.table.data_label, sense=sense)
            item["pros"] = {"median": _num(r.get("pro_median"), unit, "MEASURED", sense=sense, who="pro shape"),
                            "p10": _num(r.get("pro_p10"), unit, "MEASURED", sense=sense, who="pro shape"),
                            "p90": _num(r.get("pro_p90"), unit, "MEASURED", sense=sense, who="pro shape"),
                            "swings": r.get("pro_n")}
            if r.get("gap") is not None:
                item["outside_by"] = _num(r["gap"], unit, self.ctx.table.data_label,
                                          note="how far outside the pros' 10-90% range (0 inside it)")
            rows.append(item)
        out["rows"] = rows
        return out


# ---- the tools as Claude sees them ------------------------------------------------------------------------

def _feature_lines() -> str:
    lines = []
    for f in FEATURES:
        phases = "any phase (a ball number)" if len(REFERENCE_PHASES[f.name]) == len(contact_sheet.PHASE_NAMES) \
            else " or ".join(REFERENCE_PHASES[f.name])
        lines.append(f"- {f.name} ({f.unit}, {f.source}, at {phases}): {f.means}")
    return "\n".join(lines)


CHECK_DESCRIPTION = f"""Measure one difference you saw between the player and the reference, on the same hits.

The code measures the feature on the player's hits and the reference's clean hits and answers SUPPORTED (the \
80% range of the difference is wholly on the side you said), NOT SUPPORTED (it includes zero, or goes the \
other way) or CANNOT MEASURE (no such number at that phase, a direction that doesn't apply, too few hits, or a \
measurement not trusted), with the numbers. Only SUPPORTED differences may be explained as differences.

Features against the reference (the fixed list):
{_feature_lines()}

Directions: more or less (a bigger or smaller number, as each feature says); further_forward or further_back \
(the hand against the front foot); earlier or later (read as contact further in front or further back of the \
front foot); more_closed or more_open (the forearm's roll at contact only).

With against="pro", the feature is one of PRO SHAPE's posture features ({", ".join(PRO_FEATURES)}) at top, \
forward, contact or finish, compared with the pros' 10-90% range; PRO SHAPE has no timing, speed or ball."""


def build_reference_tools(ref: ReferenceTools, run: Callable[..., str]) -> list[Any]:
    """The reference tools (and PRO SHAPE's, when its template is on file), wrapped for the SDK's tool runner.
    run is the coach agent's own wrapper (coach/session_agent.py): JSON out, numbers into this turn's allowed
    numbers, bad input back to Claude as a tool error."""

    def with_picture(call: Callable[[], dict[str, Any]], key: Callable[[dict[str, Any]], str]) -> list[dict[str, Any]]:
        text = run(call)
        data = ref.images.pop(key(json.loads(text)), None)
        blocks: list[dict[str, Any]] = [{"type": "text", "text": text}]
        if data is not None:
            blocks.append(vision_check.image_block(data))
        return blocks

    @beta_tool(eager_input_streaming=True)
    def list_references() -> str:
        """The reference sets on file: whose hits, which session and date, how many hits and clean hits, and which
        set the template in use was built from (with any lowered minimum).
        """
        return run(ref.list_references)

    @beta_tool(eager_input_streaming=True)
    def compare_to_reference(hit_ids: list[str], feature: str | None = None) -> str:
        """These hits beside the reference template, feature by feature.

        For each feature in the fixed list: the player's median over these clean hits, the reference's median and
        its 10th to 90th percentile band, the difference (yours minus the reference's) with its 80% range, whether
        that range is clear of zero, and where the player's median sits against the band. A feature either side
        can't give is CANNOT MEASURE, with the reason. Video measurements of the arm carry the virtual watch
        check's trust. These become the hits check_difference measures on this turn.

        Args:
            hit_ids: The player's hits to compare, usually one block (up to 30 hit ids).
            feature: Leave it out for every feature, or name one from the fixed list.
        """
        return run(lambda: ref.compare_to_reference(hit_ids, feature))

    @beta_tool(eager_input_streaming=True)
    def get_contact_sheet(hit_id: str, ref_hit_id: str | None = None) -> Any:
        """A picture of one of the player's hits above a reference hit, at five phases: backswing, top, forward,
        contact and finish.

        The top row is the player (orange skeleton), the bottom row the reference (violet skeleton). The only words
        on it are the phase names. Look only: never read a number off it; test what you see with check_difference.
        Returns the sheet_id that zoom needs.

        Args:
            hit_id: The player's hit.
            ref_hit_id: Leave it out: the code picks the reference hit whose launch speed is nearest the
                reference median.
        """
        return with_picture(lambda: ref.get_contact_sheet(hit_id, ref_hit_id), lambda d: str(d.get("sheet_id")))

    @beta_tool(eager_input_streaming=True)
    def zoom(sheet_id: str, panel: Literal[contact_sheet.PANELS],  # type: ignore[valid-type]
             box: list[float] | None = None) -> Any:
        """One panel of a contact sheet, enlarged up to twice its size, to look at a detail.

        Args:
            sheet_id: The sheet_id get_contact_sheet returned.
            panel: The row and phase, for example "you:contact" or "reference:top".
            box: Optional part of the panel as fractions [left, top, right, bottom], each 0 to 1, at least 0.1
                wide and tall. Leave it out for the whole panel.
        """
        return with_picture(lambda: ref.zoom(sheet_id, panel, box), lambda d: str(d.get("image_key")))

    @beta_tool(eager_input_streaming=True, description=CHECK_DESCRIPTION)
    def check_difference(feature: str, phase: Literal[contact_sheet.PHASE_NAMES],  # type: ignore[valid-type]
                         direction: Literal[DIRECTIONS],  # type: ignore[valid-type]
                         against: Literal["reference", "pro"] = "reference", hit_ids: list[str] | None = None) -> str:
        """Measure one difference you saw.

        Args:
            feature: A feature from the fixed list (or a PRO SHAPE feature with against="pro").
            phase: Where in the swing you saw it.
            direction: How the player differs from the reference (or the pros).
            against: "reference" (the default) or "pro" for PRO SHAPE.
            hit_ids: The player's hits to measure on. Leave it out to use this turn's compare_to_reference hits
                (in watch-both mode, the hits of the look).
        """
        return run(lambda: ref.check_difference(feature, phase, direction, against, hit_ids))

    tools: list[Any] = [list_references, compare_to_reference, get_contact_sheet, zoom, check_difference]
    if ref.pro is None:
        return tools
    spec = {s["name"]: s for s in PRO_TOOL_SPECS}
    group_note = (" The group is the player's 'compare me with' setting (men's, women's or all pros); when the "
                  "result's note says it fell back to all pros, say so. Shape only: never quote a pro speed, time "
                  "or ball.")

    @beta_tool(eager_input_streaming=True, name="list_pro_sources",
               description=spec["list_pro_sources"]["description"] + group_note)
    def list_pro_sources() -> str:
        return run(ref.list_pro_sources)

    @beta_tool(eager_input_streaming=True, name="get_pro_shape",
               description=spec["get_pro_shape"]["description"] + group_note)
    def get_pro_shape(phase: Literal[PRO_PHASES]) -> str:  # type: ignore[valid-type]
        """
        Args:
            phase: The phase mark.
        """
        return run(lambda: ref.get_pro_shape(phase))

    @beta_tool(eager_input_streaming=True, name="compare_to_pro_shape",
               description=spec["compare_to_pro_shape"]["description"] + group_note)
    def compare_to_pro_shape(hit_id: str) -> str:
        """
        Args:
            hit_id: The player's hit; the code finds its swing file.
        """
        return run(lambda: ref.compare_to_pro_shape(hit_id))

    return tools + [list_pro_sources, get_pro_shape, compare_to_pro_shape]


REFERENCE_PROMPT = """

The reference player: another player filmed the same way on the same court and measured by the same code. \
list_references says whose clean hits the template holds. compare_to_reference puts these hits beside it, \
feature by feature. The reference is a comparison, never a target: the fix still comes only from \
find_smallest_fix, and a fix's toward_reference only says whether it moves the player toward the reference's \
band. get_contact_sheet shows one hit above a reference hit at five phases: look only (zoom helps), never read a \
number off the picture, and test anything you see with check_difference. Call a difference real only when \
check_difference says SUPPORTED.\
"""

PRO_SHAPE_PROMPT = """

PRO SHAPE: list_pro_sources, get_pro_shape and compare_to_pro_shape compare posture with public pro clips. They \
are shape only: never quote a pro speed, time or ball, and never take a fix from them. When a result's note says \
the player's choice of men's or women's pros fell back to all pros, say so.\
"""


def prompt_for(ref: ReferenceTools | None) -> str:
    """The system prompt's paragraphs for the reference tools that are on."""
    if ref is None:
        return ""
    return REFERENCE_PROMPT + (PRO_SHAPE_PROMPT if ref.pro is not None else "")


def reference_tools_for(ctx: ToolContext, impl: CoachTools, asked: bool = False,
                        **kwargs: Any) -> ReferenceTools | None:
    """The reference tools for this session, or None when they are off (see the module docstring)."""
    kwargs.setdefault("sessions_dir", getattr(ctx, "sessions_dir", PROCESSED_SESSIONS))
    source = source_for(ctx.table, kwargs["sessions_dir"], kwargs.get("raw_dir", RAW_SESSIONS), asked=asked)
    return None if source is None else ReferenceTools(ctx, impl, source, **kwargs)


__all__ = ["CANNOT", "CHECK_DESCRIPTION", "LOOK_ONLY", "NOT_SUPPORTED", "ON_SCREEN", "PRO_SHAPE_PROMPT",
           "PRO_TOOL_NAMES", "REFERENCE_PROMPT", "ReferenceSource", "ReferenceTools", "ReferenceUnavailable",
           "SUPPORTED", "TOOL_NAMES", "build_reference_tools", "find_sheet", "find_template", "prompt_for",
           "reference_available", "reference_swing_for", "reference_tools_for", "source_for", "view_source"]
