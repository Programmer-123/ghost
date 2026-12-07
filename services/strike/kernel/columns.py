"""Strikes from a sensor's table through a column map the user writes, and back again. Owner: aryan.

A sensor's export (a CSV file from a radar, a launch monitor or any other device) has its own column names and
units, and they differ between makers and versions. The kernel never guesses them: the user writes a column map
that says which column holds which of the pack's features and outcomes, and in which unit. The map is checked
against the pack and the file before any row is read: a column the map names but the file lacks is refused by
name, and so is a field the pack does not have or a unit with no exact conversion. Columns the map does not name
are kept as text in the strike's extras, in the file's order, so the table round trips.

A column map as a plain dict (strike/io.py reads one from a YAML file):

    label: MEASURED            # MEASURED for a real export, MOCK for a made-up one; nothing else
    player: player1            # constants for what no column holds, each optional
    session: 2026-12-12-practice
    block: normal
    missing: ["", "-"]         # cells that mean "not measured" (default: only an empty cell)
    columns:
      Shot: {field: id}        # id, player, session, block or time, or one of the pack's features and outcomes
      Speed: {field: speed_mps, unit: mph}
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from strike.kernel.event import MEASURED, MOCK, StrikeError, StrikeEvent
from strike.kernel.pack import SportPack

# (unit in the file, unit in the pack) -> factor. Each is exact by definition: the international yard (1959) for
# yd, ft, in and mph, and the metric prefixes for the rest.
CONVERSIONS: dict[tuple[str, str], float] = {
    ("mph", "m/s"): 0.44704,
    ("km/h", "m/s"): 1.0 / 3.6,
    ("yd", "m"): 0.9144,
    ("ft", "m"): 0.3048,
    ("in", "m"): 0.0254,
    ("in", "mm"): 25.4,
    ("cm", "m"): 0.01,
    ("mm", "m"): 0.001,
    ("cm", "mm"): 10.0,
    ("m", "mm"): 1000.0,
    ("ms", "s"): 0.001,
    ("rad", "deg"): 180.0 / math.pi,
}
TEXT_FIELDS = ("id", "player", "session", "block")  # kept as the file wrote them
TIME_UNIT = "s"
MAP_KEYS = ("label", "player", "session", "block", "missing", "columns")


class ColumnMapError(StrikeError):
    """A column map that doesn't fit the pack or the file, or a cell that isn't a number."""


@dataclass(frozen=True)
class MapEntry:
    column: str  # the file's column name, exactly
    field: str  # what it holds: one of TEXT_FIELDS, "time", or a feature or outcome of the pack
    unit: str | None = None  # the file's unit when it differs from the pack's


@dataclass(frozen=True)
class ColumnMap:
    entries: tuple[MapEntry, ...]
    label: str
    constants: dict[str, Any] = field(default_factory=dict)  # player, session or block when no column holds it
    missing: tuple[str, ...] = ("",)


def column_map(spec: Any) -> ColumnMap:
    """A ColumnMap from a plain dict, every problem named."""
    if not isinstance(spec, dict):
        raise ColumnMapError("a column map is a mapping with 'label' and 'columns' (see strike/kernel/columns.py)")
    unknown = sorted(set(spec) - set(MAP_KEYS))
    if unknown:
        raise ColumnMapError(f"the column map has keys {unknown} it doesn't know; its keys are {', '.join(MAP_KEYS)}")
    label = spec.get("label")
    if label not in (MEASURED, MOCK):
        raise ColumnMapError(f"the column map's label is {label!r}: say MEASURED for a real export or MOCK for a "
                             "made-up one")
    columns = spec.get("columns")
    if not isinstance(columns, dict) or not columns:
        raise ColumnMapError("the column map has no 'columns': map each file column to a field")
    entries = []
    for column, e in columns.items():
        e = {"field": e} if isinstance(e, str) else e
        if not isinstance(e, dict) or not isinstance(e.get("field"), str) or set(e) - {"field", "unit"}:
            raise ColumnMapError(f"column {column!r}: write {{field: <name>}} or {{field: <name>, unit: <unit>}}")
        unit = e.get("unit")
        if unit is not None and not isinstance(unit, str):
            raise ColumnMapError(f"column {column!r}: the unit must be text, such as mph")
        entries.append(MapEntry(column=str(column), field=e["field"], unit=unit))
    fields = [e.field for e in entries]
    twice = sorted({f for f in fields if fields.count(f) > 1})
    if twice:
        raise ColumnMapError(f"the column map gives {twice} to more than one column; give each field one column")
    missing = spec.get("missing", [""])
    if not isinstance(missing, list) or not all(isinstance(m, str) for m in missing) or not missing:
        raise ColumnMapError("'missing' is a list of the cells that mean not measured, such as ['', '-']")
    constants = {k: spec[k] for k in ("player", "session", "block") if k in spec}
    return ColumnMap(entries=tuple(entries), label=label, constants=constants, missing=tuple(missing))


def _units(pack: SportPack) -> dict[str, str]:
    return {**{f.name: f.unit for f in pack.features}, **{o.name: o.unit for o in pack.outcomes}}


def factors(cmap: ColumnMap, pack: SportPack, header: Sequence[str]) -> dict[str, float]:
    """{column: the factor from the file's unit to the pack's} for every numeric column the map names, after
    checking the map against the pack and the file's header."""
    twice = sorted({c for c in header if list(header).count(c) > 1})
    if twice:
        raise ColumnMapError(f"the file has more than one column called {twice}; rename them so each is unique")
    absent = [e.column for e in cmap.entries if e.column not in header]
    if absent:
        raise ColumnMapError(f"the column map names {absent}, but the file has no such column; its columns are "
                             f"{list(header)}")
    units = _units(pack)
    out: dict[str, float] = {}
    for e in cmap.entries:
        if e.field in TEXT_FIELDS:
            if e.unit is not None:
                raise ColumnMapError(f"column {e.column!r} holds {e.field}, which is text and has no unit")
            continue
        if e.field != "time" and e.field not in units:
            raise ColumnMapError(f"column {e.column!r}: the {pack.name} pack has no field {e.field!r}; its fields "
                                 f"are {', '.join(TEXT_FIELDS)}, time and {', '.join(units)}")
        want = TIME_UNIT if e.field == "time" else units[e.field]
        if e.unit is None or e.unit == want:
            out[e.column] = 1.0
        elif (e.unit, want) in CONVERSIONS:
            out[e.column] = CONVERSIONS[(e.unit, want)]
        else:
            known = ", ".join(f"{a} to {b}" for a, b in CONVERSIONS)
            raise ColumnMapError(f"column {e.column!r}: no exact conversion from {e.unit!r} to {want!r} (the unit "
                                 f"of {e.field}); the known ones are {known}")
    return out


def _number(cell: str, column: str, row: int) -> float:
    try:
        v = float(cell)
    except ValueError:
        raise ColumnMapError(f"row {row}, column {column!r}: {cell!r} is not a number; add it to the map's "
                             "'missing' list if it means not measured") from None
    if not math.isfinite(v):
        raise ColumnMapError(f"row {row}, column {column!r}: {cell!r} is not a finite number")
    return v


def to_events(pack: SportPack, header: Sequence[str], rows: Sequence[dict[str, str]],
              cmap: ColumnMap) -> list[StrikeEvent]:
    """One strike per row, in the pack's units, labelled as the map says. Without an id column, the id is the row
    number (from 1)."""
    scale = factors(cmap, pack, header)
    by_column = {e.column: e for e in cmap.entries}
    features = set(pack.feature_names)
    events = []
    for i, row in enumerate(rows, start=1):
        ident: dict[str, Any] = {"id": i, "player": cmap.constants.get("player"),
                                 "session": cmap.constants.get("session"), "block": cmap.constants.get("block"),
                                 "time": None}
        feats: dict[str, Any] = {}
        outs: dict[str, Any] = {}
        extras: dict[str, Any] = {}
        for column in header:
            cell = row.get(column, "")
            e = by_column.get(column)
            if e is None:
                extras[column] = cell
            elif e.field in TEXT_FIELDS:
                ident[e.field] = cell
            else:
                v = None if cell.strip() in cmap.missing else _number(cell, column, i) * scale[column]
                if e.field == "time":
                    ident["time"] = v
                elif e.field in features:
                    feats[e.field] = v
                else:
                    outs[e.field] = v
        events.append(StrikeEvent(**ident, features=feats, outcomes=outs, quality={}, label=cmap.label,
                                  extras=extras, fields=tuple(header)))
    return events


def to_rows(pack: SportPack, events: Sequence[StrikeEvent], cmap: ColumnMap) -> tuple[list[str], list[dict[str, str]]]:
    """(header, rows) back in the file's own columns and units. A number is written so that it reads back as the
    same float; a value that was not measured is written as the map's first 'missing' cell."""
    headers = {e.fields for e in events}
    if len(headers) != 1 or not next(iter(headers)):
        raise ColumnMapError("these strikes don't come from one table with known columns, so they can't be "
                             "written back through a column map")
    header = list(next(iter(headers)))
    scale = factors(cmap, pack, header)
    by_column = {e.column: e for e in cmap.entries}
    out = []
    for ev in events:
        row: dict[str, str] = {}
        for column in header:
            e = by_column.get(column)
            if e is None:
                row[column] = str(ev.extras.get(column, ""))
            elif e.field in TEXT_FIELDS:
                v = getattr(ev, e.field)
                row[column] = "" if v is None else str(v)
            else:
                v = ev.time if e.field == "time" else ev.features.get(e.field, ev.outcomes.get(e.field))
                row[column] = cmap.missing[0] if v is None else repr(float(v) / scale[column])
        out.append(row)
    return header, out


__all__ = ["CONVERSIONS", "ColumnMap", "ColumnMapError", "MapEntry", "column_map", "factors", "to_events",
           "to_rows"]
