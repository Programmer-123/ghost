"""The column map: which header in the export means which field, and which values mean what. Owner: aryan.

The map lives in columns.yaml beside this file, with the public source of every alias (confirmed in a public
reader of real exports, or ASSUMED). Pass your own map with --columns; it is merged over the default (a user's
alias is added to the default ones). svimport never guesses: a header the map does not know, a required field
with no header, two headers for one field, or a value outside a field's list stops the import (ImportRefused,
exit 2) with the names listed, so you can add them to the map.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

DEFAULT_MAP = Path(__file__).with_name("columns.yaml")
TABLES = ("shots", "points", "settings")


class ImportRefused(ValueError):
    """The export does not match the column map (the message lists what to add)."""


def _merge(base: dict[str, Any], extra: dict[str, Any]) -> None:
    """extra over base, recursively: a user's alias is added to the default ones, a user's value replaces one."""
    for key, val in extra.items():
        if isinstance(val, dict) and isinstance(base.get(key), dict):
            _merge(base[key], val)
        else:
            base[key] = val


def load(path: str | Path | None = None) -> dict[str, Any]:
    """The default map, with a user's map merged over it field by field."""
    cmap = yaml.safe_load(DEFAULT_MAP.read_text(encoding="utf-8"))
    if path:
        try:
            extra = yaml.safe_load(Path(path).expanduser().read_text(encoding="utf-8")) or {}
        except (OSError, yaml.YAMLError) as exc:
            raise ImportRefused(f"--columns {path}: not a readable YAML map ({exc})") from None
        if not isinstance(extra, dict):
            raise ImportRefused(f"--columns {path}: the map must be a mapping")
        _merge(cmap, extra)
    return cmap


def _norm(h: Any) -> str:
    return " ".join(str(h).split()) if h is not None else ""


@dataclass
class Resolved:
    """A table's headers resolved: field -> column index, the header used, and the alias's source."""

    table: str
    index: dict[str, int]
    header: dict[str, str]
    source: dict[str, str]
    ignored: list[str]


def resolve(table: str, headers: list[Any], cmap: dict[str, Any], allow_extra: bool = False) -> Resolved:
    """Map one sheet's header row to fields (module doc); ImportRefused on anything unknown or missing."""
    fields: dict[str, dict[str, Any]] = cmap.get(table) or {}
    known_unused = {_norm(k).lower() for k in (cmap.get(f"{table}_known_unused") or {})}
    lookup: dict[str, tuple[str, str]] = {}
    for field, spec in fields.items():
        for alias, src in (spec.get("aliases") or {}).items():
            lookup.setdefault(_norm(alias).lower(), (field, str(src)))
    index: dict[str, int] = {}
    header: dict[str, str] = {}
    source: dict[str, str] = {}
    unknown: list[str] = []
    twice: list[str] = []
    ignored: list[str] = []
    for i, h in enumerate(headers):
        name = _norm(h)
        if not name:
            continue
        key = name.lower()
        if key in lookup:
            field, src = lookup[key]
            if field in index:
                twice.append(f"{field} ({header[field]!r} and {name!r})")
                continue
            index[field], header[field], source[field] = i, name, src
        elif key in known_unused:
            ignored.append(name)
        else:
            unknown.append(name)
    problems = []
    if unknown and not allow_extra:
        problems.append(f"unknown column(s) in the {table} sheet: {', '.join(repr(u) for u in unknown)}. Add each "
                        f"to columns.yaml under {table} (as an alias of a field) or {table}_known_unused, or pass "
                        "--allow-extra to read past them")
    if twice:
        problems.append(f"two headers for one field in the {table} sheet: {'; '.join(twice)}")
    missing = [f for f, spec in fields.items() if spec.get("required") and f not in index]
    if missing:
        problems.append(f"required field(s) with no column in the {table} sheet: {', '.join(missing)} (aliases "
                        + "; ".join(f"{f}: {', '.join(repr(a) for a in fields[f]['aliases'])}" for f in missing)
                        + ")")
    if problems:
        raise ImportRefused(". ".join(problems) + ".")
    return Resolved(table, index, header, source, ignored + ([] if not allow_extra else unknown))


def values(cmap: dict[str, Any], field: str) -> dict[str, str]:
    return {str(k).lower(): ("" if v is None else str(v)) for k, v in (cmap["values"].get(field) or {}).items()}


def map_value(cmap: dict[str, Any], field: str, raw: Any, bad: dict[str, set[str]]) -> str | None:
    """A raw value through the map's value list; None for an empty cell; an unknown value is noted in bad."""
    if raw is None or (isinstance(raw, str) and not raw.strip()):
        return None
    table = values(cmap, field)
    key = " ".join(str(raw).split()).lower()
    if key in table:
        return table[key]
    bad.setdefault(field, set()).add(str(raw))
    return None


def refuse_values(bad: dict[str, set[str]], table: str) -> None:
    if bad:
        raise ImportRefused(f"value(s) the map does not know in the {table} sheet: "
                            + "; ".join(f"{f}: {', '.join(sorted(repr(v) for v in vs))}" for f, vs in bad.items())
                            + ". Add them to columns.yaml under values.")


__all__ = ["DEFAULT_MAP", "ImportRefused", "Resolved", "load", "map_value", "refuse_values", "resolve", "values"]
