"""All of twoview's file reading and writing: session.yaml, detection folders, tie files, reports. Owner: aryan.

Nothing here writes into data/raw or over an existing processed file: reports go only where the
caller's --json or --out says. The detection folder layout that `twoview.validate --real` reads is
described at read_detections.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from acoustic.geometry import Geometry, load_geometry

from twoview.court import from_tape
from twoview.errors import InputError


@dataclass(frozen=True)
class Session:
    """session.yaml as twoview uses it. Positions are in the right-hander's court (a left-hander's is mirrored)."""

    hand: str
    phone: np.ndarray
    contact: np.ndarray
    target: np.ndarray
    sound_speed: float
    geometry: Geometry = field(repr=False, default=None)


def read_session(path: str | Path) -> Session:
    """Read session.yaml with the repo's own reader (acoustic.geometry)."""
    try:
        g = load_geometry(path)
    except (OSError, ValueError) as e:
        raise InputError(f"could not read the session file {path}: {e}") from None

    def right(p: np.ndarray) -> np.ndarray:
        return from_tape(g.forehand_x(p[0]), p[2], p[1], "R")

    return Session(hand="R" if g.hand == "right" else "L", phone=right(g.phone), contact=right(g.contact),
                   target=right(g.target), sound_speed=g.c, geometry=g)


def write_json(path: str | Path, payload: dict[str, Any]) -> Path:
    """Write a report as JSON. Every twoview report carries report_only: true."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)

    def plain(o: Any) -> Any:
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, (np.floating, np.integer, np.bool_)):
            return o.item()
        if isinstance(o, Path):
            return str(o)
        raise TypeError(f"cannot write {type(o).__name__} as JSON")

    p.write_text(json.dumps({"report_only": True, **payload}, indent=2, default=plain) + "\n", encoding="utf-8")
    return p
