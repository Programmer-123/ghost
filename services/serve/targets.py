"""Target mode for the serve: a target zone in the service box for each block, read, checked, said in words.
Owner: aryan.

A block is the serves you call one target for, as the label page tags them (w wide, t T, y body): serve already
keeps a target per serve (CALLED) and an ASSUMED spot per target (court.TARGET_BOX, --target-wide, --target-t,
written into the table's `assumed`). Target mode gives a target a zone of its own. The serve session's config
(a YAML or JSON file, say data/raw/serve/<day>/session.yaml next to the clip) may hold a `targets:` map, target
to zone, in box coordinates (court.py: side from the middle of the centre service line, + wide; depth beyond the
net):

    targets:
      wide:
        side: deuce            # the box you serve into: deuce or ad (the session's side, labels meta)
        from_centre_m: 3.62    # the zone's middle, from the centre line towards the sideline
        from_net_m: 5.40       # the zone's middle, beyond the net (the service line is at 6.40)
        half_width_m: 0.50     # optional, default 0.50: the zone reaches this far either side
        half_depth_m: 0.75     # optional, default 0.75: and this far nearer the net and deeper

Other keys of the file are ignored. `python -m serve table --targets FILE` checks it against the labels (every zone
for the session's side) and writes it into the table (`assumed.target_zones`), and each zone's middle becomes its
target's spot (dist_to_target_m, the aim map). `python -m serve report` then adds Target practice (practice.py).
`python -m serve targets FILE` prints each block's zone in plain words. The /ghost/target/serve page writes the
snippet. A zone is cut off at the box's lines (lines are in): a serve in the zone is always in. Every number here
is ASSUMED: set by the player, not measured. The default zone (STANDARD_HALF_M) is this package's choice.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from serve import court as ct
from serve.errors import BadInputError

STANDARD_HALF_M = (0.50, 0.75)  # (half width, half depth): a zone 1.0 m across and 1.5 m deep (ASSUMED)
TIGHT_HALF_M = (0.30, 0.50)  # the web page's smaller zone
KEYS = ("side", "from_centre_m", "from_net_m", "half_width_m", "half_depth_m")
SIDE_MIN_M, SIDE_MAX_M = -ct.CENTRE_LINE_HALF_M, ct.BOX_WIDTH_M  # the box across, in box coordinates
DEPTH_MAX_M = ct.SERVICE_FROM_NET_M


class TargetsError(BadInputError):
    """A targets: entry that is not a zone in a service box (command-line exit code 2)."""


def _m(v: float) -> str:
    return f"{v:.2f} m"


@dataclass(frozen=True)
class Zone:
    """One block's zone: its middle and half sizes in box coordinates, for a serve from `side`."""
    block: str  # the target you call: wide, T or body
    side: str
    from_centre_m: float
    from_net_m: float
    half_width_m: float = STANDARD_HALF_M[0]
    half_depth_m: float = STANDARD_HALF_M[1]

    @property
    def side_lo(self) -> float:
        return max(self.from_centre_m - self.half_width_m, SIDE_MIN_M)

    @property
    def side_hi(self) -> float:
        return min(self.from_centre_m + self.half_width_m, SIDE_MAX_M)

    @property
    def depth_lo(self) -> float:
        return max(self.from_net_m - self.half_depth_m, 0.0)

    @property
    def depth_hi(self) -> float:
        return min(self.from_net_m + self.half_depth_m, DEPTH_MAX_M)

    @property
    def standard(self) -> bool:
        return (math.isclose(self.half_width_m, STANDARD_HALF_M[0])
                and math.isclose(self.half_depth_m, STANDARD_HALF_M[1]))

    @property
    def area_m2(self) -> float:
        return (self.side_hi - self.side_lo) * (self.depth_hi - self.depth_lo)

    def spot(self) -> tuple[float, float]:
        """The zone's middle as court.TARGET_BOX holds a target spot: (side_m, depth_m)."""
        return self.from_centre_m, self.from_net_m

    def cut(self) -> list[str]:
        """The box lines the zone is cut off at."""
        out = []
        if self.from_centre_m + self.half_width_m > SIDE_MAX_M + 1e-9:
            out.append("the sideline")
        if self.from_centre_m - self.half_width_m < SIDE_MIN_M - 1e-9:
            out.append("the centre line")
        if self.from_net_m + self.half_depth_m > DEPTH_MAX_M + 1e-9:
            out.append("the service line")
        if self.from_net_m - self.half_depth_m < -1e-9:
            out.append("the net")
        return out

    def as_yaml(self) -> dict[str, Any]:
        return {"side": self.side, "from_centre_m": self.from_centre_m, "from_net_m": self.from_net_m,
                "half_width_m": self.half_width_m, "half_depth_m": self.half_depth_m}

    def place_words(self) -> str:
        """Where the zone's middle is, every number as the file writes it (the web page's describe says the same)."""
        return f"{place(self.from_centre_m, self.from_net_m)}, {self.side} box"

    def words(self) -> str:
        cut = self.cut()
        size = (f"the zone reaches {_m(self.half_width_m)} either side and {_m(self.half_depth_m)} nearer the net "
                f"and deeper" + (" (Ghost's standard zone)" if self.standard else ""))
        return f"{self.place_words()}; {size}" + (f", cut off at {' and '.join(cut)}" if cut else "")


def place(from_centre_m: float, from_net_m: float) -> str:
    """A point in the box in words: from the centre line, beyond the net, and against the service line."""
    across = "on the centre line" if abs(from_centre_m) < 0.005 else f"{_m(from_centre_m)} from the centre line"
    d = ct.SERVICE_FROM_NET_M - from_net_m
    line = "on the service line" if abs(d) < 0.005 else f"{_m(d)} short of the service line"
    return f"{across}, {_m(from_net_m)} beyond the net ({line})"


def _num(v: Any, where: str, key: str) -> float:
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)):
        raise TargetsError(f"{where}: {key} must be a number in metres (got {v!r})")
    return float(v)


def block_name(key: Any) -> str:
    """A targets: key as the target you call (wide, T or body; any letter case), or TargetsError."""
    k = str(key).strip()
    for t in ct.TARGETS:
        if k.lower() == t.lower():
            return t
    raise TargetsError(f"targets: {key!r} is not a target you call on the label page: use wide, T or body (the "
                       "serves you tag w, t or y)")


def parse_entry(block: str, entry: Any, where: str) -> Zone:
    """One zone, checked: a known side, its middle inside the box, positive half sizes no bigger than the box."""
    if not isinstance(entry, dict):
        raise TargetsError(f"{where}: expected side, from_centre_m and from_net_m under it (got {entry!r})")
    extra = sorted(str(k) for k in entry if k not in KEYS)
    if extra:
        raise TargetsError(f"{where}: unknown key(s) {extra}; a zone has only {', '.join(KEYS)}")
    for k in KEYS[:3]:
        if k not in entry:
            raise TargetsError(f"{where}: {k} is missing")
    side = str(entry["side"]).strip().lower()
    if side not in ct.SIDES:
        raise TargetsError(f"{where}: side must be deuce or ad (got {entry['side']!r})")
    x = _num(entry["from_centre_m"], where, "from_centre_m")
    y = _num(entry["from_net_m"], where, "from_net_m")
    if not SIDE_MIN_M <= x <= SIDE_MAX_M:
        raise TargetsError(f"{where}: from_centre_m {x} is outside the box ({SIDE_MIN_M} to {SIDE_MAX_M}: the centre "
                           "line to the singles sideline)")
    if not 0.0 < y <= DEPTH_MAX_M:
        raise TargetsError(f"{where}: from_net_m {y} must be above 0 and at most {DEPTH_MAX_M} (the service line)")
    hw = _num(entry.get("half_width_m", STANDARD_HALF_M[0]), where, "half_width_m")
    hd = _num(entry.get("half_depth_m", STANDARD_HALF_M[1]), where, "half_depth_m")
    if not 0.0 < hw <= ct.BOX_WIDTH_M:
        raise TargetsError(f"{where}: half_width_m {hw} must be above 0 and at most {ct.BOX_WIDTH_M} (the box)")
    if not 0.0 < hd <= DEPTH_MAX_M:
        raise TargetsError(f"{where}: half_depth_m {hd} must be above 0 and at most {DEPTH_MAX_M} (the box)")
    return Zone(block, side, x, y, hw, hd)


def plan(raw: Any) -> dict[str, Zone]:
    """Every block's zone from the config's targets: map, in the file's order (TargetsError when one is wrong)."""
    if not isinstance(raw, dict):
        raise TargetsError("the targets file: expected a mapping at the top, with targets: in it")
    t = raw.get("targets")
    if not isinstance(t, dict) or not t:
        raise TargetsError("the targets file has no targets: map (target to zone): paste the snippet from "
                           "/ghost/target/serve")
    out: dict[str, Zone] = {}
    for k, v in t.items():
        name = block_name(k)
        if name in out:
            raise TargetsError(f"targets: {name} is given twice")
        out[name] = parse_entry(name, v, f"targets: {k}")
    return out


def read(path: str | Path) -> Any:
    """A YAML or JSON targets file as it is, unchecked."""
    import yaml

    from serve import io

    p = io.check_file(path)
    try:
        return yaml.safe_load(p.read_text(encoding="utf-8"))
    except (yaml.YAMLError, UnicodeDecodeError) as exc:
        raise TargetsError(f"{p} is not readable YAML or JSON ({exc})") from exc


def load(path: str | Path) -> dict[str, Zone]:
    """The zones in a YAML or JSON targets file."""
    return plan(read(path))


def is_mock(raw: Any) -> bool:
    """True when the file says it is made up (`mock: true` at the top, as serve/mock.py writes it)."""
    return isinstance(raw, dict) and raw.get("mock") is True


def check_side(zones: dict[str, Zone], side: str) -> None:
    """Every zone must be in the box the session's serves go to (TargetsError naming the fix)."""
    bad = [z.block for z in zones.values() if z.side != side]
    if bad:
        raise TargetsError(f"the zone for {', '.join(bad)} is in the {zones[bad[0]].side} box, but this session "
                           f"serves from the {side} side (the labels say so): set side: {side}, or label the session "
                           "with --side")


def to_json(zones: dict[str, Zone]) -> dict[str, dict[str, Any]]:
    """The zones as the table's assumed.target_zones holds them."""
    return {k: z.as_yaml() for k, z in zones.items()}


def from_table(table: dict[str, Any]) -> dict[str, Zone]:
    """The zones a serve table was built with (empty when it has none)."""
    raw = (table.get("assumed") or {}).get("target_zones")
    if not raw:
        return {}
    return plan({"targets": raw})


def check_lines(zones: dict[str, Zone], side: str | None = None, called: dict[str, int] | None = None) -> list[str]:
    """Each block's zone in plain words, for python -m serve targets. With the session's side (and how many
    serves were called for each target), a zone in the wrong box and a block with no zone are said too."""
    lines = []
    names = list(zones) + [t for t in ct.TARGETS if t not in zones]
    for b in names:
        z = zones.get(b)
        n = "" if called is None else f" ({called.get(b, 0)} serves called {b})"
        if z is None:
            if called is None or called.get(b, 0):
                lines.append(f"Block {b}{n}: no zone, so serves you call {b} are not judged in Target practice.")
            continue
        wrong = f" Not this session's box: it serves from the {side} side." if side and z.side != side else ""
        lines.append(f"Block {b}{n}: {z.words()}.{wrong}")
    if called and called.get("", 0):
        lines.append(f"{called['']} serves have no target called: they are not judged.")
    return lines


__all__ = ["STANDARD_HALF_M", "TIGHT_HALF_M", "TargetsError", "Zone", "block_name", "check_lines", "check_side",
           "from_table", "is_mock", "load", "parse_entry", "place", "plan", "read", "to_json"]
