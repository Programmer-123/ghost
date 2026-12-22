"""The hand-typed points sheet (points.yaml): read it, check it, and rebuild the score from it. Owner: aryan.

rallytrack has no scoring, so the score is typed by hand, one line per point, and every number that comes only
from it is labelled COUNT (typed by hand). The sheet:

    kind: tactics_points
    mock: false                  # true only for `python -m tactics mock`
    format: {best_of: 1, games_to: 6, tiebreak_at: 6, tiebreak_to: 7, no_ad: false}
    first_server: wearer         # wearer (the player with the watch) or other
    points:
      - {rally: "s1:r0", server: wearer, winner: wearer, how: winner, serve: first}
      - {rally: null, server: wearer, winner: other, how: double fault}

`rally` is the rally's key in rallytrack's table (the start of its shot_id, "<session>:r<rally_id>"), or its
rally_id when one session is given, or null for a point that was not filmed or had no rally (a double fault).
`how` (optional) is winner, forced error, unforced error or double fault, said of the point's last shot. `serve`
(optional) is the serve that started the rally: first or second.

The score: a game is won at 4 points and 2 clear (with no_ad, the point at 40-40 decides it); a set at games_to
and 2 clear, or by a tiebreak at tiebreak_at games all, won at tiebreak_to points and 2 clear (tiebreak_at: null
plays an advantage set). Serve changes every game; in a tiebreak the first point is served by the player whose turn
it is, then two each. The sheet's server is checked against the server the score says.

Pressure points, from the wearer's side: a break point (the receiver is one point from the game, for or against
the wearer), deuce (40-40 or later at level, or no_ad's deciding point), a set point (one point would win the set,
for or against; a match point is a set point too) and 30-30. Every other point is an other point.
"""

from __future__ import annotations

from typing import Any

from tactics.io import TacticsError, read_yaml

WHO = ("wearer", "other")
HOW = ("winner", "forced error", "unforced error", "double fault")
SERVES = ("first", "second")
FORMAT = {"best_of": 1, "games_to": 6, "tiebreak_at": 6, "tiebreak_to": 7, "no_ad": False}
TOP_KEYS = {"kind", "mock", "label", "wearer", "format", "first_server", "points", "note"}
POINT_KEYS = {"rally", "server", "winner", "how", "serve", "note"}
PRESSURE_KINDS = ("break_point", "deuce", "set_point", "thirty_all")
THIRTY = 2  # points: 30 is the second point of a game


def other(who: str) -> str:
    return "other" if who == "wearer" else "wearer"


def _fmt(raw: Any, errors: list[str]) -> dict[str, Any]:
    fmt = dict(FORMAT)
    if raw is None:
        return fmt
    if not isinstance(raw, dict):
        errors.append("format: a mapping of best_of, games_to, tiebreak_at, tiebreak_to, no_ad")
        return fmt
    for k, v in raw.items():
        if k not in FORMAT:
            errors.append(f"format: unknown key {k!r} (known: {', '.join(FORMAT)})")
        elif k == "no_ad":
            if not isinstance(v, bool):
                errors.append("format.no_ad: true or false")
            else:
                fmt[k] = v
        elif k == "tiebreak_at" and v is None:
            fmt[k] = None
        elif isinstance(v, bool) or not isinstance(v, int) or v < 1:
            errors.append(f"format.{k}: a whole number of at least 1")
        else:
            fmt[k] = v
    if fmt["best_of"] % 2 == 0:
        errors.append("format.best_of: an odd number of sets (1, 3 or 5)")
    return fmt


def parse(data: Any) -> tuple[dict[str, Any], list[str]]:
    """(the sheet, every problem found). Nothing is guessed: a problem is reported, never fixed."""
    errors: list[str] = []
    if not isinstance(data, dict):
        return {}, ["points.yaml: expected a mapping with kind, format, first_server and points at the top"]
    for k in data:
        if k not in TOP_KEYS:
            errors.append(f"unknown key {k!r} at the top (known: {', '.join(sorted(TOP_KEYS))})")
    if data.get("kind", "tactics_points") != "tactics_points":
        errors.append("kind: must be tactics_points")
    mock = data.get("mock", False)
    if not isinstance(mock, bool):
        errors.append("mock: true or false")
        mock = False
    fmt = _fmt(data.get("format"), errors)
    raw_pts = data.get("points")
    if not isinstance(raw_pts, list) or not raw_pts:
        errors.append("points: a list with one line per point")
        raw_pts = []
    pts: list[dict[str, Any]] = []
    seen: dict[str, int] = {}
    for i, p in enumerate(raw_pts):
        where = f"point {i + 1}"
        if not isinstance(p, dict):
            errors.append(f"{where}: a mapping like {{rally: ..., server: wearer, winner: other}}")
            continue
        for k in p:
            if k not in POINT_KEYS:
                errors.append(f"{where}: unknown key {k!r} (known: {', '.join(sorted(POINT_KEYS))})")
        srv, win = p.get("server"), p.get("winner")
        if srv not in WHO:
            errors.append(f"{where}: server must be wearer or other, not {srv!r}")
        if win not in WHO:
            errors.append(f"{where}: winner must be wearer or other, not {win!r}")
        how = p.get("how")
        if how is not None and how not in HOW:
            errors.append(f"{where}: how must be one of {', '.join(HOW)} (or left out), not {how!r}")
        serve = p.get("serve")
        if serve is not None and serve not in SERVES:
            errors.append(f"{where}: serve must be first or second (or left out), not {serve!r}")
        if how == "double fault":
            if srv in WHO and win == srv:
                errors.append(f"{where}: a double fault is won by the receiver, not the server")
            if serve == "first":
                errors.append(f"{where}: a double fault ends on the second serve, not the first")
        rally = p.get("rally")
        if rally is not None and (isinstance(rally, bool) or not isinstance(rally, (str, int))):
            errors.append(f"{where}: rally is a rally key (text), a rally_id (a whole number) or null")
            rally = None
        if rally is not None:
            key = str(rally)
            if key in seen:
                errors.append(f"{where}: rally {key!r} is already point {seen[key] + 1}")
            seen[key] = i
        pts.append({"i": i, "rally": rally, "server": srv, "winner": win, "how": how, "serve": serve})
    first = data.get("first_server", pts[0]["server"] if pts else None)
    if first not in WHO:
        errors.append(f"first_server: wearer or other, not {first!r}")
        first = "wearer"
    return {"mock": mock, "format": fmt, "first_server": first, "points": pts,
            "wearer": data.get("wearer")}, errors


def _one_from_game(a: int, b: int, tb: bool, fmt: dict[str, Any]) -> bool:
    """True when a player on a points (the other on b) wins the game, or the tiebreak, with the next point."""
    if tb:
        return a + 1 >= fmt["tiebreak_to"] and a + 1 - b >= 2
    if fmt["no_ad"] and a == 3 and b == 3:
        return True
    return a + 1 >= 4 and a + 1 - b >= 2


def _game_won(a: int, b: int, tb: bool, fmt: dict[str, Any]) -> bool:
    if tb:
        return a >= fmt["tiebreak_to"] and a - b >= 2
    if fmt["no_ad"] and a == 4 and b == 3:
        return True
    return a >= 4 and a - b >= 2


def _set_won(g: int, o: int, fmt: dict[str, Any], by_tiebreak: bool) -> bool:
    if by_tiebreak:
        return True
    return g >= fmt["games_to"] and g - o >= 2


def _one_from_set(g: int, o: int, tb: bool, fmt: dict[str, Any]) -> bool:
    """True when winning the current game would win the set."""
    return tb or _set_won(g + 1, o, fmt, False)


class Scorer:
    """The score as points are added in order (the rules in the module doc). peek() says what the next point is."""

    def __init__(self, fmt: dict[str, Any], first_server: str) -> None:
        self.fmt = fmt
        self.to_win = fmt["best_of"] // 2 + 1
        self.sets = {"wearer": 0, "other": 0}
        self.games = {"wearer": 0, "other": 0}
        self.pts = {"wearer": 0, "other": 0}
        self.set_scores: list[dict[str, int]] = []
        self.game_server = first_server
        self.tb_first = first_server
        self.tb_points = 0
        self.set_no, self.game_no, self.games_played = 1, 1, 0
        self.over = False

    def tiebreak(self) -> bool:
        at = self.fmt["tiebreak_at"]
        return at is not None and self.games["wearer"] == self.games["other"] == at

    def peek(self) -> dict[str, Any]:
        """The next point's server, score before it and pressure flags."""
        fmt, pts, games = self.fmt, self.pts, self.games
        tb = self.tiebreak()
        if tb:
            srv = self.tb_first if ((self.tb_points + 1) // 2) % 2 == 0 else other(self.tb_first)
        else:
            srv = self.game_server
        ret = other(srv)
        s, r = pts[srv], pts[ret]
        flags: dict[str, Any] = {"break_point": "", "deuce": False, "set_point": "", "match_point": "",
                                 "thirty_all": False}
        if not tb and _one_from_game(r, s, False, fmt):
            flags["break_point"] = "for" if ret == "wearer" else "against"
        flags["deuce"] = bool(not tb and s >= 3 and s == r)
        flags["thirty_all"] = bool(not tb and s == THIRTY and r == THIRTY)
        for side in WHO:
            if _one_from_game(pts[side], pts[other(side)], tb, fmt) and \
                    _one_from_set(games[side], games[other(side)], tb, fmt):
                flags["set_point"] = "for" if side == "wearer" else "against"
                if self.sets[side] + 1 >= self.to_win:
                    flags["match_point"] = flags["set_point"]
        kinds = [k for k in PRESSURE_KINDS if flags[k]]
        in_game = self.tb_points if tb else pts["wearer"] + pts["other"]
        return {"set_no": self.set_no, "game_no": self.game_no, "games_played": self.games_played,
                "tiebreak": tb, "server_by_score": srv, "on_serve": srv == "wearer",
                "deuce_court": in_game % 2 == 0, "games_before": dict(games), "points_before": dict(pts),
                "sets_before": dict(self.sets), **flags, "pressure_kinds": kinds, "pressure": bool(kinds)}

    def add(self, winner: str) -> None:
        w = winner
        tb = self.tiebreak()
        self.pts[w] += 1
        if tb:
            self.tb_points += 1
        if not _game_won(self.pts[w], self.pts[other(w)], tb, self.fmt):
            return
        self.games[w] += 1
        self.pts = {"wearer": 0, "other": 0}
        self.game_no += 1
        self.games_played += 1
        if tb:
            self.game_server = other(self.tb_first)
            self.tb_points = 0
        else:
            self.game_server = other(self.game_server)
        if _set_won(self.games[w], self.games[other(w)], self.fmt, tb):
            self.sets[w] += 1
            self.set_scores.append(dict(self.games))
            self.games = {"wearer": 0, "other": 0}
            self.set_no += 1
            self.game_no = 1
            if self.sets[w] >= self.to_win:
                self.over = True
        self.tb_first = self.game_server

    def result(self, n_points: int) -> dict[str, Any]:
        return {"sets": dict(self.sets), "set_scores": list(self.set_scores), "games_now": dict(self.games),
                "points_now": dict(self.pts), "finished": self.over, "n_points": n_points}


def score(sheet: dict[str, Any]) -> tuple[list[dict[str, Any]], dict[str, Any], list[str]]:
    """(each point with its score before it and its flags, the result, problems): the rebuild in the module doc."""
    sc = Scorer(sheet["format"], sheet["first_server"])
    errors: list[str] = []
    out = []
    for p in sheet["points"]:
        where = f"point {p['i'] + 1}"
        if sc.over:
            errors.append(f"{where}: the match was already over; nothing may follow its last point")
            break
        now = sc.peek()
        if p["server"] in WHO and p["server"] != now["server_by_score"]:
            errors.append(f"{where}: the sheet says {p['server']} served, but by the score "
                          f"{now['server_by_score']} serves (set {now['set_no']}, game {now['game_no']})")
        out.append({**p, **now, "won": p["winner"] == "wearer"})
        if p["winner"] in WHO:
            sc.add(p["winner"])
    return out, sc.result(len(out)), errors


def load(path: str) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any]]:
    """Read and check points.yaml; refuse (TacticsError, every problem listed) when anything is wrong."""
    sheet, errors = parse(read_yaml(path))
    scored, result, more = ([], {}, []) if errors else score(sheet)
    errors += more
    if errors:
        shown = errors[:40]
        tail = f"\n  ... and {len(errors) - 40} more" if len(errors) > 40 else ""
        raise TacticsError(f"{path}: {len(errors)} problem(s) in the points sheet:\n  " + "\n  ".join(shown) + tail)
    return sheet, scored, result


__all__ = ["FORMAT", "HOW", "PRESSURE_KINDS", "SERVES", "Scorer", "WHO", "load", "other", "parse", "score"]
