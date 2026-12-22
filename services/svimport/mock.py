"""A MOCK SwingVision-style export: a made-up two-set match between two made-up players. Owner: aryan.

For the tests and the screenshots only. Nothing here is a real player, a real match or SwingVision's own data:
the Settings sheet says so in a "Ghost MOCK" column, so svimport labels every number IMPORTED (MOCK) and the
page carries the MOCK banner. The sheets and headers follow columns.yaml (the spellings public readers of real
exports use); the values are drawn from fixed made-up rules with a fixed seed:

- every point is played out with tennis scoring (tiebreak at 6-6), the server changing each game and ends
  changing after every odd game; the host (the recording account) is the player.
- a serve's speed is drawn first and its depth grows with speed, so faster serves land longer and go out more
  (the "what your in shots did differently" finding has something to find); a rally shot likewise.
- a point ends on a shot that is out or in the net (the hitter loses it), or on an unreturned shot (the hitter
  wins it). Speeds are in mph, as in a US export.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from svimport import court, xlsx

PLAYER, OPPONENT = "Mock Player", "Mock Opponent"
SHOT_HEAD = ["Point", "Shot", "Player", "Type", "Stroke", "Result", "Video Time", "Hit Side", "Hit Zone", "Spin",
             "Speed (MPH)", "Bounce (x)", "Bounce (y)", "Hit (x)", "Hit (y)", "Direction"]
POINT_HEAD = ["Set", "Game", "Point", "Match Server", "Point Winner", "Detail"]
SET_HEAD = ["Set", "Set Winner", "Host Score", "Guest Score"]
# made-up rules: (mean mph, sd mph), mean depth beyond the net (m), depth per mph, depth sd, side sd (m)
SERVE = {"first": (100.0, 7.0, 5.4, 0.09, 0.8, 1.3), "second": (78.0, 5.0, 4.6, 0.05, 0.8, 1.1)}
RALLY = {"forehand": (62.0, 7.0, 9.3, 0.25, 1.0, 2.2), "backhand": (56.0, 6.0, 9.4, 0.25, 1.0, 2.0),
         "volley": (38.0, 6.0, 6.0, 0.05, 1.6, 2.2)}
SKILL = {PLAYER: 1.0, OPPONENT: 0.92}


class _Match:
    def __init__(self, seed: int) -> None:
        self.rng = np.random.default_rng(seed)
        self.t = 30.0
        self.counter = 0
        self.shots: list[list[Any]] = []
        self.points: list[list[Any]] = []

    def _land(self, hitter: str, near: bool, row: dict[str, Any], x: float, y: float) -> None:
        cx, cy = (x, y) if near else (-x, court.LENGTH_M - y)
        row["Bounce (x)"], row["Bounce (y)"] = round(cx, 3), round(cy, 3)

    def _shot(self, point_no: int, shot_no: int, hitter: str, near: bool, zone: str, kind: str, stroke: str,
              spin: str, mph: float, depth_m: float, x_m: float, in_box: bool | None, net: bool) -> dict[str, Any]:
        row: dict[str, Any] = {"Point": point_no, "Shot": shot_no, "Player": hitter, "Type": kind,
                               "Stroke": stroke, "Video Time": round(self.t, 2), "Hit Side": "near" if near else
                               "far", "Hit Zone": zone, "Spin": spin, "Speed (MPH)": round(mph, 1),
                               "Hit (x)": round((1.5 if zone == "deuce" else -1.5) * (1 if near else -1), 2),
                               "Hit (y)": round(-0.3 if near else court.LENGTH_M + 0.3, 2),
                               "Direction": str(self.rng.choice(["cross", "line", "middle"]))}
        if net:
            row["Result"] = "Net"
        else:
            row["Result"] = "In" if in_box else "Out"
            self._land(hitter, near, row, x_m, court.NET_Y_M + depth_m)
        self.t += float(self.rng.uniform(0.9, 1.4))
        self.shots.append([row.get(h) for h in SHOT_HEAD])
        return row

    def serve(self, point_no: int, shot_no: int, server: str, near: bool, zone: str, which: str) -> bool:
        mean, sd, d0, k, dsd, xsd = SERVE[which]
        mph = float(self.rng.normal(mean, sd)) * SKILL[server]
        depth = d0 + k * (mph - mean) + float(self.rng.normal(0, dsd))
        side = abs(float(self.rng.normal(2.0, xsd)))
        x = court.wide_sign(zone) * side
        net = depth < 0.6
        in_box = (not net) and 0.0 <= depth <= court.SERVICE_FROM_NET_M and side <= court.BOX_WIDTH_M
        spin = "flat" if which == "first" else str(self.rng.choice(["kick", "slice"]))
        self._shot(point_no, shot_no, server, near, zone, f"{which}_serve", "Serve", spin.title(), mph,
                   depth, x, in_box, net)
        return bool(in_box)

    def rally_shot(self, point_no: int, shot_no: int, hitter: str, near: bool, kind: str) -> bool:
        stroke = str(self.rng.choice(["forehand", "backhand", "volley"], p=[0.55, 0.38, 0.07]))
        mean, sd, d0, k, dsd, xsd = RALLY[stroke]
        mph = float(self.rng.normal(mean, sd)) * SKILL[hitter]
        depth = d0 + k * (mph - mean) + float(self.rng.normal(0, dsd))
        x = float(self.rng.normal(0, xsd))
        net = depth < 0.5 or self.rng.random() < 0.03
        ok = (not net) and depth <= court.NET_Y_M and abs(x) <= court.SINGLES_WIDTH_M / 2
        name = {"forehand": "Forehand", "backhand": "Backhand", "volley": str(self.rng.choice(
            ["Forehand Volley", "Backhand Volley"]))}[stroke]
        spin = str(self.rng.choice(["Topspin", "Flat", "Slice"], p=[0.6, 0.25, 0.15]))
        self._shot(point_no, shot_no, hitter, near, str(self.rng.choice(["deuce", "ad"])), kind, name, spin, mph,
                   depth, x, ok, net)
        return bool(ok)

    def point(self, server: str, server_near: bool, zone: str) -> str:
        """Play one point; the winner's name."""
        self.counter += 1
        other = OPPONENT if server == PLAYER else PLAYER
        n = 1
        if not self.serve(self.counter, n, server, server_near, zone, "first"):
            n += 1
            if not self.serve(self.counter, n, server, server_near, zone, "second"):
                return other
        hitter, near = other, not server_near
        kinds = ["first_return", "serve_plus_one", "return_plus_one"]
        while True:
            n += 1
            if self.rng.random() < 0.16 * SKILL[hitter] and n > 2:
                return other if hitter == server else server  # the last shot went unreturned
            if not self.rally_shot(self.counter, n, hitter, near, kinds[n - 2] if n - 2 < 3 else "in_play"):
                return other if hitter == server else server
            hitter, near = (other if hitter == server else server), not near


def match(seed: int = 7) -> dict[str, list[list[Any]]]:
    """The made-up match's sheets."""
    m = _Match(seed)
    sets_rows = [SET_HEAD]
    server = PLAYER
    game_index = 0
    for set_no in (1, 2):
        games = {PLAYER: 0, OPPONENT: 0}
        game_no = 0
        while True:
            game_no += 1
            tb = games[PLAYER] == 6 and games[OPPONENT] == 6
            pts = {PLAYER: 0, OPPONENT: 0}
            pno = 0
            first_server = server
            while True:
                pno += 1
                if tb:
                    srv = first_server if ((pno - 1 + 1) // 2) % 2 == 0 else (
                        OPPONENT if first_server == PLAYER else PLAYER)
                else:
                    srv = server
                ends = ((game_index + 1) // 2) % 2
                player_near = ends == 0
                near = player_near if srv == PLAYER else not player_near
                total = pts[PLAYER] + pts[OPPONENT]
                zone = "deuce" if total % 2 == 0 else "ad"
                w = m.point(srv, near, zone)
                pts[w] += 1
                m.points.append([set_no, game_no, pno, "host" if srv == PLAYER else "guest",
                                 "host" if w == PLAYER else "guest", ""])
                a, b = pts[w], pts[OPPONENT if w == PLAYER else PLAYER]
                if a >= (7 if tb else 4) and a - b >= 2:
                    games[w] += 1
                    break
            server = OPPONENT if server == PLAYER else PLAYER
            game_index += 1
            ga, gb = games[PLAYER], games[OPPONENT]
            if (max(ga, gb) >= 6 and abs(ga - gb) >= 2) or max(ga, gb) == 7:
                sets_rows.append([set_no, "host" if ga > gb else "guest", ga, gb])
                break
    return {"Settings": [["Host Team", "Guest Team", "Ghost MOCK"],
                         [PLAYER, OPPONENT, "MOCK: made up by python -m svimport mock, not a real export"]],
            "Sets": sets_rows, "Games": [["Set", "Game", "Server", "Game Winner"]],
            "Points": [POINT_HEAD] + m.points, "Shots": [SHOT_HEAD] + m.shots}


def write(out: Path, seed: int = 7) -> Path:
    """Write the MOCK export as <out>/mock-swingvision-export.xlsx."""
    return xlsx.write(Path(out) / "mock-swingvision-export.xlsx", match(seed))


__all__ = ["OPPONENT", "PLAYER", "match", "write"]
