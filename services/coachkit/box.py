"""The box itself: hear a hit, fetch the radar's last fifth of a second, work out the speed, write it down.
Owner: aryan.

One thread runs the loop below; page.py serves the coach's phone from another. Any fault that a coach could fix is
shown on the page in words, and the loop tries again; the box never shows an old number as if it were new.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Iterable
from typing import Protocol

import numpy as np

from . import core, report, speed, trigger
from .parts import Ball, Radar, Stand
from .store import Store

RETRY_S = 3.0
LEARN_FROM = 3  # hits whose ball the radar really saw, before the ear settles on how loud a hit is here
LOST_MAX = 3  # this many broken readings in a row and the radar is started again


class Board(Protocol):
    """What the box needs from a radar (ops243.Ops243, or a pretend one in the tests)."""

    radar: Radar
    label: str

    def start(self) -> None: ...

    def arm(self) -> None: ...

    def fetch(self) -> np.ndarray: ...

    def close(self) -> None: ...


class Box:
    """Runs until `stop` is set. `sound` gives blocks of samples in -1 to 1."""

    def __init__(self, board: Board, sound: Iterable[np.ndarray], store: Store, ball: Ball, stand: Stand,
                 ear: trigger.Ear | None = None, late_s: float | None = None, outbound: int = -1) -> None:
        if board.label != store.label:
            raise core.KitError(f"a {board.label} radar cannot write to a {store.label} session")
        self.board, self.sound, self.store = board, sound, store
        self.ball, self.stand, self.outbound = ball, stand, outbound
        self.ear = ear or trigger.Ear()
        self.late_s = trigger.late_s(stand.behind_m) if late_s is None else late_s
        self.stop = threading.Event()
        self.state = "starting"
        self.trouble = ""
        self.lost = 0
        self.loud: list[float] = []
        self.clock = time.monotonic

    def one_hit(self, heard_unix: float, loud_db: float) -> dict:
        """The trigger has just fired: fetch, read, write."""
        self.state = "reading"
        try:
            iq = self.board.fetch()
        except core.LostShot as exc:
            self.lost += 1
            row = self.store.add(None, None, str(exc), t_unix=heard_unix - self.late_s)
            if self.lost >= LOST_MAX:
                self.lost = 0
                raise core.KitError(f"{LOST_MAX} broken readings in a row: check the radar's USB cable") from exc
            return row
        self.lost = 0
        r = speed.read(iq, self.board.radar, self.ball, self.stand, outbound=self.outbound, late_s=self.late_s)
        row = self.store.add(r.speed, r.sd, r.why, t_unix=heard_unix - self.late_s, iq=iq,
                             extra={"score": round(r.score, 1), "snr_db": None if r.snr_db is None else
                                    round(r.snr_db, 1), "loud_db": round(loud_db, 1), "ball": self.ball.name})
        if r.speed is not None and len(self.loud) < LEARN_FROM:
            self.loud.append(loud_db)
            if len(self.loud) == LEARN_FROM:
                self.ear.learn(self.loud)
        return row

    def run(self) -> None:
        """Start the board, then one pass per hit. Returns when the sound ends or `stop` is set."""
        while not self.stop.is_set():
            try:
                self.state = "starting"
                self.board.start()
                self.board.arm()
                self.trouble, self.state = "", "ready"
                skip = 0  # sound that piled up while a reading was fetched is too old to trigger on
                for block in self.sound:
                    if self.stop.is_set():
                        return
                    heard = self.ear.feed(block)
                    skip = max(0, skip - len(block))
                    if heard and not skip:
                        t0 = self.clock()
                        self.one_hit(time.time(), heard[-1][1])
                        self.board.arm()
                        self.state = "ready"
                        skip = int((self.clock() - t0) * trigger.RATE)
                return
            except core.KitError as exc:
                self.trouble, self.state = str(exc), "stopped"
                self.stop.wait(RETRY_S)

    def snapshot(self) -> dict:
        """What the page shows. The verdict is the report's, on the coach's own marks, once both sets are full."""
        now = self.store.snapshot()
        rows = [r for r in list(self.store.rows) if r["player"] == now["player"]]
        said = report.compare(rows, report.BY_HAND, now["player"])
        return {"state": self.state, "trouble": self.trouble, "ball": self.ball.name, **now,
                "verdict": "" if said["verdict"] == "NOT ENOUGH BALLS" else said["words"]}
