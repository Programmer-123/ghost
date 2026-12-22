"""A pretend OPS243-A on a real serial line, so the box's own code runs unchanged with no radar. Owner: aryan.

It is a pair of linked terminals (a pty): the driver opens one end as if it were /dev/ttyACM0, and a thread on the
other end answers the way the maker's guide says the board does. When triggered it sends the next MOCK reading. It
keeps a list of everything it was told, and of whether it was transmitting outside the UK band, for the tests.
"""

from __future__ import annotations

import json
import os
import select
import termios
import threading
from collections.abc import Callable

import numpy as np

from . import core

STEP_GHZ = 0.018  # what the guide says one step of T is; its own end points disagree, so the driver asks


class FakeBoard:
    """`readings`: called at each trigger, returns complex samples in converter steps."""

    def __init__(self, readings: Callable[[], np.ndarray], step_ghz: float = STEP_GHZ, chunk: int = 4096) -> None:
        self.readings, self.step_ghz, self.chunk = readings, step_ghz, chunk
        self.master, slave = os.openpty()
        attr = termios.tcgetattr(slave)
        attr[0] = attr[1] = attr[3] = 0
        termios.tcsetattr(slave, termios.TCSANOW, attr)
        self.path = os.ttyname(slave)
        self._slave = slave
        self.heard: list[str] = []
        self.on_air = True  # it powers up transmitting, as the guide implies
        self.rolling = False
        self.t_step = 0
        self.air_steps: list[int] = []  # every frequency step used while listening for hits
        self.fault: str | None = None  # the tests set this: "short", "silent" or "garbled"
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _say(self, text: str) -> None:
        data = (text + "\r\n").encode("ascii")
        while data and not self._stop.is_set():
            _, ready, _ = select.select([], [self.master], [], 0.2)
            if ready:
                data = data[os.write(self.master, data[:self.chunk]):]

    def _run(self) -> None:
        buf = ""
        while not self._stop.is_set():
            ready, _, _ = select.select([self.master], [], [], 0.05)
            if not ready:
                continue
            try:
                buf += os.read(self.master, 1024).decode("ascii", errors="replace")
            except OSError:
                return
            while buf:
                numbered = len(buf) >= 2 and buf[1] in "=#" or buf[:2] in ("R>", "R<", "M>", "M<")
                if numbered:
                    if "\r" not in buf:
                        break
                    cmd, buf = buf.split("\r", 1)
                elif len(buf) >= 2:
                    cmd, buf = buf[:2], buf[2:]
                else:
                    break
                self._obey(cmd)

    def _obey(self, cmd: str) -> None:
        self.heard.append(cmd)
        if cmd == "??":
            for ln in ('{"Product":"OPS243"}', '{"Version":"1.3.9"}', '{"SamplingRate":10000, "resolution":0.0607}',
                       '{"SampleSize":1024}', '{"PowerMode":"Continuous"}'):
                self._say(ln)
        elif cmd == "?F":
            self._say(json.dumps({"OutputFrequency": round(24.125 + self.t_step * self.step_ghz, 3)}))
        elif cmd == "PI":
            self.on_air = self.rolling = False
        elif cmd == "PA":
            self.on_air = True
        elif cmd == "GC":
            self.on_air = self.rolling = True
            self.air_steps.append(self.t_step)
        elif cmd.startswith("T="):
            self.t_step = int(cmd[2:])
        elif cmd == "S!" and self.rolling:
            self.rolling = False
            if self.fault == "silent":
                return
            z = self.readings()
            i, q = (np.asarray(x, int) + 2048 for x in (z.real, z.imag))  # the converter counts from 0
            if self.fault == "short":
                i = i[:-7]
            self._say('{"sample_time":"12.345"}')
            self._say('{"trigger_time":"12.396"}')
            text = '{"I":[' + ",".join(map(str, i)) + "]}"
            self._say(text[:-40] if self.fault == "garbled" else text)
            self._say('{"Q":[' + ",".join(map(str, q)) + "]}")

    def close(self) -> None:
        self._stop.set()
        self._thread.join(timeout=2.0)
        for fd in (self.master, self._slave):
            try:
                os.close(fd)
            except OSError:
                pass


def shots(radar, stand, ball, world, rng: np.random.Generator, truth: list, session: int = 0,
          rcs_dbsm: float | None = None) -> Callable[[], np.ndarray]:
    """A source of MOCK readings for FakeBoard. What was really hit goes into `truth`."""
    from . import scene

    rcs = scene.ball_draw(ball, radar, rng) if rcs_dbsm is None else rcs_dbsm

    def one() -> np.ndarray:
        s = scene.shoot(radar, stand, ball, world, rng, rcs)
        truth.append(s.speed)
        return s.iq

    if radar.n != 4096:
        raise core.KitError("the pretend board sends 4096 samples")
    return one
