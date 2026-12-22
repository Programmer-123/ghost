"""The OmniPreSense OPS243-A radar board over USB: set it up inside the UK band, listen, hand over a hit. Owner: aryan.

Commands are from the maker's API guide AN-010-AF (9 Sep 2026) and the four lines a trigger sends back are as the
maker's own rolling-buffer example expects them. No board has been plugged in yet, so the parts the guide leaves open
are checked at run time instead of trusted: which frequency the board really chose (`?F`), and whether four thousand
samples of each channel really came back.

The UK rule matters here. The board powers up at 24.125 GHz, transmitting, and the guide's list of settings it can
remember does not include the frequency. A plain Doppler radar may only use 24.150 to 24.250 GHz in the UK. So `start`
first turns the transmitter off, then moves the frequency, waits, reads it back, and turns the transmitter on only
when the answer is inside the band. power.py keeps the moment between power-up and that first command short.
"""

from __future__ import annotations

import json
import os
import re
import time
from collections.abc import Callable
from dataclasses import replace

import numpy as np

from . import core
from .parts import Radar, uk_ok
from .port import Port

SETTLE_S = 12.0  # the guide says 5 to 10 seconds "or longer" for a frequency change
APPEAR_S = 10.0  # longest wait for the board to show up after its power comes on
READ_S = 4.0  # longest wait for one reading
UK_STEP = 2  # T=2 is the board's highest step
RATES = {1_000: "SI", 5_000: "SV", 10_000: "SX", 20_000: "S2", 50_000: "SL", 100_000: "SC"}


class Ops243:
    """A board on a serial port. `label` is what its numbers may be called."""

    def __init__(self, path: str, radar: Radar, label: str = core.MEASURED, settle_s: float = SETTLE_S,
                 sleep: Callable[[float], None] = time.sleep, power: Callable[[bool], None] | None = None) -> None:
        if radar.pre % 128 or not 0 <= radar.pre <= 4096 or radar.n != 4096:
            raise core.KitError("the board gives 4096 samples, with the part before the trigger in steps of 128")
        self.path, self.radar, self.label = path, radar, label
        self.settle_s, self.sleep, self.power = settle_s, sleep, power
        self.port: Port | None = None
        self.about: dict[str, str] = {}

    # ---- talking ------------------------------------------------------------------------------------------------

    def _send(self, cmd: str) -> None:
        """A command that sets a number ends with a carriage return; the rest act on their second letter."""
        assert self.port is not None
        self.port.write(cmd + "\r" if re.search(r"\d$", cmd) and len(cmd) > 2 else cmd)

    def _ask(self, cmd: str, quiet_s: float = 0.4) -> list[str]:
        assert self.port is not None
        self.port.drain()
        self._send(cmd)
        out = []
        while (ln := self.port.line(quiet_s)) is not None:
            if ln:
                out.append(ln)
        return out

    # ---- the four things the box needs -----------------------------------------------------------------------------

    def start(self) -> None:
        """Power, port, transmitter off, settings, UK frequency, check, transmitter on."""
        self.close()
        if self.power is not None:
            self.sleep(0.5)
            self.power(True)
            end = time.monotonic() + APPEAR_S
            while not os.path.exists(self.path) and time.monotonic() < end:
                time.sleep(0.02)
        self.port = Port(self.path)
        self._send("PI")
        self.port.drain(0.2)
        self.about = {}
        for ln in self._ask("??"):
            plain = ln.replace("\u201c", '"').replace("\u201d", '"')
            for key, val in re.findall(r'"(\w+)"\s*:\s*"?([^",}]+)"?', plain):
                self.about[key] = val.strip()
        product = self.about.get("Product", "")
        if "OPS243" not in product:
            raise core.KitError(f"the device at {self.path} says it is {product or 'nothing'!r}, not an OPS243 radar")
        rate = int(self.radar.fs_hz)
        self._send(RATES.get(rate, f"S={rate // 1000}"))
        self._send(f"S#{self.radar.pre // 128}")
        self._send(f"T={UK_STEP}")
        self.sleep(self.settle_s)
        f_hz = self.frequency()
        if not uk_ok(f_hz):
            self._send("PI")
            raise core.KitError(f"the radar chose {f_hz / 1e9:.3f} GHz, which a radar like this may not use in the UK "
                                "(24.150 to 24.250 GHz). Its transmitter is off. Ask the maker for the right setting")
        self.radar = replace(self.radar, f_hz=f_hz)  # the speeds follow the frequency the board says it uses
        self._send("PA")
        self.port.drain(0.1)

    def frequency(self) -> float:
        got = [float(m) for ln in self._ask("?F") for m in re.findall(r"\d{2}\.\d+", ln)]
        if len(got) != 1:
            raise core.KitError("the radar did not say which frequency it is on, so its transmitter stays off")
        return got[0] * 1e9

    def arm(self) -> None:
        """Start listening. The board falls idle after each reading, so this comes before every hit."""
        assert self.port is not None
        self.port.drain(0.01)
        self._send("GC")

    def fetch(self) -> np.ndarray:
        """Trigger, then the 4096 complex samples around it."""
        assert self.port is not None
        self._send("S!")
        got: dict[str, np.ndarray] = {}
        end = time.monotonic() + READ_S
        while len(got) < 2:
            ln = self.port.line(max(0.0, end - time.monotonic()))
            if ln is None:
                raise core.KitError("the radar did not send its reading in time: check its USB cable")
            m = re.match(r'\s*\{\s*"([IQ])"\s*:', ln)
            if not m:
                continue  # the two time lines, or an echo
            try:
                x = np.asarray(json.loads(ln)[m.group(1)], float)
            except (json.JSONDecodeError, TypeError, ValueError) as exc:
                raise core.LostShot("the radar sent a broken reading: one shot is lost") from exc
            if x.shape != (self.radar.n,) or not np.all(np.isfinite(x)):
                raise core.LostShot(f"the radar sent {x.size} samples, not {self.radar.n}: one shot is lost")
            got[m.group(1)] = x
        return got["I"] + 1j * got["Q"]

    def close(self) -> None:
        if self.port is not None:
            try:
                self._send("PI")
            except core.KitError:
                pass
            self.port.close()
            self.port = None
        if self.power is not None:
            self.power(False)
            self.port = None
