"""The radar boards, the balls and where the box stands: every hardware number in one place. Owner: aryan.

A radar's strength is one number, `link_db`: the signal-to-noise ratio (dB) it would give on a 1 m^2 target at 1 m in
one second of listening. For any target: snr = link_db + rcs_dbsm - 40 log10(range_m) + 10 log10(seconds) - the loss
for being off the beam's middle. The boards' makers do not publish it, so it is worked back (PREDICTED) from what
they do publish, and those routes disagree by 14 dB for the same board. That gap is the largest unknown in the kit.

UK band (Ofcom IR 2030, 23 Oct 2026 issue): a plain Doppler radar must sit in 24.150 to 24.250 GHz. The 24.050 to
24.150 GHz part needs a sweep this radar does not have, and the board starts up at 24.125 GHz, so the box sends the
band command each time it starts. 10.575 to 10.600 GHz is also open to it.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

from . import core

UK_BANDS_HZ = ((10.575e9, 10.600e9), (24.150e9, 24.250e9))  # radiodetermination without a sweep condition


def uk_ok(f_hz: float) -> bool:
    return any(lo <= f_hz <= hi for lo, hi in UK_BANDS_HZ)


@dataclass(frozen=True)
class Radar:
    name: str
    f_hz: float
    link_db: float
    link_from: str  # where link_db comes from
    az_deg: float  # full width of the beam at half power, across
    el_deg: float  # and up and down
    fs_hz: float
    n: int  # samples in one reading
    pre: int  # of which this many come before the trigger
    bits: int = 12
    noise_lsb: float = 1.5  # rms noise at the converter, in steps. ASSUMED

    @property
    def lam(self) -> float:
        return core.C0 / self.f_hz

    @property
    def top_speed(self) -> float:
        """The fastest speed the sampling can tell apart, one way."""
        return 0.5 * self.fs_hz * self.lam / 2.0

    def loss_db(self, az_deg: float, el_deg: float) -> float:
        """Two-way loss off the beam's middle: a Gaussian beam with side lobes 40 dB down (ASSUMED shape)."""
        return min(40.0, 24.0 * ((az_deg / self.az_deg) ** 2 + (el_deg / self.el_deg) ** 2))


def link_from_claim(range_m: float, rcs_dbsm: float, snr_db: float, seconds: float) -> float:
    """link_db worked back from "sees a target of this size at this range"."""
    return snr_db - rcs_dbsm + 40.0 * math.log10(range_m) - 10.0 * math.log10(seconds)


# OmniPreSense's page says the OPS243-A sees a car at 100 m and a person at 25 m. ASSUMED: a car returns +10 dBsm, a
# person 0 dBsm, and "sees" means 10 dB in its default 1024 samples at 10 kHz.
LINK_CAR = link_from_claim(100.0, 10.0, 10.0, 0.1024)
LINK_PERSON = link_from_claim(25.0, 0.0, 10.0, 0.1024)
# RFbeam's own range formula for its K-MC1_LP: 6 dB in 1 kHz on a -35 dBsm target at 7 m.
LINK_RFBEAM = link_from_claim(7.0, -35.0, 6.0, 1e-3)
# Microwave Solutions MDU4220 sheet: 20 dBm e.i.r.p., 14 dBi, -89 dBm for 10 dB in 77 Hz.
LINK_MDU4220 = 20.0 + 14.0 + 20.0 * math.log10(core.C0 / 10.5875e9) - 30.0 * math.log10(4 * math.pi) + 99.0 \
    + 10.0 * math.log10(77.0)

OPS243A = Radar("OPS243-A", 24.161e9, LINK_CAR, "maker's car at 100 m", 20.0, 24.0, 20_000.0, 4096, 1024)
OPS243A_LOW = replace(OPS243A, link_db=LINK_PERSON, link_from="maker's person at 25 m")
OPS243A_GOLF = replace(OPS243A, fs_hz=50_000.0, pre=1024)
XBAND = Radar("MDU4220 (10.587 GHz)", 10.5875e9, LINK_MDU4220, "maker's sensitivity figure", 36.0, 18.0, 20_000.0,
              4096, 1024)


@dataclass(frozen=True)
class Ball:
    name: str
    mass_kg: float
    diameter_m: float
    cd: float
    slowest_mps: float  # the speeds the estimator looks between
    fastest_mps: float
    win_s: float  # length of the pieces a reading is cut into (s)

    @property
    def k_drag(self) -> float:
        """Drag per metre: dv/dt = -k_drag v^2."""
        return 1.20 * self.cd * math.pi * self.diameter_m ** 2 / (8.0 * self.mass_kg)

    @property
    def k_lift(self) -> float:
        return self.k_drag / self.cd


# Masses and sizes from the rules of each sport; drag ASSUMED (tennis as in rallytrack's table).
BALLS = {
    "tennis": Ball("tennis", 0.0577, 0.0670, 0.507, 12.0, 60.0, 0.0192),
    "golf": Ball("golf", 0.0459, 0.0427, 0.25, 35.0, 85.0, 0.0064),
    "padel": Ball("padel", 0.0577, 0.0655, 0.507, 12.0, 60.0, 0.0192),
}
DRAG_SD = 0.12  # share of k_drag, ASSUMED


@dataclass(frozen=True)
class Stand:
    """Where the box is, as the coach sets it up, and where it expects the ball to be hit. Distances in metres."""

    behind_m: float = 2.5  # behind the place the ball is hit
    side_m: float = 0.0  # across from the line through that place
    height_m: float = 1.0
    tilt_deg: float = 4.0  # the beam's middle, up from level
    hit_height_m: float = 0.95
    launch_deg: float = 6.0  # a usual launch angle, up from level
    offset_sd: float = 0.40  # how far the ball's line may pass from where `offset_m` puts it
    along_sd: float = 0.45  # how far the real hit may be from the planned place, towards or away from the box

    @property
    def offset_m(self) -> float:
        """How far a usual shot's line passes from the box: this is what makes a radar read low."""
        up = math.radians(self.launch_deg)
        rise = self.behind_m * math.sin(up) + (self.height_m - self.hit_height_m) * math.cos(up)
        return math.hypot(self.side_m, rise)


TENNIS_STAND = Stand()
GOLF_STAND = Stand(behind_m=1.5, side_m=0.0, height_m=0.25, tilt_deg=10.0, hit_height_m=0.05, launch_deg=14.0,
                   offset_sd=0.20, along_sd=0.10)
