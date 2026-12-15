"""The sport table: every number that differs between sports sits here, so cricket can follow on the same core.
Owner: aryan.

Every number is ASSUMED. Mass, diameter and drag are as quoted in sports-engines/specs/tennis.md and
cricket_bowling.md and were not checked again. ITF's rebound rule as quoted there (135 to 147 cm from 254 cm) gives a
restitution of 0.73 to 0.76 (PREDICTED), which is where 0.75 comes from. The contact time is the commonly quoted 4 to
5 ms, not checked here. Clay and grass rows are marked "not validated"; hard is the default. `run` and `validate`
refuse a sport whose column is not complete ("cricket is not built yet").
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from rallytrack.core import RallyError

AIR_DENSITY = 1.20  # kg/m3, ASSUMED
G = 9.81


@dataclass(frozen=True)
class Surface:
    name: str
    e: float  # restitution: vertical speed out = -e x vertical speed in
    e_sd: float
    k: float  # horizontal keep: horizontal velocity out = k x horizontal velocity in
    k_sd: float
    tc_s: float  # contact time
    tc_sd_s: float
    validated: bool  # False: a row with no MOCK or real test behind it


@dataclass(frozen=True)
class Sport:
    name: str
    built: bool
    mass_kg: float
    diameter_m: float
    cd: float
    cd_sd: float
    lift_sd: float  # prior SD for c1 and c2
    top_speed_mps: float
    slowest_mps: float
    channel: str
    court: str
    row_is: str
    surfaces: dict[str, Surface] = field(default_factory=dict)

    @property
    def radius_m(self) -> float:
        return self.diameter_m / 2.0

    @property
    def area_m2(self) -> float:
        return math.pi * self.radius_m ** 2

    @property
    def k_drag(self) -> float:
        """kD = rho Cd A / (2 m), per m."""
        return AIR_DENSITY * self.cd * self.area_m2 / (2.0 * self.mass_kg)

    @property
    def k_lift(self) -> float:
        """kL = rho A / (2 m), per m: lift is kL |v|^2 c."""
        return AIR_DENSITY * self.area_m2 / (2.0 * self.mass_kg)

    def surface(self, name: str = "hard") -> Surface:
        if name not in self.surfaces:
            raise RallyError(f"surface {name!r} is not in the {self.name} table; use one of {', '.join(self.surfaces)}")
        return self.surfaces[name]


TENNIS = Sport(
    name="tennis", built=True, mass_kg=0.0577, diameter_m=0.0670, cd=0.507, cd_sd=0.507 * 0.12, lift_sd=0.2,
    top_speed_mps=75.0, slowest_mps=3.0, channel="yellowness", court="tennis singles",
    row_is="a shot: hit, first bounce",
    surfaces={
        "hard": Surface("hard", 0.75, 0.05, 0.65, 0.15, 0.0045, 0.001, True),
        "clay": Surface("clay", 0.75, 0.05, 0.60, 0.15, 0.0045, 0.001, False),
        "grass": Surface("grass", 0.70, 0.05, 0.70, 0.15, 0.0045, 0.001, False),
    })

# A placeholder: the column is not complete, so run and validate refuse it.
CRICKET = Sport(
    name="cricket", built=False, mass_kg=0.1595, diameter_m=0.072, cd=0.45, cd_sd=0.05, lift_sd=float("nan"),
    top_speed_mps=float("nan"), slowest_mps=float("nan"), channel="red or white ball: to be set",
    court="pitch, creases, stumps: not built", row_is="a delivery: release, pitch bounce, bat or stumps", surfaces={})

SPORTS = {"tennis": TENNIS, "cricket": CRICKET}


def get(name: str) -> Sport:
    if name not in SPORTS:
        raise RallyError(f"sport {name!r} is not in the table; use one of {', '.join(SPORTS)}")
    s = SPORTS[name]
    if not s.built:
        raise RallyError(f"{name} is not built yet: its column of the sport table is not complete")
    return s


def assumed_rows(sport: Sport, surface: str = "hard") -> dict[str, float | str]:
    """Every ASSUMED number of the sport and surface, for the JSON and validate's header."""
    s = sport.surface(surface)
    return {"sport": sport.name, "surface": s.name, "surface_validated": s.validated, "mass_kg": sport.mass_kg,
            "diameter_m": sport.diameter_m, "cd": sport.cd, "cd_sd": round(sport.cd_sd, 4),
            "k_drag_per_m": round(sport.k_drag, 5), "k_lift_per_m": round(sport.k_lift, 5),
            "lift_prior_sd": sport.lift_sd, "air_density": AIR_DENSITY, "restitution": s.e, "restitution_sd": s.e_sd,
            "horizontal_keep": s.k, "horizontal_keep_sd": s.k_sd, "contact_time_s": s.tc_s,
            "contact_time_sd_s": s.tc_sd_s, "top_speed_mps": sport.top_speed_mps, "slowest_mps": sport.slowest_mps}
