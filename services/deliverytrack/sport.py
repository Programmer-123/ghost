"""The cricket column of the sport table: the ball, its drag and lift priors, and the turf bounce. Owner: aryan.

The dataclasses are rallytrack.sport's (Sport, Surface), copied and given two lift SDs (vertical and lateral) in place
of one; rallytrack's own CRICKET placeholder there is left as it is. Every number is ASSUMED:

- the ball: 0.1595 kg (Laws: 155.9 to 163 g) and 72 mm across (bowltarget's BALL_RADIUS_M 0.036 m); drag
  coefficient 0.45 for a seamed ball that is not swinging (strike's cricket_bowling_world: published values run from
  about 0.4 to 0.5), with SD 0.03 (that range as an even spread) as a considered error;
- lift: a delivery's flight has a free lateral force (swing or drift) with a wide prior, c2 ~ N(0, 0.30), and a
  small vertical lift, c1 ~ N(0, 0.05) (backspin or dip, which the estimator otherwise does not model);
- the turf bounce: restitution 0.52 (SD 0.08), horizontal keep 0.85 (SD 0.10), contact time 1.5 ms (SD 0.5 ms).
  None of these comes from a measurement of a pitch; the MOCK plants a different law on purpose (synth.py);
- speeds: a delivery is between 15 and 45 m/s at release (top speed 162 km/h).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

AIR_DENSITY = 1.20  # kg/m3, ASSUMED (rallytrack's)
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
    mass_kg: float
    diameter_m: float
    cd: float
    cd_sd: float
    lift_sd_vertical: float  # prior SD for c1
    lift_sd_lateral: float  # prior SD for c2
    top_speed_mps: float
    slowest_mps: float
    channel: str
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

    def surface(self, name: str = "turf") -> Surface:
        if name not in self.surfaces:
            raise ValueError(f"surface {name!r} is not in the cricket table; use one of {', '.join(self.surfaces)}")
        return self.surfaces[name]


CRICKET = Sport(
    name="cricket", mass_kg=0.1595, diameter_m=0.072, cd=0.45, cd_sd=0.03, lift_sd_vertical=0.05,
    lift_sd_lateral=0.30, top_speed_mps=45.0, slowest_mps=15.0,
    channel="brightness of a white ball over the pitch (the MOCK plants a white ball)",
    surfaces={"turf": Surface("turf", 0.52, 0.08, 0.85, 0.10, 0.0015, 0.0005, False)})


def assumed_rows(sport: Sport = CRICKET, surface: str = "turf") -> dict[str, float | str | bool]:
    """Every ASSUMED number of the sport and surface, for the JSON and validate's header."""
    s = sport.surface(surface)
    return {"sport": sport.name, "surface": s.name, "surface_validated": s.validated, "mass_kg": sport.mass_kg,
            "diameter_m": sport.diameter_m, "cd": sport.cd, "cd_sd": sport.cd_sd,
            "k_drag_per_m": round(sport.k_drag, 6), "k_lift_per_m": round(sport.k_lift, 6),
            "lift_prior_sd_vertical": sport.lift_sd_vertical, "lift_prior_sd_lateral": sport.lift_sd_lateral,
            "air_density": AIR_DENSITY, "restitution": s.e, "restitution_sd": s.e_sd, "horizontal_keep": s.k,
            "horizontal_keep_sd": s.k_sd, "contact_time_s": s.tc_s, "contact_time_sd_s": s.tc_sd_s,
            "top_speed_mps": sport.top_speed_mps, "slowest_mps": sport.slowest_mps}
