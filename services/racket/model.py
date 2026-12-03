"""The racket as a rigid flat object: named points, face angles and the cost of tape. Owner: aryan.

Racket frame (metres): origin at the butt, x along the shaft to the tip, y across the hoop in the string
plane, z the face normal. Every named point lies in the string plane (z = 0).

    butt            the end of the handle
    grip_top        where the grip ends
    throat          where the shaft meets the hoop (the bottom of the strings)
    hoop_left       the hoop's widest point on the -y side
    hoop_right      the hoop's widest point on the +y side
    tip             the top of the hoop
    string_centre   the middle of the strings

A racket looks the same after half a turn about its shaft, so "left" and "right" (and the sign of the
face normal) are a convention. The hitting face's normal is the one that points towards the front wall
at contact (hitting_normal).

Face angles at contact, in court coordinates (x across to the right wall, y up, z back from the front wall):

    face_open_deg   the normal's elevation: + means the face looks up (an open face)
    face_side_deg   the normal's horizontal angle from straight at the front wall, + towards the side wall
                    the player faces on the forehand (the right wall for a right-hander)

All dimensions are ASSUMED defaults. Pass the player's own racket's measurements to RacketModel.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# ---- ASSUMED racket dimensions -------------------------------------------------------------------------
# World Squash specification for rackets: overall length at most 686 mm, overall head width at most 215 mm,
# strung area at most 500 cm^2, strings at most 390 mm long.
RACKET_LENGTH_M = 0.686  # ASSUMED: nearly every racket is built to the 686 mm limit
HEAD_WIDTH_M = 0.200  # ASSUMED: outside width of a current frame (about 185 to 205 mm); the limit is 215 mm
GRIP_TOP_M = 0.200  # ASSUMED: the grip covers about the first 20 cm
THROAT_M = 0.345  # ASSUMED: the hoop starts about half way up
LABEL = "ASSUMED"

# ---- ASSUMED masses, for the cost of tape --------------------------------------------------------------
RACKET_SWING_WEIGHT_KG_M2 = 0.0165  # ASSUMED: about 165 kg cm^2 about an axis 10 cm from the butt (a 160 g
#                                      strung racket balanced at 36 cm with a 19 cm radius of gyration)
RACKET_TWIST_WEIGHT_KG_M2 = 4.0e-4  # ASSUMED: about 70 g of hoop at 7 to 8 cm from the long axis
SWING_AXIS_FROM_BUTT_M = 0.10  # the usual swing-weight axis: across the handle, 10 cm from the butt
TAPE_KG_PER_M2 = 0.25  # ASSUMED: PVC electrical tape, 0.18 mm thick at about 1.4 g/cm^3

POINT_NAMES = ("butt", "grip_top", "throat", "hoop_left", "hoop_right", "tip", "string_centre")
TAPE_PLACES = ("tip", "hoop_left", "hoop_right")  # where three squares of tape go by default


class RacketError(ValueError):
    """A racket measurement or point name that makes no sense."""


@dataclass(frozen=True)
class RacketModel:
    """A racket's size. Defaults are ASSUMED; pass your own racket's tape-measured numbers."""

    length_m: float = RACKET_LENGTH_M
    head_width_m: float = HEAD_WIDTH_M
    grip_top_m: float = GRIP_TOP_M
    throat_m: float = THROAT_M
    label: str = LABEL

    def __post_init__(self) -> None:
        if not (0.3 < self.length_m < 1.0 and 0.05 < self.head_width_m < 0.4):
            raise RacketError(f"racket length {self.length_m} m and head width {self.head_width_m} m are not a squash "
                              "racket's: give them in metres (about 0.686 and 0.20)")
        if not (0.0 < self.grip_top_m < self.throat_m < self.length_m):
            raise RacketError("the grip top must lie below the throat, and the throat below the tip: check the "
                              "measurements, each taken from the butt in metres")

    @property
    def string_centre_m(self) -> float:
        return 0.5 * (self.throat_m + self.length_m)

    def points(self) -> dict[str, np.ndarray]:
        """Every named point in the racket frame."""
        xc, half = self.string_centre_m, 0.5 * self.head_width_m
        return {
            "butt": np.array([0.0, 0.0, 0.0]),
            "grip_top": np.array([self.grip_top_m, 0.0, 0.0]),
            "throat": np.array([self.throat_m, 0.0, 0.0]),
            "hoop_left": np.array([xc, -half, 0.0]),
            "hoop_right": np.array([xc, half, 0.0]),
            "tip": np.array([self.length_m, 0.0, 0.0]),
            "string_centre": np.array([xc, 0.0, 0.0]),
        }

    def point(self, name: str) -> np.ndarray:
        pts = self.points()
        if name not in pts:
            raise RacketError(f"no racket point called {name!r}; the names are {', '.join(POINT_NAMES)}")
        return pts[name]

    def array(self, names: tuple[str, ...] | list[str]) -> np.ndarray:
        """(n, 3) racket-frame coordinates of the named points."""
        return np.stack([self.point(n) for n in names])

    def outline(self, n_hoop: int = 48, n_shaft: int = 12) -> np.ndarray:
        """Points along the racket's outline: the hoop (an ellipse from the throat to the tip) then the shaft."""
        a = np.linspace(0.0, 2.0 * np.pi, n_hoop, endpoint=False)
        xc, rx, ry = self.string_centre_m, 0.5 * (self.length_m - self.throat_m), 0.5 * self.head_width_m
        hoop = np.column_stack([xc + rx * np.cos(a), ry * np.sin(a), np.zeros(n_hoop)])
        shaft = np.column_stack([np.linspace(0.0, self.throat_m, n_shaft), np.zeros(n_shaft), np.zeros(n_shaft)])
        return np.vstack([hoop, shaft])


# ---- face angles -------------------------------------------------------------------------------------------

def side_sign(hand: str) -> float:
    """+1 when the side wall the player faces on the forehand is the right wall (court +x)."""
    h = str(hand).strip().lower()
    if h in ("right", "r"):
        return 1.0
    if h in ("left", "l"):
        return -1.0
    raise RacketError(f"hand must be right or left, not {hand!r}")


def hitting_normal(n: np.ndarray) -> np.ndarray:
    """The face normal that points towards the front wall (court -z): n or -n."""
    n = np.asarray(n, float)
    return np.where(n[..., 2:3] > 0.0, -n, n)


def face_angles(n: np.ndarray, hand: str = "right") -> np.ndarray:
    """(..., 2) face_open_deg and face_side_deg of unit normal(s) n in court coordinates (see module doc)."""
    n = hitting_normal(n)
    n = n / np.linalg.norm(n, axis=-1, keepdims=True)
    open_deg = np.degrees(np.arcsin(np.clip(n[..., 1], -1.0, 1.0)))
    side_deg = np.degrees(np.arctan2(side_sign(hand) * n[..., 0], -n[..., 2]))
    return np.stack([open_deg, side_deg], axis=-1)


def normal_from_angles(open_deg: float, side_deg: float, hand: str = "right") -> np.ndarray:
    """The unit normal with the given face angles."""
    o, s = np.radians(open_deg), np.radians(side_deg)
    return np.array([side_sign(hand) * np.cos(o) * np.sin(s), np.sin(o), -np.cos(o) * np.cos(s)])


def face_angles_jacobian(n: np.ndarray, hand: str = "right") -> np.ndarray:
    """d(face_open_deg, face_side_deg) / d(n): (2, 3), for a unit hitting normal n (central differences)."""
    n = hitting_normal(np.asarray(n, float))
    J = np.zeros((2, 3))
    h = 1e-6
    for i in range(3):
        d = np.zeros(3)
        d[i] = h
        J[:, i] = (face_angles(n + d, hand) - face_angles(n - d, hand)) / (2 * h)
    return J


# ---- the cost of tape ---------------------------------------------------------------------------------------

def tape_cost(model: RacketModel | None = None, places: tuple[str, ...] = TAPE_PLACES, side_m: float = 0.01,
              faces: int = 1, kg_per_m2: float = TAPE_KG_PER_M2) -> dict[str, float | str]:
    """What squares of tape at the named places add to the racket's swing weight and twist weight.

    side_m: the square's side. faces: 1 for one face of the frame, 2 for a square on each face.
    Swing weight is taken about the usual axis (across the handle, 10 cm from the butt, in the string plane);
    twist weight about the shaft. The racket's own values are ASSUMED, so the percentages are a guide.
    """
    model = model or RacketModel()
    mass = kg_per_m2 * side_m * side_m * faces
    pts = model.array(places)
    swing = float(np.sum(mass * (pts[:, 0] - SWING_AXIS_FROM_BUTT_M) ** 2))
    twist = float(np.sum(mass * pts[:, 1] ** 2))
    return {
        "label": LABEL,
        "pieces": len(places) * faces,
        "tape_mass_g": 1000.0 * mass * len(places),
        "swing_weight_added_kg_cm2": 1e4 * swing,
        "swing_weight_added_pct": 100.0 * swing / RACKET_SWING_WEIGHT_KG_M2,
        "twist_weight_added_kg_cm2": 1e4 * twist,
        "twist_weight_added_pct": 100.0 * twist / RACKET_TWIST_WEIGHT_KG_M2,
        "racket_swing_weight_kg_cm2": 1e4 * RACKET_SWING_WEIGHT_KG_M2,
    }


__all__ = ["HEAD_WIDTH_M", "POINT_NAMES", "RACKET_LENGTH_M", "RacketError", "RacketModel", "TAPE_PLACES",
           "face_angles", "face_angles_jacobian", "hitting_normal", "normal_from_angles", "side_sign", "tape_cost"]
