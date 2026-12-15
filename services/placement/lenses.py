"""Lens presets (all ASSUMED) and every assumed number, each with a one-line check aryan can do. Owner: aryan.

A preset's field of view is the horizontal one of 16:9 landscape video. Phones crop the picture for stabilisation
and some modes, so the true value can be a few degrees narrower: --hfov overrides any preset. The planner models a
straight-line (pinhole) lens, as mapclick and bounce do, so the 0.5x preset needs the phone's lens correction on.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Lens:
    key: str
    name: str
    hfov_deg: float
    slomo_240: str  # "yes" (ASSUMED available) or "check"
    note: str


LENSES: dict[str, Lens] = {
    "1x": Lens("1x", "iPhone main camera (1x)", 69.0, "yes",
               "about 69 deg across in 16:9 video (69.4 unstabilised; 63 to 64 with stabilisation, bounce's note)"),
    "0.5x": Lens("0.5x", "iPhone ultra wide (0.5x)", 106.0, "check",
                 "about 106 deg across in 16:9 video, with lens correction on"),
    "ipad": Lens("ipad", "iPad Pro 11 back camera (1x)", 62.0, "yes",
                 "about 62 deg across in 16:9 video (a 4:3 sensor at about 29 mm equivalent)"),
}

MARGIN_PX = 20.0  # a mark counts as in frame only when it sits at least this far inside every edge. ASSUMED
BALL_GOOD_PX = 6.0  # a ball this wide or wider at the wall is easy to find (11 Dec: 7.4 px, 20 of 22 found). ASSUMED
BALL_MIN_PX = 4.0  # below this the ball is a few pixels of blur and the wall finder is unproven. ASSUMED
MAX_BEHIND_GLASS_M = 4.0  # the search's deepest spot behind the back wall glass. ASSUMED
TRIPOD_HEIGHTS_M = (0.5, 2.2)

# Every assumed number, in plain words, with the check aryan can do on court (shown on the page, in the JSON).
ASSUMPTIONS: list[dict[str, str]] = [
    {"id": "A1", "what": "1x lens: 69 deg across in 16:9 video",
     "check": "Phone level on the tripod 8.00 m from the front wall, square to it, at 1x: film 2 s. The two front "
              "corners at the tin should be about {px_1x} px apart. If you count P px, use --hfov "
              "2*atan({k_px}/P) (degrees) instead."},
    {"id": "A2", "what": "0.5x lens: 106 deg across in 16:9 video, with lens correction on",
     "check": "Settings > Camera > Lens Correction: on. Then the same 8.00 m test at 0.5x: about {px_05x} px between "
              "the corners. Straight court lines must look straight near the frame's edges."},
    {"id": "A3", "what": "0.5x is available in Slo-mo at 240 fps on your iPhone",
     "check": "Film 2 s of Slo-mo at 0.5x. If the Camera app won't allow 0.5x at 240 fps (or drops to 120), use "
              "the 1x placement."},
    {"id": "A4", "what": "iPad Pro 11 back camera: 62 deg across in 16:9 video, 240 fps Slo-mo",
     "check": "The same 8.00 m test on the iPad: about {px_ipad} px between the corners. Check Slo-mo offers 240."},
    {"id": "A5", "what": "You are right-handed, so the forehand side wall is the right wall (as seen from the back)",
     "check": "From the 11 Dec reports (wall_x is from the forehand, right, wall). Use --hand left if not."},
    {"id": "A6", "what": "Your height: 1.80 m; body 0.50 m wide",
     "check": "Give --player-height with your real height. The body box must stay in frame with your arm up too: "
              "look at the first test clip."},
    {"id": "A7", "what": "Forehand contact 1.0 to 1.5 m from the forehand wall and 5 to 7 m from the front wall",
     "check": "Stand where you hit and tape the floor there; the model's body box covers that area."},
    {"id": "A8", "what": "Drives land 5 to 9 m from the front wall, anywhere across the court",
     "check": "From the drill's plan. Watch where 10 drives bounce; the zone check covers this area."},
    {"id": "A9", "what": "The front wall strike: about 1 m from the forehand wall, 1.2 m up (0.3 to 1.8 m across, "
                         "0.5 to 2.0 m up); the ball at 25 m/s into the wall",
     "check": "11 Dec: strikes 0.5 to 0.8 m up, 0.2 to 1.8 m from the corner. The ball's size scales with 1/distance."},
    {"id": "A10", "what": "A mark counts only at least 20 px inside the frame",
     "check": "Leaves room for the loupe and for aim error. More margin is better: the page gives each placement's "
              "spare pixels and aim slack."},
    {"id": "A11", "what": "Ball width bars at the front wall: 6 px or more good, 4 px or more usable",
     "check": "11 Dec at 1x from about 8 m: 7.4 px, and 20 of 22 wall points found at 60 fps. In the first test "
              "clip, zoom on the frame where the ball stops at the wall and count its width."},
    {"id": "A12", "what": "Up to 4.0 m of room behind the back wall glass, and the glass is clear to the floor",
     "check": "Measure the space behind the glass with a tape. Points at the glass's foot (back corners) are not "
              "needed by any placement here."},
    {"id": "A13", "what": "Tripod heights 0.5 to 2.2 m, phone in landscape, no roll",
     "check": "Level the phone with the Camera app's level (Settings > Camera > Level)."},
    {"id": "A14", "what": "1920 x 1080 frames at both 240 and 60 fps",
     "check": "Slo-mo is 1080p. At 60 fps, 4K doubles the ball's pixels: give --frame 3840x2160."},
]

# Rows that replace or join ASSUMPTIONS for a court with no glass, the forehand half zone or a 4K frame.
NO_GLASS = {"id": "A12", "what": "The back wall is solid (no glass), so the tripod stands on court, 0.25 to 1.25 m "
                                 "in front of the back wall",
            "check": "Tape the tripod's spot and keep its legs inside it. A ball can hit it: play straight drives "
                     "down the forehand wall only."}
HALF_ZONE = {"id": "A8", "what": "Drives land 5 to 9 m from the front wall on the forehand half (forehand straight "
                                 "drives only): from the middle line to the forehand wall",
             "check": "Watch where 10 drives bounce: they should land between the middle line and the forehand wall. "
                      "A drive that lands on the backhand half may be out of the picture."}
FOUR_K_05X = {"id": "A3", "what": "0.5x is available in 4K at 60 fps on your iPhone",
              "check": "Settings > Camera > Record Video: 4K at 60 fps. Film 2 s at 0.5x and check the clip is "
                       "3840 x 2160."}
FOUR_K = {"id": "A14", "what": "{w} x {h}{k4} video at 60 fps (120 on some iPhones), not 240 fps Slo-mo",
          "check": "Check the Camera app (Settings > Camera > Record Video) for 4K at 60 or 120 fps. Wall point and "
                   "bounce work at 60 fps (as on 11 Dec); the 240 fps contact timing does not: that needs Slo-mo "
                   "at 1080p."}


def assumptions_for(width: int, height: int, glass: bool = True, zone: str = "full") -> list[dict[str, str]]:
    """ASSUMPTIONS for this plan: the default rows, with A3, A8, A12 and A14 replaced to fit the mode."""
    swap = {}
    if not glass:
        swap["A12"] = NO_GLASS
    if zone == "forehand-half":
        swap["A8"] = HALF_ZONE
    if width > 1920:
        swap["A3"] = FOUR_K_05X
        swap["A14"] = {**FOUR_K, "what": FOUR_K["what"].format(w=width, h=height, k4=" (4K)" if width >= 3840 else "")}
    return [swap.get(a["id"], a) for a in ASSUMPTIONS]
