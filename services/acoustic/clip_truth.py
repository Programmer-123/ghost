"""What the videos of the 14 Nov court clips show, checked by eye on 2 Dec 2026.

The tests and scripts/acoustic_report.py check the sound labelling against these.

IMG_5341 (~/Downloads/IMG_5341.MOV, 60 fps, filmed from the floor along a side wall):
every sound the labelling called a racket hit was looked at on the video. 47 are drives,
a full swing that hits the ball, about every 7 s from 11 s to 376 s; after 383 s nobody
hits. The rest are the fed ball's floor bounce half a second before a drive (10 of them,
listed below), the ball being fetched off camera or by the wall, the ball bounced by hand
with the racket tucked under an arm, and the camera being handled at the start and the
end. The pauses in the rhythm (107 to 121 s, 175 to 187 s, 234 to 247 s, 305 to 317 s)
are ball handling, not missed drives. Every drive is fed the same way: a tap that sends the
ball to the front wall, the ball on the front wall, its floor bounce, then the drive.

aryan marked every label in the first minute of IMG_5341 on the review page (2 Dec 2026):
the three sounds before each drive are the tap, the front wall and the floor; the sounds
that looked like hits with nothing before them are the ball flicked off a wall to pick it
up, an ankle click, a sound they couldn't name and the clap that starts the clip; and an
early "feed" was the ball dropped on the floor.

IMG_2108 (30 fps, filmed from behind toward the front wall): at 63.6 s and 170.2 s the
ball bounces on the floor just before the drive.
"""

from __future__ import annotations

IMG_5341_FEED = "tap"
IMG_5341_DRIVES_S = (
    11.02, 19.06, 26.81, 34.35, 41.63, 48.80, 55.97, 63.19, 69.89, 76.66, 84.55, 91.48, 98.44, 107.11,
    121.49, 130.10, 137.51, 144.54, 152.73, 159.84, 167.32, 175.14, 187.18, 195.81, 203.76, 210.90, 218.78,
    226.54, 234.64, 247.60, 254.27, 261.95, 270.54, 277.71, 285.06, 292.07, 299.09, 305.73, 317.09, 325.46,
    332.33, 339.35, 346.72, 354.15, 361.40, 368.43, 376.15,
)
IMG_5341_FEED_BOUNCES_S = (137.01, 144.20, 152.28, 159.39, 166.93, 174.66, 195.27, 247.06, 261.45, 298.56)
# aryan's marks on the first minute (0 to 60 s), label: sound times.
IMG_5341_FIRST_MINUTE = {
    "feed": (9.191, 17.126, 24.865, 32.632, 40.000, 47.001, 53.952),  # the tap
    "wall": (9.703, 17.600, 25.415, 33.085, 40.427, 47.434, 54.590),  # the fed ball on the front wall
    "floor": (10.504, 18.495, 26.233, 33.819, 41.104, 48.250, 55.405),  # its bounce
    "racket": (11.021, 19.064, 26.808, 34.349, 41.634, 48.796, 55.967),  # the drives
    "not a hit": (0.468, 2.592, 5.737, 22.586, 29.631, 44.750, 51.585, 3.726),  # pickups, ankle, clap, dropped ball
}

# (bounce, drive, wall sound) in seconds.
IMG_2108_BOUNCE_BEFORE_CONTACT = ((63.419, 63.598, 63.790), (170.076, 170.160, 170.328))

# Matching a sound to a time read off the video.
TOL_S = 0.03


def is_drive(t: float, drives=IMG_5341_DRIVES_S, tol_s: float = TOL_S) -> bool:
    return min(abs(t - d) for d in drives) < tol_s
