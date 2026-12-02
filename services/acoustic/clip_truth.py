"""What the videos of the 14 Nov court clips show, checked by eye on 2 Dec 2026.

The tests and scripts/acoustic_report.py check the sound labelling against these.

IMG_5341 (~/Downloads/IMG_5341.MOV, 60 fps, filmed from the floor along a side wall):
every sound the labelling called a racket hit was looked at on the video. 47 are drives,
a full swing that hits the ball, about every 7 s from 11 s to 376 s; after 383 s nobody
hits. The rest are the fed ball's floor bounce half a second before a drive (10 of them,
listed below), the ball being fetched off camera or by the wall, the ball bounced by hand
with the racket tucked under an arm, and the camera being handled at the start and the
end. The pauses in the rhythm (107 to 121 s, 175 to 187 s, 234 to 247 s, 305 to 317 s)
are ball handling, not missed drives. Every drive is fed with taps: the ball bounced on
the strings, a higher tap, a floor bounce, then the drive.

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

# (bounce, drive, wall sound) in seconds.
IMG_2108_BOUNCE_BEFORE_CONTACT = ((63.419, 63.598, 63.790), (170.076, 170.160, 170.328))

# Matching a sound to a time read off the video.
TOL_S = 0.03


def is_drive(t: float, drives=IMG_5341_DRIVES_S, tol_s: float = TOL_S) -> bool:
    return min(abs(t - d) for d in drives) < tol_s
