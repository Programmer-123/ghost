"""balltrack: a small learned ball finder for the front wall, compared with measure/wall_point.py. Report only.

render.py    the MOCK renderer: a dark 40 mm ball at 15 to 50 m/s seen from behind at 240 fps, with blur, noise,
             a capsule player and racket, wall marks and dark distractor spots. Every planted size is ASSUMED.
features.py  candidate spots (difference of Gaussians on background minus frame) and their small patch features.
detector.py  boosted trees on those features, an isotonic calibration, and "not found" below 50% confidence.
compare.py   the same frames through wall_point.py's own detector, and both through its own link and turn fit.
io.py        every file read (hand clicks and frames of real data sessions, read only) and the write guard.
validate.py  the checks B1 to B5 and the REPORT rows. Nothing in coach, trials, measure, model or web code
imports this package; every output says "report_only": true. docs/frontier/BALLTRACK.md explains it. Owner: aryan.
"""
