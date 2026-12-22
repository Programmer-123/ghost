"""Racket from ordinary phone video: find it, read how wide it looks, fit it in 3D. Owner: aryan.

Report only. Nothing here is imported by the counted pipeline, the coach or the web app, and no number from it may be
shown to a player yet: docs/frontier/RACKET_VIDEO.md has the tests on real clips and what they do and don't support.
- model: the racket's outline, its movement near a hit, and how it smears over one exposure.
- find: the racket's strings against the empty court, with no training and no clicks.
- width: how wide the racket looks beside its length, swing by swing, and one set of swings against another.
- fit: the racket's place and angles from one or more cameras, by matching a drawn racket to the pictures.
Court axes: x to the right, y towards the front wall (negative on court), z up, in metres.
"""

REPORT_ONLY = True
