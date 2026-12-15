"""placement: plan where the phone goes so the next session can be mapped and measured. Report only.

A pinhole model of the phone (lens presets ASSUMED, --hfov overrides) on the court says, for a placement, which front
wall marks and floor points are in frame, whether mapclick's wall map and bounce's floor map can be solved (their own
minimum rules), whether the landing zone and the player are in view, and the ball's width in pixels at the wall.
A grid search ranks the placements that pass; the 11 Dec frame is the reality check. Every number is PREDICTED.
Run: python -m placement plan --out DIR, or python -m placement check ... Nothing imports placement, and placement
imports no frontier package: agreement.py checks the copied court and rules against bounce, mapclick and measure in a
child process. Modules: camera, court, lenses, rules, evaluate, search, reality, render, io, agreement, validate.
"""
