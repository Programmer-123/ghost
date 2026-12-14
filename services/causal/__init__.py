"""Causal: does Ghost's advice survive the gap between correlation and intervention? Report only. Owner: aryan.

The model learns how the ball moves WITH the swing from hit to hit. Advice is a claim about what a DELIBERATE
change does. The session's instructed blocks are interventions, so this package sets the two side by side:
plan.py (which block was told what), stats.py (shifts, drift, the two slopes), iv.py (two-stage least squares,
LIML and a jackknife IV, written here), calib.py and rules.py (the model's and RULES' interventional
calibration), analysis.py (the six-part report), sim.py (the MOCK simulator), io.py (all file reading and
writing), report.py and validate.py (the two commands). Nothing here is imported by the coach, the trials,
the measuring code or the model, and every output says "report_only": true.
"""
