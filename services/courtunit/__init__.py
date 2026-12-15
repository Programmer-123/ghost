"""courtunit: checks for the court ball unit session, run at the court in under a minute. Report only.

`python -m courtunit place --frame F` looks at one frame from a clamped phone, before any ball is hit, and says GO
or MOVE THE PHONE: are both front-wall corners at floor level, the out line's two ends, the short line, the T and
the drive bounce zone (5 to 9 m) all in view, and if not, which way to pan, tilt or step.
`python -m courtunit radar --hits H --radar R` pairs hand-typed radar gun readings with the measured launch speed
per shot and says whether the two agree within 10% on 9 shots in 10, over 50 or more shots.
Every output carries "report_only": true and a label (MEASURED, PREDICTED, MOCK or ASSUMED) on each number.
Nothing in the coach, the trials, the measuring code or the model imports courtunit. Tested on MOCK frames only.
"""
