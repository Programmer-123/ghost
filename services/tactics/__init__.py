"""tactics: match and tactics mode, a report-only look at a filmed practice set. Owner: aryan.

It reads rallytrack's shot table and, when given, a SwingVision import, as output files only (never their code),
and a points sheet typed by hand (points.yaml). From them it rebuilds the score, finds the pressure points and
counts which patterns won points in this set, each with its Wilson interval, the fixpolicy shot gate and a
Benjamini-Hochberg correction. Nothing in measure, the coach, the pipeline or the trial code imports it.
docs/frontier/TACTICS.md says what it does in plain words.
"""
