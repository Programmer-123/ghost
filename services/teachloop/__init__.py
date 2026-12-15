"""Teachloop: Ghost's loop (one cue, a sealed forecast, re-measure, score) aimed at people who teach robots.

episode.py       the shared teaching-episode record (teach-episode-v1, hash-chained JSON lines) and its validator.
task.py          a planar pushing task in numpy. demonstrators.py: MOCK people with habits who learn from cues.
coach.py         practice only, the fixed KCL-style cue list, and Ghost's one-cue loop with forecasts.
learner.py       a k-NN behaviour-cloning robot and its success test. params.py: every ASSUMED setting.
experiment.py    the coach-the-teacher protocol and its PASS/KILL verdict. power.py: the power study.
Run: python -m teachloop run | power | check. Simulation only: every number is MOCK, every report says
"report_only": true, and nothing in the coach, the trials, the measuring code or the web app imports it.
docs/frontier/TEACHLOOP.md explains it in plain words.
"""
