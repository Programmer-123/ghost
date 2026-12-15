"""strike: one kernel, many sports. Owner: aryan.

Ghost's core is not about squash: film one strike, measure the body and the ball, learn this player's own relation
between the two from deliberate variation, pick the smallest change that helps, predict it, and test it.
kernel/ holds that core with no sport in it, wrapping model/evaluate.py, model/learners.py and model/fix.py.
packs/ holds eight sports: squash, a lossless adapter over the hit table that reproduces today's numbers, and
seven on toy physics (MOCK: golf_iron, tennis_serve, tennis_forehand, badminton_smash, cricket_bowling, boxing_punch,
javelin_throw), which prove the plumbing, not the sport. `python -m strike.sports` says what a phone and watch can
measure in each.
Run `python -m strike.demo` and `python -m strike.validate --synthetic`; docs/frontier/STRIKE.md explains it.
Report only: nothing here is imported by the coach, the trial runner, the measuring code or the trial model.
"""

from __future__ import annotations
