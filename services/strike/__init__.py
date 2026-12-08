"""strike: one kernel, many sports. Owner: aryan.

Ghost's core is not about squash: film one strike, measure the body and the ball, learn this player's own relation
between the two from deliberate variation, pick the smallest change that helps, predict it, and test it.
kernel/ holds that core with no sport in it, wrapping model/evaluate.py, model/learners.py and model/fix.py.
packs/ holds three sports: squash, a lossless adapter over the hit table that reproduces today's numbers, and
golf_iron and tennis_serve on toy physics (MOCK), which prove the plumbing, not the sport.
Run `python -m strike.demo` and `python -m strike.validate --synthetic`; docs/frontier/STRIKE.md explains it.
Report only: nothing here is imported by the coach, the trial runner, the measuring code or the trial model.
"""

from __future__ import annotations
