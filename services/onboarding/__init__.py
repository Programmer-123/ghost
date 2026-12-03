"""Onboarding: how many hits a new player needs before Ghost's advice can be trusted, and how to need fewer. Owner: aryan.

metrics.py   M1 hits to gate (the repo's gate), M2 hits to direction (the repo's fix chooser on held-out fault
             trials), M3 the held-out learning curve, each with a 90% interval, per sensor set.
policies.py  four ways to pick the next block: fixed, random, D-optimal, decision-focused (bayes.py).
replay.py    deals a recorded session's blocks in each policy's order and scores M1 to M3 after every block.
simulate.py  MOCK players drawn from a population; known.py: tables whose M1 and M2 are known by construction.
tool.py      suggest_next_block, declared for the coach but wired in nowhere. validate.py: the checks O1 to O8.
Everything is report only. docs/frontier/ONBOARDING.md explains it in plain words.
"""
