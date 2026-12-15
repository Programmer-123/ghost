"""coachmodel: a what-if coach model, tested on simulated players only. Owner: aryan.

ChainSim (sim.py) makes simulated players whose bodies are coupled and compensated, for three toy sports and many
made-up ones (packs.py). Methods (baselines.py, net.py) forecast what one instruction does to one player's outcome,
with uncertainty, from observed shots only (features.py). A plain-code rule (decide.py) and a try/keep loop
(protocol.py) turn forecasts into advice; bakeoff.py scores every method against frozen bars and kill rules.
Every number is MOCK and every constant ASSUMED (params.py). Report only: nothing in Ghost imports this package.
Run `python -m coachmodel bakeoff --quick` or `python -m coachmodel.validate --synthetic`; the doc is
docs/frontier/COACHMODEL.md. Only net.py imports torch, and torch is optional.
"""
