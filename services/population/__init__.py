"""What other players teach Ghost about a new one: a population model and the ten-player study plan. Owner: aryan.

    model.py     every player's coefficients drawn round a shared mean, fitted by EM; a new player's prior and posterior
    own.py       the own-data-only learner (the repo's Ridge, batched) and the all-players-pooled fit
    body.py      body metrics from a player's swing files and session.yaml, each with its own uncertainty
    curves.py    leave one player out, error against own hits, and "the prior is worth N hits"
    fixdir.py    is the fix direction right: the repo's own fix chooser on a table, and a fast stand-in on arrays
    study.py     the January study's analysis and its GO or NO-GO rule, fixed on 3 Dec 2026
    simulate.py  made-up players and populations (MOCK), from model.synthetic's own session
    power.py, fit.py, validate.py   the three commands. Everything here is report only.
"""
