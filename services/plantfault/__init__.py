"""plantfault: can Ghost's coaching loop tell a good coach from a bad one at all? Owner: aryan.

A simulated striking arm (arm.py) swings with planted faults (faults.py). deck.py builds a seeded deck of trials:
coaches see each swing's measured features, name the fault, choose a fix and predict its gain; the truth sits in a
key whose sha256 is sealed in the deck. answers.py checks answer files, baselines.py and aicoach.py make scripted
and AI answers, score.py scores them and gives the verdict: PASS if the best and worst coach are further apart
than two runs of the same coach, else KILL. power.py's self-test shows how many trials that needs.
Every swing is MOCK and every parameter ASSUMED (params.py). Report only: nothing in Ghost imports this package.
Run `python -m plantfault selftest`; docs/frontier/PLANTFAULT.md explains it.
"""
