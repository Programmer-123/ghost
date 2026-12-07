"""wristnet: does the raw watch signal around contact know more than Ghost's three watch numbers? Owner: aryan.

Cuts each hit's watch window (0.5 s before contact to 0.2 s after, 100 a second, six channels), turns it into
MiniRocket features (Dempster, Schmidt and Webb, 2021, written here in numpy and checked against a slow
reference), and scores ridge on them against ridge on the three numbers with blocks held out and a within-block
shuffle test. Simulations are MOCK; real sessions give MEASURED inputs and PREDICTED scores. Report only: the coach,
the trial runner, the measuring code and the trials' model never import it.

    python -m wristnet.validate --synthetic | --real [--json [PATH]]
    python -m wristnet.fit --session NAME [--target wall_y_m] [--test-session NAME] [--json [PATH]]
"""
