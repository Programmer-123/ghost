"""ghostgen: a ghost generated from one player's own way of moving. Report only. Owner: aryan.

Each of the player's swings becomes a short list of numbers (weights on bumps in time, basis.py). A
low-rank factor model learns how those numbers vary together (factor.py). Asked for a change at contact,
the model moves a base swing the smallest distance, in the player's own spread, that achieves it (edit.py),
refuses to leave the player's own range (the gate), keeps their bone lengths exactly (body.py) and writes
a swing file the rest of Ghost can read (io.py). Every generated swing is labelled PREDICTED, simulated
data is labelled MOCK, and every output carries "report_only": true. Nothing in the coach, the trial
runner, the measuring code or the trials' model imports this package.
"""

PREDICTED = "PREDICTED"
MOCK = "MOCK"
REPORT_ONLY = True
SOURCE = "ghostgen"
