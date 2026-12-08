"""Discovery: Claude proposes new instruments, a gate fixed in advance decides which are real. Owner: aryan.

An instrument is a small pure function of one swing's skeleton, watch and sound arrays that returns one
number. Every proposal is written to a hash-chained registry before it is evaluated. Stage 1 screens on the
discovery day (within-block shuffle test, LORD++ at q = 0.10). Stage 2 confirms the survivors on a day stage 1
never touched (same statistic, same direction, Holm at 0.05). Only stage 2 is a guarantee.

Report only: nothing here is imported by the coach, the trial runner, the measuring code or the model.
Commands: python -m discovery.run, python -m discovery.confirm, python -m discovery.validate.
"""
