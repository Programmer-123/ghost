"""cues: learn, per player, which wording of a fix moves the targeted metric most. Report only. Owner: aryan.

library.py holds several hand-written wordings for each fix (MOCK until aryan approves them) and the number gate
every text passes. log.py is the cue log: one row per delivered cue, the targeted metric's mean over the k hits
before and after it (measured by code, never by Claude). model.py is the response model (a Gaussian per player and
wording, with an empirical Bayes prior shared by one fix's wordings), chooser.py picks the next wording (Thompson
sampling, with epsilon-greedy and fixed-order baselines), simulate.py is the MOCK simulator, offline.py scores a
new policy from logged rows (inverse propensity and doubly robust) and holds the court test, io.py does all file
reading and writing, and validate.py checks the pass bars. Nothing here is imported by the coach, the trials, the
measuring code or the model, and every output says "report_only": true.
"""
