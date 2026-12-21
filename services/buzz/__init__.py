"""buzz: does a tap on the wrist change a squash swing at all? One small, capped side test. Report only. Owner: aryan.

The watch app (apps/GhostCapture/GhostCaptureWatch, switch "Buzz test") learns the player's racket-back position,
then gives each swing a random draw: a buzz in time to act on, a buzz too late to act on, or none. plan.py is the
registered design (the draw, the timings and the rule for dropping the idea). watcher.py is the reference for the
watch's live swing watcher and BuzzCore.swift is its port. trials.py reads a recording and measures every swing.
analyse.py is the one comparison. check.py reads the bench recording that times the buzz and sizes its shake.
sim.py makes MOCK recordings for the tests.
Nothing in the coach, the trials, the measuring code, the model or the web app imports this package.

    python -m buzz.check  <..._buzzcheck_watch>                 the bench recording, once
    python -m buzz.report <..._watch> [<..._watch> ...]         the test itself

docs/frontier/BUZZ.md says how to run it on court and what each verdict means.
"""
