"""wristlive: wristnet's camera-taught wrist model made ready to run on the watch. Report only. Owner: aryan.

modelfile.py (one plain versioned JSON model file), stream.py (the float32 streaming predictor a Swift port must
equal, with its compute and memory counts), finder.py (the on-watch contact finder, from the watch's own motion),
worlds.py (MOCK watch streams with planted non-hit movements), golden.py (golden test vectors, written on demand,
never committed), quant.py (an int8 variant, a REPORT), plan.py (the registered plan and bars), io.py (all file
reading and writing) and validate.py. No Swift and no app change: nothing here has run on a watch. Nothing in the
coach, the trials, the measuring code, the model or the apps imports it, and every output says "report_only": true.

    python -m wristlive.validate --synthetic [--seed-set N] | --real [--session NAME] [--json [PATH]]
"""
