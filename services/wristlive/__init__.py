"""wristlive: wristnet's camera-taught wrist model made ready to run on the watch. Report only. Owner: aryan.

modelfile.py (the plain versioned JSON model file), stream.py (the float32 streaming predictor a Swift port must
equal, with its counts), finder.py (the on-watch contact finder), worlds.py (MOCK watch streams), golden.py (golden
vectors, never committed), quant.py (int8, a REPORT), plan.py (the registered plan and bars), io.py (all reading and
writing), devseeds.py (the finder's development-seed scoring) and validate.py. No Swift: nothing here has run on a
watch. Nothing in the coach, trials, measuring code, model or apps imports it; every output is "report_only": true.

    python -m wristlive.validate --synthetic [--seed-set N] | --real [--session NAME] [--json [PATH]]
    python -m wristlive.devseeds
"""
