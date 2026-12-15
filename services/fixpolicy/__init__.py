"""fixpolicy: how Ghost picks a fix (shared rules versus style, a shot-count gate, level, experiments). Owner: aryan.

Report only. Nothing in Ghost imports this package yet; the session report will read its fixpolicy.json later.
Commands: python -m fixpolicy pick | experiment | experiment-score, and python -m fixpolicy.validate (MOCK).
The design and every number it prints are in docs/frontier/FIXPOLICY.md.
"""
