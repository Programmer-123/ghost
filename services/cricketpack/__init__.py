"""cricketpack: report-only cricket reports from the v2 cricket packs (fast bowling, batting). Owner: aryan.

Nothing in measure, the coach, the pipeline or the trial code imports it, and it adds no measurement code: it reads
a session file (made up by `python -m cricketpack mock`, or written by other tools) and runs the pack's guards, kit
tiers and rules over it. docs/frontier/CRICKET.md says what it does in plain words.
"""
