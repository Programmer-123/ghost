"""packdemo: report-only reports from the v2 tennis forehand and badminton clear packs. Owner: aryan.

Nothing in measure, the coach, the pipeline or the trial code imports it, and it adds no measurement code: it reads
a session file (made up by `python -m packdemo mock`, or written by other tools) and runs the pack's guards, kit
tiers, style rules, the shuttle's flight model and the shot gate over it. docs/frontier/PACKS2.md says what it does
in plain words.
"""
