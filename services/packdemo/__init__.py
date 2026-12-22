"""packdemo: report-only reports from the v2 tennis forehand, badminton clear, golf 7-iron and
boxing packs. Owner: aryan.

Nothing in measure, the coach, the pipeline or the trial code imports it, and it adds no measurement code: it reads
a session file (made up by `python -m packdemo mock`, or written by other tools) and runs the pack's guards, kit
tiers, style rules, the shuttle's flight model and the shot gate over it. docs/frontier/PACKS2.md and PACKS3.md say
what it does in plain words.
"""
