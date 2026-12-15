"""Target mode: a target zone on the front wall for each block of a session, and what came of it. Owner: aryan.

`session.yaml` may hold an optional `targets:` map, block name to a target box on the front wall:

    targets:
      deep:
        from_forehand_wall_m: 0.4
        height_m: 2.28
        half_width_m: 0.4      # optional, default 0.40 (shotq's aim tolerance)
        half_height_m: 0.5     # optional, default 0.50 (shotq's height tolerance)

A block with no entry uses the session's `target:`. targets.py reads and checks it, zone.py judges each drive
against its block's box from shotq's labels (read as data), stats.py says what the in-zone drives did differently,
mock.py writes a MOCK session to try it on. `python -m targetmode check <raw session folder>` prints each block's
target in plain words. The web page /ghost/target draws the box on court and writes the `targets:` snippet.
"""
