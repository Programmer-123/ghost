"""serve: the hand-marked tennis serve table, Ghost's first tennis build. Owner: aryan.

One table, a row per serve, joins the swing (pose from the back-fence phone, the Apple Watch on the hitting wrist)
to its ball (the first bounce, clicked on a local label page and mapped onto the court through a homography
solved from clicked court-line corners). Three reports read the table: an aim map per target, an effort ladder by
serve type and a miss finder whose pass rule is written in code before any session. A damp-ball check compares
clicked landings with tape-measured marks. `python -m serve mock` makes a MOCK session so every command runs.
Run `python -m serve --help`; docs/frontier/SERVE.md explains it. Report only: nothing in the coach, the trial
runner, the measuring code or the trial model imports this package.
"""

from __future__ import annotations
