"""Stroke bank: one per-stroke table built from open movement datasets.

Goal (aryan, 15 Dec 2026): find the legitimate tweaks a coach would make,
especially the big ones recreational players need, across sports.

Rules this package keeps:
- Licences first. Every source in sources.json says who may use it and whether
  commercial use is allowed. A row from a research-only source carries
  commercial_ok = False forever, and `export --commercial` drops it. Nothing
  research-only may go into anything Ghost sells.
- Same ruler. Video sources go through Ghost's own MediaPipe code
  (pipeline.pose.extract_raw), so their numbers compare with the player's.
- Code measures. Every number in a report is written by these scripts from the
  rows. Effects are compared per subject (one mean per person), never per clip,
  so a person who did 3 repeats counts once.
- No footage or source data in git. Downloads and derived rows live under
  data/raw/ and data/processed/ (both git-ignored).
"""

ROW_SCHEMA = "stroke-row-v1"
