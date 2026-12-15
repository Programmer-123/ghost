"""Ghost session report: one page a player can pay for, built from the hit table by code. Owner: aryan.

`python -m report build <session folder | hits table | mock> --player P01 --out <dir>` writes report.html (one
self-contained page, prints to A4) and report.json (every number with its value, unit, label and source).
`python -m report coach <session folders...> --out <dir>` writes a one-page summary across pupils.

Code measures; the report only quotes numbers the code computed, each with its label (MEASURED, PREDICTED,
MOCK, ASSUMED or COUNT). Anything not measured is listed with the reason. See docs/frontier/REPORT.md.
"""
