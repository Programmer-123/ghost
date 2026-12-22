# SVIMPORT: your own SwingVision export, read by Ghost

Owner: aryan.

Report only. Nothing in measure, the coach, the trial runner or any other package imports `services/svimport`.
No real export has been through it yet: everything was built against public descriptions of the export and run
on svimport's own MOCK export. Every number svimport writes is SwingVision's, labelled **IMPORTED**, or a count
or a setting. None is ever **MEASURED**: that label is only for Ghost's own measurement code.

## 1. What it is

SwingVision is a tennis app that films a match on a phone and lets you export your shot data (a spreadsheet).
svimport reads that file, your own data, and gives Ghost's view on top of it:

- a **shot table** in Ghost's units and Ghost's tennis court frame, one row per shot;
- a **bounce table**, one row per bounce, with SwingVision's own in or out call;
- a **points table** with the score before each point and the pressure points, when the export has outcomes;
- **insights**: per stroke depth and side spread and in-rate, first against second serve, what your shots that
  went in did differently from your misses, forehand against backhand, and points won and lost under pressure;
- an **HTML report**, every number on it traced to one ledger entry.

No SwingVision code, assets or branding are used. svimport only reads the file you exported.

## 2. How to run it

From `services/`, with the Python environment active:

```
python -m svimport read <your-export.xlsx> --player P00
```

```
python -m svimport insights ../data/processed/frontier/svimport/P00/shots.csv
```

Then open `data/processed/frontier/svimport/P00/svimport_report.html`. The folder is git-ignored.

- `--sv-player "<your name>"`: which player is you, as the export spells it. By default it is the Settings
  sheet's Host Team (the account that recorded). A CSV has no Settings sheet, so with two names in it you must
  say which is you.
- `--columns my-map.yaml`: your own additions to the column map (section 3).
- `--allow-extra`: read past columns the map does not know (they are listed in `svimport_meta.json`).

To try it without a real export:

```
python -m svimport mock --run
```

writes a made-up export (two made-up players, a two-set match) and its report into
`data/processed/frontier/svimport/mock/`. The report carries a MOCK banner and every number is IMPORTED (MOCK).

svimport stops with exit code 2, and says exactly what to fix, when: a column is not in the map (each one is
named), a required column is missing, a value is not in the map (each one is named), no shot is by the player,
or it cannot tell which player is you. It never writes under `data/raw`, `docs/showcase` or
`data/processed/trials`.

## 3. Which columns are confirmed, and from where

SwingVision does not publish its export's layout. Two public projects read real exports, and their header names
are what svimport uses. No code was copied from either; only the header names and what they say about them.

- **RALLY**: [github.com/guptrishi01/rally-ai](https://github.com/guptrishi01/rally-ai),
  `src/swingvision_import/config.py` and `raw.py`. Says its headers were checked against two real (non-Pro)
  `.xlsx` exports: sheets Settings, Sets, Games, Points, Shots and Stats. Points and Games are empty without Pro,
  so their header names are seen but their values are not.
- **SIGHT**: [github.com/Kazukich/SwingVisionSight](https://github.com/Kazukich/SwingVisionSight),
  `match_page.py`. Reads the Shots sheet of a real `.xlsx` export (its README says "Export CSV").
- **ASSUMED**: not seen in any public source; used only if your file has it.

| Field | Header | Source | Ghost column |
|---|---|---|---|
| player | Player | RALLY, SIGHT | `hitter`, `player_id`, `sv_player` |
| stroke | Stroke: Serve, Forehand, Backhand, Forehand Volley, Backhand Volley, Overhead, Feed | RALLY, SIGHT | stroke |
| role | Type (first_serve, second_serve, first_return, ..., in_play, none) | RALLY, SIGHT | `shot_role`, `serve` |
| result | Result (In, Out, Net) | RALLY, SIGHT | `in_out`; `sv_call` in bounces |
| time | Video Time (seconds from the start of the recording) | RALLY | `t_s`, `t_shot_s` |
| end | Hit Side (near, far) | RALLY, SIGHT | `hit_side` |
| half | Hit Zone (deuce, ad) | RALLY, SIGHT | `hit_zone` |
| spin | Spin (a kind: Flat, Kick, Slice, Topspin; not a rate) | RALLY, SIGHT | `spin` |
| speed | Speed (MPH) | RALLY | `speed_mps`, `speed_src_value`, `speed_src_unit` |
| speed | Speed (KM/H) | SIGHT | the same |
| bounce | Bounce (x), Bounce (y) | RALLY, SIGHT | `court_x_m`, `court_y_m`, `landing_*` |
| strike | Hit (x), Hit (y) | RALLY | `hit_x_m`, `hit_y_m` |
| direction | Direction | RALLY, SIGHT | `direction` |
| point | Point (a match-wide counter), Shot (order in the point) | RALLY | `point`, `shot_in_point` |
| set, game | Set, Game in the Shots sheet | ASSUMED (RALLY: always 0 there) | `set`, `game` (0 read as empty) |
| spin rate | Spin (RPM) | ASSUMED | `spin_rpm` |
| bounce time | Bounce Time | ASSUMED | `t_bounce_s` |
| points | Set, Game, Point, Match Server, Point Winner, Detail (and aliases) | RALLY (headers only) | points table |
| players | Host Team, Guest Team (Settings) | RALLY | the default `--sv-player` |

The values of Match Server and Point Winner are taken as host or guest (the values RALLY saw in the Sets
sheet) or a player's name. Anything else is refused. RALLY also warns that SwingVision's first and second serve
labels are often wrong (17 of 42 serve pairs in one real export were both labelled first serve); the report says
so beside the serve finding. The whole map is in `services/svimport/columns.yaml`, with its source per alias.

**Does the export give bounce positions and calls per shot?** Yes, per shot: Bounce (x) and Bounce (y), and
the shot's Result (In, Out or Net). Both are confirmed as columns of the Shots sheet by RALLY and SIGHT. They are
SwingVision's AI's, unchecked against a measured ball. **A bounce time is not confirmed**: the only time per shot
is Video Time, which RALLY describes as the time of the shot from the start of the full recording. So
`t_bounce_s` is empty unless your export has a column the map names as the bounce time, and `t_shot_s` carries
Video Time. Whether Video Time is the moment of the hit or of something else in the shot is not known.

## 4. The court frame

Ghost's tennis court frame is `services/serve/court.py`'s: metres, x across with 0 on the centre line and + to
the right as seen from behind the near baseline, y along the court from the outer edge of the near baseline,
+ towards the net (net 11.885 m, far baseline 23.77 m). svimport copies serve's numbers (serve forbids any
importer) and a test checks the copy against serve's text.

SwingVision's frame is not documented. RALLY's `src/tracking/court.py` describes what one real export's values
did: metres, y from about 0 at the near baseline (the camera's end) to about 23.8 at the far one, x centred on
the centre line and + to the camera's right. SIGHT turns a far-end hitter's bounce 180 degrees about
(0, 11.885), which agrees. That is the same frame as Ghost's with the camera at the near end, so:

- **camera frame** (`court_x_m`, `court_y_m`): `x = sv_x`, `y = sv_y` (ASSUMED: scale 1, no flip, no offset;
  all three can be changed under `frame:` in `columns.yaml`). Whether SwingVision's y = 0 is the baseline's
  outer edge or its middle is not known; the difference is under 5 cm.
- **hitter frame** (`landing_x_m`, `landing_y_m`, `hit_x_m`, `hit_y_m`): as if every shot were hit from the near
  baseline, which is how Ghost's serve table reads. For Hit Side far: `x = -court_x_m`, `y = 23.77 - court_y_m`.
  For Hit Side near (or no Hit Side, noted in `missing`): the camera frame as it is.
- `landing_depth_m = landing_y_m - 11.885`: the distance beyond the net.
- `landing_side_m` (serves only): serve's box coordinate, from the centre line towards the singles sideline,
  + wide: `-landing_x_m` from the deuce side, `+landing_x_m` from the ad side (serve's `wide_sign`).

The frame is ASSUMED until a real export is checked against a court Ghost has measured.

## 5. The tables

`read` writes into its folder:

**shots.csv**, one row per shot, both players, in the export's order:
`shot_id, source, label, player_id, hitter, sv_player, t_s, set, game, point, shot_in_point, stroke,
stroke_side, sv_stroke, shot_role, serve, hit_side, hit_zone, spin, spin_rpm, speed_mps, speed_src_value,
speed_src_unit, in_out, landing_x_m, landing_y_m, landing_side_m, landing_depth_m, court_x_m, court_y_m, hit_x_m,
hit_y_m, direction, missing`.
`source` is always `swingvision`; `label` is `IMPORTED` (or `IMPORTED (MOCK)`); `hitter` is `player` or
`opponent`; `stroke` is one of serve, forehand, backhand, volley, overhead, feed; `serve` is first or second for
a serve; `in_out` is in, out or net. Speeds: mph x 0.44704, km/h / 3.6, the source value and unit kept. An empty
cell has its reason in `missing`.

**bounces.csv**, one row per shot that has a bounce position:

| Column | Meaning |
|---|---|
| `bounce_id` | 0, 1, 2, ... in the export's order |
| `shot_id` | the shot's row in shots.csv (the shot index) |
| `source`, `label` | `swingvision`; `IMPORTED` or `IMPORTED (MOCK)` |
| `hitter` | `player` or `opponent` |
| `stroke` | as in shots.csv |
| `t_bounce_s` | the bounce time, SwingVision's clock, if the export has one; else empty (`missing` says why) |
| `t_shot_s` | the shot's Video Time, SwingVision's own clock |
| `landing_x_m`, `landing_y_m` | the bounce in serve/court.py's coordinates, hitter frame (section 4) |
| `court_x_m`, `court_y_m` | the same bounce in the camera frame |
| `sv_call` | SwingVision's call: `in`, `out`, or `unknown` (a Net result, or no call) |
| `hit_side` | `near` or `far`, the hitter's end |
| `missing` | why a cell is empty |

**points.csv** (only when the export's Points sheet has rows, a Pro export): `point_id, source, label, set,
game, point, server, winner, detail, first_serve_in, tiebreak, games_before, score_before, break_point, deuce,
set_point`. `server` and `winner` are `player` or `opponent`. The score before each point is rebuilt by code from
the winners in order: a game is won at 4 points and 2 clear, a tiebreak at 6 games all is won at 7 and 2 clear.
`break_point` is `for` (you are returning, one point from the game) or `against`; `deuce` is 40-40 or later at
level; `set_point` is `for` or `against` when one point would win the set. Ghost does not guess point outcomes
from the shots when the Points sheet is empty.

**svimport_meta.json**: the file's name and SHA-256, the player, which header was used for each field and its
source, the columns read past, the frame settings, the counts.

## 6. The insights and when a gap is called

`insights` writes `insights.json` (the findings and every number with its unit, label and source) and
`svimport_report.html`. A finding is one of: called, not yet, described, too few, not in the export.

A difference is **called** only when both groups pass the shot gate of the fix policy (`services/fixpolicy`,
copied and checked against its text): shots per group `n = ceil(15.7 / d^2)`, for the gap d seen. d is Cohen's
d for speeds and depths and Cohen's h for shares (in-rate, points won). Otherwise the finding says how many shots
of each the gate needs. A group with fewer than `ceil(15.7 / 0.5^2) = 63` shots (0.5 SD, ASSUMED as the smallest
gap worth calling) is described but never compared.

- **Per stroke**: shots, in-rate with its Wilson 95% interval, median and SD of the depth beyond the net, SD
  across (serves: from the centre line), median speed.
- **First against second serve**: in-rates and median speeds; the in-rate gap called past the gate.
- **What your in shots did differently**: first serves, and forehands and backhands together, in against
  missed (out or net): the mean speed gap, and the share of the most common spin.
- **Forehand against backhand**: median depth of the shots that went in.
- **Points**: won on serve and on return, break points converted and saved, deuce points, set points, and
  pressure points (break, deuce or set points) against all other points.

A finding says what went with what in this export, never why. Every numeral in a finding and on the page is a
ledger entry's shown text: the page is not written if one is not (`report.check`, as on the session report).

## 7. Labels

- **IMPORTED**: a number from your SwingVision export, converted only in unit or frame. Added in svimport's
  own ledger (`services/svimport/numbers.py`) alongside the report's labels; no other package uses it.
- **IMPORTED (MOCK)**: the same from `python -m svimport mock`.
- **ASSUMED**: a setting (the gate's level and power, the smallest gap worth calling, the interval level).
- **COUNT**: a count of shots or points.
- **MEASURED** is never used: svimport refuses it in its ledger.

## 8. What is not known yet

- No real export has been read by svimport. The first real one may have headers or values the map lacks;
  svimport will name them and stop, and the map takes them as aliases.
- The court frame is an observation on one export (section 4).
- No bounce time is confirmed (section 3).
- The Points sheet's values (who served, who won) are unverified in public: RALLY had no Pro export.
- SwingVision's speeds, spins, bounces and calls are its own AI's and are not checked here against a ball
  Ghost measured.
