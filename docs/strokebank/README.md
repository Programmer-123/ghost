# Stroke bank

One table of strokes from open movement data, so Ghost can learn the tweaks a coach would
make, especially the big ones recreational players need. Code: `services/strokebank/`.

**Everything downloaded so far is RESEARCH USE ONLY.** Each row carries its source's licence
and `commercial_ok`, copied from `services/strokebank/sources.json`.
`python -m strokebank export --commercial` keeps only rows whose source allows commercial use,
and today that is none. Nothing here may go into anything Ghost sells.

## What's in it

| Source | Sport | What | Levels | Outcome | Licence |
|---|---|---|---|---|---|
| THETIS | tennis | 1,980 indoor clips, 12 strokes, posed with Ghost's own MediaPipe code | 31 beginners, 24 experts | none (no ball) | none stated, cite: research only |
| OpenBiomechanics hitting | baseball | 677 swings, lab motion capture | high school to MiLB | bat speed, exit velocity | CC BY-NC-SA 4.0 |
| OpenBiomechanics pitching | baseball | 411 fastballs, lab motion capture | high school to MiLB | pitch speed | CC BY-NC-SA 4.0 |

`python -m strokebank sources` lists all 13 sources considered, including the ones not yet
obtained (GolfDB, CricShot10, BoxingVI, CaddieSet, AthletePose3D, SportsPose, OpenTTGames,
TrackNet, a Mendeley tennis set) and why. Sources whose licence wasn't read from the source
itself are marked so and stay research only until it is.

## Reports (written by the scripts, never by hand)

- [SKILL_COMPARE.md](SKILL_COMPARE.md): THETIS experts vs beginners, per stroke, one mean per person.
- [OBP_HITTING.md](OBP_HITTING.md) and [OBP_PITCHING.md](OBP_PITCHING.md): level differences, and
  what goes with bat or pitch speed across athletes and within an athlete's own trials.

## How to run it (from `services/`)

```
python -m strokebank.thetis pose --root <THETIS checkout> --workers 3
```
```
python -m strokebank.thetis rows --root <THETIS checkout>
```
```
python -m strokebank.analysis skill
```
```
python -m strokebank.obp --root <openbiomechanics checkout> --discipline hitting
```
```
python -m strokebank.obp --root <openbiomechanics checkout> --discipline pitching
```
```
python -m strokebank summary
```

Source data stays outside the repository (`git clone` of the dataset). Pose and rows go to
`data/processed/strokebank/` (git-ignored). The THETIS clone with RGB video is about 7 GB.

## What it can and can't say

- It shows what separates skilled from less skilled players, per stroke. It does not show
  that moving a beginner toward the expert value improves their result. That needs a cued,
  measured test (Ghost's own court sessions, or the coach pairs below).
- THETIS is 17-18 fps from a Kinect camera, so timing features are coarse, and the hitting
  wrist's peak speed stands in for contact. Turn and separation angles depend on MediaPipe's
  depth axis, its weakest.
- OpenBiomechanics is lab motion capture, a different ruler from phone pose. Its numbers
  never mix with Ghost's MediaPipe features.

## The next data

- [COACH_ASK.md](COACH_ASK.md): the draft ask to coaches for before-and-after lesson clips, the
  consent form, and the `coach-tweak-v1` record (`python -m strokebank.coachtweak check`).
  Not sent.
- [YOUTUBE_PLAN.md](YOUTUBE_PLAN.md): a small curated set of coach-fix videos for the Mac,
  skeletons only, research only. Not run.

## Licence of these reports

The OpenBiomechanics reports (OBP_*.md, obp_*.json) are derived from Driveline Baseball R&D's
OpenBiomechanics data and are shared under the same licence, CC BY-NC-SA 4.0. The THETIS
report cites Gourgari et al., "THETIS: Three dimensional tennis shots, a human action
dataset", CVPR Workshops 2013. No source video or source data is in this repository.
