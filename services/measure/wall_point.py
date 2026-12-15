"""Each hit's ball on the front wall, found in the video at the wall sound: wall_x_m, wall_y_m, wall_unc_m and
miss_m with src_wall_point "auto". Owner: aryan.

OFF BY DEFAULT. It is not checked against a taped mark on real footage yet. It runs only when session.yaml says

    wall_points: auto           # off (the default) or auto

or measure.build is given --wall-points auto (which wins over session.yaml; --wall-points off turns it off for
one build). Check it on the pilot footage first (the eval below), then turn it on.

It was tuned on GhostCapture clips at 240 fps and works on a stock phone camera's 60 or 120 fps too (see "Frame
rates" below; checked on synthetic clips, MOCK, and by eye on one real 60 fps clip). Below MIN_FPS (a 30 fps
clip, or a hit where the camera's rate dropped) it is not run, and says so.

Run from services/:

    python -m measure.wall_point --why ../data/raw/sessions/2026-12-11-data1-back  why there are no wall points
    python -m measure.wall_point --eval ../data/raw/sessions/2026-12-03-pilot     check it; changes nothing
    python -m measure.build ../data/raw/sessions/2026-12-03-pilot --wall-points auto

What each time means (the settled timing rule; nothing here changes any column's meaning):

- t_wall_s in the hit table is when the wall sound REACHED THE PHONE, on the clip's audio clock (acoustic.run's
  onset; a hand-set wall time in measure/fixes.py keeps that meaning). The ball was at the wall d3 / c earlier:
  `made = t_wall_s - wall_travel_s`, where wall_travel_s is fixes.travel_s(geo, wall point)[1], the wall
  sound's travel from the wall point to the phone (about 28.6 ms from spot A, 7 frames at 240 fps). The first
  look uses the session's target as the wall point; the travel is worked out again with the found point for the
  timing report (it moves by well under a millisecond). When measure.timing.travel_s exists it is used instead,
  with the same arguments and answer.
- t_contact_s is not used to find the ball. It is only passed, unchanged, to measure.build.ball_numbers when the
  speed is solved again with the found wall point (as fixes.py does for a clicked point).
- Frame times are measure.frames.FrameClock.t, each frame's time on the same audio clock.

How the ball is found, for one hit:

1. Frames. Every frame from WINDOW_FRAMES before the frame where the wall sound was made to WINDOW_FRAMES after
   (the counts here are the 240 fps ones; "Frame rates" says what they are at another rate), decoded in order
   from the start of the clip (grab every frame, keep only the wanted ones, as measure/body.py does), so a frame
   number never lands a frame off. One pass serves all of a clip's hits. Only the front wall's part of each frame
   is kept: the wall quad from pilot_eye.yaml's four clicked wall points for the clip's phone spot
   (measure.fixes.wall_map; never autocal's in the build, see "Wall map from autocal"), from the floor to
   WALL_TOP_M, widened by WALL_MARGIN_M.
2. Background. The per-pixel median of those frames (every other one at 240 fps, every one at 120 fps and
   below): the ball never stays on one pixel for long, so the median is the empty wall, with its marks. Each
   frame's brightness is matched to it row by row (the median ratio along each row), which takes out light
   flicker and the rolling shutter's flicker bands (UK mains lights flicker at 100 Hz; the phone films at 240).
3. Candidates. Darkness = background minus frame, smoothed to the ball's size. A candidate is a blob darker
   than K_SIGMA times the frame's noise (and MIN_DARK grey levels), of a ball's size: from 0.15 to 12 times a
   ball's disc (motion blur stretches it), no longer than 6 balls (at 60 fps, 25 discs and 19.8 balls: the
   streak a ball draws in one whole frame). Blobs bigger than that are the player or the racket, and anything
   within one ball of them is dropped. Below 240 fps each blob that reaches that darkness is grown down to GROW
   of it (or LOW_SIGMA noise sigmas), so a streak that crosses a painted line, fainter there, stays one blob; and
   a blob cut by the edge of the wall's area is dropped: its centre would be pulled inwards by up to half the
   cut-off streak, several balls at 60 fps. The ball's size comes from pilot_eye.yaml's ball_px_across for the
   spot, else 40 mm through the wall mapping at the target. Each candidate's point is its darkness-weighted
   centre, which on a blurred ball is where it was halfway through the exposure.
4. Tracks. Candidates are linked frame to frame: the next point must be within two balls of where the track's
   own speed puts it (or, for a track's second point, within IMAGE_SPEED_MPS across the wall plane). A track may
   skip MAX_MISS frames. Below 240 fps, when nothing is near the straight-on guess, a point within two balls
   plus one frame of the track's own motion of its last point continues it: a frame's motion is several balls
   there, and the turn at the wall puts the next point far from the straight-on guess.
5. The turn. Seen from behind, the ball's image runs in to the impact point and turns back. A straight 3D path
   at a steady speed is a straight line in the image whose speed changes with depth, exactly
   x(tau) = (p0 + v tau) / (1 + w tau), tau = t - t0, so each track is fitted with that shape before the impact
   and another after it, sharing the point p0 at the impact time t0 (8 numbers, linear for a given t0). t0 is
   searched on a tenth-of-a-frame grid. The fit uses the points within FIT_FRAMES of the impact (plus the
   search range). Pass 1 searches SEARCH_FRAMES either side of the wall sound's moment with no help from the
   sound: a track whose turn pins t0 to within half a frame is a clear turn (below 240 fps only when the data
   set that half frame: a profile cut short by the search's edge or by too few points a side is not clear),
   and the median gap between the video's turn and the sound over a clip's clear turns (VIDEO MINUS SOUND, at
   least MIN_CLEAR clear turns that agree within a frame, at most MAX_OFFSET_FRAMES) is the clip's offset:
   exposure, rolling shutter and the phone's sound-to-picture offset together. Pass 2 fits each hit again
   around the sound's moment plus that offset, with the sound's time as a soft prior (one frame either way) on
   t0. A clear turn barely feels the prior; along a nearly straight path (a weak turn, typical from spot B) the
   sound decides where on the path the impact was. p0 is the found point. The track with the most points near
   the impact and the best fit wins; a second track as good that ends somewhere else makes the hit fail as
   ambiguous.
6. Metres. p0 goes through the same homography as a click (fixes.map_ball): wall_x_m from the side wall on the
   forehand side, wall_y_m above the floor, and miss_m from the session's target, exactly as for a hand click.
   wall_unc_m is the pixel error plus one frame of the ball's motion, mapped through the homography at p0:
   the fit's residual (at least PX_FLOOR px) times the largest metres-per-pixel there, plus the larger of the
   ball's image motion in one frame before and after the impact, mapped along its direction. It is generous on
   purpose: the impact could be a frame either side. It does not include the wall mapping's own error, which
   the taped cross measures (the eval prints it). Below 240 fps one frame of motion is 15 to 30 cm, more than
   MAX_UNC_M, so the motion part is the ball's image motion over the impact time's own uncertainty
   (impact_unc_s): for a clear turn that bends the path by TURN_DEG_MIN or more (pinned: the video alone pins
   it), twice the video's profile half-width, never under a 240 fps frame (4.2 ms). Any other turn is placed
   by the sound when the clip has an offset (step 5): the same points are fitted again with the impact at the
   sound's moment plus the offset (place_at; PLACE_SIDE, 2 points a side are enough there, since a 60 fps
   track often has only three before the impact and the third straddles it), keeping pass 2's image speed
   (fitted with three a side). Its time uncertainty is the clip's sound timing error (below) plus how far the
   impact is from the sound's moment (none, unless the path can't be fitted there or that fit is too noisy,
   when pass 2's own fit is kept and its distance from the sound's moment counts). Without an offset such a
   turn keeps pass 2's fit and one whole frame, which at 60 fps leaves it "found point too uncertain".

   The sound's own time error (below 240 fps, SoundTiming). For a turn placed at the sound's moment the error
   is how well "sound plus offset" predicts the impact in this clip, and the clip's clear turns measure that
   directly. Its reference turns are the clear turns of pass 1 that are pinned in both passes (a clear turn
   that bends less, or isn't clear again in pass 2, has a video time that can be half a frame out: the MOCK
   showed it). Each reference turn's gap (pass 1's video turn minus the sound's moment) less the median of
   every other clear turn's gap (the offset without it) is what the sound would have been off by, had that
   turn been weak. Exposure changes between hits, the rolling shutter's rows, sound-onset jitter and the
   travel model's error all show in it. The claim is the largest of those n leave-one-out gaps times
   inflation(n), plus the reference turns' own placement error (the larger of half the impact grid's step and
   their median profile half-width), floored at 1/240 s and never over one frame. inflation(n) is the factor
   on the largest of n errors that covers TIMED_COVER (95%) of a new one when the errors are Laplace,
   heavier-tailed than a Gaussian: 1.96 at 5, 1.25 at 11, and 1 from 19 on, where the largest of 19 covers
   95% of any distribution. The claim is used only with MIN_TIMED (5) reference turns or more (at 4 the
   factor is 2.31 and at 3 it is 3.0, so the claim reaches a whole frame anyway, and the self-check has too
   little to stand on) and only when the clip passes its own self-check: each reference turn in turn is left
   out, its gap is predicted from the others (their median), and the others' own claim (worked out the same
   way, without it) must cover it, for at least TIMED_COVER of the reference turns (every one, below 20).
   Otherwise one frame, as before. measure_clip's report says which ("sound_timing", e.g. "on: 11 reference
   turns, leave-one-out 11/11 inside 7.1 ms"), and so do the build's summary entry, the eval and --why, so the
   first real 60 fps session checks the rule on its own clear turns. The motion part stays
   the image speed times this time error, mapped through the homography. Before this rule such a turn kept
   pass 2's fit, whose impact the one-frame prior let drift up to MAX_GAP_FRAMES from the sound's moment while
   one frame was claimed: on the MOCK below (tuning seeds 11 and 12, with the jitter) 3 of the 25 points found
   fell outside their own wall_unc_m, all of them such turns.

Frame rates. rates(fps) gives the counts above for the clip's own rate (Rates; measure_clip's report and the
build's summary print them). Within REF_TOL of 240 fps they are the tuned constants exactly (a test pins them).
Elsewhere each is the same time as at 240 fps, rounded to whole frames (or tenths, for the impact grid), with a
floor where a count of frames is what matters:
- MIN_SIDE stays 3 points a side: the two-sided path has 8 numbers, and 3 points a side is the least that
  leaves the fit (and its F test against one straight path) any freedom.
- MAX_MISS is 2 frames (8 ms) at 240 fps, and at least 1 frame below it.
- FIT_FRAMES is 25 ms, at least MIN_SIDE + MAX_MISS frames (4 at 60 and 120 fps), so the fit can hold 3 points
  a side with one skipped.
- MAX_GAP_FRAMES and MAX_OFFSET_FRAMES are 1.5 frames (half an exposure plus the rolling shutter's read-out,
  both a share of the frame) plus a fixed 6.25 ms and 18.75 ms (the phone's sound-to-picture offset): 3 and 6 at
  240 fps, 1.9 and 2.6 at 60. SEARCH_FRAMES is 50 ms, at least their sum; WINDOW_FRAMES is 83 ms, at least the
  search or the offset plus the gap, plus the fit and a frame (10 frames, 167 ms, at 60 fps).
- CLEAR_TURN_FRAMES (half a frame) and TIME_PRIOR_FRAMES (one frame) stay in frames: they are how well the
  sampling itself can place a turn, and how well a clip's offset is known (its clear turns agree within a frame).
- The longest and largest blob allow a streak of STREAK_MPS (45 m/s across the wall plane: a ball a few metres
  out from the wall looks faster than at it) over one whole frame, the longest exposure a stock camera's auto
  exposure can choose (at 240 fps the tuned 6 balls and 12 discs are already more).
"Below 240 fps" means under REF_FPS * (1 - REF_TOL), 237.6 fps (Rates.streaks). There the long-streak rules
(grow a blob across a line, drop a cut blob, follow a track round its turn, steps 3 and 4), the bounded turn
profile (step 5), the impact rule and placing by the sound (step 6) are on. Above 242.4 fps the counts scale but
those rules stay off, as at 240 (never checked there). Each hit's window is also checked for the camera's own
rate: one over its median frame gap and, below 240 fps, less any frame that repeats the one before exactly; under
MIN_FPS the hit fails with "frame rate too low here: N fps around this hit". Checked on synthetic 60 and 120 fps
clips (measure/tests/test_wall_point_rates.py, MOCK) and by eye on one real 60 fps clip (11 Dec 2026, behind the
player: 20 of 22 found, each within 3 px of the ball; its wall map was a scratch fit, so the metres are not
checked).

Weak turns timed by sound, below 240 fps: the bars, set on 15 Dec 2026 before the rule's first run and never
moved. All MOCK: the k4 readiness renderer's on-court view (iPhone 0.5x, lens 2.2 m high, 1.2 m from the backhand
wall, 1.25 m in front of the back wall, turned 38 deg right, 36 deg down), one clip of 24 drives per seed, the
exposure alternating 1.0 and 0.5 of a frame by drive, wall point run as measure.build runs it, scored at 1080p
(the 4K report found 1080p the same for wall point) and once at 4K for the headline. Realistic timing noise is
added to the heard wall times: per hit, sound-onset jitter of sd 0.5 ms plus a 10% chance of a further 2 to 3 ms
either way. Tuning uses seeds 11 and 12 only; every bar is scored on held-out seeds: 21 to 24 at 60 fps, 31 and
32 at 120 fps (12 drives each), and the k4 report's own two 60 fps clips (6 and 18 drives) as reported extras.
"Today" is the code before this rule (main at 1bd9cde) on the same clips and the same jitter.
- W1: at 240 fps (within REF_TOL) bit-identical: the same found points, wall_unc_m and why as today's code, on
  synthetic 240 fps clips (a test, exact equality).
- W2 yield: wall points on at least 18 of 24 drives (75%), pooled over the held-out 60 fps seeds (today 11 of
  24 on the k4 clips); each seed reported.
- W3 honesty: at least 95% of the found points inside their own wall_unc_m, pooled over the held-out 60 fps
  seeds, with the jitter; also reported without it.
- W4: 120 fps (seeds 31 and 32): yield not lower than today's on the same clips, and coverage at least 95%.
- W5: with the jitter 4 times larger (sd 2 ms plus a 10% chance of a further 8 to 12 ms), on the held-out 60 fps
  seeds: the self-check turns the rule off, or the pooled coverage is still at least 95%.
- The self-check's own bar: a clip times its weak turns by sound only when at least 95% of its clear turns (so
  every one of them, below 20), each left out in turn, land inside the time error the others claim.

Results, 15 Dec 2026, scored once on the held-out seeds with the rule frozen (MOCK; 1080p unless said; the jitter's
seed is the clip's, 101 to 103 for the k4 clips; today's in brackets):
- W1 met: test_wall_point_timed runs two synthetic 240 fps clips through a frozen copy of today's measure_clip and
  the new one: every field of every hit and the report are equal. A rendered 240 fps on-court clip (seed 41, 8
  drives, with and without the jitter) gives the same 8 hits to the bit.
- W2 not met: with the jitter 41 of 96 drives (35), 43%: seeds 21 to 24 found 14, 8, 10 and 9 (10, 8, 10, 7);
  without it 49 (40); at 4K with it 47 (40), 49%. 35 of the 96 fail before the uncertainty step (track too noisy
  20, too few frames 7, no turn 4, no track 3, too far 1), so no time rule reaches 75% here; 20 more stay "found
  point too uncertain", with claims of 7 to 12 ms. The k4 report's two clips (24 drives): 16 (10) with the
  jitter, 15 (11) without.
- W3 met: with the jitter 41 of 41 found points inside their own wall_unc_m (34 of 35); without it 49 of 49 (38
  of 40); at 4K 47 of 47 (39 of 40).
- W4 met: seeds 31 and 32 at 120 fps found 20 of 24 (20) with and without the jitter, all inside; the k4 120 fps
  clip 7 of 9 (7). Seed 31's self-check kept the rule off (11 of 12 reference turns inside).
- W5 met: with 4 times the jitter the self-check turned the rule off on seeds 21 and 22; on 23 and 24 it stayed on
  (13.9 and 12.4 ms), and pooled 37 of 37 found points were inside (36 of 38), 37 found (38).
- Below 240 fps every hit not timed by sound is today's to the bit, on every clip above. Eight hits found today
  are now "found point too uncertain": weak turns that couldn't be placed at the sound's moment, whose pass 2
  impact was 1.1 to 1.7 frames from it while today claimed one frame (two of them were outside today's claim).
- The self-check counts reference turns (clear and pinned in both passes), chosen on the tuning seeds before any
  held-out run: a stricter set than the bar's "clear turns".

Wall map from autocal. measure.build maps the wall from pilot_eye.yaml's hand clicks only: autocal's map is
PREDICTED, its sd_px is uncalibrated, and wall_unc_m leaves out a map's error, so it never reaches the hit table.
A session.yaml `wall_map` key switches nothing (the build's summary entry and --why say so). For a look only,
`--wall-map autocal` on --why and --eval lets a spot with no wall_px block at all use autocal's suggestion
(clicks that can't map the wall say so and never fall back to it). measure never imports autocal: it reads the
suggested.json that

    python -m autocal.place --clip <clip> --spot A --out ../data/processed/frontier/autocal/<session>/A

writes (autocal_file), only when it found the court and is labelled PREDICTED (a MOCK one, solved from a
simulated frame, is refused). The eval's mapping then says "autocal PREDICTED court-line fit ... not hand
clicks" and each clip entry has autocal_map true.

When the detector isn't confident, the columns stay empty, src_wall_point is "failed", and flags says
"wall point not found: <why>". The whys: no ball track at the wall, too few frames either side of the turn,
ball track too noisy, no turn in the ball's track near the wall sound (the two-sided path must fit TURN_F_MIN
times better, as an F ratio, than one straight path: the sound alone never places a point on a track that
doesn't turn), turn more than MAX_GAP_FRAMES frames from the wall sound (pass 1 or pass 2 saw a clear turn
further away), two ball-like tracks, found point off the front wall, found point too uncertain, frames
unreadable. A found point gets src_wall_point
"auto", the speed is solved again with it (measure.build.ball_numbers, as for a clicked point, with wall_unc_m),
and so are the launch angles (measure/launch.py), which flags says "use the taped hitting spot".

Order with hand fixes: measure.build applies fixes.jsonl first (measure/fixes.py), then this. A hit with a hand
wall click in force (src_wall_point "hand", or a click that couldn't be mapped or maps off the wall) is never
touched here, so a hand fix always wins. A hit with only a hand contact frame still gets an auto wall point.

It never runs, and says why ("wall point auto not run: <why>" in flags and in the clip's summary entry), for a
clip with no wall mapping for its phone spot (no hand clicks, or clicks that can't map the wall). A sound-only
clip and a
hit with no wall sound are skipped and counted in the clip's summary entry ("wall_points").

The eval (`--eval`) runs the detector on every hit in the session's hits.parquet that has a wall time and a
video, and compares it with:
- the hand clicks in fixes.jsonl, when there are any: the error in cm, median and 90th percentile, and how many
  are wrong (more than WRONG_M apart) or outside the auto point's own wall_unc_m;
- pilot_eye.yaml's taped cross (pilot.wall_mapping_check): how far the wall mapping itself puts the cross;
- pilot_eye.yaml's wall_frames (question 2's frames read by eye), against the frame of the video's turn.
It prints how many hits were found and failed (and why), the timing used for each clip (the wall sound's
travel time, the clip's video-minus-sound offset), and writes contact sheets of the impact frames (two frames
either side) with the found point and the track drawn, to data/processed/sessions/<name>/wall_point_eval/
(git-ignored), with eval.json beside them. It changes nothing else.

The why (`--why`) says in plain words why a session's hits have (or haven't) a wall point: the wall_points mode and
where it came from, the wall map used here (--wall-map), each phone spot's wall map (clicks, autocal's suggestion,
or why none), each clip's sidecar, frame rate, frame times (irregular gaps, a frame count the reader would refuse)
and the detector's counts for its rate, the built hits.parquet's wall flags counted, and (unless --no-detect) the
detector run now on every hit with a wall time, its hits counted per reason. Then the likely causes, most basic
first. It reads only, and never data/processed/trials: the report is printed first, then written only with --out (a
path, or none for a new file in data/processed/sessions/<name>/wall_point_why/), never over a file, never under
data/raw or data/processed/trials. --eval's contact sheets obey the same two folders.

Known limits: no taped check on real footage (60 and 120 fps on synthetic clips and one real clip by eye); the wall
mapping's error isn't in wall_unc_m; a ball whose shadow touches it on the wall pulls its centre towards the
shadow; a ball hidden by the player at the impact (more likely from spot B) fails; at 60 fps a faint streak may not
survive a phone's video compression, and a stock camera's stabilisation can shift the wall between frames; an HDR
clip (a stock iPhone's HLG) decodes with half the white wall clipped, which drops a streak's faint ends; the
build decodes each clip once more, up to its last hit's wall frame.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterator

import numpy as np

from measure.fixes import (FIXES_FILE, HAND, WALL_MARGIN_M, WALL_TOP_M, WallMap, in_force, map_ball,
                           processed_dir_for, read_records, spot_for, wall_map)

try:  # the Mac's measure.timing (same arguments, same answer) once it lands; until then measure.fixes'
    from measure.timing import travel_s  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover - which one is present depends on what has merged
    from measure.fixes import travel_s

AUTO = "auto"
MODES = ("off", AUTO)
KEY = "wall_points"  # the session.yaml key
MAP_KEY = "wall_map"  # session.yaml: not a switch; the build and --why only say that they don't use it
CLICKS, AUTOCAL_MAP = "clicks", "autocal"  # --wall-map on --why and --eval (never measure.build)
MAP_MODES = (CLICKS, AUTOCAL_MAP)
MAP_NOTE = ("session.yaml wall_map is not used: the build maps the wall from pilot_eye.yaml's hand clicks only; "
            "autocal's wall map is for --why and --eval (--wall-map autocal), PREDICTED, report only")

BALL_M = 0.040  # physics/ball.py BALL_DIAMETER_M
# Frame counts as tuned on GhostCapture clips at REF_FPS. A clip at another rate uses rates(fps) instead, which
# gives exactly these at 240 fps (module doc, "Frame rates").
REF_FPS = 240.0
REF_TOL = 0.01  # a measured rate within 1% of REF_FPS (239.98 from time stamps) uses the tuned counts as they are
MIN_FPS = 50.0  # below this (a 30 fps clip) the detector is not run: it was never checked there
WINDOW_FRAMES = 20  # frames read either side of the frame where the wall sound was made
SEARCH_FRAMES = 12  # pass 1 looks for the video's turn this far either side of the sound's moment
FIT_FRAMES = 6  # frames either side of the impact the path fit uses
MAX_GAP_FRAMES = 3  # pass 2 keeps the impact within this many frames of the sound's moment (plus the clip's offset)
MIN_SIDE = 3  # tracked frames needed on each side of the impact
MAX_MISS = 2  # a track may skip this many frames
CLEAR_TURN_FRAMES = 0.5  # a turn that pins t0 within this (profile half-width) is clear
TURN_F_MIN = 20.0  # the two-sided path must beat one straight path by this F ratio: the track really turns
MIN_CLEAR = 3  # clear turns a clip needs before its video-minus-sound offset is used
MAX_OFFSET_FRAMES = 6.0
TIME_PRIOR_FRAMES = 1.0  # the sound's moment as a prior on t0: one frame either way
BG_STRIDE = 2  # the background is the median of every BG_STRIDE-th frame of the window
# How MAX_GAP_FRAMES and MAX_OFFSET_FRAMES split at REF_FPS: 1.5 frames that scale with the frame (half an
# exposure plus the rolling shutter's read-out) and the rest a fixed time (the phone's sound-to-picture offset).
FRAME_PART = 1.5
GAP_FIXED_S = (MAX_GAP_FRAMES - FRAME_PART) / REF_FPS  # 6.25 ms
OFFSET_FIXED_S = (MAX_OFFSET_FRAMES - FRAME_PART) / REF_FPS  # 18.75 ms
K_SIGMA = 5.0  # a candidate is this many noise sigmas darker than the background ...
MIN_DARK = 10.0  # ... and at least this many grey levels
AREA_MIN, AREA_MAX = 0.15, 12.0  # a candidate's area, in balls' discs
MAX_LEN_BALLS = 6.0  # longer than this many balls (plus 4 px) is not a ball
MAX_COMPONENTS = 400  # a frame with more blobs than this is noise
MAX_PER_FRAME = 8  # candidates kept per frame (the darkest)
GATE_BALLS = 2.0  # a linked point may be this many balls from where the track's speed puts it
IMAGE_SPEED_MPS = 30.0  # the ball's image crosses the wall plane at most this fast (a track's first step)
STREAK_MPS = 45.0  # ... and a blob may be a streak this fast over a whole frame (nearer the phone it looks faster)
PX_FLOOR = 0.5  # the smallest pixel error claimed for a ball's centre
MAX_RMS_BALLS = 0.35  # a fit with residuals above this many balls is too noisy
MAX_UNC_M = 0.15  # a found point more uncertain than this is left empty
AMBIGUOUS_BALLS = 2.0  # a second track as good ending this far from the best makes the hit ambiguous
TURN_DEG_MIN = 10.0  # below 240 fps, a clear turn that bends the image path less than this is placed by time
MIN_TIMED = 5  # below 240 fps, reference turns a clip needs before its sound's own time error replaces one frame
PLACE_SIDE = 2  # tracked points a side the path needs to be placed at the wall sound's moment (below 240 fps)
TIMED_COVER = 0.95  # that time error covers this share; its reference turns, left out in turn, must show it too
GROW, LOW_SIGMA = 0.4, 3.0  # below 240 fps a blob reaching the threshold is grown down to this share of it (and
# this many noise sigmas), so a streak that crosses a painted line, where it is fainter, stays one blob
WRONG_M = 0.10  # the eval: an auto point this far from the hand click is wrong
SHEET_HITS = 8  # hits per contact sheet
EVAL_DIR = "wall_point_eval"

ORANGE = (61, 138, 255)  # #FF8A3D in BGR: what the player did
WHITE = (255, 255, 255)


class WallPointError(ValueError):
    """A wall_points setting, or an eval input, that can't be used."""


# ---- frame rates ------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Rates:
    """The detector's frame counts for one clip's frame rate (module doc, "Frame rates")."""

    fps: float
    ref: bool  # within REF_TOL of REF_FPS: the tuned counts, as they are
    window: int  # WINDOW_FRAMES
    search: float  # SEARCH_FRAMES
    fit: float  # FIT_FRAMES
    max_gap: float  # MAX_GAP_FRAMES
    min_side: int  # MIN_SIDE
    max_miss: int  # MAX_MISS
    clear_turn: float  # CLEAR_TURN_FRAMES
    max_offset: float  # MAX_OFFSET_FRAMES
    time_prior: float  # TIME_PRIOR_FRAMES
    bg_stride: int  # BG_STRIDE
    max_len_balls: float  # MAX_LEN_BALLS, or the longest streak a ball can draw in one frame's exposure
    area_max: float  # AREA_MAX, likewise
    streaks: bool  # below the reference rate (under REF_FPS * (1 - REF_TOL)): the long-streak rules (module doc,
    # steps 3 and 4), the bounded turn profile (step 5) and the impact rule (step 6)

    def text(self) -> str:
        return (f"{self.fps:.1f} fps" + (" (the tuned 240 fps settings)" if self.ref else "")
                + f": window +-{self.window} frames, fit {_n(self.fit)}, search {_n(self.search)}, "
                  f"gap {_n(self.max_gap)}, offset up to {_n(self.max_offset)}, skip {self.max_miss}, "
                  f"blob up to {self.max_len_balls:.1f} balls long")


def _n(x: float) -> str:
    """A frame count as written in a why: 3.0 is "3", 1.9 is "1.9"."""
    return f"{x:g}"


def _tenth(x: float) -> float:
    """x rounded half up to a tenth of a frame, the impact grid's step."""
    return math.floor(10.0 * x + 0.5) / 10.0


def _derive(fps: float) -> Rates:
    """The counts from their times (see the module doc). At exactly REF_FPS every value is the tuned one."""
    k = fps / REF_FPS
    max_gap = _tenth(FRAME_PART + GAP_FIXED_S * fps)
    max_offset = _tenth(FRAME_PART + OFFSET_FIXED_S * fps)
    max_miss = max(1, int(math.floor(MAX_MISS * k + 0.5)))
    fit = float(max(int(math.floor(FIT_FRAMES * k + 0.5)), MIN_SIDE + max_miss))
    search = float(max(int(math.floor(SEARCH_FRAMES * k + 0.5)), math.ceil(max_offset + max_gap - 1e-9)))
    window = max(int(math.floor(WINDOW_FRAMES * k + 0.5)), math.ceil(search + fit + 1 - 1e-9),
                 math.ceil(max_offset + max_gap + fit + 1 - 1e-9))
    streak = STREAK_MPS / fps / BALL_M  # balls the fastest ball image moves in one whole frame's exposure
    return Rates(fps=fps, ref=False, window=window, search=search, fit=fit, max_gap=max_gap, min_side=MIN_SIDE,
                 max_miss=max_miss, clear_turn=CLEAR_TURN_FRAMES, max_offset=max_offset,
                 time_prior=TIME_PRIOR_FRAMES, bg_stride=max(1, int(math.floor(BG_STRIDE * k + 0.5))),
                 max_len_balls=max(MAX_LEN_BALLS, 1.0 + streak), area_max=max(AREA_MAX, 1.0 + 4.0 / math.pi * streak),
                 streaks=fps < REF_FPS * (1.0 - REF_TOL))


def rates(fps: float | None) -> Rates:
    """The frame counts for a clip filmed at fps (None or unusable: the reference rate's)."""
    if fps is None or not math.isfinite(float(fps)) or float(fps) <= 0 or abs(float(fps) / REF_FPS - 1.0) <= REF_TOL:
        return Rates(fps=REF_FPS if fps is None or not math.isfinite(float(fps)) or float(fps) <= 0 else float(fps),
                     ref=True, window=WINDOW_FRAMES, search=float(SEARCH_FRAMES), fit=float(FIT_FRAMES),
                     max_gap=float(MAX_GAP_FRAMES), min_side=MIN_SIDE, max_miss=MAX_MISS,
                     clear_turn=CLEAR_TURN_FRAMES, max_offset=MAX_OFFSET_FRAMES, time_prior=TIME_PRIOR_FRAMES,
                     bg_stride=BG_STRIDE, max_len_balls=MAX_LEN_BALLS, area_max=AREA_MAX, streaks=False)
    return _derive(float(fps))


# ---- turning it on --------------------------------------------------------------------------------------

def mode_for(raw: dict[str, Any], override: str | None = None) -> tuple[str, str]:
    """("auto" or "off", why) for a session: --wall-points wins, else session.yaml wall_points, else off."""
    if override is not None:
        mode = str(override).strip().lower()
        if mode not in MODES:
            raise WallPointError(f"--wall-points must be auto or off, not {override!r}")
        return mode, "--wall-points"
    value = raw.get(KEY)
    if value is None or value is False:
        return "off", "off unless session.yaml says wall_points: auto"
    mode = str(value).strip().lower()
    if mode not in MODES:
        raise WallPointError(f"session.yaml: wall_points must be auto or off, not {value!r}")
    return mode, "session.yaml wall_points"


# ---- the wall in the frame --------------------------------------------------------------------------------

def _apply(h: np.ndarray, pts: Any) -> np.ndarray:
    p = np.atleast_2d(np.asarray(pts, float))
    q = np.c_[p, np.ones(len(p))] @ h.T
    return q[:, :2] / q[:, 2:3]


def jacobian(h: np.ndarray, px: Any) -> np.ndarray:
    """2 x 2 metres per pixel of the homography h at pixel px (columns: d/dx, d/dy)."""
    x, y = (float(v) for v in px)
    e = 0.5
    a = _apply(h, [[x + e, y], [x - e, y], [x, y + e], [x, y - e]])
    return np.column_stack([(a[0] - a[1]) / (2 * e), (a[2] - a[3]) / (2 * e)])


@dataclass(frozen=True)
class WallView:
    """The front wall as one phone spot sees it."""

    wm: WallMap
    quad_px: np.ndarray  # 4 x 2 pixels: the wall from the floor to WALL_TOP_M, widened by WALL_MARGIN_M
    ball_px: float  # the ball's diameter in pixels at the wall
    ball_basis: str
    target_px: np.ndarray


def wall_view(wm: WallMap, geo: Any, eye: dict[str, Any]) -> WallView:
    from measure.pilot import COURT_WIDTH_M

    inv = np.linalg.inv(wm.h)
    m = WALL_MARGIN_M
    corners = [[-m, -m], [COURT_WIDTH_M + m, -m], [COURT_WIDTH_M + m, WALL_TOP_M], [-m, WALL_TOP_M]]
    quad = _apply(inv, corners)
    target_left = float(geo.target[0])
    target_px = _apply(inv, [[target_left, float(geo.target[1])]])[0]
    given = (eye.get("ball_px_across") or {}) if isinstance(eye.get("ball_px_across"), dict) else {}
    given = {str(k).strip().upper(): v for k, v in given.items()}.get(wm.spot)
    if isinstance(given, (int, float)) and not isinstance(given, bool) and 2 <= float(given) <= 80:
        return WallView(wm, quad, float(given), f"pilot_eye.yaml ball_px_across {wm.spot} (hand-checked)", target_px)
    j = jacobian(wm.h, target_px)
    px_per_m = 1.0 / math.sqrt(abs(float(np.linalg.det(j))))
    return WallView(wm, quad, max(2.0, BALL_M * px_per_m), "40 mm through the wall mapping at the target", target_px)


def wall_map_mode(override: str | None = None) -> tuple[str, str]:
    """("clicks" or "autocal", why) for --why and --eval: --wall-map, else clicks. measure.build never asks: it
    maps the wall from hand clicks only."""
    if override is None:
        return CLICKS, "pilot_eye.yaml wall_px only (--wall-map autocal tries autocal's suggestion, PREDICTED)"
    mode = str(override).strip().lower()
    if mode not in MAP_MODES:
        raise WallPointError(f"--wall-map must be {' or '.join(MAP_MODES)}, not {override!r}")
    return mode, "--wall-map (autocal: PREDICTED, report only, never in the hit table)" if mode == AUTOCAL_MAP \
        else "--wall-map"


def map_note(raw: dict[str, Any]) -> str | None:
    """MAP_NOTE when session.yaml has a wall_map key (it switches nothing), else None."""
    value = raw.get(MAP_KEY)
    return None if value is None or str(value).strip().lower() == CLICKS else MAP_NOTE


def autocal_file(session_folder: Path, spot: str) -> Path:
    """Where autocal's suggestion for one phone spot is read from: data/processed/frontier/autocal/<session>/<SPOT>/
    suggested.json, the folder autocal.place writes with --out (autocal writes under data/processed only inside
    frontier/). measure never imports autocal: it reads the file autocal wrote."""
    from coach.hits import PROCESSED_SESSIONS

    processed = processed_dir_for(session_folder)
    root = (processed.parent.parent if processed is not None else PROCESSED_SESSIONS.parent) / "frontier" / "autocal"
    return root / Path(session_folder).name / str(spot).upper() / "suggested.json"


def autocal_wall_map(session_folder: Path, spot: str | None) -> tuple[WallMap | None, str]:
    """The wall map from autocal's suggested wall_px for the spot (PREDICTED: solved from the court lines, not
    clicked), or (None, why)."""
    from measure.pilot import wall_homography

    if spot is None:
        return None, "no autocal wall map without the clip's phone spot"
    path = autocal_file(session_folder, spot)
    if not path.is_file():
        return None, (f"no autocal suggestion for spot {spot} (make one: python -m autocal.place --clip <clip> "
                      f"--spot {spot} --out {path.parent})")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        return None, f"autocal suggestion for spot {spot} unreadable ({type(exc).__name__})"
    if not isinstance(data, dict) or not data.get("found"):
        return None, f"autocal found no court for spot {spot} ({path})"
    label = str(data.get("label") or "")
    if label != "PREDICTED":  # MOCK: solved from a simulated frame, never a map for a recording
        return None, f"autocal suggestion for spot {spot} is labelled {label or 'nothing'}, not PREDICTED ({path})"
    blocks = data.get("wall_px") if isinstance(data.get("wall_px"), dict) else {}
    block = {str(k).strip().upper(): v for k, v in blocks.items()}.get(spot)
    if not isinstance(block, dict):
        return None, f"autocal suggestion {path} has no wall_px for spot {spot}"
    points = {k: v.get("px") for k, v in block.items() if isinstance(v, dict)}
    try:
        h, names = wall_homography(points)
    except (KeyError, TypeError, ValueError) as exc:
        return None, f"autocal suggestion for spot {spot} can't map the wall ({exc})"
    return WallMap(spot, h, f"autocal {label} court-line fit for spot {spot}, {len(names)} wall points, not hand "
                            f"clicks ({path})"), ""


def wall_map_for(session_folder: Path, eye: dict[str, Any], spot: str | None,
                 mode: str) -> tuple[WallMap | None, str, bool]:
    """(wall map, why none, from autocal) for one spot, for --why and --eval: pilot_eye.yaml's clicks always win;
    autocal's suggestion only with --wall-map autocal and when the spot has no clicks at all (clicks that can't map
    the wall say so; they never fall back to autocal)."""
    wm, why = wall_map(eye, spot)
    if wm is not None or mode != AUTOCAL_MAP or spot is None or _has_clicks(eye, spot):
        return wm, why, False
    wm2, why2 = autocal_wall_map(session_folder, spot)
    return (wm2, "", True) if wm2 is not None else (None, f"{why}; {why2}", False)


def _has_clicks(eye: dict[str, Any], spot: str) -> bool:
    """pilot_eye.yaml has a wall_px block for the spot, whether or not it maps the wall."""
    clicks = eye.get("wall_px") if isinstance(eye.get("wall_px"), dict) else {}
    return str(spot).strip().upper() in {str(k).strip().upper() for k in clicks}


def _roi(view: WallView, size: tuple[int, int]) -> tuple[tuple[int, int, int, int], np.ndarray]:
    """((x0, y0, x1, y1) crop of the frame, its mask of the wall quad)."""
    import cv2

    w, h = size
    pad = int(math.ceil(2 * view.ball_px))
    q = view.quad_px
    x0, y0 = max(0, int(math.floor(q[:, 0].min())) - pad), max(0, int(math.floor(q[:, 1].min())) - pad)
    x1, y1 = min(w, int(math.ceil(q[:, 0].max())) + pad), min(h, int(math.ceil(q[:, 1].max())) + pad)
    if x1 - x0 < 8 or y1 - y0 < 8:
        raise WallPointError("the wall quad is outside the frame")
    mask = np.zeros((y1 - y0, x1 - x0), np.uint8)
    cv2.fillPoly(mask, [np.round(q - [x0, y0]).astype(np.int32)], 1)
    return (x0, y0, x1, y1), mask.astype(bool)


# ---- frames ------------------------------------------------------------------------------------------------

Reader = Callable[[Path, list[tuple[int, int]], int], Iterator[tuple[int, np.ndarray, np.ndarray]]]


def _stacked(got: list[tuple[int, np.ndarray]]) -> tuple[np.ndarray, np.ndarray]:
    """(frame numbers, frames) of one window. Called on the list popped from read_windows' store, so that list is
    freed before the window is handed on (memory, 15 Dec: a 4K window is otherwise held twice)."""
    return (np.array([g[0] for g in got], int),
            np.stack([g[1] for g in got]) if got else np.zeros((0, 1, 1), np.uint8))


def read_windows(clip: Path, windows: list[tuple[int, int]], n_times: int) -> Iterator[tuple[int, np.ndarray, np.ndarray]]:
    """Yield (window number, frame indices, grey frames) as each window's last frame is read. Frames are decoded in
    order from the start of the clip (grab every frame, retrieve only the wanted ones), so a frame number never
    lands a frame off. Refuses a clip whose frame count differs from its frame times by more than 1."""
    import cv2

    cap = cv2.VideoCapture(str(clip))
    auto = getattr(cv2, "CAP_PROP_ORIENTATION_AUTO", None)
    if auto is not None:  # pixels as the video plays (autorotated), as the wall clicks and the fix page use
        cap.set(auto, 1)
    try:
        if not cap.isOpened():
            raise WallPointError(f"can't read the video of {clip.name}")
        n_file = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if n_file and abs(n_file - n_times) > 1:
            raise WallPointError(f"{clip.name} has {n_file} video frames but {n_times} frame times")
        order = sorted(range(len(windows)), key=lambda k: windows[k][1])
        held: dict[int, list[tuple[int, np.ndarray]]] = {k: [] for k in order}
        want: dict[int, list[int]] = {}
        for k, (a, b) in enumerate(windows):
            for i in range(a, b + 1):
                want.setdefault(i, []).append(k)
        top = max((b for _, b in windows), default=-1)
        nxt = 0
        for i in range(top + 1):
            if not cap.grab():
                break
            if i in want:
                ok, img = cap.retrieve()
                if ok and img is not None:
                    grey = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                    for k in want[i]:
                        held[k].append((i, grey))
            while nxt < len(order) and windows[order[nxt]][1] <= i:
                k = order[nxt]
                yield (k, *_stacked(held.pop(k)))
                nxt += 1
        for k in order[nxt:]:  # past the end of the video
            yield (k, *_stacked(held.pop(k, [])))
    finally:
        cap.release()


# ---- candidates and tracks ------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Cand:
    k: int  # position in the window
    t: float  # frame time, s (audio clock)
    x: float  # full-frame pixels
    y: float
    dark: float  # peak darkness above the background, grey levels


def candidates(frames: np.ndarray, times: np.ndarray, mask: np.ndarray, ball_px: float,
               offset: tuple[int, int] = (0, 0), rt: Rates | None = None) -> tuple[list[list[Cand]], dict[str, Any]]:
    """Ball candidates in each frame (see the module doc, steps 2 and 3). frames: n x h x w grey, cropped to the
    mask's box; offset: the crop's top-left corner in the full frame; rt: the clip's frame counts (default 240 fps)."""
    import cv2

    rt = rt or rates(None)
    # Memory (15 Dec, 4K readiness): the median runs on the uint8 frames and each frame turns into float32 on its own,
    # so a 4K window is never held as float32 whole. For uint8 every median is an integer or a half integer, exact in
    # float32, so the background and every candidate are bit-identical to the float32 window's (test_wall_point).
    src = frames if frames.dtype == np.uint8 else frames.astype(np.float32)
    # every other frame at 240 fps: the ball covers any pixel in a few
    bg = np.median(src[::rt.bg_stride], axis=0).astype(np.float32)
    cols = mask[:, ::3]  # every third column is plenty for a row's median
    rows_ok = cols.sum(axis=1) >= 8
    safe = np.maximum(bg[:, ::3], 4.0)
    sigma = max(0.8, ball_px / 4.0)
    a_ball = math.pi * ball_px ** 2 / 4.0
    a_min, a_max = max(2.0, AREA_MIN * a_ball), rt.area_max * a_ball + 4.0 * ball_px
    max_len = rt.max_len_balls * ball_px + 4.0
    reach = int(math.ceil(ball_px))
    rim = None
    if rt.streaks:  # the wall area's one-pixel edge, the frame's edge included
        inner = cv2.erode(mask.astype(np.uint8), np.ones((3, 3), np.uint8), borderType=cv2.BORDER_CONSTANT,
                          borderValue=0)
        rim = mask & ~inner.astype(bool)
    out: list[list[Cand]] = []
    noise: list[float] = []
    noisy = 0
    for k in range(frames.shape[0]):
        fk = frames[k].astype(np.float32)
        ratio = np.where(cols, fk[:, ::3] / safe, np.nan)
        with np.errstate(all="ignore"):
            gain = np.nanmedian(ratio[rows_ok], axis=1) if rows_ok.any() else np.array([])
        g = np.ones(frames.shape[1], np.float32)
        if gain.size:
            g[rows_ok] = gain
            g[~np.isfinite(g) | (g <= 0)] = 1.0
            g = cv2.medianBlur(g.reshape(-1, 1).astype(np.float32), 5).ravel() if g.size >= 5 else g
        dark = bg - fk / g[:, None]
        dark = cv2.GaussianBlur(dark, (0, 0), sigma)
        vals = dark[mask][::7]  # a sample is plenty for the noise level
        sd = 1.4826 * float(np.median(np.abs(vals - np.median(vals)))) if vals.size else 0.0
        noise.append(sd)
        thr = max(K_SIGMA * sd, MIN_DARK)
        hot = ((dark > thr) & mask).astype(np.uint8)
        seeds = None
        if rt.streaks:  # a streak crossing a painted line splits there: grow each blob down to a lower level
            seg = max(GROW * thr, LOW_SIGMA * sd)
            hot = ((dark > seg) & mask).astype(np.uint8)
            n, lab, stats, _ = cv2.connectedComponentsWithStats(hot, connectivity=8)
            seeds = set(np.unique(lab[(dark > thr) & mask]).tolist()) - {0}  # blobs that reach thr
            many = len(seeds) > MAX_COMPONENTS
        else:
            seg = thr
            n, lab, stats, _ = cv2.connectedComponentsWithStats(hot, connectivity=8)
            many = n - 1 > MAX_COMPONENTS
        if many:
            noisy += 1
            out.append([])
            continue
        big = np.zeros_like(hot)
        keep = []
        for j in range(1, n):
            if seeds is not None and j not in seeds:
                continue
            x, y, w, h, area = (int(v) for v in stats[j])
            if area > a_max or max(w, h) > max_len:
                big[lab == j] = 1
            elif area >= a_min:
                keep.append(j)
        if big.any():
            big = cv2.dilate(big, np.ones((2 * reach + 1, 2 * reach + 1), np.uint8))
        found = []
        for j in keep:
            x, y, w, h, _ = (int(v) for v in stats[j])
            sub = (lab[y:y + h, x:x + w] == j)
            if rim is not None and bool((rim[y:y + h, x:x + w] & sub).any()):
                continue  # part of the streak is outside: its centre would be pulled inwards, by balls at 60 fps
            wts = np.where(sub, dark[y:y + h, x:x + w] - seg, 0.0)
            tot = float(wts.sum())
            if tot <= 0:
                continue
            yy, xx = np.mgrid[y:y + h, x:x + w]
            cx, cy = float((wts * xx).sum() / tot), float((wts * yy).sum() / tot)
            if big[min(int(round(cy)), big.shape[0] - 1), min(int(round(cx)), big.shape[1] - 1)]:
                continue
            found.append(Cand(k, float(times[k]), cx + offset[0], cy + offset[1], float(dark[y:y + h, x:x + w][sub].max())))
        found.sort(key=lambda c: -c.dark)
        out.append(found[:MAX_PER_FRAME])
    return out, {"noise_grey": round(float(np.median(noise)), 2) if noise else None, "noisy_frames": noisy}


def link(cands: list[list[Cand]], ball_px: float, max_step_px: float, rt: Rates | None = None) -> list[list[Cand]]:
    """Tracks through the per-frame candidates (module doc, step 4)."""
    rt = rt or rates(None)
    active: list[list[Cand]] = []
    done: list[list[Cand]] = []
    gate0 = GATE_BALLS * ball_px
    for k, cs in enumerate(cands):
        used: set[int] = set()
        for tr in sorted(active, key=len, reverse=True):
            last = tr[-1]
            gap = k - last.k
            speed = 0.0
            if len(tr) >= 2:
                prev = tr[-2]
                vx, vy = (last.x - prev.x) / (last.k - prev.k), (last.y - prev.y) / (last.k - prev.k)
                speed = math.hypot(vx, vy)
                px, py, gate = last.x + vx * gap, last.y + vy * gap, gate0 + 0.5 * speed * gap
            else:
                px, py, gate = last.x, last.y, max_step_px * gap + gate0
            best, best_d = None, gate
            for j, c in enumerate(cs):
                d = math.hypot(c.x - px, c.y - py)
                if j not in used and d <= best_d:
                    best, best_d = j, d
            if best is None and rt.streaks and len(tr) >= 2:
                # Below 240 fps a frame's motion is several balls, and at the wall the ball turns: the next point
                # is then far from the straight-on guess, but no further from the last point than the ball's own
                # speed takes it (it comes back slower than it went in).
                best_d = gate0 + speed * gap
                for j, c in enumerate(cs):
                    d = math.hypot(c.x - last.x, c.y - last.y)
                    if j not in used and d <= best_d:
                        best, best_d = j, d
            if best is not None:
                used.add(best)
                tr.append(cs[best])
        for j, c in enumerate(cs):
            if j not in used:
                active.append([c])
        still = []
        for tr in active:
            (done if k - tr[-1].k > rt.max_miss else still).append(tr)
        active = still
    return [t for t in done + active if len(t) >= 2 * rt.min_side]


# ---- the turn ------------------------------------------------------------------------------------------------

@dataclass
class Turn:
    t0: float  # the impact time used, s (audio clock)
    p0: np.ndarray  # the impact point, full-frame pixels
    v_before: np.ndarray  # image velocity at the impact, px/s
    v_after: np.ndarray
    rms_px: float
    n_before: int
    n_after: int
    t_video: float  # the turn's time from the video alone (no prior)
    t_video_half: float  # its profile half-width, s
    clear: bool
    turn_f: float  # how much better the two-sided path fits than one straight path (F ratio)
    points: list[Cand] = field(default_factory=list)


def _fit(t: np.ndarray, xy: np.ndarray, t0: float) -> tuple[np.ndarray, float] | None:
    """The two-sided projective path through (t, xy) with its turn at t0: (8 parameters, pixel SSR)."""
    tau = t - t0
    n = len(t)
    A = np.zeros((2 * n, 8))
    b = np.zeros(2 * n)
    pre = tau < 0
    for c in range(2):
        r = slice(c, 2 * n, 2)
        A[r, c] = 1.0
        A[r, 2 + c] = np.where(pre, tau, 0.0)
        A[r, 4] = np.where(pre, -xy[:, c] * tau, 0.0)
        A[r, 5 + c] = np.where(pre, 0.0, tau)
        A[r, 7] = np.where(pre, 0.0, -xy[:, c] * tau)
        b[r] = xy[:, c]
    sol, _, rank, _ = np.linalg.lstsq(A, b, rcond=None)
    if rank < 8:
        return None
    pred = _path(sol, tau)
    if not np.all(np.isfinite(pred)):
        return None
    return sol, float(((xy - pred) ** 2).sum())


def _path(sol: np.ndarray, tau: np.ndarray) -> np.ndarray:
    tau = np.asarray(tau, float)
    pre = (tau < 0)[:, None]
    v = np.where(pre, sol[2:4], sol[5:7])
    w = np.where(pre[:, 0], sol[4], sol[7])[:, None]
    return (sol[:2] + v * tau[:, None]) / (1.0 + w * tau[:, None])


def _straight_ssr(t: np.ndarray, xy: np.ndarray) -> float:
    """Pixel SSR of one projective path through all the points (no turn)."""
    tau = t - t.mean()
    n = len(t)
    A = np.zeros((2 * n, 5))
    b = np.zeros(2 * n)
    for c in range(2):
        r = slice(c, 2 * n, 2)
        A[r, c], A[r, 2 + c], A[r, 4], b[r] = 1.0, tau, -xy[:, c] * tau, xy[:, c]
    sol, *_ = np.linalg.lstsq(A, b, rcond=None)
    pred = (sol[:2] + sol[2:4] * tau[:, None]) / (1.0 + sol[4] * tau[:, None])
    return float(((xy - pred) ** 2).sum()) if np.all(np.isfinite(pred)) else math.inf


def _velocity(sol: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Image velocity just before and just after the impact: d/dtau of (p0 + v tau) / (1 + w tau) at 0."""
    return sol[2:4] - sol[:2] * sol[4], sol[5:7] - sol[:2] * sol[7]


def fit_turn(track: list[Cand], centre: float, dt: float, search_frames: float, prior_s: float | None = None,
             prior_centre: float | None = None, rt: Rates | None = None) -> Turn | None:
    """Fit the turn of one track near `centre` (s). search_frames: how far t0 may be from centre. prior_s: with a
    number, (t0 - prior_centre) / prior_s is added to the fit's cost (in its own noise units)."""
    rt = rt or rates(None)
    reach = (search_frames + rt.fit + 0.5) * dt
    pts = [c for c in track if abs(c.t - centre) <= reach]
    if len(pts) < 2 * rt.min_side:
        return None
    t = np.array([c.t for c in pts])
    xy = np.array([[c.x, c.y] for c in pts])
    grid = centre + np.arange(-10 * search_frames, 10 * search_frames + 1) * dt / 10.0
    ssr = np.full(grid.size, np.inf)
    for g_i, g in enumerate(grid):
        nb, na = int((t < g).sum()), int((t >= g).sum())
        if nb < rt.min_side or na < rt.min_side:
            continue
        got = _fit(t, xy, g)
        if got is not None:
            ssr[g_i] = got[1]
    if not np.isfinite(ssr).any():
        return None
    i_free = int(np.argmin(ssr))
    dof = max(1, 2 * len(pts) - 8)
    sigma2 = max(PX_FLOOR ** 2, ssr[i_free] / dof)
    turn_f = (_straight_ssr(t, xy) - ssr[i_free]) / 3.0 / sigma2
    chi = (ssr - ssr[i_free]) / sigma2
    in_i = np.nonzero(np.isfinite(chi) & (chi <= 1.0))[0]
    inside = grid[in_i]
    half = 0.5 * float(inside.max() - inside.min()) if inside.size else math.inf
    clear = bool(half <= rt.clear_turn * dt)
    if clear and rt.streaks:  # below the reference rate a 3 + 3 track's profile can be cut short by the grid's edge
        lo, hi = int(in_i.min()), int(in_i.max())  # or by too few points a side, not by the data: not clear then
        clear = not (lo == 0 or hi == grid.size - 1 or not np.isfinite(ssr[lo - 1]) or not np.isfinite(ssr[hi + 1]))
    cost = chi.copy()
    if prior_s is not None:
        pc = centre if prior_centre is None else prior_centre
        cost = cost + ((grid - pc) / prior_s) ** 2
    i_use = int(np.argmin(cost))
    t0 = float(grid[i_use])
    sol, s = _fit(t, xy, t0)  # type: ignore[misc]
    vb, va = _velocity(sol)
    return Turn(t0=t0, p0=sol[:2].copy(), v_before=vb, v_after=va, rms_px=math.sqrt(s / dof),
                n_before=int((t < t0).sum()), n_after=int((t >= t0).sum()), t_video=float(grid[i_free]),
                t_video_half=half, clear=clear, turn_f=float(turn_f), points=pts)


def place_at(turn: Turn, t0: float) -> Turn | None:
    """The same points' two-sided path with its impact at t0 (the wall sound's moment, module doc, step 6), or None
    when fewer than PLACE_SIDE points fall either side or the fit fails. Only the point, its fit residual and the
    points a side are the new fit's: the ball's image speed (v_before, v_after) and the video's own timing
    (t_video, its profile, clear, turn_f) stay the turn's, fitted with MIN_SIDE points a side."""
    t = np.array([c.t for c in turn.points])
    xy = np.array([[c.x, c.y] for c in turn.points])
    nb, na = int((t < t0).sum()), int((t >= t0).sum())
    if nb < PLACE_SIDE or na < PLACE_SIDE:
        return None
    got = _fit(t, xy, t0)
    if got is None:
        return None
    sol, ssr = got
    return Turn(t0=float(t0), p0=sol[:2].copy(), v_before=turn.v_before, v_after=turn.v_after,
                rms_px=math.sqrt(ssr / max(1, 2 * len(t) - 8)), n_before=nb, n_after=na, t_video=turn.t_video,
                t_video_half=turn.t_video_half, clear=turn.clear, turn_f=turn.turn_f, points=turn.points)


def best_turn(tracks: list[list[Cand]], centre: float, dt: float, search_frames: float, ball_px: float,
              prior_s: float | None = None, prior_centre: float | None = None,
              rt: Rates | None = None) -> tuple[Turn | None, str]:
    """The ball's turn among the tracks, or (None, why)."""
    fits = []
    for tr in tracks:
        turn = fit_turn(tr, centre, dt, search_frames, prior_s, prior_centre, rt)
        if turn is not None:
            fits.append(turn)
    if not fits:
        return None, "no ball track at the wall" if not tracks else "too few frames either side of the turn"
    good = [f for f in fits if f.rms_px <= max(1.0, MAX_RMS_BALLS * ball_px)]
    if not good:
        return None, "ball track too noisy"
    good = [f for f in good if f.turn_f >= TURN_F_MIN]
    if not good:
        return None, "no turn in the ball's track near the wall sound"
    good.sort(key=lambda f: (-(f.n_before + f.n_after), f.rms_px))
    best = good[0]
    for other in good[1:]:
        if (other.n_before + other.n_after >= best.n_before + best.n_after - 1
                and np.hypot(*(other.p0 - best.p0)) > AMBIGUOUS_BALLS * ball_px
                and other.rms_px <= 1.5 * best.rms_px):
            return None, "two ball-like tracks"
    return best, ""


# ---- one hit, one clip ----------------------------------------------------------------------------------------

@dataclass
class Found:
    """One hit's result: a point, or why not, with the timing it used."""

    ok: bool
    why: str = ""
    turn: Turn | None = None
    wall_x_m: float | None = None
    wall_y_m: float | None = None
    wall_unc_m: float | None = None
    miss_m: float | None = None
    point: np.ndarray | None = None  # court xyz
    px_err_m: float | None = None
    motion_m: float | None = None
    t_made_s: float | None = None  # the wall sound's moment: t_wall_s minus its travel (target as the wall point)
    travel_ms: float | None = None
    travel_found_ms: float | None = None  # the travel again with the found point
    made_frame: int | None = None
    impact_frame: int | None = None  # the frame nearest the impact used
    video_frame: int | None = None  # the frame nearest the video's own turn
    gap_frames: float | None = None  # video's turn minus the sound's moment (found point's travel), frames
    clear: bool = False
    timed: bool = False  # below 240 fps: the impact placed at the wall sound's moment, not pinned by the video
    tiles: dict[int, np.ndarray] | None = None  # frame index -> crop, for the contact sheet
    tile_origin: tuple[int, int] | None = None


def turn_deg(turn: Turn) -> float:
    """How far the ball's image path bends at the impact, degrees (0: on in a straight line, 180: straight back)."""
    a, b = np.asarray(turn.v_before, float), np.asarray(turn.v_after, float)
    na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
    if na <= 0 or nb <= 0 or not math.isfinite(na * nb):
        return 0.0
    return math.degrees(math.acos(max(-1.0, min(1.0, float(a @ b) / (na * nb)))))


def pinned(turn: Turn, rt: Rates | None = None) -> bool:
    """Below the reference rate, a clear turn that bends the path by TURN_DEG_MIN or more: the video alone pins its
    impact (module doc, step 6). Never at or above it, where every turn keeps the tuned rule."""
    rt = rt or rates(None)
    return bool(rt.streaks and turn.clear and turn_deg(turn) >= TURN_DEG_MIN)


def impact_unc_s(turn: Turn, dt: float, rt: Rates | None = None, timed_s: float | None = None) -> float:
    """How far off the impact time may be, s (the motion part of wall_unc_m, module doc, step 6). At and above the
    reference rate, and for a turn that isn't clear, one frame, as tuned at 240 fps. Below it (Rates.streaks), a
    clear turn that bends the path by TURN_DEG_MIN or more is pinned where its two lines meet: twice the video's
    profile half-width (and at least the prior's pull on it), never under a 240 fps frame. A straighter one is
    placed along its path by the frame times, which a stock camera's unknown exposure moves by up to half a frame:
    one frame, as if not clear. timed_s (below the reference rate, for a turn that isn't pinned): the turn was
    placed at the wall sound's moment, and this is how far off that placement may be (SoundTiming.err_s plus how
    far the placement is from the sound's moment); it replaces the one frame."""
    rt = rt or rates(None)
    if rt.streaks and timed_s is not None:
        return float(timed_s)
    if not rt.streaks or not turn.clear or turn_deg(turn) < TURN_DEG_MIN:
        return dt
    return max(2.0 * turn.t_video_half, abs(turn.t0 - turn.t_video), 1.0 / REF_FPS)


# ---- the wall sound's own time error, from a clip's clear turns ------------------------------------------------

def inflation(m: int) -> float:
    """How much more than the largest of m errors covers a new one with chance TIMED_COVER, when the errors' sizes
    are exponential (a Laplace error: heavier tails than a Gaussian, which needs less, 1.29 against 1.47 at m = 8):
    the lambda that solves m! Gamma(lambda + 1) / Gamma(m + lambda + 1) = 1 - TIMED_COVER. Never below 1: from 19
    errors on, the largest alone covers 95% of a new one whatever the errors' distribution (a new one is the
    largest of 20 with chance 1 in 20)."""
    if m < 1:
        return math.inf
    target = math.log(1.0 - TIMED_COVER)

    def tail(lam: float) -> float:
        return math.lgamma(m + 1) + math.lgamma(lam + 1) - math.lgamma(m + lam + 1) - target

    lo, hi = 0.0, 64.0
    for _ in range(80):  # tail() falls as lambda grows: bisect its root
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if tail(mid) > 0 else (lo, mid)
    return max(1.0, 0.5 * (lo + hi))


def _loo(gaps: np.ndarray, ref: np.ndarray) -> np.ndarray:
    """Each reference turn's gap less the median of every other clear turn's gap (the offset without it): what the
    sound would have been off by, had that turn been weak."""
    return np.array([gaps[i] - float(np.median(np.delete(gaps, i))) for i in np.nonzero(ref)[0]])


def _claim_frames(gaps: np.ndarray, ref: np.ndarray, halfs: np.ndarray) -> float:
    """The time error claimed from a clip's clear turns (frames, before the floor and the cap): inflation(n) times
    the largest of the n reference turns' leave-one-out gaps, plus their own placement error (the larger of half
    the impact grid's step and their median profile half-width). gaps: every clear turn's gap (the offset is
    their median); ref: which of them are reference turns; halfs: profile half-widths, frames."""
    return (inflation(int(ref.sum())) * float(np.abs(_loo(gaps, ref)).max())
            + max(0.05, float(np.median(halfs[ref]))))


@dataclass(frozen=True)
class SoundTiming:
    """How well the wall sound's moment plus the clip's video-minus-sound offset places an impact the video can't
    pin, measured on the clip's own clear turns (module doc, step 6)."""

    placed: bool  # turns that aren't pinned are placed at the sound's moment (the clip has an offset)
    on: bool  # ... and err_s comes from the clear turns (else one frame, as before)
    err_s: float  # how far off that moment may be, s: never under a 240 fps frame nor over the clip's frame
    n: int  # reference turns: clear turns of pass 1, pinned in both passes
    inside: int | None  # the self-check: reference turns, each left out in turn, inside what the others claim
    text: str


def sound_timing(gaps: list[float], ref: list[bool], halfs_s: list[float], dt: float,
                 offset_used: bool) -> SoundTiming:
    """The clip's SoundTiming from its clear turns (pass 1): their gaps (video's turn minus the sound's moment,
    frames), which of them are reference turns (pinned in both passes: their video time is trusted), and their
    profile half-widths (s). Below the reference rate only: measure_clip never asks at 240 fps."""
    g, r, h = np.asarray(gaps, float), np.asarray(ref, bool), np.asarray(halfs_s, float) / dt
    n = int(r.sum())
    if not offset_used:
        return SoundTiming(False, False, dt, n, None, "off: no video-minus-sound offset, weak turns as fitted, "
                                                      "one frame")
    if n < MIN_TIMED:
        return SoundTiming(True, False, dt, n, None, f"off: {n} reference turns, {MIN_TIMED} needed; weak turns at "
                                                     f"the sound's moment, one frame")

    def clamp(frames: float) -> float:
        return min(dt, max(1.0 / REF_FPS, frames * dt))

    loo = _loo(g, r)
    inside = sum(bool(abs(e) * dt <= clamp(_claim_frames(np.delete(g, i), np.delete(r, i), np.delete(h, i))))
                 for e, i in zip(loo, np.nonzero(r)[0]))
    err = clamp(_claim_frames(g, r, h))
    allowed = int(math.floor((1.0 - TIMED_COVER) * n + 1e-9))
    check = f"{n} reference turns, leave-one-out {inside}/{n} inside"
    if inside < n - allowed:
        return SoundTiming(True, False, dt, n, inside, f"off: {check}, under {100 * TIMED_COVER:.0f}%; weak turns at "
                                                       f"the sound's moment, one frame")
    if err >= dt:
        return SoundTiming(True, False, dt, n, inside, f"off: {check}, but they claim a whole frame; weak turns at "
                                                       f"the sound's moment, one frame")
    return SoundTiming(True, True, err, n, inside, f"on: {check} {1000 * err:.1f} ms")


def to_metres(turn: Turn, view: WallView, geo: Any, dt: float, rt: Rates | None = None,
              timed_s: float | None = None) -> Found:
    m = map_ball(view.wm, turn.p0, geo)
    j = jacobian(view.wm.h, turn.p0)
    smax = float(np.linalg.svd(j, compute_uv=False)[0])
    px_err_m = smax * max(PX_FLOOR, turn.rms_px)
    motion_m = (max(float(np.linalg.norm(j @ turn.v_before)), float(np.linalg.norm(j @ turn.v_after)))
                * impact_unc_s(turn, dt, rt, timed_s))
    unc = px_err_m + motion_m
    f = Found(ok=True, turn=turn, px_err_m=px_err_m, motion_m=motion_m, clear=turn.clear)
    if not m["on_wall"]:
        f.ok, f.why = False, "found point off the front wall"
        return f
    if not math.isfinite(unc) or unc > MAX_UNC_M:
        f.ok, f.why = False, "found point too uncertain"
        return f
    f.wall_x_m, f.wall_y_m, f.miss_m = m["wall_x_m"], m["wall_y_m"], m["miss_m"]
    f.wall_unc_m = round(unc, 4)
    f.point = m["point"]
    return f


@dataclass
class HitJob:
    t_wall_s: float  # heard, audio clock
    t_made_s: float
    travel_s: float
    made_frame: int
    window: tuple[int, int]


def plan_jobs(t_walls: list[float | None], frames: Any, geo: Any) -> list[HitJob | None]:
    _, travel = travel_s(geo, None)  # the target as the wall point (fixes.travel_s: (d2 / c, d3 / c))
    jobs: list[HitJob | None] = []
    n = int(frames.t.size)
    win = rates(frames.fps).window
    for tw in t_walls:
        if tw is None or not math.isfinite(tw):
            jobs.append(None)
            continue
        made = float(tw) - travel
        i = frames.index_of(made)
        if i is None:
            jobs.append(None)
            continue
        jobs.append(HitJob(float(tw), made, travel, i, (max(0, i - win), min(n - 1, i + win))))
    return jobs


def _local_fps(t: np.ndarray, grey: np.ndarray, rt: Rates) -> float:
    """New pictures a second in one hit's window: one over the median frame gap, and, below the reference rate,
    less the frames that repeat the one before exactly (a camera that dropped its rate but kept the container's)."""
    d = np.diff(np.asarray(t, float))
    d = d[np.isfinite(d) & (d > 0)]
    if not d.size:
        return math.inf
    fps = 1.0 / float(np.median(d))
    if not rt.streaks or grey.shape[0] < 2:
        return fps
    same = sum(bool(np.array_equal(grey[i], grey[i - 1])) for i in range(1, grey.shape[0]))
    return fps * (grey.shape[0] - 1 - same) / (grey.shape[0] - 1)


def measure_clip(clip: Path, frames: Any, jobs: list[HitJob | None], view: WallView, geo: Any, *,
                 reader: Reader | None = None, keep_tiles: bool = False) -> tuple[list[Found | None], dict[str, Any]]:
    """Find the ball at the wall for each job of one clip (None jobs give None). Two passes (module doc, step 5)."""
    dt = 1.0 / float(frames.fps)
    rt = rates(frames.fps)
    max_step = IMAGE_SPEED_MPS * view.ball_px / BALL_M * dt
    windows = [j.window for j in jobs if j is not None]
    idx = [k for k, j in enumerate(jobs) if j is not None]
    stage: dict[int, dict[str, Any]] = {}
    report: dict[str, Any] = {"ball_px": round(view.ball_px, 2), "ball_px_basis": view.ball_basis,
                              "noise_grey": [], "noisy_frames": 0, "rates": rt.text()}
    results: list[Found | None] = [None] * len(jobs)
    if float(frames.fps) < MIN_FPS:  # never checked there: say so rather than guess
        why = f"frame rate too low: {float(frames.fps):.0f} fps, the detector needs {MIN_FPS:.0f} or more"
        results = [None if j is None else Found(ok=False, why=why) for j in jobs]
        windows = []
    if windows:
        reader = reader or read_windows
        roi = mask = None
        try:
            for w, fidx, grey in reader(clip, windows, int(frames.t.size)):
                k = idx[w]
                job = jobs[k]
                assert job is not None
                if grey.shape[0] < 2 * rt.min_side + 1:
                    results[k] = Found(ok=False, why="frames unreadable")
                    continue
                local = _local_fps(frames.t[fidx], grey, rt)
                if local < MIN_FPS:  # the camera dropped its rate here (Auto FPS): never checked there
                    results[k] = Found(ok=False, why=f"frame rate too low here: {local:.0f} fps around this hit, "
                                                     f"the detector needs {MIN_FPS:.0f} or more")
                    continue
                if roi is None:
                    roi, mask = _roi(view, (grey.shape[2], grey.shape[1]))
                x0, y0, x1, y1 = roi
                crop = grey[:, y0:y1, x0:x1]
                cands, info = candidates(crop, frames.t[fidx], mask, view.ball_px, (x0, y0), rt)
                report["noise_grey"].append(info["noise_grey"])
                report["noisy_frames"] += info["noisy_frames"]
                tracks = link(cands, view.ball_px, max_step, rt)
                turn, why = best_turn(tracks, job.t_made_s, dt, rt.search, view.ball_px, rt=rt)
                stage[k] = {"tracks": tracks, "turn1": turn, "why1": why}
                if keep_tiles:
                    stage[k]["store"] = _store(fidx, grey, turn.p0 if turn is not None else view.target_px,
                                               job.made_frame, view.ball_px, rt)
        except WallPointError as exc:
            for k in idx:
                if results[k] is None and k not in stage:
                    results[k] = Found(ok=False, why=f"frames unreadable: {exc}")
    # The clip's video-minus-sound offset from its clear turns.
    gaps = [(s["turn1"].t_video - jobs[k].t_made_s) / dt for k, s in stage.items()  # type: ignore[union-attr]
            if s["turn1"] is not None and s["turn1"].clear]
    offset, offset_basis = 0.0, f"none: {len(gaps)} clear turn(s), {MIN_CLEAR} needed"
    if len(gaps) >= MIN_CLEAR:
        med = float(np.median(gaps))
        mad = float(np.median(np.abs(np.array(gaps) - med)))
        if mad > 1.0:
            offset_basis = f"none: the clear turns disagree (spread {mad:.1f} frames)"
        elif abs(med) > rt.max_offset:
            offset_basis = f"none: the clear turns say {med:+.1f} frames, more than {_n(rt.max_offset)}"
        else:
            offset, offset_basis = med, f"median of {len(gaps)} clear turns"
    report.update(offset_frames=round(offset, 2), offset_ms=round(1000 * offset * dt, 2), offset_basis=offset_basis,
                  clear_turns=len(gaps), travel_ms=None)
    for k, s in stage.items():  # pass 2
        job = jobs[k]
        assert job is not None
        s["centre"] = job.t_made_s + offset * dt
        s["turn2"], s["why2"] = best_turn(s["tracks"], s["centre"], dt, rt.max_gap, view.ball_px,
                                          prior_s=rt.time_prior * dt, prior_centre=s["centre"], rt=rt)
    timing = None
    if rt.streaks:  # below the reference rate: how well the sound places a turn the video can't pin (step 6)
        clear1 = [s for s in stage.values() if s["turn1"] is not None and s["turn1"].clear]  # the gaps' order
        timing = sound_timing(gaps, [pinned(s["turn1"], rt) and s["turn2"] is not None and pinned(s["turn2"], rt)
                                     for s in clear1],
                              [s["turn1"].t_video_half for s in clear1], dt, offset_basis.startswith("median"))
        report.update(sound_timing=timing.text, sound_timing_ms=round(1000 * timing.err_s, 2) if timing.on else None)
    for k, s in stage.items():
        job = jobs[k]
        assert job is not None
        report["travel_ms"] = round(1000 * job.travel_s, 2)
        centre, turn, why = s["centre"], s["turn2"], s["why2"]
        too_far = f"turn more than {_n(rt.max_gap)} frames from the wall sound"
        if turn is None and s["turn1"] is not None and s["turn1"].clear:
            why = too_far
        timed_s = None
        if turn is not None and timing is not None and timing.placed and not pinned(turn, rt):
            at = place_at(turn, centre)  # the same points, the impact at the sound's moment
            if at is not None and at.rms_px <= max(1.0, MAX_RMS_BALLS * view.ball_px):
                turn = at
            timed_s = timing.err_s + abs(turn.t0 - centre)
        f = Found(ok=False, why=why) if turn is None else to_metres(turn, view, geo, dt, rt, timed_s)
        f.timed = timed_s is not None
        far = [x for x in (turn, s["turn1"]) if x is not None and x.clear
               and abs(x.t_video - centre) > (rt.max_gap - 0.05) * dt]
        if far:  # the video's clear turn is elsewhere: the point near the sound's moment isn't the impact
            f = Found(ok=False, why=too_far, turn=far[0])
        f.t_made_s, f.travel_ms, f.made_frame = job.t_made_s, round(1000 * job.travel_s, 2), job.made_frame
        t1 = s["turn1"]
        ref = turn or t1
        if ref is not None:
            f.impact_frame = frames.index_of(ref.t0)
            f.video_frame = frames.index_of(ref.t_video)
            f.clear = ref.clear
            if f.turn is None:
                f.turn = ref
        if f.point is not None:
            _, tr2 = travel_s(geo, f.point)
            f.travel_found_ms = round(1000 * tr2, 2)
            made2 = job.t_wall_s - tr2
        else:
            made2 = job.t_made_s
        if ref is not None and ref.clear:
            f.gap_frames = round((ref.t_video - made2) / dt, 2)
        if keep_tiles and "store" in s:
            f.tiles, f.tile_origin = _tiles(s["store"], f, view)
        results[k] = f
    return results, report


# ---- measure.build's hook ---------------------------------------------------------------------------------------

def _hand_wall(row: dict[str, Any]) -> bool:
    """A hand wall click is in force for this row (mapped, unmapped or off the wall): auto never touches it."""
    return row.get("src_wall_point") == HAND or any(str(r).startswith("wall point clicked")
                                                    for r in row.get("_reasons", []))


def add_wall_points(rows: list[dict[str, Any]], session: Any, take: Any, frames: Any, geo: Any,
                    sound: dict[str, Any] | None = None, *, reader: Reader | None = None) -> dict[str, Any]:
    """measure.build's hook, after the hand fixes: find each row's ball on the wall, in place. Returns the clip's
    summary entry. rows: one clip's rows from build.sound_rows (after fixes.apply_fixes)."""
    from measure.pilot import load_eye

    rep: dict[str, Any] = {"mode": AUTO, "hits": len(rows), "found": 0, "failed": 0, "hand": 0, "no_wall_time": 0,
                           "not_run": None, "why_failed": {}}
    todo = []
    for row in rows:
        if _hand_wall(row):
            rep["hand"] += 1
        elif row.get("t_wall_s") is None:
            rep["no_wall_time"] += 1
        else:
            todo.append(row)
    if frames is None:
        rep["not_run"] = "no video (sound only)"
        return rep
    note = map_note(session.raw)
    if note:
        rep["note"] = note
    try:
        eye = load_eye(session.folder)
    except Exception as exc:  # noqa: BLE001 - a broken pilot_eye.yaml: no mapping, never a failed build
        eye, wm = {}, None
        why = f"pilot_eye.yaml unreadable ({type(exc).__name__})"
    else:  # hand clicks only: autocal's PREDICTED map never reaches the hit table
        wm, why = wall_map(eye, spot_for(session.raw, take.clip.name, session.cam_spot))
    if wm is None:
        rep["not_run"] = why
        for row in todo:
            row["_reasons"].append(f"wall point auto not run: {why}")
        return rep
    view = wall_view(wm, geo, eye)
    rep["mapping"] = wm.basis
    rep["fps"] = round(float(frames.fps), 3)
    if not todo:
        return rep
    jobs = plan_jobs([float(r["t_wall_s"]) for r in todo], frames, geo)
    try:
        found, info = measure_clip(take.clip, frames, jobs, view, geo, reader=reader)
    except Exception as exc:  # noqa: BLE001 - this optional stage never stops a build
        why = f"frames unreadable: {type(exc).__name__}: {exc}"
        found, info = [Found(ok=False, why=why) for _ in todo], {}
    rep.update({k: info.get(k) for k in ("ball_px", "ball_px_basis", "travel_ms", "offset_frames", "offset_ms",
                                         "offset_basis", "clear_turns", "rates")})
    rep.update({k: info[k] for k in ("sound_timing", "sound_timing_ms") if k in info})  # below 240 fps only
    why_failed: Counter[str] = Counter()
    for row, job, f in zip(todo, jobs, found):
        if job is None or f is None:
            f = Found(ok=False, why="wall frame outside the video")
        if not f.ok:
            row["src_wall_point"] = "failed"
            row["_reasons"].append(f"wall point not found: {f.why}")
            rep["failed"] += 1
            why_failed[f.why.split(":")[0]] += 1
            continue
        row.update(wall_x_m=f.wall_x_m, wall_y_m=f.wall_y_m, wall_unc_m=f.wall_unc_m, miss_m=f.miss_m,
                   src_wall_point=AUTO)
        _solve_speed(row, f, geo, frames, sound)
        rep["found"] += 1
    rep["why_failed"] = dict(why_failed)
    return rep


def _solve_speed(row: dict[str, Any], f: Found, geo: Any, frames: Any, sound: dict[str, Any] | None) -> None:
    """The speed again with the found wall point, and the launch angles (as fixes.apply_one does for a click).
    The times keep their heard meaning: ball_numbers takes t_contact_s and t_wall_s as they are in the row."""
    from measure.build import ball_numbers
    from measure.fixes import BALL_COLUMNS, BALL_REASONS, _drop, _finite
    from measure.launch import LAUNCH_COLUMNS, LAUNCH_REASONS, NO_LAUNCH_TIME

    if not (_finite(row.get("t_contact_s")) and _finite(row.get("t_wall_s"))):
        row["_reasons"].append(NO_LAUNCH_TIME)
        return
    hits = (sound or {}).get("hits") or []
    tw = float(row["t_wall_s"])
    sound_hit = min(hits, key=lambda h: abs(float(h.get("t_wall_s") if h.get("t_wall_s") is not None else math.inf) - tw),
                    default=None)
    half = 0.5 / float(frames.fps) if frames is not None and frames.fps else 0.0
    c_unc = half if row.get("src_contact") == HAND else float((sound_hit or {}).get("t_racket_unc_ms") or 0.0) / 1000.0
    w_unc = half if row.get("src_wall_time") == HAND else float((sound_hit or {}).get("t_wall_unc_ms") or 0.0) / 1000.0
    reasons = row["_reasons"]
    for col in BALL_COLUMNS + LAUNCH_COLUMNS:
        row[col] = None
    _drop(reasons, *BALL_REASONS, "no ball speed", *LAUNCH_REASONS)
    ball, why = ball_numbers(geo, float(row["t_contact_s"]), c_unc, tw, w_unc, wall_xyz=f.point, wall_unc_m=f.wall_unc_m)
    row.update(ball)
    reasons += why


def summary_line(rep: dict[str, Any]) -> str:
    """The clip's part of measure.build's summary line."""
    note = " (session.yaml wall_map not used)" if rep.get("note") else ""
    if rep.get("not_run"):
        return f", wall points: not run ({rep['not_run']}){note}"
    return f", wall points auto {rep['found']}/{rep['hits']} (failed {rep['failed']}, hand {rep['hand']}){note}"


# ---- the eval ---------------------------------------------------------------------------------------------------

def _tile_side(ball_px: float) -> int:
    return int(max(48, round(14 * ball_px)))


def _store(fidx: np.ndarray, grey: np.ndarray, centre: Any, made_frame: int, ball_px: float,
           rt: Rates | None = None) -> dict[str, Any]:
    """Small crops kept for the contact sheet (twice a tile's side around the first look's point, the frames near
    the sound's moment), so the eval never holds whole frames for every hit."""
    rt = rt or rates(None)
    side = 2 * _tile_side(ball_px)
    h, w = grey.shape[1:]
    x0 = int(min(max(0, round(float(centre[0]) - side / 2)), max(0, w - side)))
    y0 = int(min(max(0, round(float(centre[1]) - side / 2)), max(0, h - side)))
    reach = int(rt.max_offset + rt.max_gap + 3)
    keep = np.abs(fidx - made_frame) <= reach
    return {"fidx": fidx[keep], "crops": grey[keep, y0:y0 + side, x0:x0 + side].copy(), "origin": (x0, y0),
            "made": made_frame, "side": _tile_side(ball_px)}


def _tiles(store: dict[str, Any], f: Found, view: WallView) -> tuple[dict[int, np.ndarray], tuple[int, int]]:
    """The impact frame and two either side, cut around the found point (or the first look's centre)."""
    side, (ox, oy), crops = store["side"], store["origin"], store["crops"]
    h, w = crops.shape[1:]
    if f.turn is not None:
        cx, cy = float(f.turn.p0[0]) - ox, float(f.turn.p0[1]) - oy
    else:
        cx, cy = w / 2, h / 2
    centre_i = f.impact_frame if f.impact_frame is not None else store["made"]
    x0 = int(min(max(0, round(cx - side / 2)), max(0, w - side)))
    y0 = int(min(max(0, round(cy - side / 2)), max(0, h - side)))
    out = {}
    for i in range(centre_i - 2, centre_i + 3):
        hit = np.nonzero(store["fidx"] == i)[0]
        if hit.size:
            out[i] = crops[hit[0], y0:y0 + side, x0:x0 + side].copy()
    return out, (ox + x0, oy + y0)


def _tile_row(hit_id: str, f: Found, hand_px: Any, scale: int, label: str) -> np.ndarray | None:
    import cv2

    if not f.tiles:
        return None
    x0, y0 = f.tile_origin or (0, 0)
    side = max(max(g.shape) for g in f.tiles.values())
    cells = []
    centre_i = f.impact_frame if f.impact_frame is not None else sorted(f.tiles)[len(f.tiles) // 2]
    for i in range(centre_i - 2, centre_i + 3):
        g = f.tiles.get(i)
        img = np.zeros((side, side), np.uint8) if g is None else g
        if img.shape != (side, side):
            pad = np.zeros((side, side), np.uint8)
            pad[:img.shape[0], :img.shape[1]] = img
            img = pad
        big = cv2.cvtColor(cv2.resize(img, (side * scale, side * scale), interpolation=cv2.INTER_NEAREST),
                           cv2.COLOR_GRAY2BGR)

        def at(p: Any) -> tuple[int, int]:
            return int(round((float(p[0]) - x0 + 0.5) * scale)), int(round((float(p[1]) - y0 + 0.5) * scale))

        if f.turn is not None:
            for c in f.turn.points:
                cv2.circle(big, at((c.x, c.y)), 1, ORANGE, -1)
            if i == centre_i:
                cv2.circle(big, at(f.turn.p0), scale * 8, ORANGE, 2)
        if hand_px is not None and i == centre_i:
            hx, hy = at(hand_px)
            cv2.drawMarker(big, (hx, hy), WHITE, cv2.MARKER_CROSS, scale * 6, 1)
        cv2.putText(big, f"{i - centre_i:+d}", (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, WHITE, 1, cv2.LINE_AA)
        cells.append(big)
    row = np.concatenate(cells, axis=1)
    band = np.zeros((22, row.shape[1], 3), np.uint8)
    cv2.putText(band, f"{hit_id}  {label}"[:110], (4, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.45, WHITE, 1, cv2.LINE_AA)
    return np.concatenate([band, row], axis=0)


def _write_sheets(rows_img: list[np.ndarray], folder: Path, stem: str, tag: str) -> list[Path]:
    import cv2

    paths = []
    for s in range(0, len(rows_img), SHEET_HITS):
        part = rows_img[s:s + SHEET_HITS]
        width = max(r.shape[1] for r in part)
        part = [np.pad(r, ((0, 4), (0, width - r.shape[1]), (0, 0))) for r in part]
        head = np.zeros((26, width, 3), np.uint8)
        cv2.putText(head, f"{tag}: orange = auto point and track, white cross = hand click", (4, 18),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, WHITE, 1, cv2.LINE_AA)
        path = folder / f"{stem}-{s // SHEET_HITS + 1:02d}.jpg"
        cv2.imwrite(str(path), np.concatenate([head, *part], axis=0), [cv2.IMWRITE_JPEG_QUALITY, 90])
        paths.append(path)
    return paths


def _pct(vals: list[float], q: float) -> float | None:
    return None if not vals else round(float(np.percentile(vals, q)), 1)


NO_READ = "data/processed/trials"  # the trials' folder: --why and --eval never read it


def _refuse_trials(p: Path) -> None:
    if f"/{NO_READ}/" in p.as_posix().lower() + "/":
        raise WallPointError(f"{p}: --why and --eval never read {NO_READ}")


def _session_paths(arg: str) -> tuple[Path, Path]:
    import os

    from coach.hits import PROCESSED_SESSIONS, RAW_SESSIONS

    p = Path(arg).expanduser()
    _refuse_trials(Path(os.path.abspath(p)))  # by its words first, so the trials folder is never even looked at
    if p.is_dir():
        raw = p.resolve()
        _refuse_trials(raw)
        processed = processed_dir_for(raw) or (PROCESSED_SESSIONS / raw.name)
        return raw, processed
    if "/" in arg or "\\" in arg:
        raise WallPointError(f"{arg}: no such session folder")
    return RAW_SESSIONS / arg, PROCESSED_SESSIONS / arg


def evaluate(session_arg: str, *, out: Path | None = None, only: list[str] | None = None, sheets: bool = True,
             reader: Reader | None = None, frame_clock_fn: Callable[[Any], Any] | None = None,
             wall_map_override: str | None = None) -> dict[str, Any]:
    """Run the detector on every hit of a built session and compare it with the hand checks. Writes only the
    contact sheets and eval.json in `out` (default data/processed/sessions/<name>/wall_point_eval); with
    sheets=False it writes nothing. wall_map_override: "autocal" lets a spot with no clicks use autocal's
    suggestion (PREDICTED, this report only); default clicks."""
    from coach.hits import read_parquet
    from measure.fixes import _geometry, match_rows
    from measure.pilot import load_eye, wall_mapping_check
    from measure.session import load_session

    raw_dir, processed = _session_paths(session_arg)
    table = processed / "hits.parquet"
    if not table.is_file():
        raise WallPointError(f"no hits.parquet in {processed}: run python -m measure.build {raw_dir} first")
    session = load_session(raw_dir)
    rows = read_parquet(table)
    try:
        eye = load_eye(session.folder)
    except Exception as exc:  # noqa: BLE001
        raise WallPointError(f"pilot_eye.yaml unreadable: {exc}") from exc
    summary_label = ""
    try:
        summary_label = str(json.loads((processed / "summary.json").read_text(encoding="utf-8")).get("label", ""))
    except (OSError, ValueError):
        pass
    mock = bool(session.raw.get("mock")) or summary_label.upper() == "MOCK"
    map_mode, map_basis = wall_map_mode(wall_map_override)
    records, _ = read_records(processed / FIXES_FILE)
    hand = [f for f in in_force(records) if f.get("wall")]
    out = out or processed / EVAL_DIR
    if sheets:
        _refuse_write(out, "--out: the contact sheets are")
        out.mkdir(parents=True, exist_ok=True)
    eye_frames = {str(k): v for k, v in (eye.get("wall_frames") or {}).items()}
    takes = {t.clip.name.lower(): t for t in session.takes}
    res: dict[str, Any] = {"session": session.name, "label": "MOCK" if mock else "auto wall points, not checked on court",
                           "settings": {"MAX_GAP_FRAMES": MAX_GAP_FRAMES, "FIT_FRAMES": FIT_FRAMES,
                                        "WINDOW_FRAMES": WINDOW_FRAMES, "MAX_UNC_M": MAX_UNC_M, "WRONG_M": WRONG_M,
                                        "note": "frame counts at 240 fps; each clip's own are in its rates"},
                           "wall_map": {"mode": map_mode, "basis": map_basis},
                           "clips": [], "hits": [], "cross": {}}
    cross = session.raw.get("cross") or {}
    for spot, clicks in (eye.get("wall_px") or {}).items():
        try:
            res["cross"][str(spot).upper()] = wall_mapping_check(clicks, float(cross["from_forehand_wall_m"]),
                                                                  float(cross["height_m"]), session.geo.hand)
        except Exception as exc:  # noqa: BLE001 - reported, not fatal
            res["cross"][str(spot).upper()] = {"error": str(exc) or "session.yaml has no cross"}
    by_clip: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        if r.get("t_wall_s") is not None and r.get("clip"):
            by_clip.setdefault(str(r["clip"]), []).append(r)
    wanted = None if not only else {Path(o).stem.lower() for o in only}
    started = time.monotonic()
    for clip_name, crow in sorted(by_clip.items()):
        if wanted is not None and Path(clip_name).stem.lower() not in wanted:
            continue
        take = takes.get(clip_name.lower())
        entry: dict[str, Any] = {"clip": clip_name, "hits": len(crow)}
        res["clips"].append(entry)
        if take is None:
            entry["problem"] = "not in the session's phone folder"
            continue
        try:
            fc = (frame_clock_fn or _default_clock)(take)
        except Exception as exc:  # noqa: BLE001
            entry["problem"] = f"frame times: {exc}"
            continue
        if fc is None:
            entry["problem"] = "sound only"
            continue
        spot = spot_for(session.raw, clip_name, session.cam_spot)
        wm, why, from_autocal = wall_map_for(session.folder, eye, spot, map_mode)
        entry["spot"] = spot
        entry["fps"] = round(float(fc.fps), 3)
        if wm is None:
            entry["problem"] = f"no wall mapping: {why}"
            continue
        entry["mapping"] = wm.basis
        entry["autocal_map"] = from_autocal
        geo = _geometry(session.geo, crow[0].get("block"), clip_name)
        view = wall_view(wm, geo, eye)
        crow.sort(key=lambda r: float(r["t_contact_s"]))
        jobs = plan_jobs([float(r["t_wall_s"]) for r in crow], fc, geo)
        t_clip = time.monotonic()
        try:
            found, info = measure_clip(take.clip, fc, jobs, view, geo, reader=reader, keep_tiles=sheets)
        except Exception as exc:  # noqa: BLE001 - one clip's failure is reported, the rest still run
            entry["problem"] = f"frames unreadable: {type(exc).__name__}: {exc}"
            continue
        entry.update(info, seconds=round(time.monotonic() - t_clip, 1), fps=round(float(fc.fps), 3))
        entry["noise_grey"] = None if not info["noise_grey"] else round(float(np.median([v for v in info["noise_grey"] if v is not None] or [0])), 2)
        pairs, _ = match_rows(crow, [f for f in hand if f["clip"].lower() == clip_name.lower()])
        hand_by_id = {id(r): f for r, f in pairs}
        for f in hand:  # a hit whose contact was fixed by hand moved its t_contact_s: match by hit id too
            for r in crow:
                if f["clip"].lower() == clip_name.lower() and f.get("hit_id") == r.get("hit_id"):
                    hand_by_id.setdefault(id(r), f)
        sheet_rows = []
        for r, job, f in zip(crow, jobs, found):
            f = f or Found(ok=False, why="wall frame outside the video")
            h = hand_by_id.get(id(r))
            hm = map_ball(wm, h["wall"]["ball_px"], geo) if h is not None else None
            item: dict[str, Any] = {
                "hit_id": r.get("hit_id"), "clip": clip_name, "found": f.ok, "why": f.why or None,
                "wall_x_m": f.wall_x_m, "wall_y_m": f.wall_y_m, "wall_unc_m": f.wall_unc_m, "miss_m": f.miss_m,
                "px": None if f.turn is None else [round(float(v), 2) for v in f.turn.p0],
                "clear_turn": f.clear, "timed_by_sound": f.timed, "t_wall_heard_s": r.get("t_wall_s"),
                "travel_ms": f.travel_ms,
                "travel_found_ms": f.travel_found_ms, "made_frame": f.made_frame, "impact_frame": f.impact_frame,
                "video_turn_frame": f.video_frame, "gap_frames": f.gap_frames,
                "table_src_wall_point": r.get("src_wall_point"),
            }
            if hm is not None and hm["on_wall"]:
                item["hand"] = {"wall_x_m": hm["wall_x_m"], "wall_y_m": hm["wall_y_m"], "px": h["wall"]["ball_px"],
                                "frame": h["wall"]["frame"]}
                if f.ok:
                    err = math.hypot(f.wall_x_m - hm["wall_x_m"], f.wall_y_m - hm["wall_y_m"])
                    item["hand_error_cm"] = round(100 * err, 1)
                    item["wrong"] = bool(err > WRONG_M)
                    item["outside_unc"] = bool(err > (f.wall_unc_m or 0.0))
            e = eye_frames.get(str(r.get("hit_id")))
            if e is not None and f.video_frame is not None:
                item["eye_frame"] = int(e)
                item["video_minus_eye_frames"] = int(f.video_frame) - int(e)
            res["hits"].append(item)
            if sheets:
                label = (f"auto {f.wall_x_m:.2f}, {f.wall_y_m:.2f} m +-{100 * f.wall_unc_m:.0f} cm" if f.ok
                         else f"FAILED: {f.why}") + (f", hand {item['hand_error_cm']} cm off" if "hand_error_cm" in item else "")
                img = _tile_row(str(r.get("hit_id")), f, None if h is None else h["wall"]["ball_px"], 2, label)
                if img is not None:
                    sheet_rows.append(img)
        if sheets and sheet_rows:
            entry["sheets"] = [str(p) for p in _write_sheets(sheet_rows, out, Path(clip_name).stem,
                                                             "MOCK" if mock else "auto wall points, not checked on court")]
    res["seconds"] = round(time.monotonic() - started, 1)
    res["totals"] = totals(res["hits"])
    if sheets:
        (out / "eval.json").write_text(json.dumps(res, indent=1, default=str) + "\n", encoding="utf-8")
        res["out"] = str(out)
    return res


def _default_clock(take: Any) -> Any:
    from measure.frames import frame_clock
    from sync.run import media_info

    return frame_clock(take.clip, take.sidecar, media_info(take.clip))


def totals(hits: list[dict[str, Any]]) -> dict[str, Any]:
    found = [h for h in hits if h["found"]]
    errs = [h["hand_error_cm"] for h in hits if "hand_error_cm" in h]
    gaps = [h["gap_frames"] for h in hits if h.get("gap_frames") is not None]
    eye = [h["video_minus_eye_frames"] for h in hits if "video_minus_eye_frames" in h]
    return {
        "hits": len(hits), "found": len(found), "failed": len(hits) - len(found),
        "why_failed": Counter(str(h["why"]).split(":")[0] for h in hits if not h["found"]).most_common(),
        "hand_clicked": sum("hand" in h for h in hits), "compared": len(errs),
        "hand_clicked_but_failed": sum("hand" in h and not h["found"] for h in hits),
        "wrong": sum(bool(h.get("wrong")) for h in hits), "outside_unc": sum(bool(h.get("outside_unc")) for h in hits),
        "error_cm_median": _pct(errs, 50), "error_cm_p90": _pct(errs, 90),
        "wall_unc_cm_median": _pct([100 * h["wall_unc_m"] for h in found], 50),
        "clear_turns": len(gaps), "gap_frames_median": _pct(gaps, 50),
        "gap_within_1_frame": sum(abs(g) <= 1 for g in gaps),
        "eye_compared": len(eye), "eye_within_1_frame": sum(abs(e) <= 1 for e in eye),
    }


def format_eval(res: dict[str, Any]) -> str:
    t = res["totals"]
    lines = [f"Wall points from video, session {res['session']} [{res['label']}]",
             f"{t['hits']} hits with a wall time: {t['found']} found, {t['failed']} failed"
             + (f" ({', '.join(f'{k} {n}' for k, n in t['why_failed'])})" if t["why_failed"] else "")]
    if t["compared"]:
        lines.append(f"Against {t['compared']} hand clicks (fixes.jsonl): error median {t['error_cm_median']} cm, "
                     f"90th percentile {t['error_cm_p90']} cm; wrong (> {100 * WRONG_M:.0f} cm) {t['wrong']}; "
                     f"outside the auto point's own wall_unc_m {t['outside_unc']}")
    else:
        lines.append("No hand clicks to compare with (click some on /ghost/fix, then run this again).")
    if t["hand_clicked_but_failed"]:
        lines.append(f"Hand-clicked hits the detector failed on: {t['hand_clicked_but_failed']}")
    if t["wall_unc_cm_median"] is not None:
        lines.append(f"wall_unc_m of the found points: median {t['wall_unc_cm_median']} cm")
    for spot, c in sorted(res["cross"].items()):
        lines.append(f"Taped cross, spot {spot}: " + (f"the wall mapping puts it {c['error_cm']} cm off (hand-clicked points; "
                                                      f"not in wall_unc_m)" if "error_cm" in c else f"not checked ({c.get('error')})"))
    if t["clear_turns"]:
        lines.append(f"Video's turn minus the wall sound's moment, over {t['clear_turns']} clear turns: median "
                     f"{t['gap_frames_median']} frames, {t['gap_within_1_frame']} within one frame (auto, not checked)")
    if t["eye_compared"]:
        lines.append(f"Video's turn against the frames read by eye (pilot_eye.yaml wall_frames): "
                     f"{t['eye_within_1_frame']} of {t['eye_compared']} within one frame")
    lines.append("Timing used, per clip (t_wall_s is the heard time; the ball was at the wall the travel earlier):")
    for c in res["clips"]:
        if c.get("problem"):
            lines.append(f"  {c['clip']}: {c['hits']} hits, not run: {c['problem']}")
            continue
        lines.append(f"  {c['clip']} (spot {c.get('spot')}, {c.get('fps')} fps): {c['hits']} hits, wall sound travel "
                     f"{c.get('travel_ms')} ms, video minus sound {c.get('offset_frames')} frames "
                     f"({c.get('offset_basis')}), ball {c.get('ball_px')} px ({c.get('ball_px_basis')}), "
                     f"noise {c.get('noise_grey')} grey, {c.get('seconds')} s")
        if c.get("sound_timing"):
            lines.append(f"    weak turns timed by sound: {c['sound_timing']}")
    if res.get("out"):
        lines.append(f"Contact sheets and eval.json: {res['out']}")
    lines.append(f"Took {res['seconds']} s. Nothing in hits.parquet, summary.json or fixes.jsonl was changed.")
    return "\n".join(lines)


# ---- why: the session-level diagnosis ----------------------------------------------------------------------------

WHY_DIR = "wall_point_why"
NO_WRITE = ("data/raw", "data/processed/trials")


def _clip_facts(take: Any, fc: Any) -> dict[str, Any]:
    """What the detector depends on in one clip: sidecar, frame rate, frame times, the reader's frame count, size."""
    import cv2

    facts: dict[str, Any] = {"sidecar": take.sidecar is not None}
    cap = cv2.VideoCapture(str(take.clip))
    auto = getattr(cv2, "CAP_PROP_ORIENTATION_AUTO", None)
    if auto is not None:
        cap.set(auto, 1)
    try:
        if cap.isOpened():
            facts.update(video_frames=int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0),
                         size=[int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0),
                               int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)])
    finally:
        cap.release()
    if fc is None:
        return facts
    d = np.diff(np.asarray(fc.t, float))
    med = float(np.median(d)) if d.size else 0.0
    facts.update(fps=round(float(fc.fps), 3), frames_source=fc.source, frame_times=int(fc.t.size),
                 gap_ms_median=round(1000 * med, 3), irregular_gaps=int((np.abs(d - med) > 0.25 * med).sum()),
                 longest_gap_ms=round(1000 * float(d.max()), 2) if d.size else None)
    n = facts.get("video_frames") or 0
    if n and abs(n - int(fc.t.size)) > 1:
        facts["problem"] = (f"the video has {n} frames but {int(fc.t.size)} frame times: the frame reader refuses "
                            "the clip (frames unreadable)")
    return facts


def _spot_facts(folder: Path, eye: dict[str, Any], spot: str | None, map_mode: str) -> dict[str, Any]:
    clicks, why = wall_map(eye, spot)
    auto, auto_why = autocal_wall_map(folder, spot) if spot is not None else (None, "no spot")
    used, used_why, from_autocal = wall_map_for(folder, eye, spot, map_mode)
    return {"clicks": clicks.basis if clicks is not None else None, "clicks_why": why or None,
            "autocal": auto.basis if auto is not None else None, "autocal_why": auto_why or None,
            "autocal_file": None if spot is None else str(autocal_file(folder, spot)),
            "used": None if used is None else (AUTOCAL_MAP if from_autocal else CLICKS),
            "used_basis": None if used is None else used.basis, "why_none": used_why or None}


def _flag_key(flag: str) -> str:
    """A wall flag's countable words: "wall point not found: no turn ..." keeps its why, without further detail."""
    parts = [p.strip() for p in flag.split(":")]
    return ": ".join(parts[:2]) if parts[0] in ("wall point not found", "wall point auto not run") else parts[0]


def _table_facts(rows: list[dict[str, Any]]) -> dict[str, Any]:
    flags: Counter[str] = Counter()
    for r in rows:
        for f in str(r.get("flags") or "").split("; "):
            if f.startswith("wall point"):
                flags[_flag_key(f)] += 1
    return {"hits": len(rows), "with_wall_time": sum(r.get("t_wall_s") is not None for r in rows),
            "src_wall_point": dict(Counter(str(r.get("src_wall_point")) for r in rows)),
            "wall_flags": flags.most_common()}


def _likely(res: dict[str, Any]) -> list[str]:
    """The plain-words reasons, most basic first: each one alone stops every wall point it covers."""
    out = []
    wp_mode = res["wall_points"]
    if wp_mode["mode"] != AUTO:
        out.append(f"wall_points is {wp_mode['mode']} ({wp_mode['basis']}): measure.build never looked for a wall "
                   "point, so every hit says 'wall point not measured yet'. Turn it on with wall_points: auto in "
                   "session.yaml, or measure.build --wall-points auto.")
    for spot, f in sorted(res["spots"].items(), key=lambda kv: str(kv[0])):
        if spot is None:
            out.append("The clips' phone spot isn't known (session.yaml phone.spot or pilot.recordings), so no wall "
                       "map can be chosen.")
        elif f["used"] is None:
            out.append(f"No wall map for spot {spot}: {f['why_none']}. Click the wall points into pilot_eye.yaml "
                       f"wall_px {spot} (the build uses hand clicks only; --wall-map autocal can try autocal's "
                       "suggestion here and in --eval, PREDICTED).")
        elif f["used"] == AUTOCAL_MAP:
            out.append(f"Spot {spot} uses autocal's court-line wall map here (PREDICTED, not hand clicks): the build "
                       "would not, it uses hand clicks only.")
    for c in res["clips"]:
        if c.get("problem"):
            out.append(f"{c['clip']}: {c['problem']}.")
        elif c.get("fps") and c["fps"] < MIN_FPS:
            out.append(f"{c['clip']} is at {c['fps']:.0f} fps: below {MIN_FPS:.0f}, the detector is not run.")
        if c.get("irregular_gaps"):
            out.append(f"{c['clip']}: {c['irregular_gaps']} frame gaps differ from the usual {c['gap_ms_median']} ms "
                       f"by more than a quarter (longest {c['longest_gap_ms']} ms): a variable frame rate or dropped "
                       "frames.")
    det = res.get("detector")
    if det and det.get("hits"):
        main = [(k, n) for k, n in det["reasons"] if k != "found"]
        out.append(f"Run now with this code, the detector finds {det['found']} of {det['hits']} hits with a wall "
                   "time" + (f"; the main reason it fails: {main[0][0]} ({main[0][1]} hits)." if main else "."))
    elif res.get("table") is None:
        out.append("No hits.parquet yet: build the session (python -m measure.build), then run this again to count "
                   "the hits per reason.")
    return out


def why(session_arg: str, *, wall_map_override: str | None = None, detect: bool = True, reader: Reader | None = None,
        frame_clock_fn: Callable[[Any], Any] | None = None) -> dict[str, Any]:
    """Why a session has (or hasn't) its wall points: the settings, each spot's wall map, each clip's frame rate and
    frame times, the built table's wall flags, and (detect) the detector run now on every hit with a wall time, its
    hits counted per reason. Reads only; writes nothing."""
    from coach.hits import read_parquet
    from measure.pilot import load_eye
    from measure.session import load_session

    raw_dir, processed = _session_paths(session_arg)
    session = load_session(raw_dir)
    res: dict[str, Any] = {"session": session.name, "folder": str(raw_dir),
                           "label": "diagnosis only: nothing in the session or its table was changed"}
    try:
        res["wall_points"] = dict(zip(("mode", "basis"), mode_for(session.raw)))
    except WallPointError as exc:
        res["wall_points"] = {"mode": "refused", "basis": str(exc)}
    map_mode, map_basis = wall_map_mode(wall_map_override)
    res["wall_map"] = {"mode": map_mode, "basis": map_basis}
    if map_note(session.raw):
        res["wall_map"]["note"] = MAP_NOTE
    try:
        eye = load_eye(session.folder)
    except Exception as exc:  # noqa: BLE001 - reported, not fatal
        eye = {}
        res["eye_problem"] = f"pilot_eye.yaml unreadable: {exc}"
    clocks: dict[str, Any] = {}

    def clock(take: Any) -> Any:
        if take.clip.name not in clocks:
            clocks[take.clip.name] = (frame_clock_fn or _default_clock)(take)
        return clocks[take.clip.name]

    res["clips"], res["spots"] = [], {}
    for take in session.takes:
        spot = spot_for(session.raw, take.clip.name, session.cam_spot)
        c: dict[str, Any] = {"clip": take.clip.name, "spot": spot}
        try:
            fc = clock(take)
        except Exception as exc:  # noqa: BLE001 - reported per clip
            fc, c["problem"] = None, f"frame times: {exc}"
        if fc is None and "problem" not in c:
            c["problem"] = "sound only"
        c.update(_clip_facts(take, fc))
        c["rates"] = None if fc is None else rates(fc.fps).text()
        if spot not in res["spots"]:
            res["spots"][spot] = _spot_facts(session.folder, eye, spot, map_mode)
        res["clips"].append(c)
    table = processed / "hits.parquet"
    res["table"] = _table_facts(read_parquet(table)) if table.is_file() else None
    try:
        built = json.loads((processed / "summary.json").read_text(encoding="utf-8"))
        res["built"] = {"wall_points": built.get("wall_points"),
                        "clips": {r.get("clip"): r.get("wall_points") for r in built.get("recordings") or []}}
    except (OSError, ValueError):
        res["built"] = None
    if detect and res["table"] is not None:
        ev = evaluate(str(raw_dir), sheets=False, reader=reader, frame_clock_fn=clock, wall_map_override=map_mode)
        reasons: Counter[str] = Counter()
        for h in ev["hits"]:
            reasons["found" if h["found"] else str(h["why"]).split(":")[0]] += 1
        for c in ev["clips"]:
            if c.get("problem"):
                reasons[str(c["problem"]).split(":")[0]] += int(c["hits"])
        res["detector"] = {"hits": sum(reasons.values()), "found": reasons.get("found", 0),
                           "reasons": reasons.most_common(),
                           "clips": [{k: c.get(k) for k in ("clip", "spot", "hits", "fps", "rates", "problem",
                                                             "mapping", "offset_basis", "sound_timing", "ball_px",
                                                             "noise_grey")}
                                     for c in ev["clips"]],
                           "label": ev["label"]}
    res["likely"] = _likely(res)
    return res


def format_why(res: dict[str, Any]) -> str:
    wp_mode, wm = res["wall_points"], res["wall_map"]
    lines = [f"Why the wall points are (or aren't) there, session {res['session']} [{res['label']}]",
             f"wall_points: {wp_mode['mode']} ({wp_mode['basis']})",
             f"wall_map: {wm['mode']} ({wm['basis']})"]
    if wm.get("note"):
        lines.append(f"  {wm['note']}")
    if res.get("eye_problem"):
        lines.append(res["eye_problem"])
    for spot, f in sorted(res["spots"].items(), key=lambda kv: str(kv[0])):
        lines.append(f"Spot {spot}: wall map "
                     + (f"from {f['used_basis']}" if f["used"] else f"none ({f['why_none']})"))
        if f["used"] != AUTOCAL_MAP:
            lines.append(f"  autocal suggestion: {f['autocal'] or f['autocal_why']}")
    lines.append("Clips:")
    for c in res["clips"]:
        size = "x".join(str(v) for v in c["size"]) if c.get("size") else "size unknown"
        side = "GhostCapture sidecar" if c["sidecar"] else "no GhostCapture sidecar"
        text = f"  {c['clip']}: spot {c['spot']}, {side}, {size}"
        if c.get("fps"):
            text += (f", {c['fps']} fps ({c['frames_source']}), {c['frame_times']} frame times, "
                     f"{c.get('video_frames')} video frames, {c['irregular_gaps']} irregular gaps")
        lines.append(text)
        if c.get("rates"):
            lines.append(f"    detector settings: {c['rates']}")
        if c.get("problem"):
            lines.append(f"    problem: {c['problem']}")
    t = res["table"]
    if t is None:
        lines.append("hits.parquet: not built yet")
    else:
        lines.append(f"hits.parquet: {t['hits']} hits, {t['with_wall_time']} with a wall time; src_wall_point "
                     + ", ".join(f"{k} {n}" for k, n in sorted(t["src_wall_point"].items())))
        for k, n in t["wall_flags"]:
            lines.append(f"  flag '{k}': {n}")
    if res.get("built"):
        lines.append(f"summary.json (the last build): wall_points {res['built'].get('wall_points')}")
    det = res.get("detector")
    if det:
        lines.append(f"The detector run now on the {det['hits']} hits with a wall time [{det['label']}]:")
        for k, n in det["reasons"]:
            lines.append(f"  {k}: {n}")
        for c in det["clips"]:
            if not c.get("problem"):
                lines.append(f"  {c['clip']}: offset {c.get('offset_basis')}, ball {c.get('ball_px')} px, noise "
                             f"{c.get('noise_grey')} grey")
                if c.get("sound_timing"):
                    lines.append(f"    weak turns timed by sound: {c['sound_timing']}")
    lines.append("Most likely, in order:")
    lines += [f"  {k}. {s}" for k, s in enumerate(res["likely"], 1)] or ["  nothing found wrong"]
    if res.get("out"):
        lines.append(f"Report: {res['out']}")
    lines.append("Nothing in the session, hits.parquet, summary.json or fixes.jsonl was changed.")
    return "\n".join(lines)


def _refuse_write(path: Path, what: str) -> None:
    posix = Path(path).expanduser().resolve().as_posix().lower() + "/"
    if any(f"/{bad}/" in posix for bad in NO_WRITE):
        raise WallPointError(f"{what} never written under {' or '.join(NO_WRITE)}")


def write_why(res: dict[str, Any], out: str, processed: Path) -> Path:
    """The report as JSON at out (or, given "", a new file under data/processed/sessions/<name>/wall_point_why/).
    Never overwrites, and never writes under data/raw or data/processed/trials."""
    from datetime import datetime, timezone

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    path = Path(out).expanduser() if out else processed / WHY_DIR / f"why-{stamp}.json"
    _refuse_write(path, "--out: the report is")
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with path.open("x", encoding="utf-8") as fh:
            fh.write(json.dumps(res, indent=1, default=str) + "\n")
    except FileExistsError as exc:
        raise WallPointError(f"{path} exists: the report never overwrites a file") from exc
    return path


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m measure.wall_point", description=__doc__.split("\n\n")[0])
    what = ap.add_mutually_exclusive_group(required=True)
    what.add_argument("--eval", metavar="SESSION",
                      help="a session folder (data/raw/sessions/<name>) or its name; needs its hits.parquet")
    what.add_argument("--why", metavar="SESSION",
                      help="say in plain words why a session's hits have no wall point, and count them per reason")
    ap.add_argument("--only", nargs="+", metavar="CLIP", help="--eval: only these clips")
    ap.add_argument("--out", nargs="?", const="",
                    help="--eval: where the contact sheets go (default data/processed/sessions/<name>/"
                         "wall_point_eval). --why: write the report as JSON here (no path: a new file in "
                         "data/processed/sessions/<name>/wall_point_why/); without --out --why writes nothing")
    ap.add_argument("--no-sheets", action="store_true", help="--eval: print only; write no contact sheets")
    ap.add_argument("--no-detect", action="store_true", help="--why: don't run the detector, only read")
    ap.add_argument("--wall-map", choices=MAP_MODES,
                    help="--why and --eval only (never measure.build): autocal lets a spot with no clicks use "
                         "autocal's suggested wall map (PREDICTED, report only)")
    args = ap.parse_args(argv)
    try:
        if args.why:
            res = why(args.why, wall_map_override=args.wall_map, detect=not args.no_detect)
            print(format_why(res))  # before writing: a refused --out never loses the report
            if args.out is not None:
                print(f"written: {write_why(res, args.out, _session_paths(args.why)[1])}")
            return 0
        res = evaluate(args.eval, out=Path(args.out) if args.out else None, only=args.only, sheets=not args.no_sheets,
                       wall_map_override=args.wall_map)
    except (WallPointError, ValueError, OSError) as exc:
        print(f"measure.wall_point: {exc}", file=sys.stderr)
        return 2
    print(format_eval(res))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
