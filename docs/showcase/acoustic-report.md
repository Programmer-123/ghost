# Timing from sound: first report

Written by `scripts/acoustic_report.py` from the 14 Nov 2026 hackathon audio. Source of the main file: `IMG_5341.MOV` at 48000 Hz.

## What was built

`services/acoustic/` finds impact sounds in the phone's audio and turns a racket sound plus a front-wall sound into a flight time and a ball speed.

- `onsets()`: the detector from the earlier analysis (1.5 to 7.5 kHz band, 0.5 ms steps, next 3 ms against the 20 ms before, peaks above 9 dB at least 30 ms apart), plus a fine-timing step: an AIC change-point pick on a causal 1 kHz high-pass, with the disagreement against a sustained threshold crossing as the uncertainty.
- `label_events()`: racket, wall, floor (a guess), clap or unknown, from the gap pattern; watch impacts override it when they are supplied. A racket with no wall sound gets a second, targeted search at a lower threshold.
- `flight_time()` and `estimate_flight()`: flight = gap - (d3 - d2) / c, with a Monte Carlo uncertainty over timing, tape-measure error, wall point and temperature. `ball_speed()` uses the exact solution of drag-only flight with ball.py's drag constant. `solve_launch()` adds gravity and solves launch speed, elevation and direction from a contact point, a wall point and a flight time.
- `python -m acoustic.run <clip or wav> --geometry session.yaml` prints the table and writes JSON. It decodes a .mov at its own sample rate with ffmpeg.
- Slowed-down renders are refused (`acoustic/slowed.py`).

## Detector accuracy on synthetic audio (MOCK data, see the tests)

Synthetic hits with a 0.3 ms attack, a reverberant tail and background noise: every onset is recovered within 0.2 ms at 48 kHz and at 16 kHz (the test allows 0.5 ms).

## IMG_5341: what counts as a hit

Every sound the labelling called a racket hit was checked on the video (2 Dec 2026). 47 are drives: a full swing that hits the ball, about every 7 s from 11 s to 376 s (the list is in `services/acoustic/clip_truth.py`). Each one is fed the same way: a tap that sends the ball to the front wall, the ball on the front wall, its floor bounce, then the drive (aryan's description, and their marks on the first minute). An earlier list of 19 loud hits held only some of these drives, and its 166.9 s is the floor bounce before the drive at 167.3 s.

Labelled with `feed: tap` and the same ASSUMED positions as the speeds below (racket-to-wall window 72 to 319 ms):

- 54 racket sounds are kept as hits. 47 of the 47 drives are among them, and 47 of those carry no flag.
- 7 hits with no flag are not drives (124.6, 178.2, 238.6, 243.3, 309.6, 372.0, 554.3 s). On the video they are the ball being picked up or bounced by hand, and the camera being handled at the end. Each has a second sound like a wall sound, so the sound can't tell them from a drive; the watch can (the arm isn't swinging), and so can the video.
- 26 sounds that sound like a hit are not hits, because nothing fed them: no wall sound came after them, and there was no feed or no bounce before them. In aryan's marks on the first minute these are the ball flicked off a wall to pick it up, the clap that starts the clip and an ankle click. Every one that the old labelling kept as a hit with no flag was checked on the video, and none is a drive.
- No hit is left flagged for a person or the watch.
- 59 sounds are feeds, left out of the hits and logged with the numbers behind each one. None of them is a drive. For 47 of the 47 drives all three sounds of the feed are found: the tap is the feed, and the fed ball's front wall and floor sounds are labelled wall and floor. All 10 floor bounces just before a drive that were checked on the video are labelled as the fed ball's bounce.

## IMG_5341: the second sound

- Racket-wall pairs found in the whole file: 25. Median gap 121.9 ms, middle half 105 to 154 ms.
- Of the 47 drives, 19 have a second sound. Median gap 121.2 ms (the earlier analysis: 122 ms).
- Timing uncertainty, median over those drives: racket 0.50 ms, second sound 10.00 ms (90th percentile 16.2 ms).
- The volume dip is real and common: 14 of the 25 pairs have a drop of 15 dB or more within 30 ms of the second onset (median depth 21 dB). Where the dip sits between two candidate onsets, the code widens that hit's uncertainty to cover both. That is why the second sound's uncertainty is about 10 ms on the drives, and with that much timing error the 5% speed target (claim C2) is out of reach on audio like this. You can see the dip in most panels below. If it is the device's automatic gain, GhostCapture's raw sound should remove it; the pilot's recording 6 tests that, and C2 depends on it.

![ten hits](img/acoustic-ten-hits.png)

![gaps](img/acoustic-gaps.png)

### Speeds with ASSUMED geometry (not measured)

Nobody measured where the phone and the player were on 14 Nov. With the plan's example positions (phone at the back wall centre, 1.3 m high; contact 5.0 m from the front wall, 1.0 m from the right wall; ball to the service-line target), the drives with a second sound come out at a median of 180 km/h, range 119 to 299 km/h. The middle of that range is plausible for a hard drive. The top of it (from the shortest gaps, near 78 ms) is not, so on those hits either the player stood closer to the front wall than assumed or the second sound is something else. This proves nothing either way: with assumed positions each speed is uncertain by about 16%, and settling it is the pilot's job.

## Does the video show the ball at the wall? (the 15-minute check)

The original `IMG_5341.MOV` is on this Mac (read only, nothing changed). It was filmed on an iPad at 60 fps from low down, looking along a side wall. **The front wall is not in the frame**, so the second sound cannot be checked against the ball reaching the wall from this video. That question stays for Thursday's pilot (recording 3: soft, medium, hard).

What the video does show: at three drives (121.5 s, 203.8 s, 292.1 s) the frame before the racket sound shows the ball on the strings and the frame nearest the racket sound shows the racket past the ball. So the racket onset falls on contact, to within one 60 fps frame (16.7 ms), on all three.

![contact](img/acoustic-contact-292.jpg)

Frames 17504 to 17509 of IMG_5341.MOV; the racket sound at 292.073 s is nearest the fourth frame.

## Slowed-down audio is refused

The check compares, in the 8 ms after each strong impact, the 5 to 7.5 kHz band with the 1 to 3 kHz band. Real-time impacts are broadband; a 4x stretched render has almost nothing above 5 kHz.

| File | Length, s | Impacts | High/mid, dB | Verdict |
|---|---|---|---|---|
| IMG_2108 | 273 | 214 | -17.0 | used |
| IMG_2109 | 297 | 114 | -48.3 | refused |
| IMG_2110 | 4 | 5 | -20.9 | used |
| IMG_2111 | 182 | 155 | -37.3 | refused |
| IMG_2112 | 12 | 6 | -33.5 | refused |
| IMG_2113 | 187 | 80 | -42.1 | refused |
| IMG_2114 | 5 | 5 | -36.5 | refused |
| IMG_2115 | 1551 | 558 | -50.8 | refused |
| IMG_2116 | 1375 | 665 | -48.6 | refused |
| IMG_5339 | 164 | 47 | -13.6 | used |
| IMG_5340 | 72 | 27 | -11.0 | used |
| IMG_5341 | 555 | 221 | -10.6 | used |
| IMG_5342 | 556 | 241 | -13.1 | used |

![slowed check](img/acoustic-slowed-check.png)

The plan said IMG_2115 and IMG_2116 have nothing above about 5 kHz. Over the whole file that is not quite true: they hold background sound up there. In the impacts themselves it is true (about -50 dB), which is why the check looks at impacts only. IMG_2109, IMG_2111 and IMG_2113 were exported at the same time as 2115 and 2116 and are refused too. The short clips IMG_2112 and IMG_2114 sit near the threshold with only 5 or 6 impacts each and are refused: better refused than trusted.

## Confirmed, and still needs the court

Confirmed on old audio:
- All 47 drives on IMG_5341's video are found as hits, and no drive is ever labelled a feed.
- The racket sound is a sharp, timeable step. On synthetic hits the detector is within 0.2 ms; on real hits the racket uncertainty is under 1 ms at the median.
- A second sound follows 19 of the 47 drives at a gap that fits a front-wall impact. On the other 28 no second sound was found, even with the lower-threshold search, so on audio like this most drives get no speed from sound.
- The racket sound falls on the contact frame in the three hits checked on video.
- Slowed renders are detectable and refused.

Still needs the court (Thu 3 Dec pilot):
- That the second sound is the front wall: the gap must shrink as the hit gets harder (recording 3), and the ball must be at the wall in the frame nearest the second sound.
- Real distances from a tape measure, so speeds can be MEASURED rather than ASSUMED.
- Whether GhostCapture's raw sound removes the dip before the second sound and sharpens its onset.
