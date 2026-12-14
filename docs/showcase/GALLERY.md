# Ghost in pictures

Real screens from the web app and real footage from a squash court, labelled the way the app labels them. Orange is what the player did. Cyan is the ghost, or the fix. Each picture says how it was measured and what it does not show. Where it stands overall is in the [README](../../README.md).

## The ghost

![The ghost screen: the swing as played in orange, and the translucent cyan ghost making the coach's fix beside it](img/ghost-overlay.jpg)

The ghost screen in the web app, on the saved demo swing from the hackathon: an over-rotation acted on purpose and filmed on an iPhone. Orange is the swing as played. Cyan is the same swing with one fix applied.

![The ghost from a three-quarter view: the swing as played in orange, the cyan ghost beside it, and the coach's call](img/gallery/app-ghost-three-quarter.jpg)

The same saved swing from a three-quarter view, with the coach's call beside it.

![The court view: two ball paths, orange for the swing as played and cyan for the ghost, each labelled PREDICTED](img/gallery/app-court-predicted.jpg)

Where the ball goes. Both paths are PREDICTED from the estimated racket speed: there is no real ball in this demo.

![The evidence page: the MEASURED, PREDICTED and MOCK key above the six claims, each reading NOT MEASURED YET](img/gallery/app-evidence.jpg)

The evidence page, where scripts write each claim's score. Every claim still reads NOT MEASURED YET, because the blind trials have not been played.

## On court, Fri 11 Dec 2026

![A normal forehand at ball contact, filmed side-on, with the body skeleton drawn in cyan](img/gallery/contact-normal.jpg)

![A forehand with a wrist roll played on purpose, at ball contact, with the body skeleton drawn in orange](img/gallery/contact-wrist-roll.jpg)

A practice session filmed side-on by an iPad: a block of normal forehands, then a block with a tennis-style wrist roll played on purpose, then normal forehands again. The skeleton comes from the pose code. The peak wrist acceleration in each label comes from the watch and is MEASURED. This was not a blind trial: the player knew which block was which.

![The same swing at ball contact, seen by the iPhone behind the player and by the iPad side-on](img/gallery/rig-cameras.jpg)

The rig: an iPhone behind the player, an iPad side-on, and an Apple Watch on the racket wrist. Code puts all three on one clock by matching the watch's impact spikes to the racket sounds in each video. The residuals for every clip are in the [watch report](watch-fault-check.md).

## What the watch saw

![Peak wrist acceleration for every swing in the three blocks, with the threshold line between them](img/gallery/watch-peak-by-batch.png)

![Wrist acceleration around each impact for every swing, one column per block](img/gallery/watch-traces.png)

Peak wrist acceleration in the moment before each impact separated the wrist-roll block from both normal blocks. The line was set after looking at the first two blocks, so only the third block tests it. It is an acceleration from the accelerometer alone, not a roll angle: the watch recorded no gyroscope that day. The numbers and the limits are in the [watch report](watch-fault-check.md), which a script writes along with its entry in [results.json](results.json).

## The coach saying no

![A recorded Claude coach turn on the 11 Dec hits, replayed in the app: Claude gives no fix and explains why](img/gallery/coach-declines-11dec.jpg)

A real Claude coach turn on that session's hits, replayed in the app and labelled NOT A BLIND TRIAL. The camera never found where the ball hit the front wall, so no fix could be tested against a measured miss. Claude said so instead of guessing: it logged no prediction and gave no cue. The panel also shows the number check sending Claude's first draft back for a rewrite. This turn is not counted in any claim.

## Timing from sound

![Video frames around one drive, with the racket sound marked on the frame nearest it](img/acoustic-contact-292.jpg)

![Racket and front-wall sounds found in ten drives from the same clip](img/acoustic-ten-hits.png)

From a hackathon clip filmed on 14 Nov 2026. The frame before the racket sound shows the ball on the strings, and the frame nearest the sound shows the racket past the ball, so the racket sound marks contact. The second sound, the ball on the front wall, is harder to time. Both are in the [sound report](acoustic-report.md).
