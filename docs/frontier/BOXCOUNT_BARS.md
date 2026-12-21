# Automatic In/Out count: pass bars (registered 21 Dec 2026 by the coordinating Claude, BEFORE any code or run)

These bars are fixed. The builder may not move, loosen or reinterpret them. If a bar looks wrong, the builder says so
in the report and leaves the bar as written. Every MOCK number is labelled MOCK.

## What is judged
A ball is IN when its first floor bounce after the front wall lands inside the coach's taped floor box (the coach
page's box: app/coach/plan.ts floorFor; straight drive standard = 0 to 1.0 m from the forehand side wall, 6.2 to
8.2 m from the front wall). A bounce on the tape counts IN (the tape is part of the box). Ghost answers each ball
with exactly one of IN, OUT, UNSURE (the 2 SD region crosses the box edge: "too close to call") or NOT SEEN (no
bounce found, with the why). Every ball with a front-wall hit is one ball; nothing is silently dropped.

A set's result is the count written as "IN n of N" plus the unsure and not-seen counts. Its RANGE is
[IN, IN + UNSURE + NOT SEEN].

## MOCK bars (the builder's simulated world, "tidy" unless it says otherwise)
Run on at least 25 MOCK sets of 40 balls (1,000 balls) per world, seeds fixed before the run, at the recommended
filming setup (see P1). Report tidy and messy. Bars are judged on tidy; messy is REPORT.
- M1 calls right: of balls Ghost calls IN or OUT, at least 97% match the truth.
- M2 decided: IN + OUT is at least 85% of all balls.
- M3 range holds the truth: the true IN count lies inside the set's RANGE in at least 95% of sets.
- M4 range is tight: the RANGE is at most 4 balls wide in at least 90% of 40-ball sets.
- M5 near the edge (REPORT, no bar): for balls landing within 10 cm of the box edge, share right, share unsure.
- M6 the tape map earns its place (REPORT): the same balls judged with a floor map from only the 4 tape corners,
  from tape corners plus the side wall's floor edge, and from a full clicked court map. Say which the count uses.
- G1 honesty: every output carries MOCK/MEASURED correctly, report_only true; refuses with a reason (box corners
  not all in frame, frame rate below 60, no audio, clicks that fail the map's own check) instead of guessing.

## Placement bars (PREDICTED, from the pinhole and player models)
- P1 box in view: at the recommended spot and setting, all 4 box corners are in frame with at least 20 px margin,
  and the ball is at least 6 px across at the box's farthest corner.
- P2 not hidden: with a standing player modelled at the usual straight-drive hitting spot and moving back to the T,
  the player hides the ball's bounce point in at most 20% of balls (MOCK).
- P3 phone safe: the recommended spot is out of the straight drive's usual flight (say how this is judged) and the
  report says plainly where a ball could still hit the phone.

## REAL bars (first real session, about 28 Dec; filled in by the real scorer, never by hand)
Truth = a blind video review: a person goes through every ball on a local page that shows the frames round the
bounce with the box drawn, and taps IN, OUT or CAN'T TELL without seeing Ghost's call. Live hand counts from the
coach or target page are recorded beside it, REPORT only.
- R1 calls right: on balls both Ghost and the review decided, at least 95% agree, on at least 80 balls.
- R2 decided: Ghost decides (IN or OUT) at least 80% of balls.
- R3 count: in every 40-ball set, the review's IN count is inside Ghost's RANGE, and the RANGE is at most 6 wide.
- R4 (REPORT): Ghost's count and the review's count against the live hand count.
Switch rule: the coach page may offer the automatic count as its default only after R1, R2 and R3 pass on two
separate sessions. Until then hand counting stays the default and any automatic count is shown beside it as a check.
