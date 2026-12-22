# STROKES: does the body check work on tennis forehands and backhands?

About `app/swing` (Regroove's body check), 22 December 2026. Its limits had only been tried on squash. **Sections 1 to 4
were written and committed before any number here was worked out.** Seen by then: the first contact sheets of three
THETIS clips, `app/swing/README.md`, the serve study's bars (`feat/serve-numbers`' SERVE.md, part 2), and the other
thread's notes on 21 tennis hits (contact by eye against the sound, and one line of readings each).

Nothing here is about where a ball went or how fast. No open set has that for these strokes.

## 1. Footage, and its limits

- **THETIS** (55 people, 31 beginners and 24 experts): forehand flat, open stance and slice; one-handed backhand flat
  and slice; two-handed backhand. Three of each, 990 clips, 640x480, 17 to 19 pictures a second, filmed from roughly
  where the ball would go. **No ball**, so there is no true contact. Research only: it may show whether something works,
  and no shipped limit is set from it.
- **Public clips** (Kinetics-700, class "playing tennis": all 50 of the validation part and a third of the training
  part picked by a hash of the name). Real balls, sound, many cameras, unknown people. For testing only.
- **aryan's own clips** are squash, and aren't used for any verdict here.
- No picture, pose or name from any of these is in git or on any page.

**Split.** THETIS people with odd numbers are for choosing anything that needs choosing (the moment of the hit, which
hand). Verdicts come from the even ones. Public clips: nothing is chosen on them.

## 2. How each question is asked

**The hand.** THETIS doesn't say. A person's racket hand is the wrist that goes faster in most of their one-handed clips,
and that hand is used for their two-handed backhand too, because that is what a coach would tell the page.

**The moment.** THETIS: the racket hand's fastest picture (`hitsByHand`), checked by eye on stills with no body drawn.
Public clips: contact by eye.

**From where.** A number is tested only from where the page would read it. Knee: any side the leg lies flat to, with the
way they were hitting given, as a coach would. Lean: anywhere. Elbow: from behind on the racket arm's side. THETIS is
filmed from in front, so the knee and elbow can't be read there as filmed. For those two its 3D bodies (the tracker's own
guess) are turned and seen again by a made-up phone 5 m away, read by the real `measure.ts`. That tests the geometry
and the player's own spread, **not** the tracker from that side. Only the public clips test the tracker there.

**Two trackers.** The page's (MediaPipe heavy) against MediaPipe full, and against RTMPose-l, which shares no code,
training or maker with it. RTMPose gives no depth, so it borrows heavy's for the flat-to-the-picture rule.

**Nothing changed.** Nobody has 6 repeats of one kind of stroke, so the full rule can't be tried on one kind from real
swings alone. What can be done honestly: one person's 18 swings of six kinds, each less its own kind's middle and scaled
back up for only having three (times the square root of 1.5), split 6 against 6 and 9 against 9 with no swing used twice.
People are never mixed. It assumes a person is about as repeatable at each kind, which is checked by comparing the
spreads. 12 a side has to use swings twice, and is called simulated.

**Known changes.** 5°, 10°, 15° and 20° put into the 3D bodies' own joints (the front shin about the knee, the whole
upper body about the hips, the hitting arm about the shoulder), seen again by the made-up phone, read and compared by
the real code, with that person's own spread.

**Real differences** in THETIS: flat forehand against slice, flat against open stance, one-handed backhand against its
slice. No direction is claimed beforehand.

## 3. The bars

For each number on each stroke (forehand, one-handed backhand, two-handed backhand). "Floor" is the product's: 10° for
the knee and elbow, 7° for the lean.

| Gate | Bar |
|---|---|
| 1. Read | On 60% or more of the public clips' swings filmed from where the number is allowed, at least 10 such swings. Fewer than 10: not proven |
| 2. Trackers | Same swing, heavy against each other tracker: 9 in 10 within the floor, the middle one within a third of it |
| 3. The person shows | Share of the spread that is the person rather than the swing (ICC) 0.5 or more |
| 4. False changes | Full rule (floor, shuffle test with Holm, 6 or more a side): the number called in 1% or fewer of same-person splits, any shown number in 2% or fewer |
| 5. True changes | A 15° change called in 80% or more of pairs with 12 a side, and the change read as 0.7 to 1.3 times its size |
| 6. Right leg, right way | Front leg right by eye in 95% or more of the swings that got a knee number. Way right in 95% or more where the page decides it by itself |
| 7. Contact | THETIS moment: 8 in 10 within one picture of my eye. Real clips: a number moves by less than half its floor, 9 in 10, between the sound's moment and the eye's |

A number **passes on a stroke only if every gate that applies holds.** A gate that couldn't be tried makes it "not proven",
never a pass. A held-back number comes back only if it passes everything, on all three strokes. No floor is raised to make
a number pass.

**Consequence, fixed now:** a gate 6 miss, or a gate 4 miss, on a stroke is a fault to fix or a reason to refuse the
number there. A gate 1 or 5 miss is a limit to say plainly. A gate 2 miss with both other trackers is a reason to refuse;
with one of them, to say.

## 4. Experts against beginners

One value a person (the middle of their repeats), per stroke and number. Effect size is Hedges' g with a 95% interval from
resampling people, a shuffle test on people, Holm over every number and stroke tried. "Separates" means Holm under 0.05,
g 0.5 or more, and the same sign in the odd and the even people alone. It is a hint about what a coach might look at. It
can't show that changing it helps, and the two groups may differ in much else (age, height, who filmed them).

## 5. Settled on the odd people, before the even ones were read

- **The moment** is the racket hand's fastest picture with no least speed. `hitsByHand` wants 6 torso lengths a second, and
  at 19 pictures a second, with no ball, 4 in 10 swings never show that. Leaving the slow ones out would have picked swings.
- **The hand.** 47 of 55 people come out left-handed, because THETIS's pictures are mirrored. Checked on 8 people's stills.
  A mirrored body has the same angles, so nothing else changes.
- **Lean** is tested as filmed and through the made-up phone; the **knee** from both sides; the **elbow** from straight
  behind the court and from wherever puts the chest at the 50° the page asks for.
- The false-change test uses the lean's smaller floor (7°, tilt known), the harder case.

---

# Results (written after sections 1 to 5; bars unchanged)

**In short.** The body lean is the only number that holds up on tennis strokes, and its weak spot is when the hit was. The
knee and the elbow aren't readable often enough to follow a change. Nothing passes every gate, so nothing new is shipped
from here.

## 6. Verdicts (even-numbered THETIS people: 480 swings; 22 real hits with a ball)

| Gate | Body lean | Front knee | Elbow from the body |
|---|---|---|---|
| 1. Read, real clips | Forehand 14 of 15: pass. Backhands 7 of 7, too few: not proven | Too few filmed side on: not proven | 4 of 5 from behind, all forehands: not proven |
| 1. Read, made-up phone | 91% to 100% | 41%, 41%, 55% (forehand, one-handed, two-handed backhand) | 45%, 32%, 54% from the best spot |
| 2. Trackers | Pass on all: 9 in 10 within 1.4° (full) and 4.8° (RTMPose), middle 1.3° or less. Real hits: 1.3° and 2.4° | Can't be tried from in front | 4 real hits: not proven |
| 3. The person shows (ICC) | 0.82, 0.90, 0.64: pass | 0.82, 0.77, **0.24** | **0.48**, 0.91, 0.56 |
| 4. False changes | 0.4% of splits at most: pass | None called, but hardly any split had six readable a side | 0.2% of splits at most, same caution |
| 5. 15° change caught, 12 a side | 87% to 99%, read at full size: pass. 10°: 80% to 95%. 5°: hardly ever | **2% to 17%**, because six readable swings a side are rare | **1% to 10%**, same reason |
| 6. Right leg | Doesn't apply | Not proven | Doesn't apply |
| 7. Contact | **Fails**: from the sound's moment to the eye's it moves 2.4° in the middle and 9.3° at 9 in 10. 15 of 20 stay under 5° | Not tried | 2 hits: not proven |

- **Contact is the lean's problem.** On these clips the sound came 50 to 175 ms after the ball met the racket on 20 of the 22,
  and by a different amount each time. Clips re-saved for the web may have sound and picture out of step, so a phone's own
  video may be better. Until contact is timed from the picture, or a phone's video is shown to be in step, a lean change on
  tennis under about 10° shouldn't be trusted.
- **Why the knee isn't read:** mostly the feet are level across the picture (open stance), so front and back can't be told
  apart. Bending the knee more makes that worse: a 15° deeper bend lost a quarter to four in ten of the readings.
- **Why the elbow isn't read:** the upper arm points at or away from the camera. From straight behind the baseline the
  page's own rule (chest 25° to 75° round) holds on 27% of forehands and about none of the backhands. **On a backhand the elbow
  can't be read from where a coach would stand.** The page then says it is "only read from behind, on their racket arm's
  side", which is true and will puzzle somebody standing behind the player.
- **A tracker fault to know about:** on 1 of 22 real hits the tracker had a player who faced the camera turned round, and on
  another it lost the body altogether (that swing was refused).

**Different strokes.** No number tells flat from slice or open stance (nine tests, all people, the least p 0.058 before
allowing for nine). The body check can't say which kind of stroke it saw.

## 7. Experts against beginners (all 55 people)

| Stroke, number | Experts | Beginners | Hedges' g (95%) | Holm |
|---|---|---|---|---|
| One-handed backhand, front knee bend | 16° | 25° | -1.29 (-2.14 to -0.71) | 0.002 |
| One-handed backhand, elbow from the body | 54° | 31° | 1.28 (0.77 to 1.98) | 0.002 |
| Forehand, elbow from the body | 40° | 30° | 0.66 (0.11 to 1.34) | 0.12 |
| Two-handed backhand, front knee bend | 26° | 31° | -0.73 (-1.45 to -0.14) | 0.13 |

The other five are nearer nothing. The first two separate by the bar set beforehand, in the odd and the even people alone, and
still do with the moment one picture earlier or later. In words: **on a one-handed backhand the experts met the ball's
place with a straighter front leg and the arm further from the body.** Limits: there was no ball, the numbers come from the
tracker's own 3D guess seen by a made-up phone, half the elbow swings couldn't be read, and it doesn't show that changing
either would help anybody. THETIS is research only, so no target or limit in the product may come from this.

## 8. What was not done as planned

- Gate 1 used 22 real hits, not the hundreds first pictured: of 48 clips drawn, 11 showed the player's own forehand or backhand
  with a contact that could be judged. 11 more came from the filming thread's labels. Clips where contact can be seen are the easier ones.
- THETIS's moment wasn't checked by eye against the hand's fastest picture. With no ball there is nothing to see. The one
  picture either way in section 7 stands in for it.
- 12 a side is simulated by drawing a person's own swings more than once.
- Nothing here was filmed by a coach on a phone. That is the test that matters.

## 9. What follows

1. Time contact from the picture (`feat/swing-contact`), then run gate 7 again on the same 22 hits.
2. Tennis on the page: lead with the lean. Show the knee and elbow when readable, as now, and expect them often missing.
3. Say on the elbow's refusal, for a backhand, that it can't be read on that side from behind. A wording change only.

## 10. The contact step tried on these hits (added later the same evening; replaces point 1 of section 9)

`feat/swing-contact` (9c44ceb) asks the player's hand which sound was the racket. It was made on squash, to tell the strings from
the front wall. On the 22 real tennis hits, given the contact moment by eye so that sound and picture are in step, it
**accepted 8 and refused 14**: 8 as "the hand wasn't swinging" and 6 as "after the hit". All 22 are real hits. The hand's burst ended anywhere from
200 ms before contact to 72 ms after. **It must not be used on tennis.** It would throw away most real hits, and tennis has no front wall
to be fooled by.

**Is the late sound the phone's or the website's?** Probably mostly the website's, not proven. Over the filming thread's 43 labelled hits
(chips, golf and tennis) the contact is out by 54 ms (standard deviation) from hit to hit, but by 33 ms between hits in the same clip, and in
6 of the 9 clips with two or more hits they agree within 20 ms. A late sound that belongs to the clip points to how the clip was
re-saved. aryan's own clips, filmed from behind, were within 6 ms in the middle and 17 at worst after allowing for the sound's travel.
Three clips don't fit, by 35 to 105 ms.

So gate 7 stays failed on web clips, and is **open** for a phone's own video. What settles it is ten tennis hits straight off a phone,
with contact marked by eye. Until then a lean change under about 10° on tennis is not to be trusted.
