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
