# What one phone, side on, can tell a club tennis player

Started 23 Dec 2026. The goal: one ordinary phone on a tripod, side on, about 20 of the same shot, and the player gets
technical insight worth having. More cameras and a watch should sharpen the same insight later, not replace it.

**Sections 1 to 4 were written and committed before any swing in the test set was seen.** Results go in section 5.

## 1. The footage

*Tennis Shot Side-View and Top-View Data Set for Player Analysis in Tennis* (Mendeley Data, DOI 10.17632/75m8vz7jr2.4,
Data in Brief 2024, CC BY 4.0). Its page says 236 side-on clips of real forehands with a real ball, 1080p at 60 pictures a
second: 99 straight and 99 cross-court indoors, 18 and 20 outdoors. The landing spot of each ball was measured on the
court. It reads as though one player hit them all. It isn't said who hit in or out, so that comes from the landing spot.

It is one player from a university team, not a club player, and one camera spot. So it can show that a number *works* or
*fails* side on. It can't show that it holds for other players.

## 2. The numbers, named in advance

All in the picture, along the way the ball is hit, in torso lengths (shoulder middle to hip middle), at contact.

| Number | What a coach would call it |
|---|---|
| reach | how far in front of the hips the hitting hand is |
| foot | how far in front of the front foot the hitting hand is |
| height | how high the hitting hand is above the hips |
| lean | body leaning into the shot or back, in degrees |
| knee | front knee bend, in degrees |
| back | how long before contact the hand is furthest back, in ms |
| base | how far apart the feet are |
| balance | where the hips sit between the feet, 0 back foot to 1 front foot |
| head | how far the head travels in the 100 ms round contact |

Side on can't show: distance from the ball sideways (it lies along the camera's line), how far the hips and shoulders have
turned, the racket face, grip or wrist. None of these will be guessed.

Contact is found by eye or from the ball first, so that a timing fault can't hide a good number. Then the sound is tried.

## 3. Pass marks

1. **Readable:** at least 8 in 10 swings give the number.
2. **Real from swing to swing:** two separate body trackers (MediaPipe heavy, RTMPose) agree on which of the player's
   swings had more of it: correlation 0.7 or more. Below that, differences between single swings are mostly tracker noise.
3. **Timing:** one picture early or late (17 ms) moves it by less than half the player's own swing-to-swing spread.
4. **Straight against cross-court:** a check that must work before misses are worth trying. Cross-court forehands are
   usually met further in front, so `reach` or `foot` should differ, the same way in both halves of the clips (odd numbers
   and even numbers), with a shuffle test and Holm over all nine under 0.05.
5. **Good against bad, the real question:** good = the half of the balls landing nearest the middle of that group's own
   landing spots or, if there are 15 or more balls out, in against out. A number counts only if it passes marks 1 to 3, differs by
   0.5 of the spread or more, survives the shuffle test with Holm in one half of the clips, and points the same way with 0.3 or more in
   the other half. Tried within a group, never across straight and cross-court or across courts.

If nothing passes mark 5, the product must not say "this is why you missed".

## 4. How many shots it takes (worked out before any footage)

Made-up numbers, six measures named in advance, shuffle test with Holm: how often a real difference is found.

| Good, missed | Difference 0.5 of the spread | 0.8 | 1.0 | 1.5 | 2.0 |
|---|---|---|---|---|---|
| 14, 6 (one set of 20) | 6% | 10% | 22% | 52% | 84% |
| 10, 10 | 6% | 16% | 29% | 61% | 90% |
| 28, 12 | 11% | 34% | 51% | 92% | 100% |
| 40, 20 | 22% | 56% | 80% | 99% | 100% |
| 40, 40 | 28% | 79% | 95% | 100% | 100% |

So 20 shots alone will only show why a player misses when the difference is very large. Around 60 are needed for a clear
difference. What 20 shots *can* do is give a steady picture of what the player does, how much it varies, and whether a
change they were asked to make really happened.

## 5. Results (23 Dec 2026)

**The footage as it really is.** 236 clips: 99 straight and 99 cross-court indoors, 18 and 20 outdoors. The camera is wide and
some way in front of the player, so it looks at them about halfway between side on and from the front. The sound track
of the four clips checked is silent, and none of the 51 with a sound track gave a usable hit sound, so sound could not be tested. Every ball in the
tables landed, so there are no balls into the net.

**Filming size matters most.** Reading the whole picture, the tracker found the player in about 2 in 100 pictures of the first 72 clips read: they
are only a quarter of the picture's height. Zoomed in to 800 by 600 round them, it found them in nearly every picture.

**Contact from the ball, no sound.** The ball comes in on a line and leaves on another; they cross at contact. Found on
221 of 236 hits (94%). 48 picked at random were looked at by eye: all 48 within one picture. Two poor fits were left out,
so 219 hits were measured. The hand's fastest moment is no substitute: within one picture of the ball's on only 12%.

| Number | Read on | Two trackers agree, straight / cross | One picture moves it (share of spread) | Marks 1 to 3 |
|---|---|---|---|---|
| reach | 98% | 0.97 / 0.97 | 0.45 / 0.99 | fails timing |
| foot | 95% | 0.99 / 0.99 | 0.29 / 0.42 | pass |
| height | 98% | 0.97 / 0.94 | 0.68 / 1.04 | fails timing |
| lean | 100% | 0.97 / 0.96 | 0.20 / 0.29 | pass |
| knee | 80% | 0.93 / 0.90 | 0.23 / 0.28 | pass, only just readable |
| back | 99% | 0.73 / 0.90 | 0.23 / 0.18 | pass |
| base | 96% | 1.00 / 1.00 | 0.04 / 0.03 | pass |
| balance | 51% | 1.00 / 0.99 | 0.07 / 0.09 | fails, feet too close together |
| head | 98% | 0.76 / 0.70 | 0.31 / 0.44 | pass, only just |

**Mark 4, straight against cross-court: the nine named numbers FAIL it.** `reach` and `foot` went the right way (0.36 and
0.33 of the spread) but did not survive the test. The hand is a poor stand-in for where the ball was met.

**Added after seeing that, so weaker evidence:** where the *ball* is at contact, against the hips. Cross-court balls were met
further in front by 1.23 of the spread (1.27 in odd clips, 1.17 in even, Holm 0.001 in each). It holds when compared at the
same height (0.34 torso lengths) and allowing for where the player stood. Outdoors it points the same way (0.60) with too
few hits to be sure. With 20 of each shot it is found 85 times in 100; with 10 of each, 43.
Straight and cross-court were filmed as separate groups, so some of it could be the day or the feed.

**Mark 5, good against bad: NOTHING passes.** Cross-court, 74 in against 21 out: every number Holm 0.29 or more. Balls near
the player's own middle against balls far from it: nothing on straight; on cross-court the hand going back later went with
steadier landing (0.67, Holm 0.013 over all clips, but neither half alone, and nothing on straight). Not proven.

**False changes.** Two random sets of 20 of the same shot: a false difference 2 to 4 times in 100. Two sets of 20 filmed one
after the other: 3 of 10 pairs on straight and 6 of 12 on cross-court showed a "change" nobody asked for (the pairs overlap,
so this is a rough figure). Players drift. A before and after must go back and forth: old, new, old, new.

## 6. What one phone side on can and can't say

**Can:** where the ball is met against the body, hit by hit, and how scattered that is; lean; how far apart the feet are;
the front knee on most hits; when the hand starts forward. Whether a clear change in the contact point happened, from about 20 of each.

**Can't yet:** say why a shot missed. Nothing measured here told good balls from bad ones for this player.

**Can't from this angle:** distance from the ball sideways, turn of hips and shoulders, racket face, grip, wrist.
From the half-front angle here, sideways distance leaks into "in front": reach and height move together (-0.58, -0.71).
So the phone must be square to the shot, level with where the ball is met.

**Not shown:** other players, club players, backhands, a real phone, a camera truly side on, misses into the net.

## 7. What settles it

One shot, side on, phone level with the contact point, player about half the picture's height or more, 60 pictures a second or more:
80 forehands as 20 normal, 20 "meet it further in front", 20 normal, 20 further in front, each marked in or missed. Two people
if possible. Pass: the further-in-front sets show the change both times and the two normal sets agree.

Scripts and outputs: `body-check/side-on/` in the project folder. No clip is committed.
