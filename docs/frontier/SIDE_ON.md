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

## 5. Results

None yet.
