# What goes with a player's own faster serves? (plan written before looking, 22 Dec 2026)

**Data.** Tennis Serve Analysis Dataset, Wang et al., University of Virginia, CVPRW 2026, CC BY 4.0, https://github.com/jasnwag/tennis_serve_dataset . 5,966 serves by 109 players at the 2024 US Open: a 17-joint 3D body from broadcast video at 60 pictures a second, the serve's speed, and where it landed. We changed it: angles and times below are ours. It holds serves that went in, so it can't say what makes a serve miss. They are professionals, not club players.

**Only a player's own serves are compared**, first serves apart from second, with each match, set and end of the court levelled out (the camera sees the two ends from different sides), and where the ball went (wide, body, T) levelled out too.

**Numbers named in advance**, the hitting arm found from the body: at the lowest point before the hit (trophy) front knee bend, back knee bend, trunk lean, tossing arm angle, hitting elbow, shoulders against hips; from trophy to hit the time and the fastest knee straightening; at the hit the hand's height against body height, and trunk tilt. The hand's top speed is only a check that the method works: it should go with ball speed.

**Split.** Matches are split in two by a fixed draw. Everything is looked at on the first half, and the second half is run once.

**Bars.**
1. *Method works:* first against second serves differ on at least one body number in the same direction for 75% of players with 10 or more of each, and hand speed goes with ball speed.
2. *One rule for everyone:* the within-player link to speed is at least 0.15 in size, the same sign in both halves, p < 0.01 after Holm in both.
3. *Each player's own fix:* a player's own link in one half of their serves predicts it in the other half, across players with 40 or more first serves: rank correlation 0.3 or more, p < 0.01 by shuffling players.
4. *Before and after:* the product's rule (`app/swing/compare.ts`: floor 10 degrees, shuffle test, Holm, 6 or more a side) calls a change in under 5% of same-match halves where nothing changed, and is right about first against second serves in most players where the whole set shows a difference.

A bar missed is reported as missed. A link is not a cause: nothing here shows that changing the number makes a serve faster.

## Changes made to the reading, before any link with speed was looked at (22 Dec 2026, 20:50)

- The first reading guessed the hitting arm serve by serve and was wrong for many players. It is now set by player (all right-handed but Shapovalov and Haddad Maia).
- The first reading often took the raised arm at the toss for the hit. The clips are cut so the hit comes near 82% of the way through, so the hit is now the hitting hand's highest point between 70% and 93%.
- A serve is refused when that point is at the edge of the window, the hand is not above the head there, the trophy is under 150 or over 740 ms before it, a knee bends 130 degrees or more, the trunk leans 60 or more, or the hand's speed is 20 m/s or more. 5,168 of the 5,499 serves we could fetch are left (94%).
- 467 of the 5,966 serves could not be fetched (the folder lists at most 5,500 files).
- P-values treat each player as one unit (errors clustered by player).

## Results (22 Dec 2026, second half run once)

First half: 3,083 serves, 80 players. Second half: 2,085 serves, 63 players. Players can be in both halves, in different matches.

**Bar 1, method works: MISSED.** First serves were 34 km/h faster than second serves, for every player with 10 or more of each (39 and 29 players). No body number moved the same way in 75% of them in either half (nearest: front knee 67% in the first half, 45% in the second). The hand's top speed did not go with ball speed either (r = 0.00 and 0.03 on first serves), and in the first half it was even lower on the faster first serves for 74% of players. So this body, from a broadcast camera at 60 pictures a second, does not see what makes a serve fast.

**Bar 2, one rule for everyone: MISSED.** On first serves no number reached 0.15 in either half. The nearest, a straighter back knee with a faster serve (r = -0.11, p = 0.005 after Holm), was -0.04 (p = 1) in the second half. On second serves two came close, the same way in both halves: more trunk lean at the trophy (0.20, then 0.16) and less trunk tilt at the hit (-0.24, then -0.15), but neither passed in the second half (p = 0.29 and 0.36 after Holm).

**Bar 3, each player's own fix: MISSED.** Split-half agreement of a player's own links was 0.38 at best in the first half (22 players; the 95% line for luck was 0.34, and we asked for 99%) and all were inside luck in the second (only 8 players).

**Bar 4, before and after: HALF PASSED.** The product's rule, on six angles, up to 12 serves a side:

| Compared | Pairs (first, second half) | Called a change |
|---|---|---|
| Same player, match and end, serves shuffled: nothing changed | 82, 46 | 2.4%, 0% |
| Same, first part of the match against later part | 82, 46 | 11.0%, 6.5% |
| Same player and match, one end against the other: only the camera's side changes | 67, 46 | 25.4%, 23.9% |
| First against second serves | 67, 50 | 6.0%, 2.0% |
| Two different players | 149, 149 | 83%, 83% |

It stays quiet when nothing changed (passed). It could not be right about first against second serves, because no angle differed there (not passed, or not testable). The hitting elbow at the trophy moved by a middle value of 10 degrees with nothing changed, so it is too rough to use.

## What it means for Regroove

- Do not tell a player that a body angle will make their serve faster. 5,168 professional serves give no support for any single one.
- The numbers do tell players apart (83%), so they carry something real about a person's serve; the differences inside one player are too small to see this way.
- Before and after must be filmed from the same side: moving only the camera's side made false changes in one pair in four.
- A re-test on another day will drift more than a shuffled one, so a serve number needs a floor from two sessions, not one.

**Limits.** Professionals vary far less than club players, and only serves that went in are here. The 3D body was guessed from one camera and smoothed. A phone at 120 or 240 pictures a second close to the player may see more, and that is not tested here. "No link found" is not proof that none exists.
