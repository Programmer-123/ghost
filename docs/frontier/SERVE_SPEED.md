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
