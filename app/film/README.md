# Film counter

Film a practice on whatever you have, then go through it hit by hit and tap In or Out. It opens at `#/film` on the coach page, and from **Count from video** wherever a player counts.

| What they have | What they get |
|---|---|
| One phone, in a friend's hand or leant on a bag | Every hit found by its sound, looped in slow motion, ready to mark. A count, and an In beside an Out |
| Two or more phones, as many as they like | The same, with every side of the same ball playing together |
| An Apple Watch as well, on the racket wrist | What the wrist did on each ball, In against Out: how fast it turned just before the hit, or how hard the swing pulled on it if the recording has no turning speed |
| A loud hall, soft shots, or a video with no sound | **Mark as it plays**: the video runs through at 1×, 1.5× or 2× and the player taps In or Out as each ball lands. Nothing is left to the sound |
| No phone to spare | The tap counter (`../coach/count.tsx`) |

The watch part needs the Sensor Logger app on the iPhone and the watch. A watch app of our own needs a paid Apple developer account.

## What it says, and doesn't

- In and Out are **COUNTED BY HAND**. Nothing here judges where a ball landed.
- What the page finds are **hits heard**, or **hits felt** when a watch was on. A clap sounds like one too, so they are only called balls once the player is marking them.
- Sound isn't enough everywhere. It misses drops, putts and other soft shots, and a loud hall or the next court adds hits that aren't the player's. The setup screen, the clips screen and the body check say so, and the clips screen offers marking the video by hand in the same place.
- A mishit can be too quiet to hear, and a count without it flatters. So the result asks whether there were more, above the button that uses the count. It asks until the player says that's all of them, or listening harder finds nothing new.
- A file this browser can't show is named and left out. It never reaches the marking, because nobody can say In or Out from a black picture. An iPhone's video on a laptop browser that lacks its format is one, so the page says to try the phone that filmed it.
- The watch's number is **MEASURED** by the watch, one per ball. The page only says In differs from Out when a rank test says a gap that size is rarely luck, and never says why a ball went out.
- No angle, racket speed or ball speed comes out of these videos, however many phones there are. More phones give more sides to look from, and nothing else.
- Lining up needs both phones to hear the same hits. Two clips that can't be matched with confidence are never joined: the page says so and offers matching one hit by eye.

## How it works

Everything happens on the phone. No video leaves it: the page's security policy blocks it from sending anything.

1. `mp4.ts` reads only the sound out of a phone's video, so a large slow-motion file isn't loaded whole. It reads AAC, which a phone's own camera records, and uncompressed sound, which some camera apps keep (GhostCapture is one). `listen.ts` falls back to the browser's own reader for anything else.
2. `impacts.ts` finds the sharp sounds. `hits.ts` turns them into the balls to mark.
3. `line-up.ts` lines the clips up: it matches the pattern of hits, then the sound itself, and only accepts an answer that several hits agree on.
4. `watch.ts` reads a Sensor Logger recording (`zip.ts` opens it) and lines it up by the knocks the wrist felt.
5. `together.ts` keeps the videos in step while they play, by nudging their speed.
6. In a clip marked as it plays, the taps are the hits and what was heard no longer counts. A person taps when the ball lands, so the hit is placed 1.1 s earlier, plus 0.4 s of film for each 1× of playing speed. That is close enough to loop a ball, not to line two swings up, and the result says so.
7. A tap can be about a ball that's marked already, and then it changes that answer (`aboutBall`). Going back over a part, it's the nearest ball tapped there before. Carrying on, only a changed answer within 0.7 s by the clock is the same ball. A ball marked at the stops has its own time, so a tap up to 2.6 s after it was hit is about it, or 8 s in golf.

`session.test.ts` has pretend players who go back over a tenth of the balls. In 5,400 more pretend films of 40 balls, with a ball every 3 s or slower, the count was right in at least 99 of 100 at every speed, changed answers included. With a ball every 2 s it was right in 92 or more at 1.5×, and wrong in a quarter of films or more at 2×, so the page asks for a slower speed there. The thumbs were made up: 0.4 s late, give or take 0.15 s. No real player has been timed.

| File | Job |
|---|---|
| `film-app.tsx` | The screens, from "Film it on what?" to the result |
| `kit.tsx` | What to do with one phone, several, or a watch |
| `angles.tsx`, `moment.tsx` | The clips side by side, and matching two by eye |
| `by-hand.tsx` | Marking In and Out while the video plays |
| `result.tsx` | The count, an In beside an Out, and what the watch felt |
| `session.ts` | The state of one practice, and the answers kept if the page closes |
| `missed.ts` | What was heard, in words, when to ask if there were more, and how hard each clip was listened to, kept beside its answers |
| `make-sound.ts` | Made-up practices, for the tests |

## Tried on

- Real squash recordings (`scripts/film-check.mts`): 3 of 3 iPhone and iPad pairs lined up and nothing that shouldn't be was joined, 47 of 47 hand-marked drives found in one 9 minute clip with 8 extra stops to skip (it was 12), 4 of 4 watch recordings matched to the right clip and 0 of 4 to a wrong one.
- Filmed from behind, two real clips with 21 drives checked frame by frame: every stop is now at the strings. 8 of the 21 used to land on the front wall, about 0.1 s late, because from there the wall is 7 to 17 dB louder than the racket.
- Made-up equal hits, 100 at a time, saved as AAC at 64 to 192 kbit/s in four rooms from silent to normal. As few as 42 in 100 got a stop, because saving smears a little sound in front of a hit and its loudness was read from the smear. Now 4,798 of 4,800 do. The moment itself can still be placed up to 6 ms early.
- The whole page in Chromium, phone and laptop size, with made-up clips and a made-up watch recording.
- The same in WebKit, the engine Safari is built on (WebKitGTK 2.52 on Linux), with made-up clips in the formats an iPhone records: H.264 and HEVC video with AAC sound in a .MOV. A 1.4 GB, 240 fps file was read in under 3 seconds.
- The whole page in Chrome on a Mac, with real clips: an iPhone and an iPad on one court lined up by 51 sounds and played within about 8 ms of each other, a watch recording cut the balls down to the wearer's own, and 4 of 4 Sensor Logger zips opened and matched the right clip. GhostCapture's own clips, which keep uncompressed sound, are read too: five of them, up to 1.38 GB, found their hits in 0.6 to 1.5 s, and both real phone and iPad pairs lined up.
- Not tried yet: an iPhone in a player's hand, or Safari itself.
- Other people's videos, for the numbers below. An iPhone in a tennis or golf player's hand has not been tried.

### Squash, tennis and golf in other people's videos

159 short clips from other people's public videos, most about 10 seconds long, each hit marked from the picture and the sound. They were used for numeric tests only: no clip, picture or sound from them is in this repo or on the site. Half were used for choosing the numbers. The other half was kept closed, then scored once. Bars for passing were written down first.

A hit counts as found when a stop is on it, or on its wall or bounce less than half a second later. An extra stop is anything else, such as a voice, a bounce or another player's hit.

| | Hits found before | Hits found now | Extra stops before | Extra stops now |
|---|---|---|---|---|
| Squash, closed half | 20 of 32 | 22 of 32 | 16 | 13 |
| Tennis, closed half | 17 of 29 | 18 of 29 | 22 | 18 |
| Golf drives, closed half | 9 of 11 | 10 of 11 | 13 | 11 |
| Golf chips, closed half | 9 of 16 | 9 of 16 | 19 | 16 |
| Golf putts, closed half | 2 of 10 | 4 of 10 | 18 | 19 |
| Squash, choosing half | 22 of 35 | 23 of 35 | 17 | 18 |
| Tennis, choosing half | 12 of 21 | 12 of 21 | 18 | 16 |
| Golf drives, choosing half | 12 of 15 | 12 of 15 | 12 | 10 |
| Golf chips, choosing half | 10 of 20 | 14 of 20 | 19 | 11 |
| Golf putts, choosing half | 5 of 14 | 9 of 14 | 29 | 20 |

- **Golf has its own rule.** Outside there are voices, and a club can be quieter than they are. So a sound has to jump 12 dB above the 0.15 seconds before it, and its low part has to have dropped 4 dB a moment later. Two shots can be 3 seconds apart. In a hard room, where hits ring on too, the second check is left out.
- **Tennis keeps the squash rule.** The golf rule was tried on it. In the closed half it found one hit fewer, so it was dropped.
- **Putts can't be left to the sound.** 13 of 24 were found over both halves, and 3 of the 14 in the choosing half make no sharp sound at all. A golfer who putts should tap each one.
- **Hits found rose 6 points over the closed half, from 57 to 63 of 98.** The bar was 10 points, so that bar was missed.
- In these short clips 22 of 67 squash hits and 20 of 50 tennis hits are still missed. In the choosing half, 18 of the 35 squash hits make no sharp sound in the recording at all. A phone filmed on purpose did better: see the 47 of 47 above.
- Clips joined end to end into longer practices, and mixed with a busy range or another hall, were tried too. These are mixes, not real practices. With another golfer nearly as loud as the player, fewer drives were found in one half and more in the other.

## Checks

```
JITI_JSX=1 JITI_ALIAS='{"@/":"'$PWD'/"}' node --import jiti/register --test app/film/*.test.ts
```

`scripts/film-check.mts` runs the listening, lining up and watch matching on real recordings on your own machine, and prints numbers only. To see what a change did to one clip, give it another copy of the repo as well:

```
git worktree add ../ghost-before <commit>
JITI_JSX=1 node --import jiti/register scripts/film-check.mts shots <clip> <times.json> --sport squash --old ../ghost-before
```
