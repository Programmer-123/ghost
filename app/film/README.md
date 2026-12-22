# Film counter

Film a practice on whatever you have, then go through it hit by hit and tap In or Out. It opens at `#/film` on the coach page, and from **Count from video** wherever a player counts.

| What they have | What they get |
|---|---|
| One phone, in a friend's hand or leant on a bag | Every hit found by its sound, looped in slow motion, ready to mark. A count, and an In beside an Out |
| Two or more phones, as many as they like | The same, with every side of the same ball playing together |
| An Apple Watch as well, on the racket wrist | What the wrist did on each ball, In against Out: how fast it turned just before the hit, or how hard the swing pulled on it if the recording has no turning speed |
| No phone to spare | The tap counter (`../coach/count.tsx`) |

The watch part needs the Sensor Logger app on the iPhone and the watch. A watch app of our own needs a paid Apple developer account.

## What it says, and doesn't

- In and Out are **COUNTED BY HAND**. Nothing here judges where a ball landed.
- What the page finds are **hits heard**, or **hits felt** when a watch was on. A clap sounds like one too, so they are only called balls once the player is marking them.
- A mishit can be too quiet to hear, and a count without it flatters. So the result asks once for each film whether there were more, until the player says no, listens harder or adds one.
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

| File | Job |
|---|---|
| `film-app.tsx` | The screens, from "Film it on what?" to the result |
| `kit.tsx` | What to do with one phone, several, or a watch |
| `angles.tsx`, `moment.tsx` | The clips side by side, and matching two by eye |
| `result.tsx` | The count, an In beside an Out, and what the watch felt |
| `session.ts` | The state of one practice, and the answers kept if the page closes |
| `missed.ts` | What was heard, in words, when to ask if there were more, and how hard each clip was listened to, kept beside its answers |
| `make-sound.ts` | Made-up practices, for the tests |

## Tried on

- Real squash recordings (`scripts/film-check.mts`): 3 of 3 iPhone and iPad pairs lined up and nothing that shouldn't be was joined, 47 of 47 hand-marked drives found in one clip with 12 extra stops to skip, 4 of 4 watch recordings matched to the right clip and 0 of 4 to a wrong one.
- Filmed from behind, two real clips with 21 drives checked frame by frame: every stop is now at the strings. 8 of the 21 used to land on the front wall, about 0.1 s late, because from there the wall is 7 to 17 dB louder than the racket.
- Made-up equal hits, 100 at a time, saved as AAC at 64 to 192 kbit/s in four rooms from silent to normal. Every hit was heard, but as few as 42 in 100 got a stop, because saving smears a little sound in front of a hit and its loudness was read from the smear. Now every hit that is heard gets a stop, and 2 of the 4,800 are not heard at all. The moment itself can still be placed up to 6 ms early.
- The whole page in Chromium, phone and laptop size, with made-up clips and a made-up watch recording.
- The same in WebKit, the engine Safari is built on (WebKitGTK 2.52 on Linux), with made-up clips in the formats an iPhone records: H.264 and HEVC video with AAC sound in a .MOV. A 1.4 GB, 240 fps file was read in under 3 seconds.
- The whole page in Chrome on a Mac, with real clips: an iPhone and an iPad on one court lined up by 51 sounds and played within about 8 ms of each other, a watch recording cut the balls down to the wearer's own, and 4 of 4 Sensor Logger zips opened and matched the right clip. The clips from GhostCapture couldn't be heard then. That is what the uncompressed reader is for, and it has been tried on clips made with ffmpeg in nine forms, not yet on GhostCapture's own.
- Not tried yet: an iPhone in a player's hand, or Safari itself.
- Not tried: tennis or golf sound. The page says so when either is picked. A very quiet hit, such as a putt, may not be found; **Add one myself** is there for that.

## Checks

```
JITI_JSX=1 JITI_ALIAS='{"@/":"'$PWD'/"}' node --import jiti/register --test app/film/*.test.ts
```

`scripts/film-check.mts` runs the listening, lining up and watch matching on real recordings on your own machine, and prints numbers only.
