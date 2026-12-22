# Live cues (`#/live`, and `#live=<code>` from a coach's link)

The phone stands beside the player, watches each swing and says the coach's one cue, seldom. It runs in the phone's browser and uploads nothing. **Being tested: it has never run on a real phone or on a court.**

| File | What it does |
|---|---|
| `setup.ts` | The one thing a coach sets, the link that carries it, and what the phone remembers |
| `eyes.ts` | The camera. A small tracker follows the player; the body check's big one reads the 5 pictures round each hit |
| `finder.ts` | Notices a swing from the playing hand alone |
| `session.ts` | When to speak and what to say. Never sees a picture |
| `still.ts`, `stand.ts` | Has the phone been knocked; where the player stands; a raised hand asking "how was that?" |
| `voice.ts`, `words.ts` | Notes first, then words. No number is ever spoken |
| `live-app.tsx` | The screens |

## Choices

- **Lean is worded as more or less upright, never "into the shot".** Its direction can't be trusted from every side. It is the body check's own lean (`lean3d`), which has no direction: leaning back counts as leaning over too, so the coach's words have to say which.
- **Only front knee bend and lean.** They are the two numbers the body check shows (`app/swing/README.md`), read by the same code. Anything it holds back is held back here.
- **The goal is the player's own.** 8 quiet swings set it: their middle, plus at least the number's floor (10°), further if their swings vary. No textbook angle.
- **Judged on the middle of 3 swings (5 for a player who varies), never one.** One reading can be several degrees out.
- **8 quiet, 24 with cues, 8 quiet.** Only the quiet swings are compared, because a player who can do it only while the phone talks hasn't learned it. "Changed" needs at least 6 readable swings each side, the floor and the shuffle test (p < 0.05). Even then the page says one practice doesn't show it will last.
- **No microphone.** Asking an iPhone for one can turn its own sound down ([WebKit 218012](https://bugs.webkit.org/show_bug.cgi?id=218012)), and hearing the cue is the point.
- **Only voices that live on the phone.** Others send the words to a server. With none, the player gets the notes.

## How often to speak

After 5 swings, then 8, then 12, a step longer each time the swing is there and a step back when it isn't. After 4 misses in a row it stops. The player can also ask. **This is a choice, not a finding:**

- Fewer cues being better for learning is taught widely, but a meta-analysis of 37 results from 1,145 people didn't support it: [McKay et al.](https://doi.org/10.1016/j.psychsport.2022.102165), small effects (g = 0.21 later, 0.06 straight after) not reliably different from each other.
- Letting players ask for feedback helped later tests (0.63, 0.36 to 0.90) in [Wang et al. 2025](https://www.mdpi.com/2076-328X/15/9/1291), 29 trials, with signs that weak results went unpublished. So asking is there as an extra.
- [Sigrist et al. 2013](https://doi.org/10.3758/s13423-012-0333-8): cut feedback back as skill grows; the best rate is mostly unknown; for simple tasks, after beats during.
- [Barzyk and Gruber 2024](https://doi.org/10.3389/fspor.2024.1324615), 52 golf trials, mostly beginners: no method clearly best.

So don't claim that it speeds up learning. What we can say is that it is quiet when unsure and checks the player without help at the end.

## What was checked

`node --import jiti/register --test app/live/*.test.ts`

On aryan's clips of 11 Dec 2026, 30 pictures a second, against hits timed by their sound. The finder's settings were fitted on these same clips, so expect worse elsewhere.

| Clip | Swings found | Timing, middle |
|---|---|---|
| 5380, side on | 21 of 21 | 13 ms late |
| 5382, side on | 14 of 15 | 23 ms late |
| 5381, side on, swung wrong on purpose | 9 of 19 | |
| from behind | 10 of 11 | 51 ms early |

- **The same swing read live and at its sound-timed hit** (side on): lean 0.2 to 1.1° apart in the middle, 3.9° at worst (measured on the lean in the picture, before it was read in 3D; not measured again); knee 0 to 1.0°, 4.7° at worst. Lean could be read on 52 of 59 swings. The knee could be read on only 23 of 59, since the body check stopped guessing which leg is in front, so knee cues come more seldom and a knee practice takes more swings. From behind neither can be trusted, so the page asks for side on.
- **Made-up players who change nothing** (spread 2.3 to 14°): told "that's it" on under 15% of checks and called changed under 6% of the time (tests).
- **Knocked phone:** no false alarm in 56 tries. A 6° tip was caught in 30 of 42 side-on pictures, never from behind. So often, not always.
- **Raised hand:** no false ask in about 8 minutes of play.
- **Whole practice in Chromium** at iPhone size, with clip 5382 played in as the camera: 8 quiet swings, 20 with cues, 8 quiet, in under two minutes. The same swings looped, so nothing had changed, and it said so: no check called "there", the cues stopped after the 4th miss, 7° before, 7° after, no clear change. No request left the page's own address and nothing was posted. Each swing was read in 0.9 s, with the trackers on the computer's processor because it had no graphics chip; left on its slow stand-in for one, the page stopped and said the phone couldn't keep up, as it should.
- **The same in Safari's engine** (WebKit on Linux, 22 Dec), with the clip fed in as a made-up camera, because it has none there: the pictures aren't black, the body and the swings were read, and a whole practice ran to its end (6° before, 8° after, no clear change). With the camera made to go silent part way, the page said the camera had stopped.

## Not checked

Any real phone: speed, heat, battery, the voice, the silent switch, hearing it in a hall. Any other player. Safari itself, its camera and its sound. Indoors at night. Whether anyone learns faster. It doesn't tell a player who has gone too far. It can't see the racket face, grip or wrist, or where the ball went.
