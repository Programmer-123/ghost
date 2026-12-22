# Filming a swing so it can be read

- `#/filming` (or `#/filming/squash/right/backhand`): where the phone goes for that sport, hand and shot, what it should see, and **Check my video**, which reads a clip on the phone and gives one reason and one fix.
- The player's page (`app/coach/player-link.tsx`) shows the spot for their own shot and links there.

| File | What it does |
|---|---|
| `spots.ts` | One spot for each sport, hand and shot. One, not a choice: the second video has to be filmed from the same place. |
| `where.tsx` | The court from above, and a frame with a head line and a feet line. No drawn player. |
| `check.ts` | What can be wrong with a clip, worst first, each with its reason and fix. Only the first one is ever shown. |
| `clip-check.tsx`, `light.ts` | Reads four of the clip's swings with the body check's own reader (`app/swing/tracker.ts`), and how bright it is. |
| `level.ts` | Whether the phone was tipped between two videos. |

The spot is side on because the front knee can only be read from there. The lean can be read from any side. The elbow can only be read from behind the player on their racket arm's side, so it's never missed on a clip filmed as asked. On a squash court side on is by the other side wall, since the near one is too close. Golf's is "Face on", as in the ball counter (`app/film/kit.tsx`).

## What was tested

aryan's side-on squash forehands (clip 5382, 15 hits, 640x360 at 60 a second) and three other clips were spoiled one way at a time and read again with the body check's tracker.

| Spoiled by | What happened | So the page says |
|---|---|---|
| Standing further away | Head to feet at 0.17 of the picture's longer side: at most 1 picture in 100 lost. At 0.14 to 0.15, 15 to 35 lost. At 0.10 to 0.13, 54 to 91. Smaller, nobody found. | 4 or 5 big steps, 1x, about half the height of a sideways picture. |
| Somebody else in the picture | The tracker follows the nearer one. A front knee of 40° read as 10° and as 7°, called as real changes. | Nobody else in the picture. |
| Feet or head out of the picture | No knee without the feet, and fewer readings of everything without the head. Nothing made up. | Head and feet lines, both inside the frame. |
| Phone tipped | Lean wrong by the same number of degrees. | Stand it up straight. |
| Slow motion | Hits not found by their sound. | Normal video, sound on. |
| Dim to 6% of the light, blur, a slow shutter, haze, a hand-held phone | At most 3 pictures in 100 lost, and no false change. | Nothing. |
| Next court's noise, a quiet or muffled recording | Same hits found. | Nothing. |

### The rules that came out of it (`check.ts`)

| Seen in the clip | What it says |
|---|---|
| Head to feet under 0.17 of the longer side, with pictures lost or the tracker jumping about | Too small: how much nearer. |
| Average brightness under 40 of 255, with pictures lost | Too dark. At 6% of the light the clip averaged 46 and lost 3 pictures in 100, at 3% it averaged 34 and lost 43. |
| Under half the pictures have a body | Couldn't find you: nearer. |
| The body check's own reader held the clip back: somebody else in it, or the body jumping about (`app/swing/alone.ts`) | Only you in the picture. |
| Filmed from somewhere else (below), and a number is missing because of it | What can be read from there and what can't, and where to stand it for this shot. It isn't told to film again. |
| Head, feet or hitting hand outside the picture at half the hits, two at least | Which one, and how to move the phone. The rest is still used. |
| 1 or 2 hits heard | Too few to go by. |
| A body, but none of the numbers | Where to stand it. |
| 3 to 5 hits heard, and nothing else wrong | The phone is in a good spot: leave it there and film about ten. |

**Where was it filmed from?** The body check says where round the player's chest the camera was at each hit (`View.turn` in `app/swing/body.ts`). `turnFrom` in `spots.ts` says where it should be for this shot: the side the phone stands on, and how far players turn their chest at the hit (about 45° from where the ball goes on a forehand, 60° on a backhand, 75° in golf). The middle swing's distance from that decides: up to 45° away is there, more than 70° is somewhere else, and between the two it can't be told, because players turn by different amounts (one of aryan's clips from behind came out 61° away). It is only mentioned when it cost a number, and when it can't be told the words don't say where the phone was, only where it has to be for what's missing. When the pictures can't show which way the ball went, the way is taken from the spot, unless the phone was somewhere else, so the knee isn't lost for it. That only decides what is said to be readable: no number is shown here.

An earlier rule went by how far apart the shoulders looked. It was dropped: on other people's golf and tennis it said "in front" or "behind" on 8 of 31 swings filmed from the right spot.

It looks at four swings spread through the clip, every picture round each. Run on 98 copies of the test clips (untouched, and spoiled as above), that named the same thing wrong as looking at every swing on 97. The last was filmed too far away: every one of the four had the tracker jumping about, so it says that instead, and still asks for the phone nearer. The front knee is less steady. In these clips it can be read in about half the swings, so on 9 of the 98 four swings said it could be read and all of them said it couldn't, or the other way round.

None of the untouched clips, and none of the copies that did no harm (dim, slightly blurred, hazy, hand-held), was wrongly stopped. The only thing it brought up was the spot, on the ones filmed from behind.

**Three hits first.** The page asks for three hits to test the spot before the real video. To see whether three is enough, swings were picked at random from each of the 98 copies, 40 times a copy, and the answer compared with the one from all of that clip's swings:

| Swings looked at | Something wrong, and it said so | Nothing wrong, and it complained |
|---|---|---|
| 2 | 90 in 100 | 1 in 100 |
| 3 | 97 in 100 | 1 in 100 |
| 4 | 98 in 100 | 1 in 100 |

The complaints were all on spoiled copies that only just passed (3% of the light, heavy grain, a hand or the toes cut off). None was on an untouched clip.

**Slow motion isn't caught yet.** An iPhone can save a slow motion clip as an ordinary one with the middle slowed down. Most of its hits can't be heard, and what is heard is often not the hit, so the pictures are of the wrong moment. A rule on how fast the hand moved was tried here and dropped: it called a real clip slowed down because a bounce had been heard as a hit. The body check is getting a test on the sound's pitch (`app/swing/slowed.ts`), which this should use once it's in. Until then the page asks for normal video.

**Known misses:** somebody standing half behind the player is often not seen as a second person (2 of the 10 copies with one passed as something else). A clip can pass and still have a number that can't be read, so the page says which one and why.

The steps come from an iPhone's 1x lens (about 39° up and down in a sideways video): at 5 m it sees 3.5 m, so somebody 1.8 m tall fills half of it.

**Not tested:** any player but aryan, tennis, golf, a real iPhone, a phone on the floor tilted up at the player (worked out, not filmed: it bends the lean by a few degrees near the picture's edges, so the frame has the player in the middle), and whether people follow the picture.

## Was the phone tipped between two videos? (`level.ts`)

A lean is measured against the picture's own upright. Lean the phone over and the lean moves by the same amount. On aryan's forehands from the front quarter (clip 5382, 15 hits), tipping the picture gave this:

| Phone tipped by | Lean read (6° when level) | What the body check called |
|---|---|---|
| 3° | 10° | nothing |
| 6° | 12° | a change in lean that never happened |
| 10° | 16° | the same, and a change in how early the hand was up |

Two of aryan's own November clips, filmed from about the same spot, are tipped 6.4° against each other, so this happens without anyone noticing.

`turnBetween(first, second, { first: box, second: box })` finds the same corners and scuffs on the walls and floor in the two pictures, leaving out the box round the player, and says how far the second scene is turned, zoomed and moved against the first. It answers null when too few marks agree. It can't say whether either phone was level, only how they stood against each other: two phones tipped the same way give 0.

**Checked (22 December):**

- 118 pairs with a known answer: aryan's clips from the side, from behind and from November, some then turned by up to 10°, moved by up to a fifth of the picture and zoomed by up to 15%. The untouched pairs' answers come from OpenCV's SIFT. 106 were answered: half within 0.1°, nine in ten within 0.8°, the worst 0.8°. 12 came back null.
- 63 pairs of different views or different courts: none was answered.
- About half a second a pair on a desktop. Not yet timed on a phone.
- Made-up courts, a bare wall and two phones tipped alike: `level.test.ts`.

**Not checked:** outdoor courts, where people, trees and shadows move; a golf range; any player's court but aryan's.
