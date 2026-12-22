# Shots by type

Open a practice video, and each hit is found by its sound and named: forehand, backhand, overhead or "Not sure". Tap Backhands to go straight to those. It opens at `#/shots` on the coach page and is labelled as being tested.

Everything runs on the phone. No video leaves it.

## How it names a shot

`name.ts` is a short rule, not a trained model. Seen from above, a right-hander's forehand takes the racket hand and the shoulders round the body anticlockwise, and a backhand takes them clockwise. A left-hander is the mirror image. That turn looks the same from any side, so it doesn't matter where the phone stood. A racket hand well above the shoulders is an overhead. When the turn is small, or the hand height is in between, it says "Not sure".

Nine pictures are read round each hit, from 267 ms before to 267 ms after, with the same body tracker the body check uses.

It names the side and nothing more. A drive, a drop and a boast can be the same swing with a different ball, so telling them apart needs the ball's path.

**Why a rule.** Trained models were compared with it on 32 people doing set tennis strokes. When both answered 80% of the time, the best trained model was right 95% of the time and the rule 92%. The rule carries no data from anyone else's video into the product, adds nothing to download, and can be explained to a coach.

## How well it works

The rule and the pass mark were written down before the final test: right on at least 85% of the shots it names, naming at least 65% of them, and better than always giving the commonest answer. None of the clips in the first four rows was used to set the rule. The shots were named by eye, by Claude, before the rule was run on them.

| Tried on | Shots | Named | Right, of those named |
|---|---|---|---|
| Public squash and tennis clips, all together | 52 | 40 (77%) | 36 (90%) |
| Squash only | 15 | 12 | 12 |
| Tennis only | 37 | 28 | 24 |
| 23 people doing set tennis strokes | 276 | 214 (78%) | 193 (90%) |
| One squash player's forehands, filmed side on and from behind | 60 | 59 | 59 |

- Always saying "forehand" would have been right on 29 of the 52. With 40 named shots, the true figure for clips like these could be anywhere from about 77% to 96%.
- The first pick of new clips held only 13 clear strokes, so more were added from the same clips before the rule was run on any of them. Without the added ones it was 26 right of 29 named, from 40 shots, which also passes.
- The last row says nothing about backhands: there are none on film yet. Those clips were also looked at while the rule was being made.

**Its main weakness.** The hit finder hears any loud knock. On 156 sounds where the player being followed wasn't hitting (someone else's shot, walking, talking), it still gave a name to 60. In a practice with one player this matters little. In a rally the lists will hold shots that aren't theirs, and the page says so and lets the coach take them off.

Not tried yet: a real iPhone, a real lesson, a squash backhand filmed by us, a left-hander playing. Slow-motion video mostly comes out as "Not sure", because the swing is spread over more time than the rule looks at.

**Pictures that don't change.** Safari's engine can say a video has jumped and still show the old picture (WebKit bug 236604). An early version named nine copies of one picture as a backhand. The pictures are now found the way the body check finds them (`app/swing/video.ts`), which waits until the picture itself has changed. A hit still needs at least six different pictures out of nine or it isn't named, and when the first two hits both fail the page says the browser can't read the video. The copy of Safari's engine used for testing here can't decode a real practice reliably, so how a real iPhone does is still unknown.

## Where the test videos came from

The set tennis strokes are the THETIS dataset, and the public clips are from the Kinetics-400 validation and test lists. Both were used for choosing the method and testing it only. No clip, picture, skeleton or trained weight from either is in this repo or in the product.

## Files

| File | Job |
|---|---|
| `name.ts` | The rule |
| `read.ts` | Finds the hits, follows the body round each one, names it |
| `list.ts` | The lists, the counts and the coach's corrections |
| `shots-app.tsx` | The page |
| `shots.test.ts` | Tests for the rule and the lists |
