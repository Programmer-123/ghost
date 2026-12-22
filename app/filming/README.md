# Filming a swing so it can be read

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
