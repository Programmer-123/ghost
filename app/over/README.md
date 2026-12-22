# A good one over a miss

A coach opens a video of a few of one shot, stops it at the hit on a good one and on a miss, and sees the good one's body drawn in cyan over the miss, in orange, slowly. Then they pick the fix.

It measures nothing and says nothing about why a ball went in. In one player's 33 labelled serves, exact body angles didn't tell the good ones from the misses (`docs/frontier/SERVE.md` on `feat/serve-check`), so the page shows the two and leaves what's different to the coach's eye. The hit is marked by eye, because finding a serve's hit by its sound hasn't been tested.

Opened from the menu (`#/over`), a player (`#/p/<id>/over`) or a player's game (`#/over/for/<name>/<part>/<about>`). "Pick the fix" goes back to the form for that player and that shot.

| File | What it does |
|---|---|
| `over-page.tsx` | The steps: open, mark two hits, wait, look |
| `moments.ts` | Which pictures round a hit are shown, and in which the body is read |
| `read.ts` | Reads both swings with the body check's tracker, and cuts the pictures to the player |
| `ghost.ts` | Lays one on the other: the same feet, the same size, the same moment |
| `stage.tsx`, `draw.ts` | The two on one clock, and how a body is drawn |
| `example.ts` | The made-up player on the first screen, always labelled MOCK |

Nothing is uploaded and nothing is kept: closing the page loses it. "Send this picture" makes one still for a chat.

**What can be wrong.** The tracker guesses an arm that is hidden behind the body or blurred, so the hand's path is only drawn where it is sure. A hit marked a few pictures out shifts everything. Two videos filmed from different spots can't be compared, and the page can't tell: it asks for the same spot.

**Checked:** the sums in `ghost.test.ts`, and one real squash video from behind (60 pictures a second) all the way through in Chromium. **Not yet:** a real tennis serve, a real iPhone, Safari's engine.
