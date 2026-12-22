# A player's whole game (tennis)

Somebody beside the court taps how each point ended, and the coach sees which part of the player's game costs the most points. Tennis only.

1. **Tap a match in** (`#/match/new`). The coach taps it in, or sends a link to a parent who does. Up to three taps a point: is the serve in, how did it end, which shot was it. The page keeps the score, a wrong tap can be undone, and any earlier point can be put right. The phone can lock half way through a point.
2. **Their game** (`#/game/<name>`). The most expensive part comes first, with how sure the page is, then the rest as bars. Under it: pick one fix (the plan's form opens with the shot and the target filled in; a coach who isn't sure can lay a good one over a miss first, `../over`), and whether that part costs less in the matches since.

Every match is labelled **TAPPED BY HAND**. Nothing here is measured, and nobody here is a judge: "costs the most" means the most points lost with somebody saying it ended on that shot. `lead` in `costs.ts` says when two parts are too close to call. Who they played moves the numbers too, and the page says so.

| File | What it does |
|---|---|
| `match.ts` | What a match is, the score, a link, and what the browser keeps (`ghost.game.matches.v1`) |
| `match-tap.ts` | What each tap does and takes back |
| `match-setup.tsx`, `match-court.tsx`, `match-pad.tsx`, `match-points.tsx`, `match-page.tsx`, `match-app.tsx` | The screens, from who's playing to the final score |
| `match-words.ts` | Every sentence about a match, and the messages people send |
| `costs.ts`, `cost-words.ts` | Where the points went, and saying it |
| `cost-view.tsx`, `game-page.tsx` | One match's points, and a player's whole game |
| `start.ts` | The shot and target a fix for each part starts with |
| `sample.ts` | Ella, who is made up and marked MOCK |

Matches are kept on the phone they're tapped in on, go in the coach's saved copy, and leave with the player. Nobody outside the project has used it at a real match yet.
