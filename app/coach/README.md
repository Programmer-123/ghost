# /coach

One fix for one player, counted before and after. This is the page a coach is shown.

1. **At the end of a lesson** the coach picks a shot, says what counts as In, writes one cue, and counts the first 40 balls.
2. **Between lessons** the player opens the coach's link, counts 20 balls twice a week, and sends the number back.
3. **Two weeks later** they count the same 40 again. The result page and picture show the first count beside the re-test. The same gap again gives a second check, to see if it stuck.

Squash shots draw the target on a court (`../ghost/target/court-view.tsx`). Tennis, golf and any other sport use the coach's own words, such as "Within 10 yards of the flag".

## What it says, and doesn't

- Every number is **COUNTED BY HAND** and labelled so. Nothing here is measured by a camera and no angle or speed is shown.
- "Up by more than luck usually gives" is a two-sided Fisher test at 5% (`verdict` in `plan.ts`), and only runs on two counts at the same target. It says the count moved. It doesn't say the fix moved it: for that, **Compare with another shot** counts a shot the coach isn't teaching at both ends.
- The four sample players are made up. They are tagged MOCK wherever they show, including on a shared result and its picture.

## How it works with no server

A plan and its counts travel inside the link, after the `#`, which a browser never sends to the site (`encode` and `decode` in `plan.ts`). The coach's players are kept in their own browser and the player's plan in theirs. So a cleared browser or a new phone loses them, and two devices don't sync. There is no login, no cookie and no tracking.

| File | Job |
|---|---|
| `plan.ts` | What a plan is, the links, the verdict, who needs the coach today |
| `words.ts` | Every sentence and message |
| `fixes.ts`, `sample.ts` | Starting cues for squash, and the made-up players |
| `home.tsx`, `players.tsx`, `plan-form.tsx`, `player.tsx` | The coach's side |
| `player-link.tsx`, `count.tsx` | The player's side, and the counter both use |
| `result.tsx`, `picture.ts` | The before and after, as a page and a 1080 by 1350 picture |

## Running it

`npm run dev`, then http://localhost:3000/coach.

`npm run build:coach` packs the same page as a plain website in `out/coach/`, for any static host. `.github/workflows/coach-site.yml` puts it on GitHub Pages after each merge that changes it. GitHub doesn't allow a business to run on Pages, so it needs its own address before anyone pays. `npm run build:coach -- --single` puts everything in one file, `out/coach.html`, to look at: it says on the page that it is a preview, because links made in it have no address to open. Only `page.tsx` may import `next/*`; the script stops if anything else does.

Tests, from the repo root:

```
JITI_JSX=1 JITI_ALIAS='{"@/":"'$PWD'/"}' node --import jiti/register --test app/coach/plan.test.ts
```
