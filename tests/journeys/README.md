# The one-minute check

Plays what a coach, a player, a team and somebody filming do with Regroove, on phones, in Safari's engine and in Chrome. Run it before asking for a release and after one goes live.

```
npm run test:site
```

| To | Add |
|---|---|
| play some journeys | `-- --only team,film` |
| use one browser | `-- --engine webkit` |
| check a site that's already built | `-- --dir out/coach` |
| check the live site | `-- --url https://getregroove.com/` |
| put everybody on a 320 point wide phone | `-- --small` |

It ends with 0 when all of it passed. A journey that fails says which words it was waiting for, and leaves a picture of every phone in `out/journeys/failed/`.

## What it plays

| Journey | What has to be true |
|---|---|
| coach | A player is set up, 40 balls counted (with an undo, and a reload half way), the link sent, practice started on the easier step, said so, sent back and added once, another drill picked and sent, the re-test counted two weeks on, and the result opened by a friend |
| old links | Every kind of link, every saved player and a half-done count from 22 Dec 2026 still open, with the same numbers |
| a copy | A saved copy from 22 Dec 2026 comes back on a new phone |
| team | One link, two players on their own phones, both counts on the captain's list once, the re-test after 15 days |
| the coach's details | A number and a booking page reach the player and a club never does, a count goes to the coach's own chat, a new name still gets old links, and all of it comes off |
| a session | Three players counted together: one typed in, one on the captain's phone, one on their own. The team's message has nobody's count in it, and the calendar reminder brings all three back on a cleared phone, due their re-test |
| own shot | A player with no coach picks a shot, counts it, brings it back on a new phone for the re-test, and a coach takes them on |
| a shared phone | Two people on one phone, and one name taken off it completely |
| film | Three balls found by their sound in a video, marked, and kept as a count |
| body check | The swing is found, its picture isn't black, and the body was read |
| ghosting | A coach sets a movement drill and sends it; the player's phone calls it, rests, slows down, pauses, stops and goes quiet |
| the way back | The name goes to the front page from every screen, the menu goes everywhere else, and neither loses a half filled form or a player's plan |
| pages | Every page opens at two widths, and nothing the front page links to is missing |
| address | The page says what it may load, its scripts are there, and a script that has gone answers "gone" |

On every screen it opens it also checks that nothing sticks out sideways, no button has its words cut off, no number came out as "NaN" or "undefined", no error was logged, and nothing was asked of another site.

What it can't tell you: how a real iPhone's camera, share sheet and sound behave, whether the body check's numbers are right, and whether a page looks good. The videos are made up (coloured bars with knocks, and the example picture the site ships with one knock).

## The browsers

- **A Mac:** `npx playwright install webkit chromium`, and `brew install ffmpeg` for the two journeys that film.
- **A Claude cloud machine:** `bash tests/journeys/get-webkit.sh`, once. Chromium is already there.
- **Somewhere else:** set `WEBKIT` or `CHROMIUM` to the program to start.

## When you change the site

- **You changed words a journey looks for:** change them in `journeys.mjs` in the same pull request. That is the check working.
- **You added something people will rely on:** add the shortest journey that would notice it breaking. The whole run has to stay near a minute, so join one that's there if you can.
- **`old-links.json` is never edited and never made again.** Phones out there hold exactly those links and players. If one stops opening, the code is wrong. When the way things are kept changes, add a second file made by the version that was live before.

## A new Playwright

`get-webkit.sh` names the Playwright version and the one layer of Microsoft's picture that holds WebKit. For a new version, list the layers of `mcr.microsoft.com/v2/playwright/manifests/v<version>-noble` (follow the amd64 one), find the one whose files are under `ms-playwright/webkit-`, and put its sha256 and the version at the top of the script. GitHub runs the check inside the same picture: change its number in `.github/workflows/ci.yml` too.
