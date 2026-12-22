# front

What someone sees who has never heard of Regroove, and a page each for coaches, players and teams. No sign-up, no price, and nothing said here that the site doesn't do today.

| File | Job |
|---|---|
| `pages.ts` | Every address a stranger can be sent: its folder, title, one line and preview picture. Start here to change a preview |
| `front.tsx` | The plain address: what it is, the example, a door each, and the questions people ask |
| `try-it.tsx`, `try.ts` | The example: one fix, five balls to call, and the count again. Made up and marked MOCK. `try.ts` has its numbers |
| `my-shot.tsx` | A player with no coach setting their own shot and target. It makes a plan like a coach's with `solo` on it, so `player-link.tsx` shows them their own result, and never says to send it to a coach. If they do send it to one, `coached` in `plan.ts` makes it a player who needs a fix |
| `play.tsx`, `teams.tsx` | The players' page and the teams' page. The coaches' page is `app/coach/home.tsx` |
| `share.tsx` | The message to send a friend, a coach or a team, and the list of pages at the foot |
| `look.ts` | Widths, headings, and movement that plays once, or not at all with reduced motion |
| `boot.ts` | Runs on the static site before anything is drawn |
| `prerender.tsx` | Draws each page as HTML when the static site is built |

## Who sees what

| Address | What opens |
|---|---|
| `/` | The front page. A coach with players or teams on this phone gets their list. A player with a plan gets a way back to it at the top |
| `/#/about` | The front page, whoever it is |
| `/coach/`, `/play/`, `/team/` | A page each, to send to a coach, a player or a captain |
| `/plan/`, `/count/`, `/result/`, `/join/` | Nothing by themselves: each is where a kind of link can point, so a chat shows a preview that fits |
| `/drill/` | A [movement drill](../ghosting/README.md) a coach has sent |
| Anything after `#` | The same screen it always was, from any of these addresses |

The part of a link after `#` never reaches the site, so a chat can't see what kind of link it is. Without folders of their own, a player's plan and a coach's page would show the same preview. `boot.ts` moves a link opened in a folder to the plain address, where every screen lives, so what a phone has saved is found.

**These folders have to stay for good.** People keep links in their chats.

The app at http://localhost:3000/coach and the one-file preview have no folders, so there the pages are `#/coach`, `#/play` and `#/team`.

## Checks

```
JITI_JSX=1 JITI_ALIAS='{"@/":"'$PWD'/"}' node --import jiti/register --test app/front/*.test.ts
```

After changing a title or a picture's words in `pages.ts`, make the pictures again with `node scripts/coach-art.mjs`.
