# On a Home Screen

Anyone can put Regroove on their Home Screen and open it like an app. The screen that shows how is `#/app`. It's reached from a coach's players, a player's page, and the front page's question about signal.

## Android, and Chrome or Edge on a laptop

The browser offers it and `#/app` has one button. The icon opens the front page's address, which is the coach's players or the player's own practice. It shares everything with the browser, so nothing needs moving, and a link tapped in a chat can open in it.

## iPhone, iPad and Safari on a Mac

Apple has no button, so `#/app` gives the steps. Three things are different, and each has its answer here:

| On an iPhone | So |
|---|---|
| The Home Screen version has **its own storage**. It can't see what Safari saved | A player's icon is made from `#icon=…`, an address that holds their plans and counts. A coach saves a copy first and brings it back in the new one |
| **Links tapped in a chat open in Safari**, not in it | It has a **Paste a link** button, which takes the whole message |
| **Deleting the icon deletes what it kept** ("Deleting this bookmark will also delete its data") | The coach's copy says so, and a player's counts are with the coach once they're sent |
| It has to be **opened once with a signal** before it works without one | The last step says so |

There's no manifest on Apple's devices (`../front/boot.ts`), because with one the icon would open the front page and not the address it was made from. Both were tried in Apple's iPhone simulator (iOS 27.2, 22 December 2026): without a manifest the icon opened the whole address, all 600 characters after the `#`, and with one it lost them.

A coach's icon is made from `#/app` itself, so opened from an icon that address goes straight to their players (`../front/boot.ts`). A plan is kept as soon as it's pasted, because the chat's link never opens in here.

A player's icon opens the same address every day. So each time, `fromIcon` puts what it holds with what's already there: nothing is added twice, anyone who took themselves off stays off, and the coach's newer words win over the icon's old ones.

| File | Job |
|---|---|
| `where.ts` | Apple or not, and opened from a Home Screen or not |
| `phone.ts` | Which way to add it, the browser's own offer, and whether there's signal |
| `carry.ts` | What an icon carries, and finding a link in a pasted message |
| `add.tsx` | `#/app`, and the quiet link to it |
| `app-home.tsx` | What it opens on for someone with no players of their own |
| `paste-link.tsx`, `no-signal.tsx` | The paste button, and the line while there's no signal |

The manifest and the tags an iPhone reads are written by `scripts/build-coach-site.mjs`, and the icons by `node scripts/coach-art.mjs --icons`.

## Checks

```
JITI_JSX=1 JITI_ALIAS='{"@/":"'$PWD'/"}' node --import jiti/register --test app/install/*.test.ts
```
```
CHECK="icon" node site/offline/check.mjs
```
