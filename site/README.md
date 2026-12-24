# site

The public website, which customers know as Regroove (Ghost is the project and the code): the front page, a page each for coaches, players and teams, and the coach's and player's screens, at their own web address, the terms, the privacy notice, and the move from the old GitHub address. GitHub doesn't allow a business to run on Pages, so the site has to live here before anyone pays.

| File | Job |
|---|---|
| `address.json` | The old address, the new one, whether the move has happened, and whether coaches can save their players here (`saving`) |
| `build.mjs` | Builds `out/coach/` for the new address, or `out/old/` for the old one with `--old` |
| `pages.mjs`, `site.css` | Turns the words into plain pages, in the coach page's look |
| `headers.mjs` | What is sent beside each file: the page's security policy, and which files a phone may keep |
| `legal/*.md` | The words of the terms and the privacy notice. A draft: no solicitor has read them. Lines that start with `[keep]` are for when coaches can save their players, `[no keep]` for when they can't, and `saved.md` goes where it says `[saved]` |
| `move/send.ts` | The old address: sends every link on, and offers one tap to bring what this browser saved |
| `move/receive.ts` | The new address's `/move/`: takes it in |
| `move/saved.ts` | What is saved, and how two browsers' worth are joined. No page, so it has tests |
| `pay/` | Taking payments. Switched off: [pay/README.md](pay/README.md) |
| `offline/` | What lets the site open, count and save with no signal, and the switch that turns it off: [offline/README.md](offline/README.md) |
| `check.mjs` | Plays the whole move in a browser, with made-up players |

Nothing under `app/coach` or `app/front` is changed by any of this. `build.mjs` runs their own build, then adds the pages beside them and one line of links under each. A wrong address gets `404.html` (`not_found_handling` in `wrangler.jsonc`).

## The seller's details

UK law wants the seller's name, address and email on the site. They are typed into the host's build settings, never into this public repository: `SELLER_NAME`, `SELLER_ADDRESS`, `SELLER_EMAIL`, and `SELLER_ICO` once there is an ICO number. Without the first three the site builds with no terms pages and no links to them, and `/privacy/` is `legal/kept.md`: what stays on the phone, which needs no seller. They can be set one at a time, in this order: with `SELLER_EMAIL`, `/privacy/` says where to write. With `SELLER_NAME` as well, it says who runs Regroove. `SELLER_ADDRESS` brings the terms. In any other order the build stops. If the page ever uploads anything, change `kept.md` and `privacy.md` in the same pull request.

In `legal/`, a line that starts with `[pay]` is only there once payments are live, `[no pay]` only until then, `[keep]` only when coaches can save their players, `[no keep]` only when they can't, and `[email]` only when there is an address to write to.

## Hosting on Cloudflare

`wrangler.jsonc` says what to serve: plain files, with `front-door.mjs` in front of the pages. It sends `http://` and `www` to https://getregroove.com, because a browser keeps a coach's saved players apart for each of them. It also tells Cloudflare not to add its visitor counter, so the privacy notice stays true. Cloudflare's free plan allows 100,000 pages a day through it.

In Cloudflare, make a Worker called `ghost` from this repository and set:

| Setting | Value |
|---|---|
| Build command | empty: `wrangler.jsonc` runs `node site/build.mjs` before each deploy |
| Deploy command | `npx wrangler deploy` (already there) |
| Production branch | `main`. Cloudflare builds other branches too, as a check: they get no address |
| Build variables | the seller's details above |

Cloudflare builds with Node 24. The site has been built with Node 22 here.

## Moving, in order

1. Done: the web address is getregroove.com, bought at Cloudflare. It is in `address.json` as `new` and in `wrangler.jsonc` as a route, and the build stops if the two don't agree.
2. Check the new address: the page, a link made on it, the terms, and that `/move/` says there is nothing to bring.
3. Done: `moved` is `true`, so the "Coach site" workflow puts the page that sends people on at the old address.
4. Keep the old address answering for good, because players keep links in their chats. If this repository goes private on a free GitHub account, Pages stops and the old address goes dead. Before that, put `out/old/` in a folder called `ghost` in a public repository called `programmer-123.github.io`, which answers at the same address.

## How a coach's players get across

A browser keeps saved things apart for each address, so a new address starts empty. When the old page finds players or counts, one tap opens `/move/` in a new tab, and the two pages talk inside the browser. Nothing goes to a server. The new page listens to the old address only, reads what comes with the same checks as "Bring back a copy", saves it, reads it back, and only then says it's done. The old browser's copy is never deleted. If the new tab is blocked, the coach can save the copy as a file, and a player's link carries their counts by itself.

## Checks

```
JITI_JSX=1 JITI_ALIAS='{"@/":"'$PWD'/"}' node --import jiti/register --test site/move/*.test.ts site/pay/*.test.ts
```

```
node --test site/*.test.mjs site/pay/*.test.mjs
```

```
node site/check.mjs
```

```
node site/offline/check.mjs
```

The last two need a Playwright browser, or `CHROMIUM=/path/to/chromium`. `site/check.mjs` checks Chromium only. `site/offline/check.mjs` also checks Safari's engine where WebKitGTK is installed. Safari on an iPhone has to be tried by hand.
