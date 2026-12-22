# With no signal

Squash courts are often in basements. Once a phone has opened the site with a signal, every page opens, counts and saves without one. A new release still reaches everyone the next time they open the site.

## If something goes wrong: the switch

Change `switch.json` to `{ "on": false }` and let it go live like any other change. Every phone that opens the site with a signal then drops all the files the site kept, including the body tracker, and goes back to an ordinary website. Players, counts and pictures aren't in those files, so they stay. Change it back to `true` to start again.

A phone with no signal can't hear about the switch until it has one. Nothing can change that.

## How it works

| File | Job |
|---|---|
| `make.mjs` | The last step of the build. Lists every file with its fingerprint in `release.json`, and writes which release it is into each page |
| `worker.ts` | Becomes `sw.js`, the service worker. It answers for the site on the phone |
| `page.ts` | Runs on every page. Starts the worker, and changes a page left open to a newer release when nobody is using it |
| `off.ts` | What `sw.js` becomes when the switch is off |
| `names.ts` | What those have to agree on |
| `check.mjs`, `engines.mjs` | The checks, in Chromium and in WebKitGTK |

**The network is asked first.** The copy on the phone is only shown when the site can't be reached, says it's down, or hasn't answered in 3 seconds. So a phone with a signal never opens on an old page by mistake.

**A release is kept whole or not at all.** Each file is checked against its fingerprint. A signal that dies halfway leaves the last whole release, not a mix of two. If a new release can't be kept, for example because the phone is full, the page is shown straight from the site.

**A page left open changes by itself, but only when nothing is lost.** It waits while there's a count, a form, a video or a chosen file on the screen, or something the browser refused to save. Anything else that would be lost says so with `data-only-here`, as a live practice and its result do. It changes when someone comes back to the page or moves to another screen, once for each release.

**A new worker waits five seconds before it takes over.** The worker itself hardly ever changes. When it does, Safari's engine loses whatever a page asks for in the instant one replaces the other: the page hangs, or is left tied to a worker that no longer answers. A new one is found just after a page opens, or just as a page left open changes by itself, so it lets that finish first. If every page is closed before then, it takes over at once.

**A saved thing the browser refused is marked.** `noteKept` (`app/ghost/saving.ts`) puts `data-unsaved` on `<html>` while there is one, because the page then holds the only copy. Anything new that saves should call it.

What is never answered from the phone: `/api/`, `/pay/`, `/order/`, `/move/`, `release.json` and `sw.js`. What isn't kept ahead of time: the body tracker (45 MB), the pictures a chat shows for a link, and licences. The build stops if the rest goes over 2 MB, because every phone downloads it on its first visit.

A new page or script needs nothing here: the list is made from what's in the folder. A page in a folder needs `<base href="../">`.

## Checks

```
node site/offline/check.mjs
```

It builds the site, makes three made-up releases from it, and plays each check in both browsers at once, in about a minute. For Safari's engine it needs `apt-get install webkit2gtk-driver xvfb dbus-x11`, and says so if it's missing. `CHECK="slow line"` runs only the checks with those words in their name. GitHub runs all of them on every pull request into `main` or a release.

## What only a real iPhone can show

WebKitGTK is Safari's engine on Linux. It isn't Safari, and it isn't an iPhone. By hand, on a real one:

1. Open the site with a signal, wait ten seconds, and close it. Turn on aeroplane mode and open it again. Count ten balls, close Safari completely, and open it once more. The ten should be there.
2. Do the same from a player's link sent in WhatsApp.
3. After a release has gone live, open the site once with a signal and check that the change is there.
4. Open a player's link, count, tap **Put it on your Home Screen** and follow the steps. The icon should open that player's page with the count in it. Then do number 1 again from the icon. How this works is in [`app/install`](../../app/install/README.md).

Two things can't be promised. Safari clears what a site saved after seven days of using Safari without opening that site, and that takes the kept pages and the counts with it. A site added to the Home Screen is spared. Links opened inside another app's own browser, such as Instagram's, may not keep anything.
