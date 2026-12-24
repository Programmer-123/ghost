# Keeping a coach's players on every device

A coach signs in once on each phone or laptop. Their players, counts and swing pictures, and what they say about
themselves (name, line, number, booking page, photo), are then the same on all of them, and safe if a browser clears itself or a phone is lost. Everything is locked on the device first, so the server
([`site/keep`](../../site/keep/README.md)) holds something it can't read.

It is **off** until `saving` is `true` in `site/address.json` and `wrangler.jsonc` has somewhere to save to. Off, none of
this is in the page. **Keep a copy** works either way, with no account.

## What the coach sees

| Screen | Where |
|---|---|
| Save my players, with a passkey or a spare key | `#/account`, from the players screen and the header |
| Add a phone or laptop: a link and a code to scan, good for ten minutes and one use | `#/account` |
| Bring back somebody from one of the last 14 days, close a way in, sign out, delete everything | `#/account` |
| Shut out every other device, spare key and link, after losing a phone | `#/account` |
| Opening a spare key or a ten-minute link | `#key=…`, `#add=…` |

A **passkey** is Face ID, Touch ID or a screen lock, and its password manager carries it to the coach's other devices.
Where a browser can't use one for this (Windows 10, some password managers), a **spare key** does the same job: a long
link to keep somewhere safe. There is no email and no password, so **a coach who loses every way in can't be let back
in**, and the screen says so before they start.

Nothing is called saved until the server has a way in as well as the players. A spare key made first is shown until the
coach says they've kept it, on another day too.

## The locks (`lock.ts`)

- One random 32-byte **master** per coach. Everything else comes from it with HKDF-SHA-256: the token the server knows the
  box by, the key for the players, the key for the pictures, the key that names pictures.
- AES-256-GCM, a fresh nonce each time, and each sealed thing says what it is (`book`, `picture <id>`, `door`), so one
  can't be passed off as another. The version number is inside the players' box, so the server can't swap versions quietly.
- A **way in** is the master, locked with a secret the server never gets: the passkey's own (WebAuthn PRF), or the one after
  `#` in a link. The browser never sends what follows `#`.
- A device that is signed in keeps the master, so **closing a way in doesn't sign it out**. "Shut out all the others" makes a
  new master, saves everything again under it, points the coach's passkey there, and then deletes the old box. Cut off
  anywhere, the next rounds finish it, and the passkey opens one box or the other all the way through.
- **Not hidden:** how big the box is, how many pictures it has, and when it was saved.
- **Not protected against:** somebody holding the unlocked phone, or a changed page on our own site. Whoever can change the
  site's code could read what is typed into it, as with any web page.

## Putting two devices together (`book.ts`)

Each device remembers the last version it saw. What changed here and what changed there since then are joined, player by
player and field by field. Counts from both are kept. The rules:

- **Nobody goes because they are missing.** Only the list of removed players removes anyone. A cleared browser gets everybody
  back instead of wiping them from the others.
- **Signing in takes nobody away**, from the new device or the others. Removals only count between devices that have met.
- Changed on one device and removed on another: removed. **Earlier days** still has them for 14 days.
- The same words changed on both before either could save: the last one to save wins.
- **The coach's own details** go the same way, one by one. A name they no longer use is remembered on every device, because
  their players' links still say it. An earlier day never brings a number or a photo back.
- An old tab that has never heard of a field can't delete it. **A new field on `Plan` must be added to `fields.ts`.**
  TypeScript stops the build until it is.
- Which player is open, a half-finished count and "copied" marks stay on the device.
- Made-up players never leave it.

## A round (`engine.ts`)

Read what the others saved, join it, store it here, save it, then send and fetch pictures. Every step can fail, or the
page can close, and the next round carries on. The server refuses a save made from an old version, and the round starts
again from the new one. Only one tab at a time does this. `start.ts` says when: on opening, a second and a half after a
change, back online, back in view, every two minutes while open, and when the page is closed.

| File | Job |
|---|---|
| `on.ts` | On or off |
| `lock.ts` | The locks |
| `book.ts`, `fields.ts` | What is saved, and joining two of them |
| `engine.ts` | A round, signing in, signing out, deleting |
| `disk.ts`, `row.ts` | Where this browser keeps it |
| `pass.ts` | Which coach this is, for a small page of ours without React |
| `api.ts` | Asking the server |
| `passkey.ts` | Making and asking for a passkey |
| `client.ts`, `start.ts` | The rest of the page's way to it, and when a round runs |
| `account.tsx`, `links.tsx`, `words.ts` | The screens, the link in the header, the sentences |

`../coach/touched.ts` is the one part other files know: the picture stores tell it what changed.

## Trying it

```
JITI_JSX=1 JITI_ALIAS='{"@/":"'$PWD'/"}' node --import jiti/register --test app/keep/*.test.ts
```
```
COACH_KEEP=on npm run build:coach && node site/keep/journey.mjs
```

The second plays a coach with a phone, a laptop and a third device in a real browser, with a passkey made in software.
**Not tried yet:** a real iPhone, Android phone or passkey, and Safari.
