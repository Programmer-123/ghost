# The store behind "Keep your players safe"

A coach who signs in gets one box on the server. Their phone locks everything before it sends it, so the server holds
something it can't open. It is **off** until `wrangler.jsonc` gives the site storage: every answer is then 404 `off`.
`saving` in `site/address.json` is what puts signing in on the page. To stop offering it, set only that to `false`:
once the storage is there, Cloudflare refuses a deploy that leaves its classes out of `wrangler.jsonc`, and won't go back
to a version from before.

| File | What it does |
|---|---|
| `keep.mjs` | What a device can ask for, under `/api/keep/`. Checks everything that arrives. |
| `book.mjs` | One coach's box: the newest version, one from each of the last 14 days, the pictures, and the list of ways in. |
| `door.mjs` | One way in: the box's key, locked with a secret the server never gets. |
| `gate.mjs` | Stops anybody making boxes without end. |
| `../worker.mjs` | Puts the three inside Cloudflare Durable Objects. The only file that needs Cloudflare. |
| `fake.mjs` | The same store on a laptop, for the tests here and in `app/keep/`. |

## What the server can and can't see

- **Can't:** a name, a count, a cue, a picture, how many players there are, or who the coach is. There is no email, no
  password and no cookie. Nobody here can open a box, and nobody can get a coach back in who has lost every way in.
- **Can:** how big a box is, how many pictures it has, when it was last saved and opened, and which kinds of way in it has.
- The box's name is a fingerprint (SHA-256) of a token only the coach's devices can work out, so a copy of the whole
  store wouldn't let anybody in either.
- An address asking for a **new** box is held in memory for an hour, to stop one place making thousands. It isn't written
  down.

## What goes, and when

| What | When |
|---|---|
| A player the coach removes | From the newest version at the next save; from the earlier ones after 14 days, or at once with `DELETE /api/keep/days` |
| A picture nothing points to | 14 days later, or at once the same way |
| A ten-minute link | When it is opened, or after ten minutes |
| The whole box and every way in | At once with `DELETE /api/keep/book`, or when nobody has opened it for two years |

Cloudflare itself can bring back what was in a Durable Object for up to 30 days. That is still locked.

## What a device can ask

Every request carries `Authorization: Bearer <token>`, 43 letters. Bodies and answers are JSON, except pictures. Errors
are `{ error }`.

| Ask | Answer |
|---|---|
| `GET /api/keep/book?since=4` | `{ version, book, missing }`. No `book` when 4 is still the newest. `missing` = pictures that never arrived. 404 `gone` |
| `PUT /api/keep/book` `{ was, book, pictures }` | `{ version, missing }`. `was` is the version it was made from, `null` for a new box. 409 `clash` when that isn't the newest: read, put together, save again |
| `DELETE /api/keep/book` | Everything gone |
| `GET` / `PUT /api/keep/pictures/<id>` | The locked bytes. 507 `full` at 100 MB |
| `GET /api/keep/days`, `GET /api/keep/days/<day>` | The days there is an earlier version from, and one of them |
| `DELETE /api/keep/days` | Clears those, and the pictures only they had |
| `GET /api/keep/doors` | `[{ name, kind, made }]`, the ways in that last |
| `PUT /api/keep/doors/<name>` `{ body, kind, minutes? }` | `kind` is `passkey`, `spare` or `device`; only `device` has minutes, and opens once |
| `DELETE /api/keep/doors/<name>` | Closes it |
| `GET /api/keep/door` | `{ body }`. The token is the door's own, not the box's |

429 `busy` or `gate`, and 503 `later`: nothing was lost, try again.

`who(request, env)` in `keep.mjs` is for the rest of the site, such as a payment: a fixed random-looking id for the
signed-in coach, or null. It opens nothing, and doesn't give away which box is theirs.

Give `keep()` a `leaving(id)` and it is asked before a coach's box is deleted. Unless it answers `{ ok: true }`, such as when a
payment couldn't be stopped, nothing is deleted and the coach is told to try again.

## Trying it

```
node --test site/keep/keep.test.mjs site/front-door.test.mjs
```

Needs Node 22.5 or newer, for its SQLite. Cloudflare's own test server (`wrangler dev`) has no EU to put things in, so it
needs `--var KEEP_ANYWHERE:yes`. Never set that on the real site: a box made in the EU isn't found without it.
