// The service worker: what lets the site open, count and save with no signal, once it has been opened with one.
//
// Three rules, because a phone stuck on an old copy can't be fixed by a new release:
//   1. A page is always asked for from the network first. The kept copy is only for when there's no answer in time.
//   2. A release is kept whole or not at all: every file is checked against its fingerprint before any of it is used. So a
//      phone never shows a new page with half its scripts, and a signal that dies halfway leaves the last whole one.
//   3. It knows nothing about any one release. release.json lists the files, so this script hardly ever changes, and one
//      that has slept through ten releases still picks up the eleventh.
// If the site answers but the release can't be kept (no room, or two releases caught mid-swap), the page goes through
// untouched, as if there were no worker. The one exception is a release whose scripts aren't all there: that is no signal.
//
// It never reads, sends or clears anything a coach or a player has saved, and leaves /api/ alone.

import { OURS, SITE_CACHE, TRACKER_CACHE, idOf, type Answer, type Ask, type Off, type Release } from "./names";

// TypeScript's types for a page and for a worker can't be used in one project, so these are the few used here.
type Later = Event & { waitUntil: (p: Promise<unknown>) => void };
type Asked = Later & { request: Request; respondWith: (r: Promise<Response>) => void };
type Page = { postMessage: (m: Answer) => void };
declare const self: {
  registration: { scope: string };
  location: Location;
  clients: { claim: () => Promise<void>; matchAll: (o: { includeUncontrolled: boolean }) => Promise<Page[]> };
  skipWaiting: () => Promise<void>;
  addEventListener: ((on: "install" | "activate", run: (e: Later) => void) => void) & ((on: "fetch", run: (e: Asked) => void) => void) & ((on: "message", run: (e: Later & { data: unknown }) => void) => void);
};

/** How long an open waits for the network before the kept copy is shown. The newer one goes on arriving behind it. */
const WAIT_MS = 3000;
/** How long a new worker waits before it takes over from the last one. Safari's engine loses whatever is asked for in the
 *  instant one replaces the other: the page hangs, or is left with a worker that no longer answers. A new one is only ever
 *  found by a page that has just opened, or is about to change itself for a newer release, so it lets that finish first. */
const SETTLE_MS = 5000;
/** Old releases left on the phone, for a tab that was opened under one and still has parts to fetch. */
const LEAVE = 5;

/** Never answered from the phone: other people's data, money, and the move from the old address. */
const ONLINE_ONLY = /^(api|pay|order|move)(\/|$)/;
/** A picture or a PDF opened in a tab of its own. The browser asks for it as it asks for a page, but it isn't one, and
 *  reading it as one would spoil it. */
const NOT_A_PAGE = /\.(?!html$)\w+$/;

/** The phone couldn't reach the site, or not all of it, as opposed to the site saying something unexpected. */
class NoSignal extends Error {}
class SwitchedOff extends Error {}

type Kept = Release & { at: number };
const at = (path: string) => new URL(path, self.registration.scope).href;
const fileKey = (hash: string) => at(`kept/file/${hash}`);
const pageKey = (id: string, path: string) => at(`kept/page/${id}/${path}`);
const listKey = (id: string) => at(`kept/release/${id}`);

const read = (key: string) => caches.match(key, { cacheName: SITE_CACHE });

/** Asks the site itself, never a copy the browser has decided is fresh enough. */
const get = (path: string, cache: RequestCache = "no-cache") =>
  fetch(at(path), { cache }).catch((e: unknown) => {
    throw new NoSignal(String(e));
  });

/** Everything one release has in the cache. */
const keysOf = (r: Release) => [listKey(r.id), ...Object.values(r.files).map(fileKey), ...r.pages.map((p) => pageKey(r.id, p))];

/** The releases whole on this phone, newest first. Remembered while this worker is awake. */
let known: Promise<Kept[]> | null = null;
const kept = () =>
  (known ??= (async () => {
    if (!(await caches.has(SITE_CACHE))) return []; // opening it would make it again, after the off switch
    const cache = await caches.open(SITE_CACHE);
    const here = new Set((await cache.keys()).map((k) => k.url));
    const lists = [...here].filter((k) => k.startsWith(listKey("")));
    const all = await Promise.all(lists.map(async (k) => (await (await cache.match(k))?.json()) as Kept | undefined));
    // Counted, not taken on trust: one page missing here is a page that won't open on court.
    return all.filter((r): r is Kept => r !== undefined && keysOf(r).every((k) => here.has(k))).sort((a, b) => b.at - a.at);
  })().catch((e: unknown) => {
    known = null;
    throw e;
  }));

const hex = (b: ArrayBuffer) => [...new Uint8Array(b)].map((n) => n.toString(16).padStart(2, "0")).join("");

/** Only what the page needs again: a copy that says it was squeezed for the journey can't be read back. */
function copyOf(res: Response, body: BodyInit) {
  const headers = new Headers(res.headers);
  for (const h of ["content-encoding", "content-length", "vary"]) headers.delete(h);
  return new Response(body, { headers });
}

/** Safari's engine can keep the name of something it has lost, after a first visit that was cut short. It can't be read, and
 *  writing over it does nothing. So the name goes first. */
async function store(cache: Cache, key: string, res: Response) {
  await cache.delete(key);
  await cache.put(key, res);
}

/** One at a time, across this worker and the one replacing it, so a tidy-up never takes a file still being gathered. */
const alone = <T>(run: () => Promise<T>): Promise<T> => (navigator.locks ? (navigator.locks.request("regroove-keep", run) as Promise<T>) : run());

/** Gets the newest release whole on to the phone and says which it is. What has already arrived isn't fetched again. */
function keep(want?: string): Promise<string> {
  return alone(async () => {
    const answer = await get("release.json", "no-store");
    if (!answer.ok) throw new Error(`release.json: ${answer.status}`);
    const release = (await answer.json()) as Release | Off;
    if (!release.on) throw new SwitchedOff();
    if (want && release.id !== want) throw new Error("the page and the list are from two releases");
    known = null;
    if ((await kept())[0]?.id === release.id) return release.id;
    const cache = await caches.open(SITE_CACHE);
    await Promise.all([
      ...Object.entries(release.files).map(async ([path, hash]) => {
        if (await cache.match(fileKey(hash))) return;
        const res = await get(path);
        // While a release is going live its page can be there before its scripts. Without them the page is no use to anyone.
        if (!res.ok && /\.(js|css)$/.test(path)) throw new NoSignal(`${path} isn't there yet: ${res.status}`);
        const body = await res.arrayBuffer().catch((e: unknown) => {
          throw new NoSignal(String(e));
        });
        if (!res.ok || hex(await crypto.subtle.digest("SHA-256", body)) !== hash) throw new Error(`${path} isn't the one in the list`);
        await store(cache, fileKey(hash), copyOf(res, body));
      }),
      ...release.pages.map(async (path) => {
        if (await cache.match(pageKey(release.id, path))) return;
        const res = await get(path);
        const html = await res.text().catch((e: unknown) => {
          throw new NoSignal(String(e));
        });
        if (!res.ok || idOf(html) !== release.id) throw new Error(`/${path} is from another release`);
        await store(cache, pageKey(release.id, path), copyOf(res, html));
      }),
    ]);
    await store(cache, listKey(release.id), Response.json({ ...release, at: Date.now() } satisfies Kept)); // last, so a list means all of it
    known = null;
    if ((await kept())[0]?.id !== release.id) throw new Error("not all of it stayed on the phone");
    await tidy(cache);
    return release.id;
  });
}

async function tidy(cache: Cache) {
  const all = await kept();
  const stay = all.slice(0, LEAVE + 1);
  const wanted = new Set(stay.flatMap(keysOf));
  await Promise.all((await cache.keys()).filter((k) => !wanted.has(k.url)).map((k) => cache.delete(k)));
  known = Promise.resolve(stay);
}

async function tell(answer: Answer) {
  for (const page of await self.clients.matchAll({ includeUncontrolled: true })) page.postMessage(answer);
}

/** A page: the site's own answer, or the kept copy when none comes. */
async function open(e: Asked, path: string): Promise<Response> {
  const have = (await kept().catch(() => []))[0] as Kept | undefined;
  const folder = have && !have.pages.includes(path) && have.pages.includes(`${path}/`); // typed without its last "/"
  const spare = async () => {
    if (folder) return Response.redirect(at(`${path}/`));
    return have && (await read(pageKey(have.id, path)).catch(() => undefined));
  };
  let answered = false;
  const fresh = (async () => {
    const res = await fetch(e.request).catch((x: unknown) => {
      throw new NoSignal(String(x));
    });
    if (res.status >= 500 || res.status === 429) throw new NoSignal(`the site said ${res.status}`);
    if (!have || !res.ok) return res;
    const html = await res.text().catch((x: unknown) => {
      throw new NoSignal(String(x));
    });
    // In one piece, so none of it still has to come through this worker if a newer one takes over now.
    const whole = copyOf(res, html);
    const id = idOf(html);
    if (!id || id === have.id) return whole;
    // A new release. Its page is only shown once the rest of it is here too.
    try {
      await keep(id);
      if (answered) await tell({ regroove: "kept", id });
    } catch (x) {
      if (x instanceof NoSignal) throw x;
    }
    return whole;
  })();
  e.waitUntil(fresh.catch(() => {}));
  if (!have) return fresh;
  const late = new Promise<null>((done) => setTimeout(() => done(null), WAIT_MS));
  const first = await Promise.race([fresh.catch(() => null), late]);
  answered = true;
  return first ?? (await spare()) ?? fresh;
}

/** A script, style, font or picture. Its name or its fingerprint pins what is in it, so the phone's own copy is right. */
async function file(request: Request, path: string): Promise<Response> {
  try {
    for (const r of await kept()) {
      const got = r.files[path] && (await read(fileKey(r.files[path])));
      if (got) return got;
    }
  } catch {
    // a phone that won't open its cache still has the network
  }
  return fetch(request);
}

async function trackerFile(request: Request): Promise<Response> {
  try {
    for (const name of await caches.keys()) {
      const got = name.startsWith(TRACKER_CACHE) && (await (await caches.open(name)).match(request, { ignoreVary: true }));
      if (got) return got;
    }
  } catch {
    // as above
  }
  return fetch(request);
}

// The wait isn't part of installing. So if every page is closed first, the new one is ready and takes over then.
self.addEventListener("install", (e) => e.waitUntil(keep().then(() => void setTimeout(() => void self.skipWaiting(), SETTLE_MS))));
self.addEventListener("activate", (e) =>
  e.waitUntil(
    (async () => {
      for (const name of await caches.keys()) if (name.startsWith(OURS) && !name.startsWith(TRACKER_CACHE) && name !== SITE_CACHE) await caches.delete(name);
      await self.clients.claim(); // so the parts of a page already open are answered from here too
    })(),
  ),
);
self.addEventListener("fetch", (e) => {
  const { request } = e;
  const url = new URL(request.url);
  const root = new URL(self.registration.scope).pathname;
  if (request.method !== "GET" || url.origin !== self.location.origin || !url.pathname.startsWith(root) || request.headers.has("range")) return;
  const path = url.pathname.slice(root.length);
  if (ONLINE_ONLY.test(path) || path === "sw.js" || path === "release.json") return;
  if (request.mode === "navigate" && !NOT_A_PAGE.test(path)) return e.respondWith(open(e, path));
  e.respondWith(path.startsWith("tracker/") ? trackerFile(request) : file(request, path));
});
self.addEventListener("message", (e) => {
  if ((e.data as Ask | null)?.regroove !== "look") return;
  e.waitUntil(
    keep().then(
      (id) => tell({ regroove: "kept", id }),
      (x: unknown) => (x instanceof SwitchedOff ? tell({ regroove: "off" }) : undefined), // no signal: the page asks again
    ),
  );
});
