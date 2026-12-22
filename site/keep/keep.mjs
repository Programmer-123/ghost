// What a signed-in device can ask for, under /api/keep/. Every request but one carries the box's own token, a secret made
// from the coach's key on their device; the server only ever keeps its fingerprint, as the box's name. The other is
// /api/keep/door, which carries a door's token the same way. There are no accounts, names, emails or cookies here, and
// nothing that arrives can be read: README.md has the whole list.

import { LIMITS } from "./book.mjs";

const TOKEN = /^Bearer ([\w-]{43})$/;
const SECRET = /^[\w-]{43}$/;
const NAME = /^[0-9a-f]{64}$/; // a door's name, as the device works it out
const PICTURE = /^[\w-]{22}$/;
const LOCKED = /^[A-Za-z0-9_-]+$/;
const KINDS = ["passkey", "spare", "device"];
const LONGEST_MINUTES = 60;

const HEADERS = { "cache-control": "no-store", "x-content-type-options": "nosniff", "referrer-policy": "no-referrer" };
const json = (status, body) => new Response(JSON.stringify(body), { status, headers: { ...HEADERS, "content-type": "application/json" } });
const no = (status, error) => json(status, { error });

const hex = (bytes) => Array.from(new Uint8Array(bytes), (b) => b.toString(16).padStart(2, "0")).join("");
/** What a token's holder is called here. A copy of everything the server has wouldn't let anybody in. */
export const nameOf = async (token) => hex(await crypto.subtle.digest("SHA-256", new TextEncoder().encode(token)));

/**
 * For anything else on the site that needs to know it is the same coach, such as a payment: { id }, or null when nobody
 * is signed in. The id stays the same for as long as the box does, opens nothing, and can't be matched to the box by
 * somebody who has a copy of the store.
 */
export async function who(request, env) {
  const token = elsewhere(request) ? null : tokenOf(request);
  const store = token && storeOf(env);
  if (!store || (await store.book(await nameOf(token)).ask("has")) !== true) return null;
  return { id: await idOf(token) };
}
const idOf = async (token) => (await nameOf(`who ${token}`)).slice(0, 32);
const tokenOf = (request) => TOKEN.exec(request.headers.get("authorization") ?? "")?.[1] ?? null;
/** Only our own page, in a browser that says where a request comes from. */
const elsewhere = (request) => ![null, "same-origin"].includes(request.headers.get("sec-fetch-site"));

/** What was sent, or null when it is more than `most` bytes. */
async function sent(request, most) {
  if (Number(request.headers.get("content-length") ?? 0) > most) return null;
  const body = await request.arrayBuffer();
  return body.byteLength > most ? null : body;
}
async function sentJson(request, most) {
  const body = await sent(request, most);
  try {
    const v = body && JSON.parse(new TextDecoder().decode(body));
    return v && typeof v === "object" ? v : null;
  } catch {
    return null;
  }
}

/**
 * `find` finds the three kinds of object by name: { book(name), door(name), gate() }. Or null when the site isn't set up
 * to keep anything, and then every answer is 404. Whatever goes wrong in here, no page is touched by it.
 * `leaving(id)` is asked before a coach's box is deleted, with the id `who` gives them, so that a payment can be stopped
 * first, and `moving(from, to)` when a coach changes their key, and that id with it, so that a payment can go along.
 * Unless they answer { ok: true } nothing is deleted.
 */
export async function keep(request, find, { leaving, moving } = {}) {
  try {
    const store = find();
    return store ? await answer(request, store, { leaving, moving }) : no(404, "off");
  } catch (e) {
    // Busy, or Cloudflare's own limits: nothing was lost on the device, which tries again.
    return no(e instanceof Busy ? 429 : 503, e instanceof Busy ? "busy" : "later");
  }
}
class Busy extends Error {}

async function answer(request, store, { leaving, moving }) {
  if (elsewhere(request)) return no(403, "elsewhere");
  const url = new URL(request.url);
  const [what, which, ...rest] = url.pathname.replace(/^\/api\/keep\//, "").split("/");
  const token = tokenOf(request);
  if (!token || rest.length) return no(token ? 404 : 401, token ? "what" : "who");
  const name = await nameOf(token);
  const is = (method, path, more = false) => request.method === method && what === path && Boolean(which) === more;

  if (is("GET", "door")) {
    const body = await store.door(name).take();
    return body === null ? no(404, "gone") : json(200, { body });
  }

  const box = store.book(name);
  const ask = async (...question) => {
    const got = await box.ask(...question);
    if (got === "busy") throw new Busy();
    return got;
  };

  if (is("GET", "book")) {
    const got = await ask("read", Number(url.searchParams.get("since") ?? NaN));
    return got ? json(200, got) : no(404, "gone");
  }
  if (is("PUT", "book")) {
    const v = await sentJson(request, LIMITS.book + 200_000);
    if (!v) return no(413, "size");
    const { was, book, pictures } = v;
    const fine = (was === null || (Number.isInteger(was) && was > 0)) && typeof book === "string" && LOCKED.test(book) && Array.isArray(pictures) && pictures.length <= LIMITS.named && pictures.every((p) => typeof p === "string" && PICTURE.test(p));
    if (!fine) return no(400, "what");
    if (book.length > LIMITS.book) return no(413, "size");
    if (was === null && !(await ask("has")) && !(await store.gate().let(request.headers.get("cf-connecting-ip") ?? ""))) return no(429, "gate");
    const done = await ask("write", { name, was, book, pictures });
    if (done.gone) return no(404, "gone");
    return done.clash ? json(409, { error: "clash", version: done.clash }) : json(200, done);
  }
  if (is("DELETE", "book")) {
    if (leaving && (await ask("has")) && !(await leaving(await idOf(token)))?.ok) return no(503, "later");
    await ask("erase");
    return json(200, {});
  }
  // The coach has a new key, and everything is saved again under it: this box goes, and every device that only knows
  // the old key is shut out.
  if (is("POST", "move")) {
    const to = (await sentJson(request, 2000))?.to;
    if (typeof to !== "string" || !SECRET.test(to) || to === token) return no(400, "what");
    if ((await store.book(await nameOf(to)).ask("has")) !== true) return no(409, "what");
    if (moving && (await ask("has")) && !(await moving(await idOf(token), await idOf(to)))?.ok) return no(503, "later");
    await ask("erase");
    return json(200, {});
  }

  if (what === "pictures" && which && PICTURE.test(which)) {
    if (request.method === "GET") {
      const body = await ask("picture", which);
      return body ? new Response(body, { headers: { ...HEADERS, "content-type": "application/octet-stream" } }) : no(404, "gone");
    }
    if (request.method === "PUT") {
      const body = await sent(request, LIMITS.picture);
      if (!body?.byteLength) return no(body ? 400 : 413, body ? "what" : "size");
      const done = await ask("putPicture", which, body);
      return done === "ok" ? json(200, {}) : no(done === "gone" ? 404 : 507, done);
    }
  }

  if (is("GET", "days")) {
    const days = await ask("days");
    return days ? json(200, { days }) : no(404, "gone");
  }
  if (is("DELETE", "days")) return (await ask("forget")) ? json(200, {}) : no(404, "gone");
  if (is("GET", "days", true)) {
    const book = await ask("day", Number(which));
    return book ? json(200, { book }) : no(404, "gone");
  }

  if (is("GET", "doors")) {
    const doors = await ask("doors");
    return doors ? json(200, { doors }) : no(404, "gone");
  }
  if (what === "doors" && which && NAME.test(which)) {
    if (request.method === "PUT") {
      const v = await sentJson(request, 2000);
      const minutes = v?.minutes ?? null;
      const fine = v && KINDS.includes(v.kind) && typeof v.body === "string" && LOCKED.test(v.body) && v.body.length <= 200 && (minutes === null ? v.kind !== "device" : v.kind === "device" && Number.isInteger(minutes) && minutes > 0 && minutes <= LONGEST_MINUTES) && (v.token === undefined || (typeof v.token === "string" && SECRET.test(v.token)));
      if (!fine) return no(400, "what");
      // In the box's list first: a door that is on the list and isn't there does no harm, one that is there and not on
      // the list could never be closed.
      const added = await ask("addDoor", which, v.kind, minutes);
      if (!added) return no(404, "gone");
      if (added.full) return no(409, "doors");
      // Whoever can open a door may point it at their new box, so that a coach's passkey is never without one.
      const own = v.token !== undefined && (await nameOf(v.token)) === which;
      return (await store.door(which).put({ book: name, body: v.body, until: added.until, once: minutes !== null, own })) ? json(200, {}) : no(409, "taken");
    }
    if (request.method === "DELETE") {
      const done = await ask("dropDoor", which);
      return done === "ok" ? json(200, {}) : no(done === "last" ? 409 : 404, done);
    }
  }
  return no(404, "what");
}

/** Finds the objects by name, or null where the site has none (wrangler.jsonc). They are kept in the EU. */
export function storeOf(env) {
  if (!env.KEEP_BOOKS || !env.KEEP_DOORS || !env.KEEP_GATE) return null;
  const at = (kind) => {
    const here = env.KEEP_ANYWHERE ? kind : kind.jurisdiction("eu"); // Cloudflare's test server on a laptop has no EU
    return (name) => here.get(here.idFromName(name));
  };
  return { book: at(env.KEEP_BOOKS), door: at(env.KEEP_DOORS), gate: () => at(env.KEEP_GATE)("all") };
}
