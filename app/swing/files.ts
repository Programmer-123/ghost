// The body tracker's own files, fetched from this site and kept on the phone, so only the first body check downloads
// them. They are kept in the browser's Cache Storage, because a browser's ordinary cache may drop files this big.
//
//   await getReady(onSent, stop)   downloads and keeps whatever is missing, without opening a clip
//   await isReady()                whether it is all kept already
//
// Everything is in one cache, called KEPT_IN, and that is the only copy: 46 MB of it. Each file is under the full
// address the page asks for it by, with its right content type, so a service worker can answer for tracker/ files with
// caches.match(request). It must not put them in a cache of its own, and must leave caches whose names start with
// "regroove-tracker-" alone when it clears up. This file clears away old ones.
//
// What the browser itself asks for: the tracker puts the loader in the page as <script src crossorigin>, which a service
// worker sees. Everything else is asked for here, with fetch, and handed to the tracker as a blob, which it doesn't.
//
// The model comes in pieces of about 4 MB. The site's host sends whole files only (asked for part of one, it sends all
// of it), so a dropped connection loses the piece it was on and the ones that arrived are kept. The pieces also stay as
// Blobs, which the browser holds outside the page's own memory.
//
// Every name has the file's fingerprint in it (tracker-files.json, checked by scripts/build-coach-site.mjs), so what is
// kept can never be the wrong version.

import FILES from "./tracker-files.json";
import { ClipError, Stopped, orStop } from "./trouble";

/** One file to fetch: its size here, and the size it is sent at where the host squeezes it on the way. */
export type Piece = { url: string; bytes: number; sent: number; type: string };

/** The model's pieces, as the build cuts them. */
export function piecesOf({ file, bytes, pieces }: { file: string; bytes: number; pieces: number }): Piece[] {
  const each = Math.ceil(bytes / pieces);
  return Array.from({ length: pieces }, (_, i) => {
    const size = Math.min(each, bytes - i * each);
    return { url: `${file}.${i}.bin`, bytes: size, sent: size, type: "application/octet-stream" };
  });
}
export const LOADER: Piece = { url: FILES.loader.file, bytes: FILES.loader.bytes, sent: FILES.loader.sent, type: "text/javascript" };
export const WASM: Piece = { url: FILES.wasm.file, bytes: FILES.wasm.bytes, sent: FILES.wasm.sent, type: "application/wasm" };
export const MODEL = piecesOf(FILES.model);
const ALL = [LOADER, WASM, ...MODEL];
/** What the first download costs a coach's data, in MB. */
export const DOWNLOAD_MB = Math.round(ALL.reduce((n, p) => n + p.sent, 0) / 1e6);

/**
 * Whether the tracker is on the phone now: kept, or there was no room for it, or the browser keeps nothing for a page
 * (some private windows). The last two still work with a signal, by downloading it again each time.
 */
export type Kept = "kept" | "no-room" | "not-allowed";

/** What fetching needs from the browser, so files.test.ts can stand in for it. */
export type Net = {
  get: (url: string, stop: AbortSignal) => Promise<Response>;
  /** Null where the browser keeps nothing for a page (some private windows). */
  kept: Pick<Cache, "match" | "put" | "delete"> | null;
  /** Waits before trying again: this long, or until the phone is back online. */
  rest: (ms: number) => Promise<void>;
};
/** Waits between tries, ms. After the last one it gives up and says so. */
const TRIES = [1000, 2000, 4000, 8000, 15000];
/** A connection that sends nothing for this long is dropped, not slow. */
export const QUIET_MS = 20_000;
/** Pieces fetched at once. */
const AT_ONCE = 3;

const PREFIX = "regroove-tracker-";
/** The cache the tracker is kept in, named by its files' fingerprints. */
export const KEPT_IN = PREFIX + [LOADER.url, WASM.url, MODEL[0].url].map((u) => /-([0-9a-f]{8})\./.exec(u)?.[1]).join("-");

/** The browser's own fetch and cache. */
async function browserNet(): Promise<Net> {
  const kept = typeof caches === "undefined" ? null : await caches.open(KEPT_IN).catch(() => null);
  // An older tracker's files are never used again.
  if (kept) void caches.keys().then((all) => all.filter((k) => k.startsWith(PREFIX) && k !== KEPT_IN).forEach((k) => void caches.delete(k))).catch(() => {});
  return {
    kept,
    get: (url, signal) => fetch(url, { signal }),
    rest: (ms) => new Promise((ok) => {
      const done = () => { clearTimeout(timer); window.removeEventListener("online", done); ok(); };
      const timer = setTimeout(done, navigator.onLine === false ? 30_000 : ms);
      window.addEventListener("online", done);
    }),
  };
}

/** The address the browser itself asks for a file by. Off a page (the tests) it is left as it is. */
const full = (url: string) => (typeof document === "undefined" ? url : new URL(url, document.baseURI).href);

async function one(piece: Piece, net: Net, onSent: (n: number) => void, noRoom: () => void, stop?: AbortSignal, quiet = QUIET_MS): Promise<Blob> {
  const had = await net.kept?.match(full(piece.url)).then((r) => r?.blob()).catch(() => undefined);
  if (had?.size === piece.bytes) {
    onSent(piece.sent);
    return new Blob([had], { type: piece.type });
  }
  if (had) await net.kept?.delete(full(piece.url)).catch(() => {});
  for (let tries = 0; ; tries += 1) {
    if (stop?.aborted) throw new Stopped();
    const giveUp = new AbortController(), onStop = () => giveUp.abort();
    stop?.addEventListener("abort", onStop);
    let timer = setTimeout(onStop, quiet);
    try {
      const res = await net.get(full(piece.url), giveUp.signal);
      if (res.status === 404) throw new ClipError("outdated", piece.url);
      if (!res.ok || !res.body) throw new Error(`${piece.url}: ${res.status}`);
      const parts: Uint8Array<ArrayBuffer>[] = [], reader = res.body.getReader();
      let n = 0;
      for (;;) {
        const { done, value } = await reader.read();
        if (done) break;
        clearTimeout(timer);
        timer = setTimeout(onStop, quiet);
        parts.push(value);
        n += value.length;
        onSent(Math.min(1, n / piece.bytes) * piece.sent);
      }
      // A page put in the way by hotel Wi-Fi, or a connection cut without saying so, comes up the wrong size.
      if (n !== piece.bytes) throw new Error(`${piece.url}: ${n} bytes, not ${piece.bytes}`);
      const blob = new Blob(parts, { type: piece.type });
      // No room on the phone isn't a reason to stop: this body check runs from memory, and the caller is told.
      await net.kept?.put(full(piece.url), new Response(blob, { headers: { "content-type": piece.type, "content-length": String(n) } })).catch(noRoom);
      return blob;
    } catch (e) {
      if (stop?.aborted) throw new Stopped();
      if (e instanceof ClipError) throw e;
      if (tries >= TRIES.length) throw new ClipError("offline", e);
    } finally {
      clearTimeout(timer);
      stop?.removeEventListener("abort", onStop);
    }
    onSent(0);
    await net.rest(TRIES[tries]);
  }
}

/** Every piece, in order. `onSent` is told how many bytes have come and of how many, only while something has to be downloaded. */
export async function fetchAll(pieces: readonly Piece[], net: Net, onSent: (got: number, of: number) => void, stop?: AbortSignal, quiet?: number): Promise<{ files: Blob[]; kept: Kept }> {
  const files: Blob[] = [], got = pieces.map(() => 0), of = pieces.reduce((n, p) => n + p.sent, 0);
  const here = await Promise.all(pieces.map((p) => net.kept?.match(full(p.url)).then(Boolean).catch(() => false) ?? false));
  const say = () => { if (here.includes(false)) onSent(got.reduce((a, b) => a + b, 0), of); };
  // One piece failing for good stops the others, rather than leaving them running with nobody waiting.
  const all = new AbortController(), onStop = () => all.abort();
  stop?.addEventListener("abort", onStop);
  let nextUp = 0, kept: Kept = net.kept ? "kept" : "not-allowed";
  const worker = async () => {
    while (nextUp < pieces.length) {
      const i = nextUp++;
      files[i] = await one(pieces[i], net, (n) => { got[i] = n; say(); }, () => { kept = "no-room"; }, all.signal, quiet);
    }
  };
  try {
    if (stop?.aborted) throw new Stopped();
    say();
    await Promise.all(Array.from({ length: AT_ONCE }, worker));
    return { files, kept };
  } catch (e) {
    all.abort();
    throw e;
  } finally {
    stop?.removeEventListener("abort", onStop);
  }
}

// ---- in the browser -------------------------------------------------------------------------------------------------

type OnSent = (got: number, of: number) => void;
let going: { files: ReturnType<typeof fetchAll>; hear: Set<OnSent>; stop: AbortController } | null = null;

function begin() {
  const hear = new Set<OnSent>(), stop = new AbortController();
  const files = browserNet().then((net) => fetchAll(ALL, net, (got, of) => hear.forEach((h) => h(got, of)), stop.signal));
  files.catch(() => {}); // everyone waiting hears of it; this is for when they have all left
  return { files, hear, stop };
}

/** The tracker's files, kept or downloaded. One download, however many ask for it; it stops when the last of them does. */
export async function trackerFiles(onSent: OnSent = () => {}, stop?: AbortSignal): Promise<{ wasm: Blob; model: Blob; kept: Kept }> {
  if (stop?.aborted) throw new Stopped();
  const mine = (going ??= begin()), hear: OnSent = (got, of) => onSent(got, of);
  mine.hear.add(hear);
  try {
    const { files: [, wasm, ...model], kept } = await orStop(mine.files, stop);
    return { wasm, model: new Blob(model), kept };
  } finally {
    mine.hear.delete(hear);
    if (!mine.hear.size) {
      mine.stop.abort();
      if (going === mine) going = null;
    }
  }
}

/**
 * Downloads and keeps the tracker without opening a clip, so a body check can start where there's no signal. `onSent`
 * is told bytes come and bytes in all, and isn't called when it is all kept already. Aborting `stop` pauses it: it throws
 * Stopped, the pieces that arrived stay, and calling again carries on from them. A failure is a ClipError: "offline"
 * after about half a minute of trying, "outdated" when the page is older than the site. It gives back whether the
 * tracker is now kept, because a phone with no room finishes the download with nothing to show for it.
 */
export async function getReady(onSent?: OnSent, stop?: AbortSignal): Promise<Kept> {
  return (await trackerFiles(onSent, stop)).kept;
}

/** Whether every one of the tracker's files is kept on this phone already. */
export async function isReady(): Promise<boolean> {
  if (typeof caches === "undefined") return false;
  try {
    // Asked for by name first: opening a cache makes it, and asking shouldn't.
    if (!(await caches.has(KEPT_IN))) return false;
    const kept = await caches.open(KEPT_IN);
    return (await Promise.all(ALL.map((p) => kept.match(full(p.url))))).every(Boolean);
  } catch {
    return false;
  }
}
