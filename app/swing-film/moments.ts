// The pictures of one swing that a before and after film is made from: about a second of the video round the hit, cut
// to the player. Kept in this browser's own database like the body check they belong to, never uploaded, and never in
// "Keep a copy", where they'd make the file enormous.

import type { Clip } from "../swing/tracker";
import type { Side } from "../swing/store";
import { FROM, TO, figureOf, keepOf, type Moments } from "./layout";

/** At most this many pictures a second, the long side of each, and how long a slow phone may take over them. */
const RATE = 60, LONGEST = 1000, ENOUGH_MS = 20_000;
/** The swings kept at once. Each is about 5 MB, and the oldest goes first: a film already made has been sent. */
const MOST = 60;

type Film = { video: HTMLVideoElement; goTo: (ms: number) => Promise<void> };

/** Copies the pictures round one hit, one at a time. The video must still be open. */
export async function takeMoments(clip: Clip, at: number, about: Pick<Moments, "made" | "filmed" | "hand" | "forward">, film: Film): Promise<Moments | null> {
  const poses = clip.played.filter((p) => p.t >= at + FROM - 60 && p.t <= at + TO).map(({ t, p }) => ({ t: t - at, p }));
  const figure = figureOf(poses, clip.aspect);
  if (!figure) return null;
  const crop = keepOf(figure, clip.aspect), { videoWidth, videoHeight } = film.video;
  const from = { x: (crop.x / clip.aspect) * videoWidth, y: crop.y * videoHeight, w: (crop.w / clip.aspect) * videoWidth, h: crop.h * videoHeight };
  const scale = Math.min(1, LONGEST / Math.max(from.w, from.h));
  const canvas = document.createElement("canvas");
  canvas.width = Math.round(from.w * scale);
  canvas.height = Math.round(from.h * scale);
  const g = canvas.getContext("2d")!;
  g.imageSmoothingQuality = "high";
  const each = (1000 / clip.fps) * Math.max(1, Math.round(clip.fps / RATE)), took: { t: number; picture: Blob }[] = [];
  const wanted: number[] = [];
  for (let k = Math.ceil(FROM / each); k * each <= TO; k += 1) {
    const t = k * each;
    if (at + t >= 0 && at + t <= clip.seconds * 1000 - 1000 / clip.fps) wanted.push(t);
  }
  const started = performance.now();
  try {
    // Every other picture first. If the phone is slow, those are enough for a film and the ones between are left.
    for (const first of [true, false]) {
      for (const t of wanted.filter((w) => (Math.round(w / each) % 2 === 0) === first)) {
        if (!first && performance.now() - started > ENOUGH_MS) break;
        if (performance.now() - started > 2 * ENOUGH_MS) return null;
        await film.goTo(at + t);
        g.drawImage(film.video, from.x, from.y, from.w, from.h, 0, 0, canvas.width, canvas.height);
        const picture = await new Promise<Blob | null>((ok) => canvas.toBlob(ok, "image/jpeg", 0.82));
        if (!picture) return null;
        took.push({ t, picture });
      }
    }
  } finally {
    canvas.width = canvas.height = 0; // an iPhone counts it against the page until it's cleared
  }
  took.sort((a, b) => a.t - b.t);
  return took.length ? { ...about, aspect: clip.aspect, crop, times: took.map((x) => x.t), pictures: took.map((x) => x.picture), poses } : null;
}

// ---- kept on this phone ---------------------------------------------------------------------------------------------

type Row = Omit<Moments, "pictures"> & { pictures: ArrayBuffer[] };
const key = (id: string, side: Side) => `${id}:${side}`;
/** What the browser wouldn't keep, for as long as the page is open. */
const spare = new Map<string, Moments>();

async function ask<T>(mode: IDBTransactionMode, what: (s: IDBObjectStore) => IDBRequest<T>): Promise<T> {
  // Opened for each question: they are rare, and an iPhone can drop a connection that is left open.
  const db = await new Promise<IDBDatabase>((ok, fail) => {
    const asked = indexedDB.open("ghost.coach.film", 1);
    asked.onupgradeneeded = () => asked.result.createObjectStore("film").createIndex("made", "made");
    asked.onsuccess = () => ok(asked.result);
    asked.onerror = asked.onblocked = () => fail(asked.error);
  });
  try {
    return await new Promise<T>((ok, fail) => {
      const t = db.transaction("film", mode), r = what(t.objectStore("film"));
      t.oncomplete = () => ok(r.result);
      t.onerror = t.onabort = () => fail(t.error);
    });
  } finally {
    db.close();
  }
}

export async function getMoments(id: string, side: Side, made: number): Promise<Moments | null> {
  const k = key(id, side);
  const held = spare.get(k);
  if (held) return held.made === made ? held : null;
  const row = await ask<Row | undefined>("readonly", (s) => s.get(k)).catch(() => undefined);
  return row?.made === made ? { ...row, pictures: row.pictures.map((b) => new Blob([b], { type: "image/jpeg" })) } : null;
}

/** Keeps a swing's pictures, or, given none, forgets the ones from the video before. */
export async function putMoments(id: string, side: Side, m: Moments | null): Promise<void> {
  const k = key(id, side);
  spare.delete(k);
  try {
    if (!m) return void (await ask("readwrite", (s) => s.delete(k)));
    const row: Row = { ...m, pictures: await Promise.all(m.pictures.map((b) => b.arrayBuffer())) };
    await ask("readwrite", (s) => s.put(row, k));
    const kept = await ask("readonly", (s) => s.count());
    if (kept > MOST) {
      const oldest = await ask("readonly", (s) => s.index("made").getAllKeys(null, kept - MOST) as IDBRequest<IDBValidKey[]>);
      for (const old of oldest) await ask("readwrite", (s) => s.delete(old));
    }
  } catch {
    if (m) spare.set(k, m);
  }
}

export const dropMoments = (ids: readonly string[]) => Promise.all(ids.flatMap((id) => (["before", "after"] as const).map((side) => putMoments(id, side, null))));
