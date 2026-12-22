// The last set a coach marked for each player: which balls went in, the body numbers of the good ones and the misses, and
// the pictures of the two swings that are drawn. In this browser's own database and nowhere else, beside the body checks
// (../swing/store.ts), which takes these away with them when a player is removed. The newest set takes the last one's place.
// Where the browser has no database for the page (some private windows) it lasts until the page closes.

import { noteKept } from "../ghost/saving";
import type { Film } from "./ghost";
import type { Ball, Halves, Mark } from "./why";

export type Kept = {
  /** ms since 1970, when it was read. */
  made: number;
  balls: Ball[];
  halves: Halves;
  films: Record<Mark, Film>;
  /** What the coach saw in it, in their own words. */
  note?: string;
};
/** The set that isn't any player's. */
export const LOOSE = "why";

type Row = Omit<Kept, "films"> & { films: Record<Mark, Omit<Film, "pictures"> & { pictures: ArrayBuffer[] }> };
const spare = new Map<string, Kept>();

let opening: Promise<IDBDatabase | null> | null = null;
const open = () =>
  (opening ??= new Promise((done) => {
    try {
      const asked = indexedDB.open("ghost.coach.why", 1);
      asked.onupgradeneeded = () => asked.result.createObjectStore("set");
      asked.onsuccess = () => done(asked.result);
      asked.onerror = asked.onblocked = () => done(null);
    } catch {
      done(null);
    }
  }));

async function ask<T>(mode: IDBTransactionMode, what: (s: IDBObjectStore) => IDBRequest<T>): Promise<T> {
  const db = await open();
  if (!db) throw new Error("no database");
  return new Promise((done, fail) => {
    const t = db.transaction("set", mode);
    const r = what(t.objectStore("set"));
    if (mode === "readwrite") t.commit?.();
    t.oncomplete = () => done(r.result);
    t.onerror = t.onabort = () => fail(t.error);
  });
}

const both = async <A, B>(of: Record<Mark, A>, f: (x: A) => B | Promise<B>): Promise<Record<Mark, B>> => ({ in: await f(of.in), out: await f(of.out) });

export async function getSet(id: string): Promise<Kept | null> {
  if (spare.has(id)) return spare.get(id)!;
  const row = await ask<Row | undefined>("readonly", (s) => s.get(id)).catch(() => undefined);
  if (!row?.halves?.in?.summary || !row.halves.out?.summary || !row.films?.in?.poses || !row.films.out?.poses || !Array.isArray(row.balls)) return null;
  return { ...row, films: await both(row.films, (f) => ({ ...f, pictures: (f.pictures ?? []).map((b) => new Blob([b], { type: "image/jpeg" })) })) };
}

export async function putSet(id: string, kept: Kept): Promise<boolean> {
  try {
    const row: Row = { ...kept, films: await both(kept.films, async (f) => ({ ...f, pictures: await Promise.all(f.pictures.map((b) => b.arrayBuffer())) })) };
    await ask("readwrite", (s) => s.put(row, id));
    spare.delete(id);
  } catch {
    spare.set(id, kept);
  }
  return noteKept("sets", spare.size === 0);
}

export async function dropSet(id: string): Promise<void> {
  if (spare.delete(id)) noteKept("sets", spare.size === 0);
  await ask("readwrite", (s) => s.delete(id)).catch(() => {});
}
