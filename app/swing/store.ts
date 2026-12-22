// The body checks a coach has kept, in this browser's own database and nowhere else, beside the swing pictures. One
// "before" and one "after" for each player, and one pair for the page's own two-clip compare. Removing a player takes
// theirs with them. Where the browser has no database for the page (some private windows) they last until it closes.

import { noteKept } from "../ghost/saving";
import { dropMoments } from "../swing-film/moments";
import type { Body } from "./body";

export type Side = "before" | "after";
export type Kept = {
  body: Body;
  frame: Blob;
  /** Swings left out because the tracker may have followed somebody else. Not there on a clip read before that was checked. */
  left?: number;
};
/** The compare screen that isn't any player's. */
export const LOOSE = "compare";

const key = (id: string, side: Side) => `${id}:${side}`;
const spare = new Map<string, Kept>();
type Row = Omit<Kept, "frame"> & { frame: ArrayBuffer };

let opening: Promise<IDBDatabase | null> | null = null;
const open = () =>
  (opening ??= new Promise((done) => {
    try {
      const asked = indexedDB.open("ghost.coach.body", 1);
      asked.onupgradeneeded = () => asked.result.createObjectStore("body");
      asked.onsuccess = () => done(asked.result);
      asked.onerror = asked.onblocked = () => done(null);
    } catch {
      done(null);
    }
  }));

/**
 * One question to the database. An iPhone can drop the page's connection to it while the phone is locked, which is
 * when a long read finishes, and every question on that connection then fails. So a failure opens it afresh, once.
 */
async function ask<T>(mode: IDBTransactionMode, what: (s: IDBObjectStore) => IDBRequest<T>): Promise<T> {
  try {
    return await askOnce(mode, what);
  } catch {
    const was = opening;
    opening = null;
    void was?.then((db) => db?.close());
    return askOnce(mode, what);
  }
}

async function askOnce<T>(mode: IDBTransactionMode, what: (s: IDBObjectStore) => IDBRequest<T>): Promise<T> {
  const db = await open();
  if (!db) throw new Error("no database");
  return new Promise((done, fail) => {
    const t = db.transaction("body", mode);
    const r = what(t.objectStore("body"));
    if (mode === "readwrite") t.commit?.();
    t.oncomplete = () => done(r.result);
    t.onerror = t.onabort = () => fail(t.error);
  });
}

export async function getBody(id: string, side: Side): Promise<Kept | null> {
  const k = key(id, side);
  if (spare.has(k)) return spare.get(k)!;
  const row = await ask<Row | undefined>("readonly", (s) => s.get(k)).catch(() => undefined);
  return row ? { ...row, frame: new Blob([row.frame], { type: "image/jpeg" }) } : null;
}

export async function putBody(id: string, side: Side, kept: Kept): Promise<boolean> {
  const k = key(id, side);
  try {
    const row: Row = { ...kept, frame: await kept.frame.arrayBuffer() };
    await ask("readwrite", (s) => s.put(row, k));
    spare.delete(k);
  } catch {
    spare.set(k, kept);
  }
  return noteKept("checks", spare.size === 0);
}

export async function dropBody(id: string, side: Side): Promise<void> {
  const k = key(id, side);
  if (spare.delete(k)) noteKept("checks", spare.size === 0);
  await ask("readwrite", (s) => s.delete(k)).catch(() => {});
}

/** Both sides of each, and the pictures their films are made from. */
export const dropBodies = (ids: readonly string[]) => Promise.all([...ids.flatMap((id) => (["before", "after"] as const).map((side) => dropBody(id, side))), dropMoments(ids)]);

// ---- a reading that was cut short -----------------------------------------------------------------------------------

/**
 * Notes that a side's video is being read, and forgets it once that has ended in any way the coach saw. What is left is a
 * reading cut short: they left the page, or the phone closed it. It's kept for this tab, so it outlives a reload.
 */
const note = (id: string, side: Side) => `ghost.body.reading.${key(id, side)}`;
export function markReading(id: string, side: Side, on: boolean): void {
  try {
    if (on) sessionStorage.setItem(note(id, side), "1");
    else sessionStorage.removeItem(note(id, side));
  } catch {
    // No room or not allowed: then a reading cut short just isn't mentioned.
  }
}
/** The sides whose reading was cut short since this was last asked. */
export function cutShort(id: string): Side[] {
  try {
    return (["before", "after"] as const).filter((side) => {
      const was = sessionStorage.getItem(note(id, side)) !== null;
      sessionStorage.removeItem(note(id, side));
      return was;
    });
  } catch {
    return [];
  }
}
