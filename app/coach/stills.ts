// The swing pictures a coach has kept: one frame of a player's video, how it is framed and what is drawn on it. They
// are kept in this browser's own database and nowhere else, and go when the player is removed. Where a browser has no
// database for the page (some private windows) they last until it is closed.

import type { Mark, Size, View } from "./frame";
import type { Side } from "./plan";

export type Still = Size & { image: Blob; view: View; marks: Mark[] };
/** A player's three: the reply being worked on, and the two halves of their before and after. */
export type Slot = "reply" | Side;
export const SLOTS: readonly Slot[] = ["reply", "before", "after"];

const key = (id: string, slot: Slot) => `${id}:${slot}`;
const spare = new Map<string, Still>();

let opening: Promise<IDBDatabase | null> | null = null;
const open = () =>
  (opening ??= new Promise((done) => {
    try {
      const asked = indexedDB.open("ghost.coach.stills", 1);
      asked.onupgradeneeded = () => asked.result.createObjectStore("stills");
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
    const t = db.transaction("stills", mode);
    const r = what(t.objectStore("stills"));
    t.oncomplete = () => done(r.result);
    t.onerror = t.onabort = () => fail(t.error);
  });
}

export async function getStill(id: string, slot: Slot): Promise<Still | null> {
  const k = key(id, slot);
  return spare.get(k) ?? ((await ask<Still | undefined>("readonly", (s) => s.get(k)).catch(() => undefined)) || null);
}

export async function putStill(id: string, slot: Slot, still: Still): Promise<void> {
  const k = key(id, slot);
  await ask("readwrite", (s) => s.put(still, k)).then(() => spare.delete(k), () => spare.set(k, still));
}

export async function dropStill(id: string, slot: Slot): Promise<void> {
  const k = key(id, slot);
  spare.delete(k);
  await ask("readwrite", (s) => s.delete(k)).catch(() => {});
}

/** Everything kept for these players, gone. */
export const dropStills = (ids: readonly string[]) => Promise.all(ids.flatMap((id) => SLOTS.map((slot) => dropStill(id, slot))));
