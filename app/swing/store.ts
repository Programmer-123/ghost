// The body checks a coach has kept, in this browser's own database, beside the swing pictures. One "before" and one
// "after" for each player, and one pair for the page's own two-clip compare. Removing a player takes theirs with them.
// Where the browser has no database for the page (some private windows) they last until it closes. A player's are on a
// signed-in coach's other devices too, locked (../coach/touched.ts); the compare's stay here.

import { touched } from "../coach/touched";
import { noteKept } from "../ghost/saving";
import type { Body } from "./body";

export type Side = "before" | "after";
export const SIDES: readonly Side[] = ["before", "after"];
export type Kept = { body: Body; frame: Blob };
/** The compare screen that isn't any player's. */
export const LOOSE = "compare";

const key = (id: string, side: Side) => `${id}:${side}`;
/** The same body check's name on the coach's other devices. */
export const bodyName = (id: string, side: Side) => `b:${key(id, side)}`;
const changed = (id: string, side: Side, sent: boolean) => !sent && id !== LOOSE && touched(bodyName(id, side));
const spare = new Map<string, Kept>();
type Row = { body: Body; frame: ArrayBuffer };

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

async function ask<T>(mode: IDBTransactionMode, what: (s: IDBObjectStore) => IDBRequest<T>): Promise<T> {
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
  return row ? { body: row.body, frame: new Blob([row.frame], { type: "image/jpeg" }) } : null;
}

/** `sent` = it came from another of the coach's devices. */
export async function putBody(id: string, side: Side, kept: Kept, sent = false): Promise<boolean> {
  const k = key(id, side);
  try {
    const row: Row = { body: kept.body, frame: await kept.frame.arrayBuffer() };
    await ask("readwrite", (s) => s.put(row, k));
    spare.delete(k);
  } catch {
    spare.set(k, kept);
  }
  changed(id, side, sent);
  return noteKept("checks", spare.size === 0);
}

export async function dropBody(id: string, side: Side, sent = false): Promise<void> {
  const k = key(id, side);
  if (spare.delete(k)) noteKept("checks", spare.size === 0);
  await ask("readwrite", (s) => s.delete(k)).catch(() => {});
  changed(id, side, sent);
}

export const dropBodies = (ids: readonly string[]) => Promise.all(ids.flatMap((id) => SIDES.map((side) => dropBody(id, side))));
