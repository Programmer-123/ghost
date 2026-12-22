// The swing pictures a coach has kept: one frame of a player's video, how it is framed and what is drawn on it. They
// are kept in this browser's own database and nowhere else, and go when the player is removed. Where a browser has no
// database for the page (some private windows) they last until it is closed. The coach's own photo is kept beside them.

import { noteKept } from "../ghost/saving";
import type { Mark, Size, View } from "./frame";
import type { Count, Side } from "./plan";

export type Still = Size & { image: Blob; view: View; marks: Mark[]; /** The time of the re-test it was filmed with, for an "after". */ of?: number };
/** A player's three: the reply being worked on, and the two halves of their before and after. */
export type Slot = "reply" | Side;
export const SLOTS: readonly Slot[] = ["reply", "before", "after"];

/** Is this "after" from the newest re-test? The one from the check before it can't stand beside the new number. One from
 *  before that was written down is right while there has only been one re-test. */
export const isLatest = (after: Still, retests: readonly Count[]) => (after.of === undefined ? retests.length < 2 : after.of === retests.at(-1)?.at);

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
    if (mode === "readwrite") t.commit?.(); // or a page that closes now takes the save with it
    t.oncomplete = () => done(r.result);
    t.onerror = t.onabort = () => fail(t.error);
  });
}

let last: Promise<unknown> = Promise.resolve();
/** One at a time and in order, so a picture that was dropped can't come back from a save still on its way. */
const inTurn = <T,>(job: () => Promise<T>): Promise<T> => {
  const mine = last.then(job);
  last = mine.catch(() => {});
  return mine;
};

/** As it is kept: the picture's bytes, because Safari has lost track of a Blob in a database before now. */
type Row = Omit<Still, "image"> & { image: ArrayBuffer | Blob };
/** The bytes of pictures already read, so saving a new line on one has nothing to wait for. */
const bytes = new WeakMap<Blob, ArrayBuffer>();

export const getStill = (id: string, slot: Slot): Promise<Still | null> =>
  inTurn(async () => {
    const k = key(id, slot);
    const row = spare.get(k) ?? (await ask<Row | undefined>("readonly", (s) => s.get(k)).catch(() => undefined));
    if (!row) return null;
    if (row.image instanceof Blob) return { ...row, image: row.image };
    const image = new Blob([row.image], { type: "image/jpeg" });
    bytes.set(image, row.image);
    return { ...row, image };
  });

/** False when this browser isn't keeping pictures, so this one only lasts until the page is closed. */
export const putStill = (id: string, slot: Slot, still: Still): Promise<boolean> =>
  inTurn(async () => {
    const k = key(id, slot);
    try {
      const image = bytes.get(still.image) ?? (await still.image.arrayBuffer());
      bytes.set(still.image, image);
      const row: Row = { ...still, image };
      await ask("readwrite", (s) => s.put(row, k));
      spare.delete(k);
    } catch {
      spare.set(k, still);
    }
    return noteKept("pictures", spare.size === 0);
  });

export const dropStill = (id: string, slot: Slot): Promise<void> =>
  inTurn(async () => {
    const k = key(id, slot);
    if (spare.delete(k)) noteKept("pictures", spare.size === 0);
    await ask("readwrite", (s) => s.delete(k)).catch(() => {});
  });

/** Everything kept for these players, gone. */
export const dropStills = (ids: readonly string[]) => Promise.all(ids.flatMap((id) => SLOTS.map((slot) => dropStill(id, slot))));

// ---- the coach's own photo ----------------------------------------------------------------------------------------

/** Where the photo is kept. No player's id is this short. */
const PHOTO = "me:photo";
let unkept: Blob | null = null;

/** The photo or badge as it was cropped: a small picture with nothing see-through in it. */
export const getPhoto = (): Promise<Blob | null> =>
  inTurn(async () => {
    const row = unkept ? undefined : await ask<{ image: ArrayBuffer; type: string } | undefined>("readonly", (s) => s.get(PHOTO)).catch(() => undefined);
    return row ? new Blob([row.image], { type: row.type }) : unkept;
  });

/** False when this browser isn't keeping it, so it only lasts until the page is closed. */
export const putPhoto = (photo: Blob): Promise<boolean> =>
  inTurn(async () => {
    try {
      const row = { image: await photo.arrayBuffer(), type: photo.type };
      await ask("readwrite", (s) => s.put(row, PHOTO));
      unkept = null;
    } catch {
      unkept = photo;
    }
    return noteKept("photo", unkept === null);
  });

export const dropPhoto = (): Promise<void> =>
  inTurn(async () => {
    unkept = null;
    noteKept("photo", true);
    await ask("readwrite", (s) => s.delete(PHOTO)).catch(() => {});
  });
