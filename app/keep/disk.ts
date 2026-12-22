// The coach's players and pictures as they are in this browser, for the sync (engine.ts). What the device remembers of the
// coach's box, its key with it, is in a database of its own; signing out empties it.

import { jpegOf, readDrawn } from "../coach/copy";
import { SLOTS, dropStill, getStill, putStill, stillName, type Slot } from "../coach/stills";
import { SIGNED_IN, readTouched, untouch, wrote } from "../coach/touched";
import { usePlayers } from "../coach/use-page";
import { readBody } from "../swing/read-kept";
import { SIDES, bodyName, dropBody, getBody, putBody, type Side } from "../swing/store";
import { DATABASE, SENT } from "./client";
import type { Disk, Saved } from "./engine";
import { FIELDS } from "./fields";
import { pack, unpack } from "./lock";

const STORE = "keep";
const ROW = "saved";

let opening: Promise<IDBDatabase> | null = null;
const open = () =>
  (opening ??= new Promise((done, fail) => {
    const asked = indexedDB.open(DATABASE, 1);
    asked.onupgradeneeded = () => asked.result.createObjectStore(STORE);
    asked.onsuccess = () => done(asked.result);
    asked.onerror = asked.onblocked = () => fail(asked.error);
  }));
async function ask<T>(mode: IDBTransactionMode, what: (s: IDBObjectStore) => IDBRequest<T>): Promise<T> {
  const db = await open();
  return new Promise((done, fail) => {
    const t = db.transaction(STORE, mode);
    const r = what(t.objectStore(STORE));
    t.oncomplete = () => done(r.result);
    t.onerror = t.onabort = () => fail(t.error);
  });
}

/** What is remembered while this browser is refusing to store the players. It must not outlive them: a page that opened
 *  with the old players and the new memory would take every difference between the two for a change made here. */
let held: Saved | null = null;

const bytesOf = async (image: Blob) => new Uint8Array(await image.arrayBuffer());
const partsOf = (name: string) => name.split(":") as [kind: string, id: string, part: string];

/** Storing the players without the page taking it for something the coach did. */
let quiet = false;
export const isQuiet = () => quiet;

export const disk: Disk = {
  load: async () => held ?? (await ask<Saved | undefined>("readonly", (s) => s.get(ROW)).catch(() => undefined)) ?? null,
  async save(saved) {
    held = saved && usePlayers.inMemory() ? saved : null;
    if (held) return;
    try {
      await ask<unknown>("readwrite", (s): IDBRequest => (saved ? s.put(saved, ROW) : s.delete(ROW)));
    } catch {
      held = saved; // no database here, so signing in lasts as long as the page is open
    }
  },
  raw: usePlayers.raw,
  put(raw) {
    quiet = true;
    usePlayers.put(raw);
    quiet = false;
  },
  wrote,
  sign(on) {
    try {
      if (on) localStorage.setItem(SIGNED_IN, JSON.stringify(FIELDS));
      else localStorage.removeItem(SIGNED_IN);
    } catch {}
  },
  touched: readTouched,
  untouch,
  pictureKeys: (id) => [...SLOTS.map((slot) => stillName(id, slot)), ...SIDES.map((side) => bodyName(id, side))],
  async picture(name) {
    const [kind, id, part] = partsOf(name);
    if (kind === "s") {
      const still = await getStill(id, part as Slot);
      const drawn = readDrawn(still);
      return still && drawn && pack(drawn, await bytesOf(still.image));
    }
    const kept = await getBody(id, part as Side);
    const body = readBody(kept?.body);
    return kept && body && pack(body, await bytesOf(kept.frame));
  },
  async putPicture(name, payload, changed = false) {
    const [kind, id, part] = partsOf(name);
    const { about, jpeg } = unpack(payload);
    const image = jpegOf(jpeg);
    const slot = SLOTS.find((s) => s === part);
    const side = SIDES.find((s) => s === part);
    // What another device sent is read as carefully as a file somebody gave them.
    const drawn = kind === "s" ? readDrawn(about) : null;
    const body = kind === "b" ? readBody(about) : null;
    if (image && slot && drawn) await putStill(id, slot, { ...drawn, image }, !changed);
    else if (image && side && body) await putBody(id, side, { body, frame: image }, !changed);
    else throw new Error("not a picture this page can show");
    window.dispatchEvent(new CustomEvent(SENT, { detail: name }));
  },
  async dropPicture(name) {
    const [kind, id, part] = partsOf(name);
    if (kind === "s") await dropStill(id, part as Slot, true);
    else await dropBody(id, part as Side, true);
    window.dispatchEvent(new CustomEvent(SENT, { detail: name }));
  },
};
