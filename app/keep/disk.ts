// The coach's players and pictures as they are in this browser, for the sync (engine.ts). What the device remembers of the
// coach's box, its key with it, is in a database of its own; signing out empties it.

import { PHOTO_TYPES, imageOf, readDrawn } from "../coach/copy";
import { PHOTO_NAME, SLOTS, dropPhoto, dropStill, getPhoto, getStill, putPhoto, putStill, stillName, type Slot } from "../coach/stills";
import { parseStore } from "../coach/plan";
import { readTouched, sign, untouch, wrote } from "../coach/touched";
import { usePlayers } from "../coach/use-page";
import { readBody } from "../swing/read-kept";
import { SIDES, bodyName, dropBody, getBody, putBody, type Side } from "../swing/store";
import { setAddress } from "./address";
import { ME } from "./book";
import { SENT } from "./client";
import type { Disk, Saved } from "./engine";
import { takeLetters } from "./letters";
import { pack, unpack } from "./lock";
import { openRow, readRow, writeRow } from "./row";

let opening: Promise<IDBDatabase | null> | null = null;
const open = async () => {
  const db = await (opening ??= openRow(true));
  if (!db) throw new Error("no database");
  return db;
};

/** What is remembered while this browser is refusing to store the players. It must not outlive them: a page that opened
 *  with the old players and the new memory would take every difference between the two for a change made here. */
let held: Saved | null = null;

const bytesOf = async (image: Blob) => new Uint8Array(await image.arrayBuffer());
const partsOf = (name: string) => name.split(":") as [kind: string, id: string, part: string];

/** Storing the players without the page taking it for something the coach did. */
let quiet = false;
export const isQuiet = () => quiet;

const put = (raw: string) => {
  quiet = true;
  usePlayers.put(raw);
  quiet = false;
};

export const disk: Disk = {
  load: async () => held ?? (await open().then(readRow).catch(() => undefined)) ?? null,
  async save(saved) {
    held = saved && usePlayers.inMemory() ? saved : null;
    if (held) return;
    try {
      await writeRow(await open(), saved);
    } catch {
      held = saved; // no database here, so signing in lasts as long as the page is open
    }
  },
  raw: usePlayers.raw,
  put,
  wrote,
  sign,
  touched: readTouched,
  untouch,
  pictureKeys: (id) => (id === ME ? [PHOTO_NAME] : [...SLOTS.map((slot) => stillName(id, slot)), ...SIDES.map((side) => bodyName(id, side))]),
  async picture(name) {
    if (name === PHOTO_NAME) {
      const photo = await getPhoto();
      return photo && pack({}, await bytesOf(photo));
    }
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
    const image = imageOf(jpeg, name === PHOTO_NAME ? PHOTO_TYPES : undefined);
    const slot = SLOTS.find((s) => s === part);
    const side = SIDES.find((s) => s === part);
    // What another device sent is read as carefully as a file somebody gave them.
    const drawn = kind === "s" ? readDrawn(about) : null;
    const body = kind === "b" ? readBody(about) : null;
    if (image && name === PHOTO_NAME) await putPhoto(image, !changed);
    else if (image && slot && drawn) await putStill(id, slot, { ...drawn, image }, !changed);
    else if (image && side && body) await putBody(id, side, { body, frame: image }, !changed);
    else throw new Error("not a picture this page can show");
    window.dispatchEvent(new CustomEvent(SENT, { detail: name }));
  },
  async dropPicture(name) {
    const [kind, id, part] = partsOf(name);
    if (name === PHOTO_NAME) await dropPhoto(true);
    else if (kind === "s") await dropStill(id, part as Slot, true);
    else await dropBody(id, part as Side, true);
    window.dispatchEvent(new CustomEvent(SENT, { detail: name }));
  },
  take(letters) {
    const was = parseStore(usePlayers.raw());
    const { store, keep } = takeLetters(was, letters);
    const changed = store !== was;
    if (changed) put(JSON.stringify(store));
    return { changed, keep };
  },
  address: setAddress,
};
