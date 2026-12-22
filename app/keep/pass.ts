// Which coach this is, for a page that isn't the coach page, such as /pay/. The same as engine.bearer(), read straight
// from what this browser remembers, without starting any of the saving. No React.

import { SIGNED_IN } from "../coach/touched";
import { keysOf } from "./lock";

const DATABASE = "ghost.coach.keep"; // client.ts and disk.ts
type Row = { master: Uint8Array<ArrayBuffer>; making?: boolean };

const row = () =>
  new Promise<Row | undefined>((done, fail) => {
    const asked = indexedDB.open(DATABASE, 1);
    asked.onupgradeneeded = () => asked.transaction?.abort(); // it wasn't there, so nobody is signed in: don't leave one behind
    asked.onerror = asked.onblocked = () => fail(asked.error);
    asked.onsuccess = () => {
      const db = asked.result;
      const got = db.transaction("keep", "readonly").objectStore("keep").get("saved");
      got.onsuccess = () => (db.close(), done(got.result as Row | undefined));
      got.onerror = () => (db.close(), fail(got.error));
    };
  });

/** The `Authorization` header that says which coach this is, or null when nobody is signed in here. */
export async function pass(): Promise<string | null> {
  try {
    if (!localStorage.getItem(SIGNED_IN)) return null;
    const saved = await row();
    return saved && !saved.making ? `Bearer ${(await keysOf(saved.master)).token}` : null;
  } catch {
    return null;
  }
}
