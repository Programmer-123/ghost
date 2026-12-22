// The one row this device remembers of the coach's box, its key with it, in a database of its own (disk.ts, pass.ts). No
// React, so a small page can ask who is signed in without the rest of the coach page.

import type { Saved } from "./engine";

export const DATABASE = "ghost.coach.keep";
const STORE = "keep";
const ROW = "saved";

/** Opens the database, and makes it when `make` says so. Null when there isn't one, and then none is left behind. */
export const openRow = (make: boolean): Promise<IDBDatabase | null> =>
  new Promise((done, fail) => {
    const asked = indexedDB.open(DATABASE, 1);
    let none = false;
    asked.onupgradeneeded = () => {
      if (make) return void asked.result.createObjectStore(STORE);
      none = true;
      asked.transaction?.abort();
    };
    asked.onsuccess = () => done(asked.result);
    asked.onblocked = () => fail(asked.error);
    asked.onerror = (e) => {
      e.preventDefault();
      if (none) done(null);
      else fail(asked.error);
    };
  });

const ask = <T>(db: IDBDatabase, mode: IDBTransactionMode, what: (s: IDBObjectStore) => IDBRequest<T>): Promise<T> =>
  new Promise((done, fail) => {
    const t = db.transaction(STORE, mode);
    const r = what(t.objectStore(STORE));
    t.oncomplete = () => done(r.result);
    t.onerror = t.onabort = () => fail(t.error);
  });
export const readRow = (db: IDBDatabase) => ask<Saved | undefined>(db, "readonly", (s) => s.get(ROW));
export const writeRow = (db: IDBDatabase, saved: Saved | null) => ask<unknown>(db, "readwrite", (s): IDBRequest => (saved ? s.put(saved, ROW) : s.delete(ROW)));
