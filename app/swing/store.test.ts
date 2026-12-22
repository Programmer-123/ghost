import assert from "node:assert/strict";
import { test } from "node:test";
import type { Body } from "./body";

/** Just enough of a browser's database for store.ts: `drop()` breaks every connection open now, as a locked iPhone can. */
function database() {
  const rows = new Map<string, unknown>();
  const now = { dropped: new Set<object>(), last: {} as object, opened: 0, refuses: false };
  const later = (f: () => void) => setTimeout(f, 0);
  const indexedDB = {
    open() {
      now.opened += 1;
      const asked: Record<string, unknown> = {};
      const db = {
        close() {},
        transaction() {
          if (now.dropped.has(db)) throw new Error("Connection to Indexed Database server lost");
          const t: Record<string, unknown> = {};
          const run = (f: () => unknown) => { const r = { result: undefined as unknown }; later(() => { r.result = f(); (t.oncomplete as () => void)(); }); return r; };
          t.objectStore = () => ({
            get: (k: string) => run(() => rows.get(k)),
            put: (row: unknown, k: string) => run(() => void rows.set(k, row)),
            delete: (k: string) => run(() => void rows.delete(k)),
          });
          return t;
        },
      };
      now.last = db;
      asked.result = db;
      later(() => (now.refuses ? asked.onerror as () => void : asked.onsuccess as () => void)());
      return asked;
    },
  };
  Object.assign(globalThis, { indexedDB, window: new EventTarget(), document: { documentElement: { toggleAttribute() {} } } });
  return { rows, now, drop: () => now.dropped.add(now.last) };
}
const kept = () => ({ body: { t: 1 } as unknown as Body, frame: new Blob(["picture"], { type: "image/jpeg" }) });

test("a body check is still kept, and read back, after the phone drops the connection to its database", async () => {
  const { rows, now, drop } = database();
  const { getBody, putBody, dropBody } = await import("./store");
  assert.equal(await putBody("a", "before", kept()), true);
  drop();
  assert.equal(await putBody("a", "after", kept()), true, "saved on a fresh connection");
  assert.equal(now.opened, 2);
  drop();
  assert.equal(await (await getBody("a", "after"))!.frame.text(), "picture");
  drop();
  await dropBody("a", "after");
  assert.deepEqual([...rows.keys()], ["a:before"]);

  // No database at all: kept until the page closes, and said so.
  drop();
  now.refuses = true;
  assert.equal(await putBody("b", "before", kept()), false);
  assert.equal(await (await getBody("b", "before"))!.frame.text(), "picture");
  // It comes back: the next save works again.
  now.refuses = false;
  assert.equal(await putBody("b", "before", kept()), true);
  assert.ok(rows.has("b:before"));
});
