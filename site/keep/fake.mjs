// The same store on a laptop, for tests: Node's own SQLite where Cloudflare has a Durable Object's. `store` is what
// keep() takes. Time is `clock.now`, and `clock.pass(ms)` moves it on and rings whatever alarms fall due.

import { DatabaseSync } from "node:sqlite";
import { Book } from "./book.mjs";
import { Door } from "./door.mjs";
import { Gate } from "./gate.mjs";
import { Post } from "./post.mjs";

const plain = (v) => (v instanceof Uint8Array ? v.buffer.slice(v.byteOffset, v.byteOffset + v.byteLength) : v);

class Storage {
  db = new DatabaseSync(":memory:");
  rings = null;
  sql = {
    exec: (query, ...values) => {
      const rows = this.db.prepare(query).all(...values.map((v) => (v instanceof ArrayBuffer ? new Uint8Array(v) : v)));
      return { toArray: () => rows.map((row) => Object.fromEntries(Object.entries(row).map(([k, v]) => [k, plain(v)]))) };
    },
  };
  transactionSync(work) {
    this.db.exec("BEGIN");
    try {
      const done = work();
      this.db.exec("COMMIT");
      return done;
    } catch (e) {
      this.db.exec("ROLLBACK");
      throw e;
    }
  }
  getAlarm = async () => this.rings;
  setAlarm = async (at) => void (this.rings = at);
  deleteAlarm = async () => void (this.rings = null);
  deleteAll = async () => void (this.db = new DatabaseSync(":memory:"));
  /** Nothing written down at all, as Cloudflare would see it. */
  get empty() {
    return this.db.prepare("SELECT COUNT(*) AS n FROM sqlite_master").get().n === 0 && this.rings === null;
  }
}

export function fakeStore(start = Date.UTC(2026, 11, 22, 12)) {
  const made = new Map();
  const clock = {
    now: start,
    async pass(ms) {
      const end = clock.now + ms;
      for (;;) {
        const due = [...made.values()].filter((o) => o.storage.rings !== null && o.storage.rings <= end).sort((a, b) => a.storage.rings - b.storage.rings)[0];
        if (!due) break;
        clock.now = Math.max(clock.now, due.storage.rings);
        due.storage.rings = null;
        await due.it.alarm();
      }
      clock.now = end;
    },
  };
  const now = () => clock.now;
  const at = (kind, name, build) => {
    const key = `${kind}:${name}`;
    if (!made.has(key)) {
      const storage = new Storage();
      made.set(key, { storage, it: build(storage) });
    }
    return made.get(key).it;
  };
  const store = {
    book: (name) => at("book", name, (s) => new Book(s, { now, close: (door, book) => store.door(door).erase(book), shut: (address, book) => store.post(address).ask("erase", book) })),
    door: (name) => at("door", name, (s) => new Door(s, { now })),
    gate: () => at("gate", "all", (s) => new Gate(s, { now })),
    post: (address) => at("post", address, (s) => new Post(s, { now })),
  };
  return { store, clock, storage: (kind, name) => made.get(`${kind}:${name}`)?.storage };
}
