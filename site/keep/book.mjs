// One coach's saved players on the server: a box that only their own devices can open. What is in it was locked on the
// coach's phone before it was sent (app/keep/lock.ts), so nothing here can read a name, a count or a picture. This keeps
// the newest version, says no to a save that was made from an older one, keeps a version from each of the last two weeks'
// days in case something goes wrong, and clears itself when nobody has opened it for two years.
//
// It runs inside a Cloudflare Durable Object (site/worker.mjs), one for each coach, so nothing in here can reach
// anybody else's. No Cloudflare imports, so keep.test.mjs can run it on Node's own SQLite.

export const DAY = 86_400_000;
export const LIMITS = {
  book: 2_000_000, // letters of base64, about 1.5 MB locked: a thousand players
  picture: 2_000_000, // bytes, one locked swing picture
  pictures: 1000,
  bytes: 100_000_000, // all of one coach's pictures
  doors: 20,
  perMinute: 600, // a first save of a few hundred pictures fits, a loop gone wrong doesn't
};
/** Days an earlier version, and a picture nothing points to any more, are kept. */
export const OLD_DAYS = 14;
/** Days a box nobody opens is kept. */
export const KEPT_DAYS = 730;
/** "Opened" is only written down this often, so looking doesn't cost a write each time. */
const SEEN_DAYS = 7;
/** What a device can ask of its box. */
const ASKS = new Set(["has", "read", "write", "picture", "putPicture", "days", "day", "forget", "addDoor", "doors", "dropDoor", "erase"]);

const TABLES = [
  // name = this box's own, which its doors know it by; pictures = the ones the newest version points to, and lacks = how
  // many of those haven't arrived.
  "CREATE TABLE IF NOT EXISTS book (one INTEGER PRIMARY KEY CHECK (one = 1), name TEXT NOT NULL, version INTEGER NOT NULL, body TEXT NOT NULL, pictures TEXT NOT NULL, lacks INTEGER NOT NULL, at INTEGER NOT NULL, seen INTEGER NOT NULL)",
  "CREATE TABLE IF NOT EXISTS old (day INTEGER PRIMARY KEY, body TEXT NOT NULL)",
  "CREATE TABLE IF NOT EXISTS picture (id TEXT PRIMARY KEY, body BLOB NOT NULL, bytes INTEGER NOT NULL, loose INTEGER)", // loose = when it stopped being pointed to
  "CREATE TABLE IF NOT EXISTS door (name TEXT PRIMARY KEY, kind TEXT NOT NULL, made INTEGER NOT NULL, until INTEGER)",
];

export class Book {
  #storage;
  #now;
  #close;
  #minute = { at: 0, calls: 0 };

  /** `close` erases a door, wherever it is kept, given its name and this box's. */
  constructor(storage, { now = Date.now, close = async () => {} } = {}) {
    this.#storage = storage;
    this.#now = now;
    this.#close = close;
  }

  #all = (query, ...values) => this.#storage.sql.exec(query, ...values).toArray();
  #row = (query, ...values) => this.#all(query, ...values)[0];
  /** Looking for a box that isn't there must not make one. */
  #made = () => Boolean(this.#row("SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'book'")) && Boolean(this.#row("SELECT 1 FROM book"));

  /** Every question comes through here, so a page gone wrong can't ask for ever: "busy" past the minute's most. */
  async ask(what, ...rest) {
    if (!ASKS.has(what)) throw new Error("no such question");
    const at = Math.floor(this.#now() / 60_000);
    if (this.#minute.at !== at) this.#minute = { at, calls: 0 };
    this.#minute.calls += 1;
    return this.#minute.calls > LIMITS.perMinute ? "busy" : this[what](...rest);
  }

  async has() {
    return this.#made();
  }

  /** The newest version, without its body when that is the one the device has, or null when there is no box. `missing`
   *  is the pictures it points to that never arrived, for any device that has them to send. */
  async read(since) {
    if (!this.#made()) return null;
    const { version, body, seen, lacks } = this.#row("SELECT version, body, seen, lacks FROM book");
    if (this.#now() - seen > SEEN_DAYS * DAY) this.#all("UPDATE book SET seen = ?", this.#now());
    return { version, ...(version === since ? {} : { book: body }), missing: lacks ? this.#missing(this.#live()) : [] };
  }

  /**
   * Saves a new version. `was` is the version it was made from, or null for a new box: when that isn't the newest any
   * more, nothing is saved and the device is told, so it can put the two together. `pictures` is every picture the new
   * version points to. Answers with the ones that aren't here yet.
   */
  async write({ name, was, book, pictures }) {
    const now = this.#now();
    const has = this.#made() ? this.#row("SELECT version, body, at FROM book") : null;
    if (!has && was !== null) return { gone: true };
    if (has && has.version !== was) return { clash: has.version };
    const version = (was ?? 0) + 1;
    const missing = this.#storage.transactionSync(() => {
      if (!has) for (const t of TABLES) this.#all(t);
      // The first save of a new day keeps what the last one ended with.
      const [then, today] = [Math.floor((has?.at ?? now) / DAY), Math.floor(now / DAY)];
      if (then < today) this.#all("INSERT OR REPLACE INTO old (day, body) VALUES (?, ?)", then, has.body);
      this.#point(new Set(pictures));
      this.#tidy();
      const missing = this.#missing(pictures);
      this.#all("INSERT OR REPLACE INTO book (one, name, version, body, pictures, lacks, at, seen) VALUES (1, ?, ?, ?, ?, ?, ?, ?)", name, version, book, JSON.stringify(pictures), missing.length, now, now);
      return missing;
    });
    await this.#schedule();
    return { version, missing };
  }

  /** Marks which pictures the newest version points to. Only the ones that change are written. */
  #point(live) {
    const now = this.#now();
    for (const { id, loose } of this.#all("SELECT id, loose FROM picture")) {
      if (live.has(id) && loose !== null) this.#all("UPDATE picture SET loose = NULL WHERE id = ?", id);
      if (!live.has(id) && loose === null) this.#all("UPDATE picture SET loose = ? WHERE id = ?", now, id);
    }
  }
  #live = () => JSON.parse(this.#row("SELECT pictures FROM book").pictures);
  #missing(ids) {
    const have = new Set(this.#all("SELECT id FROM picture").map((p) => p.id));
    return ids.filter((id) => !have.has(id));
  }

  async picture(id) {
    return this.#made() ? (this.#row("SELECT body FROM picture WHERE id = ?", id)?.body ?? null) : null;
  }

  /** Keeps one picture. */
  async putPicture(id, body) {
    if (!this.#made()) return "gone";
    if (this.#row("SELECT 1 FROM picture WHERE id = ?", id)) return "ok"; // a picture's name comes from what is in it
    const { n, bytes } = this.#row("SELECT COUNT(*) AS n, COALESCE(SUM(bytes), 0) AS bytes FROM picture");
    if (n >= LIMITS.pictures || bytes + body.byteLength > LIMITS.bytes) return "full";
    const live = this.#live();
    this.#all("INSERT INTO picture (id, body, bytes, loose) VALUES (?, ?, ?, ?)", id, body, body.byteLength, live.includes(id) ? null : this.#now());
    this.#all("UPDATE book SET lacks = ?", this.#missing(live).length);
    await this.#schedule();
    return "ok";
  }

  /** The days there is an earlier version from, newest first. */
  async days() {
    return this.#made() ? this.#all("SELECT day FROM old ORDER BY day DESC").map((o) => o.day) : null;
  }
  async day(day) {
    return this.#made() ? (this.#row("SELECT body FROM old WHERE day = ?", day)?.body ?? null) : null;
  }

  /** Clears the earlier versions and the pictures only they had, for a coach who can't wait the two weeks. */
  async forget() {
    if (!this.#made()) return false;
    this.#all("DELETE FROM old");
    this.#all("DELETE FROM picture WHERE loose IS NOT NULL");
    return true;
  }

  /** Writes down a way in, so that clearing the box can close them all, and answers with when it ends, if it does. Null
   *  when there is no box, or too many ways in. */
  async addDoor(name, kind, minutes) {
    if (!this.#made()) return null;
    const until = minutes === null ? null : this.#now() + minutes * 60_000;
    this.#all("DELETE FROM door WHERE until < ?", this.#now());
    if (!this.#row("SELECT 1 FROM door WHERE name = ?", name) && this.#row("SELECT COUNT(*) AS n FROM door").n >= LIMITS.doors) return null;
    this.#all("INSERT OR REPLACE INTO door (name, kind, made, until) VALUES (?, ?, ?, ?)", name, kind, this.#now(), until);
    return { until };
  }
  /** The ways in that last. */
  async doors() {
    return this.#made() ? this.#all("SELECT name, kind, made FROM door WHERE until IS NULL ORDER BY made") : null;
  }
  async dropDoor(name) {
    if (!this.#made() || !this.#row("SELECT 1 FROM door WHERE name = ?", name)) return false;
    await this.#close(name, this.#row("SELECT name FROM book").name);
    this.#all("DELETE FROM door WHERE name = ?", name);
    return true;
  }

  /** Everything gone, and every way in closed. */
  async erase() {
    const mine = this.#made() ? this.#row("SELECT name FROM book").name : null;
    if (mine) for (const { name } of this.#all("SELECT name FROM door")) await this.#close(name, mine);
    await this.#storage.deleteAlarm();
    await this.#storage.deleteAll();
  }

  #tidy() {
    const before = this.#now() - OLD_DAYS * DAY;
    this.#all("DELETE FROM picture WHERE loose < ?", before);
    this.#all("DELETE FROM old WHERE day < ?", Math.floor(before / DAY));
  }

  /** Wakes the box when the next thing is due to go: an earlier version, a picture nothing points to, or all of it. */
  async #schedule() {
    const { seen } = this.#row("SELECT seen FROM book");
    const { day } = this.#row("SELECT MIN(day) AS day FROM old");
    const { loose } = this.#row("SELECT MIN(loose) AS loose FROM picture");
    const due = Math.min(seen + KEPT_DAYS * DAY, day === null ? Infinity : (day + OLD_DAYS + 1) * DAY, loose === null ? Infinity : loose + OLD_DAYS * DAY) + 1000;
    const set = await this.#storage.getAlarm();
    if (set === null || set > due) await this.#storage.setAlarm(due);
  }
  async alarm() {
    if (!this.#made()) return;
    if (this.#now() - this.#row("SELECT seen FROM book").seen >= KEPT_DAYS * DAY) return this.erase();
    this.#tidy();
    await this.#schedule();
  }
}
