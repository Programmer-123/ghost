// A coach's letterbox. Their players' phones put finished counts in it, each locked so that only the coach's own devices
// can open it (app/keep/letter.ts), and the next of those to look takes them out. Anybody with a link the coach sent can
// put something in, and nobody but the coach can look, which is why it is kept apart from the coach's box: however much
// somebody stuffs in here, the coach's own saving carries on.
//
// One Durable Object each, named by its address, which is the fingerprint of its key. No Cloudflare in here either.

const DAY = 86_400_000;
export const POST_LIMITS = {
  letter: 12_000, // letters of base64: the longest plan a page reads
  letters: 400, // one for each player's phone, however often they count
  perMinute: 120, // from everybody with the address together, and as many again for the coach
  look: 40, // handed over at a time, so an answer is never big
};
/** Days a letter waits for its coach. The player still has the count. */
export const WAIT_DAYS = 90;
/** Without a look for this long, the player is told that their coach hasn't been. */
export const AWAY_DAYS = 7;
const ANYBODY = ["key", "drop"];
const ASKS = new Set([...ANYBODY, "open", "look", "clear", "hand", "erase"]);

const TABLES = [
  "CREATE TABLE IF NOT EXISTS post (one INTEGER PRIMARY KEY CHECK (one = 1), owner TEXT NOT NULL, key TEXT NOT NULL, seen INTEGER NOT NULL)",
  // slot = made up by the phone that sent it, for that one player, so that its next letter takes the place of the last.
  // n is never used twice: clearing a letter can't take a newer one that has come in its place.
  "CREATE TABLE IF NOT EXISTS letter (n INTEGER PRIMARY KEY AUTOINCREMENT, slot TEXT NOT NULL UNIQUE, body TEXT NOT NULL, at INTEGER NOT NULL)",
];

export class Post {
  #storage;
  #now;
  #minute = { at: 0, anybody: 0, coach: 0 };
  constructor(storage, { now = Date.now } = {}) {
    this.#storage = storage;
    this.#now = now;
  }
  #all = (query, ...values) => this.#storage.sql.exec(query, ...values).toArray();
  /** Asking for a letterbox that isn't there must not make one. */
  #get = () => (this.#all("SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'post'").length ? (this.#all("SELECT owner, key, seen FROM post")[0] ?? null) : null);
  #mine = (owner) => {
    const post = this.#get();
    return post?.owner === owner ? post : null;
  };

  async ask(what, ...rest) {
    if (!ASKS.has(what)) throw new Error("no such question");
    const at = Math.floor(this.#now() / 60_000);
    if (this.#minute.at !== at) this.#minute = { at, anybody: 0, coach: 0 };
    const who = ANYBODY.includes(what) ? "anybody" : "coach";
    this.#minute[who] += 1;
    return this.#minute[who] > POST_LIMITS.perMinute && what !== "hand" && what !== "erase" ? "busy" : this[what](...rest);
  }

  // ---- for anybody with the address

  /** What to lock a letter with, or null when there is no such letterbox. */
  async key() {
    return this.#get()?.key ?? null;
  }
  /** Puts a letter in. `away` = the coach hasn't looked for a while, so the player had better tell them as well. */
  async drop(slot, body) {
    const post = this.#get();
    if (!post) return "gone";
    const now = this.#now();
    if (!this.#all("SELECT 1 FROM letter WHERE slot = ?", slot).length && this.#all("SELECT COUNT(*) AS n FROM letter")[0].n >= POST_LIMITS.letters) return "full";
    this.#all("INSERT OR REPLACE INTO letter (slot, body, at) VALUES (?, ?, ?)", slot, body, now);
    if ((await this.#storage.getAlarm()) === null) await this.#storage.setAlarm(now + WAIT_DAYS * DAY + 1000);
    return { away: now - post.seen >= AWAY_DAYS * DAY };
  }

  // ---- for the coach it belongs to, whose box is `owner`

  /** Makes it, or finds it made already. False when it is somebody else's. */
  async open(owner, key) {
    const post = this.#get();
    if (post) return post.owner === owner;
    for (const t of TABLES) this.#all(t);
    this.#all("INSERT INTO post (one, owner, key, seen) VALUES (1, ?, ?, ?)", owner, key, this.#now());
    return true;
  }
  /** The letters that came after `after`, oldest first, or null when it isn't theirs. */
  async look(owner, after = 0) {
    const post = this.#mine(owner);
    if (!post) return null;
    const now = this.#now();
    if (now - post.seen >= DAY) this.#all("UPDATE post SET seen = ?", now); // once a day, so looking doesn't cost a write each time
    const letters = this.#all("SELECT n, body, at FROM letter WHERE n > ? ORDER BY n LIMIT ?", after, POST_LIMITS.look + 1);
    return { letters: letters.slice(0, POST_LIMITS.look), more: letters.length > POST_LIMITS.look };
  }
  /** Takes these out, now that what was in them is saved. */
  async clear(owner, ns) {
    if (!this.#mine(owner)) return false;
    for (const n of ns) this.#all("DELETE FROM letter WHERE n = ?", n);
    return true;
  }
  /** The coach has a new key, and this goes with them, letters and all. The links they've sent still work. */
  async hand(owner, to) {
    if (!this.#mine(owner)) return false;
    this.#all("UPDATE post SET owner = ?", to);
    return true;
  }
  async erase(owner) {
    if (!this.#mine(owner)) return;
    await this.#storage.deleteAlarm();
    await this.#storage.deleteAll();
  }

  /** Wakes when the oldest letter has waited long enough. */
  async alarm() {
    if (!this.#get()) return;
    this.#all("DELETE FROM letter WHERE at <= ?", this.#now() - WAIT_DAYS * DAY);
    const [{ first }] = this.#all("SELECT MIN(at) AS first FROM letter");
    if (first !== null) await this.#storage.setAlarm(first + WAIT_DAYS * DAY + 1000);
  }
}
