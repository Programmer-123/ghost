// Stops one person, or a script, filling the store with boxes nobody will open. Making a new box asks here first. Who
// asked is only held in memory for an hour and never written down; the day's total is.

const HOUR = 3_600_000;
export const NEW = { perHour: 10, perDay: 300 };

export class Gate {
  #storage;
  #now;
  #lately = new Map();
  constructor(storage, { now = Date.now } = {}) {
    this.#storage = storage;
    this.#now = now;
  }
  #all = (query, ...values) => this.#storage.sql.exec(query, ...values).toArray();

  /** May this one make a new box now? */
  async let(who) {
    const now = this.#now();
    for (const [k, times] of this.#lately) if (times.every((t) => t <= now - HOUR)) this.#lately.delete(k);
    const mine = (this.#lately.get(who) ?? []).filter((t) => t > now - HOUR);
    if (mine.length >= NEW.perHour) return false;
    const day = Math.floor(now / 86_400_000);
    this.#all("CREATE TABLE IF NOT EXISTS made (day INTEGER PRIMARY KEY, n INTEGER NOT NULL)");
    if ((this.#all("SELECT n FROM made WHERE day = ?", day)[0]?.n ?? 0) >= NEW.perDay) return false;
    this.#all("INSERT INTO made (day, n) VALUES (?, 1) ON CONFLICT (day) DO UPDATE SET n = n + 1", day);
    this.#lately.set(who, [...mine, now]);
    return true;
  }
}
