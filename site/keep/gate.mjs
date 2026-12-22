// Stops one person, or a script, filling the store with boxes nobody will open. Making a new box asks here first. Who
// asked is scrambled before it is written down, with something random that is kept beside it, and goes after a day.

const DAY = 86_400_000;
/** New boxes in a day, from one address and from everybody. */
export const NEW = { perAddress: 10, perDay: 200 };

/** One home has more IPv6 addresses than it could use up, all starting with the same four groups. */
export function network(ip) {
  if (!ip.includes(":")) return ip;
  const [start, end] = ip.split("::").map((half) => half.split(":").filter(Boolean));
  const all = end ? [...start, ...Array(Math.max(0, 8 - start.length - end.length)).fill("0"), ...end] : start;
  return all.slice(0, 4).map((g) => g.toLowerCase().replace(/^0+(?=.)/, "")).join(":");
}

const hex = (bytes) => Array.from(bytes, (b) => b.toString(16).padStart(2, "0")).join("");

export class Gate {
  #storage;
  #now;
  constructor(storage, { now = Date.now } = {}) {
    this.#storage = storage;
    this.#now = now;
  }
  #all = (query, ...values) => this.#storage.sql.exec(query, ...values).toArray();

  async #scrambled(ip) {
    this.#all("INSERT OR IGNORE INTO salt (one, salt) VALUES (1, ?)", hex(crypto.getRandomValues(new Uint8Array(16))));
    const [{ salt }] = this.#all("SELECT salt FROM salt");
    return hex(new Uint8Array(await crypto.subtle.digest("SHA-256", new TextEncoder().encode(`${salt} ${network(ip)}`)))).slice(0, 32);
  }

  /** May this one make a new box now? */
  async let(ip) {
    this.#all("CREATE TABLE IF NOT EXISTS salt (one INTEGER PRIMARY KEY CHECK (one = 1), salt TEXT NOT NULL)");
    this.#all("CREATE TABLE IF NOT EXISTS made (who TEXT NOT NULL, at INTEGER NOT NULL)");
    const who = await this.#scrambled(ip);
    const now = this.#now(); // nothing waits from here, so two at once are counted one after the other
    this.#all("DELETE FROM made WHERE at <= ?", now - DAY);
    const [{ mine, all }] = this.#all("SELECT COUNT(*) AS \"all\", COUNT(CASE WHEN who = ? THEN 1 END) AS mine FROM made", who);
    if (mine >= NEW.perAddress || all >= NEW.perDay) return false;
    this.#all("INSERT INTO made (who, at) VALUES (?, ?)", who, now);
    if ((await this.#storage.getAlarm()) === null) await this.#storage.setAlarm(now + DAY + 1000);
    return true;
  }

  /** Nothing is kept once the last day's have gone, the random part included. */
  async alarm() {
    this.#all("DELETE FROM made WHERE at <= ?", this.#now() - DAY);
    const [{ first }] = this.#all("SELECT MIN(at) AS first FROM made");
    if (first === null) await this.#storage.deleteAll();
    else await this.#storage.setAlarm(first + DAY + 1000);
  }
}
