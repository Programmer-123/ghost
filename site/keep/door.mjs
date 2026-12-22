// A way in to a coach's box. A door holds the box's key, locked with a secret that never reaches the server: what a
// passkey gives the coach's own phone, or what is in a spare key or a ten-minute link (app/keep/lock.ts). Its name is
// made from that secret too, so only someone who has it can even ask for the door. One Durable Object each.

export class Door {
  #storage;
  #now;
  constructor(storage, { now = Date.now } = {}) {
    this.#storage = storage;
    this.#now = now;
  }
  #all = (query, ...values) => this.#storage.sql.exec(query, ...values).toArray();
  #get() {
    if (!this.#all("SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'door'").length) return null;
    const door = this.#all("SELECT book, body, until, once FROM door")[0];
    return door && (door.until === null || door.until > this.#now()) ? door : null;
  }

  /** False when it is already another box's, unless whoever asks has shown that they can open it (`own`). */
  async put({ book, body, until, once, own }) {
    const has = this.#get();
    if (has && has.book !== book && !own) return false;
    this.#all("CREATE TABLE IF NOT EXISTS door (one INTEGER PRIMARY KEY CHECK (one = 1), book TEXT NOT NULL, body TEXT NOT NULL, until INTEGER, once INTEGER NOT NULL)");
    this.#all("INSERT OR REPLACE INTO door (one, book, body, until, once) VALUES (1, ?, ?, ?, ?)", book, body, until, once ? 1 : 0);
    if (until !== null) await this.#storage.setAlarm(until);
    return true;
  }

  /** The locked key, or null. A door that opens once is gone after this. */
  async take() {
    const door = this.#get();
    if (door?.once) await this.#clear();
    return door ? door.body : null;
  }

  /** Gone, if it is this box's door. */
  async erase(book) {
    if (this.#get()?.book === book) await this.#clear();
  }
  async alarm() {
    if (!this.#get()) await this.#clear();
  }
  async #clear() {
    await this.#storage.deleteAlarm();
    await this.#storage.deleteAll();
  }
}
