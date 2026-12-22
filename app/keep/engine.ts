// Keeping a coach's players the same on every device they've signed in on. A round reads what another device saved,
// puts it together with what is here (book.ts), keeps that in this browser, and saves it for the others. Any step can
// fail, or the page can close in the middle, and the next round carries on without losing or doubling anything.
//
// The browser itself is behind `Disk`, so engine.test.ts runs whole coaches with several phones on Node.

import type { Touched } from "../coach/touched";
import { Trouble, api, type Api, type DoorKind, type Fetch, type Way, type Why } from "./api";
import { BOOK_VERSION, EMPTY_BOOK, broughtBack, planOfPic, readBoxed, readLocal, sameBook, samePics, together, writeLocal, type Book, type Pics } from "./book";
import { doorOf, keysOf, lockJson, lockMaster, nameOfPicture, newMaster, open, openJson, openMaster, random, seal, secretText, type Keys } from "./lock";

type Bytes = Uint8Array<ArrayBuffer>;
/** What this device remembers of the coach's box. */
export type Saved = {
  master: Bytes;
  /** The newest version this device has seen, and what was in it. Null before the first. */
  version: number | null;
  base: Book | null;
  /** The pictures in this browser, as they were last named. */
  have: Pics;
  /** When everything here was last known to be saved. */
  at: number | null;
  /** The box is being made, and may not be there yet. */
  making?: boolean;
};

export type Disk = {
  load(): Promise<Saved | null>;
  save(s: Saved | null): Promise<void>;
  /** The players as this browser stores them, and storing them. */
  raw(): string | null;
  put(raw: string): void;
  /** The plan fields known to the page that stored them last, or null when the browser has been cleared since. */
  wrote(): readonly string[] | null;
  sign(on: boolean): void;
  touched(): Touched;
  untouch(done: Touched): void;
  /** Every picture there could be for this plan. */
  pictureKeys(plan: string): string[];
  picture(key: string): Promise<Bytes | null>;
  /** `changed` when the other devices don't have it. */
  putPicture(key: string, payload: Bytes, changed?: boolean): Promise<void>;
  dropPicture(key: string): Promise<void>;
};

export type Status = {
  /** Null until the browser has been asked. */
  signed: boolean | null;
  busy: boolean;
  /** Something here isn't saved yet. */
  owed: boolean;
  at: number | null;
  /** "newer" = another device has a newer page than this one. "locked" = what is saved doesn't open with this key. */
  trouble: Why | "newer" | "locked" | null;
  /** Swing pictures still on their way, in or out. */
  pictures: number;
};
export type EngineTrouble = NonNullable<Status["trouble"]>;
class Stop extends Error {
  constructor(readonly why: EngineTrouble) {
    super(why);
  }
}
const whyOf = (e: unknown): EngineTrouble => (e instanceof Trouble || e instanceof Stop ? e.why : "later");

/** The most the server takes, less what locking adds (site/keep/book.mjs). */
const PICTURE_MOST = 1_999_900;
const LINK_MINUTES = 10;

export type Options = { disk: Disk; fetch: Fetch; now?: () => number; /** One round at a time, whatever tab it's in. */ alone?: <T>(work: () => Promise<T>) => Promise<T> };

export function engine({ disk, fetch, now = Date.now, alone = (work) => work() }: Options) {
  let status: Status = { signed: null, busy: false, owed: false, at: null, trouble: null, pictures: 0 };
  const watchers = new Set<() => void>();
  const tell = (next: Partial<Status>) => {
    if (Object.entries(next).every(([k, v]) => status[k as keyof Status] === v)) return;
    status = { ...status, ...next };
    watchers.forEach((w) => w());
  };

  let known: { token: string; keys: Keys } | null = null;
  async function with_(s: Saved): Promise<{ keys: Keys; ask: Api }> {
    const token = secretText(s.master);
    if (known?.token !== token) known = { token, keys: await keysOf(s.master) };
    return { keys: known.keys, ask: api(fetch, known.keys.token) };
  }

  const localPics = (book: Omit<Book, "pics"> | null) => (book?.plans ?? []).flatMap((p) => disk.pictureKeys(p.id as string));

  async function openBook(keys: Keys, body: string, version?: number): Promise<Book> {
    const boxed = await openJson(keys.book, "book", body).then(readBoxed, () => null);
    if (!boxed || (version !== undefined && boxed.n !== version)) throw new Stop("locked");
    if (boxed.v > BOOK_VERSION) throw new Stop("newer");
    return boxed;
  }

  let changed = false; // since the round began, so it should be quick about the pictures
  /** One round. `last` = the page is closing: save what is owed and don't start on anything else. */
  async function round(last: boolean): Promise<void> {
    let s = await disk.load();
    tell({ signed: Boolean(s), ...(s ? { at: s.at } : { owed: false, trouble: null, pictures: 0 }) });
    if (!s) return;
    const { keys, ask } = await with_(s);
    let missing: string[] = [];
    let next = EMPTY_BOOK;

    for (let tries = 0; ; tries += 1) {
      if (tries === 5) throw new Stop("busy"); // another device is saving again and again
      // A browser that has cleared its page hasn't removed anybody, so what it is missing means nothing.
      const cleared = disk.wrote() === null || disk.raw() === null;
      let base = cleared ? null : s.base;
      const done = disk.touched();
      const have: Pics = { ...s.have };
      for (const key of base ? Object.keys(done) : localPics(readLocal(disk.raw()))) {
        const payload = await disk.picture(key);
        if (payload) have[key] = await nameOfPicture(keys.names, payload);
        else delete have[key];
      }

      const here = (): Book => ({ ...(readLocal(disk.raw()) ?? EMPTY_BOOK), pics: have });
      const how = { wrote: disk.wrote() ?? undefined, touched: Object.keys(done) };
      // Something to save, and as far as this device knows the last version is still the newest: try that first.
      const ahead = base && tries === 0 ? together(base, here(), base, how) : null;
      const owed = !base || (ahead ? !(sameBook(ahead, base) && samePics(ahead.pics, base.pics)) : status.owed);
      tell({ owed });
      let theirs: Book = s.base ?? EMPTY_BOOK;
      let version: number | null = s.version;
      missing = [];
      if (!s.making && !(ahead && owed)) {
        if (last) return;
        const got = await ask.read(base ? s.version : null);
        if (s.version !== null && got.version < s.version) base = null; // the server went back to an earlier day
        if (got.book !== undefined) theirs = await openBook(keys, got.book, got.version);
        else if (!base) throw new Stop("later");
        version = got.version;
        missing = got.missing;
      }

      // From here to put() nothing waits, so a ball tapped meanwhile is either in this round or in the next.
      const raw = disk.raw();
      const mine = here();
      next = together(base, mine, theirs, how);
      if (raw === null || !sameBook(next, mine)) disk.put(writeLocal(raw, next));
      disk.sign(true);

      if (!s.making && sameBook(next, theirs) && samePics(next.pics, theirs.pics)) {
        s = { ...s, version, base: next, have, at: now() };
      } else {
        const n = (version ?? 0) + 1;
        const body = await lockJson(keys.book, "book", { v: BOOK_VERSION, n, ...next });
        // What was read is remembered before the save is tried, so a save that fails is only tried again.
        s = { ...s, version, base: s.making ? null : theirs, have };
        await disk.save(s);
        try {
          const saved = await ask.write(version, body, [...new Set(Object.values(next.pics))], last && body.length < 50_000);
          s = { master: s.master, version: saved.version, base: next, have, at: now() };
          missing = saved.missing;
        } catch (e) {
          if (whyOf(e) !== "clash") throw e;
          s = { ...s, making: undefined };
          continue;
        }
      }
      await disk.save(s);
      disk.untouch(done);
      break;
    }
    tell({ owed: changed, at: s.at, trouble: null });
    if (!last) await pictures(s, next, missing, keys, ask);
  }

  /** Pictures that came and couldn't be opened or shown, so they aren't fetched again each round. */
  const spoilt = new Set<string>();
  /** The pictures the others haven't been given, then the ones this device doesn't have. */
  async function pictures(s: Saved, book: Book, missing: string[], keys: Keys, ask: Api): Promise<void> {
    const have = { ...s.have };
    const keep = () => disk.save({ ...s, have: { ...have } });
    const wanted = new Set(missing);
    const out = Object.entries(book.pics).filter(([k, id]) => have[k] === id && wanted.delete(id)); // one of each
    const come = Object.entries(book.pics).filter(([k, id]) => have[k] !== id && !spoilt.has(id));
    const drop = Object.keys(have).filter((k) => !book.pics[k]);
    let left = out.length + come.length;
    let trouble: EngineTrouble | null = null;
    tell({ pictures: left });
    for (const [key, id] of out) {
      if (changed) return;
      const payload = await disk.picture(key);
      if (payload && payload.length > PICTURE_MOST) trouble = "size";
      else if (payload && (await nameOfPicture(keys.names, payload)) === id) {
        try {
          await ask.putPicture(id, await seal(keys.picture, `picture ${id}`, payload));
        } catch (e) {
          if (whyOf(e) !== "full") throw e;
          trouble = "full";
        }
      }
      tell({ pictures: (left -= 1) });
    }
    for (const [key, id] of come) {
      if (changed) return;
      try {
        const payload = await open(keys.picture, `picture ${id}`, (await ask.picture(id)) as Bytes);
        if (!disk.touched()[key]) {
          await disk.putPicture(key, payload);
          have[key] = id;
          await keep();
        }
      } catch (e) {
        // Not there yet: the device that has it is still sending it.
        if (e instanceof Trouble && e.why !== "gone") throw e;
        if (!(e instanceof Trouble)) spoilt.add(id);
      }
      tell({ pictures: (left -= 1) });
    }
    for (const key of drop) {
      if (!disk.touched()[key]) await disk.dropPicture(key);
      delete have[key];
    }
    if (drop.length) await keep();
    tell({ trouble });
  }

  let running: Promise<void> | null = null;
  /** Everything saved, and everything fetched, as far as that can be done now. Never throws: `status` says how it went. */
  function sync({ last = false } = {}): Promise<void> {
    if (running) {
      changed = true; // the round that is running finishes what it's on, and another follows
      return running;
    }
    running = (async () => {
      tell({ busy: true });
      try {
        do {
          changed = false;
          await alone(() => round(last));
        } while (changed);
      } catch (e) {
        tell({ trouble: whyOf(e) });
      } finally {
        running = null;
        tell({ busy: false });
      }
    })();
    return running;
  }

  async function mustBe(): Promise<{ s: Saved; keys: Keys; ask: Api }> {
    const s = await disk.load();
    if (!s) throw new Stop("gone");
    return { s, ...(await with_(s)) };
  }
  async function addWay(kind: DoorKind, secret: Bytes, minutes?: number): Promise<void> {
    const { s, ask } = await mustBe();
    const door = await doorOf(secret);
    await ask.putDoor(door.name, kind, await lockMaster(door, s.master), minutes);
  }
  /** The first round, as far as the players: their pictures can take minutes, and carry on by themselves. */
  const begin = async (s: Saved) => {
    await disk.save(s);
    disk.sign(true);
    tell({ at: null });
    let stop = () => {};
    const there = new Promise<void>((done) => {
      const look = () => void (status.at !== null && done());
      watchers.add(look);
      stop = () => void watchers.delete(look);
    });
    await Promise.race([sync(), there]);
    stop();
  };
  const stopped = () => {
    if (status.trouble) throw new Stop(status.trouble);
  };

  return {
    status: () => status,
    watch(w: () => void) {
      watchers.add(w);
      return () => void watchers.delete(w);
    },
    sync,
    /** Something on this device has changed. */
    touch() {
      changed = true;
      if (status.signed) tell({ owed: true });
    },

    /** Starts saving, with the first way in. Throws when nothing could be saved, and then this device isn't signed in. */
    async start(kind: DoorKind, secret: Bytes): Promise<void> {
      await alone(async () => {
        if (await disk.load()) throw new Stop("clash");
      });
      await begin({ master: newMaster(), version: null, base: null, have: {}, at: null, making: true });
      if ((await disk.load())?.making) {
        const { trouble } = status;
        await forget();
        throw new Stop(trouble ?? "later");
      }
      await addWay(kind, secret);
    },
    /** What a way in opens, before this device joins it. Throws "gone" when there is nothing behind it. */
    async look(secret: Bytes): Promise<Bytes> {
      const door = await doorOf(secret);
      return openMaster(door, await api(fetch, door.token).take()).catch((e) => {
        throw e instanceof Trouble ? e : new Stop("locked");
      });
    },
    /** Signs this device in. Its own players join the ones that were saved. */
    async join(master: Bytes): Promise<void> {
      const s = await disk.load();
      if (s && secretText(s.master) !== secretText(master)) throw new Stop("clash");
      if (!s) await begin({ master, version: null, base: null, have: {}, at: null });
      else await sync();
    },

    addWay,
    /** A new secret that opens the box: a link's, for ten minutes, or a spare key's, until it is closed. */
    async newSecret(kind: "device" | "spare"): Promise<string> {
      const secret = random(32);
      await addWay(kind, secret, kind === "device" ? LINK_MINUTES : undefined);
      return secretText(secret);
    },
    /** The `Authorization` header that says which coach this is, for the rest of our own server, or null. Only ever sent to
     *  our own address: whoever has it can save over the box, though not read it. */
    async bearer(): Promise<string | null> {
      const s = await disk.load();
      return s && !s.making ? `Bearer ${(await keysOf(s.master)).token}` : null;
    },

    ways: async (): Promise<Way[]> => (await mustBe()).ask.ways(),
    dropWay: async (name: string) => void (await (await mustBe()).ask.dropDoor(name)),

    days: async (): Promise<number[]> => (await mustBe()).ask.days(),
    /** Adds back who and what was there at the end of that day. Nothing that is here now goes. */
    async goBack(day: number): Promise<void> {
      const { s, keys, ask } = await mustBe();
      const then = await openBook(keys, await ask.day(day));
      const raw = disk.raw();
      const now = readLocal(raw) ?? EMPTY_BOOK;
      const next: Book = { ...broughtBack(now, then), pics: {} };
      disk.put(writeLocal(raw, next));
      const here = new Set(next.plans.map((p) => p.id));
      for (const [key, id] of Object.entries(then.pics)) {
        if (s.base?.pics[key] || s.have[key] || !here.has(planOfPic(key))) continue;
        const payload = await ask.picture(id).then((sealed) => open(keys.picture, `picture ${id}`, sealed as Bytes), () => null);
        if (payload) await disk.putPicture(key, payload, true);
      }
      await sync();
      stopped();
    },
    /** The earlier days gone from the server now, instead of in two weeks. */
    forgetDays: async () => void (await (await mustBe()).ask.forget()),

    /** This device forgets the coach and their players, once everything is safely saved. */
    async leave(clear: () => Promise<void>): Promise<void> {
      await sync();
      stopped();
      if (status.owed || status.pictures) throw new Stop("later");
      await forget();
      await clear();
    },
    /** Everything that was saved, gone from the server, with every way in. The players on this device stay. */
    async erase(): Promise<void> {
      const { ask } = await mustBe();
      await ask.erase();
      await forget();
    },
    forget,
  };

  /** This device isn't signed in any more. Its players stay. */
  async function forget() {
    await alone(async () => {
      await disk.save(null);
      disk.sign(false);
      disk.untouch(disk.touched());
    });
    tell({ signed: false, owed: false, at: null, trouble: null, pictures: 0 });
  }
}
export type Engine = ReturnType<typeof engine>;
