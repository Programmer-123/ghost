// Keeping a coach's players the same on every device they've signed in on. A round reads what another device saved,
// puts it together with what is here (book.ts), keeps that in this browser, and saves it for the others. Any step can
// fail, or the page can close in the middle, and the next round carries on without losing or doubling anything.
//
// The browser itself is behind `Disk`, so engine.test.ts runs whole coaches with several phones on Node.

import type { Touched } from "../coach/touched";
import { Trouble, api, type Api, type DoorKind, type Fetch, type Way, type Why } from "./api";
import { addressOf, newBox as newPost, openLetter } from "./letter";
import { BOOK_VERSION, EMPTY_BOOK, ME, broughtBack, planOfPic, readBoxed, readLocal, sameBook, samePics, together, writeLocal, type Book, type Pics } from "./book";
import { doorOf, fromText, keysOf, lockJson, lockMaster, nameOfPicture, newMaster, open, openJson, openMaster, random, seal, secretText, toText, tokenOf, type Keys } from "./lock";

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
  /** What the last save held, for as long as it isn't known whether it arrived. */
  tried?: { n: number; book: Book };
  /** Pictures only this device has, until they are in a version that arrived. The list of what was changed (`touched`)
   *  doesn't have one from before the coach signed in here. */
  owes?: string[];
  /** The first way in, until the server has it. Nothing counts as saved before then: this device could be lost. */
  door?: { name: string; kind: DoorKind; body: string; token: string };
  /** A spare key the coach hasn't said they've kept, so that it can be shown again. */
  spare?: string;
  /** The key of the box this one takes over from, until that box is gone. */
  old?: Bytes;
  /** The coach's letterbox, for what their players send: where it is, the key it gives out, and the one that opens it. */
  post?: Post;
};
type Post = { address: string; key: string; opens: Bytes };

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
  /** Every picture there could be for this plan, or for the coach (`ME`). */
  pictureKeys(plan: string): string[];
  picture(key: string): Promise<Bytes | null>;
  /** `changed` when the other devices don't have it. */
  putPicture(key: string, payload: Bytes, changed?: boolean): Promise<void>;
  dropPicture(key: string): Promise<void>;
  /** What came in letters, put in the coach's list (letters.ts). `keep` = this one had better wait. */
  take(letters: string[]): { changed: boolean; keep: boolean[] };
  /** Where the links this browser makes send their counts. */
  address(address: string | null): void;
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
  /** A spare key they haven't said they've kept. */
  spare: string | null;
  /** The coach's other devices are being shut out, and aren't yet. */
  shutting: boolean;
};
const SIGNED_OUT: Status = { signed: false, busy: false, owed: false, at: null, trouble: null, pictures: 0, spare: null, shutting: false };
export type EngineTrouble = NonNullable<Status["trouble"]>;
class Stop extends Error {
  constructor(readonly why: EngineTrouble) {
    super(why);
  }
}
const whyOf = (e: unknown): EngineTrouble => (e instanceof Trouble || e instanceof Stop ? e.why : "later");

/** The most the server takes, less what locking adds (site/keep/book.mjs). */
const PICTURE_MOST = 1_949_900;
const LINK_MINUTES = 10;
/** How long a letter waits for a player none of the coach's devices has saved. */
const UNKNOWN_MS = 14 * 86_400_000;
/** How long to leave it before sending pictures again when there was no room for them. */
const FULL_MS = 3_600_000;

export type Options = { disk: Disk; fetch: Fetch; /** Players' counts come in by themselves. */ posting?: boolean; now?: () => number; /** One round at a time, whatever tab it's in. */ alone?: <T>(work: () => Promise<T>) => Promise<T> };

export function engine({ disk, fetch, posting = false, now = Date.now, alone = (work) => work() }: Options) {
  let status: Status = { ...SIGNED_OUT, signed: null };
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

  const localPics = (book: Omit<Book, "pics"> | null) => [ME, ...(book?.plans ?? []).map((p) => p.id as string)].flatMap(disk.pictureKeys);

  async function openBook(keys: Keys, body: string, version?: number): Promise<Book> {
    const boxed = await openJson(keys.book, "book", body).then(readBoxed, () => null);
    if (!boxed || (version !== undefined && boxed.n !== version)) throw new Stop("locked");
    if (boxed.v > BOOK_VERSION) throw new Stop("newer");
    return boxed;
  }

  let changed = false; // since the round began, so it should be quick about the pictures
  /** The last letter this page has looked at and left where it was, since the players last changed. */
  let left = 0;
  /** One round. `last` = the page is closing: save what is owed and don't start on anything else. */
  async function round(last: boolean): Promise<void> {
    let s = await disk.load();
    if (!s) return tell({ ...SIGNED_OUT, busy: status.busy });
    tell({ signed: true, at: s.at, spare: s.spare ?? null, shutting: Boolean(s.old) });
    const { keys, ask } = await with_(s);
    let missing: string[] = [];
    let next = EMPTY_BOOK;

    for (let tries = 0; ; tries += 1) {
      if (tries === 5) throw new Stop("busy"); // another device is saving again and again
      // A browser that has cleared its page hasn't removed anybody, so what it is missing means nothing.
      const cleared = disk.wrote() === null || disk.raw() === null;
      let base: Book | null = cleared ? null : s.base;
      const local = readLocal(disk.raw());
      const people = new Set<unknown>([ME, ...(local?.plans ?? []).map((p) => p.id), ...(local?.gone ?? [])]);
      // A picture whose player isn't stored yet waits for them, or it would be taken for one of somebody removed.
      const done = Object.fromEntries(Object.entries(disk.touched()).filter(([key]) => people.has(planOfPic(key))));
      const have: Pics = { ...s.have };
      const own = [...new Set([...Object.keys(done), ...(s.owes ?? [])])];
      for (const key of base ? own : localPics(local)) {
        const payload = await disk.picture(key);
        if (payload) have[key] = await nameOfPicture(keys.names, payload);
        else delete have[key];
      }

      const here = (): Book => ({ ...(readLocal(disk.raw()) ?? EMPTY_BOOK), pics: have });
      const how = { wrote: disk.wrote() ?? undefined, touched: own };
      // Something to save, and as far as this device knows the last version is still the newest: try that first.
      const ahead = base && tries === 0 && !s.tried ? together(base, here(), base, how) : null;
      const owed = !base || (ahead ? !(sameBook(ahead, base) && samePics(ahead.pics, base.pics)) : status.owed);
      tell({ owed });
      let theirs: Book = s.base ?? EMPTY_BOOK;
      let version: number | null = s.version;
      missing = [];
      // A new box is saved without looking, unless an earlier try may have made it.
      if (s.making ? s.tried : !(ahead && owed)) {
        if (last) return;
        const { making, tried }: Saved = s;
        const got: Awaited<ReturnType<Api["read"]>> | null = await ask.read(base ? s.version : null).catch((e) => {
          if (making && whyOf(e) === "gone") return null;
          throw e;
        });
        if (got) {
          if (s.version !== null && got.version < s.version) base = null; // the server went back to an earlier day
          if (got.book !== undefined) theirs = await openBook(keys, got.book, got.version);
          else if (!base) throw new Stop("later");
          version = got.version;
          missing = got.missing;
          // This device's own last save, whose answer was lost. What differs from it was changed here since.
          if (!cleared && tried?.n === version && sameBook(theirs, tried.book) && samePics(theirs.pics, tried.book.pics)) base = theirs;
          s = { ...s, making: undefined };
        }
        s = { ...s, tried: undefined };
      }

      // From here to put() nothing waits, so a ball tapped meanwhile is either in this round or in the next.
      const raw = disk.raw();
      const mine = here();
      next = together(base, mine, theirs, { ...how, joining: s.version === null && !base && !s.making });
      if (raw === null || !sameBook(next, mine)) disk.put(writeLocal(raw, next));
      disk.sign(true);

      if (!s.base || !sameBook(next, s.base)) left = 0; // a letter may be for somebody who has just been added
      if (!s.making && sameBook(next, theirs) && samePics(next.pics, theirs.pics)) {
        s = { ...s, version, base: next, have, owes: undefined };
      } else {
        const n: number = (version ?? 0) + 1;
        const body = await lockJson(keys.book, "book", { v: BOOK_VERSION, n, ...next });
        // What was read is remembered before the save is tried, so a save that fails is only tried again.
        s = { ...s, version, base: s.making ? null : theirs, have, tried: { n, book: next }, owes: Object.keys(next.pics).filter((k) => next.pics[k] !== theirs.pics[k]) };
        await disk.save(s);
        try {
          const saved = await ask.write(version, body, [...new Set(Object.values(next.pics))], last && body.length < 50_000);
          s = { ...s, version: saved.version, base: next, have, making: undefined, tried: undefined, owes: undefined };
          missing = saved.missing;
        } catch (e) {
          if (whyOf(e) !== "clash") throw e;
          s = { ...s, making: undefined, tried: undefined };
          continue;
        }
      }
      if (!s.door) s = { ...s, at: now() };
      await disk.save(s);
      disk.untouch(done);
      break;
    }
    if (s.door) {
      if (last) return;
      const { name, kind, body, token } = s.door;
      await ask.putDoor(name, kind, body, { token });
      s = { ...s, door: undefined, at: now() };
      await disk.save(s);
    }
    tell({ owed: changed, at: s.at, trouble: null });
    if (last) return;
    if (posting) s = await letters(s, keys, ask);
    const all = await pictures(s, next, missing, keys, ask);
    if (all?.old) {
      // Everything is in the new box, so the old one can go, and whoever has only its key is shut out. The letterbox comes
      // along, locked again, or the links the coach has sent would lead nowhere.
      await api(fetch, await tokenOf(all.old)).move(keys.token, all.post && (await lockPost(keys, all.post.opens)));
      await disk.save({ ...all, old: undefined });
      tell({ shutting: false });
    }
  }

  const lockPost = async (keys: Keys, opens: Bytes) => toText(await seal(keys.post, "post", opens));
  /**
   * What the coach's players have sent, taken into the list. Everything here has just been saved, so a letter with nothing
   * new in it is safely in there, and is cleared. One with something new is saved by the next round, which then finds
   * nothing new in it. So a letter only ever goes once what was in it is on the server, whatever fails in between.
   * Whatever goes wrong here, the saving itself has worked, and the next round looks again.
   */
  async function letters(s: Saved, keys: Keys, ask: Api): Promise<Saved> {
    try {
      if (!s.post) {
        if (s.old) return s; // the old box's comes along with everything else
        const mine = await newPost();
        const { address, key, body } = await ask.makePost(mine.key, await lockPost(keys, mine.opens));
        if ((await addressOf(key)) !== address) return s;
        s = { ...s, post: { address, key, opens: await open(keys.post, "post", fromText(body)) } };
        await disk.save(s);
        left = 0;
      }
      const post = s.post!;
      disk.address(post.address);
      if (s.old) return s; // it isn't the new box's yet
      for (let more = true; more; ) {
        const got = await ask.letters(post.address, left);
        more = got.more;
        if (!got.letters.length) break;
        const words = await Promise.all(got.letters.map((l) => openLetter(post, l.body).catch(() => "")));
        if (changed) break; // so what is here may not be saved, and another round follows
        const took = disk.take(words);
        if (took.changed) {
          changed = true;
          break;
        }
        const done = got.letters.filter((l, i) => !took.keep[i] || now() - l.at > UNKNOWN_MS).map((l) => l.n);
        if (done.length) await ask.clear(post.address, done);
        left = got.letters.at(-1)!.n;
      }
    } catch (e) {
      if (whyOf(e) === "gone" && s.post) {
        s = { ...s, post: undefined }; // the next round makes another, or finds the one another device made
        await disk.save(s);
      }
    }
    return s;
  }

  /** Pictures that came and couldn't be opened or shown, so they aren't fetched again each round. */
  const spoilt = new Set<string>();
  /** There was no room for these pictures, and when that was. */
  let full: { why: "full" | "soon"; at: number; pics: Pics } | null = null;
  /** The pictures the others haven't been given, then the ones this device doesn't have. Answers with what this device
   *  then remembers, or null when it stopped because something here had changed. */
  async function pictures(s: Saved, book: Book, missing: string[], keys: Keys, ask: Api): Promise<Saved | null> {
    const have = { ...s.have };
    const keep = () => disk.save({ ...s, have: { ...have } });
    const wanted = new Set(missing);
    const out = Object.entries(book.pics).filter(([k, id]) => have[k] === id && wanted.delete(id)); // one of each
    const come = Object.entries(book.pics).filter(([k, id]) => have[k] !== id && !spoilt.has(id));
    const drop = Object.keys(have).filter((k) => !book.pics[k]);
    let left = out.length + come.length;
    let trouble: EngineTrouble | null = null;
    if (full && (now() - full.at >= FULL_MS || !samePics(full.pics, book.pics))) full = null; // something may have made room
    tell({ pictures: left });
    for (const [key, id] of out) {
      if (changed) return null;
      if (!full) {
        const payload = await disk.picture(key);
        if (payload && payload.length > PICTURE_MOST) trouble = "size";
        else if (payload && (await nameOfPicture(keys.names, payload)) === id) {
          try {
            await ask.putPicture(id, await seal(keys.picture, `picture ${id}`, payload));
          } catch (e) {
            const why = whyOf(e);
            if (why !== "full" && why !== "soon") throw e;
            full = { why, at: now(), pics: book.pics };
          }
        }
      }
      tell({ pictures: (left -= 1) });
    }
    for (const [key, id] of come) {
      if (changed) return null;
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
    tell({ trouble: full && out.length ? full.why : trouble });
    return { ...s, have };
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
    await ask.putDoor(door.name, kind, await lockMaster(door, s.master), { minutes });
  }
  /** A box that isn't there yet, and the way in to it. */
  async function newBox(kind: "passkey" | "spare", secret: Bytes): Promise<Saved> {
    const master = newMaster();
    const { name, token, ...door } = await doorOf(secret);
    return { master, version: null, base: null, have: {}, at: null, making: true, door: { name, token, kind, body: await lockMaster({ name, token, ...door }, master) }, ...(kind === "spare" ? { spare: secretText(secret) } : {}) };
  }
  const begun = async (s: Saved) => {
    await disk.save(s);
    disk.sign(true);
    tell({ signed: true, owed: true, at: null, spare: s.spare ?? null, shutting: Boolean(s.old) });
  };
  /** The first round, as far as the players: their pictures can take minutes, and carry on by themselves. */
  const begin = async (s: Saved) => {
    await begun(s);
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

    /** Starts saving, with the first way in. When that can't be done now, `status` says so and it carries on by itself. */
    async start(kind: "passkey" | "spare", secret: Bytes): Promise<void> {
      await alone(async () => {
        if (await disk.load()) throw new Stop("clash");
      });
      await begin(await newBox(kind, secret));
    },
    /** They've put the spare key somewhere safe, so this device needn't remember it. */
    async kept(): Promise<void> {
      tell({ spare: null });
      await alone(async () => {
        const s = await disk.load();
        if (s?.spare) await disk.save({ ...s, spare: undefined });
      });
    },
    /** Shuts out every other device, link and spare key, by saving everything again under a new key, which only this
     *  device and this way in have. What can't be done now is done by the rounds that follow. */
    async shutOut(kind: "passkey" | "spare", secret: Bytes): Promise<void> {
      await sync();
      stopped();
      if (status.owed || status.pictures || status.shutting) throw new Stop("later"); // the old box may have what isn't here
      const box = await newBox(kind, secret);
      await alone(async () => {
        const s = await disk.load();
        if (!s) throw new Stop("gone");
        await begun({ ...box, old: s.master, post: s.post });
      });
      await sync();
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
      return s && !s.making ? `Bearer ${await tokenOf(s.master)}` : null;
    },

    ways: async (): Promise<Way[]> => (await mustBe()).ask.ways(),
    dropWay: async (name: string) => void (await (await mustBe()).ask.dropDoor(name)),

    days: async (): Promise<number[]> => (await mustBe()).ask.days(),
    /** Adds back who and what was there at the end of that day. Nothing that is here now goes. Answers with how many of
     *  their pictures couldn't be fetched, for them to try again. */
    async goBack(day: number): Promise<number> {
      const { s, keys, ask } = await mustBe();
      const then = await openBook(keys, await ask.day(day));
      const raw = disk.raw();
      const now = readLocal(raw) ?? EMPTY_BOOK;
      const next: Book = { ...broughtBack(now, then), pics: {} };
      disk.put(writeLocal(raw, next));
      const here = new Set(next.plans.map((p) => p.id));
      const want = Object.entries(then.pics).filter(([key]) => !s.base?.pics[key] && !s.have[key] && here.has(planOfPic(key)));
      let left = want.length;
      for (const [key, id] of want) {
        const sealed = await ask.picture(id).catch((e) => whyOf(e));
        if (typeof sealed === "string" && sealed !== "gone") break; // no signal, so none of the rest would come either
        const payload = typeof sealed === "string" ? null : await open(keys.picture, `picture ${id}`, sealed as Bytes).catch(() => null);
        if (payload) await disk.putPicture(key, payload, true);
        left -= 1;
      }
      await sync();
      if (!left) stopped();
      return left;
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
      const { s, ask } = await mustBe();
      if (s.old) await api(fetch, await tokenOf(s.old)).erase();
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
      disk.address(null);
      disk.untouch(disk.touched());
    });
    tell({ ...SIGNED_OUT, busy: status.busy });
  }
}
export type Engine = ReturnType<typeof engine>;
