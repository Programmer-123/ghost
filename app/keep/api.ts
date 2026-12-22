// Asking the store on the server (site/keep/README.md has every question). What goes in and comes out is locked already.

/** Why it didn't work. "gone" = there is no such box, way in or picture. "later" = try again, nothing is lost. "gate" =
 *  too many new boxes today. "soon" = a new box takes more pictures each day. "last" = the only way in left, "doors" = as
 *  many as there can be. */
export type Why = "offline" | "gone" | "clash" | "busy" | "gate" | "full" | "soon" | "size" | "last" | "doors" | "later";
export class Trouble extends Error {
  constructor(readonly why: Why) {
    super(why);
  }
}

export type DoorKind = "passkey" | "spare" | "device";
export type Way = { name: string; kind: DoorKind; made: number };
export type Fetch = (path: string, init: RequestInit) => Promise<Response>;

const WHY: Record<number, Why> = { 404: "gone", 409: "clash", 413: "size", 429: "busy", 507: "full" };
/** When the store says more than the number does. */
const SAID: readonly unknown[] = ["gate", "soon", "last", "doors"] satisfies Why[];
const LONGEST_MS = 30_000;

/** A letter in the coach's letterbox. `n` goes up with each that arrives. */
export type Letter = { n: number; body: string; at: number };

/** `token` says whose box it is. A player's phone has none. */
export function api(fetch: Fetch, token: string | null) {
  const ask = async (method: string, path: string, body?: unknown, last = false): Promise<Response> => {
    const raw = body instanceof Uint8Array;
    let got: Response;
    try {
      got = await fetch(`/api/keep/${path}`, {
        method,
        headers: token === null ? {} : { authorization: `Bearer ${token}` },
        body: body === undefined ? undefined : raw ? (body as Uint8Array<ArrayBuffer>) : JSON.stringify(body),
        cache: "no-store",
        credentials: "omit",
        // A page being closed can't wait for an answer, and the browser only lets a small message outlive it.
        ...(last ? { keepalive: true } : { signal: AbortSignal.timeout?.(LONGEST_MS) }),
      });
    } catch {
      throw new Trouble("offline");
    }
    if (got.ok) return got;
    // A 404 that isn't the store's own (a site that has it switched off, a page in between) must never look like "gone".
    const said = await got.json().then((v) => (v as { error?: string } | null)?.error, () => undefined);
    if (SAID.includes(said)) throw new Trouble(said as Why);
    throw new Trouble(got.status === 404 && said !== "gone" ? "later" : (WHY[got.status] ?? "later"));
  };
  const json = async <T>(...q: Parameters<typeof ask>) => (await ask(...q)).json() as Promise<T>;
  return {
    read: (since: number | null) => json<{ version: number; book?: string; missing: string[] }>("GET", since === null ? "book" : `book?since=${since}`),
    write: (was: number | null, book: string, pictures: string[], last = false) => json<{ version: number; missing: string[] }>("PUT", "book", { was, book, pictures }, last),
    erase: () => ask("DELETE", "book"),
    /** Everything is saved in a new box now, whose token is `to`, and this one goes. */
    move: (to: string, /** What opens the letterbox, locked for the new box. */ post?: string) => ask("POST", "move", { to, post }),
    picture: async (id: string) => new Uint8Array(await (await ask("GET", `pictures/${id}`)).arrayBuffer()),
    putPicture: (id: string, sealed: Uint8Array<ArrayBuffer>) => ask("PUT", `pictures/${id}`, sealed),
    days: async () => (await json<{ days: number[] }>("GET", "days")).days,
    day: async (day: number) => (await json<{ book: string }>("GET", `days/${day}`)).book,
    forget: () => ask("DELETE", "days"),
    ways: async () => (await json<{ doors: Way[] }>("GET", "doors")).doors,
    /** `token` is the door's own, and lets it be pointed here from another box. */
    putDoor: (name: string, kind: DoorKind, body: string, { minutes, token }: { minutes?: number; token?: string } = {}) => ask("PUT", `doors/${name}`, { kind, body, minutes, token }),
    dropDoor: (name: string) => ask("DELETE", `doors/${name}`),
    /** What is behind a way in. The token is the door's own. */
    take: async () => (await json<{ body: string }>("GET", "door")).body,

    /** The coach's letterbox: this one, unless another device has made theirs already. */
    makePost: (key: string, body: string) => json<{ address: string; key: string; body: string }>("PUT", "post", { key, body }),
    letters: (address: string, after: number) => json<{ letters: Letter[]; more: boolean }>("GET", `post/${address}/letters?after=${after}`),
    clear: (address: string, letters: number[]) => ask("DELETE", `post/${address}/letters`, { letters }),
    /** For a player's phone: what to lock a letter with, and putting it in. */
    postKey: async (address: string) => (await json<{ key: string }>("GET", `post/${address}`)).key,
    drop: (address: string, slot: string, body: string, last = false) => json<{ away: boolean }>("PUT", `post/${address}/${slot}`, { body }, last),
  };
}
export type Api = ReturnType<typeof api>;
