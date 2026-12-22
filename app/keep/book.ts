// What is saved for a coach, and how what this device has and what another device saved are put together. Both sides
// are set against the last version this device saw, so a count added here and a cue reworded there both stay.
//
// The rules: a field only one side changed is that side's. Counts, and any other list, keep what either side added. When
// both changed the same words, this device's stay, and when both put a player on a practice step, the later one does. A
// player removed on one device is removed on all of them, whatever another had to say about them; but only when the page
// wrote down that they were removed (`gone`). A player who is just missing, because the browser cleared itself or two
// screens saved at once, comes back. A count the coach took off (`out`) goes the same way.
//
// It works on plans as they were stored, not as this page reads them, so a tab left open from before a new kind of field
// existed can't lose it for everybody. No React and no browser, so book.test.ts can run it.

import { LIMITS, readPlan, sameName } from "../coach/plan";
import { FIELDS } from "./fields";

export type Raw = Record<string, unknown>;
/** `pics` has a picture's name for every one that is kept: "s:<plan>:<slot>" a swing picture, "b:<plan>:<side>" a body
 *  check, and "m:me:photo" the coach's own. */
export type Pics = Record<string, string>;
export type Book = { coach: string; /** Their line, number and booking page. */ by: Record<string, string>; /** Names they went by before. */ was: string[]; plans: Raw[]; teams: Raw[]; /** The ids of plans and teams that were removed. */ gone: string[]; pics: Pics };
export const EMPTY_BOOK: Book = { coach: "", by: {}, was: [], plans: [], teams: [], gone: [], pics: {} };

/** Goes up when an older page would do harm by writing. It then says to load the page again. */
export const BOOK_VERSION = 1;
export type Boxed = Book & { v: number; /** The version it was saved as, so an old one can't be passed off as new. */ n: number };

/** These say one thing between them, so they change together. */
const TOGETHER = ["fix", "cue", "drill"];

/** The same whatever order it was written in. */
export function stable(v: unknown): string {
  if (Array.isArray(v)) return `[${v.map(stable).join()}]`;
  if (v && typeof v === "object") return `{${Object.entries(v).filter(([, x]) => x !== undefined).sort(([a], [b]) => (a < b ? -1 : 1)).map(([k, x]) => `${JSON.stringify(k)}:${stable(x)}`).join()}}`;
  return JSON.stringify(v) ?? "null";
}
export const same = (a: unknown, b: unknown) => stable(a) === stable(b);

const rows = (v: unknown): Raw[] => (Array.isArray(v) ? v.filter((p): p is Raw => Boolean(p) && typeof p === "object" && typeof (p as Raw).id === "string") : []);
const once = (all: Raw[]) => all.filter((p, i) => all.findIndex((o) => o.id === p.id) === i);
const texts = (v: unknown): Record<string, string> => Object.fromEntries(Object.entries(v && typeof v === "object" ? v : {}).filter((e): e is [string, string] => typeof e[1] === "string"));
const picsOf = (v: unknown): Pics => Object.fromEntries(Object.entries(texts(v)).filter(([, name]) => /^[\w-]{22}$/.test(name)));
/** The coach themselves, as the page or another device wrote them down. */
const coachOf = (o: Raw) => ({ coach: typeof o.coach === "string" ? o.coach : "", by: texts(o.by), was: (Array.isArray(o.was) ? o.was : []).filter((n): n is string => typeof n === "string") });

/** Whoever is there hasn't gone, so bringing somebody back takes them off the list. */
function removed(v: unknown, plans: Raw[], teams: Raw[]): string[] {
  const here = new Set([...plans, ...teams].map((p) => p.id));
  return [...new Set((Array.isArray(v) ? v : []).filter((x): x is string => typeof x === "string" && !here.has(x)))].slice(-LIMITS.gone);
}

/** A book as it came out of its lock, or null when it can't be one. */
export function readBoxed(v: unknown): Boxed | null {
  const o = v as Raw | null;
  if (!o || typeof o !== "object" || typeof o.v !== "number" || typeof o.n !== "number") return null;
  const [plans, teams] = [once(rows(o.plans)), once(rows(o.teams))];
  return { v: o.v, n: o.n, ...coachOf(o), plans, teams, gone: removed(o.gone, plans, teams), pics: picsOf(o.pics) };
}

/** What this browser has, without the made-up players. Null when it has nothing stored at all. */
export function readLocal(raw: string | null): Omit<Book, "pics"> | null {
  let v: unknown;
  try {
    v = JSON.parse(raw ?? "null");
  } catch {
    return null;
  }
  if (!v || typeof v !== "object") return null;
  const o = v as Raw;
  const plans = once(rows(o.plans)).filter((p) => p.sample !== true && readPlan(p));
  const teams = once(rows(o.teams)).filter((p) => readPlan(p));
  return { ...coachOf(o), plans, teams, gone: removed(o.gone, plans, teams) };
}

/** What this browser stores, with the book's players in it. The set being tapped stays, and so do the made-up players
 *  until there is a real one. */
export function writeLocal(raw: string | null, book: Book): string {
  let was: Raw = {};
  try {
    was = (JSON.parse(raw ?? "null") as Raw | null) ?? {};
  } catch {}
  const open = was.open as Raw | null | undefined;
  const samples = book.plans.length + book.teams.length ? [] : rows(was.plans).filter((p) => p.sample === true);
  const plans = [...book.plans, ...samples];
  const there = (set: Raw | null | undefined) => Boolean(set && plans.some((p) => p.id === set.id)); // a set half done
  const next: Raw = { ...was, coach: book.coach, by: book.by, was: book.was, plans, open: there(open) ? open : null, held: rows(was.held).filter(there), teams: book.teams, gone: book.gone };
  for (const k of ["by", "was", "held", "teams", "gone"]) if (!Object.keys(next[k] as object).length) delete next[k];
  return JSON.stringify(next);
}

/** Two lists set against the one they both came from: what either added is there, and what either took out isn't. */
function lists(base: unknown[], mine: unknown[], theirs: unknown[]): unknown[] {
  const [was, here, there] = [base, mine, theirs].map((l) => new Set(l.map(stable)));
  const kept = theirs.filter((x) => here.has(stable(x)) || !was.has(stable(x)));
  return [...kept, ...mine.filter((x) => !there.has(stable(x)) && !was.has(stable(x)))];
}

/**
 * One player's plan. `mine` was written by a page that knows the fields in `wrote`. A field it has never heard of, and
 * so couldn't keep, hasn't been changed by it.
 */
function plan(base: Raw, mine: Raw, theirs: Raw, wrote: readonly string[]): Raw {
  const known = (readPlan(base) ?? base) as Raw; // as this page would have stored what it was given
  const here = (k: string) => (k in mine || wrote.includes(k)) && !same(mine[k], known[k]) && !same(mine[k], base[k]);
  const there = (k: string) => !same(theirs[k], base[k]);
  const all = new Set([...Object.keys(theirs), ...Object.keys(mine), ...Object.keys(base)]);
  const words = TOGETHER.some(here);
  const out: Raw = {};
  for (const k of all) {
    const mineIt = TOGETHER.includes(k) ? words : here(k);
    if (!mineIt) out[k] = theirs[k];
    else if (k === NEWEST && there(k)) out[k] = newest(mine[k], theirs[k]);
    else if (there(k) && Array.isArray(mine[k]) && Array.isArray(theirs[k])) out[k] = lists(Array.isArray(base[k]) ? base[k] : [], mine[k], theirs[k]);
    else out[k] = mine[k];
  }
  return taken(Object.fromEntries(Object.entries(out).filter(([, v]) => v !== undefined)));
}

/** A count the coach has taken off stays off, whoever else still had it. */
function taken(p: Raw): Raw {
  if (!Array.isArray(p.out) || !Array.isArray(p.counts)) return p;
  const which = (c: unknown) => stable([(c as Raw | null)?.at, (c as Raw | null)?.kind, Boolean((c as Raw | null)?.other)]);
  const out = new Set(p.out.map(which));
  return { ...p, counts: p.counts.filter((c) => !out.has(which(c))) };
}

/** Which practice step the coach put them on last, when two devices say different things. */
const NEWEST = "practice";
const newest = (a: unknown, b: unknown) => ((Number((b as Raw | undefined)?.at) || 0) > (Number((a as Raw | undefined)?.at) || 0) ? b : a);

const lastCount = (p: Raw) => Math.max(0, ...(Array.isArray(p.counts) ? p.counts : []).map((c) => Number((c as Raw | null)?.at) || 0));

/** The same player in two books that have never met: every count of both, the rest from whichever has the newest count. */
function meet(mine: Raw, theirs: Raw): Raw {
  const [one, two] = lastCount(mine) > lastCount(theirs) ? [mine, theirs] : [theirs, mine];
  return taken(Object.fromEntries([...new Set([...Object.keys(one), ...Object.keys(two)])].map((k) => [k, Array.isArray(one[k]) && Array.isArray(two[k]) ? lists([], one[k], two[k]) : k === NEWEST ? newest(one[k], two[k]) : (one[k] ?? two[k])])));
}

/** `full` = the other side's list of who was removed has no more room, so somebody it had and doesn't was removed. */
function plans(base: Raw[], mine: Raw[], theirs: Raw[], gone: Set<string>, wrote: readonly string[], full: boolean): Raw[] {
  const by = (l: Raw[]) => new Map(l.map((p) => [p.id, p]));
  const [was, here, there] = [by(base), by(mine), by(theirs)];
  const all = theirs.map((t) => {
    const [b, m] = [was.get(t.id), here.get(t.id)];
    return !m ? t : b ? plan(b, m, t, wrote) : meet(m, t);
  });
  return [...all, ...mine.filter((m) => !there.has(m.id) && !(full && was.has(m.id)))].filter((p) => !gone.has(p.id as string));
}

/** The coach's name and details. Each is whichever side changed it, and this device's when both did. */
function coach(base: Book | null, mine: Book, theirs: Book): Pick<Book, "coach" | "by" | "was"> {
  const one = (was: string | undefined, here: string | undefined, there: string | undefined) => (!base ? there || here : here !== was ? here : there);
  const name = one(base?.coach, mine.coach, theirs.coach) ?? "";
  const by = [...new Set([...Object.keys(theirs.by), ...Object.keys(mine.by)])].flatMap((k) => {
    const v = one(base?.by[k], mine.by[k], theirs.by[k]);
    return v ? [[k, v] as const] : [];
  });
  // A name that gave way here is still one their players' links can say.
  const lost = !base ? [mine.coach, theirs.coach] : mine.coach !== base.coach && theirs.coach !== base.coach ? [theirs.coach] : [];
  const was = [...(lists(base?.was ?? [], mine.was, theirs.was) as string[]), ...lost].filter((n, i, all) => n && !sameName(n, name) && all.findIndex((o) => sameName(o, n)) === i);
  return { coach: name, by: Object.fromEntries(by), was: was.slice(-LIMITS.was) };
}

/** Whose picture it is when it's the coach's own. No player's id is this short. */
export const ME = "me";
/** A picture's plan, from its name in `pics`, or the coach. */
export const planOfPic = (key: string) => key.split(":")[1];

/**
 * This device's players and another's, as one. `base` is the last version this device saw, or null when it hasn't seen
 * one, and then nothing is taken away but what either has written down as gone. `touched` are the pictures changed here
 * since: `mine.pics` has their new names, and those that were dropped aren't in it. `joining` = the two have never met,
 * and then nobody goes who is on either: a player tidied off a laptop last year may be the one being coached on the phone.
 */
export function together(base: Book | null, mine: Book, theirs: Book, { wrote = FIELDS, touched = [], joining = false }: { wrote?: readonly string[]; touched?: readonly string[]; joining?: boolean } = {}): Book {
  const was = base ?? EMPTY_BOOK;
  const met = new Set(joining ? [mine.plans, mine.teams, theirs.plans, theirs.teams].flat().map((p) => p.id) : []);
  const gone = (lists(was.gone, mine.gone, theirs.gone) as string[]).filter((id) => !met.has(id)).slice(-LIMITS.gone);
  const full = theirs.gone.length >= LIMITS.gone;
  const out = new Set(gone);
  const all = plans(was.plans, mine.plans, theirs.plans, out, wrote, full).slice(-LIMITS.players);
  const pics = base ? { ...theirs.pics } : { ...mine.pics, ...theirs.pics };
  if (base) {
    for (const k of touched) {
      if (mine.pics[k]) pics[k] = mine.pics[k];
      else delete pics[k];
    }
  }
  const here = new Set([ME, ...all.map((p) => p.id)]);
  return {
    ...coach(base, mine, theirs),
    plans: all,
    teams: plans(was.teams, mine.teams, theirs.teams, out, wrote, full).slice(-LIMITS.teams),
    gone,
    pics: Object.fromEntries(Object.entries(pics).filter(([k]) => here.has(planOfPic(k))).sort(([a], [b]) => (a < b ? -1 : 1))),
  };
}

/** What an earlier day can add to a player who is still here. */
const LISTS = ["counts", "lessons"];

/** What the browser has with an earlier day's book added to it. Nothing that is there now is taken away or reworded, and
 *  the coach's own details are as they are now: a number they've taken off doesn't come back with a player. */
export function broughtBack(now: Omit<Book, "pics">, then: Book): Omit<Book, "pics"> {
  const both = (p: Raw, o: Raw | undefined): Raw => {
    const more = LISTS.flatMap((k) => (Array.isArray(o?.[k]) ? [[k, lists([], Array.isArray(p[k]) ? p[k] : [], o[k])]] : []));
    return taken({ ...p, ...Object.fromEntries(more) });
  };
  const add = (l: Raw[], old: Raw[]) => [...l.map((p) => both(p, old.find((o) => o.id === p.id))), ...old.filter((o) => !l.some((p) => p.id === o.id))];
  const [plans, teams] = [add(now.plans, then.plans), add(now.teams, then.teams)];
  return { coach: now.coach, by: now.by, was: now.was, plans, teams, gone: removed(now.gone, plans, teams) };
}

export const sameBook = (a: Omit<Book, "pics">, b: Omit<Book, "pics">) => same([a.coach, a.by, a.was, a.plans, a.teams, a.gone], [b.coach, b.by, b.was, b.plans, b.teams, b.gone]);
export const samePics = (a: Pics, b: Pics) => same(a, b);
