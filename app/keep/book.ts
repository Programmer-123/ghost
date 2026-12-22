// What is saved for a coach, and how what this device has and what another device saved are put together. Both sides
// are set against the last version this device saw, so a count added here and a cue reworded there both stay.
//
// The rules: a field only one side changed is that side's. Counts, and any other list, keep what either side added. A
// player removed on one device is removed on all of them, whatever another had to say about them. When both changed the
// same words, this device's stay.
//
// It works on plans as they were stored, not as this page reads them, so a tab left open from before a new kind of field
// existed can't lose it for everybody. No React and no browser, so book.test.ts can run it.

import { LIMITS, readPlan, type Plan } from "../coach/plan";

export type Raw = Record<string, unknown>;
/** `pics` has a picture's name for every one that is kept: "s:<plan>:<slot>" a swing picture, "b:<plan>:<side>" a body check. */
export type Pics = Record<string, string>;
export type Book = { coach: string; plans: Raw[]; teams: Raw[]; pics: Pics };
export const EMPTY_BOOK: Book = { coach: "", plans: [], teams: [], pics: {} };

/** Goes up when an older page would do harm by writing. It then says to load the page again. */
export const BOOK_VERSION = 1;
export type Boxed = Book & { v: number; /** The version it was saved as, so an old one can't be passed off as new. */ n: number };

/** Every field a plan has in this page. A new field added to Plan has to be added here, which TypeScript insists on. */
const ALL: Record<keyof Plan, true> = { id: true, made: true, coach: true, player: true, hand: true, aim: true, fix: true, cue: true, drill: true, gap: true, other: true, counts: true, remote: true, noVideo: true, ended: true, sample: true, team: true };
export const FIELDS: readonly string[] = Object.keys(ALL);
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
const texts = (v: unknown): Pics => Object.fromEntries(Object.entries(v && typeof v === "object" ? v : {}).filter((e): e is [string, string] => typeof e[1] === "string" && /^[\w-]{22}$/.test(e[1])));

/** A book as it came out of its lock, or null when it can't be one. */
export function readBoxed(v: unknown): Boxed | null {
  const o = v as Raw | null;
  if (!o || typeof o !== "object" || typeof o.v !== "number" || typeof o.n !== "number") return null;
  return { v: o.v, n: o.n, coach: typeof o.coach === "string" ? o.coach : "", plans: once(rows(o.plans)), teams: once(rows(o.teams)), pics: texts(o.pics) };
}

/** What this browser has, without the made-up players. Null when it has nothing stored at all, which is not the same as
 *  a coach who removed everybody. */
export function readLocal(raw: string | null): Omit<Book, "pics"> | null {
  let v: unknown;
  try {
    v = JSON.parse(raw ?? "null");
  } catch {
    return null;
  }
  if (!v || typeof v !== "object") return null;
  const o = v as Raw;
  return { coach: typeof o.coach === "string" ? o.coach : "", plans: once(rows(o.plans)).filter((p) => p.sample !== true && readPlan(p)), teams: once(rows(o.teams)).filter((p) => readPlan(p)) };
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
  const { teams: _, ...rest } = was;
  return JSON.stringify({ ...rest, coach: book.coach, plans, open: open && plans.some((p) => p.id === open.id) ? open : null, ...(book.teams.length ? { teams: book.teams } : {}) });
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
    else if (there(k) && Array.isArray(mine[k]) && Array.isArray(theirs[k])) out[k] = lists(Array.isArray(base[k]) ? base[k] : [], mine[k], theirs[k]);
    else out[k] = mine[k];
  }
  return Object.fromEntries(Object.entries(out).filter(([, v]) => v !== undefined));
}

const lastCount = (p: Raw) => Math.max(0, ...(Array.isArray(p.counts) ? p.counts : []).map((c) => Number((c as Raw | null)?.at) || 0));

function plans(base: Raw[] | null, mine: Raw[], theirs: Raw[], wrote: readonly string[]): Raw[] {
  const by = (l: Raw[]) => new Map(l.map((p) => [p.id, p]));
  const [was, here, there] = [by(base ?? []), by(mine), by(theirs)];
  const kept = theirs.flatMap((t) => {
    const [b, m] = [was.get(t.id), here.get(t.id)];
    if (b && !m) return []; // removed here
    if (!m) return [t];
    if (b) return [plan(b, m, t, wrote)];
    // Never seen together before: every count of both, and the rest from whichever has the newest count.
    const [one, two] = lastCount(m) > lastCount(t) ? [m, t] : [t, m];
    return [Object.fromEntries([...new Set([...Object.keys(one), ...Object.keys(two)])].map((k) => [k, Array.isArray(one[k]) && Array.isArray(two[k]) ? lists([], one[k], two[k]) : (one[k] ?? two[k])]))];
  });
  return [...kept, ...mine.filter((m) => !there.has(m.id) && !was.has(m.id))].slice(-LIMITS.players);
}

/** A picture's plan, from its name in `pics`. */
export const planOfPic = (key: string) => key.split(":")[1];

/**
 * This device's players and another's, as one. `base` is the last version this device saw, or null when it hasn't seen
 * one, and then nothing is taken away. `touched` are the pictures changed here since: `mine.pics` has their new names,
 * and those that were dropped aren't in it.
 */
export function together(base: Book | null, mine: Book, theirs: Book, { wrote = FIELDS, touched = [] }: { wrote?: readonly string[]; touched?: readonly string[] } = {}): Book {
  const all = { plans: plans(base?.plans ?? null, mine.plans, theirs.plans, wrote), teams: plans(base?.teams ?? null, mine.teams, theirs.teams, wrote).slice(-LIMITS.teams) };
  const pics = base ? { ...theirs.pics } : { ...mine.pics, ...theirs.pics };
  if (base) {
    for (const k of touched) {
      if (mine.pics[k]) pics[k] = mine.pics[k];
      else delete pics[k];
    }
  }
  const here = new Set(all.plans.map((p) => p.id));
  return {
    coach: base ? (mine.coach !== base.coach ? mine.coach : theirs.coach) : theirs.coach || mine.coach,
    ...all,
    pics: Object.fromEntries(Object.entries(pics).filter(([k]) => here.has(planOfPic(k))).sort(([a], [b]) => (a < b ? -1 : 1))),
  };
}

export const sameBook = (a: Book, b: Book) => same([a.coach, a.plans, a.teams, a.pics], [b.coach, b.plans, b.teams, b.pics]);
