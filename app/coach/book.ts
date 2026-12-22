// What a captain's browser remembers about running a team, apart from the players and their counts: who is here and on
// which court, sets begun and put down for a moment, and which two players of one name turned out to be the same person
// or not. It's kept under a key of its own, so the players' store and every link stay as they were. What is read back
// is checked, as a link is. No React, so session.test.ts can run it.

import { KINDS, LIMITS, clean, stamp, type Open } from "./plan";

export const BOOK_KEY = "ghost.coach.session.v1";
export const MOST_COURTS = 6;
/** How long a session can last. After it, the same button starts a new one. */
export const LONG_MS = 12 * 3_600_000;

/** Who is here, while it's still being put together. Everyone in the team is ticked until they're in `off`. */
export type Setup = { team: string; courts: number; /** A player's plan, or `typed` for a name with none yet. */ off: string[]; /** Names typed in, not players yet. */ names: string[] };
/** A session: each court's players in the order they were dealt, and who asked to go later. */
export type Session = { team: string; at: number; lanes: string[][]; later: string[] };
export type Pair = [string, string];
export type Book = {
  /** One of each for a team: the session being put together, and the last one started. */
  setups: Setup[];
  sessions: Session[];
  /** Sets begun on this phone and put down for another player's. The players' store holds only the newest. */
  parked: Open[];
  /** A player's plan that was joined into another: the one that went, then the one it is now. */
  same: Pair[];
  /** Two of one name the captain has said are two people. */
  apart: Pair[];
};
export const EMPTY_BOOK: Book = { setups: [], sessions: [], parked: [], same: [], apart: [] };

/** A typed name's place in `off`. */
export const typed = (name: string) => `+${name.toLowerCase()}`;

const MOST = { people: 200, pairs: 400 } as const;
const ID = /^[a-z0-9]{4,16}$/;
const isId = (v: unknown): v is string => typeof v === "string" && ID.test(v);
const list = (v: unknown): unknown[] => (Array.isArray(v) ? v : []);
const once = <T,>(all: T[]) => [...new Set(all)];
const ids = (v: unknown) => once(list(v).slice(0, MOST.people).filter(isId));
const pairs = (v: unknown): Pair[] => list(v).slice(-MOST.pairs).flatMap((p) => (Array.isArray(p) && isId(p[0]) && isId(p[1]) && p[0] !== p[1] ? [[p[0], p[1]] as Pair] : []));
const courts = (v: unknown) => (Number.isInteger(v) ? Math.min(MOST_COURTS, Math.max(1, v as number)) : 1);
/** The last one of each team. */
const perTeam = <T extends { team: string }>(all: T[]) => all.filter((o, i) => all.findLastIndex((x) => x.team === o.team) === i).slice(-LIMITS.teams);

function readSetup(v: unknown): Setup[] {
  const o = (v ?? {}) as Record<string, unknown>;
  if (!isId(o.team)) return [];
  const names = list(o.names).slice(0, MOST.people).map((n) => clean(n, LIMITS.name)).filter(Boolean);
  const off = list(o.off).slice(0, 2 * MOST.people).filter((k): k is string => isId(k) || (typeof k === "string" && k.startsWith("+") && k.length <= LIMITS.name + 1));
  return [{ team: o.team, courts: courts(o.courts), off: once(off), names: once(names) }];
}

function readSession(v: unknown): Session[] {
  const o = (v ?? {}) as Record<string, unknown>;
  if (!isId(o.team) || typeof o.at !== "number" || !Number.isFinite(o.at) || o.at <= 0) return [];
  const seen = new Set<string>();
  const lanes = list(o.lanes).slice(0, MOST_COURTS).map((l) => ids(l).filter((id) => !seen.has(id) && seen.add(id)));
  return lanes.length ? [{ team: o.team, at: stamp(o.at), lanes, later: ids(o.later).filter((id) => seen.has(id)) }] : [];
}

function readOpen(v: unknown): Open[] {
  const o = (v ?? {}) as Record<string, unknown>;
  const kind = KINDS.find((k) => k === o.kind);
  return isId(o.id) && kind && typeof o.marks === "string" && /^[io]{1,40}$/.test(o.marks) ? [{ id: o.id, kind, marks: o.marks }] : [];
}

export function parseBook(raw: string | null): Book {
  let v: unknown;
  try {
    v = JSON.parse(raw ?? "null");
  } catch {
    return EMPTY_BOOK;
  }
  if (!v || typeof v !== "object") return EMPTY_BOOK;
  const o = v as Record<string, unknown>;
  const parked = list(o.parked).slice(-MOST.people).flatMap(readOpen);
  return {
    setups: perTeam(list(o.setups).flatMap(readSetup)),
    sessions: perTeam(list(o.sessions).flatMap(readSession)),
    parked: parked.filter((p, i) => parked.findLastIndex((x) => x.id === p.id) === i),
    same: pairs(o.same),
    apart: pairs(o.apart),
  };
}

const swapIn = <T extends { team: string }>(all: T[], one: T) => [...all.filter((o) => o.team !== one.team), one].slice(-LIMITS.teams);
export const putSetup = (b: Book, s: Setup): Book => ({ ...b, setups: swapIn(b.setups, s) });
export const putSession = (b: Book, s: Session): Book => ({ ...b, sessions: swapIn(b.sessions, s) });
export const dropSetup = (b: Book, team: string): Book => ({ ...b, setups: b.setups.filter((s) => s.team !== team) });
/** A team that has been removed. */
export const forgetTeam = (b: Book, team: string): Book => ({ ...dropSetup(b, team), sessions: b.sessions.filter((s) => s.team !== team) });

/** The plan this one lives on in, when the two were joined. */
export const nowOf = (b: Book, id: string): string => b.same.findLast(([gone]) => gone === id)?.[1] ?? id;

/** Everywhere the book names `gone`, it names `now` instead: the two are one player. */
export function became(b: Book, gone: string, now: string): Book {
  const to = (id: string) => (id === gone ? now : id);
  const same = b.same.filter(([g]) => g !== gone && g !== now).map(([g, n]): Pair => [g, to(n)]);
  return {
    setups: b.setups.map((s) => ({ ...s, off: once(s.off.map(to)) })),
    sessions: b.sessions.map((s) => {
      const both = s.lanes.some((l) => l.includes(now));
      return { ...s, lanes: s.lanes.map((l) => (both ? l.filter((id) => id !== gone) : l.map(to))), later: once(s.later.map(to)) };
    }),
    parked: b.parked.map((o) => ({ ...o, id: to(o.id) })).filter((o, i, all) => !all.some((x, j) => x.id === o.id && (x.marks.length > o.marks.length || (x.marks.length === o.marks.length && j < i)))),
    same: [...same, [gone, now] as Pair].slice(-MOST.pairs),
    apart: b.apart.map(([x, y]): Pair => [to(x), to(y)]).filter(([x, y], i, all) => x !== y && all.findIndex((p) => p.includes(x) && p.includes(y)) === i),
  };
}

export const areApart = (b: Book, x: string, y: string) => b.apart.some((p) => p.includes(x) && p.includes(y));
/** The captain says these are two people. */
export const keepApart = (b: Book, x: string, y: string): Book => (areApart(b, x, y) ? b : { ...b, apart: [...b.apart, [x, y] as Pair].slice(-MOST.pairs) });
