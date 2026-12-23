// One tennis match, point by point, as somebody at the side of the court tapped it in: who served, who won the point and
// how it ended. The score is worked out from that, so nobody has to keep it, and a wrong tap can be taken back. No React,
// so match.test.ts can run it.
//
// Nothing here is measured. Every point is TAPPED BY HAND by a person watching, and "Alex missed a backhand long" is what
// they saw. What the points add up to is in costs.ts.

import { LIMITS, b64, clean, newId, stamp, unb64 } from "../coach/plan";

/** Which side of the net: the player whose match this is, or whoever they're playing. */
export type Side = "us" | "them";
export const other = (s: Side): Side => (s === "us" ? "them" : "us");

/** The shot that ended a point. `net` is any volley or smash. */
export const STROKES = ["forehand", "backhand", "net"] as const;
export type Stroke = (typeof STROKES)[number];
/** Where a missed ball went. `net` here is the net itself. */
export const WHERES = ["net", "long", "wide"] as const;
export type Where = (typeof WHERES)[number];
/** Why the other player's winner got through, as whoever is tapping saw it. */
export const WHYS = ["position", "short", "good"] as const;
export type Why = (typeof WHYS)[number];

/**
 * How a point ended. The loser's own fault or the winner's own doing, never both:
 * - `double`: the server's second serve missed too, so the server lost it.
 * - `serve`: the serve won it. An ace, or a return that didn't come back in.
 * - `winner`: whoever won it hit a ball the other couldn't get back.
 * - `miss`: whoever lost it missed a ball they got to, after the return.
 * - `unseen`: only who won it is known. It keeps the score right, and is counted nowhere else.
 */
export const ENDS = ["double", "serve", "winner", "miss", "unseen"] as const;
export type End = (typeof ENDS)[number];

export type Point = {
  /** Who served it. Kept on the point, so putting the server right later doesn't change what went before. */
  by: Side;
  /** The player won it. */
  won: boolean;
  /** It took a second serve. Always so for a double fault. */
  second?: true;
  end: End;
  /** The player's own last shot, when it ended the point: the miss, the winner, or the return that didn't come back in
   *  (missing on a clean ace). The other player's shots aren't asked for. */
  stroke?: Stroke;
  where?: Where;
  why?: Why;
  /** Seconds from the tap that said the serve was in to the tap that said how it ended. A clock on two taps, not on the
   *  ball, so it only ever splits short points from long ones. */
  secs?: number;
};

/** Games to win a set: 6, or 4 for short sets. 0 is just points, with no games: a practice set, or a video of a few. */
export const GAMES = [6, 4, 0] as const;
export type Format = {
  games: (typeof GAMES)[number];
  /** At deuce the next point wins the game. */
  noAd?: true;
  /** A tie-break to 10 instead of a third set. */
  decider?: true;
};

export type Match = {
  id: string;
  /** When it was started, ms since 1970, to the minute. */
  at: number;
  /** As the coach has them in their list: the name is what puts a match with its player. */
  player: string;
  /** Who they played. "" when nobody said. */
  against: string;
  /** Whose player it is, when it was tapped in from a coach's link. */
  coach?: string;
  first: Side;
  format: Format;
  points: Point[];
  /** The next point is served by the other one than the score says, because the last tap got it wrong. */
  turn?: Side;
  /** Nobody is adding to it any more. */
  done?: true;
  /** Read from a video by the camera behind the court (app/filmed), not tapped in. */
  filmed?: true;
  /** Made up, to show somebody the page. */
  sample?: true;
};

export const MOST_POINTS = 500;
export const MOST_MATCHES = 200;
const MOST_SECS = 31;

// ---- the score ----------------------------------------------------------------------------------------------------

export type Pair = [us: number, them: number];
export type Score = {
  /** Finished sets, in games. A tie-break played instead of a set is its points. */
  sets: Pair[];
  games: Pair;
  /** Points in the game or tie-break being played, or in the whole match when there are no games. */
  points: Pair;
  /** The points this tie-break is played to, or 0 outside one. */
  breaker: 0 | 7 | 10;
  /** Who serves next, and which side of the court from: `deuce` is the server's right. */
  server: Side;
  court: "deuce" | "ad";
  over: Side | null;
  /** The next point could win the receiver the game. */
  breakPoint: boolean;
};
/** One point with the score it was played at. */
export type Played = Point & { at: Score };

const SETS_TO_WIN = 2;
const ix = (s: Side) => (s === "us" ? 0 : 1);
const ahead = (p: Pair, to: number, by = 2): Side | null => (Math.max(...p) >= to && Math.abs(p[0] - p[1]) >= by ? (p[0] > p[1] ? "us" : "them") : null);
/** In a tie-break the first server serves once, then each serves two. */
const inBreaker = (first: Side, n: number): Side => (Math.floor((n + 1) / 2) % 2 === 0 ? first : other(first));

/** The match so far, one point at a time. Each point is given back with the score it was played at. */
export function play(m: Pick<Match, "first" | "format" | "points" | "turn">): { score: Score; points: Played[] } {
  const { games: to, noAd, decider } = m.format;
  const sets: Pair[] = [];
  let games: Pair = [0, 0], points: Pair = [0, 0], over: Side | null = null;
  let breaker: Score["breaker"] = 0, opener: Side = m.first; // who served this game, or first in this tie-break
  const out: Played[] = [];
  const now = (server: Side): Score => {
    const n = points[0] + points[1], lose = ix(server), win = 1 - lose;
    const next: Pair = [...points];
    next[win] += 1;
    return {
      sets: [...sets], games: [...games], points: [...points], breaker, server, court: n % 2 === 0 ? "deuce" : "ad", over,
      breakPoint: to > 0 && !breaker && !over && gameTo(next) === (server === "us" ? "them" : "us"),
    };
  };
  const gameTo = (p: Pair) => ahead(p, 4, noAd ? 1 : 2);
  const turn = (): Side => (breaker ? inBreaker(opener, points[0] + points[1]) : opener);
  for (const p of m.points) {
    // A point says who really served it. The first of a game, or of a tie-break, settles who that game is served by.
    const n = points[0] + points[1];
    if (breaker) opener = p.by === inBreaker(opener, n) ? opener : other(opener);
    else opener = p.by;
    out.push({ ...p, at: now(p.by) });
    if (over) continue; // tapped on after the end: kept, and counted, but the score stands
    points[p.won ? 0 : 1] += 1;
    if (!to) continue;
    const got = breaker ? ahead(points, breaker) : gameTo(points);
    if (!got) continue;
    const next = other(opener); // whoever received first in a tie-break serves first in the next set
    if (breaker === 10) sets.push([...points]);
    else {
      games[ix(got)] += 1;
      if (breaker || ahead(games, to)) {
        sets.push([...games]);
        games = [0, 0];
      }
    }
    points = [0, 0];
    opener = next;
    const won = ([0, 1] as const).map((i) => sets.filter((s) => s[i] > s[1 - i]).length);
    if (Math.max(...won) >= SETS_TO_WIN) over = won[0] > won[1] ? "us" : "them";
    breaker = over ? 0 : games[0] === to && games[1] === to ? 7 : decider && sets.length === SETS_TO_WIN * 2 - 2 ? 10 : 0;
  }
  if (m.turn) opener = breaker ? (inBreaker(opener, points[0] + points[1]) === m.turn ? opener : other(opener)) : m.turn;
  return { score: now(turn()), points: out };
}
export const scoreOf = (m: Match): Score => play(m).score;

const CALLS = ["0", "15", "30", "40"];
/** The points of a game as they're called, the player's first: "30", "40", "Ad". In a tie-break they're just numbers. */
export function called(s: Score, format: Format): [string, string] {
  const [a, b] = s.points;
  if (!format.games || s.breaker) return [`${a}`, `${b}`];
  if (a >= 3 && b >= 3) return a === b ? ["40", "40"] : a > b ? ["Ad", "40"] : ["40", "Ad"];
  return [CALLS[a], CALLS[b]];
}
/** The sets, and the one being played, as "6-3 4-2". "" before the first game is over, and when there are no games. */
export function setsLine(m: Match): string {
  const s = scoreOf(m);
  const all = [...s.sets, ...(s.over || (s.games[0] === 0 && s.games[1] === 0) ? [] : [s.games])];
  return all.map(([a, b]) => `${a}-${b}`).join(" ");
}

// ---- tapping it in ------------------------------------------------------------------------------------------------

export const newMatch = (m: Pick<Match, "player" | "against" | "first" | "format"> & Partial<Pick<Match, "coach" | "id">>, now: number): Match => ({
  id: m.id ?? newId(), at: stamp(now), player: clean(m.player, LIMITS.name), against: clean(m.against, LIMITS.name),
  ...(m.coach ? { coach: clean(m.coach, LIMITS.coach) } : {}), first: m.first, format: m.format, points: [],
});

/** A point with only what its ending can have. What a link or a saved file says is put through this too. */
export function tidy(p: Point): Point {
  const { by, end } = p;
  const won = end === "double" ? by === "them" : end === "serve" ? by === "us" : p.won;
  const ours = end === "miss" ? !won : end === "winner" ? won : end === "serve" && !won; // the player's own shot was the last one
  const base: Point = { by, won, end, ...(p.second || end === "double" ? { second: true as const } : {}) };
  return {
    ...base,
    ...(ours && p.stroke && !(end === "serve" && p.stroke === "net") ? { stroke: p.stroke } : {}),
    ...(ours && end === "miss" && p.where ? { where: p.where } : {}),
    ...(end === "winner" && !won && p.why ? { why: p.why } : {}),
    ...(p.secs && end !== "double" && end !== "unseen" ? { secs: Math.min(MOST_SECS, Math.max(1, Math.round(p.secs))) } : {}),
  };
}

export function addPoint(m: Match, p: Omit<Point, "by">): Match {
  if (m.points.length >= MOST_POINTS) return m;
  const next: Match = { ...m, points: [...m.points, tidy({ ...p, by: scoreOf(m).server })] };
  delete next.turn;
  return next;
}
/** The last point taken back. */
export function undo(m: Match): Match {
  const next: Match = { ...m, points: m.points.slice(0, -1) };
  delete next.turn;
  delete next.done;
  return next;
}
/** The other one is serving. */
export function swapServer(m: Match): Match {
  if (!m.points.length) return { ...m, first: other(m.first) };
  return { ...m, turn: other(scoreOf(m).server) };
}
/** More detail on the last point, asked for once it's already counted, so stopping there loses nothing. */
export const detail = (m: Match, more: Pick<Point, "stroke" | "where" | "why">): Match => ({ ...m, points: m.points.map((p, i) => (i === m.points.length - 1 ? tidy({ ...p, ...more }) : p)) });

// ---- links --------------------------------------------------------------------------------------------------------

const ABC = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_";
const place = <T,>(list: readonly T[], v: T | undefined) => (v === undefined ? 0 : list.indexOf(v) + 1);
/** A point as three letters of a link: two hundred of them stay short enough to send. The order of the lists above is
 *  part of this, so a new word goes on the end of its list. */
function packPoint(p: Point): string {
  const bits = [[p.by === "us" ? 1 : 0, 1], [p.won ? 1 : 0, 1], [p.second ? 1 : 0, 1], [ENDS.indexOf(p.end), 3], [place(STROKES, p.stroke), 2], [place(WHERES, p.where), 2], [place(WHYS, p.why), 2], [p.secs ?? 0, 5]];
  const n = bits.reduce((sum, [v, size]) => sum * 2 ** size + v, 0);
  return ABC[(n >> 12) & 63] + ABC[(n >> 6) & 63] + ABC[n & 63];
}
function unpackPoint(s: string): Point | null {
  const v = [...s].map((c) => ABC.indexOf(c));
  if (v.length !== 3 || v.some((x) => x < 0)) return null;
  const n = (v[0] << 12) | (v[1] << 6) | v[2], take = (at: number, size: number) => (n >> at) & (2 ** size - 1);
  const end = ENDS[take(11, 3)];
  if (!end) return null;
  return tidy({ by: take(16, 1) ? "us" : "them", won: take(15, 1) === 1, second: take(14, 1) ? true : undefined, end, stroke: STROKES[take(9, 2) - 1], where: WHERES[take(7, 2) - 1], why: WHYS[take(5, 2) - 1], secs: take(0, 5) });
}

const VERSION = 1;
const MINUTE = 60_000;
/** A match as text for a link: who and what in the first part, and a dot, then the points. */
export function encodeMatch(m: Match): string {
  const { games, noAd, decider } = m.format;
  const flags = (m.first === "us" ? 1 : 0) + (noAd ? 2 : 0) + (decider ? 4 : 0) + (m.done ? 8 : 0) + (m.sample ? 16 : 0) + (m.filmed ? 32 : 0);
  return `${b64(JSON.stringify([VERSION, m.id, Math.round(m.at / MINUTE), flags, games, m.player, m.against, m.coach ?? ""]))}.${m.points.map(packPoint).join("")}`;
}
export function decodeMatch(code: string): Match | null {
  try {
    const [head, tail = ""] = code.split(".");
    const [v, id, at, flags, games, player, against, coach] = JSON.parse(unb64(head)) as unknown[];
    if (v !== VERSION) return null;
    const bit = (b: number) => (Number(flags) & b) !== 0 || undefined;
    return readMatch({
      id, at: Number(at) * MINUTE, player, against, coach, first: bit(1) ? "us" : "them", format: { games, noAd: bit(2), decider: bit(4) },
      points: (tail.match(/.{3}/g) ?? []).map(unpackPoint), done: bit(8), sample: bit(16), filmed: bit(32),
    });
  } catch {
    return null;
  }
}

/** The link a coach sends whoever will be watching: a match with nothing in it yet. Theirs is started from it, with the
 *  same id, so tapping the link again goes back to the one they began. */
export const isBlank = (m: Match) => m.points.length === 0;

// ---- what this browser keeps --------------------------------------------------------------------------------------

export const MATCHES_KEY = "ghost.game.matches.v1";
const YEAR_2020 = 1_577_836_800_000;
const oneOf = <T,>(list: readonly T[], v: unknown): T | undefined => list.find((x) => x === v);
const side = (v: unknown): Side | undefined => oneOf(["us", "them"] as const, v);

/** A match from a link, a file or this browser's storage, or null. None of them can be trusted. */
export function readMatch(v: unknown): Match | null {
  if (typeof v !== "object" || v === null) return null;
  const o = v as Record<string, unknown>;
  const id = typeof o.id === "string" && /^[a-z0-9]{4,16}$/.test(o.id) ? o.id : null;
  const at = typeof o.at === "number" && o.at >= YEAR_2020 && o.at < YEAR_2020 * 2.5 ? stamp(o.at) : null;
  const f = (typeof o.format === "object" && o.format !== null ? o.format : {}) as Record<string, unknown>;
  const games = oneOf(GAMES, f.games);
  if (!id || at === null || games === undefined || !Array.isArray(o.points)) return null;
  const points = o.points.slice(0, MOST_POINTS).flatMap((p: unknown): Point[] => {
    if (typeof p !== "object" || p === null) return [];
    const q = p as Record<string, unknown>, by = side(q.by), end = oneOf(ENDS, q.end);
    if (!by || !end) return [];
    return [tidy({ by, end, won: q.won === true, second: q.second === true ? true : undefined, stroke: oneOf(STROKES, q.stroke), where: oneOf(WHERES, q.where), why: oneOf(WHYS, q.why), secs: typeof q.secs === "number" && Number.isFinite(q.secs) ? q.secs : undefined })];
  });
  const coach = clean(o.coach, LIMITS.coach), turn = side(o.turn);
  return {
    id, at, player: clean(o.player, LIMITS.name), against: clean(o.against, LIMITS.name), ...(coach ? { coach } : {}), first: side(o.first) ?? "us",
    format: { games, ...(f.noAd === true ? { noAd: true as const } : {}), ...(f.decider === true && games ? { decider: true as const } : {}) },
    points, ...(turn ? { turn } : {}), ...(o.done === true ? { done: true as const } : {}), ...(o.sample === true ? { sample: true as const } : {}), ...(o.filmed === true ? { filmed: true as const } : {}),
  };
}

/** Every match on this phone, the newest first. `gone` is the ids of ones taken off, so an old link can't bring one back. */
export type Matches = { list: Match[]; gone?: string[] };
const MOST_GONE = 300;
export function parseMatches(raw: string | null): Matches {
  try {
    const v = JSON.parse(raw ?? "") as { list?: unknown; gone?: unknown };
    const list = Array.isArray(v.list) ? v.list.flatMap((m) => readMatch(m) ?? []) : [];
    const gone = Array.isArray(v.gone) ? v.gone.filter((g): g is string => typeof g === "string" && /^[a-z0-9]{4,16}$/.test(g)).slice(-MOST_GONE) : [];
    return { list: sorted(list), ...(gone.length ? { gone } : {}) };
  } catch {
    return { list: [] };
  }
}
const sorted = (list: readonly Match[]) => list.filter((m, i) => list.findIndex((o) => o.id === m.id) === i).sort((a, b) => b.at - a.at).slice(0, MOST_MATCHES);
/** A match kept, in place of the same one. One from a link never takes the place of a longer one already here. The first
 *  real one clears the made-up ones away, as the first real player does. */
export function putMatch(all: Matches, m: Match, fromLink = false): Matches {
  const here = all.list.find((o) => o.id === m.id);
  if (fromLink && here && here.points.length > m.points.length) return all;
  const gone = all.gone?.filter((g) => g !== m.id);
  return { list: sorted([m, ...all.list.filter((o) => o.id !== m.id && (m.sample || !o.sample))]), ...(gone?.length ? { gone } : {}) };
}
export const dropMatch = (all: Matches, id: string): Matches => ({ list: all.list.filter((m) => m.id !== id), gone: [...(all.gone ?? []).filter((g) => g !== id), id].slice(-MOST_GONE) });
