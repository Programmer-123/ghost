// What a match, or several, says about one player: which part of their game the points they lost went on, which shape of
// point they win and lose, and whether a part costs less since they started on it. It only adds up what somebody tapped in
// (match.ts) and never says why. No React, so costs.test.ts can run it.

import { fisher } from "../ghost/target/tally";
import { sameName, type Plan, type Store } from "../coach/plan";
import { play, type Match, type Played, type Where } from "./match";

/**
 * The parts of a tennis player's game a lost point can go on, in the order they happen in a point. Each point is counted
 * in one part or in none:
 * - `serve`: their double faults
 * - `return`: a return that didn't come back in, or an ace
 * - `forehand`, `backhand`, `net`: a ball they got to and missed. `net` is a volley or a smash
 * - `movement`: the other player's winner, when they were out of position for it
 * - `depth`: the other player's winner, off a ball they left short
 */
export const PARTS = ["serve", "return", "forehand", "backhand", "net", "movement", "depth"] as const;
export type Part = (typeof PARTS)[number];

export type Cost = {
  part: Part;
  /** Points lost there. */
  lost: number;
  /** Where the missed ones went, for the parts that are a missed ball. */
  where: Record<Where, number>;
  /** Of the returns: which side, and clean aces. */
  sides: { forehand: number; backhand: number; ace: number };
};
export type Spend = {
  matches: number;
  played: number;
  won: number;
  lost: number;
  /** Every part that lost at least one point, the most first. */
  parts: Cost[];
  /** Lost to a winner nobody could do much about. */
  good: number;
  /** Lost, and nobody said how. */
  untold: number;
};

/** Which part of the game a lost point goes on. Null when it goes on none, or wasn't said. */
export function partOf(p: Pick<Played, "won" | "end" | "stroke" | "why">): Part | null {
  if (p.won) return null;
  if (p.end === "double") return "serve";
  if (p.end === "serve") return "return";
  if (p.end === "miss") return p.stroke ?? null;
  if (p.end === "winner") return p.why === "position" ? "movement" : p.why === "short" ? "depth" : null;
  return null;
}

const every = (matches: readonly Match[]) => matches.flatMap((m) => play(m).points);

export function spend(matches: readonly Match[]): Spend {
  const points = every(matches), by = new Map<Part, Cost>();
  const s: Spend = { matches: matches.filter((m) => m.points.length > 0).length, played: points.length, won: 0, lost: 0, parts: [], good: 0, untold: 0 };
  for (const p of points) {
    if (p.won) {
      s.won += 1;
      continue;
    }
    s.lost += 1;
    const part = partOf(p);
    if (!part) {
      if (p.end === "winner" && p.why === "good") s.good += 1;
      else s.untold += 1;
      continue;
    }
    const c = by.get(part) ?? { part, lost: 0, where: { net: 0, long: 0, wide: 0 }, sides: { forehand: 0, backhand: 0, ace: 0 } };
    c.lost += 1;
    if (p.where) c.where[p.where] += 1;
    if (part === "return") c.sides[p.stroke === "forehand" || p.stroke === "backhand" ? p.stroke : "ace"] += 1;
    by.set(part, c);
  }
  // Two that cost the same stay in the order they come in a point, so the same match always reads the same.
  s.parts = PARTS.flatMap((id) => by.get(id) ?? []).sort((a, b) => b.lost - a.lost);
  return s;
}

/** Fewer lost points than this with a part to them and there's nothing to say yet: two or three taps would decide it. */
export const FEWEST_LOST = 12;

export type Lead = {
  top: Cost;
  second: Cost | null;
  /**
   * `clear`: the top part costs more than the next by more than luck usually gives. `close`: it's ahead, and another match
   * could change that. `level`: nothing is ahead. `early`: too few points to say.
   */
  is: "clear" | "close" | "level" | "early";
};

/**
 * The part that costs the most, and how sure that is. The top one was picked by looking, which usually makes a test too
 * generous. Comparing it with the runner-up alone, two-sided, is the test that stays right about the winner of a count
 * like this (Hung and Fithian, "Rank verification for exponential families", 2019).
 */
export function lead(s: Spend): Lead | null {
  const [top, second = null] = s.parts;
  if (!top) return null;
  const told = s.parts.reduce((n, c) => n + c.lost, 0);
  if (told < FEWEST_LOST) return { top, second, is: "early" };
  if (second?.lost === top.lost) return { top, second, is: "level" };
  return { top, second, is: evens(top.lost, second?.lost ?? 0) < 0.05 ? "clear" : "close" };
}
/** The chance that two things as common as each other come out at least this uneven, either way. */
export function evens(a: number, b: number): number {
  const n = a + b, most = Math.max(a, b);
  let one = 1, tail = 0; // C(n, k), from k = 0
  for (let k = 0; k <= n; k += 1) {
    if (k >= most) tail += one;
    one = (one * (n - k)) / (k + 1);
  }
  return Math.min(1, (2 * tail) / 2 ** n);
}

/** "Most" of something is at least this share of it. */
export const MOST_SHARE = 0.5;
/** The place most of a part's misses went, when it's at least half of those anybody placed and there are a few. */
export function mostly(c: Cost): { where: Where; n: number; of: number } | null {
  const of = c.where.net + c.where.long + c.where.wide;
  const [where, n] = (Object.entries(c.where) as [Where, number][]).sort((a, b) => b[1] - a[1])[0];
  return of >= 4 && n >= of * MOST_SHARE ? { where, n, of } : null;
}

// ---- how the points were won --------------------------------------------------------------------------------------

/** Two kinds of point set side by side: how many of each were won. `real` = further apart than luck usually gives. */
export type Split = { id: "serves" | "second" | "length" | "court"; a: Tally; b: Tally; real: boolean };
export type Tally = { won: number; of: number };

const tally = (points: readonly Played[]): Tally => ({ won: points.filter((p) => p.won).length, of: points.length });
/** Fewer of either kind than this and a split isn't shown. */
export const FEWEST_KIND = 8;

/** Seconds between the serve tap and the last one that split this player's points in half: a long point is longer than
 *  that. Null when too few were timed. Matches are timed by different thumbs, so each has its own. */
function halfway(points: readonly Played[]): number | null {
  const secs = points.flatMap((p) => p.secs ?? []).sort((a, b) => a - b);
  return secs.length >= FEWEST_KIND * 2 ? secs[Math.floor((secs.length - 1) / 2)] : null;
}

/** The shape of the points they win: serving against returning, first serves against second, short points against long
 *  ones, one side of the court against the other. Several are looked at, so one is only called past Holm's correction. */
export function splits(matches: readonly Match[]): Split[] {
  const points = every(matches), mine = points.filter((p) => p.by === "us");
  const [short, long]: [Played[], Played[]] = [[], []];
  for (const m of matches) {
    const ps = play(m).points, half = halfway(ps);
    if (half !== null) for (const p of ps) if (p.secs) (p.secs > half ? long : short).push(p);
  }
  const games = matches.filter((m) => m.format.games > 0).flatMap((m) => play(m).points).filter((p) => !p.at.breaker && !p.at.over && p.by === "us");
  const all: Split[] = (
    [
      ["serves", mine, points.filter((p) => p.by === "them")],
      ["second", mine.filter((p) => !p.second), mine.filter((p) => p.second)],
      ["length", short, long],
      ["court", games.filter((p) => p.at.court === "deuce"), games.filter((p) => p.at.court === "ad")],
    ] as const
  ).map(([id, a, b]) => ({ id, a: tally(a), b: tally(b), real: false }));
  const shown = all.filter((s) => Math.min(s.a.of, s.b.of) >= FEWEST_KIND);
  // Serving against returning is expected to differ, and first serves against second. Only what a coach could be surprised
  // by is called.
  const asked = shown.filter((s) => s.id === "length" || s.id === "court").map((s) => ({ s, p: fisher(s.a.won, s.a.of, s.b.won, s.b.of) })).sort((x, y) => x.p - y.p);
  asked.every(({ s, p }, i) => (s.real = p < 0.05 / (asked.length - i)));
  return shown;
}

/** First serves that went in, out of every point they served. */
export function firstServes(matches: readonly Match[]): { in: number; of: number } {
  const mine = every(matches).filter((p) => p.by === "us" && p.end !== "unseen");
  return { in: mine.filter((p) => !p.second).length, of: mine.length };
}
/** Break points: theirs to win when returning, and the ones they faced and held. */
export function breakPoints(matches: readonly Match[]): { won: number; had: number; saved: number; faced: number } {
  const at = every(matches).filter((p) => p.at.breakPoint);
  const [ours, theirs] = [at.filter((p) => p.by === "them"), at.filter((p) => p.by === "us")];
  return { won: ours.filter((p) => p.won).length, had: ours.length, saved: theirs.filter((p) => p.won).length, faced: theirs.length };
}

// ---- did it improve ----------------------------------------------------------------------------------------------

/** Points a part cost out of all the points played, before a day and since. */
export type Since = { before: Tally; after: Tally; is: "less" | "more" | "level" | "early" };
/** `won` here is points lost on that part, `of` every point played. A share of the points, so a longer match isn't a worse
 *  one. Who they played moves it too, which the page says beside it. */
export function since(matches: readonly Match[], part: Part, at: number): Since {
  const share = (some: readonly Match[]): Tally => {
    const points = every(some);
    return { won: points.filter((p) => partOf(p) === part).length, of: points.length };
  };
  const [before, after] = [share(matches.filter((m) => m.at < at)), share(matches.filter((m) => m.at >= at))];
  const few = Math.min(before.of, after.of) < FEWEST_POINTS;
  const real = !few && fisher(before.won, before.of, after.won, after.of) < 0.05;
  return { before, after, is: few ? "early" : !real ? "level" : after.won / after.of < before.won / before.of ? "less" : "more" };
}
/** About a set. */
export const FEWEST_POINTS = 40;

// ---- one player ---------------------------------------------------------------------------------------------------

/** Which part of the game a plan's shot belongs to, from the coach's own words for it. Null when they don't say. */
export function partFor(p: Pick<Plan, "aim">): Part | null {
  if (p.aim.on === "court") return null; // squash
  const words = p.aim.shot.toLowerCase();
  if (/\b(split step|recovery|recover|recovering|movement|footwork)\b/.test(words)) return "movement";
  if (/\breturn/.test(words)) return "return";
  if (/\b(serve|serves|serving|service|kick|toss)\b/.test(words)) return "serve";
  if (/\b(volley|volleys|smash|overhead|net)\b/.test(words)) return "net";
  if (/\bbackhand|\bbh\b|two-hander|one-hander/.test(words)) return "backhand";
  if (/\bforehand|\bfh\b/.test(words)) return "forehand";
  if (/\b(groundstrokes?|rally ball|depth)\b/.test(words)) return "depth";
  return null;
}

/** One player's matches and plans, the newest first. */
export type Game = { name: string; matches: Match[]; plans: Plan[] };
/** Everything here about one player: a match goes with the player of its name. */
export function gameOf(name: string, matches: readonly Match[], store: Pick<Store, "plans">): Game {
  return { name, matches: matches.filter((m) => sameName(m.player, name) && m.points.length > 0), plans: store.plans.filter((p) => sameName(p.player, name)).sort((a, b) => b.made - a.made) };
}
/** What they're working on for this part: the newest plan that hasn't ended, or the newest that has. */
export const planFor = (g: Game, part: Part): Plan | undefined => {
  const all = g.plans.filter((p) => partFor(p) === part);
  return all.find((p) => !p.ended) ?? all[0];
};

/**
 * The matches that say what costs them now: the ones since their newest fix, once there's about a set of them. A part
 * they've fixed shouldn't still be at the top because of what it cost before.
 */
export function lately(g: Game): { matches: Match[]; after: Plan | null } {
  const fix = g.plans.find((p) => partFor(p) && p.cue);
  const after = fix ? g.matches.filter((m) => m.at >= fix.made) : [];
  return fix && after.length < g.matches.length && after.reduce((n, m) => n + m.points.length, 0) >= FEWEST_POINTS ? { matches: after, after: fix } : { matches: g.matches, after: null };
}
/** Everybody with a match here, the last one played first. */
export const namesIn = (matches: readonly Match[]): string[] => {
  const played = [...matches].filter((m) => m.points.length > 0 && m.player).sort((a, b) => b.at - a.at).map((m) => m.player);
  return played.filter((n, i) => played.findIndex((o) => sameName(o, n)) === i);
};
