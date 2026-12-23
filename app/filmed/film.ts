// What the camera behind the court made of a match, as a file: a line for every point, with the ball's flights over the
// court in metres. This turns it into the same Match the tapping screen makes, so everything that already reads a match
// reads this one too. No React, so film.test.ts can run it.
//
// Two kinds of thing are in here and they are kept apart. The flights and where the ball landed are measured from the
// video. Who won, how it ended and which shot it was are read from them by Claude, each with how sure that is, and
// anybody who was there can put them right.

import { STROKES, WHERES, newMatch, tidy, type End, type Match, type Point, type Side, type Stroke, type Where } from "../game/match";

/** The court in metres: x across it from the middle, y along it from the baseline by the camera, z up. */
export const COURT = { long: 23.77, singles: 4.115, doubles: 5.485, net: 11.885, service: 6.4, post: 1.07, tape: 0.914 } as const;

export type Near = "near" | "far";
export type Spot = [x: number, y: number, z: number];
/** One stretch of flight nobody and nothing interrupted. `hit` = it came off a racket, not off the ground. */
export type Flight = { hit: boolean; serve?: true; /** Hit from the near end. */ near: boolean; from: number; to: number; at: Spot[] };
export type Landing = { by: Near; x: number; y: number; serve?: true };
export type Seen = {
  /** Seconds into the video. */
  from: number;
  to: number;
  /** The players have changed ends since the first point, so whoever began at the near end is at the far one here. */
  turned?: true;
  by: Near;
  second?: true;
  /** The game score as this point began, the server's first: "0" to "40" and "AD", or a tie-break's count. */
  score?: [string, string];
  shots: number;
  /** Who hit the last shot, and what it was. */
  last: Near;
  stroke?: Stroke | "serve";
  end: End;
  where?: Where;
  won: Near;
  /** How sure it is who won, from 0.5 (no idea) to 1. */
  sure: number;
  /** How sure it is that this was a point at all, and not a missed first serve or a ball sent back. */
  real?: number;
  flights: Flight[];
  landed: Landing[];
};
export type Film = { points: Seen[] };

/** Less sure than this and somebody is asked. On two matches it had never seen, about one point in ten was wrong above it
 *  and one in three below. */
export const SURE = 0.8;

const other = (n: Near): Near => (n === "near" ? "far" : "near");
/** What somebody said about a point: which end won it, or that it wasn't one. */
export type Say = Near | "none";
export type Said = ReadonlyMap<number, Say>;
/** The end somebody stands at for this point. `us` is always the end they began the video at. */
export const endOf = (s: Pick<Seen, "turned">, us: Near): Near => (s.turned ? other(us) : us);

/** One point as the tapping screen would have it, for the player who began at `us`. `said` is who somebody says won it. When that
 *  isn't what the camera made of it, the last shot has to be told again: a ball that wasn't out was a winner, and one that
 *  wasn't a winner missed, nobody knows which way. */
export function pointOf(s: Seen, began: Near, said: Near = s.won): Point {
  const us = endOf(s, began);
  const by: Side = s.by === us ? "us" : "them", won = said === us, ours = s.last === us;
  const secs = s.to - s.from;
  const base = { by, won, ...(s.second ? { second: true as const } : {}), secs };
  const stroke = ours && s.stroke && s.stroke !== "serve" ? s.stroke : undefined;
  if (said === s.won) return tidy({ ...base, end: s.end, stroke, where: s.where });
  const landed = s.last === said, first = s.shots === 1;
  const end: End = landed ? (first ? "serve" : "winner") : first ? "double" : s.shots === 2 && s.last === other(s.by) ? "serve" : "miss";
  return tidy({ ...base, end, stroke });
}

const doubt = (p: Seen) => Math.min(p.sure, p.real ?? 1);
/** The points worth asking about, the least sure first. */
export const unsure = (f: Film, said: Said = new Map()): number[] =>
  f.points.flatMap((p, i) => (doubt(p) < SURE && !said.has(i) ? [i] : [])).sort((a, b) => doubt(f.points[a]) - doubt(f.points[b]));

type About = Pick<Match, "player" | "against"> & { us: Near; at: number };
/** Just the points: with one of them wrong the games come out wrong too, so no score is made up from them. */
export function matchOf(f: Film, a: About, said: Said = new Map()): Match {
  const points = f.points.flatMap((p, i) => { const s = said.get(i); return s === "none" ? [] : [pointOf(p, a.us, s)]; });
  return { ...newMatch({ player: a.player, against: a.against, first: points[0]?.by ?? "us", format: { games: 0 } }, a.at), points, done: true, filmed: true };
}

/** The score as a point began, `us` first, or null once somebody has put an earlier point of the same game right: then it
 *  isn't known any more. */
export function scoreAt(f: Film, i: number, us: Near, said: Said = new Map()): string | null {
  const p = f.points[i];
  if (!p?.score) return null;
  for (let k = i - 1; k >= 0 && f.points[k].by === p.by && f.points[k].turned === p.turned; k--) {
    const s = said.get(k);
    if (s && s !== f.points[k].won) return null;
    if (f.points[k].score?.join() === "0,0") break;
  }
  return (p.by === endOf(p, us) ? p.score : [p.score[1], p.score[0]]).join("-");
}

// ---- the ball ---------------------------------------------------------------------------------------------------

/** Where the ball was at a moment, or null while it was in nobody's sight. */
export function ballAt(p: Pick<Seen, "flights">, t: number): Spot | null {
  const f = p.flights.find((q) => t >= q.from && t <= q.to);
  if (!f) return null;
  const k = ((t - f.from) / Math.max(1e-6, f.to - f.from)) * (f.at.length - 1), i = Math.min(f.at.length - 2, Math.floor(k)), u = k - i;
  const [a, b, c, d] = [f.at[Math.max(0, i - 1)], f.at[i], f.at[i + 1], f.at[Math.min(f.at.length - 1, i + 2)]];
  // A curve through the kept places, so a flight of a dozen of them isn't a row of straight lines.
  return [0, 1, 2].map((j) => 0.5 * (2 * b[j] + (c[j] - a[j]) * u + (2 * a[j] - 5 * b[j] + 4 * c[j] - d[j]) * u * u + (3 * b[j] - a[j] - 3 * c[j] + d[j]) * u ** 3)) as Spot;
}

// ---- where it landed ----------------------------------------------------------------------------------------------

/** Nearer the net than this and it's a ball that dropped off the net, not a shot that landed. */
const OFF_THE_NET = 1;
/** Everything the shots of the player who began at `by` were seen to land on, turned so they always hit up the page: x to their right, y metres
 *  past the net. Only what was seen. The far end is small in the picture, so more is missed there. */
export function landings(f: Film, by: Near, serve: boolean): { x: number; y: number; i: number }[] {
  return f.points.flatMap((p, i) => p.landed.filter((l) => l.by === endOf(p, by) && Boolean(l.serve) === serve).map((l) => (l.by === "near" ? { x: l.x, y: l.y - COURT.net, i } : { x: -l.x, y: COURT.net - l.y, i }))).filter((l) => l.y > OFF_THE_NET);
}

export type Zone = "wide" | "body" | "T";
export const ZONES: readonly Zone[] = ["wide", "body", "T"];
/** Which third of the service box a serve landed in, by how far it was from the middle line. */
export const zoneOf = (x: number): Zone => (Math.abs(x) < COURT.singles / 3 ? "T" : Math.abs(x) < (COURT.singles * 2) / 3 ? "body" : "wide");
/** For the player who began at `by`: how many serves were seen to land in each third of each box, and how many of those
 *  points they won. The left box is the one a serve from the right of the middle goes to. */
export function serveZones(f: Film, by: Near, said: Said = new Map()): { box: "left" | "right"; zone: Zone; n: number; won: number }[] {
  const all = landings(f, by, true).filter((l) => said.get(l.i) !== "none" && Math.abs(l.x) <= COURT.singles + 0.3 && l.y <= COURT.service + 0.3);
  return (["left", "right"] as const).flatMap((box) => ZONES.map((zone) => {
    const here = all.filter((l) => l.x < 0 === (box === "left") && zoneOf(l.x) === zone);
    const won = here.filter((l) => { const p = f.points[l.i], s = said.get(l.i); return (s && s !== "none" ? s : p.won) === endOf(p, by); });
    return { box, zone, n: here.length, won: won.length };
  }));
}

// ---- reading the file ---------------------------------------------------------------------------------------------

const MOST = 500;
const num = (v: unknown): v is number => typeof v === "number" && Number.isFinite(v);
const end = (v: unknown): Near | null => (v === "near" || v === "far" ? v : null);
const oneOf = <T,>(list: readonly T[], v: unknown): T | undefined => list.find((x) => x === v);

/** The file, or null when it isn't one. Nothing in it can be trusted. */
export function readFilm(v: unknown): Film | null {
  const list = typeof v === "object" && v !== null && (v as { v?: unknown }).v === 1 ? (v as { points?: unknown }).points : null;
  if (!Array.isArray(list)) return null;
  const points = list.slice(0, MOST).flatMap((o: Record<string, unknown> | null): Seen[] => {
    if (typeof o !== "object" || o === null) return [];
    const by = end(o.by), last = end(o.last), won = end(o.won), how = oneOf(["double", "serve", "winner", "miss", "unseen"] as const, o.end);
    if (!by || !last || !won || !how || !num(o.from) || !num(o.to) || !num(o.sure) || !num(o.shots)) return [];
    const stroke = o.stroke === "serve" ? "serve" : oneOf(STROKES, o.stroke), where = oneOf(WHERES, o.where);
    const spot = (p: unknown): p is Spot => Array.isArray(p) && p.length === 3 && p.every(num);
    const flights = (Array.isArray(o.flights) ? o.flights : []).flatMap((f: Record<string, unknown> | null): Flight[] => {
      const at = Array.isArray(f?.at) ? f.at.filter(spot) : [];
      return f && num(f.from) && num(f.to) && f.to > f.from && at.length > 1 ? [{ hit: f.hit === true, near: f.near === true, from: f.from, to: f.to, at, ...(f.serve === true ? { serve: true as const } : {}) }] : [];
    });
    const landed = (Array.isArray(o.landed) ? o.landed : []).flatMap((l: Record<string, unknown> | null): Landing[] => {
      const who = end(l?.by);
      return l && who && num(l.x) && num(l.y) ? [{ by: who, x: l.x, y: l.y, ...(l.serve === true ? { serve: true as const } : {}) }] : [];
    });
    const score = Array.isArray(o.score) && o.score.length === 2 && o.score.every((x) => typeof x === "string" && /^(AD|\d{1,2})$/.test(x)) ? (o.score as [string, string]) : null;
    return [{ from: o.from, to: Math.max(o.from, o.to), by, last, won, end: how, shots: Math.max(1, Math.round(o.shots)), sure: Math.min(1, Math.max(0.5, o.sure)), flights, landed, ...(o.second === true ? { second: true as const } : {}), ...(o.turned === true ? { turned: true as const } : {}), ...(score ? { score } : {}), ...(num(o.real) ? { real: Math.min(1, Math.max(0, o.real)) } : {}), ...(stroke ? { stroke } : {}), ...(where ? { where } : {}) }];
  });
  return points.length ? { points } : null;
}
