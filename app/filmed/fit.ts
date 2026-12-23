// The score a match finished on, used to put right what a camera made of each rally.
//
// A camera behind the court is a fair judge of who won a point and a good judge of which end served it and from which
// side. The rules of tennis tie those together: whoever wins the last point of a game wins the game, the serve changes
// hands after it, the sides alternate inside it, a missed first serve is followed by a second, and the players change ends
// after every odd game. So the coach types the final score, and this finds the ways the match could have gone to end on
// it, how likely each is, and which rallies are still worth asking about. No React, so fit.test.ts can run it.
//
// Nothing here measures anything. Every number in is somebody else's guess, and every number out is how sure that leaves us.

import type { Format, Pair, Side } from "../game/match";

/** One rally as the camera saw it. The camera knows ends, not names. Each number is a chance between 0 and 1, and 0.5 says "no idea". */
export type Seen = {
  /** It was a serve or a point, and not a knock-up or a ball being hit back. */
  real: number;
  /** It was only a serve that missed. */
  fault: number;
  /** The near end won it, if it was a point. */
  near: number;
  /** The near end served it. */
  by: number;
  /** It was served from the server's right. */
  deuce: number;
};
export const OUTCOMES = ["won", "lost", "fault", "none"] as const;
/** What a rally was, for the player whose match it is. `fault` is a missed first serve; a double fault is a point lost. */
export type Outcome = (typeof OUTCOMES)[number];
/** The same rally once the score has had its say, with the score it was most likely played at. */
export type Fitted = Record<Outcome, number> & {
  /** The player served it. */
  by: number;
  /** It was, or came off, a second serve. */
  second: number;
  /** It was a second serve that missed. */
  double: number;
  /** The player was at the near end. */
  near: number;
  at: { sets: number; games: Pair; points: Pair; breaker: boolean; server: Side };
};

/** How often a server wins the point when nothing else is known. Only a tie-breaker: at club level it is close to even. */
const HOLD = 0.57;
export type Odds = {
  /** How often a serve misses: the first, and the second. */
  missed: [number, number];
  /** How often a missed first serve isn't in the video, or goes by unnoticed. */
  unseen: number;
};
const ODDS: Odds = { missed: [0.4, 0.12], unseen: 0.1 };
/** How often a point goes by without the camera noticing. */
const LOST = 0.02;
/** The most points in a row that can go missing. */
const MOST_LOST = 3;
/** How often players don't change ends when the rules say, or do when they don't. */
const STRAY = 0.03;
const SETS_TO_WIN = 2;

type Node = { set: number; games: Pair; points: Pair; opener: 0 | 1; to: 0 | 7 | 10; server: 0 | 1; done: boolean };
/** `swap` is how likely the players are to change ends on the way out of a score by a win, then by a loss. */
type Net = { nodes: Node[]; win: Int32Array; lose: Int32Array; swap: [Float64Array, Float64Array]; start: number[]; ends: Uint8Array };

const flip = (s: 0 | 1): 0 | 1 => (s === 0 ? 1 : 0);
const over = (p: Pair, to: number, by: number) => Math.max(...p) >= to && Math.abs(p[0] - p[1]) >= by;
const odd = (p: Pair) => (p[0] + p[1]) % 2 === 1;

/** Every score the match can have passed through on its way to the one it ended on. null when no match ends like that. */
function net(final: readonly Pair[], f: Format, changes: boolean): Net | null {
  if (!f.games || !final.length || final.length > SETS_TO_WIN * 2 - 1) return null;
  const nodes: Node[] = [], win: number[] = [], lose: number[] = [], at = new Map<string, number>();
  const last = final.length - 1;
  const breakerAt = (set: number, g: Pair): Node["to"] => (g[0] === f.games && g[1] === f.games ? 7 : f.decider && set === SETS_TO_WIN * 2 - 2 ? 10 : 0);
  const add = (n: Omit<Node, "server">): number => {
    const k = n.points[0] + n.points[1];
    const server = n.to && Math.floor((k + 1) / 2) % 2 ? flip(n.opener) : n.opener;
    const key = [n.set, ...n.games, ...n.points, n.opener, n.done].join();
    const had = at.get(key);
    if (had !== undefined) return had;
    at.set(key, nodes.length);
    nodes.push({ ...n, server });
    return nodes.length - 1;
  };
  /** The score after a point, and how likely they are to change ends on the way there. */
  const after = (n: Node, w: 0 | 1): [number, number] => {
    const no: [number, number] = [-1, 0], turn = (yes: boolean) => (yes && changes ? 1 - STRAY : STRAY);
    const p: Pair = [...n.points];
    p[w] += 1;
    const goal = final[n.set];
    // In a tie-break they change every six points. Past six all the points are folded together, so it could be either.
    const mid = (to: number): number => (!changes ? 0 : Math.min(...p) > to - 1 ? 0.5 : (p[0] + p[1]) % 6 === 0 ? 1 - STRAY : 0);
    if (n.to === 10) { // played instead of a set, so its points are what was typed
      if (p[0] > goal[0] || p[1] > goal[1]) return no;
      if (!over(p, 10, 2)) return [add({ ...n, points: p }), mid(99)];
      return p[0] === goal[0] && p[1] === goal[1] && n.set === last ? [add({ ...n, points: p, done: true }), 0] : no;
    }
    if (!over(p, n.to || 4, n.to || !f.noAd ? 2 : 1)) {
      // Deuce again is the same score as deuce, and in a tie-break the serve comes round every four points.
      const drop = n.to ? (Math.min(...p) > n.to ? 2 : 0) : Math.min(...p) > 3 ? 1 : 0;
      return [add({ ...n, points: [p[0] - drop, p[1] - drop] }), n.to ? mid(n.to) : 0];
    }
    const g: Pair = [...n.games];
    g[w] += 1;
    if (g[0] > goal[0] || g[1] > goal[1]) return no;
    const opener = flip(n.opener);
    if (!n.to && !over(g, f.games, 2)) return [add({ ...n, games: g, points: [0, 0], opener, to: breakerAt(n.set, g) }), turn(odd(g))];
    if (g[0] !== goal[0] || g[1] !== goal[1]) return no;
    if (n.set === last) return [add({ ...n, games: g, points: [0, 0], opener, to: 0, done: true }), 0];
    return [add({ set: n.set + 1, games: [0, 0], points: [0, 0], opener, to: breakerAt(n.set + 1, [0, 0]), done: false }), turn(odd(g))];
  };
  const start = ([0, 1] as const).map((opener) => add({ set: 0, games: [0, 0], points: [0, 0], opener, to: 0, done: false }));
  const swap: [number[], number[]] = [[], []];
  for (let i = 0; i < nodes.length; i++) {
    for (const w of [0, 1] as const) {
      const [to, turn] = nodes[i].done ? [-1, 0] : after(nodes[i], w);
      (w === 0 ? win : lose)[i] = to;
      swap[w][i] = turn;
    }
  }
  // A match that was still going when the video stopped ends anywhere in the game they had reached.
  const goal = final[last];
  const finished = nodes.some((n) => n.done);
  const ends = Uint8Array.from(nodes, (n) => (finished ? +n.done : +(n.set === last && n.games[0] === goal[0] && n.games[1] === goal[1])));
  if (!ends.some(Boolean)) return null;
  return { nodes, win: Int32Array.from(win), lose: Int32Array.from(lose), swap: [Float64Array.from(swap[0]), Float64Array.from(swap[1])], start, ends };
}

const clamp = (p: number) => Math.min(1 - 1e-4, Math.max(1e-4, p));

/** Each rally again, now that the match is known to have ended on this score. null when the score can't be one.
 *  Friendly matches are often played without ever changing ends, so both are tried and the likelier one is kept. `near` is whether the player started at the near end, which takes one tap on the first picture. */
export function fit(seen: readonly Seen[], final: readonly Pair[], format: Format, near: boolean, odds = ODDS): Fitted[] | null {
  const tries = [true, false].flatMap((changes) => run(seen, net(final, format, changes), near, odds) ?? []);
  return tries.length ? tries.reduce((a, b) => (b.fits > a.fits ? b : a)).out : null;
}

function run(seen: readonly Seen[], n: Net | null, starts: boolean, odds: Odds): { out: Fitted[]; fits: number } | null {
  if (!n || !seen.length) return null;
  let fits = 0;
  // A place in the match is a score, whether the player is at the near end, and whether a serve has already missed.
  const N = n.nodes.length, size = N * 4, T = seen.length;
  const place = (i: number, near: number, second: number) => i * 4 + near * 2 + second;
  const first = Float64Array.from(n.nodes, (x) => (x.server === 0 ? HOLD : 1 - HOLD)); // the player winning it, by who serves
  const scale = (v: Float64Array) => {
    let sum = 0;
    for (let i = 0; i < size; i++) sum += v[i];
    if (sum > 0) for (let i = 0; i < size; i++) v[i] /= sum;
    return sum;
  };
  /** Where a point leaves off, from a score and an end: puts `p` there, or reads what is there. */
  const put = (v: Float64Array, i: number, near: number, w: 0 | 1, p: number) => {
    const to = (w === 0 ? n.win : n.lose)[i], turn = n.swap[w][i];
    if (to < 0) return;
    v[place(to, near, 0)] += p * (1 - turn);
    if (turn) v[place(to, 1 - near, 0)] += p * turn;
  };
  const get = (v: Float64Array, i: number, near: number, w: 0 | 1): number => {
    const to = (w === 0 ? n.win : n.lose)[i], turn = n.swap[w][i];
    return to < 0 ? 0 : v[place(to, near, 0)] * (1 - turn) + (turn ? v[place(to, 1 - near, 0)] * turn : 0);
  };
  /** Points, and missed first serves, that may have gone by unseen before the next rally. */
  const skip = (v: Float64Array, back: boolean) => {
    let step = v;
    const out = Float64Array.from(v);
    for (let k = 0; k < MOST_LOST; k++) {
      const next = new Float64Array(size);
      for (let i = 0; i < N; i++) for (let near = 0; near < 2; near++) {
        const a = place(i, near, 0), b = a + 1, p = first[i];
        if (back) {
          const on = LOST * (p * get(step, i, near, 0) + (1 - p) * get(step, i, near, 1));
          next[a] = on;
          next[b] = on;
        } else {
          const from = LOST * (step[a] + step[b]);
          if (from > 0) { put(next, i, near, 0, from * p); put(next, i, near, 1, from * (1 - p)); }
        }
      }
      for (let i = 0; i < size; i++) out[i] += next[i];
      step = next;
    }
    for (let a = 0; a < size; a += 2) {
      if (back) out[a] += odds.unseen * out[a + 1];
      else out[a + 1] += odds.unseen * out[a];
    }
    return out;
  };
  /** How well this rally suits being played at each place, for each way it could have gone. */
  const suits = seen.map((s) => {
    const real = clamp(s.real), fault = clamp(s.fault), won = clamp(s.near), by = clamp(s.by), deuce = clamp(s.deuce);
    const w = new Float64Array(size), l = new Float64Array(size), f = new Float64Array(size);
    for (let i = 0; i < N; i++) {
      const x = n.nodes[i], right = (x.points[0] + x.points[1]) % 2 === 0;
      for (let near = 0; near < 2; near++) for (let second = 0; second < 2; second++) {
        const a = place(i, near, second), nearServes = (x.server === 0) === (near === 1);
        const here = real * (nearServes ? by : 1 - by) * (right ? deuce : 1 - deuce), us = near ? won : 1 - won;
        w[a] = here * (1 - fault) * (1 - odds.missed[second]) * first[i] * us;
        l[a] = here * (1 - fault) * (1 - odds.missed[second]) * (1 - first[i]) * (1 - us);
        f[a] = here * fault * odds.missed[second] * 0.5; // a miss says nothing about who won, which counts as a coin flip above
      }
    }
    return { w, l, f, not: (1 - real) / 8 }; // three coin flips, so a rally that isn't a point says nothing about the score
  });
  const before: Float64Array[] = [];
  let v: Float64Array = new Float64Array(size);
  for (const s of n.start) v[place(s, +starts, 0)] = 1 / n.start.length;
  for (let t = 0; t < T; t++) {
    const from = skip(v, false);
    before.push(from);
    const { w, l, f, not } = suits[t], next = new Float64Array(size);
    for (let i = 0; i < N; i++) {
      const loses = n.nodes[i].server === 0 ? 1 : 0;
      for (let near = 0; near < 2; near++) for (let second = 0; second < 2; second++) {
        const a = place(i, near, second);
        if (!from[a]) continue;
        next[a] += from[a] * not;
        put(next, i, near, 0, from[a] * w[a]);
        put(next, i, near, 1, from[a] * l[a]);
        if (second) put(next, i, near, loses, from[a] * f[a]);
        else next[a + 1] += from[a] * f[a];
      }
    }
    const sum = scale(next);
    if (!sum) return null;
    fits += Math.log(sum);
    v = next;
  }
  const last = new Float64Array(size);
  for (let i = 0; i < N; i++) if (n.ends[i]) last.fill(1, i * 4, i * 4 + 4);
  let back: Float64Array = skip(last, true), there = 0;
  for (let i = 0; i < size; i++) there += v[i] * back[i];
  if (!(there > 0)) return null;
  fits += Math.log(there);
  const out: Fitted[] = new Array(T);
  for (let t = T - 1; t >= 0; t--) {
    const { w, l, f, not } = suits[t], from = before[t], prev = new Float64Array(size);
    let won = 0, lost = 0, fault = 0, none = 0, by = 0, again = 0, double = 0, close = 0, best = -1, at = 0;
    for (let i = 0; i < N; i++) {
      const mine = n.nodes[i].server === 0;
      let score = 0;
      for (let near = 0; near < 2; near++) for (let second = 0; second < 2; second++) {
        const a = place(i, near, second);
        const p = w[a] * get(back, i, near, 0), q = l[a] * get(back, i, near, 1), c = not * back[a];
        const d = f[a] * (second ? get(back, i, near, mine ? 1 : 0) : back[a + 1]);
        prev[a] = p + q + c + d;
        if (!from[a]) continue;
        won += from[a] * p;
        lost += from[a] * q;
        none += from[a] * c;
        if (!second) fault += from[a] * d;
        else {
          double += from[a] * d;
          if (mine) lost += from[a] * d;
          else won += from[a] * d;
        }
        const here = from[a] * (p + q + d);
        if (mine) by += here;
        if (second) again += here;
        if (near) close += here;
        score += here;
      }
      if (score > best) { best = score; at = i; }
    }
    const real = won + lost + fault, all = real + none, x = n.nodes[at], of = (p: number) => (real ? p / real : 0.5);
    if (!(all > 0)) return null;
    out[t] = {
      won: won / all, lost: lost / all, fault: fault / all, none: none / all, by: of(by), second: of(again), double: of(double), near: of(close),
      at: { sets: x.set, games: x.games, points: x.points, breaker: x.to > 0, server: x.server === 0 ? "us" : "them" },
    };
    scale(prev);
    back = t ? skip(prev, true) : prev;
  }
  return { out, fits };
}

/** What a rally most likely was. */
export const likely = (s: Record<Outcome, number>): Outcome => OUTCOMES.reduce((a, b) => (s[b] > s[a] ? b : a));
/** How unsure a rally still is: 0 when nothing is in doubt, up to 1. */
export const doubt = (s: Record<Outcome, number>): number => 1 - s[likely(s)];
/** The rally most worth asking the coach about next, or -1 when each is at least this sure. */
export function ask(fitted: readonly Record<Outcome, number>[], sure = 0.95): number {
  let worst = -1, most = 1 - sure;
  fitted.forEach((s, i) => { if (doubt(s) > most) { most = doubt(s); worst = i; } });
  return worst;
}
/** What the coach said about one rally, put in place of the camera's guess. They name the end that won it, as they see it in the clip. */
export const told = (s: Seen, was: "near" | "far" | "fault" | "none"): Seen =>
  was === "none" ? { ...s, real: 0 } : was === "fault" ? { ...s, real: 1, fault: 1 } : { ...s, real: 1, fault: 0, near: was === "near" ? 1 : 0 };
