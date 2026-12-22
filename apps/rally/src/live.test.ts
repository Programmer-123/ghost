import assert from "node:assert/strict";
import test from "node:test";
import { FIRST_TO, INSIDE, Live, meetAt, other, PUSH, type Live_Event, type LiveOptions, type Who } from "./live";
import { ballAt, random, secondBounce } from "./match";

/** A made-up player: how often each part of the swing is right, how uneven the timing is (ms), and how often they don't swing at all. Hurried, they get worse. */
interface Bot { up: number; through: number; spread: number; asleep?: number }
function play(bots: [Bot, Bot], seed: number, o: Partial<LiveOptions> = {}, step = 16) {
  const rnd = random(seed * 13 + 5), bell = () => Math.sqrt(-2 * Math.log(1 - rnd())) * Math.cos(2 * Math.PI * rnd());
  const up = [false, false], finish = [1, 1]; let plan: { w: Who; at: number } | null = null, seen: unknown = null, t = 0; const all: Live_Event[] = [];
  const m = new Live({ senses: [0, 1].map((w) => ({ up: () => up[w], finish: () => finish[w] })) as unknown as LiveOptions["senses"], ...o });
  for (; t < 900_000 && !m.over; t += step) {
    all.push(...m.update(t)); const f = m.incoming;
    // Decide once the ball is off the wall, when its timing is final.
    if (f && f !== seen && t > f.onWall) { seen = f; const w = f.to, b = bots[w]; const rush = Math.max(0, 2150 / (f.met - f.start) - 1), odds = b.up / (1 - b.up + 1e-9); up[w] = rnd() < (b.up >= 1 ? 1 : 1 / (1 + Math.exp(3 * rush) / odds)); plan = rnd() < (b.asleep ?? 0) ? null : { w, at: f.met + bell() * b.spread * (1 + rush) }; }
    if (plan && t >= plan.at + 50) { finish[plan.w] = rnd() < bots[plan.w].through ? 0.95 : 0.3; m.swing(plan.w, plan.at, t); plan = null; }
  }
  return { m, all, t };
}
const rate = (a: Bot, b: Bot, n = 200, o: Partial<LiveOptions> = {}) => { let w = 0, t = 0, shots = 0, long = 0, points = 0; for (let i = 0; i < n; i++) { const r = play([a, b], i + 1, { first: (i % 2) as Who, ...o }); w += Number(r.m.score[0] >= FIRST_TO); t += r.t; long = Math.max(long, r.m.longest); points += r.m.score[0] + r.m.score[1]; shots += r.all.filter((e) => e.kind === "graded").length; } return { wins: w / n, seconds: t / n / 1000, rally: shots / points, long, points: points / n - FIRST_TO }; };
/** Two players who do exactly as they are told: which parts each gets right, shot by shot. */
function script(shots: [who: Who, parts: string][], o: Partial<LiveOptions> = {}) {
  let up = false, finish = 1, i = 0, t = 0; const all: Live_Event[] = [], sense = { up: () => up, finish: () => finish }, m = new Live({ senses: [sense, sense], ...o });
  for (; t < 60_000 && !m.over; t += 16) {
    all.push(...m.update(t)); const f = m.incoming; if (all.some((e) => e.kind === "point")) break;
    if (f && i < shots.length && m.turn === f.to && t >= f.met && m.shots === i) { const [w, parts] = shots[i]; assert.equal(f.to, w, "they take it in turns"); up = parts.includes("u"); finish = parts.includes("t") ? 1 : 0.2; if (parts.includes("f")) { assert.equal(m.swing(other(w), f.met, t), null, "only whoever's ball it is can hit it"); assert.ok(m.swing(w, f.met, t)); } i++; }
  }
  return { m, all, point: all.find((e) => e.kind === "point") as Extract<Live_Event, { kind: "point" }> | undefined, graded: all.filter((e) => e.kind === "graded") as Extract<Live_Event, { kind: "graded" }>[] };
}
const NOVICE: Bot = { up: 0.4, through: 0.5, spread: 85, asleep: 0.05 }, FAIR: Bot = { up: 0.7, through: 0.75, spread: 60, asleep: 0.02 }, GOOD: Bot = { up: 0.93, through: 0.9, spread: 40 }, FLICK: Bot = { up: 0, through: 0, spread: 15 };

test("the better swing wins, and a flick never does", () => {
  const table = { "good v novice": rate(GOOD, NOVICE), "good v fair": rate(GOOD, FAIR), "fair v novice": rate(FAIR, NOVICE), "good v flick": rate(GOOD, FLICK), "novice v flick": rate(NOVICE, FLICK), "novice v novice": rate(NOVICE, NOVICE), "fair v fair": rate(FAIR, FAIR), "good v good": rate(GOOD, GOOD), "flick v flick": rate(FLICK, FLICK, 20) };
  if (process.env.TABLE) console.table(table);
  assert.ok(table["good v novice"].wins > 0.9); assert.ok(table["good v fair"].wins > 0.7); assert.ok(table["fair v novice"].wins > 0.7);
  assert.equal(table["good v flick"].wins, 1); assert.ok(table["novice v flick"].wins > 0.75, `${table["novice v flick"].wins}`);
  for (const k of ["novice v novice", "fair v fair", "good v good"] as const) { assert.ok(Math.abs(table[k].wins - 0.5) < 0.12, `${k} ${table[k].wins}`); assert.ok(table[k].seconds > 50 && table[k].seconds < 240, `${k} ${table[k].seconds}`); }
});

test("how a point ends", () => {
  const missed = script([[0, "uft"], [1, "-"]]); assert.deepEqual([missed.point!.to, missed.point!.why], [0, "missed"]);
  const away = script([[0, "f"], [1, "uf"]]); assert.equal(away.graded[0].chance, true); assert.equal(away.graded[1].winner, true); assert.deepEqual([away.point!.to, away.point!.why], [1, "away"]);
  const wasted = script([[0, "f"], [1, "f"], [0, "uft"]]); assert.equal(wasted.graded[1].winner, false, "a flick can't put a chance away"); assert.deepEqual([wasted.point!.to, wasted.point!.why], [0, "away"]);
  const pushed = script([[0, "uft"], [1, "uf"], [0, "uft"], [1, "uf"], [0, "uft"]]); assert.deepEqual([pushed.point!.to, pushed.point!.why, pushed.point!.shots], [0, "pushed", 5]);
  const loose = script([[0, "f"], [1, "f"], [0, "f"], [1, "f"], [0, "f"]]); assert.deepEqual([loose.point!.to, loose.point!.why], [1, "loose"]);
});

test("the ball stays in the court and gets to where it is hit", () => {
  for (const near of [0, 1] as Who[]) for (let seed = 1; seed < 12; seed++) {
    const m = new Live({ senses: [0, 1].map(() => ({ up: () => rnd() < 0.6, finish: () => (rnd() < 0.6 ? 1 : 0.2) })) as unknown as LiveOptions["senses"], near }), rnd = random(seed);
    for (let t = 0; t < 120_000 && !m.over; t += 16) {
      m.update(t); const f = m.incoming, any = m.flight; if (any && t >= any.start && t < secondBounce(any)) assert.ok(INSIDE(ballAt(any, t)), JSON.stringify([ballAt(any, t), any.dead]));
      if (!f || t < f.met) continue; const at = ballAt(f, f.met), want = meetAt(m.spot(f.to)); assert.ok(Math.hypot(at.x - want.x, at.y - want.y) < 0.05); assert.ok(f.met - f.onFloor >= 360 && f.onFloor > f.onWall + 200, "there is time to see it"); m.swing(f.to, f.met, t);
    }
  }
});

test("a head start and a hand up for whoever is behind", () => {
  const ahead = new Live({ senses: [{ up: () => true, finish: () => 1 }, { up: () => true, finish: () => 1 }], lead: [0, 3] }); for (let t = 0; t < 1000; t += 16) ahead.update(t);
  assert.deepEqual(ahead.score, [0, 3]); assert.equal(ahead.push, 0, "a head start isn't being ahead");
  let missing = true; const m = new Live({ senses: [{ up: () => true, finish: () => 1 }, { up: () => true, finish: () => 1 }] }); for (let t = 0; t < 60_000 && m.score[0] < 2; t += 16) { m.update(t); const f = m.incoming; if (f && t >= f.met && f.to === 0) m.swing(0, f.met, t); if (m.score[0] === 1) missing = false; }
  assert.equal(missing, false); for (let t = 60_000; t < 63_000; t += 16) m.update(t); assert.equal(m.push, -(PUSH - 1), "two behind starts on top");
});
