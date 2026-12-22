import assert from "node:assert/strict";
import test from "node:test";
import { ballAt, COURT, Duel, Lateness, LEVELS, Match, MEET, POINTS, random, secondBounce, seriesFor, weakest, weekOf, worth, type Grade, type Happening, type Level, type Options } from "./match";

/** A made-up player: how often each part of the swing is right, and how uneven the timing is (ms). */
interface Bot { up: number; through: number; spread: number; clever?: number }
function play(o: Partial<Options> & { level: Level }, bot: Bot, seed: number, step = 16) {
  const rnd = random(seed), bell = () => Math.sqrt(-2 * Math.log(1 - rnd())) * Math.cos(2 * Math.PI * rnd());
  let up = false, finish = 1, plan: number | null = null, seen: unknown = null, t = 0; const all: Happening[] = [];
  const m = new Match({ seed, ...o, senses: { up: () => up, finish: () => finish } });
  for (; t < 900_000 && !m.over; t += step) {
    all.push(...m.update(t));
    const f = m.incoming; if (f && f !== seen) { seen = f; up = rnd() < bot.up; finish = m.short && rnd() < (bot.clever ?? 0) ? 0.1 : rnd() < bot.through ? 0.95 : 0.35 + rnd() * 0.3; plan = f.met + bell() * bot.spread; }
    if (plan !== null && t >= plan + 50) { m.swing(plan, t); plan = null; }
  }
  return { m, all, t };
}
const wins = (level: Level, bot: Bot, n = 80) => { let w = 0; for (let i = 0; i < n; i++) w += Number(play({ level }, bot, i + 1).m.score.you >= POINTS); return w / n; };
const NOVICE: Bot = { up: 0.4, through: 0.5, spread: 75 }, FAIR: Bot = { up: 0.75, through: 0.75, spread: 55, clever: 0.4 }, GOOD: Bot = { up: 0.95, through: 0.92, spread: 38, clever: 0.8 }, FLICK: Bot = { up: 0, through: 0, spread: 15 };

test("a flick loses however well it is timed, and the better swing wins", () => {
  const table = LEVELS.map((l) => ({ level: l.id, flick: wins(l, FLICK), novice: wins(l, NOVICE), fair: wins(l, FAIR), good: wins(l, GOOD) }));
  if (process.env.TABLE) { console.table(table); for (const l of LEVELS) console.log(l.id, [NOVICE, FAIR, GOOD].map((b) => { const r = [1, 2, 3, 4, 5, 6].map((s) => play({ level: l }, b, s)); return `${Math.round(r.reduce((a, x) => a + x.t, 0) / 6000)}s longest ${Math.max(...r.map((x) => x.m.longest))}`; }).join(" | ")); }
  for (const row of table) { assert.ok(row.flick === 0, `${row.level} flick ${row.flick}`); assert.ok(row.good >= row.fair && row.fair >= row.novice, row.level); }
  assert.ok(table[0].novice >= 0.4, "a beginner can beat the first one"); assert.ok(table[4].good >= 0.6, "the last one can be beaten"); assert.ok(table[4].fair <= 0.35, "but not by a fair player");
});

test("three clean swings beat Rusher, and a miss gives the point away", () => {
  const perfect = play({ level: LEVELS[1] }, { up: 1, through: 1, spread: 0 }, 3);
  assert.equal(perfect.m.score.them, 0); assert.equal(perfect.m.longest, 3); assert.deepEqual(perfect.m.tally.through, { good: 15, of: 15 });
  const m = new Match({ level: LEVELS[0], senses: { up: () => true, finish: () => 1 } }), all: Happening[] = [];
  for (let t = 0; t < 40_000 && !m.over; t += 16) all.push(...m.update(t));
  assert.deepEqual(m.score, { you: 0, them: POINTS }); assert.ok(all.every((e) => e.kind !== "point" || e.why === "missed"));
});

test("stopping short wins the point only when they are stuck at the back", () => {
  const run = (level: Level, shortFrom: number) => { let n = 0; const m = new Match({ level, senses: { up: () => true, finish: () => (n > shortFrom ? 0.1 : 1) } }), all: Happening[] = []; let last: unknown = null;
    for (let t = 0; t < 60_000 && !all.some((e) => e.kind === "point"); t += 16) { all.push(...m.update(t)); const f = m.incoming; if (f && f !== last && t >= f.met) { last = f; n++; m.swing(f.met, t); } }
    return { m, why: all.find((e) => e.kind === "point") as Extract<Happening, { kind: "point" }> }; };
  const good = run(LEVELS[3], 2); assert.equal(good.why.why, "drop"); assert.equal(good.why.to, "you"); assert.equal(good.why.shots, 3);
  assert.equal(good.m.tally.through.of, 2, "a drop is not a poor finish");
  assert.equal(run(LEVELS[3], 0).why.to, "them");
});

test("the ball is at your hitting place on time, stays in the court, and a late swing sends it from where it is", () => {
  const { m } = { m: new Match({ level: LEVELS[2], seed: 4, senses: { up: () => true, finish: () => 1 } }) }; let balls = 0, last: unknown = null;
  for (let t = 0; t < 60_000 && balls < 12; t += 16) {
    m.update(t); const f = m.flight; if (f) { const p = ballAt(f, t); assert.ok(p.x >= -0.01 && p.x <= COURT.long && p.y >= -0.01 && p.y < COURT.top, JSON.stringify(p)); }
    const i = m.incoming; if (i && i !== last && t >= i.met) { last = i; balls++; const p = ballAt(i, i.met); for (const k of ["x", "y", "z"] as const) assert.ok(Math.abs(p[k] - MEET[k]) < 1e-6); assert.ok(Math.abs(ballAt(i, secondBounce(i)).y) < 1e-6); m.swing(i.met, t); assert.ok(Math.abs(m.flight!.from.x - ballAt(i, t).x) < 0.01); }
  }
  assert.equal(balls, 12);
});

test("the camera's delay is taken off, and a hand that wasn't up makes a slower ball", () => {
  const met = (offset: number, late: number, up: boolean) => { const asked: number[] = [], m = new Match({ level: LEVELS[0], feel: { offset }, senses: { up: (a) => { asked.push(a); return up; }, finish: () => 1 } }); let t = 0; while (!m.incoming) m.update((t += 16)); const f = m.incoming; return { g: m.swing(f.met + late, f.met + late + 60), f, asked, sent: m.flight! }; };
  const a = met(120, 120, true); assert.equal(a.g!.timing, 0); assert.ok(a.g!.front); assert.equal(a.asked[0], a.f.onFloor - 160 + 120);
  assert.equal(met(0, 200, true).g!.front, false); assert.equal(met(0, 400, true).g, null);
  const quick = a.sent, slow = met(0, 0, false).sent; assert.ok(slow.met - slow.start > quick.met - quick.start + 300);
});

test("turns, lessons and the week's twelve: the same balls for everyone, scored on the swing", () => {
  assert.deepEqual(seriesFor(2948, 12), seriesFor(2948, 12)); assert.notDeepEqual(seriesFor(2948, 12), seriesFor(2949, 12));
  const mon = 20_808; assert.equal(new Date(mon * 864e5).getUTCDay(), 1); assert.equal(weekOf(mon), weekOf(mon + 6)); assert.equal(weekOf(mon + 7), weekOf(mon) + 1); assert.equal(weekOf(mon - 1), weekOf(mon) - 1);
  const series = seriesFor(7, 12); assert.ok(series.some((b) => b.short) && series.filter((b) => b.short).length <= 3 && !series[0].short);
  const best = play({ level: LEVELS[1], series, adapt: false }, { up: 1, through: 1, spread: 0, clever: 1 }, 1), flick = play({ level: LEVELS[1], series, adapt: false }, FLICK, 1);
  assert.equal(best.m.points, 60); assert.equal(best.m.balls, 12); assert.ok(flick.m.points <= 15, `${flick.m.points}`);
  assert.equal(worth(null), 0); assert.equal(worth({ up: true, front: true, ended: false, clean: false } as Grade), 2);
});

test("balls speed up after three clean swings and slow down after three poor ones, unless they are the same for everyone", () => {
  const series = Array.from({ length: 6 }, () => ({ pace: 1, short: false }));
  assert.ok(play({ level: LEVELS[0], series }, { up: 1, through: 1, spread: 0 }, 1).m.ease < 0.9); assert.ok(play({ level: LEVELS[0], series }, FLICK, 1).m.ease > 1.1);
  assert.equal(play({ level: LEVELS[0], series, adapt: false }, FLICK, 1).m.ease, 1);
});

test("the one thing to fix is the part that went wrong most, and nothing when it all went well", () => {
  const t = (a: number, b: number, c: number) => ({ up: { good: a, of: 10 }, front: { good: b, of: 10 }, through: { good: c, of: 10 } });
  assert.equal(weakest(t(4, 9, 7)), "up"); assert.equal(weakest(t(9, 9, 3)), "through"); assert.equal(weakest(t(9, 9, 9)), null); assert.equal(weakest({ up: { good: 0, of: 2 }, front: { good: 2, of: 2 }, through: { good: 0, of: 2 } }), null);
});

test("two players get the same balls, change places once a round, and the better swings win", () => {
  const d = new Duel(5), order: number[] = [], same: boolean[] = [];
  const turn = (points: number, off = 40) => { order.push(d.turn); return d.take(points, off); };
  const first = d.series; assert.equal(turn(12), "swap"); assert.deepEqual(d.series, first); assert.equal(d.target, 12); assert.equal(turn(9), "round"); assert.deepEqual(d.wins, [1, 0]); same.push(JSON.stringify(first) === JSON.stringify(d.series));
  assert.equal(d.target, null); turn(15); assert.equal(turn(15, 20), "round", "a tie goes to the better timing"); assert.deepEqual(d.last, { scores: [15, 15], winner: 0, close: true });
  turn(3); assert.equal(turn(20), "round"); turn(4); assert.equal(turn(20), "over"); assert.deepEqual(d.wins, [3, 1]); assert.equal(d.winner, 0);
  assert.deepEqual(order, [0, 1, 1, 0, 0, 1, 1, 0]); assert.deepEqual(same, [false]);
});

test("the game learns how late the camera is from the first hits, then stops, and never excuses early swings", () => {
  const l = new Lateness(40); for (const late of [150, 170, 160, 155, 400]) l.take(late - l.offset); assert.ok(Math.abs(l.offset - 160) < 1, `${l.offset}`);
  for (let i = 0; i < 9; i++) l.take(300 - l.offset); const kept = l.offset; l.take(320 - l.offset); assert.equal(l.offset, kept);
  const early = new Lateness(); for (let i = 0; i < 6; i++) early.take(-150 - early.offset); assert.equal(early.offset, -40);
});
