import test from "node:test";
import assert from "node:assert/strict";
import { Rally, PACES, ROUND_MS, COURT, EARLY_MS, LATE_MS, aim, ballAt, multiplier, random, tileCentre, wallTiles, PLAIN, AIM_MS, type PaceId, type RallyEvent } from "./rally";

/** A player who picks a tile and aims for it, with a spread in their timing and hand height. */
function play(o: { day: number; pace: PaceId; timing: number; height: number; whiff: number; seed: number; lag?: number }) {
  const r = new Rally({ day: o.day, pace: o.pace, hand: "right" });
  const rnd = random(o.seed), bell = () => Math.sqrt(-2 * Math.log(1 - rnd())) * Math.cos(2 * Math.PI * rnd());
  const events: RallyEvent[] = []; let plan: { at: number; height: number; seen: number } | null = null, planned: unknown = null;
  for (let t = 0; !r.over && t < 90_000; t += 16) {
    events.push(...r.update(t));
    if (r.ball?.phase === "in" && planned !== r.ball) {
      planned = r.ball; plan = null;
      if (rnd() >= o.whiff) {
        const target = r.bonus && rnd() < 0.6 ? r.bonus : r.standing[Math.floor(rnd() * r.standing.length)];
        const c = tileCentre(target), at = r.ball.end + (c.x / (COURT.width / 2)) * AIM_MS * r.ball.side + bell() * o.timing;
        const mid = (COURT.top + COURT.tin) / 2, up = (c.y - mid) / ((COURT.top - COURT.tin) / 2) * 0.6 + PLAIN.height + bell() * o.height;
        plan = { at, height: up, seen: at + (o.lag ?? 180) };
      }
    }
    if (plan && t >= plan.seen) { const e = r.swing(plan); if (e) { events.push(e); r.delay(t); } plan = null; }
  }
  return { r, events };
}

test("a wall is the same for everyone on a day, mirror-symmetric, and gets harder", () => {
  assert.deepEqual(wallTiles(20443, 1), wallTiles(20443, 1));
  assert.notDeepEqual(wallTiles(20443, 1), wallTiles(20444, 1));
  for (let day = 20000; day < 20060; day++) for (const wall of [1, 2, 3, 6]) {
    const tiles = wallTiles(day, wall), at = new Map(tiles.map((t) => [`${t.col},${t.row}`, t]));
    assert.equal(at.size, tiles.length);
    for (const t of tiles) assert.equal(at.get(`${6 - t.col},${t.row}`)?.hard, t.hard);
  }
  const size = (w: number) => wallTiles(20443, w).length;
  assert.ok(size(1) >= 16 && size(1) <= 17 && size(3) > size(1));
});

test("early pulls the ball across a right-hander's forehand, late pushes it wide, and a backhand mirrors that", () => {
  assert.ok(aim(-120, 0.55, 1, PLAIN).x < -1);
  assert.ok(aim(120, 0.55, 1, PLAIN).x > 1);
  assert.ok(aim(-120, 0.55, -1, PLAIN).x > 1);
  assert.ok(aim(0, 1.1, 1, PLAIN).y > aim(0, 0.55, 1, PLAIN).y && aim(0, 0.1, 1, PLAIN).y < aim(0, 0.55, 1, PLAIN).y);
  for (const timing of [-400, 0, 400]) for (const h of [-1, 0.5, 3]) { const p = aim(timing, h, 1, PLAIN); assert.ok(Math.abs(p.x) < COURT.width / 2 && p.y > COURT.tin && p.y < COURT.top); }
});

test("the ball starts on the wall, bounces once and reaches the hand", () => {
  const r = new Rally({ day: 1, pace: "club", hand: "right" }); r.update(0); const b = r.ball!;
  const a = ballAt(b, b.start), z = ballAt(b, b.end);
  assert.ok(Math.abs(a.z) < 1e-9 && Math.abs(z.z - COURT.player) < 1e-9 && Math.abs(z.y - b.to.y) < 1e-6 && Math.abs(z.x - b.to.x) < 1e-9);
  let floor = 0, was = 1; for (let t = b.start; t <= b.end; t++) { const { y } = ballAt(b, t); if (y < 0.05 && was >= 0.05) floor++; was = y; }
  assert.equal(floor, 1);
});

test("a swing counts inside the window and not outside it", () => {
  for (const [timing, ok] of [[-EARLY_MS - 5, false], [-EARLY_MS + 5, true], [0, true], [LATE_MS - 5, true], [LATE_MS + 5, false]] as const) {
    const r = new Rally({ day: 1, pace: "gentle", hand: "right" }); r.update(0);
    assert.equal(!!r.swing({ at: r.ball!.end + timing, height: 0.5 }), ok, `${timing}`);
  }
});

test("a player's own offset is taken out", () => {
  const r = new Rally({ day: 1, pace: "gentle", hand: "right", feel: { offset: 90, height: 0.55 } }); r.update(0);
  const e = r.swing({ at: r.ball!.end + 90, height: 0.55 }); assert.ok(e?.kind === "hit" && e.timing === 0);
});

test("one ball takes one swing, and swinging at nothing does nothing", () => {
  const r = new Rally({ day: 1, pace: "club", hand: "left" }); assert.equal(r.swing({ at: 0, height: 0.5 }), null);
  r.update(0); const at = r.ball!.end; assert.ok(r.swing({ at, height: 0.5 })); assert.equal(r.swing({ at: at + 30, height: 0.5 }), null); assert.equal(r.hits, 1);
});

test("nobody swinging loses every ball and ends on time", () => {
  const { r, events } = play({ day: 5, pace: "club", timing: 0, height: 0, whiff: 1.1, seed: 1 });
  assert.equal(r.score, 0); assert.equal(events.filter((e) => e.kind === "miss").length, r.balls - (events.at(-2)?.kind === "miss" ? 0 : 1));
  assert.equal(events.at(-1)?.kind, "end");
});

test("the score is the sum of what the events say, and a round ends within three seconds of its length", () => {
  for (let seed = 0; seed < 60; seed++) for (const pace of ["gentle", "club", "fast"] as const) {
    const { r, events } = play({ day: 20000 + seed, pace, timing: 60, height: 0.15, whiff: 0.08, seed });
    const sum = events.reduce((s, e) => s + (e.kind === "wall" || e.kind === "clear" ? e.points : 0), 0);
    assert.equal(sum, r.score); assert.ok(r.over);
    const end = events.at(-1)!; assert.ok(end.kind === "end" && end.t >= ROUND_MS && end.t < ROUND_MS + 3000, `${end.t}`);
    let was = -1; for (const e of events) { assert.ok(e.t >= was - 400, "events in order"); was = Math.max(was, e.t); }
    for (const e of events) if (e.kind === "hit") assert.ok(Math.abs(e.to.x) <= COURT.width / 2 && e.to.y >= COURT.tin && e.to.y <= COURT.top);
  }
});

test("steadier timing scores more, at every pace", () => {
  for (const pace of Object.keys(PACES) as PaceId[]) {
    const mean = (timing: number, whiff: number, height: number) => { let s = 0; for (let k = 0; k < 60; k++) s += play({ day: 20000 + k, pace, timing, whiff, height, seed: k }).r.score; return s / 60; };
    const steady = mean(35, 0.02, 0.1), fair = mean(80, 0.08, 0.2), wild = mean(150, 0.2, 0.35);
    assert.ok(steady > fair * 1.15 && fair > wild * 1.15, `${pace}: ${steady.toFixed(0)} ${fair.toFixed(0)} ${wild.toFixed(0)}`);
  }
});

test("the multiplier climbs to five", () => assert.deepEqual([0, 3, 4, 8, 16, 90].map(multiplier), [1, 1, 2, 3, 5, 5]));

export { play };
