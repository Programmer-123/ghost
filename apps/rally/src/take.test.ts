import assert from "node:assert/strict";
import { test } from "node:test";
import { drawnFigure, Playback, Recorder } from "./figure";
import { Store } from "./store";
import { cleanName, houseTake, pack, scoreAt, unpack, type Take } from "./take";

const DAY = 20808;

test("a round survives the trip through a link", () => {
  for (const pace of ["gentle", "club", "fast"] as const) {
    const was: Take = { ...houseTake(DAY, pace), name: "Zoë O’Neil", hand: "left" }, text = pack(was), now = unpack(text)!;
    assert.ok(now, "unpacks"); assert.ok(text.length < 400, `${text.length} letters`);
    assert.equal(now.score, was.score); assert.equal(now.name, "Zoë O’Neil"); assert.equal(now.pace, pace); assert.equal(now.day, DAY); assert.equal(now.hand, "left"); assert.equal(now.wall, was.wall); assert.equal(now.shots.length, was.shots.length);
    now.shots.forEach((s, i) => { assert.ok(Math.abs(s.t - was.shots[i].t) <= 40); assert.ok(Math.abs(s.x - was.shots[i].x) < 0.03 && Math.abs(s.y - was.shots[i].y) < 0.03); });
    assert.equal(now.house, undefined, "a friend's ghost is never passed off as the computer's"); assert.equal(now.motion, undefined);
  }
});

test("a broken or made-up link is refused, and a name can't carry markup", () => {
  const good = pack({ ...houseTake(DAY, "gentle"), name: "Sam" });
  for (const bad of ["", "x", "#".repeat(40), good.slice(0, -3), good.slice(0, 20), `${good}AAAA`, good.replace(/^./, "Z"), "A".repeat(1300), "%3Cscript%3E"]) assert.equal(unpack(bad), null, bad.slice(0, 30));
  let accepted = 0; for (let i = 5; i < good.length; i++) if (unpack(good.slice(0, i) + (good[i] === "A" ? "B" : "A") + good.slice(i + 1))) accepted++;
  assert.ok(accepted < good.length * 0.03, `${accepted} altered links slipped by`);
  assert.equal(cleanName('<img src=x onerror="1">'), "img srcx onerr"); assert.equal(cleanName("  A   B "), "A B");
});

test("the computer's ghost is beatable, the same for everyone that day, and adds up", () => {
  for (let day = DAY; day < DAY + 20; day++) {
    const a = houseTake(day, "gentle"), b = houseTake(day, "gentle"); assert.deepEqual(a, b);
    assert.equal(scoreAt(a, 1e9), a.score); assert.ok(a.score > 1200 && a.score < 14_000, `day ${day}: ${a.score}`);
  }
});

test("your ghost moves as you did", () => {
  const rec = new Recorder(); for (let t = 0; t < 3000; t += 16) rec.add(t, drawnFigure(((t + 900) % 1800) - 900, t, "right"));
  const back = new Playback(rec.done());
  for (const t of [400, 1200, 2300]) { const a = back.at(t)!, b = drawnFigure(((t + 900) % 1800) - 900, t, "right"); a.forEach((p, i) => assert.ok(Math.hypot(p.x - b[i].x, p.y - b[i].y) < 0.35, `joint ${i} at ${t}`)); }
});

test("bests, days played and the line a tester sends back", () => {
  const kept = new Map<string, string>(), box = { getItem: (k: string) => kept.get(k) ?? null, setItem: (k: string, v: string) => void kept.set(k, v) };
  const take = (day: number, score: number): Take => ({ ...houseTake(day, "gentle"), house: undefined, score });
  let s = new Store(box); assert.equal(s.report(), null); assert.equal(s.mine(DAY, "gentle"), null);
  assert.equal(s.finish(take(DAY, 900), DAY), true); assert.equal(s.finish(take(DAY, 700), DAY), false); assert.equal(s.mine(DAY, "gentle")!.score, 900);
  s = new Store(box); assert.equal(s.finish(take(DAY + 8, 400), DAY + 8), true);
  assert.equal(s.mine(DAY + 8, "gentle")!.score, 400); assert.equal(s.mine(DAY + 9, "gentle")!.score, 400); assert.equal(s.mine(DAY, "club"), null);
  assert.match(s.report()!, /Came back on 1 other day: .*yes, 1 day\. 3 rounds, best 900\./);
  for (const junk of ["{", "null", '{"best":3,"days":"x","pace":"warp"}']) { kept.set("ghost-rally:1", junk); assert.equal(new Store(box).data.pace, "gentle"); }
  assert.doesNotThrow(() => { const full = new Store({ getItem: () => null, setItem: () => { throw new Error("full"); } }); full.finish(take(DAY, 5), DAY); });
});
