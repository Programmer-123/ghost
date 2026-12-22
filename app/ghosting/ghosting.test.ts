// JITI_JSX=1 JITI_ALIAS='{"@/":"'$PWD'/"}' node --import jiti/register --test app/ghosting/*.test.ts

import assert from "node:assert/strict";
import { test } from "node:test";
import { SPORTS, type SpotId, type Sport } from "./courts";
import { FAST, LIMITS, LONGEST_SET, MOST_WORK, callWords, decodeDrill, encodeDrill, fit, totalWork, workOf, type Drill } from "./drill";
import { addDone, parseKept } from "./kept";
import { PRESETS, START, drillFrom } from "./presets";
import { READY_MS, begin, callsFor, cutSet, easeBy, madeIn, nowAt, paceOf, pause, resume, stop, tick, type Run } from "./run";
import { doneMessage, drillMessage } from "./words";

/** The same "random" numbers every time. */
const dice = (seed: number) => () => {
  seed = (seed * 1664525 + 1013904223) >>> 0;
  return seed / 2 ** 32;
};
/** Plays time in small steps until `until`, and says when each sound came, in seconds. */
function play(r: Run, until: (r: Run) => boolean, step = 40, rng = dice(3)) {
  const heard: { at: number; tone: string; words?: string }[] = [];
  let at = 0;
  while (!until(r)) {
    at += step;
    const next = tick(r, step, rng);
    heard.push(...next.sounds.map((s) => ({ at: at / 1000, ...s })));
    r = next.run;
    assert.ok(at < 3 * 3600_000, "never ended");
  }
  return { r, heard };
}
const all = (Object.keys(SPORTS) as Sport[]).flatMap((s) => PRESETS[s].map((p) => drillFrom(s, p)));
const inside = (d: Drill) => {
  assert.ok(d.pace >= LIMITS.pace[0] && d.pace <= LIMITS.pace[1] && d.calls >= LIMITS.calls[0] && d.calls <= LIMITS.calls[1]);
  assert.ok(workOf(d) <= LONGEST_SET && totalWork(d) <= MOST_WORK && d.sets >= 1 && d.rest >= LIMITS.rest[0] && d.rest <= LIMITS.rest[1], JSON.stringify(d));
  if (d.pace < FAST) assert.ok(d.rest >= workOf(d) && workOf(d) <= 60);
};

test("every drill to start from is inside the limits as written, and survives its link", () => {
  for (const d of all) {
    inside(d);
    assert.deepEqual(fit(d), d);
    assert.deepEqual(decodeDrill(encodeDrill(d)), d);
  }
});

test("whatever a link asks for, the drill that comes out is inside the limits", () => {
  const roll = dice(7);
  const odd = [-5, 0, 0.1, 3, 3.5, 4, 11.77, 30, 1e9, NaN, Infinity];
  const any = () => odd[Math.floor(roll() * odd.length)];
  for (let i = 0; i < 5000; i += 1) inside(fit({ ...START, pace: any(), calls: any(), sets: any(), rest: any() }));
  const raw = (v: unknown) => Buffer.from(JSON.stringify(v)).toString("base64url");
  const wild = decodeDrill(raw([1, 0, 0, "flfrzz__", 0.01, 5000, 5000, 0, "x".repeat(900), null, 7, { fl: "a\nb", constructor: "no" }]))!;
  inside(wild);
  assert.deepEqual([wild.spots, wild.name.length, wild.cue, wild.shots], [["fl", "fr"], LIMITS.name, "", { fl: "a b" }]);
  for (const bad of ["", "abc", raw([2, 0]), raw([1, 9, 0, "flfr"]), raw([1, 0, 0, "fl"]), raw([1, 0, 0, null]), raw({}), "A".repeat(5000)]) assert.equal(decodeDrill(bad), null, bad.slice(0, 20));
});

test("a drill keeps its words, its order and its hand", () => {
  const d: Drill = { ...START, order: "set", spots: ["fr", "bl", "fr"], say: "strokes", hand: "left", from: "José", shots: { fr: "drop", bl: "drive" } };
  assert.deepEqual(decodeDrill(encodeDrill(d)), d);
  assert.equal(callWords(d, "fr"), "front backhand, drop");
  assert.equal(callWords({ ...d, hand: "right" }, "fr"), "front forehand, drop");
  assert.equal(callWords({ ...d, say: "sides" }, "bl"), "back left, drive");
});

test("at random, every position gets its share and the next one can't be known", () => {
  const roll = dice(11);
  let same = 0, pairs = 0;
  for (let i = 0; i < 400; i += 1) {
    const calls = callsFor({ ...START, calls: 18 }, roll);
    const n = START.spots.map((s) => calls.filter((c) => c === s).length);
    assert.ok(Math.max(...n) - Math.min(...n) <= 2, n.join());
    for (let j = 1; j < calls.length; j += 1, pairs += 1) if (calls[j] === calls[j - 1]) same += 1;
  }
  assert.ok(same / pairs > 0.005 && same / pairs < 0.12, `${same / pairs}`);
  assert.deepEqual(callsFor({ ...START, order: "set", spots: ["fl", "br", "fr"] as SpotId[], calls: 5 }), ["fl", "br", "fr", "fl", "br"]);
});

test("like a rally: mostly the back, and a short set is never all one corner", () => {
  const d = all.find((x) => x.order === "rally")!;
  const roll = dice(5);
  const n: Record<string, number> = { f: 0, m: 0, b: 0 };
  for (let i = 0; i < 2000; i += 1) {
    const calls = callsFor(d, roll);
    assert.equal(calls.length, d.calls);
    for (const c of calls) n[c[0]] += 1;
    for (const s of d.spots) assert.ok(calls.filter((c) => c === s).length <= 3, calls.join());
  }
  const share = (k: string) => n[k] / (2000 * d.calls);
  assert.ok(share("b") > 0.45 && share("b") < 0.65 && share("f") > 0.05 && share("f") < 0.2, JSON.stringify(n));
  assert.equal(fit({ ...all.at(-1)!, order: "rally" }).order, "called", "tennis has no count of where a rally goes");
});

test("at random the beat moves, so it can't be learned, and a set takes no longer for it", () => {
  const { heard } = play(begin(START, dice(4)).run, (x) => x.phase === "rest");
  const at = heard.filter((h) => h.tone === "tick").map((h) => h.at);
  const gaps = new Set(at.slice(1).map((t, i) => (t - at[i]).toFixed(1)));
  assert.ok(gaps.size > 2, [...gaps].join());
  assert.ok(Math.abs(heard.find((h) => h.words?.startsWith("Rest."))!.at - (READY_MS / 1000 + workOf(START))) <= 0.1);
});

test("a whole session: the calls come on time, each set rests, and it ends", () => {
  for (const d of all) {
    const { r, heard } = play(begin(d, dice(1)).run, (x) => x.phase === "done");
    const calls = heard.filter((h) => h.tone === "tick");
    assert.equal(calls.length, d.calls * d.sets);
    assert.equal(madeIn(r.log), d.calls * d.sets);
    assert.equal(r.log.length, d.sets);
    for (let i = 1; i < calls.length; i += 1) {
      const gap = calls[i].at - calls[i - 1].at;
      const want = i % d.calls ? d.pace : d.pace + d.rest;
      assert.ok(Math.abs(gap - want) <= (d.order === "set" ? 0.15 : 0.6), `${d.name}: ${gap} not ${want}`);
    }
    assert.ok(Math.abs(calls[0].at - READY_MS / 1000) <= 0.1);
    assert.equal(calls.filter((c) => c.words!.endsWith("Last one.")).length, d.sets);
    assert.equal(heard.filter((h) => h.words?.startsWith("Rest.")).length, d.sets - 1);
    assert.equal(r.stopped, false);
  }
});

test("a pause holds everything, counts back in, and makes only the calls still to come", () => {
  const a = play(begin(START, dice(1)).run, (x) => x.made === 4).r;
  const p = pause(a).run;
  assert.equal(tick(p, 1000).run, p);
  const back = resume(p).run;
  assert.equal(nowAt(back), null);
  const b = play(back, (x) => x.phase === "rest");
  assert.equal(b.heard.filter((h) => h.tone === "tick").length, START.calls - 4);
  assert.deepEqual(b.r.log, [{ calls: START.calls, of: START.calls, pace: START.pace, reached: null }]);
  // Paused after the last call: there's nothing left to count back in for.
  const last = play(begin(START, dice(1)).run, (x) => x.made === START.calls).r;
  assert.equal(resume(pause(last).run).run.phase, "rest");
});

test("a phone that slept pauses, and never fires off the calls it missed", () => {
  const a = play(begin(START, dice(1)).run, (x) => x.made === 3).r;
  const { run, sounds } = tick(a, 60_000);
  assert.equal(run.paused, true);
  assert.equal(run.made, 3);
  assert.deepEqual(sounds.map((s) => s.words), ["Paused."]);
});

test("stop works at any moment and keeps what was called", () => {
  const b = begin(START, dice(1)).run;
  assert.deepEqual(stop(b).log, []);
  const work = play(b, (x) => x.made === 2).r;
  assert.equal(madeIn(stop(work).log), 2);
  assert.equal(madeIn(stop(pause(work).run).log), 2);
  const rest = play(b, (x) => x.phase === "rest").r;
  assert.equal(stop(rest).log.length, 1);
  const again = resume(pause(work).run).run;
  assert.equal(madeIn(stop(again).log), 2, "stopped while being counted back in");
  assert.equal(cutSet(pause(work).run).run.phase, "rest");
  assert.equal(tick(stop(work), 500).sounds.length, 0);
});

test("a player can ease a drill and undo that, never make it faster than it was set", () => {
  const rest = play(begin(START, dice(1)).run, (x) => x.phase === "rest").r;
  assert.equal(paceOf(easeBy(rest, -0.5)), START.pace);
  const slow = easeBy(easeBy(rest, 0.5), 0.5);
  assert.equal(paceOf(slow), START.pace + 1);
  const next = play(slow, (x) => x.set === 1 && x.phase === "rest").r;
  assert.equal(next.log[1].pace, START.pace + 1);
  const work = play(slow, (x) => x.phase === "work").r;
  assert.equal(easeBy(work, 0.5), work);
  let r = rest;
  for (let i = 0; i < 40; i += 1) r = easeBy(r, 0.5);
  assert.ok(paceOf(r) <= LIMITS.pace[1]);
});

test("what's kept reads back safely, and the messages say only what's known", () => {
  assert.deepEqual(parseKept("{nonsense"), { drill: null, done: [] });
  assert.deepEqual(parseKept('{"drill":{"sport":"golf"},"done":[{"sport":"toString","at":1,"log":[]},null,5]}'), { drill: null, done: [] });
  const one = { at: 5, name: "Six", sport: "squash" as const, sets: 3, stopped: true, felt: 2, log: [{ calls: 9, of: 9, pace: 5, reached: "all" as const }, { calls: 4, of: 9, pace: 5.5, reached: null }] };
  const kept = addDone({ drill: START, done: [] }, one);
  assert.deepEqual(parseKept(JSON.stringify(kept)), kept);
  assert.equal(addDone(kept, { ...one, felt: 1 }).done.length, 1);
  assert.equal(doneMessage(one, "U"), "Six: stopped after 13 calls, in set 2 of 3, a call every 5 to 5.5 s. Got to all of them in 1 set. It felt: hard. U");
  assert.match(drillMessage(START, "https://x.y/#drill=1"), / https:\/\/x\.y\/#drill=1$/);
});
