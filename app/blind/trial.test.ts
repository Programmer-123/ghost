import assert from "node:assert/strict";
import { test } from "node:test";
import { FEWEST_PICKS, MOST_PAIRS, deal, fair, luck, readDone, scoreOf, tells, type Done, type Pick } from "./trial";
import { blindMessage, often, rowWords, verdictWords } from "./words";

const picks = (now: number, old: number, none = 0): Pick[] => [...Array<Pick>(now).fill("new"), ...Array<Pick>(old).fill("old"), ...Array<Pick>(none).fill(null)];
const done = (p: Pick[], over: Partial<Done> = {}): Done => ({ at: 1_798_000_000_000, cue: "Racket up early", picks: p, told: false, videos: ["1.2", "3.4"], ...over });

test("each swing is used once at most, and never more pairs than the shorter video has", () => {
  for (const [a, b, n] of [[11, 9, 9], [30, 40, MOST_PAIRS], [6, 6, 6], [0, 5, 0]]) {
    const all = deal(a, b);
    assert.equal(all.length, n);
    assert.equal(new Set(all.map((p) => p.old)).size, n);
    assert.equal(new Set(all.map((p) => p.new)).size, n);
    assert.ok(all.every((p) => p.old >= 0 && p.old < a && p.new >= 0 && p.new < b));
  }
});

test("the new swing stands first half the time, so where it stands says nothing", () => {
  let first = 0, turns = 0, same = 0;
  for (let i = 0; i < 2000; i += 1) {
    const all = deal(12, 12);
    first += all.filter((p) => p.first === "new").length;
    all.forEach((p, k) => { if (k) { turns += 1; if (p.first === all[k - 1].first) same += 1; } });
  }
  // Five standard errors either way: this fails by chance about once in two million runs.
  assert.ok(Math.abs(first / 24000 - 0.5) < 0.0162, `${first} of 24000`);
  assert.ok(Math.abs(same / turns - 0.5) < 0.0169, `${same} of ${turns}`);
});

test("every swing in a video is as likely to be used as any other", () => {
  const used = Array<number>(20).fill(0);
  for (let i = 0; i < 4000; i += 1) for (const p of deal(20, 12)) used[p.old] += 1;
  for (const n of used) assert.ok(Math.abs(n / 4000 - 0.6) < 0.045, `${n} of 4000`);
  assert.ok(Array.from({ length: 500 }, () => fair(3)).every((n) => n === 0 || n === 1 || n === 2));
});

test("the sums match the exact sign test", () => {
  // From the binomial by hand: 2 x (ways to get there or further) / 2^n.
  for (const [k, n, p] of [[6, 6, 2 / 64], [0, 6, 2 / 64], [8, 9, 20 / 512], [9, 10, 22 / 1024], [10, 12, 158 / 4096], [9, 12, 598 / 4096], [5, 10, 1]]) {
    assert.ok(Math.abs(luck(k, n) - p) < 1e-12, `${k} of ${n}`);
  }
});

test("a result is called only where guessing gets there less than 1 time in 20", () => {
  const least = (of: number) => Array.from({ length: of + 1 }, (_, n) => n).find((n) => n > of / 2 && scoreOf(picks(n, of - n)).means === "new");
  // The numbers the page gives under "What this proves".
  assert.deepEqual([6, 7, 8, 9, 10, 11, 12].map(least), [6, 7, 8, 8, 9, 10, 10]);
  assert.equal(least(FEWEST_PICKS - 1), undefined);
  assert.equal(scoreOf(picks(0, 8)).means, "old");
  assert.deepEqual(scoreOf(picks(7, 1, 4)), { new: 7, of: 8, skipped: 4, means: "luck" });
  assert.equal(scoreOf(picks(5, 0, 7)).means, "few");
});

test("somebody guessing is told the change shows about 1 time in 40, not more", () => {
  let called = 0;
  for (let i = 0; i < 20000; i += 1) if (scoreOf(Array.from({ length: 12 }, () => (fair(2) ? "new" : "old"))).means === "new") called += 1;
  assert.ok(called / 20000 < 0.025, `${called} of 20000`);
});

test("two videos filmed differently are pointed out", () => {
  const film = { way: -1, cut: 0, fps: 60 } as const;
  assert.deepEqual(tells(film, film), []);
  assert.deepEqual(tells(film, { ...film, way: 1 }), ["side"]);
  assert.deepEqual(tells(film, { ...film, way: 0 }), []);
  assert.deepEqual(tells(film, { ...film, cut: 0.6 }), ["cut"]);
  assert.deepEqual(tells({ ...film, cut: 0.7 }, { ...film, cut: 0.6 }), []);
  assert.deepEqual(tells(film, { ...film, fps: 240 }), ["speed"]);
  assert.deepEqual(tells({ ...film, fps: 30 }, { ...film, fps: 29.97 }), []);
});

test("the words claim no more than the picks do", () => {
  assert.equal(verdictWords(done(picks(10, 1))).title, "The change shows.");
  assert.equal(verdictWords(done(picks(10, 1))).body, "Guessing gets this far about once in 100 tries.");
  assert.equal(verdictWords(done(picks(7, 5))).title, "Not clear yet.");
  assert.equal(verdictWords(done(picks(1, 11))).title, "Their old swing was closer.");
  assert.equal(verdictWords(done(picks(12, 0), { told: true })).title, "This one wasn't blind.");
  assert.equal(often(0.0005), "less than once in 100 tries");
  assert.equal(often(0.031), "3 times in 100 tries");
  // Nothing to send unless the new swing won, blind.
  assert.match(blindMessage("Sam", done(picks(10, 1)))!, /^Hi Sam, I looked at .* I picked the new one 10 times out of 11\. "Racket up early" is showing\. Keep going\.$/);
  for (const d of [done(picks(7, 5)), done(picks(1, 11)), done(picks(12, 0), { told: true })]) assert.equal(blindMessage("Sam", d), null);
  assert.match(rowWords(done(picks(10, 1))), /10 of 11/);
  assert.doesNotMatch(rowWords(done(picks(12, 0), { told: true })), /12/);
});

test("a result read back from a file is whole, or it's dropped", () => {
  const good = done(picks(8, 2, 1));
  assert.deepEqual(readDone(JSON.parse(JSON.stringify(good))), good);
  for (const bad of [null, 7, "x", {}, { ...good, at: "now" }, { ...good, at: -1 }, { ...good, picks: [] }, { ...good, picks: ["new", "<b>"] }, { ...good, picks: "new" }]) assert.equal(readDone(bad), null);
  assert.equal(readDone({ ...good, picks: Array(500).fill("new") })!.picks.length, MOST_PAIRS);
  assert.equal(readDone({ ...good, told: undefined })!.told, true, "one that doesn't say it was blind isn't shown as blind");
  assert.deepEqual(readDone({ ...good, videos: [1, "b".repeat(99)] })!.videos, ["", "b".repeat(40)]);
  assert.equal(readDone({ ...good, cue: "x".repeat(999) })!.cue.length, 200);
});
