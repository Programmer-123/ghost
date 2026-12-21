// The film page's plain logic, on made-up sound. Run from the repo root:
//   JITI_JSX=1 JITI_ALIAS='{"@/":"'$PWD'/"}' node --import jiti/register --test app/film/*.test.ts

import assert from "node:assert/strict";
import { test } from "node:test";
import { momentsOf, shotsIn } from "./hits";
import { RISE_HZ, impactsIn, type Heard } from "./impacts";
import { fft, lineUp, lineUpWatch, onClip, onTake, sortTakes } from "./line-up";
import { joined } from "./listen";
import { dice, hearing, practice, truth, wristFile, type Noise, type Phone } from "./make-sound";
import { ENOUGH, answer, anglesAt, findingFor, lettersOf, luck, shotsOf, sportOf, takesOf, wornFor, wristOf, type Clip, type Marked, type Shot } from "./session";
import { asHeard, readWatch } from "./watch";

const hitsOf = (p: readonly Noise[]) => p.filter((_, i) => i % 3 === 0).map((n) => n.t);
const ear = (p: readonly Noise[], phone: Phone, seed: number) => impactsIn(hearing(p, phone, dice(seed)));

test("a sound is placed to within a millisecond", () => {
  const p: Noise[] = [1, 2.5, 4.123].map((t) => ({ t, loud: 0.6, ring: 0.008, hz: 3000 }));
  const { impacts } = ear(p, { from: 0, seconds: 6, metres: 0, echo: 0 }, 1);
  assert.equal(impacts.length, 3);
  impacts.forEach((x, i) => assert.ok(Math.abs(x.t - p[i].t) < 0.001, `${x.t}`));
});

test("silence and steady hiss make no sounds", () => {
  assert.equal(impactsIn(new Float32Array(48_000)).impacts.length, 0);
  assert.equal(ear([], { from: 0, seconds: 20, hiss: 0.05 }, 2).impacts.length, 0);
});

test("the fourier transform goes there and back", () => {
  const r = dice(3);
  const [re, im] = [Float64Array.from({ length: 64 }, r), Float64Array.from({ length: 64 }, r)];
  const [a, b] = [re.slice(), im.slice()];
  fft(a, b);
  fft(a, b, true);
  re.forEach((v, i) => assert.ok(Math.abs(v - a[i]) < 1e-12 && Math.abs(im[i] - b[i]) < 1e-12));
});

test("two phones started apart, at different distances, are lined up to well inside one picture", () => {
  for (const seed of [11, 12, 13, 14]) {
    const p = practice(dice(seed), 12, 6);
    const a: Phone = { from: 0, seconds: 60, metres: 2, ppm: 12 };
    const b: Phone = { from: 4.37, seconds: 50, metres: 9, gain: 0.3, hiss: 0.006, ppm: -15, echo: 0.6 };
    const got = lineUp(ear(p, a, seed), ear(p, b, seed + 100));
    const want = truth(a, b);
    assert.ok(got.sure, JSON.stringify(got));
    assert.ok(Math.abs(got.shift + got.rate * 25 - want.shift - want.rate * 25) < 0.004);
  }
});

test("clips of different balls are never put together", () => {
  for (let seed = 20; seed < 32; seed += 1) {
    const [a, b] = [practice(dice(seed), 15), practice(dice(seed + 500), 15)];
    assert.equal(lineUp(ear(a, { from: 0, seconds: 55 }, seed), ear(b, { from: 0, seconds: 55 }, seed + 1)).sure, false);
  }
});

test("any number of clips sort into takes, in any order, and a phone that only overlaps one other still joins", () => {
  const [one, two] = [practice(dice(41), 24, 3), practice(dice(42), 12, 3)];
  const heard = [
    ear(two, { from: 1, seconds: 45, metres: 4 }, 1), // the second go, phone B
    ear(one, { from: 0, seconds: 45 }, 2), // the first go, phone A, which ran out half way
    ear(one, { from: 20, seconds: 65, metres: 6 }, 3), // phone B, started late
    ear(two, { from: 0, seconds: 45 }, 4),
    ear(one, { from: 50, seconds: 35, metres: 8 }, 5), // phone C, which never overlaps phone A
  ];
  const takes = sortTakes(heard);
  assert.deepEqual(takes.map((t) => t.clips.map((c) => c.clip)), [[0, 3], [1, 2, 4]]);
  const at = (clip: number) => takes[1].clips.find((c) => c.clip === clip)!;
  assert.ok(Math.abs(onTake(at(4), 0) - onTake(at(1), 0) - 50) < 0.05);
  assert.ok(Math.abs(onClip(at(2), onTake(at(2), 7)) - 7) < 1e-9);
});

test("a clip read in stretches is the same as one read whole", () => {
  const p = practice(dice(51), 30, 2);
  const x = hearing(p, { from: 0, seconds: 100 }, dice(52));
  const cut = (from: number, to: number) => ({ heard: impactsIn(x.slice(from * 24_000, to * 24_000), from), from: from ? from + 1 : 0, to: to === 100 ? 100 : to - 1 });
  const parts: Heard = joined([cut(0, 41), cut(39, 81), cut(79, 100)], 100);
  const whole = impactsIn(x.slice());
  assert.deepEqual(parts.impacts.filter((i) => i.sharp > 12).map((i) => i.t.toFixed(3)), whole.impacts.filter((i) => i.sharp > 12).map((i) => i.t.toFixed(3)));
  assert.equal(parts.rise.length, 100 * RISE_HZ);
});

test("one stop for each shot, at the hit and not at its wall or bounce", () => {
  const p = practice(dice(61), 20);
  const heard = ear(p, { from: 0, seconds: 100 }, 62);
  const shots = shotsIn(momentsOf({ clips: [{ clip: 0, shift: 0, rate: 1, by: null }] }, [heard]), findingFor("squash"));
  const near = hitsOf(p).filter((t) => shots.some((s) => Math.abs(s.t - t) < 0.05));
  assert.equal(near.length, 20);
  assert.equal(shots.length, 20);
});

test("a watch is read in both of the ways Sensor Logger writes one", () => {
  const hits = hitsOf(practice(dice(71), 12, 6));
  const r = dice(72);
  const full = readWatch(wristFile(hits, { from: 0, seconds: 55, epoch: 1_766_000_000, turn: (i) => 600 + 50 * i }, r))!;
  assert.ok(full.turning && Math.abs(full.hz - 99.4) < 1);
  assert.equal(full.knocks.length, 12);
  full.knocks.forEach((k, i) => assert.ok(Math.abs(k.turn! - (600 + 50 * i)) < 90, `${k.turn} at ${i}`));
  const plain = readWatch(wristFile(hits, { from: 0, seconds: 55, epoch: 1_766_000_000, gyro: false }, r))!;
  assert.equal(plain.turning, false);
  assert.equal(plain.knocks.length, 12);
  assert.ok(plain.knocks.every((k) => k.turn === null && k.pull > 5 && k.pull < 15));
  assert.equal(readWatch("time,x,y,z\n1,2,3,4\n"), null);
  assert.equal(readWatch("hello"), null);
});

test("a watch lines up on the hits, not on their walls, even when every wall comes as late as the last", () => {
  const p = practice(dice(81), 16, 6).map((n, i, all) => (i % 3 === 1 ? { ...n, t: all[i - 1].t + 0.21, loud: 0.9 } : n));
  const heard = ear(p, { from: 0, seconds: 75, metres: 3 }, 82);
  const w = readWatch(wristFile(hitsOf(p), { from: -5, seconds: 80, epoch: 1_766_000_000 }, dice(83)))!;
  const got = lineUpWatch(heard, asHeard(w));
  assert.ok(got.sure, JSON.stringify(got));
  assert.ok(Math.abs(got.shift - (-5 + 3 / 343)) < 0.01, `${got.shift}`);
});

const TWO: Phone[] = [{ from: 0, seconds: 80, metres: 3 }, { from: 2, seconds: 70, metres: 7 }];
function twoPhones(seed: number, n = 16) {
  const p = practice(dice(seed), n, 6);
  const clips: Clip[] = TWO.map((phone, i) => ({ heard: ear(p, phone, seed + i), seconds: phone.seconds }));
  return { p, clips, takes: takesOf(clips) };
}

test("answers stay on their shots when another phone's clip is added or more shots are looked for", () => {
  const { clips, takes } = twoPhones(91);
  const alone = takesOf(clips.slice(1));
  const look = { finding: findingFor("squash"), added: [], worn: [] };
  let marks: Marked[] = [];
  for (const s of shotsOf({ ...look, takes: alone, clips: clips.slice(1), marks }).slice(0, 5)) marks = answer(marks, alone, s, "in");
  marks = marks.map((m) => ({ ...m, clip: 1 })); // the first phone's clip now comes before it
  const both = shotsOf({ ...look, takes, clips, marks, finding: findingFor("squash", 26) });
  assert.equal(both.filter((s) => s.mark === "in").length, 5);
  const again = answer(marks, takes, both.find((s) => s.mark)!, "out");
  assert.equal(again.length, 5);
  assert.equal(shotsOf({ ...look, takes, clips, marks: again }).filter((s) => s.mark === "out").length, 1);
  assert.equal(answer(again, takes, both.find((s) => s.mark)!, null).length, 4);
});

test("a shot added by hand is kept, and stands in for one found beside it", () => {
  const { clips, takes } = twoPhones(95);
  const look = { takes, clips, finding: findingFor("squash"), marks: [], worn: [] };
  const found = shotsOf({ ...look, added: [] });
  const shift = takes[0].clips.find((c) => c.clip === 0)!;
  const added = shotsOf({ ...look, added: [{ clip: 0, t: onClip(shift, found[3].t + 0.05) }, { clip: 0, t: onClip(shift, 0.9) }] });
  assert.equal(added.length, found.length + 1);
  assert.equal(added.filter((s) => s.byHand).length, 2);
});

test("clips with no sound, or that weren't matched, can be lined up by hand", () => {
  const { clips, takes } = twoPhones(97);
  const all = [...clips, { heard: null, seconds: 30 }];
  assert.equal(takesOf(all).length, 2);
  const placed = takesOf(all, [{ clip: 2, with: 1, shift: 5 }]);
  assert.equal(placed.length, 1);
  const [one, two] = [1, 2].map((clip) => placed[0].clips.find((c) => c.clip === clip)!);
  assert.ok(Math.abs(onTake(two, 0) - onTake(one, 5)) < 1e-9);
  assert.equal(anglesAt(placed[0], all, onTake(two, 10)).length, 3);
  assert.equal(anglesAt(placed[0], all, onTake(two, 40)).length, 2);
  assert.equal(takes.length, 1);
});

test("with a watch on, only the wearer's shots are left", () => {
  const [mine, theirs] = [practice(dice(101), 14, 6), practice(dice(102), 14, 7.1)];
  const both = [...mine, ...theirs];
  const clips: Clip[] = [{ heard: ear(both, { from: 0, seconds: 80 }, 103), seconds: 80 }];
  const takes = takesOf(clips);
  const w = readWatch(wristFile(hitsOf(mine), { from: -2, seconds: 80, epoch: 1_766_000_000 }, dice(104)))!;
  const worn = wornFor(w, takes, clips);
  assert.equal(worn.length, 1);
  const shots = shotsOf({ takes, clips, finding: findingFor("squash"), marks: [], added: [], worn });
  assert.ok(shots.length >= 13, `${shots.length}`);
  assert.ok(shots.every((s) => s.turn !== null && hitsOf(mine).some((t) => Math.abs(t - s.t) < 0.06)));
});

const shot = (mark: Shot["mark"], turn: number | null = null): Shot => ({ take: 0, t: 0, mark, byHand: false, turn, pull: null });

test("the count leaves out the ones that weren't theirs, and stops at the goal", () => {
  assert.equal(lettersOf([shot("in"), shot("not"), shot("out"), shot(null), shot("in")], 40), "ioi");
  assert.equal(lettersOf([shot("in"), shot("in"), shot("out")], 2), "ii");
});

test("In and Out are only told apart by the watch when luck rarely does it", () => {
  // The same answers scipy.stats.mannwhitneyu gives with its normal approximation.
  assert.ok(Math.abs(luck([1, 2, 3, 4, 5, 6, 7, 8], [9, 10, 11, 12, 13, 14, 15, 16]) - 0.000939) < 0.00001);
  assert.ok(Math.abs(luck([1, 3, 5, 7, 9], [2, 4, 6, 8, 10]) - 0.676103) < 0.00001);
  assert.equal(luck([5, 5, 5], [5, 5, 5]), 1);
  const slow = Array.from({ length: ENOUGH }, (_, i) => shot("in", 900 + i));
  const fast = Array.from({ length: ENOUGH }, (_, i) => shot("out", 1400 + i));
  assert.equal(wristOf([...slow, ...fast])?.differs, true);
  assert.equal(wristOf([...slow, ...fast.slice(1)])?.differs, null);
  assert.equal(wristOf(slow), null);
});

test("the sport is guessed from a shot in the coach's own words", () => {
  assert.deepEqual(["7-iron", "Pitch from 40 yards", "first serve", "backhand cross-court", "padel lob", "juggling"].map(sportOf), ["golf", "golf", "tennis", "tennis", "other", "other"]);
});
