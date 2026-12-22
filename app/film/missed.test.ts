// What the page says it heard, and when it asks if there were more, on made-up sound. Run from the repo root:
//   JITI_JSX=1 JITI_ALIAS='{"@/":"'$PWD'/"}' node --import jiti/register --test app/film/*.test.ts

import assert from "node:assert/strict";
import { test } from "node:test";
import { REACH } from "./hits";
import { impactsIn } from "./impacts";
import { dice, hearing, type Noise } from "./make-sound";
import { foundWords, harder, heardWords, maybeMissed, parseEars, reachFor, remember, wasAsked } from "./missed";
import { answer, findingFor, shotsOf, takesOf, type Clip, type Shot } from "./session";

const shot = (p: Partial<Shot> = {}): Shot => ({ take: 0, t: 1, mark: null, byHand: false, tapped: false, turn: null, pull: null, ...p });
const loud = Array.from({ length: 9 }, (_, i) => 2 + 4 * i);
const quiet = [8, 16.1];
const noise = (t: number, dB: number): Noise => ({ t, loud: 0.8 * 10 ** (-dB / 20), ring: 0.007, hz: 3000 });
const clipOf = (noises: Noise[]): Clip => ({ heard: impactsIn(hearing(noises.sort((a, b) => a.t - b.t), { from: 0, seconds: 40 }, dice(5))), seconds: 40 });
const lookAt = (clip: Clip) => ({ takes: takesOf([clip]), clips: [clip], marks: [], added: [], worn: [] });

test("it says hits were heard or felt, never that balls were found", () => {
  assert.equal(foundWords([], false), "No hits heard");
  assert.equal(foundWords([shot()], false), "1 hit heard");
  assert.equal(foundWords([shot(), shot({ t: 3 })], true), "2 hits felt");
  assert.equal(foundWords([shot(), shot({ t: 3 })], false, true), "2 marked by you");
  assert.equal(foundWords([shot(), shot({ t: 3 }), shot({ t: 5, byHand: true })], false), "2 hits heard, 1 added");
  assert.equal(heardWords({ heard: 9, not: 0 }), "heard 9 hits.");
  assert.equal(heardWords({ heard: 9, not: 2 }), "heard 9 hits, and 2 weren't yours.");
  assert.equal(heardWords({ heard: 9, not: 1 }), "heard 9 hits, and 1 wasn't yours.");
  assert.equal(heardWords({ heard: 9, not: 9 }), "heard 9 hits, and none were yours.");
  assert.equal(heardWords({ heard: 1, not: 1 }), "heard 1 hit, and it wasn't yours.");
});

test("it asks for more only about hits found by sound, and until it has an answer", () => {
  const clip = clipOf(loud.map((t) => noise(t, 0)));
  const film = { ...lookAt(clip), shots: [shot({ mark: "in" }), shot({ t: 5, mark: "not" })], felt: new Set<number>(), own: [] as number[] };
  const never = () => false;
  assert.deepEqual(maybeMissed(film, never), { heard: 2, not: 1 });
  assert.equal(maybeMissed(film, (c) => c === 0), null);
  assert.equal(maybeMissed({ ...film, felt: new Set([0]) }, never), null);
  assert.deepEqual(maybeMissed({ ...film, shots: [...film.shots, shot({ t: 9, byHand: true })] }, never), { heard: 2, not: 1 }, "one they had to add says there were quiet ones");
  assert.equal(maybeMissed({ ...film, own: [0] }, never), null, "marked as it played, so nothing was left to the sound");
  assert.equal(maybeMissed({ ...film, shots: [] }, never), null);
  const mute: Clip = { heard: null, seconds: 20 };
  assert.equal(maybeMissed({ takes: takesOf([mute]), clips: [mute], shots: [shot({ byHand: true })], felt: new Set(), own: [] }, never), null);
  // The same balls from a second phone aren't asked about again, and a clip of others is.
  const takes = [{ clips: [{ clip: 0, shift: 0, rate: 1, by: null }, { clip: 1, shift: 0, rate: 1, by: null }] }];
  assert.equal(maybeMissed({ ...film, takes, clips: [clip, clip] }, (c) => c === 0), null);
  const two = [{ clips: [{ clip: 0, shift: 0, rate: 1, by: null }] }, { clips: [{ clip: 1, shift: 0, rate: 1, by: null }] }];
  assert.deepEqual(maybeMissed({ ...film, takes: two, clips: [clip, clip], shots: [shot(), shot({ take: 1 })] }, (c) => c === 0), { heard: 2, not: 0 });
});

test("listening harder goes as far as the first quiet hits, keeps every answer, and says when there is nothing more", () => {
  const clip = clipOf([...loud.map((t) => noise(t, 0)), ...quiet.map((t) => noise(t, 16))]);
  const look = lookAt(clip);
  const before = shotsOf({ ...look, finding: findingFor("squash", REACH.usual) });
  assert.equal(before.length, 9);
  const marks = before.reduce((all, s) => answer(all, look.takes, s, "in"), [] as ReturnType<typeof answer>);
  const next = harder({ ...look, marks }, "squash", REACH.usual);
  assert.ok(next && next.more === 2 && next.reach > REACH.usual + REACH.step - 1, JSON.stringify(next));
  assert.ok(Math.abs(next.first.t - quiet[0]) < 0.05);
  const after = shotsOf({ ...look, marks, finding: findingFor("squash", next.reach) });
  assert.equal(after.filter((s) => s.mark === "in").length, 9);
  assert.deepEqual(after.flatMap((s, i) => (s.mark ? [] : [i])).length, 2);
  assert.equal(harder(lookAt(clipOf(loud.map((t) => noise(t, 0)))), "squash", REACH.usual), null);
  assert.equal(harder(lookAt({ heard: null, seconds: 20 }), "squash", REACH.usual), null);
});

test("how hard a clip was listened to, and that it was asked about, come back with it", () => {
  let ears = remember([], [100, 200], { reach: 14, asked: false });
  assert.equal(wasAsked(ears, 100), false);
  ears = remember(ears, [100], { reach: 18, asked: true });
  ears = remember(ears, [100], { reach: 10, asked: false });
  ears = parseEars(JSON.stringify(ears));
  assert.deepEqual([wasAsked(ears, 100), wasAsked(ears, 200), wasAsked(ears, 300)], [true, false, false]);
  assert.equal(reachFor(ears, [200], null), 14);
  assert.equal(reachFor(ears, [300], null), REACH.usual);
  assert.equal(reachFor(ears, [200, 300], null), 14);
  assert.equal(reachFor(remember([], [5], { reach: REACH.least, asked: false }), [5], null), REACH.least);
  assert.equal(reachFor(ears, [300], REACH.least), REACH.least);
  assert.equal(reachFor(ears, [200], 22), 22);
  assert.deepEqual(parseEars("{"), []);
  assert.deepEqual(parseEars('[{"size":1},{"size":2,"reach":999,"asked":"yes"},null]'), [{ size: 2, reach: REACH.most, asked: false }]);
  assert.equal(remember([], Array.from({ length: 40 }, (_, i) => i), { reach: 10, asked: true }).length, 24);
});
