// Offering to skip what sounds like the ones the player skipped, on made-up sound. Run from the repo root:
//   JITI_JSX=1 JITI_ALIAS='{"@/":"'$PWD'/"}' node --import jiti/register --test app/film/*.test.ts

import assert from "node:assert/strict";
import { test } from "node:test";
import { alikeTo, offer, skipped, type Sound } from "./alike";
import { impactsIn } from "./impacts";
import { dice, hearing, type Noise } from "./make-sound";
import { answer, findingFor, shotsOf, takesOf, type Clip, type Marked, type Shot } from "./session";

/** Thirty shots at this court, and a softer, duller knock from the next one between most of them. */
function session() {
  const r = dice(91);
  const hits = Array.from({ length: 30 }, (_, i) => 3 + 4.2 * i + 0.4 * r());
  const next = hits.filter((_, i) => i % 3 !== 2).map((t) => t + 1.9 + 0.3 * r());
  const p: Noise[] = [...hits.map((t) => ({ t, loud: 0.7 + 0.2 * r(), ring: 0.007, hz: 3000 })), ...next.map((t) => ({ t, loud: 0.09 + 0.03 * r(), ring: 0.004, hz: 1800 }))];
  const clips: Clip[] = [{ heard: impactsIn(hearing(p, { from: 0, seconds: 132, echo: 0.1 }, r)), seconds: 132 }];
  const takes = takesOf(clips);
  const look = (marks: readonly Marked[], reach = 26) => shotsOf({ takes, clips, finding: findingFor("squash", reach), marks, added: [], worn: [] });
  const real = (s: Shot) => hits.some((t) => Math.abs(t - s.t) < 0.05);
  return { hits, next, clips, takes, look, real };
}
/** The player going down the list from the top, `n` stops. */
const taps = (n: number, { takes, look, real }: ReturnType<typeof session>) => look([]).slice(0, n).reduce<Marked[]>((m, s) => answer(m, takes, s, real(s) ? "in" : "not"), []);

test("after a few taps the rest of the next court's knocks are offered, and none of the player's own", () => {
  const s = session();
  assert.equal(s.look([]).length, 50);
  const marks = taps(8, s);
  const offered = offer("squash", s.look(marks), s.takes, s.clips);
  assert.equal(offered.filter(s.real).length, 0);
  assert.equal(offered.length, 20 - marks.filter((m) => m.mark === "not").length);
});

test("nothing is skipped until the player says so, and the answers before it are untouched", () => {
  const s = session();
  const marks = taps(8, s);
  const before = JSON.stringify(marks);
  const offered = offer("squash", s.look(marks), s.takes, s.clips);
  assert.equal(s.look(marks).filter((x) => x.mark === null).length, 42);
  const after = skipped(marks, s.takes, offered);
  assert.equal(JSON.stringify(marks), before);
  assert.deepEqual(after.slice(0, marks.length), marks);
  assert.equal(s.look(after).length, 50);
  assert.equal(s.look(after).filter((x) => x.mark === "not").length, 20);
  assert.deepEqual(offer("squash", s.look(after), s.takes, s.clips), []);
});

test("no offer after too few taps, or in a sport it wasn't measured in", () => {
  const s = session();
  assert.deepEqual(offer("squash", s.look(taps(3, s)), s.takes, s.clips), []);
  for (const sport of ["golf", "tennis", "other"] as const) assert.deepEqual(offer(sport, s.look(taps(8, s)), s.takes, s.clips), []);
});

test("no offer when the player's own taps can't be told apart by sound", () => {
  const r = dice(92);
  const any = (n: number): Sound[] => Array.from({ length: n }, () => ({ loud: 20 + 14 * r(), sharp: 10 + 10 * r(), jump: 12 + 10 * r(), fall: 10 * r() }));
  assert.ok(alikeTo(any(6), any(6), any(40)).every((x) => !x));
});
