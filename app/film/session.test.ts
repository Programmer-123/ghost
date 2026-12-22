// From sounds and a watch to a marked list of shots, on made-up sound. Run from the repo root:
//   JITI_JSX=1 JITI_ALIAS='{"@/":"'$PWD'/"}' node --import jiti/register --test app/film/*.test.ts

import assert from "node:assert/strict";
import { test } from "node:test";
import { deflateRawSync } from "node:zlib";
import { momentsOf, shotsIn } from "./hits";
import { impactsIn } from "./impacts";
import { lineUpWatch, onClip, onTake } from "./line-up";
import { dice, hearing, practice, wristFile, type Noise, type Phone } from "./make-sound";
import type { Sport } from "../coach/words";
import { ENOUGH, NOTHING, addOne, answer, anglesAt, findingFor, guess, hitBeforeTap, keep, lettersOf, luck, markPlaying, ownOf, parseKept, recall, shotsOf, takeBack, takesOf, tooFast, without, wornFor, wristOf, type Clip, type Marked, type Said, type Shot } from "./session";
import { asHeard, openWatch, readWatch } from "./watch";
import { unzip } from "./zip";

const hitsOf = (p: readonly Noise[]) => p.filter((_, i) => i % 3 === 0).map((n) => n.t);
const ear = (p: readonly Noise[], phone: Phone, seed: number) => impactsIn(hearing(p, phone, dice(seed)));

test("one stop for each shot, at the hit and not at its wall or bounce", () => {
  const p = practice(dice(61), 20);
  const heard = ear(p, { from: 0, seconds: 100 }, 62);
  const shots = shotsIn(momentsOf({ clips: [{ clip: 0, shift: 0, rate: 1, by: null }] }, [heard]), findingFor("squash"));
  const near = hitsOf(p).filter((t) => shots.some((s) => Math.abs(s.t - t) < 0.05));
  assert.equal(near.length, 20);
  assert.equal(shots.length, 20);
});

test("a hit added twice in one place is one ball, whichever phone it was found on", () => {
  const clips: Clip[] = [{ heard: null, seconds: 60 }, { heard: null, seconds: 60 }];
  const takes = [{ clips: [{ clip: 0, shift: 0, rate: 1, by: null }, { clip: 1, shift: 5, rate: 1, by: null }] }];
  const added = [{ clip: 0, t: 12 }, { clip: 0, t: 12.05 }, { clip: 1, t: 7.02 }, { clip: 0, t: 14 }].reduce<ReturnType<typeof addOne>>((all, one) => addOne(all, takes, one), []);
  const shots = shotsOf({ takes, clips, finding: findingFor("squash"), marks: answer([], takes, { take: 0, t: 12.02 }, "in"), added, worn: [] });
  assert.deepEqual(shots.map((s) => [s.t, s.mark]), [[12.02, "in"], [14, null]]);
});

/** Somebody marking a practice while it plays: when each ball was hit and landed, and where the video is at each tap. */
function marking(clips: readonly Clip[], sport: Sport = "squash") {
  const takes = takesOf(clips);
  const look = (s: Said) => shotsOf({ takes, clips, finding: findingFor(sport), marks: s.marks, added: s.added, tapped: s.tapped, worn: [] });
  const me = { said: NOTHING as Said, clock: 0, before: null as { at: number; when: number; ball: number } | null };
  return {
    takes, look, me,
    letters: () => lettersOf(look(me.said), 400),
    tap(clip: number, at: number, mark: "in" | "out", { speed = 1, over = false, after = 3 }: { speed?: number; over?: boolean; /** By the clock, since the last tap. */ after?: number } = {}) {
      me.clock += after;
      const { said, ball } = markPlaying(me.said, takes, look(me.said), sport, { clip, at, speed, over, before: me.before && { at: me.before.at, ago: me.clock - me.before.when, ball: me.before.ball } }, mark);
      me.said = said;
      if (ball !== me.before?.ball || over) me.before = { at, when: me.clock, ball };
    },
  };
}
const quiet: Clip = { heard: null, seconds: 400 };

test("marked as it plays: what was heard isn't asked about, a ball watched again isn't counted twice, and it's all kept", () => {
  const heard = ear(practice(dice(64), 8), { from: 0, seconds: 40 }, 65);
  const { takes, look, me, tap, letters } = marking([{ heard, seconds: 40 }, { heard: null, seconds: 60 }]);
  const all = look(NOTHING);
  assert.equal(all.length, 8);
  // One was answered before the player gave up on the sound: that answer stays, and the other seven go.
  me.said = { ...NOTHING, marks: [...answer([], takes, all[0], "in"), ...answer([], takes, all[1], "not")] };
  tap(0, 30, "out");
  assert.equal(letters(), "io");
  assert.deepEqual(ownOf(me.said), [0], "only the clip they're watching");
  tap(0, 30.6, "in", { over: true }); // went back to check, and tapped a little later this time
  assert.deepEqual(look(me.said).map((s) => [s.tapped, s.mark]), [[false, "in"], [true, "in"]]);
  tap(0, 32.2, "out"); // the next ball
  assert.equal(letters(), "iio");
  // The other clip has no sound at all, and is marked the same way.
  me.before = null;
  tap(1, 5, "in");
  tap(1, 9, "out");
  assert.equal(letters(), "iioio");
  const kept = parseKept(JSON.stringify(keep([], [100, 200], me.said)));
  const back = [recall(kept, 100, 0), recall(kept, 200, 1)];
  const again: Said = { ...NOTHING, marks: back.flatMap((b) => b.marks), added: back.flatMap((b) => b.added), tapped: back.flatMap((b) => b.tapped) };
  assert.equal(lettersOf(look(again), 40), "iioio");
  assert.deepEqual(ownOf(without(me.said, takes, 0)), [0], "the second clip is the first one now");
  // Taken back one at a time, the last tap gives the clip back to what was heard.
  for (let last = look(me.said).filter((s) => s.tapped && s.take === 0).at(-1); last; last = look(me.said).filter((s) => s.tapped && s.take === 0).at(-1)) me.said = takeBack(me.said, takes, last);
  assert.deepEqual([ownOf(me.said), look(me.said).filter((s) => s.take === 0).length], [[1], 8]);
  assert.ok(hitBeforeTap(10, 2) < hitBeforeTap(10, 1) && hitBeforeTap(0.5, 1) === 0);
});

test("balls marked at the stops aren't counted again when the same clip is marked as it plays, however long they fly", () => {
  /** A ball every so often, s, with its wall and its bounce. */
  const every = (gap: number, n: number, seed: number) => { const r = dice(seed); return practice(r, n).map((x, i, all) => ({ ...x, t: x.t - all[i - (i % 3)].t + 3 + gap * Math.floor(i / 3) })); };
  const heard = ear(every(3, 11, 66), { from: 0, seconds: 40 }, 67);
  for (const speed of [1, 1.5, 2]) for (const flight of [0.7, 1.1, 2, 2.5]) for (const from of [0, 5]) {
    const m = marking([{ heard, seconds: 40 }]);
    const all = m.look(NOTHING);
    assert.equal(all.length, 11);
    m.me.said = { ...NOTHING, marks: all.slice(0, 5).flatMap((s) => answer([], m.takes, s, "in")) };
    // From the start, or from after the last one they'd marked, which they may well see land.
    all.slice(from ? 4 : 0).forEach((s) => m.tap(0, s.t + flight + 0.4 * speed, "in", { speed }));
    assert.equal(m.letters().length, 11, `${speed}x, ${flight} s in the air, from ball ${from}`);
  }
  // A golf ball is in the air for longer than that, and the next is a long way behind it.
  const range = marking([{ heard: ear(every(14, 5, 68), { from: 0, seconds: 75 }, 69), seconds: 75 }], "golf");
  const drives = range.look(NOTHING);
  assert.equal(drives.length, 5);
  range.me.said = { ...NOTHING, marks: drives.slice(0, 3).flatMap((s) => answer([], range.takes, s, "in")) };
  drives.forEach((s) => range.tap(0, s.t + 6, "out"));
  assert.equal(range.letters(), "ooooo");
});

test("a changed mind is the same ball at any speed, and the next ball is another one", () => {
  for (const speed of [1, 1.5, 2]) {
    const m = marking([quiet]);
    m.tap(0, 10, "in", { speed });
    m.tap(0, 10 + 0.6 * speed, "out", { speed, after: 0.6 });
    assert.equal(m.letters(), "o", `${speed}x, corrected`);
    m.tap(0, 10 + 2, "out", { speed, after: 2 / speed - 0.6 }); // hit 2 s after it
    assert.equal(m.letters(), "oo", `${speed}x, the next ball`);
    m.tap(0, 12 + 0.2 * speed, "out", { speed, after: 0.2 }); // the thumb bounced
    assert.equal(m.letters(), "oo");
    m.tap(0, 30, "in", { speed, after: 0.1, over: true }); // dragged on, and tapped straight away
    assert.equal(m.letters(), "ooi");
  }
});

test("pretend players who go back over some of it still get the right count", () => {
  const roll = dice(70);
  const gauss = () => Math.sqrt(-2 * Math.log(1 - roll())) * Math.cos(2 * Math.PI * roll());
  for (const speed of [1, 1.5, 2]) {
    let wrong = 0;
    for (let film = 0; film < 60; film += 1) {
      const m = marking([quiet]);
      const balls = Array.from({ length: 40 }, (_, i) => ({ lands: 5 + 4 * i + 0.6 * roll(), mark: roll() < 0.6 ? ("in" as const) : ("out" as const) }));
      const at = (b: (typeof balls)[number]) => b.lands + Math.max(0.15, 0.4 + 0.12 * gauss()) * speed;
      balls.forEach((b, i) => {
        m.tap(0, at(b), b.mark, { speed });
        if (i && roll() < 0.1) for (const x of balls.slice(Math.max(0, i - 2), i + 1)) m.tap(0, at(x), x.mark, { speed, over: true });
      });
      if (m.letters() !== balls.map((b) => b.mark[0]).join("")) wrong += 1;
    }
    assert.ok(wrong <= 1, `${wrong} of 60 films wrong at ${speed}x`);
  }
  // A ball every 2 s at double speed is too much for the thumb, and the page says so.
  const balls = [0, 2, 4, 6, 8].map((t) => ({ ...shot("in"), t, tapped: true }));
  assert.deepEqual([1, 1.5, 2].map((s) => tooFast(balls, s)), [false, false, true]);
});

test("filmed from behind, a wall much louder than the strings doesn't take their place, and a soft bounce before the hit doesn't either", () => {
  const hits = Array.from({ length: 12 }, (_, i) => 3 + 4 * i);
  const soft = (dB: number) => 10 ** (-dB / 20);
  const p = hits.flatMap((t): Noise[] => [
    { t: t - 0.22, loud: 0.8 * soft(18), ring: 0.004, hz: 2400 },
    { t, loud: 0.8 * soft(15), ring: 0.007, hz: 3000 },
    { t: t + 0.1, loud: 0.8, ring: 0.007, hz: 2600 },
  ]);
  const heard = ear(p, { from: 0, seconds: 52, echo: 0.05 }, 63);
  const shots = shotsIn(momentsOf({ clips: [{ clip: 0, shift: 0, rate: 1, by: null }] }, [heard]), findingFor("squash"));
  assert.equal(shots.length, 12);
  shots.forEach((s, i) => assert.ok(Math.abs(s.t - hits[i]) < 0.03, `${s.t} for ${hits[i]}`));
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

const shot = (mark: Shot["mark"], turn: number | null = null): Shot => ({ take: 0, t: 0, mark, byHand: false, tapped: false, turn, pull: null });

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

/** A zip as an app writes one; `wide` puts the sizes where Sensor Logger's do, in the 64-bit extra field. */
function zipped(files: Record<string, string>, wide: boolean): File {
  const parts: Buffer[] = [];
  const list: Buffer[] = [];
  let at = 0;
  for (const [name, text] of Object.entries(files)) {
    const [raw, title] = [Buffer.from(text), Buffer.from(name)];
    const body = deflateRawSync(raw);
    const extra = Buffer.alloc(wide ? 20 : 0);
    if (wide) {
      extra.writeUInt16LE(1, 0);
      extra.writeUInt16LE(16, 2);
      extra.writeBigUInt64LE(BigInt(raw.length), 4);
      extra.writeBigUInt64LE(BigInt(body.length), 12);
    }
    const [packed, size] = wide ? [0xffffffff, 0xffffffff] : [body.length, raw.length];
    const local = Buffer.alloc(30);
    local.writeUInt32LE(0x04034b50, 0);
    local.writeUInt16LE(8, 8);
    local.writeUInt32LE(packed, 18);
    local.writeUInt32LE(size, 22);
    local.writeUInt16LE(title.length, 26);
    local.writeUInt16LE(extra.length, 28);
    const entry = Buffer.alloc(46);
    entry.writeUInt32LE(0x02014b50, 0);
    entry.writeUInt16LE(8, 10);
    entry.writeUInt32LE(packed, 20);
    entry.writeUInt32LE(size, 24);
    entry.writeUInt16LE(title.length, 28);
    entry.writeUInt16LE(extra.length, 30);
    entry.writeUInt32LE(at, 42);
    parts.push(local, title, extra, body);
    list.push(entry, title, extra);
    at += 30 + title.length + extra.length + body.length;
  }
  const names = Buffer.concat(list);
  const end = Buffer.alloc(22);
  end.writeUInt32LE(0x06054b50, 0);
  end.writeUInt16LE(Object.keys(files).length, 10);
  end.writeUInt32LE(names.length, 12);
  end.writeUInt32LE(at, 16);
  return new File([Buffer.concat([...parts, names, end])], "session.zip");
}

test("the watch app's zip opens, written with short sizes or long ones", async () => {
  const csv = wristFile([5, 9, 14], { from: 0, seconds: 20, epoch: 1_766_000_000 }, dice(111));
  for (const wide of [false, true]) {
    const file = zipped({ "2026-12-11/Metadata.csv": "version\n1\n", "2026-12-11/WristMotion.csv": csv, "__MACOSX/._WristMotion.csv": "x" }, wide);
    assert.deepEqual((await unzip(file, () => true)).map((f) => f.name), ["Metadata.csv", "WristMotion.csv"]);
    const w = await openWatch(file);
    assert.equal(w?.knocks.length, 3);
    assert.equal(w?.turning, true);
  }
  assert.equal(await openWatch(new File(["not a zip"], "a.zip")), null);
  assert.equal(await openWatch(zipped({ "Metadata.csv": "a\n1\n" }, true)), null);
});

test("taking a clip away keeps its answers on another phone that saw the same balls", () => {
  const { clips, takes } = twoPhones(121);
  const look = { finding: findingFor("squash"), worn: [] };
  let marks: Marked[] = [];
  for (const s of shotsOf({ ...look, takes, clips, marks, added: [] }).slice(2, 7)) marks = answer(marks, takes, s, "out");
  assert.ok(marks.every((m) => m.clip === 0));
  const said = without({ ...NOTHING, marks, added: [{ clip: 0, t: 1.5 }] }, takes, 0);
  const left = clips.slice(1);
  const shots = shotsOf({ ...look, takes: takesOf(left), clips: left, marks: said.marks, added: said.added });
  assert.equal(shots.filter((s) => s.mark === "out").length, 5);
  assert.equal(shots.filter((s) => s.byHand).length, 0); // that ball was before the other phone started
  assert.equal(without({ ...NOTHING, marks }, takes, 1).marks.length, 5);
});

test("the same clips chosen again bring their answers back", () => {
  const said = { ...NOTHING, marks: [{ clip: 1, t: 3.25, mark: "in" as const }, { clip: 0, t: 1, mark: "not" as const }], added: [{ clip: 1, t: 9 }] };
  const kept = parseKept(JSON.stringify(keep([], [100, 200, 300], said)));
  assert.equal(kept.length, 2);
  assert.deepEqual(recall(kept, 200, 5), { marks: [{ clip: 5, t: 3.25, mark: "in" }], added: [{ clip: 5, t: 9 }], tapped: [] });
  assert.deepEqual(recall(kept, 999, 0), { marks: [], added: [], tapped: [] });
  assert.deepEqual(parseKept('[{"size":1,"marks":[[1,"maybe"]],"added":["x"]},7]'), [{ size: 1, marks: [], added: [] }]);
  assert.deepEqual(parseKept("{"), []);
});

test("two clips to be matched by hand start at the same ball when the sound has any idea", () => {
  const { p, clips } = twoPhones(131);
  const g = guess(clips[0], clips[1]);
  assert.ok(Math.abs(g.a - g.b - 2) < 0.05, JSON.stringify(g));
  assert.ok(p.some((n) => Math.abs(n.t - g.a) < 0.05));
  assert.deepEqual(guess({ heard: null, seconds: 9 }, clips[1]).a, 0);
});

test("a clap is heard and felt, but it isn't a shot", () => {
  const p = practice(dice(141), 10, 6);
  const hits = hitsOf(p);
  const clips: Clip[] = [{ heard: ear([{ t: 1, loud: 0.9, ring: 0.01, hz: 2500 }, ...p], { from: 0, seconds: 60 }, 142), seconds: 60 }];
  const takes = takesOf(clips);
  const w = readWatch(wristFile(hits, { from: 0, seconds: 60, epoch: 1_766_000_000 }, dice(143)))!;
  w.knocks.unshift({ at: w.from + 1000, turn: 40, pull: 2.4 });
  const shots = shotsOf({ takes, clips, finding: findingFor("squash"), marks: [], added: [], worn: wornFor(w, takes, clips) });
  assert.ok(shots.length >= 9 && shots[0].t > 2, `${shots[0].t}`);
});
