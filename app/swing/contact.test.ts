// node --import jiti/register --test app/swing/*.test.ts
//
// Made-up bodies and made-up sounds. The rules themselves were set and checked on aryan's own footage (README, "The
// moment of the hit"). The cases with somebody else's hit, a feeder or two quick hits are only checked here: there is
// no footage of them yet.
import assert from "node:assert/strict";
import { test } from "node:test";
import { LOOK, SOUND_MS_PER_M, burstEnd, contacts, handSays, lookAt, refusedWords, seenAt, settle, settleMark, soundsRound, wallsAlone, type Film, type NoContact, type Sound } from "./contact";
import { LM, type Pose, type Spot } from "./measure";

const TORSO = 0.25;
/** Milliseconds a hit's sound takes to reach the phone in these clips: 5 m. */
const LATE = 5 * SOUND_MS_PER_M;

type Made = {
  /** When the ball is hit, ms. */
  hits?: number[];
  /** Torso lengths a second: the hand coming through, and at any other time. */
  through?: number;
  idle?: number;
  /** Torso lengths a second the whole body moves across the picture. */
  running?: number;
  fps?: number;
  /** Pictures where the tracker puts the hand somewhere else entirely, by number. */
  jumps?: number[];
  /** Nobody in the picture from this moment on. */
  gone?: number;
  /** Somebody else in the picture as well between these two moments. */
  others?: [number, number];
};

/** A right-hander whose hand is fast for 200 ms up to each hit, then slows down. Counts the pictures it's asked for. */
function filmed({ hits = [], through = 11, idle = 1, running = 0, fps = 60, jumps = [], gone = Infinity, others = [0, 0] }: Made): Film & { read: Set<number> } {
  const frame = 1000 / fps, read = new Set<number>();
  const gone_ = (t: number) => (idle * t + hits.reduce((sum, h) => sum + (through - idle) * Math.max(0, Math.min(200, t - (h - 200))), 0)) / 1000;
  return {
    hand: "right", aspect: 1, fps, read,
    poseAt: async (ms) => {
      const k = Math.floor(ms / frame);
      read.add(k);
      // The camera takes a picture at the start of its time on screen; the page dates it by the middle.
      const taken = k * frame, x = 0.5 + (running * TORSO * taken) / 1000;
      if (taken >= gone) return null;
      if (taken >= others[0] && taken < others[1]) return "others";
      const p: Spot[] = Array.from({ length: 33 }, () => ({ x, y: 0.5, v: 0.9 }));
      for (const i of [LM.lShoulder, LM.rShoulder]) p[i] = { x, y: 0.3, v: 0.9 };
      for (const i of [LM.lHip, LM.rHip]) p[i] = { x, y: 0.3 + TORSO, v: 0.9 };
      p[LM.rWrist] = jumps.includes(k) ? { x: x - 2, y: 0.9, v: 0.9 } : { x: x + gone_(taken) * TORSO, y: 0.5, v: 0.5 };
      return { t: (k + 0.5) * frame, p };
    },
  };
}
const posesOf = async (film: Film, t: number) => (await Promise.all(lookAt(t).map(film.poseAt))).filter((p): p is Pose => !!p && p !== "others");

const sound = (t: number, loud: number): Sound => ({ t, loud, sharp: 15 });
/** Strings heard at the phone, and the wall `after` ms later. */
const drive = (hit: number, strings = 24, wall = 37, after = 100): Sound[] => [sound(hit + LATE, strings), sound(hit + LATE + after, wall)];
const near = (a: number, b: number, within: number) => assert.ok(Math.abs(a - b) <= within, `${a} is not within ${within} of ${b}`);

test("the hand's burst ends at the hit", async () => {
  const film = filmed({ hits: [2000] }), end = burstEnd(await posesOf(film, 2000), "right", 1)!;
  near(end.t, 2000, 25);
  near(end.speed, 11, 1.5);
});

test("strings much quieter than the wall are still the hit, whichever of the two was picked", async () => {
  const film = filmed({ hits: [2000] });
  for (const quieter of [5, 13, 19, 30]) {
    const all = drive(2000, 37 - quieter);
    for (const heard of [all[0].t, all[1].t]) assert.deepEqual(await settle(all, heard, film), { heard, t: all[0].t });
  }
});

test("a wall from near or far, and strings louder than the wall", async () => {
  const film = filmed({ hits: [2000] });
  for (const after of [60, 90, 130, 180, 240]) for (const wall of [20, 37]) {
    const all = drive(2000, 26, wall, after);
    assert.deepEqual(await settle(all, all[1].t, film), { heard: all[1].t, t: all[0].t }, `${after} ms, ${wall} dB`);
  }
});

test("a wall whose strings weren't heard is refused, not measured late", async () => {
  const [, wall] = drive(2000);
  assert.deepEqual(await settle([wall], wall.t, filmed({ hits: [2000] })), { heard: wall.t, why: "unheard" });
});

test("a sound while the hand is still is nobody's hit: another court, an opponent, a feeder, a dropped ball", async () => {
  const all = drive(5000), film = filmed({ hits: [2000] });
  assert.deepEqual(await settle(all, all[1].t, film), { heard: all[1].t, why: "still" });
  // Running to the ball moves the hand across the picture, but not against the body.
  assert.deepEqual(await settle(all, all[1].t, filmed({ running: 8 })), { heard: all[1].t, why: "still" });
});

test("the ball bouncing before the swing isn't the hit, and doesn't get the hit refused", async () => {
  const film = filmed({ hits: [2000] });
  for (const before of [380, 280, 180]) {
    const all = [sound(2000 + LATE - before, 20), ...drive(2000)];
    for (const { t: heard } of all) assert.deepEqual(await settle(all, heard, film), { heard, t: all[1].t }, `${before} ms before`);
  }
});

test("two hits close together are two hits, and one picked twice is one", async () => {
  const all = [...drive(2000), ...drive(2900)], film = filmed({ hits: [2000, 2900] });
  const both = await contacts(all, [all[1].t, all[3].t], film);
  assert.deepEqual(both, { hits: [seenAt(all[0].t, 60), seenAt(all[2].t, 60)], refused: [] });
  const same = await contacts(all, [all[0].t, all[1].t], film);
  assert.deepEqual(same, { hits: [seenAt(all[0].t, 60)], refused: [{ heard: all[1].t, why: "twice" }] });
});

test("the tracker jumping for one picture isn't a swing, and doesn't hide one", async () => {
  const jumps = [Math.floor(1950 / (1000 / 60))], all = drive(2000);
  assert.deepEqual(await settle(all, all[0].t, filmed({ jumps })), { heard: all[0].t, why: "still" });
  assert.deepEqual(await settle(all, all[0].t, filmed({ hits: [2000], jumps })), { heard: all[0].t, t: all[0].t });
});

test("nobody in the picture is said, not guessed", async () => {
  const all = drive(2000);
  assert.deepEqual(await settle(all, all[0].t, filmed({ hits: [2000], gone: 0 })), { heard: all[0].t, why: "unseen" });
});

test("a clip of only 15 pictures a second is settled too, and nobody in it is still said", async () => {
  for (let hit = 2000; hit < 2067; hit += 7) {
    const all = drive(hit);
    for (const heard of [all[0].t, all[1].t]) assert.deepEqual(await settle(all, heard, filmed({ hits: [hit], fps: 15 })), { heard, t: all[0].t }, `${hit}`);
    assert.deepEqual(await settle(all, all[0].t, filmed({ fps: 15 })), { heard: all[0].t, why: "still" });
    assert.deepEqual(await settle(all, all[0].t, filmed({ hits: [hit], fps: 15, gone: 0 })), { heard: all[0].t, why: "unseen" });
  }
});

test("two noises too close to be strings and a wall are one hit: the clearer one", () => {
  const close = (loud: number, sharp: number) => soundsRound([{ t: 1000, loud: 20, sharp: 15 }, { t: 1030, loud, sharp }], 1000).map((s) => s.t);
  assert.deepEqual(close(30, 20), [1030]);
  assert.deepEqual(close(30, 10), [1000]); // louder but duller
  assert.deepEqual(close(10, 20), [1000]);
  assert.deepEqual(soundsRound([sound(500, 20), sound(1000, 20), sound(1450, 20)], 1000).map((s) => s.t), [1000]);
});

test("a lone sound as loud as this clip's walls isn't trusted, unless its walls and strings are much the same", () => {
  const three = [...drive(2000), ...drive(4000), ...drive(6000)], lone = sound(8000, 36), quiet = sound(8000, 25);
  const hits = [2000, 4000, 6000].map((t) => t + LATE);
  assert.deepEqual(wallsAlone([...three, lone], [...hits, 8000]), [8000]);
  assert.deepEqual(wallsAlone([...three, quiet], [...hits, 8000]), []);
  assert.deepEqual(wallsAlone([...three.slice(0, 4), lone], [...hits.slice(0, 2), 8000]), []); // two aren't enough to go by
  const alike = [2000, 4000, 6000].flatMap((t) => drive(t, 26, 28));
  assert.deepEqual(wallsAlone([...alike, sound(8000, 28)], [...hits, 8000]), []);
});

test("a refused hit is made up for by another, and both lists come back in time order", async () => {
  const at = [2000, 4000, 6000, 8000, 10000], all = at.flatMap((t) => drive(t)), heard = at.map((t) => t + LATE);
  // Nobody swung at 6000, which is one of the three tried first.
  const film = filmed({ hits: [2000, 4000, 8000, 10000] }), got = await contacts(all, heard, film, 3);
  assert.deepEqual(got.refused, [{ heard: heard[2], why: "still" }]);
  assert.deepEqual(got.hits, [heard[0], heard[1], heard[4]].map((t) => seenAt(t, 60)));
  const none = await contacts(all, heard, filmed({}));
  assert.equal(none.hits.length, 0);
  assert.equal(none.refused.length, 5);
});

test("the few hits asked for are real ones, spread through the clip", async () => {
  // Twenty sounds, and every third one a clap: among them 7, 13 and 19, the first, second and last picked by spread.
  const at = Array.from({ length: 20 }, (_, i) => 2000 + i * 3000), real = at.filter((_, i) => i % 3 !== 1);
  const all = at.flatMap((t) => drive(t)), film = filmed({ hits: real }), tries: [number, number][] = [];
  const { hits, refused } = await contacts(all, at.map((t) => t + LATE), film, 4, (nth, of) => tries.push([nth, of]));
  assert.equal(hits.length, 4);
  for (const h of hits) assert.ok(real.some((t) => Math.abs(seenAt(t + LATE, 60) - h) < 1));
  for (const [i, want] of [0, 1 / 3, 2 / 3, 1].entries()) near(hits[i], at[0] + want * (at[19] - at[0]), 6500);
  assert.equal(tries.length, 4 + refused.length);
  assert.ok(tries.every(([nth, of], i) => nth === i + 1 && of >= nth && of <= 20));
});

test("somebody else in the picture isn't a refused sound: the swing goes on to alone.ts, after one look", async () => {
  const at = [2000, 5000, 8000], all = at.flatMap((t) => drive(t)), heard = at.map((t) => t + LATE);
  // The tracker is following whoever isn't swinging at 5000. That says nothing about whose hit it was.
  const film = filmed({ hits: [2000, 8000], others: [4000, 6000] }), got = await contacts(all, heard, film);
  assert.deepEqual(got, { hits: heard.map((t) => seenAt(t, 60)), refused: [] });
  assert.equal([...film.read].filter((k) => k > 3000 * 0.06 && k < 7000 * 0.06).length, 1);
});

test("a browser stuck on one picture isn't a hand that didn't move: the swing goes on to alone.ts", async () => {
  const film = filmed({}), stuck: Film = { ...film, poseAt: async (ms) => { const p = await film.poseAt(ms); return p && p !== "others" ? { ...p, look: 7 } : p; } };
  const all = drive(2000), heard = all[0].t;
  assert.deepEqual(await settle(all, heard, stuck), { heard, t: heard, unsettled: true });
  assert.deepEqual(await settle(all, heard, film), { heard, why: "still" });
});

test("with no sounds to go by, the coach's marks are settled instead and kept where they were put", async () => {
  const film = filmed({ hits: [2000] });
  assert.deepEqual(await contacts([], [1990], film), { hits: [1990], refused: [] });
  assert.deepEqual(await contacts([], [2200], film), { hits: [], refused: [{ heard: 2200, why: "mark" }] });
  assert.deepEqual(await contacts([], [], film), { hits: [], refused: [] });
});

test("the coach is told what was left out in one line, and nothing when nothing was", () => {
  const said = (...whys: NoContact[]) => refusedWords(whys.map((why, i) => ({ heard: i, why })));
  assert.equal(said(), null);
  assert.equal(said("twice"), null);
  assert.equal(said("still"), "1 sound wasn't this player's hit and was left out.");
  assert.equal(said("still", "still", "still", "twice"), "3 sounds weren't this player's hit and were left out.");
  assert.equal(said("unheard", "unheard"), "2 sounds couldn't be told from the ball hitting the wall and were left out.");
  assert.equal(said("still", "unseen", "still"), "3 sounds were left out: 2 weren't this player's hit, 1 came with the player out of the picture.");
});

test("the pictures looked at are ones the tracker reads round the hit anyway", async () => {
  for (const fps of [30, 60, 240]) {
    const film = filmed({ hits: [2000], fps }), all = drive(2000), { hits } = await contacts(all, [all[0].t], film);
    const frame = 1000 / fps, tracker = new Set<number>(); // as tracker.ts lays them out
    for (let t = hits[0] - 1000; t <= hits[0] + 100; t += Math.max(frame, 1000 / 30)) tracker.add(Math.floor(t / frame));
    // The two grids are worked out from opposite ends, so rounding can put one a picture off.
    const extra = [...film.read].filter((k) => ![-1, 0, 1].some((d) => tracker.has(k + d)));
    assert.deepEqual(extra, [], `${fps} a second`);
    assert.ok(film.read.size <= lookAt(0).length);
  }
  near(lookAt(1000)[0], 1000 - LOOK.before, 0.01);
  near(lookAt(1000).at(-1)!, 1000 + LOOK.after, 0.01);
});

test("eight pictures settle a plain hit, and one that isn't plain gets all of them", async () => {
  const read = async (all: Sound[], heard: number, film: ReturnType<typeof filmed>) => (await settle(all, heard, film), film.read.size);
  const all = drive(2000);
  assert.equal(await read(all, all[0].t, filmed({ hits: [2000] })), 8);
  assert.equal(await read(all, all[0].t, filmed({ hits: [2000], through: 6 })), 14); // only just a swing
  assert.equal(await read([all[1]], all[1].t, filmed({ hits: [2000] })), 14); // only the wall was heard
  assert.equal(await read([all[0]], all[0].t, filmed({ hits: [2000], gone: 0 })), 8); // nobody there at all
});

test("the sound's trip from the player is taken off, and the half picture put back", () => {
  near(seenAt(1000, 60), 1000 - 14.6 + 8.3, 0.1);
  near(seenAt(1000, 240), 1000 - 14.6 + 2.1, 0.1);
  near(seenAt(1000, 30), 1000 - 14.6 + 16.7, 0.1);
  // The same hit filmed from 3 m and from 8 m is heard 14.6 ms apart: under one picture at 60 a second.
  near(seenAt(1000, 60, 3) - seenAt(1000, 60, 8), 14.6, 0.1);
  // The picture the page then picks is one the camera took within half a picture of the hit.
  for (const fps of [30, 60, 120, 240]) for (let hit = 2000; hit < 2040; hit += 1) {
    const frame = 1000 / fps, taken = Math.floor(seenAt(hit + LATE, fps) / frame) * frame;
    near(taken, hit, frame / 2 + 0.01);
  }
});

test("a mark made by hand is kept beside the hit and sent back when the swing is somewhere else", async () => {
  const film = filmed({ hits: [2000] });
  for (const mark of [1960, 2000, 2030]) assert.deepEqual(await settleMark(mark, film), { heard: mark, t: mark });
  for (const mark of [1800, 2150, 2200]) assert.deepEqual(await settleMark(mark, film), { heard: mark, why: "mark" });
  assert.deepEqual(await settleMark(2000, filmed({ gone: 0 })), { heard: 2000, why: "unseen" });
  assert.deepEqual(await settleMark(2000, filmed({ others: [0, 9000] })), { heard: 2000, t: 2000, unsettled: true });
});

test("a slowed-down video: the sound is refused, and the coach's own mark is kept", async () => {
  // Eight times slower than life: the hand never gets near a swing's speed.
  const slow = filmed({ hits: [2000], through: 1.4, idle: 0.2 }), all = drive(2000);
  assert.deepEqual(await settle(all, all[0].t, slow), { heard: all[0].t, why: "still" });
  assert.deepEqual(await settleMark(2000, slow), { heard: 2000, t: 2000 });
});

test("what the hand says changes with what the sounds already say", async () => {
  // The burst ends 65 ms before this sound: fine for strings with a wall after them, too early for a sound on its own.
  const poses = await posesOf(filmed({ hits: [1935] }), 2000);
  assert.equal(handSays(poses, 2000, "right", 1, 80), "racket");
  assert.equal(handSays(poses, 2000, "right", 1), "after");
});
