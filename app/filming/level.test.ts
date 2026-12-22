// Run: JITI_JSX=1 JITI_ALIAS='{"@/":"'$PWD'/"}' node --import jiti/register --test app/filming/*.test.ts
import assert from "node:assert/strict";
import { test } from "node:test";
import { turnBetween, type Grey } from "./level";

// ---- a made-up court: walls, lines and scuffs, seen by a phone that can be tipped, moved and zoomed -----------------

function rolls(seed: number) {
  let s = seed;
  return () => (s = (s * 48271) % 2147483647) / 2147483647;
}
type Scene = (x: number, y: number) => number;
function court(seed: number): Scene {
  const r = rolls(seed), marks = Array.from({ length: 90 }, () => ({ x: r() * 2.4 - 0.4, y: r() * 1.6 - 0.3, w: 0.006 + r() * 0.02, h: 0.006 + r() * 0.02, dark: 20 + r() * 90 }));
  const slope = r() * 0.5 - 0.25, floor = 0.7 + r() * 0.1;
  return (x, y) => {
    let v = y > floor ? 150 : 215;
    if (Math.abs(y - (0.3 + slope * x)) < 0.006) v = 90;
    for (const m of marks) if (Math.abs(x - m.x) < m.w && Math.abs(y - m.y) < m.h) v -= m.dark;
    return Math.max(0, v);
  };
}
let picture = 100; // so no two pictures share their speckle
/** The scene through a phone: turned clockwise by `turn`, bigger by `zoom`, moved, with a player drawn somewhere. */
function filmed(scene: Scene, { turn = 0, zoom = 1, dx = 0, dy = 0, player = 0.5, noise = 3 } = {}): Grey {
  const width = 640, height = 360, data = new Uint8Array(width * height), c = Math.cos((turn * Math.PI) / 180) / zoom, s = Math.sin((turn * Math.PI) / 180) / zoom, r = rolls((picture += 1));
  for (let j = 0; j < height; j += 1) {
    for (let i = 0; i < width; i += 1) {
      const u = (i - width / 2) / height - dx, v = (j - height / 2) / height - dy;
      const body = Math.abs(i / width - player) < 0.05 && Math.abs(j / height - 0.6) < 0.25;
      data[j * width + i] = Math.max(0, Math.min(255, (body ? 40 + ((i * 7 + j * 13) % 60) : scene(0.9 + u * c + v * s, 0.5 - u * s + v * c)) + (r() - 0.5) * noise * 2));
    }
  }
  return { width, height, data };
}
const player = (at: number) => ({ x0: at - 0.08, x1: at + 0.08, y0: 0.3, y1: 0.9 });

test("a phone tipped between two videos is found, to within a degree", () => {
  for (const [seed, move] of [[3, { turn: 6 }], [4, { turn: -8, dx: 0.05, dy: -0.04 }], [5, { turn: 3, zoom: 1.12 }], [6, { turn: -2, zoom: 0.9, dx: -0.1 }]] as const) {
    const scene = court(seed);
    const t = turnBetween(filmed(scene, { player: 0.4 }), filmed(scene, { ...move, player: 0.6 }), { first: player(0.4), second: player(0.6) });
    assert.ok(t, `seed ${seed} answered`);
    assert.ok(Math.abs(t.turn - move.turn) < 1, `seed ${seed}: ${t.turn} for ${move.turn}`);
  }
});

test("two videos tipped by the same amount are not turned against each other", () => {
  const scene = court(8), t = turnBetween(filmed(scene, { turn: 7, player: 0.35 }), filmed(scene, { turn: 7, player: 0.65 }), { first: player(0.35), second: player(0.65) });
  assert.ok(t && Math.abs(t.turn) < 0.5 && Math.abs(t.zoom - 1) < 0.02);
});

test("two different places give no answer, not a guess", () => {
  for (let k = 0; k < 6; k += 1) assert.equal(turnBetween(filmed(court(20 + k)), filmed(court(40 + k), { turn: 4 })), null);
});

test("a bare wall gives no answer", () => {
  assert.equal(turnBetween(filmed(() => 200), filmed(() => 200, { turn: 5 }), { first: player(0.5), second: player(0.5) }), null);
});
