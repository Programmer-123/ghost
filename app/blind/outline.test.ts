import assert from "node:assert/strict";
import { test } from "node:test";
import { edges, grid, pathOf, soften, tidy, type Grid, type Ring } from "./outline";

const drawn = (w: number, h: number, on: (x: number, y: number) => number): Grid => { const g = grid(w, h); for (let y = 0; y < h; y += 1) for (let x = 0; x < w; x += 1) g.v[y * w + x] = on(x, y); return g; };
/** The size of what a line goes round, in cells: positive one way round and negative the other. */
const area = (r: Ring) => { let s = 0; for (let i = 0; i < r.length; i += 2) { const j = (i + 2) % r.length; s += r[i] * r[j + 1] - r[j] * r[i + 1]; } return s / 200; };
const total = (g: Grid) => edges(g).reduce((s, r) => s + area(r), 0);

test("a round shape comes out as one round line of the right size", () => {
  const disc = drawn(60, 60, (x, y) => Math.max(0, Math.min(1, 20.5 - Math.hypot(x - 30, y - 30))));
  const [ring, ...more] = edges(disc);
  assert.equal(more.length, 0);
  assert.ok(Math.abs(Math.abs(area(ring)) - Math.PI * 400) < 15, `${area(ring)}`);
  assert.ok(ring.length / 2 < 40, `${ring.length / 2} corners`);
  for (let i = 0; i < ring.length; i += 2) assert.ok(Math.abs(Math.hypot(ring[i] / 10 - 30, ring[i + 1] / 10 - 30) - 20) < 0.4);
});

test("a hole goes the other way round, so what's filled is what was there", () => {
  const ring = drawn(40, 40, (x, y) => (Math.hypot(x - 20, y - 20) < 15 && Math.hypot(x - 20, y - 20) > 6 ? 1 : 0));
  const lines = edges(ring);
  assert.equal(lines.length, 2);
  assert.ok(area(lines[0]) * area(lines[1]) < 0);
  assert.ok(Math.abs(Math.abs(total(ring)) - Math.PI * (225 - 36)) < 40);
});

test("a shape that runs off the side still closes, and corners that touch don't tangle", () => {
  assert.equal(edges(drawn(10, 10, (x) => (x < 4 ? 1 : 0))).length, 1);
  assert.ok(Math.abs(Math.abs(total(drawn(10, 10, (x) => (x < 4 ? 1 : 0)))) - 40) < 1.5);
  const chess = drawn(12, 12, (x, y) => ((x >> 1) + (y >> 1)) % 2);
  for (const r of edges(chess)) assert.ok(area(r) !== 0);
  // Any noise at all: every line closes, and together they hold about as much as the cells do.
  let seed = 7;
  const noise = drawn(50, 50, () => ((seed = (seed * 48271) % 2147483647) / 2147483647 < 0.5 ? 1 : 0));
  assert.ok(Math.abs(Math.abs(total(noise)) - noise.v.reduce((s, v) => s + v, 0)) < 260);
  assert.deepEqual(edges(grid(8, 8)), []);
});

test("specks go and pinholes fill, while a gap between arm and body stays", () => {
  const g = drawn(60, 60, (x, y) => {
    if (x === 5 && y < 9) return 1; // a speck
    if (x < 20 || x > 50 || y < 10 || y > 50) return 0;
    if (x > 30 && x < 40 && y > 20 && y < 30) return 0; // the gap: 81 cells
    return x === 45 && y === 45 ? 0 : 1; // a pinhole
  });
  const out = tidy(g, 45, 30);
  assert.equal(out.v[3 * 60 + 5], 0);
  assert.equal(out.v[45 * 60 + 45], 1);
  assert.equal(out.v[25 * 60 + 35], 0);
  assert.equal(edges(out).length, 2);
  assert.equal(g.v[3 * 60 + 5], 1, "the grid it was given is left alone");
});

test("softening moves no edge that's straight, and the path is one a browser draws", () => {
  const half = drawn(20, 20, (x) => (x < 10 ? 1 : 0)), [ring] = edges(soften(half));
  const right = Math.max(...ring.filter((_, i) => i % 2 === 0));
  assert.ok(Math.abs(right / 10 - 9.5) < 0.11, `${right}`);
  assert.match(pathOf([[0, 0, 100, 5, 100, 100]]), /^M0 0L10 0\.5L10 10Z$/);
  assert.equal(pathOf([]), "");
});
