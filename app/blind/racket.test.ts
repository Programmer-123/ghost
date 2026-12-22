import assert from "node:assert/strict";
import { test } from "node:test";
import { REACH, courtFrom, racketIn, type Look } from "./racket";

// A made-up court, 200 by 150: a grey wall over a brown floor, a player 30 wide and 100 tall, and a racket.
const W = 200, H = 150, TORSO = 40;
type Extra = (set: (x: number, y: number, c: [number, number, number]) => void) => void;
let seed = 11;
const noise = () => ((seed = (seed * 48271) % 2147483647) % 13) - 6;
function picture(px: number, extra?: Extra, shift = 0): Look {
  const rgb = new Uint8Array(W * H * 3), player = new Uint8Array(W * H);
  const set = (x: number, y: number, c: readonly number[]) => { if (x >= 0 && y >= 0 && x < W && y < H) c.forEach((n, i) => (rgb[(y * W + x) * 3 + i] = Math.max(0, Math.min(255, n + noise())))); };
  for (let y = 0; y < H; y += 1) for (let x = 0; x < W; x += 1) {
    const xx = x + shift, line = y === 60 || xx % 50 === 0; // the lines on the wall make a moved phone show
    set(x, y, line ? [200, 40, 40] : y < 100 ? [170, 172, 176] : [150, 110, 70]);
  }
  extra?.(set);
  for (let y = 30; y < 130; y += 1) for (let x = px - 15; x < px + 15; x += 1) { set(x, y, [30, 40, 120]); if (x >= 0 && x < W) player[y * W + x] = 1; }
  return { rgb, player };
}
/** The picture round the hand, and the player in it, as read.ts cuts them. */
function round(look: Look, hx: number, hy: number) {
  const r = Math.ceil(TORSO * REACH) + 2, side = r * 2, x = hx - r, y = hy - r;
  const rgb = new Uint8Array(side * side * 3), player = new Uint8Array(side * side);
  for (let j = 0; j < side; j += 1) for (let i = 0; i < side; i += 1) {
    const cx = x + i, cy = y + j, k = j * side + i;
    if (cx < 0 || cy < 0 || cx >= W || cy >= H) continue;
    for (let c = 0; c < 3; c += 1) rgb[k * 3 + c] = look.rgb[(cy * W + cx) * 3 + c];
    player[k] = look.player[cy * W + cx] * 255;
  }
  return { piece: { x, y, w: side, h: side, rgb }, player, hand: { x: hx, y: hy, torso: TORSO } };
}
/** A racket held out from (x, y): a shaft and a head. `faint` = the shaft is lost in a blur. */
const racket = (x: number, y: number, dir: 1 | -1, faint = false): Extra => (set) => {
  if (!faint) for (let i = 0; i < 16; i += 1) set(x + dir * i, y, [20, 20, 20]);
  for (let j = -8; j <= 8; j += 1) for (let i = 12; i <= 34; i += 1) if (((i - 23) / 11) ** 2 + (j / 8) ** 2 <= 1) set(x + dir * i, y + j, [235, 90, 20]);
};
const looks = [40, 60, 80, 100, 120, 140, 160].map((x) => picture(x));
const court = courtFrom(looks, W, H);
const find = (look: Look, x: number, y: number, c = court) => { const { piece, player, hand } = round(look, x, y); return racketIn(piece, player, hand, c); };
const covers = (p: ReturnType<typeof racketIn>, x: number, y: number) => p !== null && p.v[(y - p.y) * p.w + x - p.x] === 255;

test("the empty court comes together from pictures with the player in different places", () => {
  assert.ok(court.still);
  assert.ok(court.differs(80 * W + 110, 170, 172, 176) < 20);
  assert.ok(court.differs(80 * W + 110, 235, 90, 20) > 200);
});

test("a racket in the hand is found, on either side", () => {
  for (const dir of [1, -1] as const) {
    const got = find(picture(100, racket(100 + dir * 15, 60, dir)), 100 + dir * 13, 60);
    assert.ok(covers(got, 100 + dir * 38, 63), `${dir}`);
    assert.ok(!covers(got, 100 + dir * 38, 90), "and the court under it isn't");
  }
});

test("a shaft lost in the blur is drawn in, so the head doesn't float", () => {
  const got = find(picture(100, racket(115, 60, 1, true)), 113, 60);
  assert.ok(covers(got, 138, 63));
  assert.ok(covers(got, 120, 60));
});

test("a racket behind the player counts, though their body is in between", () => {
  const got = find(picture(100, racket(80, 70, -1, true)), 113, 70); // the hand is on the far side
  assert.ok(covers(got, 57, 72));
});

test("a ball, somebody else's shadow and an empty hand aren't rackets", () => {
  assert.equal(find(picture(100), 113, 60), null);
  const ball: Extra = (set) => { for (let j = 0; j < 3; j += 1) for (let i = 0; i < 3; i += 1) set(140 + i, 58 + j, [10, 10, 10]); };
  assert.equal(find(picture(100, ball), 113, 60), null);
  // Something as big as a racket, but with a stretch of empty court between it and the hand.
  const apart: Extra = (set) => { for (let j = 0; j < 16; j += 1) for (let i = 0; i < 10; i += 1) set(145 + i, 55 + j, [235, 90, 20]); };
  assert.equal(find(picture(100, apart), 113, 60), null);
  const dark: Extra = (set) => { for (let j = 0; j < H; j += 1) for (let i = 100; i < W; i += 1) set(i, j, [60, 60, 60]); };
  assert.equal(find(picture(100, dark), 113, 60), null);
});

test("a phone that moved has no empty court, and says so", () => {
  const moved = courtFrom([40, 60, 80, 100, 120, 140, 160].map((x, i) => picture(x, undefined, i * 2)), W, H);
  assert.equal(moved.still, false);
  assert.equal(courtFrom(looks.slice(0, 3), W, H).still, false, "three looks aren't enough to know a court by");
});
