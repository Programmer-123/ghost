/**
 * The rules of the game, with no screen, sound, camera or clock of its own: give it the time and the swings, and it says
 * what happened. The same seed, pace and swings always give the same round, which is what lets a ghost be replayed and
 * lets the tests play thousands of rounds.
 *
 * You stand in a squash court. The ball comes off the front wall, bounces and reaches you; swing as it arrives and it
 * flies back and smashes a tile. When you swing steers it left or right (early pulls it across you, late pushes it wide,
 * as in any racket sport), and how high your hand is steers it up or down. How hard you swing changes nothing.
 */
import type { Hand } from "./swing";

/** Court sizes in metres (a real squash front wall: 6.4 wide, tin 0.48, out line 4.57). z runs from the wall to you. */
export const COURT = { width: 6.4, tin: 0.48, top: 4.57, depth: 9.75, player: 5.5 } as const;
export const COLS = 7, ROWS = 4;
export const TILE = { w: COURT.width / COLS, h: (COURT.top - COURT.tin) / ROWS } as const;
export const ROUND_MS = 60_000;

/** How far from the ball's arrival a swing still meets it (ms), and the timing that reaches a side wall. */
export const EARLY_MS = 290, LATE_MS = 270, AIM_MS = 180;
/** The camera and the tracker report a swing a little after it happened, so a miss is only called after this. */
export const SEEN_LATE_MS = 260;

export type PaceId = "gentle" | "club" | "fast";
export interface Pace { id: PaceId; name: string; slowest: number; quickest: number; out: number; both: boolean; reach: number }
export const PACES: Record<PaceId, Pace> = {
  gentle: { id: "gentle", name: "Gentle", slowest: 1900, quickest: 1500, out: 460, both: false, reach: 1.25 },
  club: { id: "club", name: "Club", slowest: 1550, quickest: 1080, out: 400, both: true, reach: 1.05 },
  fast: { id: "fast", name: "Fast", slowest: 1250, quickest: 840, out: 340, both: true, reach: 0.9 },
};

export type Side = 1 | -1;
export interface Spot { x: number; y: number }
/** left: hits still needed. */
export interface Tile { col: number; row: number; left: number; hard: boolean }

export interface Ball {
  phase: "in" | "out";
  from: Spot;
  to: Spot;
  /** Which side of you it comes to: 1 is your right as you face the wall. */
  side: Side;
  start: number;
  end: number;
  power: boolean;
}

export type RallyEvent =
  | { kind: "serve"; t: number }
  | { kind: "hit"; t: number; to: Spot; side: Side; power: boolean; timing: number; streak: number }
  | { kind: "wall"; t: number; at: Spot; broken: Tile[]; cracked: Tile[]; bonus: boolean; points: number; streak: number; power: boolean }
  | { kind: "clear"; t: number; wall: number; points: number }
  | { kind: "miss"; t: number; why: "early" | "late" | "none" }
  | { kind: "end"; t: number };

export interface SwingIn { at: number; height: number }

/** Small seeded random numbers (mulberry32). */
export function random(seed: number) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** The tiles of the nth wall (from 1) on a given day: mirror-symmetric, denser and harder as you go. */
export function wallTiles(day: number, wall: number): Tile[] {
  const rnd = random(day * 7919 + wall * 104729);
  const want = Math.min(24, 12 + wall * 4), hard = wall === 1 ? 0 : Math.min(10, wall * 3);
  const half: { col: number; row: number }[] = [];
  for (let col = 0; col <= (COLS - 1) / 2; col++) for (let row = 0; row < ROWS; row++) half.push({ col, row });
  for (let i = half.length - 1; i > 0; i--) { const j = Math.floor(rnd() * (i + 1)); [half[i], half[j]] = [half[j], half[i]]; }
  const tiles: Tile[] = [];
  for (const { col, row } of half) {
    if (tiles.length >= want) break;
    const isHard = tiles.length < hard;
    tiles.push({ col, row, left: isHard ? 2 : 1, hard: isHard });
    if (col !== COLS - 1 - col) tiles.push({ col: COLS - 1 - col, row, left: isHard ? 2 : 1, hard: isHard });
  }
  return tiles.sort((a, b) => a.row - b.row || a.col - b.col);
}

export const tileCentre = (t: { col: number; row: number }): Spot => ({ x: -COURT.width / 2 + (t.col + 0.5) * TILE.w, y: COURT.top - (t.row + 0.5) * TILE.h });
const clamp = (v: number, lo: number, hi: number) => Math.max(lo, Math.min(hi, v));

export const multiplier = (streak: number) => Math.min(5, 1 + Math.floor(streak / 4));
/** Every fifth ball in a row also takes the tiles beside the one it hits. */
const POWER_EVERY = 5;

/** What the warm-up learned about this player and camera. */
export interface Feel {
  /** How late their "on time" swing reads (ms). */
  offset: number;
  /** Their usual hand height at the hit (1 shoulders, 0 hips). */
  height: number;
}
export const PLAIN: Feel = { offset: 0, height: 0.55 };

/** Where a swing sends the ball, before the tiles pull it in. */
export function aim(timing: number, height: number, side: Side, feel: Feel): Spot {
  const across = clamp(timing / AIM_MS, -1, 1) * side;
  const up = clamp((height - feel.height) / 0.6, -1, 1);
  return {
    x: across * (COURT.width / 2 - TILE.w * 0.4),
    y: (COURT.top + COURT.tin) / 2 + up * ((COURT.top - COURT.tin) / 2 - TILE.h * 0.4),
  };
}

export interface RallyOptions { day: number; pace: PaceId; hand: Hand; feel?: Feel; length?: number; endless?: boolean }

export class Rally {
  readonly pace: Pace;
  readonly hand: Hand;
  readonly length: number;
  readonly day: number;
  feel: Feel;
  wall = 1;
  tiles: Tile[];
  bonus: Tile | null = null;
  ball: Ball | null = null;
  score = 0;
  streak = 0;
  best = 0;
  hits = 0;
  balls = 0;
  broken = 0;
  over = false;
  private speed: number;
  private serveAt = 0;
  private rnd: () => number;
  private early = false;
  private bonusAge = 0;
  private met = 0;
  private endless: boolean;

  constructor(o: RallyOptions) {
    this.pace = PACES[o.pace]; this.hand = o.hand; this.feel = o.feel ?? PLAIN; this.day = o.day;
    this.length = o.length ?? ROUND_MS; this.endless = o.endless ?? false;
    this.speed = this.pace.slowest;
    this.tiles = wallTiles(o.day, 1);
    this.rnd = random(o.day * 31 + 17);
    this.light();
  }

  /** The forehand side: right for a right-hander. */
  get forehand(): Side { return this.hand === "right" ? 1 : -1; }
  get standing() { return this.tiles.filter((t) => t.left > 0); }

  /** Move the round on to time t (ms since it began). */
  update(t: number): RallyEvent[] {
    const events: RallyEvent[] = [];
    // Several things can fall between two calls when a tab stalls, so go one at a time in order.
    for (let guard = 0; guard < 50 && !this.over; guard++) {
      const b = this.ball;
      if (!b) {
        if (t < this.serveAt) break;
        if (this.serveAt >= this.length && !this.endless) { this.finish(this.length, events); break; }
        this.send({ x: 0, y: 2.4 }, Math.max(this.serveAt, 0));
        events.push({ kind: "serve", t: this.serveAt });
      } else if (b.phase === "out") {
        if (t < b.end) break;
        this.land(b, events);
      } else {
        if (!this.endless && t >= this.length && t >= b.end + LATE_MS + SEEN_LATE_MS) { this.finish(this.length, events); break; }
        if (t < b.end + LATE_MS + SEEN_LATE_MS) break;
        this.miss(b, events);
      }
    }
    return events;
  }

  /** A swing at time s.at. Call it as soon as it is known; the ball leaves from there. */
  swing(s: SwingIn): RallyEvent | null {
    const b = this.ball;
    if (this.over || !b || b.phase !== "in") return null;
    const timing = s.at - b.end - this.feel.offset;
    if (timing < -EARLY_MS) { if (timing > -750) this.early = true; return null; }
    if (timing > LATE_MS) return null;
    const wanted = aim(timing, s.height, b.side, this.feel);
    const to = this.pull(wanted);
    this.streak++; this.best = Math.max(this.best, this.streak); this.hits++;
    const power = this.streak % POWER_EVERY === 0;
    this.met = b.end;
    // The camera told us late, so the ball sets off from now rather than from the swing itself.
    this.ball = { phase: "out", from: { x: b.to.x, y: b.to.y }, to, side: b.side, start: s.at, end: s.at + this.pace.out, power };
    this.speed = Math.max(this.pace.quickest, this.speed * 0.965);
    return { kind: "hit", t: s.at, to, side: b.side, power, timing, streak: this.streak };
  }

  /** A truer reading of the swing just played: only where the ball is going changes. Returns the timing, or null. */
  refine(s: SwingIn): number | null {
    const b = this.ball; if (b?.phase !== "out") return null;
    const timing = clamp(s.at - this.met - this.feel.offset, -EARLY_MS, LATE_MS);
    b.to = this.pull(aim(timing, s.height, b.side, this.feel));
    return timing;
  }

  /** The camera reports a swing late; let the ball leave when we heard of it, so its flight is seen in full. */
  delay(from: number) {
    const b = this.ball;
    if (b?.phase === "out" && from > b.start) { b.end += from - b.start; b.start = from; }
  }

  private pull(p: Spot): Spot {
    let near: Tile | null = null, gap = Infinity;
    for (const tile of this.standing) {
      const c = tileCentre(tile);
      let d = Math.hypot((p.x - c.x) / TILE.w, (p.y - c.y) / TILE.h);
      if (tile === this.bonus) d -= 0.15;
      if (d < gap) { gap = d; near = tile; }
    }
    // The last few tiles pull harder, so a wall doesn't drag on over one corner.
    if (!near || gap > this.pace.reach + (this.standing.length <= 5 ? 1.2 : 0.5)) return p;
    const c = tileCentre(near), keep = 0.3;
    return { x: c.x + clamp(p.x - c.x, -TILE.w * keep, TILE.w * keep), y: c.y + clamp(p.y - c.y, -TILE.h * keep, TILE.h * keep) };
  }

  private land(b: Ball, events: RallyEvent[]) {
    const col = clamp(Math.floor((b.to.x + COURT.width / 2) / TILE.w), 0, COLS - 1), row = clamp(Math.floor((COURT.top - b.to.y) / TILE.h), 0, ROWS - 1);
    const targets = this.standing.filter((t) => (t.col === col && t.row === row) || (b.power && Math.abs(t.col - col) + Math.abs(t.row - row) === 1));
    const broken: Tile[] = [], cracked: Tile[] = [];
    for (const tile of targets) { tile.left--; (tile.left ? cracked : broken).push(tile); }
    const bonus = !!this.bonus && broken.includes(this.bonus);
    const base = broken.reduce((sum, t) => sum + (t.hard ? 150 : 100), 0) + cracked.length * 50 + (bonus ? 250 : 0) + (targets.length ? 0 : 20);
    const points = base * multiplier(this.streak);
    this.score += points; this.broken += broken.length;
    events.push({ kind: "wall", t: b.end, at: b.to, broken, cracked, bonus, points, streak: this.streak, power: b.power });
    let back = b.end;
    if (!this.standing.length) {
      const prize = 500 * this.wall;
      this.score += prize;
      events.push({ kind: "clear", t: b.end, wall: this.wall, points: prize });
      this.wall++; this.tiles = wallTiles(this.day, this.wall); this.bonus = null; back += 500;
    }
    if (!this.bonus?.left || ++this.bonusAge > 5) this.light();
    if (!this.endless && back >= this.length) this.finish(back, events);
    else this.send(b.to, back);
  }

  private light() {
    const left = this.standing.filter((t) => t !== this.bonus);
    this.bonus = left.length ? left[Math.floor(this.rnd() * left.length)] : this.standing[0] ?? null;
    this.bonusAge = 0;
  }

  private send(from: Spot, t: number) {
    const side = (this.pace.both && this.balls > 3 && this.rnd() < 0.38 ? -this.forehand : this.forehand) as Side;
    this.balls++; this.early = false;
    this.ball = { phase: "in", from, to: { x: side * 0.62, y: 1.1 }, side, start: t, end: t + this.speed, power: false };
  }

  private miss(b: Ball, events: RallyEvent[]) {
    const t = b.end + LATE_MS + SEEN_LATE_MS;
    events.push({ kind: "miss", t, why: this.early ? "early" : "none" });
    // Half, not nothing: the camera can miss a swing too, and one lost ball shouldn't end a good run.
    this.streak >>= 1; this.ball = null; this.serveAt = t + 250;
    this.speed = Math.min(this.pace.slowest, this.speed * 1.12);
  }

  private finish(t: number, events: RallyEvent[]) { this.over = true; this.ball = null; events.push({ kind: "end", t }); }
}

/** Where the ball is at time t, in court metres: a hop off the floor on the way in, a near-straight line on the way out. */
export function ballAt(b: Ball, t: number): { x: number; y: number; z: number } {
  const u = (t - b.start) / (b.end - b.start), P = COURT.player;
  if (b.phase === "out") {
    const v = clamp(u, 0, 1);
    return { x: b.from.x + (b.to.x - b.from.x) * v, y: b.from.y + (b.to.y - b.from.y) * v + 0.35 * 4 * v * (1 - v) * 0.5, z: P * (1 - v) };
  }
  // It slows as it nears you, so the last part, where you judge the swing, is easy to read.
  // Then it hangs by you for a fifth of a second, while the camera is still reading your swing, and drops away.
  const past = Math.max(0, t - b.end), go = u < 1 ? 1 - Math.pow(1 - Math.max(u, 0), 1.35) : 1 + 0.02 * Math.min(1, past / 200) + Math.max(0, past - 200) * 0.0006;
  const x = b.from.x + (b.to.x - b.from.x) * go, z = P * go;
  if (u >= 1) return { x: b.to.x, y: Math.max(0.05, b.to.y - 0.05 * Math.min(1, past / 200) - 4.9 * Math.max(0, (past - 200) / 1000) ** 2), z };
  if (u < BOUNCE) { const v = u / BOUNCE; return { x, y: b.from.y * (1 - v * v), z }; }
  const v = (u - BOUNCE) / (1 - BOUNCE), top = 1.3;
  // Up from the floor, over a peak of 1.3 m a little before you, and down through the hit point.
  const rise = 1 + Math.sqrt(1 - b.to.y / top), s = v * rise;
  return { x, y: Math.max(0.02, top * (1 - (1 - s) * (1 - s))), z };
}
/** The floor bounce, as a share of the flight in. */
export const BOUNCE = 0.52;
