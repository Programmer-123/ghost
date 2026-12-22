/**
 * The rules of a rally, with no screen and no clock, so a match can be replayed and tested.
 *
 * The court is seen through its glass side wall. x runs from the front wall (0) to the back (9.75 m), y up, z from the
 * glass into the court. You play from one spot near the glass; the other player covers the far side.
 *
 * Your swing's shape is the only control, and it has three parts. The hand up before the bounce, meeting the ball in front, and
 * swinging through. All three together push the other player back; push far enough and the point is yours. A swing with one part
 * or none pushes you back instead, so a flick loses the point however well it is timed. How hard you swing changes nothing.
 *
 * In real squash the ball has gone before the hand finishes. Here the finish still sets the length, because it is the
 * part of "swinging through the ball" that a camera can see.
 */
import { FINISH_MS, FULL } from "./shape";

export interface Vec { x: number; y: number; z: number }
export const COURT = { long: 9.75, wide: 6.4, short: 5.49, top: 4.57, back: 2.13, service: 1.78, tin: 0.48 };
export const YOU = { x: 4.9, z: 1.25 };
/** Where the ball should be when you hit it: ahead of your front hip, at the top of its bounce. */
export const MEET: Vec = { x: YOU.x - 0.62, y: 0.74, z: YOU.z };
export const THEM = { z: 4.5, home: 6.5 };
export const POINTS = 5;
/** Lengths of your shot: where the other player would meet it (m from the front wall). */
const SHORT = 1.7, DEEP = 8.7;
/** How far outside the good window a swing still touches the ball, as a multiple of it. */
export const EDGE = 2.2;
/** A finish below this is stopping short, on purpose or not. */
export const STOPPED = 0.4;

export type Part = "up" | "front" | "through";
export const PARTS: Part[] = ["up", "front", "through"];
export type LevelId = "steady" | "rusher" | "floater" | "runner" | "ghost";
export interface Level {
  id: LevelId; name: string; about: string;
  /** From their hit to yours, and from the bounce to your hit (ms). */
  time: number; hop: number;
  /** The ball counts as met in front within this long of the right moment (ms), and how much the pace varies. */
  window: number; vary: number;
  /** How far you must push them to win the point and how far they must push you, then what two parts out of three does, and one or none. A clean swing pushes 1. */
  win: number; lose: number; two: number; one: number;
  /** Stopping short wins it once they are stuck at the back. */
  drops: boolean;
}
export const LEVELS: Level[] = [
  { id: "steady", name: "Steady", about: "Gives you time. Learn the swing here.", time: 2300, hop: 560, window: 130, vary: 0, win: 2, lose: 2, two: 0.6, one: -0.8, drops: false },
  { id: "rusher", name: "Rusher", about: "Takes the ball early. Your hand has to be up already.", time: 1800, hop: 470, window: 118, vary: 0.06, win: 3, lose: 2, two: 0.5, one: -1, drops: false },
  { id: "floater", name: "Floater", about: "Fast, slow, fast. Wait and meet it in front.", time: 2050, hop: 500, window: 104, vary: 0.3, win: 3, lose: 2, two: 0, one: -1.2, drops: false },
  { id: "runner", name: "Runner", about: "Gets everything back. Push them deep, then stop short.", time: 1800, hop: 450, window: 100, vary: 0.1, win: 5, lose: 2, two: -0.3, one: -1.5, drops: true },
  { id: "ghost", name: "Ghost", about: "Quick, deep and patient. One loose swing hurts.", time: 1550, hop: 400, window: 92, vary: 0.18, win: 5, lose: 2, two: -0.9, one: -2, drops: true },
];
export const levelOf = (id: unknown): Level => LEVELS.find((l) => l.id === id) ?? LEVELS[0];

/** What the camera knows, in this match's own time. */
export interface Senses {
  /** Was the hand up at any moment between these times? */
  up(from: number, to: number): boolean;
  /** How far the hand came up in front between these times, 0 to 1; null if it can't be seen. */
  finish(from: number, to: number): number | null;
}

export interface Flight {
  by: "you" | "them"; from: Vec; wall: Vec; floor: Vec; meet: Vec;
  /** When it leaves, touches the front wall, bounces, and should be met (ms). It bounces again as long after as before. */
  start: number; onWall: number; onFloor: number; met: number;
  quick: boolean;
  /** Nobody gets to this one. */
  dead: boolean;
}
export interface Grade {
  up: boolean; front: boolean;
  /** Null while the hand is still moving, or when the ball asked for a short one. */
  through: boolean | null;
  /** The finish did what this ball wanted: all the way through, or stopped short for a drop. */
  ended: boolean;
  timing: number; length: number; drop: boolean; clean: boolean;
}
export type Tally = Record<Part, { good: number; of: number }>;
export type Why = "missed" | "loose" | "winner" | "drop";
export type Happening =
  | { kind: "serve" }
  | { kind: "theirs"; at: Vec; quick: boolean }
  | { kind: "wall"; by: "you" | "them"; at: Vec; quick: boolean }
  | { kind: "bounce"; by: "you" | "them"; at: Vec; second: boolean }
  | { kind: "graded"; grade: Grade }
  | { kind: "point"; to: "you" | "them"; why: Why; shots: number }
  | { kind: "ball"; n: number; points: number; grade: Grade | null }
  | { kind: "over"; won: boolean };

export interface Feel { /** How late your swings arrive when you mean them to be on time: the camera's delay and yours (ms). */ offset: number }
/** One ball of a series: how quick (1 is the level's own pace, higher is quicker) and whether your shot should be short. */
export interface Ball { pace: number; short: boolean }
export interface Options {
  level: Level; feel?: Feel; seed?: number; senses: Senses;
  /** Instead of a match: these balls, one after another, each scored on its swing. Lessons, turns and the week's twelve. */
  series?: Ball[] | null;
  /** Higher is slower. Follows the player when `adapt` is on. */
  ease?: number; adapt?: boolean;
  /** This many first hits are timed kindly, while the game learns how late this camera is. */
  kind?: number;
}

/** A swing's worth, 0 to 5: one for each part, and two more for all three together. A well-timed flick is worth one. */
export const CLEAN = 5;
export const worth = (g: Grade | null) => (g ? Number(g.up) + Number(g.front) + Number(g.ended) + (g.clean ? 2 : 0) : 0);

/** Weeks start on a Monday. Everyone gets the same balls in the same week, so scores can be compared. */
export const weekOf = (day: number) => Math.floor((day + 3) / 7);
export function seriesFor(seed: number, n: number, from = 0.95, to = 1.35): Ball[] {
  const rnd = random(seed * 7919 + 13); let shorts = 0;
  return Array.from({ length: n }, (_, i) => { const short = i > 1 && shorts < Math.ceil(n / 5) && rnd() < 0.3; if (short) shorts++; return { pace: from + (to - from) * (0.6 * (i / Math.max(1, n - 1)) + 0.4 * rnd()), short }; });
}

export function random(seed: number) {
  let a = (seed * 0x9e3779b1) >>> 0;
  return () => { a = (a + 0x6d2b79f5) >>> 0; let t = Math.imul(a ^ (a >>> 15), a | 1); t ^= t + Math.imul(t ^ (t >>> 7), t | 61); return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
}
const mix = (a: number, b: number, w: number) => a + (b - a) * w;
const mixAt = (a: Vec, b: Vec, w: number): Vec => ({ x: mix(a.x, b.x, w), y: mix(a.y, b.y, w), z: mix(a.z, b.z, w) });
const within = (low: number, high: number, x: number) => Math.max(low, Math.min(high, x));

/** Where the ball is on its way, bouncing on until it dies. */
export function ballAt(f: Flight, t: number): Vec {
  if (t <= f.onWall) { const w = Math.max(0, (t - f.start) / (f.onWall - f.start)), p = mixAt(f.from, f.wall, w); p.y += 0.5 * w * (1 - w); return p; }
  if (t <= f.onFloor) { const w = (t - f.onWall) / (f.onFloor - f.onWall), p = mixAt(f.wall, f.floor, w); p.y = f.wall.y * (1 - w * w) + (f.quick ? 0 : 0.5) * w * (1 - w); return p; }
  const hop = f.met - f.onFloor, w = (t - f.onFloor) / hop, step = { x: f.meet.x - f.floor.x, z: f.meet.z - f.floor.z };
  if (w <= 2) return { x: Math.min(COURT.long - 0.05, f.floor.x + step.x * w), y: f.meet.y * w * (2 - w), z: f.floor.z + step.z * Math.min(1.2, w) };
  const v = Math.min(1, (w - 2) / 1.3), x = f.floor.x + step.x * (2 + 0.7 * v);
  return { x: Math.min(COURT.long - 0.05, x), y: Math.max(0.03, f.meet.y * 1.2 * v * (1 - v)), z: f.floor.z + step.z * 1.2 };
}
export const secondBounce = (f: Flight) => f.met + (f.met - f.onFloor);

export class Match {
  score = { you: 0, them: 0 };
  flight: Flight | null = null;
  /** The other player: where they are, and when they last hit or will hit (ms). */
  them = { x: THEM.home, going: THEM.home, pace: 0, hold: 0, hitAt: -1e9, nextHit: 1e9 };
  /** Who is on top: `level.win` and the point is yours, minus `level.lose` and it is theirs. */
  pull = 0;
  over = false;
  /** Swings so far, and how many had each part right. Short balls are left out of "through". */
  tally: Tally = { up: { good: 0, of: 0 }, front: { good: 0, of: 0 }, through: { good: 0, of: 0 } };
  grades: Grade[] = [];
  balls = 0; points = 0; longest = 0; shots = 0; missed = 0;
  grade: Grade | null = null;
  feel: Feel; ease: number; readonly level: Level; readonly series: Ball[] | null;
  private adapt: boolean; private run = 0; private gentle: number; private asked = false;
  private senses: Senses; private rnd: () => number;
  private t = 0; private next = 900; private hitAt = 0; private settled = true;

  constructor(o: Options) { this.level = o.level; this.senses = o.senses; this.feel = o.feel ?? { offset: 0 }; this.rnd = random(o.seed ?? 1); this.series = o.series ?? null; this.ease = o.ease ?? 1; this.adapt = o.adapt ?? true; this.gentle = o.kind ?? 0; }

  /** The ball is on its way to you and you haven't hit it. */
  get incoming() { return this.flight?.by === "them" && !this.flight.dead ? this.flight : null; }
  /** This ball should be stopped short: it was asked for, or they are stuck at the back. */
  get short() { return this.series ? this.asked : this.level.drops && this.pull >= this.level.win - 3 && this.pull > 1; }
  private get window() { return this.level.window * (this.gentle > 0 ? 1.7 : 1); }
  get lateBy() { return this.window * EDGE; }

  /** Your hand came through, reaching the ball's place at this time. Null if there was no ball to hit. */
  swing(at: number, now: number): Grade | null {
    const f = this.incoming; if (!f) return null;
    const timing = at - this.feel.offset - f.met; if (Math.abs(timing) > this.lateBy) return null;
    const up = this.wasUp(f), from = ballAt(f, Math.min(now, secondBounce(f) - 60)); from.y = Math.max(0.25, from.y);
    this.hitAt = f.met + timing; this.shots++; this.settled = false;
    this.grade = { up, front: timing >= -this.window && timing <= this.window * 0.9, through: null, ended: false, timing, length: 0, drop: false, clean: false };
    this.flight = this.fly("you", from, now, now + (up ? 380 : 520), up ? 1180 : 1620, this.lengthOf(0.6), up);
    return this.grade;
  }
  /** The hand is up in time for the ball on its way. */
  get ready() { const f = this.incoming; return !!f && this.t > f.onFloor - 160 && this.wasUp(f); }
  private wasUp(f: Flight) { return this.senses.up(f.onFloor - 160 + this.feel.offset, f.onFloor + 90 + this.feel.offset); }

  /** The hand's finish sets the length, and a ball met late or early drifts back to the middle. */
  private lengthOf(finish: number) { const l = mix(SHORT, DEEP, finish); return this.grade?.front ? l : mix(l, THEM.home, 0.62); }
  private fly(by: "you" | "them", from: Vec, start: number, onWall: number, total: number, length: number, quick: boolean): Flight {
    const deep = length > 4, hop = by === "you" ? (deep ? 430 : 360) : this.level.hop, meet = by === "you" ? { x: length, y: deep ? 0.7 : 0.45, z: THEM.z } : { ...MEET }, met = start + total;
    const run = by === "you" ? (deep ? 1.9 : 0.6) : 2.1 * (this.level.hop / 1000) + 0.05;
    return { by, from, wall: { x: 0, y: by === "you" ? (deep ? 2.1 : 0.8) : 2.0, z: mix(from.z, meet.z, 0.55) }, floor: { x: Math.max(0.4, meet.x - run), y: 0, z: mix(from.z, meet.z, 0.85) }, meet, start, onWall, onFloor: met - hop, met, quick, dead: false };
  }

  /** Move everything on to this time and say what happened. */
  update(t: number): Happening[] {
    const out: Happening[] = []; if (this.over) return out;
    const dt = within(0, 200, t - this.t), was = this.t; this.t = t; this.move(t, dt);
    if (this.next && t >= this.next) { this.next = 0; this.pull = 0; this.shots = 0; this.them.x = within(5.5, 7.5, this.them.x); out.push({ kind: "serve" }); this.hits(t, out); return out; }
    const f = this.flight; if (!f) return out;
    const passed = (at: number) => was < at && t >= at;
    if (passed(f.onWall)) out.push({ kind: "wall", by: f.by, at: f.wall, quick: f.quick });
    if (passed(f.onFloor)) out.push({ kind: "bounce", by: f.by, at: f.floor, second: false });
    if (passed(secondBounce(f))) out.push({ kind: "bounce", by: f.by, at: ballAt(f, secondBounce(f)), second: true });
    if (f.by === "them") this.toYou(f, t, out); else this.toThem(f, t, out);
    return out;
  }

  private toYou(f: Flight, t: number, out: Happening[]) {
    if (t < (f.dead ? secondBounce(f) : f.met + this.lateBy + Math.max(60, this.feel.offset + 90))) return;
    if (f.dead) { if (!this.next) this.point("them", "loose", t, out); return; }
    this.missed++; this.flight = { ...f, dead: true }; this.follow(false);
    if (this.series) { this.count(null, out); if (!this.over) this.next = t + 700; } else this.point("them", "missed", t, out);
  }

  private toThem(f: Flight, t: number, out: Happening[]) {
    const g = this.grade, late = Math.max(0, this.feel.offset);
    if (g && !this.settled) {
      const seen = this.senses.finish(this.hitAt + this.feel.offset + 40, this.hitAt + this.feel.offset + FINISH_MS);
      if (t >= this.hitAt + late + FINISH_MS + 90) this.settle(f, g, seen, t, out);
      else if (seen !== null && t < f.onWall) this.aim(f, this.lengthOf(Math.max(seen, 0.12)), t);
    }
    if (f.dead) { if (t >= secondBounce(f) && !this.next) this.point("you", g?.drop ? "drop" : "winner", t, out); return; }
    if (this.settled && t >= f.met) { if (this.over) return; this.hits(t, out); }
  }
  /** The ball now goes to this length, and the other player after it. */
  private aim(f: Flight, length: number, t: number) {
    const n = this.fly("you", f.from, f.start, f.onWall, f.met - f.start, length, f.quick); f.wall = n.wall; f.floor = n.floor; f.meet = n.meet; f.onFloor = n.onFloor;
    this.them.going = length; this.them.pace = Math.max(1.5, Math.abs(length + 0.55 - this.them.x) / Math.max(0.2, (f.met - t) / 1000));
  }

  /** The swing is finished: how long the ball is, what was right about it, and who that puts on top. */
  private settle(f: Flight, g: Grade, seen: number | null, t: number, out: Happening[]) {
    const finish = seen ?? 0.6, short = this.short, L = this.level; this.settled = true;
    g.length = this.lengthOf(finish); g.drop = short && finish < STOPPED; this.aim(f, g.length, t);
    // A drop is a full swing stopped on purpose, so it says nothing about swinging through.
    g.through = seen === null || g.drop || (this.series && short) ? null : finish >= FULL;
    g.ended = g.drop || (finish >= FULL && !(this.series && short)); g.clean = g.up && g.front && g.ended;
    this.grades.push(g); if (this.gentle > 0) this.gentle--;
    for (const p of PARTS) { const good = g[p]; if (good !== null) { this.tally[p].of++; if (good) this.tally[p].good++; } }
    this.follow(g.clean); out.push({ kind: "graded", grade: g });
    if (this.series) { this.count(g, out); return; }
    const right = Number(g.up) + Number(g.front) + Number(g.ended);
    // The longer a rally lasts, the more each swing decides it.
    this.pull = within(-L.lose, L.win, this.pull + (g.clean ? (g.drop ? 3 : 1) : right === 2 ? L.two : L.one) * (1 + 0.15 * Math.max(0, this.shots - 6)));
    if (this.pull >= L.win) { f.dead = true; this.them.pace = Math.max(0.8, (Math.abs(g.length + 0.55 - this.them.x) - 1.3) / Math.max(0.2, (f.met - t) / 1000)); }
  }
  /** Three clean swings in a row and the balls come quicker; three that weren't and they slow down. */
  private follow(clean: boolean) {
    if (!this.adapt) return; this.run = clean ? Math.max(1, this.run + 1) : Math.min(-1, this.run - 1);
    if (Math.abs(this.run) >= 3) { this.ease = within(0.72, 1.3, this.ease * (clean ? 0.92 : 1.09)); this.run = 0; }
  }
  private count(grade: Grade | null, out: Happening[]) {
    const points = worth(grade); this.balls++; this.points += points; out.push({ kind: "ball", n: this.balls, points, grade });
    if (this.balls >= this.series!.length) { this.over = true; out.push({ kind: "over", won: true }); }
  }

  /** The other player hits it back: quicker when they are on top, slower from the back. */
  private hits(t: number, out: Happening[]) {
    const L = this.level, ball = this.series?.[Math.min(this.balls, this.series.length - 1)], kill = !this.series && this.pull <= -L.lose, top = this.pull < 0 ? this.pull / L.lose : this.pull / L.win;
    const near = 0.78 + 0.22 * Math.min(1, this.them.x / 8), vary = ball ? 1 / ball.pace : (1 + (this.rnd() - 0.5) * 2 * L.vary) * (1 + 0.14 * top);
    const total = L.time * this.ease * near * vary, from: Vec = { x: this.them.x - 0.6, y: 0.7, z: THEM.z };
    const f = (this.flight = this.fly("them", from, t, t + total * 0.22, total, 0, this.pull < 0));
    if (kill) { f.dead = true; f.met = t + total * 0.5; f.onFloor = t + total * 0.36; f.wall = { x: 0, y: 0.62, z: 3 }; f.floor = { x: 0.9, y: 0, z: 2.6 }; f.meet = { x: 1.35, y: 0.25, z: 2.4 }; }
    this.asked = ball?.short ?? false; this.grade = null;
    const home = this.series ? THEM.home : THEM.home + (top > 0 ? 2 : 0.9) * top;
    Object.assign(this.them, { hitAt: t, nextHit: 1e9, going: home, pace: 2.4, hold: t + 240 });
    out.push({ kind: "theirs", at: from, quick: f.quick });
  }
  private move(t: number, dt: number) {
    const h = this.them, f = this.flight, yours = f?.by === "you"; h.nextHit = yours && !f.dead ? f.met : 1e9;
    if (!yours && t < h.hold) return;
    const goal = Math.min(8.4, yours ? h.going + 0.55 : h.going), step = (h.pace * dt) / 1000, d = goal - h.x; h.x += Math.abs(d) <= step ? d : Math.sign(d) * step;
  }

  private point(to: "you" | "them", why: Why, t: number, out: Happening[]) {
    this.score[to]++; this.longest = Math.max(this.longest, this.shots); this.settled = true; this.grade = null; out.push({ kind: "point", to, why, shots: this.shots });
    if (this.score[to] >= POINTS) { this.over = true; out.push({ kind: "over", won: to === "you" }); } else this.next = t + 1700;
  }
}

/** The one thing to work on: the part that went wrong most. Null when nothing did, or there were too few swings to say. */
export function weakest(tally: Match["tally"]): Part | null {
  let pick: Part | null = null, worst = 0.8;
  for (const p of PARTS) { const { good, of } = tally[p]; if (of >= 4 && good / of < worst - (pick ? 0.08 : 0)) { pick = p; worst = good / of; } }
  return pick;
}

/**
 * How late your swings reach the game: the camera's delay, the screen's and your own. Learned from the first few hits and
 * then left alone, so that somebody who is simply late is told so.
 */
export class Lateness {
  private raw: number[] = [];
  /** Learned already: nothing more to do. */
  settled = false;
  constructor(public offset = 40) {}
  take(timing: number) {
    if (this.settled) return; this.settled = this.raw.length >= 7; this.raw.push(timing + this.offset); if (this.raw.length < 2) return;
    const s = [...this.raw].sort((a, b) => a - b), k = s.length >> 1; this.offset = within(-40, 320, s.length % 2 ? s[k] : (s[k - 1] + s[k]) / 2);
  }
}

/**
 * Two people, one screen. Each round both get the same four balls, one after the other, and the better swings win it. Whoever
 * went second stays on to start the next round, so there is one change of places a round. First to three rounds.
 */
export class Duel {
  round = 1; turn: 0 | 1 = 0; wins: [number, number] = [0, 0]; scores: [number | null, number | null] = [null, null];
  last: { scores: [number, number]; winner: 0 | 1; close: boolean } | null = null;
  private off: [number, number] = [0, 0];
  static readonly NEED = 3; static readonly BALLS = 4;
  constructor(private seed: number) {}
  /** A little quicker every round. */
  get series() { return seriesFor(this.seed * 31 + this.round, Duel.BALLS, 0.9 + this.round * 0.06, 1 + this.round * 0.09); }
  get over() { return Math.max(...this.wins) >= Duel.NEED; }
  get winner(): 0 | 1 { return this.wins[0] > this.wins[1] ? 0 : 1; }
  /** The score to beat, when somebody has already played this round. */
  get target() { return this.scores[this.turn === 0 ? 1 : 0]; }
  /** A turn is finished: its points, and how far off the right moment its swings were on average (ms), which settles a tie. */
  take(points: number, off: number): "swap" | "round" | "over" {
    const other = this.turn === 0 ? 1 : 0, theirs = this.scores[other]; this.scores[this.turn] = points; this.off[this.turn] = off;
    if (theirs === null) { this.turn = other; return "swap"; }
    const [a, b] = this.scores as [number, number], winner: 0 | 1 = a === b ? (this.off[0] <= this.off[1] ? 0 : 1) : a > b ? 0 : 1;
    this.wins[winner]++; this.last = { scores: [a, b], winner, close: a === b }; if (this.over) return "over";
    this.round++; this.scores = [null, null]; return "round";
  }
}
