/**
 * The rules when two people play each other at once, side by side in front of one camera. No screen and no clock here, so a
 * match can be replayed and tested.
 *
 * Both hit the same ball at the same front wall, one after the other, as in squash. Whoever stands nearer the front wall on
 * the screen is nearer it on court. Your swing's three parts decide what the other person has to deal with:
 *
 *   all three    a quick, deep ball, and the push goes your way
 *   two          a plain ball
 *   one or none  the ball floats and the other person can put it away. A flick is never enough to do that
 *
 * A miss loses the point, and so do three loose swings in a row. Push somebody far enough and your next clean one is out of their reach. The rally gets quicker as it
 * goes on, so it always ends. How hard you swing changes nothing.
 */
import { COURT, EDGE, PARTS, secondBounce, type Feel, type Flight, type Grade, type Senses, type Tally, type Vec } from "./match";
import { FINISH_MS, FULL } from "./shape";

export type Who = 0 | 1;
export const other = (w: Who): Who => (w ? 0 : 1);
/** Where the two stand (m from the front wall), and how far to the side. */
export const SPOTS: [near: number, far: number] = [2.75, 5.85];
export const SPOT_Z = 1.25;
export const meetAt = (x: number): Vec => ({ x: x - 0.62, y: 0.74, z: SPOT_Z });

export interface LiveFlight extends Flight {
  /** Who hit it (null for the ball that starts a rally) and who it is coming to. */
  who: Who | null; to: Who;
  /** It is floating: hit this one properly and the point is yours. */
  chance: boolean;
}
export type Ending = "missed" | "away" | "pushed" | "loose";
export type Live_Event =
  | { kind: "feed"; to: Who }
  | { kind: "wall"; by: Who | null; at: Vec; quick: boolean }
  | { kind: "bounce"; by: Who | null; at: Vec; second: boolean }
  | { kind: "graded"; who: Who; grade: Grade; chance: boolean; winner: boolean }
  | { kind: "point"; to: Who; why: Ending; shots: number }
  | { kind: "over"; winner: Who };

/** One ball there and back, at the start of a rally between two people nobody knows anything about (ms). */
const TIME = 2150, HOP = 520, WINDOW = 135, TO_WALL = 560;
export const PUSH = 3, FIRST_TO = 5;
/** After this many shots only a full swing is safe, so no rally goes on for ever. */
export const LONG = 20;
const HELP = 2;

const empty = (): Tally => ({ up: { good: 0, of: 0 }, front: { good: 0, of: 0 }, through: { good: 0, of: 0 } });
const within = (low: number, high: number, x: number) => Math.max(low, Math.min(high, x));

export interface LiveOptions { senses: [Senses, Senses]; feel?: [Feel, Feel]; /** Who stands nearer the front wall. */ near?: Who; /** First hits of each player that are timed kindly. */ kind?: number; first?: Who; /** Points somebody starts with. */ lead?: [number, number] }

export class Live {
  score: [number, number] = [0, 0];
  flight: LiveFlight | null = null;
  /** Who is on top: +PUSH and player 1 has pushed player 2 off the court, -PUSH the other way. */
  push = 0;
  over = false;
  /** Shots in this rally, and in the longest one. */
  shots = 0; longest = 0;
  tally: [Tally, Tally] = [empty(), empty()];
  grades: [Grade[], Grade[]] = [[], []];
  /** How quick each player's balls come, 1 to begin with. Three clean swings and they speed up, three poor ones and they slow down. */
  pace: [number, number] = [1, 1];
  feel: [Feel, Feel]; readonly near: Who; first: Who;
  private senses: [Senses, Senses]; private lead: [number, number]; private run: [number, number] = [0, 0]; private gentle: [number, number];
  /** Loose swings in a row, in this rally. */
  private loose: [number, number] = [0, 0];
  private grade: Grade | null = null; private striker: Who = 0; private hitAt = 0; private took = false; private settled = true;
  private t = 0; private next = 700;

  constructor(o: LiveOptions) { this.senses = o.senses; this.feel = o.feel ?? [{ offset: 0 }, { offset: 0 }]; this.near = o.near ?? 0; this.first = o.first ?? 0; this.gentle = [o.kind ?? 0, o.kind ?? 0]; this.lead = o.lead ?? [0, 0]; this.score = [...this.lead]; }

  spot(w: Who) { return SPOTS[w === this.near ? 0 : 1]; }
  /** The ball on its way to somebody who hasn't hit it. */
  get incoming() { return this.flight && !this.flight.dead ? this.flight : null; }
  /** Whose ball it is. */
  get turn(): Who { return this.flight?.to ?? this.first; }
  private windowOf(w: Who) { return WINDOW * (this.gentle[w] > 0 ? 1.6 : 1); }
  private lateBy(w: Who) { return this.windowOf(w) * EDGE; }
  private wasUp(w: Who, f: Flight) { const o = this.feel[w].offset; return this.senses[w].up(f.onFloor - 160 + o, f.onFloor + 90 + o); }
  /** Their hand is up in time for the ball on its way. */
  get ready() { const f = this.incoming; return !!f && this.settled && this.t > f.onFloor - 160 && this.wasUp(f.to, f); }

  /** Somebody's hand came through. Null if it wasn't their ball, or nowhere near it. */
  swing(w: Who, at: number, now: number): Grade | null {
    const f = this.incoming; if (!f || f.to !== w || !this.settled) return null;
    const timing = at - this.feel[w].offset - f.met, wide = this.windowOf(w); if (Math.abs(timing) > this.lateBy(w)) return null;
    this.grade = { up: this.wasUp(w, f), front: timing >= -wide && timing <= wide * 0.9, through: null, ended: false, timing, length: 0, drop: false, clean: false };
    this.hitAt = f.met + timing; this.striker = w; this.took = f.chance; this.settled = false; this.shots++;
    this.flight = this.send(w, other(w), { ...meetAt(this.spot(w)), y: 0.8 }, now, now + TO_WALL, TIME, false);
    return this.grade;
  }

  /** How long from one hit to the next, for this player's ball. */
  private timeTo(w: Who, quality: number) { return (TIME * Math.max(0.68, 0.975 ** Math.max(0, this.shots - 1)) * quality) / this.pace[w]; }
  private send(who: Who | null, to: Who, from: Vec, start: number, onWall: number, total: number, chance: boolean): LiveFlight {
    const x = this.spot(to), far = x === SPOTS[1], meet = meetAt(x), time = Math.max(total, onWall - start + 720), hop = Math.max(370, HOP * (time / TIME) ** 0.8) * (chance ? 1.1 : 1), met = start + time;
    // The far player's ball goes over the near one's head, so it leaves the wall higher.
    return { by: "you", who, to, chance, from, wall: { x: 0, y: (far ? 2.75 : 2.1) + (chance ? 0.5 : 0), z: 2.7 }, floor: { x: Math.max(0.5, meet.x - 2.1 * (hop / 1000) - 0.05), y: 0, z: 1.75 }, meet, start, onWall, onFloor: met - hop, met, quick: false, dead: false };
  }

  update(t: number): Live_Event[] {
    const out: Live_Event[] = []; if (this.over) return out; const was = this.t; this.t = t;
    if (this.next) { if (t >= this.next) { this.next = 0; this.push = this.help(); this.shots = 0; this.loose = [0, 0]; this.feed(t, out); } return out; }
    const f = this.flight; if (!f) return out; const passed = (at: number) => was < at && t >= at;
    if (!this.settled) this.settle(f, t, out);
    if (passed(f.onWall)) out.push({ kind: "wall", by: f.who, at: f.wall, quick: f.quick });
    if (passed(f.onFloor)) out.push({ kind: "bounce", by: f.who, at: f.floor, second: false });
    if (passed(secondBounce(f))) out.push({ kind: "bounce", by: f.who, at: f.dead ? f.meet : { ...f.meet, y: 0 }, second: true });
    if (f.dead) { const lost = this.loose[f.who!] >= 3; if (t >= (lost ? f.met : secondBounce(f))) this.point(lost ? f.to : f.who!, lost ? "loose" : this.took ? "away" : "pushed", t, out); return out; }
    if (this.settled && t >= f.met + this.lateBy(f.to) + Math.max(60, this.feel[f.to].offset + 90)) { this.follow(f.to, false); if (this.gentle[f.to] > 0) this.gentle[f.to]--; this.point(other(f.to), "missed", t, out); }
    return out;
  }
  /** Two or more points behind (not counting a head start), you start the rally on top. The better swing still wins, but it stays a game. */
  private help() { const gap = this.score[0] - this.lead[0] - this.score[1] + this.lead[1]; return Math.abs(gap) < 2 ? 0 : gap > 0 ? -HELP : HELP; }
  private feed(t: number, out: Live_Event[]) {
    const to = this.first; this.first = other(this.first); this.settled = true; this.grade = null; this.took = false;
    this.flight = this.send(null, to, { x: 0, y: 2.4, z: 2.7 }, t, t + 1, this.timeTo(to, 0.86), false); out.push({ kind: "feed", to });
  }

  /** The swing is finished: what was right about it, and what that leaves the other person with. */
  private settle(f: LiveFlight, t: number, out: Live_Event[]) {
    const g = this.grade!, w = this.striker, late = Math.max(0, this.feel[w].offset), from = this.hitAt + this.feel[w].offset, seen = this.senses[w].finish(from + 40, from + FINISH_MS);
    if (!(seen !== null && seen >= FULL) && t < Math.min(f.onWall, this.hitAt + late + FINISH_MS + 90)) return;
    this.settled = true; g.through = seen === null ? null : seen >= FULL; g.ended = seen === null || seen >= FULL; g.clean = g.up && g.front && g.ended;
    this.grades[w].push(g); if (this.gentle[w] > 0) this.gentle[w]--;
    for (const p of PARTS) { const good = g[p]; if (good !== null) { this.tally[w][p].of++; if (good) this.tally[w][p].good++; } }
    this.follow(w, g.clean);
    const right = Number(g.up) + Number(g.front) + Number(g.ended), sign = w ? -1 : 1, loose = right < (this.shots > LONG ? 3 : 2); this.loose[w] = loose ? this.loose[w] + 1 : 0;
    // The longer a rally lasts, the more each swing decides it.
    this.push = within(-PUSH, PUSH, this.push + sign * (g.clean ? 1 : loose ? -1 : 0) * (1 + 0.12 * Math.max(0, this.shots - 8)));
    const winner = (this.took && right >= 2 && g.front) || (g.clean && this.push * sign >= PUSH);
    const n = this.send(w, f.to, f.from, f.start, f.onWall, this.timeTo(f.to, g.clean ? 0.88 : loose ? 1.2 : 1), loose); n.quick = g.clean;
    if (winner) {
      // Low and short, or low and deep: either way it bounces twice before anyone gets there.
      const deep = this.spot(f.to) === SPOTS[0]; n.dead = true; n.wall = { x: 0, y: deep ? 1.5 : 0.62, z: 3.2 }; n.floor = { x: deep ? 7.4 : 0.9, y: 0, z: 2.6 }; n.meet = { x: deep ? 8.6 : 1.35, y: 0.25, z: 2.6 }; n.onFloor = n.onWall + 420; n.met = n.onFloor + 250;
    }
    // Three flicks running: the other person walks up and finishes it.
    const gone = this.loose[w] >= 3; if (gone) n.dead = true;
    this.flight = n; out.push({ kind: "graded", who: w, grade: g, chance: loose && !winner && !gone, winner });
  }
  private follow(w: Who, clean: boolean) {
    this.run[w] = clean ? Math.max(1, this.run[w] + 1) : Math.min(-1, this.run[w] - 1);
    if (Math.abs(this.run[w]) >= 3) { this.pace[w] = within(0.76, 1.36, this.pace[w] * (clean ? 1.09 : 0.92)); this.run[w] = 0; }
  }
  private point(to: Who, why: Ending, t: number, out: Live_Event[]) {
    this.score[to]++; this.longest = Math.max(this.longest, this.shots); this.flight = this.flight && { ...this.flight, dead: true }; this.settled = true; out.push({ kind: "point", to, why, shots: this.shots });
    if (this.score[to] >= FIRST_TO) { this.over = true; out.push({ kind: "over", winner: to }); } else this.next = t + 2300;
  }
}

/** The part of the court the ball may use, for the tests. */
export const INSIDE = (p: Vec) => p.x >= -0.01 && p.x <= COURT.long && p.y >= -0.01 && p.y <= COURT.top;
