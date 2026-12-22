/**
 * Draws the rally in the Ghost look (components/ghost/DESIGN.md): black, fine lines, light as the only decoration.
 * Orange is what you did, cyan is the guide and the fix, white is everything else. It draws what it is told and decides
 * nothing. You look in through the glass side wall, the front wall on your front hand's side. Lines are heavier than on
 * Ghost's pages, because you read this from three metres away.
 */
import { BONES, JOINTS, racketOf, wristOf, type Figure } from "./figure";
import { SPOT_Z, type Live, type LiveFlight, type Who } from "./live";
import { ballAt, COURT, MEET, PARTS, secondBounce, THEM, YOU as SPOT, type Flight, type Match, type Part, type Vec } from "./match";
import { GUIDE, guideAt } from "./shape";
import type { Hand, Point } from "./swing";

export const YOU = "255,138,61", GHOST = "91,231,240", WHITE = "237,239,245";
const rgba = (c: string, a: number) => `rgba(${c},${Math.max(0, Math.min(1, a)).toFixed(3)})`;
/** Where the camera stands: this far outside the glass, this high (m). */
const EYE = { x: 3.9, y: 1.75, back: 7 };
/** A torso length on court, and the height of the shoulders (m). */
const TORSO = 0.5, SHOULDER = 1.4;
/** The guide's three places, from the middle of your shoulders: hand up, the hit, the finish. */
export const PLACES: Record<Part, { u: number; v: number }> = { up: { u: -0.67, v: 0 }, front: { u: 0.29, v: -0.97 }, through: { u: 0.55, v: -0.14 } };

export interface Scene {
  t: number; match: Match | null; hand: Hand;
  you: Figure | null;
  /** The other player's body, and whether to draw them at all. */
  them: Figure | null;
  /** Ms since the perfect hit for the cyan guide arm, or null to leave it out, and how strongly to show each place. */
  guide: number | null; hints: Record<Part, number>;
  /** What this swing has done so far: true, false, or null for not yet. */
  lit: Record<Part, boolean | null>;
  /** On the opening page nobody is playing, so the player is drawn as the guide. */
  demo?: boolean;
}
/** Two people on one court. The first is orange, the second white, and cyan is still the guide and the fix. */
export interface PairScene {
  t: number; match: Live | null; hand: Hand; figures: [Figure | null, Figure | null];
  /** Ms since the perfect hit for the guide arm of whoever is about to swing. */
  /** The opening page: no names under their feet. */
  demo?: boolean;
  guide: number | null; hints: [Record<Part, number>, Record<Part, number>]; lit: [Record<Part, boolean | null>, Record<Part, boolean | null>];
  /** Both show their three places, before the first ball. */
  both?: boolean;
  /** The swing that won the point, one picture after another, and how much of it to show (0 to 1). */
  replay: { who: Who; figures: Figure[]; share: number } | null;
}
export const INK: [string, string] = [YOU, WHITE];
export interface Path { points: { u: number; v: number }[]; clean: boolean }

interface Ring { at: Vec; colour: string; born: number; big: number; flat: boolean }

export class Court {
  private g: CanvasRenderingContext2D;
  w = 0; h = 0; private f = 1; private cx = 0; private cy = 0; private line = 1; private dpr = 1; private dir = 1; private eye = EYE.x;
  private rings: Ring[] = []; private hand: { t: number; at: Vec; tip: Vec }[] = []; private hand2: { t: number; at: Vec; tip: Vec }[] = [];
  private jolt = { at: -1e9, big: 0 }; private wide = false;
  calm = false;

  constructor(private canvas: HTMLCanvasElement) { this.g = canvas.getContext("2d")!; this.resize(); }

  resize() {
    this.dpr = Math.min(2, window.devicePixelRatio || 1); this.w = this.canvas.clientWidth || innerWidth; this.h = this.canvas.clientHeight || innerHeight;
    this.canvas.width = Math.round(this.w * this.dpr); this.canvas.height = Math.round(this.h * this.dpr); this.fit();
  }
  private fit() {
    const near = EYE.back + SPOT.z, narrow = this.w / this.h < 1.25, wide = this.wide ? 7.5 : narrow ? 6.4 : 7.5; this.eye = this.wide ? 3.7 : narrow ? 4.45 : EYE.x;
    // As big as fits: the near part of the court across the screen, and a player with a hand up below the scores.
    this.f = Math.min((this.w / wide) * near, ((this.h * 0.58) / 2.35) * near);
    this.cx = this.w * 0.5; this.cy = this.h * 0.845 - (EYE.y * this.f) / near; this.line = Math.max(1.2, Math.min(this.w, this.h * 1.5) / 640);
  }
  /** Room on court for two people side by side. */
  pair(on: boolean) { if (on !== this.wide) { this.wide = on; this.fit(); } }
  /** The front wall is on the left for a right-hander, and on the right for a left-hander. */
  face(hand: Hand) { this.dir = hand === "right" ? 1 : -1; }
  project(p: Vec) { const s = this.f / (EYE.back + p.z); return { x: this.cx + (p.x - this.eye) * this.dir * s, y: this.cy + (EYE.y - p.y) * s, s }; }
  /** A joint of yours, or the other player's, on court. */
  private onCourt(x: number, y: number, at: { x: number; z: number }): Vec { return { x: at.x + x * this.dir * TORSO, y: SHOULDER - y * TORSO, z: at.z }; }
  private place(u: number, v: number, x = SPOT.x): Vec { return { x: x - u * TORSO, y: SHOULDER + v * TORSO, z: SPOT.z }; }

  // ---- Things that happen ----
  impact(at: Vec, who: "you" | "them", big = 1, now = performance.now(), flat = false) { this.rings.push({ at, colour: who === "you" ? YOU : WHITE, born: now, big, flat }); }
  /** The whole court gives a little when a clean one is hit. */
  kick(big: number, now = performance.now()) { if (!this.calm) this.jolt = { at: now, big }; }
  clear() { this.rings = []; this.hand = []; this.hand2 = []; }

  // ---- Drawing ----
  blank() { const g = this.g; g.setTransform(this.dpr, 0, 0, this.dpr, 0, 0); g.fillStyle = "#000"; g.fillRect(0, 0, this.w, this.h); g.lineCap = "round"; g.lineJoin = "round"; }
  draw(scene: Scene, now = performance.now()) {
    this.face(scene.hand); this.blank(); const m = scene.match, f = m?.flight ?? null;
    this.room(m?.short ?? false); this.effects(now);
    if (scene.them && m) this.figure(scene.them, WHITE, 0.5, { x: m.them.x, z: THEM.z }, scene.hand);
    if (f && f.by === "you") this.path(f, scene.t, scene.demo ? GHOST : YOU);
    if (f) this.ball(f, scene.t, scene.demo ? GHOST : YOU);
    if (m && !scene.demo) this.places(scene, m);
    if (scene.guide !== null && !scene.demo) this.arm(scene.guide, 0.75 * Math.max(...PARTS.map((p) => scene.hints[p])));
    if (scene.you) { this.follow(scene.you, scene.hand, now, scene.demo ? GHOST : YOU); this.figure(scene.you, scene.demo ? GHOST : YOU, 1, SPOT, scene.hand); }
  }

  /** Two people, one ball. */
  versus(s: PairScene, now = performance.now()) {
    this.face(s.hand); this.blank(); const m = s.match, f = m?.flight ?? null, g = this.g, since = now - this.jolt.at, who = m?.turn ?? null;
    if (since < 260) { const d = this.jolt.big * this.line * 5 * Math.exp(-since / 70); g.translate(-this.dir * d * Math.cos(since / 18), d * 0.5 * Math.sin(since / 14)); }
    if (m && m.shots > 1) this.rally(m.shots, m.flight?.dead ?? true); this.room(false); this.effects(now);
    if (f && f.who !== null) this.path(f, s.t, INK[f.who]);
    for (const w of [1, 0] as Who[]) {
      const at = { x: m ? m.spot(w) : 0, z: SPOT_Z }, body = s.figures[w], busy = w === who || s.both; if (!m || !body) continue;
      if (s.replay) { if (s.replay.who === w) this.strobe(s.replay.figures, at, s.hand, INK[w], s.replay.share); else this.figure(body, INK[w], 0.3, at, s.hand); continue; }
      this.follow(body, s.hand, now, INK[w], at, w ? this.hand2 : this.hand); this.figure(body, INK[w], busy ? 1 : 0.55, at, s.hand);
    }
    if (m && !s.replay) for (const w of [0, 1] as Who[]) this.ticks(s, m, w, s.both ? null : who);
    if (f) this.ball(f, s.t, f.who === null ? WHITE : INK[f.who], f.chance ? 1.45 : 1);
  }
  /** How long the rally has got, behind everything. */
  private rally(n: number, over: boolean) {
    const g = this.g, size = Math.min(this.h * 0.5, this.w * 0.3); g.font = `100 ${size}px ghost-body, sans-serif`; g.textAlign = "center"; g.textBaseline = "middle"; g.fillStyle = rgba(WHITE, over ? 0.2 : Math.min(0.2, 0.07 + n * 0.008)); g.fillText(String(n), this.w / 2, this.h * 0.47);
  }
  /** What one of the two has done with this swing: the rings round them, and the three names under their feet. */
  private ticks(s: PairScene, m: Live, w: Who, turn: Who | null) {
    const x = m.spot(w), f = m.incoming, mine = f?.to === w ? f : null, hints = s.hints[w], lit = s.lit[w], meet = { x: x - 0.62, y: MEET.y, z: SPOT_Z }, on = turn === null || turn === w, size = Math.max(11, Math.min(26, this.line * 8.5)), g = this.g;
    for (const p of PARTS) {
      const at = p === "front" ? meet : this.place(PLACES[p].u, PLACES[p].v, x), done = lit[p];
      if (done) this.ring(at, 0.17, INK[w], on ? 0.95 : 0.5, 2); else if (on && hints[p] > 0.03) this.ring(at, 0.17, GHOST, hints[p] * 0.9, 1.4);
    }
    if (!s.demo) PARTS.forEach((p, i) => {
      // The part that comes first in the swing is furthest from the front wall.
      const a = this.project({ x: x + 0.92 - i * 0.64, y: 0, z: 0.55 }), b = this.project({ x: x + 0.36 - i * 0.64, y: 0, z: 0.55 }), y = this.h * 0.875, done = lit[p], c = done ? INK[w] : done === false ? GHOST : WHITE, alpha = done === null ? (on ? 0.4 : 0.18) : on ? 1 : 0.75;
      g.beginPath(); g.moveTo(a.x, y); g.lineTo(b.x, y); this.stroke(c, alpha, done === null ? 1.2 : 2.6); g.font = `500 ${size}px ghost-mono, ui-monospace, monospace`; g.textAlign = "center"; g.textBaseline = "top"; g.fillStyle = rgba(c, alpha); g.fillText(["UP", "FRONT", "THROUGH"][i], (a.x + b.x) / 2, y + size * 0.55);
    });
    if (!mine) return;
    if (s.guide !== null) this.arm(s.guide, 0.75 * Math.max(...PARTS.map((p) => hints[p])), x);
    const left = mine.met - s.t, total = 950; if (left > total || left < -200) return; const u = Math.max(0, left / total);
    this.ring(meet, 0.17 + (mine.chance ? 1.05 : 0.75) * u, mine.chance ? INK[w] : WHITE, (0.2 + 0.8 * (1 - u) ** 1.3) * (left < 0 ? 1 + left / 200 : 1), (mine.chance ? 2 : 1.2) + 1.6 * (1 - u));
  }
  /** One swing as a row of pictures, the way movement was first photographed. */
  private strobe(figures: Figure[], at: { x: number; z: number }, hand: Hand, colour: string, share: number) {
    const n = figures.length, gap = 0.6, from = Math.min(6.95 - at.x, Math.max(at.x + ((n - 1) * gap) / 2, 0.9 + (n - 1) * gap) - at.x);
    figures.slice(0, Math.ceil(n * share)).forEach((f, i) => this.figure(f, colour, 0.28 + (0.72 * (i + 1)) / n, { x: at.x + from - i * gap, z: at.z }, hand));
  }

  /** The same, for two people: each in their own half of the picture. */
  outlines(points: [Point[] | null, Point[] | null], aspect: number, hands: [Hand | null, Hand | null]) {
    const g = this.g; g.setTransform(this.dpr, 0, 0, this.dpr, 0, 0); g.clearRect(0, 0, this.w, this.h); g.lineCap = "round";
    const h = Math.min(this.h, this.w / aspect), w = h * aspect, x = (this.w - w) / 2, y = (this.h - h) / 2;
    g.setLineDash([6, 10]); g.beginPath(); g.moveTo(this.w / 2, y + h * 0.34); g.lineTo(this.w / 2, y + h); this.stroke(WHITE, 0.5, 1); g.setLineDash([]);
    points.forEach((p, i) => { if (p) this.body(p, x + (i * w) / 2, y, w / 2, h, INK[i], hands[i]); });
  }

  /** Over the camera picture, while you find your place: your body as the game sees it. */
  outline(points: Point[] | null, aspect: number, hand: Hand) {
    const g = this.g; g.setTransform(this.dpr, 0, 0, this.dpr, 0, 0); g.clearRect(0, 0, this.w, this.h); g.lineCap = "round";
    const h = Math.min(this.h, this.w / aspect), w = h * aspect, x = (this.w - w) / 2, y = (this.h - h) / 2;
    if (points) this.body(points, x, y, w, h, YOU, hand);
  }
  private body(points: Point[], x: number, y: number, w: number, h: number, colour: string, hand: Hand | null) {
    const g = this.g, at = JOINTS.map((k) => ({ x: x + (1 - points[k].x) * w, y: y + points[k].y * h, on: (points[k].visibility ?? 1) > 0.4 })), wrist = hand ? wristOf(hand) : -1;
    for (const [a, b] of BONES) if (at[a].on && at[b].on) { g.beginPath(); g.moveTo(at[a].x, at[a].y); g.lineTo(at[b].x, at[b].y); this.stroke(colour, 0.95, 1.3); }
    at.forEach((p, i) => { if (!p.on) return; g.beginPath(); g.arc(p.x, p.y, this.line * (i === wrist ? 5 : 2.6), 0, Math.PI * 2); g.fillStyle = i === wrist ? rgba(colour, 1) : "#000"; g.fill(); this.stroke(colour, 1, 1); });
  }

  private trace(points: Vec[]) { const g = this.g; g.beginPath(); points.forEach((p, i) => { const q = this.project(p); if (i) g.lineTo(q.x, q.y); else g.moveTo(q.x, q.y); }); }
  private stroke(c: string, a: number, w = 1) { this.g.strokeStyle = rgba(c, a); this.g.lineWidth = this.line * w; this.g.stroke(); }
  private ring(at: Vec, r: number, c: string, a: number, w = 1, flat = false) { const q = this.project(at); this.g.beginPath(); this.g.ellipse(q.x, q.y, q.s * r, q.s * r * (flat ? 0.26 : 1), 0, 0, Math.PI * 2); this.stroke(c, a, w); }

  private room(open: boolean) {
    const L = COURT.long, W = COURT.wide, T = COURT.top, B = COURT.back, S = COURT.short, g = this.g, wall = (y: number): Vec[] => [{ x: 0, y, z: 0 }, { x: 0, y, z: W }];
    const lines: [Vec[], number][] = [
      [[{ x: 0, y: 0, z: 0 }, { x: L, y: 0, z: 0 }, { x: L, y: 0, z: W }, { x: 0, y: 0, z: W }, { x: 0, y: 0, z: 0 }], 0.34],
      [[{ x: 0, y: 0, z: W }, { x: 0, y: T, z: W }, { x: L, y: B, z: W }, { x: L, y: 0, z: W }], 0.2], [[{ x: 0, y: 0, z: 0 }, { x: 0, y: T, z: 0 }], 0.34],
      [wall(T), 0.34], [wall(COURT.service), 0.24], [wall(COURT.tin), 0.4],
      [[{ x: S, y: 0, z: 0 }, { x: S, y: 0, z: W }], 0.2], [[{ x: S, y: 0, z: W / 2 }, { x: L, y: 0, z: W / 2 }], 0.2],
    ];
    for (const [p, a] of lines) { this.trace(p); this.stroke(WHITE, a, 0.8); }
    // The tin, the one part of the front wall you must miss.
    this.trace([{ x: 0, y: 0, z: 0 }, { x: 0, y: COURT.tin, z: 0 }, { x: 0, y: COURT.tin, z: W }, { x: 0, y: 0, z: W }]); g.fillStyle = rgba(WHITE, 0.07); g.fill();
    // Room at the front: where a ball stopped short would die.
    if (open) { this.trace([{ x: 0, y: 0, z: 2.6 }, { x: 2.2, y: 0, z: 2.6 }, { x: 2.2, y: 0, z: W }, { x: 0, y: 0, z: W }]); g.closePath(); g.fillStyle = rgba(GHOST, 0.12); g.fill(); this.stroke(GHOST, 0.8, 1); }
  }

  private effects(now: number) {
    this.rings = this.rings.filter((r) => now - r.born < 560);
    for (const r of this.rings) { const u = (now - r.born) / 560; this.ring(r.at, r.big * (0.08 + 0.5 * (1 - (1 - u) ** 2.4)), r.colour, 1 - u, 1.4, r.flat); }
  }
  /** Your shot leaves its line behind until the other player answers. */
  private path(f: Flight, t: number, colour: string) {
    const to = Math.min(t, f.dead ? secondBounce(f) : f.met), pts: Vec[] = []; for (let at = f.start; at < to; at += 30) pts.push(ballAt(f, at)); pts.push(ballAt(f, to));
    if (pts.length > 1) { this.trace(pts); this.stroke(colour, 0.5, 1.1); }
  }

  private ball(f: Flight | LiveFlight, t: number, mine: string, big = 1) {
    const g = this.g, end = secondBounce(f), fade = t > end ? 1 - (t - end) / 500 : 1; if (fade <= 0) return;
    const at = ballAt(f, t), q = this.project(at), c = f.by === "you" ? mine : WHITE;
    for (let i = 1; i <= 8; i++) { const b = t - i * 14; if (b < f.start) break; const p = this.project(ballAt(f, b)); g.beginPath(); g.arc(p.x, p.y, p.s * 0.085 * big * (1 - i / 10), 0, Math.PI * 2); g.fillStyle = rgba(c, 0.22 * (1 - i / 9) * fade); g.fill(); }
    const s = this.project({ ...at, y: 0 }); g.beginPath(); g.ellipse(s.x, s.y, s.s * 0.12, s.s * 0.032, 0, 0, Math.PI * 2); this.stroke(WHITE, 0.35 * fade, 0.8);
    g.beginPath(); g.arc(q.x, q.y, Math.max(4, q.s * 0.088 * big), 0, Math.PI * 2); g.fillStyle = rgba(c, fade); g.fill();
  }

  /** The three places, as rings: cyan while they are still to do, orange once your hand has been there. */
  private places(scene: Scene, m: Match) {
    const f = m.incoming, t = scene.t;
    for (const p of PARTS) {
      const done = scene.lit[p], at = p === "front" ? MEET : this.place(PLACES[p].u, PLACES[p].v), show = scene.hints[p];
      if (p === "through" && m.short) continue;
      if (done) { this.ring(at, 0.17, YOU, 0.95, 2); continue; }
      if (show > 0.03 && (f || !m.flight || p === "through")) this.ring(at, 0.17, GHOST, show * (done === false ? 0.35 : 0.9), 1.4);
    }
    if (!f) return;
    // The ring that closes on the hitting place as the ball gets there.
    const left = f.met - t, total = 900; if (left > total || left < -200) return; const u = Math.max(0, left / total);
    this.ring(MEET, 0.17 + 0.75 * u, WHITE, (0.15 + 0.85 * (1 - u) ** 1.4) * (left < 0 ? 1 + left / 200 : 1), 1.2 + 1.6 * (1 - u));
  }

  /** The guide: one cyan arm and racket making the swing at the perfect time, over your own shoulders. */
  private arm(since: number, a: number, x = SPOT.x) {
    if (since < -1000 || since > 700 || a <= 0.03) return; const e = guideAt(since), fade = Math.min(1, (since + 1000) / 250, (700 - since) / 250) * a, s = this.dir === 1 ? -1 : 1;
    const shoulder = this.place(-0.08 - e.u * 0.1, 0, x), elbow = this.place(e.eu, e.ev, x), wrist = this.place(e.u, e.v, x), f = [[0, 0], [0, 0], [0, 0], [e.eu * s, -e.ev], [e.eu * s, -e.ev], [e.u * s, -e.v], [e.u * s, -e.v]].map(([x, y]) => ({ x, y, on: true }));
    this.trace([shoulder, elbow, wrist]); this.stroke(GHOST, fade, 1.5); this.racket(f, { x, z: SPOT.z }, this.dir === 1 ? "right" : "left", GHOST, fade);
  }

  private racket(f: Figure, at: { x: number; z: number }, hand: Hand, colour: string, a: number) {
    const w = f[wristOf(hand)], r = racketOf(f, hand), g = this.g, from = this.project(this.onCourt(w.x, w.y, at)), throat = this.project(this.onCourt(w.x + r.dx * 0.66, w.y + r.dy * 0.66, at)), head = this.project(this.onCourt(w.x + r.dx * 0.94, w.y + r.dy * 0.94, at));
    g.beginPath(); g.moveTo(from.x, from.y); g.lineTo(throat.x, throat.y); this.stroke(colour, a * 0.8, 1.1);
    g.beginPath(); g.ellipse(head.x, head.y, head.s * 0.145, head.s * 0.1, Math.atan2(head.y - from.y, head.x - from.x), 0, Math.PI * 2); this.stroke(colour, a * 0.9, 1.1);
  }

  private figure(f: Figure, colour: string, alpha: number, where: { x: number; z: number }, hand: Hand) {
    const g = this.g, at = f.map((p) => this.project(this.onCourt(p.x, p.y, where))), wrist = wristOf(hand);
    for (const [a, b] of BONES) { if (!f[a].on || !f[b].on) continue; g.beginPath(); g.moveTo(at[a].x, at[a].y); g.lineTo(at[b].x, at[b].y); this.stroke(colour, alpha * (a > 6 ? 0.6 : 0.9), a > 6 ? 1.1 : 1.5); }
    if (f[wrist].on) this.racket(f, where, hand, colour, alpha);
    f.forEach((p, i) => {
      if (!p.on) return; const q = at[i];
      if (i === 0) { g.beginPath(); g.ellipse(q.x, q.y, q.s * 0.095, q.s * 0.125, 0, 0, Math.PI * 2); g.fillStyle = "#000"; g.fill(); this.stroke(colour, alpha, 1.4); return; }
      g.beginPath(); g.arc(q.x, q.y, this.line * (i === wrist ? 3.6 : 2.1), 0, Math.PI * 2); g.fillStyle = i === wrist ? rgba(colour, alpha) : "#000"; g.fill(); this.stroke(colour, alpha, 1);
    });
  }

  /** The light your hand leaves behind it. */
  private follow(f: Figure, hand: Hand, now: number, colour: string, where: { x: number; z: number } = SPOT, trail = this.hand) {
    const w = f[wristOf(hand)], r = racketOf(f, hand), life = 420; if (w.on) trail.push({ t: now, at: this.onCourt(w.x, w.y, where), tip: this.onCourt(r.x, r.y, where) });
    while (trail.length && now - trail[0].t > life) trail.shift();
    for (const [key, width] of [["at", 2.6], ["tip", 1.2]] as const) for (let i = 1; i < trail.length - 1; i++) {
      const a = this.project(trail[i - 1][key]), b = this.project(trail[i][key]), c = this.project(trail[i + 1][key]), g = this.g, u = 1 - (now - trail[i].t) / life;
      g.beginPath(); g.moveTo((a.x + b.x) / 2, (a.y + b.y) / 2); g.quadraticCurveTo(b.x, b.y, (b.x + c.x) / 2, (b.y + c.y) / 2); this.stroke(colour, u ** 1.4 * (key === "at" ? 1 : 0.6), width * (0.3 + 0.7 * u));
    }
  }

  /** Both players' swings, one above the other. */
  exposures(who: { paths: Path[]; hand: Hand; fix: Part | null }[], share = 1) {
    this.blank(); const side = this.w > this.h * 1.15, n = who.length; who.forEach((p, i) => this.exposure(p.paths, p.hand, share, p.fix, `Player ${i + 1}'s`, INK[i], side ? { x: (i * this.w) / n, y: 0, w: this.w / n, h: this.h } : { x: 0, y: (i * this.h) / n, w: this.w, h: this.h / n }));
  }
  /** Every swing as one long exposure, over the guide's path: what you did and what to do, on one picture. */
  exposure(paths: Path[], hand: Hand, share = 1, fix: Part | null = null, whose = "Your", colour = YOU, box: { x: number; y: number; w: number; h: number } | null = null) {
    if (!box) this.blank(); const { x: left0, y: top0, w: bw, h: bh } = box ?? { x: 0, y: 0, w: this.w, h: this.h };
    const g = this.g, s = Math.min(bw / 3.1, bh / (box ? 2.8 : 2.5)), d = hand === "right" ? -1 : 1, mid = left0 + bw / 2, X = (u: number) => mid + (u - 0.05) * d * s, Y = (v: number) => top0 + bh * (box ? 0.46 : 0.5) - (v + 0.3) * s, some = paths.slice(0, Math.ceil(paths.length * share));
    const run = (pts: { u: number; v: number }[]) => { g.beginPath(); pts.forEach((p, i) => { if (!i) g.moveTo(X(p.u), Y(p.v)); else if (i < pts.length - 1) g.quadraticCurveTo(X(p.u), Y(p.v), (X(p.u) + X(pts[i + 1].u)) / 2, (Y(p.v) + Y(pts[i + 1].v)) / 2); else g.lineTo(X(p.u), Y(p.v)); }); };
    // A standing body, so the paths have somewhere to be.
    g.beginPath(); g.ellipse(X(0), Y(0.46), s * 0.17, s * 0.23, 0, 0, Math.PI * 2); this.stroke(WHITE, 0.3, 0.9);
    g.beginPath(); g.moveTo(X(-0.3), Y(0)); g.lineTo(X(0.3), Y(0)); g.lineTo(X(0.18), Y(-1)); g.lineTo(X(-0.18), Y(-1)); g.closePath(); this.stroke(WHITE, 0.3, 0.9);
    for (const p of some) { run(p.points); this.stroke(colour, p.clean ? 0.62 : 0.34, 1.3); }
    run(GUIDE.filter((k) => k[0] >= -250 && k[0] <= 330).flatMap((k, i, all) => (i < all.length - 1 ? [0, 0.34, 0.67].map((w) => guideAt(k[0] + (all[i + 1][0] - k[0]) * w)) : [guideAt(k[0])]))); this.stroke(GHOST, 1, 2);
    const size = Math.max(12, Math.min(20, bw / 42)); g.font = `500 ${size}px ghost-mono, ui-monospace, monospace`; g.textBaseline = "middle";
    for (const [p, name] of [["up", "HAND UP"], ["front", "IN FRONT"], ["through", "THROUGH"]] as const) {
      const { u, v } = PLACES[p], left = (u < 0) === (d === 1), below = p === "front"; g.beginPath(); g.arc(X(u), Y(v), s * 0.1, 0, Math.PI * 2); this.stroke(GHOST, 1, fix === p ? 3 : 1.4);
      g.fillStyle = rgba(GHOST, fix === null || fix === p ? 1 : 0.6); g.textAlign = below ? "center" : left ? "right" : "left"; g.fillText(name, X(u) + (below ? 0 : left ? -1 : 1) * s * 0.16, Y(v) + (below ? s * 0.22 : 0));
    }
    const y = top0 + bh * (box ? 0.46 : 0.5) + s * 1.12; g.textAlign = "center"; if (paths.length) { g.fillStyle = rgba(colour, 1); g.fillText(`${whose} ${paths.length} swings`.toUpperCase(), mid, y); } g.fillStyle = rgba(GHOST, 1); g.fillText("THE GUIDE SWING", mid, y + size * 1.6);
  }
}
