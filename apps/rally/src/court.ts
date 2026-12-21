/**
 * Draws the court in the Ghost look (components/ghost/DESIGN.md): black, fine lines, light as the only decoration.
 * Orange is what you did, cyan is the ghost, white is everything else. It draws what it is told and decides nothing.
 * Lines are a little heavier than on Ghost's pages, because you read this from two or three metres away.
 */
import { BONES, JOINTS, wristOf, type Figure } from "./figure";
import { COURT, TILE, ballAt, tileCentre, type Ball, type Rally, type Spot, type Tile } from "./rally";
import type { Hand, Point } from "./swing";

export const YOU = "255,138,61", GHOST = "91,231,240", WHITE = "237,239,245";
const rgba = (c: string, a: number) => `rgba(${c},${Math.max(0, Math.min(1, a)).toFixed(3)})`;
const CAMERA = { z: 9.9, y: 1.75 };
/** Where the top of the front wall sits, as a share of the screen's height. */
const TOP = { tall: 0.27, wide: 0.155 };
/** A torso length on court, and the height of the shoulders (m). */
const TORSO = 0.5, SHOULDER = 1.45;
export interface Vec { x: number; y: number; z: number }

export interface Scene {
  t: number;
  rally: Rally | null;
  hand: Hand;
  you: Figure | null;
  /** Recent places of your hand on court, oldest first. */
  trail: { t: number; at: Vec }[];
  ghost: Figure | null;
  /** 0 to 1: how much of the ball cue to show. */
  cue: number;
  /** On the opening page the computer plays alone, so everything of "yours" is drawn in the ghost's colour. */
  demo?: boolean;
}

interface Shard { x: number; y: number; vx: number; vy: number; a: number; va: number; len: number; born: number }
interface Trail { points: Vec[]; colour: string; born: number; life: number; width: number }
interface Ring { at: Vec; colour: string; born: number; big: number }
interface Word { text: string; at: Vec; colour: string; born: number; size: number }

/** Where a joint of yours stands on court, or of the ghost's, which plays beside you on your other side. */
export const onCourt = (x: number, y: number, ghostAt = 0): Vec => ({ x: x * TORSO - ghostAt, y: SHOULDER - y * TORSO, z: ghostAt ? COURT.player - 0.9 : COURT.player });

export class Court {
  private g: CanvasRenderingContext2D;
  w = 0; h = 0; private f = 1; private cx = 0; private cy = 0; private line = 1; private dpr = 1;
  private shards: Shard[] = []; private trails: Trail[] = []; private rings: Ring[] = []; private words: Word[] = [];
  private bump: { at: Spot; born: number } | null = null;
  private mine = YOU;
  calm = false;
  /** How far to your side the ghost stands (m): closer on a tall screen, where there is less room. */
  apart = 1.75;

  constructor(private canvas: HTMLCanvasElement) { this.g = canvas.getContext("2d")!; this.resize(); }

  resize() {
    this.dpr = Math.min(2, window.devicePixelRatio || 1);
    this.fit(this.canvas.clientWidth || innerWidth, this.canvas.clientHeight || innerHeight);
    this.canvas.width = Math.round(this.w * this.dpr); this.canvas.height = Math.round(this.h * this.dpr);
  }
  private fit(w: number, h: number) {
    this.w = w; this.h = h;
    const tall = h > w; this.apart = tall ? 1.2 : 1.75;
    this.f = Math.min((w * (tall ? 0.94 : 0.62) * CAMERA.z) / COURT.width, (h * 0.56 * CAMERA.z) / COURT.top);
    this.cx = w / 2; this.cy = h * (tall ? TOP.tall : TOP.wide) + ((COURT.top - CAMERA.y) * this.f) / CAMERA.z;
    this.line = Math.max(1, Math.min(w, h) / 560);
  }

  project(p: Vec) { const s = this.f / Math.max(0.3, CAMERA.z - p.z); return { x: this.cx + p.x * s, y: this.cy + (CAMERA.y - p.y) * s, s }; }

  // ---- Things that happen ----
  shot(points: Vec[], who: "you" | "ghost", power = false, now = performance.now()) { this.trails.push({ points, colour: who === "you" ? YOU : GHOST, born: now, life: who === "you" ? 1100 : 900, width: power ? 3 : who === "you" ? 1.8 : 1.2 }); }
  impact(at: Spot, who: "you" | "ghost", big = 1, now = performance.now()) { this.rings.push({ at: { ...at, z: 0 }, colour: who === "you" ? YOU : GHOST, born: now, big }); if (who === "you") this.bump = { at, born: now }; }
  say(text: string, at: Vec, colour = WHITE, size = 1, now = performance.now()) { this.words.push({ text, at, colour, born: now, size }); }
  smash(tile: Tile, from: Spot, now = performance.now()) {
    if (this.calm) return;
    const c = tileCentre(tile), hw = TILE.w * 0.45, hh = TILE.h * 0.45;
    const edges = [[0, -hh, hw, 0], [0, hh, hw, 0], [-hw, 0, hh, Math.PI / 2], [hw, 0, hh, Math.PI / 2]];
    for (const [ex, ey, half, a] of edges) for (const k of [-0.5, 0.5]) {
      const x = c.x + ex + Math.cos(a) * half * k, y = c.y + ey + Math.sin(a) * half * k, dx = x - from.x, dy = y - from.y, d = Math.hypot(dx, dy) + 0.2;
      this.shards.push({ x, y, vx: (dx / d) * (1.6 + Math.random() * 1.6), vy: (dy / d) * (1.4 + Math.random() * 1.6) + 1, a, va: (Math.random() - 0.5) * 9, len: half * 0.95, born: now });
    }
  }
  /** The swing's exact time came in just after the ball left: bend its trail to where it is really going. */
  bend(points: Vec[]) { const t = this.trails.findLast((x) => x.colour === YOU); if (t) t.points = points; }
  clearEffects() { this.shards = []; this.trails = []; this.rings = []; this.words = []; }

  // ---- Drawing ----
  draw(scene: Scene, now = performance.now()) {
    const g = this.g; g.setTransform(this.dpr, 0, 0, this.dpr, 0, 0); g.fillStyle = "#000"; g.fillRect(0, 0, this.w, this.h);
    g.lineCap = "round"; g.lineJoin = "round";
    this.mine = scene.demo ? GHOST : YOU;
    this.room();
    if (scene.rally) this.tiles(scene.rally, now);
    this.effects(now);
    if (scene.ghost) this.figure(scene.ghost, GHOST, 0.62, scene.hand === "right" ? this.apart : -this.apart, scene.hand);
    const ball = scene.rally?.ball;
    if (ball && scene.cue > 0 && ball.phase === "in") this.cue(ball, scene.t, scene.cue);
    if (scene.you) this.figure(scene.you, this.mine, 0.95, 0, scene.hand);
    this.handTrail(scene.trail, now);
    if (ball) this.ball(ball, scene.t);
  }

  blank() { const g = this.g; g.setTransform(this.dpr, 0, 0, this.dpr, 0, 0); g.fillStyle = "#000"; g.fillRect(0, 0, this.w, this.h); }

  /** Over the camera picture, while you find your place: your body as the game sees it. */
  outline(points: Point[] | null, aspect: number, hand: Hand) {
    const g = this.g; g.setTransform(this.dpr, 0, 0, this.dpr, 0, 0); g.clearRect(0, 0, this.w, this.h); g.lineCap = "round";
    const h = Math.min(this.h, this.w / aspect), w = h * aspect, x = (this.w - w) / 2, y = (this.h - h) / 2;
    if (!points) return;
    const at = JOINTS.map((k) => ({ x: x + (1 - points[k].x) * w, y: y + points[k].y * h, on: (points[k].visibility ?? 1) > 0.4 }));
    for (const [a, b] of BONES) if (at[a].on && at[b].on) { g.beginPath(); g.moveTo(at[a].x, at[a].y); g.lineTo(at[b].x, at[b].y); this.stroke(YOU, 0.95, 1.3); }
    at.forEach((p, i) => { if (!p.on) return; g.beginPath(); g.arc(p.x, p.y, this.line * (i === wristOf(hand) ? 4.4 : 2.6), 0, Math.PI * 2); g.fillStyle = "#000"; g.fill(); this.stroke(YOU, 1, 1); });
  }

  private path(points: Vec[], close = false) { const g = this.g; g.beginPath(); points.forEach((p, i) => { const q = this.project(p); if (i) g.lineTo(q.x, q.y); else g.moveTo(q.x, q.y); }); if (close) g.closePath(); }
  private stroke(c: string, a: number, w = 1) { this.g.strokeStyle = rgba(c, a); this.g.lineWidth = this.line * w; this.g.stroke(); }

  private room() {
    const W = COURT.width / 2, D = COURT.depth - 0.5, lines: [Vec[], number][] = [
      [[{ x: -W, y: 0, z: D }, { x: -W, y: 0, z: 0 }, { x: W, y: 0, z: 0 }, { x: W, y: 0, z: D }], 0.34],
      [[{ x: -W, y: 0, z: 0 }, { x: -W, y: COURT.top, z: 0 }, { x: W, y: COURT.top, z: 0 }, { x: W, y: 0, z: 0 }], 0.34],
      [[{ x: -W, y: COURT.top, z: 0 }, { x: -W, y: 2.13, z: D }], 0.2], [[{ x: W, y: COURT.top, z: 0 }, { x: W, y: 2.13, z: D }], 0.2],
      [[{ x: -W, y: COURT.tin, z: 0 }, { x: W, y: COURT.tin, z: 0 }], 0.34],
      [[{ x: -W, y: 0, z: 5.49 }, { x: W, y: 0, z: 5.49 }], 0.16], [[{ x: 0, y: 0, z: 5.49 }, { x: 0, y: 0, z: D }], 0.16],
    ];
    for (const [p, a] of lines) { this.path(p); this.stroke(WHITE, a, 0.8); }
  }

  private tiles(rally: Rally, now: number) {
    const g = this.g, wave = this.bump && !this.calm ? (now - this.bump.born) / 380 : 2;
    for (const tile of rally.tiles) {
      if (!tile.left) continue;
      const c = tileCentre(tile), lit = tile === rally.bonus;
      // A hit pushes a small wave through the wall.
      let push = 0;
      if (wave < 1 && this.bump) { const d = Math.hypot(c.x - this.bump.at.x, c.y - this.bump.at.y); push = 0.1 * Math.sin(Math.PI * Math.max(0, Math.min(1, wave * 1.8 - d / 5))) * (1 - wave); }
      const box = (inset: number) => { const w = TILE.w / 2 - inset, h = TILE.h / 2 - inset, z = -push * 6; this.path([{ x: c.x - w, y: c.y - h, z }, { x: c.x + w, y: c.y - h, z }, { x: c.x + w, y: c.y + h, z }, { x: c.x - w, y: c.y + h, z }], true); };
      box(0.045);
      g.fillStyle = rgba(WHITE, lit ? 0.86 : tile.hard && tile.left === 2 ? 0.17 : 0.07); g.fill(); this.stroke(WHITE, lit ? 1 : 0.7, 1);
      if (tile.hard) {
        if (tile.left === 2) { box(0.13); this.stroke(lit ? "0,0,0" : WHITE, 0.7, 1); }
        else { this.path([{ x: c.x - 0.36, y: c.y + 0.12, z: 0 }, { x: c.x - 0.08, y: c.y - 0.08, z: 0 }, { x: c.x + 0.06, y: c.y + 0.14, z: 0 }, { x: c.x + 0.36, y: c.y - 0.16, z: 0 }]); this.stroke(lit ? "0,0,0" : WHITE, 0.7, 1); }
      }
      if (lit) { for (const [dx, dy] of [[0.13, 0], [0, 0.13]]) { this.path([{ x: c.x - dx, y: c.y - dy, z: 0 }, { x: c.x + dx, y: c.y + dy, z: 0 }]); this.stroke("0,0,0", 0.9, 1.4); } }
    }
  }

  private effects(now: number) {
    const g = this.g;
    this.trails = this.trails.filter((t) => now - t.born < t.life);
    for (const t of this.trails) {
      const u = (now - t.born) / t.life, head = Math.min(1, u * 3.2), n = t.points.length, upto = Math.max(1, Math.ceil(head * (n - 1)));
      for (let i = 1; i <= upto; i++) { this.path([t.points[i - 1], t.points[i]]); this.stroke(t.colour, (0.25 + 0.75 * (i / n)) * (1 - u) ** 1.2, t.width); }
    }
    this.rings = this.rings.filter((r) => now - r.born < 620);
    for (const r of this.rings) { const u = (now - r.born) / 620, q = this.project(r.at); g.beginPath(); g.arc(q.x, q.y, q.s * r.big * (0.1 + 0.75 * (1 - (1 - u) ** 2.4)), 0, Math.PI * 2); this.stroke(r.colour, 1 - u, 1.4); }
    this.shards = this.shards.filter((s) => now - s.born < 850);
    for (const s of this.shards) {
      const dt = (now - s.born) / 1000, x = s.x + s.vx * dt, y = s.y + s.vy * dt - 4.9 * dt * dt, a = s.a + s.va * dt, dx = Math.cos(a) * s.len / 2, dy = Math.sin(a) * s.len / 2, z = dt * 1.8;
      this.path([{ x: x - dx, y: y - dy, z }, { x: x + dx, y: y + dy, z }]); this.stroke(WHITE, 1 - dt / 0.85, 1.1);
    }
    this.words = this.words.filter((w) => now - w.born < 1000);
    g.textAlign = "center"; g.textBaseline = "middle";
    for (const w of this.words) {
      const u = (now - w.born) / 1000, q = this.project(w.at), size = Math.max(15, this.h * 0.034 * w.size);
      g.font = `500 ${size}px ghost-mono, ui-monospace, monospace`; g.fillStyle = rgba(w.colour, u < 0.6 ? 1 : (1 - u) / 0.4); g.fillText(w.text, q.x, q.y - size * (0.4 + u * 0.9));
    }
  }

  private cue(ball: Ball, t: number, strength: number) {
    const left = ball.end - t, total = Math.min(1000, (ball.end - ball.start) * 0.62), g = this.g;
    const q = this.project({ ...ball.to, z: COURT.player }), rest = 0.13 * q.s;
    if (left > total || left < -230) return;
    const u = Math.max(0, left / total), near = 1 - u;
    g.beginPath(); g.arc(q.x, q.y, rest, 0, Math.PI * 2); this.stroke(WHITE, 0.55 * strength, 1);
    if (left >= 0) { g.beginPath(); g.arc(q.x, q.y, rest + u * 0.85 * q.s, 0, Math.PI * 2); this.stroke(WHITE, (0.2 + 0.8 * near ** 1.5) * strength, 1.2 + near * 1.6); }
    else { g.beginPath(); g.arc(q.x, q.y, rest, 0, Math.PI * 2); this.stroke(WHITE, (1 + left / 230) * strength, 2.8); }
  }

  private ball(ball: Ball, t: number) {
    const g = this.g, late = ball.phase === "in" ? t - ball.end : 0; if (late > 520) return;
    const at = ballAt(ball, t), q = this.project(at), fade = late > 230 ? 1 - (late - 230) / 290 : 1, c = ball.phase === "out" ? this.mine : WHITE;
    for (let i = 1; i <= 7; i++) {
      const b = t - i * 16; if (b < ball.start) break;
      const p = this.project(ballAt(ball, b)); g.beginPath(); g.arc(p.x, p.y, p.s * 0.07 * (1 - i / 9), 0, Math.PI * 2); g.fillStyle = rgba(c, 0.2 * (1 - i / 8) * fade); g.fill();
    }
    if (ball.phase === "in") { const s = this.project({ x: at.x, y: 0, z: at.z }); g.beginPath(); g.ellipse(s.x, s.y, s.s * 0.1, s.s * 0.03, 0, 0, Math.PI * 2); this.stroke(WHITE, 0.3 * fade, 0.8); }
    g.beginPath(); g.arc(q.x, q.y, Math.max(3, q.s * (ball.power ? 0.095 : 0.07)), 0, Math.PI * 2); g.fillStyle = rgba(ball.power ? "255,255,255" : c, fade); g.fill();
    if (ball.power) { g.beginPath(); g.arc(q.x, q.y, q.s * 0.17, 0, Math.PI * 2); this.stroke(this.mine, 0.9, 1.4); }
  }

  figure(f: Figure, colour: string, alpha: number, ghostAt: number, hand: Hand) {
    const g = this.g, at = f.map((p) => this.project(onCourt(p.x, p.y, ghostAt)));
    for (const [a, b] of BONES) {
      if (!f[a].on || !f[b].on) continue;
      g.beginPath(); g.moveTo(at[a].x, at[a].y); g.lineTo(at[b].x, at[b].y); this.stroke(colour, alpha * (a > 6 ? 0.55 : 0.85), 1.1);
    }
    f.forEach((p, i) => {
      if (!p.on) return; const q = at[i];
      if (i === 0) { g.beginPath(); g.ellipse(q.x, q.y, q.s * 0.095, q.s * 0.125, 0, 0, Math.PI * 2); g.fillStyle = "#000"; g.fill(); this.stroke(colour, alpha, 1.1); return; }
      const wrist = i === wristOf(hand);
      g.beginPath(); g.arc(q.x, q.y, this.line * (wrist ? 4.4 : 2.2), 0, Math.PI * 2); g.fillStyle = wrist ? rgba(colour, alpha) : "#000"; g.fill(); this.stroke(colour, alpha, 0.9);
    });
  }

  private handTrail(trail: Scene["trail"], now: number) {
    const life = 520, pts = trail.filter((p) => now - p.t < life); if (pts.length < 3) return;
    // Join the camera's samples with curves; the light is brightest at the hand.
    for (let i = 1; i < pts.length - 1; i++) {
      const a = this.project(pts[i - 1].at), b = this.project(pts[i].at), c = this.project(pts[i + 1].at), g = this.g, u = 1 - (now - pts[i].t) / life;
      g.beginPath(); g.moveTo((a.x + b.x) / 2, (a.y + b.y) / 2); g.quadraticCurveTo(b.x, b.y, (b.x + c.x) / 2, (b.y + c.y) / 2); this.stroke(this.mine, u ** 1.3, 0.8 + 2.6 * u);
    }
  }

  exposureHere(shots: Vec[][], sweeps: Vec[][], ghost: Vec[][], share: number) { this.exposure(this.g, this.w, this.h, shots, sweeps, ghost, share, this.h > this.w ? TOP.tall : TOP.wide); }
  /** The whole round as one long exposure: every shot and every sweep of the hand, on one frame. */
  exposure(g: CanvasRenderingContext2D, w: number, h: number, shots: Vec[][], sweeps: Vec[][], ghost: Vec[][], share = 1, top = 0.13) {
    const keep = [this.g, this.w, this.h, this.f, this.cx, this.cy, this.line] as const;
    this.g = g; this.fit(w, h); this.cy += (top - (h > w ? TOP.tall : TOP.wide)) * h; g.lineCap = "round"; g.lineJoin = "round";
    this.room();
    const some = <T,>(list: T[]) => list.slice(0, Math.ceil(list.length * share));
    for (const p of some(ghost)) { this.path(p); this.stroke(GHOST, 0.24, 0.9); }
    for (const p of some(sweeps)) { this.path(p); this.stroke(YOU, 0.16, 0.8); }
    for (const p of some(shots)) { this.path(p); this.stroke(YOU, 0.62, 1.1); const q = this.project(p[p.length - 1]); g.beginPath(); g.arc(q.x, q.y, this.line * 3, 0, Math.PI * 2); this.stroke(YOU, 0.9, 1); }
    [this.g, this.w, this.h, this.f, this.cx, this.cy, this.line] = keep;
  }
}

/** The points of a shot's flight, for its trail. */
export function flight(from: Vec, to: Spot, steps = 14): Vec[] {
  return Array.from({ length: steps + 1 }, (_, i) => { const v = i / steps; return { x: from.x + (to.x - from.x) * v, y: from.y + (to.y - from.y) * v + 0.7 * v * (1 - v), z: from.z * (1 - v) }; });
}
