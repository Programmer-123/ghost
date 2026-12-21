/**
 * A take is one finished round, kept so that somebody can race it: your own best, the last player's, or a friend's.
 * A friend's take travels inside the link, after the "#", so it never reaches a server. It holds a name, the score and
 * where and when each ball landed. It never holds video or body positions; those stay on the device that made them.
 */
import { COURT, PACES, random, Rally, tileCentre, AIM_MS, PLAIN, type PaceId, type Spot } from "./rally";
import type { Hand } from "./swing";

export interface Shot { t: number; x: number; y: number; gain: number }
export interface Take {
  day: number;
  pace: PaceId;
  hand: Hand;
  name: string;
  score: number;
  wall: number;
  shots: Shot[];
  /** Body positions through the round, for your own ghost only (see figure.ts). */
  motion?: string;
  /** Set on the computer's own ghost, so the screen can say so. */
  house?: boolean;
}

const PACE_IDS: PaceId[] = ["gentle", "club", "fast"];
const VERSION = 1, STEP = 40, MAX_SHOTS = 90, MAX_NAME = 14, MAX_ROUND = 66_000;

/** Letters, numbers, spaces and simple marks. Names from a link are shown as text only, never as markup. */
export const cleanName = (s: string) => [...s.normalize("NFC").replace(/[^\p{L}\p{M}\p{N} .'’-]/gu, "").replace(/\s+/g, " ").trim()].slice(0, MAX_NAME).join("");

export const scoreAt = (take: Take, t: number) => { let s = 0; for (const shot of take.shots) { if (shot.t > t) break; s += shot.gain; } return s; };

export function pack(take: Take): string {
  const out: number[] = [VERSION, PACE_IDS.indexOf(take.pace) | (take.hand === "left" ? 4 : 0), take.day >> 8 & 255, take.day & 255, Math.min(255, take.wall)];
  const name = new TextEncoder().encode(cleanName(take.name));
  out.push(name.length, ...name);
  const shots = take.shots.slice(0, MAX_SHOTS);
  out.push(shots.length);
  let clock = 0;
  for (const s of shots) {
    const at = Math.max(clock, Math.round(s.t / STEP));
    varint(out, at - clock); clock = at;
    out.push(Math.round((s.x / COURT.width + 0.5) * 255) & 255, Math.round((s.y / COURT.top) * 255) & 255);
    varint(out, Math.round(s.gain / 10));
  }
  out.push(check(out));
  return btoa(String.fromCharCode(...out)).replace(/\+/g, "-").replace(/\//g, "_").replace(/=+$/, "");
}

/** Reads a link's take, or null when it is damaged or not one of ours. Anyone can write a link, so trust nothing. */
export function unpack(text: string): Take | null {
  try {
    if (!/^[\w-]{12,1200}$/.test(text)) return null;
    const bytes = Uint8Array.from(atob(text.replace(/-/g, "+").replace(/_/g, "/")), (c) => c.charCodeAt(0));
    if (bytes[0] !== VERSION || check(bytes.subarray(0, -1)) !== bytes[bytes.length - 1]) return null;
    let i = 1;
    const byte = () => { if (i >= bytes.length - 1) throw new Error("short"); return bytes[i++]; };
    const long = () => { let v = 0; for (let shift = 0; shift < 28; shift += 7) { const b = byte(); v += (b & 127) * 2 ** shift; if (b < 128) return v; } throw new Error("long"); };
    const flags = byte(), day = byte() * 256 + byte(), wall = byte(), pace = PACE_IDS[flags & 3];
    if (!pace || wall < 1) return null;
    const size = byte(); if (size > MAX_NAME * 4) return null;
    const name = cleanName(new TextDecoder().decode(Uint8Array.from({ length: size }, byte)));
    const n = byte(); if (n > MAX_SHOTS) return null;
    const shots: Shot[] = []; let clock = 0;
    for (let k = 0; k < n; k++) {
      clock += long();
      shots.push({ t: clock * STEP, x: (byte() / 255 - 0.5) * COURT.width, y: (byte() / 255) * COURT.top, gain: long() * 10 });
    }
    if (clock * STEP > MAX_ROUND || i !== bytes.length - 1) return null;
    return { day, pace, hand: flags & 4 ? "left" : "right", name, wall, shots, score: shots.reduce((s, x) => s + x.gain, 0) };
  } catch { return null; }
}

function varint(out: number[], v: number) { v = Math.max(0, Math.round(v)); while (v > 127) { out.push((v & 127) | 128); v = Math.floor(v / 128); } out.push(v); }
function check(bytes: ArrayLike<number>) { let h = 7; for (let i = 0; i < bytes.length; i++) h = (h * 31 + bytes[i]) & 0xffffff; return h & 255; }

/** What the computer's ghost aims to score: a little above a first try, by the bots in rally.test.ts. */
const HOUSE: Record<PaceId, number> = { gentle: 5000, club: 6000, fast: 7000 };
/** The computer's ghost, for a first round: an uneven beginner on the same wall by the same rules, equally good daily. */
export function houseTake(day: number, pace: PaceId): Take {
  const tries = Array.from({ length: 8 }, (_, i) => houseRound(day, pace, i));
  return tries.reduce((a, b) => (Math.abs(b.score - HOUSE[pace]) < Math.abs(a.score - HOUSE[pace]) ? b : a));
}
function houseRound(day: number, pace: PaceId, n: number): Take {
  const rally = new Rally({ day, pace, hand: "right" }), rnd = random(day * 131 + n * 17 + PACE_IDS.indexOf(pace));
  const bell = () => Math.sqrt(-2 * Math.log(1 - rnd())) * Math.cos(2 * Math.PI * rnd());
  const shots: Shot[] = [];
  let ball: unknown = null, plan: { at: number; height: number } | null = null;
  for (let t = 0; !rally.over; t += 20) {
    for (const e of rally.update(t)) {
      if (e.kind === "wall") shots.push({ t: e.t, x: e.at.x, y: e.at.y, gain: e.points });
      else if (e.kind === "clear") shots[shots.length - 1].gain += e.points;
    }
    if (rally.ball?.phase === "in" && ball !== rally.ball) {
      ball = rally.ball;
      const tile = tileCentre(rally.standing[Math.floor(rnd() * rally.standing.length)]);
      plan = rnd() < 0.24 ? null : { at: rally.ball.end + (tile.x / (COURT.width / 2)) * AIM_MS * rally.ball.side + bell() * 150, height: PLAIN.height + bell() * 0.4 };
    }
    if (plan && t >= plan.at + 120) { rally.swing(plan); rally.delay(t); plan = null; }
  }
  return { day, pace, hand: "right", name: "House ghost", house: true, score: rally.score, wall: rally.wall, shots };
}

export const isPace = (s: unknown): s is PaceId => typeof s === "string" && s in PACES;
export type { Spot };
