// What a watch on the hitting wrist felt: the knock of each hit, and how fast the arm was going just before it. Reads
// what the Sensor Logger app saves (a .zip or a .csv). It writes two kinds of watch file: the full motion, with how
// fast the wrist turns, or the plain accelerometer when that is all that was switched on. The knock rule is the one
// services/wrist/accel_check.py uses, which was checked against sound on a real session on 11 December 2026.
//
// Every number here is MEASURED by the watch. It says nothing about the racket or the ball.

import { RISE_HZ, middle, type Heard } from "./impacts";
import { unzip } from "./zip";

export type Knock = {
  /** ms since 1970, by the watch. */
  at: number;
  /** The fastest the wrist turned just before it, degrees a second, when the file has it. */
  turn: number | null;
  /** The hardest the wrist was pulled just before it, g. */
  pull: number;
};
export type Watch = {
  knocks: Knock[];
  /** ms since 1970 of the first sample, and how long it ran, s. */
  from: number;
  seconds: number;
  /** Samples a second. */
  hz: number;
  turning: boolean;
};

const KNOCK_GPS = 300;
const KNOCK_SHARE = 0.995;
const KNOCK_GAP_S = 0.5;
/** The arm's speed is read over this long before the knock, s, leaving out the knock's own sample. */
const BEFORE_S = 0.15;
const G = 9.80665;

const key = (s: string) => s.toLowerCase().replace(/[^a-z0-9]/g, "").replace(/^(wristmotion|watchmotion|watch)(?=.)/, "");
const isMotion = (name: string) => /^(wristmotion|watchmotion|watchdevicemotion)/.test(name.toLowerCase().replace(/[^a-z0-9]/g, ""));
const isPull = (name: string) => /^watch(accelerometer|useracceleration|totalacceleration)/.test(name.toLowerCase().replace(/[^a-z0-9]/g, ""));
const isCsv = (name: string) => name.toLowerCase().endsWith(".csv");

/** Columns of numbers out of a CSV, by the names wanted. Missing ones come back null. */
function columns(text: string, wanted: Record<string, readonly string[]>): Record<string, Float64Array | null> {
  const end = text.indexOf("\n");
  const names = text.slice(0, end < 0 ? text.length : end).trim().split(",").map(key);
  const at = Object.entries(wanted).map(([k, any]) => [k, names.findIndex((n) => any.includes(n))] as const);
  const rows: number[][] = [];
  let from = end + 1;
  while (end >= 0 && from < text.length) {
    let to = text.indexOf("\n", from);
    if (to < 0) to = text.length;
    const cells = text.slice(from, to).split(",");
    if (cells.length >= names.length) rows.push(at.map(([, i]) => (i < 0 ? NaN : Number(cells[i]))));
    from = to + 1;
  }
  return Object.fromEntries(at.map(([k, i], j) => [k, i < 0 ? null : Float64Array.from(rows, (r) => r[j])]));
}

/** The watch's own CSV: the full motion when it is there, or the accelerometer alone. */
export function readWatch(text: string): Watch | null {
  const c = columns(text, {
    t: ["time"],
    ax: ["accelerationx", "useraccelerationx", "accx", "x"], ay: ["accelerationy", "useraccelerationy", "accy", "y"], az: ["accelerationz", "useraccelerationz", "accz", "z"],
    gx: ["gravityx"], gy: ["gravityy"], gz: ["gravityz"],
    rx: ["rotationratex", "gyrox"], ry: ["rotationratey", "gyroy"], rz: ["rotationratez", "gyroz"],
  });
  if (!c.t || !c.ax || !c.ay || !c.az) return null;
  // In time order, with anything unreadable left out.
  const order = Array.from(c.t.keys()).filter((i) => [c.t, c.ax, c.ay, c.az].every((v) => Number.isFinite(v![i]))).sort((i, j) => c.t![i] - c.t![j]);
  if (order.length < 100) return null;
  const long = (x: Float64Array | null, y: Float64Array | null, z: Float64Array | null) => (x && y && z ? Float64Array.from(order, (i) => Math.hypot(x[i], y[i], z[i])) : null);
  const t = Float64Array.from(order, (i) => c.t![i] / 1e6); // nanoseconds to ms
  const gaps = Float64Array.from(t.subarray(1), (v, i) => v - t[i]);
  const hz = 1000 / middle(gaps);
  if (!(hz >= 20 && hz <= 1000)) return null;
  // Gravity's own length says whether the file is in g or in metres a second squared. The plain accelerometer includes
  // gravity, so at rest it says the same thing.
  const pull = long(c.ax, c.ay, c.az)!;
  const still = middle(long(c.gx, c.gy, c.gz) ?? pull);
  const unit = still > 5 ? G : 1;
  const turn = long(c.rx, c.ry, c.rz);
  const degrees = turn && turn.reduce((a, b) => Math.max(a, b), 0) > 60 ? 1 : 180 / Math.PI;

  const jerk = Float64Array.from(gaps, (_, i) => (Math.hypot(...[c.ax!, c.ay!, c.az!].map((v) => v[order[i + 1]] - v[order[i]])) * hz) / unit);
  const bar = Math.max(KNOCK_GPS, Float64Array.from(jerk).sort()[Math.floor(KNOCK_SHARE * (jerk.length - 1))]);
  const peaks = Array.from(jerk.keys()).filter((i) => jerk[i] >= bar && jerk[i] >= (jerk[i - 1] ?? 0) && jerk[i] > (jerk[i + 1] ?? 0)).sort((a, b) => jerk[b] - jerk[a]);
  const taken: number[] = [];
  for (const p of peaks) if (taken.every((q) => Math.abs(t[p] - t[q]) >= KNOCK_GAP_S * 1000)) taken.push(p);
  const n = Math.max(1, Math.round(BEFORE_S * hz));
  const top = (v: Float64Array, i: number) => v.subarray(Math.max(0, i - n), i).reduce((a, b) => Math.max(a, b), 0);
  const knocks = taken.map((p) => p + 1).sort((a, b) => a - b).map((i) => ({ at: t[i], pull: top(pull, i) / unit, turn: turn ? top(turn, i) * degrees : null }));
  return { knocks, from: t[0], seconds: (t[t.length - 1] - t[0]) / 1000, hz, turning: Boolean(turn) };
}

/** The watch part of what Sensor Logger exports, or null when there isn't one in it. */
export async function openWatch(file: File): Promise<Watch | null> {
  try {
    if (isCsv(file.name)) return readWatch(await file.text());
    const found = await unzip(file, (n) => isCsv(n) && (isMotion(n) || isPull(n)));
    // The full motion first: it is the one that knows how fast the wrist turned.
    for (const f of [...found].sort((a, b) => Number(isMotion(b.name)) - Number(isMotion(a.name)))) {
      const w = readWatch(f.text);
      if (w) return w;
    }
    return null;
  } catch {
    return null;
  }
}

/** The knocks as if they were sounds, so a watch is lined up the way another phone is. Its clock starts at 0. */
export function asHeard(w: Watch): Heard {
  const rise = new Float32Array(Math.ceil(w.seconds * RISE_HZ) + 1);
  const impacts = w.knocks.map((k) => ({ t: (k.at - w.from) / 1000, sharp: 20, loud: 20 }));
  const reach = Math.round(0.02 * RISE_HZ); // a sample every 10 ms can't say when to better than that
  for (const { t } of impacts) for (let i = -reach; i <= reach; i += 1) {
    const at = Math.round(t * RISE_HZ) + i;
    if (at >= 0 && at < rise.length) rise[at] = Math.max(rise[at], 20 * (1 - Math.abs(i) / (reach + 1)));
  }
  return { impacts, rise, start: 0, seconds: w.seconds };
}
