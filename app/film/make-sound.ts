// Made-up practice sound for the tests: balls being hit and landing, heard by phones in different places. Never shipped.

/** The same numbers every run. */
export function dice(seed: number) {
  let s = seed >>> 0;
  return () => {
    s = (s + 0x6d2b79f5) >>> 0;
    let t = Math.imul(s ^ (s >>> 15), 1 | s);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
export const bell = (r: () => number) => Math.sqrt(-2 * Math.log(1 - r())) * Math.cos(2 * Math.PI * r());

export type Noise = { t: number; loud: number; ring: number; hz: number };
/** `n` balls, each a hit, a wall about 0.4 s later and a bounce after that, at uneven gaps like a real person's. */
export function practice(r: () => number, n: number, first = 3): Noise[] {
  const out: Noise[] = [];
  let t = first;
  for (let i = 0; i < n; i += 1) {
    out.push({ t, loud: 0.5 + 0.4 * r(), ring: 0.006 + 0.004 * r(), hz: 2500 + 1500 * r() });
    out.push({ t: t + 0.3 + 0.2 * r(), loud: 0.2 + 0.2 * r(), ring: 0.004 + 0.004 * r(), hz: 2000 + 1500 * r() });
    out.push({ t: t + 0.8 + 0.4 * r(), loud: 0.05 + 0.15 * r(), ring: 0.003 + 0.003 * r(), hz: 1800 + 1500 * r() });
    t += 2.2 + 3 * r();
  }
  return out;
}

export type Phone = {
  /** The real moment its recording began, and how long it ran, s. */
  from: number;
  seconds: number;
  /** Metres from the balls (adds the sound's travel), how much of the sound reaches it, and its hiss. */
  metres?: number;
  gain?: number;
  hiss?: number;
  /** How fast its clock runs against the real one, parts in a million. */
  ppm?: number;
  /** The room's echoes, as loud as this share of the first sound. */
  echo?: number;
};
/** What one phone's microphone picks up. A sound at real time t is on the clip at (t + travel - from) * (1 + ppm/1e6). */
export function hearing(noises: readonly Noise[], phone: Phone, r: () => number, rate = 24_000): Float32Array {
  const { from, seconds, metres = 3, gain = 1, hiss = 0.002, ppm = 0, echo = 0.3 } = phone;
  const x = new Float32Array(Math.round(seconds * rate));
  for (let i = 0; i < x.length; i += 1) x[i] = hiss * bell(r);
  const rooms = Array.from({ length: 6 }, () => ({ late: 0.004 + 0.06 * r(), share: echo * (0.3 + 0.7 * r()) }));
  for (const n of noises) {
    for (const { late, share } of [{ late: 0, share: 1 }, ...rooms]) {
      const at = (n.t + metres / 343 + late - from) * (1 + ppm / 1e6) * rate;
      const first = Math.ceil(at);
      const long = Math.round(8 * n.ring * rate);
      const turn = 6.28 * r();
      for (let i = Math.max(0, first); i < Math.min(x.length, first + long); i += 1) {
        const s = (i - at) / rate;
        x[i] += gain * n.loud * share * Math.exp(-s / n.ring) * (Math.sin(2 * Math.PI * n.hz * s + turn) + 0.7 * bell(r));
      }
    }
  }
  return x;
}
/** Where phone b's clip sits on phone a's clock, from what is known. */
export const truth = (a: Phone, b: Phone) => ({
  shift: ((b.from - a.from) + ((a.metres ?? 3) - (b.metres ?? 3)) / 343) * (1 + (a.ppm ?? 0) / 1e6),
  rate: (1 + (a.ppm ?? 0) / 1e6) / (1 + (b.ppm ?? 0) / 1e6),
});

/** A Sensor Logger file for the same balls: the hits only, which are every third sound of `practice`. `gyro` off
 *  writes the plain accelerometer file it saves when Wrist Motion isn't switched on. MOCK, in the real layout. */
export function wristFile(hits: readonly number[], { from, seconds, epoch, gyro = true, turn = () => 900 }: { from: number; seconds: number; epoch: number; gyro?: boolean; turn?: (i: number) => number }, r: () => number): string {
  const hz = 99.4;
  const rows = [gyro ? "time,seconds_elapsed,rotationRateX,rotationRateY,rotationRateZ,gravityX,gravityY,gravityZ,accelerationX,accelerationY,accelerationZ" : "time,seconds_elapsed,z,y,x"];
  const late = r() / hz;
  for (let i = 0; i < seconds * hz; i += 1) {
    const s = late + i / hz;
    const now = from + s;
    let [spin, pull, knock] = [0.4 * bell(r), 0.03 * bell(r), 0];
    hits.forEach((h, k) => {
      const d = now - h;
      if (d > -0.6 && d < 0.5) {
        const swing = Math.exp(-((d + 0.05) ** 2) / 0.008);
        spin += (turn(k) * Math.PI * swing) / 180;
        pull += 9 * swing;
      }
      if (d >= 0 && d < 0.03) knock += 22 * Math.exp(-d / 0.008);
    });
    const time = `${Math.round((epoch + s) * 1000)}000000`;
    rows.push(gyro ? [time, s, spin, 0.1 * bell(r), 0.1 * bell(r), 0, 0, -1, pull + knock, 0.02 * bell(r), 0.02 * bell(r)].join(",") : [time, s, 1 + 0.02 * bell(r), 0.02 * bell(r), pull + knock].join(","));
  }
  return rows.join("\n");
}
