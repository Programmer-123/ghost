// Tries to catch app/swing's body check out: does it ever call a change when there was none, and how big must a real
// change be before it's seen? Prints numbers only and writes nothing beside the recordings.
//
//   node --import jiti/register scripts/swing-robust.mts worse <poses.json> <hits> <right|left> <worse poses.json> <hits> [...]
//       The same swings saved or filmed worse. What still reads, how far each number moved, and whether the page calls a
//       change: on the clip as the page would read it, and over many random halves (some swings from the good copy
//       against the others from the worse one).
//   node --import jiti/register scripts/swing-robust.mts clips <right|left> <poses.json> <hits> <poses.json> <hits> [...]
//       Different clips of one player, every two of them compared: as the page would, and over many random handfuls of
//       ten swings from each. Give it clips where nothing was changed on purpose and it should call nothing.
//   node --import jiti/register scripts/swing-robust.mts halves <poses.json> <hits> <right|left>
//       One clip split in two at random, over and over, and every way of cutting it into an earlier and a later part.
//   node --import jiti/register scripts/swing-robust.mts moment <poses.json> <hits> <right|left>
//       The hit's moment taken a few pictures too early or too late. Needs every picture read, not just the page's.
//   node --import jiti/register scripts/swing-robust.mts shift <poses.json> <hits> <right|left>
//       Known changes added to the clip's own readings: how often each is called, by size and by swings a clip.
//   node --import jiti/register scripts/swing-robust.mts turn <poses.json> <hits> <right|left>
//       The 3D body turned round, as if the camera had walked round the player: how far each number drifts, from which
//       side, and how different two cameras can be before the same swings look changed.
//   node --import jiti/register scripts/swing-robust.mts people <folder of poses.json> [<folder> ...]
//       Public tennis swings (research use only): what reads, which way was forward, which leg was in front, and how
//       often the page would call a change between two made-up clips of the same person.
//   node --import jiti/register scripts/swing-robust.mts slowed <clip> [<clip> ...]
//       Whether each clip sounds slowed down (app/swing/slowed.ts), as it is and played 2, 4 and 8 times slower, its
//       pitch dropped as an iPhone does it and its pitch kept. Needs ffmpeg.
//
// <hits> is the clip itself (hits found by its sound, needs ffmpeg) or a .json list of moments in ms. The poses files are
// as scripts/swing-check.mts describes. Add --tries=200 for a quicker, rougher answer (1000 by default).

import { spawnSync } from "node:child_process";
import { readFileSync, readdirSync } from "node:fs";
import { basename } from "node:path";
import { REACH, momentsOf, shotsIn } from "../app/film/hits";
import { RATE, impactsIn } from "../app/film/impacts";
import { chanceOf, compare, show, showBy } from "../app/swing/compare";
import { highsOf, speedOf } from "../app/swing/slowed";
import { LM, METRICS, hitsByHand, median, nearest, readSwing, sidesOf, summarise, torsoOf, type Hand, type MetricId, type Pose, type Spot3, type SwingRead } from "../app/swing/measure";

type Clip = { aspect: number; fps: number; poses: Pose[] };
const load = (path: string): Clip => {
  const raw = JSON.parse(readFileSync(path, "utf8")) as { aspect: number; fps: number; poses: { t: number; p: number[][]; w?: Spot3[] }[] };
  return { aspect: raw.aspect, fps: raw.fps, poses: raw.poses.map((q) => ({ t: q.t, p: q.p.map(([x, y, v]) => ({ x, y, v })), w: q.w })) };
};
/** A clip's sound at RATE, one channel, through an ffmpeg filter if one is given. */
function soundOf(from: string, filter?: string): Float32Array {
  const got = spawnSync("ffmpeg", ["-v", "error", "-i", from, "-map", "0:a:0", ...(filter ? ["-af", filter] : []), "-ac", "1", "-ar", String(RATE), "-f", "f32le", "-"], { maxBuffer: 2 ** 31 - 1 });
  if (got.status !== 0) throw new Error(`${basename(from)}: ${got.stderr}`);
  return new Float32Array(got.stdout.buffer.slice(got.stdout.byteOffset, got.stdout.byteOffset + got.stdout.byteLength - (got.stdout.byteLength % 4)));
}
function hitsOf(from: string): number[] {
  if (from.endsWith(".json")) return JSON.parse(readFileSync(from, "utf8")) as number[];
  const x = soundOf(from);
  return shotsIn(momentsOf({ clips: [{ clip: 0, shift: 0, rate: 1, by: null }] }, [impactsIn(x)]), { apart: 1.5, reach: REACH.usual }).map((m) => m.t * 1000);
}
/** The most hits the page reads from a clip, spread through it (app/swing/tracker.ts, which needs a browser to import). */
const MOST_HITS = 12;
const asPage = <T,>(all: readonly T[]) => (all.length <= MOST_HITS ? [...all] : Array.from({ length: MOST_HITS }, (_, i) => all[Math.round((i * (all.length - 1)) / (MOST_HITS - 1))]));
/** Which way the shoulders lie across the floor at the hits, degrees, from the tracker's 3D: 0 across the picture, 90 end on
 *  to the camera. Left and right being mixed up doesn't matter. It turns with the camera, so it's a check on the view. */
function shouldersOf(c: Clip, hits: readonly number[]): number | null {
  const all = hits.flatMap((t) => { const q = c.poses[nearest(c.poses, t)]; return q?.w && Math.abs(q.t - t) <= 80 ? [Math.atan2(q.w[LM.lShoulder][2] - q.w[LM.rShoulder][2], q.w[LM.lShoulder][0] - q.w[LM.rShoulder][0]) * 2] : []; });
  if (!all.length) return null;
  const mean = (Math.atan2(all.reduce((n, a) => n + Math.sin(a), 0), all.reduce((n, a) => n + Math.cos(a), 0)) * 90) / Math.PI;
  return (mean + 180) % 180;
}
const swingsOf = (c: Clip, hits: readonly number[], hand: Hand) => hits.map((t) => readSwing(c.poses, t, hand, c.aspect));
const found = (xs: readonly (SwingRead | null)[]) => xs.filter((s): s is SwingRead => !!s);

/** The same run every time: a seeded shuffle and draw (mulberry32). */
function dice(seed: number) {
  let a = seed >>> 0;
  const next = () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 2 ** 32;
  };
  const shuffled = <T,>(xs: readonly T[]) => {
    const s = [...xs];
    for (let i = s.length - 1; i > 0; i -= 1) {
      const j = Math.floor(next() * (i + 1));
      [s[i], s[j]] = [s[j], s[i]];
    }
    return s;
  };
  return { next, shuffled, draw: <T,>(xs: readonly T[], n: number) => Array.from({ length: n }, () => xs[Math.floor(next() * xs.length)]) };
}

const flags = process.argv.slice(2).filter((a) => a.startsWith("--"));
const [what, ...rest] = process.argv.slice(2).filter((a) => !a.startsWith("--"));
const TRIES = Number(flags.find((f) => f.startsWith("--tries="))?.slice(8) ?? 1000);
const pct = (n: number, of: number) => `${of ? ((100 * n) / of).toFixed(1) : "-"}%`;
const info = (id: MetricId) => METRICS.find((m) => m.id === id)!;
const line = (id: MetricId, before: number, after: number, p: number | null) => `${id} ${show(id, before)} -> ${show(id, after)} (${showBy(id, after - before)}, p ${p?.toFixed(4)})`;
const calledIn = (a: readonly SwingRead[], b: readonly SwingRead[]) => compare(summarise(a), summarise(b)).filter((c) => c.real);

/** Many comparisons with nothing really changed: how often anything was called, and what. */
function tally() {
  const by = new Map<MetricId, number>(), eg = new Map<MetricId, string>();
  let any = 0, n = 0, compared = 0;
  return {
    add(a: readonly SwingRead[], b: readonly SwingRead[], name = "") {
      const all = compare(summarise(a), summarise(b)), real = all.filter((c) => c.real);
      n += 1;
      if (all.length) compared += 1;
      if (real.length) any += 1;
      for (const c of real) {
        by.set(c.id, (by.get(c.id) ?? 0) + 1);
        if (!eg.has(c.id)) eg.set(c.id, `${line(c.id, c.before, c.after, c.p)}${name && `: ${name}`}`);
      }
      return real;
    },
    say: () => `${any} of ${n} called a change (${pct(any, n)})${compared < n ? `, ${n - compared} had nothing to compare` : ""}${by.size ? `. ${[...by].map(([id, k]) => `${id} ${k}`).join(", ")}` : ""}`,
    examples: () => [...eg.values()],
  };
}

if (what === "worse") {
  const [first, firstHits, hand, ...others] = rest;
  const good = load(first), hits = hitsOf(firstHits), a = swingsOf(good, hits, hand as Hand);
  console.log(`${basename(first)}: ${hits.length} hits, ${found(a).length} swings read`);
  for (const s of summarise(found(a))) console.log(`  ${s.id.padEnd(8)} read ${s.read} of ${s.of}  ${s.middle === null ? "not shown" : `${show(s.id, s.middle)} ± ${show(s.id, s.spread!)}`}`);
  for (let i = 0; i < others.length; i += 2) {
    const bad = load(others[i]), theirs = hitsOf(others[i + 1]), b = swingsOf(bad, theirs, hand as Hand);
    console.log(`\n${basename(others[i])}: ${theirs.length} hits, ${found(b).length} swings read`);
    // Pair the swings by their moment, so a swing one copy missed isn't set against another.
    const pairs = hits.map((t, k) => { const j = theirs.findIndex((u) => Math.abs(u - t) < 100); return [a[k], j < 0 ? null : b[j]] as const; });
    for (const s of summarise(found(b))) {
      const m = info(s.id), was = summarise(found(a)).find((x) => x.id === s.id)!;
      const gaps = pairs.flatMap(([x, y]) => (x?.values[s.id] !== undefined && y?.values[s.id] !== undefined ? [Math.abs(y.values[s.id]! - x.values[s.id]!)] : [])).sort((x, y) => x - y);
      const over = gaps.filter((g) => g >= m.floor).length;
      console.log(`  ${s.id.padEnd(8)} read ${s.read} of ${s.of}  ${s.middle === null ? "not shown" : show(s.id, s.middle)}${s.middle !== null && was.middle !== null ? `, moved ${showBy(s.id, s.middle - was.middle)}` : ""}${gaps.length ? `; same swing off by ${show(s.id, median(gaps))} (worst ${show(s.id, gaps[gaps.length - 1])}, ${over} of ${gaps.length} past the ${show(s.id, m.floor)} floor)` : ""}`);
    }
    const page = calledIn(found(asPage(a)), found(asPage(b)));
    console.log(`  As the page reads both: ${page.length ? page.map((c) => `CALLED ${line(c.id, c.before, c.after, c.p)}`).join("; ") : "nothing called"}`);
    const t = tally(), d = dice(11), idx = pairs.map((_, k) => k);
    for (let k = 0; k < TRIES; k += 1) {
      const s = d.shuffled(idx), half = s.length >> 1;
      t.add(found(s.slice(0, half).map((j) => pairs[j][0])), found(s.slice(half).map((j) => pairs[j][1])));
    }
    console.log(`  Half the swings good, the other half worse: ${t.say()}`);
    for (const e of t.examples()) console.log(`    e.g. ${e}`);
  }
} else if (what === "clips") {
  const [hand, ...files] = rest, sets: { name: string; all: SwingRead[]; page: SwingRead[] }[] = [];
  for (let i = 0; i < files.length; i += 2) {
    const clip = load(files[i]), hits = hitsOf(files[i + 1]), read = swingsOf(clip, hits, hand as Hand), turn = shouldersOf(clip, hits), c = { name: basename(files[i]), all: found(read), page: found(asPage(read)) };
    sets.push(c);
    console.log(`${c.name}: ${c.all.length} of ${read.length} hits read. ${summarise(c.all).map((s) => `${s.id} ${s.middle === null ? "-" : `${show(s.id, s.middle)} ± ${show(s.id, s.spread!)}`} (${s.read})`).join("  ")}  shoulders ${turn === null ? "-" : `${Math.round(turn)}° round from across the picture`}`);
  }
  sets.forEach((a, i) => sets.slice(i + 1).forEach((b) => {
    const words = (x: SwingRead[], y: SwingRead[]) => compare(summarise(x), summarise(y)).map((c) => `${c.real ? "CALLED " : ""}${line(c.id, c.before, c.after, c.p)}`).join("; ") || "nothing to compare";
    const t = tally(), d = dice(17), n = Math.min(10, a.all.length, b.all.length);
    for (let k = 0; k < TRIES; k += 1) t.add(d.shuffled(a.all).slice(0, n), d.shuffled(b.all).slice(0, n));
    console.log(`\n${a.name} against ${b.name}\n  As the page reads both: ${words(a.page, b.page)}\n  Every swing: ${words(a.all, b.all)}\n  Random ${n} from each: ${t.say()}`);
  }));
} else if (what === "halves") {
  const [file, from, hand] = rest, clip = load(file), sw = found(swingsOf(clip, hitsOf(from), hand as Hand));
  const id = (s: SwingRead) => (s.t / 1000).toFixed(1);
  const d = dice(5), random = tally(), cut = tally(), runs = tally();
  const seen = new Set<string>();
  while (random && seen.size < TRIES && seen.size < 1700) {
    const s = d.shuffled(sw), a = s.slice(0, s.length >> 1).sort((x, y) => x.t - y.t), b = s.slice(s.length >> 1).sort((x, y) => x.t - y.t), key = a.map(id).join();
    if (seen.has(key)) continue;
    seen.add(key);
    random.add(a, b, `${a.map(id).join(" ")} against ${b.map(id).join(" ")} s`);
  }
  console.log(`${sw.length} swings\nRandom halves, each different: ${random.say()}`);
  for (const e of random.examples()) console.log(`  e.g. ${e}`);
  for (let k = 3; k <= sw.length - 3; k += 1) cut.add(sw.slice(0, k), sw.slice(k), `first ${k} against the last ${sw.length - k}`);
  console.log(`Earlier against later, every cut: ${cut.say()}`);
  for (const e of cut.examples()) console.log(`  ${e}`);
  for (const n of [5, 6, 7]) for (let i = 0; i + 2 * n <= sw.length; i += 1) runs.add(sw.slice(i, i + n), sw.slice(i + n, i + 2 * n), `${n} in a row from ${id(sw[i])} s against the next ${n}`);
  console.log(`Runs of 5 to 7 swings against the next run: ${runs.say()}`);
  for (const e of runs.examples()) console.log(`  ${e}`);
  for (const n of [3, 5, 8, 12]) {
    const t = tally();
    for (let k = 0; k < TRIES; k += 1) t.add(d.draw(sw, n), d.draw(sw, n));
    console.log(`Two made-up clips of ${n}, drawn from these swings with repeats: ${t.say()}`);
  }
} else if (what === "moment") {
  const [file, from, hand] = rest, clip = load(file), hits = hitsOf(from), frame = 1000 / clip.fps, base = found(swingsOf(clip, hits, hand as Hand));
  for (const d of [-6, -4, -3, -2, -1, 0, 1, 2, 3, 4, 6]) {
    const off = found(swingsOf(clip, hits.map((t) => t + d * frame), hand as Hand)), called = calledIn(base, off);
    console.log(`${d > 0 ? "+" : ""}${d} pictures (${Math.round(d * frame)} ms)  ${summarise(off).map((s) => `${s.id} ${s.middle === null ? "-" : show(s.id, s.middle)} (${s.read}/${s.of})`).join("  ")}  ${called.length ? called.map((c) => `CALLED ${line(c.id, c.before, c.after, c.p)}`).join("; ") : ""}`);
  }
} else if (what === "shift") {
  const [file, from, hand] = rest, sw = found(swingsOf(load(file), hitsOf(from), hand as Hand)), d = dice(3);
  // First, what the rule can never call: every swing after far past every swing before, one to five numbers compared.
  console.log("The least chance the shuffle test can give, when every swing after is past every swing before:");
  const sizes = [3, 4, 5, 6, 7, 8, 10, 12];
  for (const n of sizes) {
    const p = chanceOf(Array.from({ length: n }, (_, i) => i), Array.from({ length: n }, (_, i) => 1000 + i), 20000);
    const most = [5, 4, 3, 2, 1].find((k) => p < 0.05 / k);
    console.log(`  ${n} readable swings each: p ${p.toFixed(4)}, ${most ? `can be called with up to ${most} numbers compared` : "can NEVER be called"}`);
  }
  const steps: Partial<Record<MetricId, number[]>> = { knee: [0, 5, 10, 15, 20, 25, 30], lean: [0, 4, 6, 8, 10, 12, 16], ready: [0, 60, 120, 200, 300, 400], ahead: [0, 0.08, 0.16, 0.24], armAway: [0, 8, 16, 24] };
  for (const every of [false, true]) {
    console.log(`\n${every ? "If every swing could be read (the best the rule can do)" : "With the swings this clip really lost"}: share called, for 3 / 5 / 8 / 12 swings a clip`);
    for (const m of METRICS) {
      const has = sw.filter((s) => s.values[m.id] !== undefined);
      if (has.length < 5) { console.log(`  ${m.id}: only ${has.length} readings, too few to draw from`); continue; }
      // Best case: the number is read on every swing, and the clip's other numbers come along as they did.
      const from = every ? has : sw;
      for (const by of steps[m.id]!) {
        const out = [3, 5, 8, 12].map((n) => {
          let called = 0, wrong = 0, other = 0, none = 0;
          const tries = Math.min(TRIES, 500);
          for (let k = 0; k < tries; k += 1) {
            const a = d.draw(from, n), b = d.draw(from, n).map((s): SwingRead => (s.values[m.id] === undefined ? s : { ...s, values: { ...s.values, [m.id]: s.values[m.id]! + by } }));
            const all = compare(summarise(a), summarise(b)), mine = all.find((c) => c.id === m.id);
            if (!mine) none += 1;
            else if (mine.real) { called += 1; if (mine.by * by < 0) wrong += 1; }
            if (all.some((c) => c.real && c.id !== m.id)) other += 1;
          }
          return `${pct(called, tries).padStart(6)}${wrong ? ` (${wrong} the wrong way)` : ""}${none ? ` [not shown ${pct(none, tries)}]` : ""}${other ? ` {other ${pct(other, tries)}}` : ""}`;
        });
        console.log(`  ${m.id.padEnd(8)} ${showBy(m.id, by).padStart(7) || "0"}  ${out.join("  /  ")}`);
      }
    }
  }
} else if (what === "turn") {
  const [file, from, hand] = rest, clip = load(file), hits = hitsOf(from), AWAY = 5;
  // The 3D points are metres from the hips with x across, y down and z away from the camera. Turning them about the
  // upright through the hips is the same as walking a camera round the player, 5 m away and level with the hips.
  const turned = (deg: number): Clip => {
    const c = Math.cos((deg * Math.PI) / 180), s = Math.sin((deg * Math.PI) / 180);
    return { ...clip, poses: clip.poses.filter((p) => p.w).map((p) => {
      const w = p.w!.map(([x, y, z]): Spot3 => [x * c + z * s, y, z * c - x * s]);
      return { t: p.t, w, p: w.map(([x, y, z], i) => ({ x: 0.5 + (x * 0.35 * AWAY) / (AWAY + z) / clip.aspect, y: 0.5 + (y * 0.35 * AWAY) / (AWAY + z), v: p.p[i].v })) };
    }) };
  };
  const views = new Map<number, SwingRead[]>();
  const view = (deg: number) => {
    const at = ((((deg + 180) % 360) + 360) % 360) - 180;
    if (!views.has(at)) views.set(at, found(swingsOf(turned(at), hits, hand as Hand)));
    return views.get(at)!;
  };
  // Which way the camera has to go round to get behind the player depends on which way they hit across the picture.
  const ways = view(0).map((s) => s.forward).filter((f) => f), forward = ways.reduce<number>((n, f) => n + f, 0) > 0 ? 1 : -1;
  const far = (hand === "right") === (forward < 0);
  const from0 = (deg: number) => view(forward < 0 ? deg : -deg);
  const [side, other] = far ? ["furthest", "nearest"] : ["nearest", "furthest"];
  const name = (d: number) => { const q = Math.abs(d); return q <= 15 ? `side, racket arm ${side}` : q >= 165 ? `side, racket arm ${other}` : `${q >= 75 && q <= 105 ? "" : `half side, racket arm ${q < 90 ? side : other}, `}${d > 0 ? "behind" : "in front"}`; };
  const shownIds = METRICS.filter((m) => summarise(from0(0)).find((s) => s.id === m.id)!.read >= 3).map((m) => m.id);
  console.log(`${from0(0).length} swings. 0 is where the camera stood (racket arm ${side} from it), + goes round behind the player, - round in front.\nEach clip number from there, how far it moved from 0, the swings it reads on, and any change the page would call against 0:`);
  for (let a = -180; a < 180; a += 15) {
    const sw = from0(a), was = summarise(from0(0)), called = calledIn(from0(0), sw);
    console.log(`${String(a).padStart(5)}°  ${summarise(sw).filter((s) => shownIds.includes(s.id)).map((s) => { const w = was.find((x) => x.id === s.id)!.middle; return `${s.id} ${s.middle === null ? "-" : `${show(s.id, s.middle)}${w === null ? "" : ` ${showBy(s.id, s.middle - w)}`}`} (${s.read}/${s.of})`; }).join("  ").padEnd(76)}  ${name(a).padEnd(44)} ${called.map((c) => `CALLED ${c.id} ${showBy(c.id, c.by)}`).join(", ")}`);
  }
  console.log("\nThe same swings from two places: how far round the second camera is before the number moves past its floor, and before the page calls it a change (5° steps, up to 60°):");
  for (let a = -180; a < 180; a += 30) {
    const out = shownIds.map((id) => {
      const first = (way: 1 | -1, ok: (b: number) => boolean) => { for (let d = 5; d <= 60; d += 5) if (ok(a + way * d)) return `${d}°`; return "60°+"; };
      const mid = (b: number) => summarise(from0(b)).find((s) => s.id === id)!.middle, m = mid(a);
      if (m === null) return `${id} not read here`;
      const past = (b: number) => { const n = mid(b); return n !== null && Math.abs(n - m) >= info(id).floor; }, called = (b: number) => calledIn(from0(a), from0(b)).some((c) => c.id === id);
      return `${id} past floor ${first(1, past)}/${first(-1, past)}, called ${first(1, called)}/${first(-1, called)}`;
    });
    console.log(`${String(a).padStart(5)}°  ${name(a).padEnd(44)} ${out.join("   ")}`);
  }
  // Two cameras a given turn apart, by where they stand: how far each clip number is from the other camera's, and how
  // often the page would call the same swings changed.
  const zones = [
    [`within 30° of side on, racket arm ${side}`, (a: number) => Math.abs(a) <= 30],
    [`within 30° of side on, racket arm ${other}`, (a: number) => Math.abs(a) >= 150],
    ["within 30° of straight in front", (a: number) => Math.abs(a + 90) <= 30],
    ["within 30° of straight behind", (a: number) => Math.abs(a - 90) <= 30],
  ] as const;
  console.log("\nTwo cameras on the same swings. For each turn between them: the usual and the worst gap in each number, and how often the page calls a change");
  for (const [zone, inside] of zones) {
    console.log(`  Both ${zone}`);
    for (const apart of [5, 10, 15, 20, 30, 45, 60]) {
      const gaps = new Map<MetricId, number[]>(), by = new Map<MetricId, number>();
      let n = 0, any = 0;
      for (let a = -180; a < 180; a += 5) {
        const b = ((a + apart + 540) % 360) - 180;
        if (!inside(a) || !inside(b)) continue;
        const x = summarise(from0(a)), y = summarise(from0(b)), c = calledIn(from0(a), from0(b));
        n += 1;
        if (c.length) any += 1;
        for (const q of c) by.set(q.id, (by.get(q.id) ?? 0) + 1);
        for (const id of shownIds) {
          const u = x.find((s) => s.id === id)!.middle, v = y.find((s) => s.id === id)!.middle;
          if (u !== null && v !== null) gaps.set(id, [...(gaps.get(id) ?? []), Math.abs(u - v)]);
        }
      }
      if (n) console.log(`    ${String(apart).padStart(2)}° apart  ${shownIds.map((id) => { const g = gaps.get(id); return `${id} ${g ? `${show(id, median(g))}, worst ${show(id, Math.max(...g))}` : "not read"}`; }).join("   ").padEnd(80)}  ${any} of ${n} pairs called${by.size ? ` (${[...by].map(([k, v]) => `${k} ${v}`).join(", ")})` : ""}`);
    }
  }
} else if (what === "people") {
  for (const dir of rest) {
    type Row = { person: number; hand: Hand; swing: SwingRead; leg: "right" | "wrong" | "level" };
    const rows: Row[] = [];
    let missed = 0;
    for (const f of readdirSync(dir).filter((x) => x.endsWith(".json")).sort()) {
      const clip = load(`${dir}/${f}`);
      // The playing hand is the one that travels further, as in scripts/swing-check.mts: the set doesn't say.
      const travel = (w: number) => clip.poses.slice(1).reduce((n, p, i) => n + Math.hypot(p.p[w].x - clip.poses[i].p[w].x, p.p[w].y - clip.poses[i].p[w].y), 0);
      const hand: Hand = travel(LM.rWrist) >= travel(LM.lWrist) ? "right" : "left", t = hitsByHand(clip.poses, hand, clip.aspect, 1e9)[0];
      const swing = t === undefined ? null : readSwing(clip.poses, t, hand, clip.aspect);
      if (!swing) { missed += 1; continue; }
      // This set is filmed from in front, so the foot nearer the camera, lower in the picture, is the front one. Feet
      // within an eighth of a torso of level are too close to say.
      const pts = clip.poses[nearest(clip.poses, t)].p.map((q) => ({ x: q.x * clip.aspect, y: -q.y })), picked = sidesOf(hand, pts, swing.forward);
      const lower = (pts[picked.backAnkle].y - pts[picked.frontAnkle].y) / torsoOf(pts);
      rows.push({ person: Number(/p(\d+)/.exec(f)![1]), hand, swing, leg: Math.abs(lower) < 0.125 ? "level" : lower > 0 ? "right" : "wrong" });
    }
    const people = [...Map.groupBy(rows, (r) => r.person).values()];
    console.log(`\n${basename(dir)}: ${rows.length} swings from ${people.length} people, ${missed} clips with none. ${rows.filter((r) => r.hand === "left").length} left-handed. A way forward found in ${rows.filter((r) => r.swing.forward).length} (the camera is in front, so there is none across the picture).`);
    for (const [name, some] of [["a way forward found", rows.filter((r) => r.swing.forward)], ["none found, so the foot opposite the hand", rows.filter((r) => !r.swing.forward)]] as const)
      console.log(`  Front leg, ${name}: right ${some.filter((r) => r.leg === "right").length}, wrong ${some.filter((r) => r.leg === "wrong").length}, feet too level to say ${some.filter((r) => r.leg === "level").length}`);
    // Each person's swings about their own middle, all people together: real swing-to-swing wobble, tails and all, with
    // the person taken out. Two clips drawn from it have nothing really different between them.
    const loose: SwingRead[] = [];
    for (const g of people.filter((x) => x.length >= 2)) {
      const mean = (id: MetricId) => { const v = g.flatMap((r) => (r.swing.values[id] === undefined ? [] : [r.swing.values[id]!])); return v.length >= 2 ? { m: v.reduce((x, y) => x + y, 0) / v.length, k: Math.sqrt(v.length / (v.length - 1)) } : null; };
      const at = new Map(METRICS.map((m) => [m.id, mean(m.id)]));
      for (const r of g) loose.push({ ...r.swing, values: Object.fromEntries(METRICS.flatMap((m) => { const c = at.get(m.id), v = r.swing.values[m.id]; return c && v !== undefined ? [[m.id, (v - c.m) * c.k]] : []; })) });
    }
    for (const m of METRICS) {
      const got = rows.filter((r) => r.swing.values[m.id] !== undefined), l = loose.flatMap((s) => (s.values[m.id] === undefined ? [] : [s.values[m.id]!]));
      const why = [...Map.groupBy(rows.filter((r) => r.swing.why[m.id]), (r) => r.swing.why[m.id]!)].map(([w, g]) => `${w} ${g.length}`).join(", ");
      const sd = Math.sqrt(l.reduce((n, x) => n + x * x, 0) / l.length), far = l.filter((x) => Math.abs(x) >= m.floor).length;
      console.log(`  ${m.id.padEnd(8)} read on ${got.length} of ${rows.length}${why && ` (${why})`}${l.length ? `; same person varies ${show(m.id, sd)}, ${far} of ${l.length} swings past the ${show(m.id, m.floor)} floor from their own middle` : ""}`);
    }
    const d = dice(23);
    if (!loose.length) console.log("  Nobody here has two swings, so there is no swing-to-swing wobble to draw from.");
    for (const n of loose.length ? [5, 8, 12] : []) {
      const t = tally();
      for (let k = 0; k < TRIES; k += 1) t.add(d.draw(loose, n), d.draw(loose, n));
      console.log(`  Two made-up clips of ${n} swings with this wobble and no change: ${t.say()}`);
    }
  }
} else if (what === "slowed") {
  for (const f of rest) {
    const say = (filter?: string) => {
      const highs = highsOf(soundOf(f, filter)), v = [...highs].filter((x) => !Number.isNaN(x)).sort((a, b) => a - b);
      return `${speedOf(highs)} (highs ${v.length ? `${v[v.length >> 1].toFixed(0)} dB in the middle, ${v[0].toFixed(0)} at the lowest` : "not heard"})`;
    };
    console.log(`\n${basename(f)}: ${say()}`);
    for (const times of [2, 4, 8]) console.log(`  ${times} times slower: pitch dropped ${say(`aresample=48000,asetrate=${48000 / times},aresample=48000`)}; pitch kept ${say(Array.from({ length: Math.log2(times) }, () => "atempo=0.5").join())}`);
  }
} else console.error("Which check? worse, clips, halves, moment, shift, turn, people or slowed. The top of this file says what each needs.");
