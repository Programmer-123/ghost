// Tries app/swing's body numbers on real recordings. Prints numbers only and writes nothing beside the recordings.
//
//   node --import jiti/register scripts/swing-check.mts clip <poses.json> <clip.mp4> <right|left> [more poses.json]
//       Each hit, found from the clip's sound, read from each poses file. Several files of the same clip (two tracker
//       models, say) also give the tracker's own error: the same swing read twice.
//   node --import jiti/register scripts/swing-check.mts pair <a.json> <a.mp4> <b.json> <b.mp4> <right|left>
//       Two clips compared as a coach would: what moved by more than the spread.
//   node --import jiti/register scripts/swing-check.mts thetis <folder of poses.json>
//       The public THETIS tennis set (research use only): one practice swing a clip, 55 people, three each. How often
//       each number can be read from its camera, and how much of its spread is the person rather than the moment.
//
// Poses files come from the same MediaPipe model the page uses (pose_landmarker_full), one per picture:
// { aspect, fps, poses: [{ t: ms, p: [[x, y, visibility] x33], w: [[x, y, z] x33] }] }. Needs ffmpeg for the sound.

import { spawnSync } from "node:child_process";
import { readFileSync, readdirSync } from "node:fs";
import { basename } from "node:path";
import { momentsOf, shotsIn } from "../app/film/hits";
import { RATE, impactsIn } from "../app/film/impacts";
import { viewOf } from "../app/swing/body";
import { WHY_NOT_CALLED, compare, show, showBy } from "../app/swing/compare";
import { LEFT_OUT, METRICS, hitsByHand, median, readSwing, summarise, type Hand, type Pose, type SwingRead } from "../app/swing/measure";

type Raw = { aspect: number; fps: number; poses: { t: number; p: number[][]; w?: [number, number, number][] }[] };
const load = (path: string) => {
  const raw = JSON.parse(readFileSync(path, "utf8")) as Raw;
  return { aspect: raw.aspect, fps: raw.fps, poses: raw.poses.map((q): Pose => ({ t: q.t, p: q.p.map(([x, y, v]) => ({ x, y, v })), w: q.w })) };
};

/** The hits, from the sound, in ms on the clip's clock. */
function hitsOf(clip: string): number[] {
  const got = spawnSync("ffmpeg", ["-v", "error", "-i", clip, "-map", "0:a:0", "-ac", "1", "-ar", String(RATE), "-f", "f32le", "-"], { maxBuffer: 2 ** 31 - 1 });
  if (got.status !== 0) throw new Error(`${basename(clip)}: ${got.stderr}`);
  const x = new Float32Array(got.stdout.buffer.slice(got.stdout.byteOffset, got.stdout.byteOffset + got.stdout.byteLength - (got.stdout.byteLength % 4)));
  const moments = momentsOf({ clips: [{ clip: 0, shift: 0, rate: 1, by: null }] }, [impactsIn(x)]);
  return shotsIn(moments, { apart: 1.5, reach: 10 }).map((m) => m.t * 1000);
}

function table(name: string, swings: SwingRead[]) {
  console.log(`\n${name}: ${swings.length} hits read`);
  for (const s of summarise(swings)) {
    const m = METRICS.find((x) => x.id === s.id)!;
    console.log(`  ${m.name.padEnd(36)} ${s.middle === null ? `not shown (${s.why})` : `${show(s.id, s.middle)} ± ${show(s.id, s.spread!)}`}   read on ${s.read} of ${s.of}`);
  }
}

/** The page's numbers, and the ones it leaves out, which are read here only to check them. */
const ALL = [...METRICS, ...LEFT_OUT];
const label = (m: (typeof ALL)[number]) => `${m.name}${METRICS.includes(m) ? "" : " (left out)"}`;

const [what, ...rest] = process.argv.slice(2);
if (what === "clip") {
  const [first, clip, hand, ...others] = rest;
  const hits = hitsOf(clip);
  const files = [first, ...others].map(load);
  const reads = files.map((f) => hits.map((t) => readSwing(f.poses, t, hand as Hand, f.aspect, hits, ALL)).filter((s): s is SwingRead => !!s));
  console.log(`${basename(clip)}: ${hits.length} hits heard`);
  [first, ...others].forEach((f, i) => table(basename(f), reads[i]));
  if (reads.length > 1) {
    console.log("\nThe same swing read by two trackers (first file against each other): middle gap, and the gap 9 swings in 10 stay under");
    for (const other of reads.slice(1)) {
      for (const m of ALL) {
        const gaps = reads[0].flatMap((a) => {
          const b = other.find((x) => Math.abs(x.t - a.t) < 12); // the same picture, whichever way its time was written
          return b && a.values[m.id] !== undefined && b.values[m.id] !== undefined ? [Math.abs(a.values[m.id]! - b.values[m.id]!)] : [];
        }).sort((x, y) => x - y);
        if (gaps.length) console.log(`  ${label(m).padEnd(48)} ${show(m.id, median(gaps))}, 90%: ${show(m.id, gaps[Math.floor(gaps.length * 0.9)])}  (${gaps.length} swings; ${METRICS.includes(m) ? `floor used ${show(m.id, m.floor)}` : "no floor"})`);
      }
    }
  }
} else if (what === "pair") {
  const [aj, ac, bj, bc, hand] = rest;
  const side = (j: string, c: string) => {
    const f = load(j);
    return f.poses.length ? hitsOf(c).map((t, _, hits) => readSwing(f.poses, t, hand as Hand, f.aspect, hits)).filter((s): s is SwingRead => !!s) : [];
  };
  const a = side(aj, ac), b = side(bj, bc);
  table(basename(ac), a);
  table(basename(bc), b);
  console.log("\nChange, before to after:");
  const filmed = (swings: SwingRead[]) => ({ swings, summary: summarise(swings), view: viewOf(swings, hand as Hand), hand: hand as Hand });
  for (const c of compare(filmed(a), filmed(b))) {
    const m = METRICS.find((x) => x.id === c.id)!;
    console.log(`  ${m.name.padEnd(36)} ${show(c.id, c.before)} -> ${show(c.id, c.after)}  ${showBy(c.id, c.by)}  ${c.real ? "REAL" : WHY_NOT_CALLED[c.why ?? "small"]}  p=${c.p?.toFixed(3)}`);
  }
} else if (what === "thetis") {
  const dir = rest[0];
  type Row = { person: number; swing: SwingRead };
  const rows: Row[] = [];
  let missed = 0;
  for (const f of readdirSync(dir).filter((x) => x.endsWith(".json")).sort()) {
    const clip = load(`${dir}/${f}`);
    // The playing hand is the one that travels further; THETIS doesn't say.
    const travel = (w: number) => clip.poses.slice(1).reduce((n, p, i) => n + Math.hypot(p.p[w].x - clip.poses[i].p[w].x, p.p[w].y - clip.poses[i].p[w].y), 0);
    const hand: Hand = travel(16) >= travel(15) ? "right" : "left";
    const t = hitsByHand(clip.poses, hand, clip.aspect, 1e9)[0];
    const swing = t === undefined ? null : readSwing(clip.poses, t, hand, clip.aspect, [], ALL);
    if (!swing) { missed += 1; continue; }
    rows.push({ person: Number(/p(\d+)/.exec(f)![1]), swing });
  }
  console.log(`${rows.length} swings found, ${missed} clips with none. Camera side on to the swing in ${rows.filter((r) => r.swing.forward).length}.`);
  for (const m of ALL) {
    const got = rows.filter((r) => r.swing.values[m.id] !== undefined);
    const why = new Map<string, number>();
    for (const r of rows) if (r.swing.why[m.id]) why.set(r.swing.why[m.id]!, (why.get(r.swing.why[m.id]!) ?? 0) + 1);
    // How much of the spread is the person, not the moment (ICC 1,1), over people with two or more readable swings.
    const people = [...Map.groupBy(got, (r) => r.person).values()].map((g) => g.map((r) => r.swing.values[m.id]!)).filter((g) => g.length >= 2);
    const all = people.flat(), mean = all.reduce((x, y) => x + y, 0) / all.length, k = all.length / people.length;
    let within = 0, across = 0;
    for (const g of people) {
      const gm = g.reduce((x, y) => x + y, 0) / g.length;
      across += g.length * (gm - mean) ** 2;
      for (const x of g) within += (x - gm) ** 2;
    }
    const msb = across / (people.length - 1), msw = within / (all.length - people.length);
    const icc = (msb - msw) / (msb + (k - 1) * msw);
    console.log(`  ${label(m).padEnd(48)} read on ${got.length} of ${rows.length}  ${[...why].map(([w, n]) => `${w} ${n}`).join(", ")}  ${people.length > 2 ? `person share ${icc.toFixed(2)}, same person's swings vary ${show(m.id, Math.sqrt(msw))} (${people.length} people)` : ""}`);
  }
}
