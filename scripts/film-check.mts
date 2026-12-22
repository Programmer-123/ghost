// Tries app/film's sound code on real recordings: does it line up two phones, and does it stop at every shot?
// Prints numbers only. Reads the recordings and writes nothing beside them.
//
//   JITI_JSX=1 node --import jiti/register scripts/film-check.mts line-up <clip> <clip> ...
//   JITI_JSX=1 node --import jiti/register scripts/film-check.mts shots <clip> <times.json> [apart seconds] [--sport squash|tennis|golf] [--old <another copy of this repo>]
//   JITI_JSX=1 node --import jiti/register scripts/film-check.mts sounds <clip>
//   JITI_JSX=1 node --import jiti/register scripts/film-check.mts watch <clip> <Sensor Logger .zip or .csv>
//
// times.json is a list of true hit times in seconds on the clip's sound clock. Needs ffmpeg.
// --sport uses that sport's own rule, as the page does. --old runs the same clip through the code in another copy of the
// repo as well, so before and after are printed one above the other: git worktree add ../ghost-before <commit>

import { spawnSync } from "node:child_process";
import { readFileSync } from "node:fs";
import { basename, resolve } from "node:path";
import { momentsOf, shotsIn } from "../app/film/hits";
import { RATE, impactsIn, middle } from "../app/film/impacts";
import { lineUp, lineUpWatch, sortTakes } from "../app/film/line-up";
import { findingFor } from "../app/film/session";
import { asHeard, openWatch } from "../app/film/watch";

type Code = { impactsIn: typeof impactsIn; momentsOf: typeof momentsOf; shotsIn: typeof shotsIn; findingFor: typeof findingFor };
const NOW: Code = { impactsIn, momentsOf, shotsIn, findingFor };
/** The same four functions from another copy of the repo. */
async function codeIn(repo: string): Promise<Code> {
  const [i, h, s] = await Promise.all(["impacts", "hits", "session"].map((f) => import(resolve(repo, `app/film/${f}.ts`))));
  return { impactsIn: i.impactsIn, momentsOf: h.momentsOf, shotsIn: h.shotsIn, findingFor: s.findingFor };
}

function listen(path: string, impactsIn: Code["impactsIn"] = NOW.impactsIn) {
  const got = spawnSync("ffmpeg", ["-v", "error", "-i", path, "-map", "0:a:0", "-ac", "1", "-ar", String(RATE), "-f", "f32le", "-"], { maxBuffer: 2 ** 31 - 1 });
  if (got.status !== 0) throw new Error(`${basename(path)}: ${got.stderr}`);
  const x = new Float32Array(got.stdout.buffer.slice(got.stdout.byteOffset, got.stdout.byteOffset + got.stdout.byteLength - (got.stdout.byteLength % 4)));
  const from = performance.now();
  const heard = impactsIn(x);
  console.log(`${basename(path)}: ${heard.seconds.toFixed(1)} s, ${heard.impacts.length} sharp sounds, read in ${Math.round(performance.now() - from)} ms`);
  return heard;
}

const [what, ...rest] = process.argv.slice(2);
if (what === "line-up") {
  const heard = rest.map((path) => listen(path));
  heard.forEach((a, i) => heard.forEach((b, j) => {
    if (i >= j) return;
    const from = performance.now();
    const l = lineUp(a, b);
    console.log(`  ${basename(rest[i])} + ${basename(rest[j])}: ${l.sure ? "LINED UP" : "not sure"}, shift ${l.shift.toFixed(4)} s, rate ${((l.rate - 1) * 1e6).toFixed(1)} ppm, ${l.same} sounds agree, scatter ${(l.scatter * 1000).toFixed(2)} ms, next best ${l.rival.toFixed(2)}, ${Math.round(performance.now() - from)} ms`);
  }));
  console.log("takes:", JSON.stringify(sortTakes(heard).map((t) => t.clips.map((c) => basename(rest[c.clip])))));
} else if (what === "shots") {
  const flag = (name: string) => { const at = rest.indexOf(name); return at < 0 ? undefined : rest.splice(at, 2)[1]; };
  const [old, sport] = [flag("--old"), flag("--sport") as Parameters<typeof findingFor>[0] | undefined];
  const truth = (JSON.parse(readFileSync(rest[1], "utf8")) as number[]).sort((a, b) => a - b);
  const codes: [string, Code][] = [...(old ? [["before", await codeIn(old)] as [string, Code]] : []), [old ? "after " : "", NOW]];
  const read = codes.map(([name, code]) => ({ name, code, moments: code.momentsOf({ clips: [{ clip: 0, shift: 0, rate: 1, by: null }] }, [listen(rest[0], code.impactsIn)]) }));
  const aparts = rest[2] ? [Number(rest[2])] : sport ? [undefined] : [1, 1.5, 2];
  for (const apart of aparts) {
    for (const reach of [6, 10, 14, 18, 22, 26, 34]) {
      for (const { name, code, moments } of read) {
        const finding = { ...(sport ? code.findingFor(sport, reach) : { apart: 1, reach }), ...(apart === undefined ? {} : { apart }) };
        const found = code.shotsIn(moments, finding);
        const off = truth.map((t) => found.reduce((best, x) => (Math.abs(x.t - t) < Math.abs(best) ? x.t - t : best), Infinity));
        const near = off.filter((d) => Math.abs(d) <= 0.5);
        console.log(`  ${name}${name && " "}apart ${finding.apart} reach ${reach}: ${found.length} stops, ${near.length} of ${truth.length} true hits within 0.5 s, ${off.filter((d) => Math.abs(d) <= 0.05).length} within 0.05 s, stops with no true hit within 1 s ${found.filter((x) => truth.every((t) => Math.abs(t - x.t) > 1)).length}, middle miss ${(middle(near.map(Math.abs)) * 1000).toFixed(0)} ms`);
      }
    }
  }
  for (const { name, moments } of read) {
    const level = [...moments].sort((a, b) => b.loud - a.loud)[Math.floor(moments.length / 10)]?.loud ?? 0;
    console.log(`  ${name}${name && " "}true hits' loudness against the loudest tenth, dB:`, truth.map((t) => { const m = moments.filter((x) => Math.abs(x.t - t) <= 0.04).sort((a, b) => b.loud - a.loud)[0]; return m ? Math.round(m.loud - level) : "none"; }).join(" "));
  }
} else if (what === "sounds") {
  console.log(listen(rest[0]).impacts.map((i) => `${i.t.toFixed(2)}/${i.sharp.toFixed(0)}/${i.loud.toFixed(0)}`).join(" "));
} else if (what === "watch") {
  const heard = listen(rest[0]);
  const w = await openWatch(new File([readFileSync(rest[1])], basename(rest[1])));
  if (!w) throw new Error("no watch recording in that file");
  console.log(`  watch: ${w.seconds.toFixed(1)} s, ${w.hz.toFixed(1)} a second, ${w.knocks.length} knocks, ${w.turning ? "has" : "no"} turning speed, starts ${new Date(w.from).toISOString()}`);
  const l = lineUpWatch(heard, asHeard(w));
  console.log(`  ${l.sure ? "LINED UP" : "not sure"}: clip starts at ${new Date(w.from - l.shift * 1000).toISOString()} by the watch, ${l.same} knocks heard, scatter ${(l.scatter * 1000).toFixed(1)} ms, next best ${l.rival.toFixed(2)}`);
  for (const k of w.knocks) {
    const t = ((k.at - w.from) / 1000) * l.rate + l.shift;
    if (t < 0 || t > heard.seconds) continue;
    const near = heard.impacts.reduce((best, x) => (Math.abs(x.t - t) < Math.abs(best) ? x.t - t : best), Infinity);
    console.log(`  knock at ${t.toFixed(2)} s: nearest sound ${(near * 1000).toFixed(0)} ms away, ${k.turn === null ? "" : `${Math.round(k.turn)} deg/s, `}${k.pull.toFixed(1)} g`);
  }
} else {
  console.error("Say line-up, shots, sounds or watch.");
  process.exit(2);
}
