// Tries app/film's sound code on real recordings: does it line up two phones, and does it stop at every shot?
// Prints numbers only. Reads the recordings and writes nothing beside them.
//
//   JITI_JSX=1 node --import jiti/register scripts/film-check.mts line-up <clip> <clip> ...
//   JITI_JSX=1 node --import jiti/register scripts/film-check.mts shots <clip> <times.json> [apart seconds]
//   JITI_JSX=1 node --import jiti/register scripts/film-check.mts sounds <clip>
//
// times.json is a list of true hit times in seconds on the clip's sound clock. Needs ffmpeg.

import { spawnSync } from "node:child_process";
import { readFileSync } from "node:fs";
import { basename } from "node:path";
import { momentsOf, shotsIn } from "../app/film/hits";
import { RATE, impactsIn, middle } from "../app/film/impacts";
import { lineUp, sortTakes } from "../app/film/line-up";

function listen(path: string) {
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
  const heard = rest.map(listen);
  heard.forEach((a, i) => heard.forEach((b, j) => {
    if (i >= j) return;
    const from = performance.now();
    const l = lineUp(a, b);
    console.log(`  ${basename(rest[i])} + ${basename(rest[j])}: ${l.sure ? "LINED UP" : "not sure"}, shift ${l.shift.toFixed(4)} s, rate ${((l.rate - 1) * 1e6).toFixed(1)} ppm, ${l.same} sounds agree, scatter ${(l.scatter * 1000).toFixed(2)} ms, next best ${l.rival.toFixed(2)}, ${Math.round(performance.now() - from)} ms`);
  }));
  console.log("takes:", JSON.stringify(sortTakes(heard).map((t) => t.clips.map((c) => basename(rest[c.clip])))));
} else if (what === "shots") {
  const heard = listen(rest[0]);
  const truth = (JSON.parse(readFileSync(rest[1], "utf8")) as number[]).sort((a, b) => a - b);
  const moments = momentsOf({ clips: [{ clip: 0, shift: 0, rate: 1, by: null }] }, [heard]);
  for (const apart of rest[2] ? [Number(rest[2])] : [1, 1.5, 2]) {
    for (const reach of [6, 10, 14, 18, 22, 26, 34]) {
      const found = shotsIn(moments, { apart, reach });
      const off = truth.map((t) => found.reduce((best, x) => (Math.abs(x.t - t) < Math.abs(best) ? x.t - t : best), Infinity));
      const near = off.filter((d) => Math.abs(d) <= 0.5);
      console.log(`  apart ${apart} reach ${reach}: ${found.length} stops, ${near.length} of ${truth.length} true hits within 0.5 s, ${off.filter((d) => Math.abs(d) <= 0.05).length} within 0.05 s, stops with no true hit within 1 s ${found.filter((x) => truth.every((t) => Math.abs(t - x.t) > 1)).length}, middle miss ${(middle(near.map(Math.abs)) * 1000).toFixed(0)} ms`);
    }
  }
  const level = [...moments].sort((a, b) => b.loud - a.loud)[Math.floor(moments.length / 10)]?.loud ?? 0;
  console.log("  true hits' loudness against the loudest tenth, dB:", truth.map((t) => { const m = moments.filter((x) => Math.abs(x.t - t) <= 0.04).sort((a, b) => b.loud - a.loud)[0]; return m ? Math.round(m.loud - level) : "none"; }).join(" "));
} else if (what === "sounds") {
  console.log(listen(rest[0]).impacts.map((i) => `${i.t.toFixed(2)}/${i.sharp.toFixed(0)}/${i.loud.toFixed(0)}`).join(" "));
} else {
  console.error("Say line-up, shots or sounds.");
  process.exit(2);
}
