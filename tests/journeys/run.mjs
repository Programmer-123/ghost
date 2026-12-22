// Plays what a coach, a player and a team do with Regroove, on phones in Safari's engine and in Chrome, in about a
// minute:
//
//   npm run test:site                                    # builds the site and plays everything
//   npm run test:site -- --only team,film                # some journeys (part of a name will do)
//   npm run test:site -- --engine webkit                 # one browser
//   npm run test:site -- --dir out/coach                 # a site that's already built
//   npm run test:site -- --url https://getregroove.com/  # the live one, after a release
//
// It ends with 0 when everything passed. A journey that fails leaves a picture of every phone in out/journeys.
// Browsers and what each journey covers: tests/journeys/README.md.

import { spawnSync } from "node:child_process";
import { existsSync } from "node:fs";
import { mkdir, rm } from "node:fs/promises";
import os from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { parseArgs } from "node:util";
import playwright from "playwright";
import { clips } from "./clips.mjs";
import { JOURNEYS } from "./journeys.mjs";
import { phone } from "./phone.mjs";
import { serve } from "./serve.mjs";

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../..");
const OUT = path.join(ROOT, "out/journeys");
const { values: arg } = parseArgs({
  options: { url: { type: "string" }, dir: { type: "string" }, only: { type: "string" }, engine: { type: "string" }, small: { type: "boolean" }, at: { type: "string", default: String(Math.min(6, Math.max(2, os.availableParallelism()))) } },
});

// Playwright's own browsers, or ones named by hand. The cloud machines come with Chromium here, and get-webkit.sh puts
// Safari's engine beside it.
const WHERE = { chromium: [process.env.CHROMIUM, "/opt/pw-browsers/chromium"], webkit: [process.env.WEBKIT, path.join(os.homedir(), ".cache/regroove-webkit/pw_run.sh")] };
const engines = (arg.engine ?? "webkit,chromium").split(",");
for (const e of engines) if (!(e in WHERE)) throw new Error(`--engine is webkit or chromium, not ${e}`);

const names = Object.keys(JOURNEYS).filter((n) => !arg.only || arg.only.split(",").some((o) => n.includes(o.trim())));
if (!names.length) throw new Error(`--only names none of: ${Object.keys(JOURNEYS).join(", ")}`);

const t0 = performance.now();
const since = (t) => `${((performance.now() - t) / 1000).toFixed(1)} s`;

if (!arg.url && !arg.dir) {
  const built = spawnSync(process.execPath, [path.join(ROOT, "site/build.mjs")], { cwd: ROOT, stdio: ["ignore", "ignore", "inherit"] });
  if (built.status !== 0) process.exit(1);
}
const here = arg.url ? null : await serve(path.resolve(arg.dir ?? path.join(ROOT, "out/coach")));
const base = arg.url ? new URL("./", arg.url).href : here.url;

await rm(path.join(OUT, "failed"), { recursive: true, force: true });
await mkdir(path.join(OUT, "failed"), { recursive: true });

const proxy = arg.url && process.env.HTTPS_PROXY ? { proxy: { server: process.env.HTTPS_PROXY } } : {};
const browsers = {};
for (const e of engines) {
  const executablePath = WHERE[e].find((f) => f && existsSync(f));
  browsers[e] = await playwright[e].launch({ ...(executablePath ? { executablePath } : {}), ...proxy }).catch((err) => {
    console.error(`${e} didn't start. tests/journeys/README.md says how to get it.\n${String(err.message).split("\n").slice(0, 6).join("\n")}`);
    process.exit(1);
  });
}

const films = names.some((n) => /film|body/.test(n));
const made = Object.fromEntries(engines.map((e) => [e, films ? clips(ROOT, e) : null]));
for (const m of Object.values(made)) m?.catch(() => {}); // the journey that needs it says so

// The slowest first, so nothing long is left to run on its own at the end.
const SLOW = ["body check", "film check", "film", "coach", "team"];
const rank = (n) => (SLOW.includes(n) ? SLOW.indexOf(n) : SLOW.length);
const jobs = engines.flatMap((engine) => names.map((name) => ({ engine, name }))).sort((a, b) => rank(a.name) - rank(b.name));
const failed = [];
async function play({ engine, name }) {
  const t = performance.now();
  const phones = [];
  const get = async (who, options = {}) => {
    const p = await phone(browsers[engine], engine, base, { who, ...options, small: options.small || arg.small });
    phones.push(p);
    return p;
  };
  let wrong = null;
  try {
    await JOURNEYS[name]({ phone: get, base, engine, small: arg.small, clips: made[engine] });
    const problems = phones.flatMap((p) => p.problems.map((x) => `${p.who}: ${x}`));
    if (problems.length) throw new Error([...new Set(problems)].join("\n"));
  } catch (e) {
    wrong = String(e.message ?? e);
    const problems = phones.flatMap((p) => p.problems.map((x) => `${p.who}: ${x}`)).filter((x) => !wrong.includes(x));
    if (problems.length) wrong += `\n${problems.join("\n")}`;
    for (const p of phones) {
      const file = path.join(OUT, "failed", `${engine}-${name}-${p.who}.png`.replace(/ /g, "-"));
      await p.page.screenshot({ path: file, fullPage: true, timeout: 5000 }).then(() => (wrong += `\n${p.who}'s phone: ${path.relative(ROOT, file)}`), () => {});
    }
    failed.push(`${name} in ${engine}`);
  }
  await Promise.all(phones.map((p) => p.context.close().catch(() => {})));
  console.log(`${wrong ? "FAIL" : "ok  "} ${engine.padEnd(8)} ${name.padEnd(15)} ${since(t)}${wrong ? `\n${wrong.replace(/^/gm, "     ")}` : ""}`);
}
// Without a graphics card, Chrome's body check takes every core. Beside the others on GitHub it went from 100 s to past
// its 150 s limit on a slow day, so it goes first, by itself.
const alone = jobs.findIndex((j) => j.engine === "chromium" && j.name === "body check");
if (alone >= 0) await play(jobs.splice(alone, 1)[0]);
await Promise.all(Array.from({ length: Number(arg.at) }, async () => {
  while (jobs.length) await play(jobs.shift());
}));

await Promise.all(Object.values(browsers).map((b) => b.close()));
here?.stop();
console.log(failed.length ? `\n${failed.length} failed: ${failed.join(", ")}.` : `\nAll ${names.length} journeys passed in ${engines.join(" and ")}, in ${since(t0)}.`);
process.exit(failed.length ? 1 : 0);
