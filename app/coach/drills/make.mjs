// Brings the drill library onto the coach page: keeps the short ones a player can do alone or with a simple feed, that
// go with a card in cues/, and only the words the page shows.
//
//   node app/coach/drills/make.mjs <folder with drills-squash.json, drills-tennis.json, ...>
//
// Claude read these out of what coaches say and no person has checked them, so a player only ever sees one their own
// coach has picked. Where a drill came from isn't kept, nor how many coaches teach it, which isn't known well enough
// to show or to sort by. Neither is a drill's id, because ids change when the library is made again.

import { readFile, readdir, writeFile } from "node:fs/promises";
import path from "node:path";
import { fileURLToPath } from "node:url";

const HERE = path.dirname(fileURLToPath(import.meta.url));
const SPORTS = ["squash", "tennis", "golf", "badminton", "cricket"]; // the ones with cards in cues/
const DRILL = 220; // LIMITS.drill in plan.ts
const STEP = 160; // LIMITS.step
/** The cards in cues.ts that aren't in the library, and the ones in it that say the same thing. */
const SAME = [
  [/^sq-firm-wrist-/, "firm_wrist"],
  [/^sq-stay-side-on-|^sq-chest-closed-/, "turn_shoulders_less"],
  [/^sq-shoulder-turn-/, "turn_shoulders_more"],
  [/^sq-contact-in-front-|^sq-contact-point-/, "contact_forward"],
  [/^sq-let-ball-come-/, "contact_back"],
  [/^sq-arm-extension-|^sq-straighten-the-arm-/, "straighten_elbow"],
  [/^sq-racket-head-up-|^sq-cocked-wrist-/, "hold_wrist_cock"],
  [/^sq-get-low-|^sq-bend-knees-/, "low"],
  [/^sq-space-(to|from)-ball-|^sq-ball-distance-/, "room"],
];
const SOURCE = /youtube|video|channel|subscrib|https?:|@/i;

const from = process.argv[2];
if (!from) throw new Error("say which folder the drills are in");
for (const file of (await readdir(from)).sort()) {
  const sport = /^drills-(\w+)\.json$/.exec(file)?.[1];
  if (!sport || !SPORTS.includes(sport)) continue;
  const { drills } = JSON.parse(await readFile(path.join(from, file), "utf8"));
  const kept = [];
  const seen = new Set();
  for (const d of drills) {
    // A warning goes with the drill or the drill doesn't go.
    const does = [d.short, d.safety].map((s) => s.trim()).filter(Boolean).join(" ");
    if (!d.page_ok || !d.alone_or_feed || !d.short || !d.cues.length || does.length > DRILL || seen.has(does) || SOURCE.test(JSON.stringify([does, d.easier, d.harder]))) continue;
    seen.add(does);
    const way = (s) => (s.trim().length <= STEP ? s.trim() : "");
    const goes = new Set(d.cues.flatMap((id) => [id, ...SAME.filter(([re]) => re.test(id)).map(([, own]) => own)]));
    kept.push({ drill: does, stroke: d.stroke, easier: way(d.easier), harder: way(d.harder), goes: [...goes] });
  }
  await writeFile(path.join(HERE, `${sport}.json`), `[\n${kept.map((d) => JSON.stringify(d)).join(",\n")}\n]\n`);
  console.log(`${sport}: ${kept.length} of ${drills.length}`);
}
