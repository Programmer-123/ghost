// Brings a new cue library onto the coach page: checks each card fits the form, leaves out the ones that don't belong,
// and keeps only what the page shows.
//
//   node app/coach/cues/make.mjs <folder with squash.json, tennis.json, ...>
//
// A coach picks a card and can change its words before a player sees them, so nothing here is presented as advice from
// us. Where a card came from isn't kept.

import { readFile, readdir, writeFile } from "node:fs/promises";
import path from "node:path";
import { fileURLToPath } from "node:url";

const HERE = path.dirname(fileURLToPath(import.meta.url));
/** Left out: a card that says what one of the nine fixes in fixes.ts already does (they come with a drill), or that
 *  only makes sense inside somebody's drill. */
const OUT = new Set(["sq-firm-wrist-1", "sq-firm-wrist-2", "sq-stay-side-on-1", "sq-shoulder-turn-1", "sq-shoulder-turn-2", "sq-elbow-space-1", "sq-contact-in-front-1", "te-choke-up-1",
  "sq-swing-size-1"]); // the same thing to see as the big backswing on a drop
/** A cue is one thing. These said two. */
const SHORTER = {
  "sq-early-preparation-1": "Get ready really early.",
  "sq-still-body-1": "Keep your body still and let your arm swing through.",
};
const MOST = { fault: 60, cue: 120, when: 120, drill: 220 }; // the form's own limits, and what fits on two lines

/** The sports a player can count In and Out in, as the page asks for it. */
const SPORTS = ["squash", "tennis", "golf", "badminton", "cricket"];

const from = process.argv[2];
if (!from) throw new Error("say which folder the new cards are in");
for (const file of (await readdir(from)).filter((f) => SPORTS.includes(f.replace(/\.json$/, ""))).sort()) {
  const { sport, cards } = JSON.parse(await readFile(path.join(from, file), "utf8"));
  const seen = new Set();
  const kept = cards.filter((c) => !OUT.has(c.id)).map((c) => ({ ...c, cue: SHORTER[c.id] ?? c.cue })).map((c) => {
    for (const [k, most] of Object.entries(MOST)) {
      if (typeof c[k] !== "string" || c[k].length > most || c[k] !== c[k].trim()) throw new Error(`${file} ${c.id}: ${k} doesn't fit`);
    }
    if (!c.fault || !c.cue || !c.shots.length || seen.has(c.id)) throw new Error(`${file} ${c.id}: something is missing, or it is there twice`);
    if (!["forehand", "backhand", "either"].includes(c.side)) throw new Error(`${file} ${c.id}: which side?`);
    seen.add(c.id);
    return { id: c.id, fault: c.fault, cue: /[.!?]$/.test(c.cue) ? c.cue : `${c.cue}.`, when: c.when, drill: c.drill, shots: c.shots, words: c.words, side: c.side };
  });
  await writeFile(path.join(HERE, file), `[\n${kept.map((c) => JSON.stringify(c)).join(",\n")}\n]\n`);
  console.log(`${sport}: ${kept.length} of ${cards.length}`);
}
