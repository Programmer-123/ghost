// The cards a coach picks a cue from. Run from the repo root:
//   JITI_JSX=1 JITI_ALIAS="{\"@/\":\"$PWD/\"}" node --import jiti/register --test app/coach/cues.test.ts

import assert from "node:assert/strict";
import { readFileSync, readdirSync } from "node:fs";
import path from "node:path";
import { test } from "node:test";
import { libraryOf, pick } from "./cues";
import { FIX_IDS } from "./fixes";
import { LIMITS, type CourtAim, type Plan } from "./plan";
import { shotOf } from "../ghost/target/shots";

type Cards = Parameters<typeof pick>[0];
const folder = path.join(import.meta.dirname ?? __dirname, "cues");
const files = readdirSync(folder).filter((f) => f.endsWith(".json"));
const read = (sport: string): Cards => JSON.parse(readFileSync(path.join(folder, `${sport}.json`), "utf8"));
const court = (shot: CourtAim["shot"], stroke: CourtAim["stroke"] = "forehand"): Plan["aim"] => ({ on: "court", stroke, shot, size: "standard" });
const words = (shot: string): Plan["aim"] => ({ on: "words", shot, target: "In" });
const faults = (sport: string, aim: Plan["aim"]) => pick(read(sport), aim);

test("every card fits the form, and none says where it came from", () => {
  assert.ok(files.length >= 2);
  for (const file of files) {
    const cards = read(file.replace(".json", ""));
    assert.equal(new Set(cards.map((c) => c.id)).size, cards.length, file);
    for (const c of cards) {
      assert.ok(c.cue && c.cue.length <= LIMITS.cue && c.drill.length <= LIMITS.drill && c.fault.length <= 60, c.id);
      assert.deepEqual(Object.keys(c).sort(), ["cue", "drill", "fault", "id", "shots", "side", "when", "words"]);
      assert.doesNotMatch(JSON.stringify(c), /youtube|video|channel|https?:|@/i, c.id);
      if (file === "squash.json") for (const s of c.shots) assert.ok(s === "any" || shotOf(s as CourtAim["shot"]), `${c.id}: ${s}`);
    }
  }
});

test("a squash shot always has the nine, and the ones made for it", () => {
  for (const shot of ["straight-drive", "drop", "boast", "lob", "volley-drop"] as const) {
    const list = faults("squash", court(shot));
    assert.equal(list.filter((c) => c.fix).length, FIX_IDS.length);
    assert.equal(new Set(list.map((c) => c.fault)).size, list.length, "no two rows read the same");
  }
  assert.equal(faults("squash", court("drop"))[0].fix, null, "a drop starts with a card made for the drop");
  assert.ok(faults("squash", court("straight-drive"))[0].fix);
});

test("a forehand never gets a backhand's card", () => {
  const cards = read("squash");
  const side = (id: string) => cards.find((c) => c.id === id)?.side;
  assert.ok(faults("squash", court("straight-drive", "forehand")).every((c) => side(c.id) !== "backhand"));
  assert.ok(faults("tennis", words("backhand volley")).every((c) => read("tennis").find((k) => k.id === c.id)!.side !== "forehand"));
});

test("a shot typed in the coach's own words finds its cards", () => {
  const cards = read("tennis");
  const shots = (typed: string) => new Set(pick(cards, words(typed)).flatMap((c) => cards.find((k) => k.id === c.id)!.shots));
  assert.ok(shots("first serve").has("serve"));
  assert.ok(!shots("first serve").has("return of serve"));
  assert.ok(shots("second serve return").has("return of serve"), "a second serve return is a return");
  assert.ok(!shots("second serve return").has("serve"));
  assert.ok(shots("Two-handed backhand, cross-court").has("two-handed backhand"));
  assert.ok(!shots("Two-handed backhand, cross-court").has("one-handed backhand"));
  assert.equal(shots("lob").size, 0);
  assert.equal(shots("").size, 0);
});

test("a list with more than one shot in it says which each is for", () => {
  assert.ok(faults("tennis", words("backhand cross-court")).every((c) => c.shot));
  const kick = faults("tennis", words("kick serve"));
  assert.equal(kick[0].shot, "kick serve", "the closest fit is first");
});

test("the sport picks the file, and a sport with no cards has none", () => {
  assert.equal(libraryOf(court("lob")), "squash");
  assert.equal(libraryOf(words("first serve")), "tennis");
  assert.equal(libraryOf(words("7-iron")), null);
  assert.equal(libraryOf(words("padel lob")), null);
});
