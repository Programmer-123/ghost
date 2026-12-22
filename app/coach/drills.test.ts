// The drills a coach can swap in. Run from the repo root as cues.test.ts is.

import assert from "node:assert/strict";
import { readFileSync, readdirSync } from "node:fs";
import path from "node:path";
import { test } from "node:test";
import { SHOTS } from "../ghost/target/shots";
import { pick, type Card } from "./cues";
import { FEW_DRILLS, drillNow, others, suits, type Drill } from "./drills";
import { FIXES } from "./fixes";
import { LIMITS, type CourtAim, type Plan } from "./plan";

const here = import.meta.dirname ?? __dirname;
const read = <T>(folder: string, sport: string): T => JSON.parse(readFileSync(path.join(here, folder, `${sport}.json`), "utf8"));
const files = readdirSync(path.join(here, "drills")).filter((f) => f.endsWith(".json")).map((f) => f.replace(".json", ""));
const court = (shot: CourtAim["shot"], stroke: CourtAim["stroke"] = "forehand"): Plan["aim"] => ({ on: "court", stroke, shot, size: "standard" });
const words = (shot: string): Plan["aim"] => ({ on: "words", shot, target: "In" });
const cards = (sport: string, aim: Plan["aim"]): Card[] => pick(read<Parameters<typeof pick>[0]>("cues", sport), aim);
const offered = (sport: string, aim: Plan["aim"], c: Pick<Card, "cue" | "drill" | "fix">) => others(read<Drill[]>("drills", sport), { aim, cue: c.cue, drill: c.drill, fix: c.fix }, cards(sport, aim));

test("every drill fits the form, and none says where it came from", () => {
  assert.deepEqual(files, ["squash", "tennis"]);
  for (const sport of files) {
    const all = read<Drill[]>("drills", sport);
    assert.equal(new Set(all.map((d) => d.drill)).size, all.length);
    for (const d of all) {
      assert.deepEqual(Object.keys(d).sort(), ["drill", "easier", "goes", "harder", "stroke"]);
      assert.ok(d.drill && d.drill.length <= LIMITS.drill && d.easier.length <= LIMITS.step && d.harder.length <= LIMITS.step && d.goes.length, d.drill);
      assert.doesNotMatch(JSON.stringify(d), /youtube|video|channel|https?:|@/i, d.drill);
    }
  }
});

test("a drill is only offered for its own shot and side", () => {
  assert.ok(suits("backhand drive", court("straight-drive", "backhand")));
  assert.ok(suits("general", court("lob")));
  assert.ok(!suits("backhand drive", court("straight-drive", "forehand")));
  assert.ok(!suits("volley", court("straight-drive")));
  assert.ok(!suits("drive", court("volley-drop")));
  assert.ok(!suits("volley drop", court("drop")));
  assert.ok(suits("serve", words("Second serve")));
  assert.ok(!suits("return of serve", words("Second serve")));
  assert.ok(!suits("two-handed backhand", words("one handed backhand")));
  assert.ok(suits("two-handed backhand", words("Backhand down the line")));
  assert.ok(suits("groundstrokes", words("forehand")));
});

test("the others are for the same fix, few, and never the one they have", () => {
  let some = 0;
  const aims: [string, Plan["aim"]][] = [...SHOTS.flatMap((s) => [["squash", court(s.id)], ["squash", court(s.id, "backhand")]] as [string, Plan["aim"]][]), ...["first serve", "forehand", "two-handed backhand", "one-handed backhand", "volley"].map((w) => ["tennis", words(w)] as [string, Plan["aim"]])];
  for (const [sport, aim] of aims) for (const c of cards(sport, aim)) {
    const list = offered(sport, aim, c);
    assert.ok(list.length <= FEW_DRILLS);
    for (const d of list) assert.ok(d.drill !== c.drill && d.goes.includes(c.id) && suits(d.stroke, aim), `${c.id}: ${d.drill}`);
    some += Number(list.length > 0);
  }
  assert.ok(some > 100, `${some} cards have another drill`);
  const wrist = FIXES.find((f) => f.id === "firm_wrist")!;
  assert.ok(offered("squash", court("straight-drive"), { cue: wrist.cue, drill: wrist.drill, fix: "firm_wrist" }).length > 0, "the nine have theirs too");
});

test("a coach's own words get no guesses", () => {
  assert.deepEqual(offered("tennis", words("forehand"), { cue: "Something only Sam says.", drill: "Sam's own drill.", fix: null }), []);
  assert.equal(drillNow(read<Drill[]>("drills", "tennis"), { drill: "Sam's own drill." }), undefined);
  assert.equal(drillNow(read<Drill[]>("drills", "tennis"), { drill: "" }), undefined);
});
