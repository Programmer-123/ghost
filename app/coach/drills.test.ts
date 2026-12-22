// The drills a coach can swap in. Run from the repo root as cues.test.ts is.

import assert from "node:assert/strict";
import { readFileSync, readdirSync } from "node:fs";
import path from "node:path";
import { test } from "node:test";
import { SHOTS } from "../ghost/target/shots";
import { pick, type Card } from "./cues";
import { FEW_DRILLS, drillNow, drillsIn, otherWay, others, suits, type Drill } from "./drills";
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

test("a left-hander's drills are the other way round", async () => {
  assert.equal(otherWay("Hold your left hand out in front. Stop when your racket hand reaches the left hand."), "Hold your right hand out in front. Stop when your racket hand reaches the right hand.");
  assert.equal(otherWay("Right-handers: step out with the left, push off the right leg."), "Left-handers: step out with the right, push off the left leg.");
  assert.equal(otherWay("Ball goes slightly in front and to the right."), "Ball goes slightly in front and to the left.");
  // Correct, and exactly, are not sides.
  for (const same of ["Move to the right spot and height.", "Stand with a wall right behind you.", "Stop right at contact.", "Repeat until right, then hit.", "Film whether the elbow stays right; if so, serve."]) assert.equal(otherWay(same), same);
  let turned = 0;
  for (const sport of files) {
    const all = read<Drill[]>("drills", sport);
    assert.deepEqual(await drillsIn(sport, "right"), all);
    const left = await drillsIn(sport, "left");
    left.forEach((d, i) => {
      assert.ok(d.drill.length <= LIMITS.drill && d.easier.length <= LIMITS.step && d.harder.length <= LIMITS.step, d.drill);
      for (const [was, now] of [[all[i].drill, d.drill], [all[i].easier, d.easier], [all[i].harder, d.harder]]) {
        const [from, to] = [was.split(/\b/), now.split(/\b/)];
        // A "right" left as it was has to be one of these. A new drill that says a side some other way stops here.
        from.forEach((w, n) => {
          if (/^right$/i.test(w) && to[n] === w) assert.match(from.slice(Math.max(0, n - 2), n + 3).join(""), /right (?:into|behind|at|spot|time|in|off)\b|(?:is|are|until|feels|stays) right/i, was);
        });
        turned += Number(was !== now);
      }
    });
  }
  assert.ok(turned > 40, `${turned} drills`);
});
