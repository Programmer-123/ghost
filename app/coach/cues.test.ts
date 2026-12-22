// The cards a coach picks a cue from. Run from the repo root:
//   JITI_JSX=1 JITI_ALIAS="{\"@/\":\"$PWD/\"}" node --import jiti/register --test app/coach/cues.test.ts

import assert from "node:assert/strict";
import { readFileSync, readdirSync } from "node:fs";
import path from "node:path";
import { test } from "node:test";
import { isFeed, libraryOf, pick } from "./cues";
import { FIX_IDS } from "./fixes";
import { LIMITS, type CourtAim, type Plan } from "./plan";
import { SHOTS, shotOf } from "../ghost/target/shots";

type Cards = Parameters<typeof pick>[0];
const folder = path.join(import.meta.dirname ?? __dirname, "cues");
const files = readdirSync(folder).filter((f) => f.endsWith(".json"));
const read = (sport: string): Cards => JSON.parse(readFileSync(path.join(folder, `${sport}.json`), "utf8"));
const court = (shot: CourtAim["shot"], stroke: CourtAim["stroke"] = "forehand"): Plan["aim"] => ({ on: "court", stroke, shot, size: "standard" });
const words = (shot: string): Plan["aim"] => ({ on: "words", shot, target: "In" });
const faults = (sport: string, aim: Plan["aim"]) => pick(read(sport), aim);

test("every card fits the form, and none says where it came from", () => {
  assert.deepEqual(files, ["badminton.json", "cricket.json", "golf.json", "squash.json", "tennis.json"]);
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
  const fourth = (shot: CourtAim["shot"]) => faults("squash", court(shot))[3];
  assert.equal(fourth("drop").fix, null, "after the three every shot starts with, a drop has a card made for the drop");
  assert.ok(fourth("straight-drive").fix);
});

test("what a squash coach says most is at the top, whatever the shot", () => {
  for (const shot of SHOTS) assert.deepEqual(faults("squash", court(shot.id)).slice(0, 3).map((c) => c.fault), ["Standing too tall", "Too close to the ball", "Reaching from too far away"]);
});

test("every card comes with something to do on court, that fits the shot", () => {
  const golf = faults("golf", words("bunker shot"));
  assert.ok(golf.every((c) => /Play 20|at half pace/.test(c.feed)), "a golfer is never told to drop-feed");
  const aims = [...SHOTS.flatMap((s) => [court(s.id), court(s.id, "backhand")]), ...["first serve", "second serve return", "forehand", "one-handed backhand", "volley", "drop volley", "kick serve", "blocked return"].map(words)];
  for (const aim of aims) {
    const list = faults(aim.on === "court" ? "squash" : "tennis", aim);
    assert.ok(list.length > 0, aim.shot);
    for (const c of list) {
      const drill = c.drill || c.feed;
      assert.ok(drill && drill.length <= LIMITS.drill, `${aim.shot}: ${c.id}`);
      assert.equal(isFeed(drill), !c.drill, "a card's own drill is never taken for a plain feed");
    }
  }
  const feed = (shot: string) => faults("tennis", words(shot))[0].feed;
  assert.match(feed("second serve return"), /serves hit to you/);
  assert.match(feed("first serve"), /^Hit 20 serves/);
  assert.match(feed("volley"), /at the net/);
  assert.ok(faults("tennis", words("first serve")).every((c) => /^Hit 20 serves/.test(c.feed)), "and so do the cards for every shot");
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
  const two = pick(cards, words("Two-handed backhand, cross-court")).map((c) => cards.find((k) => k.id === c.id)!);
  assert.ok(two.every((c) => c.shots.some((s) => s !== "one-handed backhand")), "nothing that is only for a one-hander");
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
  assert.equal(libraryOf(words("7-iron")), "golf");
  assert.equal(libraryOf(words("badminton low serve")), "badminton", "said outright, whatever the shot is called");
  assert.equal(libraryOf(words("backhand clear")), "badminton", "a shot only one sport has");
  assert.equal(libraryOf(words("cover drive")), "cricket");
  assert.equal(libraryOf(words("driver")), "golf");
  assert.equal(libraryOf(words("padel lob")), null);
  assert.equal(libraryOf(words("squash serve")), null, "squash is picked on the court");
});

test("the shots a coach starts from in golf, badminton and cricket all have cards, the closest first", () => {
  for (const [sport, shot, first] of [["golf", "7-iron", /iron|full swing/], ["golf", "driver", /driver/], ["golf", "pitch from 40 yards", /pitch/], ["golf", "bunker shot", /bunker/], ["badminton", "backhand clear", /clear/], ["badminton", "smash", /smash/], ["cricket", "pull shot", /pull/], ["cricket", "cover drive", /drive/]] as const) {
    const list = faults(sport, words(shot));
    assert.ok(list.length >= 4, `${shot}: ${list.length}`);
    assert.match(read(sport).find((c) => c.id === list[0].id)!.shots.join(), first, shot);
    assert.equal(new Set(list.map((c) => c.id)).size, list.length);
  }
});
