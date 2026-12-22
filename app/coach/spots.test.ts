// The ready-made shots in every sport but squash, and their drawings. Run from the repo root:
//   JITI_JSX=1 JITI_ALIAS="{\"@/\":\"$PWD/\"}" node --import jiti/register --test app/coach/spots.test.ts

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import path from "node:path";
import { test } from "node:test";
import { BADMINTON, CRICKET, PADEL, PICKLE, TABLE, TENNIS } from "./courts";
import { isFeed, libraryOf, pick } from "./cues";
import { FEWEST, LIMITS, type Plan } from "./plan";
import { STEPS } from "./practice";
import { WIDE, drawing } from "./scene";
import { WORD_SPORTS } from "./sport";
import { SPOTS, sceneOf, spotOf, spotsFor, type Spot, type Way } from "./spots";

const aimOf = (s: Spot): Plan["aim"] => ({ on: "words", shot: s.shot, target: s.target, sport: s.sport, spot: s.id });
const ways = (s: Spot): Way[] => [s.easier, s.harder, ...(s.move ? [s.move] : []), ...(s.mix ? [s.mix] : [])];

test("every sport the form names has shots to start from, each with a name of its own", () => {
  for (const sport of WORD_SPORTS) assert.ok(sport === "other" || spotsFor(sport).length >= 3, sport);
  assert.equal(new Set(SPOTS.map((s) => s.id)).size, SPOTS.length);
  assert.equal(new Set(SPOTS.map((s) => `${s.sport} ${s.shot}`)).size, SPOTS.length);
  for (const s of SPOTS) assert.match(s.id, /^[a-z]{2}(-[a-z0-9]+)+$/, "short, and safe in a link");
});

test("a shot's id, name and target stay as they shipped, because links and phones hold them", () => {
  // Change nothing here. A better target is a new shot with a new id.
  assert.deepEqual(SPOTS.map((s) => `${s.id} | ${s.shot} | ${s.target}`), readFileSync(path.join(import.meta.dirname ?? __dirname, "spots.shipped.txt"), "utf8").trimEnd().split("\n"));
});

test("everything a shot says fits where it is shown, and is a sentence a player can read", () => {
  for (const s of SPOTS) {
    assert.ok(s.shot.length <= LIMITS.shot && s.target.length <= LIMITS.aim, s.id);
    assert.match(s.target, /^[A-Z].*[^.]$/, `${s.id}: a target has no full stop, because the page puts one after it`);
    assert.ok(s.ask.endsWith("?") && s.ask.length <= 40, s.id);
    for (const words of [s.lay, s.play, ...ways(s).map((w) => w.how)]) assert.match(words, /^[A-Z].*\.$/, s.id);
    for (const w of ways(s)) assert.ok(w.how.length <= LIMITS.step && w.name.length <= 28 && w.did.length <= 40, `${s.id}: ${w.name}`);
    assert.doesNotMatch(JSON.stringify([s.shot, s.target, s.ask, s.lay, s.play, ...ways(s)]), /[\u2013\u2014!]|\bsimply\b/, s.id);
    if (s.sport === "badminton") assert.doesNotMatch(JSON.stringify([s.target, s.lay, s.play, ...ways(s).map((w) => w.how)]), /\bballs?\b/, s.id);
  }
});

test("a player is told what to put down, who puts the ball in play and who counts", () => {
  for (const s of SPOTS) {
    assert.match(s.play, /\bcounts?\b/i, s.id);
    assert.match(s.play, /on your own|somebody/i, s.id);
    assert.match(s.lay, /\b(is in|is in too|is out|doesn't count|check a close one|every ball from level)\b/, `${s.id}: what a ball on the edge is`);
  }
});

test("every drawing holds its whole target, at every step, for either hand", () => {
  for (const s of SPOTS) {
    for (const flip of s.sided ? [false, true] : [false]) {
      for (const step of STEPS) {
        const d = drawing(sceneOf(s, step), flip);
        assert.ok(d.target.length > 0 && d.high > 90 && d.high < 900, `${s.id} ${step}: ${d.high}`);
        for (const [x, y] of d.target.flat()) assert.ok(x > -8 && x < WIDE + 8 && y > -8 && y < d.high + 8, `${s.id} ${step} ${flip}: ${x}, ${y}`);
        const long = d.word.text.length * 14.5;
        const [l, r] = d.word.anchor === "middle" ? [d.word.x - long / 2, d.word.x + long / 2] : d.word.anchor === "start" ? [d.word.x, d.word.x + long] : [d.word.x - long, d.word.x];
        assert.ok(l > -6 && r < WIDE + 6 && d.word.y > 10 && d.word.y < d.high + 6, `${s.id} ${step} ${flip}: the word runs off, ${l} to ${r} at ${d.word.y}`);
      }
    }
  }
});

test("a target is inside its court, over the net, and on the line the words say", () => {
  const courts = { tennis: { half: TENNIS.single, ...TENNIS }, padel: PADEL, badminton: { half: BADMINTON.double, ...BADMINTON }, "table tennis": TABLE, pickleball: PICKLE };
  for (const [sport, c] of Object.entries(courts)) {
    for (const s of spotsFor(sport as Spot["sport"])) {
      for (const step of STEPS) {
        for (const [x, z] of sceneOf(s, step).target.flat()) assert.ok(Math.abs(x) <= c.half + 1e-9 && z >= c.net - 1e-9 && z <= c.long + 1e-9, `${s.id} ${step}: ${x}, ${z}`);
      }
    }
  }
  const spread = (id: string, step: 0 | 1 | 4 = 1) => {
    const at = sceneOf(SPOTS.find((s) => s.id === id)!, step).target.flat();
    return { near: Math.min(...at.map((a) => a[1])), far: Math.max(...at.map((a) => a[1])), wide: Math.max(...at.map((a) => a[0])) - Math.min(...at.map((a) => a[0])) };
  };
  const about = (a: number, b: number, what: string) => assert.ok(Math.abs(a - b) < 0.02, `${what}: ${a}, ${b}`);
  for (const s of SPOTS.filter((x) => x.set)) {
    about(spread(s.id).far - TENNIS.net, 6.4, "a serve is in up to the service line");
    about(spread(s.id).near, TENNIS.net, "and from the net");
    about(spread(s.id).wide, 2 * 0.6858, "a third of the box is two 27-inch rackets");
  }
  about(spread("pa-lob").near - PADEL.net, 6.95, "a lob is in from the service line");
  about(spread("ba-low-serve").near - BADMINTON.net, 1.98, "a low serve starts at the short line");
  about(BADMINTON.long - spread("ba-high-serve").near, 0.76, "a high serve is between the two back lines");
  about(spread("pb-dink").far - PICKLE.net, 2.13, "the kitchen is seven feet deep");
  about(-spread("cr-seam").far, 6, "seam pitches 6 to 8 metres out");
  about(-spread("cr-seam").near, 8, "seam pitches 6 to 8 metres out");
  about(-spread("cr-spin").near, 6, "spin pitches 4 to 6 metres out");
  about(spread("cr-straight-drive").far, CRICKET.long + 0.6, "the cones are level with the far stumps");
});

test("the harder target is the smaller one, and the easier the bigger", () => {
  const area = (s: Spot, step: 0 | 1 | 4) => sceneOf(s, step).target.reduce((all, ring) => all + Math.abs(ring.reduce((n, [x, z], i) => { const [u, w] = ring[(i + 1) % ring.length]; return n + x * w - u * z; }, 0) / 2), 0);
  for (const s of SPOTS) {
    if (/target$/.test(s.easier.name) && s.easier.scene) assert.ok(area(s, 0) > area(s, 1) * 1.2, s.id);
    if (/target$/.test(s.harder.name) && s.harder.scene) assert.ok(area(s, 4) < area(s, 1) * 0.8, s.id);
  }
});

test("every tennis serve is there: first and second, to all three places, from both sides, into the right box", () => {
  const serves = SPOTS.filter((s) => s.set);
  assert.equal(serves.length, 12);
  assert.equal(new Set(serves.map((s) => `${s.set!.name} ${s.set!.side} ${s.set!.to}`)).size, 12);
  for (const s of serves) {
    const { side, to } = s.set!;
    const { target, you } = sceneOf(s, 1);
    const x = target.flat().map((at) => at[0]);
    const right = side === "deuce";
    assert.ok(right ? you![0] > 0 && Math.max(...x) <= 1e-9 : you![0] < 0 && Math.min(...x) >= -1e-9, `${s.id}: a serve goes across court`);
    const edges = x.map(Math.abs);
    const [inner, outer] = [Math.min(...edges), Math.max(...edges)];
    assert.ok(to === "wide" ? Math.abs(outer - TENNIS.single) < 1e-9 : to === "T" ? inner < 1e-9 : inner > 1.3 && outer < 2.8, `${s.id}: ${inner} to ${outer}`);
    assert.match(s.shot, new RegExp(`${side}$`));
    assert.match(s.play, right ? /deuce side, right of the middle/ : /ad side, left of the middle/);
  }
});

const cards = (sport: string) => JSON.parse(readFileSync(path.join(import.meta.dirname ?? __dirname, "cues", `${sport}.json`), "utf8")) as Parameters<typeof pick>[0];

test("a ready-made shot is one tap from its own faults, and never another shot's", () => {
  const bare = SPOTS.filter((s) => s.cards.length === 0).map((s) => s.id);
  assert.deepEqual(bare, ["go-putt-short", "go-putt-long", "pa-serve", "pa-lob", "pa-volley", "pa-bandeja", "pa-back-glass", "ba-high-serve", "tt-short-serve", "tt-long-serve", "tt-forehand-cross", "tt-backhand-cross", "pb-serve", "pb-third-shot-drop", "pb-dink"], "the ones with no cards for them yet, and no more");
  for (const s of SPOTS) {
    const aim = aimOf(s);
    if (bare.includes(s.id)) {
      assert.equal(libraryOf(aim), null, `${s.id}: better no list than another shot's`);
      continue;
    }
    assert.equal(libraryOf(aim), s.sport);
    const all = cards(s.sport);
    const known = new Set(all.flatMap((c) => c.shots));
    for (const name of s.cards) assert.ok(name === "any" || known.has(name), `${s.id}: no card is for a "${name}"`);
    for (const id of s.not ?? []) assert.ok(all.some((c) => c.id === id), `${s.id}: ${id}`);
    const list = pick(all, aim);
    assert.ok(list.length > 0, s.id);
    assert.equal(new Set(list.map((c) => c.id)).size, list.length);
    for (const c of list) {
      const drill = c.drill || c.feed;
      assert.ok(drill && drill.length <= LIMITS.drill, `${s.id}: ${c.id}`);
      assert.equal(isFeed(drill), !c.drill);
    }
    // Not one that is only for another shot: a serve's never beside a backhand, nor the other hand's.
    const kept = (id: string) => all.find((c) => c.id === id)!;
    const serve = /\bserve\b/.test(s.shot) && !/^return/.test(s.shot);
    for (const c of list) {
      const { shots, side } = kept(c.id);
      if (!serve) assert.ok(!shots.every((x) => /\bserve$/.test(x) && x !== "return of serve"), `${s.id}: ${c.fault}`);
      if (/^forehand/.test(s.shot)) assert.notEqual(side, "backhand", c.id);
      if (/^backhand/.test(s.shot)) assert.notEqual(side, "forehand", c.id);
    }
  }
});

test("the faults at the top are the shot's own", () => {
  const first = (id: string) => {
    const s = SPOTS.find((x) => x.id === id)!;
    const all = cards(s.sport);
    return all.find((c) => c.id === pick(all, aimOf(s))[0].id)!.shots.join();
  };
  for (const [id, own] of [["te-serve-1-t-ad", /serve/], ["te-serve-2-wide-deuce", /serve/], ["te-backhand-cross", /backhand/], ["te-volley", /volley/], ["te-return", /return/], ["go-chip", /chip/], ["go-7-iron", /iron/], ["go-driver", /driver/], ["ba-smash", /smash/], ["ba-drop", /drop/], ["cr-seam", /bowling/], ["cr-spin", /spin/], ["cr-cover-drive", /drive/], ["cr-pull", /pull/]] as const) assert.match(first(id), own, id);
});

test("a drawing only goes with the words it was drawn for", () => {
  const s = SPOTS[0];
  const aim = aimOf(s) as Extract<Plan["aim"], { on: "words" }>;
  assert.equal(spotOf({ aim }), s);
  assert.equal(spotOf({ aim: { ...aim, target: "Anywhere in the box" } }), null);
  assert.equal(spotOf({ aim: { ...aim, shot: "kick serve" } }), null);
  assert.equal(spotOf({ aim: { ...aim, sport: "golf" } }), null);
  assert.equal(spotOf({ aim: { on: "words", shot: s.shot, target: s.target } }), null, "the same words typed by hand");
  assert.equal(spotOf({ aim: { on: "court", stroke: "forehand", shot: "lob", size: "big" } }), null);
});

test("only a bowler counts fewer, and it is still enough for a verdict", () => {
  const own = SPOTS.filter((s) => s.numbers);
  assert.deepEqual(own.map((s) => s.id), ["cr-seam"]);
  for (const s of own) assert.ok(s.numbers!.test >= FEWEST && s.numbers!.practice < s.numbers!.test, s.id);
});
