// What a captain reads beside the reminder and on the day, drawn as the page draws it. Every player is made up.

import assert from "node:assert/strict";
import { test } from "node:test";
import * as React from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { EMPTY_BOOK } from "./book";
import { ListBack } from "./list-back";
import type { Offer } from "./list-link";
import { DAY_MS, EMPTY_STORE, joined, putPlan, putTeam, type Plan, type Store, type Team } from "./plan";
import { RememberTeam } from "./remember";

// The test runner turns JSX into calls on a global React, and the links start with the page's address.
Object.assign(globalThis, { React, window: { location: { origin: "https://getregroove.com", pathname: "/" } } });

const T0 = new Date(2027, 0, 5, 18).getTime();
const team: Team = { id: "team0001", team: { id: "team0001", name: "Imperial juniors" }, made: T0, coach: "Alex", player: "", hand: "right", aim: { on: "court", stroke: "backhand", shot: "straight-drive", size: "standard" }, fix: null, cue: "", drill: "", gap: 2, other: "", counts: [], remote: true, noVideo: true };
const player = (name: string, hit: number): Plan => ({ ...joined(team, name, "right"), id: `play${name.toLowerCase()}`, made: T0, counts: [{ at: T0, kind: "first", hit, of: 40 }] });
const [ann, bea, cat] = [player("Ann", 12), player("Bea", 15), player("Cat", 18)];
const words = (html: string) => html.replace(/<[^>]+>/g, " ").replace(/&#x27;/g, "'").replace(/\s+/g, " ").replace(/ ([.,])/g, "$1");
const buttons = (html: string) => [...html.matchAll(/<button[^>]*>(.*?)<\/button>/g)].map((b) => words(b[1]).trim());

test("the names only go in a calendar nobody else can see, and there's one without them", () => {
  const store: Store = [ann, bea, cat].reduce(putPlan, putTeam(EMPTY_STORE, team));
  const html = renderToStaticMarkup(React.createElement(RememberTeam, { team, store, book: EMPTY_BOOK, now: T0, on: T0 + 14 * DAY_MS }));
  assert.deepEqual(buttons(html), ["Put it in my calendar", "Put it in without names"]);
  assert.match(words(html), /Everyone's name and counts go in it.* Use a calendar only you can see, not a family or club one\./);
  assert.match(words(html), /only the day and your team's link\. If this phone forgets everyone, only a copy you've kept brings them back\./);
  assert.doesNotMatch(words(html), /replace|update/, "not every calendar does");
});

const back = (offers: Offer[], here: boolean, removed = false) => renderToStaticMarkup(React.createElement(ListBack, { list: { at: T0, team, plans: [ann, bea, cat] }, offers, here, removed, onBring: () => {}, onOpen: () => {} }));
const gone = (plan: Plan, removed = false): Offer => ({ plan, late: 0, removed });
const ticks = (html: string) => [...html.matchAll(/<input[^>]*>/g)].map(([i]) => i.includes("checked"));

test("on the day there's a tick for each name, the button says how many, and the page says how old the list is", () => {
  const all = back([gone(ann), gone(bea), gone(cat)], false);
  assert.deepEqual(ticks(all), [true, true, true]);
  assert.deepEqual(buttons(all), ["Untick all", "Bring all 3 back"]);
  assert.match(words(all), /This phone has forgotten your team\. All 3 players.* This list is from 5 Jan\. A count made since then isn't in it\./);
});

test("one the captain removed isn't ticked, and with nobody ticked the way on is their list", () => {
  const some = back([gone(ann), gone(bea, true), gone(cat)], false);
  assert.deepEqual(ticks(some), [true, false, true]);
  assert.match(words(some), /Bea You removed them/);
  assert.deepEqual(buttons(some), ["Untick all", "Bring 2 back"]);
  assert.deepEqual(buttons(back([gone(bea, true)], true)), ["Open your list"]);
  assert.deepEqual(buttons(back([gone(ann, true), gone(bea, true)], false, true)), ["Tick all", "Tick who comes back"]);
});

test("counts for somebody who's here are added, and said apart from who comes back", () => {
  const late: Offer = { plan: ann, late: 2, removed: false };
  assert.deepEqual(buttons(back([late], true)), ["Add 2 counts", "Open the list as it is"]);
  const both = back([late, gone(bea)], true);
  assert.deepEqual(buttons(both), ["Untick all", "Bring Bea back, add 2 counts", "Open the list as it is"]);
  assert.match(words(both), /1 player and 2 counts in this reminder aren't on this phone\..* Ann 2 counts to add/);
});
