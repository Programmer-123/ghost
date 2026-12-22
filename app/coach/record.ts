// A coach's results: every player who has counted a shot again, added up. Everyone re-tested is in it, up or down, and
// it says how many weren't, because a total that leaves people out says nothing. It says the counts moved, never that
// the lessons moved them. No React, so record.test.ts can run it.

import { DAY_MS, firstOf, lastSet, movedTo, rate, type Plan, type Verdict, type Whole } from "./plan";
import { SAMPLE_RECORD } from "./sample";
import { outcome } from "./words";

export type Row = { plan: Plan; before: Whole; after: Whole; means: Verdict };
export type Total = {
  /** Each fix that has been counted again, the newest first. */
  rows: Row[];
  /** How many hit a bigger share at the re-test, and how many of those by more than luck usually gives. */
  up: number;
  clear: number;
  /** How many of those clear ones had sets added to the re-test. */
  added: number;
  /** Balls in out of every hundred, over everyone together, at the first counts and at the newest re-tests. */
  before: number;
  after: number;
  /** Counted once and never again, though their re-test day has gone by or their coach moved them on. A player whose
   *  team changed shot before that day never had the chance, so they aren't in it. */
  missing: number;
  /** Made-up players. */
  mock: boolean;
};

/** Re-tests needed before there is a picture to post: one or two players say very little. */
export const ENOUGH = 3;

/** Balls in out of every hundred. A count of more sets goes in as one set at its rate: sets are only added when a re-test
 *  is close, and their balls would drown out the players who didn't need any. */
const share = (counts: readonly Whole[]) => rate({ hit: counts.reduce((n, c) => n + c.hit / c.sets.length, 0), of: counts.reduce((n, c) => n + c.of / c.sets.length, 0) });

export function totalOf(all: readonly Plan[], now: number): Total {
  const real = all.filter((p) => !p.sample);
  const mock = real.length === 0 && all.length > 0;
  const plans = mock ? SAMPLE_RECORD : real;
  const rows = plans.flatMap((plan) => {
    const o = outcome(plan);
    return o && o.means !== "short" ? [{ plan, ...o }] : []; // a re-test stopped after a few balls says nothing either way
  }).sort((a, b) => lastSet(b.after) - lastSet(a.after));
  const missed = (p: Plan) => {
    const first = firstOf(p);
    if (!first || (outcome(p)?.means ?? "short") !== "short") return false;
    const due = lastSet(first) + p.gap * 7 * DAY_MS;
    if (!p.ended) return due < now;
    return (movedTo(plans, p)?.made ?? Infinity) >= due;
  };
  return {
    rows,
    up: rows.filter((r) => r.after.hit * r.before.of > r.before.hit * r.after.of).length,
    clear: rows.filter((r) => r.means === "up").length,
    added: rows.filter((r) => r.means === "up" && r.after.sets.length > 1).length,
    before: share(rows.map((r) => r.before)),
    after: share(rows.map((r) => r.after)),
    missing: plans.filter(missed).length,
    mock,
  };
}

/** The one line it comes down to. */
export function headline({ rows, up }: Total): string {
  const n = rows.length;
  if (n === 0) return "No re-tests yet.";
  if (n < ENOUGH) return n === 1 ? "1 re-test in." : `${n} re-tests in.`;
  return `${up === n ? `All ${n}` : up === 0 ? `None of ${n}` : `${up} of ${n}`} hit the target more often.`;
}

export function clearWords({ clear, added }: Total): string {
  const how = added === 0 ? "" : clear === 1 ? ", with another set added" : `, ${added} of them with another set added`;
  return `${clear || "None"} rose by more than luck usually gives${how}.`;
}

/** What the chart shows. A player with two shots has two lines. */
export const LINE_WORDS = "Each line is one player's shot. The thick one is all of them together.";

/** Who is in it and who isn't. */
export function whoWords({ rows, missing }: Total): string {
  const n = rows.length;
  return `Every full re-test is counted, up or down: ${n} in all.${missing ? ` ${missing} more ${missing === 1 ? "wasn't" : "weren't"} re-tested in full.` : ""}`;
}

/** "Dec 2026", "Nov to Dec 2026" or "Dec 2026 to Mar 2027". */
export function months({ rows }: Total): string {
  if (rows.length === 0) return "";
  const named = (at: number) => new Date(at).toLocaleDateString("en-GB", { month: "short", year: "numeric" });
  const [from, to] = [named(Math.min(...rows.map((r) => r.before.at))), named(Math.max(...rows.map((r) => lastSet(r.after))))];
  if (from === to) return to;
  return `${from.slice(-4) === to.slice(-4) ? from.slice(0, -5) : from} to ${to}`;
}

/** The chart's lowest and highest share: the tens around every count, and never less than 40 apart, so a small change
 *  can't be drawn as a steep one. */
export function range({ rows }: Total): [low: number, high: number] {
  const all = rows.flatMap((r) => [rate(r.before), rate(r.after)]);
  let low = 10 * Math.floor(Math.min(100, ...all) / 10);
  let high = 10 * Math.ceil(Math.max(0, ...all) / 10);
  while (high - low < 40) {
    if (high < 100) high += 10;
    if (high - low < 40 && low > 0) low -= 10;
  }
  return [low, high];
}
