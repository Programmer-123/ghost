// One person, twice on a captain's list. A captain types "Sam", then Sam opens the team's link and joins as Sam; or a
// phone clears the page (Safari does after seven days without a tap) and Sam joins again. Each has a plan of their own,
// so their counts would sit in two places. A name alone can't say they're one person: one with no counts yet gives up
// its place, and where both have counts the captain is asked. No React, so twins.test.ts can run it.
//
// Joining never loses a count and never keeps one twice, whichever link comes first and however often it's opened.

import { areApart, became, nowOf, type Book, type Pair } from "./book";
import { DAY_MS, LIMITS, RETESTS, daysBetween, dropPlan, hasTwin, keepOpen, marksIn, planOf, putBack, same as sameId, takeIn, wasRemoved, type Count, type Kind, type Plan, type Store } from "./plan";

/** One name twice in one team, by the rule that marks them on the team's list (hasTwin). */
export const twins = (a: Plan, b: Plan) => Boolean(a.player && a.team) && a.team!.id === b.team?.id && !a.sample && !b.sample && hasTwin([a], b);

const isTest = (k: Kind) => k !== "practice";
const MINUTE = 60_000;
/** The same balls: the same score, in the same minute or the one after it, where `gather` puts the second of two that
 *  shared one. Two scores in a minute are two counts. And a first count or a re-test with the same score twice in a day
 *  is one count that came two ways: typed in by the captain, then sent from a phone that had come back to life. */
const sameBalls = (a: Count, b: Count) =>
  !a.other === !b.other && a.hit === b.hit && a.of === b.of && (Math.abs(a.at - b.at) <= MINUTE || (isTest(a.kind) && isTest(b.kind) && daysBetween(a.at, b.at) === 0));

/**
 * A plan with more counts put in, each once, and each as what it turned out to be. Only the earliest first count is one:
 * a later one is the re-test if that was due by then, and otherwise practice. Two re-tests in one day are one visit, so
 * the second is practice and not the check that comes weeks later.
 */
export function gather(p: Plan, more: readonly Count[]): Plan {
  const all: Count[] = [];
  for (const c of [...p.counts, ...more]) {
    const i = all.findIndex((o) => sameBalls(o, c));
    if (i < 0) all.push(c);
    // One that is here already stays as it is, whatever the other says it was. The earlier time is when it was hit.
    else all[i] = { ...all[i], at: Math.min(all[i].at, c.at) };
  }
  all.sort((a, b) => a.at - b.at);
  let first: Count | undefined;
  let tests: Count[] = [];
  const kindOf = (c: Count): Kind => {
    if (c.kind === "first" && first) return tests.length < RETESTS && daysBetween(c.at, first.at + (tests.length + 1) * p.gap * 7 * DAY_MS) <= 0 ? "retest" : "practice";
    if (c.kind === "retest" && tests.some((t) => daysBetween(t.at, c.at) === 0)) return "practice";
    return c.kind;
  };
  const counts: Count[] = [];
  for (const c of all) {
    // The shot that isn't coached keeps its kinds: its earliest first count is the one that's used, whatever comes later.
    const next = { ...c, kind: c.other ? c.kind : kindOf(c) };
    if (!c.other && next.kind === "first") first ??= next;
    if (!c.other && next.kind === "retest") tests = [...tests, next];
    // A plan keeps one count of a kind for each minute, so the second of two moves on to the next free one.
    if (counts.some((o) => sameId(o, next))) while ([...counts, ...(p.out ?? [])].some((o) => sameId(o, next))) next.at += MINUTE;
    counts.push(next);
  }
  while (counts.length > LIMITS.counts) {
    const old = counts.findIndex((c) => c.kind === "practice");
    counts.splice(Math.max(0, old), 1); // the first count and the re-tests are the last to go
  }
  return { ...p, counts };
}

/** One player's plan with what the other says and it doesn't: the fix, and a left hand, which nobody is by default. Not
 *  the hand of a name that was only typed in: the player picked their own when they joined. */
const withWordsOf = (keep: Plan, gone: Plan): Plan => ({
  ...keep,
  ...(gone.hand === "left" && gone.counts.length ? { hand: "left" as const } : {}),
  ...(keep.cue || !gone.cue ? {} : { fix: gone.fix, cue: gone.cue, drill: gone.drill, ...(gone.noVideo ? { noVideo: true } : {}) }),
});

/** `gone` gives up its place to `keep`: its counts, its words, and any set left half done for it. */
function giveUp(s: Store, b: Book, keep: Plan, gone: Plan): { store: Store; book: Book; plan: Plan } {
  const plan = gather(withWordsOf(keep, gone), gone.counts);
  const sets = [s.open, ...(s.held ?? [])].flatMap((o) => (o?.id === gone.id ? [{ ...o, id: keep.id }] : []));
  // Nobody was removed: a count still to come from the phone that has the other plan has to find its way in.
  const left = putBack(dropPlan(s, gone.id), [gone.id]);
  // Of two sets of one count, the one with more balls in it is the one to carry on with.
  const store = sets.reduce((st, o) => (marksIn(st, o).length < o.marks.length ? keepOpen(st, o) : st), left);
  return { store: takeIn(store, plan), book: became(b, gone.id, keep.id), plan };
}

/** Removed by the captain, under this id or the one it was joined into. */
export const takenOff = (s: Store, b: Book, p: Plan) => wasRemoved(s, p) || (!planOf(s, p.id) && wasRemoved(s, { ...p, id: nowOf(b, p.id) }));

export type Arrival = { store: Store; book: Book; plan: Plan; /** Counts it brought that weren't here. */ news: number; /** Plans that gave up their place to it. */ gone: string[] };

/** A player's counts, opened on the captain's phone. A player this phone doesn't have comes back whole. */
export function arrive(s: Store, b: Book, opened: Plan): Arrival {
  const known = planOf(s, opened.id) ?? planOf(s, nowOf(b, opened.id));
  let plan = known ? gather(known, opened.counts) : opened;
  const news = plan.counts.length - (known?.counts.length ?? 0);
  let [store, book] = [takeIn(s, plan), b];
  const empty = plan.counts.length ? store.plans.filter((p) => p.counts.length === 0 && twins(p, plan) && !areApart(b, p.id, plan.id)) : [];
  for (const p of empty) ({ store, book, plan } = giveUp(store, book, plan, p));
  return { store, book, plan, news, gone: empty.map((p) => p.id) };
}

/** Two of one name with counts of their own, that nobody has said anything about yet. The longest here comes first. */
export function questions(s: Store, b: Book, team: string): [Plan, Plan][] {
  const all = s.plans.filter((p) => p.team?.id === team && p.counts.length > 0).sort((x, y) => x.counts[0].at - y.counts[0].at);
  return all.flatMap((x, i) => all.slice(i + 1).flatMap((y): [Plan, Plan][] => (twins(x, y) && !areApart(b, x.id, y.id) ? [[x, y]] : [])));
}

/** The captain says they're one person. The newest plan is kept, since that is the one on the player's phone now. */
export function joinTwins(s: Store, b: Book, pair: Pair): { store: Store; book: Book; plan: Plan; gone: string } | null {
  const [x, y] = pair.map((id) => planOf(s, id));
  if (!x || !y || x === y) return null;
  const [keep, gone] = x.made >= y.made ? [x, y] : [y, x];
  return { ...giveUp(s, b, keep, gone), gone: gone.id };
}

/** "Two Sams." A name that an "s" doesn't fit on is said another way. */
export const twoWords = (name: string) => (/[sxz]$|[cs]h$|\s|[^\p{L}]$/iu.test(name) ? `Two called ${name}.` : `Two ${name}s.`);
