// One person, twice on a captain's list. A captain types "Sam", then Sam opens the team's link and joins as Sam; or a
// phone clears the page (Safari does after seven days without a tap) and Sam joins again. Each has a plan of their own,
// so their counts would sit in two places. A name alone can't say they're one person: one with nothing done yet gives up
// its place, and the captain is told. Where both have counted, or are halfway through, the captain is asked. No React, so
// twins.test.ts can run it.
//
// Joining never loses a count and never keeps one twice, whichever link comes first and however often it's opened. And
// it can be undone (split), because a captain can get one wrong.

import { areApart, became, keepApart, nowOf, type Book, type Pair } from "./book";
import { DAY_MS, LIMITS, RETESTS, daysBetween, dropPlan, hasTwin, keepOpen, marksIn, planOf, putLesson, readPlan, same as sameId, setsOf, takeIn, underName, wasRemoved, withSets, type Count, type Kind, type Open, type Plan, type Store } from "./plan";
import { countIn, turnUp, unseen } from "./session";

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
  for (const c of [...p.counts, ...unseen(p, more)]) {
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

/** One player's plan with what the other says and it doesn't: the fix, the lessons, the counts taken out of it, a name
 *  kept off the result, and a left hand, which nobody is by default. Not the hand of a name that was only typed in: the
 *  player picked their own when they joined. */
const withWordsOf = (keep: Plan, gone: Plan): Plan => ({
  ...[...(gone.lessons ?? []), ...(keep.lessons ?? [])].reduce(putLesson, keep),
  ...(gone.nameOff ? { nameOff: true } : {}),
  ...(gone.out ? { out: [...(keep.out ?? []), ...gone.out.filter((o) => ![...keep.counts, ...(keep.out ?? [])].some((c) => sameId(o, c)))].slice(-LIMITS.out) } : {}),
  ...(gone.hand === "left" && gone.counts.length ? { hand: "left" as const } : {}),
  ...(keep.cue || !gone.cue ? {} : { fix: gone.fix, cue: gone.cue, drill: gone.drill, ...(gone.noVideo ? { noVideo: true } : {}) }),
});

type Both = { store: Store; book: Book };
/** One plan that gave up its place to another, with everything as it was just before and just after: what `split` needs. */
export type Step = { keep: string; gone: string; was: Both; is: Both };

/** Every ball tapped so far for this player in sets left half done, a letter for each. */
export const halfDone = (s: Store, id: string) => setsOf(s).flatMap((o) => (o.id === id ? [o.marks] : [])).join("");

/** `gone` gives up its place to `keep`: its counts, its words, and any set left half done for it. */
function giveUp(s: Store, b: Book, keep: Plan, gone: Plan): Both & { plan: Plan; step: Step } {
  const plan = gather(withWordsOf(keep, gone), gone.counts);
  const sets = [s.open, ...(s.held ?? [])].flatMap((o) => (o?.id === gone.id ? [{ ...o, id: keep.id }] : []));
  // The place that's given up is written down as gone, like any other, so the coach's other devices let go of it too. A
  // count still to come from the phone that has it finds its way in by the book (`here`).
  const left = dropPlan(s, gone.id);
  // Of two sets of one count, the one with more balls in it is the one to carry on with.
  const store = sets.reduce((st, o) => (marksIn(st, o).length < o.marks.length ? keepOpen(st, o) : st), left);
  const is = { store: takeIn(store, plan), book: became(b, gone.id, keep.id) };
  return { ...is, plan, step: { keep: keep.id, gone: gone.id, was: { store: s, book: b }, is } };
}

/** A plan without its counts, as it's read back from storage. The coach's details are never kept on one. */
const bare = (p: Plan) => JSON.stringify(readPlan({ ...p, counts: [], by: undefined }));
const sameList = (a: Pair, b: Pair) => a[0] === b[0] && a[1] === b[1];

/** One joining taken apart again, in the store and the book as they are now. */
function splitOne({ store, book }: Both, { keep, gone, was, is }: Step): Both | null {
  const [now, one] = [planOf(store, keep), planOf(is.store, keep)!];
  const [own, old] = [planOf(was.store, keep)!, planOf(was.store, gone)!];
  // The set that came with it, or the longer one of the same count that was here already.
  const theirs = setsOf(was.store).filter((o) => o.id === gone);
  const isIt = (o: Open) => o.id === keep && theirs.some((t) => t.kind === o.kind && !t.other === !o.other);
  if (!now || planOf(store, gone) || store.plans.length >= LIMITS.players) return null;
  if (bare(now) !== bare(one) || one.counts.some((c) => !now.counts.some((o) => sameId(o, c) && o.hit === c.hit && o.of === c.of))) return null;
  if (setsOf(is.store).some((o) => isIt(o) && marksIn(store, o) !== o.marks)) return null;

  // Whatever has come in since was sent to the one that was kept, so it stays there.
  const since = now.counts.filter((c) => !one.counts.some((o) => sameId(o, c)));
  const mine = since.length ? gather(own, since) : own;
  const sets = setsOf(store);
  const at = sets.findIndex(isIt);
  const left = at < 0 ? sets : [...sets.slice(0, at), ...setsOf(was.store).filter((o) => o.id === gone || isIt(o)), ...sets.slice(at).filter((o) => !isIt(o))];
  const next = takeIn(withSets({ ...store, plans: store.plans.map((p) => (p.id === keep ? mine : p)) }, left), old);
  return { store: next, book: bookApart(next, book, mine, { keep, gone, was, is }) };
}

/** The book with both of them in it. Where it had only the one that went, the other has stood there since. */
function bookApart(s: Store, b: Book, mine: Plan, { keep, gone, was, is }: Step): Book {
  const swap = (id: string) => (id === keep ? gone : id);
  const putIn = (list: string[], at: number) => [...list.slice(0, at), gone, ...list.slice(at)];
  const back = (list: string[], then: string[] = []) => (!then.includes(gone) ? list : then.includes(keep) ? putIn(list, then.indexOf(gone)) : list.map(swap));
  /** As they were, and whatever has been said since. */
  const again = (then: readonly Pair[] = [], after: readonly Pair[] = [], now: readonly Pair[] = []) => [...then, ...now.filter((p) => !after.some((o) => sameList(o, p)))];
  const pairs = (k: "same" | "apart") => again(was.book[k], is.book[k], b[k]);
  const sessions = b.sessions.map((now) => {
    const [then, after] = [was, is].map((at) => at.book.sessions.find((o) => o.team === now.team && o.at === now.at));
    const moved = again(then?.moved, after?.moved, now.moved);
    const x = moved.length ? { ...now, moved } : now;
    const from = then ? then.lanes.findIndex((l) => l.includes(gone)) : -1;
    if (!then || from < 0) return x;
    const to = Math.min(from, x.lanes.length - 1); // there can be fewer courts by now
    const lanes = then.lanes.some((l) => l.includes(keep)) ? x.lanes.map((l, i) => (i === to ? putIn(l, then.lanes[from].indexOf(gone)) : l)) : x.lanes.map((l) => l.map(swap));
    const next = { ...x, lanes, later: back(x.later, then.later) };
    return countIn(mine, next) ? turnUp(s, next, keep) : next; // whoever has counted tonight is here, as in `add` (coach-app.tsx)
  });
  const setups = b.setups.map((x) => ({ ...x, off: back(x.off, was.book.setups.find((o) => o.team === x.team)?.off) }));
  return keepApart({ setups, sessions, same: pairs("same"), apart: pairs("apart") }, keep, gone);
}

/**
 * The captain says they were two people after all. This isn't the old list put back over the new one: what has come in
 * since stays. Null once they can't be told apart cleanly, because what was joined has been changed since.
 */
export const split = (s: Store, b: Book, steps: readonly Step[]): Both | null => steps.reduceRight<Both | null>((at, step) => at && splitOne(at, step), { store: s, book: b });

/** A plan from a link, under the one it was joined into here. */
export const here = (s: Store, b: Book, p: Plan): Plan => (planOf(s, p.id) ? p : { ...p, id: nowOf(b, p.id) });
/** Removed by the captain, under this id or the one it was joined into. */
export const takenOff = (s: Store, b: Book, p: Plan) => wasRemoved(s, here(s, b, p));

export type Arrival = { store: Store; book: Book; plan: Plan; /** Counts it brought that weren't here. */ news: number; /** Plans that gave up their place to it. */ gone: string[]; /** How, for `split`. */ steps: Step[] };

/** A player's counts, opened on the captain's phone. A player this phone doesn't have comes back whole. */
export function arrive(s: Store, b: Book, opened: Plan): Arrival {
  const known = planOf(s, opened.id) ?? planOf(s, nowOf(b, opened.id));
  let plan = known ? gather(known, opened.counts) : underName(s, opened);
  const news = plan.counts.length - (known?.counts.length ?? 0);
  let [store, book] = [takeIn(s, plan), b];
  // Not one the captain is halfway through tapping: they're standing there, and may be somebody else.
  const empty = plan.counts.length ? store.plans.filter((p) => p.counts.length === 0 && !halfDone(s, p.id) && twins(p, plan) && !areApart(b, p.id, plan.id)) : [];
  const steps: Step[] = [];
  for (const p of empty) {
    const one = giveUp(store, book, plan, p);
    ({ store, book, plan } = one);
    steps.push(one.step);
  }
  return { store, book, plan, news, gone: empty.map((p) => p.id), steps };
}

/** Two of one name who have each counted, or are halfway through, that nobody has said anything about yet. The longest
 *  here comes first. */
export function questions(s: Store, b: Book, team: string): [Plan, Plan][] {
  const since = (p: Plan) => p.counts[0]?.at ?? p.made;
  const all = s.plans.filter((p) => p.team?.id === team && (p.counts.length > 0 || halfDone(s, p.id))).sort((x, y) => since(x) - since(y));
  return all.flatMap((x, i) => all.slice(i + 1).flatMap((y): [Plan, Plan][] => (twins(x, y) && !areApart(b, x.id, y.id) ? [[x, y]] : [])));
}

/** The captain says they're one person. The newest plan is kept, since that is the one on the player's phone now. One
 *  with no counts is only a name the captain typed, and gives way as it would have by itself. */
export function joinTwins(s: Store, b: Book, pair: Pair): (Both & { plan: Plan; step: Step }) | null {
  const [x, y] = pair.map((id) => planOf(s, id));
  if (!x || !y || x === y) return null;
  const [xHas, yHas] = [x.counts.length > 0, y.counts.length > 0];
  const [keep, gone] = (xHas === yHas ? x.made >= y.made : xHas) ? [x, y] : [y, x];
  return giveUp(s, b, keep, gone);
}

/** "Two Sams." A name that an "s" doesn't fit on is said another way. */
export const twoWords = (name: string) => (/[sxz]$|[cs]h$|\s|[^\p{L}]$/iu.test(name) ? `Two called ${name}.` : `Two ${name}s.`);
