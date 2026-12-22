// What a coach's players have sent, on its way into the coach's list. A letter holds what a player's link to their coach
// does (../coach/plan.ts, `encode`), and goes in the same way: the counts that aren't there yet, and nothing else. It
// can come from anybody who has a link of the coach's, so it never starts a player the coach hasn't got, unless they
// joined one of the coach's teams, and never brings back one who was removed. No React, so letters.test.ts can run it.

import { LIMITS, decode, gained, membersOf, merge, planOf, takeIn, teamsOf, unsigned, wasRemoved, type Store } from "../coach/plan";

/** One team's link can be on a noticeboard. More people than this, and the coach adds them from their messages. */
export const TEAM_MOST = 200;
/** Room left in the list for players the coach adds. The list is full at LIMITS.players, and then the first to come go. */
const ROOM = 200;

/** The list with these letters in it, the same object when there is nothing new in them. `keep` says, for each, that it
 *  had better wait: it is for a player this device hasn't heard of, and another device of the coach's may have. */
export function takeLetters(was: Store, letters: readonly string[]): { store: Store; keep: boolean[] } {
  let store = was;
  const keep = letters.map((words) => {
    const p = decode(words);
    if (!p || p.sample || p.solo || wasRemoved(store, p)) return false;
    const known = planOf(store, p.id);
    if (!known) {
      if (!p.team || !p.player || !teamsOf(store).some((t) => t.id === p.team!.id)) return true;
      if (membersOf(store, p.team.id).length >= TEAM_MOST || store.plans.length >= LIMITS.players - ROOM) return true;
    }
    const next = known ? merge(known, p) : p;
    const more = known ? gained(known, next) : next.counts.length;
    if (more) store = takeIn(store, { ...next, news: (known?.news ?? 0) + more });
    return false;
  });
  return { store: store === was ? was : unsigned(store), keep };
}
