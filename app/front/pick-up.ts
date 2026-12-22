// The way back to a plan from the front page and the menu.

import { encode, lastOf, nextRetest, planOf, type Plan, type Store } from "../coach/plan";
import { coachName, day } from "../coach/words";

/** A player's own plans on this phone, the newest first, and the one they have open even if nothing of it is kept yet. */
export function pickUps(mine: Store, seen: Plan | null): { plan: Plan; href: string }[] {
  // Without the counts: this phone has them, and a link that holds them says the coach has been sent them.
  const kept = mine.plans.filter((p) => !p.ended).slice(-3).reverse().map((plan) => ({ plan, href: `#plan=${encode({ ...plan, counts: [] })}` }));
  // One it hasn't kept is only in its link, so that goes back whole.
  return seen && !planOf(mine, seen.id) ? [{ plan: seen, href: `#plan=${encode(seen)}` }, ...kept] : kept;
}

/** Where a plan came from or, when it's their own, where it's got to. */
export function standing(p: Plan): string {
  if (!p.solo) return `from ${p.team ? p.team.name : coachName(p)}`;
  const [last, due] = [lastOf(p), nextRetest(p)];
  return last ? `${last.hit} of ${last.of}${due === null ? "" : `, count again ${day(due)}`}` : "not counted yet";
}
