// The way back to a plan from the front page and the menu.

import { encode, nextFix, planOf, type Plan, type Store } from "../coach/plan";

/** A player's own plans on this phone, the newest first, less any with a newer fix on the same shot, which leads back to
 *  it. And the one they have open, even if nothing of it is kept yet. */
export function pickUps(mine: Store, seen: Plan | null): { plan: Plan; href: string }[] {
  // Without the counts: this phone has them, and a link that holds them says the coach has been sent them.
  const kept = mine.plans.filter((p) => !p.ended && !nextFix(mine, p, true)).slice(-3).reverse().map((plan) => ({ plan, href: `#plan=${encode({ ...plan, counts: [] })}` }));
  // One it hasn't kept is only in its link, so that goes back whole.
  return seen && !planOf(mine, seen.id) ? [{ plan: seen, href: `#plan=${encode(seen)}` }, ...kept] : kept;
}
