// What a coach has already said about a shot, ready to say again. It is read from the players on this phone each time a
// reply opens, so nothing more is kept or sent, and removing a player removes their words. A cue belongs to the shot it
// was given for, so it only comes back on that shot. No React, so said.test.ts can run it.

import { sameName, type Plan } from "./plan";

/** `to` = how many players it was said to. It says nothing about whether it helped them. */
export type Said = Pick<Plan, "fix" | "cue" | "drill"> & { to: number };

/** How many to offer before "Show all". */
export const FEW_SAID = 3;

const flat = (s: string) => s.toLowerCase().replace(/[^\p{L}\p{N}]+/gu, " ").trim();
/** The same shot, at whatever target. A shot in words is the same if only its capitals or dashes differ. */
const sameShot = (a: Plan["aim"], b: Plan["aim"]) =>
  a.on === "court" ? b.on === "court" && a.stroke === b.stroke && a.shot === b.shot : b.on === "words" && flat(a.shot) !== "" && flat(a.shot) === flat(b.shot);
const literal = (s: string) => s.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
/** Words with somebody's first name in them were for that player only. A small letter is let through, so a player called
 *  Will doesn't cost the coach every "you will". */
function names(words: string, player: string) {
  const [first] = player.trim().split(/\s+/);
  return Boolean(first) && new RegExp(`(?<![\\p{L}\\p{N}])${literal(first[0].toUpperCase() + first.slice(1))}(?![\\p{L}\\p{N}])`, "u").test(words);
}

/** This coach's cues for `plan`'s shot from everybody else's plans, the one said to most players first and then the
 *  latest. Each comes as it was last worded, with the drill that went with it then. */
export function saidBefore(plans: readonly Plan[], plan: Plan): Said[] {
  const theirs = plans.filter((p) => p.id !== plan.id && Boolean(p.sample) === Boolean(plan.sample) && sameName(p.coach, plan.coach) && sameShot(p.aim, plan.aim));
  const found = new Map<string, Said & { players: Set<string> }>();
  for (const p of [...theirs].sort((a, b) => b.made - a.made)) {
    const key = flat(p.cue);
    if (!key || plans.some((o) => names(`${p.cue} ${p.drill}`, o.player))) continue;
    const s = found.get(key) ?? { fix: p.fix, cue: p.cue, drill: p.drill, to: 0, players: new Set<string>() };
    s.players.add(p.player.trim().toLowerCase());
    found.set(key, s);
  }
  return [...found.values()].map(({ players, ...s }) => ({ ...s, to: players.size })).sort((a, b) => b.to - a.to);
}
