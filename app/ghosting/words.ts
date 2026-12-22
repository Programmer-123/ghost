// Every sentence that isn't on a button. Nothing here says the phone saw the player: it only called.

import { SPORTS } from "./courts";
import { lengthOf, workOf, type Drill } from "./drill";
import { FELT, type Done } from "./kept";
import { madeIn } from "./run";

export const secs = (n: number) => `${Number.isInteger(n) ? n : n.toFixed(1)} s`;
export function minutes(s: number): string {
  if (s < 90) return `${Math.round(s)} seconds`;
  const m = Math.round(s / 30) / 2;
  return `${Math.floor(m)}${m % 1 ? "½" : ""} minutes`;
}
export const sets = (n: number) => `${n} ${n === 1 ? "set" : "sets"}`;
export const titleOf = (d: Drill) => d.name.trim() || `${SPORTS[d.sport].label} ${SPORTS[d.sport].what}`;
export const fromWords = (d: Drill) => d.from.trim() || "your coach";

export const planWords = (d: Drill): [string, string][] => [
  ["Calls", `${d.calls} a set, one every ${secs(d.pace)}`],
  ["Sets", `${d.sets}, about ${minutes(workOf(d))} each`],
  ...(d.sets > 1 ? ([["Rest", `${d.rest} seconds between sets`]] as [string, string][]) : []),
  ["Order", d.order === "set" ? "Always the same" : d.order === "rally" ? "At random, mostly the back, as in a match" : "Called at random"],
  ["Total", `About ${minutes(lengthOf(d))}`],
];

export const drillMessage = (d: Drill, url: string) =>
  `${titleOf(d)}: ${sets(d.sets)} of ${d.calls}, about ${minutes(lengthOf(d))}. Open this on your phone, turn the sound up and it calls where to go. Warm up first. ${url}`;

/** "Got to them all in 3 sets, most of them in 1." Only what the player said. */
export function reachedWords(d: Pick<Done, "log">): string {
  const n = (r: string) => d.log.filter((s) => s.reached === r).length;
  const parts = ([["all", "all of them"], ["most", "most of them"], ["few", "only some"]] as const).flatMap(([r, words]) => (n(r) ? [`${words} in ${sets(n(r))}`] : []));
  return parts.length ? `Got to ${parts.join(", ")}.` : "";
}
export function doneMessage(d: Done, url: string): string {
  const paces = [...new Set(d.log.map((s) => s.pace))].sort((a, b) => a - b);
  const pace = paces.length ? `, a call every ${paces.length > 1 ? `${paces[0]} to ${secs(paces[paces.length - 1])}` : secs(paces[0])}` : "";
  const how = `${d.name}: ${d.stopped ? `stopped after ${madeIn(d.log)} calls, in set ${d.log.length} of ${d.sets}` : `did all ${sets(d.sets)}, ${madeIn(d.log)} calls`}${pace}.`;
  return [how, reachedWords(d), d.felt === null ? "" : `It felt: ${FELT[d.felt].toLowerCase()}.`, url].filter(Boolean).join(" ");
}

export const STOP_IF = "Stop straight away if you get chest pain, feel faint or dizzy, or can't get your breath. Get help. In the UK call 999 if chest pain doesn't ease when you stop.";
export const BEFORE: [string, string][] = [
  ["Not today", "If you're ill, injured, or a doctor has told you to take it easy. New to hard exercise, or have a heart condition? Ask a doctor first."],
  ["Warm up", "Five easy minutes, on the court, in court shoes."],
  ["Clear it", "Nothing on the floor and nobody else on court. Under 18? Have an adult there."],
];
