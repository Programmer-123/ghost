// The one thing a coach sets for a live practice, and the link that carries it to the player's phone. Everything is in
// the link, after the "#", so it never reaches a server. No React, so live.test.ts can run it.

import type { Hand } from "../swing/measure";

/** Only what the body check trusts (METRICS in app/swing/measure.ts) can be set. */
// A link holds the place in this list, so only ever add to the end. Second is the lean, read however the body check reads
// it today: the goal is always the player's own, so an older link asks for the same thing.
export const WHATS = ["knee", "lean3d"] as const;
export type What = (typeof WHATS)[number];
export type Way = "more" | "less";
export type Setup = { what: What; way: Way; /** What the phone says when it isn't there: the coach's own words. */ cue: string; hand: Hand; from: string };

export const LIMITS = { cue: 60, from: 32 } as const;

export type Choice = { what: What; way: Way; title: string; cue: string; view: string };
export const CHOICES: readonly Choice[] = [
  { what: "knee", way: "more", title: "Bend the front knee more", cue: "Bend your front knee.", view: "front knee" },
  { what: "knee", way: "less", title: "Bend the front knee less", cue: "Front leg a little straighter.", view: "front knee" },
  { what: "lean3d", way: "more", title: "Lean over more", cue: "Lean over a little more.", view: "lean" },
  { what: "lean3d", way: "less", title: "Stay more upright", cue: "Stay upright.", view: "lean" },
];
export const choiceOf = (s: Pick<Setup, "what" | "way">) => CHOICES.find((c) => c.what === s.what && c.way === s.way)!;
export const START: Setup = { what: "knee", way: "more", cue: CHOICES[0].cue, hand: "right", from: "" };

const tidy = (v: unknown, most: number) => (typeof v === "string" ? v.replace(/[\u0000-\u001f\u007f\u2028\u2029]+/g, " ").trim().slice(0, most) : "");

const b64 = (s: string) => btoa(String.fromCharCode(...new TextEncoder().encode(s))).replace(/\+/g, "-").replace(/\//g, "_").replace(/=+$/, "");
const unb64 = (s: string) => new TextDecoder("utf-8", { fatal: true }).decode(Uint8Array.from(atob(s.replace(/-/g, "+").replace(/_/g, "/")), (c) => c.charCodeAt(0)));

export const encodeSetup = (s: Setup) => b64(JSON.stringify([1, WHATS.indexOf(s.what), s.way === "more" ? 1 : 0, s.hand === "left" ? 1 : 0, tidy(s.cue, LIMITS.cue), tidy(s.from, LIMITS.from)]));

/** A setup from a link, or null when it isn't one. A link can come from anyone, so everything in it is checked. */
export function decodeSetup(code: string): Setup | null {
  if (code.length > 1200) return null;
  try {
    const v: unknown = JSON.parse(unb64(code));
    if (!Array.isArray(v) || v[0] !== 1) return null;
    const what = Number.isInteger(v[1]) ? WHATS[v[1] as number] : undefined;
    if (!what) return null;
    const s = { what, way: v[2] === 1 ? "more" : "less", hand: v[3] === 1 ? "left" : "right" } as const;
    return { ...s, cue: tidy(v[4], LIMITS.cue) || choiceOf(s).cue, from: tidy(v[5], LIMITS.from) };
  } catch {
    return null;
  }
}

// ---- what this phone remembers ------------------------------------------------------------------------------------

export const KEPT_KEY = "ghost.live.v1";
/** One finished practice: the middle of its first and last quiet swings, and whether the change was more than chance. */
export type Past = { at: number; what: What; way: Way; hand: Hand; before: number; after: number; real: boolean };
export type Memory = { setup: Setup | null; past: Past[] };
const MOST_PAST = 30;

/** Older names for the lean in a kept setup. Practices finished under them are dropped: that lean was read off the flat
 *  picture, and must never be put beside today's. */
const OLD_LEAN: readonly unknown[] = ["lean", "bodyLean"];
const known = (what: unknown): What | undefined => WHATS.find((w) => w === what);

export function parseMemory(raw: string | null): Memory {
  try {
    const v = JSON.parse(raw ?? "null") as { setup?: Partial<Setup> | null; past?: unknown[] } | null;
    const past = (Array.isArray(v?.past) ? v.past : []).flatMap((x): Past[] => {
      const p = x as Partial<Past> | null, what = known(p?.what);
      const ok = p && what && [p.at, p.before, p.after].every((n) => Number.isFinite(n));
      return ok ? [{ at: p.at!, what, way: p.way === "less" ? "less" : "more", hand: p.hand === "left" ? "left" : "right", before: p.before!, after: p.after!, real: p.real === true }] : [];
    });
    const what = OLD_LEAN.includes(v?.setup?.what) ? "lean3d" : known(v?.setup?.what);
    return { setup: what ? decodeSetup(encodeSetup({ ...START, ...v!.setup, what })) : null, past: past.slice(-MOST_PAST) };
  } catch {
    return { setup: null, past: [] };
  }
}
/** The last practice on the same thing, before `now`. */
export const lastTime = (m: Memory, s: Setup) => m.past.filter((p) => p.what === s.what && p.way === s.way && p.hand === s.hand).at(-1);
