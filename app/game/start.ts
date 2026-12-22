// What a coach sets to work on once they know which part of a player's game costs the most: the shot in words the cue
// list knows, and what counts as in. Only a start, all of it theirs to change on the form. No React, so start.test.ts
// can run it.

import { PARTS, type Cost, type Part } from "./costs";
import { WHERES, type Where } from "./match";

export type Start = { part: Part; shot: string; target: string; /** What their misses did most, so the cues for that come first. */ miss?: Where };

const IN = "Over the net, past the service line";
const START: Record<Part, { shot: string; target: string }> = {
  serve: { shot: "second serve", target: "In the service box" },
  return: { shot: "return of serve", target: IN },
  forehand: { shot: "forehand", target: IN },
  backhand: { shot: "backhand", target: IN },
  net: { shot: "volley", target: IN },
  movement: { shot: "split step and recovery", target: "Set again before they hit the next ball" },
  depth: { shot: "deep groundstroke", target: "Lands past the service line" },
};

/** One side of the two has at least this share of the missed returns before it's the one to work on. */
const SIDE_SHARE = 2 / 3;
/** Which side their returns go wrong on, when it's most of them. */
export function sideOf(c: Cost): "forehand" | "backhand" | null {
  const { forehand, backhand } = c.sides, of = forehand + backhand;
  return of < 4 ? null : backhand >= of * SIDE_SHARE ? "backhand" : forehand >= of * SIDE_SHARE ? "forehand" : null;
}

/** The address of the form with this part filled in: `about` is where the misses went, or the side the returns did. */
export const newFor = (name: string, part: string, about?: string | null) => `#/new/for/${encodeURIComponent(name)}/${part}${about ? `/${about}` : ""}`;
/** The same part, to look at on video first. */
export const overFor = (name: string, part: string, about?: string | null) => newFor(name, part, about).replace("#/new/", "#/over/");
export function startFor(part: string, about = ""): Start | null {
  const p = PARTS.find((x) => x === part);
  if (!p) return null;
  const miss = WHERES.find((w) => w === about);
  const side = p === "return" && (about === "forehand" || about === "backhand") ? about : null;
  return { part: p, ...START[p], ...(side ? { shot: `${side} return of serve` } : {}), ...(miss ? { miss } : {}) };
}
