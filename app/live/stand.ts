// Where the player is in the picture, and whether they are asking. From the small tracker's points only. No browser calls.

import { LM, SEEN, type Hand, type Spot } from "../swing/measure";

export type Stand = "none" | "far" | "close" | "feet" | "edge" | "ok";
/** Head to ankle, as a share of the picture's height: smaller than this and the big tracker starts to lose the body. */
export const TALL = { least: 0.28, most: 0.88 } as const;

export function standing(p: readonly Spot[] | null): Stand {
  if (!p || [LM.nose, LM.lShoulder, LM.rShoulder, LM.lHip, LM.rHip].filter((i) => p[i].v >= SEEN).length < 4) return "none";
  const feet = [p[LM.lAnkle], p[LM.rAnkle]], low = Math.max(feet[0].y, feet[1].y), tall = low - p[LM.nose].y;
  if (tall > TALL.most || p[LM.nose].y < 0.02) return "close";
  if (low > 0.99 || feet.every((f) => f.v < 0.3)) return "feet";
  if (tall < TALL.least) return "far";
  const x = (p[LM.lHip].x + p[LM.rHip].x) / 2;
  return x < 0.15 || x > 0.85 ? "edge" : "ok";
}

export const STAND_WORDS: Record<Stand, string> = {
  none: "I can't see you yet.",
  far: "Come closer, or move the phone in.",
  close: "Step back, so I can see all of you.",
  feet: "I can't see your feet. Tip the phone down a little.",
  edge: "Move to the middle.",
  ok: "I can see you.",
};

/** How long the other hand has to stay up to count as asking, ms. */
export const ASK_MS = 700;

/** The hand without the racket, held above the head: the player wants to know how the last few were. */
export class Asking {
  private since: number | null = null;
  private armed = true;
  constructor(private readonly hand: Hand) {}

  push(t: number, p: readonly Spot[] | null): boolean {
    const [wrist, elbow, other] = this.hand === "right" ? [LM.lWrist, LM.lElbow, LM.rWrist] : [LM.rWrist, LM.rElbow, LM.lWrist];
    const up = Boolean(p && p[wrist].v >= SEEN && p[LM.nose].v >= 0.3 && p[wrist].y < p[LM.nose].y - 0.02 && p[wrist].y < p[elbow].y && p[other].y > p[LM.nose].y);
    if (!up) {
      this.since = null;
      this.armed = true;
      return false;
    }
    this.since ??= t;
    if (!this.armed || t - this.since < ASK_MS) return false;
    this.armed = false;
    return true;
  }
}
