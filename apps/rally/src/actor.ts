/** For the tests only: a made-up player who swings when told to, as the tracker would report them. */
import { guideFigure, JOINTS } from "./figure";
import { LM, type Hand, type Point } from "./swing";
import { random } from "./match";
export { random };

export interface Act {
  hand?: Hand; aspect?: number; torso?: number; noise?: number; seed?: number;
  /** Does the hand go up behind before the ball bounces, and does it carry on up in front? */
  up?: boolean; through?: boolean;
  raise?: Hand | "both" | null; dx?: number; dy?: number;
}

/** since: ms since the last or next swing met the ball. */
export function actor(o: Act = {}) {
  const { aspect = 4 / 3, torso = 0.26, noise = 0.004 } = o, rnd = random(o.seed ?? 1);
  // The tracker smooths its joints, so its error wanders rather than jumping afresh in every picture.
  const wander = new Float64Array(26); let then = 0;
  const bell = () => Math.sqrt(-2 * Math.log(1 - rnd())) * Math.cos(2 * Math.PI * rnd());
  return (t: number, since: number, now: Act = {}): Point[] => {
    const hand = now.hand ?? o.hand ?? "right", raise = now.raise ?? null, up = now.up ?? o.up ?? true, through = now.through ?? o.through ?? true, s = hand === "right" ? -1 : 1;
    const f = guideFigure(since, hand), wristAt = hand === "right" ? 6 : 5, elbowAt = hand === "right" ? 4 : 3, out: Point[] = Array.from({ length: 33 }, () => ({ x: 0.5, y: 0.5, visibility: 0 }));
    // Not up: the hand goes back low. Not through: it stops at the ball and drops.
    if (!up && since < 0) { f[wristAt].y = Math.max(f[wristAt].y, 0.62); f[elbowAt].y = Math.max(f[elbowAt].y, 0.4); }
    if (!through && since > 40) { const w = Math.min(1, (since - 40) / 80); f[wristAt] = { ...f[wristAt], x: s * 0.42 * w + f[wristAt].x * (1 - w), y: 0.92 * w + f[wristAt].y * (1 - w) }; }
    const keep = Math.exp(-Math.max(0, t - then) / 120); then = t; wander.forEach((w, i) => { wander[i] = w * keep + bell() * noise * Math.sqrt(1 - keep * keep); });
    JOINTS.forEach((k, i) => {
      let { x, y } = f[i];
      for (const [who, wrist, elbow, side] of [["right", LM.rWrist, LM.rElbow, 1], ["left", LM.lWrist, LM.lElbow, -1]] as const)
        if (raise === who || raise === "both") { if (k === wrist) { x = side * 0.5; y = -1; } if (k === elbow) { x = side * 0.55; y = -0.45; } }
      // The figure is as in a mirror; the camera sees it the other way round.
      out[k] = { x: 0.5 + (now.dx ?? 0) - (x * torso) / aspect + wander[i * 2], y: 0.36 + (now.dy ?? 0) + y * torso + wander[i * 2 + 1], visibility: y * torso + 0.36 > 1 ? 0.05 : 0.95 };
    });
    return out;
  };
}
