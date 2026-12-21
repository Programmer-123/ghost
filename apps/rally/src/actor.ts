/** For the tests only: a made-up player who swings when told to, as the tracker would report them. */
import { drawnFigure, JOINTS } from "./figure";
import { LM, type Hand, type Point } from "./swing";
import { random } from "./rally";
export { random };

export interface Act { hand?: Hand; aspect?: number; torso?: number; noise?: number; /** 1 is a full drive; 0.4 a small slow swing. */ size?: number; raise?: Hand | "both" | null; dx?: number; dy?: number; seed?: number }

/** since: ms since the last or next swing's fastest moment. */
export function actor(o: Act = {}) {
  const { aspect = 4 / 3, torso = 0.3, noise = 0.004 } = o, rnd = random(o.seed ?? 1);
  // The tracker smooths its joints, so its error wanders rather than jumping afresh in every picture.
  const wander = new Float64Array(26); let then = 0;
  const bell = () => Math.sqrt(-2 * Math.log(1 - rnd())) * Math.cos(2 * Math.PI * rnd());
  return (t: number, since: number, now: Act = {}): Point[] => {
    const hand = now.hand ?? o.hand ?? "right", size = now.size ?? o.size ?? 1, raise = now.raise ?? null;
    const idle = drawnFigure(-5000, t, hand), f = drawnFigure(since * (0.45 + 0.55 * size), t, hand), out: Point[] = Array.from({ length: 33 }, () => ({ x: 0.5, y: 0.5, visibility: 0 }));
    const keep = Math.exp(-Math.max(0, t - then) / 120); then = t; wander.forEach((w, i) => { wander[i] = w * keep + bell() * noise * Math.sqrt(1 - keep * keep); });
    JOINTS.forEach((k, i) => {
      let x = idle[i].x + (f[i].x - idle[i].x) * size, y = idle[i].y + (f[i].y - idle[i].y) * size;
      for (const [who, wrist, elbow, s] of [["right", LM.rWrist, LM.rElbow, 1], ["left", LM.lWrist, LM.lElbow, -1]] as const)
        if (raise === who || raise === "both") { if (k === wrist) { x = s * 0.5; y = -1; } if (k === elbow) { x = s * 0.55; y = -0.45; } }
      // The figure is as in a mirror; the camera sees it the other way round.
      out[k] = { x: 0.5 + (now.dx ?? 0) - (x * torso) / aspect + wander[i * 2], y: 0.4 + (now.dy ?? 0) + y * torso + wander[i * 2 + 1], visibility: 0.95 };
    });
    return out;
  };
}
