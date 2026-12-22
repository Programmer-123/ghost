// Which pictures of a video are looked at round a hit. No browser calls, so ghost.test.ts can run it.

import { FROM, TO } from "./ghost";

/** Pictures a second shown, and how many of them the body is read in: every one near the hit, where the arm is fastest. */
const SHOWN = 60, READ = 30, NEAR = 120;

/** ms from the hit, in order, each in the middle of its picture's time on the screen, so a jump lands on it. */
export function momentsOf(at: number, fps: number, seconds: number): { t: number; body: boolean }[] {
  const frame = 1000 / fps, step = Math.max(1, Math.round(fps / SHOWN)), every = Math.max(1, Math.round(fps / step / READ));
  const hit = Math.floor((at * 1000) / frame + 1e-6), first = Math.ceil(FROM / frame / step), last = Math.floor(TO / frame / step);
  return Array.from({ length: last - first + 1 }, (_, i) => first + i).flatMap((n) => {
    const k = hit + n * step, t = (n * step * 1000) / fps;
    return k < 0 || (k + 1) * frame > seconds * 1000 ? [] : [{ t: (k + 0.5) * frame - at * 1000, body: n % every === 0 || Math.abs(t) <= NEAR }];
  });
}
