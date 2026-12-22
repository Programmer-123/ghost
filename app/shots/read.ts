// Reads a whole practice on the coach's own phone: every hit is found by its sound (app/film), then the body is
// followed in the few pictures round each one (the body check's own tracker, app/swing/tracker.ts). Nothing leaves the
// phone. Shots are handed over as they are read, so the coach can start watching before the end.

import { momentsOf, shotsIn, REACH } from "../film/hits";
import { listen } from "../film/listen";
import type { Pose } from "../swing/measure";
import { ClipError, dropTracker, loadTracker, openVideo, seek } from "../swing/tracker";
import { LOOK } from "./name";

export type Step = { stage: "load"; share: number } | { stage: "listen"; share: number } | { stage: "read"; done: number; of: number };
/** One hit: when it was, ms on the video's clock, and the bodies round it. */
export type Shot = { t: number; poses: Pose[] };

/** Least time between two hits, s: a player feeding themselves is slower than this, and so is one side of a rally. */
const APART = 1.2;
/** A picture that takes longer than this to arrive is left out, ms: some browsers never answer a seek. */
const PATIENCE = 5000;
/** The tracker's own picture is far smaller than this, so nothing bigger is copied for it. */
const LONGEST = 960;

const inTime = (work: Promise<void>) => Promise.race([work.then(() => true), new Promise<boolean>((ok) => setTimeout(() => ok(false), PATIENCE))]);

/** The moments the rule looks at for a hit, ms. Never before the video starts or after it ends. */
export function looksAt(hit: number, end: number): number[] {
  const out: number[] = [];
  for (let t = hit - LOOK.before; t <= hit + LOOK.after + 1; t += LOOK.step) if (t >= 0 && t < end) out.push(t);
  return out;
}

/** Reads every hit. Stops between two pictures when `stop` is aborted, keeping what has been handed over. */
export async function readSession(file: Blob, onStep: (s: Step) => void, onShot: (s: Shot) => void, stop: AbortSignal): Promise<void> {
  onStep({ stage: "listen", share: 0 });
  const { heard } = await listen(file, (share) => onStep({ stage: "listen", share }));
  const hits = heard ? shotsIn(momentsOf({ clips: [{ clip: 0, shift: 0, rate: 1, by: null }] }, [heard]), { apart: APART, reach: REACH.usual }).map((m) => m.t * 1000) : [];
  if (!hits.length) throw new ClipError("no-hits");
  if (stop.aborted) return;
  const landmarker = await loadTracker((share) => onStep({ stage: "load", share }));
  if (stop.aborted) return;
  const { video, done } = await openVideo(file);
  try {
    const scale = Math.min(1, LONGEST / Math.max(video.videoWidth, video.videoHeight));
    const canvas = document.createElement("canvas");
    canvas.width = Math.round(video.videoWidth * scale);
    canvas.height = Math.round(video.videoHeight * scale);
    const ctx = canvas.getContext("2d")!;
    for (const [i, hit] of hits.entries()) {
      onStep({ stage: "read", done: i, of: hits.length });
      const poses: Pose[] = [];
      for (const t of looksAt(hit, video.duration * 1000)) {
        if (stop.aborted) return;
        if (!(await inTime(seek(video, t / 1000)))) continue;
        ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
        const got = (() => {
          try {
            return landmarker.detect(canvas);
          } catch (e) {
            dropTracker();
            throw new ClipError("stopped", String(e));
          }
        })();
        const p = got.landmarks[0], w = got.worldLandmarks[0];
        if (p && w) poses.push({ t, p: p.map((q) => ({ x: q.x, y: q.y, v: q.visibility ?? 0 })), w: w.map((q) => [q.x, q.y, q.z]) });
      }
      onShot({ t: hit, poses });
    }
  } finally {
    done();
  }
}
