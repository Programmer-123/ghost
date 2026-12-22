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

/** Safari can say it has jumped before the new picture is there. How long to wait for the picture itself, ms. */
const SHOWN = 400;

const after = (ms: number) => new Promise<false>((ok) => setTimeout(() => ok(false), ms));

/** Jumps, and waits for the picture as well as the jump. False when the jump took too long. */
async function show(video: HTMLVideoElement, s: number): Promise<boolean> {
  let call = 0;
  const drawn = new Promise<void>((ok) => {
    if ("requestVideoFrameCallback" in video) call = video.requestVideoFrameCallback(() => ok());
    else setTimeout(ok, 60);
  });
  const there = await Promise.race([seek(video, s).then(() => true), after(PATIENCE)]);
  if (there) await Promise.race([drawn, after(SHOWN)]);
  if (call) video.cancelVideoFrameCallback(call);
  return there;
}

/** A small copy of the picture, to tell a new picture from the last one still standing there. */
function print(from: HTMLCanvasElement, small: CanvasRenderingContext2D): string {
  small.drawImage(from, 0, 0, small.canvas.width, small.canvas.height);
  return small.getImageData(0, 0, small.canvas.width, small.canvas.height).data.join();
}

/** The moments the rule looks at for a hit, ms. Never before the video starts or after it ends. */
export function looksAt(hit: number, end: number): number[] {
  const out: number[] = [];
  for (let t = hit - LOOK.before; t <= hit + LOOK.after + 1; t += LOOK.step) if (t >= 0 && t < end) out.push(t);
  return out;
}

/** Fewer different pictures than this round a hit, and the browser is showing old ones: that hit isn't named. */
const FRESH = 6;
/** This many such hits in a row from the start, and the coach is told, rather than shown a list of "Not sure". */
const FROZEN = 2;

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
    const tiny = document.createElement("canvas");
    tiny.width = 64;
    tiny.height = 36;
    const small = tiny.getContext("2d", { willReadFrequently: true })!;
    let frozen = 0;
    for (const [i, hit] of hits.entries()) {
      onStep({ stage: "read", done: i, of: hits.length });
      const poses: Pose[] = [];
      const times = looksAt(hit, video.duration * 1000), seen = new Set<string>();
      for (const t of times) {
        if (stop.aborted) return;
        if (!(await show(video, t / 1000))) continue;
        ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
        const now = print(canvas, small);
        if (seen.has(now)) continue; // an old picture again says nothing about how the body moved
        seen.add(now);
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
      const stale = seen.size < Math.min(FRESH, times.length);
      if (frozen >= 0) frozen = stale ? frozen + 1 : -1; // one good hit and it isn't counted again
      if (frozen >= Math.min(FROZEN, hits.length)) throw new ClipError("black");
      onShot({ t: hit, poses: stale ? [] : poses });
    }
  } finally {
    done();
  }
}
