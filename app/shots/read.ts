// Reads a whole practice on the coach's own phone: every hit is found by its sound (app/film), then the body is
// followed in the few pictures round each one (the body check's own tracker, app/swing/tracker.ts). Nothing leaves the
// phone. Shots are handed over as they are read, so the coach can start watching before the end.

import { momentsOf, shotsIn, REACH } from "../film/hits";
import { listen } from "../film/listen";
import type { Pose } from "../swing/measure";
import { ClipError, Stopped, holdTracker, type Held } from "../swing/tracker";
import { orStop } from "../swing/trouble";
import { inSight, openFilm } from "../swing/video";
import { LOOK } from "./name";

export type Step = { stage: "load"; share: number } | { stage: "listen"; share: number } | { stage: "read"; done: number; of: number };
/** One hit: when it was, ms on the video's clock, and the bodies round it. */
export type Shot = { t: number; poses: Pose[] };

/** Least time between two hits, s: a player feeding themselves is slower than this, and so is one side of a rally. */
const APART = 1.2;
/** The tracker's own picture is far smaller than this, so nothing bigger is copied for it. */
const LONGEST = 960;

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
  try {
    await read(file, onStep, onShot, stop);
  } catch (e) {
    if (!(e instanceof Stopped)) throw e;
  }
}

async function read(file: Blob, onStep: (s: Step) => void, onShot: (s: Shot) => void, stop: AbortSignal): Promise<void> {
  onStep({ stage: "listen", share: 0 });
  const { heard, movie } = await orStop(listen(file, (share) => onStep({ stage: "listen", share })), stop);
  const hits = heard ? shotsIn(momentsOf({ clips: [{ clip: 0, shift: 0, rate: 1, by: null }] }, [heard]), { apart: APART, reach: REACH.usual }).map((m) => m.t * 1000) : [];
  if (!hits.length) throw new ClipError("no-hits");
  // The video before the tracker: one that can't be played shouldn't cost the download.
  const film = await openFilm(file, stop), { video } = film;
  const canvas = document.createElement("canvas");
  let tracker: Held | null = null;
  try {
    tracker = await holdTracker((s) => {
      if (s.stage === "load") onStep({ stage: "load", share: s.got / s.of });
      if (s.stage === "start") onStep({ stage: "load", share: 1 });
    }, stop);
    const scale = Math.min(1, LONGEST / Math.max(video.videoWidth, video.videoHeight)), fps = movie?.video?.fps ?? 0, each = 1000 / (fps > 5 ? fps : 30);
    canvas.width = Math.round(video.videoWidth * scale);
    canvas.height = Math.round(video.videoHeight * scale);
    const ctx = canvas.getContext("2d")!;
    let frozen = 0, last = -1;
    for (const [i, hit] of hits.entries()) {
      onStep({ stage: "read", done: i, of: hits.length });
      const poses: Pose[] = [], times = looksAt(hit, video.duration * 1000);
      let fresh = 0;
      for (const t of times) {
        await inSight(stop);
        const look = await orStop(film.goTo(t, each), stop);
        if (look === last) continue; // an old picture again says nothing about how the body moved
        last = look;
        fresh += 1;
        ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
        const got = await tracker.detect(canvas), p = got.landmarks[0], w = got.worldLandmarks[0];
        if (p && w) poses.push({ t, p: p.map((q) => ({ x: q.x, y: q.y, v: q.visibility ?? 0 })), w: w.map((q) => [q.x, q.y, q.z]) });
      }
      const stale = fresh < Math.min(FRESH, times.length);
      if (frozen >= 0) frozen = stale ? frozen + 1 : -1; // one good hit and it isn't counted again
      if (frozen >= Math.min(FROZEN, hits.length)) throw new ClipError("black");
      onShot({ t: hit, poses: stale ? [] : poses });
    }
  } finally {
    canvas.width = canvas.height = 0;
    tracker?.done();
    film.close();
  }
}
