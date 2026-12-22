// Reads the body round each marked ball while the coach is still marking, one picture at a time so a tap is never kept
// waiting, and then the two swings that are drawn, with their pictures. Everything happens on this phone.
//
// The only file here that touches the body tracker (../swing/tracker.ts), and it reads each picture just as the body
// check does: a picture alone, copied to a canvas with a long side of 1280 at most.

import { ClipError, dropTracker, isBlack, loadTracker, openVideo, seek } from "../swing/tracker";
import type { Pose } from "../swing/measure";
import type { Moving } from "../swing/body";
import { FROM, TO, laid, type Box, type Film } from "./ghost";
import { NEAR, WHOLE, nextToRead, picturesOf, timeOf, type Mark } from "./why";

export type Marks = Parameters<typeof nextToRead>[0];
/** What the reader is doing: fetching the tracker, reading a ball, cutting the two swings' pictures, or nothing. */
export type Doing = { what: "tracker"; share: number } | { what: "ball" } | { what: "pictures"; share: number } | null;
export type Reader = {
  /** Opens the video, and gives its length, s. Rejects when this browser can't show it. */
  open: () => Promise<number>;
  /** The balls as they are marked now. Reading starts by itself and follows them. */
  want: (marks: Marks) => void;
  /** True once a ball has been read. */
  has: (t: number) => boolean;
  doing: () => Doing;
  /** Resolves when every ball that is marked In or Out has been read. Rejects with what stopped it (`ClipError`). */
  all: () => Promise<void>;
  /** The whole second round these balls, or round every marked one. */
  whole: (hits?: readonly number[]) => Promise<void>;
  poses: () => Pose[];
  aspect: () => number;
  /** The two swings to draw, with their pictures. Null when nobody was found at the hit in one of them. */
  films: (hits: Record<Mark, number>) => Promise<Record<Mark, Film> | null>;
  close: () => void;
};

/** This many black pictures in a row at the start, and the browser isn't handing the video over. */
const BLACK = 6;
/** Pictures a second kept of the two drawn swings, and how high one is, pixels: sharp on a phone, and 5 MB for the two. */
const SHOWN_RATE = 60, SHOWN_HIGH = 720;
/** Kept a little past the window's edges. */
const SPARE = 0.05;

const pause = () => new Promise<void>((go) => setTimeout(go, 0));
/** A phone stops a page's video while another is in front, and a jump in it then never ends. */
const inSight = () => (document.hidden ? new Promise<void>((go) => document.addEventListener("visibilitychange", () => go(), { once: true })) : null);

export function openReader(file: File, fps: number, onChange: () => void): Reader {
  const frames = new Map<number, Pose | null>(), balls = new Map<number, "near" | "whole">();
  let marks: Marks = [], doing: Doing = null, closed = false, black = 0;
  let source: Promise<{ video: HTMLVideoElement; done: () => void }> | null = null;
  const canvas = document.createElement("canvas");
  let ctx: CanvasRenderingContext2D | null = null, aspect = 16 / 9;
  const set = (d: Doing) => {
    doing = d;
    onChange();
  };

  const video = async () => {
    source ??= openVideo(file).catch((e: unknown) => {
      source = null;
      throw e;
    });
    const { video: v } = await source;
    if (!ctx) {
      const scale = Math.min(1, 1280 / Math.max(v.videoWidth, v.videoHeight));
      [canvas.width, canvas.height] = [Math.round(v.videoWidth * scale), Math.round(v.videoHeight * scale)];
      aspect = v.videoWidth / v.videoHeight || 16 / 9;
      ctx = canvas.getContext("2d")!;
    }
    return v;
  };
  const stopIfClosed = () => {
    if (closed) throw new ClipError("stopped");
  };

  async function picture(k: number): Promise<void> {
    if (frames.has(k)) return;
    const tracker = await loadTracker((share) => set({ what: "tracker", share })), v = await video();
    await inSight();
    stopIfClosed();
    await seek(v, timeOf(k, fps) / 1000);
    stopIfClosed();
    ctx!.drawImage(v, 0, 0, canvas.width, canvas.height);
    if (black >= 0) {
      black = isBlack(canvas) ? black + 1 : -1; // one real picture and it isn't looked at again
      if (black >= BLACK) throw new ClipError("black");
    }
    const got = (() => {
      try {
        return tracker.detect(canvas);
      } catch (e) {
        dropTracker();
        throw new ClipError("stopped", String(e));
      }
    })();
    const p = got.landmarks[0], w = got.worldLandmarks[0];
    frames.set(k, p ? { t: timeOf(k, fps), p: p.map((q) => ({ x: q.x, y: q.y, v: q.visibility ?? 0 })), w: w?.map((q) => [q.x, q.y, q.z] as [number, number, number]) } : null);
    await pause();
  }
  async function ball(t: number, reach: "near" | "whole") {
    if (balls.get(t) === "whole" || balls.get(t) === reach) return;
    if (doing?.what !== "ball") set({ what: "ball" });
    for (const k of picturesOf(t, reach === "near" ? NEAR : WHOLE, fps, (await video()).duration)) await picture(k);
    balls.set(t, reach);
    onChange();
  }

  // One thing at a time, in the order it was asked for: the tracker and the video are shared.
  let line: Promise<unknown> = Promise.resolve();
  const inLine = <T,>(what: () => Promise<T>): Promise<T> => {
    /** Once more from the start of the picture it stopped on: a phone can drop a video when another app is opened. */
    const twice = () => what().catch(async (e: unknown) => {
      if (closed || !(e instanceof ClipError) || e.why !== "stopped") throw e;
      await source?.then((s) => s.done()).catch(() => {});
      [source, ctx] = [null, null];
      return what();
    });
    const next = line.then(twice);
    line = next.catch(() => {});
    return next.finally(() => doing && set(null));
  };
  const marked = () => marks.filter((m) => m.mark === "in" || m.mark === "out");
  const follow = async () => {
    for (let t = nextToRead(marks, (x) => balls.has(x)); t !== null; t = nextToRead(marks, (x) => balls.has(x))) await ball(t, "near");
  };
  let following: Promise<void> | null = null;
  const start = () => (following ??= inLine(follow).finally(() => { following = null; }));

  const reader: Reader = {
    open: async () => (await video()).duration,
    want: (next) => {
      marks = next;
      // What stops it is told to whoever waits for `all`: while the coach is marking there is nothing for them to do.
      start().catch(() => {});
    },
    has: (t) => balls.has(t),
    doing: () => doing,
    all: async () => {
      while (marked().some((m) => !balls.has(m.t))) await inLine(async () => { for (const m of marked()) await ball(m.t, "near"); });
    },
    whole: (hits) => inLine(async () => { for (const t of hits ?? marked().map((m) => m.t)) await ball(t, "whole"); }),
    poses: () => [...frames.values()].filter((p) => p !== null).sort((a, b) => a.t - b.t),
    aspect: () => aspect,
    films: (hits) => inLine(async () => {
      const film = (hit: number): Film => ({ hit, aspect, times: [], pictures: [], crop: { x: 0, y: 0, w: aspect, h: 1 }, poses: movingOf(reader.poses(), hit) });
      const films = { in: film(hits.in), out: film(hits.out) }, lay = laid(films.in, films.out);
      if (!lay) return null;
      const v = await video(), step = Math.max(1, Math.round(fps / SHOWN_RATE)), jobs = (["in", "out"] as const).flatMap((mark) => {
        const at = Math.floor((hits[mark] / 1000) * fps), first = at + Math.ceil(((FROM / 1000) * fps) / step) * step;
        return Array.from({ length: Math.floor((((TO - FROM) / 1000) * fps) / step) + 1 }, (_, i) => ({ mark, k: first + i * step })).filter(({ k }) => k >= 0 && timeOf(k, fps) < v.duration * 1000);
      });
      for (const [i, { mark, k }] of jobs.entries()) {
        set({ what: "pictures", share: i / jobs.length });
        await inSight();
        stopIfClosed();
        await seek(v, timeOf(k, fps) / 1000);
        const crop = inside(lay.windows[mark], aspect), jpeg = await cut(v, crop, aspect);
        films[mark].crop = crop;
        films[mark].times.push(timeOf(k, fps) - hits[mark]);
        films[mark].pictures.push(jpeg);
      }
      return films;
    }),
    close: () => {
      closed = true;
      void source?.then((s) => s.done()).catch(() => {});
    },
  };
  return reader;
}

/** The body in every picture read round a hit, ms from it, to four places: a tenth of a pixel. */
function movingOf(poses: readonly Pose[], hit: number): Moving[] {
  const at = (x: number, places: number) => Number(x.toFixed(places));
  return poses.filter((p) => p.t >= hit - WHOLE.before - 50 && p.t <= hit + WHOLE.after + 50).map((p) => ({ t: at(p.t - hit, 1), points: p.p.map((s) => ({ x: at(s.x, 4), y: at(s.y, 4), v: at(s.v, 2) })) }));
}

/** The part of the picture that is in the window, and a little more. */
function inside(w: Box, aspect: number): Box {
  const [x, y] = [Math.max(0, w.x - SPARE * w.w), Math.max(0, w.y - SPARE * w.h)];
  return { x, y, w: Math.min(aspect, w.x + w.w * (1 + SPARE)) - x, h: Math.min(1, w.y + w.h * (1 + SPARE)) - y };
}
/** That part, as a JPEG. */
function cut(v: HTMLVideoElement, box: Box, aspect: number): Promise<Blob> {
  const px = v.videoHeight, scale = Math.min(1, SHOWN_HIGH / (box.h * px)), c = document.createElement("canvas");
  [c.width, c.height] = [Math.max(1, Math.round(box.w * px * scale)), Math.max(1, Math.round(box.h * px * scale))];
  // Across the picture is counted in heights, so a video whose pixels aren't square still comes out right.
  c.getContext("2d")!.drawImage(v, (box.x / aspect) * v.videoWidth, box.y * px, (box.w / aspect) * v.videoWidth, box.h * px, 0, 0, c.width, c.height);
  return new Promise((ok, fail) => c.toBlob((b) => (b ? ok(b) : fail(new ClipError("video"))), "image/jpeg", 0.78));
}
