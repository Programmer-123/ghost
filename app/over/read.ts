// Reads two swings on this phone: the body in the pictures round each hit, and the pictures themselves. It reads each
// one just as the body check does (../swing/tracker.ts): a picture alone, copied to a canvas 1280 long at most.
// Nothing here leaves the browser, and nothing is kept once the page is closed.

import type { Moving } from "../swing/body";
import { ClipError, dropTracker, isBlack, loadTracker, openVideo, seek } from "../swing/tracker";
import { momentsOf } from "./moments";
import { laid, type Box, type Film, type Which } from "./ghost";

/** One ball somebody marked by eye: the video it's in, its pictures a second, and the hit, s on its clock. */
export type Ball = { file: File; fps: number; at: number };
export type Doing = { what: "tracker" | "reading"; share: number };

/** This many black pictures in a row at the start, and the browser isn't handing the video over. */
const BLACK = 6;
/** A phone stops a page's video while another app is in front, and a jump in it then never ends. */
const inSight = () => (document.hidden ? new Promise<void>((go) => document.addEventListener("visibilitychange", () => go(), { once: true })) : null);

/** How high a picture that is kept is, pixels: sharp on a phone, and two swings of them don't fill its memory. */
const HIGH = 720;
/** Kept a little past the window's edges. */
const SPARE = 0.05;

/** Both swings, or null when nobody could be made out at one of the hits. Rejects with what stopped it (`ClipError`), and with "stopped" once `live` says nobody is waiting. */
export async function readTwo(balls: Record<Which, Ball>, onDoing: (d: Doing) => void, live: () => boolean): Promise<Record<Which, Film> | null> {
  const tracker = await loadTracker((share) => onDoing({ what: "tracker", share }));
  const one = async (which: Which, from: number): Promise<Film> => {
    const { file, fps, at } = balls[which], { video, done } = await openVideo(file);
    try {
      const canvas = document.createElement("canvas"), scale = Math.min(1, 1280 / Math.max(video.videoWidth, video.videoHeight));
      [canvas.width, canvas.height] = [Math.round(video.videoWidth * scale), Math.round(video.videoHeight * scale)];
      const g = canvas.getContext("2d")!, aspect = video.videoWidth / video.videoHeight || 16 / 9;
      const poses: Moving[] = [], times: number[] = [], pictures: Blob[] = [], moments = momentsOf(at, fps, video.duration);
      let black = 0;
      for (const [i, { t, body }] of moments.entries()) {
        await inSight();
        if (!live()) throw new ClipError("stopped");
        onDoing({ what: "reading", share: from + i / moments.length / 2 });
        await seek(video, at + t / 1000);
        g.drawImage(video, 0, 0, canvas.width, canvas.height);
        if (black >= 0) {
          black = isBlack(canvas) ? black + 1 : -1; // one real picture and it isn't looked at again
          if (black >= BLACK) throw new ClipError("black");
        }
        times.push(t);
        pictures.push(await new Promise<Blob>((ok, fail) => canvas.toBlob((b) => (b ? ok(b) : fail(new ClipError("video"))), "image/jpeg", 0.8)));
        if (!body) continue;
        try {
          const seen = tracker.detect(canvas).landmarks[0];
          if (seen) poses.push({ t, points: seen.map((q) => ({ x: q.x, y: q.y, v: q.visibility ?? 0 })) });
        } catch (e) {
          dropTracker();
          throw new ClipError("stopped", String(e));
        }
        await new Promise((go) => setTimeout(go, 0));
      }
      return { aspect, poses, times, pictures, crop: { x: 0, y: 0, w: aspect, h: 1 } };
    } finally {
      done();
    }
  };
  const good = await one("good", 0), miss = await one("miss", 0.5), lay = laid(good, miss);
  return lay && { good: await cropped(good, lay.windows.good), miss: await cropped(miss, lay.windows.miss) };
}

/** Its pictures cut down to the part that is in the window, and a little more. */
async function cropped(film: Film, w: Box): Promise<Film> {
  const [x, y] = [Math.max(0, w.x - SPARE * w.w), Math.max(0, w.y - SPARE * w.h)];
  const crop = { x, y, w: Math.min(film.aspect, w.x + w.w * (1 + SPARE)) - x, h: Math.min(1, w.y + w.h * (1 + SPARE)) - y };
  const canvas = document.createElement("canvas"), g = canvas.getContext("2d")!, pictures: Blob[] = [];
  for (const whole of film.pictures) {
    const img = await createImageBitmap(whole), px = img.height, small = Math.min(1, HIGH / (crop.h * px));
    [canvas.width, canvas.height] = [Math.max(1, Math.round(crop.w * px * small)), Math.max(1, Math.round(crop.h * px * small))];
    g.drawImage(img, crop.x * px, crop.y * px, crop.w * px, crop.h * px, 0, 0, canvas.width, canvas.height);
    img.close();
    pictures.push(await new Promise<Blob>((ok, fail) => canvas.toBlob((b) => (b ? ok(b) : fail(new ClipError("video"))), "image/jpeg", 0.8)));
  }
  return { ...film, crop, pictures };
}
