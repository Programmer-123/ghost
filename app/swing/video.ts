// A video from this phone, opened out of sight, and finding one picture in it. Written round what browsers do: an iPhone
// draws nothing from a video until it is on the page and has been played once, a phone that locks or leaves the page
// stops everything part-way, and "seeked" can come before the new picture does, so the old one gets copied (WebKit bug
// 236604). Every wait has a limit, so nothing here can hang for good.
//
// Which picture is showing, checked on a clip with its pictures numbered (README, "The right picture"): Chromium says so
// rightly (requestVideoFrameCallback). Safari's engine often says so before the picture is there, with a time that
// isn't the picture's. So what counts is the picture itself: while it looks exactly like the last one, it is waited for.

import { ClipError, orStop } from "./trouble";

/** The most a wait for the video may take, ms: a 4K, 240 a second clip needs up to a second or two for one picture. */
const OPEN_MS = 20_000, SEEK_MS = 10_000;
/**
 * How long a picture that looks exactly like the last one is waited on, ms. A busy phone can be seconds behind. Two
 * pictures in a clip can really be the same, so each time the wait was for nothing the next is shorter.
 */
const LATE_MS = 4000;
/** How long when the browser says there's nothing better coming, or that something may be, ms. And how often it's looked at. */
const BETTER_MS = 250, LOOK_MS = 30;
/** A browser whose times have been wrong this often, about pictures that were there, isn't asked again. */
const OFTEN = 3;
/** The size pictures are compared at. Big enough that a player far away still changes some of it between two pictures. */
const SMALL = { w: 160, h: 90 };
/** Times one video is opened again when it fails or hangs. More than once, because a phone can be locked more than once. */
const REOPENS = 3;

export type Film = {
  video: HTMLVideoElement;
  /**
   * Puts the picture showing at `ms` on the video, ready to copy at once. `each` is how long one picture lasts, ms. Gives a
   * number that stays the same for as long as the picture does: the same one for different moments means nothing moved.
   */
  goTo: (ms: number, each: number) => Promise<number>;
  close: () => void;
};

export const wait = (ms: number) => new Promise<void>((ok) => setTimeout(ok, ms));

/** Waits while the page is out of sight. A phone gives a hidden page no pictures and may take its graphics away. */
export async function inSight(stop?: AbortSignal): Promise<void> {
  while (document.hidden) {
    await orStop(new Promise<void>((ok) => document.addEventListener("visibilitychange", () => ok(), { once: true })), stop);
    if (!document.hidden) await wait(300); // let the phone finish waking up
  }
}

/** `p`, or ClipError "stopped" once it has taken longer than `ms`. The time only counts while the page is in sight. */
function inTime(p: Promise<void>, ms: number, what: string): Promise<void> {
  return new Promise((ok, fail) => {
    let left = ms;
    const clock = setInterval(() => {
      if (!document.hidden) left -= 250;
      if (left > 0) return;
      clearInterval(clock);
      fail(new ClipError("stopped", `${what}: took too long`));
    }, 250);
    p.finally(() => clearInterval(clock)).then(ok, fail);
  });
}

/** One event, or an error when the video fails first. */
function heard(video: HTMLVideoElement, type: string, start: () => void): Promise<void> {
  return new Promise((ok, fail) => {
    const end = () => { video.removeEventListener(type, yes); video.removeEventListener("error", no); };
    const yes = () => { end(); ok(); }, no = () => { end(); fail(new Error(`${type}: ${video.error?.message || "the video failed"}`)); };
    video.addEventListener(type, yes);
    video.addEventListener("error", no);
    start();
  });
}

/**
 * Whether the picture that starts at `from` is the one showing at `at` (both s), in a clip with pictures `each` s long. Not
 * when the two are the same: moments are asked for at a picture's middle, so that is the question given back.
 */
export const covers = (from: number, at: number, each: number) => Math.abs(at - from) > 1e-4 && at - from > -each * 0.1 && at - from < each * 1.1;

export async function openFilm(file: Blob, stop?: AbortSignal): Promise<Film> {
  // A file the phone can't hand over (still in iCloud, or moved since) is a different trouble from one it can't play.
  const readable = file.slice(0, 16).arrayBuffer().catch((e: unknown) => { throw new ClipError("file", e); });
  const url = URL.createObjectURL(file);
  const video = document.createElement("video");
  video.muted = true;
  video.playsInline = true;
  video.preload = "auto";
  // Safari's engine copies only black from a video that isn't on the page, so it sits there while it is read, a dot
  // nobody can see or reach. `display: none` would bring the black back.
  video.tabIndex = -1;
  video.setAttribute("aria-hidden", "true");
  Object.assign(video.style, { position: "fixed", left: "0", top: "0", width: "2px", height: "2px", opacity: "0.01", pointerEvents: "none" });
  document.body.append(video);
  const close = () => {
    video.pause();
    video.remove();
    video.removeAttribute("src");
    video.load(); // lets go of the decoder now, not whenever the element is cleared away
    URL.revokeObjectURL(url);
    small.width = small.height = 0;
  };
  const small = document.createElement("canvas");
  small.width = SMALL.w;
  small.height = SMALL.h;
  const ctx = small.getContext("2d", { willReadFrequently: true })!;
  const look = () => {
    ctx.drawImage(video, 0, 0, SMALL.w, SMALL.h);
    return ctx.getImageData(0, 0, SMALL.w, SMALL.h).data;
  };
  /** What the last picture looked like, and how many different ones there have been. */
  let last: Uint8ClampedArray | null = null, looks = 0;
  /** The moment last asked for, s. */
  let asked = NaN;
  /** Black is a picture that wasn't handed over, which says nothing about which one it is. */
  const isNew = (now: Uint8ClampedArray) => now.some((v, i) => v !== last?.[i]) || now.every((v, i) => i % 4 === 3 || v <= 2);
  /** When the picture now showing starts, s, by the video's own clock: said by the browser each time it shows a new one. */
  let showing: number | null = null;
  const begin = async () => {
    showing = null;
    const opened = heard(video, "loadedmetadata", () => { video.src = url; video.load(); });
    // An iPhone draws nothing from a video, and copies nothing, until it has been played once, and may not load its
    // pictures before that either. So it's asked to play at once. A phone that says no (Low Power Mode) may still show
    // its pictures, and if they come out black the coach is told that.
    const played = video.play().catch(() => {});
    await inTime(opened, OPEN_MS, "opening");
    // A browser that knows the sound but not the picture (HEVC on many computers) opens it with no size.
    if (!video.videoWidth || !video.videoHeight || !(video.duration > 0)) throw new Error("no picture");
    await inTime(played, OPEN_MS, "playing");
    video.pause();
    last = look();
    asked = NaN;
  };
  try {
    const opened = begin().catch(async (e: unknown) => {
      await readable;
      throw e instanceof ClipError ? e : new ClipError("video", e);
    });
    await orStop(Promise.all([readable, opened]), stop);
  } catch (e) {
    close();
    throw e;
  }
  let said = 0, reopened = 0, came = () => {};
  /** Waits for a picture that never changed. Then the times the browser gave: any that fitted, and how many didn't. */
  let forNothing = 0, honest = false, misfits = 0;
  const listen = () => void video.requestVideoFrameCallback((_, about) => { showing = about.mediaTime; said += 1; came(); listen(); });
  if ("requestVideoFrameCallback" in HTMLVideoElement.prototype) listen();
  const seek = async (s: number, each: number): Promise<number> => {
    const was = showing, before = said, here = s === asked;
    asked = s;
    await inTime(heard(video, "seeked", () => { video.currentTime = s; }), SEEK_MS, "jumping");
    for (let from = performance.now(), moved = false; ; ) {
      const now = look(), told = said > before && showing !== null, fits = told && covers(showing!, s, each);
      honest ||= fits;
      const again = honest && told && showing === was;
      if (!moved && isNew(now)) {
        moved = true;
        looks += 1;
        from = performance.now();
      }
      last = now;
      const most = moved ? (!told || fits || misfits >= OFTEN ? 0 : BETTER_MS) : here ? 0 : again ? BETTER_MS : LATE_MS / (1 + forNothing);
      const left = most - (performance.now() - from);
      if (left <= 0) {
        if (moved && told && !fits) misfits += 1;
        if (!moved && !again && !here) forNothing += 1;
        return looks;
      }
      await Promise.race([new Promise<void>((ok) => { came = ok; }), wait(Math.min(left, LOOK_MS))]);
    }
  };
  return {
    video, close,
    goTo: async (ms, each) => {
      try {
        return await seek(ms / 1000, each / 1000);
      } catch (e) {
        if (reopened >= REOPENS) throw new ClipError("stuck", e);
        reopened += 1;
        // Opened afresh and asked once more, keeping everything read so far. A phone that has been locked can leave a jump
        // that never lands, and Safari's engine gives up on some videos part-way through one. It did open, so it's never
        // said that it can't be played.
        return await begin().then(() => seek(ms / 1000, each / 1000)).catch((e: unknown) => { throw new ClipError("stuck", e); });
      }
    },
  };
}
