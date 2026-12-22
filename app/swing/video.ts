// A video from this phone, opened out of sight, and finding one picture in it. Written round what an iPhone does:
// nothing can be drawn from a video until it is on the page and has been played once, "seeked" can fire before the new
// picture is there (WebKit bug 236604, whose answer is requestVideoFrameCallback), and a phone that locks or leaves the
// page stops everything part-way. Every wait has a limit, so nothing here can hang for good.

import { ClipError, orStop } from "./trouble";

/** The most a wait for the video may take, ms: a 4K, 240 a second clip needs up to a second or two for one picture. */
const OPEN_MS = 20_000, SEEK_MS = 10_000;
/**
 * After the seek says it's done, how long the right picture may take to arrive. A busy phone can be this far behind, and
 * copying too soon gives the picture before: seen in Chromium, where it moved a knee by 2 degrees.
 */
const LATE_MS = 4000;
/** Once a new picture has come that isn't quite the one expected (a clip's rate can drift), how long a better one may take. */
const BETTER_MS = 250;
/** A browser that has never said which picture it shows, after this many, isn't waited on that long again. */
const NEVER_SAID = 3, SETTLE_MS = 40;

export type Film = {
  video: HTMLVideoElement;
  /** Puts the picture showing at `ms` on the video, ready to copy. `each` is how long one picture lasts, ms. */
  goTo: (ms: number, each: number) => Promise<void>;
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

/** One event, or an error when the video fails or it takes too long. The time only counts while the page is in sight. */
function heard(video: HTMLVideoElement, type: string, ms: number, start: () => void): Promise<void> {
  return new Promise((ok, fail) => {
    let left = ms;
    const end = (what: () => void) => {
      clearInterval(clock);
      video.removeEventListener(type, yes);
      video.removeEventListener("error", no);
      what();
    };
    const yes = () => end(ok), no = () => end(() => fail(new Error(`${type}: ${video.error?.message || "the video failed"}`)));
    const clock = setInterval(() => {
      if (!document.hidden) left -= 250;
      if (left <= 0) end(() => fail(new Error(`${type}: took too long`)));
    }, 250);
    video.addEventListener(type, yes);
    video.addEventListener("error", no);
    start();
  });
}

/** Whether the picture that starts at `from` is the one showing at `at` (both s), in a clip with pictures `each` s long. */
export const covers = (from: number, at: number, each: number) => at - from > -each * 0.1 && at - from < each * 1.1;

export async function openFilm(file: Blob, stop?: AbortSignal): Promise<Film> {
  // A file the phone can't hand over (still in iCloud, or moved since) is a different trouble from one it can't play.
  await orStop(file.slice(0, 16).arrayBuffer().catch((e: unknown) => { throw new ClipError("file", e); }), stop);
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
  };
  /** When the picture now showing starts, s, by the video's own clock: said by the browser each time it shows a new one. */
  let showing: number | null = null;
  const begin = async () => {
    showing = null;
    await heard(video, "loadedmetadata", OPEN_MS, () => { video.src = url; video.load(); });
    // A browser that knows the sound but not the picture (HEVC on many computers) opens it with no size.
    if (!video.videoWidth || !video.videoHeight || !(video.duration > 0)) throw new Error("no picture");
    // An iPhone draws nothing from a video, and copies nothing, until it has been played once.
    await Promise.race([video.play().catch(() => {}), wait(3000)]);
    video.pause();
  };
  try {
    await orStop(begin().catch((e: unknown) => { throw new ClipError("video", e); }), stop);
  } catch (e) {
    close();
    throw e;
  }
  let quiet = 0, came = () => {};
  const says = "requestVideoFrameCallback" in HTMLVideoElement.prototype;
  const listen = () => void video.requestVideoFrameCallback((_, about) => { showing = about.mediaTime; came(); listen(); });
  if (says) listen();
  const seek = async (s: number, each: number) => {
    const was = showing;
    await heard(video, "seeked", SEEK_MS, () => { video.currentTime = s; });
    // Nothing is said when the picture hasn't changed, and nothing is needed: the right one is showing already.
    const right = () => showing !== null && covers(showing, s, each);
    for (let left = says && quiet < NEVER_SAID ? LATE_MS : SETTLE_MS; !right() && left > 0; ) {
      const from = performance.now(), before = showing;
      await Promise.race([new Promise<void>((ok) => { came = ok; }), wait(left)]);
      left = showing === before ? left - (performance.now() - from) : BETTER_MS;
    }
    quiet = right() || showing !== was ? 0 : quiet + 1;
  };
  return {
    video, close,
    goTo: async (ms, each) => {
      try {
        await seek(ms / 1000, each / 1000);
      } catch {
        // Opened afresh and asked once more. A phone that has been locked can leave a jump that never lands, and Safari's
        // engine gives up on some videos part-way through one. It did open, so it's never said that it can't be played.
        await begin().then(() => seek(ms / 1000, each / 1000)).catch((e: unknown) => { throw new ClipError("stuck", e); });
      }
    },
  };
}
