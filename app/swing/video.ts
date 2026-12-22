// A video from this phone, opened out of sight, and finding one picture in it. Written round what an iPhone does:
// nothing can be drawn from a video until it is on the page and has been played once, "seeked" can fire before the new
// picture is there (WebKit bug 236604, whose answer is requestVideoFrameCallback), and a phone that locks or leaves the
// page stops everything part-way. Every wait has a limit, so nothing here can hang for good.

import { ClipError, orStop } from "./trouble";

/** The most a wait for the video may take, ms: a 4K, 240 a second clip needs up to a second or two for one picture. */
const OPEN_MS = 20_000, SEEK_MS = 10_000;
/** After the seek says it's done, how long the picture itself may take. It doesn't come at all when it hasn't changed. */
const SHOW_MS = 250;
/** A browser that has never said a picture was shown, after this many, isn't waited on that long again. */
const NEVER_SHOWN = 4, SETTLE_MS = 40;

export type Film = {
  video: HTMLVideoElement;
  /** Puts the picture showing at `ms` on the video, ready to copy. */
  goTo: (ms: number) => Promise<void>;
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

/** One event, or an error after so long. The time only counts while the page is in sight. */
function heard(video: HTMLVideoElement, type: string, ms: number, start: () => void): Promise<void> {
  return new Promise((ok, fail) => {
    let left = ms;
    const end = (what: () => void) => {
      clearInterval(clock);
      video.removeEventListener(type, yes);
      video.removeEventListener("error", no);
      what();
    };
    const yes = () => end(ok), no = () => end(() => fail(new ClipError("video", video.error?.message)));
    const clock = setInterval(() => {
      if (!document.hidden) left -= 250;
      if (left <= 0) end(() => fail(new ClipError("stuck", type)));
    }, 250);
    video.addEventListener(type, yes);
    video.addEventListener("error", no);
    start();
  });
}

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
  try {
    await orStop(heard(video, "loadedmetadata", OPEN_MS, () => { video.src = url; video.load(); }).catch((e: ClipError) => {
      throw new ClipError("video", e);
    }), stop);
    // A browser that knows the sound but not the picture (HEVC on many computers) opens it with no size.
    if (!video.videoWidth || !video.videoHeight || !(video.duration > 0)) throw new ClipError("video", "no picture");
    // An iPhone draws nothing from a video, and copies nothing, until it has been played once.
    await orStop(Promise.race([video.play().catch(() => {}), wait(3000)]), stop);
    video.pause();
  } catch (e) {
    close();
    throw e;
  }
  let shows = 0, misses = 0;
  const seek = async (s: number) => {
    let id = 0;
    const shown = "requestVideoFrameCallback" in video ? new Promise<boolean>((ok) => { id = video.requestVideoFrameCallback(() => ok(true)); }) : null;
    await heard(video, "seeked", SEEK_MS, () => { video.currentTime = s; });
    if (!shown) return wait(SETTLE_MS);
    if (await Promise.race([shown, wait(shows || misses < NEVER_SHOWN ? SHOW_MS : SETTLE_MS)])) shows += 1;
    else {
      misses += 1;
      video.cancelVideoFrameCallback(id);
    }
  };
  return {
    video, close,
    goTo: async (ms) => {
      try {
        await seek(ms / 1000);
      } catch (e) {
        if (!(e instanceof ClipError) || e.why !== "stuck") throw e;
        // Once more from a standing start: waking a phone can leave a seek that never finishes.
        await video.play().catch(() => {});
        video.pause();
        await seek(ms / 1000);
      }
    },
  };
}
