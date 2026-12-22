// Everything that can stop a body check, and what the coach is told: what happened, then what to do next.

export type Why = "graphics-off" | "graphics-lost" | "offline" | "outdated" | "tracker" | "file" | "video" | "black" | "stuck" | "stopped" | "cut-short" | "silent" | "sound" | "too-big" | "no-hits" | "slow" | "unsure" | "mark" | "others";

export class ClipError extends Error {
  constructor(readonly why: Why, detail: unknown = "") {
    super(String(detail) || why);
  }
}

/** Thrown when the coach stops a video or leaves. Not a failure, so nothing is shown. */
export class Stopped extends Error {}

/** What `p` gives, or Stopped as soon as the coach stops it. */
export function orStop<T>(p: Promise<T>, stop?: AbortSignal): Promise<T> {
  if (!stop) return p;
  return new Promise((ok, fail) => {
    const onStop = () => fail(new Stopped());
    if (stop.aborted) onStop();
    else stop.addEventListener("abort", onStop);
    p.then(ok, fail).finally(() => stop.removeEventListener("abort", onStop));
  });
}

export const TROUBLE: Record<Why, string> = {
  "graphics-off": "This browser's graphics (WebGL) are switched off, and the body tracker needs them. Open this page in Safari or Chrome itself, not inside another app. If the iPhone is in Lockdown Mode, turn it off for this website.",
  "graphics-lost": "The phone took the page's graphics away part-way, usually to save memory. Close other apps and tabs, then open the video again.",
  offline: "The body tracker didn't finish downloading. The part that arrived is kept, so find a better signal or Wi-Fi and open the video again to carry on.",
  outdated: "This page is out of date, so it couldn't fetch the body tracker. Reload the page, then open the video again.",
  tracker: "The body tracker didn't start. Close other apps and tabs, reload the page and try again.",
  file: "The phone couldn't read that file. If the video is in iCloud, open it in Photos first so it downloads, then choose it again.",
  video: "This browser can't play that video, so it can't be measured. Open it on the phone that filmed it. For next time on an iPhone: Settings, Camera, Formats, Most Compatible.",
  black: "This browser couldn't read the pictures in that video, so nothing was measured. It isn't how it was filmed. Turn off Low Power Mode if it's on, load the page again and retry, or try it in another browser.",
  stuck: "The video stopped part-way and wouldn't carry on. Try it again. If it stops again, trim it to about ten swings in Photos and use that.",
  stopped: "Reading stopped part way through, so nothing was measured. The video itself may be fine. Load the page again and retry.",
  "cut-short": "This video was still being read when you left the page or it closed, so it stopped and nothing was kept. Open it again and stay on this page until it's done. If the page keeps closing by itself, close other apps and trim the video to about ten swings.",
  silent: "This video has no sound, and the hits are found by their sound. If the original has sound, save it to Files (Share, Save to Files) and choose it from there, because an iPhone can change a video picked from Photos. Otherwise film again with the sound on.",
  sound: "This browser can't read the sound in this video, so it can't find the hits. Use the original from the phone's camera, not a screen recording or a copy from another app.",
  "too-big": "This video would have to be loaded whole to hear the hits, and it's too big for that. Trim it to about ten swings, or use the original from the phone's camera.",
  "no-hits": "No hits could be heard in this video, so there's nothing to measure. Use a clip of real balls being hit, filmed at normal speed with the sound on: slow motion stretches the sound.",
  slow: "Sounds were heard, but the player's hand wasn't swinging at any of them, so nothing was measured. The video may be slowed down: slow motion stretches the swing and its sound. Film at normal speed, with only the player in the picture.",
  unsure: "Sounds were heard, but none could be matched to this player's swing, so nothing was measured. Film from the side at normal speed, with the player's whole body and racket arm in the picture all the way through.",
  mark: "The player's hand doesn't come through the ball at the moment you marked, so nothing was measured. Mark the picture where the ball is on the racket.",
  others: "Somebody else was in the picture, and the tracker can mix two people up, so nothing was measured. Film again with only the player in the picture: no partner, no coach, nobody behind the glass.",
};
