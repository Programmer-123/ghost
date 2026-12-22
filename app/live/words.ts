// What the live practice says out loud and on the screen. No number is ever spoken: a cue on the middle of a few swings
// is a nudge, not a measurement to quote.

import type { Why } from "../swing/measure";
import type { Trouble } from "./eyes";
import type { Say } from "./session";
import type { Setup, What } from "./setup";

type Tone = "tick" | "there" | "cue" | "plain";
export type Heard = { tone: Tone; words: string };

const PART: Record<What, string> = { knee: "your front leg", bodyLean: "your body" };

export function unseenWords(what: What, why: Why | "lost"): string {
  if (why === "lost") return "I keep losing you. Only you in the picture, please.";
  if (why === "plane" || why === "view") return `I can't see ${PART[what]} from here. Put the phone side on to you.`;
  return `I can't see ${PART[what]} clearly. Check the light, and that all of you is in the picture.`;
}

export function heard(s: Say, setup: Setup): Heard {
  switch (s.say) {
    case "read": return { tone: "tick", words: "" };
    case "there": return { tone: "there", words: "That's it." };
    case "cue": return { tone: "cue", words: setup.cue };
    case "practice": return { tone: "plain", words: `Now with cues. ${setup.cue}` };
    case "last": return { tone: "plain", words: s.stopped ? "That's enough cues for today. A few quiet ones to finish." : "Last ones, no cues. See if it stays." };
    case "wait": return { tone: "plain", words: "A few more swings first." };
    case "unseen": return { tone: "plain", words: unseenWords(setup.what, s.why) };
    case "done": return { tone: "there", words: "All done. Come and look." };
  }
}
export const BEGIN: Heard = { tone: "plain", words: "I can see you. The first swings are quiet. Swing as you normally do." };
export const MOVED: Heard = { tone: "plain", words: "The phone has moved, so we'll start again." };

export const TROUBLE: Record<Trouble | "slow" | "ended", { title: string; words: string }> = {
  denied: { title: "The camera is switched off for this page.", words: "Allow it in your browser's settings for this site, then try again. The picture stays on this phone." },
  none: { title: "No camera found.", words: "Open this page on a phone." },
  busy: { title: "The camera didn't start.", words: "Another app may be using it. Close that one and try again." },
  blocked: { title: "This browser can't use the camera here.", words: "Some apps open links in their own small browser. Open the page in Safari or Chrome." },
  tracker: { title: "The body tracker didn't load.", words: "Check you're online, then try again." },
  slow: { title: "This phone can't keep up.", words: "It's reading too few pictures a second to see a swing properly, so it stopped rather than guess. Close other apps, or try a newer phone." },
  ended: { title: "The camera stopped.", words: "That happens when the phone locks or a call comes in. This practice wasn't kept." },
};
