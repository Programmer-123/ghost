// What goes in the clip, drawn on one canvas: the picture, the coach's lines on it, and a black strip under it with the
// cue in the coach's own words, their name, and ours small. The canvas on the screen is the one that's recorded, so what
// the coach sees is what the player gets. Everything is sized by the width, because a phone shows a clip as wide as it can.

import { BRAND } from "../coach/brand";
import { INKS, INK_COLOUR, drawMarks, type Ink, type Mark } from "../coach/frame";
import { INK, MOCK, QUIET, RULE, SOFT, fitted, spaced, type Faces } from "../coach/picture";
import { INK_WORDS } from "../coach/words";

/** The words on the strip. */
export type Words = { cue: string; coach: string; /** A made-up player's clip says so. */ mock?: boolean };
export type Strip = { high: number; /** `inks` = the colours on the picture now, in INKS order. */ paint: (g: CanvasRenderingContext2D, y: number, inks: readonly Ink[]) => void };
/** The colours some lines are in, in the order they're named. */
export const inksOf = (marks: readonly Mark[]): Ink[] => INKS.filter((ink) => marks.some((m) => m.ink === ink));

/** The strip under a picture `W` by `H`, as high as its words need. A wide one is watched with the phone turned, so its
 *  words can be smaller. */
export function stripFor(f: Faces, { cue, coach, mock }: Words, W: number, H: number): Strip {
  const u = (W / 720) * (W > H ? 0.78 : 1);
  const [pad, foot] = [26 * u, 58 * u];
  const ruler = document.createElement("canvas").getContext("2d");
  const said = cue && ruler ? fitted(ruler, f.serif, cue, W - 2 * pad, [{ size: 50, most: 1 }, { size: 44, most: 2 }, { size: 38, most: 3 }, { size: 32, most: 4 }].map((s) => ({ ...s, size: s.size * u }))) : null;
  const words = said ? said.said.length * said.size * 1.1 + 24 * u : 0;
  const high = Math.ceil((foot + words) / 2) * 2;
  const paint: Strip["paint"] = (g, y, inks) => {
    g.fillStyle = "#000";
    g.fillRect(0, y, W, high);
    g.fillStyle = RULE;
    g.fillRect(0, y, W, 1.5 * u);
    g.textBaseline = "alphabetic";
    if (said) {
      g.font = `italic 400 ${said.size}px ${f.serif}`;
      g.fillStyle = INK;
      said.said.forEach((l, i) => g.fillText(l, pad, y + 20 * u + said.size * (0.86 + i * 1.1)));
    }
    const base = y + high - 22 * u;
    const small = { size: 19 * u, space: 0.1 };
    const made = `Made with ${BRAND}`;
    g.font = `300 ${19 * u}px ${f.body}`;
    g.fillStyle = QUIET;
    const room = W - 2 * pad - g.measureText(made).width - 24 * u;
    g.fillText(made, W - pad - g.measureText(made).width, base);
    // While lines are on the picture, what their colours mean takes the coach's name's place.
    let x = pad;
    for (const ink of inks) {
      g.fillStyle = INK_COLOUR[ink];
      g.fillRect(x, base - 8 * u, 30 * u, 4 * u);
      x += 40 * u;
      x += spaced(g, f, INK_WORDS[ink].player, x, base, { ...small, size: 17 * u, colour: INK }) + 18 * u;
    }
    if (inks.length) return;
    if (mock) return void spaced(g, f, "[ mock ]", pad, base, { ...small, colour: MOCK });
    // A long name gets smaller sooner than touch ours.
    const wide = spaced(g, f, coach, pad, -999, small);
    spaced(g, f, coach, pad, base, { ...small, size: small.size * Math.min(1, room / Math.max(1, wide)), colour: SOFT });
  };
  return { high, paint };
}

/** One picture of the video with the lines on it. The last one stays when the video has no picture ready. */
export function drawPicture(g: CanvasRenderingContext2D, video: HTMLVideoElement, W: number, H: number, marks: readonly Mark[]) {
  if (video.readyState >= 2) g.drawImage(video, 0, 0, W, H);
  if (!marks.length) return;
  g.save();
  g.beginPath();
  g.rect(0, 0, W, H);
  g.clip();
  drawMarks(g, marks, { left: 0, top: 0, width: W, height: H }, W * (W > H ? 0.008 : 0.0115));
  g.restore();
}
