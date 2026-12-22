// The made-up player's lesson, so a coach can see a whole report before they have filmed anyone. Both bodies are
// aryan's, read by the body check from two real forehands in one video (11 December 2026): only the points that are
// drawn are here. Which came first, every number and the words are made up, and every page they're on says MOCK.

import type { Body } from "../swing/body";
import type { MetricId, Summary } from "../swing/measure";
import type { Lesson, Plan, Side } from "./plan";
import { pickerAt, type Sources } from "./report";
import { SAMPLE_RESULT } from "./sample";

/** The point numbers the body check draws, then where each was, hips at the middle and one torso to a unit. */
const POINTS = [0, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28];
const AT: Record<Side, [number, number][]> = {
  before: [[0.39, -1.13], [0.02, -1.07], [0.15, -0.92], [0.04, -0.66], [0.41, -0.35], [0.51, -0.38], [0.83, -0.04], [0.02, -0.02], [-0.02, 0.02], [0.35, 0.72], [-0.17, 0.77], [0.19, 1.54], [-0.88, 1.43]],
  after: [[0.47, -1.07], [0.1, -1.13], [0.24, -0.84], [0.01, -0.69], [0.43, -0.26], [0.32, -0.29], [0.81, 0.16], [-0.08, -0.03], [0.08, 0.03], [-0.24, 0.87], [0.64, 0.58], [-1.15, 1.24], [0.51, 1.46]],
};
const VALUES: Record<Side, [MetricId, number[]][]> = {
  before: [["knee", [35, 33, 31, 38, 36, 34, 32, 37, 35, 34]], ["bodyLean", [6, 5, 7, 6, 4, 6, 5, 7, 6, 5]], ["ready", [620, 700, 580, 660, 640, 720, 600, 680, 650, 630]]],
  after: [["knee", [58, 54, 60, 57, 55, 61, 56, 59, 57, 58]], ["bodyLean", [10, 8, 9, 11, 9, 10, 8, 9, 10, 9]], ["ready", [650, 690, 610, 700, 640, 660, 680, 630, 670, 620]]],
};

function summaryOf([id, values]: [MetricId, number[]]): Summary {
  const s = [...values].sort((a, b) => a - b);
  return { id, read: s.length, of: s.length, middle: (s[4] + s[5]) / 2, spread: (s[7] - s[2]) / 2, why: null, values };
}
function bodyOf(side: Side): Body {
  const points = Array.from({ length: 33 }, () => ({ x: 0, y: 0, v: 0 }));
  POINTS.forEach((n, i) => (points[n] = { x: AT[side][i][0], y: AT[side][i][1], v: 1 }));
  const swings = VALUES[side][0][1].map((_, t) => ({ t, forward: 1 as const, values: Object.fromEntries(VALUES[side].map(([id, v]) => [id, v[t]])), why: {} }));
  return { made: 0, hand: "right", aspect: 1, fps: 60, byHand: false, swings, summary: VALUES[side].map(summaryOf), refused: [], view: { turn: 0, arm: "near" }, shown: { t: 0, points, forward: 1 } };
}

/** The swings of the made-up player whose number moved. The others haven't been filmed. */
export const sampleSwings = (p: Plan): Sources["swings"] =>
  p.sample && p.id === SAMPLE_RESULT ? { before: { body: bodyOf("before"), frame: null }, after: { body: bodyOf("after"), frame: null } } : { before: null, after: null };

export const sampleLesson = (p: Plan, at: number): Lesson | null =>
  p.sample && p.id === SAMPLE_RESULT
    ? { at, note: "Went well: You're getting down to the ball now instead of reaching for it, and you kept it up when you were tired.\nWatch for: Standing up again when the ball comes off the back wall.\nNext time we'll: Take it into a rally.", next: "Drop-feed ten, then ten off the back wall. Front knee bent before you swing, every ball.", when: pickerAt(at, 14, 18) }
    : null;
