// The reference layers in the Ghost 3D view (Prompt 14): another player's swing drawn at your size
// (REFERENCE, a thin violet line) and PRO SHAPE's pose at each phase mark (a dashed violet skeleton,
// shape only). The Python service places both on your swing, in that swing file's own axes
// (GET /reference/swing/<id> and GET /pro_shape/<id>). This file checks what it sends and lines it up
// with the swing the 3D view draws. Plain TypeScript: nothing here measures anything.

import type { Vec3 } from "@/lib/ghost/types";
import { JOINT_COUNT, type LoadedSwing } from "./swing";

export class LayerDataError extends Error {
  name = "LayerDataError";
}

/** The player's "Compare me with" setting for PRO SHAPE. */
export type CompareWith = "men" | "women" | "all";
export const COMPARE_WITH: readonly CompareWith[] = ["men", "women", "all"];
export const COMPARE_WITH_WORDS: Record<CompareWith, string> = {
  men: "men's pros",
  women: "women's pros",
  all: "all pros",
};

export const PRO_SHAPE_LABEL = "PRO SHAPE · SHAPE ONLY";

/** "men's pros" for "men"; a group the page doesn't know is shown as the service named it. */
export function prosWords(group: string): string {
  return isCompareWith(group) ? COMPARE_WITH_WORDS[group] : `${group} pros`;
}

export type ReferenceLayer = {
  /** "REFERENCE · MEASURED", or "REFERENCE · MOCK" for the made-up set. */
  shownAs: string;
  mock: boolean;
  playerId: string | null;
  session: string | null;
  cleanHits: number | null;
  /** How many of your frames fall outside the phase times the reference reaches (it holds its first or last pose). */
  heldFrames: { before: number; after: number } | null;
  /** One per frame of the swing it was drawn on: clip time and 33 joints, in that swing file's axes. */
  frames: { t: number; joints: Vec3[] }[];
};

export type ProSource = {
  title: string | null;
  /** Plain https links only; anything else is dropped. */
  url: string | null;
  player: string | null;
  credit: string | null;
  channel: string | null;
};

export type ProPose = { phase: string; frame: number; joints: (Vec3 | null)[] };

export type ProShapeLayer = {
  compareMeWith: CompareWith;
  /** The pros shown: the group asked for, or "all" when too few of that group are on file. */
  group: string;
  /** Why the pros shown aren't the group asked for, else "". */
  groupNote: string;
  nSwings: number | null;
  nClips: number | null;
  note: string | null;
  /** How far to trust the template, shown with it: "hand-checked, 32 pro swings, not independently validated", or null. */
  status: string | null;
  /** One per phase mark PRO SHAPE found on your swing: the frame of your swing, and the pose in its axes. */
  poses: ProPose[];
  sources: ProSource[];
};

/** A layer as the service answered: ready, or not available for this swing and why (the service's words). */
export type LayerLoad<T> = { kind: "ready"; value: T } | { kind: "none"; reason: string };

/** A layer lined up with the view, or why it can't be. */
export type Placed<T> = { kind: "ready"; value: T } | { kind: "none"; reason: string };

/** A PRO SHAPE pose on the shared timeline (seconds from contact), in the coordinates the view draws you in. */
export type ProPoseOnView = { phase: string; tau: number; joints: (Vec3 | null)[] };

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function isFiniteNumber(value: unknown): value is number {
  return typeof value === "number" && Number.isFinite(value);
}

function text(value: unknown): string | null {
  return typeof value === "string" && value !== "" ? value : null;
}

function count(value: unknown): number | null {
  return isFiniteNumber(value) && Number.isInteger(value) && value >= 0 ? value : null;
}

function vec3(value: unknown): Vec3 | null {
  if (!Array.isArray(value) || value.length !== 3 || !value.every(isFiniteNumber)) return null;
  return [value[0], value[1], value[2]];
}

/** Checks the reference route's answer (GET /reference/swing/<id>). Throws LayerDataError. */
export function parseReference(value: unknown): ReferenceLayer {
  if (!isRecord(value)) throw new LayerDataError("expected a JSON object");
  if (value.label !== "REFERENCE") throw new LayerDataError('label must be "REFERENCE"');
  // The on-screen label follows the data: made-up reference hits are always shown as MOCK.
  const mock = value.mock === true || value.data_label === "MOCK";
  const swing = isRecord(value.swing) ? value.swing : null;
  if (!swing || !Array.isArray(swing.frames) || swing.frames.length < 2) {
    throw new LayerDataError("swing.frames must hold at least two frames");
  }
  const frames = swing.frames.map((frame: unknown, i: number) => {
    if (!isRecord(frame) || !isFiniteNumber(frame.t)) throw new LayerDataError(`swing frame ${i}: t must be a number`);
    if (!Array.isArray(frame.joints) || frame.joints.length !== JOINT_COUNT) {
      throw new LayerDataError(`swing frame ${i}: expected ${JOINT_COUNT} joints`);
    }
    const joints = frame.joints.map((joint: unknown, j: number) => {
      const p = vec3(joint);
      if (!p) throw new LayerDataError(`swing frame ${i}, joint ${j}: expected [x, y, z] as finite numbers`);
      return p;
    });
    return { t: frame.t, joints };
  });
  const held = isRecord(value.held_frames) ? value.held_frames : null;
  const before = held ? count(held.before) : null;
  const after = held ? count(held.after) : null;
  return {
    shownAs: mock ? "REFERENCE · MOCK" : "REFERENCE · MEASURED",
    mock,
    playerId: text(value.player_id),
    session: text(value.session),
    cleanHits: count(value.clean_hits),
    heldFrames: before !== null && after !== null ? { before, after } : null,
    frames,
  };
}

function isCompareWith(value: unknown): value is CompareWith {
  return value === "men" || value === "women" || value === "all";
}

/** Checks the PRO SHAPE route's answer (GET /pro_shape/<id>?group=...). Throws LayerDataError. */
export function parseProShape(value: unknown): ProShapeLayer {
  if (!isRecord(value)) throw new LayerDataError("expected a JSON object");
  if (value.label !== PRO_SHAPE_LABEL) throw new LayerDataError(`label must be "${PRO_SHAPE_LABEL}"`);
  if (!isCompareWith(value.compare_me_with)) throw new LayerDataError("compare_me_with must be men, women or all");
  if (!Array.isArray(value.poses)) throw new LayerDataError("poses must be a list");
  const poses = value.poses.map((pose: unknown, i: number): ProPose => {
    if (!isRecord(pose) || typeof pose.phase !== "string") throw new LayerDataError(`poses[${i}]: phase must be text`);
    const frame = count(pose.frame);
    if (frame === null) throw new LayerDataError(`poses[${i}]: frame must be a whole number`);
    if (!Array.isArray(pose.joints) || pose.joints.length !== JOINT_COUNT) {
      throw new LayerDataError(`poses[${i}]: expected ${JOINT_COUNT} joints`);
    }
    // A joint the pros' template never saw is null, and left out of the drawing.
    const joints = pose.joints.map((joint: unknown, j: number) => {
      if (joint === null) return null;
      const p = vec3(joint);
      if (!p) throw new LayerDataError(`poses[${i}], joint ${j}: expected [x, y, z] or null`);
      return p;
    });
    return { phase: pose.phase, frame, joints };
  });
  const sources = (Array.isArray(value.sources) ? value.sources : []).filter(isRecord).map(
    (s): ProSource => {
      const url = text(s.url);
      return {
        title: text(s.title) ?? text(s.id),
        url: url !== null && url.startsWith("https://") ? url : null,
        player: text(s.player),
        credit: text(s.credit),
        channel: text(s.channel),
      };
    },
  );
  return {
    compareMeWith: value.compare_me_with,
    group: text(value.group) ?? "all",
    groupNote: text(value.group_note) ?? "",
    nSwings: count(value.n_swings),
    nClips: count(value.n_clips),
    note: text(value.note),
    status: text(value.status),
    poses,
    sources,
  };
}

// ---- lining the layers up with the view -------------------------------------------------------------

/** A point map that is a half-turn (or none) and a shift: p -> p * flip + shift. */
export type PointMap = { flip: Vec3; shift: Vec3 };

const IDENTITY: PointMap = { flip: [1, 1, 1], shift: [0, 0, 0] };
/** What loadSwing does to a y-down file (raw MediaPipe): a half-turn about x. */
const Y_DOWN: PointMap = { flip: [1, -1, -1], shift: [0, 0, 0] };
/** The half-turns about x, y and z, and none: physics' court_axes is one of them. */
const FLIPS: readonly Vec3[] = [
  [1, 1, 1],
  [-1, 1, -1],
  [1, -1, -1],
  [-1, -1, 1],
];
/** Physics rounds court coordinates to a millimetre; a centimetre of slack still rules out a different swing. */
const FIT_TOLERANCE_M = 0.01;
const FIT_JOINTS = [11, 12, 15, 16, 23, 24, 27, 28]; // shoulders, wrists, hips, ankles
const FIT_FRAMES = 24;

export function mapPoint(p: Vec3, map: PointMap): Vec3 {
  return [p[0] * map.flip[0] + map.shift[0], p[1] * map.flip[1] + map.shift[1], p[2] * map.flip[2] + map.shift[2]];
}

/** `first`, then `then`. */
function compose(first: PointMap, then: PointMap): PointMap {
  return {
    flip: [first.flip[0] * then.flip[0], first.flip[1] * then.flip[1], first.flip[2] * then.flip[2]],
    shift: mapPoint(first.shift, then),
  };
}

function median(values: number[]): number {
  const sorted = [...values].sort((a, b) => a - b);
  const mid = sorted.length >> 1;
  return sorted.length % 2 === 1 ? sorted[mid] : (sorted[mid - 1] + sorted[mid]) / 2;
}

/**
 * The half-turn and shift that carry every joint of `from` onto `to`, frame by frame, or null when none
 * does to within a centimetre. Physics returns the swing in court coordinates as exactly such a map of
 * the file (court_axes, then one shift for the whole swing), so this finds it, and refuses anything else.
 */
export function fitMap(from: LoadedSwing, to: LoadedSwing): PointMap | null {
  const a = from.swing.frames;
  const b = to.swing.frames;
  if (a.length !== b.length || a.length === 0) return null;
  const step = Math.max(1, Math.floor(a.length / FIT_FRAMES));
  const frames: number[] = [];
  for (let i = 0; i < a.length; i += step) frames.push(i);
  for (const flip of FLIPS) {
    const shift: Vec3 = [0, 0, 0];
    for (let k = 0; k < 3; k++) {
      shift[k] = median(frames.flatMap((i) => FIT_JOINTS.map((j) => b[i].joints[j][k] - a[i].joints[j][k] * flip[k])));
    }
    const map = { flip, shift };
    const fits = frames.every((i) =>
      FIT_JOINTS.every((j) => {
        const p = mapPoint(a[i].joints[j], map);
        const q = b[i].joints[j];
        return Math.hypot(p[0] - q[0], p[1] - q[1], p[2] - q[2]) <= FIT_TOLERANCE_M;
      }),
    );
    if (fits) return map;
  }
  return null;
}

/**
 * From the swing file's own axes (what both layers arrive in) to the coordinates `you` is drawn in.
 * `raw` is the swing file as loaded (loadSwing turns a y-down file y-up); `you` is the swing on screen:
 * `raw` itself, or physics' copy of it in court coordinates.
 */
export function fileToView(raw: LoadedSwing, you: LoadedSwing): PointMap | null {
  const toRaw = raw.flippedFromYDown ? Y_DOWN : IDENTITY;
  if (you === raw) return toRaw;
  const fit = fitMap(raw, you);
  return fit ? compose(toRaw, fit) : null;
}

const NOTHING_GUESSED = { frames: [], recorded: [], swingList: null, fields: [] } satisfies LoadedSwing["guessed"];
const NOT_THIS_SWING = "it was made from a different copy of this swing (its frames don't match), so it isn't drawn";
const CANT_LINE_UP = "it can't be lined up with this view of the swing, so it isn't drawn";

/**
 * The reference as a swing the view can play: your frames' times and contact, so it plays in step with
 * you, and its joints in the coordinates you are drawn in. It has no racket and nothing marked guessed.
 */
export function placeReference(layer: ReferenceLayer, raw: LoadedSwing, you: LoadedSwing): Placed<LoadedSwing> {
  const rawFrames = raw.swing.frames;
  const frames = you.swing.frames;
  if (layer.frames.length !== rawFrames.length || frames.length !== rawFrames.length) {
    return { kind: "none", reason: NOT_THIS_SWING };
  }
  if (layer.frames.some((f, i) => Math.abs(f.t - rawFrames[i].t) > 1e-3)) return { kind: "none", reason: NOT_THIS_SWING };
  const map = fileToView(raw, you);
  if (!map) return { kind: "none", reason: CANT_LINE_UP };
  return {
    kind: "ready",
    value: {
      ...you,
      swing: {
        ...you.swing,
        frames: frames.map((f, i) => ({
          t: f.t,
          joints: layer.frames[i].joints.map((p) => mapPoint(p, map)),
          racketTip: null,
          racketThroat: null,
        })),
      },
      guessed: NOTHING_GUESSED,
    },
  };
}

/** PRO SHAPE's poses on the view's timeline, in the coordinates you are drawn in, in time order. */
export function placeProShape(layer: ProShapeLayer, raw: LoadedSwing, you: LoadedSwing): Placed<ProPoseOnView[]> {
  const frames = you.swing.frames;
  if (frames.length !== raw.swing.frames.length || layer.poses.some((p) => p.frame >= frames.length)) {
    return { kind: "none", reason: NOT_THIS_SWING };
  }
  const map = fileToView(raw, you);
  if (!map) return { kind: "none", reason: CANT_LINE_UP };
  if (layer.poses.length === 0) return { kind: "none", reason: "PRO SHAPE found no phase marks on this swing" };
  const poses = layer.poses.map((p) => ({
    phase: p.phase,
    tau: frames[p.frame].t - you.contactT,
    joints: p.joints.map((j) => (j ? mapPoint(j, map) : null)),
  }));
  return { kind: "ready", value: poses.sort((x, y) => x.tau - y.tau) };
}

/**
 * The pro pose drawn at timeline time tau: the phase mark nearest in time. PRO SHAPE has poses at its
 * marks only, so between them the view holds the nearest one rather than making up the motion.
 */
export function proPoseAt(poses: readonly ProPoseOnView[], tau: number): ProPoseOnView | null {
  let best: ProPoseOnView | null = null;
  for (const pose of poses) {
    if (best === null || Math.abs(pose.tau - tau) < Math.abs(best.tau - tau)) best = pose;
  }
  return best;
}
