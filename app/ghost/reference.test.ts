// The reference layers lined up with the 3D view (reference.ts). Synthetic swings only. Run from the repo root:
//   JITI_JSX=1 JITI_ALIAS="{\"@/\":\"$PWD/\"}" node --import jiti/register --test app/ghost/reference.test.ts

import assert from "node:assert/strict";
import { test } from "node:test";
import type { Vec3 } from "@/lib/ghost/types";
import {
  fileToView,
  fitMap,
  LayerDataError,
  mapPoint,
  parseProShape,
  parseReference,
  placeProShape,
  placeReference,
  proPoseAt,
  prosWords,
  type ProShapeLayer,
  type ReferenceLayer,
} from "./reference";
import { loadSwing } from "./swing";

const FPS = 120;
const N = 60;
const CONTACT = 30;

/** A person standing y up, the racket arm sweeping round: enough shape for loadSwing and the fit. */
function person(t: number, lean = 0): Vec3[] {
  const j: Vec3[] = Array.from({ length: 33 }, () => [0, 0.9, 0] as Vec3);
  for (let k = 0; k <= 10; k++) j[k] = [0.01 * k + lean, 1.6 + 0.004 * k, 0.05];
  j[11] = [-0.2 + lean, 1.4, 0];
  j[12] = [0.2 + lean, 1.4, 0];
  j[13] = [-0.3, 1.15, 0.05];
  j[14] = [0.35, 1.15, 0.1];
  j[15] = [-0.3, 0.9, 0.1];
  j[16] = [0.4 + 0.3 * Math.cos(6 * t), 0.95 + 0.2 * Math.sin(6 * t), 0.3 * Math.sin(6 * t)];
  for (const [a, b] of [[17, 15], [19, 15], [21, 15], [18, 16], [20, 16], [22, 16]]) j[a] = [j[b][0] + 0.03, j[b][1], j[b][2]];
  j[23] = [-0.12, 0.95, 0.01 * t];
  j[24] = [0.12, 0.95, -0.01 * t];
  j[25] = [-0.14, 0.5, 0.05];
  j[26] = [0.14, 0.5, 0.05];
  j[27] = [-0.15, 0.08, 0];
  j[28] = [0.15, 0.08, 0];
  j[29] = [-0.15, 0.03, -0.05];
  j[30] = [0.15, 0.03, -0.05];
  j[31] = [-0.15, 0.02, 0.12];
  j[32] = [0.15, 0.02, 0.12];
  return j;
}

type Frames = { t: number; joints: Vec3[] }[];

function framesOf(make: (t: number) => Vec3[]): Frames {
  return Array.from({ length: N }, (_, i) => ({ t: i / FPS, joints: make(i / FPS) }));
}

function swingJson(frames: Frames) {
  return { id: "hit-0007", fps: FPS, contactFrame: CONTACT, frames };
}

const times = (f: Vec3) => (p: Vec3): Vec3 => [p[0] * f[0], p[1] * f[1], p[2] * f[2]];
const plus = (s: Vec3) => (p: Vec3): Vec3 => [p[0] + s[0], p[1] + s[1], p[2] + s[2]];
const each = (frames: Frames, f: (p: Vec3) => Vec3): Frames => frames.map((fr) => ({ t: fr.t, joints: fr.joints.map(f) }));

/** What physics does (court_axes, then one shift): y-up files turn about y, y-down files about x. */
function onCourt(file: Frames, yUp: boolean, shift: Vec3): Frames {
  return each(each(file, times(yUp ? [-1, 1, -1] : [1, -1, -1])), plus(shift));
}

function close(a: Vec3, b: Vec3, tol = 1e-9) {
  assert.ok(Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]) <= tol, `${JSON.stringify(a)} != ${JSON.stringify(b)}`);
}

function referenceAnswer(frames: Frames, extra: Record<string, unknown> = {}) {
  return {
    label: "REFERENCE",
    data_label: "MEASURED",
    mock: false,
    shown_as: "REFERENCE · MEASURED",
    player_id: "ref1",
    session: "2026-12-05-data1",
    clean_hits: 21,
    held_frames: { before: 3, after: 0, why: "..." },
    swing: { id: "reference-hit-0007", fps: FPS, contactFrame: CONTACT, frames },
    ...extra,
  };
}

const SHIFT: Vec3 = [3.1, -0.02, 6.4];
const yUpFile = framesOf((t) => person(t));
const refFile = framesOf((t) => person(t, 0.05)); // the reference leans a little: a different pose, same frames

// ---- what the service sends --------------------------------------------------------------------

test("a reference answer is read, and made-up hits are always shown as MOCK", () => {
  const layer = parseReference(referenceAnswer(refFile));
  assert.equal(layer.shownAs, "REFERENCE · MEASURED");
  assert.equal(layer.playerId, "ref1");
  assert.deepEqual(layer.heldFrames, { before: 3, after: 0 });
  assert.equal(layer.frames.length, N);
  const mock = parseReference(referenceAnswer(refFile, { data_label: "MOCK", mock: true, shown_as: "REFERENCE · MEASURED" }));
  assert.equal(mock.shownAs, "REFERENCE · MOCK");
  assert.equal(mock.mock, true);
});

test("a reference answer that isn't labelled REFERENCE, or has a broken joint, is refused", () => {
  assert.throws(() => parseReference(referenceAnswer(refFile, { label: "GHOST" })), LayerDataError);
  const broken = refFile.map((f) => ({ ...f, joints: [...f.joints] as unknown[] }));
  broken[4].joints[16] = [0, null, 0];
  assert.throws(() => parseReference(referenceAnswer(broken as Frames)), /frame 4, joint 16/);
});

function proAnswer(extra: Record<string, unknown> = {}) {
  const joints = person(0.2).map((p, i) => (i === 0 ? null : p));
  return {
    label: "PRO SHAPE · SHAPE ONLY",
    swing: "hit-0007",
    compare_me_with: "women",
    group: "all",
    group_note: "Only 3 women's pro swings are on file (need 6), so this compares with all 24 pro swings.",
    n_swings: 24,
    n_clips: 12,
    note: "Shape only: no speed, timing or ball flight.",
    made_from: "pro template",
    poses: [
      { phase: "finish", t: 0.45, frame: 54, joints },
      { phase: "top", t: 0.1, frame: 12, joints },
      { phase: "contact", t: 0.25, frame: CONTACT, joints },
    ],
    sources: [
      { id: "c1", url: "https://example.com/a", title: "Final", player: "P", credit: "C" },
      { id: "c2", url: "javascript:alert(1)", title: "Bad link" },
    ],
    ...extra,
  };
}

test("a PRO SHAPE answer keeps a joint the pros never showed as missing, and only https links", () => {
  const layer = parseProShape(proAnswer());
  assert.equal(layer.compareMeWith, "women");
  assert.equal(layer.group, "all");
  assert.match(layer.groupNote, /need 6/);
  assert.equal(layer.poses[0].joints[0], null);
  assert.deepEqual(layer.sources.map((s) => s.url), ["https://example.com/a", null]);
  assert.equal(prosWords(layer.group), "all pros");
  assert.equal(layer.status, null); // a template nobody hand-checked carries no status
  const checked = "hand-checked, 32 pro swings, not independently validated";
  assert.equal(parseProShape(proAnswer({ status: checked })).status, checked);
  assert.throws(() => parseProShape(proAnswer({ compare_me_with: "juniors" })), LayerDataError);
  assert.throws(() => parseProShape(proAnswer({ label: "PRO SHAPE" })), LayerDataError);
});

// ---- lining up with the view -------------------------------------------------------------------------

test("the fit finds physics' turn and shift from the file to the court, for a y-up file", () => {
  const raw = loadSwing(swingJson(yUpFile));
  const court = loadSwing(swingJson(onCourt(yUpFile, true, SHIFT)));
  const map = fitMap(raw, court);
  assert.ok(map);
  assert.deepEqual(map.flip, [-1, 1, -1]);
  close(map.shift, SHIFT, 1e-9);
});

test("a y-down file (raw MediaPipe) is turned y-up first, then fitted, so file points land on the court", () => {
  const yDownFile = each(yUpFile, times([1, -1, -1]));
  const raw = loadSwing(swingJson(yDownFile));
  assert.equal(raw.flippedFromYDown, true);
  const court = loadSwing(swingJson(onCourt(yDownFile, false, SHIFT)));
  const map = fileToView(raw, court);
  assert.ok(map);
  const p: Vec3 = [0.3, -1.2, 0.4]; // a point in the file's own (y-down) axes
  close(mapPoint(p, map), [0.3 + SHIFT[0], 1.2 + SHIFT[1], -0.4 + SHIFT[2]], 1e-9);
  // Shown before physics answers (the raw swing itself): only the y-down turn.
  const before = fileToView(raw, raw);
  assert.ok(before);
  close(mapPoint(p, before), [0.3, 1.2, -0.4]);
});

test("a different swing, or a mirror image, doesn't fit", () => {
  const raw = loadSwing(swingJson(yUpFile));
  const other = loadSwing(swingJson(onCourt(framesOf((t) => person(t + 0.3)), true, SHIFT)));
  assert.equal(fitMap(raw, other), null);
  const mirrored = loadSwing(swingJson(each(each(yUpFile, times([-1, 1, 1])), plus(SHIFT))));
  assert.equal(fitMap(raw, mirrored), null); // a mirror isn't a turn: no half-turn and shift give it
  const shorter = loadSwing(swingJson(onCourt(yUpFile.slice(0, N - 1), true, SHIFT)));
  assert.equal(fitMap(raw, shorter), null);
});

test("the reference plays in step with you, in the coordinates you are drawn in", () => {
  const raw = loadSwing(swingJson(yUpFile));
  const court = loadSwing(swingJson(onCourt(yUpFile, true, SHIFT)));
  const layer: ReferenceLayer = parseReference(referenceAnswer(refFile));
  const placed = placeReference(layer, raw, court);
  assert.equal(placed.kind, "ready");
  if (placed.kind !== "ready") return;
  const drawn = placed.value;
  assert.equal(drawn.contactT, court.contactT);
  assert.equal(drawn.contactFrame, court.contactFrame);
  assert.deepEqual(drawn.swing.frames.map((f) => f.t), court.swing.frames.map((f) => f.t));
  const expected = onCourt(refFile, true, SHIFT);
  for (const i of [0, CONTACT, N - 1]) {
    for (const j of [0, 11, 16, 28]) close(drawn.swing.frames[i].joints[j], expected[i].joints[j], 1e-9);
  }
  assert.equal(drawn.swing.frames[0].racketTip, null);
  assert.deepEqual(drawn.guessed.frames, []);
});

test("a reference made from another copy of the swing isn't drawn, and says why", () => {
  const raw = loadSwing(swingJson(yUpFile));
  const layer = parseReference(referenceAnswer(refFile.slice(0, N - 5)));
  const placed = placeReference(layer, raw, raw);
  assert.equal(placed.kind, "none");
  assert.match(placed.kind === "none" ? placed.reason : "", /different copy of this swing/);
  const late = parseReference(referenceAnswer(refFile.map((f) => ({ ...f, t: f.t + 0.5 }))));
  assert.equal(placeReference(late, raw, raw).kind, "none");
  const other = loadSwing(swingJson(onCourt(framesOf((t) => person(t + 0.3)), true, SHIFT)));
  const unfit = placeReference(parseReference(referenceAnswer(refFile)), raw, other);
  assert.match(unfit.kind === "none" ? unfit.reason : "", /can't be lined up/);
});

test("PRO SHAPE's poses sit at their phase marks on the timeline, and the view holds the nearest one", () => {
  const raw = loadSwing(swingJson(yUpFile));
  const court = loadSwing(swingJson(onCourt(yUpFile, true, SHIFT)));
  const layer: ProShapeLayer = parseProShape(proAnswer());
  const placed = placeProShape(layer, raw, court);
  assert.equal(placed.kind, "ready");
  if (placed.kind !== "ready") return;
  const poses = placed.value;
  assert.deepEqual(poses.map((p) => p.phase), ["top", "contact", "finish"]); // in time order
  close([poses[1].tau, 0, 0], [0, 0, 0], 1e-9); // contact is at 0 on the shared timeline
  close([poses[0].tau, 0, 0], [(12 - CONTACT) / FPS, 0, 0], 1e-9);
  assert.equal(poses[0].joints[0], null); // still left out, not drawn at zero
  close(poses[0].joints[16] as Vec3, onCourt([{ t: 0, joints: person(0.2) }], true, SHIFT)[0].joints[16], 1e-9);
  assert.equal(proPoseAt(poses, -1)?.phase, "top");
  assert.equal(proPoseAt(poses, 0.04)?.phase, "contact");
  assert.equal(proPoseAt(poses, 10)?.phase, "finish");
  assert.equal(proPoseAt([], 0), null);
});

test("a PRO SHAPE pose on a frame this swing doesn't have isn't drawn", () => {
  const raw = loadSwing(swingJson(yUpFile));
  const layer = parseProShape(proAnswer({ poses: [{ phase: "top", t: 1, frame: N + 3, joints: person(0) }] }));
  assert.equal(placeProShape(layer, raw, raw).kind, "none");
  assert.equal(placeProShape(parseProShape(proAnswer({ poses: [] })), raw, raw).kind, "none");
});
