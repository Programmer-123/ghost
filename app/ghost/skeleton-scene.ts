// three.js scene for /ghost: a squash court in court coordinates, two skeletons and the two
// PREDICTED ball paths. Court coordinates (metres): x across 0..6.40, y up, z back from the
// front wall 0..9.75. Ball paths arrive in these coordinates already (services/physics/ball.py).
// Imperative on purpose: the React component owns playback and calls setPoses() every frame.
//
// The look is motion capture drawn in light (the "Afterimage" look, components/ghost/ghost.css):
// fine lines of one weight near or far, small hollow markers at the joints, the hitting wrist's
// path as a trajectory with a few strobe poses of the arm behind it. Display only: every point is
// a joint from the swing file, drawn where it is.

import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { LineMaterial } from "three/addons/lines/LineMaterial.js";
import { LineSegments2 } from "three/addons/lines/LineSegments2.js";
import { LineSegmentsGeometry } from "three/addons/lines/LineSegmentsGeometry.js";
import { CSS2DObject, CSS2DRenderer } from "three/addons/renderers/CSS2DRenderer.js";
import type { Vec3 } from "@/lib/ghost/types";
import { GHOST_COLOUR, REFERENCE_COLOUR, YOU_COLOUR } from "./colours";
import { BONES, HEAD, JOINT_DOTS, NECK, POINT_COUNT, sourceJoints } from "./skeleton-shape";
import type { Hand, SkeletonPose, SwingCoordinates } from "./swing";
import type { FigureMotion } from "./swing-motion";

/** Standard squash court (World Squash singles), metres. */
export const COURT = {
  width: 6.4,
  length: 9.75,
  shortLine: 5.44, // from the front wall
  serviceBox: 1.6,
  frontWallOut: 4.57,
  backWallOut: 2.13,
  serviceLine: 1.78,
  tin: 0.48,
} as const;

/**
 * Pipeline skeletons are hip-centred, y up, and face +z. Our front wall is at z = 0, so both
 * figures turn 180° about y to face it: [x, y, z] -> [-x, y, -z]. It's a turn, not a mirror,
 * so a right-hander's hitting hand stays on their right (+x, towards the right wall). Swings
 * that physics already returns in court coordinates aren't turned (see placeFigures).
 */
export const FACING_Y = Math.PI;

/** Where a hip-centred point lands after the facing turn (what group.rotation.y = FACING_Y does). */
export function turned(p: Vec3): Vec3 {
  return [-p[0], p[1], -p[2]];
}

/**
 * Hip-centred joints have no court position, so where that player stands is for display only:
 * at the T, or (with ball paths) where the hitting hand meets the ball. Court-coordinate swings
 * stand where physics put them.
 */
const T_SPOT = { x: COURT.width / 2, z: COURT.shortLine } as const;
// Metres along x, towards the middle of the court: the ghost stays at the player's spot, just apart.
const SIDE_BY_SIDE_OFFSET = 0.4;

// Line weights in CSS pixels. Lines keep their weight at any distance, so the figure reads as a
// drawing in the player view and in the court view alike.
const YOU_LINE = 1.7;
/** The ghost is drawn under the player and a little wider, so where the two coincide it shows as a cyan edge. */
const GHOST_LINE = 2.7;
/** The ghost's share of full light: translucent beside the player. */
const GHOST_LEVEL = 0.62;
const TRAIL_LINE = 1.5;
const ECHO_LINE = 1;
const LAYER_LINE = 1.3;
const COURT_LINE = 1;
const PATH_LINE = 1.6;
const GHOST_PATH_LINE = 2.7;
/** Joint markers, CSS pixels across. */
const MARKER_PX = 8;
const BOUNCE_PX = 9;
/** The head: a small oval, metres, drawn in HEAD_STEPS straight pieces. */
const HEAD_HALF_WIDTH = 0.062;
const HEAD_HALF_HEIGHT = 0.084;
/** The head is drawn a little finer than the bones, so it never reads as a cartoon head. */
const HEAD_FINER = 0.8;
const HEAD_STEPS = 24;

// Guessed joints (the camera couldn't see them) and every bone touching one are drawn faded and
// dashed, frame by frame, so a guess never looks like a measurement.
const FADED = 0.35; // times the figure's own light
const DASH = { size: 0.035, gap: 0.03 } as const; // metres of line per dash and per gap

// The reference layers (violet) are finer than the player: solid for REFERENCE, dashed for PRO SHAPE,
// with longer dashes than a guessed bone's so the two never read alike.
const LAYER_DASH = { size: 0.055, gap: 0.035 } as const;

/** How faint the hitting wrist's path is ahead of the replay, as a share of the figure's light. */
const TRAIL_AHEAD = 0.3;
/** The newest strobe pose's share of the figure's light; older ones fade to nothing. */
const ECHO_NEWEST = 0.5;

const BALL_RADIUS = 0.03; // a squash ball is 40 mm across; drawn a little bigger to be seen

// What draws over what (nothing here tests depth, so order is all there is): the court, the ball
// paths, the wrist paths and strobes, the ghost, the player, then the reference layers.
const ORDER = { court: 0, path: 2, trail: 3, echo: 4, ghost: 5, you: 7, layer: 10 } as const;

const pointA = new THREE.Vector3();
const pointB = new THREE.Vector3();
const headUp = new THREE.Vector3();
const headSide = new THREE.Vector3();
const headView = new THREE.Vector3();
const shadeColour = new THREE.Color();

type Rgb = { r: number; g: number; b: number };

/**
 * A colour at a share of its light. The stage is black, so dimmer reads as more see-through, and
 * dim lines that overlap stay even where see-through ones would add up into beads at every joint.
 */
function tone(colour: string, level: number): THREE.Color {
  const c = new THREE.Color(colour);
  const { r, g, b } = c.getRGB({ r: 0, g: 0, b: 0 }, THREE.SRGBColorSpace);
  return c.setRGB(r * level, g * level, b * level, THREE.SRGBColorSpace);
}

type Dash = { size: number; gap: number };
type Stroke = {
  colour: string;
  /** Weight in CSS pixels. */
  width: number;
  /** Share of the colour's full light, 1 when left out. */
  level?: number;
  dash?: Dash;
  /** Each segment sets its own share of the light (add()'s `shade`). */
  shaded?: boolean;
  order: number;
};

/** A set of straight line segments of one pixel weight, rewritten in place. */
class Segments {
  readonly object: LineSegments2;
  private readonly geometry = new LineSegmentsGeometry();
  private readonly positions: Float32Array;
  private readonly distances: Float32Array | null;
  private readonly shades: Float32Array | null;
  /** The stroke's colour at its level, as sRGB components. */
  private readonly light: Rgb;
  private count = 0;

  constructor(
    private readonly capacity: number,
    stroke: Stroke,
  ) {
    const colour = tone(stroke.colour, stroke.level ?? 1);
    this.light = colour.getRGB({ r: 0, g: 0, b: 0 }, THREE.SRGBColorSpace);
    this.positions = new Float32Array(capacity * 6);
    this.geometry.setPositions(this.positions);
    this.buffer("instanceStart").setUsage(THREE.DynamicDrawUsage);
    this.distances = stroke.dash ? new Float32Array(capacity * 2) : null;
    if (this.distances) {
      const buffer = new THREE.InstancedInterleavedBuffer(this.distances, 2, 1).setUsage(THREE.DynamicDrawUsage);
      this.geometry.setAttribute("instanceDistanceStart", new THREE.InterleavedBufferAttribute(buffer, 1, 0));
      this.geometry.setAttribute("instanceDistanceEnd", new THREE.InterleavedBufferAttribute(buffer, 1, 1));
    }
    this.shades = stroke.shaded ? new Float32Array(capacity * 6) : null;
    if (this.shades) {
      this.geometry.setColors(this.shades);
      this.buffer("instanceColorStart").setUsage(THREE.DynamicDrawUsage);
    }
    const material = new LineMaterial({
      color: stroke.shaded ? 0xffffff : colour.getHex(),
      linewidth: stroke.width,
      vertexColors: stroke.shaded === true,
      dashed: stroke.dash !== undefined,
      dashSize: stroke.dash?.size ?? 1,
      gapSize: stroke.dash?.gap ?? 0,
      // Opaque light, but sorted with the markers' pictures so `order` alone decides what is on top.
      transparent: true,
      depthTest: false,
      depthWrite: false,
    });
    this.object = new LineSegments2(this.geometry, material);
    this.object.frustumCulled = false; // segments move every frame; skip stale bounds
    this.object.renderOrder = stroke.order;
    this.geometry.instanceCount = 0;
  }

  private buffer(attribute: string): THREE.InterleavedBuffer {
    return (this.geometry.getAttribute(attribute) as THREE.InterleavedBufferAttribute).data;
  }

  begin() {
    this.count = 0;
  }

  /**
   * One segment. `shade` is its share of the stroke's light (shaded strokes only). `from` is how
   * far along a dashed line it starts, in metres: 0 starts a dash at `a`, so a bone's dashes
   * don't crawl as it moves. Returns how far along the line `b` is.
   */
  add(a: THREE.Vector3, b: THREE.Vector3, shade = 1, from = 0): number {
    const to = from + a.distanceTo(b);
    if (this.count >= this.capacity) return to;
    const i = this.count * 6;
    a.toArray(this.positions, i);
    b.toArray(this.positions, i + 3);
    if (this.distances) {
      this.distances[this.count * 2] = from;
      this.distances[this.count * 2 + 1] = to;
    }
    if (this.shades) {
      shadeColour.setRGB(this.light.r * shade, this.light.g * shade, this.light.b * shade, THREE.SRGBColorSpace);
      shadeColour.toArray(this.shades, i);
      shadeColour.toArray(this.shades, i + 3);
    }
    this.count++;
    return to;
  }

  /** Draws the segments added since begin(), or only the first `drawn` of them. */
  end(drawn = this.count) {
    this.buffer("instanceStart").needsUpdate = true;
    if (this.distances) this.buffer("instanceDistanceStart").needsUpdate = true;
    if (this.shades) this.buffer("instanceColorStart").needsUpdate = true;
    this.show(drawn);
  }

  /** How many of the segments to draw, without rewriting them. */
  show(drawn: number) {
    this.geometry.instanceCount = Math.max(0, Math.min(drawn, this.count));
  }
}

/** A hollow marker, drawn once and tinted per figure: a ring with a black centre, so line ends stop cleanly inside it. */
function markerPicture(): THREE.CanvasTexture {
  const canvas = document.createElement("canvas");
  canvas.width = 64;
  canvas.height = 64;
  const g = canvas.getContext("2d");
  if (g) {
    g.fillStyle = "#000";
    g.beginPath();
    g.arc(32, 32, 25, 0, Math.PI * 2);
    g.fill();
    g.strokeStyle = "#fff";
    g.lineWidth = 9;
    g.beginPath();
    g.arc(32, 32, 21, 0, Math.PI * 2);
    g.stroke();
  }
  const texture = new THREE.CanvasTexture(canvas);
  texture.colorSpace = THREE.SRGBColorSpace;
  return texture;
}

/** Markers of one pixel size at up to `capacity` points, rewritten in place. */
class Markers {
  readonly object: THREE.Points;
  private readonly positions: Float32Array;
  private count = 0;

  constructor(capacity: number, style: { colour: string; level: number; size: number; picture: THREE.Texture; order: number }) {
    this.positions = new Float32Array(capacity * 3);
    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute("position", new THREE.BufferAttribute(this.positions, 3).setUsage(THREE.DynamicDrawUsage));
    geometry.setDrawRange(0, 0);
    this.object = new THREE.Points(
      geometry,
      new THREE.PointsMaterial({
        color: tone(style.colour, style.level),
        size: style.size,
        sizeAttenuation: false,
        map: style.picture,
        transparent: true,
        depthTest: false,
        depthWrite: false,
      }),
    );
    this.object.frustumCulled = false;
    this.object.renderOrder = style.order;
  }

  begin() {
    this.count = 0;
  }

  add(p: THREE.Vector3) {
    p.toArray(this.positions, this.count * 3);
    this.count++;
  }

  end() {
    this.object.geometry.getAttribute("position").needsUpdate = true;
    this.object.geometry.setDrawRange(0, this.count);
  }
}

/** Frees the GPU memory of everything under `root` and removes its HTML tags. Shared pictures are freed by their owner. */
function disposeTree(root: THREE.Object3D) {
  root.traverse((object) => {
    // A tag only removes its own element when it is removed directly, not via a parent group.
    if (object instanceof CSS2DObject) object.element.remove();
    if (object instanceof THREE.Mesh || object instanceof THREE.Points) {
      object.geometry.dispose();
      const materials: THREE.Material[] = Array.isArray(object.material) ? object.material : [object.material];
      materials.forEach((m) => m.dispose());
    }
  });
}

/** The bones a strobe pose draws: the shoulder line and the hitting arm down to the hand. */
const ECHO_BONES: Record<Hand, ReadonlyArray<readonly [number, number]>> = {
  R: [[11, 12], [12, 14], [14, 16], [16, 20]],
  L: [[12, 11], [11, 13], [13, 15], [15, 19]],
};
const MAX_ECHOES = 10;

type FigureStyle = {
  colour: string;
  /** Line weight in CSS pixels. */
  width: number;
  /** Share of full light. */
  level: number;
  /** Render order of the bones; the markers go just above, the wrist path and strobes below. */
  order: number;
};

type Trail = {
  path: readonly Vec3[];
  ahead: Segments;
  played: Segments;
  guessed: Segments;
  /** reached[i]: how many measured segments end at or before path point i. */
  reached: number[];
};

class SkeletonFigure {
  readonly group = new THREE.Group();
  private readonly points = Array.from({ length: POINT_COUNT }, () => new THREE.Vector3());
  /** Per drawn point (33 landmarks plus neck and head): guessed on the current frame. */
  private readonly guessed = new Array<boolean>(POINT_COUNT).fill(false);
  private readonly bones: Segments;
  private readonly dashes: Segments;
  private readonly joints: Markers;
  private readonly fadedJoints: Markers;
  private readonly head: Segments;
  private readonly fadedHead: Segments;
  private readonly echoes: Segments;
  private readonly tip: Segments;
  private trail: Trail | null = null;

  constructor(
    private readonly style: FigureStyle,
    marker: THREE.Texture,
  ) {
    const { colour, width, level, order } = style;
    const faded = level * FADED;
    this.bones = new Segments(BONES.length + 1, { colour, width, level, order }); // + the racket
    this.dashes = new Segments(BONES.length, { colour, width, level: faded, dash: DASH, order });
    this.head = new Segments(HEAD_STEPS, { colour, width: width * HEAD_FINER, level, order });
    this.fadedHead = new Segments(HEAD_STEPS, { colour, width: width * HEAD_FINER, level: faded, dash: DASH, order });
    this.joints = new Markers(JOINT_DOTS.length, { colour, level, size: MARKER_PX, picture: marker, order: order + 0.5 });
    this.fadedJoints = new Markers(JOINT_DOTS.length, { colour, level: faded, size: MARKER_PX, picture: marker, order: order + 0.5 });
    const under = order / 100; // the ghost's path and strobes under the player's
    this.echoes = new Segments(MAX_ECHOES * ECHO_BONES.R.length, { colour, width: ECHO_LINE, level, shaded: true, order: ORDER.echo + under });
    this.tip = new Segments(1, { colour, width: TRAIL_LINE, level, order: ORDER.trail + under + 0.001 });
    this.group.add(
      this.echoes.object,
      this.tip.object,
      this.bones.object,
      this.dashes.object,
      this.head.object,
      this.fadedHead.object,
      this.joints.object,
      this.fadedJoints.object,
    );
    this.group.visible = false; // until the first pose arrives
  }

  /** Where the figure is drawn in a width × height view (px), from its points; null when hidden. */
  screenBox(camera: THREE.Camera, width: number, height: number): Box | null {
    if (!this.group.visible) return null;
    let left = Infinity;
    let top = Infinity;
    let right = -Infinity;
    let bottom = -Infinity;
    for (const point of this.points) {
      screenPoint.copy(point).applyMatrix4(this.group.matrixWorld).project(camera);
      if (screenPoint.z > 1) continue; // behind the camera
      const x = (screenPoint.x * 0.5 + 0.5) * width;
      const y = (-screenPoint.y * 0.5 + 0.5) * height;
      left = Math.min(left, x);
      right = Math.max(right, x);
      top = Math.min(top, y);
      bottom = Math.max(bottom, y);
    }
    return Number.isFinite(left) ? { left, top, width: right - left, height: bottom - top } : null;
  }

  update(pose: SkeletonPose) {
    const p = this.points;
    for (let j = 0; j < pose.joints.length; j++) p[j].fromArray(pose.joints[j]);
    p[NECK].addVectors(p[11], p[12]).multiplyScalar(0.5);
    p[HEAD].addVectors(p[7], p[8]).multiplyScalar(0.5);

    // This frame only: a landmark is faded when the file marks it guessed; the neck and head
    // when any landmark they come from is.
    const guessed = this.guessed;
    for (let j = 0; j < pose.joints.length; j++) guessed[j] = pose.guessed[j] === true;
    for (const point of [NECK, HEAD]) guessed[point] = sourceJoints(point).some((j) => guessed[j]);

    this.bones.begin();
    this.dashes.begin();
    for (const [a, b] of BONES) (guessed[a] || guessed[b] ? this.dashes : this.bones).add(p[a], p[b]);
    if (pose.racket) this.bones.add(pointA.fromArray(pose.racket[0]), pointB.fromArray(pose.racket[1]));
    this.bones.end();
    this.dashes.end();

    this.joints.begin();
    this.fadedJoints.begin();
    for (const j of JOINT_DOTS) (guessed[j] ? this.fadedJoints : this.joints).add(p[j]);
    this.joints.end();
    this.fadedJoints.end();

    this.group.visible = true;
  }

  /**
   * The head: a small oval around the midpoint of the ears, tilted along the neck and turned to
   * the camera so it never collapses to a line. Faded and dashed when its landmarks are guessed.
   * Call after update(), once per drawn frame.
   */
  faceCamera(camera: THREE.Camera) {
    this.head.begin();
    this.fadedHead.begin();
    if (this.group.visible) {
      const centre = this.points[HEAD];
      headUp.subVectors(centre, this.points[NECK]);
      if (headUp.lengthSq() < 1e-8) headUp.set(0, 1, 0);
      headUp.normalize();
      // The camera, in the figure's own coordinates.
      this.group.worldToLocal(headView.copy(camera.position)).sub(centre);
      headSide.crossVectors(headUp, headView);
      if (headSide.lengthSq() < 1e-8) headSide.set(1, 0, 0);
      headSide.normalize();
      const line = this.guessed[HEAD] || this.guessed[NECK] ? this.fadedHead : this.head;
      let along = 0;
      for (let k = 0; k <= HEAD_STEPS; k++) {
        const angle = (k / HEAD_STEPS) * Math.PI * 2;
        pointB
          .copy(centre)
          .addScaledVector(headSide, Math.cos(angle) * HEAD_HALF_WIDTH)
          .addScaledVector(headUp, Math.sin(angle) * HEAD_HALF_HEIGHT);
        if (k > 0) along = line.add(pointA, pointB, 1, along);
        pointA.copy(pointB);
      }
    }
    this.head.end();
    this.fadedHead.end();
  }

  /** The long exposure behind the figure: the hitting wrist's path and strobe poses of the arm. Null clears it. */
  setMotion(motion: FigureMotion | null) {
    this.echoes.begin();
    this.tip.begin();
    if (this.trail && this.trail.path !== motion?.path) {
      for (const part of [this.trail.ahead, this.trail.played, this.trail.guessed]) {
        this.group.remove(part.object);
        disposeTree(part.object);
      }
      this.trail = null;
    }
    if (motion) {
      this.trail ??= this.buildTrail(motion.path, motion.pathGuessed);
      const last = Math.max(0, Math.min(motion.played, motion.path.length) - 1);
      this.trail.played.show(this.trail.reached[last] ?? 0);
      if (motion.tip && motion.path.length > 0 && !motion.pathGuessed[last]) {
        this.tip.add(pointA.fromArray(motion.path[last]), pointB.fromArray(motion.tip));
      }
      for (const { pose, age } of motion.echoes.slice(0, MAX_ECHOES)) {
        const shade = ECHO_NEWEST * Math.max(0, 1 - age) ** 1.6;
        if (shade < 0.01) continue;
        // A bone with a guessed end isn't strobed at all.
        for (const [a, b] of ECHO_BONES[motion.hand]) {
          if (pose.guessed[a] === true || pose.guessed[b] === true) continue;
          this.echoes.add(pointA.fromArray(pose.joints[a]), pointB.fromArray(pose.joints[b]), shade);
        }
      }
    }
    this.echoes.end();
    this.tip.end();
  }

  /**
   * The wrist's whole path, drawn once per swing: faint ahead of the replay, bright behind it. A
   * stretch where the file marks the wrist guessed is drawn faded and dashed, never as a measured line.
   */
  private buildTrail(path: readonly Vec3[], pathGuessed: readonly boolean[]): Trail {
    const { colour, level, order } = this.style;
    const under = order / 100;
    const capacity = Math.max(1, path.length - 1);
    const ahead = new Segments(capacity, { colour, width: TRAIL_LINE, level: level * TRAIL_AHEAD, order: ORDER.trail + under });
    const played = new Segments(capacity, { colour, width: TRAIL_LINE, level, order: ORDER.trail + under + 0.001 });
    const guessed = new Segments(capacity, {
      colour,
      width: TRAIL_LINE,
      level: level * FADED,
      dash: DASH,
      order: ORDER.trail + under,
    });
    const reached: number[] = [0];
    let measured = 0;
    let along = 0;
    for (const part of [ahead, played, guessed]) part.begin();
    for (let i = 1; i < path.length; i++) {
      pointA.fromArray(path[i - 1]);
      pointB.fromArray(path[i]);
      if (pathGuessed[i - 1] || pathGuessed[i]) {
        along = guessed.add(pointA, pointB, 1, along);
      } else {
        ahead.add(pointA, pointB);
        played.add(pointA, pointB);
        measured++;
        along = 0;
      }
      reached.push(measured);
    }
    ahead.end();
    played.end(0);
    guessed.end();
    this.group.add(ahead.object, played.object, guessed.object);
    return { path, ahead, played, guessed, reached };
  }
}

/**
 * A fine line skeleton for a reference layer: solid (REFERENCE) or dashed (PRO SHAPE). Drawn over
 * everything, so it stays readable where it crosses the player's bones. A bone is drawn only when
 * both its ends are known: a joint the layer doesn't have (null) is left out, never drawn at zero.
 */
class LineFigure {
  readonly group = new THREE.Group();
  private readonly points = Array.from({ length: POINT_COUNT }, () => new THREE.Vector3());
  private readonly known = new Array<boolean>(POINT_COUNT).fill(false);
  private readonly bones: Segments;

  constructor(colour: string, dashed: boolean) {
    this.bones = new Segments(BONES.length, { colour, width: LAYER_LINE, dash: dashed ? LAYER_DASH : undefined, order: ORDER.layer });
    this.group.add(this.bones.object);
    this.group.visible = false;
  }

  update(joints: readonly (Vec3 | null)[]) {
    const p = this.points;
    const known = this.known;
    known.fill(false);
    for (let j = 0; j < joints.length && j < NECK; j++) {
      const point = joints[j];
      if (point) {
        p[j].fromArray(point);
        known[j] = true;
      }
    }
    for (const point of [NECK, HEAD]) {
      const [a, b] = sourceJoints(point);
      known[point] = known[a] && known[b];
      if (known[point]) p[point].addVectors(p[a], p[b]).multiplyScalar(0.5);
    }
    let drawn = 0;
    this.bones.begin();
    for (const [a, b] of BONES) {
      if (!known[a] || !known[b]) continue;
      this.bones.add(p[a], p[b]);
      drawn++;
    }
    this.bones.end();
    this.group.visible = drawn > 0;
  }

  hide() {
    this.group.visible = false;
  }
}

/** One PREDICTED ball path as the scene draws it. Points are court coordinates. */
export type BallPathView = {
  points: Vec3[];
  /** Wall and floor hits. */
  bounces: Vec3[];
  /** [x, z] of the first floor bounce after the front wall, or null. */
  landing: [number, number] | null;
  /** Text of the on-court tag, e.g. "PREDICTED · you · tin". */
  label: string;
};

/** The on-court tag of a path: a bracketed read-out on black, in the path's colour. */
function pathTag(text: string, colour: string, above: boolean): CSS2DObject {
  const el = document.createElement("div");
  el.className = "ghost-tag bg-black px-1.5 py-1";
  el.style.color = colour;
  el.textContent = text;
  const tag = new CSS2DObject(el);
  tag.center.set(0.5, above ? 1 : 0); // above or below its anchor so the two tags don't overlap
  return tag;
}

/** Room between a PREDICTED tag and its landing spot, an overlay or another tag (px). */
const TAG_GAP = 6;
/** How close a tag may come to the edge of the view (px). */
const TAG_INSET = 8;
/** Room between a PREDICTED tag and a figure's joints (px); also covers the head and the joint markers. */
const FIGURE_GAP = 14;
const screenPoint = new THREE.Vector3();

type Box = { left: number; top: number; width: number; height: number };

function overlaps(a: Box, b: Box): boolean {
  return a.left < b.left + b.width && b.left < a.left + a.width && a.top < b.top + b.height && b.top < a.top + a.height;
}

/**
 * The nearest place to `wanted` that is inside the view and clear of every box in `blocked` (the
 * overlays over the view, then tags already placed): the tag slides just past one or two of them,
 * up, down or sideways. If nowhere is clear it stays where it was wanted, inside the view.
 */
function clearOf(wanted: Box, blocked: Box[], width: number, height: number): Box {
  const inside = (b: Box): Box => ({
    ...b,
    left: Math.min(Math.max(b.left, TAG_INSET), Math.max(TAG_INSET, width - TAG_INSET - b.width)),
    top: Math.min(Math.max(b.top, TAG_INSET), Math.max(TAG_INSET, height - TAG_INSET - b.height)),
  });
  const free = (b: Box) => !blocked.some((o) => overlaps(b, o));
  const pastEach = (b: Box) =>
    blocked.flatMap((o) => [
      inside({ ...b, top: o.top - b.height }),
      inside({ ...b, top: o.top + o.height }),
      inside({ ...b, left: o.left - b.width }),
      inside({ ...b, left: o.left + o.width }),
    ]);
  const start = inside(wanted);
  if (free(start)) return start;
  const once = pastEach(start);
  const clear = [...once, ...once.flatMap(pastEach)].filter(free);
  if (clear.length === 0) return start;
  const away = (b: Box) => Math.hypot(b.left - wanted.left, b.top - wanted.top);
  return clear.reduce((best, b) => (away(b) < away(best) ? b : best));
}

const tagPoint = new THREE.Vector3();

/** Fixed line segments from a flat list of point pairs (x, y, z, x, y, z, ...). */
function strokes(points: number[], stroke: Stroke): THREE.Object3D {
  const segments = new Segments(points.length / 6, stroke);
  segments.begin();
  for (let i = 0; i < points.length; i += 6) {
    segments.add(pointA.fromArray(points, i), pointB.fromArray(points, i + 3));
  }
  segments.end();
  return segments.object;
}

/**
 * Same trick as the skeletons: the ghost's path is wider and drawn under yours, so where the two
 * coincide it shows as a cyan edge along the orange.
 */
type PathStyle = { colour: string; level: number; width: number; landing: number; order: number; tagAbove: boolean };

const RING_STEPS = 48;

function buildBallPath(path: BallPathView, style: PathStyle, marker: THREE.Texture): THREE.Group {
  const { colour, level, width, order, tagAbove } = style;
  const group = new THREE.Group();

  const flight: number[] = [];
  for (let i = 1; i < path.points.length; i++) flight.push(...path.points[i - 1], ...path.points[i]);
  if (flight.length > 0) group.add(strokes(flight, { colour, width, level, order }));

  if (path.bounces.length > 0) {
    const dots = new Markers(path.bounces.length, { colour, level, size: BOUNCE_PX, picture: marker, order: order + 0.5 });
    dots.begin();
    for (const bounce of path.bounces) dots.add(pointA.fromArray(bounce));
    dots.end();
    group.add(dots.object);
  }

  const end = path.points[path.points.length - 1];
  const anchor = new THREE.Vector3().fromArray(end);
  if (path.landing) {
    // Where it lands: a fine ring on the floor with four ticks, like a survey mark.
    const [x, z] = path.landing;
    const y = 0.006;
    const r = style.landing;
    const mark: number[] = [];
    for (let k = 0; k < RING_STEPS; k++) {
      const from = (k / RING_STEPS) * Math.PI * 2;
      const to = ((k + 1) / RING_STEPS) * Math.PI * 2;
      mark.push(x + Math.cos(from) * r, y, z + Math.sin(from) * r, x + Math.cos(to) * r, y, z + Math.sin(to) * r);
    }
    const near = r + 0.05;
    const far = r + 0.2;
    mark.push(x - far, y, z, x - near, y, z, x + near, y, z, x + far, y, z);
    mark.push(x, y, z - far, x, y, z - near, x, y, z + near, x, y, z + far);
    group.add(strokes(mark, { colour, width: 1.2, level, order }));
    anchor.set(x, y, z);
  }
  const tag = pathTag(path.label, colour, tagAbove);
  tag.position.copy(anchor);
  group.add(tag);
  return group;
}

/** Pairs of [x, y, z] points; consecutive corners become segments of a closed loop. */
function loop(corners: Vec3[]): number[] {
  return corners.flatMap((c, i) => [...c, ...corners[(i + 1) % corners.length]]);
}

/** The court is drawn in neutral light, quieter than the figures: the colours belong to the swings. */
const COURT_COLOUR = "#edeff5";

function buildCourt(): THREE.Group {
  const { width: W, length: L } = COURT;
  const court = new THREE.Group();
  const order = ORDER.court;

  // A 1 m grid on the floor and on the front wall (the court's own lines are drawn below).
  const grid: number[] = [];
  for (let x = 1; x < W; x += 1) grid.push(x, 0, 0, x, 0, L, x, 0, 0, x, COURT.frontWallOut, 0);
  for (let z = 1; z < L; z += 1) grid.push(0, 0, z, W, 0, z);
  for (let y = 1; y < COURT.frontWallOut; y += 1) grid.push(0, y, 0, W, y, 0);
  court.add(strokes(grid, { colour: COURT_COLOUR, width: COURT_LINE, level: 0.085, order }));

  // Floor markings: outline, short line, half-court line, service boxes.
  const y = 0;
  const sl = COURT.shortLine;
  const box = COURT.serviceBox;
  const floorLines = [
    ...loop([[0, y, 0], [W, y, 0], [W, y, L], [0, y, L]]),
    0, y, sl, W, y, sl,
    W / 2, y, sl, W / 2, y, L,
    box, y, sl, box, y, sl + box,
    0, y, sl + box, box, y, sl + box,
    W - box, y, sl, W - box, y, sl + box,
    W - box, y, sl + box, W, y, sl + box,
  ];
  court.add(strokes(floorLines, { colour: COURT_COLOUR, width: COURT_LINE, level: 0.36, order: order + 0.2 }));

  // Wall lines: front wall (out line, service line, tin), side-wall out lines, back wall.
  const { frontWallOut: fo, backWallOut: bo, serviceLine, tin } = COURT;
  const wallLines = [
    0, 0, 0, 0, fo, 0, W, 0, 0, W, fo, 0,
    0, fo, 0, W, fo, 0,
    0, serviceLine, 0, W, serviceLine, 0,
    0, tin, 0, W, tin, 0,
    0, fo, 0, 0, bo, L, W, fo, 0, W, bo, L,
    0, 0, L, 0, bo, L, W, 0, L, W, bo, L,
    0, bo, L, W, bo, L,
  ];
  court.add(strokes(wallLines, { colour: COURT_COLOUR, width: COURT_LINE, level: 0.26, order: order + 0.1 }));
  return court;
}

export type FloorOffsets = { you: number; ghost: number };
export type CameraView = "player" | "court";

export type ReplayLayout = {
  /** Lowest foot height of each swing, so hip-centred swings stand on the floor. */
  floor: FloorOffsets;
  /** How the swings' joints sit on the court: hip-centred (turned and placed here) or court (as given). */
  coordinates: SwingCoordinates;
  /** Null hides the ball paths. Ghost null = one shared path (the fix doesn't change the ball). */
  ballPaths: { you: BallPathView; ghost: BallPathView | null } | null;
};

export type Placement = {
  /** Group positions in court coordinates. */
  you: Vec3;
  ghost: Vec3;
  /** Turn about y for both groups: FACING_Y for hip-centred swings, 0 for court ones. */
  facingY: number;
  /** Where the player stands on court: the camera aims here. */
  spot: { x: number; z: number };
  /** Direction along x towards the middle of the court: -1 on the right half, +1 on the left. */
  towardsMiddle: 1 | -1;
};

/**
 * Where both figures stand and which way they face. The ghost stands at the player's spot
 * (overlaid), or SIDE_BY_SIDE_OFFSET beside it. The PREDICTED ball paths never move: both are
 * drawn where physics put them, from the contact point, in either layout.
 * - Court coordinates: exactly as given. No turn, no floor offset, no placement; the ghost only
 *   gets the side-by-side shift.
 * - Hip-centred: turned to face the front wall, feet on the floor, at the T. With `youWrist` and
 *   the ball's start, the "you" figure moves so its hitting wrist at the contact frame, after the
 *   turn and the floor offset, is exactly over the ball's start in x and z. Height isn't snapped:
 *   the wrist is measured about 0.9 m up at contact and the ball's assumed start is 0.6 m, so
 *   snapping would sink the feet into the floor. The ghost moves by the same offset, plus the
 *   side-by-side shift.
 */
export function placeFigures(
  floor: FloorOffsets,
  coordinates: SwingCoordinates,
  ballStart: Vec3 | null,
  sideBySide: boolean,
): Placement {
  if (coordinates.system === "court") {
    const [x, , z] = coordinates.youHips;
    const towardsMiddle = x >= COURT.width / 2 ? -1 : 1;
    const shift = sideBySide ? towardsMiddle * SIDE_BY_SIDE_OFFSET : 0;
    return { you: [0, 0, 0], ghost: [shift, 0, 0], facingY: 0, spot: { x, z }, towardsMiddle };
  }
  let x: number = T_SPOT.x;
  let z: number = T_SPOT.z;
  if (coordinates.youWrist && ballStart) {
    const wrist = turned(coordinates.youWrist);
    x = ballStart[0] - wrist[0];
    z = ballStart[2] - wrist[2];
  }
  const towardsMiddle = x >= COURT.width / 2 ? -1 : 1;
  const shift = sideBySide ? towardsMiddle * SIDE_BY_SIDE_OFFSET : 0;
  return {
    you: [x, -floor.you, z],
    ghost: [x + shift, -floor.ghost, z],
    facingY: FACING_Y,
    spot: { x, z },
    towardsMiddle,
  };
}

export class SkeletonScene {
  private readonly renderer: THREE.WebGLRenderer;
  private readonly labels: CSS2DRenderer;
  private readonly scene = new THREE.Scene();
  private readonly camera: THREE.PerspectiveCamera;
  private readonly controls: OrbitControls;
  private readonly resizeObserver: ResizeObserver;
  /** The one marker picture, tinted per figure and per ball path. */
  private readonly marker = markerPicture();
  private readonly you = new SkeletonFigure({ colour: YOU_COLOUR, width: YOU_LINE, level: 1, order: ORDER.you }, this.marker);
  private readonly ghost = new SkeletonFigure(
    { colour: GHOST_COLOUR, width: GHOST_LINE, level: GHOST_LEVEL, order: ORDER.ghost },
    this.marker,
  );
  /** The reference layers stand where the player stands: they arrive in the player's coordinates. */
  private readonly reference = new LineFigure(REFERENCE_COLOUR, false);
  private readonly proShape = new LineFigure(REFERENCE_COLOUR, true);
  private balls: THREE.Group | null = null;
  /** The PREDICTED tags of the paths on show. */
  private tags: CSS2DObject[] = [];
  /** Where the overlays laid over the view are (legend, caption), so the tags stay clear of them. */
  private overlays: () => DOMRect[] = () => [];
  private floor: FloorOffsets = { you: 0, ghost: 0 };
  private coordinates: SwingCoordinates = { system: "hip-centred", youWrist: null };
  private ballStart: Vec3 | null = null;
  private sideBySide = false;
  private placement: Placement = placeFigures(this.floor, this.coordinates, null, false);
  private view: CameraView = "player";

  /** Throws if WebGL isn't available. */
  constructor(private readonly container: HTMLElement) {
    this.renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    this.renderer.setClearColor(0x000000, 0); // the container's background shows through
    const canvas = this.renderer.domElement;
    canvas.style.display = "block";
    canvas.style.width = "100%";
    canvas.style.height = "100%";
    container.appendChild(canvas);

    // On-court tags (PREDICTED) are HTML laid over the canvas; clicks pass through to the canvas.
    this.labels = new CSS2DRenderer();
    const overlay = this.labels.domElement;
    overlay.style.position = "absolute";
    overlay.style.inset = "0";
    overlay.style.pointerEvents = "none";
    overlay.setAttribute("aria-hidden", "true");
    container.appendChild(overlay);

    this.camera = new THREE.PerspectiveCamera(40, 1, 0.05, 100);
    this.controls = new OrbitControls(this.camera, canvas);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.08;
    this.controls.minDistance = 1;
    this.controls.maxDistance = 22;
    this.controls.maxPolarAngle = Math.PI * 0.495; // stay above the floor
    this.applyView();

    // Nothing here is lit: every mark is its own light on a black stage.
    this.scene.add(buildCourt(), this.you.group, this.ghost.group, this.reference.group, this.proShape.group);
    this.applyPlacement();

    this.resizeObserver = new ResizeObserver(() => this.resize());
    this.resizeObserver.observe(container);
    this.resize();
  }

  private resize() {
    const { clientWidth: width, clientHeight: height } = this.container;
    if (width === 0 || height === 0) return;
    this.renderer.setSize(width, height, false);
    this.labels.setSize(width, height);
    this.camera.aspect = width / height;
    this.camera.updateProjectionMatrix();
  }

  /** Turns and moves both figures to the current placement. True when the player's spot changed. */
  private applyPlacement(): boolean {
    const before = this.placement.spot;
    this.placement = placeFigures(this.floor, this.coordinates, this.ballStart, this.sideBySide);
    this.you.group.rotation.y = this.placement.facingY;
    this.ghost.group.rotation.y = this.placement.facingY;
    this.you.group.position.fromArray(this.placement.you);
    this.ghost.group.position.fromArray(this.placement.ghost);
    for (const layer of [this.reference, this.proShape]) {
      layer.group.rotation.y = this.placement.facingY;
      layer.group.position.fromArray(this.placement.you);
    }
    const { x, z } = this.placement.spot;
    return x !== before.x || z !== before.z;
  }

  /** Moves the camera to the current preset and makes it what "Reset view" returns to. */
  private applyView() {
    const target = new THREE.Vector3();
    if (this.view === "court") {
      // Aimed a little lower and further back, and pulled back ~10%, so landing rings in the back
      // court stay in view and the figures sit clear of the overlays at the top left.
      target.set(COURT.width / 2 - 0.7, 0.7, COURT.length * 0.56);
      this.camera.position.set(COURT.width / 2 + 2.3, 5.9, COURT.length * 0.56 + 12.4);
    } else {
      // From behind the player (they face the front wall, -z), a little towards the middle, close
      // enough that the figure fills most of the view's height.
      const { x, z } = this.placement.spot;
      target.set(x, 0.95, z);
      this.camera.position.set(x + this.placement.towardsMiddle * 1.75, 1.6, z + 2.65);
    }
    this.controls.target.copy(target);
    this.controls.update();
    this.controls.saveState();
  }

  /** New swings or ball paths. Keeps the camera unless the player moved. */
  setReplay({ floor, coordinates, ballPaths }: ReplayLayout) {
    this.floor = floor;
    this.coordinates = coordinates;
    this.ballStart = ballPaths ? ballPaths.you.points[0] : null;
    if (this.applyPlacement()) this.applyView();

    if (this.balls) {
      this.scene.remove(this.balls);
      disposeTree(this.balls);
      this.balls = null;
      this.tags = [];
    }
    if (ballPaths) {
      // Both paths as physics gave them, from the contact point, whichever layout the ghost is in.
      const group = new THREE.Group();
      if (ballPaths.ghost) {
        // The ghost's landing ring sits outside yours.
        const ghostPath = { colour: GHOST_COLOUR, level: 0.8, width: GHOST_PATH_LINE, landing: 0.3, order: ORDER.path, tagAbove: false };
        group.add(buildBallPath(ballPaths.ghost, ghostPath, this.marker));
      }
      const yourPath = { colour: YOU_COLOUR, level: 1, width: PATH_LINE, landing: 0.2, order: ORDER.path + 0.6, tagAbove: true };
      group.add(buildBallPath(ballPaths.you, yourPath, this.marker));
      const ball = new THREE.Mesh(
        new THREE.SphereGeometry(BALL_RADIUS, 16, 12),
        new THREE.MeshBasicMaterial({ color: 0xf5f5f5, transparent: true, depthTest: false, depthWrite: false }),
      );
      ball.renderOrder = ORDER.layer;
      ball.position.fromArray(ballPaths.you.points[0]);
      group.add(ball);
      group.traverse((object) => {
        if (object instanceof CSS2DObject) this.tags.push(object);
      });
      this.balls = group;
      this.scene.add(group);
    }
  }

  /** The overlays drawn over the view (their screen rectangles), for the tags to keep clear of. */
  setTagOverlays(overlays: () => DOMRect[]) {
    this.overlays = overlays;
  }

  /**
   * Keeps each PREDICTED tag readable: inside the view, clear of the overlays laid over it (the
   * legend and the coach's caption) and of the other tag, moved as little as it can from its
   * landing spot. Its colour still says whose path it is.
   */
  private keepTagsInView() {
    if (this.tags.length === 0) return;
    const width = this.container.clientWidth;
    const height = this.container.clientHeight;
    if (width === 0 || height === 0) return;
    const origin = this.container.getBoundingClientRect();
    const blocked: Box[] = this.overlays()
      .filter((r) => r.width > 0 && r.height > 0)
      .map((r) => ({
        left: r.left - origin.left - TAG_GAP,
        top: r.top - origin.top - TAG_GAP,
        width: r.width + 2 * TAG_GAP,
        height: r.height + 2 * TAG_GAP,
      }));
    // The figures too, so a tag never sits on the player's feet or head.
    for (const figure of [this.you, this.ghost]) {
      const box = figure.screenBox(this.camera, width, height);
      if (!box) continue;
      blocked.push({
        left: box.left - FIGURE_GAP,
        top: box.top - FIGURE_GAP,
        width: box.width + 2 * FIGURE_GAP,
        height: box.height + 2 * FIGURE_GAP,
      });
    }
    for (const tag of this.tags) {
      const el = tag.element;
      if (el.style.display === "none") continue; // behind the camera
      tagPoint.setFromMatrixPosition(tag.matrixWorld).project(this.camera);
      const x = (tagPoint.x * 0.5 + 0.5) * width;
      const y = (-tagPoint.y * 0.5 + 0.5) * height;
      const w = el.offsetWidth;
      const h = el.offsetHeight;
      const above = tag.center.y === 1;
      const wanted = { left: x - w / 2, top: above ? y - TAG_GAP - h : y + TAG_GAP, width: w, height: h };
      const box = clearOf(wanted, blocked, width, height);
      blocked.push({ left: box.left - TAG_GAP, top: box.top - TAG_GAP, width: w + 2 * TAG_GAP, height: h + 2 * TAG_GAP });
      el.style.transform = `translate(${Math.round(box.left)}px, ${Math.round(box.top)}px)`;
    }
  }

  /** Ghost null = hide the ghost. */
  setPoses(you: SkeletonPose, ghost: SkeletonPose | null) {
    this.you.update(you);
    if (ghost) this.ghost.update(ghost);
    else this.ghost.group.visible = false;
  }

  /**
   * The long exposure behind each figure: the hitting wrist's path so far and strobe poses of the
   * arm. Null draws none for that figure (the hitting hand isn't recorded, or the ghost is hidden).
   */
  setMotion(you: FigureMotion | null, ghost: FigureMotion | null) {
    this.you.setMotion(you);
    this.ghost.setMotion(ghost);
  }

  /**
   * The reference layers at this moment, in the player's coordinates (so they turn and move with the
   * player): REFERENCE's joints, and PRO SHAPE's pose. Null hides that layer.
   */
  setLayerPoses(reference: readonly (Vec3 | null)[] | null, proShape: readonly (Vec3 | null)[] | null) {
    if (reference) this.reference.update(reference);
    else this.reference.hide();
    if (proShape) this.proShape.update(proShape);
    else this.proShape.hide();
  }

  /** Overlay (default) or the ghost 0.4 m beside the player, towards the middle; the ball paths stay put. */
  setSideBySide(on: boolean) {
    this.sideBySide = on;
    this.applyPlacement();
  }

  /** Close on the player, or the whole court to see both ball paths. */
  setView(view: CameraView) {
    this.view = view;
    this.applyView();
  }

  resetView() {
    this.controls.reset();
  }

  render() {
    this.controls.update(); // needed every frame for damping
    this.you.faceCamera(this.camera);
    this.ghost.faceCamera(this.camera);
    this.renderer.render(this.scene, this.camera);
    this.labels.render(this.scene, this.camera);
    this.keepTagsInView();
  }

  dispose() {
    this.resizeObserver.disconnect();
    this.controls.dispose();
    disposeTree(this.scene);
    this.marker.dispose();
    this.renderer.dispose();
    this.renderer.domElement.remove();
    this.labels.domElement.remove();
  }
}
