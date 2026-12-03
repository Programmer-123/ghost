"use client";

// The home page's picture: one long exposure of the saved sample swing. The hitting wrist draws its
// path, the arm leaves a few strobe poses behind it, and the figure stops just after contact. Orange is
// the swing as filmed, cyan is the ghost: the same swing with the coach's fix, as physics saved it
// (public/swings/). Display only: every point is read from that file and drawn where it is; nothing is
// measured or worked out here. It draws once and then holds still.

import { useEffect, useRef, useState } from "react";
import { GHOST_COLOUR, YOU_COLOUR } from "@/app/ghost/colours";
import { fixName, formatValue, parseCompare, type CompareResult } from "@/app/ghost/compare";
import { BONES, HEAD, JOINT_DOTS, NECK } from "@/app/ghost/skeleton-shape";
import type { LoadedSwing } from "@/app/ghost/swing";
import type { Vec3 } from "@/lib/ghost/types";
import styles from "./styles";

/** The demo swing with the fix its coach picked: the same file the demo opens on. */
const SAMPLE = "/swings/compare_fh_over_rotation_turn_shoulders_less.json";
/** Frames after contact where the exposure stops, so the follow-through is in the picture. */
const HOLD_AFTER_CONTACT = 18;
/** Playback speed while it draws: the demo's own slow motion. */
const SLOW_MO = 0.25;
/** Standard squash court, metres (as skeleton-scene.ts). */
const COURT = { w: 6.4, out: 4.57, service: 1.78, tin: 0.48, shortLine: 5.44, box: 1.6 } as const;
const LINE = "rgb(237 239 245 / 0.17)";

type Projected = readonly [x: number, y: number, scale: number];
type Camera = (p: Vec3) => Projected | null;

function camera(eye: Vec3, target: Vec3, fovDeg: number, h: number, cx: number, cy: number): Camera {
  const sub = (a: Vec3, b: Vec3): Vec3 => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
  const dot = (a: Vec3, b: Vec3) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
  const cross = (a: Vec3, b: Vec3): Vec3 => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
  const unit = (a: Vec3): Vec3 => {
    const l = Math.hypot(a[0], a[1], a[2]) || 1;
    return [a[0] / l, a[1] / l, a[2] / l];
  };
  const forward = unit(sub(target, eye));
  const right = unit(cross(forward, [0, 1, 0]));
  const up = cross(right, forward);
  const focal = h / 2 / Math.tan((fovDeg * Math.PI) / 360);
  return (p) => {
    const d = sub(p, eye);
    const depth = dot(d, forward);
    if (depth < 0.08) return null;
    return [cx + (dot(d, right) * focal) / depth, cy - (dot(d, up) * focal) / depth, focal / depth];
  };
}

/** A frame's 33 joints plus the two the figure derives: the neck and the head (skeleton-shape.ts). */
function points(swing: LoadedSwing, frame: number): Vec3[] {
  const j = swing.swing.frames[frame].joints;
  const mid = (a: Vec3, b: Vec3): Vec3 => [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2, (a[2] + b[2]) / 2];
  const all = j.slice();
  all[NECK] = mid(j[11], j[12]);
  all[HEAD] = mid(j[7], j[8]);
  return all;
}

function draw(g: CanvasRenderingContext2D, w: number, h: number, data: CompareResult, frame: number) {
  g.clearRect(0, 0, w, h);
  const narrow = w < 760;
  const cam = narrow
    ? camera([2.3, 2.5, 10.2], [4.95, 1.0, 4.5], 30, h, w * 0.5, h * 0.27)
    : camera([2.5, 2.3, 8.7], [4.95, 0.9, 4.5], 27, h, w * 0.72, h * 0.5);
  const P = cam;
  g.lineCap = "round";
  g.lineJoin = "round";

  // The court, as faint ruled lines: front wall, tin, service line, the forehand side wall, the floor marks.
  const seg = (a: Vec3, b: Vec3) => {
    const A = P(a);
    const B = P(b);
    if (!A || !B) return;
    g.moveTo(A[0], A[1]);
    g.lineTo(B[0], B[1]);
  };
  g.strokeStyle = LINE;
  g.lineWidth = 1;
  g.beginPath();
  const c = COURT;
  seg([0, 0, 0], [c.w, 0, 0]);
  seg([0, c.out, 0], [c.w, c.out, 0]);
  seg([0, 0, 0], [0, c.out, 0]);
  seg([c.w, 0, 0], [c.w, c.out, 0]);
  seg([0, c.tin, 0], [c.w, c.tin, 0]);
  seg([0, c.service, 0], [c.w, c.service, 0]);
  seg([c.w, 0, 0], [c.w, 0, 13]);
  seg([c.w, c.out, 0], [c.w, 3.15, 13]);
  seg([0, 0, c.shortLine], [c.w, 0, c.shortLine]);
  seg([c.w / 2, 0, c.shortLine], [c.w / 2, 0, 13]);
  seg([c.w - c.box, 0, c.shortLine], [c.w - c.box, 0, c.shortLine + c.box]);
  seg([c.w - c.box, 0, c.shortLine + c.box], [c.w, 0, c.shortLine + c.box]);
  g.stroke();

  const wrist = data.hand === "R" ? 16 : 15;
  const arm: ReadonlyArray<readonly [number, number]> =
    data.hand === "R" ? [[11, 12], [12, 14], [14, 16], [16, 20]] : [[12, 11], [11, 13], [13, 15], [15, 19]];

  const bones = (pose: Vec3[], pairs: ReadonlyArray<readonly [number, number]>) => {
    g.beginPath();
    for (const [a, b] of pairs) {
      const A = P(pose[a]);
      const B = P(pose[b]);
      if (!A || !B) continue;
      g.moveTo(A[0], A[1]);
      g.lineTo(B[0], B[1]);
    }
    g.stroke();
  };

  const figure = (swing: LoadedSwing, colour: string) => {
    const last = Math.min(frame, swing.swing.frames.length - 1);
    g.strokeStyle = colour;

    // The wrist's path so far: a soft wide pass under a fine bright one, instead of a glow.
    const path = () => {
      g.beginPath();
      let pen = false;
      for (let k = 0; k <= last; k++) {
        const q = P(swing.swing.frames[k].joints[wrist]);
        if (!q) {
          pen = false;
          continue;
        }
        if (pen) g.lineTo(q[0], q[1]);
        else g.moveTo(q[0], q[1]);
        pen = true;
      }
      g.stroke();
    };
    g.globalAlpha = 0.12;
    g.lineWidth = 6;
    path();
    g.globalAlpha = 0.95;
    g.lineWidth = 1.5;
    path();

    // Strobe poses of the hitting arm, fainter the older they are.
    g.lineWidth = 1;
    for (let n = 7; n >= 1; n--) {
      const k = last - n * 6;
      if (k < 0) continue;
      g.globalAlpha = 0.05 + 0.3 * (1 - n / 8) ** 1.6;
      bones(points(swing, k), arm);
    }

    // The pose now: fine bones, small hollow markers at the joints, a thin ring for the head.
    const pose = points(swing, last);
    g.globalAlpha = 1;
    g.lineWidth = 1.6;
    bones(pose, BONES);
    // The head: a small upright oval along the neck, not a ball.
    const head = P(pose[HEAD]);
    const neck = P(pose[NECK]);
    if (head && neck) {
      const tilt = Math.atan2(head[1] - neck[1], head[0] - neck[0]) + Math.PI / 2;
      g.lineWidth = 1.2;
      g.fillStyle = "#000";
      g.beginPath();
      g.ellipse(head[0], head[1], 0.06 * head[2], 0.082 * head[2], tilt, 0, Math.PI * 2);
      g.fill();
      g.stroke();
    }
    g.lineWidth = 1.2;
    g.fillStyle = "#000";
    for (const j of JOINT_DOTS) {
      const q = P(pose[j]);
      if (!q) continue;
      g.beginPath();
      g.arc(q[0], q[1], 2.6, 0, Math.PI * 2);
      g.fill();
      g.stroke();
    }
  };

  figure(data.ghost.swing, GHOST_COLOUR);
  figure(data.you.swing, YOU_COLOUR);

  // A small cross where the hitting wrist was at the contact frame the file records.
  const contact = data.you.swing.contactFrame;
  if (frame >= contact) {
    const q = P(data.you.swing.swing.frames[contact].joints[wrist]);
    if (q) {
      g.globalAlpha = 1;
      g.strokeStyle = "#fff";
      g.lineWidth = 1;
      g.beginPath();
      g.moveTo(q[0] - 7, q[1]);
      g.lineTo(q[0] + 7, q[1]);
      g.moveTo(q[0], q[1] - 7);
      g.lineTo(q[0], q[1] + 7);
      g.stroke();
    }
  }
  g.globalAlpha = 1;
}

export function SwingExposure() {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const frameRef = useRef<HTMLSpanElement>(null);
  const [data, setData] = useState<CompareResult | null>(null);

  useEffect(() => {
    let live = true;
    fetch(SAMPLE)
      .then((r) => (r.ok ? r.json() : Promise.reject(new Error(`HTTP ${r.status}`))))
      .then((json: unknown) => {
        const parsed = parseCompare(json);
        // Drawn exactly where physics placed it on court; a file in any other coordinates isn't drawn.
        if (live && parsed.coordinateSystem === "court") setData(parsed);
      })
      // Without the sample the hero is the words on black; nothing is drawn in its place.
      .catch(() => {});
    return () => {
      live = false;
    };
  }, []);

  const frames = data ? data.you.swing.swing.frames.length : 0;
  const hold = data ? Math.min(frames - 1, data.you.swing.contactFrame + HOLD_AFTER_CONTACT) : 0;

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas || !data) return;
    const g = canvas.getContext("2d");
    if (!g) return;
    const fps = data.you.swing.swing.fps;
    const still = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    let frame = still ? hold : 0;
    let raf = 0;
    let started = 0;

    const paint = () => {
      const w = canvas.clientWidth;
      const h = canvas.clientHeight;
      if (w === 0 || h === 0) return;
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
        canvas.width = Math.round(w * dpr);
        canvas.height = Math.round(h * dpr);
      }
      g.setTransform(dpr, 0, 0, dpr, 0, 0);
      draw(g, w, h, data, frame);
      if (frameRef.current) frameRef.current.textContent = String(frame).padStart(3, "0");
    };
    const tick = (now: number) => {
      if (!started) started = now;
      frame = Math.min(hold, Math.floor(((now - started) / 1000) * fps * SLOW_MO));
      paint();
      if (frame < hold) raf = requestAnimationFrame(tick);
    };
    if (still) paint();
    else raf = requestAnimationFrame(tick);

    const resized = new ResizeObserver(paint);
    resized.observe(canvas);
    return () => {
      cancelAnimationFrame(raf);
      resized.disconnect();
    };
  }, [data, hold]);

  return (
    <>
      <div className={styles.heroStage}>
        <canvas
          ref={canvasRef}
          role="img"
          aria-label="A long exposure of the saved sample swing on a squash court: the swing as filmed in orange, and the ghost making the coach's fix in cyan."
        />
      </div>
      {data && (
        <>
          <div className={styles.heroMeta}>
            <p className={styles.label}>Saved sample swing · {data.you.swing.swing.fps} fps</p>
            <p className={styles.heroFrameNo} aria-hidden>
              <small>F</small>
              <span ref={frameRef}>{String(hold).padStart(3, "0")}</span>
              <small>/ {String(frames - 1).padStart(3, "0")}</small>
            </p>
          </div>
          <div className={styles.heroKey}>
            <p>
              the swing as filmed <span className="ghost-tag is-you">You</span>
            </p>
            <p>
              {fixName(data.fix.id).toLowerCase()} {formatValue(data.fix.amount, data.fix.unit)}{" "}
              <span className="ghost-tag is-ghost">Ghost</span>
            </p>
          </div>
        </>
      )}
    </>
  );
}
