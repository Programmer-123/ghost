"use client";

// One point played back on a drawn court, from behind the baseline the way the camera saw it. Every line is a flight the
// code followed in the video, in metres; nothing is drawn where the ball wasn't seen. Orange is the player whose match it
// is. The picture has nobody in it.

import { useEffect, useRef, useState } from "react";
import { Pause, Play } from "lucide-react";
import { mono } from "@/components/ghost/mono";
import { YOU_COLOUR } from "../ghost/colours";
import { COURT, ballAt, type Near, type Seen, type Spot } from "./film";

const THEM = "#EDEFF5", LINE = "rgba(237,239,245,.34)", FAINT = "rgba(237,239,245,.16)";
/** Where the drawing is seen from: behind the baseline and well above it, so the far end isn't squashed. */
const EYE: Spot = [0, -13.5, 9.6], LOOK: Spot = [0, 9.2, 0];
/** How wide the picture is to how high. */
const SHAPE = 1.2;

const minus = (a: Spot, b: Spot): Spot => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const dot = (a: Spot, b: Spot) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const FORWARD = ((v: Spot) => v.map((x) => x / Math.hypot(...v)) as Spot)(minus(LOOK, EYE));
const UP: Spot = [0, -FORWARD[2], FORWARD[1]]; // the eye is over the middle, so right is simply x
/** A place on the court to a place in the picture, both from 0 to 1. */
function see(p: Spot): [number, number] {
  const v = minus(p, EYE), depth = Math.max(0.5, dot(v, FORWARD)), zoom = 1.42;
  return [0.5 + (zoom * v[0]) / depth, 0.6 - (zoom * SHAPE * dot(v, UP)) / depth];
}

const { long: L, singles: S, doubles: D, net: N, service: V, post, tape } = COURT;
const LINES: [Spot, Spot][] = [
  [[-D, 0, 0], [D, 0, 0]], [[-D, L, 0], [D, L, 0]], [[-D, 0, 0], [-D, L, 0]], [[D, 0, 0], [D, L, 0]],
  [[-S, 0, 0], [-S, L, 0]], [[S, 0, 0], [S, L, 0]],
  [[-S, N - V, 0], [S, N - V, 0]], [[-S, N + V, 0], [S, N + V, 0]], [[0, N - V, 0], [0, N + V, 0]],
];

function paint(c: CanvasRenderingContext2D, w: number, h: number, p: Seen, us: Near, t: number) {
  const at = (s: Spot): [number, number] => { const [x, y] = see(s); return [x * w, y * h]; };
  const line = (from: Spot, to: Spot, colour: string, width = 1) => { c.strokeStyle = colour; c.lineWidth = width; c.beginPath(); c.moveTo(...at(from)); c.lineTo(...at(to)); c.stroke(); };
  c.clearRect(0, 0, w, h);
  for (const [a, b] of LINES) line(a, b, LINE);
  for (let x = -D; x <= D + 0.01; x += D / 8) line([x, N, 0], [x, N, tape + (post - tape) * Math.abs(x / D)], FAINT);
  line([-D, N, post], [0, N, tape], THEM); line([0, N, tape], [D, N, post], THEM);
  line([-D, N, 0], [-D, N, post], THEM); line([D, N, 0], [D, N, post], THEM);
  const now = p.flights.findLastIndex((f) => f.from <= t);
  // The rally so far, with the shot in the air at full strength and the ones before it stepped back.
  const shot = p.flights.findLastIndex((f, i) => i <= now && f.hit);
  p.flights.forEach((f, i) => {
    if (i > now) return;
    const until = Math.min(t, f.to), colour = f.near === (us === "near") ? YOU_COLOUR : THEM;
    c.globalAlpha = i >= shot ? 1 : 0.3;
    c.strokeStyle = colour; c.lineWidth = Math.max(1.6, w / 300); c.lineJoin = "round"; c.beginPath();
    for (let k = 0; k <= 28; k++) {
      const q = ballAt({ flights: [f] }, f.from + ((until - f.from) * k) / 28);
      if (q) c[k ? "lineTo" : "moveTo"](...at(q));
    }
    c.stroke();
    if (!f.hit) { // it came up off the ground here
      const [x, y] = at([f.at[0][0], f.at[0][1], 0]);
      c.lineWidth = 1.5; c.beginPath(); c.ellipse(x, y, w / 80, w / 160, 0, 0, Math.PI * 2); c.stroke();
    }
    c.globalAlpha = 1;
  });
  const b = ballAt(p, t);
  if (b) {
    const [x, y] = at(b), [sx, sy] = at([b[0], b[1], 0]);
    c.fillStyle = "rgba(237,239,245,.3)"; c.beginPath(); c.ellipse(sx, sy, w / 130, w / 260, 0, 0, Math.PI * 2); c.fill();
    c.fillStyle = "#fff"; c.beginPath(); c.arc(x, y, Math.max(3.4, w / 110), 0, Math.PI * 2); c.fill();
  }
}

const AFTER = 0.7;
/** `play` starts it as soon as it's shown. With reduced motion it opens on the finished drawing and only moves when asked. */
export function Replay({ point, us, label }: { point: Seen; us: Near; label: string }) {
  const canvas = useRef<HTMLCanvasElement>(null), box = useRef<HTMLDivElement>(null), track = useRef<HTMLInputElement>(null);
  const start = point.flights[0]?.from ?? point.from, end = Math.max(point.flights.at(-1)?.to ?? point.to, start + 0.5) + AFTER;
  const at = useRef(start);
  const [going, setGoing] = useState(true), [width, setWidth] = useState(0);

  useEffect(() => {
    const el = box.current;
    if (!el) return;
    const watch = new ResizeObserver(() => setWidth(Math.round(el.clientWidth)));
    watch.observe(el);
    return () => watch.disconnect();
  }, []);
  // A new point starts from its serve, or shows itself whole to somebody who asked for less movement.
  useEffect(() => {
    const still = matchMedia("(prefers-reduced-motion: reduce)").matches;
    at.current = still ? end : start;
    setGoing(!still);
  }, [start, end]);
  useEffect(() => {
    const c = canvas.current?.getContext("2d");
    if (!c || !width) return;
    const h = width / SHAPE, dpr = Math.min(3, window.devicePixelRatio || 1);
    c.canvas.width = Math.round(width * dpr); c.canvas.height = Math.round(h * dpr);
    c.setTransform(dpr, 0, 0, dpr, 0, 0);
    const draw = () => { paint(c, width, h, point, us, at.current); if (track.current) track.current.value = `${at.current}`; };
    draw();
    if (!going) {
      const drag = () => { at.current = Number(track.current?.value ?? start); draw(); };
      const t = track.current;
      t?.addEventListener("input", drag);
      return () => t?.removeEventListener("input", drag);
    }
    let last = 0, frame = requestAnimationFrame(function step(now) {
      at.current = Math.min(end, at.current + (last ? Math.min(0.1, (now - last) / 1000) : 0));
      last = now;
      draw();
      if (at.current >= end) setGoing(false);
      else frame = requestAnimationFrame(step);
    });
    return () => cancelAnimationFrame(frame);
  }, [point, us, going, width, start, end]);

  const toggle = () => { if (!going && at.current >= end - 0.05) at.current = start; setGoing((g) => !g); };
  return (
    <div ref={box} className="flex min-w-0 flex-col">
      <canvas ref={canvas} role="img" aria-label={label} className="block w-full border-y" style={{ aspectRatio: `${SHAPE}` }} />
      <div className="flex items-center gap-4">
        <button type="button" onClick={toggle} aria-label={going ? "Pause" : "Play"} className="flex size-12 shrink-0 items-center justify-center border-x border-b transition-colors hover:bg-(--accent)">
          {going ? <Pause aria-hidden className="size-4" /> : <Play aria-hidden className="size-4" />}
        </button>
        <input ref={track} type="range" min={start} max={end} step={0.02} defaultValue={start} onPointerDown={() => setGoing(false)} onKeyDown={() => setGoing(false)} aria-label="Move through the point" className="h-12 min-w-0 flex-1 accent-(--foreground)" />
        <span className={mono.value}>{(end - AFTER - start).toFixed(1)} s</span>
      </div>
    </div>
  );
}
