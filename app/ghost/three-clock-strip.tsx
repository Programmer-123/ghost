"use client";

// The three-clock strip (Prompt 11 item 5): one hit's sound level, video frame ticks and watch samples
// on one time axis around contact, all on the phone's audio clock (services/measure/wall_clocks.py
// put them there). Zero is the racket sound as the phone heard it (the hit table's t_contact_s); the
// dashed line is contact itself, the sound's travel time earlier. Gaps in the watch recording and
// dropped frames are drawn as gaps, never bridged. The browser measures nothing: it draws the samples
// and reads the nearest one under the cursor. Charts follow the wrist panel's rules: one series per
// lane, hairline grid, a crosshair readout on hover and arrow keys, and a table with the same numbers.

import { useEffect, useId, useRef, useState, type KeyboardEvent, type PointerEvent, type ReactNode, type RefObject } from "react";
import { cn } from "@/lib/utils";
import { LabelTag } from "./agent-values";
import { YOU_COLOUR } from "./colours";
import { look } from "./look";
import { nearestIndex, splitAtGaps, type ThreeClocks } from "./wall-clocks";

const ms1 = new Intl.NumberFormat("en-GB", { minimumFractionDigits: 1, maximumFractionDigits: 1, signDisplay: "exceptZero" });
const whole = new Intl.NumberFormat("en-GB", { maximumFractionDigits: 0 });
const one = new Intl.NumberFormat("en-GB", { maximumFractionDigits: 1 });
const two = new Intl.NumberFormat("en-GB", { maximumFractionDigits: 2 });

/** "−12.5 ms", "0.0 ms", "+3.1 ms" (with a real minus sign) */
function fmtMs(ms: number): string {
  return `${ms1.format(ms).replace("-", "−")} ms`;
}

const SOUND_FLOOR_DB = -90;
const LANE_H = 64;
const ZOOMS = { wide: null, close: 50 } as const;
type Zoom = keyof typeof ZOOMS;

/** The element's width in CSS pixels, so the lanes draw in true pixels (round dots, crisp ticks). */
function useWidth<T extends HTMLElement>(): [RefObject<T | null>, number] {
  const ref = useRef<T>(null);
  const [width, setWidth] = useState(0);
  useEffect(() => {
    const el = ref.current;
    if (!el) return;
    const observer = new ResizeObserver(([entry]) => setWidth(Math.round(entry.contentRect.width)));
    observer.observe(el);
    return () => observer.disconnect();
  }, []);
  return [ref, width];
}

export function ThreeClockStrip({ data }: { data: ThreeClocks }) {
  const readoutId = useId();
  const [zoom, setZoom] = useState<Zoom>("wide");
  const [cursor, setCursor] = useState<number | null>(null); // ms from t_contact_s
  const [plotRef, width] = useWidth<HTMLDivElement>();

  const tc = data.t_contact_s;
  const rel = (t: number) => (t - tc) * 1000;
  const half = ZOOMS[zoom];
  const domain: [number, number] = half === null ? [data.window_s[0] * 1000, data.window_s[1] * 1000] : [-half, half];
  const x = (ms: number) => ((ms - domain[0]) / (domain[1] - domain[0])) * width;
  const inView = (ms: number) => ms >= domain[0] && ms <= domain[1];

  const delay = data.clock?.sound_delay_ms ?? null;
  const contactMs = delay === null ? null : -delay;
  const frames = data.frames;
  const frameMs = frames ? frames.t_s.map(rel) : [];
  const watch = data.watch;
  const watchMs = watch ? watch.t_s.map(rel) : [];
  const sound = data.sound;
  const soundMs = sound ? sound.t_s.map(rel) : [];

  // Arrow keys step frame by frame (or 1 ms with no video); the pointer lands anywhere.
  const stops = frameMs.length > 0 ? frameMs.filter(inView) : null;
  const step = (dir: -1 | 1, from: number) => {
    if (stops && stops.length > 0) {
      const i = nearestIndex(stops, from);
      return stops[Math.min(Math.max(i + dir, 0), stops.length - 1)];
    }
    return Math.min(Math.max(from + dir, domain[0]), domain[1]);
  };

  function onPointerMove(event: PointerEvent<HTMLDivElement>) {
    const box = plotRef.current?.getBoundingClientRect();
    if (!box || box.width === 0) return;
    const f = Math.min(Math.max((event.clientX - box.left) / box.width, 0), 1);
    setCursor(domain[0] + f * (domain[1] - domain[0]));
  }

  function onKeyDown(event: KeyboardEvent<HTMLDivElement>) {
    const from = cursor ?? 0;
    if (event.key === "Escape") return setCursor(null);
    const next: Record<string, number> = {
      ArrowLeft: step(-1, from),
      ArrowRight: step(1, from),
      Home: stops?.[0] ?? domain[0],
      End: stops?.[stops.length - 1] ?? domain[1],
    };
    if (!(event.key in next)) return;
    event.preventDefault();
    setCursor(next[event.key]);
  }

  const watchMax = watch && watch.rate_dps.length > 0 ? Math.max(...watch.rate_dps) : 0;
  const watchTop = niceTop(watchMax);
  const label = data.label;

  return (
    <div className="flex flex-col gap-3">
      <div className="flex flex-wrap items-center gap-x-3 gap-y-2">
        <h3 className={look.title}>Three clocks, one hit</h3>
        <LabelTag label={label} />
        <div role="group" aria-label="Time window" className="ml-auto flex rounded-full border p-0.5">
          {(Object.keys(ZOOMS) as Zoom[]).map((z) => (
            <button
              key={z}
              type="button"
              aria-pressed={zoom === z}
              onClick={() => setZoom(z)}
              className={cn(
                "min-h-9 rounded-full px-3 text-xs tabular-nums transition-colors",
                zoom === z ? "bg-secondary text-foreground" : "text-muted-foreground hover:text-foreground",
              )}
            >
              {z === "wide" ? `±${whole.format(data.window_s[1] * 1000)} ms` : `±${ZOOMS.close} ms`}
            </button>
          ))}
        </div>
      </div>

      <Readout id={readoutId} data={data} cursor={cursor} frameMs={frameMs} watchMs={watchMs} soundMs={soundMs} />

      <div
        role="group"
        tabIndex={0}
        aria-label="Sound level, video frames and watch samples around contact, on one time axis. Left and right arrow keys step frame by frame."
        aria-describedby={readoutId}
        onPointerMove={onPointerMove}
        onPointerLeave={() => setCursor(null)}
        onFocus={() => setCursor((c) => c ?? 0)}
        onBlur={() => setCursor(null)}
        onKeyDown={onKeyDown}
        className="flex touch-pan-y flex-col gap-2.5 rounded-lg outline-none focus-visible:ring-3 focus-visible:ring-ring/50"
      >
        <div ref={plotRef} className="flex flex-col gap-2.5">
          <Lane
            title="Sound"
            detail={sound ? `phone microphone · ${whole.format(sound.rate_hz / 1000)} kHz · level in ${two.format(sound.bin_ms)} ms bins, dBFS` : null}
            missing={sound ? null : (data.missing.sound ?? "no sound for this hit")}
          >
            {sound && width > 0 && (
              <svg width={width} height={LANE_H} className="block" aria-hidden>
                <Grid width={width} ys={[0, 0.5]} />
                <SoundPath ms={soundMs} db={sound.level_db} x={x} domain={domain} />
                {data.t_wall_s !== null && inView(rel(data.t_wall_s)) && (
                  <g>
                    <line x1={x(rel(data.t_wall_s))} x2={x(rel(data.t_wall_s))} y1={0} y2={LANE_H} className="stroke-muted-foreground" strokeDasharray="2 3" />
                  </g>
                )}
                <Markers x={x} contactMs={contactMs} cursor={cursor} inView={inView} />
              </svg>
            )}
          </Lane>
          <Lane
            title="Video frames"
            detail={frames ? `${two.format(frames.fps)} fps · ${frames.source}` : null}
            missing={frames ? null : (data.missing.frames ?? "no video for this hit")}
          >
            {frames && width > 0 && (
              <svg width={width} height={LANE_H * 0.6} className="block" aria-hidden>
                {frames.gaps_s.map(([a, b], i) => (
                  <GapBand key={i} x0={x(rel(a))} x1={x(rel(b))} h={LANE_H * 0.6} />
                ))}
                {frameMs.map((ms, i) => {
                  if (!inView(ms)) return null;
                  const isContact = frames.contact_frame !== null && frames.first_index + i === frames.contact_frame;
                  return (
                    <line
                      key={i}
                      x1={x(ms)}
                      x2={x(ms)}
                      y1={isContact ? 0 : LANE_H * 0.18}
                      y2={LANE_H * 0.6}
                      stroke={isContact ? YOU_COLOUR : "currentColor"}
                      strokeWidth={isContact ? 2.5 : 1}
                      className={isContact ? undefined : "text-foreground/55"}
                    />
                  );
                })}
                <Markers x={x} contactMs={contactMs} cursor={cursor} inView={inView} height={LANE_H * 0.6} />
              </svg>
            )}
          </Lane>
          <Lane
            title="Watch"
            detail={watch ? `${watch.device === "watch" ? "wrist" : "phone on the forearm"} · ${one.format(watch.rate_hz)} Hz · turn rate, °/s · 0 to ${whole.format(watchTop)}` : null}
            missing={watch ? null : (data.missing.watch ?? "no watch for this hit")}
          >
            {watch && width > 0 && (
              <svg width={width} height={LANE_H} className="block" aria-hidden>
                <Grid width={width} ys={[0, 0.5]} />
                {watch.gaps_s.map(([a, b], i) => (
                  <GapBand key={i} x0={x(rel(a))} x1={x(rel(b))} h={LANE_H} label />
                ))}
                {contactMs !== null && data.clock?.offset_unc_ms != null && (
                  <rect
                    x={x(contactMs - data.clock.offset_unc_ms)}
                    width={Math.max(1, x(contactMs + data.clock.offset_unc_ms) - x(contactMs - data.clock.offset_unc_ms))}
                    y={0}
                    height={LANE_H}
                    className="fill-foreground"
                    opacity={0.1}
                  />
                )}
                <WatchPath ms={watchMs} rate={watch.rate_dps} gaps={watch.gaps_s.map(([a, b]) => [rel(a), rel(b)] as [number, number])} x={x} top={watchTop} inView={inView} />
                <Markers x={x} contactMs={contactMs} cursor={cursor} inView={inView} />
              </svg>
            )}
          </Lane>
          {width > 0 && <Axis x={x} domain={domain} width={width} />}
        </div>
      </div>

      <StripKey data={data} contactMs={contactMs} />
      <Summary data={data} />
      <NumbersTable data={data} frameMs={frameMs} watchMs={watchMs} contactMs={contactMs} />
    </div>
  );
}

function niceTop(v: number): number {
  if (v <= 0) return 100;
  const mag = 10 ** Math.floor(Math.log10(v));
  return ([1, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10].map((m) => m * mag).find((s) => s >= v * 1.05) ?? 10 * mag);
}

function Lane({ title, detail, missing, children }: { title: string; detail: string | null; missing: string | null; children: ReactNode }) {
  return (
    <div className="flex flex-col gap-1">
      <p className="flex flex-wrap items-baseline gap-x-2 text-xs">
        <span className="font-medium text-foreground">{title}</span>
        {detail && <span className="text-muted-foreground">{detail}</span>}
      </p>
      {missing ? (
        <p className="flex min-h-12 items-center rounded-xl border border-dashed px-3 py-2 text-xs text-pretty text-muted-foreground">
          Not measured for this hit: {missing}
        </p>
      ) : (
        <div className="rounded-lg bg-(--media)">{children}</div>
      )}
    </div>
  );
}

function Grid({ width, ys }: { width: number; ys: number[] }) {
  return (
    <g className="stroke-border" strokeWidth={1}>
      {ys.map((f) => (
        <line key={f} x1={0} x2={width} y1={f * LANE_H + 0.5} y2={f * LANE_H + 0.5} />
      ))}
      <line x1={0} x2={width} y1={LANE_H - 0.5} y2={LANE_H - 0.5} />
    </g>
  );
}

function SoundPath({ ms, db, x, domain }: { ms: number[]; db: number[]; x: (ms: number) => number; domain: [number, number] }) {
  const y = (v: number) => LANE_H - ((Math.max(v, SOUND_FLOOR_DB) - SOUND_FLOOR_DB) / -SOUND_FLOOR_DB) * LANE_H;
  let line = "";
  let first: number | null = null;
  let last: number | null = null;
  for (let i = 0; i < ms.length; i += 1) {
    if (ms[i] < domain[0] || ms[i] > domain[1]) continue;
    const px = x(ms[i]);
    line += `${first === null ? "M" : "L"}${px.toFixed(1)} ${y(db[i]).toFixed(1)} `;
    if (first === null) first = px;
    last = px;
  }
  if (first === null || last === null) return null;
  const area = `${line}L${last.toFixed(1)} ${LANE_H} L${first.toFixed(1)} ${LANE_H} Z`;
  return (
    <g>
      <path d={area} fill={YOU_COLOUR} opacity={0.18} />
      <path d={line} fill="none" stroke={YOU_COLOUR} strokeWidth={1.5} strokeLinejoin="round" />
    </g>
  );
}

function WatchPath({
  ms,
  rate,
  gaps,
  x,
  top,
  inView,
}: {
  ms: number[];
  rate: number[];
  gaps: [number, number][];
  x: (ms: number) => number;
  top: number;
  inView: (ms: number) => boolean;
}) {
  const y = (v: number) => LANE_H - (Math.min(v, top) / top) * (LANE_H - 4);
  const runs = splitAtGaps(ms, gaps);
  return (
    <g>
      {runs.map(([a, b]) => {
        const d = ms
          .slice(a, b)
          .map((m, k) => `${k === 0 ? "M" : "L"}${x(m).toFixed(1)} ${y(rate[a + k]).toFixed(1)}`)
          .join(" ");
        return <path key={a} d={d} fill="none" stroke={YOU_COLOUR} strokeWidth={1.5} opacity={0.6} />;
      })}
      {ms.map((m, i) => (inView(m) ? <circle key={i} cx={x(m)} cy={y(rate[i])} r={2.75} fill={YOU_COLOUR} /> : null))}
    </g>
  );
}

function GapBand({ x0, x1, h, label }: { x0: number; x1: number; h: number; label?: boolean }) {
  const w = Math.max(1, x1 - x0);
  return (
    <g>
      <rect x={x0} y={0} width={w} height={h} className="fill-muted" opacity={0.7} />
      <rect x={x0} y={0} width={w} height={h} fill="none" className="stroke-muted-foreground" strokeDasharray="3 3" opacity={0.6} />
      {label && w > 52 && (
        <text x={x0 + w / 2} y={h / 2 + 4} textAnchor="middle" className="fill-muted-foreground text-[10px]">
          no samples
        </text>
      )}
    </g>
  );
}

function Markers({
  x,
  contactMs,
  cursor,
  inView,
  height = LANE_H,
}: {
  x: (ms: number) => number;
  contactMs: number | null;
  cursor: number | null;
  inView: (ms: number) => boolean;
  height?: number;
}) {
  return (
    <g>
      {inView(0) && <line x1={x(0)} x2={x(0)} y1={0} y2={height} className="stroke-foreground" strokeWidth={1.5} />}
      {contactMs !== null && inView(contactMs) && (
        <line x1={x(contactMs)} x2={x(contactMs)} y1={0} y2={height} className="stroke-foreground" strokeWidth={1.5} strokeDasharray="4 3" />
      )}
      {cursor !== null && <line x1={x(cursor)} x2={x(cursor)} y1={0} y2={height} className="stroke-ring" strokeWidth={1} />}
    </g>
  );
}

function Axis({ x, domain, width }: { x: (ms: number) => number; domain: [number, number]; width: number }) {
  // Round steps, at least 48 px apart, so labels never run into each other at phone width.
  const span = domain[1] - domain[0];
  const stepMs = [5, 10, 20, 25, 50, 100, 200, 250, 500].find((s) => (s / span) * width >= 48) ?? span;
  const ticks: number[] = [];
  for (let v = Math.ceil(domain[0] / stepMs) * stepMs; v <= domain[1] + 1e-9; v += stepMs) ticks.push(Math.round(v));
  return (
    <div aria-hidden className="flex flex-col gap-0.5 text-[11px] text-muted-foreground tabular-nums">
      <div className="relative h-4">
        {ticks.map((v) => (
          <span
            key={v}
            className={cn("absolute top-0 whitespace-nowrap", x(v) < 16 ? "" : x(v) > width - 16 ? "-translate-x-full" : "-translate-x-1/2")}
            style={{ left: x(v) }}
          >
            {v === 0 ? "0" : `${v > 0 ? "+" : "−"}${Math.abs(v)}`}
          </span>
        ))}
      </div>
      <span className="self-center">ms from the racket sound</span>
    </div>
  );
}

function Readout({
  id,
  data,
  cursor,
  frameMs,
  watchMs,
  soundMs,
}: {
  id: string;
  data: ThreeClocks;
  cursor: number | null;
  frameMs: number[];
  watchMs: number[];
  soundMs: number[];
}) {
  const at = cursor ?? 0;
  const f = frameMs.length > 0 ? nearestIndex(frameMs, at) : -1;
  const w = watchMs.length > 0 ? nearestIndex(watchMs, at) : -1;
  const s = soundMs.length > 0 ? nearestIndex(soundMs, at) : -1;
  return (
    <p id={id} aria-live="polite" className="flex min-h-5 flex-wrap items-baseline gap-x-4 gap-y-1 text-xs text-muted-foreground tabular-nums">
      <span className="font-medium text-foreground">{cursor === null ? "At the racket sound (0 ms)" : fmtMs(at)}</span>
      {s >= 0 && data.sound && (
        <span>
          Sound <span className="font-medium text-foreground">{one.format(data.sound.level_db[s])} dBFS</span>
        </span>
      )}
      {f >= 0 && data.frames && (
        <span>
          Frame <span className="font-medium text-foreground">{whole.format(data.frames.first_index + f)}</span> at {fmtMs(frameMs[f])}
        </span>
      )}
      {w >= 0 && data.watch && (
        <span>
          Watch <span className="font-medium text-foreground">{whole.format(data.watch.rate_dps[w])}°/s</span> at {fmtMs(watchMs[w])}
        </span>
      )}
    </p>
  );
}

function StripKey({ data, contactMs }: { data: ThreeClocks; contactMs: number | null }) {
  return (
    <ul className="flex flex-wrap gap-x-4 gap-y-1.5 text-xs text-muted-foreground">
      <li className="inline-flex items-center gap-1.5">
        <span aria-hidden className="inline-block h-3 w-0.5 bg-foreground" /> 0 = racket sound heard (t_contact_s)
      </li>
      {contactMs !== null && (
        <li className="inline-flex items-center gap-1.5">
          <span aria-hidden className="inline-block h-3 border-l-[1.5px] border-dashed border-foreground" /> Contact: the sound&apos;s travel time earlier
        </li>
      )}
      {data.frames?.contact_frame != null && (
        <li className="inline-flex items-center gap-1.5">
          <span aria-hidden className="inline-block h-3 w-0.5" style={{ background: YOU_COLOUR }} /> The hit table&apos;s contact frame
        </li>
      )}
      {data.t_wall_s !== null && (
        <li className="inline-flex items-center gap-1.5">
          <span aria-hidden className="inline-block h-3 border-l border-dotted border-muted-foreground" /> Wall sound heard
        </li>
      )}
      {(data.watch?.gaps_s.length || data.frames?.gaps_s.length) ? (
        <li className="inline-flex items-center gap-1.5">
          <span aria-hidden className="inline-block h-3 w-4 rounded-sm border border-dashed border-muted-foreground bg-muted" /> No samples: a gap, not bridged
        </li>
      ) : null}
      {data.clock?.offset_unc_ms != null && (
        <li className="inline-flex items-center gap-1.5">
          <span aria-hidden className="inline-block h-3 w-3 bg-foreground/15" /> Watch timing uncertainty
        </li>
      )}
    </ul>
  );
}

function Summary({ data }: { data: ThreeClocks }) {
  if (data.label === "MOCK" && data.session === "MOCK") return null; // the page's own example: the banner says so
  const rel = (t: number) => (t - data.t_contact_s) * 1000;
  const c = data.clock;
  const lines: string[] = [];
  if (data.sound?.peak_db != null && data.sound.peak_t_s != null) {
    lines.push(`Sound: loudest bin ${one.format(data.sound.peak_db)} dBFS at ${fmtMs(rel(data.sound.peak_t_s))}.`);
  }
  if (data.frames) {
    const f = data.frames;
    lines.push(
      `Video: ${f.t_s.length} frames in this window at ${two.format(f.fps)} fps (${f.source})` +
        (f.contact_frame !== null && f.contact_frame_t_s !== null
          ? `; the hit table's contact frame ${whole.format(f.contact_frame)} is at ${fmtMs(rel(f.contact_frame_t_s))}, the frame nearest the racket sound as heard.`
          : ".") +
        (f.gaps_s.length > 0 ? ` Dropped frames: ${f.gaps_s.length} stretch${f.gaps_s.length === 1 ? "" : "es"}.` : ""),
    );
  }
  if (data.watch) {
    const w = data.watch;
    lines.push(
      `Watch: ${w.t_s.length} samples at ${one.format(w.rate_hz)} Hz` +
        (w.peak_rate_dps !== null && w.peak_t_s !== null ? `, fastest turn ${whole.format(w.peak_rate_dps)}°/s at ${fmtMs(rel(w.peak_t_s))}` : "") +
        (w.gaps_s.length > 0 ? `; ${w.gaps_s.length} gap${w.gaps_s.length === 1 ? "" : "s"} in the recording here, left empty` : "") +
        ".",
    );
  }
  if (c?.offset_unc_ms != null) {
    lines.push(
      `The watch's clock could be off by ±${two.format(c.offset_unc_ms)} ms at this contact` +
        (c.n_events != null ? ` (${whole.format(c.n_events)} events matched${c.drift_ppm != null ? `, drift ${one.format(c.drift_ppm)} ppm` : ""})` : "") +
        ".",
    );
  }
  if (c?.sound_delay_ms != null) {
    lines.push(
      `The racket sound reaches the phone ${one.format(c.sound_delay_ms)} ms after contact` +
        (c.sound_delay_basis ? ` (${c.sound_delay_basis})` : "") +
        ", so frames and watch show contact that long before 0.",
    );
  }
  if (lines.length === 0) return null;
  return (
    <div className="flex flex-col gap-1 text-xs text-pretty text-muted-foreground">
      {lines.map((line) => (
        <p key={line}>{line}</p>
      ))}
      <p>
        <LabelTag label={data.label} />{" "}
        {data.label === "MOCK"
          ? `Read by the code for hit ${data.hit_id} (${data.clip}), but the watch file is synthetic, so the strip is MOCK.`
          : `Measured by the code for hit ${data.hit_id} (${data.clip}).`}
      </p>
    </div>
  );
}

const CLOSE_MS = 25;

function NumbersTable({
  data,
  frameMs,
  watchMs,
  contactMs,
}: {
  data: ThreeClocks;
  frameMs: number[];
  watchMs: number[];
  contactMs: number | null;
}) {
  type Row = { ms: number; clock: string; what: string };
  const rows: Row[] = [{ ms: 0, clock: "sound", what: "racket sound heard (t_contact_s)" }];
  if (contactMs !== null) rows.push({ ms: contactMs, clock: "—", what: "contact: sound heard minus its travel time" });
  if (data.t_wall_s !== null && Math.abs((data.t_wall_s - data.t_contact_s) * 1000) <= CLOSE_MS) {
    rows.push({ ms: (data.t_wall_s - data.t_contact_s) * 1000, clock: "sound", what: "wall sound heard" });
  }
  if (data.frames) {
    const f = data.frames;
    frameMs.forEach((ms, i) => {
      if (Math.abs(ms) > CLOSE_MS) return;
      const n = f.first_index + i;
      rows.push({ ms, clock: "video", what: `frame ${whole.format(n)}${n === f.contact_frame ? " (the hit table's contact frame)" : ""}` });
    });
  }
  if (data.watch) {
    watchMs.forEach((ms, i) => {
      if (Math.abs(ms) > CLOSE_MS) return;
      rows.push({ ms, clock: "watch", what: `sample: ${whole.format(data.watch!.rate_dps[i])}°/s` });
    });
    data.watch.gaps_s.forEach(([a, b]) => {
      const ra = (a - data.t_contact_s) * 1000;
      const rb = (b - data.t_contact_s) * 1000;
      if (rb >= -CLOSE_MS && ra <= CLOSE_MS) rows.push({ ms: ra, clock: "watch", what: `gap: no samples until ${fmtMs(rb)}` });
    });
  }
  rows.sort((a, b) => a.ms - b.ms);
  return (
    <details className="text-sm">
      <summary className="cursor-pointer text-xs text-muted-foreground hover:text-foreground">
        Show the numbers (±{CLOSE_MS} ms)
      </summary>
      <div className="mt-2 max-h-72 overflow-auto rounded-xl border">
        <table className="w-full text-left text-xs tabular-nums">
          <caption className="sr-only">Every frame, watch sample and sound mark within {CLOSE_MS} ms of the racket sound, on one time axis</caption>
          <thead className="sticky top-0 bg-(--panel) text-muted-foreground">
            <tr>
              <th scope="col" className="px-3 py-2 font-medium">Time</th>
              <th scope="col" className="px-3 py-2 font-medium">Clock</th>
              <th scope="col" className="px-3 py-2 font-medium">What</th>
            </tr>
          </thead>
          <tbody className="divide-y">
            {rows.map((r, i) => (
              <tr key={i}>
                <td className="px-3 py-1.5 whitespace-nowrap">{fmtMs(r.ms)}</td>
                <td className="px-3 py-1.5">{r.clock}</td>
                <td className="px-3 py-1.5">{r.what}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </details>
  );
}
