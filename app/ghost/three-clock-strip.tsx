"use client";

// The three-clock strip (Prompt 11 item 5): one hit's sound level, video frame ticks and watch samples
// on one time axis around contact, all on the phone's audio clock (services/measure/wall_clocks.py
// put them there). Zero is the racket sound as the phone heard it (the hit table's t_contact_s); the
// dashed line is contact itself, the sound's travel time earlier. Gaps in the watch recording and
// dropped frames are drawn as gaps, never bridged. The browser measures nothing: it draws the samples
// and reads the nearest one under the cursor. Drawn like an oscilloscope: three stacked traces in hairlines
// on one shared axis in ms, channel names in a left column (above each trace on phones), the time marks
// running through all three, a crosshair readout on hover and arrow keys, and a table with the same numbers.

import { useId, useState, type KeyboardEvent, type PointerEvent, type ReactNode, type Ref } from "react";
import { cn } from "@/lib/utils";
import { YOU_COLOUR } from "./colours";
import { look } from "./look";
import { HonestyTag, summaryClass, useWidth } from "./on-court-tag";
import { nearestIndex, splitAtGaps, type ThreeClocks } from "./wall-clocks";
import { MarkIcon } from "./what-if-marks";

const ms1 = new Intl.NumberFormat("en-GB", { minimumFractionDigits: 1, maximumFractionDigits: 1, signDisplay: "exceptZero" });
const whole = new Intl.NumberFormat("en-GB", { maximumFractionDigits: 0 });
const one = new Intl.NumberFormat("en-GB", { maximumFractionDigits: 1 });
const two = new Intl.NumberFormat("en-GB", { maximumFractionDigits: 2 });

/** "−12.5 ms", "0.0 ms", "+3.1 ms" (with a real minus sign) */
function fmtMs(ms: number): string {
  return `${ms1.format(ms).replace("-", "−")} ms`;
}

const SOUND_FLOOR_DB = -90;
const LANE_H = 64; // px of signal in the sound and watch lanes
const FRAMES_H = LANE_H * 0.6;
const TOP = 8; // px of air above each lane's signal, so the time marks run on between lanes
const ZOOMS = { wide: null, close: 50 } as const;
type Zoom = keyof typeof ZOOMS;

/** The channel names' column from sm up; on phones each name sits above its trace. */
const COLUMNS = "grid grid-cols-1 sm:grid-cols-[12.5rem_minmax(0,1fr)] sm:gap-x-6";

/** A hairline on the pixel grid, so a one-pixel line draws as one pixel. */
const crisp = (v: number) => Math.round(v) + 0.5;

export function ThreeClockStrip({ data, notice = null }: { data: ThreeClocks; notice?: ReactNode }) {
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
  const ticks = width > 0 ? axisTicks(domain, width) : [];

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
  const marks = { x, contactMs, cursor, inView, ticks };

  return (
    <div className="flex flex-col gap-4">
      <div className="flex flex-wrap items-center gap-x-4 gap-y-3">
        <h3 className="m-0">
          <span className={cn(look.label, "text-foreground")}>Three clocks, one hit</span>
        </h3>
        <HonestyTag label={label} />
        {/* Which hit, as the strip now sits under the wall rather than beside the picker (not for the page's own example with no hit). */}
        {data.hit_id !== "MOCK" && <span className="font-mono text-[11.5px] text-muted-foreground">{data.hit_id}</span>}
        <div role="group" aria-label="Time window" className="ml-auto flex">
          {(Object.keys(ZOOMS) as Zoom[]).map((z, i) => (
            <button
              key={z}
              type="button"
              aria-pressed={zoom === z}
              onClick={() => setZoom(z)}
              className={cn(
                "min-h-11 min-w-[5.75rem] border px-3.5 font-mono text-[12px] tabular-nums transition-colors",
                i > 0 && "-ml-px",
                zoom === z
                  ? "relative z-[1] border-foreground bg-[rgb(237_239_245/0.06)] text-foreground"
                  : "border-(--line-strong) text-muted-foreground hover:text-foreground",
              )}
            >
              {z === "wide" ? `±${whole.format(data.window_s[1] * 1000)} ms` : `±${ZOOMS.close} ms`}
            </button>
          ))}
        </div>
      </div>

      {notice}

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
        className="flex touch-pan-y flex-col gap-3 sm:gap-0"
      >
        {/* Contact's name, over the line that marks it in every lane */}
        <div className={COLUMNS} aria-hidden>
          <span />
          <ContactName x={x} contactMs={contactMs} inView={inView} width={width} />
        </div>
        <Lane
          title="Sound"
          detail={sound ? `phone microphone · ${whole.format(sound.rate_hz / 1000)} kHz · level in ${two.format(sound.bin_ms)} ms bins, dBFS` : null}
          missing={sound ? null : (data.missing.sound ?? "no sound for this hit")}
          traceRef={plotRef}
          height={LANE_H + TOP}
        >
          {sound && width > 0 && (
            <svg width={width} height={LANE_H + TOP} className="block" aria-hidden>
              <Grid width={width} height={LANE_H} ys={[0, 0.5]} {...marks} />
              <g transform={`translate(0 ${TOP})`}>
                <SoundPath ms={soundMs} db={sound.level_db} x={x} domain={domain} />
              </g>
              {data.t_wall_s !== null && inView(rel(data.t_wall_s)) && (
                <line
                  x1={crisp(x(rel(data.t_wall_s)))}
                  x2={crisp(x(rel(data.t_wall_s)))}
                  y1={0}
                  y2={LANE_H + TOP}
                  stroke="var(--muted-foreground)"
                  strokeDasharray="1 3"
                />
              )}
              <Markers {...marks} height={LANE_H + TOP} />
            </svg>
          )}
        </Lane>
        <Lane
          title="Video frames"
          detail={frames ? `${two.format(frames.fps)} fps · ${frames.source}` : null}
          missing={frames ? null : (data.missing.frames ?? "no video for this hit")}
          height={FRAMES_H + TOP}
        >
          {frames && width > 0 && (
            <svg width={width} height={FRAMES_H + TOP} className="block" aria-hidden>
              <Grid width={width} height={FRAMES_H} ys={[]} {...marks} />
              {frames.gaps_s.map(([a, b], i) => (
                <GapBand key={i} x0={x(rel(a))} x1={x(rel(b))} y={TOP} h={FRAMES_H} />
              ))}
              {frameMs.map((ms, i) => {
                if (!inView(ms)) return null;
                const isContact = frames.contact_frame !== null && frames.first_index + i === frames.contact_frame;
                return (
                  <line
                    key={i}
                    x1={crisp(x(ms))}
                    x2={crisp(x(ms))}
                    y1={isContact ? 0 : TOP + FRAMES_H * 0.3}
                    y2={TOP + FRAMES_H}
                    stroke={isContact ? YOU_COLOUR : "var(--foreground)"}
                    strokeWidth={1}
                    opacity={isContact ? 1 : 0.42}
                  />
                );
              })}
              <Markers {...marks} height={FRAMES_H + TOP} />
            </svg>
          )}
        </Lane>
        <Lane
          title="Watch"
          detail={watch ? `${watch.device === "watch" ? "wrist" : "phone on the forearm"} · ${one.format(watch.rate_hz)} Hz · turn rate, °/s · 0 to ${whole.format(watchTop)}` : null}
          missing={watch ? null : (data.missing.watch ?? "no watch for this hit")}
          height={LANE_H + TOP}
        >
          {watch && width > 0 && (
            <svg width={width} height={LANE_H + TOP} className="block" aria-hidden>
              <Grid width={width} height={LANE_H} ys={[0, 0.5]} {...marks} />
              {watch.gaps_s.map(([a, b], i) => (
                <GapBand key={i} x0={x(rel(a))} x1={x(rel(b))} y={TOP} h={LANE_H} label />
              ))}
              {contactMs !== null && data.clock?.offset_unc_ms != null && (
                <rect
                  x={x(contactMs - data.clock.offset_unc_ms)}
                  width={Math.max(1, x(contactMs + data.clock.offset_unc_ms) - x(contactMs - data.clock.offset_unc_ms))}
                  y={TOP}
                  height={LANE_H}
                  fill="var(--foreground)"
                  opacity={0.08}
                />
              )}
              <g transform={`translate(0 ${TOP})`}>
                <WatchPath ms={watchMs} rate={watch.rate_dps} gaps={watch.gaps_s.map(([a, b]) => [rel(a), rel(b)] as [number, number])} x={x} top={watchTop} inView={inView} />
              </g>
              <Markers {...marks} height={LANE_H + TOP} />
            </svg>
          )}
        </Lane>
        {width > 0 && (
          <div className={COLUMNS}>
            <span className="hidden sm:block" />
            <Axis x={x} ticks={ticks} width={width} />
          </div>
        )}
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

/** Round steps, at least 48 px apart, so labels never run into each other at phone width. */
function axisTicks(domain: [number, number], width: number): number[] {
  const span = domain[1] - domain[0];
  const stepMs = [5, 10, 20, 25, 50, 100, 200, 250, 500].find((s) => (s / span) * width >= 48) ?? span;
  const ticks: number[] = [];
  for (let v = Math.ceil(domain[0] / stepMs) * stepMs; v <= domain[1] + 1e-9; v += stepMs) ticks.push(Math.round(v));
  return ticks;
}

type Marks = {
  x: (ms: number) => number;
  contactMs: number | null;
  cursor: number | null;
  inView: (ms: number) => boolean;
  ticks: number[];
};

function Lane({
  title,
  detail,
  missing,
  traceRef,
  height,
  children,
}: {
  title: string;
  detail: string | null;
  missing: string | null;
  traceRef?: Ref<HTMLDivElement>;
  height: number;
  children: ReactNode;
}) {
  return (
    <div className={cn(COLUMNS, "gap-y-1.5")}>
      <p className="flex flex-wrap items-baseline gap-x-2.5 gap-y-0.5 sm:flex-col sm:justify-end sm:gap-1 sm:pb-1">
        <span className={cn(look.label, "text-foreground")}>{title}</span>
        {detail && <span className="text-[11.5px] leading-snug text-pretty text-muted-foreground">{detail}</span>}
      </p>
      <div ref={traceRef} className="min-w-0">
        {missing ? (
          <p
            className="flex items-center border border-dashed border-(--line-strong) px-3 py-2 font-mono text-[11.5px] leading-snug text-pretty text-muted-foreground"
            style={{ minHeight: height }}
          >
            Not measured for this hit: {missing}
          </p>
        ) : (
          children
        )}
      </div>
    </div>
  );
}

/** A lane's rules: its baseline and level lines, and the axis's time lines, faint, behind the signal. */
function Grid({ width, height, ys, x, ticks }: { width: number; height: number; ys: number[] } & Marks) {
  return (
    <g shapeRendering="crispEdges">
      <g stroke="var(--line)" opacity={0.55}>
        {ticks.map((v) => (
          <line key={v} x1={crisp(x(v))} x2={crisp(x(v))} y1={0} y2={TOP + height} />
        ))}
        {ys.map((f) => (
          <line key={f} x1={0} x2={width} y1={crisp(TOP + f * height)} y2={crisp(TOP + f * height)} />
        ))}
      </g>
      <line x1={0} x2={width} y1={TOP + height - 0.5} y2={TOP + height - 0.5} stroke="var(--line-strong)" />
    </g>
  );
}

function SoundPath({ ms, db, x, domain }: { ms: number[]; db: number[]; x: (ms: number) => number; domain: [number, number] }) {
  const y = (v: number) => LANE_H - ((Math.max(v, SOUND_FLOOR_DB) - SOUND_FLOOR_DB) / -SOUND_FLOOR_DB) * LANE_H;
  let line = "";
  let started = false;
  for (let i = 0; i < ms.length; i += 1) {
    if (ms[i] < domain[0] || ms[i] > domain[1]) continue;
    line += `${started ? "L" : "M"}${x(ms[i]).toFixed(1)} ${y(db[i]).toFixed(1)} `;
    started = true;
  }
  if (!started) return null;
  return <path d={line} fill="none" stroke={YOU_COLOUR} strokeWidth={1} strokeLinejoin="round" />;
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
        return <path key={a} d={d} fill="none" stroke={YOU_COLOUR} strokeWidth={1} opacity={0.55} />;
      })}
      {ms.map((m, i) => (inView(m) ? <circle key={i} cx={x(m)} cy={y(rate[i])} r={1.75} fill={YOU_COLOUR} /> : null))}
    </g>
  );
}

/** A stretch with no samples: washed, outlined with a dashed hairline, and named when there is room. */
function GapBand({ x0, x1, y, h, label }: { x0: number; x1: number; y: number; h: number; label?: boolean }) {
  const w = Math.max(1, x1 - x0);
  return (
    <g>
      <rect x={x0} y={y} width={w} height={h} fill="var(--foreground)" opacity={0.045} />
      <rect x={crisp(x0)} y={y + 0.5} width={Math.max(1, Math.round(w) - 1)} height={h - 1} fill="none" stroke="var(--line-strong)" strokeDasharray="2 3" />
      {label && w > 52 && (
        <text
          x={x0 + w / 2}
          y={y + h / 2 + 3.5}
          textAnchor="middle"
          fill="var(--muted-foreground)"
          style={{ fontFamily: "var(--ghost-mono), ui-monospace, monospace", fontSize: 9.5, letterSpacing: "0.12em" }}
        >
          no samples
        </text>
      )}
    </g>
  );
}

/** The time marks, through the whole lane: 0 (the racket sound heard), contact (dashed) and the cursor. */
function Markers({ x, contactMs, cursor, inView, height }: Marks & { height: number }) {
  return (
    <g shapeRendering="crispEdges">
      {inView(0) && <line x1={crisp(x(0))} x2={crisp(x(0))} y1={0} y2={height} stroke="var(--foreground)" strokeWidth={1} opacity={0.6} />}
      {contactMs !== null && inView(contactMs) && (
        <line x1={crisp(x(contactMs))} x2={crisp(x(contactMs))} y1={0} y2={height} stroke="var(--foreground)" strokeWidth={1} strokeDasharray="3 3" />
      )}
      {cursor !== null && <line x1={crisp(x(cursor))} x2={crisp(x(cursor))} y1={0} y2={height} stroke="var(--ring)" strokeWidth={1} />}
    </g>
  );
}

/** "CONTACT", ending at the dashed line (starting at it when the line is near the left edge). */
function ContactName({ x, contactMs, inView, width }: { x: (ms: number) => number; contactMs: number | null; inView: (ms: number) => boolean; width: number }) {
  if (contactMs === null || width === 0 || !inView(contactMs)) return <span className="h-5" />;
  const px = x(contactMs);
  const leftwards = px > 72;
  return (
    <span className="relative block h-5">
      <span
        className={cn(look.label, "absolute bottom-1 text-[9.5px] leading-none text-foreground", leftwards ? "-translate-x-full pr-1.5" : "pl-1.5")}
        style={{ left: px }}
      >
        contact
      </span>
    </span>
  );
}

function Axis({ x, ticks, width }: { x: (ms: number) => number; ticks: number[]; width: number }) {
  return (
    <div aria-hidden className="flex flex-col gap-1.5">
      <div className="relative h-5">
        {ticks.map((v) => (
          <span
            key={v}
            className={cn(
              "absolute top-0 flex flex-col items-center gap-1 font-mono text-[10.5px] leading-none whitespace-nowrap text-muted-foreground tabular-nums",
              x(v) < 16 ? "items-start" : x(v) > width - 16 ? "-translate-x-full items-end" : "-translate-x-1/2",
            )}
            style={{ left: Math.round(x(v)) }}
          >
            <span className="h-1 w-px bg-(--line-strong)" />
            {v === 0 ? "0" : `${v > 0 ? "+" : "−"}${Math.abs(v)}`}
          </span>
        ))}
      </div>
      <span className={cn(look.label, "self-end text-[9.5px] text-muted-foreground")}>ms from the racket sound</span>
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
  const name = cn(look.label, "mr-2 text-[10px] text-muted-foreground");
  return (
    <p
      id={id}
      aria-live="polite"
      className="flex min-h-11 flex-wrap items-baseline gap-x-7 gap-y-1.5 border-y py-3 font-mono text-[12px] text-muted-foreground tabular-nums"
    >
      <span className="text-foreground">{cursor === null ? "At the racket sound (0 ms)" : fmtMs(at)}</span>
      {s >= 0 && data.sound && (
        <span>
          <span className={name}>Sound</span>
          <span className="text-foreground">{one.format(data.sound.level_db[s])} dBFS</span>
        </span>
      )}
      {f >= 0 && data.frames && (
        <span>
          <span className={name}>Frame</span>
          <span className="text-foreground">{whole.format(data.frames.first_index + f)}</span> at {fmtMs(frameMs[f])}
        </span>
      )}
      {w >= 0 && data.watch && (
        <span>
          <span className={name}>Watch</span>
          <span className="text-foreground">{whole.format(data.watch.rate_dps[w])}°/s</span> at {fmtMs(watchMs[w])}
        </span>
      )}
    </p>
  );
}

function KeyItem({ icon, children }: { icon: ReactNode; children: ReactNode }) {
  return (
    <li className="inline-flex items-center gap-2">
      {icon}
      <span>{children}</span>
    </li>
  );
}

function StripKey({ data, contactMs }: { data: ThreeClocks; contactMs: number | null }) {
  const icon = (mark: ReactNode) => (
    <MarkIcon width={16} height={14}>
      {mark}
    </MarkIcon>
  );
  return (
    <ul className="flex flex-wrap gap-x-6 gap-y-2 text-[12.5px] leading-snug text-(--soft)">
      <KeyItem icon={icon(<line x1={8.5} x2={8.5} y1={0} y2={14} stroke="var(--foreground)" opacity={0.6} />)}>
        0 = racket sound heard (t_contact_s)
      </KeyItem>
      {contactMs !== null && (
        <KeyItem icon={icon(<line x1={8.5} x2={8.5} y1={0} y2={14} stroke="var(--foreground)" strokeDasharray="3 3" />)}>
          Contact: the sound&apos;s travel time earlier
        </KeyItem>
      )}
      {data.frames?.contact_frame != null && (
        <KeyItem icon={icon(<line x1={8.5} x2={8.5} y1={0} y2={14} stroke={YOU_COLOUR} />)}>The hit table&apos;s contact frame</KeyItem>
      )}
      {data.t_wall_s !== null && (
        <KeyItem icon={icon(<line x1={8.5} x2={8.5} y1={0} y2={14} stroke="var(--muted-foreground)" strokeDasharray="1 3" />)}>Wall sound heard</KeyItem>
      )}
      {(data.watch?.gaps_s.length || data.frames?.gaps_s.length) ? (
        <KeyItem
          icon={icon(
            <>
              <rect x={0} y={1} width={16} height={12} fill="var(--foreground)" opacity={0.045} />
              <rect x={0.5} y={1.5} width={15} height={11} fill="none" stroke="var(--line-strong)" strokeDasharray="2 3" />
            </>,
          )}
        >
          No samples: a gap, not bridged
        </KeyItem>
      ) : null}
      {data.clock?.offset_unc_ms != null && (
        <KeyItem icon={icon(<rect x={3} y={0} width={10} height={14} fill="var(--foreground)" opacity={0.08} />)}>Watch timing uncertainty</KeyItem>
      )}
    </ul>
  );
}

function Summary({ data }: { data: ThreeClocks }) {
  if (data.label === "MOCK" && data.session === "MOCK") return null; // the page's own example: the banner says so
  const rel = (t: number) => (t - data.t_contact_s) * 1000;
  const c = data.clock;
  const rows: { term: string; text: string }[] = [];
  if (data.sound?.peak_db != null && data.sound.peak_t_s != null) {
    rows.push({ term: "Sound", text: `loudest bin ${one.format(data.sound.peak_db)} dBFS at ${fmtMs(rel(data.sound.peak_t_s))}.` });
  }
  if (data.frames) {
    const f = data.frames;
    rows.push({
      term: "Video",
      text:
        `${f.t_s.length} frames in this window at ${two.format(f.fps)} fps (${f.source})` +
        (f.contact_frame !== null && f.contact_frame_t_s !== null
          ? `; the hit table's contact frame ${whole.format(f.contact_frame)} is at ${fmtMs(rel(f.contact_frame_t_s))}, the frame nearest the racket sound as heard.`
          : ".") +
        (f.gaps_s.length > 0 ? ` Dropped frames: ${f.gaps_s.length} stretch${f.gaps_s.length === 1 ? "" : "es"}.` : ""),
    });
  }
  if (data.watch) {
    const w = data.watch;
    rows.push({
      term: "Watch",
      text:
        `${w.t_s.length} samples at ${one.format(w.rate_hz)} Hz` +
        (w.peak_rate_dps !== null && w.peak_t_s !== null ? `, fastest turn ${whole.format(w.peak_rate_dps)}°/s at ${fmtMs(rel(w.peak_t_s))}` : "") +
        (w.gaps_s.length > 0 ? `; ${w.gaps_s.length} gap${w.gaps_s.length === 1 ? "" : "s"} in the recording here, left empty` : "") +
        ".",
    });
  }
  if (c?.offset_unc_ms != null) {
    rows.push({
      term: "Watch clock",
      text:
        `The watch's clock could be off by ±${two.format(c.offset_unc_ms)} ms at this contact` +
        (c.n_events != null ? ` (${whole.format(c.n_events)} events matched${c.drift_ppm != null ? `, drift ${one.format(c.drift_ppm)} ppm` : ""})` : "") +
        ".",
    });
  }
  if (c?.sound_delay_ms != null) {
    rows.push({
      term: "Sound delay",
      text:
        `The racket sound reaches the phone ${one.format(c.sound_delay_ms)} ms after contact` +
        (c.sound_delay_basis ? ` (${c.sound_delay_basis})` : "") +
        ", so frames and watch show contact that long before 0.",
    });
  }
  if (rows.length === 0) return null;
  const term = cn(look.label, "border-t py-2.5 pr-4 text-muted-foreground");
  const text = "border-t py-2.5 text-[12.5px] leading-relaxed text-pretty text-(--soft) sm:pl-6";
  return (
    <dl className="m-0 grid grid-cols-[minmax(0,7.5rem)_minmax(0,1fr)] border-b sm:grid-cols-[12.5rem_minmax(0,1fr)]">
      {rows.map((row) => (
        <div key={row.term} className="contents">
          <dt className={term}>{row.term}</dt>
          <dd className={cn(text, "m-0")}>{row.text}</dd>
        </div>
      ))}
      <div className="contents">
        <dt className={term}>
          <HonestyTag label={data.label} />
        </dt>
        <dd className={cn(text, "m-0")}>
          {data.label === "MOCK"
            ? `Read by the code for hit ${data.hit_id} (${data.clip}), but the watch file is synthetic, so the strip is MOCK.`
            : `Measured by the code for hit ${data.hit_id} (${data.clip}).`}
        </dd>
      </div>
    </dl>
  );
}

const CLOSE_MS = 25;
// border-separate, so the sticky header keeps its rule as the rows scroll under it.
const TH = cn(look.label, "border-b bg-(--panel) px-3 py-2.5 font-normal whitespace-nowrap text-muted-foreground");
const TD = "border-t px-3 py-2 align-top";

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
    <details className="-mt-2 text-sm">
      <summary className={summaryClass}>Show the numbers (±{CLOSE_MS} ms)</summary>
      <div className="max-h-80 overflow-auto border">
        <table className="w-full border-separate border-spacing-0 text-left font-mono text-[12px] tabular-nums [&_tbody>tr:first-child>*]:border-t-0">
          <caption className="sr-only">Every frame, watch sample and sound mark within {CLOSE_MS} ms of the racket sound, on one time axis</caption>
          <thead className="sticky top-0 z-[1]">
            <tr>
              <th scope="col" className={TH}>Time</th>
              <th scope="col" className={TH}>Clock</th>
              <th scope="col" className={TH}>What</th>
            </tr>
          </thead>
          <tbody className="text-foreground">
            {rows.map((r, i) => (
              <tr key={i}>
                <td className={cn(TD, "whitespace-nowrap")}>{fmtMs(r.ms)}</td>
                <td className={cn(TD, "text-muted-foreground")}>{r.clock}</td>
                <td className={TD}>{r.what}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </details>
  );
}
