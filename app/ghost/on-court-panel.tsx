"use client";

// "Measured on court" (Prompt 11 items 4 and 5): the front wall to scale with every hit's MEASURED wall
// point and the ghost's PREDICTED ring, and one hit's three clocks around contact. One hit picker drives
// both. Data: GET /api/measure/wall and /api/measure/clocks/{hit_id} (services/measure/wall_clocks.py);
// the PREDICTED point is the coach panel's latest simulate or show result (coach-prediction.tsx), drawn
// only when it is for this session. With no recording for a hit, the strip shows a made-up example,
// labelled MOCK in plain view, and says why. Beside the wall, the "What if" slider (what-if-panel.tsx) puts its
// own PREDICTED point on the same wall. Laid out as one ruled instrument: the hit row, then the wall beside the
// what-if tool, then the three clocks across the full width.

import { useMemo, useState, type ReactNode } from "react";
import { RefreshCw } from "lucide-react";
import { Button } from "@/components/ui/button";
import { cn } from "@/lib/utils";
import { useSharedPrediction } from "./coach-prediction";
import { describeWall, FrontWall, FrontWallKey, FrontWallTable, showsHalo } from "./front-wall";
import { look } from "./look";
import { fieldClass, HonestyTag, mockNoteClass } from "./on-court-tag";
import { ThreeClockStrip } from "./three-clock-strip";
import { useAsync } from "./use-async";
import { mockClocks, parseClocks, parseWall, STANDARD_COURT, type ThreeClocks, type WallData } from "./wall-clocks";
import type { WhatIfMark } from "./what-if";
import { WhatIfPanel } from "./what-if-panel";
import "./swing-view.css";

type Load<T> = { kind: "ready"; value: T } | { kind: "none"; reason: string } | { kind: "offline" };

function detailOf(body: unknown): string | null {
  if (typeof body !== "object" || body === null) return null;
  const b = body as { detail?: unknown; error?: unknown };
  return typeof b.detail === "string" ? b.detail : typeof b.error === "string" ? b.error : null;
}

async function getJson(url: string): Promise<{ status: number; body: unknown } | null> {
  try {
    const res = await fetch(url, { cache: "no-store" });
    return { status: res.status, body: await res.json().catch(() => null) };
  } catch {
    return null;
  }
}

async function fetchWall(): Promise<Load<WallData>> {
  const res = await getJson("/api/measure/wall");
  if (!res || res.status === 502 || res.status === 504) return { kind: "offline" };
  if (res.status === 404) return { kind: "none", reason: "this copy of the service has no /measure/wall route yet: restart it from the latest code" };
  if (res.status !== 200) return { kind: "none", reason: detailOf(res.body) ?? `the service answered ${res.status}` };
  const wall = parseWall(res.body);
  return wall ? { kind: "ready", value: wall } : { kind: "none", reason: "the service's answer wasn't a front-wall table" };
}

async function fetchClocks(hitId: string): Promise<Load<ThreeClocks>> {
  const res = await getJson(`/api/measure/clocks/${encodeURIComponent(hitId)}`);
  if (!res || res.status === 502 || res.status === 504) return { kind: "offline" };
  if (res.status !== 200) return { kind: "none", reason: detailOf(res.body) ?? `the service answered ${res.status}` };
  const clocks = parseClocks(res.body);
  return clocks ? { kind: "ready", value: clocks } : { kind: "none", reason: "the service sent no lane that can be drawn" };
}

export function OnCourtPanel() {
  const [reload, setReload] = useState(0);
  const [chosen, setChosen] = useState<string | null>(null);
  // eslint-disable-next-line react-hooks/exhaustive-deps -- `reload` is the "check again" button: a new request
  const wallPromise = useMemo(() => fetchWall(), [reload]);
  const wallState = useAsync(wallPromise);
  const wallLoad = wallState.status === "ready" ? wallState.value : null;
  const wall = wallLoad?.kind === "ready" ? wallLoad.value : null;
  const shared = useSharedPrediction();
  const [whatIf, setWhatIf] = useState<WhatIfMark | null>(null);

  // The coach's prediction goes on this wall only when it was made on this session's hits.
  const prediction =
    shared && wall && (shared.session === wall.session || (shared.session === null && wall.hits.some((h) => h.hit_id === shared.prediction.hit_id)))
      ? shared.prediction
      : null;
  const otherSession = shared && wall && !prediction ? shared : null;

  const hits = useMemo(() => wall?.hits ?? [], [wall]);
  const hit = useMemo(() => {
    if (hits.length === 0) return null;
    if (chosen && hits.some((h) => h.hit_id === chosen)) return chosen;
    if (prediction && hits.some((h) => h.hit_id === prediction.hit_id)) return prediction.hit_id;
    return (hits.findLast((h) => h.wall_x_m !== null) ?? hits.findLast((h) => h.clean) ?? hits[hits.length - 1]).hit_id;
  }, [hits, chosen, prediction]);
  const blocks = useMemo(() => {
    const out = new Map<string, typeof hits>();
    for (const h of hits) out.set(h.block, [...(out.get(h.block) ?? []), h]);
    return [...out.entries()];
  }, [hits]);

  // eslint-disable-next-line react-hooks/exhaustive-deps -- `reload` asks again for the same hit
  const clocksPromise = useMemo(() => (hit ? fetchClocks(hit) : null), [hit, reload]);
  const clocksState = useAsync(clocksPromise);
  const clocksLoad = clocksState.status === "ready" ? clocksState.value : null;

  const offline = wallLoad?.kind === "offline";
  const court = wall?.court ?? STANDARD_COURT;
  const dataLabel = wall?.label ?? "MEASURED";

  let overlay: ReactNode = null;
  if (wallState.status === "loading" || wallState.status === "idle") overlay = <Note>Loading hits…</Note>;
  else if (offline) overlay = <Note title="No hits to draw">The measuring service isn&apos;t running.</Note>;
  else if (wallLoad?.kind === "none") overlay = <Note title="No hits to draw">The hit table couldn&apos;t be read.</Note>;
  else if (wall && wall.measured === 0) overlay = <Note title="Wall points not measured yet">{`0 of ${wall.hits.length} hits`}</Note>;

  return (
    <section aria-labelledby="on-court-heading" className="ghost-swing flex flex-col gap-5">
      <header className="flex flex-col gap-3">
        <div className="flex flex-wrap items-start justify-between gap-x-8 gap-y-3">
          <div className="flex min-w-0 flex-col gap-2.5">
            <p className={cn(look.label, "text-muted-foreground")}>Measured on court</p>
            <h2 id="on-court-heading" className="ghost-swing-display m-0 text-[26px] leading-[1.08] text-balance sm:text-[34px]">
              Where each ball struck the wall, and one hit on three clocks
            </h2>
          </div>
          {wall && (
            <div className="flex flex-wrap items-center gap-x-4 gap-y-1.5 sm:pt-1">
              {wall.mock && <HonestyTag label="MOCK DATA" />}
              <SessionTag session={wall.session} />
            </div>
          )}
        </div>
        <p className="max-w-3xl text-[15px] leading-relaxed text-pretty text-(--soft)">
          The picked hit is ringed on the wall, and its three clocks are drawn below it.
        </p>
      </header>

      {wall?.mock && (
        <p className={cn(mockNoteClass, "flex flex-wrap items-baseline gap-x-3 gap-y-1")}>
          <HonestyTag label="MOCK" />
          <span className="min-w-0 flex-1 basis-64">
            These hits are made up (the MOCK table the coach is built on), so every wall point here is MOCK. A real session replaces
            them as soon as measure.build writes its hit table.
          </span>
        </p>
      )}

      <div className="border">
        {/* The hit row: one picker drives the ring on the wall and the three clocks. */}
        <div className="flex flex-wrap items-end gap-x-6 gap-y-3 border-b px-4 py-4 sm:px-6">
          <label className="flex w-full min-w-0 flex-col gap-1.5 sm:w-auto">
            <span className={cn(look.label, "text-muted-foreground")}>Hit</span>
            <select
              value={hit ?? ""}
              onChange={(e) => setChosen(e.target.value)}
              disabled={hits.length === 0}
              className={cn(fieldClass, "sm:w-[22rem]")}
            >
              {hits.length === 0 && <option value="">{wallState.status === "ready" ? "No hits listed" : "Loading hits…"}</option>}
              {blocks.map(([block, list]) => (
                <optgroup key={block} label={block || "no block"}>
                  {list.map((h) => (
                    <option key={h.hit_id} value={h.hit_id}>
                      {h.hit_id}
                      {h.wall_x_m === null ? " (no wall point)" : h.src_wall_point === "hand" ? " (hand-clicked)" : ""}
                      {prediction?.hit_id === h.hit_id ? " · has a prediction" : ""}
                    </option>
                  ))}
                </optgroup>
              ))}
            </select>
          </label>
          <p className="min-w-0 flex-1 basis-56 pb-3 text-[12.5px] leading-snug text-pretty text-muted-foreground">
            {offline ? (
              <>
                The measuring service is not running. Start it from services/:{" "}
                <code className="font-mono text-foreground [overflow-wrap:anywhere]">python -m uvicorn pipeline.server:app --port 8000</code>
              </>
            ) : wallLoad?.kind === "none" ? (
              <>The hit table couldn&apos;t be read: {wallLoad.reason}.</>
            ) : wall ? (
              <span className="font-mono text-[12px] tabular-nums">
                <span className="text-foreground">{wall.measured}</span> of <span className="text-foreground">{wall.hits.length}</span> hits have a
                wall point
                {wall.hand_clicked > 0 ? ` (${wall.hand_clicked} hand-clicked)` : ""}.
              </span>
            ) : null}
          </p>
          <Button type="button" variant="outline" size="sm" onClick={() => setReload((n) => n + 1)}>
            <RefreshCw data-icon="inline-start" aria-hidden /> Check again
          </Button>
        </div>

        {/* The wall, with the what-if tool beside it from lg up so its marks move in view while it is dragged. */}
        <div className="grid grid-cols-1 lg:grid-cols-[minmax(0,7fr)_minmax(0,5fr)]">
          <figure
            className={cn(look.pad, "m-0 flex min-w-0 flex-col gap-4")}
            aria-labelledby="front-wall-title"
            aria-describedby="front-wall-summary"
          >
            <div className="flex flex-wrap items-center gap-x-4 gap-y-2">
              <h3 id="front-wall-title" className="m-0">
                <span className={cn(look.label, "text-foreground")}>Front wall, to scale</span>
              </h3>
              {wall && wall.measured > 0 && <HonestyTag label={dataLabel} />}
              {prediction && <HonestyTag label="PREDICTED" />}
            </div>
            <FrontWall court={court} hand={wall?.hand ?? "right"} target={wall?.target ?? null} hits={hits} selected={hit} prediction={prediction} overlay={overlay} whatIf={whatIf} />
            <p id="front-wall-summary" className="sr-only">
              {describeWall({ session: wall?.session ?? null, hits, selected: hit, target: wall?.target ?? null, prediction, dataLabel })}
            </p>
            <div className="flex flex-col gap-3 border-t pt-4">
              <FrontWallKey dataLabel={dataLabel} measured={wall?.measured ?? 0} handClicked={wall?.hand_clicked ?? 0} halo={showsHalo(hits)} targetLabel={wall?.target.label ?? null} prediction={prediction} whatIf={whatIf} />
              {wall && wall.measured === 0 && (
                <p className="text-[12.5px] leading-relaxed text-pretty text-muted-foreground">
                  No hit in this session has a wall point yet
                  {wall.why_not.length > 0 ? ` (${wall.why_not.map(([why, n]) => `${why}: ${n}`).join("; ")})` : ""}. The measuring code leaves
                  wall_x_m and wall_y_m empty until it finds the ball on the wall in the video. Points clicked by hand on the video show here as
                  hollow dots.
                </p>
              )}
              {prediction ? (
                <p className="text-[12.5px] leading-relaxed text-pretty text-muted-foreground">
                  The cyan ring is the coach&apos;s {prediction.via === "show" ? "show" : "simulate"} result for hit {prediction.hit_id}
                  {prediction.fix ? ` with ${prediction.fix}` : ""}: where the ball would strike with the fix, PREDICTED, not measured.
                  {shared?.recorded ? " It comes from a RECORDED run." : ""}
                </p>
              ) : otherSession ? (
                <p className="text-[12.5px] leading-relaxed text-pretty text-muted-foreground">
                  The coach&apos;s last prediction was made on session {otherSession.session ?? "(unknown)"}
                  {otherSession.recorded ? " in a RECORDED run" : ""}, not this one, so it isn&apos;t drawn here.
                </p>
              ) : (
                <p className="text-[12.5px] leading-relaxed text-pretty text-muted-foreground">
                  When the coach simulates a fix or shows one, the ghost&apos;s PREDICTED point appears here as a cyan ring with its range.
                </p>
              )}
              {wall && <FrontWallTable hits={hits} target={wall.target} prediction={prediction} dataLabel={dataLabel} />}
            </div>
          </figure>

          <div className={cn(look.pad, "min-w-0 border-t lg:border-t-0 lg:border-l")}>
            <WhatIfPanel session={wall?.session ?? null} reload={reload} onMark={setWhatIf} />
          </div>
        </div>

        <div className={cn(look.pad, "min-w-0 border-t")}>
          <ClocksBody hit={hit} load={clocksLoad} loading={clocksState.status === "loading"} wallReady={wall !== null} />
        </div>
      </div>
    </section>
  );
}

/** The session as a bracketed read-out; its id keeps its own case. */
function SessionTag({ session }: { session: string }) {
  return (
    <span className="font-mono text-[10.5px] leading-[1.3] font-medium tracking-[0.16em] whitespace-nowrap text-muted-foreground">
      <span className="opacity-55">[&nbsp;</span>
      <span className="uppercase">Session</span> <span className="tracking-[0.04em] text-(--soft)">{session}</span>
      <span className="opacity-55">&nbsp;]</span>
    </span>
  );
}

function Note({ title, children }: { title?: string; children: ReactNode }) {
  return (
    <div role="status" className="flex max-w-xs flex-col items-center gap-1.5 border border-dashed border-(--line-strong) bg-(--media) px-5 py-3.5 text-center">
      {title && <p className={cn(look.label, "text-foreground")}>{title}</p>}
      <p className="text-[12.5px] text-muted-foreground">{children}</p>
    </div>
  );
}

function ClocksBody({ hit, load, loading, wallReady }: { hit: string | null; load: Load<ThreeClocks> | null; loading: boolean; wallReady: boolean }) {
  // The page's own example, labelled MOCK, whenever no recording can be drawn for this hit.
  const example = useMemo(() => mockClocks(hit ?? "MOCK"), [hit]);
  if (loading) {
    return (
      <p role="status" className={cn(look.label, "py-6 text-muted-foreground")}>
        Reading hit {hit}&apos;s sound, frames and watch samples…
      </p>
    );
  }
  if (load?.kind === "ready") return <ThreeClockStrip data={load.value} />;
  const why =
    load?.kind === "none"
      ? load.reason
      : load?.kind === "offline"
        ? "the measuring service isn't running"
        : wallReady
          ? "no hit is picked"
          : "no hit table yet";
  return (
    <ThreeClockStrip
      data={example}
      notice={
        <p className={cn(mockNoteClass, "flex flex-wrap items-baseline gap-x-3 gap-y-1")}>
          <HonestyTag label="MOCK EXAMPLE" />
          <span className="min-w-0 flex-1 basis-64">
            Made-up numbers, shown only so the strip&apos;s layout can be seen. Not a measurement. Why: {why.replace(/\.$/, "")}.
          </span>
        </p>
      }
    />
  );
}
