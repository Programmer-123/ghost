"use client";

// "What if", under the front wall: pick a fix, drag its size, and watch the PREDICTED wall point and its range
// move on the wall above, beside the coach's own pick. The slider is a share of the room left inside the
// player's own range, so it can't ask for a swing the player has never played. Every number comes from the
// service (POST /api/whatif, services/model/whatif.py), which asks the coach's own fix finder for that fix at
// that size. It only reads: nothing here changes what the coach picks, logs a prediction or writes the
// trial log, and a blind or trial session is refused with the reason.

import { useEffect, useId, useMemo, useState, type CSSProperties, type ReactNode } from "react";
import { RotateCcw } from "lucide-react";
import { Button } from "@/components/ui/button";
import { cn } from "@/lib/utils";
import { words } from "./agent-events";
import { LabelTag } from "./agent-values";
import { useSharedFixChoice } from "./coach-prediction";
import { GHOST_COLOUR, YOU_COLOUR } from "./colours";
import { fmtM } from "./front-wall";
import { look } from "./look";
import type { Async } from "./use-async";
import {
  fetchOptions,
  fetchWhatIf,
  fixWords,
  formatAmount,
  markOf,
  pickKey,
  SHARE_MAX,
  SHARE_MIN,
  SHARE_STEP,
  sharePosition,
  sizeWords,
  type HitsPick,
  type WhatIfFix,
  type WhatIfMark,
  type WhatIfResult,
} from "./what-if";

const DEBOUNCE_MS = 160; // a dragged slider asks once it rests, not at every step
const THUMB_PX = 16; // the range thumb's width in swing-view.css
const cm0 = new Intl.NumberFormat("en-GB", { maximumFractionDigits: 0 });
const m2 = new Intl.NumberFormat("en-GB", { minimumFractionDigits: 2, maximumFractionDigits: 2 });

type Amount = { share: number } | { size: number };
type Query = { pick: HitsPick; fix: string; amount: Amount; key: string };

/** The value, once it has stayed the same for `ms`. */
function useDebounced<T>(value: T, ms: number): T {
  const [rested, setRested] = useState(value);
  useEffect(() => {
    const id = setTimeout(() => setRested(value), ms);
    return () => clearTimeout(id);
  }, [value, ms]);
  return rested;
}

/** use-async.ts's hook, which also keeps the last value that arrived while the next one loads. */
function useKept<T>(promise: Promise<T> | null): { state: Async<T>; last: T | null } {
  const [settled, setSettled] = useState<{ promise: Promise<T>; result: Async<T> } | null>(null);
  const [last, setLast] = useState<T | null>(null);
  useEffect(() => {
    if (!promise) return;
    let live = true;
    promise.then(
      (value) => {
        if (!live) return;
        setSettled({ promise, result: { status: "ready", value } });
        setLast(value);
      },
      (error: unknown) => {
        if (live) setSettled({ promise, result: { status: "error", message: error instanceof Error ? error.message : String(error) } });
      },
    );
    return () => {
      live = false;
    };
  }, [promise]);
  const state: Async<T> = !promise ? { status: "idle" } : settled?.promise === promise ? settled.result : { status: "loading" };
  return { state, last };
}

function sameHits(a: string[], b: string[]): boolean {
  return a.length === b.length && a.every((id, i) => id === b[i]);
}

export function WhatIfPanel({
  session,
  reload,
  onMark,
}: {
  /** The front wall's session: the coach's pick is used only when its run worked on this session. */
  session: string | null;
  /** The section's "Check again" counter: a new value asks the service again. */
  reload: number;
  /** The marks for the front wall above (null: nothing to draw). */
  onMark: (mark: WhatIfMark | null) => void;
}) {
  const id = useId();
  const shared = useSharedFixChoice();
  const coach = shared && session !== null && shared.session === session ? shared.choice : null;

  const [userPick, setUserPick] = useState<HitsPick | null>(null);
  const [userFix, setUserFix] = useState<string | null>(null);
  const [userShare, setUserShare] = useState<number | null>(null);

  const coachKey = coach ? coach.hit_ids.join(",") : "";
  const pick = useMemo<HitsPick>(() => {
    const coachHits: HitsPick | null = coachKey ? { kind: "ids", hit_ids: coachKey.split(",") } : null;
    if (userPick?.kind === "ids") return coachHits ?? { kind: "last" }; // "the coach's hits", while the coach has some
    return userPick ?? coachHits ?? { kind: "last" };
  }, [userPick, coachKey]);

  // eslint-disable-next-line react-hooks/exhaustive-deps -- `reload` is the "check again" button: a new request
  const optionsPromise = useMemo(() => fetchOptions(pick), [pick, reload]);
  const optionsKept = useKept(optionsPromise);
  // While other hits (or "Check again") load, the last answer stays on screen, so the controls keep their focus.
  const optionsFresh = optionsKept.state.status === "ready";
  const optionsLoad = optionsKept.state.status === "ready" ? optionsKept.state.value : optionsKept.last;
  const options = optionsLoad?.kind === "ready" ? optionsLoad.value : null;

  const available = useMemo(() => (options ? options.fixes.filter((f) => f.available) : []), [options]);
  const unavailable = options ? options.fixes.filter((f) => !f.available) : [];
  const fixOption: WhatIfFix | null =
    available.find((f) => f.fix === userFix) ?? available.find((f) => f.fix === coach?.fix) ?? available[0] ?? null;
  const fix = fixOption?.fix ?? null;

  // Where the slider starts: the coach's own size when it chose this fix and that size fits the room, else half the room.
  const coachSize =
    coach && fixOption && coach.fix === fixOption.fix && coach.size !== null && coach.unit === fixOption.unit && fixOption.room !== null && coach.size <= fixOption.room
      ? coach.size
      : null;
  const amountKey = userShare !== null ? `share:${userShare / 100}` : coachSize !== null ? `size:${coachSize}` : "share:0.5";
  const query = useMemo<Query | null>(() => {
    if (!fix || !optionsFresh) return null;
    const [kind, value] = amountKey.split(":");
    const amount: Amount = kind === "size" ? { size: Number(value) } : { share: Number(value) };
    return { pick, fix, amount, key: `${pickKey(pick)}|${fix}|${amountKey}` };
  }, [pick, fix, amountKey, optionsFresh]);
  const rested = useDebounced(query, DEBOUNCE_MS);

  // eslint-disable-next-line react-hooks/exhaustive-deps -- `reload` asks again for the same fix and size
  const resultPromise = useMemo(() => (rested ? fetchWhatIf(rested.pick, rested.fix, rested.amount) : null), [rested, reload]);
  const resultKept = useKept(resultPromise);
  const settledLoad = resultKept.state.status === "ready" ? resultKept.state.value : null;
  // The answer on screen belongs to the fix and hits picked now. While a newer size loads, the last one stays, faded.
  const waiting = !optionsFresh || (query !== null && (query.key !== rested?.key || resultKept.state.status === "loading"));
  const current = !waiting && settledLoad?.kind === "ready" ? settledLoad.value : null;
  const kept = resultKept.last?.kind === "ready" ? resultKept.last.value : null;
  const stale = current === null && kept !== null && options !== null && kept.fix === fix && sameHits(kept.hit_ids, options.hit_ids) ? kept : null;
  const result = current ?? stale;
  const failed = !waiting && settledLoad && settledLoad.kind !== "ready" ? settledLoad : null;

  const markKey = result && options?.session === session ? JSON.stringify(markOf(result, current === null)) : "";
  useEffect(() => {
    onMark(markKey ? (JSON.parse(markKey) as WhatIfMark) : null);
    return () => onMark(null);
  }, [markKey, onMark]);

  const position = userShare ?? (result ? sharePosition(result.change.share) : 50);
  const fill = (position - SHARE_MIN) / (SHARE_MAX - SHARE_MIN);
  const sliderStyle = { "--fill": `calc(${fill} * (100% - ${THUMB_PX}px) + ${THUMB_PX / 2}px)` } as CSSProperties;
  const changed = userPick !== null || userFix !== null || userShare !== null;
  const reset = () => {
    setUserPick(null);
    setUserFix(null);
    setUserShare(null);
  };

  const hitsValue = pick.kind === "ids" ? "coach" : `block:${pick.kind === "block" ? pick.block : (options?.block ?? "")}`;
  const onHits = (value: string) => {
    setUserPick(value === "coach" && coach ? { kind: "ids", hit_ids: coach.hit_ids } : { kind: "block", block: value.slice("block:".length) });
    setUserShare(null);
  };

  const sizeText = result ? sizeWords(result.fix, result.change.column, result.change.sign, result.change.size, result.change.unit) : null;
  const shareText = `${position}% of the room left in the player's own range`;
  const mock = options?.mock ?? result?.mock ?? false;
  const optionsStatus = optionsKept.state.status;

  return (
    <section aria-labelledby={`${id}-title`} className="flex flex-col gap-3 rounded-2xl border bg-(--media) p-3.5 sm:p-4">
      <header className="flex flex-wrap items-center gap-x-2.5 gap-y-1.5">
        <h4 id={`${id}-title`} className={cn(look.title, "text-[15px]")}>What if</h4>
        <LabelTag label="PREDICTED" />
        {mock && <LabelTag label="MOCK" />}
        {options && (
          <span className={cn(look.chip, "inline-flex items-center border text-muted-foreground")}>
            {options.learned ? "Learned model" : options.basis}
          </span>
        )}
        {changed && (
          <Button type="button" variant="outline" size="sm" className="ml-auto" onClick={reset}>
            <RotateCcw data-icon="inline-start" aria-hidden /> {coach ? "Back to the coach's pick" : "Start again"}
          </Button>
        )}
      </header>
      <p className="text-xs text-pretty text-muted-foreground">
        Drag a fix&apos;s size and watch where the ball would strike move on the wall above. It asks the same fix finder the coach
        uses, never changes the coach&apos;s pick and logs nothing.
      </p>

      {optionsLoad === null ? (
        <Note>{optionsStatus === "error" ? "The page couldn't ask the service." : "Asking which fixes can be explored…"}</Note>
      ) : optionsLoad.kind === "offline" ? (
        <Note title="The service isn't running">
          The slider needs the measuring service. Start it from services/:{" "}
          <code className="font-mono break-all">python -m uvicorn pipeline.server:app --port 8000</code>
        </Note>
      ) : optionsLoad.kind === "none" ? (
        <Note title="Nothing to explore">{sentence(optionsLoad.reason)}</Note>
      ) : optionsLoad.kind === "refused" ? (
        <Refused title={optionsLoad.refusal === "blind" ? "Off during the blind trials" : "The service refused"} why={optionsLoad.why}>
          {pick.kind === "ids" && optionsLoad.refusal === "hits" && (
            <Button type="button" variant="outline" size="sm" onClick={() => setUserPick({ kind: "last" })}>
              Use the last block instead
            </Button>
          )}
        </Refused>
      ) : options ? (
        <>
          {mock && (
            <p className="rounded-xl border border-dashed px-3 py-2 text-xs text-pretty text-muted-foreground">
              These hits are made up (the MOCK table), so the point they start from is MOCK and so is anything predicted from it.
            </p>
          )}
          <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
            <label className="flex min-w-0 flex-col gap-1 text-xs text-muted-foreground">
              Fix
              <select
                value={fix ?? ""}
                onChange={(e) => {
                  setUserFix(e.target.value);
                  setUserShare(null);
                }}
                disabled={available.length === 0}
                className={SELECT}
              >
                {available.length === 0 && <option value="">No fix can be explored</option>}
                {available.map((f) => (
                  <option key={f.fix} value={f.fix}>
                    {fixWords(f.fix)}
                    {coach?.fix === f.fix ? " · the coach's pick" : ""}
                  </option>
                ))}
              </select>
            </label>
            <label className="flex min-w-0 flex-col gap-1 text-xs text-muted-foreground">
              Hits
              <select value={hitsValue} onChange={(e) => onHits(e.target.value)} className={SELECT}>
                {coach && <option value="coach">The coach&apos;s hits ({coach.hit_ids.length})</option>}
                {options.blocks.map((b) => (
                  <option key={b.block} value={`block:${b.block}`}>
                    Block {b.block || "(no name)"} ({b.hits} {b.hits === 1 ? "hit" : "hits"})
                  </option>
                ))}
              </select>
            </label>
          </div>

          {fixOption && fix ? (
            <>
              <div className="flex flex-col gap-1">
                <div className="flex flex-wrap items-baseline justify-between gap-x-3 gap-y-0.5">
                  <label htmlFor={`${id}-size`} className={cn(look.label, "text-muted-foreground")}>
                    Size of the change
                  </label>
                  <output htmlFor={`${id}-size`} aria-live="off" className={cn("text-sm font-semibold", !current && "opacity-60")} style={{ color: GHOST_COLOUR }}>
                    {sizeText ? `${sizeText.charAt(0).toUpperCase()}${sizeText.slice(1)}` : "…"}
                  </output>
                </div>
                <input
                  id={`${id}-size`}
                  type="range"
                  className="ghost-swing-range"
                  style={sliderStyle}
                  min={SHARE_MIN}
                  max={SHARE_MAX}
                  step={SHARE_STEP}
                  value={position}
                  onChange={(e) => setUserShare(Number(e.target.value))}
                  aria-valuetext={`${shareText}${current && sizeText ? `: ${sizeText}` : ""}`}
                  aria-describedby={`${id}-room`}
                />
                <div className="flex justify-between gap-3 text-[11px] leading-tight text-muted-foreground">
                  <span>a small change</span>
                  <span className="text-right">the edge of the player&apos;s own range</span>
                </div>
                <p id={`${id}-room`} className="text-xs text-pretty text-muted-foreground">
                  {shareText}
                  {fixOption.room !== null && fixOption.unit && fixOption.own_range && fixOption.column
                    ? `: ${formatAmount(fixOption.room, fixOption.unit)} is left before ${words(fixOption.column)} leaves it (${rangeText(fixOption.own_range, fixOption.unit)}, the 10th to 90th percentile of the player's own hits). Arrow keys move it one step.`
                    : "."}
                </p>
              </div>

              <p role="status" className="sr-only">
                {current && sizeText ? `With ${sizeText}: PREDICTED ${gainText(current.gain_cm.middle)} to the target, range ${gainText(current.gain_cm.low)} to ${gainText(current.gain_cm.high)}.` : ""}
              </p>
              <div aria-busy={waiting} className="flex flex-col gap-2.5">
                {failed?.kind === "refused" ? (
                  <Refused title={failed.refusal === "range" ? "Outside the player's own range" : "The service refused"} why={failed.why} />
                ) : failed?.kind === "offline" ? (
                  <Note title="No prediction">The measuring service stopped answering.</Note>
                ) : failed?.kind === "none" ? (
                  <Note title="No prediction">{sentence(failed.reason)}</Note>
                ) : resultKept.state.status === "error" ? (
                  <Note title="No prediction">The page couldn&apos;t ask the service.</Note>
                ) : result ? (
                  <Numbers result={result} fresh={current !== null} />
                ) : (
                  <Note>Asking the fix finder…</Note>
                )}
              </div>
            </>
          ) : (
            <Note title="No fix can be explored on these hits">Each one&apos;s reason is listed below.</Note>
          )}

          {unavailable.length > 0 && (
            <details className="text-xs">
              <summary className="cursor-pointer text-muted-foreground hover:text-foreground">
                {unavailable.length} {unavailable.length === 1 ? "fix" : "fixes"} can&apos;t be explored on these hits
              </summary>
              <ul className="mt-1.5 flex flex-col gap-1 text-muted-foreground">
                {unavailable.map((f) => (
                  <li key={f.fix} className="text-pretty">
                    <span className="text-foreground">{fixWords(f.fix)}</span>: {f.why}
                  </li>
                ))}
              </ul>
            </details>
          )}
        </>
      ) : null}
    </section>
  );
}

const SELECT =
  "h-10 w-full min-w-0 rounded-full border bg-background px-3 text-sm text-foreground focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-ring disabled:opacity-60";

function sentence(reason: string): string {
  const text = reason.replace(/\.$/, "");
  return `${text.charAt(0).toUpperCase()}${text.slice(1)}.`;
}

/** The unit a hit-table column's name ends in (the contract in docs/showcase/SHOWCASE.md). */
function unitOf(column: string): string {
  if (column.endsWith("_mps")) return "m/s";
  if (column.endsWith("_dps")) return "deg/s";
  if (column.endsWith("_deg")) return "deg";
  return column.endsWith("_m") ? "m" : "";
}

function rangeText(range: [number, number], unit: string): string {
  return `${formatAmount(range[0], unit)} to ${formatAmount(range[1], unit)}`;
}

function Note({ title, children }: { title?: string; children: ReactNode }) {
  return (
    <div role="status" className="rounded-xl border border-dashed px-3 py-2.5">
      {title && <p className="text-sm font-medium text-foreground">{title}</p>}
      <p className="text-xs text-pretty text-muted-foreground">{children}</p>
    </div>
  );
}

/** A refusal, with the service's own reason. The reason opens with the fix's name in code, which the Fix menu
 *  above already shows in words, so that prefix is dropped. */
function Refused({ title, why, children }: { title: string; why: string; children?: ReactNode }) {
  return (
    <div role="status" className="flex flex-col items-start gap-2 rounded-xl border border-destructive/50 px-3 py-2.5">
      <p className="text-sm font-medium text-foreground">
        <span className="font-mono text-[10px] font-bold tracking-wider text-destructive">REFUSED</span> {title}
      </p>
      <p className="text-xs text-pretty text-muted-foreground">{sentence(why.replace(/^[a-z][a-z0-9_]*: /, ""))}</p>
      {children}
    </div>
  );
}

function gainText(cmCloser: number): string {
  const n = cm0.format(Math.abs(cmCloser));
  return cmCloser < 0 ? `${n} cm further away` : `${n} cm closer`;
}

function Numbers({ result, fresh }: { result: WhatIfResult; fresh: boolean }) {
  const { measured, predicted, gain_cm: gain, retest, change } = result;
  const rx = predicted.range.wall_x_m;
  const ry = predicted.range.wall_y_m;
  const also = Object.entries(change.also_changes);
  return (
    <div className={cn("flex flex-col gap-2.5", !fresh && "opacity-60")}>
      <dl className="flex flex-col divide-y rounded-xl border bg-(--panel) text-sm">
        <Row term={`These hits now (mean of ${measured.hits})`} tag={measured.label}>
          <span className={look.value} style={{ color: YOU_COLOUR }}>
            {fmtM(measured.wall_x_m)} across, {fmtM(measured.wall_y_m)} up
          </span>
          <span className="text-xs text-muted-foreground">{cm0.format(measured.miss_cm)} cm from the target on average</span>
        </Row>
        <Row term="With the fix" tag="PREDICTED">
          <span className={look.value} style={{ color: GHOST_COLOUR }}>
            {fmtM(predicted.wall_x_m)} across, {fmtM(predicted.wall_y_m)} up
          </span>
          <span className="text-xs text-muted-foreground">
            10th to 90th percentile: {m2.format(rx.p10)} to {m2.format(rx.p90)} m across, {m2.format(ry.p10)} to {m2.format(ry.p90)} m up
            (middle {m2.format(rx.p50)}, {m2.format(ry.p50)})
          </span>
        </Row>
        <Row term="Gain" tag="PREDICTED">
          <span className={cn(look.value, "font-semibold")} style={{ color: GHOST_COLOUR }}>
            {gainText(gain.middle)} to the target
          </span>
          <span className="text-xs text-muted-foreground">
            {result.learned ? "10th to 90th percentile" : "Lowest mean gain to 90th percentile"}: {gainText(gain.low)} to {gainText(gain.high)}
          </span>
        </Row>
      </dl>
      {retest && (
        <p className="text-xs text-pretty text-muted-foreground">
          A retest of {retest.balls_after} balls can tell {cm0.format(retest.detectable_cm)} cm from the noise of the balls (
          {retest.noise_label}). The low end of this gain is {retest.beats_noise ? "above" : "below"} that
          {retest.beats_noise ? "." : ", so a retest couldn't tell it from noise."}
        </p>
      )}
      <p className="text-xs text-pretty text-muted-foreground">
        <span className="text-foreground">How it was predicted:</span> {sentence(result.basis)}{" "}
        {result.learned ? (change.method ? `${sentence(change.method)} ` : "") : result.model ? `${sentence(result.model)} ` : ""}
        {predicted.range.basis ? `The range is ${predicted.range.basis}. ` : ""}
        {also.length > 0
          ? `The edit also moves ${also.map(([column, delta]) => `${words(column)} by ${formatAmount(delta, unitOf(column))}`).join(", ")}. `
          : ""}
        {result.left_out.length > 0 ? `${result.left_out.length} of ${result.hit_ids.length} hits were left out (${result.left_out[0].why}).` : ""}
      </p>
      <p className="flex flex-wrap items-center gap-x-4 gap-y-1 text-[11px] text-muted-foreground">
        <span className="inline-flex items-center gap-1.5">
          <span aria-hidden className="inline-block size-2.5 rounded-full" style={{ boxShadow: `inset 0 0 0 2px ${YOU_COLOUR}` }} />
          Ring with a cross: these hits&apos; mean point, {measured.label}
        </span>
        <span className="inline-flex items-center gap-1.5">
          <span aria-hidden className="inline-block size-2 rotate-45" style={{ background: GHOST_COLOUR }} />
          Diamond: with the fix, PREDICTED
        </span>
        <span className="inline-flex items-center gap-1.5">
          <span aria-hidden className="inline-block h-2.5 w-4 rounded-[3px] border" style={{ background: `${GHOST_COLOUR}38`, borderColor: GHOST_COLOUR }} />
          Box: its range, PREDICTED
        </span>
      </p>
    </div>
  );
}

function Row({ term, tag, children }: { term: string; tag: string; children: ReactNode }) {
  return (
    <div className="flex flex-col gap-1 px-3 py-2.5 sm:grid sm:grid-cols-[9.5rem_1fr_auto] sm:items-start sm:gap-3">
      <dt className="text-xs text-muted-foreground sm:pt-0.5">{term}</dt>
      <dd className="flex min-w-0 flex-col gap-0.5">{children}</dd>
      <dd className="sm:pt-0.5">
        <LabelTag label={tag} />
      </dd>
    </div>
  );
}
