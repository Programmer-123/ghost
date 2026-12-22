"use client";

// Body check: two videos of the same player, before and after a fix, read on this phone. Each hit in a video is found by
// its sound and the body measured at the moment of the hit; the page shows the two swings lined up at contact, the
// few numbers that changed by more than the player's own swings vary, and, for a player with counts, the count beside
// them. It says what moved. It never says the change made the count go up, or that the fix made the change.

import { useEffect, useId, useMemo, useRef, useState, type ReactNode } from "react";
import { ArrowLeft, Video, X } from "lucide-react";
import { Segment, Segments, Summary as Disclosure, Tag } from "@/components/ghost/blocks";
import { Button } from "@/components/ghost/controls";
import { mono } from "@/components/ghost/mono";
import { cn } from "@/lib/utils";
import { turnBetween, type Box, type Grey } from "../filming/level";
import { GHOST_COLOUR, YOU_COLOUR } from "../ghost/colours";
import { useWakeLock } from "../ghost/target/on-court";
import { BONES, DRAWN, asksWay, bodyOf, lineUp, numberOf, readBefore, shownOf, withWay, type Body } from "./body";
import { FEWEST, NOT_ALIKE, WHY_NOT_CALLED, compare, moved, notAlike, show, wordFor, type Change } from "./compare";
import { DOWNLOAD_MB, isReady } from "./files";
import { ENOUGH, METRICS, NEVER, metric, whyNot, type Hand, type MetricId, type Pose, type Summary, type Told } from "./measure";
import { LOOSE, cutShort, dropBodies, getBody, markReading, putBody, type Kept, type Side } from "./store";
import { ClipError, Stopped, closeTracker, readClip, type Clip, type Step } from "./tracker";
import { TROUBLE } from "./trouble";

const DISPLAY = "ghost-swing-display";
const COLOUR: Record<Side, string> = { before: YOU_COLOUR, after: GHOST_COLOUR };
const NAME: Record<Side, string> = { before: "Before", after: "After" };

function Label({ className, ...props }: React.ComponentProps<"span">) {
  return <span {...props} className={cn(mono.label, "text-muted-foreground", className)} />;
}

/** The honesty line every body number sits under. */
export const MeasuredTag = () => <Tag tone="you">MEASURED FROM VIDEO</Tag>;
/** Shown until the body check has been tried on real phones and players. */
export const TestingTag = () => <Tag>NEW · BEING TESTED</Tag>;

type Props = {
  /** Whose: a player's plan id, or the loose compare. */
  id: string;
  /** The playing hand, when the plan knows it. */
  hand?: Hand;
  title: string;
  back: { href: string; label: string };
  /** The count before and after, when the player has both, to set beside the swing. */
  counts?: Counts | null;
  /** Shown under the title. */
  children?: ReactNode;
};

/** The two counts as words, whether they moved by more than luck usually gives (`verdict` in plan.ts), and when the second
 *  was counted, ms since 1970. */
export type Counts = { before: string; after: string; moved: boolean; at: number };

export function SwingCheck({ id, hand: known, title, back, counts, children }: Props) {
  const [hand, setHand] = useState<Hand>(known ?? "right");
  const [kept, setKept] = useState<Record<Side, Kept | null> | null>(null);
  const [reads, setReads] = useState(0);
  const [cleared, setCleared] = useState(0);
  const [sure, setSure] = useState(false);
  /** The sides that were still being read when the coach last left this screen, or the phone closed it. */
  const [cut, setCut] = useState<Side[]>([]);
  useEffect(() => {
    let live = true;
    void Promise.all([getBody(id, "before"), getBody(id, "after")]).then(([before, after]) => {
      if (!live) return;
      setCut(cutShort(id));
      setKept({ before, after });
    });
    return () => {
      live = false;
    };
  }, [id]);
  useEffect(() => closeTracker, []); // leaving gives the tracker's memory back
  if (!kept) return null;
  const set = (side: Side, k: Kept) => {
    setKept((s) => (s ? { ...s, [side]: k } : s));
    setReads((n) => n + 1);
    void putBody(id, side, k);
  };
  const clear = () => {
    if (!sure) return setSure(true);
    setSure(false);
    setKept({ before: null, after: null });
    setCleared(cleared + 1);
    setCut([]);
    (["before", "after"] as const).forEach((side) => markReading(id, side, false));
    void dropBodies([id]);
  };
  const both = kept.before && kept.after ? { before: kept.before, after: kept.after } : null;
  return (
    <div className="mx-auto flex w-full max-w-[1240px] flex-1 flex-col gap-8 px-(--ghost-gutter) pt-2 pb-14">
      <header className="flex flex-col gap-3">
        <a href={back.href} className="ghost-inlineLink self-start">
          <ArrowLeft aria-hidden className="size-4" /> {back.label}
        </a>
        <h1 className={cn(DISPLAY, "text-[clamp(34px,9.4vw,56px)] leading-none text-balance")}>{title}</h1>
        <p className="flex flex-wrap items-center gap-2 text-[14px] leading-relaxed text-(--soft)">
          <TestingTag /> Checked on one player and a research set so far, not yet on a real phone.
        </p>
        {children}
        {!known && (
          <Segments aria-label="Which hand they play with" className="max-w-xs [&>*]:flex-1">
            {(["right", "left"] as const).map((h) => (
              <Segment key={h} pressed={hand === h} onClick={() => setHand(h)}>
                {h === "right" ? "Right-handed" : "Left-handed"}
              </Segment>
            ))}
          </Segments>
        )}
      </header>

      {both && <Changes before={both.before} after={both.after} counts={counts ?? null} />}

      <DownloadNote reads={reads} />
      <div className="grid grid-cols-[minmax(0,1fr)] gap-10 md:grid-cols-2 md:gap-x-14">
        {(["before", "after"] as const).map((side) => (
          <ClipSide key={`${id}:${side}:${cleared}`} side={side} hand={hand} kept={kept[side]} cut={cut.includes(side)} onReading={(on) => markReading(id, side, on)} onKept={(k) => set(side, k)} />
        ))}
      </div>
      {/* A player's are cleared by removing the player. These belong to nobody, so they need a way out of their own. */}
      {id === LOOSE && (kept.before || kept.after) && (
        <button type="button" onClick={clear} onBlur={() => setSure(false)} className="ghost-inlineLink self-start">
          {sure ? "Tap again to clear" : both ? "Clear these two swings" : "Clear this swing"}
        </button>
      )}

      <HowItWorks />
    </div>
  );
}

/** Said before a download this big, until the phone has it. `reads` is how many clips have been read on this visit. */
function DownloadNote({ reads }: { reads: number }) {
  const [ready, setReady] = useState(true);
  useEffect(() => {
    let live = true;
    void isReady().then((now) => live && setReady(now));
    return () => {
      live = false;
    };
  }, [reads]);
  if (ready) return null;
  return (
    <p className="text-[15px] leading-relaxed text-(--soft)">
      {/* A clip has been read and the tracker still isn't here: a private window, or a phone with no room. */}
      {reads ? `This browser isn't keeping the body tracker, so it downloads about ${DOWNLOAD_MB} MB again each time.` : `The first time, this downloads about ${DOWNLOAD_MB} MB.`} Use Wi-Fi if you can.
    </p>
  );
}

// ---- one video ------------------------------------------------------------------------------------------------------

const mb = (bytes: number) => Math.round(bytes / 1e6);
function stepWords(s: Step | null): string {
  if (!s) return "Starting";
  if (s.stage === "wait") return "Waiting for the other video";
  if (s.stage === "listen") return "Finding each hit by its sound";
  if (s.stage === "load") return `Downloading the body tracker: ${mb(s.got)} of ${mb(s.of)} MB`;
  if (s.stage === "start") return "Starting the body tracker";
  return s.stage === "read" ? `Reading swing ${s.hit} of ${s.of}` : "Nearly done";
}

type SideProps = { side: Side; hand: Hand; kept: Kept | null; cut: boolean; onReading: (on: boolean) => void; onKept: (k: Kept) => void };
function ClipSide({ side, hand, kept, cut, onReading, onKept }: SideProps) {
  const [step, setStep] = useState<Step | null>(null);
  /** The clip being read, which this stops. */
  const [run, setRun] = useState<AbortController | null>(null);
  const [trouble, setTrouble] = useState<string | null>(cut ? TROUBLE["cut-short"] : null);
  const input = useRef<HTMLInputElement>(null);
  const inputId = useId();
  const busy = run !== null;
  useEffect(() => () => run?.abort(), [run]); // leaving the page, or stopping, stops the reading
  useWakeLock(busy); // a phone left to itself locks before the swings are read
  const open = async (file: File | undefined) => {
    if (!file) return;
    const mine = new AbortController();
    setRun(mine);
    onReading(true);
    setTrouble(null);
    setStep(null);
    const measure = (c: Clip, poses: Pose[]) => bodyOf(poses, c.hits, hand, c.aspect, c.fps, c.byHand);
    try {
      const clip = await readClip(file, setStep, { hand, stop: mine.signal, draw: (c) => (c.heldBack ? null : (measure(c, c.poses).shown?.t ?? c.hits[0])) });
      if (clip.heldBack) throw new ClipError("others");
      // Every number is from the pictures the numbers need. The rest, read round one swing, only draw that swing.
      const body = measure(clip, clip.poses), { shown } = measure(clip, clip.played);
      onKept({ body: shown?.t === body.shown?.t ? { ...body, shown } : body, frame: clip.frame!, left: clip.leftOut.length });
      onReading(false);
    } catch (e) {
      // Stopped by the button, or by leaving, which is said when they come back.
      if (!(e instanceof Stopped)) {
        onReading(false);
        setTrouble(TROUBLE[e instanceof ClipError ? e.why : "stopped"]);
      }
    } finally {
      setRun((now) => (now === mine ? null : now));
      if (input.current) input.current.value = "";
    }
  };
  return (
    <section className="flex min-w-0 flex-col gap-4" aria-labelledby={`${inputId}-h`}>
      <div className="flex items-baseline justify-between gap-3 border-b pb-2">
        <h2 id={`${inputId}-h`} className="text-[21px] leading-tight" style={{ color: COLOUR[side] }}>
          {NAME[side]}
        </h2>
        {kept && <Label>{swingsWords(kept.body)}</Label>}
      </div>
      <input ref={input} id={inputId} type="file" accept="video/*" className="sr-only" tabIndex={-1} aria-hidden onChange={(e) => void open(e.target.files?.[0])} />
      {kept && !busy && <Swing kept={kept} side={side} onTold={(told) => onKept({ ...kept, body: withWay(kept.body, told) })} />}
      {kept && !busy && !!kept.left && (
        <p className="text-[15px] leading-relaxed text-(--soft)">
          {kept.left === 1 ? "1 swing was" : `${kept.left} swings were`} left out, because the tracker may have followed somebody else. Keep everyone but the player out of the picture.
        </p>
      )}
      {busy && (
        <div className="grid aspect-4/5 place-content-center gap-3 border px-6 text-center">
          <Label role="status">{stepWords(step)}</Label>
          <p className="text-[14px] leading-relaxed text-(--soft)">Keep this page open. If the phone locks, it carries on when you&apos;re back.</p>
        </div>
      )}
      {!kept && !busy && (
        <p className="text-[15px] leading-relaxed text-(--soft)">
          {side === "before" ? "Their video from before the fix." : "Their video since, filmed from the same spot as the first."} Film about ten swings from the side, at normal speed and not in slow motion. Up to {12} hits are measured.
        </p>
      )}
      {kept && !busy && !kept.body.view && kept.body.swings.length > 0 && <p className="text-[15px] leading-relaxed text-(--soft)">Open this video again to compare it. It was read before the page checked where a video was filmed from.</p>}
      {trouble && (
        <p role="alert" className="text-[15px] leading-relaxed text-destructive">
          {trouble}
        </p>
      )}
      {busy ? (
        <Button type="button" variant="outline" onClick={() => { onReading(false); run.abort(); }} className="h-14 max-sm:w-full sm:self-start sm:px-7!">
          <X aria-hidden /> Stop
        </Button>
      ) : (
        <Button type="button" variant={kept ? "outline" : "default"} onClick={() => input.current?.click()} className="h-14 max-sm:w-full sm:self-start sm:px-7!">
          <Video aria-hidden /> {kept ? "Use another video" : `Open the ${side} video`}
        </Button>
      )}
    </section>
  );
}

const swingsWords = (b: Body) => (b.byHand ? "1 swing" : `${b.swings.length} ${b.swings.length === 1 ? "swing" : "swings"}`);

const FILM_IT = "Film from the side, so the hit goes across the picture, with the whole body in it and in good light.";

/** The numbers a video doesn't have, each with its reason. */
const Unread = ({ them }: { them: readonly Summary[] }) =>
  them.map((s) => (
    <div key={s.id} className="flex flex-col gap-1 border-b py-2.5 text-[15px]">
      <dt className="text-(--soft)">{metric(s.id).name}</dt>
      <dd className="text-[13.5px] leading-relaxed text-muted-foreground">Not shown: {whyNot(s.id, s.why ?? "unseen")}.</dd>
    </div>
  ));

/** The frame the numbers sit closest to, with the body drawn on it, and the clip's numbers. */
function Swing({ kept, side, onTold }: { kept: Kept; side: Side; onTold: (told: Told) => void }) {
  const url = useMemo(() => URL.createObjectURL(kept.frame), [kept.frame]);
  useEffect(() => () => URL.revokeObjectURL(url), [url]);
  const { body } = kept;
  const shown = shownOf(body);
  // What couldn't be read, and why. While the page is still asking which way they were hitting, the question says it.
  const missing = METRICS.flatMap((m) => numberOf(body, m.id) ?? []).filter((s) => s.middle === null && s.why && !(s.why === "way" && !body.told && asksWay(body)));
  // Too few swings for a clip's number: each swing's own is shown, and nothing is compared.
  const few = body.swings.length < ENOUGH.swings ? body.summary.filter((s) => s.values.length && METRICS.some((m) => m.id === s.id)) : [];
  return (
    <div className="flex flex-col gap-4">
      <figure className="relative border">
        {/* eslint-disable-next-line @next/next/no-img-element -- a frame from a video on this phone */}
        <img src={url} alt={`The ${side} swing at the hit, with the body the tracker found drawn on it`} className="block w-full" />
        {body.shown && (
          <svg aria-hidden viewBox={`0 0 ${body.aspect} 1`} preserveAspectRatio="none" className="absolute inset-0 size-full">
            {BONES.map(([a, b]) => {
              const p = body.shown!.points;
              if (p[a].v < DRAWN || p[b].v < DRAWN) return null;
              return <line key={`${a}-${b}`} x1={p[a].x * body.aspect} y1={p[a].y} x2={p[b].x * body.aspect} y2={p[b].y} stroke={COLOUR[side]} strokeWidth={0.004} strokeLinecap="round" />;
            })}
          </svg>
        )}
      </figure>
      {asksWay(body) && <WhichWay told={body.told} onTold={onTold} />}
      {shown.length ? (
        <dl className="flex flex-col">
          {shown.map((s) => (
            <div key={s.id} className="flex items-baseline justify-between gap-4 border-b py-2.5 text-[15px]">
              <dt className="text-(--soft)">{metric(s.id).name}</dt>
              <dd className={cn(mono.value, "shrink-0")}>
                {show(s.id, s.middle!)}
                {s.spread !== null && s.read > 1 && <span className="text-muted-foreground"> ± {show(s.id, s.spread)}</span>}
              </dd>
            </div>
          ))}
          <Unread them={missing} />
          <AsSeen ids={shown.map((s) => s.id)} className="pt-3" />
        </dl>
      ) : few.length ? (
        <div className="flex flex-col gap-3">
          <dl className="flex flex-col">
            {few.map((s) => (
              <div key={s.id} className="flex items-baseline justify-between gap-4 border-b py-2.5 text-[15px]">
                <dt className="text-(--soft)">{metric(s.id).name}</dt>
                <dd className={cn(mono.value, "shrink-0")}>{s.values.map((v) => show(s.id, v)).join(" · ")}</dd>
              </div>
            ))}
          </dl>
          <p className="text-[14px] leading-relaxed text-(--soft)">{body.swings.length === 1 ? "One swing, as it was read." : "Each swing, as it was read."} It takes at least {ENOUGH.swings} swings for a video&apos;s number, and {FEWEST} in each video to call a change.</p>
        </div>
      ) : body.swings.length >= ENOUGH.swings && missing.length ? (
        <div className="flex flex-col gap-3">
          <dl className="flex flex-col">
            <Unread them={missing} />
          </dl>
          {/* Only what a better video would fix is put down to the filming. */}
          {missing.some((s) => s.why === "unseen" || s.why === "plane" || s.why === "view" || s.why === "wobble") && <p className="text-[15px] leading-relaxed text-(--soft)">{FILM_IT}</p>}
        </div>
      ) : (
        <p className="text-[15px] leading-relaxed text-(--soft)">
          {body.swings.length < ENOUGH.swings
            ? `Too few swings to give a number: ${body.swings.length} could be read. It takes ${ENOUGH.swings}, and at least ${FEWEST} in each video to call a change. About ten is right.`
            : `Nothing could be read clearly from this video. ${FILM_IT}`}
        </p>
      )}
    </div>
  );
}

const WAYS: readonly [Told, string][] = [["left", "Left"], ["right", "Right"], ["neither", "Towards or away from the camera"]];
/** Asked when the pictures don't show it plainly. It says which leg is in front, so only the knee hangs on it. */
function WhichWay({ told, onTold }: { told?: Told; onTold: (told: Told) => void }) {
  return (
    <div className="flex flex-col gap-3 border p-4">
      <p className="text-[15px] leading-relaxed">Which way were they hitting?</p>
      {/* Left and right side by side, and the long answer on a row of its own. */}
      <Segments aria-label="Which way they were hitting" className="flex-wrap [&>*]:flex-1 [&>:last-child]:-mt-px [&>:last-child]:ml-0! [&>:last-child]:basis-full">
        {WAYS.map(([way, words]) => (
          <Segment key={way} pressed={told === way} onClick={() => onTold(way)} className="py-2 text-center whitespace-normal!">
            {words}
          </Segment>
        ))}
      </Segments>
      <p className="text-[13.5px] leading-relaxed text-muted-foreground">
        {told ? "Your answer is used for every swing in this video. Tap another to change it." : "Left or right as you see it in this picture. The page couldn't tell, and it needs it to know which leg is in front, for the knee."}
      </p>
    </div>
  );
}

/** What the numbers are and aren't, beside them. */
function AsSeen({ ids, className }: { ids: readonly MetricId[]; className?: string }) {
  if (!ids.length) return null;
  return (
    <p className={cn("text-[13.5px] leading-relaxed text-muted-foreground", className)}>
      As this camera sees {ids.length > 1 ? "them" : "it"}, for comparing two videos filmed from the same spot. {ids.includes("knee") && "The knee is a coarse number, and usually reads a little straighter than it really is."}
    </p>
  );
}

// ---- the two together -----------------------------------------------------------------------------------------------

/** A kept frame in greys, no bigger than turnBetween looks at. */
async function greyOf(frame: Blob): Promise<Grey> {
  const picture = await createImageBitmap(frame), scale = Math.min(1, 640 / Math.max(picture.width, picture.height));
  const c = document.createElement("canvas");
  c.width = Math.round(picture.width * scale);
  c.height = Math.round(picture.height * scale);
  const g = c.getContext("2d", { willReadFrequently: true })!;
  g.drawImage(picture, 0, 0, c.width, c.height);
  picture.close();
  const { data } = g.getImageData(0, 0, c.width, c.height), grey = new Uint8Array(c.width * c.height);
  for (let i = 0; i < grey.length; i += 1) grey[i] = 0.3 * data[4 * i] + 0.59 * data[4 * i + 1] + 0.11 * data[4 * i + 2];
  return { width: c.width, height: c.height, data: grey };
}
/** Where the player is in their kept frame, and a little round them: they move between the videos, so they say nothing about the phone. */
function boxOf(b: Body): Box | null {
  const seen = b.shown?.points.filter((p) => p.v >= DRAWN) ?? [];
  if (!seen.length) return null;
  const x = seen.map((p) => p.x), y = seen.map((p) => p.y), more = 0.05;
  return { x0: Math.min(...x) - more, y0: Math.min(...y) - more, x1: Math.max(...x) + more, y1: Math.max(...y) + more };
}
/** Degrees the scene is turned in the second video against the first, clockwise +, from what is behind the player. Null when that can't be told, undefined while it's being worked out. */
function useTilt(before: Kept, after: Kept): number | null | undefined {
  const [found, setFound] = useState<{ before: Kept; after: Kept; tilt: number | null } | null>(null);
  useEffect(() => {
    let live = true;
    const tell = (tilt: number | null) => live && setFound({ before, after, tilt });
    Promise.all([greyOf(before.frame), greyOf(after.frame)])
      .then(([a, b]) => tell(turnBetween(a, b, { first: boxOf(before.body), second: boxOf(after.body) })?.turn ?? null))
      .catch(() => tell(null));
    return () => {
      live = false;
    };
  }, [before, after]);
  return found?.before === before && found.after === after ? found.tilt : undefined;
}

function Changes({ before: b, after: a, counts }: { before: Kept; after: Kept; counts: Counts | null }) {
  const tilt = useTilt(b, a);
  // Held for the moment it takes, so a change never shows up on a page that had just said there was none.
  return tilt === undefined ? <p role="status" className="ghost-hud p-6 text-[15px] text-(--soft) sm:p-10">Comparing the two videos</p> : <Compared before={b.body} after={a.body} tilt={tilt} counts={counts} />;
}

function Compared({ before, after, tilt, counts }: { before: Body; after: Body; tilt: number | null; counts: Counts | null }) {
  const changes = useMemo(() => compare(before, after, tilt), [before, after, tilt]);
  // Filmed from different places, say: the numbers are shown and nothing is compared, not even the two drawings.
  const unlike = notAlike(before, after);
  const real = changes.filter((c) => c.real);
  const quiet = changes.filter((c) => !c.real);
  const missing = METRICS.filter((m) => !changes.some((c) => c.id === m.id));
  const swings = Math.min(before.swings.length, after.swings.length);
  // The video stays when another re-test is counted, so the count beside it can be from a later visit.
  const newer = counts !== null && readBefore(after, counts.at);
  const few = swings < ENOUGH.swings || (changes.length > 0 && changes.every((c) => c.why === "few"));
  return (
    <section className="ghost-hud flex flex-col gap-8 p-6 sm:p-10" aria-label="What changed">
      <div className={cn("grid grid-cols-[minmax(0,1fr)] gap-8", !unlike && "lg:grid-cols-[minmax(0,1fr)_minmax(0,1.2fr)] lg:gap-14")}>
        {!unlike && <LinedUp before={before} after={after} tilt={tilt ?? 0} />}
        <div className="flex flex-col gap-6">
          <div className="flex flex-wrap items-center gap-3">
            <Label>What changed at the hit</Label>
            <MeasuredTag />
          </div>
          {real.length ? (
            <ul className="flex flex-col gap-5">
              {real.slice(0, 3).map((c) => (
                <BigChange key={c.id} c={c} />
              ))}
              <AsSeen ids={real.slice(0, 3).map((c) => c.id)} />
            </ul>
          ) : (
            <p className="text-[17px] leading-relaxed text-pretty">
              {unlike ? NOT_ALIKE[unlike] : few ? "Too few swings to say what changed." : changes.length ? "Nothing changed by enough to be sure of." : "No number could be read in both videos, so there's nothing to compare."}
            </p>
          )}
          {counts && (
            <div className="flex flex-col gap-2 border-t pt-5">
              <Label>Their count, same target</Label>
              <p className={cn(mono.value, "text-[22px]")}>
                <span style={{ color: YOU_COLOUR }}>{counts.before}</span> → <span style={{ color: GHOST_COLOUR }}>{counts.after}</span>
              </p>
              <p className="text-[14px] leading-relaxed text-(--soft)">
                {newer ? "This count is newer than the after video, so the two don't belong together. Open their newest video below to compare." : !real.length ? "The count is from your taps; the swing numbers are from the videos." : counts.moved ? "The swing changed and so did the count. That's worth showing them, but it doesn't prove one caused the other." : "The swing changed. The count hasn't clearly moved."}
              </p>
            </div>
          )}
          {few && !unlike && <p className="text-[14px] leading-relaxed text-(--soft)">Each video needs at least {FEWEST} swings that can be read before a change is called, because swings differ from each other anyway. Film about ten each time.</p>}
        </div>
      </div>
      <details className="border-t">
        <Disclosure>Every number, both videos</Disclosure>
        <div className="flex flex-col pb-2">
          {[...real.slice(3), ...quiet].map((c) => (
            <Row key={c.id} c={c} compared={!unlike && c.why !== "tilt"} />
          ))}
          {missing.map((m) => {
            const why = numberOf(after, m.id)?.why ?? numberOf(before, m.id)?.why ?? "unseen";
            return (
              <div key={m.id} className="flex flex-col gap-1 border-b py-3 text-[15px]">
                <span>{m.name}</span>
                <span className="text-[13.5px] leading-relaxed text-muted-foreground">Not shown: {unlike === "old" ? "one of these videos was read by an older version of the page" : swings < ENOUGH.swings ? `it takes at least ${ENOUGH.swings} swings in each video` : whyNot(m.id, why)}.</span>
              </div>
            );
          })}
        </div>
      </details>
    </section>
  );
}

function BigChange({ c }: { c: Change }) {
  const m = metric(c.id);
  return (
    <li className="flex flex-col gap-1">
      <span className="text-[15px] text-(--soft)">{m.name}</span>
      <span className="flex flex-wrap items-baseline gap-x-4 gap-y-1">
        <span className={cn(DISPLAY, "text-[clamp(34px,9vw,52px)] leading-none")}>
          <span style={{ color: YOU_COLOUR }}>{show(c.id, c.before)}</span>
          <span className="text-muted-foreground"> → </span>
          <span style={{ color: GHOST_COLOUR }}>{show(c.id, c.after)}</span>
        </span>
        <span className="text-[16px]">{wordFor(c)}</span>
      </span>
      <Tipped c={c} />
    </li>
  );
}

/** Says so when a number isn't quite the one under the second video, because the phone's tip was taken off it. */
function Tipped({ c }: { c: Change }) {
  const by = Math.round(Math.abs(c.tilt ?? 0));
  return by ? <span className="text-[13.5px] text-muted-foreground">corrected for the phone, which was tipped {by}° between the two videos</span> : null;
}

function Row({ c, compared }: { c: Change; compared: boolean }) {
  return (
    <div className="flex items-baseline justify-between gap-4 border-b py-3 text-[15px]">
      <span className="flex flex-col">
        <span>{metric(c.id).name}</span>
        <span className="text-[13.5px] text-muted-foreground">{c.real ? wordFor(c) : WHY_NOT_CALLED[c.why ?? "small"]}</span>
        <Tipped c={c} />
      </span>
      <span className={cn(mono.value, "shrink-0 text-right")}>
        {show(c.id, c.before)} {compared ? "→" : "and"} {show(c.id, c.after)}
        {compared && <span className="text-muted-foreground"> ({moved(c)})</span>}
      </span>
    </div>
  );
}

/** The two bodies at the hit, hips on top of each other and the same size, facing the same way. */
function LinedUp({ before, after, tilt }: { before: Body; after: Body; tilt: number }) {
  // Turned to face right only when both videos show which way that is. They see the player from the same place, so as
  // filmed they face the same way anyway.
  const told = [before, after].every((b) => b.shown?.forward);
  const bodies = ([["before", before], ["after", after]] as const).flatMap(([side, b]) => (b.shown ? [{ side, pts: lineUp(b.shown.points, b.aspect, told ? b.shown.forward : 0, side === "after" ? tilt : 0) }] : []));
  if (!bodies.length) return null;
  const all = bodies.flatMap((b) => b.pts.filter((_, i) => BONES.some(([x, y]) => x === i || y === i)));
  const pad = 0.4;
  const minX = Math.min(...all.map((p) => p.x)) - pad, maxX = Math.max(...all.map((p) => p.x)) + pad;
  const minY = Math.min(...all.map((p) => p.y)) - pad, maxY = Math.max(...all.map((p) => p.y)) + pad;
  return (
    <figure className="flex flex-col gap-3">
      <svg role="img" aria-label="The two swings at the hit, laid over each other: before in orange, after in cyan" viewBox={`${minX} ${-maxY} ${maxX - minX} ${maxY - minY}`} className="aspect-4/5 w-full border">
        {bodies.map(({ side, pts }) =>
          // A part the tracker couldn't see at the hit isn't drawn, rather than drawn where it guessed.
          BONES.filter(([a, b]) => pts[a].v >= DRAWN && pts[b].v >= DRAWN).map(([a, b]) => (
            <line key={`${side}-${a}-${b}`} x1={pts[a].x} y1={-pts[a].y} x2={pts[b].x} y2={-pts[b].y} stroke={COLOUR[side]} strokeWidth={0.016} strokeLinecap="round" opacity={side === "before" ? 0.9 : 1} />
          )),
        )}
      </svg>
      <figcaption className="flex flex-wrap gap-x-5 gap-y-1 text-[13.5px] text-(--soft)">
        <span><span style={{ color: YOU_COLOUR }}>—</span> before</span>
        <span><span style={{ color: GHOST_COLOUR }}>—</span> after</span>
        <span>At the hit, hips lined up, same size{told ? ", facing right" : ""}. Parts the tracker couldn&apos;t see aren&apos;t drawn.</span>
      </figcaption>
    </figure>
  );
}

function HowItWorks() {
  return (
    <details className="border-t">
      <Disclosure>How this is measured</Disclosure>
      <div className="flex max-w-[68ch] flex-col gap-3 pb-4 text-[15px] leading-relaxed text-(--soft)">
        <p>Each hit is found by its sound. A body tracker made by Google runs on this phone and finds the joints in the pictures round each one. Nothing is uploaded.</p>
        <p>A knee is only read where the thigh and the shin both lie across the picture, near enough, and it holds still either side of the hit. It is the bend as this camera sees it, not the true angle: a leg turned a little towards the camera looks straighter than it is. Which leg is in front comes from the way the hit goes across the picture. When the pictures don&apos;t show it plainly the page asks you, and when the hit goes towards or away from the camera there is no knee number. Each video&apos;s number is the middle of its swings, and a change is only called with at least {FEWEST} readable swings in each video, and when it&apos;s bigger than their own swings vary and than the tracker gets wrong on the same swing.</p>
        <p>Two videos are only compared when both see the player from about the same angle, judged by how their shoulders and hips face the camera. The same swing filmed from further round gives different numbers.</p>
        <p>Body lean is how far the shoulders are from straight above the hips in the picture, whichever way. From the side that is mostly leaning into the shot, and from behind mostly bending over the ball: one camera can&apos;t split the two. It is measured against the edge of the picture, so keep the phone level, and the same way up in both videos. What&apos;s behind the player shows how far the phone was tipped between the two, and that is taken off the second video before the two are compared. When it can&apos;t be told, the lean must change by {metric("bodyLean").floor}° before it&apos;s called, instead of {metric("bodyLean").level}°.</p>
        <p>Have only the player in the picture: with somebody else there, the tracker can follow the wrong person.</p>
        <p>One phone can&apos;t see {NEVER.join(", ")}, so none of those are here. Other numbers, like where the ball was met, how far the elbow was from the body and how early the racket hand got up, are left out until they&apos;ve been checked properly on real videos.</p>
        <p>Early version: checked on one squash player&apos;s filmed forehands and a public set of tennis players&apos; swings, not yet against a lab. Treat it as a second pair of eyes, not the final word.</p>
      </div>
    </details>
  );
}
