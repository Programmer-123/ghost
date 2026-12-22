"use client";

// One video, looked at on this phone before anybody relies on it: can the body be read, and if not, the one thing to
// change. It reads the clip with the body check's own reader (app/swing/tracker.ts), so it says yes to the same videos.
// Nothing is kept and nothing is sent.

import { useEffect, useMemo } from "react";
import { Tag } from "@/components/ghost/blocks";
import { mono } from "@/components/ghost/mono";
import { cn } from "@/lib/utils";
import { GHOST_COLOUR, YOU_COLOUR } from "../ghost/colours";
import { BONES, bodyOf, type Body } from "../swing/body";
import { METRICS, SEEN_ARM, whyNot, type MetricId, type Why } from "../swing/measure";
import { ClipError, readClip, type Clip, type Step } from "../swing/tracker";
import { TROUBLE } from "../swing/trouble";
import { LOOKED_AT, TRY, factsOf, fromSpot, verdictOf, type Verdict } from "./check";
import { lightOf } from "./light";
import type { About } from "./spots";

const DISPLAY = "ghost-swing-display";

export type Checked = { verdict: Verdict; body: Body; frame: Blob };
/** Reads a video and says what's wrong with it, given the shot it was filmed for. */
export async function checkClip(file: File, about: About, onStep: (s: Step) => void, stop: AbortSignal): Promise<Checked> {
  const lights: number[] = [];
  const measure = (c: Clip) => fromSpot(bodyOf(c.poses, c.hits, about.hand, c.aspect, c.fps, c.byHand), about);
  const clip = await readClip(file, onStep, {
    most: LOOKED_AT, stop,
    onPicture: (picture) => void lights.push(lightOf(picture)),
    draw: (c) => measure(c).shown?.t ?? c.hits[0],
  });
  const light = lights.length ? lights.reduce((a, b) => a + b, 0) / lights.length : undefined;
  const held = !clip.heldBack ? null : clip.leftOut.some((o) => o.why === "two") ? "two" : "jump", body = measure(clip);
  return { verdict: verdictOf(factsOf({ ...clip, held, light }, body, about), about), body, frame: clip.frame! };
}

/** Why a video couldn't even be opened, or had no hits in it. */
export const troubleOf = (e: unknown): string => TROUBLE[e instanceof ClipError ? e.why : "tracker"];

/** The body check's words, but for two. The player can see they're in the picture, so that doubt is put on the tracker, and
 *  this page talks to the player, not about them. */
const notRead = (id: MetricId, why: Why): string =>
  why === "unseen" ? "the tracker wasn't sure where it was at the hit" : why === "way" ? "which way you were hitting wasn't clear" : whyNot(id, why);

const mb = (bytes: number) => Math.round(bytes / 1e6);
export function stepWords(s: Step | null): string {
  if (!s) return "Starting";
  if (s.stage === "wait") return "Waiting for the other video";
  if (s.stage === "listen") return "Finding each hit by its sound";
  if (s.stage === "load") return `Downloading the body tracker: ${mb(s.got)} of ${mb(s.of)} MB`;
  if (s.stage === "start") return "Starting the body tracker";
  return s.stage === "read" ? `Looking at swing ${s.hit} of ${s.of}` : "Nearly done";
}

export function Result({ verdict, body, frame }: Checked) {
  const url = useMemo(() => URL.createObjectURL(frame), [frame]);
  useEffect(() => () => URL.revokeObjectURL(url), [url]);
  const { fault, stops, reason, fix } = verdict, { shown } = body;
  return (
    <section aria-label="What it found" className="ghost-hud grid grid-cols-[minmax(0,1fr)] gap-8 p-6 sm:p-10 lg:grid-cols-[minmax(0,1.2fr)_minmax(0,1fr)] lg:gap-14">
      <div className="flex flex-col items-start gap-6">
        <Tag tone={stops ? "error" : "plain"}>{stops ? "FILM IT AGAIN" : fault === "try" ? "GOOD SPOT" : fault ? "PARTLY READABLE" : "GOOD TO USE"}</Tag>
        <h2 className={cn(DISPLAY, "text-[clamp(34px,9.4vw,56px)] leading-[1.04] text-balance")}>{reason}</h2>
        {fix && (
          <p className="text-[19px] leading-snug text-pretty" style={{ color: GHOST_COLOUR }}>
            {fix}
          </p>
        )}
        {(!stops || fault === "blank") && body.swings.length >= TRY && (
          <dl aria-label="What could be read" className="flex w-full flex-col">
            {METRICS.map((m) => {
              const s = body.summary.find((x) => x.id === m.id);
              // From the side the elbow is hidden, and this page asks for the side: it's listed only when it could be read.
              if (!s || (m.behind && !s.read)) return null;
              return (
                <div key={m.id} className="flex flex-col gap-1 border-t py-3 text-[15px] last:border-b">
                  <dt className="flex items-baseline justify-between gap-4">
                    {m.name}
                    <span className={cn(mono.value, "shrink-0 text-(--soft)")}>{s.read} of {s.of} swings</span>
                  </dt>
                  {s.read < s.of / 2 && <dd className="text-[13.5px] leading-relaxed text-muted-foreground">Not read: {notRead(m.id, s.why ?? "unseen")}.</dd>}
                </div>
              );
            })}
          </dl>
        )}
      </div>
      <figure className="flex min-w-0 flex-col gap-3">
        <div className="relative border">
          {/* eslint-disable-next-line @next/next/no-img-element -- a frame from a video on this phone */}
          <img src={url} alt={shown ? "One of your hits, with the body the tracker found drawn on it" : "One of your hits"} className="block w-full" />
          {shown && (
            <svg aria-hidden viewBox={`0 0 ${body.aspect} 1`} preserveAspectRatio="none" className="absolute inset-0 size-full">
              {BONES.map(([a, b]) => {
                const p = shown.points;
                if (p[a].v < SEEN_ARM || p[b].v < SEEN_ARM) return null;
                return <line key={`${a}-${b}`} x1={p[a].x * body.aspect} y1={p[a].y} x2={p[b].x * body.aspect} y2={p[b].y} stroke={YOU_COLOUR} strokeWidth={0.004} strokeLinecap="round" />;
              })}
            </svg>
          )}
        </div>
        {shown && <figcaption className="text-[13.5px] leading-relaxed text-(--soft)">What the tracker saw at one hit. If the lines aren&apos;t on you, film it again.</figcaption>}
      </figure>
    </section>
  );
}
