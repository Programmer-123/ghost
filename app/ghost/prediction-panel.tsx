// "How this was predicted", collapsed by default: how the video became a skeleton on court and
// which inputs to the PREDICTED ball paths were measured, estimated or assumed. Every label is
// the one the compare response gives and every count comes from the swing file's own flags;
// nothing here decides a label or measures anything.

import type { ReactNode } from "react";
import { ChevronRight } from "lucide-react";
import { Badge } from "@/components/ui/badge";
import { cn } from "@/lib/utils";
import { listWords, notJudgedReason, type CompareResult, type LaunchFact } from "./compare";
import { look } from "./look";
import { formatFrameRanges, MIN_VISIBILITY, percentOf, summariseGuesses, type GuessField, type GuessSummary } from "./provenance";
import type { LoadedSwing } from "./swing";

/** compare's `contactMethod` in words; anything else is shown as written. */
const CONTACT_METHODS: Record<string, string> = {
  "audio-transient": "timed by the sound of the hit",
  "provided-contact-estimate": "the pipeline's estimate, where the hitting wrist moves fastest",
  "wrist-speed-peak-estimate": "estimated by physics, where the hitting wrist moves fastest",
};

const FIELD_WORDS: Record<GuessField, string> = {
  filled: "its filled-in flags",
  visibility: `its visibility scores (below ${MIN_VISIBILITY} counts as unseen)`,
  approximatedJoints: "its list of approximated joints",
};

export function PredictionPanel({ you, compare }: { you: LoadedSwing; compare: CompareResult | null }) {
  const guesses = summariseGuesses(you.guessed);
  return (
    <details className={cn(look.card, "group")}>
      <summary className="flex min-h-14 cursor-pointer list-none items-center gap-3 px-4 py-3 select-none sm:px-6 [&::-webkit-details-marker]:hidden">
        <ChevronRight
          aria-hidden
          className="size-3.5 shrink-0 text-muted-foreground group-open:rotate-90 group-hover:text-foreground motion-safe:transition-transform"
        />
        <span className={cn(look.label, "text-foreground")}>How this was predicted</span>
        <span className={cn(look.label, "ml-auto hidden text-muted-foreground sm:inline")}>Skeleton · court · ball model · faded joints</span>
      </summary>
      {/* Four ruled rows: the part on the left, this swing's own facts first, then how it works. */}
      <div className="flex flex-col border-t text-sm leading-relaxed">
        <Part title="1. The 3D skeleton">
          <p className="text-foreground">{cameraLine(you)}</p>
          <p className="text-[13px] text-pretty text-muted-foreground">
            Two phones film the swing from different angles. In each video a pose model finds 33 body points, and matching
            the two views places every point in 3D: a two-camera 3D pose. With only one camera, the depth is estimated by
            the pose model instead of measured.
          </p>
        </Part>

        <Part title="2. Where you stand on court">
          {compare ? (
            <>
              <p className="text-foreground">{contactLine(compare, you)}</p>
              <p className="text-[13px] text-pretty text-muted-foreground">
                {compare.coordinateSystem === "court"
                  ? "Physics stands your skeleton on the court so that your racket head at the contact frame is over the spot on court listed below. The ghost moves by exactly the same amount, so the two bodies overlap and only the fix differs."
                  : "This file's skeletons have no place on court, so the page stands you with your hitting hand over the ball's start. That placement is for display only."}
              </p>
            </>
          ) : (
            <p className="text-muted-foreground">Shown once the ghost has loaded.</p>
          )}
        </Part>

        <Part title="3. What the ball model used">
          {compare ? (
            <>
              <p className="text-pretty text-(--soft)">
                Both ball paths are <span className="ghost-tag is-plain">PREDICTED</span> from these inputs; there is no real
                ball. Each label is the one physics gave it.
              </p>
              <FactList facts={compare.howPredicted.facts} />
              {compare.howPredicted.note && (
                <p className="text-xs leading-relaxed text-pretty text-muted-foreground">{compare.howPredicted.note}</p>
              )}
            </>
          ) : (
            <p className="text-muted-foreground">Shown once the ghost has loaded.</p>
          )}
        </Part>

        <Part title="4. Faded joints">
          <GuessStats summary={guesses} />
          <p className="text-[13px] text-pretty text-muted-foreground">
            A joint is faded and dashed on a frame when the camera couldn&apos;t see it well enough there: the file marks
            it as filled in (interpolated from nearby frames or copied from a neighbouring joint), its visibility is below{" "}
            {MIN_VISIBILITY}, or it&apos;s listed as approximated. Faded joints keep the skeleton whole, but they aren&apos;t
            measurements. The coach skips any check that would read one, physics leaves those body measurements out of the
            ghost comparison and flags a racket or ball speed that reads one, and the page lists each of them with the
            reason instead of hiding it.
          </p>
        </Part>
      </div>
    </details>
  );
}

function Part({ title, children }: { title: string; children: ReactNode }) {
  return (
    <section className="flex flex-col gap-3 border-t px-4 py-5 first:border-t-0 sm:px-6 lg:grid lg:grid-cols-[16rem_minmax(0,1fr)] lg:gap-8">
      <h4>
        <span className={cn(look.label, "text-foreground")}>{title}</span>
      </h4>
      <div className="flex min-w-0 flex-col gap-3">{children}</div>
    </section>
  );
}

function cameraLine(you: LoadedSwing): string {
  if (you.source === "stereo") return "This swing: two cameras.";
  if (you.source === "mono") {
    return `This swing: one camera, so its depth is estimated.${you.fallbackReason ? ` Why: ${you.fallbackReason}.` : ""}`;
  }
  return "This swing's file doesn't say whether it came from two cameras or one.";
}

function contactLine(compare: CompareResult, you: LoadedSwing): string {
  const { contactFrame, contactMethod } = compare.howPredicted;
  if (contactFrame !== null && contactMethod) {
    return `Contact is frame ${contactFrame}: ${CONTACT_METHODS[contactMethod] ?? contactMethod}.`;
  }
  return you.contactSource === "file"
    ? `Contact is frame ${you.contactFrame}, as the swing file gives it.`
    : `The file gives no contact frame, so frame ${you.contactFrame}, where a wrist moves fastest, stands in for it.`;
}

function LabelBadge({ label }: { label: string | null }) {
  if (label === null) return <span className="text-xs text-muted-foreground">no label in this file</span>;
  const tone = /ASSUM/i.test(label) ? "text-amber-300" : /MEASUR|RECORD/i.test(label) ? "text-foreground" : "text-muted-foreground";
  return (
    <Badge variant="outline" className={tone}>
      {label}
    </Badge>
  );
}

function FactList({ facts }: { facts: LaunchFact[] }) {
  if (facts.length === 0) return <p className="text-muted-foreground">This file doesn&apos;t list the ball model&apos;s inputs.</p>;
  return (
    <dl className="flex flex-col border-b">
      {facts.map((fact) => (
        <div key={fact.key} className="flex flex-col gap-1.5 border-t py-3 sm:grid sm:grid-cols-[10rem_minmax(0,1fr)_auto] sm:items-baseline sm:gap-5">
          <dt className="text-[13px] text-muted-foreground">{fact.name}</dt>
          <dd className="flex min-w-0 flex-col gap-1">
            <span className={cn(look.value, "text-[13px] whitespace-normal text-foreground")}>{fact.value}</span>
            {fact.method && <span className="text-xs text-pretty text-muted-foreground">{fact.method}</span>}
            {fact.guessed && (
              <span className="text-xs text-pretty text-(--soft)">Not a measurement: {notJudgedReason(fact.guessed).text}.</span>
            )}
          </dd>
          <dd className="flex flex-wrap items-baseline gap-x-2 gap-y-1 sm:justify-end">
            <LabelBadge label={fact.label} />
            {fact.ghostLabel && (
              <>
                <span className={cn(look.label, "text-[9.5px] text-muted-foreground")}>ghost</span>
                <LabelBadge label={fact.ghostLabel} />
              </>
            )}
          </dd>
        </div>
      ))}
    </dl>
  );
}

function GuessStats({ summary }: { summary: GuessSummary }) {
  const { totalFrames, recordedFrames, fadedFrames, faded, hidden } = summary;
  const source = summary.fields.length > 0 ? ` Read from ${listWords(summary.fields.map((f) => FIELD_WORDS[f]))}.` : "";
  if (recordedFrames === 0 && fadedFrames === 0) {
    return (
      <p className="text-foreground">
        This swing&apos;s file doesn&apos;t mark guessed joints frame by frame, so nothing is faded. That means unknown, not
        that every joint was seen.<span className="text-muted-foreground">{source}</span>
      </p>
    );
  }
  return (
    <div className="flex flex-col gap-3">
      <p className="text-pretty">
        <span className={cn(look.value, "text-[15px] text-foreground")}>
          {fadedFrames} of {totalFrames} frames ({percentOf(fadedFrames, totalFrames)}%)
        </span>{" "}
        <span className="text-foreground">{fadedFrames === 1 ? "has" : "have"} at least one faded joint on this swing.</span>
        <span className="text-[13px] text-muted-foreground">{source}</span>
      </p>
      {faded.length > 0 && (
        <ul aria-label="Faded joints and their frames" className="flex flex-col border-b text-[13px]">
          {faded.map((j) => (
            <li key={j.joint} className="flex flex-wrap items-baseline justify-between gap-x-6 gap-y-0.5 border-t py-2">
              <span className="text-foreground">
                {j.words.charAt(0).toUpperCase() + j.words.slice(1)}
                <span className="sr-only">:</span>
              </span>
              <span className={cn(look.value, "text-[12.5px] whitespace-normal text-muted-foreground")}>
                {formatFrameRanges(j.ranges, totalFrames)}
              </span>
            </li>
          ))}
        </ul>
      )}
      {hidden.length > 0 && (
        <p className="text-xs text-muted-foreground">
          Also guessed, but not drawn: {listWords([...new Set(hidden.map((j) => j.words))])}.
        </p>
      )}
      {recordedFrames > 0 && recordedFrames < totalFrames && (
        <p className="text-xs text-muted-foreground">
          {totalFrames - recordedFrames} frames don&apos;t say which joints were guessed, so on those frames solid joints are
          unknown, not confirmed measurements.
        </p>
      )}
      {recordedFrames === 0 && (
        <p className="text-xs text-muted-foreground">
          The file only lists joints for the whole swing, not frame by frame, so those are faded on every frame.
        </p>
      )}
    </div>
  );
}
