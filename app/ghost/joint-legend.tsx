// Under the 3D view: faded and dashed = estimated because the camera couldn't see it. Solid says
// "measured from video" only on a frame the file marks, and only when the file records
// `visibility`: `filled` or `approximatedJoints` alone flag guesses but never say the other joints
// were seen, so then solid is "not flagged as guessed". On a frame the file doesn't mark, solid is
// "not marked in this file", never "measured": absence of a record is unknown, not a measurement.

import { percentOf, type GuessSummary } from "./provenance";

export function JointLegend({
  summary,
  marked,
}: {
  summary: GuessSummary | null;
  /** The frame on screen carries its own guessed-joint record, for every figure drawn. */
  marked: boolean;
}) {
  const unrecorded = summary ? summary.totalFrames - summary.recordedFrames : 0;
  // Nothing is marked and nothing is faded: the keys would describe lines that aren't drawn, so the sentence says it.
  if (summary && summary.recordedFrames === 0 && summary.fadedFrames === 0) {
    return (
      <p className="text-xs leading-relaxed text-muted-foreground">
        This swing&apos;s file doesn&apos;t mark guessed joints frame by frame, so nothing is faded.
      </p>
    );
  }
  const solid = !marked
    ? "not marked in this file"
    : summary?.fields.includes("visibility")
      ? "measured from video"
      : "not flagged as guessed";
  return (
    <div className="flex flex-wrap items-center gap-x-6 gap-y-1.5 text-xs leading-relaxed text-muted-foreground">
      <span className="flex items-center gap-2">
        <span aria-hidden className="w-6 shrink-0 border-t-2 border-foreground/85" />
        <span>
          <span className="text-foreground">Solid</span>: {solid}
        </span>
      </span>
      <span className="flex items-center gap-2">
        <span aria-hidden className="w-6 shrink-0 border-t-2 border-dashed border-foreground/35" />
        <span>
          <span className="text-foreground">Faded</span>: estimated (the camera couldn&apos;t see it)
        </span>
      </span>
      {summary && summary.recordedFrames === 0 && (
        <span>
          This swing&apos;s file doesn&apos;t mark guessed joints frame by frame
          {summary.fadedFrames === 0 ? ", so nothing is faded" : ""}.
        </span>
      )}
      {summary && summary.recordedFrames > 0 && unrecorded > 0 && (
        <span>
          {unrecorded} of {summary.totalFrames} frames ({percentOf(unrecorded, summary.totalFrames)}%) don&apos;t say which
          joints were guessed.
        </span>
      )}
    </div>
  );
}
