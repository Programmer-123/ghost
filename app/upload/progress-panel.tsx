// While the clip is sent and processed. The upload progress is real. The service answers only
// once, when pose, coach and ghost are all saved, so after the upload the steps move on a timer
// and the panel says they're a guide. Drawn as an instrument's read-out: the time so far as a thin
// numeral, the steps as a ruled mono list with a bracketed state each, the upload as a white hairline.

import { useEffect, useState, type Ref } from "react";
import { X } from "lucide-react";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { cn } from "@/lib/utils";

const STEPS = ["Uploading your clip", "Finding your swing…", "Measuring…", "Building your ghost…"];
/** When steps 1–3 start, in ms after the upload finished. A guide, not a measurement. */
const STEP_STARTS_MS = [0, 12_000, 24_000];

export function ProgressPanel({
  startedAt,
  uploadedAt,
  progress,
  onCancel,
  headingRef,
}: {
  /** Date.now() when Build was pressed. */
  startedAt: number;
  /** Date.now() when the upload finished, or null while it's still uploading. */
  uploadedAt: number | null;
  /** Upload fraction 0–1, or null when the browser can't tell. */
  progress: number | null;
  onCancel: () => void;
  headingRef: Ref<HTMLHeadingElement>;
}) {
  const [now, setNow] = useState(startedAt);
  useEffect(() => {
    const timer = setInterval(() => setNow(Date.now()), 500);
    return () => clearInterval(timer);
  }, []);

  const step = uploadedAt === null ? 0 : STEP_STARTS_MS.filter((ms) => Math.max(0, now - uploadedAt) >= ms).length;
  const percent = progress === null ? null : Math.round(progress * 100);

  return (
    <section aria-labelledby="progress-heading" className="upload-progress">
      <div className="upload-progress-head">
        <div>
          <p className="upload-head-note">Processing</p>
          <h2 id="progress-heading" ref={headingRef} tabIndex={-1} className="outline-none">
            Working on your swing
          </h2>
        </div>
        <p className="upload-elapsed">
          <span className="sr-only">Time so far: </span>
          {formatElapsed(now - startedAt)}
        </p>
      </div>

      <ol className="upload-steps">
        {STEPS.map((label, index) => {
          const done = index < step;
          const active = index === step;
          return (
            <li key={label} aria-current={active ? "step" : undefined} data-state={done ? "done" : active ? "active" : "next"}>
              <span aria-hidden className="upload-index">
                {String(index + 1).padStart(2, "0")}
              </span>
              <span>
                {label}
                {index === 0 && active && percent !== null && <span className="upload-step-pct"> · {percent}%</span>}
                <span className="sr-only">{done ? ", done" : active ? ", in progress" : ""}</span>
              </span>
              <Badge aria-hidden variant={active ? "default" : "secondary"} className={cn(!active && !done && "opacity-60")}>
                {done ? "Done" : active ? "In progress" : "Next"}
              </Badge>
            </li>
          );
        })}
      </ol>

      {step === 0 && (
        <div
          role="progressbar"
          aria-label="Upload"
          aria-valuemin={0}
          aria-valuemax={100}
          aria-valuenow={percent ?? undefined}
          className="upload-bar"
        >
          <div style={{ width: `${percent ?? 0}%` }} />
        </div>
      )}

      {/* Step changes only, so a screen reader isn't read every percent. */}
      <p role="status" aria-live="polite" className="sr-only">
        {STEPS[step]}
      </p>

      <div className="upload-progress-foot">
        <p>
          {step === 0
            ? "Keep this page open while the clip uploads."
            : "The service reports back once, when your ghost is ready, so these steps are a rough guide. It can take a minute or two."}
        </p>
        <Button type="button" variant="outline" className="shrink-0" onClick={onCancel}>
          <X data-icon="inline-start" strokeWidth={1.5} />
          {step === 0 ? "Cancel upload" : "Stop waiting"}
        </Button>
      </div>
    </section>
  );
}

function formatElapsed(ms: number): string {
  const seconds = Math.max(0, Math.floor(ms / 1000));
  return `${Math.floor(seconds / 60)}:${String(seconds % 60).padStart(2, "0")}`;
}
