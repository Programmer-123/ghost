"use client";

// The /upload flow: choose a clip, optional settings, send it to the pipeline, then open the new
// swing in /ghost (?swing=<id>). One request at a time; the service also runs one clip at a time.
// The request itself is process-clip.ts.

import { useEffect, useEffectEvent, useLayoutEffect, useRef, useState, type FormEvent } from "react";
import Link from "next/link";
import { useRouter } from "next/navigation";
import { ArrowRight, Check, ListVideo } from "lucide-react";
import { Badge } from "@/components/ui/badge";
import { Button, buttonVariants } from "@/components/ui/button";
import { cn } from "@/lib/utils";
import { ClipDrop } from "./clip-drop";
import { ClipSettingsPanel } from "./clip-settings";
import { ExtraInputsPanel } from "./extra-inputs";
import {
  AUTO_SETTINGS,
  NO_EXTRAS,
  checkClip,
  checkOffset,
  checkUploadTotal,
  processClip,
  type ClipSettings,
  type ExtraInputs,
  type ProcessFailure,
  type ProcessJob,
  type Slowdown,
} from "./process-clip";
import { ProgressPanel } from "./progress-panel";

type Phase =
  | { kind: "idle"; notice: string | null }
  | { kind: "working"; startedAt: number; uploadedAt: number | null; progress: number | null }
  | { kind: "failed"; failure: ProcessFailure; slowdown: Slowdown }
  /** `warnings` from the service; with any, the page stays here so they can be read. */
  | { kind: "done"; href: string; warnings: string[] };

const IDLE: Phase = { kind: "idle", notice: null };
const START_COMMAND = "python -m uvicorn pipeline.server:app --app-dir services --port 8000";

const TIPS = [
  "Normal video at 60 fps works best",
  "Whole body in frame",
  "One clear swing per clip",
  "Slow motion? Set Slowdown in Settings",
];

/**
 * Every visit to /upload gets a new form. Next keeps a page alive but hidden after you leave it
 * (Activity, Cache Components), so leaving bumps the key: the old form unmounts, its cleanup
 * aborts any upload, and coming back mounts a fresh form, never an old progress or "done" state.
 */
export function UploadForm() {
  const [visit, setVisit] = useState(0);
  useLayoutEffect(() => () => setVisit((n) => n + 1), []);
  return <UploadFlow key={visit} />;
}

function UploadFlow() {
  const router = useRouter();
  const [file, setFile] = useState<File | null>(null);
  const [clipError, setClipError] = useState<string | null>(null);
  const [settings, setSettings] = useState<ClipSettings>(AUTO_SETTINGS);
  const [phase, setPhase] = useState<Phase>(IDLE);
  const [dragging, setDragging] = useState(false);
  const [extras, setExtras] = useState<ExtraInputs>(NO_EXTRAS);
  const [overExtra, setOverExtra] = useState(false);
  // The offset only goes out with a second angle, so it only blocks sending then.
  const offsetProblem = extras.secondClip ? checkOffset(extras.offset) : null;
  // Each file passes its own check when chosen; together they must still fit in one upload.
  const totalProblem = file ? checkUploadTotal(file, extras) : null;

  const job = useRef<ProcessJob | null>(null);
  const focusTarget = useRef<"progress" | "submit" | null>(null);
  const progressRef = useRef<HTMLHeadingElement>(null);
  const submitRef = useRef<HTMLButtonElement>(null);

  const busy = phase.kind === "working" || phase.kind === "done";

  // Leaving the page (hidden or unmounted) abandons an upload in progress: abort the request and
  // ignore its answer (send() checks the job is still current). The progress panel's timer
  // stops with it, as that panel unmounts too.
  useLayoutEffect(
    () => () => {
      const abandoned = job.current;
      job.current = null;
      abandoned?.cancel();
    },
    [],
  );

  useEffect(() => {
    const target = focusTarget.current;
    focusTarget.current = null;
    if (target === "progress") progressRef.current?.focus();
    if (target === "submit") submitRef.current?.focus();
  }, [phase.kind]);

  // A rejected file also clears the clip chosen before it, so Build can never send a file the
  // user just tried to replace. Build stays disabled until a valid clip is chosen.
  function pick(next: File) {
    if (busy) return;
    const problem = checkClip(next);
    setClipError(problem);
    setFile(problem ? null : next);
    setPhase(IDLE);
  }

  function clear() {
    setFile(null);
    setClipError(null);
    setPhase(IDLE);
  }

  function changeExtras(next: ExtraInputs) {
    if (busy) return;
    setExtras(next);
    setPhase(IDLE);
  }

  // A video dropped anywhere on the page becomes the clip (dropped elsewhere, the browser would
  // open it and leave the page). Only file drags count, not dragged text.
  const onDropped = useEffectEvent((next: File) => pick(next));
  const isBusy = useEffectEvent(() => busy);
  useEffect(() => {
    let depth = 0;
    const hasFiles = (event: DragEvent) => event.dataTransfer?.types.includes("Files") ?? false;
    const enter = (event: DragEvent) => {
      if (!hasFiles(event)) return;
      event.preventDefault();
      depth += 1;
      setDragging(true);
    };
    const over = (event: DragEvent) => {
      if (!hasFiles(event)) return;
      event.preventDefault();
      if (event.dataTransfer) event.dataTransfer.dropEffect = isBusy() ? "none" : "copy";
    };
    const leave = (event: DragEvent) => {
      if (!hasFiles(event)) return;
      depth = Math.max(0, depth - 1);
      if (depth === 0) setDragging(false);
    };
    const drop = (event: DragEvent) => {
      if (!hasFiles(event)) return;
      // Already handled by an optional input's own drop zone (extra-inputs.tsx).
      const handled = event.defaultPrevented;
      event.preventDefault();
      depth = 0;
      setDragging(false);
      if (handled) return;
      const next = event.dataTransfer?.files[0];
      if (next) onDropped(next);
    };
    window.addEventListener("dragenter", enter);
    window.addEventListener("dragover", over);
    window.addEventListener("dragleave", leave);
    window.addEventListener("drop", drop);
    return () => {
      window.removeEventListener("dragenter", enter);
      window.removeEventListener("dragover", over);
      window.removeEventListener("dragleave", leave);
      window.removeEventListener("drop", drop);
    };
  }, []);

  async function send(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (!file || job.current || offsetProblem || totalProblem) return;
    const sent = settings;
    focusTarget.current = "progress";
    setPhase({ kind: "working", startedAt: Date.now(), uploadedAt: null, progress: 0 });
    router.prefetch("/ghost");

    const current = processClip(
      file,
      sent,
      {
        progress: (fraction) =>
          setPhase((p) => (p.kind === "working" && p.uploadedAt === null ? { ...p, progress: fraction } : p)),
        uploaded: () => {
          const at = Date.now();
          setPhase((p) => (p.kind === "working" ? { ...p, uploadedAt: at, progress: 1 } : p));
        },
      },
      extras,
    );
    job.current = current;
    const outcome = await current.result;
    if (job.current !== current) return; // the page was left: this upload was abandoned
    job.current = null;

    if (outcome.ok) {
      const href = `/ghost?swing=${encodeURIComponent(outcome.swingId)}`;
      setPhase({ kind: "done", href, warnings: outcome.warnings });
      // With warnings, stay so they can be read; Open it in Ghost goes on from here.
      if (outcome.warnings.length === 0) router.push(href);
      return;
    }
    focusTarget.current = "submit";
    if ("cancelled" in outcome) {
      setPhase({
        kind: "idle",
        notice: outcome.uploaded
          ? "Stopped waiting. The service may still finish that clip; until it does, a new upload will say a clip is already processing."
          : "Upload cancelled.",
      });
      return;
    }
    setPhase({ kind: "failed", failure: outcome.failure, slowdown: sent.slowdown });
  }

  return (
    <form onSubmit={send} noValidate className="upload-flow">
      {/* Two columns from 1000 px up, one below, in this order: what you send (01 the video, its tips, the
          unnumbered optional inputs), then 02 Settings and the one action, which stay in view (sticky) on wide
          screens. Only the two columns' heads are numbered, so they read 01 → 02 side by side and stacked. */}
      <div className="upload-input-column">
        <ClipDrop
          file={file}
          dragging={dragging && !overExtra}
          disabled={busy}
          error={clipError}
          onPick={pick}
          onClear={clear}
        />
        <ol aria-label="Filming tips" className="upload-tips">
          {TIPS.map((tip, index) => (
            <li key={tip}>
              <span aria-hidden>{String(index + 1).padStart(2, "0")}</span>
              {tip}
            </li>
          ))}
        </ol>
        <ExtraInputsPanel value={extras} onChange={changeExtras} disabled={busy} onHover={setOverExtra} />
      </div>

      <div className="upload-side">
        <ClipSettingsPanel value={settings} onChange={setSettings} disabled={busy} />

        {phase.kind === "working" ? (
          <ProgressPanel
            startedAt={phase.startedAt}
            uploadedAt={phase.uploadedAt}
            progress={phase.progress}
            onCancel={() => job.current?.cancel()}
            headingRef={progressRef}
          />
        ) : phase.kind === "done" ? (
          <Ready href={phase.href} warnings={phase.warnings} />
        ) : (
          <div className="upload-actions">
            {phase.kind === "failed" && <Failure failure={phase.failure} slowdown={phase.slowdown} />}
            {totalProblem && (
              <p id="send-problem" role="alert" className="upload-problem">
                {totalProblem}
              </p>
            )}
            <div className="upload-send">
              <Button
                ref={submitRef}
                type="submit"
                className="upload-submit"
                disabled={!file || offsetProblem !== null || totalProblem !== null}
                aria-describedby={totalProblem ? "send-hint send-problem" : "send-hint"}
              >
                {phase.kind === "failed" ? "Try again" : "Build my ghost"}
                <ArrowRight data-icon="inline-end" strokeWidth={1.5} />
              </Button>
              <p id="send-hint" className="upload-send-hint">
                {!file
                  ? "Choose a video to start."
                  : offsetProblem
                    ? "Fix the second clip offset to start."
                    : totalProblem
                      ? "Remove or trim a file to start."
                      : "Processing can take a minute."}
              </p>
            </div>
            {phase.kind === "idle" && phase.notice && (
              <p role="status" className="upload-note">
                {phase.notice}
              </p>
            )}
          </div>
        )}
      </div>
    </form>
  );
}

function Ready({ href, warnings }: { href: string; warnings: string[] }) {
  return (
    <div role="status" className="upload-ready">
      <Badge aria-hidden variant="outline" style={{ color: "var(--ghost)" }}>
        Ready
      </Badge>
      <div className="upload-ready-row">
        <p className="upload-ready-title">
          <Check aria-hidden className="size-5" strokeWidth={1.5} />
          Your ghost is ready.
        </p>
        <Link href={href} data-slot="button" data-variant="default" className={buttonVariants()}>
          Open it in Ghost
          <ArrowRight data-icon="inline-end" aria-hidden strokeWidth={1.5} />
        </Link>
      </div>
      {warnings.length > 0 && (
        <div className="upload-warnings">
          <h2>{warnings.length === 1 ? "The service returned a warning" : `The service returned ${warnings.length} warnings`}</h2>
          <ol>
            {warnings.map((warning, index) => (
              <li key={index}>
                <span aria-hidden>{String(index + 1).padStart(2, "0")}</span>
                {warning}
              </li>
            ))}
          </ol>
        </div>
      )}
    </div>
  );
}

type FailureCopy = {
  title: string;
  message?: string;
  hint?: string;
  command?: string;
  swingList?: boolean;
  /** Not an error: the service is probably still working on the clip. */
  waiting?: boolean;
};

function describe(failure: ProcessFailure, slowdown: Slowdown): FailureCopy {
  switch (failure.kind) {
    case "busy":
      return {
        title: "A clip is already processing",
        message: "The service works on one clip at a time. Wait for it to finish, then try again.",
      };
    case "too-large":
      return { title: "Clip too large", message: failure.message, hint: "Trim the clip to just the swing, then try again." };
    case "offline":
      return {
        title: "The Ghost service isn’t running",
        message: failure.message,
        hint: "Start it from the repo folder, with the Python environment active, then try again:",
        command: START_COMMAND,
      };
    case "proxy-timeout":
      return {
        title: "Still processing, but this page stopped waiting",
        message:
          "The web proxy stopped waiting before the service finished this clip. The Python service keeps going, so your swing should appear in Ghost’s swing list when it’s done.",
        swingList: true,
        waiting: true,
      };
    case "no-route":
      return {
        title: "This service can’t take uploads yet",
        message: "The Python service answered that it has no POST /process route.",
        hint: "Restart it from a version with the upload API (PR #41), then try again.",
      };
    case "no-multi-route":
      return {
        title: "This service can’t take a second angle or sensor file yet",
        message: "The Python service answered that it has no POST /process/multi route.",
        hint: "Remove the second angle and the sensor export to send just your video, or restart the service from a version with /process/multi.",
      };
    case "network":
      return {
        title: "Couldn’t reach Ghost",
        message: "The upload got no answer from the web server. Check it’s still running, then try again.",
      };
    case "failed":
      return {
        title: "Couldn’t build your ghost",
        message: failure.message,
        // 503 is the service's own setup (pose model, ffmpeg); the clip's timing won't fix that.
        hint: failure.status === 503 ? undefined : slowdownHint(slowdown),
      };
  }
}

function slowdownHint(slowdown: Slowdown): string {
  return slowdown === "auto"
    ? "Filmed in slow motion? Set Slowdown to match the clip (4× or 8×), then try again."
    : "Check Slowdown matches the clip: 1× for normal video, 4× or 8× for slow motion. Or set it back to Auto.";
}

function Failure({ failure, slowdown }: { failure: ProcessFailure; slowdown: Slowdown }) {
  const copy = describe(failure, slowdown);
  return (
    <div role={copy.waiting ? "status" : "alert"} className={cn("upload-feedback", copy.waiting ? "upload-waiting" : "upload-error")}>
      <Badge aria-hidden variant={copy.waiting ? "secondary" : "destructive"}>
        {copy.waiting ? "Proxy timeout" : "Error"}
      </Badge>
      <h2>{copy.title}</h2>
      {copy.message && <p>{copy.message}</p>}
      {copy.hint && <p className="upload-hint-line">{copy.hint}</p>}
      {copy.command && <code className="upload-command">{copy.command}</code>}
      {copy.swingList && (
        <div className="upload-feedback-actions">
          <Link href="/ghost" data-slot="button" data-variant="outline" className={buttonVariants({ variant: "outline" })}>
            <ListVideo data-icon="inline-start" aria-hidden strokeWidth={1.5} />
            Open the swing list
          </Link>
        </div>
      )}
    </div>
  );
}
