// Optional inputs under the clip: a second camera angle of the same swing (for measured depth),
// with its time offset, and a wrist sensor export (.zip or .csv). Either file switches the upload to
// POST /api/process/multi (process-clip.ts); with neither, the upload is the usual /process.
// Each row takes its own drops, so a file dropped here never replaces the main video. A file over a row
// lights it with a white hairline and a faint white wash.

import { useEffect, useId, useRef, useState, type DragEvent, type ReactNode } from "react";
import { X } from "lucide-react";
import { Summary } from "@/components/ghost/blocks";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import {
  CLIP_ACCEPT,
  MAX_CLIP_BYTES,
  MAX_SENSOR_BYTES,
  SENSOR_ACCEPT,
  checkClip,
  checkOffset,
  checkSensorFile,
  formatBytes,
  wholeMegabytes,
  type ExtraInputs,
} from "./process-clip";

export function ExtraInputsPanel({
  value,
  onChange,
  disabled,
  onHover,
}: {
  value: ExtraInputs;
  onChange: (next: ExtraInputs) => void;
  disabled: boolean;
  /** A file is being dragged over one of these zones (so the main drop zone isn't lit). */
  onHover: (over: boolean) => void;
}) {
  const offsetId = useId();
  const offsetProblem = checkOffset(value.offset);
  return (
    <section aria-label="Optional inputs" className="flex flex-col">
      {/* Unnumbered: part of 01, what you send, in the same column (upload-form.tsx), so the numbered heads read
          01 → 02 at every width. */}
      <div className="upload-head">
        <p>Optional inputs</p>
      </div>
      <div className="upload-extras-list">
        <ExtraDrop
          title="Second camera angle"
          detail="for measured depth"
          file={value.secondClip}
          accept={CLIP_ACCEPT}
          check={checkClip}
          prompt="Drop a second video of the same swing"
          formats={`MOV, MP4, M4V or AVI · up to ${formatBytes(MAX_CLIP_BYTES)} · uses the same Slowdown setting`}
          chooseLabel="Choose a second angle"
          disabled={disabled}
          onPick={(secondClip) => onChange({ ...value, secondClip })}
          onClear={() => onChange({ ...value, secondClip: null })}
          onHover={onHover}
        >
          <details className="upload-advanced">
            <Summary>Advanced</Summary>
            <div className="upload-advanced-body">
              <label htmlFor={offsetId} className="upload-field-label">
                Second clip offset (s)
              </label>
              <Input
                id={offsetId}
                inputMode="decimal"
                autoComplete="off"
                spellCheck={false}
                value={value.offset}
                disabled={disabled}
                onChange={(event) => onChange({ ...value, offset: event.target.value })}
                aria-invalid={offsetProblem ? true : undefined}
                aria-describedby={`${offsetId}-hint`}
                className="upload-offset tabular-nums"
              />
              <p id={`${offsetId}-hint`} className="upload-hint" data-problem={offsetProblem !== null}>
                {offsetProblem ?? "Leave empty unless the two clips need a manual time offset. Only used with a second camera angle."}
              </p>
            </div>
          </details>
        </ExtraDrop>
        <ExtraDrop
          title="Wrist sensor export"
          detail=".zip or .csv"
          file={value.sensorFile}
          accept={SENSOR_ACCEPT}
          check={checkSensorFile}
          prompt="Drop the Sensor Logger .zip or a .csv"
          formats={`ZIP or CSV · up to ${wholeMegabytes(MAX_SENSOR_BYTES)}`}
          chooseLabel="Choose a ZIP or CSV"
          disabled={disabled}
          onPick={(sensorFile) => onChange({ ...value, sensorFile })}
          onClear={() => onChange({ ...value, sensorFile: null })}
          onHover={onHover}
        />
      </div>
    </section>
  );
}

const hasFiles = (event: DragEvent) => event.dataTransfer.types.includes("Files");

function ExtraDrop({
  title,
  detail,
  file,
  accept,
  check,
  prompt,
  formats,
  chooseLabel,
  disabled,
  onPick,
  onClear,
  onHover,
  children,
}: {
  title: string;
  /** What it's for or what it takes, after the [ OPTIONAL ] tag. */
  detail: string;
  file: File | null;
  accept: string;
  check: (file: File) => string | null;
  prompt: string;
  formats: string;
  chooseLabel: string;
  disabled: boolean;
  onPick: (file: File) => void;
  onClear: () => void;
  onHover: (over: boolean) => void;
  /** More fields for this input, under its row. */
  children?: ReactNode;
}) {
  const headingId = useId();
  const [error, setError] = useState<string | null>(null);
  const [over, setOver] = useState(false);
  const depth = useRef(0);
  const lit = over && !disabled;

  // Choosing or removing swaps the button that had focus for another, so focus follows to it.
  const chooseRef = useRef<HTMLButtonElement>(null);
  const removeRef = useRef<HTMLButtonElement>(null);
  const refocus = useRef(false);
  useEffect(() => {
    if (!refocus.current) return;
    refocus.current = false;
    (file ? removeRef : chooseRef).current?.focus();
  }, [file]);

  // As for the main clip, a rejected file also clears the one chosen before it.
  function take(next: File) {
    const problem = check(next);
    setError(problem);
    refocus.current = true;
    if (problem) onClear();
    else onPick(next);
  }

  // The picker uses an input made on demand, not one in the page: /upload keeps a single
  // <input type=file>, the main clip's.
  function choose() {
    const input = document.createElement("input");
    input.type = "file";
    input.accept = accept;
    input.addEventListener("change", () => {
      const picked = input.files?.[0];
      if (picked) take(picked);
    });
    input.click();
  }

  function hover(next: boolean) {
    setOver(next);
    onHover(next);
  }

  // preventDefault marks the drop as handled, so the page-wide handler in upload-form.tsx leaves it.
  const dropTarget = {
    onDragEnter: (event: DragEvent) => {
      if (!hasFiles(event)) return;
      event.preventDefault();
      depth.current += 1;
      if (depth.current === 1) hover(true);
    },
    onDragOver: (event: DragEvent) => {
      if (!hasFiles(event)) return;
      event.preventDefault();
      event.dataTransfer.dropEffect = disabled ? "none" : "copy";
    },
    onDragLeave: (event: DragEvent) => {
      if (!hasFiles(event)) return;
      depth.current = Math.max(0, depth.current - 1);
      if (depth.current === 0) hover(false);
    },
    onDrop: (event: DragEvent) => {
      if (!hasFiles(event)) return;
      event.preventDefault();
      depth.current = 0;
      hover(false);
      const next = event.dataTransfer.files[0];
      if (next && !disabled) take(next);
    },
  };

  return (
    <div role="group" aria-labelledby={headingId} className="upload-extra">
      <div {...dropTarget} className="upload-extra-zone" data-lit={lit}>
        <div className="flex min-w-0 flex-1 flex-col gap-2">
          <h2 id={headingId} className="upload-extra-name">
            {title}
            <Badge variant="secondary">Optional</Badge>
            <span className="upload-extra-detail">{detail}</span>
          </h2>
          {file ? (
            <>
              <p className="upload-extra-file" title={file.name}>
                {file.name}
              </p>
              <p className="upload-size">{lit ? "Drop to use the new file instead" : formatBytes(file.size)}</p>
            </>
          ) : (
            <>
              <p className="upload-extra-prompt">{lit ? "Drop to use this file" : prompt}</p>
              <p className="upload-formats">{formats}</p>
            </>
          )}
        </div>
        {file ? (
          <Button
            ref={removeRef}
            type="button"
            variant="outline"
            disabled={disabled}
            onClick={() => {
              setError(null);
              refocus.current = true;
              onClear();
            }}
            aria-label={`Remove ${file.name}`}
          >
            <X data-icon="inline-start" strokeWidth={1.5} />
            Remove
          </Button>
        ) : (
          <Button ref={chooseRef} type="button" variant="outline" disabled={disabled} onClick={choose}>
            {chooseLabel}
          </Button>
        )}
      </div>
      {error && (
        <p role="alert" className="upload-problem">
          {error}
        </p>
      )}
      {children}
    </div>
  );
}
