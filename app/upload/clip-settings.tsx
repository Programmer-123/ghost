// Optional settings sent with the clip. Auto leaves the field out, so the service works it out
// (services/pipeline/README.md, "Film one clip live"); anything picked here overrides it.

import { useId } from "react";
import { Segments } from "@/components/ghost/blocks";
import type { ClipSettings, Hand, Slowdown, Stroke } from "./process-clip";

type Option<T extends string> = { value: T; label: string };

const HANDS: Option<Hand>[] = [
  { value: "auto", label: "Auto" },
  { value: "R", label: "Right" },
  { value: "L", label: "Left" },
];

const STROKES: Option<Stroke>[] = [
  { value: "auto", label: "Auto" },
  { value: "forehand", label: "Forehand" },
  { value: "backhand", label: "Backhand" },
];

const SLOWDOWNS: Option<Slowdown>[] = [
  { value: "auto", label: "Auto" },
  { value: "1", label: "1×" },
  { value: "4", label: "4×" },
  { value: "8", label: "8×" },
];

const SLOWDOWN_HINTS: Record<Slowdown, string> = {
  auto: "Auto reads the clip’s timing. Slow-motion clips often need it set.",
  "1": "Normal-speed video, such as 60 fps.",
  "4": "Plays 4× slower than real life, such as 120 fps slow motion played at 30 fps.",
  "8": "Plays 8× slower than real life, such as 240 fps slow motion played at 30 fps.",
};

export function ClipSettingsPanel({
  value,
  onChange,
  disabled,
}: {
  value: ClipSettings;
  onChange: (next: ClipSettings) => void;
  disabled: boolean;
}) {
  return (
    <section aria-labelledby="settings-heading" className="upload-settings flex flex-col">
      <div className="upload-head">
        <h2 id="settings-heading">
          <span aria-hidden className="upload-index">
            02
          </span>
          Settings
        </h2>
        <p className="upload-head-note">Optional · Auto works for most clips</p>
      </div>
      <fieldset disabled={disabled} className="flex flex-col">
        <legend className="sr-only">Settings for this clip</legend>
        <Segmented
          label="Hitting hand"
          name="hand"
          options={HANDS}
          value={value.hand}
          onChange={(hand) => onChange({ ...value, hand })}
        />
        <Segmented
          label="Stroke"
          name="stroke"
          options={STROKES}
          value={value.stroke}
          onChange={(stroke) => onChange({ ...value, stroke })}
        />
        <Segmented
          label="Slowdown"
          name="slowdown"
          options={SLOWDOWNS}
          value={value.slowdown}
          onChange={(slowdown) => onChange({ ...value, slowdown })}
          hint={SLOWDOWN_HINTS[value.slowdown]}
        />
      </fieldset>
    </section>
  );
}

/**
 * One setting as a ruled row: its name, then native radios drawn as the shared square segmented control
 * (`Segments`, as a radiogroup; arrow keys move between them; the chosen cell has a white border and white text).
 */
function Segmented<T extends string>({
  label,
  name,
  options,
  value,
  onChange,
  hint,
}: {
  label: string;
  name: string;
  options: Option<T>[];
  value: T;
  onChange: (next: T) => void;
  hint?: string;
}) {
  const id = useId();
  return (
    <div className="upload-setting">
      <span id={`${id}-label`} className="upload-setting-label">
        {label}
      </span>
      <Segments
        role="radiogroup"
        aria-label={label}
        aria-labelledby={`${id}-label`}
        aria-describedby={hint ? `${id}-hint` : undefined}
      >
        {options.map((option) => (
          <label key={option.value}>
            <input
              type="radio"
              name={name}
              value={option.value}
              checked={value === option.value}
              onChange={() => onChange(option.value)}
              className="sr-only"
            />
            <span className="ghost-segment">{option.label}</span>
          </label>
        ))}
      </Segments>
      {hint && (
        <p id={`${id}-hint`} className="upload-hint">
          {hint}
        </p>
      )}
    </div>
  );
}
