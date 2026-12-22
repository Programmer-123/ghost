"use client";

// The one fix, wherever a coach sets it: on the form, or in a reply to a video. Squash has a list to start from; the
// words are always theirs.

import type { ReactNode } from "react";
import { Summary } from "@/components/ghost/blocks";
import { cn } from "@/lib/utils";
import { Label } from "./bits";
import { FIXES } from "./fixes";
import { LIMITS, type Plan } from "./plan";

export const FIELD = "h-12! px-3.5! text-[16px]!"; // 16 px, or an iPhone zooms the page when the field is tapped
export const AREA = "ghost-field h-auto! resize-none px-3.5! py-3! text-[16px]! leading-snug! aria-invalid:border-destructive!";

export function Part({ title, children }: { title: string; children: ReactNode }) {
  return (
    <section className="flex min-w-0 flex-col gap-3.5">
      <h2 className="text-[21px] leading-tight">{title}</h2>
      {children}
    </section>
  );
}

export function Field({ id, label, className, children }: { id: string; label: string; className?: string; children: ReactNode }) {
  return (
    <div className={cn("flex min-w-0 flex-col gap-2", className)}>
      <label htmlFor={id}>
        <Label>{label}</Label>
      </label>
      {children}
    </div>
  );
}

/** What is missing from a field, under it, once somebody has tried to save without it. */
export const needWords = (missing: string | null, id: string, words: string) =>
  missing === id && (
    <span id={`${id}-need`} role="alert" className="text-[13.5px] text-destructive">
      {words}
    </span>
  );

type Fix = Pick<Plan, "fix" | "cue" | "drill">;
type Props = {
  /** Squash, which has a list of fixes. */
  court: boolean;
  fix: Fix;
  onFix: (f: Partial<Fix>) => void;
  ids: { cue: string; drill: string };
  missing: string | null;
  /** The list folded away, where there is a video to look at instead. */
  tucked?: boolean;
  /** The fix can wait for their video. */
  optional?: boolean;
};

export function FixFields({ court, fix, onFix, ids, missing, tucked = false, optional = false }: Props) {
  const list = (
    <div role="group" aria-label="Fixes to start from" className="flex flex-col border">
      {FIXES.map((f) => (
        <button
          key={f.id}
          type="button"
          aria-pressed={fix.fix === f.id}
          onClick={() => onFix({ fix: f.id, cue: f.cue, drill: f.drill })}
          className="flex min-h-12 items-center justify-between gap-3 border-t px-3.5 py-2.5 text-left text-[15px] text-(--soft) transition-colors first:border-t-0 hover:text-foreground aria-pressed:bg-(--accent) aria-pressed:text-foreground"
        >
          {f.title}
          <span aria-hidden className={cn("size-2 shrink-0 border", fix.fix === f.id ? "border-(--ghost) bg-(--ghost)" : "border-(--line-strong)")} />
        </button>
      ))}
    </div>
  );
  return (
    <>
      {optional && <p className="text-[14px] leading-relaxed text-(--soft)">Leave this empty to decide once you&apos;ve seen their video.</p>}
      {court && !tucked && list}
      <Field id={ids.cue} label="What you'll say to them">
        <textarea id={ids.cue} rows={2} value={fix.cue} maxLength={LIMITS.cue} placeholder="One short cue, in your words" className={AREA} onChange={(e) => onFix({ cue: e.target.value })} {...(missing === ids.cue ? { "aria-invalid": true, "aria-describedby": `${ids.cue}-need` } : {})} />
        {needWords(missing, ids.cue, court ? "Pick a fix, or write your own cue." : "Write the one thing to work on.")}
      </Field>
      {court && tucked && (
        <details>
          <Summary>Start from a fix</Summary>
          <div className="pt-1 pb-3">{list}</div>
        </details>
      )}
      <Field id={ids.drill} label="How to practise it (optional)">
        <textarea id={ids.drill} rows={3} value={fix.drill} maxLength={LIMITS.drill} className={AREA} onChange={(e) => onFix({ drill: e.target.value })} />
      </Field>
    </>
  );
}
