"use client";

// Target practice for tennis groundstrokes: set a target zone in the half court beyond the net for each block
// (a forehand or backhand, cross-court or down the line, deep or a short angle, or your own rectangle), show it big
// on a propped-up phone or iPad while you rally, and copy the `groundstrokes:` snippet for session.yaml. The
// remembering, the screen wake lock, the on-court view and the snippet panel are on-court.tsx's, shared with the
// squash and serve pages. No server and no network: everything stays in this browser (localStorage). Every number
// here is a setting the player chooses (ASSUMED), not a measurement.

import { useId, useState } from "react";
import { Maximize2, Plus, Trash2 } from "lucide-react";
import { HonestyTag, Segment, Segments } from "@/components/ghost/blocks";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { cn } from "@/lib/utils";
import { look } from "../../look";
import { AimScreen, SnippetPanel, storedHook } from "../on-court";
import { GroundCourt } from "./ground-court";
import {
  AIMS,
  AIM_WORDS,
  COURT,
  LENGTHS,
  LENGTH_PRESETS,
  NAME_MAX,
  STORAGE_KEY,
  EMPTY,
  STROKES,
  cleanName,
  crossSign,
  describe,
  moveTo,
  nextName,
  onCourt,
  parseSaved,
  sizeNote,
  toYaml,
  zoneOf,
  type Block,
  type Hand,
  type Saved,
  type Zone,
} from "./ground";

const useSaved = storedHook<Saved>(STORAGE_KEY, parseSaved);

type Edge = keyof Zone;
const EDGES: { key: Edge; label: string; min: number; max: number }[] = [
  { key: "side_from_m", label: "Left edge, m (+ right)", min: -COURT.half_width_m, max: COURT.half_width_m },
  { key: "side_to_m", label: "Right edge, m (+ right)", min: -COURT.half_width_m, max: COURT.half_width_m },
  { key: "depth_from_m", label: "Near edge, m past net", min: 0, max: COURT.baseline_m },
  { key: "depth_to_m", label: "Far edge, m past net", min: 0, max: COURT.baseline_m },
];

/** A zone edge typed by hand: kept as typed until Enter or leaving the field. */
function EdgeInput({ edge, value, onCommit }: { edge: (typeof EDGES)[number]; value: number; onCommit: (v: number) => void }) {
  const [draft, setDraft] = useState<string | null>(null);
  const commit = () => {
    if (draft !== null && draft.trim() !== "" && Number.isFinite(Number(draft))) onCommit(Number(draft));
    setDraft(null);
  };
  return (
    <Input
      type="number"
      inputMode="decimal"
      step={0.05}
      min={edge.min}
      max={edge.max}
      value={draft ?? value.toFixed(2)}
      onChange={(ev) => setDraft(ev.target.value)}
      onBlur={commit}
      onKeyDown={(ev) => ev.key === "Enter" && commit()}
    />
  );
}

function Choice<T extends string>({ title, options, chosen, onPick, words }: { title: string; options: readonly T[]; chosen: T | null; onPick: (v: T) => void; words: (v: T) => [string, string] }) {
  return (
    <fieldset className="flex flex-col gap-2">
      <legend className={cn(look.label, "mb-2 text-muted-foreground")}>{title}</legend>
      <div className={cn("grid gap-2", options.length === 3 ? "grid-cols-1 sm:grid-cols-3" : "grid-cols-2")}>
        {options.map((o) => {
          const on = chosen === o;
          const [name, detail] = words(o);
          return (
            <button
              key={o}
              type="button"
              aria-pressed={on}
              onClick={() => onPick(o)}
              className={cn(
                "flex min-h-11 flex-col items-start gap-1 border px-3 py-2.5 text-left transition-colors",
                on ? "border-foreground text-foreground" : "text-(--soft) hover:border-(--line-strong) hover:text-foreground",
              )}
            >
              <span className="text-[15px] text-foreground">{name}</span>
              <span className="text-[12.5px] leading-snug">{detail}</span>
            </button>
          );
        })}
      </div>
    </fieldset>
  );
}

export function GroundPage() {
  const [saved, save] = useSaved();
  const [aiming, setAiming] = useState(false);
  const ids = { name: useId(), court: useId(), edges: useId() };
  const b = saved.blocks[saved.current] ?? EMPTY.blocks[0];
  const hand = saved.hand;
  const z = zoneOf(b, hand);
  const yaml = toYaml(saved);
  const name = cleanName(b.name);
  const words = describe(b, hand);
  const note = sizeNote(z);

  const put = (next: Block) => save({ ...saved, blocks: saved.blocks.map((x, i) => (i === saved.current ? next : x)) });
  const preset = (patch: Partial<Block>) => put({ ...b, ...patch, mode: "preset" });
  // Moving or typing an edge makes the zone your own, starting from the one on screen.
  const custom = (zone: Zone) => put({ ...b, mode: "custom", zone });
  const addBlock = () => {
    const blocks = [...saved.blocks, { ...b, name: nextName(saved.blocks) }];
    save({ ...saved, blocks, current: blocks.length - 1 });
  };
  const removeBlock = () => {
    if (saved.blocks.length < 2) return;
    const blocks = saved.blocks.filter((_, i) => i !== saved.current);
    save({ ...saved, blocks, current: Math.max(0, saved.current - 1) });
  };

  if (aiming) {
    return (
      <AimScreen kicker="Block" name={name} words={`${words}.`} doneLabel="Done: back to setting the target" onDone={() => setAiming(false)}>
        <GroundCourt zone={z} big label={`The court from behind you, net across the middle. Aim at the zone: ${words}.`} className="block h-auto max-h-full w-full portrait:max-h-[62svh] landscape:max-h-[88svh]" />
      </AimScreen>
    );
  }

  return (
    <div className="grid gap-8 lg:grid-cols-[minmax(0,1fr)_minmax(340px,1.1fr)] landscape:md:grid-cols-[minmax(0,1fr)_minmax(320px,1.1fr)]">
      <section aria-labelledby={ids.court} className="flex min-w-0 flex-col gap-3">
        <div className="flex flex-wrap items-baseline justify-between gap-x-4 gap-y-1">
          <h2 id={ids.court}>
            <span className={cn(look.label, "text-foreground")}>Block {name || "(no name)"}: the target</span>
          </h2>
          <span className="text-[13px] text-(--soft)">Tap or drag on the court for your own zone. Arrow keys move it too.</span>
        </div>
        <div className="mx-auto w-full max-w-[460px] border p-2 sm:p-3">
          <GroundCourt
            zone={z}
            onMove={(s, d) => custom(moveTo(z, s, d))}
            className="block h-auto w-full"
            label={`The court from behind you, net across the middle. The zone for block ${name || "with no name"} is ${words}. Tap to move it, or use the arrow keys.`}
          />
        </div>
        <p className="text-[14px] leading-relaxed text-(--soft)" aria-live="polite">
          <span className="text-foreground">{words}</span>. <HonestyTag label="ASSUMED" /> your setting, not a measurement. Seen from behind
          you, the far baseline at the top.
        </p>
        {note && <p className="text-[13px] text-(--soft)">{note}</p>}
        <fieldset className="grid grid-cols-2 gap-3 sm:max-w-md" aria-describedby={ids.edges}>
          <legend className="sr-only">The zone&apos;s edges in metres</legend>
          {EDGES.map((e) => (
            <label key={e.key} className="flex flex-col gap-1.5">
              <span className={cn(look.label, "text-muted-foreground")}>{e.label}</span>
              <EdgeInput edge={e} value={z[e.key]} onCommit={(v) => custom(onCourt({ ...z, [e.key]: v }))} />
            </label>
          ))}
          <span id={ids.edges} className="col-span-2 text-[13px] text-(--soft)">
            Side from the centre line, plus to your right as you face the net; depth beyond the net (service line {COURT.service_m.toFixed(2)} m,
            baseline {COURT.baseline_m} m). Typing an edge makes the zone your own.
          </span>
        </fieldset>
      </section>

      <section aria-label="This block" className="flex min-w-0 flex-col gap-6">
        <div className="flex flex-col gap-2">
          <span className={cn(look.label, "text-muted-foreground")}>Blocks</span>
          <div className="flex flex-wrap items-center gap-2">
            <Segments aria-label="Which block" className="flex-wrap">
              {saved.blocks.map((x, i) => (
                <Segment key={i} pressed={i === saved.current} onClick={() => save({ ...saved, current: i })}>
                  {cleanName(x.name) || "(no name)"}
                </Segment>
              ))}
            </Segments>
            <Button variant="outline" onClick={addBlock}>
              <Plus aria-hidden /> Add block
            </Button>
            {saved.blocks.length > 1 && (
              <Button variant="ghost" onClick={removeBlock} aria-label={`Remove block ${name || "with no name"}`}>
                <Trash2 aria-hidden /> Remove
              </Button>
            )}
          </div>
        </div>

        <label htmlFor={ids.name} className="flex flex-col gap-1.5">
          <span className={cn(look.label, "text-muted-foreground")}>Block name</span>
          <Input id={ids.name} value={b.name} maxLength={NAME_MAX} autoComplete="off" spellCheck={false} onChange={(e) => put({ ...b, name: e.target.value })} aria-describedby={`${ids.name}-hint`} />
          <span id={`${ids.name}-hint`} className="text-[13px] text-(--soft)">
            Name this block&apos;s clip the same ({name || "fh-cross"}.mov): the report finds the block&apos;s shots by it.
          </span>
        </label>

        <div className="flex flex-wrap gap-x-8 gap-y-4">
          <div className="flex flex-col gap-2">
            <span className={cn(look.label, "text-muted-foreground")}>Stroke</span>
            <Segments aria-label="Which stroke this block">
              {STROKES.map((s) => (
                <Segment key={s} pressed={b.stroke === s} onClick={() => put({ ...b, stroke: s })}>
                  {s === "forehand" ? "Forehand" : "Backhand"}
                </Segment>
              ))}
            </Segments>
          </div>
          <div className="flex flex-col gap-2">
            <span className={cn(look.label, "text-muted-foreground")}>You play</span>
            <Segments aria-label="Which hand you hold the racket in">
              {(["right", "left"] as Hand[]).map((h) => (
                <Segment key={h} pressed={hand === h} onClick={() => save({ ...saved, hand: h })}>
                  {h === "right" ? "Right-handed" : "Left-handed"}
                </Segment>
              ))}
            </Segments>
          </div>
        </div>

        <Choice
          title="Direction"
          options={AIMS}
          chosen={b.mode === "preset" ? b.aim : null}
          onPick={(aim) => preset({ aim })}
          words={(a) => [a === "cross" ? "Cross-court" : "Down the line", `To your ${crossSign(b.stroke, hand) * (a === "cross" ? 1 : -1) < 0 ? "left" : "right"}`]}
        />
        <Choice
          title="Length"
          options={LENGTHS}
          chosen={b.mode === "preset" ? b.length : null}
          onPick={(length) => preset({ length })}
          words={(l) => [LENGTH_PRESETS[l].title, LENGTH_PRESETS[l].detail]}
        />
        {b.mode === "custom" ? (
          <p className="text-[13px] text-(--soft)">
            Your own zone. Pick a direction or a length to go back to a preset ({AIM_WORDS[b.aim]}).
          </p>
        ) : null}

        <Button onClick={() => setAiming(true)} disabled={!name} className="self-start">
          <Maximize2 aria-hidden /> Show it on court
        </Button>
        {!name && <p className="text-[13px] text-destructive">Give the block a name first.</p>}

        <SnippetPanel
          yaml={yaml}
          title="For the session's session.yaml"
          label="The groundstrokes: snippet for session.yaml"
          empty="Name a block to get the snippet."
          copiedWords="Copied. Paste it at the end of the session's session.yaml."
        >
          Paste it into the session&apos;s session.yaml and check it with <code>python -m groundtarget check</code>. After rallytrack has run on the
          session, <code>python -m groundtarget report</code> counts each block&apos;s shots in its own zone. Nothing leaves this browser: the
          targets are kept on this device only.
        </SnippetPanel>
      </section>
    </div>
  );
}
