"use client";

// Target practice for the tennis serve: set a target zone in the service box for each block (the serves you call
// one target for: wide, body or T), show it big on a propped-up phone or iPad while you serve, and copy the
// `targets:` snippet for the serve session's config. No server and no network: everything stays in this browser
// (localStorage). The numbers here are settings the player chooses (ASSUMED), not measurements.

import { useId, useState } from "react";
import { Maximize2, Plus, Trash2 } from "lucide-react";
import { HonestyTag, Segment, Segments } from "@/components/ghost/blocks";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { cn } from "@/lib/utils";
import { look } from "../look";
import { AimScreen, SnippetPanel, storedHook } from "./on-court";
import { ServeCourt } from "./serve-court";
import {
  MAX_FROM_CENTRE_M,
  SERVE_EMPTY,
  SERVE_PRESETS,
  SERVE_STORAGE_KEY,
  STANDARD_ZONE,
  TIGHT_ZONE,
  describeServe,
  inBox,
  isStandardZone,
  isTightZone,
  nextCall,
  parseServeSaved,
  place,
  presetTarget,
  serveYaml,
  sizeWords,
  type Call,
  type ServeSaved,
  type ServeTarget,
  type Side,
} from "./serve-target";

const useSaved = storedHook<ServeSaved>(SERVE_STORAGE_KEY, parseServeSaved);

const TITLE: Record<Call, string> = { wide: "Wide", body: "Body", T: "T" };
const SIDE_WORDS: Record<Side, string> = { deuce: "Deuce box", ad: "Ad box" };
const round2 = (v: number) => Math.round(v * 100) / 100;

export function ServePage() {
  const [saved, save] = useSaved();
  const [aiming, setAiming] = useState(false);
  const ids = { x: useId(), y: useId(), w: useId(), d: useId(), court: useId(), calls: useId() };
  const t = saved.blocks[saved.current] ?? SERVE_EMPTY.blocks[0];
  const side = saved.side;
  const yaml = serveYaml(saved.blocks, side);
  const free = nextCall(saved.blocks);

  const update = (patch: Partial<ServeTarget>) => {
    const blocks = saved.blocks.map((b, i) => (i === saved.current ? inBox({ ...b, ...patch }) : b));
    save({ ...saved, blocks });
  };
  const addBlock = () => {
    if (!free) return;
    const blocks = [...saved.blocks, presetTarget(free, { half_width_m: t.half_width_m, half_depth_m: t.half_depth_m })];
    save({ ...saved, blocks, current: blocks.length - 1 });
  };
  const removeBlock = () => {
    if (saved.blocks.length < 2) return;
    const blocks = saved.blocks.filter((_, i) => i !== saved.current);
    save({ ...saved, blocks, current: Math.max(0, saved.current - 1) });
  };
  const taken = new Set(saved.blocks.filter((_, i) => i !== saved.current).map((b) => b.name));

  if (aiming) {
    return (
      <AimScreen kicker="You call" name={TITLE[t.name]} words={`${describeServe(t, side)}.`} doneLabel="Done: back to setting the target" onDone={() => setAiming(false)}>
        <ServeCourt target={t} side={side} big className="block h-auto max-h-full w-full portrait:max-h-[62svh] landscape:max-h-[88svh]" />
      </AimScreen>
    );
  }

  return (
    <div className="grid gap-8 lg:grid-cols-[minmax(0,1.1fr)_minmax(320px,1fr)] landscape:md:grid-cols-[minmax(0,1.1fr)_minmax(300px,1fr)]">
      {/* The box: tap or drag to place the zone */}
      <section aria-labelledby={ids.court} className="flex min-w-0 flex-col gap-3">
        <div className="flex flex-wrap items-baseline justify-between gap-x-4 gap-y-1">
          <h2 id={ids.court}>
            <span className={cn(look.label, "text-foreground")}>Block {TITLE[t.name]}: the target</span>
          </h2>
          <span className="text-[13px] text-(--soft)">Tap or drag in the box. Arrow keys move it too.</span>
        </div>
        <div className="mx-auto w-full max-w-[560px] border p-2 sm:p-3">
          <ServeCourt
            target={t}
            side={side}
            onMove={(from_centre_m, from_net_m) => update({ from_centre_m, from_net_m })}
            className="block h-auto w-full"
            label={`The ${side} service box from behind you, net at the bottom. The zone for block ${TITLE[t.name]} is ${describeServe(t, side)}. Tap to move it, or use the arrow keys.`}
          />
        </div>
        <p className="text-[14px] leading-relaxed text-(--soft)" aria-live="polite">
          <HonestyTag label="ASSUMED" /> <span className="text-foreground">{describeServe(t, side)}</span>: {sizeWords(t)}. A target you set, not a
          measurement. Seen from behind you as you serve, the net at the bottom.
        </p>
        <div className="grid grid-cols-2 gap-3 sm:max-w-md">
          <label htmlFor={ids.x} className="flex flex-col gap-1.5">
            <span className={cn(look.label, "text-muted-foreground")}>From centre line, m</span>
            <Input id={ids.x} type="number" inputMode="decimal" step={0.05} min={0} max={MAX_FROM_CENTRE_M} value={t.from_centre_m} onChange={(e) => e.target.value !== "" && update({ from_centre_m: Number(e.target.value) })} />
          </label>
          <label htmlFor={ids.y} className="flex flex-col gap-1.5">
            <span className={cn(look.label, "text-muted-foreground")}>Beyond the net, m</span>
            <Input id={ids.y} type="number" inputMode="decimal" step={0.05} min={0.05} max={6.4} value={t.from_net_m} onChange={(e) => e.target.value !== "" && update({ from_net_m: Number(e.target.value) })} />
          </label>
        </div>
      </section>

      {/* The block: which target you call, the side, the zone's size; then on court */}
      <section aria-label="This block" className="flex min-w-0 flex-col gap-6">
        <div className="flex flex-col gap-2">
          <span className={cn(look.label, "text-muted-foreground")}>Blocks</span>
          <div className="flex flex-wrap items-center gap-2">
            <Segments aria-label="Which block" className="flex-wrap">
              {saved.blocks.map((b, i) => (
                <Segment key={b.name} pressed={i === saved.current} onClick={() => save({ ...saved, current: i })}>
                  {TITLE[b.name]}
                </Segment>
              ))}
            </Segments>
            <Button variant="outline" onClick={addBlock} disabled={!free}>
              <Plus aria-hidden /> Add block
            </Button>
            {saved.blocks.length > 1 && (
              <Button variant="ghost" onClick={removeBlock} aria-label={`Remove block ${TITLE[t.name]}`}>
                <Trash2 aria-hidden /> Remove
              </Button>
            )}
          </div>
          <span className="text-[13px] text-(--soft)">A block is the serves you call one target for. Each target has one block.</span>
        </div>

        <fieldset className="flex flex-col gap-2" aria-describedby={ids.calls}>
          <legend className={cn(look.label, "mb-2 text-muted-foreground")}>You call</legend>
          <div className="grid gap-2 sm:grid-cols-3 lg:grid-cols-1 xl:grid-cols-3">
            {SERVE_PRESETS.map((p) => {
              const on = t.name === p.id;
              const used = taken.has(p.id);
              return (
                <button
                  key={p.id}
                  type="button"
                  aria-pressed={on}
                  disabled={used}
                  onClick={() => update({ name: p.id, from_centre_m: p.from_centre_m, from_net_m: p.from_net_m })}
                  className={cn(
                    "flex min-h-11 flex-col items-start gap-1 border px-3 py-2.5 text-left transition-colors disabled:cursor-not-allowed disabled:opacity-45",
                    on ? "border-foreground text-foreground" : "text-(--soft) enabled:hover:border-(--line-strong) enabled:hover:text-foreground",
                  )}
                >
                  <span className="flex w-full items-baseline justify-between gap-2 text-[15px] text-foreground">
                    {p.title}
                    <kbd className="font-mono text-[11px] text-muted-foreground">{p.key}</kbd>
                  </span>
                  <span className="text-[12.5px] leading-snug">{used ? "Another block calls it." : place(p.from_centre_m, p.from_net_m)}</span>
                </button>
              );
            })}
          </div>
          <span id={ids.calls} className="text-[13px] text-(--soft)">
            Picking one moves the zone to its starting point; move it from there. The key is the one the label page tags the serve with.
          </span>
        </fieldset>

        <div className="flex flex-col gap-2">
          <span className={cn(look.label, "text-muted-foreground")}>You serve into</span>
          <Segments aria-label="Which service box you serve into">
            {(["deuce", "ad"] as const).map((s) => (
              <Segment key={s} pressed={side === s} onClick={() => save({ ...saved, side: s })}>
                {SIDE_WORDS[s]}
              </Segment>
            ))}
          </Segments>
          <span className="text-[13px] text-(--soft)">One side a session, for every block: the label page&apos;s side must be the same.</span>
        </div>

        <div className="flex flex-col gap-2">
          <span className={cn(look.label, "text-muted-foreground")}>Size of the zone</span>
          <Segments aria-label="Size of the zone">
            <Segment pressed={isStandardZone(t)} onClick={() => update({ ...STANDARD_ZONE })}>
              Standard
            </Segment>
            <Segment pressed={isTightZone(t)} onClick={() => update({ ...TIGHT_ZONE })}>
              Tight
            </Segment>
          </Segments>
          <div className="grid grid-cols-2 gap-3 sm:max-w-md">
            <label htmlFor={ids.w} className="flex flex-col gap-1.5">
              <span className={cn(look.label, "text-muted-foreground")}>Width, m</span>
              <Input id={ids.w} type="number" inputMode="decimal" step={0.1} min={0.1} max={4.1} value={round2(t.half_width_m * 2)} onChange={(e) => e.target.value !== "" && update({ half_width_m: Number(e.target.value) / 2 })} />
            </label>
            <label htmlFor={ids.d} className="flex flex-col gap-1.5">
              <span className={cn(look.label, "text-muted-foreground")}>Depth, m</span>
              <Input id={ids.d} type="number" inputMode="decimal" step={0.1} min={0.1} max={6.4} value={round2(t.half_depth_m * 2)} onChange={(e) => e.target.value !== "" && update({ half_depth_m: Number(e.target.value) / 2 })} />
            </label>
          </div>
          <span className="text-[13px] text-(--soft)">
            Standard is {round2(STANDARD_ZONE.half_width_m * 2).toFixed(1)} m across and {round2(STANDARD_ZONE.half_depth_m * 2).toFixed(1)} m deep. Tight
            is for when you already hit it.
          </span>
        </div>

        <Button onClick={() => setAiming(true)} className="self-start">
          <Maximize2 aria-hidden /> Show it on court
        </Button>

        <SnippetPanel
          yaml={yaml}
          title="For the session's session.yaml"
          label="The targets: snippet for the serve session's session.yaml"
          empty="Add a block to get the snippet."
          copiedWords="Copied. Paste it at the end of the serve session's session.yaml."
        >
          Paste it into the serve session&apos;s session.yaml, check it with <code>python -m serve targets session.yaml --labels LOG</code>, then build the
          table with <code>--targets session.yaml</code>. The report&apos;s Target practice then counts each block&apos;s serves in its own zone. Nothing
          leaves this browser: the targets are kept on this device only.
        </SnippetPanel>
      </section>
    </div>
  );
}
