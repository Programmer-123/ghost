"use client";

// Target practice on court: set a target for each block, show it big on a propped-up phone or iPad while you play,
// and copy the `targets:` snippet for session.yaml. A block is either a drive's front-wall box (as before) or a
// squash shot (shots.ts) with a front-wall box, a floor landing zone for the first bounce, or both. The camera spot
// says which parts the camera can see (PREDICTED): a part it can't see is greyed out, with why, and the report
// never scores it. No server and no network: everything stays in this browser (localStorage). The targets are
// settings the player chooses (ASSUMED), not measurements.

import { useId, useState } from "react";
import { Maximize2, Plus, RotateCcw, Trash2 } from "lucide-react";
import { Segment, Segments, SelectField, Tag } from "@/components/ghost/blocks";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { cn } from "@/lib/utils";
import { look } from "../look";
import { FloorZone } from "./floor-zone";
import { AimScreen, SnippetPanel, storedHook } from "./on-court";
import { PART_WORDS, SHOTS, SPOTS, cover, presetSeen, shotOf, spotOfId, withShot, type Cover, type Spot } from "./shots";
import { TargetWall } from "./target-wall";
import {
  EMPTY,
  FLOOR,
  NAME_MAX,
  PRESETS,
  STANDARD_BOX,
  STORAGE_KEY,
  TIGHT_BOX,
  cleanName,
  describe,
  describeFloor,
  isStandard,
  nextName,
  onFloor,
  onWall,
  parseSaved,
  partsOf,
  spotOf,
  toYaml,
  type Floor,
  type Part,
  type Saved,
  type ShotId,
  type SpotId,
  type Target,
} from "./target";

const useSaved = storedHook<Saved>(STORAGE_KEY, parseSaved);

const fmt = (v: number) => v.toFixed(2);
const NO_SHOT = "";

// ---- the page -----------------------------------------------------------------------------------------------------

export function TargetPage() {
  const [saved, save] = useSaved();
  const [aiming, setAiming] = useState(false);
  const ids = { name: useId(), x: useId(), y: useId(), wall: useId(), floor: useId(), fx: useId(), fz: useId(), shot: useId(), spot: useId() };
  const t = saved.blocks[saved.current] ?? EMPTY.blocks[0];
  const spotId = spotOf(saved);
  const spot = spotOfId(spotId);
  const yaml = toYaml(saved.blocks, spotId);
  const standard = isStandard(t);
  const shot = shotOf(t.shot);
  const parts = partsOf(t);
  const covers = Object.fromEntries(parts.map((p) => [p, spot ? cover(spot, saved.hand, t, p) : null])) as Partial<Record<Part, Cover | null>>;

  const setBlock = (next: Target) => save({ ...saved, blocks: saved.blocks.map((b, i) => (i === saved.current ? onWall(next) : b)) });
  const update = (patch: Partial<Target>) => setBlock({ ...t, ...patch });
  const updateFloor = (patch: Partial<Floor>) => t.floor && update({ floor: onFloor({ ...t.floor, ...patch }) });
  const pickShot = (id: string) => {
    if (id === NO_SHOT) {
      // back to a drive's box alone: the block keeps its box and loses its shot, parts and floor zone
      setBlock({ name: t.name, x_m: t.x_m, y_m: t.y_m, half_width_m: t.half_width_m, half_height_m: t.half_height_m });
      return;
    }
    setBlock(withShot(t, id as ShotId));
  };
  const togglePart = (p: Part) => {
    const on = parts.includes(p);
    if (on && parts.length === 1) return; // a target needs at least one part
    update({ parts: on ? parts.filter((q) => q !== p) : [...parts, p].sort((a, b) => (a === "wall" ? -1 : b === "wall" ? 1 : 0)) });
  };
  const addBlock = () => {
    const blocks = [...saved.blocks, { ...t, name: nextName(saved.blocks) }];
    save({ ...saved, blocks, current: blocks.length - 1 });
  };
  const removeBlock = () => {
    if (saved.blocks.length < 2) return;
    const blocks = saved.blocks.filter((_, i) => i !== saved.current);
    save({ ...saved, blocks, current: Math.max(0, saved.current - 1) });
  };
  if (aiming) return <AimView target={t} hand={saved.hand} spot={spot} onDone={() => setAiming(false)} />;

  const name = cleanName(t.name);
  const anyShot = saved.blocks.some((b) => b.shot);
  return (
    <div className="grid gap-8 lg:grid-cols-[minmax(0,1.35fr)_minmax(320px,1fr)] landscape:md:grid-cols-[minmax(0,1.35fr)_minmax(300px,1fr)]">
      <div className="flex min-w-0 flex-col gap-8">
        {/* The front wall: tap or drag to place the target */}
        {parts.includes("wall") && (
          <section aria-labelledby={ids.wall} className="flex min-w-0 flex-col gap-3">
            <div className="flex flex-wrap items-baseline justify-between gap-x-4 gap-y-1">
              <h2 id={ids.wall}>
                <span className={cn(look.label, "text-foreground")}>
                  Block {name || "(no name)"}: {shot ? "the front-wall box" : "the target"}
                </span>
              </h2>
              <span className="text-[13px] text-(--soft)">Tap or drag on the wall. Arrow keys move it too.</span>
            </div>
            <div className="border p-2 sm:p-3">
              <TargetWall
                target={t}
                hand={saved.hand}
                seen={covers.wall?.scored ?? true}
                onMove={(x_m, y_m) => update({ x_m, y_m })}
                className="block h-auto w-full"
                label={`Front wall. The target for block ${name || "with no name"} is ${describe(t)}. Tap to move it, or use the arrow keys.`}
              />
            </div>
            <p className="text-[14px] leading-relaxed text-(--soft)" aria-live="polite">
              <span className="text-foreground">{describe(t)}</span>. The zone reaches <span className={look.value}>{fmt(t.half_width_m)} m</span> either
              side and <span className={look.value}>{fmt(t.half_height_m)} m</span> above and below
              {standard ? ": shotq's standard zone." : "."}
            </p>
            {shot && <CoverNote cover={covers.wall} spot={spot} />}
            <div className="grid grid-cols-2 gap-3 sm:max-w-md">
              <label htmlFor={ids.x} className="flex flex-col gap-1.5">
                <span className={cn(look.label, "text-muted-foreground")}>From side wall, m</span>
                <Input id={ids.x} type="number" inputMode="decimal" step={0.05} min={0} max={6.4} value={t.x_m} onChange={(e) => e.target.value !== "" && update({ x_m: Number(e.target.value) })} />
              </label>
              <label htmlFor={ids.y} className="flex flex-col gap-1.5">
                <span className={cn(look.label, "text-muted-foreground")}>Height, m</span>
                <Input id={ids.y} type="number" inputMode="decimal" step={0.05} min={0} max={4.57} value={t.y_m} onChange={(e) => e.target.value !== "" && update({ y_m: Number(e.target.value) })} />
              </label>
            </div>
          </section>
        )}

        {/* The floor from above: the landing zone for the first bounce */}
        {parts.includes("floor") && t.floor && (
          <section aria-labelledby={ids.floor} className="flex min-w-0 flex-col gap-3">
            <div className="flex flex-wrap items-baseline justify-between gap-x-4 gap-y-1">
              <h2 id={ids.floor}>
                <span className={cn(look.label, "text-foreground")}>Block {name || "(no name)"}: the floor zone</span>
              </h2>
              <span className="text-[13px] text-(--soft)">Where the first bounce should land. Tap, drag or arrow keys.</span>
            </div>
            <div className="mx-auto w-full max-w-md border p-2 sm:p-3">
              <FloorZone
                floor={t.floor}
                hand={saved.hand}
                seen={covers.floor?.scored ?? true}
                camera={spot ? [spot.from_forehand_wall_m, spot.from_front_wall_m] : undefined}
                onMove={(x_m, z_m) => updateFloor({ x_m, z_m })}
                className="block h-auto w-full"
                label={`The floor from above. The floor zone for block ${name || "with no name"}: ${describeFloor(t.floor)}. Tap to move it, or use the arrow keys.`}
              />
            </div>
            <p className="text-[14px] leading-relaxed text-(--soft)" aria-live="polite">
              <span className="text-foreground">{describeFloor(t.floor)}</span>.
            </p>
            <CoverNote cover={covers.floor} spot={spot} />
            <div className="grid grid-cols-2 gap-3 sm:max-w-md">
              <label htmlFor={ids.fx} className="flex flex-col gap-1.5">
                <span className={cn(look.label, "text-muted-foreground")}>From side wall, m</span>
                <Input id={ids.fx} type="number" inputMode="decimal" step={0.05} min={0} max={FLOOR.width_m} value={t.floor.x_m} onChange={(e) => e.target.value !== "" && updateFloor({ x_m: Number(e.target.value) })} />
              </label>
              <label htmlFor={ids.fz} className="flex flex-col gap-1.5">
                <span className={cn(look.label, "text-muted-foreground")}>From front wall, m</span>
                <Input id={ids.fz} type="number" inputMode="decimal" step={0.05} min={0} max={FLOOR.length_m} value={t.floor.z_m} onChange={(e) => e.target.value !== "" && updateFloor({ z_m: Number(e.target.value) })} />
              </label>
            </div>
          </section>
        )}
      </div>

      {/* The block: its name, its shot, a preset, the box's size, the camera; then on court */}
      <section aria-label="This block" className="flex min-w-0 flex-col gap-6">
        <div className="flex flex-col gap-2">
          <span className={cn(look.label, "text-muted-foreground")}>Blocks</span>
          <div className="flex flex-wrap items-center gap-2">
            <Segments aria-label="Which block" className="flex-wrap">
              {saved.blocks.map((b, i) => (
                <Segment key={i} pressed={i === saved.current} onClick={() => save({ ...saved, current: i })}>
                  {cleanName(b.name) || "(no name)"}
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
          <Input id={ids.name} value={t.name} maxLength={NAME_MAX} autoComplete="off" spellCheck={false} onChange={(e) => update({ name: e.target.value })} aria-describedby={`${ids.name}-hint`} />
          <span id={`${ids.name}-hint`} className="text-[13px] text-(--soft)">
            The block&apos;s name in session.yaml&apos;s <code>blocks:</code> (the clip&apos;s block).
          </span>
        </label>

        <div className="flex flex-col gap-2">
          <label htmlFor={ids.shot} className={cn(look.label, "text-muted-foreground")}>
            Shot
          </label>
          <SelectField id={ids.shot} value={t.shot ?? NO_SHOT} onChange={(e) => pickShot(e.target.value)} aria-describedby={`${ids.shot}-hint`}>
            <option value={NO_SHOT}>Drive, front-wall box only (as before)</option>
            {SHOTS.map((s) => (
              <option key={s.id} value={s.id}>
                {s.words[0].toUpperCase() + s.words.slice(1)}
                {spot && !presetSeen(spot, saved.hand, s) ? " (camera can't see its preset)" : ""}
              </option>
            ))}
          </SelectField>
          <span id={`${ids.shot}-hint`} className="text-[13px] leading-relaxed text-(--soft)">
            {shot ? (
              <>
                Preset: {shot.about}. <Tag tone="soft">ASSUMED</Tag> {shot.sideWall && "The side-wall hit is not measured: Ghost maps the front wall and the floor only. "}
                {shot.rules}
              </>
            ) : (
              "Pick a shot to set a floor landing zone too, from its preset."
            )}
          </span>
        </div>

        {shot ? (
          <div className="flex flex-col gap-2">
            <span className={cn(look.label, "text-muted-foreground")}>Target parts</span>
            <div className="flex flex-wrap items-center gap-2">
              <Segments aria-label="Which parts of the target count">
                {(["wall", "floor"] as const).map((p) => (
                  <Segment key={p} pressed={parts.includes(p)} onClick={() => togglePart(p)} disabled={parts.includes(p) && parts.length === 1}>
                    {p === "wall" ? "Front-wall box" : "Floor zone"}
                  </Segment>
                ))}
              </Segments>
              <Button variant="ghost" onClick={() => pickShot(shot.id)}>
                <RotateCcw aria-hidden /> Back to the preset
              </Button>
            </div>
            <span className="text-[13px] text-(--soft)">
              {parts.length === 2 ? "In the zone needs both: the front-wall box and the first bounce." : `Only the ${PART_WORDS[parts[0]]} counts.`}
            </span>
          </div>
        ) : (
          <fieldset className="flex flex-col gap-2">
            <legend className={cn(look.label, "mb-2 text-muted-foreground")}>Start from</legend>
            <div className="grid gap-2 sm:grid-cols-3 lg:grid-cols-1 xl:grid-cols-3">
              {PRESETS.map((p) => {
                const on = t.x_m === p.x_m && t.y_m === p.y_m;
                return (
                  <button
                    key={p.id}
                    type="button"
                    aria-pressed={on}
                    onClick={() => update({ x_m: p.x_m, y_m: p.y_m })}
                    className={cn(
                      "flex min-h-11 flex-col items-start gap-1 border px-3 py-2.5 text-left transition-colors",
                      on ? "border-foreground text-foreground" : "text-(--soft) hover:border-(--line-strong) hover:text-foreground",
                    )}
                  >
                    <span className="text-[15px] text-foreground">{p.title}</span>
                    <span className="text-[12.5px] leading-snug">{p.detail}</span>
                  </button>
                );
              })}
            </div>
          </fieldset>
        )}

        {parts.includes("wall") && (
          <div className="flex flex-col gap-2">
            <span className={cn(look.label, "text-muted-foreground")}>Size of the front-wall box</span>
            <Segments aria-label="Size of the zone">
              <Segment pressed={standard} onClick={() => update({ ...STANDARD_BOX })}>
                Standard
              </Segment>
              <Segment pressed={t.half_width_m === TIGHT_BOX.half_width_m && t.half_height_m === TIGHT_BOX.half_height_m} onClick={() => update({ ...TIGHT_BOX })}>
                Tight
              </Segment>
            </Segments>
            <span className="text-[13px] text-(--soft)">Standard is shotq&apos;s zone. Tight is for when you already hit it.</span>
          </div>
        )}

        <div className="flex flex-col gap-2">
          <span className={cn(look.label, "text-muted-foreground")}>You play</span>
          <Segments aria-label="Which hand you play with">
            <Segment pressed={saved.hand === "right"} onClick={() => save({ ...saved, hand: "right" })}>
              Right-handed
            </Segment>
            <Segment pressed={saved.hand === "left"} onClick={() => save({ ...saved, hand: "left" })}>
              Left-handed
            </Segment>
          </Segments>
        </div>

        {anyShot && <SpotPicker saved={saved} save={save} id={ids.spot} />}

        <Button onClick={() => setAiming(true)} disabled={!name} className="self-start">
          <Maximize2 aria-hidden /> Show it on court
        </Button>
        {!name && <p className="text-[13px] text-destructive">Give the block a name first.</p>}

        <SnippetPanel
          yaml={yaml}
          title="For session.yaml"
          label="The targets: snippet for session.yaml"
          empty="Name a block to get the snippet."
          copiedWords="Copied. Paste it at the end of session.yaml."
        >
          Paste it into the session&apos;s session.yaml, then check it with <code>python -m targetmode check</code>. The report then counts each
          block&apos;s shots in its own target{anyShot ? ", scoring only the parts the camera spot can see" : ""}. Nothing leaves this browser: the
          targets are kept on this device only.
        </SnippetPanel>
      </section>
    </div>
  );
}

/** Whether the chosen spot can see one part of the block's target (PREDICTED), and why not. */
function CoverNote({ cover: c, spot }: { cover: Cover | null | undefined; spot: Spot | undefined }) {
  if (!spot) return <p className="text-[13px] text-(--soft)">No camera spot set: the report scores every part and says it did not check what the camera sees.</p>;
  if (!c) return null;
  return (
    <p className={cn("text-[13px] leading-relaxed", c.scored ? "text-(--soft)" : "text-foreground")} role="status">
      <span className={look.value}>
        {c.n_in} of {c.n}
      </span>{" "}
      points of the {PART_WORDS[c.part]} in view from {spot.words} <Tag tone="ghost">PREDICTED</Tag>{" "}
      {c.scored ? "Scored." : <>Not scored: {c.why}.</>}
    </p>
  );
}

/** The camera spot: where the tripod stands decides which target parts can be scored (PREDICTED). */
function SpotPicker({ saved, save, id }: { saved: Saved; save: (s: Saved) => void; id: string }) {
  const current = spotOf(saved);
  const spot = spotOfId(current);
  const hidden = spot
    ? saved.blocks.flatMap((b) =>
        b.shot
          ? partsOf(b).flatMap((p) => {
              const c = cover(spot, saved.hand, b, p);
              return c && !c.scored ? [`${cleanName(b.name) || "(no name)"}: ${PART_WORDS[p]}`] : [];
            })
          : [],
      )
    : [];
  const pick = (s: SpotId) => save({ ...saved, spot: s });
  return (
    <div className="flex flex-col gap-2">
      <span className={cn(look.label, "text-muted-foreground")} id={id}>
        Camera spot
      </span>
      <Segments aria-label="Camera spot" className="flex-wrap">
        {SPOTS.map((s) => (
          <Segment key={s.id} pressed={current === s.id} onClick={() => pick(s.id)}>
            {s.title}
          </Segment>
        ))}
        <Segment pressed={current === "none"} onClick={() => pick("none")}>
          Not set
        </Segment>
      </Segments>
      <span className="text-[13px] leading-relaxed text-(--soft)">
        {spot ? (
          <>
            {spot.detail} <Tag tone="soft">ASSUMED</Tag>{" "}
            {hidden.length ? (
              <>
                Greyed out, never scored from here: <span className="text-foreground">{hidden.join("; ")}</span> <Tag tone="ghost">PREDICTED</Tag>
              </>
            ) : (
              <>
                Every target part is in view from here <Tag tone="ghost">PREDICTED</Tag>
              </>
            )}
          </>
        ) : (
          "The snippet leaves camera_spot: out, so the report can't check which parts the camera sees."
        )}
      </span>
    </div>
  );
}

/** The on-court view: the block's name, "Aim here", and the front wall and/or the floor, as big as the screen allows. */
function AimView({ target, hand, spot, onDone }: { target: Target; hand: "right" | "left"; spot: Spot | undefined; onDone: () => void }) {
  const shot = shotOf(target.shot);
  const parts = partsOf(target);
  const seen = (p: Part) => (spot ? (cover(spot, hand, target, p)?.scored ?? true) : true);
  const words = [parts.includes("wall") ? describe(target) : "", parts.includes("floor") && target.floor ? describeFloor(target.floor) : ""].filter(Boolean);
  const both = parts.length === 2 && Boolean(target.floor);
  return (
    <AimScreen
      kicker={shot ? `Block · ${shot.words}` : "Block"}
      name={cleanName(target.name)}
      words={`${words.join("; ")}.`}
      doneLabel="Done: back to setting the target"
      onDone={onDone}
    >
      <div className={cn("flex h-full w-full items-center justify-center gap-4", both && "portrait:flex-col")}>
        {parts.includes("wall") && (
          <TargetWall
            target={target}
            hand={hand}
            big
            seen={seen("wall")}
            className={cn("block h-auto max-h-full w-full min-w-0", both ? "portrait:max-h-[34svh] landscape:max-h-[80svh] landscape:w-[58%]" : "portrait:max-h-[62svh] landscape:max-h-[88svh]")}
          />
        )}
        {parts.includes("floor") && target.floor && (
          <FloorZone
            floor={target.floor}
            hand={hand}
            big
            seen={seen("floor")}
            className={cn("block h-auto max-h-full w-auto min-w-0", both ? "portrait:max-h-[36svh] landscape:max-h-[82svh]" : "portrait:max-h-[62svh] landscape:max-h-[88svh]")}
          />
        )}
      </div>
    </AimScreen>
  );
}
