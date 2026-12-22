"use client";

// Target practice for a player on a phone: pick a shot and how hard you'll hit it, see on one picture of the court
// where to hit and where it should land, then tap Start and prop the phone up. A partner taps In or Out for each
// ball, and at the end the set's hit rate sits next to the last set at the same target (tally.ts, COUNTED BY HAND).
// A shot is judged by where its first bounce lands (the floor box); the wall box is a guide that sits lower the
// harder you hit (pace.ts, PREDICTED). Sizes, exact numbers, what counts and which hand are under "Change the
// target". What only a filmed session needs (block names, the camera's spot and what it can see, the session.yaml
// snippet) is under "For developers". No server and no network: everything stays in this browser (localStorage).
// The targets are settings the player chooses (ASSUMED), not measurements.

import { useId, useState } from "react";
import { Play, Plus, RotateCcw, SkipForward, Trash2 } from "lucide-react";
import { Segment, Segments, Summary, Tag } from "@/components/ghost/blocks";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { cn } from "@/lib/utils";
import { DevCommand, ForDevelopers } from "../for-developers";
import { YOU_COLOUR } from "../colours";
import { look } from "../look";
import { CourtView } from "./court-view";
import { AimScreen, SnippetPanel, storedHook } from "./on-court";
import { PACE_IDS, PACE_KMH, aimFor, hasPace } from "./pace";
import { PART_WORDS, SHOTS, SPOTS, START, cover, parsePlayer, shotOf, spotOfId, withFloor, withPace, withParts, withShot, withWall, type Cover } from "./shots";
import { FLOOR, NAME_MAX, STORAGE_KEY, WALL, cleanName, nextName, partsOf, spotOf, toYaml, type Part, type Saved, type SpotId, type Target } from "./target";
import { EMPTY_TALLY, GOALS, TALLY_KEY, before, finish, inOf, mark, openRound, parseTally, percent, targetKey, undo, type Tally } from "./tally";
import { TallyBar, TallyResult, dayOf } from "./tally-view";
import { countsWords, depthWords, floorSize, heightWords, landWords, questionWords, setName, wallWords } from "./words";

const useSaved = storedHook<Saved>(STORAGE_KEY, parsePlayer);
const useTally = storedHook<Tally>(TALLY_KEY, parseTally);

const PACE_TITLE = { easy: "Easy", medium: "Medium", hard: "Hard" } as const;
const COUNTS: readonly { title: string; parts: Part[] }[] = [
  { title: "Where it lands", parts: ["floor"] },
  { title: "The wall", parts: ["wall"] },
  { title: "Both", parts: ["wall", "floor"] },
];
/** Where the camera stands, in the player's words (shots.ts SPOTS holds the numbers). */
const SPOT_TITLE: Record<SpotId, string> = { "centre-back-wall": "Middle of back wall", "backhand-corner": "Backhand corner", none: "Not sure" };
/** The small landing zone: this share of the shot's standard one, each way. */
const SMALL = 0.6;

const capital = (s: string) => s[0].toUpperCase() + s.slice(1);

export function TargetPage() {
  const [saved, save] = useSaved();
  const [tally, saveTally] = useTally();
  const [playing, setPlaying] = useState(false);
  const ids = { shot: useId(), pace: useId(), size: useId(), counts: useId(), hand: useId(), camera: useId(), name: useId(), sets: useId() };
  const t = saved.blocks[saved.current] ?? START.blocks[0];
  const shot = shotOf(t.shot) ?? SHOTS[0];
  const spotId = spotOf(saved);
  const spot = spotOfId(spotId);
  const parts = partsOf(t);
  const covers = parts.map((p) => (spot ? cover(spot, saved.hand, t, p) : null)).filter((c): c is Cover => c !== null);

  const setBlock = (next: Target) => save({ ...saved, blocks: saved.blocks.map((b, i) => (i === saved.current ? next : b)) });
  const go = (i: number) => save({ ...saved, current: i });
  const addSet = () => {
    const blocks = [...saved.blocks, { ...t, name: nextName(saved.blocks) }];
    save({ ...saved, blocks, current: blocks.length - 1 });
  };
  const removeSet = () => {
    const blocks = saved.blocks.filter((_, i) => i !== saved.current);
    save({ ...saved, blocks, current: Math.max(0, saved.current - 1) });
  };

  if (playing) {
    const next = saved.current + 1;
    return (
      <PlayView
        target={t}
        title={setName(t.name, saved.current)}
        hand={saved.hand}
        tally={tally}
        onTally={saveTally}
        nextTitle={next < saved.blocks.length ? setName(saved.blocks[next].name, next) : null}
        onNext={() => go(next)}
        onDone={() => setPlaying(false)}
      />
    );
  }

  const guide = t.pace && t.floor && !t.aimed && !parts.includes("wall") ? aimFor(t.shot, t.pace, t.floor) : null;
  const [, , , , fw, fl] = [...shot.wall, shot.floor[2], shot.floor[3]];
  const small = Boolean(t.floor && t.floor.half_width_m < fw * 0.99);
  return (
    <div className="flex min-w-0 flex-col gap-5">
      <div className="grid min-w-0 gap-4 lg:grid-cols-[minmax(320px,1fr)_minmax(0,1.35fr)] lg:items-start lg:gap-x-12">
        <div className="flex min-w-0 flex-col gap-3 sm:gap-4 lg:gap-7">
          <div className="flex min-w-0 flex-col gap-2">
            <span id={ids.shot} className={cn(look.label, "text-muted-foreground max-sm:sr-only")}>
              Shot
            </span>
            {/* one row that scrolls sideways on a phone, so the court stays on the first screen */}
            <div role="group" aria-labelledby={ids.shot} className="-mx-(--ghost-gutter) flex gap-2 overflow-x-auto px-(--ghost-gutter) [scrollbar-width:none] sm:mx-0 sm:flex-wrap sm:px-0">
              {SHOTS.map((s) => (
                <button key={s.id} type="button" aria-pressed={s.id === t.shot} onClick={() => setBlock(withShot(t, s.id))} className="ghost-segment shrink-0">
                  {s.words}
                </button>
              ))}
            </div>
          </div>
          {hasPace(t.shot) && (
            <div className="flex flex-col gap-2">
              <span id={ids.pace} className={cn(look.label, "text-muted-foreground max-sm:sr-only")}>
                How hard
              </span>
              <Segments aria-label="How hard you'll hit it" className="[&>*]:flex-1">
                {PACE_IDS.map((p) => (
                  <Segment key={p} pressed={t.pace === p} onClick={() => setBlock(withPace(t, p))}>
                    {PACE_TITLE[p]}
                  </Segment>
                ))}
              </Segments>
            </div>
          )}
        </div>

        <div className="flex min-w-0 flex-col gap-2 lg:row-span-2">
          <CourtView
            target={t}
            hand={saved.hand}
            onWall={(x_m, y_m) => setBlock(withWall(t, { x_m, y_m }))}
            onFloor={(x_m, z_m) => setBlock(withFloor(t, { x_m, z_m }))}
            className="mx-auto block h-auto max-h-[46svh] w-full lg:max-h-[54svh]"
          />
          <div aria-live="polite" className="flex flex-col gap-2 text-[15px] leading-relaxed text-pretty">
            <p>
              <span className="text-(--ghost)">Hit</span> {wallWords(t)}. {guide && <Tag tone="ghost">PREDICTED</Tag>}
              {t.floor && (
                <>
                  <br />
                  <span className="text-(--ghost)">Land</span> {landWords(t.floor)}.
                </>
              )}
            </p>
            <p className="text-[14px] text-(--soft)">
              {countsWords(t)}
              {t.floor && parts.includes("floor") && ` The floor box is about ${floorSize(t.floor)}: mark its corners with tape or bottles so you both agree.`}
              {guide?.reaches === false && ` At this pace the ball is predicted to fall short of it: hit harder or bring the floor box forward.`}
            </p>
          </div>
        </div>

        <details className="min-w-0 border-t">
          <Summary>Change the target</Summary>
          <div className="flex flex-col gap-6 pt-2 pb-5">
            <p className="text-[14px] leading-relaxed text-(--soft)">Drag either box on the picture, or tap where you want it.</p>
            <Choice label="Size of the floor box">
              {[false, true].map((s) => (
                <Segment key={String(s)} pressed={small === s} onClick={() => setBlock(withFloor(t, { half_width_m: fw * (s ? SMALL : 1), half_length_m: fl * (s ? SMALL : 1) }))}>
                  {s ? "Small" : "Standard"}
                </Segment>
              ))}
            </Choice>
            <Choice label="What counts">
              {COUNTS.map((c) => (
                <Segment key={c.title} pressed={c.parts.join() === parts.join()} onClick={() => setBlock(withParts(t, c.parts))}>
                  {c.title}
                </Segment>
              ))}
            </Choice>
            <Choice label="You play">
              {(["right", "left"] as const).map((h) => (
                <Segment key={h} pressed={saved.hand === h} onClick={() => save({ ...saved, hand: h })}>
                  {h}-handed
                </Segment>
              ))}
            </Choice>
            <Choice label="Balls in a set">
              {GOALS.map((g) => (
                <Segment key={g} pressed={tally.goal === g} onClick={() => saveTally({ ...tally, goal: g })}>
                  {g}
                </Segment>
              ))}
            </Choice>
            <fieldset className="flex flex-col gap-3">
              <legend className={cn(look.label, "mb-2 text-muted-foreground")}>Exact position, metres</legend>
              <div className="grid grid-cols-2 gap-3">
                <Metres label="Wall: from side wall" value={t.x_m} max={WALL.width_m} onChange={(x_m) => setBlock(withWall(t, { x_m }))} />
                <Metres label="Wall: height" value={t.y_m} max={WALL.out_line_m} onChange={(y_m) => setBlock(withWall(t, { y_m }))} />
                {t.floor && <Metres label="Floor: from side wall" value={t.floor.x_m} max={FLOOR.width_m} onChange={(x_m) => setBlock(withFloor(t, { x_m }))} />}
                {t.floor && <Metres label="Floor: from front wall" value={t.floor.z_m} max={FLOOR.length_m} onChange={(z_m) => setBlock(withFloor(t, { z_m }))} />}
              </div>
            </fieldset>
            {hasPace(t.shot) && (
              <p className="text-[13px] leading-relaxed text-(--soft)">
                Easy, medium and hard mean about <span className={look.value}>{PACE_IDS.map((p) => PACE_KMH[p]).join(", ")} km/h</span> off the racket <Tag>ASSUMED</Tag> Where to hit at each
                pace comes from Ghost&apos;s model of the ball <Tag tone="ghost">PREDICTED</Tag> Your ball and court may differ: if good hits land short, move the wall box up.
              </p>
            )}
            <Button variant="outline" className="self-start" onClick={() => setBlock(withShot({ ...t, pace: t.pace ?? "medium" }, shot.id))}>
              <RotateCcw aria-hidden /> Put it back
            </Button>
          </div>
        </details>
      </div>

      <section aria-labelledby={ids.sets} className="flex min-w-0 flex-col gap-2 border-t pt-5">
        <h2 id={ids.sets}>
          <span className={cn(look.label, "text-muted-foreground")}>Your sets</span>
        </h2>
        <div className="flex flex-wrap items-center gap-2">
          {saved.blocks.map((b, i) => (
            <button key={i} type="button" aria-pressed={i === saved.current} onClick={() => go(i)} className="ghost-segment">
              {setName(cleanName(b.name), i)}
            </button>
          ))}
          <Button variant="outline" onClick={addSet}>
            <Plus aria-hidden /> Add a set
          </Button>
          {saved.blocks.length > 1 && (
            <Button variant="ghost" onClick={removeSet} aria-label={`Remove ${setName(cleanName(t.name), saved.current)}`}>
              <Trash2 aria-hidden /> Remove
            </Button>
          )}
        </div>
        <History tally={tally} onClear={() => saveTally({ ...EMPTY_TALLY, goal: tally.goal })} />
      </section>

      <ForDevelopers className="pl-0">
        <label htmlFor={ids.name} className="flex max-w-xs flex-col gap-1.5">
          <span className={look.label}>Block name</span>
          <Input id={ids.name} value={t.name} maxLength={NAME_MAX} autoComplete="off" spellCheck={false} onChange={(e) => setBlock({ ...t, name: e.target.value })} />
          {!cleanName(t.name) && <span className="text-destructive">A block with no name is left out of the snippet.</span>}
        </label>
        <Choice label="Filming camera" note="The one filming you, not this screen.">
          {([...SPOTS.map((s) => s.id), "none"] as const).map((id) => (
            <Segment key={id} pressed={spotId === id} onClick={() => save({ ...saved, spot: id })}>
              {SPOT_TITLE[id]}
            </Segment>
          ))}
        </Choice>
        <p>
          {capital(shot.words)} preset: {shot.about}. <Tag>ASSUMED</Tag> {shot.sideWall && "The side-wall hit is not measured: Ghost maps the front wall and the floor only. "}
          {shot.rules}
        </p>
        <p>
          {spot ? (
            <>
              {spot.detail}. <Tag>ASSUMED</Tag>{" "}
              {covers.map((c) => (
                <span key={c.part}>
                  {c.n_in} of {c.n} points of the {PART_WORDS[c.part]} in view <Tag tone="ghost">PREDICTED</Tag> {c.scored ? "Scored. " : `Not scored: ${c.why}. `}
                </span>
              ))}
            </>
          ) : (
            "The snippet leaves camera_spot: out, so the report can't check which parts the camera sees."
          )}
        </p>
        <SnippetPanel yaml={toYaml(saved.blocks, spotId)} title="For session.yaml" label="The targets: snippet for session.yaml" empty="Name a block to get the snippet." copiedWords="Copied. Paste it at the end of session.yaml.">
          Each block name must match one under <code>blocks:</code>. Nothing leaves this browser. Check it with:
        </SnippetPanel>
        <DevCommand>python -m targetmode check ../data/raw/sessions/&lt;session&gt;</DevCommand>
      </ForDevelopers>

      {/* always in reach of a thumb */}
      <div className="sticky bottom-0 z-10 -mx-(--ghost-gutter) border-t bg-black px-(--ghost-gutter) pt-3 pb-[max(12px,env(safe-area-inset-bottom))]">
        <Button onClick={() => setPlaying(true)} className="h-14 w-full text-[13px] sm:max-w-sm">
          <Play aria-hidden /> Start {setName(cleanName(t.name), saved.current)}
        </Button>
      </div>
    </div>
  );
}

function Choice({ label, note, children }: { label: string; note?: string; children: React.ReactNode }) {
  return (
    <div className="flex flex-col gap-2">
      <span className={cn(look.label, "text-muted-foreground")}>{label}</span>
      <div role="group" aria-label={label} className="flex flex-wrap gap-2">
        {children}
      </div>
      {note && <span className="text-[13px] text-(--soft)">{note}</span>}
    </div>
  );
}

function Metres({ label, value, max, onChange }: { label: string; value: number; max: number; onChange: (v: number) => void }) {
  const id = useId();
  return (
    <label htmlFor={id} className="flex min-w-0 flex-col gap-1.5">
      <span className="text-[13px] text-(--soft)">{label}</span>
      <Input id={id} type="number" inputMode="decimal" step={0.05} min={0} max={max} value={value} onChange={(e) => e.target.value !== "" && onChange(Number(e.target.value))} />
    </label>
  );
}

/** The last few finished sets, newest first, and a way to forget them. */
function History({ tally, onClear }: { tally: Tally; onClear: () => void }) {
  const [sure, setSure] = useState(false);
  const rounds = tally.rounds.filter((r) => r.done).sort((a, b) => b.at - a.at);
  if (rounds.length === 0) return <p className="text-[14px] leading-relaxed text-(--soft)">A partner taps In or Out for each ball. Your results show up here.</p>;
  return (
    <div className="flex flex-col gap-2 pt-2">
      <ul className="flex flex-col">
        {rounds.slice(0, 6).map((r) => (
          <li key={r.at} className="flex items-baseline justify-between gap-3 border-t py-2.5 text-[14px] first:border-t-0">
            <span className="min-w-0">
              {capital(shotOf(r.shot)?.words ?? "shot")}
              <span className="text-(--soft)">
                {r.pace && hasPace(r.shot) && `, ${r.pace}`} · {dayOf(r.at)}
              </span>
            </span>
            <span className={cn(look.value, "shrink-0")}>
              <span style={{ color: YOU_COLOUR }}>{percent(r)}%</span>{" "}
              <span className="text-(--soft)">
                {inOf(r)}/{r.marks.length}
              </span>
            </span>
          </li>
        ))}
      </ul>
      <div className="flex flex-wrap items-center justify-between gap-2">
        <Tag>COUNTED BY HAND</Tag>
        <Button
          variant="ghost"
          onBlur={() => setSure(false)}
          onClick={() => {
            if (sure) onClear();
            setSure(!sure);
          }}
        >
          {sure ? "Tap again to clear all" : "Clear results"}
        </Button>
      </div>
    </div>
  );
}

/** On court: where to hit and land it, the court as big as the screen allows, and the hand count. */
function PlayView({
  target,
  title,
  hand,
  tally,
  onTally,
  nextTitle,
  onNext,
  onDone,
}: {
  target: Target;
  title: string;
  hand: "right" | "left";
  tally: Tally;
  onTally: (t: Tally) => void;
  nextTitle: string | null;
  onNext: () => void;
  onDone: () => void;
}) {
  const shot = shotOf(target.shot) ?? SHOTS[0];
  const key = targetKey(target, hand);
  const open = openRound(tally, key);
  const [endedAt, setEndedAt] = useState<number | null>(null);
  const ended = tally.rounds.find((r) => r.at === endedAt && r.done && r.target === key);
  const tap = (hit: boolean) => {
    const next = mark(tally, target, hand, hit, Date.now());
    const r = next.rounds[next.rounds.length - 1];
    onTally(next);
    if (r.done) setEndedAt(r.at);
  };
  const stop = () => {
    if (!open) return;
    onTally(finish(tally, open.at));
    setEndedAt(open.at);
  };
  return (
    <AimScreen
      kicker={hasPace(target.shot) && target.pace ? `${title} · ${PACE_TITLE[target.pace]}` : title}
      title={capital(shot.words)}
      words={ended ? null : `Hit it ${heightWords(target.y_m)}.${target.floor ? ` Land it ${depthWords(target.floor.z_m)}.` : ""}`}
      doneLabel="Done: back to setting the target"
      onDone={onDone}
      action={
        nextTitle && (
          <Button variant="outline" onClick={onNext}>
            <SkipForward aria-hidden /> {nextTitle}
          </Button>
        )
      }
    >
      {ended ? (
        <TallyResult round={ended} last={before(tally, ended)} onAgain={() => setEndedAt(null)} onUndo={() => onTally(undo(tally, ended.at))} />
      ) : (
        <div className="flex h-full min-h-0 w-full min-w-0 flex-col items-center gap-3">
          <CourtView target={target} hand={hand} big className="block min-h-0 w-full min-w-0 flex-1" />
          <TallyBar round={open} goal={open?.goal ?? tally.goal} question={questionWords(target)} onMark={tap} onUndo={() => open && onTally(undo(tally, open.at))} onStop={stop} />
        </div>
      )}
    </AimScreen>
  );
}
