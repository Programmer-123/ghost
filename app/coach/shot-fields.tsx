"use client";

// Which shot, and what counts as In: the same for one player or a whole team. Squash shots come with a box on the
// court; every other sport is in the coach's own words.

import { Segment, Segments, Summary } from "@/components/ghost/blocks";
import { Input } from "@/components/ghost/controls";
import { SHOTS } from "../ghost/target/shots";
import { Aim } from "./bits";
import { FIELD, Field, needWords } from "./fix-fields";
import { LIMITS, SIZE_IDS, clean, type Hand, type Plan, type Size, type Stroke } from "./plan";
import { SPORTS, sportOf, tapeWords, type Sport } from "./words";

/** Starting points in the sports with no court picture: a shot, and what counts as in. All theirs to reword. */
const EXAMPLES: Record<Exclude<Sport, "squash">, { shot: string; target: string }[]> = {
  tennis: [
    { shot: "first serve", target: "In the outer half of the service box" },
    { shot: "backhand cross-court", target: "In the far half of the court, past the service line" },
    { shot: "second serve return", target: "Over the net and past the service line" },
  ],
  golf: [
    { shot: "7-iron", target: "Finishes on the green" },
    { shot: "driver", target: "Between the two markers" },
    { shot: "pitch from 40 yards", target: "Within 10 yards of the flag" },
  ],
  other: [
    { shot: "badminton low serve", target: "In, and within a foot of the short line" },
    { shot: "padel lob", target: "Bounces past the service line, before the back glass" },
  ],
};

export type ShotDraft = { sport: Sport; stroke: Stroke; shot: (typeof SHOTS)[number]["id"]; size: Size; ownShot: string; ownTarget: string };

export function shotDraftOf(p: Pick<Plan, "aim"> | undefined): ShotDraft {
  const court = p?.aim.on === "court" ? p.aim : null;
  const words = p?.aim.on === "words" ? p.aim : null;
  return { sport: p ? sportOf(p) : "squash", stroke: court?.stroke ?? "forehand", shot: court?.shot ?? "straight-drive", size: court?.size ?? "standard", ownShot: words?.shot ?? "", ownTarget: words?.target ?? "" };
}
export const aimOf = (d: ShotDraft): Plan["aim"] =>
  d.sport === "squash" ? { on: "court", stroke: d.stroke, shot: d.shot, size: d.size } : { on: "words", shot: clean(d.ownShot, LIMITS.shot), target: clean(d.ownTarget, LIMITS.aim) };

type Ids = { shot: string; target: string };
/** The field still to fill in before this can be saved. */
export const shotGap = (aim: Plan["aim"], ids: Ids) => (aim.on === "court" ? null : !aim.shot ? ids.shot : !aim.target ? ids.target : null);

type Props = {
  d: ShotDraft;
  onShot: (patch: Partial<ShotDraft>) => void;
  onSport: (s: Sport) => void;
  hand: Hand;
  /** Left out for a team, where each player says their own. */
  onHand?: (h: Hand) => void;
  ids: Ids;
  missing: string | null;
};

/** Asked in every sport: it turns a drill round, and says which arm to look at in their video. */
export const Hands = ({ hand, onHand }: { hand: Hand; onHand: (h: Hand) => void }) => (
  <Segments aria-label="Which hand they play with" className="[&>*]:flex-1">
    {(["right", "left"] as const).map((h) => (
      <Segment key={h} pressed={hand === h} onClick={() => onHand(h)}>
        {h}-handed
      </Segment>
    ))}
  </Segments>
);

export function ShotFields({ d, onShot, onSport, hand, onHand, ids, missing }: Props) {
  const aim = aimOf(d);
  const gone = (id: string) => (missing === id ? { "aria-invalid": true, "aria-describedby": `${id}-need` } : {});
  const need = (id: string, words: string) => needWords(missing, id, words);
  return (
    <>
      <Segments aria-label="Sport" className="[&>*]:min-w-0! [&>*]:flex-1 [&>*]:px-2!">
        {SPORTS.map((s) => (
          <Segment key={s} pressed={d.sport === s} onClick={() => onSport(s)}>
            {s}
          </Segment>
        ))}
      </Segments>
      {onHand && <Hands hand={hand} onHand={onHand} />}
      {d.sport === "squash" ? (
        <>
          <Segments aria-label="Side" className="[&>*]:flex-1">
            {(["forehand", "backhand"] as const).map((s) => (
              <Segment key={s} pressed={d.stroke === s} onClick={() => onShot({ stroke: s })}>
                {s}
              </Segment>
            ))}
          </Segments>
          <div role="group" aria-label="Shot" className="flex flex-wrap gap-2">
            {SHOTS.map((s) => (
              <Segment key={s.id} pressed={d.shot === s.id} onClick={() => onShot({ shot: s.id })} className="px-3.5!">
                {s.words}
              </Segment>
            ))}
          </div>
          <Aim plan={{ aim, hand }} className="w-full max-w-[300px] self-center pt-1 sm:max-w-[420px]" />
          <details className="border-y">
            <Summary className="w-full!">Target: {d.size} box</Summary>
            <div className="flex flex-col gap-3.5 pt-1 pb-4">
              <Segments aria-label="Size of the box" className="[&>*]:flex-1">
                {SIZE_IDS.map((s) => (
                  <Segment key={s} pressed={d.size === s} onClick={() => onShot({ size: s })}>
                    {s}
                  </Segment>
                ))}
              </Segments>
              <p className="text-[14px] leading-relaxed text-(--soft)">{tapeWords({ aim })}</p>
            </div>
          </details>
        </>
      ) : (
        <>
          <div role="group" aria-label="Shots to start from" className="flex flex-wrap gap-2">
            {EXAMPLES[d.sport].map((x) => (
              <Segment key={x.shot} pressed={d.ownShot === x.shot && d.ownTarget === x.target} onClick={() => onShot({ ownShot: x.shot, ownTarget: x.target })} className="px-3.5!">
                {x.shot}
              </Segment>
            ))}
          </div>
          <Field id={ids.shot} label="Shot">
            <Input id={ids.shot} value={d.ownShot} maxLength={LIMITS.shot} autoComplete="off" placeholder="The shot, in your words" className={FIELD} onChange={(e) => onShot({ ownShot: e.target.value })} {...gone(ids.shot)} />
            {need(ids.shot, "Name the shot.")}
          </Field>
          <Field id={ids.target} label="What counts as in">
            <Input id={ids.target} value={d.ownTarget} maxLength={LIMITS.aim} autoComplete="off" placeholder="Where it has to finish" className={FIELD} onChange={(e) => onShot({ ownTarget: e.target.value })} {...gone(ids.target)} />
            {need(ids.target, "Say what counts as in, so every ball is judged the same way.")}
          </Field>
        </>
      )}
    </>
  );
}
