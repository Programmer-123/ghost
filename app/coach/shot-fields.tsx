"use client";

// Which shot, and what counts as In: the same for one player or a whole team. Squash shots come with a box on the
// court, and tennis and golf with ready-made shots and a drawing of each. Anything else is in the coach's own words.

import { Segment, Segments, Summary } from "@/components/ghost/blocks";
import { Input } from "@/components/ghost/controls";
import { SHOTS } from "../ghost/target/shots";
import { Aim } from "./bits";
import { FIELD, Field, needWords } from "./fix-fields";
import { LIMITS, SIZE_IDS, clean, type Hand, type Plan, type Size, type Stroke } from "./plan";
import { PLACES, SIDES, SPOTS, spotOf, spotsFor, type Spot } from "./spots";
import { SPORTS, sportOf, tapeWords, type Sport } from "./words";

/** Starting points for the sports with no ready-made shots yet. All theirs to reword. */
const EXAMPLES = [
  { shot: "badminton low serve", target: "In, and within a foot of the short line" },
  { shot: "padel lob", target: "Bounces past the service line, before the back glass" },
];

export type ShotDraft = { sport: Sport; stroke: Stroke; shot: (typeof SHOTS)[number]["id"]; size: Size; /** The ready-made shot they picked, by its id. */ spot: string | null; ownShot: string; ownTarget: string };

export function shotDraftOf(p: Pick<Plan, "aim"> | undefined): ShotDraft {
  const court = p?.aim.on === "court" ? p.aim : null;
  const spot = p ? spotOf(p) : null;
  const words = p?.aim.on === "words" && !spot ? p.aim : null;
  return { sport: p ? sportOf(p) : "squash", stroke: court?.stroke ?? "forehand", shot: court?.shot ?? "straight-drive", size: court?.size ?? "standard", spot: spot?.id ?? null, ownShot: words?.shot ?? "", ownTarget: words?.target ?? "" };
}
/** A sport starts on its first ready-made shot, so nothing has to be typed. */
export const startIn = (sport: Sport): Pick<ShotDraft, "sport" | "spot"> => ({ sport, spot: sport === "squash" ? null : (spotsFor(sport)[0]?.id ?? null) });
export function aimOf(d: ShotDraft): Plan["aim"] {
  if (d.sport === "squash") return { on: "court", stroke: d.stroke, shot: d.shot, size: d.size };
  const spot = SPOTS.find((s) => s.id === d.spot);
  return spot ? { on: "words", shot: spot.shot, target: spot.target, sport: spot.sport, spot: spot.id } : { on: "words", shot: clean(d.ownShot, LIMITS.shot), target: clean(d.ownTarget, LIMITS.aim), sport: d.sport };
}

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
      {d.sport === "squash" ? (
        <>
          {onHand && (
            <Segments aria-label="Which hand they play with" className="[&>*]:flex-1">
              {(["right", "left"] as const).map((h) => (
                <Segment key={h} pressed={hand === h} onClick={() => onHand(h)}>
                  {h}-handed
                </Segment>
              ))}
            </Segments>
          )}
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
          {d.sport === "other" ? (
            <div role="group" aria-label="Shots to start from" className="flex flex-wrap gap-2">
              {EXAMPLES.map((x) => (
                <Segment key={x.shot} pressed={d.ownShot === x.shot && d.ownTarget === x.target} onClick={() => onShot({ ownShot: x.shot, ownTarget: x.target })} className="px-3.5!">
                  {x.shot}
                </Segment>
              ))}
            </div>
          ) : (
            <Ready d={d} onShot={onShot} hand={hand} onHand={onHand} />
          )}
          {!spotOf({ aim }) && (
            <>
              <Field id={ids.shot} label="Shot">
                <Input id={ids.shot} value={d.ownShot} maxLength={LIMITS.shot} autoComplete="off" placeholder="The shot, in your words" className={FIELD} onChange={(e) => onShot({ ownShot: e.target.value })} {...gone(ids.shot)} />
                {need(ids.shot, "Name the shot.")}
              </Field>
              <Field id={ids.target} label="What counts as in">
                <Input id={ids.target} value={d.ownTarget} maxLength={LIMITS.aim} autoComplete="off" placeholder="Where it has to finish" className={FIELD} onChange={(e) => onShot({ ownTarget: e.target.value })} {...gone(ids.target)} />
                {need(ids.target, "Say what counts, so you both judge it the same way.")}
              </Field>
            </>
          )}
        </>
      )}
    </>
  );
}

const SIDE_WORDS = { deuce: "Deuce side", ad: "Ad side" };
const PLACE_WORDS = { wide: "Wide", body: "Body", T: "T" };

/** The ready-made shots of a sport, and the drawing of the one that is picked. */
function Ready({ d, onShot, hand, onHand }: Pick<Props, "d" | "onShot" | "hand" | "onHand">) {
  const all = d.sport === "squash" ? [] : spotsFor(d.sport);
  const spot = all.find((s) => s.id === d.spot);
  const nameOf = (s: Spot) => s.set?.name ?? s.shot;
  const names = [...new Set(all.map(nameOf))];
  const pick = (name: string, side = spot?.set?.side, to = spot?.set?.to) =>
    // The other serve keeps its side and its place, so a coach can go from first to second in one tap.
    onShot({ spot: (all.find((s) => nameOf(s) === name && s.set?.side === side && s.set?.to === to) ?? all.find((s) => nameOf(s) === name))?.id ?? null });
  const set = spot?.set;
  return (
    <>
      <div role="group" aria-label="Shot" className="flex flex-wrap gap-2">
        {names.map((n) => (
          <Segment key={n} pressed={Boolean(spot && nameOf(spot) === n)} onClick={() => pick(n)} className="px-3.5!">
            {n}
          </Segment>
        ))}
        <Segment pressed={!spot} onClick={() => onShot({ spot: null })} className="px-3.5!">
          Your own
        </Segment>
      </div>
      {set && (
        <>
          <Segments aria-label="Side they serve from" className="[&>*]:flex-1">
            {SIDES.map((s) => (
              <Segment key={s} pressed={set.side === s} onClick={() => pick(set.name, s, set.to)}>
                {SIDE_WORDS[s]}
              </Segment>
            ))}
          </Segments>
          <Segments aria-label="Where it goes" className="[&>*]:flex-1">
            {PLACES.map((to) => (
              <Segment key={to} pressed={set.to === to} onClick={() => pick(set.name, set.side, to)}>
                {PLACE_WORDS[to]}
              </Segment>
            ))}
          </Segments>
        </>
      )}
      {spot?.sided && onHand && (
        <Segments aria-label="Which hand they play with" className="[&>*]:flex-1">
          {(["right", "left"] as const).map((h) => (
            <Segment key={h} pressed={hand === h} onClick={() => onHand(h)}>
              {h}-handed
            </Segment>
          ))}
        </Segments>
      )}
      {spot && (
        <>
          <Aim plan={{ aim: aimOf(d), hand }} className="w-full max-w-[300px] self-center pt-1 sm:max-w-[420px]" />
          <p className="text-[16px] leading-relaxed text-pretty text-(--ghost)">{spot.target}.</p>
          <details className="border-y">
            <Summary className="w-full!">How to set it up</Summary>
            <div className="flex flex-col gap-2.5 pt-1 pb-4 text-[14px] leading-relaxed text-(--soft)">
              <p>{spot.lay}</p>
              <p>{spot.play}</p>
            </div>
          </details>
        </>
      )}
    </>
  );
}
