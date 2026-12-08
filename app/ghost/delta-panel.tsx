// What the fix changes, you vs ghost: body measurements and the PREDICTED ball.
// Every number is read from compare output (services/physics/compare.py). Nothing is computed here.
// A number that reads a guessed joint says so, and what physics left out is listed, not hidden.

import type { ReactNode } from "react";
import { HonestyTag, Summary } from "@/components/ghost/blocks";
import { cn } from "@/lib/utils";
import { GHOST_COLOUR, YOU_COLOUR } from "./colours";
import {
  OUTCOME_WORDS,
  fixName,
  formatChange,
  formatValue,
  metricName,
  notJudgedReason,
  type Change,
  type CompareResult,
  type NotJudged,
} from "./compare";
import { look } from "./look";
import { ReasonList } from "./reason-list";

/** compare `notMeasured` keys the Ball card flags on its own rows, so the body card doesn't list them. */
const BALL_FLAGS = new Set(["ball_speed", "racket_speed"]);

/** Physics' reason first (compare `notMeasured`), then the coach's: either means the number reads a guessed joint. */
function guessedWhy(key: string, ...lists: NotJudged[][]): string | null {
  for (const list of lists) {
    const hit = list.find((n) => n.measurement === key);
    if (hit) return hit.why;
  }
  return null;
}

/** The row, greyed out and saying why, when its number reads a guessed joint. */
function withCaveat(row: Row, why: string | null): Row {
  return why ? { ...row, changed: false, caveat: `Not a measurement: ${notJudgedReason(why).text}.` } : row;
}

/** Why the ghost is your swing unchanged: the service's ghostNote, else a plain statement. */
function noCorrectionNote(compare: CompareResult): string {
  return compare.ghostNote ?? "Physics made no correction on this swing.";
}

type Row = {
  key: string;
  name: string;
  you: string;
  ghost: string;
  change: string;
  /** Lit in the colours: a measurement that changed. False also greys out a row with a caveat. */
  changed: boolean;
  /**
   * The file says this one didn't change (a change of 0, the same outcome, the same racket speed), so
   * it waits behind "N unchanged". Layout only: a row with no change in the file stays in view.
   */
  same: boolean;
  /** Why this number isn't a measurement, when the coach says it reads a guessed joint. */
  caveat?: string;
  /** The number's honesty label from the file (e.g. "ESTIMATE (video)"), drawn as a tag beside the name. */
  tag?: string;
};

function changeRow(key: string, name: string, c: Change, unit: string): Row {
  return {
    key,
    name,
    you: formatValue(c.you, unit),
    ghost: formatValue(c.ghost, unit),
    change: formatChange(c.change, unit),
    changed: c.change !== null && c.change !== 0,
    same: c.change === 0,
  };
}

export function BodyChanges({
  compare,
  flagged,
  coached,
  notJudged,
}: {
  compare: CompareResult;
  /** The coach found the fault this fix addresses. */
  flagged: boolean;
  /** False when no coach has looked at this swing. */
  coached: boolean;
  /**
   * Measurements the coach wouldn't judge because they read a guessed joint. Physics leaves out
   * the ones it finds itself (compare `notMeasured`); a row either list names says so.
   */
  notJudged: NotJudged[];
}) {
  const why = !coached
    ? "Demo size: no coach has looked at this swing."
    : flagged
      ? "The coach flagged this fault."
      : "Demo size: the coach didn't flag this fault.";
  const rows = compare.metrics.map((m): Row =>
    withCaveat(changeRow(m.key, metricName(m.key), m, m.unit), guessedWhy(m.key, compare.notMeasured, notJudged)),
  );
  const guessed = rows.some((r) => r.caveat);
  // What physics left out because it would read a guessed joint: listed, never hidden.
  const shown = new Set(compare.metrics.map((m) => m.key));
  const leftOut = compare.notMeasured.filter((n) => !shown.has(n.measurement) && !BALL_FLAGS.has(n.measurement));
  const note = compare.noCorrection
    ? `${noCorrectionNote(compare)} The ghost is your swing unchanged.`
    : `${fixName(compare.fix.id)} by ${formatValue(compare.fix.amount, compare.fix.unit)}, measured by code on both skeletons${
        guessed ? ", except where a row reads a joint the camera couldn't see" : ""
      }. ${why}`;
  return (
    <DeltaCard
      id="delta-body"
      title="What the fix changes"
      note={note}
      rows={rows}
      after={leftOut.length > 0 ? <ReasonList label="Not measured" items={leftOut} /> : null}
    />
  );
}

export const SAME_PATH_MESSAGE = "This fix changes your body position, not the ball";

export function BallChanges({
  compare,
  samePath,
}: {
  compare: CompareResult;
  /** Both PREDICTED paths are the same points (compare.ts sameBallPath). */
  samePath: boolean;
}) {
  const { ball, you, ghost } = compare;
  // Physics keeps ball and racket speed when they read a guessed joint, but flags them
  // (notMeasured). The front wall height and where the ball lands follow from that same launch,
  // so they carry the ball-speed flag too.
  const rows: Row[] = [
    {
      key: "outcome",
      name: "Outcome",
      you: OUTCOME_WORDS[ball.outcome.you],
      ghost: OUTCOME_WORDS[ball.outcome.ghost],
      change: ball.outcome.you === ball.outcome.ghost ? "same" : "changed",
      changed: ball.outcome.you !== ball.outcome.ghost,
      same: ball.outcome.you === ball.outcome.ghost,
    },
    withCaveat(changeRow("speed", "Ball speed", ball.speedKmh, "km/h"), guessedWhy("ball_speed", compare.notMeasured)),
    withCaveat(
      changeRow("wall", "Front wall height", ball.frontWallHeightM, "m"),
      guessedWhy("ball_speed", compare.notMeasured),
    ),
    withCaveat(
      changeRow("depth", "Lands from front wall", ball.landingDepthM, "m"),
      guessedWhy("ball_speed", compare.notMeasured),
    ),
    withCaveat(
      {
        key: "racket",
        name: "Racket speed",
        tag: you.racketSpeed.label,
        you: formatValue(you.racketSpeed.value, you.racketSpeed.unit),
        ghost: formatValue(ghost.racketSpeed.value, ghost.racketSpeed.unit),
        change: "",
        changed: false,
        same:
          you.racketSpeed.value === ghost.racketSpeed.value && you.racketSpeed.unit === ghost.racketSpeed.unit,
      },
      guessedWhy("racket_speed", compare.notMeasured),
    ),
  ];
  // No correction: the paths match because the ghost is your swing unchanged, not because a fix
  // moved only the body, so the same-path message would be false here.
  const note = compare.noCorrection
    ? `${noCorrectionNote(compare)} Both PREDICTED paths are the same. There is no real ball in this demo.`
    : samePath
      ? `${SAME_PATH_MESSAGE}: both PREDICTED paths are the same. There is no real ball in this demo.`
      : "There is no real ball in this demo. Both paths come from the ball model.";
  return (
    <DeltaCard
      id="delta-ball"
      title={
        <>
          Ball
          <HonestyTag label="PREDICTED" />
        </>
      }
      note={note}
      rows={rows}
      footnote={compare.assumptions.note}
      footnoteLabel="What the ball model assumed"
    />
  );
}

function DeltaCard({
  id,
  title,
  note,
  rows,
  after,
  footnote,
  footnoteLabel,
}: {
  id: string;
  title: ReactNode;
  note: string;
  rows: Row[];
  /** Shown under the table, e.g. what physics left out. */
  after?: ReactNode;
  footnote?: string;
  /** The footnote's disclosure label. */
  footnoteLabel?: string;
}) {
  // What changed leads; the rows the file says didn't change wait behind "N unchanged", with the
  // same numbers. A row that reads a guessed joint keeps its caveat wherever it sits.
  const moved = rows.filter((row) => !row.same);
  const same = rows.filter((row) => row.same);
  // The region's frame comes from the caller (ghost-demo.tsx), so Ball and Body share one ruled box.
  return (
    <section aria-labelledby={id} className={cn(look.pad, "flex min-w-0 flex-col gap-4")}>
      <div className="flex flex-col gap-2">
        {/* The label sits in a span: the site's heading rule sets h3's face, and it isn't in a layer. */}
        <h3 id={id}>
          <span className={cn(look.label, "flex flex-wrap items-baseline gap-x-2.5 gap-y-1 text-foreground")}>{title}</span>
        </h3>
        <p className="text-[13px] leading-relaxed text-pretty text-(--soft)">{note}</p>
      </div>
      {moved.length > 0 && <ChangeTable rows={moved} caption="Changed by the fix" />}
      {same.length > 0 && (
        <details className="-mt-4">
          <Summary>{same.length} unchanged</Summary>
          <ChangeTable rows={same} caption="Unchanged by the fix" quiet headerHidden={moved.length > 0} />
        </details>
      )}
      {after}
      {footnote && (
        <details className="-mt-4">
          <Summary>{footnoteLabel ?? "Notes"}</Summary>
          <p className="pb-1 text-xs leading-relaxed text-pretty text-muted-foreground">{footnote}</p>
        </details>
      )}
    </section>
  );
}

/**
 * You, ghost and the difference as ruled rows: the measure on the left, three mono read-outs on the
 * right, at fixed widths so a second table (the unchanged rows) lines up under the first. On a phone
 * each row stacks: the measure across, then You, Ghost and Change in three columns, so no value wraps
 * ("133.2 km/h" stays on one line). The explicit roles keep it a table for screen readers when the
 * rows become grids.
 */
function ChangeTable({
  rows,
  caption,
  quiet = false,
  headerHidden = false,
}: {
  rows: Row[];
  caption: string;
  /** The unchanged rows: smaller and grey. */
  quiet?: boolean;
  /** The column names are already on screen above (they stay for screen readers). */
  headerHidden?: boolean;
}) {
  const head = cn(look.label, "text-right sm:pb-2.5 sm:pl-3", headerHidden && "sr-only");
  return (
    <table role="table" className="block w-full tabular-nums sm:table sm:table-fixed">
      <caption className="sr-only">{caption}</caption>
      <colgroup>
        <col />
        <col className="sm:w-[7.25rem]" />
        <col className="sm:w-[7.25rem]" />
        <col className="sm:w-[7.25rem]" />
      </colgroup>
      <thead role="rowgroup" className="block sm:table-header-group">
        <tr role="row" className={cn("grid grid-cols-3 gap-x-3 sm:table-row", headerHidden ? "sr-only" : "pb-2.5 sm:pb-0")}>
          <th role="columnheader" scope="col" className={cn(look.label, "sr-only text-left text-muted-foreground sm:not-sr-only sm:pr-3 sm:pb-2.5", headerHidden && "sm:sr-only")}>
            Measure
          </th>
          <th role="columnheader" scope="col" className={head} style={{ color: YOU_COLOUR }}>
            You
          </th>
          <th role="columnheader" scope="col" className={head} style={{ color: GHOST_COLOUR }}>
            Ghost
          </th>
          <th role="columnheader" scope="col" className={cn(head, "text-muted-foreground")}>
            Change
          </th>
        </tr>
      </thead>
      <tbody role="rowgroup" className="block border-b sm:table-row-group">
        {rows.map((row) => {
          const lit = row.changed && !quiet;
          const cell = cn(look.value, "text-right text-[length:inherit] sm:pl-3", quiet ? "sm:py-2.5" : "sm:py-3.5");
          return (
            <tr
              role="row"
              key={row.key}
              className={cn(
                "grid grid-cols-3 gap-x-3 gap-y-1.5 border-t align-baseline sm:table-row",
                quiet ? "py-2.5 text-[12.5px] sm:py-0" : "py-3.5 text-[14.5px] sm:py-0",
                !lit && "text-muted-foreground",
              )}
            >
              <th
                role="rowheader"
                scope="row"
                className={cn(
                  "col-span-3 text-left font-normal sm:pr-3",
                  quiet ? "text-[13px] sm:py-2.5" : "text-sm sm:py-3.5",
                  lit && "text-foreground",
                )}
              >
                {row.name}
                {row.tag && (
                  <>
                    {" "}
                    <HonestyTag label={row.tag} />
                  </>
                )}
                {row.caveat && <span className="mt-1 block text-xs leading-relaxed text-pretty text-muted-foreground">{row.caveat}</span>}
              </th>
              <td role="cell" className={cell} style={lit ? { color: YOU_COLOUR } : undefined}>
                {row.you}
              </td>
              <td role="cell" className={cell} style={lit ? { color: GHOST_COLOUR } : undefined}>
                {row.ghost}
              </td>
              <td role="cell" className={cn(cell, lit && "text-foreground")}>
                {row.change}
              </td>
            </tr>
          );
        })}
      </tbody>
    </table>
  );
}
