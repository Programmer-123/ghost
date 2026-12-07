// "Assumed against measured" on /ghost/evidence, beside claim C2. Two numbers the hackathon assumed, each set
// next to what the hit table measured: a forehand's launch angle, and the launch lost for each degree the
// forearm rolls over. Both are reported only: the last card says where the fitted slope's interval lies and
// that the coach keeps the assumed slope whatever the fit says. There is no lock and nothing to switch.
// Every number is physics_check's in results.json (scripts/physics_check.py), shown as written with its key
// underneath; physics-check.ts checks the shape. Until the script has run this says what to run.

import type { ReactNode } from "react";
import { HonestyTag, Rows } from "@/components/ghost/blocks";
import { cn } from "@/lib/utils";
import { look } from "../look";
import { Chip, Disclosure, Figure, GroupLabel, Note, NotYet, PathTag, Prose, Raw, SectionHead, StatusChip, WrittenBy } from "./bits";
import { when } from "./claim-card";
import { LaunchDots, RollScatter } from "./physics-charts";
import {
  CASE_WORDS,
  intervalSentence,
  OLDER_ENTRY,
  parsePhysicsCheck,
  PHYSICS_COMMAND,
  PHYSICS_COMMAND_BOTH,
  PHYSICS_FILES,
  PHYSICS_KEY,
  physicsMock,
  plain,
  REPORTED_ONLY,
  span,
  type PhysicsCheck,
  type PhysicsLaunch,
  type PhysicsSlope,
} from "./physics-check";
import type { Entry, Slot } from "./results";

type Linked = (p: string) => boolean;

/** A value with its honesty label after it: MEASURED, ASSUMED, FITTED or MOCK. */
function Tagged({ children, label }: { children: ReactNode; label: string }) {
  return (
    <span className="inline-flex flex-wrap items-baseline justify-end gap-x-2 gap-y-0.5">
      <span className={look.value}>{children}</span>
      <HonestyTag label={label} />
    </span>
  );
}

function Command({ children }: { children: string }) {
  return (
    <pre className="border px-3 py-2 font-mono text-[12px] leading-relaxed whitespace-pre-wrap text-foreground [overflow-wrap:anywhere]">
      <code>{children}</code>
    </pre>
  );
}

/** A cell of a ruled grid (the grid draws the left and top hairlines, each cell its right and bottom). */
const CELL = "flex min-w-0 flex-col gap-5 border-r border-b p-5 sm:p-7";

export function PhysicsCheckSection({ slot, mock: fileMock, linked }: { slot: Slot<Entry> | undefined; mock: boolean; linked: Linked }) {
  const parsed = parsePhysicsCheck(slot);
  const check = parsed.state === "ok" ? parsed.value : null;
  const mock = physicsMock(check, fileMock);
  const status = parsed.state === "invalid" ? "invalid" : (check?.entry.status ?? "not-measured");
  const label = check?.entry.label;
  return (
    <section aria-labelledby="physics-heading" className="flex flex-col gap-8 border-t border-(--line-strong) pt-6">
      <div className="flex flex-col gap-1">
        <SectionHead
          id="physics-heading"
          eyebrow="Beside C2 · the hackathon's physics"
          title="Assumed against measured"
          tags={
            <>
              <StatusChip status={status} />
              {label && label !== "MOCK" && <Chip>{label}</Chip>}
              {mock && <HonestyTag label="MOCK" />}
            </>
          }
          checked={
            <>
              Two numbers in the code are still the hackathon&apos;s guesses: the angle a forehand leaves the racket at, and how much lower the ball
              launches for each degree the forearm rolls over at contact.
            </>
          }
        />
        <Disclosure summary="How this is checked" className="mt-2 max-w-3xl border-b">
          <p className="text-pretty">
            The hit table now measures both on every drive, so each guess sits next to the measurement. Both are reported only: neither changes what
            the coach predicts.
          </p>
        </Disclosure>
      </div>

      {parsed.state === "invalid" ? (
        <div role="alert" className="flex flex-col gap-2 border border-destructive/50 p-4 text-sm leading-relaxed">
          <p>
            <code className="font-mono">{PHYSICS_KEY}</code> is in results.json but not in the shape <code className="font-mono">scripts/physics_check.py</code>{" "}
            writes, so none of it is shown: {parsed.reason}.
          </p>
          <p className="text-muted-foreground">Run the script again; only it should write this entry.</p>
          <Raw path={PHYSICS_KEY} value={parsed.raw} />
        </div>
      ) : check === null ? (
        <div className="grid gap-x-16 gap-y-10 lg:grid-cols-[minmax(0,5fr)_minmax(0,7fr)]">
          <div className="flex min-w-0 flex-col gap-3">
            <GroupLabel>Result</GroupLabel>
            <NotYet />
            <p className="max-w-[56ch] text-sm leading-relaxed text-pretty text-muted-foreground">
              <code className="font-mono text-(--soft)">scripts/physics_check.py</code> hasn&apos;t written <code className="font-mono text-(--soft)">{PHYSICS_KEY}</code> to
              results.json. It needs a data day&apos;s hit table with the wall point switched on, so each drive has a launch angle.
            </p>
          </div>
          <div className="flex min-w-0 flex-col gap-3">
            <GroupLabel>To run it</GroupLabel>
            <p className="text-sm leading-relaxed text-muted-foreground">
              After a data session, from inside <code className="font-mono text-(--soft)">services/</code>:
            </p>
            <Command>{PHYSICS_COMMAND}</Command>
            <p className="text-sm leading-relaxed text-muted-foreground">After the second data day, name both sessions:</p>
            <Command>{PHYSICS_COMMAND_BOTH}</Command>
            <p className="max-w-[68ch] border-t pt-3 text-sm leading-relaxed text-pretty text-(--soft)">
              Each run only reports. The coach keeps the assumed slope whatever the fit says, and nothing the script finds is read back into the
              coach.
            </p>
          </div>
        </div>
      ) : (
        <>
          {mock && (
            <Note tone="mock">
              <span className="font-mono text-[0.92em] tracking-[0.08em] text-foreground">MOCK.</span> These drives are made up, with a slope built in,
              to test the page. Only the two ASSUMED numbers are real.
            </Note>
          )}
          <div className="grid border-t border-l xl:grid-cols-2">
            <LaunchCard launch={check.launch} mock={mock} />
            <SlopeCard slope={check.slope} check={check} mock={mock} />
          </div>
          <ReportedOnlyCard check={check} mock={mock} />
        </>
      )}

      <footer className="flex flex-col gap-2 border-t pt-3">
        <WrittenBy paths={PHYSICS_FILES} linked={linked} />
        {check && (
          <p className="font-mono text-[11px] leading-relaxed tracking-[0.02em] text-muted-foreground">
            {check.entry.scoredAt && <>Scored {when(check.entry.scoredAt)} (London). </>}
            {check.sessions.length > 0 && (
              <>
                Sessions: <span className="text-(--soft)">{check.sessions.join(", ")}</span>.{" "}
              </>
            )}
            {check.clean_drives !== null && <>{plain(check.clean_drives)} clean drives read. </>}
            {check.code_sha12 && (
              <>
                Code <span className="text-(--soft)">{check.code_sha12}</span>.
              </>
            )}
          </p>
        )}
        {check && <Raw path={PHYSICS_KEY} value={check.entry.raw} className="border-t-0" />}
      </footer>
    </section>
  );
}

function CardHead({ part, title, children }: { part: string; title: string; children?: ReactNode }) {
  return (
    <header className="flex flex-col gap-2">
      <p className={cn(look.label, "text-muted-foreground")}>{part}</p>
      <h3 className="ghost-swing-display text-[24px] leading-[1.1] text-balance sm:text-[28px]">{title}</h3>
      {children}
    </header>
  );
}

function NotEnough({ why, path }: { why: string | null; path: string }) {
  return (
    <div className="flex flex-col gap-1 border border-dashed px-4 py-3">
      <p className="text-[15px] text-foreground">Not enough drives yet</p>
      <p className="text-sm leading-relaxed text-muted-foreground">{why ?? "The script did not report this part."}</p>
      <PathTag path={path} />
    </div>
  );
}

function LaunchCard({ launch, mock }: { launch: PhysicsLaunch; mock: boolean }) {
  const key = `${PHYSICS_KEY}.launch`;
  const measured = mock ? "MOCK" : launch.label;
  const iv = launch.median_interval80_deg;
  return (
    <article className={CELL}>
      <CardHead part="1 · Reported only" title="The launch angle of a forehand drive">
        <p className="max-w-[64ch] text-sm leading-relaxed text-pretty text-muted-foreground">
          The hackathon flew every forehand from one fixed angle. Each ring below is one clean drive&apos;s own launch angle, worked out from where
          it hit the front wall.
        </p>
      </CardHead>

      <Rows>
        {launch.reported && launch.median_deg !== null && (
          <Figure
            label="Median launch angle"
            value={<Tagged label={measured}>{plain(launch.median_deg)}°</Tagged>}
            detail={`over ${launch.n_hits} clean drives in ${launch.n_blocks} blocks`}
            path={`${key}.median_deg`}
          />
        )}
        <Figure
          label="The hackathon's angle"
          value={<Tagged label="ASSUMED">{plain(launch.assumed_deg)}°</Tagged>}
          detail={launch.assumed_source ? <Prose text={`\`${launch.assumed_source}\``} /> : undefined}
          path={`${key}.assumed_deg`}
        />
        {launch.reported && iv && (
          <Figure
            label="80% interval of the median"
            value={`${span(iv)}°`}
            detail={
              launch.assumed_inside_interval === null
                ? undefined
                : launch.assumed_inside_interval
                  ? "The assumed angle is inside it."
                  : "The assumed angle is outside it."
            }
            path={`${key}.median_interval80_deg`}
          />
        )}
        {launch.reported && launch.p10_deg !== null && launch.p90_deg !== null && (
          <Figure label="Middle 80% of the drives" value={`${plain(launch.p10_deg)} to ${plain(launch.p90_deg)}°`} detail="10th to 90th percentile" path={`${key}.p10_deg, .p90_deg`} />
        )}
        {launch.reported && launch.normal_blocks && (
          <Figure
            label="Median in the Normal blocks alone"
            value={`${plain(launch.normal_blocks.median_deg)}°`}
            detail={`${launch.normal_blocks.n_hits} drives with no instruction to change anything`}
            path={`${key}.normal_blocks.median_deg`}
          />
        )}
      </Rows>

      {launch.reported && launch.median_deg !== null && iv ? (
        <div className="flex flex-col gap-2">
          <LaunchDots
            values={launch.values_deg}
            assumed={launch.assumed_deg}
            median={launch.median_deg}
            interval={iv}
            measuredLabel={measured}
            summary={`${launch.values_deg.length} drives as dots along a launch-angle axis. ${measured} median ${plain(launch.median_deg)} degrees, 80% interval ${span(iv)} degrees. The ASSUMED angle is ${plain(launch.assumed_deg)} degrees.`}
          />
          <PathTag path={`${key}.values_deg`} />
        </div>
      ) : (
        <NotEnough why={launch.why} path={`${key}.why`} />
      )}

      <p className="mt-auto border-t pt-3 text-xs leading-relaxed text-pretty text-muted-foreground">
        <span className="text-foreground">This changes no prediction.</span>{" "}
        {launch.assumed_used_by ? (
          <>
            The assumed angle is still used by <Prose text={launch.assumed_used_by} />.
          </>
        ) : (
          <>The showcase coach flies each hit from its own measured launch angle.</>
        )}
      </p>
    </article>
  );
}

function SlopeCard({ slope, check, mock }: { slope: PhysicsSlope; check: PhysicsCheck; mock: boolean }) {
  const key = `${PHYSICS_KEY}.slope`;
  const measured = mock ? "MOCK" : slope.label;
  const fitted = mock ? "MOCK" : "FITTED";
  const iv = slope.interval80;
  const draws = check.draws !== null ? `${check.draws.toLocaleString("en-GB")} block-bootstrap draws` : "a block bootstrap";
  const lies = intervalSentence(check);
  return (
    <article className={CELL}>
      <CardHead part="2 · Reported only" title="Launch angle for each degree of forearm roll">
        <p className="max-w-[64ch] text-sm leading-relaxed text-pretty text-muted-foreground">
          The RULES height model assumes more forearm roll at contact closes the face and lowers the launch. Each ring is one clean drive, with its
          block&apos;s average taken off both numbers, so a difference between blocks can&apos;t fake a slope.
        </p>
      </CardHead>

      <Rows>
        {slope.reported && slope.slope !== null && (
          <Figure
            label="Slope within blocks"
            value={<Tagged label={fitted}>{plain(slope.slope)}</Tagged>}
            detail={`degrees of launch per degree of roll, over ${slope.n_hits} drives in ${slope.n_blocks} blocks`}
            path={`${key}.slope`}
          />
        )}
        <Figure
          label="The hackathon's slope"
          value={<Tagged label="ASSUMED">{plain(slope.assumed)}</Tagged>}
          detail={slope.assumed_range ? `its own range: ${span(slope.assumed_range)}` : undefined}
          path={`${key}.assumed`}
        />
        {slope.reported && iv && (
          <Figure
            label="80% interval of the slope"
            value={span(iv)}
            detail={
              <>
                {draws}
                {check.seed !== null && <>, seed {check.seed}</>}.{lies && <> {lies}</>}
              </>
            }
            path={`${key}.interval80`}
          />
        )}
      </Rows>

      {slope.reported && slope.slope !== null && iv ? (
        <div className="flex flex-col gap-2">
          <RollScatter
            points={slope.points}
            slope={slope.slope}
            interval={iv}
            assumed={slope.assumed}
            measuredLabel={measured}
            summary={`${slope.points.length} drives: forearm roll across, launch angle up, each from its block's mean. FITTED slope ${plain(slope.slope)}, 80% interval ${span(iv)}. The ASSUMED slope is ${plain(slope.assumed)}.`}
          />
          <PathTag path={`${key}.points`} />
        </div>
      ) : (
        <NotEnough why={slope.why} path={`${key}.why`} />
      )}

      {slope.blocks_left_out.length > 0 && (
        <div className="text-xs leading-relaxed text-muted-foreground">
          <p className="text-foreground">Blocks left out of the slope</p>
          <ul className="mt-1 flex flex-col gap-0.5">
            {slope.blocks_left_out.map(([block, why]) => (
              <li key={block}>
                <span className="font-mono text-(--soft)">{block}</span>: {why}
              </li>
            ))}
          </ul>
        </div>
      )}

      <p className="mt-auto border-t pt-3 text-xs leading-relaxed text-pretty text-muted-foreground">
        A slope is how the two numbers go together inside a block. It is not proof that rolling the forearm causes the change, and noise in the
        watch&apos;s roll pulls it towards zero.
      </p>
    </article>
  );
}

function ReportedOnlyCard({ check, mock }: { check: PhysicsCheck; mock: boolean }) {
  const { verdict, slope } = check;
  const words = verdict.case === null ? null : CASE_WORDS[verdict.case];
  return (
    <article className="flex min-w-0 flex-col gap-6">
      <CardHead part="The rule · fixed before any counted data" title={REPORTED_ONLY}>
        {check.entry.rule && !check.older && (
          <p className="max-w-4xl text-sm leading-relaxed text-pretty text-muted-foreground">
            <Prose text={check.entry.rule} />
          </p>
        )}
      </CardHead>

      <div className="grid border-t border-l lg:grid-cols-2">
        {check.older ? (
          <div role="note" className="flex min-w-0 flex-col gap-2 border-r border-b border-dashed p-5 sm:p-6">
            <p className={cn(look.label, "text-muted-foreground")}>An older entry</p>
            <p className="text-sm leading-relaxed text-pretty text-foreground">{OLDER_ENTRY}</p>
          </div>
        ) : (
          <div className="flex min-w-0 flex-col gap-2 border-r border-b p-5 sm:p-6">
            <p className={cn(look.label, "text-muted-foreground")}>On these drives</p>
            <p className="text-[17px] leading-snug text-pretty text-foreground">
              {words ? words.headline : "What the script found"} {mock && <HonestyTag label="MOCK" />}
            </p>
            {words?.means && <p className="text-sm leading-relaxed text-pretty text-(--soft)">{words.means}</p>}
            <p className="text-sm leading-relaxed text-pretty text-muted-foreground first-letter:uppercase">
              <Prose text={verdict.words} />.
            </p>
            <PathTag path={`${PHYSICS_KEY}.verdict.case, .words`} />
          </div>
        )}

        <div className="flex min-w-0 flex-col gap-2 border-r border-b p-5 sm:p-6">
          <p className={cn(look.label, "text-muted-foreground")}>What the coach uses</p>
          <p className="text-[17px] leading-snug text-pretty text-foreground">
            <Tagged label="ASSUMED">{plain(slope.assumed)}</Tagged>
          </p>
          <p className="text-sm leading-relaxed text-pretty text-muted-foreground">
            The RULES height model keeps the assumed slope{slope.assumed_range && <>, with its own range {span(slope.assumed_range)}</>}, through
            the data days and the blind trials, whatever the fit says. Nothing on this page is read back into the coach.
          </p>
          <PathTag path={slope.assumed_range ? `${PHYSICS_KEY}.slope.assumed, .assumed_range` : `${PHYSICS_KEY}.slope.assumed`} />
        </div>
      </div>
    </article>
  );
}
