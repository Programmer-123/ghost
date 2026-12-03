// "Assumed against measured" on /ghost/evidence, beside claim C2. Two numbers the hackathon assumed, each set
// next to what the hit table measured: a forehand's launch angle, and the launch lost for each degree the
// forearm rolls over. Then the switch rule, written before any counted data, and what the coach uses now.
// Every number is physics_check's in results.json (scripts/physics_check.py), shown as written with its key
// underneath; physics-check.ts checks the shape. Until the script has run this says what to run.

import type { ReactNode } from "react";
import { cn } from "@/lib/utils";
import { LabelTag } from "../agent-values";
import { look } from "../look";
import { Chip, Figure, MockChip, PathTag, Prose, ScriptLink, StatusChip } from "./bits";
import { when } from "./claim-card";
import { LaunchDots, RollScatter } from "./physics-charts";
import {
  parsePhysicsCheck,
  PHYSICS_COMMAND,
  PHYSICS_FILES,
  PHYSICS_KEY,
  PHYSICS_LOCK_COMMAND,
  physicsMock,
  plain,
  span,
  type PhysicsCheck,
  type PhysicsLaunch,
  type PhysicsLock,
  type PhysicsSlope,
} from "./physics-check";
import type { Entry, Slot } from "./results";

type Linked = (p: string) => boolean;

/** MEASURED, ASSUMED and MOCK in the page's own tag; FITTED is this section's, drawn in the foreground. */
function Tag({ label }: { label: string }) {
  if (label !== "FITTED") return <LabelTag label={label} />;
  return <span className="rounded-full border border-foreground/50 px-1.5 py-px font-mono text-[10px] font-bold tracking-wider text-foreground">FITTED</span>;
}

function Tagged({ children, label }: { children: ReactNode; label: string }) {
  return (
    <span className="inline-flex flex-wrap items-center gap-x-1.5 gap-y-0.5">
      <span className={look.value}>{children}</span>
      <Tag label={label} />
    </span>
  );
}

function Command({ children }: { children: string }) {
  return (
    <pre className="rounded-xl border bg-(--media) px-3 py-2 font-mono text-[12px] leading-relaxed whitespace-pre-wrap [overflow-wrap:anywhere]">
      <code>{children}</code>
    </pre>
  );
}

export function PhysicsCheckSection({ slot, mock: fileMock, linked }: { slot: Slot<Entry> | undefined; mock: boolean; linked: Linked }) {
  const parsed = parsePhysicsCheck(slot);
  const check = parsed.state === "ok" ? parsed.value : null;
  const mock = physicsMock(check, fileMock);
  const status = parsed.state === "invalid" ? "invalid" : (check?.entry.status ?? "not-measured");
  const label = check?.entry.label;
  return (
    <section aria-labelledby="physics-heading" className="flex flex-col gap-4">
      <header className="flex flex-wrap items-end justify-between gap-3">
        <div className="flex max-w-3xl flex-col gap-1">
          <p className={cn(look.label, "text-muted-foreground")}>Beside C2 · the hackathon&apos;s physics</p>
          <h2 id="physics-heading" className="ghost-swing-display text-[24px] leading-tight tracking-[-0.4px] sm:text-[28px]">
            Assumed against measured
          </h2>
          <p className="text-sm leading-relaxed text-pretty text-muted-foreground">
            Two numbers in the code are still the hackathon&apos;s guesses: the angle a forehand leaves the racket at, and how much lower the
            ball launches for each degree the forearm rolls over at contact. The hit table now measures both on every drive, so each guess sits
            next to the measurement.
          </p>
        </div>
        <div className="flex flex-wrap items-center gap-1.5">
          <StatusChip status={status} />
          {label && label !== "MOCK" && <Chip>{label}</Chip>}
          {mock && <MockChip />}
        </div>
      </header>

      {parsed.state === "invalid" ? (
        <div role="alert" className={cn(look.card, look.pad, "flex flex-col gap-2 border-destructive/50 text-sm")}>
          <p>
            <code className="font-mono">{PHYSICS_KEY}</code> is in results.json but not in the shape <code className="font-mono">scripts/physics_check.py</code>{" "}
            writes, so none of it is shown: {parsed.reason}.
          </p>
          <p className="text-muted-foreground">Run the script again; only it should write this entry.</p>
          <Raw value={parsed.raw} />
        </div>
      ) : check === null ? (
        <div className={cn(look.card, look.pad, "flex flex-col gap-3 border-dashed")}>
          <p className="ghost-swing-display text-[28px] leading-tight">Not measured yet</p>
          <p className="max-w-3xl text-sm leading-relaxed text-muted-foreground">
            <code className="font-mono">scripts/physics_check.py</code> hasn&apos;t written <code className="font-mono">{PHYSICS_KEY}</code> to
            results.json. It needs a data day&apos;s hit table with the wall point switched on, so each drive has a launch angle. After a data
            session, from inside <code className="font-mono">services/</code>:
          </p>
          <Command>{PHYSICS_COMMAND}</Command>
          <p className="max-w-3xl text-sm leading-relaxed text-muted-foreground">
            That run only looks. On Sunday, at the lock, the same script with both data days and <code className="font-mono">--lock</code> applies
            the switch rule once:
          </p>
          <Command>{PHYSICS_LOCK_COMMAND}</Command>
        </div>
      ) : (
        <>
          {mock && (
            <p role="note" className="rounded-2xl border border-dashed px-4 py-2.5 text-sm">
              <span className="font-semibold">MOCK.</span> These drives are made up, with a slope built in, to test the page. Only the two ASSUMED
              numbers are real.
            </p>
          )}
          <div className="grid grid-cols-1 gap-4 xl:grid-cols-2">
            <LaunchCard launch={check.launch} mock={mock} />
            <SlopeCard slope={check.slope} check={check} mock={mock} />
          </div>
          <RuleCard check={check} mock={mock} />
        </>
      )}

      <footer className="flex flex-col gap-1">
        <p className="flex flex-wrap items-center gap-x-3 gap-y-1 text-xs text-muted-foreground">
          <span>Written by</span>
          {PHYSICS_FILES.map((p) => (
            <ScriptLink key={p} path={p} linked={linked(p)} />
          ))}
        </p>
        {check && (
          <p className="text-xs leading-relaxed text-muted-foreground">
            {check.entry.scoredAt && <>Scored {when(check.entry.scoredAt)} (London). </>}
            {check.sessions.length > 0 && (
              <>
                Sessions: <span className="font-mono">{check.sessions.join(", ")}</span>.{" "}
              </>
            )}
            {check.clean_drives !== null && <>{plain(check.clean_drives)} clean drives read. </>}
            {check.code_sha12 && (
              <>
                Code <span className="font-mono">{check.code_sha12}</span>.
              </>
            )}
          </p>
        )}
        {check && <Raw value={check.entry.raw} />}
      </footer>
    </section>
  );
}

function Raw({ value }: { value: unknown }) {
  return (
    <details className="text-xs">
      <summary className="inline-flex min-h-11 cursor-pointer items-center rounded-md text-muted-foreground select-none hover:text-foreground">
        Raw entry: <code className="ml-1 font-mono">{PHYSICS_KEY}</code>
      </summary>
      <pre className="mt-1 max-h-96 overflow-auto rounded-xl border bg-(--media) p-3 font-mono text-[11px] leading-relaxed whitespace-pre-wrap break-all" tabIndex={0}>
        {JSON.stringify(value, null, 1)}
      </pre>
    </details>
  );
}

function CardHead({ part, title, children }: { part: string; title: string; children?: ReactNode }) {
  return (
    <header className="flex flex-col gap-1">
      <p className={cn(look.label, "text-muted-foreground")}>{part}</p>
      <h3 className={cn(look.title, "text-balance")}>{title}</h3>
      {children}
    </header>
  );
}

function NotEnough({ why, path }: { why: string | null; path: string }) {
  return (
    <div className="flex flex-col gap-1 rounded-2xl border border-dashed px-4 py-3">
      <p className="text-[15px]">Not enough drives yet</p>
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
    <article className={cn(look.card, look.pad, "flex min-w-0 flex-col gap-4")}>
      <CardHead part="1 · Reported only" title="The launch angle of a forehand drive">
        <p className="text-sm leading-relaxed text-muted-foreground">
          The hackathon flew every forehand from one fixed angle. Each dot below is one clean drive&apos;s own launch angle, worked out from where
          it hit the front wall.
        </p>
      </CardHead>

      <div className="grid grid-cols-1 gap-x-5 gap-y-4 min-[420px]:grid-cols-2">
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
      </div>

      {launch.reported && launch.median_deg !== null && iv ? (
        <>
          <LaunchDots
            values={launch.values_deg}
            assumed={launch.assumed_deg}
            median={launch.median_deg}
            interval={iv}
            measuredLabel={measured}
            summary={`${launch.values_deg.length} drives as dots along a launch-angle axis. ${measured} median ${plain(launch.median_deg)} degrees, 80% interval ${span(iv)} degrees. The ASSUMED angle is ${plain(launch.assumed_deg)} degrees.`}
          />
          <PathTag path={`${key}.values_deg`} />
        </>
      ) : (
        <NotEnough why={launch.why} path={`${key}.why`} />
      )}

      <p className="border-t pt-3 text-xs leading-relaxed text-muted-foreground">
        <span className="font-semibold text-foreground">This changes no prediction.</span>{" "}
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
  return (
    <article className={cn(look.card, look.pad, "flex min-w-0 flex-col gap-4")}>
      <CardHead part="2 · Can switch the coach's height model" title="Launch angle for each degree of forearm roll">
        <p className="text-sm leading-relaxed text-muted-foreground">
          The RULES height model assumes more forearm roll at contact closes the face and lowers the launch. Each dot is one clean drive, with its
          block&apos;s average taken off both numbers, so a difference between blocks can&apos;t fake a slope.
        </p>
      </CardHead>

      <div className="grid grid-cols-1 gap-x-5 gap-y-4 min-[420px]:grid-cols-2">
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
                {check.seed !== null && <>, seed {check.seed}</>}.{" "}
                {slope.excludes_assumed === null ? null : slope.excludes_assumed ? "It excludes the assumed slope." : "It includes the assumed slope."}
              </>
            }
            path={`${key}.interval80`}
          />
        )}
      </div>

      {slope.reported && slope.slope !== null && iv ? (
        <>
          <RollScatter
            points={slope.points}
            slope={slope.slope}
            interval={iv}
            assumed={slope.assumed}
            measuredLabel={measured}
            summary={`${slope.points.length} drives: forearm roll across, launch angle up, each from its block's mean. FITTED slope ${plain(slope.slope)}, 80% interval ${span(iv)}. The ASSUMED slope is ${plain(slope.assumed)}.`}
          />
          <PathTag path={`${key}.points`} />
        </>
      ) : (
        <NotEnough why={slope.why} path={`${key}.why`} />
      )}

      {slope.blocks_left_out.length > 0 && (
        <div className="text-xs leading-relaxed text-muted-foreground">
          <p className="font-semibold text-foreground">Blocks left out of the slope</p>
          <ul className="mt-1 list-disc pl-5">
            {slope.blocks_left_out.map(([block, why]) => (
              <li key={block}>
                <span className="font-mono">{block}</span>: {why}
              </li>
            ))}
          </ul>
        </div>
      )}

      <p className="mt-auto border-t pt-3 text-xs leading-relaxed text-muted-foreground">
        A slope is how the two numbers go together inside a block. It is not proof that rolling the forearm causes the change, and noise in the
        watch&apos;s roll pulls it towards zero.
      </p>
    </article>
  );
}

function lockWords(lock: PhysicsLock): string {
  if (!lock.locked) return "No lock has been written.";
  const at = when(lock.locked_at);
  return `Locked${at ? ` ${at} (London)` : ""}.`;
}

function RuleCard({ check, mock }: { check: PhysicsCheck; mock: boolean }) {
  const { verdict, lock } = check;
  const deadline = when(lock.deadline);
  return (
    <article className={cn(look.card, look.pad, "flex min-w-0 flex-col gap-4")}>
      <CardHead part="The switch rule · fixed before any counted data" title="When the coach stops assuming">
        {check.entry.rule && (
          <p className="max-w-4xl text-sm leading-relaxed text-muted-foreground">
            <Prose text={check.entry.rule} />
          </p>
        )}
      </CardHead>

      <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
        <div className="flex min-w-0 flex-col gap-1.5 rounded-2xl border px-4 py-3">
          <p className={cn(look.label, "text-muted-foreground")}>On these drives</p>
          <p className="text-[15px] leading-snug font-semibold text-pretty first-letter:uppercase">
            {verdict.switch ? "The rule says switch" : "The rule says keep the assumed slope"} {mock && <LabelTag label="MOCK" />}
          </p>
          <p className="text-sm leading-relaxed text-muted-foreground first-letter:uppercase">
            <Prose text={verdict.words} />.
          </p>
          {verdict.applies && !lock.locked && (
            <p className="text-xs leading-relaxed text-muted-foreground first-letter:uppercase">
              <Prose text={verdict.applies} />.
            </p>
          )}
          <PathTag path={`${PHYSICS_KEY}.verdict.switch, .words`} />
        </div>

        <div className={cn("flex min-w-0 flex-col gap-1.5 rounded-2xl border px-4 py-3", !lock.locked && "border-dashed")}>
          <p className={cn(look.label, "text-muted-foreground")}>What the coach uses now</p>
          <p className="text-[15px] leading-snug font-semibold text-pretty">
            {lock.locked && lock.switched && lock.slope !== null ? (
              <Tagged label="FITTED">{plain(lock.slope)}</Tagged>
            ) : (
              <Tagged label="ASSUMED">{plain(check.slope.assumed)}</Tagged>
            )}
          </p>
          <p className="text-sm leading-relaxed text-muted-foreground">
            {lockWords(lock)}{" "}
            {lock.locked && lock.switched && lock.interval80 && (
              <>
                The RULES height model uses the fitted slope with its 80% interval, {span(lock.interval80)}, as the range
                {lock.n_hits !== null && lock.n_blocks !== null && (
                  <>
                    , fitted over {lock.n_hits} drives in {lock.n_blocks} blocks
                  </>
                )}
                .
              </>
            )}
            {lock.locked && lock.switched === false && <>The RULES height model kept the assumed slope.</>}
            {!lock.locked && deadline && <>It is due by {deadline} (London), and until then the RULES height model keeps the assumed slope.</>}
          </p>
          {lock.locked && lock.why && (
            <p className="text-xs leading-relaxed text-muted-foreground first-letter:uppercase">
              <Prose text={lock.why} />.
            </p>
          )}
          {lock.locked && lock.sessions.length > 0 && (
            <p className="text-xs leading-relaxed text-muted-foreground">
              From <span className="font-mono">{lock.sessions.join(", ")}</span>
              {lock.file && (
                <>
                  , kept in <span className="font-mono break-all">{lock.file}</span>
                </>
              )}
              .
            </p>
          )}
          <PathTag path={`${PHYSICS_KEY}.lock`} />
        </div>
      </div>
    </article>
  );
}
