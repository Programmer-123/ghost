// C1, the headline: before the trials, "not measured yet" with the bars fixed in advance; after them, named
// the fault (right of n against chance, Wilson 95%), the numbers reported beside it, the scatter and every
// trial. Every number is c1's in results.json, shown as written, with its key underneath. Laid out as read-outs:
// the result and the bars visible, the long wording (the test, why the bars came first, the table for fewer
// trials, every trial's row) behind disclosures.

import type { ReactNode } from "react";
import { Check, Link2, X } from "lucide-react";
import { HonestyTag, Pips, Rows, Tag } from "@/components/ghost/blocks";
import { cn } from "@/lib/utils";
import { GHOST_COLOUR, YOU_COLOUR } from "../colours";
import { look } from "../look";
import { Disclosure, Figure, GroupLabel, MockChip, Note, NotYet, PathTag, Prose, Raw, SectionHead, StatusChip, WrittenBy, written } from "./bits";
import { when } from "./claim-card";
import {
  bullet,
  chanceWords,
  CONDITION_WORDS,
  dayIn,
  percent,
  pWords,
  shortHash,
  signed,
  stripMock,
  type C1,
  type C1Error,
  type C1Trial,
  type ClaimDoc,
  type Count,
  type Slot,
  type TargetBar,
} from "./results";
import { TrialScatter, type ScatterPoint } from "./trial-scatter";

type Linked = (p: string) => boolean;

const RULE_FILES = ["scripts/trial_report.py", "services/coach/trial_score.py", "services/coach/trial_design.py", "docs/showcase/CLAIMS.md"];

/** The most pips a row draws; a bigger count is written in words only. */
const PIP_MAX = 60;

export function C1Section({ slot, doc, mock, linked }: { slot: Slot<C1>; doc: ClaimDoc | undefined; mock: boolean; linked: Linked }) {
  const c1 = slot.state === "ok" ? slot.value : null;
  const status = slot.state === "invalid" ? "invalid" : (c1?.entry.status ?? "not-measured");
  return (
    <section aria-labelledby="c1-heading" className="flex flex-col gap-8 border-t border-(--line-strong) pt-6">
      <SectionHead
        id="c1-heading"
        eyebrow="Claim C1 · the headline"
        title={doc?.title ?? "The ghost was right"}
        tags={
          <>
            <StatusChip status={status} />
            {c1?.entry.label && <Tag>{c1.entry.label}</Tag>}
            {mock && <MockChip />}
          </>
        }
        checked="Checked: does the coach name the fault injected into the swing, in blind trials on court, against bars fixed before any trial?"
      />

      {slot.state === "invalid" ? (
        <div role="alert" className="flex flex-col gap-2 border border-destructive/50 p-4 text-sm leading-relaxed">
          <p>
            <code className="font-mono">c1</code> is in results.json but not in the shape{" "}
            <code className="font-mono">scripts/trial_report.py</code> writes, so none of it is shown: {slot.reason}.
          </p>
          <Raw path="c1" value={slot.raw} />
        </div>
      ) : c1 === null ? (
        <div className="flex flex-col gap-3">
          <NotYet />
          <p className="text-sm text-muted-foreground">
            <code className="font-mono">scripts/trial_report.py</code> hasn&apos;t written <code className="font-mono">c1</code> to results.json.
          </p>
          <TheTest doc={doc} />
        </div>
      ) : c1.trials_played === 0 ? (
        <NotMeasured c1={c1} doc={doc} />
      ) : (
        <Scored c1={c1} mock={mock} />
      )}

      {c1 && c1.warnings.length > 0 && (
        <Note tone="error" className="text-xs">
          <span className="font-medium text-foreground">Left out of this page, because results.json doesn&apos;t have them in the shape it reads:</span>
          {c1.warnings.map((w) => (
            <span key={w} className="mt-1 block">
              – {w}
            </span>
          ))}
        </Note>
      )}

      <footer className="flex flex-col gap-2 border-t pt-3">
        <WrittenBy paths={RULE_FILES} linked={linked} />
        {c1 && <Raw path="c1" value={c1.entry.raw} className="border-t-0" />}
      </footer>
    </section>
  );
}

/** CLAIMS.md's own words for the test and the main result, behind a disclosure. */
function TheTest({ doc }: { doc: ClaimDoc | undefined }) {
  const test = bullet(doc, "The test");
  const main = bullet(doc, "Main result");
  if (!test && !main) return null;
  return (
    <Disclosure summary="The test, as CLAIMS.md words it">
      {test && (
        <p className="max-w-[72ch] text-pretty">
          <span className="text-foreground">The test. </span>
          <Prose text={test.text} />
        </p>
      )}
      {main && (
        <div className="max-w-[72ch]">
          <p className="text-pretty">
            <span className="text-foreground">Main result. </span>
            <Prose text={main.text} />
          </p>
          {main.subs.length > 0 && (
            <ul className="mt-1 flex flex-col gap-0.5 pl-5 text-muted-foreground [list-style:'–_']">
              {main.subs.map((s) => (
                <li key={s}>
                  <Prose text={s} />
                </li>
              ))}
            </ul>
          )}
        </div>
      )}
      <p className="text-[11px] text-muted-foreground">
        Quoted from <code className="font-mono">docs/showcase/CLAIMS.md</code>.
      </p>
    </Disclosure>
  );
}

// ---- before the trials ------------------------------------------------------------------------------

/** One bar fixed before the trials: its name, the bar as a big thin numeral, and what chance does against it. */
function BarRow({ title, note, bar, path }: { title: string; note: string; bar: TargetBar; path: string }) {
  return (
    <div className="grid grid-cols-[minmax(0,1fr)_auto] items-end gap-x-6 gap-y-2 border-t py-5">
      <div className="flex min-w-0 flex-col gap-1">
        <p className="text-[17px] leading-snug text-foreground">{title}</p>
        <p className={cn(look.label, "text-muted-foreground")}>{note}</p>
      </div>
      <p className="flex flex-col items-end gap-1 text-right">
        <span className="ghost-display text-[52px] leading-none tabular-nums sm:text-[60px]">{bar.bar === null ? "no bar" : bar.bar}</span>
        <span className="font-mono text-[12px] tracking-[0.04em] whitespace-nowrap text-(--soft)">of {bar.of} fault trials</span>
      </p>
      <p className="col-span-full max-w-[60ch] text-sm leading-relaxed text-pretty text-muted-foreground">
        Chance alone gets each one right {chanceWords(bar.chance)}
        {bar.p_value_at_bar !== null && bar.bar !== null && (
          <>
            , and reaches {bar.bar} of {bar.of} only {percent(bar.p_value_at_bar)} of the time (p ={" "}
            <span className={look.value}>{written(bar.p_value_at_bar)}</span>)
          </>
        )}
        .
      </p>
      <PathTag className="col-span-full" path={`${path}.bar, .of, .chance, .p_value_at_bar`} />
    </div>
  );
}

function NotMeasured({ c1, doc }: { c1: C1; doc: ClaimDoc | undefined }) {
  const day = dayIn(bullet(doc, "The test")?.text);
  const t = c1.target;
  return (
    <div className="flex flex-col gap-8">
      <div className="grid gap-x-16 gap-y-10 lg:grid-cols-[minmax(0,5fr)_minmax(0,7fr)]">
        <div className="flex min-w-0 flex-col gap-6">
          <div className="flex flex-col gap-3">
            <GroupLabel>Result</GroupLabel>
            <NotYet />
            {c1.entry.why && <p className="max-w-[56ch] text-sm leading-relaxed text-pretty text-muted-foreground first-letter:uppercase">{c1.entry.why}.</p>}
            <PathTag path="c1.result, c1.why" />
          </div>
          <Rows>
            <Figure label="Blind trials on court" value={day ?? "See CLAIMS.md"} path="from CLAIMS.md (C1)" />
            <Figure label="Trials planned" value={c1.trials_planned} path="c1.trials_planned" />
            <Figure
              label="Trials played"
              value={c1.trials_played}
              path="c1.trials_played"
              detail={c1.trials_planned <= PIP_MAX ? <Pips lit={0} dim={Math.max(0, c1.trials_planned - c1.trials_played)} className="pt-1" /> : undefined}
            />
          </Rows>
        </div>

        <div className="flex min-w-0 flex-col gap-3">
          <GroupLabel>The bars, fixed before any trial</GroupLabel>
          {t ? (
            <>
              <div className="flex flex-col [&>*:last-child]:border-b">
                <BarRow title="Named the injected fault" note="the main result" bar={t.named_fault} path="c1.target.named_fault" />
                <BarRow title="Miss shrank" note="reported beside it, never instead" bar={t.miss_shrank} path="c1.target.miss_shrank" />
              </div>
              <Disclosure summary="Why they were fixed first" className="border-t-0">
                <p className="max-w-[68ch] text-pretty">
                  A bar picked after the trials could be set just under whatever score came out. These were written down first (
                  {typeof c1.entry.raw.rules === "string" ? c1.entry.raw.rules : "docs/showcase/CLAIMS.md"}), so a miss has to be reported as a
                  miss.
                  {t.rule && <> The rule: {t.rule}.</>}
                </p>
                <PathTag path="c1.rules, c1.target.rule" />
              </Disclosure>
            </>
          ) : (
            <p className="text-sm text-muted-foreground">c1 has no targets yet (c1.target).</p>
          )}
        </div>
      </div>
      <div className="flex flex-col [&>*:last-child]:border-b">
        <TheTest doc={doc} />
        {t && <FewerTrials target={t} />}
      </div>
    </div>
  );
}

function FewerTrials({ target }: { target: NonNullable<C1["target"]> }) {
  const named = new Map(target.bars_named_fault);
  const shrank = new Map(target.bars_miss_shrank);
  const ns = [...new Set([...named.keys(), ...shrank.keys()])].filter((n) => named.get(n) != null || shrank.get(n) != null).sort((a, b) => a - b);
  if (ns.length === 0) return null;
  return (
    <Disclosure summary="If fewer trials are played: the bar for each number of fault trials">
      <div role="region" aria-label="Bars by fault trials played" tabIndex={0} className="overflow-x-auto border-y">
        <table className="w-full min-w-[560px] font-mono text-[12.5px] tabular-nums">
          <caption className="sr-only">The fewest right answers chance reaches less than 5% of the time, for each number of fault trials played</caption>
          <thead>
            <tr className="border-b text-left text-muted-foreground">
              <th scope="row" className={cn(look.label, "sticky left-0 bg-(--panel) px-3 py-2.5 font-normal")}>Fault trials played</th>
              {ns.map((n) => (
                <th key={n} scope="col" className="px-2 py-2.5 text-center font-normal">{n}</th>
              ))}
            </tr>
          </thead>
          <tbody>
            {[
              ["Named the fault", named],
              ["Miss shrank", shrank],
            ].map(([name, map]) => (
              <tr key={name as string} className="border-b last:border-b-0">
                <th scope="row" className="sticky left-0 bg-(--panel) px-3 py-2.5 text-left font-sans text-[13px] font-normal whitespace-nowrap text-foreground">{name as string}</th>
                {ns.map((n) => (
                  <td key={n} className="px-2 py-2.5 text-center text-foreground">{(map as Map<number, number | null>).get(n) ?? "–"}</td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="text-xs text-muted-foreground">“–”: no count is rare enough for that many trials.</p>
      <PathTag path="c1.target.bars_by_fault_trials_played" />
    </Disclosure>
  );
}

// ---- after the trials -------------------------------------------------------------------------------

/**
 * 0 to 100% as an instrument scale: hairline axis and ticks, chance as a thin tick, the bar as a white tick, the
 * Wilson 95% interval as a grey line and the result as a ring. Positions only; every label is the file's, and the
 * line under it says the same in words.
 */
export function IntervalStrip({ count }: { count: Count }) {
  const pos = (share: number) => `${Math.min(100, Math.max(0, share * 100))}%`;
  const at = count.of > 0 ? count.right / count.of : 0;
  const bar = count.bar !== null && count.of > 0 ? count.bar / count.of : null;
  return (
    <div className="relative mx-2 mt-12 mb-8 h-4" aria-hidden>
      <span className="absolute inset-x-0 top-1/2 h-px bg-(--line-strong)" />
      {[0, 0.25, 0.5, 0.75, 1].map((t) => (
        <span key={t} className="absolute top-1/2 h-1.5 w-px bg-(--line-strong)" style={{ left: pos(t) }}>
          <span className="absolute top-3 left-0 -translate-x-1/2 font-mono text-[10px] tracking-[0.04em] text-muted-foreground tabular-nums">
            {Math.round(t * 100)}%
          </span>
        </span>
      ))}
      {count.wilson_95 && (
        <span
          className="absolute top-1/2 h-[3px] -translate-y-1/2 bg-foreground/40"
          style={{ left: pos(count.wilson_95[0]), width: `${(count.wilson_95[1] - count.wilson_95[0]) * 100}%` }}
        />
      )}
      <span className="absolute -top-1 h-6 w-px bg-muted-foreground" style={{ left: pos(count.chance) }} />
      <span className="absolute -top-6 -translate-x-1/2 font-mono text-[10.5px] tracking-[0.06em] whitespace-nowrap text-muted-foreground uppercase" style={{ left: pos(count.chance) }}>
        chance
      </span>
      {bar !== null && (
        <>
          {/* the bar's label sits a row above chance's, so the two never meet and neither covers a tick */}
          <span className="absolute -top-6 h-[44px] w-px bg-foreground" style={{ left: pos(bar) }} />
          <span className="absolute -top-11 -translate-x-1/2 font-mono text-[10.5px] tracking-[0.06em] whitespace-nowrap text-foreground uppercase" style={{ left: pos(bar) }}>
            bar {count.bar}
          </span>
        </>
      )}
      <span className="absolute top-1/2 size-3 -translate-x-1/2 -translate-y-1/2 rounded-full border border-foreground bg-(--panel)" style={{ left: pos(at) }} />
    </div>
  );
}

function countLine(c: Count): ReactNode {
  return (
    <>
      {c.bar !== null && <>bar {c.bar} · </>}chance {chanceWords(c.chance)}
      {c.p_value !== null && <> · p {c.p_value === 0 ? "" : "= "}{pWords(c.p_value)}</>}
      {c.wilson_95 && (
        <>
          {" "}
          · Wilson 95% {percent(c.wilson_95[0])} to {percent(c.wilson_95[1])}
        </>
      )}
    </>
  );
}

/** A cell of a ruled grid (the grid draws the left and top hairlines, each cell its right and bottom). */
const CELL = "flex min-w-0 flex-col gap-3 border-r border-b p-5 sm:p-6";

function CountTile({ title, note, count, path, extra }: { title: string; note: string; count: Count | null; path: string; extra?: ReactNode }) {
  return (
    <div className={CELL}>
      <div className="flex flex-wrap items-baseline justify-between gap-x-3 gap-y-1">
        <p className="text-[15px] leading-snug text-foreground">{title}</p>
        {count?.met !== null && count?.met !== undefined && <StatusChip status={count.met ? "met" : "missed"} />}
      </div>
      {count ? (
        <>
          <p className="flex flex-wrap items-baseline gap-x-2.5">
            <span className="ghost-display text-[48px] leading-none tabular-nums">{count.right}</span>
            <span className="font-mono text-[12px] tracking-[0.04em] text-(--soft)">of {count.of}</span>
          </p>
          {count.of <= PIP_MAX && <Pips lit={count.right} hollow={count.of - count.right} />}
          <p className="font-mono text-[11px] leading-relaxed tracking-[0.02em] text-muted-foreground">{countLine(count)}</p>
        </>
      ) : (
        <p className="text-sm text-muted-foreground">Not in results.json yet.</p>
      )}
      {extra}
      <p className="text-xs leading-relaxed text-pretty text-muted-foreground">{note}</p>
      <PathTag path={path} className="mt-auto" />
    </div>
  );
}

function Cm({ value, label }: { value: number; label: "MEASURED" | "PREDICTED" | "MOCK" }) {
  const colour = label === "MEASURED" ? YOU_COLOUR : label === "PREDICTED" ? GHOST_COLOUR : undefined;
  return (
    <span className="inline-flex items-baseline gap-2">
      <span className={cn(look.value, !colour && "text-muted-foreground")} style={colour ? { color: colour } : undefined}>
        {signed(value)} cm
      </span>
      <HonestyTag label={label} />
    </span>
  );
}

function ErrorTile({ error, mock }: { error: C1Error | null; mock: boolean }) {
  return (
    <div className={CELL}>
      <div className="flex flex-wrap items-baseline justify-between gap-x-3 gap-y-1">
        <p className="text-[15px] leading-snug text-foreground">Prediction error</p>
        {error && <Tag tone={error.claimed ? "plain" : "muted"}>{error.claimed ? "Claimed" : "Not claimed"}</Tag>}
      </div>
      {error && error.agent_mae_paired !== null ? (
        <>
          <p className="flex flex-wrap items-baseline gap-x-2.5 gap-y-1">
            <span className="ghost-display text-[48px] leading-none tabular-nums" style={mock ? undefined : { color: GHOST_COLOUR }}>
              {error.agent_mae_paired}
            </span>
            <span className="font-mono text-[12px] tracking-[0.04em] text-(--soft)">cm</span>
            <HonestyTag label={mock ? "MOCK" : "PREDICTED"} />
          </p>
          <p className="text-xs leading-relaxed text-pretty text-muted-foreground">
            Mean absolute error of the predicted change in miss, over {error.paired_trials} trials. The naive guess (“{error.naive ?? "the miss returns to the usual average"}”) was off by{" "}
            <span className={cn(look.value, "text-foreground")}>{error.naive_mae_paired ?? "–"} cm</span> on the same trials
            {error.agent_closer_in !== null && <>; the prediction was closer in {error.agent_closer_in}</>}.
            {error.bootstrap_95 && (
              <>
                {" "}
                Bootstrap 95%: {error.bootstrap_95[0]} to {error.bootstrap_95[1]} cm.
              </>
            )}
          </p>
        </>
      ) : (
        <p className="text-sm text-muted-foreground">No trial has both a prediction and a retest yet.</p>
      )}
      <p className="text-xs leading-relaxed text-pretty text-muted-foreground">Claimed only when it beats the naive guess, which was written down before each retest.</p>
      <PathTag
        className="mt-auto"
        path={`c1.error.agent_mae_paired, .naive_mae_paired, .paired_trials, .claimed${error?.bootstrap_key ? `, .${error.bootstrap_key}` : ""}`}
      />
    </div>
  );
}

function verdict(t: C1Trial): { ok: boolean | null; text: string } {
  if (t.condition === "normal") {
    if (t.answer === "decline") return { ok: true, text: "Right to decline" };
    if (t.answer === "fix") return { ok: false, text: "False alarm" };
    return { ok: null, text: "No answer" };
  }
  if (t.named_fault === true) return { ok: true, text: "Named it" };
  if (t.answer === "decline") return { ok: false, text: "Declined: a miss" };
  if (t.answer === "no answer") return { ok: false, text: "No answer: a miss" };
  return { ok: false, text: "Another fault: a miss" };
}

function rangeOf(t: C1Trial): { low: number; high: number; words: string } | null {
  if (t.retest_gain_low_cm !== null && t.retest_gain_high_cm !== null) return { low: t.retest_gain_low_cm, high: t.retest_gain_high_cm, words: "80% retest range" };
  if (t.predicted_gain_low_cm !== null && t.predicted_gain_high_cm !== null) return { low: t.predicted_gain_low_cm, high: t.predicted_gain_high_cm, words: "model range" };
  return null;
}

function Scored({ c1, mock }: { c1: C1; mock: boolean }) {
  const nf = c1.named_fault;
  const predicted = mock ? "MOCK" : "PREDICTED";
  const measured = mock ? "MOCK" : "MEASURED";
  const points: ScatterPoint[] = c1.trials.flatMap((t) => {
    if (t.predicted_gain_cm === null || t.measured_gain_cm === null) return [];
    const r = rangeOf(t);
    return [{
      trial: t.trial,
      instruction: CONDITION_WORDS[t.condition],
      predicted: t.predicted_gain_cm,
      measured: t.measured_gain_cm,
      low: r?.low ?? null,
      high: r?.high ?? null,
      se: t.measured_gain_se_cm,
      named: t.named_fault,
      fix: t.fix,
    }];
  });
  const retestRanges = c1.trials.some((t) => t.retest_gain_low_cm !== null);
  const modelRanges = !retestRanges && c1.trials.some((t) => t.predicted_gain_low_cm !== null);
  const chainOk = c1.chain?.verified === true;
  return (
    <div className="flex flex-col gap-10">
      {nf && (
        <div className="grid items-start gap-x-16 gap-y-8 lg:grid-cols-[minmax(0,1fr)_minmax(0,1fr)]">
          <div className="flex min-w-0 flex-col gap-4">
            <GroupLabel>Named the injected fault · the main result</GroupLabel>
            <p className="flex flex-wrap items-baseline gap-x-4 gap-y-2">
              <span className="ghost-display text-[88px] leading-[0.9] tabular-nums sm:text-[112px]">{nf.right}</span>
              <span className="font-mono text-[13px] tracking-[0.04em] text-(--soft) sm:text-[14px]">of {nf.of} fault trials</span>
              {mock && <HonestyTag label="MOCK" />}
            </p>
            {nf.of <= PIP_MAX && <Pips lit={nf.right} hollow={nf.of - nf.right} />}
            <p className="max-w-[60ch] text-[17px] leading-snug text-pretty text-foreground first-letter:uppercase">{stripMock(c1.entry.result ?? "")}</p>
            <PathTag path="c1.named_fault.right, .of · c1.result" />
          </div>
          <div className="flex min-w-0 flex-col gap-3">
            <IntervalStrip count={nf} />
            <p className="font-mono text-[12px] leading-relaxed tracking-[0.02em] text-(--soft)">{countLine(nf)}</p>
            <p className="text-xs leading-relaxed text-muted-foreground">The ring is the result and the grey line its Wilson 95% interval.</p>
            <p className="text-xs leading-relaxed text-pretty text-muted-foreground">
              A decline or no answer on a fault trial counts as a miss
              {nf.declines !== null && <> ({nf.declines} declined</>}
              {nf.no_answer !== null && <>, {nf.no_answer} with no answer</>}
              {nf.declines !== null && <>)</>}. {c1.trials_played} of {c1.trials_planned} trials played.
            </p>
            {nf.by_condition.length > 0 && (
              <dl className="grid grid-cols-2 border-t border-l min-[480px]:grid-cols-4">
                {nf.by_condition.map(([c, v]) => (
                  <div key={c} className="flex flex-col gap-1 border-r border-b px-3 py-2.5">
                    <dt className="text-[11.5px] text-muted-foreground">{CONDITION_WORDS[c as keyof typeof CONDITION_WORDS] ?? c}</dt>
                    <dd className={cn(look.value, "text-sm text-foreground")}>{v.right} of {v.of}</dd>
                  </div>
                ))}
              </dl>
            )}
            <PathTag path="c1.named_fault.chance, .bar, .p_value, .wilson_95, .declines, .no_answer, .by_condition · c1.trials_played" />
          </div>
        </div>
      )}

      <div className="grid border-t border-l sm:grid-cols-2 xl:grid-cols-4">
        <CountTile
          title="Miss shrank"
          note="With the fault kept on the retest, a cue that does nothing shrinks the miss half the time. Reported beside the main result, never instead of it."
          count={c1.miss_shrank}
          path="c1.miss_shrank"
        />
        <CountTile
          title="Predicted direction right"
          note="Fault trials where the miss moved the way the logged prediction said."
          count={c1.predicted_direction}
          path={`c1.${c1.direction_key ?? "predicted_direction"}`}
        />
        <ErrorTile error={c1.error} mock={mock} />
        <div className={CELL}>
          <p className="text-[15px] leading-snug text-foreground">Play normally</p>
          {c1.play_normally ? (
            <>
              <p className="flex flex-wrap items-baseline gap-x-2.5">
                <span className="ghost-display text-[48px] leading-none tabular-nums">{c1.play_normally.declined}</span>
                <span className="font-mono text-[12px] tracking-[0.04em] text-(--soft)">of {c1.play_normally.of} declined</span>
              </p>
              {c1.play_normally.of <= PIP_MAX && (
                <Pips lit={c1.play_normally.declined} hollow={c1.play_normally.of - c1.play_normally.declined} />
              )}
              <p className="text-xs leading-relaxed text-muted-foreground">
                {c1.play_normally.false_alarms.length === 0 ? (
                  "No false alarms."
                ) : (
                  <>
                    False alarm{c1.play_normally.false_alarms.length > 1 ? "s" : ""}:{" "}
                    {c1.play_normally.false_alarms.map((f, i) => (
                      <span key={`${f}-${i}`}>
                        {i > 0 && ", "}
                        <code className="font-mono text-(--soft)">{f}</code>
                      </span>
                    ))}
                  </>
                )}
              </p>
            </>
          ) : (
            <p className="text-sm text-muted-foreground">Not in results.json yet.</p>
          )}
          <p className="text-xs leading-relaxed text-muted-foreground">With no fault to find, declining is the right answer.</p>
          <PathTag path="c1.play_normally" className="mt-auto" />
        </div>
      </div>

      <div className="flex flex-col gap-4">
        <div className="flex flex-col gap-1.5">
          <h3 className="ghost-swing-display text-[24px] leading-tight sm:text-[28px]">Predicted against measured, trial by trial</h3>
          <p className="max-w-[72ch] text-sm leading-relaxed text-pretty text-muted-foreground">
            Each mark is one trial with a logged prediction and a retest. A mark on the diagonal means the retest measured exactly what was predicted.
          </p>
        </div>
        {points.length > 0 ? (
          <TrialScatter
            points={points}
            mock={mock}
            rangeWords={retestRanges ? "80% retest range" : modelRanges ? "model range" : null}
            rangePath={retestRanges ? "c1.trials[i].retest_gain_low_cm / _high_cm" : modelRanges ? "c1.trials[i].predicted_gain_low_cm / _high_cm" : null}
          />
        ) : (
          <p className="border border-dashed px-4 py-6 text-center text-sm text-muted-foreground">No trial has both a prediction and a measured retest yet.</p>
        )}
      </div>

      <Disclosure summary="Every trial played" className="border-b" bodyClassName="pl-0">
        <p className="max-w-[72ch] text-pretty">
          The secret instruction is shown only now that the trials are scored. A trial gets one answer: its first prediction or decline in the hash-chained log.
        </p>
        <div role="region" aria-label="Every trial played" tabIndex={0} className="overflow-x-auto border-y">
          <table className="w-full min-w-[980px] text-left text-sm">
            <caption className="sr-only">One row per trial played, from c1.trials in results.json</caption>
            <thead className="border-b text-muted-foreground">
              <tr className="align-bottom">
                <th scope="col" className={cn(look.label, "sticky left-0 z-10 bg-(--panel) px-3 py-2.5 font-normal")}>Trial</th>
                <Th label="Secret instruction" k="condition" />
                <Th label="Agent's answer" k="answer, fix" />
                <Th label="Verdict" k="named_fault" />
                <Th label="Predicted change in miss" k="predicted_gain_cm" />
                <Th label="Measured change in miss" k="measured_gain_cm" />
                <Th label="Retest followed the cue" k="compliant" />
                <Th label="Logged line" k="decision_hash" />
              </tr>
            </thead>
            <tbody>
              {c1.trials.map((t) => {
                const v = verdict(t);
                const r = rangeOf(t);
                return (
                  <tr key={t.trial} className="border-b align-top last:border-b-0">
                    <th scope="row" className="sticky left-0 z-10 bg-(--panel) px-3 py-3 font-mono text-[13px] font-normal text-foreground tabular-nums">{t.trial}</th>
                    <td className="px-3 py-3 whitespace-nowrap text-foreground">{CONDITION_WORDS[t.condition]}</td>
                    <td className="px-3 py-3">
                      {t.answer === "fix" ? (
                        <code className="font-mono text-[12.5px] text-foreground">{t.fix ?? "fix"}</code>
                      ) : (
                        <span className="text-muted-foreground">{t.answer === "decline" ? "Declined" : t.answer === "no answer" ? "No answer" : "Not played"}</span>
                      )}
                    </td>
                    <td className="px-3 py-3">
                      <span className={cn("inline-flex items-center gap-1.5 whitespace-nowrap", v.ok === true ? "text-foreground" : v.ok === false ? "text-destructive" : "text-muted-foreground")}>
                        {v.ok === true ? <Check aria-hidden className="size-3.5" /> : v.ok === false ? <X aria-hidden className="size-3.5" /> : null}
                        {v.text}
                      </span>
                    </td>
                    <td className="px-3 py-3">
                      {t.predicted_gain_cm !== null ? (
                        <div className="flex flex-col gap-0.5">
                          <Cm value={t.predicted_gain_cm} label={predicted} />
                          {r && <span className="text-xs text-muted-foreground">{r.words} {signed(r.low)} to {signed(r.high)}</span>}
                          {t.naive_gain_cm !== null && <span className="text-xs text-muted-foreground">naive guess {signed(t.naive_gain_cm)}</span>}
                        </div>
                      ) : (
                        <span className="text-muted-foreground">–</span>
                      )}
                    </td>
                    <td className="px-3 py-3">
                      {t.measured_gain_cm !== null ? (
                        <div className="flex flex-col gap-0.5">
                          <Cm value={t.measured_gain_cm} label={measured} />
                          {t.measured_gain_se_cm !== null && <span className="text-xs text-muted-foreground">SE {t.measured_gain_se_cm}</span>}
                          {t.miss_shrank !== null && <span className="text-xs text-muted-foreground">miss {t.miss_shrank ? "shrank" : "did not shrink"}</span>}
                        </div>
                      ) : (
                        <span className="text-muted-foreground">{t.answer === "fix" ? "no retest" : "–"}</span>
                      )}
                    </td>
                    <td className="px-3 py-3">
                      {t.compliant === null || t.change_made_share === null ? (
                        <span className="text-muted-foreground">–</span>
                      ) : (
                        <div className="flex flex-col gap-0.5">
                          <span className="text-foreground">{t.compliant ? "Yes" : "No"}</span>
                          <span className="text-xs text-muted-foreground">made {t.change_made_share} of the asked change</span>
                        </div>
                      )}
                    </td>
                    <td className="px-3 py-3">
                      {t.decision_hash ? (
                        <div className="flex flex-col gap-0.5">
                          <code className="font-mono text-[12px] text-foreground" title={t.decision_hash}>{shortHash(t.decision_hash)}…</code>
                          <span className={cn("inline-flex items-center gap-1 text-xs", chainOk ? "text-foreground" : "text-muted-foreground")}>
                            <Link2 aria-hidden className="size-3.5" />
                            {chainOk ? "chain checked" : "chain not in results.json"}
                          </span>
                          {t.decision_time && <span className="text-xs text-muted-foreground">{when(t.decision_time)}</span>}
                        </div>
                      ) : (
                        <span className="text-xs text-muted-foreground">{t.decision_id ?? "–"}</span>
                      )}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
        <p className="text-xs leading-relaxed text-muted-foreground">
          + means the miss got smaller. Predicted numbers were logged before the retest; measured ones come from the retest&apos;s 5 balls.
        </p>
      </Disclosure>

      <div className="grid border-t border-l md:grid-cols-3">
        <div className={CELL}>
          <p className="text-[15px] leading-snug text-foreground">The prediction log&apos;s chain</p>
          {c1.chain ? (
            <>
              <p className="inline-flex items-center gap-2 text-sm text-foreground">
                {c1.chain.verified ? <Check aria-hidden className="size-4" /> : <X aria-hidden className="size-4 text-destructive" />}
                {c1.chain.verified ? "Every hash and link checked out" : "The chain did not check out"}
                {c1.chain.lines !== null && <> over {c1.chain.lines} lines</>}
              </p>
              {c1.chain.last_hash && (
                <p className="text-xs text-muted-foreground">
                  Last hash <code className="font-mono break-all text-(--soft)">{c1.chain.last_hash}</code>
                </p>
              )}
              {c1.chain.checked_at && <p className="text-xs text-muted-foreground">Checked {when(c1.chain.checked_at)} (London)</p>}
            </>
          ) : (
            <p className="text-sm leading-relaxed text-muted-foreground">
              Not in results.json. <code className="font-mono">scripts/trial_report.py</code> checks every hash before it writes c1, and refuses a broken chain.
            </p>
          )}
          <PathTag path="c1.chain" className="mt-auto" />
        </div>
        <div className={cn(CELL, "gap-0 py-2 sm:py-3")}>
          <Figure
            className="border-t-0"
            wide
            label="Compliant trials only (secondary: picked after the result is known)"
            value={
              c1.compliant_only?.miss_shrank ? (
                <>
                  miss shrank in {c1.compliant_only.miss_shrank.right} of {c1.compliant_only.miss_shrank.of}
                </>
              ) : (
                "–"
              )
            }
            detail={
              c1.compliant_only ? (
                <>
                  {c1.compliant_only.trials} fault trials where the retest swing moved toward the ghost.
                  {c1.compliant_only.error?.agent_mae_paired != null && (
                    <> Prediction error {c1.compliant_only.error.agent_mae_paired} cm against the naive guess&apos;s {c1.compliant_only.error.naive_mae_paired ?? "–"} cm.</>
                  )}
                </>
              ) : (
                "Not in results.json yet."
              )
            }
            path="c1.compliant_only"
          />
        </div>
        <div className={cn(CELL, "gap-0 py-2 sm:py-3")}>
          <Figure
            className="border-t-0"
            wide
            label="Ball speed"
            value={c1.speed ? (c1.speed.scored ? "Scored" : "Not scored") : "–"}
            detail={c1.speed?.why ?? undefined}
            path="c1.speed"
          />
        </div>
      </div>
      {(c1.session || c1.played_from) && (
        <p className="font-mono text-[11px] leading-relaxed tracking-[0.02em] text-muted-foreground">
          {c1.session && <>Session <code className="text-(--soft)">{c1.session}</code>. </>}
          {c1.played_from && <>Trials counted as played from the {c1.played_from}. </>}
          <span>c1.session, c1.played_from</span>
        </p>
      )}
    </div>
  );
}

function Th({ label, k }: { label: string; k: string }) {
  return (
    <th scope="col" className="px-3 py-2.5 font-normal">
      <span className="block text-[12.5px] text-foreground">{label}</span>
      <code className="block font-mono text-[10px] font-normal text-muted-foreground">{k}</code>
    </th>
  );
}
