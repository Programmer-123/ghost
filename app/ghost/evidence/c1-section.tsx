// C1, the headline: before the trials, "not measured yet" with the bars fixed in advance; after them, named
// the fault (right of n against chance, Wilson 95%), the numbers reported beside it, the scatter and every
// trial. Every number is c1's in results.json, shown as written, with its key underneath.

import type { ReactNode } from "react";
import { Check, Link2, X } from "lucide-react";
import { cn } from "@/lib/utils";
import { LabelTag } from "../agent-values";
import { GHOST_COLOUR, YOU_COLOUR } from "../colours";
import { look } from "../look";
import { Chip, Figure, MockChip, PathTag, Prose, ScriptLink, StatusChip, written } from "./bits";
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

export function C1Section({ slot, doc, mock, linked }: { slot: Slot<C1>; doc: ClaimDoc | undefined; mock: boolean; linked: Linked }) {
  const c1 = slot.state === "ok" ? slot.value : null;
  const status = slot.state === "invalid" ? "invalid" : (c1?.entry.status ?? "not-measured");
  return (
    <section aria-labelledby="c1-heading" className="flex flex-col gap-4">
      <header className="flex flex-wrap items-end justify-between gap-3">
        <div className="flex flex-col gap-1">
          <p className={cn(look.label, "text-muted-foreground")}>Claim C1 · the headline</p>
          <h2 id="c1-heading" className="ghost-swing-display text-[26px] leading-tight tracking-[-0.5px] sm:text-[32px]">
            {doc?.title ?? "The ghost was right"}
          </h2>
        </div>
        <div className="flex flex-wrap items-center gap-1.5">
          <StatusChip status={status} />
          {c1?.entry.label && <Chip>{c1.entry.label}</Chip>}
          {mock && <MockChip />}
        </div>
      </header>

      {slot.state === "invalid" ? (
        <div role="alert" className={cn(look.card, look.pad, "flex flex-col gap-2 border-destructive/50 text-sm")}>
          <p>
            <code className="font-mono">c1</code> is in results.json but not in the shape{" "}
            <code className="font-mono">scripts/trial_report.py</code> writes, so none of it is shown: {slot.reason}.
          </p>
          <RawC1 value={slot.raw} />
        </div>
      ) : c1 === null ? (
        <div className={cn(look.card, look.pad, "flex flex-col gap-2 border-dashed")}>
          <p className="ghost-swing-display text-[28px] leading-tight">Not measured yet</p>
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
        <div className="rounded-2xl border border-dashed px-4 py-3 text-xs leading-relaxed text-muted-foreground">
          <p className="font-semibold text-foreground">Left out of this page, because results.json doesn&apos;t have them in the shape it reads:</p>
          <ul className="mt-1 list-disc pl-5">
            {c1.warnings.map((w) => (
              <li key={w}>{w}</li>
            ))}
          </ul>
        </div>
      )}

      <footer className="flex flex-col gap-1">
        <p className="flex flex-wrap items-center gap-x-3 gap-y-1 text-xs text-muted-foreground">
          <span>Written by</span>
          {RULE_FILES.map((p) => (
            <ScriptLink key={p} path={p} linked={linked(p)} />
          ))}
        </p>
        {c1 && <RawC1 value={c1.entry.raw} />}
      </footer>
    </section>
  );
}

function RawC1({ value }: { value: unknown }) {
  return (
    <details className="text-xs">
      <summary className="inline-flex min-h-11 cursor-pointer items-center rounded-md text-muted-foreground select-none hover:text-foreground">
        Raw entry: <code className="ml-1 font-mono">c1</code>
      </summary>
      <pre className="mt-1 max-h-96 overflow-auto rounded-xl border bg-(--media) p-3 font-mono text-[11px] leading-relaxed whitespace-pre-wrap break-all">
        {JSON.stringify(value, null, 1)}
      </pre>
    </details>
  );
}

function TheTest({ doc }: { doc: ClaimDoc | undefined }) {
  const test = bullet(doc, "The test");
  const main = bullet(doc, "Main result");
  if (!test && !main) return null;
  return (
    <div className="flex flex-col gap-2 text-sm leading-relaxed">
      {test && (
        <p>
          <span className="font-semibold">The test. </span>
          <Prose text={test.text} />
        </p>
      )}
      {main && (
        <div>
          <p>
            <span className="font-semibold">Main result. </span>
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
    </div>
  );
}

// ---- before the trials ------------------------------------------------------------------------------

function BarCard({ title, note, bar, path }: { title: string; note: string; bar: TargetBar; path: string }) {
  return (
    <div className="flex flex-col gap-2 rounded-2xl border bg-(--media) p-4">
      <div className="flex flex-wrap items-baseline justify-between gap-x-3 gap-y-1">
        <p className="ghost-swing-title text-[15px]">{title}</p>
        <p className="text-xs text-muted-foreground">{note}</p>
      </div>
      <p className="ghost-swing-display text-[34px] leading-none tracking-[-0.5px]">
        {bar.bar === null ? "no bar" : bar.bar}
        <span className="ml-2 text-base font-semibold text-muted-foreground">of {bar.of} fault trials</span>
      </p>
      <p className="text-sm leading-relaxed text-muted-foreground">
        Chance alone gets each one right {chanceWords(bar.chance)}
        {bar.p_value_at_bar !== null && bar.bar !== null && (
          <>
            , and reaches {bar.bar} of {bar.of} only {percent(bar.p_value_at_bar)} of the time (p ={" "}
            <span className={look.value}>{written(bar.p_value_at_bar)}</span>)
          </>
        )}
        .
      </p>
      <PathTag path={`${path}.bar, .of, .chance, .p_value_at_bar`} />
    </div>
  );
}

function NotMeasured({ c1, doc }: { c1: C1; doc: ClaimDoc | undefined }) {
  const day = dayIn(bullet(doc, "The test")?.text);
  const t = c1.target;
  return (
    <div className="flex flex-col gap-4">
      <div className={cn(look.card, look.pad, "grid gap-6 lg:grid-cols-[minmax(0,1fr)_minmax(0,1.1fr)]")}>
        <div className="flex flex-col gap-5">
          <div className="flex flex-col gap-2">
            <p className={cn(look.label, "text-muted-foreground")}>Result</p>
            <p className="ghost-swing-display text-[36px] leading-none tracking-[-1px] sm:text-[48px]">Not measured yet</p>
            {c1.entry.why && <p className="text-sm leading-relaxed text-muted-foreground first-letter:uppercase">{c1.entry.why}.</p>}
            <PathTag path="c1.result, c1.why" />
          </div>
          <dl className="grid grid-cols-1 gap-4 min-[420px]:grid-cols-3">
            <div className="flex flex-col gap-1">
              <dt className="text-xs text-muted-foreground">Blind trials on court</dt>
              <dd className="text-lg font-semibold">{day ?? "See CLAIMS.md"}</dd>
              <dd className="text-[11px] text-muted-foreground">from CLAIMS.md (C1)</dd>
            </div>
            <div className="flex flex-col gap-1">
              <dt className="text-xs text-muted-foreground">Trials planned</dt>
              <dd className={cn(look.value, "text-lg font-semibold")}>{c1.trials_planned}</dd>
              <dd><PathTag path="c1.trials_planned" /></dd>
            </div>
            <div className="flex flex-col gap-1">
              <dt className="text-xs text-muted-foreground">Trials played</dt>
              <dd className={cn(look.value, "text-lg font-semibold")}>{c1.trials_played}</dd>
              <dd><PathTag path="c1.trials_played" /></dd>
            </div>
          </dl>
          <TheTest doc={doc} />
        </div>

        <div className="flex flex-col gap-3">
          <p className={cn(look.label, "text-muted-foreground")}>The bars, fixed before any trial</p>
          {t ? (
            <>
              <BarCard title="Named the injected fault" note="the main result" bar={t.named_fault} path="c1.target.named_fault" />
              <BarCard title="Miss shrank" note="reported beside it, never instead" bar={t.miss_shrank} path="c1.target.miss_shrank" />
              <div className="flex flex-col gap-1 text-sm leading-relaxed">
                <p className="font-semibold">Why they were fixed first</p>
                <p className="text-muted-foreground">
                  A bar picked after the trials could be set just under whatever score came out. These were written down
                  first ({typeof c1.entry.raw.rules === "string" ? c1.entry.raw.rules : "docs/showcase/CLAIMS.md"}), so a miss
                  has to be reported as a miss.
                  {t.rule && <> The rule: {t.rule}.</>}
                </p>
                <PathTag path="c1.rules, c1.target.rule" />
              </div>
            </>
          ) : (
            <p className="text-sm text-muted-foreground">c1 has no targets yet (c1.target).</p>
          )}
        </div>
      </div>
      {t && <FewerTrials target={t} />}
    </div>
  );
}

function FewerTrials({ target }: { target: NonNullable<C1["target"]> }) {
  const named = new Map(target.bars_named_fault);
  const shrank = new Map(target.bars_miss_shrank);
  const ns = [...new Set([...named.keys(), ...shrank.keys()])].filter((n) => named.get(n) != null || shrank.get(n) != null).sort((a, b) => a - b);
  if (ns.length === 0) return null;
  return (
    <details className={cn(look.card, "group")}>
      <summary className="flex min-h-12 cursor-pointer list-none items-center gap-2 rounded-[20px] px-4 py-3 text-sm select-none hover:bg-(--media) sm:px-6 [&::-webkit-details-marker]:hidden">
        <span aria-hidden className="text-muted-foreground group-open:rotate-90 motion-safe:transition-transform">›</span>
        If fewer trials are played: the bar for each number of fault trials
      </summary>
      <div className="px-4 pb-4 sm:px-6">
        <div role="region" aria-label="Bars by fault trials played" tabIndex={0} className="overflow-x-auto rounded-xl border">
          <table className="w-full min-w-[560px] text-sm tabular-nums">
            <caption className="sr-only">The fewest right answers chance reaches less than 5% of the time, for each number of fault trials played</caption>
            <thead>
              <tr className="border-b text-left text-xs text-muted-foreground">
                <th scope="row" className="sticky left-0 bg-(--panel) px-3 py-2 font-medium">Fault trials played</th>
                {ns.map((n) => (
                  <th key={n} scope="col" className="px-2 py-2 text-center font-medium">{n}</th>
                ))}
              </tr>
            </thead>
            <tbody>
              {[
                ["Named the fault", named],
                ["Miss shrank", shrank],
              ].map(([name, map]) => (
                <tr key={name as string} className="border-b last:border-b-0">
                  <th scope="row" className="sticky left-0 bg-(--panel) px-3 py-2 text-left font-medium whitespace-nowrap">{name as string}</th>
                  {ns.map((n) => (
                    <td key={n} className="px-2 py-2 text-center">{(map as Map<number, number | null>).get(n) ?? "–"}</td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <p className="mt-2 text-xs text-muted-foreground">
          “–”: no count is rare enough for that many trials.
        </p>
        <PathTag path="c1.target.bars_by_fault_trials_played" className="mt-1" />
      </div>
    </details>
  );
}

// ---- after the trials -------------------------------------------------------------------------------

/** 0 to 100% with chance, the bar, the result and its Wilson interval. Positions only; every label is the file's. */
function IntervalStrip({ count }: { count: Count }) {
  const pos = (share: number) => `${Math.min(100, Math.max(0, share * 100))}%`;
  const at = count.of > 0 ? count.right / count.of : 0;
  const bar = count.bar !== null && count.of > 0 ? count.bar / count.of : null;
  return (
    <div className="flex flex-col gap-2" aria-hidden>
      <div className="relative mx-2 mt-7 mb-9 h-2 rounded-full bg-(--media)">
        {[0, 0.25, 0.5, 0.75, 1].map((t) => (
          <span key={t} className="absolute top-3 -translate-x-1/2 text-[10px] text-muted-foreground tabular-nums" style={{ left: pos(t) }}>
            {Math.round(t * 100)}%
          </span>
        ))}
        {count.wilson_95 && (
          <span
            className="absolute top-1/2 h-2 -translate-y-1/2 rounded-full bg-foreground/35"
            style={{ left: pos(count.wilson_95[0]), width: `${(count.wilson_95[1] - count.wilson_95[0]) * 100}%` }}
          />
        )}
        <span className="absolute -top-2 h-6 w-px bg-muted-foreground" style={{ left: pos(count.chance) }} />
        <span className="absolute -top-7 -translate-x-1/2 text-[11px] whitespace-nowrap text-muted-foreground" style={{ left: pos(count.chance) }}>
          chance
        </span>
        {bar !== null && (
          <>
            <span className="absolute -top-2 h-6 w-0.5 bg-primary" style={{ left: pos(bar) }} />
            <span className="absolute top-7 -translate-x-1/2 text-[11px] whitespace-nowrap text-primary" style={{ left: pos(bar) }}>
              bar {count.bar}
            </span>
          </>
        )}
        <span className="absolute top-1/2 size-4 -translate-x-1/2 -translate-y-1/2 rounded-full border-2 border-(--panel) bg-foreground" style={{ left: pos(at) }} />
      </div>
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

function CountTile({ title, note, count, path, extra }: { title: string; note: string; count: Count | null; path: string; extra?: ReactNode }) {
  return (
    <div className={cn(look.card, "flex min-w-0 flex-col gap-2 p-4")}>
      <div className="flex flex-wrap items-start justify-between gap-2">
        <p className="ghost-swing-title text-[15px] leading-snug">{title}</p>
        {count?.met !== null && count?.met !== undefined && <StatusChip status={count.met ? "met" : "missed"} />}
      </div>
      {count ? (
        <>
          <p className="ghost-swing-display text-[30px] leading-none">
            {count.right}
            <span className="ml-1.5 text-sm font-semibold text-muted-foreground">of {count.of}</span>
          </p>
          <p className="text-xs leading-relaxed text-muted-foreground">{countLine(count)}</p>
        </>
      ) : (
        <p className="text-sm text-muted-foreground">Not in results.json yet.</p>
      )}
      {extra}
      <p className="text-xs leading-relaxed text-muted-foreground">{note}</p>
      <PathTag path={path} className="mt-auto" />
    </div>
  );
}

function Cm({ value, label }: { value: number; label: "MEASURED" | "PREDICTED" | "MOCK" }) {
  const colour = label === "MEASURED" ? YOU_COLOUR : label === "PREDICTED" ? GHOST_COLOUR : undefined;
  return (
    <span className="inline-flex items-center gap-1.5">
      <span className={cn(look.value, "font-semibold", !colour && "text-muted-foreground")} style={colour ? { color: colour } : undefined}>
        {signed(value)} cm
      </span>
      <LabelTag label={label} />
    </span>
  );
}

function ErrorTile({ error, mock }: { error: C1Error | null; mock: boolean }) {
  return (
    <div className={cn(look.card, "flex min-w-0 flex-col gap-2 p-4")}>
      <div className="flex flex-wrap items-start justify-between gap-2">
        <p className="ghost-swing-title text-[15px] leading-snug">Prediction error</p>
        {error && <Chip className={error.claimed ? "border-primary/60 text-primary" : "text-muted-foreground"}>{error.claimed ? "Claimed" : "Not claimed"}</Chip>}
      </div>
      {error && error.agent_mae_paired !== null ? (
        <>
          <p className="flex flex-wrap items-baseline gap-x-2 text-sm">
            <span className={cn(look.value, "ghost-swing-display text-[30px] leading-none")} style={mock ? undefined : { color: GHOST_COLOUR }}>
              {error.agent_mae_paired} cm
            </span>
            <LabelTag label={mock ? "MOCK" : "PREDICTED"} />
          </p>
          <p className="text-xs leading-relaxed text-muted-foreground">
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
      <p className="text-xs leading-relaxed text-muted-foreground">Claimed only when it beats the naive guess, which was written down before each retest.</p>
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
    <div className="flex flex-col gap-4">
      {nf && (
        <div className={cn(look.card, look.pad, "grid items-center gap-6 lg:grid-cols-[minmax(0,1fr)_minmax(0,1fr)]")}>
          <div className="flex flex-col gap-3">
            <p className={cn(look.label, "text-muted-foreground")}>Named the injected fault · the main result</p>
            <p className="ghost-swing-display flex flex-wrap items-baseline gap-x-3 leading-none">
              <span className="text-[64px] tracking-[-2px] sm:text-[80px]">{nf.right}</span>
              <span className="text-xl text-muted-foreground sm:text-2xl">of {nf.of} fault trials</span>
              {mock && <LabelTag label="MOCK" />}
            </p>
            <p className="text-[15px] leading-relaxed text-pretty first-letter:uppercase">{stripMock(c1.entry.result ?? "")}</p>
            <PathTag path="c1.named_fault.right, .of · c1.result" />
          </div>
          <div className="flex flex-col gap-2">
            <IntervalStrip count={nf} />
            <p className="text-sm leading-relaxed text-muted-foreground">{countLine(nf)}</p>
            <p className="text-xs leading-relaxed text-muted-foreground">The dot is the result and the grey band its Wilson 95% interval.</p>
            <p className="text-xs leading-relaxed text-muted-foreground">
              A decline or no answer on a fault trial counts as a miss
              {nf.declines !== null && <> ({nf.declines} declined</>}
              {nf.no_answer !== null && <>, {nf.no_answer} with no answer</>}
              {nf.declines !== null && <>)</>}. {c1.trials_played} of {c1.trials_planned} trials played.
            </p>
            {nf.by_condition.length > 0 && (
              <dl className="grid grid-cols-2 gap-2 min-[480px]:grid-cols-4">
                {nf.by_condition.map(([c, v]) => (
                  <div key={c} className="rounded-xl border bg-(--media) px-3 py-2">
                    <dt className="text-[11px] text-muted-foreground">{CONDITION_WORDS[c as keyof typeof CONDITION_WORDS] ?? c}</dt>
                    <dd className={cn(look.value, "text-sm font-semibold")}>{v.right} of {v.of}</dd>
                  </div>
                ))}
              </dl>
            )}
            <PathTag path="c1.named_fault.chance, .bar, .p_value, .wilson_95, .declines, .no_answer, .by_condition · c1.trials_played" />
          </div>
        </div>
      )}

      <div className="grid gap-4 sm:grid-cols-2 xl:grid-cols-4">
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
        <div className={cn(look.card, "flex min-w-0 flex-col gap-2 p-4")}>
          <p className="ghost-swing-title text-[15px] leading-snug">Play normally</p>
          {c1.play_normally ? (
            <>
              <p className="ghost-swing-display text-[30px] leading-none">
                {c1.play_normally.declined}
                <span className="ml-1.5 text-sm font-semibold text-muted-foreground">of {c1.play_normally.of} declined</span>
              </p>
              <p className="text-xs leading-relaxed text-muted-foreground">
                {c1.play_normally.false_alarms.length === 0 ? (
                  "No false alarms."
                ) : (
                  <>
                    False alarm{c1.play_normally.false_alarms.length > 1 ? "s" : ""}:{" "}
                    {c1.play_normally.false_alarms.map((f, i) => (
                      <span key={`${f}-${i}`}>
                        {i > 0 && ", "}
                        <code className="font-mono">{f}</code>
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

      <div className={cn(look.card, look.pad, "flex flex-col gap-3")}>
        <div className="flex flex-col gap-1">
          <h3 className={look.title}>Predicted against measured, trial by trial</h3>
          <p className="text-sm leading-relaxed text-muted-foreground">
            Each dot is one trial with a logged prediction and a retest. A dot on the diagonal means the retest measured exactly what was predicted.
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
          <p className="rounded-2xl border border-dashed px-4 py-6 text-center text-sm text-muted-foreground">No trial has both a prediction and a measured retest yet.</p>
        )}
      </div>

      <div className={cn(look.card, "flex flex-col gap-3 py-4 sm:py-6")}>
        <div className="flex flex-col gap-1 px-4 sm:px-6">
          <h3 className={look.title}>Every trial played</h3>
          <p className="text-sm leading-relaxed text-muted-foreground">
            The secret instruction is shown only now that the trials are scored. A trial gets one answer: its first prediction or decline in the hash-chained log.
          </p>
        </div>
        <div role="region" aria-label="Every trial played" tabIndex={0} className="mx-4 overflow-x-auto rounded-xl border sm:mx-6">
          <table className="w-full min-w-[980px] text-left text-sm">
            <caption className="sr-only">One row per trial played, from c1.trials in results.json</caption>
            <thead className="border-b text-xs text-muted-foreground">
              <tr className="align-bottom">
                <th scope="col" className="sticky left-0 z-10 bg-(--panel) px-3 py-2.5 font-medium">Trial</th>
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
                    <th scope="row" className="sticky left-0 z-10 bg-(--panel) px-3 py-3 font-semibold tabular-nums">{t.trial}</th>
                    <td className="px-3 py-3 whitespace-nowrap">{CONDITION_WORDS[t.condition]}</td>
                    <td className="px-3 py-3">
                      {t.answer === "fix" ? (
                        <code className="font-mono text-[13px]">{t.fix ?? "fix"}</code>
                      ) : (
                        <span className="text-muted-foreground">{t.answer === "decline" ? "Declined" : t.answer === "no answer" ? "No answer" : "Not played"}</span>
                      )}
                    </td>
                    <td className="px-3 py-3">
                      <span className={cn("inline-flex items-center gap-1 whitespace-nowrap", v.ok === true ? "text-primary" : v.ok === false ? "text-destructive" : "text-muted-foreground")}>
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
                          <span>{t.compliant ? "Yes" : "No"}</span>
                          <span className="text-xs text-muted-foreground">made {t.change_made_share} of the asked change</span>
                        </div>
                      )}
                    </td>
                    <td className="px-3 py-3">
                      {t.decision_hash ? (
                        <div className="flex flex-col gap-0.5">
                          <code className="font-mono text-[12px]" title={t.decision_hash}>{shortHash(t.decision_hash)}…</code>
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
        <p className="px-4 text-xs leading-relaxed text-muted-foreground sm:px-6">
          + means the miss got smaller. Predicted numbers were logged before the retest; measured ones come from the retest&apos;s 5 balls.
        </p>
      </div>

      <div className="grid gap-4 md:grid-cols-3">
        <div className={cn(look.card, "flex min-w-0 flex-col gap-2 p-4")}>
          <p className="ghost-swing-title text-[15px]">The prediction log&apos;s chain</p>
          {c1.chain ? (
            <>
              <p className="inline-flex items-center gap-1.5 text-sm">
                {c1.chain.verified ? <Check aria-hidden className="size-4 text-primary" /> : <X aria-hidden className="size-4 text-destructive" />}
                {c1.chain.verified ? "Every hash and link checked out" : "The chain did not check out"}
                {c1.chain.lines !== null && <> over {c1.chain.lines} lines</>}
              </p>
              {c1.chain.last_hash && (
                <p className="text-xs text-muted-foreground">
                  Last hash <code className="font-mono break-all">{c1.chain.last_hash}</code>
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
        <Figure
          className={cn(look.card, "p-4")}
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
        <Figure
          className={cn(look.card, "p-4")}
          label="Ball speed"
          value={c1.speed ? (c1.speed.scored ? "Scored" : "Not scored") : "–"}
          detail={c1.speed?.why ?? undefined}
          path="c1.speed"
        />
      </div>
      {(c1.session || c1.played_from) && (
        <p className="text-xs leading-relaxed text-muted-foreground">
          {c1.session && <>Session <code className="font-mono">{c1.session}</code>. </>}
          {c1.played_from && <>Trials counted as played from the {c1.played_from}. </>}
          <span className="font-mono">c1.session, c1.played_from</span>
        </p>
      )}
    </div>
  );
}

function Th({ label, k }: { label: string; k: string }) {
  return (
    <th scope="col" className="px-3 py-2.5 font-medium">
      <span className="block text-foreground">{label}</span>
      <code className="block font-mono text-[10px] font-normal">{k}</code>
    </th>
  );
}
