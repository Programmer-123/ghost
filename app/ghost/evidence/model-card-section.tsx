// "Claude's own analysis": the model card session (services/coach/model_card.py, showcase add-on 2, claims C4
// and C5), read from results.json's "model_card". Claude answered four questions about the hits by running its
// own code, then wrote the card from those results only. The page shows each answer in Claude's words with a
// script-hash tag after every number, what Claude says the model cannot predict, and every run with the
// numbers it returned. Nothing here computes a number. Data shape: model-card.ts. Server component; no state.

import type { ReactNode } from "react";
import { HonestyTag, Rows, Tag } from "@/components/ghost/blocks";
import { cn } from "@/lib/utils";
import { look } from "../look";
import { Chip, Disclosure, Figure, GroupLabel, Note, NotYet, PathTag, Prose, Raw, ScriptLink, SectionHead, StatusChip, WrittenBy } from "./bits";
import { when } from "./claim-card";
import {
  cardBlocks,
  MODEL_CARD_DOC,
  MODEL_CARD_KEY,
  MODEL_CARD_SCRIPT,
  parseModelCard,
  shortKey,
  splitRunNumbers,
  type Answer,
  type Block,
  type Inline,
  type ModelCard,
  type Run,
  type RunNumber,
} from "./model-card";
import { shown, stripMock, type Entry, type Slot } from "./results";

type Linked = (p: string) => boolean;

/** The questions in plain words, for before the card exists. The card's own entry carries them as asked. */
const QUESTIONS_IN_SHORT = [
  ["a", "Which of ball speed, wall height and wall side the swing predicts better than guessing the average."],
  ["b", "Camera only, watch only, or both."],
  ["c", "Whether the forearm's roll rate at contact predicts the wall-height miss within a block."],
  ["d", "Which blocks to repeat to shrink the widest range."],
] as const;

/** The first data session's folder name in docs/showcase/SHOWCASE.md, for the command to run. */
const EXAMPLE_SESSION = "2026-12-05-data1";

export function ModelCardSection({ slot, mock, linked }: { slot: Slot<Entry> | undefined; mock: boolean; linked: Linked }) {
  const parsed = parseModelCard(slot);
  const card = parsed.state === "ok" ? parsed.value : null;
  const isMock = mock || Boolean(card?.mock);
  // A path is linked only when it is a file in this checkout (never a path from another computer).
  const inRepo: Linked = (p) => !p.startsWith("/") && linked(p);
  return (
    <section aria-labelledby="model-card-heading" className="flex flex-col gap-8 border-t border-(--line-strong) pt-6">
      <div className="flex flex-col gap-1">
        <SectionHead
          id="model-card-heading"
          eyebrow="Claims C4 and C5 · the model card"
          title="Claude's own analysis"
          tags={
            <>
              <StatusChip status={parsed.state === "invalid" ? "invalid" : (card?.entry.status ?? "not-measured")} />
              {card?.entry.label && card.entry.label !== "MOCK" && <Chip>{card.entry.label}</Chip>}
              {isMock && <HonestyTag label="MOCK" />}
            </>
          }
          checked={
            card ? (
              <>
                Claude answered four questions about the hits by writing and running its own code, then wrote a model card from those results
                only.
              </>
            ) : (
              <>
                In one session Claude answers four questions about the hits by writing and running its own code, then writes a model card from
                those results only.
              </>
            )
          }
        />
        <Disclosure summary="How every number is traced" className="mt-2 max-w-3xl border-b">
          <p className="text-pretty">
            {card ? (
              <>
                Every number below is followed by the start of the SHA-256 of the script that returned it, and the card was refused while any
                number matched no run.
              </>
            ) : (
              <>
                Every number in it is shown with the start of the SHA-256 of the script that returned it, and the card is refused while any
                number matches no run.
              </>
            )}
          </p>
        </Disclosure>
      </div>

      {parsed.state === "invalid" ? (
        <div role="alert" className="flex flex-col gap-2 border border-destructive/50 p-4 text-sm leading-relaxed">
          <p>
            <code className="font-mono">{MODEL_CARD_KEY}</code> is in results.json but not in the shape{" "}
            <code className="font-mono">{MODEL_CARD_SCRIPT}</code> writes, so none of it is shown: {parsed.reason}.
          </p>
          <Raw path={MODEL_CARD_KEY} value={parsed.raw} />
        </div>
      ) : card === null ? (
        <NotMeasured />
      ) : (
        <Written card={card} mock={isMock} linked={inRepo} />
      )}

      {card && card.warnings.length > 0 && (
        <Note tone="error" className="text-xs">
          <span className="font-medium text-foreground">Left out of this section, because results.json doesn&apos;t have them in the shape it reads:</span>
          {card.warnings.map((w) => (
            <span key={w} className="mt-1 block">
              – {w}
            </span>
          ))}
        </Note>
      )}

      <footer className="flex flex-col gap-2 border-t pt-3">
        <WrittenBy paths={[MODEL_CARD_SCRIPT]} linked={inRepo}>
          <span className={cn(look.label, "text-muted-foreground")}>The whole card</span>
          <ScriptLink path={card?.card ?? MODEL_CARD_DOC} linked={inRepo(card?.card ?? MODEL_CARD_DOC)} />
          {/* Linked like the other sources once the file is in the repo; until then a link would only find a 404. */}
          {!inRepo(card?.card ?? MODEL_CARD_DOC) && <span className="text-xs text-muted-foreground">not in the repo yet</span>}
        </WrittenBy>
        {card && <Raw path={MODEL_CARD_KEY} value={card.entry.raw} className="border-t-0" />}
      </footer>
    </section>
  );
}

// ---- before the card exists -------------------------------------------------------------------------

function Command({ children }: { children: string }) {
  return (
    <pre className="overflow-x-auto border px-3 py-2 font-mono text-[12.5px] leading-relaxed text-foreground">
      <code>{children}</code>
    </pre>
  );
}

function NotMeasured() {
  return (
    <div className="flex flex-col gap-8">
      <div className="grid gap-x-16 gap-y-10 lg:grid-cols-[minmax(0,5fr)_minmax(0,7fr)]">
        <div className="flex min-w-0 flex-col gap-3">
          <GroupLabel>Result</GroupLabel>
          <NotYet />
          <p className="max-w-[56ch] text-sm leading-relaxed text-pretty text-muted-foreground">
            No script has written <code className="font-mono text-(--soft)">{MODEL_CARD_KEY}</code> to results.json yet, so there is no answer to show.
          </p>
        </div>
        <div className="flex min-w-0 flex-col gap-3">
          <GroupLabel>The four questions it will answer</GroupLabel>
          <Rows as="ul">
            {QUESTIONS_IN_SHORT.map(([key, words]) => (
              <li key={key} className="grid grid-cols-[2.75rem_minmax(0,1fr)] items-baseline border-t py-3">
                {/* no ligatures: the display font draws "(c)" as a copyright sign */}
                <span className="font-mono text-[13px] text-foreground [font-variant-ligatures:none]">({key})</span>
                <span className="text-[15px] leading-snug text-pretty text-foreground">{words}</span>
              </li>
            ))}
          </Rows>
          <p className="text-sm text-muted-foreground">Then a section on what the model cannot predict. A card without one is refused.</p>
        </div>
      </div>
      <Disclosure summary="To write it, on the Mac" className="border-b">
        <p className="max-w-[68ch] text-pretty">
          Once the hit tables are measured and frozen, with the Python environment active and{" "}
          <code className="font-mono text-foreground">ANTHROPIC_API_KEY</code> in <code className="font-mono text-foreground">.env.local</code>:
        </p>
        <div className="flex max-w-2xl flex-col gap-2">
          <Command>cd services</Command>
          <Command>{`python -m coach.model_card --session ${EXAMPLE_SESSION}`}</Command>
        </div>
        <p className="max-w-[68ch] text-pretty">
          After <code className="font-mono whitespace-nowrap text-foreground">--session</code> goes the folder name of one of the player&apos;s data
          sessions under <code className="font-mono text-foreground">data/processed/sessions/</code>;{" "}
          <code className="font-mono whitespace-nowrap text-foreground">{EXAMPLE_SESSION}</code> is the plan&apos;s first. Left out, the newest session
          is used, and a blind trial session is refused.
        </p>
        <p className="max-w-[68ch] text-pretty">
          That writes <code className="font-mono text-foreground">{MODEL_CARD_DOC}</code> and the <code className="font-mono text-foreground">{MODEL_CARD_KEY}</code> entry in
          results.json. With <code className="font-mono whitespace-nowrap text-foreground">--mock</code> it runs on made-up hits and never writes
          results.json.
        </p>
      </Disclosure>
    </div>
  );
}

// ---- Claude's markdown ----------------------------------------------------------------------------------

const RUN_CHIP = "border border-(--line-strong) px-1 py-px font-mono text-[10.5px] leading-4 whitespace-nowrap text-muted-foreground";

/** The hash tags after a number: each links to its run below when the run is in the entry. */
function RunChips({ hashes, known, stacked }: { hashes: string[]; known: Set<string>; stacked?: boolean }) {
  return (
    <span className={stacked ? "mt-1 flex flex-col items-start gap-0.5" : "inline-flex flex-wrap items-baseline gap-1 align-baseline"}>
      {hashes.map((h) =>
        known.has(h) ? (
          <a key={h} href={`#run-${h}`} className={cn(RUN_CHIP, "transition-colors hover:border-foreground hover:text-foreground")}>
            <span className="sr-only">run </span>
            {h}
          </a>
        ) : (
          <code key={h} className={cn(RUN_CHIP, "border-dashed")}>
            <span className="sr-only">run, not in this entry: </span>
            {h}
          </code>
        ),
      )}
    </span>
  );
}

function Tokens({ tokens, known, stacked }: { tokens: Inline[]; known: Set<string>; stacked?: boolean }): ReactNode {
  return tokens.map((t, i) => {
    switch (t.kind) {
      case "text":
        return t.text;
      case "strong":
        return (
          <strong key={i} className="font-medium text-foreground">
            <Tokens tokens={t.children} known={known} stacked={stacked} />
          </strong>
        );
      case "em":
        return (
          <em key={i}>
            <Tokens tokens={t.children} known={known} stacked={stacked} />
          </em>
        );
      case "code":
        return (
          <code key={i} className="font-mono text-[0.88em] text-foreground">
            {t.text}
          </code>
        );
      case "runs":
        return <RunChips key={i} hashes={t.hashes} known={known} stacked={stacked} />;
    }
  });
}

/** One section of the card, drawn from its blocks. `name` labels its tables for screen readers. */
function CardText({ text, known, name, className }: { text: string; known: Set<string>; name: string; className?: string }) {
  return <Blocks blocks={cardBlocks(text)} known={known} name={name} className={className} />;
}

function Blocks({ blocks, known, name, className }: { blocks: Block[]; known: Set<string>; name: string; className?: string }) {
  return (
    <div className={cn("flex min-w-0 flex-col gap-3 text-[15px] leading-relaxed text-(--soft)", className)}>
      {blocks.map((b, i) => {
        switch (b.kind) {
          case "p":
            return (
              <p key={i} className="text-pretty">
                <Tokens tokens={b.inline} known={known} />
              </p>
            );
          case "heading":
            return (
              <h4 key={i} className="ghost-swing-title mt-1 text-[15px] leading-snug text-foreground">
                <Tokens tokens={b.inline} known={known} />
              </h4>
            );
          case "list": {
            const List = b.ordered ? "ol" : "ul";
            return (
              <List key={i} className={cn("flex flex-col gap-1.5 pl-5 marker:text-muted-foreground", b.ordered ? "list-decimal" : "list-[square]")}>
                {b.items.map((it, j) => (
                  <li key={j} className={cn("text-pretty", it.depth > 0 && "ml-5")}>
                    <Tokens tokens={it.inline} known={known} />
                  </li>
                ))}
              </List>
            );
          }
          case "table":
            return (
              <div key={i} role="region" aria-label={`Table in ${name}`} tabIndex={0} className="relative overflow-x-auto border-y">
                <table className="w-full text-left text-sm">
                  <thead className="border-b text-xs text-muted-foreground">
                    <tr className="align-bottom">
                      {b.head.map((cell, j) => (
                        <th key={j} scope="col" className="min-w-[7.5rem] px-3 py-2.5 font-normal">
                          <Tokens tokens={cell} known={known} stacked />
                        </th>
                      ))}
                    </tr>
                  </thead>
                  <tbody>
                    {b.rows.map((row, r) => (
                      <tr key={r} className="border-b align-top last:border-b-0">
                        {row.map((cell, j) => (
                          <td key={j} className={cn("min-w-[7.5rem] px-3 py-2.5", j === 0 ? "text-foreground" : "font-mono text-[13px] text-foreground tabular-nums")}>
                            <Tokens tokens={cell} known={known} stacked />
                          </td>
                        ))}
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            );
          case "quote":
            return (
              <blockquote key={i} className="border-l pl-3 text-muted-foreground">
                <Blocks blocks={b.blocks} known={known} name={name} />
              </blockquote>
            );
          case "code":
            return (
              <pre key={i} className="overflow-x-auto border p-3 font-mono text-xs leading-relaxed text-foreground">
                {b.text}
              </pre>
            );
        }
      })}
    </div>
  );
}

// ---- the written card -----------------------------------------------------------------------------------

function Written({ card, mock, linked }: { card: ModelCard; mock: boolean; linked: Linked }) {
  const known = new Set(card.runs.map((r) => r.sha12));
  const check = card.numberCheck;
  const label = mock ? "MOCK" : (card.entry.label ?? "MEASURED");
  return (
    <div className="flex flex-col gap-10">
      {mock && (
        <Note tone="mock">
          <span className="font-mono text-[0.92em] tracking-[0.08em] text-foreground">MOCK.</span> This card was written from made-up hits, for building
          the tools. None of its numbers is a measurement.
        </Note>
      )}

      <div className="grid gap-x-16 gap-y-8 lg:grid-cols-[minmax(0,5fr)_minmax(0,7fr)]">
        <div className="flex min-w-0 flex-col gap-4">
          <div className="flex flex-col gap-1.5">
            <GroupLabel>Result</GroupLabel>
            <p className="text-[19px] leading-snug text-pretty text-foreground first-letter:uppercase sm:text-[22px]">{stripMock(card.entry.result ?? "")}</p>
            <PathTag path={`${MODEL_CARD_KEY}.result`} />
          </div>
          <div className="flex flex-col gap-1.5 border-t pt-4 text-sm leading-relaxed">
            <p className="flex flex-wrap items-baseline gap-x-2.5 gap-y-1">
              <span className="text-muted-foreground">The hits:</span>
              <HonestyTag label={label} />
              {card.player && <code className="font-mono text-[13px] text-foreground">{card.player}</code>}
              {card.sessions.length > 0 && (
                <span>
                  <span className="text-muted-foreground">from </span>
                  {card.sessions.map((s, i) => (
                    <span key={s}>
                      {i > 0 && ", "}
                      <code className="font-mono text-[13px] text-foreground">{s}</code>
                    </span>
                  ))}
                </span>
              )}
            </p>
            {card.heldOutSessions.length > 0 && (
              <p className="text-muted-foreground">
                Kept out of every run unless a run says otherwise, as the held-out day:{" "}
                {card.heldOutSessions.map((s, i) => (
                  <span key={s}>
                    {i > 0 && ", "}
                    <code className="font-mono text-[13px] text-foreground">{s}</code>
                  </span>
                ))}
                .
              </p>
            )}
            {check?.rule && (
              <p className="text-xs leading-relaxed text-muted-foreground">
                The check
                {check.checker && (
                  <>
                    , in <ScriptLink path={check.checker} linked={linked(check.checker)} />
                  </>
                )}
                : <Prose text={check.rule} />.
              </p>
            )}
            <PathTag path={`${MODEL_CARD_KEY}.label, .player, .sessions, .held_out_sessions, .number_check.rule`} />
          </div>
        </div>
        <Rows>
          <Figure
            label="Number check"
            value={check ? <span className="inline-block first-letter:uppercase">{check.verdict}</span> : "–"}
            detail={
              check ? (
                <>
                  {check.numbers} numbers in the card
                  {check.withRunHash !== null && <>, {check.withRunHash} of them returned by a run</>}.
                  {check.withoutRunHash.length > 0 && <> With no run behind them: {check.withoutRunHash.join(", ")}.</>}
                </>
              ) : (
                "Not in results.json."
              )
            }
            path={`${MODEL_CARD_KEY}.number_check.verdict, .numbers, .with_run_hash`}
          />
          <Figure
            label="Drafts the checker sent back first"
            value={check?.draftsSentBack ?? "–"}
            detail={
              check?.numbersSentBack != null ? (
                <>{check.numbersSentBack} numbers refused in those drafts, each one matching no run. They are not kept.</>
              ) : undefined
            }
            path={`${MODEL_CARD_KEY}.number_check.drafts_sent_back, .numbers_sent_back`}
          />
          <Figure
            label="Scripts Claude ran"
            value={card.runsMade ?? "–"}
            detail={
              card.questionsAnswered !== null && card.questionsAsked !== null ? (
                <>
                  {card.questionsAnswered} of {card.questionsAsked} questions have a section of their own in the card.
                </>
              ) : undefined
            }
            path={`${MODEL_CARD_KEY}.runs_made, .questions_answered, .questions_asked`}
          />
          <Figure
            label="Written"
            value={when(card.writtenAt) ?? "–"}
            detail={
              <>
                London time{card.model && <>, by <code className="font-mono">{card.model}</code></>}
                {card.effort && <>, effort {card.effort}</>}.
              </>
            }
            path={`${MODEL_CARD_KEY}.written_at, .model, .effort`}
          />
        </Rows>
      </div>

      <CannotPredict card={card} known={known} />

      <div className="flex flex-col">
        {card.answers.map((a, i) => (
          <AnswerCard key={a.question} answer={a} index={i} known={known} card={card.card ?? MODEL_CARD_DOC} />
        ))}
      </div>

      {card.otherSections.length > 0 && (
        <div className="flex flex-col gap-4">
          <div className="flex flex-col gap-1.5">
            <h3 className="ghost-swing-display text-[24px] leading-tight sm:text-[28px]">The rest of the card</h3>
            <p className="max-w-[72ch] text-sm leading-relaxed text-pretty text-muted-foreground">
              What Claude wrote outside the four answers and the limits, so that nothing in the card is left off this page.
            </p>
          </div>
          {card.otherSections.map((p, i) => (
            <div key={i} className="flex flex-col gap-2 border-t pt-4">
              {p.heading && <h4 className="ghost-swing-title text-[15px] leading-snug text-foreground">{p.heading}</h4>}
              <CardText text={p.text} known={known} name={p.heading ?? "the card's opening"} className="text-sm" />
              <PathTag path={`${MODEL_CARD_KEY}.other_sections[${i}]`} />
            </div>
          ))}
        </div>
      )}

      <div className="flex flex-col gap-4">
        <div className="flex flex-col gap-1.5">
          <h3 id="model-card-runs" className="ghost-swing-display text-[24px] leading-tight sm:text-[28px]">
            The runs behind every number
          </h3>
          <p className="max-w-[72ch] text-sm leading-relaxed text-pretty text-muted-foreground">
            Each run is one script Claude wrote, named by the start of the SHA-256 of its code and saved with its result. A hash after a
            number above jumps to its run here. When more than one run returned a number of the same size and unit, the number
            carries each of their hashes.
          </p>
        </div>
        {card.runs.length > 0 ? (
          <ol className="grid border-t border-l lg:grid-cols-2">
            {card.runs.map((r, i) => (
              <RunRow key={`${r.sha12}-${i}`} run={r} index={i} anchor={card.runs.findIndex((x) => x.sha12 === r.sha12) === i} linked={linked} />
            ))}
          </ol>
        ) : (
          <p className="border border-dashed px-4 py-6 text-center text-sm text-muted-foreground">The runs are not in results.json.</p>
        )}
        <PathTag path={`${MODEL_CARD_KEY}.runs`} />
      </div>
    </div>
  );
}

function CannotPredict({ card, known }: { card: ModelCard; known: Set<string> }) {
  const cannot = card.cannotPredict;
  const ownHeading = cannot?.heading && cannot.heading.trim().toLowerCase() !== "what it cannot predict" ? cannot.heading : null;
  return (
    <article
      aria-labelledby="cannot-predict-heading"
      className="grid gap-x-16 gap-y-5 border border-(--line-strong) p-5 sm:p-8 lg:grid-cols-[minmax(0,5fr)_minmax(0,7fr)]"
    >
      <div className="flex flex-col gap-3">
        <p className={cn(look.label, "text-foreground")}>The limits, in Claude&apos;s words</p>
        <h3 id="cannot-predict-heading" className="ghost-swing-display text-[32px] leading-[1.04] text-balance sm:text-[44px]">
          What it cannot predict
        </h3>
        <p className="text-sm leading-relaxed text-pretty text-muted-foreground">
          A card that leaves this out is refused. A null result is reported as a result, not left off.
        </p>
      </div>
      <div className="flex min-w-0 flex-col gap-3">
        {cannot ? (
          <>
            {ownHeading && <p className="ghost-swing-title text-[15px] leading-snug text-foreground">{ownHeading}</p>}
            <CardText text={cannot.text} known={known} name="What it cannot predict" className="text-base text-foreground" />
            {cannot.foundBy === "text" && (
              <p className="text-xs leading-relaxed text-muted-foreground">
                No heading in the card says “cannot predict”, so this is the section that says it.
              </p>
            )}
            <PathTag path={`${MODEL_CARD_KEY}.cannot_predict.text, .numbers`} />
          </>
        ) : (
          <p className="border border-dashed px-4 py-3 text-sm leading-relaxed text-muted-foreground">
            The card says what it cannot predict (it is refused otherwise), but not in a section of its own, so it can&apos;t be picked out
            here. Read it in the answers below or in the whole card.
          </p>
        )}
      </div>
    </article>
  );
}

function AnswerCard({ answer, index, known, card }: { answer: Answer; index: number; known: Set<string>; card: string }) {
  const id = `model-card-answer-${answer.question}`;
  const path = `${MODEL_CARD_KEY}.answers[${index}]`;
  return (
    <article aria-labelledby={id} className="grid gap-x-16 gap-y-4 border-t py-8 last:border-b lg:grid-cols-[minmax(0,5fr)_minmax(0,7fr)]">
      <div className="flex flex-col gap-2">
        <p className="flex items-baseline gap-3">
          {/* no ligatures: the display font draws "(c)" as a copyright sign */}
          <span className="ghost-display text-[40px] leading-none [font-variant-ligatures:none]">({answer.question})</span>
          <span className={cn(look.label, "text-muted-foreground")}>The question, as asked</span>
        </p>
        <p className="text-sm leading-relaxed text-pretty text-muted-foreground">{answer.asked}</p>
        <PathTag path={`${path}.asked`} />
        {answer.runs.length > 0 && (
          <p className="flex flex-wrap items-center gap-x-2 gap-y-1 text-xs text-muted-foreground">
            <span>Runs for this question:</span>
            <RunChips hashes={answer.runs} known={known} />
          </p>
        )}
      </div>
      <div className="flex min-w-0 flex-col gap-3">
        <p className={cn(look.label, "text-muted-foreground")}>Claude&apos;s answer</p>
        {answer.text !== null ? (
          <>
            <h3 id={id} className="text-[20px] leading-snug text-balance text-foreground">
              {answer.heading ?? `(${answer.question})`}
            </h3>
            <CardText text={answer.text} known={known} name={`answer (${answer.question})`} />
            <PathTag path={`${path}.heading, .text, .numbers`} />
          </>
        ) : (
          <>
            <h3 id={id} className="text-[20px] leading-snug text-muted-foreground">
              No section headed ({answer.question})
            </h3>
            <p className="border border-dashed px-4 py-3 text-sm leading-relaxed text-muted-foreground">
              No heading in the card names this question, so its answer can&apos;t be picked out here. Nothing is guessed: the card&apos;s
              sections are shown as written under “The rest of the card”, and the whole card is in <code className="font-mono">{card}</code>.
            </p>
            <PathTag path={`${path}.text`} />
          </>
        )}
      </div>
    </article>
  );
}

function NumberLine({ n }: { n: RunNumber }) {
  return (
    <li className={cn("flex flex-wrap items-baseline gap-x-2", n.quoted ? "text-foreground" : "text-muted-foreground")}>
      <span className="break-all">{shortKey(n.key)}</span>
      <span className={look.value}>
        {shown(n.value)}
        {n.unit ? (n.unit === "%" ? "%" : ` ${n.unit}`) : ""}
      </span>
      {n.quoted && <Tag tone="muted">quoted</Tag>}
    </li>
  );
}

function RunRow({ run, index, anchor, linked }: { run: Run; index: number; anchor: boolean; linked: Linked }) {
  const { returned, header } = splitRunNumbers(run.numbers);
  const others = header.filter((n) => n.key !== "rows");
  const path = `${MODEL_CARD_KEY}.runs[${index}]`;
  return (
    <li
      id={anchor ? `run-${run.sha12}` : undefined}
      className="flex min-w-0 scroll-mt-6 flex-col gap-3 border-r border-b p-5 target:outline target:outline-1 target:-outline-offset-1 target:outline-foreground sm:p-6"
    >
      <div className="flex flex-wrap items-center gap-x-3 gap-y-1">
        <code className="font-mono text-[15px] tracking-tight text-foreground">{run.sha12}</code>
        {run.question ? <Chip>question ({run.question})</Chip> : <Chip dashed>no question named</Chip>}
        {run.label === "MOCK" ? <HonestyTag label="MOCK" /> : run.label && <Chip>{run.label}</Chip>}
      </div>
      <p className="text-sm leading-relaxed text-pretty text-foreground">{run.purpose}</p>
      <dl className="grid grid-cols-[auto_minmax(0,1fr)] gap-x-4 gap-y-1 text-xs">
        {run.script && (
          <>
            <dt className="text-muted-foreground">Script</dt>
            <dd className="min-w-0 break-all">
              <ScriptLink path={run.script} linked={linked(run.script)} />
            </dd>
          </>
        )}
        {run.rows !== null && (
          <>
            <dt className="text-muted-foreground">Rows it was given</dt>
            <dd className={cn(look.value, "text-foreground")}>
              {run.rows}
              {run.sessions.length > 0 && (
                <span className="whitespace-normal text-muted-foreground">
                  {" "}
                  from <span className="font-mono">{run.sessions.join(", ")}</span>
                </span>
              )}
            </dd>
          </>
        )}
        {run.heldOutIncluded !== null && (
          <>
            <dt className="text-muted-foreground">Held-out day in</dt>
            <dd className="text-foreground">{run.heldOutIncluded ? "Yes" : "No"}</dd>
          </>
        )}
        {run.ranAt && (
          <>
            <dt className="text-muted-foreground">Ran</dt>
            <dd className="text-foreground">{when(run.ranAt)} (London)</dd>
          </>
        )}
      </dl>
      <div className="flex flex-col gap-1.5 border-t pt-3">
        <p className="text-xs text-muted-foreground">What the script returned</p>
        {returned.length > 0 ? (
          <ul className="flex flex-col gap-1 font-mono text-[12px] leading-5">
            {returned.map((n) => (
              <NumberLine key={n.key} n={n} />
            ))}
          </ul>
        ) : (
          <p className="text-xs text-muted-foreground">No numbers.</p>
        )}
        {others.length > 0 && (
          <div className="flex flex-col gap-1">
            <p className="text-xs text-muted-foreground">Also held by the number checker, from the run&apos;s own header (not computed by the script)</p>
            <ul className="flex flex-col gap-1 font-mono text-[12px] leading-5">
              {others.map((n, i) => (
                <NumberLine key={`${n.key}-${i}`} n={n} />
              ))}
            </ul>
          </div>
        )}
        {run.numbersLeftOut !== null && run.numbersLeftOut > 0 && (
          <p className="text-xs text-muted-foreground">
            {run.numbersLeftOut} more of its {run.numbersReturned} numbers are not listed here; none of them is quoted in the card. They
            are in the run&apos;s <code className="font-mono">run.json</code>, beside the script.
          </p>
        )}
      </div>
      <PathTag path={`${path}.sha12, .purpose, .script, .numbers`} className="mt-auto" />
    </li>
  );
}
