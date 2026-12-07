// /ghost/evidence: the claims and their scores, all read from docs/showcase/results.json on the server
// (load.ts). A scoreboard first: one cell per claim with its status and, once a script has scored it, its headline
// figure. Then each claim's own section: C1, the blind trials, leads; the other claims follow, one card each, then
// anything else the file holds. Nothing here measures or computes a result: it shows what the scripts wrote, says
// which key each number is, and says "not measured yet" where no script has written one. Data shape: results.ts.

import type { Metadata } from "next";
import type { ReactNode } from "react";
import { HonestyTag, Pips, Tag } from "@/components/ghost/blocks";
import { cn } from "@/lib/utils";
import { look } from "../look";
import { StateCard } from "../state-card";
import "../swing-view.css";
import { Disclosure, Note, ScriptLink, StatusChip } from "./bits";
import { C1Section } from "./c1-section";
import { CLAIM_CARDS, COVERED, figureText, OTHER_CARDS, plainFigures, type CardSpec } from "./cards";
import { ClaimCard } from "./claim-card";
import { parseEyes } from "./eyes";
import { EyesSection } from "./eyes-section";
import { loadClaimsDoc, loadResults, repoHas } from "./load";
import { parseModelCard } from "./model-card";
import { ModelCardSection } from "./model-card-section";
import { parsePhysicsCheck, physicsMock, plain } from "./physics-check";
import { PhysicsCheckSection } from "./physics-check-section";
import { at, bullet, chanceWords, CLAIMS_PATH, dayIn, RESULTS_PATH, type C1, type ClaimDoc, type Entry, type Results, type Slot, type Status } from "./results";

export const metadata: Metadata = {
  title: "Evidence · Ghost",
  description: "Was the ghost right? The blind court trials and every other claim, scored by scripts and read from results.json.",
};

type DocOf = (id: string) => ClaimDoc | undefined;

export default function EvidencePage() {
  const load = loadResults();
  const docs = loadClaimsDoc();
  const doc: DocOf = (id) => docs.find((d) => d.id === id);
  const mock = load.ok && load.results.mock;

  return (
    <main className="dark ghost-swing flex flex-1 flex-col bg-background text-foreground">
      <div className="mx-auto flex w-full max-w-[1600px] flex-1 flex-col gap-14 px-(--ghost-gutter) pb-14 sm:gap-20">
        <header className="flex flex-col gap-5 pt-4 sm:pt-8">
          <p className={cn(look.label, "text-muted-foreground")}>Ghost · Evidence</p>
          <h1 className="ghost-swing-display max-w-5xl text-[38px] leading-[1.02] text-balance sm:text-[58px]">
            Was the ghost right? The scores, as the scripts wrote them.
          </h1>
          <p className="max-w-3xl text-base leading-relaxed text-pretty text-(--soft) sm:text-[17px]">
            Six claims were written down before any data existed, each with its bar.
          </p>
          <div className="flex flex-wrap items-center gap-x-6 gap-y-2 text-[12.5px] text-muted-foreground">
            <span className="inline-flex items-baseline gap-2">
              <HonestyTag label="MEASURED" /> measured on court for that hit
            </span>
            <span className="inline-flex items-baseline gap-2">
              <HonestyTag label="PREDICTED" /> worked out before the retest
            </span>
            <span className="inline-flex items-baseline gap-2">
              <HonestyTag label="MOCK" /> made-up test data
            </span>
            {mock && <HonestyTag label="MOCK" />}
          </div>
          <Disclosure summary="How to read this page" className="max-w-3xl border-b">
            <p className="max-w-[68ch] text-pretty">
              Every number on this page is read from <code className="font-mono text-[0.9em] text-foreground">{RESULTS_PATH}</code>, which only
              scripts write; the small grey line with each number names its key. A claim nothing has scored yet says so, and a miss is shown as a
              miss.
            </p>
          </Disclosure>
          {load.override && (
            <Note className="max-w-3xl">
              This page is reading <code className="font-mono text-foreground">{load.file}</code> (set by GHOST_RESULTS_FILE), not{" "}
              <code className="font-mono">{RESULTS_PATH}</code>.
            </Note>
          )}
          {mock && (
            <Note tone="mock" className="max-w-3xl">
              <span className="font-mono text-[0.92em] tracking-[0.08em] text-foreground">MOCK.</span> This results file says it is made up, for
              testing the page. None of its numbers is a result, and every card below is marked MOCK.
            </Note>
          )}
        </header>

        {load.ok ? (
          <Loaded results={load.results} doc={doc} mock={mock} />
        ) : (
          <StateCard tone="error" role="alert" className="items-start text-left">
            <p className="font-semibold">The results can&apos;t be shown: {load.reason}.</p>
            <p className="mt-2 text-muted-foreground">
              {load.kind === "missing"
                ? `It comes with the repo, and the claim scripts write it (see ${CLAIMS_PATH}). Nothing is shown in its place.`
                : "Only the claim scripts should write it; run the last one again, or check the file's recent changes in git. Nothing is shown in its place."}
            </p>
          </StateCard>
        )}

        <footer className="flex flex-wrap items-center gap-x-4 gap-y-1 border-t pt-4 text-xs text-muted-foreground">
          <span>The claims, their bars and how each is scored:</span>
          <ScriptLink path={CLAIMS_PATH} linked={repoHas(CLAIMS_PATH)} />
        </footer>
      </div>
    </main>
  );
}

function Loaded({ results, doc, mock }: { results: Results; doc: DocOf; mock: boolean }) {
  const card = (spec: CardSpec) => (
    <ClaimCard
      key={spec.key}
      spec={spec}
      slot={results.entries.get(spec.key)}
      subs={spec.subs.map((s) => ({ spec: s, slot: results.entries.get(s.key) }))}
      doc={/^C\d$/.test(spec.tag) ? doc(spec.tag) : undefined}
      fileMock={mock}
      linked={repoHas}
    />
  );
  const others: CardSpec[] = [
    ...OTHER_CARDS.filter((c) => results.entries.has(c.key)),
    ...[...results.entries.keys()]
      .filter((k) => !COVERED.has(k))
      .map((k): CardSpec => ({ key: k, tag: "Other", title: k, scripts: [], figures: [], subs: [] })),
  ];
  return (
    <>
      <Scoreboard results={results} doc={doc} mock={mock} others={others} />

      <C1Section slot={results.c1} doc={doc("C1")} mock={mock} linked={repoHas} />
      <EyesSection slot={results.entries.get("eyes_vs_instruments")} c1={results.c1} doc={doc("C1")} mock={mock} linked={repoHas} />

      <section aria-labelledby="claims-heading" className="flex flex-col gap-8 border-t border-(--line-strong) pt-6">
        <header className="flex flex-col gap-3">
          <p className={cn(look.label, "text-muted-foreground")}>Claims C2 to C6, and the vision eval</p>
          <h2 id="claims-heading" className="ghost-swing-display text-[32px] leading-[1.04] sm:text-[40px]">
            The other claims
          </h2>
        </header>
        {/* Columns, not a grid: cards differ a lot in height, so each column packs its own (reading order is C2 down to the vision eval). */}
        <div className="gap-x-12 lg:columns-2">{CLAIM_CARDS.map(card)}</div>
      </section>
      <ModelCardSection slot={results.entries.get("model_card")} mock={mock} linked={repoHas} />

      <PhysicsCheckSection slot={results.entries.get("physics_check")} mock={mock} linked={repoHas} />

      {others.length > 0 && (
        <section aria-labelledby="others-heading" className="flex flex-col gap-8 border-t border-(--line-strong) pt-6">
          <header className="flex flex-col gap-3">
            <p className={cn(look.label, "text-muted-foreground")}>Not one of the six claims</p>
            <h2 id="others-heading" className="ghost-swing-display text-[32px] leading-[1.04] sm:text-[40px]">
              Also in results.json
            </h2>
          </header>
          <div className="gap-x-12 lg:columns-2">{others.map(card)}</div>
        </section>
      )}
    </>
  );
}

// ---- the scoreboard ----------------------------------------------------------------------------------------
// One cell per claim: its id, its name, its status and, once a script has scored it, its headline figure as the
// file holds it. Every word and number in a cell is one its own section shows too; the cell only picks it out.

type Score = {
  key: string;
  /** "C1", "Beside C1", "Vision eval" ... */
  id: string;
  sub?: string;
  name: string;
  /** The section or card heading it links to. */
  href: string;
  status: Status | "invalid";
  /** The entry's own label (RULES baseline, MEASURED ...), MOCK aside. */
  labels: string[];
  mock: boolean;
  /** The headline figure, as its section words it: the number big, the rest beside it. Null: nothing scored. */
  figure: { big: string; rest: string | null; what: string | null; label?: string | null } | null;
  /** Counts out of N as pips, each with the same numbers in words. */
  pips: Array<{ lit: number; hollow: number; dim: number; text: string }>;
  note: ReactNode | null;
};

/** The most pips a cell draws; a bigger count is written in words only. */
const PIP_MAX = 60;

const whole = (n: unknown): n is number => typeof n === "number" && Number.isInteger(n) && n >= 0;

/** "13 of 20" -> 13 and "of 20"; "1.84 ms" -> 1.84 and "ms". Text that isn't a number is not a headline figure. */
function splitFigure(text: string): { big: string; rest: string | null } | null {
  const m = /^([−+-]?\d[\d.,]*%?°?)(?:\s+(.+))?$/.exec(text);
  return m ? { big: m[1], rest: m[2] ?? null } : null;
}

function c1Score(slot: Slot<C1>, doc: ClaimDoc | undefined, mock: boolean): Score {
  const base = { key: "c1", id: "C1", sub: "The headline", name: doc?.title ?? "The ghost was right", href: "#c1-heading", mock, labels: [] as string[], pips: [], figure: null, note: null };
  if (slot.state === "invalid") return { ...base, status: "invalid" };
  if (slot.state === "missing") return { ...base, status: "not-measured" };
  const c1 = slot.value;
  const labels = c1.entry.label && c1.entry.label !== "MOCK" ? [c1.entry.label] : [];
  const t = c1.target?.named_fault ?? null;
  if (c1.trials_played === 0 || c1.named_fault === null) {
    const day = dayIn(bullet(doc, "The test")?.text);
    return {
      ...base,
      labels,
      status: c1.entry.status,
      pips: c1.trials_planned <= PIP_MAX ? [{ lit: 0, hollow: 0, dim: c1.trials_planned, text: `${c1.trials_played} of ${c1.trials_planned} trials played` }] : [],
      note: (
        <>
          {t && t.bar !== null && <>Bar {t.bar} of {t.of} fault trials</>}
          {t && t.bar !== null && day && " · "}
          {day && <>Blind trials on court {day}</>}
        </>
      ),
    };
  }
  const nf = c1.named_fault;
  return {
    ...base,
    labels,
    status: c1.entry.status,
    figure: { big: String(nf.right), rest: `of ${nf.of} fault trials`, what: "Named the injected fault · the main result" },
    pips: nf.of <= PIP_MAX ? [{ lit: nf.right, hollow: nf.of - nf.right, dim: 0, text: `${nf.right} of ${nf.of} named` }] : [],
    note: (
      <>
        {nf.bar !== null && <>bar {nf.bar} · </>}chance {chanceWords(nf.chance)} · {c1.trials_played} of {c1.trials_planned} trials played
      </>
    ),
  };
}

function eyesScore(results: Results, mock: boolean): Score {
  const parsed = parseEyes(results.entries.get("eyes_vs_instruments"));
  const eyes = parsed.state === "ok" ? parsed.value : null;
  const bar = results.c1.state === "ok" ? (results.c1.value.target?.named_fault ?? null) : null;
  const base = { key: "eyes", id: "Beside C1", name: "Eyes against instruments", href: "#eyes-heading", labels: [] as string[], figure: null, pips: [], note: null };
  if (parsed.state === "invalid") return { ...base, mock, status: "invalid" };
  if (!eyes) {
    return {
      ...base,
      mock,
      status: "not-measured",
      note: bar && bar.bar !== null ? <>Held to C1&apos;s bar: {bar.bar} of {bar.of} fault trials</> : null,
    };
  }
  const { instruments, eyes: e } = eyes;
  const pips =
    e.of <= PIP_MAX
      ? [
          { lit: instruments.right, hollow: instruments.of - instruments.right, dim: 0, text: `Instruments ${instruments.right} of ${instruments.of}` },
          { lit: e.right, hollow: e.of - e.right, dim: 0, text: `Eyes ${e.right} of ${e.of}` },
        ]
      : [];
  return {
    ...base,
    mock: mock || eyes.entry.mock,
    status: eyes.entry.status,
    figure: { big: String(e.right), rest: `of ${e.of} fault trials`, what: "Eyes: Claude, from contact sheets only" },
    pips,
    note: pips.length === 0 ? <>Instruments {instruments.right} of {instruments.of}</> : null,
  };
}

/** A claim card's cell: its first figure that is a number, once a script has scored it. */
function cardScore(spec: CardSpec, slot: Slot<Entry> | undefined, doc: ClaimDoc | undefined, fileMock: boolean, id = spec.tag): Score {
  const entry = slot?.state === "ok" ? slot.value : null;
  const status: Status | "invalid" = slot?.state === "invalid" ? "invalid" : (entry?.status ?? "not-measured");
  const base: Score = {
    key: spec.key,
    id,
    name: doc?.title ?? spec.title,
    href: `#card-${spec.key.replaceAll(".", "-")}`,
    status,
    labels: entry?.label && entry.label !== "MOCK" ? [entry.label] : [],
    mock: fileMock || Boolean(entry?.mock),
    figure: null,
    pips: [],
    note: null,
  };
  if (!entry || status === "not-measured") return base;
  const specs = spec.figures.length > 0 ? spec.figures : plainFigures(entry);
  for (const f of specs) {
    if (f.kind === "text" || f.kind === "bool") continue;
    const text = figureText(entry.raw, f);
    const parts = text === null ? null : splitFigure(text);
    if (!parts) continue;
    const right = at(entry.raw, f.path);
    const of = f.of ? at(entry.raw, f.of) : undefined;
    // A count of trials named right is a count of hits and misses, so it gets pips; other "N of M" figures don't.
    const hits = spec.key === "vision_eval" && f.path === "right" && whole(right) && whole(of) && right <= of && of <= PIP_MAX;
    return {
      ...base,
      figure: { ...parts, what: f.label },
      pips: hits ? [{ lit: right, hollow: of - right, dim: 0, text: `${right} of ${of} named right` }] : [],
    };
  }
  return base;
}

function modelCardScore(results: Results, mock: boolean): Score {
  const parsed = parseModelCard(results.entries.get("model_card"));
  const card = parsed.state === "ok" ? parsed.value : null;
  const base: Score = {
    key: "model_card",
    id: "C4 · C5",
    sub: "Model card",
    name: "Claude's own analysis",
    href: "#model-card-heading",
    status: parsed.state === "invalid" ? "invalid" : (card?.entry.status ?? "not-measured"),
    labels: card?.entry.label && card.entry.label !== "MOCK" ? [card.entry.label] : [],
    mock: mock || Boolean(card?.mock),
    figure: null,
    pips: [],
    note: null,
  };
  const check = card?.numberCheck ?? null;
  if (!card || !check || base.status === "not-measured") return base;
  if (check.withRunHash === null) return { ...base, figure: { big: String(check.numbers), rest: "numbers in the card", what: "Number check" } };
  return {
    ...base,
    figure: { big: String(check.withRunHash), rest: `of ${check.numbers} numbers`, what: "Numbers in the card returned by a run" },
    pips:
      check.numbers <= PIP_MAX && check.withRunHash <= check.numbers
        ? [{ lit: check.withRunHash, hollow: check.numbers - check.withRunHash, dim: 0, text: `${check.withRunHash} of ${check.numbers} returned by a run` }]
        : [],
  };
}

function physicsScore(results: Results, mock: boolean): Score {
  const parsed = parsePhysicsCheck(results.entries.get("physics_check"));
  const check = parsed.state === "ok" ? parsed.value : null;
  const isMock = physicsMock(check, mock);
  const base: Score = {
    key: "physics_check",
    id: "Beside C2",
    name: "Assumed against measured",
    href: "#physics-heading",
    status: parsed.state === "invalid" ? "invalid" : (check?.entry.status ?? "not-measured"),
    labels: check?.entry.label && check.entry.label !== "MOCK" ? [check.entry.label] : [],
    mock: isMock,
    figure: null,
    pips: [],
    note: null,
  };
  if (!check || base.status === "not-measured") return base;
  const launch = check.launch;
  return {
    ...base,
    figure:
      launch.reported && launch.median_deg !== null
        ? { big: `${plain(launch.median_deg)}°`, rest: null, what: "Median launch angle", label: isMock ? "MOCK" : launch.label }
        : null,
    note: (
      <span className="inline-flex flex-wrap items-baseline gap-x-2">
        The hackathon&apos;s angle {plain(launch.assumed_deg)}° <HonestyTag label="ASSUMED" />
      </span>
    ),
  };
}

function Scoreboard({ results, doc, mock, others }: { results: Results; doc: DocOf; mock: boolean; others: CardSpec[] }) {
  const spec = (key: string) => CLAIM_CARDS.find((c) => c.key === key);
  const claimCell = (key: string) => {
    const s = spec(key);
    return s ? cardScore(s, results.entries.get(s.key), doc(s.tag), mock) : null;
  };
  const claims = [c1Score(results.c1, doc("C1"), mock), ...["c2", "c3", "c4", "c5", "c6"].map(claimCell)].filter((s): s is Score => s !== null);
  const visionSpec = spec("vision_eval");
  const beside = [
    eyesScore(results, mock),
    physicsScore(results, mock),
    modelCardScore(results, mock),
    ...(visionSpec ? [cardScore(visionSpec, results.entries.get(visionSpec.key), undefined, mock)] : []),
    ...others.map((o) => cardScore(o, results.entries.get(o.key), undefined, mock)),
  ];
  return (
    <section aria-labelledby="scoreboard-heading" className="flex flex-col gap-4">
      <div className="flex flex-wrap items-baseline justify-between gap-x-6 gap-y-2">
        <h2 id="scoreboard-heading">
          <span className={cn(look.label, "text-foreground")}>Scoreboard · the six claims</span>
        </h2>
        <PipKey />
      </div>
      <ul className="grid border-t border-l sm:grid-cols-2 xl:grid-cols-3">
        {claims.map((s) => (
          <ScoreCell key={s.key} score={s} />
        ))}
      </ul>
      <h3 className="mt-6">
        <span className={cn(look.label, "text-foreground")}>Beside the claims</span>
      </h3>
      <ul className="grid border-t border-l sm:grid-cols-2 xl:grid-cols-4">
        {beside.map((s) => (
          <ScoreCell key={s.key} score={s} small />
        ))}
      </ul>
    </section>
  );
}

/** What the pips mean, once, over the scoreboard. */
function PipKey() {
  const item = (cls: string, words: string) => (
    <span className="inline-flex items-center gap-2">
      <span aria-hidden className={cn("size-[9px] border", cls)} />
      {words}
    </span>
  );
  return (
    <p className={cn(look.label, "flex flex-wrap items-center gap-x-5 gap-y-1 text-muted-foreground")}>
      {item("border-foreground bg-foreground", "right")}
      {item("border-foreground/70", "miss")}
      {item("border-(--line-strong) opacity-60", "not run yet")}
    </p>
  );
}

function ScoreCell({ score: s, small }: { score: Score; small?: boolean }) {
  return (
    <li className={cn("group/cell relative flex min-w-0 flex-col gap-4 border-r border-b p-5 sm:gap-5 sm:p-6", small ? "sm:min-h-[200px]" : "sm:min-h-[236px]")}>
      <div className="flex flex-col gap-2">
        <p className={cn(look.label, "flex items-baseline justify-between gap-3 text-foreground")}>
          <span>
            {s.id}
            {s.sub && <span className="text-muted-foreground"> · {s.sub}</span>}
          </span>
          <span aria-hidden className="text-muted-foreground transition-colors group-hover/cell:text-foreground">
            ↓
          </span>
        </p>
        {/* The link covers the whole cell (its ::after), so the cell is one big target; its name is the claim's. Keyboard focus rings
            the whole cell on that ::after; the inline style drops the page's ring around the name alone. */}
        <a
          href={s.href}
          style={{ outline: "none" }}
          className="w-fit text-[17px] leading-snug text-balance text-foreground after:absolute after:inset-0 hover:text-white focus-visible:after:-outline-offset-4 focus-visible:after:outline-1 focus-visible:after:outline-foreground focus-visible:after:outline-solid sm:min-h-[2lh]"
        >
          {s.name}
        </a>
      </div>
      {/* the numeral sits at the same height in every cell of a row; what varies goes under it */}
      <div className="flex flex-col gap-3">
        {s.figure ? (
          <div className="flex flex-col gap-1.5">
            <p className="flex flex-wrap items-baseline gap-x-3 gap-y-1">
              <span className={cn("ghost-display leading-none tabular-nums", small ? "text-[44px] sm:text-[52px]" : "text-[52px] sm:text-[68px]")}>{s.figure.big}</span>
              {s.figure.rest && <span className="font-mono text-[12px] tracking-[0.04em] text-(--soft)">{s.figure.rest}</span>}
              {s.figure.label && <HonestyTag label={s.figure.label} />}
            </p>
            {s.figure.what && <p className="text-xs leading-snug text-muted-foreground">{s.figure.what}</p>}
          </div>
        ) : (
          <p aria-hidden className={cn("ghost-display leading-none text-(--faint)", small ? "text-[36px] sm:text-[52px]" : "text-[40px] sm:text-[68px]")}>
            —
          </p>
        )}
      </div>
      <div className="flex flex-col gap-3">
        <div className="flex flex-wrap items-center gap-x-3 gap-y-1">
          <StatusChip status={s.status} />
          {s.labels.map((l) => (
            <Tag key={l}>{l}</Tag>
          ))}
          {s.mock && <HonestyTag label="MOCK" />}
        </div>
        {s.pips.map((p) => (
          <div key={p.text} className="flex flex-col gap-1.5">
            <Pips lit={p.lit} hollow={p.hollow} dim={p.dim} />
            <p className="font-mono text-[11px] tracking-[0.04em] text-(--soft)">{p.text}</p>
          </div>
        ))}
        {s.note && <p className="font-mono text-[11px] leading-relaxed tracking-[0.04em] text-muted-foreground">{s.note}</p>}
      </div>
    </li>
  );
}
