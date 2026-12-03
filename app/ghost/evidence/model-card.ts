// "Claude's own analysis" on /ghost/evidence: results.json's "model_card" entry. services/coach/model_card.py
// writes it whenever it writes the real card (docs/showcase/model-card.md), from the session's own records:
// each answer as Claude wrote it with the numbers it quotes and each number's run hash, every run with the
// numbers it returned, the "What it cannot predict" section and the number check's verdict. Never from MOCK
// hits: `--mock` writes the same JSON beside the MOCK card instead, labelled MOCK.
//
// Like results.ts, this module never makes a number. It checks the entry's shape, keeps every value as the file
// holds it, and splits Claude's markdown into blocks for the page to draw. Pure: no fs, no React, so
// app/ghost/evidence/model-card.test.ts runs it under node:test.
//
// In an answer's text the script has already put the hash after every number, as a code span:
//   "r = -0.12 `[run df722522c239]` over 23 `[run 4655b5e2fd09, run 868b4352bba1]` hits"
// inlineTokens turns each such span into a "runs" token, which the page draws as hash chips.

import { isObject, ResultsShapeError, type Entry, type Json, type JsonObject, type Slot } from "./results";

export const MODEL_CARD_KEY = "model_card";
export const MODEL_CARD_SCRIPT = "services/coach/model_card.py";
export const MODEL_CARD_DOC = "docs/showcase/model-card.md";

export const QUESTION_KEYS = ["a", "b", "c", "d"] as const;
export type QuestionKey = (typeof QUESTION_KEYS)[number];

/** A number in the card, as Claude wrote it, with the first 12 characters of each run that returned it. */
export type QuotedNumber = { written: string; runs: string[] };

/** A section of the card: its heading, what is under it (hashes already in), and the numbers it quotes. */
export type CardPart = { heading: string | null; text: string; numbers: QuotedNumber[] };

export type Answer = {
  question: QuestionKey;
  /** The question as the session put it to Claude. */
  asked: string;
  /** Null when no section of the card is headed with this question's letter. */
  heading: string | null;
  text: string | null;
  numbers: QuotedNumber[];
  /** The runs whose purpose starts with this question's letter. */
  runs: string[];
};

/** One number the checker holds from a run: "result.…" is what the script returned. */
export type RunNumber = { key: string; value: number; unit: string | null; quoted: boolean };

export type Run = {
  sha12: string;
  sha256: string | null;
  question: QuestionKey | null;
  purpose: string;
  /** The saved script, e.g. runs/analysis/<time>-<sha12>/code.py. */
  script: string | null;
  label: string | null;
  sessions: string[];
  rows: number | null;
  heldOutIncluded: boolean | null;
  ranAt: string | null;
  numbers: RunNumber[];
  numbersReturned: number | null;
  numbersLeftOut: number | null;
};

export type NumberCheck = {
  verdict: string;
  numbers: number;
  withRunHash: number | null;
  withoutRunHash: string[];
  draftsSentBack: number | null;
  numbersSentBack: number | null;
  checker: string | null;
  rule: string | null;
};

export type ModelCard = {
  entry: Entry;
  mock: boolean;
  writtenAt: string | null;
  player: string | null;
  session: string | null;
  sessions: string[];
  heldOutSessions: string[];
  model: string | null;
  effort: string | null;
  /** Where the card itself was written, as the script says it. */
  card: string | null;
  questionsAsked: number | null;
  questionsAnswered: number | null;
  runsMade: number | null;
  answers: Answer[];
  cannotPredict: (CardPart & { foundBy: string | null }) | null;
  otherSections: CardPart[];
  runs: Run[];
  numberCheck: NumberCheck | null;
  /** Optional parts present in the file but not in the shape the page reads: named, and left out. */
  warnings: string[];
};

// ---- small readers (results.ts keeps its own private) -----------------------------------------------

function need<T>(ok: boolean, value: T, where: string, what: string): T {
  if (!ok) throw new ResultsShapeError(`${where} should be ${what}`);
  return value;
}

function isNum(value: unknown): value is number {
  return typeof value === "number" && Number.isFinite(value);
}

function str(o: JsonObject, key: string, where: string): string {
  const v = o[key];
  return need(typeof v === "string" && v.trim() !== "", v as string, `${where}.${key}`, "text");
}

function strOrNull(o: JsonObject, key: string, where: string): string | null {
  const v = o[key];
  if (v === null || v === undefined) return null;
  return need(typeof v === "string", v as string, `${where}.${key}`, "text or null");
}

function countOrNull(o: JsonObject, key: string, where: string): number | null {
  const v = o[key];
  if (v === null || v === undefined) return null;
  return need(isNum(v) && Number.isInteger(v) && v >= 0, v as number, `${where}.${key}`, "a whole number, 0 or more");
}

function boolOrNull(o: JsonObject, key: string, where: string): boolean | null {
  const v = o[key];
  if (v === null || v === undefined) return null;
  return need(typeof v === "boolean", v as boolean, `${where}.${key}`, "true, false or null");
}

function strings(value: Json | undefined, where: string): string[] {
  if (value === null || value === undefined) return [];
  return need(Array.isArray(value) && value.every((v) => typeof v === "string"), value as string[], where, "a list of text");
}

function list(value: Json | undefined, where: string): Json[] {
  return need(Array.isArray(value), value as Json[], where, "a list");
}

function object(value: Json | undefined, where: string): JsonObject {
  return need(isObject(value), value as JsonObject, where, "an object");
}

const SHA12 = /^[0-9a-f]{12}$/;

function hashes(value: Json | undefined, where: string): string[] {
  const out = strings(value, where);
  return need(out.every((h) => SHA12.test(h)), out, where, "run hashes of 12 hex characters");
}

function questionKey(value: Json | undefined, where: string): QuestionKey {
  return need(QUESTION_KEYS.includes(value as QuestionKey), value as QuestionKey, where, `one of ${QUESTION_KEYS.join(", ")}`);
}

function quoted(value: Json | undefined, where: string): QuotedNumber[] {
  return list(value, where).map((n, i) => {
    const o = object(n, `${where}[${i}]`);
    return { written: str(o, "written", `${where}[${i}]`), runs: hashes(o.runs, `${where}[${i}].runs`) };
  });
}

function part(value: Json | undefined, where: string): CardPart {
  const o = object(value, where);
  return {
    heading: strOrNull(o, "heading", where),
    text: need(typeof o.text === "string", o.text as string, `${where}.text`, "text"),
    numbers: quoted(o.numbers, `${where}.numbers`),
  };
}

function answer(value: Json, where: string): Answer {
  const o = object(value, where);
  return {
    question: questionKey(o.question, `${where}.question`),
    asked: str(o, "asked", where),
    heading: strOrNull(o, "heading", where),
    text: strOrNull(o, "text", where),
    numbers: quoted(o.numbers, `${where}.numbers`),
    runs: hashes(o.runs, `${where}.runs`),
  };
}

function run(value: Json, where: string): Run {
  const o = object(value, where);
  return {
    sha12: need(typeof o.sha12 === "string" && SHA12.test(o.sha12), o.sha12 as string, `${where}.sha12`, "12 hex characters"),
    sha256: strOrNull(o, "sha256", where),
    question: o.question === null || o.question === undefined ? null : questionKey(o.question, `${where}.question`),
    purpose: str(o, "purpose", where),
    script: strOrNull(o, "script", where),
    label: strOrNull(o, "label", where),
    sessions: strings(o.sessions, `${where}.sessions`),
    rows: countOrNull(o, "rows", where),
    heldOutIncluded: boolOrNull(o, "held_out_included", where),
    ranAt: strOrNull(o, "ran_at", where),
    numbers: list(o.numbers, `${where}.numbers`).map((n, i) => {
      const at = `${where}.numbers[${i}]`;
      const f = object(n, at);
      return {
        key: str(f, "key", at),
        value: need(isNum(f.value), f.value as number, `${at}.value`, "a number"),
        unit: strOrNull(f, "unit", at),
        quoted: f.quoted === true,
      };
    }),
    numbersReturned: countOrNull(o, "numbers_returned", where),
    numbersLeftOut: countOrNull(o, "numbers_left_out", where),
  };
}

function numberCheck(o: JsonObject, where: string): NumberCheck {
  return {
    verdict: str(o, "verdict", where),
    numbers: need(isNum(o.numbers) && Number.isInteger(o.numbers) && o.numbers >= 0, o.numbers as number, `${where}.numbers`, "a whole number, 0 or more"),
    withRunHash: countOrNull(o, "with_run_hash", where),
    withoutRunHash: strings(o.without_run_hash, `${where}.without_run_hash`),
    draftsSentBack: countOrNull(o, "drafts_sent_back", where),
    numbersSentBack: countOrNull(o, "numbers_sent_back", where),
    checker: strOrNull(o, "checker", where),
    rule: strOrNull(o, "rule", where),
  };
}

/** results.json's "model_card", checked against what services/coach/model_card.py writes (model_card_block).
 * Missing: nothing written yet. Invalid: there, but not that shape, so the page shows none of it. The four
 * answers are required; the runs, the limits section, the rest of the card and the number check are each left
 * out with a warning when they are not in shape, so one bad part does not hide Claude's answers. */
export function parseModelCard(slot: Slot<Entry> | undefined): Slot<ModelCard> {
  if (slot === undefined || slot.state === "missing") return { state: "missing" };
  if (slot.state === "invalid") return slot;
  const entry = slot.value;
  const o = entry.raw;
  const where = MODEL_CARD_KEY;
  const warnings: string[] = [];
  const soft = <T>(read: () => T, fallback: T): T => {
    try {
      return read();
    } catch (e) {
      if (!(e instanceof ResultsShapeError)) throw e;
      warnings.push(`${e.message}, so it is left out`);
      return fallback;
    }
  };
  try {
    const answers = list(o.answers, `${where}.answers`).map((a, i) => answer(a, `${where}.answers[${i}]`));
    const keys = answers.map((a) => a.question);
    need(answers.length > 0 && new Set(keys).size === keys.length, keys, `${where}.answers`, "one answer per question, with no question twice");
    return {
      state: "ok",
      value: {
        entry,
        mock: entry.mock,
        writtenAt: soft(() => strOrNull(o, "written_at", where), null),
        player: soft(() => strOrNull(o, "player", where), null),
        session: soft(() => strOrNull(o, "session", where), null),
        sessions: soft(() => strings(o.sessions, `${where}.sessions`), []),
        heldOutSessions: soft(() => strings(o.held_out_sessions, `${where}.held_out_sessions`), []),
        model: soft(() => strOrNull(o, "model", where), null),
        effort: soft(() => strOrNull(o, "effort", where), null),
        card: soft(() => strOrNull(o, "card", where), null),
        questionsAsked: soft(() => countOrNull(o, "questions_asked", where), null),
        questionsAnswered: soft(() => countOrNull(o, "questions_answered", where), null),
        runsMade: soft(() => countOrNull(o, "runs_made", where), null),
        answers,
        cannotPredict: soft(() => {
          if (o.cannot_predict === null || o.cannot_predict === undefined) return null;
          const p = part(o.cannot_predict, `${where}.cannot_predict`);
          return { ...p, foundBy: strOrNull(o.cannot_predict as JsonObject, "found_by", `${where}.cannot_predict`) };
        }, null),
        otherSections: soft(() => (o.other_sections === undefined || o.other_sections === null ? [] : list(o.other_sections, `${where}.other_sections`).map((p, i) => part(p, `${where}.other_sections[${i}]`))), []),
        runs: soft(() => list(o.runs, `${where}.runs`).map((r, i) => run(r, `${where}.runs[${i}]`)), []),
        numberCheck: soft(() => numberCheck(object(o.number_check, `${where}.number_check`), `${where}.number_check`), null),
        warnings,
      },
    };
  } catch (e) {
    if (!(e instanceof ResultsShapeError)) throw e;
    return { state: "invalid", reason: e.message, raw: o };
  }
}

/** A run's numbers the script itself returned ("result.…", or printed), and the rest (the rows it was given, a
 * number in its purpose line). The key is shown without "result.". */
export function splitRunNumbers(numbers: RunNumber[]): { returned: RunNumber[]; header: RunNumber[] } {
  const computed = (n: RunNumber) => n.key.startsWith("result.") || n.key === "result" || n.key === "stdout";
  return { returned: numbers.filter(computed), header: numbers.filter((n) => !computed(n)) };
}

export function shortKey(key: string): string {
  return key.startsWith("result.") ? key.slice("result.".length) : key;
}

// ---- Claude's markdown, split into blocks (no markdown package: only what a card uses) -----------------

export type Inline =
  | { kind: "text"; text: string }
  | { kind: "strong"; children: Inline[] }
  | { kind: "em"; children: Inline[] }
  | { kind: "code"; text: string }
  /** The hashes the script put after a number: `[run 3fa2c1d09b7e, run 77aa00112233]`. */
  | { kind: "runs"; hashes: string[] };

export type Block =
  | { kind: "p"; inline: Inline[] }
  | { kind: "heading"; level: number; inline: Inline[] }
  | { kind: "list"; ordered: boolean; items: Array<{ depth: number; inline: Inline[] }> }
  | { kind: "table"; head: Inline[][]; rows: Inline[][][] }
  | { kind: "quote"; blocks: Block[] }
  | { kind: "code"; text: string };

const RUN_SPAN = /^\[run [0-9a-f]{12}(?:, run [0-9a-f]{12})*\]$/;

/** Bold, italics, code spans and the run-hash spans in one line of the card. A link keeps its words only. */
export function inlineTokens(text: string): Inline[] {
  const out: Inline[] = [];
  let buf = "";
  const flush = () => {
    if (buf) out.push({ kind: "text", text: buf });
    buf = "";
  };
  let i = 0;
  while (i < text.length) {
    const ch = text[i];
    if (ch === "\\" && i + 1 < text.length && /[\\`*_{}[\]()#+\-.!|>~]/.test(text[i + 1])) {
      buf += text[i + 1];
      i += 2;
      continue;
    }
    if (ch === "`") {
      const end = text.indexOf("`", i + 1);
      if (end > i) {
        const code = text.slice(i + 1, end);
        flush();
        out.push(RUN_SPAN.test(code) ? { kind: "runs", hashes: code.match(/[0-9a-f]{12}/g) ?? [] } : { kind: "code", text: code });
        i = end + 1;
        continue;
      }
    }
    const pair = text.startsWith("**", i) ? "**" : text.startsWith("__", i) ? "__" : null;
    if (pair) {
      const end = text.indexOf(pair, i + 2);
      if (end > i + 2) {
        flush();
        out.push({ kind: "strong", children: inlineTokens(text.slice(i + 2, end)) });
        i = end + 2;
        continue;
      }
    }
    if ((ch === "*" || ch === "_") && !pair && /\S/.test(text[i + 1] ?? "")) {
      // "_" opens only at a word's edge, so shoulder_turn_deg stays as written
      const opens = ch === "*" || !/\w/.test(text[i - 1] ?? "");
      let end = opens ? text.indexOf(ch, i + 1) : -1;
      while (end > 0 && ch === "_" && /\w/.test(text[end + 1] ?? "")) end = text.indexOf(ch, end + 1);
      if (end > i + 1 && /\S/.test(text[end - 1])) {
        flush();
        out.push({ kind: "em", children: inlineTokens(text.slice(i + 1, end)) });
        i = end + 1;
        continue;
      }
    }
    if (ch === "[") {
      const link = /^\[([^\]\n]+)\]\([^)\s]*\)/.exec(text.slice(i));
      if (link) {
        flush();
        out.push(...inlineTokens(link[1]));
        i += link[0].length;
        continue;
      }
    }
    buf += ch;
    i += 1;
  }
  flush();
  return out;
}

const FENCE = /^\s{0,3}(```|~~~)/;
const HEADING = /^\s{0,3}(#{1,6})\s+(.*?)\s*#*\s*$/;
const RULE = /^\s{0,3}([-*_])(?:\s*\1){2,}\s*$/;
const ITEM = /^(\s*)([-*+]|\d+[.)])\s+(.*)$/;
const QUOTE = /^\s{0,3}>\s?/;
const TABLE_SEPARATOR = /^\s*\|?\s*:?-{2,}:?\s*(?:\|\s*:?-{2,}:?\s*)*\|?\s*$/;

/** The cells of one table row: split at "|" outside code spans. */
export function tableCells(line: string): string[] {
  const cells: string[] = [];
  let cell = "";
  let inCode = false;
  for (let i = 0; i < line.length; i += 1) {
    const ch = line[i];
    if (ch === "\\" && line[i + 1] === "|") {
      cell += "|";
      i += 1;
    } else if (ch === "`") {
      inCode = !inCode;
      cell += ch;
    } else if (ch === "|" && !inCode) {
      cells.push(cell);
      cell = "";
    } else cell += ch;
  }
  cells.push(cell);
  const trimmed = cells.map((c) => c.trim());
  if (trimmed[0] === "") trimmed.shift();
  if (trimmed.at(-1) === "") trimmed.pop();
  return trimmed;
}

/** One section of the card as blocks: paragraphs, sub-headings, lists, tables, quotes and code. */
export function cardBlocks(text: string): Block[] {
  const lines = text.replace(/\r\n?/g, "\n").split("\n");
  const blocks: Block[] = [];
  const blank = (l: string | undefined) => l === undefined || l.trim() === "";
  const tableAt = (i: number) => lines[i].includes("|") && i + 1 < lines.length && lines[i + 1].includes("-") && TABLE_SEPARATOR.test(lines[i + 1]);
  const startsBlock = (i: number) => FENCE.test(lines[i]) || HEADING.test(lines[i]) || RULE.test(lines[i]) || ITEM.test(lines[i]) || QUOTE.test(lines[i]) || tableAt(i);
  let i = 0;
  while (i < lines.length) {
    const line = lines[i];
    if (blank(line)) {
      i += 1;
      continue;
    }
    const fence = FENCE.exec(line);
    if (fence) {
      const body: string[] = [];
      i += 1;
      while (i < lines.length && !lines[i].trimStart().startsWith(fence[1])) body.push(lines[i++]);
      i += 1;
      blocks.push({ kind: "code", text: body.join("\n") });
      continue;
    }
    const heading = HEADING.exec(line);
    if (heading) {
      blocks.push({ kind: "heading", level: heading[1].length, inline: inlineTokens(heading[2]) });
      i += 1;
      continue;
    }
    if (RULE.test(line)) {
      i += 1;
      continue;
    }
    if (tableAt(i)) {
      const head = tableCells(line).map(inlineTokens);
      const rows: Inline[][][] = [];
      i += 2;
      while (i < lines.length && !blank(lines[i]) && lines[i].includes("|")) rows.push(tableCells(lines[i++]).map(inlineTokens));
      blocks.push({ kind: "table", head, rows });
      continue;
    }
    const first = ITEM.exec(line);
    if (first) {
      const ordered = /\d/.test(first[2]);
      // an item of this list: nested under one, or at the edge with the same kind of marker (bullets or numbers)
      const mine = (item: RegExpExecArray | null) => item !== null && (item[1].length >= 2 || /\d/.test(item[2]) === ordered);
      const items: Array<{ depth: number; text: string }> = [];
      while (i < lines.length) {
        const item = ITEM.exec(lines[i]);
        if (item) {
          if (items.length > 0 && !mine(item)) break;
          items.push({ depth: item[1].length >= 2 && items.length > 0 ? 1 : 0, text: item[3] });
          i += 1;
        } else if (blank(lines[i])) {
          // a blank line ends the list unless another of its items follows it
          let next = i;
          while (next < lines.length && blank(lines[next])) next += 1;
          if (next < lines.length && mine(ITEM.exec(lines[next]))) i = next;
          else break;
        } else if (/^\s+\S/.test(lines[i]) || !startsBlock(i)) {
          items[items.length - 1].text += ` ${lines[i].trim()}`;
          i += 1;
        } else break;
      }
      blocks.push({ kind: "list", ordered, items: items.map((it) => ({ depth: it.depth, inline: inlineTokens(it.text) })) });
      continue;
    }
    if (QUOTE.test(line)) {
      const body: string[] = [];
      while (i < lines.length && QUOTE.test(lines[i])) body.push(lines[i++].replace(QUOTE, ""));
      blocks.push({ kind: "quote", blocks: cardBlocks(body.join("\n")) });
      continue;
    }
    const body = [line.trim()];
    i += 1;
    while (i < lines.length && !blank(lines[i]) && !startsBlock(i)) body.push(lines[i++].trim());
    blocks.push({ kind: "p", inline: inlineTokens(body.join(" ")) });
  }
  return blocks;
}
