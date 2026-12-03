// Server-only reads for /ghost/evidence: docs/showcase/results.json, docs/showcase/CLAIMS.md and whether a
// writer script is in the repo. Synchronous on purpose: with cacheComponents on, a synchronous read of a
// local file is prerendered (node_modules/next/dist/docs/01-app/01-getting-started/08-caching.md,
// "Predictable values"), so `next build` bakes the committed results.json into the static page, and
// `next dev` reads it again on every load. A results file changes only when a script writes it and the
// change is committed, so a new build is the moment it should show.
//
// GHOST_RESULTS_FILE (server only, optional) points the page at another results file, such as the test
// fixtures in tests/fixtures/evidence/. The page then names that file at the top.

import { existsSync, readFileSync } from "node:fs";
import path from "node:path";
import { CLAIMS_PATH, parseClaimsDoc, parseResults, RESULTS_PATH, type ClaimDoc, type Results } from "./results";

const ROOT = process.cwd();

/** A repo-relative path made absolute. Every read here happens while the page is prerendered, so the server
 * bundle needs none of these files traced into it (the comment tells Turbopack so). */
function fromRoot(rel: string): string {
  return path.resolve(/*turbopackIgnore: true*/ ROOT, rel);
}

export type ResultsLoad =
  | { ok: true; file: string; override: boolean; results: Results }
  | { ok: false; file: string; override: boolean; kind: "missing" | "unreadable" | "malformed"; reason: string };

/** The results file this page reads, as a path from the repo root, and whether GHOST_RESULTS_FILE chose it. */
export function resultsFile(): { file: string; override: boolean } {
  const chosen = process.env.GHOST_RESULTS_FILE?.trim();
  if (!chosen) return { file: RESULTS_PATH, override: false };
  const rel = path.relative(ROOT, fromRoot(chosen)).split(path.sep).join("/");
  return { file: rel, override: rel !== RESULTS_PATH };
}

export function loadResults(): ResultsLoad {
  const { file, override } = resultsFile();
  let text: string;
  try {
    text = readFileSync(fromRoot(file), "utf8");
  } catch (e) {
    const code = (e as NodeJS.ErrnoException).code;
    if (code === "ENOENT") return { ok: false, file, override, kind: "missing", reason: `${file} is not there` };
    return { ok: false, file, override, kind: "unreadable", reason: `${file} can't be read (${code ?? (e as Error).message})` };
  }
  const parsed = parseResults(text);
  if (!parsed.ok) return { ok: false, file, override, kind: "malformed", reason: `${file}: ${parsed.reason}` };
  return { ok: true, file, override, results: parsed.results };
}

/** The claims as docs/showcase/CLAIMS.md words them, or an empty list when it can't be read. */
export function loadClaimsDoc(): ClaimDoc[] {
  try {
    return parseClaimsDoc(readFileSync(fromRoot(CLAIMS_PATH), "utf8"));
  } catch {
    return [];
  }
}

/** True when a repo-relative path (e.g. "scripts/trial_report.py") is a file in this checkout. */
export function repoHas(rel: string): boolean {
  if (!/^[\w./-]+$/.test(rel) || rel.includes("..")) return false;
  return existsSync(fromRoot(rel));
}
