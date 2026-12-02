// Where /ghost gets swings: Dev's local Python service through the same-origin Next.js proxy
// (app/api/[...path]/route.ts, so there's no CORS), otherwise the saved samples in
// public/swings. Both give the same shapes: a Swing, the coach's verdict and physics.compare
// output per fix. The browser never measures anything: it all runs in Python.

import {
  COACH_ONLY_FIXES,
  CompareDataError,
  parseCatalogue,
  parseCoach,
  parseCompare,
  parseVoice,
  type Catalogue,
  type CoachCaption,
  type CoachVoice,
  type CompareResult,
} from "./compare";
import {
  parseProShape,
  parseReference,
  type CompareWith,
  type LayerLoad,
  type ProShapeLayer,
  type ReferenceLayer,
} from "./reference";
import { loadSwing, type LoadedSwing } from "./swing";
import { parseWristSeries, type WristSeries } from "./wrist";

const API = "/api"; // the proxy answers 502 when the Python service isn't running
const SAMPLES_DIR = "/swings";
const API_LIST_TIMEOUT_MS = 4000;
const API_TIMEOUT_MS = 30000; // coach and compare run physics on the server
// A first voice call waits on Claude, then the TTS. The web proxy (app/api/[...path]/route.ts)
// aborts at 30 s, and the voice service keeps Claude plus TTS under about 25 s, so give up just
// before the proxy would.
const VOICE_TIMEOUT_MS = 28000;

/** One fix the picker offers for a swing. */
export type FixOption = {
  id: string;
  amount: number;
  unit: string;
  /** The coach found the fault this fixes on this swing. False = a fixed demo size. */
  flagged: boolean;
  /** Saved samples only: the compare file. */
  file: string | null;
  /** Why physics can't show this fix on this swing, or null. */
  unavailable: string | null;
};

export type LiveSwing = { id: string; /** Labelled fault from data/labels, e.g. "over_rotation". */ label: string | null };

export type SwingEntry = {
  /** Unique across both origins, e.g. "sample:<id>" or "api:<id>". */
  key: string;
  id: string;
  origin: "sample" | "api";
  label: string;
  /** Live swings: the labelled fault, if any. */
  fault: string | null;
  /** The swing the demo opens on. */
  isDefault: boolean;
  /** Saved samples: file names in public/swings. */
  swingFile: string | null;
  coachFile: string | null;
  /** Saved samples with forearm-sensor data: the wrist_series.json holding this swing. */
  wristFile: string | null;
  /** Before the coach answers. Live swings: every fix at its demo size (see fixOptionsFor). */
  fixes: FixOption[];
};

export type ApiState =
  | { status: "checking" }
  | { status: "offline"; message: string }
  | { status: "online"; swings: LiveSwing[] };

function errorMessage(error: unknown): string {
  return error instanceof Error ? error.message : String(error);
}

/** The service says {"detail": "..."} (FastAPI) and the proxy says {"error": "..."}. */
async function apiError(response: Response): Promise<string> {
  try {
    const body: unknown = await response.json();
    if (typeof body === "object" && body !== null) {
      const { detail, error } = body as { detail?: unknown; error?: unknown };
      if (typeof detail === "string") return detail;
      if (typeof detail === "object" && detail !== null && "error" in detail) return String((detail as { error: unknown }).error);
      if (typeof error === "string") return error;
    }
  } catch {
    // not JSON: use the status below
  }
  return `HTTP ${response.status}`;
}

async function getJson<T>(url: string, parse: (value: unknown) => T, init?: RequestInit): Promise<T> {
  let response: Response;
  try {
    response = await fetch(url, { cache: "no-store", ...init });
  } catch (error) {
    if (error instanceof DOMException && error.name === "TimeoutError") throw new Error(`${url} took too long to answer.`);
    throw new Error(`Couldn't reach ${url}.`);
  }
  if (!response.ok) throw new Error(`${url} answered: ${await apiError(response)}`);
  let json: unknown;
  try {
    json = await response.json();
  } catch {
    throw new Error(`${url} isn't valid JSON. NaN or Infinity values aren't allowed.`);
  }
  try {
    return parse(json);
  } catch (error) {
    throw new Error(`${url} doesn't match the expected format: ${errorMessage(error)}.`);
  }
}

function postJson<T>(url: string, body: unknown, parse: (value: unknown) => T): Promise<T> {
  return getJson(url, parse, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
    signal: AbortSignal.timeout(API_TIMEOUT_MS),
  });
}

// One promise per resource, so switching fixes or steps never refetches. `attempt` is part of
// the key: Try again bumps it for a fresh request. A failed promise is dropped from the cache,
// and so is a value `keep` says no to (a voice that's missing or has no audio), so the next ask
// tries again.
const cache = new Map<string, Promise<unknown>>();

function cached<T>(key: string, make: () => Promise<T>, keep: (value: T) => boolean = () => true): Promise<T> {
  const hit = cache.get(key);
  if (hit) return hit as Promise<T>;
  const promise = make();
  cache.set(key, promise);
  const drop = () => {
    if (cache.get(key) === promise) cache.delete(key);
  };
  promise.then((value) => {
    if (!keep(value)) drop();
  }, drop);
  return promise;
}

function parseLiveSwings(value: unknown): LiveSwing[] {
  const list = typeof value === "object" && value !== null ? (value as { swings?: unknown }).swings : undefined;
  if (!Array.isArray(list)) throw new CompareDataError("expected {swings: [...]}");
  return list.map((s: unknown, i: number) => {
    const { id, label } = (typeof s === "object" && s !== null ? s : {}) as { id?: unknown; label?: unknown };
    if (typeof id !== "string" || id === "") throw new CompareDataError(`swings[${i}].id must be a string`);
    return { id, label: typeof label === "string" && label !== "" ? label : null };
  });
}

/** Resolves (never rejects) with what the live service offers right now. */
export async function checkApi(): Promise<ApiState> {
  try {
    const swings = await getJson(`${API}/swings`, parseLiveSwings, { signal: AbortSignal.timeout(API_LIST_TIMEOUT_MS) });
    return { status: "online", swings };
  } catch (error) {
    return { status: "offline", message: errorMessage(error) };
  }
}

export function loadCatalogue(attempt: number): Promise<Catalogue> {
  return cached(`catalogue:${attempt}`, () => getJson(`${SAMPLES_DIR}/catalogue.json`, parseCatalogue));
}

function words(label: string): string {
  return label.replace(/_/g, "-");
}

/** Saved samples first (the demo swing at the top), then live swings. */
const SAMPLE_KEY = "sample:";
const LIVE_KEY = "api:";

export type Selection = {
  /** The swing on screen, or null. */
  entry: SwingEntry | null;
  /** A swing was picked but its list no longer has it (and that list has finished loading). */
  gone: boolean;
};

/**
 * Which swing is on screen. Before anything is picked: the swing a link asked for
 * (/ghost?swing=<id>, how /upload opens a new swing), else the demo swing. After a pick, only
 * the swing that was picked. Never a silent switch: if it drops out of (or never shows up in)
 * its list, `entry` is null and `gone` says so. While its list is still loading (catalogue, or
 * the live list being re-checked), it isn't called gone yet.
 */
export function resolveSelection(
  entries: SwingEntry[],
  selectedKey: string | null,
  loaded: { samples: boolean; live: boolean },
  requestedId: string | null = null,
): Selection {
  if (selectedKey === null && requestedId !== null) {
    // An id alone doesn't say which list it's in. Wait for both, then prefer the live swing
    // (uploads are live), so the swing shown never changes once it's on screen.
    if (!loaded.samples || !loaded.live) return { entry: null, gone: false };
    const entry =
      entries.find((e) => e.origin === "api" && e.id === requestedId) ??
      entries.find((e) => e.id === requestedId) ??
      null;
    return { entry, gone: entry === null };
  }
  if (selectedKey === null) return { entry: entries.find((e) => e.isDefault) ?? null, gone: false };
  const entry = entries.find((e) => e.key === selectedKey) ?? null;
  // Live entries are built from the catalogue too, so a live list needs both loaded.
  const listLoaded = selectedKey.startsWith(LIVE_KEY) ? loaded.samples && loaded.live : loaded.samples;
  return { entry, gone: entry === null && listLoaded };
}

export function buildEntries(catalogue: Catalogue, api: ApiState): SwingEntry[] {
  const unit = (fix: string) => catalogue.units[fix] ?? "";
  const defaultId = catalogue.defaultSwing ?? catalogue.swings[0]?.id ?? null;
  const samples = catalogue.swings
    .map(
      (s): SwingEntry => ({
        key: `${SAMPLE_KEY}${s.id}`,
        id: s.id,
        origin: "sample",
        label: s.label,
        fault: null,
        isDefault: s.id === defaultId,
        swingFile: s.swing,
        coachFile: s.coach,
        wristFile: s.wristSeries,
        fixes: catalogue.fixes
          .filter((id) => id in s.fixes)
          .map((id) => {
            const f = s.fixes[id];
            return { id, unit: unit(id), amount: f.amount, flagged: f.flagged, file: f.file, unavailable: f.error };
          }),
      }),
    )
    .sort((a, b) => Number(b.isDefault) - Number(a.isDefault));
  const live =
    api.status === "online"
      ? api.swings.map(
          (s): SwingEntry => ({
            key: `${LIVE_KEY}${s.id}`,
            id: s.id,
            origin: "api",
            // Judges see "Uploaded swing", not a hash id; the picker shows the id in its small mono line.
            label: s.label ? `Uploaded swing · labelled ${words(s.label)}` : "Uploaded swing",
            fault: s.label,
            isDefault: false,
            swingFile: null,
            coachFile: null,
            wristFile: null,
            fixes: catalogue.fixes
              .filter((fix) => fix in catalogue.demoAmounts)
              .map((fix) => ({
                id: fix,
                amount: catalogue.demoAmounts[fix],
                unit: unit(fix),
                flagged: false,
                file: null,
                unavailable: null,
              })),
          }),
        )
      : [];
  return [...samples, ...live];
}

/** The coach's size for a fix: the ghost fix's `ghost_fix_amount`, else a flagged fault's `fix_amount`. */
function coachAmount(coach: CoachCaption, id: string): number | null {
  if (id === coach.ghostFix && coach.ghostFixAmount !== null) return coach.ghostFixAmount;
  return coach.faults.find((f) => f.fix === id && f.ghostReady && f.fixAmount !== null)?.fixAmount ?? null;
}

/**
 * The fixes to offer once the coach has answered. Saved samples already carry the coach's
 * sizes (their compare files were made with them). Live swings take the ghost fix's size
 * (`ghost_fix_amount`) and each flagged fault's `fix_amount`; the rest stay at demo size. A fix
 * with no demo size (COACH_ONLY_FIXES: firm_wrist, #80) joins only when the coach names it with
 * its size, so a sensor swing's firm-wrist ghost shows and no other swing changes.
 */
export function fixOptionsFor(entry: SwingEntry, coach: CoachCaption | null): FixOption[] {
  if (entry.origin === "sample" || !coach) return entry.fixes;
  const listed = entry.fixes.map((fix) => {
    const amount = coachAmount(coach, fix.id);
    return amount === null ? fix : { ...fix, amount, flagged: true };
  });
  const coachOnly = Object.entries(COACH_ONLY_FIXES).flatMap(([id, unit]): FixOption[] => {
    const amount = listed.some((f) => f.id === id) ? null : coachAmount(coach, id);
    return amount === null ? [] : [{ id, amount, unit, flagged: true, file: null, unavailable: null }];
  });
  return [...listed, ...coachOnly];
}

/**
 * The fix the coach starts the ghost on: its ghost_fix (#28), else (older coach files) the
 * worst fault physics can fix on this swing. Null when the coach found none it can show.
 */
export function coachPickFix(fixes: FixOption[], coach: CoachCaption | null): FixOption | null {
  const usable = fixes.filter((f) => f.unavailable === null);
  const byId = (id: string | null | undefined) => usable.find((f) => f.id === id);
  return byId(coach?.ghostFix) ?? (coach?.faults ?? []).map((f) => byId(f.fix)).find((f) => f !== undefined) ?? null;
}

export function loadSwingFor(entry: SwingEntry, attempt: number): Promise<LoadedSwing> {
  return cached(`swing:${entry.key}:${attempt}`, () =>
    entry.origin === "sample" && entry.swingFile
      ? getJson(`${SAMPLES_DIR}/${entry.swingFile}`, (v) => loadSwing(v))
      : getJson(`${API}/swings/${encodeURIComponent(entry.id)}`, (v) => loadSwing(v), {
          signal: AbortSignal.timeout(API_TIMEOUT_MS),
        }),
  );
}

/**
 * The swing's forearm-sensor series (services/wrist), or null when it has none, so the Wrist
 * sensor panel stays hidden. Saved samples name a wrist_series.json in the catalogue
 * (`wristSeries`). Live swings have no source yet: the API doesn't serve wrist data.
 */
export function loadWristFor(entry: SwingEntry, attempt: number): Promise<WristSeries | null> {
  return cached(`wrist:${entry.key}:${attempt}`, async () =>
    entry.wristFile ? getJson(`${SAMPLES_DIR}/${entry.wristFile}`, (v) => parseWristSeries(v, entry.id)) : null,
  );
}

/** Saved samples: the coach file made ahead of time. Live swings: Dev's coach route. */
export function loadCoachFor(entry: SwingEntry, attempt: number): Promise<CoachCaption> {
  return cached(`coach:${entry.key}:${attempt}`, () =>
    entry.origin === "sample" && entry.coachFile
      ? getJson(`${SAMPLES_DIR}/${entry.coachFile}`, parseCoach)
      : postJson(`${API}/coach/${encodeURIComponent(entry.id)}`, {}, parseCoach),
  );
}

/**
 * The coach's cue as speech (`GET /api/coach/{id}/voice`, Henoch's #60), or null. Never rejects:
 * a 404 (no voice route yet, or a swing the service doesn't know), any error, a timeout or a bad
 * answer all mean "keep the plain caption", without a message. A voice with audio is kept until
 * the page reloads (the same promise, so coming back to the caption shows it at once). Null, or a
 * voice without audio, isn't kept, so the next ask (e.g. once the service is up, or has its TTS
 * key) tries again. Only live swings ask (ghost-demo.tsx).
 */
export function loadVoiceFor(entry: SwingEntry): Promise<CoachVoice | null> {
  return cached(
    `voice:${entry.key}`,
    () =>
      getJson(`${API}/coach/${encodeURIComponent(entry.id)}/voice`, parseVoice, {
        signal: AbortSignal.timeout(VOICE_TIMEOUT_MS),
      }).catch(() => null),
    (voice) => voice !== null && voice.audioUrl !== null,
  );
}

/**
 * One reference layer for a live swing, or why there is none. Never rejects: a 404 or 422 is the
 * service saying it has no such layer for this swing (its words become the reason), and a failure to
 * reach it, or an answer that doesn't parse, is a reason too. Only a ready layer is kept, so the next
 * look at the swing asks again.
 */
async function getLayer<T>(url: string, parse: (value: unknown) => T): Promise<LayerLoad<T>> {
  let response: Response;
  try {
    response = await fetch(url, { cache: "no-store", signal: AbortSignal.timeout(API_TIMEOUT_MS) });
  } catch {
    return { kind: "none", reason: "The Python service didn't answer." };
  }
  if (!response.ok) {
    const detail = await apiError(response);
    // FastAPI's own 404 for a path it doesn't have: a service from before the reference routes.
    return { kind: "none", reason: detail === "Not Found" ? "This Python service doesn't serve it yet: update it." : detail };
  }
  try {
    return { kind: "ready", value: parse(await response.json()) };
  } catch (error) {
    return { kind: "none", reason: `The service's answer doesn't match the expected format: ${errorMessage(error)}.` };
  }
}

const isReady = (layer: LayerLoad<unknown>) => layer.kind === "ready";

/** The reference drawn at this swing's size (GET /reference/swing/<id>). Live swings only: null for samples. */
export function loadReferenceFor(entry: SwingEntry, attempt: number): Promise<LayerLoad<ReferenceLayer>> | null {
  if (entry.origin !== "api") return null;
  return cached(
    `reference:${entry.key}:${attempt}`,
    () => getLayer(`${API}/reference/swing/${encodeURIComponent(entry.id)}`, parseReference),
    isReady,
  );
}

/** PRO SHAPE's pose at each phase mark on this swing (GET /pro_shape/<id>?group=). Live swings only. */
export function loadProShapeFor(
  entry: SwingEntry,
  group: CompareWith,
  attempt: number,
): Promise<LayerLoad<ProShapeLayer>> | null {
  if (entry.origin !== "api") return null;
  return cached(
    `pro:${entry.key}:${group}:${attempt}`,
    () => getLayer(`${API}/pro_shape/${encodeURIComponent(entry.id)}?group=${group}`, parseProShape),
    isReady,
  );
}

export function loadCompareFor(entry: SwingEntry, fix: FixOption, attempt: number): Promise<CompareResult> {
  return cached(`compare:${entry.key}:${fix.id}:${fix.amount}:${attempt}`, async () => {
    if (fix.unavailable) throw new Error(fix.unavailable);
    const result =
      entry.origin === "sample" && fix.file
        ? await getJson(`${SAMPLES_DIR}/${fix.file}`, parseCompare)
        : await postJson(`${API}/compare/${encodeURIComponent(entry.id)}`, { fix: fix.id, amount: fix.amount }, parseCompare);
    if (result.fix.id !== fix.id) throw new Error(`Asked for ${fix.id} but got ${result.fix.id}.`);
    return result;
  });
}
