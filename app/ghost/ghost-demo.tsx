"use client";

// The /ghost demo flow: 1 pick a swing, 2 the coach's call, 3 the ghost makes the fix,
// 4 both PREDICTED ball paths on the court. Owns which swing, step and fix are shown;
// data comes from sources.ts (live service or saved samples), the 3D view from ghost-stage.tsx.
// /ghost?swing=<id> opens on that swing at the coach's call (how /upload shows a new swing).

import { useEffect, useMemo, useRef, useState } from "react";
import { useSearchParams } from "next/navigation";
import { ArrowLeft, ArrowRight, CircleAlert, RotateCcw } from "lucide-react";
import { Tag } from "@/components/ghost/blocks";
import { Button } from "@/components/ui/button";
import { AskCoach } from "@/lib/integrations/voice/ask-coach";
import { cn } from "@/lib/utils";
import "./swing-view.css";
import { askCoachTools, type AskCoachData } from "./ask-coach-tools";
import { CoachCaptionBar, noFaultInWhatWasChecked, type CaptionState } from "./coach-caption";
import { CoachDetails } from "./coach-details";
import {
  fixName,
  formatValue,
  OUTCOME_WORDS,
  sameBallPath,
  swingCoordinates,
  type BallPath,
  type Catalogue,
} from "./compare";
import { BallChanges, BodyChanges } from "./delta-panel";
import { FixPicker } from "./fix-picker";
import { GhostStage, type StageLayers, type StageStatus } from "./ghost-stage";
import { LayerControls, type LayerStatus } from "./layer-controls";
import { look } from "./look";
import { PredictionPanel } from "./prediction-panel";
import {
  COMPARE_WITH,
  placeProShape,
  placeReference,
  prosWords,
  type CompareWith,
  type LayerLoad,
  type Placed,
  type ProShapeLayer,
  type ReferenceLayer,
} from "./reference";
import { BallPathsKey, SceneLegend } from "./scene-legend";
import type { BallPathView, CameraView } from "./skeleton-scene";
import {
  buildEntries,
  checkApi,
  coachPickFix,
  fixOptionsFor,
  resolveSelection,
  loadCatalogue,
  loadCoachFor,
  loadVoiceFor,
  loadCompareFor,
  loadProShapeFor,
  loadReferenceFor,
  loadSwingFor,
  loadWristFor,
  type ApiState,
  type FixOption,
} from "./sources";
import { StateCard } from "./state-card";
import { ON_OFF, STORED, useStoredChoice } from "./stored-choice";
import type { SwingCoordinates } from "./swing";
import { SwingPicker, type CatalogueState } from "./swing-picker";
import { useAsync, type Async } from "./use-async";
import { ValidationBadge } from "./validation-badge";
import { WristSensorPanel } from "./wrist-panel";

const STEPS = [
  {
    id: "swing",
    title: "Pick a swing",
    short: "Swing",
    heading: "Pick a swing",
    intro: "One swing, filmed in slow motion and turned into a 3D skeleton.",
    next: null,
  },
  {
    id: "coach",
    title: "Coach's call",
    short: "Call",
    heading: "The coach's call",
    intro: "Code measured the swing. The coach names the one fix that matters most.",
    next: "Show the ghost",
  },
  {
    id: "ghost",
    title: "The ghost",
    short: "Ghost",
    heading: "Your ghost makes the fix",
    intro: "Orange is the swing you played. Cyan is the same swing with one fix applied by physics.",
    next: "Show the court",
  },
  {
    id: "court",
    title: "On court",
    short: "Court",
    heading: "Where the ball goes",
    intro: "Ball paths are PREDICTED from the estimated racket speed. There is no real ball.",
    next: "Try another swing",
  },
] as const;
type Step = (typeof STEPS)[number]["id"];

function ballView(ball: BallPath, who: string): BallPathView {
  return {
    points: ball.points,
    bounces: ball.bounces,
    landing: ball.landing,
    label: `PREDICTED · ${who} · ${OUTCOME_WORDS[ball.outcome]}`,
  };
}

function errorText(error: unknown): string {
  return error instanceof Error ? error.message : String(error);
}

/** A reference layer for the switches, and what to draw once it's ready and lined up with the view. */
type LayerView<T, D> = { status: LayerStatus; layer: T | null; drawn: D | null };

/**
 * `name` says which layer a reason is about when the reason doesn't (the service's own reasons do).
 * `place` is null while the swing it goes on isn't on screen yet.
 */
function viewLayer<T, D>(
  name: string,
  load: Async<LayerLoad<T>>,
  place: ((layer: T) => Placed<D>) | null,
): LayerView<T, D> {
  const none = (reason: string): LayerStatus => ({
    kind: "none",
    reason: reason.toLowerCase().includes(name.toLowerCase()) ? reason : `${name}: ${reason.charAt(0).toLowerCase()}${reason.slice(1)}`,
  });
  if (load.status === "idle" || load.status === "loading") return { status: { kind: "loading" }, layer: null, drawn: null };
  if (load.status === "error") return { status: none(load.message), layer: null, drawn: null };
  if (load.value.kind === "none") return { status: none(load.value.reason), layer: null, drawn: null };
  const layer = load.value.value;
  if (!place) return { status: { kind: "loading" }, layer, drawn: null };
  const placed = place(layer);
  return placed.kind === "ready"
    ? { status: { kind: "ready" }, layer, drawn: placed.value }
    : { status: none(placed.reason), layer, drawn: null };
}

/** Reads ?swing=<id>. page.tsx wraps this in Suspense, as useSearchParams needs when prerendering. */
export function GhostDemoFromUrl() {
  const requested = useSearchParams().get("swing")?.trim() || null;
  // Keyed, so a new ?swing= starts the flow fresh (and re-reads the live list) even when Next
  // kept this page alive in the background.
  return <GhostDemo key={requested ?? ""} requestedSwing={requested} />;
}

export function GhostDemo({ requestedSwing }: { requestedSwing: string | null }) {
  const [step, setStep] = useState<Step>(requestedSwing ? "coach" : "swing");
  const [selectedKey, setSelectedKey] = useState<string | null>(null);
  const [chosenFix, setChosenFix] = useState<string | null>(null);
  const [view, setView] = useState<CameraView>("player");
  // One retry counter per request, so Try again refetches only what failed.
  const [swingAttempt, setSwingAttempt] = useState(0);
  const [coachAttempt, setCoachAttempt] = useState(0);
  const [compareAttempt, setCompareAttempt] = useState(0);
  const [wristAttempt, setWristAttempt] = useState(0);
  const [catalogueAttempt, setCatalogueAttempt] = useState(0);
  // Remembered in this browser: the reference layers' switches and "Compare me with" for PRO SHAPE.
  const [compareWith, setCompareWith] = useStoredChoice<CompareWith>(STORED.compareWith, COMPARE_WITH, "all");
  const [referenceOn, setReferenceOn] = useStoredChoice(STORED.referenceLayer, ON_OFF, "on");
  const [proShapeOn, setProShapeOn] = useStoredChoice(STORED.proShapeLayer, ON_OFF, "off");
  const [catalogue, setCatalogue] = useState<Async<Catalogue>>({ status: "loading" });
  const [apiAttempt, setApiAttempt] = useState(0);
  const [api, setApi] = useState<ApiState>({ status: "checking" });

  const headingRef = useRef<HTMLHeadingElement>(null);
  const focusHeading = useRef(false);

  // App-wide data loads after mount, so nothing is fetched while the page is prerendered.
  useEffect(() => {
    let live = true;
    loadCatalogue(catalogueAttempt).then(
      (value) => live && setCatalogue({ status: "ready", value }),
      (error: unknown) => live && setCatalogue({ status: "error", message: errorText(error) }),
    );
    return () => {
      live = false;
    };
  }, [catalogueAttempt]);

  useEffect(() => {
    let live = true;
    checkApi().then((state) => live && setApi(state));
    return () => {
      live = false;
    };
  }, [apiAttempt]);

  useEffect(() => {
    if (!focusHeading.current) return;
    focusHeading.current = false;
    headingRef.current?.focus();
  }, [step]);

  const entries = useMemo(
    () => (catalogue.status === "ready" ? buildEntries(catalogue.value, api) : []),
    [catalogue, api],
  );
  const demoEntry = useMemo(() => entries.find((e) => e.isDefault) ?? null, [entries]);
  // The linked swing (?swing=) or the demo swing only while nothing is picked; never a silent
  // switch away from a picked swing.
  const selection = useMemo(
    () =>
      resolveSelection(
        entries,
        selectedKey,
        { samples: catalogue.status === "ready", live: api.status !== "checking" },
        requestedSwing,
      ),
    [entries, selectedKey, catalogue.status, api.status, requestedSwing],
  );
  const entry = selection.entry;
  // The linked swing isn't in either list: say which one and offer a re-check of the live list.
  const missing =
    selection.gone && selectedKey === null && requestedSwing !== null
      ? { id: requestedSwing, offline: api.status === "offline", onRetry: retryApi }
      : null;

  // Per swing: the swing itself, the coach's verdict and the ghost for the active fix.
  const swingPromise = useMemo(() => (entry ? loadSwingFor(entry, swingAttempt) : null), [entry, swingAttempt]);
  const coachPromise = useMemo(() => (entry ? loadCoachFor(entry, coachAttempt) : null), [entry, coachAttempt]);
  const swing = useAsync(swingPromise);
  const coach = useAsync(coachPromise);
  // Forearm-sensor series, only for swings that have one (null hides the Wrist sensor panel).
  const wristPromise = useMemo(() => (entry ? loadWristFor(entry, wristAttempt) : null), [entry, wristAttempt]);
  const wrist = useAsync(wristPromise);
  const coachCaption = coach.status === "ready" ? coach.value : null;
  const coachSettled = coach.status === "ready" || coach.status === "error";
  const faults = useMemo(() => coachCaption?.faults ?? [], [coachCaption]);
  const fixes = useMemo(() => (entry ? fixOptionsFor(entry, coachCaption) : []), [entry, coachCaption]);

  const coachPick = useMemo(() => coachPickFix(fixes, coachCaption), [fixes, coachCaption]);

  const activeFix = useMemo<FixOption | null>(() => {
    const usable = fixes.filter((f) => f.unavailable === null);
    const chosen = usable.find((f) => f.id === chosenFix);
    if (chosen) return chosen;
    if (!coachSettled) return null; // wait for the coach so the ghost doesn't switch under you
    return coachPick ?? usable[0] ?? null;
  }, [fixes, chosenFix, coachSettled, coachPick]);

  const comparePromise = useMemo(
    () => (entry && activeFix ? loadCompareFor(entry, activeFix, compareAttempt) : null),
    [entry, activeFix, compareAttempt],
  );
  const compareState = useAsync(comparePromise);
  const compare = compareState.status === "ready" ? compareState.value : null;

  // "Ask the coach" tools read the latest loaded data for this swing, as the screen shows it.
  const askData = useRef<AskCoachData | null>(null);
  useEffect(() => {
    askData.current = entry ? { entry, caption: coachCaption, fixes, activeFix, compare } : null;
  });
  const askTools = useMemo(
    () =>
      askCoachTools(() => {
        if (!askData.current) throw new Error("No swing is loaded.");
        return askData.current;
      }),
    [],
  );

  const showGhost = step === "ghost" || step === "court";
  const onCourt = step === "court";
  const samePath = compare ? sameBallPath(compare.you.ball, compare.ghost.ball) : false;
  const you = compare?.you.swing ?? (swing.status === "ready" ? swing.value : null);
  // Follows where `you` comes from: compare's swings use its coordinateSystem ("court" = draw as
  // given); the raw swing shown before a compare loads is always a hip-centred pipeline skeleton.
  const coordinates = useMemo<SwingCoordinates>(
    () => (compare ? swingCoordinates(compare, onCourt) : { system: "hip-centred", youWrist: null }),
    [compare, onCourt],
  );
  // The reference layers (live swings only): REFERENCE beside you and PRO SHAPE's poses, both made by the
  // service in the swing file's axes and lined up here with the swing on screen (reference.ts).
  const referencePromise = useMemo(() => (entry ? loadReferenceFor(entry, swingAttempt) : null), [entry, swingAttempt]);
  const proShapePromise = useMemo(
    () => (entry ? loadProShapeFor(entry, compareWith, swingAttempt) : null),
    [entry, compareWith, swingAttempt],
  );
  const referenceLoad = useAsync(referencePromise);
  const proShapeLoad = useAsync(proShapePromise);
  const rawSwing = swing.status === "ready" ? swing.value : null;
  const referenceView = useMemo(
    () =>
      viewLayer(
        "Reference",
        referenceLoad,
        rawSwing && you ? (layer: ReferenceLayer) => placeReference(layer, rawSwing, you) : null,
      ),
    [referenceLoad, rawSwing, you],
  );
  const proShapeView = useMemo(
    () =>
      viewLayer(
        "PRO SHAPE",
        proShapeLoad,
        rawSwing && you ? (layer: ProShapeLayer) => placeProShape(layer, rawSwing, you) : null,
      ),
    [proShapeLoad, rawSwing, you],
  );
  const stageLayers = useMemo<StageLayers | null>(() => {
    const reference = referenceOn === "on" ? referenceView.drawn : null;
    const proShape = proShapeOn === "on" ? proShapeView.drawn : null;
    return reference || proShape ? { reference, proShape } : null;
  }, [referenceOn, proShapeOn, referenceView.drawn, proShapeView.drawn]);

  const balls = useMemo(() => {
    if (!onCourt || !compare) return null;
    // Identical paths: draw one, and the legend says why (the fix moved only the body, or no correction).
    return samePath
      ? { you: ballView(compare.you.ball, "you and ghost"), ghost: null }
      : { you: ballView(compare.you.ball, "you"), ghost: ballView(compare.ghost.ball, "ghost") };
  }, [onCourt, compare, samePath]);

  // The coach's cue as speech (#60), for live swings only: saved samples never call the voice
  // route. Asked for only on a step that shows the caption (the coach's call onwards), once the
  // coach has answered and the live service is online. It can take seconds; the plain caption
  // shows meanwhile, and stays if there's no voice (null). Only a voice with audio is kept, so
  // coming back without one asks again. No fault found in what was checked: never asked for,
  // because the caption shows only what was checked there, with no voice.
  const voiceWanted =
    entry?.origin === "api" &&
    step !== "swing" &&
    coachCaption !== null &&
    !noFaultInWhatWasChecked(coachCaption) &&
    api.status === "online";
  const voicePromise = useMemo(() => (entry && voiceWanted ? loadVoiceFor(entry) : null), [entry, voiceWanted]);
  const voice = useAsync(voicePromise);

  // Physics' chain from body to ball (compare `fix.explain`), under the cue on the coach's call.
  // Only for the fix the coach's top fault names, so it always explains the cue on screen; never
  // when physics made no correction.
  const coachExplain =
    step === "coach" && compare && !compare.noCorrection && coachCaption?.fault?.fix === compare.fix.id
      ? compare.fix.explain
      : null;

  const caption: CaptionState =
    coach.status === "ready"
      ? { kind: "ready", caption: coach.value, voice: voice.status === "ready" ? voice.value : null }
      : coach.status === "error"
        ? { kind: "error", message: coach.message, onRetry: () => setCoachAttempt((n) => n + 1) }
        : { kind: "loading" };

  const stageStatus: StageStatus = you
    ? null
    : swing.status === "error"
      ? { kind: "error", message: swing.message, onRetry: () => setSwingAttempt((n) => n + 1) }
      : { kind: "loading", message: "Loading swing…" };

  const catalogueState: CatalogueState =
    catalogue.status === "error"
      ? { status: "error", message: catalogue.message, onRetry: retryCatalogue }
      : catalogue.status === "ready"
        ? { status: "ready" }
        : { status: "loading" };

  function goTo(next: Step) {
    focusHeading.current = true;
    setStep(next);
    setView(next === "court" ? "court" : "player");
  }

  function pickSwing(key: string) {
    if (key !== entry?.key) setChosenFix(null);
    setSelectedKey(key);
    goTo("coach");
  }

  /** After a picked swing is gone: the user chooses the demo swing (or the list), never automatically. */
  function leaveGoneSwing() {
    if (demoEntry) {
      pickSwing(demoEntry.key);
    } else {
      setSelectedKey(null);
      goTo("swing");
    }
  }

  function retryCatalogue() {
    setCatalogue({ status: "loading" });
    setCatalogueAttempt((n) => n + 1);
  }

  function retryApi() {
    setApi({ status: "checking" });
    setApiAttempt((n) => n + 1);
  }

  const index = STEPS.findIndex((s) => s.id === step);
  const meta = STEPS[index];

  return (
    <div className="ghost-swing flex flex-col gap-5 sm:gap-6">
      <StepNav step={step} canAdvance={entry !== null} onGo={goTo} />

      <div className="flex flex-wrap items-end justify-between gap-x-10 gap-y-4">
        <div className="flex min-w-0 flex-col gap-2">
          <h2
            ref={headingRef}
            tabIndex={-1}
            className="ghost-swing-display text-[30px] leading-[1.08] text-balance outline-none sm:text-[40px]"
          >
            {meta.heading}
          </h2>
          <p className="max-w-2xl text-[15px] leading-relaxed text-pretty text-(--soft)">{meta.intro}</p>
        </div>
        {step !== "swing" && entry && (
          <div className="flex w-full items-center gap-2 sm:w-auto">
            <Button variant="outline" onClick={() => goTo(STEPS[index - 1].id)}>
              <ArrowLeft data-icon="inline-start" />
              Back
            </Button>
            {meta.next && (
              <Button className="ml-auto" onClick={() => goTo(step === "court" ? "swing" : STEPS[index + 1].id)}>
                {meta.next}
                <ArrowRight data-icon="inline-end" />
              </Button>
            )}
          </div>
        )}
      </div>

      {step === "swing" ? (
        <>
          {selection.gone && <SwingGone hasDemo={demoEntry !== null} onLeave={leaveGoneSwing} missing={missing} />}
          <SwingPicker
            catalogue={catalogueState}
            entries={entries}
            api={api}
            selectedKey={entry?.key ?? null}
            onPick={pickSwing}
            onRetryApi={retryApi}
          />
        </>
      ) : !entry ? (
        selection.gone ? (
          <SwingGone hasDemo={demoEntry !== null} onLeave={leaveGoneSwing} missing={missing} />
        ) : catalogue.status === "error" ? (
          // Reachable when a ?swing= link opens on this step: without the catalogue there are no swings.
          <StateCard
            tone="error"
            role="alert"
            actions={
              <Button variant="outline" onClick={retryCatalogue}>
                <RotateCcw data-icon="inline-start" />
                Try again
              </Button>
            }
          >
            <p>The swings couldn&apos;t load: {catalogue.message}</p>
          </StateCard>
        ) : (
          // As tall as the stage that replaces it, so the page doesn't jump when the swing arrives.
          <StateCard tone="loading" role="status" className={cn("justify-center", look.stageView, look.stageWide)}>
            Loading swings…
          </StateCard>
        )
      ) : (
        <>
          {/* Which swing this is, right above the stage. */}
          <p className="-mb-2 flex min-w-0 flex-wrap items-baseline gap-x-2.5 gap-y-1 text-[13px] text-muted-foreground sm:-mb-3">
            <Tag tone={entry.origin === "api" ? "plain" : "soft"}>{entry.origin === "api" ? "Live" : "Sample"}</Tag>
            <span className="min-w-0">{entry.label}</span>
          </p>

          <GhostStage
            you={you}
            ghost={showGhost && compare ? compare.ghost.swing : null}
            balls={balls}
            coordinates={coordinates}
            hand={compare?.hand ?? null}
            view={view}
            onViewChange={setView}
            status={stageStatus}
            legend={
              <>
                <SceneLegend
                  ghost={
                    showGhost && compare
                      ? {
                          label: compare.noCorrection
                            ? "no correction: your swing unchanged"
                            : `${fixName(compare.fix.id).toLowerCase()} ${formatValue(compare.fix.amount, compare.fix.unit)}`,
                          mock: !compare.ghostIsReal,
                          aim: compare.aim,
                        }
                      : null
                  }
                  monoDepth={you?.source === "mono"}
                  reference={
                    stageLayers?.reference && referenceView.layer
                      ? {
                          shownAs: referenceView.layer.shownAs,
                          playerId: referenceView.layer.playerId,
                          mock: referenceView.layer.mock,
                        }
                      : null
                  }
                  proShape={
                    stageLayers?.proShape && proShapeView.layer
                      ? {
                          pros: prosWords(proShapeView.layer.group),
                          status: proShapeView.layer.status,
                          groupNote: proShapeView.layer.groupNote,
                        }
                      : null
                  }
                />
                {onCourt && (
                  // Phones: the court note (over the view from md up, below) as a line in the key's row under the
                  // view, so its caveat is never lost and no court line runs through it.
                  <p className={cn(look.label, "text-balance text-muted-foreground md:hidden")}>
                    Court <span className="whitespace-nowrap">6.40 × 9.75 m</span>
                    {coordinates.system === "court"
                      ? " · player where physics placed them"
                      : " · player placed with the hitting hand over the ball's assumed start (display only)"}
                  </p>
                )}
              </>
            }
            call={
              <div className="flex flex-col gap-5">
                {/* Keyed by swing, so a new swing never keeps the last one's clip playing. */}
                <CoachCaptionBar
                  key={entry.key}
                  state={caption}
                  size={step === "coach" ? "large" : "compact"}
                  explain={coachExplain}
                />
                {/* On court: what each PREDICTED path does, beside the view so nothing covers the court. */}
                {onCourt && compare && (
                  <div className="flex flex-col gap-4 border-t pt-5">
                    <BallPathsKey
                      balls={{ you: compare.you.ball, ghost: compare.ghost.ball, same: samePath, noCorrection: compare.noCorrection }}
                    />
                    {compare.validation && <ValidationBadge validation={compare.validation} />}
                  </div>
                )}
              </div>
            }
            layers={stageLayers}
            // The ghost step opens with the ghost beside the player, where it's easiest to see; the court step stays
            // overlaid. The toggle still switches, and the viewer's own choice then holds across steps.
            sideBySideByDefault={step === "ghost"}
            layerControls={
              entry.origin === "api" ? (
                <LayerControls
                  reference={referenceView.status}
                  proShape={proShapeView.status}
                  proLayer={proShapeView.layer}
                  showReference={referenceOn === "on"}
                  showProShape={proShapeOn === "on"}
                  onReference={(on) => setReferenceOn(on ? "on" : "off")}
                  onProShape={(on) => setProShapeOn(on ? "on" : "off")}
                  compareWith={compareWith}
                  onCompareWith={setCompareWith}
                />
              ) : undefined
            }
          >
            {onCourt && (
              // On the view's black (like the wall's tags), so a court line never runs through the words. The size
              // stays on one line; where physics placed the player is said from xl up, where there's room. Below md
              // the same words are a line under the view instead (in the key's row, above).
              <p
                data-tag-avoid
                className={cn(
                  look.label,
                  "pointer-events-none absolute top-5 right-5 hidden max-w-[38%] bg-(--media) px-1.5 py-0.5 text-right text-balance text-muted-foreground md:block",
                )}
              >
                Court <span className="whitespace-nowrap">6.40 × 9.75 m</span>
                {coordinates.system === "court" ? (
                  <span className="hidden xl:inline"> · player where physics placed them</span>
                ) : (
                  " · player placed with the hitting hand over the ball's assumed start (display only)"
                )}
              </p>
            )}
          </GhostStage>

          {/* The fix picker comes after the stage, so the 3D replay is on the first screen. */}
          {showGhost && (
            <div className="flex flex-col gap-2 border-t pt-4">
              <FixPicker
                fixes={fixes}
                selected={activeFix?.id ?? null}
                loading={compareState.status === "loading"}
                faults={faults}
                coachPick={coachPick?.id ?? null}
                coached={coachCaption !== null}
                onSelect={setChosenFix}
              />
              <p role="status" className={cn(look.label, "text-muted-foreground empty:hidden")}>
                {compareState.status === "loading" && activeFix ? `Making the ${fixName(activeFix.id).toLowerCase()} ghost…` : ""}
              </p>
              {compareState.status === "error" && (
                <div
                  role="alert"
                  className="flex flex-wrap items-center gap-3 border border-destructive/50 py-2 pr-2 pl-4 text-sm"
                >
                  <CircleAlert aria-hidden className="size-4 shrink-0 text-destructive" />
                  <p className="min-w-0 flex-1">Couldn&apos;t make this ghost: {compareState.message}</p>
                  <Button variant="outline" size="sm" onClick={() => setCompareAttempt((n) => n + 1)}>
                    <RotateCcw data-icon="inline-start" />
                    Try again
                  </Button>
                </div>
              )}
            </div>
          )}

          {step === "coach" && <CoachDetails state={caption} />}
          {/* After the coach's call (this block is every step but Pick a swing); hidden unless the
              agent is configured. Stays mounted across steps, so the conversation carries on. */}
          <AskCoach sessionKey={entry.key} tools={askTools} recheck={apiAttempt} />
          {step === "coach" && (
            <WristSensorPanel
              state={wrist}
              expected={entry.wristFile !== null}
              caption={caption}
              onRetry={() => setWristAttempt((n) => n + 1)}
            />
          )}
          {showGhost && compare && (
            // You versus ghost: one ruled box, Ball and Body side by side on court from lg up.
            <div className={cn("grid border divide-y", onCourt && "lg:grid-cols-2 lg:divide-x lg:divide-y-0")}>
              {onCourt && <BallChanges compare={compare} samePath={samePath} />}
              <BodyChanges
                compare={compare}
                flagged={faults.some((f) => f.fix === compare.fix.id)}
                coached={coachCaption !== null}
                notJudged={coachCaption?.notJudged ?? []}
              />
            </div>
          )}
          {you && <PredictionPanel you={you} compare={compare} />}
        </>
      )}
    </div>
  );
}

/**
 * A picked swing dropped out of the list, or the ?swing= one (`missing`) isn't in it. Says so
 * instead of switching swings behind the user's back.
 */
function SwingGone({
  hasDemo,
  onLeave,
  missing,
}: {
  hasDemo: boolean;
  onLeave: () => void;
  missing: { id: string; offline: boolean; onRetry: () => void } | null;
}) {
  return (
    <StateCard
      tone="error"
      role="alert"
      actions={
        <>
          {missing && (
            <Button variant="outline" onClick={missing.onRetry}>
              <RotateCcw data-icon="inline-start" />
              Check again
            </Button>
          )}
          <Button variant="outline" onClick={onLeave}>
            <ArrowLeft data-icon="inline-start" />
            {hasDemo ? "Back to the demo swing" : "Pick a swing"}
          </Button>
        </>
      }
    >
      {missing ? (
        <p>
          Swing <span className="font-mono break-all">{missing.id}</span> isn&apos;t in the list.{" "}
          {missing.offline
            ? "The live Python service isn't answering, so only the saved samples are listed."
            : "The live Python service doesn't list it, so the link may be out of date."}
        </p>
      ) : (
        <p>That swing isn&apos;t available any more.</p>
      )}
    </StateCard>
  );
}

/** The step bar: the four steps as numbered mono labels on a hairline, the current one lit and underlined. */
function StepNav({ step, canAdvance, onGo }: { step: Step; canAdvance: boolean; onGo: (step: Step) => void }) {
  const current = STEPS.findIndex((s) => s.id === step);
  const segment = 100 / STEPS.length;
  return (
    <nav aria-label="Demo steps" className="relative border-b">
      <ol className="grid grid-cols-4">
        {STEPS.map((s, i) => {
          const isCurrent = i === current;
          return (
            <li key={s.id} className="flex min-w-0">
              <button
                type="button"
                onClick={() => onGo(s.id)}
                disabled={i > 0 && !canAdvance && !isCurrent}
                aria-current={isCurrent ? "step" : undefined}
                className={cn(
                  look.label,
                  "flex min-h-11 w-full min-w-0 flex-col items-start justify-center gap-0.5 py-2 pr-2 text-left text-[9.5px] tracking-[0.12em] transition-colors sm:flex-row sm:items-center sm:justify-start sm:gap-3 sm:text-[10.5px] sm:tracking-[0.2em]",
                  "disabled:cursor-not-allowed disabled:opacity-40",
                  isCurrent ? "text-foreground" : i < current ? "text-(--soft) hover:text-foreground" : "text-muted-foreground hover:text-foreground",
                )}
              >
                <span className="tabular-nums opacity-60">{String(i + 1).padStart(2, "0")}</span>
                {/* One short word on phones so the four steps sit on even rows; the full title from sm up (and
                    always for screen readers). */}
                <span aria-hidden className="sm:hidden">
                  {s.short}
                </span>
                <span className="sr-only sm:not-sr-only">{s.title}</span>
              </button>
            </li>
          );
        })}
      </ol>
      <span
        aria-hidden
        className="absolute -bottom-px h-px bg-foreground motion-safe:transition-[left] motion-safe:duration-300"
        style={{ left: `${current * segment}%`, width: `${segment}%` }}
      />
    </nav>
  );
}
