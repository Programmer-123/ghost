"use client";

// The 3D stage: your swing (orange), optionally the ghost (cyan) aligned at contact, optionally
// both PREDICTED ball paths, and optionally the reference layers (violet: REFERENCE and PRO SHAPE).
// Owns the playback clock and camera buttons; what to show comes from the demo flow
// (ghost-demo.tsx). The three.js scene is loaded on demand.

import { useEffect, useMemo, useRef, useState, type ChangeEvent, type CSSProperties, type ReactNode } from "react";
import {
  CircleAlert,
  Columns2,
  Crosshair,
  Grid3x3,
  Layers,
  LoaderCircle,
  Pause,
  PersonStanding,
  Play,
  RotateCcw,
  Turtle,
} from "lucide-react";
import { Button } from "@/components/ui/button";
import { cn } from "@/lib/utils";
import { GHOST_COLOUR, REFERENCE_COLOUR, YOU_COLOUR } from "./colours";
import { JointLegend } from "./joint-legend";
import { look } from "./look";
import { fadedJointsAt, jointWords, summariseGuesses } from "./provenance";
import { proPoseAt, type ProPoseOnView } from "./reference";
import type { BallPathView, CameraView, ReplayLayout, SkeletonScene } from "./skeleton-scene";
import {
  buildTimeline,
  frameIndexAt,
  samplePose,
  type Hand,
  type LoadedSwing,
  type SwingCoordinates,
  type Timeline,
} from "./swing";
import { motionAt } from "./swing-motion";

const SLOW_MO = 0.25;
const LOOP_HOLD_S = 0.3; // real seconds the last frame stays up before the replay loops
const THUMB_PX = 16; // the range thumb's hit width (swing-view.css), used to line the contact mark up with it

export type StageStatus =
  | { kind: "loading"; message: string }
  | { kind: "error"; message: string; onRetry: () => void }
  | null;

type StageLayout = {
  you: LoadedSwing;
  ghost: LoadedSwing | null;
  /** The hitting hand, for the wrist path drawn behind each figure. Null: not recorded, so no path. */
  hand: Hand | null;
  timeline: Timeline;
  scene: ReplayLayout;
};

/** The reference layers to draw, both already in the coordinates `you` is drawn in. Null hides one. */
export type StageLayers = {
  /** REFERENCE: another player's swing at your size, playing in step with yours. */
  reference: LoadedSwing | null;
  /** PRO SHAPE: one pose per phase mark, at its time on the shared timeline. */
  proShape: ProPoseOnView[] | null;
};

function errorMessage(error: unknown): string {
  return error instanceof Error ? error.message : String(error);
}

function formatTau(tau: number, step: number): string {
  if (Math.abs(tau) < step / 2) return "Contact";
  const ms = Math.round(Math.abs(tau) * 1000);
  return tau < 0 ? `${ms} ms before contact` : `${ms} ms after contact`;
}

export function GhostStage({
  you,
  ghost,
  balls,
  coordinates,
  hand = null,
  view,
  onViewChange,
  status,
  legend,
  call,
  layers = null,
  layerControls,
  sideBySideByDefault = false,
  children,
}: {
  you: LoadedSwing | null;
  /** Null hides the ghost. */
  ghost: LoadedSwing | null;
  /** Null hides the ball paths; ghost null draws one shared path. */
  balls: { you: BallPathView; ghost: BallPathView | null } | null;
  /** How the swings sit on the court: hip-centred (turned and placed) or court (drawn as given). */
  coordinates: SwingCoordinates;
  /**
   * The hitting hand when the swing file doesn't record it (physics' compare result does). Only
   * picks which wrist's path is drawn behind each figure; with neither, no path is drawn.
   */
  hand?: Hand | null;
  view: CameraView;
  onViewChange: (view: CameraView) => void;
  /** Covers the view while the swing loads or fails. */
  status: StageStatus;
  /** The key to the view, top left under the view's name. */
  legend?: ReactNode;
  /**
   * The coach's call: in a right-hand column beside the 3D view on wide screens, under it on
   * phones, and never over it, so it can't hide the player or where the ball lands.
   */
  call?: ReactNode;
  /** The reference layers to draw now (only those switched on), or null. */
  layers?: StageLayers | null;
  /** The layer switches, under the playback controls. */
  layerControls?: ReactNode;
  /**
   * How this step opens: the ghost beside the player (true) or overlaid on them (false). Once the viewer presses
   * the toggle, their choice holds instead, across steps, for as long as the stage stays mounted.
   */
  sideBySideByDefault?: boolean;
  /** Other overlays drawn over the view (the court note). */
  children?: ReactNode;
}) {
  const [sceneError, setSceneError] = useState<string | null>(null);
  const [sceneAttempt, setSceneAttempt] = useState(0);
  const [tau, setTau] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [slowMo, setSlowMo] = useState(false);
  // Null until the viewer presses the toggle: until then the step's own default.
  const [sideBySideChoice, setSideBySideChoice] = useState<boolean | null>(null);
  const sideBySide = sideBySideChoice ?? sideBySideByDefault;

  // The animation loop reads these refs so it never restarts on a state change.
  const viewportRef = useRef<HTMLDivElement>(null);
  const sceneRef = useRef<SkeletonScene | null>(null);
  const layoutRef = useRef<StageLayout | null>(null);
  const layersRef = useRef<StageLayers | null>(null);
  const tauRef = useRef(0);
  const playingRef = useRef(false);
  const speedRef = useRef(1);
  const sideBySideRef = useRef(sideBySide);
  const viewRef = useRef<CameraView>(view);

  const layout = useMemo<StageLayout | null>(() => {
    if (!you) return null;
    return {
      you,
      ghost,
      hand: you.hand ?? hand,
      timeline: buildTimeline(ghost ? [you, ghost] : [you]),
      scene: { floor: { you: you.floorY, ghost: ghost?.floorY ?? you.floorY }, coordinates, ballPaths: balls },
    };
  }, [you, ghost, hand, balls, coordinates]);

  useEffect(() => {
    layoutRef.current = layout;
  }, [layout]);

  useEffect(() => {
    layersRef.current = layers;
  }, [layers]);

  useEffect(() => {
    viewRef.current = view;
    sceneRef.current?.setView(view);
  }, [view]);

  useEffect(() => {
    sideBySideRef.current = sideBySide;
    sceneRef.current?.setSideBySide(sideBySide);
  }, [sideBySide]);

  // One scene for the stage. New swings and ball paths are swapped in by the loop, so
  // changing the fix or the step keeps the camera where the viewer left it.
  useEffect(() => {
    const container = viewportRef.current;
    if (!container) return;
    let cancelled = false;
    let frameId = 0;
    let scene: SkeletonScene | null = null;

    import("./skeleton-scene")
      .then(({ SkeletonScene }) => {
        if (cancelled) return;
        const s = new SkeletonScene(container);
        scene = s;
        sceneRef.current = s;
        s.setSideBySide(sideBySideRef.current);
        s.setView(viewRef.current);
        // The PREDICTED tags keep clear of whatever is laid over the view (marked data-tag-avoid).
        s.setTagOverlays(() =>
          Array.from(container.closest("[data-stage-view]")?.querySelectorAll<HTMLElement>("[data-tag-avoid]") ?? [], (el) =>
            el.getBoundingClientRect(),
          ),
        );

        let applied: StageLayout | null = null;
        let appliedLayers: StageLayers | null | undefined;
        let started = false;
        let last = performance.now();
        let drawnTau = Number.NaN;
        let held = 0;
        const tick = (now: number) => {
          const dt = Math.min((now - last) / 1000, 0.1);
          last = now;
          const l = layoutRef.current;
          if (l !== applied) {
            applied = l;
            drawnTau = Number.NaN;
            if (l) {
              s.setReplay(l.scene);
              const { start, end } = l.timeline;
              if (!started) {
                // Respect reduced motion: start paused on the contact frame instead of autoplaying.
                started = true;
                const reduceMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
                tauRef.current = reduceMotion ? 0 : start;
                playingRef.current = !reduceMotion;
                setPlaying(!reduceMotion);
              }
              tauRef.current = Math.min(Math.max(tauRef.current, start), end);
              setTau(tauRef.current);
            }
          }
          const layersNow = layersRef.current;
          if (layersNow !== appliedLayers) {
            // A layer switched on or off, or arrived: redraw this frame without touching the camera.
            appliedLayers = layersNow;
            drawnTau = Number.NaN;
          }
          if (l) {
            const { start, end } = l.timeline;
            const span = end - start;
            if (playingRef.current && span > 0) {
              if (tauRef.current >= end) {
                // Hold the last frame before looping, so the follow-through doesn't cut straight to the start.
                held += dt;
                if (held >= LOOP_HOLD_S) {
                  held = 0;
                  tauRef.current = start;
                  setTau(start);
                }
              } else {
                held = 0;
                const next = Math.min(tauRef.current + dt * speedRef.current, end);
                tauRef.current = next;
                setTau(next);
              }
            } else {
              held = 0;
            }
            if (tauRef.current !== drawnTau) {
              drawnTau = tauRef.current;
              const youNow = samplePose(l.you, drawnTau);
              const ghostNow = l.ghost ? samplePose(l.ghost, drawnTau) : null;
              s.setPoses(youNow, ghostNow);
              s.setMotion(
                l.hand ? motionAt(l.you, l.hand, drawnTau, youNow) : null,
                l.hand && l.ghost && ghostNow ? motionAt(l.ghost, l.hand, drawnTau, ghostNow) : null,
              );
              s.setLayerPoses(
                layersNow?.reference ? samplePose(layersNow.reference, drawnTau).joints : null,
                layersNow?.proShape ? (proPoseAt(layersNow.proShape, drawnTau)?.joints ?? null) : null,
              );
            }
          }
          s.render();
          frameId = requestAnimationFrame(tick);
        };
        frameId = requestAnimationFrame(tick);
      })
      .catch((error: unknown) => {
        if (!cancelled) setSceneError(`The 3D view couldn't start (${errorMessage(error)}). WebGL may be turned off.`);
      });

    return () => {
      cancelled = true;
      cancelAnimationFrame(frameId);
      scene?.dispose();
      sceneRef.current = null;
    };
  }, [sceneAttempt]);

  function setPlayback(next: boolean) {
    playingRef.current = next;
    setPlaying(next);
  }

  function toggleSlowMo() {
    const next = !slowMo;
    speedRef.current = next ? SLOW_MO : 1;
    setSlowMo(next);
  }

  function seek(next: number) {
    tauRef.current = next;
    setTau(next);
    setPlayback(false);
  }

  function onScrub(event: ChangeEvent<HTMLInputElement>) {
    seek(Number(event.target.value));
  }

  function toggleSideBySide() {
    setSideBySideChoice(!sideBySide);
  }

  function retryScene() {
    setSceneError(null);
    setSceneAttempt((n) => n + 1);
  }

  const timeline = layout?.timeline;
  const span = timeline ? timeline.end - timeline.start : 0;
  const contactPct = timeline && span > 0 ? ((0 - timeline.start) / span) * 100 : 0;
  const youFrame = you ? frameIndexAt(you, tau) : 0;
  const ghostFrame = ghost ? frameIndexAt(ghost, tau) : 0;
  // PRO SHAPE has a pose at each phase mark only: the view holds the nearest one, named here.
  const proPhase = layers?.proShape ? (proPoseAt(layers.proShape, tau)?.phase ?? null) : null;
  const timeLabel = timeline ? formatTau(tau, timeline.step) : "";
  const guessSummary = useMemo(() => (you ? summariseGuesses(you.guessed) : null), [you]);
  // Joints drawn faded on your current frame, named so the fade is never only visual.
  const fadedNow = you ? [...new Set(fadedJointsAt(you.guessed, youFrame).map(jointWords))] : [];
  const fadedLabel = fadedNow.length > 2 ? `${fadedNow.slice(0, 2).join(", ")} +${fadedNow.length - 2}` : fadedNow.join(", ");
  // Solid joints count as measured only on a frame the file marks, for every figure drawn, and
  // only when the file records visibility (summary.fields): with just `filled` or
  // `approximatedJoints`, the legend says "not flagged as guessed" instead of "measured from video".
  const marked =
    you !== null && you.guessed.recorded[youFrame] === true && (ghost === null || ghost.guessed.recorded[ghostFrame] === true);
  const ready = layout !== null;
  const error = sceneError
    ? { message: sceneError, onRetry: retryScene }
    : status?.kind === "error"
      ? { message: status.message, onRetry: status.onRetry }
      : null;

  // The film strip's played wash ends under the playhead (the thumb travels inside the track).
  const played = timeline && span > 0 ? Math.min(Math.max((tau - timeline.start) / span, 0), 1) : 0;
  const scrubStyle = { "--fill": `calc(${played} * (100% - ${THUMB_PX}px) + ${THUMB_PX / 2}px)` } as CSSProperties;

  return (
    <section aria-label="Swing replay" className="flex flex-col gap-3">
      <div className="border bg-(--media)">
        {/* Below lg the call sits under the view; from lg up it's a column beside it, at the stage's height. */}
        <div className={cn("flex flex-col lg:flex-row", look.stageWide)}>
          {/* From lg up the view fills its column; below 1400 px the key takes a row under it. */}
          <div data-stage-view className="relative flex flex-col lg:min-w-0 lg:flex-1">
            <div className={cn("ghost-hud relative lg:h-auto lg:min-h-64 lg:flex-1", look.stageView)}>
            <div
              ref={viewportRef}
              role="img"
              aria-label="3D replay on a squash court: your swing in orange, the ghost and its fix in cyan, PREDICTED ball paths when shown, and the reference layers in violet when switched on. Drag to rotate, scroll to zoom."
              className="absolute inset-0 cursor-grab active:cursor-grabbing"
            />
            {status?.kind === "loading" && !error && (
              <div role="status" className={cn(look.label, "absolute inset-0 flex flex-col items-center justify-center gap-3 text-muted-foreground")}>
                <LoaderCircle aria-hidden className="size-5 text-foreground motion-safe:animate-spin" />
                {status.message}
              </div>
            )}
            {error && (
              <div
                role="alert"
                className="absolute inset-0 flex flex-col items-center justify-center gap-4 bg-(--media) p-6 text-center"
              >
                <CircleAlert aria-hidden className="size-6 text-destructive" />
                <p className="max-w-md text-sm text-foreground">{error.message}</p>
                <Button variant="outline" onClick={error.onRetry}>
                  <RotateCcw data-icon="inline-start" />
                  Try again
                </Button>
              </div>
            )}
            {ready && !error && (
              <p
                data-tag-avoid
                className={cn(look.label, "pointer-events-none absolute top-4 left-4 flex flex-wrap gap-x-2.5 text-muted-foreground sm:top-5 sm:left-5")}
              >
                <span className="text-foreground">{view === "player" ? "Player view" : "Court view"}</span>
                <span>3D replay</span>
              </p>
            )}
            {ready && !error && children}
            </div>
            {/* The key: over the view's top left from 1400 px up, where the view is wide enough to keep it clear of
                the player and the ball paths; a row of its own under the view below that, as on phones. */}
            {ready && !error && legend && (
              <div
                data-tag-avoid
                className="flex flex-col items-start gap-3 border-t p-4 sm:px-5 min-[87.5rem]:pointer-events-none min-[87.5rem]:absolute min-[87.5rem]:top-12 min-[87.5rem]:left-5 min-[87.5rem]:max-w-xs min-[87.5rem]:border-t-0 min-[87.5rem]:p-0"
              >
                {legend}
              </div>
            )}
          </div>
          {ready && !error && call && (
            // From lg up: centred in its column while it fits; a longer call makes the stage taller instead of
            // being cut off (the view grows with it).
            <div className="border-t p-4 sm:p-6 lg:flex lg:w-[26rem] lg:shrink-0 lg:flex-col lg:border-t-0 lg:border-l lg:p-7">
              <div className="lg:my-auto">{call}</div>
            </div>
          )}
        </div>

        <div className="flex flex-col gap-3.5 border-t px-4 pt-3 pb-4 sm:px-5">
          <div className="flex items-end gap-3 sm:gap-4">
            <Button
              size="icon"
              variant="outline"
              aria-label={playing ? "Pause" : "Play"}
              onClick={() => setPlayback(!playing)}
              disabled={!ready}
              className="ghost-round size-11 shrink-0"
            >
              {playing ? <Pause className="size-4" /> : <Play className="size-4 translate-x-px" />}
            </Button>
            {/* The swing as a strip of film: the played part washed orange, a white playhead, contact marked. */}
            <div className="relative min-w-0 flex-1 pt-[18px]">
              {timeline && (
                <span
                  aria-hidden
                  className={cn(
                    look.label,
                    "pointer-events-none absolute top-0 bottom-0 flex -translate-x-1/2 flex-col items-center text-[9.5px] text-muted-foreground",
                  )}
                  style={{ left: `calc(${contactPct}% + ${(0.5 - contactPct / 100) * THUMB_PX}px)` }}
                >
                  contact
                  <span className="mt-0.5 w-px flex-1 bg-(--ghost)/70" />
                </span>
              )}
              <label htmlFor="ghost-scrub" className="sr-only">
                Swing time
              </label>
              <div className="ghost-swing-film" style={scrubStyle}>
                <input
                  id="ghost-scrub"
                  type="range"
                  className="ghost-swing-range"
                  min={timeline?.start ?? 0}
                  max={timeline?.end ?? 1}
                  step={timeline?.step ?? 0.01}
                  value={tau}
                  onChange={onScrub}
                  disabled={!ready}
                  aria-valuetext={`${timeLabel}, your frame ${youFrame}${ghost ? `, ghost frame ${ghostFrame}` : ""}${
                    proPhase ? `, pro shape ${proPhase} pose` : ""
                  }${fadedNow.length > 0 ? `, estimated: ${fadedNow.join(", ")}` : ""}`}
                />
              </div>
            </div>
          </div>

          <div className="flex flex-col gap-2.5 sm:flex-row sm:flex-wrap sm:items-center">
            <p className={cn(look.label, "tabular-nums text-muted-foreground sm:mr-auto")}>
              {/* Each item stays on one line; a narrow screen breaks the read-out only between items. */}
              <span className="whitespace-nowrap text-foreground">{timeLabel || "–"}</span>
              {ready && (
                <>
                  {" · "}
                  <span className="whitespace-nowrap" style={{ color: YOU_COLOUR }}>
                    you f{youFrame}
                  </span>
                  {fadedLabel && <span className="whitespace-nowrap opacity-60"> (est. {fadedLabel})</span>}
                  {ghost && (
                    <>
                      {" · "}
                      <span className="whitespace-nowrap" style={{ color: GHOST_COLOUR }}>
                        ghost f{ghostFrame}
                      </span>
                    </>
                  )}
                  {proPhase && (
                    <>
                      {" · "}
                      <span className="whitespace-nowrap" style={{ color: REFERENCE_COLOUR }}>
                        pro shape: {proPhase}
                      </span>
                    </>
                  )}
                  {" · "}
                  <span className="whitespace-nowrap">{slowMo ? `${SLOW_MO}×` : "1×"}</span>
                </>
              )}
            </p>
            <div className={look.phoneRow}>
              <Button variant="outline" className={look.phoneRowItem} onClick={toggleSlowMo} aria-pressed={slowMo} disabled={!ready}>
                <Turtle data-icon="inline-start" />
                0.25× slow-mo
              </Button>
              <Button variant="outline" className={look.phoneRowItem} onClick={() => seek(0)} disabled={!ready}>
                <Crosshair data-icon="inline-start" />
                Contact
              </Button>
              <Button
                variant="outline"
                className={look.phoneRowItem}
                onClick={() => onViewChange(view === "player" ? "court" : "player")}
                disabled={!ready}
              >
                {view === "player" ? <Grid3x3 data-icon="inline-start" /> : <PersonStanding data-icon="inline-start" />}
                {view === "player" ? "Court view" : "Player view"}
              </Button>
              <Button
                variant="outline"
                className={look.phoneRowItem}
                onClick={toggleSideBySide}
                aria-pressed={sideBySide}
                disabled={!ready || !ghost}
              >
                {sideBySide ? <Layers data-icon="inline-start" /> : <Columns2 data-icon="inline-start" />}
                {sideBySide ? "Overlay" : "Side by side"}
              </Button>
              <Button variant="ghost" className={look.phoneRowItem} onClick={() => sceneRef.current?.resetView()} disabled={!ready}>
                <RotateCcw data-icon="inline-start" />
                Reset view
              </Button>
            </div>
          </div>
          {layerControls}
        </div>
      </div>

      {ready && !error && <JointLegend summary={guessSummary} marked={marked} />}
    </section>
  );
}
