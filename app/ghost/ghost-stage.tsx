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
  type LoadedSwing,
  type SwingCoordinates,
  type Timeline,
} from "./swing";

const SLOW_MO = 0.25;
const LOOP_HOLD_S = 0.3; // real seconds the last frame stays up before the replay loops
const THUMB_PX = 16; // native range thumb width, used to line the contact tick up with it

export type StageStatus =
  | { kind: "loading"; message: string }
  | { kind: "error"; message: string; onRetry: () => void }
  | null;

type StageLayout = { you: LoadedSwing; ghost: LoadedSwing | null; timeline: Timeline; scene: ReplayLayout };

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
  view,
  onViewChange,
  status,
  legend,
  call,
  layers = null,
  layerControls,
  children,
}: {
  you: LoadedSwing | null;
  /** Null hides the ghost. */
  ghost: LoadedSwing | null;
  /** Null hides the ball paths; ghost null draws one shared path. */
  balls: { you: BallPathView; ghost: BallPathView | null } | null;
  /** How the swings sit on the court: hip-centred (turned and placed) or court (drawn as given). */
  coordinates: SwingCoordinates;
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
  /** Other overlays drawn over the view (the court note). */
  children?: ReactNode;
}) {
  const [sceneError, setSceneError] = useState<string | null>(null);
  const [sceneAttempt, setSceneAttempt] = useState(0);
  const [tau, setTau] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [slowMo, setSlowMo] = useState(false);
  const [sideBySide, setSideBySide] = useState(false);

  // The animation loop reads these refs so it never restarts on a state change.
  const viewportRef = useRef<HTMLDivElement>(null);
  const sceneRef = useRef<SkeletonScene | null>(null);
  const layoutRef = useRef<StageLayout | null>(null);
  const layersRef = useRef<StageLayers | null>(null);
  const tauRef = useRef(0);
  const playingRef = useRef(false);
  const speedRef = useRef(1);
  const sideBySideRef = useRef(false);
  const viewRef = useRef<CameraView>(view);

  const layout = useMemo<StageLayout | null>(() => {
    if (!you) return null;
    return {
      you,
      ghost,
      timeline: buildTimeline(ghost ? [you, ghost] : [you]),
      scene: { floor: { you: you.floorY, ghost: ghost?.floorY ?? you.floorY }, coordinates, ballPaths: balls },
    };
  }, [you, ghost, balls, coordinates]);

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
          Array.from(container.parentElement?.querySelectorAll<HTMLElement>("[data-tag-avoid]") ?? [], (el) =>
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
              s.setPoses(samplePose(l.you, drawnTau), l.ghost ? samplePose(l.ghost, drawnTau) : null);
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
    const next = !sideBySide;
    sideBySideRef.current = next;
    sceneRef.current?.setSideBySide(next);
    setSideBySide(next);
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

  // The scrubber's mint fill ends under the thumb's centre (the thumb travels inside the track).
  const played = timeline && span > 0 ? Math.min(Math.max((tau - timeline.start) / span, 0), 1) : 0;
  const scrubStyle = { "--fill": `calc(${played} * (100% - ${THUMB_PX}px) + ${THUMB_PX / 2}px)` } as CSSProperties;
  const toggle = "aria-pressed:border-primary aria-pressed:bg-accent aria-pressed:text-primary";

  return (
    <section aria-label="Swing replay" className="flex flex-col gap-3">
      <div className="overflow-hidden rounded-[24px] border bg-(--media)">
        {/* Below lg the call sits under the view; from lg up it's a column beside it, at the stage's height. */}
        <div className={cn("flex flex-col lg:flex-row", look.stageWide)}>
          <div className={cn("relative lg:h-auto lg:min-w-0 lg:flex-1", look.stageView)}>
            <div
              ref={viewportRef}
              role="img"
              aria-label="3D replay on a squash court: your swing in orange, the ghost and its fix in cyan, PREDICTED ball paths when shown, and the reference layers in violet when switched on. Drag to rotate, scroll to zoom."
              className="absolute inset-0 cursor-grab active:cursor-grabbing"
            />
            {status?.kind === "loading" && !error && (
              <div
                role="status"
                className="absolute inset-0 flex flex-col items-center justify-center gap-3 text-sm text-muted-foreground"
              >
                <LoaderCircle aria-hidden className="size-6 text-primary motion-safe:animate-spin" />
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
                <Button variant="outline" className={look.pill} onClick={error.onRetry}>
                  <RotateCcw data-icon="inline-start" />
                  Try again
                </Button>
              </div>
            )}
            {ready && !error && (
              <div
                data-tag-avoid
                className="pointer-events-none absolute top-3 left-3 flex max-w-[calc(100%-1.5rem)] flex-col items-start gap-2.5 sm:top-5 sm:left-5 sm:max-w-xs"
              >
                <p className={cn(look.label, "flex flex-wrap gap-x-2.5 [text-shadow:0_1px_2px_rgb(0_0_0/0.6)]")}>
                  <span className="text-primary">{view === "player" ? "Player view" : "Court view"}</span>
                  <span className="text-muted-foreground">3D replay</span>
                </p>
                {legend}
              </div>
            )}
            {ready && !error && children}
          </div>
          {ready && !error && call && (
            // From lg up: centred in its column while it fits, scrolling from the top when it doesn't.
            <div className="px-3 pb-3 sm:px-5 sm:pb-5 lg:flex lg:w-[26rem] lg:shrink-0 lg:flex-col lg:overflow-y-auto lg:py-5 lg:pr-5 lg:pl-0">
              <div className="lg:my-auto">{call}</div>
            </div>
          )}
        </div>

        <div className="flex flex-col gap-3 border-t bg-(--panel) px-3 py-3 sm:px-5 sm:py-4">
          <div className="flex items-center gap-3 sm:gap-4">
            <Button
              size="icon"
              aria-label={playing ? "Pause" : "Play"}
              onClick={() => setPlayback(!playing)}
              disabled={!ready}
              className="size-11 shrink-0 rounded-full"
            >
              {playing ? <Pause className="size-5" /> : <Play className="size-5 translate-x-px" />}
            </Button>
            <div className="relative min-w-0 flex-1 pt-4">
              {timeline && (
                <span
                  aria-hidden
                  className="pointer-events-none absolute top-0 flex h-[30px] -translate-x-1/2 flex-col items-center text-[11px] leading-none text-muted-foreground"
                  style={{ left: `calc(${contactPct}% + ${(0.5 - contactPct / 100) * THUMB_PX}px)` }}
                >
                  contact
                  <span className="mt-0.5 w-px flex-1 bg-muted-foreground/70" />
                </span>
              )}
              <label htmlFor="ghost-scrub" className="sr-only">
                Swing time
              </label>
              <input
                id="ghost-scrub"
                type="range"
                className="ghost-swing-range"
                style={scrubStyle}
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

          <div className="flex flex-col gap-2 sm:flex-row sm:flex-wrap sm:items-center">
            <p className="font-mono text-xs text-muted-foreground tabular-nums sm:mr-auto">
              <span className="text-foreground">{timeLabel || "–"}</span>
              {ready && (
                <>
                  {" · "}
                  <span style={{ color: YOU_COLOUR }}>you f{youFrame}</span>
                  {fadedLabel && <span className="opacity-60"> (est. {fadedLabel})</span>}
                  {ghost && (
                    <>
                      {" · "}
                      <span style={{ color: GHOST_COLOUR }}>ghost f{ghostFrame}</span>
                    </>
                  )}
                  {proPhase && (
                    <>
                      {" · "}
                      <span style={{ color: REFERENCE_COLOUR }}>pro shape: {proPhase}</span>
                    </>
                  )}
                  {" · "}
                  {slowMo ? `${SLOW_MO}×` : "1×"}
                </>
              )}
            </p>
            <div className={look.phoneRow}>
              <Button
                variant="outline"
                className={cn(look.pill, look.phoneRowItem, toggle)}
                onClick={toggleSlowMo}
                aria-pressed={slowMo}
                disabled={!ready}
              >
                <Turtle data-icon="inline-start" />
                0.25× slow-mo
              </Button>
              <Button variant="outline" className={cn(look.pill, look.phoneRowItem)} onClick={() => seek(0)} disabled={!ready}>
                <Crosshair data-icon="inline-start" />
                Contact
              </Button>
              <Button
                variant="outline"
                className={cn(look.pill, look.phoneRowItem)}
                onClick={() => onViewChange(view === "player" ? "court" : "player")}
                disabled={!ready}
              >
                {view === "player" ? <Grid3x3 data-icon="inline-start" /> : <PersonStanding data-icon="inline-start" />}
                {view === "player" ? "Court view" : "Player view"}
              </Button>
              <Button
                variant="outline"
                className={cn(look.pill, look.phoneRowItem, toggle)}
                onClick={toggleSideBySide}
                aria-pressed={sideBySide}
                disabled={!ready || !ghost}
              >
                {sideBySide ? <Layers data-icon="inline-start" /> : <Columns2 data-icon="inline-start" />}
                {sideBySide ? "Overlay" : "Side by side"}
              </Button>
              <Button
                variant="ghost"
                className={cn(look.pill, look.phoneRowItem)}
                onClick={() => sceneRef.current?.resetView()}
                disabled={!ready}
              >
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
