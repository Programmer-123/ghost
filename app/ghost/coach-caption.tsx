// The coach's call beside the 3D view (under it on phones): the top fault, its cue and, when the
// ghost shows a different fix, the coach's ghost_note. Orange = what the player did (the
// fault), cyan = the fix (the cue, set in the coach's own serif italic). "No fault" never claims more than the coach checked.
// Once the coach's voice (#60) loads, its cue replaces the plain one, with a play button when
// there's audio and "worded by Claude" when Claude wrote it. The clip stops when the caption goes.
// While it plays, the cue's words light up in step with it (display only; the words don't change).
// With no fault but checks skipped, the cue says only what was checked and the voice is left out.

import { useEffect, useRef, useState } from "react";
import { RotateCcw, Volume2 } from "lucide-react";
import { Button } from "@/components/ui/button";
import { cn } from "@/lib/utils";
import { GHOST_COLOUR, YOU_COLOUR } from "./colours";
import { groupNotJudged, listWords, notCheckedFaults, type CoachCaption, type CoachVoice } from "./compare";
import { look } from "./look";

export type CaptionState =
  | { kind: "loading" }
  | { kind: "error"; message: string; onRetry: () => void }
  | {
      kind: "ready";
      caption: CoachCaption;
      /** The spoken cue, once it has loaded. Null or absent: the plain caption. */
      voice?: CoachVoice | null;
    };

/** "Stance 80 deg open" -> "Stance 80° open". Wording only; the number is the file's. */
export function tidyLabel(label: string): string {
  return label.replace(/(\d) deg\b/g, "$1°");
}

/**
 * The coach judged every check and could check every fault. False when it skipped a check over a
 * guessed joint (`notJudged`) or listed a fault it couldn't check (`notMeasured`, e.g. rolled_wrist
 * without a wrist sensor): then "no fault" only covers what was checked.
 */
export function checkedEverything(caption: CoachCaption): boolean {
  return caption.notJudged.length === 0 && caption.notMeasured.length === 0;
}

/**
 * No fault, but the coach skipped checks or couldn't check some faults: the caption says "No fault
 * found in what was checked", its cue says only what was checked, and there's no voice (the page
 * doesn't ask for one).
 */
export function noFaultInWhatWasChecked(caption: CoachCaption): boolean {
  return !caption.fault && !checkedEverything(caption);
}

/** The cue when the coach found no fault but couldn't check everything: never an outright all-clear. */
export const PARTIAL_CHECK_CUE = "Nothing to fix in what the coach could check.";

/** How far "Hear the coach" has played the clip at `url`: 0 to 1 of the clip's duration. */
type VoiceProgress = { url: string; fraction: number };

/**
 * The cue split into words and the spaces between them (joined, they are the cue unchanged), each
 * word marked lit once the clip has played past its start. Words are weighted by character length,
 * as we get no word timings from ElevenLabs. Display only: nothing is added, dropped or reworded.
 */
export function revealWords(text: string, fraction: number): { text: string; lit: boolean }[] {
  const parts = text.split(/(\s+)/).filter((p) => p !== "");
  const total = parts.reduce((n, p) => (/^\s+$/.test(p) ? n : n + p.length), 0);
  const spoken = Math.min(1, Math.max(0, fraction)) * total;
  let before = 0;
  return parts.map((p) => {
    if (/^\s+$/.test(p)) return { text: p, lit: before < spoken };
    const lit = before < spoken;
    before += p.length;
    return { text: p, lit };
  });
}

export function CoachCaptionBar({
  state,
  size,
  explain = null,
}: {
  state: CaptionState;
  size: "large" | "compact";
  /**
   * Physics' chain from body to ball for the coach's fix (compare `fix.explain`); null hides it.
   * Shown after "Physics:", outside the quoted cue, so it never reads as the coach's words, and
   * folded behind "How physics got this" so the call stays short enough to fit beside the view.
   */
  explain?: string | null;
}) {
  const large = size === "large";
  // No fault, but the coach skipped checks or couldn't check some faults: its own cue ("Nothing to
  // fix on this swing") and any voice, which words or speaks that cue, would read as an all-clear
  // under "No fault found in what was checked". So say only what was checked, with no voice.
  const partial = state.kind === "ready" && noFaultInWhatWasChecked(state.caption);
  const voice = state.kind === "ready" && !partial ? (state.voice ?? null) : null;
  // While "Hear the coach" plays, its words light up in step with the clip; unlit ones are dimmed,
  // not hidden, so the layout never moves. Before play, after it ends, if it fails or with reduced
  // motion there's no progress and the cue shows in full. Only the clip of this cue counts.
  const [progress, setProgress] = useState<VoiceProgress | null>(null);
  const cue = state.kind === "ready" ? (partial ? PARTIAL_CHECK_CUE : (voice?.cue ?? state.caption.cue)) : "";
  const fraction = voice?.audioUrl && progress?.url === voice.audioUrl ? progress.fraction : null;
  return (
    <figure className="w-full" aria-live="polite">
      <figcaption className={cn(look.label, "flex flex-wrap items-baseline gap-x-2.5 gap-y-1 text-muted-foreground")}>
        <span className="text-foreground">Coach&apos;s call</span>
        {state.kind === "ready" && state.caption.fault && <span>{state.caption.fault.confidence} confidence</span>}
      </figcaption>
      {state.kind === "loading" && <p className="mt-3 text-sm text-muted-foreground">Reading the coach&apos;s call…</p>}
      {state.kind === "error" && (
        <div className="mt-3 flex flex-wrap items-center gap-x-3 gap-y-2">
          <p className="text-sm text-muted-foreground">The coach&apos;s call didn&apos;t load: {state.message}</p>
          <Button variant="outline" size="sm" onClick={state.onRetry}>
            <RotateCcw data-icon="inline-start" />
            Try again
          </Button>
        </div>
      )}
      {state.kind === "ready" && (
        <>
          <p className={cn("text-balance", large ? "mt-5 text-lg sm:text-xl" : "mt-4 text-base sm:text-[17px]")} style={{ color: YOU_COLOUR }}>
            {state.caption.fault
              ? tidyLabel(state.caption.fault.label)
              : checkedEverything(state.caption)
                ? "No fault found"
                : "No fault found in what was checked"}
          </p>
          {/* The coach's own words, in the coach's own face. */}
          <blockquote
            className={cn(
              "ghost-voice mt-2 text-balance",
              large ? "text-[34px] leading-[1.06] sm:text-[42px]" : "text-[27px] leading-[1.1] sm:text-[32px]",
            )}
            style={{ color: GHOST_COLOUR }}
          >
            “
            {fraction === null
              ? cue
              : revealWords(cue, fraction).map((w, i) => (
                  <span key={i} className={cn("transition-opacity duration-150", !w.lit && "opacity-60")}>
                    {w.text}
                  </span>
                ))}
            ”
          </blockquote>
          {voice && (voice.audioUrl || voice.wordedByClaude) && (
            <div className="mt-4 flex flex-wrap items-center gap-x-3 gap-y-1.5">
              {voice.audioUrl && <PlayVoice url={voice.audioUrl} large={large} onProgress={setProgress} />}
              {voice.wordedByClaude && <span className={cn(look.label, "text-muted-foreground")}>worded by Claude</span>}
            </div>
          )}
          {explain && !partial && (
            <details className="mt-4 border-t pt-3 text-(--soft)">
              <summary className={cn(look.label, "w-fit cursor-pointer text-muted-foreground hover:text-foreground")}>
                How physics got this
              </summary>
              <p className="mt-2 text-sm leading-relaxed text-pretty">Physics: {explain}</p>
            </details>
          )}
          {state.caption.ghostNote && (
            <p className="mt-3 text-sm leading-relaxed text-pretty text-(--soft)">{state.caption.ghostNote}</p>
          )}
          <UncheckedNote caption={state.caption} />
        </>
      )}
    </figure>
  );
}

/** The clip playing now, from any caption, so a new play stops it instead of talking over it. */
let playing: HTMLAudioElement | null = null;

/** Stops a clip and lets the browser drop it (an inline data: clip can be hundreds of KB). */
function release(audio: HTMLAudioElement) {
  audio.pause();
  audio.removeAttribute("src");
  audio.load();
  if (playing === audio) playing = null;
}

function PlayVoice({
  url,
  large,
  onProgress,
}: {
  url: string;
  large: boolean;
  /** How far the clip has played, every frame while it plays; null when it isn't playing. */
  onProgress: (progress: VoiceProgress | null) => void;
}) {
  const [busy, setBusy] = useState(false);
  /** This button's latest clip. */
  const clip = useRef<HTMLAudioElement | null>(null);
  /** The pending frame that reads the clip's progress. */
  const frame = useRef(0);

  // The button is going (back to the swing list, another swing, leaving /ghost): stop and release
  // its clip. Next can keep /ghost alive in the background, which runs this cleanup but keeps
  // state, hence the reset.
  useEffect(
    () => () => {
      cancelAnimationFrame(frame.current);
      if (clip.current) release(clip.current);
      clip.current = null;
      setBusy(false);
      onProgress(null);
    },
    // onProgress is the caption's state setter, which never changes: this runs on unmount only.
    [onProgress],
  );

  function play() {
    if (playing) release(playing);
    cancelAnimationFrame(frame.current);
    const audio = new Audio(url);
    playing = audio;
    clip.current = audio;
    // An older clip stopping fires these too; only the latest one resets the button and the cue.
    const done = () => {
      if (clip.current !== audio) return;
      cancelAnimationFrame(frame.current);
      setBusy(false);
      onProgress(null);
    };
    // Reduced motion: no word-by-word reveal, the cue stays whole while the clip plays.
    const reveal = !window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    const tick = () => {
      if (clip.current !== audio || audio.paused || audio.ended) return;
      const { currentTime, duration } = audio;
      if (Number.isFinite(duration) && duration > 0) onProgress({ url, fraction: currentTime / duration });
      frame.current = requestAnimationFrame(tick);
    };
    // "playing" fires again after a stall, so drop any pending frame before starting one.
    if (reveal)
      audio.addEventListener("playing", () => {
        cancelAnimationFrame(frame.current);
        tick();
      });
    audio.addEventListener("ended", done);
    audio.addEventListener("pause", done);
    audio.addEventListener("error", done);
    setBusy(true);
    // A clip the browser can't play stays quiet: the cue is on screen anyway.
    audio.play().catch(done);
  }

  return (
    <Button type="button" variant="outline" size={large ? "sm" : "xs"} onClick={play}>
      <Volume2 data-icon="inline-start" />
      {busy ? "Playing…" : "Hear the coach"}
    </Button>
  );
}

/**
 * What the coach didn't check, so "no fault" never reads as every fault ruled out: the faults it
 * couldn't check (only when it names no fault; the details list them either way), then how many
 * checks it skipped and which joints the camera couldn't see.
 */
function UncheckedNote({ caption }: { caption: CoachCaption }) {
  const groups = groupNotJudged(caption.notJudged);
  const checks = new Set(groups.flatMap((g) => g.checks)).size;
  const joints = [...new Set(groups.map((g) => g.joint).filter((j): j is string => j !== null))];
  const faults = caption.fault ? [] : notCheckedFaults(caption);
  const lines = [
    faults.length > 0 ? `Not checked: ${listWords(faults)}.` : "",
    checks > 0
      ? `Not judged: ${checks} ${checks === 1 ? "check" : "checks"}${
          joints.length > 0 ? `, because the camera couldn't see the ${listWords(joints)}` : ""
        }.`
      : "",
  ].filter(Boolean);
  if (lines.length === 0) return null;
  return (
    <p className="mt-3 text-sm leading-relaxed text-pretty text-muted-foreground">{lines.join(" ")}</p>
  );
}
