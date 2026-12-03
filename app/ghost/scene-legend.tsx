// Legend over the 3D view: orange = what you did, cyan = the ghost / the fix, violet = the
// reference layers when switched on, and the PREDICTED ball paths when they're shown. When the fix
// doesn't change the ball, one shared path is drawn and the legend says so instead of showing two
// overlapping lines.

import type { ReactNode } from "react";
import { Badge } from "@/components/ui/badge";
import { GHOST_COLOUR, REFERENCE_COLOUR, YOU_COLOUR } from "./colours";
import { OUTCOME_WORDS, type BallPath, type GhostAim } from "./compare";
import { SAME_PATH_MESSAGE } from "./delta-panel";

export function SceneLegend({
  ghost,
  balls,
  monoDepth,
  reference = null,
  proShape = null,
}: {
  /**
   * What the ghost shows, e.g. "close stance 64.9°", whether it's a real fix, and the stated shot
   * it aims at (#73) with physics' label for it. Null = hidden.
   */
  ghost: { label: string; mock: boolean; aim: GhostAim | null } | null;
  /**
   * `same`: both PREDICTED paths are identical. `noCorrection`: physics made no correction, so
   * they match because the ghost is your swing unchanged, not because a fix moved only the body.
   */
  balls: { you: BallPath; ghost: BallPath; same: boolean; noCorrection: boolean } | null;
  /** The swing's depth is estimated from one camera, not measured by stereo. */
  monoDepth: boolean;
  /** REFERENCE on screen: its label ("REFERENCE · MEASURED" or "REFERENCE · MOCK") and whose hits. Null = hidden. */
  reference?: { shownAs: string; playerId: string | null; mock: boolean } | null;
  /**
   * PRO SHAPE on screen: which pros, how far to trust the template (`status`, e.g. "hand-checked, 32 pro
   * swings, not independently validated"), and `groupNote` when the setting fell back to all pros (too few
   * of the group asked for are on file). Null = hidden.
   */
  proShape?: { pros: string; status: string | null; groupNote: string } | null;
}) {
  return (
    <div className="flex max-w-full flex-col gap-1.5 rounded-2xl border bg-background/90 px-3.5 py-3 text-[13px] shadow-[0_8px_30px_rgb(0_0_0/0.35)]">
      <Key colour={YOU_COLOUR} name="You" detail={monoDepth ? "what you did · one-camera depth" : "what you did"} />
      {ghost && (
        <Key colour={GHOST_COLOUR} name="Ghost" detail={ghost.label}>
          {ghost.mock && (
            <Badge variant="outline" className="h-5 rounded-full border-amber-400/50 text-amber-300">
              MOCK
            </Badge>
          )}
        </Key>
      )}
      {ghost?.aim && (
        <p className="flex flex-wrap items-center gap-x-2 gap-y-0.5 pl-[18px] text-xs text-muted-foreground">
          <span>aiming {ghost.aim.intent}</span>
          {ghost.aim.label && (
            <Badge variant="outline" className="h-5 rounded-full font-mono tracking-wide">
              {ghost.aim.label}
            </Badge>
          )}
        </p>
      )}
      {reference && (
        <LineKey name={reference.shownAs} detail={reference.playerId ? `${reference.playerId} at your size` : "at your size"}>
          {reference.mock && (
            <Badge variant="outline" className="h-5 rounded-full border-amber-400/50 text-amber-300">
              MOCK
            </Badge>
          )}
        </LineKey>
      )}
      {proShape && (
        <>
          <LineKey name="PRO SHAPE · SHAPE ONLY" detail={proShape.pros} dashed />
          {proShape.status && (
            <p className="max-w-[18rem] pl-[26px] text-xs text-balance text-muted-foreground">{proShape.status}</p>
          )}
          {proShape.groupNote && (
            <p className="max-w-[18rem] pl-[26px] text-xs text-balance text-muted-foreground">{proShape.groupNote}</p>
          )}
        </>
      )}
      {balls && (
        <div className="mt-1 flex flex-col gap-1 border-t pt-2.5">
          <p className="text-[11px] leading-4 font-semibold tracking-[0.14em]">PREDICTED BALL {balls.same ? "PATH" : "PATHS"}</p>
          <p className="text-xs text-muted-foreground">No real ball: from the ball model.</p>
          {balls.same ? (
            <>
              {balls.noCorrection ? (
                <p className="text-xs text-balance text-muted-foreground">No correction on this swing, so one path.</p>
              ) : (
                <p className="text-sm font-medium text-balance" style={{ color: GHOST_COLOUR }}>
                  {SAME_PATH_MESSAGE}.
                </p>
              )}
              <BallRow colour={YOU_COLOUR} who="You and ghost" ball={balls.you} />
            </>
          ) : (
            <>
              <BallRow colour={YOU_COLOUR} who="You" ball={balls.you} />
              <BallRow colour={GHOST_COLOUR} who="Ghost" ball={balls.ghost} />
            </>
          )}
        </div>
      )}
    </div>
  );
}

function BallRow({ colour, who, ball }: { colour: string; who: string; ball: BallPath }) {
  return (
    <p className="flex flex-wrap items-center gap-x-2 text-xs tabular-nums">
      <span aria-hidden className="h-1 w-5 shrink-0 rounded-full" style={{ backgroundColor: colour }} />
      <span style={{ color: colour }}>{who}</span>
      <span className="whitespace-nowrap text-muted-foreground">
        {OUTCOME_WORDS[ball.outcome]} · {ball.speedKmh} km/h
      </span>
    </p>
  );
}

function Key({
  colour,
  name,
  detail,
  children,
}: {
  colour: string;
  name: string;
  detail: string;
  children?: ReactNode;
}) {
  return (
    <p className="flex flex-wrap items-center gap-x-2 gap-y-0.5">
      <span aria-hidden className="size-2.5 shrink-0 rounded-full" style={{ backgroundColor: colour }} />
      <span className="font-semibold" style={{ color: colour }}>
        {name}
      </span>
      <span className="text-muted-foreground">{detail}</span>
      {children}
    </p>
  );
}

/** A key for a line layer: a short violet line, dashed for PRO SHAPE. */
function LineKey({ name, detail, dashed, children }: { name: string; detail: string; dashed?: boolean; children?: ReactNode }) {
  return (
    <p className="flex flex-wrap items-center gap-x-2 gap-y-0.5">
      <span
        aria-hidden
        className={dashed ? "w-[18px] shrink-0 border-t-2 border-dashed" : "h-0.5 w-[18px] shrink-0 rounded-full"}
        style={dashed ? { borderColor: REFERENCE_COLOUR } : { backgroundColor: REFERENCE_COLOUR }}
      />
      <span className="font-mono text-xs font-semibold tracking-wide" style={{ color: REFERENCE_COLOUR }}>
        {name}
      </span>
      <span className="text-muted-foreground">{detail}</span>
      {children}
    </p>
  );
}
