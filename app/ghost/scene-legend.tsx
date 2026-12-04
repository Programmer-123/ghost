// Legend over the 3D view: orange = what you did, cyan = the ghost / the fix, violet = the
// reference layers when switched on. The PREDICTED ball paths' read-outs (BallPathsKey) sit beside
// the view. When the fix doesn't change the ball, one shared path is drawn and the read-out says so
// instead of showing two overlapping lines.

import type { ReactNode } from "react";
import { Badge } from "@/components/ui/badge";
import { cn } from "@/lib/utils";
import { GHOST_COLOUR, REFERENCE_COLOUR, YOU_COLOUR } from "./colours";
import { OUTCOME_WORDS, type BallPath, type GhostAim } from "./compare";
import { SAME_PATH_MESSAGE } from "./delta-panel";
import { look } from "./look";

export function SceneLegend({
  ghost,
  monoDepth,
  reference = null,
  proShape = null,
}: {
  /**
   * What the ghost shows, e.g. "close stance 64.9°", whether it's a real fix, and the stated shot
   * it aims at (#73) with physics' label for it. Null = hidden.
   */
  ghost: { label: string; mock: boolean; aim: GhostAim | null } | null;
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
    <div className="flex max-w-full flex-col gap-2 text-[12.5px] leading-snug sm:border sm:bg-black/85 sm:px-3.5 sm:py-3">
      <Key colour={YOU_COLOUR} name="You" detail={monoDepth ? "what you did · one-camera depth" : "what you did"} />
      {ghost && (
        <Key colour={GHOST_COLOUR} name="Ghost" detail={ghost.label}>
          {ghost.mock && (
            <Badge variant="outline" className="text-amber-300">
              MOCK
            </Badge>
          )}
        </Key>
      )}
      {ghost?.aim && (
        <p className="flex flex-wrap items-baseline gap-x-2 gap-y-0.5 pl-[26px] text-xs text-muted-foreground">
          <span>aiming {ghost.aim.intent}</span>
          {ghost.aim.label && <Badge variant="outline">{ghost.aim.label}</Badge>}
        </p>
      )}
      {reference && (
        <Key
          colour={REFERENCE_COLOUR}
          name={reference.shownAs}
          detail={reference.playerId ? `${reference.playerId} at your size` : "at your size"}
        >
          {reference.mock && (
            <Badge variant="outline" className="text-amber-300">
              MOCK
            </Badge>
          )}
        </Key>
      )}
      {proShape && (
        <>
          <Key colour={REFERENCE_COLOUR} name="PRO SHAPE · SHAPE ONLY" detail={proShape.pros} dashed />
          {proShape.status && (
            <p className="max-w-[18rem] pl-[26px] text-xs text-balance text-muted-foreground">{proShape.status}</p>
          )}
          {proShape.groupNote && (
            <p className="max-w-[18rem] pl-[26px] text-xs text-balance text-muted-foreground">{proShape.groupNote}</p>
          )}
        </>
      )}
    </div>
  );
}

/**
 * Both PREDICTED ball paths as read-outs, beside the court view (in the call column, so nothing
 * covers the court). `same`: both paths are identical. `noCorrection`: physics made no correction,
 * so they match because the ghost is your swing unchanged, not because a fix moved only the body.
 */
export function BallPathsKey({ balls }: { balls: { you: BallPath; ghost: BallPath; same: boolean; noCorrection: boolean } }) {
  return (
    <div className="flex flex-col gap-2 text-[12.5px] leading-snug">
      <p className={cn(look.label, "text-foreground")}>Predicted ball {balls.same ? "path" : "paths"}</p>
      <p className="text-xs text-muted-foreground">No real ball: from the ball model.</p>
      {balls.same ? (
        <>
          {balls.noCorrection ? (
            <p className="text-xs text-balance text-muted-foreground">No correction on this swing, so one path.</p>
          ) : (
            <p className="text-[13px] text-balance" style={{ color: GHOST_COLOUR }}>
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
  );
}

/** A short line in the layer's colour, as the layer is drawn: dashed for PRO SHAPE. */
function Swatch({ colour, dashed }: { colour: string; dashed?: boolean }) {
  return (
    <span
      aria-hidden
      className={cn("w-4 shrink-0 self-center border-t-2", dashed && "border-dashed")}
      style={{ borderColor: colour }}
    />
  );
}

function BallRow({ colour, who, ball }: { colour: string; who: string; ball: BallPath }) {
  return (
    <p className="flex flex-wrap items-baseline gap-x-2.5 border-t py-2 last:border-b">
      <Swatch colour={colour} />
      <span className={look.label} style={{ color: colour }}>
        {who}
      </span>
      <span className={cn(look.value, "ml-auto text-foreground")}>
        {OUTCOME_WORDS[ball.outcome]} · {ball.speedKmh} km/h
      </span>
    </p>
  );
}

function Key({
  colour,
  name,
  detail,
  dashed,
  children,
}: {
  colour: string;
  name: string;
  detail: string;
  dashed?: boolean;
  children?: ReactNode;
}) {
  return (
    <p className="flex flex-wrap items-baseline gap-x-2.5 gap-y-0.5">
      <Swatch colour={colour} dashed={dashed} />
      <span className={look.label} style={{ color: colour }}>
        {name}
      </span>
      <span className="text-(--soft)">{detail}</span>
      {children}
    </p>
  );
}
