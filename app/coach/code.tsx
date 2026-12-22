"use client";

// Codes to scan: the team's own, and the one on a player's screen that carries their count to whoever is standing there.

import { useMemo } from "react";
import type { Plan } from "./plan";
import { qrOf, qrPath } from "./qr";
import { coachName } from "./words";

/** The most squares along one side that a phone reads off another phone's screen. Past it each square is under half a
 *  millimetre. Held to by code.test.ts and read back in a browser at this size; see README.md. */
export const MOST_SQUARES = 93;
/** The code for a link, or null when it would be too fine to scan off a screen. */
export function screenCode(url: string): boolean[][] | null {
  if (url.length > 900) return null; // no need to work out a code nobody could scan
  const squares = qrOf(url);
  return squares && squares.length <= MOST_SQUARES ? squares : null;
}

/** A code to scan, black on white with the white border a camera needs. */
export function Code({ squares, label, className = "max-w-[280px]" }: { squares: boolean[][]; label: string; className?: string }) {
  const n = squares.length + 8;
  return (
    <svg viewBox={`-4 -4 ${n} ${n}`} role="img" aria-label={label} shapeRendering="crispEdges" className={`block h-auto w-full ${className}`}>
      <rect x={-4} y={-4} width={n} height={n} fill="#fff" />
      <path d={qrPath(squares)} fill="#000" />
    </svg>
  );
}

/** On a player's own phone, beside the button that sends their count: the same link as a code, for a coach who is
 *  standing there. Nothing at all when the link has grown too long to scan. */
export function ScanBack({ plan, url }: { plan: Plan; url: string }) {
  const squares = useMemo(() => screenCode(url), [url]);
  if (!squares) return null;
  return (
    <section className="flex flex-col gap-3 border-t pt-5">
      <h2 className="text-[19px] leading-snug text-balance">No number for {coachName(plan)}? Let them scan this.</h2>
      <Code squares={squares} label="A code that opens your count" className="max-w-[340px]" />
      <p className="text-[14px] leading-relaxed text-(--soft)">They point their phone&apos;s camera at it, and your count is on their list.</p>
    </section>
  );
}
