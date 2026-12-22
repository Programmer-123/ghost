// Which links make a code that one phone can read off another's screen. No React, so calendar.test.ts can run it.

import { qrOf } from "./qr";

/**
 * The most squares along one side. Past it each is under half a millimetre on a small phone, where the code is drawn
 * 320 px across. Screenshots of codes this size were read back by ZXing, sharp and also shrunk, tilted and blurred. A
 * camera pointed at a real phone is still to be tried.
 */
export const MOST_SQUARES = 93;

/** The code for a link, or null when it would be too fine to scan off a screen. */
export function screenCode(url: string): boolean[][] | null {
  if (url.length > 900) return null; // not worth working out
  const squares = qrOf(url);
  return squares && squares.length <= MOST_SQUARES ? squares : null;
}
