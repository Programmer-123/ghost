// Shared classes for the swing view in the Ghost look ("Afterimage": components/ghost/ghost.css):
// hairline-ruled regions instead of cards, thin Sora titles, DM Mono capitals for labels and
// read-outs, square controls. The tokens and fonts behind them are in ghost.css and swing-view.css.

import { mono } from "@/components/ghost/mono";

export const look = {
  /** A ruled region: hairline border, no fill, square. */
  card: "border bg-(--panel)",
  /** Region padding, roomier from tablet up. */
  pad: "p-4 sm:p-6",
  /** A region title, thin. */
  title: "ghost-swing-title text-[19px] leading-snug tracking-[-0.015em]",
  /** The small mono label and value, which the coach pages share. */
  ...mono,
  /** A button's shape. Square in this look; kept so callers say what they mean. */
  pill: "",
  /** A small bracketed read-out (badges): [ SAMPLE ]. */
  chip: "",
  /** The 3D view's height below lg, where the coach's call sits under it and the stage grows with the call. */
  stageView: "h-[max(20rem,min(52vh,520px))]",
  /**
   * The replay stage's least height from lg up (#76), where the coach's call sits beside the 3D view:
   * it fills the screen between the step heading and the playback controls, so the view, the call and
   * the film strip all fit above the fold (a 460 px view at 1440×900, 640 px at 1920×1080). A call
   * longer than that makes the stage taller rather than being cut off. The loading placeholder uses
   * both heights, so the page doesn't jump.
   */
  stageWide: "lg:h-auto lg:min-h-[max(20rem,min(760px,calc(100svh-27.5rem)))]",
  /**
   * A row of buttons that scrolls sideways on phones instead of wrapping into several rows; from
   * `sm` up its buttons join the parent's wrapping row. The padding keeps focus rings unclipped.
   */
  phoneRow: "-mx-1 flex snap-x gap-2 overflow-x-auto p-1 sm:contents",
  /** A button in a `phoneRow`. */
  phoneRowItem: "shrink-0 snap-start",
} as const;
