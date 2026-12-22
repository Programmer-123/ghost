// The few pieces the front pages share: their widths, their headings, and movement that plays once and never for
// someone whose phone asks for less of it.

import { cn } from "@/lib/utils";
import { DISPLAY } from "../coach/bits";

export const WRAP = "mx-auto w-full max-w-[1240px] px-(--ghost-gutter)";
export const TITLE = cn(DISPLAY, "text-[clamp(48px,13.6vw,60px)] leading-[0.99] text-balance wrap-anywhere lg:text-[clamp(56px,5.6vw,84px)]");
export const HEADING = cn(DISPLAY, "text-[clamp(34px,9vw,48px)] leading-[1.05] text-balance wrap-anywhere");
export const LEAD = "max-w-[31em] text-[17px] leading-relaxed text-pretty text-(--soft)";
export const WORDS = "text-[15.5px] leading-relaxed text-pretty text-(--soft)";

/** For `ref`: plays the movement once, when the element first shows. */
export const once = (frames: Keyframe[], timing: KeyframeAnimationOptions) => (el: Element | null) => {
  if (!el || typeof el.animate !== "function" || window.matchMedia("(prefers-reduced-motion: reduce)").matches) return;
  el.animate(frames, { easing: "cubic-bezier(.2,.7,.2,1)", fill: "backwards", ...timing });
};
