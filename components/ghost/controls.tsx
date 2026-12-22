// The look's button and text field, as plain HTML elements. The classes here are only their shape. Colour, type and
// hover come from `data-slot` and `data-variant` in the stylesheet: ghost.css in the app, app/coach/coach.css on the
// coach site.

import type { ComponentProps } from "react";
import { cn } from "@/lib/utils";

/** `default` is the one white button a screen has, `outline` the others, and `ghost` a button that is only its words. */
export type Variant = "default" | "outline" | "ghost";

const SHAPE = "inline-flex h-11 shrink-0 items-center justify-center border border-transparent whitespace-nowrap select-none active:translate-y-px disabled:pointer-events-none [&_svg]:shrink-0 [&_svg:not([class*='size-'])]:size-4";

/** What makes any element a button to look at. A link that should look like one takes these too. */
export const asButton = (variant: Variant, className?: string) => ({ "data-slot": "button", "data-variant": variant, className: cn(SHAPE, className) });

export function Button({ variant = "default", type = "button", className, ...props }: ComponentProps<"button"> & { variant?: Variant }) {
  return <button {...props} type={type} {...asButton(variant, className)} />;
}

/** A line of text to fill in. One that is wrong (`aria-invalid`) gets a red edge. */
export function Input({ className, ...props }: ComponentProps<"input">) {
  return <input {...props} data-slot="input" className={cn("w-full min-w-0 border placeholder:text-muted-foreground disabled:cursor-not-allowed disabled:opacity-50 aria-invalid:border-destructive!", className)} />;
}
