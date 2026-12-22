// The coach page (/coach): one fix for one player, counted before and after. The coach sets a shot, a target and a
// cue, the player practises from a link and taps in their counts, and two weeks later the coach counts again. No
// camera, no login and no server: plans live in the coach's browser and inside the links they send (plan.ts). The same
// page is built as a plain static site by scripts/build-coach-site.mjs, so nothing under app/coach imports next/*
// except this file.

import type { Metadata } from "next";
import { BRAND } from "./brand";
import { CoachApp } from "./coach-app";
import "../ghost/swing-view.css";

export const metadata: Metadata = {
  title: `${BRAND} for coaches`,
  description: "One fix, counted before and after. Set it at the end of a lesson, and two weeks later you both see if the number moved.",
  icons: { icon: "/coach/favicon.ico", apple: "/coach/touch-icon.png" },
};

export default function CoachRoute() {
  return <CoachApp />;
}
