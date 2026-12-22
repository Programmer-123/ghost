/** The page's words and buttons, shared by the solo game (main.ts) and the two-player one (versus.ts). */
import { PARTS, type Grade, type Part, type Tally } from "./match";

export const $ = <T extends HTMLElement = HTMLElement>(id: string) => document.getElementById(id) as T;
export type Kid = Node | string | null | false;
export function el<K extends keyof HTMLElementTagNameMap>(tag: K, props: Record<string, unknown> = {}, ...kids: Kid[]): HTMLElementTagNameMap[K] {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(props)) {
    if (v === undefined || (v === false && !k.startsWith("aria-"))) continue;
    if (k.startsWith("on")) node.addEventListener(k.slice(2), v as EventListener); else node.setAttribute(k, v === true && !k.startsWith("aria-") ? "" : String(v));
  }
  node.append(...kids.filter((x): x is Node | string => x !== null && x !== false));
  return node;
}
export const put = (id: string, text: string) => { const n = $(id); if (n.textContent !== text) n.textContent = text; };

/** What each part is called, how to do it, and the short word said when it is missing. */
/** `court` is for a real racket, which the camera can't see: the exact words aryan approved in the cue library on 22 Dec 2026. Nothing there covers meeting it in front. */
export const PART: Record<Part, { name: string; how: string; fix: string; court?: string }> = {
  up: { name: "Hand up early", how: "Get your hand up behind you, as high as your shoulder, before the ball bounces. Then the swing only has to come down and through.", fix: "Hand up sooner", court: "Get your racket up early and keep it up as you move to the ball." },
  front: { name: "Meet it in front", how: "Hit the ball just ahead of your front hip, at the top of its bounce. Wait for a slow one.", fix: "Meet it in front" },
  through: { name: "Swing through", how: "Don't stop at the ball. Let your hand carry on and come up in front of your chest.", fix: "Swing through", court: "Finish with your racket pointing along the line to your target." },
};
export function say(line: string, sub = "", tone: "" | "fix" | "you" = "") { put("call-line", line); put("call-sub", sub); $("call").dataset.tone = tone; }
export function progress(share: number) { $("hold").style.transform = `scaleX(${share.toFixed(3)})`; }
export function show(...kids: Kid[]) { const panel = $("panel"); panel.replaceChildren(...kids.filter((k): k is Node => !!k && typeof k !== "string")); panel.scrollTop = 0; }
export const button = (text: string, onclick: () => void, main = false) => el("button", { type: "button", class: main ? "main" : undefined, onclick }, text);
export const quiet = (text: string, onclick: (e: Event) => void) => el("button", { type: "button", class: "quiet", onclick }, text);
export const label = (text: string) => el("p", { class: "label" }, `[ ${text} ]`);
export const voice = (text: string) => el("p", { class: "voice" }, text);
/** What to take to a real court from the part that went wrong. */
export const onCourt = (p: Part | null) => (p && PART[p].court ? el("p", { class: "soft" }, el("b", {}, "On court, with a racket. "), PART[p].court!) : null);

/** One thing to change, never two: the first part of the swing that went wrong. */
export function fixOf(g: Grade, short: boolean): [string, Part] {
  if (!g.up) return [PART.up.fix, "up"]; if (!g.front) return [g.timing < 0 ? "Wait for it" : "Meet it sooner", "front"]; return [short ? "Stop it short" : PART.through.fix, "through"];
}

export const facts = (tally: Tally) => el("dl", {}, ...PARTS.map((p) => el("div", {}, el("dt", {}, PART[p].name), el("dd", {}, tally[p].of ? `${tally[p].good} of ${tally[p].of}` : "–"))));
