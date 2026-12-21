/**
 * The game's screens and its flow: open, turn the camera on, get in the picture, raise a hand, warm up, play a minute,
 * see it, go again. Once the camera is on, everything can be done from where you stand.
 */
import { Court, flight, onCourt, WHITE, type Vec } from "./court";
import { drawnFigure, ease, figureOf, Playback, Recorder, wristOf, type Figure } from "./figure";
import { CameraError, Eyes, type Trouble } from "./pose";
import { AIM_MS, BOUNCE, COURT, multiplier, PACES, PLAIN, Rally, type Ball, type Feel, type PaceId, type RallyEvent } from "./rally";
import { Sound } from "./sound";
import { dayNumber, longDate, shortDate, Store } from "./store";
import { framing, raisedHand, SwingFinder, type Body, type Hand, type Point, type Reading } from "./swing";
import { cleanName, houseTake, pack, scoreAt, unpack, type Take } from "./take";

/** Set by the build. A preview copy has no address of its own, so it offers no links to friends. */
declare const RALLY_PREVIEW: boolean;

const $ = <T extends HTMLElement = HTMLElement>(id: string) => document.getElementById(id) as T;
type Kid = Node | string | null | false;
function el<K extends keyof HTMLElementTagNameMap>(tag: K, props: Record<string, unknown> = {}, ...kids: Kid[]): HTMLElementTagNameMap[K] {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(props)) {
    if (v === undefined || (v === false && !k.startsWith("aria-"))) continue;
    if (k.startsWith("on")) node.addEventListener(k.slice(2), v as EventListener); else node.setAttribute(k, v === true && !k.startsWith("aria-") ? "" : String(v));
  }
  node.append(...kids.filter((x): x is Node | string => x !== null && x !== false));
  return node;
}
const num = (n: number) => Math.round(n).toLocaleString("en-GB");
const box = (() => { try { const k = "ghost-rally:test"; localStorage.setItem(k, "1"); localStorage.removeItem(k); return localStorage; } catch { return null; } })();

type Stage = "home" | "trouble" | "frame" | "raise" | "warm" | "count" | "play" | "end";
interface Go { rally: Rally; start: number; ghost: Take; motion: Playback | null; rec: Recorder; shots: Take["shots"]; flights: Vec[][]; sweeps: Vec[][]; ghostAt: number; paused: number | null; bounced: Ball | null; missedEarly: number; missed: number; sides: number[] }

const court = new Court($<HTMLCanvasElement>("court")), sound = new Sound(), store = new Store(box);
const eyes = new Eyes($<HTMLVideoElement>("camera"), new URLSearchParams(location.search).has("cpu"));
const calm = matchMedia("(prefers-reduced-motion: reduce)"); court.calm = calm.matches; calm.addEventListener("change", () => { court.calm = calm.matches; });

let stage: Stage = "home", since = performance.now();
let pace: PaceId = store.data.pace, today = dayNumber();
/** Playing by tapping or the space bar, with no camera. */
let sofa = false;
let hand: Hand = "right", feel: Feel = { ...PLAIN }, finder = new SwingFinder(hand);
let friend: Take | null = null, lastPlayer: Take | null = null, guest = false;
let go: Go | null = null, warm: Warm | null = null, finished: { take: Take; go: Go; best: boolean } | null = null;
let body: Body | null = null, bodyAt = 0, points: Point[] | null = null, target: Figure | null = null, shown: Figure | null = null;
let trail: { t: number; at: Vec }[] = [], sweep: Vec[] = [], launched = false, tapFigure = -1e9;
let hold: { what: Hand | "both"; from: number } | null = null, holdShut = 0, steady = 0;
let lock: { release(): Promise<void> } | null = null;

sound.on = store.data.sound;

// ---------------------------------------------------------------- screens

function setStage(next: Stage) {
  stage = next; since = performance.now(); hold = null; holdShut = since + 700; steady = 0;
  document.body.dataset.stage = next;
  document.body.dataset.view = next === "home" || next === "end" || next === "trouble" ? "split" : "full";
  $("camera").hidden = next !== "frame";
  $("hud").hidden = next !== "play"; $("stop").hidden = next === "home" || next === "trouble" || next === "end";
  $("panel").hidden = document.body.dataset.view === "full";
  if (next !== "count") $("big").textContent = "";
  if (next !== "play" && next !== "warm") say("");
  progress(0); court.resize();
}
function say(text: string, sub = "") { if ($("call-line").textContent !== text) $("call-line").textContent = text; if ($("call-sub").textContent !== sub) $("call-sub").textContent = sub; }
function progress(share: number) { $("hold").style.transform = `scaleX(${share.toFixed(3)})`; }
function show(...kids: Kid[]) { const panel = $("panel"); panel.replaceChildren(...kids.filter((k): k is Node => !!k && typeof k !== "string")); panel.scrollTop = 0; }

function paceChoice() {
  const about: Record<PaceId, string> = { gentle: "Slow balls, always to your forehand.", club: "Quicker, and some come to your backhand.", fast: "As quick as a real rally." };
  const note = el("p", { class: "soft" }, about[pace]);
  const set = el("div", { class: "segments", role: "group", "aria-label": "Pace" });
  for (const p of Object.values(PACES)) set.append(el("button", { type: "button", "aria-pressed": p.id === pace, onclick: () => {
    pace = p.id; store.data.pace = p.id; store.save(); note.textContent = about[p.id]; for (const b of set.children) b.setAttribute("aria-pressed", String(b.textContent === p.name)); best(); startDemo();
  } }, p.name));
  return [set, note];
}
let best = () => {};

function home() {
  setStage("home"); today = dayNumber(); guest = false; eyes.close(); release();
  if (friend) pace = friend.pace;
  const bestLine = el("p", { class: "soft" });
  best = () => { const mine = store.mine(today, pace); bestLine.textContent = !mine ? "" : mine.day === today ? `Your best today: ${num(mine.score)}.` : `Your last ghost here: ${num(mine.score)} on ${shortDate(mine.day)}.`; };
  best();
  const report = store.report();
  show(
    el("p", { class: "label" }, "[ Ghost Rally ]"),
    friend ? el("h1", {}, `${friend.name || "A friend"} left you a ghost.`) : el("h1", {}, "Smash the wall with your swing."),
    friend ? el("p", { class: "lede" }, `${num(friend.score)} points at ${PACES[friend.pace].name.toLowerCase()} pace. Same balls, same wall, one minute. Race it.`)
      : el("p", { class: "lede" }, "Stand back from your camera with an empty hand and swing as the ball reaches you. A round takes one minute."),
    el("button", { type: "button", class: "main", onclick: () => void begin() }, "Turn on the camera"),
    el("p", { class: "soft" }, "The video stays on this device. It is never recorded or sent."),
    ...(friend ? [] : paceChoice()),
    friend ? el("button", { type: "button", class: "quiet", onclick: () => { friend = null; history.replaceState(null, "", location.pathname + location.search); home(); } }, "Play today's wall instead")
      : el("p", { class: "soft" }, `${longDate(today)}. Everyone gets the same wall today, and a new one tomorrow.`),
    bestLine,
    el("div", { class: "row" },
      el("button", { type: "button", class: "quiet", onclick: () => { sofa = true; sound.wake(); hand = "right"; feel = { ...PLAIN }; startWarm(); } }, "Play without a camera"),
      report ? el("button", { type: "button", class: "quiet", onclick: (e: Event) => { const at = e.currentTarget as HTMLElement; at.replaceWith(copyLine("How often you've played, to send to whoever asked:", report)); } }, "How often have I played?") : null),
    el("details", {}, el("summary", {}, "How the camera part works"),
      el("p", { class: "soft" }, "Your browser finds your shoulders, elbows and wrists in each picture, uses them for the game and throws the picture away. The page is locked so that it can't send anything to anyone. It runs Google's pose model, which is about 11 MB to download the first time."),
      el("p", { class: "soft" }, "A ghost you send holds a name, a score and where your shots landed. No video and no body positions.")),
  );
  startDemo();
  if (!(navigator as { connection?: { saveData?: boolean } }).connection?.saveData) void eyes.load().catch(() => {});
}

function copyLine(label: string, text: string) {
  const area = el("textarea", { readonly: true, rows: 3, "aria-label": label }); area.value = text;
  const button = el("button", { type: "button", onclick: () => void copy(text).then((ok) => { button.textContent = ok ? "Copied" : "Select the text above and copy it"; if (!ok) area.select(); }) }, "Copy");
  return el("div", { class: "copy" }, el("p", { class: "soft" }, label), area, button);
}
async function copy(text: string) { try { await navigator.clipboard.writeText(text); return true; } catch { return false; } }

const TROUBLE: Record<Trouble, [string, string]> = {
  denied: ["The camera is switched off for this page.", "Allow it with the camera button in your browser's address bar, or in your phone's settings for this browser. Then try again."],
  none: ["No camera found.", "Plug one in, or open this page on a phone or a laptop with a camera."],
  busy: ["The camera is busy.", "Another app is probably using it. Close video calls and camera apps, then try again."],
  blocked: ["This app's browser can't use the camera.", "Open the link in Safari or Chrome instead. The menu here usually has “Open in browser”."],
  load: ["The body tracker didn't load.", "Check your connection and try again. It is about 11 MB the first time."],
};
function trouble(kind: Trouble) {
  setStage("trouble");
  show(el("p", { class: "label" }, "[ Not yet ]"), el("h1", {}, TROUBLE[kind][0]), el("p", { class: "lede" }, TROUBLE[kind][1]),
    el("button", { type: "button", class: "main", onclick: () => void begin() }, "Try again"),
    el("div", { class: "row" }, el("button", { type: "button", class: "quiet", onclick: home }, "Back")));
}

async function begin() {
  sofa = false; sound.wake(); setStage("frame"); say("Turning on the camera", "Say yes when your browser asks.");
  const loaded = eyes.load();
  loaded.catch(() => {});
  try {
    await eyes.open(); void keepAwake();
    if (stage !== "frame") return;
    eyes.watch(onPicture);
    await loaded;
  } catch (e) { if (stage === "frame") { eyes.close(); trouble(e instanceof CameraError ? e.trouble : "busy"); } }
}
async function keepAwake() { try { lock = await (navigator as unknown as { wakeLock?: { request(k: "screen"): Promise<typeof lock> } }).wakeLock?.request("screen") ?? null; } catch { /* the screen may dim; nothing to do */ } }
function release() { void lock?.release().catch(() => {}); lock = null; }

// ---------------------------------------------------------------- the camera's news

function onPicture(t: number, found: Point[] | null) {
  points = found;
  const now = performance.now(), read = finder.push(t, found, eyes.aspect);
  body = read.body;
  if (body) { bodyAt = now; target = figureOf(body); }
  if (stage === "frame") inFrame(now);
  else if (stage === "raise" || stage === "end") raised(now);
  else if (stage === "warm" && warm) swung(warm.rally, now - warm.start, now, warm.start, read);
  else if (stage === "play" && go && go.paused === null) swung(go.rally, now - go.start, now, go.start, read);
}

function inFrame(now: number) {
  const f = framing(points, eyes.aspect);
  const tell = { none: ["Step into view", "Prop the screen up at about chest height and stand two big steps back."], close: ["Step back a little", "Head to hips in the picture is right."], far: ["Come a little closer", "Head to hips in the picture is right."], edge: ["Move to the middle", "Leave room for your arm on both sides."], top: ["Leave room above your head", "Tilt the screen back a little, or step back."], ok: ["Hold it there", "Check you can swing an empty hand without hitting anything or anyone."] }[f];
  say(tell[0], tell[1]);
  // Some rooms never give the ideal picture, so after a while a workable one will do.
  const fine = f === "ok" || (now - since > 15_000 && (f === "edge" || f === "top" || f === "close"));
  if (!fine) steady = 0; else if (!steady) steady = now;
  progress(steady ? Math.min(1, (now - steady) / 1600) : 0);
  if (steady && now - steady > 1600) { setStage("raise"); target = null; shown = null; }
}

function raised(now: number) {
  const up = raisedHand(points), can = now > holdShut && (stage === "raise" ? up !== null : up !== null && since + 1800 < now);
  if (!can) { hold = null; progress(0); }
  else if (!hold || hold.what !== up) hold = { what: up!, from: now };
  if (stage === "raise") say(up === "both" ? "Just the one hand" : "Raise the hand you'd hold a racket in", now - since > 9000 ? "Not seeing it? Press L or R, or tap that side of the screen." : "Keep it up for a second.");
  if (!hold || (stage === "raise" && up === "both")) return;
  progress(Math.min(1, (now - hold.from) / 900));
  if (now - hold.from < 900) return;
  const what = hold.what; hold = null;
  if (stage === "raise") pick(what as Hand);
  else if (what === "both") nextPlayer();
  else again();
}

function pick(which: Hand) { hand = which; finder = new SwingFinder(hand); feel = { ...PLAIN }; sound.tick(true); startWarm(); }

/** A swing seen by the camera, first as it passes full speed and again, more exactly, at its peak. */
function swung(rally: Rally, t: number, now: number, start: number, read: Reading) {
  const mark = read.swing ?? read.rise; if (!mark) return;
  const s = { at: mark.at - start, height: mark.height };
  if (launched) { if (read.swing) { launched = false; const timing = rally.refine(s); if (timing !== null) landed(rally, timing, read.swing.speed, s.height); if (rally.ball) redraw(rally.ball); } return; }
  const hit = rally.swing(s); if (hit?.kind !== "hit") return;
  launched = !read.swing; rally.delay(t); sent(rally, now);
  if (read.swing) landed(rally, hit.timing, read.swing.speed, s.height);
}

/** Tapping or pressing space instead of swinging. Where you point sets the height. */
let point = 0.5;
function tap() {
  const g = stage === "warm" ? warm : stage === "play" ? go : null; if (!sofa || !g || (g === go && go?.paused !== null)) return;
  const now = performance.now(), t = now - g.start, height = PLAIN.height + (0.5 - point) * 1.3;
  tapFigure = now;
  const hit = g.rally.swing({ at: t, height }); if (hit?.kind !== "hit") return;
  sent(g.rally, now); landed(g.rally, hit.timing, 0, height);
}

const MEET = (b: Ball): Vec => ({ x: b.from.x, y: b.from.y, z: COURT.player });
function sent(rally: Rally, now: number) {
  const b = rally.ball!; sound.hit(rally.streak, b.power);
  court.shot(flight(MEET(b), b.to), "you", b.power, now);
}
function redraw(b: Ball) { court.bend(flight(MEET(b), b.to)); }

function landed(rally: Rally, timing: number, speed: number, height: number) {
  if (speed) finder.learn(speed);
  if (warm && rally === warm.rally) warm.took(timing, height);
  else if (go) go.sides.push(timing);
}

// ---------------------------------------------------------------- warm-up

interface Warm { rally: Rally; start: number; took(timing: number, height: number): void; passed(): void; bounced: Ball | null }
function startWarm() {
  setStage("warm"); court.clearEffects(); trail = [];
  const first = !store.data.learned, rally = new Rally({ day: 1, pace: "gentle", hand, feel, endless: true });
  // The first swing has no "usual" speed to be judged by, so a hand going back could count. Three swings settle it.
  const marks: number[] = [], heights: number[] = [], need = first || guest ? 3 : 2;
  let part: "time" | "early" | "late" | "done" = "time", tries = 0, unseen = 0;
  const lesson = () => {
    const left = hand === "right" ? "left" : "right", right = hand === "right" ? "right" : "left", key = sofa ? "Tap or press space" : "Swing";
    if (unseen >= 2 && !sofa) say("Didn't see that one", "Swing across your body, elbow and all, in good light.");
    else if (part === "time") say(`${key} as the ring closes`, marks.length ? `${need - marks.length} more` : sofa ? "Point higher or lower to aim up or down." : "Any size of swing. Gentle counts the same.");
    else if (part === "early") say(`${key} a touch early`, `Early goes ${left}.`);
    else if (part === "late") say(`${key} a touch late`, `Late goes ${right}.`);
    else say("That's all of it", sofa ? "Break the wall. The lit tile is worth more." : "Hand high hits high, hand low hits low. The lit tile is worth more.");
  };
  const next = () => { tries = 0; part = part === "time" ? (first ? "early" : "done") : part === "early" ? "late" : "done"; if (part === "done") { store.data.learned = true; store.save(); setTimeout(() => { if (stage === "warm") countDown(); }, first ? 2200 : 900); } };
  warm = { rally, start: performance.now() + 500, bounced: null, passed() { unseen++; lesson(); }, took(timing, height) {
    unseen = 0;
    if (part === "time") {
      marks.push(timing); heights.push(height);
      if (marks.length >= need) {
        const mid = (a: number[]) => { const s = [...a].sort((x, y) => x - y); return s.length % 2 ? s[s.length >> 1] : (s[s.length / 2 - 1] + s[s.length / 2]) / 2; };
        feel = { offset: Math.max(-200, Math.min(200, mid(marks))), height: sofa ? PLAIN.height : Math.max(0.1, Math.min(1, mid(heights))) };
        if (sofa) feel.offset = 0;
        rally.feel = feel; next();
      }
    } else if (part === "early" || part === "late") {
      const good = part === "early" ? timing < -AIM_MS * 0.3 : timing > AIM_MS * 0.3;
      if (good || ++tries >= 3) next();
    }
    lesson();
  } };
  lesson();
}

// ---------------------------------------------------------------- a round

function rival(day: number): Take {
  if (lastPlayer && lastPlayer.pace === pace && lastPlayer.day === day) return lastPlayer;
  if (friend) return friend;
  return (!sofa && store.mine(day, pace)) || houseTake(day, pace);
}
function countDown() {
  setStage("count"); warm = null; court.clearEffects(); trail = [];
  const at = performance.now(); let n = 4;
  const tick = () => {
    if (stage !== "count") return; n--;
    if (n) { $("big").textContent = String(n); sound.tick(); setTimeout(tick, Math.max(0, at + (4 - n) * 800 - performance.now())); }
    else { sound.tick(true); startRound(); }
  };
  tick();
}
function startRound() {
  const day = friend?.day ?? today, ghost = rival(day);
  setStage("play"); launched = false;
  go = { rally: new Rally({ day, pace, hand, feel }), start: performance.now(), ghost, motion: ghost.motion ? new Playback(ghost.motion) : null, rec: new Recorder(), shots: [], flights: [], sweeps: [], ghostAt: 0, paused: null, bounced: null, missedEarly: 0, missed: 0, sides: [] };
  bodyAt = performance.now(); $("ghost-name").textContent = ghostName(ghost); hud();
}
const ghostName = (g: Take) => (g.house ? "House ghost (computer)" : g === lastPlayer ? "Last player" : g === friend ? `${g.name || "Friend"}'s ghost` : g.day === today ? "Your best today" : `Your ghost, ${shortDate(g.day)}`);

function hud() {
  if (!go) return;
  const t = now0(go), left = Math.max(0, Math.ceil((go.rally.length - t) / 1000)), m = multiplier(go.rally.streak);
  const put = (id: string, text: string) => { const n = $(id); if (n.textContent !== text) n.textContent = text; };
  put("score", num(go.rally.score)); put("ghost-score", num(scoreAt(go.ghost, t))); put("clock", String(left)); put("mult", m > 1 ? `×${m}` : "");
  $("hud").dataset.last = String(left <= 10);
}
const now0 = (g: Go) => (g.paused ?? performance.now()) - g.start;

function happen(events: RallyEvent[], now: number, real: Go | null) {
  for (const e of events) {
    if (e.kind === "wall") {
      sound.wall(e.broken.length + e.cracked.length, e.streak, e.bonus); court.impact(e.at, "you", e.power ? 1.7 : 1, now);
      for (const tile of e.broken) court.smash(tile, e.at, now);
      if (real) {
        court.say(`+${num(e.points)}`, { ...e.at, z: 0 }, WHITE, e.bonus || e.power ? 1.3 : 1, now);
        real.shots.push({ t: e.t, x: e.at.x, y: e.at.y, gain: e.points });
      }
    } else if (e.kind === "clear") {
      sound.clear(); if (real) { real.shots[real.shots.length - 1].gain += e.points; court.say(`Wall ${e.wall} down +${num(e.points)}`, { x: 0, y: 2.6, z: 0 }, WHITE, 1.9, now); }
    } else if (e.kind === "miss") {
      sound.miss(); launched = false; if (!real) warm?.passed(); else { real.missed++; if (e.why === "early") real.missedEarly++; }
      if (e.why === "early") court.say("Too early", { x: 0, y: 2.6, z: 0 }, WHITE, 1.4, now);
    } else if (e.kind === "end" && real) endRound(real);
  }
}
function bounce(g: { bounced: Ball | null; rally: Rally }, t: number) {
  const b = g.rally.ball; if (b?.phase !== "in" || g.bounced === b || t < b.start + (b.end - b.start) * BOUNCE) return;
  g.bounced = b; if (stage !== "home") sound.bounce();
}

function endRound(g: Go) {
  const take: Take = { day: g.rally.day, pace, hand, name: store.data.name, score: g.rally.score, wall: g.rally.wall, shots: g.shots, motion: sofa ? undefined : g.rec.done() };
  const best = !sofa && !guest && store.finish(take, today);
  finished = { take, go: g, best }; go = null;
  sound.end(take.score > g.ghost.score); endScreen();
}

/** One thing to try next, worked out from the round itself. */
function advice(g: Go): string {
  const seen = g.rally.hits + g.missed, right = hand === "right" ? "right" : "left", left = hand === "right" ? "left" : "right";
  if (!sofa && eyes.fps && eyes.fps < 18) return `Your camera only managed ${Math.round(eyes.fps)} pictures a second, so swings read late. More light usually fixes it.`;
  if (g.missed > seen * 0.3) return g.missedEarly > g.missed / 2 ? "Most of the balls you missed, you swung too soon. Wait for the ring." : `${g.missed} balls got past you. Swing as the ring closes, even a small one.`;
  const mean = g.sides.reduce((a, b) => a + b, 0) / Math.max(1, g.sides.length);
  if (g.sides.length > 8 && Math.abs(mean) > 45) return mean < 0 ? `Most shots went ${left}. Wait a touch longer to reach the ${right} side.` : `Most shots went ${right}. Swing a touch sooner to reach the ${left} side.`;
  if (g.rally.best < 10) return "Points multiply every four balls in a row. Safe shots first, then the lit tile.";
  return "Go for the lit tile: it's worth 250 before the multiplier.";
}

function endScreen() {
  const { take, go: g, best } = finished!; setStage("end");
  const gap = take.score - g.ghost.score, name = g.ghost.house ? "the house ghost" : g.ghost === lastPlayer ? "the last player" : g.ghost === friend ? `${friend.name || "your friend"}'s ghost` : "your ghost";
  const seen = g.rally.hits + g.missed, share = el("div", { class: "share" });
  const fact = (k: string, v: string) => el("div", {}, el("dt", {}, k), el("dd", {}, v));
  show(
    el("p", { class: "label" }, best ? "[ New best on this wall ]" : guest ? "[ Guest round ]" : sofa ? "[ No camera, not saved ]" : "[ Time ]"),
    el("p", { class: "total" }, num(take.score)),
    el("h2", {}, gap > 0 ? `You beat ${name} by ${num(gap)}.` : gap === 0 ? `Dead level with ${name}.` : `${name[0].toUpperCase()}${name.slice(1)} won by ${num(-gap)}.`),
    el("dl", {}, fact("Balls hit", `${g.rally.hits} of ${seen}`), fact("Best run", String(g.rally.best)), fact("Tiles broken", String(g.rally.broken)), fact("Walls down", String(g.rally.wall - 1))),
    el("p", {}, advice(g)),
    sofa ? null : el("p", { class: "gesture" }, "Raise your hand to go again. Raise both for the next player."),
    el("div", { class: "row" },
      el("button", { type: "button", class: "main", onclick: again }, "Go again"),
      el("button", { type: "button", onclick: nextPlayer }, "Next player"),
      RALLY_PREVIEW || sofa ? null : el("button", { type: "button", onclick: () => sendGhost(share, take) }, "Send your ghost"),
      RALLY_PREVIEW ? null : el("button", { type: "button", onclick: () => void savePicture(take, g) }, "Save the picture")),
    share,
    el("div", { class: "row" }, el("button", { type: "button", class: "quiet", onclick: () => { lastPlayer = null; sofa = false; home(); } }, "Back to the start")),
  );
}
function again() { finished = null; sound.wake(); countDown(); }
function nextPlayer() {
  lastPlayer = finished?.take ?? lastPlayer; guest = true; finished = null; sound.wake();
  if (sofa) return countDown();
  setStage("raise"); target = null; shown = null;
}

function sendGhost(at: HTMLElement, take: Take) {
  const input = el("input", { type: "text", maxlength: 14, autocomplete: "given-name", id: "ghost-sender", value: store.data.name });
  const button = el("button", { type: "submit" }, "share" in navigator ? "Send" : "Copy the link"), note = el("p", { class: "soft", role: "status" });
  const form = el("form", { onsubmit: (e: Event) => { e.preventDefault(); void (async () => {
    store.data.name = cleanName(input.value); store.save();
    const url = `${location.origin}${location.pathname}#${pack({ ...take, name: store.data.name })}`, text = `Race my ghost: ${num(take.score)} in one minute. You swing at your camera, no racket.`;
    if (navigator.share) { try { await navigator.share({ title: "Ghost Rally", text, url }); note.textContent = "Sent."; return; } catch (err) { if ((err as DOMException).name === "AbortError") return; } }
    if (await copy(`${text} ${url}`)) note.textContent = "Link copied. Paste it to a friend."; else at.append(copyLine("Copy this and send it:", `${text} ${url}`));
  })(); } }, el("label", { for: "ghost-sender" }, "Your name on the ghost"), input, button);
  at.replaceChildren(form, note); input.focus();
}

async function savePicture(take: Take, g: Go) {
  const c = document.createElement("canvas"); c.width = 1080; c.height = 1350; const p = c.getContext("2d")!;
  p.fillStyle = "#000"; p.fillRect(0, 0, 1080, 1350);
  court.exposure(p, 1080, 1350, g.flights, g.sweeps, ghostFlights(g.ghost), 1, 0.12);
  p.fillStyle = "#edeff5"; p.textBaseline = "alphabetic"; p.font = "200 150px ghost-body, sans-serif"; p.fillText(num(take.score), 70, 1210);
  p.font = "400 28px ghost-mono, monospace"; p.fillStyle = "#a9b0be"; p.fillText(`GHOST RALLY  ${shortDate(take.day).toUpperCase()}  ${PACES[take.pace].name.toUpperCase()}`, 74, 1280);
  p.fillText("60 SECONDS OF SWINGS, ONE PICTURE", 74, 90);
  const blob = await new Promise<Blob | null>((ok) => c.toBlob(ok, "image/png")); if (!blob) return;
  const file = new File([blob], "ghost-rally.png", { type: "image/png" });
  if (navigator.canShare?.({ files: [file] }) && matchMedia("(pointer: coarse)").matches) { try { await navigator.share({ files: [file] }); return; } catch (e) { if ((e as DOMException).name === "AbortError") return; } }
  const url = URL.createObjectURL(blob); el("a", { href: url, download: file.name }).click(); setTimeout(() => URL.revokeObjectURL(url), 10_000);
}
const ghostFlights = (g: Take) => g.shots.map((s) => flight({ x: g.hand === "right" ? 0.62 : -0.62, y: 1.1, z: COURT.player }, s));

// ---------------------------------------------------------------- the opening page's demo: the computer plays alone

let demo: { rally: Rally; start: number; ball: Ball | null; swing: { at: number; height: number } | null; hitAt: number; bounced: Ball | null } | null = null;
function startDemo() {
  court.clearEffects();
  demo = { rally: new Rally({ day: friend?.day ?? today, pace: friend?.pace ?? pace, hand: "right", endless: true }), start: performance.now(), ball: null, swing: null, hitAt: -1e9, bounced: null };
}
function runDemo(now: number) {
  const d = demo!; let t = now - d.start; if (t > 5000 + (d.rally.ball?.end ?? 0)) { startDemo(); return; }
  for (const e of d.rally.update(t)) if (e.kind === "wall") { court.impact(e.at, "ghost", 1, now); for (const tile of e.broken) court.smash(tile, e.at, now); }
  t = now - d.start; const b = d.rally.ball;
  if (b?.phase === "in" && d.ball !== b) {
    d.ball = b; const tile = d.rally.bonus, x = tile ? -COURT.width / 2 + (tile.col + 0.5) * (COURT.width / 7) : 0;
    d.swing = { at: b.end + (x / (COURT.width / 2)) * AIM_MS * b.side, height: PLAIN.height + (tile ? (1.5 - tile.row) * 0.35 : 0) }; d.hitAt = d.swing.at;
  }
  if (d.swing && t >= d.swing.at) { const hit = d.rally.swing(d.swing); d.swing = null; if (hit && d.rally.ball) court.shot(flight(MEET(d.rally.ball), d.rally.ball.to), "ghost", false, now); }
}

// ---------------------------------------------------------------- every frame

let before = performance.now();
function frame(now: number) {
  requestAnimationFrame(frame);
  const dt = Math.min(100, now - before); before = now;
  if (stage === "home" || stage === "trouble") {
    if (!demo) startDemo(); if (court.calm && now - demo!.start > 1200) { return; }
    runDemo(now); const d = demo!, t = now - d.start;
    court.draw({ t, rally: d.rally, hand: "right", you: drawnFigure(t - d.hitAt, t, "right"), trail: demoTrail(now, t, d.hitAt), ghost: null, cue: 1, demo: true }, now);
    return;
  }
  if (stage === "frame") { court.outline(points, eyes.aspect, hand); if (eyes.progress < 1 && eyes.live) { say("Getting ready", `${Math.round(eyes.progress * 100)}% of the body tracker loaded. Next time is quicker.`); progress(eyes.progress); } return; }
  if (target) { shown = ease(shown, target, 1 - Math.exp(-dt / 26)); }
  if (sofa) shown = drawnFigure(now - tapFigure, now, hand);
  if (stage === "end" && finished) { const u = court.calm ? 1 : Math.min(1, (now - since) / 1800); court.blank(); court.exposureHere(finished.go.flights, finished.go.sweeps, ghostFlights(finished.go.ghost), u); return; }

  const g = stage === "warm" ? warm : stage === "play" ? go : null, running = !g || !go || go.paused === null;
  if (shown && running) { const w = shown[wristOf(hand)]; if (w.on) { const at = onCourt(w.x, w.y); trail.push({ t: now, at }); if (trail.length > 90) trail.shift(); if (go) sweep.push(at); } }
  if (go) presence(go, now);
  if (!g) { court.draw({ t: 0, rally: null, hand, you: shown, trail, ghost: null, cue: 0 }, now); return; }
  const t = go && g === go ? now0(go) : now - g.start;
  if (running) {
    const was = g.rally.ball;
    happen(g.rally.update(t), now, g === go ? go : null); bounce(g, t);
    if (go && was?.phase === "out" && g.rally.ball !== was) { go.flights.push(flight(MEET(was), was.to)); if (sweep.length > 4 && !sofa) go.sweeps.push(sweep.filter((_, i) => i % 2 === 0)); sweep = []; }
    else if (g === warm && g.rally.ball?.phase === "in") sweep = [];
  }
  if (!go) { if (stage === "warm") court.draw({ t, rally: g.rally, hand, you: shown, trail, ghost: null, cue: 1 }, now); return; }
  if (shown && running && !sofa) go.rec.add(t, shown);
  hud();
  court.draw({ t, rally: go.rally, hand, you: shown, trail, ghost: runGhost(go, t, now, running), cue: 1 }, now);
}

function demoTrail(now: number, t: number, hitAt: number) {
  const list: { t: number; at: Vec }[] = [];
  for (let back = 480; back >= 0; back -= 20) { const w = drawnFigure(t - back - hitAt, t - back, "right")[wristOf("right")]; list.push({ t: now - back, at: onCourt(w.x, w.y) }); }
  return list;
}

/** Play the ghost's shots as the clock passes them, and find its body for this moment. */
function runGhost(g: Go, t: number, now: number, running: boolean): Figure {
  const out = PACES[g.ghost.pace].out, side = hand === "right" ? 1 : -1; let near = 1e9;
  for (const s of g.ghost.shots) {
    const left = s.t - out; if (Math.abs(t - left) < Math.abs(near)) near = t - left;
    if (running && left > g.ghostAt && left <= t) court.shot(flight({ x: 0.62 * side - court.apart * side, y: 1.1, z: COURT.player - 0.9 }, s), "ghost", false, now);
    if (running && s.t > g.ghostAt && s.t <= t) court.impact(s, "ghost", 0.6, now);
  }
  if (running) g.ghostAt = t;
  return g.motion?.at(t) ?? drawnFigure(near, t, g.ghost.hand);
}

/** The clock stops while the tab is hidden or you are out of the picture, so nobody loses a round to the doorbell. */
function presence(g: Go, now: number) {
  const gone = document.hidden || (!sofa && now - bodyAt > 1500);
  if (gone && g.paused === null) { g.paused = Math.min(now, bodyAt + 1500); steady = 0; say("Paused", "Step back into the picture."); }
  if (!gone && g.paused !== null) { if (!steady) steady = now; if (now - steady > 900) { g.start += now - g.paused; g.paused = null; say(""); } }
}

// ---------------------------------------------------------------- buttons, keys and the first page

document.addEventListener("visibilitychange", () => { if (document.hidden && go && go.paused === null) { go.paused = performance.now(); steady = 0; if (sofa) say("Paused", ""); } else if (!document.hidden && eyes.live) void keepAwake(); });
addEventListener("resize", () => court.resize());
addEventListener("keydown", (e) => {
  if (stage === "raise" && /^[lr]$/i.test(e.key)) { pick(e.key.toLowerCase() === "l" ? "left" : "right"); return; }
  if (e.key === "Escape" && !$("stop").hidden) { stop(); return; }
  if ((e.key === " " || e.key === "Enter") && sofa && (stage === "warm" || stage === "play") && !e.repeat) { e.preventDefault(); tap(); }
  if ((e.key === "ArrowUp" || e.key === "ArrowDown") && sofa && stage !== "end") { e.preventDefault(); point = Math.max(0, Math.min(1, point + (e.key === "ArrowUp" ? -0.2 : 0.2))); }
});
$("court").addEventListener("pointermove", (e) => { point = e.clientY / innerHeight; });
$("court").addEventListener("pointerdown", (e) => { point = e.clientY / innerHeight; if (stage === "raise") pick(e.clientX < innerWidth / 2 ? "left" : "right"); else tap(); });
function stop() { go = null; warm = null; lastPlayer = null; sofa = false; court.clearEffects(); home(); }
$("stop").addEventListener("click", stop);
const mute = () => { $("sound").textContent = sound.on ? "Sound on" : "Sound off"; $("sound").setAttribute("aria-pressed", String(sound.on)); };
$("sound").addEventListener("click", () => { sound.on = !sound.on; store.data.sound = sound.on; store.save(); sound.wake(); mute(); });
addEventListener("hashchange", () => { if (stage === "home") { friend = unpack(location.hash.slice(1)); home(); } });

/** For the browser test (tests/): what is going on, and a way to stand in for the camera. */
export const peek = () => { const g = go ?? warm; return { stage, hand, feel, usual: finder.usual, start: g?.start ?? 0, rally: g?.rally ?? null, ghost: go?.ghost ?? null, eyes }; };
export { onPicture };

mute();
friend = unpack(location.hash.slice(1));
void document.fonts?.load("500 20px ghost-mono").catch(() => {});
home();
requestAnimationFrame(frame);
