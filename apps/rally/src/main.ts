/**
 * The game's screens and its flow. One hand in the air starts everything, so it can all be done from three metres away:
 * camera on, get in the picture, raise your hand, three, two, one, and the first ball is on its way. There is no lesson first:
 * the guide swings along in cyan and fades as you get each part right.
 */
import { Court, WHITE, type Path } from "./court";
import { ease, figureOf, guideFigure, type Figure } from "./figure";
import { Duel, Lateness, levelOf, LEVELS, Match, PARTS, POINTS, seriesFor, weakest, weekOf, type Ball, type Flight, type Grade, type Happening, type Level, type LevelId, type Part, type Senses } from "./match";
import { CameraError, Eyes, type Trouble } from "./pose";
import { Shape } from "./shape";
import { Sound } from "./sound";
import { dayNumber, Store } from "./store";
import { BodyReader, framing, raisedHand, type Body, type Hand, type Point } from "./swing";
import { $, button, el, facts, fixOf, label, onCourt, PART, progress, put, quiet, say, show, voice } from "./ui";
import { Live, type LiveFlight } from "./live";
import { Versus } from "./versus";

const box = (() => { try { const k = "ghost-rally:test"; localStorage.setItem(k, "1"); localStorage.removeItem(k); return localStorage; } catch { return null; } })();

type Stage = "home" | "trouble" | "frame" | "raise" | "count" | "play" | "end";
/** Two people in one rally, a match against the computer, two people taking turns, the week's twelve balls, or ten balls on one part. */
type Plan = { kind: "live" } | { kind: "match" } | { kind: "duel" } | { kind: "week" } | { kind: "lesson"; part: Part; before: { good: number; of: number } };
interface Player { hand: Hand | null; late: Lateness; tally: Match["tally"]; paths: Path[]; off: number[]; /** How often each part has gone right lately, 0 to 1. The guide fades as this rises. */ skill: Record<Part, number> }
interface Go { match: Match; start: number; paused: number | null; lit: Record<Part, boolean | null>; ball: Flight | null; met: number; ready: boolean; run: number; blind: number; hitAt: number; spoke: number; tilt: number }

/** Two people and the week's twelve use the same middling pace, so neither depends on who you have beaten. */
const EVEN: Level = { ...LEVELS[0], name: "The balls", time: 2000, hop: 500, window: 120 };
const WEEK_BALLS = 12, LESSON_BALLS = 10, FULL_MARKS = WEEK_BALLS * 5;

const court = new Court($<HTMLCanvasElement>("court")), sound = new Sound(), store = new Store(box);
const eyes = new Eyes($<HTMLVideoElement>("camera"), new URLSearchParams(location.search).has("cpu"));
const calm = matchMedia("(prefers-reduced-motion: reduce)"); court.calm = calm.matches; calm.addEventListener("change", () => { court.calm = calm.matches; });

let stage: Stage = "home", since = performance.now(), plan: Plan = { kind: "match" }, level: LevelId = store.data.level;
/** Playing with the space bar or a finger, with no camera. */
let sofa = false;
const fresh = (offset: number): Player => ({ hand: null, late: new Lateness(offset), tally: { up: { good: 0, of: 0 }, front: { good: 0, of: 0 }, through: { good: 0, of: 0 } }, paths: [], off: [], skill: { up: 0, front: 0, through: 0 } });
let players: Player[] = [fresh(store.data.offset)], duel: Duel | null = null, go: Go | null = null;
let reader = new BodyReader(), shape = new Shape("right"), body: Body | null = null, bodyAt = 0, points: Point[] | null = null, target: Figure | null = null, shown: Figure | null = null;
let hold: { what: Hand | "both"; from: number } | null = null, holdShut = 0, steady = 0, actions: { one: () => void; both: () => void } | null = null;
let press = { from: -1e9, to: -1e9, held: false, short: false, y: 0 };
let result: { paths: Path[]; hand: Hand; fix: Part | null; whose?: string } | null = null, lock: { release(): Promise<void> } | null = null;
sound.on = store.data.sound;
const versus = new Versus({ court, sound, store, eyes, stage: () => stage, setStage, home: () => home() }), live = () => plan.kind === "live" && stage !== "home";

const me = () => players[duel ? duel.turn : 0], handNow = (): Hand => me().hand ?? "right";

// ---------------------------------------------------------------- screens

function setStage(next: Stage) {
  stage = next; document.body.dataset.hand = handNow(); document.body.dataset.plan = next === "home" ? "" : plan.kind; since = performance.now(); hold = null; holdShut = since + 700; steady = 0;
  document.body.dataset.stage = next; document.body.dataset.view = next === "home" || next === "end" || next === "trouble" ? "split" : "full";
  $("hud").hidden = next !== "play" && next !== "count"; $("parts").hidden = $("hud").hidden || live(); $("sides").hidden = !live() || next === "end" || next === "trouble"; $("turns").hidden = !live() || next !== "frame"; if (next !== "frame") $("lens").hidden = true; fullness(); $("stop").hidden = next === "home" || next === "trouble" || next === "end";
  $("panel").hidden = document.body.dataset.view === "full"; if (next !== "count") put("big", "");
  if (next !== "play") say(""); progress(0); court.resize();
}
function home() {
  setStage("home"); eyes.close(); release(); sofa = false; duel = null; go = null; result = null; players = [fresh(store.data.offset)]; court.clear(); court.pair(false);
  const about = el("p", { class: "soft" }), set = el("div", { class: "segments", role: "group", "aria-label": "Computer opponent" }), main = button("", () => begin({ kind: "match" })), report = store.report();
  const pick = (l: Level) => { level = l.id; store.data.level = l.id; store.save(); main.textContent = `Play ${l.name}`; about.textContent = `Computer opponent. ${l.about}${store.data.beaten.includes(l.id) ? " You have beaten them." : ""}`; for (const b of set.children) b.setAttribute("aria-pressed", String(b.textContent === l.name)); };
  for (const l of LEVELS) set.append(el("button", { type: "button", onclick: () => pick(l) }, l.name)); pick(levelOf(level));
  const week = weekOf(dayNumber()), best = store.best(week), tonight = store.tonight(), both = !upright();
  show(
    label("Ghost Rally"), el("h1", {}, "The better swing wins."),
    el("p", { class: "lede" }, both ? "Two people, one camera, one ball. A squash rally with empty hands, where the shape of your swing decides the point. How hard you hit changes nothing." : "A squash forehand with an empty hand, in front of your camera. The shape of your swing decides the point. How hard you hit changes nothing."),
    el("div", { class: "row" }, button("Two players", () => begin({ kind: both ? "live" : "duel" }), true), el("span", { class: "soft" }, both ? "Side by side, in the same rally." : "Taking turns. For both at once, use a laptop or a TV.")),
    el("p", { class: "soft" }, "The video stays on this device. It is never recorded or sent."),
    tonight ? el("p", { class: "soft" }, tonight) : null,
    el("p", { class: "label over" }, "On your own"), set, about,
    el("div", { class: "row" }, main, button("This week's twelve balls", () => begin({ kind: "week" }))), el("p", { class: "soft" }, best === null ? "The twelve are the same for everyone, new on Monday." : `Your best this week: ${best} of ${FULL_MARKS}.`),
    el("div", { class: "row" }, both ? quiet("Two players, taking turns", () => begin({ kind: "duel" })) : null, quiet("Play without a camera", () => { sofa = true; sound.wake(); plan = { kind: "match" }; pickHand("right"); }),
      report ? quiet("How often have I played?", (e) => (e.currentTarget as HTMLElement).replaceWith(copyLine("How often you've played, to send to whoever asked:", report))) : null),
    el("details", {}, el("summary", {}, "What it looks for"),
      ...PARTS.map((p) => el("p", { class: "soft" }, el("b", {}, `${PART[p].name}. `), PART[p].how)),
      el("p", { class: "soft" }, "It can't see a racket's face, your grip, your wrist or a real ball, and nobody has tested yet whether playing this helps on a real court.")),
    el("details", {}, el("summary", {}, "How the camera part works"),
      el("p", { class: "soft" }, "Your browser finds your shoulders, elbows and hands in each picture, uses them for the game and throws the picture away. It runs Google's pose model, about 11 MB the first time.")),
  );
  if (!(navigator as { connection?: { saveData?: boolean } }).connection?.saveData) void eyes.load().catch(() => {});
}

function copyLine(name: string, text: string) {
  const area = el("textarea", { readonly: true, rows: 3, "aria-label": name }); area.value = text;
  const b = button("Copy", () => void navigator.clipboard.writeText(text).then(() => { b.textContent = "Copied"; }, () => { b.textContent = "Select the text above and copy it"; area.select(); }));
  return el("div", { class: "copy" }, el("p", { class: "soft" }, name), area, b);
}

const TROUBLE: Record<Trouble, [string, string]> = {
  denied: ["The camera is switched off for this page.", "Allow it with the camera button in your browser's address bar, or in your phone's settings for this browser. Then try again."],
  none: ["No camera found.", "Plug one in, or open this page on a phone or a laptop with a camera."],
  busy: ["The camera is busy.", "Another app is probably using it. Close video calls and camera apps, then try again."],
  blocked: ["This app's browser can't use the camera.", "Open the link in Safari or Chrome instead. The menu here usually has “Open in browser”."],
  lost: ["The camera stopped.", "Plug it back in, or if it was a phone, put it back where it was. Then try again."],
  load: ["The body tracker didn't load.", "Check your connection and try again. It is about 11 MB the first time."],
};
function trouble(kind: Trouble) {
  setStage("trouble");
  show(label("Not yet"), el("h1", {}, TROUBLE[kind][0]), el("p", { class: "lede" }, TROUBLE[kind][1]), button("Try again", () => begin(plan), true), quiet("Back", home));
}

function begin(what: Plan) {
  plan = what; sofa = false; sound.wake(); court.pair(false); go = null; result = null; if (what.kind === "live") versus.begin(); duel = what.kind === "duel" ? new Duel(Date.now() % 100_000) : null;
  players = duel ? [fresh(store.data.offset), fresh(store.data.offset)] : [fresh(store.data.offset)]; void openCamera();
}
async function openCamera() {
  setStage("frame"); say("Turning on the camera", "Say yes when your browser asks.");
  const two = plan.kind === "live", mine = plan, loaded = two ? eyes.loadPair() : eyes.load(); loaded.catch(() => {});
  try {
    await eyes.open(two); void keepAwake(); if (stage !== "frame" || plan !== mine) { if (stage === "home") { eyes.close(); release(); } return; }
    if (two) eyes.watchPair((who, t, found) => versus.see(who, t, found), () => versus.turn); else eyes.watch(onPicture);
    void eyes.lenses().then((all) => { $("lens").hidden = stage !== "frame" || all.length < 2; }); await loaded;
  }
  catch (e) { if (stage === "frame") { eyes.close(); trouble(e instanceof CameraError ? e.trouble : "busy"); } }
}
async function keepAwake() { try { lock = await (navigator as unknown as { wakeLock?: { request(k: "screen"): Promise<typeof lock> } }).wakeLock?.request("screen") ?? null; } catch { /* the screen may dim; nothing to do */ } }
/** A phone held upright has no room for two people side by side. */
const upright = () => innerHeight > innerWidth;
function fullness() { $("full").hidden = !document.fullscreenEnabled || !!document.fullscreenElement || upright() || !(stage === "home" || stage === "frame"); }
eyes.onLost = () => { if (stage !== "home" && stage !== "trouble") { eyes.close(); go = null; trouble("lost"); } };
function release() { void lock?.release().catch(() => {}); lock = null; }

// ---------------------------------------------------------------- the camera's news

function onPicture(t: number, found: Point[] | null) {
  points = found; const now = performance.now(); body = reader.read(t, found, eyes.aspect);
  const pass = body && shape.push(body); if (body) { bodyAt = now; target = figureOf(body); }
  if (stage === "frame") inFrame(now);
  else if (stage === "raise" || stage === "end") raised(now);
  else if (stage === "play" && go && go.paused === null && pass) swung(pass.at, now);
}

function inFrame(now: number) {
  const f = framing(points, eyes.aspect), tall = innerHeight > innerWidth, tell = {
    none: ["Step into view", tall ? "Prop the phone on its side at chest height and stand three big steps back." : "Stand three big steps back, facing the screen."], close: ["Step back a little", "Your arm needs room on both sides of the picture."], far: ["Come a little closer", "Head to knees in the picture is right."],
    edge: ["Move to the middle", "Your arm needs room on both sides of the picture."], top: ["Leave room above your head", "Tilt the screen back a little, or step back."], ok: ["Good. Stay there", "Face the screen as if it were the side wall of the court."],
  }[f];
  say(tell[0], tell[1]);
  // Some rooms never give the ideal picture, so after a while a workable one will do.
  const fine = f === "ok" || (now - since > 15_000 && (f === "edge" || f === "top" || f === "close"));
  if (!fine) steady = 0; else if (!steady) steady = now;
  progress(steady ? Math.min(1, (now - steady) / 1200) : 0); if (steady && now - steady > 1200) askHand();
}
function askHand() { setStage("raise"); target = null; shown = null; }

function raised(now: number) {
  if (holdShut === Infinity) return;
  const up = raisedHand(points), can = up !== null && now > holdShut + (stage === "end" ? 1100 : 0);
  if (!can) { hold = null; progress(0); } else if (!hold || hold.what !== up) hold = { what: up!, from: now };
  if (stage === "raise") {
    const who = duel ? `Player ${duel.turn + 1}` : "", beat = duel?.target ?? null;
    if (me().hand) say(`${who}, raise your hand`, beat === null ? "" : `${beat} to beat.`);
    else say(up === "both" ? "Just the one hand" : who ? `${who}, raise the hand you hit with` : "Raise the hand you hit with", now - since > 9000 ? "Not seeing it? Press L or R on the keyboard." : beat === null ? "" : `${beat} to beat.`);
  }
  if (!hold || (stage === "raise" && up === "both")) return;
  progress(Math.min(1, (now - hold.from) / 800)); if (now - hold.from < 800) return;
  const what = hold.what; hold = null; sound.tick(true);
  if (stage === "raise") pickHand(what as Hand); else if (what === "both") actions?.both(); else actions?.one();
}
function pickHand(which: Hand) { me().hand = which; countDown(); }

/** The hand has come through. `at` is when it reached the ball's place, on the page's clock. */
function swung(at: number, now: number) {
  const g = go!, m = g.match, f = m.incoming, grade = m.swing(at - g.start, now - g.start); if (!grade || !f) return;
  g.hitAt = at; g.met = f.met; g.blind = 0; g.lit = { up: grade.up, front: grade.front, through: null }; sound.hit(grade.front, grade.up);
}

// ---------------------------------------------------------------- playing

const senses = (start: () => number): Senses => ({
  up: (a, b) => (sofa ? press.from - start() <= b && press.to - start() >= a : shape.up(a + start(), b + start())),
  finish: (a, b) => (sofa ? (press.short ? 0.1 : 1) : shape.finish(a + start(), b + start())),
});

function countDown() {
  court.clear(); reader = new BodyReader(); shape = new Shape(handNow());
  const p = me(), start = () => go!.start, feel = { offset: sofa ? 0 : p.late.offset }, seed = Math.floor(Math.random() * 1e6);
  const series: Ball[] | null = plan.kind === "duel" ? duel!.series : plan.kind === "week" ? seriesFor(weekOf(dayNumber()), WEEK_BALLS) : plan.kind === "lesson" ? Array.from({ length: LESSON_BALLS }, () => ({ pace: 1, short: false })) : null;
  const match = new Match({ level: plan.kind === "match" ? levelOf(level) : plan.kind === "lesson" ? LEVELS[0] : EVEN, senses: senses(start), feel, seed, series, adapt: plan.kind === "match" || plan.kind === "lesson", kind: p.late.settled || sofa ? 0 : 3 });
  go = { match, start: 1e15, paused: null, lit: { up: null, front: null, through: null }, ball: null, met: -1e9, ready: false, run: 0, blind: 0, hitAt: 0, spoke: 0, tilt: 0 };
  setStage("count"); hud(); const at = performance.now(); let n = 4;
  if (plan.kind === "lesson") say(PART[plan.part].name, PART[plan.part].how);
  else if (sofa) say("Hold to lift your hand, let go to swing", "Space bar, or a finger on the screen. Slide down as you let go to stop short.");
  else if (duel) say(`Round ${duel.round}`, duel.target === null ? "Four balls. Up to five points each, for the swing." : `${duel.target} to beat.`);
  else say("Hand up. Meet it. Swing through.", plan.kind === "week" ? "Twelve balls, up to five points each." : "All three, and it pushes them back.");
  const tick = () => {
    if (stage !== "count") return; n--;
    if (n) { put("big", String(n)); sound.tick(); setTimeout(tick, Math.max(0, at + (4 - n) * (plan.kind === "lesson" || sofa ? 1300 : 750) - performance.now())); }
    else { sound.tick(true); setStage("play"); go!.start = performance.now(); bodyAt = go!.start; hud(); }
  };
  tick();
}

function hud() {
  const g = go; if (!g) return; const m = g.match, L = m.level, series = m.series;
  put("you-name", duel ? `Player ${duel.turn + 1}` : "You"); put("you-score", String(plan.kind === "lesson" ? m.tally[plan.part].good : series ? m.points : m.score.you));
  const best = plan.kind === "week" ? store.best(weekOf(dayNumber())) : null, beat = duel?.target ?? best;
  put("them-name", !series ? `${L.name} (computer)` : duel ? (beat === null ? `Player ${2 - duel.turn}` : "To beat") : plan.kind === "week" && beat !== null ? "Your best" : ""); put("them-score", !series ? String(m.score.them) : beat !== null ? String(beat) : "");
  $("pull").hidden = !!series; $("balls").hidden = !series;
  if (!series) { $("pull").style.setProperty("--at", (m.pull >= 0 ? m.pull / L.win : m.pull / L.lose).toFixed(3)); put("mid-note", `First to ${POINTS}`); }
  else { if ($("balls").childElementCount !== series.length) $("balls").replaceChildren(...series.map(() => el("i"))); [...$("balls").children].forEach((b, i) => { (b as HTMLElement).dataset.on = String(i < m.balls); }); put("mid-note", duel ? `Round ${duel.round}. Rounds won ${duel.wins[0]} and ${duel.wins[1]}` : plan.kind === "lesson" ? PART[plan.part].name : "This week's twelve"); }
  for (const p of $("parts").children) { const part = (p as HTMLElement).dataset.part as Part, on = g.lit[part]; (p as HTMLElement).dataset.on = on === null ? "" : String(on); if (part === "through") put2(p, m.short ? "Stop short" : "Through"); }
}
const put2 = (n: Element, text: string) => { if (n.textContent !== text) n.textContent = text; };

/** Something worth saying, kept up for a moment. */
function call(line: string, sub = "", tone: "" | "fix" | "you" = "", ms = 1500) { say(line, sub, tone); go!.spoke = performance.now() + ms; }
function happen(events: Happening[], now: number) {
  const g = go!, m = g.match;
  for (const e of events) {
    if (e.kind === "theirs") { sound.theirs(e.quick); g.lit = { up: null, front: null, through: null }; g.ready = false; g.ball = m.flight; if (m.short) call(m.series ? "This one short" : "Now stop one short", m.series ? "" : "They're stuck at the back.", "fix", 1300); }
    else if (e.kind === "wall") { sound.wall(e.by === "you"); court.impact(e.at, e.by, e.by === "you" ? 1 : 0.6, now); }
    else if (e.kind === "bounce") { sound.bounce(e.second || e.by === "you"); court.impact(e.at, e.by, 0.5, now, true); }
    else if (e.kind === "graded") graded(e.grade);
    else if (e.kind === "ball") { if (!e.grade) missed(); }
    else if (e.kind === "point") {
      sound.point(e.to === "you");
      if (e.why === "missed") missed(); else if (e.why === "loose") call("Too loose", "They put it away.", "", 1600); else call(e.why === "drop" ? "Dropped it" : "Your point", e.why === "drop" ? "They were stuck at the back." : "They can't reach it.", "you", 1600);
    } else if (e.kind === "over") { hud(); const done = go; setTimeout(() => { if (go === done && stage === "play") finish(); }, m.series ? 1100 : 1500); }
  }
}
function graded(grade: Grade) {
  const g = go!, m = g.match, p = me(), short = !!m.series && m.short; g.lit.through = grade.ended; g.run = grade.clean ? g.run + 1 : 0;
  if (!sofa) { p.late.take(grade.timing); m.feel = { offset: p.late.offset }; }
  p.off.push(Math.abs(grade.timing));
  for (const part of PARTS) { const good = part === "through" ? grade.ended : grade[part]; if (good !== null) { p.skill[part] += (Number(good) - p.skill[part]) * 0.3; if (part !== "through" || grade.through !== null) { p.tally[part].of++; if (good) p.tally[part].good++; } } }
  if (!sofa) p.paths.push({ points: shape.between(g.hitAt - 650, g.hitAt + 420).map(({ u, v }) => ({ u, v })), clean: grade.clean });
  if (grade.ended) sound.through(grade.clean, g.run);
  if (grade.clean) call(grade.drop ? "Short and dead" : g.run > 1 ? `Clean. ${["", "", "Two", "Three", "Four", "Five", "Six", "Seven", "Eight", "Nine"][g.run] ?? g.run} in a row` : "Clean", m.series ? "+5" : "", "you", 1200);
  else { const [line] = fixOf(grade, short); call(line, m.series && plan.kind !== "lesson" ? `+${Number(grade.up) + Number(grade.front) + Number(grade.ended)}` : "", "fix", 1700); }
}
function missed() {
  const g = go!; g.blind++; g.run = 0; g.lit.front = false; sound.miss(); me().off.push(400); me().skill.front *= 0.7;
  if (sofa) call("Missed it", "Let go as the ring closes.", "", 1700);
  else if (g.blind > 1) call("Didn't see a swing", "Bring your whole arm across, from behind you to in front.", "", 2200); else call("Missed it", "Swing as the ring closes.", "", 1700);
}

// ---------------------------------------------------------------- the end

function gesture(one: string, both: string) { return sofa ? null : el("p", { class: "gesture" }, `Raise your hand ${one}. Raise both ${both}.`); }

function finish() {
  const g = go!, m = g.match, p = me(); if (!sofa) { store.data.offset = Math.round(p.late.offset); store.save(); }
  if (duel) {
    const mean = p.off.length ? p.off.slice(-Duel.BALLS).reduce((a, b) => a + b, 0) / Duel.BALLS : 400, next = duel.take(m.points, mean);
    if (next === "over") return duelEnd(); if (next === "round") return roundOver();
    if (me().hand === null) me().late = new Lateness(p.late.offset); askHand(); holdShut += 800; return;
  }
  store.played(); const fix = weakest(m.tally); go = null; result = { paths: p.paths, hand: handNow(), fix }; setStage("end");
  if (plan.kind === "lesson") lessonEnd(m, plan); else if (plan.kind === "week") weekEnd(m, fix); else matchEnd(m, fix);
}
/** The player who has just finished a round starts the next, after a breath and the round's result. */
function roundOver() {
  const l = duel!.last!, name = `Player ${l.winner + 1}`; sound.point(true); go = null; setStage("raise"); holdShut = Infinity;
  say(`${name} takes it, ${Math.max(...l.scores)} to ${Math.min(...l.scores)}`, `${l.close ? "Level, so the better timing wins. " : ""}Player ${duel!.turn + 1} stays on for round ${duel!.round}.`); setTimeout(() => { if (stage === "raise" && duel) countDown(); }, 2600);
}
const again = () => { sound.wake(); players = [{ ...fresh(store.data.offset), hand: handNow() }]; players[0].late.settled = !sofa; countDown(); };
const lesson = (part: Part, before: { good: number; of: number }) => { plan = { kind: "lesson", part, before }; again(); };

function matchEnd(m: Match, fix: Part | null) {
  const won = m.score.you > m.score.them, next = LEVELS[LEVELS.findIndex((l) => l.id === m.level.id) + 1]; sound.end(won); if (won && !sofa) store.beat(m.level.id);
  const rematch = () => { plan = { kind: "match" }; again(); }, onward = () => { level = next.id; store.data.level = next.id; store.save(); rematch(); }, teach = !sofa && fix ? () => lesson(fix, { ...m.tally[fix] }) : null, step = won && next ? onward : null, one = teach && !won ? teach : step ?? teach ?? rematch;
  actions = { one, both: rematch };
  show(label(`You ${m.score.you}, ${m.level.name} ${m.score.them}`), el("h1", {}, won ? `You beat ${m.level.name}.` : `${m.level.name} won that one.`),
    fix ? voice(`${PART[fix].fix}. ${countOf(m, fix)}`) : voice(m.grades.length > 3 ? "Nothing to fix there. Try someone harder." : "Too few swings to say anything about."),
    sofa ? null : onCourt(fix), facts(m.tally), sofa ? el("p", { class: "soft" }, "Played without a camera, so this was your timing and not your swing.") : null,
    gesture(one === teach ? "for ten balls on that" : one === onward ? `to play ${next.name}` : "to play again", "for a rematch"),
    el("div", { class: "row" }, button(one === teach ? "Ten balls on that" : one === onward ? `Play ${next.name}` : "Play again", one, true), one !== rematch ? button("Rematch", rematch) : null, teach && one !== teach ? button("Ten balls on that", teach) : null),
    quiet("Back to the start", home));
}
function countOf(m: Match, p: Part) { const { good, of } = m.tally[p]; return p === "up" ? `It was up before the bounce on ${good} of ${of}.` : p === "front" ? `You met it in front ${good} times out of ${of}.` : `Your hand came up in front on ${good} of ${of}.`; }

function lessonEnd(m: Match, l: Extract<Plan, { kind: "lesson" }>) {
  const now = m.tally[l.part], better = now.good / Math.max(1, now.of) > l.before.good / Math.max(1, l.before.of); sound.end(better); result!.fix = l.part;
  const rematch = () => { plan = { kind: "match" }; again(); }, more = () => lesson(l.part, { ...now }); actions = { one: rematch, both: more };
  show(label(`Ten balls: ${PART[l.part].name}`), el("p", { class: "total" }, `${now.good} of ${now.of}`), el("h2", {}, `It was ${l.before.good} of ${l.before.of} in your last game.`),
    voice(better ? "That's it. Now do it in a match." : PART[l.part].how), onCourt(l.part), gesture(`to play ${levelOf(level).name} again`, "for ten more"),
    el("div", { class: "row" }, button(`Play ${levelOf(level).name}`, rematch, true), button("Ten more", more)), quiet("Back to the start", home));
}
function weekEnd(m: Match, fix: Part | null) {
  const week = weekOf(dayNumber()), was = store.best(week), best = store.week(week, m.points), retry = () => again(), teach = fix ? () => lesson(fix, { ...m.tally[fix] }) : null; sound.end(best); actions = { one: retry, both: teach ?? retry };
  show(label(best ? "Your best this week" : "This week's twelve"), el("p", { class: "total" }, String(m.points)), el("h2", {}, `Out of ${FULL_MARKS}.${was !== null && !best ? ` Your best is ${was}.` : ""}`),
    fix ? voice(`${PART[fix].fix}. ${countOf(m, fix)}`) : voice("Nothing to fix there."), onCourt(fix), facts(m.tally), gesture("to go again", teach ? "for ten balls on that" : "to go again too"),
    el("div", { class: "row" }, button("Go again", retry, true), teach ? button("Ten balls on that", teach) : null, button("Challenge someone", () => $("panel").append(copyLine("Everyone gets the same twelve balls until Monday:", `Ghost Rally, this week's twelve balls: ${m.points} of ${FULL_MARKS}. Your swing, no racket. Beat it by Sunday.`)))), quiet("Back to the start", home));
}
function duelEnd() {
  const d = duel!, w = d.winner, fix = players.map((p) => weakest(p.tally)); store.played(); sound.end(true); go = null; result = { paths: players[w].paths, hand: players[w].hand ?? "right", fix: null, whose: `Player ${w + 1}'s` }; setStage("end");
  const rematch = () => { sound.wake(); duel = new Duel(Date.now() % 100_000); players = players.map((p) => ({ ...fresh(p.late.offset), hand: p.hand })); players.forEach((p) => { p.late.settled = true; }); go = null; askHand(); }; actions = { one: rematch, both: home };
  show(label("Two players"), el("h1", {}, `Player ${w + 1} wins, ${d.wins[w]} rounds to ${d.wins[1 - w]}.`),
    ...players.map((p, i) => el("div", { class: "who" }, el("p", { class: "label" }, `Player ${i + 1}`), facts(p.tally), voice(fix[i] ? `${PART[fix[i]!].fix}.` : "Nothing to fix."))),
    gesture("for another go", "to stop"), el("div", { class: "row" }, button("Another go", rematch, true)), quiet("Back to the start", home));
}

// ---------------------------------------------------------------- the opening page: the guide plays Steady

let demo: { match: Match; start: number; last: Flight | null; met: number } | null = null, legs = 0, wasAt = 0, speed = 0;
let pair: { match: Live; start: number; last: LiveFlight | null; hits: [number, number]; lit: [Record<Part, boolean | null>, Record<Part, boolean | null>] } | null = null;
const BLANK = () => ({ up: null, front: null, through: null }) as Record<Part, boolean | null>;
/** Two made-up players on the opening page: the orange one has the better swing. */
function runPair(now: number) {
  const senses = (often: number): Senses => { let ok = true, from = 0; return { up: (a) => { if (a !== from) { from = a; ok = Math.random() < often; } return ok; }, finish: () => (ok ? 1 : 0.3) }; };
  if (!pair || pair.match.over) pair = { match: new Live({ senses: [senses(0.95), senses(0.6)] }), start: now, last: null, hits: [1e9, 1e9], lit: [BLANK(), BLANK()] };
  const d = pair, m = d.match, t = now - d.start;
  for (const e of m.update(t)) { if (e.kind === "graded") d.lit[e.who] = { up: e.grade.up, front: e.grade.front, through: e.grade.ended }; if (e.kind === "wall" && e.by !== null) { d.lit[e.by ? 0 : 1] = BLANK(); court.impact(e.at, e.by ? "them" : "you", 0.8, now); } if (e.kind === "bounce") court.impact(e.at, e.by ? "them" : "you", 0.5, now, true); }
  const f = m.incoming; if (f && f !== d.last) { d.last = f; d.hits[f.to] = f.met; } if (f && t >= f.met) m.swing(f.to, f.met, t);
  const at = (w: 0 | 1) => (t - d.hits[w] < 1200 ? Math.max(-950, t - d.hits[w]) : -950), none = { up: 0, front: 0, through: 0 };
  court.versus({ t, match: m, hand: "right", figures: [guideFigure(at(0), "right"), guideFigure(at(1), "right")], guide: null, hints: [none, none], lit: d.lit, replay: null, demo: true }, now);
}
function runDemo(now: number) {
  if (!upright()) { court.pair(true); runPair(now); return; } court.pair(false);
  if (!demo || demo.match.over) demo = { match: new Match({ level: LEVELS[1], adapt: false, senses: { up: () => true, finish: () => 1 } }), start: now, last: null, met: 1e9 };
  const d = demo, m = d.match, t = now - d.start; m.update(t); const f = m.incoming;
  if (f && f !== d.last) { d.last = f; d.met = f.met; } if (f && t >= f.met) m.swing(f.met, t);
  const since = m.flight?.by === "you" ? t - d.met : Math.min(0, t - d.met);
  court.draw({ t, match: m, hand: "right", you: guideFigure(since, "right"), them: opponent(m, t, "right", now), guide: null, hints: { up: 0, front: 0, through: 0 }, lit: { up: null, front: null, through: null }, demo: true }, now);
}
/** The other player: swinging when they hit, running when they move. */
function opponent(m: Match, t: number, hand: Hand, now: number): Figure {
  const h = m.them, dt = Math.max(1, now - wasAt); if (dt > 4) { speed += (Math.min(6, Math.abs(h.x - legs) / (dt / 1000)) - speed) * 0.2; legs = h.x; wasAt = now; }
  const after = t - h.hitAt; return guideFigure(after < 700 ? after : Math.max(-900, t - h.nextHit), hand, h.x * 3.4, Math.min(1, speed / 3));
}

// ---------------------------------------------------------------- every frame

let before = performance.now();
function frame(now: number) {
  requestAnimationFrame(frame); const dt = Math.min(100, now - before); before = now;
  if (stage === "home" || stage === "trouble") { const from = demo?.start ?? pair?.start; if (!court.calm || from === undefined || now - from < 2600) runDemo(now); return; }
  if (live()) { versus.frame(now, dt); return; }
  if (stage === "frame") { court.outline(points, eyes.aspect, handNow()); if (eyes.progress < 1 && eyes.live) { say("Getting ready", `${Math.round(eyes.progress * 100)}% of the body tracker loaded. Next time is quicker.`); progress(eyes.progress); } return; }
  if (stage === "end" && result) { court.exposure(result.paths, result.hand, court.calm ? 1 : Math.min(1, (now - since) / 1600), result.fix, result.whose); return; }
  if (target) shown = ease(shown, target, 1 - Math.exp(-dt / 26));
  if (sofa) { const s = press.held ? -260 : Math.min(now - press.to, press.short && now - press.to < 500 ? 70 : 1e9); shown = ease(shown, guideFigure(now - press.to > 5000 && !press.held ? -900 : s, "right"), 1 - Math.exp(-dt / 30)); }
  const none = { up: null, front: null, through: null }, g = go;
  if (!g || stage !== "play") {
    // While the numbers count down, the guide shows the swing you are about to need.
    const counting = stage === "count" && g, only = plan.kind === "lesson" ? plan.part : null, on = (p: Part) => (counting && (!only || only === p) ? 1 : 0);
    court.draw({ t: 0, match: counting ? g.match : null, hand: handNow(), you: shown, them: null, guide: counting ? ((now - since) % 1700) - 950 : null, hints: { up: on("up"), front: on("front"), through: on("through") }, lit: none }, now); return;
  }
  presence(g, now); const t = (g.paused ?? now) - g.start, m = g.match;
  if (g.paused === null) {
    happen(m.update(t), now); if (go !== g) return;
    if (!g.ready && m.ready) { g.ready = true; g.lit.up = true; sound.up(); }
    if (g.spoke && now > g.spoke) { g.spoke = 0; say(""); }
  }
  hud(); const only = plan.kind === "lesson" ? plan.part : null, f = m.incoming, last = m.flight;
  const hint = (p: Part) => (only ? (only === p ? 1 : 0.12) : Math.max(0.12, Math.min(1, 1.35 - me().skill[p] * 1.3)));
  const guide = f ? t - f.met : last?.by === "you" && !last.dead ? t - g.met : null;
  court.draw({ t, match: m, hand: handNow(), you: shown, them: opponent(m, t, handNow(), now), guide, hints: { up: hint("up"), front: hint("front"), through: hint("through") }, lit: g.lit }, now);
}

/** The game waits while the tab is hidden or you are out of the picture, so nobody loses a point to the doorbell. */
function presence(g: Go, now: number) {
  const gone = document.hidden || (!sofa && now - bodyAt > 1500);
  if (gone && g.paused === null) { g.paused = Math.min(now, Math.max(g.start, bodyAt + 1500)); steady = 0; say("Paused", "Step back into the picture."); }
  if (!gone && g.paused !== null) { if (!steady) steady = now; if (now - steady > 900) { g.start += now - g.paused; g.paused = null; say(""); } }
}

// ---------------------------------------------------------------- buttons, keys and fingers

const playing = () => sofa && stage === "play" && go?.paused === null;
function lift(y = 0) { if (playing() && !press.held) press = { ...press, from: performance.now(), to: 1e15, held: true, short: false, y }; }
function drop(short: boolean) { if (!press.held) return; const now = performance.now(); press = { ...press, to: now, held: false, short }; if (playing()) swung(now, now); }
let down = false;
document.addEventListener("visibilitychange", () => { if (document.hidden && live()) versus.hide(performance.now()); else if (document.hidden && go && stage === "play" && go.paused === null) { go.paused = performance.now(); steady = 0; say("Paused", ""); } else if (!document.hidden && eyes.live) void keepAwake(); });
addEventListener("resize", () => { court.resize(); fullness(); }); document.addEventListener("fullscreenchange", () => { fullness(); court.resize(); });
addEventListener("keydown", (e) => {
  if (stage === "raise" && /^[lr]$/i.test(e.key) && holdShut < 1e12) { pickHand(e.key.toLowerCase() === "l" ? "left" : "right"); return; }
  if (e.key === "Enter" && live() && stage === "frame" && eyes.paired) { e.preventDefault(); versus.go(); return; }
  if (e.key === "Escape" && !$("stop").hidden) { home(); return; }
  if (e.key === "ArrowDown" && playing()) { e.preventDefault(); down = true; }
  if (e.key === " " && sofa && (stage === "play" || stage === "count")) { e.preventDefault(); if (!e.repeat) lift(); }
});
addEventListener("keyup", (e) => { if (e.key === "ArrowDown") down = false; if (e.key === " " && press.held) { e.preventDefault(); drop(down); } });
$("court").addEventListener("pointerdown", (e) => lift(e.clientY));
addEventListener("pointerup", (e) => drop(e.clientY - press.y > 40)); addEventListener("pointercancel", () => drop(false));
$("stop").addEventListener("click", home); $("turns").addEventListener("click", () => begin({ kind: "duel" }));
$("lens").addEventListener("click", () => void eyes.nextLens(plan.kind === "live").catch(() => { eyes.close(); trouble("busy"); }));
$("full").addEventListener("click", () => void document.documentElement.requestFullscreen().catch(() => { $("full").hidden = true; }));
const mute = () => { put("sound", sound.on ? "Sound on" : "Sound off"); $("sound").setAttribute("aria-pressed", String(sound.on)); };
$("sound").addEventListener("click", () => { sound.on = !sound.on; store.data.sound = sound.on; store.save(); sound.wake(); mute(); });

/** For the browser test (play.mjs): what is going on, and a way to stand in for the camera. */
export const peek = () => ({ stage, plan, hand: handNow(), offset: me().late.offset, start: go?.start ?? 0, match: go?.match ?? null, duel, eyes, versus, lines: WHITE });
export { onPicture };

mute(); void document.fonts?.load("italic 400 40px ghost-voice").catch(() => {}); void document.fonts?.load("500 20px ghost-mono").catch(() => {});
home(); requestAnimationFrame(frame);
