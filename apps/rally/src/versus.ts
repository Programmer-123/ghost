/**
 * Two people, one camera, one ball: the screens and the flow. Stand side by side, both raise the hand you hit with, and the
 * first ball is on its way. The rules are in live.ts and the drawing in court.ts.
 */
import type { Court, Path } from "./court";
import { ease, figureOf, turned, type Figure } from "./figure";
import { FIRST_TO, Live, LONG, other, PUSH, type Live_Event, type LiveFlight, type Who } from "./live";
import { Lateness, PARTS, weakest, type Grade, type Part, type Senses } from "./match";
import type { Eyes } from "./pose";
import { Shape } from "./shape";
import type { Sound } from "./sound";
import type { Store } from "./store";
import { BodyReader, framing, raisedHand, type Body, type Hand, type Point } from "./swing";
import { $, button, el, facts, fixOf, label, PART, progress, put, quiet, say, show, voice } from "./ui";

type Lit = Record<Part, boolean | null>;
interface Side {
  hand: Hand | null; late: Lateness; reader: BodyReader; shape: Shape; points: Point[] | null; seen: number;
  target: Figure | null; shown: Figure | null; past: { t: number; figure: Figure }[];
  /** Their other hand, in case they raised the wrong one: balls missed in a row while that hand did the swinging. */
  spare: Shape; spareAt: number; swungAt: number; wrong: number;
  /** When their hand went up, and until when it counts. */
  up: number; ready: number; lit: Lit; paths: Path[]; skill: Record<Part, number>; hush: number; said: string;
}
const NONE = (): Lit => ({ up: null, front: null, through: null });
/** A raised hand counts for this long, so the two don't have to do it at the same moment. */
const HOLD = 700, KEEP = 6000;
/** At the end it is shorter, so scratching your head doesn't start a game. */
const HOLD_END = 900, KEEP_END = 2500;
/** A game nobody comes back to is over after this long, and the next two start afresh. */
const GONE = 15_000;
const COUNT = ["", "", "Two", "Three", "Four", "Five", "Six", "Seven", "Eight", "Nine"];

export interface Deps { court: Court; sound: Sound; store: Store; eyes: Eyes; stage: () => string; setStage: (s: "frame" | "count" | "play" | "end") => void; home: () => void }

export class Versus {
  match: Live | null = null; start = 0;
  sides: [Side, Side];
  private paused: number | null = null; private gone: number | null = null; private steady = 0; private ball: LiveFlight | null = null; private met = 0; private runs: [number, number] = [0, 0];
  private replay: { who: Who; figures: Figure[]; from: number } | null = null; private spoke = 0; private since = performance.now(); private begun = this.since; private both = false; private facing: Hand = "right"; private ended = 0; private left = false; private opened = false; private helped = false;
  /** Points the player who lost badly starts with next time. */
  private lead: [number, number] = [0, 0];

  constructor(private d: Deps) { this.sides = [this.side(), this.side()]; }
  private side(): Side { return { hand: null, late: new Lateness(this.d.store.data.offset), reader: new BodyReader(), shape: new Shape("right"), spare: new Shape("left"), spareAt: 0, swungAt: 0, wrong: 0, points: null, seen: 0, target: null, shown: null, past: [], up: 0, ready: 0, lit: NONE(), paths: [], skill: { up: 0, front: 0, through: 0 }, hush: 0, said: "" }; }

  /** The camera is on: find the two of them. */
  begin() { this.sides = [this.side(), this.side()]; this.lead = [0, 0]; this.match = null; this.since = this.begun = performance.now(); this.both = false; this.d.court.clear(); this.d.court.pair(true); }
  get turn(): Who | null { return this.d.stage() === "play" ? this.match?.turn ?? null : null; }
  /** Left-handers have the front wall on their right. When there is one of each, the court stays a right-hander's and the left-hander is drawn turned round. */
  private faces(): Hand { return this.sides[0].hand === "left" && this.sides[1].hand === "left" ? "left" : "right"; }

  // ---------------------------------------------------------------- the camera's news
  see(w: Who, t: number, points: Point[] | null) {
    const s = this.sides[w], now = performance.now(), aspect = this.d.eyes.aspect / 2, body = s.reader.read(t, points, aspect); s.points = body ? points : null;
    const pass = body && s.shape.push(body), spare = body && s.spare.push(body); if (pass) s.swungAt = now; if (spare) s.spareAt = now; if (body) { s.seen = now; this.move(s, body, now); }
    const stage = this.d.stage(); if (stage === "frame" || stage === "end") this.hands(w, now); else if (stage === "play" && pass && this.match && this.paused === null) this.swung(w, pass.at, now);
  }
  private move(s: Side, body: Body, now: number) {
    const f = figureOf(body); s.target = s.hand && s.hand !== this.facing ? turned(f) : f; s.past.push({ t: now, figure: s.target }); while (s.past.length && s.past[0].t < now - 2600) s.past.shift();
  }

  /** A hand in the air is how each of them says "ready", at the start and for another go. */
  private hands(w: Who, now: number) {
    const s = this.sides[w], end = this.d.stage() === "end"; if (end && now < this.ended + 1500) return;
    const hand = raisedHand(s.points), room = end || this.place(w, now) === "";
    if ((hand === "left" || hand === "right") && room) { if (!s.up) s.up = now; if (now - s.up >= (end ? HOLD_END : HOLD)) { if (now > s.ready) this.d.sound.tick(true); s.ready = now + (end ? KEEP_END : KEEP); if (!end) s.hand = hand; } } else s.up = 0;
    const both = this.sides.every((x) => x.ready > now);
    if (!end) for (const i of [0, 1] as Who[]) this.tell(i, this.sides[i].ready > now ? "Ready" : this.place(i, now) || "Raise the hand you hit with");
    else { const one = this.sides.findIndex((x) => x.ready > now); put("again", one >= 0 && !both ? `Player ${one + 1} is up for it. Player ${2 - one}?` : "Both raise a hand to go again."); }
    if (both) { this.sides.forEach((x) => { x.ready = 0; x.up = 0; }); if (end) this.again(); else this.countDown(); }
  }
  /** The keyboard's way in, for when a raised hand isn't being seen. */
  go() { this.sides.forEach((s) => { s.hand ??= "right"; }); this.countDown(); }
  /** What is wrong with where they stand, or nothing. */
  private place(w: Who, now: number): string {
    const s = this.sides[w], aspect = this.d.eyes.aspect / 2, f = framing(s.points, aspect), long = now - this.since > 14_000;
    if (f === "none") return "Step into view"; if (f === "far") return "Come closer"; if (f === "close" && !long) return "Step back"; if (f === "top" && !long) return "Step back a little";
    if (f === "edge" && !long) { const x = 1 - (s.points![11].x + s.points![12].x) / 2; return x < 0.5 ? "Step to the right" : "Step to the left"; }
    return "";
  }
  private tell(w: Who, text: string) { const n = $("sides").children[w] as HTMLElement; if (n.textContent !== text) n.textContent = text; n.dataset.on = String(text === "Ready"); n.dataset.tone = ""; }

  // ---------------------------------------------------------------- playing
  private countDown() {
    const { sound, court, setStage, stage } = this.d, start = () => this.start;
    this.facing = this.faces(); this.sides.forEach((s) => { s.shape = new Shape(s.hand!); s.spare = new Shape(s.hand === "left" ? "right" : "left"); s.wrong = 0; s.reader = new BodyReader(); s.target = s.shown = null; s.past = []; s.lit = NONE(); s.hush = 0; }); court.clear(); this.runs = [0, 0]; this.replay = null; this.ball = null;
    const senses = this.sides.map((_, i) => ({ up: (a: number, b: number) => this.sides[i].shape.up(a + start(), b + start()), finish: (a: number, b: number) => this.sides[i].shape.finish(a + start(), b + start()) })) as [Senses, Senses];
    this.match = new Live({ senses, feel: [{ offset: this.sides[0].late.offset }, { offset: this.sides[1].late.offset }], near: this.facing === "right" ? 0 : 1, kind: this.sides.some((s) => !s.late.settled) ? 3 : 1, first: Math.random() < 0.5 ? 0 : 1, lead: this.lead });
    this.start = 1e15; this.paused = null; setStage("count"); this.hud(); const at = performance.now(); let n = 4;
    say("Hand up. Meet it. Swing through.", this.lead[0] || this.lead[1] ? `Player ${this.lead[0] ? 1 : 2} starts ${this.lead[0] || this.lead[1]} up.` : "Take it in turns to hit. All three makes it hard for them."); this.tell(0, ""); this.tell(1, "");
    const tick = () => { if (stage() !== "count") return; n--; if (n) { put("big", String(n)); sound.climb(0); sound.tick(); setTimeout(tick, Math.max(0, at + (4 - n) * 800 - performance.now())); } else { sound.tick(true); setStage("play"); this.start = performance.now(); say(""); this.opened = this.helped = false; this.sides.forEach((s) => { s.seen = this.start; }); this.hud(); } };
    tick();
  }
  private swung(w: Who, at: number, now: number) {
    const m = this.match!, f = m.incoming, grade = m.swing(w, at - this.start, now - this.start); if (!grade || !f) return;
    const s = this.sides[w]; this.met = f.met; s.lit = { up: grade.up, front: grade.front, through: null }; this.d.sound.climb(m.shots); this.d.sound.hit(grade.front, grade.up);
  }
  /** A few words over one player's side of the court. */
  private call(w: Who, text: string, tone: "did" | "fix", ms = 1500) { const n = $("sides").children[w] as HTMLElement; n.textContent = text; n.dataset.on = ""; n.dataset.tone = tone; this.sides[w].hush = performance.now() + ms; }
  private announce(line: string, sub = "", ms = 1900) { say(line, sub); this.spoke = performance.now() + ms; }

  private happen(events: Live_Event[], now: number) {
    const { sound, court } = this.d, m = this.match!, by = (w: Who | null) => (w === 0 ? "you" : "them");
    for (const e of events) {
      if (e.kind === "feed") { sound.climb(0); sound.theirs(false); this.replay = null; this.sides.forEach((s) => { s.lit = NONE(); }); const last = m.score.some((n) => n === FIRST_TO - 1); 
        const helped = m.push ? (m.push > 0 ? 0 : 1) : null, help = helped !== null && !this.helped ? `Player ${helped + 1} starts this rally on top.` : "";
        if (last || help || !this.opened) this.announce(last ? "Match point" : help ? "Not over yet" : `Player ${e.to + 1} first`, help, help ? 2400 : 1500); this.opened = true; if (help) this.helped = true;
      }
      else if (e.kind === "wall") { sound.wall(e.quick); court.impact(e.at, by(e.by), e.quick ? 1.1 : 0.7, now); if (e.by !== null && m.flight && !m.flight.dead) this.sides[m.flight.to].lit = NONE(); }
      else if (e.kind === "bounce") { sound.bounce(e.second); court.impact(e.at, by(e.by), 0.5, now, true); }
      else if (e.kind === "graded") this.graded(e.who, e.grade, e.chance, e.winner, now);
      else if (e.kind === "point") this.point(e.to, e.why, now);
      else if (e.kind === "over") { const was = m; setTimeout(() => { if (this.match === was && this.d.stage() === "play") this.finish(); }, 2500); }
    }
  }
  private graded(w: Who, g: Grade, chance: boolean, winner: boolean, now: number) {
    const m = this.match!, s = this.sides[w], { sound, court } = this.d, hitAt = this.start + this.met + g.timing + s.late.offset;
    s.lit = { up: g.up, front: g.front, through: g.ended }; s.late.take(g.timing); m.feel[w] = { offset: s.late.offset }; this.runs[w] = g.clean ? this.runs[w] + 1 : 0;
    for (const p of PARTS) { const good = p === "through" ? g.ended : g[p]; if (good !== null) s.skill[p] += (Number(good) - s.skill[p]) * 0.3; }
    s.paths.push({ points: s.shape.between(hitAt - 650, hitAt + 420).map(({ u, v }) => ({ u, v })), clean: g.clean });
    if (g.ended) sound.through(g.clean, this.runs[w]);
    if (winner) { sound.smash(); court.kick(2.4, now); this.film(w, now); this.call(w, "", "did", 0); }
    else if (g.clean) { court.kick(1, now); this.call(w, this.runs[w] > 1 ? `Clean. ${COUNT[this.runs[w]] ?? this.runs[w]} in a row` : "Clean", "did", 1300); }
    else this.call(w, fixOf(g, false)[0], "fix", 1900);
    if (m.shots === LONG && !m.flight?.dead) this.announce("All three now", "Anything less and it floats.", 1700);
    if (chance) { sound.chance(); this.call(other(w), "Put it away", "did", 1900); }
  }
  /** Keep the last swing as a row of pictures, for the replay. */
  private film(w: Who, now: number) {
    const all = this.sides[w].past, hit = this.start + this.met, pick: Figure[] = []; if (all.length < 6) return;
    for (const since of [-430, -230, -90, 10, 90, 190, 330]) { const t = Math.min(now, hit + this.sides[w].late.offset + since); pick.push(all.reduce((a, b) => (Math.abs(b.t - t) < Math.abs(a.t - t) ? b : a)).figure); }
    this.replay = { who: w, figures: pick, from: 1e15 };
  }
  /** Two balls missed with no swing from the hand they raised, but one from the other hand: they raised the wrong one. */
  private swapped(s: Side, now: number) {
    s.wrong = now - s.spareAt < 1500 && now - s.swungAt > 1500 ? s.wrong + 1 : 0; if (s.wrong < 2) return false;
    [s.shape, s.spare] = [s.spare, s.shape]; s.hand = s.hand === "left" ? "right" : "left"; s.wrong = 0; s.past = []; return true;
  }
  private point(to: Who, why: "missed" | "away" | "pushed" | "loose", now: number) {
    const { sound } = this.d, m = this.match!, loser = other(to), name = `Player ${to + 1}`; sound.point(to === 0 || true);
    if (this.replay) this.replay.from = now;
    if (why === "missed") { sound.miss(); this.sides[loser].lit.front = false; this.call(loser, this.swapped(this.sides[loser], now) ? `Playing you ${this.sides[loser].hand}-handed now` : "Swing as the ring closes", "fix", 2100); }
    if (why === "loose") this.call(loser, "Three loose ones", "fix", 2100);
    this.announce(m.over ? `${name} wins` : why === "away" ? "Put away" : why === "pushed" ? "Out of reach" : `${name}'s point`, m.shots > 5 ? `${m.shots} shots` : "", 2200);
  }

  private hud() {
    const m = this.match!; put("you-name", "Player 1"); put("you-score", String(m.score[0])); put("them-name", "Player 2"); put("them-score", String(m.score[1])); $("pull").hidden = false; $("balls").hidden = true;
    $("pull").style.setProperty("--at", (m.push / PUSH).toFixed(3)); put("mid-note", `First to ${FIRST_TO}`); $("hud").dataset.turn = String(this.turn ?? "");
  }

  // ---------------------------------------------------------------- every frame
  frame(now: number, dt: number) {
    const { court, eyes } = this.d, stage = this.d.stage(), calm = court.calm;
    if (stage === "frame") {
      if (!eyes.paired) { if (eyes.live) { say("Getting ready", eyes.progress < 1 ? `${Math.round(eyes.progress * 100)}% of the body tracker loaded. Next time is quicker.` : ""); progress(eyes.progress); } return; }
      say("Stand side by side, two steps apart", now - this.since > 14_000 || now - this.begun > 30_000 ? "Not starting? Press Enter on the keyboard. No room for two? Take turns instead." : "Four big steps back. Then both raise the hand you hit with."); progress(0);
      if (!this.both) { this.both = this.sides.every((s) => s.points && now - s.seen < 700); this.since = now; }
      if (now - this.steady > 250) { this.steady = now; for (const w of [0, 1] as Who[]) if (now - this.sides[w].seen > 700) this.sides[w].points = null; }
      court.outlines([this.sides[0].points, this.sides[1].points], eyes.aspect, [this.sides[0].ready > now ? this.sides[0].hand : null, this.sides[1].ready > now ? this.sides[1].hand : null]); return;
    }
    if (stage === "end") { if (this.sides.some((s) => now - s.seen > 2500)) this.left = true; court.exposures(this.sides.map((s) => ({ paths: s.paths, hand: s.hand ?? "right", fix: null })), calm ? 1 : Math.min(1, (now - this.ended) / 1600)); return; }
    for (const s of this.sides) { if (s.target) s.shown = ease(s.shown, s.target, 1 - Math.exp(-dt / 26)); if (s.hush && now > s.hush) { s.hush = 0; ($("sides").children[this.sides.indexOf(s)] as HTMLElement).textContent = ""; } }
    const m = this.match!, figures: [Figure | null, Figure | null] = [this.sides[0].shown, this.sides[1].shown], lit: [Lit, Lit] = [this.sides[0].lit, this.sides[1].lit];
    if (stage === "count") { const all = { up: 1, front: 1, through: 1 }; court.versus({ t: 0, match: m, hand: this.facing, figures, guide: null, hints: [all, all], lit, both: true, replay: null }, now); return; }
    this.presence(now); if (this.d.stage() !== "play") return; const t = (this.paused ?? now) - this.start;
    if (this.paused === null) {
      this.happen(m.update(t), now); if (this.d.stage() !== "play") return;
      const f = m.incoming; if (f && f !== this.ball) this.ball = f; if (f && m.ready && !this.sides[f.to].lit.up) { this.sides[f.to].lit = { up: true, front: null, through: null }; this.d.sound.up(); }
      if (this.spoke && now > this.spoke) { this.spoke = 0; say(""); }
    }
    this.hud(); const hint = (w: Who) => Object.fromEntries(PARTS.map((p) => [p, Math.max(0.16, Math.min(1, 1.35 - this.sides[w].skill[p] * 1.3))])) as Record<Part, number>, f = m.incoming, r = this.replay;
    court.versus({ t, match: m, hand: this.facing, figures, guide: f ? t - f.met : null, hints: [hint(0), hint(1)], lit, replay: r && now >= r.from ? { who: r.who, figures: r.figures, share: calm ? 1 : Math.min(1, (now - r.from) / 900) } : null }, now);
  }
  /** The game waits while the tab is hidden or one of them is out of the picture. */
  private presence(now: number) {
    const gone = this.sides.findIndex((s) => now - s.seen > 1500), away = document.hidden || gone >= 0;
    this.gone = gone >= 0 ? this.gone ?? now : null; if (away && this.paused === null) { this.paused = now; this.steady = 0; }
    if (away) { this.steady = 0; say("Paused", gone < 0 ? "" : this.sides.every((s) => now - s.seen > 1500) ? "Both of you, step back in." : `Player ${gone + 1}, step back in.`); if (this.gone !== null && now - this.gone > GONE) { this.begin(); this.d.setStage("frame"); return; } }
    if (!away && this.paused !== null) { if (!this.steady) this.steady = now; if (now - this.steady > 900) { this.start += now - this.paused; this.paused = null; this.spoke = 0; say(""); } }
  }
  hide(now: number) { this.gone = null; if (this.d.stage() === "play" && this.paused === null) { this.paused = now; this.steady = 0; say("Paused"); } }

  // ---------------------------------------------------------------- the end
  private finish() {
    const m = this.match!, { store, sound, setStage, home } = this.d, w: Who = m.score[0] > m.score[1] ? 0 : 1, gap = m.score[w] - m.score[other(w)], fix = m.tally.map(weakest);
    store.data.offset = Math.round((this.sides[0].late.offset + this.sides[1].late.offset) / 2); store.played(); store.pair("games"); sound.climb(0); sound.end(true);
    this.lead = [0, 0]; if (gap >= 3) this.lead[other(w)] = gap - 2; this.match = null; this.ended = performance.now(); this.left = false; this.sides.forEach((s) => { s.ready = s.up = 0; }); this.tell(0, ""); this.tell(1, ""); setStage("end");
    const pace = (i: Who) => (m.pace[i] > 1.05 ? `Balls ${Math.round((m.pace[i] - 1) * 100)}% quicker by the end.` : m.pace[i] < 0.95 ? `Balls ${Math.round((1 - m.pace[i]) * 100)}% slower by the end.` : "");
    show(label("Two players"), el("h1", {}, `Player ${w + 1} wins, ${m.score[w]}–${m.score[other(w)]}.`), m.longest > 1 ? el("h2", {}, `Longest rally: ${m.longest} shots.`) : null,
      ...([0, 1] as Who[]).map((i) => el("div", { class: i ? "who" : "who first" }, el("p", { class: "label" }, `Player ${i + 1}`), voice(fix[i] ? `${PART[fix[i]!].fix}.` : m.grades[i].length < 4 ? "Too few swings to say." : "Nothing to fix."), facts(m.tally[i]), pace(i) ? el("p", { class: "soft" }, pace(i)) : null)),
      el("p", { class: "gesture", id: "again" }, "Both raise a hand to go again."), this.lead[other(w)] ? el("p", { class: "soft" }, `Player ${other(w) + 1} starts ${this.lead[other(w)]} up.`) : null,
      el("div", { class: "row" }, button("Go again", () => this.again(), true), button("Two new players", () => { this.begin(); setStage("frame"); })), quiet("Back to the start", home));
  }
  private again() {
    const { store, sound } = this.d; sound.wake(); if (this.left) { this.begin(); this.d.setStage("frame"); return; } store.pair("again");
    this.sides = this.sides.map((s) => { const late = new Lateness(s.late.offset); late.settled = s.late.settled; return { ...this.side(), hand: s.hand ?? "right", late, seen: s.seen }; }) as [Side, Side]; this.countDown();
  }
}
