// The lesson report as pages, each as tall as a phone's screen at the most. The first says whose lesson it was, the one
// thing they worked on, what their coach thought and how the swing looks now. The next holds the count, what to do
// until next time and where to aim. Every number keeps the label that says where it came from, because a page travels
// without us. Drawn in the browser from what is on this phone; nothing is uploaded.

import { GHOST_COLOUR, YOU_COLOUR } from "../ghost/colours";
import { LOW_M, MID, project } from "../ghost/target/court-view";
import { FLOOR, WALL, drawnFloor } from "../ghost/target/target";
import { show } from "../swing/compare";
import { metric } from "../swing/measure";
import { BRAND, BRAND_FILE } from "./brand";
import { chatUrl, shownBook, shownPhone } from "./details";
import { INKS, INK_COLOUR, WINDOW, drawMarks, place } from "./frame";
import { INK, M, MOCK, QUIET, RULE, SOFT, W, drawFrom, drawStill, faces, fileOf, hasFace, start, type Faces } from "./picture";
import { pdfOf, type PdfPage } from "./pdf";
import { asSet } from "./practice";
import { courtSide, encode, firstOf, floorFor, rate, retestsOf, type Count, type CourtAim, type Lesson, type Plan, type Side } from "./plan";
import { SWING_TAGS, aimFor, asOf, basis, betweenWords, changeWords, askCount, dueWords, fileName, has, lessonDay, noteLines, shapeOf, startBasis, whenWords, type Moved, type PartId, type Sources } from "./report";
import { drawSwing, edge, type Drawn } from "./report-body";
import { SMALL, beside, big, stack, tag, tagWide, tags, text, under, type Block, type Pen } from "./report-type";
import type { Still } from "./stills";
import { INK_WORDS, VERDICT_WORDS, capital, coachName, day, outcome, retestName, shotWords, tapeWords, targetWords } from "./words";

/** The tallest a page gets: a phone's screen. One with less on it is shorter, so nobody scrolls through nothing. */
const PAGE_H = 2400;
const TOP = 176; // under the line along the top
const FOOT = 136; // what is left under the last part, for the line along the bottom
/** The coach's photo at the top of the first page, how far down it starts, and how much further down it puts the rest. */
const FACE = { side: 132, top: 60, lift: 190 } as const;
/** The space each side of the line between two parts: this, or less where that saves a page. */
const ROOM = [38, 58] as const;
const GAP = 36;
const HALF = (W - 2 * M - GAP) / 2;
const TALL = (HALF * WINDOW[1]) / WINDOW[0];
const RIGHT = M + HALF + GAP;
const FULL = W - 2 * M;
const COLOUR: Record<Side, string> = { before: YOU_COLOUR, after: GHOST_COLOUR };
const SIDES = [["before", M], ["after", RIGHT]] as const;
/** What the small print is set in. */
const BODY = { size: 33, high: 47, colour: SOFT };

type G = CanvasRenderingContext2D;
const said = (words: string, colour = SOFT): Block => ({
  high: 34,
  draw: (pen, y) => {
    const full = `[ ${words} ]`; // smaller where a long name is in it
    tag(pen, full, M, y + 26, { colour, size: SMALL * Math.min(1, FULL / tagWide(pen.g, pen.f, full)) });
  },
});

// ---- the first page -----------------------------------------------------------------------------------------------

function title(g: G, f: Faces, plan: Plan, at: number): Block {
  // With no name on it, the shot takes the name's place.
  const name = plan.player || capital(shotWords(plan));
  let size = 124;
  do g.font = `200 ${size}px ${f.body}`;
  while (g.measureText(name).width > FULL && (size -= 4) > 60);
  const base = Math.round(size * 0.76);
  return stack(38, { high: base, draw: (pen, y) => big(pen, name, "", M, y + base, size, FULL, INK, 60) }, tags(g, f, [...(plan.player ? [shotWords(plan)] : []), lessonDay(at)], SOFT, M, FULL));
}

function cue(g: G, f: Faces, plan: Plan): Block | null {
  if (!plan.cue) return null;
  const size = plan.cue.length > 70 ? 78 : 98;
  return under(outcome(plan) ? "What we worked on" : "Your one thing", text(g, f, plan.cue, { size, high: Math.round(size * 1.04), serif: true }, M, FULL, 6));
}

/** What the coach wrote, a line for each thing. */
function note(g: G, f: Faces, plan: Plan, lesson: Lesson): Block | null {
  const all = noteLines(lesson.note);
  if (!all.length) return null;
  const type = { size: 45, high: 58, serif: true };
  return under(
    `From ${coachName(plan)}`,
    stack(30, ...all.map((l) => {
      const words = text(g, f, l.text, type, M, FULL, 12);
      return l.lead ? stack(10, tags(g, f, [l.lead], INK, M, FULL), words) : words;
    })),
  );
}

/** Before and after, side by side, with the one number that changed under each. */
function pair(g: G, f: Faces, plan: Plan, src: Sources, photos: boolean, lines: boolean, top: Moved | null, counted: boolean): Block {
  const drawn = Object.fromEntries(SIDES.map(([s]) => [s, { swing: src.swings[s]!, colour: COLOUR[s], tilt: s === "after" ? (src.tilt ?? 0) : 0 }])) as Record<Side, Drawn>;
  const pictures: Block = {
    high: 46 + TALL,
    draw: async (pen, y) => {
      for (const [side, x] of SIDES) {
        tag(pen, capital(side), x, y + 22, { colour: COLOUR[side] });
        if (lines) await drawSwing(pen.g, drawn[side], [drawn.before, drawn.after], plan.hand, top?.id ?? null, photos, x, y + 46, HALF);
        else {
          await drawStill(pen.g, src.stills[side]!, x, y + 46, HALF, false);
          edge(pen.g, x, y + 46, HALF, TALL);
        }
      }
    },
  };
  if (!lines) return pictures;
  if (!top) return stack(26, pictures, said(SWING_TAGS));
  const numbers: Block = {
    high: 116,
    draw: (pen, y) => {
      for (const [side, x] of SIDES) {
        big(pen, show(top.id, top[side]), "", x, y + 110, 140, HALF, COLOUR[side]);
      }
    },
  };
  return stack(
    26,
    pictures,
    stack(20, numbers, text(g, f, changeWords(top), { size: 38, high: 50 }, M, FULL, 2)),
    stack(16, said(SWING_TAGS), text(g, f, basis(top, counted), BODY, M, FULL, 6)),
  );
}

/** One swing, on their picture: where they are starting from. */
function first(g: G, f: Faces, plan: Plan, src: Sources, photos: boolean, side: Side): Block {
  const mine: Drawn = { swing: src.swings[side]!, colour: YOU_COLOUR };
  const wide = FULL * 0.72;
  const picture: Block = { high: (wide * WINDOW[1]) / WINDOW[0], draw: (pen, y) => drawSwing(pen.g, mine, [mine], plan.hand, null, photos, M, y, wide) };
  return under("Your swing at the hit", stack(24, picture, said(SWING_TAGS), text(g, f, startBasis(mine.swing.body.swings.length), BODY, M, FULL, 3)));
}

/** Their picture with the coach's lines on it, as wide as the page and with no empty edges. */
function drawing(plan: Plan, still: Still): Block {
  const used = INKS.filter((ink) => still.marks.some((k) => k.ink === ink));
  const high = (FULL * WINDOW[1]) / WINDOW[0];
  const b = place(still.view, still, FULL, high);
  const [from, to] = [Math.max(0, b.top), Math.min(high, b.top + b.height)];
  const [l, r] = [Math.max(0, b.left), Math.min(FULL, b.left + b.width)];
  // Shown smaller only where the picture is tall and thin, so it still leaves room for the words round it.
  const k = Math.min(FULL / (r - l), 1080 / (to - from));
  const [wide, tall] = [(r - l) * k, (to - from) * k];
  return under(plan.coach ? `${plan.coach}'s drawing` : "On your video", {
    high: tall + (used.length ? 58 : 0),
    draw: async (pen, y) => {
      const { g } = pen;
      const url = URL.createObjectURL(still.image);
      try {
        const image = new Image();
        image.src = url;
        await image.decode();
        const box = { left: M + (b.left - l) * k, top: y + (b.top - from) * k, width: b.width * k, height: b.height * k };
        g.save();
        g.beginPath();
        g.rect(M, y, wide, tall);
        g.clip();
        g.imageSmoothingQuality = "high";
        g.drawImage(image, box.left, box.top, box.width, box.height);
        drawMarks(g, still.marks, box, FULL / 110);
        g.restore();
      } finally {
        URL.revokeObjectURL(url);
      }
      let x = M;
      for (const ink of used) {
        g.fillStyle = INK_COLOUR[ink];
        g.fillRect(x, y + tall + 36, 40, 6);
        x += 54;
        x += tag(pen, INK_WORDS[ink].player, x, y + tall + 48, { colour: SOFT }) + 34;
      }
    },
  });
}

// ---- the count ----------------------------------------------------------------------------------------------------

function count(g: G, f: Faces, plan: Plan): Block | null {
  const o = outcome(plan);
  const start = firstOf(plan);
  if (!start) return null;
  const by = `counted by hand${plan.remote ? ", by the player" : plan.coach ? `, with ${plan.coach}` : ""}`;
  // A count that went up is worth its size. One that didn't is said just as plainly, and smaller. Both are what the
  // player did, so the new one is orange, as on every other screen: cyan is a target.
  const up = o?.means === "up";
  const size = !o || up ? 150 : 104;
  const cols: (readonly [string, Count, number, string])[] = o
    ? [["First count", o.before, M, SOFT], [retestName(plan, retestsOf(plan).length - 1), o.after, RIGHT, up ? YOU_COLOUR : INK]]
    : [["First count", start, M, YOU_COLOUR]];
  const base = Math.round(size * 0.78);
  const numbers: Block = {
    high: 52 + base + 46,
    draw: (pen, y) => {
      for (const [name, c, x, colour] of cols) {
        tag(pen, `${name} · ${day(c.at)}`, x, y + 22, { size: Math.min(SMALL, (SMALL * HALF) / tagWide(pen.g, pen.f, `${name} · ${day(c.at)}`)) });
        big(pen, String(c.hit), `of ${c.of}`, x, y + 52 + base, size, HALF, colour);
        tag(pen, `${rate(c)}% in`, x, y + 52 + base + 44, { colour: SOFT });
      }
    },
  };
  const words = o ? [VERDICT_WORDS[o.means], betweenWords(plan)].filter(Boolean).join(" ") : "This is the number to move.";
  return stack(26, numbers, text(g, f, words, { size: 38, high: 52 }, M, FULL, 4), chart(plan), said(by));
}

/** Every count of this shot over time, once there are enough to make a line. */
function chart(plan: Plan): Block | null {
  const counts = plan.counts.filter((c) => !c.other && asSet(c)); // one made easier or harder can't sit on the same line
  if (counts.length < 3) return null;
  const [left, right, top, foot] = [M + 86, W - M - 16, 24, 304];
  const [from, to] = [counts[0].at, counts[counts.length - 1].at];
  const X = (at: number) => left + 14 + ((at - from) / Math.max(1, to - from)) * (right - left - 14);
  const Y = (share: number) => foot - ((foot - top) * share) / 100; // none to all, as on the player's page, so a rise looks its size
  const kinds = [["test", counts.some((c) => c.kind !== "practice"), plan.remote ? "Test of 40" : "Counted together"], ["own", counts.some((c) => c.kind === "practice"), "Practice"]] as const;
  return {
    high: 402,
    draw: (pen, y) => {
      const { g } = pen;
      const dot = (x: number, at: number, solid: boolean, r: number) => {
        g.beginPath();
        g.arc(x, at, r, 0, Math.PI * 2);
        g.fillStyle = solid ? INK : "#000";
        g.fill();
        g.strokeStyle = INK;
        g.lineWidth = 3;
        g.stroke();
      };
      for (const v of [0, 50, 100]) {
        g.fillStyle = RULE;
        g.fillRect(left, y + Y(v), right - left, 1.5);
        tag(pen, `${v}%`, M, y + Y(v) + 9, { colour: QUIET, size: 24, space: 0.02 });
      }
      g.strokeStyle = SOFT;
      g.lineWidth = 3;
      g.lineJoin = "round";
      g.beginPath();
      counts.forEach((c, i) => (i ? g.lineTo(X(c.at), y + Y(rate(c))) : g.moveTo(X(c.at), y + Y(rate(c)))));
      g.stroke();
      for (const c of counts) dot(X(c.at), y + Y(rate(c)), c.kind !== "practice", c.kind === "practice" ? 8 : 12);
      tag(pen, day(from), left, y + foot + 38, { colour: QUIET, size: 24 });
      tag(pen, day(to), right, y + foot + 38, { colour: QUIET, size: 24, right: true });
      let x = M;
      for (const [kind, there, words] of kinds) {
        if (!there) continue;
        dot(x + 12, y + 384, kind === "test", kind === "test" ? 12 : 8);
        x += 36;
        x += tag(pen, words, x, y + 393, { colour: SOFT }) + 34;
      }
    },
  };
}

// ---- until next time ----------------------------------------------------------------------------------------------

/** The court from behind, with the box to land it in, as the page draws it. */
function court(plan: Plan, aim: CourtAim, x: number, wide: number): Block {
  const [left, foot] = project(0, 0, FLOOR.length_m);
  const top = project(0, LOW_M, 0)[1];
  const k = wide / (-2 * left);
  return {
    high: (foot - top) * k,
    draw: (pen, y) => {
      const { g } = pen;
      const w = FLOOR.width_m;
      const right = courtSide(plan.hand, aim.stroke) === "right";
      const at = (across: number, up: number, back: number): [number, number] => {
        const [px, py] = project(across, up, back);
        return [x + (px - left) * k, y + (py - top) * k];
      };
      const path = (pts: [number, number][], close: boolean) => {
        g.beginPath();
        pts.forEach((p, i) => (i ? g.lineTo(...p) : g.moveTo(...p)));
        if (close) g.closePath();
      };
      g.save();
      g.beginPath();
      g.rect(x - 1, y, wide + 2, (foot - top) * k + 1);
      g.clip();
      g.strokeStyle = "rgb(237 239 245 / 0.4)";
      g.lineWidth = 1.75;
      const inner = FLOOR.box_m + FLOOR.line_m / 2;
      const [near, far] = [FLOOR.short_line_m, FLOOR.box_end_m - FLOOR.line_m / 2];
      const shapes: [[number, number, number][], boolean][] = [
        [[[0, 0, 0], [w, 0, 0], [w, 0, FLOOR.length_m], [0, 0, FLOOR.length_m]], true],
        [[[0, 0, near], [w, 0, near]], false],
        [[[MID, 0, near], [MID, 0, FLOOR.length_m]], false],
        [[[0, 0, near], [inner, 0, near], [inner, 0, far], [0, 0, far]], true],
        [[[w - inner, 0, near], [w, 0, near], [w, 0, far], [w - inner, 0, far]], true],
        [[[0, WALL.out_line_m, 0], [w, WALL.out_line_m, 0], [w, 0, 0], [0, 0, 0]], true],
        [[[0, WALL.service_line_m, 0], [w, WALL.service_line_m, 0]], false],
        [[[0, WALL.tin_m, 0], [w, WALL.tin_m, 0]], false],
      ];
      for (const [pts, close] of shapes) {
        path(pts.map((p) => at(...p)), close);
        g.stroke();
      }
      const d = drawnFloor(floorFor(aim));
      const side = (m: number) => (right ? w - m : m);
      path([at(side(d.lo_m), 0, d.near_m), at(side(d.hi_m), 0, d.near_m), at(side(d.hi_m), 0, d.far_m), at(side(d.lo_m), 0, d.far_m)], true);
      g.fillStyle = "rgb(91 231 240 / 0.28)";
      g.fill();
      g.strokeStyle = GHOST_COLOUR;
      g.lineWidth = 3;
      g.stroke();
      g.restore();
      const front = "Front wall";
      const [cx, cy] = at(w / 2, (WALL.tin_m + WALL.service_line_m) / 2, 0);
      tag(pen, front, cx - tagWide(g, pen.f, front, 24) / 2, cy + 8, { size: 24, colour: QUIET });
    },
  };
}

function practise(g: G, f: Faces, plan: Plan, lesson: Lesson, link: boolean): Block {
  const aim = aimFor(plan, lesson);
  const what = askCount(plan, lesson);
  const words = stack(24, text(g, f, lesson.next, { size: 46, high: 62 }, M, FULL, 8), what && text(g, f, what.line, { ...BODY, size: 36, high: 50 }, M, FULL, 3));
  const wide = 520;
  const x = M + wide + GAP;
  const target = (room: number, at: number) => tags(g, f, ["Land it here"], GHOST_COLOUR, at, room);
  const where = aim.on === "court"
    ? stack(26, beside(court(plan, aim, M, wide), stack(14, target(FULL - wide - GAP, x), text(g, f, `${capital(targetWords({ ...plan, aim }))}.`, { size: 38, high: 52 }, x, FULL - wide - GAP, 6))), text(g, f, tapeWords({ ...plan, aim }) ?? "", BODY, M, FULL, 5))
    : stack(14, target(FULL, M), text(g, f, aim.target, { size: 52, high: 66, weight: 200, colour: GHOST_COLOUR }, M, FULL, 3));
  const button: Block | null = link && what ? {
    high: 166,
    draw: (pen, y) => {
      const { g } = pen;
      const under = "Opens on your phone. No app, no login.";
      if (pen.flat) {
        g.strokeStyle = RULE;
        g.lineWidth = 1.5;
        g.strokeRect(M, y, FULL, 116);
        const chat = "The link to count is in the chat";
        tag(pen, chat, (W - tagWide(g, pen.f, chat, 28)) / 2, y + 68, { colour: SOFT, size: 28 });
        return;
      }
      g.fillStyle = INK;
      g.fillRect(M, y, FULL, 116);
      tag(pen, what.button, (W - tagWide(g, pen.f, what.button, 32)) / 2, y + 69, { colour: "#000", size: 32 });
      pen.links.push({ url: "", x: M, y, w: FULL, h: 116 });
      tag(pen, under, (W - tagWide(g, pen.f, under)) / 2, y + 160);
    },
  } : null;
  return under("Until next time", stack(50, words, where, button));
}

function dates(g: G, f: Faces, plan: Plan, lesson: Lesson): Block | null {
  const due = dueWords(plan, lesson.at);
  // Half a page has no room for a long name at a size to read.
  const full = `Next count${plan.coach ? ` with ${plan.coach}` : ""}`;
  const together = tagWide(g, f, full) > HALF * 1.2 ? "Next count together" : full;
  const both = [...(lesson.when ? [["Next lesson", whenWords(lesson.when)]] : []), ...(due ? [[plan.remote ? "Your next test" : together, due]] : [])];
  if (!both.length) return null;
  const room = both.length > 1 ? HALF : FULL;
  return beside(...both.map(([name, words], i) => {
    const x = i ? RIGHT : M;
    return stack(16, tags(g, f, [name], QUIET, x, room), text(g, f, words, { size: 40, high: 54 }, x, room, 4));
  }));
}

/** The ways to reach the coach, for under the dates. Each says where it goes. */
function reach(g: G, f: Faces, plan: Plan, lesson: Lesson): Block | null {
  const { phone, book } = plan.by ?? {};
  const ways = [
    ...(phone ? [{ words: `Message ${coachName(plan)}`, where: `WhatsApp ${shownPhone(phone)}`, url: chatUrl(phone) }] : []),
    ...(book ? [{ words: lesson.when ? "Book another lesson" : "Book your next lesson", where: shownBook(book), url: book }] : []),
  ];
  if (!ways.length) return null;
  // Side by side where the words still fit at a size to read, and one under the other where a name is long.
  const least = 24;
  const level = ways.length === 1 || ways.every((w) => tagWide(g, f, w.words, least) <= HALF - 48);
  const wide = ways.length > 1 && level ? HALF : FULL;
  const high = 132;
  return {
    high: level ? high : ways.length * (high + 24) - 24,
    draw: (pen, top) => {
      const { g } = pen;
      ways.forEach(({ words, where, url }, i) => {
        const [x, y] = level ? [i ? RIGHT : M, top] : [M, top + i * (high + 24)];
        g.strokeStyle = "rgb(237 239 245 / 0.42)";
        g.lineWidth = 1.5;
        g.strokeRect(x, y, wide, high);
        const size = Math.min(28, (28 * (wide - 48)) / tagWide(g, f, words, 28));
        tag(pen, words, x + (wide - tagWide(g, f, words, size)) / 2, y + 60, { colour: INK, size });
        g.font = `300 28px ${f.body}`;
        const small = 28 * Math.min(1, (wide - 48) / g.measureText(where).width);
        g.font = `300 ${small}px ${f.body}`;
        g.fillStyle = SOFT;
        const at = x + (wide - g.measureText(where).width) / 2;
        g.fillText(where, at, y + 101);
        pen.words.push({ text: where, x: at, y: y + 101, size: small });
        pen.links.push({ url, x, y, w: wide, h: high });
      });
    },
  };
}

// ---- the pages ----------------------------------------------------------------------------------------------------

export type Shown = {
  /** Parts the coach has left out. */
  out: ReadonlySet<PartId>;
  /** Their picture, or only the lines of their body. */
  photos: boolean;
  /** Their name on it. Without it there is no link either, because a link has their name and counts in it. */
  named: boolean;
  /** The change to show under the two swings, or none. */
  top: Moved | null;
  /** The coach's own photo or badge. */
  photo: Blob | null;
};
type Page = { canvas: HTMLCanvasElement; high: number } & Pick<Pen, "words" | "links">;

/** The pages one at a time, so a phone holds one big picture and not four. One with a button on it comes twice: for the
 *  PDF, and as a picture that says where the link is instead. */
async function* drawReport(whole: Plan, lesson: Lesson, src: Sources, shown: Shown, sharp: number): AsyncGenerator<Page & { as: "both" | "pdf" | "picture" }> {
  const f = await faces();
  const ruler = document.createElement("canvas").getContext("2d");
  if (!ruler) throw new Error("no canvas");
  const plan = shown.named ? asOf(whole, lesson) : { ...asOf(whole, lesson), player: "" };
  const there = has(plan, src, shown.photos);
  const on = (id: PartId) => there[id] && !shown.out.has(id);
  const shape = on("swing") ? shapeOf(src, shown.photos) : null;
  const o = on("count") ? outcome(plan) : null;
  const top = stack(64, title(ruler, f, plan, lesson.at), cue(ruler, f, plan));
  // The ways to reach the coach go with the dates, or with what to practise when there are none.
  const [work, when, ways] = [practise(ruler, f, plan, lesson, shown.named), dates(ruler, f, plan, lesson), reach(ruler, f, plan, lesson)];
  const withWays = (b: Block): Block => (ways ? { ...stack(54, b, ways), flat: b } : b);
  const parts: (Block | null)[] = [
    top,
    note(ruler, f, plan, lesson),
    shape && (shape.kind === "both" ? pair(ruler, f, plan, src, shown.photos, shape.lines, shown.top, Boolean(o && o.means !== "short" && o.means !== "level")) : first(ruler, f, plan, src, shown.photos, shape.side)),
    on("drawing") ? drawing(plan, src.stills.reply!) : null,
    on("count") ? count(ruler, f, plan) : null,
    when ? work : withWays(work),
    when && withWays(when),
  ];
  const face = hasFace(plan, shown.photo);
  const lift = (i: number) => (face && i === 0 ? FACE.lift : 0);

  // Each part goes on the page that is open if it fits there, and on the next if not.
  const all = parts.filter((b): b is Block => Boolean(b?.high));
  const sheets: Block[][] = [];
  const tall = (sheet: readonly Block[], room: number, i: number) => TOP + lift(i) + sheet.reduce((n, b) => n + b.high, 0) + 2 * room * (sheet.length - 1) + FOOT;
  for (const b of all) {
    const open = sheets.at(-1);
    if (open && tall([...open, b], ROOM[0], sheets.length - 1) <= PAGE_H) open.push(b);
    else sheets.push([b]);
  }

  const draw = async (i: number, flat: boolean): Promise<Page> => {
    const sheet = flat ? sheets[i].map((b) => b.flat ?? b) : sheets[i];
    const over = tall(sheet, ROOM[1], i) - PAGE_H;
    const room = over > 0 && sheet.length > 1 ? Math.max(ROOM[0], ROOM[1] - over / 2 / (sheet.length - 1)) : ROOM[1];
    const high = Math.round(tall(sheet, room, i));
    const d = start(high, f, sharp);
    if (!d) throw new Error("no room for a page"); // or a report with a page missing would look like a whole one
    const pen: Pen = { ...d, f, words: [], links: [], flat };
    const down = lift(i);
    if (down) {
      pen.words.push(...(await drawFrom(pen.g, f, plan, shown.photo, M, FACE.top, FACE.side, FULL)));
      pen.rule(FACE.top + FACE.side + 40);
    }
    const head = `Lesson report${plan.coach && !down ? ` · ${plan.coach}` : ""}`;
    const right = plan.sample ? "[ mock ]" : i ? plan.player || day(lesson.at) : "";
    tag(pen, head, M, 108 + down, { colour: INK, size: Math.min(28, (28 * (FULL - tagWide(ruler, f, right, 28) - 30)) / tagWide(ruler, f, head, 28)) });
    if (right) tag(pen, right, W - M, 108 + down, { colour: plan.sample ? MOCK : SOFT, right: true, size: 28 });
    let y = TOP + down;
    for (const [k, b] of sheet.entries()) {
      if (k) {
        pen.rule(y + room);
        y += 2 * room;
      }
      await b.draw(pen, y);
      y += b.high;
    }
    tag(pen, `Made with ${BRAND}`, W - M, high - 60, { size: 24, right: true });
    if (sheets.length > 1) tag(pen, `${i + 1} of ${sheets.length}`, M, high - 60, { size: 24 });
    return { canvas: pen.canvas, high, words: pen.words, links: pen.links };
  };
  for (const i of sheets.keys()) {
    const page = await draw(i, false);
    const button = page.links.length > 0;
    yield { ...page, as: button ? "pdf" : "both" };
    if (button) yield { ...(await draw(i, true)), as: "picture" };
  }
}

/** `pages` = the PDF's own, to look at before it goes. */
export type Report = { pdf: File; pages: File[]; pictures: File[] };
/** The report as a file to send, and as pictures of its pages. Null when `stale` says nobody is waiting for it. */
export async function makeReport(plan: Plan, lesson: Lesson, src: Sources, shown: Shown, link: (code: string) => string, stale: () => boolean = () => false): Promise<Report | null> {
  const [seen, pictures]: File[][] = [[], []];
  const pages: PdfPage[] = [];
  // Opened from the report, the plan has today's homework in it.
  const url = shown.named ? link(encode({ ...plan, drill: lesson.next || plan.drill })) : "";
  for await (const p of drawReport(plan, lesson, src, shown, 2)) {
    if (stale()) return null;
    const file = await fileOf(p.canvas, `${BRAND_FILE}-lesson-${pictures.length + 1}`, true);
    if (!file) throw new Error("a page wouldn't turn into a picture");
    if (p.as !== "pdf") pictures.push(file);
    if (p.as !== "picture") seen.push(file);
    if (p.as !== "picture") pages.push({ jpeg: new Uint8Array(await file.arrayBuffer()), px: [p.canvas.width, p.canvas.height], size: [W, p.high], words: p.words, links: p.links.map((l) => ({ ...l, url: l.url || url })) });
    p.canvas.width = 0; // a phone has little room for pictures this size, and is slow to notice one is finished with
  }
  const name = fileName(shown.named ? plan : { ...plan, player: "" }, lesson.at);
  return { pdf: new File([pdfOf(pages, { title: name, author: plan.coach || BRAND })], `${name}.pdf`, { type: "application/pdf" }), pages: seen, pictures };
}
/** The change as the coach picks it: "Front knee bend: 34° to 57°". */
export const choiceWords = (c: Moved) => `${metric(c.id).name}: ${show(c.id, c.before)} to ${show(c.id, c.after)}`;
