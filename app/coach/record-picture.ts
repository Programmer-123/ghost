// A coach's results as one picture to post: the headline, a line for every player from their first count to their
// re-test, and who is in it. No names, and nothing on it that the page doesn't say.

import { YOU_COLOUR } from "../ghost/colours";
import { H, INK, M, MOCK, SOFT, W, faces, lines, start } from "./picture";
import { rate } from "./plan";
import { LINE_WORDS, clearWords, headline, months, range, whoWords, type Total } from "./record";

export async function drawRecord(total: Total, coach: string): Promise<HTMLCanvasElement | null> {
  const f = await faces();
  const d = start(H, f);
  if (!d) return null;
  const { canvas, g, label, rule, name } = d;
  name(M, 112);
  if (total.mock) label("[ mock ]", W - M, 110, { colour: MOCK, right: true });
  else if (coach) label(coach, W - M, 110, { colour: SOFT, right: true });

  g.fillStyle = INK;
  g.font = `200 96px ${f.body}`;
  lines(g, headline(total), W - 2 * M, 2).forEach((l, i) => g.fillText(l, M - 5, 268 + i * 104));
  label(months(total), M, 430, { colour: SOFT });

  // First counts on the left, re-tests on the right, a line for each player and a heavy one for everyone together.
  const [left, right, top, foot] = [M + 176, W - M - 212, 510, 930];
  const [low, high] = range(total);
  const y = (share: number) => foot - ((foot - top) * (share - low)) / (high - low);
  const line = (a: number, b: number, thick: number, alpha: number) => {
    g.globalAlpha = alpha;
    g.lineWidth = thick;
    g.strokeStyle = YOU_COLOUR;
    g.fillStyle = YOU_COLOUR;
    g.beginPath();
    g.moveTo(left, y(a));
    g.lineTo(right, y(b));
    g.stroke();
    for (const [x, v] of [[left, a], [right, b]]) {
      g.beginPath();
      g.arc(x, y(v), thick * 1.7, 0, 7);
      g.fill();
    }
    g.globalAlpha = 1;
  };
  for (const r of total.rows) line(rate(r.before), rate(r.after), 3, 0.42);
  line(total.before, total.after, 9, 1);
  const number = (n: number, x: number, colour: string, end: boolean) => {
    g.fillStyle = colour;
    g.font = `200 84px ${f.body}`;
    const wide = g.measureText(String(n)).width;
    const small = 40;
    const at = end ? x : x - wide - small;
    g.fillText(String(n), at, y(n) + 30);
    g.font = `200 ${small}px ${f.body}`;
    g.fillText("%", at + wide + 3, y(n) + 30);
  };
  number(total.before, left - 34, "rgb(237 239 245 / 0.6)", false);
  number(total.after, right + 34, YOU_COLOUR, true);
  label("First count", M, 1002);
  label("Re-test", W - M, 1002, { right: true });

  rule(1042);
  g.font = `300 29px ${f.body}`;
  g.fillStyle = SOFT;
  g.fillText(LINE_WORDS, M, 1098, W - 2 * M);
  g.fillStyle = INK;
  g.fillText(clearWords(total), M, 1142, W - 2 * M);
  g.fillStyle = SOFT;
  g.fillText(whoWords(total), M, 1186, W - 2 * M);
  label("[ counted by hand ]", M, H - 64);
  return canvas;
}
