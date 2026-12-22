// The team's code as a picture to print or post: the team, the shot, and the code to scan.

import { H, INK, M, SOFT, W, faces, lines, start } from "./picture";
import type { Team } from "./plan";
import { TEST_BALLS } from "./plan";
import { capital, coachName, shotWords } from "./words";

export async function drawPoster(team: Team, squares: readonly boolean[][]): Promise<HTMLCanvasElement | null> {
  const f = await faces();
  const d = start(H, f);
  if (!d) return null;
  const { canvas, g, label, name } = d;
  name(M, 112);
  g.fillStyle = INK;
  g.font = `200 92px ${f.body}`;
  const title = lines(g, team.team.name, W - 2 * M, 2);
  title.forEach((l, i) => g.fillText(l, M - 4, 246 + i * 98));
  const under = 246 + (title.length - 1) * 98 + 62;
  g.font = `300 34px ${f.body}`;
  g.fillStyle = SOFT;
  g.fillText(`${capital(shotWords(team))}. How many of ${TEST_BALLS} go in?`, M, under, W - 2 * M);

  // Whole pixels for every square, so a print or a small screen keeps its edges.
  const across = squares.length + 8;
  const px = Math.floor(Math.min(W - 2 * M, H - under - 270) / across);
  const [side, x, y] = [px * across, Math.round((W - px * across) / 2), under + 56];
  g.fillStyle = "#fff";
  g.fillRect(x, y, side, side);
  g.fillStyle = "#000";
  squares.forEach((row, j) => row.forEach((on, i) => on && g.fillRect(x + (i + 4) * px, y + (j + 4) * px, px, px)));

  label("Scan it with your camera", M, H - 144, { colour: INK });
  label("Any phone. No app, no login.", M, H - 104);
  const to = `Then send your count to ${coachName(team)}`; // somebody who scans it has no chat to go back to
  label(to, M, H - 64, { size: Math.min(23, (23 * 50) / to.length) });
  return canvas;
}
