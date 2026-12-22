import assert from "node:assert/strict";
import { test } from "node:test";
import { ALL, CLOSEST, GRADES, MOST_MS, ROOM, clock, dragTo, endedWords, fileName, fit, keepOn, mbFor, moments, nextGap, noMicFrom, noMicWords, panelOf, pickType, pinch, showing, sizeFor, sizeWords, snapTo, tapped, tidied, timer, under, type Stroke } from "./clip";

const knows = (...types: string[]) => (type: string) => types.includes(type);
const AAC = "video/mp4;codecs=avc1.42E01E,mp4a.40.2";

test("only a file every phone plays is made", () => {
  assert.equal(pickType(knows(AAC, "video/mp4"), true), AAC);
  assert.equal(pickType(knows("video/mp4;codecs=avc1.42E01E", "video/mp4"), false), "video/mp4;codecs=avc1.42E01E");
  assert.equal(pickType(knows("video/webm"), true), null, "WebM doesn't play on an iPhone");
  assert.equal(pickType(knows("video/mp4", "video/mp4;codecs=vp9"), true), null, "Chrome without AAC puts VP9 and Opus in an MP4");
  assert.equal(pickType(knows("video/mp4"), true), "video/mp4", "an older Safari, which only answers to the plain name");
});

test("the picture is 720 on its short side, even, and never bigger than it was", () => {
  assert.deepEqual(sizeFor(1080, 1920, 720), { w: 720, h: 1280 });
  assert.deepEqual(sizeFor(3840, 2160, 720), { w: 1280, h: 720 });
  assert.deepEqual(sizeFor(480, 853, 720), { w: 480, h: 854 });
  const odd = sizeFor(1170, 2532, 540);
  assert.ok(odd.w % 2 === 0 && odd.h % 2 === 0);
});

test("a minute is 8 to 12 MB and three are well under 40", () => {
  const { bits } = GRADES.full;
  assert.ok(mbFor(60_000, bits) > 8 && mbFor(60_000, bits) < 12);
  assert.ok(mbFor(MOST_MS, bits) < 35);
  assert.ok(mbFor(MOST_MS, GRADES.light.bits) < mbFor(MOST_MS, bits));
});

test("a phone that is late draws fewer pictures, and doesn't change its mind", () => {
  assert.equal(nextGap(33, 34), 33);
  assert.equal(nextGap(33, 48), 50);
  assert.equal(nextGap(50, 52), 50);
  assert.equal(nextGap(50, 40), 50);
  assert.equal(nextGap(66, 200), 66);
});

test("the name, the time and the size", () => {
  assert.equal(fileName("regroove", "22 Dec"), "regroove-clip-22-dec.mp4");
  assert.equal(clock(34_400), "0:34");
  assert.equal(clock(MOST_MS), "3:00");
  assert.equal(timer(61_000), "1:01");
  assert.equal(timer(MOST_MS - 9_200), "10 left");
  assert.equal(timer(MOST_MS + 40), "0 left");
  assert.equal(sizeWords(34_000, 6_100_000), "0:34 · 6 MB");
  assert.equal(sizeWords(3_000, 400_000), "0:03 · under 1 MB");
});

test("every phone gets the way round with the biggest picture, and nothing falls off", () => {
  const tall = 720 / 1396, wide = 1280 / 860;
  assert.equal(fit(390, 664, tall).as, "sides", "an iPhone with Safari's bars showing");
  assert.equal(fit(390, 844, tall).as, "rows");
  assert.equal(fit(390, 844, wide).as, "rows");
  assert.equal(fit(844, 390, tall).as, "beside");
  assert.equal(fit(1440, 900, wide).as, "beside");
  for (const [W, H] of [[320, 568], [360, 640], [390, 844], [430, 932], [768, 1024], [844, 390], [667, 375], [1440, 900]]) {
    for (const shape of [tall, 1, wide]) {
      const f = fit(W, H, shape);
      const [w, h] = { sides: [W - 2 * ROOM.side, H - ROOM.bar - ROOM.deck], rows: [W, H - ROOM.top - ROOM.tools - ROOM.bar - ROOM.deck], beside: [W - panelOf(W), H - ROOM.bar] }[f.as];
      assert.ok(f.w <= w && f.h <= h && f.w > 100 && f.h > 60, `${W}x${H} ${shape.toFixed(2)}: ${f.as} ${f.w}x${f.h}`);
    }
  }
});

test("a quick finger covers the video and a slow one finds a frame", () => {
  assert.equal(dragTo(0, 300, 300, 300, 20), 20, "right across is all of it");
  const slow = dragTo(5, 1, 40, 300, 20) - 5;
  assert.ok(slow > 0.01 && slow < 0.02, `a pixel at a time moves about half a frame, and was ${slow}`);
  assert.equal(dragTo(0.1, -200, 50, 300, 20), 0);
  assert.equal(dragTo(3, 10, 0, 0, 0), 0, "a video with no length yet");
  assert.equal(snapTo(4.1, [1, 4, 9], 0.3), 4);
  assert.equal(snapTo(6, [1, 4, 9], 0.3), 6);
  assert.equal(snapTo(6, [], 0.3), 6);
});

const line = (when: number | null, ink: Stroke["ink"] = "did"): Stroke => ({ ink, tool: "line", at: [[0, 0], [1, 1]], when });
test("a line shows on its own frame while that is stopped, or all the time when it's kept on", () => {
  const all = [line(2), line(5, "do"), line(null)];
  assert.deepEqual(showing(all, 2, true, 1 / 30), [all[0], all[2]]);
  assert.deepEqual(showing(all, 2, false, 1 / 30), [all[2]]);
  assert.deepEqual(showing(all, 2 + 1 / 30, true, 1 / 30), [all[2]], "the next frame along has its own lines");
  assert.deepEqual(moments([...all, line(2)]), [2, 5]);
  assert.deepEqual(keepOn(all, [all[0]], true, 2).map((s) => s.when), [null, 5, null]);
  assert.deepEqual(keepOn(all, [all[2]], false, 7).map((s) => s.when), [2, 5, 7]);
});

test("a nearly straight finger meant a line", () => {
  const shaky = Array.from({ length: 30 }, (_, i): [number, number] => [0.2 + i * 0.02, 0.5 + (i % 2 ? 0.004 : -0.004)]);
  assert.deepEqual(tidied(shaky, 0.56), { tool: "line", at: [shaky[0], shaky[29]] });
  const round = Array.from({ length: 30 }, (_, i): [number, number] => [0.5 + 0.2 * Math.cos(i / 4.8), 0.5 + 0.2 * Math.sin(i / 4.8)]);
  assert.equal(tidied(round, 0.56).tool, "pen");
  assert.equal(tidied([[0.2, 0.2], [0.8, 0.2], [0.4, 0.2]], 1).tool, "pen", "out and back isn't a line");
  assert.equal(tidied([[0.2, 0.2], [0.2, 0.2]], 1).tool, "pen", "no length at all");
});

test("closer keeps what's under the finger under it, and never shows past the edge", () => {
  const [px, py] = [0.7, 0.3];
  const before = under(ALL, px, py), after = under(pinch(ALL, 2, px, py), px, py);
  assert.ok(Math.abs(before[0] - after[0]) < 1e-9 && Math.abs(before[1] - after[1]) < 1e-9);
  const corner = pinch(ALL, 100, 0, 0);
  assert.equal(corner.zoom, CLOSEST);
  assert.ok(corner.x - 0.5 / corner.zoom >= -1e-9 && corner.y - 0.5 / corner.zoom >= -1e-9);
  assert.deepEqual(tapped(tapped(ALL, 0.5, 0.5), 0.2, 0.9), ALL);
});

test("whatever ended it has a plain sentence, and the usual end has none", () => {
  assert.equal(endedWords("stop", "yes", false), null);
  assert.equal(endedWords("stop", "none", false), null);
  for (const why of ["full", "away", "mic", "broke"] as const) assert.match(endedWords(why, "yes", false) ?? "", /^[A-Z].*\.$/);
  assert.match(endedWords("stop", "silent", false) ?? "", /microphone/);
  assert.match(endedWords("stop", "yes", true) ?? "", /lost the end/);
});

test("no microphone says why, and what to do on this phone", () => {
  assert.equal(noMicFrom("NotAllowedError"), "refused");
  assert.equal(noMicFrom("NotFoundError"), "missing");
  assert.equal(noMicFrom("NotReadableError"), "busy");
  assert.match(noMicWords("refused", "iPhone").how, /Website Settings/);
  assert.match(noMicWords("refused", "Linux; Android 15").how, /Permissions/);
  assert.match(noMicWords("refused", "Macintosh").how, /address/);
});
