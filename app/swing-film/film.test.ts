// The parts of the before and after film that need no browser. The MP4 is checked against ffprobe where there is one.

import assert from "node:assert/strict";
import { execFileSync, spawnSync } from "node:child_process";
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import path from "node:path";
import { test } from "node:test";
import { LM, type Pose, type Spot } from "../swing/measure";
import { FROM, PANEL, TO, bodyAt, figureOf, filmedOn, keepOf, nearestTo, shotsOf, slowFor, whyNot, windowsFor, type Moments } from "./layout";
import { mp4, type Sample } from "./mp4";

const boxesIn = (b: Uint8Array, from = 0, to = b.length): { name: string; from: number; to: number }[] => {
  const out = [], view = new DataView(b.buffer, b.byteOffset);
  for (let at = from; at < to; ) {
    const size = view.getUint32(at);
    assert.ok(size >= 8 && at + size <= to, "a box runs past its end");
    out.push({ name: new TextDecoder().decode(b.subarray(at + 4, at + 8)), from: at + 8, to: at + size });
    at += size;
  }
  return out;
};

test("the MP4 has its contents first, and says where every picture is", () => {
  const samples: Sample[] = Array.from({ length: 65 }, (_, i) => ({ data: new Uint8Array(10 + i).fill(i), key: i % 60 === 0, at: i }));
  const file = mp4({ wide: 1080, high: 1350, fps: 30, avcC: new Uint8Array([1, 2, 3]), samples });
  assert.deepEqual(boxesIn(file).map((b) => b.name), ["ftyp", "moov", "mdat"]);
  const inside = (names: string[]) => names.reduce((b, n) => boxesIn(file, b.from, b.to).find((x) => x.name === n)!, { name: "", from: 0, to: file.length });
  const table = ["moov", "trak", "mdia", "minf", "stbl"], view = new DataView(file.buffer);
  const words = (name: string) => { const b = inside([...table, name]); return Array.from({ length: (b.to - b.from) / 4 - 1 }, (_, i) => view.getUint32(b.from + 4 + i * 4)); };
  assert.deepEqual(words("stss"), [2, 1, 61]);
  assert.deepEqual(words("stsc"), [2, 1, 30, 1, 3, 5, 1]);
  // Every run starts with the first byte of its first picture.
  assert.deepEqual(words("stco").slice(1).map((at) => file[at]), [0, 30, 60]);
  assert.equal(boxesIn(file, inside(table).from, inside(table).to).some((b) => b.name === "ctts"), false);
});

const ffmpeg = spawnSync("ffmpeg", ["-hide_banner", "-encoders"]).stdout?.toString().includes("libx264");
for (const b of [0, 2]) {
  test(`a player reads every picture back${b ? ", also when they were sent out of order" : ""}`, { skip: !ffmpeg && "no ffmpeg here" }, () => {
    const dir = mkdtempSync(path.join(tmpdir(), "film-"));
    try {
      // Real H.264 from ffmpeg in its own MP4, taken apart and put into ours.
      const theirs = path.join(dir, "a.mp4"), ours = path.join(dir, "b.mp4");
      execFileSync("ffmpeg", ["-v", "error", "-f", "lavfi", "-i", "testsrc=size=320x400:rate=30:duration=2.5", "-c:v", "libx264", "-bf", String(b), "-g", "30", "-pix_fmt", "yuv420p", theirs]);
      const all = readFileSync(theirs), raw = new Uint8Array(all);
      const at = all.indexOf("avcC");
      const avcC = raw.slice(at + 4, at - 4 + all.readUInt32BE(at - 4));
      const packets = (f: string) => JSON.parse(execFileSync("ffprobe", ["-v", "error", "-show_packets", "-of", "json", f]).toString()).packets as { pts_time: string; dts_time: string; pos: string; size: string; flags: string }[];
      const samples = packets(theirs).map((p) => ({ data: raw.slice(+p.pos, +p.pos + +p.size), key: p.flags.startsWith("K"), at: Math.round(+p.pts_time * 30) }));
      assert.equal(samples.some((s, i) => s.at !== i), b > 0);
      writeFileSync(ours, mp4({ wide: 320, high: 400, fps: 30, avcC, samples }));
      const seen = (f: string) => execFileSync("ffmpeg", ["-v", "error", "-xerror", "-i", f, "-f", "framemd5", "-"]).toString().split("\n").filter((l) => l && !l.startsWith("#")).map((l) => l.split(",").at(-1)!.trim());
      assert.equal(seen(ours).length, 75);
      assert.deepEqual(seen(ours), seen(theirs));
      assert.deepEqual(packets(ours).map((p) => p.pts_time), packets(theirs).map((p) => p.pts_time));
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }
  });
}

/** Somebody standing side on, `size` of the picture tall from shoulder to ankle, their feet at `ground`. */
function person(t: number, x: number, size: number, ground: number, aspect: number, v = 1): Pose {
  const p: Spot[] = Array.from({ length: 33 }, () => ({ x: x / aspect, y: ground - size / 2, v: 0 }));
  const put = (ids: number[], dx: number, up: number) => ids.forEach((i) => { p[i] = { x: (x + dx * size) / aspect, y: ground - up * size, v }; });
  put([LM.lShoulder, LM.rShoulder], 0, 1); put([LM.lElbow, LM.rElbow], 0.15, 0.85); put([LM.lWrist, LM.rWrist], 0.3, 0.8);
  put([LM.lHip, LM.rHip], 0, 0.62); put([LM.lKnee, LM.rKnee], 0, 0.3); put([LM.lAnkle, LM.rAnkle], 0, 0);
  return { t, p };
}
const swing = (x: number, size: number, ground: number, aspect: number) => Array.from({ length: 30 }, (_, i) => person(-800 + i * 33, x, size, ground, aspect));

test("two players filmed from different distances come out the same size, on the same line, inside their videos", () => {
  const far = { figure: figureOf(swing(0.9, 0.3, 0.8, 16 / 9), 16 / 9)!, aspect: 16 / 9 }, near = { figure: figureOf(swing(0.28, 0.5, 0.95, 9 / 16), 9 / 16)!, aspect: 9 / 16 };
  assert.ok(Math.abs(far.figure.size - 0.3) < 0.001 && Math.abs(near.figure.size - 0.5) < 0.001);
  for (const forward of [-1, 0, 1] as const) {
  const { high, windows: [a, b] } = windowsFor([{ ...far, forward }, { ...near, forward }]);
  assert.ok(high % 2 === 0 && high <= PANEL.most && high >= PANEL.least);
  for (const [w, { figure, aspect }] of [[a, far], [b, near]] as const) {
    assert.ok(Math.abs(w.w / w.h - PANEL.wide / high) < 1e-9);
    assert.ok(w.y >= -0.002, "shows nothing above the video");
    if (w.w < aspect) assert.ok(w.x >= 0 && w.x + w.w <= aspect + 1e-9);
    assert.ok(w.y + w.h <= 1 + 1e-9, "shows nothing below the video");
    const kept = keepOf(figure, aspect);
    assert.ok(kept.x <= Math.max(0, w.x) + 1e-9 && kept.x + kept.w >= Math.min(aspect, w.x + w.w) - 1e-9 && kept.y <= Math.max(0, w.y) + 1e-9 && kept.y + kept.h >= w.y + w.h - 1e-9, "everything shown was kept");
  }
  assert.ok(Math.abs(far.figure.size / a.h - near.figure.size / b.h) < 1e-9);
  assert.ok(Math.abs((far.figure.ground - a.y) / a.h - (near.figure.ground - b.y) / b.h) < 1e-9);
  }
});

test("nobody seen, no figure", () => {
  assert.equal(figureOf([], 1), null);
  assert.equal(figureOf([person(0, 0.5, 0.4, 0.9, 1, 0.1)], 1), null);
});

test("the film stops at the hit twice, and the lines come only the second time", () => {
  const shots = shotsOf(FROM, TO, 4), stops = shots.filter((s) => s.t === 0);
  assert.ok(shots.every((s) => s.t >= FROM && s.t <= TO));
  assert.equal(shots.at(-1)!.t, 0);
  assert.equal(shots.at(-1)!.lines, 1);
  assert.ok(stops.length > 80);
  const second = shots.findIndex((s) => s.lines > 0);
  assert.ok(shots.slice(0, second).some((s) => s.t > TO - 20), "the first time through shows the follow-through");
  assert.ok(shots.slice(second).every((s) => s.t <= 0));
  assert.ok(shots.length / 30 > 8 && shots.length / 30 < 13);
  assert.equal(slowFor(1000 / 60), 4);
  assert.equal(slowFor(1000 / 30), 3);
});

test("a body between two that were read is between them, and none is made up where there was none", () => {
  const poses = [person(-100, 0.2, 0.4, 0.9, 1), person(-66, 0.3, 0.4, 0.9, 1)];
  assert.ok(Math.abs(bodyAt(poses, -83)![LM.lHip].x - 0.25) < 1e-9);
  assert.equal(bodyAt(poses, 20), null);
  assert.equal(nearestTo([-33, 0, 33], 14), 0 + 1);
});

test("two swings that don't match aren't put side by side as if they did", () => {
  const m = { hand: "right", forward: 1, times: [-650, 0, 350] } as unknown as Moments;
  assert.equal(whyNot(m, m), null);
  assert.equal(whyNot(m, { ...m, hand: "left" }), "hand");
  assert.equal(whyNot(m, { ...m, forward: -1 }), "side");
  assert.equal(whyNot(m, { ...m, forward: 0 }), null);
  assert.equal(whyNot(m, { ...m, times: [-100, 0] }), "short");
});

test("a video's own date is offered only when it can be believed", () => {
  const now = Date.UTC(2026, 11, 22, 12), days = (n: number) => ({ made: now, filmed: now - n * 86_400_000 });
  assert.deepEqual(filmedOn(days(14), days(1)), { before: "2026-12-08", after: "2026-12-21" });
  assert.deepEqual(filmedOn(days(14), { made: now, filmed: now - 5000 }), { before: "2026-12-08", after: "" }, "a copy made as it was picked");
  assert.deepEqual(filmedOn(days(1), days(14)), { before: "", after: "" });
  assert.deepEqual(filmedOn({ made: now, filmed: null }, days(1)), { before: "", after: "2026-12-21" });
});
