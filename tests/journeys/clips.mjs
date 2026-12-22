// Made-up videos for the film counter and the body check, drawn and recorded by ffmpeg when they're first needed and
// kept in out/journeys. No real person is in them: the player is the example picture the site already ships.

import { spawn } from "node:child_process";
import { mkdir, rename, stat, writeFile } from "node:fs/promises";
import path from "node:path";

const RATE = 48_000;

/** The same numbers every run. */
function dice(seed) {
  let s = seed >>> 0;
  return () => {
    s = (s + 0x6d2b79f5) >>> 0;
    let t = Math.imul(s ^ (s >>> 15), 1 | s);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** A quiet room with a ball struck at each of `hits` (s), each one off the wall 0.4 s later. */
export function room(hits, seconds) {
  const r = dice(7);
  const out = Buffer.alloc(44 + seconds * RATE * 2);
  out.write("RIFF", 0);
  out.writeUInt32LE(out.length - 8, 4);
  out.write("WAVEfmt ", 8);
  out.writeUInt32LE(16, 16);
  out.writeUInt16LE(1, 20);
  out.writeUInt16LE(1, 22);
  out.writeUInt32LE(RATE, 24);
  out.writeUInt32LE(RATE * 2, 28);
  out.writeUInt16LE(2, 32);
  out.writeUInt16LE(16, 34);
  out.write("data", 36);
  out.writeUInt32LE(out.length - 44, 40);
  const knocks = hits.flatMap((t) => [{ t, loud: 0.8, ring: 0.007, hz: 3100 }, { t: t + 0.4, loud: 0.25, ring: 0.005, hz: 2300 }]);
  for (let i = 0; i < seconds * RATE; i += 1) {
    const now = i / RATE;
    let v = (r() - 0.5) * 0.004;
    for (const k of knocks) {
      const since = now - k.t;
      if (since >= 0 && since < 0.08) v += k.loud * Math.exp(-since / k.ring) * (0.6 * Math.sin(2 * Math.PI * k.hz * since) + 0.8 * (r() - 0.5));
    }
    out.writeInt16LE(Math.round(Math.max(-1, Math.min(1, v)) * 32_000), 44 + i * 2);
  }
  return out;
}

const run = (args) =>
  new Promise((done, failed) => {
    const p = spawn("ffmpeg", ["-v", "error", "-y", ...args], { stdio: ["ignore", "ignore", "pipe"] });
    let said = "";
    p.stderr.on("data", (d) => (said += d));
    p.on("error", () => failed(new Error("ffmpeg isn't here. Install it, or leave out the journeys that film: --only coach,team")));
    p.on("close", (code) => (code ? failed(new Error(`ffmpeg: ${said.slice(0, 400)}`)) : done()));
  });

// Playwright's Chromium opens no H.264, and Safari's engine is happiest with what an iPhone makes.
const CODEC = { chromium: ["webm", ["-c:v", "libvpx", "-deadline", "realtime", "-cpu-used", "8", "-b:v", "2M", "-c:a", "libopus"]], webkit: ["mp4", ["-c:v", "libx264", "-preset", "ultrafast", "-crf", "20", "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-c:a", "aac"]] };

/** Makes both clips for one browser, once. */
export async function clips(root, engine) {
  const dir = path.join(root, "out/journeys/clips");
  await mkdir(dir, { recursive: true });
  const [ext, how] = CODEC[engine];
  const make = async (name, hits, seconds, picture, change = []) => {
    const file = path.join(dir, `${name}.${ext}`);
    if (await stat(file).catch(() => null)) return file;
    const sound = path.join(dir, `${name}-${engine}.wav`);
    await writeFile(sound, room(hits, seconds));
    const part = path.join(dir, `making-${process.pid}-${name}.${ext}`);
    await run([...picture, "-i", sound, "-t", String(seconds), ...change, ...how, part]);
    await rename(part, file);
    return file;
  };
  const [film, body] = await Promise.all([
    make("three-balls", [1.5, 5.4, 9.5], 12, ["-f", "lavfi", "-i", "testsrc=size=320x240:rate=30"]),
    // One hit and few frames, because the tracker takes seconds a frame without a graphics chip. 15 a second is the fewest
    // the body check reads: with fewer, no picture may be near enough to the hit. The hit is early because the second before
    // each one is read too, and here most of that second is before the video starts.
    // The page measures nothing unless the player's hand moves fast until the hit, so the picture is turned round on the
    // player's own hips for two pictures and back just before it, which moves the hand across them. It also drifts by two
    // dots a picture, because a hit whose pictures are all the same one is left out.
    make("a-swing-moving", [0.5], 2, ["-loop", "1", "-framerate", "15", "-i", path.join(root, "public/coach/example-swing.jpg")], ["-vf", "crop=1000:912:58+2*n:0,hflip=enable='between(t,0.3,0.45)'"]),
  ]);
  return { film, body };
}
