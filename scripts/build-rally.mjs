// Builds Ghost Rally (apps/rally), the camera game, as a plain static site with no server:
//
//   npm run build:rally                 # writes out/play/. RALLY_SITE_URL is its address, for link previews.
//   npm run build:rally -- --preview    # writes out/play-preview/, to look at privately. It has no address to share,
//                                       # so it offers no links to friends and no saved pictures.
//   npm run build:rally -- --test       # writes out/play-test/, the same page with a made-up player the browser
//                                       # test can stand in front of the camera (apps/rally/play.mjs).
//
// The body tracker is Google's (MediaPipe Pose Landmarker, lite), Apache 2.0 for both the code and the model. Its code
// comes from npm. The model file is downloaded once from Google's own storage, checked against the fingerprint below and
// kept in node_modules/.cache; it never goes in git. The page's security policy lets it talk to its own address only, so
// neither the camera picture nor the tracker's own usage report can leave the device.

import { createHash } from "node:crypto";
import { cp, mkdir, readFile, rm, stat, writeFile } from "node:fs/promises";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { build, transform } from "esbuild";

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const preview = process.argv.includes("--preview");
const test = process.argv.includes("--test");
const OUT = path.join(ROOT, "out", preview ? "play-preview" : test ? "play-test" : "play");
const SRC = path.join(ROOT, "apps/rally/src");
const TRACKER = path.join(ROOT, "node_modules/@mediapipe/tasks-vision");
const MODEL = {
  url: "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task",
  sha256: "59929e1d1ee95287735ddd833b19cf4ac46d29bc7afddbbf6753c459690d574a",
};
const FONTS = [["ghost-body", "sora-latin.woff2", "100 800"], ["ghost-mono", "dm-mono-latin-400.woff2", "400"], ["ghost-mono", "dm-mono-latin-500.woff2", "500"]];
const TITLE = "Ghost Rally";
const ABOUT = "Swing at your camera, smash the wall, race your ghost. One minute a round.";
const SEARCH = "A game played by swinging an empty hand in front of a laptop or phone camera. A black, line-drawn squash court; the player breaks tiles on the front wall by swinging as the ball arrives, for sixty seconds, against a cyan ghost of an earlier round.";

const fingerprint = (data) => createHash("sha256").update(data).digest("hex");

async function model() {
  const kept = path.join(ROOT, "node_modules/.cache/ghost-rally", `${MODEL.sha256.slice(0, 12)}.bin`);
  const have = await readFile(kept).catch(() => null);
  if (have && fingerprint(have) === MODEL.sha256) return have;
  const res = await fetch(MODEL.url);
  if (!res.ok) throw new Error(`the body tracker's model didn't download (${res.status})`);
  const data = Buffer.from(await res.arrayBuffer());
  if (fingerprint(data) !== MODEL.sha256) throw new Error("the downloaded model isn't the one this game was checked with");
  await mkdir(path.dirname(kept), { recursive: true });
  await writeFile(kept, data);
  return data;
}

const escape = (s) => s.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/"/g, "&quot;");

const data = await model();
const tag = Date.now().toString(36);
// The tracker's files keep their names between builds of the game, so a returning player doesn't download them again.
const files = {
  loader: "tracker/vision_wasm_internal.js", wasm: "tracker/vision_wasm_internal.wasm", model: `tracker/pose-lite-${MODEL.sha256.slice(0, 8)}.bin`,
  wasmBytes: (await stat(path.join(TRACKER, "wasm/vision_wasm_internal.wasm"))).size, modelBytes: data.length,
};
const js = (await build({
  ...(test ? { stdin: { contents: 'export * from "./main"; export * from "./actor";', resolveDir: SRC, loader: "ts" }, globalName: "Rally" } : { entryPoints: [path.join(SRC, "main.ts")] }), bundle: true, minify: true, write: false, format: "iife", target: ["es2020", "safari15"],
  define: { RALLY_FILES: JSON.stringify(files), RALLY_PREVIEW: String(preview) }, legalComments: "none", logLevel: "warning",
})).outputFiles[0].text;
const faces = FONTS.map(([family, file, weight]) => `@font-face{font-family:"${family}";src:url("fonts/${file}") format("woff2");font-weight:${weight};font-display:swap}`).join("");
const css = (await transform(faces + (await readFile(path.join(SRC, "style.css"), "utf8")), { loader: "css", minify: true, target: ["safari15", "chrome111"] })).code;
const url = process.env.RALLY_SITE_URL?.replace(/\/*$/, "/");
const policy = "default-src 'none'; script-src 'self' 'wasm-unsafe-eval'; style-src 'self'; font-src 'self'; img-src 'self' blob: data:; media-src 'self' blob:; connect-src 'self' blob:; base-uri 'none'; form-action 'none'";
const html = `<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">${preview ? "" : `\n<meta http-equiv="Content-Security-Policy" content="${policy}">`}
<meta name="viewport" content="width=device-width, initial-scale=1${preview ? "" : ", viewport-fit=cover"}">
<meta name="referrer" content="no-referrer">
<meta name="theme-color" content="#000000">
<title>${TITLE}</title>
<meta name="claude:search" content="${escape(SEARCH)}">
<meta name="description" content="${escape(ABOUT)}">
<meta property="og:title" content="${TITLE}">
<meta property="og:description" content="${escape(ABOUT)}">
<meta property="og:type" content="website">${url ? `\n<meta property="og:url" content="${escape(url)}">\n<meta property="og:image" content="${escape(url)}preview.png">\n<meta name="twitter:card" content="summary_large_image">` : ""}
<link rel="icon" href="favicon.ico">
<link rel="preload" href="fonts/sora-latin.woff2" as="font" type="font/woff2" crossorigin>
<link rel="stylesheet" href="rally-${tag}.css">
</head>
<body data-stage="home" data-view="split">
${(await readFile(path.join(SRC, "page.html"), "utf8")).trim()}
<script src="rally-${tag}.js"></script>
</body>
</html>
`;

await rm(OUT, { recursive: true, force: true });
await mkdir(path.join(OUT, "tracker"), { recursive: true });
await mkdir(path.join(OUT, "fonts"), { recursive: true });
await Promise.all([
  writeFile(path.join(OUT, "index.html"), html),
  writeFile(path.join(OUT, `rally-${tag}.js`), js),
  writeFile(path.join(OUT, `rally-${tag}.css`), css),
  writeFile(path.join(OUT, files.model), data),
  ...["vision_wasm_internal.js", "vision_wasm_internal.wasm"].map((f) => cp(path.join(TRACKER, "wasm", f), path.join(OUT, "tracker", f))),
  // Apache 2.0 asks for these to travel with the files.
  cp(path.join(TRACKER, "LICENSE"), path.join(OUT, "tracker/LICENSE.txt")),
  cp(path.join(TRACKER, "NOTICE"), path.join(OUT, "tracker/NOTICE.txt")),
  cp(path.join(ROOT, "app/favicon.ico"), path.join(OUT, "favicon.ico")),
  cp(path.join(ROOT, "apps/rally/preview.png"), path.join(OUT, "preview.png")),
  ...[...FONTS.map(([, f]) => f), "sora-OFL.txt", "dm-mono-OFL.txt"].map((f) => cp(path.join(ROOT, "public/ghost/fonts", f), path.join(OUT, "fonts", f))),
]);
console.log(`wrote ${path.relative(ROOT, OUT)}/ (game ${Math.round(js.length / 1024)} KB, tracker ${((files.wasmBytes + files.modelBytes) / 1e6).toFixed(1)} MB before compression)`);
