// Builds the coach page (/coach) as a plain static site, so a coach or a player can open it with no server of ours:
//
//   npm run build:coach                 # writes out/coach/ (index.html, the scripts, one stylesheet, the fonts)
//   npm run build:coach -- --single     # writes out/coach.html, everything in one file, to look at. It says on the
//                                       # page that it is a preview, because a link made in it has no address to open.
//
// COACH_SITE_URL, when set, is the address the site will live at; link previews need it for their picture. The page's
// own security policy lets it load nothing from anywhere else and send nothing anywhere, which is what the page tells
// a coach. The Next.js app serves the same components at /coach; this only packs them without it.

import { createHash } from "node:crypto";
import { cp, mkdir, readFile, readdir, rm, writeFile } from "node:fs/promises";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { build, transform } from "esbuild";
import { compile } from "@tailwindcss/node";
import { Scanner } from "@tailwindcss/oxide";

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const OUT = path.join(ROOT, "out");
const SITE = path.join(OUT, "coach");
const single = process.argv.includes("--single");
const FONTS = [
  ["ghost-body", "sora-latin.woff2", "100 800", "normal"],
  ["ghost-mono", "dm-mono-latin-400.woff2", "400", "normal"],
  ["ghost-mono", "dm-mono-latin-500.woff2", "500", "normal"],
  ["ghost-serif", "instrument-serif-latin-400-italic.woff2", "400", "italic"],
];
// Read, not imported: older Node 22s can't import a .ts file.
const BRAND = /BRAND = "([^"]+)"/.exec(await readFile(path.join(ROOT, "app/coach/brand.ts"), "utf8"))[1];
const TITLE = `${BRAND} for coaches`;
const ABOUT = "One fix, counted before and after.";
const SEARCH = "A page for sports coaches in black with fine lines. A coach sets one shot, one target and one cue for a player and counts 40 balls In or Out by hand; the player practises from a link; the coach can open a video from the player, draw on a frame and send it back with the cue; two weeks later they count again and see the before and after. Has made-up squash, tennis and golf players to look round.";
const PREVIEW = "Preview copy. Links you send and pictures you save won't work until this page has its own address.";

const read = (...p) => readFile(path.join(ROOT, ...p), "utf8");

// The body check's tracker (app/swing): Google's MediaPipe Pose Landmarker, heavy, Apache 2.0 for code and model. The
// code comes from npm; the model is downloaded once from Google's own storage, checked against this fingerprint, kept
// in node_modules/.cache and never put in git. Both are served from the site itself, so nothing is fetched elsewhere.
// A phone keeps these files for good under the names in app/swing/tracker-files.json, so each name must hold the
// start of its file's fingerprint, and trackerFiles() stops the build when one doesn't match what it is about to ship.
const TRACKER = path.join(ROOT, "node_modules/@mediapipe/tasks-vision");
const FILES = JSON.parse(await readFile(path.join(ROOT, "app/swing/tracker-files.json"), "utf8"));
const MODEL = {
  url: "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_heavy/float16/1/pose_landmarker_heavy.task",
  sha256: "64437af838a65d18e5ba7a0d39b465540069bc8aae8308de3e318aad31fcbc7b",
};
const fingerprint = (data) => createHash("sha256").update(data).digest("hex");
/** Every tracker file the page asks for, by the name it asks with. */
async function trackerFiles() {
  const [model, loader, wasm] = await Promise.all([poseModel(), ...["js", "wasm"].map((ext) => readFile(path.join(TRACKER, `wasm/vision_wasm_internal.${ext}`)))]);
  for (const [what, data] of Object.entries({ model, loader, wasm })) {
    const { file, bytes } = FILES[what], start = fingerprint(data).slice(0, 8);
    if (!file.includes(`-${start}`) || bytes !== data.length) throw new Error(`the tracker's ${what} has changed: app/swing/tracker-files.json should name it with ${start} and ${data.length} bytes. Check the body check's numbers before you change it.`);
  }
  // In pieces: Cloudflare serves no file over 25 MiB, and a dropped connection then loses one piece, not the lot.
  // app/swing/files.ts cuts them the same way.
  const each = Math.ceil(model.length / FILES.model.pieces);
  return [[FILES.loader.file, loader], [FILES.wasm.file, wasm], ...Array.from({ length: FILES.model.pieces }, (_, i) => [`${FILES.model.file}.${i}.bin`, model.subarray(i * each, (i + 1) * each)])];
}
async function poseModel() {
  const kept = path.join(ROOT, "node_modules/.cache/ghost-swing", `${MODEL.sha256.slice(0, 12)}.bin`);
  const have = await readFile(kept).catch(() => null);
  if (have && fingerprint(have) === MODEL.sha256) return have;
  const res = await fetch(MODEL.url);
  if (!res.ok) throw new Error(`the body tracker's model didn't download (${res.status})`);
  const data = Buffer.from(await res.arrayBuffer());
  if (fingerprint(data) !== MODEL.sha256) throw new Error("the downloaded body tracker model isn't the one the body check was checked with");
  await mkdir(path.dirname(kept), { recursive: true });
  await writeFile(kept, data);
  return data;
}
const PICTURES = ["coach/reply-example.jpg", "coach/example-swing.jpg"]; // as sample.ts names them, from the page
const font = (file) => path.join(ROOT, "public/ghost/fonts", file);

/** The page's script, and beside it the parts only some people need, such as the video counter, each fetched when it's
 *  first opened. In a single file there is nowhere to fetch them from, so they all go in it. */
async function scripts(tag) {
  const made = await build({
    stdin: {
      contents: 'import { createRoot } from "react-dom/client"; import { CoachApp } from "@/app/coach/coach-app"; createRoot(document.getElementById("page")).render(<CoachApp />);',
      resolveDir: ROOT,
      loader: "tsx",
    },
    bundle: true, minify: true, write: false, ...(single ? { format: "iife" } : { format: "esm", splitting: true }), outdir: SITE, entryNames: `coach-${tag}`, chunkNames: "part-[hash]", target: ["es2020", "safari15"], jsx: "automatic",
    define: { "process.env.NODE_ENV": '"production"' }, legalComments: "none", logLevel: "warning",
    metafile: true,
  });
  const next = Object.keys(made.metafile.inputs).filter((f) => f.includes("node_modules/next/"));
  if (next.length) throw new Error(`the coach page pulls in Next.js (${next[0]}), so it can't stand alone`);
  const all = made.outputFiles.map((f) => ({ name: path.basename(f.path), text: f.text }));
  return { main: all.find((f) => f.name === `coach-${tag}.js`).text, all };
}

/** The site's own stylesheet, with only the utility classes these files use. */
async function styles() {
  const css = await read("app/coach/coach.css");
  const scanner = new Scanner({
    sources: [["app/coach", "**/*.{ts,tsx}"], ["app/film", "*.tsx"], ["app/swing", "*.tsx"], ["app/filming", "*.tsx"], ["app/ghost/target", "{court-view,on-court,tally-view}.tsx"], ["components/ghost", "{blocks,controls}.tsx"], ["components/ghost", "mono.ts"]].map(([dir, pattern]) => ({ base: path.join(ROOT, dir), pattern, negated: false })),
  });
  const tailwind = await compile(css, { base: path.join(ROOT, "app"), onDependency: () => {} });
  const faces = await Promise.all(FONTS.map(async ([family, file, weight, style]) => {
    const src = single ? `data:font/woff2;base64,${(await readFile(font(file))).toString("base64")}` : `fonts/${file}`;
    return `@font-face{font-family:"${family}";src:url("${src}") format("woff2");font-weight:${weight};font-style:${style};font-display:swap}`;
  }));
  const vars = ':root{--ghost-body:"ghost-body";--ghost-mono:"ghost-mono";--ghost-serif:"ghost-serif"}html,body{background:#000}noscript{display:block;padding:24px;color:#edeff5}';
  const made = await transform(`${faces.join("")}${vars}${tailwind.build(scanner.scan())}`, { loader: "css", minify: true, target: ["safari15", "chrome111"], logLevel: "error" });
  return made.code;
}

const escape = (s) => s.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/"/g, "&quot;");
function page({ head, tail }) {
  const url = process.env.COACH_SITE_URL?.replace(/\/*$/, "/");
  const meta = [["og:title", TITLE], ["og:description", ABOUT], ["og:site_name", BRAND], ["og:type", "website"], ...(url ? [["og:url", url], ["og:image", `${url}preview.png`]] : [])];
  // 'wasm-unsafe-eval' runs the body tracker; connect-src lets the page fetch its own files and nothing else.
  const policy = "default-src 'none'; script-src 'self' 'wasm-unsafe-eval'; style-src 'self'; font-src 'self'; img-src 'self' blob: data:; media-src blob:; connect-src 'self' blob:; base-uri 'none'; form-action 'none'";
  return `<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">${single ? "" : `\n<meta http-equiv="Content-Security-Policy" content="${policy}">`}
<meta name="viewport" content="width=device-width, initial-scale=1${single ? "" : ", viewport-fit=cover"}">
<meta name="referrer" content="no-referrer">
<meta name="theme-color" content="#000000">
<title>${escape(TITLE)}</title>${single ? `\n<meta name="claude:search" content="${escape(SEARCH)}">` : ""}
<meta name="description" content="${escape(ABOUT)}">
${meta.map(([k, v]) => `<meta property="${k}" content="${escape(v)}">`).join("\n")}
${url ? '<meta name="twitter:card" content="summary_large_image">\n' : ""}${head}
</head>
<body>
${single ? `<p style="margin:0;padding:12px 20px;border-bottom:1px solid #2a2e38;color:#8a92a3;font:400 13px/1.5 ghost-body,sans-serif">${escape(PREVIEW)}</p>\n` : ""}<div id="page"></div>
<noscript><p>${BRAND} needs JavaScript to count your balls.</p></noscript>
${tail}
</body>
</html>
`;
}

// A new name for each build of the script and styles, so a phone never mixes an old one with a new page.
const tag = Date.now().toString(36);
const [js, css] = await Promise.all([scripts(tag), styles()]);
await mkdir(OUT, { recursive: true });
if (single) {
  const file = path.join(OUT, "coach.html");
  let whole = js.main;
  for (const p of PICTURES) whole = whole.replaceAll(p, `data:image/jpeg;base64,${(await readFile(path.join(ROOT, "public", p))).toString("base64")}`);
  await writeFile(file, page({ head: `<style>${css}</style>`, tail: `<script>${whole.replace(/<\/(script)/gi, "<\\/$1").replace(/<!--/g, "<\\!--")}</script>` }));
  console.log(`wrote ${path.relative(ROOT, file)} (${Math.round((whole.length + css.length) / 1024)} KB)`);
} else {
  const tracker = await trackerFiles();
  await rm(SITE, { recursive: true, force: true });
  await mkdir(path.join(SITE, "fonts"), { recursive: true });
  await mkdir(path.join(SITE, "tracker"), { recursive: true });
  await Promise.all([
    ...js.all.map((f) => writeFile(path.join(SITE, f.name), f.text)),
    writeFile(path.join(SITE, `coach-${tag}.css`), css),
    writeFile(path.join(SITE, "index.html"), page({ head: `<link rel="icon" href="favicon.ico">\n<link rel="apple-touch-icon" href="touch-icon.png">\n<link rel="preload" href="fonts/sora-latin.woff2" as="font" type="font/woff2" crossorigin>\n<link rel="stylesheet" href="coach-${tag}.css">`, tail: `<script type="module" src="coach-${tag}.js"></script>` })),
    ...["favicon.ico", "touch-icon.png"].map((f) => cp(path.join(ROOT, "public/coach", f), path.join(SITE, f))),
    ...tracker.map(([name, data]) => writeFile(path.join(SITE, name), data)),
    cp(path.join(TRACKER, "LICENSE"), path.join(SITE, "tracker/LICENSE.txt")),
    cp(path.join(TRACKER, "NOTICE"), path.join(SITE, "tracker/NOTICE.txt")),
    ...PICTURES.map((p) => cp(path.join(ROOT, "public", p), path.join(SITE, p))),
    cp(path.join(ROOT, "public/coach/preview.png"), path.join(SITE, "preview.png")).catch(() => {}),
    ...(await readdir(path.join(ROOT, "public/ghost/fonts"))).filter((f) => f.endsWith(".txt") || FONTS.some(([, file]) => file === f)).map((f) => cp(font(f), path.join(SITE, "fonts", f))),
  ]);
  console.log(`wrote ${path.relative(ROOT, SITE)}/ (script ${Math.round(js.main.length / 1024)} KB, ${Math.round(js.all.reduce((n, f) => n + f.text.length, 0) / 1024)} KB with every part, styles ${Math.round(css.length / 1024)} KB)`);
}
