// The last step of the build: lists every file of the site with its fingerprint, tells each page which release it is, and
// writes the worker. It works from what is in the folder, so a new page or script is kept for no signal without anyone
// remembering to say so. Safe to run twice on the same folder.

import { createHash } from "node:crypto";
import { readFile, readdir, rm, writeFile } from "node:fs/promises";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { build } from "esbuild";

const HERE = path.dirname(fileURLToPath(import.meta.url));
/** Kept on the phone: what a page is made of. Not videos, licences, the pictures a chat shows for a link (preview*.png),
 *  anything about money, or the tracker, which is 45 MB and keeps itself once someone asks for it (app/swing). */
const PARTS = /\.(js|css|woff2|ico|png|jpg|webp|svg|webmanifest)$/;
const LEFT = /^(tracker|move|pay|order|api)\/|^preview[^/]*\.png$|^(sw|offline-\w+)\.js$/;
const MOST = 2 * 1024 * 1024; // for all of it: every phone downloads this on its first visit

const sha = (data) => createHash("sha256").update(data).digest("hex");
const TAGS = /\n<meta name="regroove-release"[^>]*>(\n<script type="module" src="offline-\w+\.js"><\/script>)?/;

async function script(file, define = {}) {
  const made = await build({ entryPoints: [path.join(HERE, file)], bundle: true, minify: true, write: false, format: "iife", target: ["es2020", "safari15"], define, legalComments: "none", logLevel: "warning" });
  return made.outputFiles[0].text;
}

export async function offline(site, { on, say = console.log }) {
  const all = (await readdir(site, { recursive: true, withFileTypes: true })).filter((f) => f.isFile()).map((f) => path.relative(site, path.join(f.parentPath, f.name)).split(path.sep).join("/")).sort();
  await Promise.all(all.filter((f) => /^offline-\w+\.js$/.test(f)).map((f) => rm(path.join(site, f))));

  const js = await script("page.ts", { SWITCHED_ON: JSON.stringify(on) });
  const starter = `offline-${sha(js).slice(0, 8)}.js`;
  await writeFile(path.join(site, starter), js);
  await writeFile(path.join(site, "sw.js"), await script(on ? "worker.ts" : "off.ts"));

  const files = {}, pages = {};
  let size = 0;
  for (const f of [...all.filter((f) => PARTS.test(f) && !LEFT.test(f)), starter]) {
    const data = await readFile(path.join(site, f));
    files[f] = sha(data);
    size += data.length;
  }
  for (const f of all.filter((f) => path.basename(f) === "index.html" && !LEFT.test(f))) pages[f.slice(0, -"index.html".length)] = (await readFile(path.join(site, f), "utf8")).replace(TAGS, "");
  if (!pages[""]) throw new Error("there is no front page to keep");
  if (size > MOST) throw new Error(`every phone would download ${(size / 1048576).toFixed(1)} MB on its first visit, over the ${MOST / 1048576} MB in site/offline/make.mjs`);

  const id = sha(JSON.stringify([Object.entries(files), Object.entries(pages)])).slice(0, 16);
  for (const [at, html] of Object.entries(pages)) {
    // The terms and the privacy notice load no scripts of the page's own, so they only say which release they are.
    const app = /<script type="module"/.test(html);
    if (app && at && !html.includes('<base href="../">')) throw new Error(`/${at} needs <base href="../">, or its scripts are looked for in the wrong folder`);
    const tags = `\n<meta name="regroove-release" content="${id}">${app ? `\n<script type="module" src="${starter}"></script>` : ""}`;
    const now = html.replace("\n</head>", () => `${tags}\n</head>`);
    if (now === html) throw new Error(`/${at} has no </head> on its own line`);
    await writeFile(path.join(site, at, "index.html"), now);
  }
  await writeFile(path.join(site, "release.json"), JSON.stringify(on ? { on, id, files, pages: Object.keys(pages) } : { on }));
  say(on ? `release ${id}: ${Object.keys(pages).length} pages and ${Object.keys(files).length} files (${Math.round(size / 1024)} KB) open with no signal` : "OFF: this release removes the kept copies from every phone that opens it");
  return id;
}
