// Builds the public site for its own web address, and the page left behind at the old one. Customers see the name Regroove;
// Ghost is the project.
//
//   node site/build.mjs          # out/coach/: the front, coach, player and team pages, /privacy/, the terms once there is a seller, and /move/
//   node site/build.mjs --old    # out/old/: sends every old link on to the new address, and brings saved players along
//
// The two addresses are in site/address.json. The seller's details come from build settings (SELLER_NAME,
// SELLER_ADDRESS, SELLER_EMAIL and, once there is one, SELLER_ICO), never from the repository. SELLER_EMAIL can come first, and then SELLER_NAME.

import { spawnSync } from "node:child_process";
import { createHash } from "node:crypto";
import { cp, mkdir, readFile, readdir, rm, writeFile } from "node:fs/promises";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { build } from "esbuild";
import { headersFor } from "./headers.mjs";
import { offline } from "./offline/make.mjs";
import { contactFrom, footer, legalPages, sellerFrom, shell } from "./pages.mjs";

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const address = JSON.parse(await readFile(path.join(ROOT, "site/address.json"), "utf8"));
const asUrl = (v, name) => {
  const url = new URL(v);
  if (url.protocol !== "https:" && url.hostname !== "localhost" && url.hostname !== "127.0.0.1") throw new Error(`${name} must start with https://`);
  return url.href.replace(/\/*$/, "/");
};
const OLD = asUrl(process.env.OLD_SITE_URL || address.old, "the old address");
const given = process.env.COACH_SITE_URL || address.new;
const NEW = given ? asUrl(given, "the new address") : "";

const styles = await readFile(path.join(ROOT, "site/site.css"), "utf8");
const name = (what, text, ext) => `${what}-${createHash("sha256").update(text).digest("hex").slice(0, 8)}.${ext}`;
const css = name("site", styles, "css");

async function script(file, define) {
  const made = await build({
    entryPoints: [path.join(ROOT, "site/move", file)], bundle: true, minify: true, write: false, format: "iife", target: ["es2020", "safari15"],
    define: Object.fromEntries(Object.entries(define).map(([k, v]) => [k, JSON.stringify(v)])), legalComments: "none", logLevel: "warning",
  });
  const text = made.outputFiles[0].text;
  if (text.includes("process.env")) throw new Error(`site/move/${file} asks for a build setting it isn't given, and would stop in a browser`);
  return text;
}
const mover = (title, up, js) => shell({ title, up, css, script: js, index: false, body: '<span class="mark">REGROOVE</span>\n<main class="move" id="page" aria-live="polite"><noscript><p>Ghost is now Regroove. Turn on JavaScript to bring what you saved.</p></noscript></main>' });

async function newSite() {
  const site = path.join(ROOT, "out/coach");
  const seller = sellerFrom(process.env);
  const server = await readFile(path.join(ROOT, "wrangler.jsonc"), "utf8");
  if (address.new && !server.includes(`"${new URL(address.new).host}"`)) throw new Error("wrangler.jsonc doesn't have the new address in its routes");
  const contact = contactFrom(process.env);
  const keep = address.saving === true ? "on" : "off";
  if (keep === "on" && !server.includes('"durable_objects"')) throw new Error("site/address.json lets coaches save their players, and wrangler.jsonc has nowhere to save them");
  const post = address.posting === true ? "on" : "off";
  if (post === "on" && !(keep === "on" && server.includes('"KEEP_POSTS"'))) throw new Error("site/address.json lets players' counts go to their coach by themselves, which needs coaches to be able to save their players, and KEEP_POSTS in wrangler.jsonc");
  if (keep === "on" && !(contact.name && contact.email)) throw new Error("coaches can save their players here, so the privacy page has to say who to ask: set SELLER_EMAIL and SELLER_NAME");
  const coach = spawnSync(process.execPath, [path.join(ROOT, "scripts/build-coach-site.mjs")], { stdio: "inherit", env: { ...process.env, COACH_SITE_URL: NEW, COACH_KEEP: keep, COACH_POST: post } });
  if (coach.status !== 0) throw new Error("the coach page didn't build");
  await writeFile(path.join(site, css), styles);

  const js = await script("receive.ts", { OLD_SITE: OLD, "process.env.COACH_KEEP": keep, "process.env.COACH_POST": post });
  const file = name("receive", js, "js");
  await mkdir(path.join(site, "move"));
  await writeFile(path.join(site, "move", file), js);
  await writeFile(path.join(site, "move/index.html"), mover("Bringing your players | Regroove", "../", file));
  await writeFile(path.join(site, "404.html"), shell({ title: "Nothing here | Regroove", up: "/", css, index: false, body: '<a class="mark" href="/#/about" aria-label="Regroove, front page">REGROOVE</a>\n<main class="move"><h1>Nothing here.</h1>\n<p>The end of the address may have been cut off. If someone sent you a link, ask them to send it again.</p>\n<div class="actions"><a class="button" href="/#/about">Go to the front page</a></div></main>' }));

  for (const { at, page } of await legalPages(new URL("./legal/", import.meta.url), seller, css, { contact, keep: keep === "on", post: post === "on" })) {
    await mkdir(path.join(site, at));
    await writeFile(path.join(site, at, "index.html"), page);
  }
  // The pages themselves aren't edited: their own build writes them, and this fills the place it leaves under each one.
  const filled = [];
  for (const file of await readdir(site, { recursive: true })) {
    if (path.basename(file) !== "index.html") continue;
    const was = await readFile(path.join(site, file), "utf8");
    if (!was.includes("<!--foot-->")) continue;
    await writeFile(path.join(site, file), was.replace("</head>", `<link rel="stylesheet" href="${css}">\n</head>`).replace("<!--foot-->", footer(seller, keep === "on")));
    filled.push(file);
  }
  if (!filled.includes("index.html") || filled.length < 2) throw new Error("scripts/build-coach-site.mjs changed, so the links under each page have nowhere to go");

  // After every page is finished, because it takes the fingerprint of each file (site/offline/README.md). "on": false in
  // switch.json is the way to take the kept copies back off every phone.
  await offline(site, JSON.parse(await readFile(path.join(ROOT, "site/offline/switch.json"), "utf8")));

  const files = (await readdir(site, { recursive: true })).map((f) => f.split(path.sep).join("/"));
  const pages = await Promise.all(files.filter((f) => f.endsWith("index.html")).sort().map(async (f) => ({ at: `/${f.replace(/index\.html$/, "")}`, page: await readFile(path.join(site, f), "utf8") })));
  await writeFile(path.join(site, "_headers"), headersFor(pages, files));
  console.log(seller ? "wrote out/coach/ with terms and a privacy notice" : "wrote out/coach/ with what stays on your phone, and no terms: SELLER_NAME, SELLER_ADDRESS and SELLER_EMAIL aren't all set");
}

async function oldSite() {
  if (!NEW) throw new Error("site/address.json has no new address yet, so there is nowhere to send anyone");
  const site = path.join(ROOT, "out/old");
  await rm(site, { recursive: true, force: true });
  await mkdir(path.join(site, "fonts"), { recursive: true });
  const js = await script("send.ts", { NEW_SITE: NEW, "process.env.COACH_KEEP": "off", "process.env.COACH_POST": "off" });
  const file = name("send", js, "js");
  await Promise.all([
    writeFile(path.join(site, css), styles),
    writeFile(path.join(site, file), js),
    writeFile(path.join(site, "index.html"), mover("Ghost is now Regroove", "", file)),
    cp(path.join(ROOT, "public/coach/favicon.ico"), path.join(site, "favicon.ico")),
    ...["sora-latin.woff2", "sora-OFL.txt"].map((f) => cp(path.join(ROOT, "public/ghost/fonts", f), path.join(site, "fonts", f))),
  ]);
  console.log(`wrote out/old/, which sends everyone on to ${NEW}`);
}

await (process.argv.includes("--old") ? oldSite() : newSite());
