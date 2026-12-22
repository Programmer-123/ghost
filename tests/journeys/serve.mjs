// The built site on this machine, answered the way Cloudflare answers it: the same headers, so the page's own rules
// about what it may load are in force, the same missing page, and /plan going on to /plan/.

import { readFile, stat } from "node:fs/promises";
import { createServer } from "node:http";
import path from "node:path";

const TYPES = { ".html": "text/html; charset=utf-8", ".js": "text/javascript", ".css": "text/css", ".json": "application/json", ".woff2": "font/woff2", ".ico": "image/x-icon", ".jpg": "image/jpeg", ".png": "image/png", ".wasm": "application/wasm", ".txt": "text/plain", ".xml": "application/xml", ".webmanifest": "application/manifest+json" };

/** The _headers file: a path on its own line, then its headers indented. A * stands for anything. */
export function headerRules(text) {
  const rules = [];
  for (const line of text.split("\n")) {
    if (!line.trim() || line.startsWith("#")) continue;
    if (!/^\s/.test(line)) rules.push({ at: new RegExp(`^${line.trim().split("*").map((s) => s.replace(/[.+?^${}()|[\]\\]/g, "\\$&")).join(".*")}$`), set: [] });
    else rules.at(-1).set.push([line.slice(0, line.indexOf(":")).trim(), line.slice(line.indexOf(":") + 1).trim()]);
  }
  return (at) => Object.fromEntries(rules.filter((r) => r.at.test(at)).flatMap((r) => r.set));
}

/** Serves `dir` on a free port. Returns its address and a way to stop. */
export async function serve(dir) {
  const headers = headerRules(await readFile(path.join(dir, "_headers"), "utf8").catch(() => ""));
  const missing = await readFile(path.join(dir, "404.html")).catch(() => "not found");
  const server = createServer(async (req, res) => {
    const at = decodeURIComponent(new URL(req.url, "http://x").pathname);
    const file = path.join(dir, path.normalize(at));
    const found = await stat(file).catch(() => null);
    if (found?.isDirectory() && !at.endsWith("/")) return res.writeHead(307, { location: `${at}/` }).end();
    const body = path.basename(file) === "_headers" ? null : await readFile(found?.isDirectory() ? path.join(file, "index.html") : file).catch(() => null);
    const type = found?.isDirectory() ? TYPES[".html"] : TYPES[path.extname(file)] ?? "application/octet-stream";
    res.writeHead(body ? 200 : 404, { ...headers(at), "content-type": body ? type : TYPES[".html"] }).end(body ?? missing);
  });
  await new Promise((up) => server.listen(0, "127.0.0.1", up));
  return { url: `http://localhost:${server.address().port}/`, stop: () => server.close() };
}
