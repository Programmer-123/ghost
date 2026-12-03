#!/usr/bin/env bash
# Fresh-clone replay check (Prompt 13, A3): does a new clone run the saved demo with nothing else?
#
# From the repo root (Mac / Linux; needs git, Node.js 22 or newer and curl):
#   bash scripts/fresh_clone_check.sh                  # the commit HEAD points at
#   bash scripts/fresh_clone_check.sh origin/main      # any ref or commit (run `git fetch` first for GitHub's main)
#   bash scripts/fresh_clone_check.sh --keep HEAD      # leave the temporary folder for a look
#   bash scripts/fresh_clone_check.sh --no-browser     # skip the browser step
#
# What it does, in a new temporary folder that it always deletes at the end, even on failure or Ctrl-C:
#  1. git clone of this repo, checked out at the ref. A clone carries only committed files, so there is no
#     .env.local and no data/raw; the check fails if either turns up.
#  2. npm ci, then npm run build, then npm run start on a free port. No API keys reach the build or the server,
#     and GHOST_API_URL points at a closed port, so no Python service answers even if one runs on 8000.
#  3. Fetches /, /demo and /ghost (each must answer 200, and /ghost's HTML must carry the page's PREDICTED wording
#     and its "Loading swings" placeholder, which the saved demo replaces), the saved samples (public/swings/
#     catalogue.json and every file it names: each must answer 200 with valid JSON), the recorded agent runs'
#     index files (200 or 404; the panels treat 404 as "none recorded"), and the API routes the replay calls
#     (app/ghost/sources.ts, agent-panel.tsx, watch-both-panel.tsx). With no service, the proxy
#     (app/api/[...path]/route.ts) must answer each one with its designed offline answer: 502 and a JSON
#     {"error": ...}, which tells the page to fall back to the saved samples. A 500, an HTML error page, any
#     other status or no answer within 15 s fails.
#  4. With Playwright and a browser available (npm ci installs Playwright; `npx playwright install chromium`
#     adds a browser), opens /ghost the way a judge does: "Start with the demo swing" must open the saved demo
#     swing as a Sample at "The coach's call", then "Show the ghost" and "Show the court" must reach the
#     PREDICTED ball paths, with no uncaught page error. Without a browser this step says SKIP.
# Prints a PASS / FAIL list like scripts/check.sh. Exit 0 when nothing failed, 1 when something did, 2 on bad
# arguments. It changes nothing in this repo.
set -u

root="$(cd "$(dirname "$0")/.." && pwd)"
ref=HEAD
keep=0
browser=1
while [ $# -gt 0 ]; do
  case "$1" in
    --keep) keep=1 ;;
    --no-browser) browser=0 ;;
    -h|--help) sed -n '2,28p' "$0"; exit 0 ;;
    -*) echo "Unknown option: $1"; exit 2 ;;
    *) ref="$1" ;;
  esac
  shift
done

for tool in git node npm curl; do
  command -v "$tool" >/dev/null 2>&1 || { echo "Needs $tool on the PATH."; exit 2; }
done
sha="$(git -C "$root" rev-parse --verify --quiet "$ref^{commit}")" || { echo "No such commit: $ref"; exit 2; }

work="$(mktemp -d "${TMPDIR:-/tmp}/ghost-fresh-clone.XXXXXX")"
app="$work/ghost"
logs="$work/logs"
mkdir -p "$logs"
server_pid=""
browser_tmp=""
results=()
fail=0

cleanup() {
  if [ -n "$server_pid" ]; then
    kill -TERM -- "-$server_pid" 2>/dev/null || kill -TERM "$server_pid" 2>/dev/null
    for _ in 1 2 3 4 5 6 7 8 9 10; do kill -0 "$server_pid" 2>/dev/null || break; sleep 0.5; done
    kill -KILL -- "-$server_pid" 2>/dev/null || kill -KILL "$server_pid" 2>/dev/null
    wait "$server_pid" 2>/dev/null
    server_pid=""
  fi
  [ -n "$browser_tmp" ] && rm -rf "$browser_tmp"
  if [ "$keep" = 1 ]; then echo "Kept the temporary folder: $work"; else rm -rf "$work"; fi
}
trap cleanup EXIT
trap 'echo; echo "Stopped."; exit 130' INT TERM

pass() { results+=("PASS  $1"); }
failed() { results+=("FAIL  $1${2:+: $2}"); fail=1; }
skip() { results+=("SKIP  $1${2:+: $2}"); }

summary() {
  echo
  echo "=== Summary: fresh clone of ${ref} (${sha:0:10}) ==="
  printf '%s\n' "${results[@]}"
  [ "$fail" = 0 ] && echo "The fresh clone runs the saved replay." || echo "Some checks failed: the first FAIL is the one to fix first."
}

free_port() {
  node -e 'const s=require("net").createServer();s.listen(0,"127.0.0.1",()=>{console.log(s.address().port);s.close()})'
}

# Every key that could reach the app is removed; GHOST_API_URL points at a port nothing listens on.
dead_port="$(free_port)"
port="$(free_port)"
clean_env=(env -u ANTHROPIC_API_KEY -u ELEVENLABS_API_KEY -u ELEVEN_LABS_API_KEY -u OPENAI_API_KEY
  -u GHOST_API_URL -u NODE_OPTIONS GHOST_API_URL="http://127.0.0.1:$dead_port" NEXT_TELEMETRY_DISABLED=1
  CI=1)

echo "=== Clone $ref (${sha:0:10}) into $work ==="
if git clone --quiet --no-checkout "$root" "$app" >"$logs/clone.log" 2>&1 \
  && { git -C "$app" checkout --quiet --detach "$sha" >>"$logs/clone.log" 2>&1 \
       || { git -C "$app" fetch --quiet "$root" "$sha" >>"$logs/clone.log" 2>&1 \
            && git -C "$app" checkout --quiet --detach "$sha" >>"$logs/clone.log" 2>&1; }; }; then
  pass "git clone at ${sha:0:10}"
else
  failed "git clone" "$(tail -3 "$logs/clone.log")"; summary; exit 1
fi
leaks=""
[ -e "$app/.env.local" ] && leaks="$leaks .env.local"
[ -e "$app/.env" ] && leaks="$leaks .env"
[ -e "$app/data/raw" ] && leaks="$leaks data/raw"
[ -e "$app/data/processed" ] && leaks="$leaks data/processed"
if [ -z "$leaks" ]; then pass "no .env.local, .env, data/raw or data/processed in the clone"
else failed "the clone carries committed private files" "$leaks"; fi

echo "=== npm ci ==="
if (cd "$app" && "${clean_env[@]}" npm ci --no-audit --no-fund --loglevel=error) >"$logs/npm-ci.log" 2>&1; then
  pass "npm ci"
else
  tail -20 "$logs/npm-ci.log"; failed "npm ci" "see the lines above"; summary; exit 1
fi

echo "=== npm run build ==="
if (cd "$app" && "${clean_env[@]}" npm run build) >"$logs/build.log" 2>&1; then
  pass "npm run build"
else
  tail -40 "$logs/build.log"; failed "npm run build" "see the lines above"; summary; exit 1
fi

echo "=== npm run start on port $port (no Python service; GHOST_API_URL -> closed port $dead_port) ==="
set -m  # the server gets its own process group, so cleanup stops npm and next together
(cd "$app" && exec "${clean_env[@]}" npm run start -- -p "$port" -H 127.0.0.1) >"$logs/start.log" 2>&1 &
server_pid=$!
set +m
base="http://127.0.0.1:$port"
up=0
for _ in $(seq 1 120); do
  if ! kill -0 "$server_pid" 2>/dev/null; then break; fi
  code="$(curl -s -o /dev/null -w '%{http_code}' --max-time 5 "$base/ghost" || true)"
  if [ "$code" = 200 ]; then up=1; break; fi
  sleep 0.5
done
if [ "$up" = 1 ]; then pass "npm run start answers on $base"
else tail -20 "$logs/start.log"; failed "npm run start" "no 200 from /ghost within 60 s"; summary; exit 1; fi

body="$work/body"
fetch() {  # fetch METHOD PATH -> sets $code; body in $body
  local method="$1" path="$2"
  if [ "$method" = POST ]; then
    code="$(curl -s -o "$body" -w '%{http_code}' --max-time 15 -X POST -H 'Content-Type: application/json' --data '{}' "$base$path" || true)"
  else
    code="$(curl -s -o "$body" -w '%{http_code}' --max-time 15 "$base$path" || true)"
  fi
  [ -n "$code" ] || code=000
}
is_json() { node -e 'JSON.parse(require("fs").readFileSync(process.argv[1], "utf8"))' "$1" 2>/dev/null; }
proxy_offline() {  # the proxy's designed answer with no service: 502 and {"error": "..."}
  node -e 'const b = JSON.parse(require("fs").readFileSync(process.argv[1], "utf8")); process.exit(typeof b.error === "string" ? 0 : 1)' "$1" 2>/dev/null
}

echo "=== Pages ==="
for path in / /demo /ghost; do
  fetch GET "$path"
  if [ "$code" = 200 ]; then pass "GET $path (200)"; else failed "GET $path" "answered $code"; fi
done
fetch GET /ghost
for marker in "PREDICTED" "Loading swings"; do
  if grep -q "$marker" "$body"; then pass "/ghost HTML carries \"$marker\""
  else failed "/ghost HTML carries \"$marker\"" "not found in the server-rendered page"; fi
done

echo "=== Saved samples (public/swings) ==="
fetch GET /swings/catalogue.json
default_id=""
if [ "$code" = 200 ] && is_json "$body"; then
  pass "GET /swings/catalogue.json (200, JSON)"
  cp "$body" "$work/catalogue.json"
  default_id="$(node -e 'const c = JSON.parse(require("fs").readFileSync(process.argv[1], "utf8")); console.log(c.defaultSwing || "")' "$work/catalogue.json")"
  files="$(node -e '
    const c = JSON.parse(require("fs").readFileSync(process.argv[1], "utf8"));
    const out = new Set();
    for (const s of c.swings || []) {
      for (const k of ["swing", "coach", "wristSeries"]) if (typeof s[k] === "string") out.add(s[k]);
      for (const f of Object.values(s.fixes || {})) if (f && typeof f.file === "string") out.add(f.file);
    }
    console.log([...out].join("\n"));' "$work/catalogue.json")"
  n=0; bad=""
  while IFS= read -r f; do
    [ -n "$f" ] || continue
    n=$((n + 1))
    fetch GET "/swings/$f"
    if [ "$code" != 200 ] || ! is_json "$body"; then bad="$bad $f($code)"; fi
  done <<< "$files"
  if [ -z "$bad" ] && [ "$n" -gt 0 ]; then pass "all $n sample files the catalogue names (200, JSON)"
  elif [ "$n" = 0 ]; then failed "sample files" "the catalogue names none"
  else failed "sample files" "$bad"; fi
  if [ -n "$default_id" ] && node -e 'const c = JSON.parse(require("fs").readFileSync(process.argv[1], "utf8")); process.exit((c.swings || []).some(s => s.id === c.defaultSwing) ? 0 : 1)' "$work/catalogue.json"; then
    pass "the catalogue's defaultSwing ($default_id) is one of its swings"
  else
    failed "defaultSwing" "\"$default_id\" is not one of the catalogue's swings"
  fi
else
  failed "GET /swings/catalogue.json" "answered $code or not JSON"
fi

echo "=== Recorded runs (public/agent-runs) ==="
for path in /agent-runs/index.json /agent-runs/watch-both/index.json; do
  fetch GET "$path"
  case "$code" in
    200) if is_json "$body"; then pass "GET $path (200, JSON)"; else failed "GET $path" "200 but not JSON"; fi ;;
    404) pass "GET $path (404: none recorded in git; the panel shows none)" ;;
    *) failed "GET $path" "answered $code" ;;
  esac
done

echo "=== API routes with no Python service ==="
id="${default_id:-7178110a0b06-swing-0027}"
routes=(
  "GET /api/swings"
  "GET /api/swings/$id"
  "POST /api/coach/$id"
  "GET /api/coach/$id/voice"
  "POST /api/compare/$id"
  "GET /api/reference/swing/$id"
  "GET /api/pro_shape/$id?group=all"
  "GET /api/agent/status"
  "GET /api/agent/hits"
)
for r in "${routes[@]}"; do
  method="${r%% *}"; path="${r#* }"
  fetch "$method" "$path"
  if [ "$code" = 502 ] && proxy_offline "$body"; then pass "$method $path (502 offline answer)"
  elif [ "$code" = 000 ]; then failed "$method $path" "no answer within 15 s"
  elif [ "$code" = 502 ]; then failed "$method $path" "502 but not the proxy's JSON"
  else failed "$method $path" "answered $code; expected the proxy's 502 offline answer"; fi
done

echo "=== Browser: the saved demo on /ghost ==="
if [ "$browser" = 0 ]; then
  skip "browser replay" "--no-browser"
else
  cat >"$app/.fresh-clone-replay.mjs" <<'EOF'
// Written and deleted by scripts/fresh_clone_check.sh: open /ghost with no service and walk the saved demo.
const base = process.argv[2];
let chromium;
try {
  ({ chromium } = await import("@playwright/test"));
} catch {
  console.log("SKIP Playwright isn't installed");
  process.exit(3);
}
let browser = null;
const tried = [];
for (const [name, opts] of [["chromium", {}], ["chrome", { channel: "chrome" }], ["msedge", { channel: "msedge" }]]) {
  try { browser = await chromium.launch({ headless: true, ...opts }); break; }
  catch (e) { tried.push(`${name}: ${String(e.message).split("\n")[0].slice(0, 100)}`); }
}
if (!browser) {
  console.log(`SKIP no browser for Playwright (run: npx playwright install chromium). Tried ${tried.join("; ")}`);
  process.exit(3);
}
const steps = [];
let ok = true;
const page = await browser.newPage({ viewport: { width: 1280, height: 900 } });
const errors = [];
page.on("pageerror", (e) => errors.push(e.message));
async function step(name, fn) {
  try { await fn(); steps.push(`PASS  ${name}`); } catch (e) { ok = false; steps.push(`FAIL  ${name}: ${String(e.message).split("\n")[0]}`); }
}
try {
  await step("/ghost opens", () => page.goto(`${base}/ghost`, { waitUntil: "domcontentloaded", timeout: 30000 }));
  const start = page.getByRole("button", { name: "Start with the demo swing" });
  await step("the swing list offers the saved demo swing", () => start.waitFor({ timeout: 30000 }));
  await step("\"Start with the demo swing\"", () => start.click({ timeout: 15000 }));
  await step("the demo swing opens as a Sample", () => page.getByText("Sample", { exact: true }).first().waitFor({ timeout: 15000 }));
  await step("at \"The coach's call\"", () => page.getByRole("heading", { name: "The coach's call" }).first().waitFor({ timeout: 15000 }));
  await step("\"Show the ghost\"", () => page.getByRole("button", { name: "Show the ghost", exact: true }).click({ timeout: 15000 }));
  await step("\"Show the court\"", () => page.getByRole("button", { name: "Show the court", exact: true }).click({ timeout: 15000 }));
  await step("the court says the ball paths are PREDICTED", () => page.getByText(/Ball paths are PREDICTED/).first().waitFor({ timeout: 15000 }));
  if (errors.length) { ok = false; steps.push(`FAIL  no uncaught page errors: ${errors[0]}`); } else steps.push("PASS  no uncaught page errors");
} finally {
  await browser.close();
}
console.log(steps.join("\n"));
process.exit(ok ? 0 : 1);
EOF
  # Chrome keeps a socket in TMPDIR, and a socket path over about 100 characters stops it starting, so a long
  # temporary folder gets a short one of its own for the browser (deleted at the end like the rest).
  browser_tmp="$work/b"
  if [ "${#browser_tmp}" -gt 50 ]; then browser_tmp="$(mktemp -d /tmp/ghost-browser.XXXXXX)"; else mkdir -p "$browser_tmp"; fi
  (cd "$app" && TMPDIR="$browser_tmp" node .fresh-clone-replay.mjs "$base") >"$logs/browser.log" 2>&1
  status=$?
  if [ "$status" = 3 ]; then
    skip "browser replay" "$(grep '^SKIP' "$logs/browser.log" | head -1 | sed 's/^SKIP //')"
  else
    while IFS= read -r line; do
      case "$line" in
        "PASS  "*) pass "browser: ${line#PASS  }" ;;
        "FAIL  "*) failed "browser: ${line#FAIL  }" ;;
      esac
    done < "$logs/browser.log"
    if [ "$status" != 0 ] && ! grep -q '^FAIL' "$logs/browser.log"; then
      failed "browser replay" "$(tail -3 "$logs/browser.log" | tr '\n' ' ')"
    fi
  fi
fi

summary
exit "$fail"
