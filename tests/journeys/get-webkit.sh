#!/usr/bin/env bash
# Safari's engine for a Linux machine that can't reach Playwright's own downloads, such as a Claude cloud machine. It
# comes out of Microsoft's published Playwright picture, so it's the same build. About a minute, once a machine.
#
#   bash tests/journeys/get-webkit.sh
#
# On a Mac, or anywhere else with an open network, use: npx playwright install webkit
set -euo pipefail

WANT=1.65.0 # the Playwright version this came with. A newer one needs its own: see README.md, "A new Playwright"
LAYER=349f5ffaff07884d162fc813c5bef0b47bc722b7cdcae8661bb947d2aee48acd
HOME_FOR_IT="${WEBKIT_DIR:-$HOME/.cache/regroove-webkit}"

cd "$(dirname "$0")/../.."
have=$(node -p "require('playwright/package.json').version")
[ "$have" = "$WANT" ] || { echo "Playwright is $have here and this fetches the browser for $WANT. README.md says what to change."; exit 1; }

if [ ! -x "$HOME_FOR_IT/pw_run.sh" ]; then
  new=$(mktemp -d)
  trap 'rm -rf "$new"' EXIT
  curl -fsSL --retry 3 -o "$new/layer.tgz" "https://mcr.microsoft.com/v2/playwright/blobs/sha256:$LAYER"
  echo "$LAYER  $new/layer.tgz" | sha256sum -c --quiet
  mkdir "$new/out"
  tar xzf "$new/layer.tgz" -C "$new/out" --strip-components=2 --wildcards 'ms-playwright/webkit-*'
  mkdir -p "$(dirname "$HOME_FOR_IT")"
  mv "$new/out" "$HOME_FOR_IT"
fi

# The system libraries it needs. The list of packages is refreshed first, or half of them aren't found.
if [ "$(id -u)" = 0 ]; then apt-get update -qq; else sudo apt-get update -qq; fi
npx playwright install-deps webkit >/dev/null
command -v ffmpeg >/dev/null || { if [ "$(id -u)" = 0 ]; then apt-get install -y -qq ffmpeg; else sudo apt-get install -y -qq ffmpeg; fi; }
echo "Safari's engine is in $HOME_FOR_IT"
