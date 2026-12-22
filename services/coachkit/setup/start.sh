#!/usr/bin/env bash
# What the box runs at power-up: a new session folder each time. Owner: aryan.
set -euo pipefail
cd /opt/ghost-kit
exec /usr/bin/python3 -m coachkit run \
  --session "/var/lib/ghost-kit/sessions/$(date +%Y%m%d-%H%M%S)-$RANDOM" \
  --port "${GHOST_KIT_PORT:-/dev/ttyACM0}" --mic "${GHOST_KIT_MIC:-plughw:1,0}" \
  --power-pin "${GHOST_KIT_POWER_PIN:-17}" --ball "${GHOST_KIT_BALL:-tennis}" --behind "${GHOST_KIT_BEHIND:-2.5}"
