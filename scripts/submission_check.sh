#!/usr/bin/env bash
# The submission checks (Prompt 13, B4), one command (Mac / Linux). Run from the repo root:
#   bash scripts/submission_check.sh                   # everything except the fresh clone
#   bash scripts/submission_check.sh --fresh-clone     # also the fresh-clone replay of HEAD (npm ci + build in a temp folder)
#   bash scripts/submission_check.sh --fresh-clone --ref origin/main
#   bash scripts/submission_check.sh --quick           # skip the production build here
#   bash scripts/submission_check.sh --no-web          # skip npm ci, lint and build (a machine with no node_modules)
#   bash scripts/submission_check.sh --history-repo /tmp/ghost-mirror.git   # scan that clone's history instead
# Stop `npm run dev` first: the build and the dev server share the .next folder.
#
# Steps: web lint, web build, the Python tests, README.md against what scripts/readme.py writes from its
# template and results.json, the results table in any docs/showcase/submission/ file that has the table
# markers against results.json, the number checker (every number in README.md and docs/showcase/submission/
# traced to results.json), the history scan (never-commit files and secrets in every commit) and, with
# --fresh-clone, the fresh-clone replay.
# Each script says why it failed above the summary. scripts/check.sh is the everyday check; this one adds the
# submission's.
set -u
cd "$(dirname "$0")/.."

quick=0
web=1
fresh=0
ref=HEAD
history_repo=""
while [ $# -gt 0 ]; do
  case "$1" in
    --quick) quick=1 ;;
    --no-web) web=0 ;;
    --fresh-clone) fresh=1 ;;
    --ref) shift; ref="${1:?--ref needs a ref}" ;;
    --history-repo) shift; history_repo="${1:?--history-repo needs a path}" ;;
    -h|--help) sed -n '2,17p' "$0"; exit 0 ;;
    *) echo "Unknown option: $1"; exit 2 ;;
  esac
  shift
done
results=()
skipped=()
fail=0

step() {
  local name="$1"; shift
  echo
  echo "=== $name ==="
  if "$@"; then results+=("PASS  $name"); else results+=("FAIL  $name"); fail=1; fi
}

# Pick Python: an activated environment first, then services/.venv, then python3 (as scripts/check.sh does).
if [ -n "${VIRTUAL_ENV:-}" ]; then PY=python
elif [ -x services/.venv/bin/python ]; then PY="$PWD/services/.venv/bin/python"
else PY=python3; fi

# scripts/readme.py writes the whole of README.md, claims table included, and it is checked against that below.
# A submission text gets scripts/results_table.py's table when it carries the markers.
table_files=()
if [ -d docs/showcase/submission ]; then
  while IFS= read -r f; do table_files+=("$f"); done < <(grep -rl -- '<!-- results-table:start -->' docs/showcase/submission 2>/dev/null | sort)
fi
history_args=()
[ -n "$history_repo" ] && history_args=(--repo "$history_repo")

if [ "$web" = 1 ]; then
  [ -d node_modules ] || step "npm ci (first run)" npm ci
  step "Web lint" npm run lint
  if [ "$quick" = 0 ]; then step "Web build + TypeScript" npm run build; else skipped+=("SKIP  Web build + TypeScript (--quick)"); fi
else
  skipped+=("SKIP  Web lint and build (--no-web; GitHub CI runs them on every pull request)")
fi
step "Python tests" bash -c "cd services && '$PY' -m pytest -q"
step "README.md is what scripts/readme.py writes" "$PY" scripts/readme.py --check
if [ -n "${table_files[*]-}" ]; then step "Results table matches results.json" "$PY" scripts/results_table.py --check "${table_files[@]}"
else skipped+=("SKIP  Results table (no file in docs/showcase/submission/ has the table markers)"); fi
step "Every number traced to results.json" "$PY" scripts/check_numbers.py
step "History scan: no media, data, weights or secrets" "$PY" scripts/history_scan.py ${history_args[@]+"${history_args[@]}"}
if [ "$fresh" = 1 ]; then step "Fresh clone runs the replay ($ref)" bash scripts/fresh_clone_check.sh "$ref"
else skipped+=("SKIP  Fresh clone runs the replay (add --fresh-clone)"); fi

echo
echo "=== Summary ==="
printf '%s\n' "${results[@]}" ${skipped[@]+"${skipped[@]}"}
[ "$fail" = 0 ] && echo "All submission checks that ran passed." || echo "Some checks failed: scroll up to the first FAIL."
exit "$fail"
