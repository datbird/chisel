#!/usr/bin/env bash
# Run every Blender suite on every local Blender at once. Usage: scripts/test.sh [suite...]
# Blenders live in $BLENDER_DIR/<version>/blender (default ~/.cache/blender-test).
set -uo pipefail
cd "$(dirname "$0")/.."
dir="${BLENDER_DIR:-$HOME/.cache/blender-test}"
logs="$(mktemp -d)"
suites=("$@")
[[ ${#suites[@]} -gt 0 ]] || suites=(phase1 phase2_3 phase4 v2 edits place scan parts details bake)
pids=(); names=()
for bin in "$dir"/*/blender; do
  v="$(basename "$(dirname "$bin")")"
  for s in "${suites[@]}"; do
    OMP_NUM_THREADS=2 timeout 600 nice "$bin" --background --factory-startup --threads 2 \
      --python-exit-code 1 --python "tests/test_${s}_blender.py" >"$logs/$v-$s.log" 2>&1 &
    pids+=($!); names+=("$v-$s")
  done
done
fail=0
for i in "${!pids[@]}"; do
  if wait "${pids[$i]}"; then echo "ok    ${names[$i]}"
  else fail=1; echo "FAIL  ${names[$i]}"; grep -v '^$' "$logs/${names[$i]}.log" | grep -v "^Fra:\|^Time:" | tail -n 60; fi
done
exit $fail
