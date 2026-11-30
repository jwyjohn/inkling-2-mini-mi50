#!/usr/bin/env bash
# Run in a gfx906-capable HIP development environment. The .so files also
# supply the offline planner's occupancy and schedule qualification functions.
set -euo pipefail
cd "$(dirname "$0")"
libdir=../../tools/inkling/inkling
for name in libinkling libinkling_prefill; do
  flags=()
  if [[ $name == libinkling_prefill ]]; then flags=(-DINKLING_COMPACT_PREFILL=1); fi
  hipcc -O3 --offload-arch=gfx906 -shared -fPIC engine.hip "${flags[@]}" -o "$libdir/$name.so"
  uri=$(roc-obj-ls "$libdir/$name.so" | awk '/hipv4.*gfx906/ {print $NF}')
  [[ -n $uri ]]
  roc-obj-extract -o - "$uri" > "$name.co.new"
  mv "$name.co.new" "$name.co"
done
