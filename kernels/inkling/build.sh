#!/usr/bin/env bash
# Rebuild the two gfx906 code objects for Go.
set -euo pipefail
cd "$(dirname "$0")"
out=$(mktemp -d)
trap 'rm -rf "$out"' EXIT
build() {
  local name=$1
  shift
  hipcc -O3 --offload-arch=gfx906 -shared -fPIC engine.hip "$@" -o "$out/$name.so"
  ./extract-device.sh "$out/$name.so" "$out/$name.co"
}
build libinkling
build libinkling_prefill -DINKLING_COMPACT_PREFILL=1
cp "$out"/*.co .
