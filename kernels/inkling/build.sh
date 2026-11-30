#!/usr/bin/env bash
# With no arguments, refresh the Go device objects and offline planner libraries.
set -euo pipefail
dir=$(cd "$(dirname "$0")" && pwd)
if [[ $# == 2 && $1 == --vllm-libs ]]; then
  libdir=$(realpath -m "$2")
elif [[ $# == 0 ]]; then
  libdir="$dir/../../tools/inkling/inkling"
else
  echo "usage: $0 [--vllm-libs OUTPUT_DIRECTORY]" >&2
  exit 2
fi
mkdir -p "$libdir"
cd "$dir/.."
source_file="$(basename "$dir")/engine.hip"
build() {
  local name=$1
  shift
  hipcc -O3 --offload-arch=gfx906 -shared -fPIC "$source_file" "$@" -o "$libdir/$name.so.new"
  mv "$libdir/$name.so.new" "$libdir/$name.so"
}
build libinkling
build libinkling_prefill -DINKLING_COMPACT_PREFILL=1
if [[ $# == 2 ]]; then
  build libinkling_coded -DINKLING_CODED_W13=1
  build libinkling_coded_prefill -DINKLING_CODED_W13=1 -DINKLING_COMPACT_PREFILL=1
else
  for name in libinkling libinkling_prefill; do
    "$dir/extract-device.sh" "$libdir/$name.so" "$dir/$name.co.new"
    mv "$dir/$name.co.new" "$dir/$name.co"
  done
fi
