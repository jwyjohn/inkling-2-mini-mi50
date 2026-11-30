#!/usr/bin/env bash
# Extract the gfx906 code object from a HIP host library.
set -euo pipefail
bundle=$(mktemp)
trap 'rm -f "$bundle"' EXIT
objcopy --dump-section ".hip_fatbin=$bundle" "$1" /dev/null
"${ROCM_PATH:-/opt/rocm}/lib/llvm/bin/clang-offload-bundler" --unbundle --type=o \
  --targets=hipv4-amdgcn-amd-amdhsa--gfx906 --input="$bundle" --output="$2"
