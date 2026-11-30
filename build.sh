#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
if [[ $# -gt 1 || ( $# -eq 1 && $1 != inkling-2-mini ) ]]; then
  echo "usage: $0 [inkling-2-mini]" >&2
  exit 2
fi
mkdir -p dist
CGO_ENABLED=0 go build -trimpath -ldflags='-s -w' -o dist/inkling-2-mini ./cmd/inkling-2-mini
