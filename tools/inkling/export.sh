#!/usr/bin/env bash
# One-time conversion. The service reads only the resulting directory.
set -euo pipefail
if [[ $# != 3 ]]; then
  echo "usage: $0 <official target snapshot or channel-output W8A8 directory> <DFlash2 snapshot> <new output directory>" >&2
  exit 2
fi
target=$(realpath "$1")
draft=$(realpath "$2")
out=$(realpath -m "$3")
mkdir -p "$(dirname "$out")"
repo=$(cd "$(dirname "$0")/../.." && pwd)
docker run --rm --device /dev/kfd --device /dev/dri --ipc host \
  --user "$(id -u):$(id -g)" --group-add "$(stat -c %g /dev/kfd)" \
  -v "$repo/tools/inkling:/planner:ro" -v "$target:/target:ro" -v "$draft:/draft:ro" \
  -v "$(dirname "$out"):/output" --entrypoint /bin/sh \
  "${INKLING_PACK_IMAGE:-local/inkling-2-mini-mi50:w8a8}" -eu -c '
    work=$(mktemp -d)
    cp -R /planner/inkling /planner/export.py /planner/pack.py /planner/pack_verify.py "$work/"
    cd /opt/inkling
    sha256sum -c /planner/release-libraries.sha256
    cp libinkling.so libinkling_prefill.so "$work/inkling/"
    exec python3 "$work/export.py" --model /target --draft /draft --out "/output/$1"
  ' sh "$(basename "$out")"
