#!/usr/bin/env bash
# Install unmodified upstream files into ignored storage.
set -euo pipefail
root=$(cd "$(dirname "$0")/../.." && pwd)
case "${1:-}" in ""|--source-only) ;; *) echo "Usage: $0 [--source-only]" >&2; exit 2;; esac
dest="$root/external/daoqi"
mkdir -p "$dest"
checkout() {
  local name="$1" url="$2" revision="$3"
  if [[ -e "$dest/$name" ]]; then
    [[ $(git -C "$dest/$name" rev-parse HEAD) == "$revision" ]] || { echo "Unexpected revision in $dest/$name" >&2; exit 1; }
    [[ -z $(git -C "$dest/$name" status --porcelain) ]] || { echo "Modified checkout: $dest/$name" >&2; exit 1; }
  else
    git init -q "$dest/$name"
    git -C "$dest/$name" remote add origin "$url"
    git -C "$dest/$name" fetch --depth 1 origin "$revision"
    git -C "$dest/$name" checkout --detach FETCH_HEAD
  fi
}
checkout KataGo https://github.com/gcao/KataGo.git 38e31dd05177a3fc6668c006eca74a4c9e983811
[[ ${1:-} == --source-only ]] && exit 0
checkout katrain_daoqi https://github.com/daoqiclub/katrain_daoqi.git 3b013237823001f595eca4d24e9857d93042618a
printf '%s  %s\n' cae4094428c02392875dba1275ef7884a3357f7a886bb87765eb68877877e549 "$dest/katrain_daoqi/katrain/models/model.bin.gz" | sha256sum -c -
echo "See docs/daoqi/stage2.md for isolated builds and qualification."
