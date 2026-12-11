#!/usr/bin/env bash
# Extract pinned dependencies locally on Linux x86_64.
set -euo pipefail
root=$(cd "$(dirname "$0")/../.." && pwd)
deps="$root/external/daoqi/deps"
case "${1:-}" in cpu|cuda) backend=$1;; *) echo "Usage: $0 {cpu|cuda}" >&2; exit 2;; esac
mkdir -p "$deps/downloads"
while read -r sha url; do
  [[ $sha == \#* || -z $sha ]] && continue
  archive="$deps/downloads/${url##*/}"
  case "${url##*/}" in
    libzip4*|libeigen3*) prefix="$deps/cpu";;
    libc6-dev*) prefix="$deps/glibc";;
    cudnn*) prefix="$deps/cudnn";;
    *.deb) prefix="$deps/gcc";;
    *.tar.xz) prefix="$deps/cuda";;
  esac
  [[ $backend == cuda || $prefix == "$deps/cpu" ]] || continue
  if [[ ! -f $archive ]]; then
    curl --fail --location --silent --show-error --retry 3 -o "$archive.part" "$url"
    printf '%s  %s\n' "$sha" "$archive.part" | sha256sum --check --status
    mv "$archive.part" "$archive"
  fi
  printf '%s  %s\n' "$sha" "$archive" | sha256sum --check
  marker="$prefix/.${archive##*/}.extracted"
  if [[ ! -f $marker ]]; then
    mkdir -p "$prefix"
    case "$archive" in
      *.deb) dpkg-deb -x "$archive" "$prefix";;
      *.tar.xz)
        tar -xJf "$archive" -C "$prefix" --strip-components=1 \
          --transform="flags=r;s|/LICENSE$|/LICENSE.${archive##*/}|"
        ;;
    esac
    touch "$marker"
  fi
done < "$root/tools/daoqi/dependencies.tsv"
if [[ $backend == cuda && ! -e $deps/cuda/lib64 ]]; then
  ln -s lib "$deps/cuda/lib64"
fi
