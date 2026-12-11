#!/usr/bin/env bash
# Build the pinned source in ignored storage.
set -euo pipefail
root=$(cd "$(dirname "$0")/../.." && pwd)
dest="$root/external/daoqi"
deps="$dest/deps"
case "${1:-}" in eigen|cuda) backend=$1;; *) echo "Usage: $0 {eigen|cuda}" >&2; exit 2;; esac
"$root/tools/daoqi/install.sh"
options=(-DCMAKE_BUILD_TYPE=Release -DCMAKE_POLICY_VERSION_MINIMUM=3.5 -DNO_GIT_REVISION=1
         -DUSE_BACKEND="${backend^^}")
source="$dest/KataGo/cpp"
if [[ $backend == cuda ]]; then
  toolkit="$deps/cuda"
  cudnn="$deps/cudnn"
  # The pinned CMakeLists shadows the cache variable. Override only the legacy
  # architecture lists, in an exported build source. The upstream checkout stays clean.
  export_dir="$dest/build/cuda-source"
  mkdir -p "$export_dir"
  git -C "$dest/KataGo" archive HEAD cpp | tar -x -C "$export_dir"
  source="$export_dir/cpp"
  sed -i -E 's/set\(CMAKE_CUDA_ARCHITECTURES [0-9 ]+\)/set(CMAKE_CUDA_ARCHITECTURES ${DAOQI_CUDA_ARCHITECTURES})/' "$source/CMakeLists.txt"
  glibc="$deps/glibc/usr/include"
  # These headers avoid the newer host glibc declarations that NVCC 12.9
  # cannot parse. The final binary still links the host's system libc.
  sed -i 's/set(CMAKE_CUDA_FLAGS "-Wno-deprecated-gpu-targets")/string(APPEND CMAKE_CUDA_FLAGS " -Wno-deprecated-gpu-targets")/' "$source/CMakeLists.txt"
  options+=(
    "-DCMAKE_CUDA_FLAGS=-isystem \"$glibc/x86_64-linux-gnu\" -isystem \"$glibc\""
    -DDAOQI_CUDA_ARCHITECTURES=86
    -DCMAKE_CUDA_COMPILER="$toolkit/bin/nvcc"
    -DCMAKE_CUDA_HOST_COMPILER="$deps/gcc/usr/bin/x86_64-linux-gnu-g++-14"
    -DCUDAToolkit_ROOT="$toolkit"
    -DCUDNN_INCLUDE_DIR="$cudnn/include"
    -DCUDNN_LIBRARY="$cudnn/lib/libcudnn.so"
    -DCMAKE_BUILD_RPATH="$toolkit/lib;$cudnn/lib"
  )
else
  options+=(-DEigen3_DIR="$deps/cpu/usr/share/eigen3/cmake")
fi
build="$dest/build/$backend"
cmake -S "$source" -B "$build" "${options[@]}"
cmake --build "$build" --parallel "${DAOQI_BUILD_JOBS:-2}"
