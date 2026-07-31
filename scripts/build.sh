#!/usr/bin/env bash
# Configure and build the CUDA executable with CMake.
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
build_directory="${BUILD_DIR:-$root/build}"
cuda_architecture="${CUDA_ARCHITECTURE:-75}"
build_type="${BUILD_TYPE:-Release}"

cmake -S "$root" -B "$build_directory" \
  -DCMAKE_BUILD_TYPE="$build_type" \
  -DCMAKE_CUDA_ARCHITECTURES="$cuda_architecture"
cmake --build "$build_directory" --parallel
