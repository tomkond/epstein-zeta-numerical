#!/usr/bin/env bash
# Build and run the Epstein-zeta computation through T=200000.
set -euo pipefail

if [[ $# -lt 1 ]]; then
    echo "Usage: $0 ZEROS_FILE [ZERO_COLUMN] [CUDA_ARCH] [OUTPUT_DIR]" >&2
    exit 2
fi

ZEROS_FILE=$1
ZERO_COLUMN=${2:-1}
CUDA_ARCH=${3:-86}
OUTPUT_DIR=${4:-epstein_numerics_200k}

PROJECT_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
BUILD_DIR="$PROJECT_ROOT/build"

cmake -S "$PROJECT_ROOT" -B "$BUILD_DIR" \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_CUDA_ARCHITECTURES="$CUDA_ARCH"
cmake --build "$BUILD_DIR" --config Release -j

EXECUTABLE="$BUILD_DIR/epstein_figures"
if [[ ! -x "$EXECUTABLE" && -x "$BUILD_DIR/Release/epstein_figures" ]]; then
    EXECUTABLE="$BUILD_DIR/Release/epstein_figures"
fi

"$EXECUTABLE" \
    --zeros "$ZEROS_FILE" \
    --zero-column "$ZERO_COLUMN" \
    --tmin 100 \
    --tmax 200000 \
    --sample-stride 500 \
    --em-factor 2.0 \
    --em-terms 14 \
    --validation-factor 2.5 \
    --validation-count 32 \
    --zero-batch 512 \
    --arith-chunk 5000000 \
    --factor-threads 256 \
    --factor-work 8192 \
    --threads 128 \
    --blocks-per-sm 8 \
    --coefficient-check 2000 \
    --out "$OUTPUT_DIR" \
    --run-plots
