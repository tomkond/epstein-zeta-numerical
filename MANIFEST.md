# Package contents

## OpenCL calculation at the Nth zero

- [opencl/README.md](opencl/README.md) covers the Python driver, GPU kernels and launchers.
- [opencl/METHOD.md](opencl/METHOD.md) describes the sampling convention and arithmetic.
- `opencl/input/` holds 12 refined ordinates. Supply the original `zeros.txt` locally.
- `opencl/layout/` and `opencl/tests/` contain report layouts and reference checks.
- `opencl/verification/` records the full AMD run, summary and device checks.

## Original CUDA calculation

- `CMakeLists.txt`: CMake build for the CUDA executable and host tests.
- `README.md`: build, run, restart, and plotting instructions.
- `CHANGELOG.md`: summary of the public modular version.
- `include/epstein/`: documented public interfaces and shared host/device
  formulas.
- `src/`: C++ and CUDA implementations for sampling, the zero side, the
  segmented arithmetic side, validation, output, and orchestration.
- `scripts/plot_figures.py`: the four exact publication figures.
- `scripts/build.*`: Windows and Linux build helpers.
- `scripts/run_200k.*`: reproducible `T=200000` run helpers.
- `tests/`: host-side unit tests for coefficient formulas and midpoint
  sampling.
- `docs/ALGORITHMS.md`: mathematical and computational design.
- `docs/FIGURES.md`: exact definition of each PDF figure.
- `docs/OUTPUT_COLUMNS.md`: formula represented by every CSV column.
- `docs/MIGRATION_FROM_V3.md`: map from the original single-file program.
- `docs/REPRODUCIBILITY.md`: checks to retain with the final calculation.
- `requirements.txt`: Python plotting dependencies.
- `.github/workflows/host-tests.yml`: continuous host-side unit and plotting checks.
- `.clang-format`, `.gitignore`: repository-maintenance files.
