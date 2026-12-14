# Epstein zeta discrete second moment

Two implementations are available. For the revised numerical results in Section 2, use [OpenCL](opencl/README.md).

| Implementation | Sampling height | Hardware | Report |
| --- | --- | --- | --- |
| [OpenCL](opencl/README.md) | $T_N=\gamma_N$, inclusive endpoint | AMD or NVIDIA with double precision | Four tables and two vector figures |
| [Original CUDA](#original-cuda-implementation) | $T_N=(\gamma_N+\gamma_{N+1})/2$, strict endpoint | NVIDIA with CUDA | Four figures |

The OpenCL calculation uses a one-column `zeros.txt` at the repository root. See the [numerical method](opencl/METHOD.md), [complete AMD run](opencl/verification/run.json) and [validation results](opencl/verification/device-check.json). The instructions below describe the original CUDA version.

## Original CUDA implementation

This repository contains the reproducible numerical code for the figures
associated with the discrete second moment of the Epstein zeta function at the
zeros of the Riemann zeta function.

The implementation is specialised to the two forms

\[
Q_1(x,y)=x^2+5y^2 \qquad (D=-20)
\]

and

\[
Q_0(x,y)=x^2+y^2 \qquad (D=-4).
\]

The first gives a genuinely nonzero discrete moment.  The second is the
class-number-one comparison in which the two arithmetic terms cancel.

The project is a refactoring of the original single-file large-\(T\) program.
The CUDA computation, validation, data output, and plotting are separated into
small modules so that the mathematical steps are visible in the source.

## Figures produced

The executable writes `all_samples.csv`.  With `--run-plots`, the bundled
Matplotlib script creates four vector PDFs in `<output>/figures`:

1. `figure1_M_and_S1plusS2_over_Tlog3.pdf`

   \[
   \frac{M_Q(T_N)}{T_N(\log T_N)^3},
   \qquad
   \frac{S_{1,Q}(T_N)+S_{2,Q}(T_N)}{T_N(\log T_N)^3}.
   \]

2. `figure2_MminusS1_and_S2_over_Tlog3.pdf`

   \[
   \frac{M_Q(T_N)-S_{1,Q}(T_N)}{T_N(\log T_N)^3},
   \qquad
   \frac{S_{2,Q}(T_N)}{T_N(\log T_N)^3}.
   \]

3. `figure3_class_number_one_S1_S2_over_Tlog3.pdf`

   \[
   \frac{S_{1,Q_0}(T_N)}{T_N(\log T_N)^3},
   \qquad
   \frac{S_{2,Q_0}(T_N)}{T_N(\log T_N)^3}.
   \]

   The signed terms themselves are plotted, exactly as stated above.

4. `figure4_error_over_Tlog2.pdf`

   A figure for

   \[
   E_Q(T_N)=M_Q(T_N)-S_{1,Q}(T_N)-S_{2,Q}(T_N),
   \]

   normalized by \(T_N(\log T_N)^2\).

All logarithms are natural.

## Project layout

```text
include/epstein/
    arithmetic_engine.hpp   public interface to the segmented arithmetic pass
    coefficient_formulas.cuh exact local prime-power coefficient formulas
    complex_math.cuh        host/device complex arithmetic and Kahan sums
    constants.hpp           numerical constants and integer aliases
    cuda_check.hpp          exception-based CUDA error checking
    device_buffer.hpp       move-only RAII CUDA allocation
    model.hpp               shared data structures
    options.hpp             command-line interface
    output.hpp              CSV and plot integration
    validation.hpp          independent numerical checks
    zero_io.hpp             zero-file parsing and midpoint sampling
    zero_side.hpp           zero-side CUDA interface

src/
    main.cu                  high-level numerical workflow
    arithmetic_engine.cu    segmented 64-bit arithmetic backend
    zero_side.cu             Euler--Maclaurin Dirichlet L-values on the GPU
    validation.cpp          coefficient and backend checks
    zero_io.cpp              zero ordinates and T_N samples
    options.cpp              argument parsing
    output.cpp               CSV, run report, and Python invocation

scripts/
    plot_figures.py          the four requested vector-PDF figures
    run_200k.ps1             Windows example for T=200000
    run_200k.sh              Linux example for T=200000
```

`docs/ALGORITHMS.md` gives the mathematical and computational design in more
detail.  `docs/OUTPUT_COLUMNS.md` records the exact meaning of every CSV
column used by the figures.

## Dependencies

- NVIDIA CUDA toolkit with a C++17-capable `nvcc`;
- CMake 3.24 or newer;
- Python 3.10 or newer;
- NumPy and Matplotlib for the figures.

Install the Python packages with

```bash
python -m pip install -r requirements.txt
```

## Build with CMake

Choose the CUDA architecture for your GPU.  Examples include 75 for Turing,
86 for Ampere consumer GPUs, and 89 for Ada consumer GPUs.

```bash
cmake -S . -B build \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=86
cmake --build build --config Release -j
```

On Windows with a multi-configuration generator, the executable is usually
`build/Release/epstein_figures.exe`.  On Linux it is usually
`build/epstein_figures`.

A direct `nvcc` build is also possible:

```bash
nvcc -O3 -std=c++17 -arch=sm_86 -Iinclude \
  src/main.cu src/zero_side.cu src/arithmetic_engine.cu \
  src/options.cpp src/zero_io.cpp src/validation.cpp src/output.cpp \
  -o epstein_figures
```

Do **not** add `--use_fast_math` for publication calculations.  The
oscillatory sums depend on accurate logarithms, square roots, and trigonometric
functions.

## Recommended run through T=200000

If the file has one zero ordinate per line, use `--zero-column 1`.  If the first
column is an index and the second is the ordinate, use `--zero-column 2`.

```bash
./build/epstein_figures \
  --zeros zeros.txt \
  --zero-column 1 \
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
  --out epstein_numerics_200k \
  --run-plots
```

The zero file must contain one ordinate beyond the last plotted midpoint.
Approximately three hundred thousand ordinates are needed to reach this
height.

Run once without `--full-em-check`.  A second run with

```text
--full-em-check
```

reuses the primary zero cache and the completed arithmetic checkpoint, and
computes only the longer-cutoff zero-side check.

## Restarting a long arithmetic run

After each completed arithmetic segment, the program writes

```text
<output>/arithmetic_checkpoint_v4.txt
```

Running the same command resumes from that point.  Use
`--restart-arithmetic` to discard the checkpoint.  The individual zero
contributions are cached in

```text
<output>/zero_primary_v4.bin
<output>/zero_full_check_v4.bin
```

and are accepted only when the zero data and Euler--Maclaurin parameters match.
The previous completed checkpoint is retained as a `.bak` file and is loaded
automatically if a crash leaves the primary checkpoint incomplete.  The 1m
runner uses one-million-integer segments by default; pass `-ArithmeticChunk`
to adjust the checkpoint interval.

## Numerical checks

`validation.txt` records four independent checks:

1. local coefficient formulas against direct Dirichlet convolutions;
2. the segmented CUDA arithmetic pass against a direct host sum for small
   cutoffs;
3. the warp-parallel L-value evaluator against a serial CUDA evaluator;
4. the primary Euler--Maclaurin cutoff against a longer cutoff.

`run_info.txt` records the zero range, cutoffs, algorithmic parameters, GPU,
memory estimate, and timings.

## Replotting without rerunning CUDA

The figures can be regenerated at any time from `all_samples.csv`:

```bash
python scripts/plot_figures.py \
  epstein_numerics_200k/all_samples.csv \
  --out epstein_numerics_200k/figures \
  --font serif \
  --x-scale 1000 \
  --marker-count 45
```

The generic font family `serif` avoids the Pango warnings caused by requesting
an unavailable font named `Times`.


## Tests

The two host-side unit tests can be run after the CMake build with

```bash
ctest --test-dir build --output-on-failure
```

The numerical executable performs the additional CUDA and stability checks
listed above at the start of each run.


## Repository license

No software license is imposed by this package.
