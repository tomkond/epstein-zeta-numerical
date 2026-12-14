# OpenCL calculation at the Nth zero

This is the implementation used for the four tables and two figures in Section 2. At each of 3,496 indices the program takes $T_N = \gamma_N$ and includes the Nth zero. It evaluates the two arithmetic sums directly through $\lfloor |D|\gamma_N^2/(4\pi^2)\rfloor$ for $D=-20,-4$.

## Reproduce the calculation

Use 64-bit Python 3.10 or later and a GPU driver providing OpenCL 1.2 with double precision and work groups of 128 or more. The normal run uses the Python standard library. The OpenCL driver compiles the kernels. The Windows run was tested on an AMD Radeon RX 9060 XT. The NVIDIA command uses the same OpenCL kernels.

Place a one-column file of positive ordinates in `zeros.txt` at the repository root. The program uses the first 1,747,146 entries in increasing order. The final entry checks the gap after the last sampled zero. The data source is [Odlyzko’s table of zeta zeros](https://www-users.cse.umn.edu/~odlyzko/zeta_tables/index.html). To verify the exact input, the program checks the SHA-256 digest of the parsed prefix as little-endian binary64 values against `d21d9e3c832b95be580310ba3734cf2da2820f8ff535c6d4d5ef262076947de5`.

The input file stays local. The optional argument `--zeros PATH` takes precedence. A local `opencl/input/ordinates.f64.xz` from the standalone package also works if the repository has no `zeros.txt`.

From the repository root, run the following commands for AMD.

```sh
cd opencl
python run.py devices
python run.py check --device AMD
python run.py run --device AMD --out results-AMD
```

For NVIDIA use `--device NVIDIA --out results-RTX` in the run command and `--device NVIDIA` in the check command. On Windows, the corresponding launchers are `CHECK-GPU.cmd`, `RUN-AMD.cmd` and `RUN-RTX.cmd`. The check launcher selects one device automatically. Select a numeric ID with `--device 0` or `--device 1` when needed.

To test a shorter prefix, add `--through 100000` to the run command. Repeat the command without that option to continue to one million. The SQLite checkpoint is committed regularly during both passes. Repeat the same command after an interruption. Use separate output folders for different devices, drivers, batch sizes or segment sizes.

## Outputs

The full run writes the following files in the chosen output directory under `paper/`.

| File | Contents |
| --- | --- |
| `all_samples.csv` | Raw values, cutoffs and normalized quantities for 3,496 heights |
| `summary.csv` | Counts, six means and one maximum in each of ten height intervals |
| `table_rows.tex` | Body rows of the four LaTeX tables |
| `figures_and_tables.tex` | Complete LaTeX environments with captions and labels |
| `figures/` | Two vector PDFs with the article’s axes and limits |
| `run.json` | Parameters, timings, hashes and comparison against the 70 reference statistics |

Rebuild the report from an existing direct run with `python run.py plot results-AMD/paper/all_samples.csv --out replotted`. This step requires the zero input for validation. It runs without a GPU. The two blank PDF layouts contain axes, fonts and labels. All data coordinates are computed from the CSV.

## Verification

The [complete AMD run](verification/run.json) started at zero on both passes and reached $N=1{,}747{,}145$. The last cutoffs were 506,605,282,325 and 101,321,056,465. All 70 statistics matched the reference values at six decimal places. See the [unrounded results](verification/summary.csv), [device checks](verification/device-check.json) and [numerical method](METHOD.md).

The check command tests direct lattice enumeration through 25,000, compares two Euler–Maclaurin cutoffs at 32 ordinates and evaluates five separate intervals. The reference files in `tests/` are only used for comparisons. The principal calculation starts from the zero ordinates and the integer 1.

The file `input/refined.csv` supplies 12 refined ordinates where the original error bound could affect a cutoff. To independently recalculate these with the Riemann–Siegel function, install the optional package `mpmath` and run `python run.py check --recheck-zeros`.
