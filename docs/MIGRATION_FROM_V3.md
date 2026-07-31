# Map from the original single-file program

The refactoring preserves the large-`T` segmented algorithm but separates its
responsibilities as follows.

| Original responsibility | New location |
|---|---|
| command-line options | `src/options.cpp`, `include/epstein/model.hpp` |
| reading zeros and midpoint sampling | `src/zero_io.cpp` |
| Hurwitz-zeta Euler--Maclaurin kernels | `src/zero_side.cu` |
| character and prime-power formulas | `include/epstein/coefficient_formulas.cuh` |
| segmented factor records and reductions | `src/arithmetic_engine.cu` |
| coefficient and kernel checks | `src/validation.cpp` |
| CSV and run metadata | `src/output.cpp` |
| publication PDFs | `scripts/plot_figures.py` |
| high-level workflow | `src/main.cu` |

The public version removes the older unused graph modes and writes only the
quantities required by the four selected figures.  The final discrepancy
figure has two panels, normalized by `T(log T)^2` and `T log T`.
