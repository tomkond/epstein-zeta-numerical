# Reproducibility checklist

Before using the figures in a paper, record the following files from the final
run:

- `all_samples.csv`;
- `validation.txt`;
- `run_info.txt`;
- the four PDFs in `figures/`;
- the exact zero-ordinate source and its checksum;
- the git commit of this code.

Recommended checks:

1. repeat selected L-values with a larger Euler--Maclaurin factor;
2. complete one run with `--full-em-check`;
3. rerun a moderate height with a different `--arith-chunk` and `--threads`;
4. confirm that the normalized columns of `all_samples.csv` agree to the
   required displayed precision;
5. keep `--use_fast_math` disabled.

The numerical plots illustrate the theorem; they are not used in its proof.
