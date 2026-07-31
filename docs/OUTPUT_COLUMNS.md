# Numerical output columns

The CUDA executable writes one file, `all_samples.csv`.  Each row corresponds
to the midpoint

\[
T_N=\frac{\gamma_N+\gamma_{N+1}}2,
\]

so exactly the first `N` zero ordinates contribute to the discrete moment.
All logarithms in the derived columns are natural.

## Raw columns

| Column | Mathematical quantity |
|---|---|
| `T` | midpoint height \(T_N\) |
| `N` | number of zeros included |
| `gamma_N`, `gamma_Nplus1` | adjacent zero ordinates defining the midpoint |
| `X_D20`, `X_D4` | \(\lfloor |D|T_N^2/(4\pi^2)\rfloor\) |
| `M_D20` | \(M_Q(T_N)\) for \(Q(x,y)=x^2+5y^2\) |
| `M_D20_check` | optional full longer-cutoff recomputation |
| `S1_D20`, `S2_D20` | the two signed arithmetic terms for \(D=-20\) |
| `S1plusS2_D20` | \(S_{1,Q}(T_N)+S_{2,Q}(T_N)\) |
| `MminusS1_D20` | \(M_Q(T_N)-S_{1,Q}(T_N)\) |
| `E_D20` | \(M_Q(T_N)-S_{1,Q}(T_N)-S_{2,Q}(T_N)\) |
| `S1_D4`, `S2_D4` | the two signed arithmetic terms for \(x^2+y^2\) |

## Figure columns

| Column | Normalization |
|---|---|
| `M_D20_over_Tlog3` | \(M_Q(T_N)/[T_N(\log T_N)^3]\) |
| `S1plusS2_D20_over_Tlog3` | \((S_1+S_2)/[T_N(\log T_N)^3]\) |
| `MminusS1_D20_over_Tlog3` | \((M-S_1)/[T_N(\log T_N)^3]\) |
| `S2_D20_over_Tlog3` | \(S_2/[T_N(\log T_N)^3]\) |
| `S1_D4_over_Tlog3` | \(S_{1,Q_0}/[T_N(\log T_N)^3]\) |
| `S2_D4_over_Tlog3` | \(S_{2,Q_0}/[T_N(\log T_N)^3]\) |
| `E_D20_over_Tlog2` | \(E_Q/[T_N(\log T_N)^2]\) |
| `E_D20_over_Tlog` | \(E_Q/[T_N\log T_N]\) |

The plotting script reads only the eight normalized columns in the second
table.  The raw columns are retained so that every normalization can be
checked or replotted independently.
