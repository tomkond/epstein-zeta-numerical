# Mathematical and computational algorithms

## 1. Quantities computed

For a midpoint

\[
T_N=\frac{\gamma_N+\gamma_{N+1}}2,
\]

the program computes

\[
M_Q(T_N)=\sum_{n\le N}
 \left|Z_Q\!\left(\tfrac12+i\gamma_n\right)\right|^2
\]

for \(Q(x,y)=x^2+5y^2\), together with the two finite sums
\(S_{1,Q}(T_N)\) and \(S_{2,Q}(T_N)\) occurring in Theorem 1.  The arithmetic
cutoff is

\[
X_D(T)=\left\lfloor\frac{|D|T^2}{4\pi^2}\right\rfloor.
\]

The same arithmetic calculation is carried out for \(Q_0(x,y)=x^2+y^2\),
where the zero-side moment vanishes because the Epstein zeta function contains
the Riemann zeta function as a factor.

## 2. Zero-side calculation

For the discriminant \(-20\) form,

\[
Z_Q(s)=\zeta(s)L(s,\chi_{-20})
       +L(s,\chi_{-4})L(s,\chi_5).
\]

At a zero \(\rho\) of \(\zeta\), only the second term remains.  Hence the
individual moment contribution is

\[
\left|L(\rho,\chi_{-4})L(\rho,\chi_5)\right|^2.
\]

Each Dirichlet L-function is written as a finite linear combination of Hurwitz
zeta functions.  For \(s=1/2+it\), the Hurwitz zeta function is evaluated by

\[
\zeta(s,a)=\sum_{n=0}^{N-1}(n+a)^{-s}
 +\frac{(N+a)^{1-s}}{s-1}
 +\frac12(N+a)^{-s}
 +\sum_{k=1}^{K}\frac{B_{2k}}{(2k)!}
  (s)_{2k-1}(N+a)^{-s-2k+1}.
\]

The production kernel in `src/zero_side.cu` assigns one warp to each zero.
The 32 lanes share the finite sum and lane zero adds the Euler--Maclaurin tail.
A separate serial kernel is used on selected ordinates as an independent code
path.  A longer cutoff gives the second stability check.

## 3. Exact arithmetic coefficients

Write \(r_2=r*r\) and \(c=r_2*\Lambda\).  For the two selected forms, the
representation numbers admit character decompositions:

\[
r_{x^2+y^2}=4(1*\chi_{-4}),
\]

and

\[
r_{x^2+5y^2}=(1*\chi_{-20})+(\chi_{-4}*\chi_5).
\]

The file `include/epstein/coefficient_formulas.cuh` derives the prime-power
local factors of \(r_2\) and \(c\).  It simultaneously maintains a product for
\(r_2(n)\) and the local strict-prefix sums required by convolution with
\(\Lambda\).  Thus the coefficients are evaluated from the factorization of
\(n\), without a global table of representation numbers.

## 4. Segmented factorization

At \(T=200000\), the \(D=-20\) cutoff exceeds twenty billion.  A global SPF
table is therefore inappropriate.  The implementation in
`src/arithmetic_engine.cu` uses bounded-memory segments.

For every segment `[A,B]`:

1. the CPU creates work items for the multiples of each prime
   \(p\le\sqrt B\);
2. a CUDA kernel records the exponent of each small prime dividing each
   integer in the segment;
3. a second CUDA kernel reconstructs each factorization, treats the remaining
   prime factor, evaluates the local formulas, and forms the four oscillatory
   summands;
4. Kahan summation is used within each thread, block sums are reduced in shared
   memory, and the host accumulates block results in `long double`;
5. the segment buffers are reused for the next interval.

Memory therefore depends on the selected segment length, not on the final
cutoff.  Cutoffs and interval endpoints are 64-bit integers.

## 5. Constants from the theorem

The raw kernel sums are multiplied on the host by

\[
-\frac{2}{\sqrt{2\sqrt{|D|}}}
\quad\text{and}\quad
 \frac{1}{\sqrt{2\sqrt{|D|}}},
\]

respectively.  Keeping these constants outside the kernel makes the raw
backend easy to validate independently.

## 6. Checkpointing and caches

The zero-side cache stores a hash of the exact zero prefix, the
Euler--Maclaurin factor, and the number of correction terms.  An incompatible
cache is ignored.

The arithmetic checkpoint stores the completed cutoff, raw prefix sums, and
all already assigned sample values.  A signature derived from every requested
cutoff prevents accidental reuse with a different sampling grid.

## 7. Independent checks

`validation.txt` records four checks:

1. exact local formulas versus direct Dirichlet convolutions through a small
   user-specified limit;
2. segmented CUDA arithmetic versus a direct host sum through the same limit;
3. warp-parallel L-values versus a separate serial CUDA evaluator;
4. the primary Euler--Maclaurin cutoff versus a longer cutoff, on selected
   zeros and, with `--full-em-check`, on the complete cumulative moment.

The figures are not used by any numerical kernel.  They are generated from
`all_samples.csv` by `scripts/plot_figures.py`.
