# Publication figures

The plotting script reads the normalized columns already written by the CUDA
executable.  It does not recompute any mathematical quantity.

## Figure 1

```text
figure1_M_and_S1plusS2_over_Tlog3.pdf
```

\[
\frac{M_Q(T_N)}{T_N(\log T_N)^3}
\quad\hbox{and}\quad
\frac{S_{1,Q}(T_N)+S_{2,Q}(T_N)}{T_N(\log T_N)^3}.
\]

## Figure 2

```text
figure2_MminusS1_and_S2_over_Tlog3.pdf
```

\[
\frac{M_Q(T_N)-S_{1,Q}(T_N)}{T_N(\log T_N)^3}
\quad\hbox{and}\quad
\frac{S_{2,Q}(T_N)}{T_N(\log T_N)^3}.
\]

## Figure 3

```text
figure3_class_number_one_S1_S2_over_Tlog3.pdf
```

For \(Q_0(x,y)=x^2+y^2\),

\[
\frac{S_{1,Q_0}(T_N)}{T_N(\log T_N)^3}
\quad\hbox{and}\quad
\frac{S_{2,Q_0}(T_N)}{T_N(\log T_N)^3}.
\]

The terms are shown with their actual signs; the plotting script does not
replace the second curve by its negative.

Figures 1--3 show data-based plateau predictions as dashed horizontal lines.
Each prediction is the median over the final 10 percent of the available
height range, making it resistant to the oscillations in individual samples.
The numerical value is printed beside the vertical axis.  Paired curves that
should approach the same constant use their combined tail data.  Figure 4 has
no plateau lines.

## Figure 4

```text
figure4_error_over_Tlog2.pdf
```

With

\[
E_Q(T_N)=M_Q(T_N)-S_{1,Q}(T_N)-S_{2,Q}(T_N),
\]

the figure shows

\[
\frac{E_Q(T_N)}{T_N(\log T_N)^2},
\]
