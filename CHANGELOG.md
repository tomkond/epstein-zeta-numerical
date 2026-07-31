# Change log

## Version 4.0

- Refactored the original single-file large-height CUDA program into separate
  modules for zero data, Euler--Maclaurin L-values, exact coefficients,
  segmented arithmetic, validation, output, and plotting.
- Retained the 64-bit segmented arithmetic backend, binary zero caches, and
  resumable arithmetic checkpoints needed at \(T=200000\) and above.
- Replaced the old collection of exploratory plots by exactly four
  publication figures:
  1. \(M_Q\) and \(S_1+S_2\), normalized by \(T(\log T)^3\);
  2. \(M_Q-S_1\) and \(S_2\), normalized by \(T(\log T)^3\);
  3. the two class-number-one terms, normalized by \(T(\log T)^3\);
  4. a two-panel discrepancy figure normalized by \(T(\log T)^2\) and
     \(T\log T\).
- Moved typography and PDF generation to a reusable Matplotlib script.
- Added host-side unit tests and independent numerical validation reports.
