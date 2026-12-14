# Numerical method and Section 2

## Heights

Take $N=29+500j$ for $0\le j\le3494$, followed by $N=1\,747\,145$. These are the 3,496 indices in the revised section. Set $T_N=\gamma_N$ and include the endpoint in the zero sum. Every selected zero in the input data has $\gamma_N<\gamma_{N+1}$. The next ordinate is used only as a guard and for the legacy CSV column. It never enters a height, phase or normalization.

Selecting indices by imposing $100\le\gamma_N\le10^6$ would give a different experiment. The first selected height is about 98.831194218, and one additional ordinate below one million follows the last selected index. The index set here stays fixed.

## Moment

The zero sum in the theorem has a strict upper endpoint. The notation $M_Q(T_N+0)$ denotes the sum including the endpoint, written as $M_Q(T_N)$ in the numerical figures and tables.

For $Q_{20}=x^2+5y^2$ accumulate
$$
 M_{Q_{20}}(\gamma_N+0)=\sum_{j=1}^N
 |L(1/2+i\gamma_j,\chi_{-4})L(1/2+i\gamma_j,\chi_5)|^2.
$$
At the tabulated zeros the moment for $Q_4=x^2+y^2$ vanishes. For each of the two characters of modulus $q$, use $K=\max(16,\lceil 2t/(2\pi)\rceil)$. The kernel evaluates the character sum over positive integers $n<qK$, then adds the Euler–Maclaurin tail of
$q^{-s}\sum_{a=1}^{q-1}\chi(a)\zeta(s,K+a/q)$ with 14 Bernoulli terms. Both characters share the integer phases. Real and imaginary components use compensated summation within each lane, followed by a tree reduction. The host accumulates the squared moduli in increasing order.

## Arithmetic terms

Write $d=|D|$, $X=\lfloor d\gamma_N^2/(4\pi^2)\rfloor$ and put
$$
 w_d(n)=\frac{\cos(\pi/4-4\pi\sqrt{n/d})}{n^{1/4}\sqrt{2\sqrt d}}.
$$
With $r$ the representation count and $r_2=r*r$, the two terms are
$$
 S_1=-2\sum_{n\le X} (r_2*\Lambda)(n)w_d(n),\qquad
 S_2=\tfrac12\sum_{n\le X} r_2(n)\log(n/d)\, w_d(n).
$$
Here $*$ denotes Dirichlet convolution. Define $A=1*\chi_{-20}$, $B=\chi_{-4}*\chi_5$, $C=1*\chi_{-4}$. Then $r_{20}=A+B$ and $r_4=4C$. The four local products in the kernel are $A*A,A*B,C*C,B*B$. For each multiplicative product $h$ and $p\nmid m$, use
$$
 (h*\Lambda)(mp^e)=(h*\Lambda)(m)h(p^e)
 +h(m)\log(p)\sum_{j=0}^{e-1}h(p^j).
$$
This handles vanishing local factors without division.

The host orders both families of cutoffs and breaks the common prefix sweep at each requested integer. Every integer is visited once in this sweep. The GPU extracts powers of 2 directly and marks multiples of odd primes starting at the larger of the first multiple in the segment and $p^2$. The unmarked cofactor after division is 1 or a prime. Primes from 3 to 113 use 29 bits. Five further slots suffice because $127^6>506\,605\,282\,325$. A sorting network orders the large prime indices before arithmetic. Integer endpoints are 64-bit. The deliberately bounded implementation rejects extensions beyond the paper's maximum.

## Tables and graphs

For each sample first normalize the moment, combined arithmetic terms and signed individual terms by $T_N(\log T_N)^3$. Compute the six means in each height interval of width 100,000. For the fourth table take the maximum of
$|M_{Q_{20}}-S_{1,Q_{20}}-S_{2,Q_{20}}|/[T_N(\log T_N)^2]$
over each interval. The error graph uses the signed values. Only the displayed table entries are rounded. The same clipping rectangles, marker spacing, fonts and labels as the article are used. Points outside the original viewport remain in the data.
