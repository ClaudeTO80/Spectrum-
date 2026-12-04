# Algorithms and Their Cost {#algorithms}

This page describes what each plan computes and how the library picks an algorithm. The
entry points are \ref Spectrum::FFTPlan (complex, one dimension), \ref Spectrum::RealFFTPlan
(real input), \ref Spectrum::FFTPlanND (grids) and \ref Spectrum::FilterPlan (filters). The
sign and scaling conventions are those of \ref Spectrum::Direction and
\ref Spectrum::Normalization.

## 1. The definition

For a length \f$N\f$, the DFT is a matrix-vector product with the matrix
\f$W_N = e^{-2\pi i/N}\f$:

\f[
X_k = \sum_{n=0}^{N-1} x_n W_N^{kn}.
\f]

Evaluated directly, it costs \f$N^2\f$ complex multiplications. Every fast algorithm below
rewrites the same sum with fewer operations, so the output is the same (up to rounding).

## 2. Algorithm selection

The plan chooses the algorithm from the length alone, in the order shown. The selection is
fixed at construction and reported by \ref Spectrum::FFTPlan::algorithm.

\dot
digraph selection {
    rankdir=TB;
    node [shape=box, style="rounded,filled", fontname="Helvetica", fontsize=10, fillcolor="#eef4fb", color="#4a6fa5"];
    edge [fontname="Helvetica", fontsize=9, color="#555555"];

    start   [label="length N", shape=oval, fillcolor="#ffffff"];
    pow2    [label="N is a power of two?", shape=diamond, fillcolor="#fff8e6"];
    pow4    [label="N is a power of four?", shape=diamond, fillcolor="#fff8e6"];
    radix4  [label="Radix4"];
    radix2  [label="Radix2"];
    prime   [label="N is prime?", shape=diamond, fillcolor="#fff8e6"];
    big     [label="p > 64?", shape=diamond, fillcolor="#fff8e6"];
    rader   [label="p - 1 is a power of two\nand p < 2^32?", shape=diamond, fillcolor="#fff8e6"];
    rader_a [label="Rader"];
    blue_a  [label="Bluestein"];
    direct  [label="DirectDFT"];
    comp    [label="largest prime factor > 64?", shape=diamond, fillcolor="#fff8e6"];
    blue_b  [label="Bluestein"];
    mixed   [label="MixedRadix"];

    start -> pow2;
    pow2 -> pow4 [label="yes"];
    pow4 -> radix4 [label="yes"];
    pow4 -> radix2 [label="no"];
    pow2 -> prime [label="no"];
    prime -> big [label="yes"];
    big -> rader [label="yes"];
    rader -> rader_a [label="yes"];
    rader -> blue_a [label="no"];
    big -> direct [label="no"];
    prime -> comp [label="no"];
    comp -> blue_b [label="yes"];
    comp -> mixed [label="no"];
}
\enddot

The cost of each path, with \f$N\f$ the length and \f$p\f$ the largest prime factor:

| Path | Operations (complex) | Used when |
|---|---|---|
| Radix4 / Radix2 | \f$O(N \log_2 N)\f$ | \f$N\f$ is a power of two |
| MixedRadix | \f$O(N \sum_i p_i)\f$ where \f$p_i\f$ are the prime factors | composite \f$N\f$ with small factors |
| Rader | \f$O(N \log N)\f$ through a cyclic convolution of length \f$p-1\f$ | prime \f$p\f$ with \f$p-1\f$ a power of two |
| Bluestein | \f$O(M \log M)\f$ with \f$M \ge 2N-1\f$ a power of two | large prime factors |
| DirectDFT | \f$O(N^2)\f$ | small primes \f$p \le 64\f$ |

The threshold of 64 is the constant `kBluesteinThreshold` in `src/fft_plan.cpp`. Primes up to
that size use the direct sum. For composite lengths, a largest prime factor above the same
threshold selects Bluestein. The code comment records that Rader's convolution, with
\f$p-1\f$ a power of two, was measured 3 to 4 times faster than Bluestein on the primes tried,
while a composite \f$p-1\f$ was 4 to 5 times slower, because the mixed-radix kernel is generic.
That is why Rader is restricted to \f$p-1\f$ a power of two.

## 3. Cooley-Tukey (Radix2, Radix4, MixedRadix)

For \f$N = N_1 N_2\f$, split the index as \f$n = N_2 n_1 + n_2\f$ and \f$k = k_1 + N_1 k_2\f$.
The DFT becomes

\f[
X_{k_1 + N_1 k_2} = \sum_{n_2=0}^{N_2-1} \left[ W_N^{n_2 k_1} \left( \sum_{n_1=0}^{N_1-1} x_{N_2 n_1 + n_2} W_{N_1}^{n_1 k_1} \right) \right] W_{N_2}^{n_2 k_2}.
\f]

The inner sums are \f$N_2\f$ transforms of length \f$N_1\f$, followed by multiplication by the
twiddle factors \f$W_N^{n_2 k_1}\f$ and \f$N_1\f$ transforms of length \f$N_2\f$. Applying the
split recursively to every factor gives \f$O(N \log N)\f$ for powers of two.

- **Radix2** uses butterflies of two points. Each stage combines pairs with the factor
  \f$W_N^{k}\f$, for \f$\log_2 N\f$ stages.
- **Radix4** uses butterflies of four points, which needs \f$\log_4 N\f$ stages and fewer
  complex multiplications, because \f$W_N^{N/4} = -i\f$ needs no multiplication.
- **MixedRadix** handles any composite length by one split per prime factor. It is recursive
  (the recursion is intended; see the note in `todo.md`). Its workspace is \f$N\f$ elements,
  see \ref Spectrum::FFTPlan::workspace_size.

Reference: Cooley and Tukey (1965), see the \ref mainpage "main page" references.

## 4. Rader's algorithm (prime length)

For a prime \f$p\f$, the indices \f$n\f$ and \f$k\f$ can be written as powers of a primitive root
\f$g\f$ modulo \f$p\f$. The sum for \f$X_k\f$ with \f$k \neq 0\f$ becomes a cyclic convolution of
length \f$p-1\f$:

\f[
X_{g^{-m}} - x_0 = \sum_{q=0}^{p-2} x_{g^{q}} \, W_p^{g^{q-m}}.
\f]

When \f$p-1\f$ is a power of two, the convolution is computed with a radix-2 transform of the
same length, so the whole method is \f$O(p \log p)\f$. Rader is used only in that case; other
primes go to Bluestein.

## 5. Bluestein (chirp-z)

Since \f$2nk = (n+k)^2 - n^2 - k^2\f$, the kernel factorizes with the chirp
\f$c_m = e^{-\pi i m^2/N}\f$:

\f[
W_N^{nk} = c_k \, c_n \, \overline{c_{n-k}},
\f]

so the DFT becomes a convolution with \f$\overline{c_m}\f$:

\f[
X_k = c_k \sum_{n=0}^{N-1} \left( x_n c_n \right) \overline{c_{k-n}}.
\f]

The convolution is computed with a power-of-two transform of length \f$M \ge 2N-1\f$, so the
cost is \f$O(M \log M)\f$ for any \f$N\f$. The workspace holds two buffers of length \f$M\f$,
which is what \ref Spectrum::FFTPlan::workspace_size reports.

Reference: Bluestein (1970), see the \ref mainpage "main page" references.

## 6. Real input

A real sequence has a Hermitian spectrum, \f$X_{N-k} = \overline{X_k}\f$. For even \f$N\f$,
\ref Spectrum::RealFFTPlan packs the input as \f$z_j = x_{2j} + i\, x_{2j+1}\f$, transforms the
complex sequence of length \f$N/2\f$, and unpacks the \f$N/2 + 1\f$ independent bins. The work
is about half that of the complex transform. For odd \f$N\f$ there is no packing: the plan
runs a complex transform of length \f$N\f$ directly. \ref Spectrum::RealFFTPlanND applies the same idea to
the last axis of a grid.

## 7. Normalization and round trip

For the default \ref Spectrum::Normalization::Inverse, the inverse divides by \f$N\f$, so that

\f[
x_n = \frac{1}{N} \sum_{k=0}^{N-1} X_k \, e^{+2\pi i \, k n / N}.
\f]

Forward followed by inverse returns the input. With \ref Spectrum::Normalization::Ortho both
directions carry \f$1/\sqrt{N}\f$, and the transform is unitary: \f$\sum |X_k|^2 = \sum |x_n|^2\f$
(Parseval).

## 8. Filtering in the frequency domain

A bin \f$k\f$ of an \f$M\f$-sample record sampled at rate \f$f_s\f$ has frequency

\f[
f_k = \frac{k f_s}{M}, \qquad k = 0, \ldots, \lfloor M/2 \rfloor.
\f]

The filter multiplies bin \f$k\f$ by a gain \f$G(f_k) \in [0,1]\f$ and transforms back. For a
low-pass with cutoff \f$f_c\f$ and transition width \f$\Delta f\f$ the gain is

\f[
G(f) = 1 - \tfrac{1}{2}\left[1 - \cos\!\left(\pi\, \mathrm{clamp}\!\left(\tfrac{f - f_c + \Delta f/2}{\Delta f}, 0, 1\right)\right)\right],
\f]

which falls from 1 to 0 across \f$[f_c - \Delta f/2,\; f_c + \Delta f/2]\f$, with \f$G = 0.5\f$ at
\f$f_c\f$. With \f$\Delta f = 0\f$ the gain is the indicator of the kept band. High-pass,
band-pass and band-stop are built from the same raised-cosine edges, as implemented in
\ref Spectrum::detail::mask_gain.

Two effects limit a brick-wall mask:

- **Leakage.** A sinusoid whose frequency is not an integer number of bins is not a single
  bin in the transform. Its energy spreads over neighbouring bins, and a sharp mask removes
  part of it. The fix is a longer record or a wider transition band.
- **Ringing.** A step in the mask produces an overshoot in the time (or space) domain.
  The overshoot measured in the test suite is about 8% for a transition of 40 Hz and about
  0.4% for 200 Hz, for both Hann and Kaiser windows at equal taps. The width of the
  transition controls it; the window matters less. See \subpage md_docs_2roadmap, item 10.

## 9. The seam (edge modes)

The discrete transform treats the record as periodic. If the first and last samples differ,
the wrap-around creates a jump that leaks into every bin. \ref Spectrum::EdgeMode selects
how to fill the padding of \f$N/2\f$ samples on each side:

\dot
digraph edges {
    rankdir=TB;
    node [shape=box, style="rounded,filled", fontname="Helvetica", fontsize=10, color="#4a6fa5", fillcolor="#eef4fb"];
    edge [fontname="Helvetica", fontsize=9, color="#555555"];

    periodic [label="Periodic (default)\nx0 ... x(N-1)\nno padding"];
    zero     [label="Zero\n0 ... 0 | x0 ... x(N-1) | 0 ... 0\npad = N/2 each side"];
    reflect  [label="Reflect\nx(N/2) ... x1 | x0 ... x(N-1) | x(N-2) ... x(N/2-1)\npad = N/2 each side"];
}
\enddot

- **Periodic** is exact for signals with an integer number of cycles. It is the default and it
  costs no extra samples.
- **Zero** removes the seam, but a non-zero edge becomes a step.
- **Reflect** keeps the signal continuous at the seam. In the test suite it reduces the edge
  error of a ramp by about 400 times compared with Periodic, and it is the best choice for a
  trend or an offset. For an oscillating signal the gain is smaller.

The band-pass error at the edges is not reduced by a shorter pad: the leakage is at the band
edges, not at the record edge, so the \f$N/2\f$ default is kept.

## 10. Images (FilterPlan2D)

For a \f$R \times C\f$ plane, bin \f$(k_y, k_x)\f$ has radial frequency in cycles per pixel

\f[
f_r = \sqrt{f_x^2 + f_y^2}, \qquad f_x = \frac{\min(k_x, C-k_x)}{C}, \qquad f_y = \frac{\min(k_y, R-k_y)}{R}.
\f]

The mask is the same radial function, with cutoffs in \f$[0, \sqrt{1/2}]\f$, the largest
radial frequency of the grid. \ref Spectrum::FilterPlan2D applies it to row-major planes;
\ref Spectrum::filter_real_2d is the one-shot form.

## 11. Costs and reuse

Building a plan computes the transform tables and the mask. Executing it does not modify the
plan. Reuse is therefore the main lever for speed: in the measurements in the roadmap, a
reused plan with N = 4096 takes about 46 microseconds against about 110 microseconds for a
one-shot call that builds the plan each time. \ref Spectrum::FilterPlan::execute_batch with a
thread count distributes records over threads with one workspace per thread, which gave a
1.95 speed-up on two cores.
