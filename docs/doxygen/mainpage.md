# Spectrum++ Developer Manual {#mainpage}

Spectrum++ is a C++20 library for discrete Fourier transforms (DFT) of one, two and
three dimensions, and for frequency-domain filtering of real signals and images. This
manual is generated from the source code by Doxygen. It is the reference for the public
API, and it describes how the algorithms work and where their costs come from.

Version documented: **1.0.0**. The library's CMake project and `FFT_VERSION_*` macros
still report 0.1.0; see the \ref project-version "project version note" below.

## Where to start

| If you want to... | Read |
|---|---|
| Transform a vector once, with no setup | \ref simple.hpp "simple.hpp" (\ref Spectrum::forward, \ref Spectrum::inverse) |
| Reuse a plan for many transforms of one length | \ref Spectrum::FFTPlan |
| Transform real data at half the cost | \ref Spectrum::RealFFTPlan |
| Transform grids (2D, 3D) | \ref Spectrum::FFTPlanND and \ref Spectrum::RealFFTPlanND |
| Remove noise from a signal | \ref Spectrum::FilterPlan and \ref Spectrum::filter_real |
| Clean a grayscale image | \ref Spectrum::FilterPlan2D and \ref Spectrum::filter_real_2d |
| Filter a stream in blocks | \ref Spectrum::StreamFilter |
| Know how the algorithms work | \subpage algorithms |
| Know what is planned or still open | \subpage md_todo |
| See the layers and the ABI rules | \subpage md_docs_2architecture |
| See the research history | \subpage md_docs_2roadmap |

## What the library computes

The forward transform of a sequence \f$x_n\f$ of length \f$N\f$ is

\f[
X_k = \sum_{n=0}^{N-1} x_n \, e^{-2\pi i \, k n / N}, \qquad k = 0, \ldots, N-1,
\f]

and the inverse transform uses the opposite sign in the exponent. The normalization
(none, \f$1/N\f$ on one direction, or \f$1/\sqrt{N}\f$ on both) is a parameter of the
plan; see \ref Spectrum::Normalization. The definitions and the algorithm selection rules
are in \subpage algorithms.

## How a filter works

A filter keeps or attenuates spectrum bins. The pipeline is: optional edge padding, forward
transform, multiplication of each bin by a gain in \f$[0, 1]\f$, inverse transform, and
cropping back to the input length.

\dot
digraph filter_pipeline {
    rankdir=LR;
    node [shape=box, style="rounded,filled", fontname="Helvetica", fontsize=10, fillcolor="#eef4fb", color="#4a6fa5"];
    edge [fontname="Helvetica", fontsize=9, color="#555555"];

    in    [label="input record\nx[0..N-1]", fillcolor="#ffffff"];
    pad   [label="edge padding\nPeriodic | Zero | Reflect"];
    fwd   [label="forward FFT\nX[k]"];
    mask  [label="spectral mask\nG[k] in [0,1]"];
    inv   [label="inverse FFT\ny[0..M-1]"];
    crop  [label="crop to N\ny[0..N-1]", fillcolor="#ffffff"];

    in -> pad -> fwd -> mask -> inv -> crop;
}
\enddot

The mask \f$G_k\f$ depends on the frequency \f$f_k\f$ of bin \f$k\f$ and on the cutoffs. A
brick-wall mask (transition width zero) gives sharp edges and therefore ringing. A
raised-cosine transition band of width \f$\Delta f\f$ replaces each step by a smooth edge.
Both cases, the leakage of non-integer frequencies, and the seam created by the periodic
assumption are explained in \subpage algorithms.

## Project version {#project-version}

The version printed in this manual, 1.0.0, is the one requested for the published
documentation. The source tree still declares 0.1.0 in `CMakeLists.txt`
(`project(FFT VERSION 0.1.0 ...)`) and in `include/fft/version.hpp`. The two must be
aligned before the release tag is cut. Until then the library's own version and this
manual's version differ.

## Building and testing

The build, the test suite, the sanitizer jobs and the Clang-Tidy checks are described in
the README. In short: CMake 3.25 or later, a C++20 compiler, and `ctest` for the
tests. The README page is linked from the sidebar as **README**.

## Repository layout

- `include/fft/`: public headers. Every entity documented here lives in this folder.
- `src/`: implementation of the plans and of the algorithms. The source browser links
  each function to its listing.
- `tests/`: unit, extension and stress tests.
- `examples/`: small programs that compile against the library.
- `docs/`: architecture notes and the roadmap. The `docs/doxygen/` folder holds this
  manual's pages, the Doxyfile and the diagram sources.
- `benchmarks/`: a timing tool, built only with `FFT_BUILD_BENCHMARKS=ON`.

## External references

- J. W. Cooley and J. W. Tukey, "An algorithm for the machine calculation of complex Fourier
  series", *Mathematics of Computation* 19(90), 1965,
  [doi:10.1090/S0025-5718-1965-0178586-1](https://doi.org/10.1090/S0025-5718-1965-0178586-1).
  The origin of the mixed-radix and radix-2 algorithms.
- L. I. Bluestein, "A linear filtering approach to the computation of discrete Fourier
  transform", *IEEE Transactions on Audio and Electroacoustics* 18(4), 1970,
  [doi:10.1109/TAU.1970.1162132](https://doi.org/10.1109/TAU.1970.1162132).
  The chirp-z method used for lengths with large prime factors.
- C. M. Rader, "Discrete Fourier transforms when the number of data samples is prime",
  *Proceedings of the IEEE* 56(6), 1968. The method for prime lengths, see
  \subpage algorithms.
- F. J. Harris, "On the use of windows for harmonic analysis with the discrete Fourier
  transform", *Proceedings of the IEEE* 66(1), 1978,
  [doi:10.1109/PROC.1978.10837](https://doi.org/10.1109/PROC.1978.10837).
  Window functions and their spectral leakage.
