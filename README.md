# Spectrum++

<p align="center">

  ![Spectrum++ logo](docs/assets/spectrum-logo.png)

</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-green" alt="License: MIT"></a>
  <a href="https://en.cppreference.com/w/cpp/20"><img src="https://img.shields.io/badge/C%2B%2B-20-blue?logo=cplusplus" alt="C++20"></a>
  <a href="#status"><img src="https://img.shields.io/badge/status-early%20development-orange" alt="Status: early development"></a>
  <a href="CMakeLists.txt"><img src="https://img.shields.io/badge/version-1.0.0-blue" alt="Version 1.0.0"></a>
  <a href="https://github.com/ClaudeTO80/Spectrum-/actions/workflows/ci.yml"><img src="https://github.com/ClaudeTO80/Spectrum-/actions/workflows/ci.yml/badge.svg" alt="CI: tests passing"></a>
  <a href="https://codecov.io/gh/ClaudeTO80/Spectrum-"><img src="https://codecov.io/gh/ClaudeTO80/Spectrum-/graph/badge.svg" alt="Test coverage"></a>
</p>

**Documentation:** https://claudeto80.github.io/Spectrum-/

A standalone C++20 Fourier transform library, published under the `Spectrum` namespace. The current release implements
complex one-dimensional transforms in single and double precision, with an
architecture prepared for 2D and 3D transforms.

## Status

**Early development (1.0.0).**

Implemented:

- Complex 1D forward and inverse transforms, `float` and `double`.
- Real-to-complex and complex-to-real transforms, returning the N/2+1 non-redundant bins.
- Algorithms selected by length: radix-4, radix-2, mixed-radix, Bluestein, Rader,
  and a direct DFT for small primes (see [Algorithms](#algorithms)).
- A basic one-call API and an advanced plan-based API.
- Caller-owned workspaces for allocation-free execution.
- Batch execution, sequential or on several threads.
- Multidimensional complex transforms, ranks 1 to 3 (and any rank in the template).
- Real-to-complex transforms in 1D and N-D, which store the non-redundant half of the spectrum.
- In-place transforms in 1D and N-D.
- Transition bands in the filters, to reduce the ringing of brick-wall masks.
- Edge modes for the filters (zero and reflection padding), to reduce the errors at the ends
  of the record, and reusable `FilterPlan` / `FilterPlan2D` objects for repeated filtering.
- `StreamFilter`: block-wise (streaming) causal FIR filtering by overlap-add, designed from
  the same masks.

Not yet implemented: explicit SIMD kernels (see the roadmap for the evaluation). See [docs/roadmap.md](docs/roadmap.md).

## Usage

### Basic API

```cpp
#include <fft/fft.hpp>

#include <complex>
#include <vector>

int main() {
    std::vector<std::complex<double>> x = {{1.0, 0.0}, {2.0, 0.0}, {3.0, 0.0}, {4.0, 0.0}};
    auto X = Spectrum::forward(x);   // forward transform, unscaled
    auto y = Spectrum::inverse(X);   // inverse transform, divided by N; y == x up to rounding
}
```

Both functions accept a `std::vector` or a `std::span` of `std::complex<float>` or
`std::complex<double>`. Each call builds a plan internally, so use the advanced API
when the same length is transformed repeatedly.

### Advanced API

Use an explicit plan to choose a normalization, reuse the plan across calls, or
provide your own scratch memory:

```cpp
#include <fft/fft.hpp>

#include <complex>
#include <vector>

int main() {
    const std::size_t n = 360;
    Spectrum::FFTPlan<float> plan(n, Spectrum::Normalization::Ortho);   // unitary scaling

    std::vector<std::complex<float>> in(n), out(n);
    Spectrum::Workspace<float> ws(plan.workspace_size());          // scratch, reusable

    plan.execute(Spectrum::Direction::Forward, in.data(), out.data(), ws);
}
```

Normalization options:

| Value | Forward | Inverse |
|-------|---------|---------|
| `None` | no scaling | no scaling |
| `Forward` | divide by N | no scaling |
| `Inverse` (default) | no scaling | divide by N |
| `Ortho` | divide by √N | divide by √N |

Input and output buffers must not overlap, except in `execute_inplace`, which takes one
buffer and overwrites it. That overload copies the input to scratch memory first:
the overload without a workspace allocates `size() + workspace_size()` elements on each
call, and the overload with a `Workspace` reuses that memory.

### Batch execution

`execute_batch` runs many transforms of the same length, reading and writing at a
fixed element distance. The sequential overload reuses one workspace. The threaded
overload splits the batch into blocks, one per thread, each with its own workspace:

```cpp
#include <fft/fft.hpp>

#include <complex>
#include <vector>

int main() {
    const std::size_t n = 1024, count = 256;
    std::vector<std::complex<double>> in(n * count, {1.0, 0.0}), out(n * count);
    Spectrum::FFTPlan<double> plan(n);
    Spectrum::Workspace<double> ws;
    plan.execute_batch(Spectrum::Direction::Forward, in.data(), out.data(), count, n, n, ws);
    plan.execute_batch(Spectrum::Direction::Forward, in.data(), out.data(), count, n, n, 0u);  // hardware threads
}
```

Output transforms must not overlap (`out_distance >= size()` when `count > 1`), and the
input and output extents must not overlap. The plan is immutable, so threads share it.
The library links `Threads` on both targets. On 2 cores, two threads gave speedups from
1.2 to 2.1 on batches of 1000 to 4096 points (double, shared VM; the spread is run-to-run noise).

### Multidimensional transforms

`Spectrum::FFTPlanND<T, Rank>` transforms a row-major grid of any rank. Each axis is a
1D transform, and the normalization is applied once over all elements. Explicit
instantiations exist for ranks 1, 2 and 3, and both precisions.

`Spectrum::RealFFTPlanND<T, Rank>` transforms a real grid. The spectrum has the same rank,
with the last extent replaced by `N/2 + 1`; the other bins follow from Hermitian symmetry.
The transform is separable: each row is transformed with a real 1D plan, then the other
axes with complex 1D transforms on the halved grid. The result equals the first half of
`FFTPlanND` on the same grid, and costs about half the time and memory. The simple API
offers `forward_real_2d` and `inverse_real_2d` for 2D planes.

```cpp
Spectrum::RealFFTPlanND<double, 2> plan(Spectrum::Shape<2>({rows, cols}));
std::vector<double> plane(rows * cols);                 // real input
std::vector<std::complex<double>> half(plan.spectrum_size());
plan.execute_forward(plane.data(), half.data());        // rows x (cols/2 + 1) bins
```

```cpp
#include <fft/fft.hpp>

#include <complex>
#include <vector>

int main() {
    const std::size_t rows = 64, cols = 48;
    std::vector<std::complex<double>> img(rows * cols, {1.0, 0.0});
    Spectrum::FFTPlanND<double, 2> plan(Spectrum::Shape<2>({rows, cols}));
    plan.execute_inplace(Spectrum::Direction::Forward, img.data());  // DC is rows*cols
    plan.execute_inplace(Spectrum::Direction::Inverse, img.data());  // back to ones
}
```

The simple API provides `forward_2d`, `inverse_2d`, `forward_3d` and `inverse_3d`.
Measured (double, shared 2-core VM, five alternating runs): a 2D 1024x1024 transform
takes 16 to 22 ns per element with the blocked line gather (8 adjacent strided lines
per pass), against 24 to 32 ns per element for the one-line-at-a-time gather. For 3D
64x64x64 the blocked gather is about 10% faster by median (19 against 21 ns per element,
thirteen alternating runs in total), with heavy noise on this VM.

### Real transforms

A real sequence has a Hermitian spectrum, so only the `N/2 + 1` bins `X[0] … X[N/2]`
are returned. The basic API provides this directly:

```cpp
#include <fft/fft.hpp>

#include <iostream>
#include <vector>

int main() {
    std::vector<double> signal(1000, 1.0);
    auto spectrum = Spectrum::forward_real(signal);      // 501 complex bins
    auto back = Spectrum::inverse_real(spectrum, 1000);  // equals signal
    std::cout << spectrum.size() << ' ' << back[0] << '\n';
}
```

The advanced API is `Spectrum::RealFFTPlan<T>`, with `execute_forward(const T*, complex<T>*)`
and `execute_inverse(const complex<T>*, T*)`, and the same workspace overloads as
`FFTPlan`. For even N it packs the input into an N/2-point complex transform, which
costs about half of a complex transform of length N. For odd N it runs a full-length
complex transform. The imaginary parts of the DC and Nyquist bins are ignored by
the inverse.

### Frequency axes

`frequency.hpp` gives the frequency of each DFT bin, from the number of samples and either
the sampling rate or the duration of the time window. Bin `k` is at `k * fs / N`; the complex
axis follows transform order, so the upper half holds negative frequencies (as
`numpy.fft.fftfreq`). With a time window of duration `T`, the samples are taken at `k * T / N`,
so `fs = N / T` and the spacing is `1 / T`.

```cpp
#include <fft/fft.hpp>

auto f  = Spectrum::fft_frequencies_from_sample_rate<double>(8, 8.0);  // 0,1,2,3,-4,-3,-2,-1
auto r  = Spectrum::rfft_frequencies_from_duration<double>(1000, 2.0); // 501 bins, 0 .. 250 Hz
```

Use the `rfft_` functions for the output of `forward_real()`, which has `N/2 + 1` bins.

### Filtering

`Spectrum::filter_real` cleans a real signal in the frequency domain: forward transform,
spectral mask, inverse transform. Cutoffs are given in the same unit as the sample rate
(for example Hz). Bin `k` corresponds to frequency `k * fs / N`.

```cpp
#include <fft/fft.hpp>

#include <cmath>
#include <numbers>
#include <vector>

int main() {
    constexpr double fs = 1000.0;
    std::vector<double> noisy(1000);
    for (std::size_t i = 0; i < noisy.size(); ++i) {
        const double t = static_cast<double>(i) / fs;
        noisy[i] = std::sin(2 * std::numbers::pi * 50 * t)    // wanted 50 Hz tone
                 + 0.3 * std::sin(2 * std::numbers::pi * 400 * t); // 400 Hz interference
    }
    // Keep f <= 100 Hz: removes the 400 Hz interference.
    auto clean = Spectrum::filter_real(noisy, fs, Spectrum::FilterType::LowPass, 100.0);
}
```

The mask types are `LowPass` (keeps `f <= cutoff_low`), `HighPass` (keeps `f > cutoff_low`),
`BandPass` (keeps `cutoff_low <= f <= cutoff_high`) and `BandStop` (its complement).
A low-pass and a high-pass with the same cutoff sum to the input. A tone whose frequency
equals the cutoff exactly is kept by the low-pass and removed by the high-pass: the cutoff
comparison has a tolerance of 16 units of machine epsilon times fs/2, which absorbs the
rounding of the bin frequencies `k * fs / N`. Before that tolerance, a cutoff on a bin
frequency could drop the bin for some combinations of fs and N (76 of 3899 double
cases and 116 of 3899 float cases in a scan).

With the default `transition = 0` the mask is brick-wall, so a sinusoid that does not
complete an integer number of cycles over the record leaks into neighbouring bins, and
sharp cutoffs produce ringing. A tone with an integer number of cycles over the record
is separated exactly.

The optional `transition` argument replaces each step with a raised-cosine edge of that
total width, centred on the cutoff. The gain falls smoothly from 1 to 0 across it, and
is 0.5 at the cutoff itself. Low-pass and high-pass with the same transition still sum to
the input. The argument is accepted by `filter_real` (in the cutoffs' unit) and by
`filter_real_2d` (in cycles per pixel).

```cpp
// 60 Hz transition centred on 100 Hz
auto soft = Spectrum::filter_real(noisy, fs, Spectrum::FilterType::LowPass, 100.0, 0.0, 60.0);
```

Measured on a rectangular pulse of 400 samples at fs = 1000 Hz, low-pass at 100 Hz:
the peak of the output is 1.0867 with the brick-wall mask and 1.078 with a 60 Hz
transition. The reduction is real but modest: the peak still overshoots by about 8%.
A 100 Hz tone with an integer number of cycles, low-passed at a 100 Hz cutoff with a
20 Hz transition, comes out at amplitude 0.5 (error below 10⁻⁹), as the gain at the cutoff
predicts.

### Choosing the transition width

The transition band is centred on the cutoff. A LowPass with cutoff `c` and width `W` keeps
frequencies below `c - W/2` and removes those above `c + W/2`; between the two the gain falls
from 1 to 0. A tone inside that band is attenuated only partly. For example, with `c = 100`
and `W = 16`, a 104 Hz tone lies in the transition (92–108 Hz) and is not removed.

Measured at N = 1000, fs = 1000 Hz (bin width 1 Hz), double precision, periodic edges,
LowPass at 100 Hz. The errors are taken over the interior, leaving out 150 samples at each
end:

| width W (Hz = bins) | 47.3 Hz error (passband) | 300.5 Hz residual (stopband) |
| ------------------- | ------------------------ | ---------------------------- |
| 0 (brick-wall)      | 5.6e-3                   | 1.8e-3                       |
| 2                   | 5.0e-3                   | 1.6e-3                       |
| 4                   | 3.8e-3                   | 1.2e-3                       |
| 8                   | 8.7e-4                   | 2.7e-4                       |
| 16                  | 1.3e-4                   | 4.1e-5                       |
| 32                  | 5.9e-5                   | 1.7e-5                       |
| 64                  | 1.9e-5                   | 4.1e-6                       |

The 47.3 Hz and 300.5 Hz tones have a non-integer number of cycles over the record, so
they leak with a brick-wall mask. A width of 8 bins reduces that leakage about sixfold and
16 bins about fortyfold in this test. Two limits:

- A wider transition does not remove the overshoot of a step edge. In the pulse measurement
  above, 64 Hz only lowers the overshoot from 8.6% to 7.7%.
- These numbers are for one N and one cutoff. Check them on your own signal length and
  sampling rate.

```cpp
// Keep 47 Hz and reject 300 Hz. Passband ends at 90 Hz, stopband starts at 110 Hz.
auto clean = Spectrum::filter_real(x, 1000.0, Spectrum::FilterType::LowPass, 100.0, 0.0, 20.0);
```

For 2D planes (row-major, grayscale images), `Spectrum::filter_real_2d` applies the same
four masks with a radial frequency in cycles per pixel. The cutoffs lie in `[0, sqrt(0.5)]`,
the largest radius of the spectrum. It uses the real 2D transform and masks only the
non-redundant half of the spectrum, which is exact for a radial mask.

### Edge effects and edge modes

The transform treats the record as periodic. When the first and last samples differ, the
seam between them is a discontinuity that spreads over the whole spectrum, and the output
shows large errors at both ends. The `EdgeMode` argument (last parameter of `filter_real`
and `filter_real_2d`) controls how the record is extended before filtering:

| `EdgeMode`           | Extension                          | Transform length | Notes |
| -------------------- | ---------------------------------- | ---------------- | ----- |
| `Periodic` (default) | none                               | N                | Exact for an integer number of cycles; output unchanged from earlier versions. |
| `Zero`               | zeros, N/2 per side                | about 2N         | Removes the seam, but a non-zero edge becomes a step. |
| `Reflect`            | whole-sample symmetric, N/2 per side | about 2N       | Keeps the signal continuous at the seam. |

Measured on a double-precision 1D signal, N = 1000, fs = 1000, low-pass at 100 Maximum
absolute error over the first and last 50 samples (the amplitude of the input is 1):

| Signal                       | Periodic | Reflect  | Zero   |
| ---------------------------- | -------- | -------- | ------ |
| sin, 47.3 Hz (non-integer cycles) | 0.586 | 0.317 | 0.397 |
| ramp `t / N`                 | 0.400    | 0.001    | 0.400  |
| 1 + 0.5 sin, 47.3 Hz         | 0.293    | 0.158    | 0.599  |
| sin, 47.3 Hz, low-pass at 60 Hz | 0.852 | 0.670    | 0.437  |

Reflection is the strongest choice for signals with a trend or an offset. For an
oscillating signal the reduction is smaller, and `Zero` can be the better of the two, as
the last row shows. Padding does not remove leakage inside the band: a tone that is kept
can still lose energy above the cutoff, and that effect remains with any edge mode. In
2D, reflection reduced the error at the top and bottom rows of a vertical sinusoid from
0.258 to 0.192.

```cpp
auto clean = Spectrum::filter_real(noisy, fs, Spectrum::FilterType::LowPass, 100.0,
                                   0.0, 0.0, Spectrum::EdgeMode::Reflect);
```

The padded transform is about 2.7 times slower than the periodic one (measured at N = 4096:
125-135 µs against 46-50 µs with a reused plan).

### Reusable filter plans

`filter_real` and `filter_real_2d` build a plan on every call. To filter many records of the
same length (or planes of the same size), build the plan once. The plan holds the transform
and the precomputed mask, and is immutable, so threads can share it. Each call still needs
its own input and output buffers, and a `Workspace` per thread.

```cpp
Spectrum::FilterPlan<double> plan(1000, 1000.0, Spectrum::FilterType::LowPass, 100.0,
                                  0.0, 0.0, Spectrum::EdgeMode::Reflect);
auto ws = plan.make_workspace();              // sizes every buffer for this plan
std::vector<double> out(plan.size());
for (const auto& record : records)            // each of size 1000
    plan.execute(record, std::span<double>(out), ws);   // no heap allocation
```

Measured at N = 4096, periodic, double precision: about 110 µs per call with the one-shot
`filter_real` against about 46 µs per call with a reused `FilterPlan` (the periodic
transform, the mask and the output buffer are the same in both). The one-shot function
is unchanged within noise. The workspace overload of `execute()` performs no heap allocation
once the workspace is sized (`make_workspace()` does this): the transform scratch, the spectrum
and, with padding, the padded record all live in the `Workspace`. The one-argument
`execute(span)` allocates the workspace and the output on each call.
`FilterPlan` also has `execute_batch(in, out, count, ws)` for `count` consecutive records of
`size()` samples each. It reuses one workspace, runs the records in order on the calling thread,
and gives the same bits as calling `execute` on each record.
`FilterPlan2D` has the same interface for planes.

### Streaming filter

`filter_real` needs the whole record. For a signal that arrives in blocks, `StreamFilter`
applies a causal FIR filter by overlap-add. The filter is designed from the same mask (with
its transition band), sampled on a fine grid, windowed and delayed so that it is causal.
The window is Hann by default; `FirWindow::Kaiser` with a shape parameter `beta` is the other choice:

```cpp
Spectrum::StreamFilter<double> sf(fs, Spectrum::FilterType::LowPass, 100.0, 0.0, 0.0,
                                  255 /* taps, odd */, 0 /* block: taps */);
std::vector<double> out;
for (const auto& chunk : chunks) {                 // arbitrary chunk sizes
    auto y = sf.process(chunk);                    // completed output samples
    out.insert(out.end(), y.begin(), y.end());
}
auto rest = sf.flush();                            // total length N + taps - 1
out.insert(out.end(), rest.begin(), rest.end());
```

What to know before using it:

Designing by attenuation: `StreamFilter::kaiser_beta(A)` and `StreamFilter::kaiser_taps(A,
transition, fs)` give the Kaiser parameters for a stop-band attenuation `A` in dB (Kaiser's
empirical formulas), so the filter can be sized from a specification instead of by trial:

```cpp
const double A = 60.0, tr = 40.0;                  // dB, transition width in Hz
const std::size_t taps = Spectrum::StreamFilter<double>::kaiser_taps(A, tr, fs);   // 91
const double beta = Spectrum::StreamFilter<double>::kaiser_beta(A);                // 5.653
Spectrum::StreamFilter<double> sf(fs, Spectrum::FilterType::LowPass, 100.0, 0.0, tr,
                                  taps, 0, false, Spectrum::FirWindow::Kaiser, beta);
```

Measured with these settings (fs = 1000 Hz, low-pass at 100 Hz, transition 40 Hz): the
attenuation beyond 140 Hz is -66 dB for `A = 40`, -91 dB for `A = 60` and -118 dB for `A = 80`,
so the formula is conservative for this mask. The target is reached only past the
mask's stop edge plus the window's own spread: for `A = 60` the attenuation is -50 dB at 130 Hz,
-72 dB at 135 Hz and below -90 dB from 140 Hz on, so the stop band should start at about
cutoff + transition + 20 Hz in this example. The window does not reduce the step ringing: with
the same number of taps, the overshoot on a unit step is 8.2% for Hann and 8.2% for Kaiser
(beta 10, 255 taps), and it depends on the mask's transition width: 8.2% at 40 Hz, 6.3% at
100 Hz, 0.4% at 200 Hz.

- **It is not `filter_real`.** A brick-wall mask has an infinitely long impulse response, so a
  block-wise filter must truncate it. The result differs from `filter_real` on the same data
  by the truncation and window effects, which shrink as `taps` grows. For a whole record, use
  `filter_real` (FFT mask) or `filter_record` below (FIR, zero-phase output).
- **Delay.** By default the output is delayed by `delay() = (taps - 1) / 2` samples relative
  to an ideal zero-phase filter: `out[i + delay()]` corresponds to the input at `i`. The
  stream then yields `N + taps - 1` samples in total.
- **Aligned output.** Pass `aligned = true` as the last constructor argument and the output
  sample `n` is the response centred on input sample `n`, so no delay has to be compensated.
  The price is a latency of `delay()` samples: output `n` is complete only when input
  `n + delay()` has arrived. The stream then yields `N + delay()` samples in total, and the
  last `delay()` of them are the response tail after the last input (zero after the end). The
  samples for the record itself equal `filter_record(x, EdgeMode::Zero)` for any chunking, which
  the test suite checks.
- **Output in blocks.** `process` returns only the complete blocks, so a call may return fewer
  samples than it received. `flush` ends the stream, returns the rest, and resets the filter.
- **Not thread-safe.** One object per stream.

### Whole records: `filter_record`

`StreamFilter::filter_record(x, edge)` filters a finite record with the same FIR. It returns
`N` samples aligned with the input, so no delay has to be compensated, and it extends the
record by `taps - 1` samples on each side with the same `EdgeMode` values as `filter_real`.
It resets the stream, so do not call it between `process` and `flush` of a live stream.

Checked against the direct sum with zero extension (largest difference below 1e-12), and an
impulse comes out peaked at its own position.

Compared with `FilterPlan` (nominal 20 Hz transition, N = 1000, fs = 1000 Hz, low-pass at
100 Hz, sin at 47.3 Hz; errors over the first and last 100 samples and over the interior
150 to 850):

| Method                 | Start, Reflect | End, Reflect | Interior |
| ---------------------- | -------------- | ------------ | -------- |
| `FilterPlan`           | 0.318          | 5.4e-3       | 1.2e-4   |
| `filter_record`        | 0.320          | 5.4e-3       | 2.6e-7   |

The error at the record ends is the same for both paths with the same edge mode. Block-wise
processing does not remove it: the overlap-add removes the wrap-around between blocks, but
the record boundaries are still boundaries. The interior error is smaller with the FIR for
this tone. That is one tone at one length, not a general result.

Verified against the direct convolution with the same taps, for taps 3, 31 and 255 and block
sizes 17, 64 and the default, with random chunking of the input: the largest difference is
about 1e-15 (double). That check found a bug, which is fixed: when the block is shorter than
the filter, the overlap has to be accumulated over several blocks. In the frequency response
(taps = 255, fs = 1000 Hz, low-pass at 100 Hz) a 90 Hz tone keeps its amplitude within 0.1%,
and a 300 Hz tone is attenuated by about 130 dB. A 30 Hz tone is aligned with the input after
the delay to about 7e-6. The timing is 0.9 ms for 44100 samples with 255 taps, in double
precision, on this machine.

### Examples

- `examples/core_example.cpp`: forward and inverse transform in one call each.
- `examples/advanced_example.cpp`: explicit plan, normalization and workspace.
- `examples/filter_edges.cpp`: a ramp low-pass filtered with each edge mode, and a reused
  `FilterPlan`. Shows the error at the record ends that `EdgeMode::Reflect` removes.
- `examples/stream_filter.cpp`: `StreamFilter` fed in chunks, with the delay compensated.
- `examples/image_clean.cpp`: image cleaning with `filter_real_2d` (below).

Build them with `-DFFT_BUILD_EXAMPLES=ON`. The values they print match the measurements
reported in the sections above.

### Image cleaning

`examples/image_clean.cpp` loads an image with stb, filters each colour channel with
`filter_real_2d` in single precision and saves the result. Alpha channels are left unchanged.

```sh
fft_image_clean noisy.png cleaned.png lowpass 0.1
fft_image_clean photo.jpg  out.png     bandstop 0.2 0.4
fft_image_clean scan16.png cleaned.pfm lowpass 0.1 --transition 0.02
```

Input: PNG (8 and 16 bit), JPEG, BMP, TGA, GIF, PSD, PIC, PNM and HDR. 16-bit files are
read with `stbi_load_16` and converted to floats in [0, 1]. `stbi_loadf` is not used for
them, because it reduces 16-bit PNG to 8 bits.

Output, chosen by the extension:

| Extension | Samples | Notes |
|---|---|---|
| `.png`, `.jpg`, `.jpeg`, `.bmp` | 8-bit | clamped to [0, 1] and rounded to 256 levels |
| `.pfm` | 32-bit float | exact and unclamped; 1 or 3 channels |
| `.hdr` | RGBE | stb's Radiance writer keeps an 8-bit mantissa per channel |

stb has no 16-bit PNG writer, so 16-bit output is not offered. Use `.pfm` when the
precision matters.

Check: a 16-bit PNG with constant value 12345 passed through a low-pass comes out as
0.188372612–0.188372657 in the PFM, against 0.188372627 expected in float32 (error about
3·10⁻⁸, the rounding of the transform). Reading the same value at 8 bits would give
0.188235294.

stb is vendored in `3dParty/stb` with its provenance in `3dParty/README.md`. The library
itself does not depend on stb.

### Workspace

`plan.workspace_size()` reports the scratch elements that `execute()` needs:

- `0` for radix-2, radix-4, and the direct DFT;
- `size()` for mixed-radix;
- twice the convolution length for Bluestein and Rader.

`RealFFTPlan::workspace_size()` is twice the inner length plus the inner plan's scratch.

Pass a `Spectrum::Workspace` to reuse its memory across calls, and across plans, as long
as no two calls use it at the same time. A workspace holds three independent buffers: the
transform scratch (`data()`), the filter spectrum (`spectrum_data()`) and a real buffer for
edge-padded records (`real_data()`). Filter plans size all three; `Workspace` grows any
buffer that is too small. The three-argument transform `execute()` creates a temporary
workspace, so it allocates for the algorithms above.

### Thread safety

A plan is immutable after construction and can be shared between threads. Each
thread must use its own input and output buffers and its own `Workspace`.

## Algorithms

The planner selects an algorithm from the length alone:

| Length | Algorithm |
|--------|-----------|
| power of four (4, 16, 64, …) | radix-4 |
| other powers of two | radix-2 |
| prime p ≤ 64 | direct DFT |
| prime p > 64, with p−1 a power of two, p < 2³² | Rader |
| other prime p > 64 | Bluestein |
| composite with a prime factor above 64 | Bluestein |
| other composites | mixed-radix |

`plan.algorithm()` returns the selected algorithm. Real transforms of even length use
the table for N/2; odd lengths use it for N.

## Requirements

- CMake 3.25 or newer
- A C++20 compiler (GCC, Clang or MSVC)

## Build

```bash
cmake -S . -B build -DFFT_BUILD_SHARED=ON -DFFT_BUILD_STATIC=ON
cmake --build build --config Release
ctest --test-dir build -C Release --output-on-failure
cmake --install build --prefix install
```

### Tests

The test suite has five executables:

- `fft_core_tests`: correctness against reference DFTs for every algorithm, in 1D, 2D and
  3D, in both precisions. It covers normalization, Parseval, batch execution, the real
  transforms, real-valued input (Hermitian spectrum, real inverse), the filters, and
  argument validation.
- `fft_extension_tests`: in-place 1D transforms, real N-D transforms, the 2D real simple
  API, transition bands, edge modes, `FilterPlan` / `FilterPlan2D` (reuse, complement
  property with padding, invalid arguments), cutoffs on bin frequencies, and `StreamFilter`
  (equality with the direct convolution for several blocks and chunkings, frequency response,
  alignment, invalid arguments).
- `fft_image_tests`: PNG round trip through stb, and a low-pass filter applied to a noisy
  image (checks a PSNR gain of at least 6 dB).
- `fft_stress_tests`: large inputs (up to 2^20 points in 1D, 1024x1024 in 2D, 128^3 in 3D),
  with error metrics and timings. Built by default; configure with
  `-DFFT_BUILD_STRESS_TESTS=OFF` to skip it.
- `fft_filter_stress_tests`: low-pass filters on large 1D signals (up to 2^22 samples) and
  2D images (2048x1536). Built with the stress tests.

The stress tests take about 15 seconds in a Release build on the development machine.

### Continuous integration

The workflow in `.github/workflows/ci.yml` runs on every push and pull request:

- `build`: GCC and Clang on Linux, MSVC on Windows.
- `mingw`: MinGW-w64 GCC under MSYS2, on Windows.
- `sanitizers`: GCC and Clang with AddressSanitizer and UBSan, static library only.
- `static-analysis`: clang-tidy. The bugprone and performance checks block the job; the
  clang-analyzer and misc checks are advisory.
- `coverage`: gcovr report, uploaded to Codecov.

To run the sanitizer build locally:

```bash
cmake -S . -B build-asan -DCMAKE_BUILD_TYPE=Debug -DCMAKE_CXX_FLAGS="-fsanitize=address,undefined -fno-sanitize-recover=undefined -O1" -DCMAKE_EXE_LINKER_FLAGS="-fsanitize=address,undefined" -DFFT_BUILD_SHARED=OFF -DFFT_BUILD_EXAMPLES=OFF
cmake --build build-asan --parallel
ctest --test-dir build-asan --output-on-failure
```

To build the timing tool used for performance work:

```bash
cmake -S . -B build -DFFT_BUILD_BENCHMARKS=ON
cmake --build build --config Release
./build/fft_bench_plan 4096 200
```

Timings on shared machines vary by tens of percent between sessions. Compare
binaries only when they are run in alternation on the same machine.

## Consume from another CMake project

```cmake
find_package(FFT CONFIG REQUIRED)
target_link_libraries(my_app PRIVATE FFT::FFTStatic)
```

The exported target names are `FFT::FFTStatic` and `FFT::FFTShared`.

## Documentation

- [Developer manual (Doxygen, published on GitHub Pages)](https://claudeto80.github.io/Spectrum-/)
- [Architecture](docs/architecture.md)
- [Roadmap](docs/roadmap.md)
- [Open tasks](todo.md)

## License

MIT. See [LICENSE](https://github.com/ClaudeTO80/Spectrum-/blob/main/LICENSE).

<p align="center">

  ![Spectrum++ icon](docs/assets/spectrum-icon.png)

</p>
