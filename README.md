# Spectrum++

<p align="center">
  <img src="docs/assets/spectrum-logo.png" alt="Spectrum++ logo" width="520">
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-green" alt="License: MIT"></a>
  <a href="https://en.cppreference.com/w/cpp/20"><img src="https://img.shields.io/badge/C%2B%2B-20-blue?logo=cplusplus" alt="C++20"></a>
  <a href="#status"><img src="https://img.shields.io/badge/status-early%20development-orange" alt="Status: early development"></a>
  <a href="CMakeLists.txt"><img src="https://img.shields.io/badge/version-0.1.0-blue" alt="Version 0.1.0"></a>
  <a href="https://github.com/ClaudeTO80/Spectrum-/actions/workflows/ci.yml"><img src="https://github.com/ClaudeTO80/Spectrum-/actions/workflows/ci.yml/badge.svg" alt="CI: tests passing"></a>
  <a href="https://codecov.io/gh/ClaudeTO80/Spectrum-"><img src="https://codecov.io/gh/ClaudeTO80/Spectrum-/graph/badge.svg" alt="Test coverage"></a>
</p>

A standalone C++20 Fourier transform library, published under the `Spectrum` namespace. The current release implements
complex one-dimensional transforms in single and double precision, with an
architecture prepared for 2D and 3D transforms.

## Status

**Early development (0.1.0).**

Implemented:

- Complex 1D forward and inverse transforms, `float` and `double`.
- Real-to-complex and complex-to-real transforms, returning the N/2+1 non-redundant bins.
- Algorithms selected by length: radix-4, radix-2, mixed-radix, Bluestein, Rader,
  and a direct DFT for small primes (see [Algorithms](#algorithms)).
- A basic one-call API and an advanced plan-based API.
- Caller-owned workspaces for allocation-free execution.
- Batch execution, sequential or on several threads.
- Multidimensional complex transforms, ranks 1 to 3 (and any rank in the template).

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

Input and output buffers must not overlap. In-place execution is not supported yet.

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
A low-pass and a high-pass with the same cutoff sum to the input.

The mask is brick-wall, so a sinusoid that does not complete an integer number of cycles
over the record leaks into neighbouring bins, and sharp cutoffs produce ringing. A tone
with an integer number of cycles over the record is separated exactly.

For 2D planes (row-major, grayscale images), `Spectrum::filter_real_2d` applies the same
four masks with a radial frequency in cycles per pixel. The cutoffs lie in `[0, sqrt(0.5)]`,
the largest radius of the spectrum.

### Image cleaning

`examples/image_clean.cpp` loads an image with stb, filters each colour channel with
`filter_real_2d` and saves the result. Alpha channels are left unchanged.

```sh
fft_image_clean noisy.png cleaned.png lowpass 0.1
fft_image_clean photo.jpg  out.png     bandstop 0.2 0.4
```

The output format follows the extension (`.png`, `.jpg`/`.jpeg`, `.bmp`). stb is vendored
in `3dParty/stb` with its provenance in `3dParty/README.md`. The library itself does not
depend on stb.

### Workspace

`plan.workspace_size()` reports the scratch elements that `execute()` needs:

- `0` for radix-2, radix-4, and the direct DFT;
- `size()` for mixed-radix;
- twice the convolution length for Bluestein and Rader.

`RealFFTPlan::workspace_size()` is twice the inner length plus the inner plan's scratch.

Pass a `Spectrum::Workspace` to reuse its memory across calls, and across plans, as long
as no two calls use it at the same time. The three-argument `execute()` creates a
temporary workspace, so it allocates for the algorithms above.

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

The test suite has four executables:

- `fft_core_tests`: correctness against reference DFTs for every algorithm, in 1D, 2D and
  3D, in both precisions. It covers normalization, Parseval, batch execution, the real
  transforms, real-valued input (Hermitian spectrum, real inverse), the filters, and
  argument validation.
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

- [Architecture](docs/architecture.md)
- [Roadmap](docs/roadmap.md)
- [Open tasks](todo.md)

## License

MIT. See [LICENSE](LICENSE).

<p align="center">
  <img src="docs/assets/spectrum-icon.png" alt="Spectrum++ icon" width="96">
</p>
