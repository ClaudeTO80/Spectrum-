# Open tasks

Status as of 2026-12-03. The roadmap in [docs/roadmap.md](docs/roadmap.md) covers the
library's algorithmic work; this file tracks the items that are open right now.

## CI

- [ ] Run the `mingw` job on GitHub and fix what it reports. It has not been run yet, and
      there is no MinGW toolchain on the development machine.
- [ ] Run the `sanitizers` job with Clang. The local Clang install has no AddressSanitizer
      runtime, so this configuration has not been built.
- [ ] Review the two `clang-analyzer-core.DivideZero` reports in `src/fft_plan.cpp`
      (around lines 743 and 780). They look like false positives: the denominators are
      non-zero by construction. Confirm, or add a guard that makes the intent explicit.
- [ ] Decide whether `bugprone-easily-swappable-parameters` should block the static
      analysis job. It is excluded for now; it reports `powmod` and the mixed-radix
      helpers.
- [ ] Decide whether `misc-no-recursion` should be enabled. It is excluded because the
      mixed-radix and Bluestein paths recurse on purpose.
- [ ] Open a pull request for `ci/mingw-sanitizers-static-analysis` and merge it.

## Tests

- [ ] Decide whether 2D and 3D need a real-to-complex plan type. The library has
      `RealFFTPlan` for 1D only. For 2D and 3D, real input goes through `FFTPlanND`, which is
      verified by the tests but does not save work. This is a library feature, not a test.
- [ ] Reduce the cost of the reference DFT in `tests/test_stress.cpp` (`sampled_dft`). It
      uses `long double` trigonometry and is about a fifth of the stress-test run time. It
      does not change the reported library timings.
- [ ] Profile `fft_filter_stress_tests`. Only `fft_stress_tests` has been profiled so far.
- [ ] Profile at line level (for example with `valgrind --tool=callgrind`). gprof cannot
      separate inlined kernels inside `FFTPlan<double>::execute`.
- [ ] Find out why the 1D mixed-radix inverse is faster than the forward transform on the
      same length (1000000: forward about 178 ms, inverse about 116 ms). It may be a warm-up
      effect; this is not confirmed.

## Documentation

- [ ] Fix the garbled sentence in `docs/roadmap.md`, item 7 (SIMD): "MSVC build paths and an
      MSVC build" repeats itself.
- [ ] Keep this file and the roadmap in step when a task is finished.
