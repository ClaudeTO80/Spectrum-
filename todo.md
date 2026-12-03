# Open tasks

Status as of 2026-12-03. The roadmap in [docs/roadmap.md](docs/roadmap.md) covers the
library's algorithmic work; this file tracks the work that is not on the roadmap.

## CI

- [x] `mingw` job: passes on GitHub (runs 47061564490 on `ci/mingw-sanitizers-static-analysis`
      and 47063826007 on `tests/real-valued-nd`).
- [x] `sanitizers` job with Clang: passes on GitHub, same runs. The local Clang has no
      AddressSanitizer runtime, so GitHub is the only place it has been built.
- [x] Review of the two `clang-analyzer-core.DivideZero` reports in `src/fft_plan.cpp`:
      false positives. The FFTPlan constructor rejects length 0 (line 700), so the divisions
      at lines 743 and 780 have a non-zero denominator. No code change.
- [x] `bugprone-easily-swappable-parameters`: stays excluded from the blocking step. It is a
      style check, and it reports parameters that are correctly ordered (for example
      `powmod`). Revisit only if the parameter lists are reordered for other reasons.
- [x] `misc-no-recursion`: stays excluded. The mixed-radix and Bluestein paths recurse on
      purpose, and the check would flag every one of them.
- [ ] Pull request #7 (`ci/mingw-sanitizers-static-analysis` into `main`) is open, not
      merged. Merge after review.

## Tests

- [x] Real-to-complex plans for 2D and 3D: already present as `RealFFTPlanND<T, Rank>`
      (`real_nd_plan.hpp`, ranks 1 to 3), checked against `FFTPlanND` in
      `check_real_nd` (`tests/test_extensions.cpp`). This entry was stale; closed 2026-12-03.
- [x] Reduce the cost of the reference DFT (`sampled_dft` in `tests/test_stress.cpp`). It now
      builds one twiddle table per axis instead of computing sine and cosine for each
      element. The bin errors match the previous values to within numerical noise. The
      stress run went from about 21 seconds to about 15 (single runs on a shared machine).
- [x] Profile `fft_filter_stress_tests` with gprof. The library dominates: about 53% in
      `FFTPlan<double>::execute` and about 15% in `mixed_radix_rec`. No reducible overhead
      is visible in the test code.
- [x] Line-level profile with callgrind (Bluestein, length 999983). About a third of the
      instructions are `std::complex` arithmetic inside `execute`. Sine and cosine account
      for about 31% of the instructions, but they run in the plan constructor, outside the
      timed execution. No library change: the result is a candidate for a future
      optimisation, not a bug.
- [x] 1D mixed-radix forward and inverse asymmetry: not reproducible. Over 25 alternating
      repetitions after warm-up, the medians are 110.7 ms forward and 111.7 ms inverse. In
      four fresh processes the first forward and first inverse calls showed no consistent
      difference. The earlier 178 ms and 116 ms came from single measurements and are
      treated as noise.

## Filters: review follow-ups (2026-12-03)

Ordered by importance. Measurements are in `docs/roadmap.md`, item 10.

- [x] Threaded overload of `FilterPlan::execute_batch`: one workspace per thread, blocks of
      records per thread, `std::thread`, C++20. Identical to the sequential overload (tests in
      `test_extensions.cpp`). 1.95 times faster with 2 threads on this 2-core VM.
- [ ] Butterfly for large odd factors and fusion of the twiddle pass into the butterfly pass.
      Open and deliberately not started: the estimated gain for the fusion is about 10%, so it
      needs a measurement cycle of its own, not a fast change.
- [ ] Repository description and topics: not set. The proxy refuses repository settings
      writes (`PATCH repos/...` and `PUT .../topics` return 403). To set them by hand, use the
      description and topics suggested in the commit message of this branch.
- [x] Kaiser design by attenuation: the formula is conservative for the raised-cosine masks.
      Checked by a one-sided test in `test_kaiser_and_batch` (`tests/test_extensions.cpp`).
- [x] Ringing on steps: the lever is the transition width of the mask, not the window (8.2%
      overshoot at 40 Hz, 0.4% at 200 Hz, for both Hann and Kaiser at equal taps). Recorded in
      `docs/roadmap.md`, item 10. No code change.
- [x] Edge padding: kept at N/2. A shorter pad does not reduce the band-pass error (0.6 to 0.9
      for every pad length), because the leakage is at the band edges, not at the record edge.
      Recorded in `docs/roadmap.md`, item 10. No code change.

## Documentation

- [x] Fixed the garbled sentence in `docs/roadmap.md`, item 7 (SIMD).
- [ ] Ongoing: keep this file and the roadmap in step when a task is finished.
