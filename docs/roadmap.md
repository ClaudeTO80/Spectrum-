# Roadmap

Status as of 1.0.0.

1. Core and build infrastructure: **done**
2. Direct DFT, radix-2 and radix-4 complex FFT: **done**
3. Mixed-radix: **done** (recursive, table-driven)
4. Bluestein: **done** (chirp-z, power-of-two convolution)
5. Rader: **done** for primes with p-1 a power of two. Composite p-1 was measured
   again after the symmetric odd-factor butterfly (double, forward, shared VM):
   Rader is correct (error about 1e-13) but 1.2 to 1.6 times slower than Bluestein
   for p from 67 to 4001, so the selection rule is unchanged
6. Real-to-complex and complex-to-real FFT: **done** (`RealFFTPlan`, packed
   N/2-point transform for even N, full-length complex transform for odd N)
7. SIMD and performance work: **in progress**.
   - Done: the first radix-2 stages (lengths 2 and 4) and the first radix-4 stage
     (length 4) no longer multiply by twiddles that equal 1 or ±i. Measured on
     double precision, shared VM: radix-2 lengths 5–16% faster (N=128: 0.73 to
     0.61 µs; N=512: 3.74 to 3.31 µs); radix-4 changes are within the ±5% noise.
   - Measured and not adopted: making the inverse direction a compile-time
     parameter of the radix kernels. Forward improved 5-7% at N=2048 and 8192, the
     inverse did not change, and the difference was within run-to-run noise.
   - Measured: cost per N*log2(N) rises about 55% from N=1024 (0.63 ns) to N=2^18
     and above (0.98 ns), in double precision, consistent with cache misses once
     data exceeds the L2 cache.
   - Measured and not adopted: a four-step prototype (N = R*C, column blocks of 8,
     tiled transpose, twiddles from a table). It is correct (relative error about
     5e-16), but 1.2-1.4 times slower than FFTPlan for N from 2^16 to 2^20. Removing
     the twiddle multiply saves only about 10%, so the cost is in the gathers and
     transposes. An estimate of the ceiling: at N=2^20 the gap to the in-cache rate
     is about 7 ms of the 20 ms total, so blocking could recover at most part of it.
   - Done: closed-form radix-3 and radix-5 butterflies in the mixed-radix path.
     Measured, double precision, forward, shared VM: 243 from 43 to 17 ns per
     element; 125 from 36 to 11; 625 from 46 to 13; 3125 from 57 to 16. Power-of-two
     lengths are unchanged. The generic length-p loop remains for other factors.
   - Done: symmetric butterfly for every odd factor (pairs a_j +/- a_(p-j)), about
     p(p-1) real products instead of 4p^2. Measured, double precision, forward,
     shared VM: 343 from 46 to 20 ns per element; 121 from 46 to 18; 2401 from 60 to
     27; 2197 from 79 to 27; 4004 from 75 to 34. Power-of-two lengths are unchanged.
     A first version with per-call tables was slower (zeroing local arrays per
     recursion node dominated); removing them was necessary.
   - Measured, mixed-radix cost split (forward, double, shared VM), by removing
     one part at a time in a scratch copy: the butterflies take 50-75% of the time
     (for N=1001, about 24 of 32 ns per element); data movement and recursion take
     20-35% (6-14 ns); the twiddle pass takes under 15% (about 5 ns at N=12000).
     Fusing the twiddle pass into the butterfly pass would remove one write and
     one read per level, an estimated gain of about 10%; not implemented.
   - Evaluated SIMD (not implemented). Host: AVX2 and AVX-512. (1) Compiler
     vectorization: -O3 -march=native gains 5-25% over -O2 on the current kernels.
     Now an opt-in CMake option, `FFT_NATIVE_OPTIMIZE` (OFF by default; GCC and Clang
     only). Measured on this VM, alternating runs, 3 repetitions each, best time:
     N=1000 19.4 to 16.3 us; N=1024 5.3 to 4.7 us; N=4096 31 to 28 us; N=65536 742 to
     690 us. The full test suite passes with the option on and off.
     (2) Split-array layout (re[], im[]) with the same radix-2 algorithm and
     contiguous stage twiddles, auto-vectorized: 1.2-1.4x slower than the current
     interleaved kernel at N=2048 and 8192. The likely cause is the first stages,
     whose inner loops are 1 to 4 elements long and do not vectorize (hypothesis,
     not profiled). A hand-written kernel would need x86 intrinsics, a NEON path,
     a scalar fallback and MSVC testing, for a bounded gain. Not pursued for now.
   - Pending: explicit SIMD kernels, only if vectorized across independent blocks
     is designed (the first stages need it), with a scalar fallback and MSVC build
     paths; this is a separate decision. Also pending: faster butterflies for
     large odd factors (the main remaining cost), and per-stage tables for the
     direct DFT
8. Batch execution and parallelism: **done** for a fixed length: `execute_batch` (sequential,
   reusing a workspace) and the threaded overload (blocks per thread, one workspace each). The
   library uses `std::thread` and stays C++20. Measured 1.2-2.1x with 2 threads on this VM.
   Tried TK4CPP::ThreadPool (C++23, from ClaudeTO80/TK4CPP, read-only) as an
   optional executor, one batch block per task: on large batches it matches
   std::thread (10.5 vs 10.1 ms for 1024 x 2048; 23.9 vs 24.1 ms for 4096 x 1024).
   On repeated small batches it is about twice as fast (0.016 vs 0.035 ms for 64 x 8),
   because the pool keeps its threads alive. The comparison is not like for like:
   std::thread creates threads on each call. Not added to the library, since the core
   stays C++20.
9. 2D and 3D extensions: **done** (`FFTPlanND<T, Rank>`, separable, one 1D plan per
   axis; simple API `forward_2d`, `inverse_2d`, `forward_3d`, `inverse_3d`). Strided
   axes gather 8 adjacent lines per pass (`kLineBlock`). On this VM, 2D 1024x1024 takes
   16-22 ns per element with blocking against 24-32 without (five alternating runs,
   faster in every pair). 3D 64x64x64 is about 10% faster by median (19 against 21 ns per
   element, thirteen alternating runs), within a noisy range. Block size and the 3D case are not tuned further.
10. Filters: edge handling and reusable plans: **done** for the offline (whole-record) case.
    - `EdgeMode::Zero` and `EdgeMode::Reflect` pad each axis by N/2 per side before
      filtering and crop the result (`filter_real`, `filter_real_2d`). Default is
      `Periodic`, so existing output is unchanged. Measured edge error (N=1000, low-pass
      100 Hz, sin 47.3 Hz): 0.586 periodic, 0.317 reflect, 0.397 zero. For a ramp: 0.400
      periodic, 0.001 reflect. For an oscillating signal the gain is smaller, and zero can
      be better. The padded transform costs about 2.7 times the periodic one.
    - `FilterPlan` and `FilterPlan2D` precompute the transform and the mask. Measured at
      N=4096, periodic, double: 110 us per call one-shot, 46 us per call with a reused plan.
    - Done: `StreamFilter`, a causal FIR with overlap-add, designed from the same mask
      (Hann window, delay (taps-1)/2). Checked against the direct convolution to about
      1e-15 for taps 3, 31, 255 and several block sizes and chunkings. It is an
      approximation of `filter_real`, not an identical result. Measured: 90 Hz tone within
      0.1% in the pass band, 300 Hz tone about 130 dB down, 0.9 ms per 44100 samples at
      255 taps.
    - Done: cutoff tolerance. A cutoff equal to a bin frequency kept or dropped the bin
      depending on rounding (76 of 3899 double, 116 of 3899 float cases). Now the masks
      use a tolerance of 16 eps fs/2, and the four masks remain exact complements.
    - Done: window choice for `StreamFilter`. `FirWindow::Kaiser` with `beta`, and
      `StreamFilter::kaiser_beta(A)` / `kaiser_taps(A, transition, fs)` for a stop-band
      attenuation `A` (Kaiser's formulas). The coefficients match sinc times the Kaiser window
      to about 5e-4 (grid sampling of the mask). The formula is conservative for the raised-cosine
      masks: beyond cutoff + transition, the measured attenuation is 25 dB or more above the target
      (fs 1000, cutoff 100, transition 40: -66, -91, -118 dB for 40, 60, 80 dB).
    - Measured, not adopted: a shorter edge padding. For `filter_real` with `EdgeMode::Reflect`
      the edge error (N = 1000, tone 47.3 Hz) does not fall with the pad length P: low-pass 100 Hz
      gives 0.27 to 0.32 for P from 8 to 500 (0.317 at N/2), and band-pass 40-55 Hz gives 0.6 to 0.9
      for every P. The leakage at the band edges, not the record edge, dominates the band-pass
      case, so the pad cannot follow the kernel length for brick masks. Keep N/2.
    - Measured, not adopted: the window as a fix for the step ringing. The overshoot on a unit
      step with the StreamFilter is 8.2% for Hann and 8.2% for Kaiser (beta 10) at 255 taps, and
      it depends on the mask's transition: 8.2% at 40 Hz, 6.3% at 100 Hz, 0.4% at 200 Hz. The
      ringing is set by how sharp the mask edge is, not by the window.
    - Done: `FilterPlan::execute_batch(in, out, count, ws)`: `count` consecutive records with one
      workspace, bit-identical to per-record `execute`. Threaded overload
      `execute_batch(in, out, count, threads)`: contiguous blocks, one workspace per thread, the
      first worker exception rethrown. Measured on this 2-core VM (N = 4096, 512 records,
      low-pass, double): 20.5 ms sequential, 10.5 ms with 2 threads (1.95x), 11.0 ms with 4
      threads (more threads than cores does not help).
    - Done: `FilterPlan2D::execute_batch` (sequential and threaded overloads), same design as the 1D
      one, for `count` planes of rows x cols. Measured on this 2-core VM (256 x 256, 64 planes,
      low-pass, double, best of 5): 59.1 ms sequential, 30.8 ms with 2 threads (1.92x), 31.5 ms
      with 4 threads. The threaded result equals the sequential one.
    - Not done: a window for `filter_real` itself (its mask is applied to the periodic record,
      not to a truncated kernel), and the Kaiser design for `filter_real` (see the leakage above).
11. Documentation and repository status: **done**, except the repository metadata.
    - Examples added: `filter_edges` (non-periodic signal with each edge mode, and plan
      reuse) and `stream_filter` (chunked input, delay compensation). Both built with
      `FFT_BUILD_EXAMPLES`, warnings clean; the output matches the measurements above.
    - CI: the `coverage` job of `main` runs and its "Upload to Codecov" step succeeds
      (run 47071965717 and the runs before it). The badge therefore points to real uploads.
      I cannot see the Codecov dashboard, so the percentage shown there is not verified here.
    - Not done: repository description and topics. The session's proxy refuses repository
      settings writes (HTTP 403). Suggested description and topics are in the note below.
      Suggested description: "Spectrum++: C++20 Fourier transforms (1D, 2D, 3D; real;
      Bluestein, Rader, mixed-radix) with frequency filters, edge modes, transition bands
      and streaming FIR." Suggested topics: fft, fourier-transform, signal-processing, cpp20,
      cmake, image-processing, dsp.
