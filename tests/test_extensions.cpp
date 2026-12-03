// Tests for: in-place 1D transforms, real-to-complex N-D transforms,
// the 2D real simple API, and transition bands in the filters.

#include <fft/fft.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <limits>
#include <numbers>
#include <span>
#include <utility>
#include <vector>

namespace {

int g_failures = 0;

void report_failure(const char* expression, const char* file, int line) {
    std::cerr << file << ':' << line << ": check failed: " << expression << '\n';
    ++g_failures;
}

#define EXT_CHECK(cond)                                    \
    do {                                                   \
        if (!(cond)) report_failure(#cond, __FILE__, __LINE__); \
    } while (0)

/// Deterministic values in [-1, 1).
std::vector<double> real_input(std::size_t n, std::uint32_t seed) {
    std::vector<double> x(n);
    std::uint32_t state = seed;
    for (auto& v : x) {
        state = state * 1664525u + 1013904223u;
        v = static_cast<double>(state) / 2147483648.0 - 1.0;
    }
    return x;
}

double max_abs_diff(const std::vector<std::complex<double>>& a,
                    const std::vector<std::complex<double>>& b) {
    double m = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i)
        m = std::max(m, std::abs(a[i] - b[i]));
    return m;
}

double max_abs_diff(const std::vector<double>& a, const std::vector<double>& b) {
    double m = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i)
        m = std::max(m, std::abs(a[i] - b[i]));
    return m;
}

// ---------------------------------------------------------------------------
// 1. In-place 1D transforms
// ---------------------------------------------------------------------------

void test_inplace_1d() {
    // Lengths covering each algorithm: radix-2, radix-4, direct DFT, mixed-radix,
    // Bluestein (prime above 64) and Rader (prime above 64 with p-1 a power of two).
    const std::size_t lengths[] = {1, 2, 8, 16, 12, 60, 17, 97, 127, 257};
    for (const std::size_t n : lengths) {
        std::vector<std::complex<double>> x(n);
        const auto r = real_input(n, static_cast<std::uint32_t>(n) * 7u + 1u);
        const auto i = real_input(n, static_cast<std::uint32_t>(n) * 13u + 5u);
        for (std::size_t k = 0; k < n; ++k)
            x[k] = {r[k], i[k]};

        for (const auto dir : {Spectrum::Direction::Forward, Spectrum::Direction::Inverse}) {
            Spectrum::FFTPlan<double> plan(n);
            std::vector<std::complex<double>> out(n);
            plan.execute(dir, x.data(), out.data());

            std::vector<std::complex<double>> inplace = x;
            plan.execute_inplace(dir, inplace.data());
            EXT_CHECK(max_abs_diff(out, inplace) == 0.0);

            std::vector<std::complex<double>> with_ws = x;
            Spectrum::Workspace<double> ws;
            plan.execute_inplace(dir, with_ws.data(), ws);
            EXT_CHECK(max_abs_diff(out, with_ws) == 0.0);

            // Reusing the workspace must not change the result.
            std::vector<std::complex<double>> again = x;
            plan.execute_inplace(dir, again.data(), ws);
            EXT_CHECK(max_abs_diff(out, again) == 0.0);
        }
    }

    // Round trip in place, default normalization.
    std::vector<std::complex<double>> x(96);
    for (std::size_t k = 0; k < x.size(); ++k)
        x[k] = {std::sin(0.3 * k), std::cos(0.7 * k)};
    const auto original = x;
    Spectrum::FFTPlan<double> plan(96);
    plan.execute_inplace(Spectrum::Direction::Forward, x.data());
    plan.execute_inplace(Spectrum::Direction::Inverse, x.data());
    EXT_CHECK(max_abs_diff(x, original) < 1e-12);

    // Null buffers are rejected.
    bool caught = false;
    try {
        plan.execute_inplace(Spectrum::Direction::Forward, nullptr);
    } catch (const Spectrum::InvalidBufferException&) {
        caught = true;
    }
    EXT_CHECK(caught);
}

// ---------------------------------------------------------------------------
// 2. Real-to-complex N-D transforms
// ---------------------------------------------------------------------------

/// Complex embedding of a real grid, for comparison with the complex plan.
std::vector<std::complex<double>> embed(const std::vector<double>& x) {
    std::vector<std::complex<double>> c(x.size());
    for (std::size_t k = 0; k < x.size(); ++k)
        c[k] = {x[k], 0.0};
    return c;
}

/// Checks RealFFTPlanND against FFTPlanND for one grid shape.
template<std::size_t Rank>
void check_real_nd(const std::array<std::size_t, Rank>& dims, Spectrum::Normalization norm) {
    Spectrum::Shape<Rank> shape(dims);
    const std::size_t total = shape.element_count();
    const auto x = real_input(total, static_cast<std::uint32_t>(total) + 17u);

    Spectrum::RealFFTPlanND<double, Rank> real_plan(shape, norm);
    Spectrum::FFTPlanND<double, Rank> complex_plan(shape, norm);

    // Spectrum shape: last extent halved, rounded down, plus one.
    const auto sdims = real_plan.spectrum_shape().dimensions();
    for (std::size_t a = 0; a + 1 < Rank; ++a)
        EXT_CHECK(sdims[a] == dims[a]);
    EXT_CHECK(sdims[Rank - 1] == dims[Rank - 1] / 2 + 1);
    EXT_CHECK(real_plan.spectrum_size() == real_plan.spectrum_shape().element_count());

    // Forward: the stored half must equal the complex transform of the same real grid.
    std::vector<std::complex<double>> half(real_plan.spectrum_size());
    real_plan.execute_forward(x.data(), half.data());

    std::vector<std::complex<double>> full(total);
    complex_plan.execute(Spectrum::Direction::Forward, embed(x).data(), full.data());

    // Map each half-spectrum index to the full-spectrum index with the same multi-index.
    const std::size_t last = dims[Rank - 1];
    const std::size_t half_last = sdims[Rank - 1];
    double worst = 0.0;
    for (std::size_t h = 0; h < half.size(); ++h) {
        const std::size_t kl = h % half_last;
        std::size_t rest = h / half_last;
        std::size_t full_index = kl;
        std::size_t stride = last;
        for (std::size_t a = Rank - 1; a-- > 0;) {
            const std::size_t ka = rest % dims[a];
            rest /= dims[a];
            full_index += ka * stride;
            stride *= dims[a];
        }
        worst = std::max(worst, std::abs(half[h] - full[full_index]));
    }
    EXT_CHECK(worst < 1e-9);

    // Inverse: returns the input. With Normalization::None neither direction is scaled,
    // so the round trip returns total * input.
    const double round_trip_scale =
        (norm == Spectrum::Normalization::None) ? static_cast<double>(total) : 1.0;
    std::vector<double> expected(x);
    for (auto& v : expected)
        v *= round_trip_scale;

    std::vector<double> back(total);
    real_plan.execute_inverse(half.data(), back.data());
    EXT_CHECK(max_abs_diff(back, expected) < 1e-12 * round_trip_scale);

    // The workspace overloads give the same result, and a reused workspace works.
    Spectrum::Workspace<double> ws;
    std::vector<std::complex<double>> half_ws(real_plan.spectrum_size());
    real_plan.execute_forward(x.data(), half_ws.data(), ws);
    EXT_CHECK(max_abs_diff(half, half_ws) == 0.0);
    std::vector<double> back_ws(total);
    real_plan.execute_inverse(half.data(), back_ws.data(), ws);
    EXT_CHECK(max_abs_diff(back, back_ws) == 0.0);
}

void test_real_nd() {
    // Rank 1: the N-D plan must agree with RealFFTPlan.
    for (const std::size_t n : {8u, 9u, 16u, 31u}) {
        const auto x = real_input(n, static_cast<std::uint32_t>(n));
        Spectrum::RealFFTPlan<double> rp(n);
        Spectrum::RealFFTPlanND<double, 1> np(Spectrum::Shape<1>({n}));
        std::vector<std::complex<double>> a(rp.spectrum_size()), b(np.spectrum_size());
        rp.execute_forward(x.data(), a.data());
        np.execute_forward(x.data(), b.data());
        EXT_CHECK(max_abs_diff(a, b) < 1e-12);
    }

    // Rank 2 and 3, including odd last extents, prime extents and a unit extent.
    check_real_nd<2>({4, 6}, Spectrum::Normalization::Inverse);
    check_real_nd<2>({5, 7}, Spectrum::Normalization::Inverse);
    check_real_nd<2>({1, 8}, Spectrum::Normalization::Inverse);
    check_real_nd<2>({6, 1}, Spectrum::Normalization::Inverse);
    check_real_nd<2>({12, 20}, Spectrum::Normalization::Ortho);
    check_real_nd<2>({9, 16}, Spectrum::Normalization::Forward);
    check_real_nd<2>({7, 9}, Spectrum::Normalization::None);
    check_real_nd<3>({2, 3, 4}, Spectrum::Normalization::Inverse);
    check_real_nd<3>({3, 5, 6}, Spectrum::Normalization::Inverse);
    check_real_nd<3>({4, 4, 5}, Spectrum::Normalization::Ortho);

    // Errors: null buffers, overlapping buffers, moved-from plan.
    Spectrum::RealFFTPlanND<double, 2> plan(Spectrum::Shape<2>({4, 6}));
    std::vector<double> x(24, 1.0);
    std::vector<std::complex<double>> out(plan.spectrum_size());

    bool caught = false;
    try { plan.execute_forward(nullptr, out.data()); }
    catch (const Spectrum::InvalidBufferException&) { caught = true; }
    EXT_CHECK(caught);

    // The input and output of the forward transform may not share memory.
    caught = false;
    try {
        auto* as_complex = reinterpret_cast<std::complex<double>*>(x.data());
        plan.execute_forward(x.data(), as_complex);
    } catch (const Spectrum::InvalidBufferException&) { caught = true; }
    EXT_CHECK(caught);

    Spectrum::RealFFTPlanND<double, 2> moved(std::move(plan));
    caught = false;
    try { plan.execute_forward(x.data(), out.data()); }
    catch (const Spectrum::FFTException&) { caught = true; }
    EXT_CHECK(caught);
    EXT_CHECK(plan.size() == 0);
    EXT_CHECK(moved.size() == 24);
}

// ---------------------------------------------------------------------------
// 3. Simple 2D real API
// ---------------------------------------------------------------------------

void test_simple_real_2d() {
    const std::size_t rows = 6, cols = 9;
    const auto x = real_input(rows * cols, 99u);

    const auto half = Spectrum::forward_real_2d(std::span<const double>(x), rows, cols);
    EXT_CHECK(half.size() == rows * (cols / 2 + 1));

    // Agrees with the complex 2D transform on the same data.
    std::vector<std::complex<double>> c(x.begin(), x.end());
    const auto full = Spectrum::forward_2d(std::span<const std::complex<double>>(c), rows, cols);
    double worst = 0.0;
    for (std::size_t ky = 0; ky < rows; ++ky)
        for (std::size_t kx = 0; kx < cols / 2 + 1; ++kx)
            worst = std::max(worst, std::abs(half[ky * (cols / 2 + 1) + kx] - full[ky * cols + kx]));
    EXT_CHECK(worst < 1e-10);

    const auto back = Spectrum::inverse_real_2d(std::span<const std::complex<double>>(half), rows, cols);
    EXT_CHECK(back.size() == x.size());
    EXT_CHECK(max_abs_diff(back, x) < 1e-12);

    bool caught = false;
    try {
        (void)Spectrum::inverse_real_2d(std::span<const std::complex<double>>(full), rows, cols);
    } catch (const Spectrum::InvalidSizeException&) {
        caught = true;
    }
    EXT_CHECK(caught);
}

// ---------------------------------------------------------------------------
// 4. Transition bands in the filters
// ---------------------------------------------------------------------------

void test_transition_filters() {
    constexpr double fs = 1000.0;
    const std::size_t n = 1000;

    // A tone at exactly the cutoff, with an integer number of cycles, has gain 0.5
    // under the raised-cosine edge: the output amplitude is exactly half the input.
    std::vector<double> tone(n);
    for (std::size_t i = 0; i < n; ++i)
        tone[i] = std::cos(2.0 * std::numbers::pi * 100.0 * static_cast<double>(i) / fs);
    const auto lp = Spectrum::filter_real(tone, fs, Spectrum::FilterType::LowPass, 100.0, 0.0, 20.0);
    double amp = 0.0;
    for (const double v : lp)
        amp = std::max(amp, std::abs(v));
    EXT_CHECK(std::abs(amp - 0.5) < 1e-9);

    // A tone far inside the pass band is untouched.
    std::vector<double> far_tone(n);
    for (std::size_t i = 0; i < n; ++i)
        far_tone[i] = std::cos(2.0 * std::numbers::pi * 10.0 * static_cast<double>(i) / fs);
    const auto pass = Spectrum::filter_real(far_tone, fs, Spectrum::FilterType::LowPass, 100.0, 0.0, 20.0);
    EXT_CHECK(max_abs_diff(pass, far_tone) < 1e-9);

    // Low-pass and high-pass with a transition are complements: they sum to the input.
    const auto x = real_input(n, 7u);
    const auto low = Spectrum::filter_real(x, fs, Spectrum::FilterType::LowPass, 120.0, 0.0, 60.0);
    const auto high = Spectrum::filter_real(x, fs, Spectrum::FilterType::HighPass, 120.0, 0.0, 60.0);
    std::vector<double> sum(n);
    for (std::size_t i = 0; i < n; ++i)
        sum[i] = low[i] + high[i];
    EXT_CHECK(max_abs_diff(sum, x) < 1e-9);

    // Band-pass and band-stop with a transition are complements as well.
    const auto bp = Spectrum::filter_real(x, fs, Spectrum::FilterType::BandPass, 100.0, 200.0, 30.0);
    const auto bs = Spectrum::filter_real(x, fs, Spectrum::FilterType::BandStop, 100.0, 200.0, 30.0);
    for (std::size_t i = 0; i < n; ++i)
        sum[i] = bp[i] + bs[i];
    EXT_CHECK(max_abs_diff(sum, x) < 1e-9);

    // transition = 0 is the brick-wall mask: identical to the default overload.
    const auto brick = Spectrum::filter_real(x, fs, Spectrum::FilterType::LowPass, 120.0);
    const auto brick0 = Spectrum::filter_real(x, fs, Spectrum::FilterType::LowPass, 120.0, 0.0, 0.0);
    EXT_CHECK(max_abs_diff(brick, brick0) == 0.0);

    // Ringing: a rectangular pulse filtered by a low-pass. The transition band reduces
    // the overshoot that the brick-wall mask produces at the edges of the pulse.
    std::vector<double> pulse(n, 0.0);
    for (std::size_t i = 300; i < 700; ++i)
        pulse[i] = 1.0;
    const auto sharp = Spectrum::filter_real(pulse, fs, Spectrum::FilterType::LowPass, 100.0);
    const auto soft = Spectrum::filter_real(pulse, fs, Spectrum::FilterType::LowPass, 100.0, 0.0, 60.0);
    double peak_sharp = 0.0;
    for (const double v : sharp)
        peak_sharp = std::max(peak_sharp, v);
    double peak_soft = 0.0;
    for (const double v : soft)
        peak_soft = std::max(peak_soft, v);
    std::cout << "ringing peak, brick-wall: " << peak_sharp
              << ", transition 60 Hz: " << peak_soft << '\n';
    EXT_CHECK(peak_soft < peak_sharp);

    // Invalid transitions are rejected.
    for (const double bad : {-1.0, std::numeric_limits<double>::quiet_NaN(),
                             std::numeric_limits<double>::infinity()}) {
        bool caught = false;
        try {
            (void)Spectrum::filter_real(x, fs, Spectrum::FilterType::LowPass, 100.0, 0.0, bad);
        } catch (const Spectrum::InvalidSizeException&) {
            caught = true;
        }
        EXT_CHECK(caught);
    }

    // 2D: complement property and the transition band on a radial mask.
    const std::size_t rows = 24, cols = 32;
    const auto plane = real_input(rows * cols, 3u);
    const auto lp2 = Spectrum::filter_real_2d(plane, rows, cols, Spectrum::FilterType::LowPass,
                                              0.15, 0.0, 0.1);
    const auto hp2 = Spectrum::filter_real_2d(plane, rows, cols, Spectrum::FilterType::HighPass,
                                              0.15, 0.0, 0.1);
    double worst = 0.0;
    for (std::size_t i = 0; i < plane.size(); ++i)
        worst = std::max(worst, std::abs(lp2[i] + hp2[i] - plane[i]));
    EXT_CHECK(worst < 1e-9);

    bool caught = false;
    try {
        (void)Spectrum::filter_real_2d(plane, rows, cols, Spectrum::FilterType::LowPass, 0.15,
                                       0.0, -0.1);
    } catch (const Spectrum::InvalidSizeException&) {
        caught = true;
    }
    EXT_CHECK(caught);
}

} // namespace

int main() {
    test_inplace_1d();
    test_real_nd();
    test_simple_real_2d();
    test_transition_filters();

    if (g_failures != 0) {
        std::cerr << g_failures << " check(s) failed\n";
        return 1;
    }
    std::cout << "all checks passed\n";
    return 0;
}
