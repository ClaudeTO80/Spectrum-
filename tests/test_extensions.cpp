// Tests for: in-place 1D transforms, real-to-complex N-D transforms,
// the 2D real simple API, transition bands in the filters, and edge modes / filter plans.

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


// ---------------------------------------------------------------------------
// 5. Edge modes and reusable filter plans
// ---------------------------------------------------------------------------

/// Largest absolute value of e[i] over the first and last @p width samples.
double edge_error(const std::vector<double>& e, std::size_t width) {
    double worst = 0.0;
    for (std::size_t i = 0; i < e.size(); ++i)
        if (i < width || i + width >= e.size())
            worst = std::max(worst, std::abs(e[i]));
    return worst;
}

std::vector<double> abs_diff(const std::vector<double>& a, const std::vector<double>& b) {
    std::vector<double> d(a.size());
    for (std::size_t i = 0; i < a.size(); ++i)
        d[i] = std::abs(a[i] - b[i]);
    return d;
}

void test_edge_modes_and_plans() {
    constexpr double fs = 1000.0;
    const std::size_t n = 1000;

    // The default (Periodic) output is unchanged, and a FilterPlan reproduces it exactly.
    const auto x = real_input(n, 11u);
    const auto ref = Spectrum::filter_real(x, fs, Spectrum::FilterType::LowPass, 120.0, 0.0, 30.0);
    Spectrum::FilterPlan<double> plan(n, fs, Spectrum::FilterType::LowPass, 120.0, 0.0, 30.0);
    EXT_CHECK(max_abs_diff(plan.execute(x), ref) == 0.0);

    // Reuse: one plan and one workspace over several records, each equal to the one-shot call.
    Spectrum::Workspace<double> ws(plan.workspace_size());
    std::vector<double> out(n);
    for (const std::uint32_t seed : {1u, 2u, 3u}) {
        const auto r = real_input(n, seed);
        plan.execute(r, std::span<double>(out), ws);
        const auto one_shot = Spectrum::filter_real(r, fs, Spectrum::FilterType::LowPass, 120.0, 0.0, 30.0);
        EXT_CHECK(max_abs_diff(out, one_shot) < 1e-12);
    }

    // Edge effect: a tone with a non-integer number of cycles over the record.
    std::vector<double> tone(n);
    for (std::size_t i = 0; i < n; ++i)
        tone[i] = std::sin(2.0 * std::numbers::pi * 47.3 * static_cast<double>(i) / fs);
    const auto periodic = Spectrum::filter_real(tone, fs, Spectrum::FilterType::LowPass, 100.0);
    const auto reflect = Spectrum::filter_real(tone, fs, Spectrum::FilterType::LowPass, 100.0,
                                               0.0, 0.0, Spectrum::EdgeMode::Reflect);
    const auto zero = Spectrum::filter_real(tone, fs, Spectrum::FilterType::LowPass, 100.0,
                                            0.0, 0.0, Spectrum::EdgeMode::Zero);
    const double e_periodic = edge_error(abs_diff(periodic, tone), 50);
    const double e_reflect = edge_error(abs_diff(reflect, tone), 50);
    std::cout << "edge error (50 samples), tone: periodic " << e_periodic
              << ", reflect " << e_reflect << ", zero " << edge_error(abs_diff(zero, tone), 50) << '\n';
    EXT_CHECK(e_reflect < e_periodic);
    EXT_CHECK(reflect.size() == n && zero.size() == n);

    // A ramp has a large seam under Periodic and none under Reflect: the edge error
    // drops by orders of magnitude.
    std::vector<double> ramp(n);
    for (std::size_t i = 0; i < n; ++i)
        ramp[i] = static_cast<double>(i) / static_cast<double>(n);
    const auto ramp_p = Spectrum::filter_real(ramp, fs, Spectrum::FilterType::LowPass, 100.0);
    const auto ramp_r = Spectrum::filter_real(ramp, fs, Spectrum::FilterType::LowPass, 100.0,
                                              0.0, 0.0, Spectrum::EdgeMode::Reflect);
    const double ramp_ep = edge_error(abs_diff(ramp_p, ramp), 50);
    const double ramp_er = edge_error(abs_diff(ramp_r, ramp), 50);
    std::cout << "edge error (50 samples), ramp: periodic " << ramp_ep << ", reflect " << ramp_er << '\n';
    EXT_CHECK(ramp_er < 0.05 * ramp_ep);

    // Low-pass and high-pass with padding are still complements (padding is linear and
    // cropping removes the same samples from both outputs).
    const auto low = Spectrum::filter_real(x, fs, Spectrum::FilterType::LowPass, 120.0, 0.0, 60.0,
                                           Spectrum::EdgeMode::Reflect);
    const auto high = Spectrum::filter_real(x, fs, Spectrum::FilterType::HighPass, 120.0, 0.0, 60.0,
                                            Spectrum::EdgeMode::Reflect);
    std::vector<double> sum(n);
    for (std::size_t i = 0; i < n; ++i)
        sum[i] = low[i] + high[i];
    EXT_CHECK(max_abs_diff(sum, x) < 1e-9);

    // Odd and tiny lengths work with every edge mode.
    for (const auto edge : {Spectrum::EdgeMode::Periodic, Spectrum::EdgeMode::Zero,
                            Spectrum::EdgeMode::Reflect}) {
        for (const std::size_t len : {std::size_t{1}, std::size_t{2}, std::size_t{7}}) {
            const auto v = real_input(len, 5u);
            const auto y = Spectrum::filter_real(v, fs, Spectrum::FilterType::LowPass, 500.0, 0.0,
                                                 0.0, edge);
            EXT_CHECK(y.size() == len);
            EXT_CHECK(max_abs_diff(y, v) < 1e-9); // the whole band is kept
        }
    }

    // Invalid arguments are rejected by the plan.
    auto rejects = [](auto&& make) {
        try {
            make();
        } catch (const Spectrum::InvalidSizeException&) {
            return true;
        }
        return false;
    };
    EXT_CHECK(rejects([&] { Spectrum::FilterPlan<double> p(0, fs, Spectrum::FilterType::LowPass, 10.0); }));
    EXT_CHECK(rejects([&] { Spectrum::FilterPlan<double> p(n, 0.0, Spectrum::FilterType::LowPass, 10.0); }));
    EXT_CHECK(rejects([&] { std::vector<double> o(n - 1); plan.execute(x, std::span<double>(o), ws); }));

    // 2D: plan reuse equals the one-shot call, and the complement property holds with padding.
    const std::size_t rows = 24, cols = 32;
    const auto plane = real_input(rows * cols, 3u);
    Spectrum::FilterPlan2D<double> plan2(rows, cols, Spectrum::FilterType::LowPass, 0.15, 0.0, 0.1,
                                         Spectrum::EdgeMode::Reflect);
    const auto one2 = Spectrum::filter_real_2d(plane, rows, cols, Spectrum::FilterType::LowPass,
                                               0.15, 0.0, 0.1, Spectrum::EdgeMode::Reflect);
    EXT_CHECK(max_abs_diff(plan2.execute(plane), one2) == 0.0);
    const auto hp2 = Spectrum::filter_real_2d(plane, rows, cols, Spectrum::FilterType::HighPass,
                                              0.15, 0.0, 0.1, Spectrum::EdgeMode::Reflect);
    double worst2 = 0.0;
    for (std::size_t i = 0; i < plane.size(); ++i)
        worst2 = std::max(worst2, std::abs(one2[i] + hp2[i] - plane[i]));
    EXT_CHECK(worst2 < 1e-9);

    // 2D edge effect: a vertical sinusoid with 2.8 cycles over 40 rows, low-passed at a
    // radius that keeps it. Reflect should reduce the error at the top and bottom rows.
    const std::size_t r2 = 40, c2 = 40;
    std::vector<double> wave(r2 * c2);
    for (std::size_t r = 0; r < r2; ++r)
        for (std::size_t c = 0; c < c2; ++c)
            wave[r * c2 + c] = std::sin(2.0 * std::numbers::pi * 0.07 * static_cast<double>(r));
    const auto wp = Spectrum::filter_real_2d(wave, r2, c2, Spectrum::FilterType::LowPass, 0.2);
    const auto wr = Spectrum::filter_real_2d(wave, r2, c2, Spectrum::FilterType::LowPass, 0.2,
                                             0.0, 0.0, Spectrum::EdgeMode::Reflect);
    double ep = 0.0, er = 0.0;
    for (std::size_t c = 0; c < c2; ++c) {
        for (const std::size_t r : {std::size_t{0}, std::size_t{1}, r2 - 2, r2 - 1}) {
            ep = std::max(ep, std::abs(wp[r * c2 + c] - wave[r * c2 + c]));
            er = std::max(er, std::abs(wr[r * c2 + c] - wave[r * c2 + c]));
        }
    }
    std::cout << "2D edge error, periodic: " << ep << ", reflect: " << er << '\n';
    EXT_CHECK(er < ep);
}

// ---------------------------------------------------------------------------
// 6. A tone exactly at a cutoff is kept by LowPass and removed by HighPass
// ---------------------------------------------------------------------------

void test_cutoff_on_bin_frequency() {
    // These combinations failed before the cutoff tolerance was added: the bin at the
    // cutoff was dropped by the low-pass (76 of 3899 bins in double, 116 in float).
    struct Case { double fs; std::size_t n; };
    for (const Case c : {Case{44100.0, 1000}, Case{1000.0, 1500}, Case{48000.0, 1024}}) {
        for (std::size_t k = 1; k < c.n / 2; k += 7) {
            const double f = static_cast<double>(k) * c.fs / static_cast<double>(c.n);
            std::vector<double> x(c.n);
            for (std::size_t i = 0; i < c.n; ++i)
                x[i] = std::cos(2.0 * std::numbers::pi * static_cast<double>(k * i) / static_cast<double>(c.n));
            const auto lp = Spectrum::filter_real(x, c.fs, Spectrum::FilterType::LowPass, f);
            const auto hp = Spectrum::filter_real(x, c.fs, Spectrum::FilterType::HighPass, f);
            EXT_CHECK(max_abs_diff(lp, x) < 1e-6);
            double hp_peak = 0.0;
            for (const double v : hp)
                hp_peak = std::max(hp_peak, std::abs(v));
            EXT_CHECK(hp_peak < 1e-6);
        }
    }
    // The same at single precision, with its own tolerance.
    const std::size_t n = 1500;
    const float fs = 1000.0f;
    for (std::size_t k = 1; k < n / 2; k += 7) {
        const float f = static_cast<float>(k) * fs / static_cast<float>(n);
        std::vector<float> x(n);
        for (std::size_t i = 0; i < n; ++i)
            x[i] = std::cos(2.0f * std::numbers::pi_v<float> * static_cast<float>(k * i) / static_cast<float>(n));
        const auto lp = Spectrum::filter_real(x, fs, Spectrum::FilterType::LowPass, f);
        double worst = 0.0;
        for (std::size_t i = 0; i < n; ++i)
            worst = std::max(worst, static_cast<double>(std::abs(lp[i] - x[i])));
        EXT_CHECK(worst < 1e-3);
    }
}

// ---------------------------------------------------------------------------
// 7. StreamFilter: overlap-add block filtering
// ---------------------------------------------------------------------------

void test_stream_filter() {
    // Streamed output equals the direct causal convolution with the same taps, for any
    // block size (including blocks shorter than the filter) and any chunking of the input.
    const std::size_t n = 5000;
    const auto x = real_input(n, 17u);
    std::uint32_t rng = 99u;
    auto next_chunk = [&rng]() {
        rng = rng * 1664525u + 1013904223u;
        return static_cast<std::size_t>(1 + (rng >> 8) % 300);
    };
    for (const std::size_t taps : {std::size_t{3}, std::size_t{31}, std::size_t{255}}) {
        for (const std::size_t block : {std::size_t{0}, std::size_t{17}, std::size_t{64}}) {
            Spectrum::StreamFilter<double> sf(1000.0, Spectrum::FilterType::LowPass, 100.0, 0.0,
                                              0.0, taps, block);
            const auto& h = sf.impulse_response();
            std::vector<double> direct(n + taps - 1, 0.0);
            for (std::size_t m = 0; m < direct.size(); ++m)
                for (std::size_t k = 0; k < taps; ++k)
                    if (m >= k && m - k < n)
                        direct[m] += h[k] * x[m - k];

            std::vector<double> got;
            std::size_t pos = 0;
            while (pos < n) {
                const std::size_t c = std::min(next_chunk(), n - pos);
                const auto part = sf.process(std::span<const double>(x.data() + pos, c));
                got.insert(got.end(), part.begin(), part.end());
                pos += c;
            }
            const auto tail = sf.flush();
            got.insert(got.end(), tail.begin(), tail.end());
            EXT_CHECK(got.size() == direct.size());
            EXT_CHECK(max_abs_diff(got, direct) < 1e-12);
        }
    }

    // Frequency response and alignment: K = 255, fs = 1000, low-pass at 100 Hz.
    constexpr double fs = 1000.0;
    constexpr std::size_t taps = 255, m = 4000;
    for (const double f : {30.0, 90.0}) { // pass band
        Spectrum::StreamFilter<double> sf(fs, Spectrum::FilterType::LowPass, 100.0, 0.0, 0.0, taps);
        std::vector<double> in(m);
        for (std::size_t i = 0; i < m; ++i)
            in[i] = std::cos(2.0 * std::numbers::pi * f * static_cast<double>(i) / fs);
        auto y = sf.process(in);
        const auto t = sf.flush();
        y.insert(y.end(), t.begin(), t.end());
        // The output is delayed by delay() samples: y[i + delay] matches in[i].
        double err = 0.0;
        for (std::size_t i = taps; i + sf.delay() < m; ++i)
            err = std::max(err, std::abs(y[i + sf.delay()] - in[i]));
        std::cout << "stream pass band " << f << " Hz: aligned error " << err << '\n';
        EXT_CHECK(err < 1e-2);
    }
    {
        Spectrum::StreamFilter<double> sf(fs, Spectrum::FilterType::LowPass, 100.0, 0.0, 0.0, taps);
        std::vector<double> in(m);
        for (std::size_t i = 0; i < m; ++i)
            in[i] = std::cos(2.0 * std::numbers::pi * 300.0 * static_cast<double>(i) / fs);
        auto y = sf.process(in);
        double peak = 0.0;
        for (std::size_t i = taps; i < y.size(); ++i)
            peak = std::max(peak, std::abs(y[i]));
        std::cout << "stream stop band 300 Hz: peak " << peak << '\n';
        EXT_CHECK(peak < 1e-4);
    }
    EXT_CHECK(Spectrum::StreamFilter<double>(fs, Spectrum::FilterType::LowPass, 100.0, 0.0, 0.0, 255).delay() == 127);

    // Invalid arguments.
    auto rejects = [](auto&& make) {
        try {
            make();
        } catch (const Spectrum::InvalidSizeException&) {
            return true;
        }
        return false;
    };
    EXT_CHECK(rejects([&] { Spectrum::StreamFilter<double>(fs, Spectrum::FilterType::LowPass, 100.0, 0.0, 0.0, 4); }));
    EXT_CHECK(rejects([&] { Spectrum::StreamFilter<double>(fs, Spectrum::FilterType::LowPass, 100.0, 0.0, 0.0, 1); }));
    EXT_CHECK(rejects([&] { Spectrum::StreamFilter<double>(0.0, Spectrum::FilterType::LowPass, 10.0, 0.0, 0.0, 31); }));
    EXT_CHECK(rejects([&] { Spectrum::StreamFilter<double>(fs, Spectrum::FilterType::LowPass, 600.0, 0.0, 0.0, 31); }));
}

// 8. Workspace buffers: a caller-owned workspace gives the same result as the one-shot path
//    and grows when it is too small. Allocation-freedom is checked separately (see docs).

void test_workspace_buffers() {
    const std::size_t n = 1000;
    const double fs = 1000.0;
    std::vector<double> x(n);
    for (std::size_t i = 0; i < n; ++i)
        x[i] = std::sin(0.05 * static_cast<double>(i)) + 0.3 * std::cos(1.3 * static_cast<double>(i));

    for (Spectrum::EdgeMode e : {Spectrum::EdgeMode::Periodic, Spectrum::EdgeMode::Zero,
                                 Spectrum::EdgeMode::Reflect}) {
        Spectrum::FilterPlan<double> plan(n, fs, Spectrum::FilterType::LowPass, 100.0, 0.0, 20.0, e);
        const std::vector<double> ref = plan.execute(x);

        auto ws = plan.make_workspace();
        std::vector<double> out(n);
        plan.execute(x, out, ws);
        EXT_CHECK(out == ref);
        plan.execute(x, out, ws);                     // reuse of the same workspace
        EXT_CHECK(out == ref);

        Spectrum::Workspace<double> empty;            // too small: must be grown
        plan.execute(x, out, empty);
        EXT_CHECK(out == ref);
        EXT_CHECK(empty.spectrum_capacity() >= plan.padded_size() / 2 + 1);
    }

    // One workspace shared by two plans of different sizes.
    Spectrum::FilterPlan<double> small(64, fs, Spectrum::FilterType::HighPass, 50.0, 0.0, 0.0,
                                       Spectrum::EdgeMode::Reflect);
    Spectrum::FilterPlan<double> large(n, fs, Spectrum::FilterType::HighPass, 50.0, 0.0, 0.0,
                                       Spectrum::EdgeMode::Reflect);
    Spectrum::Workspace<double> shared;
    std::vector<double> small_in(x.begin(), x.begin() + 64), small_out(64);
    small.execute(small_in, small_out, shared);
    EXT_CHECK(small_out == small.execute(small_in));
    std::vector<double> large_out(n);
    large.execute(x, large_out, shared);
    EXT_CHECK(large_out == large.execute(x));

    // 2D plane with padding.
    const std::size_t R = 40, C = 24;
    std::vector<double> img(R * C);
    for (std::size_t i = 0; i < img.size(); ++i)
        img[i] = std::sin(0.1 * static_cast<double>(i));
    Spectrum::FilterPlan2D<double> plane(R, C, Spectrum::FilterType::LowPass, 0.2, 0.0, 0.05,
                                         Spectrum::EdgeMode::Reflect);
    const std::vector<double> ref2 = plane.execute(img);
    auto ws2 = plane.make_workspace();
    std::vector<double> out2(R * C);
    plane.execute(img, out2, ws2);
    EXT_CHECK(out2 == ref2);
}

// 9. Frequency axes from the number of samples and the sampling rate or the window duration

void test_frequency_axes() {
    using Spectrum::fft_frequencies_from_sample_rate;
    using Spectrum::rfft_frequencies_from_sample_rate;
    using Spectrum::fft_frequencies_from_duration;
    using Spectrum::rfft_frequencies_from_duration;

    // Hand-computed values, even and odd lengths.
    const auto f8 = fft_frequencies_from_sample_rate<double>(8, 8.0);
    const std::vector<double> e8{0, 1, 2, 3, -4, -3, -2, -1};
    EXT_CHECK(f8 == e8);
    const auto f6 = fft_frequencies_from_sample_rate<double>(6, 6.0);
    EXT_CHECK((f6 == std::vector<double>{0, 1, 2, -3, -2, -1}));
    const auto f5 = fft_frequencies_from_sample_rate<double>(5, 5.0);
    EXT_CHECK((f5 == std::vector<double>{0, 1, 2, -2, -1}));
    EXT_CHECK((rfft_frequencies_from_sample_rate<double>(8, 8.0) == std::vector<double>{0, 1, 2, 3, 4}));
    EXT_CHECK((rfft_frequencies_from_sample_rate<double>(5, 5.0) == std::vector<double>{0, 1, 2}));

    // Duration: N = 1000 samples over T = 2 s means fs = 500 Hz and spacing 0.5 Hz.
    const auto r = rfft_frequencies_from_duration<double>(1000, 2.0);
    EXT_CHECK(r.size() == 501);
    EXT_CHECK(r.front() == 0.0 && r.back() == 250.0);
    bool spacing_ok = true;
    for (std::size_t k = 0; k < r.size(); ++k)
        spacing_ok = spacing_ok && r[k] == 0.5 * static_cast<double>(k);
    EXT_CHECK(spacing_ok);
    EXT_CHECK(fft_frequencies_from_duration<double>(1000, 2.0)
              == fft_frequencies_from_sample_rate<double>(1000, 500.0));

    // Cross-check with a real transform: a cosine at 18.5 Hz over the window must peak
    // at the bin whose axis value is 18.5 Hz.
    const std::size_t n = 1000;
    const double T = 2.0;
    const double f0 = 18.5;
    std::vector<double> x(n);
    for (std::size_t k = 0; k < n; ++k)
        x[k] = std::cos(2.0 * std::numbers::pi * f0 * static_cast<double>(k) * T / static_cast<double>(n));
    const auto spec = Spectrum::forward_real(x);
    const auto axis = rfft_frequencies_from_duration<double>(n, T);
    std::size_t peak = 0;
    for (std::size_t k = 1; k < spec.size(); ++k)
        if (std::abs(spec[k]) > std::abs(spec[peak]))
            peak = k;
    EXT_CHECK(spec.size() == axis.size());
    EXT_CHECK(axis[peak] == f0);

    // Single precision.
    const auto ff = rfft_frequencies_from_duration<float>(8, 2.0f);
    EXT_CHECK(ff.size() == 5 && ff[1] == 0.5f && ff[4] == 2.0f);

    // Invalid arguments are rejected.
    auto rejects = [](auto make) {
        try {
            make();
        } catch (const Spectrum::InvalidSizeException&) {
            return true;
        }
        return false;
    };
    EXT_CHECK(rejects([] { [[maybe_unused]] const auto v = fft_frequencies_from_sample_rate<double>(0, 1.0); }));
    EXT_CHECK(rejects([] { [[maybe_unused]] const auto v = fft_frequencies_from_sample_rate<double>(8, 0.0); }));
    EXT_CHECK(rejects([] { [[maybe_unused]] const auto v = fft_frequencies_from_sample_rate<double>(8, -1.0); }));
    EXT_CHECK(rejects([] { [[maybe_unused]] const auto v = rfft_frequencies_from_duration<double>(8, 0.0); }));
    EXT_CHECK(rejects([] { [[maybe_unused]] const auto v = rfft_frequencies_from_duration<double>(8, std::numeric_limits<double>::infinity()); }));
    EXT_CHECK(rejects([] { [[maybe_unused]] const auto v = rfft_frequencies_from_duration<double>(8, std::numeric_limits<double>::quiet_NaN()); }));
    EXT_CHECK(rejects([] { [[maybe_unused]] const auto v = fft_frequencies_from_duration<double>(0, 1.0); }));
}

// 10. Transition band: interior leakage falls with the width, and the band is cutoff +- W/2

void test_transition_width_guide() {
    const std::size_t n = 1000;
    const double fs = 1000.0;
    const double pi = std::numbers::pi;
    const std::size_t lo = 150, hi = n - 150;   // interior only: edges are a separate issue
    auto tone = [&](double f) {
        std::vector<double> x(n);
        for (std::size_t k = 0; k < n; ++k)
            x[k] = std::sin(2.0 * pi * f * static_cast<double>(k) / fs);
        return x;
    };
    const auto x47 = tone(47.3);     // non-integer number of cycles: leaks with a brick-wall mask
    const auto x104 = tone(104.0);   // inside the transition for W = 16, outside for W = 0

    auto interior_error = [&](const std::vector<double>& y, const std::vector<double>& ref) {
        double e = 0.0;
        for (std::size_t k = lo; k < hi; ++k)
            e = std::max(e, std::abs(y[k] - ref[k]));
        return e;
    };
    auto interior_peak = [&](const std::vector<double>& y) {
        double e = 0.0;
        for (std::size_t k = lo; k < hi; ++k)
            e = std::max(e, std::abs(y[k]));
        return e;
    };

    Spectrum::FilterPlan<double> brick(n, fs, Spectrum::FilterType::LowPass, 100.0, 0.0, 0.0);
    Spectrum::FilterPlan<double> soft8(n, fs, Spectrum::FilterType::LowPass, 100.0, 0.0, 8.0);
    Spectrum::FilterPlan<double> soft16(n, fs, Spectrum::FilterType::LowPass, 100.0, 0.0, 16.0);

    const double e0 = interior_error(brick.execute(x47), x47);
    const double e8 = interior_error(soft8.execute(x47), x47);
    const double e16 = interior_error(soft16.execute(x47), x47);
    EXT_CHECK(e8 < e0 / 3.0);     // measured ~6x
    EXT_CHECK(e16 < e0 / 10.0);   // measured ~40x

    // A 104 Hz tone is removed by the brick-wall mask (stopband starts at the cutoff) ...
    EXT_CHECK(interior_peak(brick.execute(x104)) < 1e-10);
    // ... but it lies inside the 92-108 Hz transition for W = 16, so it is only partly removed.
    EXT_CHECK(interior_peak(soft16.execute(x104)) > 0.01);
}

// 11. StreamFilter::filter_record: zero-phase output aligned with the input

void test_stream_filter_record() {
    const double fs = 1000.0;
    const std::size_t taps = 129;
    Spectrum::StreamFilter<double> sf(fs, Spectrum::FilterType::LowPass, 100.0, 0.0, 20.0, taps, 37);
    const std::size_t d = sf.delay();
    const auto& h = sf.impulse_response();

    // 1. Exact reference for EdgeMode::Zero: out[n] = sum_k h[k] * x[n + d - k], x zero outside.
    const std::size_t n = 500;
    std::vector<double> x(n);
    for (std::size_t i = 0; i < n; ++i)
        x[i] = std::sin(0.31 * static_cast<double>(i)) + 0.2 * std::cos(2.7 * static_cast<double>(i));
    const auto out = sf.filter_record(x, Spectrum::EdgeMode::Zero);
    EXT_CHECK(out.size() == n);
    double worst = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        double ref = 0.0;
        for (std::size_t k = 0; k < taps; ++k) {
            const std::ptrdiff_t j = static_cast<std::ptrdiff_t>(i + d) - static_cast<std::ptrdiff_t>(k);
            if (j >= 0 && j < static_cast<std::ptrdiff_t>(n))
                ref += h[k] * x[static_cast<std::size_t>(j)];
        }
        worst = std::max(worst, std::abs(out[i] - ref));
    }
    EXT_CHECK(worst < 1e-12);

    // 2. Alignment: an impulse at p gives its peak at p, with no delay left to compensate.
    std::vector<double> imp(n, 0.0);
    imp[250] = 1.0;
    const auto r = sf.filter_record(imp, Spectrum::EdgeMode::Zero);
    std::size_t peak = 0;
    for (std::size_t i = 1; i < r.size(); ++i)
        if (std::abs(r[i]) > std::abs(r[peak]))
            peak = i;
    EXT_CHECK(peak == 250);

    // 3. Every edge mode returns in.size() samples, including records shorter than the kernel.
    for (Spectrum::EdgeMode e : {Spectrum::EdgeMode::Periodic, Spectrum::EdgeMode::Zero,
                                 Spectrum::EdgeMode::Reflect}) {
        const std::vector<double> short_in(10, 1.0);
        EXT_CHECK(sf.filter_record(short_in, e).size() == 10);
        EXT_CHECK(sf.filter_record(x, e).size() == n);
    }
    EXT_CHECK(sf.filter_record(std::span<const double>{}, Spectrum::EdgeMode::Reflect).empty());
}

// 12. Aligned streaming output: same samples as filter_record, delay removed, any chunking

void test_stream_aligned_output() {
    const double fs = 1000.0;
    const std::size_t taps = 129;
    const std::size_t n = 700;
    std::vector<double> x(n);
    for (std::size_t i = 0; i < n; ++i)
        x[i] = std::sin(0.23 * static_cast<double>(i)) + 0.4 * std::cos(2.1 * static_cast<double>(i));

    Spectrum::StreamFilter<double> aligned(fs, Spectrum::FilterType::LowPass, 100.0, 0.0, 20.0,
                                           taps, 50, true);
    Spectrum::StreamFilter<double> raw(fs, Spectrum::FilterType::LowPass, 100.0, 0.0, 20.0,
                                       taps, 50, false);
    EXT_CHECK(aligned.aligned() && !raw.aligned());
    const std::size_t d = aligned.delay();

    // Reference: the whole record with zero extension, aligned by construction.
    const auto ref = aligned.filter_record(x, Spectrum::EdgeMode::Zero);

    // Stream the same record in irregular chunks, including chunks of one sample.
    const std::size_t chunks[] = {1, 7, 50, 3, 128, 1, 200, 64};
    std::vector<double> got;
    std::size_t pos = 0, c = 0;
    while (pos < n) {
        const std::size_t len = std::min(chunks[c % 8], n - pos);
        const auto y = aligned.process(std::span<const double>(x).subspan(pos, len));
        got.insert(got.end(), y.begin(), y.end());
        pos += len;
        ++c;
    }
    const auto rest = aligned.flush();
    got.insert(got.end(), rest.begin(), rest.end());

    EXT_CHECK(got.size() == n + d);              // N + delay() in total
    double worst = 0.0;
    for (std::size_t i = 0; i < n; ++i)
        worst = std::max(worst, std::abs(got[i] - ref[i]));
    EXT_CHECK(worst < 1e-12);

    // The raw stream still yields N + taps - 1 samples.
    std::vector<double> raw_all;
    const auto ry = raw.process(x);
    raw_all.insert(raw_all.end(), ry.begin(), ry.end());
    const auto rr = raw.flush();
    raw_all.insert(raw_all.end(), rr.begin(), rr.end());
    EXT_CHECK(raw_all.size() == n + taps - 1);

    // filter_record must not be affected by the aligned flag of the object.
    const auto again = aligned.filter_record(x, Spectrum::EdgeMode::Zero);
    double drift = 0.0;
    for (std::size_t i = 0; i < n; ++i)
        drift = std::max(drift, std::abs(again[i] - ref[i]));
    EXT_CHECK(drift == 0.0);
}

} // namespace

// ---------------------------------------------------------------------------
// 12. Kaiser window, design by attenuation, and batch filtering
// ---------------------------------------------------------------------------

namespace {

/// Gain in dB of a real filter at frequency f, by direct evaluation of the transform.
double gain_db(const std::vector<double>& h, double f, double fs) {
    double re = 0.0;
    double im = 0.0;
    for (std::size_t k = 0; k < h.size(); ++k) {
        const double ph = -2.0 * std::numbers::pi * f * static_cast<double>(k) / fs;
        re += h[k] * std::cos(ph);
        im += h[k] * std::sin(ph);
    }
    return 20.0 * std::log10(std::sqrt(re * re + im * im) + 1e-300);
}

/// Modified Bessel I0 by its series, written here independently of the library.
double ref_i0(double x) {
    double term = 1.0;
    double sum = 1.0;
    for (int k = 1; k < 500; ++k) {
        term *= (x * x / 4.0) / (static_cast<double>(k) * static_cast<double>(k));
        sum += term;
    }
    return sum;
}

} // namespace

void test_kaiser_and_batch() {
    constexpr double fs = 1000.0;
    using SF = Spectrum::StreamFilter<double>;

    // Kaiser's empirical formula for beta, against values computed from it.
    EXT_CHECK(std::abs(SF::kaiser_beta(40.0) - 3.3953) < 1e-3);
    EXT_CHECK(std::abs(SF::kaiser_beta(60.0) - 5.6533) < 1e-3);
    EXT_CHECK(std::abs(SF::kaiser_beta(100.0) - 10.0613) < 1e-3);
    EXT_CHECK(SF::kaiser_beta(20.0) == 0.0);

    // Length from attenuation and transition: odd, at least 3, longer for a narrower band.
    const std::size_t taps60 = SF::kaiser_taps(60.0, 40.0, fs);
    EXT_CHECK(taps60 == 91);
    EXT_CHECK(SF::kaiser_taps(60.0, 20.0, fs) > taps60);
    EXT_CHECK(SF::kaiser_taps(1.0, 400.0, fs) >= 3 && SF::kaiser_taps(1.0, 400.0, fs) % 2 == 1);

    // Coefficients: with a brick mask, the response is the ideal low-pass times the Kaiser
    // window. The mask is sampled on a grid, which leaves errors of about 1e-3 at the centre,
    // so the tolerance is loose. The response is exactly symmetric (linear phase).
    {
        constexpr std::size_t taps = 91;
        const double beta = 5.653;
        SF sf(fs, Spectrum::FilterType::LowPass, 100.0, 0.0, 0.0, taps, 0, false,
              Spectrum::FirWindow::Kaiser, beta);
        const auto& h = sf.impulse_response();
        const double fc = 100.0 / fs;
        const double centre = static_cast<double>(taps - 1) / 2.0;
        std::vector<double> ref(taps);
        for (std::size_t k = 0; k < taps; ++k) {
            const double t = 2.0 * static_cast<double>(k) / static_cast<double>(taps - 1) - 1.0;
            const double w = ref_i0(beta * std::sqrt(std::max(0.0, 1.0 - t * t))) / ref_i0(beta);
            const double x = 2.0 * fc * (static_cast<double>(k) - centre);
            const double sinc = std::abs(x) < 1e-12 ? 1.0 : std::sin(std::numbers::pi * x) / (std::numbers::pi * x);
            ref[k] = 2.0 * fc * sinc * w;
        }
        EXT_CHECK(max_abs_diff(h, ref) < 5e-4);
        double asym = 0.0;
        for (std::size_t k = 0; k < taps; ++k)
            asym = std::max(asym, std::abs(h[k] - h[taps - 1 - k]));
        EXT_CHECK(asym < 1e-12);
    }

    // The default window is Hann: naming it explicitly gives the same coefficients.
    {
        SF a(fs, Spectrum::FilterType::LowPass, 100.0, 0.0, 40.0, 255);
        SF b(fs, Spectrum::FilterType::LowPass, 100.0, 0.0, 40.0, 255, 0, false,
             Spectrum::FirWindow::Hann, 0.0);
        EXT_CHECK(a.window() == Spectrum::FirWindow::Hann);
        EXT_CHECK(max_abs_diff(a.impulse_response(), b.impulse_response()) == 0.0);
    }

    // Design by attenuation: beyond the mask's stop edge (cutoff + transition = 140 Hz) the
    // requested attenuation is reached. Measured margins are 25 dB or more, so the formula
    // is conservative for this mask; the check is one-sided on purpose.
    for (const double a_db : {40.0, 60.0, 80.0}) {
        const std::size_t taps = SF::kaiser_taps(a_db, 40.0, fs);
        SF sf(fs, Spectrum::FilterType::LowPass, 100.0, 0.0, 40.0, taps, 0, false,
              Spectrum::FirWindow::Kaiser, SF::kaiser_beta(a_db));
        double worst = -1e9;
        for (double f = 140.0; f <= 500.0; f += 0.5)
            worst = std::max(worst, gain_db(sf.impulse_response(), f, fs));
        EXT_CHECK(worst < -a_db);
    }

    // Invalid window parameters are rejected.
    const auto rejects = [](auto make) {
        try {
            make();
        } catch (const Spectrum::InvalidSizeException&) {
            return true;
        }
        return false;
    };
    EXT_CHECK(rejects([&] { SF s(fs, Spectrum::FilterType::LowPass, 100.0, 0.0, 0.0, 91, 0, false,
                                 Spectrum::FirWindow::Kaiser, -1.0); }));
    EXT_CHECK(rejects([&] { SF s(fs, Spectrum::FilterType::LowPass, 100.0, 0.0, 0.0, 91, 0, false,
                                 Spectrum::FirWindow::Kaiser, 60.0); }));
    EXT_CHECK(rejects([&] { static_cast<void>(SF::kaiser_beta(0.0)); }));
    EXT_CHECK(rejects([&] { static_cast<void>(SF::kaiser_beta(121.0)); }));
    EXT_CHECK(rejects([&] { static_cast<void>(SF::kaiser_taps(60.0, 0.0, fs)); }));

    // Batch: each record equals the single-record call, bit for bit, and bad sizes are rejected.
    {
        constexpr std::size_t n = 500;
        constexpr std::size_t count = 5;
        Spectrum::FilterPlan<double> plan(n, fs, Spectrum::FilterType::LowPass, 100.0, 0.0, 40.0,
                                          Spectrum::EdgeMode::Reflect);
        const auto x = real_input(n * count, 3u);
        auto ws = plan.make_workspace();
        std::vector<double> out(n * count);
        plan.execute_batch(std::span<const double>(x), std::span<double>(out), count, ws);
        bool identical = true;
        for (std::size_t r = 0; r < count; ++r) {
            const auto one = plan.execute(std::span<const double>(x.data() + r * n, n));
            for (std::size_t i = 0; i < n; ++i)
                identical = identical && (one[i] == out[r * n + i]);
        }
        EXT_CHECK(identical);

        plan.execute_batch(std::span<const double>{}, std::span<double>{}, 0, ws); // no records: no work
        EXT_CHECK(rejects([&] {
            std::vector<double> bad(n * count - 1);
            plan.execute_batch(std::span<const double>(x), std::span<double>(bad), count, ws);
        }));
        EXT_CHECK(rejects([&] {
            plan.execute_batch(std::span<const double>(x.data(), n), std::span<double>(out), count, ws);
        }));
    }

    // Threaded batch: identical to the sequential batch for every thread count, including
    // counts that do not divide evenly and thread counts above the number of records.
    {
        constexpr std::size_t n = 333;
        Spectrum::FilterPlan<double> plan(n, fs, Spectrum::FilterType::BandPass, 40.0, 55.0, 40.0,
                                          Spectrum::EdgeMode::Reflect);
        for (const std::size_t count : {std::size_t{1}, std::size_t{7}, std::size_t{64}}) {
            const auto x = real_input(n * count, 11u);
            auto ws = plan.make_workspace();
            std::vector<double> seq(n * count);
            plan.execute_batch(std::span<const double>(x), std::span<double>(seq), count, ws);
            for (const unsigned threads : {0u, 1u, 2u, 3u, 4u, 16u}) {
                std::vector<double> par(n * count, -1.0);
                plan.execute_batch(std::span<const double>(x), std::span<double>(par), count, threads);
                EXT_CHECK(par == seq);
            }
        }

        // Zero records: no work, no error. A short span is rejected before any thread starts.
        std::vector<double> none;
        plan.execute_batch(std::span<const double>{}, std::span<double>{}, 0, 4u);
        EXT_CHECK(none.empty());
        const auto x = real_input(n * 3, 12u);
        std::vector<double> bad(n * 3 - 1);
        EXT_CHECK(rejects([&] {
            plan.execute_batch(std::span<const double>(x), std::span<double>(bad), 3, 4u);
        }));
    }
}

// 13. FilterPlan2D batch: sequential and threaded batches of planes
void test_batch_2d() {
    constexpr std::size_t rows = 17;
    constexpr std::size_t cols = 23;
    constexpr std::size_t plane = rows * cols;
    constexpr std::size_t count = 9;
    Spectrum::FilterPlan2D<double> plan(rows, cols, Spectrum::FilterType::LowPass, 0.15, 0.0, 0.1,
                                        Spectrum::EdgeMode::Reflect);
    const auto x = real_input(plane * count, 21u);

    // Sequential batch equals the plane-by-plane calls, bit for bit.
    auto ws = plan.make_workspace();
    std::vector<double> seq(plane * count);
    plan.execute_batch(std::span<const double>(x), std::span<double>(seq), count, ws);
    bool identical = true;
    for (std::size_t p = 0; p < count; ++p) {
        const auto one = plan.execute(std::span<const double>(x.data() + p * plane, plane));
        for (std::size_t i = 0; i < plane; ++i)
            identical = identical && (one[i] == seq[p * plane + i]);
    }
    EXT_CHECK(identical);

    // Threaded batch equals the sequential batch for every thread count, including counts
    // above the number of planes.
    for (const unsigned threads : {0u, 1u, 2u, 3u, 4u, 16u}) {
        std::vector<double> par(plane * count, -1.0);
        plan.execute_batch(std::span<const double>(x), std::span<double>(par), count, threads);
        EXT_CHECK(par == seq);
    }

    // Zero planes: no work. Bad spans are rejected before any thread starts.
    std::vector<double> none;
    plan.execute_batch(std::span<const double>{}, std::span<double>{}, 0, 4u);
    EXT_CHECK(none.empty());
    std::vector<double> bad(plane * count - 1);
    bool threw = false;
    try {
        plan.execute_batch(std::span<const double>(x), std::span<double>(bad), count, 4u);
    } catch (...) {
        threw = true;
    }
    EXT_CHECK(threw);
}

int main() {
    test_batch_2d();
    test_inplace_1d();
    test_real_nd();
    test_simple_real_2d();
    test_transition_filters();
    test_edge_modes_and_plans();
    test_cutoff_on_bin_frequency();
    test_stream_filter();
    test_workspace_buffers();
    test_frequency_axes();
    test_transition_width_guide();
    test_stream_filter_record();
    test_stream_aligned_output();
    test_kaiser_and_batch();

    if (g_failures != 0) {
        std::cerr << g_failures << " check(s) failed\n";
        return 1;
    }
    std::cout << "all checks passed\n";
    return 0;
}
