// Filtering a non-periodic signal: why the edge mode matters.
//
// The transform treats the record as periodic. A ramp has different first and last
// samples, so the periodic seam is a jump, and the low-pass output shows an error at both
// ends. EdgeMode::Reflect pads the record before filtering and removes most of it.
#include <fft/fft.hpp>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>

namespace {

/// Largest absolute error over the first and last @p width samples.
double edge_error(const std::vector<double>& y, const std::vector<double>& x, std::size_t width) {
    double worst = 0.0;
    for (std::size_t i = 0; i < x.size(); ++i)
        if (i < width || i + width >= x.size())
            worst = std::max(worst, std::abs(y[i] - x[i]));
    return worst;
}

} // namespace

int main() {
    constexpr double fs = 1000.0;
    constexpr std::size_t n = 1000;

    // A ramp: it is entirely below 100 Hz, so a low-pass at 100 Hz should keep it unchanged.
    std::vector<double> ramp(n);
    for (std::size_t i = 0; i < n; ++i)
        ramp[i] = static_cast<double>(i) / static_cast<double>(n);

    const auto periodic = Spectrum::filter_real(ramp, fs, Spectrum::FilterType::LowPass, 100.0);
    const auto zero = Spectrum::filter_real(ramp, fs, Spectrum::FilterType::LowPass, 100.0,
                                            0.0, 0.0, Spectrum::EdgeMode::Zero);
    const auto reflect = Spectrum::filter_real(ramp, fs, Spectrum::FilterType::LowPass, 100.0,
                                               0.0, 0.0, Spectrum::EdgeMode::Reflect);

    std::printf("ramp, low-pass 100 Hz, edge error over the first and last 50 samples:\n");
    std::printf("  Periodic: %.3e\n", edge_error(periodic, ramp, 50));
    std::printf("  Zero:     %.3e\n", edge_error(zero, ramp, 50));
    std::printf("  Reflect:  %.3e\n", edge_error(reflect, ramp, 50));

    // Plan reuse: the same mask for many records of the same length.
    Spectrum::FilterPlan<double> plan(n, fs, Spectrum::FilterType::LowPass, 100.0, 0.0, 0.0,
                                      Spectrum::EdgeMode::Reflect);
    const auto again = plan.execute(ramp);
    std::printf("plan output equals filter_real: %s\n",
                edge_error(again, reflect, n) == 0.0 ? "yes" : "no");
    return 0;
}
