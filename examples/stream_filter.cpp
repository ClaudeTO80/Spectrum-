// Block-wise filtering of a signal that arrives in chunks.
//
// StreamFilter is a causal FIR filter applied by overlap-add. Its output is delayed by
// delay() samples relative to an ideal zero-phase filter, so out[i + delay()] corresponds to
// the input at i. A 30 Hz tone (in the pass band) is used to show the delay and the gain.
#include <fft/fft.hpp>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <numbers>
#include <vector>

int main() {
    constexpr double fs = 1000.0;
    constexpr std::size_t taps = 255;
    constexpr std::size_t n = 4000;

    std::vector<double> in(n);
    for (std::size_t i = 0; i < n; ++i)
        in[i] = std::cos(2.0 * std::numbers::pi * 30.0 * static_cast<double>(i) / fs);

    Spectrum::StreamFilter<double> filter(fs, Spectrum::FilterType::LowPass, 100.0, 0.0, 0.0, taps);

    // Feed the signal in chunks of 300 samples, as a live source would.
    std::vector<double> out;
    for (std::size_t pos = 0; pos < n; pos += 300) {
        const std::size_t count = std::min<std::size_t>(300, n - pos);
        const auto part = filter.process(std::span<const double>(in.data() + pos, count));
        out.insert(out.end(), part.begin(), part.end());
    }
    const auto rest = filter.flush();
    out.insert(out.end(), rest.begin(), rest.end());

    double err = 0.0;
    for (std::size_t i = taps; i + filter.delay() < n; ++i)
        err = std::max(err, std::abs(out[i + filter.delay()] - in[i]));

    std::printf("taps %zu, delay %zu samples, output length %zu (input %zu + taps - 1)\n",
                taps, filter.delay(), out.size(), n);
    std::printf("30 Hz pass band, aligned max error: %.2e\n", err);
    return 0;
}
