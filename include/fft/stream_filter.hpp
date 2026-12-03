#pragma once

/**
 * @file stream_filter.hpp
 * @brief Block-wise (streaming) filtering of a real signal with a causal FIR
 *        filter applied by overlap-add.
 *
 * The filter is designed from the same spectral mask as filter_real(): the mask
 * (with its optional transition band) is sampled on a grid, transformed to a
 * zero-phase impulse response, truncated to `taps` samples with a window (Hann by
 * default, or Kaiser with a shape parameter beta), and delayed by (taps - 1) / 2
 * samples so that it is causal.
 *
 * Why an FIR and not the periodic filter of filter_real(): a brick-wall mask has an
 * impulse response of infinite length, so it cannot be applied to a stream
 * block by block without truncation. Truncation is therefore part of the design, and
 * the streamed output is not identical to filter_real() on the same data; the
 * differences are the truncation and window effects, which shrink as `taps` grows.
 *
 * Output convention: the output sample y[n] is the causal convolution of the input
 * with the delayed impulse response. Relative to an ideal zero-phase filter, y[n] is
 * the filtered signal at time n - delay(). The output of a complete stream (all input
 * fed, then flush()) has length N + taps - 1, which is the full linear convolution.
 */

#include <algorithm>
#include <cmath>
#include <complex>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <numbers>
#include <span>
#include <string>
#include <vector>

#include "exceptions.hpp"
#include "filter.hpp"
#include "real_plan.hpp"
#include "types.hpp"
#include "workspace.hpp"

namespace Spectrum {

/**
 * @brief Window applied to the truncated impulse response of StreamFilter.
 *
 * Hann has a first sidelobe near -31 dB and the main lobe is wide. Kaiser with shape
 * parameter beta trades main-lobe width against sidelobe level: a larger beta gives
 * lower stop-band ripple and a wider transition band. beta = 0 is the rectangular window.
 */
enum class FirWindow : std::uint8_t {
    Hann,   ///< Raised cosine, the default.
    Kaiser  ///< Kaiser window, shape parameter beta (see StreamFilter::kaiser_beta()).
};

namespace detail {

/**
 * @brief Modified Bessel function of the first kind, order zero, by its power series.
 *
 * The terms are all positive, so the sum has no cancellation; the loop stops when a term
 * no longer changes the sum. Used only for the Kaiser window, with beta up to 50.
 */
template<std::floating_point T>
[[nodiscard]] T bessel_i0(T x) noexcept {
    const T q = x * x / T{4};
    T term = T{1};
    T sum = T{1};
    for (int k = 1; k < 1000; ++k) {
        const auto kk = static_cast<T>(k);
        term *= q / (kk * kk);
        sum += term;
        if (term <= sum * std::numeric_limits<T>::epsilon())
            break;
    }
    return sum;
}

} // namespace detail

/**
 * @brief Causal FIR filter with overlap-add block processing.
 *
 * Not thread-safe: a stream is a sequence of calls on one object. Use one object per
 * stream.
 *
 * @tparam T Precision, @c float or @c double.
 */
template<std::floating_point T>
class StreamFilter {
public:
    /**
     * @brief Designs the filter and prepares the block transform.
     * @param sample_rate Sampling frequency fs, in the unit of the cutoffs; positive.
     * @param type        Shape of the mask.
     * @param cutoff_low  Lower cutoff, in [0, fs/2].
     * @param cutoff_high Upper cutoff for BandPass and BandStop, in [cutoff_low, fs/2].
     * @param transition  Width of the raised-cosine transition band; finite and >= 0.
     * @param taps        Number of filter coefficients; odd and at least 3. Longer filters
     *                    have a narrower transition band and a longer delay.
     * @param block       Input samples processed per FFT block; 0 selects @p taps.
     *                    Larger blocks amortize the transform over more samples; the FFT
     *                    length is the next power of two of block + taps - 1.
     * @param aligned     If true, output sample n is the response centred on input sample n,
     *                    so the output has no delay() relative to the input. This adds a
     *                    latency of delay() samples: output n is complete only after input
     *                    n + delay() has arrived. The stream then yields N + delay() samples
     *                    in total after flush(), the last delay() of them being the response
     *                    tail after the last input sample (input after the end taken as zero).
     *                    If false (default), the output is the raw causal response, delayed
     *                    by delay() samples, and the stream yields N + taps - 1 samples.
     * @param window      Window of the truncated impulse response (see FirWindow).
     * @param kaiser_beta Kaiser shape parameter; finite, in [0, 50]. Used only with
     *                    FirWindow::Kaiser. Use kaiser_beta() to derive it from a
     *                    stop-band attenuation.
     * @throws InvalidSizeException on an invalid sample rate, cutoff, transition, taps,
     *         block or beta.
     */
    StreamFilter(T sample_rate,
                 FilterType type,
                 T cutoff_low,
                 T cutoff_high,
                 T transition,
                 std::size_t taps,
                 std::size_t block = 0,
                 bool aligned = false,
                 FirWindow window = FirWindow::Hann,
                 T kaiser_beta = T{0})
        : taps_(taps), block_(block == 0 ? taps : block), aligned_(aligned), window_(window),
          beta_(kaiser_beta) {
        if (!(sample_rate > T{0}))
            throw InvalidSizeException("StreamFilter: sample rate must be positive");
        if (taps_ < 3 || taps_ % 2 == 0)
            throw InvalidSizeException("StreamFilter: taps must be odd and at least 3");
        if (block_ == 0)
            throw InvalidSizeException("StreamFilter: block must be greater than zero");
        detail::validate_mask("StreamFilter", type, sample_rate / T{2}, "fs/2", cutoff_low, cutoff_high);
        detail::validate_transition("StreamFilter", transition);
        if (window_ == FirWindow::Kaiser && !(beta_ >= T{0} && beta_ <= T{50}))
            throw InvalidSizeException("StreamFilter: Kaiser beta must be finite and in [0, 50]");

        design(sample_rate, type, cutoff_low, cutoff_high, transition);

        fft_size_ = 1;
        while (fft_size_ < block_ + taps_ - 1)
            fft_size_ *= 2;
        plan_ = std::make_unique<RealFFTPlan<T>>(fft_size_, Normalization::Inverse);
        ws_ = Workspace<T>(plan_->workspace_size());
        spectrum_.resize(plan_->spectrum_size());
        buffer_.resize(fft_size_);

        // Transform of the taps, zero-padded to the FFT length.
        std::fill(buffer_.begin(), buffer_.end(), T{0});
        std::copy(h_.begin(), h_.end(), buffer_.begin());
        taps_spectrum_.resize(plan_->spectrum_size());
        plan_->execute_forward(buffer_.data(), taps_spectrum_.data(), ws_);

        reset();
    }

    /** @brief Number of filter coefficients. */
    [[nodiscard]] std::size_t taps() const noexcept { return taps_; }

    /** @brief Input samples per FFT block. */
    [[nodiscard]] std::size_t block_size() const noexcept { return block_; }

    /** @brief Length of the FFT used for each block. */
    [[nodiscard]] std::size_t fft_size() const noexcept { return fft_size_; }

    /** @brief Delay of the output with respect to an ideal zero-phase filter: (taps - 1) / 2. */
    [[nodiscard]] std::size_t delay() const noexcept { return (taps_ - 1) / 2; }

    /** @brief Whether the output is aligned with the input (see the constructor). */
    [[nodiscard]] bool aligned() const noexcept { return aligned_; }

    /** @brief The causal coefficients h[0] .. h[taps-1]. */
    [[nodiscard]] const std::vector<T>& impulse_response() const noexcept { return h_; }

    /** @brief The window used for the coefficients. */
    [[nodiscard]] FirWindow window() const noexcept { return window_; }

    /**
     * @brief Kaiser shape parameter for a stop-band attenuation (Kaiser's empirical formula).
     *
     * @param attenuation_db Required stop-band attenuation in dB, positive.
     * @return beta: 0 for attenuation up to 21 dB, 0.5842 (A-21)^0.4 + 0.07886 (A-21) for
     *         21 to 50 dB, and 0.1102 (A-8.7) above 50 dB.
     * @throws InvalidSizeException if the attenuation is not finite and positive, or is
     *         above the range that beta <= 50 can reach (about 120 dB).
     */
    [[nodiscard]] static T kaiser_beta(T attenuation_db) {
        if (!(attenuation_db > T{0} && attenuation_db <= T{120}))
            throw InvalidSizeException("StreamFilter::kaiser_beta: attenuation must be in (0, 120] dB");
        const T a = attenuation_db;
        if (a > T{50})
            return T{0.1102} * (a - T{8.7});
        if (a >= T{21})
            return T{0.5842} * std::pow(a - T{21}, T{0.4}) + T{0.07886} * (a - T{21});
        return T{0};
    }

    /**
     * @brief Number of taps (odd) for a Kaiser-windowed filter with a given attenuation
     *        and transition width (Kaiser's empirical formula).
     *
     * @param attenuation_db Required stop-band attenuation in dB, positive.
     * @param transition     Transition width of the mask, in the unit of the cutoffs, > 0.
     * @param sample_rate    Sampling frequency in the same unit, positive.
     * @return The smallest odd length, at least 3, that the formula gives. The formula is an
     *         estimate: the measured attenuation is checked in the tests, not guaranteed.
     * @throws InvalidSizeException on a non-positive or non-finite argument.
     */
    [[nodiscard]] static std::size_t kaiser_taps(T attenuation_db, T transition, T sample_rate) {
        if (!(transition > T{0}) || !(sample_rate > T{0}))
            throw InvalidSizeException("StreamFilter::kaiser_taps: transition and sample rate must be positive");
        // Normalised transition width in cycles per sample.
        const T df = transition / sample_rate;
        const T raw = (attenuation_db - T{7.95}) / (T{14.36} * df);
        auto n = static_cast<std::size_t>(std::max(T{0}, std::ceil(raw)));
        n = std::max<std::size_t>(n, 2);
        if (n % 2 == 0)
            ++n;
        return n; // odd by construction
    }

    /**
     * @brief Feeds input samples and returns the output samples that are complete.
     *
     * Output is produced in whole blocks of block_size() samples, so the returned vector
     * may be shorter than @p in (it can be empty) and the rest is returned by a later call
     * or by flush().
     */
    [[nodiscard]] std::vector<T> process(std::span<const T> in) {
        pending_.insert(pending_.end(), in.begin(), in.end());
        total_in_ += in.size();
        std::vector<T> out = drain();
        skip_leading(out);
        return out;
    }

    /**
     * @brief Ends the stream: returns the remaining output so that the whole stream
     *        yields exactly N + taps - 1 samples, then resets the filter.
     */
    [[nodiscard]] std::vector<T> flush() {
        const std::size_t target = total_in_ + taps_ - 1;
        const std::size_t before = produced_;
        const std::size_t blocks = (target - before + block_ - 1) / block_;
        pending_.resize(blocks * block_, T{0});
        std::vector<T> out = drain();
        out.resize(target - before);
        skip_leading(out);
        reset();
        return out;
    }

    /** @brief Discards the state (pending input and overlap) and starts a new stream. */
    void reset() {
        pending_.clear();
        tail_.assign(taps_ - 1, T{0});
        total_in_ = 0;
        produced_ = 0;
        skip_ = aligned_ ? delay() : 0;
    }

    /**
     * @brief Zero-phase filtering of a whole finite record, aligned with the input.
     *
     * Output sample n is the filter's response centred on input sample n, so no
     * delay() has to be compensated. The record is first extended by taps - 1 samples on
     * each side according to @p edge (the same modes as FilterPlan), then filtered by
     * overlap-add. Output sample n is therefore sum_k h[k] * x_ext[n + delay() + taps - 1 - k].
     *
     * Resets the stream: do not call it between process() and flush() of a live stream.
     *
     * @param in   The record, of any length.
     * @param edge How the record is extended at both ends.
     * @return     in.size() samples.
     */
    [[nodiscard]] std::vector<T> filter_record(std::span<const T> in,
                                               EdgeMode edge = EdgeMode::Periodic) {
        const std::size_t n = in.size();
        if (n == 0)
            return {};
        const std::size_t pad = taps_ - 1;
        const auto len = static_cast<std::ptrdiff_t>(n);
        std::vector<T> ext(n + 2 * pad);
        for (std::size_t j = 0; j < ext.size(); ++j) {
            const std::ptrdiff_t s = detail::source_index(
                edge, static_cast<std::ptrdiff_t>(j) - static_cast<std::ptrdiff_t>(pad), len);
            ext[j] = s < 0 ? T{0} : in[static_cast<std::size_t>(s)];
        }

        // Use the raw causal response: the offset below does the alignment.
        const bool saved_aligned = aligned_;
        aligned_ = false;
        reset();
        std::vector<T> y = process(ext);
        const std::vector<T> rest = flush();    // flush() also resets the stream
        y.insert(y.end(), rest.begin(), rest.end());
        aligned_ = saved_aligned;
        reset();

        std::vector<T> out(n);
        const std::size_t offset = delay() + pad;
        for (std::size_t i = 0; i < n; ++i)
            out[i] = y[offset + i];
        return out;
    }

private:
    /// Window value at tap k, for the causal filter of taps_ coefficients.
    [[nodiscard]] T window_value(std::size_t k) const {
        if (window_ == FirWindow::Kaiser) {
            // Standard Kaiser window: 1 at the centre, I0(0)/I0(beta) = 1/I0(beta) at the ends.
            const T t = T{2} * static_cast<T>(k) / static_cast<T>(taps_ - 1) - T{1};
            return detail::bessel_i0(beta_ * std::sqrt(std::max(T{0}, T{1} - t * t))) /
                   detail::bessel_i0(beta_);
        }
        // Hann window, with no zero at the ends so that taps = 3 keeps a non-zero centre.
        return T{0.5} - T{0.5} * std::cos(T{2} * std::numbers::pi_v<T> *
                                          static_cast<T>(k + 1) / static_cast<T>(taps_ + 1));
    }

    /// Designs the causal taps from the mask, sampled on a grid much finer than the taps.
    void design(T sample_rate, FilterType type, T cutoff_low, T cutoff_high, T transition) {
        std::size_t grid = 1;
        while (grid < 8 * taps_)
            grid *= 2;

        const T tol = detail::cutoff_tolerance(sample_rate / T{2});
        RealFFTPlan<T> inverse(grid, Normalization::Inverse);
        std::vector<std::complex<T>> gains(inverse.spectrum_size());
        for (std::size_t k = 0; k < gains.size(); ++k) {
            const T f = static_cast<T>(k) * sample_rate / static_cast<T>(grid);
            gains[k] = std::complex<T>{detail::mask_gain(type, f, cutoff_low, cutoff_high, transition, tol), T{0}};
        }
        std::vector<T> zero_phase(grid);
        inverse.execute_inverse(gains.data(), zero_phase.data());

        const std::size_t delay = (taps_ - 1) / 2;
        h_.resize(taps_);
        for (std::size_t k = 0; k < taps_; ++k) {
            const T w = window_value(k);
            // Zero-phase response at lag k - delay, wrapped onto the periodic grid.
            const std::ptrdiff_t lag = static_cast<std::ptrdiff_t>(k) - static_cast<std::ptrdiff_t>(delay);
            const auto g = static_cast<std::ptrdiff_t>(grid);
            const std::size_t idx = static_cast<std::size_t>(((lag % g) + g) % g);
            h_[k] = w * zero_phase[idx];
        }
    }

    /// Removes the leading outputs that the aligned mode does not return.
    void skip_leading(std::vector<T>& out) {
        const std::size_t k = std::min(skip_, out.size());
        out.erase(out.begin(), out.begin() + static_cast<std::ptrdiff_t>(k));
        skip_ -= k;
    }

    /// Processes every complete block of pending_, appending the outputs in order.
    [[nodiscard]] std::vector<T> drain() {
        std::vector<T> out;
        const std::size_t blocks = pending_.size() / block_;
        out.reserve(blocks * block_);
        for (std::size_t b = 0; b < blocks; ++b)
            convolve_block(pending_.data() + b * block_, out);
        pending_.erase(pending_.begin(), pending_.begin() + static_cast<std::ptrdiff_t>(blocks * block_));
        return out;
    }

    /// Overlap-add of one block: appends block_ outputs and updates the tail.
    void convolve_block(const T* x, std::vector<T>& out) {
        std::fill(buffer_.begin(), buffer_.end(), T{0});
        std::copy(x, x + block_, buffer_.begin());
        plan_->execute_forward(buffer_.data(), spectrum_.data(), ws_);
        for (std::size_t k = 0; k < spectrum_.size(); ++k)
            spectrum_[k] *= taps_spectrum_[k];
        plan_->execute_inverse(spectrum_.data(), buffer_.data(), ws_);

        // buffer_[0 .. block_+taps_-2] is the full linear convolution of this block.
        // tail_ accumulates the contributions of earlier blocks that reach beyond the
        // current block. When block_ < taps_ - 1 they reach several blocks ahead, so the
        // accumulator is updated at every position, not only from the previous block.
        for (std::size_t i = 0; i < block_; ++i)
            out.push_back(buffer_[i] + (i < tail_.size() ? tail_[i] : T{0}));
        for (std::size_t i = 0; i < tail_.size(); ++i) {
            const std::size_t j = block_ + i;
            const T fresh = j < buffer_.size() ? buffer_[j] : T{0};
            tail_[i] = fresh + (j < tail_.size() ? tail_[j] : T{0});
        }
        produced_ += block_;
    }

    std::size_t taps_;
    std::size_t block_;
    std::size_t fft_size_ = 0;
    std::vector<T> h_;
    std::unique_ptr<RealFFTPlan<T>> plan_;
    Workspace<T> ws_;
    std::vector<std::complex<T>> taps_spectrum_;
    std::vector<std::complex<T>> spectrum_;
    std::vector<T> buffer_;
    std::vector<T> pending_;
    std::vector<T> tail_;
    std::size_t total_in_ = 0;
    std::size_t produced_ = 0;
    bool aligned_ = false;
    FirWindow window_ = FirWindow::Hann;
    T beta_ = T{0};
    std::size_t skip_ = 0;   ///< Raw outputs still to be discarded (aligned mode only).
};

} // namespace Spectrum
