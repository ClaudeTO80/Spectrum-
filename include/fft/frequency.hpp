#pragma once

/**
 * @file frequency.hpp
 * @brief Frequency axes of the DFT bins, from the number of samples and either the
 *        sampling rate or the duration of the time window.
 *
 * Convention (as numpy.fft.fftfreq and numpy.fft.rfftfreq): for N samples at rate fs,
 * bin k has frequency k * fs / N. The complex axis lists the bins in transform order,
 * so indices above N/2 are negative frequencies. The real axis lists only the
 * N/2 + 1 non-negative bins returned by forward_real().
 *
 * Time window: N samples taken over a window of duration T are taken at t_k = k * T / N,
 * the same periodic grid the DFT assumes. That gives fs = N / T and bin spacing 1 / T.
 * A sampling rate and a duration are therefore interchangeable, but the two are passed
 * through separate functions so a duration is never read as a rate, or the reverse.
 */

#include <cmath>
#include <cstddef>
#include <limits>
#include <concepts>
#include <string>
#include <vector>

#include "exceptions.hpp"

namespace Spectrum {

namespace detail {

/// Validates a strictly positive, finite value (sample rate or duration).
template<std::floating_point T>
void validate_positive(const char* who, const char* what, T value) {
    if (!(value > T{0}) || !(value <= std::numeric_limits<T>::max()))
        throw InvalidSizeException(std::string(who) + ": " + what + " must be finite and positive");
}

/// Validates the number of samples.
inline void validate_samples(const char* who, std::size_t n) {
    if (n == 0)
        throw InvalidSizeException(std::string(who) + ": the number of samples must be greater than zero");
}

} // namespace detail

/**
 * @brief Frequencies of the N complex DFT bins, in transform order.
 *
 * Entry k is k * fs / N for k < (N + 1) / 2 and (k - N) * fs / N otherwise, so the
 * upper half holds the negative frequencies. For even N the entry N/2 is -fs/2.
 *
 * @param n           Number of samples; must be greater than zero.
 * @param sample_rate Sampling rate fs, in Hz or any unit; finite and positive.
 * @throws InvalidSizeException on an invalid argument.
 */
template<std::floating_point T>
[[nodiscard]] std::vector<T> fft_frequencies_from_sample_rate(std::size_t n, T sample_rate) {
    detail::validate_samples("fft_frequencies_from_sample_rate", n);
    detail::validate_positive("fft_frequencies_from_sample_rate", "sample rate", sample_rate);
    const T step = sample_rate / static_cast<T>(n);
    const std::size_t positive_end = (n + 1) / 2;
    std::vector<T> f(n);
    for (std::size_t k = 0; k < n; ++k) {
        const auto signed_k = k < positive_end
            ? static_cast<T>(k)
            : static_cast<T>(k) - static_cast<T>(n);
        f[k] = signed_k * step;
    }
    return f;
}

/**
 * @brief Frequencies of the N/2 + 1 non-negative bins of a real transform.
 *
 * Entry k is k * fs / N for k = 0 .. N/2 (integer division), matching the output of
 * forward_real() for N samples.
 *
 * @param n           Number of samples; must be greater than zero.
 * @param sample_rate Sampling rate fs; finite and positive.
 * @throws InvalidSizeException on an invalid argument.
 */
template<std::floating_point T>
[[nodiscard]] std::vector<T> rfft_frequencies_from_sample_rate(std::size_t n, T sample_rate) {
    detail::validate_samples("rfft_frequencies_from_sample_rate", n);
    detail::validate_positive("rfft_frequencies_from_sample_rate", "sample rate", sample_rate);
    const T step = sample_rate / static_cast<T>(n);
    std::vector<T> f(n / 2 + 1);
    for (std::size_t k = 0; k < f.size(); ++k)
        f[k] = static_cast<T>(k) * step;
    return f;
}

/**
 * @brief Frequencies of the N complex DFT bins for N samples over a time window.
 *
 * Equivalent to fft_frequencies_from_sample_rate(n, n / duration): the spacing is 1 / duration.
 *
 * @param n        Number of samples; must be greater than zero.
 * @param duration Length of the time window T, in seconds or any unit; finite and positive.
 * @throws InvalidSizeException on an invalid argument.
 */
template<std::floating_point T>
[[nodiscard]] std::vector<T> fft_frequencies_from_duration(std::size_t n, T duration) {
    detail::validate_samples("fft_frequencies_from_duration", n);
    detail::validate_positive("fft_frequencies_from_duration", "duration", duration);
    return fft_frequencies_from_sample_rate(n, static_cast<T>(n) / duration);
}

/**
 * @brief Frequencies of the N/2 + 1 non-negative bins for N samples over a time window.
 *
 * Equivalent to rfft_frequencies_from_sample_rate(n, n / duration): the spacing is 1 / duration.
 *
 * @param n        Number of samples; must be greater than zero.
 * @param duration Length of the time window T; finite and positive.
 * @throws InvalidSizeException on an invalid argument.
 */
template<std::floating_point T>
[[nodiscard]] std::vector<T> rfft_frequencies_from_duration(std::size_t n, T duration) {
    detail::validate_samples("rfft_frequencies_from_duration", n);
    detail::validate_positive("rfft_frequencies_from_duration", "duration", duration);
    return rfft_frequencies_from_sample_rate(n, static_cast<T>(n) / duration);
}

} // namespace Spectrum
