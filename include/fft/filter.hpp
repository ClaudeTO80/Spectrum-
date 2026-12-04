#pragma once

/**
 * @file filter.hpp
 * @brief Frequency-domain filtering of real signals and real 2D planes
 *        (for example grayscale images): forward transform, spectral mask,
 *        inverse transform.
 *
 * The filters keep or attenuate whole spectrum bins.
 *
 * 1D: bin k, for k = 0 .. M/2, of an M-sample record sampled at rate fs is
 * associated with frequency f_k = k * fs / M (see FilterPlan). M is the length
 * of the record after edge padding, which equals N for EdgeMode::Periodic.
 *
 * 2D: bin (ky, kx) of a rows x cols plane is associated with the radial
 * frequency r = sqrt(fx^2 + fy^2), where fx = min(kx, cols-kx) / cols and
 * fy = min(ky, rows-ky) / rows, measured in cycles per pixel
 * (see FilterPlan2D).
 *
 * Two limitations follow from the mask being brick-wall (ideal) unless a
 * transition band is given:
 *  - a sinusoid whose frequency is not an integer multiple of the bin spacing
 *    spreads over neighbouring bins (spectral leakage), so part of its energy
 *    can be removed or kept on the wrong side of a cutoff;
 *  - a sharp cutoff produces ringing in the time or space domain (Gibbs
 *    phenomenon), visible as halos along edges in images.
 * A sinusoid with an integer number of cycles over the record is separated
 * exactly.
 *
 * The transition band reduces the second limitation: a raised-cosine edge of
 * width `transition` replaces the step at each cutoff, and the gain falls
 * smoothly from 1 to 0 across it. The cutoff sits at the middle of the
 * transition, where the gain is 0.5. With transition = 0 the mask is the
 * brick-wall mask described above.
 *
 * A third limitation is specific to the discrete transform: it treats the
 * record as periodic. When the first and last samples differ, the seam creates
 * a discontinuity that leaks across the whole spectrum and shows up as large
 * errors at both ends of the record. EdgeMode::Zero and EdgeMode::Reflect pad
 * the record before filtering to move that seam outside the signal, and crop
 * the result afterwards.
 */

#include <algorithm>
#include <cmath>
#include <complex>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <limits>
#include <numbers>
#include <span>
#include <string>
#include <thread>
#include <vector>

#include "exceptions.hpp"
#include "real_nd_plan.hpp"
#include "real_plan.hpp"
#include "shape.hpp"
#include "simple.hpp"
#include "types.hpp"
#include "workspace.hpp"

namespace Spectrum {

/**
 * @brief Shape of the spectral mask applied by the filter functions.
 *
 * Boundaries are inclusive on the kept side, so a low-pass and a high-pass
 * with the same cutoff are exact complements of each other, and so are a
 * band-pass and a band-stop with the same limits.
 */
enum class FilterType : std::uint8_t {
    LowPass,  ///< Keeps f <= cutoff_low.
    HighPass, ///< Keeps f > cutoff_low.
    BandPass, ///< Keeps cutoff_low <= f <= cutoff_high.
    BandStop  ///< Keeps f < cutoff_low or f > cutoff_high.
};

/**
 * @brief How the record is extended beyond its ends before filtering.
 *
 * Padding adds N/2 samples on each side of each axis (so the transform length
 * is about 2N), and the output is cropped back to the input size.
 */
enum class EdgeMode : std::uint8_t {
    Periodic, ///< No padding: the record is treated as one period. Exact for signals with an integer number of cycles; default.
    Zero,     ///< Pad with zeros. Removes the seam, but a non-zero edge becomes a step.
    Reflect   ///< Pad by whole-sample symmetric reflection. Keeps the signal continuous at the seam. Strongest for signals with a trend or an offset (a ramp: edge error about 400 times smaller than Periodic in a test); for an oscillating signal the gain is smaller, and Zero can be better.
};

namespace detail {

/**
 * @brief Tolerance on the comparison of a bin frequency with a cutoff.
 *
 * Bin frequencies are computed as \f$f_k = k\,\Delta f\f$, which carries a rounding error of a
 * few units in the last place of the largest frequency. Without a tolerance, a cutoff equal to a
 * bin frequency could fall on either side of it depending on that rounding. The tolerance is
 *
 * \f[
 *   \mathrm{tol} = 16\, \varepsilon_{\mathrm{mach}}\, f_{\max},
 * \f]
 *
 * where \f$f_{\max}\f$ is the largest frequency of the axis: \f$f_s/2\f$ in 1D, \f$\sqrt{1/2}\f$ in 2D.
 * For double precision \f$\varepsilon_{\mathrm{mach}} \approx 2.2\times 10^{-16}\f$.
 *
 * @tparam T  Floating-point precision.
 * @param scale Largest frequency of the axis, in the unit of the cutoffs.
 * @return The tolerance, in the same unit as @p scale.
 * @see keep_frequency
 */
template<std::floating_point T>
[[nodiscard]] constexpr T cutoff_tolerance(T scale) noexcept {
    return T{16} * std::numeric_limits<T>::epsilon() * scale;
}

/**
 * @brief Whether a frequency survives the brick-wall mask of the given type.
 *
 * Used when the transition width is zero. The four types are exact complements of each other for
 * every tolerance: LowPass keeps \f$f \le f_c + \mathrm{tol}\f$ and HighPass keeps
 * \f$f > f_c + \mathrm{tol}\f$; BandPass keeps \f$[f_l - \mathrm{tol},\, f_h + \mathrm{tol}]\f$
 * and BandStop keeps the rest.
 *
 * @tparam T   Floating-point precision.
 * @param type Shape of the mask.
 * @param f    Frequency of the bin.
 * @param lo   Lower cutoff (the only cutoff for LowPass and HighPass).
 * @param hi   Upper cutoff, used by BandPass and BandStop only.
 * @param tol  Tolerance from cutoff_tolerance().
 * @return true if the bin is kept, false if it is removed.
 */
template<std::floating_point T>
[[nodiscard]] constexpr bool keep_frequency(FilterType type, T f, T lo, T hi, T tol) noexcept {
    switch (type) {
    case FilterType::LowPass:
        return f <= lo + tol;
    case FilterType::HighPass:
        return f > lo + tol;
    case FilterType::BandPass:
        return f >= lo - tol && f <= hi + tol;
    case FilterType::BandStop:
        return f < lo - tol || f > hi + tol;
    }
    return false;
}

/**
 * @brief Validates the cutoffs against the admissible range \f$[0, f_{\max}]\f$.
 *
 * The checks are written as negated comparisons, so that NaN is rejected as well.
 *
 * @tparam T        Floating-point precision.
 * @param who       Name of the public function, used in the error message.
 * @param type      Shape of the mask; decides whether @p cutoff_high is checked.
 * @param max_cutoff Largest admissible cutoff, in the unit of the cutoffs.
 * @param limit_text Description of @p max_cutoff for the error message, for example "fs/2".
 * @param cutoff_low  Lower cutoff; must lie in [0, max_cutoff].
 * @param cutoff_high Upper cutoff; for BandPass and BandStop it must lie in [cutoff_low, max_cutoff].
 * @throws InvalidSizeException if a cutoff is out of range or the band is inverted.
 */
template<std::floating_point T>
void validate_mask(const char* who, FilterType type, T max_cutoff,
                   const char* limit_text, T cutoff_low, T cutoff_high) {
    const std::string range = std::string("[0, ") + limit_text + "]";
    if (!(cutoff_low >= T{0} && cutoff_low <= max_cutoff))
        throw InvalidSizeException(std::string(who) + ": cutoff_low must lie in " + range);

    const bool is_band = (type == FilterType::BandPass || type == FilterType::BandStop);
    if (is_band && !(cutoff_high >= cutoff_low && cutoff_high <= max_cutoff))
        throw InvalidSizeException(std::string(who) + ": cutoff_high must lie in [cutoff_low, " +
                                   limit_text + "]");
}

/**
 * @brief Rising raised-cosine edge, the building block of every transition band.
 *
 * With \f$h\f$ the half width, \f$e\f$ the edge and \f$x = \mathrm{clamp}\!\left(\frac{f - (e - h)}{2h}, 0, 1\right)\f$:
 *
 * \f[
 *   S(f) = \tfrac{1}{2}\left[1 - \cos(\pi x)\right].
 * \f]
 *
 * \f$S\f$ is 0 at or below \f$e - h\f$, 1 at or above \f$e + h\f$, and exactly 0.5 at \f$e\f$.
 * Its derivative is continuous at both ends, so the transition has no kink.
 *
 * @tparam T          Floating-point precision.
 * @param f           Frequency at which the edge is evaluated.
 * @param edge        Centre of the edge (the cutoff).
 * @param half_width  Half of the transition width; must be positive.
 * @return The step value, in [0, 1].
 */
template<std::floating_point T>
[[nodiscard]] T raised_cosine_step(T f, T edge, T half_width) noexcept {
    const T x = std::clamp((f - (edge - half_width)) / (T{2} * half_width), T{0}, T{1});
    return T{0.5} * (T{1} - std::cos(std::numbers::pi_v<T> * x));
}

/**
 * @brief Gain of the spectral mask at frequency @p f, in [0, 1].
 *
 * With transition width zero the gain is the indicator of keep_frequency(). Otherwise each cutoff
 * becomes a raised-cosine edge \f$S(f)\f$ of width \f$\Delta f\f$ (see raised_cosine_step()) and the
 * gain of each type is built from the edges:
 *
 * \f[
 * \begin{aligned}
 *   G_{\mathrm{LowPass}}(f)  &= 1 - S(f; f_l), \\
 *   G_{\mathrm{HighPass}}(f) &= S(f; f_l), \\
 *   G_{\mathrm{BandPass}}(f) &= S(f; f_l)\,\bigl(1 - S(f; f_h)\bigr), \\
 *   G_{\mathrm{BandStop}}(f) &= 1 - S(f; f_l)\,\bigl(1 - S(f; f_h)\bigr).
 * \end{aligned}
 * \f]
 *
 * Each gain equals 0.5 at its cutoff. The product of two edges is what makes a band-pass narrower
 * than the distance between the cutoffs when the transition is wide.
 *
 * @tparam T         Floating-point precision.
 * @param type       Shape of the mask.
 * @param f          Frequency of the bin.
 * @param lo         Lower cutoff.
 * @param hi         Upper cutoff (BandPass and BandStop).
 * @param transition Width of the transition band; zero selects the brick-wall mask.
 * @param tol        Tolerance from cutoff_tolerance(), used only when @p transition is zero.
 * @return The gain, in [0, 1].
 * @see FilterPlan
 */
template<std::floating_point T>
[[nodiscard]] T mask_gain(FilterType type, T f, T lo, T hi, T transition, T tol) noexcept {
    if (!(transition > T{0}))
        return keep_frequency(type, f, lo, hi, tol) ? T{1} : T{0};

    const T half = transition / T{2};
    const T rising_lo = raised_cosine_step(f, lo, half);
    switch (type) {
    case FilterType::LowPass:
        return T{1} - rising_lo;
    case FilterType::HighPass:
        return rising_lo;
    case FilterType::BandPass:
        return rising_lo * (T{1} - raised_cosine_step(f, hi, half));
    case FilterType::BandStop:
        return T{1} - rising_lo * (T{1} - raised_cosine_step(f, hi, half));
    }
    return T{0};
}

/**
 * @brief Validates a transition width: finite and not negative.
 *
 * @tparam T         Floating-point precision.
 * @param who        Name of the public function, used in the error message.
 * @param transition Transition width, in the unit of the cutoffs.
 * @throws InvalidSizeException otherwise.
 */
template<std::floating_point T>
void validate_transition(const char* who, T transition) {
    if (!(transition >= T{0} && transition <= std::numeric_limits<T>::max()))
        throw InvalidSizeException(std::string(who) + ": transition width must be finite and >= 0");
}

/**
 * @brief Number of samples added on each side of an axis of length @p n.
 *
 * \f[
 *   p(n) = \begin{cases} 0 & \text{Periodic}, \\ \lfloor n/2 \rfloor & \text{Zero, Reflect}. \end{cases}
 * \f]
 *
 * @param edge Edge mode.
 * @param n    Axis length.
 * @return The padding per side.
 */
[[nodiscard]] constexpr std::size_t edge_pad(EdgeMode edge, std::size_t n) noexcept {
    return edge == EdgeMode::Periodic ? std::size_t{0} : n / 2;
}

/**
 * @brief Length of an axis after padding: \f$n + 2\,p(n)\f$.
 *
 * @param n    Axis length; must be greater than zero.
 * @param edge Edge mode.
 * @return The length of the transformed axis.
 * @throws InvalidSizeException if @p n is zero.
 */
[[nodiscard]] inline std::size_t padded_length(std::size_t n, EdgeMode edge) {
    if (n == 0)
        throw InvalidSizeException("filter: axis length must be greater than zero");
    return n + 2 * edge_pad(edge, n);
}

/**
 * @brief Source sample for position @p j of an axis of length @p n, where @p j may lie outside
 *        \f$[0, n)\f$ because of padding.
 *
 * Periodic wraps: \f$m = j \bmod n\f$. Reflect uses whole-sample symmetric reflection with period
 * \f$2(n-1)\f$: with \f$m = j \bmod 2(n-1)\f$, the source is \f$m\f$ if \f$m < n\f$ and
 * \f$2(n-1) - m\f$ otherwise. For \f$n = 1\f$ the only sample is returned. Zero returns -1, which the
 * caller turns into a zero sample.
 *
 * @param edge Edge mode.
 * @param j    Position, relative to the start of the axis (negative before it).
 * @param n    Axis length.
 * @return Index in \f$[0, n)\f$, or -1 for a zero sample.
 */
[[nodiscard]] constexpr std::ptrdiff_t source_index(EdgeMode edge, std::ptrdiff_t j,
                                                    std::ptrdiff_t n) noexcept {
    if (j >= 0 && j < n)
        return j;
    switch (edge) {
    case EdgeMode::Periodic: {
        std::ptrdiff_t m = j % n;
        return m < 0 ? m + n : m;
    }
    case EdgeMode::Zero:
        return -1;
    case EdgeMode::Reflect: {
        if (n == 1)
            return 0;
        const std::ptrdiff_t period = 2 * (n - 1); // whole-sample symmetric reflection
        std::ptrdiff_t m = j % period;
        if (m < 0)
            m += period;
        return m < n ? m : period - m;
    }
    }
    return -1;
}

} // namespace detail

/**
 * @brief Reusable 1D filter: the length-dependent work (transform plan and mask) is done once,
 *        so repeated filtering of records of the same length is cheaper.
 *
 * @details
 * For a record \f$x_0 \dots x_{N-1}\f$ sampled at \f$f_s\f$, the steps of execute() are:
 *
 * \f[
 *   X_k = \sum_{n} \tilde{x}_n\, e^{-2\pi i kn/M}, \qquad
 *   Y_k = G_k X_k, \qquad
 *   y_n = \frac{1}{M} \sum_{k} Y_k\, e^{+2\pi i kn/M},
 * \f]
 *
 * where \f$\tilde{x}\f$ is the record after edge padding (\f$M = N\f$ for EdgeMode::Periodic,
 * \f$M = N + 2\lfloor N/2 \rfloor\f$ otherwise), and \f$G_k\f$ is the gain of bin \f$k\f$ at
 * \f$f_k = k f_s / M\f$ (see detail::mask_gain). The gains are computed once, in the constructor,
 * and stored in gain_.
 *
 * The transform is a RealFFTPlan, so only the \f$M/2 + 1\f$ non-redundant bins are stored and
 * multiplied. The output is the last \f$N\f$ samples of the inverse, after cropping the padding.
 *
 * \dot
 * digraph filter_execute {
 *     rankdir=LR;
 *     node [shape=box, style="rounded,filled", fontname="Helvetica", fontsize=10,
 *           fillcolor="#eef4fb", color="#4a6fa5"];
 *     edge [fontname="Helvetica", fontsize=9, color="#555555"];
 *
 *     in    [label="in: N samples", fillcolor="#ffffff"];
 *     pad   [label="pad into ws.real_data()\n(source_index per sample)"];
 *     fwd   [label="plan_.execute_forward\n-> ws.spectrum_data()"];
 *     gain  [label="bin k: spectrum[k] *= gain_[k]\n(zero bins are cleared)"];
 *     inv   [label="plan_.execute_inverse\n-> ws.real_data()"];
 *     out   [label="out: copy N samples\nfrom offset pad", fillcolor="#ffffff"];
 *     in -> pad -> fwd -> gain -> inv -> out;
 * }
 * \enddot
 *
 * Costs: one forward and one inverse real transform of length M per record, plus M multiplications
 * for the mask. The plan is immutable after construction, so it can be shared between threads; each
 * thread must use its own input, output and Workspace.
 *
 * @see FilterPlan2D, filter_real, StreamFilter, Workspace, EdgeMode, FilterType
 * @tparam T Precision, @c float or @c double.
 */
template<std::floating_point T>
class FilterPlan {
public:
    /**
     * @brief Builds the plan for records of @p size samples.
     * @param size        Number of samples per record; must be greater than zero.
     * @param sample_rate Sampling frequency fs, in the same unit as the cutoffs; positive.
     * @param type        Shape of the mask.
     * @param cutoff_low  Lower cutoff, in [0, fs/2].
     * @param cutoff_high Upper cutoff for BandPass and BandStop, in [cutoff_low, fs/2].
     * @param transition  Width of the raised-cosine transition band; finite and >= 0.
     *                    Zero gives the brick-wall mask.
     * @param edge        How the record is extended before filtering.
     * @throws InvalidSizeException on an invalid size, sample rate, cutoff or transition.
     */
    FilterPlan(std::size_t size,
               T sample_rate,
               FilterType type,
               T cutoff_low,
               T cutoff_high = T{0},
               T transition = T{0},
               EdgeMode edge = EdgeMode::Periodic)
        : size_(size),
          pad_(detail::edge_pad(edge, size)),
          edge_(edge),
          plan_(detail::padded_length(size, edge), Normalization::Inverse) {
        if (!(sample_rate > T{0}))
            throw InvalidSizeException("FilterPlan: sample rate must be positive");
        detail::validate_mask("FilterPlan", type, sample_rate / T{2}, "fs/2", cutoff_low, cutoff_high);
        detail::validate_transition("FilterPlan", transition);

        const std::size_t m = plan_.size();
        const T bin_width = sample_rate / static_cast<T>(m);
        const T tol = detail::cutoff_tolerance(sample_rate / T{2});
        gain_.resize(plan_.spectrum_size());
        for (std::size_t k = 0; k < gain_.size(); ++k) {
            const T f = static_cast<T>(k) * bin_width;
            gain_[k] = detail::mask_gain(type, f, cutoff_low, cutoff_high, transition, tol);
        }
    }

    /**
     * @brief Number of samples per record.
     * @return size(), the record length N.
     */
    [[nodiscard]] std::size_t size() const noexcept { return size_; }

    /**
     * @brief Length of the padded record actually transformed.
     * @return size() for EdgeMode::Periodic, otherwise size() + 2*floor(size()/2).
     */
    [[nodiscard]] std::size_t padded_size() const noexcept { return plan_.size(); }

    /**
     * @brief Edge mode of the plan.
     * @return The EdgeMode given at construction.
     */
    [[nodiscard]] EdgeMode edge() const noexcept { return edge_; }

    /**
     * @brief Complex scratch elements needed by the transform inside execute().
     * @return The workspace capacity of the underlying real transform.
     */
    [[nodiscard]] std::size_t workspace_size() const noexcept { return plan_.workspace_size(); }

    /**
     * @brief Creates a workspace with every buffer execute() needs for this plan.
     *
     * Buffers are sized for the plan, so execute() on the returned workspace does not
     * allocate. Reuse it across calls to the same plan.
     */
    [[nodiscard]] Workspace<T> make_workspace() const {
        return Workspace<T>(workspace_size(), plan_.spectrum_size(), pad_ != 0 ? plan_.size() : 0);
    }

    /**
     * @brief Filters one record, reusing the caller's workspace for every buffer.
     *
     * Grows any buffer of @p ws that is too small (see make_workspace()); once the
     * workspace is large enough the call performs no heap allocation.
     *
     * @param in  size() samples; must not overlap @p out.
     * @param out size() samples.
     * @param ws  Workspace. Not shared with another call running at the same time.
     * @throws InvalidSizeException if a span does not hold size() samples.
     */
    void execute(std::span<const T> in, std::span<T> out, Workspace<T>& ws) const {
        if (in.size() != size_ || out.size() != size_)
            throw InvalidSizeException("FilterPlan::execute: input and output must hold size() samples");

        const std::size_t m = plan_.size();
        const std::size_t spectrum_n = plan_.spectrum_size();
        if (ws.capacity() < workspace_size())
            ws.resize(workspace_size());
        if (ws.spectrum_capacity() < spectrum_n)
            ws.resize_spectrum(spectrum_n);
        if (pad_ != 0 && ws.real_capacity() < m)
            ws.resize_real(m);
        std::complex<T>* spectrum = ws.spectrum_data();
        T* buf = pad_ != 0 ? ws.real_data() : nullptr;

        const T* src = in.data();
        if (pad_ != 0) {
            const auto n = static_cast<std::ptrdiff_t>(size_);
            const auto p = static_cast<std::ptrdiff_t>(pad_);
            for (std::size_t j = 0; j < m; ++j) {
                const std::ptrdiff_t s = detail::source_index(edge_, static_cast<std::ptrdiff_t>(j) - p, n);
                buf[j] = s < 0 ? T{0} : in[static_cast<std::size_t>(s)];
            }
            src = buf;
        }

        plan_.execute_forward(src, spectrum, ws);
        for (std::size_t k = 0; k < spectrum_n; ++k) {
            const T gain = gain_[k];
            if (gain == T{0})
                spectrum[k] = std::complex<T>{T{0}, T{0}};
            else if (gain != T{1})
                spectrum[k] *= gain;
        }

        if (pad_ == 0) {
            plan_.execute_inverse(spectrum, out.data(), ws);
            return;
        }
        // The forward input is no longer needed, so the inverse reuses the real buffer.
        plan_.execute_inverse(spectrum, buf, ws);
        std::copy(buf + pad_, buf + pad_ + size_, out.begin());
    }

    /**
     * @brief Filters @p count consecutive records with one workspace.
     *
     * Record r occupies samples [r * size(), (r + 1) * size()) of both spans. The
     * records are processed in order on the calling thread, so the call performs no
     * heap allocation once @p ws is large enough (see make_workspace()).
     *
     * @param in    count * size() samples; must not overlap @p out.
     * @param out   count * size() samples.
     * @param count Number of records; zero does nothing.
     * @param ws    Workspace, reused for every record.
     * @throws InvalidSizeException if a span does not hold count * size() samples.
     */
    void execute_batch(std::span<const T> in, std::span<T> out, std::size_t count,
                       Workspace<T>& ws) const {
        if (count != 0 && size_ > std::numeric_limits<std::size_t>::max() / count)
            throw InvalidSizeException("FilterPlan::execute_batch: count * size() overflows");
        const std::size_t total = count * size_;
        if (in.size() != total || out.size() != total)
            throw InvalidSizeException("FilterPlan::execute_batch: spans must hold count * size() samples");
        for (std::size_t r = 0; r < count; ++r)
            execute(in.subspan(r * size_, size_), out.subspan(r * size_, size_), ws);
    }

    /**
     * @brief Filters @p count consecutive records on several threads.
     *
     * The records are split into contiguous blocks, one per thread. The plan is
     * immutable, so the threads share it without locking; each thread makes its own
     * workspace with make_workspace(). The result is identical to the sequential
     * overload, record by record.
     *
     * @param in      count * size() samples; must not overlap @p out.
     * @param out     count * size() samples.
     * @param count   Number of records; zero does nothing.
     * @param threads Number of threads. Zero uses std::thread::hardware_concurrency(),
     *                or 1 if that is unknown. Values above @p count are reduced to @p count.
     * @throws InvalidSizeException as the sequential overload. If a worker throws, the
     *         first exception is rethrown after all threads have finished.
     */
    void execute_batch(std::span<const T> in, std::span<T> out, std::size_t count,
                       unsigned threads) const {
        if (count != 0 && size_ > std::numeric_limits<std::size_t>::max() / count)
            throw InvalidSizeException("FilterPlan::execute_batch: count * size() overflows");
        const std::size_t total = count * size_;
        if (in.size() != total || out.size() != total)
            throw InvalidSizeException("FilterPlan::execute_batch: spans must hold count * size() samples");
        if (count == 0)
            return;

        if (threads == 0) {
            threads = std::thread::hardware_concurrency();
            if (threads == 0)
                threads = 1;
        }
        if (threads > count)
            threads = static_cast<unsigned>(count);
        if (threads == 1) {
            Workspace<T> ws = make_workspace();
            execute_batch(in, out, count, ws);
            return;
        }

        std::vector<std::exception_ptr> errors(threads);
        auto run_block = [&](unsigned t) {
            const std::size_t begin = count * t / threads;
            const std::size_t end = count * (t + 1) / threads;
            try {
                Workspace<T> ws = make_workspace();
                execute_batch(in.subspan(begin * size_, (end - begin) * size_),
                              out.subspan(begin * size_, (end - begin) * size_),
                              end - begin, ws);
            } catch (...) {
                errors[t] = std::current_exception();
            }
        };

        std::vector<std::thread> workers;
        workers.reserve(threads - 1);
        try {
            for (unsigned t = 1; t < threads; ++t)
                workers.emplace_back(run_block, t);
        } catch (...) {
            // Thread creation failed: finish the blocks that did start, then report.
            run_block(0);
            for (auto& w : workers)
                w.join();
            throw;
        }
        run_block(0);
        for (auto& w : workers)
            w.join();
        for (const auto& e : errors)
            if (e)
                std::rethrow_exception(e);
    }

    /**
     * @brief Filters one record, allocating the workspace internally.
     * @return The filtered record, of size() samples.
     */
    [[nodiscard]] std::vector<T> execute(std::span<const T> in) const {
        Workspace<T> ws = make_workspace();
        std::vector<T> out(size_);
        execute(in, std::span<T>(out), ws);
        return out;
    }

private:
    std::size_t size_;
    std::size_t pad_;
    EdgeMode edge_;
    RealFFTPlan<T> plan_;
    std::vector<T> gain_;
};

/**
 * @brief Reusable 2D filter for row-major real planes, with a radial mask in cycles
 *        per pixel. Same contract as FilterPlan.
 *
 * With a padding mode, each axis is extended by rows/2 (cols/2) samples per side, and
 * the radial frequencies are those of the padded plane, which has the same pixel spacing.
 *
 * @tparam T Precision, @c float or @c double.
 */
template<std::floating_point T>
class FilterPlan2D {
public:
    /**
     * @brief Builds the plan for planes of rows x cols samples.
     * @param cutoff_low  Lower cutoff in cycles per pixel, in [0, sqrt(0.5)].
     * @param cutoff_high Upper cutoff for BandPass and BandStop, in [cutoff_low, sqrt(0.5)].
     * @param transition  Width of the transition band in cycles per pixel; finite and >= 0.
     * @param edge        How each axis is extended before filtering.
     * @throws InvalidSizeException if a dimension is zero or a parameter is out of range.
     */
    FilterPlan2D(std::size_t rows,
                 std::size_t cols,
                 FilterType type,
                 T cutoff_low,
                 T cutoff_high = T{0},
                 T transition = T{0},
                 EdgeMode edge = EdgeMode::Periodic)
        : rows_(rows),
          cols_(cols),
          pad_r_(detail::edge_pad(edge, rows)),
          pad_c_(detail::edge_pad(edge, cols)),
          edge_(edge),
          plan_(Shape<2>({detail::padded_length(rows, edge), detail::padded_length(cols, edge)}),
                Normalization::Inverse) {
        detail::validate_mask("FilterPlan2D", type, std::sqrt(T{0.5}), "sqrt(0.5)",
                              cutoff_low, cutoff_high);
        detail::validate_transition("FilterPlan2D", transition);

        const std::size_t big_rows = plan_.spectrum_shape().extent(0);
        const std::size_t half = plan_.spectrum_shape().extent(1);
        const std::size_t full_rows = padded_rows();
        const std::size_t full_cols = padded_cols();
        const T inv_rows = T{1} / static_cast<T>(full_rows);
        const T inv_cols = T{1} / static_cast<T>(full_cols);
        const T tol = detail::cutoff_tolerance(std::sqrt(T{0.5}));
        gain_.resize(big_rows * half);
        for (std::size_t ky = 0; ky < big_rows; ++ky) {
            const T fy = static_cast<T>(std::min(ky, full_rows - ky)) * inv_rows;
            for (std::size_t kx = 0; kx < half; ++kx) {
                const T fx = static_cast<T>(std::min(kx, full_cols - kx)) * inv_cols;
                gain_[ky * half + kx] = detail::mask_gain(type, std::sqrt(fx * fx + fy * fy),
                                                          cutoff_low, cutoff_high, transition, tol);
            }
        }
    }

    /**
     * @brief Number of rows of the input plane.
     * @return The row count.
     */
    [[nodiscard]] std::size_t rows() const noexcept { return rows_; }

    /**
     * @brief Number of columns of the input plane.
     * @return The column count.
     */
    [[nodiscard]] std::size_t cols() const noexcept { return cols_; }

    /**
     * @brief Edge mode of the plan.
     * @return The EdgeMode given at construction.
     */
    [[nodiscard]] EdgeMode edge() const noexcept { return edge_; }

    /**
     * @brief Scratch elements needed by the workspace overload of execute().
     * @return The workspace capacity of the underlying 2D transform.
     */
    [[nodiscard]] std::size_t workspace_size() const noexcept { return plan_.workspace_size(); }

    /**
     * @brief Filters one plane, reusing the caller's workspace for the transform.
     * @param in  rows()*cols() samples, row-major; must not overlap @p out.
     * @param out rows()*cols() samples, row-major.
     * @param ws  Workspace, grown if smaller. Not shared with another call at the same time.
     * @throws InvalidSizeException if a span does not hold rows()*cols() samples.
     */
    void execute(std::span<const T> in, std::span<T> out, Workspace<T>& ws) const {
        const std::size_t count = rows_ * cols_;
        if (in.size() != count || out.size() != count)
            throw InvalidSizeException("FilterPlan2D::execute: input and output must hold rows*cols samples");

        const bool padded = pad_r_ != 0 || pad_c_ != 0;
        const std::size_t big_r = padded_rows();
        const std::size_t big_c = padded_cols();
        const std::size_t real_n = padded ? big_r * big_c : 0;
        const std::size_t spectrum_n = plan_.spectrum_size();
        if (ws.capacity() < workspace_size())
            ws.resize(workspace_size());
        if (ws.spectrum_capacity() < spectrum_n)
            ws.resize_spectrum(spectrum_n);
        if (ws.real_capacity() < real_n)
            ws.resize_real(real_n);
        std::complex<T>* spectrum = ws.spectrum_data();
        T* buf = padded ? ws.real_data() : nullptr;

        const T* src = in.data();
        if (padded) {
            const auto nr = static_cast<std::ptrdiff_t>(rows_);
            const auto nc = static_cast<std::ptrdiff_t>(cols_);
            const auto pr = static_cast<std::ptrdiff_t>(pad_r_);
            const auto pc = static_cast<std::ptrdiff_t>(pad_c_);
            for (std::size_t r = 0; r < big_r; ++r) {
                const std::ptrdiff_t sr = detail::source_index(edge_, static_cast<std::ptrdiff_t>(r) - pr, nr);
                for (std::size_t c = 0; c < big_c; ++c) {
                    const std::ptrdiff_t sc = detail::source_index(edge_, static_cast<std::ptrdiff_t>(c) - pc, nc);
                    buf[r * big_c + c] = (sr < 0 || sc < 0)
                        ? T{0}
                        : in[static_cast<std::size_t>(sr) * cols_ + static_cast<std::size_t>(sc)];
                }
            }
            src = buf;
        }

        plan_.execute_forward(src, spectrum, ws);
        for (std::size_t i = 0; i < spectrum_n; ++i) {
            const T gain = gain_[i];
            if (gain == T{0})
                spectrum[i] = std::complex<T>{T{0}, T{0}};
            else if (gain != T{1})
                spectrum[i] *= gain;
        }

        if (!padded) {
            plan_.execute_inverse(spectrum, out.data(), ws);
            return;
        }
        // The forward input is no longer needed, so the inverse reuses the real buffer.
        plan_.execute_inverse(spectrum, buf, ws);
        for (std::size_t r = 0; r < rows_; ++r)
            for (std::size_t c = 0; c < cols_; ++c)
                out[r * cols_ + c] = buf[(r + pad_r_) * big_c + (c + pad_c_)];
    }

    /**
     * @brief Creates a workspace with every buffer execute() needs for this plan.
     *
     * Buffers are sized for the plan, so execute() on the returned workspace does not
     * allocate. Reuse it across calls to the same plan.
     */
    [[nodiscard]] Workspace<T> make_workspace() const {
        const bool padded = pad_r_ != 0 || pad_c_ != 0;
        return Workspace<T>(workspace_size(), plan_.spectrum_size(), padded ? padded_rows() * padded_cols() : 0);
    }

    /**
     * @brief Filters @p count consecutive planes with one workspace.
     *
     * Plane p occupies samples [p * rows() * cols(), (p + 1) * rows() * cols()) of both
     * spans. The planes are processed in order on the calling thread, so the call
     * performs no heap allocation once @p ws is large enough (see make_workspace()).
     *
     * @param in    count * rows() * cols() samples; must not overlap @p out.
     * @param out   count * rows() * cols() samples.
     * @param count Number of planes; zero does nothing.
     * @param ws    Workspace, reused for every plane.
     * @throws InvalidSizeException if a span does not hold count * rows() * cols() samples.
     */
    void execute_batch(std::span<const T> in, std::span<T> out, std::size_t count,
                       Workspace<T>& ws) const {
        const std::size_t plane = rows_ * cols_;
        if (count != 0 && plane > std::numeric_limits<std::size_t>::max() / count)
            throw InvalidSizeException("FilterPlan2D::execute_batch: count * rows * cols overflows");
        const std::size_t total = count * plane;
        if (in.size() != total || out.size() != total)
            throw InvalidSizeException("FilterPlan2D::execute_batch: spans must hold count * rows * cols samples");
        for (std::size_t p = 0; p < count; ++p)
            execute(in.subspan(p * plane, plane), out.subspan(p * plane, plane), ws);
    }

    /**
     * @brief Filters @p count consecutive planes on several threads.
     *
     * The planes are split into contiguous blocks, one per thread. The plan is immutable,
     * so the threads share it without locking; each thread makes its own workspace with
     * make_workspace(). The result is identical to the sequential overload.
     *
     * @param in      count * rows() * cols() samples; must not overlap @p out.
     * @param out     count * rows() * cols() samples.
     * @param count   Number of planes; zero does nothing.
     * @param threads Number of threads. Zero uses std::thread::hardware_concurrency(),
     *                or 1 if that is unknown. Values above @p count are reduced to @p count.
     * @throws InvalidSizeException as the sequential overload. If a worker throws, the
     *         first exception is rethrown after all threads have finished.
     */
    void execute_batch(std::span<const T> in, std::span<T> out, std::size_t count,
                       unsigned threads) const {
        const std::size_t plane = rows_ * cols_;
        if (count != 0 && plane > std::numeric_limits<std::size_t>::max() / count)
            throw InvalidSizeException("FilterPlan2D::execute_batch: count * rows * cols overflows");
        const std::size_t total = count * plane;
        if (in.size() != total || out.size() != total)
            throw InvalidSizeException("FilterPlan2D::execute_batch: spans must hold count * rows * cols samples");
        if (count == 0)
            return;

        if (threads == 0) {
            threads = std::thread::hardware_concurrency();
            if (threads == 0)
                threads = 1;
        }
        if (threads > count)
            threads = static_cast<unsigned>(count);
        if (threads == 1) {
            Workspace<T> ws = make_workspace();
            execute_batch(in, out, count, ws);
            return;
        }

        std::vector<std::exception_ptr> errors(threads);
        auto run_block = [&](unsigned t) {
            const std::size_t begin = count * t / threads;
            const std::size_t end = count * (t + 1) / threads;
            try {
                Workspace<T> ws = make_workspace();
                execute_batch(in.subspan(begin * plane, (end - begin) * plane),
                              out.subspan(begin * plane, (end - begin) * plane),
                              end - begin, ws);
            } catch (...) {
                errors[t] = std::current_exception();
            }
        };

        std::vector<std::thread> workers;
        workers.reserve(threads - 1);
        try {
            for (unsigned t = 1; t < threads; ++t)
                workers.emplace_back(run_block, t);
        } catch (...) {
            // Thread creation failed: finish the blocks that did start, then report.
            run_block(0);
            for (auto& w : workers)
                w.join();
            throw;
        }
        run_block(0);
        for (auto& w : workers)
            w.join();
        for (const auto& e : errors)
            if (e)
                std::rethrow_exception(e);
    }

    /**
     * @brief Filters one plane, allocating the workspace internally.
     * @return The filtered plane, row-major, rows()*cols() samples.
     */
    [[nodiscard]] std::vector<T> execute(std::span<const T> in) const {
        Workspace<T> ws = make_workspace();
        std::vector<T> out(rows_ * cols_);
        execute(in, std::span<T>(out), ws);
        return out;
    }

private:
    [[nodiscard]] std::size_t padded_rows() const noexcept { return rows_ + 2 * pad_r_; }
    [[nodiscard]] std::size_t padded_cols() const noexcept { return cols_ + 2 * pad_c_; }

    std::size_t rows_;
    std::size_t cols_;
    std::size_t pad_r_;
    std::size_t pad_c_;
    EdgeMode edge_;
    RealFFTPlanND<T, 2> plan_;
    std::vector<T> gain_;
};

/**
 * @brief Filters a real signal in the frequency domain.
 *
 * Applies the pipeline forward transform -> spectral mask -> inverse transform,
 * through a FilterPlan built for the input length. A mask that keeps every bin with
 * EdgeMode::Periodic returns the input unchanged.
 *
 * To filter several records of the same length, build a FilterPlan once instead.
 *
 * @tparam T          Precision, @c float or @c double.
 * @param input       Real samples; must not be empty.
 * @param sample_rate Sampling frequency fs, in the same unit as the cutoffs
 *                    (for example Hz); must be positive.
 * @param type        Shape of the mask.
 * @param cutoff_low  Lower cutoff for LowPass, HighPass, BandPass and BandStop.
 *                    Must lie in [0, fs/2].
 * @param cutoff_high Upper cutoff, used by BandPass and BandStop only. Must lie
 *                    in [cutoff_low, fs/2]. Ignored by the other types.
 * @param transition  Width of the raised-cosine transition band around each
 *                    cutoff, in the same unit as the cutoffs. Zero (default) gives
 *                    the brick-wall mask. Must be finite and not negative.
 * @param edge        How the record is extended before filtering. The default,
 *                    EdgeMode::Periodic, does no padding.
 * @return The filtered signal, of the same length as @p input.
 * @throws InvalidSizeException if @p input is empty, @p sample_rate is not
 *         positive, a cutoff is outside its admissible range, or @p transition
 *         is negative or not finite. NaN values are rejected.
 */
template<std::floating_point T>
[[nodiscard]] std::vector<T> filter_real(std::span<const T> input,
                                         T sample_rate,
                                         FilterType type,
                                         T cutoff_low,
                                         T cutoff_high = T{0},
                                         T transition = T{0},
                                         EdgeMode edge = EdgeMode::Periodic) {
    if (input.empty())
        throw InvalidSizeException("filter_real: input must not be empty");
    const FilterPlan<T> plan(input.size(), sample_rate, type, cutoff_low, cutoff_high,
                             transition, edge);
    return plan.execute(input);
}

/**
 * @brief Overload for std::vector; same behaviour as the span overload.
 *
 * @tparam T          Floating-point precision.
 * @param input       Samples of the signal.
 * @param sample_rate Sampling frequency \f$f_s\f$, positive.
 * @param type        Shape of the mask.
 * @param cutoff_low  Lower cutoff, in \f$[0, f_s/2]\f$.
 * @param cutoff_high Upper cutoff for BandPass and BandStop, in \f$[\mathrm{cutoff\_low}, f_s/2]\f$.
 * @param transition  Width of the transition band, finite and \f$\ge 0\f$.
 * @param edge        Edge mode.
 * @return The filtered signal, of the same length as @p input.
 * @throws InvalidSizeException as the span overload.
 * @see filter_real(std::span<const T>, T, FilterType, T, T, T, EdgeMode)
 */
template<std::floating_point T>
[[nodiscard]] std::vector<T> filter_real(const std::vector<T>& input,
                                         T sample_rate,
                                         FilterType type,
                                         T cutoff_low,
                                         T cutoff_high = T{0},
                                         T transition = T{0},
                                         EdgeMode edge = EdgeMode::Periodic) {
    return filter_real(std::span<const T>(input), sample_rate, type, cutoff_low, cutoff_high,
                       transition, edge);
}

/**
 * @brief Filters a real 2D plane (row-major, rows x cols) with a radial mask.
 *
 * Applies forward 2D transform -> radial spectral mask -> inverse 2D transform,
 * through a FilterPlan2D built for the plane size. Frequencies are radii in cycles
 * per pixel. The Nyquist frequency is 0.5 along each axis, but the radius of a bin
 * is sqrt(fx^2 + fy^2), which reaches sqrt(0.5) at the corners of the spectrum of an
 * even-sized plane. The admissible cutoffs therefore lie in [0, sqrt(0.5)], and only
 * a cutoff of sqrt(0.5) keeps all bins.
 *
 * A mask that keeps every bin with EdgeMode::Periodic returns the input unchanged,
 * up to rounding.
 *
 * @tparam T    Precision, @c float or @c double.
 * @param input Samples, row-major, of length rows*cols.
 * @param rows  Number of rows; must be greater than zero.
 * @param cols  Number of columns; must be greater than zero.
 * @param type  Shape of the mask.
 * @param cutoff_low  Lower cutoff in cycles per pixel, in [0, sqrt(0.5)].
 * @param cutoff_high Upper cutoff for BandPass and BandStop, in [cutoff_low, sqrt(0.5)].
 *                    Ignored by the other types.
 * @param transition  Width of the raised-cosine transition band around each cutoff,
 *                    in cycles per pixel. Zero (default) gives the brick-wall mask.
 * @param edge        How each axis is extended before filtering.
 * @return The filtered plane, row-major, of the same size as @p input.
 * @throws InvalidSizeException if a dimension is zero, @p input does not hold
 *         rows*cols samples, a cutoff is outside its admissible range, or
 *         @p transition is negative or not finite.
 */
template<std::floating_point T>
[[nodiscard]] std::vector<T> filter_real_2d(std::span<const T> input,
                                            std::size_t rows,
                                            std::size_t cols,
                                            FilterType type,
                                            T cutoff_low,
                                            T cutoff_high = T{0},
                                            T transition = T{0},
                                            EdgeMode edge = EdgeMode::Periodic) {
    if (input.size() != rows * cols)
        throw InvalidSizeException("filter_real_2d: input must hold rows*cols samples");
    const FilterPlan2D<T> plan(rows, cols, type, cutoff_low, cutoff_high, transition, edge);
    return plan.execute(input);
}

/**
 * @brief Overload for std::vector; same behaviour as the span overload.
 *
 * @tparam T          Floating-point precision.
 * @param input       Samples, row-major, of length rows*cols.
 * @param rows        Number of rows; must be greater than zero.
 * @param cols        Number of columns; must be greater than zero.
 * @param type        Shape of the mask.
 * @param cutoff_low  Lower cutoff in cycles per pixel, in \f$[0, \sqrt{1/2}]\f$.
 * @param cutoff_high Upper cutoff for BandPass and BandStop, in \f$[\mathrm{cutoff\_low}, \sqrt{1/2}]\f$.
 * @param transition  Width of the transition band in cycles per pixel, finite and \f$\ge 0\f$.
 * @param edge        How each axis is extended before filtering.
 * @return The filtered plane, row-major, of the same size as @p input.
 * @throws InvalidSizeException as the span overload.
 * @see filter_real_2d(std::span<const T>, std::size_t, std::size_t, FilterType, T, T, T, EdgeMode)
 */
template<std::floating_point T>
[[nodiscard]] std::vector<T> filter_real_2d(const std::vector<T>& input,
                                            std::size_t rows,
                                            std::size_t cols,
                                            FilterType type,
                                            T cutoff_low,
                                            T cutoff_high = T{0},
                                            T transition = T{0},
                                            EdgeMode edge = EdgeMode::Periodic) {
    return filter_real_2d(std::span<const T>(input), rows, cols, type, cutoff_low, cutoff_high,
                          transition, edge);
}

} // namespace Spectrum
