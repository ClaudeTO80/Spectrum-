#pragma once

/**
 * @file nd_internal.hpp
 * @brief Per-axis transforms of a row-major grid, shared by FFTPlanND and
 *        RealFFTPlanND. Not part of the public API.
 *
 * For an axis a with extent N_a, let inner be the product of the extents after
 * a and outer the product of the extents before it. The element at multi-index
 * (..., n_a, ...) is at offset o*N_a*inner + n_a*inner + i, where o and i index the
 * outer and inner positions. Lines along a have stride inner. Lines that are
 * adjacent in memory are gathered in blocks of kLineBlock, so each row of the grid
 * is read and written as a contiguous run.
 */

#include <algorithm>
#include <complex>
#include <cstddef>
#include <vector>

#include "fft/exceptions.hpp"
#include "fft/fft_plan.hpp"

namespace Spectrum::detail {

/// Number of adjacent lines transformed together along a strided axis.
/// Eight complex values fill one 128-byte run, two cache lines on common hardware.
inline constexpr std::size_t kLineBlock = 8;

/**
 * @brief Unnormalized 1D plans, one per transformed axis, and their scratch needs.
 * @tparam T Precision, float or double.
 */
template<typename T>
class AxisTransforms {
public:
    /**
     * @param lengths Extent of each axis to transform, in axis order. May be empty.
     */
    explicit AxisTransforms(const std::vector<std::size_t>& lengths) {
        plans_.reserve(lengths.size());
        for (const std::size_t len : lengths) {
            plans_.emplace_back(len, Normalization::None);
            max_extent_ = std::max(max_extent_, len);
            max_plan_scratch_ = std::max(max_plan_scratch_, plans_.back().workspace_size());
        }
    }

    /// Scratch elements apply() needs: two line blocks plus the largest per-axis scratch.
    [[nodiscard]] std::size_t scratch_size() const noexcept {
        return 2 * kLineBlock * max_extent_ + max_plan_scratch_;
    }

    /**
     * @brief Transforms the first plans.size() axes of a grid, in place and unnormalized.
     *
     * @param dims          Extents of the whole grid; dims.size() >= number of plans.
     * @param direction     Forward or Inverse.
     * @param data          Grid of product(dims) elements, row-major.
     * @param scratch       At least @p scratch_size elements, not overlapping @p data.
     * @param scratch_size  Must be at least scratch_size().
     * @throws FFTException if the scratch is too small.
     */
    void apply(const std::vector<std::size_t>& dims,
               Direction direction,
               std::complex<T>* data,
               std::complex<T>* scratch,
               std::size_t scratch_size) const {
        if (scratch_size < this->scratch_size())
            throw FFTException("AxisTransforms: scratch buffer is too small");
        if (plans_.empty())
            return;

        std::complex<T>* line_in = scratch;
        std::complex<T>* line_out = line_in + kLineBlock * max_extent_;
        std::complex<T>* plan_scratch = line_out + kLineBlock * max_extent_;
        const std::size_t plan_scratch_size = scratch_size - 2 * kLineBlock * max_extent_;

        for (std::size_t a = 0; a < plans_.size(); ++a) {
            const std::size_t len = dims[a];
            std::size_t inner = 1;
            for (std::size_t b = a + 1; b < dims.size(); ++b)
                inner *= dims[b];
            std::size_t outer = 1;
            for (std::size_t b = 0; b < a; ++b)
                outer *= dims[b];

            const FFTPlan<T>& plan = plans_[a];
            for (std::size_t o = 0; o < outer; ++o) {
                for (std::size_t i0 = 0; i0 < inner; i0 += kLineBlock) {
                    const std::size_t count = std::min(kLineBlock, inner - i0);
                    const std::size_t base = o * len * inner + i0;
                    for (std::size_t j = 0; j < len; ++j) {
                        const std::complex<T>* row = data + base + j * inner;
                        for (std::size_t b = 0; b < count; ++b)
                            line_in[b * max_extent_ + j] = row[b];
                    }
                    for (std::size_t b = 0; b < count; ++b)
                        plan.execute(direction, line_in + b * max_extent_,
                                     line_out + b * max_extent_, plan_scratch, plan_scratch_size);
                    for (std::size_t j = 0; j < len; ++j) {
                        std::complex<T>* row = data + base + j * inner;
                        for (std::size_t b = 0; b < count; ++b)
                            row[b] = line_out[b * max_extent_ + j];
                    }
                }
            }
        }
    }

private:
    std::vector<FFTPlan<T>> plans_;
    std::size_t max_extent_ = 0;        ///< Longest transformed extent: the line length.
    std::size_t max_plan_scratch_ = 0;  ///< Largest workspace_size() over the plans.
};

} // namespace Spectrum::detail
