/**
 * @file real_nd_plan.cpp
 * @brief Implementation of RealFFTPlanND.
 *
 * Forward: a RealFFTPlan turns each row of the real grid into its N/2+1 bins; the
 * other axes are then transformed as complex 1D transforms over the halved grid.
 * Inverse: the same stages in reverse. The complex stages run on a copy of the input,
 * because they overwrite their data. The workspace holds that copy first, followed by
 * the scratch shared by both stages.
 */

#include "fft/real_nd_plan.hpp"

#include <algorithm>
#include <complex>
#include <cstddef>
#include <memory>
#include <type_traits>
#include <vector>

#include "fft/exceptions.hpp"
#include "fft/real_plan.hpp"
#include "fft_internal.hpp"
#include "nd_internal.hpp"

namespace Spectrum {

/**
 * @brief Internal state of RealFFTPlanND. Member order matches the constructor.
 */
template<typename T, std::size_t Rank>
struct RealFFTPlanND<T, Rank>::Impl {
    Shape<Rank> shape;                        ///< Extents of the real grid.
    Shape<Rank> spectrum;                     ///< Extents of the spectrum: last one N/2 + 1.
    Normalization normalization;              ///< Scaling convention.
    std::size_t total;                        ///< Number of real elements.
    std::size_t last;                         ///< Real extent of the last axis, N_{R-1}.
    std::size_t half;                         ///< Spectrum extent of the last axis, N_{R-1}/2 + 1.
    std::size_t rows;                         ///< Number of rows, total / last.
    std::size_t spectrum_total;               ///< Number of complex bins, rows * half.
    std::vector<std::size_t> spectrum_dims;   ///< Spectrum extents as a vector.
    RealFFTPlan<T> row_plan;                  ///< Unnormalized real plan of length last.
    detail::AxisTransforms<T> axes;           ///< Unnormalized complex plans, axes 0..Rank-2.

    static typename Shape<Rank>::dimensions_type halved(const Shape<Rank>& s) {
        auto d = s.dimensions();
        d[Rank - 1] = d[Rank - 1] / 2 + 1;
        return d;
    }

    static std::vector<std::size_t> leading(const Shape<Rank>& s) {
        std::vector<std::size_t> e;
        e.reserve(Rank - 1);
        for (std::size_t a = 0; a + 1 < Rank; ++a)
            e.push_back(s.extent(a));
        return e;
    }

    Impl(Shape<Rank> s, Normalization norm)
        : shape(s),
          spectrum(halved(s)),
          normalization(norm),
          total(s.element_count()),
          last(s.extent(Rank - 1)),
          half(last / 2 + 1),
          rows(total / last),
          spectrum_total(rows * half),
          spectrum_dims(spectrum.dimensions().begin(), spectrum.dimensions().end()),
          row_plan(last, Normalization::None),
          axes(leading(s)) {}
};

template<typename T, std::size_t Rank>
RealFFTPlanND<T, Rank>::RealFFTPlanND(Shape<Rank> shape, Normalization normalization)
    : impl_(std::make_unique<Impl>(shape, normalization)) {}

template<typename T, std::size_t Rank>
RealFFTPlanND<T, Rank>::~RealFFTPlanND() = default;

template<typename T, std::size_t Rank>
RealFFTPlanND<T, Rank>::RealFFTPlanND(RealFFTPlanND&&) noexcept = default;

template<typename T, std::size_t Rank>
RealFFTPlanND<T, Rank>& RealFFTPlanND<T, Rank>::operator=(RealFFTPlanND&&) noexcept = default;

template<typename T, std::size_t Rank>
std::size_t RealFFTPlanND<T, Rank>::size() const noexcept {
    return impl_ ? impl_->total : 0;
}

template<typename T, std::size_t Rank>
Shape<Rank> RealFFTPlanND<T, Rank>::shape() const {
    if (!impl_)
        throw FFTException("RealFFTPlanND::shape() called on a moved-from plan");
    return impl_->shape;
}

template<typename T, std::size_t Rank>
Shape<Rank> RealFFTPlanND<T, Rank>::spectrum_shape() const {
    if (!impl_)
        throw FFTException("RealFFTPlanND::spectrum_shape() called on a moved-from plan");
    return impl_->spectrum;
}

template<typename T, std::size_t Rank>
std::size_t RealFFTPlanND<T, Rank>::spectrum_size() const noexcept {
    return impl_ ? impl_->spectrum_total : 0;
}

template<typename T, std::size_t Rank>
Normalization RealFFTPlanND<T, Rank>::normalization() const noexcept {
    return impl_ ? impl_->normalization : Normalization::None;
}

template<typename T, std::size_t Rank>
Precision RealFFTPlanND<T, Rank>::precision() const noexcept {
    if constexpr (std::is_same_v<T, float>)
        return Precision::Float32;
    else
        return Precision::Float64;
}

template<typename T, std::size_t Rank>
std::size_t RealFFTPlanND<T, Rank>::workspace_size() const noexcept {
    if (!impl_)
        return 0;
    return impl_->spectrum_total +
           std::max(impl_->axes.scratch_size(), impl_->row_plan.workspace_size());
}

template<typename T, std::size_t Rank>
void RealFFTPlanND<T, Rank>::execute_forward(const T* in, std::complex<T>* out) const {
    Workspace<T> workspace;
    execute_forward(in, out, workspace);
}

template<typename T, std::size_t Rank>
void RealFFTPlanND<T, Rank>::execute_forward(const T* in,
                                             std::complex<T>* out,
                                             Workspace<T>& workspace) const {
    if (!impl_)
        throw FFTException("RealFFTPlanND::execute_forward() called on a moved-from plan");
    if (in == nullptr || out == nullptr)
        throw InvalidBufferException("RealFFTPlanND buffers must not be null");
    const Impl& p = *impl_;
    if (detail::ranges_overlap(in, p.total * sizeof(T), out, p.spectrum_total * sizeof(std::complex<T>)))
        throw InvalidBufferException("RealFFTPlanND input and output buffers must not overlap");

    const std::size_t need = workspace_size();
    if (workspace.capacity() < need)
        workspace.resize(need);
    std::complex<T>* scratch = workspace.data() + p.spectrum_total;
    const std::size_t scratch_size = need - p.spectrum_total;

    for (std::size_t r = 0; r < p.rows; ++r)
        p.row_plan.execute_forward(in + r * p.last, out + r * p.half, scratch, scratch_size);

    p.axes.apply(p.spectrum_dims, Direction::Forward, out, scratch, scratch_size);

    const T scale = static_cast<T>(detail::scale_factor(p.normalization, Direction::Forward, p.total));
    if (scale != T(1)) {
        for (std::size_t k = 0; k < p.spectrum_total; ++k)
            out[k] *= scale;
    }
}

template<typename T, std::size_t Rank>
void RealFFTPlanND<T, Rank>::execute_inverse(const std::complex<T>* in, T* out) const {
    Workspace<T> workspace;
    execute_inverse(in, out, workspace);
}

template<typename T, std::size_t Rank>
void RealFFTPlanND<T, Rank>::execute_inverse(const std::complex<T>* in,
                                             T* out,
                                             Workspace<T>& workspace) const {
    if (!impl_)
        throw FFTException("RealFFTPlanND::execute_inverse() called on a moved-from plan");
    if (in == nullptr || out == nullptr)
        throw InvalidBufferException("RealFFTPlanND buffers must not be null");
    const Impl& p = *impl_;
    if (detail::ranges_overlap(in, p.spectrum_total * sizeof(std::complex<T>), out, p.total * sizeof(T)))
        throw InvalidBufferException("RealFFTPlanND input and output buffers must not overlap");

    const std::size_t need = workspace_size();
    if (workspace.capacity() < need)
        workspace.resize(need);
    std::complex<T>* work = workspace.data();
    std::complex<T>* scratch = work + p.spectrum_total;
    const std::size_t scratch_size = need - p.spectrum_total;

    std::copy(in, in + p.spectrum_total, work);
    p.axes.apply(p.spectrum_dims, Direction::Inverse, work, scratch, scratch_size);

    for (std::size_t r = 0; r < p.rows; ++r)
        p.row_plan.execute_inverse(work + r * p.half, out + r * p.last, scratch, scratch_size);

    const T scale = static_cast<T>(detail::scale_factor(p.normalization, Direction::Inverse, p.total));
    if (scale != T(1)) {
        for (std::size_t k = 0; k < p.total; ++k)
            out[k] *= scale;
    }
}

// Explicit instantiation definitions.
template class RealFFTPlanND<float, 1>;
template class RealFFTPlanND<float, 2>;
template class RealFFTPlanND<float, 3>;
template class RealFFTPlanND<double, 1>;
template class RealFFTPlanND<double, 2>;
template class RealFFTPlanND<double, 3>;

} // namespace Spectrum
