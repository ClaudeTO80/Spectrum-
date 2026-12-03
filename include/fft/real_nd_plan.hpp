#pragma once

/**
 * @file real_nd_plan.hpp
 * @brief Plan for real-to-complex and complex-to-real transforms of grids of rank Rank.
 */

#include <complex>
#include <cstddef>
#include <memory>
#include <type_traits>

#include "fft_export.hpp"
#include "shape.hpp"
#include "types.hpp"
#include "workspace.hpp"

namespace Spectrum {

/**
 * @brief Immutable plan for real grids: forward real-to-complex and inverse complex-to-real.
 *
 * A real grid with extents (N_0, ..., N_{R-1}) is stored row-major. Its spectrum has the
 * same rank, but the last extent is halved: spectrum_shape() = (N_0, ..., N_{R-2},
 * N_{R-1}/2 + 1). The omitted bins follow from Hermitian symmetry,
 * X[-k_0, ..., -k_{R-1}] = conj(X[k_0, ..., k_{R-1}]), so nothing is lost.
 *
 * The transform is separable and computed in two stages. The last axis is transformed
 * for each row with RealFFTPlan, which gives the non-redundant half of each row. The
 * other axes are then transformed as complex 1D transforms over the halved grid. The
 * inverse runs the same stages in reverse. For a real grid this costs about half of
 * FFTPlanND on the same grid, in both time and memory.
 *
 * Sign convention and normalization are the same as FFTPlanND: Forward uses
 * exp(-2*pi*i*k*n/N) per axis, and the scale factor is applied once, using the total
 * number of real elements. The default is Normalization::Inverse, so inverse(forward(x))
 * returns x.
 *
 * The plan is immutable and may be shared between threads, provided each call uses its
 * own buffers and workspace.
 *
 * @tparam T    Floating-point precision, @c float or @c double.
 * @tparam Rank Number of axes, at least one.
 *
 * @note A plan moved from is left empty: size() and spectrum_size() return 0, and the
 *       execute functions throw FFTException.
 */
template<typename T, std::size_t Rank>
class FFT_API RealFFTPlanND {
    static_assert(std::is_same_v<T, float> || std::is_same_v<T, double>,
                  "RealFFTPlanND supports float and double only");
    static_assert(Rank > 0, "RealFFTPlanND rank must be positive");

public:
    /**
     * @brief Constructs a plan for a real grid of the given shape.
     * @param shape         Extent of each axis; every extent must be greater than zero.
     * @param normalization Scaling convention applied by the execute functions.
     * @throws InvalidSizeException if an extent is zero or the element count overflows.
     */
    explicit RealFFTPlanND(Shape<Rank> shape,
                           Normalization normalization = Normalization::Inverse);

    ~RealFFTPlanND();

    RealFFTPlanND(RealFFTPlanND&&) noexcept;
    RealFFTPlanND& operator=(RealFFTPlanND&&) noexcept;

    RealFFTPlanND(const RealFFTPlanND&) = delete;
    RealFFTPlanND& operator=(const RealFFTPlanND&) = delete;

    /** @brief Number of real elements, the product of the extents; 0 if moved from. */
    [[nodiscard]] std::size_t size() const noexcept;

    /**
     * @brief Shape of the real grid.
     * @throws FFTException if the plan was moved from.
     */
    [[nodiscard]] Shape<Rank> shape() const;

    /**
     * @brief Shape of the complex spectrum: the same extents, with the last one N/2 + 1.
     * @throws FFTException if the plan was moved from.
     */
    [[nodiscard]] Shape<Rank> spectrum_shape() const;

    /** @brief Number of complex spectrum bins, or 0 if moved from. */
    [[nodiscard]] std::size_t spectrum_size() const noexcept;

    /** @brief Scaling convention, or Normalization::None if moved from. */
    [[nodiscard]] Normalization normalization() const noexcept;

    /** @brief Floating-point precision of the plan type @c T. */
    [[nodiscard]] Precision precision() const noexcept;

    /**
     * @brief Scratch elements needed by the workspace overloads.
     *
     * spectrum_size() elements for the inverse input copy, plus the scratch of the
     * per-axis complex plans and of the row real plan, whichever is larger.
     */
    [[nodiscard]] std::size_t workspace_size() const noexcept;

    /**
     * @brief Forward real-to-complex transform.
     *
     * @param in  size() real elements, row-major. Must not be null.
     * @param out spectrum_size() complex bins, row-major. Must not be null and must
     *            not overlap @p in.
     * @throws InvalidBufferException if a pointer is null or the buffers overlap.
     * @throws FFTException if the plan was moved from.
     *
     * @note This overload allocates a temporary workspace on each call.
     */
    void execute_forward(const T* in, std::complex<T>* out) const;

    /** @brief Forward transform with a reusable workspace (grown if too small). */
    void execute_forward(const T* in, std::complex<T>* out, Workspace<T>& workspace) const;

    /**
     * @brief Inverse complex-to-real transform.
     *
     * The input is assumed to be Hermitian in the sense of the class description. It is
     * not modified.
     *
     * @param in  spectrum_size() complex bins, row-major. Must not be null.
     * @param out size() real elements. Must not be null and must not overlap @p in.
     * @throws InvalidBufferException if a pointer is null or the buffers overlap.
     * @throws FFTException if the plan was moved from.
     *
     * @note This overload allocates a temporary workspace on each call.
     */
    void execute_inverse(const std::complex<T>* in, T* out) const;

    /** @brief Inverse transform with a reusable workspace (grown if too small). */
    void execute_inverse(const std::complex<T>* in, T* out, Workspace<T>& workspace) const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// Explicit instantiation declarations for the supported ranks. The definitions
// are in src/real_nd_plan.cpp.
extern template class RealFFTPlanND<float, 1>;
extern template class RealFFTPlanND<float, 2>;
extern template class RealFFTPlanND<float, 3>;
extern template class RealFFTPlanND<double, 1>;
extern template class RealFFTPlanND<double, 2>;
extern template class RealFFTPlanND<double, 3>;

} // namespace Spectrum
