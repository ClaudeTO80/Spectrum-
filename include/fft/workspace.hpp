#pragma once

/**
 * @file workspace.hpp
 * @brief Caller-owned scratch memory for plan execution.
 */

#include <complex>
#include <cstddef>
#include <type_traits>
#include <vector>

#include "exceptions.hpp"

namespace Spectrum {

/**
 * @brief Reusable scratch memory for plan execution.
 *
 * A workspace is passed to FFTPlan::execute() to avoid allocations on each call.
 * It holds three independent buffers:
 *  - complex scratch, used by the transform itself (data(), resize());
 *  - a complex spectrum buffer, used by the filters (spectrum_data(), resize_spectrum());
 *  - a real buffer, used by the filters for edge-padded records (real_data(), resize_real()).
 *
 * The buffers do not overlap. A workspace can be reused across calls and across plans,
 * but must not be used by two calls at the same time. It is not synchronized.
 *
 * @tparam T Floating-point precision, @c float or @c double.
 *
 * @note Resizing a buffer may reallocate it, which invalidates pointers obtained from it.
 */
template<typename T>
class Workspace {
    static_assert(std::is_floating_point_v<T>,
                  "Workspace precision must be a floating-point type");

public:
    /**
     * @brief Creates a workspace with the given buffer sizes.
     * @param complex_elements  Complex scratch capacity; zero allocates nothing.
     * @param spectrum_elements Spectrum buffer capacity, in complex elements.
     * @param real_elements     Real buffer capacity, in elements of type T.
     */
    explicit Workspace(std::size_t complex_elements = 0,
                       std::size_t spectrum_elements = 0,
                       std::size_t real_elements = 0)
        : storage_(complex_elements),
          spectrum_(spectrum_elements),
          real_(real_elements) {}

    /** @brief Number of complex scratch elements. */
    [[nodiscard]] std::size_t capacity() const noexcept { return storage_.size(); }

    /**
     * @brief Changes the complex scratch capacity, preserving no contents.
     * @param complex_elements New capacity in complex elements.
     */
    void resize(std::size_t complex_elements) { storage_.resize(complex_elements); }

    /** @brief Pointer to the complex scratch; valid until the next resize(). */
    [[nodiscard]] std::complex<T>* data() noexcept { return storage_.data(); }

    /** @brief Const pointer to the complex scratch; valid until the next resize(). */
    [[nodiscard]] const std::complex<T>* data() const noexcept { return storage_.data(); }

    /** @brief Number of complex elements in the spectrum buffer. */
    [[nodiscard]] std::size_t spectrum_capacity() const noexcept { return spectrum_.size(); }

    /** @brief Changes the spectrum buffer capacity, preserving no contents. */
    void resize_spectrum(std::size_t complex_elements) { spectrum_.resize(complex_elements); }

    /** @brief Pointer to the spectrum buffer; valid until the next resize_spectrum(). */
    [[nodiscard]] std::complex<T>* spectrum_data() noexcept { return spectrum_.data(); }

    /** @brief Number of elements in the real buffer. */
    [[nodiscard]] std::size_t real_capacity() const noexcept { return real_.size(); }

    /** @brief Changes the real buffer capacity, preserving no contents. */
    void resize_real(std::size_t elements) { real_.resize(elements); }

    /** @brief Pointer to the real buffer; valid until the next resize_real(). */
    [[nodiscard]] T* real_data() noexcept { return real_.data(); }

private:
    std::vector<std::complex<T>> storage_;
    std::vector<std::complex<T>> spectrum_;
    std::vector<T> real_;
};

} // namespace Spectrum
