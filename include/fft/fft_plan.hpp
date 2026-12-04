#pragma once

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
 * @brief Immutable 1D complex FFT plan for a given precision.
 *
 * The plan selects an algorithm at construction time:
 *  - Radix4 (iterative Cooley-Tukey) for powers of four;
 *  - Radix2 for other powers of two;
 *  - Rader for primes p above 64 with p-1 a power of two, below 2^32;
 *  - Bluestein (chirp-z) for other primes above 64 and for composites with a
 *    prime factor above 64;
 *  - MixedRadix (recursive Cooley-Tukey over the prime factors) for other
 *    composite lengths;
 *  - DirectDFT for the remaining primes.
 * It can then execute transforms of its length any number of times. Execution does not modify
 * the plan, so a single plan may be shared by concurrent callers.
 *
 * @details
 * Sign convention, for \f$W = e^{-2\pi i/N}\f$:
 * \f[
 *   X_k = \sum_{n=0}^{N-1} x_n\, W^{kn} \quad (\text{Forward}), \qquad
 *   x_n = \frac{1}{N}\sum_{k=0}^{N-1} X_k\, \overline{W}^{kn} \quad (\text{Inverse, default scaling}).
 * \f]
 * Scaling per Normalization:
 *  - None:    no scaling in either direction;
 *  - Forward: 1/N on Forward only;
 *  - Inverse: 1/N on Inverse only (default);
 *  - Ortho:   \f$1/\sqrt{N}\f$ in both directions (unitary transform, Parseval holds).
 *
 * The algorithms, their operation counts and the selection tree are described in
 * \ref algorithms "Algorithms and Their Cost".
 *
 * @tparam T Floating-point precision, either @c float or @c double.
 *
 * @note A plan moved from is left in an empty state: size() returns 0,
 *       normalization() returns None, algorithm() returns Unselected,
 *       shape() and execute() throw FFTException.
 */
template<typename T>
class FFT_API FFTPlan {
    static_assert(std::is_same_v<T, float> || std::is_same_v<T, double>,
                  "FFTPlan supports float and double only");

public:
    /**
     * @brief Constructs a plan for a transform of the given length.
     * @param size          Transform length; must be greater than zero.
     * @param normalization Scaling convention applied by execute().
     * @throws InvalidSizeException if @p size is zero.
     */
    explicit FFTPlan(std::size_t size,
                     Normalization normalization = Normalization::Inverse);

    ~FFTPlan();

    /** @brief Move constructor. The source is left in the empty state (see the class note). */
    FFTPlan(FFTPlan&&) noexcept;
    /** @brief Move assignment. The source is left in the empty state (see the class note). */
    FFTPlan& operator=(FFTPlan&&) noexcept;

    FFTPlan(const FFTPlan&) = delete;
    FFTPlan& operator=(const FFTPlan&) = delete;

    /**
     * @brief Transform length \f$N\f$.
     * @return N, or 0 if the plan was moved from.
     */
    [[nodiscard]] std::size_t size() const noexcept;

    /**
     * @brief One-dimensional shape of the transform.
     * @return A Shape<1> holding N.
     * @throws FFTException if the plan was moved from.
     */
    [[nodiscard]] Shape<1> shape() const;

    /**
     * @brief Scaling convention of the plan.
     * @return The Normalization given at construction, or Normalization::None if moved from.
     */
    [[nodiscard]] Normalization normalization() const noexcept;

    /**
     * @brief Floating-point precision of the plan type @c T.
     * @return Precision::Float32 for float, Precision::Float64 for double.
     */
    [[nodiscard]] Precision precision() const noexcept;

    /**
     * @brief Algorithm chosen at construction, from the length alone.
     * @return The Algorithm value; Algorithm::Unselected if the plan was moved from.
     * @see algorithms "Algorithm selection" for the rules.
     */
    [[nodiscard]] Algorithm algorithm() const noexcept;

    /**
     * @brief Scratch elements that execute(..., Workspace&) needs for this plan.
     *
     * Zero for the radix and direct paths. size() for MixedRadix, and twice the
     * convolution length for Bluestein, which is \f$M = 2^{\lceil \log_2(2N-1) \rceil}\f$.
     * A Workspace of this capacity, reused across calls, makes execution allocation-free.
     *
     * @return The number of complex scratch elements that execute() needs.
     */
    [[nodiscard]] std::size_t workspace_size() const noexcept;

    /**
     * @brief Executes the transform on @c size() complex elements.
     *
     * @param direction Forward (kernel \f$e^{-2\pi i kn/N}\f$) or Inverse (kernel \f$e^{+2\pi i kn/N}\f$).
     * @param in        Input buffer of size() elements. Must not be null.
     * @param out       Output buffer of size() elements. Must not be null and
     *                  must not overlap @p in.
     * @throws InvalidBufferException if a pointer is null or the buffers overlap.
     * @throws FFTException if the plan was moved from.
     *
     * @note This overload creates a temporary workspace. For MixedRadix that
     *       allocates size() elements on every call; use the overload below
     *       to reuse a workspace.
     */
    void execute(Direction direction,
                 const std::complex<T>* in,
                 std::complex<T>* out) const;

    /**
     * @brief Executes the transform using caller-owned scratch memory.
     *
     * Behaves as the three-argument overload. The workspace is grown to
     * workspace_size() if its capacity is smaller, and is otherwise used as is,
     * so repeated calls with the same workspace do not allocate. A workspace
     * must not be used by two calls at the same time.
     *
     * @param direction Forward or Inverse.
     * @param in        Input buffer of size() elements. Must not be null.
     * @param out       Output buffer of size() elements. Must not be null and
     *                  must not overlap @p in.
     * @param workspace Scratch memory, reused and possibly grown.
     * @throws InvalidBufferException if a pointer is null or the buffers overlap.
     * @throws FFTException if the plan was moved from.
     */
    void execute(Direction direction,
                 const std::complex<T>* in,
                 std::complex<T>* out,
                 Workspace<T>& workspace) const;

    /**
     * @brief Executes the transform using scratch memory given as a raw buffer.
     *
     * This is the form the workspace overload uses. It exists so that other
     * components, such as RealFFTPlan, can pass a region of their own scratch.
     *
     * @param direction    Forward or Inverse.
     * @param in           Input buffer of size() elements. Must not be null.
     * @param out          Output buffer of size() elements. Must not be null and
     *                     must not overlap @p in.
     * @param scratch      Scratch buffer of at least @p scratch_size elements,
     *                     which must be at least workspace_size(). It must not
     *                     overlap @p in or @p out.
     * @param scratch_size Number of elements in @p scratch.
     * @throws InvalidBufferException if a pointer is null, the input and output
     *         overlap, or the scratch is too small.
     * @throws FFTException if the plan was moved from.
     */
    void execute(Direction direction,
                 const std::complex<T>* in,
                 std::complex<T>* out,
                 std::complex<T>* scratch,
                 std::size_t scratch_size) const;

    /**
     * @brief In-place transform of size() elements.
     *
     * The input is copied to temporary storage first, so the result replaces
     * the contents of @p data. This overload allocates size() + workspace_size()
     * elements on every call; use the workspace overload to avoid that.
     *
     * @param direction Forward or Inverse.
     * @param data      Buffer of size() elements, read and then overwritten.
     * @throws InvalidBufferException if @p data is null.
     * @throws FFTException if the plan was moved from.
     */
    void execute_inplace(Direction direction, std::complex<T>* data) const;

    /**
     * @brief In-place transform using caller-owned scratch memory.
     *
     * Behaves as the out-of-place overloads. The workspace is grown to
     * workspace_size() + size() elements if its capacity is smaller, so repeated
     * calls with the same workspace do not allocate. A workspace must not be used
     * by two calls at the same time.
     *
     * @param direction Forward or Inverse.
     * @param data      Buffer of size() elements, read and then overwritten.
     * @param workspace Scratch memory, reused and possibly grown.
     * @throws InvalidBufferException if @p data is null.
     * @throws FFTException if the plan was moved from.
     */
    void execute_inplace(Direction direction,
                         std::complex<T>* data,
                         Workspace<T>& workspace) const;

    /**
     * @brief Executes @p count transforms of this plan's length, sequentially.
     *
     * Transform b reads size() elements at in + b*in_distance and writes size()
     * elements at out + b*out_distance. A single workspace is reused for all of them.
     *
     * @param direction    Forward or Inverse.
     * @param in           Input of the batch. Must not be null.
     * @param out          Output of the batch. Must not be null.
     * @param count        Number of transforms; zero does nothing.
     * @param in_distance  Element distance between consecutive inputs.
     * @param out_distance Element distance between consecutive outputs; must be at
     *                     least size() when count > 1, so outputs do not overlap.
     * @param workspace    Scratch memory, reused and possibly grown.
     * @throws InvalidBufferException if a pointer is null, the output stride is too
     *         small, or the input and output extents overlap.
     * @throws FFTException if the plan was moved from.
     */
    void execute_batch(Direction direction,
                       const std::complex<T>* in,
                       std::complex<T>* out,
                       std::size_t count,
                       std::size_t in_distance,
                       std::size_t out_distance,
                       Workspace<T>& workspace) const;

    /**
     * @brief Executes a batch on several threads, with one workspace per thread.
     *
     * The batch is split into contiguous blocks, one per thread. The plan is
     * immutable, so the threads share it without locking. Each thread allocates
     * its own workspace of workspace_size() elements.
     *
     * @param direction    Forward or Inverse.
     * @param in           Input of the batch. Must not be null.
     * @param out          Output of the batch. Must not be null.
     * @param count        Number of transforms; zero does nothing.
     * @param in_distance  Element distance between consecutive inputs.
     * @param out_distance Element distance between consecutive outputs.
     * @param threads Number of threads. Zero uses std::thread::hardware_concurrency(),
     *                or 1 if that is unknown. Values above @p count are reduced to @p count.
     * @throws as the sequential overload. If a worker throws, the first exception
     *         is rethrown after all threads have finished.
     */
    void execute_batch(Direction direction,
                       const std::complex<T>* in,
                       std::complex<T>* out,
                       std::size_t count,
                       std::size_t in_distance,
                       std::size_t out_distance,
                       unsigned threads) const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// Explicit instantiation declarations. The FFT_API export attribute is on the
// class definition above; the definitions in src/fft_plan.cpp are unannotated.
extern template class FFTPlan<float>;
extern template class FFTPlan<double>;

} // namespace Spectrum
