#include "fft/fft_plan.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <exception>
#include <numbers>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

#include "fft/exceptions.hpp"
#include "fft_internal.hpp"

namespace Spectrum {

namespace {

/// Pairs (i, r) with i < r whose elements are exchanged to reach a reordered layout.
using SwapList = std::vector<std::pair<std::size_t, std::size_t>>;

/**
 * @brief Returns true if @p n is a power of four greater than or equal to four.
 *
 * Lengths of one (4^0) are handled by the radix-2 path, which is a plain copy.
 */
bool is_power_of_four(std::size_t n) {
    return n >= 4 && std::has_single_bit(n) && (std::countr_zero(n) % 2 == 0);
}

/**
 * @brief Returns the prime factors of @p n in non-decreasing order, with multiplicity.
 * @param n Transform length, greater than zero.
 */
std::vector<std::size_t> prime_factors(std::size_t n) {
    std::vector<std::size_t> factors;
    for (std::size_t p = 2; p * p <= n; ++p) {
        while (n % p == 0) {
            factors.push_back(p);
            n /= p;
        }
    }
    if (n > 1)
        factors.push_back(n);
    return factors;
}

/**
 * @brief Computes base^exponent mod modulus. Operands must be below 2^32.
 */
std::uint64_t powmod(std::uint64_t base, std::uint64_t exponent, std::uint64_t modulus) {
    std::uint64_t result = 1 % modulus;
    base %= modulus;
    while (exponent > 0) {
        if (exponent & 1u)
            result = result * base % modulus;
        base = base * base % modulus;
        exponent >>= 1;
    }
    return result;
}

/**
 * @brief Returns a primitive root modulo the prime p, with 3 <= p < 2^32.
 */
std::uint64_t primitive_root(std::uint64_t p) {
    const auto factors = prime_factors(p - 1);
    for (std::uint64_t g = 2; g < p; ++g) {
        bool primitive = true;
        for (std::size_t i = 0; i < factors.size() && primitive; ++i) {
            if (i > 0 && factors[i] == factors[i - 1])
                continue;
            primitive = powmod(g, (p - 1) / factors[i], p) != 1;
        }
        if (primitive)
            return g;
    }
    return 0;  // Not reached for a prime p.
}

/// Lengths and prime factors above this use Bluestein instead of direct or mixed-radix steps.
constexpr std::size_t kBluesteinThreshold = 64;

/**
 * @brief Length of the power-of-two convolution used by Bluestein for length n.
 * @param n Transform length, greater than one.
 */
std::size_t bluestein_convolution_length(std::size_t n) {
    return std::bit_ceil(2 * n - 1);
}

/**
 * @brief Selects the algorithm for a transform length.
 *
 * Radix4 for powers of four, Radix2 for other powers of two, DirectDFT for
 * small primes, Rader for primes p with p-1 a power of two, Bluestein for
 * other large primes, MixedRadix for other composites.
 */
Algorithm select_algorithm(std::size_t n) {
    if (is_power_of_four(n))
        return Algorithm::Radix4;
    if (std::has_single_bit(n))
        return Algorithm::Radix2;
    if (n < 2)
        return Algorithm::DirectDFT;  // n == 0 is rejected by the constructor.

    // Large prime factors make the mixed-radix cost grow with the factor, so
    // they are handled by Bluestein; small primes are cheaper done directly.
    const auto factors = prime_factors(n);
    if (factors.size() == 1) {
        if (n <= kBluesteinThreshold)
            return Algorithm::DirectDFT;
        // Rader wins only when its cyclic convolution length p-1 is a power of
        // two, which runs on the radix kernels. Measured on the same primes:
        // p-1 = 256 and 65536 are 3-4x faster than Bluestein, while composite
        // p-1 is 4-5x slower, because the mixed-radix kernel is still generic.
        // Rader also needs modular arithmetic below 2^32.
        return (n <= 0xFFFFFFFFull && std::has_single_bit(n - 1))
                   ? Algorithm::Rader
                   : Algorithm::Bluestein;
    }
    return factors.back() > kBluesteinThreshold ? Algorithm::Bluestein
                                                : Algorithm::MixedRadix;
}

/**
 * @brief Builds the bit-reversal permutation of a power-of-two length as swaps.
 * @param n Transform length, a power of two.
 */
SwapList build_bit_reversal_swaps(std::size_t n) {
    SwapList swaps;
    for (std::size_t i = 1, j = 0; i < n; ++i) {
        std::size_t bit = n >> 1;
        for (; j & bit; bit >>= 1)
            j ^= bit;
        j ^= bit;
        if (i < j)
            swaps.emplace_back(i, j);
    }
    return swaps;
}

/**
 * @brief Builds the base-4 digit-reversal permutation of a power-of-four length as swaps.
 * @param n Transform length, a power of four.
 */
SwapList build_digit_reversal_swaps(std::size_t n) {
    const std::size_t digits = static_cast<std::size_t>(std::countr_zero(n)) / 2;
    SwapList swaps;
    for (std::size_t i = 0; i < n; ++i) {
        std::size_t r = 0;
        std::size_t x = i;
        for (std::size_t d = 0; d < digits; ++d) {
            r = (r << 2) | (x & 3u);
            x >>= 2;
        }
        if (i < r)
            swaps.emplace_back(i, r);
    }
    return swaps;
}

/**
 * @brief Complex product with explicit real arithmetic.
 *
 * std::complex operator* carries NaN recovery logic that may call __muldc3 or
 * __mulsc3. This form avoids that path in the butterfly loops.
 */
template<typename T>
inline std::complex<T> cmul(std::complex<T> a, std::complex<T> b) {
    return {a.real() * b.real() - a.imag() * b.imag(),
            a.real() * b.imag() + a.imag() * b.real()};
}

/**
 * @brief Direct O(N^2) DFT, computed in double precision.
 * @param twiddles Table of exp(-2*pi*i*k/N), k in [0, N).
 * @param inverse  True for the inverse transform (conjugated twiddles).
 * @param in       Input samples, N elements, not aliased with @p out.
 * @param out      Output spectrum, N elements, before scaling.
 */
template<typename T>
void direct_dft(const std::vector<std::complex<double>>& twiddles, bool inverse,
                const std::complex<T>* in, std::complex<T>* out) {
    const std::size_t n = twiddles.size();
    for (std::size_t k = 0; k < n; ++k) {
        std::complex<double> acc{0.0, 0.0};
        for (std::size_t j = 0; j < n; ++j) {
            const std::complex<double> w = twiddles[(k * j) % n];
            acc += std::complex<double>(in[j]) * (inverse ? std::conj(w) : w);
        }
        out[k] = std::complex<T>(static_cast<T>(acc.real()), static_cast<T>(acc.imag()));
    }
}

/**
 * @brief Length-3 DFT across the three rows of a mixed-radix pass.
 *
 * Reads tmp[r*m + k] for r = 0..2 (already twiddled) and writes out[k + m*q],
 * with W_3 = exp(-2*pi*i/3). Uses t1 = a1 + a2, t2 = a1 - a2 and
 * m0 = a0 - t1/2, so that X0 = a0 + t1 and X1,2 = m0 -/+ i*(sqrt(3)/2)*t2.
 * The sign of the imaginary rotation is negative for the forward transform.
 */
template<typename T>
void butterfly3_pass(const std::complex<T>* tmp, std::size_t m,
                     std::complex<T>* out, bool inverse) {
    const T half = T(0.5);
    const T c = static_cast<T>(std::numbers::sqrt3_v<double> / 2.0) * (inverse ? T(1) : T(-1));
    for (std::size_t k = 0; k < m; ++k) {
        const std::complex<T> a0 = tmp[k];
        const std::complex<T> a1 = tmp[m + k];
        const std::complex<T> a2 = tmp[2 * m + k];
        const std::complex<T> t1 = a1 + a2;
        const std::complex<T> t2 = a1 - a2;
        const std::complex<T> m0 = a0 - t1 * half;
        // c * i * t2 with i * (x + iy) = -y + ix.
        const std::complex<T> v{-c * t2.imag(), c * t2.real()};
        out[k] = a0 + t1;
        out[k + m] = m0 + v;
        out[k + 2 * m] = m0 - v;
    }
}

/**
 * @brief Length-5 DFT across the five rows of a mixed-radix pass.
 *
 * Reads tmp[r*m + k] for r = 0..4 (already twiddled) and writes out[k + m*q],
 * with W_5 = exp(-2*pi*i/5). With t1 = a1 + a4, t2 = a2 + a3, t3 = a1 - a4,
 * t4 = a2 - a3, and c1, c2, s1, s2 the cosines and sines of 2*pi/5 and 4*pi/5:
 *   X0 = a0 + t1 + t2,
 *   m1 = a0 + c1*t1 + c2*t2,  n1 = s1*t3 + s2*t4,
 *   m2 = a0 + c2*t1 + c1*t2,  n2 = s2*t3 - s1*t4,
 *   X1 = m1 + sg*i*n1,  X4 = m1 - sg*i*n1,  X2 = m2 + sg*i*n2,  X3 = m2 - sg*i*n2,
 * where sg = -1 for the forward transform and +1 for the inverse.
 */
template<typename T>
void butterfly5_pass(const std::complex<T>* tmp, std::size_t m,
                     std::complex<T>* out, bool inverse) {
    const T pi = static_cast<T>(std::numbers::pi_v<double>);
    const T c1 = std::cos(T(2) * pi / T(5));
    const T c2 = std::cos(T(4) * pi / T(5));
    const T s1 = std::sin(T(2) * pi / T(5));
    const T s2 = std::sin(T(4) * pi / T(5));
    const T sg = inverse ? T(1) : T(-1);
    for (std::size_t k = 0; k < m; ++k) {
        const std::complex<T> a0 = tmp[k];
        const std::complex<T> a1 = tmp[m + k];
        const std::complex<T> a2 = tmp[2 * m + k];
        const std::complex<T> a3 = tmp[3 * m + k];
        const std::complex<T> a4 = tmp[4 * m + k];
        const std::complex<T> t1 = a1 + a4;
        const std::complex<T> t2 = a2 + a3;
        const std::complex<T> t3 = a1 - a4;
        const std::complex<T> t4 = a2 - a3;
        const std::complex<T> m1 = a0 + t1 * c1 + t2 * c2;
        const std::complex<T> m2 = a0 + t1 * c2 + t2 * c1;
        const std::complex<T> n1 = t3 * s1 + t4 * s2;
        const std::complex<T> n2 = t3 * s2 - t4 * s1;
        // sg * i * n with i * (x + iy) = -y + ix.
        const std::complex<T> u1{-sg * n1.imag(), sg * n1.real()};
        const std::complex<T> u2{-sg * n2.imag(), sg * n2.real()};
        out[k] = a0 + t1 + t2;
        out[k + m] = m1 + u1;
        out[k + 4 * m] = m1 - u1;
        out[k + 2 * m] = m2 + u2;
        out[k + 3 * m] = m2 - u2;
    }
}

/**
 * @brief Length-p DFT for odd prime p, using the symmetry X[q] and X[p-q].
 *
 * With t_j = a_j + a_{p-j} and d_j = a_j - a_{p-j} for j = 1..(p-1)/2, and
 * W^(jq) = Re + i*Im as the oriented table entries:
 *   P_q = a_0 + sum_j t_j * Re(W^(jq)),   Q_q = sum_j d_j * Im(W^(jq)),
 *   X_q = P_q + i*Q_q,                    X_(p-q) = P_q - i*Q_q.
 * This takes about p*(p-1) real products, against 4*p^2 for the generic loop.
 *
 * @param tmp  Twiddled rows, tmp[r*m + k] for r < p.
 * @param p    Odd factor of the transform length.
 * @param tp   Table of W_p^j for j < p, un-oriented, as in mixed_radix_rec.
 * @param out  Output, out[k + m*q] for q < p.
 */
template<typename T>
void butterfly_odd_pass(const std::complex<T>* tmp, std::size_t m, std::size_t p,
                        const std::complex<T>* tp, bool inverse, std::complex<T>* out) {
    const std::size_t h = (p - 1) / 2;
    const T sign = inverse ? T(-1) : T(1);
    // No per-call tables: the call count grows with the number of recursion nodes,
    // so per-call zero-initialization of local arrays dominates for small m.
    for (std::size_t k = 0; k < m; ++k) {
        const std::complex<T> a0 = tmp[k];
        std::complex<T> sum = a0;
        for (std::size_t j = 1; j <= h; ++j)
            sum += tmp[j * m + k] + tmp[(p - j) * m + k];
        out[k] = sum;

        for (std::size_t q = 1; q <= h; ++q) {
            std::complex<T> P = a0;
            std::complex<T> Q{T(0), T(0)};
            std::size_t idx = 0;  // (j*q) mod p, updated incrementally
            for (std::size_t j = 1; j <= h; ++j) {
                idx += q;
                if (idx >= p)
                    idx -= p;
                const std::complex<T> w{tp[idx].real(), sign * tp[idx].imag()};
                const std::complex<T> t = tmp[j * m + k] + tmp[(p - j) * m + k];
                const std::complex<T> d = tmp[j * m + k] - tmp[(p - j) * m + k];
                P += t * w.real();
                Q += d * w.imag();
            }
            // i * Q with i * (x + iy) = -y + ix.
            const std::complex<T> iQ{-Q.imag(), Q.real()};
            out[k + m * q] = P + iQ;
            out[k + m * (p - q)] = P - iQ;
        }
    }
}

/**
 * @brief Recursive decimation-in-time mixed-radix transform of length n.
 *
 * Splits the length-n transform on the prime factor p = factors[level] into p
 * subsequences of length m = n/p, transforms each recursively into a
 * contiguous block of @p out, then combines them with the identity
 *   X[k + m*q] = sum_r W_n^(r*k) * Y_r[k] * W_p^(r*q).
 *
 * The twiddles of each level come from @p tables, laid out per level as the
 * p*m values W_n^(r*k) at index r*m + k, followed by the p values W_p^j.
 * The next level's block starts right after this one.
 *
 * @param tables    Table block for this level, in precision T (see the plan).
 * @param factors   Prime factors of N, with multiplicity.
 * @param level     Index in @p factors of the factor to split on.
 * @param in        Input; sample j is at in[j * in_stride].
 * @param in_stride Distance between consecutive input samples.
 * @param n         Length of this sub-transform, the product of factors[level..].
 * @param out       Output, n contiguous elements.
 * @param tmp       Scratch, at least n elements; reused by the children, which
 *                  finish before this level uses it.
 * @param inverse   True for the inverse transform (conjugated twiddles).
 */
template<typename T>
void mixed_radix_rec(const std::complex<T>* tables,
                     const std::vector<std::size_t>& factors, std::size_t level,
                     const std::complex<T>* in, std::size_t in_stride, std::size_t n,
                     std::complex<T>* out, std::complex<T>* tmp, bool inverse) {
    if (n == 1) {
        out[0] = in[0];
        return;
    }

    const std::size_t p = factors[level];
    const std::size_t m = n / p;
    const std::complex<T>* tw = tables;       // W_n^(r*k), index r*m + k
    const std::complex<T>* tp = tables + p * m;  // W_p^j, index j
    const std::size_t block = p * m + p;

    // Y_r: transform of the subsequence in[r + p*j], stored in out[r*m, (r+1)*m).
    // Every child uses the same table block, since they share the length m.
    for (std::size_t r = 0; r < p; ++r)
        mixed_radix_rec(tables + block, factors, level + 1, in + r * in_stride, in_stride * p,
                        m, out + r * m, tmp, inverse);

    // Conjugation for the inverse transform, folded into a sign on the imaginary part.
    const T sign = inverse ? T(-1) : T(1);
    auto oriented = [sign](std::complex<T> w) {
        return std::complex<T>(w.real(), sign * w.imag());
    };

    // Pass 1: apply the cross-stage twiddles into scratch.
    for (std::size_t i = 0; i < p * m; ++i)
        tmp[i] = cmul(out[i], oriented(tw[i]));

    // Pass 2: length-p DFT across r for each k. Factors 3 and 5 have closed-form
    // butterflies; other factors use the generic loop below.
    if (p == 3) {
        butterfly3_pass(tmp, m, out, inverse);
        return;
    }
    if (p == 5) {
        butterfly5_pass(tmp, m, out, inverse);
        return;
    }
    if (p % 2 == 1) {
        butterfly_odd_pass(tmp, m, p, tp, inverse, out);
        return;
    }
    // Generic length-p DFT. The exponent r*q mod p is updated incrementally,
    // which avoids a modulo in the innermost loop.
    for (std::size_t k = 0; k < m; ++k) {
        for (std::size_t q = 0; q < p; ++q) {
            std::complex<T> acc{T(0), T(0)};
            std::size_t idx = 0;
            for (std::size_t r = 0; r < p; ++r) {
                acc += cmul(tmp[r * m + k], oriented(tp[idx]));
                idx += q;
                if (idx >= p)
                    idx -= p;
            }
            out[k + m * q] = acc;
        }
    }
}

/**
 * @brief Bluestein (chirp-z) transform of length n = chirp.size().
 *
 * Uses nk = (n^2 + k^2 - (k-n)^2) / 2 to write the DFT as a convolution:
 *   X_k = conj_chirp_k * sum_j (x_j * conj_chirp_j) * chirp_(k-j),
 * with chirp_j = exp(i*pi*j^2/n) and the sign chosen for the forward DFT.
 * The convolution is computed with length-m power-of-two FFTs, where @p kernel
 * holds the forward transform of the zero-padded, wrapped chirp.
 *
 * The inverse transform uses IDFT(x) = conj(DFT(conj(x))), unscaled.
 *
 * @param chirp   exp(-i*pi*j^2/n) for j in [0, n).
 * @param kernel  Forward transform of the wrapped exp(+i*pi*j^2/n), length m.
 * @param inner   Plan of length m, unnormalized, power of two.
 * @param in      Input, n elements, not aliased with @p out.
 * @param out     Output, n elements, before scaling.
 * @param scratch At least 2*m elements; not aliased with @p in or @p out.
 * @param inverse True for the inverse transform.
 */
template<typename T>
void bluestein_transform(const std::vector<std::complex<T>>& chirp,
                         const std::vector<std::complex<T>>& kernel,
                         const FFTPlan<T>& inner,
                         const std::complex<T>* in, std::complex<T>* out,
                         std::complex<T>* scratch, bool inverse) {
    const std::size_t n = chirp.size();
    const std::size_t m = kernel.size();
    std::complex<T>* a = scratch;
    std::complex<T>* c = scratch + m;

    const T sign = inverse ? T(-1) : T(1);
    for (std::size_t j = 0; j < n; ++j) {
        const std::complex<T> x(in[j].real(), sign * in[j].imag());
        a[j] = cmul(x, chirp[j]);
    }
    std::fill(a + n, a + m, std::complex<T>(T(0), T(0)));

    inner.execute(Direction::Forward, a, c);
    for (std::size_t k = 0; k < m; ++k)
        c[k] = cmul(c[k], kernel[k]);

    // Inverse FFT of c through conjugation: ifft(z) = conj(F(conj(z))) / m.
    for (std::size_t k = 0; k < m; ++k)
        c[k] = std::complex<T>(c[k].real(), -c[k].imag());
    inner.execute(Direction::Forward, c, a);

    const T inv_m = T(1) / static_cast<T>(m);
    for (std::size_t k = 0; k < n; ++k) {
        const std::complex<T> conv(a[k].real() * inv_m, -a[k].imag() * inv_m);
        const std::complex<T> x = cmul(chirp[k], conv);
        out[k] = inverse ? std::complex<T>(x.real(), -x.imag()) : x;
    }
}

/**
 * @brief Rader's transform of prime length p = perm.size() + 1.
 *
 * With g a primitive root and perm[q] = g^q mod p, the DFT's nonzero indices
 * reduce to a cyclic convolution of length L = p-1:
 *   X[g^(-m)] = x_0 + sum_q x[g^q] * W^(g^(q-m)),   W = exp(-2*pi*i/p),
 * computed through the transform of length L held by @p inner. X_0 is the sum
 * of all inputs.
 *
 * The inverse transform uses IDFT(x) = conj(DFT(conj(x))), unscaled.
 *
 * @param perm    perm[q] = g^q mod p for q in [0, L).
 * @param kernel  Forward transform of b_r = W^(g^(-r)), length L.
 * @param inner   Unnormalized plan of length L.
 * @param in      Input, p elements, not aliased with @p out.
 * @param out     Output, p elements, before scaling.
 * @param scratch At least 2*L elements; not aliased with @p in or @p out.
 * @param inverse True for the inverse transform.
 */
template<typename T>
void rader_transform(const std::vector<std::size_t>& perm,
                     const std::vector<std::complex<T>>& kernel,
                     const FFTPlan<T>& inner,
                     const std::complex<T>* in, std::complex<T>* out,
                     std::complex<T>* scratch, bool inverse) {
    const std::size_t len = perm.size();
    const std::size_t p = len + 1;
    std::complex<T>* a = scratch;
    std::complex<T>* c = scratch + len;

    const T sign = inverse ? T(-1) : T(1);
    auto load = [&](std::size_t i) {
        return std::complex<T>(in[i].real(), sign * in[i].imag());
    };

    // All inputs are read before any output is written, so no read sees a
    // partially written result.
    const std::complex<T> x0 = load(0);
    std::complex<T> total = x0;
    for (std::size_t i = 1; i < p; ++i)
        total += load(i);
    for (std::size_t q = 0; q < len; ++q)
        a[q] = load(perm[q]);

    inner.execute(Direction::Forward, a, c);
    for (std::size_t k = 0; k < len; ++k)
        c[k] = cmul(c[k], kernel[k]);

    // Inverse FFT of the product through conjugation, as in bluestein_transform.
    for (std::size_t k = 0; k < len; ++k)
        c[k] = std::complex<T>(c[k].real(), -c[k].imag());
    inner.execute(Direction::Forward, c, a);

    const T inv_len = T(1) / static_cast<T>(len);
    for (std::size_t m = 0; m < len; ++m) {
        const std::complex<T> conv(a[m].real() * inv_len, -a[m].imag() * inv_len);
        const std::complex<T> value = x0 + conv;
        out[perm[(len - m) % len]] = inverse ? std::complex<T>(value.real(), -value.imag()) : value;
    }
    out[0] = inverse ? std::complex<T>(total.real(), -total.imag()) : total;
}

/**
 * @brief In-place iterative radix-2 decimation-in-time FFT (Cooley-Tukey).
 *
 * The stage twiddles are read from @p stage_tw, laid out as, for each stage
 * of length len = 2, 4, ..., N, the half = len/2 values W_len^k with
 * W_len = exp(-2*pi*i/len). Access is contiguous in k, and the block loop is
 * the outer loop, as in radix4_in_place.
 *
 * @param stage_tw Stage twiddle table in precision T, built by the plan.
 * @param n        Transform length, a power of two.
 * @param swaps    Bit-reversal permutation, applied before the butterflies.
 * @param inverse  True for the inverse transform (conjugated twiddles).
 * @param data     N elements, transformed in place, before scaling.
 */
template<typename T>
void radix2_in_place(const std::vector<std::complex<T>>& stage_tw, std::size_t n,
                     const SwapList& swaps, bool inverse, std::complex<T>* data) {
    for (const auto& [a, b] : swaps)
        std::swap(data[a], data[b]);

    // Conjugation for the inverse transform, folded into a sign on the imaginary part.
    const T sign = inverse ? T(-1) : T(1);

    // Length 1 is the identity. The stages below need at least two elements.
    if (n < 2)
        return;

    // Stage len = 2 has the single twiddle 1: a plain butterfly, no multiplication.
    for (std::size_t i = 0; i < n; i += 2) {
        const std::complex<T> u = data[i];
        const std::complex<T> v = data[i + 1];
        data[i] = u + v;
        data[i + 1] = u - v;
    }
    if (n < 4)
        return;

    // Stage len = 4 has twiddles 1 and -i (forward) or +i (inverse). The second
    // one is a swap of components with a sign, so no complex product is needed.
    for (std::size_t i = 0; i < n; i += 4) {
        const std::complex<T> a2 = data[i + 2];
        const std::complex<T> a3 = data[i + 3];
        const std::complex<T> t = {sign * a3.imag(), -sign * a3.real()};
        const std::complex<T> u0 = data[i];
        const std::complex<T> u1 = data[i + 1];
        data[i] = u0 + a2;
        data[i + 2] = u0 - a2;
        data[i + 1] = u1 + t;
        data[i + 3] = u1 - t;
    }

    // Remaining stages use the table; the len = 2 and len = 4 entries occupy
    // offsets 0 and 1..2, so the generic loop starts at offset 3.
    std::size_t offset = 3;
    for (std::size_t len = 8; len <= n; len <<= 1) {
        const std::size_t half = len >> 1;
        const std::complex<T>* w = stage_tw.data() + offset;
        offset += half;

        for (std::size_t start = 0; start < n; start += len) {
            for (std::size_t k = 0; k < half; ++k) {
                const std::complex<T> wk(w[k].real(), sign * w[k].imag());
                const std::complex<T> u = data[start + k];
                const std::complex<T> v = cmul(data[start + k + half], wk);
                data[start + k] = u + v;
                data[start + k + half] = u - v;
            }
        }
    }
}

/**
 * @brief In-place iterative radix-4 decimation-in-time FFT.
 *
 * Each stage combines four sub-transforms of length q = len/4 using the
 * identity X[k + m*q] = sum_r W_len^(r*k) * Y_r[k] * W_4^(r*m), where
 * W_4 = -i for the forward transform and +i for the inverse.
 *
 * The stage twiddles are read from @p stage_tw, laid out as, for each stage,
 * the q values W^k, then the q values W^(2k), then the q values W^(3k), where
 * W = exp(-2*pi*i/len). Access is contiguous in k, and the block loop is the
 * outer loop, so every stage streams through memory once.
 *
 * @param stage_tw Stage twiddle table in precision T, built by the plan.
 * @param n        Transform length, a power of four.
 * @param swaps    Base-4 digit-reversal permutation, applied before the butterflies.
 * @param inverse  True for the inverse transform (conjugated twiddles).
 * @param data     N elements, transformed in place, before scaling.
 */
template<typename T>
void radix4_in_place(const std::vector<std::complex<T>>& stage_tw, std::size_t n,
                     const SwapList& swaps, bool inverse, std::complex<T>* data) {
    for (const auto& [a, b] : swaps)
        std::swap(data[a], data[b]);

    // Multiplication by -i (forward) or +i (inverse) is a swap and sign change.
    auto rotate = [inverse](std::complex<T> d) {
        return inverse ? std::complex<T>(-d.imag(), d.real())
                       : std::complex<T>(d.imag(), -d.real());
    };
    // Conjugation for the inverse transform, folded into a sign on the imaginary part.
    const T sign = inverse ? T(-1) : T(1);

    // Lengths below 4 have no radix-4 stage, so the code below must not run.
    if (n < 4)
        return;

    // Stage len = 4 (q = 1): every twiddle is 1, so only the rotation remains.
    for (std::size_t i = 0; i < n; i += 4) {
        const std::complex<T> a0 = data[i];
        const std::complex<T> a1 = data[i + 1];
        const std::complex<T> a2 = data[i + 2];
        const std::complex<T> a3 = data[i + 3];
        const std::complex<T> t0 = a0 + a2;
        const std::complex<T> t1 = a0 - a2;
        const std::complex<T> t2 = a1 + a3;
        const std::complex<T> t3 = rotate(a1 - a3);
        data[i] = t0 + t2;
        data[i + 1] = t1 + t3;
        data[i + 2] = t0 - t2;
        data[i + 3] = t1 - t3;
    }

    // The len = 4 stage occupies the first 3 table entries (q = 1).
    std::size_t offset = 3;
    for (std::size_t len = 16; len <= n; len <<= 2) {
        const std::size_t q = len >> 2;
        const std::complex<T>* w1 = stage_tw.data() + offset;
        const std::complex<T>* w2 = w1 + q;
        const std::complex<T>* w3 = w2 + q;
        offset += 3 * q;

        for (std::size_t start = 0; start < n; start += len) {
            for (std::size_t k = 0; k < q; ++k) {
                const std::complex<T> c1(w1[k].real(), sign * w1[k].imag());
                const std::complex<T> c2(w2[k].real(), sign * w2[k].imag());
                const std::complex<T> c3(w3[k].real(), sign * w3[k].imag());

                const std::complex<T> a0 = data[start + k];
                const std::complex<T> a1 = cmul(data[start + k + q], c1);
                const std::complex<T> a2 = cmul(data[start + k + 2 * q], c2);
                const std::complex<T> a3 = cmul(data[start + k + 3 * q], c3);

                const std::complex<T> t0 = a0 + a2;
                const std::complex<T> t1 = a0 - a2;
                const std::complex<T> t2 = a1 + a3;
                const std::complex<T> t3 = rotate(a1 - a3);

                data[start + k]         = t0 + t2;
                data[start + k + q]     = t1 + t3;
                data[start + k + 2 * q] = t0 - t2;
                data[start + k + 3 * q] = t1 - t3;
            }
        }
    }
}

} // namespace

/**
 * @brief Private state of an FFTPlan. Null in the owning object once moved from.
 *
 * Holds the precomputed twiddle factors exp(-2*pi*i*k/N) for k in [0, N),
 * computed in double precision regardless of T; the permutation of the
 * selected algorithm as a list of swaps, so that execute() does no index
 * arithmetic for reordering; and, for Radix2 and Radix4, the per-stage twiddle
 * table in precision T, laid out for contiguous access.
 */
template<typename T>
struct FFTPlan<T>::Impl {
    /**
     * @brief Validates the length, precomputes twiddles and the permutation.
     * @throws InvalidSizeException if @p n is zero.
     */
    Impl(std::size_t n, Normalization norm, Algorithm alg)
        : length(n), normalization(norm), algorithm(alg) {
        if (length == 0)
            throw InvalidSizeException("FFT length must be greater than zero");

        // exp(-2*pi*i*j/length) in T, from the double table, for j in [0, length).
        auto unit_root = [this](std::size_t j) {
            const std::complex<double> w = twiddles[j];
            return std::complex<T>(static_cast<T>(w.real()), static_cast<T>(w.imag()));
        };

        twiddles.reserve(length);
        const double step = 2.0 * std::numbers::pi / static_cast<double>(length);
        for (std::size_t k = 0; k < length; ++k)
            twiddles.push_back(std::polar(1.0, -step * static_cast<double>(k)));

        switch (algorithm) {
            case Algorithm::Radix4:
                swaps = build_digit_reversal_swaps(length);
                for (std::size_t len = 4; len <= length; len <<= 2) {
                    const std::size_t q = len >> 2;
                    const std::size_t stride = length / len;
                    for (std::size_t power = 1; power <= 3; ++power)
                        for (std::size_t k = 0; k < q; ++k) {
                            const std::complex<double> wd = twiddles[(power * k * stride) % length];
                            stage_tw.emplace_back(static_cast<T>(wd.real()), static_cast<T>(wd.imag()));
                        }
                }
                break;
            case Algorithm::Radix2:
                swaps = build_bit_reversal_swaps(length);
                for (std::size_t len = 2; len <= length; len <<= 1) {
                    const std::size_t half = len >> 1;
                    const std::size_t stride = length / len;
                    for (std::size_t k = 0; k < half; ++k) {
                        const std::complex<double> wd = twiddles[k * stride];
                        stage_tw.emplace_back(static_cast<T>(wd.real()), static_cast<T>(wd.imag()));
                    }
                }
                break;
            case Algorithm::MixedRadix: {
                factors = prime_factors(length);
                std::size_t level_len = length;
                for (const std::size_t p : factors) {
                    const std::size_t m = level_len / p;
                    const std::size_t step = length / level_len;
                    for (std::size_t r = 0; r < p; ++r)
                        for (std::size_t k = 0; k < m; ++k)
                            mixed_tw.push_back(unit_root(r * k * step));
                    for (std::size_t j = 0; j < p; ++j)
                        mixed_tw.push_back(unit_root(j * (length / p)));
                    level_len = m;
                }
                break;
            }
            case Algorithm::Rader: {
                const std::size_t len = length - 1;
                const std::uint64_t g = primitive_root(length);
                perm.resize(len);
                perm[0] = 1;
                for (std::size_t q = 1; q < len; ++q)
                    perm[q] = static_cast<std::size_t>(perm[q - 1] * g % length);

                // b_r = W^(g^(-r)), with g^(-r) = g^(len - r) since g^len = 1.
                std::vector<std::complex<T>> b(len);
                for (std::size_t r = 0; r < len; ++r) {
                    const double angle = -2.0 * std::numbers::pi
                                       * static_cast<double>(perm[(len - r) % len])
                                       / static_cast<double>(length);
                    const std::complex<double> w = std::polar(1.0, angle);
                    b[r] = std::complex<T>(static_cast<T>(w.real()), static_cast<T>(w.imag()));
                }
                inner = std::make_unique<FFTPlan<T>>(len, Normalization::None);
                kernel.assign(len, std::complex<T>(T(0), T(0)));
                inner->execute(Direction::Forward, b.data(), kernel.data());
                break;
            }
            case Algorithm::Bluestein: {
                const std::size_t m = bluestein_convolution_length(length);
                const std::uint64_t period = 2 * static_cast<std::uint64_t>(length);
                // exp(+/- i*pi*j^2/n), with j^2 reduced modulo 2n to keep the angle small.
                auto chirp_at = [&](std::size_t j, double sgn) {
                    const std::uint64_t r = (static_cast<std::uint64_t>(j) * j) % period;
                    const double angle = sgn * std::numbers::pi * static_cast<double>(r)
                                       / static_cast<double>(length);
                    return std::polar(1.0, angle);
                };
                chirp.reserve(length);
                for (std::size_t j = 0; j < length; ++j) {
                    const std::complex<double> c = chirp_at(j, -1.0);
                    chirp.emplace_back(static_cast<T>(c.real()), static_cast<T>(c.imag()));
                }
                std::vector<std::complex<T>> wrapped(m, std::complex<T>(T(0), T(0)));
                wrapped[0] = std::complex<T>(T(1), T(0));
                for (std::size_t j = 1; j < length; ++j) {
                    const std::complex<double> c = chirp_at(j, +1.0);
                    const std::complex<T> v(static_cast<T>(c.real()), static_cast<T>(c.imag()));
                    wrapped[j] = v;
                    wrapped[m - j] = v;
                }
                inner = std::make_unique<FFTPlan<T>>(m, Normalization::None);
                kernel.assign(m, std::complex<T>(T(0), T(0)));
                inner->execute(Direction::Forward, wrapped.data(), kernel.data());
                break;
            }
            default: break;
        }
    }

    std::size_t length;
    Normalization normalization;
    Algorithm algorithm;
    std::vector<std::complex<double>> twiddles;
    SwapList swaps;
    std::vector<std::complex<T>> stage_tw;  // Radix2 and Radix4, see the kernels.
    std::vector<std::size_t> factors;       // MixedRadix only: prime factors of length.
    std::vector<std::complex<T>> mixed_tw;  // MixedRadix only: per-level twiddle blocks, see mixed_radix_rec.
    std::vector<std::complex<T>> chirp;     // Bluestein only: exp(-i*pi*j^2/n).
    std::vector<std::complex<T>> kernel;    // Bluestein and Rader: forward transform of the kernel.
    std::unique_ptr<FFTPlan<T>> inner;      // Bluestein and Rader: plan of length kernel.size().
    std::vector<std::size_t> perm;          // Rader only: perm[q] = g^q mod length.
};

template<typename T>
FFTPlan<T>::FFTPlan(std::size_t size, Normalization normalization)
    : impl_(std::make_unique<Impl>(size, normalization, select_algorithm(size))) {}

template<typename T>
FFTPlan<T>::~FFTPlan() = default;

template<typename T>
FFTPlan<T>::FFTPlan(FFTPlan&& other) noexcept = default;

template<typename T>
FFTPlan<T>& FFTPlan<T>::operator=(FFTPlan&& other) noexcept = default;

template<typename T>
std::size_t FFTPlan<T>::size() const noexcept {
    return impl_ ? impl_->length : 0;
}

template<typename T>
Shape<1> FFTPlan<T>::shape() const {
    if (!impl_)
        throw FFTException("FFTPlan::shape() called on a moved-from plan");
    return Shape<1>({impl_->length});
}

template<typename T>
Normalization FFTPlan<T>::normalization() const noexcept {
    return impl_ ? impl_->normalization : Normalization::None;
}

template<typename T>
Precision FFTPlan<T>::precision() const noexcept {
    if constexpr (std::is_same_v<T, float>)
        return Precision::Float32;
    else
        return Precision::Float64;
}

template<typename T>
Algorithm FFTPlan<T>::algorithm() const noexcept {
    return impl_ ? impl_->algorithm : Algorithm::Unselected;
}

template<typename T>
std::size_t FFTPlan<T>::workspace_size() const noexcept {
    if (!impl_)
        return 0;
    switch (impl_->algorithm) {
        case Algorithm::MixedRadix: return impl_->length;
        case Algorithm::Bluestein:
        case Algorithm::Rader:      return 2 * impl_->kernel.size();
        default:                    return 0;
    }
}

template<typename T>
void FFTPlan<T>::execute(Direction direction,
                         const std::complex<T>* in,
                         std::complex<T>* out) const {
    // Empty until needed: radix and direct paths never touch it.
    Workspace<T> workspace;
    execute(direction, in, out, workspace);
}

template<typename T>
void FFTPlan<T>::execute(Direction direction,
                         const std::complex<T>* in,
                         std::complex<T>* out,
                         Workspace<T>& workspace) const {
    const std::size_t need = workspace_size();
    if (workspace.capacity() < need)
        workspace.resize(need);
    execute(direction, in, out, workspace.data(), workspace.capacity());
}

template<typename T>
void FFTPlan<T>::execute(Direction direction,
                         const std::complex<T>* in,
                         std::complex<T>* out,
                         std::complex<T>* scratch,
                         std::size_t scratch_size) const {
    if (!impl_)
        throw FFTException("FFTPlan::execute() called on a moved-from plan");
    if (in == nullptr || out == nullptr)
        throw InvalidBufferException("FFT input and output buffers must not be null");

    const std::size_t n = impl_->length;
    if (detail::ranges_overlap(in, n * sizeof(std::complex<T>), out, n * sizeof(std::complex<T>)))
        throw InvalidBufferException("FFT input and output buffers must not overlap");

    const std::size_t need = workspace_size();
    if (need > 0 && (scratch == nullptr || scratch_size < need))
        throw InvalidBufferException("FFT scratch buffer is smaller than workspace_size()");

    const bool inverse = direction == Direction::Inverse;

    switch (impl_->algorithm) {
        case Algorithm::Radix4:
            std::copy(in, in + n, out);
            radix4_in_place(impl_->stage_tw, n, impl_->swaps, inverse, out);
            break;
        case Algorithm::Radix2:
            std::copy(in, in + n, out);
            radix2_in_place(impl_->stage_tw, n, impl_->swaps, inverse, out);
            break;
        case Algorithm::MixedRadix:
            mixed_radix_rec(impl_->mixed_tw.data(), impl_->factors, 0, in, 1, n, out,
                            scratch, inverse);
            break;
        case Algorithm::Bluestein:
            bluestein_transform(impl_->chirp, impl_->kernel, *impl_->inner,
                                in, out, scratch, inverse);
            break;
        case Algorithm::Rader:
            rader_transform(impl_->perm, impl_->kernel, *impl_->inner,
                            in, out, scratch, inverse);
            break;
        default:
            direct_dft(impl_->twiddles, inverse, in, out);
            break;
    }

    const double scale = detail::scale_factor(impl_->normalization, direction, n);
    if (scale != 1.0) {
        const auto s = static_cast<T>(scale);
        for (std::size_t k = 0; k < n; ++k)
            out[k] *= s;
    }
}

template<typename T>
void FFTPlan<T>::execute_inplace(Direction direction, std::complex<T>* data) const {
    Workspace<T> workspace;
    execute_inplace(direction, data, workspace);
}

template<typename T>
void FFTPlan<T>::execute_inplace(Direction direction,
                                 std::complex<T>* data,
                                 Workspace<T>& workspace) const {
    if (!impl_)
        throw FFTException("FFTPlan::execute_inplace() called on a moved-from plan");
    if (data == nullptr)
        throw InvalidBufferException("FFT data buffer must not be null");

    // The input is copied out first, into the tail of the workspace; the algorithm's
    // own scratch occupies the head. The two regions never overlap.
    const std::size_t n = impl_->length;
    const std::size_t scratch_need = workspace_size();
    if (workspace.capacity() < scratch_need + n)
        workspace.resize(scratch_need + n);
    std::complex<T>* input_copy = workspace.data() + scratch_need;
    std::copy(data, data + n, input_copy);
    execute(direction, input_copy, data, workspace.data(), scratch_need);
}

template<typename T>
void FFTPlan<T>::execute_batch(Direction direction,
                               const std::complex<T>* in,
                               std::complex<T>* out,
                               std::size_t count,
                               std::size_t in_distance,
                               std::size_t out_distance,
                               Workspace<T>& workspace) const {
    if (!impl_)
        throw FFTException("FFTPlan::execute_batch() called on a moved-from plan");
    if (count == 0)
        return;
    if (in == nullptr || out == nullptr)
        throw InvalidBufferException("FFT batch buffers must not be null");

    const std::size_t n = impl_->length;
    if (count > 1 && out_distance < n)
        throw InvalidBufferException("FFT batch output distance must be at least size()");
    const std::size_t in_extent = (count - 1) * in_distance + n;
    const std::size_t out_extent = (count - 1) * out_distance + n;
    if (detail::ranges_overlap(in, in_extent * sizeof(std::complex<T>),
                               out, out_extent * sizeof(std::complex<T>)))
        throw InvalidBufferException("FFT batch input and output must not overlap");

    for (std::size_t b = 0; b < count; ++b)
        execute(direction, in + b * in_distance, out + b * out_distance, workspace);
}

template<typename T>
void FFTPlan<T>::execute_batch(Direction direction,
                               const std::complex<T>* in,
                               std::complex<T>* out,
                               std::size_t count,
                               std::size_t in_distance,
                               std::size_t out_distance,
                               unsigned threads) const {
    // Validate once for the whole batch, then split the work. The sequential
    // overload repeats the same checks on the sub-batches, which cannot fail here.
    if (!impl_)
        throw FFTException("FFTPlan::execute_batch() called on a moved-from plan");
    if (count == 0)
        return;
    if (in == nullptr || out == nullptr)
        throw InvalidBufferException("FFT batch buffers must not be null");
    if (count > 1 && out_distance < impl_->length)
        throw InvalidBufferException("FFT batch output distance must be at least size()");
    // Checked on the whole batch: a sub-batch of one transform cannot see an overlap
    // between one thread's input and another thread's output.
    const std::size_t n = impl_->length;
    const std::size_t in_extent = (count - 1) * in_distance + n;
    const std::size_t out_extent = (count - 1) * out_distance + n;
    if (detail::ranges_overlap(in, in_extent * sizeof(std::complex<T>),
                               out, out_extent * sizeof(std::complex<T>)))
        throw InvalidBufferException("FFT batch input and output must not overlap");

    if (threads == 0) {
        threads = std::thread::hardware_concurrency();
        if (threads == 0)
            threads = 1;
    }
    if (threads > count)
        threads = static_cast<unsigned>(count);

    if (threads == 1) {
        Workspace<T> workspace;
        execute_batch(direction, in, out, count, in_distance, out_distance, workspace);
        return;
    }

    std::vector<std::exception_ptr> errors(threads);
    auto run_block = [&](unsigned t) {
        const std::size_t begin = count * t / threads;
        const std::size_t end = count * (t + 1) / threads;
        try {
            Workspace<T> workspace;
            execute_batch(direction, in + begin * in_distance, out + begin * out_distance,
                          end - begin, in_distance, out_distance, workspace);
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

// Explicit instantiation definitions. Export comes from the class definition.
template class FFTPlan<float>;
template class FFTPlan<double>;

} // namespace Spectrum
