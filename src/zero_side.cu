/**
 * @file zero_side.cu
 * @brief CUDA evaluation and validation of the discrete moment at zeta zeros.
 *
 * For Q(x,y)=x^2+5y^2, the class-number-two decomposition gives
 *
 *   Z_Q(rho)=L(rho,chi_{-4})L(rho,chi_5)
 *
 * whenever zeta(rho)=0.  At the tabulated critical-line zeros the summand in
 * the discrete moment is therefore
 *
 *   |L(1/2+i gamma,chi_{-4})L(1/2+i gamma,chi_5)|^2.
 *
 * The two Dirichlet L-values are evaluated through the finite Hurwitz-zeta
 * decomposition and an Euler--Maclaurin tail.  The production kernel assigns
 * one CUDA warp to one ordinate.  A separate serial kernel is kept as an
 * independent implementation check.
 */
#include "epstein/zero_side.hpp"

#include "epstein/complex_math.cuh"
#include "epstein/constants.hpp"
#include "epstein/cuda_check.hpp"
#include "epstein/device_buffer.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

namespace epstein {
namespace {

/** Bernoulli number B_{2k} divided by (2k)!, for 1<=k<=16. */
EPSTEIN_HD double bernoulli_coefficient(int index) {
    switch (index) {
        case 1:  return  8.3333333333333333333333333333333333e-2;
        case 2:  return -1.3888888888888888888888888888888889e-3;
        case 3:  return  3.3068783068783068783068783068783069e-5;
        case 4:  return -8.2671957671957671957671957671957672e-7;
        case 5:  return  2.0876756987868098979210090321201432e-8;
        case 6:  return -5.2841901386874931848476822021795567e-10;
        case 7:  return  1.3382536530684678832826980975139123e-11;
        case 8:  return -3.3896802963225828668301953912494420e-13;
        case 9:  return  8.5860620562778445641359054504240762e-15;
        case 10: return -2.1748686985580618730415164238656687e-16;
        case 11: return  5.5090028283602295152026526089020010e-18;
        case 12: return -1.3954464685812523340707686264063548e-19;
        case 13: return  3.5347070396294674716932299778037993e-21;
        case 14: return -8.9535174270375468504026113181127579e-23;
        case 15: return  2.2679524523376830603109508362972440e-24;
        case 16: return -5.7447906688722024452638819876072045e-26;
        default: return 0.0;
    }
}

/** Evaluate chi_{-4} or chi_5 on an integer residue. */
EPSTEIN_HD int character_value(int character_id, int integer) {
    if (character_id == 4) {
        const int residue = integer & 3;
        if (residue == 1) {
            return 1;
        }
        if (residue == 3) {
            return -1;
        }
        return 0;
    }

    int residue = integer % 5;
    if (residue < 0) {
        residue += 5;
    }
    if (residue == 1 || residue == 4) {
        return 1;
    }
    if (residue == 2 || residue == 3) {
        return -1;
    }
    return 0;
}

/** Euler--Maclaurin tail for zeta(1/2+it,a), beginning at x=N+a. */
EPSTEIN_HD ComplexValue hurwitz_tail(
    double height,
    double x,
    int correction_terms
) {
    const double logarithm = log(x);
    double sine = 0.0;
    double cosine = 0.0;
    sine_cosine(-height * logarithm, &sine, &cosine);
    const ComplexValue phase(cosine, sine);

    const ComplexValue x_to_one_minus_s = scale(phase, sqrt(x));
    const ComplexValue s_minus_one(-0.5, height);
    ComplexValue tail = divide(x_to_one_minus_s, s_minus_one);

    // The 1/2 x^{-s} endpoint term.
    tail = add(tail, scale(phase, 0.5 / sqrt(x)));

    // Sum B_{2k}/(2k)! (s)_{2k-1} x^{-s-2k+1}.
    ComplexValue rising_factor(0.5, height);  // (s)_1
    for (int index = 1; index <= correction_terms; ++index) {
        const double exponent = -(2.0 * static_cast<double>(index) - 0.5);
        const double amplitude = exp(exponent * logarithm);
        const ComplexValue term = scale(
            multiply(rising_factor, phase),
            bernoulli_coefficient(index) * amplitude
        );
        tail = add(tail, term);

        if (index < correction_terms) {
            const ComplexValue next_one(
                0.5 + static_cast<double>(2 * index - 1), height
            );
            const ComplexValue next_two(
                0.5 + static_cast<double>(2 * index), height
            );
            rising_factor = multiply(
                multiply(rising_factor, next_one), next_two
            );
        }
    }

    return tail;
}

/** Read-only table access, using the CUDA read-only cache on the device. */
EPSTEIN_HD double cached_double(const double* table, std::size_t index) {
#if defined(__CUDA_ARCH__)
    return __ldg(table + index);
#else
    return table[index];
#endif
}

/** Serial L-value evaluator used only by validation. */
__device__ ComplexValue evaluate_l_value_serial(
    double height,
    int character_id,
    double cutoff_factor,
    int correction_terms,
    const double* logarithms,
    const double* inverse_square_roots
) {
    const int modulus = character_id == 4 ? 4 : 5;
    int cutoff = static_cast<int>(
        ceil(cutoff_factor * height / (2.0 * kPi))
    );
    cutoff = cutoff < 16 ? 16 : cutoff;

    CompensatedComplexSum total;
    for (int residue = 1; residue <= modulus; ++residue) {
        const int character = character_value(character_id, residue);
        if (character == 0) {
            continue;
        }

        for (int index = 0; index < cutoff; ++index) {
            const std::size_t integer =
                static_cast<std::size_t>(residue)
                + static_cast<std::size_t>(modulus)
                    * static_cast<std::size_t>(index);
            const double log_integer = cached_double(logarithms, integer);
            const double inverse_root = cached_double(
                inverse_square_roots, integer
            );
            double sine = 0.0;
            double cosine = 0.0;
            sine_cosine(-height * log_integer, &sine, &cosine);
            const double amplitude = static_cast<double>(character)
                                   * inverse_root;
            total.add(amplitude * cosine, amplitude * sine);
        }

        const double x = static_cast<double>(cutoff)
            + static_cast<double>(residue) / static_cast<double>(modulus);
        const double log_modulus = cached_double(
            logarithms, static_cast<std::size_t>(modulus)
        );
        const double inverse_root_modulus = cached_double(
            inverse_square_roots, static_cast<std::size_t>(modulus)
        );
        double sine = 0.0;
        double cosine = 0.0;
        sine_cosine(-height * log_modulus, &sine, &cosine);
        const ComplexValue modulus_to_minus_s(
            cosine * inverse_root_modulus,
            sine * inverse_root_modulus
        );
        const ComplexValue tail = multiply(
            modulus_to_minus_s,
            hurwitz_tail(height, x, correction_terms)
        );
        total.add(scale(tail, static_cast<double>(character)));
    }

    return total.value();
}

/** Warp-parallel L-value evaluator used in the production calculation. */
__device__ ComplexValue evaluate_l_value_warp(
    double height,
    int character_id,
    double cutoff_factor,
    int correction_terms,
    const double* logarithms,
    const double* inverse_square_roots,
    int lane
) {
    const int modulus = character_id == 4 ? 4 : 5;
    int cutoff = static_cast<int>(
        ceil(cutoff_factor * height / (2.0 * kPi))
    );
    cutoff = cutoff < 16 ? 16 : cutoff;

    CompensatedComplexSum local;
    for (int residue = 1; residue <= modulus; ++residue) {
        const int character = character_value(character_id, residue);
        if (character == 0) {
            continue;
        }

        for (int index = lane; index < cutoff; index += 32) {
            const std::size_t integer =
                static_cast<std::size_t>(residue)
                + static_cast<std::size_t>(modulus)
                    * static_cast<std::size_t>(index);
            const double log_integer = cached_double(logarithms, integer);
            const double inverse_root = cached_double(
                inverse_square_roots, integer
            );
            double sine = 0.0;
            double cosine = 0.0;
            sine_cosine(-height * log_integer, &sine, &cosine);
            const double amplitude = static_cast<double>(character)
                                   * inverse_root;
            local.add(amplitude * cosine, amplitude * sine);
        }
    }

    ComplexValue total = local.value();
    for (int offset = 16; offset > 0; offset >>= 1) {
        total.real += __shfl_down_sync(0xffffffffU, total.real, offset);
        total.imag += __shfl_down_sync(0xffffffffU, total.imag, offset);
    }

    if (lane == 0) {
        const double log_modulus = cached_double(
            logarithms, static_cast<std::size_t>(modulus)
        );
        const double inverse_root_modulus = cached_double(
            inverse_square_roots, static_cast<std::size_t>(modulus)
        );
        double sine = 0.0;
        double cosine = 0.0;
        sine_cosine(-height * log_modulus, &sine, &cosine);
        const ComplexValue modulus_to_minus_s(
            cosine * inverse_root_modulus,
            sine * inverse_root_modulus
        );

        for (int residue = 1; residue <= modulus; ++residue) {
            const int character = character_value(character_id, residue);
            if (character == 0) {
                continue;
            }
            const double x = static_cast<double>(cutoff)
                + static_cast<double>(residue)
                    / static_cast<double>(modulus);
            const ComplexValue tail = multiply(
                modulus_to_minus_s,
                hurwitz_tail(height, x, correction_terms)
            );
            total = add(total, scale(tail, static_cast<double>(character)));
        }
    }

    return total;
}

/** Production kernel: one warp evaluates one zero contribution. */
__global__ void zero_moment_warp_kernel(
    const double* ordinates,
    std::size_t count,
    double cutoff_factor,
    int correction_terms,
    const double* logarithms,
    const double* inverse_square_roots,
    double* contributions
) {
    const int lane = static_cast<int>(threadIdx.x & 31U);
    const int warp_in_block = static_cast<int>(threadIdx.x >> 5U);
    const int warps_per_block = static_cast<int>(blockDim.x >> 5U);
    const std::size_t index =
        static_cast<std::size_t>(blockIdx.x) * warps_per_block
        + static_cast<std::size_t>(warp_in_block);

    if (index >= count) {
        return;
    }

    const double height = ordinates[index];
    const ComplexValue l4 = evaluate_l_value_warp(
        height, 4, cutoff_factor, correction_terms,
        logarithms, inverse_square_roots, lane
    );
    const ComplexValue l5 = evaluate_l_value_warp(
        height, 5, cutoff_factor, correction_terms,
        logarithms, inverse_square_roots, lane
    );

    if (lane == 0) {
        contributions[index] = squared_modulus(l4) * squared_modulus(l5);
    }
}

/** Independent serial kernel used for selected validation ordinates. */
__global__ void zero_moment_serial_kernel(
    const double* ordinates,
    std::size_t count,
    double cutoff_factor,
    int correction_terms,
    const double* logarithms,
    const double* inverse_square_roots,
    double* contributions
) {
    const std::size_t index =
        static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= count) {
        return;
    }

    const double height = ordinates[index];
    const ComplexValue l4 = evaluate_l_value_serial(
        height, 4, cutoff_factor, correction_terms,
        logarithms, inverse_square_roots
    );
    const ComplexValue l5 = evaluate_l_value_serial(
        height, 5, cutoff_factor, correction_terms,
        logarithms, inverse_square_roots
    );
    contributions[index] = squared_modulus(l4) * squared_modulus(l5);
}

/** Build the logarithm and reciprocal-square-root lookup tables. */
std::pair<std::vector<double>, std::vector<double>> make_lookup_tables(
    const std::vector<double>& zeros,
    std::size_t count,
    double cutoff_factor
) {
    const long double cutoff_estimate = ceil(
        static_cast<long double>(cutoff_factor)
        * static_cast<long double>(zeros[count - 1U])
        / (2.0L * static_cast<long double>(kPi))
    );
    if (cutoff_estimate
        > static_cast<long double>(std::numeric_limits<int>::max() / 5)) {
        throw std::runtime_error(
            "The Euler--Maclaurin lookup table would exceed the supported "
            "integer range."
        );
    }

    const std::size_t cutoff = static_cast<std::size_t>(
        std::max<long double>(16.0L, cutoff_estimate)
    );
    const std::size_t maximum_integer = 5U * cutoff + 5U;

    std::vector<double> logarithms(maximum_integer + 1U, 0.0);
    std::vector<double> inverse_square_roots(maximum_integer + 1U, 0.0);
    for (std::size_t integer = 1U;
         integer <= maximum_integer;
         ++integer) {
        const double value = static_cast<double>(integer);
        logarithms[integer] = std::log(value);
        inverse_square_roots[integer] = 1.0 / std::sqrt(value);
    }

    return {std::move(logarithms), std::move(inverse_square_roots)};
}

/** Evaluate the first count zero contributions with either CUDA kernel. */
std::vector<double> compute_zero_contributions(
    const std::vector<double>& zeros,
    std::size_t count,
    double cutoff_factor,
    int correction_terms,
    int batch_size,
    bool serial_kernel
) {
    std::vector<double> output(count);
    if (count == 0U) {
        return output;
    }

    auto tables = make_lookup_tables(zeros, count, cutoff_factor);
    const std::vector<double>& logarithms = tables.first;
    const std::vector<double>& inverse_square_roots = tables.second;

    DeviceBuffer<double> device_ordinates(
        static_cast<std::size_t>(batch_size)
    );
    DeviceBuffer<double> device_output(
        static_cast<std::size_t>(batch_size)
    );
    DeviceBuffer<double> device_logarithms(logarithms.size());
    DeviceBuffer<double> device_inverse_roots(inverse_square_roots.size());

    EPSTEIN_CUDA_CHECK(cudaMemcpy(
        device_logarithms.data(),
        logarithms.data(),
        logarithms.size() * sizeof(double),
        cudaMemcpyHostToDevice
    ));
    EPSTEIN_CUDA_CHECK(cudaMemcpy(
        device_inverse_roots.data(),
        inverse_square_roots.data(),
        inverse_square_roots.size() * sizeof(double),
        cudaMemcpyHostToDevice
    ));

    constexpr int threads = 128;
    for (std::size_t begin = 0U;
         begin < count;
         begin += static_cast<std::size_t>(batch_size)) {
        const std::size_t current_count = std::min(
            static_cast<std::size_t>(batch_size), count - begin
        );
        EPSTEIN_CUDA_CHECK(cudaMemcpy(
            device_ordinates.data(),
            zeros.data() + begin,
            current_count * sizeof(double),
            cudaMemcpyHostToDevice
        ));

        if (serial_kernel) {
            const int blocks = static_cast<int>(
                (current_count + threads - 1U) / threads
            );
            zero_moment_serial_kernel<<<blocks, threads>>>(
                device_ordinates.data(), current_count,
                cutoff_factor, correction_terms,
                device_logarithms.data(), device_inverse_roots.data(),
                device_output.data()
            );
        } else {
            constexpr int warps_per_block = threads / 32;
            const int blocks = static_cast<int>(
                (current_count + warps_per_block - 1U)
                / warps_per_block
            );
            zero_moment_warp_kernel<<<blocks, threads>>>(
                device_ordinates.data(), current_count,
                cutoff_factor, correction_terms,
                device_logarithms.data(), device_inverse_roots.data(),
                device_output.data()
            );
        }

        EPSTEIN_CUDA_CHECK(cudaGetLastError());
        EPSTEIN_CUDA_CHECK(cudaDeviceSynchronize());
        EPSTEIN_CUDA_CHECK(cudaMemcpy(
            output.data() + begin,
            device_output.data(),
            current_count * sizeof(double),
            cudaMemcpyDeviceToHost
        ));

        std::cerr << "Zero contributions: "
                  << std::min(count, begin + current_count)
                  << '/' << count << '\r';
    }
    std::cerr << '\n';

    return output;
}

/** FNV-1a hash used to identify the zero prefix in a binary cache. */
u64 hash_bytes(u64 hash, const void* data, std::size_t size) {
    const auto* bytes = static_cast<const unsigned char*>(data);
    for (std::size_t index = 0U; index < size; ++index) {
        hash ^= static_cast<u64>(bytes[index]);
        hash *= 1099511628211ULL;
    }
    return hash;
}

/** Hash the exact prefix of zero ordinates stored in a cache. */
u64 zero_prefix_hash(const std::vector<double>& zeros, std::size_t count) {
    u64 hash = 1469598103934665603ULL;
    const u64 count_as_u64 = static_cast<u64>(count);
    hash = hash_bytes(hash, &count_as_u64, sizeof(count_as_u64));
    for (std::size_t index = 0U; index < count; ++index) {
        u64 bits = 0ULL;
        std::memcpy(&bits, &zeros[index], sizeof(bits));
        hash = hash_bytes(hash, &bits, sizeof(bits));
    }
    return hash;
}

/** Fixed magic bytes at the beginning of every zero-contribution cache. */
constexpr char kZeroCacheMagic[16] = {
    'E', 'P', 'S', 'T', 'E', 'I', 'N', 'Z',
    'E', 'R', 'O', '4', 0, 0, 0, 0
};

/** Load a zero cache only when all numerical parameters match exactly. */
bool load_zero_cache(
    const std::filesystem::path& path,
    const std::vector<double>& zeros,
    std::size_t count,
    double cutoff_factor,
    int correction_terms,
    std::vector<double>& values
) {
    std::ifstream input(path, std::ios::binary);
    if (!input) {
        return false;
    }

    char magic[sizeof(kZeroCacheMagic)]{};
    u32 version = 0U;
    u32 stored_correction_terms = 0U;
    u64 stored_count = 0ULL;
    u64 stored_zero_hash = 0ULL;
    double stored_cutoff_factor = 0.0;

    input.read(magic, sizeof(magic));
    input.read(reinterpret_cast<char*>(&version), sizeof(version));
    input.read(
        reinterpret_cast<char*>(&stored_correction_terms),
        sizeof(stored_correction_terms)
    );
    input.read(reinterpret_cast<char*>(&stored_count), sizeof(stored_count));
    input.read(
        reinterpret_cast<char*>(&stored_zero_hash),
        sizeof(stored_zero_hash)
    );
    input.read(
        reinterpret_cast<char*>(&stored_cutoff_factor),
        sizeof(stored_cutoff_factor)
    );

    if (!input
        || std::memcmp(magic, kZeroCacheMagic, sizeof(kZeroCacheMagic)) != 0
        || version != kCacheVersion
        || stored_correction_terms != static_cast<u32>(correction_terms)
        || stored_count != static_cast<u64>(count)
        || stored_zero_hash != zero_prefix_hash(zeros, count)
        || stored_cutoff_factor != cutoff_factor) {
        return false;
    }

    values.resize(count);
    input.read(
        reinterpret_cast<char*>(values.data()),
        static_cast<std::streamsize>(count * sizeof(double))
    );
    return static_cast<bool>(input);
}

/** Replace a target by a completed temporary file. */
void replace_file_atomically(
    const std::filesystem::path& temporary,
    const std::filesystem::path& target
) {
    std::error_code error;
    std::filesystem::remove(target, error);
    error.clear();
    std::filesystem::rename(temporary, target, error);
    if (error) {
        throw std::runtime_error(
            "Could not replace " + target.string() + ": " + error.message()
        );
    }
}

/** Write zero contributions together with compatibility metadata. */
void save_zero_cache(
    const std::filesystem::path& path,
    const std::vector<double>& zeros,
    std::size_t count,
    double cutoff_factor,
    int correction_terms,
    const std::vector<double>& values
) {
    if (!path.parent_path().empty()) {
        std::filesystem::create_directories(path.parent_path());
    }
    const std::filesystem::path temporary = path.string() + ".tmp";
    std::ofstream output(temporary, std::ios::binary | std::ios::trunc);
    if (!output) {
        throw std::runtime_error(
            "Could not write zero cache: " + temporary.string()
        );
    }

    const u32 version = kCacheVersion;
    const u32 stored_correction_terms = static_cast<u32>(correction_terms);
    const u64 stored_count = static_cast<u64>(count);
    const u64 stored_zero_hash = zero_prefix_hash(zeros, count);

    output.write(kZeroCacheMagic, sizeof(kZeroCacheMagic));
    output.write(
        reinterpret_cast<const char*>(&version), sizeof(version)
    );
    output.write(
        reinterpret_cast<const char*>(&stored_correction_terms),
        sizeof(stored_correction_terms)
    );
    output.write(
        reinterpret_cast<const char*>(&stored_count), sizeof(stored_count)
    );
    output.write(
        reinterpret_cast<const char*>(&stored_zero_hash),
        sizeof(stored_zero_hash)
    );
    output.write(
        reinterpret_cast<const char*>(&cutoff_factor), sizeof(cutoff_factor)
    );
    output.write(
        reinterpret_cast<const char*>(values.data()),
        static_cast<std::streamsize>(values.size() * sizeof(double))
    );
    output.close();
    if (!output) {
        throw std::runtime_error(
            "Failed while writing zero cache: " + temporary.string()
        );
    }

    replace_file_atomically(temporary, path);
}

}  // namespace

std::vector<double> compute_or_load_zero_contributions(
    const std::vector<double>& zeros,
    std::size_t count,
    double euler_maclaurin_factor,
    int euler_maclaurin_terms,
    int batch_size,
    const std::filesystem::path& cache_path,
    bool use_cache,
    bool rebuild_cache
) {
    std::vector<double> values;
    if (use_cache
        && !rebuild_cache
        && load_zero_cache(
            cache_path, zeros, count,
            euler_maclaurin_factor,
            euler_maclaurin_terms,
            values
        )) {
        std::cerr << "Loaded zero cache: " << cache_path.string() << '\n';
        return values;
    }

    values = compute_zero_contributions(
        zeros, count, euler_maclaurin_factor,
        euler_maclaurin_terms, batch_size, false
    );
    if (use_cache) {
        save_zero_cache(
            cache_path, zeros, count,
            euler_maclaurin_factor,
            euler_maclaurin_terms,
            values
        );
        std::cerr << "Saved zero cache: " << cache_path.string() << '\n';
    }

    return values;
}

void assign_cumulative_moments(
    const std::vector<double>& contributions,
    std::vector<SamplePoint>& samples,
    bool assign_check_values
) {
    if (samples.empty()) {
        return;
    }
    if (contributions.size() < samples.back().zero_count) {
        throw std::runtime_error(
            "There are fewer zero contributions than the final sample needs."
        );
    }

    long double cumulative = 0.0L;
    std::size_t sample_index = 0U;
    for (std::size_t zero_index = 0U;
         zero_index < samples.back().zero_count;
         ++zero_index) {
        cumulative += static_cast<long double>(contributions[zero_index]);
        const std::size_t zero_count = zero_index + 1U;
        while (sample_index < samples.size()
               && samples[sample_index].zero_count == zero_count) {
            if (assign_check_values) {
                samples[sample_index].moment_d20_check = cumulative;
            } else {
                samples[sample_index].moment_d20 = cumulative;
            }
            ++sample_index;
        }
    }

    if (sample_index != samples.size()) {
        throw std::runtime_error(
            "Internal error while assigning cumulative zero-side moments."
        );
    }
}

LValueValidation validate_zero_contributions(
    const std::vector<double>& zeros,
    const std::vector<double>& primary_contributions,
    std::size_t count,
    int requested_count,
    double primary_factor,
    double check_factor,
    int euler_maclaurin_terms,
    int batch_size
) {
    LValueValidation validation;
    validation.primary_factor = primary_factor;
    validation.check_factor = check_factor;
    if (requested_count <= 0 || count == 0U) {
        return validation;
    }

    const std::size_t selected_count = std::min<std::size_t>(
        static_cast<std::size_t>(requested_count), count
    );
    std::vector<std::size_t> indices;
    indices.reserve(selected_count);
    if (selected_count == 1U) {
        indices.push_back(count - 1U);
    } else {
        for (std::size_t position = 0U;
             position < selected_count;
             ++position) {
            const std::size_t index =
                position * (count - 1U) / (selected_count - 1U);
            if (indices.empty() || indices.back() != index) {
                indices.push_back(index);
            }
        }
    }

    std::vector<double> selected_zeros;
    selected_zeros.reserve(indices.size());
    for (const std::size_t index : indices) {
        selected_zeros.push_back(zeros[index]);
    }

    const std::vector<double> serial_primary = compute_zero_contributions(
        selected_zeros, selected_zeros.size(),
        primary_factor, euler_maclaurin_terms,
        batch_size, true
    );
    const std::vector<double> serial_check = compute_zero_contributions(
        selected_zeros, selected_zeros.size(),
        check_factor, euler_maclaurin_terms,
        batch_size, true
    );

    long double sum_of_relative_squares = 0.0L;
    long double sum_of_warp_serial_squares = 0.0L;
    long double sum_of_cutoff_squares = 0.0L;

    for (std::size_t position = 0U;
         position < indices.size();
         ++position) {
        const double parallel_primary = primary_contributions[indices[position]];
        const double serial_primary_value = serial_primary[position];
        const double serial_check_value = serial_check[position];

        const double absolute_difference = std::fabs(
            parallel_primary - serial_check_value
        );
        const double relative_difference = absolute_difference
            / std::max(1e-30, std::fabs(serial_check_value));
        const double warp_serial_difference = std::fabs(
            parallel_primary - serial_primary_value
        ) / std::max(1e-30, std::fabs(serial_primary_value));
        const double cutoff_difference = std::fabs(
            serial_primary_value - serial_check_value
        ) / std::max(1e-30, std::fabs(serial_check_value));

        validation.max_absolute_difference = std::max(
            validation.max_absolute_difference, absolute_difference
        );
        validation.max_relative_difference = std::max(
            validation.max_relative_difference, relative_difference
        );
        validation.max_warp_serial_relative_difference = std::max(
            validation.max_warp_serial_relative_difference,
            warp_serial_difference
        );
        validation.max_serial_cutoff_relative_difference = std::max(
            validation.max_serial_cutoff_relative_difference,
            cutoff_difference
        );

        sum_of_relative_squares +=
            static_cast<long double>(relative_difference)
            * relative_difference;
        sum_of_warp_serial_squares +=
            static_cast<long double>(warp_serial_difference)
            * warp_serial_difference;
        sum_of_cutoff_squares +=
            static_cast<long double>(cutoff_difference)
            * cutoff_difference;
    }

    validation.selected_zeros = static_cast<int>(indices.size());
    const long double denominator =
        static_cast<long double>(indices.size());
    validation.rms_relative_difference = std::sqrt(
        static_cast<double>(sum_of_relative_squares / denominator)
    );
    validation.rms_warp_serial_relative_difference = std::sqrt(
        static_cast<double>(sum_of_warp_serial_squares / denominator)
    );
    validation.rms_serial_cutoff_relative_difference = std::sqrt(
        static_cast<double>(sum_of_cutoff_squares / denominator)
    );

    return validation;
}

FullMomentValidation summarize_full_moment_check(
    const std::vector<SamplePoint>& samples,
    bool enabled
) {
    FullMomentValidation validation;
    validation.enabled = enabled;
    if (!enabled) {
        return validation;
    }

    long double sum_of_squares = 0.0L;
    for (const SamplePoint& sample : samples) {
        if (!std::isfinite(
            static_cast<double>(sample.moment_d20_check)
        )) {
            continue;
        }

        const long double logarithm = std::log(
            static_cast<long double>(sample.height)
        );
        const long double scale =
            static_cast<long double>(sample.height)
            * logarithm * logarithm;
        const long double difference =
            sample.moment_d20_check - sample.moment_d20;
        const long double normalized = difference / scale;

        const double absolute_difference = std::fabs(
            static_cast<double>(difference)
        );
        const double absolute_normalized = std::fabs(
            static_cast<double>(normalized)
        );
        validation.max_absolute_moment_difference = std::max(
            validation.max_absolute_moment_difference,
            absolute_difference
        );
        if (absolute_normalized
            > validation.max_difference_over_t_log_squared) {
            validation.max_difference_over_t_log_squared =
                absolute_normalized;
            validation.height_of_maximum = sample.height;
        }

        sum_of_squares += normalized * normalized;
        ++validation.sample_count;
    }

    if (validation.sample_count > 0U) {
        validation.rms_difference_over_t_log_squared = std::sqrt(
            static_cast<double>(
                sum_of_squares
                / static_cast<long double>(validation.sample_count)
            )
        );
    }

    return validation;
}

}  // namespace epstein
