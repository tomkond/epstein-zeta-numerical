/**
 * @file arithmetic_engine.cu
 * @brief Segmented 64-bit CUDA backend for the arithmetic side of Theorem 1.
 *
 * At D=-20 and T=200000 the cutoff is about 2.03e10.  A global smallest-prime-
 * factor table through this cutoff would require tens of gigabytes.  Instead,
 * the present implementation factors one bounded-memory segment at a time.
 * The GPU first records all small prime divisors in the segment, then a second
 * kernel reconstructs each factorization, evaluates the exact local coefficient
 * formulas, and reduces the two oscillatory sums for D=-20 and D=-4.
 */
#include "epstein/arithmetic_engine.hpp"

#include "epstein/coefficient_formulas.cuh"
#include "epstein/complex_math.cuh"
#include "epstein/constants.hpp"
#include "epstein/cuda_check.hpp"
#include "epstein/device_buffer.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <utility>
#include <vector>

namespace epstein {
namespace {

/** Lower bits of a packed factor record store an index into the prime table. */
constexpr u32 kFactorIndexBits = 24U;
constexpr u32 kFactorIndexMask = (1U << kFactorIndexBits) - 1U;

/** One independent block of multiples processed by the factor-record kernel. */
struct FactorWorkItem {
    u64 first_multiple = 0ULL;
    u32 prime_index = 0U;
    u32 count = 0U;
};

/** Device reduction buffers, one array for each raw arithmetic sum. */
struct ReductionBuffers {
    DeviceBuffer<double> d20_first;
    DeviceBuffer<double> d20_second;
    DeviceBuffer<double> d4_first;
    DeviceBuffer<double> d4_second;
};

/** A reference to one requested arithmetic cutoff. */
struct CutoffReference {
    u64 cutoff = 0ULL;
    int discriminant = 0;  // absolute value: 20 or 4
    std::size_t sample_index = 0U;
};

/** Return the first multiple of modulus that is at least start. */
u64 first_multiple_at_least(u64 start, u64 modulus) {
    const u64 quotient = start / modulus;
    return (quotient + (start % modulus != 0ULL ? 1ULL : 0ULL))
         * modulus;
}

/**
 * Build the independent work items needed to mark all p-divisible integers in
 * [start,end].  Multiples below p^2 are intentionally omitted: after removing
 * their smaller prime factors, such a p appears as the final prime remainder.
 */
std::vector<FactorWorkItem> make_factor_work(
    u64 start,
    u64 end,
    const std::vector<u32>& primes,
    u32 multiples_per_work_item
) {
    std::vector<FactorWorkItem> work;
    if (end < start) {
        return work;
    }

    work.reserve(primes.size() + 1024U);
    for (std::size_t prime_index = 0U;
         prime_index < primes.size();
         ++prime_index) {
        const u64 prime = static_cast<u64>(primes[prime_index]);
        if (prime > end / prime) {
            break;
        }

        u64 first = first_multiple_at_least(start, prime);
        const u64 square = prime * prime;
        if (first < square) {
            first = square;
        }
        if (first > end) {
            continue;
        }

        u64 remaining = (end - first) / prime + 1ULL;
        while (remaining != 0ULL) {
            const u32 count = static_cast<u32>(std::min<u64>(
                remaining, static_cast<u64>(multiples_per_work_item)
            ));
            work.push_back({
                first,
                static_cast<u32>(prime_index),
                count
            });
            first += static_cast<u64>(count) * prime;
            remaining -= count;
        }
    }

    return work;
}

/**
 * Record each small prime power dividing each integer in the active segment.
 *
 * Every work item is handled by one CUDA block.  Each factor record packs the
 * exponent in the high bits and the prime-table index in the low 24 bits.
 */
__global__ void build_factor_records_kernel(
    u64 segment_start,
    const FactorWorkItem* work_items,
    std::size_t work_count,
    const u32* primes,
    u32* factor_counts,
    u32* factor_records,
    int factor_slots,
    unsigned long long* overflow_count
) {
    const std::size_t work_index = static_cast<std::size_t>(blockIdx.x);
    if (work_index >= work_count) {
        return;
    }

    const FactorWorkItem work = work_items[work_index];
    const u64 prime = static_cast<u64>(primes[work.prime_index]);

    for (u32 position = threadIdx.x;
         position < work.count;
         position += blockDim.x) {
        const u64 integer = work.first_multiple
                          + static_cast<u64>(position) * prime;
        const std::size_t local_index = static_cast<std::size_t>(
            integer - segment_start
        );

        u64 remaining = integer;
        int exponent = 0;
        do {
            remaining /= prime;
            ++exponent;
        } while (remaining % prime == 0ULL);

        const u32 slot = atomicAdd(factor_counts + local_index, 1U);
        if (slot < static_cast<u32>(factor_slots)) {
            factor_records[
                local_index * static_cast<std::size_t>(factor_slots) + slot
            ] = (static_cast<u32>(exponent) << kFactorIndexBits)
              | work.prime_index;
        } else {
            atomicAdd(overflow_count, 1ULL);
        }
    }
}

/**
 * Evaluate coefficient formulas and the four oscillatory summands.
 *
 * The first two sums correspond to D=-20.  The D=-4 sums are evaluated only
 * while the global prefix has not passed the largest D=-4 cutoff.
 */
__global__ void arithmetic_segment_kernel(
    u64 segment_start,
    u64 segment_length,
    const u32* factor_counts,
    const u32* factor_records,
    int factor_slots,
    const u32* primes,
    std::size_t prime_count,
    bool compute_d4,
    double* block_d20_first,
    double* block_d20_second,
    double* block_d4_first,
    double* block_d4_second,
    unsigned long long* bad_factorization_count
) {
    extern __shared__ double shared[];
    double* shared_d20_first = shared;
    double* shared_d20_second = shared_d20_first + blockDim.x;
    double* shared_d4_first = shared_d20_second + blockDim.x;
    double* shared_d4_second = shared_d4_first + blockDim.x;

    const unsigned int thread = threadIdx.x;
    const u64 global_thread =
        static_cast<u64>(blockIdx.x) * blockDim.x + thread;
    const u64 stride = static_cast<u64>(gridDim.x) * blockDim.x;

    CompensatedRealSum d20_first;
    CompensatedRealSum d20_second;
    CompensatedRealSum d4_first;
    CompensatedRealSum d4_second;
    unsigned long long local_bad_count = 0ULL;

    for (u64 offset = global_thread;
         offset < segment_length;
         offset += stride) {
        const std::size_t local_index = static_cast<std::size_t>(offset);
        const u64 integer = segment_start + offset;
        u64 remaining = integer;
        CoefficientAccumulators accumulators;

        const u32 count = factor_counts[local_index];
        if (count > static_cast<u32>(factor_slots)) {
            ++local_bad_count;
            continue;
        }

        // Atomic insertion into the segment table does not prescribe an
        // order.  Sorting the at-most-fifteen local records by prime index
        // makes the floating-point evaluation reproducible across launches.
        u32 local_records[15];
        for (u32 slot = 0U; slot < count; ++slot) {
            local_records[slot] = factor_records[
                local_index * static_cast<std::size_t>(factor_slots) + slot
            ];
        }
        for (u32 slot = 1U; slot < count; ++slot) {
            const u32 value = local_records[slot];
            const u32 value_index = value & kFactorIndexMask;
            u32 position = slot;
            while (position > 0U
                   && (local_records[position - 1U] & kFactorIndexMask)
                      > value_index) {
                local_records[position] = local_records[position - 1U];
                --position;
            }
            local_records[position] = value;
        }

        bool factorization_is_valid = true;
        for (u32 slot = 0U; slot < count; ++slot) {
            const u32 packed = local_records[slot];
            const u32 prime_index = packed & kFactorIndexMask;
            const int exponent = static_cast<int>(
                packed >> kFactorIndexBits
            );

            if (prime_index >= prime_count || exponent <= 0) {
                factorization_is_valid = false;
                break;
            }

            const u64 prime = static_cast<u64>(primes[prime_index]);
            for (int copy = 0; copy < exponent; ++copy) {
                if (remaining % prime != 0ULL) {
                    factorization_is_valid = false;
                    break;
                }
                remaining /= prime;
            }
            if (!factorization_is_valid) {
                break;
            }

            process_prime_power(
                accumulators, prime, exponent, compute_d4
            );
        }

        if (!factorization_is_valid) {
            ++local_bad_count;
            continue;
        }

        // After all primes p<=sqrt(integer) are removed, the remainder is 1
        // or a single prime to the first power.
        if (remaining > 1ULL) {
            process_prime_power(accumulators, remaining, 1, compute_d4);
        }

        const CoefficientsAtN coefficients = finish_coefficients(
            accumulators, compute_d4
        );
        const double n = static_cast<double>(integer);
        const double square_root = sqrt(n);
        const double inverse_fourth_root = 1.0 / sqrt(square_root);

        const double phase_d20 =
            kPi / 4.0 - (4.0 * kPi / sqrt(20.0)) * square_root;
        const double oscillation_d20 = cos(phase_d20);
        d20_first.add(
            coefficients.lambda_d20
            * inverse_fourth_root
            * oscillation_d20
        );
        d20_second.add(
            coefficients.r2_d20
            * inverse_fourth_root
            * (0.5 * log(n / 20.0))
            * oscillation_d20
        );

        if (compute_d4) {
            const double phase_d4 =
                kPi / 4.0 - (4.0 * kPi / sqrt(4.0)) * square_root;
            const double oscillation_d4 = cos(phase_d4);
            d4_first.add(
                coefficients.lambda_d4
                * inverse_fourth_root
                * oscillation_d4
            );
            d4_second.add(
                coefficients.r2_d4
                * inverse_fourth_root
                * (0.5 * log(n / 4.0))
                * oscillation_d4
            );
        }
    }

    if (local_bad_count != 0ULL) {
        atomicAdd(bad_factorization_count, local_bad_count);
    }

    shared_d20_first[thread] = d20_first.sum;
    shared_d20_second[thread] = d20_second.sum;
    shared_d4_first[thread] = d4_first.sum;
    shared_d4_second[thread] = d4_second.sum;
    __syncthreads();

    for (unsigned int offset = blockDim.x / 2U;
         offset > 0U;
         offset >>= 1U) {
        if (thread < offset) {
            shared_d20_first[thread] += shared_d20_first[thread + offset];
            shared_d20_second[thread] += shared_d20_second[thread + offset];
            shared_d4_first[thread] += shared_d4_first[thread + offset];
            shared_d4_second[thread] += shared_d4_second[thread + offset];
        }
        __syncthreads();
    }

    if (thread == 0U) {
        block_d20_first[blockIdx.x] = shared_d20_first[0];
        block_d20_second[blockIdx.x] = shared_d20_second[0];
        block_d4_first[blockIdx.x] = shared_d4_first[0];
        block_d4_second[blockIdx.x] = shared_d4_second[0];
    }
}

/**
 * Own all persistent device buffers used by the segmented arithmetic pass.
 */
class SegmentedArithmeticReducer {
public:
    SegmentedArithmeticReducer(
        const std::vector<u32>& primes,
        u64 segment_capacity,
        int factor_slots,
        u32 multiples_per_work_item,
        int factor_threads,
        int maximum_sum_blocks,
        int sum_threads
    )
        : host_primes_(primes),
          segment_capacity_(segment_capacity),
          factor_slots_(factor_slots),
          multiples_per_work_item_(multiples_per_work_item),
          factor_threads_(factor_threads),
          maximum_sum_blocks_(maximum_sum_blocks),
          sum_threads_(sum_threads),
          device_primes_(primes.size()),
          factor_counts_(static_cast<std::size_t>(segment_capacity)),
          factor_records_(
              static_cast<std::size_t>(segment_capacity)
              * static_cast<std::size_t>(factor_slots)
          ),
          overflow_count_(1U),
          bad_factorization_count_(1U) {
        if (!host_primes_.empty()) {
            EPSTEIN_CUDA_CHECK(cudaMemcpy(
                device_primes_.data(), host_primes_.data(),
                host_primes_.size() * sizeof(u32),
                cudaMemcpyHostToDevice
            ));
        }

        reduction_buffers_.d20_first.allocate(
            static_cast<std::size_t>(maximum_sum_blocks_)
        );
        reduction_buffers_.d20_second.allocate(
            static_cast<std::size_t>(maximum_sum_blocks_)
        );
        reduction_buffers_.d4_first.allocate(
            static_cast<std::size_t>(maximum_sum_blocks_)
        );
        reduction_buffers_.d4_second.allocate(
            static_cast<std::size_t>(maximum_sum_blocks_)
        );

        host_d20_first_.resize(static_cast<std::size_t>(maximum_sum_blocks_));
        host_d20_second_.resize(static_cast<std::size_t>(maximum_sum_blocks_));
        host_d4_first_.resize(static_cast<std::size_t>(maximum_sum_blocks_));
        host_d4_second_.resize(static_cast<std::size_t>(maximum_sum_blocks_));
    }

    /** Compute all four raw sums over the inclusive interval [start,end]. */
    RawArithmeticSums interval(u64 start, u64 end, bool compute_d4) {
        if (end < start) {
            return {};
        }

        const u64 length = end - start + 1ULL;
        if (length > segment_capacity_) {
            throw std::runtime_error(
                "Internal error: arithmetic interval exceeds segment capacity."
            );
        }

        const std::vector<FactorWorkItem> work = make_factor_work(
            start, end, host_primes_, multiples_per_work_item_
        );
        ensure_work_capacity(work.size());

        const std::size_t count_bytes =
            static_cast<std::size_t>(length) * sizeof(u32);
        EPSTEIN_CUDA_CHECK(cudaMemset(
            factor_counts_.data(), 0, count_bytes
        ));
        EPSTEIN_CUDA_CHECK(cudaMemset(
            overflow_count_.data(), 0, sizeof(unsigned long long)
        ));
        EPSTEIN_CUDA_CHECK(cudaMemset(
            bad_factorization_count_.data(), 0,
            sizeof(unsigned long long)
        ));

        if (!work.empty()) {
            EPSTEIN_CUDA_CHECK(cudaMemcpy(
                work_items_.data(), work.data(),
                work.size() * sizeof(FactorWorkItem),
                cudaMemcpyHostToDevice
            ));
            build_factor_records_kernel<<<
                static_cast<unsigned int>(work.size()), factor_threads_
            >>>(
                start,
                work_items_.data(),
                work.size(),
                device_primes_.data(),
                factor_counts_.data(),
                factor_records_.data(),
                factor_slots_,
                overflow_count_.data()
            );
            EPSTEIN_CUDA_CHECK(cudaGetLastError());
        }

        int blocks = static_cast<int>(
            (length + static_cast<u64>(sum_threads_) - 1ULL)
            / static_cast<u64>(sum_threads_)
        );
        blocks = std::max(1, std::min(maximum_sum_blocks_, blocks));
        const std::size_t shared_bytes =
            4ULL * static_cast<std::size_t>(sum_threads_) * sizeof(double);

        arithmetic_segment_kernel<<<blocks, sum_threads_, shared_bytes>>>(
            start,
            length,
            factor_counts_.data(),
            factor_records_.data(),
            factor_slots_,
            device_primes_.data(),
            host_primes_.size(),
            compute_d4,
            reduction_buffers_.d20_first.data(),
            reduction_buffers_.d20_second.data(),
            reduction_buffers_.d4_first.data(),
            reduction_buffers_.d4_second.data(),
            bad_factorization_count_.data()
        );
        EPSTEIN_CUDA_CHECK(cudaGetLastError());
        EPSTEIN_CUDA_CHECK(cudaDeviceSynchronize());

        unsigned long long overflow = 0ULL;
        unsigned long long bad = 0ULL;
        EPSTEIN_CUDA_CHECK(cudaMemcpy(
            &overflow, overflow_count_.data(), sizeof(overflow),
            cudaMemcpyDeviceToHost
        ));
        EPSTEIN_CUDA_CHECK(cudaMemcpy(
            &bad, bad_factorization_count_.data(), sizeof(bad),
            cudaMemcpyDeviceToHost
        ));
        if (overflow != 0ULL) {
            std::ostringstream message;
            message << "Factor-record overflow for " << overflow
                    << " integers. Increase --factor-slots.";
            throw std::runtime_error(message.str());
        }
        if (bad != 0ULL) {
            std::ostringstream message;
            message << "Segmented factorization consistency check failed for "
                    << bad << " integers.";
            throw std::runtime_error(message.str());
        }

        const std::size_t reduction_bytes =
            static_cast<std::size_t>(blocks) * sizeof(double);
        EPSTEIN_CUDA_CHECK(cudaMemcpy(
            host_d20_first_.data(),
            reduction_buffers_.d20_first.data(),
            reduction_bytes, cudaMemcpyDeviceToHost
        ));
        EPSTEIN_CUDA_CHECK(cudaMemcpy(
            host_d20_second_.data(),
            reduction_buffers_.d20_second.data(),
            reduction_bytes, cudaMemcpyDeviceToHost
        ));
        EPSTEIN_CUDA_CHECK(cudaMemcpy(
            host_d4_first_.data(),
            reduction_buffers_.d4_first.data(),
            reduction_bytes, cudaMemcpyDeviceToHost
        ));
        EPSTEIN_CUDA_CHECK(cudaMemcpy(
            host_d4_second_.data(),
            reduction_buffers_.d4_second.data(),
            reduction_bytes, cudaMemcpyDeviceToHost
        ));

        RawArithmeticSums result;
        for (int block = 0; block < blocks; ++block) {
            const std::size_t index = static_cast<std::size_t>(block);
            result.d20_first += host_d20_first_[index];
            result.d20_second += host_d20_second_[index];
            result.d4_first += host_d4_first_[index];
            result.d4_second += host_d4_second_[index];
        }
        last_work_item_count_ = work.size();
        return result;
    }

    [[nodiscard]] std::size_t last_work_item_count() const {
        return last_work_item_count_;
    }

private:
    void ensure_work_capacity(std::size_t required) {
        if (required <= work_items_.size()) {
            return;
        }
        std::size_t capacity = std::max<std::size_t>(
            1024U, work_items_.size()
        );
        while (capacity < required) {
            capacity *= 2U;
        }
        work_items_.allocate(capacity);
    }

    std::vector<u32> host_primes_;
    u64 segment_capacity_;
    int factor_slots_;
    u32 multiples_per_work_item_;
    int factor_threads_;
    int maximum_sum_blocks_;
    int sum_threads_;

    DeviceBuffer<u32> device_primes_;
    DeviceBuffer<u32> factor_counts_;
    DeviceBuffer<u32> factor_records_;
    DeviceBuffer<FactorWorkItem> work_items_;
    DeviceBuffer<unsigned long long> overflow_count_;
    DeviceBuffer<unsigned long long> bad_factorization_count_;
    ReductionBuffers reduction_buffers_;

    std::vector<double> host_d20_first_;
    std::vector<double> host_d20_second_;
    std::vector<double> host_d4_first_;
    std::vector<double> host_d4_second_;
    std::size_t last_work_item_count_ = 0U;
};

/** Compute the maximum number of distinct prime factors possible below max_n. */
int automatic_factor_slots(u64 max_n, const std::vector<u32>& primes) {
    u64 product = 1ULL;
    int count = 0;
    for (const u32 prime_value : primes) {
        const u64 prime = static_cast<u64>(prime_value);
        if (product > max_n / prime) {
            break;
        }
        product *= prime;
        ++count;
        if (count >= 15) {
            break;
        }
    }
    return std::max(1, count);
}

/** Estimate persistent device memory for one arithmetic segment. */
std::size_t estimated_segment_bytes(
    u64 segment_size,
    int factor_slots,
    std::size_t prime_count,
    int reduction_blocks
) {
    const long double bytes =
        static_cast<long double>(segment_size)
        * sizeof(u32)
        * static_cast<long double>(1 + factor_slots)
        + static_cast<long double>(prime_count) * sizeof(u32)
        + 4.0L * static_cast<long double>(reduction_blocks) * sizeof(double)
        + 64.0L * 1024.0L * 1024.0L;
    return static_cast<std::size_t>(bytes);
}

/** Hash the set of requested cutoffs for checkpoint compatibility. */
u64 hash_bytes(u64 hash, const void* data, std::size_t size) {
    const auto* bytes = static_cast<const unsigned char*>(data);
    for (std::size_t index = 0U; index < size; ++index) {
        hash ^= static_cast<u64>(bytes[index]);
        hash *= 1099511628211ULL;
    }
    return hash;
}

/** Hash every requested cutoff so checkpoints cannot cross sampling grids. */
u64 arithmetic_signature(const std::vector<SamplePoint>& samples) {
    u64 hash = 1469598103934665603ULL;
    const u64 version = static_cast<u64>(kCacheVersion);
    const u64 count = static_cast<u64>(samples.size());
    hash = hash_bytes(hash, &version, sizeof(version));
    hash = hash_bytes(hash, &count, sizeof(count));
    for (const SamplePoint& sample : samples) {
        const u64 zero_count = static_cast<u64>(sample.zero_count);
        hash = hash_bytes(hash, &zero_count, sizeof(zero_count));
        hash = hash_bytes(hash, &sample.cutoff_d20,
                          sizeof(sample.cutoff_d20));
        hash = hash_bytes(hash, &sample.cutoff_d4,
                          sizeof(sample.cutoff_d4));
    }
    return hash;
}

/** Load a compatible arithmetic checkpoint and its assigned sample values. */
bool load_checkpoint(
    const std::filesystem::path& path,
    u64 expected_signature,
    std::vector<SamplePoint>& samples,
    ArithmeticCheckpointState& state
) {
    std::ifstream input(path);
    if (!input) {
        return false;
    }

    std::string magic;
    u64 signature = 0ULL;
    std::size_t sample_count = 0U;
    input >> magic >> signature
          >> state.current_cutoff
          >> state.next_reference
          >> state.prefix.d20_first
          >> state.prefix.d20_second
          >> state.prefix.d4_first
          >> state.prefix.d4_second
          >> sample_count;

    if (!input
        || magic != "EPSTEIN_ARITH_V4"
        || signature != expected_signature
        || sample_count != samples.size()) {
        return false;
    }

    for (std::size_t index = 0U; index < samples.size(); ++index) {
        std::size_t stored_index = 0U;
        input >> stored_index
              >> samples[index].s1_d20
              >> samples[index].s2_d20
              >> samples[index].s1_d4
              >> samples[index].s2_d4;
        if (!input || stored_index != index) {
            return false;
        }
    }

    return true;
}

/** Replace a target while retaining the previous completed generation. */
void replace_file_atomically(
    const std::filesystem::path& temporary,
    const std::filesystem::path& target
) {
    const std::filesystem::path backup = target.string() + ".bak";
    std::error_code error;
    if (std::filesystem::exists(target)) {
        std::filesystem::remove(backup, error);
        error.clear();
        std::filesystem::rename(target, backup, error);
        if (error) {
            throw std::runtime_error(
                "Could not preserve the previous checkpoint "
                + target.string() + ": " + error.message()
            );
        }
    }

    std::filesystem::rename(temporary, target, error);
    if (error) {
        // Make the last completed generation usable at the primary path too.
        std::error_code restore_error;
        if (!std::filesystem::exists(target)
            && std::filesystem::exists(backup)) {
            std::filesystem::rename(backup, target, restore_error);
        }
        throw std::runtime_error(
            "Could not replace " + target.string() + ": " + error.message()
        );
    }
}

/** Write the arithmetic state through a temporary file and atomic rename. */
void save_checkpoint(
    const std::filesystem::path& path,
    u64 signature,
    const std::vector<SamplePoint>& samples,
    const ArithmeticCheckpointState& state
) {
    if (!path.parent_path().empty()) {
        std::filesystem::create_directories(path.parent_path());
    }
    const std::filesystem::path temporary = path.string() + ".tmp";
    std::ofstream output(temporary, std::ios::trunc);
    if (!output) {
        throw std::runtime_error(
            "Could not write arithmetic checkpoint: " + temporary.string()
        );
    }

    output << std::setprecision(
        std::numeric_limits<long double>::max_digits10
    );
    output << "EPSTEIN_ARITH_V4\n"
           << signature << '\n'
           << state.current_cutoff << ' '
           << state.next_reference << '\n'
           << state.prefix.d20_first << ' '
           << state.prefix.d20_second << ' '
           << state.prefix.d4_first << ' '
           << state.prefix.d4_second << '\n'
           << samples.size() << '\n';

    for (std::size_t index = 0U; index < samples.size(); ++index) {
        output << index << ' '
               << samples[index].s1_d20 << ' '
               << samples[index].s2_d20 << ' '
               << samples[index].s1_d4 << ' '
               << samples[index].s2_d4 << '\n';
    }

    output.close();
    if (!output) {
        throw std::runtime_error(
            "Failed while writing arithmetic checkpoint: "
            + temporary.string()
        );
    }
    replace_file_atomically(temporary, path);
}

}  // namespace

u64 integer_square_root(u64 value) {
    if (value == 0ULL) {
        return 0ULL;
    }

    u64 root = static_cast<u64>(
        std::sqrt(static_cast<long double>(value))
    );
    while (root + 1ULL > root
           && root + 1ULL <= value / (root + 1ULL)) {
        ++root;
    }
    while (root > value / root) {
        --root;
    }
    return root;
}

std::vector<u32> primes_up_to(u64 limit) {
    if (limit > static_cast<u64>(std::numeric_limits<u32>::max())) {
        throw std::runtime_error(
            "The prime-sieve limit exceeds the 32-bit prime table."
        );
    }

    const std::size_t size = static_cast<std::size_t>(limit) + 1U;
    std::vector<unsigned char> composite(size, 0U);
    std::vector<u32> primes;
    for (std::size_t integer = 2U; integer < size; ++integer) {
        if (composite[integer] != 0U) {
            continue;
        }
        primes.push_back(static_cast<u32>(integer));
        if (integer <= limit / integer) {
            for (std::size_t multiple = integer * integer;
                 multiple < size;
                 multiple += integer) {
                composite[multiple] = 1U;
            }
        }
    }
    return primes;
}

ArithmeticPlan make_arithmetic_plan(
    const std::vector<SamplePoint>& samples,
    const Options& options,
    std::size_t free_device_bytes,
    int multiprocessor_count
) {
    if (samples.empty()) {
        throw std::runtime_error(
            "Cannot build an arithmetic plan without samples."
        );
    }

    ArithmeticPlan plan;
    const u64 maximum_cutoff = samples.back().cutoff_d20;
    plan.prime_limit = integer_square_root(maximum_cutoff);
    plan.primes = primes_up_to(plan.prime_limit);
    if (plan.primes.size()
        > static_cast<std::size_t>(kFactorIndexMask) + 1U) {
        throw std::runtime_error(
            "The prime table is too large for the packed factor format."
        );
    }

    const int required_slots = automatic_factor_slots(
        maximum_cutoff, plan.primes
    );
    plan.factor_slots = options.factor_slots == 0
        ? required_slots
        : options.factor_slots;
    if (plan.factor_slots < required_slots) {
        std::ostringstream message;
        message << "--factor-slots=" << plan.factor_slots
                << " is too small; at least " << required_slots
                << " slots are required for this cutoff.";
        throw std::runtime_error(message.str());
    }

    plan.maximum_sum_blocks = std::max(
        1,
        multiprocessor_count * options.blocks_per_multiprocessor
    );

    // Reserve a conservative fraction of currently free memory.  The fixed
    // allowance covers work-item growth and CUDA runtime allocations.
    const long double usable =
        0.72L * static_cast<long double>(free_device_bytes);
    const long double fixed =
        64.0L * 1024.0L * 1024.0L
        + static_cast<long double>(plan.primes.size()) * sizeof(u32)
        + 4.0L * plan.maximum_sum_blocks * sizeof(double);
    const long double bytes_per_integer =
        sizeof(u32) * static_cast<long double>(1 + plan.factor_slots);

    if (usable <= fixed + bytes_per_integer * 10000.0L) {
        throw std::runtime_error(
            "Insufficient free GPU memory for a segmented arithmetic pass."
        );
    }

    const u64 memory_limited_segment = static_cast<u64>(
        std::floor((usable - fixed) / bytes_per_integer)
    );
    plan.segment_size = std::max<u64>(
        10000ULL,
        std::min(options.arithmetic_segment_size,
                 memory_limited_segment)
    );
    plan.estimated_device_bytes = estimated_segment_bytes(
        plan.segment_size,
        plan.factor_slots,
        plan.primes.size(),
        plan.maximum_sum_blocks
    );

    return plan;
}

RawArithmeticSums compute_raw_arithmetic_interval(
    const ArithmeticPlan& plan,
    const Options& options,
    u64 start,
    u64 end,
    bool include_d4
) {
    if (end < start) {
        return {};
    }
    if (end - start + 1ULL > plan.segment_size) {
        throw std::runtime_error(
            "Validation interval exceeds the configured segment size."
        );
    }

    SegmentedArithmeticReducer reducer(
        plan.primes,
        plan.segment_size,
        plan.factor_slots,
        options.factor_multiples_per_work_item,
        options.factor_threads,
        plan.maximum_sum_blocks,
        options.sum_threads
    );
    return reducer.interval(start, end, include_d4);
}

void compute_arithmetic_terms(
    std::vector<SamplePoint>& samples,
    const ArithmeticPlan& plan,
    const Options& options,
    const std::filesystem::path& checkpoint_path
) {
    if (samples.empty()) {
        return;
    }

    std::vector<CutoffReference> references;
    references.reserve(2U * samples.size());
    u64 maximum_d4_cutoff = 0ULL;
    for (std::size_t index = 0U; index < samples.size(); ++index) {
        references.push_back({samples[index].cutoff_d20, 20, index});
        references.push_back({samples[index].cutoff_d4, 4, index});
        maximum_d4_cutoff = std::max(
            maximum_d4_cutoff, samples[index].cutoff_d4
        );
    }
    std::sort(
        references.begin(), references.end(),
        [](const CutoffReference& left, const CutoffReference& right) {
            if (left.cutoff != right.cutoff) {
                return left.cutoff < right.cutoff;
            }
            if (left.discriminant != right.discriminant) {
                return left.discriminant < right.discriminant;
            }
            return left.sample_index < right.sample_index;
        }
    );

    const u64 signature = arithmetic_signature(samples);
    ArithmeticCheckpointState state;

    if (options.use_checkpoint && options.restart_arithmetic) {
        std::error_code error;
        std::filesystem::remove(checkpoint_path, error);
    }

    bool resumed = false;
    if (options.use_checkpoint && !options.restart_arithmetic) {
        resumed = load_checkpoint(
            checkpoint_path, signature, samples, state
        );
        if (!resumed) {
            const std::filesystem::path backup =
                checkpoint_path.string() + ".bak";
            resumed = load_checkpoint(backup, signature, samples, state);
            if (resumed) {
                std::cerr << "Primary arithmetic checkpoint is unavailable; "
                          << "using its backup.\n";
            }
        }
    }

    if (resumed) {
        std::cerr << "Resuming arithmetic at cutoff "
                  << state.current_cutoff << ".\n";
    } else {
        state = {};
    }

    if (state.next_reference > references.size()) {
        throw std::runtime_error(
            "The arithmetic checkpoint contains an invalid reference index."
        );
    }
    if (state.next_reference == references.size()) {
        std::cerr << "Arithmetic checkpoint is already complete.\n";
        return;
    }

    SegmentedArithmeticReducer reducer(
        plan.primes,
        plan.segment_size,
        plan.factor_slots,
        options.factor_multiples_per_work_item,
        options.factor_threads,
        plan.maximum_sum_blocks,
        options.sum_threads
    );

    // Theorem 1 has the common denominator sqrt(2 sqrt(|D|)).
    const long double denominator_d20 = std::sqrt(
        2.0L * std::sqrt(20.0L)
    );
    const long double denominator_d4 = std::sqrt(
        2.0L * std::sqrt(4.0L)
    );
    const long double first_coefficient_d20 = -2.0L / denominator_d20;
    const long double second_coefficient_d20 = 1.0L / denominator_d20;
    const long double first_coefficient_d4 = -2.0L / denominator_d4;
    const long double second_coefficient_d4 = 1.0L / denominator_d4;

    const u64 final_cutoff = references.back().cutoff;
    const u64 initial_cutoff = state.current_cutoff;
    const auto start_time = std::chrono::steady_clock::now();

    std::size_t reference_index = state.next_reference;
    while (reference_index < references.size()) {
        const u64 target = references[reference_index].cutoff;
        if (state.current_cutoff > target) {
            throw std::runtime_error(
                "The checkpoint lies beyond the next requested cutoff."
            );
        }

        while (state.current_cutoff < target) {
            const u64 length = std::min(
                plan.segment_size, target - state.current_cutoff
            );
            const u64 start = state.current_cutoff + 1ULL;
            const u64 end = state.current_cutoff + length;
            const bool compute_d4 =
                state.current_cutoff < maximum_d4_cutoff;

            state.prefix += reducer.interval(start, end, compute_d4);
            state.current_cutoff = end;
            state.next_reference = reference_index;

            if (options.use_checkpoint) {
                save_checkpoint(
                    checkpoint_path, signature, samples, state
                );
            }

            const double elapsed = std::chrono::duration<double>(
                std::chrono::steady_clock::now() - start_time
            ).count();
            const double processed = static_cast<double>(
                state.current_cutoff - initial_cutoff
            );
            const double rate = elapsed > 0.0 ? processed / elapsed : 0.0;
            const double remaining_seconds = rate > 0.0
                ? static_cast<double>(final_cutoff - state.current_cutoff)
                    / rate
                : 0.0;
            const double percentage = 100.0
                * static_cast<double>(state.current_cutoff)
                / static_cast<double>(final_cutoff);

            std::cerr << "Arithmetic cutoff: "
                      << state.current_cutoff << '/' << final_cutoff
                      << " (" << std::fixed << std::setprecision(2)
                      << percentage << "%, "
                      << std::setprecision(3) << rate / 1.0e6
                      << " M integers/s, ETA "
                      << std::setprecision(1) << remaining_seconds / 60.0
                      << " min, factor work items "
                      << reducer.last_work_item_count() << ")\r";
        }

        std::size_t next_reference = reference_index;
        while (next_reference < references.size()
               && references[next_reference].cutoff == target) {
            SamplePoint& sample =
                samples[references[next_reference].sample_index];
            if (references[next_reference].discriminant == 20) {
                sample.s1_d20 = first_coefficient_d20
                              * state.prefix.d20_first;
                sample.s2_d20 = second_coefficient_d20
                              * state.prefix.d20_second;
            } else {
                sample.s1_d4 = first_coefficient_d4
                             * state.prefix.d4_first;
                sample.s2_d4 = second_coefficient_d4
                             * state.prefix.d4_second;
            }
            ++next_reference;
        }

        reference_index = next_reference;
        state.next_reference = reference_index;
        if (options.use_checkpoint) {
            save_checkpoint(checkpoint_path, signature, samples, state);
        }
    }

    std::cerr << '\n';
}

}  // namespace epstein
