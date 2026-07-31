/**
 * @file arithmetic_engine.hpp
 * @brief Segmented CUDA computation of the two arithmetic sums.
 */
#pragma once

#include "epstein/model.hpp"

#include <cstddef>
#include <filesystem>
#include <vector>

namespace epstein {

/**
 * Build the prime table and select a segment size that fits the GPU.
 */
ArithmeticPlan make_arithmetic_plan(
    const std::vector<SamplePoint>& samples,
    const Options& options,
    std::size_t free_device_bytes,
    int multiprocessor_count
);

/**
 * Compute one unnormalised interval of the four arithmetic sums.
 *
 * This public entry point exists primarily for the independent small-N
 * backend validation and regression tests.
 */
RawArithmeticSums compute_raw_arithmetic_interval(
    const ArithmeticPlan& plan,
    const Options& options,
    u64 start,
    u64 end,
    bool include_d4
);

/** Fill s1_d20, s2_d20, s1_d4, and s2_d4 in every sample. */
void compute_arithmetic_terms(
    std::vector<SamplePoint>& samples,
    const ArithmeticPlan& plan,
    const Options& options,
    const std::filesystem::path& checkpoint_path
);

/** Return all primes not exceeding limit. */
std::vector<u32> primes_up_to(u64 limit);

/** Exact floor(sqrt(value)). */
u64 integer_square_root(u64 value);

}  // namespace epstein
