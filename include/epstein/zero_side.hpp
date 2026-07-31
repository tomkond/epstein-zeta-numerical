/**
 * @file zero_side.hpp
 * @brief CUDA evaluation of the discrete moment on the zeta-zero side.
 */
#pragma once

#include "epstein/model.hpp"

#include <cstddef>
#include <filesystem>
#include <vector>

namespace epstein {

/**
 * Compute or load the individual values
 * |L(1/2+i gamma,chi_{-4})L(1/2+i gamma,chi_5)|^2.
 */
std::vector<double> compute_or_load_zero_contributions(
    const std::vector<double>& zeros,
    std::size_t count,
    double euler_maclaurin_factor,
    int euler_maclaurin_terms,
    int batch_size,
    const std::filesystem::path& cache_path,
    bool use_cache,
    bool rebuild_cache
);

/**
 * Assign cumulative zero-side moments to the selected midpoint samples.
 */
void assign_cumulative_moments(
    const std::vector<double>& contributions,
    std::vector<SamplePoint>& samples,
    bool assign_check_values
);

/**
 * Validate selected zero contributions against a serial evaluator and a longer
 * Euler--Maclaurin cutoff.
 */
LValueValidation validate_zero_contributions(
    const std::vector<double>& zeros,
    const std::vector<double>& primary_contributions,
    std::size_t count,
    int requested_count,
    double primary_factor,
    double check_factor,
    int euler_maclaurin_terms,
    int batch_size
);

/**
 * Summarize the cumulative difference between primary and full-check moments.
 */
FullMomentValidation summarize_full_moment_check(
    const std::vector<SamplePoint>& samples,
    bool enabled
);

}  // namespace epstein
