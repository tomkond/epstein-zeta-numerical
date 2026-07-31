/**
 * @file model.hpp
 * @brief Plain data structures shared by the numerical modules.
 */
#pragma once

#include "epstein/constants.hpp"

#include <cstddef>
#include <limits>
#include <string>
#include <vector>

namespace epstein {

/**
 * Command-line configuration for one numerical run.
 */
struct Options {
    std::string zeros_file;
    int zero_column = 1;
    double t_min = 100.0;
    double t_max = 20000.0;
    std::size_t sample_stride = 50U;
    std::string output_directory = "epstein_numerics";

    double euler_maclaurin_factor = 2.0;
    int euler_maclaurin_terms = 14;
    double validation_factor = 2.5;
    int validation_count = 32;
    int zero_batch_size = 512;
    bool use_zero_cache = true;
    bool rebuild_zero_cache = false;
    bool full_euler_maclaurin_check = false;

    int sum_threads = 128;
    int blocks_per_multiprocessor = 8;
    u64 arithmetic_segment_size = 5000000ULL;
    int factor_threads = 256;
    u32 factor_multiples_per_work_item = 8192U;
    int factor_slots = 0;
    int coefficient_check_limit = 2000;

    bool use_checkpoint = true;
    bool restart_arithmetic = false;
    std::string checkpoint_file;

    bool run_plots = false;
    std::string python_executable = "python";
    std::string plot_script = "scripts/plot_figures.py";
    std::string plot_font = "serif";
    double plot_x_scale = 1000.0;
    int plot_marker_count = 45;
};

/**
 * One midpoint sample T_N=(gamma_N+gamma_{N+1})/2.
 */
struct SamplePoint {
    std::size_t zero_count = 0U;
    double gamma_n = 0.0;
    double gamma_next = 0.0;
    double height = 0.0;
    u64 cutoff_d20 = 0ULL;
    u64 cutoff_d4 = 0ULL;

    long double moment_d20 = 0.0L;
    long double moment_d20_check = std::numeric_limits<long double>::quiet_NaN();
    long double s1_d20 = 0.0L;
    long double s2_d20 = 0.0L;
    long double s1_d4 = 0.0L;
    long double s2_d4 = 0.0L;
};

/**
 * Unnormalised arithmetic sums before the constants from Theorem 1 are applied.
 */
struct RawArithmeticSums {
    long double d20_first = 0.0L;
    long double d20_second = 0.0L;
    long double d4_first = 0.0L;
    long double d4_second = 0.0L;

    /// Add another segment's four arithmetic sums.
    RawArithmeticSums& operator+=(const RawArithmeticSums& other) {
        d20_first += other.d20_first;
        d20_second += other.d20_second;
        d4_first += other.d4_first;
        d4_second += other.d4_second;
        return *this;
    }
};

/**
 * Timing information written to run_info.txt.
 */
struct Timings {
    double zero_side_seconds = 0.0;
    double full_check_seconds = 0.0;
    double prime_sieve_seconds = 0.0;
    double arithmetic_seconds = 0.0;
    double total_seconds = 0.0;
};

/**
 * Direct validation of the local coefficient formulas.
 */
struct CoefficientValidation {
    int checked_through = 0;
    double max_r2_error_d4 = 0.0;
    double max_lambda_error_d4 = 0.0;
    double max_r2_error_d20 = 0.0;
    double max_lambda_error_d20 = 0.0;
};

/**
 * Validation of the segmented arithmetic backend against a direct host sum.
 */
struct SegmentedBackendValidation {
    int checked_through = 0;
    double absolute_d20_first_difference = 0.0;
    double absolute_d20_second_difference = 0.0;
    double absolute_d4_first_difference = 0.0;
    double absolute_d4_second_difference = 0.0;
    double maximum_scaled_difference = 0.0;
};

/**
 * Stability comparison for the Dirichlet L-value computation.
 */
struct LValueValidation {
    int selected_zeros = 0;
    double primary_factor = 0.0;
    double check_factor = 0.0;
    double max_absolute_difference = 0.0;
    double max_relative_difference = 0.0;
    double rms_relative_difference = 0.0;
    double max_warp_serial_relative_difference = 0.0;
    double rms_warp_serial_relative_difference = 0.0;
    double max_serial_cutoff_relative_difference = 0.0;
    double rms_serial_cutoff_relative_difference = 0.0;
};

/**
 * Cumulative stability comparison between primary and longer L-value cutoffs.
 */
struct FullMomentValidation {
    bool enabled = false;
    std::size_t sample_count = 0U;
    double max_absolute_moment_difference = 0.0;
    double max_difference_over_t_log_squared = 0.0;
    double rms_difference_over_t_log_squared = 0.0;
    double height_of_maximum = 0.0;
};

/**
 * Parameters chosen for the segmented arithmetic backend.
 */
struct ArithmeticPlan {
    std::vector<u32> primes;
    u64 prime_limit = 0ULL;
    u64 segment_size = 0ULL;
    int factor_slots = 0;
    int maximum_sum_blocks = 0;
    std::size_t estimated_device_bytes = 0U;
};

/**
 * Mutable state stored in an arithmetic checkpoint.
 */
struct ArithmeticCheckpointState {
    u64 current_cutoff = 0ULL;
    std::size_t next_reference = 0U;
    RawArithmeticSums prefix;
};

}  // namespace epstein
