/**
 * @file main.cu
 * @brief Orchestrates the zero side, arithmetic side, validation, and figures.
 */
#include "epstein/arithmetic_engine.hpp"
#include "epstein/cuda_check.hpp"
#include "epstein/options.hpp"
#include "epstein/output.hpp"
#include "epstein/validation.hpp"
#include "epstein/zero_io.hpp"
#include "epstein/zero_side.hpp"

#include <cuda_runtime.h>

#include <chrono>
#include <cstddef>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;

/** Seconds elapsed since a given steady-clock time point. */
double elapsed_seconds(Clock::time_point start) {
    return std::chrono::duration<double>(Clock::now() - start).count();
}

}  // namespace

int main(int argc, char** argv) {
    const Clock::time_point total_start = Clock::now();

    try {
        const epstein::Options options = epstein::parse_options(argc, argv);
        const std::filesystem::path output_directory(
            options.output_directory
        );
        std::filesystem::create_directories(output_directory);

        cudaDeviceProp device_properties{};
        EPSTEIN_CUDA_CHECK(cudaGetDeviceProperties(&device_properties, 0));
        std::size_t free_device_bytes = 0U;
        std::size_t total_device_bytes = 0U;
        EPSTEIN_CUDA_CHECK(cudaMemGetInfo(
            &free_device_bytes, &total_device_bytes
        ));
        const std::size_t free_device_bytes_at_start = free_device_bytes;

        std::cerr << "GPU: " << device_properties.name << '\n'
                  << "Reading zero ordinates...\n";
        const std::vector<double> zeros = epstein::read_zero_ordinates(
            options.zeros_file, options.zero_column
        );
        std::vector<epstein::SamplePoint> samples =
            epstein::make_midpoint_samples(
                zeros,
                options.t_min,
                options.t_max,
                options.sample_stride
            );
        const std::size_t zero_count = samples.back().zero_count;

        std::cerr << "Loaded ordinates: " << zeros.size() << '\n'
                  << "Zeros used in the moment: " << zero_count << '\n'
                  << "Midpoint samples: " << samples.size() << '\n'
                  << "Height range: " << samples.front().height
                  << " ... " << samples.back().height << '\n'
                  << "Largest D=-20 cutoff: "
                  << samples.back().cutoff_d20 << '\n';

        epstein::Timings timings;

        // -----------------------------------------------------------------
        // Zero side
        // -----------------------------------------------------------------
        const Clock::time_point zero_start = Clock::now();
        const std::vector<double> primary_contributions =
            epstein::compute_or_load_zero_contributions(
                zeros,
                zero_count,
                options.euler_maclaurin_factor,
                options.euler_maclaurin_terms,
                options.zero_batch_size,
                output_directory / "zero_primary_v4.bin",
                options.use_zero_cache,
                options.rebuild_zero_cache
            );
        timings.zero_side_seconds = elapsed_seconds(zero_start);
        epstein::assign_cumulative_moments(
            primary_contributions, samples, false
        );

        if (options.full_euler_maclaurin_check) {
            std::cerr
                << "Computing the complete longer-cutoff zero-side check...\n";
            const Clock::time_point check_start = Clock::now();
            const std::vector<double> check_contributions =
                epstein::compute_or_load_zero_contributions(
                    zeros,
                    zero_count,
                    options.validation_factor,
                    options.euler_maclaurin_terms,
                    options.zero_batch_size,
                    output_directory / "zero_full_check_v4.bin",
                    options.use_zero_cache,
                    options.rebuild_zero_cache
                );
            timings.full_check_seconds = elapsed_seconds(check_start);
            epstein::assign_cumulative_moments(
                check_contributions, samples, true
            );
        }

        std::cerr << "Validating selected L-values...\n";
        const epstein::LValueValidation l_value_validation =
            epstein::validate_zero_contributions(
                zeros,
                primary_contributions,
                zero_count,
                options.validation_count,
                options.euler_maclaurin_factor,
                options.validation_factor,
                options.euler_maclaurin_terms,
                options.zero_batch_size
            );

        // -----------------------------------------------------------------
        // Arithmetic side
        // -----------------------------------------------------------------
        std::cerr << "Validating the exact coefficient formulas...\n";
        const epstein::CoefficientValidation coefficient_validation =
            epstein::validate_coefficient_formulas(
                options.coefficient_check_limit
            );

        EPSTEIN_CUDA_CHECK(cudaMemGetInfo(
            &free_device_bytes, &total_device_bytes
        ));
        std::cerr << "Constructing the segmented arithmetic plan...\n";
        const Clock::time_point sieve_start = Clock::now();
        const epstein::ArithmeticPlan arithmetic_plan =
            epstein::make_arithmetic_plan(
                samples,
                options,
                free_device_bytes,
                device_properties.multiProcessorCount
            );
        timings.prime_sieve_seconds = elapsed_seconds(sieve_start);

        std::cerr << "Prime limit: " << arithmetic_plan.prime_limit << '\n'
                  << "Prime count: " << arithmetic_plan.primes.size() << '\n'
                  << "Factor slots: " << arithmetic_plan.factor_slots << '\n'
                  << "Segment size: " << arithmetic_plan.segment_size << '\n'
                  << "Estimated arithmetic device memory: "
                  << std::fixed << std::setprecision(1)
                  << static_cast<double>(
                         arithmetic_plan.estimated_device_bytes
                     ) / (1024.0 * 1024.0)
                  << " MiB\n";

        std::cerr << "Validating the segmented CUDA backend...\n";
        const epstein::SegmentedBackendValidation backend_validation =
            epstein::validate_segmented_backend(
                arithmetic_plan,
                options,
                options.coefficient_check_limit
            );

        const std::filesystem::path checkpoint_path =
            options.checkpoint_file.empty()
                ? output_directory / "arithmetic_checkpoint_v4.txt"
                : std::filesystem::path(options.checkpoint_file);

        const Clock::time_point arithmetic_start = Clock::now();
        epstein::compute_arithmetic_terms(
            samples,
            arithmetic_plan,
            options,
            checkpoint_path
        );
        timings.arithmetic_seconds = elapsed_seconds(arithmetic_start);

        // -----------------------------------------------------------------
        // Output and figures
        // -----------------------------------------------------------------
        epstein::write_sample_csv(output_directory, samples);
        const epstein::FullMomentValidation full_moment_validation =
            epstein::summarize_full_moment_check(
                samples, options.full_euler_maclaurin_check
            );
        epstein::write_validation_report(
            output_directory / "validation.txt",
            coefficient_validation,
            backend_validation,
            l_value_validation,
            full_moment_validation
        );

        if (options.run_plots) {
            const int plot_status = epstein::create_publication_figures(options);
            if (plot_status != 0) {
                std::cerr
                    << "Warning: the plotting script returned status "
                    << plot_status
                    << ". The numerical CSV output is still complete.\n";
            }
        }

        timings.total_seconds = elapsed_seconds(total_start);
        epstein::write_run_information(
            output_directory / "run_info.txt",
            options,
            samples,
            zero_count,
            arithmetic_plan,
            device_properties,
            free_device_bytes_at_start,
            total_device_bytes,
            timings
        );

        std::cerr << "Done. Output directory: "
                  << options.output_directory << '\n'
                  << "Total time: " << std::fixed << std::setprecision(3)
                  << timings.total_seconds << " s\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "Error: " << error.what() << '\n';
        return 1;
    }
}
