/**
 * @file output.hpp
 * @brief Numerical CSV output, run metadata, and plot-script integration.
 */
#pragma once

#include "epstein/model.hpp"

#include <cuda_runtime.h>

#include <cstddef>
#include <filesystem>
#include <vector>

namespace epstein {

/**
 * Write all_samples.csv with the raw and normalized quantities needed by the
 * four publication figures.
 */
void write_sample_csv(
    const std::filesystem::path& output_directory,
    const std::vector<SamplePoint>& samples
);

/** Write algorithmic parameters, GPU information, and timings. */
void write_run_information(
    const std::filesystem::path& path,
    const Options& options,
    const std::vector<SamplePoint>& samples,
    std::size_t zero_count,
    const ArithmeticPlan& arithmetic_plan,
    const cudaDeviceProp& device_properties,
    std::size_t free_device_bytes_at_start,
    std::size_t total_device_bytes,
    const Timings& timings
);

/**
 * Invoke scripts/plot_figures.py on all_samples.csv.
 *
 * @return the process status returned by the operating system.
 */
int create_publication_figures(const Options& options);

}  // namespace epstein
