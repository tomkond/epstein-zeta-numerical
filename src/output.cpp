/**
 * @file output.cpp
 * @brief Reproducible numerical output and plotting integration.
 */
#include "epstein/output.hpp"

#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>

namespace epstein {
namespace {

/** Format a duration in seconds for the run report. */
std::string format_seconds(double seconds) {
    std::ostringstream output;
    output << std::fixed << std::setprecision(3) << seconds << " s";
    return output.str();
}

/** Quote one command-line argument for the host shell. */
std::string shell_quote(const std::string& argument) {
#ifdef _WIN32
    std::string quoted = "\"";
    for (const char character : argument) {
        if (character == '"') {
            quoted += "\\\"";
        } else {
            quoted.push_back(character);
        }
    }
    quoted.push_back('"');
    return quoted;
#else
    std::string quoted = "'";
    for (const char character : argument) {
        if (character == '\'') {
            quoted += "'\\''";
        } else {
            quoted.push_back(character);
        }
    }
    quoted.push_back('\'');
    return quoted;
#endif
}

}  // namespace

/** Write raw values and all four requested normalizations to one CSV. */
void write_sample_csv(
    const std::filesystem::path& output_directory,
    const std::vector<SamplePoint>& samples
) {
    std::filesystem::create_directories(output_directory);
    const std::filesystem::path path = output_directory / "all_samples.csv";
    std::ofstream output(path);
    if (!output) {
        throw std::runtime_error("Could not write " + path.string());
    }

    output
        << "T,N,gamma_N,gamma_Nplus1,"
        << "X_D20,M_D20,M_D20_check,S1_D20,S2_D20,"
        << "S1plusS2_D20,MminusS1_D20,E_D20,"
        << "M_D20_over_Tlog3,S1plusS2_D20_over_Tlog3,"
        << "MminusS1_D20_over_Tlog3,S2_D20_over_Tlog3,"
        << "E_D20_over_Tlog2,E_D20_over_Tlog,"
        << "X_D4,S1_D4,S2_D4,"
        << "S1_D4_over_Tlog3,S2_D4_over_Tlog3\n";
    output << std::setprecision(17);

    const double nan = std::numeric_limits<double>::quiet_NaN();
    for (const SamplePoint& sample : samples) {
        const long double height = sample.height;
        const long double logarithm = std::log(height);
        const long double t_log = height * logarithm;
        const long double t_log_squared = t_log * logarithm;
        const long double t_log_cubed = t_log_squared * logarithm;

        const long double arithmetic_side = sample.s1_d20 + sample.s2_d20;
        const long double after_first_term = sample.moment_d20 - sample.s1_d20;
        const long double error = sample.moment_d20 - arithmetic_side;
        const bool has_check = std::isfinite(
            static_cast<double>(sample.moment_d20_check)
        );

        output
            << sample.height << ','
            << sample.zero_count << ','
            << sample.gamma_n << ','
            << sample.gamma_next << ','
            << sample.cutoff_d20 << ','
            << static_cast<double>(sample.moment_d20) << ','
            << (has_check ? static_cast<double>(sample.moment_d20_check) : nan)
            << ','
            << static_cast<double>(sample.s1_d20) << ','
            << static_cast<double>(sample.s2_d20) << ','
            << static_cast<double>(arithmetic_side) << ','
            << static_cast<double>(after_first_term) << ','
            << static_cast<double>(error) << ','
            << static_cast<double>(sample.moment_d20 / t_log_cubed) << ','
            << static_cast<double>(arithmetic_side / t_log_cubed) << ','
            << static_cast<double>(after_first_term / t_log_cubed) << ','
            << static_cast<double>(sample.s2_d20 / t_log_cubed) << ','
            << static_cast<double>(error / t_log_squared) << ','
            << static_cast<double>(error / t_log) << ','
            << sample.cutoff_d4 << ','
            << static_cast<double>(sample.s1_d4) << ','
            << static_cast<double>(sample.s2_d4) << ','
            << static_cast<double>(sample.s1_d4 / t_log_cubed) << ','
            << static_cast<double>(sample.s2_d4 / t_log_cubed)
            << '\n';
    }
}

/** Record numerical parameters, hardware, memory, and elapsed times. */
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
) {
    std::ofstream output(path);
    if (!output) {
        throw std::runtime_error("Could not write " + path.string());
    }
    output << std::setprecision(17);

    output << "Epstein-zeta numerical experiment, public modular version\n\n"
           << "Zero data and sampling\n"
           << "zero file: " << options.zeros_file << '\n'
           << "zero column: " << options.zero_column << '\n'
           << "zeros used: " << zero_count << '\n'
           << "sample points: " << samples.size() << '\n'
           << "first midpoint: " << samples.front().height << '\n'
           << "last midpoint: " << samples.back().height << '\n'
           << "sample stride: " << options.sample_stride << '\n'
           << "largest D=-20 cutoff: " << samples.back().cutoff_d20 << '\n'
           << "largest D=-4 cutoff: " << samples.back().cutoff_d4 << "\n\n";

    output << "Zero-side algorithm\n"
           << "method: Hurwitz-zeta Euler--Maclaurin, one warp per zero\n"
           << "Euler--Maclaurin factor: "
           << options.euler_maclaurin_factor << '\n'
           << "Bernoulli corrections: "
           << options.euler_maclaurin_terms << '\n'
           << "validation factor: " << options.validation_factor << '\n'
           << "selected validation zeros: "
           << options.validation_count << '\n'
           << "full longer-cutoff check: "
           << (options.full_euler_maclaurin_check ? "yes" : "no") << '\n'
           << "zero cache: "
           << (options.use_zero_cache ? "yes" : "no") << "\n\n";

    output << "Arithmetic-side algorithm\n"
           << "method: segmented packed prime-factor records\n"
           << "prime limit: " << arithmetic_plan.prime_limit << '\n'
           << "prime count: " << arithmetic_plan.primes.size() << '\n'
           << "segment size: " << arithmetic_plan.segment_size << '\n'
           << "factor slots: " << arithmetic_plan.factor_slots << '\n'
           << "factor threads: " << options.factor_threads << '\n'
           << "multiples per work item: "
           << options.factor_multiples_per_work_item << '\n'
           << "sum threads: " << options.sum_threads << '\n'
           << "maximum reduction blocks: "
           << arithmetic_plan.maximum_sum_blocks << '\n'
           << "estimated device memory MiB: "
           << static_cast<double>(arithmetic_plan.estimated_device_bytes)
                / (1024.0 * 1024.0)
           << "\n\n";

    output << "GPU\n"
           << "name: " << device_properties.name << '\n'
           << "compute capability: "
           << device_properties.major << '.' << device_properties.minor << '\n'
           << "multiprocessors: " << device_properties.multiProcessorCount << '\n'
           << "global memory MiB: "
           << static_cast<double>(total_device_bytes) / (1024.0 * 1024.0)
           << '\n'
           << "free memory at start MiB: "
           << static_cast<double>(free_device_bytes_at_start)
                / (1024.0 * 1024.0)
           << "\n\n";

    output << "Timing\n"
           << "zero side: " << format_seconds(timings.zero_side_seconds) << '\n'
           << "full longer-cutoff zero side: "
           << format_seconds(timings.full_check_seconds) << '\n'
           << "prime sieve: "
           << format_seconds(timings.prime_sieve_seconds) << '\n'
           << "arithmetic side: "
           << format_seconds(timings.arithmetic_seconds) << '\n'
           << "total: " << format_seconds(timings.total_seconds) << '\n';
}

/** Run the bundled Matplotlib frontend on the completed sample CSV. */
int create_publication_figures(const Options& options) {
    if (options.plot_script.empty()) {
        throw std::runtime_error(
            "No plotting script was specified. Use --plot-script FILE."
        );
    }

    const std::filesystem::path csv =
        std::filesystem::path(options.output_directory) / "all_samples.csv";
    const std::filesystem::path figures =
        std::filesystem::path(options.output_directory) / "figures";

    std::ostringstream command;
    command << shell_quote(options.python_executable) << ' '
            << shell_quote(options.plot_script) << ' '
            << shell_quote(csv.string())
            << " --out " << shell_quote(figures.string())
            << " --font " << shell_quote(options.plot_font)
            << " --x-scale " << options.plot_x_scale
            << " --marker-count " << options.plot_marker_count;

    return std::system(command.str().c_str());
}

}  // namespace epstein
