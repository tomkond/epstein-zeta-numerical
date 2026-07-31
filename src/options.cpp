/**
 * @file options.cpp
 * @brief Implementation of the command-line interface.
 */
#include "epstein/options.hpp"

#include "epstein/constants.hpp"

#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>

namespace epstein {
namespace {

/** Return the value following an option, or throw when it is absent. */
std::string require_value(int& index, int argc, char** argv, const std::string& option) {
    if (index + 1 >= argc) {
        throw std::runtime_error("Missing value after " + option + '.');
    }
    return argv[++index];
}

/** Check whether an integer is a positive power of two. */
bool is_positive_power_of_two(int value) {
    return value > 0 && (value & (value - 1)) == 0;
}

}  // namespace

void print_usage(const char* executable_name) {
    std::cerr
        << "Usage:\n  " << executable_name << " --zeros FILE [options]\n\n"
        << "Sampling:\n"
        << "  --zero-column N           column containing gamma (default 1)\n"
        << "  --tmin X --tmax X         midpoint range\n"
        << "  --sample-stride N         use 500 or 1000 near T=200000\n\n"
        << "Zero side:\n"
        << "  --em-factor X             Euler--Maclaurin cutoff factor (default 2.0)\n"
        << "  --em-terms N              Bernoulli corrections, 1..16 (default 14)\n"
        << "  --validation-factor X     longer cutoff factor (default 2.5)\n"
        << "  --validation-count N      selected zero checks (default 32)\n"
        << "  --zero-batch N            zeros per CUDA batch (default 512)\n"
        << "  --full-em-check           recompute every zero at the longer cutoff\n"
        << "  --no-zero-cache           disable binary zero caches\n"
        << "  --rebuild-zero-cache      ignore and replace existing zero caches\n\n"
        << "Segmented arithmetic side:\n"
        << "  --arith-chunk N           integers per segment (default 5000000)\n"
        << "  --threads N               reduction threads, power of two (default 128)\n"
        << "  --blocks-per-sm N         maximum blocks per SM (default 8)\n"
        << "  --factor-threads N        factor-record threads (default 256)\n"
        << "  --factor-work N           multiples per work block (default 8192)\n"
        << "  --factor-slots N          0=automatic, otherwise 1..15\n"
        << "  --coefficient-check N     direct validation through n=N (default 2000)\n"
        << "  --checkpoint FILE         custom checkpoint path\n"
        << "  --no-checkpoint           disable arithmetic checkpointing\n"
        << "  --restart-arithmetic      discard the current arithmetic checkpoint\n\n"
        << "Output and plots:\n"
        << "  --out DIR                 output directory\n"
        << "  --run-plots               run the bundled Matplotlib plotting script\n"
        << "  --python EXE              Python executable (default python)\n"
        << "  --plot-script FILE        plotting script path\n"
        << "  --plot-font NAME          Matplotlib font family (default serif)\n"
        << "  --plot-x-scale X          horizontal-axis divisor (default 1000)\n"
        << "  --plot-marker-count N     approximate markers per moment curve\n"
        << "  --help                    show this message\n";
}

Options parse_options(int argc, char** argv) {
    Options options;
#ifdef EPSTEIN_SOURCE_DIR
    options.plot_script = (
        std::filesystem::path(EPSTEIN_SOURCE_DIR)
        / "scripts" / "plot_figures.py"
    ).string();
#endif

    for (int index = 1; index < argc; ++index) {
        const std::string argument = argv[index];

        if (argument == "--help" || argument == "-h") {
            print_usage(argv[0]);
            std::exit(0);
        } else if (argument == "--zeros") {
            options.zeros_file = require_value(index, argc, argv, argument);
        } else if (argument == "--zero-column") {
            options.zero_column = std::stoi(require_value(index, argc, argv, argument));
        } else if (argument == "--tmin") {
            options.t_min = std::stod(require_value(index, argc, argv, argument));
        } else if (argument == "--tmax") {
            options.t_max = std::stod(require_value(index, argc, argv, argument));
        } else if (argument == "--sample-stride") {
            options.sample_stride = std::stoull(require_value(index, argc, argv, argument));
        } else if (argument == "--out") {
            options.output_directory = require_value(index, argc, argv, argument);
        } else if (argument == "--em-factor") {
            options.euler_maclaurin_factor = std::stod(require_value(index, argc, argv, argument));
        } else if (argument == "--em-terms") {
            options.euler_maclaurin_terms = std::stoi(require_value(index, argc, argv, argument));
        } else if (argument == "--validation-factor") {
            options.validation_factor = std::stod(require_value(index, argc, argv, argument));
        } else if (argument == "--validation-count") {
            options.validation_count = std::stoi(require_value(index, argc, argv, argument));
        } else if (argument == "--zero-batch") {
            options.zero_batch_size = std::stoi(require_value(index, argc, argv, argument));
        } else if (argument == "--full-em-check") {
            options.full_euler_maclaurin_check = true;
        } else if (argument == "--no-zero-cache") {
            options.use_zero_cache = false;
        } else if (argument == "--rebuild-zero-cache") {
            options.rebuild_zero_cache = true;
        } else if (argument == "--threads") {
            options.sum_threads = std::stoi(require_value(index, argc, argv, argument));
        } else if (argument == "--blocks-per-sm") {
            options.blocks_per_multiprocessor = std::stoi(require_value(index, argc, argv, argument));
        } else if (argument == "--arith-chunk") {
            options.arithmetic_segment_size = std::stoull(require_value(index, argc, argv, argument));
        } else if (argument == "--factor-threads") {
            options.factor_threads = std::stoi(require_value(index, argc, argv, argument));
        } else if (argument == "--factor-work") {
            options.factor_multiples_per_work_item = static_cast<u32>(
                std::stoul(require_value(index, argc, argv, argument))
            );
        } else if (argument == "--factor-slots") {
            options.factor_slots = std::stoi(require_value(index, argc, argv, argument));
        } else if (argument == "--coefficient-check") {
            options.coefficient_check_limit = std::stoi(require_value(index, argc, argv, argument));
        } else if (argument == "--checkpoint") {
            options.checkpoint_file = require_value(index, argc, argv, argument);
        } else if (argument == "--no-checkpoint") {
            options.use_checkpoint = false;
        } else if (argument == "--restart-arithmetic") {
            options.restart_arithmetic = true;
        } else if (argument == "--run-plots") {
            options.run_plots = true;
        } else if (argument == "--python") {
            options.python_executable = require_value(index, argc, argv, argument);
        } else if (argument == "--plot-script") {
            options.plot_script = require_value(index, argc, argv, argument);
        } else if (argument == "--plot-font") {
            options.plot_font = require_value(index, argc, argv, argument);
        } else if (argument == "--plot-x-scale") {
            options.plot_x_scale = std::stod(require_value(index, argc, argv, argument));
        } else if (argument == "--plot-marker-count") {
            options.plot_marker_count = std::stoi(require_value(index, argc, argv, argument));
        } else {
            throw std::runtime_error("Unknown argument: " + argument);
        }
    }

    if (options.zeros_file.empty()) {
        throw std::runtime_error("--zeros FILE is required.");
    }
    if (options.zero_column < 1) {
        throw std::runtime_error("--zero-column must be at least 1.");
    }
    if (!(options.t_min > 1.0 && options.t_max > options.t_min)) {
        throw std::runtime_error("The midpoint range must satisfy 1 < tmin < tmax.");
    }
    if (options.sample_stride == 0U) {
        throw std::runtime_error("--sample-stride must be positive.");
    }
    if (!(options.euler_maclaurin_factor > 0.0)) {
        throw std::runtime_error("--em-factor must be positive.");
    }
    if (options.euler_maclaurin_terms < 1
        || options.euler_maclaurin_terms > kMaxEulerMaclaurinTerms) {
        throw std::runtime_error("--em-terms must lie between 1 and 16.");
    }
    if ((options.validation_count > 0 || options.full_euler_maclaurin_check)
        && !(options.validation_factor > options.euler_maclaurin_factor)) {
        throw std::runtime_error("--validation-factor must exceed --em-factor.");
    }
    if (options.validation_count < 0 || options.zero_batch_size < 1) {
        throw std::runtime_error("Zero-side validation and batch sizes must be nonnegative/positive.");
    }
    if (!is_positive_power_of_two(options.sum_threads)) {
        throw std::runtime_error("--threads must be a positive power of two.");
    }
    if (options.blocks_per_multiprocessor < 1
        || options.arithmetic_segment_size == 0ULL) {
        throw std::runtime_error("Invalid arithmetic launch size.");
    }
    if (options.factor_threads < 1 || options.factor_threads > 1024
        || options.factor_multiples_per_work_item == 0U) {
        throw std::runtime_error("Invalid factorization work configuration.");
    }
    if (options.factor_slots < 0 || options.factor_slots > 15) {
        throw std::runtime_error("--factor-slots must lie between 0 and 15.");
    }
    if (options.coefficient_check_limit < 0) {
        throw std::runtime_error("--coefficient-check cannot be negative.");
    }
    if (options.plot_font.empty() || options.plot_x_scale <= 0.0
        || options.plot_marker_count < 0) {
        throw std::runtime_error("Invalid plotting configuration.");
    }

    return options;
}

}  // namespace epstein
