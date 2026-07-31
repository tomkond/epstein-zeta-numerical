/**
 * @file zero_io.cpp
 * @brief Host-side zero-file parsing and midpoint construction.
 */
#include "epstein/zero_io.hpp"

#include "epstein/constants.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace epstein {

/** Parse a strictly increasing list of positive zeta-zero ordinates. */
std::vector<double> read_zero_ordinates(const std::string& path, int zero_column) {
    std::ifstream input(path);
    if (!input) {
        throw std::runtime_error("Could not open zero file: " + path);
    }

    std::vector<double> zeros;
    std::string line;

    while (std::getline(input, line)) {
        const std::size_t comment = line.find('#');
        if (comment != std::string::npos) {
            line.resize(comment);
        }
        for (char& character : line) {
            if (character == ',' || character == ';' || character == '\t') {
                character = ' ';
            }
        }

        std::istringstream row(line);
        std::vector<double> numeric_values;
        std::string token;
        while (row >> token) {
            try {
                std::size_t parsed = 0U;
                const double value = std::stod(token, &parsed);
                if (parsed == token.size()) {
                    numeric_values.push_back(value);
                }
            } catch (...) {
                // Headers and other nonnumeric tokens are intentionally ignored.
            }
        }

        if (static_cast<int>(numeric_values.size()) >= zero_column) {
            const double ordinate = numeric_values[static_cast<std::size_t>(zero_column - 1)];
            if (ordinate > 1.0 && std::isfinite(ordinate)) {
                zeros.push_back(ordinate);
            }
        }
    }

    std::sort(zeros.begin(), zeros.end());
    if (zeros.size() < 2U) {
        throw std::runtime_error("Fewer than two zero ordinates were read.");
    }
    for (std::size_t index = 1U; index < zeros.size(); ++index) {
        if (!(zeros[index] > zeros[index - 1U])) {
            throw std::runtime_error(
                "The zero file must contain a strictly increasing list of ordinates."
            );
        }
    }

    return zeros;
}

/** Evaluate floor(|D|T^2/(4 pi^2)) with a safe integer-range check. */
u64 arithmetic_cutoff(double height, int absolute_discriminant) {
    const long double t = static_cast<long double>(height);
    const long double numerator = static_cast<long double>(absolute_discriminant) * t * t;
    const long double denominator = 4.0L
        * static_cast<long double>(kPi)
        * static_cast<long double>(kPi);
    const long double value = std::floor(numerator / denominator);

    if (value < 1.0L) {
        return 1ULL;
    }
    if (value > 9007199254740991.0L) {
        throw std::runtime_error(
            "The arithmetic cutoff exceeds 2^53-1, so the double-precision phase "
            "would no longer represent every integer cutoff exactly."
        );
    }

    return static_cast<u64>(value);
}

/** Select T_N midpoints and attach the D=-20 and D=-4 cutoffs. */
std::vector<SamplePoint> make_midpoint_samples(
    const std::vector<double>& zeros,
    double t_min,
    double t_max,
    std::size_t stride
) {
    std::size_t first_count = 0U;
    std::size_t last_count = 0U;
    bool found_first = false;

    for (std::size_t index = 0U; index + 1U < zeros.size(); ++index) {
        const double midpoint = 0.5 * (zeros[index] + zeros[index + 1U]);
        const std::size_t zero_count = index + 1U;

        if (!found_first && midpoint >= t_min) {
            first_count = zero_count;
            found_first = true;
        }
        if (midpoint <= t_max) {
            last_count = zero_count;
        }
        if (found_first && midpoint > t_max) {
            break;
        }
    }

    if (!found_first || last_count < first_count) {
        throw std::runtime_error("No zero midpoint lies in the requested height range.");
    }
    if (last_count >= zeros.size()) {
        throw std::runtime_error(
            "The zero file must contain one ordinate beyond the last plotted midpoint."
        );
    }

    std::vector<std::size_t> selected_counts;
    for (std::size_t count = first_count; count <= last_count; count += stride) {
        selected_counts.push_back(count);
    }
    if (selected_counts.empty() || selected_counts.back() != last_count) {
        selected_counts.push_back(last_count);
    }

    std::vector<SamplePoint> samples;
    samples.reserve(selected_counts.size());
    for (const std::size_t count : selected_counts) {
        SamplePoint sample;
        sample.zero_count = count;
        sample.gamma_n = zeros[count - 1U];
        sample.gamma_next = zeros[count];
        sample.height = 0.5 * (sample.gamma_n + sample.gamma_next);
        sample.cutoff_d20 = arithmetic_cutoff(sample.height, 20);
        sample.cutoff_d4 = arithmetic_cutoff(sample.height, 4);
        samples.push_back(sample);
    }

    return samples;
}

}  // namespace epstein
