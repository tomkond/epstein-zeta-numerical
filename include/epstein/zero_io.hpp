/**
 * @file zero_io.hpp
 * @brief Reading Riemann-zero ordinates and constructing midpoint samples.
 */
#pragma once

#include "epstein/model.hpp"

#include <string>
#include <vector>

namespace epstein {

/**
 * Read a strictly increasing list of positive zeta-zero ordinates.
 *
 * Numeric columns may be separated by spaces, commas, semicolons, or tabs.
 * Nonnumeric header tokens and text following `#` are ignored.
 */
std::vector<double> read_zero_ordinates(const std::string& path, int zero_column);

/**
 * Return floor(|D|T^2/(4 pi^2)) using long-double intermediate arithmetic.
 */
u64 arithmetic_cutoff(double height, int absolute_discriminant);

/**
 * Construct midpoint samples T_N=(gamma_N+gamma_{N+1})/2.
 *
 * The returned sample includes the first N zeros exactly, and therefore avoids
 * ambiguity in the strict inequality gamma<T used by the theorem.
 */
std::vector<SamplePoint> make_midpoint_samples(
    const std::vector<double>& zeros,
    double t_min,
    double t_max,
    std::size_t stride
);

}  // namespace epstein
