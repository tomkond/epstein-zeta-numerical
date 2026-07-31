/**
 * @file test_sampling.cpp
 * @brief Checks midpoint selection and arithmetic cutoffs.
 */
#include "epstein/zero_io.hpp"

#include <cmath>
#include <iostream>
#include <vector>

int main() {
    const std::vector<double> zeros = {10.0, 20.0, 30.0, 40.0};
    const std::vector<epstein::SamplePoint> samples =
        epstein::make_midpoint_samples(zeros, 14.0, 36.0, 1U);

    if (samples.size() != 3U
        || samples[0].zero_count != 1U
        || samples[1].zero_count != 2U
        || samples[2].zero_count != 3U
        || std::fabs(samples[0].height - 15.0) > 1e-14
        || std::fabs(samples[2].height - 35.0) > 1e-14) {
        std::cerr << "Midpoint sampling test failed.\n";
        return 1;
    }

    const epstein::u64 cutoff = epstein::arithmetic_cutoff(100.0, 20);
    const epstein::u64 expected = static_cast<epstein::u64>(std::floor(
        20.0L * 100.0L * 100.0L
        / (4.0L * epstein::kPi * epstein::kPi)
    ));
    if (cutoff != expected) {
        std::cerr << "Arithmetic cutoff test failed.\n";
        return 1;
    }

    return 0;
}
