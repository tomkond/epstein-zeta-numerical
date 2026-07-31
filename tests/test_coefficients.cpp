/**
 * @file test_coefficients.cpp
 * @brief Small exact checks of the prime-power coefficient formulas.
 */
#include "epstein/coefficient_formulas.cuh"

#include <algorithm>
#include <cmath>
#include <iostream>

namespace {

bool close(double left, double right, double tolerance = 1e-12) {
    return std::fabs(left - right) <= tolerance
        * std::max({1.0, std::fabs(left), std::fabs(right)});
}

epstein::CoefficientsAtN coefficient_of_prime_power(
    epstein::u64 prime,
    int exponent
) {
    epstein::CoefficientAccumulators accumulators;
    epstein::process_prime_power(accumulators, prime, exponent, true);
    return epstein::finish_coefficients(accumulators, true);
}

}  // namespace

int main() {
    // n=1: r_{-4}(1)=4 and r_{-20}(1)=2.
    epstein::CoefficientAccumulators empty;
    const epstein::CoefficientsAtN at_one =
        epstein::finish_coefficients(empty, true);
    if (!close(at_one.r2_d4, 16.0)
        || !close(at_one.lambda_d4, 0.0)
        || !close(at_one.r2_d20, 4.0)
        || !close(at_one.lambda_d20, 0.0)) {
        std::cerr << "Coefficient check failed at n=1.\n";
        return 1;
    }

    // n=2.  For x^2+y^2, r_2(2)=32 and (r_2*Lambda)(2)=16 log 2.
    // For x^2+5y^2, r(2)=0, so r_2(2)=0 and the convolution is 4 log 2.
    const epstein::CoefficientsAtN at_two = coefficient_of_prime_power(2, 1);
    if (!close(at_two.r2_d4, 32.0)
        || !close(at_two.lambda_d4, 16.0 * std::log(2.0))
        || !close(at_two.r2_d20, 0.0)
        || !close(at_two.lambda_d20, 4.0 * std::log(2.0))) {
        std::cerr << "Coefficient check failed at n=2.\n";
        return 1;
    }

    return 0;
}
