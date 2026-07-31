/**
 * @file validation.cpp
 * @brief Independent host-side checks for arithmetic coefficients and output.
 */
#include "epstein/validation.hpp"

#include "epstein/arithmetic_engine.hpp"
#include "epstein/coefficient_formulas.cuh"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <fstream>
#include <iomanip>
#include <stdexcept>
#include <utility>
#include <vector>

namespace epstein {
namespace {

/** Trial-factor a small positive integer; used only in validation. */
std::vector<std::pair<u32, int>> trial_factorization(u32 integer) {
    std::vector<std::pair<u32, int>> factors;
    u32 remaining = integer;

    if ((remaining & 1U) == 0U) {
        int exponent = 0;
        do {
            remaining >>= 1U;
            ++exponent;
        } while (remaining != 0U && (remaining & 1U) == 0U);
        factors.push_back({2U, exponent});
    }

    for (u32 prime = 3U;
         static_cast<u64>(prime) * prime <= remaining;
         prime += 2U) {
        if (remaining % prime != 0U) {
            continue;
        }
        int exponent = 0;
        do {
            remaining /= prime;
            ++exponent;
        } while (remaining % prime == 0U);
        factors.push_back({prime, exponent});
    }

    if (remaining > 1U) {
        factors.push_back({remaining, 1});
    }
    return factors;
}

/** Evaluate the local formulas directly from a small integer factorization. */
CoefficientsAtN coefficient_formula(u32 integer) {
    CoefficientAccumulators accumulators;
    for (const auto& [prime, exponent] : trial_factorization(integer)) {
        process_prime_power(accumulators, prime, exponent, true);
    }
    return finish_coefficients(accumulators, true);
}

/** Representation number for x^2+y^2 from the character formula. */
double representation_d4(u32 integer) {
    double coefficient = 1.0;
    for (const auto& [prime, exponent] : trial_factorization(integer)) {
        coefficient *= static_cast<double>(
            character_geometric_sum(
                chi_minus_four_prime(prime), exponent
            )
        );
    }
    return 4.0 * coefficient;
}

/** Representation number for x^2+5y^2 from its two character components. */
double representation_d20(u32 integer) {
    double component_a = 1.0;
    double component_b = 1.0;
    for (const auto& [prime, exponent] : trial_factorization(integer)) {
        const int chi4 = chi_minus_four_prime(prime);
        const int chi5 = chi_five_prime(prime);
        component_a *= static_cast<double>(
            character_geometric_sum(chi4 * chi5, exponent)
        );
        component_b *= static_cast<double>(
            two_character_convolution(chi4, chi5, exponent)
        );
    }
    return component_a + component_b;
}

/** Direct host arithmetic sums through N for the segmented-backend check. */
RawArithmeticSums direct_raw_sums(int limit) {
    RawArithmeticSums result;
    for (int integer = 1; integer <= limit; ++integer) {
        const CoefficientsAtN coefficients = coefficient_formula(
            static_cast<u32>(integer)
        );
        const double n = static_cast<double>(integer);
        const double square_root = std::sqrt(n);
        const double inverse_fourth_root = 1.0 / std::sqrt(square_root);

        const double oscillation_d20 = std::cos(
            kPi / 4.0 - (4.0 * kPi / std::sqrt(20.0)) * square_root
        );
        const double oscillation_d4 = std::cos(
            kPi / 4.0 - (4.0 * kPi / std::sqrt(4.0)) * square_root
        );

        result.d20_first += coefficients.lambda_d20
            * inverse_fourth_root * oscillation_d20;
        result.d20_second += coefficients.r2_d20
            * inverse_fourth_root * (0.5 * std::log(n / 20.0))
            * oscillation_d20;
        result.d4_first += coefficients.lambda_d4
            * inverse_fourth_root * oscillation_d4;
        result.d4_second += coefficients.r2_d4
            * inverse_fourth_root * (0.5 * std::log(n / 4.0))
            * oscillation_d4;
    }
    return result;
}

/** Relative difference with a denominator that remains meaningful near zero. */
double scaled_difference(long double expected, long double observed) {
    return std::fabs(static_cast<double>(expected - observed))
         / std::max(1.0, std::fabs(static_cast<double>(expected)));
}

}  // namespace

/** Implement the public direct-convolution coefficient validation. */
CoefficientValidation validate_coefficient_formulas(int limit) {
    CoefficientValidation validation;
    validation.checked_through = limit;
    if (limit <= 0) {
        return validation;
    }

    std::vector<double> r_d4(static_cast<std::size_t>(limit) + 1U, 0.0);
    std::vector<double> r_d20(static_cast<std::size_t>(limit) + 1U, 0.0);
    for (int integer = 1; integer <= limit; ++integer) {
        r_d4[static_cast<std::size_t>(integer)] = representation_d4(
            static_cast<u32>(integer)
        );
        r_d20[static_cast<std::size_t>(integer)] = representation_d20(
            static_cast<u32>(integer)
        );
    }

    // Direct Dirichlet squares r*r.
    std::vector<double> r2_d4(static_cast<std::size_t>(limit) + 1U, 0.0);
    std::vector<double> r2_d20(static_cast<std::size_t>(limit) + 1U, 0.0);
    for (int divisor = 1; divisor <= limit; ++divisor) {
        for (int quotient = 1;
             quotient <= limit / divisor;
             ++quotient) {
            const int integer = divisor * quotient;
            r2_d4[static_cast<std::size_t>(integer)] +=
                r_d4[static_cast<std::size_t>(divisor)]
                * r_d4[static_cast<std::size_t>(quotient)];
            r2_d20[static_cast<std::size_t>(integer)] +=
                r_d20[static_cast<std::size_t>(divisor)]
                * r_d20[static_cast<std::size_t>(quotient)];
        }
    }

    // Von Mangoldt values, nonzero only on prime powers.
    std::vector<double> lambda(static_cast<std::size_t>(limit) + 1U, 0.0);
    std::vector<bool> composite(static_cast<std::size_t>(limit) + 1U, false);
    std::vector<int> primes;
    for (int integer = 2; integer <= limit; ++integer) {
        if (composite[static_cast<std::size_t>(integer)]) {
            continue;
        }
        primes.push_back(integer);
        if (static_cast<long long>(integer) * integer <= limit) {
            for (int multiple = integer * integer;
                 multiple <= limit;
                 multiple += integer) {
                composite[static_cast<std::size_t>(multiple)] = true;
            }
        }
    }
    for (const int prime : primes) {
        long long power = prime;
        while (power <= limit) {
            lambda[static_cast<std::size_t>(power)] =
                std::log(static_cast<double>(prime));
            if (power > limit / prime) {
                break;
            }
            power *= prime;
        }
    }

    // Direct convolution r_2*Lambda.
    std::vector<double> convolution_d4(
        static_cast<std::size_t>(limit) + 1U, 0.0
    );
    std::vector<double> convolution_d20(
        static_cast<std::size_t>(limit) + 1U, 0.0
    );
    for (int left = 1; left <= limit; ++left) {
        for (int right = 1; right <= limit / left; ++right) {
            const double lambda_value = lambda[
                static_cast<std::size_t>(right)
            ];
            if (lambda_value == 0.0) {
                continue;
            }
            const int integer = left * right;
            convolution_d4[static_cast<std::size_t>(integer)] +=
                r2_d4[static_cast<std::size_t>(left)] * lambda_value;
            convolution_d20[static_cast<std::size_t>(integer)] +=
                r2_d20[static_cast<std::size_t>(left)] * lambda_value;
        }
    }

    for (int integer = 1; integer <= limit; ++integer) {
        const CoefficientsAtN formula = coefficient_formula(
            static_cast<u32>(integer)
        );
        const std::size_t index = static_cast<std::size_t>(integer);
        validation.max_r2_error_d4 = std::max(
            validation.max_r2_error_d4,
            std::fabs(formula.r2_d4 - r2_d4[index])
        );
        validation.max_lambda_error_d4 = std::max(
            validation.max_lambda_error_d4,
            std::fabs(formula.lambda_d4 - convolution_d4[index])
        );
        validation.max_r2_error_d20 = std::max(
            validation.max_r2_error_d20,
            std::fabs(formula.r2_d20 - r2_d20[index])
        );
        validation.max_lambda_error_d20 = std::max(
            validation.max_lambda_error_d20,
            std::fabs(formula.lambda_d20 - convolution_d20[index])
        );
    }

    constexpr double tolerance = 1e-9;
    if (validation.max_r2_error_d4 > tolerance
        || validation.max_lambda_error_d4 > tolerance
        || validation.max_r2_error_d20 > tolerance
        || validation.max_lambda_error_d20 > tolerance) {
        throw std::runtime_error(
            "The direct coefficient validation failed."
        );
    }

    return validation;
}

/** Implement the small-range host-versus-CUDA backend comparison. */
SegmentedBackendValidation validate_segmented_backend(
    const ArithmeticPlan& plan,
    const Options& options,
    int limit
) {
    SegmentedBackendValidation validation;
    validation.checked_through = limit;
    if (limit <= 0) {
        return validation;
    }

    const RawArithmeticSums host = direct_raw_sums(limit);

    ArithmeticPlan small_plan = plan;
    small_plan.segment_size = std::max<u64>(
        static_cast<u64>(limit), 1ULL
    );
    const RawArithmeticSums device = compute_raw_arithmetic_interval(
        small_plan, options, 1ULL, static_cast<u64>(limit), true
    );

    validation.absolute_d20_first_difference = std::fabs(
        static_cast<double>(host.d20_first - device.d20_first)
    );
    validation.absolute_d20_second_difference = std::fabs(
        static_cast<double>(host.d20_second - device.d20_second)
    );
    validation.absolute_d4_first_difference = std::fabs(
        static_cast<double>(host.d4_first - device.d4_first)
    );
    validation.absolute_d4_second_difference = std::fabs(
        static_cast<double>(host.d4_second - device.d4_second)
    );
    validation.maximum_scaled_difference = std::max({
        scaled_difference(host.d20_first, device.d20_first),
        scaled_difference(host.d20_second, device.d20_second),
        scaled_difference(host.d4_first, device.d4_first),
        scaled_difference(host.d4_second, device.d4_second)
    });

    if (validation.maximum_scaled_difference > 1e-8) {
        throw std::runtime_error(
            "The segmented CUDA backend failed its direct small-N check."
        );
    }
    return validation;
}

/** Serialize all independent validation statistics for the final run. */
void write_validation_report(
    const std::filesystem::path& path,
    const CoefficientValidation& coefficient_validation,
    const SegmentedBackendValidation& backend_validation,
    const LValueValidation& l_value_validation,
    const FullMomentValidation& full_moment_validation
) {
    std::ofstream output(path);
    if (!output) {
        throw std::runtime_error(
            "Could not write validation report: " + path.string()
        );
    }
    output << std::setprecision(17);

    output << "Coefficient formulas\n"
           << "checked through n = "
           << coefficient_validation.checked_through << '\n'
           << "max |r2_formula-r2_direct|, D=-4: "
           << coefficient_validation.max_r2_error_d4 << '\n'
           << "max |lambda_formula-lambda_direct|, D=-4: "
           << coefficient_validation.max_lambda_error_d4 << '\n'
           << "max |r2_formula-r2_direct|, D=-20: "
           << coefficient_validation.max_r2_error_d20 << '\n'
           << "max |lambda_formula-lambda_direct|, D=-20: "
           << coefficient_validation.max_lambda_error_d20 << "\n\n";

    output << "Segmented CUDA arithmetic backend\n"
           << "checked through n = "
           << backend_validation.checked_through << '\n'
           << "absolute D=-20 first-sum difference: "
           << backend_validation.absolute_d20_first_difference << '\n'
           << "absolute D=-20 second-sum difference: "
           << backend_validation.absolute_d20_second_difference << '\n'
           << "absolute D=-4 first-sum difference: "
           << backend_validation.absolute_d4_first_difference << '\n'
           << "absolute D=-4 second-sum difference: "
           << backend_validation.absolute_d4_second_difference << '\n'
           << "maximum scaled difference: "
           << backend_validation.maximum_scaled_difference << "\n\n";

    output << "Dirichlet L-values\n"
           << "selected zeros: "
           << l_value_validation.selected_zeros << '\n'
           << "primary Euler--Maclaurin factor: "
           << l_value_validation.primary_factor << '\n'
           << "check Euler--Maclaurin factor: "
           << l_value_validation.check_factor << '\n'
           << "max absolute change in |L4 L5|^2: "
           << l_value_validation.max_absolute_difference << '\n'
           << "max relative change in |L4 L5|^2: "
           << l_value_validation.max_relative_difference << '\n'
           << "RMS relative change in |L4 L5|^2: "
           << l_value_validation.rms_relative_difference << '\n'
           << "max warp-versus-serial relative change: "
           << l_value_validation.max_warp_serial_relative_difference << '\n'
           << "RMS warp-versus-serial relative change: "
           << l_value_validation.rms_warp_serial_relative_difference << '\n'
           << "max serial-cutoff relative change: "
           << l_value_validation.max_serial_cutoff_relative_difference << '\n'
           << "RMS serial-cutoff relative change: "
           << l_value_validation.rms_serial_cutoff_relative_difference
           << "\n\n";

    output << "Full cumulative-moment stability check\n"
           << "enabled: "
           << (full_moment_validation.enabled ? "yes" : "no") << '\n'
           << "sample points compared: "
           << full_moment_validation.sample_count << '\n'
           << "max absolute cumulative change: "
           << full_moment_validation.max_absolute_moment_difference << '\n'
           << "max |change|/[T(log T)^2]: "
           << full_moment_validation.max_difference_over_t_log_squared
           << '\n'
           << "height of maximum normalized change: "
           << full_moment_validation.height_of_maximum << '\n'
           << "RMS change/[T(log T)^2]: "
           << full_moment_validation.rms_difference_over_t_log_squared
           << '\n';
}

}  // namespace epstein
