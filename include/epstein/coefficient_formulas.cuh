/**
 * @file coefficient_formulas.cuh
 * @brief Exact prime-power formulas for the D=-4 and D=-20 coefficients.
 *
 * The numerical program is specialised to
 *
 *   Q_0(x,y)=x^2+y^2,       D=-4,
 *   Q_1(x,y)=x^2+5y^2,      D=-20.
 *
 * The representation series are expressed through real Dirichlet characters.
 * The routines below evaluate the local factors of r_2=r*r and
 * c=r_2*Lambda directly from the prime-power factorisation of n.
 */
#pragma once

#include "epstein/complex_math.cuh"
#include "epstein/constants.hpp"

#include <cmath>

namespace epstein {

/** Return c^e for c in {-1,0,1}. */
EPSTEIN_HD inline int character_power(int character_value, int exponent) {
    if (exponent == 0) {
        return 1;
    }
    if (character_value == 0) {
        return 0;
    }
    if (character_value == 1) {
        return 1;
    }
    return (exponent & 1) != 0 ? -1 : 1;
}

/** Return 1+c+...+c^e for c in {-1,0,1}. */
EPSTEIN_HD inline int character_geometric_sum(int character_value, int exponent) {
    if (character_value == 0) {
        return 1;
    }
    if (character_value == 1) {
        return exponent + 1;
    }
    return (exponent & 1) != 0 ? 0 : 1;
}

/**
 * Return the coefficient of p^e in
 * (1-alpha p^{-s})^{-1}(1-beta p^{-s})^{-1}.
 */
EPSTEIN_HD inline int two_character_convolution(
    int alpha,
    int beta,
    int exponent
) {
    if (alpha == beta) {
        if (alpha == 0) {
            return exponent == 0 ? 1 : 0;
        }
        return (exponent + 1) * character_power(alpha, exponent);
    }
    return (
        character_power(alpha, exponent + 1)
        - character_power(beta, exponent + 1)
    ) / (alpha - beta);
}

/** Evaluate chi_{-4}(p) for a prime p. */
EPSTEIN_HD inline int chi_minus_four_prime(u64 prime) {
    if ((prime & 1ULL) == 0ULL) {
        return 0;
    }
    return (prime & 3ULL) == 1ULL ? 1 : -1;
}

/** Evaluate chi_5(p) for a prime p. */
EPSTEIN_HD inline int chi_five_prime(u64 prime) {
    const u64 residue = prime % 5ULL;
    if (residue == 0ULL) {
        return 0;
    }
    return residue == 1ULL || residue == 4ULL ? 1 : -1;
}

/**
 * A local factor g_p(e), together with sum_{h=0}^{e-1} g_p(h).
 *
 * The prefix sum is exactly the local contribution needed for convolution
 * with the von Mangoldt function.
 */
struct LocalFactor {
    double value = 0.0;
    double strict_prefix = 0.0;
};

/** Local factors for the three products appearing in the D=-20 square. */
struct LocalD20Factors {
    LocalFactor aa;
    LocalFactor ab;
    LocalFactor bb;
};

/**
 * Compute the local factor of (1*chi)*(1*chi) at p^e.
 */
EPSTEIN_HD inline LocalFactor local_square_from_character(
    int character_value,
    int exponent
) {
    double final_value = 0.0;
    double strict_prefix = 0.0;

    for (int total_exponent = 0; total_exponent <= exponent; ++total_exponent) {
        double coefficient = 0.0;
        for (int left_exponent = 0;
             left_exponent <= total_exponent;
             ++left_exponent) {
            coefficient += static_cast<double>(
                character_geometric_sum(character_value, left_exponent)
            ) * static_cast<double>(
                character_geometric_sum(
                    character_value,
                    total_exponent - left_exponent
                )
            );
        }

        if (total_exponent < exponent) {
            strict_prefix += coefficient;
        } else {
            final_value = coefficient;
        }
    }

    return {final_value, strict_prefix};
}

/**
 * Compute the local AA, AB, and BB factors for Q(x,y)=x^2+5y^2.
 */
EPSTEIN_HD inline LocalD20Factors local_d20_factors(u64 prime, int exponent) {
    const int chi4 = chi_minus_four_prime(prime);
    const int chi5 = chi_five_prime(prime);
    const int chi20 = chi4 * chi5;

    double final_aa = 0.0;
    double prefix_aa = 0.0;
    double final_ab = 0.0;
    double prefix_ab = 0.0;
    double final_bb = 0.0;
    double prefix_bb = 0.0;

    for (int total_exponent = 0; total_exponent <= exponent; ++total_exponent) {
        double aa = 0.0;
        double ab = 0.0;
        double bb = 0.0;

        for (int left_exponent = 0;
             left_exponent <= total_exponent;
             ++left_exponent) {
            const int right_exponent = total_exponent - left_exponent;
            const double a_left = static_cast<double>(
                character_geometric_sum(chi20, left_exponent)
            );
            const double a_right = static_cast<double>(
                character_geometric_sum(chi20, right_exponent)
            );
            const double b_left = static_cast<double>(
                two_character_convolution(chi4, chi5, left_exponent)
            );
            const double b_right = static_cast<double>(
                two_character_convolution(chi4, chi5, right_exponent)
            );

            aa += a_left * a_right;
            ab += a_left * b_right;
            bb += b_left * b_right;
        }

        if (total_exponent < exponent) {
            prefix_aa += aa;
            prefix_ab += ab;
            prefix_bb += bb;
        } else {
            final_aa = aa;
            final_ab = ab;
            final_bb = bb;
        }
    }

    return {
        {final_aa, prefix_aa},
        {final_ab, prefix_ab},
        {final_bb, prefix_bb}
    };
}

/** Product and von-Mangoldt convolution accumulated over prime powers. */
struct MultiplicativeAccumulator {
    double product = 1.0;
    double lambda_convolution = 0.0;
};

/**
 * Incorporate one prime-power local factor into a multiplicative accumulator.
 */
EPSTEIN_HD inline void combine_prime_power(
    MultiplicativeAccumulator& accumulator,
    const LocalFactor& local_factor,
    double logarithm_of_prime
) {
    const double local_lambda = logarithm_of_prime * local_factor.strict_prefix;
    const double previous_product = accumulator.product;

    accumulator.lambda_convolution =
        accumulator.lambda_convolution * local_factor.value
        + previous_product * local_lambda;
    accumulator.product = previous_product * local_factor.value;
}

/** Accumulators for all local products needed for D=-4 and D=-20. */
struct CoefficientAccumulators {
    MultiplicativeAccumulator d4_aa;
    MultiplicativeAccumulator d20_aa;
    MultiplicativeAccumulator d20_ab;
    MultiplicativeAccumulator d20_bb;
};

/**
 * Add a prime power p^e to all relevant coefficient accumulators.
 */
EPSTEIN_HD inline void process_prime_power(
    CoefficientAccumulators& accumulators,
    u64 prime,
    int exponent,
    bool compute_d4
) {
    const double log_prime = log(static_cast<double>(prime));

    if (compute_d4) {
        const LocalFactor d4 = local_square_from_character(
            chi_minus_four_prime(prime),
            exponent
        );
        combine_prime_power(accumulators.d4_aa, d4, log_prime);
    }

    const LocalD20Factors d20 = local_d20_factors(prime, exponent);
    combine_prime_power(accumulators.d20_aa, d20.aa, log_prime);
    combine_prime_power(accumulators.d20_ab, d20.ab, log_prime);
    combine_prime_power(accumulators.d20_bb, d20.bb, log_prime);
}

/** Final values of r_2(n) and (r_2*Lambda)(n) for the two forms. */
struct CoefficientsAtN {
    double r2_d20 = 0.0;
    double lambda_d20 = 0.0;
    double r2_d4 = 0.0;
    double lambda_d4 = 0.0;
};

/**
 * Convert the multiplicative accumulators into the four coefficient values.
 */
EPSTEIN_HD inline CoefficientsAtN finish_coefficients(
    const CoefficientAccumulators& accumulators,
    bool compute_d4
) {
    CoefficientsAtN coefficients;

    coefficients.r2_d20 =
        accumulators.d20_aa.product
        + 2.0 * accumulators.d20_ab.product
        + accumulators.d20_bb.product;
    coefficients.lambda_d20 =
        accumulators.d20_aa.lambda_convolution
        + 2.0 * accumulators.d20_ab.lambda_convolution
        + accumulators.d20_bb.lambda_convolution;

    if (compute_d4) {
        // r_{x^2+y^2}=4(1*chi_{-4}); squaring contributes the factor 16.
        coefficients.r2_d4 = 16.0 * accumulators.d4_aa.product;
        coefficients.lambda_d4 = 16.0 * accumulators.d4_aa.lambda_convolution;
    }

    return coefficients;
}

}  // namespace epstein
