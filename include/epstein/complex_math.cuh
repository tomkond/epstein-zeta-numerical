/**
 * @file complex_math.cuh
 * @brief Lightweight host/device complex arithmetic and compensated sums.
 */
#pragma once

#include <cmath>

namespace epstein {

#if defined(__CUDACC__)
#define EPSTEIN_HD __host__ __device__
#else
#define EPSTEIN_HD
#endif

/**
 * A minimal complex number type that can be used in both host and device code.
 */
struct ComplexValue {
    double real = 0.0;
    double imag = 0.0;

    EPSTEIN_HD ComplexValue() = default;

    /// Construct a complex value from its real and imaginary parts.
    EPSTEIN_HD ComplexValue(double real_part, double imag_part = 0.0)
        : real(real_part), imag(imag_part) {}
};

/// Add two complex values.
EPSTEIN_HD inline ComplexValue add(ComplexValue left, ComplexValue right) {
    return {left.real + right.real, left.imag + right.imag};
}

/// Multiply a complex value by a real scalar.
EPSTEIN_HD inline ComplexValue scale(ComplexValue value, double scalar) {
    return {scalar * value.real, scalar * value.imag};
}

/// Multiply two complex values.
EPSTEIN_HD inline ComplexValue multiply(ComplexValue left, ComplexValue right) {
    return {
        left.real * right.real - left.imag * right.imag,
        left.real * right.imag + left.imag * right.real
    };
}

/// Divide one complex value by another.
EPSTEIN_HD inline ComplexValue divide(ComplexValue numerator, ComplexValue denominator) {
    const double norm = denominator.real * denominator.real
                      + denominator.imag * denominator.imag;
    return {
        (numerator.real * denominator.real + numerator.imag * denominator.imag) / norm,
        (numerator.imag * denominator.real - numerator.real * denominator.imag) / norm
    };
}

/// Return the squared modulus of a complex value.
EPSTEIN_HD inline double squared_modulus(ComplexValue value) {
    return value.real * value.real + value.imag * value.imag;
}

/**
 * Evaluate sine and cosine together, using CUDA's sincos on the device.
 */
EPSTEIN_HD inline void sine_cosine(double angle, double* sine, double* cosine) {
#if defined(__CUDA_ARCH__)
    sincos(angle, sine, cosine);
#else
    *sine = std::sin(angle);
    *cosine = std::cos(angle);
#endif
}

/**
 * Kahan compensated summation for a complex-valued series.
 */
struct CompensatedComplexSum {
    double real_sum = 0.0;
    double imag_sum = 0.0;
    double real_correction = 0.0;
    double imag_correction = 0.0;

    /// Add real and imaginary components to the compensated sum.
    EPSTEIN_HD void add(double real_term, double imag_term) {
        const double adjusted_real = real_term - real_correction;
        const double new_real_sum = real_sum + adjusted_real;
        real_correction = (new_real_sum - real_sum) - adjusted_real;
        real_sum = new_real_sum;

        const double adjusted_imag = imag_term - imag_correction;
        const double new_imag_sum = imag_sum + adjusted_imag;
        imag_correction = (new_imag_sum - imag_sum) - adjusted_imag;
        imag_sum = new_imag_sum;
    }

    /// Add a complex value to the compensated sum.
    EPSTEIN_HD void add(ComplexValue value) {
        add(value.real, value.imag);
    }

    /// Return the current accumulated value.
    [[nodiscard]] EPSTEIN_HD ComplexValue value() const {
        return {real_sum, imag_sum};
    }
};

/**
 * Kahan compensated summation for a real-valued series.
 */
struct CompensatedRealSum {
    double sum = 0.0;
    double correction = 0.0;

    /// Add one real term to the compensated sum.
    EPSTEIN_HD void add(double term) {
        const double adjusted = term - correction;
        const double new_sum = sum + adjusted;
        correction = (new_sum - sum) - adjusted;
        sum = new_sum;
    }
};

}  // namespace epstein
