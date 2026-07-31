/**
 * @file validation.hpp
 * @brief Independent numerical checks for coefficients and CUDA kernels.
 */
#pragma once

#include "epstein/model.hpp"

#include <filesystem>
#include <vector>

namespace epstein {

/** Check exact local formulas against direct Dirichlet convolutions. */
CoefficientValidation validate_coefficient_formulas(int limit);

/** Compare the segmented CUDA arithmetic pass with a direct host sum. */
SegmentedBackendValidation validate_segmented_backend(
    const ArithmeticPlan& plan,
    const Options& options,
    int limit
);

/** Write all validation statistics in a human-readable text file. */
void write_validation_report(
    const std::filesystem::path& path,
    const CoefficientValidation& coefficient_validation,
    const SegmentedBackendValidation& backend_validation,
    const LValueValidation& l_value_validation,
    const FullMomentValidation& full_moment_validation
);

}  // namespace epstein
