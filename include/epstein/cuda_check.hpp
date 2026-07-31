/**
 * @file cuda_check.hpp
 * @brief Exception-based CUDA error checking.
 */
#pragma once

#include <cuda_runtime.h>

#include <sstream>
#include <stdexcept>
#include <string>

namespace epstein {

/**
 * Throw a descriptive exception when a CUDA Runtime API call fails.
 *
 * @param status CUDA status code returned by the Runtime API.
 * @param expression Source text of the failed expression.
 * @param file Source file in which the call was made.
 * @param line Source line in which the call was made.
 */
inline void check_cuda(
    cudaError_t status,
    const char* expression,
    const char* file,
    int line
) {
    if (status == cudaSuccess) {
        return;
    }

    std::ostringstream message;
    message << "CUDA call failed: " << expression << "\n"
            << "  location: " << file << ':' << line << "\n"
            << "  reason:   " << cudaGetErrorString(status);
    throw std::runtime_error(message.str());
}

}  // namespace epstein

#define EPSTEIN_CUDA_CHECK(expression) \
    ::epstein::check_cuda((expression), #expression, __FILE__, __LINE__)
