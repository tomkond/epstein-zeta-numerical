/**
 * @file constants.hpp
 * @brief Fundamental constants and integer aliases shared by the project.
 */
#pragma once

#include <cstdint>

namespace epstein {

using u32 = std::uint32_t;
using u64 = std::uint64_t;

/// A double-precision value of pi used consistently on host and device.
inline constexpr double kPi = 3.141592653589793238462643383279502884;

/// Maximum number of Euler--Maclaurin Bernoulli corrections supported.
inline constexpr int kMaxEulerMaclaurinTerms = 16;

/// Version number written into binary caches and arithmetic checkpoints.
inline constexpr u32 kCacheVersion = 4U;

}  // namespace epstein
