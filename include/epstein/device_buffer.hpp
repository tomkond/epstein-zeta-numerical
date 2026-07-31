/**
 * @file device_buffer.hpp
 * @brief A small move-only RAII wrapper for CUDA device allocations.
 */
#pragma once

#include "epstein/cuda_check.hpp"

#include <cstddef>
#include <utility>

namespace epstein {

/**
 * Own a contiguous CUDA device allocation.
 *
 * The class deliberately exposes only the operations needed by this project:
 * allocation, release, access to the raw pointer, and move semantics.  It
 * prevents the repeated cudaMalloc/cudaFree boilerplate that otherwise hides
 * the mathematical structure of the numerical code.
 */
template <typename T>
class DeviceBuffer {
public:
    /// Construct an empty device buffer.
    DeviceBuffer() = default;

    /// Allocate storage for @p count values.
    explicit DeviceBuffer(std::size_t count) {
        allocate(count);
    }

    /// Release the owned CUDA allocation.
    ~DeviceBuffer() {
        reset();
    }

    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;

    /// Move an allocation from another buffer.
    DeviceBuffer(DeviceBuffer&& other) noexcept {
        swap(other);
    }

    /// Replace this allocation by an allocation moved from another buffer.
    DeviceBuffer& operator=(DeviceBuffer&& other) noexcept {
        if (this != &other) {
            reset();
            swap(other);
        }
        return *this;
    }

    /**
     * Allocate storage for @p count values, replacing any current allocation.
     */
    void allocate(std::size_t count) {
        reset();
        if (count == 0U) {
            return;
        }
        EPSTEIN_CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&pointer_), count * sizeof(T)));
        size_ = count;
    }

    /// Release the current allocation and return to the empty state.
    void reset() noexcept {
        if (pointer_ != nullptr) {
            cudaFree(pointer_);
        }
        pointer_ = nullptr;
        size_ = 0U;
    }

    /// Return the mutable raw CUDA pointer.
    [[nodiscard]] T* data() noexcept {
        return pointer_;
    }

    /// Return the const raw CUDA pointer.
    [[nodiscard]] const T* data() const noexcept {
        return pointer_;
    }

    /// Return the number of allocated values.
    [[nodiscard]] std::size_t size() const noexcept {
        return size_;
    }

    /// Return whether the buffer owns no allocation.
    [[nodiscard]] bool empty() const noexcept {
        return pointer_ == nullptr;
    }

    /// Exchange allocations with another buffer.
    void swap(DeviceBuffer& other) noexcept {
        std::swap(pointer_, other.pointer_);
        std::swap(size_, other.size_);
    }

private:
    T* pointer_ = nullptr;
    std::size_t size_ = 0U;
};

}  // namespace epstein
