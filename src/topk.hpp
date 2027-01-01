#pragma once

#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

#include "bandq.hpp"

namespace bandq::detail {

struct Candidate {
    float key = std::numeric_limits<float>::infinity();
    VectorId id = kInvalidId;
};

// Bounded max-heap over order-preserving 64-bit `(ordered_float_bits << 32) | id`.
// Root `buf_[0]` is always the worst (largest) retained key = current pruning threshold.
// Slot `buf_[cap_]` is a zero sentinel so Floyd's branch-light sift-down never checks
// right-child bounds.
class TopKHeap {
public:
    TopKHeap() = default;
    TopKHeap(std::uint64_t* buf, std::size_t cap) noexcept : buf_(buf), cap_(cap) {
        buf_[cap_] = 0;
    }

    void clear() noexcept {
        size_ = 0;
        threshold_ = std::numeric_limits<float>::infinity();
        buf_[cap_] = 0;
    }

    [[gnu::always_inline]] void push(float key, VectorId id) noexcept {
        const std::uint64_t packed = pack(key, id);
        if (size_ < cap_) [[unlikely]] {
            buf_[size_] = packed;
            sift_up(size_);
            ++size_;
            if (size_ == cap_) threshold_ = unpack_key(buf_[0]);
            return;
        }
        if (packed < buf_[0]) {
            buf_[0] = packed;
            sift_down_zero();
            threshold_ = unpack_key(buf_[0]);
        }
    }

    [[gnu::always_inline]] float threshold() const noexcept { return threshold_; }
    [[gnu::always_inline]] std::size_t size() const noexcept { return size_; }
    [[gnu::always_inline]] std::size_t capacity() const noexcept { return cap_; }
    const std::uint64_t* raw() const noexcept { return buf_; }

    void sort_ascending() noexcept {
        std::sort(buf_, buf_ + size_);
    }

    [[gnu::always_inline]] static std::uint64_t pack(float key, VectorId id) noexcept {
        if (key == 0.0f) key = 0.0f;
        const std::uint32_t bits = std::bit_cast<std::uint32_t>(key);
        const std::uint32_t ord = (bits & 0x80000000U) ? ~bits : (bits | 0x80000000U);
        return (static_cast<std::uint64_t>(ord) << 32) | static_cast<std::uint64_t>(id);
    }

    [[gnu::always_inline]] static float unpack_key(std::uint64_t packed) noexcept {
        const std::uint32_t ord = static_cast<std::uint32_t>(packed >> 32);
        const std::uint32_t bits = (ord & 0x80000000U) ? (ord & 0x7fffffffU) : ~ord;
        return std::bit_cast<float>(bits);
    }

    [[gnu::always_inline]] static Candidate unpack(std::uint64_t packed) noexcept {
        return Candidate{unpack_key(packed), static_cast<VectorId>(packed & 0xffffffffULL)};
    }

private:
    void sift_up(std::size_t pos) noexcept {
        const std::uint64_t val = buf_[pos];
        while (pos > 0) {
            const std::size_t parent = (pos - 1) >> 1;
            if (val <= buf_[parent]) break;
            buf_[pos] = buf_[parent];
            pos = parent;
        }
        buf_[pos] = val;
    }

    void sift_down_zero() noexcept {
        const std::uint64_t val = buf_[0];
        std::size_t pos = 0;
        for (;;) {
            const std::size_t left = (pos << 1) + 1;
            if (left >= size_) break;
            const std::size_t larger = left + (buf_[left + 1] > buf_[left] ? 1U : 0U);
            buf_[pos] = buf_[larger];
            pos = larger;
        }
        while (pos > 0) {
            const std::size_t parent = (pos - 1) >> 1;
            if (val <= buf_[parent]) break;
            buf_[pos] = buf_[parent];
            pos = parent;
        }
        buf_[pos] = val;
    }

    std::uint64_t* buf_ = nullptr;
    std::size_t cap_ = 0;
    std::size_t size_ = 0;
    float threshold_ = std::numeric_limits<float>::infinity();
};

}  // namespace bandq::detail
