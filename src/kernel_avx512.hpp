#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "layout.hpp"
#include "lut.hpp"
#include "topk.hpp"

namespace bandq::detail {

// Per-worker mutable SoA survivor buffer for Phase-A -> Phase-B dynamic survivor compaction.
struct DynSurvivorBuf {
    std::vector<float> base;
    std::vector<float> scale;
    std::vector<float> sum;
    std::vector<std::uint32_t> pos;

    void ensure(std::size_t cap) {
        if (base.size() < cap + 64) {
            const std::size_t n = std::max<std::size_t>(2048, cap + 64);
            base.resize(n);
            scale.resize(n);
            sum.resize(n);
            pos.resize(n);
        }
    }
};

// Scans one `PackedList` using AVX-512 VBMI + VNNI (`vpermb + vpdpbusd`):
//   - Phase A: Branchless 2-tile static 32-lane VBMI head scan with survivor compaction & L1 tail prefetch
//   - Phase B: Dynamic 16-lane (YMM) / 8-lane (XMM) in-register re-tiling over row-major `tail_codes`
//              with a register-resident single-tile fast path once `<= 16` survivors remain
void scan_list_avx512(const PackedList& list,
                      const CompiledLayout& layout,
                      const QueryLutWorkspace& ws,
                      float coarse_key,
                      TopKHeap& topk,
                      std::vector<std::uint64_t>* pending,
                      DynSurvivorBuf& sbuf) noexcept;

// Fast partial LUT dequantization rescore using precomputed `err_lut` across `head_codes` + row-major `tail_codes`.
float rescore_partial_avx512(const PackedList& list,
                             const CompiledLayout& layout,
                             const float* err_lut,
                             std::size_t row_in_list,
                             std::size_t rescore_rows,
                             float lower_bound_key,
                             float rescore_margin) noexcept;

// Exact full-row float LUT score of one candidate row in `list`.
float rescore_exact_avx512(const PackedList& list,
                           const CompiledLayout& layout,
                           const float* float_lut,
                           std::size_t row_in_list,
                           float coarse_key) noexcept;

}  // namespace bandq::detail
