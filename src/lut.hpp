#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include "bandq.hpp"
#include "layout.hpp"

namespace bandq::detail {

struct ScanStage {
    std::uint32_t begin_pair = 0;
    std::uint32_t end_pair = 0;
    float scale = 0.0f;
    float offset = 0.0f;
    float offset_prefix = 0.0f;
    float max_value = 0.0f;
    float tail_max = 0.0f;
    float tail_bound = 0.0f;
    bool checkpoint = false;
};

struct TailBlkPlan {
    std::uint32_t blk_p = 0;
    std::uint32_t tp_off = 0;
    bool single_stage = true;
    bool checkpoint = false;
    float scale0 = 0.0f;
    float tail_term = 0.0f;
    float grp_scales[8]{};
};

struct QueryLutWorkspace {
    AlignedBuffer<float> float_lut;       // [padded_rows * 16]
    AlignedBuffer<float> err_lut;         // [padded_rows * 16]: exact float residual `lut - (byte*scale + min)`
    AlignedBuffer<std::uint8_t> byte_lut; // [padded_rows * 16]
    std::vector<float> row_mins;          // [num_rows]
    std::vector<float> row_maxs;          // [num_rows]
    std::vector<float> row_means;         // [num_rows]
    std::vector<float> row_vars;          // [num_rows]
    std::vector<float> pair_spans;        // [pair_count]
    std::vector<ScanStage> stages;
    std::vector<TailBlkPlan> tail_plan;   // [tail_pairs / 16] precomputed 16-pair dynamic block plans
    float rescore_margin = 0.0f;          // `refine_lut_sigma * sqrt(sum_m step_m^2 / 12)`
    std::size_t rescore_rows = 0;

    void init(const CompiledLayout& layout) {
        float_lut.resize(layout.padded_rows * kCodewords);
        err_lut.resize(layout.padded_rows * kCodewords);
        byte_lut.resize(layout.padded_rows * kCodewords);
        row_mins.resize(layout.num_rows);
        row_maxs.resize(layout.num_rows);
        row_means.resize(layout.num_rows);
        row_vars.resize(layout.num_rows);
        pair_spans.resize(layout.pair_count);
        stages.reserve(48);
        tail_plan.resize(layout.tail_pairs / kTailBlockPairs);
    }
};

// Builds `float_lut` AND computes per-row `(min, max, mean, var)` in ZMM registers in ONE single pass!
void build_query_lut_avx512(const CompiledLayout& layout,
                            const float* centred_rot_query,
                            QueryLutWorkspace& ws) noexcept;

// Partitions rows into even-pair span-adaptive stages, quantizes to `byte_lut`, simultaneously
// populates `err_lut` for zero-dequantization rescoring, and sets training-free tail bounds.
void quantize_stages_avx512(const CompiledLayout& layout,
                            const SearchOptions& options,
                            QueryLutWorkspace& ws) noexcept;

}  // namespace bandq::detail
