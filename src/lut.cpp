#include "lut.hpp"

#include <immintrin.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <limits>

namespace bandq::detail {

namespace {

inline float round_up_f32(double v) noexcept {
    float f = static_cast<float>(v);
    if (static_cast<double>(f) < v) {
        std::uint32_t b = std::bit_cast<std::uint32_t>(f);
        if (f == 0.0f) b = 1;
        else if (f > 0.0f) ++b;
        else --b;
        f = std::bit_cast<float>(b);
    }
    return f;
}

}  // namespace

void build_query_lut_avx512(const CompiledLayout& layout,
                            const float* q,
                            QueryLutWorkspace& ws) noexcept {
    const std::size_t M = layout.num_rows;
    const float* weights = layout.transposed_weights.data();
    const float* probs_base = layout.row_probs.data();
    const std::uint32_t* scat = layout.scattered_coords.data();
    float* lut = ws.float_lut.data();

    for (std::size_t r = 0; r < M; ++r) {
        const CompiledRow& cr = layout.rows[r];
        const float* w_ptr = weights + cr.weights_offset;
        __m512 acc0 = _mm512_setzero_ps();
        __m512 acc1 = _mm512_setzero_ps();

        if (cr.contiguous) {
            const float* qp = q + cr.offset;
            std::uint32_t j = 0;
            for (; j + 2 <= cr.width; j += 2) {
                acc0 = _mm512_fmadd_ps(_mm512_set1_ps(qp[j]),     _mm512_load_ps(w_ptr + j * 16), acc0);
                acc1 = _mm512_fmadd_ps(_mm512_set1_ps(qp[j + 1]), _mm512_load_ps(w_ptr + (j + 1) * 16), acc1);
            }
            if (j < cr.width) {
                acc0 = _mm512_fmadd_ps(_mm512_set1_ps(qp[j]), _mm512_load_ps(w_ptr + j * 16), acc0);
            }
        } else {
            const std::uint32_t* cp = scat + cr.coords_offset;
            std::uint32_t j = 0;
            for (; j + 2 <= cr.width; j += 2) {
                acc0 = _mm512_fmadd_ps(_mm512_set1_ps(q[cp[j]]),     _mm512_load_ps(w_ptr + j * 16), acc0);
                acc1 = _mm512_fmadd_ps(_mm512_set1_ps(q[cp[j + 1]]), _mm512_load_ps(w_ptr + (j + 1) * 16), acc1);
            }
            if (j < cr.width) {
                acc0 = _mm512_fmadd_ps(_mm512_set1_ps(q[cp[j]]), _mm512_load_ps(w_ptr + j * 16), acc0);
            }
        }

        const __m512 vals = _mm512_add_ps(acc0, acc1);
        const __m512 probs = _mm512_load_ps(probs_base + r * 16);
        _mm512_store_ps(lut + r * 16, vals);

        // Compute exact empirical min, max, mean, and variance in ZMM registers in one pass!
        ws.row_mins[r] = _mm512_reduce_min_ps(vals);
        ws.row_maxs[r] = _mm512_reduce_max_ps(vals);
        const float mean = _mm512_reduce_add_ps(_mm512_mul_ps(vals, probs));
        const __m512 diff = _mm512_sub_ps(vals, _mm512_set1_ps(mean));
        ws.row_means[r] = mean;
        ws.row_vars[r] = _mm512_reduce_add_ps(_mm512_mul_ps(_mm512_mul_ps(diff, diff), probs));
    }

    for (std::size_t r = M; r < layout.padded_rows; ++r) {
        _mm512_store_ps(lut + r * 16, _mm512_setzero_ps());
    }
}

void quantize_stages_avx512(const CompiledLayout& layout,
                            const SearchOptions& options,
                            QueryLutWorkspace& ws) noexcept {
    const std::size_t M = layout.num_rows;
    const std::size_t pair_count = layout.pair_count;
    const float ratio = std::max(options.lut_span_ratio, 1.0f);
    const bool finite_prune = std::isfinite(options.prune_sigma);

    // 1. Determine `rescore_rows` (multiple of 4 across `head_codes` + row-major `tail_codes`).
    if (!options.refine_lut) {
        ws.rescore_rows = 0;
    } else if (options.refine_lut_fraction >= 1.0f) {
        ws.rescore_rows = layout.padded_rows;
    } else {
        const std::size_t raw_r = static_cast<std::size_t>(
            std::clamp(options.refine_lut_fraction, 0.0f, 1.0f) * static_cast<float>(M) + 0.5f);
        ws.rescore_rows = std::min(layout.padded_rows, (std::max<std::size_t>(raw_r, 4) + 3) & ~std::size_t{3});
    }

    // 2. Compute pair spans
    for (std::size_t p = 0; p < pair_count; ++p) {
        const std::size_t r0 = p * 2;
        const std::size_t r1 = r0 + 1;
        float sp = 0.0f;
        if (r0 < M) sp = std::max(sp, ws.row_maxs[r0] - ws.row_mins[r0]);
        if (r1 < M) sp = std::max(sp, ws.row_maxs[r1] - ws.row_mins[r1]);
        ws.pair_spans[p] = sp;
    }

    // 3. Stage boundaries from 1D Bellman-DP `ckpt_pairs` + `lut_span_ratio` dynamic-range splits.
    const std::uint32_t* ckpt_beg = layout.ckpt_pairs.data();
    std::size_t ckpt_cur = 0;
    const std::size_t ckpt_n = layout.ckpt_pairs.size();

    ws.stages.clear();
    float lo_sp = 0.0f;
    float hi_sp = 0.0f;
    bool open = false;
    std::size_t begin_p = 0;

    auto push_stage = [&](std::size_t b_p, std::size_t e_p) noexcept {
        ScanStage st;
        st.begin_pair = static_cast<std::uint32_t>(b_p);
        st.end_pair = static_cast<std::uint32_t>(e_p);
        ws.stages.push_back(st);
    };

    for (std::size_t p = 0; p < pair_count; ++p) {
        while (ckpt_cur < ckpt_n && ckpt_beg[ckpt_cur] < p) ++ckpt_cur;
        const bool is_dp_ckpt = finite_prune && (ckpt_cur < ckpt_n && ckpt_beg[ckpt_cur] == p);
        const bool force_here = (p > begin_p) && (p == layout.head_pairs || is_dp_ckpt);
        const float sp = ws.pair_spans[p];
        if (force_here || (sp > 0.0f && open && (p & 1U) == 0 &&
                           std::max(hi_sp, sp) > ratio * std::min(lo_sp, sp))) {
            push_stage(begin_p, p);
            open = false;
            begin_p = p;
        }
        if (sp > 0.0f) {
            if (!open) { lo_sp = hi_sp = sp; open = true; }
            else { lo_sp = std::min(lo_sp, sp); hi_sp = std::max(hi_sp, sp); }
        }
    }
    push_stage(begin_p, pair_count);

    // 4. Quantize each stage to `byte_lut` and populate `err_lut` simultaneously in ZMM registers.
    const float* flut = ws.float_lut.data();
    float* elut = ws.err_lut.data();
    std::uint8_t* blut = ws.byte_lut.data();
    const __m512 half = _mm512_set1_ps(0.5f);
    const __m512i zero_i = _mm512_setzero_si512();
    const __m512i max255 = _mm512_set1_epi32(255);

    const std::size_t S = ws.stages.size();
    double total_byte_var = 0.0;
    float offset_prefix = 0.0f;

    alignas(64) double stage_mean_buf[128];
    alignas(64) double stage_var_buf[128];
    alignas(64) double stage_shift_buf[128];
    alignas(64) double scanned_bvar_buf[128];
    std::vector<double> dyn_buf;
    double* st_mean  = S <= 128 ? stage_mean_buf   : (dyn_buf.resize(4 * S), dyn_buf.data());
    double* st_var   = S <= 128 ? stage_var_buf    : (dyn_buf.data() + S);
    double* st_shift = S <= 128 ? stage_shift_buf  : (dyn_buf.data() + 2 * S);
    double* sc_bvar  = S <= 128 ? scanned_bvar_buf : (dyn_buf.data() + 3 * S);

    double magnitude_sum = 0.0;
    for (std::size_t s = 0; s < S; ++s) {
        ScanStage& st = ws.stages[s];
        const std::size_t r_beg = static_cast<std::size_t>(st.begin_pair) * 2;
        const std::size_t r_end = static_cast<std::size_t>(st.end_pair) * 2;

        double off = 0.0;
        float widest = 0.0f;
        double span_sum = 0.0;
        double m_acc = 0.0;
        double v_acc = 0.0;
        double sh_acc = 0.0;
        std::size_t active_rows = 0;

        for (std::size_t r = r_beg; r < r_end; ++r) {
            if (r >= M) continue;
            const float lo = ws.row_mins[r];
            const float sp = ws.row_maxs[r] - lo;
            const double rv = std::max(0.0, static_cast<double>(ws.row_vars[r]));
            off += static_cast<double>(lo);
            widest = std::max(widest, sp);
            span_sum += static_cast<double>(sp);
            m_acc += static_cast<double>(ws.row_means[r]);
            v_acc += rv;
            sh_acc += static_cast<double>(layout.row_nn_corr[r]) * std::sqrt(rv);
            ++active_rows;
        }

        st.offset = static_cast<float>(off);
        offset_prefix += st.offset;
        st.offset_prefix = offset_prefix;
        st_mean[s] = m_acc;
        st_var[s] = v_acc;
        st_shift[s] = sh_acc;

        if (!(widest > 0.0f)) {
            std::memset(blut + r_beg * 16, 0, (r_end - r_beg) * 16);
            if (r_beg < ws.rescore_rows) {
                const std::size_t e_end = std::min(r_end, ws.rescore_rows);
                std::memset(elut + r_beg * 16, 0, (e_end - r_beg) * 16 * sizeof(float));
            }
            st.scale = 0.0f;
            st.max_value = st.offset;
        } else {
            float mult = 255.0f / widest;
            if (span_sum > 0.0) mult = std::min(mult, static_cast<float>(16777215.0 / span_sum));
            const float inv_mult = static_cast<float>(1.0 / static_cast<double>(mult));
            st.scale = inv_mult;

            const __m512 vmult = _mm512_set1_ps(mult);
            const __m512 vscale = _mm512_set1_ps(inv_mult);
            std::uint64_t max_int_sum = 0;

            for (std::size_t r = r_beg; r < r_end; ++r) {
                if (r >= M) {
                    _mm_storeu_si128(reinterpret_cast<__m128i*>(blut + r * 16), _mm_setzero_si128());
                    if (r < ws.rescore_rows) _mm512_store_ps(elut + r * 16, _mm512_setzero_ps());
                    continue;
                }
                const __m512 vals = _mm512_load_ps(flut + r * 16);
                const __m512 vmin = _mm512_set1_ps(ws.row_mins[r]);
                const __m512 scaled = _mm512_fmadd_ps(_mm512_sub_ps(vals, vmin), vmult, half);
                const __m512i q_i32 = _mm512_min_epi32(_mm512_max_epi32(_mm512_cvttps_epi32(scaled), zero_i), max255);
                _mm_storeu_si128(reinterpret_cast<__m128i*>(blut + r * 16), _mm512_cvtepi32_epi8(q_i32));
                max_int_sum += static_cast<std::uint64_t>(_mm512_reduce_max_epi32(q_i32));

                if (r < ws.rescore_rows) {
                    const __m512 approx = _mm512_fmadd_ps(_mm512_cvtepi32_ps(q_i32), vscale, vmin);
                    _mm512_store_ps(elut + r * 16, _mm512_sub_ps(vals, approx));
                }
            }

            const float prod = round_up_f32(static_cast<double>(max_int_sum) * static_cast<double>(inv_mult));
            st.max_value = round_up_f32(static_cast<double>(prod) + static_cast<double>(st.offset));
        }

        const double step = static_cast<double>(st.scale);
        total_byte_var += static_cast<double>(active_rows) * step * step * (1.0 / 12.0);
        sc_bvar[s] = total_byte_var;
        magnitude_sum += std::max(std::abs(static_cast<double>(st.offset)),
                                  std::abs(static_cast<double>(st.max_value)));
    }

    ws.rescore_margin = options.refine_lut
        ? options.refine_lut_sigma * static_cast<float>(std::sqrt(total_byte_var))
        : 0.0f;

    // 5. Backward pass: admissible `tail_max` + exact Law of Total Variance tail bound:
    //    - Cross-table covariance correlation `rho = (V_tot + V_tail - V_head) / (2 sqrt(V_tot V_tail))`
    //    - Conditional neighbour shift `max(sum_{r>=2p} c_r sqrt(v_r), z_mean * rho * sqrt(V_tail))`
    //    - Total conditional + prior neighbour variance `(1 + (z_var - 1) * rho^2) * V_tail + V_byte`
    double marg_var_tot = 0.0;
    for (std::size_t s = 0; s < S; ++s) marg_var_tot += st_var[s];
    const double V_tot = marg_var_tot * static_cast<double>(layout.tail_var_scale[0]);
    const double z_mean = static_cast<double>(layout.z_mean);
    const double z_var_minus_1 = static_cast<double>(layout.z_var) - 1.0;

    std::size_t n_ckpts = 0;
    std::size_t ck_idx = 0;
    for (std::size_t s = 0; s + 1 < S; ++s) {
        const std::uint32_t ep = ws.stages[s].end_pair;
        while (ck_idx < ckpt_n && ckpt_beg[ck_idx] < ep) ++ck_idx;
        const bool is_planned_ckpt = (ck_idx < ckpt_n && ckpt_beg[ck_idx] == ep);
        const bool ckpt = (pair_count > 16) &&
                          (ep == layout.head_pairs || (finite_prune && is_planned_ckpt));
        ws.stages[s].checkpoint = ckpt;
        if (ckpt) ++n_ckpts;
    }
    if (S > 0) ws.stages[S - 1].checkpoint = false;

    const double base_sig = finite_prune ? std::max(0.0, static_cast<double>(options.prune_sigma)) : 0.0;
    const double eff_sig = (finite_prune && base_sig > 0.0 && n_ckpts > 1)
        ? std::sqrt(base_sig * base_sig + 0.5 * std::log(static_cast<double>(n_ckpts)))
        : base_sig;

    constexpr double kUlp = 1.0 / static_cast<double>(1 << 22);
    const double byte_sig = options.refine_lut ? static_cast<double>(options.refine_lut_sigma) : 0.0;
    double tail_max_acc = 0.0;
    double tail_mean_acc = 0.0;
    double tail_marg_var = 0.0;
    double tail_shift_acc = 0.0;
    std::size_t rem_stages = 0;

    const std::size_t n_tail_blks = layout.tail_pairs / kTailBlockPairs;
    for (std::size_t s = S; s-- > 0;) {
        ScanStage& st = ws.stages[s];
        const double ulp_slack = static_cast<double>(rem_stages + n_tail_blks + 2) * kUlp * magnitude_sum;
        st.tail_max = round_up_f32(tail_max_acc + ulp_slack);

        double bound = static_cast<double>(st.tail_max) + byte_sig * std::sqrt(sc_bvar[s]);
        if (st.checkpoint && finite_prune && V_tot > 0.0) {
            const std::size_t p_end = std::min<std::size_t>(st.end_pair, pair_count);
            const double V_tail = tail_marg_var * static_cast<double>(layout.tail_var_scale[p_end]);
            const double V_head = std::max(0.0, marg_var_tot - tail_marg_var) * static_cast<double>(layout.head_var_scale[p_end]);
            const double denom = 2.0 * std::sqrt(std::max(1e-30, V_tot * V_tail));
            const double rho = (V_tail > 0.0) ? std::clamp((V_tot + V_tail - V_head) / denom, 0.0, 1.0) : 0.0;
            const double nn_shift = std::max(tail_shift_acc, z_mean * rho * std::sqrt(V_tail));
            const double nn_var = std::max(0.0, (1.0 + z_var_minus_1 * rho * rho) * V_tail) + sc_bvar[s];
            const double stat_bound = tail_mean_acc + nn_shift + eff_sig * std::sqrt(nn_var);
            bound = std::min(bound, stat_bound);
        }
        st.tail_bound = round_up_f32(bound);

        tail_max_acc += static_cast<double>(st.max_value);
        tail_mean_acc += st_mean[s];
        tail_marg_var += st_var[s];
        tail_shift_acc += st_shift[s];
        ++rem_stages;
    }

    // 6. Populate `tail_plan` for 16-pair dynamic re-tiling blocks (supports arbitrary `lut_span_ratio` splits).
    ws.tail_plan.resize(n_tail_blks);
    if (n_tail_blks > 0) {
        const std::size_t hp = layout.head_pairs;
        const ScanStage* stages = ws.stages.data();
        std::size_t s = 0;
        while (s < S && stages[s].end_pair <= hp) ++s;
        for (std::size_t b = 0; b < n_tail_blks; ++b) {
            const std::uint32_t blk_p = static_cast<std::uint32_t>(hp + b * kTailBlockPairs);
            const std::uint32_t blk_end = blk_p + static_cast<std::uint32_t>(kTailBlockPairs);
            TailBlkPlan& bp = ws.tail_plan[b];
            bp.blk_p = blk_p;
            bp.tp_off = static_cast<std::uint32_t>(b * kTailBlockPairs);
            bp.checkpoint = false;
            bp.tail_term = 0.0f;

            for (std::size_t g = 0; g < 8; ++g) {
                const std::uint32_t p = blk_p + static_cast<std::uint32_t>(2 * g);
                while (s < S && stages[s].end_pair <= p) ++s;
                bp.grp_scales[g] = (s < S) ? stages[s].scale : 0.0f;
            }
            bp.scale0 = bp.grp_scales[0];
            bp.single_stage = true;
            for (std::size_t g = 1; g < 8; ++g) {
                if (bp.grp_scales[g] != bp.scale0) {
                    bp.single_stage = false;
                    break;
                }
            }
            while (s < S && stages[s].end_pair < blk_end) ++s;
            if (s < S && stages[s].end_pair == blk_end && stages[s].checkpoint) {
                bp.checkpoint = true;
                bp.tail_term = stages[s].offset_prefix + stages[s].tail_bound;
            }
        }
    }
}

}  // namespace bandq::detail
