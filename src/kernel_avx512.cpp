#include "kernel_avx512.hpp"

#include <immintrin.h>

#include <algorithm>
#include <cmath>
#include <limits>

namespace bandq::detail {

namespace {

alignas(64) constexpr std::uint8_t kRowBias[64] = {
    0, 16, 32, 48, 0, 16, 32, 48, 0, 16, 32, 48, 0, 16, 32, 48,
    0, 16, 32, 48, 0, 16, 32, 48, 0, 16, 32, 48, 0, 16, 32, 48,
    0, 16, 32, 48, 0, 16, 32, 48, 0, 16, 32, 48, 0, 16, 32, 48,
    0, 16, 32, 48, 0, 16, 32, 48, 0, 16, 32, 48, 0, 16, 32, 48,
};

alignas(64) constexpr std::uint32_t kLanes0_15[16]  = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15};
alignas(64) constexpr std::uint32_t kLanes16_31[16] = {16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31};

struct VbmiConsts {
    __m512i row_bias;
    __m512i ones;
    __m512i nibble_mask;
};

[[gnu::always_inline]] inline VbmiConsts make_vbmi_consts() noexcept {
    return VbmiConsts{
        _mm512_load_si512(reinterpret_cast<const __m512i*>(kRowBias)),
        _mm512_set1_epi8(1),
        _mm512_set1_epi8(0x0f),
    };
}

// Evaluates 4 rows (2 pairs = 64B of codes) for 1 static tile (32 lanes) via VBMI `vpermb` + VNNI `vpdpbusd`.
[[gnu::always_inline]] inline void accum_group_1tile(__m512i tbl, const std::uint8_t* codes,
                                                     const VbmiConsts& c,
                                                     __m512i& acc_lo, __m512i& acc_hi) noexcept {
    const __m512i pk = _mm512_load_si512(reinterpret_cast<const __m512i*>(codes));
    const __m512i idx_lo = _mm512_ternarylogic_epi32(pk, c.nibble_mask, c.row_bias, 0xEA);
    const __m512i idx_hi = _mm512_ternarylogic_epi32(_mm512_srli_epi16(pk, 4), c.nibble_mask, c.row_bias, 0xEA);
    acc_lo = _mm512_dpbusd_epi32(acc_lo, _mm512_permutexvar_epi8(idx_lo, tbl), c.ones);
    acc_hi = _mm512_dpbusd_epi32(acc_hi, _mm512_permutexvar_epi8(idx_hi, tbl), c.ones);
}

// Branchless 2-tile lockstep evaluation: shares `tbl` load across 64 vectors with ZERO branches.
[[gnu::always_inline]] inline void accum_group_2tile(__m512i tbl,
                                                     const std::uint8_t* codes0,
                                                     const std::uint8_t* codes1,
                                                     const VbmiConsts& c,
                                                     __m512i& acc0_lo, __m512i& acc0_hi,
                                                     __m512i& acc1_lo, __m512i& acc1_hi) noexcept {
    accum_group_1tile(tbl, codes0, c, acc0_lo, acc0_hi);
    accum_group_1tile(tbl, codes1, c, acc1_lo, acc1_hi);
}

// 1-lane 8x8 uint16_t transpose in 128-bit XMM registers (8 vectors x 8 groups = 32 tables = 16 pairs):
// Zero cross-lane Port-5 inserts (`vinserti128`) and executes `vpunpck*` across Ports 1 & 5.
[[gnu::always_inline]] inline void transpose_8x8_epi16(const __m128i R[8], __m128i Out[8]) noexcept {
    const __m128i t0 = _mm_unpacklo_epi16(R[0], R[1]);
    const __m128i t1 = _mm_unpackhi_epi16(R[0], R[1]);
    const __m128i t2 = _mm_unpacklo_epi16(R[2], R[3]);
    const __m128i t3 = _mm_unpackhi_epi16(R[2], R[3]);
    const __m128i t4 = _mm_unpacklo_epi16(R[4], R[5]);
    const __m128i t5 = _mm_unpackhi_epi16(R[4], R[5]);
    const __m128i t6 = _mm_unpacklo_epi16(R[6], R[7]);
    const __m128i t7 = _mm_unpackhi_epi16(R[6], R[7]);

    const __m128i u0 = _mm_unpacklo_epi32(t0, t2);
    const __m128i u1 = _mm_unpackhi_epi32(t0, t2);
    const __m128i u2 = _mm_unpacklo_epi32(t1, t3);
    const __m128i u3 = _mm_unpackhi_epi32(t1, t3);
    const __m128i u4 = _mm_unpacklo_epi32(t4, t6);
    const __m128i u5 = _mm_unpackhi_epi32(t4, t6);
    const __m128i u6 = _mm_unpacklo_epi32(t5, t7);
    const __m128i u7 = _mm_unpackhi_epi32(t5, t7);

    Out[0] = _mm_unpacklo_epi64(u0, u4);
    Out[1] = _mm_unpackhi_epi64(u0, u4);
    Out[2] = _mm_unpacklo_epi64(u1, u5);
    Out[3] = _mm_unpackhi_epi64(u1, u5);
    Out[4] = _mm_unpacklo_epi64(u2, u6);
    Out[5] = _mm_unpackhi_epi64(u2, u6);
    Out[6] = _mm_unpacklo_epi64(u3, u7);
    Out[7] = _mm_unpackhi_epi64(u3, u7);
}

// 2-lane simultaneous 8x8 uint16_t transpose in 256-bit YMM registers (16 vectors x 8 groups):
// Distributes `vpunpck* ymm` across Ports 1 & 5 on Ice Lake, avoiding 512-bit Port-5 saturation.
[[gnu::always_inline]] inline void transpose_16x8_epi16(const __m256i R[8], __m256i Out[8]) noexcept {
    const __m256i t0 = _mm256_unpacklo_epi16(R[0], R[1]);
    const __m256i t1 = _mm256_unpackhi_epi16(R[0], R[1]);
    const __m256i t2 = _mm256_unpacklo_epi16(R[2], R[3]);
    const __m256i t3 = _mm256_unpackhi_epi16(R[2], R[3]);
    const __m256i t4 = _mm256_unpacklo_epi16(R[4], R[5]);
    const __m256i t5 = _mm256_unpackhi_epi16(R[4], R[5]);
    const __m256i t6 = _mm256_unpacklo_epi16(R[6], R[7]);
    const __m256i t7 = _mm256_unpackhi_epi16(R[6], R[7]);

    const __m256i u0 = _mm256_unpacklo_epi32(t0, t2);
    const __m256i u1 = _mm256_unpackhi_epi32(t0, t2);
    const __m256i u2 = _mm256_unpacklo_epi32(t1, t3);
    const __m256i u3 = _mm256_unpackhi_epi32(t1, t3);
    const __m256i u4 = _mm256_unpacklo_epi32(t4, t6);
    const __m256i u5 = _mm256_unpackhi_epi32(t4, t6);
    const __m256i u6 = _mm256_unpacklo_epi32(t5, t7);
    const __m256i u7 = _mm256_unpackhi_epi32(t5, t7);

    Out[0] = _mm256_unpacklo_epi64(u0, u4);
    Out[1] = _mm256_unpackhi_epi64(u0, u4);
    Out[2] = _mm256_unpacklo_epi64(u1, u5);
    Out[3] = _mm256_unpackhi_epi64(u1, u5);
    Out[4] = _mm256_unpacklo_epi64(u2, u6);
    Out[5] = _mm256_unpackhi_epi64(u2, u6);
    Out[6] = _mm256_unpacklo_epi64(u3, u7);
    Out[7] = _mm256_unpackhi_epi64(u3, u7);
}

[[gnu::always_inline]] inline void accum_dyn_lanes(__m256i g16, __m512i tbl, const VbmiConsts& c, __m512i& acc) noexcept {
    const __m512i z = _mm512_cvtepu8_epi16(g16);
    const __m512i s = _mm512_or_si512(z, _mm512_slli_epi16(z, 4));
    const __m512i idx = _mm512_ternarylogic_epi32(s, c.nibble_mask, c.row_bias, 0xEA);
    acc = _mm512_dpbusd_epi32(acc, _mm512_permutexvar_epi8(idx, tbl), c.ones);
}

[[gnu::always_inline]] inline void accum_dyn_lanes(__m128i g8, __m512i tbl, const VbmiConsts& c, __m512i& acc) noexcept {
    const __m256i z = _mm256_cvtepu8_epi16(g8);
    const __m256i s = _mm256_or_si256(z, _mm256_slli_epi16(z, 4));
    const __m512i idx = _mm512_ternarylogic_epi32(_mm512_zextsi256_si512(s), c.nibble_mask, c.row_bias, 0xEA);
    acc = _mm512_dpbusd_epi32(acc, _mm512_permutexvar_epi8(idx, tbl), c.ones);
}

template <class VecT>
[[gnu::always_inline]] inline void accum_transposed_groups(
    const VecT G[8], const TailBlkPlan& bp, const std::uint8_t* blut,
    const VbmiConsts& c, __m512& sum_lo) noexcept {
    if (bp.single_stage) {
        __m512i acc = _mm512_setzero_si512();
        for (std::size_t g = 0; g < 8; ++g) {
            const __m512i tbl = _mm512_load_si512(reinterpret_cast<const __m512i*>(blut + (bp.blk_p + 2 * g) * 32));
            accum_dyn_lanes(G[g], tbl, c, acc);
        }
        sum_lo = _mm512_fmadd_ps(_mm512_cvtepi32_ps(acc), _mm512_set1_ps(bp.scale0), sum_lo);
    } else {
        for (std::size_t g = 0; g < 8; ++g) {
            __m512i acc = _mm512_setzero_si512();
            const __m512i tbl = _mm512_load_si512(reinterpret_cast<const __m512i*>(blut + (bp.blk_p + 2 * g) * 32));
            accum_dyn_lanes(G[g], tbl, c, acc);
            sum_lo = _mm512_fmadd_ps(_mm512_cvtepi32_ps(acc), _mm512_set1_ps(bp.grp_scales[g]), sum_lo);
        }
    }
}

[[gnu::always_inline]] inline void accum_blk_16lanes(
    const std::uint8_t* tail_base, std::size_t tail_pairs,
    const std::uint32_t* pos_ptr, std::size_t cnt,
    const TailBlkPlan& bp, const std::uint8_t* blut,
    const VbmiConsts& c, __m512& sum_lo) noexcept {
    if (cnt <= 8) {
        __m128i R8[8], G8[8];
        for (std::size_t r = 0; r < 8; ++r) {
            R8[r] = _mm_loadu_si128(reinterpret_cast<const __m128i*>(
                tail_base + pos_ptr[r] * tail_pairs + bp.tp_off));
        }
        transpose_8x8_epi16(R8, G8);
        accum_transposed_groups(G8, bp, blut, c, sum_lo);
    } else {
        __m256i R[8], G[8];
        for (std::size_t r = 0; r < 8; ++r) {
            const __m128i lo = _mm_loadu_si128(reinterpret_cast<const __m128i*>(
                tail_base + pos_ptr[r] * tail_pairs + bp.tp_off));
            const __m128i hi = _mm_loadu_si128(reinterpret_cast<const __m128i*>(
                tail_base + pos_ptr[r + 8] * tail_pairs + bp.tp_off));
            R[r] = _mm256_inserti128_si256(_mm256_castsi128_si256(lo), hi, 1);
        }
        transpose_16x8_epi16(R, G);
        accum_transposed_groups(G, bp, blut, c, sum_lo);
    }
}

[[gnu::always_inline]] inline std::uint32_t compute_live_mask(__m512 sum_lo, __m512 sum_hi,
                                                              __m512 base_lo, __m512 base_hi,
                                                              __m512 scale_lo, __m512 scale_hi,
                                                              float tail_term,
                                                              float thresh) noexcept {
    if (!std::isfinite(thresh)) return 0xffffffffU;
    const __m512 vtail = _mm512_set1_ps(tail_term);
    const __m512 vthr = _mm512_set1_ps(thresh);
    const __m512 b_lo = _mm512_fmadd_ps(scale_lo, _mm512_add_ps(sum_lo, vtail), base_lo);
    const __m512 b_hi = _mm512_fmadd_ps(scale_hi, _mm512_add_ps(sum_hi, vtail), base_hi);
    const std::uint32_t m_lo = static_cast<std::uint32_t>(_mm512_cmp_ps_mask(b_lo, vthr, _CMP_LE_OQ));
    const std::uint32_t m_hi = static_cast<std::uint32_t>(_mm512_cmp_ps_mask(b_hi, vthr, _CMP_LE_OQ));
    return m_lo | (m_hi << 16);
}

__attribute__((noinline)) void push_surviving_lanes(__m512 lower_lo, __m512 lower_hi,
                                                    std::uint32_t mask,
                                                    __m512 base_lo, __m512 base_hi,
                                                    __m512 scale_lo, __m512 scale_hi,
                                                    __m512 sum_lo, __m512 sum_hi,
                                                    __m512 vminus,
                                                    std::uint32_t tile_slot_base,
                                                    TopKHeap& topk,
                                                    std::vector<std::uint64_t>* pending) noexcept {
    alignas(64) float lower[kTileSize];
    alignas(64) float upper[kTileSize];
    _mm512_store_ps(lower, lower_lo);
    _mm512_store_ps(lower + 16, lower_hi);

    if (pending) {
        const __m512 up_lo = _mm512_fmadd_ps(scale_lo, _mm512_add_ps(sum_lo, vminus), base_lo);
        const __m512 up_hi = _mm512_fmadd_ps(scale_hi, _mm512_add_ps(sum_hi, vminus), base_hi);
        _mm512_store_ps(upper, up_lo);
        _mm512_store_ps(upper + 16, up_hi);
        while (mask != 0) {
            const unsigned lane = static_cast<unsigned>(__builtin_ctz(mask));
            mask &= mask - 1;
            const std::uint32_t slot = tile_slot_base + lane;
            topk.push(upper[lane], slot);
            if (lower[lane] <= topk.threshold()) {
                pending->push_back(TopKHeap::pack(lower[lane], slot));
            }
        }
    } else {
        while (mask != 0) {
            const unsigned lane = static_cast<unsigned>(__builtin_ctz(mask));
            mask &= mask - 1;
            topk.push(lower[lane], tile_slot_base + lane);
        }
    }
}

[[gnu::always_inline]] inline void finalize_tile(std::uint32_t live_mask,
                                                 __m512 base_lo, __m512 base_hi,
                                                 __m512 scale_lo, __m512 scale_hi,
                                                 __m512 sum_lo, __m512 sum_hi,
                                                 __m512 vplus, __m512 vminus,
                                                 std::uint32_t tile_slot_base,
                                                 TopKHeap& topk,
                                                 std::vector<std::uint64_t>* pending) noexcept {
    if (live_mask == 0) return;
    const __m512 lower_lo = _mm512_fmadd_ps(scale_lo, _mm512_add_ps(sum_lo, vplus), base_lo);
    const __m512 lower_hi = _mm512_fmadd_ps(scale_hi, _mm512_add_ps(sum_hi, vplus), base_hi);
    const __m512 vthr = _mm512_set1_ps(topk.threshold());
    const __m512 vinf = _mm512_set1_ps(std::numeric_limits<float>::infinity());

    std::uint32_t m_lo = static_cast<std::uint32_t>(_mm512_cmp_ps_mask(lower_lo, vthr, _CMP_LE_OQ)) &
                         static_cast<std::uint32_t>(_mm512_cmp_ps_mask(lower_lo, vinf, _CMP_LT_OQ));
    std::uint32_t m_hi = static_cast<std::uint32_t>(_mm512_cmp_ps_mask(lower_hi, vthr, _CMP_LE_OQ)) &
                         static_cast<std::uint32_t>(_mm512_cmp_ps_mask(lower_hi, vinf, _CMP_LT_OQ));
    const std::uint32_t hit_mask = (m_lo | (m_hi << 16)) & live_mask;
    if (hit_mask == 0) [[likely]] return;

    push_surviving_lanes(lower_lo, lower_hi, hit_mask, base_lo, base_hi, scale_lo, scale_hi,
                         sum_lo, sum_hi, vminus, tile_slot_base, topk, pending);
}

[[gnu::always_inline]] inline void emit_hits_16lanes(__mmask16 hit,
                                                     __m512 low_lo,
                                                     __m512 base_lo,
                                                     __m512 scale_lo,
                                                     __m512 sum_lo,
                                                     __m512 vminus,
                                                     std::uint32_t list_slot_base,
                                                     const std::uint32_t* pos16,
                                                     TopKHeap& topk,
                                                     std::vector<std::uint64_t>* pending) noexcept {
    alignas(64) float lower[16];
    _mm512_store_ps(lower, low_lo);
    unsigned m = static_cast<unsigned>(hit);
    if (pending) {
        alignas(64) float upper[16];
        _mm512_store_ps(upper, _mm512_fmadd_ps(scale_lo, _mm512_add_ps(sum_lo, vminus), base_lo));
        while (m != 0) {
            const unsigned l = static_cast<unsigned>(__builtin_ctz(m));
            m &= m - 1;
            const std::uint32_t sl = list_slot_base + pos16[l];
            topk.push(upper[l], sl);
            if (lower[l] <= topk.threshold()) pending->push_back(TopKHeap::pack(lower[l], sl));
        }
    } else {
        while (m != 0) {
            const unsigned l = static_cast<unsigned>(__builtin_ctz(m));
            m &= m - 1;
            topk.push(lower[l], list_slot_base + pos16[l]);
        }
    }
}

// Unified static 32-lane VBMI head scanner across tiles `[t_beg, t_end)` over `num_stages` stages;
// invokes `on_tile(ti, mask, base_lo, base_hi, scale_lo, scale_hi, sum_lo, sum_hi)` per tile.
template <class TileFn>
[[gnu::always_inline]] inline void scan_head_tiles_avx512(
    const PackedList& list,
    std::size_t head_stride,
    const std::uint8_t* blut,
    const ScanStage* stages,
    std::size_t num_stages,
    const VbmiConsts& c,
    __m512 vcoarse,
    TopKHeap& topk,
    std::size_t t_beg,
    std::size_t t_end,
    TileFn&& on_tile) noexcept {
    const std::size_t tile_count = list.tile_count;
    std::size_t t = t_beg;
    for (; t + 2 <= t_end; t += 2) {
        const std::uint8_t* codes0 = list.head_codes.data() + t * head_stride;
        const std::uint8_t* codes1 = codes0 + head_stride;
        const std::uint8_t* ahead0 = (t + 2 < tile_count) ? (codes0 + 2 * head_stride) : codes0;
        const std::uint8_t* ahead1 = (t + 3 < tile_count) ? (codes0 + 3 * head_stride) : ahead0;
        if (t + 2 < tile_count) {
            _mm_prefetch(reinterpret_cast<const char*>(&list.meta[t + 2]), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(&list.meta[t + 2]) + 128, _MM_HINT_T0);
        }

        const TileMeta& m0 = list.meta[t];
        const TileMeta& m1 = list.meta[t + 1];
        const __m512 base0_lo = _mm512_add_ps(vcoarse, _mm512_load_ps(m0.add));
        const __m512 base0_hi = _mm512_add_ps(vcoarse, _mm512_load_ps(m0.add + 16));
        const __m512 scale0_lo = _mm512_load_ps(m0.scale), scale0_hi = _mm512_load_ps(m0.scale + 16);
        const __m512 base1_lo = _mm512_add_ps(vcoarse, _mm512_load_ps(m1.add));
        const __m512 base1_hi = _mm512_add_ps(vcoarse, _mm512_load_ps(m1.add + 16));
        const __m512 scale1_lo = _mm512_load_ps(m1.scale), scale1_hi = _mm512_load_ps(m1.scale + 16);

        __m512 sum0_lo = _mm512_setzero_ps(), sum0_hi = _mm512_setzero_ps();
        __m512 sum1_lo = _mm512_setzero_ps(), sum1_hi = _mm512_setzero_ps();
        std::uint32_t mask0 = 0xffffffffU, mask1 = 0xffffffffU;

        for (std::size_t s = 0; s < num_stages && (mask0 | mask1) != 0; ++s) {
            const ScanStage& st = stages[s];
            const __m512 vscale = _mm512_set1_ps(st.scale);
            if (mask0 != 0 && mask1 != 0) {
                __m512i a0_lo = _mm512_setzero_si512(), a0_hi = _mm512_setzero_si512();
                __m512i a1_lo = _mm512_setzero_si512(), a1_hi = _mm512_setzero_si512();
                for (std::size_t p = st.begin_pair; p < st.end_pair; p += 2) {
                    const std::size_t off = p * kTileSize;
                    _mm_prefetch(reinterpret_cast<const char*>(ahead0 + off), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char*>(ahead1 + off), _MM_HINT_T0);
                    const __m512i tbl = _mm512_load_si512(reinterpret_cast<const __m512i*>(blut + p * 32));
                    accum_group_2tile(tbl, codes0 + off, codes1 + off, c, a0_lo, a0_hi, a1_lo, a1_hi);
                }
                sum0_lo = _mm512_fmadd_ps(_mm512_cvtepi32_ps(a0_lo), vscale, sum0_lo);
                sum0_hi = _mm512_fmadd_ps(_mm512_cvtepi32_ps(a0_hi), vscale, sum0_hi);
                sum1_lo = _mm512_fmadd_ps(_mm512_cvtepi32_ps(a1_lo), vscale, sum1_lo);
                sum1_hi = _mm512_fmadd_ps(_mm512_cvtepi32_ps(a1_hi), vscale, sum1_hi);
            } else if (mask0 != 0) {
                __m512i a0_lo = _mm512_setzero_si512(), a0_hi = _mm512_setzero_si512();
                for (std::size_t p = st.begin_pair; p < st.end_pair; p += 2) {
                    const std::size_t off = p * kTileSize;
                    _mm_prefetch(reinterpret_cast<const char*>(ahead0 + off), _MM_HINT_T0);
                    const __m512i tbl = _mm512_load_si512(reinterpret_cast<const __m512i*>(blut + p * 32));
                    accum_group_1tile(tbl, codes0 + off, c, a0_lo, a0_hi);
                }
                sum0_lo = _mm512_fmadd_ps(_mm512_cvtepi32_ps(a0_lo), vscale, sum0_lo);
                sum0_hi = _mm512_fmadd_ps(_mm512_cvtepi32_ps(a0_hi), vscale, sum0_hi);
            } else {
                __m512i a1_lo = _mm512_setzero_si512(), a1_hi = _mm512_setzero_si512();
                for (std::size_t p = st.begin_pair; p < st.end_pair; p += 2) {
                    const std::size_t off = p * kTileSize;
                    _mm_prefetch(reinterpret_cast<const char*>(ahead1 + off), _MM_HINT_T0);
                    const __m512i tbl = _mm512_load_si512(reinterpret_cast<const __m512i*>(blut + p * 32));
                    accum_group_1tile(tbl, codes1 + off, c, a1_lo, a1_hi);
                }
                sum1_lo = _mm512_fmadd_ps(_mm512_cvtepi32_ps(a1_lo), vscale, sum1_lo);
                sum1_hi = _mm512_fmadd_ps(_mm512_cvtepi32_ps(a1_hi), vscale, sum1_hi);
            }

            if (st.checkpoint) {
                const float tt = st.offset_prefix + st.tail_bound, thr = topk.threshold();
                if (mask0) mask0 &= compute_live_mask(sum0_lo, sum0_hi, base0_lo, base0_hi, scale0_lo, scale0_hi, tt, thr);
                if (mask1) mask1 &= compute_live_mask(sum1_lo, sum1_hi, base1_lo, base1_hi, scale1_lo, scale1_hi, tt, thr);
            }
        }

        on_tile(t,     mask0, base0_lo, base0_hi, scale0_lo, scale0_hi, sum0_lo, sum0_hi);
        on_tile(t + 1, mask1, base1_lo, base1_hi, scale1_lo, scale1_hi, sum1_lo, sum1_hi);
    }

    if (t < t_end) {
        const std::uint8_t* codes0 = list.head_codes.data() + t * head_stride;
        const TileMeta& m0 = list.meta[t];
        const __m512 base0_lo = _mm512_add_ps(vcoarse, _mm512_load_ps(m0.add));
        const __m512 base0_hi = _mm512_add_ps(vcoarse, _mm512_load_ps(m0.add + 16));
        const __m512 scale0_lo = _mm512_load_ps(m0.scale), scale0_hi = _mm512_load_ps(m0.scale + 16);
        __m512 sum0_lo = _mm512_setzero_ps(), sum0_hi = _mm512_setzero_ps();
        std::uint32_t mask0 = 0xffffffffU;

        for (std::size_t s = 0; s < num_stages && mask0 != 0; ++s) {
            const ScanStage& st = stages[s];
            __m512i a0_lo = _mm512_setzero_si512(), a0_hi = _mm512_setzero_si512();
            for (std::size_t p = st.begin_pair; p < st.end_pair; p += 2) {
                const __m512i tbl = _mm512_load_si512(reinterpret_cast<const __m512i*>(blut + p * 32));
                accum_group_1tile(tbl, codes0 + p * kTileSize, c, a0_lo, a0_hi);
            }
            const __m512 vscale = _mm512_set1_ps(st.scale);
            sum0_lo = _mm512_fmadd_ps(_mm512_cvtepi32_ps(a0_lo), vscale, sum0_lo);
            sum0_hi = _mm512_fmadd_ps(_mm512_cvtepi32_ps(a0_hi), vscale, sum0_hi);
            if (st.checkpoint) {
                mask0 &= compute_live_mask(sum0_lo, sum0_hi, base0_lo, base0_hi, scale0_lo, scale0_hi,
                                           st.offset_prefix + st.tail_bound, topk.threshold());
            }
        }
        on_tile(t, mask0, base0_lo, base0_hi, scale0_lo, scale0_hi, sum0_lo, sum0_hi);
    }
}

}  // namespace

void scan_list_avx512(const PackedList& list,
                      const CompiledLayout& layout,
                      const QueryLutWorkspace& ws,
                      float coarse_key,
                      TopKHeap& topk,
                      std::vector<std::uint64_t>* pending,
                      DynSurvivorBuf& sbuf) noexcept {
    const std::size_t tile_count = list.tile_count;
    if (tile_count == 0) return;

    const std::size_t head_pairs = layout.head_pairs;
    const std::size_t tail_pairs = layout.tail_pairs;
    const std::size_t head_stride = head_pairs * kTileSize;
    const std::uint8_t* blut = ws.byte_lut.data();
    const ScanStage* stages = ws.stages.data();
    const std::size_t S = ws.stages.size();

    const VbmiConsts c = make_vbmi_consts();
    const __m512 vcoarse = _mm512_set1_ps(coarse_key);
    const float offset_total = S > 0 ? stages[S - 1].offset_prefix : 0.0f;
    const __m512 vplus = _mm512_set1_ps(offset_total + ws.rescore_margin);
    const __m512 vminus = _mm512_set1_ps(offset_total - ws.rescore_margin);

    const unsigned tail_rem = static_cast<unsigned>(list.real_size & (kTileSize - 1));
    const std::uint32_t last_tile_mask = (tail_rem == 0) ? 0xffffffffU : ((1U << tail_rem) - 1U);

    if (tail_pairs == 0) {
        scan_head_tiles_avx512(list, head_stride, blut, stages, S, c, vcoarse, topk, 0, tile_count,
            [&](std::size_t ti, std::uint32_t mask,
                __m512 b_lo, __m512 b_hi, __m512 sc_lo, __m512 sc_hi, __m512 sm_lo, __m512 sm_hi) {
                if (ti + 1 == tile_count) mask &= last_tile_mask;
                finalize_tile(mask, b_lo, b_hi, sc_lo, sc_hi, sm_lo, sm_hi, vplus, vminus,
                              list.slot_base + static_cast<std::uint32_t>(ti * kTileSize), topk, pending);
            });
        return;
    }

    const std::uint8_t* tail_base = list.tail_codes.data();
    const TailBlkPlan* blks = ws.tail_plan.data();
    const std::size_t n_blks = ws.tail_plan.size();

    std::size_t head_stages = 0;
    while (head_stages < S && stages[head_stages].end_pair <= head_pairs) ++head_stages;

    const __m512i v_l0_15 = _mm512_load_si512(reinterpret_cast<const __m512i*>(kLanes0_15));
    const __m512i v_l16_31 = _mm512_load_si512(reinterpret_cast<const __m512i*>(kLanes16_31));

    sbuf.ensure(tile_count * kTileSize);
    float* sb_base = sbuf.base.data();
    float* sb_scale = sbuf.scale.data();
    float* sb_sum = sbuf.sum.data();
    std::uint32_t* sb_pos = sbuf.pos.data();

    const std::size_t warm_tiles = std::min(tile_count,
        std::max<std::size_t>(4, (topk.capacity() + kTileSize - 1) / kTileSize + 1));

    std::size_t w0 = 0;
    while (w0 < tile_count) {
        const std::size_t win_end = (!std::isfinite(topk.threshold()) && w0 == 0 && tile_count > warm_tiles)
            ? warm_tiles : tile_count;
        std::size_t n_surv = 0;

        // ---- Phase A: Sequential 32-Lane Head Scan & Survivor Compaction ----
        scan_head_tiles_avx512(list, head_stride, blut, stages, head_stages, c, vcoarse, topk, w0, win_end,
            [&](std::size_t ti, std::uint32_t mask,
                __m512 b_lo, __m512 b_hi, __m512 sc_lo, __m512 sc_hi, __m512 sm_lo, __m512 sm_hi) {
                if (ti + 1 == tile_count) mask &= last_tile_mask;
                if (mask == 0) return;
                const std::size_t old_n = n_surv;
                const __m512i vbase_pos = _mm512_set1_epi32(static_cast<int>(ti * kTileSize));
                const __mmask16 m_lo = static_cast<__mmask16>(mask & 0xffffU);
                if (m_lo != 0) {
                    _mm512_mask_compressstoreu_ps(sb_base + n_surv, m_lo, b_lo);
                    _mm512_mask_compressstoreu_ps(sb_scale + n_surv, m_lo, sc_lo);
                    _mm512_mask_compressstoreu_ps(sb_sum + n_surv, m_lo, sm_lo);
                    _mm512_mask_compressstoreu_epi32(sb_pos + n_surv, m_lo, _mm512_add_epi32(vbase_pos, v_l0_15));
                    n_surv += static_cast<std::size_t>(__builtin_popcount(static_cast<unsigned>(m_lo)));
                }
                const __mmask16 m_hi = static_cast<__mmask16>(mask >> 16);
                if (m_hi != 0) {
                    _mm512_mask_compressstoreu_ps(sb_base + n_surv, m_hi, b_hi);
                    _mm512_mask_compressstoreu_ps(sb_scale + n_surv, m_hi, sc_hi);
                    _mm512_mask_compressstoreu_ps(sb_sum + n_surv, m_hi, sm_hi);
                    _mm512_mask_compressstoreu_epi32(sb_pos + n_surv, m_hi, _mm512_add_epi32(vbase_pos, v_l16_31));
                    n_surv += static_cast<std::size_t>(__builtin_popcount(static_cast<unsigned>(m_hi)));
                }
                for (std::size_t k = old_n; k < n_surv; ++k) {
                    _mm_prefetch(reinterpret_cast<const char*>(tail_base + sb_pos[k] * tail_pairs), _MM_HINT_T0);
                }
            });

        w0 = win_end;
        if (n_surv == 0) continue;

        // Register-resident single-16-lane fast path: avoids 512b-store-to-32b-load forwarding stalls
        // by reading `sb_pos` directly until a mid-tail prune actually drops a lane.
        auto run_le16_reg = [&](std::size_t b_start, std::size_t cnt_init) {
            __m512 base_lo  = _mm512_loadu_ps(sb_base);
            __m512 scale_lo = _mm512_loadu_ps(sb_scale);
            __m512 sum_lo   = _mm512_loadu_ps(sb_sum);
            std::size_t cnt = cnt_init;
            __mmask16 active_m = static_cast<__mmask16>((1U << cnt) - 1U);

            const std::uint32_t lp0 = sb_pos[cnt - 1];
            for (std::size_t k = cnt; k < 16; ++k) sb_pos[k] = lp0;

            bool compressed_reg = false;
            __m512i pos_v = _mm512_setzero_si512();

            for (std::size_t b = b_start; b < n_blks; ++b) {
                const TailBlkPlan& bp = blks[b];
                if ((b & 1U) == 0 && b + 3 < n_blks) {
                    const std::size_t pf_off = bp.tp_off + 64;
                    if (pf_off < tail_pairs) {
                        for (std::size_t k = 0; k < cnt; ++k) {
                            _mm_prefetch(reinterpret_cast<const char*>(tail_base + sb_pos[k] * tail_pairs + pf_off), _MM_HINT_T0);
                        }
                    }
                }
                accum_blk_16lanes(tail_base, tail_pairs, sb_pos, cnt, bp, blut, c, sum_lo);

                if (b + 1 < n_blks && bp.checkpoint && std::isfinite(topk.threshold())) {
                    const __m512 vtt = _mm512_set1_ps(bp.tail_term);
                    const __m512 bnd = _mm512_fmadd_ps(scale_lo, _mm512_add_ps(sum_lo, vtt), base_lo);
                    const __mmask16 new_m = _mm512_mask_cmp_ps_mask(active_m, bnd, _mm512_set1_ps(topk.threshold()), _CMP_LE_OQ);
                    if (new_m == 0) return;
                    if (new_m != active_m) {
                        if (!compressed_reg) {
                            pos_v = _mm512_loadu_si512(sb_pos);
                            compressed_reg = true;
                        }
                        base_lo  = _mm512_maskz_compress_ps(new_m, base_lo);
                        scale_lo = _mm512_maskz_compress_ps(new_m, scale_lo);
                        sum_lo   = _mm512_maskz_compress_ps(new_m, sum_lo);
                        pos_v    = _mm512_maskz_compress_epi32(new_m, pos_v);
                        cnt      = static_cast<std::size_t>(__builtin_popcount(static_cast<unsigned>(new_m)));
                        active_m = static_cast<__mmask16>((1U << cnt) - 1U);
                        _mm512_storeu_si512(sb_pos, pos_v);
                        const std::uint32_t lp = sb_pos[cnt - 1];
                        for (std::size_t k = cnt; k < 16; ++k) sb_pos[k] = lp;
                    }
                }
            }

            const __m512 low_lo = _mm512_fmadd_ps(scale_lo, _mm512_add_ps(sum_lo, vplus), base_lo);
            const __mmask16 hit = _mm512_mask_cmp_ps_mask(active_m, low_lo, _mm512_set1_ps(topk.threshold()), _CMP_LE_OQ);
            if (hit != 0) {
                emit_hits_16lanes(hit, low_lo, base_lo, scale_lo, sum_lo, vminus, list.slot_base, sb_pos, topk, pending);
            }
        };

        // ---- Phase B: Dynamic Re-Tiled 16-Lane / 8-Lane Tail Scan ----
        for (std::size_t b = 0; b < n_blks && n_surv > 0; ++b) {
            if (n_surv <= 16) {
                run_le16_reg(b, n_surv);
                break;
            }

            const TailBlkPlan& bp = blks[b];
            const bool is_final = (b + 1 == n_blks);
            const std::uint32_t last_pos = sb_pos[n_surv - 1];
            for (std::size_t k = 0; k < 16; ++k) sb_pos[n_surv + k] = last_pos;

            std::size_t next_n = 0;
            for (std::size_t i = 0; i < n_surv; i += 16) {
                const std::size_t cnt = std::min<std::size_t>(16, n_surv - i);
                if (i + 16 < n_surv) {
                    const std::size_t pf_end = std::min(n_surv, i + 32);
                    for (std::size_t k = i + 16; k < pf_end; ++k) {
                        _mm_prefetch(reinterpret_cast<const char*>(tail_base + sb_pos[k] * tail_pairs + bp.tp_off), _MM_HINT_T0);
                    }
                }

                __m512 base_lo = _mm512_loadu_ps(sb_base + i);
                __m512 scale_lo = _mm512_loadu_ps(sb_scale + i);
                __m512 sum_lo = _mm512_loadu_ps(sb_sum + i);
                __mmask16 active_m = static_cast<__mmask16>((1U << cnt) - 1U);

                accum_blk_16lanes(tail_base, tail_pairs, sb_pos + i, cnt, bp, blut, c, sum_lo);

                if (!is_final) {
                    if (bp.checkpoint && std::isfinite(topk.threshold())) {
                        const __m512 vtt = _mm512_set1_ps(bp.tail_term);
                        const __m512 bnd = _mm512_fmadd_ps(scale_lo, _mm512_add_ps(sum_lo, vtt), base_lo);
                        active_m = _mm512_mask_cmp_ps_mask(active_m, bnd, _mm512_set1_ps(topk.threshold()), _CMP_LE_OQ);
                    }
                    if (active_m != 0) {
                        const __m512i pv = _mm512_loadu_si512(sb_pos + i);
                        _mm512_mask_compressstoreu_ps(sb_base + next_n, active_m, base_lo);
                        _mm512_mask_compressstoreu_ps(sb_scale + next_n, active_m, scale_lo);
                        _mm512_mask_compressstoreu_ps(sb_sum + next_n, active_m, sum_lo);
                        _mm512_mask_compressstoreu_epi32(sb_pos + next_n, active_m, pv);
                        next_n += static_cast<std::size_t>(__builtin_popcount(static_cast<unsigned>(active_m)));
                    }
                } else {
                    const __m512 low_lo = _mm512_fmadd_ps(scale_lo, _mm512_add_ps(sum_lo, vplus), base_lo);
                    const __mmask16 hit = _mm512_mask_cmp_ps_mask(active_m, low_lo, _mm512_set1_ps(topk.threshold()), _CMP_LE_OQ);
                    if (hit != 0) {
                        emit_hits_16lanes(hit, low_lo, base_lo, scale_lo, sum_lo, vminus, list.slot_base, sb_pos + i, topk, pending);
                    }
                }
            }
            n_surv = next_n;
        }
    }
}

float rescore_partial_avx512(const PackedList& list,
                             const CompiledLayout& layout,
                             const float* err_lut,
                             std::size_t row_in_list,
                             std::size_t rescore_rows,
                             float lower_bound_key,
                             float rescore_margin) noexcept {
    const std::size_t tile = row_in_list / kTileSize;
    const std::size_t lane = row_in_list % kTileSize;
    const std::size_t head_pairs = layout.head_pairs;
    const std::size_t rescore_pairs = rescore_rows / 2;
    const std::size_t head_end = std::min(head_pairs, rescore_pairs);
    const std::uint8_t* head = list.head_codes.data() + tile * head_pairs * kTileSize;

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    for (std::size_t p = 0; p < head_end; p += 2) {
        const std::uint32_t w4 = unpack_group_word4(head + p * kTileSize, lane);
        const float* er = err_lut + (p * 2) * kCodewords;
        d0 += er[0 * kCodewords + (w4 & 0x0fU)];
        d1 += er[1 * kCodewords + ((w4 >> 8) & 0x0fU)];
        d2 += er[2 * kCodewords + ((w4 >> 16) & 0x0fU)];
        d3 += er[3 * kCodewords + ((w4 >> 24) & 0x0fU)];
    }
    if (rescore_pairs > head_pairs && layout.tail_pairs > 0) {
        const std::size_t tail_cnt = std::min(layout.tail_pairs, rescore_pairs - head_pairs);
        const std::uint8_t* tail = list.tail_codes.data() + row_in_list * layout.tail_pairs;
        for (std::size_t tp = 0; tp + 1 < tail_cnt; tp += 2) {
            const std::uint8_t b0 = tail[tp];
            const std::uint8_t b1 = tail[tp + 1];
            const float* er = err_lut + ((head_pairs + tp) * 2) * kCodewords;
            d0 += er[0 * kCodewords + (b0 & 0x0fU)];
            d1 += er[1 * kCodewords + (b0 >> 4)];
            d2 += er[2 * kCodewords + (b1 & 0x0fU)];
            d3 += er[3 * kCodewords + (b1 >> 4)];
        }
    }
    const float delta = (d0 + d1) + (d2 + d3);
    const float vec_scale = list.meta[tile].scale[lane];
    return std::fma(vec_scale, delta - rescore_margin, lower_bound_key);
}

float rescore_exact_avx512(const PackedList& list,
                           const CompiledLayout& layout,
                           const float* float_lut,
                           std::size_t row_in_list,
                           float coarse_key) noexcept {
    const std::size_t tile = row_in_list / kTileSize;
    const std::size_t lane = row_in_list % kTileSize;
    const std::size_t head_pairs = layout.head_pairs;
    const std::uint8_t* head = list.head_codes.data() + tile * head_pairs * kTileSize;

    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    for (std::size_t p = 0; p < head_pairs; p += 2) {
        const std::uint32_t w4 = unpack_group_word4(head + p * kTileSize, lane);
        const float* fl = float_lut + (p * 2) * kCodewords;
        s0 += fl[0 * kCodewords + (w4 & 0x0fU)];
        s1 += fl[1 * kCodewords + ((w4 >> 8) & 0x0fU)];
        s2 += fl[2 * kCodewords + ((w4 >> 16) & 0x0fU)];
        s3 += fl[3 * kCodewords + ((w4 >> 24) & 0x0fU)];
    }

    if (layout.tail_pairs > 0) {
        const std::uint8_t* tail = list.tail_codes.data() + row_in_list * layout.tail_pairs;
        for (std::size_t tp = 0; tp + 1 < layout.tail_pairs; tp += 2) {
            const std::uint8_t b0 = tail[tp];
            const std::uint8_t b1 = tail[tp + 1];
            const float* fl = float_lut + ((head_pairs + tp) * 2) * kCodewords;
            s0 += fl[0 * kCodewords + (b0 & 0x0fU)];
            s1 += fl[1 * kCodewords + (b0 >> 4)];
            s2 += fl[2 * kCodewords + (b1 & 0x0fU)];
            s3 += fl[3 * kCodewords + (b1 >> 4)];
        }
    }

    const TileMeta& tm = list.meta[tile];
    return (coarse_key + tm.add[lane]) + tm.scale[lane] * ((s0 + s1) + (s2 + s3));
}

}  // namespace bandq::detail
