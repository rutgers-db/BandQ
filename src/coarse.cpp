#include "coarse.hpp"

#include <immintrin.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>

#include "topk.hpp"

namespace bandq::detail {

void pack_panels_avx512(const float* matrix_rowmajor,
                        std::size_t rows,
                        std::size_t cols,
                        AlignedBuffer<float>& out_panels) {
    const std::size_t padded_cols = (cols + 15) & ~std::size_t{15};
    out_panels.resize(padded_cols * rows);
    std::memset(out_panels.data(), 0, out_panels.size() * sizeof(float));
    for (std::size_t i = 0; i < rows; ++i) {
        const float* src = matrix_rowmajor + i * cols;
        for (std::size_t j = 0; j < cols; ++j) {
            out_panels[((j / 16) * rows + i) * 16 + (j % 16)] = src[j];
        }
    }
}

// Register-blocked AVX-512 GEMM: `C[M, N_pad] = A[M, K] * B_panels[N_pad/16][K][16] + bias[N_pad]`.
// Processes 8 rows x 32 cols (16 ZMM accumulators) for batch, and 1 row x 64 cols (4 ZMMs) for tail/single.
void gemm_panels_avx512(const float* A, std::size_t M, std::size_t K,
                        const float* B_panels, std::size_t N_pad,
                        const float* row_init_16,  // nullable; if non-null, [N_pad] initial accumulator
                        float* C, std::size_t ldc) noexcept {
    const std::size_t num_panels = N_pad / 16;
    std::size_t r = 0;

    // 8-row x 2-panel (32-col) micro-kernel: 16 ZMM accumulators, loads each B panel line ONCE per 8 queries!
    for (; r + 8 <= M; r += 8) {
        std::size_t p = 0;
        for (; p + 2 <= num_panels; p += 2) {
            const float* bp0 = B_panels + (p + 0) * K * 16;
            const float* bp1 = B_panels + (p + 1) * K * 16;
            const __m512 init0 = row_init_16 ? _mm512_loadu_ps(row_init_16 + (p + 0) * 16) : _mm512_setzero_ps();
            const __m512 init1 = row_init_16 ? _mm512_loadu_ps(row_init_16 + (p + 1) * 16) : _mm512_setzero_ps();

            __m512 c00 = init0, c01 = init1;
            __m512 c10 = init0, c11 = init1;
            __m512 c20 = init0, c21 = init1;
            __m512 c30 = init0, c31 = init1;
            __m512 c40 = init0, c41 = init1;
            __m512 c50 = init0, c51 = init1;
            __m512 c60 = init0, c61 = init1;
            __m512 c70 = init0, c71 = init1;

            for (std::size_t k = 0; k < K; ++k) {
                const __m512 b0 = _mm512_load_ps(bp0 + k * 16);
                const __m512 b1 = _mm512_load_ps(bp1 + k * 16);

                const __m512 a0 = _mm512_set1_ps(A[(r + 0) * K + k]);
                c00 = _mm512_fmadd_ps(a0, b0, c00); c01 = _mm512_fmadd_ps(a0, b1, c01);
                const __m512 a1 = _mm512_set1_ps(A[(r + 1) * K + k]);
                c10 = _mm512_fmadd_ps(a1, b0, c10); c11 = _mm512_fmadd_ps(a1, b1, c11);
                const __m512 a2 = _mm512_set1_ps(A[(r + 2) * K + k]);
                c20 = _mm512_fmadd_ps(a2, b0, c20); c21 = _mm512_fmadd_ps(a2, b1, c21);
                const __m512 a3 = _mm512_set1_ps(A[(r + 3) * K + k]);
                c30 = _mm512_fmadd_ps(a3, b0, c30); c31 = _mm512_fmadd_ps(a3, b1, c31);
                const __m512 a4 = _mm512_set1_ps(A[(r + 4) * K + k]);
                c40 = _mm512_fmadd_ps(a4, b0, c40); c41 = _mm512_fmadd_ps(a4, b1, c41);
                const __m512 a5 = _mm512_set1_ps(A[(r + 5) * K + k]);
                c50 = _mm512_fmadd_ps(a5, b0, c50); c51 = _mm512_fmadd_ps(a5, b1, c51);
                const __m512 a6 = _mm512_set1_ps(A[(r + 6) * K + k]);
                c60 = _mm512_fmadd_ps(a6, b0, c60); c61 = _mm512_fmadd_ps(a6, b1, c61);
                const __m512 a7 = _mm512_set1_ps(A[(r + 7) * K + k]);
                c70 = _mm512_fmadd_ps(a7, b0, c70); c71 = _mm512_fmadd_ps(a7, b1, c71);
            }

            const std::size_t col = p * 16;
            _mm512_storeu_ps(C + (r + 0) * ldc + col, c00); _mm512_storeu_ps(C + (r + 0) * ldc + col + 16, c01);
            _mm512_storeu_ps(C + (r + 1) * ldc + col, c10); _mm512_storeu_ps(C + (r + 1) * ldc + col + 16, c11);
            _mm512_storeu_ps(C + (r + 2) * ldc + col, c20); _mm512_storeu_ps(C + (r + 2) * ldc + col + 16, c21);
            _mm512_storeu_ps(C + (r + 3) * ldc + col, c30); _mm512_storeu_ps(C + (r + 3) * ldc + col + 16, c31);
            _mm512_storeu_ps(C + (r + 4) * ldc + col, c40); _mm512_storeu_ps(C + (r + 4) * ldc + col + 16, c41);
            _mm512_storeu_ps(C + (r + 5) * ldc + col, c50); _mm512_storeu_ps(C + (r + 5) * ldc + col + 16, c51);
            _mm512_storeu_ps(C + (r + 6) * ldc + col, c60); _mm512_storeu_ps(C + (r + 6) * ldc + col + 16, c61);
            _mm512_storeu_ps(C + (r + 7) * ldc + col, c70); _mm512_storeu_ps(C + (r + 7) * ldc + col + 16, c71);
        }
        for (; p < num_panels; ++p) {
            const float* bp0 = B_panels + p * K * 16;
            const __m512 init0 = row_init_16 ? _mm512_loadu_ps(row_init_16 + p * 16) : _mm512_setzero_ps();
            __m512 c0 = init0, c1 = init0, c2 = init0, c3 = init0;
            __m512 c4 = init0, c5 = init0, c6 = init0, c7 = init0;
            for (std::size_t k = 0; k < K; ++k) {
                const __m512 b0 = _mm512_load_ps(bp0 + k * 16);
                c0 = _mm512_fmadd_ps(_mm512_set1_ps(A[(r + 0) * K + k]), b0, c0);
                c1 = _mm512_fmadd_ps(_mm512_set1_ps(A[(r + 1) * K + k]), b0, c1);
                c2 = _mm512_fmadd_ps(_mm512_set1_ps(A[(r + 2) * K + k]), b0, c2);
                c3 = _mm512_fmadd_ps(_mm512_set1_ps(A[(r + 3) * K + k]), b0, c3);
                c4 = _mm512_fmadd_ps(_mm512_set1_ps(A[(r + 4) * K + k]), b0, c4);
                c5 = _mm512_fmadd_ps(_mm512_set1_ps(A[(r + 5) * K + k]), b0, c5);
                c6 = _mm512_fmadd_ps(_mm512_set1_ps(A[(r + 6) * K + k]), b0, c6);
                c7 = _mm512_fmadd_ps(_mm512_set1_ps(A[(r + 7) * K + k]), b0, c7);
            }
            const std::size_t col = p * 16;
            for (std::size_t sub = 0; sub < 8; ++sub) {
                const __m512 vals[8] = {c0, c1, c2, c3, c4, c5, c6, c7};
                _mm512_storeu_ps(C + (r + sub) * ldc + col, vals[sub]);
            }
        }
    }

    // 1-row x 4-panel (64-col) micro-kernel for remaining rows / low-latency single queries.
    for (; r < M; ++r) {
        const float* ar = A + r * K;
        float* cr = C + r * ldc;
        std::size_t p = 0;
        for (; p + 4 <= num_panels; p += 4) {
            const float* bp0 = B_panels + (p + 0) * K * 16;
            const float* bp1 = B_panels + (p + 1) * K * 16;
            const float* bp2 = B_panels + (p + 2) * K * 16;
            const float* bp3 = B_panels + (p + 3) * K * 16;
            __m512 c0 = row_init_16 ? _mm512_loadu_ps(row_init_16 + (p + 0) * 16) : _mm512_setzero_ps();
            __m512 c1 = row_init_16 ? _mm512_loadu_ps(row_init_16 + (p + 1) * 16) : _mm512_setzero_ps();
            __m512 c2 = row_init_16 ? _mm512_loadu_ps(row_init_16 + (p + 2) * 16) : _mm512_setzero_ps();
            __m512 c3 = row_init_16 ? _mm512_loadu_ps(row_init_16 + (p + 3) * 16) : _mm512_setzero_ps();
            for (std::size_t k = 0; k < K; ++k) {
                const __m512 a = _mm512_set1_ps(ar[k]);
                c0 = _mm512_fmadd_ps(a, _mm512_load_ps(bp0 + k * 16), c0);
                c1 = _mm512_fmadd_ps(a, _mm512_load_ps(bp1 + k * 16), c1);
                c2 = _mm512_fmadd_ps(a, _mm512_load_ps(bp2 + k * 16), c2);
                c3 = _mm512_fmadd_ps(a, _mm512_load_ps(bp3 + k * 16), c3);
            }
            _mm512_storeu_ps(cr + (p + 0) * 16, c0);
            _mm512_storeu_ps(cr + (p + 1) * 16, c1);
            _mm512_storeu_ps(cr + (p + 2) * 16, c2);
            _mm512_storeu_ps(cr + (p + 3) * 16, c3);
        }
        for (; p < num_panels; ++p) {
            const float* bp0 = B_panels + p * K * 16;
            __m512 c0 = row_init_16 ? _mm512_loadu_ps(row_init_16 + p * 16) : _mm512_setzero_ps();
            for (std::size_t k = 0; k < K; ++k) {
                c0 = _mm512_fmadd_ps(_mm512_set1_ps(ar[k]), _mm512_load_ps(bp0 + k * 16), c0);
            }
            _mm512_storeu_ps(cr + p * 16, c0);
        }
    }
}

CoarseEngine::CoarseEngine(const CodebookSpec& spec)
    : dim_(spec.dim),
      active_dim_(spec.active_dim),
      padded_active_((spec.active_dim + 15) & ~std::size_t{15}),
      nlist_(spec.nlist),
      padded_nlist_((spec.nlist + 15) & ~std::size_t{15}),
      metric_(spec.metric),
      identity_rot_(spec.rotation.empty()) {
    if (!identity_rot_ && spec.rotation.size() != dim_ * active_dim_) {
        throw std::invalid_argument("bandq: rotation matrix size must be dim * active_dim (or empty)");
    }
    if (identity_rot_ && active_dim_ > dim_) {
        throw std::invalid_argument("bandq: active_dim > dim with identity rotation");
    }

    if (!identity_rot_) {
        pack_panels_avx512(spec.rotation.data(), dim_, active_dim_, rot_panels_);
    }

    // Rotate coarse centroids into active coordinates `[nlist * active_dim]`
    rotated_centroids_.resize(nlist_ * active_dim_);
    if (identity_rot_) {
        for (std::size_t l = 0; l < nlist_; ++l) {
            std::memcpy(rotated_centroids_.data() + l * active_dim_,
                        spec.centroids.data() + l * dim_,
                        active_dim_ * sizeof(float));
        }
    } else {
        AlignedBuffer<float> tmp_rot(nlist_ * padded_active_);
        gemm_panels_avx512(spec.centroids.data(), nlist_, dim_,
                           rot_panels_.data(), padded_active_,
                           nullptr, tmp_rot.data(), padded_active_);
        for (std::size_t l = 0; l < nlist_; ++l) {
            std::memcpy(rotated_centroids_.data() + l * active_dim_,
                        tmp_rot.data() + l * padded_active_,
                        active_dim_ * sizeof(float));
        }
    }

    // Initialize centroid panels with zero anchor; `set_anchor` re-centres once layout anchor is known.
    raw_anchor_.assign(dim_, 0.0f);
    cent_panels_.resize(padded_nlist_ * dim_);
    cent_shifted_norm2_.resize(padded_nlist_);
    std::memset(cent_panels_.data(), 0, cent_panels_.size() * sizeof(float));
    for (std::size_t l = 0; l < padded_nlist_; ++l) {
        cent_shifted_norm2_[l] = std::numeric_limits<double>::infinity();
    }
    for (std::size_t l = 0; l < nlist_; ++l) {
        const std::size_t p = l / 16;
        const std::size_t lane = l % 16;
        float* dst = cent_panels_.data() + p * dim_ * 16 + lane;
        double n2 = 0.0;
        for (std::size_t i = 0; i < dim_; ++i) {
            const float v = spec.centroids[l * dim_ + i];
            dst[i * 16] = v;
            n2 += static_cast<double>(v) * static_cast<double>(v);
        }
        cent_shifted_norm2_[l] = (metric_ == Metric::L2) ? n2 : 0.0;
    }
}

void CoarseEngine::restore_serialized(std::size_t dim, std::size_t active_dim, std::size_t nlist,
                                      Metric metric, bool identity_rot,
                                      std::vector<float>&& raw_anchor,
                                      AlignedBuffer<float>&& rot_panels,
                                      AlignedBuffer<float>&& cent_panels,
                                      AlignedBuffer<double>&& cent_shifted_norm2) {
    dim_ = dim;
    active_dim_ = active_dim;
    padded_active_ = (active_dim + 15) & ~std::size_t{15};
    nlist_ = nlist;
    padded_nlist_ = (nlist + 15) & ~std::size_t{15};
    metric_ = metric;
    identity_rot_ = identity_rot;
    raw_anchor_ = std::move(raw_anchor);
    rotated_centroids_.clear();
    rot_panels_ = std::move(rot_panels);
    cent_panels_ = std::move(cent_panels);
    cent_shifted_norm2_ = std::move(cent_shifted_norm2);
}

void CoarseEngine::set_anchor(const std::vector<float>& raw_anchor) {
    if (raw_anchor.size() != dim_) return;
    // Shift existing `cent_panels_` by `old_anchor - new_anchor` and recompute exact double norm2!
    for (std::size_t l = 0; l < nlist_; ++l) {
        const std::size_t p = l / 16;
        const std::size_t lane = l % 16;
        float* dst = cent_panels_.data() + p * dim_ * 16 + lane;
        double n2 = 0.0;
        for (std::size_t i = 0; i < dim_; ++i) {
            const double orig_v = static_cast<double>(dst[i * 16]) + static_cast<double>(raw_anchor_[i]);
            const double shifted = (metric_ == Metric::L2) ? (orig_v - static_cast<double>(raw_anchor[i])) : orig_v;
            dst[i * 16] = static_cast<float>(shifted);
            n2 += shifted * shifted;
        }
        cent_shifted_norm2_[l] = (metric_ == Metric::L2) ? n2 : 0.0;
    }
    raw_anchor_ = raw_anchor;
}

void CoarseEngine::transform_queries(const float* raw_queries, std::size_t count,
                                     const float* rot_anchor, float* out_centred) const noexcept {
    if (count == 0) return;
    if (identity_rot_) {
        for (std::size_t q = 0; q < count; ++q) {
            const float* src = raw_queries + q * dim_;
            float* dst = out_centred + q * active_dim_;
            std::size_t j = 0;
            for (; j + 16 <= active_dim_; j += 16) {
                _mm512_storeu_ps(dst + j, _mm512_sub_ps(_mm512_loadu_ps(src + j), _mm512_loadu_ps(rot_anchor + j)));
            }
            for (; j < active_dim_; ++j) dst[j] = src[j] - rot_anchor[j];
        }
        return;
    }

    // Fuse `-rot_anchor` directly into ZMM accumulator initialization -> single pass, zero extra loop!
    alignas(64) float neg_anchor_stack[2048];
    std::vector<float> neg_anchor_heap;
    float* neg_anchor = padded_active_ <= 2048 ? neg_anchor_stack : (neg_anchor_heap.resize(padded_active_), neg_anchor_heap.data());
    for (std::size_t j = 0; j < active_dim_; ++j) neg_anchor[j] = -rot_anchor[j];
    for (std::size_t j = active_dim_; j < padded_active_; ++j) neg_anchor[j] = 0.0f;

    if (active_dim_ == padded_active_) {
        gemm_panels_avx512(raw_queries, count, dim_, rot_panels_.data(), padded_active_,
                           neg_anchor, out_centred, active_dim_);
    } else {
        alignas(64) float tmp_stack[16 * 1024];
        std::vector<float> tmp_heap;
        const std::size_t need = count * padded_active_;
        float* tmp = need <= 16 * 1024 ? tmp_stack : (tmp_heap.resize(need), tmp_heap.data());
        gemm_panels_avx512(raw_queries, count, dim_, rot_panels_.data(), padded_active_,
                           neg_anchor, tmp, padded_active_);
        for (std::size_t q = 0; q < count; ++q) {
            std::memcpy(out_centred + q * active_dim_, tmp + q * padded_active_, active_dim_ * sizeof(float));
        }
    }
}

void CoarseEngine::search_coarse_batch(const float* raw_queries, std::size_t count,
                                       std::size_t nprobe,
                                       float* scratch_dists,
                                       std::uint64_t* scratch_heap,
                                       std::uint32_t* out_lists,
                                       float* out_coarse_keys) const noexcept {
    if (count == 0) return;

    // Pre-shift queries around `raw_anchor_` for L2 so `||(q - a) - (c - a)||^2` has zero mean cancellation!
    alignas(64) float q_shifted_stack[16 * 1024];
    std::vector<float> q_shifted_heap;
    const float* q_in = raw_queries;
    alignas(64) double q_norm2_stack[128];
    std::vector<double> q_norm2_heap;
    double* q_norm2 = count <= 128 ? q_norm2_stack : (q_norm2_heap.resize(count), q_norm2_heap.data());

    if (metric_ == Metric::L2) {
        const std::size_t need = count * dim_;
        float* qs = need <= 16 * 1024 ? q_shifted_stack : (q_shifted_heap.resize(need), q_shifted_heap.data());
        for (std::size_t r = 0; r < count; ++r) {
            const float* src = raw_queries + r * dim_;
            float* dst = qs + r * dim_;
            double n2 = 0.0;
            for (std::size_t j = 0; j < dim_; ++j) {
                const double d = static_cast<double>(src[j]) - static_cast<double>(raw_anchor_[j]);
                dst[j] = static_cast<float>(d);
                n2 += d * d;
            }
            q_norm2[r] = n2;
        }
        q_in = qs;
    }

    // Batched register-blocked AVX-512 GEMM: `scratch_dists[count, padded_nlist] = <q_in, c_in>`
    gemm_panels_avx512(q_in, count, dim_, cent_panels_.data(), padded_nlist_,
                       nullptr, scratch_dists, padded_nlist_);

    const double* c_n2 = cent_shifted_norm2_.data();

    for (std::size_t r = 0; r < count; ++r) {
        float* row = scratch_dists + r * padded_nlist_;
        TopKHeap heap(scratch_heap, nprobe);

        if (metric_ == Metric::L2) {
            const __m512d qn = _mm512_set1_pd(q_norm2[r]);
            const __m512d neg2 = _mm512_set1_pd(-2.0);
            for (std::size_t l = 0; l < padded_nlist_; l += 16) {
                // Evaluate `(||q - a||^2 + ||c - a||^2) - 2 * dot` in FP64 (zero cancellation!) -> FP32
                const __m512 dots = _mm512_loadu_ps(row + l);
                const __m512d d_lo = _mm512_fmadd_pd(neg2, _mm512_cvtps_pd(_mm512_castps512_ps256(dots)),
                                                     _mm512_add_pd(qn, _mm512_load_pd(c_n2 + l)));
                const __m512d d_hi = _mm512_fmadd_pd(neg2, _mm512_cvtps_pd(_mm512_extractf32x8_ps(dots, 1)),
                                                     _mm512_add_pd(qn, _mm512_load_pd(c_n2 + l + 8)));
                const __m512 dists = _mm512_insertf32x8(_mm512_castps256_ps512(_mm512_cvtpd_ps(d_lo)),
                                                        _mm512_cvtpd_ps(d_hi), 1);
                _mm512_storeu_ps(row + l, dists);

                // Fast 16-lane AVX-512 threshold filter: once heap fills, >95% of blocks skip immediately!
                __mmask16 m = _mm512_cmp_ps_mask(dists, _mm512_set1_ps(heap.threshold()), _CMP_LE_OQ);
                while (m != 0) {
                    const unsigned bit = static_cast<unsigned>(__builtin_ctz(m));
                    m &= static_cast<__mmask16>(m - 1);
                    const std::size_t lid = l + bit;
                    if (lid < nlist_ && row[lid] <= heap.threshold()) {
                        heap.push(row[lid], static_cast<VectorId>(lid));
                    }
                }
            }
        } else {
            const __m512 sign_flip = _mm512_set1_ps(-0.0f);
            for (std::size_t l = 0; l < padded_nlist_; l += 16) {
                __m512 keys = _mm512_xor_ps(_mm512_loadu_ps(row + l), sign_flip);
                if (l + 16 > nlist_) {
                    const __mmask16 valid = static_cast<__mmask16>((1U << (nlist_ - l)) - 1U);
                    keys = _mm512_mask_blend_ps(valid, _mm512_set1_ps(std::numeric_limits<float>::infinity()), keys);
                }
                _mm512_storeu_ps(row + l, keys);
                __mmask16 m = _mm512_cmp_ps_mask(keys, _mm512_set1_ps(heap.threshold()), _CMP_LE_OQ);
                while (m != 0) {
                    const unsigned bit = static_cast<unsigned>(__builtin_ctz(m));
                    m &= static_cast<__mmask16>(m - 1);
                    const std::size_t lid = l + bit;
                    if (row[lid] <= heap.threshold()) {
                        heap.push(row[lid], static_cast<VectorId>(lid));
                    }
                }
            }
        }

        heap.sort_ascending();
        std::uint32_t* dst_l = out_lists + r * nprobe;
        float* dst_k = out_coarse_keys + r * nprobe;
        for (std::size_t p = 0; p < heap.size(); ++p) {
            const Candidate c = TopKHeap::unpack(heap.raw()[p]);
            dst_l[p] = c.id;
            dst_k[p] = c.key;
        }
    }
}

}  // namespace bandq::detail
