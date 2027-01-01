#include "banded_internal.hpp"

#include <immintrin.h>
#include <omp.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <vector>

#include "coarse.hpp"

namespace bandq::detail {

namespace {

[[gnu::always_inline]] inline std::uint32_t float_to_ord(float f) noexcept {
    const auto u = std::bit_cast<std::uint32_t>(f);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

[[gnu::always_inline]] inline double compute_residual_and_norm2(
    const float* x,
    const float* c,
    std::size_t dim,
    std::size_t dim_pad,
    float* dst) noexcept {
    __m512d acc0 = _mm512_setzero_pd();
    __m512d acc1 = _mm512_setzero_pd();
    std::size_t j = 0;
    for (; j + 16 <= dim; j += 16) {
        const __m512 vr = _mm512_sub_ps(_mm512_loadu_ps(x + j), _mm512_loadu_ps(c + j));
        _mm512_storeu_ps(dst + j, vr);
        const __m512d d0 = _mm512_cvtps_pd(_mm512_castps512_ps256(vr));
        const __m512d d1 = _mm512_cvtps_pd(_mm512_extractf32x8_ps(vr, 1));
        acc0 = _mm512_fmadd_pd(d0, d0, acc0);
        acc1 = _mm512_fmadd_pd(d1, d1, acc1);
    }
    double tail_n2 = _mm512_reduce_add_pd(_mm512_add_pd(acc0, acc1));
    for (; j < dim; ++j) {
        const float r = x[j] - c[j];
        dst[j] = r;
        tail_n2 += static_cast<double>(r) * static_cast<double>(r);
    }
    for (; j < dim_pad; ++j) dst[j] = 0.0f;
    return tail_n2;
}

}  // namespace

void accumulate_residual_cov_avx512(const float* data,
                                    const float* centroids,
                                    const VectorId* cids,
                                    const std::size_t* sample_rows,
                                    std::size_t sample_count,
                                    std::size_t dim,
                                    int num_threads,
                                    double* cov_out) noexcept {
    std::memset(cov_out, 0, dim * dim * sizeof(double));
    if (sample_count == 0 || dim == 0) return;

    const std::size_t dim_pad = (dim + 15) & ~std::size_t{15};
    const std::size_t num_tiles = dim_pad / 16;
    constexpr std::size_t kBlockRows = 2048;
    constexpr std::size_t kSubRows = 256;

    AlignedBuffer<float> res_blk(kBlockRows * dim_pad);

    struct TilePair { std::uint32_t ti, tj; };
    std::vector<TilePair> pairs;
    pairs.reserve(num_tiles * (num_tiles + 1) / 2);
    for (std::uint32_t ti = 0; ti < num_tiles; ++ti) {
        for (std::uint32_t tj = ti; tj < num_tiles; ++tj) pairs.push_back({ti, tj});
    }

    for (std::size_t b0 = 0; b0 < sample_count; b0 += kBlockRows) {
        const std::size_t B = std::min(kBlockRows, sample_count - b0);

        #pragma omp parallel for num_threads(num_threads) schedule(static)
        for (std::size_t r = 0; r < B; ++r) {
            const std::size_t row = sample_rows[b0 + r];
            (void)compute_residual_and_norm2(
                data + row * dim,
                centroids + static_cast<std::size_t>(cids[row]) * dim,
                dim, dim_pad, res_blk.data() + r * dim_pad);
        }

        #pragma omp parallel for num_threads(num_threads) schedule(dynamic, 2)
        for (std::size_t pidx = 0; pidx < pairs.size(); ++pidx) {
            const std::size_t i0 = static_cast<std::size_t>(pairs[pidx].ti) * 16;
            const std::size_t j0 = static_cast<std::size_t>(pairs[pidx].tj) * 16;
            const std::size_t i_lim = std::min<std::size_t>(16, dim - i0);
            const std::size_t j_lim = std::min<std::size_t>(16, dim - j0);

            double acc_d[16][16] = {};
            for (std::size_t s0 = 0; s0 < B; s0 += kSubRows) {
                const std::size_t S = std::min(kSubRows, B - s0);
                __m512 c[16];
                for (std::size_t u = 0; u < i_lim; ++u) c[u] = _mm512_setzero_ps();

                for (std::size_t r = 0; r < S; ++r) {
                    const float* row_ptr = res_blk.data() + (s0 + r) * dim_pad;
                    const __m512 vj = _mm512_load_ps(row_ptr + j0);
                    for (std::size_t u = 0; u < i_lim; ++u) {
                        c[u] = _mm512_fmadd_ps(_mm512_set1_ps(row_ptr[i0 + u]), vj, c[u]);
                    }
                }

                alignas(64) float row_f[16];
                for (std::size_t u = 0; u < i_lim; ++u) {
                    _mm512_store_ps(row_f, c[u]);
                    for (std::size_t v = 0; v < j_lim; ++v) acc_d[u][v] += static_cast<double>(row_f[v]);
                }
            }

            for (std::size_t u = 0; u < i_lim; ++u) {
                for (std::size_t v = 0; v < j_lim; ++v) {
                    cov_out[(i0 + u) * dim + (j0 + v)] += acc_d[u][v];
                }
            }
        }
    }

    const double inv_n = 1.0 / static_cast<double>(sample_count);
    for (std::size_t gi = 0; gi < dim; ++gi) {
        for (std::size_t gj = gi; gj < dim; ++gj) {
            const double val = cov_out[gi * dim + gj] * inv_n;
            cov_out[gi * dim + gj] = val;
            cov_out[gj * dim + gi] = val;
        }
    }
}

void project_residuals_batch_avx512(const float* data,
                                    const float* centroids,
                                    const VectorId* cids,
                                    const std::size_t* opt_rows,
                                    std::size_t start_row,
                                    std::size_t count,
                                    std::size_t dim,
                                    const float* rot_panels,
                                    std::size_t out_dim,
                                    std::size_t padded_out,
                                    float* out_proj,
                                    double* out_norms2) noexcept {
    if (count == 0) return;
    constexpr std::size_t kMicro = 64;
    std::vector<float> res_micro(kMicro * dim);
    std::vector<float> proj_micro(kMicro * padded_out);

    for (std::size_t off = 0; off < count; off += kMicro) {
        const std::size_t B = std::min(kMicro, count - off);
        for (std::size_t r = 0; r < B; ++r) {
            const std::size_t row = opt_rows ? opt_rows[off + r] : (start_row + off + r);
            const double n2 = compute_residual_and_norm2(
                data + row * dim,
                centroids + static_cast<std::size_t>(cids[row]) * dim,
                dim, dim, res_micro.data() + r * dim);
            if (out_norms2) out_norms2[off + r] = n2;
        }

        gemm_panels_avx512(res_micro.data(), B, dim, rot_panels, padded_out,
                           nullptr, proj_micro.data(), padded_out);

        for (std::size_t r = 0; r < B; ++r) {
            std::memcpy(out_proj + (off + r) * out_dim,
                        proj_micro.data() + r * padded_out,
                        out_dim * sizeof(float));
        }
    }
}

void encode_vector_banded_avx512(const CompiledBandedEncoder& enc,
                                 const float* x_coding,
                                 int beam,
                                 std::uint8_t* out_chain_codes,
                                 EncodeThreadScratch& ws) noexcept {
    const int K = std::clamp(beam, 1, EncodeThreadScratch::kMaxBeam);
    const std::size_t M = enc.M_chain;
    if (M == 0) return;

    const __m512i lane0_15 = _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);

    int Kcur = 1;
    ws.done_cur[0] = 0.0f;
    std::memset(ws.recent_cur[0], 0, kMaxLag);

    float delta_adapt = 0.06f;
    alignas(64) float L_vec[kMaxLag + 1][16];

    for (std::size_t m = 0; m < M; ++m) {
        const CompiledEncodeStep& st = enc.steps[m];
        const int L_prev = st.L_prev;

        // 1. Evaluate `y_w_y` and per-lag 16-entry linear terms `L_vec[0 .. L_prev]` ONCE per vector.
        const std::size_t n_dp = st.dp_plain_coords.size();
        const std::size_t a_len = st.act_coords.size();
        float* y_act = ws.y_buf.data();
        float* z_u = ws.z_buf.data();

        float y_w_y = 0.0f;
        for (std::size_t u = 0; u < n_dp; ++u) {
            const float v = x_coding[st.dp_plain_coords[u]];
            z_u[u] = v;
            y_w_y += v * v;
        }
        for (std::size_t a = 0; a < a_len; ++a) {
            y_act[a] = x_coding[st.act_coords[a]] - st.rmu[a];
        }
        if (a_len > 0) {
            const float* Q = st.Q_mat.data();
            for (std::size_t a = 0; a < a_len; ++a) {
                const float* q_row = Q + a * a_len;
                float s = 0.0f;
                std::size_t b = 0;
                if (a_len >= 16) {
                    __m512 vacc = _mm512_setzero_ps();
                    for (; b + 16 <= a_len; b += 16) {
                        vacc = _mm512_fmadd_ps(_mm512_loadu_ps(q_row + b), _mm512_loadu_ps(y_act + b), vacc);
                    }
                    s = _mm512_reduce_add_ps(vacc);
                }
                for (; b < a_len; ++b) s += q_row[b] * y_act[b];
                z_u[n_dp + a] = s;
                y_w_y += y_act[a] * s;
            }
        }

        for (int d = 0; d <= L_prev; ++d) {
            __m512 acc = _mm512_load_ps(st.lags[d].norm2_w);
            for (const ProjRow16& pr : st.lags[d].rows) {
                acc = _mm512_fmadd_ps(_mm512_set1_ps(z_u[pr.u_pos]), _mm512_load_ps(pr.neg2_cw), acc);
            }
            _mm512_store_ps(L_vec[d], acc);
        }

        // 2. Score all `16 * Kcur` transitions in 16-wide ZMM registers.
        const __m512 L0 = _mm512_load_ps(L_vec[0]);
        const bool has_cosets = !st.coset_terms.empty();
        __m512 min_v = _mm512_set1_ps(1e30f);

        for (int p = 0; p < Kcur; ++p) {
            const std::uint8_t* rec = ws.recent_cur[p];
            float base_p = ws.done_cur[p] + y_w_y;
            for (int d = 1; d <= L_prev; ++d) base_p += L_vec[d][rec[d - 1]];

            int pidx = 0;
            for (int d1 = 1; d1 < L_prev; ++d1) {
                const int s1_off = static_cast<int>(rec[d1 - 1]) * 16;
                for (int d2 = d1 + 1; d2 <= L_prev; ++d2, ++pidx) {
                    base_p += st.P_par[pidx * 256 + s1_off + rec[d2 - 1]];
                }
            }

            __m512 sc = _mm512_add_ps(_mm512_set1_ps(base_p), L0);
            for (int d = 1; d <= L_prev; ++d) {
                sc = _mm512_add_ps(sc, _mm512_load_ps(st.P0[d - 1].data() + static_cast<std::size_t>(rec[d - 1]) * 16));
            }

            if (has_cosets) {
                for (const CosetTerm& ct : st.coset_terms) {
                    float r_par = x_coding[ct.coord] - ct.rmu_shift;
                    for (int d = 1; d <= L_prev; ++d) r_par -= ct.cw_prev[d - 1][rec[d - 1]];
                    const __m512 bdp = _mm512_sub_ps(_mm512_set1_ps(r_par), _mm512_load_ps(ct.cw0));
                    __m512 q = _mm512_floor_ps(_mm512_fmadd_ps(bdp, _mm512_set1_ps(ct.inv_dlt),
                                                               _mm512_set1_ps(0.5f * ct.K_levels)));
                    q = _mm512_max_ps(_mm512_setzero_ps(),
                                      _mm512_min_ps(_mm512_set1_ps(ct.K_levels - 1.0f), q));
                    const __m512 rem = _mm512_fnmadd_ps(_mm512_sub_ps(q, _mm512_set1_ps(ct.half_Km1)),
                                                        _mm512_set1_ps(ct.dlt), bdp);
                    sc = _mm512_fmadd_ps(_mm512_mul_ps(rem, rem), _mm512_set1_ps(ct.weight), sc);
                }
            }

            min_v = _mm512_min_ps(min_v, sc);
            _mm512_store_ps(&ws.sc_buf[p * 16], sc);
        }

        // 3. Hardware `vcompressps` adaptive threshold extraction.
        const int Ccand = Kcur * 16;
        int Knext = 0;

        if (Ccand <= K) {
            for (int i = 0; i < Ccand; ++i) ws.comp_id[i] = static_cast<std::uint32_t>(i);
            Knext = Ccand;
        } else {
            const float s_min = _mm512_reduce_min_ps(min_v);
            int cnt = 0;
            float cur_delta = std::max(delta_adapt, std::max(std::abs(s_min) * 1e-4f, 1e-5f));

            for (int att = 0; att < 7; ++att) {
                cnt = 0;
                const __m512 vthr = (att == 6) ? _mm512_set1_ps(1e30f) : _mm512_set1_ps(s_min + cur_delta);
                for (int p = 0; p < Kcur; ++p) {
                    const __m512 sc = _mm512_load_ps(&ws.sc_buf[p * 16]);
                    const __mmask16 msk = _mm512_cmp_ps_mask(sc, vthr, _CMP_LE_OQ);
                    if (msk) {
                        const __m512i ids = _mm512_or_si512(_mm512_set1_epi32(p << 4), lane0_15);
                        _mm512_mask_compressstoreu_ps(&ws.comp_sc[cnt], msk, sc);
                        _mm512_mask_compressstoreu_epi32(&ws.comp_id[cnt], msk, ids);
                        cnt += _mm_popcnt_u32(msk);
                    }
                }
                if (cnt >= K || cnt == Ccand) break;
                cur_delta *= 2.4f;
            }

            if (cnt > 3 * K) delta_adapt = std::max(cur_delta * 0.75f, 1e-5f);
            else if (cnt < K + 8) delta_adapt = cur_delta * 1.20f;

            for (int i = 0; i < cnt; ++i) {
                ws.sort_kv[i] = (static_cast<std::uint64_t>(float_to_ord(ws.comp_sc[i])) << 32) | ws.comp_id[i];
            }
            Knext = std::min(cnt, K);
            if (cnt > Knext) {
                std::nth_element(ws.sort_kv, ws.sort_kv + Knext, ws.sort_kv + cnt);
            }
            for (int k = 0; k < Knext; ++k) {
                ws.comp_id[k] = static_cast<std::uint32_t>(ws.sort_kv[k] & 0xFFFFFFFFu);
            }
        }

        // 4. Advance survivor histories and update exact completed MSE `done_nxt`.
        std::uint8_t* bp = &ws.back_parent[m * K];
        std::uint8_t* bs = &ws.back_sym[m * K];
        for (int k = 0; k < Knext; ++k) {
            const std::uint32_t id = ws.comp_id[k];
            const std::uint32_t par = id >> 4;
            const std::uint8_t sym = static_cast<std::uint8_t>(id & 15u);
            bp[k] = static_cast<std::uint8_t>(par);
            bs[k] = sym;

            ws.recent_nxt[k][0] = sym;
            for (int d = 1; d < kMaxLag; ++d) ws.recent_nxt[k][d] = ws.recent_cur[par][d - 1];

            float dn = ws.done_cur[par];
            const std::uint8_t* par_rec = ws.recent_cur[par];
            for (const DoneCoordTerm& dt : st.done_terms) {
                float r = x_coding[dt.coord] - dt.cw[0][sym];
                for (int d = 1; d <= L_prev; ++d) r -= dt.cw[d][par_rec[d - 1]];
                if (dt.has_priv) {
                    float q = std::floor(r * dt.inv_dlt + 0.5f * dt.K_levels);
                    q = std::clamp(q, 0.0f, dt.K_levels - 1.0f);
                    r -= (q - dt.half_Km1) * dt.dlt;
                }
                dn += r * r;
            }
            ws.done_nxt[k] = dn;
        }

        std::memcpy(ws.done_cur, ws.done_nxt, static_cast<std::size_t>(Knext) * sizeof(float));
        std::memcpy(ws.recent_cur, ws.recent_nxt, static_cast<std::size_t>(Knext) * kMaxLag);
        Kcur = Knext;
    }

    int best_k = 0;
    float best_v = ws.done_cur[0];
    for (int k = 1; k < Kcur; ++k) {
        if (ws.done_cur[k] < best_v) {
            best_v = ws.done_cur[k];
            best_k = k;
        }
    }
    int idx = best_k;
    for (int m = static_cast<int>(M) - 1; m >= 0; --m) {
        out_chain_codes[m] = ws.back_sym[static_cast<std::size_t>(m) * K + idx];
        idx = ws.back_parent[static_cast<std::size_t>(m) * K + idx];
    }
}

}  // namespace bandq::detail
