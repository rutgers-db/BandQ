#include "layout.hpp"

#include <omp.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <utility>

namespace bandq::detail {

namespace {

inline std::uint32_t gray3(unsigned b0, unsigned b1, unsigned b2) noexcept {
    const unsigned v = (b2 << 2) | (b1 << 1) | b0;
    return v ^ (v >> 1);
}

[[gnu::always_inline]] inline std::uint8_t read_nibble(const EncodedList& src,
                                                       std::size_t row,
                                                       std::size_t m,
                                                       std::size_t num_tables) noexcept {
    const std::size_t stride = (num_tables + 1) >> 1;
    const std::uint8_t byte = src.codes[row * stride + (m >> 1)];
    return static_cast<std::uint8_t>((m & 1U) ? (byte >> 4) : (byte & 0x0fU));
}

// Evaluates `<vec, w_{rank, s}>` across all `M` compiled rows into `lut_out[M * 16]`.
void build_row_lut_scalar(const CompiledLayout& layout,
                          const float* vec,
                          float* lut_out) noexcept {
    const std::size_t M = layout.num_rows;
    const float* weights = layout.transposed_weights.data();
    const std::uint32_t* scat = layout.scattered_coords.data();
    for (std::size_t rank = 0; rank < M; ++rank) {
        const CompiledRow& cr = layout.rows[rank];
        const float* w_ptr = weights + cr.weights_offset;
        float* dst = lut_out + rank * kCodewords;
        for (std::size_t s = 0; s < kCodewords; ++s) {
            double dot = 0.0;
            if (cr.contiguous) {
                for (std::uint32_t j = 0; j < cr.width; ++j) {
                    dot += static_cast<double>(vec[cr.offset + j]) * w_ptr[j * kCodewords + s];
                }
            } else {
                const std::uint32_t* cp = scat + cr.coords_offset;
                for (std::uint32_t j = 0; j < cr.width; ++j) {
                    dot += static_cast<double>(vec[cp[j]]) * w_ptr[j * kCodewords + s];
                }
            }
            dst[s] = static_cast<float>(dot);
        }
    }
}

// Reconstructs one encoded vector `r_idx` in active coordinates and computes its affine `(add, scale)`
// metadata plus 3D Gray-coded octant (validates `scale >= 0` when `strict_scale == true`).
std::pair<float, float> eval_vec_affine_meta(Metric metric,
                                             const CompiledLayout& layout,
                                             const EncodedList& el,
                                             std::size_t r_idx,
                                             const float* cent_shift,
                                             bool strict_scale,
                                             std::vector<double>& rhat_scratch,
                                             std::uint8_t* codes_rank_out,
                                             std::uint8_t* oct_out) {
    const std::size_t M = layout.num_rows;
    const std::size_t Da = layout.active_dim;
    std::fill(rhat_scratch.begin(), rhat_scratch.end(), 0.0);
    for (std::size_t rank = 0; rank < M; ++rank) {
        const CompiledRow& cr = layout.rows[rank];
        const std::uint8_t code = read_nibble(el, r_idx, cr.orig_table, M);
        if (codes_rank_out) codes_rank_out[rank] = code;
        const float* w_ptr = layout.transposed_weights.data() + cr.weights_offset + code;
        if (cr.contiguous) {
            for (std::uint32_t j = 0; j < cr.width; ++j) rhat_scratch[cr.offset + j] += w_ptr[j * kCodewords];
        } else {
            const std::uint32_t* cp = layout.scattered_coords.data() + cr.coords_offset;
            for (std::uint32_t j = 0; j < cr.width; ++j) rhat_scratch[cp[j]] += w_ptr[j * kCodewords];
        }
    }

    if (oct_out) {
        *oct_out = static_cast<std::uint8_t>(gray3(
            rhat_scratch[layout.octant_coords[0]] >= 0.0 ? 1U : 0U,
            rhat_scratch[layout.octant_coords[1]] >= 0.0 ? 1U : 0U,
            rhat_scratch[layout.octant_coords[2]] >= 0.0 ? 1U : 0U));
    }

    const float raw_sf = el.scales[r_idx];
    if (strict_scale && (!std::isfinite(raw_sf) || raw_sf < 0.0f)) {
        throw std::invalid_argument("bandq: per-vector scale must be finite and non-negative");
    }
    const double s = (std::isfinite(raw_sf) && raw_sf > 0.0f) ? static_cast<double>(raw_sf) : 0.0;
    if (metric == Metric::L2) {
        double rn2 = 0.0, cdot = 0.0;
        for (std::size_t j = 0; j < Da; ++j) {
            rn2 += rhat_scratch[j] * rhat_scratch[j];
            cdot += static_cast<double>(cent_shift[j]) * rhat_scratch[j];
        }
        const double bn2 = el.norms2.empty() ? (s * s * rn2) : static_cast<double>(el.norms2[r_idx]);
        return {static_cast<float>(bn2 + 2.0 * s * cdot), static_cast<float>(-2.0 * s)};
    }
    return {0.0f, static_cast<float>(-s)};
}

}  // namespace

CompiledLayout build_compiled_layout(const CodebookSpec& spec,
                                     const EncodedDatabase& db,
                                     const float* rotated_centroids,
                                     int num_threads) {
    if (spec.dim == 0 || spec.active_dim == 0 || spec.active_dim > spec.dim) {
        throw std::invalid_argument("bandq: invalid dimensions in CodebookSpec");
    }
    if (spec.nlist == 0 || spec.centroids.size() != spec.nlist * spec.dim) {
        throw std::invalid_argument("bandq: invalid coarse centroids in CodebookSpec");
    }
    if (spec.tables.empty()) {
        throw std::invalid_argument("bandq: CodebookSpec must contain at least one 4-bit table");
    }
    if (db.lists.size() != spec.nlist) {
        throw std::invalid_argument("bandq: EncodedDatabase list count must equal nlist");
    }

    const int eff_threads = std::max(1, num_threads);
    const std::size_t M = spec.tables.size();
    const std::size_t Da = spec.active_dim;
    const std::size_t code_stride = (M + 1) >> 1;

    for (std::size_t m = 0; m < M; ++m) {
        const TableSpec& t = spec.tables[m];
        const std::size_t w = t.coords.size();
        if (t.codewords.size() != kCodewords * w) {
            throw std::invalid_argument("bandq: TableSpec codewords size mismatch");
        }
        for (std::uint32_t c : t.coords) {
            if (c >= Da) throw std::invalid_argument("bandq: table coordinate out of range");
        }
    }

    CompiledLayout out;
    out.dim = spec.dim;
    out.active_dim = Da;
    out.num_rows = M;

    // 1. Population-weighted centroid anchor in raw and rotated coordinates (L2 only; zero for IP).
    out.raw_anchor.assign(spec.dim, 0.0f);
    out.rot_anchor.assign(Da, 0.0f);

    std::vector<double> list_weights(spec.nlist, 0.0);
    std::size_t total_vecs = 0;
    for (std::size_t l = 0; l < spec.nlist; ++l) {
        const EncodedList& el = db.lists[l];
        const std::size_t n = el.size();
        if (el.scales.size() != n || el.codes.size() != n * code_stride ||
            (!el.norms2.empty() && el.norms2.size() != n)) {
            throw std::invalid_argument("bandq: EncodedList buffer size mismatch");
        }
        total_vecs += n;
    }
    for (std::size_t l = 0; l < spec.nlist; ++l) {
        list_weights[l] = total_vecs > 0
            ? static_cast<double>(db.lists[l].size()) / static_cast<double>(total_vecs)
            : 1.0 / static_cast<double>(spec.nlist);
    }

    if (spec.metric == Metric::L2) {
        std::vector<double> raw_acc(spec.dim, 0.0);
        std::vector<double> rot_acc(Da, 0.0);
        for (std::size_t l = 0; l < spec.nlist; ++l) {
            const double w = list_weights[l];
            const float* c_raw = spec.centroids.data() + l * spec.dim;
            const float* c_rot = rotated_centroids + l * Da;
            for (std::size_t j = 0; j < spec.dim; ++j) raw_acc[j] += w * c_raw[j];
            for (std::size_t j = 0; j < Da; ++j) rot_acc[j] += w * c_rot[j];
        }
        for (std::size_t j = 0; j < spec.dim; ++j) out.raw_anchor[j] = static_cast<float>(raw_acc[j]);
        for (std::size_t j = 0; j < Da; ++j) out.rot_anchor[j] = static_cast<float>(rot_acc[j]);
    }

    // 2. Sample database references uniformly across lists & compute exact codeword marginals `orig_probs`.
    struct DbRef {
        std::uint32_t l;
        std::uint32_t r;
    };
    std::vector<DbRef> sample_refs;
    const std::size_t target_samp = std::min<std::size_t>(total_vecs, 16384);
    if (total_vecs > 0) {
        sample_refs.reserve(target_samp);
        const std::size_t step = std::max<std::size_t>(1, total_vecs / target_samp);
        std::size_t idx = 0;
        std::size_t next_pick = 0;
        for (std::size_t l = 0; l < spec.nlist; ++l) {
            for (std::size_t r = 0; r < db.lists[l].size(); ++r, ++idx) {
                if (idx == next_pick && sample_refs.size() < target_samp) {
                    sample_refs.push_back({static_cast<std::uint32_t>(l), static_cast<std::uint32_t>(r)});
                    next_pick += step;
                }
            }
        }
    }

    std::vector<double> orig_probs(M * kCodewords, 1.0 / static_cast<double>(kCodewords));
    if (!sample_refs.empty()) {
        std::vector<std::uint32_t> counts(M * kCodewords, 0);
        for (const DbRef& ref : sample_refs) {
            const EncodedList& el = db.lists[ref.l];
            for (std::size_t m = 0; m < M; ++m) {
                ++counts[m * kCodewords + read_nibble(el, ref.r, m, M)];
            }
        }
        const double inv_n = 1.0 / static_cast<double>(sample_refs.size());
        for (std::size_t i = 0; i < M * kCodewords; ++i) orig_probs[i] = counts[i] * inv_n;
    }

    // 3. Expected LUT variance per table under `orig_probs` + between-cluster centroid covariance.
    std::vector<double> coord_var(Da, 0.0);
    for (std::size_t m = 0; m < M; ++m) {
        const TableSpec& t = spec.tables[m];
        const std::size_t w = t.coords.size();
        const double* pm = orig_probs.data() + m * kCodewords;
        for (std::size_t j = 0; j < w; ++j) {
            double mu = 0.0;
            for (std::size_t s = 0; s < kCodewords; ++s) mu += pm[s] * t.codewords[s * w + j];
            double vr = 0.0;
            for (std::size_t s = 0; s < kCodewords; ++s) {
                const double df = static_cast<double>(t.codewords[s * w + j]) - mu;
                vr += pm[s] * df * df;
            }
            coord_var[t.coords[j]] += vr;
        }
    }
    for (std::size_t l = 0; l < spec.nlist; ++l) {
        const double w = list_weights[l];
        const float* c_rot = rotated_centroids + l * Da;
        for (std::size_t j = 0; j < Da; ++j) {
            const double df = static_cast<double>(c_rot[j]) - static_cast<double>(out.rot_anchor[j]);
            coord_var[j] += w * df * df;
        }
    }
    {
        std::vector<std::uint32_t> c_ord(Da);
        std::iota(c_ord.begin(), c_ord.end(), 0U);
        std::partial_sort(c_ord.begin(), c_ord.begin() + std::min<std::size_t>(3, Da), c_ord.end(),
                          [&](std::uint32_t a, std::uint32_t b) { return coord_var[a] > coord_var[b]; });
        for (std::size_t k = 0; k < 3; ++k) out.octant_coords[k] = c_ord[std::min(k, Da - 1)];
    }

    std::vector<double> row_expected_var(M, 0.0);
    #pragma omp parallel for num_threads(eff_threads) schedule(dynamic, 4) if(M >= 32)
    for (std::size_t m = 0; m < M; ++m) {
        const TableSpec& t = spec.tables[m];
        const std::size_t w = t.coords.size();
        if (w == 0) continue;
        const double* pm = orig_probs.data() + m * kCodewords;
        std::vector<double> ct(kCodewords * w, 0.0);
        for (std::size_t j = 0; j < w; ++j) {
            double mu = 0.0;
            for (std::size_t s = 0; s < kCodewords; ++s) mu += pm[s] * t.codewords[s * w + j];
            for (std::size_t s = 0; s < kCodewords; ++s) ct[s * w + j] = t.codewords[s * w + j] - mu;
        }

        double v_within = 0.0;
        for (std::size_t s = 0; s < kCodewords; ++s) {
            double acc = 0.0;
            for (std::size_t j = 0; j < w; ++j) acc += coord_var[t.coords[j]] * ct[s * w + j] * ct[s * w + j];
            v_within += pm[s] * acc;
        }

        double v_between = 0.0;
        for (std::size_t l = 0; l < spec.nlist; ++l) {
            const float* c_rot = rotated_centroids + l * Da;
            double l_var = 0.0;
            for (std::size_t s = 0; s < kCodewords; ++s) {
                double dot = 0.0;
                for (std::size_t j = 0; j < w; ++j) {
                    const std::uint32_t cid = t.coords[j];
                    dot += (static_cast<double>(c_rot[cid]) - out.rot_anchor[cid]) * ct[s * w + j];
                }
                l_var += pm[s] * dot * dot;
            }
            v_between += list_weights[l] * l_var;
        }
        row_expected_var[m] = 0.5 * v_within + v_between;
    }

    std::vector<std::size_t> order(M);
    std::iota(order.begin(), order.end(), std::size_t{0});
    std::stable_sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) {
        return row_expected_var[a] > row_expected_var[b];
    });

    // 4. Compile transposed 64B-aligned codeword tables in variance-sorted scan order.
    std::size_t total_width = 0;
    for (const auto& t : spec.tables) total_width += t.coords.size();
    out.transposed_weights.resize(total_width * kCodewords);
    out.rows.resize(M);

    std::size_t w_off = 0;
    for (std::size_t rank = 0; rank < M; ++rank) {
        const std::size_t orig_m = order[rank];
        const TableSpec& t = spec.tables[orig_m];
        const std::size_t w = t.coords.size();

        bool is_contig = true;
        for (std::size_t j = 1; j < w; ++j) {
            if (t.coords[j] != t.coords[0] + j) {
                is_contig = false;
                break;
            }
        }

        CompiledRow cr;
        cr.offset = w > 0 ? t.coords[0] : 0;
        cr.width = static_cast<std::uint32_t>(w);
        cr.weights_offset = static_cast<std::uint32_t>(w_off);
        cr.orig_table = static_cast<std::uint32_t>(orig_m);
        cr.contiguous = is_contig;
        if (!is_contig) {
            cr.coords_offset = static_cast<std::uint32_t>(out.scattered_coords.size());
            out.scattered_coords.insert(out.scattered_coords.end(), t.coords.begin(), t.coords.end());
        }

        float* dst = out.transposed_weights.data() + w_off;
        for (std::size_t j = 0; j < w; ++j) {
            for (std::size_t s = 0; s < kCodewords; ++s) {
                dst[j * kCodewords + s] = t.codewords[s * w + j];
            }
        }
        w_off += w * kCodewords;
        out.rows[rank] = cr;
    }

    // 5. Measure exact empirical prefix/suffix variance scales (`head_var_scale`, `tail_var_scale`)
    //    and per-row true-neighbour standardized alignment (`row_nn_corr`, `z_mean`, `z_var`).
    const std::size_t base_pairs = ((M + 3) & ~std::size_t{3}) / 2;
    out.row_nn_corr.assign(M, 0.0f);
    out.head_var_scale.assign(base_pairs + 1, 1.0f);
    out.tail_var_scale.assign(base_pairs + 1, 1.0f);

    // Gumbel k-th order-statistic baseline for unstructured / small databases.
    const double avg_list_len = spec.nlist > 0
        ? std::max(2.0, static_cast<double>(total_vecs) / static_cast<double>(spec.nlist))
        : 64.0;
    const double n_probe_ref = static_cast<double>(std::min<std::size_t>(16, spec.nlist));
    const double k_ref = std::clamp(static_cast<double>(total_vecs) * 0.00008, 8.0, 80.0);
    const double inv_p = std::max(12.0, (n_probe_ref * avg_list_len) / k_ref);
    const double two_ln = 2.0 * std::log(inv_p);
    const double z_ev = std::sqrt(two_ln) - (std::log(std::log(inv_p)) + 2.53102424697) / (2.0 * std::sqrt(two_ln));
    const double var_ev = 1.64493406685 / two_ln;
    out.z_mean = static_cast<float>(std::max(2.0, z_ev));
    out.z_var  = static_cast<float>(std::max(0.25, var_ev));

    std::vector<float> cent_shifted(spec.nlist * Da, 0.0f);
    std::vector<double> cent_s_norm2(spec.nlist, 0.0);
    for (std::size_t l = 0; l < spec.nlist; ++l) {
        const float* c_rot = rotated_centroids + l * Da;
        double n2 = 0.0;
        for (std::size_t j = 0; j < Da; ++j) {
            const float cs = (spec.metric == Metric::L2) ? (c_rot[j] - out.rot_anchor[j]) : c_rot[j];
            cent_shifted[l * Da + j] = cs;
            n2 += static_cast<double>(cs) * cs;
        }
        cent_s_norm2[l] = n2;
    }

    const std::size_t num_sample_q = (spec.dim > 0) ? (spec.sample_queries.size() / spec.dim) : 0;
    const bool has_sample_q = (num_sample_q >= 8);
    auto obtain_query_vec = [&](std::size_t sample_q_idx, const DbRef& qref, std::vector<float>& q_out) {
        if (has_sample_q) {
            const float* qr = spec.sample_queries.data() + (sample_q_idx % num_sample_q) * spec.dim;
            if (spec.rotation.empty()) {
                for (std::size_t j = 0; j < Da; ++j) q_out[j] = qr[j] - out.rot_anchor[j];
            } else {
                for (std::size_t j = 0; j < Da; ++j) {
                    double acc = 0.0;
                    for (std::size_t i = 0; i < spec.dim; ++i) {
                        acc += static_cast<double>(qr[i]) * static_cast<double>(spec.rotation[i * Da + j]);
                    }
                    q_out[j] = static_cast<float>(acc) - out.rot_anchor[j];
                }
            }
            return;
        }
        const EncodedList& qel = db.lists[qref.l];
        const float raw_qs = qel.scales[qref.r];
        const float qs_clean = (std::isfinite(raw_qs) && raw_qs > 0.0f) ? raw_qs : 0.0f;
        std::fill(q_out.begin(), q_out.end(), 0.0f);
        for (std::size_t m = 0; m < M; ++m) {
            const TableSpec& t = spec.tables[m];
            const std::uint8_t u = read_nibble(qel, qref.r, m, M);
            const std::size_t w = t.coords.size();
            for (std::size_t j = 0; j < w; ++j) q_out[t.coords[j]] += qs_clean * t.codewords[u * w + j];
        }
        const float* q_cs = cent_shifted.data() + qref.l * Da;
        for (std::size_t j = 0; j < Da; ++j) q_out[j] += q_cs[j];
    };

    auto compute_lut_moments = [&](const float* lut_in,
                                   std::vector<double>& r_mu,
                                   std::vector<double>& r_vr,
                                   std::vector<double>* r_max_opt) -> double {
        double marg_tot = 0.0;
        for (std::size_t rank = 0; rank < M; ++rank) {
            const double* pm = orig_probs.data() + out.rows[rank].orig_table * kCodewords;
            const float* lr = lut_in + rank * kCodewords;
            double mu = 0.0, hi = -1e300;
            for (std::size_t s = 0; s < kCodewords; ++s) {
                const double v = static_cast<double>(lr[s]);
                mu += pm[s] * v;
                hi = std::max(hi, v);
            }
            double vr = 0.0;
            for (std::size_t s = 0; s < kCodewords; ++s) {
                const double df = static_cast<double>(lr[s]) - mu;
                vr += pm[s] * df * df;
            }
            r_mu[rank] = mu;
            r_vr[rank] = vr;
            if (r_max_opt) (*r_max_opt)[rank] = hi;
            marg_tot += vr;
        }
        return marg_tot;
    };

    std::vector<double> f_scanned(base_pairs + 1, 0.0);
    if (sample_refs.size() >= 32 && M > 0) {
        const std::size_t Q_s = has_sample_q
            ? std::min<std::size_t>(64, num_sample_q)
            : std::min<std::size_t>(64, sample_refs.size());
        const std::size_t N_x = std::min<std::size_t>(1024, sample_refs.size());
        const std::size_t q_step = std::max<std::size_t>(1, (has_sample_q ? num_sample_q : sample_refs.size()) / Q_s);
        const std::size_t x_step = std::max<std::size_t>(1, sample_refs.size() / N_x);

        std::vector<std::uint8_t> x_codes(N_x * M, 0);
        for (std::size_t xi = 0; xi < N_x; ++xi) {
            const DbRef& ref = sample_refs[(xi * x_step) % sample_refs.size()];
            const EncodedList& el = db.lists[ref.l];
            for (std::size_t rank = 0; rank < M; ++rank) {
                x_codes[xi * M + rank] = read_nibble(el, ref.r, out.rows[rank].orig_table, M);
            }
        }

        std::vector<double> sum_vh_true(base_pairs + 1, 0.0), sum_vh_marg(base_pairs + 1, 0.0);
        std::vector<double> sum_vt_true(base_pairs + 1, 0.0), sum_vt_marg(base_pairs + 1, 0.0);
        std::vector<double> nn_num(M, 0.0), nn_den(M, 0.0);
        std::vector<double> zs_all;
        zs_all.reserve(Q_s * 12);

        #pragma omp parallel num_threads(eff_threads)
        {
            std::vector<double> loc_vh_t(base_pairs + 1, 0.0), loc_vh_m(base_pairs + 1, 0.0);
            std::vector<double> loc_vt_t(base_pairs + 1, 0.0), loc_vt_m(base_pairs + 1, 0.0);
            std::vector<double> loc_num(M, 0.0), loc_den(M, 0.0);
            std::vector<double> loc_zs;
            std::vector<float> q_vec(Da, 0.0f), lut(M * kCodewords, 0.0f);
            std::vector<double> r_mu(M, 0.0), r_vr(M, 0.0), acc_x(N_x, 0.0), rhat_tmp(Da, 0.0);
            std::vector<std::pair<double, std::size_t>> c_ord(spec.nlist);

            #pragma omp for schedule(dynamic, 1)
            for (std::size_t qi = 0; qi < Q_s; ++qi) {
                const DbRef qref = sample_refs[(qi * q_step + 5) % sample_refs.size()];
                obtain_query_vec(qi * q_step, qref, q_vec);
                build_row_lut_scalar(out, q_vec.data(), lut.data());
                (void)compute_lut_moments(lut.data(), r_mu, r_vr, nullptr);

                // Prefix variance sweep `p = 1 .. base_pairs`
                std::fill(acc_x.begin(), acc_x.end(), 0.0);
                double mh = 0.0;
                for (std::size_t p = 1; p <= base_pairs; ++p) {
                    for (std::size_t sub = 0; sub < 2; ++sub) {
                        const std::size_t rank = (p - 1) * 2 + sub;
                        if (rank >= M) continue;
                        mh += r_vr[rank];
                        const float* lr = lut.data() + rank * kCodewords;
                        for (std::size_t xi = 0; xi < N_x; ++xi) acc_x[xi] += lr[x_codes[xi * M + rank]];
                    }
                    double s1 = 0.0, s2 = 0.0;
                    for (double v : acc_x) { s1 += v; s2 += v * v; }
                    s1 /= static_cast<double>(N_x);
                    loc_vh_t[p] += std::max(0.0, s2 / static_cast<double>(N_x) - s1 * s1);
                    loc_vh_m[p] += mh;
                }

                // Suffix variance sweep `p = base_pairs - 1 .. 0`
                std::fill(acc_x.begin(), acc_x.end(), 0.0);
                double mt = 0.0;
                for (std::size_t p = base_pairs; p-- > 0;) {
                    for (int sub = 1; sub >= 0; --sub) {
                        const std::size_t rank = p * 2 + static_cast<std::size_t>(sub);
                        if (rank >= M) continue;
                        mt += r_vr[rank];
                        const float* lr = lut.data() + rank * kCodewords;
                        for (std::size_t xi = 0; xi < N_x; ++xi) acc_x[xi] += lr[x_codes[xi * M + rank]];
                    }
                    double s1 = 0.0, s2 = 0.0;
                    for (double v : acc_x) { s1 += v; s2 += v * v; }
                    s1 /= static_cast<double>(N_x);
                    loc_vt_t[p] += std::max(0.0, s2 / static_cast<double>(N_x) - s1 * s1);
                    loc_vt_m[p] += mt;
                }

                // Multi-cluster top-k neighbour search across top-8 coarse clusters
                double q_n2 = 0.0;
                for (float v : q_vec) q_n2 += static_cast<double>(v) * v;
                for (std::size_t l = 0; l < spec.nlist; ++l) {
                    const float* cs = cent_shifted.data() + l * Da;
                    double dot = 0.0;
                    for (std::size_t j = 0; j < Da; ++j) dot += q_vec[j] * cs[j];
                    c_ord[l] = {(spec.metric == Metric::L2) ? (cent_s_norm2[l] - 2.0 * dot) : (-dot), l};
                }
                const std::size_t n_probe_nn = std::min<std::size_t>(8, spec.nlist);
                std::partial_sort(c_ord.begin(), c_ord.begin() + n_probe_nn, c_ord.end());

                struct NnCand {
                    double d;
                    std::uint32_t l;
                    std::uint32_t r;
                };
                std::vector<NnCand> nn_cands;
                nn_cands.reserve(8192);
                const std::size_t r_step = std::max<std::size_t>(1, static_cast<std::size_t>(avg_list_len / 1024.0));
                const std::uint8_t* q_code_ptr = has_sample_q
                    ? nullptr
                    : (db.lists[qref.l].codes.data() + qref.r * code_stride);

                std::vector<float> clut(M * kCodewords, 0.0f);
                for (std::size_t pb = 0; pb < n_probe_nn; ++pb) {
                    const std::size_t l = c_ord[pb].second;
                    const double ck = c_ord[pb].first;
                    const EncodedList& el = db.lists[l];
                    const float* l_cs = cent_shifted.data() + l * Da;
                    if (spec.metric == Metric::L2) {
                        build_row_lut_scalar(out, l_cs, clut.data());
                    }
                    for (std::size_t r = 0; r < el.size(); r += r_step) {
                        if (!has_sample_q && l == qref.l && r == qref.r) continue;
                        if (!has_sample_q && l == qref.l && std::memcmp(el.codes.data() + r * code_stride, q_code_ptr, code_stride) == 0) continue;
                        double s_tot = 0.0, c_dot = 0.0;
                        for (std::size_t rank = 0; rank < M; ++rank) {
                            const std::uint8_t u = read_nibble(el, r, out.rows[rank].orig_table, M);
                            s_tot += lut[rank * kCodewords + u];
                            c_dot += clut[rank * kCodewords + u];
                        }
                        const double raw_sv = static_cast<double>(el.scales[r]);
                        const double s_val = (std::isfinite(raw_sv) && raw_sv > 0.0) ? raw_sv : 0.0;
                        double d_ex = 0.0;
                        if (spec.metric == Metric::L2) {
                            if (el.norms2.empty()) {
                                auto [vadd, vsc] = eval_vec_affine_meta(spec.metric, out, el, r, l_cs, false, rhat_tmp, nullptr, nullptr);
                                d_ex = ck + vadd + vsc * s_tot;
                            } else {
                                d_ex = ck + static_cast<double>(el.norms2[r]) + 2.0 * s_val * (c_dot - s_tot);
                            }
                            if (q_n2 + d_ex <= 1e-6 * q_n2) continue;
                        } else {
                            d_ex = ck - s_val * s_tot;
                        }
                        nn_cands.push_back({d_ex, static_cast<std::uint32_t>(l), static_cast<std::uint32_t>(r)});
                    }
                }

                const std::size_t k_top = std::min<std::size_t>(nn_cands.size(),
                    std::clamp<std::size_t>(static_cast<std::size_t>(std::round(k_ref * 0.15)), 3, 12));
                if (k_top >= 1) {
                    std::partial_sort(nn_cands.begin(), nn_cands.begin() + k_top, nn_cands.end(),
                                      [](const NnCand& a, const NnCand& b) { return a.d < b.d; });
                    double s1 = 0.0, s2 = 0.0;
                    for (double v : acc_x) { s1 += v; s2 += v * v; }
                    s1 /= static_cast<double>(N_x);
                    const double sd_tot_q = std::sqrt(std::max(1e-20, s2 / static_cast<double>(N_x) - s1 * s1));
                    double mu_tot = 0.0;
                    for (double m : r_mu) mu_tot += m;

                    for (std::size_t ki = 0; ki < k_top; ++ki) {
                        const EncodedList& bel = db.lists[nn_cands[ki].l];
                        double s_tot = 0.0;
                        for (std::size_t rank = 0; rank < M; ++rank) {
                            const double lv = lut[rank * kCodewords + read_nibble(bel, nn_cands[ki].r, out.rows[rank].orig_table, M)];
                            s_tot += lv;
                            loc_num[rank] += (lv - r_mu[rank]);
                            loc_den[rank] += std::sqrt(std::max(0.0, r_vr[rank]));
                        }
                        loc_zs.push_back((s_tot - mu_tot) / sd_tot_q);
                    }
                }
            }

            #pragma omp critical
            {
                for (std::size_t p = 0; p <= base_pairs; ++p) {
                    sum_vh_true[p] += loc_vh_t[p];
                    sum_vh_marg[p] += loc_vh_m[p];
                    sum_vt_true[p] += loc_vt_t[p];
                    sum_vt_marg[p] += loc_vt_m[p];
                }
                for (std::size_t r = 0; r < M; ++r) {
                    nn_num[r] += loc_num[r];
                    nn_den[r] += loc_den[r];
                }
                zs_all.insert(zs_all.end(), loc_zs.begin(), loc_zs.end());
            }
        }

        for (std::size_t p = 1; p <= base_pairs; ++p) {
            if (sum_vh_marg[p] > 1e-20) {
                out.head_var_scale[p] = static_cast<float>(std::clamp(sum_vh_true[p] / sum_vh_marg[p], 0.2, 8.0));
            }
        }
        for (std::size_t p = 0; p < base_pairs; ++p) {
            if (sum_vt_marg[p] > 1e-20) {
                out.tail_var_scale[p] = static_cast<float>(std::clamp(sum_vt_true[p] / sum_vt_marg[p], 0.2, 8.0));
            }
            if (sum_vt_true[0] > 1e-20) {
                f_scanned[p] = std::clamp(1.0 - sum_vt_true[p] / sum_vt_true[0], 0.0, 1.0);
            }
        }
        f_scanned[base_pairs] = 1.0;

        // Window-smooth `nn_num / nn_den` in variance-sorted scan order to suppress Monte Carlo variance.
        const std::size_t win = std::clamp<std::size_t>(M / 24, 2, 16);
        for (std::size_t r = 0; r < M; ++r) {
            const std::size_t lo = r > win ? (r - win) : 0;
            const std::size_t hi = std::min(M, r + win + 1);
            double sn = 0.0, sd = 0.0;
            for (std::size_t k = lo; k < hi; ++k) {
                sn += nn_num[k];
                sd += nn_den[k];
            }
            out.row_nn_corr[r] = sd > 1e-20 ? static_cast<float>(std::clamp(sn / sd, 0.0, 1.0)) : 0.0f;
        }

        if (zs_all.size() >= 8) {
            double zm = 0.0;
            for (double v : zs_all) zm += v;
            zm /= static_cast<double>(zs_all.size());
            double zv = 0.0;
            for (double v : zs_all) {
                const double d = v - zm;
                zv += d * d;
            }
            zv /= static_cast<double>(zs_all.size());
            out.z_mean = static_cast<float>(std::max(static_cast<double>(out.z_mean), zm));
            out.z_var  = static_cast<float>(std::clamp(std::max(static_cast<double>(out.z_var), zv), 0.25, 9.0));
        }
    } else {
        for (std::size_t p = 0; p <= base_pairs; ++p) {
            f_scanned[p] = static_cast<double>(p) / static_cast<double>(std::max<std::size_t>(1, base_pairs));
        }
    }

    // 6. Measure empirical 32-lane octant-grouped tile survival `S_tile[0 .. G]` AND per-vector
    //    survival `S_vec[0 .. G]`, then solve unified dynamic re-tiling cycle-cost optimization
    //    for `head_pairs`, 16-pair dynamic `tail_pairs`, and 1D Bellman-DP `ckpt_pairs`.
    const std::size_t G = base_pairs / 2;
    if (base_pairs <= 16) {
        out.head_pairs = base_pairs;
        out.tail_pairs = 0;
        out.pair_count = base_pairs;
        out.padded_rows = base_pairs * 2;
    } else {
        std::vector<double> S_tile(G + 1, 1.0);
        std::vector<double> S_vec(G + 1, 1.0);

        if (sample_refs.size() >= 64) {
            const std::size_t q_pool = has_sample_q ? num_sample_q : sample_refs.size();
            const std::size_t Q_dp = std::min<std::size_t>(16, q_pool);
            const std::size_t qd_step = std::max<std::size_t>(1, q_pool / Q_dp);
            std::vector<double> alive_sum(G + 1, 0.0);
            std::vector<double> alive_vec_sum(G + 1, 0.0);
            double tile_cnt = 0.0;

            #pragma omp parallel num_threads(eff_threads)
            {
                std::vector<double> loc_alive(G + 1, 0.0);
                std::vector<double> loc_alive_vec(G + 1, 0.0);
                double loc_cnt = 0.0;
                std::vector<float> q_vec(Da, 0.0f), lut(M * kCodewords, 0.0f);
                std::vector<double> r_mu(M, 0.0), r_vr(M, 0.0), r_max(M, 0.0), rhat_tmp(Da, 0.0);
                std::vector<std::pair<double, std::size_t>> c_ord(spec.nlist);

                #pragma omp for schedule(dynamic, 1)
                for (std::size_t qi = 0; qi < Q_dp; ++qi) {
                    const DbRef qref = sample_refs[(qi * qd_step + 11) % sample_refs.size()];
                    obtain_query_vec(qi * qd_step, qref, q_vec);
                    build_row_lut_scalar(out, q_vec.data(), lut.data());
                    const double marg_tot = compute_lut_moments(lut.data(), r_mu, r_vr, &r_max);

                    const double V_tot = marg_tot * static_cast<double>(out.tail_var_scale[0]);
                    std::vector<double> tb(G + 1, 0.0);
                    double tmax = 0.0, tmean = 0.0, tmarg = 0.0, tshift = 0.0;
                    for (std::size_t g = G; g-- > 0;) {
                        for (int sub = 3; sub >= 0; --sub) {
                            const std::size_t rank = g * 4 + static_cast<std::size_t>(sub);
                            if (rank >= M) continue;
                            tmax += r_max[rank];
                            tmean += r_mu[rank];
                            tmarg += r_vr[rank];
                            tshift += static_cast<double>(out.row_nn_corr[rank]) * std::sqrt(std::max(0.0, r_vr[rank]));
                        }
                        if (g == 0) {
                            tb[0] = tmax;
                        } else {
                            const std::size_t p = g * 2;
                            const double V_tail = tmarg * static_cast<double>(out.tail_var_scale[p]);
                            const double V_head = std::max(0.0, marg_tot - tmarg) * static_cast<double>(out.head_var_scale[p]);
                            const double denom = 2.0 * std::sqrt(std::max(1e-30, V_tot * V_tail));
                            const double rho = (V_tot > 0.0 && V_tail > 0.0)
                                ? std::clamp((V_tot + V_tail - V_head) / denom, 0.0, 1.0)
                                : 0.0;
                            const double shift = std::max(tshift, static_cast<double>(out.z_mean) * rho * std::sqrt(V_tail));
                            const double cvar = std::max(0.0, (1.0 + (static_cast<double>(out.z_var) - 1.0) * rho * rho) * V_tail);
                            tb[g] = std::min(tmax, tmean + shift + 3.0 * std::sqrt(cvar));
                        }
                    }

                    for (std::size_t l = 0; l < spec.nlist; ++l) {
                        const float* cs = cent_shifted.data() + l * Da;
                        double dot = 0.0;
                        for (std::size_t j = 0; j < Da; ++j) dot += q_vec[j] * cs[j];
                        c_ord[l] = {(spec.metric == Metric::L2) ? (cent_s_norm2[l] - 2.0 * dot) : (-dot), l};
                    }
                    const std::size_t P_dp = std::min<std::size_t>(100, spec.nlist);
                    std::partial_sort(c_ord.begin(), c_ord.begin() + P_dp, c_ord.end());

                    std::vector<double> sub_d;
                    const std::size_t P_thr = std::min<std::size_t>(32, P_dp);
                    const std::size_t thr_stride = std::max<std::size_t>(1, static_cast<std::size_t>(avg_list_len / 64.0));
                    std::vector<float> clut(M * kCodewords, 0.0f);
                    for (std::size_t pb = 0; pb < P_thr; ++pb) {
                        const std::size_t l = c_ord[pb].second;
                        const double ck = c_ord[pb].first;
                        const EncodedList& el = db.lists[l];
                        const float* l_cs = cent_shifted.data() + l * Da;
                        if (spec.metric == Metric::L2) {
                            build_row_lut_scalar(out, l_cs, clut.data());
                        }
                        for (std::size_t r = 0; r < el.size(); r += thr_stride) {
                            if (!has_sample_q && l == qref.l && r == qref.r) continue;
                            double stot = 0.0, cdot = 0.0;
                            for (std::size_t rank = 0; rank < M; ++rank) {
                                const std::uint8_t u = read_nibble(el, r, out.rows[rank].orig_table, M);
                                stot += lut[rank * kCodewords + u];
                                cdot += clut[rank * kCodewords + u];
                            }
                            const double raw_sv = static_cast<double>(el.scales[r]);
                            const double sv = (std::isfinite(raw_sv) && raw_sv > 0.0) ? raw_sv : 0.0;
                            double dex = 0.0;
                            if (spec.metric == Metric::L2 && !el.norms2.empty()) {
                                dex = ck + static_cast<double>(el.norms2[r]) + 2.0 * sv * (cdot - stot);
                            } else {
                                auto [vadd, vsc] = eval_vec_affine_meta(spec.metric, out, el, r, l_cs, false, rhat_tmp, nullptr, nullptr);
                                dex = ck + vadd + vsc * stot;
                            }
                            sub_d.push_back(dex);
                        }
                    }
                    if (sub_d.size() < 8) continue;
                    const std::size_t k_idx = std::min(sub_d.size() - 1,
                        std::max<std::size_t>(1, static_cast<std::size_t>(std::round(k_ref / static_cast<double>(thr_stride)))));
                    std::nth_element(sub_d.begin(), sub_d.begin() + k_idx, sub_d.end());
                    const double thr_q = sub_d[k_idx];

                    struct SampleLane {
                        double base;
                        double sc;
                        std::uint8_t oct;
                        std::vector<std::uint8_t> codes;
                    };
                    const std::size_t p_step = std::max<std::size_t>(1, P_dp / 10);
                    for (std::size_t pb = 0; pb < P_dp; pb += p_step) {
                        const std::size_t l = c_ord[pb].second;
                        const double ck = c_ord[pb].first;
                        const EncodedList& el = db.lists[l];
                        if (el.size() < 4) continue;
                        const float* l_cs = cent_shifted.data() + l * Da;
                        const std::size_t take = std::min<std::size_t>(el.size(), 512);
                        const std::size_t take_stride = std::max<std::size_t>(1, el.size() / take);
                        std::vector<SampleLane> cand;
                        cand.reserve(take);
                        for (std::size_t r = 0; r < el.size() && cand.size() < take; r += take_stride) {
                            SampleLane sl;
                            sl.codes.resize(M);
                            auto [vadd, vsc] = eval_vec_affine_meta(spec.metric, out, el, r, l_cs, false, rhat_tmp, sl.codes.data(), &sl.oct);
                            sl.base = ck + vadd;
                            sl.sc = vsc;
                            cand.push_back(std::move(sl));
                        }
                        if (spec.metric == Metric::L2) {
                            std::sort(cand.begin(), cand.end(), [](const SampleLane& a, const SampleLane& b) {
                                return a.base < b.base;
                            });
                            const std::size_t band_sz = std::min<std::size_t>(cand.size(), 8 * kTileSize);
                            for (std::size_t b0 = 0; b0 < cand.size(); b0 += band_sz) {
                                const std::size_t b1 = std::min(cand.size(), b0 + band_sz);
                                std::stable_sort(cand.begin() + b0, cand.begin() + b1, [](const SampleLane& a, const SampleLane& b) {
                                    return a.oct < b.oct;
                                });
                            }
                        } else {
                            std::stable_sort(cand.begin(), cand.end(), [](const SampleLane& a, const SampleLane& b) {
                                return a.oct < b.oct;
                            });
                        }
                        for (std::size_t t0 = 0; t0 < cand.size(); t0 += kTileSize) {
                            const std::size_t tlen = std::min<std::size_t>(kTileSize, cand.size() - t0);
                            std::vector<double> pref(tlen, 0.0);
                            for (std::size_t g = 0; g <= G; ++g) {
                                if (g > 0) {
                                    for (std::size_t sub = 0; sub < 4; ++sub) {
                                        const std::size_t rank = (g - 1) * 4 + sub;
                                        if (rank >= M) continue;
                                        const float* lr = lut.data() + rank * kCodewords;
                                        for (std::size_t i = 0; i < tlen; ++i) pref[i] += lr[cand[t0 + i].codes[rank]];
                                    }
                                }
                                std::size_t live_cnt = 0;
                                for (std::size_t i = 0; i < tlen; ++i) {
                                    if (cand[t0 + i].base + cand[t0 + i].sc * (pref[i] + tb[g]) <= thr_q) {
                                        ++live_cnt;
                                    }
                                }
                                if (live_cnt > 0) loc_alive[g] += 1.0;
                                loc_alive_vec[g] += static_cast<double>(live_cnt) / static_cast<double>(tlen);
                            }
                            loc_cnt += 1.0;
                        }
                    }
                }

                #pragma omp critical
                {
                    for (std::size_t g = 0; g <= G; ++g) {
                        alive_sum[g] += loc_alive[g];
                        alive_vec_sum[g] += loc_alive_vec[g];
                    }
                    tile_cnt += loc_cnt;
                }
            }

            if (tile_cnt > 0.0) {
                S_tile[0] = 1.0;
                S_vec[0] = 1.0;
                for (std::size_t g = 1; g <= G; ++g) {
                    S_tile[g] = std::min(S_tile[g - 1], alive_sum[g] / tile_cnt);
                    S_vec[g] = std::min(S_vec[g - 1], alive_vec_sum[g] / tile_cnt);
                }
            }
        } else {
            for (std::size_t g = 1; g <= G; ++g) {
                S_vec[g] = std::pow(1.0 - f_scanned[g * 2], 3.5);
                S_tile[g] = 1.0 - std::pow(1.0 - S_vec[g], 32.0);
            }
        }

        // Backward 1D Bellman DP solver for static 32-lane Phase A (`[0, g_end)`):
        auto solve_head_dp = [&](std::size_t g_end, std::vector<std::uint32_t>* out_ckpts) -> double {
            if (g_end == 0) return 0.0;
            constexpr double kGroupCost    = 1.0;
            constexpr double kHeadCkptCost = 0.35;
            std::vector<double> dp(g_end + 1, 0.0);
            std::vector<std::size_t> nxt(g_end + 1, g_end);
            for (std::size_t g = g_end; g-- > 0;) {
                double best = S_tile[g] * kGroupCost * static_cast<double>(g_end - g);
                std::size_t best_ng = g_end;
                for (std::size_t ng = g + 5; ng + 4 <= g_end; ++ng) {
                    const double c = S_tile[g] * (kGroupCost * static_cast<double>(ng - g) + kHeadCkptCost) + dp[ng];
                    if (c < best) { best = c; best_ng = ng; }
                }
                dp[g] = best;
                nxt[g] = best_ng;
            }
            if (out_ckpts) {
                for (std::size_t g = nxt[0]; g < g_end; g = nxt[g]) {
                    out_ckpts->push_back(static_cast<std::uint32_t>(g * 2));
                }
            }
            return dp[0];
        };

        // Enumerate zero-padding 16-pair dynamic tail block counts `B` (`hp = base_pairs - 16 * B` is always even):
        constexpr std::size_t kTailBlockGroups    = kTailBlockPairs / 2;
        constexpr std::size_t kMaxHeadPairsInDist = 64;
        constexpr std::size_t kMaxHeadPairsSampled = 96;
        constexpr double kTransitionTileCost      = 1.2;
        constexpr double kTransitionVecCost       = 18.0;
        constexpr double kDynGroupVecCost         = 2.4;
        constexpr double kDynClusterFloor         = 3.5;
        constexpr double kDynMultiBlockCompress   = 8.0;
        constexpr double kRegFastPathLanes        = 16.0;

        const std::size_t min_hp = (base_pairs >= 32) ? 16 : 8;
        const std::size_t max_hp = has_sample_q ? kMaxHeadPairsSampled : kMaxHeadPairsInDist;
        const double t_tiles = std::max(1.0, avg_list_len / static_cast<double>(kTileSize));
        const double n_list  = t_tiles * static_cast<double>(kTileSize);

        auto eval_candidate = [&](std::size_t B) -> double {
            const std::size_t hp_cand = base_pairs - kTailBlockPairs * B;
            const std::size_t gh = hp_cand / 2;
            double cost = solve_head_dp(gh, nullptr);
            if (B == 0) return cost;
            // Phase A -> Phase B mask compaction, L1 survivor tail prefetch & register load overhead:
            cost += kTransitionTileCost * S_tile[gh] + kTransitionVecCost * S_vec[gh];
            // Phase B 16-pair (8-group) dynamic transpose blocks:
            for (std::size_t b = 0; b < B; ++b) {
                const std::size_t gb = gh + b * kTailBlockGroups;
                const double sv = S_vec[gb];
                const double p_clust = 1.0 - std::exp(-n_list * sv);
                cost += static_cast<double>(kTailBlockGroups) * (kDynGroupVecCost * sv)
                      + (kDynClusterFloor / t_tiles) * p_clust;
                if (b + 1 < B && n_list * sv > kRegFastPathLanes) {
                    cost += kDynMultiBlockCompress * (sv - kRegFastPathLanes / n_list);
                }
            }
            return cost;
        };

        std::size_t best_B = 0;
        double best_cost = 1e300;
        bool any_dyn = false;
        for (std::size_t B = 1; B * kTailBlockPairs < base_pairs; ++B) {
            const std::size_t hp_cand = base_pairs - B * kTailBlockPairs;
            if (hp_cand < min_hp) break;
            if (hp_cand > max_hp) continue;
            any_dyn = true;
            const double c = eval_candidate(B);
            if (c < best_cost) {
                best_cost = c;
                best_B = B;
            }
        }
        if (!any_dyn || (base_pairs < 32 && eval_candidate(0) < best_cost)) {
            best_B = 0;
        }

        out.tail_pairs = best_B * kTailBlockPairs;
        out.head_pairs = base_pairs - out.tail_pairs;
        out.pair_count = base_pairs;
        out.padded_rows = base_pairs * 2;

        solve_head_dp(out.head_pairs / 2, &out.ckpt_pairs);
        for (std::size_t b = 0; b < best_B; ++b) {
            out.ckpt_pairs.push_back(static_cast<std::uint32_t>(out.head_pairs + b * kTailBlockPairs));
        }
    }

    out.head_var_scale.resize(out.pair_count + 1, out.head_var_scale.back());
    out.tail_var_scale.resize(out.pair_count + 1, 1.0f);
    out.row_probs.resize(out.padded_rows * kCodewords);
    for (std::size_t r = 0; r < out.padded_rows; ++r) {
        float* dst = out.row_probs.data() + r * kCodewords;
        if (r < M) {
            const double* src_p = orig_probs.data() + out.rows[r].orig_table * kCodewords;
            for (std::size_t s = 0; s < kCodewords; ++s) dst[s] = static_cast<float>(src_p[s]);
        } else {
            for (std::size_t s = 0; s < kCodewords; ++s) dst[s] = 1.0f / static_cast<float>(kCodewords);
        }
    }

    return out;
}

PackedList pack_list(const CodebookSpec& spec,
                     const CompiledLayout& layout,
                     const EncodedList& src,
                     const float* rotated_centroid,
                     std::uint32_t global_slot_base,
                     VectorId* slot_ids_dst) {
    const std::size_t n = src.size();
    if (src.scales.size() != n) {
        throw std::invalid_argument("bandq: EncodedList scales size must equal ids size");
    }
    if (!src.norms2.empty() && src.norms2.size() != n) {
        throw std::invalid_argument("bandq: EncodedList norms2 size must be empty or equal ids size");
    }
    const std::size_t M = layout.num_rows;
    const std::size_t expected_code_bytes = n * ((M + 1) >> 1);
    if (src.codes.size() != expected_code_bytes) {
        throw std::invalid_argument("bandq: EncodedList codes buffer size mismatch");
    }

    PackedList out;
    out.real_size = n;
    out.slot_base = global_slot_base;
    if (n == 0) {
        out.tile_count = 0;
        return out;
    }

    const std::size_t padded = (n + kTileSize - 1) & ~(kTileSize - 1);
    out.tile_count = padded / kTileSize;
    out.meta.resize(out.tile_count);
    out.head_codes.resize(padded * layout.head_pairs);
    out.tail_codes.resize(padded * layout.tail_pairs);
    if (!out.head_codes.empty()) std::memset(out.head_codes.data(), 0, out.head_codes.size());
    if (!out.tail_codes.empty()) std::memset(out.tail_codes.data(), 0, out.tail_codes.size());

    // Compute exact affine metadata and octant key per vector purely from `(codes, scale)`.
    std::vector<float> vec_add(n, 0.0f);
    std::vector<float> vec_scale(n, 0.0f);
    std::vector<std::uint8_t> vec_octant(n, 0);
    std::vector<double> rhat(layout.active_dim, 0.0);

    std::vector<float> cent_shift(layout.active_dim, 0.0f);
    if (spec.metric == Metric::L2) {
        for (std::size_t j = 0; j < layout.active_dim; ++j) {
            cent_shift[j] = rotated_centroid[j] - layout.rot_anchor[j];
        }
    }

    for (std::size_t r = 0; r < n; ++r) {
        auto [vadd, vsc] = eval_vec_affine_meta(spec.metric, layout, src, r, cent_shift.data(),
                                                /*strict_scale=*/true, rhat, nullptr, &vec_octant[r]);
        vec_add[r] = vadd;
        vec_scale[r] = vsc;
    }

    // Order vectors within list:
    //   1. Sort ascending by `vec_add` (or `id` for IP).
    //   2. Keep the first 2 tiles (64 vectors) in pure `vec_add` order for instant TopK threshold warmup;
    //      group subsequent 256-vector norm bands by 3D Gray-coded octant so all 32 lanes in a tile
    //      share both similar norm AND the same angular octant (dying together at early checkpoints!).
    std::vector<std::size_t> order(n);
    std::iota(order.begin(), order.end(), std::size_t{0});
    if (spec.metric == Metric::L2) {
        std::sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) {
            if (vec_add[a] != vec_add[b]) return vec_add[a] < vec_add[b];
            return src.ids[a] < src.ids[b];
        });
        constexpr std::size_t kWarmRows = 2 * kTileSize;
        constexpr std::size_t kBandRows = 8 * kTileSize;  // 256 vectors = 8 tiles (1 tile per octant on avg)
        if (n > kWarmRows + kTileSize) {
            for (std::size_t lo = kWarmRows; lo < n; lo += kBandRows) {
                const std::size_t hi = std::min(n, lo + kBandRows);
                if (hi - lo > kTileSize) {
                    std::stable_sort(order.begin() + lo, order.begin() + hi,
                                     [&](std::size_t a, std::size_t b) {
                                         return vec_octant[a] < vec_octant[b];
                                     });
                }
            }
        }
    } else {
        // For InnerProduct (`vec_add == 0`), sort largest `|scale|` first within octant bands.
        std::sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) {
            if (vec_octant[a] != vec_octant[b]) return vec_octant[a] < vec_octant[b];
            if (vec_scale[a] != vec_scale[b]) return vec_scale[a] < vec_scale[b];
            return src.ids[a] < src.ids[b];
        });
    }

    // Initialize padded tile metadata (dead padding lanes get `+inf` add and `0` scale).
    for (std::size_t t = 0; t < out.tile_count; ++t) {
        TileMeta& tm = out.meta[t];
        for (std::size_t l = 0; l < kTileSize; ++l) {
            tm.add[l] = std::numeric_limits<float>::infinity();
            tm.scale[l] = 0.0f;
        }
    }

    for (std::size_t i = 0; i < padded; ++i) slot_ids_dst[i] = kInvalidId;
    const std::size_t head_rows = layout.head_pairs * 2;
    for (std::size_t pos = 0; pos < n; ++pos) {
        const std::size_t r = order[pos];
        const std::size_t tile = pos / kTileSize;
        const std::size_t lane = pos % kTileSize;

        out.meta[tile].add[lane] = vec_add[r];
        out.meta[tile].scale[lane] = vec_scale[r];
        slot_ids_dst[pos] = src.ids[r];

        for (std::size_t pair = 0; pair < layout.head_pairs; ++pair) {
            const std::size_t r0 = pair * 2;
            const std::size_t r1 = r0 + 1;
            const std::uint8_t c0 = r0 < M ? read_nibble(src, r, layout.rows[r0].orig_table, M) : 0;
            const std::uint8_t c1 = r1 < M ? read_nibble(src, r, layout.rows[r1].orig_table, M) : 0;
            const std::size_t even_pair = pair & ~std::size_t{1};
            std::uint8_t* group = out.head_codes.data() + (tile * layout.head_pairs + even_pair) * kTileSize;
            pack_group_pair(c0, c1, lane, pair, group);
        }

        if (layout.tail_pairs > 0) {
            std::uint8_t* dst = out.tail_codes.data() + pos * layout.tail_pairs;
            for (std::size_t tp = 0; tp < layout.tail_pairs; ++tp) {
                const std::size_t r0 = head_rows + tp * 2;
                const std::size_t r1 = r0 + 1;
                const std::uint8_t c0 = r0 < M ? read_nibble(src, r, layout.rows[r0].orig_table, M) : 0;
                const std::uint8_t c1 = r1 < M ? read_nibble(src, r, layout.rows[r1].orig_table, M) : 0;
                dst[tp] = static_cast<std::uint8_t>((c0 & 0x0fU) | ((c1 & 0x0fU) << 4));
            }
        }
    }

    return out;
}

}  // namespace bandq::detail
