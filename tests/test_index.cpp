#include "bandq.hpp"
#include "cpu_check.hpp"
#include "layout.hpp"
#include "../bench/fvecs_io.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <numeric>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace {

inline void check_true_impl(bool ok, const char* expr, int line) {
    if (!ok) {
        std::fprintf(stderr, "[FAIL] Assertion failed at line %d: %s\n", line, expr);
        std::abort();
    }
}
#define CHECK_TRUE(expr) check_true_impl((expr), #expr, __LINE__)

// Exact brute-force reference scorer over `CodebookSpec` + `EncodedDatabase`
// to verify zero accuracy loss across L2, InnerProduct, contiguous Banded-AQ chains,
// scattered private coset LUTs, active_dim < dim, single-query and large batches.
struct ReferenceOracle {
    const bandq::detail::CodebookSpec& spec;
    const bandq::detail::EncodedDatabase& db;
    std::vector<std::vector<float>> recon_raw;  // [list][row * dim]: exact `c_l + s_x * (rhat_x * R^T)`
    std::vector<std::vector<float>> base_add;   // [list][row]: exact `||c_l||^2 + norms2 + 2 s_x <c_l, rhat_raw>`

    ReferenceOracle(const bandq::detail::CodebookSpec& s, const bandq::detail::EncodedDatabase& d)
        : spec(s), db(d) {
        const std::size_t D = spec.dim;
        const std::size_t Da = spec.active_dim;
        const std::size_t M = spec.tables.size();
        const std::size_t stride = (M + 1) >> 1;
        recon_raw.resize(spec.nlist);
        base_add.resize(spec.nlist);

        for (std::size_t l = 0; l < spec.nlist; ++l) {
            const bandq::detail::EncodedList& el = db.lists[l];
            const std::size_t n = el.size();
            recon_raw[l].assign(n * D, 0.0f);
            base_add[l].assign(n, 0.0f);
            const float* cent = spec.centroids.data() + l * D;
            double cent_n2 = 0.0;
            for (std::size_t i = 0; i < D; ++i) cent_n2 += static_cast<double>(cent[i]) * cent[i];

            for (std::size_t r = 0; r < n; ++r) {
                std::vector<double> rhat_act(Da, 0.0);
                for (std::size_t m = 0; m < M; ++m) {
                    const std::uint8_t b = el.codes[r * stride + (m >> 1)];
                    const std::uint8_t code = (m & 1U) ? (b >> 4) : (b & 0x0fU);
                    const auto& tbl = spec.tables[m];
                    const std::size_t w = tbl.coords.size();
                    for (std::size_t j = 0; j < w; ++j) {
                        rhat_act[tbl.coords[j]] += tbl.codewords[code * w + j];
                    }
                }

                std::vector<double> rhat_raw_v(D, 0.0);
                if (spec.rotation.empty()) {
                    for (std::size_t j = 0; j < Da; ++j) rhat_raw_v[j] = rhat_act[j];
                } else {
                    for (std::size_t i = 0; i < D; ++i) {
                        double s_acc = 0.0;
                        for (std::size_t j = 0; j < Da; ++j) {
                            s_acc += static_cast<double>(spec.rotation[i * Da + j]) * rhat_act[j];
                        }
                        rhat_raw_v[i] = s_acc;
                    }
                }

                const double scale = std::max(0.0, static_cast<double>(el.scales[r]));
                double rhat_n2 = 0.0;
                double c_dot = 0.0;
                for (std::size_t j = 0; j < Da; ++j) rhat_n2 += rhat_act[j] * rhat_act[j];
                for (std::size_t i = 0; i < D; ++i) {
                    c_dot += static_cast<double>(cent[i]) * rhat_raw_v[i];
                    recon_raw[l][r * D + i] = static_cast<float>(cent[i] + scale * rhat_raw_v[i]);
                }
                const double rn2 = el.norms2.empty() ? (scale * scale * rhat_n2) : static_cast<double>(el.norms2[r]);
                base_add[l][r] = static_cast<float>(cent_n2 + rn2 + 2.0 * scale * c_dot);
            }
        }
    }

    void search_exact(const float* q, std::size_t nprobe, std::size_t top_k,
                      std::vector<bandq::VectorId>& out_ids,
                      std::vector<float>& out_scores) const {
        const std::size_t D = spec.dim;
        std::vector<std::pair<double, std::size_t>> c_dists(spec.nlist);
        double q_n2 = 0.0;
        for (std::size_t i = 0; i < D; ++i) q_n2 += static_cast<double>(q[i]) * q[i];

        for (std::size_t l = 0; l < spec.nlist; ++l) {
            const float* cent = spec.centroids.data() + l * D;
            if (spec.metric == bandq::Metric::L2) {
                double d2 = 0.0;
                for (std::size_t i = 0; i < D; ++i) {
                    const double df = static_cast<double>(q[i]) - cent[i];
                    d2 += df * df;
                }
                c_dists[l] = {d2, l};
            } else {
                double ip = 0.0;
                for (std::size_t i = 0; i < D; ++i) ip += static_cast<double>(q[i]) * cent[i];
                c_dists[l] = {-ip, l};
            }
        }
        std::partial_sort(c_dists.begin(), c_dists.begin() + std::min(nprobe, spec.nlist), c_dists.end());

        std::vector<std::pair<float, bandq::VectorId>> cands;
        for (std::size_t p = 0; p < std::min(nprobe, spec.nlist); ++p) {
            const std::size_t l = c_dists[p].second;
            const auto& el = db.lists[l];
            for (std::size_t r = 0; r < el.size(); ++r) {
                const float* y = recon_raw[l].data() + r * D;
                double dot = 0.0;
                for (std::size_t i = 0; i < D; ++i) dot += static_cast<double>(q[i]) * y[i];
                const float score = (spec.metric == bandq::Metric::L2)
                    ? static_cast<float>(q_n2 + static_cast<double>(base_add[l][r]) - 2.0 * dot)
                    : static_cast<float>(-dot);
                cands.emplace_back(score, el.ids[r]);
            }
        }
        std::sort(cands.begin(), cands.end());
        out_ids.assign(top_k, bandq::kInvalidId);
        out_scores.assign(top_k, spec.metric == bandq::Metric::L2
            ? std::numeric_limits<float>::infinity()
            : -std::numeric_limits<float>::infinity());
        for (std::size_t i = 0; i < std::min(top_k, cands.size()); ++i) {
            out_ids[i] = cands[i].second;
            out_scores[i] = (spec.metric == bandq::Metric::L2) ? cands[i].first : -cands[i].first;
        }
    }
};

std::vector<float> random_orthonormal(std::size_t dim, std::size_t active_dim, std::mt19937& rng) {
    std::normal_distribution<double> nd(0.0, 1.0);
    std::vector<double> cols(active_dim * dim);
    for (std::size_t c = 0; c < active_dim; ++c) {
        for (std::size_t r = 0; r < dim; ++r) cols[c * dim + r] = nd(rng);
        for (std::size_t p = 0; p < c; ++p) {
            double dot = 0.0;
            for (std::size_t r = 0; r < dim; ++r) dot += cols[c * dim + r] * cols[p * dim + r];
            for (std::size_t r = 0; r < dim; ++r) cols[c * dim + r] -= dot * cols[p * dim + r];
        }
        double nrm = 0.0;
        for (std::size_t r = 0; r < dim; ++r) nrm += cols[c * dim + r] * cols[c * dim + r];
        nrm = std::sqrt(nrm);
        for (std::size_t r = 0; r < dim; ++r) cols[c * dim + r] /= nrm;
    }
    std::vector<float> rot(dim * active_dim);
    for (std::size_t r = 0; r < dim; ++r) {
        for (std::size_t c = 0; c < active_dim; ++c) {
            rot[r * active_dim + c] = static_cast<float>(cols[c * dim + r]);
        }
    }
    return rot;
}

void run_synthetic_suite(const char* name,
                         bandq::Metric metric,
                         std::size_t dim,
                         std::size_t active_dim,
                         std::size_t num_chain_tables,
                         std::size_t num_scattered_tables,
                         std::size_t nlist,
                         std::size_t n_vecs) {
    std::mt19937 rng(42 + dim + num_chain_tables);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::uniform_real_distribution<float> ud(0.6f, 1.4f);

    bandq::detail::CodebookSpec spec;
    spec.dim = dim;
    spec.active_dim = active_dim;
    spec.nlist = nlist;
    spec.metric = metric;
    spec.centroids.resize(nlist * dim);
    for (float& v : spec.centroids) v = 3.0f * nd(rng) + 5.0f;
    spec.rotation = random_orthonormal(dim, active_dim, rng);

    for (std::size_t m = 0; m < num_chain_tables; ++m) {
        bandq::detail::TableSpec ts;
        const std::size_t start = (m * (active_dim - 5)) / std::max<std::size_t>(1, num_chain_tables);
        const std::size_t w = std::min<std::size_t>(6, active_dim - start);
        for (std::size_t j = 0; j < w; ++j) ts.coords.push_back(static_cast<std::uint32_t>(start + j));
        ts.codewords.resize(16 * w);
        const float amp = std::exp(-0.02f * static_cast<float>(m));
        for (float& v : ts.codewords) v = amp * 0.25f * nd(rng);
        spec.tables.push_back(std::move(ts));
    }
    for (std::size_t m = 0; m < num_scattered_tables; ++m) {
        bandq::detail::TableSpec ts;
        std::set<std::uint32_t> picked;
        while (picked.size() < 4) picked.insert(static_cast<std::uint32_t>(rng() % active_dim));
        ts.coords.assign(picked.begin(), picked.end());
        ts.codewords.resize(16 * 4);
        for (float& v : ts.codewords) v = 0.15f * nd(rng);
        spec.tables.push_back(std::move(ts));
    }

    const std::size_t M = spec.tables.size();
    const std::size_t packed_bytes = (M + 1) >> 1;
    bandq::detail::EncodedDatabase db;
    db.lists.resize(nlist);
    for (std::size_t i = 0; i < n_vecs; ++i) {
        const std::size_t l = i % nlist;
        auto& el = db.lists[l];
        el.ids.push_back(static_cast<bandq::VectorId>(i));
        el.scales.push_back(ud(rng));
        for (std::size_t b = 0; b < packed_bytes; ++b) {
            const std::uint8_t lo = static_cast<std::uint8_t>(rng() & 15U);
            const std::uint8_t hi = (2 * b + 1 < M) ? static_cast<std::uint8_t>(rng() & 15U) : 0U;
            el.codes.push_back(static_cast<std::uint8_t>(lo | (hi << 4)));
        }
    }

    ReferenceOracle oracle(spec, db);
    auto spec_main = spec;
    auto db_main = db;
    bandq::Index index(std::move(spec_main), std::move(db_main), 8);
    CHECK_TRUE(db_main.lists.empty());

    const std::size_t nq = 300;
    std::vector<float> queries(nq * dim);
    for (float& v : queries) v = 3.0f * nd(rng) + 5.0f;

    bandq::SearchOptions exact_opts;
    exact_opts.top_k = 20;
    exact_opts.nprobe = 24;
    exact_opts.prune_sigma = std::numeric_limits<float>::infinity();
    exact_opts.refine_lut = true;
    exact_opts.refine_lut_fraction = 1.0f;
    exact_opts.refine_lut_sigma = 4.0f;

    const auto exact_res = index.search(queries.data(), nq, exact_opts, 8);
    const auto single_res = index.search(queries.data(), 1, exact_opts, 8);
    for (std::size_t k = 0; k < exact_opts.top_k; ++k) {
        CHECK_TRUE(single_res.ids[k] == exact_res.ids[k]);
    }

    bandq::SearchOptions fast_opts;
    fast_opts.top_k = 20;
    fast_opts.nprobe = 24;
    const auto fast_res = index.search(queries.data(), nq, fast_opts, 8);

    // Test `Index::save` + `Index::load` bit-exact round-trip AND concurrent multi-thread `search()`
    {
        const std::string tmp_path = std::string("/tmp/bandq_test_") + name + ".idx";
        index.save(tmp_path);
        const auto loaded = bandq::Index::load(tmp_path, 2);
        std::remove(tmp_path.c_str());

        CHECK_TRUE(loaded.num_vectors() == index.num_vectors());
        CHECK_TRUE(loaded.dim() == index.dim());
        CHECK_TRUE(loaded.num_tables() == index.num_tables());
        CHECK_TRUE(loaded.total_bits() == index.num_tables() * 4);
        CHECK_TRUE(loaded.nlist() == index.nlist());
        CHECK_TRUE(loaded.metric() == metric);

        const auto load_res = loaded.search(queries.data(), nq, fast_opts, 4);
        CHECK_TRUE(load_res.ids == fast_res.ids);
        CHECK_TRUE(load_res.scores == fast_res.scores);

        std::vector<std::thread> callers;
        for (int c = 0; c < 8; ++c) {
            callers.emplace_back([&, c]() {
                for (int it = 0; it < 4; ++it) {
                    const int inner_t = (c % 2 == 0) ? 1 : 3;
                    if (it % 2 == 0) {
                        const auto r1 = loaded.search(queries.data(), 1, exact_opts, inner_t);
                        for (std::size_t k = 0; k < exact_opts.top_k; ++k) {
                            CHECK_TRUE(r1.ids[k] == exact_res.ids[k]);
                        }
                    } else {
                        const auto rn = loaded.search(queries.data(), 48, fast_opts, inner_t);
                        for (std::size_t i = 0; i < 48 * fast_opts.top_k; ++i) {
                            CHECK_TRUE(rn.ids[i] == fast_res.ids[i]);
                        }
                    }
                }
            });
        }
        for (auto& th : callers) th.join();
    }

    // Test negative scale rejection (`std::invalid_argument`)
    {
        auto bad_spec = spec;
        auto bad_db = db;
        for (auto& l : bad_db.lists) {
            if (!l.scales.empty()) {
                l.scales[0] = -1.0f;
                break;
            }
        }
        bool caught = false;
        try {
            bandq::Index bad_idx(std::move(bad_spec), std::move(bad_db), 2);
        } catch (const std::invalid_argument&) {
            caught = true;
        }
        CHECK_TRUE(caught);
    }

    double exact_overlap = 0.0;
    double fast_overlap = 0.0;
    double max_rel_score_err = 0.0;

    for (std::size_t q = 0; q < nq; ++q) {
        std::vector<bandq::VectorId> ref_ids;
        std::vector<float> ref_scores;
        oracle.search_exact(queries.data() + q * dim, exact_opts.nprobe, exact_opts.top_k, ref_ids, ref_scores);
        std::set<bandq::VectorId> ref_set(ref_ids.begin(), ref_ids.end());

        for (std::size_t k = 0; k < exact_opts.top_k; ++k) {
            if (ref_set.count(exact_res.ids[q * exact_opts.top_k + k])) exact_overlap += 1.0;
            if (ref_set.count(fast_res.ids[q * fast_opts.top_k + k])) fast_overlap += 1.0;
        }
        if (exact_res.ids[q * exact_opts.top_k] == ref_ids[0]) {
            const double num = std::abs(static_cast<double>(exact_res.scores[q * exact_opts.top_k]) - ref_scores[0]);
            const double den = std::max(1.0, std::abs(static_cast<double>(ref_scores[0])));
            max_rel_score_err = std::max(max_rel_score_err, num / den);
        }
    }

    exact_overlap /= static_cast<double>(nq * exact_opts.top_k);
    fast_overlap /= static_cast<double>(nq * fast_opts.top_k);
    std::printf("[PASS] %-28s | exact_agreement=%.5f | fast_agreement=%.5f | max_rel_err=%.2e\n",
                name, exact_overlap, fast_overlap, max_rel_score_err);

    CHECK_TRUE(exact_overlap >= 0.999);
    CHECK_TRUE(fast_overlap >= 0.990);
    CHECK_TRUE(max_rel_score_err < 1e-4);
}

void run_banded_builder_e2e_test(const char* name,
                                 bandq::Metric metric,
                                 std::size_t dim,
                                 std::size_t total_bits,
                                 std::size_t nlist,
                                 std::size_t n_base,
                                 std::size_t n_queries) {
    std::mt19937 rng(20261130U + static_cast<unsigned>(dim * 13 + total_bits));
    std::normal_distribution<float> gauss(0.0f, 1.0f);

    std::vector<float> col_sd(dim);
    for (std::size_t d = 0; d < dim; ++d) col_sd[d] = std::pow(0.955f, static_cast<float>(d));

    std::vector<float> mix(dim * dim, 0.0f);
    for (std::size_t r = 0; r < dim; ++r) {
        for (std::size_t c = 0; c < dim; ++c) mix[r * dim + c] = gauss(rng);
        for (std::size_t p = 0; p < r; ++p) {
            float dot = 0.0f;
            for (std::size_t c = 0; c < dim; ++c) dot += mix[r * dim + c] * mix[p * dim + c];
            for (std::size_t c = 0; c < dim; ++c) mix[r * dim + c] -= dot * mix[p * dim + c];
        }
        float nrm = 0.0f;
        for (std::size_t c = 0; c < dim; ++c) nrm += mix[r * dim + c] * mix[r * dim + c];
        nrm = std::sqrt(std::max(nrm, 1e-12f));
        for (std::size_t c = 0; c < dim; ++c) mix[r * dim + c] /= nrm;
    }

    std::vector<float> centroids(nlist * dim, 0.0f);
    for (std::size_t l = 0; l < nlist; ++l) {
        for (std::size_t d = 0; d < dim; ++d) centroids[l * dim + d] = 2.2f * gauss(rng);
    }

    auto sample_residual = [&](float* out_vec) {
        std::vector<float> z(dim);
        for (std::size_t d = 0; d < dim; ++d) z[d] = col_sd[d] * gauss(rng);
        for (std::size_t c = 0; c < dim; ++c) {
            float acc = 0.0f;
            for (std::size_t r = 0; r < dim; ++r) acc += z[r] * mix[r * dim + c];
            out_vec[c] = acc;
        }
    };

    std::vector<float> base(n_base * dim, 0.0f);
    for (std::size_t i = 0; i < n_base; ++i) {
        const std::size_t l = i % nlist;
        sample_residual(base.data() + i * dim);
        for (std::size_t d = 0; d < dim; ++d) base[i * dim + d] += centroids[l * dim + d];
    }

    std::vector<float> queries(n_queries * dim, 0.0f);
    for (std::size_t q = 0; q < n_queries; ++q) {
        const std::size_t l = q % nlist;
        sample_residual(queries.data() + q * dim);
        for (std::size_t d = 0; d < dim; ++d) queries[q * dim + d] += centroids[l * dim + d];
    }

    constexpr std::size_t kTopK = 10;
    std::vector<std::set<bandq::VectorId>> exact_gt(n_queries);
    for (std::size_t q = 0; q < n_queries; ++q) {
        const float* qv = queries.data() + q * dim;
        std::vector<std::pair<float, bandq::VectorId>> dists(n_base);
        for (std::size_t i = 0; i < n_base; ++i) {
            const float* bv = base.data() + i * dim;
            double acc = 0.0;
            if (metric == bandq::Metric::L2) {
                for (std::size_t d = 0; d < dim; ++d) {
                    const double df = static_cast<double>(qv[d]) - static_cast<double>(bv[d]);
                    acc += df * df;
                }
            } else {
                for (std::size_t d = 0; d < dim; ++d) {
                    acc -= static_cast<double>(qv[d]) * static_cast<double>(bv[d]);
                }
            }
            dists[i] = {static_cast<float>(acc), static_cast<bandq::VectorId>(i)};
        }
        std::partial_sort(dists.begin(), dists.begin() + kTopK, dists.end());
        for (std::size_t k = 0; k < kTopK; ++k) exact_gt[q].insert(dists[k].second);
    }

    // 1. Build K=0 data-free Walsh index (`cluster_ids == nullptr` auto-assignment)
    bandq::BuildOptions opt_k0;
    opt_k0.total_bits = total_bits;
    opt_k0.metric = metric;
    opt_k0.beam_width = 32;
    opt_k0.train_codebook = false;

    bandq::BuildStats stats_k0{};
    const auto idx_k0 = bandq::Index::build(
        base.data(), n_base, dim, centroids.data(), nlist, nullptr, opt_k0, 4, &stats_k0);
    CHECK_TRUE(idx_k0.num_tables() == total_bits / 4);
    CHECK_TRUE(idx_k0.num_vectors() == n_base);

    // 2. Build Trained Banded-AQ index (`train_codebook = true`)
    bandq::BuildOptions opt_tr = opt_k0;
    opt_tr.train_codebook = true;

    bandq::BuildStats stats_tr{};
    const auto idx_tr = bandq::Index::build(
        base.data(), n_base, dim, centroids.data(), nlist, nullptr, opt_tr, 4, &stats_tr);
    CHECK_TRUE(idx_tr.num_tables() == total_bits / 4);
    CHECK_TRUE(idx_tr.metric() == metric);
    CHECK_TRUE(stats_tr.coding_wmse <= stats_k0.coding_wmse * 1.02);

    bandq::SearchOptions sopt;
    sopt.top_k = kTopK;
    sopt.nprobe = nlist;
    const auto res_tr = idx_tr.search(queries.data(), n_queries, sopt, 4);

    double recall = 0.0;
    for (std::size_t q = 0; q < n_queries; ++q) {
        for (std::size_t k = 0; k < kTopK; ++k) {
            if (exact_gt[q].count(res_tr.ids[q * kTopK + k])) recall += 1.0;
        }
    }
    recall /= static_cast<double>(n_queries * kTopK);

    std::printf("[PASS] %-28s | tables=%zu (%zu+%zu) | wmse_k0=%.4e -> tr=%.4e (%.3fx Shan) | recall@10=%.4f\n",
                name, idx_tr.num_tables(), stats_tr.chain_tables, stats_tr.coset_tables,
                stats_k0.coding_wmse, stats_tr.coding_wmse, stats_tr.shannon_ratio, recall);

    CHECK_TRUE(recall >= (total_bits >= dim * 4 ? 0.90 : 0.65));
}

void run_binary_io_format_test() {
    const std::string fbin_path = "/tmp/bandq_test_io.fbin";
    const std::string ibin_path = "/tmp/bandq_test_io.ibin";
    {
        std::ofstream fb(fbin_path, std::ios::binary | std::ios::trunc);
        const std::uint32_t n = 3, d = 4;
        const float vals[12] = {1, 2, 3, 4, 5, 6, 7, 8, -1.5f, 0.5f, 2.5f, 3.5f};
        fb.write(reinterpret_cast<const char*>(&n), 4);
        fb.write(reinterpret_cast<const char*>(&d), 4);
        fb.write(reinterpret_cast<const char*>(vals), sizeof(vals));
    }
    {
        std::ofstream ib(ibin_path, std::ios::binary | std::ios::trunc);
        const std::uint32_t n = 3, d = 1;
        const std::int32_t ids[3] = {7, 0, 15};
        ib.write(reinterpret_cast<const char*>(&n), 4);
        ib.write(reinterpret_cast<const char*>(&d), 4);
        ib.write(reinterpret_cast<const char*>(ids), sizeof(ids));
    }
    const auto fv = bench_io::read_fvecs(fbin_path);
    const auto iv = bench_io::read_ivecs(ibin_path);
    const auto cids = bench_io::read_cids_ivecs(ibin_path, 3);
    std::remove(fbin_path.c_str());
    std::remove(ibin_path.c_str());

    CHECK_TRUE(fv.rows == 3 && fv.dim == 4 && fv.data[8] == -1.5f && fv.data[11] == 3.5f);
    CHECK_TRUE(iv.rows == 3 && iv.dim == 1 && iv.data[0] == 7 && iv.data[2] == 15);
    CHECK_TRUE(cids.size() == 3 && cids[0] == 7U && cids[1] == 0U && cids[2] == 15U);
    std::printf("[PASS] Binary-IO-fbin+ibin-RoundTrip\n");
}

// Verifies the 3 directional query priors (`InDistribution`, `Isotropic`, `Sampled`) under
// severe Out-of-Distribution (OOD) shift where base variance sits on head axes [0..31]
// while query energy concentrates on tail axes [32..63].
void run_query_prior_ood_test() {
    constexpr std::size_t kDim = 64;
    constexpr std::size_t kBits = 64;  // 1 bpd
    constexpr std::size_t kNlist = 8;
    constexpr std::size_t kNBase = 2048;
    constexpr std::size_t kNTrainQ = 512;
    constexpr std::size_t kNTestQ = 80;
    constexpr std::size_t kTopK = 10;

    std::mt19937 rng(20261201U);
    std::normal_distribution<float> gauss(0.0f, 1.0f);

    std::vector<float> centroids(kNlist * kDim, 0.0f);
    for (float& v : centroids) v = 1.5f * gauss(rng);

    std::vector<float> base(kNBase * kDim, 0.0f);
    for (std::size_t i = 0; i < kNBase; ++i) {
        const std::size_t l = i % kNlist;
        for (std::size_t d = 0; d < kDim; ++d) {
            // Tail variance 0.42^2 = 0.176 > 1/16 (kept by Isotropic), while 0.42^4 = 0.031 < 1/16 (dropped by ID)!
            const float sd = (d < 32) ? 1.0f : 0.42f;
            base[i * kDim + d] = centroids[l * kDim + d] + sd * gauss(rng);
        }
    }

    auto gen_ood_queries = [&](std::size_t nq) {
        std::vector<float> q(nq * kDim, 0.0f);
        for (std::size_t i = 0; i < nq; ++i) {
            const std::size_t l = i % kNlist;
            for (std::size_t d = 0; d < kDim; ++d) {
                const float sd = (d < 32) ? 0.04f : 1.5f;
                q[i * kDim + d] = centroids[l * kDim + d] + sd * gauss(rng);
            }
        }
        return q;
    };

    const auto train_q = gen_ood_queries(kNTrainQ);
    const auto test_q = gen_ood_queries(kNTestQ);

    std::vector<std::set<bandq::VectorId>> exact_gt(kNTestQ);
    for (std::size_t q = 0; q < kNTestQ; ++q) {
        const float* qv = test_q.data() + q * kDim;
        std::vector<std::pair<float, bandq::VectorId>> dists(kNBase);
        for (std::size_t i = 0; i < kNBase; ++i) {
            const float* bv = base.data() + i * kDim;
            double d2 = 0.0;
            for (std::size_t d = 0; d < kDim; ++d) {
                const double df = static_cast<double>(qv[d]) - static_cast<double>(bv[d]);
                d2 += df * df;
            }
            dists[i] = {static_cast<float>(d2), static_cast<bandq::VectorId>(i)};
        }
        std::partial_sort(dists.begin(), dists.begin() + kTopK, dists.end());
        for (std::size_t k = 0; k < kTopK; ++k) exact_gt[q].insert(dists[k].second);
    }

    auto eval_prior = [&](bandq::QueryPrior prior, bandq::BuildStats& st) {
        bandq::BuildOptions opt;
        opt.total_bits = kBits;
        opt.metric = bandq::Metric::L2;
        opt.query_prior = prior;
        if (prior == bandq::QueryPrior::Sampled) {
            opt.train_queries = train_q.data();
            opt.num_train_queries = kNTrainQ;
        }
        const auto idx = bandq::Index::build(
            base.data(), kNBase, kDim, centroids.data(), kNlist, nullptr, opt, 4, &st);
        bandq::SearchOptions sopt;
        sopt.top_k = kTopK;
        sopt.nprobe = kNlist;
        const auto res = idx.search(test_q.data(), kNTestQ, sopt, 4);
        double rec = 0.0;
        for (std::size_t q = 0; q < kNTestQ; ++q) {
            for (std::size_t k = 0; k < kTopK; ++k) {
                if (exact_gt[q].count(res.ids[q * kTopK + k])) rec += 1.0;
            }
        }
        return rec / static_cast<double>(kNTestQ * kTopK);
    };

    bandq::BuildStats st_id{}, st_iso{}, st_samp{};
    const double rec_id = eval_prior(bandq::QueryPrior::InDistribution, st_id);
    const double rec_iso = eval_prior(bandq::QueryPrior::Isotropic, st_iso);
    const double rec_samp = eval_prior(bandq::QueryPrior::Sampled, st_samp);

    std::printf("[PASS] QueryPrior-OOD-Shift         | active_dim(id=%zu, iso=%zu, samp=%zu) | recall@10(id=%.4f < iso=%.4f < samp=%.4f)\n",
                st_id.active_dim, st_iso.active_dim, st_samp.active_dim, rec_id, rec_iso, rec_samp);
    std::fflush(stdout);

    CHECK_TRUE(st_iso.active_dim > st_id.active_dim);
    CHECK_TRUE(rec_iso > rec_id + 0.05);
    CHECK_TRUE(rec_samp > rec_iso + 0.08);
}

}  // namespace

int main(int argc, char** argv) {
    if (argc == 2 && std::string(argv[1]) == "--io") {
        run_binary_io_format_test();
        return 0;
    }
    if (!bandq::detail::has_required_cpu_features()) {
        std::puts("Skipping index tests because this CPU lacks AVX-512 VBMI or VNNI.");
        return 77;
    }

    run_synthetic_suite("Short-L2-Banded+Coset", bandq::Metric::L2, 96, 72, 28, 6, 64, 12000);
    run_synthetic_suite("Long-960b-L2-Segmented", bandq::Metric::L2, 160, 128, 216, 24, 64, 10000);
    run_synthetic_suite("Med-512b-IP-Segmented", bandq::Metric::InnerProduct, 128, 128, 112, 16, 32, 10000);

    run_banded_builder_e2e_test("Build-E2E-1bpd-L2", bandq::Metric::L2, 64, 64, 16, 4096, 64);
    run_banded_builder_e2e_test("Build-E2E-4bpd-L2+Coset", bandq::Metric::L2, 48, 192, 16, 4096, 64);
    run_banded_builder_e2e_test("Build-E2E-4bpd-IP+Coset", bandq::Metric::InnerProduct, 48, 192, 16, 4096, 64);
    run_query_prior_ood_test();

    std::printf("ALL BANDQ UNIT & ORACLE TESTS PASSED!\n");
    return 0;
}
