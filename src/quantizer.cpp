#include "banded_internal.hpp"

#include <omp.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <utility>
#include <vector>

#include "coarse.hpp"
#include "cpu_check.hpp"
#include "pca.hpp"

namespace bandq::detail {

namespace {

constexpr double kPi = 3.14159265358979323846;

inline std::pair<double, double> wide_coset_init(int pk) noexcept {
    switch (pk) {
        case 1: return {0.85, 1.147};
        case 2: return {0.96, 0.880};
        case 3: return {0.95, 1.020};
        case 4: return {0.95, 1.180};
        case 5: return {0.98, 1.220};
        case 6: return {0.95, 1.350};
        case 7: return {0.90, 1.600};
        default: return {0.95, 1.600};
    }
}

inline double interp_energy_target(double r) noexcept {
    static constexpr std::array<std::pair<double, double>, 9> kPts = {{
        {0.25, 0.45}, {0.50, 0.70}, {1.00, 0.85},
        {2.00, 1.15}, {3.00, 1.28}, {4.00, 1.34},
        {6.00, 1.45}, {8.00, 1.55}, {12.0, 1.65},
    }};
    const double rc = std::clamp(r, kPts.front().first, kPts.back().first);
    for (std::size_t i = 0; i + 1 < kPts.size(); ++i) {
        if (rc <= kPts[i + 1].first) {
            const double t = (rc - kPts[i].first) / (kPts[i + 1].first - kPts[i].first);
            return kPts[i].second + t * (kPts[i + 1].second - kPts[i].second);
        }
    }
    return kPts.back().second;
}

void shannon_alloc(const std::vector<double>& lam, double bits,
                   std::vector<double>& rates_out, double& d_shannon_out) {
    const std::size_t D = lam.size();
    rates_out.assign(D, 0.0);
    double max_lam = 0.0;
    for (double v : lam) max_lam = std::max(max_lam, v);
    if (D == 0 || max_lam <= 0.0 || bits <= 0.0) {
        d_shannon_out = 0.0;
        return;
    }

    double lo = 0.0, hi = max_lam;
    for (int it = 0; it < 200; ++it) {
        const double th = 0.5 * (lo + hi);
        if (th <= 0.0) break;
        double rsum = 0.0;
        for (double v : lam) if (v > th) rsum += 0.5 * std::log2(v / th);
        if (rsum > bits) lo = th;
        else hi = th;
    }

    double rsum = 0.0, d_sh = 0.0;
    for (std::size_t i = 0; i < D; ++i) {
        if (hi > 0.0 && lam[i] > hi) {
            rates_out[i] = 0.5 * std::log2(lam[i] / hi);
            rsum += rates_out[i];
            d_sh += hi;
        } else {
            d_sh += std::max(lam[i], 0.0);
        }
    }
    if (rsum > 0.0) {
        const double sc = bits / rsum;
        for (double& r : rates_out) r *= sc;
    }
    d_shannon_out = d_sh;
}

void alloc_with_rmin(const std::vector<double>& lam, double bits, double rmin,
                     std::vector<double>& rates_out, double& d_shannon_raw) {
    shannon_alloc(lam, bits, rates_out, d_shannon_raw);
    if (rmin <= 0.0) return;

    const std::size_t D = lam.size();
    std::vector<std::uint8_t> active(D, 0);
    bool any_act = false;
    for (std::size_t i = 0; i < D; ++i) {
        if (rates_out[i] >= rmin) { active[i] = 1; any_act = true; }
    }
    if (!any_act) return;

    for (int it = 0; it < 12; ++it) {
        std::vector<std::size_t> idx;
        std::vector<double> sub_lam, sub_r;
        for (std::size_t i = 0; i < D; ++i) {
            if (active[i]) { idx.push_back(i); sub_lam.push_back(lam[i]); }
        }
        if (idx.empty()) return;
        double dummy = 0.0;
        shannon_alloc(sub_lam, bits, sub_r, dummy);

        bool all_ok = true;
        for (std::size_t k = 0; k < idx.size(); ++k) {
            if (sub_r[k] < rmin * 0.999) { active[idx[k]] = 0; all_ok = false; }
        }
        if (all_ok || it == 11) {
            rates_out.assign(D, 0.0);
            for (std::size_t k = 0; k < idx.size(); ++k) {
                if (active[idx[k]] || it == 11) rates_out[idx[k]] = sub_r[k];
            }
            return;
        }
    }
}

struct BandedPlan {
    std::vector<double> rates;
    std::vector<int> priv_bits;
    double d_shannon_raw = 0.0;
    std::vector<std::vector<std::size_t>> cells;
    std::vector<std::vector<std::size_t>> supports;
    std::vector<std::vector<std::size_t>> valid_cover;
};

// Unified zero-empty-cell Banded-AQ (`t=5`) + 4-bit coset allocation planner.
BandedPlan build_banded_plan(const std::vector<double>& lam,
                             std::size_t total_bits,
                             std::size_t overlap_t) {
    const std::size_t D = lam.size();
    const int t = static_cast<int>(std::clamp<std::size_t>(overlap_t, 2, 8));
    const double bits_f = static_cast<double>(total_bits);
    const double rmin_use = (D <= 256) ? 0.0 : 0.35;

    BandedPlan out;
    alloc_with_rmin(lam, bits_f, rmin_use, out.rates, out.d_shannon_raw);
    out.priv_bits.assign(D, 0);

    constexpr double kRCap = 3.85;
    for (std::size_t i = 0; i < D; ++i) {
        if (out.rates[i] > kRCap) {
            out.priv_bits[i] = std::clamp(static_cast<int>(std::floor(out.rates[i] - kRCap + 0.5)), 0, 8);
        }
    }

    auto sum_priv = [&]() -> std::size_t {
        std::size_t s = 0;
        for (int p : out.priv_bits) s += static_cast<std::size_t>(p);
        return s;
    };
    while (sum_priv() > total_bits) {
        std::size_t best_i = 0;
        double min_gap = 1e300;
        for (std::size_t i = 0; i < D; ++i) {
            if (out.priv_bits[i] > 0 && (out.rates[i] - out.priv_bits[i]) < min_gap) {
                min_gap = out.rates[i] - out.priv_bits[i];
                best_i = i;
            }
        }
        out.priv_bits[best_i] -= 1;
    }

    auto add_priv_top = [&](std::size_t need) -> std::size_t {
        std::vector<std::size_t> ord(D);
        std::iota(ord.begin(), ord.end(), std::size_t{0});
        std::sort(ord.begin(), ord.end(), [&](std::size_t a, std::size_t b) {
            return (out.rates[a] - out.priv_bits[a]) > (out.rates[b] - out.priv_bits[b]);
        });
        std::size_t added = 0;
        for (std::size_t idx : ord) {
            if (added == need) break;
            if (out.priv_bits[idx] < 8) { out.priv_bits[idx] += 1; ++added; }
        }
        return added;
    };

    std::vector<std::vector<std::size_t>> cover_real;
    for (std::size_t iter = 0; iter <= total_bits / 4 + 4; ++iter) {
        const std::size_t rem4 = sum_priv() % 4;
        if (rem4 != 0 && sum_priv() + (4 - rem4) <= total_bits) {
            (void)add_priv_top(4 - rem4);
        }

        const std::size_t ps = sum_priv();
        const std::size_t M_chain = (ps <= total_bits) ? ((total_bits - ps) / 4) : 0;
        if (M_chain == 0) {
            out.cells.clear();
            out.supports.clear();
            out.valid_cover.clear();
            return out;
        }

        std::vector<double> r_chain(D, 0.0);
        double rch_sum = 0.0;
        std::size_t n_pos = 0;
        for (std::size_t i = 0; i < D; ++i) {
            r_chain[i] = std::max(out.rates[i] - static_cast<double>(out.priv_bits[i]), 0.0);
            if (r_chain[i] > 0.0) ++n_pos;
            rch_sum += r_chain[i];
        }
        if (n_pos < M_chain && D >= M_chain) {
            for (std::size_t i = 0; i < D && n_pos < M_chain; ++i) {
                if (r_chain[i] <= 0.0) { r_chain[i] = 1e-3; rch_sum += 1e-3; ++n_pos; }
            }
        }
        if (n_pos < M_chain && ps + 4 <= total_bits) {
            (void)add_priv_top(std::min<std::size_t>(4, D));
            continue;
        }

        if (rch_sum > 0.0) {
            const double sc = (4.0 * static_cast<double>(M_chain)) / rch_sum;
            for (double& v : r_chain) v *= sc;
        }

        const int head_shift = (ps > 0) ? std::min(1, std::max(t - 1, 0)) : 0;
        cover_real.assign(M_chain, {});
        std::vector<double> budget(M_chain, 0.0);
        for (std::size_t m = 0; m < M_chain; ++m) {
            const int lo_k = std::max(0, static_cast<int>(m) - t + 1 + head_shift);
            const int hi_k = std::min(static_cast<int>(M_chain) - 1, static_cast<int>(m) + head_shift);
            for (int k = lo_k; k <= hi_k; ++k) cover_real[m].push_back(static_cast<std::size_t>(k));
            for (std::size_t k : cover_real[m]) budget[k] += 4.0 / static_cast<double>(cover_real[m].size());
        }

        std::vector<double> cumb(M_chain, 0.0);
        std::partial_sum(budget.begin(), budget.end(), cumb.begin());
        double rc_sum2 = 0.0;
        for (double v : r_chain) rc_sum2 += v;
        const double sc2 = cumb.back() / std::max(rc_sum2, 1e-30);

        out.cells.assign(M_chain, {});
        double cum = 0.0;
        for (std::size_t i = 0; i < D; ++i) {
            const double ri = r_chain[i] * sc2;
            if (ri > 0.0) {
                const double mid = cum + 0.5 * ri;
                cum += ri;
                auto it = std::upper_bound(cumb.begin(), cumb.end(), mid);
                const std::size_t k = std::min<std::size_t>(
                    static_cast<std::size_t>(it - cumb.begin()), M_chain - 1);
                out.cells[k].push_back(i);
            }
        }

        bool any_empty = false;
        for (const auto& c : out.cells) if (c.empty()) any_empty = true;
        if (!any_empty) break;

        double max_rch = 0.0;
        for (double v : r_chain) max_rch = std::max(max_rch, v);
        if (max_rch > 3.95 && ps + 4 <= total_bits && iter < 24 && add_priv_top(4) == 4) continue;
        break;
    }

    // Rebalance discretization boundaries so strictly 0 empty cells remain.
    const std::size_t M_chain = out.cells.size();
    for (;;) {
        std::size_t emp = M_chain;
        for (std::size_t k = 0; k < M_chain; ++k) if (out.cells[k].empty()) { emp = k; break; }
        if (emp == M_chain) break;
        std::size_t best_src = M_chain, best_dist = M_chain + 1;
        for (std::size_t k = 0; k < M_chain; ++k) {
            if (out.cells[k].size() >= 2) {
                const std::size_t dist = (k > emp) ? (k - emp) : (emp - k);
                if (dist < best_dist) { best_dist = dist; best_src = k; }
            }
        }
        if (best_src == M_chain) break;
        if (best_src < emp) {
            for (std::size_t k = best_src; k < emp; ++k) {
                const std::size_t moved = out.cells[k].back();
                out.cells[k].pop_back();
                out.cells[k + 1].insert(out.cells[k + 1].begin(), moved);
            }
        } else {
            for (std::size_t k = best_src; k > emp; --k) {
                const std::size_t moved = out.cells[k].front();
                out.cells[k].erase(out.cells[k].begin());
                out.cells[k - 1].push_back(moved);
            }
        }
    }

    out.supports.resize(M_chain);
    out.valid_cover = cover_real;
    for (std::size_t m = 0; m < M_chain; ++m) {
        for (std::size_t k : cover_real[m]) {
            out.supports[m].insert(out.supports[m].end(), out.cells[k].begin(), out.cells[k].end());
        }
    }
    return out;
}

void init_walsh_tight_frame(std::size_t Dc,
                            const std::vector<std::vector<std::uint32_t>>& supports_r,
                            const std::vector<std::vector<std::uint32_t>>& cells_r,
                            const std::vector<std::vector<std::size_t>>& valid_cover,
                            const std::vector<double>& sd_cov,
                            const std::vector<double>& rates_cov,
                            const std::vector<int>& priv_cov,
                            std::uint32_t seed,
                            int num_threads,
                            std::vector<std::vector<double>>& C_out,
                            std::vector<double>& dlt_cov_out) {
    const std::size_t M = supports_r.size();
    C_out.resize(M);
    dlt_cov_out.assign(Dc, 0.0);

    std::vector<double> Et(Dc, 0.0);
    for (std::size_t i = 0; i < Dc; ++i) {
        Et[i] = interp_energy_target(std::max(rates_cov[i] - static_cast<double>(priv_cov[i]), 0.25));
        if (priv_cov[i] > 0) {
            const auto [s_ch, w_half] = wide_coset_init(priv_cov[i]);
            Et[i] = 1.34 * s_ch * s_ch;
            dlt_cov_out[i] = (2.0 * w_half / static_cast<double>(1 << priv_cov[i])) * sd_cov[i];
        }
    }
    if (M == 0) return;

    double W15[16][15];
    for (int s = 0; s < 16; ++s) {
        double bits[4];
        for (int b = 0; b < 4; ++b) bits[b] = ((s >> b) & 1) ? 1.0 : -1.0;
        for (int mask = 1; mask < 16; ++mask) {
            double v = 1.0;
            for (int b = 0; b < 4; ++b) if ((mask >> b) & 1) v *= bits[b];
            W15[s][mask - 1] = v;
        }
    }

    std::vector<double> ncov(Dc, 0.0);
    std::vector<std::size_t> min_w_of(Dc, std::numeric_limits<std::size_t>::max());
    for (const auto& S : supports_r) {
        for (std::uint32_t c : S) {
            ncov[c] += 1.0;
            min_w_of[c] = std::min(min_w_of[c], S.size());
        }
    }

    std::mt19937_64 rng(seed);
    std::normal_distribution<double> nd(0.0, 1.0);
    constexpr double kDecay = 0.22;

    std::vector<std::vector<double>> Tn(M);
    for (std::size_t m = 0; m < M; ++m) {
        const auto& S = supports_r[m];
        const std::size_t w_dim = S.size();
        Tn[m].assign(16 * w_dim, 0.0);

        std::vector<double> env;
        env.reserve(w_dim);
        std::size_t j_ord = 0;
        for (std::size_t k : valid_cover[m]) {
            if (!cells_r[k].empty()) {
                const double e_val = std::exp(-kDecay * static_cast<double>(j_ord++));
                env.insert(env.end(), cells_r[k].size(), e_val);
            }
        }
        while (env.size() < w_dim) env.push_back(1.0);

        const std::size_t n_rows = std::min<std::size_t>(w_dim, 15);
        const std::size_t vec_len = (w_dim <= 15) ? 15 : w_dim;
        std::vector<double> Q(n_rows * vec_len, 0.0);
        for (std::size_t r = 0; r < n_rows; ++r) {
            for (std::size_t c = 0; c < vec_len; ++c) Q[r * vec_len + c] = nd(rng);
            for (std::size_t p = 0; p < r; ++p) {
                double dot = 0.0;
                for (std::size_t c = 0; c < vec_len; ++c) dot += Q[r * vec_len + c] * Q[p * vec_len + c];
                for (std::size_t c = 0; c < vec_len; ++c) Q[r * vec_len + c] -= dot * Q[p * vec_len + c];
            }
            double nrm = 0.0;
            for (std::size_t c = 0; c < vec_len; ++c) nrm += Q[r * vec_len + c] * Q[r * vec_len + c];
            nrm = std::sqrt(std::max(nrm, 1e-18));
            for (std::size_t c = 0; c < vec_len; ++c) Q[r * vec_len + c] /= nrm;
        }

        for (std::size_t j = 0; j < w_dim; ++j) {
            double col[16];
            double ms = 0.0;
            for (int s = 0; s < 16; ++s) {
                double v = 0.0;
                if (w_dim <= 15) {
                    for (int r = 0; r < 15; ++r) v += W15[s][r] * Q[j * 15 + r];
                } else {
                    for (int r = 0; r < 15; ++r) v += W15[s][r] * Q[r * w_dim + j];
                }
                col[s] = v;
                ms += v * v;
            }
            const double rms = (w_dim <= 15) ? 1.0 : std::max(std::sqrt(ms / 16.0), 1e-6);
            const double col_gain = (env[j] / rms) * std::sqrt(Et[S[j]] / std::max(ncov[S[j]], 1.0));
            for (int s = 0; s < 16; ++s) Tn[m][s * w_dim + j] = col[s] * col_gain;
        }
    }

    // Banded tight-frame whitening (`8` iterations) on head/mid coordinates (`ncov >= 2`, `min_w <= 12`).
    std::vector<std::uint32_t> sel;
    std::vector<int> pos_in_sel(Dc, -1);
    for (std::size_t i = 0; i < Dc; ++i) {
        if (ncov[i] >= 2.0 && min_w_of[i] <= 12) {
            pos_in_sel[i] = static_cast<int>(sel.size());
            sel.push_back(static_cast<std::uint32_t>(i));
        }
    }

    const std::size_t n_s = sel.size();
    if (n_s > 0) {
        std::vector<double> sq_Et_sel(n_s);
        for (std::size_t u = 0; u < n_s; ++u) sq_Et_sel[u] = std::sqrt(Et[sel[u]]);

        struct PartMap { std::size_t m; std::vector<std::size_t> loc_cols, sel_idx; };
        std::vector<PartMap> parts;
        for (std::size_t m = 0; m < M; ++m) {
            PartMap pm{m, {}, {}};
            for (std::size_t j = 0; j < supports_r[m].size(); ++j) {
                const int p = pos_in_sel[supports_r[m][j]];
                if (p >= 0) { pm.loc_cols.push_back(j); pm.sel_idx.push_back(static_cast<std::size_t>(p)); }
            }
            if (!pm.loc_cols.empty()) parts.push_back(std::move(pm));
        }

        std::vector<double> W(n_s * n_s), evals, evecs, Sm(n_s * n_s);
        for (int wit = 0; wit < 8; ++wit) {
            std::fill(W.begin(), W.end(), 0.0);
            for (const PartMap& pm : parts) {
                const std::size_t w_dim = supports_r[pm.m].size();
                const std::size_t k_sub = pm.loc_cols.size();
                std::vector<double> Tc(16 * k_sub, 0.0);
                for (std::size_t c = 0; c < k_sub; ++c) {
                    const std::size_t col = pm.loc_cols[c];
                    double mu = 0.0;
                    for (int s = 0; s < 16; ++s) mu += Tn[pm.m][s * w_dim + col];
                    mu /= 16.0;
                    for (int s = 0; s < 16; ++s) Tc[s * k_sub + c] = Tn[pm.m][s * w_dim + col] - mu;
                }
                for (std::size_t a = 0; a < k_sub; ++a) {
                    for (std::size_t b = 0; b < k_sub; ++b) {
                        double dot = 0.0;
                        for (int s = 0; s < 16; ++s) dot += Tc[s * k_sub + a] * Tc[s * k_sub + b];
                        W[pm.sel_idx[a] * n_s + pm.sel_idx[b]] += dot / 16.0;
                    }
                }
            }
            for (std::size_t a = 0; a < n_s; ++a) {
                for (std::size_t b = 0; b < n_s; ++b) W[a * n_s + b] /= (sq_Et_sel[a] * sq_Et_sel[b]);
            }
            symmetric_eigen_desc(n_s, W, evals, evecs, num_threads);
            std::fill(Sm.begin(), Sm.end(), 0.0);
            for (std::size_t k = 0; k < n_s; ++k) {
                const double inv_sq = 1.0 / std::sqrt(std::max(evals[k], 1e-5));
                for (std::size_t a = 0; a < n_s; ++a) {
                    const double va = evecs[a * n_s + k] * inv_sq;
                    for (std::size_t b = 0; b <= a; ++b) Sm[a * n_s + b] += va * evecs[b * n_s + k];
                }
            }
            for (std::size_t a = 0; a < n_s; ++a) {
                for (std::size_t b = 0; b < a; ++b) Sm[b * n_s + a] = Sm[a * n_s + b];
            }
            for (const PartMap& pm : parts) {
                const std::size_t w_dim = supports_r[pm.m].size();
                const std::size_t k_sub = pm.loc_cols.size();
                std::vector<double> Tnorm(16 * k_sub, 0.0);
                for (std::size_t c = 0; c < k_sub; ++c) {
                    const std::size_t col = pm.loc_cols[c];
                    double mu = 0.0;
                    for (int s = 0; s < 16; ++s) mu += Tn[pm.m][s * w_dim + col];
                    mu /= 16.0;
                    const double inv_sc = 1.0 / sq_Et_sel[pm.sel_idx[c]];
                    for (int s = 0; s < 16; ++s) Tnorm[s * k_sub + c] = (Tn[pm.m][s * w_dim + col] - mu) * inv_sc;
                }
                for (std::size_t c = 0; c < k_sub; ++c) {
                    const std::size_t col = pm.loc_cols[c];
                    const std::size_t idx_c = pm.sel_idx[c];
                    const double sc_c = sq_Et_sel[idx_c];
                    for (int s = 0; s < 16; ++s) {
                        double acc = 0.0;
                        for (std::size_t a = 0; a < k_sub; ++a) acc += Tnorm[s * k_sub + a] * Sm[pm.sel_idx[a] * n_s + idx_c];
                        Tn[pm.m][s * w_dim + col] = acc * sc_c;
                    }
                }
            }
        }
    }

    for (std::size_t m = 0; m < M; ++m) {
        const auto& S = supports_r[m];
        const std::size_t w_dim = S.size();
        C_out[m].resize(16 * w_dim);
        for (int s = 0; s < 16; ++s) {
            for (std::size_t j = 0; j < w_dim; ++j) C_out[m][s * w_dim + j] = Tn[m][s * w_dim + j] * sd_cov[S[j]];
        }
    }
}

void compile_banded_encoder(std::size_t Dc,
                            const std::vector<std::vector<std::uint32_t>>& supports_r,
                            const std::vector<std::vector<double>>& C_tables,
                            const std::vector<double>& dlt_cov,
                            const std::vector<int>& priv_cov,
                            const std::vector<double>& tau_vec,
                            CompiledBandedEncoder& enc) {
    const std::size_t M = supports_r.size();
    enc.Dc = Dc;
    enc.M_chain = M;
    enc.supports = supports_r;
    enc.tables_rowmajor.resize(M);
    for (std::size_t m = 0; m < M; ++m) {
        enc.tables_rowmajor[m].resize(C_tables[m].size());
        for (std::size_t u = 0; u < C_tables[m].size(); ++u) {
            enc.tables_rowmajor[m][u] = static_cast<float>(C_tables[m][u]);
        }
    }
    enc.steps.clear();
    if (M == 0) return;

    std::vector<int> last_table(Dc, -1), first_table(Dc, static_cast<int>(M));
    std::vector<std::vector<std::pair<int, int>>> coord_cov(Dc);
    for (std::size_t m = 0; m < M; ++m) {
        for (std::size_t j = 0; j < supports_r[m].size(); ++j) {
            const std::uint32_t c = supports_r[m][j];
            first_table[c] = std::min(first_table[c], static_cast<int>(m));
            last_table[c] = std::max(last_table[c], static_cast<int>(m));
            coord_cov[c].push_back({static_cast<int>(m), static_cast<int>(j)});
        }
    }

    int max_span = 0;
    for (std::size_t i = 0; i < Dc; ++i) {
        if (!coord_cov[i].empty()) max_span = std::max(max_span, last_table[i] - first_table[i]);
    }
    if (max_span > kMaxLag) throw std::invalid_argument("bandq: banded overlap span exceeds kMaxLag");

    std::vector<std::vector<double>> means(M), covs(M);
    for (std::size_t m = 0; m < M; ++m) {
        const std::size_t w = supports_r[m].size();
        means[m].assign(w, 0.0);
        for (int s = 0; s < 16; ++s) {
            for (std::size_t j = 0; j < w; ++j) means[m][j] += C_tables[m][s * w + j] / 16.0;
        }
        covs[m].assign(w * w, 0.0);
        for (int s = 0; s < 16; ++s) {
            for (std::size_t a = 0; a < w; ++a) {
                const double da = C_tables[m][s * w + a] - means[m][a];
                for (std::size_t b = 0; b < w; ++b) {
                    covs[m][a * w + b] += da * (C_tables[m][s * w + b] - means[m][b]) / 16.0;
                }
            }
        }
    }

    std::vector<std::vector<std::uint32_t>> step_done(M), step_act(M);
    std::vector<std::uint8_t> seen_yet(Dc, 0);
    for (std::size_t m = 0; m < M; ++m) {
        for (std::uint32_t c : supports_r[m]) seen_yet[c] = 1;
        for (std::size_t i = 0; i < Dc; ++i) {
            if (!seen_yet[i]) continue;
            if (last_table[i] == static_cast<int>(m)) step_done[m].push_back(static_cast<std::uint32_t>(i));
            else if (last_table[i] > static_cast<int>(m)) step_act[m].push_back(static_cast<std::uint32_t>(i));
        }
    }

    std::vector<double> cur_mu(Dc, 0.0), Sigma_all(Dc * Dc, 0.0);
    std::vector<std::vector<double>> rem_mu(M), rem_cov(M);
    for (int m = static_cast<int>(M) - 1; m >= 0; --m) {
        const auto& act = step_act[m];
        const std::size_t a_len = act.size();
        rem_mu[m].resize(a_len);
        rem_cov[m].resize(a_len * a_len);
        for (std::size_t a = 0; a < a_len; ++a) {
            rem_mu[m][a] = cur_mu[act[a]];
            for (std::size_t b = 0; b < a_len; ++b) {
                rem_cov[m][a * a_len + b] = Sigma_all[static_cast<std::size_t>(act[a]) * Dc + act[b]];
            }
        }
        const auto& S = supports_r[m];
        const std::size_t w = S.size();
        for (std::size_t a = 0; a < w; ++a) {
            cur_mu[S[a]] += means[m][a];
            for (std::size_t b = 0; b < w; ++b) {
                Sigma_all[static_cast<std::size_t>(S[a]) * Dc + S[b]] += covs[m][a * w + b];
            }
        }
    }

    std::vector<double> v_priv_all(Dc, 0.0);
    for (std::size_t i = 0; i < Dc; ++i) {
        if (priv_cov[i] > 0) {
            const double Kl = static_cast<double>(1 << priv_cov[i]);
            v_priv_all[i] = (dlt_cov[i] * dlt_cov[i]) * (Kl * Kl - 1.0) / 12.0;
        }
    }

    enc.steps.resize(M);
    std::vector<int> coord_to_u(Dc, -1);
    auto find_in_table = [&](int t_idx, std::uint32_t coord) -> int {
        if (t_idx < 0 || static_cast<std::size_t>(t_idx) >= M) return -1;
        for (const auto& kv : coord_cov[coord]) if (kv.first == t_idx) return kv.second;
        return -1;
    };

    for (std::size_t m = 0; m < M; ++m) {
        CompiledEncodeStep& st = enc.steps[m];
        const int m_int = static_cast<int>(m);
        st.L_prev = std::min(m_int, max_span);

        std::vector<std::uint32_t> dp_priv_coords;
        for (std::uint32_t c : step_done[m]) {
            if (priv_cov[c] == 0) st.dp_plain_coords.push_back(c);
            else dp_priv_coords.push_back(c);
        }
        st.act_coords = step_act[m];
        const std::size_t n_dp = st.dp_plain_coords.size();
        const std::size_t a_len = st.act_coords.size();
        const std::size_t u_tot = n_dp + a_len;

        st.rmu.resize(a_len);
        for (std::size_t a = 0; a < a_len; ++a) st.rmu[a] = static_cast<float>(rem_mu[m][a]);

        std::vector<double> Q_dbl(a_len * a_len, 0.0);
        if (a_len > 0) {
            std::vector<double> M_cov = rem_cov[m], t_sqrt(a_len), Minv;
            for (std::size_t a = 0; a < a_len; ++a) {
                const std::uint32_t c = st.act_coords[a];
                const double tm = std::max(tau_vec[c], 1e-18);
                t_sqrt[a] = std::sqrt(tm);
                M_cov[a * a_len + a] += v_priv_all[c] + tm;
            }
            cholesky_invert_spd(static_cast<int>(a_len), M_cov, Minv);
            st.Q_mat.resize(a_len * a_len);
            for (std::size_t a = 0; a < a_len; ++a) {
                for (std::size_t b = 0; b < a_len; ++b) {
                    const double qv = 0.5 * (Minv[a * a_len + b] + Minv[b * a_len + a]) * t_sqrt[a] * t_sqrt[b];
                    Q_dbl[a * a_len + b] = qv;
                    st.Q_mat[a * a_len + b] = static_cast<float>(qv);
                }
            }
        }

        for (std::size_t u = 0; u < n_dp; ++u) coord_to_u[st.dp_plain_coords[u]] = static_cast<int>(u);
        for (std::size_t a = 0; a < a_len; ++a) coord_to_u[st.act_coords[a]] = static_cast<int>(n_dp + a);

        std::vector<std::vector<double>> C_u(st.L_prev + 1, std::vector<double>(16 * u_tot, 0.0));
        std::vector<std::vector<double>> WC_u(st.L_prev + 1, std::vector<double>(16 * u_tot, 0.0));

        for (int d = 0; d <= st.L_prev; ++d) {
            const int t_idx = m_int - d;
            const auto& sup = supports_r[t_idx];
            const std::size_t w = sup.size();
            LagLinearSpec& lag = st.lags[d];
            lag.rows.clear();

            for (std::size_t j = 0; j < w; ++j) {
                const int upos = coord_to_u[sup[j]];
                if (upos >= 0) {
                    ProjRow16 pr;
                    pr.u_pos = static_cast<std::uint32_t>(upos);
                    for (int s = 0; s < 16; ++s) {
                        const double v = C_tables[t_idx][s * w + j];
                        C_u[d][s * u_tot + upos] = v;
                        pr.neg2_cw[s] = static_cast<float>(-2.0 * v);
                    }
                    lag.rows.push_back(pr);
                }
            }

            for (int s = 0; s < 16; ++s) {
                const double* cu = &C_u[d][s * u_tot];
                double* wcu = &WC_u[d][s * u_tot];
                for (std::size_t u = 0; u < n_dp; ++u) wcu[u] = cu[u];
                for (std::size_t a = 0; a < a_len; ++a) {
                    double acc = 0.0;
                    for (std::size_t b = 0; b < a_len; ++b) acc += Q_dbl[a * a_len + b] * cu[n_dp + b];
                    wcu[n_dp + a] = acc;
                }
                double n2 = 0.0;
                for (std::size_t u = 0; u < u_tot; ++u) n2 += cu[u] * wcu[u];
                lag.norm2_w[s] = static_cast<float>(n2);
            }
        }

        for (std::uint32_t c : st.dp_plain_coords) coord_to_u[c] = -1;
        for (std::uint32_t c : st.act_coords) coord_to_u[c] = -1;

        for (int d = 1; d <= st.L_prev; ++d) {
            st.P0[d - 1].resize(256);
            for (int sd = 0; sd < 16; ++sd) {
                for (int s0 = 0; s0 < 16; ++s0) {
                    double dot = 0.0;
                    for (std::size_t u = 0; u < u_tot; ++u) dot += C_u[d][sd * u_tot + u] * WC_u[0][s0 * u_tot + u];
                    st.P0[d - 1][sd * 16 + s0] = static_cast<float>(2.0 * dot);
                }
            }
        }

        st.P_par.assign(static_cast<std::size_t>((st.L_prev * (st.L_prev - 1)) / 2) * 256, 0.0f);
        int pidx = 0;
        for (int d1 = 1; d1 < st.L_prev; ++d1) {
            for (int d2 = d1 + 1; d2 <= st.L_prev; ++d2, ++pidx) {
                float* dst = st.P_par.data() + pidx * 256;
                for (int s1 = 0; s1 < 16; ++s1) {
                    for (int s2 = 0; s2 < 16; ++s2) {
                        double dot = 0.0;
                        for (std::size_t u = 0; u < u_tot; ++u) dot += C_u[d1][s1 * u_tot + u] * WC_u[d2][s2 * u_tot + u];
                        dst[s1 * 16 + s2] = static_cast<float>(2.0 * dot);
                    }
                }
            }
        }

        auto add_coset_term = [&](std::uint32_t coord, float rmu_sh, float weight) {
            CosetTerm ct;
            ct.coord = coord;
            ct.rmu_shift = rmu_sh;
            ct.weight = weight;
            ct.dlt = static_cast<float>(std::max(dlt_cov[coord], 1e-7));
            ct.inv_dlt = 1.0f / ct.dlt;
            ct.K_levels = static_cast<float>(1 << priv_cov[coord]);
            ct.half_Km1 = 0.5f * (ct.K_levels - 1.0f);
            std::memset(ct.cw0, 0, sizeof(ct.cw0));
            std::memset(ct.cw_prev, 0, sizeof(ct.cw_prev));
            if (const int j0 = find_in_table(m_int, coord); j0 >= 0) {
                const std::size_t w0 = supports_r[m].size();
                for (int s = 0; s < 16; ++s) ct.cw0[s] = static_cast<float>(C_tables[m][s * w0 + j0]);
            }
            for (int d = 1; d <= st.L_prev; ++d) {
                if (const int jd = find_in_table(m_int - d, coord); jd >= 0) {
                    const std::size_t wd = supports_r[m_int - d].size();
                    for (int s = 0; s < 16; ++s) ct.cw_prev[d - 1][s] = static_cast<float>(C_tables[m_int - d][s * wd + jd]);
                }
            }
            st.coset_terms.push_back(ct);
        };

        for (std::uint32_t c : dp_priv_coords) add_coset_term(c, 0.0f, 1.0f);
        for (std::size_t a = 0; a < a_len; ++a) {
            const std::uint32_t c = st.act_coords[a];
            if (priv_cov[c] > 0) {
                const double rv = rem_cov[m][a * a_len + a];
                const double dlt2 = std::max(dlt_cov[c] * dlt_cov[c], 1e-18);
                const double tm = tau_vec[c];
                const double th_w = std::exp(-2.0 * kPi * kPi * rv / dlt2) * (tm / std::max(rv + tm, 1e-18));
                if (th_w > 0.02) add_coset_term(c, st.rmu[a], static_cast<float>(th_w));
            }
        }

        for (std::uint32_t c : step_done[m]) {
            DoneCoordTerm dt;
            dt.coord = c;
            dt.has_priv = (priv_cov[c] > 0);
            if (dt.has_priv) {
                dt.dlt = static_cast<float>(std::max(dlt_cov[c], 1e-7));
                dt.inv_dlt = 1.0f / dt.dlt;
                dt.K_levels = static_cast<float>(1 << priv_cov[c]);
                dt.half_Km1 = 0.5f * (dt.K_levels - 1.0f);
            }
            std::memset(dt.cw, 0, sizeof(dt.cw));
            for (int d = 0; d <= st.L_prev; ++d) {
                if (const int jd = find_in_table(m_int - d, c); jd >= 0) {
                    const std::size_t wd = supports_r[m_int - d].size();
                    for (int s = 0; s < 16; ++s) dt.cw[d][s] = static_cast<float>(C_tables[m_int - d][s * wd + jd]);
                }
            }
            st.done_terms.push_back(dt);
        }
    }
}

struct PrivBitSpec {
    std::uint32_t coord;
    int bit_idx;
    double amp;
};

}  // namespace

std::pair<CodebookSpec, EncodedDatabase> encode_banded_aq(
    const float* data,
    std::size_t num_vectors,
    std::size_t dim,
    const float* centroids,
    std::size_t nlist,
    const VectorId* cluster_ids,
    const BuildOptions& options,
    int num_threads,
    BuildStats* out_stats) {
    ensure_cpu_supports_avx512_bandq();

    if (dim == 0) throw std::invalid_argument("bandq: dim must be >= 1");
    if (nlist == 0) throw std::invalid_argument("bandq: nlist must be >= 1");
    if (options.total_bits == 0 || (options.total_bits % 4) != 0) {
        throw std::invalid_argument("bandq: total_bits must be a positive multiple of 4");
    }
    if (!centroids) throw std::invalid_argument("bandq: centroids pointer must not be null");
    if (num_vectors > 0 && !data) throw std::invalid_argument("bandq: data pointer must not be null");
    const QueryPrior eff_prior =
        (options.query_prior == QueryPrior::InDistribution && options.train_queries && options.num_train_queries > 0)
            ? QueryPrior::Sampled
            : options.query_prior;
    if (eff_prior == QueryPrior::Sampled && (!options.train_queries || options.num_train_queries == 0)) {
        throw std::invalid_argument("bandq: QueryPrior::Sampled requires non-empty train_queries");
    }

    const int threads = std::max(1, num_threads <= 0 ? omp_get_max_threads() : num_threads);
    const auto t_total0 = std::chrono::steady_clock::now();
    BuildStats stats{};

    // 1. Coarse assignment (if `cluster_ids` is null, assign via AVX-512 CoarseEngine).
    std::vector<VectorId> owned_cids;
    const VectorId* cids = cluster_ids;
    if (!cids && num_vectors > 0) {
        const auto t_a0 = std::chrono::steady_clock::now();
        owned_cids.resize(num_vectors);
        CodebookSpec tmp_spec;
        tmp_spec.dim = dim;
        tmp_spec.active_dim = dim;
        tmp_spec.nlist = nlist;
        tmp_spec.metric = options.metric;
        tmp_spec.centroids.assign(centroids, centroids + nlist * dim);
        CoarseEngine coarse(tmp_spec);

        #pragma omp parallel num_threads(threads)
        {
            constexpr std::size_t kBatch = 64;
            std::vector<float> scratch_d(kBatch * coarse.padded_nlist());
            std::vector<std::uint64_t> scratch_h(2);
            std::vector<float> out_k(kBatch);
            #pragma omp for schedule(dynamic, 1)
            for (std::size_t b0 = 0; b0 < num_vectors; b0 += kBatch) {
                const std::size_t B = std::min(kBatch, num_vectors - b0);
                coarse.search_coarse_batch(data + b0 * dim, B, 1,
                                           scratch_d.data(), scratch_h.data(),
                                           owned_cids.data() + b0, out_k.data());
            }
        }
        cids = owned_cids.data();
        stats.assign_seconds = std::chrono::duration<double>(
            std::chrono::steady_clock::now() - t_a0).count();
    } else if (cids && num_vectors > 0) {
        for (std::size_t i = 0; i < num_vectors; ++i) {
            if (cids[i] >= nlist) throw std::invalid_argument("bandq: cluster_ids out of range");
        }
    }

    // 2. Stratified sample & Residual PCA (`O(N_tr)` reservoir sampling: zero `O(N)` buffer).
    const auto t_pca0 = std::chrono::steady_clock::now();
    const std::size_t N_tr = std::min(num_vectors, std::max<std::size_t>(options.max_train_samples, 1024));
    std::vector<std::size_t> tr_rows(N_tr);
    if (N_tr == num_vectors) {
        std::iota(tr_rows.begin(), tr_rows.end(), std::size_t{0});
    } else if (N_tr > 0) {
        std::mt19937_64 rng(options.seed + 12345ULL);
        for (std::size_t i = 0; i < N_tr; ++i) tr_rows[i] = i;
        for (std::size_t i = N_tr; i < num_vectors; ++i) {
            std::uniform_int_distribution<std::size_t> dist(0, i);
            const std::size_t j = dist(rng);
            if (j < N_tr) tr_rows[j] = i;
        }
        std::sort(tr_rows.begin(), tr_rows.end());
    }

    std::vector<double> lam_raw(dim, 1.0), V_full(dim * dim, 0.0);
    if (N_tr >= 2) {
        std::vector<double> cov(dim * dim, 0.0);
        accumulate_residual_cov_avx512(data, centroids, cids, tr_rows.data(), N_tr, dim, threads, cov.data());
        symmetric_eigen_desc(dim, cov, lam_raw, V_full, threads);
    } else {
        for (std::size_t i = 0; i < dim; ++i) V_full[i * dim + i] = 1.0;
    }

    std::vector<float> V_full_f32(dim * dim);
    for (std::size_t i = 0; i < dim * dim; ++i) V_full_f32[i] = static_cast<float>(V_full[i]);
    AlignedBuffer<float> full_rot_panels;
    pack_panels_avx512(V_full_f32.data(), dim, dim, full_rot_panels);
    const std::size_t padded_full = (dim + 15) & ~std::size_t{15};

    std::vector<float> Z_tr(N_tr * dim, 0.0f);
    std::vector<double> nrm_tr(N_tr, 0.0);
    if (N_tr > 0) {
        #pragma omp parallel for num_threads(threads) schedule(static)
        for (std::size_t b0 = 0; b0 < N_tr; b0 += 256) {
            const std::size_t B = std::min<std::size_t>(256, N_tr - b0);
            project_residuals_batch_avx512(data, centroids, cids, tr_rows.data() + b0, 0, B, dim,
                                           full_rot_panels.data(), dim, padded_full,
                                           Z_tr.data() + b0 * dim, nrm_tr.data() + b0);
        }
    }
    V_full_f32 = {};

    double mean_nrm = 0.0;
    for (std::size_t r = 0; r < N_tr; ++r) {
        nrm_tr[r] = std::sqrt(std::max(nrm_tr[r], 0.0));
        mean_nrm += nrm_tr[r];
    }
    mean_nrm = (N_tr > 0 && mean_nrm > 0.0) ? (mean_nrm / static_cast<double>(N_tr)) : 1.0;

    std::vector<double> vscale_tr(N_tr, 1.0), lam_norm(dim, 1.0);
    if (N_tr > 0) {
        std::fill(lam_norm.begin(), lam_norm.end(), 0.0);
        for (std::size_t r = 0; r < N_tr; ++r) {
            vscale_tr[r] = (nrm_tr[r] > 1e-9 * mean_nrm) ? (nrm_tr[r] / mean_nrm) : 1.0;
            const double inv_vs = 1.0 / vscale_tr[r];
            const float* zr = Z_tr.data() + r * dim;
            for (std::size_t d = 0; d < dim; ++d) {
                const double v = static_cast<double>(zr[d]) * inv_vs;
                lam_norm[d] += v * v;
            }
        }
        for (double& v : lam_norm) v /= static_cast<double>(N_tr);
    }

    // Directional query weights `wq[d]` along PCA axes:
    //   - Isotropic:      wq[d] = 1 (standard reconstruction MSE water-filling)
    //   - InDistribution: E_{q ~ base}[<v_d, q_eff>^2]^{1/2} (`q_eff = q - c_l` for L2, `q` for IP)
    //   - Sampled:        E_{q in train_queries}[<v_d, q_eff>^2]^{1/2}
    std::vector<double> wq(dim, 1.0);
    if (eff_prior == QueryPrior::InDistribution && N_tr > 0) {
        if (options.metric == Metric::L2) {
            double lam_raw_mean = 0.0;
            for (double v : lam_raw) lam_raw_mean += std::max(v, 0.0);
            lam_raw_mean = std::max(lam_raw_mean / static_cast<double>(dim), 1e-30);
            for (std::size_t d = 0; d < dim; ++d) {
                wq[d] = std::sqrt(std::max(lam_raw[d], 1e-30) / lam_raw_mean);
            }
        } else {
            AlignedBuffer<float> cent_rot(nlist * padded_full);
            gemm_panels_avx512(centroids, nlist, dim, full_rot_panels.data(), padded_full,
                               nullptr, cent_rot.data(), padded_full);
            std::vector<double> m2_q(dim, 0.0);
            for (std::size_t r = 0; r < N_tr; ++r) {
                const float* zr = Z_tr.data() + r * dim;
                const float* cr = cent_rot.data() + static_cast<std::size_t>(cids[tr_rows[r]]) * padded_full;
                for (std::size_t d = 0; d < dim; ++d) {
                    const double x_d = static_cast<double>(zr[d]) + static_cast<double>(cr[d]);
                    m2_q[d] += x_d * x_d;
                }
            }
            double m2_mean = 0.0;
            for (double v : m2_q) m2_mean += v;
            m2_mean = std::max(m2_mean / static_cast<double>(dim), 1e-30);
            for (std::size_t d = 0; d < dim; ++d) {
                wq[d] = std::sqrt(std::max(m2_q[d], 1e-6 * m2_mean) / m2_mean);
            }
        }
    } else if (eff_prior == QueryPrior::Sampled) {
        const std::size_t Nq = options.num_train_queries;
        std::vector<double> m2_q(dim, 0.0);
        if (options.metric == Metric::L2) {
            CodebookSpec q_spec;
            q_spec.dim = dim;
            q_spec.active_dim = dim;
            q_spec.nlist = nlist;
            q_spec.metric = Metric::L2;
            q_spec.centroids.assign(centroids, centroids + nlist * dim);
            CoarseEngine q_coarse(q_spec);

            #pragma omp parallel num_threads(threads)
            {
                constexpr std::size_t kBatch = 128;
                std::vector<float> scratch_d(kBatch * q_coarse.padded_nlist());
                std::vector<std::uint64_t> scratch_h(2);
                std::vector<VectorId> q_cids(kBatch);
                std::vector<float> out_k(kBatch);
                std::vector<float> q_proj(kBatch * dim);
                std::vector<double> q_nrm2(kBatch);
                std::vector<double> local_m2(dim, 0.0);

                #pragma omp for schedule(dynamic, 1)
                for (std::size_t b0 = 0; b0 < Nq; b0 += kBatch) {
                    const std::size_t B = std::min(kBatch, Nq - b0);
                    const float* q_ptr = options.train_queries + b0 * dim;
                    q_coarse.search_coarse_batch(q_ptr, B, 1, scratch_d.data(), scratch_h.data(),
                                                 q_cids.data(), out_k.data());
                    project_residuals_batch_avx512(q_ptr, centroids, q_cids.data(), nullptr, 0, B, dim,
                                                   full_rot_panels.data(), dim, padded_full,
                                                   q_proj.data(), q_nrm2.data());
                    for (std::size_t r = 0; r < B; ++r) {
                        const float* qr = q_proj.data() + r * dim;
                        for (std::size_t d = 0; d < dim; ++d) {
                            const double v = static_cast<double>(qr[d]);
                            local_m2[d] += v * v;
                        }
                    }
                }
                #pragma omp critical
                {
                    for (std::size_t d = 0; d < dim; ++d) m2_q[d] += local_m2[d];
                }
            }
        } else {
            #pragma omp parallel num_threads(threads)
            {
                constexpr std::size_t kBatch = 128;
                AlignedBuffer<float> q_proj(kBatch * padded_full);
                std::vector<double> local_m2(dim, 0.0);

                #pragma omp for schedule(dynamic, 1)
                for (std::size_t b0 = 0; b0 < Nq; b0 += kBatch) {
                    const std::size_t B = std::min(kBatch, Nq - b0);
                    gemm_panels_avx512(options.train_queries + b0 * dim, B, dim,
                                       full_rot_panels.data(), padded_full,
                                       nullptr, q_proj.data(), padded_full);
                    for (std::size_t r = 0; r < B; ++r) {
                        const float* qr = q_proj.data() + r * padded_full;
                        for (std::size_t d = 0; d < dim; ++d) {
                            const double v = static_cast<double>(qr[d]);
                            local_m2[d] += v * v;
                        }
                    }
                }
                #pragma omp critical
                {
                    for (std::size_t d = 0; d < dim; ++d) m2_q[d] += local_m2[d];
                }
            }
        }
        double m2_mean = 0.0;
        for (double v : m2_q) m2_mean += v;
        m2_mean = std::max(m2_mean / static_cast<double>(dim), 1e-30);
        for (std::size_t d = 0; d < dim; ++d) {
            wq[d] = std::sqrt(std::max(m2_q[d], 1e-6 * m2_mean) / m2_mean);
        }
    }
    full_rot_panels = AlignedBuffer<float>{};

    std::vector<double> lam_plan(dim, 1.0);
    double total_plan_energy = 0.0;
    for (std::size_t d = 0; d < dim; ++d) {
        lam_plan[d] = std::max(lam_norm[d] * wq[d] * wq[d], 1e-30);
        total_plan_energy += lam_plan[d];
    }
    stats.pca_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_pca0).count();

    // 3. Closed-form zero-empty plan + Walsh tight-frame initialization.
    const auto t_init0 = std::chrono::steady_clock::now();
    BandedPlan plan = build_banded_plan(lam_plan, options.total_bits, options.overlap);

    std::vector<std::uint8_t> covered(dim, 0);
    for (const auto& S : plan.supports) for (std::size_t c : S) covered[c] = 1;
    for (std::size_t i = 0; i < dim; ++i) if (plan.priv_bits[i] > 0) covered[i] = 1;

    std::vector<std::size_t> cidx;
    std::vector<int> remap(dim, -1);
    double cov_energy = 0.0;
    for (std::size_t i = 0; i < dim; ++i) {
        if (covered[i]) {
            remap[i] = static_cast<int>(cidx.size());
            cidx.push_back(i);
            cov_energy += lam_plan[i];
        }
    }
    if (cidx.empty()) { remap[0] = 0; cidx.push_back(0); cov_energy = lam_plan[0]; }

    const std::size_t Dc = cidx.size();
    const double drop_frac = std::max(total_plan_energy - cov_energy, 0.0) / std::max(total_plan_energy, 1e-30);
    const std::size_t M_chain = plan.supports.size();

    std::vector<std::vector<std::uint32_t>> supports_r(M_chain), cells_r(plan.cells.size());
    for (std::size_t m = 0; m < M_chain; ++m) {
        for (std::size_t c : plan.supports[m]) supports_r[m].push_back(static_cast<std::uint32_t>(remap[c]));
    }
    for (std::size_t k = 0; k < plan.cells.size(); ++k) {
        for (std::size_t c : plan.cells[k]) if (remap[c] >= 0) cells_r[k].push_back(static_cast<std::uint32_t>(remap[c]));
    }

    const double unit = std::sqrt(std::max(lam_plan[cidx[0]], 1e-30));
    std::vector<double> sd_cov(Dc), rates_cov(Dc), tau_vec(Dc), rot_col_mul(Dc);
    std::vector<int> priv_cov(Dc);
    std::vector<float> coding_col_mul(Dc);
    // Finite-alphabet Zador-Gersho prior distortion factor over ideal Shannon 2^{-2r}.
    constexpr double kKalmanPriorInflation = 1.875;
    for (std::size_t j = 0; j < Dc; ++j) {
        const std::size_t orig_d = cidx[j];
        sd_cov[j] = std::sqrt(lam_plan[orig_d]) / unit;
        rates_cov[j] = plan.rates[orig_d];
        priv_cov[j] = plan.priv_bits[orig_d];
        tau_vec[j] = kKalmanPriorInflation * (sd_cov[j] * sd_cov[j]) * std::pow(2.0, -2.0 * rates_cov[j]);
        coding_col_mul[j] = static_cast<float>(wq[orig_d] / unit);
        rot_col_mul[j] = unit / wq[orig_d];
    }

    std::vector<float> X_tr_coding(N_tr * Dc, 0.0f);
    for (std::size_t r = 0; r < N_tr; ++r) {
        const float inv_vs = static_cast<float>(1.0 / vscale_tr[r]);
        const float* zr = Z_tr.data() + r * dim;
        float* dst = X_tr_coding.data() + r * Dc;
        for (std::size_t j = 0; j < Dc; ++j) dst[j] = zr[cidx[j]] * inv_vs * coding_col_mul[j];
    }
    Z_tr = {};

    CodebookSpec spec;
    spec.dim = dim;
    spec.active_dim = Dc;
    spec.nlist = nlist;
    spec.metric = options.metric;
    spec.centroids.assign(centroids, centroids + nlist * dim);
    spec.rotation.resize(dim * Dc);
    for (std::size_t i = 0; i < dim; ++i) {
        for (std::size_t j = 0; j < Dc; ++j) spec.rotation[i * Dc + j] = static_cast<float>(V_full[i * dim + cidx[j]]);
    }
    V_full = {};

    std::vector<std::vector<double>> C_tables;
    std::vector<double> dlt_cov;
    init_walsh_tight_frame(Dc, supports_r, cells_r, plan.valid_cover,
                           sd_cov, rates_cov, priv_cov, options.seed, threads,
                           C_tables, dlt_cov);
    stats.init_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_init0).count();

    // 4. 2-stage progressive cyclic mini-batch sparse Cholesky training.
    const auto t_train0 = std::chrono::steady_clock::now();
    CompiledBandedEncoder compiled_enc;

    if (options.train_codebook && N_tr >= 64) {
        compile_banded_encoder(Dc, supports_r, C_tables, dlt_cov, priv_cov, tau_vec, compiled_enc);

        struct CovEntry { int m, j; };
        std::vector<std::vector<CovEntry>> coord_cov(Dc);
        for (std::size_t m = 0; m < M_chain; ++m) {
            for (std::size_t j = 0; j < supports_r[m].size(); ++j) {
                coord_cov[supports_r[m][j]].push_back({static_cast<int>(m), static_cast<int>(j)});
            }
        }

        struct TrainStage { std::size_t mb; int beam; double rel_eps; double mom; bool stage_end; };
        std::vector<TrainStage> schedule;
        for (int i = 0; i < 10; ++i) schedule.push_back({std::min<std::size_t>(10000, N_tr), 24, 8e-3, 0.70, i == 9});
        for (int i = 0; i < 4; ++i)  schedule.push_back({std::min<std::size_t>(40000, N_tr), 48, 2e-3, 0.60, i == 3});

        const std::size_t max_mb = std::min<std::size_t>(40000, N_tr);
        std::vector<std::uint8_t> mb_chain_codes(max_mb * std::max<std::size_t>(M_chain, 1));
        std::vector<std::uint16_t> mb_priv_codes(max_mb * Dc, 0);
        std::vector<EncodeThreadScratch> scratches(threads);
        for (auto& ws : scratches) ws.init(M_chain, Dc);

        std::vector<std::vector<double>> C_prev;
        std::vector<double> dlt_prev;
        std::size_t cursor = 0;

        for (std::size_t st_idx = 0; st_idx < schedule.size(); ++st_idx) {
            const TrainStage& ts = schedule[st_idx];
            const std::size_t base_idx = cursor;
            cursor = (cursor + ts.mb) % N_tr;

            #pragma omp parallel num_threads(threads)
            {
                const int tid = omp_get_thread_num();
                std::vector<float> r_chain_loc(Dc);
                #pragma omp for schedule(dynamic, 32)
                for (std::size_t r = 0; r < ts.mb; ++r) {
                    const std::size_t idx = (base_idx + r) % N_tr;
                    const float* x_row = X_tr_coding.data() + idx * Dc;
                    std::uint8_t* ch_out = mb_chain_codes.data() + r * std::max<std::size_t>(M_chain, 1);

                    if (M_chain > 0) encode_vector_banded_avx512(compiled_enc, x_row, ts.beam, ch_out, scratches[tid]);
                    std::fill(r_chain_loc.begin(), r_chain_loc.end(), 0.0f);
                    for (std::size_t m = 0; m < M_chain; ++m) {
                        const auto& sup = supports_r[m];
                        const std::size_t wm = sup.size();
                        const float* cw = compiled_enc.tables_rowmajor[m].data() + static_cast<std::size_t>(ch_out[m]) * wm;
                        for (std::size_t j = 0; j < wm; ++j) r_chain_loc[sup[j]] += cw[j];
                    }
                    std::uint16_t* pr_out = mb_priv_codes.data() + r * Dc;
                    for (std::size_t i = 0; i < Dc; ++i) {
                        if (priv_cov[i] > 0) {
                            const double Kl = static_cast<double>(1 << priv_cov[i]);
                            const double dlt = std::max(dlt_cov[i], 1e-7);
                            const double q = std::clamp(std::floor(static_cast<double>(x_row[i] - r_chain_loc[i]) / dlt + 0.5 * Kl), 0.0, Kl - 1.0);
                            pr_out[i] = static_cast<std::uint16_t>(q);
                        }
                    }
                }
            }

            std::vector<std::vector<double>> C_ls = C_tables;
            std::vector<double> dlt_ls = dlt_cov;

            #pragma omp parallel for num_threads(threads) schedule(dynamic, 2)
            for (std::size_t i = 0; i < Dc; ++i) {
                const auto& ci = coord_cov[i];
                const int k = static_cast<int>(ci.size());
                const bool has_pr = (priv_cov[i] > 0);
                const int P = 16 * k + (has_pr ? 1 : 0);
                if (P == 0) continue;

                std::vector<double> AtA(static_cast<std::size_t>(P) * P, 0.0), Atx(P, 0.0), wold(P, 0.0), wnew;
                for (int p = 0; p < k; ++p) {
                    const std::size_t wm = supports_r[ci[p].m].size();
                    for (int s = 0; s < 16; ++s) wold[p * 16 + s] = C_tables[ci[p].m][s * wm + ci[p].j];
                }
                if (has_pr) wold[16 * k] = dlt_cov[i];

                const double half_Km1 = has_pr ? (0.5 * static_cast<double>((1 << priv_cov[i]) - 1)) : 0.0;
                int slots[8];
                for (std::size_t r = 0; r < ts.mb; ++r) {
                    const std::size_t idx = (base_idx + r) % N_tr;
                    const double xv = static_cast<double>(X_tr_coding[idx * Dc + i]);
                    const std::uint8_t* cd = mb_chain_codes.data() + r * std::max<std::size_t>(M_chain, 1);
                    for (int p = 0; p < k; ++p) slots[p] = p * 16 + cd[ci[p].m];
                    for (int p = 0; p < k; ++p) {
                        const int sp = slots[p];
                        Atx[sp] += xv;
                        for (int q = 0; q <= p; ++q) AtA[sp * P + slots[q]] += 1.0;
                    }
                    if (has_pr) {
                        const double zv = static_cast<double>(mb_priv_codes[r * Dc + i]) - half_Km1;
                        const int pr_slot = 16 * k;
                        Atx[pr_slot] += xv * zv;
                        AtA[pr_slot * P + pr_slot] += zv * zv;
                        for (int p = 0; p < k; ++p) AtA[pr_slot * P + slots[p]] += zv;
                    }
                }

                double tr_ch = 0.0;
                for (int u = 0; u < 16 * k; ++u) tr_ch += AtA[u * P + u];
                for (int u = 0; u < P; ++u) for (int v = 0; v < u; ++v) AtA[v * P + u] = AtA[u * P + v];

                const double reg_base = (k > 0 ? std::max(tr_ch / static_cast<double>(16 * k), 1.0) : std::max(AtA[0], 1.0)) * ts.rel_eps;
                for (int u = 0; u < 16 * k; ++u) { AtA[u * P + u] += reg_base; Atx[u] += reg_base * wold[u]; }
                if (has_pr) {
                    const double reg_pr = reg_base * 0.05;
                    AtA[(16 * k) * P + (16 * k)] += reg_pr;
                    Atx[16 * k] += reg_pr * wold[16 * k];
                }

                cholesky_solve_spd(P, AtA, Atx, wnew);
                for (int p = 0; p < k; ++p) {
                    const std::size_t wm = supports_r[ci[p].m].size();
                    for (int s = 0; s < 16; ++s) C_ls[ci[p].m][s * wm + ci[p].j] = wnew[p * 16 + s];
                }
                if (has_pr) dlt_ls[i] = std::max(wnew[16 * k], 1e-5);
            }

            if (!C_prev.empty() && !ts.stage_end && ts.mom > 0.0) {
                for (std::size_t m = 0; m < M_chain; ++m) {
                    for (std::size_t u = 0; u < C_tables[m].size(); ++u) {
                        C_tables[m][u] = C_ls[m][u] + ts.mom * (C_ls[m][u] - C_prev[m][u]);
                    }
                }
                for (std::size_t i = 0; i < Dc; ++i) {
                    if (priv_cov[i] > 0) dlt_cov[i] = std::max(dlt_ls[i] + ts.mom * (dlt_ls[i] - dlt_prev[i]), 1e-5);
                }
            } else {
                C_tables = C_ls;
                dlt_cov = dlt_ls;
            }
            C_prev = std::move(C_ls);
            dlt_prev = std::move(dlt_ls);

            if (st_idx + 1 < schedule.size()) {
                compile_banded_encoder(Dc, supports_r, C_tables, dlt_cov, priv_cov, tau_vec, compiled_enc);
            }
        }
    }
    X_tr_coding = {};

    compile_banded_encoder(Dc, supports_r, C_tables, dlt_cov, priv_cov, tau_vec, compiled_enc);
    stats.train_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_train0).count();

    // 5. Pack `M_chain` banded tables + `M_priv` 4-bit orthogonal coset LUTs into `CodebookSpec`.
    std::vector<PrivBitSpec> bit_specs;
    for (std::size_t i = 0; i < Dc; ++i) {
        for (int b = 0; b < priv_cov[i]; ++b) {
            bit_specs.push_back({static_cast<std::uint32_t>(i), b, dlt_cov[i] * std::pow(2.0, static_cast<double>(b) - 1.0)});
        }
    }
    std::stable_sort(bit_specs.begin(), bit_specs.end(),
                     [](const PrivBitSpec& a, const PrivBitSpec& b) { return a.amp > b.amp; });

    const std::size_t M_priv = bit_specs.size() / 4;
    const std::size_t M_total = M_chain + M_priv;
    spec.tables.resize(M_total);

    for (std::size_t m = 0; m < M_chain; ++m) {
        TableSpec& ts = spec.tables[m];
        ts.coords = supports_r[m];
        const std::size_t w = ts.coords.size();
        ts.codewords.resize(16 * w);
        for (int s = 0; s < 16; ++s) {
            for (std::size_t j = 0; j < w; ++j) {
                ts.codewords[s * w + j] = static_cast<float>(C_tables[m][s * w + j] * rot_col_mul[ts.coords[j]]);
            }
        }
    }

    std::vector<std::vector<std::uint32_t>> priv_lut_coords(M_priv);
    std::vector<std::vector<float>> priv_lut_coding(M_priv);
    for (std::size_t u = 0; u < M_priv; ++u) {
        std::vector<std::uint32_t> uniq;
        for (int bp = 0; bp < 4; ++bp) uniq.push_back(bit_specs[4 * u + bp].coord);
        std::sort(uniq.begin(), uniq.end());
        uniq.erase(std::unique(uniq.begin(), uniq.end()), uniq.end());

        const std::size_t w = uniq.size();
        priv_lut_coords[u] = uniq;
        priv_lut_coding[u].assign(16 * w, 0.0f);
        spec.tables[M_chain + u].coords = uniq;
        spec.tables[M_chain + u].codewords.assign(16 * w, 0.0f);

        for (int bp = 0; bp < 4; ++bp) {
            const PrivBitSpec& bs = bit_specs[4 * u + bp];
            const std::size_t col_loc = static_cast<std::size_t>(
                std::lower_bound(uniq.begin(), uniq.end(), bs.coord) - uniq.begin());
            const double rot_amp = bs.amp * rot_col_mul[bs.coord];
            for (int s = 0; s < 16; ++s) {
                const double sign = ((s >> bp) & 1) ? 1.0 : -1.0;
                priv_lut_coding[u][s * w + col_loc] += static_cast<float>(bs.amp * sign);
                spec.tables[M_chain + u].codewords[s * w + col_loc] += static_cast<float>(rot_amp * sign);
            }
        }
    }

    stats.active_dim = Dc;
    stats.chain_tables = M_chain;
    stats.coset_tables = M_priv;

    // 6. Full database encoding (chunked active-subspace projection + AVX-512 M-algorithm + LS scale).
    const auto t_enc0 = std::chrono::steady_clock::now();
    EncodedDatabase db;
    db.lists.resize(nlist);

    if (num_vectors > 0) {
        std::vector<std::size_t> list_counts(nlist, 0), list_write_pos(nlist, 0);
        std::vector<std::uint32_t> row_slot_in_list(num_vectors, 0);
        for (std::size_t i = 0; i < num_vectors; ++i) list_counts[cids[i]] += 1;

        const std::size_t packed_stride = (M_total + 1) >> 1;
        const bool keep_norms2 = (options.metric == Metric::L2);
        for (std::size_t l = 0; l < nlist; ++l) {
            const std::size_t nl = list_counts[l];
            db.lists[l].ids.resize(nl);
            db.lists[l].codes.assign(nl * packed_stride, 0U);
            db.lists[l].scales.resize(nl);
            if (keep_norms2) db.lists[l].norms2.resize(nl);
        }
        for (std::size_t i = 0; i < num_vectors; ++i) {
            const VectorId l = cids[i];
            const std::size_t slot = list_write_pos[l]++;
            row_slot_in_list[i] = static_cast<std::uint32_t>(slot);
            db.lists[l].ids[slot] = static_cast<VectorId>(i);
        }

        AlignedBuffer<float> act_rot_panels;
        pack_panels_avx512(spec.rotation.data(), dim, Dc, act_rot_panels);
        const std::size_t padded_Dc = (Dc + 15) & ~std::size_t{15};

        constexpr std::size_t kChunk = 16384;
        std::vector<float> Z_chunk(std::min(num_vectors, kChunk) * Dc);
        std::vector<double> rn_chunk(std::min(num_vectors, kChunk));
        std::vector<EncodeThreadScratch> enc_scratches(threads);
        for (auto& ws : enc_scratches) ws.init(M_chain, Dc);

        double sum_coding_err2 = 0.0, sum_rel_err2 = 0.0;
        std::size_t count_rel = 0;

        for (std::size_t base0 = 0; base0 < num_vectors; base0 += kChunk) {
            const std::size_t B = std::min(kChunk, num_vectors - base0);

            #pragma omp parallel for num_threads(threads) schedule(static)
            for (std::size_t sub = 0; sub < B; sub += 128) {
                const std::size_t cnt = std::min<std::size_t>(128, B - sub);
                project_residuals_batch_avx512(data, centroids, cids, nullptr, base0 + sub, cnt, dim,
                                               act_rot_panels.data(), Dc, padded_Dc,
                                               Z_chunk.data() + sub * Dc, rn_chunk.data() + sub);
            }

            #pragma omp parallel num_threads(threads) reduction(+:sum_coding_err2, sum_rel_err2, count_rel)
            {
                const int tid = omp_get_thread_num();
                EncodeThreadScratch& ws = enc_scratches[tid];
                std::vector<float> x_cod(Dc), r_cod(Dc);
                std::vector<std::uint8_t> codes_full(M_total, 0);
                std::vector<std::uint16_t> priv_q(Dc, 0);

                #pragma omp for schedule(dynamic, 32)
                for (std::size_t r = 0; r < B; ++r) {
                    const std::size_t gid = base0 + r;
                    const float* z_cov = Z_chunk.data() + r * Dc;
                    const double rn = std::max(rn_chunk[r], 0.0);
                    const double nrm = std::sqrt(rn);
                    const float inv_vs = static_cast<float>(1.0 / ((nrm > 1e-9 * mean_nrm) ? (nrm / mean_nrm) : 1.0));

                    for (std::size_t j = 0; j < Dc; ++j) x_cod[j] = z_cov[j] * inv_vs * coding_col_mul[j];

                    if (M_chain > 0) encode_vector_banded_avx512(compiled_enc, x_cod.data(), options.beam_width, codes_full.data(), ws);
                    std::fill(r_cod.begin(), r_cod.end(), 0.0f);
                    for (std::size_t m = 0; m < M_chain; ++m) {
                        const auto& sup = supports_r[m];
                        const std::size_t wm = sup.size();
                        const float* cw = compiled_enc.tables_rowmajor[m].data() + static_cast<std::size_t>(codes_full[m]) * wm;
                        for (std::size_t j = 0; j < wm; ++j) r_cod[sup[j]] += cw[j];
                    }
                    if (M_priv > 0) {
                        for (std::size_t i = 0; i < Dc; ++i) {
                            if (priv_cov[i] > 0) {
                                const double Kl = static_cast<double>(1 << priv_cov[i]);
                                const double dlt = std::max(dlt_cov[i], 1e-7);
                                priv_q[i] = static_cast<std::uint16_t>(
                                    std::clamp(std::floor(static_cast<double>(x_cod[i] - r_cod[i]) / dlt + 0.5 * Kl), 0.0, Kl - 1.0));
                            }
                        }
                        for (std::size_t u = 0; u < M_priv; ++u) {
                            std::uint8_t nib = 0;
                            for (int bp = 0; bp < 4; ++bp) {
                                const PrivBitSpec& bs = bit_specs[4 * u + bp];
                                nib |= static_cast<std::uint8_t>(((priv_q[bs.coord] >> bs.bit_idx) & 1U) << bp);
                            }
                            codes_full[M_chain + u] = nib;
                            const auto& uniq = priv_lut_coords[u];
                            const std::size_t wu = uniq.size();
                            const float* cw = priv_lut_coding[u].data() + static_cast<std::size_t>(nib) * wu;
                            for (std::size_t j = 0; j < wu; ++j) r_cod[uniq[j]] += cw[j];
                        }
                    }

                    double alpha = 0.0, beta = 0.0;
                    for (std::size_t j = 0; j < Dc; ++j) {
                        const double df = static_cast<double>(x_cod[j]) - static_cast<double>(r_cod[j]);
                        sum_coding_err2 += df * df;
                        const double rhat_j = static_cast<double>(r_cod[j]) * rot_col_mul[j];
                        alpha += static_cast<double>(z_cov[j]) * rhat_j;
                        beta += rhat_j * rhat_j;
                    }
                    const double s_ls = (beta > 1e-30) ? std::max(alpha / beta, 0.0) : 0.0;
                    const float final_scale = static_cast<float>(s_ls);

                    if (rn > 1e-20) {
                        const double s_d = static_cast<double>(final_scale);
                        sum_rel_err2 += std::max(rn - 2.0 * s_d * alpha + s_d * s_d * beta, 0.0) / rn;
                        count_rel += 1;
                    }

                    EncodedList& dst_list = db.lists[cids[gid]];
                    const std::size_t slot = row_slot_in_list[gid];
                    dst_list.scales[slot] = final_scale;
                    if (keep_norms2) dst_list.norms2[slot] = static_cast<float>(rn);

                    std::uint8_t* c_dst = dst_list.codes.data() + slot * packed_stride;
                    for (std::size_t m = 0; m < M_total; m += 2) {
                        const std::uint8_t lo_nib = codes_full[m] & 0x0fU;
                        const std::uint8_t hi_nib = (m + 1 < M_total) ? ((codes_full[m + 1] & 0x0fU) << 4) : 0U;
                        c_dst[m >> 1] = static_cast<std::uint8_t>(lo_nib | hi_nib);
                    }
                }
            }
        }

        stats.coding_wmse = (unit * unit * sum_coding_err2 / static_cast<double>(num_vectors))
                            / std::max(total_plan_energy, 1e-30) + drop_frac;
        const double shannon_frac = plan.d_shannon_raw / std::max(total_plan_energy, 1e-30);
        stats.shannon_ratio = (shannon_frac > 1e-30) ? (stats.coding_wmse / shannon_frac) : 0.0;
        stats.relative_residual_mse = count_rel > 0 ? (sum_rel_err2 / static_cast<double>(count_rel)) : 0.0;
    }

    if (options.train_queries && options.num_train_queries > 0) {
        const std::size_t q_take = std::min<std::size_t>(64, options.num_train_queries);
        const std::size_t q_stride = std::max<std::size_t>(1, options.num_train_queries / q_take);
        spec.sample_queries.resize(q_take * dim);
        for (std::size_t qi = 0; qi < q_take; ++qi) {
            const float* src_q = options.train_queries + ((qi * q_stride) % options.num_train_queries) * dim;
            std::copy_n(src_q, dim, spec.sample_queries.data() + qi * dim);
        }
    }

    stats.encode_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_enc0).count();
    stats.total_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_total0).count();
    if (out_stats) *out_stats = stats;
    return {std::move(spec), std::move(db)};
}

}  // namespace bandq::detail
