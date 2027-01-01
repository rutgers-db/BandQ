// End-to-End Recall@K & QPS Benchmark (`bench_e2e.cpp`) for native `.bandq` indexes.

#include "bandq.hpp"
#include "fvecs_io.hpp"

#include <omp.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

namespace {

std::vector<std::size_t> parse_csv_sizes(const std::string& s) {
    std::vector<std::size_t> out;
    std::stringstream ss(s);
    std::string item;
    while (std::getline(ss, item, ',')) {
        if (!item.empty()) out.push_back(static_cast<std::size_t>(std::stoull(item)));
    }
    return out;
}

double compute_recall_at_k(const bandq::VectorId* pred,
                           const bench_io::IvecsData& gt,
                           std::size_t nq,
                           std::size_t k) {
    double hits = 0.0;
    const std::size_t gk = std::min(k, gt.dim);
    for (std::size_t q = 0; q < nq; ++q) {
        std::unordered_set<bandq::VectorId> truth;
        truth.reserve(gk * 2);
        const std::int32_t* gr = gt.data.data() + q * gt.dim;
        for (std::size_t j = 0; j < gk; ++j) truth.insert(static_cast<bandq::VectorId>(gr[j]));
        const bandq::VectorId* pr = pred + q * k;
        std::size_t c = 0;
        for (std::size_t j = 0; j < k; ++j) {
            if (truth.count(pr[j])) ++c;
        }
        hits += static_cast<double>(c) / static_cast<double>(k);
    }
    return hits / static_cast<double>(nq);
}

}  // namespace

int main(int argc, char** argv) {
    std::string index_path, base_path, query_path, gt_path;
    std::string nprobe_str = "10,20,50,100,200,400";
    std::string rerank_str;
    std::size_t top_k = 100;
    int threads = 24;
    int repeats = 3;
    float prune_sigma = 3.0f;
    float lut_span_ratio = 8.0f;
    float refine_lut_frac = 0.30f;
    bool refine_lut = true;

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) throw std::runtime_error("Missing value for " + arg);
            return argv[++i];
        };
        if (arg == "--index") index_path = next();
        else if (arg == "--base") base_path = next();
        else if (arg == "--queries") query_path = next();
        else if (arg == "--gt") gt_path = next();
        else if (arg == "--nprobes") nprobe_str = next();
        else if (arg == "--rerank") rerank_str = next();
        else if (arg == "--top-k") top_k = std::stoull(next());
        else if (arg == "--threads") threads = std::stoi(next());
        else if (arg == "--repeats") repeats = std::stoi(next());
        else if (arg == "--prune-sigma") {
            const std::string v = next();
            prune_sigma = (v == "inf") ? std::numeric_limits<float>::infinity() : std::stof(v);
        }
        else if (arg == "--lut-span-ratio") lut_span_ratio = std::stof(next());
        else if (arg == "--refine-lut-frac") refine_lut_frac = std::stof(next());
        else if (arg == "--no-refine-lut") refine_lut = false;
        else throw std::runtime_error("Unknown argument: " + arg);
    }

    if (index_path.empty() || query_path.empty() || gt_path.empty()) {
        std::cerr << "Usage: bench_e2e --index <index.bandq> --queries <q.fvecs|.fbin> --gt <gt.ivecs|.ibin> "
                     "[--nprobes 10,20,50,100,200] [--threads 24] [--repeats 5] "
                     "[--rerank 200,400 --base <base.fvecs|.fbin>]\n";
        return 1;
    }

    const bench_io::FvecsData queries = bench_io::read_fvecs(query_path);
    const bench_io::IvecsData gt = bench_io::read_ivecs(gt_path);

    const auto t_load0 = std::chrono::steady_clock::now();
    const bandq::Index index = bandq::Index::load(index_path, threads);
    const double load_s = std::chrono::duration<double>(
        std::chrono::steady_clock::now() - t_load0).count();

    const bool is_ip = (index.metric() == bandq::Metric::InnerProduct);
    std::printf("index_ready dim=%zu metric=%s tables=%zu bits=%zu nlist=%zu vecs=%zu load_s=%.3f\n",
                index.dim(), is_ip ? "ip" : "l2", index.num_tables(), index.total_bits(),
                index.nlist(), index.num_vectors(), load_s);

    const auto nprobes = parse_csv_sizes(nprobe_str);
    std::vector<bandq::VectorId> out_ids(queries.rows * top_k);
    std::vector<float> out_scores(queries.rows * top_k);

    {
        bandq::SearchOptions wopt;
        wopt.top_k = top_k;
        wopt.nprobe = nprobes.front();
        wopt.prune_sigma = prune_sigma;
        wopt.lut_span_ratio = lut_span_ratio;
        wopt.refine_lut = refine_lut;
        wopt.refine_lut_fraction = refine_lut_frac;
        index.search(queries.data.data(), std::min<std::size_t>(128, queries.rows),
                     wopt, out_ids.data(), out_scores.data(), threads);
    }

    std::printf("sweep_header bits,nprobe,threads,repeats,prune_sigma,recall@%zu,qps\n", top_k);
    for (std::size_t np : nprobes) {
        bandq::SearchOptions opt;
        opt.top_k = top_k;
        opt.nprobe = np;
        opt.prune_sigma = prune_sigma;
        opt.lut_span_ratio = lut_span_ratio;
        opt.refine_lut = refine_lut;
        opt.refine_lut_fraction = refine_lut_frac;

        const auto t0 = std::chrono::steady_clock::now();
        for (int rep = 0; rep < repeats; ++rep) {
            index.search(queries.data.data(), queries.rows, opt,
                         out_ids.data(), out_scores.data(), threads);
        }
        const double wall_s = std::chrono::duration<double>(
            std::chrono::steady_clock::now() - t0).count();
        const double qps = static_cast<double>(queries.rows * repeats) / wall_s;
        const double recall = compute_recall_at_k(out_ids.data(), gt, queries.rows, top_k);
        std::printf("sweep %zu,%zu,%d,%d,%.2f,%.6f,%.1f\n",
                    index.total_bits(), np, threads, repeats, prune_sigma, recall, qps);
        std::fflush(stdout);
    }

    if (!rerank_str.empty() && !base_path.empty()) {
        const bench_io::FvecsData base_raw = bench_io::read_fvecs(base_path);
        const auto reranks = parse_csv_sizes(rerank_str);
        const std::size_t np = nprobes.back();
        const std::size_t d = base_raw.dim;

        std::printf("rerank_header bits,nprobe,rerank_k,threads,repeats,recall@%zu,qps\n", top_k);
        for (std::size_t rk : reranks) {
            const std::size_t fetch_k = std::max(rk, top_k);
            std::vector<bandq::VectorId> cand_ids(queries.rows * fetch_k);
            std::vector<float> cand_scores(queries.rows * fetch_k);
            std::vector<bandq::VectorId> final_ids(queries.rows * top_k);

            bandq::SearchOptions opt;
            opt.top_k = fetch_k;
            opt.nprobe = np;
            opt.prune_sigma = prune_sigma;
            opt.lut_span_ratio = lut_span_ratio;
            opt.refine_lut = refine_lut;
            opt.refine_lut_fraction = refine_lut_frac;

            const auto t0 = std::chrono::steady_clock::now();
            for (int rep = 0; rep < repeats; ++rep) {
                index.search(queries.data.data(), queries.rows, opt,
                             cand_ids.data(), cand_scores.data(), threads);

                #pragma omp parallel for num_threads(threads) schedule(static)
                for (std::size_t q = 0; q < queries.rows; ++q) {
                    const float* qv = queries.data.data() + q * d;
                    const bandq::VectorId* qc = cand_ids.data() + q * fetch_k;
                    std::vector<std::pair<float, bandq::VectorId>> scored;
                    scored.reserve(fetch_k);
                    for (std::size_t j = 0; j < fetch_k; ++j) {
                        const bandq::VectorId vid = qc[j];
                        if (vid >= base_raw.rows) continue;
                        const float* bv = base_raw.data.data() + static_cast<std::size_t>(vid) * d;
                        float acc = 0.0f;
                        if (is_ip) {
                            for (std::size_t u = 0; u < d; ++u) acc -= qv[u] * bv[u];
                        } else {
                            for (std::size_t u = 0; u < d; ++u) {
                                const float df = qv[u] - bv[u];
                                acc += df * df;
                            }
                        }
                        scored.push_back({acc, vid});
                    }
                    const std::size_t keep = std::min(top_k, scored.size());
                    std::partial_sort(scored.begin(), scored.begin() + static_cast<std::ptrdiff_t>(keep), scored.end());
                    bandq::VectorId* dst = final_ids.data() + q * top_k;
                    for (std::size_t j = 0; j < keep; ++j) dst[j] = scored[j].second;
                    for (std::size_t j = keep; j < top_k; ++j) dst[j] = bandq::kInvalidId;
                }
            }
            const double wall_s = std::chrono::duration<double>(
                std::chrono::steady_clock::now() - t0).count();
            const double qps = static_cast<double>(queries.rows * repeats) / wall_s;
            const double recall = compute_recall_at_k(final_ids.data(), gt, queries.rows, top_k);
            std::printf("rerank %zu,%zu,%zu,%d,%d,%.6f,%.1f\n",
                        index.total_bits(), np, fetch_k, threads, repeats, recall, qps);
            std::fflush(stdout);
        }
    }
    return 0;
}
