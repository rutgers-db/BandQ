// Standalone Banded-AQ (`t = 5 + 4-bit Coset LUTs`) Index Builder (`build_index.cpp`).
// Builds a ready-to-query `.bandq` BandQ index directly from raw `.fvecs`/`.fbin` vectors
// and coarse IVF centroids (with optional precomputed `.ivecs`/`.ibin` cluster assignments).

#include "bandq.hpp"
#include "fvecs_io.hpp"

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

int main(int argc, char** argv) {
    std::string base_path, cent_path, cids_path, train_q_path, out_path;
    bandq::BuildOptions opt;
    int threads = 0;

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) throw std::runtime_error("Missing value for " + arg);
            return argv[++i];
        };
        if (arg == "--base") base_path = next();
        else if (arg == "--centroids") cent_path = next();
        else if (arg == "--cids") cids_path = next();
        else if (arg == "--train-queries") {
            train_q_path = next();
            opt.query_prior = bandq::QueryPrior::Sampled;
        }
        else if (arg == "--query-prior") {
            const std::string p = next();
            if (p == "id") opt.query_prior = bandq::QueryPrior::InDistribution;
            else if (p == "iso") opt.query_prior = bandq::QueryPrior::Isotropic;
            else if (p == "sampled") opt.query_prior = bandq::QueryPrior::Sampled;
            else throw std::runtime_error("Unknown --query-prior (expected id|iso|sampled): " + p);
        }
        else if (arg == "--out") out_path = next();
        else if (arg == "--bits") opt.total_bits = std::stoull(next());
        else if (arg == "--overlap") opt.overlap = std::stoull(next());
        else if (arg == "--beam") opt.beam_width = std::stoi(next());
        else if (arg == "--threads") threads = std::stoi(next());
        else if (arg == "--train-samples") opt.max_train_samples = std::stoull(next());
        else if (arg == "--seed") opt.seed = static_cast<std::uint32_t>(std::stoul(next()));
        else if (arg == "--metric") {
            const std::string m = next();
            if (m == "l2") opt.metric = bandq::Metric::L2;
            else if (m == "ip") opt.metric = bandq::Metric::InnerProduct;
            else throw std::runtime_error("Unknown --metric: " + m);
        }
        else if (arg == "--no-train") opt.train_codebook = false;
        else throw std::runtime_error("Unknown argument: " + arg);
    }

    if (base_path.empty() || cent_path.empty() || out_path.empty() || opt.total_bits == 0) {
        std::cerr << "Usage: build_index --base <base.fvecs|.fbin> --centroids <centroids.fvecs|.fbin> "
                     "[--cids <cids.ivecs|.ibin>] --bits <total_bits> --out <index.bandq> "
                     "[--query-prior id|iso|sampled] [--train-queries <q_train.fvecs|.fbin>] "
                     "[--beam 32] [--overlap 5] [--no-train] [--metric l2|ip] [--threads 24]\n";
        return 1;
    }

    const bench_io::FvecsData base = bench_io::read_fvecs(base_path);
    const bench_io::FvecsData cents = bench_io::read_fvecs(cent_path);
    if (base.dim != cents.dim) {
        throw std::runtime_error("Dimension mismatch between base and centroids");
    }

    bench_io::FvecsData train_q;
    if (!train_q_path.empty()) {
        train_q = bench_io::read_fvecs(train_q_path);
        if (train_q.dim != base.dim) {
            throw std::runtime_error("Dimension mismatch between base and train-queries");
        }
        opt.train_queries = train_q.data.data();
        opt.num_train_queries = train_q.rows;
    }

    std::vector<bandq::VectorId> cids;
    if (!cids_path.empty()) {
        cids = bench_io::read_cids_ivecs(cids_path, base.rows);
    }

    const char* prior_str =
        (opt.query_prior == bandq::QueryPrior::Isotropic) ? "iso" :
        (opt.query_prior == bandq::QueryPrior::Sampled) ? "sampled" : "id";

    bandq::BuildStats st{};
    bandq::Index index = bandq::Index::build(
        base.data.data(), base.rows, base.dim,
        cents.data.data(), cents.rows,
        cids.empty() ? nullptr : cids.data(),
        opt, threads, &st);

    const auto t_save0 = std::chrono::steady_clock::now();
    index.save(out_path);
    const double save_s = std::chrono::duration<double>(
        std::chrono::steady_clock::now() - t_save0).count();

    std::printf("build_done vecs=%zu dim=%zu active_dim=%zu nlist=%zu bits=%zu tables=%zu (chain=%zu+coset=%zu) prior=%s beam=%d\n",
                index.num_vectors(), index.dim(), st.active_dim, index.nlist(),
                index.total_bits(), index.num_tables(), st.chain_tables, st.coset_tables, prior_str, opt.beam_width);
    std::printf("build_timing assign_s=%.3f pca_s=%.3f init_s=%.3f train_s=%.3f encode_s=%.3f pack_s=%.3f save_s=%.3f total_s=%.3f\n",
                st.assign_seconds, st.pca_seconds, st.init_seconds, st.train_seconds,
                st.encode_seconds, st.pack_seconds, save_s, st.total_seconds);
    std::printf("build_quality coding_wmse=%.6e shannon_ratio=%.4fx rel_res_mse=%.6e out=%s\n",
                st.coding_wmse, st.shannon_ratio, st.relative_residual_mse, out_path.c_str());
    return 0;
}
